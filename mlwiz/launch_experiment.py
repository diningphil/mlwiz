"""CLI entrypoint for launching MLWiz experiments.

Handles resource setup (CPU/GPU, Ray) and runs model selection and risk assessment.
"""

import argparse
import os
import signal
import sys
from typing import Optional

import yaml

from mlwiz.config_loader import load_experiment_config
from mlwiz.static import (
    CONFIG_FILE,
    CONFIG_FILE_CLI_ARGUMENT,
    CUDA,
    BAYES_SEARCH,
    DATASET,
    DATA_SPLITS_FILE,
    DETAILED_GUI,
    DETAILED_GUI_CLI_ARGUMENT,
    DEBUG,
    DEBUG_CLI_ARGUMENT,
    DEVICE,
    EXECUTE_CONFIG_ID,
    EXECUTE_CONFIG_ID_CLI_ARGUMENT,
    EXPERIMENT,
    GPUS_PER_TASK,
    GPUS_SUBSET,
    GRID_SEARCH,
    MAX_CPUS,
    MAX_GPUS,
    MLWIZ_RAY_NUM_GPUS_PER_TASK,
    MODEL_SELECTION_TRAINING_RUNS,
    NO_GRPC_PROXY,
    NO_GRPC_PROXY_CLI_ARGUMENT,
    RANDOM_SEARCH,
    RESOURCES,
    RESULT_FOLDER,
    RISK_ASSESSMENT_TRAINING_RUNS,
    SKIP_CONFIG_IDS,
    SKIP_CONFIG_IDS_CLI_ARGUMENT,
    TELEGRAM_CONFIG_FILE,
    TRAINING_TIME_SECONDS,
)


def set_gpus(num_gpus: int, gpus_subset: Optional[str] = None):
    """
    Sets the visible GPUS for the experiments according to the availability
    in terms of memory. Prioritize GPUs with less memory usage.
    Sets the ``CUDA_DEVICE_ORDER`` env variable to ``PCI_BUS_ID``
    and ``CUDA_VISIBLE_DEVICES`` to the ordered list of GPU indices.

    Args:
        num_gpus (int): maximum number of GPUs to use when
            launching experiments in parallel
        gpus_subset (str): specifies a subset of GPU indices
            that the library should use as a string of comma-separated indices.
            Useful if one wants to specify specific GPUs on which to run
            the experiments, regardless of memory constraints
    """
    try:
        import gpustat
    except ImportError as error:
        raise ImportError(
            "Expected use of CUDA but gpustat is not installed. "
            "Please run `pip install gpustat` to install it."
        ) from error

    if (gpus_subset is not None) and (num_gpus > len(gpus_subset)):
        raise Exception(
            f"The user asked to use {num_gpus} GPUs but only a valid subset of"
            f" {len(gpus_subset)} GPUs are provided. "
            f"Please adjust the {str(MAX_GPUS)} and the "
            f"{str(GPUS_SUBSET)} parameters in the configuration file."
        )

    if gpus_subset is not None:
        gpus_subset = gpus_subset.split(",")

    try:
        selected = []

        stats = gpustat.GPUStatCollection.new_query()

        for i in range(num_gpus):
            ids_mem = [
                res
                for res in map(
                    lambda gpu: (
                        int(gpu.entry["index"]),
                        float(gpu.entry["memory.used"])
                        / float(gpu.entry["memory.total"]),
                    ),
                    stats,
                )
                if (str(res[0]) not in selected)
                and (str(res[0]) in gpus_subset if gpus_subset is not None else True)
            ]

            if len(ids_mem) == 0:
                # No more gpus available
                break

            best = min(ids_mem, key=lambda x: x[1])
            bestGPU = best[0]
            selected.append(str(bestGPU))

        if gpus_subset is not None:
            print(f"The user specified the following GPUs to use: {gpus_subset}")
        print("Setting GPUs to: {}".format(",".join(selected)))
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selected)
    except BaseException as e:
        print("GPU not available: " + str(e))


def set_no_grpc_proxy(hosts: Optional[str] = None):
    """
    Chooses which hosts Ray contacts directly on machines with an HTTP proxy.
    By default, local traffic does not go through the proxy, which would refuse
    it and fill the output with ``HTTP proxy handshake`` errors.

    Sets the ``no_grpc_proxy`` env variable. It has no effect without a proxy,
    or on traffic that does not use gRPC, such as dataset downloads.

    Args:
        hosts (str): comma-separated list of hosts. If ``None``, keep the value
            of the env variable. If that is not set either, use the local
            addresses and the hosts in the ``no_proxy`` env variable, which
            gRPC ignores when ``no_grpc_proxy`` is set
    """
    if hosts is None:
        default = ["127.0.0.1", "localhost", os.environ.get("no_proxy")]
        hosts = os.environ.get(NO_GRPC_PROXY, ",".join(filter(None, default)))
    os.environ[NO_GRPC_PROXY] = hosts


def evaluation(options: argparse.Namespace):
    """
    Takes the CLI arguments and launches the evaluation procedure.
    The method takes care of instantiating the Ray process and setting up
    the amount of resources available. Then it instantiates a
    :obj:`RiskAssesser` object to carry out the experiments.

    Args:
        :param options (argparse.Namespace):
    """
    kwargs = vars(options)
    debug = kwargs[DEBUG]
    detailed_gui = kwargs.get(DETAILED_GUI, False)
    execute_config_id = kwargs.get(EXECUTE_CONFIG_ID, None)
    skip_config_ids = kwargs.get(SKIP_CONFIG_IDS, None)
    if execute_config_id is not None:
        execute_config_id = int(execute_config_id)
    if skip_config_ids is not None:
        skip_config_ids = skip_config_ids.split(" ")
        skip_config_ids = [int(s) for s in skip_config_ids]

    configs_dict = load_experiment_config(kwargs[CONFIG_FILE])
    dataset_config = configs_dict[DATASET]
    resources_config = configs_dict[RESOURCES]
    experiment_config = configs_dict[EXPERIMENT]

    # Telegram bot settings
    telegram_config_file = experiment_config.get(TELEGRAM_CONFIG_FILE, None)
    if telegram_config_file is not None:
        with open(telegram_config_file, "r") as fp:
            telegram_config = yaml.load(fp, Loader=yaml.FullLoader)
    else:
        telegram_config = None

    # Hardware initialization
    max_cpus = resources_config[MAX_CPUS]

    device = resources_config[DEVICE]
    use_cuda = CUDA in device

    if device == "cpu":
        # Optimizers can query CUDA even when all model parameters are on CPU.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    if not use_cuda:
        max_gpus = 0
        gpus_per_task = 0
    else:
        # We will choose the GPU with least ratio of memory usage
        max_gpus = resources_config[MAX_GPUS]
        # Optionally, use a specific subset of gpus
        gpus_subset = resources_config.get(GPUS_SUBSET, None)
        # Choose which GPUs to use
        try:
            set_gpus(max_gpus, gpus_subset)
        except Exception as e:
            print("An exception occurred while setting the GPUs:")
            print(e)
            exit(0)

        gpus_per_task = resources_config[GPUS_PER_TASK]
        if gpus_per_task > 1 and not float(gpus_per_task).is_integer():
            raise ValueError("DDP requires an integer gpus_per_task when > 1.")

    os.environ[MLWIZ_RAY_NUM_GPUS_PER_TASK] = str(float(gpus_per_task))

    # we probably don't need this anymore, but keep it commented in case
    # OMP_NUM_THREADS = 'OMP_NUM_THREADS'
    # os.environ[OMP_NUM_THREADS] = "1"  # This is CRUCIAL to avoid
    # bottlenecks when running experiments in parallel. DO NOT REMOVE IT

    #
    # Once CUDA_VISIBLE_DEVICES has been set, we can start importing
    # all the necessary modules
    #
    import ray

    # we probably don't need this anymore, but keep it commented in case
    # Needed to avoid thread spawning, conflicts with multi-processing.
    # You may set a number > 1 but take into account the
    # number of processes on the machine
    # torch.set_num_threads(1)

    from mlwiz.util import s2c
    from mlwiz.data.splitter import Splitter
    from mlwiz.evaluation.bayesian_search import BayesianSearch
    from mlwiz.evaluation.grid import Grid
    from mlwiz.evaluation.random_search import RandomSearch

    enabled_search_sections = [
        key for key in (GRID_SEARCH, RANDOM_SEARCH, BAYES_SEARCH) if key in configs_dict
    ]
    if len(enabled_search_sections) == 0:
        raise ValueError(
            f"Configuration must define one of {GRID_SEARCH}, {RANDOM_SEARCH}, or {BAYES_SEARCH}."
        )
    if len(enabled_search_sections) > 1:
        raise ValueError(
            "Configuration must define only one search section among "
            f"{GRID_SEARCH}, {RANDOM_SEARCH}, and {BAYES_SEARCH}."
        )

    search_key = enabled_search_sections[0]
    if search_key == GRID_SEARCH:
        search_class = Grid
    elif search_key == RANDOM_SEARCH:
        search_class = RandomSearch
    else:
        search_class = BayesianSearch
    search = search_class(configs_dict)

    if use_cuda:
        # Ensure a generic "cuda" device is set when using more than 1 GPU
        search.device = CUDA

    # Set the bot token, chat_id configuration
    search.telegram_config = telegram_config

    # Set the random seed
    seed = search.seed if search.seed is not None else 42
    print(f"Base seed set to {seed}.")
    experiment = search.experiment
    experiment_class = s2c(experiment)
    exp_path = os.path.join(experiment_config[RESULT_FOLDER], f"{search.exp_name}")

    # The processes of Ray read it when they start.
    set_no_grpc_proxy(kwargs.get(NO_GRPC_PROXY))

    # You can make MLWiz work on a cluster of machines!
    if os.environ.get("ip_head") is not None:
        if os.environ.get("redis_password") is None:
            raise RuntimeError(
                "Environment variable `redis_password` must be set when `ip_head` is set."
            )
        try:
            ray.init(
                address=os.environ.get("ip_head"),
                _redis_password=os.environ.get("redis_password"),
                include_dashboard=False,
                _metrics_export_port=0,
            )
        except Exception:
            ray.init(
                address=os.environ.get("ip_head"),
                _redis_password=os.environ.get("redis_password"),
                include_dashboard=False,
            )
        print("Connected to Ray cluster.")
        print(f"Available nodes: {ray.nodes()}")
    # Or you can work on your single server
    else:
        try:
            ray.init(
                address="local",
                num_cpus=max_cpus,
                num_gpus=max_gpus,
                include_dashboard=False,
                _metrics_export_port=0,
            )
        except Exception:
            ray.init(
                address="local",
                num_cpus=max_cpus,
                num_gpus=max_gpus,
                include_dashboard=False,
            )

        print("Started local ray instance.")

    # `mlwiz-stop`, `kill` and SLURM send SIGTERM: treat it like Ctrl-C. This
    # must follow ray.init(), which sets a handler that skips our cleanup.
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    data_splits_file = dataset_config[DATA_SPLITS_FILE]

    splitter = Splitter.load(data_splits_file)
    inner_folds, outer_folds = splitter.n_inner_folds, splitter.n_outer_folds
    print(
        f"Data splits loaded, outer folds are {outer_folds} "
        f"and inner folds are {inner_folds}"
    )

    # WARNING: leave the import here, it reads env variables set before
    from mlwiz.evaluation.evaluator import (
        BayesOptRiskAssesser,
        RiskAssesser,
    )

    # Use a dedicated assessor for adaptive BO search.
    assesser_class = (
        BayesOptRiskAssesser if search_key == BAYES_SEARCH else RiskAssesser
    )

    risk_assesser = assesser_class(
        outer_folds,
        inner_folds,
        experiment_class,
        exp_path,
        data_splits_file,
        search,
        risk_assessment_training_runs=experiment_config[RISK_ASSESSMENT_TRAINING_RUNS],
        model_selection_training_runs=experiment_config[MODEL_SELECTION_TRAINING_RUNS],
        higher_is_better=search.higher_results_are_better,
        gpus_per_task=gpus_per_task,
        base_seed=seed,
        training_timeout_seconds=experiment_config.get(TRAINING_TIME_SECONDS, -1),
    )

    if not debug and execute_config_id is not None:
        print(
            f"Executing config_id {execute_config_id} "
            f"only works in debug mode, exiting..."
        )
        exit(0)
    risk_assesser.risk_assessment(
        debug=debug,
        detailed_gui=detailed_gui,
        execute_config_id=execute_config_id,
        skip_config_ids=skip_config_ids,
    )
    ray.shutdown()


def get_args() -> argparse.Namespace:
    """
    Processes CLI arguments (i.e., the config file location and debug option)
    and returns a namespace.

    Returns:
        a namespace with the arguments
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(CONFIG_FILE_CLI_ARGUMENT, dest=CONFIG_FILE)
    parser.add_argument(
        DEBUG_CLI_ARGUMENT, action="store_true", dest=DEBUG, default=False
    )
    parser.add_argument(
        DETAILED_GUI_CLI_ARGUMENT,
        action="store_true",
        dest=DETAILED_GUI,
        default=False,
    )
    parser.add_argument(
        EXECUTE_CONFIG_ID_CLI_ARGUMENT,
        dest=EXECUTE_CONFIG_ID,
        default=None,
    )
    parser.add_argument(
        SKIP_CONFIG_IDS_CLI_ARGUMENT,
        dest=SKIP_CONFIG_IDS,
        default=None,
    )
    parser.add_argument(
        NO_GRPC_PROXY_CLI_ARGUMENT,
        dest=NO_GRPC_PROXY,
        metavar="HOSTS",
        default=None,
        help="comma-separated hosts that Ray contacts without the HTTP proxy "
        "of this machine, if it has one (default: the no_grpc_proxy "
        "environment variable or, if not set, 127.0.0.1, localhost and the "
        "hosts in no_proxy)",
    )

    return parser.parse_args()


def main():
    """
    Launches the experiment.
    """
    # Necessary to locate dotted paths in projects that use MLWiz
    sys.path.append(os.getcwd())

    options = get_args()
    try:
        evaluation(options)
    except Exception as e:
        raise e


if __name__ == "__main__":
    main()
