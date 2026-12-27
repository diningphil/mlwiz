# Project and configuration patterns

- [Recommended layout](#recommended-layout)
- [Minimal data configuration](#minimal-data-configuration)
- [Minimal experiment configuration](#minimal-experiment-configuration)
- [Running experiments](#running-experiments)
- [Search methods](#search-methods)
- [Reproducible workflow](#reproducible-workflow)

## Recommended layout

```text
project/
├── pyproject.toml
├── uv.lock
├── configs/
│   ├── data.yml
│   └── experiment.yml
├── figures/            # plot and table documents, not rendered output
├── src/<package>/
│   ├── datasets.py
│   ├── models.py
│   └── metrics.py
└── tests/
```

Add generated `data/`, `splits/`, and `results/` to `.gitignore` unless the project deliberately versions small fixtures. Prefer relative paths resolved from the project root and run MLWiz there.

## Minimal data configuration

```yaml
splitter:
  splits_folder: splits
  class_name: mlwiz.data.splitter.Splitter
  args:
    n_outer_folds: 5
    n_inner_folds: 3
    seed: 42
    stratify: true
    shuffle: true
    inner_val_ratio: 0.1
    outer_val_ratio: 0.1
    test_ratio: 0.1

dataset:
  class_name: my_project.datasets.MyDataset
  args:
    storage_folder: data
    raw_dataset_folder: raw
```

Ratios apply to holdout cases and are ignored where the corresponding fold count is greater than one. Do not copy this sample split design for grouped or temporal observations.

Run `uv run mlwiz-data --config-file configs/data.yml`. Do not use `--skip-data-splits-check` except to diagnose a known issue; never use its output for an experiment.

## Minimal experiment configuration

MLWiz 1.7.x requires five global sections and exactly one search section:

```yaml
dataset:
  storage_folder: data
  dataset_class: my_project.datasets.MyDataset
  data_splits_file: splits/MyDataset/MyDataset_outer5_inner3.splits

resources:
  device: cpu
  max_cpus: 4
  max_gpus: 0
  gpus_per_task: 0
  sync_batchnorm: false

reproducibility:
  seed: 42

data_loading:
  dataset_getter: mlwiz.data.provider.DataProvider
  data_loader:
    class_name: torch.utils.data.DataLoader
    args:
      num_workers: 0
      pin_memory: false

experiment:
  result_folder: results
  exp_name: baseline_v1
  experiment: mlwiz.experiment.Experiment
  model_selection_criteria:
    - metric: main_score
      direction: max
  evaluate_every: 1
  risk_assessment_training_runs: 3
  model_selection_training_runs: 1

grid:
  model: my_project.models.Baseline
  checkpoint: true
  shuffle: true
  batch_size: 64
  epochs: 20
  optimizer:
    class_name: mlwiz.training.callback.optimizer.Optimizer
    args:
      optimizer_class_name: torch.optim.AdamW
      lr: 0.001
  loss: mlwiz.training.callback.metric.MulticlassClassification
  scorer: mlwiz.training.callback.metric.MulticlassAccuracy
  engine: mlwiz.training.engine.TrainingEngine
  scheduler: null
  gradient_clipper: null
  early_stopper: null
  plotter:
    class_name: mlwiz.training.callback.plotter.Plotter
```

Per-epoch losses and scores are always recorded in `metrics_data.torch`. Configure a plotter only for step-level or custom curves; they cannot be recovered after the run. See [plots-and-tables.md](plots-and-tables.md).

Confirm the emitted metric key before relying on `main_score`, especially for `MultiScore` or a custom metric. Choose `direction: min` for loss-like metrics and `max` for utility-like metrics.

Run a smoke test with `uv run mlwiz-exp --config-file configs/experiment.yml --debug`. Then use the same command without `--debug` for Ray-parallel execution.

## Running experiments

Without `--debug`, an experiment can run for days. Manage it from another terminal on the same machine:

```bash
uv run mlwiz-ps                            # the user's running experiments: PID, running time, arguments, folder
uv run mlwiz-stop <PID>                    # stop one or more, and wait until they end
uv run mlwiz-dashboard --logdir results    # follow the metrics
```

- Run `mlwiz-ps` before launching. Two launches of the same experiment write to the same folder.
- Stop only the experiments that you launched, or that the user asked you to stop. `mlwiz-ps` also lists the others.
- Do not use `ray stop` or `pkill`, which can stop all the experiments of the user, or `kill -9`, which skips the cleanup.
- To resume, run the same `mlwiz-exp` command again, without changing the configuration. Finished runs are reused. With `checkpoint: true`, the others continue from their last save; otherwise they start again.
- Do not change the project code or the environment (`uv add`, `uv sync`) while an experiment is running: each new run imports what it finds when it starts.
- Behind an HTTP proxy, change nothing: the local traffic of Ray already avoids it. Use `--no-grpc-proxy` only to choose other hosts; see `uv run mlwiz-exp --help`.

## Search methods

- Use `grid` for a small discrete, scientifically justified set.
- Use `random` with a declared `budget` and MLWiz sampling functions for larger spaces.
- Use `bayes` with a declared `budget`, `random_starts`, and supported dimensions when adaptive search is justified.

Never include more than one search section. Keep resource values, dataset identity, reproducibility seed, and assessment protocol out of the hyperparameter search unless the research question explicitly studies them.

MLWiz supports ordered `defaults` composition. Root defaults compose global groups; defaults nested inside `grid`, `random`, or `bayes` compose only search settings. Place `_self_` deliberately because later values override earlier ones. Validate the fully composed configuration, not only leaf YAML fragments.

## Reproducible workflow

```bash
uv sync --frozen
uv run python -c "import mlwiz; print(mlwiz.__version__)"
uv run pytest
uv run mlwiz-data --config-file configs/data.yml
uv run mlwiz-exp --config-file configs/experiment.yml --debug
uv run mlwiz-exp --config-file configs/experiment.yml
```

Use `uv sync --frozen` in CI or reproduction after `uv.lock` exists. A new scientific protocol should receive a new `exp_name` or results root so old evidence is not overwritten or conflated.
