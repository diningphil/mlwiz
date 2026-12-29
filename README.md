<p align="center">
  <img src="https://raw.githubusercontent.com/diningphil/mlwiz/main/docs/_static/mlwiz-logo2-horizontal.png" width="360" alt="MLWiz logo"/>
</p>

# MLWiz
_Machine Learning Research Wizard — reproducible experiments from YAML (model selection + risk assessment) for vectors, images, time-series, and graphs._

[![PyPI](https://img.shields.io/pypi/v/mlwiz.svg)](https://pypi.org/project/mlwiz/)
[![Python](https://img.shields.io/pypi/pyversions/mlwiz.svg)](https://pypi.org/project/mlwiz/)
[![CI](https://github.com/diningphil/mlwiz/actions/workflows/python-test-and-coverage.yml/badge.svg)](https://github.com/diningphil/mlwiz/actions/workflows/python-test-and-coverage.yml)
[![Docs](https://readthedocs.org/projects/mlwiz/badge/?version=stable)](https://mlwiz.readthedocs.io/en/stable/)
[![Coverage](https://raw.githubusercontent.com/diningphil/mlwiz/main/.badges/coverage_badge.svg)](https://github.com/diningphil/mlwiz/actions/workflows/python-test-and-coverage.yml)
[![Docstrings](https://raw.githubusercontent.com/diningphil/mlwiz/main/.badges/interrogate_badge.svg)](https://interrogate.readthedocs.io/en/latest/)
[![License](https://img.shields.io/badge/License-BSD_3--Clause-gray.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![Stars](https://img.shields.io/github/stars/diningphil/mlwiz?style=flat&logo=github)](https://github.com/diningphil/mlwiz/stargazers)

MLWiz runs end-to-end research experiments from two YAML files:

- 🧱 prepares datasets and generates hold-out or nested cross-validation splits
- 🎛️ expands a hyperparameter search space (grid, random or Bayesian)
- ⚡ runs model selection and risk assessment in parallel with Ray (CPU, GPU or cluster)
- 📈 logs metric histories and checkpoints in a fixed folder structure
- 📊 explores everything in a local dashboard and builds paper figures and tables from the results

Inspired by (and a generalized version of) [PyDGN](https://github.com/diningphil/PyDGN).

📘 [Documentation](https://mlwiz.readthedocs.io/en/stable/) ·
🧪 [Tutorial](https://mlwiz.readthedocs.io/en/stable/tutorial.html) ·
📊 [Plots and tables](https://mlwiz.readthedocs.io/en/stable/analysis.html) ·
📝 [Changelog](CHANGELOG.md) ·
🤝 [Contributing](CONTRIBUTING.md)

## 🚀 Getting started

MLWiz supports Python 3.10+. For GPU workloads, install PyTorch following its
instructions first.

```bash
uv init my-ml-project && cd my-ml-project
uv add mlwiz            # or "mlwiz[graph]" for graphs (adds PyTorch Geometric)
```

```bash
mlwiz-data --config-file examples/DATA_CONFIGS/config_MNIST_manysplits.yml  # dataset + .splits file
mlwiz-exp  --config-file examples/MODEL_CONFIGS/config_MLP.yml              # add --debug to run sequentially
mlwiz-dashboard --logdir RESULTS                                            # explore the results
```

Aggregated results are in `RESULTS/<exp_name>_<dataset>/MODEL_ASSESSMENT/assessment_results.json`.
Press `Ctrl-C` to stop a running experiment, and run the same command to resume it
(with `checkpoint: true`, at most about a minute of training, or one epoch if longer, is repeated).
From another terminal, `mlwiz-ps` lists your running experiments and `mlwiz-stop PID` stops the ones you choose.

**Upgrading from 1.x?** Finish your running experiments first, then follow the
[migration guide](CHANGELOG.md#migrating-from-18).

## ⚙️ Configuration

One YAML describes the data and its splits:

```yaml
splitter:
  splits_folder: DATA_SPLITS/
  class_name: mlwiz.data.splitter.Splitter
  args: {n_outer_folds: 3, n_inner_folds: 2, seed: 42}
dataset:
  class_name: mlwiz.data.dataset.MNIST
  args: {storage_folder: DATA/}
```

The other describes the experiment and its search space, composed from
reusable files (`dataset/`, `resources/`, `optimizer/`, …) with a Hydra-style
`defaults` list. A shortened
[`examples/MODEL_CONFIGS/config_MLP.yml`](examples/MODEL_CONFIGS/config_MLP.yml):

```yaml
defaults:
  - dataset: mnist_inner5
  - resources: cpu
  - reproducibility: default
  - data_loading: torch
  - experiment: default
  - _self_

experiment:
  exp_name: mlp

grid:
  defaults:
    - optimizer: [adam, adagrad]   # both are tried
    - search/mlp@_here_            # loss, scorer and engine
    - _self_
  model: mlwiz.model.MLP
  batch_size: 512
  epochs: 400
```

Any entry can point to your own code with a dotted path, such as
`model: my_project.models.MyModel`. See [`examples/`](examples) for complete
configurations and the
[tutorial](https://mlwiz.readthedocs.io/en/stable/tutorial.html) for every
option.

## 📊 Dashboard

```bash
mlwiz-dashboard --logdir RESULTS
```

<p align="center">
  <img src="https://raw.githubusercontent.com/diningphil/mlwiz/main/docs/_static/dashboard.jpg" width="960" alt="MLWiz dashboard showing an experiment summary and selected final run"/>
</p>

- **Run explorer**: progress, metric histories, configurations and model graphs of running and completed runs.
- **Configuration space**, **Model selection analysis** and **Risk assessment analysis**: what was tried, and how quantities behave across hyperparameter values and final runs.
- **Custom plots**: paper figures and tables (curves, Pareto frontiers, scaling, comparison tables, …) built from the results and saved as reusable definitions.
- Every chart exports as standalone Matplotlib + `tueplots` code.
- **Export all** (or `mlwiz-dashboard-export`) writes a `.mlwiz` file that a peer opens with `mlwiz-dashboard-import shared.mlwiz --open`, without your code or results folder.

Figures and tables also render from the command line:

```bash
mlwiz-plot render view.yaml --root RESULTS -o figure.pdf
mlwiz-table view.yaml --root RESULTS --format latex
```

See [Plots and tables](https://mlwiz.readthedocs.io/en/stable/analysis.html)
for configuring figures and tables, and the
[dashboard tutorial](https://mlwiz.readthedocs.io/en/stable/tutorial.html#mlwiz-dashboard)
for the rest.

## 🛠️ Python utilities

`mlwiz.evaluation.util` loads results and models in notebooks, for example:

```python
from mlwiz.evaluation.util import (
    retrieve_best_configuration, instantiate_dataset_from_config,
    instantiate_model_from_config, load_checkpoint,
)

fold = "RESULTS/mlp_MNIST/MODEL_ASSESSMENT/OUTER_FOLD_1"
config = retrieve_best_configuration(f"{fold}/MODEL_SELECTION/")
dataset = instantiate_dataset_from_config(config)
model = instantiate_model_from_config(config, dataset)
load_checkpoint(f"{fold}/final_run1/best_checkpoint.pth", model, device="cpu")
```

The same module filters configurations into DataFrames
(`retrieve_experiments`, `filter_experiments`, `create_dataframe`), writes
LaTeX tables (`create_latex_table_from_assessment_results`) and runs Welch
t-tests (`statistical_significance`); see the tutorial.

## 📄 License
BSD-3-Clause. See [`LICENSE`](LICENSE).
