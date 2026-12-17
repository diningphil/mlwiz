# MLWiz extension contracts

These contracts reflect MLWiz 1.7.7 source at commit `5e8e035d08bcb347cc694a18dd3dfa35008f5321` (2026-08-09). Inspect the installed version when it differs. Use the official [documentation](https://mlwiz.readthedocs.io/en/stable/) and [source](https://github.com/diningphil/mlwiz) as authority.

## Dataset

Subclass `mlwiz.data.dataset.DatasetInterface` for finite, indexable datasets. Accept `storage_folder`, optional raw and transform arguments, and forward unknown keyword arguments to `super().__init__`. Implement:

- `process_dataset()` returning the processed samples;
- `dim_input_features` describing the model input width or tuple of widths;
- `dim_target` describing the number of classes or output width;
- `__len__` when the base representation does not already provide the intended length behavior.

The base constructor caches `<storage>/<ClassName>/<ClassName>_processed_dataset.pt`. Changing processing logic without changing/removing the explicit cache can silently reuse stale data. Handle cache invalidation deliberately and never delete user data automatically.

Use `IterableDatasetInterface` and `IterableDataProvider` for streamed/chunked inputs. Use the paired single-graph interfaces for node-level graph tasks. Read the installed class docstrings and examples before implementing either specialized path.

Keep returned sample structure compatible with the selected loader, model, and metric. Test one raw-to-batch-to-forward pass.

## Model

Subclass `mlwiz.model.interface.ModelInterface`, whose constructor receives `dim_input_features`, `dim_target`, and the complete concrete model `config`. Call `super().__init__` and build modules from explicit configuration values.

Implement `forward(data)` and return `(output, embeddings)` or `(output, embeddings, additional_outputs)`. Use `None` when no embeddings are produced. Do not read fold identity, validation metrics, or test artifacts in model construction or forward execution.

## Metric and loss

Subclass `mlwiz.training.callback.metric.Metric`. Usually implement:

- `get_predictions_and_targets(targets, *outputs)` to select and shape model outputs;
- `compute_metric(targets, predictions)` to return a scalar tensor;
- optionally `name` or `get_main_metric_name()` for composite metrics.

MLWiz instantiates the configured `loss` with `use_as_loss=True` and `scorer` with `use_as_loss=False`. Loss computations must remain differentiable for the training batch. Choose `accumulate_over_epoch=True` for metrics such as F1/AUROC that cannot be validly averaged from per-batch values; consider `force_cpu=True` for memory safety. Test perfect, degenerate, single-item, and shape-mismatch cases.

Use built-ins such as `MulticlassClassification`, `MulticlassAccuracy`, `MeanSquareError`, `MeanAbsoluteError`, `AdditiveLoss`, and `MultiScore` when suitable.

## Optimizer, scheduler, and callbacks

Configure the built-in wrapper rather than subclassing for ordinary PyTorch optimizers:

```yaml
optimizer:
  class_name: mlwiz.training.callback.optimizer.Optimizer
  args:
    optimizer_class_name: torch.optim.AdamW
    lr: 0.001
    weight_decay: 0.01
```

Search over `args` values inside the active search section. Use MLWiz `Scheduler`, `EpochScheduler`, `MetricScheduler`, `GradientClipper`, `PatienceEarlyStopper`, and `Plotter` callbacks where applicable. A custom callback must implement the appropriate `EventHandler` lifecycle hooks and update only documented `State` fields. Account for callback order: loss, scorer, gradient clipper, optimizer, early stopper, scheduler, plotter, then engine callback.

## Training engine

Use `mlwiz.training.engine.TrainingEngine` by default. It owns callback dispatch, AMP, training/evaluation loops, checkpoints, logging, termination, and final inference. Use `DataStreamTrainingEngine` with the iterable data path.

Only subclass when the algorithm truly needs a different loop. Preserve constructor compatibility with `Experiment.create_engine`, termination checks, callback order, device/DDP behavior, checkpoint state, metric return structure, and the separation of validation from test. Never evaluate a supplied test loader per epoch or use it for stopping. Add integration tests proving no test loader is requested in validation mode.

## Experiment

Use `mlwiz.experiment.Experiment`. It instantiates the model, metrics, optimizer, callbacks, and engine from dotted paths; `run_valid` uses only inner train/validation; `run_test` uses outer train/validation/test for final assessment.

If subclassing is unavoidable, keep the public signatures and return dictionaries unchanged. Treat `run_valid` as a test-blind method: it must not call `get_outer_test`, load test artifacts, or derive choices from outer results. Treat `run_test` as final evaluation: test data may be used only for inference after training and all selection decisions are frozen.

## Splitter and provider

Use `mlwiz.data.splitter.Splitter` and `mlwiz.data.provider.DataProvider` for independent samples. The provider maps inner getters to model-selection folds and outer getters to final-risk folds and applies train/eval transforms through `SubsetTrainEval`.

Use a custom splitter for group, temporal, spatial, or other constrained partitions. Preserve MLWiz's fold objects and serialization contract, call overlap checks, and add domain-specific assertions beyond row-index disjointness. Use a custom provider only when loading/batching requires it; each getter must consume its named split and evaluation loaders must set `is_eval=True`.

## Inspection commands

Use these against the resolved environment instead of assuming the API:

```bash
uv run python -c "import mlwiz; print(mlwiz.__version__)"
uv run python -c "import inspect; from mlwiz.experiment import Experiment; print(inspect.getsource(Experiment.run_valid))"
uv run python -c "import inspect; from mlwiz.data.dataset import DatasetInterface; print(inspect.signature(DatasetInterface)); print(inspect.getsource(DatasetInterface))"
uv run python -c "import inspect; from mlwiz.training.callback.metric import Metric; print(inspect.signature(Metric)); print(inspect.getsource(Metric))"
```
