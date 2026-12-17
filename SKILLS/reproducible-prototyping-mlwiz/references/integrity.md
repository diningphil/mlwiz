# Experimental integrity

Read this file before changing data preparation, splitting, selection, training, or evaluation.

## Threat model

| Threat | Required control |
| --- | --- |
| Direct train/test overlap | Generate MLWiz splits with checking enabled; independently verify disjoint indices. |
| Duplicate or related entities across folds | Define the independence unit and use group-aware splitting before training. |
| Temporal look-ahead | Split chronologically; fit every data-dependent transform only on prior training observations. |
| Global preprocessing | Separate raw parsing from learned preprocessing; fit learned state per training fold. |
| Target leakage | Review feature provenance and timestamps; remove post-outcome or proxy fields. |
| Validation leakage | Restrict model, threshold, calibration, epoch, and hyperparameter choice to inner validation folds. |
| Test leakage | Keep outer test unavailable during model selection and evaluate only in final risk assessment. |
| Repeated test adaptation | Freeze the protocol before assessment; use a new test set or mark later work exploratory. |
| Seed or run cherry-picking | Predeclare seeds/run count and aggregate all scheduled runs. |
| Metric cherry-picking | Declare primary metric, direction, aggregation, and uncertainty before results. |
| Figures built from the wrong runs, epoch, or statistic | Render with the MLWiz analysis harness and verify the exported data; see [plots-and-tables.md](plots-and-tables.md). |
| Non-reproducible environment | Commit `pyproject.toml` and `uv.lock`; record MLWiz, Torch, hardware, code, data, configs, and seeds. |

## What MLWiz enforces

The standard `Splitter` creates nested inner model-selection folds and outer risk-assessment folds and checks that its train, validation, and test index sets are disjoint. The standard `Experiment.run_valid` obtains only `get_inner_train` and `get_inner_val` loaders and passes `test_loader=None`. The standard `Experiment.run_test` obtains outer train, validation, and test loaders after the evaluator has chosen the best inner-fold configuration. `Experiment` seeds Python, NumPy, and Torch and enables deterministic CuDNN behavior.

Keep these mechanisms intact wherever possible. A custom `run_valid`, `DataProvider`, splitter, engine, dataset, or preprocessing pipeline can defeat them.

## Split selection

- Use stratified sample splits only when observations are independent and the task is classification.
- Use group splits for repeated subjects, users, devices, households, documents, sites, sessions, or near duplicates.
- Use temporal splits when deployment predicts the future; add a gap or embargo when features/windows overlap boundaries.
- Use spatial/site holdout when deployment crosses geography or acquisition centers.
- Use `SingleGraphSplitter` with `SingleGraphDataProvider` for node-level single-graph tasks; do not substitute sample-level splitting.
- Create a domain-specific splitter when none of the built-ins represents the deployment boundary. Test invariants with synthetic identifiers before using real outcomes.

Disjoint row indices are necessary but insufficient. Hash or cluster duplicates where appropriate and assert that group IDs or time windows do not cross forbidden boundaries.

## Preprocessing design

Distinguish three categories:

1. Stateless parsing: decoding, fixed unit conversion, schema validation, and deterministic reshaping may occur during dataset processing.
2. Fixed transforms: domain constants known without this dataset may be applied consistently.
3. Learned transforms: normalization statistics, imputers, vocabularies, token frequency filters, PCA, feature selection, class balancing, synthetic sampling, and learned augmentation policies must be fitted only on the current training partition.

`DatasetInterface.process_dataset` runs before fold loaders are selected, so do not fit category 3 there over all examples. Put fold-fitted state in a fold-aware provider/experiment component, or restructure inputs so precomputed state comes only from an external training corpus. Never serialize target-dependent information into features shared by all folds.

Use `transform_train` for stochastic augmentation and `transform_eval` for deterministic validation/test processing. Confirm that cached processed data does not embed a transform fitted on the full dataset.

## Selection and final assessment

Use inner validation metrics for search, early stopping, thresholding, ensembling choices, and calibration. Use the declared `experiment.model_selection_criteria` and verify each metric name matches the emitted metric history. Keep the outer test blind until the selected configuration is retrained on the outer training partition and evaluated through risk assessment.

Do not expose outer-test metrics per epoch. Do not call `get_outer_test` from `run_valid` or `_run_valid_impl`. Do not tune `risk_assessment_training_runs` after seeing their outcomes. Multiple final runs estimate stochastic variation; they are not extra candidates from which to select the best run.

## Custom extension review

For a custom splitter, assert:

- index bounds and complete intended coverage;
- pairwise disjoint outer train/validation/test sets;
- pairwise disjoint inner train/validation sets;
- every inner index is contained in its outer training pool;
- no group, forbidden time overlap, duplicate cluster, or graph boundary crosses partitions;
- deterministic output for the same seed and provenance stored with the artifact.

For a custom provider, prove each getter uses only its corresponding saved indices and that `is_eval=True` selects evaluation transforms. For a custom engine or experiment, trace the complete call graph and prove that test batches cannot affect gradients, stopping, model state, configuration choice, thresholds, or calibration.

## Reporting checklist

Retain the hypothesis and protocol, data version/checksum, inclusion rules, split design and seed, complete search space and budget, primary metric and direction, number of folds/runs, software lockfile, hardware, code revision, failures/timeouts, and all scheduled outcomes. Clearly separate exploratory model-selection results from final risk-assessment estimates.
