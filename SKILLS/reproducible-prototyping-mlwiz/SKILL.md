---
name: reproducible-prototyping-mlwiz
description: Build, extend, audit, and run reproducible machine-learning prototypes with MLWiz and uv. Use for creating a new MLWiz project or environment; adding datasets, splitters, data providers, PyTorch or PyG models, metrics, losses, optimizers, schedulers, callbacks, training engines, experiment classes, YAML search spaces, model-selection runs, or risk assessment; diagnosing MLWiz configurations; listing, stopping, or resuming running experiments; plotting or tabulating MLWiz results; and checking experiment code for test leakage, invalid preprocessing, unsafe split units, or weak reproducibility. Do not use for generic ML code that is intentionally outside MLWiz.
---

# Reproducible MLWiz prototyping

Use MLWiz as the experiment harness and uv as the environment and lockfile manager. Prefer a small project-specific layer around MLWiz over replacing its orchestration.

## Gather the experimental contract

Inspect the repository before asking questions. Ask only for decisions that cannot be inferred, in small groups:

1. Establish the new or existing project path, package name, Python version, and whether CPU, CUDA, or PyG support is required.
2. Establish the prediction task, raw-data source, target, observation unit, and whether samples share a patient, user, device, graph, session, time interval, or other leakage boundary.
3. Establish the primary model-selection metric and direction, evaluation design, compute budget, and desired artifact/reporting behavior.

Recommend a split strategy instead of asking the user to choose unfamiliar statistical terminology. State any assumptions before writing code. For an initial smoke test, choose a deliberately small budget and mark it as non-reportable.

## Create or adopt the uv project

For a new directory, run `uv init --package <project>` unless the user requests a script-only layout. For an existing project, preserve its build system and package layout. Then:

1. Add MLWiz with `uv add mlwiz`, or `uv add "mlwiz[graph]"` for graphs, which adds PyG; use a user-requested constraint or record the resolved version rather than guessing one.
2. Configure PyTorch, CUDA, and PyG from their official installation guidance when hardware-specific wheels are needed; do not silently replace an existing Torch installation.
3. Add development tools only when useful, normally `uv add --dev pytest ruff`.
4. Keep `pyproject.toml` and `uv.lock` under version control. Run commands through `uv run`.
5. Create importable project modules under `src/<package>/`, configuration under `configs/`, tests under `tests/`, and ignored generated roots such as `data/`, `splits/`, and `results/`.

Never run `uv init` over a populated project without inspecting it. Never delete or regenerate an existing lockfile merely to resolve a conflict.

## Route the request

- For project setup or YAML composition, or to check, stop, or resume running experiments, read [references/configuration.md](references/configuration.md).
- For a custom dataset, splitter, provider, model, metric, optimizer wrapper, scheduler, engine, or experiment, read [references/api-contracts.md](references/api-contracts.md) before coding.
- For any data, split, preprocessing, model-selection, early-stopping, final-evaluation, or result-reporting change, read [references/integrity.md](references/integrity.md).
- For any figure, table, or summary number from MLWiz results, read [references/plots-and-tables.md](references/plots-and-tables.md) before writing code.
- When the installed MLWiz version differs from the documented baseline, inspect the installed source with `uv run python -c ...` or consult the official docs/source and adapt to that version. Do not rely on remembered APIs.

## Implement with the narrowest extension point

Prefer, in order:

1. Built-in MLWiz class plus YAML arguments.
2. Project-defined `DatasetInterface`, `ModelInterface`, or `Metric` subclass.
3. A focused callback or optimizer/scheduler configuration.
4. A custom `Splitter` or `DataProvider` only for domain-specific partitioning or loading.
5. A custom `TrainingEngine` or `Experiment` only when the standard lifecycle cannot express the research method.

Keep dotted paths importable from the project root. Put search candidates only inside exactly one of `grid`, `random`, or `bayes`. Keep the five global experiment groups—`dataset`, `resources`, `reproducibility`, `data_loading`, and `experiment`—outside the search section.

Do not manually reproduce fold loops, search expansion, seeding, checkpointing, result aggregation, or risk assessment when MLWiz already supplies them.

## Plot results through the harness

Produce figures and tables with `mlwiz-plot`, `mlwiz-table`, or the dashboard's **Custom plots** tab (MLWiz 1.8.4 or later), all of which render the same declarative documents. Do not write ad hoc plotting code that reads the results folder: it can silently use the wrong runs, configurations, epochs, or statistics. If no built-in type fits, extend the harness with a plugin.

A render can exit successfully with an empty or incomplete figure. Use `--strict` where available, always resolve warnings, inspect the data exported with `--data`, and look at the image before reporting it.

## Enforce experimental integrity

Treat the following as hard gates:

- Generate train/validation/test indices with `mlwiz-data`; never pass `--skip-data-splits-check` in routine work.
- Fit learned preprocessing, imputers, vocabulary, normalization statistics, feature selection, resampling, and augmentation policy using training data only. Apply the fitted state to validation and test data.
- Use inner train/validation folds for model and hyperparameter selection. Keep the outer test fold unavailable to model selection, early stopping, threshold choice, calibration, debugging, and per-epoch evaluation.
- Keep evaluation transforms deterministic and free of train-derived mutation. Never augment validation or test examples with stochastic training transforms.
- Split on the real independence unit. Use group-aware, temporal, spatial, or graph-node logic when random sample splits would place related information on both sides.
- Treat a completed risk assessment as final. If its test results influence a new design, label subsequent analysis exploratory or evaluate once on a new untouched test set.
- Select and report the declared primary metric and direction. Do not choose a favorable run, fold, seed, or metric after seeing outcomes.

MLWiz prevents overlap in its generated index sets and its standard validation path does not load the outer test set. It cannot detect semantic duplicates, globally fitted preprocessing, target leakage inside features, an invalid custom splitter/provider, or human adaptation to repeatedly observed test results. Audit those explicitly.

If the user requests a shortcut that invalidates the estimate, explain the consequence and offer a safe alternative. Do not present an invalid run as confirmatory evidence.

## Validate in layers

After implementation:

1. Run focused unit tests for each custom interface and edge case.
2. Run `uv run <skill-dir>/scripts/audit_mlwiz_project.py <project-root>` and resolve errors; review warnings rather than suppressing them blindly.
3. Run `uv run mlwiz-data --config-file <data-config>` and retain the overlap-check output.
4. Inspect the generated split artifact or loaders to verify counts, class/group/time distributions, disjointness, and train-only fitted state.
5. Run `uv run mlwiz-exp --config-file <experiment-config> --debug` with one tiny configuration and few epochs.
6. Confirm imports, artifact paths, resolved configuration, seeds, checkpoints, and metrics, and render any planned figures to confirm that their quantities were logged. Then run the intended search without `--debug` if appropriate.
7. Run the repository's tests and lint checks. Report commands, resolved MLWiz version, and any reproducibility limitations.

Do not call a smoke-test score a scientific result. Do not launch a large search until the small end-to-end path passes.

## Preserve provenance

Record or retain the raw-data identity/checksum or immutable version, split file, data and experiment YAML, uv lockfile, code revision, MLWiz version, seeds, result directory, and figure and table documents. Use a new experiment name or result root for a materially changed protocol. Never overwrite prior evidence unless the user explicitly requests a disposable run.

When handing off, summarize the experimental contract, files created or changed, validation performed, the exact commands to reproduce the run, and remaining integrity assumptions.
