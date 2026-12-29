# Changelog

## [2.0.0]

Saving a run is now simpler, faster and safer. In 1.8 the plotter, the early
stopper, the engine and the log each wrote their own files, up to once per epoch.
In 2.0 the engine saves the whole run at once, about once a minute, and a run
stopped at any moment resumes exactly from its last save.

In a benchmark with short epochs (0.3 s, 1.1M parameters, 8 parallel runs), the
time spent saving went from 10% to 0.7% of the run on a local disk, and from 68%
to 1.3% on NFS.

### Migrating from 1.8

**Finish your running experiments with 1.8 before upgrading.** Runs left
unfinished by 1.x cannot be resumed: MLWiz stops with an error and does not
change their files. Finished results open as before.

**Do not launch again a random search started with 1.8**, even a finished one:
2.0 samples other configurations, and would save them next to the old results.
Use a new `exp_name` instead.

**If you use graphs, install `mlwiz[graph]`** instead of `mlwiz`: PyTorch
Geometric is now optional.

Update your configuration files. Removed options raise an error:

| 1.8 | 2.0 |
|---|---|
| `store_every_N_epochs` (plotter), `store_log_every_N_epochs` (engine) | `save_every_N_seconds` in `engine.args` |
| `store_on_disk` (plotter) | remove it: curves are always saved |
| `checkpoint` in `early_stopper.args` | remove it: the top-level `checkpoint` now covers the best checkpoint too |

If you read the files of a run directly:

| 1.8 | 2.0 |
|---|---|
| `last_optimizer_checkpoint.pth` | `last_checkpoint.pth`, which also contains the optimizer |
| `best_optimizer_checkpoint.pth` | removed: `best_checkpoint.pth` keeps the weights and metrics |
| losses and scores of every epoch in `experiment.log` | `metrics_data.torch`, in the same format as before |

If you wrote custom classes:

- **plotters**: keep appending to `self.stored_metrics`; the engine saves it.
  `Plotter` accepts only `exp_path` and `store_every_N_steps`, and its
  `_store_metrics` and `_update_stored_metrics` methods are removed
- **engines**: the constructor receives `checkpoint` and `save_every_N_seconds`
  instead of `store_last_checkpoint` and `store_log_every_N_epochs`, and
  `train` no longer accepts `zero_epoch`
- **engine callbacks**: `EngineCallback` takes no arguments and no longer saves
  checkpoints
- **other callbacks**: `state.optimizer_state`, `state.scheduler_state` and
  `state.scaler_state` are removed
- **metrics**: `self.batch_metrics` is a dictionary with one list per metric
  name, as it already was in `MultiScore` and `AdditiveLoss`. No metric can be
  called `main_loss` or `main_score`: MLWiz uses these names for the main loss
  and score
- **code that calls utility functions**: `mlwiz.data.util.check_argument`,
  `mlwiz.analysis.extract.coerce_sources` and
  `mlwiz.analysis.aggregate.restrict_range`, which MLWiz did not use, are removed
- **checkpoint evaluators of custom plots**: `register_evaluator` and
  `mlwiz-plot evaluate` are replaced by `@evaluator`, and the dashboard runs them
  itself. Stored outputs of the old ones are not used

  | 1.8 | 2.0 |
  |---|---|
  | `@register_evaluator(name, params=..., title=..., output_schema=...)` | `@evaluator`; the docstring is the title, `by=[...]` replaces the schema |
  | a loop over `iter_loaded_runs(ctx, source)`, rows with `run.keys()` | a function of `run` that returns the measured numbers |
  | parameters, `data.parameters` | one row per setting, chosen with `data.where` |
  | `ctx.evaluation(...)` in a plot | `@plot(evaluator)`, or `data.evaluation` in a built-in plot |
  | `mlwiz-plot evaluate NAME --source ...` | nothing: `mlwiz-dashboard`, `mlwiz-plot render` and `mlwiz-table` run what is missing |

- **code that calls the evaluator**: the internal Ray tasks
  `mlwiz.evaluation.evaluator.run_valid` and `run_test` are replaced by
  `run_experiment`. `Experiment.run_valid` and `run_test` do not change

### Changed

- a run is saved after its first epoch, then at the first epoch end after
  `save_every_N_seconds` (default `60`; `0` saves at every epoch), and when
  training stops. Curves are also saved when a run fails
- `last_checkpoint.pth` contains everything needed to resume, including the
  curves and the random states, and is replaced in one step, so its parts always
  belong to the same epoch
- losses and scores are recorded even when no plotter is configured
- `experiment.log` contains only events (configuration, resumes, stops, errors,
  final results, profiler report), written immediately
- the evaluator, the experiment, the searches, the metrics, the splitters, the
  data providers and the dashboard no longer contain copies of the same code.
  Configuration files, splits, results and random seeds do not change
- PyTorch Geometric is needed only for graphs and is installed with
  `mlwiz[graph]`. Without graphs, every process starts about 0.4 seconds sooner
- all `engine.args` reach the engine, so a misspelled option raises an error
  instead of being ignored
- the dashboard shows the model graph of the best checkpoint by default, also
  while a run is in progress
- Ray 2.11 or later is required
- custom plots appear in about half the time or less after a style change, and when
  a figure is opened again after a restart. The previews in **Saved** are smaller
  images; downloads do not change
- the editor and **Saved** show what is being done, with a progress bar, the elapsed
  time and **Cancel**, and each preview as soon as it is ready. The editor goes
  before background updates
- a plot without trained runs stays empty, with a warning, instead of stopping the
  whole figure
- contributions are checked with `ruff` instead of `flake8`. It also reports unused
  names, common mistakes and missing docstrings

### Added

- `mlwiz-ps` lists your experiments running on this machine, and `mlwiz-stop PID`
  stops the ones you choose, as `Ctrl-C` does
- `--no-grpc-proxy` for `mlwiz-exp` chooses the hosts that Ray contacts without
  the HTTP proxy of the machine. The tutorial describes the default
- custom plotters can store NumPy values in `self.stored_metrics`; before, they
  prevented the run from resuming and the dashboard from showing its curves
- `--strict` for `mlwiz-plot render` and `mlwiz-table`: exit with status 1 and
  write nothing when the render gives a warning, such as missing data
- `@evaluator`, `@plot` and `@figures` in `mlwiz.analysis`: write your own
  measurements on trained models, plots and saved figures as plain functions. Load
  the file with `mlwiz-dashboard --plugins my_plots.py`, and the dashboard evaluates
  your runs in the background, only once per run. A new tutorial builds a first
  figure step by step
- `mlwiz-plot render` and `mlwiz-table` print their progress
- `SKILLS/reproducible-prototyping-mlwiz`, a skill for coding agents that build
  and audit MLWiz experiments

### Fixed

- `checkpoints.load_run` loads the last epoch of a finished run without early
  stopping, which has no best checkpoint. Before, it raised an error. `run.epoch`
  counts from 1 also for the last checkpoint
- runs killed while saving no longer resume with missing or repeated epochs in
  their curves, or fail because the model and optimizer files disagree
- a resumed run continues with the same random numbers, so it gives the results of
  a run that was never stopped. Before, it started again from its seed, which
  changed the order of the data (with `shuffle: true`), dropout and random
  transforms. The tutorial lists the few exceptions
- relaunching a DDP run that was stopped after its last epoch gives the same final
  training metrics; before, they were computed on differently shuffled data
- restarting a run with `checkpoint: false` no longer adds its curves to the old
  ones
- relaunching a run that had stopped early no longer trains it for one more epoch
- after a resume, `ReduceLROnPlateau` continues with the right learning rate;
  before, it lost its last reduction
- without an early stopper, the chosen epoch of a run that reached its timeout,
  or had no epochs left, is no longer one too high
- a score that returns a NumPy number no longer prevents the run from resuming
- `eval_test_every_epoch` in `engine.args` now works. It was documented but had no
  effect, so configurations that set it will start evaluating on the test set at
  every epoch
- summary tables keep one column per quantity when several quantities have the
  same label (`assessment:test_main_score` and `scores:test_main_score`);
  before, one silently replaced the other
- pivoting a table of a custom type keeps the right cells in bold when its
  DataFrame does not have the default index
- in horizontal scatter plots, `annotate` writes the configuration numbers next to
  their points; before, their coordinates were swapped
- `mlwiz-plot migrate` converts the specs of 1.8.0 and 1.8.1 (`routine`,
  `sources`, `params`), keeping the defaults of that version, instead of
  returning a figure without plots; it reports documents it cannot convert
- a failed Telegram message no longer stops the experiments. Results are written
  before the message is sent
- a short connection problem inside Ray no longer stops a run, which also
  prevented the experiment from finishing
- `SIGTERM` (sent by `kill` and SLURM) stops an experiment as `Ctrl-C` does;
  before, the main process crashed
- on machines with an HTTP proxy, the local traffic of Ray no longer goes through
  it, which filled the output with `HTTP proxy handshake` errors
- an evaluation can be restarted when a custom experiment returned no main loss
  or score for a final run; before, it crashed
- random search samples its configurations with `reproducibility.seed`. Before,
  every launch sampled different ones, so restarting an interrupted search mixed
  the results of different hyperparameters
- metrics whose name contains `main_loss` or `main_score`, such as `domain_loss`,
  no longer stop the evaluation with a `KeyError`
- `config_results.json`, `winner_config.json` and `outer_results.json` contain the
  averages of the main loss and score only once. Before, they were also saved
  under keys such as `avg_validation__loss`
- random search keeps `null` values, such as `scheduler: null`, instead of
  dropping them or crashing
- a DDP run that fails reports the error of the process that failed instead of
  "DDP worker exited early", and a DDP run that is stopped is no longer reported
  as failed
- `SingleGraphSplitter` works with `shuffle: false`
- `DataStreamTrainingEngine` no longer crashes when the first epoch takes more
  than two seconds
- the epoch loss of `AdditiveLoss` is correct when two losses have the same class
  but different arguments; before, the last one was counted twice. Training was
  not affected
- the live display no longer freezes when the final run being viewed fails
- an error while closing the live display is printed; before, it was ignored
- callbacks can read the number of epochs from `state.total_epochs`, which was
  always `-1`

## [1.8.4]

### Changed

- custom plots: a figure is a list of plots (`panels`), each with its own
  data and options; figure layout (columns, size, shared labels and legend,
  shared axis ranges, outer tick labels) lives on the figure. Documents in the
  old format (`plot` at the top level, `views`, `panel_by`) are converted when
  a saved item is opened, or with `mlwiz-plot migrate`
- plot types merged and renamed: `trajectory` → `curves`,
  `endpoint_distribution` → `distribution`, `metric_vs_hyperparameter` and
  `data_scaling` → `sweep`, `pareto_frontier` → `scatter` with `objectives`,
  `model_size` → `summary`
- three-column editor (outline, preview, inspector with Data, Plot and
  Appearance tabs), a list of every changed setting with per-item reset, and
  clicking a series in the preview styles it via `options.series_styles`
- out-of-date checks per plot, from the files each plot actually read
  (including `metrics_data.torch`); **Reload** re-reads only those plots and
  **Update previews** renders only saved items that are new or out of date
- the built-in examples read logged metrics only; imported data is described
  in the docs
- plain-language interface text, checked by a UI test
- dashboard design: one set of tokens for colour, type, spacing, radius and
  motion, with the dark theme as a token swap; no text under 13px at the
  default size, sentence-case labels, one primary and one secondary button,
  one tab indicator, one focus ring on every control, flat surfaces, and
  figure previews kept on white in both themes

### Added

- **Split into panels…** (`mlwiz-plot split`, `POST /api/analysis/split`):
  one plot per quantity, experiment, outer fold, configuration or
  hyperparameter value, with a faceted example figure
- `mlwiz-plot schema` prints the document structure; validation errors name
  the field path and the valid choices
- every plot in a figure keeps its own `description`, a note that is saved
  with the figure but not drawn

### Fixed

- the editor's outline and preview no longer slide over the inspector when
  it wraps below them on narrower windows; a long outline scrolls in its own
  column

## [1.8.3]

### Added

- comparison-table builder: rows are experiments and columns pick what MLWiz
  recorded about them (dataset, data splits, data loader, model and protocol
  properties, final-run or model-selection results and time, hyperparameters
  selected or tried), text typed by hand, and per-cell overrides
- extracted data of every plot, table and figure panel is stored in the
  workspace and reused by Render, also across dashboard restarts; **Refresh
  data** recomputes it, and renders warn when the experiments' results changed
- comparison rows with several labelled experiments read per column; run-ID
  selection, null hyperparameter filters, partial cell overrides, sums, per-run
  ratios of two quantities, unit divisors, `mean (spread)` style and values
  relative to the first row of a group
- shared table presentation schema and editor: column selection/order/labels,
  row filters and search, numeric sorting, grouping, unique-cell pivots,
  transposition, per-column formatting/alignment/highlights and appearance
- generic recorded tables, persistent saved-table thumbnails and PNG/SVG/PDF
  exports; missing-preview jobs now include tables

- per-plot data-column filters for datasets, cohorts and sweep settings, including
  multiple values and clearing selections, plus plot-type controls on grid cards

### Fixed

- comparison tables read each experiment's runs once per render, and endpoint
  reads of stored results no longer load every logged history

- plot-specific controls now live inside their collapsible panel card, separate
  from figure layout; source labels distinguish measurement collections from
  dataset/cohort row filters and search fields fit narrow editors

- figure panels keep independent data selections when switching, saving and
  reopening; delayed dataset responses cannot change another panel's controls
- new grid plots start with an explicit data choice; panel cards offer Edit data,
  searchable datasets and a summary of their selected measurements
- dataset and quantity changes clear only stale data-specific axes and annotations
- coordinate metadata can provide categorical tick labels for reusable datasets

## [1.8.2]

## Added

- editable figure grids built from standard plots, with independent panel controls,
  shared labels, legends and axis limits, and collapsible plot cards
- click-to-style SVG previews for every plot type: object-specific dialogs,
  persistent styles, undo/reset, and consistent PNG, SVG and PDF exports
- saved plot previews, searchable plot/table groups, and server-owned render jobs
  with progress, cancellation and rendering of missing previews
- shared artifact and cached evaluator inputs with declared coordinates,
  sampling units, provenance and uncertainty conventions
- reusable line, point and bar marks, stacked/horizontal bars, individual
  observations, mean overlays, annotations and per-series appearance controls

## Changed

- analysis documents now use native data, view and figure definitions in YAML or
  JSON, replacing the former execution-spec format; older recipes and plugins
  need updating to the new model
- matplotlib and tueplots are installed by default; the plots extra remains an
  empty compatibility alias
- rendered figures default to the colour-blind-accessible Okabe–Ito palette,
  with line/marker distinctions and Cividis for continuous colour maps

## Fixed

- preview matching normalizes equivalent defaults and retains completed previews
- renders survive browser navigation and reloads, and late results cannot replace
  another plot's preview
- stored summaries preserve supplied means, counts and uncertainty without
  inventing observations; sweep coordinates remain paired and nuisance
  replicates are averaged within their declared independent unit
- interactive SVGs are sanitized and clicked-object styles accept only validated
  presentation properties

## [1.8.1]

## Changed

- Custom plots explain empty or failed renders: each field that finds nothing
  in the selected experiments is named with the missing value, the closest
  matches and the run scope that has it (`mlwiz.analysis.diagnose`); routine
  failures say at which stage they happened, and spec errors suggest the
  intended parameter or routine name
- the harness picks best epochs and configurations (`at="max:..."`/`"min:..."`,
  Pareto objectives, the ranking metric and their dashboard defaults) on
  validation data, or training data when there is no validation data, and
  refuses test data

## Fixed

- model-selection `run_<i>_results.dill` files (training, validation, elapsed)
  are read without treating the elapsed time as test results, and the elapsed
  time is kept
- synthetic example model-selection runs no longer contain test results
- the dashboard stays on Custom plots when the page is reloaded or the results
  refresh, instead of returning to the run explorer

## [1.8.0]

## Added

- added `mlwiz.analysis`, a plot and table harness built on a registry of
  named routines; the dashboard, the new `mlwiz-plot` and `mlwiz-table`
  commands and exported Python scripts all call the same routines, so a number
  is computed the same way everywhere
- added built-in routines: training trajectories, endpoint distributions,
  scatter plots, experiment comparisons, metric against hyperparameter,
  heatmaps, Pareto frontiers (any objectives, per-panel, relative to the
  selected configuration), data scaling with power-law fits, and summary,
  ranking, significance, Pareto-front and model-size tables
- added JSON specs that contain no code, saved in a per-results-root workspace
  outside the results folder, with export to PDF, PNG, SVG, PGF, CSV and a
  standalone Python script
- added `--plugins` to load project routines and `register_evaluator` for
  checkpoint re-evaluation that runs only from the command line
- added the dashboard **Custom plots** tab with a template picker (Standard,
  Special and My plots), per-routine help and requirement checks, and fields
  whose choices and defaults are derived from the selected experiments
- added `hp:<name>` quantities that read numeric hyperparameters as values
- added `extract.run_artifacts` to read JSON, JSONL and CSV files that project
  code writes into run folders, with run keys and the usual run selection
- added `mlwiz.analysis.checkpoints` for evaluators: `iter_loaded_runs` and
  `load_run` rebuild each run's model from its recorded configuration, load
  the best or last checkpoint, and give the data loaders of the run's fold
- added `MODEL_ASSESSMENT/experiment_manifest.json`, written at launch, which
  records the data splits file; older experiments are matched by name, and
  `--splits-root` adds search folders to the dashboard
- added synthetic example experiments (`mlwiz-plot examples`), including
  parameter-count metrics and data-fraction runs
- added `mlwiz-plot docs` and the generated routine reference
  `docs/analysis_routines.rst`, plus a guide on why and how to write plugins
- added the `plots` extra (`pip install 'mlwiz[plots]'`) for matplotlib and
  tueplots

## Changed

- moved result-folder discovery and artifact reading shared by the dashboard
  and the harness into `mlwiz.analysis.artifacts`

## [1.7.8]

## Fixed

- used exact Pareto dominance comparisons to prevent cycles for near-equal
  objectives, retaining tolerance only for compromise-distance tie-breaking
- derived dashboard epoch summaries and inferred legacy step boundaries from
  loss/score histories so longer component-value lists do not inflate epochs
- corrected the Pareto tutorial subsection level so the strict Sphinx build
  succeeds in GitHub Actions
- enabled epoch and sampled-step metric persistence in the MLP Pareto example,
  overriding the classification search defaults so dashboard trends are saved

## Added

- added a persistent **Show min/max** checkbox shared by Run Explorer,
  Model Selection Analysis, and Risk Assessment Analysis, marking each displayed
  curve's extrema and listing their values in its legend
- included extrema annotations in generated Python plots for 2D curves,
  3D trends, and combined trajectories, respecting smoothing, aggregation,
  missing samples, and the plotted coordinates
- added opt-in Pareto-frontier model selection for grid and random search,
  supporting any number of validation criteria and selecting an equally
  weighted, normalized ideal-point compromise for final training
- added ordered `pareto_results.md` reports beside `winner_config.json`, with
  the winner first, highlighted frontier members, and all remaining evaluated
  configurations and criterion values
- added a runnable CPU MLP Pareto example at
  `examples/MODEL_CONFIGS/config_MLP_pareto.yml`

## Changed

- ordered dominated configurations in Pareto reports by successive Pareto
  fronts and normalized compromise distance within each front, with an explicit
  front-number column instead of listing dominated configurations by ID
- added structured `classic`, `lexicographic`, and `pareto` selection modes
  while preserving existing criterion lists and legacy main-score selection
- validated selection settings during search initialization and rejected
  Pareto mode for Bayesian search
- bumped the package version to 1.7.8

## [1.7.7]

## Added

- made the dashboard experiment browser horizontally resizable by dragging its
  right edge or using the focused divider’s arrow keys, with a saved width
  preference and bounds that preserve room for dashboard content

- added a dedicated Configuration Space dashboard tab that reconstructs every
  field and distinct value actually materialized within a selected outer fold,
  including fixed settings and lossless nested variants for correlated values
- added a nested YAML view for reconstructed configuration spaces, with YAML
  clipboard copying, live `model_manifest.json` fallback, and queued-
  configuration reporting
- included reconstructed configuration spaces in portable dashboard snapshots
  while retaining compatibility with version-one snapshots created before this
  data was captured
- added a dedicated Risk Assessment Analysis dashboard tab for inspecting the
  loss and score histories of final runs within a selected outer fold
- added per-plot **Aggregated — mean ± std** and **Separate final runs** modes
  for final-run histories, with support for epoch and sampled-step data
- included risk-assessment analysis data in portable dashboard snapshots
- added a deduplicated Telegram warning when a model-selection or final run
  fails, including the affected fold and run identifiers

## Changed

- stored dataset constructor arguments in readable `dataset_kwargs.json` files,
  preserving declarative transform specifications and retaining legacy
  `dataset_kwargs.pt` loading
- kept Risk Assessment Analysis intentionally focused on final-run losses and
  scores, without model-selection hyperparameter or dimensionality controls
- stored risk-assessment and model-selection plot workspaces independently when
  switching between analysis tabs
- reused analysis smoothing, outlier removal, logarithmic scaling, expansion,
  hover readouts, and reproducible Python export for final-run plots
- bumped the package version to 1.7.7

## [1.7.6]

## Added

- added the opt-in `skip_final_training_validation_inference` engine setting
  for reusing early-stopper metrics instead of repeating final training and
  validation inference

## Fixed

- stored final validation loss and score entries in the best-epoch results
  under their `validation_` prefix instead of overwriting `training_` entries

## Changed

- logged the start of final inference on each available training, validation,
  and test split in the experiment log
- upgraded Run Explorer layer/component trend families with a persistent
  Together/Separate control, overlaying related series by their main key by
  default
- kept active hyperparameter-value filters stable across live refreshes that
  temporarily lack complete configuration manifests
- hid dashboard HTTP request logs by default and added the opt-in
  `--show-logs` CLI option
- made `.splits` loading independent of the splitter generator class, using
  explicit sample/node metadata while retaining support for legacy split files
- bumped the package version to 1.7.6

## [1.7.5]

## Added

- added the opt-in `resources.sync_batchnorm` setting for converting BatchNorm
  layers to synchronized BatchNorm before DDP wrapping; it defaults to `false`
  and is supported by grid, random, and Bayesian searches
- added `Min` and `Max` configuration-filter operators for selecting the
  current metric extrema independently within each outer fold, including ties
- added dashed, hoverable epoch-boundary markers to 2D step-mode plots and
  reproducible plot exports, with clearly labeled uniform estimates for legacy
  metric artifacts that predate exact epoch-boundary metadata

## Fixed

- made Hydra-style composition move overridden keys to their latest definition
  position, restoring bottom-to-top grid-variant priority for inline search
  parameters that override values imported through `defaults`

## Changed

- bumped the package version to 1.7.5

## [1.7.4]

## Added

- added shared curve smoothing to Model Selection Analysis trend and combined
  trend plots, including faint raw traces and reproducible plot exports
- added per-sample timestamps to new step histories and displayed them beside
  step IDs in Run Explorer and Model Selection Analysis trend hovers
- added repeatable rectangle zoom with stepwise zoom-out controls to 2D Run
  Explorer and Model Selection Analysis trends

## Fixed

- fixed Operators graph tracing for adaptive ESM models by keeping padding-mask
  handling and amino-acid pooling validation compatible with `torch.export`
- serialized operator-graph tracing and coalesced duplicate browser requests so
  auto-refresh cannot occupy PyTorch's proxy-dispatch tracing slot twice
- prioritized executable ATen operations over parameter placeholders when a
  large operator graph exceeds the dashboard's visible-node limit
- applied configuration filters to Model Selection Analysis plots and exports,
  and made long chart legends vertically scrollable and hover-focusable
- allowed the final configuration-filter condition to be removed without
  automatically recreating a default condition

## Changed

- moved Model Selection Analysis smoothing into a sticky plot-settings bar so
  it remains accessible while scrolling through analysis plots
- bumped the package version to 1.7.4

## [1.7.3]

## Added

- added exact-value configuration filtering for discovered, varying
  hyperparameters, including nested parameters, live run-manifest fallback,
  and mixed metric / hyperparameter AND/OR clauses
- added epoch/step unit selection to Model Selection Analysis trend and combined-trend plots, including sampled-step aggregation, axes, hover values, and reproducible Python exports
- added opt-in 1.5×IQR outlier removal for aggregate Run Explorer views and
  per-plot Model Selection Analysis trends, distributions, and tables, with
  removed-value counts and filtered reproducible exports
- added a default combined view for layer/component trend families, with a
  persistent per-card Together/Separate series control and complete legends
- added dedicated resolved-configuration inspectors when selecting a run or a
  model-selection configuration, including live manifest fallback and automatic
  first-view expansion of nested fields

## Fixed

- shaded and disabled the per-plot unit selector when a trend is available for
  epochs or steps only, while keeping the sole available unit visible
- fixed dashboard log scaling for metrics below one by using a conventional
  base-10 log axis for all-positive plots and an adaptive, data-scaled
  symmetric-log axis whenever zero or negative values are present; Python plot
  exports now use the same selection and threshold
- fixed adaptive/custom plotter integrations so sampled training-batch metrics are flushed before the current epoch finishes, allowing the dashboard to plot available step histories during long-running epochs
- fixed resumed step-wise logging so samples from an incomplete epoch after the last checkpoint are discarded and replaced when that epoch is replayed
- aligned model-selection step aggregates and combined trajectories by their recorded global step numbers instead of their positions in each sampled history

## Changed

- bumped the package version to 1.7.3

## [1.7.2]

## Added

- added opt-in training-step metric histories through `Plotter(store_every_N_steps=N)`; sampled losses and scores are stored with their global optimizer-step numbers while epoch-only logging remains the default
- added an automatic **Epoch / Step** selector to the dashboard run explorer when step histories are present, including true sampled-step axes, hover values, aggregation, and reproducible plot exports
- added a persistent **Smoothing** slider for run charts using TensorBoard-style bias-corrected exponential smoothing, with faint raw traces and raw/displayed data in reproducible plot exports

## Changed

- bumped the package version to 1.7.2

## [1.7.1]

## Added

- added a per-plot **</> Python** action to the dashboard that generates a standalone Matplotlib script containing the displayed plot data and reproducing the corresponding line, uncertainty-band, histogram, violin, heatmap-bar, or 3D visualization with `tueplots`
- added a plot-code configuration dialog with conference and journal bundles, single-column or full-width sizing, PDF/PNG/SVG/PGF output, optional LaTeX rendering, grid/title/legend controls, a live source preview, clipboard copy, and `.py` download
- added Paul Tol colorblind-safe palettes as the default plot-code export schemes, plus additional `tueplots` palettes; plot export preferences persist across browser sessions
- added persistent dashboard font-family and font-size controls that update both interface text and canvas-rendered plot labels dynamically
- all dashboard plot types now use one consistently named **Log scale** based on the sign-preserving log-modulus transform; it supports positive, zero, and negative values in run charts, 2D/3D trends, combined trajectories, histograms, heatmap bars and colors, violins, and generated Python code
- Combined Trends now provide a persistent per-card **Log scale** control that transforms both recorded-quantity axes
- 2D Trend and Metric-vs-Hyperparameter plots can now use **None — average all runs** instead of grouping by a hyperparameter; ungrouped aggregation is unavailable for Combined Trends and all 3D plots

## Changed

- bumped the package version to 1.7.1

## [1.7.0]

## Added

- added a live **Model Selection Analysis** dashboard tab with per-fold hyperparameter grouping, multi-plot trend and best-metric comparisons, automatic layer/component families, independent 2D/3D views, combined trajectories, histogram/heatmap and violin renderings, Markdown export, and persistent interactive plot controls
- added versioned, compressed `.mlwiz` dashboard snapshots for sharing normalized experiment metrics, result metadata, filters, and browser state without sharing the original result directory, checkpoints, or project-specific model classes
- added `mlwiz-dashboard-export` for exporting every experiment under a result root by default, with an optional dashboard path to limit the archive to one containing experiment
- added `mlwiz-dashboard-import` for validating a portable snapshot and serving it through an ad-hoc, read-only local dashboard without extracting files or deserializing Torch/pickle payloads
- added an **Export all** dashboard action and a tutorial guide covering sender/recipient workflows, archive inspection, privacy considerations, scoped exports, and immutable point-in-time behavior
- added Hydra-style modular YAML composition through ordered `defaults` lists, config-group directories, `_self_` ordering, recursive nested defaults, and package overrides (`@package`, `@_here_`, and `@_global_`)
- experiment configs now require structured `dataset`, `resources`, `reproducibility`, `data_loading`, and `experiment` sections plus exactly one `grid`, `random`, or `bayes` section
- `grid`, `random`, and `bayes` support their own local `defaults` lists, keeping model/optimizer/training choices separate from global runtime settings
- config-group files may contain multiple search alternatives; selecting multiple files concatenates all alternatives for grid search and exposes all of them as a categorical dimension for random and Bayesian search
- added modular optimizer examples under `examples/MODEL_CONFIGS/optimizer/`

## Changed

- last and best model checkpoints retain their existing names (`last_checkpoint.pth` and `best_checkpoint.pth`) but no longer contain optimizer, scheduler, or AMP scaler state
- optimizer-related state is now stored in `last_optimizer_checkpoint.pth` and `best_optimizer_checkpoint.pth`, preventing the dashboard and inference-only consumers from loading unnecessary optimizer tensors
- experiment, data-building, and config-duplication entrypoints now resolve modular configurations before use
- random-search and Bayesian-search budgets and Bayesian acquisition controls now live inside their corresponding search sections
- bumped the package version to 1.7.0

## Compatibility

- portable dashboard archives use snapshot format version 1; import validates the format and rejects unsupported versions instead of attempting a best-effort load
- when a separate optimizer checkpoint is absent during resume, MLWiz reads optimizer, scheduler, and scaler state from the model checkpoint, preserving compatibility with checkpoints created by releases up to 1.6.x
- flat pre-1.7.0 experiment configurations are intentionally unsupported and fail with an explicit schema-migration error; data-building configuration files are unaffected

## [1.6.3]

## Added

- added Architecture and Operators views to the Model graph panel; Operators lazily traces the selected checkpoint with `torch.export` and displays its ATen computational graph
- new runs persist a data-free first-forward tensor shape/dtype specification so operator graphs can be generated without storing training examples

## Changed

- Architecture view uses a Model Explorer-style collapsible hierarchy with expand/collapse-all, module search, a flattened leaf view, and block colors based on subtree parameters relative to total model parameters
- Operators view presents a directed module-level execution graph with arrowheads, recursively expandable module boundaries, persisted expansion/zoom/node placement, mouse-wheel zoom, background drag-to-pan, and freely draggable module/operator boxes instead of a flat operator list
- architecture and operator graphs use separate bounded cache entries, so switching views never returns a graph generated for the other mode

## Fixed

- the Model graph panel keeps an independent run selector while metric plots are grouped by inner fold

## [1.6.2]

## Added

- added interactive metric charts with epoch hover values and a symmetric logarithmic scale that supports positive, zero, and negative values
- added per-experiment configuration filters for training or validation metrics, configurable comparison operators, and combined `AND`/`OR` clauses
- added configurable dashboard metric-cache size and automatic refresh interval controls
- added a dashboard cache-reset button that clears in-memory metric histories and cache counters while preserving the configured memory limit
- added dark and day themes, with dark mode as the default
- added a collapsible overview of completed, running, and failed runs plus experiment timing statistics for the selected experiment
- added a collapsible configuration/result inspector with nested structured and raw JSON views
- added a plot mode for grouping model-selection curves by inner fold, with an optional mean ± standard deviation checkbox, plus an all-final-runs aggregation view
- added a sticky plot navigator with fold/run selectors, previous/next controls, focused-first defaults, and a `Show all` override for model-selection configurations
- added a lazy checkpoint-backed Model graph panel with module details, parameter shapes, dynamic run selection, and compatibility fallback for runs created before model manifests
- added per-run Auto/Best/Last checkpoint selection to the collapsed Model graph panel, which now appears directly below configuration statistics
- new runs persist `model_manifest.json` with resolved model reconstruction inputs for checkpoint architecture inspection

## Changed

- the dashboard now loads `metrics_data.torch` files on demand and retains them in a bounded LRU memory cache; a single oversized selection is still loaded but is not retained in the cache
- completed configuration filters use the experiment-selected best metric value, while running configurations use the latest available metric value
- opening an object or array nested beneath `config` in the dashboard inspector now expands its complete descendant tree in one action
- sibling final-run metrics are loaded on demand only when the all-final-runs aggregation view is selected
- running model graphs prefer `last_checkpoint.pth`, completed graphs prefer `best_checkpoint.pth`, and both fall back to the other existing checkpoint without introducing separate checkpoint files
- model graph loading is skipped when the selected checkpoint file exceeds the user-configured dashboard cache ceiling

## Fixed

- dashboard selections, sidebar disclosures, filters, and chart controls now remain stable across automatic refreshes; the day/dark theme choice also persists across browser sessions
- configuration inspector mode, nested disclosures, and scroll position now remain stable across automatic refreshes
- filters with no matching configurations now show an empty result instead of unfiltered configurations
- dashboard configuration counts no longer include final runs
- the central selection prompt is hidden after a configuration or run is opened
- the plot navigator now remains pinned to the top of the viewport while scrolling through charts
- changing the focused inner fold or run no longer resets the chart-page scroll position
- the sticky plot navigator gains a higher-contrast border and shadow while detached from its original page position

## [1.6.1]

## Changed

- `Plotter` now persists metrics every epoch by default to work with the dashboard (we abandoned tensorboard); configure `store_every_N_epochs` to change the interval or set it to `None` to write only on termination

## [1.6.0]

## Added

- new training callback event `on_termination`, dispatched when training ends regularly and when it is interrupted (e.g., CTRL-C / external termination signal)
- `Plotter` now supports `store_every_N_epochs` to flush `metrics_data.torch` every `N` epochs when `store_on_disk=True`
- added unit coverage to verify termination hooks run on both normal completion and interruption
- training logs are now buffered and flushed to `experiment.log` every `N` epochs via `engine.args.store_log_every_N_epochs` (default: `1`), with a forced flush on termination and at training end
- added CLI option `--detailed-gui` to toggle detailed per-run progress UI in non-debug mode; without it, MLWiz keeps the lightweight/global view (detailed GUI disabled). Use it when parallelism is low, otherwise it can spawn many threads
- added `mlwiz-dashboard`, a local web app for browsing model-selection configurations, final runs, epoch metrics, and result metadata

## Changed

- `Plotter` now keeps metrics in memory during epochs and persists them on `on_termination` (or every `N` epochs when configured), instead of writing to disk every epoch by default
- `Plotter` now persists `metrics_data.torch` for MLWiz Dashboard by default

## Removed

- removed the TensorBoard integration and runtime dependency in favor of `mlwiz-dashboard`

## [1.5.3]

## Fixed

- in DDP runs with dynamic architectures (e.g., adaptive width neural networks), epoch-end checkpoint collection now executes model `state_dict()` on all ranks (while keeping disk writes on main rank only) to preserve collective ordering and prevent cross-rank desynchronization/hangs. Indeed, calling `state_dict()` may cause the architecture to resize its width.

## [1.5.2]

## Fixed

- kept optimizer `param_names` metadata aligned when dynamic architectures add, replace, or remove parameters
- optimizer restore now fails clearly when named optimizer metadata is inconsistent, instead of silently falling back to unsafe state mapping

## [1.5.1]

## Added

- Bayesian Optimization search method

## Changed

- checkpoint snapshots now clone model/optimizer/scaler/scheduler payloads to CPU before serialization, reducing transient GPU memory spikes during epoch-end and best-model saves
- checkpoint loading now always maps tensors to CPU first (then moves model weights to the target device), avoiding large direct CUDA allocations during restore/load utilities
- in DDP mode, `batch_size` is now interpreted as the global batch size and divided by world size to build per-rank loaders; non-divisible values now raise a clear error
- optimizer checkpoints now include parameter-name metadata (via `named_parameters`) and optimizer-state restore now remaps by parameter name when possible, while keeping legacy order-based loading for checkpoints without names

## Fixed

- Badge creation in workflow (untested, done with Codex)
- DDP validation/test data loaders are now rank-sharded as well (not only training), by forwarding `ddp_rank`/`ddp_world_size` to eval loader creation
- with rank-sharded DDP evaluation, scalar epoch metrics are now reduced across ranks before returning inference results
- reduced DDP scalar metrics are now always stored on CPU after cross-rank reduction
- uncaught experiment exceptions are now persisted to `<run_folder>/experiment.err` so per-run failures are inspectable from disk in both debug and non-debug execution paths
- added unit tests covering both name-based optimizer-state loading and legacy order-based fallback behavior


## [1.5.0] Pytorch Distributed Data Parallel and Automatic Mixed-Precision Support

## Added

- added Distributed Data Parallel (DDP) training support that is automatically enabled when `device: cuda` and `gpus_per_task` is an integer greater than 1
- added DDP-aware data loading through `DistributedSampler` for training splits, so each rank processes a distinct shard
- added a DDP example configuration file at `examples/MODEL_CONFIGS/config_MLP_ddp.yml` and a lightweight smoke test script at `examples/toy_ddp_training_smoke.py`
- added optional AMP configuration (`engine.args.mixed_precision`, `engine.args.mixed_precision_dtype`) with dotted dtype paths (e.g. `torch.float16`) and autocast support on CUDA/CPU
- added configurable ordered model-selection criteria via `model_selection_criteria` (lexicographic comparison with per-criterion direction)


## Changed

- evaluator/experiment execution now forwards progress and termination signals correctly in both debug and non-debug modes when DDP is active
- distributed helper utilities are now centralized in `mlwiz.training.distributed` for reuse across engine/experiment code paths
- rank-0-only side effects are enforced for distributed runs (logging/progress/checkpoint-related writes), reducing file contention across ranks
- model selection now supports metrics from both loss and score aggregates, and non-main metrics must explicitly specify `source: loss|score`
- configuration validation now raises an error when both `model_selection_criteria` and `higher_results_are_better` are provided
- updated `MODEL_CONFIGS` examples/integration configs and templates to use `model_selection_criteria` as the default specification


## Removed

- Creation of data list at the end of the experiment, which was originally meant to support constructive models which are not frequently used. The overhead in the library is not justified. 

## [1.4.2] Version bump

## Changed

- bumped package version to 1.4.2 in `pyproject.toml`
- bumped docs release version to 1.4.2 in `docs/conf.py`
- improved plotter to allow disabling tensorboard logging and only store metrics on disk

## [1.4.1] Minor fix in toml

## Fixed

- added mlwiz.ui to TOML file
- fixed test due to Torch >= 1.9

## [1.4.0] Refactoring, adding Docstrings, more Tests, improvements

## Changed

- Better handling of terminal reshaping
- Minor refactoring of code in evaluator and progress manager to improve readability.
- Automatic addition of docstrings for all functions using Codex and GPT-5.2
- Replaced asserts with proper error raise
- Imported static variables that are strictly necessary in each file
- Automatic improvement of workflow according to standard practices using Codex and GPT-5.2
- When resuming cached model selection or final runs, recompute elapsed time from the experiment log (falling back to cached value if missing) so durations reflect restarts.

## Fixed

- Minor fix in evaluator for debug mode

## Added

- Automatic addition of tests to cover untested functions using Codex and GPT-5.2

## [1.3.3] Final run resume fix

## Fixed

- Prevent duplicate Ray waitables when skipping cached final runs so restarts no longer fail with `ValueError: Wait requires a list of unique ray_waitables`.

## [1.3.2] Utilities improvements

## Changed

- `create_latex_table_from_assessment_results` does not break if it does not find an experiment's folder
- No need to launch a ray job when resuming only to check if an experimetn has finished. This dramatically accelerates the restart when many configurations are launched, avoid frustrating waitings.

## [1.3.1] Minor fixes

## Added

- more comments in the progress_manager cause the UI code is becoming challenging to parse

## Fixed

- atomic dill save of results
- fixed MLWIZ_RAY_NUM_GPUS_PER_TASK not found by the remote tasks, which caused using more memory than set in the config file
- fixed minor bug of skip-config-ids. The right best config was not selected in this case.
- fixed minor bug in handling best_config ids to display

## [1.3.0] Majorly Improved CLI and Added Statistical Significance Utilities 

## Added

- In non-debug mode, you can now switch between the "global" view and a specific configuration
- Computation of 95% confidence interval in addition to the standard deviation
- Utility computation of statistical significance between models using `mlwiz.evaluation.util.compare_statistical_significance`. See the tutorial for more info.
- Handling termination gracefully via CTRL-C

## Changed

- Handling errors more gracefully in the terminal, can check individual errors in non-debug mode already from terminal
- Using atomic torch save util to save tensorboard logs

## [1.2.7] Out-of-time (OOT) experiments

## Added

- You can now specify the max time (in seconds) for a single experiment run in the configuration file using the key `training_timeout_seconds`. By default, this is clearly disabled (set to -1). This also handles the case when experiments are stopped and resumed (of course, checkpointing has to be enabled otherwise the state is not carried over)

## Fixed

- Updated tutorial

## [1.2.6] Fixes

## Fixed

- Typos in tutorial
- Printing of config_id to be executed in debug mode
- fix in `create_dataframe` utility that was duplicating entries

## [1.2.5] More Utilities, experiment time improvement and fixed file extensions

## Fixed

- the total time taken to run experiments now reads from the `experiment.log` file, to account for multiple restarts 
- fixed the extensions of result files that now use dill rather than torch 

## Added

- New command `mlwiz-config-duplicator.py --base-exp-config <base_exp_config> --data-config-files <data_config_files>"` to duplicate the experiment configuration file of one model across many datasets, using the already defined configuration files.
- New function `mlwiz.evaluation.util.create_latex_table_from_assessment_results` that automatically produces a Latex Table with datasets as columns and models as rows, or viceversa.

## [1.2.4] Minor Fixes

## Added

- `pytest.ini` to resolve warnings at test time

## Changed

- No need to specify a metric name any longer. Now it is taken from the class name directly.

## Fixed

- Changed name of metric from MeanAverageError to MeanAbsoluteError

## [1.2.3] Minor Fixes

## Fixed

- Fixed bug when using `--execute-config-id` and `--skip-config-ids`


## [1.2.2] Aiding Plotting

## Added

- Function `mlwix.evaluation.util.create_dataframe` helps you to convert lists of results for each configuration into a Pandas DataFrame. Now MLWiz depends on Pandas.
- Jupyter notebook `Example Qualitative Analysis and Plots.ipynb` that shows how to use the above function.

## [1.2.1] Refactoring of Evaluator

## Changed

- Simplified the logic of Evaluator to facilitate understanding

## Fixed

- We explicitly list the package modules to allow different top-level folders to coexist.


## [1.2.0 YANKED] More Efficient Graph Dataset Storing/Loading and Minor Improvements

## Requirements

- Pytorch >= 2.5.0
- Pytorch-Geometric >= 2.6.0

## Added

- Automatic check that data splits created by any splitter do not overlap. You can skip this check by passing `--skip-data-splits-check` to `mlwiz-data`
- Added argument `eval_test_every_epoch` to TrainingEngine, which now defaults to False, to avoid evaluating on the test set at every epoch during risk assessment runs. Test metrics must not be checked during training, so this saves time. 
- Added argument `--skip-config-ids` to skip a list of model selection configurations. This might be useful when some configurations are not terminating. So far, we have not added an option to specify outer folds. It should be used sparingly. Cannot be used together with `--execute-config-id`.

## Fixed

- Loading and storing graphs still makes use of `torch.load` and `torch.save`. Relies on PyG defining safe_globals after the recent Pytorch update (2.4)

## [1.1.2] Random Search Fix

## Added

- Now you can execute an arbitrary configuration first in debug mode. Just pass the argument `--debug --execute-config-id [config_id]` to the `mlwiz-exp` command.


## [1.1.1] Random Search Fix

## Fixed

- Random search breaks when you need to pass args to a class


## [1.1.0] Data Augmentation Improvements

## Fixed

- Bug in pre-transform and transform_train/eval not being parsed correctly

## Changed

- Ray always creates a new local instance when initialized, except when working with a cluster of machines.
- DatasetInterface `__init__()` has changed to differentiate between runtime `transform_train` and `transform_eval`. 
  This helps when training vision models that need to perform data augmentation in the training set.
  Note that the `IterableDatasetInterface` has a slightly different logic here than `DatasetInterface`. 
  The latter relies on two custom `SubsetTrain` and `SubsetEval` classes used by the `DataProvider`.

  
## [1.0.1] Improvements

## Changed

- Substituted `torch.load` with `dill` in some places to resolve annoying warnings
- Replaced `data_root` attributes with `storage_folder` for consistency
- Added tests for post-training utilities
- Improvements to workflow files

## Fixed
- 
- Fixed post-training utilities


## [1.0.0] First Release
