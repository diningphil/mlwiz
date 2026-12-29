# Plots and tables

Read this file before producing, changing, or checking any figure, table, or summary number from MLWiz results. Behavior was checked against MLWiz 1.8.4 (commit `07d678790da2922962ab0453e650b8095114854b`) and the fixes that follow it. Where they differ, this file says so; `uv run mlwiz-plot render --help` lists `--strict` when the installed version has those fixes.

- [Rule](#rule)
- [Workflow](#workflow)
- [Document](#document)
- [Choose the right data](#choose-the-right-data)
- [Verify every render](#verify-every-render)
- [Record what the plots need](#record-what-the-plots-need)
- [When no plot type fits](#when-no-plot-type-fits)

## Rule

Use the MLWiz analysis harness (`mlwiz-plot`, `mlwiz-table`, and the dashboard's **Custom plots** tab). Do not write matplotlib, pandas, or `torch.load` code that opens files under the results root. Such code easily mixes model-selection with final runs, averages over unselected configurations, reads the last epoch instead of the best, or uses a different standard deviation, and the resulting figure still looks plausible.

With the harness, a YAML or JSON document states which experiments, runs, epoch, and statistic are shown. The dashboard, commands, and exported scripts render the same document with the same code.

The `panels` document format requires MLWiz 1.8.4 or later. For an older version, propose `uv add "mlwiz>=1.8.4"` and explain that it changes the lockfile; do not fall back to hand-written plotting. Convert documents saved by 1.8.2 or 1.8.3 with `uv run mlwiz-plot migrate old.json --root results`, then check the converted content and the notes on stderr. Versions after 1.8.4 also convert 1.8.0-1.8.1 specs (top-level `routine`, `sources`, and `params`); 1.8.4 itself returns `panels: []` for them and exits successfully, so rewrite them by hand there.

## Workflow

```bash
uv run mlwiz-plot list                       # plot and table types
uv run mlwiz-plot schema                     # document structure
uv run mlwiz-plot schema curves              # options, defaults, and choices of one type
uv run mlwiz-plot docs                       # help, requirements, and pitfalls of every type
uv run mlwiz-plot render figures/validation.yml --root results -o validation.pdf --data validation.csv
uv run mlwiz-table figures/main_results.yml --root results --format latex -o main_results.tex --data main_results.csv
uv run mlwiz-dashboard --logdir results      # interactive editor: Custom plots tab
```

Query the schema instead of guessing option names. The output suffix selects `pdf`, `png`, `svg`, or `pgf`. `mlwiz-plot script` prints an equivalent Python script when one is requested; edit the document, not the script. `mlwiz-plot examples <folder>` writes synthetic experiments for trying a document; never present them as results.

Keep documents under version control, for example in `figures/`. To let the user continue in the dashboard, give them the document and the dashboard command.

## Document

```yaml
name: Validation accuracy of the selected configurations
panels:
  - plot: curves
    data:
      experiments:
        - {path: baseline_v1_MyDataset, label: Baseline}
        - {path: proposed_v1_MyDataset, label: Proposed}
    options:
      scope: model_selection
      winner_only: true
      quantities: [scores:validation_main_score]
      spread: sample_std
```

`path` is relative to `--root` and names the folder that contains `MODEL_ASSESSMENT`. List the results root to get the exact name. A table is a separate document with `table: <type>` in place of `panels`, and `data` and `options` at the top level.

| Question | Type |
| --- | --- |
| How does a logged quantity evolve during training? | `curves` |
| How does one value vary across runs? | `distribution` |
| How does a value depend on one or two hyperparameters? | `sweep`, `heatmap` |
| How do two quantities trade off, with an optional Pareto frontier? | `scatter` with `objectives` |
| Main results, or a custom grid of experiments and properties | tables `summary`, `comparison` |
| Model-selection leaderboard, Pareto members, significance | tables `configuration_ranking`, `pareto_front`, `significance` |

Use `mlwiz-plot split` for one panel per quantity, experiment, outer fold, configuration, or `hp:<dotted.name>`.

## Choose the right data

The harness prevents many mistakes, but a valid document can still answer the wrong question. Set these explicitly, even when the default is right, so the document records the decision:

- `scope`: `final_runs` for performance claims, `model_selection` for search behavior. Model-selection runs have no test results.
- `winner_only`, `configs`, `where`, `group_by`: in `model_selection` scope, every configuration is pooled unless you filter or group. In `sweep` and `heatmap`, hyperparameters you neither filter nor group by are averaged over.
- `at`: `best` is the checkpoint MLWiz chose. `max:<quantity>` and `min:<quantity>` use validation data, or training data if there is none; test data is refused. Never work around that refusal.
- `spread`: `std` is the population value (`ddof=0`), `sample_std` uses `ddof=1`; `sem` and `ci95` differ again. State the choice and what varies (runs, seeds, or outer folds) in the caption.

Quantity names select the source:

| Name | Meaning |
| --- | --- |
| `scores:validation_main_score` | per-epoch history; non-curve plots read it at epoch `at` |
| `result:test_main_score` | final value of each run |
| `assessment:test_main_score` | stored risk-assessment mean and spread over outer folds |
| `derived:parameter_count`, `derived:best_epoch` | computed from checkpoints and logs |
| `hp:optimizer.args.lr` | numeric hyperparameter |

The rules in [integrity.md](integrity.md) also apply to figures: do not choose a quantity, run, or fold because its plot looks better, and do not use test plots to revise the model.

## Verify every render

**Exit code 0 does not mean the figure is correct.** Invalid options and test-based selection fail with an error, but a missing experiment or quantity only prints a `warning:` on stderr and still writes a figure, possibly an empty one. Pass `--strict` when the installed version has it: the command then exits with status 1 and writes nothing if there is any warning. For each render:

1. Read stderr and resolve every warning. Do not redirect it away. Warnings name the missing value and suggest close matches.
2. Pass `--data` and inspect the CSV: expected `source` values, `scope`, folds, configurations, number of runs, and `quantity`. Columns vary by type.
3. Compare at least one number with MLWiz's own record, for example `assessment_results.json` for test performance.
4. Open the image and check that every expected series is present.
5. In a `summary` table, give distinct `column_labels` to quantities that share a display name, such as `assessment:test_main_score` and `scores:test_main_score`. In 1.8.4 they otherwise collapse into one column without a warning; later versions add the namespace to the label.

If data is missing, report that. Never fill the gap with invented, hard-coded, or example values. Hand off the document, the render command, and the exported CSV together with the figure.

## Record what the plots need

Decide on the figures before a long run, because histories cannot be recovered afterwards:

- `curves` needs `metrics_data.torch`. Epoch losses and scores are always recorded. For step-level curves, use `mlwiz.training.callback.plotter.Plotter` with `store_every_N_steps`.
- Model-size plots: log a metric returning the parameter count, or use `derived:parameter_count`.
- Data-scaling plots: make the data amount a hyperparameter, such as `data_fraction`, then use `sweep` with `fit: power_law`.

Render the planned documents on the debug run to find missing quantities before the full search.

## When no plot type fits

Use the first option that works:

1. Another option of an existing type, or several panels in one figure.
2. `mlwiz-plot import-input` for existing external data, such as published numbers. It validates a CSV against a schema and keeps its checksum.
3. An evaluator, to measure something on trained models (for example, accuracy under distribution shift). Decorate a function of `run` with `@evaluator` from `mlwiz.analysis` and return a dictionary of numbers, or rows with `by=[...]`. Load the file with `--plugins my_plots.py`. The built-in plots show it with `data: {evaluation: my_plots.function}`. Evaluating on test data is a final-assessment step, not a design aid.
4. `@plot(evaluator)` on a function of `(ax, data)`, when no built-in plot draws the rows as needed, and `@figures` to install the documents of the project in the dashboard.
5. `register_plot` or `register_table`, for a general type that reads histories or model selection. Read data only through `mlwiz.analysis.extract`, compute statistics with `mlwiz.analysis.aggregate`, and draw with the helpers in `mlwiz.analysis.render`. Use `extract.run_artifacts` for files that project code wrote into run folders.

Test plugins and evaluators like other extensions. Follow the "Extending" section of the [analysis documentation](https://mlwiz.readthedocs.io/en/stable/analysis.html) and the installed source.
