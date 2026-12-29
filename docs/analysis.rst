Plots and tables
================

``mlwiz.analysis`` turns MLWiz result folders into figures and tables for a
paper. The dashboard's **Custom plots** tab, the ``mlwiz-plot`` and
``mlwiz-table`` commands and exported Python scripts all read the same
documents and call the same code, so a number shown in the dashboard is
computed exactly like the one in the paper.

Five words are enough to describe everything:

**Figure**
    One image for the paper. It holds one or more plots arranged in a grid.
**Plot**
    One panel of a figure: a plot type (curves, scatter, heatmap, ...), the
    data it reads and its options.
**Table**
    A table document, rendered on its own.
**Data**
    What a plot or table reads: experiments from the results folder, or data
    imported into the workspace.
**Saved item**
    A figure or table saved in the workspace, with the preview of its last
    render.

Plotting is included in the default installation::

    pip install mlwiz

Quick start
-----------

Every plot and table type ships examples that run on a small synthetic result
tree::

    mlwiz-plot examples /tmp/mlwiz_examples          # build the synthetic tree
    mlwiz-plot list -v                               # plot and table types with their options
    mlwiz-plot schema curves                         # options of one type
    mlwiz-plot render figure.yaml --root RESULTS -o figure.pdf --data figure.csv
    mlwiz-table table.yaml --root RESULTS --format latex --caption "Main results"

In the dashboard, open **Custom plots** and click **New figure**, or open
**Examples** and pick one. Examples run on synthetic experiments; **Use my
experiment** applies the open example to the experiment selected in the
sidebar.

The editor
----------

The editor has three columns:

**Outline** (left)
    The figure and its plots, in order. Select the figure to edit its layout
    and paper style, or a plot to edit that plot. The selected plot has
    buttons to move it, duplicate it, hide it or remove it. **Add plot**
    appends a plot that starts from the selected plot's data. **Split into
    panels…** replaces the selected plot with one plot per value of a
    grouping (see `Splitting a plot into panels`_).
**Preview** (middle)
    The rendered figure. **Render** draws it; **Render on every change**
    redraws after each edit. **Save** updates the saved item and **Save as
    new** keeps a copy. Downloads offer PDF, PNG, SVG, PGF, the data as CSV
    and a Python script. **Document (JSON)** shows the document being edited,
    with a copy button.
**Inspector** (right)
    The settings of the selection, in tabs. For a plot: **Data** (experiments,
    imported data, row filters), **Plot** (plot type and what to plot) and
    **Appearance** (axes, marks, colours, which elements to show). For the
    figure: layout and paper style. **Your changes**, under Appearance, lists
    every setting that differs from the defaults, each with a reset button.

Click a curve, point series, bar, label, tick, legend or background in the
preview to change its style. Clicking a series edits that series wherever it
is drawn in the plot (colour, line width, line style, marker, opacity, its
name in the legend, or hiding it); other objects are styled one by one. These
edits are stored in the document like any other option (see `Appearance`_).

Fields offer only values present in the selected experiments: the quantities
they log, their data splits, outer folds, configurations and hyperparameters.
Fields you have not set follow these experiments, for example the validation
main score for curves or the hyperparameter that looks like a data amount for
a sweep. When you change experiments, values you set are kept while they are
still valid. Switching the plot type keeps the data, the style and every
option with the same name and type. When a plot cannot be drawn with the
selected data, the **Plot** tab says what is missing.

When a plot shows nothing, or less than expected, the warnings below the
preview say why (:func:`mlwiz.analysis.diagnose.explain`). Each warning names
the field, the missing value, the closest matches, and the other run scope
when the value exists only there.

Figure documents
----------------

A figure is a list of plots. Each plot has its own data, so a single figure
can combine different experiments, plot types and quantities:

.. code-block:: yaml

    name: Accuracy over training and against size
    description: Validation curves of two models; test accuracy against parameters of three.
    columns: 2
    style:
      bundle: neurips2024
      width: full
    panels:
      - plot: curves
        data:
          experiments:
            - {path: fixed_mlp, label: Fixed}
            - {path: adaptive_mlp, label: Adaptive}
        options:
          quantities: [scores:validation_main_score]
          title: Validation accuracy
      - plot: scatter
        data:
          experiments: [fixed_mlp, adaptive_mlp, adaptive_mlp_large_data]
        options:
          x_quantity: scores:test_Parameters
          y_quantity: scores:test_main_score
          xscale: log
          title: Test accuracy and size

Figure fields:

``name``, ``description``
    Shown in the saved list; they do not change the image.
``columns``
    Plots per row. A figure with one plot ignores it.
``size``
    ``[width, height]`` in inches; by default the paper style sets it.
``xlabel``, ``ylabel``
    One label shared by the whole figure, instead of one per plot.
``legend``
    ``each`` (every plot draws its own), ``shared`` (one legend for the
    figure) or ``none``.
``sharex``, ``sharey``
    The same x or y range on every plot.
``outer_labels``
    Tick labels only on the outer plots of the grid.
``style``
    The paper style: venue ``bundle``, ``palette``, ``width``,
    ``height_scale``, ``usetex`` and ``grid``.
``objects``
    Clicked-object styles that belong to the figure (shared labels, the
    shared legend).
``panels``
    The plots. Each one has ``plot``, ``data``, ``options`` and optionally
    ``description`` (notes kept with the plot, not drawn), ``show`` (``{title: false, legend: false, ...}``), ``visible: false`` to
    keep it in the document without drawing it, and ``objects``.

``data`` selects experiment folders relative to the results root (paths that
leave the root are rejected), imported data (``artifact``), or what one of your
functions measures on those experiments (``evaluation``), optionally with a
``coordinate`` and ``where`` row filters. ``options`` are the documented
options of the plot type; ``mlwiz-plot schema <type>`` lists them.

Tables are separate documents:

.. code-block:: yaml

    table: summary
    name: Main results
    data:
      experiments: [fixed_mlp, adaptive_mlp]
    options:
      quantities: [result:test_main_score]
    presentation:
      caption: Test accuracy (mean ± std over outer folds)

YAML and JSON are equivalent and neither contains code, so the dashboard can
render documents received from a browser safely. Unknown fields, plot types,
options and values outside an option's choices are refused with the path of
the field and the valid choices, for example::

    panels[1]: options: Parameter 'spread' must be one of ['std', 'sample_std',
    'sem', 'ci95', 'minmax', 'none', 'stored']; got 'sd'.

Splitting a plot into panels
----------------------------

A comparison that repeats over a grouping (one panel per quantity, per
experiment, per outer fold, per configuration or per hyperparameter value) is
made by splitting a plot. **Split into panels…** in the outline, or::

    mlwiz-plot split figure.yaml --panel 0 --by hp:optimizer.args.lr --root RESULTS

replaces the plot with one plot per value. Each new plot is an ordinary plot
whose data or options select that value, so it can be edited, restyled or
removed on its own afterwards. The figure gets a shared legend, tick labels on
the outer plots only and, unless the split is by quantity, the same y range on
every plot. The **Examples** gallery has "Validation accuracy per learning
rate", which is this document after splitting by ``hp:optimizer.args.lr``:

.. code-block:: yaml

    name: Validation accuracy per learning rate
    columns: 2
    legend: shared
    sharey: true
    outer_labels: true
    panels:
      - plot: curves
        data: {experiments: [adaptive_mlp]}
        options:
          scope: model_selection
          quantities: [scores:validation_main_score]
          group_by: [hp:hidden_units]
          where: {optimizer.args.lr: 0.001}
          title: lr = 0.001
      - plot: curves
        data: {experiments: [adaptive_mlp]}
        options:
          scope: model_selection
          quantities: [scores:validation_main_score]
          group_by: [hp:hidden_units]
          where: {optimizer.args.lr: 0.01}
          title: lr = 0.01

Each plot type lists what it can be split by (``split_by`` in ``mlwiz-plot
list -v``); ``hp:<name>`` works for every hyperparameter that varies across
the selected runs.

Appearance
----------

Appearance is decided in four layers, each overriding the one before:

1. The figure's paper ``style``: venue, width, palette, LaTeX text, grid.
2. A plot's ``options``: axis ranges, scales and labels, marks, spread,
   legend placement.
3. ``options.series_styles``: one entry per series, keyed by its name in the
   legend, with ``color``, ``marker``, ``linestyle``, ``line_width``,
   ``marker_size``, ``opacity``, ``mark``, ``label`` (its new legend name) and
   ``visible``.
4. ``objects``: styles of single clicked objects (a tick label, an
   annotation, a bar).

.. code-block:: yaml

    options:
      series_styles:
        Adaptive:
          color: '#0072B2'
          marker: o
          line_width: 1.8
        Fixed:
          label: Fixed width

Styles use `tueplots <https://github.com/pnkraemer/tueplots>`_ bundles and
the Okabe–Ito colour-blind-safe palette by default, or a Paul Tol palette. The
palette also sets Matplotlib's colour cycle, so plugin plots using
``ax.plot`` inherit it. Line styles and markers distinguish series beyond
colour; continuous images default to Cividis. The Okabe–Ito colours follow
Color Universal Design (https://jfly.uni-koeln.de/color/), with yellow last
for white figures.

Changing appearance never re-reads the experiments: axis limits, scales,
labels, legend and styles are redrawn from the data already read.

For agents and scripts
----------------------

The editor is a view of the document; everything it does is available without
it:

``mlwiz-plot schema``
    The document structure as JSON: figure, plot and table fields, the plot
    and table types, data fields, style fields and split options.
    ``mlwiz-plot schema <type>`` prints the options of one type with their
    defaults, choices and help.
``mlwiz-plot split``, ``mlwiz-plot migrate``
    Split a plot into panels; convert a document saved by an older MLWiz.
``mlwiz-plot render``, ``mlwiz-plot script``, ``mlwiz-table``
    Render a document, print a Python script that renders it, render a table.
``--strict``
    With ``mlwiz-plot render`` and ``mlwiz-table``: exit with status 1 and write
    nothing when the render gives a warning. Without it, missing experiments or
    quantities are reported on stderr and the output, possibly empty, is still
    written.
``mlwiz-plot docs``
    The help of every plot and table type as reStructuredText
    (:doc:`analysis_routines`).

Errors name the field that is wrong and the valid choices, so a document can
be fixed without reading the source. The dashboard API takes the same
documents: ``POST /api/analysis/render {document}`` and
``POST /api/analysis/split {document, panel, by}``.

Older documents (a single ``plot`` at the top level, ``views``, ``panel_by``
options, or the ``routine`` specs of 1.8.0 and 1.8.1) are converted when a saved item is opened, and the
editor shows what changed. Files outside the workspace are converted with
``mlwiz-plot migrate``; the renderer refuses the old format.

Stored data and out-of-date plots
---------------------------------

The data a plot or table reads is stored in the workspace (``data/``) and
reused by later renders, also after restarting the dashboard. Each plot of a
figure is stored separately, together with the size and modification time of
every file it read (``metrics_data.torch``, ``run_*_results.dill``,
``config_results.json``, ...). When one of these files changes, only the plots
that read it are out of date: the editor marks them in the outline and offers
**Reload**, which reads just those plots again. **Read the experiments
again**, in the Data tab, re-reads the selected plot unconditionally.

Saved items
-----------

Saved items, imported data and stored data live in a workspace tied to the
results root, by default ``~/.cache/mlwiz/workspaces/<hash of the root>/``.
Override it with ``--workspace`` or ``MLWIZ_WORKSPACE_HOME``; a workspace
can never be placed inside the results root. Saved item ids use lowercase
letters, digits, ``-`` and ``_``.

The saved list groups figures and tables and is searchable by name,
description, plot type and data. Each item shows the preview of its last
render. **Update previews** renders, one at a time on the server, the items
that have no preview or whose stored data is out of date. Each preview appears
as soon as it is done. Renaming an item or editing its
description keeps its preview; any change to its data or appearance hides the
preview until it is rendered again.

Renders run on the dashboard server: switching plots or reloading the browser
does not stop them, and the editor and saved list reconnect to them. Both show
what is being done (evaluating run 4 of 20, reading plot 3 of 12, drawing), the
elapsed time and **Cancel**. What you render in the editor goes before an update
of the previews. Jobs are kept while the dashboard runs; restarting the server
interrupts active jobs, and keeps the runs that they had evaluated.

Reading the experiments
-----------------------

Data splits stay apart as in MLWiz. Model-selection runs (inner folds) have
training and validation results only; test results come from final runs,
``outer_results.json`` and ``assessment_results.json``. Everything that picks
a best epoch or configuration (``at="max:..."``/``at="min:..."``, Pareto
objectives, the ranking metric and their defaults) uses validation data, or
training data when the experiments have no validation data; test data is
refused (:func:`mlwiz.analysis.extract.check_selection`). ``at="best"`` reads
the checkpoint MLWiz chose during training.

Quantities are named ``namespace:name``:

``group:name``
    A per-epoch history stored in ``metrics_data.torch`` (or
    ``best_checkpoint.pth``), for example ``scores:validation_main_score`` or
    ``width:total_width``. Wildcards such as ``width:*`` are accepted.
    Histories logged under a slashed key (``width/total_width``) get the same
    name as grouped ones.
``result:<split>_<metric>``
    Final values from ``run_<i>_results.dill``, for example
    ``result:test_main_score``.
``derived:parameter_count``, ``derived:best_epoch``, ``derived:epochs``, ``derived:elapsed_seconds``
    Properties computed from checkpoints and logs.
``assessment:<split>_<metric>``
    Aggregates from ``assessment_results.json``.
``hp:<dotted.name>``
    A numeric hyperparameter read as a value, so a learning rate or a data
    fraction can be an axis or a Pareto objective.

Endpoints of histories are read at an epoch chosen with ``at``: ``best``,
``last``, an epoch number, or ``max:<quantity>`` / ``min:<quantity>``, the
last epoch where that history reaches its extremum. All quantities of a run
are then read at that same epoch.

Plots that read runs accept ``scope`` (``final_runs`` or
``model_selection``), ``outer_folds``, ``configs`` and ``where``, a mapping
from hyperparameter to required value such as ``{"optimizer.args.lr": 0.01}``.

The extractors in :mod:`mlwiz.analysis.extract` return tidy
:class:`pandas.DataFrame` objects with the run keys ``source``, ``scope``,
``outer_fold``, ``config``, ``inner_fold`` and ``run``; hyperparameters are
joined as ``hp.*`` columns. :mod:`mlwiz.analysis.aggregate` provides means
with ``std`` (``ddof=0``, as MLWiz reports), ``sample_std`` (``ddof=1``),
``sem``, ``ci95`` or ``minmax`` spreads, smoothing and Pareto ranks (with the
dominance rule of MLWiz Pareto model selection). The data download of a
figure has a ``panel`` column, the 1-based position of the plot.

Files your own code writes into run folders (a JSONL log, a CSV of probe
results) are read with :func:`mlwiz.analysis.extract.run_artifacts`::

    extract.run_artifacts(source, "distribution_shift/log.jsonl", scope="final_runs")

It selects runs like the other extractors, parses JSON, JSONL and CSV, and
returns one row per record with the run keys. It refuses paths that leave the
run folder.

Result files are only read. Pickled run results are loaded with a restricted
unpickler that accepts containers, numbers and tensors; checkpoints are loaded
with ``torch.load(weights_only=True)``.

The data splits file of an experiment is recorded in
``MODEL_ASSESSMENT/experiment_manifest.json``; for older experiments it is
matched by name (``<dataset>_outer<K>_inner<J>.splits``) under ``DATA_SPLITS``
folders next to the results, or under ``--splits-root`` folders.

What to log for common figures
------------------------------

The plots read what MLWiz stores; they do not reconstruct project-specific
quantities. Three common figures need one extra thing at training time:

Model size (``summary`` tables, Pareto objectives, size scatter plots)
    Log a metric that returns the number of parameters of the model, for
    example a metric named ``Parameters`` returning
    ``sum(p.numel() for p in model.parameters())``. It then appears as
    ``scores:validation_Parameters`` and ``result:test_Parameters_score``.
    Without it, ``derived:parameter_count`` counts the tensors of the best
    checkpoint.
Data scaling (``sweep`` with ``fit: power_law``)
    Add a hyperparameter that sets the amount of training data of each run,
    such as ``data_fraction: [0.125, 0.25, 0.5, 1.0]``, and apply it in the
    data provider.
Pareto frontiers (``scatter`` with ``objectives``, ``pareto_front`` table)
    Any two or more quantities can be objectives, each with ``min`` or
    ``max``. Model-selection runs show the whole search.

``mlwiz-plot examples FOLDER`` writes experiments that have all three
(``scaling/*`` holds the data-fraction runs).

Tables
======

Shared presentation
-------------------

Every table type accepts the same optional ``presentation`` block. Data and
statistics stay in ``data`` and ``options``; presentation selects, orders and
renames columns, filters and sorts rows, groups and pivots them, formats
numbers and mean/spread pairs, highlights extrema, transposes, and sets the
caption, font size and row spacing::

    table: records
    data:
      artifact: comparison
    presentation:
      columns: [Model, Dataset, Accuracy]
      labels: {Accuracy: "Validation accuracy (%)"}
      sort: [{column: Accuracy, direction: descending}]
      formats:
        Accuracy: {decimals: 1, highlight: max, align: right}
      caption: Recorded comparison
      striped: true

In the editor, open a column to show or hide, reorder, rename, filter or
format it. A percentage format multiplies by 100. Pivots require unique
row/column pairs and never average stored values. Exports include PNG, SVG,
PDF, HTML, Markdown and LaTeX; the CSV data download keeps the source rows.
Image previews show at most 80 rows and image downloads at most 500, with a
note when rows are cut; text and data exports keep every row.

``mlwiz.analysis.tables.import_records(workspace, name, dataframe,
provenance)`` imports a table of text and numbers (for example published
results) for the ``records`` table.

Building rows and columns
-------------------------

In the ``comparison`` table each row is an experiment and each column picks
one thing MLWiz recorded about it, or text typed by hand. **Add row** and
**Add column** build it; a column's value is chosen from what the first row's
experiment provides:

- **Dataset**: dataset class, samples, input features, target dimension,
  storage folder and dataset getter.
- **Data splits**: splits file, splitter, outer/inner folds, seed,
  stratification, shuffling, ratios and training/validation/test samples.
- **Data loader**: class, batch size, shuffling and its arguments.
- **Model** and **Protocol**: model class, training engine, configurations
  tried, runs per configuration and final runs per outer fold.
- **Results**: final-run or model-selection metrics, time and size
  (``derived:`` quantities) and logged histories at their best or last epoch.
- **Hyperparameters**: the value selected for the final runs, or every value
  tried in model selection.
- **Typed by hand**: text or the row name.

Properties are read from the selected configuration,
``model_manifest.json``, ``experiment_manifest.json`` and the data splits
file. A property an experiment did not record is reported as unavailable::

    table: comparison
    options:
      rows:
        - id: moons
          name: Moons
          data:
            experiments: [fixed_mlp]
          cells: {type: Synthetic}
      columns:
        - {id: dataset, name: Dataset, value: {kind: row_label}}
        - {id: type, name: Type, value: {kind: text}}
        - {id: samples, name: Samples, value: {kind: property, path: dataset.samples}}
        - id: accuracy
          name: Test accuracy
          value:
            kind: metric
            quantity: result:test_main_score
            scope: final_runs
            spread: sample_std
        - id: widths
          name: Widths tried
          value: {kind: hyperparameter, path: hidden_units, values: tried}

A row may hold several labelled experiments, for instance the fixed and
adaptive model trained on one dataset; a column's ``experiment`` picks one
label, so a single row fills a column per model::

    rows:
      - id: dilbert
        name: Dilbert
        data:
          experiments:
            - {path: MLP/mlp_fixed_Dilbert, label: Fixed}
            - {path: MLP/mlp_soap_Dilbert, label: SOAP}
        cells:
          soap: {runs: [2, 6, 7]}
    columns:
      - {id: dataset, name: Dataset, value: {kind: row_label}}
      - {id: fixed, name: Fixed, value: {kind: metric, quantity: result:test_main_score, experiment: Fixed}}
      - {id: soap, name: SOAP, value: {kind: metric, quantity: result:test_main_score, experiment: SOAP}}

A cell override without ``kind`` changes only the listed settings of its
column's value, here the final runs averaged for one cell. Metric values also
accept ``statistic: sum``; ``per``, another quantity dividing each run's value
before aggregation; ``divide_by``, a unit divisor; ``style: "()"`` for
``mean (spread)``; and ``relative_to``, a column whose text groups rows, which
divides each value by that of the group's first row. Metric cells reject test
metrics in model-selection scope. Unavailable cells keep a diagnostic, or fail
the render with **Stop on unavailable cells**.

Imported data
=============

The examples and the dashboard gallery read what experiments logged. Data that
already exists elsewhere (a CSV of measurements, published summaries) can be
imported into the workspace, where it is stored as a CSV with a JSON schema.
To measure something new on your trained models, see `Extending`_.

The plot and table types that read imported data are ``curves``, ``scatter``,
``distribution``, ``sweep``, ``heatmap``, ``summary`` and ``pareto_front``.
Grouping, aggregation, styles, axes and exports work as for experiments.

Observations
------------

A CSV row has ``source``, ``scope``, ``outer_fold``, ``run``, ``quantity`` and
``value``, plus every declared coordinate, group and nuisance replicate column.
For model-selection scope, supply ``config`` and ``inner_fold`` too. Final-run
identifiers are positive integers. Coordinates and groups must be present and
numeric values finite.

The schema declares ``version: 1``, ``kind: observations``, ``coordinates`` and
``groups`` (names mapped to ``{type: number|string}``), and ``quantities``
(quantity names mapped to ``label``, ``unit``, ``split`` and ``direction``).
Test quantities cannot appear in model-selection observations.

Declare ``sampling_unit`` (default ``["source", "outer_fold", "run"]``; it must
keep source and outer fold) and nuisance measurements such as pruning seeds in
``replicates``. Duplicate rows are rejected. Nuisance replicates are averaged
within each sampling unit and setting before anything else, so ten pruning
seeds of one trained model remain one observation. Scatter pairs quantities at
identical run, coordinate and group keys; missing points are not interpolated.

Precomputed summaries
---------------------

Use ``kind: summary`` with columns ``mean``, ``n``, ``spread_type`` and
``spread_value`` instead of ``run`` and ``value``. ``spread_type`` is ``std``,
``sample_std``, ``sem``, ``ci95`` (half-width) or ``none``. The ``summary``
table keeps the supplied values, refuses rows that would need averaging
summaries, and refuses a different spread type; ``spread: none`` hides the
stored uncertainty.

Importing and selecting
-----------------------

``examples/ANALYSIS_INPUTS`` has a complete CSV, schema and figure. Import
with::

    mlwiz-plot import-input FILE.csv --name NAME --schema SCHEMA.json --root RESULTS --workspace WORKSPACE

The file path and checksum are kept as provenance. A plot selects the imported
data in its ``data`` block:

.. code-block:: yaml

    panels:
      - plot: curves
        data:
          artifact: compression
          coordinate: fraction
          where: {method: soft}
        options:
          quantities: [result:test_accuracy]

In the editor, **Data source** in the Data tab appears when the workspace has
imported data; row filters (**Keep only rows where**) list the declared
columns. A document contains references, not rows, so share the workspace
together with the document. Re-importing invalidates stored data through its
checksum.

Extending
=========

Why plot types and plugins
--------------------------

Figures and tables for a paper are produced by many hands over many months:
several people, and coding agents that start every session without memory of
the previous one. If each writes its own script, the same number gets computed
in slightly different ways (``ddof=0`` here and ``ddof=1`` there, the best
epoch in one plot and the last in another, model-selection runs mixed with
final runs) until the paper's figure and table disagree. Going through one
registry avoids this:

- **One implementation per plot type**, tested once and reused by the
  dashboard, the commands and exported scripts.
- **The document records the decision**: plot type, data and every option,
  so a later session can re-render the same figure or change one option.
- **Help and requirements travel with the type**: the dashboard shows them to
  people, ``mlwiz-plot docs`` and ``mlwiz-plot schema`` to agents.
- **Results stay read-only**: saved items and evaluator output go to the
  workspace.

A plugin is a Python file loaded with ``--plugins``; MLWiz itself does not
change. A type that takes its quantities and hyperparameters as options belongs
in MLWiz, where every project benefits; keep in a plugin only what depends on
your project. When your results lack what a general type needs (a
parameter-count metric, a data-amount hyperparameter), record it in the next
runs.

Your own measurements and plots
-------------------------------

Write plain functions with three decorators (:doc:`custom_plots_tutorial` introduces
them step by step):

.. literalinclude:: ../tests/analysis/plugin_example.py
   :language: python

and start the dashboard with the file, or with an importable module::

    mlwiz-dashboard --logdir RESULTS --plugins my_plots.py
    mlwiz-plot render figure.yaml --root RESULTS --plugins my_plots.py

The dashboard installs the figures in **Saved** and updates them in the
background: it calls the evaluators they need on every run, shows the progress,
and draws each figure as soon as its data is ready.

``@evaluator``
    A function that MLWiz calls once per final run. Return a dictionary of
    numbers. To return several rows, give a list of dictionaries, a dictionary
    of lists or a ``DataFrame``, and name in ``by=[...]`` the columns that say
    *what* each row is. All other columns are measured numbers; ``None`` means
    that there is no number. Gradients are disabled.

    An evaluator has no parameters. Return every setting as rows, and choose
    among them with ``where`` in the figure.
``@plot(evaluator)``
    A function that draws the rows of that evaluator on ``ax``. ``data`` is a
    ``DataFrame`` with the columns you returned, and ``source`` (the name of the
    experiment), ``outer_fold`` and ``run``. Every other argument needs a
    default value and becomes an option in the dashboard: ``Literal`` gives a
    list of choices. Paper style, axis limits, labels, scales, title and legend
    are already options of every plot.
``@figures``
    A function that receives the paths of all experiments and returns or yields
    figures and tables, in the format of `Figure documents`_. Figures that you edit in
    the dashboard are kept; the others follow the plugin. A figure that you
    delete comes back at the next launch, until you remove it from the plugin.

The first line of a docstring is the title, the rest is the description. The
registered name is ``<top package>.<function>``, such as ``my_plots.gap_bars``;
a function in ``project/analysis/plots.py`` is called ``project.<function>`` if
``project`` is a package.

Many figures need no ``@plot``: ``curves``, ``scatter``, ``distribution``,
``sweep``, ``heatmap`` and ``summary`` show any evaluator. Columns in ``by`` that
contain numbers are coordinates (the x axis of ``curves`` and ``sweep``), those
that contain text are groups:

.. code-block:: yaml

    panels:
      - plot: distribution
        data:
          evaluation: my_plots.accuracy
          experiments: [fixed_mlp, adaptive_mlp]
          where: {split: test}
        options: {quantity: accuracy}

In the editor, choose them under **Data source** in the Data tab.

What a run gives you
~~~~~~~~~~~~~~~~~~~~

Everything is loaded when you first use it, so an evaluator that only reads
``run.results`` never loads a model.

``run.model``
    The model built from the run's configuration, with its checkpoint loaded, in
    evaluation mode.
``run.loaders(batch_size=None, shuffle=False)``
    The data of the run's fold: ``training``, ``validation`` and ``test`` of
    the outer split for final runs, ``training`` and ``validation`` of the
    inner fold for model-selection runs.
``run.results``
    The final metrics, such as ``test_main_score``.
``run.config``, ``run.epoch``, ``run.checkpoint``
    The configuration, the checkpoint's epoch and its path.

``@evaluator(...)`` also accepts ``scope="model_selection"``,
``checkpoint="last"``, ``device="cuda"`` and ``prepare``: a function of
``(model, config)`` that runs before the checkpoint is loaded, for models that
need setup before their state can be restored (for example an optimizer attached
to a model that grows). :func:`~mlwiz.analysis.checkpoints.configured_optimizer`
builds the optimizer that the configuration declares::

    def prepare(model, config):
        model.set_optimizer(checkpoints.configured_optimizer(model, config))

When evaluators run
~~~~~~~~~~~~~~~~~~~

The rows of every run are stored in the workspace as soon as they are ready. Only
new runs are evaluated, and an interrupted evaluation continues where it stopped.
At launch, and with **Update previews**, runs are evaluated again when their files
changed (the checkpoint, the results, the configuration) or when the file of the
evaluator changed. MLWiz does not notice changes in other modules that it imports.
Keep slow evaluators in a file of their own, so that editing a plot does not
evaluate them again. Restart the dashboard after editing a plugin.

Runs without a checkpoint are skipped with a warning, and a plot without any
trained run stays empty.

Evaluators run inside the dashboard process, which then loads your models. Only
the code that you pass with ``--plugins`` runs: a document received from a
browser can name registered functions, but not contain code.

To test an evaluator, call it on a run
(``tests/analysis/test_checkpoints.py`` trains an MLP on fake MNIST for two
epochs) or on any object with the attributes that it uses. The synthetic
experiments of ``mlwiz-plot examples`` have results, but no model class.

Adding a general plot or table type
-----------------------------------

The built-in types also read histories, model selection and hyperparameters, and
offer only what the chosen experiments contain. To add a type like these, register
an options dataclass, a ``data`` function that returns a ``DataFrame`` (stored per
plot) and a draw function, as in ``mlwiz/analysis/routines.py``:

1. Run ``mlwiz-plot list -v`` and check that no existing type, or a new option
   of one, already does what you need.
2. Declare options with :func:`mlwiz.analysis.registry.param`. Inherit
   :class:`~mlwiz.analysis.registry.AxesParams` for plots and use
   :class:`~mlwiz.analysis.selection.SelectionParams` fields if the type reads
   runs. Mark options that only change appearance with ``stage="draw"``; set
   ``derive`` so the editor offers only values present in the experiments and
   ``default_from`` to follow a suggested default.
3. Write the ``data`` function with :mod:`mlwiz.analysis.extract` and
   :mod:`mlwiz.analysis.aggregate`; do not open files under the results root
   yourself. Files read through the extractors are tracked, which is what
   makes out-of-date detection work.
4. Draw with :func:`~mlwiz.analysis.render.new_figure` (so the plot can be a
   panel of a figure), :func:`~mlwiz.analysis.render.apply_axes` and
   :func:`~mlwiz.analysis.render.finish_legend`.
5. Register it with :func:`~mlwiz.analysis.registry.register_plot`, a
   ``category``, ``help`` built with
   :func:`~mlwiz.analysis.registry.routine_help`, ``requires`` and at least one
   template that renders on the synthetic experiments.

Tables register with :func:`~mlwiz.analysis.registry.register_table`; their
format function returns a DataFrame of display strings, and
:func:`~mlwiz.analysis.render.mark_bold` marks cells for emphasis.

Code structure
--------------

Python, under ``mlwiz/analysis``:

``documents.py``
    The document model: parsing and validation with field paths, the schema,
    identity of a document for previews, ``split_panel`` and ``migrate``.
``registry.py``, ``routines.py``, ``tables.py``, ``comparison.py``
    Plot and table types and their options.
``selection.py``
    Which runs a plot, table or table cell reads.
``render.py``, ``panels.py``, ``interaction.py``
    Reading data for each plot (with tracked files), drawing, and arranging
    plots on one canvas.
``extract.py``, ``aggregate.py``, ``inputs.py``
    Reading experiments, statistics, and imported data.
``plugins.py``, ``evaluations.py``, ``checkpoints.py``
    The decorators for project plots, running evaluators and storing their rows,
    and rebuilding trained models.
``workspace.py``, ``jobs.py``, ``progress.py``
    Saved items, stored data and previews; background jobs and their progress.

The dashboard API is ``mlwiz/ui/analysis_api.py``. In the browser
(``mlwiz/ui/web_assets``), ``custom_plots.js`` holds the editor state and
wires together small modules: ``analysis_documents.js`` (filling and
compacting documents), ``analysis_outline.js`` (the outline and figure
settings), ``analysis_data.js``, ``analysis_fields.js`` and
``analysis_appearance.js`` (the inspector tabs and the list of changes),
``analysis_interaction.js`` (clickable previews), ``analysis_jobs.js``
(progress of background jobs, update previews), and ``analysis_tables.js`` with
``analysis_table_builder.js``.

Run the browser tests with ``npm ci --prefix tests/ui --ignore-scripts`` and
``node --test tests/ui/*.cjs``. ``tests/ui/test_ui_text.cjs`` keeps internal
words out of the interface text.
