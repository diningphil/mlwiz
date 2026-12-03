Plots and tables
================

``mlwiz.analysis`` turns MLWiz result folders into figures and tables through a
registry of named *routines*. The dashboard's **Custom plots** tab, the
``mlwiz-plot`` and ``mlwiz-table`` commands and exported Python scripts all call
the same routines, so a number shown in the dashboard is computed exactly like
the one in a paper table.

Plotting is included in the default installation::

    pip install mlwiz

Quick start
-----------

Every routine ships an example that runs on a small synthetic result tree::

    mlwiz-plot examples /tmp/mlwiz_examples          # build the synthetic tree
    mlwiz-plot list -v                               # routines and parameters
    mlwiz-plot schema trajectory                     # parameters of one routine
    mlwiz-plot render view.yaml --root RESULTS -o figure.pdf --data figure.csv
    mlwiz-table view.yaml --root RESULTS --format latex --caption "Main results"

In the dashboard, open **Custom plots** and click **Choose plot**. The
picker shows every template rendered on the synthetic experiments, grouped by
category: **Standard** holds the MLWiz routines, **Special** holds plugin
routines and checkpoint evaluators, **My plots** your saved items. Cards whose
requirements the selected experiments do not meet say why. Axis limits,
scales, labels and the legend are re-rendered without re-reading results; data
parameters (quantities, scope, grouping) re-extract and are cached.

Extracted data is stored in the workspace (``data/``) for each plot, table and
figure panel, so **Render** — also after restarting the dashboard — reuses it
instead of reading the experiments again. **Refresh data** reads the
experiments again and replaces the stored copy. When the result files of the
experiments changed since the data was stored (new or rerun runs), the render
says so; the status line tells whether the data was stored or just fetched.

Every routine has a help panel (what it shows, what it needs, how to plot it,
common pitfalls); the :doc:`analysis_routines` lists the same text with every
parameter.

Fields follow the experiments
-----------------------------

The editor derives its choices from the selected experiments
(:func:`mlwiz.analysis.context.experiment_context`): the quantities they log,
their data splits, outer folds, configuration ids and hyperparameters (with the
values they take and whether they vary). Fields you have not edited take
defaults from that context, for example the validation main score for a
trajectory or the numeric hyperparameter that looks like a data amount for a
scaling plot. When you change experiments, values you set are kept while they
are still valid; an invalid value is replaced and restored as soon as it is
valid again. Switching to another plot keeps the experiments, the style and any
field with the same name and type.

The experiment summary also shows the data splits file. Experiments launched
with this MLWiz version record it in
``MODEL_ASSESSMENT/experiment_manifest.json``; for older ones it is matched by
name (``<dataset>_outer<K>_inner<J>.splits`` with the experiment's outer-fold
count and the dataset name in the experiment folder name) under ``DATA_SPLITS``
folders next to the results, or under ``--splits-root`` folders.

When a plot or table shows nothing, or less than expected, the warnings below
the preview say why (:func:`mlwiz.analysis.diagnose.explain`). Every field that
names something in the experiments (a quantity, hyperparameter, outer fold,
configuration, metric, grouping or hyperparameter filter) is checked against
the selected experiments, and each warning names the field, the missing value,
the closest matches, and the other run scope when the value exists only there.
A routine that fails reports the stage (reading the experiments, drawing or
laying out the table) with the same reasons; ``mlwiz-plot`` prints them too.

Data splits stay apart as in MLWiz. Model-selection runs (inner folds) have
training and validation results only; test results come from final runs,
``outer_results.json`` and ``assessment_results.json``. Everything that picks
a best epoch or configuration (``at="max:..."``/``at="min:..."``, Pareto
objectives, the ranking metric and their defaults) uses validation data, or
training data when the experiments have no validation data; test data is
refused (:func:`mlwiz.analysis.extract.check_selection`). ``at="best"`` reads
the checkpoint MLWiz chose during training. Checkpoint loaders of a model-selection
run return only its inner training and validation sets.

Quantities named ``hp:<dotted.name>`` read a numeric hyperparameter as if it
were a logged value, so a learning rate or a data fraction can be an axis or a
Pareto objective.

Recording what the general routines need
----------------------------------------

The routines read what MLWiz stores; they do not reconstruct project-specific
quantities. Three common figures need one extra thing at training time:

Model size (``model_size`` table, Pareto objectives, size scatter plots)
    Log a metric that returns the number of parameters of the model, for
    example a metric named ``Parameters`` that returns
    ``sum(p.numel() for p in model.parameters())`` (or the count of active
    parameters for a model that grows or prunes). It then appears as
    ``scores:validation_Parameters`` and ``result:test_Parameters_score``.
    Without it, ``derived:parameter_count`` counts the tensors of the best
    checkpoint.
Data scaling (``data_scaling``)
    Add a hyperparameter that sets the amount of training data of each run,
    such as ``data_fraction: [0.125, 0.25, 0.5, 1.0]``, and apply it in the data
    provider. The routine plots a quantity against it, one line per model, and
    can fit a power law.
Pareto frontiers (``pareto_frontier``, ``pareto_front``)
    Any two or more quantities can be objectives, each with ``min`` or ``max``.
    Model-selection runs show the whole search; ``relative`` rescales both
    axes by the configuration MLWiz selected.

``mlwiz-plot examples FOLDER`` writes experiments that have all three
(``scaling/*`` holds the data-fraction runs), so you can try the routines
before changing your own code.

Data model
----------

Quantities are named ``namespace:name``:

``group:name``
    A per-epoch history stored in ``metrics_data.torch`` (or
    ``best_checkpoint.pth``), for example ``scores:validation_main_score`` or
    ``width:total_width``. Wildcards such as ``width:*`` are accepted.
``result:<split>_<metric>``
    Final values from ``run_<i>_results.dill``, for example
    ``result:test_main_score``.
``derived:parameter_count``, ``derived:best_epoch``, ``derived:epochs``, ``derived:elapsed_seconds``
    Properties computed from checkpoints and logs.
``assessment:<split>_<metric>``
    Aggregates from ``assessment_results.json``.

Histories logged under a slashed top-level key (``width/total_width``) get
the same id as grouped ones (``width:total_width``).

Files that your own code writes into run folders (a JSONL trajectory, a CSV of
probe results) are read with :func:`mlwiz.analysis.extract.run_artifacts`::

    extract.run_artifacts(source, "distribution_shift/trajectory.jsonl", scope="final_runs")

It selects runs like every other extractor (scope, ``outer_folds``,
``configs``), parses JSON, JSONL and CSV, and returns one row per record with
the run keys, the file's path inside the run (``artifact``) and the record's
position (``record``). Nested objects become dotted columns. It only reads, and
it refuses paths that leave the run folder.

The extractors in :mod:`mlwiz.analysis.extract` return tidy
:class:`pandas.DataFrame` objects with the run keys ``source``, ``scope``,
``outer_fold``, ``config``, ``inner_fold`` and ``run``. Scopes are
``final_runs`` and ``model_selection``. Hyperparameters are joined as ``hp.*``
columns. :mod:`mlwiz.analysis.aggregate` provides means with ``std``
(``ddof=0``, as MLWiz reports), ``sample_std`` (``ddof=1``), ``sem``, ``ci95``
or ``minmax`` spreads, smoothing and Pareto ranks (using the same dominance
rule as MLWiz Pareto model selection).

Endpoints of histories are read at an epoch chosen with ``at``: ``best`` (the
best checkpoint), ``last``, an epoch number, or ``max:<quantity>`` /
``min:<quantity>``, the last epoch where that history reaches its extremum.
All quantities of a run are then read at that same epoch, for example
``at="max:scores:validation_MulticlassAccuracy"``.

Routines that read runs accept ``outer_folds``, ``configs`` (model-selection
configuration ids) and ``where``, a mapping from hyperparameter to required
value such as ``{"theta_prior_scale": 10}``.

Result files are only read. Pickled run results are loaded with a restricted
unpickler that accepts containers, numbers and tensors and refuses anything
else; checkpoints are loaded with ``torch.load(weights_only=True)``.

Analysis documents
------------------

A document describes a plot, a table, or a figure containing several plot views.
The dashboard, saved items, renderer and CLI use this same structure. A data
selection names experiment results, imported measurements or cached evaluator
output. A view chooses a registered definition and its options. A figure adds
layout and shared defaults.

.. code-block:: yaml

    plot: trajectory
    name: Width over training
    description: Mean learned width and uncertainty across trained models.
    data:
      experiments:
        - path: adaptive_mlp
          label: Adaptive MLP
    options:
      quantities: [width:total_width]
      ymin: 0
    style:
      bundle: neurips2024
      width: half

YAML and JSON are equivalent authoring choices; neither contains executable
code. Parsing creates native Data, View and Figure objects. It does not
translate to another configuration language. Routine options become the
registered parameter dataclass, shared defaults are resolved once, and the same
objects reach data preparation and drawing.

Sources are experiment folders relative to the results root; paths outside the
root are rejected, as are unknown routines, unknown parameters and values
outside a parameter's choices. Styles use `tueplots <https://github.com/pnkraemer/tueplots>`_
bundles, the default Okabe–Ito colour-blind-accessible palette, and the optional
Paul Tol palettes. The selected palette also controls Matplotlib's automatic axes
colour cycle, so project routines using ordinary ``ax.plot`` or ``ax.scatter``
inherit the same colours. Line styles and the built-in routines' markers provide
additional distinctions beyond colour; continuous images default to Cividis.
An explicit palette in a saved document is retained. Re-render existing previews to
apply renderer changes.

The Okabe–Ito colours follow Color Universal Design
(https://jfly.uni-koeln.de/color/), with yellow placed last for white figures.

Workspaces
----------

Saved items, evaluator outputs and caches live in a workspace tied to the
results root, by default ``~/.cache/mlwiz/workspaces/<hash of the root>/``.
Reopening the dashboard on the same folder shows the same saved items. Override
the location with ``--workspace`` or the ``MLWIZ_WORKSPACE_HOME`` environment
variable. A workspace can never be placed inside the results root.

After a plot is rendered in the dashboard, its saved-list entry and **My plots**
card show the last rendered preview. Previews persist in the workspace across
dashboard restarts; browsing saved plots does not rerun them. Changing the saved
rendering parameters or style hides the old preview until that plot is rendered again. Previews are
snapshots of the last render, not a live view of results that may still change.

The Saved List panel offers **Render all** to render its saved plots and tables
one at a time. A progress bar and item count track completed renders, and plot
previews update as each render finishes. Failures are listed individually while
the queue continues. **Cancel** stops the remaining queue after the active
render finishes; completed previews are retained.

Use **Render missing previews** to resume after cancellation: it queues only saved
plots without a cached preview and skips tables. Preview matching expands default
parameters and styles and normalizes source labels, so equivalent imported and
editor-generated specs share the same image. Name and notes changes do not
invalidate a preview; actual data or appearance changes do.

Render work is owned by the dashboard server. Switching panels or plots, or
reloading the browser, does not stop an active render or saved queue. The editor
reconnects to its matching render and the Saved List reconnects to the latest
queue, including progress and cancellation controls. Press **Render** to request
a fresh render rather than reuse a completed result. Jobs are retained while the
dashboard process runs (up to 32 completed jobs); restarting the server interrupts
active jobs. Saved preview images remain in the workspace.

Why routines and plugins
------------------------

Figures and tables for a paper are usually produced by many hands over many
months: several people, and increasingly coding agents that start every
session without memory of the previous one. If each of them writes its own
script, the same number gets computed in slightly different ways: another
cohort folder, ``ddof=0`` here and ``ddof=1`` there, the best epoch in one plot
and the last in another, model-selection runs mixed with final runs. Nobody
notices until the paper's figure and table disagree.

The harness avoids this by making every output go through one registry:

- **One implementation per figure.** A routine is written once, tested once
  and reused by the dashboard, ``mlwiz-plot``/``mlwiz-table`` and exported
  scripts. An agent asked for "the Pareto plot again, on the new runs" reuses
  ``pareto_frontier`` instead of writing a new script.
- **A spec records the decision.** The JSON spec names the routine, the
  experiments and every parameter, so a later session (human or agent) can
  re-render exactly the same figure, see how it was made, or change one
  parameter. Specs contain no code, so the dashboard can render specs received
  from a browser safely.
- **Help and requirements travel with the routine.** ``help``, ``requires``
  and ``derive`` say what a figure shows, what the experiments must contain and
  which values are valid. The dashboard shows them to people; ``mlwiz-plot
  docs`` and ``mlwiz-plot schema`` show them to agents, which then do not need
  to guess metric names or reverse-engineer result folders.
- **Results stay read-only.** Routines only read results; saved items and
  evaluator outputs go to the workspace, so no session can corrupt an
  experiment.

Plugins keep this contract for project-specific figures. A plugin is an
ordinary Python module that registers routines when it is imported with
``--plugins``; MLWiz itself does not change. Before writing one, ask whether
the figure is general: a routine that takes its quantities, hyperparameters
and objectives as parameters belongs in MLWiz, where every project benefits.
Put in a plugin only what depends on your project's own artifacts, such as a
file format your models write. When your results lack what a general routine
needs (a parameter-count metric, a data-amount hyperparameter), record it in
the next runs rather than special-casing the routine.

Adding a routine
----------------

Project routines live in a plugin module that is imported with
``--plugins``::

    mlwiz-dashboard --logdir RESULTS --plugins myproject.analysis
    mlwiz-plot render view.yaml --root RESULTS --plugins myproject.analysis

A routine is a parameter dataclass, a ``data`` function that returns a
DataFrame (cached on the data-stage parameters) and a draw function:

.. literalinclude:: ../tests/analysis/plugin_example.py
   :language: python

To build one:

1. Run ``mlwiz-plot list -v`` and check that no existing routine, or a new
   parameter of one, already does what you need.
2. Create a module importable from your project, for example
   ``src/myproject/analysis.py``, and name routines ``myproject.<name>``.
3. Declare the parameters as a dataclass. Inherit
   :class:`~mlwiz.analysis.registry.AxesParams` for plots and use
   :class:`~mlwiz.analysis.routines.SelectionParams` fields if the routine reads
   runs, so scope, outer folds, configurations and ``where`` work as elsewhere.
4. Write the ``data`` function with :mod:`mlwiz.analysis.extract` and
   :mod:`mlwiz.analysis.aggregate`. Do not open files under the results root
   yourself: MLWiz artifacts have dedicated extractors, and files your code
   writes are read with :func:`~mlwiz.analysis.extract.run_artifacts`. If
   something cannot be read through these functions, extend them instead of
   working around them. The function should return tidy rows; the result is
   cached and exported as CSV.
5. Write the draw function with :func:`~mlwiz.analysis.render.new_figure`,
   :func:`~mlwiz.analysis.render.apply_axes` and
   :func:`~mlwiz.analysis.render.finish_legend`.
6. Register it with a category, help, requirements and at least one template
   that renders on the synthetic experiments (``mlwiz-plot examples``). Extend
   your test data if the synthetic experiments lack what the routine needs.
7. Check it: ``mlwiz-plot docs --plugins myproject.analysis`` for the help
   text, ``mlwiz-plot render`` on a document, and a test like
   ``tests/analysis/test_render.py::test_documented_plugin_registers_and_renders``.
8. Save the documents of reported figures next to the manuscript, together with
   the ``--data`` CSV.

Guidelines:

- Declare every option with :func:`mlwiz.analysis.registry.param`; mark options
  that only change appearance with ``stage="draw"``.
- Inherit :class:`~mlwiz.analysis.registry.AxesParams` for plots and call
  :func:`~mlwiz.analysis.render.apply_axes` so axis controls work.
- Prefix project routine names (``project.``) and prefer adding a parameter to
  an existing routine over writing a near-copy. A general routine belongs in
  MLWiz; keep in a plugin only what depends on your project's own artifacts.
- Give the routine a ``category`` (one of
  :data:`~mlwiz.analysis.registry.CATEGORIES`), ``help`` built with
  :func:`~mlwiz.analysis.registry.routine_help`, ``requires`` (for example
  ``{"artifact": "my_folder/*.jsonl"}`` or ``{"quantity_like": ["*parameters*"]}``)
  and one or more ``templates``. Plugin routines are listed under **Special**.
- Set ``derive`` on a parameter so the editor offers only values present in
  the selected experiments (``quantities``, ``histories``, ``hyperparameters``,
  ``groupings``, ...), and ``default_from`` to follow a context default
  (``selection_score``, ``data_hyperparameter``, ...). Use ``section`` and the
  routine ``layout`` to group fields under data, runs, axes and appearance.
- ``mlwiz-plot docs --plugins myproject.analysis`` prints the reference of
  your routines.
- In panel grids, call :func:`~mlwiz.analysis.render.outer_labels` so axis
  labels appear only on the outer panels.
- Tables register with :func:`~mlwiz.analysis.registry.register_table`; their
  format function returns a DataFrame of display strings, and
  :func:`~mlwiz.analysis.render.mark_bold` marks cells for emphasis. The
  built-in ``summary`` table can pivot sources labelled ``"Dataset / Model"``
  into rows and columns with ``label_split`` and print ``mean (std)`` with
  ``spread_format="()"``.

Checkpoint re-evaluation
------------------------

Routines that need to load models and data (for example, accuracy under a
distribution shift) are split in two. An *evaluator*, registered with
:func:`~mlwiz.analysis.registry.register_evaluator`, runs only from the command
line, where the user decides to execute it::

    mlwiz-plot evaluate project.shift_accuracy --root RESULTS --source my_exp \
        --params '{"shift": 0.5}' --plugins myproject.analysis

It writes a CSV and its metadata to the workspace. Plot routines read the
stored output with :meth:`mlwiz.analysis.render.Context.evaluation`; when it is
missing, the dashboard shows the exact command to run. The dashboard therefore
never imports model code or loads full pickles, so a document received from a
browser cannot execute arbitrary code.

Loading models and data
^^^^^^^^^^^^^^^^^^^^^^^

Evaluators rebuild runs with :mod:`mlwiz.analysis.checkpoints` instead of
re-implementing it. Every MLWiz run records its configuration, which includes
the model class and hyperparameters and the dataset, data provider and loader
settings, and its input and target dimensions (``model_manifest.json``).
:func:`~mlwiz.analysis.checkpoints.iter_loaded_runs` yields every run of an
experiment, selected like :func:`~mlwiz.analysis.extract.iter_runs`, as a
:class:`~mlwiz.analysis.checkpoints.LoadedRun`:

``run.model``
    The model built from the run's configuration with the ``best`` or
    ``last`` checkpoint loaded, on the requested device, in evaluation mode.
``run.loaders(batch_size=None, shuffle=False)``
    The data of the run's fold: ``training``, ``validation`` and ``test`` of
    the outer split for final runs, ``training`` and ``validation`` of the
    inner fold for model-selection runs. Batches come in a fixed order.
``run.keys()``
    The run-identity columns to put in every output row, so plots can join the
    output with other extractors.
``run.config``, ``run.epoch``, ``run.checkpoint``
    The configuration, the checkpoint's epoch and its path.

Data providers are built only when ``loaders()`` is called and are shared by
the runs of a fold. Relative storage and splits paths are resolved against
the current folder and ``data_root`` (the folder the experiment was launched
from). For a single run, use :func:`~mlwiz.analysis.checkpoints.load_run`.

Some models need setup that the project's training code normally does before
their state can be restored, for example a model that grows or prunes layers
and needs its optimizer attached. Pass ``prepare(model, config)``; it runs after
the model is built and moved to the device and before the checkpoint is
loaded. :func:`~mlwiz.analysis.checkpoints.configured_optimizer` builds the
optimizer the run's configuration declares::

    def prepare(model, config):
        model.set_optimizer(checkpoints.configured_optimizer(model, config))

    runs = checkpoints.iter_loaded_runs(ctx, source, prepare=prepare)

.. literalinclude:: ../tests/analysis/evaluator_example.py
   :language: python

Testing an evaluator
^^^^^^^^^^^^^^^^^^^^

Test in two steps. First, call the evaluator directly on a small real
experiment; ``tests/analysis/test_checkpoints.py`` builds one (an MLP on fake
MNIST, two epochs, about ten seconds) and checks that the rebuilt model has
exactly the stored weights, that the loaders follow each run's fold, and that
the example evaluator gives plausible accuracies::

    routine = registry.get("project.test_accuracy", registry.EVALUATOR)
    ctx = render.Context(sources=[extract.Source("mlp", experiment)], root=root)
    frame = routine.render(ctx, registry.parse_params(routine.params, {}))

Then run it through the command line and read the stored output back the way a
plot does, with the same parameters (defaults included, since they are part
of the stored output's key)::

    mlwiz-plot evaluate project.test_accuracy --root RESULTS --source mlp_FakeMNIST \
        --plugins myproject.analysis
    ctx.evaluation("project.test_accuracy", {"split": "test", "checkpoint": "best", "device": "cpu"}, source)

The synthetic experiments of ``mlwiz-plot examples`` contain checkpoints but
no model class, so they only test reading checkpoint tensors.


Stored inputs
=============

Existing routines can consume a versioned DataFrame contract from either an
imported artifact or a cached evaluator result. Importing supplies data that
already exist; evaluating explicitly computes new measurements, potentially
loading checkpoints. Both write the workspace's CSV + JSON format. A dashboard
render only reads it. It never runs an evaluator.

Supported routines are ``trajectory``, ``scatter``, ``endpoint_distribution``,
``metric_vs_hyperparameter``, ``data_scaling``, ``heatmap``, ``summary`` and ``model_size``.
Grouping, aggregation, styles, axes and exports remain in the existing routines.
Precomputed summaries are limited to ``summary`` and ``model_size`` tables.

Observations
------------

A CSV row has ``source``, ``scope``, ``outer_fold``, ``run``, ``quantity`` and
``value``, plus every declared coordinate, group and nuisance replicate column.
For model-selection scope, supply ``config`` and ``inner_fold`` too.
Final-run identifiers are positive integers; missing configuration and inner-fold
identifiers are valid for final runs. Coordinates and groups must be nonmissing.
Numeric values and numeric coordinates must be finite.

The companion schema declares ``version: 1``, ``kind: observations``,
``coordinates`` and ``groups`` (names mapped to metadata with ``type`` equal to
``number`` or ``string``), and ``quantities`` (quantity IDs mapped to metadata).
Metadata can include ``label``, ``unit``, ``split`` and ``direction``.
Test quantities cannot appear in model-selection observations.

Declare ``sampling_unit`` explicitly: the default is
``["source", "outer_fold", "run"]``. It must retain source and outer fold.
Declare nuisance measurements such as pruning seeds in ``replicates``.
The importer rejects duplicate run/coordinate/group/replicate/quantity rows.
Before using ordinary routines, the adapter averages nuisance replicates within
each declared sampling unit and sweep setting. Thus ten pruning seeds for one
trained model remain one independent observation. Nuisance replicates are
averaged equally; other weighting or reductions must be made explicit in a
producer and recorded in provenance.

Every sweep dimension must be declared. Select the trajectory x coordinate in
the input reference; other coordinates remain available for grouping/filtering.
Scatter pairs quantities at identical run, coordinate and group keys.
Use groupings or input filters to choose the intended cohort: pooling several
settings changes what a reported mean and spread describe.
Missing points are not interpolated.

Precomputed summaries
---------------------

Use ``kind: summary`` and columns ``mean``, ``n``, ``spread_type`` and
``spread_value`` instead of ``run`` and ``value``. Retain source, scope, outer
fold, quantity and declared dimensions. ``spread_type`` is ``std`` (population
SD), ``sample_std`` (sample SD), ``sem``, ``ci95`` (symmetric 95% interval
half-width) or ``none``. ``spread_value`` is the nonnegative width around the
mean and ``n`` is a positive integer. Sample SD requires at least two
observations. State the sampling unit in the schema and calculation method in
provenance, especially for SEM and confidence intervals.

The summary routine preserves supplied values. It rejects rows that would
require averaging summaries and rejects a different requested spread type.
Select row groupings that identify each stored summary, or filter the input.
Choosing spread ``none`` hides stored uncertainty without converting it.

Import, select and reproduce
----------------------------

``examples/ANALYSIS_INPUTS`` provides a complete CSV/schema/spec template.
Import with::

    mlwiz-plot import-input FILE.csv --name NAME --schema SCHEMA.json --root RESULTS --workspace WORKSPACE

The original file path and checksum are retained as provenance; imported data
live outside the read-only result tree. Select stored measurements in a native
view's data selection::

    plot: trajectory
    data:
      artifact: compression
      coordinate: fraction
      where: {method: soft}
    options:
      quantities: [result:test_accuracy]

For cached evaluator output use evaluation instead of artifact, and supply its
parameters and experiment selection in data. Opening a view never runs an
evaluator. The dashboard's Data selector lists available stored measurements.

CLI render and script commands accept --workspace. Share workspace data with
the document: a document contains references, not the measurement rows.

Reimporting invalidates the in-memory data cache through its content hash.
Saved image previews represent the last explicit render.

Readable views and combined figures
===================================

An analysis document describes what you want to show. It can be YAML or JSON.
A **view** selects data and a plot or table definition. A **figure** arranges
plot views on one vector canvas. A **saved item** retains that document; its
preview is the last rendered output. An **evaluator** produces measurements
that views can read.

Use one plot with grouping or panel controls when the comparison is uniform.
Use a figure with several views when panels need different plot types or
different selections. Common tasks are examples and presets of these reusable
views; they need not introduce new plotting implementations.

A two-panel figure is written as::

    name: Accuracy and capacity
    description: Compare learning curves with final model quality and size.
    data:
      experiments: [fixed_mlp, adaptive_mlp]
    columns: 2
    size: [9, 4]
    views:
      - plot: trajectory
        options:
          quantities: [scores:validation_main_score]
      - plot: scatter
        options:
          x_quantity: derived:parameter_count
          y_quantity: result:test_main_score

For one view, omit the views list and write plot or table at the top level.
Options are the selected definition's documented parameters. Data can select
experiments, an artifact, or an evaluation with its parameters. A stored input
may also specify a coordinate and where filters. Artifact and evaluation are
mutually exclusive.

Every view owns its data selection. Figure-level data is a shorthand for
initializing views without their own selection; the dashboard expands it into
independent per-view data before editing and saving. Selecting a different
dataset, coordinate or quantity in one panel leaves other panels unchanged.
Views may reuse the same immutable dataset while choosing different measurements.
Figure-level style remains a shared default, with per-view overrides.
Size is [width, height] in inches; columns sets the maximum panels per row.

The dashboard's Figure layout section creates a grid from the current view.
Add plot creates a blank panel with an explicit data choice; Duplicate copies
the selected panel's settings independently. Open a panel card to edit its data, quantities, axes and appearance inside
that card. Collapsing the card hides its controls. Figure layout contains only
shared figure settings.
Change its plot type with Choose plot. Render, Save and Download apply to the
full figure; unconfigured panels display a data-selection prompt.
Each plot card also has a Plot type selector. **Measurement source** chooses
a collection of recorded measurements or evaluator output; row filters such as
**Benchmark dataset** select values within that source. Inside each panel, **Filter measurements** exposes the selected input's declared data columns, such as dataset,
cohort and sweep settings. Add, remove or change filters without editing YAML;
**Choose several** selects multiple values. Available choices include values
outside the current filter, so a dataset selection can always be replaced.
These filters belong to the plot's data block and work with every supported
plot type. Replacing the source clears incompatible old row filters; when the
new input contains only a different run scope, the editor selects that scope.

Changing data clears obsolete axis labels, ranges and annotations in that panel,
while retaining general appearance settings. Coordinate metadata may supply
tick labels, for example dataset names at numeric positions.
The configuration preview and clipboard use the readable view vocabulary.
A combined example is available in Examples.

The same files work with mlwiz-plot render, mlwiz-plot script and mlwiz-table.
For example::

    mlwiz-plot render examples/ANALYSIS_INPUTS/combined.yaml --root RESULTS -o combined.pdf

Each panel uses the original registered data and drawing routines, drawing into
a supplied SubFigure. No plot images are pasted into the output. Data export
includes figure_view, a one-based panel index, to identify each panel's rows.
Figure composition currently accepts plot views; tables remain separate saved
items. Plugins support composition by creating their canvas with new_figure(ctx).

Code structure
--------------

documents.py owns the native model, validation, shared defaults and document
identity. render.py prepares data and draws a view; figures.py supplies panel
canvases to those same view routines. inputs.py adapts stored measurement tables
at the data boundary; filesystem extractors read only actual experiments.
workspace.py stores named items and rendered previews.

jobs.py owns server-side execution, reuse, cancellation and retention.
analysis_api.py handles dashboard requests. In the browser,
analysis_documents.js hydrates and compacts the same native structure,
analysis_jobs.js watches saved render queues, and custom_plots.js binds
the editor and picker. The active panel is a reference into the editor document,
so panel changes do not require copying between two configuration models.

This redesign deliberately removes the former version/kind/routine/sources/params
execution-spec format. Saved items contain a document. Existing recipe files
must use plot/table/data/options; there is no compatibility translation in the
renderer or editor.

Interactive grids
-----------------

Create grid turns the current plot into the first ordinary view of a figure.
Add plot chooses another standard plot, or reuse a saved plot from the picker.
Each card can be expanded, edited, duplicated, reordered or hidden. Collapsing
a card changes only the editor; Show plot controls whether it is rendered.

Figure controls include columns, physical canvas size, shared x/y labels,
one shared legend and optional common axis limits. Each plot can independently
show or hide its title, labels, tick labels and legend. Shared axes require one
axis per view, with matching scales and directions. Data and plot options stay
editable through the normal editor when a card is selected.

For example, a two-view grid can use the same data but different plot types::

    columns: 2
    xlabel: Capacity
    ylabel: Validation accuracy
    legend: shared
    views:
      - plot: pareto_frontier
        data: {experiments: [experiment]}
        options: {objectives: [min:result:validation_capacity, max:result:validation_accuracy]}
      - plot: scatter
        data: {experiments: [experiment]}
        show: {ylabel: false}
        options: {x_quantity: result:validation_capacity, y_quantity: result:validation_accuracy}

Stored configuration summaries can supply standard Pareto and scatter views.
They retain config in sampling_unit, explicit n and uncertainty metadata, and
an explicitly declared is_winner grouping if selected configurations should be
marked or used as references. These views never expand means into artificial
training runs or average configuration summaries again.

Saved plots and tables are searchable by name, description, plot type and data reference,
including the panels of combined figures. The Saved panel groups plots (including
figures) before tables in collapsible sections. Search opens matching sections;
clearing it restores their previous collapse choices. Render all and Render missing
previews still operate on the complete saved collection.


Reusable marks across plot types
--------------------------------

**Curves and profiles** (``trajectory``) and **Scatter and Pareto front**
(``scatter``) share line, point and bar marks, marker size, line width, opacity,
horizontal orientation, point annotations and per-series appearance overrides. Curve views also
support stacked bars, individual observation marks and labels, and uncertainty as a band,
error bars or no interval. Axis tick labels and horizontal, vertical or identity
reference lines are shared controls across the standard plots.

For imported curves, choose a numeric coordinate and one or more quantities.
A supplied summary retains its mean, count and uncertainty convention; MLWiz
does not reconstruct runs or average unrelated summaries. ``spread: stored``
uses an explicitly supplied interval, including a reported interval whose
convention is not available. Such intervals cannot be relabelled as sample SD.
Individual observations are needed for run marks and scatter mean overlays.

``series_styles`` overrides existing series by their legend label, for example::

   series_styles:
     Soft pruning:
       color: '#0072B2'
       marker: o
       line_width: 1.8
     Standalone depth policy:
       mark: points

An optional value display floor affects drawing only, which is useful when a
logarithmic axis contains zero or negative changes; exported values stay raw.
The grid's **Use selected appearance for all plots** applies shared compatible
mark settings as well as venue/palette style, without changing sampling units
or uncertainty definitions.


Click-to-style previews
-----------------------

Editor previews are interactive SVGs for every registered plot type. Click a
curve, point series, bar, filled area, label, tick, legend or background to open
its style dialog. Fields depend on the object: colours, opacity, line and marker
settings, fill patterns, text/font settings, or colour maps and limits.
The object chooser also reaches hidden objects whose style you want to restore.
A point-series edit changes all points in that rendered series; bars and text
objects can be edited individually.

Styles are stored under the owning view's ``objects`` mapping (or the figure's
mapping for shared labels and decorations). They follow a view when a grid is
reordered and apply to PNG, SVG and PDF exports. Editing style does not change
data, sampling units, aggregation or cached measurements.

**Reset object style** restores the selected object's configured appearance.
The preview toolbar can undo the last object edit or reset clicked-object styles
across the figure. Undo refuses to overwrite a figure that has since changed.
An out-of-date preview cannot apply an edit to another plot.

Object identities describe rendered artists. Replacing a plot type or changing
its structure may remove an object; unmatched styles remain harmless until
reset. Style fields are validated against an explicit property whitelist, and
editor SVGs are sanitized before being placed in the page.

Run frontend tests with ``npm ci --prefix tests/ui --ignore-scripts`` followed
by ``node --test tests/ui/*.cjs``.


Shared table presentation
-------------------------

All table types accept the same optional ``presentation`` block. Data selection
and statistical calculations stay in ``data`` and ``options``; presentation
selects and orders columns, changes labels, filters/searches rows, sorts and
groups rows, pivots unique cells, formats numbers and uncertainty pairs,
highlights extrema, transposes, and controls caption, font size and row spacing.
The shared schema appears in each table's CLI/API description.

For example::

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

Import a mixed text/numeric record table with
``mlwiz.analysis.tables.import_records(workspace, name, dataframe, provenance)``.
This uses the workspace's versioned artifact storage without fabricating runs,
metrics or uncertainty. The generic ``records`` table replaces project-specific
formatting functions for published/protocol tables. ``summary`` continues to
compute means and spreads from logged metrics; both use the same presentation
controls.

The dashboard loads column controls after rendering. Open a column to show/hide,
reorder, rename, filter or format it. Numeric mean/spread pairs are formatted
together; their supplied uncertainty is retained. A percentage format explicitly
multiplies by 100. Sorting formatted numeric cells uses their numeric mean.
Pivots require unique row/column pairs and never silently average precomputed
values. Duplicate display labels and unavailable columns are errors.

Rendered tables retain PNG previews in Saved and the picker, participate in
Render all / Render missing previews, and reconnect to background jobs like
plots. Exports include PNG, SVG, PDF, HTML, Markdown and LaTeX. CSV data exports
retain original source rows; formatted CSV is available as **CSV table** in the editor and through the table
serialization API. Image previews show at most 80 rows; image downloads show at
most 500 rows, with an explicit truncation note. Text and data exports retain
all selected rows.


Building rows and value columns
-------------------------------

The ``comparison`` table assumes that what MLWiz records about an experiment is
what a table reports. Each row is an experiment; each column picks one thing
MLWiz recorded about it, or text typed by hand. **Rows and column values** offers
**Add row** and **Add column**. A row chooses its experiment; the column's
**value** list is grouped by what the first row's experiment provides:

- **Dataset**: dataset class, samples, input features, target dimension,
  storage folder and dataset getter.
- **Data splits**: splits file, splitter, outer/inner folds, seed,
  stratification, shuffling, ratios and training/validation/test samples.
- **Data loader**: data loader class, batch size, shuffling and its arguments.
- **Model** and **Protocol**: model class, training engine, configurations
  tried, runs per configuration and final runs per outer fold.
- **Results**: final-run or model-selection metrics, time and size
  (``derived:`` quantities) and logged curves at their best or last epoch.
- **Hyperparameters**: the value selected for the final runs, or every value
  tried in model selection.
- **Typed by hand**: manual text or the row name.

Properties are read from the files MLWiz writes: the selected configuration,
``model_manifest.json``, ``experiment_manifest.json`` and the data splits
file; older experiments without a launch manifest use their result folders.
A property that an experiment did not record is reported as unavailable.

For example::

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
        - id: samples
          name: Samples
          value: {kind: property, path: dataset.samples}
        - id: accuracy
          name: Test accuracy
          value:
            kind: metric
            quantity: result:test_main_score
            scope: final_runs
            spread: sample_std
        - id: width
          name: Selected width
          value: {kind: hyperparameter, path: hidden_units, values: selected}
        - id: widths
          name: Widths tried
          value: {kind: hyperparameter, path: hidden_units, values: tried}

A hyperparameter set to null in the configuration reads as none; unavailable
means it was never recorded for the selected runs. Metric cells reuse the native
extractors and aggregation; test metrics are rejected in model-selection cells,
and stored summaries keep their supplied mean, spread and count. Automatic
sampling units use outer-fold means when several outer folds exist, otherwise
runs. **Run selection** in a row restricts the outer folds, run IDs,
configurations and hyperparameter values its result columns read; a null
hyperparameter filter keeps runs without a value.

A row may hold several labelled experiments, for instance the fixed, adaptive
and proposed model trained on one dataset. A column's **reads experiment**
picks one label, so a single row fills a column per model::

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
      - id: fixed
        name: Fixed
        value: {kind: metric, quantity: result:test_main_score, experiment: Fixed}
      - id: soap
        name: SOAP
        value: {kind: metric, quantity: result:test_main_score, experiment: SOAP}

A cell override without ``kind`` changes only the listed settings of its
column's value, here the final runs averaged for one cell. Metric values also
accept ``statistic: sum``; ``per``, another quantity dividing each run's value
before aggregation (width per layer); ``divide_by``, a unit divisor (60 for
minutes, 1000 for thousands); ``style: "()"`` for ``mean (spread)``; and
``relative_to``, a column whose text groups rows, which divides each value by
the same value of the group's first row (search time relative to a baseline).

Columns use their row's experiment. **Source and run selection** inside a column
fixes a different source for every row, and **Customize** overrides a single
cell. Changing a column's value replaces its cell overrides; a column still
named "Column N" takes the chosen value's name. Rows without an experiment hold
text typed by hand. Unavailable cells keep an explicit diagnostic;
**Stop on unavailable cells** instead fails the render. Recorded tables remain
available as row sources, with their fields as values; other table types offer
an explicit editable-copy action that copies the displayed values.

The shared presentation controls still arrange the resulting table. CSV data
for comparison tables contains per-cell sources, scopes, quantities,
statistics, counts, sampling units and diagnostics. The saved definition retains
the complete row/column bindings. **Refresh data** fetches fresh values.
