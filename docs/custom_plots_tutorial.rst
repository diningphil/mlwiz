Tutorial: your first custom plot
================================

In this tutorial you measure something that MLWiz does not log, and turn it into
a figure for a paper:

.. image:: _static/custom_plots_figure.png
   :width: 700
   :alt: Two plots: the generalization gap of a small and a large MLP, and the mean weight of every layer

You write one Python file with three kinds of functions:

- ``@evaluator`` measures one trained run,
- ``@plot`` draws what an evaluator measured,
- ``@figures`` installs finished figures in the dashboard.

You only need the first one to see your measurements in the dashboard. The
finished file is ``examples/CUSTOM_PLOTS/my_plots.py``.

1. Train two models
-------------------

You can use any finished experiment of yours and skip this step. To follow along,
train a small and a large MLP on MNIST from the root of the MLWiz repository. Each
training takes a minute or two on 8 CPU cores:

.. code-block:: bash

    mlwiz-data --config-file examples/DATA_CONFIGS/config_MNIST.yml
    mlwiz-exp --config-file examples/MODEL_CONFIGS/config_MLP_small.yml
    mlwiz-exp --config-file examples/MODEL_CONFIGS/config_MLP_large.yml

Every experiment has 9 final runs: 3 for each of the 3 outer folds. In your own
configurations, keep ``checkpoint: true``: MLWiz needs the checkpoints to load the
trained models, as in step 5.

2. Measure something
--------------------

Does the large network overfit more than the small one? Create ``my_plots.py``:

.. code-block:: python

    from mlwiz.analysis import evaluator

.. literalinclude:: ../examples/CUSTOM_PLOTS/my_plots.py
   :language: python
   :pyobject: gap

MLWiz calls the function once for every final run and stores the number that it
returns. The first line of the docstring is the title in the dashboard, the rest
is the description.

``run.results`` holds the final metrics of the run. To see their names, or to try
your function before you use it, call it in a Python session:

.. code-block:: python

    from pathlib import Path
    from mlwiz.analysis import checkpoints, extract
    from my_plots import gap

    experiment = Path("RESULTS/small_mlp_MNIST")
    first_run = next(extract.iter_runs(experiment, "final_runs"))
    run = checkpoints.load_run(first_run, experiment)

    print(run.results)  # {'training_main_score': 84.3, 'test_main_score': 84.1, ...}
    print(gap(run))     # {'gap': 0.2}

3. See it in the dashboard
--------------------------

Start the dashboard with your file:

.. code-block:: bash

    mlwiz-dashboard --logdir RESULTS --plugins my_plots.py --open

1. Open **Custom plots**, then **Editor**. The first time, it asks you to choose a
   plot; later, click **New figure**.
2. Choose *Test accuracy at the best epoch*, which draws one value of every run.
3. In the **Data** tab, set **Data source** to *Measured · Generalization gap*. The
   dashboard now runs your function and shows the progress above the plot.
4. Click **Add experiment** to compare both models.

.. image:: _static/custom_plots_builtin.png
   :width: 700
   :alt: The editor with the generalization gap of both models as a box plot

The large network does overfit more: about 2 points of accuracy, against less than
half a point. Every run is measured only once, so the next plots of the same data
are immediate.

4. Draw it your way
-------------------

When no built-in plot fits, write your own. Import ``plot`` as well, and add a
function that draws on a Matplotlib axis:

.. code-block:: python

    from mlwiz.analysis import evaluator, plot

.. literalinclude:: ../examples/CUSTOM_PLOTS/my_plots.py
   :language: python
   :pyobject: gap_bars

``@plot(gap)`` passes the rows of ``gap`` as ``data``, a pandas ``DataFrame`` with
one row per run:

========================================  =============================================
Column                                    Content
========================================  =============================================
``gap``                                   what your evaluator returned
``source``                                name of the experiment in the figure
``outer_fold``, ``run``                   which final run it is
========================================  =============================================

**Restart the dashboard** to load the new function. Click **New figure** and choose
*Generalization gap per experiment*, in the group **Project**. Add the second experiment
in the **Data** tab as before. The arguments ``color`` and ``show_runs`` are now options
in the **Plot** tab:

.. image:: _static/custom_plots_own.png
   :width: 700
   :alt: The editor with the custom bar plot, and its options color and show runs

You do not need options for the title, axis labels, limits, scales or legend: every
plot has them in the **Appearance** tab.

5. Measure every layer
----------------------

An evaluator can also use the trained model, and return several rows. Name in
``by=[...]`` the columns that say *what* a row is. All other columns are the
measured numbers:

.. code-block:: python

    from torch.nn import Linear

.. literalinclude:: ../examples/CUSTOM_PLOTS/my_plots.py
   :language: python
   :pyobject: layers

``run.model`` is the trained model of that run. The data of its fold is in
``run.loaders()``, for example ``run.loaders()["test"]``.

Restart the dashboard, click **New figure** and choose *Validation accuracy over
training*. Set **Data source** to *Measured · Size of the weights* and add the second
experiment. ``layer`` contains numbers, so it becomes the x axis.

If you also have a column with text in ``by``, such as the name of a data split, add it
to **curves by** in the **Plot** tab to draw one curve per value. Otherwise each curve
is the average over all of them.

6. Install the finished figure
------------------------------

You can click **Save** to keep a figure. To share it with your code instead, describe
it in ``my_plots.py``. Everyone who starts the dashboard with this file then finds it
in **Saved**:

.. code-block:: python

    from mlwiz.analysis import evaluator, figures, plot

.. literalinclude:: ../examples/CUSTOM_PLOTS/my_plots.py
   :language: python
   :pyobject: overview

``experiments`` contains every experiment in the results folder, so a new one appears
in the figure at the next launch. Refer to your own functions directly, such as
``gap_bars``, and to built-in plots by name. A quick way to write such a description
is to build the figure in the editor and copy it from **Document (JSON)**, below the
preview.

Restart the dashboard and open **Saved**. The figure is installed, and your functions
run in the background. If you edit the figure in the dashboard, your version is kept.

7. Use it in a paper
--------------------

Click **PDF** below the preview. To get the same figure from the command line, for
example in a script that builds your paper, describe it in ``figure.yaml``:

.. code-block:: yaml

    name: Small and large MLP
    columns: 2
    style: {width: full}
    panels:
      - plot: my_plots.gap_bars
        data: {experiments: [small_mlp_MNIST, large_mlp_MNIST]}
      - plot: curves
        data: {evaluation: my_plots.layers, experiments: [small_mlp_MNIST, large_mlp_MNIST]}
        options: {quantities: [mean weight]}

.. code-block:: bash

    mlwiz-plot render figure.yaml --root RESULTS --plugins my_plots.py -o figure.pdf

When something goes wrong
-------------------------

.. list-table::
   :header-rows: 1

   * - What you see
     - What to do
   * - Your changes do not appear
     - Restart the dashboard.
   * - ``must return a dictionary of numbers``
     - You returned several rows: add ``by=[...]``.
   * - ``the column 'name' is not numeric``
     - If it says what a row is, add it to ``by``. Otherwise return a number.
   * - ``several rows with the same ['layer']``
     - Average them, or add to ``by`` the column that tells them apart.
   * - ``failed on RESULTS/...: KeyError``
     - Your code has an error. The message gives the run, file and line.
   * - ``Skipped a run that is not finished``
     - It is still training, or was trained without ``checkpoint: true``.
   * - ``the option 'color' needs a default value``
     - Give the argument a default, such as ``color="steelblue"``.
   * - ``every plot already has the option 'title'``
     - Remove or rename that argument.

Where to go next
----------------

- :doc:`analysis` explains everything a run gives you, when evaluators run again, and
  all fields of a figure.
- :doc:`analysis_routines` lists the built-in plots and tables with their options.
