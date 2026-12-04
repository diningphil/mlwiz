Imported data template
======================

These files contain synthetic data only. They show the schema shared by
imported data and evaluator output.

Import once, then render the figures. Keep WORKSPACE outside RESULTS::

    mlwiz-plot import-input examples/ANALYSIS_INPUTS/observations.csv --name demo.compression --schema examples/ANALYSIS_INPUTS/observations.schema.json --root RESULTS --workspace WORKSPACE
    mlwiz-plot render examples/ANALYSIS_INPUTS/curves.json --root RESULTS --workspace WORKSPACE -o sweep.pdf
    mlwiz-plot render examples/ANALYSIS_INPUTS/scatter.json --root RESULTS --workspace WORKSPACE -o tradeoff.pdf

``combined.yaml`` is a two-plot figure on the synthetic experiments of
``mlwiz-plot examples``.

In the dashboard, pick the imported data under **Data source** in a plot's
Data tab. See "Imported data and evaluator output" in ``docs/analysis.rst``.
