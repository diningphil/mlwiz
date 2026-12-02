Stored analysis input template
==============================

These files contain synthetic data only. They demonstrate the shared schema for
imported artifacts and registered evaluator outputs.

Import once, then use the ordinary plot commands. Keep WORKSPACE outside RESULTS::

    mlwiz-plot import-input examples/ANALYSIS_INPUTS/observations.csv --name demo.compression --schema examples/ANALYSIS_INPUTS/observations.schema.json --root RESULTS --workspace WORKSPACE
    mlwiz-plot render examples/ANALYSIS_INPUTS/trajectory.json --root RESULTS --workspace WORKSPACE -o sweep.pdf
    mlwiz-plot render examples/ANALYSIS_INPUTS/scatter.json --root RESULTS --workspace WORKSPACE -o tradeoff.pdf

In the dashboard choose the artifact under Data input. The Examples panel also
contains a pruning sweep, an accuracy-size scatter plot, synthetic cached
evaluator output and a precomputed summary table. Opening them never runs a
model. Example data are stored separately from your workspace.

See docs/analysis.rst, Stored inputs, for the contract and evaluator declaration.
