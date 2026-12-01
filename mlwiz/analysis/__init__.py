"""Reusable extraction, aggregation, plotting and table routines for MLWiz results.

Every figure or table is described by a JSON spec that names a registered
routine, the experiments it reads, and its parameters. The same routines back
the dashboard, the ``mlwiz-plot`` / ``mlwiz-table`` commands and exported
scripts, so results stay coherent wherever they are produced.
"""
