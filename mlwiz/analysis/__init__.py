"""Reusable extraction, aggregation, plotting and table routines for MLWiz results.

Every figure or table is described by a JSON document that names a registered
plot or table, the experiments it reads, and its options. The same code backs
the dashboard, the ``mlwiz-plot`` / ``mlwiz-table`` commands and exported
scripts, so results stay coherent wherever they are produced.

Projects add their own with :func:`evaluator`, :func:`plot` and :func:`figures`
(see :mod:`mlwiz.analysis.plugins`).
"""

from mlwiz.analysis.plugins import evaluator, figures, plot

__all__ = ["evaluator", "figures", "plot"]
