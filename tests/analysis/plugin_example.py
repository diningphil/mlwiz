"""Example project plugin, included verbatim in ``docs/analysis.rst``."""

from dataclasses import dataclass

import pandas as pd

from mlwiz.analysis import aggregate, extract
from mlwiz.analysis.registry import AxesParams, param, register_plot, routine_help
from mlwiz.analysis.render import Context, apply_axes, new_figure, series_styles


@dataclass
class GapParams(AxesParams):
    split_a: str = param(
        "training",
        "Split whose score is subtracted from.",
        derive="splits",
        label="from split",
    )
    split_b: str = param(
        "test",
        "Split whose score is subtracted.",
        derive="splits",
        default_from="test_split",
        label="minus split",
    )
    spread: str = param(
        "std",
        "Error bar.",
        choices=list(aggregate.SPREADS),
        stage="draw",
        section="appearance",
    )


def gap_data(ctx: Context, p: GapParams) -> pd.DataFrame:
    quantities = [f"result:{p.split_a}_main_score", f"result:{p.split_b}_main_score"]
    frame = extract.collect(
        extract.endpoint_wide,
        ctx.require_sources(),
        quantities=quantities,
        with_hyperparameters=False,
    )
    frame["value"] = frame[quantities[0]] - frame[quantities[1]]
    return frame


@register_plot(
    "project.generalization_gap",
    params=GapParams,
    data=gap_data,
    title="Generalization gap",
    description="Difference between two final-run scores, per experiment.",
    category="Project",
    requires={"sources": 1},
    layout=[("data", "Splits"), "axes", "appearance"],
    help=routine_help(
        "How much the main score drops from one split to another, per experiment.",
        requires=["Final runs whose results contain the main score of both splits."],
        how_to=[
            "Select the experiments to compare.",
            "Choose the two splits; the bar is the first minus the second.",
        ],
        pitfalls=[
            "A small gap with a low training score means underfitting, not good generalization."
        ],
    ),
    templates=lambda: [
        {
            "name": "Training minus test score",
            "data": {
                "experiments": [
                    {"path": "fixed_mlp", "label": "Fixed"},
                    {"path": "adaptive_mlp", "label": "Adaptive"},
                ]
            },
        }
    ],
)
def generalization_gap(frame: pd.DataFrame, p: GapParams, ctx: Context):
    stats = aggregate.summarize(frame, ["source"], spread=p.spread)
    figure, ax = new_figure(ctx)
    styles = series_styles(len(stats), ctx.style, lines=False)
    positions = range(len(stats))
    ax.bar(
        positions,
        stats["mean"],
        yerr=[stats["mean"] - stats["lower"], stats["upper"] - stats["mean"]],
        color=[s["color"] for s in styles],
    )
    ax.set_xticks(list(positions), stats["source"])
    apply_axes(ax, p, ylabel=f"{p.split_a} − {p.split_b} score")
    return figure
