"""The plugin that docs/custom_plots_tutorial.rst builds step by step."""

from torch.nn import Linear

from mlwiz.analysis import evaluator, figures, plot


@evaluator
def gap(run):
    """Generalization gap

    Training accuracy minus test accuracy, in percentage points.
    """
    return {"gap": run.results["training_main_score"] - run.results["test_main_score"]}


@plot(gap)
def gap_bars(ax, data, color="steelblue", show_runs=True):
    """Generalization gap per experiment

    The bar is the mean over the final runs, and every dot is one run.
    """
    for name, runs in data.groupby("source", sort=False):
        ax.bar(name, runs["gap"].mean(), color=color)
        if show_runs:
            ax.scatter([name] * len(runs), runs["gap"], color="black", s=8, zorder=2)
    ax.set_ylabel("Training − test accuracy")


@evaluator(by=["layer"])
def layers(run):
    """Size of the weights

    Mean absolute weight of every linear layer.
    """
    linear = [module for module in run.model.modules() if isinstance(module, Linear)]
    return [
        {"layer": number, "mean weight": module.weight.abs().mean()}
        for number, module in enumerate(linear, start=1)
    ]


@figures
def overview(experiments):
    """Both plots side by side, for every experiment."""
    sources = [{"path": path, "label": path.removesuffix("_MNIST")} for path in experiments]
    yield {
        "name": "Small and large MLP",
        "columns": 2,
        "style": {"width": "full"},
        "panels": [
            {
                "plot": gap_bars,
                "data": {"experiments": sources},
                "options": {"title": "Generalization gap"},
            },
            {
                "plot": "curves",
                "data": {"experiments": sources, "evaluation": layers},
                "options": {"title": "Weights of every layer", "quantities": ["mean weight"]},
            },
        ],
    }
