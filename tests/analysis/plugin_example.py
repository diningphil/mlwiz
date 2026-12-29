"""Example project plugin, included verbatim in ``docs/analysis.rst``."""

from typing import Literal

from mlwiz.analysis import evaluator, figures, plot


@evaluator
def gap(run):
    """Generalization gap

    Training minus test score of every final run.
    """
    return {"gap": run.results["training_main_score"] - run.results["test_main_score"]}


@evaluator(by=["split"])
def accuracy(run):
    """Accuracy of every split

    Percentage of correct predictions, recomputed from the best checkpoint.
    """
    rows = []
    for split, batches in run.loaders().items():
        correct = total = 0
        for inputs, targets in batches:
            predictions = run.model(inputs)[0].argmax(dim=1)
            correct += (predictions == targets.view(-1)).sum()
            total += len(predictions)
        rows.append({"split": split, "accuracy": 100 * correct / total})
    return rows


@plot(gap)
def gap_bars(ax, data, color: Literal["black", "gray"] = "gray", width: float = 0.8):
    """Generalization gap per experiment

    One bar per experiment: the mean gap over its final runs.
    """
    means = data.groupby("source", sort=False)["gap"].mean()
    ax.bar(means.index, means, color=color, width=width)
    ax.set_ylabel("Training − test score")


@figures
def overview(experiments):
    """One figure with the gap of all experiments."""
    yield {
        "name": "Generalization gap",
        "panels": [{"plot": gap_bars, "data": {"experiments": experiments}}],
    }
