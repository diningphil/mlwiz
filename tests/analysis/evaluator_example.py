"""Example checkpoint evaluator, included verbatim in ``docs/analysis.rst``."""

from dataclasses import dataclass

import pandas as pd
import torch

from mlwiz.analysis import checkpoints, extract
from mlwiz.analysis.registry import param, register_evaluator, routine_help


@dataclass
class AccuracyParams:
    split: str = param("test", "Split to evaluate.", choices=["training", "validation", "test"])
    checkpoint: str = param("best", "Checkpoint to load.", choices=list(checkpoints.CHECKPOINTS))
    device: str = param("cpu", "Device to run the model on.")


@register_evaluator(
    "project.test_accuracy",
    params=AccuracyParams,
    title="Accuracy recomputed from checkpoints",
    description="Classification accuracy of every final run, recomputed from its checkpoint.",
    help=routine_help(
        "Re-runs every final-run model on one split and reports its accuracy.",
        requires=["Final runs trained with checkpoint: true, and the dataset at the storage folder they were trained on."],
    ),
)
def test_accuracy(ctx, p: AccuracyParams) -> pd.DataFrame:
    rows = []
    for source in ctx.require_sources():
        for run in checkpoints.iter_loaded_runs(ctx, source, extract.FINAL_RUNS, p.checkpoint, p.device):
            correct = total = 0
            with torch.no_grad():
                for inputs, targets in run.loaders()[p.split]:
                    output = run.model(inputs.to(p.device))[0]
                    targets = targets.view(-1)
                    correct += (output.argmax(dim=1).cpu() == targets).sum().item()
                    total += len(targets)
            rows.append({**run.keys(), "epoch": run.epoch, "accuracy": 100.0 * correct / max(total, 1)})
    return pd.DataFrame(rows)
