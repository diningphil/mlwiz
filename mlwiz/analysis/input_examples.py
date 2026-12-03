"""Small synthetic input templates; no checkpoint evaluation is performed."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mlwiz.analysis import extract, inputs
from mlwiz.analysis.render import evaluation_key

SCHEMA = {
    "version": 1,
    "kind": "observations",
    "coordinates": {
        "fraction": {"type": "number", "label": "Retained width", "unit": "fraction"}
    },
    "groups": {"method": {"type": "string", "label": "Pruning method"}},
    "quantities": {
        "result:test_accuracy": {
            "label": "Test accuracy",
            "unit": "%",
            "split": "test",
            "direction": "max",
        },
        "result:test_parameters": {
            "label": "Parameters",
            "unit": "count",
            "direction": "min",
        },
    },
    "sampling_unit": ["source", "outer_fold", "run"],
    "replicates": ["pruning_seed"],
}


def observations() -> pd.DataFrame:
    rows = []
    for model, base in [("fixed_mlp", 86), ("adaptive_mlp", 90)]:
        for run in range(1, 5):
            for method in ("soft", "magnitude"):
                for fraction in (0.25, 0.5, 0.75, 1.0):
                    for seed in range(2):
                        scores = {
                            "result:test_accuracy": base
                            - (1 - fraction) * (9 if method == "soft" else 16)
                            + 0.2 * (run - 2.5)
                            + 0.05 * seed,
                            "result:test_parameters": 1000
                            * fraction
                            * (0.7 if model == "adaptive_mlp" else 1),
                        }
                        for quantity, value in scores.items():
                            rows.append(
                                dict(
                                    source=model,
                                    scope="final_runs",
                                    outer_fold=1,
                                    config=None,
                                    inner_fold=None,
                                    run=run,
                                    method=method,
                                    fraction=fraction,
                                    pruning_seed=seed,
                                    quantity=quantity,
                                    value=value,
                                )
                            )
    return pd.DataFrame(rows)


def build(root: Path, workspace) -> None:
    marker = workspace.folder / ".stored-input-examples-v2"
    if marker.is_file():
        return
    from mlwiz.analysis import tables
    tables.import_records(workspace,"demo.records",pd.DataFrame({
        "Dataset":["Moon","Moon","Spiral","Spiral"],
        "Model":["Fixed","Adaptive","Fixed","Adaptive"],
        "Accuracy":[86.2,90.4,81.1,88.3],"Parameters":[12000,8200,12000,9400]
    }),{"title":"Synthetic benchmark comparison","synthetic":True})
    frame = observations()
    inputs.import_frame(
        workspace, "demo.compression", frame, SCHEMA, {"synthetic": True}
    )
    # This is a cached evaluator result, not a model being run in the dashboard.
    evaluated = frame[frame.method.eq("soft") & frame.fraction.eq(0.5)].copy()
    source = extract.Source("adaptive_mlp", root / "adaptive_mlp")
    evaluated = evaluated[evaluated.source.eq(source.label)]
    key = evaluation_key("demo.cached_accuracy", {}, source)
    workspace.write_evaluation(
        "demo.cached_accuracy",
        key,
        evaluated,
        {
            "evaluator": "demo.cached_accuracy",
            "params": {},
            "source": str(source.path),
            "schema": SCHEMA,
            "provenance": {"synthetic": True},
        },
    )
    # Summaries retain their sampling unit and exact uncertainty convention.
    unit = frame.groupby(
        ["source", "run", "method", "fraction", "quantity"], as_index=False
    ).value.mean()
    summary = (
        unit[unit.fraction.eq(0.5)]
        .groupby(["source", "method", "fraction", "quantity"])
        .value.agg(mean="mean", n="size", spread_value=lambda v: v.std(ddof=1))
        .reset_index()
    )
    summary["scope"], summary["outer_fold"], summary["spread_type"] = (
        "final_runs",
        1,
        "sample_std",
    )
    schema = {
        **SCHEMA,
        "kind": "summary",
        "replicates": [],
        "sampling_unit": ["source", "outer_fold"],
    }
    inputs.import_frame(
        workspace, "demo.reported_summary", summary, schema, {"synthetic": True}
    )
    marker.write_text("Synthetic examples only.\n")


def templates() -> list[dict]:
    sweep = {"artifact": "demo.compression", "coordinate": "fraction"}
    return [
        {
            "id": "inputs:sweep",
            "routine": "trajectory",
            "name": "Stored input · pruning sweep",
            "description": "Synthetic raw observations: pruning seeds are averaged inside each trained run before sample SD is computed.",
            "document": {
                "plot": "trajectory",
                "data": {"experiments": [], **sweep},
                "options": {
                    "quantities": ["result:test_accuracy"],
                    "group_by": ["source", "method"],
                    "unit": "step",
                    "spread": "sample_std",
                    "xlabel": "Retained width fraction",
                },
            },
        },
        {
            "id": "inputs:tradeoff",
            "routine": "scatter",
            "name": "Stored input · accuracy–size trade-off",
            "description": "The existing scatter routine pairs accuracy and size at the same pruning method and width fraction.",
            "document": {
                "plot": "scatter",
                "data": {"experiments": [], **sweep},
                "options": {
                    "x_quantity": "result:test_parameters",
                    "y_quantity": "result:test_accuracy",
                    "color_by": ["source", "method"],
                },
            },
        },
        {
            "id": "inputs:evaluation",
            "routine": "scatter",
            "name": "Stored evaluator output · accuracy and size",
            "description": "Synthetic cached evaluator output consumed by the ordinary scatter routine; opening this example never runs a model.",
            "document": {
                "plot": "scatter",
                "data": {
                    "experiments": ["adaptive_mlp"],
                    "evaluation": "demo.cached_accuracy",
                    "parameters": {},
                    "coordinate": "fraction",
                },
                "options": {
                    "x_quantity": "result:test_parameters",
                    "y_quantity": "result:test_accuracy",
                },
            },
        },
        {
            "id": "inputs:summary",
            "routine": "summary",
            "name": "Stored input · reported mean and sample SD",
            "description": "The existing summary table preserves a supplied mean, sample SD and n; it does not average summaries again.",
            "document": {
                "table": "summary",
                "data": {"experiments": [], "artifact": "demo.reported_summary"},
                "options": {
                    "quantities": ["result:test_accuracy", "result:test_parameters"],
                    "rows_by": ["source", "method"],
                    "spread": "sample_std",
                    "decimals": 2,
                },
            },
        },
    ]
