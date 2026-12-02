"""Plain-language reasons for empty or failed renders."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from mlwiz.analysis import registry, render  # noqa: E402
from mlwiz.analysis.registry import param  # noqa: E402


def _warnings(example_root, routine, params, kind="plot", sources=("fixed_mlp",)):
    spec = {kind: routine, "data": {"experiments": list(sources)}, "options": params}
    result = render.render(spec, root=example_root)
    return len(result.data), result.warnings


def test_missing_values_name_the_field_and_the_closest_match(example_root):
    rows, warnings = _warnings(
        example_root, "trajectory", {"quantities": ["scores:validation_main_scor"]}
    )
    assert rows == 0
    assert warnings == [
        "quantities: history 'scores:validation_main_scor' is not in the final runs of the selected experiments. "
        "Did you mean 'scores:validation_main_score', 'losses:validation_main_loss', 'scores:training_main_score'?"
    ]
    rows, warnings = _warnings(
        example_root,
        "trajectory",
        {"quantities": ["scores:validation_main_score", "scores:nope"]},
    )
    assert rows and any("'scores:nope'" in warning for warning in warnings)


def test_values_found_in_the_other_scope_say_how_to_switch(example_root):
    _, warnings = _warnings(
        example_root,
        "endpoint_distribution",
        {"scope": "model_selection", "quantity": "result:test_main_score"},
    )
    assert any(
        "exists in the final runs: set 'runs' to final_runs" in warning
        for warning in warnings
    )
    _, warnings = _warnings(
        example_root,
        "metric_vs_hyperparameter",
        {"hyperparameter": "optimizer.args.lr"},
    )
    assert any(
        "single value" in warning and "model_selection" in warning
        for warning in warnings
    )


def test_run_filters_and_experiments_are_checked(example_root):
    _, warnings = _warnings(example_root, "trajectory", {"outer_folds": [9]})
    assert (
        "outer fold 9 is not in the final runs of the selected experiments. Available: 1, 2."
        in warnings[0]
    )
    _, warnings = _warnings(
        example_root,
        "trajectory",
        {"scope": "model_selection", "where": {"optimizer.args.lrr": 0.01}},
    )
    assert any("Did you mean 'optimizer.args.lr'" in warning for warning in warnings)
    _, warnings = _warnings(
        example_root,
        "trajectory",
        {"scope": "model_selection", "where": {"optimizer.args.lr": 0.5}},
    )
    assert any("no run has optimizer.args.lr = 0.5" in warning for warning in warnings)
    (example_root / "empty_folder").mkdir(exist_ok=True)
    _, warnings = _warnings(example_root, "trajectory", {}, sources=("empty_folder",))
    assert any(
        "Experiment 'empty_folder' was not found" in warning for warning in warnings
    )


def test_spec_mistakes_suggest_the_intended_name():
    registry.ensure_builtins()
    with pytest.raises(ValueError, match=r"'quantity' \(did you mean 'quantities'\?\)"):
        registry.parse_params(registry.get("trajectory").params, {"quantity": "x"})
    with pytest.raises(ValueError, match="got 'inner'"):
        registry.parse_params(registry.get("trajectory").params, {"scope": "inner"})
    with pytest.raises(KeyError, match="Did you mean 'trajectory'"):
        registry.get("trajectori")


@dataclass
class _CrashParams:
    quantity: str = param(
        "scores:validation_main_score",
        "A quantity.",
        widget="quantity",
        derive="quantities",
    )


def test_routine_failures_say_where_and_why(example_root, monkeypatch):
    registry.ensure_builtins()
    monkeypatch.setattr(registry, "_ROUTINES", dict(registry._ROUTINES))
    registry.register_table(
        "test_crashing_table",
        params=_CrashParams,
        data=lambda ctx, p: pd.DataFrame({"a": [1]}),
        title="Crashing table",
        description="Fails.",
    )(lambda frame, p, ctx: frame["missing"])
    spec = {"table": "test_crashing_table", "data": {"experiments": ["fixed_mlp"]}}
    with pytest.raises(render.RenderError) as error:
        render.render(spec, root=example_root)
    assert (
        error.value.message
        == "Crashing table failed while laying out the table: KeyError: 'missing'"
    )
    assert "probably a bug in routine 'test_crashing_table'" in error.value.details[0]
    with pytest.raises(render.RenderError) as error:
        render.render(
            {**spec, "options": {"quantity": "scores:nope"}}, root=example_root
        )
    assert "'scores:nope'" in error.value.details[0]
