"""Shared marks must preserve measurements and explicit statistical meaning."""

import copy
import pandas as pd
import pytest
from mlwiz.analysis import inputs, documents, render
from mlwiz.analysis.workspace import Workspace


def single(panel):
    return {"panels": [panel]}


def workspace_with_curve(tmp_path, kind="summary", reported=False):
    root = tmp_path / "results"
    root.mkdir()
    workspace = Workspace(root, tmp_path / "workspace")
    records = []
    for run in [None] if kind == "summary" else [1, 2]:
        for point in (1, 2, 3):
            for quantity, value in [
                ("result:accuracy", point * 10 + (run or 0)),
                ("result:size", point * 5),
            ]:
                record = dict(
                    source="Model",
                    scope="final_runs",
                    outer_fold=1,
                    config=None,
                    inner_fold=None,
                    run=run,
                    coordinate=point,
                    point=point,
                    quantity=quantity,
                )
                if kind == "summary":
                    record.update(
                        mean=value,
                        n=7,
                        spread_type="reported" if reported else "sample_std",
                        spread_value=2.0,
                    )
                else:
                    record["value"] = value
                records.append(record)
    schema = {
        "version": 1,
        "kind": kind,
        "coordinates": {"coordinate": {"type": "number"}, "point": {"type": "number"}},
        "groups": {},
        "quantities": {"result:accuracy": {}, "result:size": {}},
        "sampling_unit": ["source", "outer_fold"]
        + ([] if kind == "summary" else ["run"]),
        "replicates": [],
    }
    if reported:
        schema["uncertainty_description"] = (
            "Reported source interval; convention not recorded."
        )
    inputs.import_frame(workspace, "curve", pd.DataFrame(records), schema, {})
    return root, workspace


def test_summary_marks_keep_means_counts_and_spreads_when_changing_geometry(tmp_path):
    root, workspace = workspace_with_curve(tmp_path)
    base = {
        "plot": "curves",
        "data": {"artifact": "curve", "coordinate": "coordinate"},
        "options": {
            "quantities": ["result:accuracy"],
            "group_by": ["source"],
            "spread": "sample_std",
        },
    }
    original = copy.deepcopy(base)
    outputs = []
    for mark in ("line", "points", "bar"):
        document = copy.deepcopy(base)
        document["options"].update(
            mark=mark, uncertainty="bars", horizontal=mark == "bar"
        )
        result = render.render(single(document), root=root, workspace=workspace)
        outputs.append(result.data)
        assert list(result.data["mean"]) == [10, 20, 30]
        assert set(result.data.n) == {7}
        assert set(result.data.spread_value) == {2}
        if mark == "bar":
            assert len(result.figure.axes[0].patches) == 3
    assert base == original
    pd.testing.assert_frame_equal(outputs[0], outputs[-1])


def test_reported_uncertainty_is_preserved_and_cannot_be_relabelled_as_sample_sd(
    tmp_path,
):
    root, workspace = workspace_with_curve(tmp_path, reported=True)
    view = {
        "plot": "curves",
        "data": {"artifact": "curve", "coordinate": "coordinate"},
        "options": {
            "quantities": ["result:accuracy"],
            "spread": "stored",
        },
    }
    result = render.render(single(view), root=root, workspace=workspace)
    assert set(result.data.spread_type) == {"reported"}
    view["options"]["spread"] = "sample_std"
    with pytest.raises(ValueError, match="spread_type"):
        render.render(single(view), root=root, workspace=workspace)


def test_individual_observation_bars_and_mean_share_one_standard_profile(tmp_path):
    root, workspace = workspace_with_curve(tmp_path, kind="observations")
    view = {
        "plot": "curves",
        "data": {"artifact": "curve", "coordinate": "coordinate"},
        "options": {
            "quantities": ["result:accuracy"],
            "show_runs": True,
            "run_mark": "bar",
            "run_labels": True,
            "mark": "line",
            "spread": "sample_std",
            "uncertainty": "bars",
        },
    }
    result = render.render(single(view), root=root, workspace=workspace)
    assert len(result.figure.axes[0].patches) == 6
    assert len(result.data) == 6
    assert set(result.data.run) == {1, 2}
    assert any(
        label.startswith("Run ")
        for label in result.figure.axes[0].get_legend_handles_labels()[1]
    )


def test_shared_scatter_controls_add_mean_overlay_without_changing_observations(
    tmp_path,
):
    root, workspace = workspace_with_curve(tmp_path, kind="observations")
    view = {
        "plot": "scatter",
        "data": {"artifact": "curve", "coordinate": "coordinate"},
        "options": {
            "x_quantity": "result:size",
            "y_quantity": "result:accuracy",
            "mean_overlay": True,
            "opacity": 0.4,
            "xticks": {"5": "Small", "15": "Large"},
            "reference_lines": {"horizontal": [{"value": 12, "label": "Baseline"}]},
        },
    }
    result = render.render(single(view), root=root, workspace=workspace)
    assert len(result.data) == 6
    ax = result.figure.axes[0]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["Small", "Large"]
    assert any(line.get_label() == "Baseline" for line in ax.lines)
    assert len(ax.containers) == 1
    assert ax.collections[0].get_alpha() == 0.4


@pytest.mark.parametrize("horizontal", [False, True])
def test_configuration_labels_are_next_to_their_points(example_root, horizontal):
    x, y = "scores:validation_Parameters", "scores:validation_main_score"
    view = {
        "plot": "scatter",
        "data": {"experiments": ["fixed_mlp"]},
        "options": {
            "objectives": [f"min:{x}", f"max:{y}"],
            "scope": "model_selection",
            "level": "config",
            "show_dominated": False,
            "annotate": True,
            "horizontal": horizontal,
        },
    }
    result = render.render(single(view), root=example_root)
    ax = result.figure.axes[0]
    points = ax.collections[0].get_offsets().tolist()
    assert points and [list(label.xy) for label in ax.texts] == points


def test_display_floor_and_per_series_overrides_do_not_modify_exported_data(tmp_path):
    root, workspace = workspace_with_curve(tmp_path)
    view = {
        "plot": "curves",
        "data": {"artifact": "curve", "coordinate": "coordinate"},
        "options": {
            "quantities": ["result:accuracy"],
            "spread": "none",
            "value_floor": 25,
            "point_labels": {"1": "Original value 10"},
            "series_styles": {
                "Model": {"color": "#0072B2", "marker": "s", "label": "Edited label"}
            },
        },
    }
    result = render.render(single(view), root=root, workspace=workspace)
    assert list(result.data["mean"]) == [10, 20, 30]
    assert list(result.figure.axes[0].lines[0].get_ydata()) == [25, 25, 30]
    assert result.figure.axes[0].lines[0].get_label() == "Edited label"
    assert result.figure.axes[0].texts[0].get_text() == "Original value 10"
    changed = copy.deepcopy(view)
    changed["options"]["mark"] = "bar"
    key = lambda panel: documents.data_key(documents.views(single(panel), root)[0])
    assert key(view) == key(changed)
