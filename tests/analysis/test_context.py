"""Experiment context, suggested defaults, requirements and the built-in plots."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from mlwiz.analysis import context, extract, registry, render  # noqa: E402
from mlwiz.analysis.examples import scaling_sources  # noqa: E402
from mlwiz.static import EXPERIMENT_MANIFEST_FILENAME, MODEL_ASSESSMENT  # noqa: E402
from mlwiz.ui.analysis_api import AnalysisService  # noqa: E402


def _sources(root, paths):
    return [extract.Source(path.rsplit("/", 1)[-1], root / path) for path in paths]


def test_context_lists_quantities_hyperparameters_and_defaults(example_root):
    ctx = context.experiment_context(
        _sources(example_root, ["fixed_mlp", "adaptive_mlp"]), extract.MODEL_SELECTION
    )
    assert ctx["has_model_selection"] and ctx["outer_folds"] and ctx["configs"]
    assert "result:validation_Parameters_score" in ctx["quantities"]
    assert any(q.startswith("hp:") for q in ctx["quantities"])
    assert "source" in ctx["groupings"]
    defaults = ctx["defaults"]
    assert defaults["selection_score"].endswith("validation_main_score")
    assert defaults["objectives"] == [
        "min:scores:validation_Parameters",
        "max:scores:validation_main_score",
    ]
    assert defaults["series_grouping"]


def test_context_picks_the_data_amount_hyperparameter(example_root):
    sources = [
        extract.Source(s["label"], example_root / s["path"]) for s in scaling_sources()
    ]
    ctx = context.experiment_context(sources)
    assert ctx["defaults"]["data_hyperparameter"].endswith("data_fraction")
    assert not context.unmet(registry.get("sweep"), ctx)


def test_requirements_explain_what_is_missing(example_root):
    registry.ensure_builtins()
    ctx = context.experiment_context(_sources(example_root, ["fixed_mlp"]))
    needs = context.requirements(ctx)
    assert needs["curves"] == []
    empty = context.experiment_context([])
    assert context.unmet(registry.get("curves"), empty) == [
        "Select an experiment.",
        "Needs per-epoch histories (metrics_data.torch).",
    ]
    assert any(
        "model-selection" in reason
        for reason in context.unmet(registry.get("configuration_ranking"), empty)
    )
    assert any(
        "hyperparameter" in reason
        for reason in context.unmet(registry.get("heatmap"), empty)
    )


def test_size_quantity_ignores_distribution_parameters():
    ctx = {
        "histories": ["width_distribution:parameter_1"],
        "results": [
            "result:validation_main_score",
            "result:validation_Parameters_score",
        ],
        "hyperparameters": [],
        "sources": ["a"],
        "splits": [],
        "config_metrics": [],
        "result_metrics": [],
    }
    assert (
        context._defaults(ctx)["size_quantity"] == "result:validation_Parameters_score"
    )
    ctx["results"] = ["result:validation_main_score"]
    assert context._defaults(ctx)["size_quantity"] == "derived:parameter_count"


def test_selection_defaults_use_validation_then_training_never_test():
    base = {"hyperparameters": [], "sources": ["a"], "splits": [], "result_metrics": []}
    with_validation = {
        **base,
        "histories": [
            "scores:training_main_score",
            "scores:validation_main_score",
            "scores:test_main_score",
        ],
        "results": [
            "result:test_Parameters_score",
            "result:test_main_score",
            "result:validation_main_score",
        ],
        "config_metrics": ["avg_training_score", "avg_validation_score"],
    }
    defaults = context._defaults(with_validation)
    assert defaults["objectives"] == [
        "min:derived:parameter_count",
        "max:scores:validation_main_score",
    ]
    assert defaults["selection_score"] == "scores:validation_main_score"
    assert defaults["config_metric"] == "avg_validation_score"

    training_only = {
        **base,
        "histories": ["scores:training_main_score", "scores:test_main_score"],
        "results": [
            "result:test_main_score",
            "result:training_Parameters_score",
            "result:training_main_score",
        ],
        "config_metrics": ["avg_training_score"],
    }
    defaults = context._defaults(training_only)
    assert defaults["objectives"] == [
        "min:result:training_Parameters_score",
        "max:scores:training_main_score",
    ]
    assert defaults["selection_score"] == "scores:training_main_score"
    assert defaults["config_metric"] == "avg_training_score"


def test_best_choices_refuse_test_and_training_when_validation_exists(example_root):
    available = ["training", "validation", "test"]
    extract.check_selection("validation", available, "q", "Choosing")
    extract.check_selection(None, available, "hp:lr", "Choosing")
    extract.check_selection("training", ["training", "test"], "q", "Choosing")
    for split in ("training", "test"):
        with pytest.raises(ValueError):
            extract.check_selection(split, available, "q", "Choosing")
    with pytest.raises(ValueError, match="test data"):
        extract.check_selection("test", ["test"], "q", "Choosing")

    source = extract.Source("fixed", example_root / "fixed_mlp")
    with pytest.raises(ValueError, match="validation data"):
        extract.endpoint_values(
            source,
            ["scores:validation_main_score"],
            scope=extract.MODEL_SELECTION,
            at="max:scores:training_main_score",
        )

    registry.ensure_builtins()
    ctx = render.Context(sources=[source])
    scatter = registry.get("scatter")
    for objective in ("max:result:test_main_score", "max:result:training_main_score"):
        params = scatter.params(
            objectives=["min:result:validation_Parameters_score", objective],
            scope=extract.FINAL_RUNS,
        )
        with pytest.raises(ValueError):
            scatter.data(ctx, params)
    ranking = registry.get("configuration_ranking")
    with pytest.raises(ValueError, match="validation data"):
        ranking.data(ctx, ranking.params(metric="avg_training_score"))
    assert len(ranking.data(ctx, ranking.params(metric="avg_validation_score")))


def test_splits_file_from_manifest_then_by_name(tmp_path):
    experiment = tmp_path / "RESULTS" / "mlp_Spiral"
    (experiment / MODEL_ASSESSMENT / "OUTER_FOLD_1").mkdir(parents=True)
    (experiment / MODEL_ASSESSMENT / "OUTER_FOLD_2").mkdir()
    splits = tmp_path / "DATA_SPLITS"
    (splits / "Spiral").mkdir(parents=True)
    (splits / "Spiral" / "Spiral_outer2_inner1.splits").write_bytes(b"")
    (splits / "Spiral" / "Spiral_outer5_inner1.splits").write_bytes(b"")
    (splits / "Moon_outer2_inner1.splits").write_bytes(b"")

    found = context.data_splits_file(experiment)
    assert found["origin"] == "resolved" and found["file"].endswith(
        "Spiral_outer2_inner1.splits"
    )

    (splits / "SpiralHard_outer2_inner1.splits").write_bytes(b"")
    assert context.data_splits_file(experiment)["file"].endswith(
        "/Spiral_outer2_inner1.splits"
    )

    manifest = {"data_splits_file": "/somewhere/else.splits"}
    (experiment / MODEL_ASSESSMENT / EXPERIMENT_MANIFEST_FILENAME).write_text(
        json.dumps(manifest)
    )
    assert context.data_splits_file(experiment) == {
        "file": "/somewhere/else.splits",
        "origin": "manifest",
        "candidates": ["/somewhere/else.splits"],
    }

    assert (
        context.data_splits_file(tmp_path / "RESULTS" / "other", [splits])["origin"]
        == "missing"
    )


def test_hyperparameter_quantities_are_endpoint_values(example_root):
    ctx = context.experiment_context(
        _sources(example_root, ["fixed_mlp"]), extract.MODEL_SELECTION
    )
    name = ctx["numeric_hyperparameters"][0]
    values = extract.endpoint_values(
        extract.Source("fixed_mlp", example_root / "fixed_mlp"),
        [f"hp:{name}"],
        scope=extract.MODEL_SELECTION,
    )
    assert len(values) and values["value"].notna().all()


def test_scatter_frontier_ranks_and_marks_the_selection(example_root):
    frontier = next(
        document for document in registry.get("scatter").template_documents()
        if document["panels"][0].get("options", {}).get("objectives")
    )
    result = render.render(frontier, root=example_root)
    frame = result.data
    assert {"pareto_rank", "is_winner"} <= set(frame.columns)
    assert (frame["pareto_rank"] == 1).any() and frame["is_winner"].any()
    table = render.render_table(
        registry.get("pareto_front").template_documents()[0], root=example_root
    ).table
    assert not table.empty


def test_sweep_over_data_fraction_fits_a_power_law(example_root):
    document = next(
        document for document in registry.get("sweep").template_documents()
        if document["panels"][0].get("options", {}).get("fit") == "power_law"
    )
    result = render.render(document, root=example_root)
    assert result.data["source"].nunique() == len(scaling_sources())
    assert result.figure.axes[0].get_xscale() == "log"


def test_registry_metadata_and_tiers():
    registry.ensure_builtins()
    for routine in registry.routines():
        info = routine.describe()
        assert info["category"] in registry.CATEGORIES
        assert info["tier"] in registry.TIERS
        if routine.kind != registry.EVALUATOR:
            assert info["help"]["summary"], routine.name
            assert {entry["section"] for entry in info["layout"]} <= set(
                registry.SECTIONS
            )
        if routine.origin.startswith("mlwiz."):
            assert routine.tier == (
                registry.SPECIAL
                if routine.kind == registry.EVALUATOR
                else registry.STANDARD
            )
    with pytest.raises(ValueError):
        registry.param(1, "bad", derive="nonsense")


def test_reference_docs_are_current():
    registry.ensure_builtins()
    builtins = [r for r in registry.routines() if r.origin.startswith("mlwiz.")]
    expected = registry.reference_rst(builtins)
    assert (
        Path(__file__).parents[2] / "docs" / "analysis_routines.rst"
    ).read_text() == expected, (
        "Run: mlwiz-plot docs --builtins > docs/analysis_routines.rst"
    )


def test_service_templates_thumbnails_and_context(example_root, workspace_home):
    service = AnalysisService(example_root, examples_folder=example_root)
    items = service.examples()
    assert {item["tier"] for item in items} == {registry.STANDARD}
    first = items[0]
    preview = service.thumbnail(first["id"])
    assert preview["kind"] in ("plot", "table")
    assert service.thumbnail(first["id"]) is preview
    with pytest.raises(ValueError):
        service.thumbnail("nope:0")
    payload = service.source_context(["fixed_mlp"], extract.FINAL_RUNS)
    assert "requirements" in payload and "fixed_mlp" in payload["data_splits"]
