"""Fixtures shared by the analysis tests."""

from __future__ import annotations

import pytest

from mlwiz.analysis.examples import build_example_results


@pytest.fixture(scope="session")
def example_root(tmp_path_factory):
    """Synthetic result tree with three experiments (built once per session)."""
    return build_example_results(tmp_path_factory.mktemp("analysis") / "results")


@pytest.fixture
def workspace_home(tmp_path, monkeypatch):
    """Keep workspaces out of the user's cache folder."""
    home = tmp_path / "workspaces"
    monkeypatch.setenv("MLWIZ_WORKSPACE_HOME", str(home))
    return home
