"""Tests for the live progress display."""

import pytest

from mlwiz.static import (
    CONFIG_ID,
    INNER_FOLD,
    IS_FINAL,
    OUTER_FOLD,
    RUN_FAILED,
    RUN_ID,
)
from mlwiz.ui.progress_manager import ProgressManager


@pytest.mark.parametrize("inner_fold", [None, 0])
def test_failed_run_is_shown_while_viewing_it(inner_fold, capsys):
    """Final runs have no inner fold, and their failure must be shown too."""
    # In debug mode the current run is always the one being viewed.
    manager = ProgressManager(1, 1, 1, 1, 1, debug=True)

    manager._handle_message(
        {
            "type": RUN_FAILED,
            OUTER_FOLD: 0,
            INNER_FOLD: inner_fold,
            CONFIG_ID: 0,
            RUN_ID: 0,
            IS_FINAL: inner_fold is None,
            "message": "out of memory",
        }
    )

    printed = capsys.readouterr().out
    assert "Run failed: run 1 for config 1 for outer fold 1" in printed
    assert ("inner fold 1" in printed) == (inner_fold is not None)
    assert "out of memory" in printed
