"""Reference model implementations shipped with MLWiz.

Re-exports vector, time-series, and graph models used by examples and tests.
"""

from mlwiz.util import require_pyg

from .timeseries import *
from .vector import *


def __getattr__(name: str):
    """Import the graph model only when it is used, because it needs PyG."""
    if name == "DGN":
        require_pyg()
        from .graph import DGN

        return DGN
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
