"""How evaluations and renders say what they are doing.

They call ``report(stage, detail, completed, total)`` before every step, for
example ``report("Drawing", "plot 5 of 12", 4, 12)``. The dashboard shows it in
the editor and in Saved, the commands print it. A report may raise
:class:`Cancelled` to stop the work.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Callable, Iterator

Report = Callable[[str, str, int, int], None]

EVALUATING = "Evaluating"
READING = "Reading the experiments"
DRAWING = "Drawing"


class Cancelled(Exception):
    """The user stopped the work."""


def silent(stage: str, detail: str = "", completed: int = 0, total: int = 0) -> None:
    """Report nothing."""


@contextmanager
def printed() -> Iterator[Report]:
    """Report on stderr: on one line in a terminal, else one line per step."""
    clear, end = ("\r\x1b[K", "") if sys.stderr.isatty() else ("", "\n")

    def report(stage: str, detail: str = "", completed: int = 0, total: int = 0) -> None:
        print(f"{clear}{stage} · {detail}", end=end, file=sys.stderr, flush=True)

    try:
        yield report
    finally:
        print(clear, end="", file=sys.stderr, flush=True)
