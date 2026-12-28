"""Aggregation helpers shared by every plot and table routine.

All functions take and return tidy :class:`pandas.DataFrame` objects. Spread
conventions are fixed here so that every figure uses the same definitions:

``std``   standard deviation across runs (``ddof=0``, as MLWiz reports)
``sample_std`` sample standard deviation (``ddof=1``, as pandas reports)
``sem``   standard error of the mean
``ci95``  normal-approximation 95% confidence interval half-width
``minmax`` minimum and maximum
``none``  no band
"""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from mlwiz.evaluation.util import direction_to_comparator, pareto_fronts

SPREADS = ("std", "sample_std", "sem", "ci95", "minmax", "none")


def group_label_columns(group_by: Sequence[str]) -> list[str]:
    """Map user-facing grouping names to frame columns.

    ``"source"``, ``"config"``, ``"run"``, ``"outer_fold"``, ``"inner_fold"``
    and ``"quantity"`` are used as-is; ``"hp:<name>"`` or ``"hp.<name>"``
    selects the flattened hyperparameter column ``hp.<name>``.
    """
    columns = []
    for name in group_by:
        if name.startswith("hp:"):
            columns.append("hp." + name[3:])
        else:
            columns.append(name)
    return columns


def summarize(
    frame: pd.DataFrame,
    by: Sequence[str],
    value: str = "value",
    spread: str = "std",
) -> pd.DataFrame:
    """Return ``by`` + ``mean``, ``lower``, ``upper``, ``spread``, ``n`` per group.

    Missing values are ignored. ``lower``/``upper`` equal ``mean`` when
    ``spread="none"`` or a group holds a single value.
    """
    if spread not in SPREADS:
        raise ValueError(f"Unknown spread '{spread}'; use one of {SPREADS}.")
    by = list(by)
    data = frame.dropna(subset=[value])
    if data.empty:
        return pd.DataFrame(columns=by + ["mean", "lower", "upper", "spread", "n"])
    keyed = data.copy()
    for column in by:
        keyed[column] = keyed[column].map(_hashable)
    grouped = keyed.groupby(by, sort=False, dropna=False)[value] if by else [((), keyed[value])]
    rows = []
    for key, values in grouped:
        key = key if isinstance(key, tuple) else (key,)
        array = values.to_numpy(dtype=float)
        mean = float(array.mean())
        lower, upper, width = _band(array, mean, spread)
        rows.append({**dict(zip(by, key)), "mean": mean, "lower": lower, "upper": upper, "spread": width, "n": len(array)})
    return pd.DataFrame(rows, columns=by + ["mean", "lower", "upper", "spread", "n"])


def _hashable(value):
    if isinstance(value, (list, dict)):
        return repr(value)
    return value


def _band(array: np.ndarray, mean: float, spread: str) -> tuple[float, float, float]:
    if spread == "none" or len(array) < 2:
        return mean, mean, 0.0
    if spread == "minmax":
        return float(array.min()), float(array.max()), float(array.max() - array.min()) / 2
    std = float(array.std(ddof=1 if spread == "sample_std" else 0))
    if spread in ("std", "sample_std"):
        width = std
    elif spread == "sem":
        width = std / math.sqrt(len(array))
    else:
        width = float(stats.norm.ppf(0.975)) * std / math.sqrt(len(array))
    return mean - width, mean + width, width


def summarize_series(
    series: pd.DataFrame,
    by: Sequence[str],
    spread: str = "std",
    x: str = "x",
) -> pd.DataFrame:
    """Aggregate histories across runs at each ``x``; returns ``by`` + ``x`` + summary columns."""
    if series.empty:
        return pd.DataFrame(columns=list(by) + [x, "mean", "lower", "upper", "spread", "n"])
    data = series.dropna(subset=["value"]).copy()
    by = list(by)
    for column in by:
        data[column] = data[column].map(_hashable)
    grouped = data.groupby(by + [x], sort=True, dropna=False)["value"]
    mean = grouped.mean()
    count = grouped.count()
    if spread == "minmax":
        lower, upper = grouped.min(), grouped.max()
        width = (upper - lower) / 2
    elif spread == "none":
        lower = upper = mean
        width = mean * 0
    else:
        std = grouped.std(ddof=1 if spread == "sample_std" else 0).fillna(0.0)
        if spread in ("std", "sample_std"):
            width = std
        elif spread == "sem":
            width = std / np.sqrt(count)
        elif spread == "ci95":
            width = float(stats.norm.ppf(0.975)) * std / np.sqrt(count)
        else:
            raise ValueError(f"Unknown spread '{spread}'; use one of {SPREADS}.")
        lower, upper = mean - width, mean + width
    out = pd.DataFrame(
        {"mean": mean, "lower": lower, "upper": upper, "spread": width, "n": count}
    ).reset_index()
    return out


def smooth(
    frame: pd.DataFrame,
    window: int,
    by: Sequence[str],
    columns: Sequence[str] = ("value",),
    x: str = "x",
) -> pd.DataFrame:
    """Centered rolling mean of ``columns`` over ``x`` within each group; ``window<=1`` is a no-op."""
    if window is None or window <= 1 or frame.empty:
        return frame
    data = frame.sort_values(list(by) + [x]).copy()
    keys = [data[column].map(_hashable) for column in by]
    for column in columns:
        if keys:
            data[column] = data.groupby(keys, sort=False, dropna=False)[column].transform(
                lambda s: s.rolling(window, center=True, min_periods=1).mean()
            )
        else:
            data[column] = data[column].rolling(window, center=True, min_periods=1).mean()
    return data


def downsample(frame: pd.DataFrame, max_points: int, by: Sequence[str], x: str = "x") -> pd.DataFrame:
    """Keep at most ``max_points`` evenly spaced ``x`` values per group (always keeping the last)."""
    if max_points is None or max_points <= 0 or frame.empty:
        return frame
    xs = np.sort(frame[x].dropna().unique())
    if len(xs) <= max_points:
        return frame
    keep = set(xs[np.unique(np.linspace(0, len(xs) - 1, max_points).round().astype(int))])
    return frame[frame[x].isin(keep)]


def pareto_rank(
    frame: pd.DataFrame,
    objectives: Mapping[str, str],
    id_column: Optional[str] = None,
) -> pd.Series:
    """Return the 1-based Pareto front index of each row (1 = non-dominated).

    ``objectives`` maps column names to ``"max"`` or ``"min"``. Dominance uses
    :func:`mlwiz.evaluation.util.pareto_fronts`, the same routine MLWiz uses
    for Pareto model selection. Rows with missing objectives get ``NaN``.
    """
    valid = frame.dropna(subset=list(objectives))
    ranks = pd.Series(np.nan, index=frame.index, dtype=float)
    if valid.empty:
        return ranks
    criteria = [(column, direction_to_comparator(direction)) for column, direction in objectives.items()]
    configurations = [
        (index, {column: float(row[column]) for column in objectives})
        for index, row in valid.iterrows()
    ]
    for front_number, front in enumerate(pareto_fronts(configurations, criteria), start=1):
        for index, _ in front:
            ranks.loc[index] = front_number
    return ranks


def relative_to(frame: pd.DataFrame, value: str, reference: pd.Series) -> pd.Series:
    """Express ``frame[value]`` as a percentage of ``reference`` aligned on the index."""
    return 100.0 * frame[value] / reference


_SCALES = {"thousands": (1e3, "k"), "millions": (1e6, "M")}


def _number_scale(mean: float, number: str) -> tuple[float, str]:
    """Divisor and suffix of a number format; ``auto`` depends on the magnitude."""
    if number == "auto":
        magnitude = abs(mean)
        number = (
            "millions"
            if magnitude >= 1e6
            else "thousands"
            if magnitude >= 1e4
            else "plain"
        )
    return _SCALES.get(number, (1.0, ""))


def format_value(
    mean: float,
    spread: Optional[float],
    decimals: int,
    show_spread: bool,
    style: str = "±",
    number: str = "plain",
) -> str:
    """Text of a value and, if wanted, of its spread; missing values become a dash."""
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "–"
    scale, suffix = _number_scale(float(mean), number)
    text = f"{mean / scale:.{decimals}f}{suffix}"
    if (
        show_spread
        and spread is not None
        and not (isinstance(spread, float) and math.isnan(spread))
    ):
        value = f"{spread / scale:.{decimals}f}{suffix}"
        text += f" ({value})" if style == "()" else f" ± {value}"
    return text
