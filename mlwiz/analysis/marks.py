"""Reusable marks: routines prepare scientific summaries; marks draw them.

No input discovery, cohort selection or aggregation occurs in this module.
Trajectory and scatter views share these controls and drawing primitives.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from mlwiz.analysis.registry import param


@dataclass
class MarkParams:
    """Options shared by curves and scatter plots."""

    point_labels: dict = param(
        {},
        "Optional coordinate-to-text annotations, drawn next to each measured point or bar.",
        stage="draw",
        section="appearance",
        label="point annotations",
    )
    value_floor: Optional[float] = param(
        None,
        "Optional display floor for values, useful on logarithmic axes; exported data stays unchanged.",
        stage="draw",
        section="appearance",
        label="value display floor",
    )
    mark: str = param(
        "line",
        "Draw connected lines, separate points or bars.",
        choices=["line", "points", "bar"],
        stage="draw",
        section="appearance",
    )
    uncertainty: str = param(
        "band",
        "How to display the chosen spread.",
        choices=["band", "bars", "none"],
        stage="draw",
        section="appearance",
    )
    horizontal: bool = param(
        False, "Swap the value and coordinate axes.", stage="draw", section="appearance"
    )
    stacked: bool = param(
        False,
        "Stack bar series instead of placing them side by side.",
        stage="draw",
        section="appearance",
    )
    marker_size: float = param(
        3.0,
        "Marker diameter in points (0 hides markers).",
        stage="draw",
        section="appearance",
    )
    line_width: float = param(
        1.2, "Line width in points.", stage="draw", section="appearance"
    )
    opacity: float = param(
        1.0, "Mark opacity from 0 to 1.", stage="draw", section="appearance"
    )
    series_styles: dict = param(
        {},
        "Override individual series by legend label: colour, marker, linestyle, label, mark or opacity.",
        stage="draw",
        section="appearance",
        label="per-series appearance",
        widget="series_styles",
    )


def draw_series(ax, curves, params):
    """Draw x/mean/lower/upper summaries, retaining native editable artists."""
    if not 0 <= params.opacity <= 1 or params.marker_size < 0 or params.line_width < 0:
        raise ValueError(
            "Opacity must be between 0 and 1; marker size and line width must be nonnegative."
        )
    bottoms = {}
    bar_count = sum(
        params.series_styles.get(curve["label"], {}).get("mark", params.mark) == "bar"
        and params.series_styles.get(curve["label"], {}).get("visible", True)
        for curve in curves
    )
    bar_index = 0
    values = sorted(set(float(x) for curve in curves for x in curve["data"]["x"]))
    spacing = min(np.diff(values)) if len(values) > 1 else 1.0
    for curve in curves:
        data = curve["data"].sort_values("x")
        label = curve["label"]
        override = params.series_styles.get(label, {})
        allowed = {
            "color",
            "marker",
            "linestyle",
            "label",
            "mark",
            "opacity",
            "line_width",
            "marker_size",
            "visible",
        }
        if not isinstance(override, dict) or set(override) - allowed:
            raise ValueError(f"Invalid per-series appearance for {label!r}.")
        style = {**curve["style"], **override}
        if style.get("visible") is False:
            continue
        mark = style.get("mark", params.mark)
        if mark not in ("line", "points", "bar"):
            raise ValueError(f"Unknown series mark {mark!r}.")
        opacity = style.get("opacity", params.opacity)
        if not 0 <= opacity <= 1:
            raise ValueError("Series opacity must be between 0 and 1.")
        label = style.get("label", label)
        color = style["color"]
        x = data["x"].to_numpy(float)
        y = data["mean"].to_numpy(float)
        lower, upper = data["lower"].to_numpy(float), data["upper"].to_numpy(float)
        if params.value_floor is not None:
            y = np.maximum(y, params.value_floor)
            lower, upper = (
                np.maximum(lower, params.value_floor),
                np.maximum(upper, params.value_floor),
            )
        if mark == "bar":
            width = spacing * 0.8 / (1 if params.stacked else max(bar_count, 1))
            positions = (
                x if params.stacked else x + (bar_index - (bar_count - 1) / 2) * width
            )
            base = (
                np.array([bottoms.get(float(v), 0.0) for v in x])
                if params.stacked
                else np.zeros(len(x))
            )
            if params.horizontal:
                ax.barh(
                    positions,
                    y,
                    left=base,
                    height=width,
                    color=color,
                    alpha=opacity,
                    label=label,
                )
            else:
                ax.bar(
                    positions,
                    y,
                    bottom=base,
                    width=width,
                    color=color,
                    alpha=opacity,
                    label=label,
                )
            if params.stacked:
                for value, height in zip(x, base + y):
                    bottoms[float(value)] = height
            bar_index += 1
        else:
            xy = (y, x) if params.horizontal else (x, y)
            ax.plot(
                *xy,
                color=color,
                alpha=opacity,
                label=label,
                linestyle=style.get("linestyle", "-") if mark == "line" else "none",
                linewidth=style.get("line_width", params.line_width),
                marker=style.get("marker", "o")
                if style.get("marker_size", params.marker_size)
                else "none",
                markersize=style.get("marker_size", params.marker_size),
            )
        draw_point_labels(ax, x, y, params)
        if params.uncertainty == "band" and mark == "line":
            fill = ax.fill_betweenx if params.horizontal else ax.fill_between
            fill(x, lower, upper, color=color, alpha=0.18 * opacity, linewidth=0)
        elif params.uncertainty != "none":
            spread = np.maximum(0, np.array([y - lower, upper - y]))
            if params.horizontal:
                ax.errorbar(
                    y,
                    x,
                    xerr=spread,
                    fmt="none",
                    ecolor=color,
                    capsize=2,
                    linewidth=0.7,
                )
            else:
                ax.errorbar(
                    x,
                    y,
                    yerr=spread,
                    fmt="none",
                    ecolor=color,
                    capsize=2,
                    linewidth=0.7,
                )


def draw_point_labels(ax, coordinates, values, params):
    """The same coordinate annotations work for curves, bars and scatter."""
    for coordinate, text in params.point_labels.items():
        matches = np.flatnonzero(
            np.isclose(coordinates, float(coordinate), rtol=1e-9, atol=1e-12)
        )
        for index in matches:
            px, py = (
                (float(values[index]), float(coordinates[index]))
                if params.horizontal
                else (float(coordinates[index]), float(values[index]))
            )
            ax.annotate(
                str(text),
                (px, py),
                xytext=(4, 0) if params.horizontal else (0, 4),
                textcoords="offset points",
                va="center" if params.horizontal else "bottom",
                ha="left" if params.horizontal else "center",
                fontsize="x-small",
            )


def draw_points(ax, frame, params, style, label, error_bars=False):
    """Scatter uses the same series styles/marks while retaining native point artists."""
    override = params.series_styles.get(label, {})
    allowed = {
        "color",
        "marker",
        "linestyle",
        "label",
        "mark",
        "opacity",
        "line_width",
        "marker_size",
        "visible",
    }
    if not isinstance(override, dict) or set(override) - allowed:
        raise ValueError(f"Invalid per-series appearance for {label!r}.")
    style = {**style, **override}
    if style.get("visible") is False:
        return False
    if style.get("mark", params.mark) != "points":
        summary = frame.rename(columns={"y": "mean"}).assign(
            lower=frame.y - frame.get("y_std", 0), upper=frame.y + frame.get("y_std", 0)
        )
        draw_series(ax, [{"data": summary, "label": label, "style": style}], params)
        return True
    opacity = style.get("opacity", params.opacity)
    size = style.get("marker_size", params.marker_size)
    if not 0 <= opacity <= 1 or size < 0:
        raise ValueError(
            "Opacity must be between 0 and 1; marker size must be nonnegative."
        )
    x, y = frame.x, frame.y
    if params.value_floor is not None:
        y = y.clip(lower=params.value_floor)
    draw_point_labels(ax, x.to_numpy(float), y.to_numpy(float), params)
    if params.horizontal:
        x, y = y, x
    ax.scatter(
        x,
        y,
        s=size**2,
        color=style["color"],
        marker=style.get("marker", "o"),
        alpha=opacity,
        label=style.get("label", label),
        zorder=3,
        edgecolor="black",
        linewidth=0.3,
    )
    if error_bars and params.uncertainty != "none" and "x_std" in frame:
        xe, ye = frame.x_std, frame.y_std
        ax.errorbar(
            x,
            y,
            xerr=ye if params.horizontal else xe,
            yerr=xe if params.horizontal else ye,
            fmt="none",
            ecolor=style["color"],
            alpha=0.5,
            linewidth=0.6,
        )

    return True
