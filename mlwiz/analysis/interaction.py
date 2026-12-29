"""Object identities and safe persistent styling for every Matplotlib plot.

Routines draw normal artists. This common boundary discovers them, applies
declarative style overrides and exposes an SVG object catalogue to the editor.
No data coordinates, expressions or Python callbacks are accepted from the UI.
"""

from __future__ import annotations
import hashlib
import math
import re
from collections import defaultdict

NUMBERS = {
    "alpha": (0, 1),
    "linewidth": (0, 50),
    "markersize": (0, 200),
    "fontsize": (1, 200),
    "rotation": (-360, 360),
    "zorder": (-100, 100),
}
ENUMS = {
    "linestyle": ["-", "--", ":", "-.", "none"],
    "marker": [
        "none",
        "o",
        "s",
        "^",
        "v",
        ">",
        "<",
        "D",
        "d",
        "x",
        "+",
        "*",
        ".",
        "p",
        "h",
        "|",
        "_",
    ],
    "fontweight": ["normal", "bold"],
    "fontstyle": ["normal", "italic", "oblique"],
}
STRINGS = {
    "color",
    "facecolor",
    "edgecolor",
    "text",
    "fontfamily",
    "cmap",
    "hatch",
    "label",
}
ALLOWED = set(NUMBERS) | set(ENUMS) | STRINGS | {"visible", "vmin", "vmax"}


def validate(overrides):
    """Raise an error if the style settings of a figure object are not valid."""
    if not isinstance(overrides, dict) or len(overrides) > 10000:
        raise ValueError(
            "objects must be a mapping of object identities to style settings."
        )
    for key, style in overrides.items():
        if (
            not isinstance(key, str)
            or not key
            or len(key) > 512
            or not isinstance(style, dict)
        ):
            raise ValueError("Each object style needs a string identity and a mapping.")
        if set(style) - ALLOWED:
            raise ValueError(
                f"Unknown object style properties: {sorted(set(style) - ALLOWED)}"
            )
        for name, value in style.items():
            if name in NUMBERS:
                low, high = NUMBERS[name]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not low <= value <= high
                ):
                    raise ValueError(
                        f"Object {name} must be a finite number between {low} and {high}."
                    )
            elif name in ("vmin", "vmax"):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError(f"Object {name} must be a finite number.")
            elif name in ENUMS and value not in ENUMS[name]:
                raise ValueError(f"Invalid object {name}: {value!r}.")
            elif name == "visible" and not isinstance(value, bool):
                raise ValueError("Object visible must be true or false.")
            elif name in STRINGS and (not isinstance(value, str) or len(value) > 10000):
                raise ValueError(f"Object {name} must be text.")


def _colour(value):
    from matplotlib.colors import to_hex

    try:
        return to_hex(value)
    except (ValueError, TypeError):
        return None


def _properties(artist):
    from matplotlib.text import Text
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.collections import Collection
    import numpy as np

    alpha = np.asarray(
        artist.get_alpha() if artist.get_alpha() is not None else 1
    ).reshape(-1)
    values = {
        "visible": bool(artist.get_visible()),
        "alpha": float(alpha[0]) if len(alpha) else 1.0,
    }
    if hasattr(artist, "get_zorder"):
        values["zorder"] = float(artist.get_zorder())
    if isinstance(artist, Text):
        values.update(
            text=artist.get_text(),
            color=_colour(artist.get_color()),
            fontsize=float(artist.get_fontsize()),
            fontweight="bold" if artist.get_fontweight() in ("bold", 700) else "normal",
            fontstyle=artist.get_fontstyle(),
            rotation=float(artist.get_rotation()),
            fontfamily=artist.get_fontfamily()[0],
        )
    elif isinstance(artist, Line2D):
        values.update(
            color=_colour(artist.get_color()),
            linewidth=float(artist.get_linewidth()),
            linestyle=str(artist.get_linestyle()).lower(),
            marker=str(artist.get_marker()).lower()
            if artist.get_marker() in (None, "None", "")
            else str(artist.get_marker()),
            markersize=float(artist.get_markersize()),
        )
    elif isinstance(artist, Patch):
        values.update(
            facecolor=_colour(artist.get_facecolor()),
            edgecolor=_colour(artist.get_edgecolor()),
            linewidth=float(artist.get_linewidth()),
            linestyle=str(artist.get_linestyle()).lower(),
            hatch=artist.get_hatch() or "",
        )
    elif isinstance(artist, Collection):
        if artist.get_array() is None:
            colours = artist.get_facecolors()
            if len(colours):
                values["facecolor"] = _colour(colours[0])
            colours = artist.get_edgecolors()
            if len(colours):
                values["edgecolor"] = _colour(colours[0])
        widths = artist.get_linewidths()
        if len(widths):
            values["linewidth"] = float(widths[0])
        if hasattr(artist, "get_sizes") and len(artist.get_sizes()):
            values["markersize"] = float(math.sqrt(artist.get_sizes()[0]))
            values["marker"] = ""
    if (
        hasattr(artist, "get_array")
        and artist.get_array() is not None
        and hasattr(artist, "get_cmap")
    ):
        values["cmap"] = artist.get_cmap().name
        low, high = artist.get_clim()
        if low is not None and math.isfinite(float(low)):
            values["vmin"] = float(low)
        if high is not None and math.isfinite(float(high)):
            values["vmax"] = float(high)
    return {key: value for key, value in values.items() if value is not None}


def _slug(label):
    label = str(label or "")
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", label).strip("-")[:70] or "unnamed"


def _collect(canvas, owner, overrides, axes=True):
    from matplotlib.text import Text
    from matplotlib.collections import PathCollection, PolyCollection, LineCollection

    entries = []
    seen = set()

    def add(artist, key, kind, label, style_artist=None, series=""):
        if id(artist) in seen:
            return
        seen.add(id(artist))
        if not artist.get_visible() and key not in overrides:
            return
        target = style_artist or artist
        element = (
            "mlwiz-"
            + ("figure" if owner is None else str(owner))
            + "-"
            + hashlib.sha256(key.encode()).hexdigest()[:16]
        )
        artist.set_gid(element)
        entries.append(
            {
                "artist": artist,
                "target": target,
                "key": key,
                "element_id": element,
                "panel": owner,
                "kind": kind,
                "label": label,
                "series": series,
                "override": overrides.get(key, {}),
            }
        )

    def legend(leg, key):
        add(leg.get_frame(), key + "/frame", "patch", "Legend background")
        add(leg.get_title(), key + "/title", "text", "Legend title")
        for i, text in enumerate(leg.get_texts()):
            add(text, f"{key}/text/{i}", "text", "Legend label: " + text.get_text())
        handles = getattr(leg, "legend_handles", getattr(leg, "legendHandles", []))
        for i, handle in enumerate(handles):
            if handle is not None:
                add(
                    handle, f"{key}/sample/{i}", "legend", "Legend sample " + str(i + 1)
                )

    add(
        canvas.patch,
        "figure/background",
        "patch",
        "Figure background" if owner is None else "Panel background",
    )
    if axes:
        for i, ax in enumerate(canvas.axes):
            if not ax.get_visible():
                continue
            base = f"axes/{i}"
            add(ax.patch, base + "/background", "patch", "Plot background")
            for side, spine in ax.spines.items():
                add(
                    spine,
                    base + "/spine/" + side,
                    "patch",
                    side.title() + " axis spine",
                )
            for role, text in [
                ("xlabel", ax.xaxis.label),
                ("ylabel", ax.yaxis.label),
                ("title", ax.title),
                ("left-title", ax._left_title),
                ("right-title", ax._right_title),
            ]:
                add(text, base + "/" + role, "text", role.replace("-", " ").title())
            for dimension, axis in [("x", ax.xaxis), ("y", ax.yaxis)]:
                for minor in (False, True):
                    for j, tick in enumerate(
                        axis.get_minor_ticks() if minor else axis.get_major_ticks()
                    ):
                        stem = f"{base}/{dimension}{'-minor' if minor else ''}-tick/{float(tick.get_loc()):.12g}"
                        for side, text in [
                            ("label", tick.label1),
                            ("opposite-label", tick.label2),
                        ]:
                            add(
                                text,
                                stem + "/" + side,
                                "text",
                                dimension.upper() + " tick label: " + text.get_text(),
                            )
                        for side, line in [
                            ("mark", tick.tick1line),
                            ("opposite-mark", tick.tick2line),
                        ]:
                            add(
                                line,
                                stem + "/" + side,
                                "line",
                                dimension.upper() + " tick mark",
                            )
                        add(
                            tick.gridline,
                            stem + "/grid",
                            "line",
                            dimension.upper() + " grid line",
                        )
                add(
                    axis.get_offset_text(),
                    base + "/" + dimension + "offset",
                    "text",
                    dimension.upper() + " scientific offset",
                )
            counts = defaultdict(int)
            bar_names = {}
            for container in ax.containers:
                if hasattr(container, "patches"):
                    for j, patch in enumerate(container.patches):
                        bar_names[id(patch)] = (str(container.get_label()), j)
            for family, artists in [
                ("line", ax.lines),
                ("collection", ax.collections),
                ("patch", ax.patches),
                ("image", ax.images),
                ("text", ax.texts),
                ("artist", ax.artists),
            ]:
                for artist in artists:
                    original = artist.get_label()
                    label = (
                        original
                        if original and not str(original).startswith("_")
                        else ""
                    )
                    stem = family + "/" + (_slug(label) if label else "unnamed")
                    number = counts[stem]
                    counts[stem] += 1
                    key = f"{base}/{stem}/{number}"
                    kind = family
                    series = label if family in ("line", "collection") else ""
                    if family == "collection":
                        kind = (
                            "points"
                            if isinstance(artist, PathCollection)
                            else "band"
                            if isinstance(artist, PolyCollection)
                            else "line"
                            if isinstance(artist, LineCollection)
                            else "image"
                        )
                    if id(artist) in bar_names:
                        bars, index = bar_names[id(artist)]
                        key = f"{base}/bar/{_slug(bars)}/{index}"
                        label = (
                            f"{bars} · bar {index + 1}"
                            if not bars.startswith("_")
                            else str(index + 1)
                        )
                        series = "" if bars.startswith("_") else bars
                        kind = "bar"
                    description = {
                        "points": "Point series (all points)",
                        "band": "Filled area / band",
                        "line": "Curve or error bar",
                        "bar": "Bar",
                        "patch": "Shape",
                        "image": "Colour-mapped object",
                        "text": "Annotation",
                        "artist": "Plot decoration",
                    }[kind]
                    if isinstance(artist, Text):
                        label = artist.get_text()
                    target = (
                        getattr(getattr(ax, "_colorbar", None), "mappable", None)
                        if family in ("image", "collection")
                        and getattr(ax, "_colorbar", None)
                        else None
                    )
                    add(
                        artist,
                        key,
                        kind,
                        description + (": " + label if label else ""),
                        target,
                        series,
                    )
                    arrow = getattr(artist, "arrow_patch", None)
                    if arrow is not None:
                        add(arrow, key + "/arrow", "patch", "Annotation arrow")
            if ax.get_legend():
                legend(ax.get_legend(), base + "/legend")
    for i, text in enumerate(canvas.texts):
        role = next(
            (
                key
                for key, attr in [
                    ("title", "_suptitle"),
                    ("xlabel", "_supxlabel"),
                    ("ylabel", "_supylabel"),
                ]
                if text is getattr(canvas, attr, None)
            ),
            f"text/{i}",
        )
        add(text, "figure/" + role, "text", "Figure " + role)
    for i, leg in enumerate(canvas.legends):
        legend(leg, f"figure/legend/{i}")
    for family in ("patches", "lines", "artists", "images"):
        for i, artist in enumerate(getattr(canvas, family, [])):
            add(artist, f"figure/{family}/{i}", "artist", "Figure decoration")
    return entries


def _set(artist, name, value):
    if name in ("vmin", "vmax"):
        low, high = artist.get_clim()
        low, high = (value, high) if name == "vmin" else (low, value)
        if low is not None and high is not None and low >= high:
            raise ValueError("Colour limits require minimum < maximum.")
        artist.set_clim(low, high)
    elif name == "markersize" and hasattr(artist, "set_sizes"):
        import numpy as np

        sizes = artist.get_sizes()
        artist.set_sizes(np.full(max(1, len(sizes)), float(value) ** 2))
    elif name == "marker" and hasattr(artist, "set_paths"):
        from matplotlib.markers import MarkerStyle

        marker = MarkerStyle(value)
        artist.set_paths([marker.get_path().transformed(marker.get_transform())])
    else:
        setter = getattr(artist, "set_" + name, None)
        if setter is None:
            raise ValueError(f"This object does not support {name}.")
        setter(value)


def finish(figure, document, owners):
    """Lay out the complete figure, style and tag its objects, and measure its margins.

    ``figure_bytes`` reuses the layout and the margins for every file. Styles
    of single objects can move others, so only then the layout is repeated.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import matplotlib
    from mlwiz.analysis import render, documents

    scopes = [(canvas, owner, view.objects, True) for owner, canvas, view in owners]
    if isinstance(document, documents.Figure):
        scopes.append((figure, None, document.objects, False))
    styled = any(overrides for _, _, overrides, _ in scopes)
    with render._RENDER_LOCK, matplotlib.rc_context(getattr(figure, "_mlwiz_rc", {})):
        shown_dpi = figure.dpi
        figure.dpi = matplotlib.rcParams["savefig.dpi"]  # text sizes are rounded to pixels
        renderer = FigureCanvasAgg(figure).get_renderer()
        for _ in range(2 if styled else 1):
            figure.draw_without_rendering()
            entries = [
                entry
                for canvas, owner, overrides, axes in scopes
                for entry in _collect(canvas, owner, overrides, axes)
            ]
            for entry in entries:
                _apply(entry)
        if styled:
            figure.draw_without_rendering()
        figure._mlwiz_objects = entries
        figure._mlwiz_box = figure.get_tightbbox(renderer).padded(render.MARGIN)
        figure.dpi = shown_dpi
    return figure


def _apply(entry):
    """Apply the styles that the user gave to one object."""
    target, styles = entry["target"], dict(entry["override"])
    if not styles:
        return
    limits = {name: styles.pop(name) for name in ("vmin", "vmax") if name in styles}
    if limits:
        low, high = target.get_clim()
        low, high = limits.get("vmin", low), limits.get("vmax", high)
        if low >= high:
            raise ValueError("Colour limits require minimum < maximum.")
        target.set_clim(low, high)
    allowed = _properties(target)
    for name, value in styles.items():
        if name not in allowed:
            raise ValueError(f"{entry['label']} does not support {name}.")
        _set(target, name, value)


def describe(figure):
    """JSON-safe fields for the object-style dialog; artist references stay server-side."""
    output = []
    for entry in getattr(figure, "_mlwiz_objects", []):
        values = _properties(entry["target"])
        properties = []
        for name, value in values.items():
            labels = {
                "alpha": "Opacity",
                "color": "Colour",
                "facecolor": "Fill colour",
                "edgecolor": "Outline colour",
                "linewidth": "Line width",
                "markersize": "Marker size",
                "fontsize": "Font size",
                "fontfamily": "Font family",
                "fontweight": "Font weight",
                "fontstyle": "Font style",
                "vmin": "Colour minimum",
                "vmax": "Colour maximum",
                "cmap": "Colour map",
                "zorder": "Drawing order",
                "linestyle": "Line style",
                "hatch": "Fill pattern",
            }
            field = {
                "name": name,
                "value": value,
                "label": labels.get(name, name.replace("_", " ").title()),
            }
            if name in NUMBERS:
                field.update(
                    type="number", minimum=NUMBERS[name][0], maximum=NUMBERS[name][1]
                )
            elif name in ("vmin", "vmax"):
                field["type"] = "number"
            elif name in ENUMS:
                field.update(type="select", choices=ENUMS[name])
            elif name == "cmap":
                import matplotlib

                field.update(type="select", choices=list(matplotlib.colormaps))
            elif name == "visible":
                field["type"] = "checkbox"
            elif name in ("color", "facecolor", "edgecolor"):
                field["type"] = "color"
            else:
                field["type"] = "text"
            properties.append(field)
        output.append(
            {
                key: entry[key]
                for key in ("key", "element_id", "panel", "kind", "label", "series")
            }
            | {"properties": properties}
        )
    return output
