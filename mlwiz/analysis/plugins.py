"""The language of project plots: three decorators for plain functions.

``@evaluator``
    A function of one trained run that returns what you measure on it.
``@plot``
    A function that draws the rows of an evaluator on a Matplotlib axis.
``@figures``
    A function that yields figures and tables to install in the dashboard.

For example::

    from typing import Literal
    from mlwiz.analysis import evaluator, plot

    @evaluator
    def gap(run):
        \"\"\"Generalization gap of every final run.\"\"\"
        return {"gap": run.results["training_main_score"] - run.results["test_main_score"]}

    @plot(gap)
    def gap_bars(ax, data, color: Literal["black", "gray"] = "gray"):
        \"\"\"Generalization gap per experiment\"\"\"
        ax.bar(*zip(*data.groupby("source")["gap"].mean().items()), color=color)

    # mlwiz-dashboard --logdir RESULTS --plugins this_file.py

The registered name of a function is ``<top package>.<function>``. The first
line of its docstring is the title, the rest is the description.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Optional, Sequence

from mlwiz.analysis import extract, registry
from mlwiz.analysis.registry import AxesParams, param

_EVALUATORS: dict[str, "Evaluator"] = {}
_FIGURES: dict[str, Callable] = {}


@dataclass(frozen=True)
class Evaluator:
    """A registered ``@evaluator`` function; :mod:`mlwiz.analysis.evaluations` runs it."""

    name: str
    function: Callable
    title: str
    description: str
    by: tuple[str, ...]
    scope: str
    checkpoint: str
    device: str
    prepare: Optional[Callable]

    @property
    def file(self) -> Path:
        """The plugin file; its results are out of date when it changes."""
        return Path(inspect.getfile(self.function))


def _name(function: Callable) -> str:
    return f"{function.__module__.partition('.')[0]}.{function.__name__}"


def _documentation(function: Callable) -> tuple[str, str]:
    """Title and description from the docstring."""
    title, _, description = (inspect.getdoc(function) or "").partition("\n")
    title = title.rstrip(".") or function.__name__.replace("_", " ").capitalize()
    return title, " ".join(description.split()) or title


def _add(registered: dict[str, Any], name: str, value: Any, module: Callable[[Any], str]) -> None:
    """Register ``value``, unless another module already uses the name."""
    if name in registered and module(registered[name]) != module(value):
        raise ValueError(f"'{name}' is already registered by {module(registered[name])}.")
    registered[name] = value


def evaluator(
    function: Optional[Callable] = None,
    *,
    by: Sequence[str] = (),
    scope: str = extract.FINAL_RUNS,
    checkpoint: str = "best",
    device: str = "cpu",
    prepare: Optional[Callable[[Any, dict], None]] = None,
) -> Callable:
    """Register ``function(run)``, which measures one trained run.

    ``run`` is a :class:`~mlwiz.analysis.checkpoints.LoadedRun`: ``run.model``,
    ``run.loaders()``, ``run.config``, ``run.results`` and ``run.epoch`` are
    loaded when first used, and gradients are disabled. Return a dictionary of
    numbers. To return several rows, give anything that ``pandas.DataFrame``
    accepts and name in ``by`` the columns that say what each row is, such as
    ``by=["layer"]``. All other columns are measured numbers.

    ``scope`` selects ``"final_runs"`` or ``"model_selection"`` runs;
    ``checkpoint``, ``device`` and ``prepare`` are those of
    :func:`~mlwiz.analysis.checkpoints.load_run`.
    """
    if isinstance(by, str):
        raise TypeError('by is a list of column names, for example by=["layer"].')
    if scope not in extract.SCOPES:
        raise ValueError(f"scope must be one of {extract.SCOPES}.")

    def register(function: Callable) -> Callable:
        entry = Evaluator(
            _name(function), function, *_documentation(function), tuple(by), scope, checkpoint, device, prepare
        )
        _add(_EVALUATORS, entry.name, entry, lambda item: item.function.__module__)
        return function

    return register if function is None else register(function)


def plot(source: Callable) -> Callable:
    """Register ``draw(ax, data, **options)``, which draws the rows of the evaluator ``source``.

    ``data`` has the columns that the evaluator returned and those that
    identify the run (:data:`mlwiz.analysis.extract.RUN_KEYS`). Every other
    argument needs a default and becomes an option in the dashboard;
    ``Literal["a", "b"]`` gives a list of choices. The axis already has the
    style of the figure. The labels, scales, limits and title that you set on
    it stay, unless the figure sets its own.
    """
    evaluation = _name(source)
    if evaluation not in _EVALUATORS:
        raise TypeError(f"{evaluation} is not an evaluator; write @plot(evaluator) above the function that draws.")

    def register(draw: Callable) -> Callable:
        from mlwiz.analysis import render

        title, description = _documentation(draw)
        params, names = _options(draw)

        @functools.wraps(draw)
        def draw_figure(frame, options, ctx):
            figure, ax = render.new_figure(ctx)
            if not frame.empty:
                draw(ax, frame, **{name: getattr(options, name) for name in names})
            _finish(figure, ax, options)
            return figure

        registry.register_plot(
            _name(draw),
            params=params,
            data=lambda ctx, _: ctx.records,
            title=title,
            description=description,
            evaluation=evaluation,
        )(draw_figure)
        return draw

    return register


def _finish(figure, ax, options: AxesParams) -> None:
    """Apply the options of every plot; what the function set stays where an option has its default."""
    from mlwiz.analysis import render

    scales = {
        name: getattr(ax, f"get_{name}")()
        for name in ("xscale", "yscale")
        if getattr(options, name) == "linear"
    }
    options = dataclasses.replace(options, **scales)
    render.apply_axes(ax, options, ax.get_xlabel(), ax.get_ylabel(), ax.get_title())
    if ax.get_legend() and options.legend != "best":
        ax.get_legend().remove()
    if not ax.get_legend():
        render.finish_legend(figure, [ax], options)


def _options(draw: Callable) -> tuple[type, list[str]]:
    """The options of ``draw``, added to those of every plot, and their names."""
    hints = typing.get_type_hints(draw)
    reserved = {item.name for item in dataclasses.fields(AxesParams)}
    options = []
    for item in list(inspect.signature(draw).parameters.values())[2:]:
        if item.default is item.empty:
            raise TypeError(f"{_name(draw)}: the option '{item.name}' needs a default value.")
        if item.name in reserved:
            raise TypeError(f"{_name(draw)}: every plot already has the option '{item.name}'; rename yours.")
        annotation = hints.get(item.name, type(item.default))
        choices = None
        if typing.get_origin(annotation) is Literal:
            choices = list(typing.get_args(annotation))
            annotation = type(choices[0])
        options.append((item.name, annotation, param(item.default, choices=choices, stage="draw")))
    params = dataclasses.make_dataclass(f"{draw.__name__}_options", options, bases=(AxesParams,))
    return params, [name for name, *_ in options]


def figures(function: Callable) -> Callable:
    """Register ``function(experiments)``, which yields documents for the dashboard.

    ``experiments`` lists the experiment folders, relative to the results
    folder. A document may contain the functions of a plugin instead of their
    names, such as ``{"plot": gap_bars}``. The dashboard installs the documents
    in Saved when it starts, and keeps those that you edited there.
    """
    _add(_FIGURES, _name(function), function, lambda item: item.__module__)
    return function


def get_evaluator(name: str) -> Evaluator:
    """Return a registered evaluator."""
    if name not in _EVALUATORS:
        raise ValueError(f"No evaluator named '{name}'. Is the plugin that registers it loaded (--plugins)?")
    return _EVALUATORS[name]


def evaluators() -> list[Evaluator]:
    """Return the registered evaluators, sorted by name."""
    return [_EVALUATORS[name] for name in sorted(_EVALUATORS)]


def shipped_figures(experiments: Iterable[str]) -> list[dict]:
    """Every document that the loaded plugins ship for ``experiments``."""
    experiments = list(experiments)
    return [_with_names(document) for function in _FIGURES.values() for document in function(experiments)]


def _with_names(value: Any) -> Any:
    """``value`` with the registered name in place of every function."""
    if isinstance(value, dict):
        return {key: _with_names(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_with_names(item) for item in value]
    return _name(value) if callable(value) else value
