"""Command-line entry points ``mlwiz-plot`` and ``mlwiz-table``.

Examples::

    mlwiz-plot list
    mlwiz-plot schema                 # document structure; mlwiz-plot schema curves for one plot
    mlwiz-plot render document.json --root RESULTS -o figure.pdf --data figure.csv
    mlwiz-plot split document.json --root RESULTS --panel 0 --by hp:optimizer.args.lr
    mlwiz-plot evaluate my_evaluator --root RESULTS --source MLP/exp --params '{"batch": 1}'
    mlwiz-table document.json --root RESULTS --format latex -o table.tex
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from mlwiz.analysis import registry, render, documents
from mlwiz.analysis.extract import Source
from mlwiz.analysis.workspace import Workspace


STRICT_HELP = "Exit with status 1 and write nothing when the render gives a warning, such as missing data."


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--plugins",
        default="",
        help="Comma-separated modules that register project plots, tables or evaluators.",
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Folder added to sys.path so plugin modules import.",
    )


def _setup(args) -> None:
    root = str(Path(args.project_root).expanduser().resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    registry.load_plugins([m for m in args.plugins.split(",") if m.strip()])


def _read_document(path: str, root: Optional[Path] = None) -> dict:
    """Read a YAML/JSON document, upgrading the old format with a warning."""
    text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    payload = documents.loads(text)
    if isinstance(payload, dict) and "document" in payload:
        payload = payload["document"]
    elif isinstance(payload, dict) and "spec" in payload and "routine" not in payload:
        payload = payload["spec"]
    resolve = (lambda d, i, by: documents.split_values(d, i, by, root)) if root else None
    migrated, notes = documents.migrate(payload, resolve)
    if migrated is not payload:
        print(f"warning: {path} uses the old document format; converted it (save the output of 'mlwiz-plot migrate').", file=sys.stderr)
        for note in notes:
            print(f"warning: {note}", file=sys.stderr)
    return migrated


def _report(warnings: list[str], strict: bool) -> bool:
    """Print render warnings; return whether the output may be written."""
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if strict and warnings:
        print("error: nothing was written because --strict treats warnings as errors.", file=sys.stderr)
        return False
    return True


def _workspace(args, root: Path) -> Optional[Workspace]:
    folder = getattr(args, "workspace", None)
    return Workspace(root, Path(folder) if folder else None)


def _list(args) -> int:
    for routine in registry.routines(args.kind):
        print(f"{routine.kind:9s} {routine.name}  ({routine.origin})")
        print(f"          {routine.description}")
        if args.verbose:
            for item in registry.schema(routine.params):
                choices = f" one of {item['choices']}" if item["choices"] else ""
                print(
                    f"            {item['name']}: {item['type']} = {item['default']!r}{choices}  [{item['stage']}] {item['help']}"
                )
    return 0


def _schema(args) -> int:
    if args.name:
        print(json.dumps(registry.get(args.name).describe(), indent=2, default=str))
        return 0
    print(json.dumps(documents.schema(), indent=2, default=str))
    return 0


def _migrate(args) -> int:
    root = Path(args.root).expanduser().resolve()
    document = _read_document(args.document, root)
    print(json.dumps(document, indent=2))
    documents.validate(document, root)
    return 0


def _split(args) -> int:
    root = Path(args.root).expanduser().resolve()
    payload = _read_document(args.document, root)
    values = json.loads(args.values) if args.values else documents.split_values(payload, args.panel, args.by, root)
    print(json.dumps(documents.split_panel(payload, args.panel, args.by, values), indent=2))
    return 0


def _docs(args) -> int:
    items = [
        r
        for r in registry.routines()
        if not args.builtins or r.origin.startswith("mlwiz.")
    ]
    print(registry.reference_rst(items), end="")
    return 0


def _render_plot(args) -> int:
    root = Path(args.root).expanduser().resolve()
    payload = _read_document(args.document, root)
    if documents.kind(payload) != "plot":
        raise ValueError("Use mlwiz-table for a table document.")
    result = render.render(payload, root=root, workspace=_workspace(args, root))
    if not _report(result.warnings, args.strict):
        return 1
    output = Path(args.output)
    output.write_bytes(
        render.figure_bytes(result.figure, output.suffix.lstrip(".") or "pdf")
    )
    if args.data:
        result.data.to_csv(args.data, index=False)
    print(output)
    return 0


def _script(args) -> int:
    root = Path(args.root).expanduser().resolve()
    payload = _read_document(args.document, root)
    documents.validate(payload, root)
    plugins = [m for m in args.plugins.split(",") if m.strip()]
    exporter = documents.python_script
    print(
        exporter(
            payload,
            root=root,
            plugins=plugins,
            fmt=args.format,
            workspace=_workspace(args, root).folder,
        )
    )
    return 0


def _evaluate(args) -> int:
    root = Path(args.root).expanduser().resolve()
    routine = registry.get(args.name, registry.EVALUATOR)
    params = registry.parse_params(routine.params, json.loads(args.params or "{}"))
    path = documents.resolve_source_path(args.source, root)
    source = Source(args.label or path.name, path)
    workspace = _workspace(args, root)
    ctx = render.Context(sources=[source], root=root, workspace=workspace)
    frame = routine.render(ctx, params)
    output_schema = getattr(routine, "output_schema", None)
    if args.schema:
        output_schema = json.loads(Path(args.schema).read_text())
    if output_schema is not None:
        from mlwiz.analysis.inputs import validate

        frame, output_schema = validate(frame, output_schema)
    values = registry.params_to_dict(params)
    key = render.evaluation_key(routine.name, values, source)
    written = workspace.write_evaluation(
        routine.name,
        key,
        frame,
        {
            "evaluator": routine.name,
            "origin": routine.origin,
            "params": values,
            "source": str(source.path),
            "rows": len(frame),
            **({"schema": output_schema} if output_schema else {}),
        },
    )
    print(written)
    return 0


def _import_input(args) -> int:
    import hashlib
    from mlwiz.analysis.inputs import import_frame, read_csv

    root = Path(args.root).expanduser().resolve()
    path = Path(args.csv)
    schema = json.loads(Path(args.schema).read_text())
    written = import_frame(
        _workspace(args, root),
        args.name,
        read_csv(path, schema),
        schema,
        {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
    )
    print(written)
    return 0


def _examples(args) -> int:
    from mlwiz.analysis.examples import build_example_results

    folder = build_example_results(Path(args.folder))
    print(folder)
    return 0


def plot_main(argv: Optional[list[str]] = None) -> int:
    """Entry point of ``mlwiz-plot``."""
    parser = argparse.ArgumentParser(
        prog="mlwiz-plot", description="Render MLWiz figures, inspect documents and run evaluators."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("list", help="List registered plots, tables and evaluators.")
    listing.add_argument("--kind", choices=registry.KINDS)
    listing.add_argument(
        "-v", "--verbose", action="store_true", help="Show parameters."
    )
    _common(listing)
    listing.set_defaults(handler=_list)

    schema = commands.add_parser(
        "schema",
        help="Print the document structure as JSON, or the options of one plot or table.",
    )
    schema.add_argument("name", nargs="?", default="")
    _common(schema)
    schema.set_defaults(handler=_schema)

    migrate = commands.add_parser(
        "migrate", help="Print a document saved by an older MLWiz in the current format."
    )
    migrate.add_argument("document")
    migrate.add_argument("--root", default=".")
    _common(migrate)
    migrate.set_defaults(handler=_migrate)

    split = commands.add_parser(
        "split", help="Print a figure with one panel split into a panel per value of a grouping."
    )
    split.add_argument("document")
    split.add_argument("--root", default=".")
    split.add_argument("--panel", type=int, default=0, help="Index of the panel to split.")
    split.add_argument(
        "--by", required=True, help="quantity, source, outer_fold, config or hp:<dotted.name>."
    )
    split.add_argument("--values", default="", help="JSON list of values (default: read from the experiments).")
    _common(split)
    split.set_defaults(handler=_split)

    docs = commands.add_parser(
        "docs",
        help="Print the reference of plots and tables (help, requirements, options) as reStructuredText.",
    )
    docs.add_argument(
        "--builtins", action="store_true", help="Only those shipped with MLWiz, not plugins."
    )
    _common(docs)
    docs.set_defaults(handler=_docs)

    rendering = commands.add_parser(
        "render", help="Render a figure document (YAML or JSON file, '-' for stdin)."
    )
    rendering.add_argument("document")
    rendering.add_argument(
        "--root", default=".", help="Folder that source paths are relative to."
    )
    rendering.add_argument(
        "-o",
        "--output",
        default="figure.pdf",
        help="Output file; the suffix selects pdf, png, svg or pgf.",
    )
    rendering.add_argument("--data", help="Also write the plotted data as CSV.")
    rendering.add_argument(
        "--workspace", help="Workspace folder holding evaluator outputs."
    )
    rendering.add_argument("--strict", action="store_true", help=STRICT_HELP)
    _common(rendering)
    rendering.set_defaults(handler=_render_plot)

    script = commands.add_parser(
        "script", help="Print a Python script that re-renders a document."
    )
    script.add_argument("document")
    script.add_argument("--root", default=".")
    script.add_argument(
        "--workspace", help="Workspace holding the document's stored inputs."
    )
    script.add_argument("--format", default="pdf", choices=["pdf", "png", "svg", "pgf"])
    _common(script)
    script.set_defaults(handler=_script)

    evaluate = commands.add_parser(
        "evaluate",
        help="Run a registered evaluator and store its output in the workspace.",
    )
    evaluate.add_argument("name")
    evaluate.add_argument("--root", default=".")
    evaluate.add_argument(
        "--source", required=True, help="Experiment folder (relative to --root)."
    )
    evaluate.add_argument(
        "--label", default="", help="Source label (default: folder name)."
    )
    evaluate.add_argument(
        "--params", default="{}", help="Evaluator parameters as JSON."
    )
    evaluate.add_argument(
        "--workspace", help="Workspace folder (default: per-root cache folder)."
    )
    evaluate.add_argument(
        "--schema", help="Output schema JSON; overrides the evaluator's declaration."
    )
    _common(evaluate)
    evaluate.set_defaults(handler=_evaluate)

    imported = commands.add_parser(
        "import-input",
        help="Validate and import a CSV so plots and tables can show it.",
    )
    imported.add_argument("csv")
    imported.add_argument("--name", required=True)
    imported.add_argument("--schema", required=True)
    imported.add_argument("--root", default=".")
    imported.add_argument("--workspace")
    _common(imported)
    imported.set_defaults(handler=_import_input)

    example = commands.add_parser(
        "examples", help="Write the synthetic example experiments."
    )
    example.add_argument("folder")
    _common(example)
    example.set_defaults(handler=_examples)

    args = parser.parse_args(argv)
    _setup(args)
    try:
        return args.handler(args)
    except (ValueError, KeyError, LookupError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def table_main(argv: Optional[list[str]] = None) -> int:
    """Entry point of ``mlwiz-table``."""
    parser = argparse.ArgumentParser(
        prog="mlwiz-table", description="Render an MLWiz table document."
    )
    parser.add_argument("document", help="Table document JSON file ('-' for stdin).")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--format", default="markdown", choices=["markdown", "latex", "html", "csv"]
    )
    parser.add_argument("--caption", default="")
    parser.add_argument("--label", default="")
    parser.add_argument("-o", "--output", help="Output file (default: stdout).")
    parser.add_argument("--data", help="Also write the underlying data as CSV.")
    parser.add_argument("--workspace")
    parser.add_argument("--strict", action="store_true", help=STRICT_HELP)
    _common(parser)
    args = parser.parse_args(argv)
    _setup(args)
    try:
        root = Path(args.root).expanduser().resolve()
        payload = _read_document(args.document, root)
        if documents.kind(payload) != "table":
            raise ValueError("mlwiz-table needs a table document.")
        result = render.render(payload, root=root, workspace=_workspace(args, root))
    except (ValueError, KeyError, LookupError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if not _report(result.warnings, args.strict):
        return 1
    text = render.table_text(result.table, args.format, args.caption, args.label)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if args.data:
        result.data.to_csv(args.data, index=False)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(plot_main())
