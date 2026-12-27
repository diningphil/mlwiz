#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "PyYAML>=5.4",
#   "tomli>=2.0; python_version < '3.11'",
# ]
# ///
"""Conservative static audit for common MLWiz integrity mistakes."""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

try:
    import yaml
except ImportError as exc:  # pragma: no cover - actionable CLI failure
    raise SystemExit(
        "PyYAML is required. Run this inside the MLWiz environment with `uv run`."
    ) from exc


class Finding:
    def __init__(
        self, severity: str, path: Path, message: str, line: int | None = None
    ):
        self.severity = severity
        self.path = path
        self.message = message
        self.line = line

    def render(self, root: Path) -> str:
        try:
            shown = self.path.relative_to(root)
        except ValueError:
            shown = self.path
        location = f"{shown}:{self.line}" if self.line else str(shown)
        return f"{self.severity} {location} - {self.message}"


def dotted_value(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("class_name")
    return None


def nested(mapping, *keys):
    current = mapping
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def audit_yaml(path: Path) -> list[Finding]:
    findings: list[Finding] = []
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        return [Finding("ERROR", path, f"cannot parse YAML: {exc}")]
    if not isinstance(doc, dict):
        return findings

    searches = [key for key in ("grid", "random", "bayes") if key in doc]
    global_keys = {
        "dataset",
        "resources",
        "reproducibility",
        "data_loading",
        "experiment",
    }
    looks_like_experiment = bool(searches) or len(global_keys.intersection(doc)) >= 3

    if len(searches) > 1:
        findings.append(Finding("ERROR", path, "define exactly one search section"))
    if searches:
        search = doc[searches[0]]
        if isinstance(search, dict):
            eval_test = nested(search, "engine", "args", "eval_test_every_epoch")
            if eval_test is True:
                findings.append(
                    Finding(
                        "ERROR", path, "per-epoch test evaluation leaks test outcomes"
                    )
                )
            engine = dotted_value(search.get("engine"))
            if engine and engine not in {
                "mlwiz.training.engine.TrainingEngine",
                "mlwiz.training.engine.DataStreamTrainingEngine",
            }:
                findings.append(
                    Finding(
                        "WARN",
                        path,
                        f"manually audit custom training engine `{engine}`",
                    )
                )

    if looks_like_experiment and "defaults" not in doc:
        missing = sorted(global_keys.difference(doc))
        if missing:
            findings.append(
                Finding(
                    "ERROR",
                    path,
                    f"missing global experiment sections: {', '.join(missing)}",
                )
            )
        if not searches:
            findings.append(
                Finding("ERROR", path, "missing grid, random, or bayes section")
            )

    experiment = doc.get("experiment")
    if isinstance(experiment, dict):
        experiment_class = experiment.get("experiment")
        if experiment_class and experiment_class != "mlwiz.experiment.Experiment":
            findings.append(
                Finding(
                    "WARN",
                    path,
                    f"manually audit custom experiment `{experiment_class}`",
                )
            )
        criteria = experiment.get("model_selection_criteria")
        if criteria is None and "defaults" not in doc:
            findings.append(
                Finding(
                    "WARN", path, "primary model-selection criteria are not explicit"
                )
            )

    provider = nested(doc, "data_loading", "dataset_getter")
    if provider and provider not in {
        "mlwiz.data.provider.DataProvider",
        "mlwiz.data.provider.IterableDataProvider",
        "mlwiz.data.provider.SingleGraphDataProvider",
    }:
        findings.append(
            Finding("WARN", path, f"manually audit custom data provider `{provider}`")
        )

    seed = nested(doc, "reproducibility", "seed")
    if looks_like_experiment and "defaults" not in doc and seed is None:
        findings.append(Finding("WARN", path, "reproducibility.seed is not explicit"))
    return findings


class PythonAudit(ast.NodeVisitor):
    def __init__(self, path: Path):
        self.path = path
        self.findings: list[Finding] = []
        self.function_stack: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.function_stack.append(node.name)
        self.generic_visit(node)
        self.function_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call):
        name = node.func.attr if isinstance(node.func, ast.Attribute) else None
        current = self.function_stack[-1] if self.function_stack else None
        if current in {"run_valid", "_run_valid_impl"} and name == "get_outer_test":
            self.findings.append(
                Finding(
                    "ERROR",
                    self.path,
                    "validation path accesses the outer test loader",
                    node.lineno,
                )
            )
        if name == "fit_transform":
            self.findings.append(
                Finding(
                    "WARN",
                    self.path,
                    "verify fit_transform receives training-fold data only",
                    node.lineno,
                )
            )
        self.generic_visit(node)


def audit_python(path: Path) -> list[Finding]:
    text = path.read_text(encoding="utf-8")
    findings: list[Finding] = []
    if "--skip-data-splits-check" in text:
        findings.append(
            Finding("ERROR", path, "code invokes MLWiz with split checking disabled")
        )
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        return [Finding("ERROR", path, f"cannot parse Python: {exc.msg}", exc.lineno)]
    visitor = PythonAudit(path)
    visitor.visit(tree)
    findings.extend(visitor.findings)
    return findings


def audit_pyproject(root: Path) -> list[Finding]:
    path = root / "pyproject.toml"
    if not path.exists():
        return [Finding("ERROR", path, "pyproject.toml is missing")]
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        return [Finding("ERROR", path, f"cannot parse TOML: {exc}")]
    dependencies = doc.get("project", {}).get("dependencies", [])
    has_mlwiz = any(str(item).lower().startswith("mlwiz") for item in dependencies)
    findings = []
    if not has_mlwiz:
        findings.append(
            Finding("ERROR", path, "project dependencies do not include mlwiz")
        )
    if not (root / "uv.lock").exists():
        findings.append(Finding("WARN", root / "uv.lock", "uv lockfile is missing"))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", default=".", type=Path)
    args = parser.parse_args()
    root = args.project.resolve()
    if not root.is_dir():
        parser.error(f"project directory does not exist: {root}")

    findings = audit_pyproject(root)
    ignored = {".git", ".venv", "build", "dist", "results", "RESULTS"}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(
            part in ignored for part in path.relative_to(root).parts
        ):
            continue
        if path.suffix in {".yml", ".yaml"}:
            findings.extend(audit_yaml(path))
        elif path.suffix == ".py":
            findings.extend(audit_python(path))

    for finding in findings:
        print(finding.render(root))
    errors = sum(item.severity == "ERROR" for item in findings)
    warnings = sum(item.severity == "WARN" for item in findings)
    print(f"Audit complete: {errors} error(s), {warnings} warning(s).")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
