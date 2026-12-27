# Reproducible prototyping with MLWiz

A coding-agent skill for building and auditing machine-learning experiments with **MLWiz** and **uv**. Use it when an experiment needs to be reproducible and its evaluation needs to reflect the real prediction task.

## Why use it?

Working training code is only part of a reliable experiment. Related observations can leak across splits, preprocessing can learn from test data, and repeated test inspection can influence model choices. This skill makes those decisions explicit before a large run.

MLWiz supplies the experiment orchestration: data splits, model selection, training, and final risk assessment. uv manages the Python environment and lockfile. The skill guides the agent in using both and auditing the project-specific assumptions that a framework cannot establish on its own.

## When it helps

- Start a new MLWiz prototype or extend an existing one with a dataset, model, metric, or experiment.
- Design evaluation for grouped, temporal, spatial, or graph data.
- Audit a configuration or implementation for leakage and reproducibility problems.
- Validate a small end-to-end run before spending compute on model selection.
- Produce figures and tables with MLWiz's plotting harness (1.8.4 or later) instead of one-off scripts that may read the wrong runs or epochs.

## What to provide

Give the agent the project or intended project directory, prediction task, data source, and available compute. Explain whether observations share a patient, device, user, session, or another dependence boundary. Provide the primary metric and evaluation constraints if already decided. The skill inspects existing code and asks for material missing decisions.

## What you receive

Depending on the request, the agent creates or updates importable project code, data and experiment YAML, and a uv environment with `pyproject.toml` and `uv.lock`. The handoff records validation, reproduction commands, artifact locations, and remaining assumptions. Provenance includes data identity, split files, code revision, versions, seeds, and results.

A tiny smoke test establishes that the pipeline runs. Its score is not a reportable scientific result.

## Installation and first use

This folder is the skill directory: keep `SKILL.md`, `agents/`, `references/`, and `scripts/` together. Copy or link the complete folder into your agent's skills folder, for example `~/.codex/skills/reproducible-prototyping-mlwiz/` for Codex or `~/.claude/skills/reproducible-prototyping-mlwiz/` for Claude Code.

Example prompts:

> Use $reproducible-prototyping-mlwiz to set up a CPU prototype for this dataset. Several rows belong to each patient. Propose an evaluation protocol and run a tiny smoke test before a full search.

> Use $reproducible-prototyping-mlwiz to audit this project for test leakage, train-only preprocessing, and reproducibility. Explain the evidence for each finding.

The agent uses `uv add mlwiz` (or `mlwiz[graph]` for graphs) when setting up a new environment, records the resolved version, and runs project commands with `uv run`. Hardware-specific Torch/PyG dependencies depend on the target machine.

## Checks and limitations

The workflow checks generated split overlap, learned preprocessing, validation versus final evaluation, and custom interfaces. It keeps the outer test set unavailable to model selection and early stopping. It also checks the real independence unit: disjoint row indices do not prove that patients or near-duplicates are separate.

The bundled static audit requires PyYAML and Python 3.11 or newer (or `tomli` on older Python). Run it inside the configured MLWiz environment with `uv run`. From the target project:

```bash
uv run python /path/to/reproducible-prototyping-mlwiz/scripts/audit_mlwiz_project.py .
```

The audit is one layer, not proof of experimental validity. Semantic duplicates, feature leakage, incorrect custom providers, and adaptation to previously observed test results still require explicit assessment.

## Explore the workflow

- [Skill instructions](SKILL.md)
- [Configuration and setup](references/configuration.md)
- [Extension interfaces](references/api-contracts.md)
- [Experimental integrity](references/integrity.md)
- [Plots and tables](references/plots-and-tables.md)
