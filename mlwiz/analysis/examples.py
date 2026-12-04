"""Deterministic synthetic MLWiz result trees for examples and tests.

:func:`build_example_results` writes small experiments that follow the real
MLWiz layout (model selection with several configurations and runs, final
runs, checkpoints, run results and JSON summaries) into a dedicated folder,
never next to real results:

* ``fixed_mlp``, ``adaptive_mlp`` and ``adaptive_mlp_large_data``: a grid
  over learning rate and hidden units with two outer folds, custom ``width``
  and ``depth`` histories like the ones adaptive-architecture models log, and
  a ``Parameters`` metric (the model's parameter count, logged like any other
  score); final runs also log the test split every epoch;
* ``scaling/<model>_f<fraction>``: one experiment per model and amount of
  training data, recorded in the ``data_fraction`` hyperparameter, for
  data-scaling plots.

The built-in examples read these folders, so the dashboard's Examples work
before any real experiment is selected.
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import numpy as np
import torch

EXAMPLE_VERSION = 4
EXPERIMENTS = {
    # label: (accuracy ceiling, final width, final depth, learning speed)
    "fixed_mlp": (0.86, 64, 2, 0.08),
    "adaptive_mlp": (0.90, 38, 3, 0.11),
    "adaptive_mlp_large_data": (0.93, 52, 4, 0.14),
}
EXAMPLE_SOURCES = [
    {"label": "Fixed MLP", "path": "fixed_mlp"},
    {"label": "Adaptive MLP", "path": "adaptive_mlp"},
    {"label": "Adaptive MLP (2x data)", "path": "adaptive_mlp_large_data"},
]
SCALING_MODELS = {"fixed_mlp": "Fixed MLP", "adaptive_mlp": "Adaptive MLP"}
SCALING_FRACTIONS = (0.125, 0.25, 0.5, 1.0)
LEARNING_RATES = (0.001, 0.01)
HIDDEN_UNITS = (16, 64)
EPOCHS = 60
SELECTION_RUNS = 2
FINAL_RUNS = 4
OUTER_FOLDS = 2
INPUT_FEATURES = 8
CLASSES = 3


def _history(rng, ceiling, speed, epochs, noise=0.01):
    t = np.arange(1, epochs + 1)
    curve = ceiling * (1 - np.exp(-speed * t)) + rng.normal(0, noise, epochs)
    return np.clip(curve, 0, 1)


def _width_history(rng, start, end, epochs):
    t = np.arange(1, epochs + 1)
    return np.maximum(2, np.round(end + (start - end) * np.exp(-t / 12) + rng.normal(0, 1.0, epochs))).astype(int)


def _parameter_count(hidden_1, hidden_2) -> np.ndarray:
    hidden_1, hidden_2 = np.asarray(hidden_1), np.asarray(hidden_2)
    return (INPUT_FEATURES + 1) * hidden_1 + (hidden_1 + 1) * hidden_2 + (hidden_2 + 1) * CLASSES


def _run(folder: Path, rng, ceiling, speed, width_end, depth_end, units, lr, test_shift=0.0, epochs=EPOCHS, final=True):
    folder.mkdir(parents=True, exist_ok=True)
    quality = ceiling - (0.02 if lr == 0.001 else 0.0) - (0.015 if units == 16 else 0.0)
    train_acc = _history(rng, min(quality + 0.05, 0.999), speed * (1.4 if lr == 0.01 else 1.0), epochs)
    val_acc = _history(rng, quality, speed * (1.4 if lr == 0.01 else 1.0), epochs, noise=0.015)
    train_loss = -np.log(np.clip(train_acc, 1e-3, None)) + 0.05
    val_loss = -np.log(np.clip(val_acc, 1e-3, None)) + 0.08
    width_1 = _width_history(rng, units, max(2, width_end * units // 64), epochs)
    width_2 = _width_history(rng, units // 2, max(2, width_end * units // 128), epochs)
    depth = np.clip(depth_end - 2 * np.exp(-np.arange(1, epochs + 1) / 15) + rng.normal(0, 0.05, epochs), 1, None)
    parameters = _parameter_count(width_1, width_2).astype(float)
    metrics = {
        "losses": {"training_main_loss": train_loss.tolist(), "validation_main_loss": val_loss.tolist()},
        "scores": {
            "training_main_score": (100 * train_acc).tolist(),
            "validation_main_score": (100 * val_acc).tolist(),
            "training_Depth": depth.tolist(),
            "validation_Depth": depth.tolist(),
            "training_Parameters": parameters.tolist(),
            "validation_Parameters": parameters.tolist(),
        },
        "width": {
            "width_1": width_1.tolist(),
            "width_2": width_2.tolist(),
            "total_width": (width_1 + width_2).tolist(),
        },
        "depth_distribution": {"mu": (depth - 0.3).tolist(), "sigma": np.linspace(1.5, 0.6, epochs).tolist()},
    }
    if final:
        # Final runs log the test split every epoch (MLWiz's eval_test_every_epoch).
        test_acc_history = np.clip(100 * val_acc + test_shift + rng.normal(0, 0.4, epochs), 0, 100)
        metrics["losses"]["test_main_loss"] = (val_loss + 0.02).tolist()
        metrics["scores"].update(
            test_main_score=test_acc_history.tolist(),
            test_Depth=depth.tolist(),
            test_Parameters=parameters.tolist(),
        )
    torch.save(metrics, folder / "metrics_data.torch")
    best = int(np.argmax(val_acc))
    hidden = int(width_1[best]), int(width_2[best])
    state = {
        "layer_1.weight": torch.zeros(hidden[0], INPUT_FEATURES),
        "layer_1.bias": torch.zeros(hidden[0]),
        "layer_2.weight": torch.zeros(hidden[1], hidden[0]),
        "layer_2.bias": torch.zeros(hidden[1]),
        "readout.weight": torch.zeros(CLASSES, hidden[1]),
        "readout.bias": torch.zeros(CLASSES),
        "num_batches_tracked": torch.tensor(5, dtype=torch.long),
    }
    torch.save(
        {
            "losses": {k: torch.tensor(v[best]) for k, v in metrics["losses"].items()},
            "scores": {k: torch.tensor(v[best]) for k, v in metrics["scores"].items()},
            "best_epoch": best,
            "model_state": state,
        },
        folder / "best_checkpoint.pth",
    )
    test_acc = float(test_acc_history[best]) if final else float(100 * val_acc[best] + test_shift)
    count = float(parameters[best])

    def split(acc, loss):
        return {
            "loss": {"main_loss": torch.tensor(float(loss))},
            "score": {
                "main_score": torch.tensor(float(acc)),
                "Depth": torch.tensor(float(depth[best])),
                "Total Width": torch.tensor(float(sum(hidden))),
                "Parameters": torch.tensor(count),
            },
        }

    elapsed = float(30 + 0.5 * units + rng.normal(0, 2))
    training, validation = split(100 * train_acc[best], train_loss[best]), split(100 * val_acc[best], val_loss[best])
    results = (training, validation, split(test_acc, val_loss[best] + 0.02), elapsed) if final else (training, validation, elapsed)
    run_number = int("".join(ch for ch in folder.name if ch.isdigit()))
    with (folder / f"run_{run_number}_results.dill").open("wb") as stream:
        pickle.dump(results, stream)
    (folder / "experiment.log").write_text(f"Training...\nTotal time of the experiment in seconds: {elapsed}\n")
    return {
        "training": 100 * train_acc[best],
        "validation": 100 * val_acc[best],
        "test": test_acc,
        "training_loss": train_loss[best],
        "validation_loss": val_loss[best],
        "test_loss": val_loss[best] + 0.02,
        "depth": float(depth[best]),
        "width": float(sum(hidden)),
        "parameters": count,
    }


def _config(model: str, lr: float, units: int, extra: dict) -> dict:
    return {
        "model": f"examples.{model}",
        "epochs": EPOCHS,
        "batch_size": 32,
        "hidden_units": units,
        "optimizer": {"class_name": "torch.optim.Adam", "args": {"lr": lr}},
        **extra,
    }


def _stats(values):
    array = np.asarray(values, dtype=float)
    std = float(array.std())
    return float(array.mean()), std, 1.96 * std / math.sqrt(len(array))


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1))


_EXTRA_METRICS = (("Depth", "depth"), ("Total Width", "width"), ("Parameters", "parameters"))


def _experiment(
    folder: Path,
    seed: int,
    ceiling,
    width_end,
    depth_end,
    speed,
    *,
    model: str = "",
    extra: dict | None = None,
    outer_folds: int = OUTER_FOLDS,
    grid=None,
    selection_runs: int = SELECTION_RUNS,
    final_runs: int = FINAL_RUNS,
    epochs: int = EPOCHS,
):
    rng = np.random.default_rng(seed)
    extra = dict(extra or {})
    grid = list(grid or ((lr, u) for lr in LEARNING_RATES for u in HIDDEN_UNITS))
    assessment = folder / "MODEL_ASSESSMENT"
    fold_means: dict[str, list[float]] = {}
    for outer in range(1, outer_folds + 1):
        outer_folder = assessment / f"OUTER_FOLD_{outer}"
        selection = outer_folder / "MODEL_SELECTION"
        config_scores = {}
        configs = {}
        for config_id, (lr, units) in enumerate(grid, start=1):
            config = _config(model or folder.name, lr, units, extra)
            configs[config_id] = config
            runs = [
                _run(selection / f"config_{config_id}" / "INNER_FOLD_1" / f"run_{r}", rng, ceiling, speed, width_end, depth_end, units, lr, epochs=epochs, final=False)
                for r in range(1, selection_runs + 1)
            ]
            payload = {"config": config}
            for split in ("training", "validation"):
                mean, std, ci = _stats([run[split] for run in runs])
                payload.update({f"avg_{split}_score": mean, f"std_{split}_score": std, f"ci_{split}_score": ci})
                mean, std, ci = _stats([run[f"{split}_loss"] for run in runs])
                payload.update({f"avg_{split}_loss": mean, f"std_{split}_loss": std, f"ci_{split}_loss": ci})
                for name, key in _EXTRA_METRICS:
                    mean, std, ci = _stats([run[key] for run in runs])
                    payload.update({f"avg_{split}_{name}_score": mean, f"std_{split}_{name}_score": std, f"ci_{split}_{name}_score": ci})
            _write_json(selection / f"config_{config_id}" / "config_results.json", payload)
            config_scores[config_id] = payload["avg_validation_score"]
        winner = max(config_scores, key=config_scores.get)
        _write_json(selection / "winner_config.json", {"best_config_id": winner, "config": configs[winner]})
        lr, units = configs[winner]["optimizer"]["args"]["lr"], configs[winner]["hidden_units"]
        finals = [
            _run(outer_folder / f"final_run{r}", rng, ceiling, speed, width_end, depth_end, units, lr, test_shift=-0.6, epochs=epochs)
            for r in range(1, final_runs + 1)
        ]
        outer_payload = {"best_config": {"best_config_id": winner, "config": configs[winner]}}
        for split, key in (("training", "outer_train"), ("validation", "outer_validation"), ("test", "outer_test")):
            values = {}
            fields = [("main_score", split), ("main_loss", f"{split}_loss")] + [(f"{name}_score", field) for name, field in _EXTRA_METRICS]
            for metric, field in fields:
                mean, std, ci = _stats([run[field] for run in finals])
                values.update({metric: mean, f"{metric}_std": std, f"{metric}_ci": ci})
                fold_means.setdefault(f"{split}_{metric}", []).append(mean)
            outer_payload[key] = values
        _write_json(outer_folder / "outer_results.json", outer_payload)
    assessment_payload = {}
    for key, values in fold_means.items():
        mean, std, ci = _stats(values)
        assessment_payload.update({f"avg_{key}": mean, f"std_{key}": std, f"ci_{key}": ci})
    _write_json(assessment / "assessment_results.json", assessment_payload)


def _scaling_experiments(folder: Path) -> None:
    for model_index, model in enumerate(SCALING_MODELS):
        ceiling, width_end, depth_end, speed = EXPERIMENTS[model]
        for fraction_index, fraction in enumerate(SCALING_FRACTIONS):
            # Error shrinks as a power law of the amount of training data.
            error = (1 - ceiling) * fraction ** -0.35
            _experiment(
                folder / "scaling" / f"{model}_f{fraction:g}",
                100 + 10 * model_index + fraction_index,
                max(0.4, 1 - error),
                width_end,
                depth_end,
                speed,
                model=model,
                extra={"data_fraction": fraction},
                outer_folds=1,
                grid=[(0.01, 16), (0.01, 64)],
                selection_runs=1,
                final_runs=3,
                epochs=30,
            )


def build_example_results(folder: Path) -> Path:
    """Create (once) the synthetic example experiments under ``folder`` and return it."""
    folder = Path(folder)
    marker = folder / ".mlwiz-examples.json"
    if marker.is_file():
        try:
            if json.loads(marker.read_text()).get("version") == EXAMPLE_VERSION:
                return folder
        except (OSError, json.JSONDecodeError):
            pass
    folder.mkdir(parents=True, exist_ok=True)
    for seed, (name, (ceiling, width_end, depth_end, speed)) in enumerate(EXPERIMENTS.items()):
        _experiment(folder / name, seed, ceiling, width_end, depth_end, speed)
    _scaling_experiments(folder)
    marker.write_text(json.dumps({"version": EXAMPLE_VERSION}))
    return folder


def example_sources(count: int = 3) -> list[dict[str, str]]:
    """Return the first ``count`` example sources as spec entries."""
    return [dict(item) for item in EXAMPLE_SOURCES[:count]]


def scaling_sources(models=tuple(SCALING_MODELS)) -> list[dict[str, str]]:
    """Spec sources for the data-scaling experiments, one per model and fraction."""
    return [
        {"label": f"{SCALING_MODELS[model]} ({fraction:g})", "path": f"scaling/{model}_f{fraction:g}"}
        for model in models
        for fraction in SCALING_FRACTIONS
    ]
