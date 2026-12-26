"""Training utility helpers.

Includes helper functions for safe and memory-aware checkpoint serialization.
"""

import copy
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mlwiz.static import (
    ATOMIC_SAVE_EXTENSION,
    MODEL_GRAPH_INPUT_SPEC_FILENAME,
)


MODEL_GRAPH_INPUT_SPEC_VERSION = 1


def record_model_graph_input_spec(
    exp_path: str | os.PathLike | None,
    batch_input: Any,
    model: Any = None,
) -> bool:
    """Atomically persist a data-free example-input description for a run.

    The dashboard can use this file to create a synthetic input for
    :func:`torch.export.export` while inspecting a checkpoint.  It deliberately
    records only data-free metadata, never values or device information. Tensor
    inputs use shape and dtype; models can describe custom inputs through a
    ``model_graph_input_spec`` adapter. Other inputs receive an unsupported
    marker so graph inspection can explain why an operator graph is unavailable.

    The first successfully observed input wins: reusing an experiment folder
    does not overwrite its representative shape.  This helper is intentionally
    best-effort because the optional dashboard metadata must not interrupt
    training when a run directory cannot be written.

    Args:
        exp_path: Run directory where the metadata belongs.  ``None`` disables
            recording, as in engine-only/unit-test usage.
        batch_input: Value passed to ``model.forward``.
        model: Optional model exposing ``model_graph_input_spec`` for custom
            inputs such as graph batches.

    Returns:
        ``True`` if a new specification was written, otherwise ``False``.
    """
    if exp_path is None:
        return False

    destination = Path(exp_path) / MODEL_GRAPH_INPUT_SPEC_FILENAME
    if destination.exists():
        return False

    custom_spec = getattr(model, "model_graph_input_spec", None)
    if callable(custom_spec):
        try:
            specification = custom_spec(batch_input)
            if not isinstance(specification, dict):
                specification = _unsupported_model_graph_input_spec(batch_input)
        except (AttributeError, TypeError, ValueError):
            specification = _unsupported_model_graph_input_spec(batch_input)
    elif torch.is_tensor(batch_input):
        try:
            specification = {
                "version": MODEL_GRAPH_INPUT_SPEC_VERSION,
                "kind": "tensor",
                "shape": [int(dimension) for dimension in batch_input.shape],
                "dtype": str(batch_input.dtype).removeprefix("torch."),
            }
        except (OverflowError, TypeError, ValueError):
            specification = _unsupported_model_graph_input_spec(batch_input)
    else:
        specification = _unsupported_model_graph_input_spec(batch_input)

    temporary = destination.with_name(
        destination.name + ATOMIC_SAVE_EXTENSION
    )
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(specification, stream, ensure_ascii=False)
        # Avoid replacing a valid first observation when the destination was
        # created after the initial existence check (for example by a resumed
        # process).  Main-process-only invocation normally prevents this race.
        if destination.exists():
            return False
        os.replace(temporary, destination)
        return True
    except (OSError, TypeError, ValueError):
        return False
    finally:
        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            # This is optional dashboard metadata: cleanup errors must not
            # interrupt model training.
            pass


def _unsupported_model_graph_input_spec(batch_input: Any) -> dict[str, Any]:
    """Return a data-free marker for input types unsupported by ``torch.export``."""
    input_type = type(batch_input)
    return {
        "version": MODEL_GRAPH_INPUT_SPEC_VERSION,
        "kind": "unsupported",
        "type": f"{input_type.__module__}.{input_type.__qualname__}",
    }


def atomic_torch_save(data: dict, filepath: str):
    r"""
    Atomically stores a dictionary that can be serialized by
    :func:`torch.save`, exploiting the atomic :func:`os.replace`. The data
    reaches the disk first, so a crash leaves either the old or the new file.

    Args:
        data (dict): the dictionary to be stored
        filepath (str): the absolute filepath where to store the dictionary
    """
    try:
        tmp_path = str(filepath) + ATOMIC_SAVE_EXTENSION
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(tmp_path, "wb") as stream:
            torch.save(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, filepath)
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise e


def to_python(obj, keep_tensors: bool = False):
    """
    Recursively convert tensors and NumPy values to Python numbers and lists.

    :func:`torch.load` accepts tensors when ``weights_only=True``, but it
    refuses NumPy values: use ``keep_tensors=True`` for data to be saved.
    """
    if torch.is_tensor(obj):
        if keep_tensors:
            return obj
        obj = obj.detach().cpu()
        return obj.item() if obj.numel() == 1 else obj.tolist()
    if isinstance(obj, (np.generic, np.ndarray)):
        return obj.tolist()
    if isinstance(obj, dict):
        return {
            to_python(k, keep_tensors): to_python(v, keep_tensors)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [to_python(v, keep_tensors) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_python(v, keep_tensors) for v in obj)
    return obj


def get_rng_state() -> dict:
    """Return the state of the global random generators of this process."""
    return {
        "python": random.getstate(),
        "numpy": to_python(np.random.get_state()),
        "torch": torch.get_rng_state(),
        # Runs on the CPU must not initialize CUDA.
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_initialized()
            else []
        ),
    }


def set_rng_state(state: dict):
    """Restore a state returned by :func:`get_rng_state`."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    # A run may continue with fewer GPUs than before.
    for device, cuda_state in zip(
        range(torch.cuda.device_count()), state["cuda"]
    ):
        torch.cuda.set_rng_state(cuda_state, device)


def clone_to_cpu(obj):
    r"""
    Recursively clone tensors to CPU for checkpoint serialization.

    This avoids transient GPU-memory spikes caused by deep-copying large
    model/optimizer state dictionaries on CUDA.
    """
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: clone_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clone_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(clone_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)
