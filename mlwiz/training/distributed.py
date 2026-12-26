"""Small helpers shared by distributed training code."""

import torch


def dist_is_initialized() -> bool:
    """Return True when torch.distributed is initialized."""
    return (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )


def is_main_process() -> bool:
    """Return True for rank 0 (or for non-distributed execution)."""
    if not dist_is_initialized():
        return True
    return torch.distributed.get_rank() == 0


def rank_and_world_size() -> tuple[int, int]:
    """Return ``(0, 1)`` for non-distributed execution."""
    if not dist_is_initialized():
        return 0, 1
    return torch.distributed.get_rank(), torch.distributed.get_world_size()


def gather(value) -> list:
    """Return the values of all ranks. Every rank must call it."""
    if not dist_is_initialized():
        return [value]
    values = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(values, value)
    return values


def unwrap_model(model):
    """Return the wrapped module when model is DDP."""
    return model.module if hasattr(model, "module") else model
