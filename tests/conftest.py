"""Shared pytest fixtures for MLWiz tests.

Provides common fake datasets and loader configurations used across modules.
"""

from importlib.util import find_spec

import pytest
import torch

from tests.integration.fake_dataset import (
    FakeMNIST,
    FakeMNISTTemporal,
    FakeNCI1,
    FakeCora,
)


@pytest.fixture
def datasets():
    """
    Provide a small set of dataset/loader pairs for parameterized tests.

    Returns:
        list[tuple[DatasetInterface, type]]: Tuples of ``(dataset, loader_class)``
        for classic tensor datasets and, if PyG is installed, graph datasets.

    Side effects:
        Instantiates fake datasets under ``tests/tmp/DATA`` (may create files).
    """
    datasets = [
        (FakeMNIST("tests/tmp/DATA"), torch.utils.data.DataLoader),
        (FakeMNISTTemporal("tests/tmp/DATA"), torch.utils.data.DataLoader),
    ]
    if find_spec("torch_geometric"):
        from torch_geometric.loader import DataLoader

        datasets.append((FakeNCI1("tests/tmp/DATA"), DataLoader))
    return datasets


@pytest.fixture
def single_graph_datasets():
    """
    Provide dataset/loader pairs for single-graph workflows.

    Returns:
        list[tuple[DatasetInterface, type]]: Tuples of ``(dataset, loader_class)``
        where the dataset represents a single graph.

    Side effects:
        Instantiates fake datasets under ``tests/tmp/DATA`` (may create files).
    """
    loader = pytest.importorskip("torch_geometric.loader")
    return [(FakeCora("tests/tmp/DATA"), loader.DataLoader)]
