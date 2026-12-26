"""PyTorch Geometric (PyG) is needed only for graphs."""

import subprocess
import sys
from collections import namedtuple

import numpy as np
import pytest
import torch

from mlwiz.data.dataset import NCI1, Cora
from mlwiz.data.util import collate
from mlwiz.util import s2c

Pair = namedtuple("Pair", ["x", "y"])


def _describe(value):
    """Return the type and the content of a batch, to compare it."""
    if isinstance(value, torch.Tensor):
        return value.dtype, value.tolist()
    if isinstance(value, dict):
        return {key: _describe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value), [_describe(item) for item in value]
    return value


def test_importing_mlwiz_does_not_import_pyg():
    """Every process would start more slowly, also without graphs."""
    code = (
        "import sys, mlwiz.launch_experiment, mlwiz.build_dataset, mlwiz.model\n"
        "assert 'torch_geometric' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "use",
    [
        lambda _folder: s2c("torch_geometric.loader.DataLoader"),
        lambda _folder: s2c("mlwiz.model.DGN"),
        lambda folder: NCI1(folder),
        lambda folder: Cora(folder),
    ],
    ids=["data loader", "DGN", "NCI1", "Cora"],
)
def test_missing_pyg_is_explained(tmp_path, monkeypatch, use):
    """The error says what to install."""
    monkeypatch.setattr("mlwiz.util.find_spec", lambda _name: None)
    with pytest.raises(ImportError, match=r"pip install 'mlwiz\[graph\]'"):
        use(str(tmp_path))


@pytest.mark.parametrize("with_pyg", [False, True])
@pytest.mark.parametrize(
    "samples,expected",
    [
        ([0.5, 1.5], torch.tensor([0.5, 1.5])),
        ([np.float64(0.5), np.float64(1.5)], torch.tensor([0.5, 1.5])),
        ([1, 2], torch.tensor([1, 2])),
        (["a", "b"], ["a", "b"]),
        (
            [(torch.ones(2), 0.5), (torch.zeros(2), 1.0)],
            [torch.tensor([[1.0, 1.0], [0.0, 0.0]]), torch.tensor([0.5, 1.0])],
        ),
        (
            [{"x": 1.0, "y": [1]}, {"x": 2.0, "y": [2]}],
            {"x": torch.tensor([1.0, 2.0]), "y": [torch.tensor([1, 2])]},
        ),
        (
            [Pair(1.0, 2), Pair(3.0, 4)],
            Pair(torch.tensor([1.0, 3.0]), torch.tensor([2, 4])),
        ),
    ],
)
def test_batches_do_not_depend_on_pyg(
    monkeypatch, samples, expected, with_pyg
):
    """Without PyG, the batches are those that PyG would build."""
    if with_pyg:
        loader = pytest.importorskip("torch_geometric.loader.dataloader")
        assert _describe(loader.Collater(None)(samples)) == _describe(expected)
    else:
        monkeypatch.delitem(sys.modules, "torch_geometric", raising=False)
    assert _describe(collate(samples)) == _describe(expected)


def test_batches_of_graphs():
    """Graphs are still joined by PyG."""
    data = pytest.importorskip("torch_geometric.data")
    graphs = [data.Data(x=torch.ones(size, 1)) for size in (2, 3)]
    batch, labels = collate([(graph, 0.5) for graph in graphs])
    assert isinstance(batch, data.Batch)
    assert batch.batch.tolist() == [0, 0, 1, 1, 1]
    assert _describe(labels) == (torch.float32, [0.5, 0.5])
