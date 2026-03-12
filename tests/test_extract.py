"""Tests for activation extraction and projection."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import SmallCNN
from extract import extract_activations
from project import project_pca, pca_explained_variance


def _make_loader(n: int = 32, batch_size: int = 16):
    """Create a small synthetic DataLoader matching FashionMNIST shape."""
    x = torch.randn(n, 1, 28, 28)
    y = torch.randint(0, 10, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def test_hook_captures_all_layers():
    model = SmallCNN()
    loader = _make_loader(n=16)
    activations, labels = extract_activations(model, loader)
    # SmallCNN has 3 Conv2d + 2 Linear = 5 hookable layers
    assert len(activations) == 5, f"Expected 5 layers, got {len(activations)}"


def test_activation_shapes():
    model = SmallCNN()
    n = 32
    loader = _make_loader(n=n)
    activations, labels = extract_activations(model, loader)

    expected = {
        "conv1": (n, 32),
        "conv2": (n, 64),
        "conv3": (n, 128),
        "fc1": (n, 256),
        "fc2": (n, 10),
    }
    for name, shape in expected.items():
        assert activations[name].shape == shape, (
            f"{name}: expected {shape}, got {activations[name].shape}"
        )


def test_labels_match_dataloader_order():
    n = 48
    x = torch.randn(n, 1, 28, 28)
    y = torch.arange(n) % 10
    loader = DataLoader(TensorDataset(x, y), batch_size=16)

    model = SmallCNN()
    _, labels = extract_activations(model, loader)

    expected = (torch.arange(n) % 10).numpy()
    np.testing.assert_array_equal(labels, expected)


def test_pca_produces_2d():
    data = np.random.randn(50, 32).astype(np.float32)
    projected = project_pca(data, n_components=2)
    assert projected.shape == (50, 2)


def test_pca_explained_variance_sums_to_at_most_one():
    data = np.random.randn(100, 16).astype(np.float32)
    var = pca_explained_variance(data, n_components=5)
    assert var.sum() <= 1.0 + 1e-6
    assert len(var) == 5


def test_activations_are_deterministic():
    model = SmallCNN()
    model.eval()
    loader = _make_loader(n=16)
    act1, _ = extract_activations(model, loader)
    act2, _ = extract_activations(model, loader)
    for name in act1:
        np.testing.assert_array_equal(act1[name], act2[name])
