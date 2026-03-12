"""Hook-based activation extraction from any model."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def extract_activations(
    model: nn.Module, dataloader: DataLoader, device: str = "cpu"
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Extract activations from every Conv2d and Linear layer.

    Uses forward hooks to capture intermediate representations. Conv layers
    are reduced via global average pooling to produce (N, C) feature vectors.

    Returns:
        activations: {layer_name: array of shape (N, features)}
        labels: array of shape (N,)
    """
    activations: dict[str, list[torch.Tensor]] = {}
    hooks = []

    def make_hook(name: str):
        def hook(_module, _input, output):
            act = output.detach().cpu()
            if act.dim() > 2:
                act = act.mean(dim=(2, 3))  # Global average pooling
            activations.setdefault(name, []).append(act)
        return hook

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            hooks.append(module.register_forward_hook(make_hook(name)))

    model.eval()
    labels_list = []
    with torch.no_grad():
        for x, y in dataloader:
            model(x.to(device))
            labels_list.append(y)

    for h in hooks:
        h.remove()

    labels = torch.cat(labels_list).numpy()
    result = {}
    for k, v in activations.items():
        result[k] = torch.cat(v).numpy()

    return result, labels
