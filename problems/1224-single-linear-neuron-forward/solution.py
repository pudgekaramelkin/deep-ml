import numpy as np


def single_neuron_forward(x):
    """Forward pass of one fixed linear neuron.

    Args:
        x: torch.Tensor of shape (1, 3).

    Returns:
        Python float, the neuron output.
    """
    x = np.asarray(x)
    result = x * np.array([0.5, -0.2, 0.3])
    return np.sum(result) +  0.1

import torch
import torch.nn as nn


def single_neuron_forward_torch(x):
    """Forward pass of one fixed linear neuron.

    Args:
        x: torch.Tensor of shape (1, 3).

    Returns:
        Python float, the neuron output.
    """
    x = torch.asarray(x)
    layer = nn.Linear(3, 1)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.5, -0.2, 0.3]]))
        layer.bias.copy_(torch.tensor([0.1]))
    result = layer(x)

    return result.item()
