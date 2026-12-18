"""Elementwise functions for model equations that run on numpy and on torch.

A block's equations are evaluated on numpy arrays by the simulator and the grid
solvers, and on torch tensors, often ones that require grad, by the neural
solvers. ``np.exp`` and ``np.log`` fail on a tensor that requires grad, and
``torch.exp`` rejects an array, so an equation calls these instead.
"""

import numpy as np
import torch


def exp(x):
    """The exponential of *x*, a torch tensor, a numpy array or a number."""
    return torch.exp(x) if torch.is_tensor(x) else np.exp(x)


def log(x):
    """The natural logarithm of *x*, a torch tensor, a numpy array or a number."""
    return torch.log(x) if torch.is_tensor(x) else np.log(x)


def clamp_min(x, lo):
    """*x* raised to at least *lo*, a torch tensor, a numpy array or a number."""
    return torch.clamp(x, min=lo) if torch.is_tensor(x) else np.maximum(x, lo)
