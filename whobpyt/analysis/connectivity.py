"""Functional connectivity (differentiable; works on NumPy arrays too)."""

from __future__ import annotations

import numpy as np
import torch


def _t(x):
    return x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=torch.float32)


def fc(x, eps: float = 1e-8) -> torch.Tensor:
    """Pearson correlation matrix over time. ``(..., C, T) -> (..., C, C)``."""
    x = _t(x)
    xc = x - x.mean(-1, keepdim=True)
    cov = xc @ xc.transpose(-1, -2)
    sd = torch.sqrt(torch.diagonal(cov, dim1=-2, dim2=-1).clamp_min(eps))
    return cov / (sd[..., :, None] * sd[..., None, :])


def lower_triangle(m: torch.Tensor) -> torch.Tensor:
    """Strictly-lower-triangular entries. ``(..., C, C) -> (..., C(C-1)/2)``."""
    i, j = torch.tril_indices(m.shape[-1], m.shape[-1], -1, device=m.device)
    return m[..., i, j]


def fc_similarity(a, b) -> torch.Tensor:
    """Pearson correlation between the lower triangles of two FC matrices (broadcasts)."""
    va, vb = lower_triangle(_t(a)), lower_triangle(_t(b))
    va, vb = va - va.mean(-1, keepdim=True), vb - vb.mean(-1, keepdim=True)
    return (va * vb).sum(-1) / torch.sqrt((va ** 2).sum(-1) * (vb ** 2).sum(-1))
