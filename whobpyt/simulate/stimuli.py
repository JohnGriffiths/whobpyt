"""Build stimulus tensors for :meth:`NeuralMassModel.forward`.

Stimuli have shape ``(B or 1, N, n_samples, steps_per_sample)``: one value
per region, output sample and integration sub-step. Functions here take a
model (for ``N`` and ``steps_per_sample``) and work in output samples.
"""

from __future__ import annotations

import numpy as np
import torch


def _empty(model, n_samples: int) -> torch.Tensor:
    return torch.zeros(1, model.n_nodes, n_samples, model.steps_per_sample, device=model.device)


def _weights(model, nodes) -> torch.Tensor:
    w = torch.zeros(model.n_nodes, device=model.device)
    if nodes is None:
        w[:] = 1
    elif isinstance(nodes, dict):
        for i, val in nodes.items():
            w[i] = val
    else:
        w[list(np.atleast_1d(nodes))] = 1
    return w


def pulse(model, n_samples: int, onset: int, duration: int, amplitude: float = 1.0,
          nodes=None) -> torch.Tensor:
    """A rectangular pulse (e.g. a TMS or sensory input).

    Parameters
    ----------
    onset, duration : int
        In output samples.
    nodes : int, list, dict or None
        Regions to stimulate (all if None); a dict maps region -> weight.
    """
    s = _empty(model, n_samples)
    s[0, :, onset:onset + duration, :] = amplitude
    return s * _weights(model, nodes)[None, :, None, None]


def sinusoid(model, n_samples: int, freq: float, amplitude: float = 1.0, phase: float = 0.0,
             nodes=None) -> torch.Tensor:
    """A sinusoidal drive at ``freq`` Hz, evaluated at every integration step."""
    t = torch.arange(n_samples * model.steps_per_sample, device=model.device) * model.dt
    wave = amplitude * torch.sin(2 * np.pi * freq * t + phase)
    s = wave.reshape(1, 1, n_samples, model.steps_per_sample).expand(1, model.n_nodes, -1, -1)
    return s * _weights(model, nodes)[None, :, None, None]


def from_array(model, arr) -> torch.Tensor:
    """Convert an array to a stimulus.

    Accepts ``(N, T)`` (held constant within each sample), ``(N, T, steps)``
    or an already-batched ``(B, N, T, steps)``.
    """
    x = torch.as_tensor(np.asarray(arr), dtype=torch.float32, device=model.device)
    if x.dim() == 2:
        x = x[..., None].expand(-1, -1, model.steps_per_sample)
    if x.dim() == 3:
        x = x[None]
    if x.shape[1] != model.n_nodes or x.shape[3] != model.steps_per_sample:
        raise ValueError(f"stimulus shape {tuple(x.shape)} does not match model "
                         f"(N={model.n_nodes}, steps_per_sample={model.steps_per_sample})")
    return x.contiguous()
