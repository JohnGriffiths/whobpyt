"""Stochastic linear network (Ornstein-Uhlenbeck process on a connectome).

    tau dx/dt = -x + g * (W @ x) + k * u + noise
    y = obs_gain * x + obs_offset

Integrated with Euler-Maruyama (noise s.d. ``sigma`` per sqrt(second)).
Useful as a fast baseline, for teaching, and for testing inference methods
where exact answers are known.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..core import Param, ParameterSet, Positive
from .base import NeuralMassModel, State


def default_params(**overrides) -> ParameterSet:
    ps = {
        "tau": Param(0.02, constraint=Positive(), doc="time constant (s)"),
        "g": Param(0.5, doc="global coupling"),
        "k": Param(1.0, doc="input gain"),
        "sigma": Param(0.1, constraint=Positive(), doc="noise s.d. (per sqrt(s))"),
        "obs_gain": Param(1.0, doc="observation gain"),
        "obs_offset": Param(0.0, doc="observation offset"),
    }
    ps.update(overrides)
    return ParameterSet(ps)


class LinearNetwork(NeuralMassModel):
    """Linear stochastic network. Output ``'y'`` (B, N, T); state ``'x'``.

    Parameters
    ----------
    sc : array (N, N)
        Coupling matrix ``W`` (used as given).
    params : ParameterSet or dict of overrides
    dt, sample_period : float
    """

    state_names = ("x",)
    output_names = ("y",)
    model_name = "linear"

    def __init__(self, sc, params=None, *, dt: float = 1e-3, sample_period: float = 1e-3):
        if not isinstance(params, ParameterSet):
            params = default_params(**(params or {}))
        super().__init__(params, dt=dt, sample_period=sample_period)
        self.register_buffer("sc", torch.as_tensor(np.asarray(sc), dtype=torch.float32))
        self.n_nodes = self.sc.shape[0]

    def initial_state(self, batch=1, generator=None) -> State:
        return {"x": 0.1 * torch.randn(batch, self.n_nodes, generator=generator,
                                       device=self.device)}

    def forward(self, state, n_samples, stimulus=None, values=None, generator=None):
        v = self.resolve_values(values)
        B = self.batch_size(v, state)
        x = state["x"].expand(B, -1)

        def node(t):
            return t.reshape(t.shape[0], -1) if t.dim() > 1 else t[:, None]

        tau, g, k, sigma = node(v["tau"]), node(v["g"]), node(v["k"]), node(v["sigma"])
        gain, off = node(v["obs_gain"]), node(v["obs_offset"])
        dt, sq = self.dt, math.sqrt(self.dt)
        xs = []
        for i in range(n_samples):
            for s in range(self.steps_per_sample):
                drive = -x + g * (x @ self.sc.T)
                if stimulus is not None:
                    drive = drive + k * stimulus[:, :, i, s]
                noise = torch.randn(B, self.n_nodes, generator=generator, device=x.device)
                x = x + dt * drive / tau + sigma * sq * noise
            xs.append(x)
        X = torch.stack(xs, -1)
        return {"x": X, "y": gain[..., None] * X + off[..., None]}, {"x": x}
