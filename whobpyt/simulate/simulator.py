"""Run models forward in time, independently of any fitting.

Example
-------
>>> sim = Simulator(model)
>>> res = sim.run(duration=2.0, stimulus=pulse(model, 2000, 500, 10, 1000.0),
...               warmup=1000, seed=0)
>>> res["eeg"].shape            # (batch, channels, samples)

Parameter sweeps run as one batched simulation:

>>> res = sim.sweep({"g": [100, 500, 1000], "a": [80, 100]}, duration=1.0)
>>> res.meta["grid"]            # one dict of values per batch member
"""

from __future__ import annotations

import itertools
from typing import Mapping, Sequence

import numpy as np
import torch

from .results import SimulationResult


class Simulator:
    """Simulate a :class:`~whobpyt.models.base.NeuralMassModel`.

    Parameters
    ----------
    model : NeuralMassModel
    window : int
        Output samples per ``model.forward`` call. Only affects memory use
        and speed (and, with ``grad=True``, the length of the graph).
    """

    def __init__(self, model, window: int = 200):
        self.model = model
        self.window = int(window)

    def _values(self, values: Mapping | None) -> dict[str, torch.Tensor]:
        if not values:
            return {}
        dev = self.model.device
        out = {}
        extra = self.model.extra_value_shapes()
        for name, v in values.items():
            if name not in self.model.params and name not in extra:
                raise KeyError(f"unknown parameter '{name}'")
            t = torch.as_tensor(np.asarray(v) if not torch.is_tensor(v) else v,
                                dtype=torch.float32, device=dev)
            shape = (self.model.params[name].value_shape if name in self.model.params
                     else extra[name])
            if t.dim() == len(shape):  # unbatched
                t = t.unsqueeze(0)
            if tuple(t.shape[1:]) != tuple(shape):
                raise ValueError(f"values['{name}'] has shape {tuple(t.shape)}; expected "
                                 f"(B, {', '.join(map(str, shape))})")
            out[name] = t
        return out

    def run(self, duration: float | None = None, *, n_samples: int | None = None,
            stimulus: torch.Tensor | None = None, values: Mapping | None = None,
            batch: int | None = None, warmup: int = 0, seed: int | None = None,
            state: dict | None = None, record: Sequence[str] | None = None,
            grad: bool = False) -> SimulationResult:
        """Simulate.

        Parameters
        ----------
        duration : float
            Seconds to record (or give ``n_samples``).
        stimulus : Tensor, optional
            ``(B or 1, N, n_samples, steps_per_sample)``; see
            :mod:`whobpyt.simulate.stimuli`. Not applied during warm-up.
        values : dict, optional
            Parameter values overriding the model's, each ``(B, *shape)``
            (or unbatched). This is how batches of parameter sets are run.
            Models may also accept non-parameter inputs here (see
            :meth:`NeuralMassModel.extra_value_shapes`, e.g. a per-simulation
            connectome ``'sc'`` for :class:`~whobpyt.models.WongWang`).
        batch : int, optional
            Batch size (default: inferred from ``values``, else 1). With a
            single parameter set this gives independent noise realisations.
        warmup : int
            Samples simulated and discarded first (removes transients).
        seed : int, optional
            Seed for initial conditions and noise (reproducible runs).
        state : dict, optional
            Initial state (e.g. ``previous_result.final_state``).
        record : list of str, optional
            Outputs/states to keep (default: all).
        grad : bool
            Keep the autograd graph and return tensors instead of arrays.
        """
        m = self.model
        if n_samples is None:
            if duration is None:
                raise ValueError("give duration or n_samples")
            n_samples = int(round(duration / m.sample_period))
        gen = None
        if seed is not None:
            gen = torch.Generator(device=m.device).manual_seed(int(seed))
        vals = self._values(values)
        if batch is None:
            batch = max([v.shape[0] for v in vals.values()] + [1])
        if state is None:
            state = m.initial_state(batch, generator=gen)
        names = list(record) if record is not None else list(m.output_names + m.state_names)

        chunks: dict[str, list] = {k: [] for k in names}
        with torch.set_grad_enabled(grad):
            done = 0
            while done < warmup:
                w = min(self.window, warmup - done)
                _, state = m(state, w, None, vals, gen)
                state = m.detach_state(state) if not grad else state
                done += w
            done = 0
            while done < n_samples:
                w = min(self.window, n_samples - done)
                stim = None if stimulus is None else stimulus[:, :, done:done + w]
                out, state = m(state, w, stim, vals, gen)
                for k in names:
                    chunks[k].append(out[k] if grad else out[k].detach().cpu())
                if not grad:
                    state = m.detach_state(state)
                done += w

        data = {k: torch.cat(v, -1) for k, v in chunks.items()}
        if not grad:
            data = {k: v.numpy() for k, v in data.items()}
        meta = {"model": m.model_name, "seed": seed, "warmup": warmup, "batch": batch,
                "values": {k: v.detach().cpu().numpy().tolist() for k, v in vals.items()}}
        return SimulationResult(data, m.sample_period, meta, final_state=state)

    def sweep(self, grid: Mapping[str, Sequence[float]], **run_kwargs) -> SimulationResult:
        """Simulate every combination in ``grid`` (scalar parameters) as one batch.

        ``result.meta['grid']`` lists the parameter values of each batch member.
        """
        names = list(grid)
        combos = list(itertools.product(*[list(grid[n]) for n in names]))
        values = {n: [c[i] for c in combos] for i, n in enumerate(names)}
        res = self.run(values=values, **run_kwargs)
        res.meta["grid"] = [dict(zip(names, c)) for c in combos]
        return res
