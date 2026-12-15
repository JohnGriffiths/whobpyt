"""Container for simulation output."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class SimulationResult:
    """Simulated time series plus the metadata needed to interpret them.

    Attributes
    ----------
    data : dict of ndarray
        ``name -> (B, channels, T)`` for every recorded output/state.
    sample_period : float
        Seconds between samples.
    meta : dict
        Model description, seed, batch values (for sweeps), etc.
    final_state : dict, optional
        Model state at the end (tensors), to continue a simulation.
    """

    data: dict[str, np.ndarray]
    sample_period: float
    meta: dict = field(default_factory=dict)
    final_state: dict | None = None

    def __getitem__(self, name: str) -> np.ndarray:
        return self.data[name]

    def keys(self):
        return self.data.keys()

    @property
    def n_samples(self) -> int:
        return next(iter(self.data.values())).shape[-1]

    @property
    def batch_size(self) -> int:
        return next(iter(self.data.values())).shape[0]

    @property
    def time(self) -> np.ndarray:
        """Time of each sample, in seconds."""
        return np.arange(self.n_samples) * self.sample_period

    def to_timeseries(self, name: str, index: int = 0):
        """One batch member as a legacy :class:`whobpyt.datatypes.Timeseries`."""
        from ..datatypes import Timeseries
        return Timeseries(self.data[name][index], self.sample_period, modality=name)

    def summary(self) -> dict:
        """Compact, JSON-friendly overview (shapes, ranges, NaN check)."""
        out = {"sample_period": self.sample_period, "n_samples": self.n_samples,
               "batch_size": self.batch_size, "outputs": {}}
        for k, v in self.data.items():
            out["outputs"][k] = {"shape": list(v.shape), "mean": float(np.nanmean(v)),
                                 "std": float(np.nanstd(v)), "min": float(np.nanmin(v)),
                                 "max": float(np.nanmax(v)), "all_finite": bool(np.isfinite(v).all())}
        return out

    def save(self, path) -> Path:
        """Save to ``<path>.npz`` (arrays) and ``<path>.json`` (metadata)."""
        path = Path(path).with_suffix("")
        np.savez_compressed(path.with_suffix(".npz"), **self.data)
        with open(path.with_suffix(".json"), "w") as f:
            json.dump({"sample_period": self.sample_period, "meta": self.meta}, f, indent=2,
                      default=_json_default)
        return path

    @classmethod
    def load(cls, path) -> "SimulationResult":
        path = Path(path).with_suffix("")
        with np.load(path.with_suffix(".npz")) as z:
            data = {k: z[k] for k in z.files}
        with open(path.with_suffix(".json")) as f:
            m = json.load(f)
        return cls(data, m["sample_period"], m.get("meta", {}))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    try:
        import torch
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
    except ImportError:
        pass
    return str(o)
