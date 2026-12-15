"""Prior distributions for model parameters.

Priors are small :class:`torch.nn.Module` objects that keep their
hyperparameters as buffers, so they follow the model with ``.to(device)``
and are saved in ``state_dict``. :meth:`Prior.distribution` returns the
equivalent :mod:`torch.distributions` object for anything not covered here
(for example passing a prior to the ``sbi`` package).
"""

from __future__ import annotations

import torch
from torch import distributions as D


def _t(x) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32)


class Prior(torch.nn.Module):
    """Base class. ``log_prob`` is elementwise; callers sum it."""

    def distribution(self) -> D.Distribution:
        raise NotImplementedError

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        return self.distribution().log_prob(x)

    def sample(self, shape=()) -> torch.Tensor:
        return self.distribution().sample(torch.Size(shape))

    def spec(self) -> dict:
        raise NotImplementedError

    def extra_repr(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.spec().items() if k != "type")


class Normal(Prior):
    """Gaussian prior ``N(mean, std**2)``."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", _t(mean))
        self.register_buffer("std", _t(std))

    def distribution(self):
        return D.Normal(self.mean, self.std)

    def spec(self):
        return {"type": "normal", "mean": self.mean.tolist(), "std": self.std.tolist()}


class LogNormal(Prior):
    """``log(x) ~ N(mean, std**2)``. A natural prior for rate constants and gains."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", _t(mean))
        self.register_buffer("std", _t(std))

    def distribution(self):
        return D.LogNormal(self.mean, self.std)

    def spec(self):
        return {"type": "lognormal", "mean": self.mean.tolist(), "std": self.std.tolist()}


class HalfNormal(Prior):
    """Half-normal prior on ``x >= 0`` with scale ``std``."""

    def __init__(self, std):
        super().__init__()
        self.register_buffer("std", _t(std))

    def distribution(self):
        return D.HalfNormal(self.std)

    def spec(self):
        return {"type": "halfnormal", "std": self.std.tolist()}


class Uniform(Prior):
    """Uniform prior on ``[low, high]``. Pair it with an ``Interval`` constraint."""

    def __init__(self, low, high):
        super().__init__()
        self.register_buffer("low", _t(low))
        self.register_buffer("high", _t(high))

    def distribution(self):
        return D.Uniform(self.low, self.high, validate_args=False)

    def log_prob(self, x):
        inside = (x >= self.low) & (x <= self.high)
        lp = -torch.log(self.high - self.low).expand_as(x)
        return torch.where(inside, lp, torch.full_like(x, -torch.inf))

    def spec(self):
        return {"type": "uniform", "low": self.low.tolist(), "high": self.high.tolist()}


def prior_from_spec(spec: dict | None) -> Prior | None:
    """Build a prior from :meth:`Prior.spec` output, e.g. ``{'type': 'normal', 'mean': 1, 'std': .1}``."""
    if spec is None:
        return None
    spec = dict(spec)
    kind = spec.pop("type")
    return {"normal": Normal, "lognormal": LogNormal, "halfnormal": HalfNormal,
            "uniform": Uniform}[kind](**spec)
