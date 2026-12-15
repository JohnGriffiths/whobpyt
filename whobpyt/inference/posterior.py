"""Posterior distributions over model parameters.

All posteriors live in the unconstrained (raw) space of the fitted
parameters, flattened to a vector with :meth:`ParameterSet.layout`, and map
samples back to parameter values through each parameter's constraint.

* :class:`GaussianPosterior` - from :func:`laplace` or
  :class:`VariationalFitter` (Gaussian in raw space, so e.g. log-normal for
  ``Positive(transform='exp')`` parameters).
* :class:`SamplePosterior` - a set of raw samples (e.g. from ``sbi``).

Use :meth:`Posterior.sample` to get value dictionaries that can be passed
straight to :meth:`Simulator.run(values=...)` for posterior predictive checks.
"""

from __future__ import annotations

import numpy as np
import torch

from ..core import ParameterSet

Tensor = torch.Tensor


class Posterior:
    """Base class: subclasses implement :meth:`sample_raw`."""

    def __init__(self, params: ParameterSet, layout):
        self.params = params
        self.layout = list(layout)
        self.names = [n for n, _ in self.layout]

    def sample_raw(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """``(n, D)`` raw samples."""
        raise NotImplementedError

    def sample(self, n: int, generator: torch.Generator | None = None) -> dict[str, Tensor]:
        """``n`` samples as ``{name: (n, *shape)}`` parameter values."""
        raw = ParameterSet.unflatten(self.sample_raw(n, generator), self.layout)
        return {k: self.params[k].value(r) for k, r in raw.items()}

    def summary(self, n: int = 4000, seed: int = 0) -> list[dict]:
        """Per-parameter (per-element for small arrays) mean, s.d. and 95% interval."""
        gen = torch.Generator().manual_seed(seed)
        s = self.sample(n, gen)
        rows = []
        for name, v in s.items():
            v = v.detach().cpu().numpy().reshape(n, -1)
            if v.shape[1] > 20:  # large arrays: summarise the element means
                v = v.mean(1, keepdims=True)
                label = [f"{name} (mean of elements)"]
            else:
                label = [name] if v.shape[1] == 1 else [f"{name}[{i}]" for i in range(v.shape[1])]
            for j, lab in enumerate(label):
                x = v[:, j]
                rows.append({"name": lab, "mean": float(x.mean()), "std": float(x.std()),
                             "q2.5": float(np.quantile(x, 0.025)),
                             "median": float(np.median(x)),
                             "q97.5": float(np.quantile(x, 0.975))})
        return rows

    def apply_mean(self) -> None:
        """Write the posterior median in raw space (= mode for Gaussians) into the model."""
        raw = ParameterSet.unflatten(self.raw_center().unsqueeze(0), self.layout)
        self.params.set_raw({k: r[0] for k, r in raw.items()})

    def raw_center(self) -> Tensor:
        return self.sample_raw(2000).median(0).values


class GaussianPosterior(Posterior):
    """Multivariate normal in raw space.

    Parameters
    ----------
    loc : Tensor (D,)
    scale_tril : Tensor (D, D)
        Cholesky factor of the covariance.
    """

    def __init__(self, params, layout, loc: Tensor, scale_tril: Tensor, info: dict | None = None):
        super().__init__(params, layout)
        self.loc = loc.detach()
        self.scale_tril = scale_tril.detach()
        self.info = info or {}

    @property
    def covariance(self) -> Tensor:
        return self.scale_tril @ self.scale_tril.T

    @property
    def correlation(self) -> Tensor:
        """Raw-space correlation matrix (shows parameter trade-offs)."""
        c = self.covariance
        d = torch.sqrt(torch.diagonal(c))
        return c / (d[:, None] * d[None, :])

    def raw_center(self) -> Tensor:
        return self.loc

    def sample_raw(self, n, generator=None):
        eps = torch.randn(n, self.loc.numel(), generator=generator,
                          device=self.loc.device if generator is None else generator.device)
        return self.loc + eps.to(self.loc.device) @ self.scale_tril.T

    def log_prob_raw(self, u: Tensor) -> Tensor:
        return torch.distributions.MultivariateNormal(self.loc, scale_tril=self.scale_tril).log_prob(u)


class SamplePosterior(Posterior):
    """Posterior represented by raw samples ``(S, D)`` (resampled with replacement)."""

    def __init__(self, params, layout, samples: Tensor, info: dict | None = None):
        super().__init__(params, layout)
        self.samples = samples.detach()
        self.info = info or {}

    def sample_raw(self, n, generator=None):
        idx = torch.randint(0, self.samples.shape[0], (n,), generator=generator)
        return self.samples[idx.to(self.samples.device)]
