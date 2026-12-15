"""Simulation-based inference (SBI) adapters.

Gradient-based posteriors (Laplace, variational) treat the noise in the
dynamics only through an assumed observation likelihood. Neural posterior
estimation (NPE) instead learns ``p(theta | summary(data))`` from
simulations, so it handles stochastic dynamics properly and is amortised
(train once, apply to many subjects). It works best with summary features
(spectra, FC, evoked-response features) and moderate numbers of parameters.

This module turns a WhoBPyT model into what the ``sbi`` package expects:

* :class:`RawPrior` - the model's prior over the raw (unconstrained) values
  of the chosen parameters, as a ``torch.distributions.Distribution``.
* :func:`make_simulator` - ``theta (n, D) -> summaries (n, F)``, running the
  batched simulator.
* :func:`run_npe` - convenience wrapper around ``sbi`` (optional dependency:
  ``pip install sbi``) returning a :class:`SamplePosterior`.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import distributions as D

from ..analysis import fc, lower_triangle, psd
from ..core import ParameterSet
from ..simulate import Simulator
from .posterior import SamplePosterior


class RawPrior(D.Distribution):
    """Prior over the flattened raw values of ``names`` (every one needs a prior)."""

    arg_constraints: dict = {}
    support = D.constraints.real_vector

    def __init__(self, params: ParameterSet, names):
        self.params, self.names = params, list(names)
        missing = [n for n in self.names if params[n].prior is None]
        if missing:
            raise ValueError(f"parameters without a prior: {missing}")
        self.layout = params.layout(self.names)
        d = sum(int(torch.Size(s).numel()) for _, s in self.layout)
        super().__init__(event_shape=torch.Size([d]), validate_args=False)

    def sample(self, sample_shape=torch.Size()):
        n = int(torch.Size(sample_shape).numel()) or 1
        flat = ParameterSet.flatten(self.params.sample_prior_raw(n, self.names), self.layout)
        return flat.reshape(*sample_shape, -1) if len(sample_shape) else flat[0]

    def log_prob(self, value):
        v = value.reshape(-1, value.shape[-1])
        lp = self.params.log_prior(ParameterSet.unflatten(v, self.layout))
        return lp.reshape(value.shape[:-1])


def make_simulator(model, names, summary: Callable, *, n_samples: int, warmup: int = 0,
                   stimulus=None, chunk: int = 256, seed: int | None = None, window: int = 200):
    """Return ``simulate(theta) -> x`` for SBI.

    ``theta`` is ``(n, D)`` raw values of ``names``; ``summary`` maps the
    simulated outputs ``{name: (B, C, T)}`` to features ``(B, F)``.
    """
    ps = model.params
    layout = ps.layout(names)
    sim = Simulator(model, window=window)

    def simulate(theta: torch.Tensor) -> torch.Tensor:
        theta = torch.as_tensor(theta, dtype=torch.float32, device=model.device)
        outs = []
        for i in range(0, theta.shape[0], chunk):
            raw = ParameterSet.unflatten(theta[i:i + chunk], layout)
            vals = {n: ps[n].value(r) for n, r in raw.items()}
            res = sim.run(n_samples=n_samples, values=vals, warmup=warmup, stimulus=stimulus,
                          seed=None if seed is None else seed + i)
            data = {k: torch.as_tensor(v) for k, v in res.data.items()}
            outs.append(summary(data))
        return torch.cat(outs, 0)

    return simulate


def psd_fc_summary(key: str = "eeg", fs: float = 1000.0, fmin: float = 2.0, fmax: float = 45.0,
                   nperseg: int = 256, include_fc: bool = True) -> Callable:
    """Default summary: channel-averaged log PSD (+ FC lower triangle)."""
    def summary(out):
        x = out[key]
        _, p = psd(x, fs=fs, nperseg=min(nperseg, x.shape[-1]), fmin=fmin, fmax=fmax)
        feats = [torch.log(p.mean(1) + 1e-10)]
        if include_fc and x.shape[1] > 1:
            feats.append(lower_triangle(fc(x)))
        return torch.nan_to_num(torch.cat(feats, -1))
    return summary


def run_npe(model, names, summary: Callable, observed: torch.Tensor, *, n_simulations: int = 2000,
            n_samples: int, warmup: int = 0, stimulus=None, n_posterior: int = 4000,
            seed: int = 0, backend: str = "builtin", **train_kwargs) -> SamplePosterior:
    """Neural posterior estimation in one call (simulate, train, sample).

    Parameters
    ----------
    observed : Tensor (F,)
        ``summary`` applied to the empirical data.
    n_samples : int
        Samples per simulation (same length as the data used for ``observed``).
    backend : {'builtin', 'sbi'}
        ``'builtin'``: :mod:`whobpyt.inference.npe` (no extra dependency;
        ``train_kwargs`` go to :func:`~whobpyt.inference.npe.train_flow`).
        ``'sbi'``: the ``sbi`` package's NPE.

    To reuse the simulations for many subjects, call
    :func:`~whobpyt.inference.npe.simulate_bank` and
    :func:`~whobpyt.inference.npe.train_flow` directly.
    """
    if backend == "builtin":
        from .npe import simulate_bank, train_flow
        theta, x = simulate_bank(model, names, summary, n_simulations, n_samples=n_samples,
                                 warmup=warmup, stimulus=stimulus, seed=seed)
        est = train_flow(theta, x, seed=seed, **train_kwargs)
        return est.posterior(model.params, names, observed, n_posterior, seed=seed)
    if backend != "sbi":
        raise ValueError("backend must be 'builtin' or 'sbi'")
    try:
        from sbi.inference import NPE
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("run_npe needs the 'sbi' package: pip install sbi") from e
    torch.manual_seed(seed)
    prior = RawPrior(model.params, names)
    simulate = make_simulator(model, names, summary, n_samples=n_samples, warmup=warmup,
                              stimulus=stimulus, seed=seed)
    theta = prior.sample((n_simulations,))
    x = simulate(theta)
    ok = torch.isfinite(x).all(-1)
    inference = NPE(prior=prior)
    inference.append_simulations(theta[ok], x[ok]).train(**train_kwargs)
    post = inference.build_posterior()
    samples = post.sample((n_posterior,), x=torch.as_tensor(observed, dtype=torch.float32))
    return SamplePosterior(model.params, prior.layout, samples,
                           info={"method": "npe", "n_simulations": int(ok.sum())})
