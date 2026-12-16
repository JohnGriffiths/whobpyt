"""Variational inference with the windowed (truncated-BPTT) fitting loop.

The posterior over the raw (unconstrained) values of the chosen parameters
is approximated by a Gaussian ``q`` - mean-field, low-rank-plus-diagonal, or
full-rank. Each window, ``n_samples`` parameter sets are drawn from ``q``
with the reparameterisation trick and simulated as one batch, and the
optimiser maximises the evidence lower bound (ELBO)::

    ELBO = sum_windows E_q[log p(data_w | theta)] + E_q[log p(theta)] + H[q]

with the prior and entropy spread over the windows of an epoch. Fitted
parameters not included in ``names`` (by default: those without a prior,
such as the connection-gain matrices) are fitted as point estimates.

The approximation is only as good as (i) the objective being a real
likelihood (use e.g. :class:`GaussianTimeSeries`) and (ii) the family:
mean-field ignores correlations and tends to under-estimate uncertainty;
prefer ``family='lowrank'`` or ``'fullrank'`` for small parameter sets.
"""

from __future__ import annotations

import warnings

import torch
from torch import distributions as D

from ..core import ParameterSet
from .fitter import Fitter, FitResult
from .posterior import GaussianPosterior


class VariationalFitter(Fitter):
    """Gaussian variational inference. Accepts all :class:`Fitter` options except ``n_starts``/``init``.

    Parameters
    ----------
    family : {'meanfield', 'lowrank', 'fullrank'}
    rank : int
        Rank of the low-rank factor (``family='lowrank'``).
    n_samples : int
        Monte Carlo samples per window (the simulation batch size).
    names : list of str, optional
        Parameters treated variationally (default: fitted parameters with a prior).
    init_scale : float
        Initial raw-space s.d. of ``q`` (when ``init`` is not a posterior).
        The width of ``q`` converges slowly, especially from above: start at
        or below the expected posterior s.d. (or pass ``init``), run at
        least ~100 epochs and check that ``q``'s s.d. has stopped changing
        (``benchmarks/README.md``, "Variational inference").
    resample : {'window', 'recording'}
        When to draw new parameter samples from ``q``. ``'window'``: every
        window, so each window starts from a state reached under a different
        draw. ``'recording'``: one set of standard-normal draws per recording
        and epoch (reused through the warm-up and all its windows, and mapped
        through the current ``q`` at each step), so the window start states
        are those of the same parameter sample, as in fitting and
        :func:`laplace`.
    init : GaussianPosterior, optional
        Start ``q`` from this Gaussian (e.g. the result of :func:`laplace`),
        over the same parameters as ``names``. Default: mean at the model's
        current values, s.d. ``init_scale``.

    After :meth:`fit`, ``self.posterior`` is a :class:`GaussianPosterior` and
    the model holds the posterior mean (in raw space).
    """

    def __init__(self, model, objective, *, family: str = "meanfield", rank: int = 2,
                 n_samples: int = 8, names=None, init_scale: float = 0.05, init=None,
                 resample: str = "window", **kwargs):
        kwargs.pop("n_starts", None)
        if isinstance(init, str):  # Fitter's start options do not apply
            init = None
        if init is not None and not isinstance(init, GaussianPosterior):
            raise TypeError("init must be a GaussianPosterior (e.g. from laplace) or None")
        super().__init__(model, objective, n_starts=n_samples, **kwargs)
        if family not in ("meanfield", "lowrank", "fullrank"):
            raise ValueError("family must be 'meanfield', 'lowrank' or 'fullrank'")
        ps = model.params
        self.var_names = list(names) if names is not None else \
            [n for n in self.names if ps[n].prior is not None]
        missing = set(self.var_names) - set(self.names)
        if missing:
            raise ValueError(f"variational parameters must be fitted: {sorted(missing)}")
        self.point_names = [n for n in self.names if n not in self.var_names]
        self.family, self.rank, self.init_scale = family, rank, init_scale
        if init is not None:
            if set(init.names) != set(self.var_names):
                raise ValueError(f"init posterior is over {init.names}, not {self.var_names}")
            self.var_names = list(init.names)  # q uses the posterior's layout
        self.init_posterior = init
        if resample not in ("window", "recording"):
            raise ValueError("resample must be 'window' or 'recording'")
        self.resample = resample
        self._eps = None
        if not self.objective.is_likelihood:
            warnings.warn(f"{type(self.objective).__name__} is not a likelihood; the variational "
                          "posterior's uncertainty is not calibrated", stacklevel=2)
        self.posterior: GaussianPosterior | None = None

    # -- q --------------------------------------------------------------------
    def _setup(self):
        ps = self.model.params
        self.layout = ps.layout(self.var_names)
        u0 = ParameterSet.flatten({n: ps[n].raw.detach().unsqueeze(0) for n in self.var_names},
                                  self.layout)[0]
        Dm = u0.numel()
        dev = u0.device
        loc0 = u0.clone()
        log_scale0 = torch.full((Dm,), float(torch.log(torch.tensor(self.init_scale))),
                                device=dev)
        factor0 = 1e-3 * torch.randn(Dm, self.rank, device=dev)
        tril0 = torch.zeros(Dm, Dm, device=dev)
        if self.init_posterior is not None:
            loc0, log_scale0, factor0, tril0 = self._init_from(self.init_posterior, dev)
        self.loc = torch.nn.Parameter(loc0)
        self.log_scale = torch.nn.Parameter(log_scale0)
        extra = []
        if self.family == "lowrank":
            self.factor = torch.nn.Parameter(factor0)
            extra = [self.factor]
        elif self.family == "fullrank":
            self.tril = torch.nn.Parameter(tril0)
            extra = [self.tril]
        self.point = {n: torch.nn.Parameter(ps[n].raw.detach().clone().unsqueeze(0))
                      for n in self.point_names}
        groups = [{"params": [self.loc], "lr": self.lr, "name": "q_loc"},
                  {"params": [self.log_scale] + extra, "lr": self.lr, "name": "q_scale"}]
        groups += [{"params": [self.point[n]], "lr": self.lr_overrides.get(n, self.lr), "name": n}
                   for n in self.point_names]
        return groups, self.n_starts

    def _init_from(self, post, dev):
        """``loc, log_scale, factor, tril`` that reproduce a Gaussian posterior's covariance."""
        loc = post.loc.to(dev).float().clone()
        cov = post.covariance.to(dev).double()
        Dm = loc.numel()
        factor = torch.zeros(Dm, self.rank, device=dev)
        tril = torch.zeros(Dm, Dm, device=dev)
        if self.family == "fullrank":
            L = torch.linalg.cholesky(cov)
            var = torch.diagonal(L) ** 2
            tril = torch.tril(L, -1).float()
        elif self.family == "lowrank":
            # cov ~ W W^T + diag(d): top eigenvectors carry the excess over the
            # remaining eigenvalues; the diagonal takes the rest
            evals, evecs = torch.linalg.eigh(cov)
            r = min(self.rank, Dm)
            rest = evals[: Dm - r].mean() if Dm > r else torch.zeros((), dtype=cov.dtype)
            top = (evals[Dm - r:] - rest).clamp_min(0)
            factor[:, :r] = (evecs[:, Dm - r:] * top.sqrt()).float()
            var = (torch.diagonal(cov) - (factor.double() ** 2).sum(1)).clamp_min(
                1e-6 * torch.diagonal(cov))
        else:
            var = torch.diagonal(cov)
        return loc, (0.5 * torch.log(var)).float(), factor, tril

    def q(self) -> D.Distribution:
        scale = torch.exp(self.log_scale)
        if self.family == "meanfield":
            return D.Independent(D.Normal(self.loc, scale), 1)
        if self.family == "lowrank":
            return D.LowRankMultivariateNormal(self.loc, self.factor, scale ** 2)
        L = torch.tril(self.tril, -1) + torch.diag(scale)
        return D.MultivariateNormal(self.loc, scale_tril=L)

    def _new_recording(self):
        self._eps = None

    def _draw(self):
        q = self.q()
        if self.resample == "window":
            u = q.rsample((self.n_starts,))
        else:  # fixed standard-normal draws for the whole recording
            if self._eps is None:
                self._eps = self._standard_draws()
            u = self._transform(self._eps)
        raw = ParameterSet.unflatten(u, self.layout)
        raw.update(self.point)
        ps = self.model.params
        nlp = -ps.log_prior({n: raw[n] for n in self.var_names})
        if self.point_names:
            nlp = nlp - ps.log_prior(self.point)
        return raw, nlp - q.entropy()

    def _standard_draws(self):
        Dm = self.loc.numel()
        k = Dm + (self.rank if self.family == "lowrank" else 0)
        return torch.randn(self.n_starts, k, device=self.loc.device)

    def _transform(self, eps):
        """Reparameterised samples of ``q`` from standard-normal ``eps`` (S, D[+rank])."""
        scale = torch.exp(self.log_scale)
        Dm = self.loc.numel()
        if self.family == "meanfield":
            return self.loc + eps * scale
        if self.family == "lowrank":
            return self.loc + eps[:, :Dm] * scale + eps[:, Dm:] @ self.factor.T
        L = torch.tril(self.tril, -1) + torch.diag(scale)
        return self.loc + eps @ L.T

    def _reduce(self, loss_b):
        return loss_b.mean()

    def _batched_tensors(self):
        return []

    def _clip_and_mask(self, bad):
        params = [self.loc, self.log_scale] + list(self.point.values())
        params += [getattr(self, a) for a in ("factor", "tril") if hasattr(self, a)]
        for p in params:
            if p.grad is not None:
                p.grad.nan_to_num_(0.0, 0.0, 0.0)
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(params, self.grad_clip)

    def _snapshot(self):
        raw = ParameterSet.unflatten(self.loc.detach().unsqueeze(0), self.layout)
        raw.update({n: p.detach() for n, p in self.point.items()})
        return raw

    def _finalize(self, history, best):
        q = self.q()
        if self.family == "meanfield":
            cov = torch.diag(torch.exp(2 * self.log_scale.detach()))
        else:
            cov = q.covariance_matrix.detach()
        L = torch.linalg.cholesky(cov + 1e-9 * torch.eye(cov.shape[0], device=cov.device))
        self.posterior = GaussianPosterior(self.model.params, self.layout, self.loc.detach(), L,
                                           info={"method": f"vi-{self.family}"})
        final = self._snapshot()
        self.model.params.set_raw({n: r[0] for n, r in final.items()})
        return FitResult(history, 0, final, self.names,
                         info={"method": f"vi-{self.family}", "n_samples": self.n_starts,
                               "variational": self.var_names, "point": self.point_names})
