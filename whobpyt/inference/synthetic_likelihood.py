"""ADVI with a Gaussian synthetic likelihood on summary features.

Refines a posterior (typically an NPE posterior, see
:mod:`whobpyt.inference.npe`) on one data set by automatic-differentiation
variational inference (Kucukelbir et al. 2017) with a Gaussian synthetic
likelihood (Wood 2010)::

    log p(s_obs | theta) ~= log N(s_obs; m(theta), Sigma)

* **Variational family.** ``q(u) = N(mu, L L^T)``, full rank, over the raw
  (unconstrained) values of the parameters ``names``. Optionally a
  mean-field block ``q(eps) = N(m, diag(s^2))`` over one log-weight per
  template edge (:class:`EdgeWeights`), written into an ``(N, N)``
  parameter such as ``WongWang``'s ``edge_gain`` with prior
  ``N(0, sigma_eps^2)`` per edge.
* **Likelihood.** ``s = summary(outputs)`` is any differentiable map from
  the simulated outputs to features ``(B, F)``. ``m(theta)`` is estimated
  from ``n_sims`` (K) independent simulations at each draw of theta.
  ``Sigma`` is the per-realisation covariance, pooled from the residuals
  of recent simulations (around each draw's own mean) and treated as
  locally constant (the ``-0.5 log|Sigma(theta)|`` term is dropped): either
  full with shrinkage toward its diagonal (``cov='full'``) or diagonal plus
  low rank (``cov='lowrank'``, for thousands of features).
* **Gradient.** Reparameterised draws of (u, eps); derivatives of the
  simulated features with respect to the parameters are exact (back-
  propagation through the whole simulation). Plugging the noisy K-sample
  mean into the quadratic form would bias the fit toward parameters with
  little simulation noise. The K simulations are therefore split into
  halves A and B, and the surrogate::

      -0.5 [ (m_A - s_obs)^T P m_B(theta) + (m_B - s_obs)^T P m_A(theta) ]

  (first factor of each term detached) is differentiated; its expected
  gradient equals that of ``-0.5 (m - s_obs)^T P (m - s_obs)`` with the
  noise-free mean m. Prior and entropy terms are exact.
* **Optimiser.** Adam with cosine decay (to 10 %); the result is the
  average of the variational parameters over the last quarter of the steps.

Nuisance inputs that are not inferred, e.g. a subject connectome
``values['sc']`` (B, N, N) or noise parameters, are passed through to the
model with ``values`` (fixed) or ``nuisance`` (drawn per simulation, so
marginalised, as in :func:`~whobpyt.inference.npe.simulate_bank`).

Ported from the Bayesian RWW prototypes (``bayes_rww.advi.refine`` and
``bayes_proto/advi``), made model-independent.

Example
-------
>>> post0 = est.posterior(model.params, names, summary(observed))       # doctest: +SKIP
>>> vi = SyntheticLikelihoodVI(model, names, summary, summary(observed), n_samples=1200,
...                            init=post0, edges=EdgeWeights(template_sc))  # doctest: +SKIP
>>> post = vi.fit(200)                                                   # doctest: +SKIP
>>> post.sample(100)["edge_gain"].shape                                  # doctest: +SKIP
(100, N, N)
"""

from __future__ import annotations

import math
import time
from typing import Callable, Mapping

import numpy as np
import torch

from ..core import ParameterSet
from .posterior import GaussianPosterior, Posterior

Tensor = torch.Tensor


class EdgeWeights:
    """One log-weight per template edge, written into an ``(N, N)`` parameter.

    Parameters
    ----------
    template : array (N, N)
        Connectome whose non-zero entries define the edges.
    name : str
        The model parameter that receives the weights (raw values), e.g.
        ``'edge_gain'`` of :class:`~whobpyt.models.WongWang`. It must not be
        among the inferred ``names``.
    sigma : float
        Prior s.d. of each log-weight, ``eps_e ~ N(0, sigma^2)``.
    symmetric : bool
        One weight per undirected edge (lower triangle, mirrored).
    """

    def __init__(self, template, name: str = "edge_gain", sigma: float = 0.2,
                 symmetric: bool = True):
        t = torch.as_tensor(np.asarray(template) if not torch.is_tensor(template) else template)
        if t.dim() != 2 or t.shape[0] != t.shape[1]:
            raise ValueError("template must be (N, N)")
        n = t.shape[0]
        mask = (t != 0) & ~torch.eye(n, dtype=torch.bool, device=t.device)
        if symmetric:
            mask = torch.tril(mask | mask.T, -1)
        r, c = mask.nonzero(as_tuple=True)
        self.rows, self.cols = r.cpu(), c.cpu()
        self.n_nodes, self.n_edges = n, int(r.numel())
        self.name, self.sigma, self.symmetric = name, float(sigma), bool(symmetric)

    def to_matrix(self, eps: Tensor) -> Tensor:
        """Edge weights ``(B, E)`` -> matrix ``(B, N, N)`` (zero off the template)."""
        out = eps.new_zeros(eps.shape[0], self.n_nodes, self.n_nodes)
        r, c = self.rows.to(eps.device), self.cols.to(eps.device)
        out[:, r, c] = eps
        if self.symmetric:
            out[:, c, r] = eps
        return out

    def from_matrix(self, w: Tensor) -> Tensor:
        """Matrix ``(B, N, N)`` -> edge weights ``(B, E)``."""
        return w[:, self.rows.to(w.device), self.cols.to(w.device)]

    def log_prior(self, eps: Tensor) -> Tensor:
        """``sum_e log N(eps_e; 0, sigma^2)`` for ``(B, E)`` -> ``(B,)``."""
        return (-0.5 * (eps / self.sigma) ** 2 - math.log(self.sigma)
                - 0.5 * math.log(2 * math.pi)).sum(-1)


class SyntheticLikelihoodPosterior(GaussianPosterior):
    """Gaussian posterior over raw ``names``, plus an optional mean-field edge block.

    ``loc``, ``scale_tril`` (D,), (D, D) describe the core parameters as in
    :class:`GaussianPosterior`; ``edge_loc``, ``edge_scale`` (E,) the edge
    log-weights of ``edges``. :meth:`sample` returns the edge parameter's
    ``(n, N, N)`` values too.
    """

    def __init__(self, params, layout, loc, scale_tril, edges: EdgeWeights | None = None,
                 edge_loc: Tensor | None = None, edge_scale: Tensor | None = None,
                 info: dict | None = None):
        super().__init__(params, layout, loc, scale_tril, info)
        self.edges = edges
        self.edge_loc = None if edge_loc is None else edge_loc.detach()
        self.edge_scale = None if edge_scale is None else edge_scale.detach()

    def sample_edges(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """``(n, E)`` edge log-weights."""
        eps = torch.randn(n, self.edges.n_edges, generator=generator,
                          device=self.edge_loc.device if generator is None else generator.device)
        return self.edge_loc + self.edge_scale * eps.to(self.edge_loc.device)

    def sample(self, n: int, generator: torch.Generator | None = None) -> dict[str, Tensor]:
        out = super().sample(n, generator)
        if self.edges is not None:
            raw = self.edges.to_matrix(self.sample_edges(n, generator))
            out[self.edges.name] = self.params[self.edges.name].value(raw)
        return out

    def apply_mean(self) -> None:
        """Write the mean (raw space) into the model, including the edge parameter."""
        super().apply_mean()
        if self.edges is not None:
            self.params[self.edges.name].set_raw(self.edges.to_matrix(self.edge_loc[None])[0])


def _lc(Lraw: Tensor) -> Tensor:
    return torch.tril(Lraw, -1) + torch.diag(torch.exp(torch.diagonal(Lraw)))


class SyntheticLikelihoodVI:
    """ADVI with a Gaussian synthetic likelihood (see the module docstring).

    Parameters
    ----------
    model : NeuralMassModel
    names : list of str
        Parameters inferred with a full-rank Gaussian over their raw values.
        Their priors enter the ELBO (parameters without a prior: flat).
    summary : callable
        ``{output: (B, C, T)} -> (B, F)`` differentiable features, as for
        :func:`~whobpyt.inference.npe.simulate_bank`.
    features : Tensor (F,)
        ``summary`` of the observed data.
    n_samples : int
        Output samples per simulation (e.g. TRs); ``warmup`` samples are
        simulated first and discarded.
    init : Posterior, Tensor (m, D) or None
        Initial q: a posterior over the same ``names`` (Gaussian: its mean
        and covariance; otherwise mean and covariance of 4000 draws, e.g.
        from :meth:`NPEEstimator.posterior`), raw draws ``(m, D)``, or None
        (the model's current raw values, s.d. ``init_scale``).
    edges : EdgeWeights, optional
        Per-edge log-weights (mean-field q, initialised at the prior).
    values : dict, optional
        Fixed values passed to the model with every simulation, each
        ``(1 or B, *shape)``; parameters may be unbatched. Keys need not be
        parameters (e.g. ``'sc'`` for a model that accepts a connectome).
    nuisance : callable, optional
        ``(B, generator) -> {name: (B, *shape)}`` drawn per simulation
        (marginalised).
    n_draws, n_sims : int
        Draws of theta per step (M) and simulations per draw (K >= 2).
        One step simulates a batch of ``M K``.
    cov : {'auto', 'full', 'lowrank'}
        Likelihood covariance: full with ``shrinkage`` toward the diagonal,
        or diagonal plus rank ``rank`` (Woodbury). ``'auto'``: full up to
        1000 features.
    buffer : int
        Number of most recent per-realisation residuals pooled for Sigma
        (re-estimated every step if ``update_cov``; otherwise fixed from the
        ``n_pilot`` simulations at the initial mean).
    lr : (float, float, float)
        Adam learning rates of (mu, L, edge block).
    stimulus : Tensor, optional
        ``(B or 1, N, n_samples, steps_per_sample)``.
    output : str
        Model output given to ``summary`` (default the first).
    bptt_warmup : bool
        Back-propagate through the warm-up too (full simulation; default),
        or only through the recorded samples.
    seed : int
        Seeds q draws, simulation noise and nuisance draws.
    """

    def __init__(self, model, names, summary: Callable, features, *, n_samples: int,
                 warmup: int = 0, init=None, init_scale: float = 0.1,
                 edges: EdgeWeights | None = None, values: Mapping | None = None,
                 nuisance: Callable | None = None, n_draws: int = 1, n_sims: int = 4,
                 cov: str = "auto", rank: int = 10, shrinkage: float = 0.2, buffer: int = 160,
                 n_pilot: int = 16, update_cov: bool = True, lr=(0.02, 0.005, 0.01),
                 stimulus: Tensor | None = None, output: str | None = None, window: int = 200,
                 bptt_warmup: bool = True, seed: int = 0):
        if n_sims < 2:
            raise ValueError("n_sims must be >= 2 (the bias correction splits them in halves)")
        self.model, self.names = model, list(names)
        ps = model.params
        unknown = [n for n in self.names if n not in ps]
        if unknown:
            raise KeyError(f"unknown parameters: {unknown}")
        if edges is not None:
            if edges.name not in ps or tuple(ps[edges.name].shape) != (edges.n_nodes,) * 2:
                raise ValueError(f"edges: model needs an ({edges.n_nodes}, {edges.n_nodes}) "
                                 f"parameter '{edges.name}'")
            if edges.name in self.names:
                raise ValueError(f"'{edges.name}' is inferred by the edge block; drop it from names")
        self.layout = ps.layout(self.names)
        self.dev = model.device
        self.summary, self.edges, self.nuisance = summary, edges, nuisance
        self.s_obs = torch.as_tensor(features, dtype=torch.float32, device=self.dev).reshape(-1)
        self.n_samples, self.warmup, self.window = int(n_samples), int(warmup), int(window)
        self.stimulus, self.bptt_warmup = stimulus, bptt_warmup
        self.output = output or model.output_names[0]
        self.M, self.K = int(n_draws), int(n_sims)
        F = self.s_obs.numel()
        self.cov = ("full" if F <= 1000 else "lowrank") if cov == "auto" else cov
        if self.cov not in ("full", "lowrank"):
            raise ValueError("cov must be 'auto', 'full' or 'lowrank'")
        self.rank, self.shrinkage, self.buffer = int(rank), float(shrinkage), int(buffer)
        self.n_pilot, self.update_cov, self.lr, self.seed = int(n_pilot), update_cov, lr, int(seed)
        self.values = self._fixed_values(values)

        mu0, L0 = self._init(init, init_scale)
        self.mu = mu0.clone().requires_grad_(True)
        self.Lraw = (torch.tril(L0, -1) + torch.diag(torch.log(torch.diagonal(L0)))
                     ).clone().requires_grad_(True)
        E = edges.n_edges if edges is not None else 0
        self.m_eps = torch.zeros(E, device=self.dev, requires_grad=True)
        self.log_s_eps = torch.full((E,), math.log(edges.sigma) if edges else 0.0,
                                    device=self.dev, requires_grad=True)
        self._qgen = torch.Generator(device=self.dev).manual_seed(77000 + self.seed)
        self.resid: Tensor | None = None
        self.history: list[dict] = []
        self._precision_cache = None

    # -- set-up -------------------------------------------------------------
    def _fixed_values(self, values):
        out = {}
        ps = self.model.params
        for k, v in (values or {}).items():
            t = torch.as_tensor(np.asarray(v) if not torch.is_tensor(v) else v,
                                dtype=torch.float32, device=self.dev)
            if k in ps and t.dim() == len(ps[k].shape):
                t = t.unsqueeze(0)
            out[k] = t
        return out

    def _init(self, init, init_scale):
        ps = self.model.params
        D = sum(math.prod(s) for _, s in self.layout)
        if init is None:
            mu = ParameterSet.flatten({n: ps[n].raw.detach()[None] for n in self.names},
                                      self.layout)[0]
            return mu.to(self.dev), init_scale * torch.eye(D, device=self.dev)
        if isinstance(init, Posterior):
            if init.names != self.names:
                raise ValueError(f"init posterior is over {init.names}, not {self.names}")
            if isinstance(init, GaussianPosterior):
                return init.loc.to(self.dev).float(), init.scale_tril.to(self.dev).float()
            draws = init.sample_raw(4000, torch.Generator().manual_seed(self.seed))
        else:
            draws = torch.as_tensor(init, dtype=torch.float32)
        draws = draws.to(self.dev).float()
        if draws.dim() != 2 or draws.shape[1] != D:
            raise ValueError(f"init draws must be (m, {D})")
        cov = torch.cov(draws.T).reshape(D, D) + 1e-6 * torch.eye(D, device=self.dev)
        return draws.mean(0), torch.linalg.cholesky(cov)

    # -- simulation ---------------------------------------------------------
    def _simulate(self, vals: dict, B: int, seed: int, grad: bool) -> Tensor:
        """Features (B, F) of B simulations with parameter/nuisance values ``vals``."""
        m = self.model
        gen = torch.Generator(device=self.dev).manual_seed(int(seed))
        vals = {**self.values, **vals}
        if self.nuisance is not None:
            vals.update(self.nuisance(B, gen))
        state = m.initial_state(B, generator=gen)
        with torch.set_grad_enabled(grad and self.bptt_warmup):
            done = 0
            while done < self.warmup:
                w = min(self.window, self.warmup - done)
                _, state = m(state, w, None, vals, gen)
                done += w
        if not (grad and self.bptt_warmup):
            state = m.detach_state(state)
        chunks = []
        with torch.set_grad_enabled(grad):
            done = 0
            while done < self.n_samples:
                w = min(self.window, self.n_samples - done)
                stim = None if self.stimulus is None else self.stimulus[:, :, done:done + w]
                out, state = m(state, w, stim, vals, gen)
                chunks.append(out[self.output])
                done += w
            return self.summary({self.output: torch.cat(chunks, -1)})

    def _values_for(self, u: Tensor, eps: Tensor | None, k: int) -> dict:
        """Model values for draws u (M, D), eps (M, E), each repeated k times."""
        ps = self.model.params
        raw = ParameterSet.unflatten(u.repeat_interleave(k, 0), self.layout)
        vals = {n: ps[n].value(r) for n, r in raw.items()}
        if self.edges is not None:
            w = self.edges.to_matrix(eps.repeat_interleave(k, 0))
            vals[self.edges.name] = ps[self.edges.name].value(w)
        return vals

    # -- likelihood covariance ----------------------------------------------
    def _add_residuals(self, s: Tensor) -> None:
        """Per-realisation residuals of features s (M, K, F) around each draw's mean."""
        K = s.shape[1]
        r = ((s - s.mean(1, keepdim=True)) * math.sqrt(K / (K - 1))).reshape(-1, s.shape[-1])
        r = r[torch.isfinite(r).all(-1)].detach()
        self.resid = r if self.resid is None else torch.cat([self.resid, r])[-self.buffer:]
        self._precision_cache = None

    def precision(self):
        """``quad(x, y) = x^T Sigma^{-1} y`` for x, y (M, F) -> (M,), from the residual buffer."""
        if self._precision_cache is not None:
            return self._precision_cache
        R = self.resid.double()
        n, F = R.shape
        v = (R ** 2).mean(0)
        v = v.clamp_min(1e-12 * float(v.mean()) + 1e-30)
        if self.cov == "full":
            S = R.T @ R / n
            S = (1 - self.shrinkage) * S + self.shrinkage * torch.diag(torch.diagonal(S))
            S = S + torch.diag(1e-9 * v)
            P = torch.cholesky_inverse(torch.linalg.cholesky(S)).float()

            def quad(x, y):
                return ((x @ P) * y).sum(-1)
        else:
            r = min(self.rank, n - 1, F)
            _, sv, Vt = torch.linalg.svd(R / math.sqrt(n), full_matrices=False)
            W = Vt[:r].T * sv[:r]
            Dinv = 1.0 / (v - (W ** 2).sum(1)).clamp_min(0.05 * v)
            cap = torch.linalg.inv(torch.eye(r, dtype=R.dtype, device=R.device)
                                   + W.T @ (Dinv[:, None] * W))
            W, Dinv, cap = W.float(), Dinv.float(), cap.float()

            def quad(x, y):
                a, b = x * Dinv, y * Dinv
                return (x * b).sum(-1) - (((a @ W) @ cap) * (b @ W)).sum(-1)
        self._precision_cache = quad
        return quad

    @torch.no_grad()
    def _pilot(self):
        u = self.mu.detach()[None]
        eps = self.m_eps.detach()[None] if self.edges is not None else None
        s = self._simulate(self._values_for(u, eps, self.n_pilot), self.n_pilot,
                           self.seed * 1_000_003 + 999_983, grad=False)
        self._add_residuals(s[None])

    # -- ELBO ---------------------------------------------------------------
    def L(self) -> Tensor:
        """Cholesky factor of the core covariance, (D, D)."""
        return _lc(self.Lraw)

    def elbo_surrogate(self, step: int = 0) -> tuple[Tensor, dict]:
        """Differentiable ELBO surrogate for one step, and diagnostics.

        Its gradient is an unbiased estimate of the ELBO gradient (with
        Sigma held fixed). ``diag['loglik']`` is the plug-in log-likelihood
        ``-0.5 (m_hat - s)^T P (m_hat - s)`` per draw (biased low by noise).
        """
        if self.resid is None:
            self._pilot()
        M, K, D = self.M, self.K, self.mu.numel()
        u = self.mu + torch.randn(M, D, generator=self._qgen, device=self.dev) @ self.L().T
        eps = None
        if self.edges is not None:
            z = torch.randn(M, self.edges.n_edges, generator=self._qgen, device=self.dev)
            eps = self.m_eps + torch.exp(self.log_s_eps) * z
        s = self._simulate(self._values_for(u, eps, K), M * K,
                           self.seed * 1_000_003 + 1 + step, grad=True)
        s = s.reshape(M, K, -1)
        quad = self.precision()
        h = K // 2
        mA, mB = s[:, :h].mean(1), s[:, h:].mean(1)
        so = self.s_obs
        surr = -0.5 * (quad(mA.detach() - so, mB) + quad(mB.detach() - so, mA))
        lp = self.model.params.log_prior(ParameterSet.unflatten(u, self.layout))
        ent = torch.diagonal(self.Lraw).sum()
        if self.edges is not None:
            lp = lp + self.edges.log_prior(eps)
            ent = ent + self.log_s_eps.sum()
        elbo = surr.mean() + lp.mean() + ent
        with torch.no_grad():
            m = s.mean(1)
            ll = -0.5 * quad(m - so, m - so)
        return elbo, {"s": s.detach(), "loglik": ll, "log_prior": lp.detach(), "u": u.detach()}

    # -- fit ----------------------------------------------------------------
    def fit(self, n_steps: int = 200, *, verbose: bool = False,
            callback: Callable | None = None) -> SyntheticLikelihoodPosterior:
        """Run ``n_steps`` ADVI steps; returns the (tail-averaged) posterior.

        ``callback(step, record)`` is called after each step. Steps whose
        simulations or gradients are not finite (e.g. a diverging draw) are
        skipped and counted in ``info['skipped']``.
        """
        params = [self.mu, self.Lraw, self.m_eps, self.log_s_eps]
        opt = torch.optim.Adam([{"params": [self.mu], "lr": self.lr[0]},
                                {"params": [self.Lraw], "lr": self.lr[1]},
                                {"params": [self.m_eps, self.log_s_eps], "lr": self.lr[2]}])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda k: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(k, n_steps) / n_steps)))
        tail0 = n_steps - max(1, n_steps // 4)
        acc, n_acc, skipped = None, 0, 0
        t_start = time.time()
        if self.resid is None:
            self._pilot()
        for step in range(n_steps):
            t0 = time.time()
            elbo, diag = self.elbo_surrogate(step)
            opt.zero_grad()
            ok = bool(torch.isfinite(elbo))
            if ok:
                (-elbo).backward()
                ok = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in params)
            if ok:
                opt.step()
                if self.update_cov:
                    self._add_residuals(diag["s"])
            else:
                skipped += 1
                opt.zero_grad()
            sched.step()
            if step >= tail0:
                cur = [p.detach().clone() for p in params]
                acc = cur if acc is None else [a + c for a, c in zip(acc, cur)]
                n_acc += 1
            rec = {"step": step, "elbo": float(elbo.detach()), "skipped": not ok,
                   "loglik": diag["loglik"].cpu().tolist(), "sec": time.time() - t0}
            self.history.append(rec)
            if callback is not None:
                callback(step, rec)
            if verbose and (step % 10 == 0 or step == n_steps - 1):
                print(f"step {step}: ELBO {rec['elbo']:.2f}, log-lik "
                      f"{float(np.mean(rec['loglik'])):.2f} ({rec['sec']:.1f} s)", flush=True)
        mu, Lraw, me, lse = [a / n_acc for a in acc]
        with torch.no_grad():
            self.mu.copy_(mu)
            self.Lraw.copy_(Lraw)
            self.m_eps.copy_(me)
            self.log_s_eps.copy_(lse)
        info = {"method": "advi-synthetic-likelihood", "n_steps": n_steps, "n_draws": self.M,
                "n_sims": self.K, "cov": self.cov, "skipped": skipped,
                "minutes": (time.time() - t_start) / 60, "history": self.history}
        return SyntheticLikelihoodPosterior(
            self.model.params, self.layout, mu, _lc(Lraw), self.edges,
            me if self.edges is not None else None,
            torch.exp(lse) if self.edges is not None else None, info=info)


def synthetic_likelihood_vi(model, names, summary: Callable, features, n_steps: int = 200, *,
                            verbose: bool = False, **kwargs) -> SyntheticLikelihoodPosterior:
    """Convenience wrapper: ``SyntheticLikelihoodVI(...).fit(n_steps)``.

    See :class:`SyntheticLikelihoodVI` for the keyword arguments
    (``n_samples`` is required).
    """
    return SyntheticLikelihoodVI(model, names, summary, features, **kwargs).fit(
        n_steps, verbose=verbose)
