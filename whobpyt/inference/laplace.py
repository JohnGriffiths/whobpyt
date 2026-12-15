"""Laplace approximation: a Gaussian posterior from the curvature at the MAP.

Run after :class:`Fitter` (MAP). The negative log posterior is the sum of
the window objectives (each window started from the state the fitted model
reaches, with fixed noise, matching the truncated-BPTT objective) plus the
negative log prior. Its Hessian with respect to the raw values of the
chosen parameters gives the posterior covariance, including correlations.

Curvature: ``hessian='gn'`` (the default when the objective provides a
residual, e.g. :class:`GaussianTimeSeries`) uses the Gauss-Newton / Fisher
matrix ``J^T J`` of the (whitened) residual of the ensemble mean. ``J`` comes
from central differences (step ``fd_step`` in raw space) with the same noise
realisation: 2d simulations without gradients, 1.3-1.7x faster than the
exact Hessian and with negligible memory. (Forward-mode AD was 5-20x slower
than a plain simulation in PyTorch 2.13. Steps of 1e-3 let float32 rounding
inflate the weakest curvature direction; 1e-2 matches the forward-mode
result within 1%.)

With a noise ensemble the Jacobian of the ensemble mean also contains how
each member's noise path moves with the parameters. That adds ``Cov(J_k)/K``
to ``J^T J``, a positive bias the debiased loss does not have; along weakly
identified directions of noisy models it dominates (on 200-region
Jansen-Rit, ``g_f`` curvature 5x the curvature of the objective itself).
``gn_debias=True`` (default) subtracts it using the spread of the per-member
Jacobians, so the matrix can be indefinite, like the exact Hessian away from the
mode. ``hessian='exact'`` takes one double-backward pass per
dimension, with memory growing with window x ensemble x network size (37 GB
for 200 regions, 128 members, 100-sample windows). Either way, restrict ``names`` to scalar
/ small parameters (the default).

Window starts: by default (``starts='fixed'``) every window starts from the
state the model reaches at the current values, and that state is held fixed
when the parameters are perturbed. This ignores how the start states depend
on the parameters, as truncated back-propagation does. Along weakly
identified directions, where changes within a window are compensated by
changes in where the window starts, it makes the objective too stiff and
moves its mode (on 200-region Jansen-Rit problems, the feedforward gain
``g_f`` was 9-12% off and its s.d. 5x too small). ``starts='consistent'``
instead re-settles the model (``resettle`` samples, from a state warmed up
once) and simulates the whole recording at every evaluated point, with
common noise. The gradient and the Gauss-Newton Jacobian come from central
differences of these simulations (2d + 1 per Newton step, no autograd).
This is the objective the data actually define, so ``refine`` reaches its
mode and the curvature is its curvature. It needs an objective with a
``residual``.

Stochastic-gradient fits end with the parameters jittering around the mode
(by about one step, ``lr``), which can be many posterior standard deviations
when the data are informative. ``refine=k`` first takes up to ``k`` damped
Newton steps on the exact objective whose curvature is used, so the Gaussian
is centred on its mode. Use a larger ``n_noise`` here than for fitting:
with a small ensemble the fixed noise realisation itself shifts the mode.
"""

from __future__ import annotations

import warnings

import torch

from ..core import ParameterSet
from .fitter import _as_list, as_data_tensor
from .posterior import GaussianPosterior


def laplace(model, objective, data, *, window: int, names=None, stimulus=None,
            warmup: int | None = None, n_windows: int | None = None, seed: int = 0,
            prior_weight: float = 1.0, n_noise: int = 1, max_dim: int = 200,
            refine: int = 0, apply: bool = False, validate: bool = True,
            hessian: str = "auto", fd_step: float = 1e-2, starts: str = "fixed",
            resettle: int = 400, gn_debias: bool = True) -> GaussianPosterior:
    """Laplace approximation around the model's current parameter values.

    Parameters
    ----------
    model, objective
        As used for fitting; ``objective`` should be a likelihood.
    data : (C, T) array, Tensor or Timeseries
    window : int
        Samples per window (use the fitting window).
    names : list of str, optional
        Parameters to include (default: fitted parameters with a prior and
        at most 50 elements). Others are held fixed.
    n_windows : int, optional
        Use only the first ``n_windows`` windows (faster).
    prior_weight : float
        Multiplier of the log prior (1 = Bayesian posterior).
    n_noise : int
        Noise realisations per window, passed to the objective as an
        ensemble (as in :class:`Fitter`); at least the value used for fitting.
    refine : int
        Maximum number of damped Newton steps towards the mode before
        computing the curvature (0 = use the current values as they are).
    apply : bool
        Write the refined mode back into the model's parameters.
    validate : bool
        After refining, compare the objective at the refined and starting
        values on independent noise, and keep the starting values if the
        refined ones are worse (``info['refine_rejected']``).
    hessian : {'auto', 'gn', 'exact'}
        Curvature of the data term: Gauss-Newton (``'gn'``, needs
        ``objective.has_residual``) or the exact Hessian. ``'auto'``: ``'gn'``
        when available. The prior term always uses its exact Hessian.
    fd_step : float
        Central-difference step (raw space; a relative step for log-scaled
        parameters) for the Gauss-Newton Jacobian.
    starts : {'fixed', 'consistent'}
        ``'fixed'``: window start states held at those of the current values
        (truncated objective, as in fitting). ``'consistent'``: every
        evaluation re-settles and simulates the full recording (see above);
        recommended when parameters are weakly identified.
    resettle : int
        With ``starts='consistent'``: samples simulated at the evaluated
        values, from the warmed-up state, before the recording.
    gn_debias : bool
        Remove the noise bias of the Gauss-Newton matrix (see above). Needs
        ``n_noise > 1``.

    Returns
    -------
    GaussianPosterior
        ``info`` holds the Hessian eigenvalues and how many were not
        positive (a sign the current values are not a local optimum).
    """
    objective = objective.bind(model)
    if not objective.is_likelihood:
        warnings.warn(f"{type(objective).__name__} is not a likelihood; Laplace uncertainty "
                      "is not calibrated", stacklevel=2)
    if hessian == "auto":
        hessian = "gn" if objective.has_residual else "exact"
    if hessian not in ("gn", "exact"):
        raise ValueError("hessian must be 'auto', 'gn' or 'exact'")
    if hessian == "gn" and not objective.has_residual:
        raise ValueError(f"{type(objective).__name__} has no residual; use hessian='exact'")
    ps = model.params
    if names is None:
        names = [n for n in ps.fitted_names if ps[n].prior is not None and ps[n].raw.numel() <= 50]
    layout = ps.layout(names)
    u0 = ParameterSet.flatten({n: ps[n].raw.detach().unsqueeze(0) for n in names}, layout)[0]
    if u0.numel() > max_dim:
        raise ValueError(f"{u0.numel()} dimensions > max_dim={max_dim}; choose fewer names")
    dev = model.device
    rec = as_data_tensor(data, dev)
    stim = _as_list(stimulus)[0]
    nw = rec.shape[-1] // window if n_windows is None else min(n_windows, rec.shape[-1] // window)
    warmup = 100 * window if warmup is None else warmup

    def wgen(w, s=seed):
        return torch.Generator(device=dev).manual_seed(s * 100003 + w)

    def window_starts(u, s=seed):
        """Start state of every window when simulating at ``u`` (no gradients)."""
        gen = torch.Generator(device=dev).manual_seed(s)
        with torch.no_grad():
            vals0 = ps.values(ParameterSet.unflatten(u[None], layout))
            state = model.initial_state(n_noise, generator=gen)
            done = 0
            while done < warmup:
                w = min(window, warmup - done)
                _, state = model(state, w, None, vals0, gen)
                done += w
            out = []
            for w in range(nw):
                out.append(model.detach_state(state))
                sw = None if stim is None else stim[:, :, w * window:(w + 1) * window]
                _, state = model(state, window, sw, vals0, wgen(w, s))
        return out

    if starts not in ("fixed", "consistent"):
        raise ValueError("starts must be 'fixed' or 'consistent'")
    if starts == "consistent":
        if not objective.has_residual:
            raise ValueError(f"starts='consistent' needs an objective with a residual; "
                             f"{type(objective).__name__} has none")
        return _laplace_consistent(model, objective, ps, layout, u0, rec, stim, window, nw,
                                   warmup, resettle, seed, n_noise, prior_weight, refine,
                                   apply, validate, fd_step, gn_debias)
    starts = window_starts(u0)

    # The window start states are fixed, so the objective is a sum of
    # independent terms (prior + one per window); gradients and Hessians are
    # accumulated term by term, which keeps one window's graph in memory.
    def prior_term(u):
        return -prior_weight * ps.log_prior(ParameterSet.unflatten(u[None], layout)).sum()

    def simulate_window(u, w, s=seed, st=None):
        vals = ps.values(ParameterSet.unflatten(u[None], layout))
        sw = None if stim is None else stim[:, :, w * window:(w + 1) * window]
        out, _ = model((starts if st is None else st)[w], window, sw, vals, wgen(w, s))
        objective.set_window(w * window)
        return out, rec[:, w * window:(w + 1) * window]

    def window_residual(u, w):
        out, target = simulate_window(u, w)
        return objective.residual(objective.sim(out), target)  # (K, M), one row per member

    def window_term(u, w, s=seed, st=None):
        out, target = simulate_window(u, w, s, st)
        if n_noise > 1:
            ens = {k: v.unsqueeze(0) for k, v in out.items()}  # (1, K, C, T)
            return objective.forward_ensemble(ens, target).sum()
        return objective(out, target).sum()

    terms = [prior_term] + [lambda u, w=w: window_term(u, w) for w in range(nw)]
    eye = torch.eye(len(u0), dtype=u0.dtype, device=u0.device)

    def neg_log_post(u):
        return sum(f(u) for f in terms)

    def grad_and_hessian(u0):
        f, g, H = 0.0, torch.zeros_like(u0), torch.zeros(len(u0), len(u0), dtype=u0.dtype)
        H_gn = torch.zeros_like(H)
        for i, term in enumerate(terms):
            u = u0.clone().requires_grad_(True)
            ft = term(u)
            f += float(ft.detach())
            g += torch.autograd.grad(ft, u)[0]
            if hessian == "exact" or i == 0:  # terms[0] is the prior
                H += torch.autograd.functional.hessian(term, u0)
            else:  # Gauss-Newton: J^T J, J by forward-mode AD, one column per dimension
                with torch.no_grad():  # forward differences, same noise: no graph kept
                    Jk = torch.stack([(window_residual(u0 + fd_step * e, i - 1)
                                       - window_residual(u0 - fd_step * e, i - 1))
                                      / (2 * fd_step) for e in eye], -1)
                H_gn += _gn_matrix(Jk, gn_debias)
        H = H + _psd(H_gn)
        return f, g, 0.5 * (H + H.T)

    def held_out(u, s):
        """Objective at ``u`` with independent noise (seed ``s``), no gradients."""
        st = window_starts(u, s)
        with torch.no_grad():
            return float(prior_term(u)) + sum(float(window_term(u, w, s, st)) for w in range(nw))

    steps, u_start, rejected = [], u0.clone(), False
    for _ in range(refine):
        f0, g, H = grad_and_hessian(u0)
        ev, evec = torch.linalg.eigh(0.5 * (H + H.T))
        ev = ev.abs().clamp_min(max(float(ev.abs().max()) * 1e-6, 1e-8))  # saddle-free Newton
        step = -(evec @ ((evec.T @ g) / ev))
        step = step * min(1.0, _MAX_STEP / float(step.abs().max()))  # trust region
        t = 1.0
        with torch.no_grad():
            while t > 1e-3 and not float(neg_log_post(u0 + t * step)) < f0:
                t *= 0.5
        if t <= 1e-3:
            break
        u0 = (u0 + t * step).detach()
        steps.append(float((t * step).abs().max()))
        starts = window_starts(u0)
        if steps[-1] < 1e-5:
            break
    if steps and validate:
        # Accept the refined mode only if it is also better on independent noise:
        # with a fixed noise ensemble, Newton steps can fit that realisation
        # (the bias correction's -s^2/K term) along weakly identified directions.
        vs = seed + 7919
        if held_out(u0, vs) > held_out(u_start, vs):
            warnings.warn("refined mode is worse on independent noise; keeping the starting "
                          "values (increase n_noise to refine reliably)", stacklevel=2)
            u0, rejected = u_start, True
            starts = window_starts(u0)
    if apply and steps and not rejected:
        with torch.no_grad():
            ps.set_raw(ParameterSet.unflatten(u0[None], layout))

    _, _, H = grad_and_hessian(u0)
    evals, evecs = torch.linalg.eigh(H)
    n_bad = int((evals <= 0).sum())
    if n_bad:
        warnings.warn(f"{n_bad} non-positive Hessian eigenvalue(s): not at a local optimum or "
                      "parameters not identifiable; their variance is capped", stacklevel=2)
    floor = max(float(evals.abs().max()) * 1e-8, 1e-8)
    cov = evecs @ torch.diag(1.0 / evals.clamp_min(floor)) @ evecs.T
    L = torch.linalg.cholesky(0.5 * (cov + cov.T))
    return GaussianPosterior(ps, layout, u0, L,
                             info={"method": "laplace", "hessian_eigenvalues": evals.tolist(),
                                   "n_nonpositive_eigenvalues": n_bad, "n_windows": nw,
                                   "n_noise": n_noise, "refine_steps": steps,
                                   "refine_rejected": rejected, "hessian": hessian, "gn_debias": gn_debias,
                                   "starts": "fixed"})


_MAX_STEP = 0.5  # largest Newton step per raw coordinate (a factor e^0.5 for log parameters)


def _gn_matrix(Jk: Tensor, debias: bool) -> Tensor:
    """Gauss-Newton matrix from per-member Jacobians ``Jk`` (K, M, d) of the residual.

    The ensemble-mean Jacobian ``Jbar`` estimates the Jacobian of the mean
    trajectory plus a noise part (how each member's noise path moves with the
    parameters) whose contribution to ``Jbar^T Jbar`` is ``Cov(J_k) / K``, a
    positive bias. With ``debias`` it is subtracted, as the debiased ensemble
    loss does for the value; the result can then be indefinite.
    """
    K = Jk.shape[0]
    Jbar = Jk.mean(0)
    H = Jbar.T @ Jbar
    if debias and K > 1:
        A = torch.einsum("kmi,kmj->ij", Jk, Jk)
        S = (A - K * H) / (K - 1)
        H = H - S / K
    return H.cpu()


def _psd(H: Tensor) -> Tensor:
    """Nearest positive semi-definite matrix (negative eigenvalues set to 0).

    The expected Gauss-Newton matrix is PSD; negative eigenvalues of the
    debiased estimate are noise. Applied to the summed data term only.
    """
    ev, evec = torch.linalg.eigh(0.5 * (H + H.T))
    return (evec * ev.clamp_min(0)) @ evec.T


def _laplace_consistent(model, objective, ps, layout, u0, rec, stim, window, nw, warmup,
                        resettle, seed, n_noise, prior_weight, refine, apply, validate,
                        fd_step, gn_debias):
    """Laplace with consistent window starts: see :func:`laplace` (``starts='consistent'``)."""
    dev = model.device
    d = len(u0)
    eye = torch.eye(d, dtype=u0.dtype, device=u0.device)

    def values(u):
        return ps.values(ParameterSet.unflatten(u[None], layout))

    def prior_term(u):
        return -prior_weight * ps.log_prior(ParameterSet.unflatten(u[None], layout)).sum()

    def settle(u, s):
        """State after ``warmup`` samples at ``u``: the common starting point."""
        gen = torch.Generator(device=dev).manual_seed(s)
        with torch.no_grad():
            vals = values(u)
            state = model.initial_state(n_noise, generator=gen)
            done = 0
            while done < warmup:
                w = min(window, warmup - done)
                _, state = model(state, w, None, vals, gen)
                done += w
        return model.detach_state(state)

    base = {}

    def full_pass(u, s=seed):
        """Negative log posterior and whitened ensemble-mean residual at ``u``."""
        if s not in base:
            base[s] = settle(u0_ref, s)
        gen = torch.Generator(device=dev).manual_seed(s * 7 + 1)
        with torch.no_grad():
            vals = values(u)
            state = base[s]
            done = 0
            while done < resettle:
                w = min(window, resettle - done)
                _, state = model(state, w, None, vals, gen)
                done += w
            f, res = float(prior_term(u)), []
            for w in range(nw):
                sw = None if stim is None else stim[:, :, w * window:(w + 1) * window]
                out, state = model(state, window, sw, vals,
                                   torch.Generator(device=dev).manual_seed(s * 100003 + w))
                target = rec[:, w * window:(w + 1) * window]
                objective.set_window(w * window)
                if n_noise > 1:
                    f += float(objective.forward_ensemble(
                        {k: v.unsqueeze(0) for k, v in out.items()}, target).sum())
                else:
                    f += float(objective(out, target).sum())
                res.append(objective.residual(objective.sim(out), target))  # (K, M_w)
        return f, torch.cat(res, 1)

    def grad_and_hessian(u):
        f0, _ = full_pass(u)
        g = torch.zeros_like(u)
        cols = []
        for i in range(d):
            fp, rp = full_pass(u + fd_step * eye[i])
            fm, rm = full_pass(u - fd_step * eye[i])
            g[i] = (fp - fm) / (2 * fd_step)
            cols.append((rp - rm) / (2 * fd_step))
        H = _psd(_gn_matrix(torch.stack(cols, -1), gn_debias)) \
            + torch.autograd.functional.hessian(prior_term, u).cpu()
        return f0, g, 0.5 * (H + H.T)

    u0_ref = u0.clone()
    steps, u_start, rejected = [], u0.clone(), False
    for _ in range(refine):
        f0, g, H = grad_and_hessian(u0)
        ev, evec = torch.linalg.eigh(H)
        ev = ev.abs().clamp_min(max(float(ev.abs().max()) * 1e-6, 1e-8))
        step = -(evec @ ((evec.T @ g.cpu()) / ev)).to(u0)
        step = step * min(1.0, _MAX_STEP / float(step.abs().max()))  # trust region
        t = 1.0
        while t > 1e-3 and not full_pass(u0 + t * step)[0] < f0:
            t *= 0.5
        if t <= 1e-3:
            break
        u0 = (u0 + t * step).detach()
        steps.append(float((t * step).abs().max()))
        if steps[-1] < 1e-4:
            break
    if steps and validate:
        vs = seed + 7919
        if full_pass(u0, vs)[0] > full_pass(u_start, vs)[0]:
            warnings.warn("refined mode is worse on independent noise; keeping the starting "
                          "values (increase n_noise to refine reliably)", stacklevel=3)
            u0, rejected = u_start, True
    if apply and steps and not rejected:
        with torch.no_grad():
            ps.set_raw(ParameterSet.unflatten(u0[None], layout))

    _, _, H = grad_and_hessian(u0)
    evals, evecs = torch.linalg.eigh(H)
    n_bad = int((evals <= 0).sum())
    if n_bad:
        warnings.warn(f"{n_bad} non-positive curvature eigenvalue(s): parameters not "
                      "identifiable; their variance is capped", stacklevel=3)
    floor = max(float(evals.abs().max()) * 1e-8, 1e-8)
    cov = evecs @ torch.diag(1.0 / evals.clamp_min(floor)) @ evecs.T
    L = torch.linalg.cholesky(0.5 * (cov + cov.T))
    return GaussianPosterior(ps, layout, u0, L,
                             info={"method": "laplace", "hessian_eigenvalues": evals.tolist(),
                                   "n_nonpositive_eigenvalues": n_bad, "n_windows": nw,
                                   "n_noise": n_noise, "refine_steps": steps,
                                   "refine_rejected": rejected, "hessian": "gn", "gn_debias": gn_debias,
                                   "starts": "consistent", "resettle": resettle})
