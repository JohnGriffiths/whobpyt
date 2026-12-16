"""Gradient-based fitting by windowed truncated back-propagation through time.

This keeps the legacy WhoBPyT scheme: the recording is cut into windows; for
each window the model is simulated from the (detached) state reached at the
end of the previous window, a loss is computed, and the optimiser takes one
step. What is new:

* **Proper MAP objective.** Each window's loss is
  ``data_weight * objective + prior_weight * (-log prior)`` where the log
  prior is computed in unconstrained space with the Jacobian correction.
  With ``prior_weight='auto'`` the prior is spread over the windows of an
  epoch, so one epoch minimises ``sum(window losses) - log prior`` - the
  negative log posterior.
* **Multi-start in one batch.** ``n_starts`` parameter sets are optimised
  simultaneously as a batch (independent Adam states, per-start gradient
  clipping, non-finite losses masked per start); the best is kept.
* **Common random numbers** (``fixed_noise=True``): each window reuses the
  same noise in every epoch, which lowers gradient variance.
* **Noise ensembles** (``n_noise=K``): each parameter set is simulated with
  K independent noise realisations whose outputs are averaged before the
  objective - the right comparison for trial-averaged (evoked) data, and a
  large reduction in gradient noise.
* Per-parameter learning rates, schedulers, early stopping, callbacks, and a
  JSON-serialisable :class:`FitResult`.

See :class:`whobpyt.inference.VariationalFitter` for posterior inference with
the same loop.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from ..analysis import fc, fc_similarity

Tensor = torch.Tensor


# ----------------------------------------------------------------------------
# data helpers
# ----------------------------------------------------------------------------
def as_data_tensor(x, device=None) -> Tensor:
    """Timeseries / ndarray / Tensor -> float32 tensor ``(C, T)``."""
    if hasattr(x, "data") and hasattr(x, "step_size"):  # legacy Timeseries
        x = x.data
    t = x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x))
    return t.to(dtype=torch.float32, device=device)


def _as_list(x, n=None):
    if x is None:
        return [None] * (n or 1)
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x] * (n or 1)


# ----------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------
@dataclass
class FitResult:
    """Outcome of :meth:`Fitter.fit`.

    Attributes
    ----------
    history : dict
        Per-epoch lists: ``loss``, ``data_loss``, ``neg_log_prior`` (each
        ``(n_starts,)``), ``fc_r`` (FC similarity of the epoch's simulation
        to the data, per start), ``lr``, ``time`` and ``params`` (name ->
        list of per-start values; arrays with > 100 elements are stored as
        their mean).
    best_start : int
        Index of the start written back into the model.
    final_raw : dict of Tensor
        Final raw values, ``(n_starts, *shape)``.
    """

    history: dict
    best_start: int
    final_raw: dict
    names: list
    info: dict = field(default_factory=dict)

    @property
    def loss(self) -> np.ndarray:
        """Per-epoch loss of the best start."""
        return np.array([l[self.best_start] for l in self.history["loss"]])

    def summary(self) -> dict:
        """JSON-friendly overview: final losses and best-start parameter values."""
        last = {k: v[-1] for k, v in self.history["params"].items()}
        best = {k: (np.asarray(v)[self.best_start].tolist()) for k, v in last.items()}
        return {"epochs": len(self.history["loss"]), "best_start": self.best_start,
                "final_loss_per_start": np.asarray(self.history["loss"][-1]).tolist(),
                "final_fc_r_per_start": np.asarray(self.history["fc_r"][-1]).tolist()
                if self.history["fc_r"] else None,
                "best_params": best, **self.info}

    def save(self, path) -> Path:
        path = Path(path).with_suffix(".json")
        with open(path, "w") as f:
            json.dump({"summary": self.summary(), "history": self.history}, f,
                      default=lambda o: np.asarray(o).tolist())
        return path


# ----------------------------------------------------------------------------
# callbacks
# ----------------------------------------------------------------------------
class EarlyStopping:
    """Stop when the best start's epoch loss hasn't improved by ``min_delta`` for ``patience`` epochs."""

    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.wait = math.inf, 0

    def __call__(self, fitter, epoch: int, logs: dict) -> bool:
        cur = float(np.nanmin(logs["loss"]))
        if cur < self.best - self.min_delta:
            self.best, self.wait = cur, 0
        else:
            self.wait += 1
        return self.wait >= self.patience


# ----------------------------------------------------------------------------
# fitter
# ----------------------------------------------------------------------------
class Fitter:
    """Maximum a posteriori (or plain loss-minimising) fitting.

    Parameters
    ----------
    model : NeuralMassModel
        Parameters with ``fit=True`` are optimised.
    objective : Objective
        Data-fit term, see :mod:`whobpyt.inference.objectives`.
    lr : float
        Learning rate. Adam's step is roughly ``lr`` per update in raw units,
        so for ``Positive(transform='exp')`` parameters it is a *relative*
        step (0.01 = 1%). The default 0.01 was the most reliable setting in
        the recovery benchmarks (``benchmarks/``); 0.05 (the legacy value)
        oscillated or diverged with noisy gradients. Parameters in their
        natural units need lr scaled to their magnitude (``lr_overrides``).
    lr_overrides : dict, optional
        Per-parameter learning rates, e.g. ``{'w_p2p': 0.01}``.
    optimizer : {'adam', 'adamw', 'sgd'} or callable
        A callable receives the parameter groups and returns an optimizer.
    scheduler : {None, 'cosine', 'onecycle'} or callable
        A callable receives ``(optimizer, total_steps)``.
    grad_clip : float, optional
        Clip each start's gradient norm to this value.
    prior_weight : float or 'auto'
        Weight of ``-log prior`` in each window's loss. ``'auto'`` =
        ``1 / windows per epoch`` (MAP). Use ``0`` to ignore priors and
        ``1`` to mimic the legacy objective, which added the full prior
        penalty every window.
    data_weight : float
        Weight of the objective.
    n_starts : int
        Number of parameter sets optimised in parallel.
    init : {'current', 'prior'}
        How starts other than the first are initialised: from prior draws
        (falling back to jitter for parameters without a prior), or the
        current value plus ``init_jitter`` noise in raw space.
    init_jitter : float
        Raw-space noise s.d. for ``init='current'`` (and the fallback).
    fixed_noise : bool
        Reuse the same noise for each window in every epoch.
    n_noise : int
        Noise realisations per parameter set. The objective sees the whole
        ensemble (``Objective.forward_ensemble``): by default it compares the
        ensemble mean with the target, and squared-error objectives remove
        the bias added by the simulation noise. Use for trial-averaged
        targets. Batch size = n_starts * n_noise.
    callbacks : list of callable
        ``cb(fitter, epoch, logs) -> bool``; return True to stop.
    """

    def __init__(self, model, objective, *, lr: float = 0.01, lr_overrides: dict | None = None,
                 optimizer="adam", scheduler=None, grad_clip: float | None = None,
                 prior_weight="auto", data_weight: float = 1.0, n_starts: int = 1,
                 init: str = "prior", init_jitter: float = 0.1, fixed_noise: bool = False,
                 n_noise: int = 1, callbacks: Sequence[Callable] = ()):
        self.model = model
        self.objective = objective.bind(model)
        self.lr = lr
        self.lr_overrides = dict(lr_overrides or {})
        self.optimizer_spec = optimizer
        self.scheduler_spec = scheduler
        self.grad_clip = grad_clip
        self.prior_weight = prior_weight
        self.data_weight = data_weight
        self.n_starts = int(n_starts)
        self.init = init
        self.init_jitter = init_jitter
        self.fixed_noise = fixed_noise
        self.n_noise = int(n_noise)
        self.callbacks = list(callbacks)
        self.names = model.params.fitted_names
        unknown = set(self.lr_overrides) - set(self.names)
        if unknown:
            raise ValueError(f"lr_overrides for parameters that are not fitted: {sorted(unknown)}")
        self.state = None
        self.result: FitResult | None = None

    # -- hooks (overridden by VariationalFitter) ------------------------------
    def _setup(self) -> tuple[list[dict], int]:
        """Create optimisation variables. Returns (param groups, batch size)."""
        ps = self.model.params
        B = self.n_starts
        self.raw = {}
        for i, n in enumerate(self.names):
            p = ps[n]
            r0 = p.raw.detach()
            starts = [r0]
            gen = torch.Generator(device=r0.device).manual_seed(1000 + i)
            for _ in range(1, B):
                if self.init == "prior" and p.prior is not None:
                    starts.append(p.sample_raw(1)[0])
                else:
                    starts.append(r0 + self.init_jitter * torch.randn(r0.shape, generator=gen,
                                                                      device=r0.device))
            self.raw[n] = torch.nn.Parameter(torch.stack(starts))
        groups = [{"params": [self.raw[n]], "lr": self.lr_overrides.get(n, self.lr), "name": n}
                  for n in self.names]
        return groups, B

    def _draw(self) -> tuple[dict[str, Tensor], Tensor]:
        """Raw values for this window and the per-batch ``-log prior`` term."""
        return self.raw, -self.model.params.log_prior(self.raw)

    def _new_recording(self) -> None:
        """Called before the (re)warm-up of each recording in every epoch."""

    def _reduce(self, loss_b: Tensor) -> Tensor:
        return loss_b.sum()  # starts are independent

    def _snapshot(self) -> dict[str, Tensor]:
        """Current per-batch raw values, for history."""
        return {n: r.detach() for n, r in self.raw.items()}

    def _finalize(self, history, best) -> FitResult:
        final = {n: r.detach().clone() for n, r in self.raw.items()}
        self.model.params.set_raw({n: r[best] for n, r in final.items()})
        return FitResult(history, best, final, self.names,
                         info={"n_starts": self.n_starts, "method": "map"})

    # -- optimiser helpers ----------------------------------------------------
    def _make_optimizer(self, groups):
        obj_params = [p for p in self.objective.parameters() if p.requires_grad]
        if obj_params:
            groups = groups + [{"params": obj_params, "lr": self.lr, "name": "objective"}]
        spec = self.optimizer_spec
        if callable(spec):
            return spec(groups)
        if spec == "adam":
            return torch.optim.Adam(groups, eps=1e-7)
        if spec == "adamw":
            return torch.optim.AdamW(groups, eps=1e-7)
        if spec == "sgd":
            return torch.optim.SGD(groups, momentum=0.9)
        raise ValueError(f"unknown optimizer {spec!r}")

    def _make_scheduler(self, opt, total):
        spec = self.scheduler_spec
        if spec is None:
            return None
        if callable(spec):
            return spec(opt, total)
        if spec == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
        if spec == "onecycle":
            return torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=total,
                anneal_strategy="cos")
        raise ValueError(f"unknown scheduler {spec!r}")

    def _clip_and_mask(self, bad: Tensor):
        """Per-start gradient clipping; zero gradients of starts with non-finite loss."""
        tensors = [r for r in self._batched_tensors() if r.grad is not None]
        if not tensors:
            return
        B = tensors[0].shape[0]
        for r in tensors:
            r.grad[torch.isnan(r.grad) | torch.isinf(r.grad)] = 0
        if bad.any():
            for r in tensors:
                r.grad[bad] = 0
        if self.grad_clip is not None:
            sq = sum((r.grad.reshape(B, -1) ** 2).sum(-1) for r in tensors)
            scale = (self.grad_clip / (sq.sqrt() + 1e-12)).clamp(max=1.0)
            for r in tensors:
                r.grad.mul_(scale.reshape(B, *[1] * (r.dim() - 1)))

    def _batched_tensors(self):
        return list(self.raw.values())

    def _values(self, raw):
        """Model values; each parameter set repeated ``n_noise`` times."""
        vals = self.model.params.values(raw)
        if self.n_noise > 1:
            # batch-1 tensors broadcast over the B*K simulations; others are repeated
            vals = {k: v.repeat_interleave(self.n_noise, 0) if k in raw and v.shape[0] > 1 else v
                    for k, v in vals.items()}
        return vals

    def _ensemble(self, out):
        """Group outputs by noise ensemble: (B*K, ...) -> (B, K, ...)."""
        K = self.n_noise
        return {k: v.reshape(v.shape[0] // K, K, *v.shape[1:]) for k, v in out.items()}

    # -- main loop --------------------------------------------------------------
    def fit(self, data, *, epochs: int, window: int, stimulus=None, warmup: int | None = None,
            rewarmup: int = 0, seed: int | None = 0, verbose: bool = True,
            keep_best: bool = False) -> FitResult:
        """Fit to one or more recordings.

        Parameters
        ----------
        data : array, Tensor or Timeseries ``(C, T)``, or a list of them
            Target recordings. Trailing samples that don't fill a window are
            ignored.
        epochs : int
            Passes through all recordings.
        window : int
            Samples per window (one optimiser step per window). Legacy
            ``TPperWindow``.
        stimulus : Tensor or list, optional
            ``(1, N, T, steps_per_sample)`` per recording (see
            :mod:`whobpyt.simulate.stimuli`).
        warmup : int, optional
            Samples simulated without gradients before the first window
            (default ``100 * window``, as in the legacy code).
        rewarmup : int
            Warm-up samples before each recording after the first.
        seed : int, optional
            Seeds initial conditions and noise.
        keep_best : bool
            Return, for each start, the parameters after the epoch with the
            lowest loss instead of the last epoch. A guard for long or
            high-learning-rate fits that can wander into unstable regimes;
            ``history`` still records every epoch, and ``info['best_epoch']``
            gives the epoch kept per start. With noisy losses the selected
            epoch is slightly optimistic, so leave it off for benchmarks of
            the final iterate. Applies to the model parameters of a MAP fit
            (not to learnable objective parameters, and a no-op for
            :class:`VariationalFitter`).
        """
        dev = self.model.device
        recs = [as_data_tensor(d, dev) for d in (data if isinstance(data, (list, tuple)) else [data])]
        stims = _as_list(stimulus, len(recs))
        n_win = [r.shape[-1] // window for r in recs]
        if min(n_win) < 1:
            raise ValueError("every recording must contain at least one window")
        win_per_epoch = sum(n_win)
        pw = 1.0 / win_per_epoch if self.prior_weight == "auto" else float(self.prior_weight)
        warmup = 100 * window if warmup is None else warmup

        groups, B = self._setup()
        opt = self._make_optimizer(groups)
        sched = self._make_scheduler(opt, epochs * win_per_epoch)
        gen = torch.Generator(device=dev).manual_seed(seed if seed is not None else 0)
        m = self.model
        state = m.initial_state(B * self.n_noise, generator=gen)

        def run_warmup(state, n):
            with torch.no_grad():
                raw, _ = self._draw()
                vals = self._values(raw)
                done = 0
                while done < n:
                    w = min(window, n - done)
                    _, state = m(state, w, None, vals, gen)
                    done += w
            return m.detach_state(state)

        history = {"loss": [], "data_loss": [], "neg_log_prior": [], "fc_r": [], "lr": [],
                   "time": [], "params": {n: [] for n in self.names}, "window_loss": []}
        best_hist = np.full(B, np.inf)
        kept_loss, kept_epoch, kept = np.full(B, np.inf), np.full(B, -1), None
        t0 = time.time()
        for epoch in range(epochs):
            ep_loss, ep_data, ep_prior = [], [], []
            fc_rs = []
            for ri, (rec, stim) in enumerate(zip(recs, stims)):
                self._new_recording()
                wu = warmup if (epoch == 0 and ri == 0) else rewarmup
                if wu:
                    state = run_warmup(state, wu)
                sims = []
                for w in range(n_win[ri]):
                    sl = slice(w * window, (w + 1) * window)
                    stim_w = None if stim is None else stim[:, :, sl]
                    wgen = gen
                    if self.fixed_noise:
                        wgen = torch.Generator(device=dev).manual_seed(
                            (seed or 0) * 100003 + ri * 10007 + w)
                    opt.zero_grad(set_to_none=True)
                    self.objective.set_window(w * window)
                    raw, nlp = self._draw()
                    vals = self._values(raw)
                    out, state = m(state, window, stim_w, vals, wgen)
                    if self.n_noise > 1:
                        ens = self._ensemble(out)
                        dl = self.objective.forward_ensemble(ens, rec[:, sl])
                        out = {k: v.mean(1) for k, v in ens.items()}
                    else:
                        dl = self.objective(out, rec[:, sl])
                    obj_nlp = -self.objective.params.log_prior().sum() if len(
                        self.objective.params.fitted_names) else 0.0
                    loss_b = self.data_weight * dl + pw * nlp
                    bad = ~torch.isfinite(loss_b.detach())
                    total = self._reduce(torch.where(bad, torch.zeros_like(loss_b), loss_b)) \
                        + pw * obj_nlp
                    total.backward()
                    self._clip_and_mask(bad)
                    opt.step()
                    if sched is not None:
                        sched.step()
                    state = m.detach_state(state)
                    ep_loss.append(loss_b.detach().cpu().numpy())
                    ep_data.append(dl.detach().cpu().numpy())
                    ep_prior.append(np.broadcast_to(nlp.detach().cpu().numpy(), dl.shape))
                    sims.append(out[self.objective.key if self.objective.key in out
                                    else m.output_names[0]].detach())
                if rec.shape[0] > 2:
                    sim_all = torch.cat(sims, -1)
                    emp = rec[:, : sim_all.shape[-1]]
                    with torch.no_grad():
                        fc_rs.append(fc_similarity(fc(sim_all), fc(emp)).cpu().numpy())

            L = np.mean(ep_loss, 0)
            history["loss"].append(L.tolist())
            history["data_loss"].append(np.mean(ep_data, 0).tolist())
            history["neg_log_prior"].append(np.mean(ep_prior, 0).tolist())
            history["window_loss"].append(np.asarray(ep_loss).mean(-1).tolist())
            history["fc_r"].append(np.mean(fc_rs, 0).tolist() if fc_rs else [])
            history["lr"].append(opt.param_groups[0]["lr"])
            history["time"].append(time.time() - t0)
            snap = self._snapshot()
            for n in self.names:
                v = m.params[n].value(snap[n]).detach().cpu().numpy()
                v = v if v[0].size <= 100 else v.reshape(v.shape[0], -1).mean(-1)
                history["params"][n].append(v.tolist())
            best_hist = np.where(np.isfinite(L), L, np.inf)
            if keep_best:
                better = best_hist < kept_loss
                if better.any():
                    with torch.no_grad():
                        cur = [t.detach().clone() for t in self._batched_tensors()]
                        if kept is None:
                            kept = cur
                        else:
                            for k_t, c_t in zip(kept, cur):
                                idx = torch.as_tensor(better, device=c_t.device)
                                k_t[idx] = c_t[idx]
                    kept_loss = np.where(better, best_hist, kept_loss)
                    kept_epoch = np.where(better, epoch, kept_epoch)
            if verbose:
                b = int(np.argmin(best_hist))
                fcr = f"  fc_r {history['fc_r'][-1][b]:.3f}" if fc_rs else ""
                print(f"epoch {epoch + 1}/{epochs}  loss {L[b]:.4f} (best of {len(L)})"
                      f"  data {history['data_loss'][-1][b]:.4f}{fcr}")
            logs = {"loss": L, "epoch": epoch}
            if any(bool(cb(self, epoch, logs)) for cb in self.callbacks):
                if verbose:
                    print("stopped by callback")
                break

        self.state = state
        if keep_best and kept is not None:
            with torch.no_grad():
                for t, k_t in zip(self._batched_tensors(), kept):
                    t.copy_(k_t)
            best_hist = kept_loss
        best = int(np.argmin(best_hist))
        self.result = self._finalize(history, best)
        if keep_best:
            self.result.info["best_epoch"] = kept_epoch.tolist()
        return self.result
