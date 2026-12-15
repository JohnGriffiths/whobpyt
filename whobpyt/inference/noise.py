"""Noise models for time-series likelihoods.

The residual between a simulated and a recorded evoked response is not white
noise: trial-to-trial variability in M/EEG (and in a noisy neural mass model)
is ongoing, oscillatory activity, strongly correlated in time and, after
the lead field, across channels. An i.i.d. Gaussian likelihood treats
every sample as independent evidence. Its posteriors are then far too narrow
and it over-weights slow, high-amplitude fluctuations.

:class:`NoiseWhitener` is a fixed linear map, estimated from a *noise
reference*, that turns that noise into approximately white, unit-variance
noise:

1. Projection onto the principal components of the noise with non-zero
   variance (average-referenced EEG is rank-deficient; the null direction
   must be removed *before* filtering, or per-channel filters would leak
   numerical noise into it and whitening would amplify it).
2. Autoregressive filter of order ``p`` (least squares) per component, which
   removes the temporal correlation (the spectral shape of the noise).
3. Spatial whitening of the AR innovations, ``Sigma^{-1/2}``.

The noise reference is ideally single trials of the data
(:meth:`NoiseWhitener.from_trials`); otherwise trials simulated from the
model at a parameter guess (:meth:`NoiseWhitener.from_model`).
:class:`~whobpyt.inference.objectives.GaussianTimeSeries` takes it via
``whiten=``. The map is linear, so the ensemble bias correction still
applies. Whitened single-trial noise has unit variance, so for an average of
``n`` trials the fitted ``sigma`` should come out near ``1/sqrt(n)``.
"""

from __future__ import annotations

import numpy as np
import torch

Tensor = torch.Tensor


def _ar_least_squares(x: np.ndarray, order: int) -> np.ndarray:
    """AR coefficients of one component from deviations ``x`` (n_trials, T).

    Ordinary least squares on lagged values within each trial. (Yule-Walker
    is badly biased for smooth, finely sampled signals, whose lag
    autocorrelations are close to 1: it left lag-1 residual correlation of
    0.86 on Jansen-Rit EEG noise.)
    """
    T = x.shape[-1]
    X = np.stack([x[:, order - 1 - k: T - 1 - k] for k in range(order)], -1).reshape(-1, order)
    y = x[:, order:].reshape(-1)
    XtX = X.T @ X
    XtX += 1e-8 * np.trace(XtX) / order * np.eye(order)
    return np.linalg.solve(XtX, X.T @ y)


class NoiseWhitener(torch.nn.Module):
    """Linear whitening of residual noise: projection, AR(p) in time, scale, spatial.

    Parameters
    ----------
    project : array (R, C)
        Projection onto the R non-null noise components.
    ar : array (R, p)
        AR coefficients per component: ``e_t = x_t - sum_k ar[k] x_{t-1-k}``.
    spatial : array (R, R)
        Whitening of the (scaled) AR innovations.
    scale : array (R, T_ref), optional
        Time-varying s.d. of the innovations over the reference recording
        (evoked responses are not stationary: variability changes after a
        stimulus). Applied only when the absolute start sample of the data is
        known (``forward(x, t0=...)``; fitters pass it via
        :meth:`Objective.set_window`).

    Calling it maps ``(..., C, T)`` to ``(..., R, T - p)``.
    """

    def __init__(self, project, ar, spatial, scale=None):
        super().__init__()
        self.register_buffer("project", torch.as_tensor(np.asarray(project), dtype=torch.float32))
        self.register_buffer("ar", torch.as_tensor(np.asarray(ar), dtype=torch.float32))
        self.register_buffer("spatial", torch.as_tensor(np.asarray(spatial), dtype=torch.float32))
        self.register_buffer("scale", None if scale is None
                             else torch.as_tensor(np.asarray(scale), dtype=torch.float32))

    @property
    def order(self) -> int:
        return self.ar.shape[1]

    @classmethod
    def from_trials(cls, trials, order: int = 10, rank_tol: float = 1e-6,
                    time_varying: bool = True, smooth: int = 25) -> "NoiseWhitener":
        """Estimate from single trials ``(n_trials, C, T)`` (the mean is removed).

        Use trials of the recording if available, or model simulations
        (:meth:`from_model`). Needs enough data: at least ``order`` samples
        per trial and, for the spatial part, many more samples than channels.
        ``time_varying`` estimates the innovation s.d. per component and
        sample (moving average over ``smooth`` samples; needs tens of trials).
        """
        x = np.asarray(trials, dtype=np.float64)
        if x.ndim != 3 or x.shape[0] < 2:
            raise ValueError("trials must be (n_trials >= 2, C, T)")
        dev = x - x.mean(0, keepdims=True)
        C, T = x.shape[1], x.shape[2]
        flat = dev.transpose(1, 0, 2).reshape(C, -1)
        evals, evecs = np.linalg.eigh(flat @ flat.T / flat.shape[1])
        keep = evals > rank_tol * evals.max()
        project = (evecs[:, keep] / np.sqrt(evals[keep])).T       # (R, C), unit variance
        z = np.einsum("rc,nct->nrt", project, dev)
        R = project.shape[0]
        ar = np.stack([_ar_least_squares(z[:, r], order) for r in range(R)])
        e = cls(project, ar, np.eye(R))._ar_filter(
            torch.as_tensor(z, dtype=torch.float32)).double().numpy()   # (n, R, T - p)
        scale = None
        if time_varying:
            v = (e ** 2).mean(0)                                         # (R, T - p)
            k = np.ones(smooth) / smooth
            pad = np.pad(v, ((0, 0), (smooth // 2, smooth - 1 - smooth // 2)), mode="edge")
            sd = np.sqrt(np.stack([np.convolve(row, k, mode="valid") for row in pad]))
            scale = np.concatenate([np.repeat(sd[:, :1], order, 1), sd], 1)  # (R, T)
            e = e / sd
        e = e.transpose(1, 0, 2).reshape(R, -1)
        ev, evec = np.linalg.eigh(e @ e.T / e.shape[1])
        spatial = (evec / np.sqrt(ev)) @ evec.T                    # symmetric Sigma^{-1/2}
        return cls(project, ar, spatial, scale)

    @classmethod
    def from_model(cls, model, n_samples: int, *, key: str | None = None, stimulus=None,
                   n_trials: int = 64, warmup: int = 1000, seed: int = 0, values=None,
                   order: int = 10, time_varying: bool = True) -> "NoiseWhitener":
        """Estimate from ``n_trials`` simulated trials of ``model`` (no gradients).

        Simulate the same samples as the data (same stimulus timing), so the
        time-varying scale lines up with the recording.
        """
        from ..simulate import Simulator
        key = key or model.output_names[0]
        res = Simulator(model).run(n_samples=n_samples, stimulus=stimulus, warmup=warmup,
                                   seed=seed, batch=n_trials, values=values, record=[key])
        return cls.from_trials(res[key], order=order, time_varying=time_varying)

    def _ar_filter(self, x: Tensor) -> Tensor:
        p = self.order
        T = x.shape[-1]
        if T <= p:
            raise ValueError(f"window of {T} samples is too short for AR order {p}")
        out = x[..., p:]
        for k in range(p):
            out = out - self.ar[:, k, None] * x[..., p - 1 - k: T - 1 - k]
        return out

    def forward(self, x: Tensor, t0: int | None = None) -> Tensor:
        """``(..., C, T)`` -> ``(..., R, T - p)``.

        ``t0``: absolute sample index of ``x[..., 0]`` in the recording, needed
        for the time-varying scale (ignored if there is none).
        """
        e = self._ar_filter(torch.einsum("rc,...ct->...rt", self.project, x))
        if self.scale is not None:
            p, T = self.order, x.shape[-1]
            if t0 is None:  # position unknown: average scale
                e = e / self.scale.pow(2).mean(-1, keepdim=True).sqrt()
            elif t0 + T > self.scale.shape[-1]:
                raise ValueError(f"samples {t0}..{t0 + T} exceed the whitener's reference "
                                 f"length {self.scale.shape[-1]}")
            else:
                e = e / self.scale[:, t0 + p: t0 + T]
        return torch.einsum("qr,...rt->...qt", self.spatial, e)
