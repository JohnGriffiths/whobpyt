"""Goodness of fit of a simulated evoked response to a recorded one."""
from __future__ import annotations

import numpy as np
import torch

__all__ = ["evoked_fit_statistics"]


def _corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x - x.mean(), y - y.mean()
    d = float(x.norm() * y.norm())
    return float((x * y).sum()) / d if d > 0 else float("nan")


def evoked_fit_statistics(sim_trials, target, *, whitener=None, samples=None) -> dict:
    """Agreement between simulated trials and a (trial-averaged) recording.

    Parameters
    ----------
    sim_trials : array or Tensor, shape (K, C, T)
        K simulated trials (e.g. ``Simulator.run(batch=K)["eeg"]``); their
        mean is the model's evoked response.
    target : array or Tensor, shape (C, T)
        The recorded evoked response, on the same scale and time base.
    whitener : NoiseWhitener, optional
        If given, also report ``R2_whitened``: the fraction of the whitened
        target's energy explained, i.e. the fit as the likelihood sees it.
        Whitening amplifies the model's own trial-to-trial noise, which
        would bias this down; its expectation (ensemble variance / K) is
        subtracted, as in the debiased objective.
    samples : slice, optional
        Samples to score (e.g. ``slice(onset, None)`` to skip the baseline).
        The whitener always sees the full series, then is cropped.

    Returns
    -------
    dict
        ``r`` (all channels and samples), ``r_channel`` (median per-channel
        correlation), ``r_gfp`` (global field power), ``R2`` (1 - SSE/SS of
        the target), ``R2_whitened`` (if ``whitener``), ``scale`` (least
        squares gain of the model response onto the target; 1 is ideal).
    """
    x = torch.as_tensor(np.asarray(sim_trials) if not torch.is_tensor(sim_trials) else sim_trials)
    y = torch.as_tensor(np.asarray(target) if not torch.is_tensor(target) else target)
    x, y = x.detach().double().cpu(), y.detach().double().cpu()
    if x.dim() != 3 or y.dim() != 2 or x.shape[1:] != y.shape:
        raise ValueError(f"expected sim_trials (K, C, T) and target (C, T); got "
                         f"{tuple(x.shape)} and {tuple(y.shape)}")
    sl = samples if samples is not None else slice(None)
    m, e = x.mean(0)[:, sl], y[:, sl]
    gfp_m, gfp_e = m.std(0), e.std(0)
    out = {
        "r": _corr(m, e),
        "r_channel": float(np.nanmedian([_corr(a, b) for a, b in zip(m, e)])),
        "r_gfp": _corr(gfp_m, gfp_e),
        "R2": 1.0 - float(((e - m) ** 2).sum() / (e ** 2).sum()),
        "scale": float((m * e).sum() / (m * m).sum()) if float((m * m).sum()) > 0 else float("nan"),
    }
    if whitener is not None:
        with torch.no_grad():
            dt = next(whitener.buffers()).dtype if list(whitener.buffers()) else torch.float32
            ws = whitener(x.to(dt), t0=0).double()
            we = whitener(y.to(dt), t0=0).double()
        p = y.shape[-1] - we.shape[-1]  # samples consumed by the AR filter
        if samples is not None:
            start, stop, _ = sl.indices(y.shape[-1])
            wsl = slice(max(start - p, 0), max(stop - p, 0))
        else:
            wsl = slice(None)
        K = x.shape[0]
        sq = (ws.mean(0) - we) ** 2
        if K > 1:
            sq = sq - ws.var(0) / K
        out["R2_whitened"] = 1.0 - float(sq[:, wsl].sum() / we[:, wsl].pow(2).sum())
    return out
