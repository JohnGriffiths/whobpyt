"""Power spectra (differentiable)."""

from __future__ import annotations

import numpy as np
import torch


def psd(x, fs: float, nperseg: int | None = None, overlap: float = 0.5,
        fmin: float = 0.0, fmax: float | None = None):
    """Welch power spectral density with a Hann window.

    Parameters
    ----------
    x : array or Tensor, shape (..., T)
    fs : float
        Sampling rate (Hz).
    nperseg : int, optional
        Segment length (default ``min(T, 256)``).

    Returns
    -------
    freqs : Tensor, shape (F,)
    power : Tensor, shape (..., F)
    """
    x = x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=torch.float32)
    T = x.shape[-1]
    nperseg = min(T, nperseg or 256)
    step = max(1, int(nperseg * (1 - overlap)))
    win = torch.hann_window(nperseg, periodic=False, device=x.device, dtype=x.dtype)
    segs = x.unfold(-1, nperseg, step)  # (..., S, nperseg)
    segs = segs - segs.mean(-1, keepdim=True)
    spec = torch.fft.rfft(segs * win, dim=-1)
    power = (spec.real ** 2 + spec.imag ** 2).mean(-2) / (fs * (win ** 2).sum())
    power = power.clone()
    power[..., 1:] *= 2  # one-sided
    freqs = torch.fft.rfftfreq(nperseg, d=1 / fs).to(x.device)
    keep = freqs >= fmin
    if fmax is not None:
        keep &= freqs <= fmax
    return freqs[keep], power[..., keep]
