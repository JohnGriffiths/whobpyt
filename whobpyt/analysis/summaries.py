"""Scale-free summary statistics of resting-state BOLD, for simulation-based
inference (NPE) and synthetic likelihoods.

All functions take signals ``x`` of shape (B, N, T) (regions x samples, as
model outputs) and are differentiable. SC-relative statistics use the
connectome the analyst has (e.g. a group template), not the subject's.
"""

from __future__ import annotations

import numpy as np
import torch

#: Names of the columns of :func:`bold_summaries`.
BOLD_SUMMARY_NAMES = ("AC1", "AC2", "AC3", "AC4", "AC5", "sd(AC1)", "r(AC1, SC strength)",
                      "mean FC", "sd FC", "r(FC, SC)", "r(FC strength, SC strength)",
                      "FC eig1 fraction")


def _corr(a, b):
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / torch.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def _zscore(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True, unbiased=False)


def _autocorr(z, lags):
    """Per-region autocorrelation of z-scored signals, (B, len(lags), N)."""
    return torch.stack([(z[..., k:] * z[..., :-k]).mean(-1) for k in lags], -2)


def bold_summaries(x: torch.Tensor, sc) -> torch.Tensor:
    """12 global statistics, (B, N, T) -> (B, 12); see ``BOLD_SUMMARY_NAMES``.

    Region-mean autocorrelation at lags 1-5, its spread over regions, its
    correlation with SC node strength; mean and s.d. of FC (lower
    triangle), r(FC, SC), r(FC strength, SC strength), and the fraction of
    FC captured by its first eigenvalue.
    """
    x = torch.as_tensor(x, dtype=torch.float32)
    sc = torch.as_tensor(sc, dtype=x.dtype, device=x.device)
    N, T = x.shape[-2:]
    z = _zscore(x)
    ac = _autocorr(z, range(1, 6))
    fc = z @ z.transpose(-1, -2) / T
    low = torch.tril(torch.ones(N, N, dtype=torch.bool, device=x.device), -1)
    fcl, scl, strength = fc[..., low], sc[low], sc.sum(-1)
    fc_strength = fc.sum(-1) - 1.0
    eig1 = torch.linalg.eigvalsh(fc)[..., -1] / N
    ac1 = ac[..., 0, :]
    feats = [ac[..., k, :].mean(-1) for k in range(5)] + [
        ac1.std(-1), _corr(ac1, strength.expand_as(ac1)), fcl.mean(-1), fcl.std(-1),
        _corr(fcl, scl.expand_as(fcl)), _corr(fc_strength, strength.expand_as(fc_strength)), eig1]
    return torch.stack(feats, -1)


def bold_node_summaries(x: torch.Tensor, sc, sc_weighted: bool = False) -> torch.Tensor:
    """Global plus per-region statistics, (B, N, T) -> (B, 12 + 7 N) (or 12 + 8 N).

    Columns: :func:`bold_summaries` (12); mean FC of each region with the
    others (N); each region's autocorrelation at lags 1-5 (5 N, lag-major);
    per region, r(FC row, SC row) over the other regions (N). Informative
    about region-specific parameters such as connection gains.

    Parameters
    ----------
    x : (B, N, T) signals
    sc : (N, N) connectome (e.g. the group template)
    sc_weighted : bool
        Append the SC-weighted FC strength of each region,
        ``sum_j FC_ij sc_ij / sum_j sc_ij`` (N columns; the prototype's
        ``'v2'`` features). Default False (the ``'v1'`` features).
    """
    x = torch.as_tensor(x, dtype=torch.float32)
    sc = torch.as_tensor(sc, dtype=x.dtype, device=x.device)
    B, N, T = x.shape
    z = _zscore(x)
    fc = z @ z.transpose(-1, -2) / T
    off = ~torch.eye(N, dtype=torch.bool, device=x.device)
    strength = (fc * off).sum(-1) / (N - 1)
    ac = _autocorr(z, range(1, 6)).reshape(B, 5 * N)
    rows = _corr(fc[:, off].view(B, N, N - 1), sc[off].view(N, N - 1)[None])
    out = [bold_summaries(x, sc), strength, ac, rows]
    if sc_weighted:
        out.append((fc * sc).sum(-1) / sc.sum(-1))
    return torch.cat(out, -1)


def _fisher_z(fc):
    return np.arctanh(np.clip(np.asarray(fc, dtype=np.float32), -0.999, 0.999))


class FCPCA:
    """Principal components of Fisher-z FC, as extra NPE features.

    Fitted on simulated FC lower triangles (e.g. from the prior bank):
    ``z = arctanh(clip(fc, -0.999, 0.999))``, centred, projected on the first
    ``k`` right singular vectors and divided by each component's s.d. over
    the fitting set. Recommended for node gains with many regions (in the
    Bayesian RWW prototype at N = 200, held-out R^2 of the node gains rose
    from 0.26 to 0.48 with k = 500).

    The fitted state (``mean`` (E,), ``components`` (k, E), ``scale`` (k,),
    NumPy float32 / float64) is saved with :meth:`state_dict` and restored
    with :meth:`from_state`, e.g. ``est.save(path, fc_pca=pca.state_dict())``.

    Examples
    --------
    >>> pca = FCPCA(k=50).fit(fc_lower_bank)            # (M, N (N - 1) / 2)   # doctest: +SKIP
    >>> f = torch.cat([bold_node_summaries(x, sc), pca.transform_signals(x)], -1)  # doctest: +SKIP
    """

    def __init__(self, k: int):
        self.k = int(k)
        self.mean = self.components = self.scale = None

    def fit(self, fc, n_fit: int | None = None) -> "FCPCA":
        """Fit on FC lower triangles ``fc`` (M, E) (first ``n_fit`` rows).

        Rows with non-finite values are skipped. Returns ``self``.
        """
        fc = fc.detach().cpu().numpy() if torch.is_tensor(fc) else np.asarray(fc)
        Z = _fisher_z(fc if n_fit is None else fc[:n_fit])
        Z = Z[np.isfinite(Z).all(1)]
        zm = Z.mean(0)
        _, _, Vt = np.linalg.svd(Z - zm, full_matrices=False)
        V = Vt[:self.k].astype(np.float32)
        self.mean, self.components, self.scale = zm, V, ((Z - zm) @ V.T).std(0)
        return self

    def transform(self, fc) -> torch.Tensor:
        """Standardised component scores of FC lower triangles (M, E) -> (M, k) float32."""
        if self.mean is None:
            raise RuntimeError("FCPCA is not fitted; call fit first")
        fc = fc.detach().cpu().numpy() if torch.is_tensor(fc) else np.asarray(fc)
        Z = _fisher_z(fc)
        return torch.as_tensor((((Z - self.mean) @ self.components.T) / self.scale)
                               .astype(np.float32))

    def transform_signals(self, x) -> torch.Tensor:
        """Component scores of the FC of signals ``x`` (B, N, T) -> (B, k)."""
        return self.transform(fc_lower(x))

    def state_dict(self) -> dict:
        """Plain arrays (and ``k``) describing the fitted PCA."""
        return {"k": self.k, "mean": self.mean, "components": self.components,
                "scale": self.scale}

    @classmethod
    def from_state(cls, state: dict) -> "FCPCA":
        """Rebuild from :meth:`state_dict` output."""
        p = cls(state["k"])
        p.mean, p.components, p.scale = (None if state[k] is None else np.asarray(state[k])
                                         for k in ("mean", "components", "scale"))
        return p


def fc_lower(x) -> torch.Tensor:
    """FC lower triangle (row-major, as ``numpy.tril_indices(N, -1)``) of signals (B, N, T).

    Returns (B, N (N - 1) / 2), the input of :class:`FCPCA`.
    """
    x = torch.as_tensor(x, dtype=torch.float32)
    z = _zscore(x)
    fc = z @ z.transpose(-1, -2) / x.shape[-1]
    i, j = torch.tril_indices(x.shape[-2], x.shape[-2], -1)
    return fc[..., i, j]
