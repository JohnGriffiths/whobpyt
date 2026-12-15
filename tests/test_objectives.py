"""Objectives agree with the legacy cost functions and are batched."""

import numpy as np
import pytest
import torch

from whobpyt.inference import (FCCorrelation, FCGaussian, GaussianTimeSeries, PSDLogMSE,
                               TimeSeriesRMSE)
from whobpyt.optimization import CostsFC, CostsTS


@pytest.fixture
def series():
    g = torch.Generator().manual_seed(0)
    emp = torch.randn(5, 200, generator=g)
    sim = emp + 0.5 * torch.randn(3, 5, 200, generator=g)  # batch of 3
    return sim, emp


def test_rmse_matches_legacy(series):
    sim, emp = series
    new = TimeSeriesRMSE("eeg")({"eeg": sim}, emp)
    assert new.shape == (3,)
    old = CostsTS(simKey="eeg").main_loss({"eeg": sim[1]}, emp)
    assert float(new[1]) == pytest.approx(float(old), rel=1e-5)


def test_fc_matches_legacy(series):
    sim, emp = series
    new = FCCorrelation("eeg")({"eeg": sim}, emp)
    old = CostsFC(simKey="eeg").main_loss({"eeg": sim[2]}, emp)
    assert float(new[2]) == pytest.approx(float(old), rel=1e-4)


def test_likelihood_objectives(series):
    sim, emp = series
    g = GaussianTimeSeries("eeg", sigma=0.5, fit_sigma=False)
    nll = g({"eeg": sim}, emp)
    ref = -torch.distributions.Normal(sim, 0.5).log_prob(emp).flatten(1).sum(-1)
    assert torch.allclose(nll, ref, rtol=1e-5)
    assert g.is_likelihood and not TimeSeriesRMSE.is_likelihood
    assert FCGaussian("eeg")({"eeg": sim}, emp).shape == (3,)
    assert PSDLogMSE("eeg", fs=1000)({"eeg": sim}, emp).shape == (3,)


def test_composite(series):
    sim, emp = series
    obj = 2.0 * TimeSeriesRMSE("eeg") + FCCorrelation("eeg")
    v = obj({"eeg": sim}, emp)
    ref = 2 * TimeSeriesRMSE("eeg")({"eeg": sim}, emp) + FCCorrelation("eeg")({"eeg": sim}, emp)
    assert torch.allclose(v, ref)


def test_ensemble_debiasing_is_unbiased():
    """E[debiased squared error] = (mu - y)^2, while the naive one adds Var/K."""
    g = torch.Generator().manual_seed(0)
    mu, sd, y, K, reps = 1.0, 2.0, 0.0, 4, 20000
    ens = mu + sd * torch.randn(reps, K, 1, 1, generator=g)  # (B=reps, K, C=1, T=1)
    target = torch.full((1, 1), y)
    rmse_naive = TimeSeriesRMSE("x", debias=False).forward_ensemble({"x": ens}, target)
    rmse_deb = TimeSeriesRMSE("x").forward_ensemble({"x": ens}, target)
    assert float((rmse_naive ** 2).mean()) == pytest.approx((mu - y) ** 2 + sd ** 2 / K, rel=0.05)
    # the debiased squared error (before clamping/sqrt) averages to (mu - y)^2
    sq = TimeSeriesRMSE._sq_err_debiased(ens, target)
    assert float(sq.mean()) == pytest.approx((mu - y) ** 2, abs=0.05)
    nll = GaussianTimeSeries("x", sigma=1.0, fit_sigma=False)
    naive = GaussianTimeSeries("x", sigma=1.0, fit_sigma=False, debias=False)
    diff = naive.forward_ensemble({"x": ens}, target) - nll.forward_ensemble({"x": ens}, target)
    assert float(diff.mean()) == pytest.approx(0.5 * sd ** 2 / K, rel=0.05)


def _ar2_trials(n, C, T, seed=0):
    """Oscillatory AR(2) noise, mixed across channels and average-referenced (rank C-1)."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, C, T + 200))
    x = np.zeros_like(e)
    for t in range(2, T + 200):
        x[..., t] = 1.6 * x[..., t - 1] - 0.8 * x[..., t - 2] + e[..., t]
    mix = rng.standard_normal((C, C))
    x = np.einsum("dc,nct->ndt", mix, x[..., 200:])
    return x - x.mean(1, keepdims=True)


def test_whitener_whitens_correlated_noise():
    from whobpyt.inference import NoiseWhitener
    x = _ar2_trials(128, 5, 300, seed=0)
    W = NoiseWhitener.from_trials(x[:64], order=4)
    assert W.project.shape == (4, 5)  # average reference removes one dimension
    z = W(torch.as_tensor(x[64:], dtype=torch.float32))  # held-out trials
    z = z - z.mean(0)
    assert abs(float(z.var()) - 1) < 0.1
    lag1 = float((z[..., 1:] * z[..., :-1]).mean() / z.var())
    assert abs(lag1) < 0.1  # raw lag-1 autocorrelation is about 0.9
    c = torch.einsum("nrt,nst->rs", z, z) / (z.shape[0] * z.shape[-1])
    assert float((c - torch.eye(4)).abs().max()) < 0.1


def test_gaussian_whitened_ensemble_shapes():
    from whobpyt.inference import NoiseWhitener
    W = NoiseWhitener.from_trials(_ar2_trials(16, 3, 120), order=3)
    obj = GaussianTimeSeries(sigma=1.0, whiten=W)
    out = {"eeg": torch.randn(2, 4, 3, 50)}
    y = torch.randn(3, 50)
    assert obj.forward_ensemble(out, y).shape == (2,)
    assert obj({"eeg": out["eeg"][:, 0]}, y).shape == (2,)


def test_whitener_time_varying_scale():
    from whobpyt.inference import NoiseWhitener
    x = _ar2_trials(256, 4, 200, seed=2)
    x[..., 100:] *= 2.0                                   # variability doubles mid-trial
    W = NoiseWhitener.from_trials(x[:128], order=4, smooth=11)
    held = torch.as_tensor(x[128:], dtype=torch.float32)
    z = W(held, t0=0)
    v1, v2 = float(z[..., 10:86].var()), float(z[..., 106:].var())
    assert abs(v1 - 1) < 0.15 and abs(v2 - 1) < 0.15
    # windows: same result for a slice given its absolute start
    torch.testing.assert_close(W(held[..., 50:150], t0=50), z[..., 50:146])
    with pytest.raises(ValueError):
        W(held, t0=10)                                    # beyond the reference length
    # the objective passes the window start set by fitters
    obj = GaussianTimeSeries(sigma=1.0, whiten=W)
    obj.set_window(50)
    out = {"eeg": held[:2, None, :, 50:150]}
    assert torch.isfinite(obj.forward_ensemble(out.copy() | {"eeg": held[None, :3, :, 50:150]},
                                               held[5, :, 50:150])).all()
