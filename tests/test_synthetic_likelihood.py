"""ADVI with a Gaussian synthetic likelihood (inference.synthetic_likelihood)."""

import math

import numpy as np
import pytest
import torch

from whobpyt.core import Interval, LogNormal, Param, Positive, Uniform
from whobpyt.inference import (EdgeWeights, GaussianPosterior, SamplePosterior,
                               SyntheticLikelihoodVI)
from whobpyt.models import LinearNetwork, WongWang
from whobpyt.simulate import Simulator

N = 4
SC = 0.1 * (np.ones((N, N)) - np.eye(N))
PRIOR_MEAN, PRIOR_SD = math.log(0.1), 0.5
TRUTH = math.log(0.2)


def _linear(sigma):
    p = Param(sigma, fit=True, constraint=Positive(), prior=LogNormal(PRIOR_MEAN, PRIOR_SD))
    return LinearNetwork(SC, params=dict(sigma=p, g=0.3), dt=2e-3, sample_period=4e-3)


def _summary(o):
    """log mean variance and mean lag-1 autocorrelation, (B, N, T) -> (B, 2)."""
    y = o["y"] - o["y"].mean(-1, keepdim=True)
    v = (y ** 2).mean(-1)
    ac = (y[..., 1:] * y[..., :-1]).mean(-1) / v
    return torch.stack([torch.log(v.mean(-1)), ac.mean(-1)], -1)


def _observed():
    res = Simulator(_linear(0.2)).run(n_samples=100, warmup=50, seed=123, grad=True)
    return _summary({"y": res["y"]})[0].detach()


def test_edge_weights_mapping():
    sc = np.array([[0, 1, 0], [1, 0, 2], [0, 2, 0.]])
    ew = EdgeWeights(sc, sigma=0.3)
    assert ew.n_edges == 2
    eps = torch.tensor([[0.5, -1.0]])
    w = ew.to_matrix(eps)
    assert torch.equal(w, w.transpose(-1, -2)) and w[0, 0, 2] == 0 and w[0, 0, 1] == 0.5
    torch.testing.assert_close(ew.from_matrix(w), eps)
    expect = torch.distributions.Normal(0, 0.3).log_prob(eps).sum(-1)
    torch.testing.assert_close(ew.log_prior(eps), expect)


@pytest.mark.parametrize("cov", ["full", "lowrank"])
def test_gradients_flow_and_values_pass_through(cov):
    m = _linear(0.1)
    seen = []

    def nuisance(B, gen):
        seen.append(B)
        return {"obs_offset": 0.01 * torch.randn(B, generator=gen)}

    vi = SyntheticLikelihoodVI(m, ["sigma"], _summary, _observed(), n_samples=40, warmup=10,
                               n_draws=2, n_sims=2, n_pilot=8, cov=cov, rank=1,
                               values={"g": 0.2, "sc": torch.zeros(1, N, N)},  # 'sc' unused here
                               nuisance=nuisance)
    elbo, diag = vi.elbo_surrogate()
    (-elbo).backward()
    assert seen == [8, 4]  # pilot, then M K
    assert vi.mu.grad is not None and float(vi.mu.grad.abs()) > 0
    assert vi.Lraw.grad is not None and torch.isfinite(vi.Lraw.grad).all()
    assert diag["s"].shape == (2, 2, 2)


def test_posterior_moves_to_truth():
    """Prior log sigma ~ N(log 0.1, 0.5^2); data from sigma = 0.2 (1.4 prior s.d. away)."""
    vi = SyntheticLikelihoodVI(_linear(0.1), ["sigma"], _summary, _observed(), n_samples=100,
                               warmup=50, n_draws=2, n_sims=4, init_scale=0.15,
                               lr=(0.05, 0.05, 0.01), seed=1)
    post = vi.fit(50)
    assert isinstance(post, GaussianPosterior) and post.info["skipped"] == 0
    loc, sd = float(post.loc), float(post.scale_tril[0, 0])
    assert abs(loc - TRUTH) < 0.15, loc
    assert sd < 0.15
    s = post.sample(500, torch.Generator().manual_seed(0))["sigma"]
    assert s.shape == (500,) and (s > 0).all()


@pytest.mark.slow
def test_matches_grid_synthetic_likelihood_posterior():
    """Against a grid evaluation of the same synthetic likelihood (200 sims per point)."""
    s_obs = _observed()
    sim = Simulator(_linear(0.1))
    grid = torch.linspace(-2.4, -0.9, 31)
    ll = []
    with torch.no_grad():
        for i, u in enumerate(grid):
            res = sim.run(n_samples=100, warmup=50, seed=1000 + i, grad=True,
                          values={"sigma": torch.exp(u).repeat(200)})
            s = _summary({"y": res["y"]})
            d = s_obs - s.mean(0)
            ll.append(float(-0.5 * d @ torch.linalg.solve(torch.cov(s.T), d)))
    g = grid.numpy()
    lp = np.array(ll) - 0.5 * ((g - PRIOR_MEAN) / PRIOR_SD) ** 2
    w = np.exp(lp - lp.max())
    w /= w.sum()
    ref_mean = float((w * g).sum())
    ref_sd = float(np.sqrt((w * (g - ref_mean) ** 2).sum()))
    vi = SyntheticLikelihoodVI(_linear(0.1), ["sigma"], _summary, s_obs, n_samples=100,
                               warmup=50, n_draws=2, n_sims=4, init_scale=0.15,
                               lr=(0.05, 0.05, 0.01), seed=1)
    post = vi.fit(300)
    assert abs(float(post.loc) - ref_mean) < 0.05
    assert 0.6 < float(post.scale_tril[0, 0]) / ref_sd < 1.6


def test_init_from_sample_posterior_and_edge_block():
    rng = np.random.default_rng(0)
    sc = rng.random((N, N))
    sc = sc + sc.T
    np.fill_diagonal(sc, 0)
    sc[0, 3] = sc[3, 0] = 0  # not a template edge
    m = WongWang(sc, params=dict(
        g=Param(50.0, fit=True, constraint=Interval(10, 90), prior=Uniform(10, 90))))
    names = ["g"]
    draws = m.params["g"].constraint.to_raw(torch.tensor(50.0)) + 0.2 * torch.randn(
        300, 1, generator=torch.Generator().manual_seed(0))
    init = SamplePosterior(m.params, m.params.layout(names), draws)
    from whobpyt.analysis import bold_summaries

    def summary(o):
        return bold_summaries(o["bold"], sc)

    obs = Simulator(m).run(n_samples=20, warmup=5, seed=7, grad=True)
    feats = summary({"bold": obs["bold"]})[0].detach()
    ew = EdgeWeights(sc, sigma=0.2)
    assert ew.n_edges == 5
    vi = SyntheticLikelihoodVI(m, names, summary, feats, n_samples=20, warmup=5, init=init,
                               edges=ew, n_draws=1, n_sims=2, n_pilot=4)
    torch.testing.assert_close(vi.mu.detach(), draws.mean(0), atol=0.05, rtol=0)
    elbo, _ = vi.elbo_surrogate()
    (-elbo).backward()
    assert float(vi.m_eps.grad.abs().sum()) > 0 and torch.isfinite(vi.log_s_eps.grad).all()
    post = vi.fit(2)
    assert post.edge_loc.shape == (5,) and post.edge_scale.shape == (5,)
    s = post.sample(3, torch.Generator().manual_seed(0))
    eg = s["edge_gain"]
    assert eg.shape == (3, N, N) and torch.equal(eg, eg.transpose(-1, -2))
    assert (eg[:, 0, 3] == 0).all() and (eg[:, 0, 1] != 0).all()
    post.apply_mean()
    torch.testing.assert_close(m.params["edge_gain"].raw, ew.to_matrix(post.edge_loc[None])[0])
    with pytest.raises(ValueError):
        SyntheticLikelihoodVI(m, ["g", "edge_gain"], summary, feats, n_samples=5, edges=ew)
