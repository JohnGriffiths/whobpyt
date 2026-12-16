"""Fitting and posterior inference on a model with a known exact posterior.

LinearNetwork with no dynamical noise and a deterministic stimulus gives a
fixed trajectory x(t); the output is y = obs_gain * x. With Gaussian
observation noise and a Gaussian prior on obs_gain, the posterior is
Gaussian with known mean and variance.
"""

import numpy as np
import pytest
import torch

from whobpyt.core import LogNormal, Normal, Param, Positive
from whobpyt.inference import (EarlyStopping, Fitter, GaussianTimeSeries, VariationalFitter,
                               laplace, sbi)
from whobpyt.models import JansenRit, LinearNetwork
from whobpyt.simulate import Simulator, stimuli

T, WINDOW, SIGMA, TRUE_GAIN, PRIOR = 200, 50, 0.2, 2.0, (1.0, 1.0)


def make_model(gain=0.5):
    sc = np.array([[0, .3, 0], [.3, 0, .3], [0, .3, 0]])
    return LinearNetwork(sc, params={
        "sigma": Param(1e-6, constraint=Positive()),
        "obs_gain": Param(gain, fit=True, prior=Normal(*PRIOR))})


@pytest.fixture(scope="module")
def problem():
    m = make_model(TRUE_GAIN)
    stim = stimuli.pulse(m, T, 10, 20, 5.0, nodes=0)
    x = Simulator(m).run(n_samples=T, stimulus=stim, warmup=5000, seed=0)["x"][0]
    rng = np.random.default_rng(1)
    y = TRUE_GAIN * x + SIGMA * rng.normal(size=x.shape)
    sxx, sxy = (x ** 2).sum(), (x * y).sum()
    prec = sxx / SIGMA ** 2 + 1 / PRIOR[1] ** 2
    mean = (sxy / SIGMA ** 2 + PRIOR[0] / PRIOR[1] ** 2) / prec
    # plain floats: pytest>=9.2 rejects numpy float32 tolerances in approx
    return dict(stim=stim, y=torch.as_tensor(y, dtype=torch.float32), mean=float(mean),
                sd=float(prec ** -0.5))


def fit_kwargs(p):
    return dict(window=WINDOW, stimulus=p["stim"], warmup=5000, rewarmup=0, verbose=False)


def test_map_recovers_posterior_mode(problem):
    m = make_model()
    f = Fitter(m, GaussianTimeSeries(sigma=SIGMA, fit_sigma=False), lr=0.1, n_starts=3,
               scheduler="cosine")
    res = f.fit(problem["y"], epochs=25, **fit_kwargs(problem))
    assert float(m.params.obs_gain.value()) == pytest.approx(problem["mean"], abs=0.02)
    assert len(res.history["loss"][0]) == 3
    assert res.summary()["best_params"]["obs_gain"] == pytest.approx(problem["mean"], abs=0.02)


@pytest.mark.parametrize("hessian", ["gn", "exact"])
def test_laplace_matches_exact_posterior(problem, hessian):
    m = make_model(problem["mean"])
    post = laplace(m, GaussianTimeSeries(sigma=SIGMA, fit_sigma=False), problem["y"],
                   window=WINDOW, stimulus=problem["stim"], warmup=5000, hessian=hessian)
    assert post.info["hessian"] == hessian
    sd = float(post.covariance[0, 0].sqrt())
    assert sd == pytest.approx(problem["sd"], rel=0.02)
    assert post.info["n_nonpositive_eigenvalues"] == 0
    row = post.summary(2000)[0]
    assert row["mean"] == pytest.approx(problem["mean"], abs=4 * problem["sd"])


def test_laplace_consistent_starts_matches_exact_posterior(problem):
    """Consistent-start Laplace (full re-simulation, finite differences)
    refines to the analytic mode and width from 5 s.d. away."""
    m = make_model(problem["mean"] + 5 * problem["sd"])
    post = laplace(m, GaussianTimeSeries(sigma=SIGMA, fit_sigma=False), problem["y"],
                   window=WINDOW, stimulus=problem["stim"], warmup=5000, refine=5, apply=True,
                   starts="consistent", resettle=0)
    assert post.info["starts"] == "consistent" and post.info["refine_steps"]
    assert float(m.params.obs_gain.value()) == pytest.approx(problem["mean"], abs=0.5 * problem["sd"])
    row = post.summary(2000)[0]
    assert row["mean"] == pytest.approx(problem["mean"], abs=0.5 * problem["sd"])
    assert float(post.covariance[0, 0].sqrt()) == pytest.approx(problem["sd"], rel=0.05)


def test_laplace_consistent_requires_residual(problem):
    from whobpyt.inference import TimeSeriesRMSE
    with pytest.raises(ValueError, match="residual"):
        laplace(make_model(), TimeSeriesRMSE(), problem["y"], window=WINDOW,
                stimulus=problem["stim"], warmup=100, starts="consistent")


def test_laplace_refine_finds_mode_from_offset_start(problem):
    """Started 5 posterior s.d. away, Newton refinement recovers mode and width."""
    m = make_model(problem["mean"] + 5 * problem["sd"])
    post = laplace(m, GaussianTimeSeries(sigma=SIGMA, fit_sigma=False), problem["y"],
                   window=WINDOW, stimulus=problem["stim"], warmup=5000, refine=10, apply=True)
    assert post.info["refine_steps"]
    row = post.summary(2000)[0]
    assert row["mean"] == pytest.approx(problem["mean"], abs=0.5 * problem["sd"])
    assert float(post.covariance[0, 0].sqrt()) == pytest.approx(problem["sd"], rel=0.05)
    assert float(m.params.obs_gain.value()) == pytest.approx(row["mean"], abs=0.1 * problem["sd"])


@pytest.mark.slow
def test_variational_matches_exact_posterior(problem):
    m = make_model()
    vf = VariationalFitter(m, GaussianTimeSeries(sigma=SIGMA, fit_sigma=False),
                           n_samples=16, lr=0.05, init_scale=0.01)  # start narrow (see AGENTS.md)
    vf.fit(problem["y"], epochs=150, **fit_kwargs(problem))
    loc = float(m.params.obs_gain.value())
    sd = float(vf.posterior.covariance[0, 0].sqrt())
    assert loc == pytest.approx(problem["mean"], abs=0.03)
    assert sd == pytest.approx(problem["sd"], rel=0.5)


def test_early_stopping_and_nonfinite_masking(problem):
    m = make_model()
    f = Fitter(m, GaussianTimeSeries(sigma=SIGMA, fit_sigma=False), lr=1e-6,
               callbacks=[EarlyStopping(patience=2, min_delta=1.0)])
    res = f.fit(problem["y"], epochs=50, **fit_kwargs(problem))
    assert len(res.history["loss"]) < 50


def test_jr_fit_smoke(toy_network):
    """Multi-start MAP on Jansen-Rit runs and updates parameters (fast)."""
    net = toy_network
    m = JansenRit(net["sc"], net["dist"], net["lm"], fit_gains=True, params={
        "std_in": 1.0, "cy0": 50.0, "mu": 1.5,
        "a": Param(90.0, fit=True, prior=LogNormal(np.log(100), .2), constraint=Positive())})
    y = torch.randn(net["n_chans"], 40)
    f = Fitter(m, GaussianTimeSeries(), n_starts=2, grad_clip=10.0)
    res = f.fit(y, epochs=2, window=10, warmup=20, verbose=False)
    assert np.isfinite(res.history["loss"]).all()
    assert float(m.params.a.value()) != pytest.approx(90.0)


def test_sbi_adapters(problem):
    m = make_model()
    names = ["obs_gain"]
    prior = sbi.RawPrior(m.params, names)
    theta = prior.sample((5,))
    assert theta.shape == (5, 1)
    assert torch.isfinite(prior.log_prob(theta)).all()
    simulate = sbi.make_simulator(m, names, lambda out: out["y"].mean(-1), n_samples=20,
                                  stimulus=stimuli.pulse(m, 20, 2, 5, 5.0), seed=0)
    assert simulate(theta).shape == (5, 3)


def test_noise_ensemble_averages_before_objective(toy_network):
    """n_noise=K simulates K noise realisations per start and averages them."""
    net = toy_network
    m = JansenRit(net["sc"], net["dist"], net["lm"], params={
        "std_in": 50.0, "cy0": 50.0, "mu": 1.5,
        "a": Param(100.0, fit=True, prior=LogNormal(np.log(100), .2), constraint=Positive())})
    f = Fitter(m, GaussianTimeSeries(), n_starts=2, n_noise=3, lr=1e-4)
    seen = {}
    orig = f.objective.forward_ensemble

    def spy(outputs, target):
        seen["shape"] = tuple(outputs["eeg"].shape)
        return orig(outputs, target)

    f.objective.forward_ensemble = spy
    res = f.fit(torch.zeros(net["n_chans"], 20), epochs=1, window=10, warmup=10, verbose=False)
    assert seen["shape"] == (2, 3, net["n_chans"], 10)  # (starts, realisations, C, T)
    assert len(res.history["loss"][0]) == 2


def test_variational_and_laplace_with_noise_ensembles(toy_network):
    """n_noise works with point-estimated parameters in VI and in laplace()."""
    net = toy_network
    m = JansenRit(net["sc"], net["dist"], net["lm"], fit_gains=True, params={
        "std_in": 5.0, "cy0": 50.0, "mu": 1.5,
        "a": Param(100.0, fit=True, prior=LogNormal(np.log(100), .2), constraint=Positive())})
    y = torch.randn(net["n_chans"], 20)
    vf = VariationalFitter(m, GaussianTimeSeries(), n_samples=2, n_noise=3, lr=1e-3)
    vf.fit(y, epochs=1, window=10, warmup=10, verbose=False)
    assert vf.point_names == ["w_p2p", "w_p2e", "w_p2i"]
    post = laplace(m, GaussianTimeSeries(sigma=1.0, fit_sigma=False), y, window=10, warmup=10,
                   names=["a"], n_noise=3)
    assert post.info["n_noise"] == 3 and post.covariance.shape == (1, 1)


def test_laplace_gauss_newton_jansen_rit_close_to_exact(toy_network):
    """Forward-mode GN curvature runs through Jansen-Rit and, at the truth of a
    low-noise problem, is close to the exact Hessian."""
    from whobpyt.core import LogNormal, Param, Positive
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator, stimuli

    net = toy_network
    n = net["sc"].shape[0]
    ki = np.zeros(n)
    ki[0] = 1
    fit = {k: Param(v, fit=True, constraint=Positive(), prior=LogNormal(np.log(v), 0.2))
           for k, v in dict(a=100.0, b=50.0).items()}
    m = JansenRit(net["sc"], net["dist"], net["lm"],
                  params=dict(std_in=0.1, ki=ki, mu=1.5, k=5.0, cy0=50.0, y0=0.0, **fit))
    stim = stimuli.pulse(m, 100, 20, 5, 100.0)
    y = Simulator(m, window=100).run(n_samples=100, stimulus=stim, warmup=500, seed=3,
                                     batch=8)["eeg"].mean(0)
    obj = GaussianTimeSeries(sigma=0.5, fit_sigma=False)
    # n_noise >= 16: the debiased Gauss-Newton matrix is too noisy with very small ensembles
    kw = dict(window=50, stimulus=stim, warmup=500, n_noise=16)
    gn = laplace(m, obj, y, hessian="gn", **kw)
    ex = laplace(m, obj, y, hessian="exact", **kw)
    assert gn.info["n_nonpositive_eigenvalues"] == 0
    sd_gn, sd_ex = gn.covariance.diag().sqrt(), ex.covariance.diag().sqrt()
    assert torch.allclose(sd_gn, sd_ex, rtol=0.25)


def test_laplace_consistent_starts_jansen_rit(toy_network):
    """starts='consistent' runs through Jansen-Rit with an ensemble and gives a
    proper posterior of the same order as the fixed-start one (both with the
    debiased Gauss-Newton matrix). (They differ
    legitimately: e.g. b moves the resting state, which consistent starts
    see as a baseline shift, so b is better determined.)"""
    from whobpyt.core import LogNormal, Param, Positive
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator, stimuli

    net = toy_network
    n = net["sc"].shape[0]
    ki = np.zeros(n)
    ki[0] = 1
    fit = {k: Param(v, fit=True, constraint=Positive(), prior=LogNormal(np.log(v), 0.2))
           for k, v in dict(a=100.0, b=50.0).items()}
    m = JansenRit(net["sc"], net["dist"], net["lm"],
                  params=dict(std_in=0.1, ki=ki, mu=1.5, k=5.0, cy0=50.0, y0=0.0, **fit))
    stim = stimuli.pulse(m, 100, 20, 5, 100.0)
    y = Simulator(m, window=100).run(n_samples=100, stimulus=stim, warmup=500, seed=3,
                                     batch=8)["eeg"].mean(0)
    obj = GaussianTimeSeries(sigma=0.5, fit_sigma=False)
    # n_noise >= 16: the debiased Gauss-Newton matrix is too noisy with very small ensembles
    kw = dict(window=50, stimulus=stim, warmup=500, n_noise=16)
    fx = laplace(m, obj, y, **kw)
    cs = laplace(m, obj, y, starts="consistent", resettle=100, refine=1, **kw)
    assert cs.info["starts"] == "consistent" and cs.info["n_nonpositive_eigenvalues"] == 0
    sd_fx, sd_cs = fx.covariance.diag().sqrt(), cs.covariance.diag().sqrt()
    ratio = sd_cs / sd_fx
    assert bool(((ratio > 1 / 4) & (ratio < 4)).all()), ratio



def test_fit_keep_best_restores_lowest_loss_epoch(problem):
    """keep_best returns, per start, the parameters of the lowest-loss epoch."""
    m = make_model(0.5)
    # very large learning rate: the loss oscillates, so the last epoch is not the best
    f = Fitter(m, GaussianTimeSeries(sigma=SIGMA), lr=2.0, n_starts=2)
    res = f.fit(problem["y"], epochs=8, window=WINDOW, warmup=100, stimulus=problem["stim"],
                verbose=False, keep_best=True)
    L = np.array(res.history["loss"])
    vals = m.params["obs_gain"].value(res.final_raw["obs_gain"]).detach().numpy().ravel()
    for b in range(2):
        e = res.info["best_epoch"][b]
        assert e == int(np.argmin(L[:, b]))
        assert np.isclose(vals[b], np.ravel(res.history["params"]["obs_gain"][e][b])[0], rtol=1e-6)


def test_gn_debias_removes_ensemble_noise_bias():
    """_gn_matrix: Jbar'Jbar is biased by Cov(J_k)/K; the debiased version is not."""
    from whobpyt.inference.laplace import _gn_matrix
    g = torch.Generator().manual_seed(0)
    M, d, K, reps = 50, 3, 8, 400
    J_mu = torch.randn(M, d, generator=g, dtype=torch.float64)
    plain, deb = 0, 0
    for _ in range(reps):
        Jk = J_mu + 2.0 * torch.randn(K, M, d, generator=g, dtype=torch.float64)
        plain = plain + _gn_matrix(Jk, False) / reps
        deb = deb + _gn_matrix(Jk, True) / reps
    exact = J_mu.T @ J_mu
    assert torch.allclose(deb, exact, rtol=0.05, atol=2.0)
    assert (plain.diagonal() - exact.diagonal()).min() > 0.5 * M * 4 / K  # bias ~ M*4/K = 25


def _two_param_model():
    sc = np.array([[0, .3, 0], [.3, 0, .3], [0, .3, 0]])
    return LinearNetwork(sc, params={
        "sigma": Param(1e-6, constraint=Positive()),
        "obs_gain": Param(1.0, fit=True, prior=Normal(1.0, 0.5)),
        "tau": Param(0.02, fit=True, constraint=Positive(), prior=LogNormal(np.log(0.02), 0.3))})


@pytest.mark.parametrize("family", ["meanfield", "lowrank", "fullrank"])
def test_variational_init_from_gaussian_posterior(family):
    """``init=`` starts q at a given Gaussian (exactly for full rank, diagonal for mean field)."""
    from whobpyt.inference.posterior import GaussianPosterior
    m = _two_param_model()
    names = ["obs_gain", "tau"]
    cov = torch.tensor([[0.04, 0.012], [0.012, 0.01]])
    loc = torch.tensor([1.5, float(np.log(0.03))])
    post = GaussianPosterior(m.params, m.params.layout(names), loc, torch.linalg.cholesky(cov))
    vf = VariationalFitter(m, GaussianTimeSeries(sigma=0.3, fit_sigma=False), family=family,
                           rank=2, init=post)
    vf._setup()
    q = vf.q()
    assert torch.allclose(q.mean, loc)
    expect = torch.diag(torch.diagonal(cov)) if family == "meanfield" else cov
    got = q.covariance_matrix if family != "meanfield" else torch.diag(q.variance)
    assert torch.allclose(got, expect, atol=1e-6)
    with pytest.raises(ValueError):
        VariationalFitter(m, GaussianTimeSeries(), names=["obs_gain"], init=post)


@pytest.mark.parametrize("family", ["meanfield", "lowrank", "fullrank"])
def test_variational_resample_per_recording(problem, family):
    """resample='recording' reuses one set of draws for the warm-up and every window."""
    m = _two_param_model()
    vf = VariationalFitter(m, GaussianTimeSeries(sigma=SIGMA, fit_sigma=False), family=family,
                           n_samples=4, lr=1e-3, resample="recording")
    seen = []
    orig = vf._standard_draws

    def spy():
        eps = orig()
        seen.append(eps)
        return eps

    vf._standard_draws = spy
    vf.fit(problem["y"], epochs=2, window=WINDOW, stimulus=problem["stim"], warmup=50,
           rewarmup=50, verbose=False)
    assert len(seen) == 2  # one set of draws per recording and epoch
    with torch.no_grad():  # the transform reproduces q's distribution
        u = vf._transform(torch.randn(20000, seen[0].shape[1]))
    assert torch.allclose(u.mean(0), vf.q().mean, atol=0.02)
    q = vf.q()
    cov = q.covariance_matrix if family != "meanfield" else torch.diag(q.variance)
    assert torch.allclose(torch.cov(u.T), cov, atol=0.02, rtol=0.05)
    with pytest.raises(ValueError):
        VariationalFitter(m, GaussianTimeSeries(), resample="epoch")
