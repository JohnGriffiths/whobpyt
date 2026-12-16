"""Simulator, stimuli and results."""

import numpy as np
import pytest
import torch

from whobpyt.analysis import fc, fc_similarity, psd
from whobpyt.models import JansenRit, LinearNetwork
from whobpyt.simulate import SimulationResult, Simulator, stimuli


@pytest.fixture
def jr(toy_network):
    net = toy_network
    return JansenRit(net["sc"], net["dist"], net["lm"],
                     params=dict(g=500.0, std_in=10.0, cy0=50.0, mu=1.5, ki=net["ki"][:, 0]))


def test_run_shapes_and_determinism(jr, toy_network):
    sim = Simulator(jr, window=25)
    stim = stimuli.pulse(jr, 60, 10, 5, 1000.0, nodes=0)
    r1 = sim.run(n_samples=60, stimulus=stim, warmup=20, seed=1, batch=2)
    r2 = sim.run(n_samples=60, stimulus=stim, warmup=20, seed=1, batch=2)
    assert r1["eeg"].shape == (2, toy_network["n_chans"], 60)
    assert r1["P"].shape == (2, toy_network["n_nodes"], 60)
    np.testing.assert_array_equal(r1["eeg"], r2["eeg"])
    assert not np.allclose(r1["eeg"][0], r1["eeg"][1])  # independent noise per batch member
    assert r1.summary()["outputs"]["eeg"]["all_finite"]


def test_window_size_does_not_change_result(jr):
    stim = stimuli.pulse(jr, 40, 5, 5, 1000.0)
    a = Simulator(jr, window=7).run(n_samples=40, stimulus=stim, seed=0)
    b = Simulator(jr, window=40).run(n_samples=40, stimulus=stim, seed=0)
    np.testing.assert_allclose(a["eeg"], b["eeg"], atol=1e-4)


def test_sweep_and_values(jr):
    res = Simulator(jr).sweep({"g": [100.0, 900.0], "a": [90.0, 110.0]}, n_samples=20, seed=0)
    assert res["eeg"].shape[0] == 4
    assert res.meta["grid"][3] == {"g": 900.0, "a": 110.0}
    with pytest.raises(KeyError):
        Simulator(jr).run(n_samples=5, values={"nope": [1.0]})


def test_continue_from_final_state(jr):
    sim = Simulator(jr)
    r = sim.run(n_samples=10, seed=0)
    r2 = sim.run(n_samples=10, state=r.final_state)
    assert r2["eeg"].shape[-1] == 10


def test_save_load(jr, tmp_path):
    r = Simulator(jr).run(n_samples=10, seed=0)
    r.save(tmp_path / "sim")
    r2 = SimulationResult.load(tmp_path / "sim")
    np.testing.assert_array_equal(r["eeg"], r2["eeg"])
    assert r2.sample_period == r.sample_period


def test_linear_network_runs():
    m = LinearNetwork(np.eye(3) * 0.1)
    res = Simulator(m).run(n_samples=50, stimulus=stimuli.sinusoid(m, 50, 10.0), seed=0)
    assert res["y"].shape == (1, 3, 50)


def test_analysis_functions():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 500))
    np.testing.assert_allclose(fc(x).numpy(), np.corrcoef(x), atol=1e-5)
    assert float(fc_similarity(fc(x), fc(x))) == pytest.approx(1.0)
    t = np.arange(1000) / 1000
    f, p = psd(np.sin(2 * np.pi * 10 * t)[None], fs=1000, nperseg=500)
    assert float(f[p[0].argmax()]) == pytest.approx(10, abs=2)


@pytest.mark.parametrize("delay_mode", ["legacy", "linear"])
def test_batch_members_are_independent(toy_network, delay_mode):
    """Each batch member must evolve exactly as if simulated alone.

    Regression: the delayed coupling once gathered every member's input from
    member 0's history (index without a batch dimension), which coupled all
    noise-ensemble members and multi-start runs. Noise is off so that the
    single-member runs are exactly comparable.
    """
    net = toy_network
    m = JansenRit(net["sc"], net["dist"], net["lm"], delay_mode=delay_mode,
                  params=dict(g=500.0, std_in=0.0, cy0=50.0, mu=1.5, ki=net["ki"][:, 0]))
    assert float((torch.as_tensor(net["dist"]) / 1.5).max()) > 2  # delays use the history
    state = m.initial_state(3, generator=torch.Generator().manual_seed(0))
    stim = stimuli.pulse(m, 80, 10, 5, 1000.0, nodes=0)
    batched, _ = m({k: v.clone() for k, v in state.items()}, 80, stim)
    for b in range(3):
        alone, _ = m({k: v[b:b + 1].clone() for k, v in state.items()}, 80, stim)
        torch.testing.assert_close(batched["eeg"][b:b + 1], alone["eeg"], rtol=1e-5, atol=1e-5)
    # and with a batch of parameter values (multi-start / posterior samples)
    vals = {"a": torch.tensor([90.0, 100.0, 110.0])}
    batched, _ = m({k: v.clone() for k, v in state.items()}, 80, stim, vals)
    for b in range(3):
        alone, _ = m({k: v[b:b + 1].clone() for k, v in state.items()}, 80, stim,
                     {"a": vals["a"][b:b + 1]})
        torch.testing.assert_close(batched["eeg"][b:b + 1], alone["eeg"], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", ["w_p2p", "w_p2e", "w_p2i"])
def test_one_batched_gain_matrix(toy_network, name):
    """A batch of values for only one of the three gain matrices broadcasts.

    Regression: the coupling matrices were stacked without broadcasting, so
    ``values={'w_p2i': (B, N, N)}`` alone raised in ``forward``.
    """
    net = toy_network
    m = JansenRit(net["sc"], net["dist"], net["lm"],
                  params=dict(g=500.0, std_in=0.0, ki=net["ki"][:, 0]))
    n = net["sc"].shape[0]
    w = 0.1 * torch.randn(3, n, n, generator=torch.Generator().manual_seed(1))
    state = m.initial_state(3, generator=torch.Generator().manual_seed(0))
    stim = stimuli.pulse(m, 40, 10, 5, 1000.0, nodes=0)
    batched, _ = m({k: v.clone() for k, v in state.items()}, 40, stim, {name: w})
    for b in range(3):
        alone, _ = m({k: v[b:b + 1].clone() for k, v in state.items()}, 40, stim,
                     {name: w[b:b + 1]})
        torch.testing.assert_close(batched["eeg"][b:b + 1], alone["eeg"], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("delay_mode", ["legacy", "linear"])
@pytest.mark.parametrize("short", [False, True])
def test_delay_lookup_matches_reference(delay_mode, short):
    """``_delay_terms`` equals a direct loop over (batch, target j, source i).

    ``short=True`` puts some connected pairs under one sample apart, which
    exercises the instantaneous (current-P) term.
    """
    from whobpyt.io import toy_network
    from whobpyt.models import JansenRit

    net = toy_network(5, 3, seed=1)
    dist = net["dist"] / (40.0 if short else 1.0)
    m = JansenRit(net["sc"], dist, net["lead_field"], delay_mode=delay_mode, history_len=80)
    B, N, D = 3, 5, m.history_len
    g = torch.Generator().manual_seed(0)
    hist = torch.rand(B, N, D, generator=g)
    mu = torch.tensor([1.3, 1.5, 2.1])
    c0, rest = m._delay_terms(mu, hist)
    for b in range(B):
        for j in range(N):
            for i in range(N):
                d = float(m.dist[i, j]) / float(mu[b])
                k = int(d)
                if delay_mode == "legacy":
                    want_c0, want = float(k == 0), (0.0 if k == 0 else float(hist[b, i, k]))
                else:
                    f = d - k
                    want_c0 = (1 - f) * (k == 0)
                    want = (0.0 if k == 0 else (1 - f) * float(hist[b, i, k])) \
                        + f * float(hist[b, i, k + 1])
                assert abs(float(c0[b, j, i]) - want_c0) < 1e-5
                assert abs(float(rest[b, j, i]) - want) < 1e-5
    if short:
        assert bool((c0 * m.sc.T > 0).any())  # the instantaneous path is exercised
