"""Built-in neural posterior estimation."""

import numpy as np
import pytest
import torch

from whobpyt.inference import NPEEstimator, simulate_bank, train_flow


def test_flow_recovers_conjugate_gaussian_posterior(tmp_path):
    """theta ~ N(0, I_2), x = theta + N(0, 0.5^2): posterior N(0.8 x, 0.2 I)."""
    g = torch.Generator().manual_seed(0)
    theta = torch.randn(6000, 2, generator=g)
    x = theta + 0.5 * torch.randn(6000, 2, generator=g)
    est = train_flow(theta, x, max_epochs=60, patience=10, n_layers=4, hidden=64, embed_dim=32)
    obs = torch.tensor([1.0, -0.5])
    draws = est.sample(obs, 4000)
    torch.testing.assert_close(draws.mean(0), 0.8 * obs, atol=0.06, rtol=0)
    torch.testing.assert_close(draws.std(0), torch.full((2,), 0.2 ** 0.5), atol=0.06, rtol=0)
    est.save(tmp_path / "npe.pt")
    again = NPEEstimator.load(tmp_path / "npe.pt")
    torch.testing.assert_close(again.sample(obs, 100, seed=3), est.sample(obs, 100, seed=3))


def test_one_dimensional_flow():
    g = torch.Generator().manual_seed(1)
    theta = torch.randn(4000, 1, generator=g)
    x = theta + 0.5 * torch.randn(4000, 1, generator=g)
    est = train_flow(theta, x, max_epochs=40, patience=8, hidden=32, embed_dim=16)
    d = est.sample(torch.tensor([1.0]), 4000)
    assert abs(float(d.mean()) - 0.8) < 0.06 and abs(float(d.std()) - 0.2 ** 0.5) < 0.06


def test_simulate_bank_wong_wang_with_nuisance():
    from whobpyt.analysis import bold_summaries
    from whobpyt.core import Interval, Param, Uniform
    from whobpyt.models import WongWang

    rng = np.random.default_rng(0)
    sc = rng.random((6, 6))
    sc = sc + sc.T
    np.fill_diagonal(sc, 0)
    m = WongWang(sc, params=dict(
        g=Param(50.0, fit=True, constraint=Interval(10, 90), prior=Uniform(10, 90))))
    seen = []

    def nuisance(B, gen):
        e = 0.2 * torch.randn(B, 6, 6, generator=gen)
        seen.append(e)
        return {"edge_gain": e}

    theta, x = simulate_bank(m, ["g"], lambda o: bold_summaries(o["bold"], sc), 5,
                             n_samples=30, warmup=5, chunk=3, nuisance=nuisance)
    assert theta.shape == (5, 1) and x.shape == (5, 12)
    assert len(seen) == 2 and torch.isfinite(x).all()
    g = m.params["g"].value(theta[:, 0])
    assert ((g > 10) & (g < 90)).all()


def test_simulate_bank_return_index_marks_kept_simulations():
    """Dropped (non-finite) simulations are reported through ``return_index``."""
    from whobpyt.core import Interval, Param, Uniform
    from whobpyt.models import WongWang

    sc = np.ones((4, 4)) - np.eye(4)
    m = WongWang(sc, params=dict(
        g=Param(50.0, fit=True, constraint=Interval(10, 90), prior=Uniform(10, 90))))
    theta_in = m.params["g"].constraint.to_raw(torch.tensor([20.0, 40.0, 60.0, 80.0, 30.0]))[:, None]

    def summary(o):  # NaN features when the coupling is above 50 (members 2 and 3)
        x = torch.as_tensor(o["bold"]).mean(-1)
        return torch.where((summary.g > 50)[:, None], torch.nan, x)

    def nuisance(B, gen):  # records this chunk's g for the summary
        summary.g = m.params["g"].value(theta_in[nuisance.i:nuisance.i + B, 0])
        nuisance.i += B
        return {}
    nuisance.i = 0
    theta, x, idx = simulate_bank(m, ["g"], summary, 5, n_samples=10, chunk=2, theta=theta_in,
                                  nuisance=nuisance, return_index=True)
    assert idx.tolist() == [0, 1, 4]
    torch.testing.assert_close(theta, theta_in[idx])
    assert x.shape == (3, 4) and torch.isfinite(x).all()


def test_simulate_bank_nuisance_supplies_target():
    """A nuisance returning an inferred parameter sets its value and its theta entries."""
    from whobpyt.analysis import bold_node_summaries
    from whobpyt.core import Interval, Param, Uniform
    from whobpyt.models import WongWang
    from whobpyt.simulate import ConnectomePrior, ls_node_gains

    n = 5
    rng = np.random.default_rng(0)
    t = rng.random((n, n))
    t = t + t.T
    np.fill_diagonal(t, 0)
    pool = np.stack([t * np.exp(rng.normal(0, 0.2, (n, 1)) + rng.normal(0, 0.2, (1, n)))
                     for _ in range(3)])
    pool = 0.5 * (pool + pool.transpose(0, 2, 1))
    m = WongWang(t, params=dict(
        g=Param(50.0, fit=True, constraint=Interval(10, 90), prior=Uniform(10, 90)),
        node_gain=Param.sum_zero(n, 0.3)))
    prior = ConnectomePrior(t, pool=pool, sig_pool_eps=0.1)
    seen = []

    def nuisance(B, gen):
        out = prior(B, gen)
        seen.append(out)
        return out

    summary = lambda o: bold_node_summaries(o["bold"], t)
    theta, x = simulate_bank(m, ["g", "node_gain"], summary, 4, n_samples=20, warmup=5,
                             chunk=2, nuisance=nuisance)
    assert theta.shape == (4, 1 + n - 1) and x.shape == (4, 12 + 7 * n)
    gains = torch.cat([s["node_gain"] for s in seen])
    ng = m.params["node_gain"].value(theta[:, 1:])
    torch.testing.assert_close(ng, gains, atol=1e-6, rtol=0)
    # gains are the LS node gains of the simulated connectome
    w = torch.cat([s["sc"] for s in seen]) * torch.exp(gains[:, :, None] + gains[:, None, :])
    torch.testing.assert_close(ls_node_gains(w, t).float(), gains, atol=1e-5, rtol=0)
    # g still comes from the prior; same seed without nuisance gives the same g draws
    theta0, _ = simulate_bank(m, ["g", "node_gain"], summary, 4, n_samples=20, warmup=5, chunk=2)
    torch.testing.assert_close(theta0[:, 0], theta[:, 0])
    assert not torch.allclose(theta0[:, 1:], theta[:, 1:])


def test_default_flow_state_dict_layout_unchanged():
    """Checkpoints saved before the architecture options must still load."""
    from whobpyt.inference import ConditionalFlow

    keys = set(ConditionalFlow(3, 5).state_dict())
    assert {"embed.0.weight", "embed.2.weight", "layers.0.net.0.weight", "layers.0.net.2.weight",
            "layers.0.net.4.weight", "layers.8.mask"} <= keys
    assert not any(k.startswith("layers.9.") for k in keys)


def test_regularised_architecture_save_load_and_extras(tmp_path):
    from whobpyt.inference import ARCH_REGULARISED, ConditionalFlow

    flow = ConditionalFlow(4, 6, **ARCH_REGULARISED)
    assert len(flow.layers) == 12 and any(isinstance(m, torch.nn.Dropout) for m in flow.modules())
    g = torch.Generator().manual_seed(0)
    theta = torch.randn(600, 2, generator=g)
    x = torch.cat([theta, theta[:, :1] ** 2], 1) + 0.3 * torch.randn(600, 3, generator=g)
    arch = dict(ARCH_REGULARISED, n_layers=2, hidden=16, embed_dim=8, embed_widths=(16, 16))
    est = train_flow(theta, x, max_epochs=3, patience=2, weight_decay=1e-4, lr_plateau=True,
                     device="cpu", **arch)
    assert est.info["train"]["decoupled_weight_decay"] and est.info["arch"]["dropout"] == 0.1
    est.save(tmp_path / "reg.pt", names=["a", "b"], note={"k": 1})
    again = NPEEstimator.load(tmp_path / "reg.pt")
    assert again.flows[0].arch == est.flows[0].arch
    assert again.extra == {"names": ["a", "b"], "note": {"k": 1}}
    assert NPEEstimator.load_extra(tmp_path / "reg.pt") == again.extra
    obs = torch.tensor([0.5, -0.2, 0.3])
    torch.testing.assert_close(again.sample(obs, 50, seed=1), est.sample(obs, 50, seed=1))
    torch.testing.assert_close(again.log_prob(theta[:5], x[:5]), est.log_prob(theta[:5], x[:5]))
    with pytest.raises(ValueError):
        est.save(tmp_path / "bad.pt", state=1)


def test_old_checkpoint_without_arch_loads(tmp_path):
    g = torch.Generator().manual_seed(0)
    theta = torch.randn(300, 1, generator=g)
    est = train_flow(theta, theta + 0.5 * torch.randn(300, 1, generator=g), max_epochs=2,
                     hidden=16, embed_dim=8)
    est.save(tmp_path / "new.pt")
    ck = torch.load(tmp_path / "new.pt", weights_only=False)
    del ck["arch"]
    ck["info"].pop("arch")
    torch.save(ck, tmp_path / "old.pt")
    again = NPEEstimator.load(tmp_path / "old.pt")
    torch.testing.assert_close(again.sample(torch.tensor([0.3]), 20), est.sample(torch.tensor([0.3]), 20))
