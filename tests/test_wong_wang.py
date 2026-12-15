"""Reduced Wong-Wang (fMRI) model: legacy equivalence, batching, gradients."""

import numpy as np
import pytest
import torch

from whobpyt.models import WongWang


@pytest.fixture(scope="module")
def sc():
    rng = np.random.default_rng(0)
    w = rng.random((8, 8))
    w = np.log1p(0.5 * (w + w.T))
    np.fill_diagonal(w, 0)
    return w / np.linalg.norm(w)


def test_matches_griffiths2022_rnnwwd(sc):
    """Same noise and initial state as the paper's RNNWWD -> same BOLD and states."""
    from whobpyt.archive.griffiths2022.rww import RNNWWD

    n, T = sc.shape[0], 12
    p = dict(g=55.0, g_EE=2.1, g_IE=0.4473, g_EI=0.501)
    m = WongWang(sc, params=dict(p, sigma_in=0.02 + 0.03, sigma_out=0.001 + 0.02))
    x0 = m.initial_state(1, torch.Generator().manual_seed(0))
    gen = torch.Generator().manual_seed(1)
    out, _ = m({"x": x0["x"].clone()}, T, generator=gen)

    # replay the model's noise draws in the legacy layout
    gen = torch.Generator().manual_seed(1)
    n_in = torch.zeros(n, 14, T, 2)  # the paper's code: 0.75 // 0.05 = 14 steps
    n_out = torch.zeros(n, T)
    for t in range(T):
        for h in range(14):
            n_in[:, h, t] = torch.randn(1, n, 2, generator=gen)[0]
        n_out[:, t] = torch.randn(1, n, generator=gen)[0]
    torch.manual_seed(0)
    ref = RNNWWD(2, n, T, 0.05, 0.75, sc, False)
    with torch.no_grad():
        ref.g.data = torch.tensor(p["g"])
        ref.g_EE.data = torch.tensor(p["g_EE"])
        ref.g_IE.data = torch.tensor(p["g_IE"])
        ref.g_EI.data = torch.tensor(p["g_EI"])
        ref.std_in.data = torch.tensor(0.03)
        ref.std_out.data = torch.tensor(0.02)
        o = ref(n_in, n_out, x0["x"][0].clone())
    torch.testing.assert_close(out["bold"][0], o["bold_batch"], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out["q"][0], o["q_batch"], rtol=1e-5, atol=1e-6)
    assert m.steps_per_sample == ref.hidden_size == 14


def test_batch_members_are_independent(sc):
    m = WongWang(sc)
    state = m.initial_state(3, torch.Generator().manual_seed(0))
    vals = {"g": torch.tensor([40.0, 60.0, 80.0]), "g_EE": torch.tensor([1.5, 2.0, 2.5]),
            "node_gain": 0.2 * torch.randn(3, sc.shape[0], generator=torch.Generator().manual_seed(2))}
    zero = {"sigma_in": torch.full((3,), 1e-12), "sigma_out": torch.full((3,), 1e-12)}
    batched, _ = m({k: v.clone() for k, v in state.items()}, 6, values={**vals, **zero})
    for b in range(3):
        one = {k: v[b:b + 1] for k, v in {**vals, **zero}.items()}
        alone, _ = m({k: v[b:b + 1].clone() for k, v in state.items()}, 6, values=one)
        torch.testing.assert_close(batched["bold"][b:b + 1], alone["bold"], rtol=1e-5, atol=1e-6)


def test_shapes_determinism_and_gradients(sc):
    from whobpyt.core import Param
    m = WongWang(sc, params=dict(g=Param(60.0, fit=True), g_EE=Param(2.0, fit=True),
                                 node_gain=Param(np.zeros(sc.shape[0]), fit=True)))
    st = m.initial_state(2, torch.Generator().manual_seed(0))
    out, new = m(st, 5, generator=torch.Generator().manual_seed(3))
    assert out["bold"].shape == (2, sc.shape[0], 5)
    assert all(out[k].shape == (2, sc.shape[0], 5) for k in m.state_names)
    assert new["x"].shape == (2, sc.shape[0], 6)
    again, _ = m(st, 5, generator=torch.Generator().manual_seed(3))
    torch.testing.assert_close(out["bold"], again["bold"])
    out["bold"].pow(2).sum().backward()
    for k in ("g", "g_EE", "node_gain"):
        grad = m.params[k].raw.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_gains_zero_is_given_connectome(sc):
    m = WongWang(sc)
    L = m.laplacian(m.params.values())[0]
    w = torch.as_tensor(sc, dtype=torch.float32)
    w = w / torch.linalg.matrix_norm(w)
    torch.testing.assert_close(L, w - torch.diag(w.sum(-1)))


def test_hcp_timing_gives_15_steps(sc):
    """dt=0.048, sample_period=0.72 (HCP TR): 0.72 / 0.048 rounds to 15 steps."""
    m = WongWang(sc, dt=0.048, sample_period=0.72)
    assert m.steps_per_sample == 15
    assert WongWang(sc).steps_per_sample == 14
    assert WongWang(sc, sample_period=0.75).steps_per_sample == 15


def test_defaults_unchanged_by_regional_options(sc):
    """I_0 as a parameter, per-region values equal to the shared value and zero
    deviations all reproduce the default model."""
    n = sc.shape[0]
    st = WongWang(sc).initial_state(2, torch.Generator().manual_seed(0))
    run = lambda m, **kw: m({k: v.clone() for k, v in st.items()}, 4,
                            generator=torch.Generator().manual_seed(1), **kw)[0]["bold"]
    ref = run(WongWang(sc))
    per_region = dict(g_EE=np.full(n, 2.5), g_IE=np.full(n, 0.4473), g_EI=np.full(n, 0.501),
                      I_0=np.full(n, 0.2), sigma_in=np.full(n, 0.02))
    torch.testing.assert_close(run(WongWang(sc, params=per_region)), ref)
    m = WongWang(sc, regional=("g_EE", "g_IE", "g_EI", "I_0", "sigma_in"))
    assert m.params["g_EE_dev"].shape == (n - 1,) and m.params["g_EE_dev"].value_shape == (n,)
    torch.testing.assert_close(run(m), ref)
    # values['sc'] equal to the stored connectome changes nothing
    torch.testing.assert_close(run(WongWang(sc), values={"sc": torch.as_tensor(
        sc, dtype=torch.float32).expand(2, n, n)}), ref)


def test_regional_deviation_is_base_times_exp(sc):
    n = sc.shape[0]
    dev = torch.linspace(-0.3, 0.3, n)
    dev = dev - dev.mean()
    st = WongWang(sc).initial_state(1, torch.Generator().manual_seed(0))
    run = lambda m, v: m({k: x.clone() for k, x in st.items()}, 3, values=v,
                         generator=torch.Generator().manual_seed(1))[0]["bold"]
    for name, base in (("g_EE", 2.0), ("I_0", 0.25), ("sigma_in", 0.03)):
        m = WongWang(sc, regional=(name,))
        a = run(m, {name: torch.tensor([base]), f"{name}_dev": dev[None]})
        b = run(WongWang(sc), {name: (base * torch.exp(dev))[None]})
        torch.testing.assert_close(a, b)


def test_batch_independence_per_region_params_and_sc(sc):
    """Batched per-region parameters, deviations and connectomes do not mix members."""
    n = sc.shape[0]
    g = torch.Generator().manual_seed(5)
    m = WongWang(sc, regional=("g_IE",))
    vals = {"g_EE": 2.0 + 0.3 * torch.rand(3, n, generator=g),
            "I_0": 0.2 + 0.05 * torch.rand(3, n, generator=g),
            "g_EI": torch.tensor([0.45, 0.5, 0.55]),
            "g_IE_dev": m.params["g_IE_dev"].value(0.2 * torch.randn(3, n - 1, generator=g)),
            "sc": torch.as_tensor(sc, dtype=torch.float32) * torch.exp(
                0.3 * torch.randn(3, 1, n, generator=g)).transpose(1, 2).mul(
                torch.exp(0.3 * torch.randn(3, 1, n, generator=g))),
            "sigma_in": torch.full((3, n), 1e-12), "sigma_out": torch.full((3,), 1e-12)}
    vals["sc"] = 0.5 * (vals["sc"] + vals["sc"].transpose(1, 2))
    state = m.initial_state(3, torch.Generator().manual_seed(0))
    batched, _ = m({k: v.clone() for k, v in state.items()}, 6, values=vals)
    outs = []
    for b in range(3):
        one = {k: v[b:b + 1] for k, v in vals.items()}
        alone, _ = m({k: v[b:b + 1].clone() for k, v in state.items()}, 6, values=one)
        torch.testing.assert_close(batched["bold"][b:b + 1], alone["bold"], rtol=1e-5, atol=1e-6)
        outs.append(alone["bold"])
    assert not torch.allclose(outs[0], outs[1])


def test_sc_override_and_simulator(sc):
    """values['sc'] replaces the stored connectome (gains still apply), also via Simulator."""
    from whobpyt.simulate import Simulator
    n = sc.shape[0]
    other = np.roll(sc, 1, axis=(0, 1))
    ng = 0.2 * torch.randn(1, n, generator=torch.Generator().manual_seed(0))
    L1 = WongWang(sc).laplacian({**WongWang(sc).params.values(), "node_gain": ng,
                                 "sc": torch.as_tensor(other, dtype=torch.float32)[None]})
    L2 = WongWang(other).laplacian({**WongWang(other).params.values(), "node_gain": ng})
    torch.testing.assert_close(L1, L2)
    r1 = Simulator(WongWang(sc)).run(n_samples=3, values={"sc": other[None]}, seed=0)
    r2 = Simulator(WongWang(other)).run(n_samples=3, seed=0)
    np.testing.assert_allclose(r1["bold"], r2["bold"], rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        Simulator(WongWang(sc)).run(n_samples=2, values={"sc": np.zeros((1, n))})


def test_sum_zero_node_gain_gradients(sc):
    from whobpyt.core import Param
    n = sc.shape[0]
    m = WongWang(sc, params=dict(node_gain=Param.sum_zero(n, 0.3)), regional={"sigma_in": 0.5})
    assert set(m.params.fitted_names) == {"sigma_in_dev", "node_gain"}
    st = m.initial_state(2, torch.Generator().manual_seed(0))
    out, _ = m(st, 3, generator=torch.Generator().manual_seed(3))
    out["bold"].pow(2).sum().backward()
    for k in ("node_gain", "sigma_in_dev"):
        grad = m.params[k].raw.grad
        assert grad.shape == (n - 1,) and torch.isfinite(grad).all() and grad.abs().sum() > 0
