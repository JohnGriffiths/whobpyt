"""Connectome priors (nuisance for NPE) and least-squares node gains."""

import numpy as np
import pytest
import torch

from whobpyt.simulate import ConnectomePrior, ls_node_gains

N = 10


def _proto_ls_gains(w, tmpl):
    """Reference: the Bayesian RWW prototype's ``spec.ls_gains``."""
    n = len(tmpl)
    e = np.triu((tmpl > 0) & (w > 0), 1)
    I, J = np.nonzero(e)
    y = np.log(w[I, J] / tmpl[I, J])
    A = np.zeros((len(y), n))
    A[np.arange(len(y)), I] = 1
    A[np.arange(len(y)), J] = 1
    a = np.linalg.lstsq(A, y, rcond=None)[0]
    return a - a.mean()


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    t = rng.random((N, N)) * (rng.random((N, N)) < 0.8)
    t = np.triu(t, 1)
    t = t + t.T
    pool = []
    for _ in range(4):
        a = rng.normal(0, 0.3, N)
        e = np.triu(rng.normal(0, 0.2, (N, N)), 1)
        w = t * np.exp(a[:, None] + a[None] + e + e.T) * (rng.random((N, N)) < 0.9)
        w = np.triu(w, 1)
        pool.append(w + w.T)
    return t, np.stack(pool)


def test_ls_node_gains_matches_prototype(data):
    t, pool = data
    for w in pool:
        np.testing.assert_allclose(ls_node_gains(w, t).numpy(), _proto_ls_gains(w, t), atol=1e-10)
    assert ls_node_gains(pool, t).shape == (4, N)
    # exact on a pure node-gain model
    a = np.linspace(-0.4, 0.4, N)
    np.testing.assert_allclose(ls_node_gains(3.0 * t * np.exp(a[:, None] + a[None]), t).numpy(),
                               a - a.mean(), atol=1e-10)


def test_parametric_prior_statistics(data):
    t, _ = data
    prior = ConnectomePrior(t, sig_eta=0.3, sig_eps=0.2)
    s = prior.sample(4000, torch.Generator().manual_seed(0))
    sc, eta = s["sc"].double(), s["node_gain"].double()
    assert sc.shape == (4000, N, N) and eta.shape == (4000, N)
    torch.testing.assert_close(torch.linalg.matrix_norm(sc), torch.ones(4000, dtype=torch.float64))
    torch.testing.assert_close(sc, sc.transpose(1, 2))
    assert float(eta.sum(1).abs().max()) < 1e-5
    # centred N(0, 0.3^2): per-element s.d. 0.3 sqrt((n - 1) / n)
    assert abs(float(eta.std()) - 0.3 * np.sqrt((N - 1) / N)) < 0.01
    # log(sc / t) - eta_i - eta_j = eps_ij + per-draw constant; eps sd 0.2
    i, j = np.nonzero(np.triu(t, 1))
    r = torch.log(sc[:, i, j] / torch.as_tensor(t[i, j])) - eta[:, i] - eta[:, j]
    r = r - r.mean(1, keepdim=True)
    assert abs(float(r.std()) * np.sqrt(len(i) / (len(i) - 1)) - 0.2) < 0.01
    assert (sc[:, t == 0] == 0).all()


@pytest.mark.parametrize("sig_pool_eps", [0.0, 0.15])
def test_empirical_prior_target_is_ls_projection(data, sig_pool_eps):
    t, pool = data
    prior = ConnectomePrior(t, pool=pool, sig_xi=0.1, sig_pool_eps=sig_pool_eps)
    np.testing.assert_allclose(prior.pool_gains.numpy(),
                               np.stack([_proto_ls_gains(w, t) for w in pool]), atol=1e-10)
    s = prior.sample(64, torch.Generator().manual_seed(1))
    k = s["pool_index"]
    assert set(k.tolist()) == {0, 1, 2, 3}
    torch.testing.assert_close(torch.linalg.matrix_norm(s["sc"]), torch.ones(64))
    # target = LS node gains of the drawn connectome (exact, also with edge noise)
    torch.testing.assert_close(s["node_gain"], ls_node_gains(s["sc"], t).float(),
                               atol=2e-5, rtol=0)
    # the connectome is the pool member up to node gains (and edge noise)
    for b in range(4):
        w = pool[int(k[b])]
        m = w > 0
        lr = np.log(s["sc"][b].double().numpy()[m] / w[m])
        assert (s["sc"][b].numpy()[~m] == 0).all()
        if sig_pool_eps == 0:
            xi = (s["node_gain"][b].double() - prior.pool_gains[int(k[b])]).numpy()
            ii, jj = np.nonzero(m)
            d = lr - xi[ii] - xi[jj]
            assert np.ptp(d) < 1e-4  # only the normalisation constant remains
    # xi spread
    xi = s["node_gain"].double() - prior.pool_gains[k]
    if sig_pool_eps == 0:
        assert abs(float(xi.std()) - 0.1 * np.sqrt((N - 1) / N)) < 0.03


def test_nuisance_reproduces_drawn_connectome(data):
    from whobpyt.models import WongWang
    t, pool = data
    prior = ConnectomePrior(t, pool=pool, sig_pool_eps=0.1)
    nu = prior(5, torch.Generator().manual_seed(2))
    s = prior.sample(5, torch.Generator().manual_seed(2))
    m = WongWang(t)
    L = m.laplacian({**m.params.values(), **nu})
    w = s["sc"]
    torch.testing.assert_close(L, w - torch.diag_embed(w.sum(-1)), atol=1e-5, rtol=1e-4)
