"""BOLD summary features and FC PCA against the Bayesian RWW prototype."""

import numpy as np
import torch

from whobpyt.analysis import FCPCA, bold_node_summaries, bold_summaries, fc_lower

# ---- reference: prototype (whobpyt.depr.bayes_rww.model / spec), BOLD as (B, T, n) ----


def _corr(a, b):
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / torch.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def _zscore(bold):
    return (bold - bold.mean(-2, keepdim=True)) / bold.std(-2, keepdim=True, unbiased=False)


def _proto_global(bold, tmpl):
    sc = torch.as_tensor(tmpl, dtype=torch.float32)
    n = bold.shape[-1]
    z = _zscore(bold)
    ac = torch.stack([(z[..., k:, :] * z[..., :-k, :]).mean(-2) for k in range(1, 6)], -2)
    fc = z.transpose(-1, -2) @ z / z.shape[-2]
    m = torch.tril(torch.ones(n, n), -1) > 0
    fcl, scl, st = fc[..., m], sc[m], sc.sum(-1)
    fs = fc.sum(-1) - 1.0
    ev = torch.linalg.eigvalsh(fc)[..., -1] / n
    f = [ac[..., k, :].mean(-1) for k in range(5)] + [
        ac[..., 0, :].std(-1), _corr(ac[..., 0, :], st.expand_as(ac[..., 0, :])),
        fcl.mean(-1), fcl.std(-1), _corr(fcl, scl.expand_as(fcl)), _corr(fs, st.expand_as(fs)), ev]
    return torch.stack(f, -1)


def _proto_features(bold, tmpl, kind):
    n = bold.shape[-1]
    z = _zscore(bold)
    fc = z.transpose(1, 2) @ z / z.shape[1]
    off = ~torch.eye(n, dtype=torch.bool)
    fs = (fc * off).sum(2) / (n - 1)
    ac = torch.cat([(z[:, k:] * z[:, :-k]).mean(1) for k in range(1, 6)], 1)
    S = torch.as_tensor(tmpl, dtype=torch.float32)
    rr = _corr(fc[:, off].view(-1, n, n - 1), S[off].view(n, n - 1)[None])
    f = [_proto_global(bold, tmpl), fs, ac, rr]
    if kind == "v2":
        f.append((fc * S[None]).sum(2) / S.sum(1)[None])
    i, j = np.tril_indices(n, -1)
    return torch.cat(f, 1).numpy(), fc[:, i, j].numpy()


def _proto_fit_pca(fc, k, n_fit=8000):
    Z = np.arctanh(np.clip(np.asarray(fc[:n_fit], dtype=np.float32), -0.999, 0.999))
    Z = Z[np.isfinite(Z).all(1)]
    zm = Z.mean(0)
    _, _, Vt = np.linalg.svd(Z - zm, full_matrices=False)
    V = Vt[:k].astype(np.float32)
    return dict(mean=zm, V=V, scale=((Z - zm) @ V.T).std(0))


def _proto_features_from(F, fc, pca):
    Z = np.arctanh(np.clip(np.asarray(fc, dtype=np.float32), -0.999, 0.999))
    return np.column_stack([F, ((Z - pca["mean"]) @ pca["V"].T) / pca["scale"]]).astype(np.float32)


def _data(B=40, n=7, T=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(B, n, n, generator=g) * 0.6 + torch.eye(n)
    x = mix @ torch.randn(B, n, T, generator=g)
    x = x + 0.5 * torch.roll(x, 1, -1)
    rng = np.random.default_rng(seed)
    sc = rng.random((n, n))
    sc = sc + sc.T
    np.fill_diagonal(sc, 0)
    return x, sc


def test_node_summaries_match_prototype_v1_v2():
    x, sc = _data()
    B, n, _ = x.shape
    v1 = bold_node_summaries(x, sc)
    v2 = bold_node_summaries(x, sc, sc_weighted=True)
    p1, fcl = _proto_features(x.transpose(1, 2), sc, "v1")
    p2, _ = _proto_features(x.transpose(1, 2), sc, "v2")
    assert v1.shape == (B, 12 + 7 * n) and v2.shape == (B, 12 + 8 * n)
    np.testing.assert_allclose(v1.numpy(), p1, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(v2.numpy(), p2, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(v2[:, :12 + 7 * n], v1)          # v1 columns unchanged
    torch.testing.assert_close(v1[:, :12], bold_summaries(x, sc))
    np.testing.assert_allclose(fc_lower(x).numpy(), fcl, rtol=1e-5, atol=1e-6)


def test_fcpca_matches_prototype_and_round_trips():
    x, sc = _data(B=60)
    fcl = fc_lower(x).numpy()
    k = 5
    pca = FCPCA(k).fit(fcl)
    ref = _proto_fit_pca(fcl, k)
    np.testing.assert_allclose(pca.mean, ref["mean"], rtol=1e-6)
    np.testing.assert_allclose(pca.scale, ref["scale"], rtol=1e-5)
    F = np.zeros((10, 0), dtype=np.float32)
    want = _proto_features_from(F, fcl[:10], ref)
    np.testing.assert_allclose(pca.transform(fcl[:10]).numpy(), want, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pca.transform_signals(x[:10]).numpy(), want, rtol=1e-4, atol=1e-4)
    # standardised on the fitting set
    s = pca.transform(fcl).numpy()
    np.testing.assert_allclose(s.std(0), np.ones(k), rtol=1e-4)
    again = FCPCA.from_state(pca.state_dict())
    torch.testing.assert_close(again.transform(fcl), pca.transform(fcl))
