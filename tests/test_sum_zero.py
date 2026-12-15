"""SumZero constraint: n values summing to zero from n - 1 raw coordinates."""

import math

import numpy as np
import torch

from whobpyt.core import Normal, Param, ParameterSet, SumZero, helmert_basis


def test_helmert_basis_is_orthonormal_and_sum_zero():
    H = helmert_basis(7)
    assert H.shape == (7, 6)
    torch.testing.assert_close(H.T @ H, torch.eye(6, dtype=torch.float64))
    torch.testing.assert_close(H.sum(0), torch.zeros(6, dtype=torch.float64))


def test_round_trip_and_projection():
    c = SumZero(5)
    u = torch.randn(3, 4, generator=torch.Generator().manual_seed(0))
    x = c.to_value(u)
    assert x.shape == (3, 5)
    torch.testing.assert_close(x.sum(-1), torch.zeros(3), atol=1e-6, rtol=0)
    torch.testing.assert_close(c.to_raw(x), u, atol=1e-6, rtol=0)
    # to_raw drops the mean: value -> raw -> value centres
    y = torch.randn(5, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(c.to_value(c.to_raw(y)), y - y.mean(), atol=1e-6, rtol=0)
    assert c.value_shape((3, 4)) == (3, 5)
    assert c.log_abs_det_jacobian(u).shape == u.shape


def test_param_sum_zero_shapes_prior_and_spec():
    n = 6
    p = Param.sum_zero(n, 0.3, value=np.arange(n, dtype=float))
    assert p.shape == (n - 1,) and p.value_shape == (n,)
    torch.testing.assert_close(p.value(), torch.arange(n, dtype=torch.float32) - 2.5)
    # prior: raw ~ N(0, 0.3^2 I_{n-1})
    torch.manual_seed(0)
    s = p.sample_raw(20000)
    assert s.shape == (20000, n - 1)
    assert abs(float(s.std()) - 0.3) < 0.01
    torch.testing.assert_close(torch.cov(s.T), 0.09 * torch.eye(n - 1), atol=0.006, rtol=0)
    u = torch.randn(4, n - 1)
    lp = p.log_prior(u)
    expect = -0.5 * (u ** 2).sum(-1) / 0.09 - (n - 1) * math.log(0.3 * math.sqrt(2 * math.pi))
    torch.testing.assert_close(lp, expect)
    # prior on the value: same draws in law, same density up to a constant
    q = Param(np.zeros(n), fit=True, prior=Normal(0.0, 0.3), constraint=SumZero(n))
    s2 = q.sample_raw(20000)
    assert s2.shape == (20000, n - 1) and abs(float(s2.std()) - 0.3) < 0.01
    d = q.log_prior(u) - lp
    torch.testing.assert_close(d, d[0].expand(4))
    # spec round trip and ParameterSet flattening
    r = Param.from_spec(p.spec())
    torch.testing.assert_close(r.value(), p.value())
    assert r.constraint.spec() == {"type": "sumzero", "n": n}
    ps = ParameterSet(eta=p)
    layout = ps.layout()
    assert layout == [("eta", torch.Size([n - 1]))]
    raw = ParameterSet.unflatten(torch.randn(3, n - 1), layout)
    assert ps.values(raw)["eta"].shape == (3, n)
    assert ps.values()["eta"].shape == (1, n)
