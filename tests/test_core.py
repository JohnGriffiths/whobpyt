"""Parameters, constraints and priors."""

import math

import numpy as np
import pytest
import torch

from whobpyt.core import (Interval, LogNormal, Normal, Param, ParameterSet, Positive, Real,
                          Uniform, constraint_from_spec)


@pytest.mark.parametrize("c", [Real(), Real(offset=2.0), Positive(), Positive(0.1),
                               Positive(transform="softplus"), Interval(-1.0, 3.0)])
def test_constraint_roundtrip_and_jacobian(c):
    u = torch.linspace(-3, 3, 7, dtype=torch.float64)
    x = c.to_value(u)
    assert torch.allclose(c.to_raw(x), u, atol=1e-6)
    # log|dx/du| against autograd
    u_req = u.clone().requires_grad_(True)
    (dx,) = torch.autograd.grad(c.to_value(u_req).sum(), u_req)
    assert torch.allclose(c.log_abs_det_jacobian(u), torch.log(dx.abs()), atol=1e-6)
    assert constraint_from_spec(c.spec()).spec() == c.spec()


def test_fixed_and_fitted_params_are_registered():
    ps = ParameterSet(a=Param(100.0, fit=True, constraint=Positive()), B=22.0,
                      w=Param(np.zeros((3, 3)), fit=True))
    names = dict(ps.named_parameters())
    assert set(names) == {"a.raw", "w.raw"}
    assert "B.raw" in dict(ps.named_buffers())
    assert ps.fitted_names == ["a", "w"]
    assert set(ps.state_dict()) >= {"a.raw", "B.raw", "w.raw"}


def test_values_are_batched():
    ps = ParameterSet(a=Param(2.0, fit=True), v=Param(np.ones(4)))
    v = ps.values()
    assert v["a"].shape == (1,) and v["v"].shape == (1, 4)
    v = ps.values({"a": torch.zeros(5)})
    assert v["a"].shape == (5,) and v["v"].shape == (1, 4)


def test_log_prior_value_space_includes_jacobian():
    p = Param(2.0, fit=True, prior=LogNormal(0.0, 1.0), constraint=Positive())
    u = torch.tensor([0.3])
    expected = torch.distributions.LogNormal(0.0, 1.0).log_prob(torch.exp(u)) + u
    assert torch.allclose(p.log_prior(u), expected)
    # LogNormal on value with exp transform == Normal on raw
    assert torch.allclose(p.log_prior(u), torch.distributions.Normal(0.0, 1.0).log_prob(u))


def test_log_prior_raw_space_and_array_sum():
    p = Param(np.ones(3), fit=True, prior=Normal(0.0, 1.0), prior_on="raw")
    raw = torch.zeros(2, 3)
    assert p.log_prior(raw).shape == (2,)
    assert torch.allclose(p.log_prior(raw), torch.full((2,), 3 * -0.5 * math.log(2 * math.pi)))


def test_flatten_roundtrip_and_prior_sampling():
    ps = ParameterSet(a=Param(1.0, fit=True, prior=Normal(1.0, 0.1)),
                      w=Param(np.zeros((2, 2)), fit=True, prior=Normal(0.0, 1.0)),
                      s=Param(0.5, fit=True, prior=Uniform(0.0, 1.0), constraint=Interval(0, 1)))
    layout = ps.layout()
    raw = ps.sample_prior_raw(10)
    assert raw["w"].shape == (10, 2, 2)
    flat = ParameterSet.flatten(raw, layout)
    assert flat.shape == (10, 6)
    back = ParameterSet.unflatten(flat, layout)
    assert all(torch.equal(back[k], raw[k]) for k in raw)
    assert torch.isfinite(ps.log_prior(raw)).all()


def test_spec_roundtrip():
    ps = ParameterSet(a=Param(3.0, fit=True, prior=Normal(3.0, 1.0), constraint=Positive(1.0)),
                      b=4.0)
    ps2 = ParameterSet.from_spec(ps.spec())
    assert ps2.spec() == ps.spec()
    assert ps2.summary()[0]["name"] == "a"
