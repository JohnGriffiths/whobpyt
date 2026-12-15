"""The batched JansenRit reproduces the legacy JansenRitModel."""

import numpy as np
import pytest
import torch

from whobpyt.compat import param_from_legacy, stimulus_from_legacy
from whobpyt.datatypes import Parameter as par
from whobpyt.models.jansen_rit import JansenRit


@pytest.fixture
def legacy_and_new(make_jr_model):
    leg = make_jr_model(use_fit_gains=True, TRs_per_window=10)
    with torch.no_grad():  # non-trivial gains
        for w in (leg.w_p2e, leg.w_p2i, leg.w_p2p):
            w.add_(0.3 * torch.randn_like(w))
    return leg, JansenRit.from_legacy(leg)


def test_param_from_legacy_preserves_values():
    p = par(np.log(1.5), np.log(1.5), 0.1, True, True, lb=0.1)
    q = param_from_legacy(p)
    assert torch.allclose(q.value(), p.value())
    assert torch.allclose(q.raw, p.val)
    assert q.fit and q.prior is not None and q.prior_on == "raw"


def test_forward_matches_legacy(legacy_and_new, toy_network):
    leg, new = legacy_and_new
    n = toy_network["n_nodes"]
    X = leg.createIC(0)
    hE = leg.createDelayIC(0)
    hE[:, 0] = X[:, 0]
    u = np.zeros((n, 10, 10))
    u[:, :, 3:6] = 1000
    state = {"x": X[None].clone(), "history": hE[None].clone()}
    for win in range(3):
        torch.manual_seed(win)
        out_l, hE_n = leg(torch.tensor(u, dtype=torch.float32), X, hE.clone())
        torch.manual_seed(win)
        out_n, state = new(state, 10, stimulus_from_legacy(u))
        for k in ["P", "E", "I", "Pv", "Ev", "Iv"]:
            np.testing.assert_allclose(out_n[k][0].detach(), out_l[k].detach(), atol=1e-5)
        np.testing.assert_allclose(out_n["eeg"][0].detach(), out_l["eeg"].detach(),
                                   rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(state["history"][0].detach(), hE_n.detach(), atol=1e-5)
        X, hE = out_l["current_state"].detach(), hE_n.detach()
        state = new.detach_state(state)


def test_parameters_registered(legacy_and_new):
    _, new = legacy_and_new
    names = {n for n, _ in new.named_parameters()}
    assert {"params.a.raw", "params.w_p2p.raw", "params.mu.raw"} <= names
    assert "params.lm.raw" in dict(new.named_buffers())


def test_linear_delays_give_mu_gradient(toy_network):
    from whobpyt.core import Param, Positive
    net = toy_network
    grads = {}
    for mode in ("legacy", "linear"):
        m = JansenRit(net["sc"], net["dist"], net["lm"], delay_mode=mode,
                      params={"mu": Param(1.5, fit=True, constraint=Positive()), "std_in": 0.0})
        out, _ = m(m.initial_state(1, torch.Generator().manual_seed(0)), 30)
        loss = out["eeg"].pow(2).sum()
        # integer delays cut the graph: mu cannot influence the loss's gradient
        grads[mode] = torch.autograd.grad(loss, m.params.mu.raw)[0] if loss.requires_grad else None
    assert grads["legacy"] is None
    assert float(grads["linear"].abs()) > 0
