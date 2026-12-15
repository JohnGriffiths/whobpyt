"""Reduced Wong-Wang (RWW) network with Balloon-Windkessel BOLD (fMRI).

Each region has an excitatory (E) and an inhibitory (I) synaptic gating
variable (Deco et al. 2014), coupled through the structural connectome by its
graph Laplacian, followed by a Balloon-Windkessel haemodynamic model (x, f,
v, q) that produces BOLD. Equations, constants, Euler scheme, noise and state
saturation are those of the model in Griffiths et al. (2022),
``whobpyt.archive.griffiths2022.rww.RNNWWD`` without connection gains;
``tests/test_wong_wang.py`` checks the two agree.

Time step: the paper's code takes ``tr // step_size`` Euler steps per BOLD
sample, and ``0.75 // 0.05`` is 14.0 in floating point, not 15. So it
integrates 14 steps of 0.05 (0.7 model time units) per TR of 0.75 s. The
defaults here (``dt=0.05``, ``sample_period=0.7``) reproduce that; pass
``sample_period=0.75`` for 15 steps. For HCP data (TR 0.72 s) use
``dt=0.048, sample_period=0.72``: ``0.72 / 0.048`` is 15.000000000000002 in
floating point and the base class rounds it to 15 steps (exactly 0.72 model
time units per sample).

Local parameters ``g_EE``, ``g_IE``, ``g_EI``, ``I_0`` and ``sigma_in`` may be
shared by all regions (a Param of shape ``()``, values ``(B,)``) or set per
region (shape ``(N,)``, values ``(B, N)``). Optional regional log-deviations
``<name>_dev`` (``(N,)``; ``default_params(n, regional=...)`` adds them as
fitted sum-zero parameters, see :meth:`whobpyt.core.Param.sum_zero`) make
the effective value ``value * exp(<name>_dev)``: a shared value times
region-specific factors whose geometric mean is 1.

Per integration step (``L`` = Laplacian of the normalised connectome)::

    I_E = tanh(relu(W_E I_0 + c_EE E + g (L E) - c_IE I + stimulus))
    I_I = tanh(relu(W_I I_0 + c_EI E - I))
    E  <- E + dt (-E / tau_E + gamma_E (1 - E) H_E(I_E)) + sqrt(dt) sigma_in n_E
    I  <- I + dt (-I / tau_I + gamma_I H_I(I_I))         + sqrt(dt) sigma_in n_I
    x, f, v, q: Balloon-Windkessel driven by E
    E, I <- tanh(relu(.)); x <- tanh(x); f, v, q <- 1 + tanh(. - 1)   (saturation)

with ``c_XY = 0.001 + relu(g_XY)`` (legacy form) and, once per TR,
``bold = 100 V / E0 (k1 (1 - q) + k2 (1 - q / v) + k3 (1 - v)) + sigma_out n``.

Connectome: ``w_ij = sc_ij exp(node_gain_i + node_gain_j + edge_gain_ij)``,
symmetrised and scaled to unit Frobenius norm (``node_gain`` and
``edge_gain`` default to 0, i.e. the given connectome). Because of the
normalisation the mean of ``node_gain`` has no effect; to infer node gains
use the sum-zero parameterisation
(``node_gain=Param.sum_zero(N, sd)``). ``values['sc']`` (B, N, N), a
per-simulation connectome, replaces the stored ``sc`` (e.g. one connectome
per simulation drawn from a connectome prior,
:class:`whobpyt.simulate.ConnectomePrior`); the gains are still applied to
it. Legacy ``RNNWWD``'s
``fit_gains`` (``(1 + tanh w_bb) * sc``) is not reproduced; use the log
gains instead.

Legacy parameter mapping: ``sigma_in = 0.02 + relu(std_in)``,
``sigma_out = 0.001 + relu(std_out)``.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..core import Param, ParameterSet, Positive
from .base import NeuralMassModel, State

#: Fixed constants of the RWW and Balloon-Windkessel equations (Griffiths et al. 2022).
#: (The external input I_0 = 0.2 is the parameter ``I_0``.)
CONSTANTS = dict(W_E=1.0, tau_E=100.0, gamma_E=0.641 / 1000.0, W_I=0.7, tau_I=10.0,
                 gamma_I=1.0 / 1000.0, aE=310.0, bE=125.0, dE=0.16, aI=615.0,
                 bI=177.0, dI=0.087, alpha=0.32, rho=0.34, k1=2.38, k2=2.0, k3=0.48, V=0.02,
                 E0=0.34, tau_s=0.65, tau_f=0.41, tau_0=0.98)


#: Local parameters that may be per region and may carry a ``<name>_dev`` log-deviation.
REGIONAL = ("g_EE", "g_IE", "g_EI", "I_0", "sigma_in")
#: Default prior s.d. of the regional log-deviations (Bayesian RWW prototype).
REGIONAL_SD = dict(g_EE=0.1, g_IE=0.1, g_EI=0.1, I_0=0.1, sigma_in=0.8)


def default_params(n_nodes: int, regional=None, **overrides) -> ParameterSet:
    """Default parameters (nominal values of Griffiths et al. 2022).

    Parameters
    ----------
    n_nodes : int
        Number of regions N.
    regional : sequence of str or dict, optional
        Local parameters (from ``REGIONAL``) that get a regional
        log-deviation ``<name>_dev`` (N,): a fitted
        :meth:`~whobpyt.core.Param.sum_zero` parameter with prior s.d.
        ``REGIONAL_SD[name]`` (or the dict's value), so the effective value
        is ``<name> * exp(<name>_dev)``.
    **overrides
        Param objects or values replacing the defaults (or adding entries).
    """
    ps = {
        "g": Param(82.0, doc="global coupling"),
        "g_EE": Param(2.5, doc="local E->E gain"),
        "g_IE": Param(0.4473, doc="local I->E gain"),
        "g_EI": Param(0.501, doc="local E->I gain"),
        "I_0": Param(0.2, doc="external input current"),
        "sigma_in": Param(0.02, constraint=Positive(), doc="state noise s.d. (per sqrt(dt unit))"),
        "sigma_out": Param(0.021, constraint=Positive(), doc="BOLD observation noise s.d."),
        "node_gain": Param(np.zeros(n_nodes), doc="log connection gain per region, (N,)"),
        "edge_gain": Param(np.zeros((n_nodes, n_nodes)), doc="log gain per connection, (N, N)"),
    }
    if regional:
        sds = {r: REGIONAL_SD.get(r) for r in regional} if not isinstance(regional, dict) \
            else dict(regional)
        for r, sd in sds.items():
            if r not in REGIONAL:
                raise ValueError(f"{r!r} cannot be regional; choose from {REGIONAL}")
            ps[f"{r}_dev"] = Param.sum_zero(n_nodes, sd, doc=f"regional log-deviation of {r}, (N,)")
    ps.update({k: v if isinstance(v, Param) else Param(v) for k, v in overrides.items()})
    return ParameterSet(ps)


def _h(a, b, d, z):
    """Population transfer function (rate from input current)."""
    return (1e-5 + torch.abs(a * z - b)) / (1e-5 * d + torch.abs(1.0 - torch.exp(-d * (a * z - b))))


def _regional(t):
    """Parameter values (B,) -> (B, 1) (shared by all regions); (B, N) unchanged."""
    return t if t.dim() == 2 else t.reshape(t.shape[0], 1)


def _local(v, name):
    """Value of local parameter ``name``, (B, 1) or (B, N), times ``exp(<name>_dev)`` if present."""
    x = _regional(v[name])
    dev = v.get(f"{name}_dev")
    return x if dev is None else x * torch.exp(dev)


class WongWang(NeuralMassModel):
    """Reduced Wong-Wang network with BOLD output.

    Parameters
    ----------
    sc : array (N, N)
        Structural connectome (symmetrised and normalised internally).
    params : ParameterSet or dict of overrides
        See :func:`default_params`.
    dt, sample_period : float
        Integration step and model time per BOLD sample (defaults 0.05 and
        0.7: the paper's 14 steps per TR; ``dt=0.048, sample_period=0.72``
        gives 15 steps for HCP's TR, see the module docstring).
    regional : sequence of str or dict, optional
        Passed to :func:`default_params` (only when ``params`` is not a
        ParameterSet).

    ``values`` given to ``forward`` may also contain ``'sc'`` (B, N, N), a
    connectome per batch member replacing the stored one (gains still
    apply).

    Outputs ``'bold'`` (B, N, T) and states ``E, I, x, f, v, q`` (B, N, T),
    one sample per TR. Stimulus (optional) adds to the excitatory input
    current, shape (B or 1, N, T, steps_per_sample).
    """

    state_names = ("E", "I", "x", "f", "v", "q")
    output_names = ("bold",)
    model_name = "wong_wang"

    def __init__(self, sc, params: ParameterSet | dict | None = None, *, dt: float = 0.05,
                 sample_period: float = 0.7, regional=None):
        sc = torch.as_tensor(np.asarray(sc), dtype=torch.float32)
        n = sc.shape[0]
        if not isinstance(params, ParameterSet):
            params = default_params(n, regional=regional, **(params or {}))
        super().__init__(params, dt=dt, sample_period=sample_period)
        self.n_nodes = n
        self.register_buffer("sc", sc)

    def extra_value_shapes(self) -> dict[str, tuple[int, ...]]:
        """``values['sc']`` (B, N, N): per-simulation connectome."""
        return {"sc": (self.n_nodes, self.n_nodes)}

    # ------------------------------------------------------------------
    def initial_state(self, batch: int = 1, generator: torch.Generator | None = None) -> State:
        """``0.45 U(0, 1)`` for every variable, plus 1 for f, v, q (as in the paper's code)."""
        x = 0.45 * torch.rand(batch, self.n_nodes, 6, generator=generator, device=self.device)
        x[..., 3:] += 1.0
        return {"x": x}

    def laplacian(self, v: dict[str, torch.Tensor]) -> torch.Tensor:
        """Graph Laplacian of the normalised, gain-weighted connectome, (B, N, N).

        Uses ``v['sc']`` (B, N, N) instead of the stored connectome if present.
        """
        ng, eg = v["node_gain"], v["edge_gain"]
        sc = v.get("sc")
        sc = self.sc.unsqueeze(0) if sc is None else sc
        logw = ng.reshape(ng.shape[0], -1, 1) + ng.reshape(ng.shape[0], 1, -1) + eg
        w = sc * torch.exp(logw)
        w = 0.5 * (w + w.transpose(-1, -2))
        w = w / torch.linalg.matrix_norm(w, keepdim=True)
        return w - torch.diag_embed(w.sum(-1))

    def forward(self, state: State, n_samples: int, stimulus: torch.Tensor | None = None,
                values: dict[str, torch.Tensor] | None = None,
                generator: torch.Generator | None = None):
        v = self.resolve_values(values)
        B = self.batch_size(v, state)
        X = state["x"].expand(B, -1, -1)
        E, I, x, f, vv, q = X.unbind(-1)
        N, dev, c = self.n_nodes, X.device, CONSTANTS
        relu = torch.nn.functional.relu

        L = self.laplacian(v)
        Lt = L.transpose(-1, -2)
        if Lt.shape[0] != B:
            Lt = Lt.expand(B, -1, -1)
        g = _regional(v["g"])
        c_EE, c_IE, c_EI = (0.001 + relu(_local(v, k)) for k in ("g_EE", "g_IE", "g_EI"))
        I_0 = _local(v, "I_0")
        sig_in = _local(v, "sigma_in") * math.sqrt(self.dt)
        sig_out = _regional(v["sigma_out"])
        dt, ia = self.dt, 1.0 / c["alpha"]
        one_minus_rho = torch.tensor(1.0 - c["rho"], device=dev)
        bold_scale = 100.0 * c["V"] / c["E0"]

        rec = {k: [] for k in ("bold",) + self.state_names}
        for i in range(n_samples):
            for s in range(self.steps_per_sample):
                noise = torch.randn(B, N, 2, generator=generator, device=dev)
                LE = torch.bmm(E.unsqueeze(1), Lt).squeeze(1)   # (L @ E) per member
                drive = c["W_E"] * I_0 + c_EE * E + g * LE - c_IE * I
                if stimulus is not None:
                    drive = drive + stimulus[:, :, i, s]
                I_E = torch.tanh(relu(drive))
                I_I = torch.tanh(relu(c["W_I"] * I_0 + c_EI * E - I))
                r_E = _h(c["aE"], c["bE"], c["dE"], I_E)
                r_I = _h(c["aI"], c["bI"], c["dI"], I_I)
                E_n = E + dt * (-E / c["tau_E"] + c["gamma_E"] * (1.0 - E) * r_E) \
                    + sig_in * noise[..., 0]
                I_n = I + dt * (-I / c["tau_I"] + c["gamma_I"] * r_I) + sig_in * noise[..., 1]
                x_n = x + dt * (E - x / c["tau_s"] - (f - 1.0) / c["tau_f"])
                f_n = f + dt * x
                v_ia = torch.pow(vv, ia)
                v_n = vv + dt * (f - v_ia) / c["tau_0"]
                q_n = q + dt * (f * (1.0 - torch.pow(one_minus_rho, 1.0 / f)) / c["rho"]
                                - q * v_ia / vv) / c["tau_0"]
                E = torch.tanh(1e-5 + relu(E_n))
                I = torch.tanh(1e-5 + relu(I_n))
                x = torch.tanh(x_n)
                f = 1.0 + torch.tanh(f_n - 1.0)
                vv = 1.0 + torch.tanh(v_n - 1.0)
                q = 1.0 + torch.tanh(q_n - 1.0)
            out_noise = torch.randn(B, N, generator=generator, device=dev)
            bold = bold_scale * (c["k1"] * (1.0 - q) + c["k2"] * (1.0 - q / vv)
                                 + c["k3"] * (1.0 - vv)) + sig_out * out_noise
            for k, t in zip(("bold",) + self.state_names, (bold, E, I, x, f, vv, q)):
                rec[k].append(t)
        outputs = {k: torch.stack(t, -1) for k, t in rec.items()}
        return outputs, {"x": torch.stack([E, I, x, f, vv, q], -1)}
