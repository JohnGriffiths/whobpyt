"""Connectome-based Jansen-Rit model of M/EEG (batched, differentiable).

This is a re-implementation of the legacy
:class:`whobpyt.models.jansen_rit.JansenRitModel` with the same equations.
With the default numerical options (``delay_mode='legacy'``,
``noise_scaling='legacy'``) it reproduces the legacy simulation to
floating-point precision (see ``tests/test_jr_legacy_equivalence.py``).

What changed relative to the legacy class
-----------------------------------------
* All parameters, including the connection gains and the lead field, are
  :class:`~whobpyt.core.Param` objects registered with PyTorch.
* A leading batch dimension: one call simulates ``B`` parameter sets,
  initial conditions and noise realisations in parallel.
* The delayed coupling is gathered once per output sample instead of once
  per integration step (it only changes once per sample), which is much
  faster and avoids in-place writes inside the autograd graph.
* Optional improvements, off by default to stay faithful to the legacy
  numerics:

  - ``delay_mode='linear'``: fractional delays by linear interpolation in
    a correctly-shifted history buffer, so the conduction velocity ``mu``
    receives gradients (with integer delays its gradient is always zero).
  - ``noise_scaling='sde'``: Euler-Maruyama scaling (noise / sqrt(dt)), so
    results do not depend on the integration step.

Equations
---------
For every region, with ``S(v) = vmax / (1 + exp(r (v0 - v)))``::

    rP = S(E - I)      + g   * L_p2p + noise + k * ki * u
    rE = c2 * S(c1 P)  + g_f * L_p2e + noise
    rI = c4 * S(c3 P)  + g_b * L_p2i + noise
    r  = input_bound * tanh(r / input_bound)          (each of rP, rE, rI)

    dP/dt = Pv     dPv/dt = A a rP - 2 a Pv - a^2 P
    dE/dt = Ev     dEv/dt = A a rE - 2 a Ev - a^2 E
    dI/dt = Iv     dIv/dt = B b rI - 2 b Iv - b^2 I

Each state is then saturated, ``x = state_bound * tanh(x / state_bound)``.
``L_*`` are delayed long-range inputs from ``P`` in other regions through
the gain-scaled, norm-normalised connectivity ``exp(w_*) * sc`` (``w_p2p``
symmetrised), plus a Laplacian (row-sum) term if ``use_laplacian``. The
M/EEG output is ``cy0 * Lt @ (E - I) - y0`` where ``Lt`` is the lead field
with unit-norm rows, average-referenced across channels.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import torch

from ...core import Param, ParameterSet, Positive
from ..base import NeuralMassModel, State

Tensor = torch.Tensor

#: Default parameter values (identical to the legacy ``JansenRitParams``).
DEFAULTS: dict[str, tuple[float, str]] = {
    "A": (3.25, "max excitatory PSP amplitude (mV)"),
    "a": (100.0, "excitatory synaptic rate constant (1/s)"),
    "B": (22.0, "max inhibitory PSP amplitude (mV)"),
    "b": (50.0, "inhibitory synaptic rate constant (1/s)"),
    "g": (1000.0, "global coupling gain onto P"),
    "g_f": (10.0, "long-range gain onto E (feedforward)"),
    "g_b": (10.0, "long-range gain onto I (feedback)"),
    "c1": (135.0, "P -> E sigmoid input scaling"),
    "c2": (108.0, "E output scaling"),
    "c3": (33.75, "P -> I sigmoid input scaling"),
    "c4": (33.75, "I output scaling"),
    "std_in": (100.0, "input noise standard deviation"),
    "vmax": (5.0, "max firing rate (1/s)"),
    "v0": (6.0, "sigmoid midpoint (mV)"),
    "r": (0.56, "sigmoid steepness (1/mV)"),
    "y0": (2.0, "M/EEG offset"),
    "mu": (0.5, "conduction velocity: delay = dist / mu, in output samples"),
    "k": (5.0, "external input gain"),
    "cy0": (5.0, "M/EEG scaling"),
}


def default_params(n_nodes: int, lead_field, *, fit_gains: bool = False,
                   gain_init: float = 0.05, **overrides) -> ParameterSet:
    """Build a Jansen-Rit :class:`ParameterSet` with legacy defaults.

    Parameters
    ----------
    n_nodes : int
        Number of regions.
    lead_field : array, shape (n_channels, n_nodes)
        Lead field. Pass a :class:`Param` via ``lm=`` instead to fit it.
    fit_gains : bool
        Fit the three ``(N, N)`` connection-gain matrices ``w_p2p``,
        ``w_p2e``, ``w_p2i`` (they enter the model as ``exp(w)``).
    gain_init : float
        Initial value of every gain.
    **overrides
        Any parameter, as a :class:`Param`, a number/array, or a spec dict.
        E.g. ``ki=weights`` sets the per-region weight of the external
        input (default all ones).
    """
    ps = {name: Param(v, doc=doc) for name, (v, doc) in DEFAULTS.items()}
    ps["ki"] = Param(np.ones(n_nodes), doc="per-region external input weight")
    ps["lm"] = Param(np.asarray(lead_field, dtype=float), doc="lead field (channels x regions)")
    for w in ("w_p2p", "w_p2e", "w_p2i"):
        ps[w] = Param(np.full((n_nodes, n_nodes), gain_init), fit=fit_gains,
                      doc=f"log connection gains ({w[2:]})")
    unknown = set(overrides) - set(ps)
    if unknown:
        raise ValueError(f"unknown Jansen-Rit parameters: {sorted(unknown)}")
    ps.update(overrides)
    return ParameterSet(ps)


def _node(t: Tensor) -> Tensor:
    """Broadcast a parameter value to (B, 1) or (B, N)."""
    if t.dim() == 1:
        return t[:, None]
    if t.dim() == 3 and t.shape[-1] == 1:
        return t[..., 0]
    return t


class JansenRit(NeuralMassModel):
    """Connectome-based Jansen-Rit model with an M/EEG lead-field observer.

    Parameters
    ----------
    sc : array, shape (N, N)
        Structural connectivity.
    dist : array, shape (N, N)
        Inter-regional distances (delay in samples = dist / mu).
    lead_field : array, shape (C, N), optional
        Lead field. Required unless ``params`` already contains ``lm``.
    params : ParameterSet or dict, optional
        Parameters. A dict is passed as overrides to :func:`default_params`.
    dt : float
        Integration step (s). Legacy ``step_size``.
    sample_period : float
        Output sampling period (s). Legacy ``tr``.
    fit_gains, gain_init, ki
        See :func:`default_params` (ignored if ``params`` is a ParameterSet).
    use_laplacian : bool
        Add the Laplacian (row-sum) term to the long-range coupling.
    delay_mode : {'legacy', 'linear'}
        Integer delays with the legacy buffer, or fractional (differentiable
        in ``mu``) delays with a correctly shifted buffer.
    noise_scaling : {'legacy', 'sde'}
        ``std_in * xi`` per step (legacy) or ``std_in * xi / sqrt(dt)``.
    input_bound, state_bound : float or None
        tanh saturation bounds (legacy 500 and 1000). ``None`` disables.
    history_len : int, optional
        Delay buffer length in samples. Default: enough for the current
        ``mu`` and at least 500 (legacy).
    """

    state_names = ("P", "E", "I", "Pv", "Ev", "Iv")
    output_names = ("eeg",)
    model_name = "jansen_rit"

    def __init__(self, sc, dist, lead_field=None, params: ParameterSet | dict | None = None, *,
                 dt: float = 1e-4, sample_period: float = 1e-3, fit_gains: bool = False,
                 gain_init: float = 0.05, ki=None, use_laplacian: bool = True,
                 delay_mode: str = "legacy", noise_scaling: str = "legacy",
                 input_bound: float | None = 500.0, state_bound: float | None = 1000.0,
                 history_len: int | None = None):
        sc = torch.as_tensor(np.asarray(sc), dtype=torch.float32)
        n = sc.shape[0]
        if not isinstance(params, ParameterSet):
            overrides = dict(params or {})
            lf = lead_field if lead_field is not None else None
            if lf is None and "lm" not in overrides:
                raise ValueError("lead_field (or params['lm']) is required")
            if lf is None:
                lf = np.zeros((1, n))  # replaced by the override
            if ki is not None:
                overrides.setdefault("ki", np.asarray(ki, dtype=float))
            params = default_params(n, lf, fit_gains=fit_gains, gain_init=gain_init, **overrides)
        super().__init__(params, dt=dt, sample_period=sample_period)
        if delay_mode not in ("legacy", "linear"):
            raise ValueError("delay_mode must be 'legacy' or 'linear'")
        if noise_scaling not in ("legacy", "sde"):
            raise ValueError("noise_scaling must be 'legacy' or 'sde'")
        self.n_nodes = n
        self.n_channels = int(params["lm"].shape[0])
        self.register_buffer("sc", sc)
        self.register_buffer("dist", torch.as_tensor(np.asarray(dist), dtype=torch.float32))
        self.use_laplacian = use_laplacian
        self.delay_mode = delay_mode
        self.noise_scaling = noise_scaling
        self.input_bound = input_bound
        self.state_bound = state_bound
        if history_len is None:
            mu = float(params["mu"].value().detach().min())
            history_len = max(500, int(math.ceil(float(self.dist.max()) / mu)) + 3)
        self.history_len = int(history_len)
        self._warned_clamp = False

    # ------------------------------------------------------------------
    @classmethod
    def from_legacy(cls, legacy, **kwargs) -> "JansenRit":
        """Build from a legacy ``JansenRitModel`` (parameters, gains, network).

        Legacy ``Parameter`` priors (defined on the raw, possibly log, value)
        are carried over with ``prior_on='raw'``. The legacy prior penalty's
        ReLU and learned prior precisions are not reproduced.
        """
        from ...compat import param_from_legacy

        lp = legacy.params
        names = list(DEFAULTS) + ["ki", "lm"]
        overrides = {n: param_from_legacy(getattr(lp, n)) for n in names if hasattr(lp, n)}
        for w in ("w_p2p", "w_p2e", "w_p2i"):
            t = getattr(legacy, w)
            overrides[w] = Param(t.detach().cpu().numpy(), fit=isinstance(t, torch.nn.Parameter))
        n = legacy.node_size
        ps = default_params(n, overrides["lm"].numpy(), **overrides)
        return cls(np.asarray(legacy.sc), legacy.dist.cpu().numpy(), params=ps,
                   dt=float(legacy.step_size), sample_period=legacy.tr,
                   use_laplacian=legacy.use_laplacian, **kwargs)

    # ------------------------------------------------------------------
    def initial_state(self, batch: int = 1, generator: torch.Generator | None = None,
                      low: float = -0.5, high: float = 0.5) -> State:
        """Uniform random states and delay history in ``[low, high]``.

        ``history[..., 0]`` is set to the current ``P`` so the first step is
        consistent with every later one.
        """
        dev = self.device
        x = low + (high - low) * torch.rand(batch, self.n_nodes, 6, generator=generator, device=dev)
        h = low + (high - low) * torch.rand(batch, self.n_nodes, self.history_len,
                                            generator=generator, device=dev)
        h[..., 0] = x[..., 0]
        return {"x": x, "history": h}

    # ------------------------------------------------------------------
    def connectivity(self, v: dict[str, Tensor]) -> dict[str, Tensor]:
        """Normalised (B, N, N) coupling matrices ``p2p``, ``p2e``, ``p2i``."""
        def norm(w):
            return w / torch.linalg.matrix_norm(w, keepdim=True)
        w_l = torch.exp(v["w_p2p"]) * self.sc
        return {"p2p": norm(0.5 * (w_l + w_l.transpose(-1, -2))),
                "p2e": norm(torch.exp(v["w_p2e"]) * self.sc),
                "p2i": norm(torch.exp(v["w_p2i"]) * self.sc)}

    def lead_field(self, v: dict[str, Tensor]) -> Tensor:
        """Row-normalised, average-referenced lead field, (B, C, N)."""
        lm = v["lm"]
        lm_t = lm / torch.sqrt((lm ** 2).sum(-1, keepdim=True))
        return lm_t - lm_t.mean(-2, keepdim=True)

    def _delay_terms(self, mu: Tensor, hist: Tensor):
        """Split the delayed input into (coefficient on current P, rest).

        Returns ``c0`` (B, N, N), weight of the *current* ``P[i]`` in the
        input to region ``j`` (delays shorter than one sample), and ``rest``
        (B, N, N), the contribution of older history, which is constant
        within an output sample.
        """
        B, N, D = hist.shape
        d = self.dist.transpose(0, 1) / mu.reshape(-1, 1, 1)  # [b, j, i]: delay from i to j
        flat = hist.reshape(B, N * D)
        src = (torch.arange(N, device=hist.device) * D).view(1, 1, N)  # offset of row i

        def take(idx):
            # hist[b, i, idx[b, j, i]] as one gather on the flattened (B, N*D)
            # history: its backward scatters into (B, N*D), not into an expanded
            # (B, N, N, D) copy. The index is expanded over the batch, since
            # gather's output takes the index shape (a batch-1 index would make
            # every member read member 0's history).
            ix = (idx + src).expand(B, N, N).reshape(B, N * N)
            return torch.gather(flat, 1, ix).view(B, N, N)

        if self.delay_mode == "legacy":
            k = d.long()
            if int(k.detach().max()) >= D:
                self._warn_clamp()
                k = k.clamp(max=D - 1)
            c0 = (k == 0).to(hist.dtype)
            rest = take(k) * (1 - c0)
            return c0, rest
        if float(d.detach().max()) > D - 2:
            self._warn_clamp()
        d = d.clamp(max=D - 2)
        k0 = torch.floor(d).detach().long()
        f = d - k0
        at0 = (k0 == 0).to(hist.dtype)
        c0 = (1 - f) * at0
        rest = (1 - f) * take(k0) * (1 - at0) + f * take(k0 + 1)
        return c0, rest

    def _warn_clamp(self):
        if not self._warned_clamp:
            warnings.warn("some delays exceed the history buffer and were clamped; "
                          "increase history_len or mu", RuntimeWarning, stacklevel=3)
            self._warned_clamp = True

    # ------------------------------------------------------------------
    def forward(self, state: State, n_samples: int, stimulus: Tensor | None = None,
                values: dict[str, Tensor] | None = None,
                generator: torch.Generator | None = None):
        v = self.resolve_values(values)
        B = self.batch_size(v, state)
        x, hist = state["x"], state["history"]
        if x.shape[0] != B:
            x, hist = x.expand(B, *x.shape[1:]), hist.expand(B, *hist.shape[1:])
        N, dev = self.n_nodes, x.device

        # Populations are vectorised along a trailing axis of size 3: (P, E, I).
        def pop3(tp, te, ti):
            return torch.stack(torch.broadcast_tensors(_node(tp), _node(te), _node(ti)), -1)

        one = torch.ones_like(v["A"])
        rate = pop3(v["a"], v["a"], v["b"])               # synaptic rate constants
        amp_rate = pop3(v["A"], v["A"], v["B"]) * rate     # A*a, A*a, B*b
        two_rate, rate_sq = 2 * rate, rate ** 2
        c_in = pop3(one, v["c1"], v["c3"])                 # sigmoid input scaling
        c_out = pop3(one, v["c2"], v["c4"])                # sigmoid output scaling
        gains = pop3(v["g"], v["g_f"], v["g_b"])           # long-range gains
        vmax, v0, r = (_node(v[n])[..., None] for n in ("vmax", "v0", "r"))
        std_in = _node(v["std_in"])
        k_ki = _node(v["k"]) * _node(v["ki"])
        cy0, y0 = _node(v["cy0"]), _node(v["y0"])
        if self.noise_scaling == "sde":
            std_in = std_in / math.sqrt(self.dt)
        dt = self.dt
        ib, sb = self.input_bound, self.state_bound

        W = self.connectivity(v)
        sign = torch.tensor([1.0, 1.0, -1.0], device=dev)  # input to I is inhibitory
        # the three matrices can have different batch sizes (only one batched)
        Ws = torch.stack(torch.broadcast_tensors(W["p2p"], W["p2e"], W["p2i"]), -1) * sign  # (B, N, N, 3)
        lm_t = self.lead_field(v)
        if self.use_laplacian:  # row-sum (Laplacian) coefficients on (P, E-I, E-I)
            lap = torch.stack(torch.broadcast_tensors(
                -W["p2p"].sum(-1), -W["p2e"].sum(-1), W["p2i"].sum(-1)), -1)

        Y, V = x[..., :3], x[..., 3:]                      # positions, velocities
        mu = v["mu"].reshape(-1)
        zeros = torch.zeros(B, N, device=dev)
        rec_y, rec_v, rec_eeg = [], [], []
        A0 = None

        for i in range(n_samples):
            c0, rest = self._delay_terms(mu, hist)
            if A0 is None:  # c0 depends only on mu, so is fixed within a call
                # weight on the current P. False when no *connected* pair has a
                # delay under one sample (the usual case: only the zero-length,
                # zero-weight diagonal does), which skips a dense
                # (B, N, N, 3) product per integration step
                A0 = Ws * c0[..., None]
                if not bool(A0.detach().any()):
                    A0 = False
            R = (Ws * rest[..., None]).sum(-2)             # older history, (B, N, 3)

            for s in range(self.steps_per_sample):
                P = Y[..., 0]
                EI = Y[..., 1] - Y[..., 2]
                L = R if A0 is False else torch.einsum("bjik,bi->bjk", A0, P) + R
                if self.use_laplacian:
                    L = L + lap * torch.stack([P, EI, EI], -1)
                z = torch.stack([EI, P, P], -1) * c_in
                noise = std_in[..., None] * torch.stack(
                    [torch.randn(B, N, generator=generator, device=dev) for _ in range(3)], -1)
                u = c_out * (vmax / (1 + torch.exp(r * (v0 - z)))) + gains * L + noise
                if stimulus is not None:
                    ext = (k_ki * stimulus[:, :, i, s]).expand(B, N)
                    u = u + torch.stack([ext, zeros, zeros], -1)
                if ib is not None:
                    u = ib * torch.tanh(u / ib)
                Y_n = Y + dt * V
                V_n = V + dt * (amp_rate * u - two_rate * V - rate_sq * Y)
                if sb is not None:
                    Y_n, V_n = sb * torch.tanh(Y_n / sb), sb * torch.tanh(V_n / sb)
                Y, V = Y_n, V_n

            P = Y[..., 0]
            # history update at output-sample resolution
            if self.delay_mode == "legacy":  # legacy buffer: [P, P, h1, ..., h_{D-2}]
                hist = torch.cat([P[..., None], P[..., None], hist[..., 1:-1]], -1)
            else:  # column k holds P from k samples ago
                hist = torch.cat([P[..., None], hist[..., :-1]], -1)
            rec_y.append(Y)
            rec_v.append(V)
            rec_eeg.append(cy0 * torch.einsum("bcn,bn->bc", lm_t, Y[..., 1] - Y[..., 2]) - y0)

        Ys, Vs = torch.stack(rec_y, -1), torch.stack(rec_v, -1)  # (B, N, 3, T)
        outputs = {"eeg": torch.stack(rec_eeg, -1)}
        for j, name in enumerate(("P", "E", "I")):
            outputs[name] = Ys[:, :, j]
            outputs[name + "v"] = Vs[:, :, j]
        new_state = {"x": torch.cat([Y, V], -1), "history": hist}
        return outputs, new_state
