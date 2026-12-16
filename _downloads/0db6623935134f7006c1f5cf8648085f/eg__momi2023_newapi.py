# sphinx_gallery_thumbnail_number = 4
"""
.. _ex-momi2023-newapi:

=========================================================================
Recurrent network feedback in TMS-EEG evoked responses (current API)
=========================================================================

This example revisits Momi, Wang & Griffiths (eLife 2023) with the
current WhoBPyT API: :class:`~whobpyt.models.JansenRit`,
:class:`~whobpyt.simulate.Simulator`, :mod:`whobpyt.simulate.stimuli`,
:class:`~whobpyt.inference.Fitter`, :func:`~whobpyt.inference.laplace` and
:mod:`whobpyt.analysis`. It is the current-API companion of
:ref:`ex-momi2023`, which replicates the paper exactly with the original
code (kept in ``whobpyt.archive.momi2023``) and should be used for that.

Please read the `paper <https://elifesciences.org/articles/83232>`_ and, if
you use this code, cite it:

Momi, D., Wang, Z., Griffiths, J.D. (2023).
"TMS-evoked responses are driven by recurrent large-scale network dynamics."
eLife 12:e83232, `doi: 10.7554/eLife.83232 <https://doi.org/10.7554/eLife.83232>`_.

What the example does:

1. loads the same data as :ref:`ex-momi2023` (TMS-EEG evoked potentials of 20
   subjects, the Schaefer-200 connectome, the subjects' lead fields and the
   published model fits of six subjects),
2. writes the paper's variant of the Jansen-Rit network as a small subclass
   of :class:`~whobpyt.models.JansenRit`, and checks that it reproduces the
   original model code to floating-point precision,
3. re-simulates the six published fits as one batched simulation and
   compares them with the recorded TEPs,
4. repeats the paper's central experiment: *virtual lesions* that cut the
   long-range connections at different times after the TMS pulse, to test
   whether late TEP components need recurrent network feedback,
5. fits one subject's scalar parameters with :class:`~whobpyt.inference.Fitter`
   and computes a Laplace posterior.

The whole page runs in about four minutes on a 2-4 core CPU machine (after
the data download, about 2 GB, which it shares with :ref:`ex-momi2023`).
"""

# %%
# Background
# ----------
# A TMS pulse over left motor cortex evokes a sequence of EEG deflections
# (the TMS-evoked potential, TEP) lasting several hundred milliseconds.
# The early components appear near the stimulated site; later ones are
# widespread. Are the late components a *local* echo (the stimulated region
# ringing on its own), or do they depend on activity travelling out through
# the connectome and *back* (recurrent feedback)?
#
# Momi et al. (2023) answered this with a connectome-based model. Each of the
# 200 cortical regions of the Schaefer atlas is a Jansen-Rit neural mass
# (pyramidal cells P, excitatory interneurons E and inhibitory interneurons
# I), regions are coupled through a structural connectome with conduction
# delays, TMS is a brief input to the stimulated regions (weighted by an
# E-field model), and a lead field maps regional activity to the 62 EEG
# channels. The model was fitted to each subject's TEP by gradient descent,
# and the fitted models were then lesioned *in time*: from 20, 50 or 100 ms
# after the pulse, all long-range connections were removed. Removing them
# early suppressed the late TEP components; removing them late did little.
# The late components are therefore driven by recurrent network activity.
#
# .. figure:: ../_static/momi2023__Figure_2.PNG
#   :alt: Momi 2023 Fig. 2
#   :width: 600px
#   :align: center
#
#   Conceptual framework of the study (Momi et al., 2023, Figure 2).
#
# The empirical data are from an open dataset (Biabani et al., 2019, 2021):
# TMS over left M1 in 20 healthy young adults, preprocessed and averaged
# over trials.

# %%
# Imports
# -------
import os
import pickle
import time
import warnings

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import scipy.io
import torch

from whobpyt.analysis import evoked_fit_statistics
from whobpyt.core import LogNormal, Param, ParameterSet, Positive
from whobpyt.datasets.fetchers import fetch_egmomi2023
from whobpyt.inference import Fitter, GaussianTimeSeries, laplace
from whobpyt.models import JansenRit
from whobpyt.simulate import Simulator, stimuli

warnings.filterwarnings("ignore", category=RuntimeWarning, module="mne")
torch.manual_seed(0)
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
t_start = time.time()

# %%
# Data
# ----
# The same files as :ref:`ex-momi2023`, from the same fetcher. The TEPs are
# trial averages, 62 channels at 1 kHz from -1 to 1 s; as in the paper, the
# model works on the 400 samples from -100 to 299 ms.
data_dir = fetch_egmomi2023()
epochs = mne.read_epochs(os.path.join(data_dir, "all_avg.mat_avg_high_epoched"), verbose=False)
teps_all = scipy.io.loadmat(os.path.join(data_dir, "only_high_trial.mat"))["only_high_trial"]
WIN = slice(900, 1300)                       # -100 .. 299 ms
teps = teps_all[:, :, WIN]                   # (20 subjects, 62 channels, 400 samples)
times_ms = epochs.times[WIN] * 1000
T = teps.shape[-1]
t0_sample = int(np.argmin(np.abs(times_ms)))  # t = 0 (the TMS pulse): sample 100
print("TEPs:", teps.shape, "| t = 0 at sample", t0_sample)

# Structural connectivity (symmetrised, log-transformed, normalised),
# inter-regional distances (mm) and TMS stimulation weights per region.
sc = pd.read_csv(os.path.join(data_dir, "Schaefer2018_200Parcels_7Networks_count.csv"),
                 header=None, sep=" ").values.astype(float)
sc = 0.5 * (sc + sc.T)
sc = np.log1p(sc) / np.linalg.norm(np.log1p(sc))
dist = pd.read_csv(os.path.join(data_dir, "Schaefer2018_200Parcels_7Networks_distance.csv"),
                   header=None, sep=" ").values
stim_weights = np.load(os.path.join(data_dir, "stim_weights.npy")).ravel()
n_nodes = sc.shape[0]
print(f"{n_nodes} regions; {int((stim_weights > 0).sum())} stimulated")

# %%
# The model of the paper as a ``JansenRit`` subclass
# --------------------------------------------------
# The paper's network model is a Jansen-Rit variant that differs from
# WhoBPyT's standard :class:`~whobpyt.models.JansenRit` in where inputs enter:
#
# ============================  ==============================  ===========================
# feature                       ``JansenRit`` (standard)        Momi et al. (2023)
# ============================  ==============================  ===========================
# long-range coupling           from P to P, E and I            from E to E only
#                               (gains ``g``, ``g_f``,          (gain ``g``), with a
#                               ``g_b``)                        Laplacian term
# connectivity                  ``exp(w) * sc``, norm-scaled    ``log1p(exp(w) * sc)``,
#                                                               symmetrised, norm-scaled
# TMS input ``k * ki * u``      onto P, inside the saturation   onto E, outside it
# state noise                   P, E and I                      E only
# lead field                    unit-norm rows,                 as given, average
#                               average referenced              referenced
# state saturation              ``1000 * tanh(x / 1000)``       none
# ============================  ==============================  ===========================
#
# The new API makes such a variant a short subclass. The class below keeps
# ``JansenRit``'s parameter handling, delay machinery
# (``_delay_terms``, the legacy integer-delay buffer) and interface (batched
# parameter values, generator-driven noise, stimuli of shape
# ``(B, N, samples, steps)``), and replaces the equations in ``forward``.
#
# Parameters are the *effective* values the equations use. The original
# code stored unconstrained numbers and applied ``lower_bound + relu(x)``
# inside the model (for example ``a = 1 + relu(a)``, ``std_in = 150 +
# relu(std_in)``, ``mu = 1.5 + relu(mu)``, and a fixed factor ``1e-4`` on
# ``cy0``); :func:`params_from_archive` below applies those maps, so a
# published "a = 99.3" is ``a = 100.3`` here.
#
# For the virtual lesions the class also accepts an extra value ``cut``
# (absolute sample index, counted from the start of the simulation
# including warm-up): from that sample on, all long-range input is
# removed. Each batch member can have its own ``cut``, so intact and
# lesioned models run in one batched simulation. The state carries a
# sample counter ``t`` for this.

ARCHIVE_LB = {"A": 0.0, "a": 1.0, "B": 0.0, "b": 1.0, "g": 0.01, "c1": 0.01, "c2": 0.01,
              "c3": 0.01, "c4": 0.01, "std_in": 150.0, "k": 0.5, "mu": 1.5}
SCALARS = ["A", "a", "B", "b", "g", "c1", "c2", "c3", "c4", "std_in", "vmax", "v0", "r",
           "k", "mu", "cy0"]


def _per_member(t):
    """(B,) -> (B, 1) so a scalar parameter broadcasts against (B, N)."""
    return t[:, None] if t.dim() == 1 else t


class JansenRitMomi2023(JansenRit):
    """Jansen-Rit network of Momi, Wang & Griffiths (2023).

    Parameters
    ----------
    sc : array, shape (N, N)
        Structural connectivity (already symmetrised and normalised).
    dist : array, shape (N, N)
        Distances in mm; delay in samples = ``int(dist / mu)``.
    params : ParameterSet
        Scalars ``A a B b g c1 c2 c3 c4 std_in vmax v0 r k mu cy0``,
        ``ki`` (N,), ``y0`` (C,), lead field ``lm`` (C, N) and log
        connection gains ``w_bb`` (N, N).
    """

    model_name = "jansen_rit_momi2023"

    def __init__(self, sc, dist, params, **kw):
        kw.setdefault("history_len", 500)  # the original delay buffer
        super().__init__(sc, dist, params=params, **kw)

    def extra_value_shapes(self):
        return {"cut": ()}

    def connectivity(self, v):
        """``log1p`` of the symmetrised, gain-weighted SC, norm-scaled, (B, N, N)."""
        w = torch.exp(v["w_bb"]) * self.sc
        w = torch.log1p(0.5 * (w + w.transpose(-1, -2)))
        return w / torch.linalg.matrix_norm(w, keepdim=True)

    def lead_field(self, v):
        """Average-referenced lead field, (B, C, N)."""
        return v["lm"] - v["lm"].mean(-2, keepdim=True)

    def initial_state(self, batch=1, generator=None, low=0.0, high=5.0):
        """Uniform states and E history in ``[low, high]`` (as the original test runs)."""
        dev = self.device
        x = low + (high - low) * torch.rand(batch, self.n_nodes, 6, generator=generator, device=dev)
        h = low + (high - low) * torch.rand(batch, self.n_nodes, self.history_len,
                                            generator=generator, device=dev)
        return {"x": x, "history": h, "t": torch.zeros(batch, device=dev)}

    def forward(self, state, n_samples, stimulus=None, values=None, generator=None):
        v = self.resolve_values(values)
        B = self.batch_size(v, state)
        x, hist = state["x"], state["history"]
        t = state.get("t", torch.zeros(x.shape[0], device=x.device))
        if x.shape[0] != B:
            x, hist, t = (x.expand(B, *x.shape[1:]), hist.expand(B, *hist.shape[1:]),
                          t.expand(B))
        N, dev, dt, ib = self.n_nodes, x.device, self.dt, 500.0
        s = {n: _per_member(v[n]) for n in SCALARS}
        k_ki = s["k"] * v["ki"]                     # (B, N) TMS input weight
        W = self.connectivity(v)                    # (B, N, N)
        lap = W.sum(-1)                             # Laplacian (row-sum) coefficient
        lm_t = self.lead_field(v)
        cut = v.get("cut")
        cut = None if cut is None else cut.reshape(-1).expand(B)

        def S(z):
            return s["vmax"] / (1 + torch.exp(s["r"] * (s["v0"] - z)))

        P, E, I, Pv, Ev, Iv = x.unbind(-1)
        mu = v["mu"].reshape(-1)
        rec = {n: [] for n in self.state_names + ("eeg",)}
        Wc0 = None
        for i in range(n_samples):
            # delayed E from the history buffer: c0 weights the *current* E
            # (delays under one sample), rest is constant within a sample
            c0, rest = self._delay_terms(mu, hist)
            if Wc0 is None:
                Wc0 = W * c0
                if not bool(Wc0.detach().any()):  # the usual case: skip
                    Wc0 = False
            R = (W * rest).sum(-1)
            gate = None if cut is None else (t < cut).to(x.dtype)[:, None]
            for st in range(self.steps_per_sample):
                L = R - lap * E
                if Wc0 is not False:
                    L = torch.einsum("bji,bi->bj", Wc0, E) + L
                if gate is not None:
                    L = L * gate
                noise = torch.randn(B, N, generator=generator, device=dev)
                rP = S(E - I)
                rE = s["std_in"] * noise + s["g"] * L + s["c2"] * S(s["c1"] * P)
                rI = s["c4"] * S(s["c3"] * P)
                uE = ib * torch.tanh(rE / ib)
                if stimulus is not None:
                    uE = k_ki * stimulus[:, :, i, st] + uE
                a, b = s["a"], s["b"]
                P, E, I, Pv, Ev, Iv = (
                    P + dt * Pv, E + dt * Ev, I + dt * Iv,
                    Pv + dt * (s["A"] * a * (ib * torch.tanh(rP / ib)) - 2 * a * Pv - a ** 2 * P),
                    Ev + dt * (s["A"] * a * uE - 2 * a * Ev - a ** 2 * E),
                    Iv + dt * (s["B"] * b * (ib * torch.tanh(rI / ib)) - 2 * b * Iv - b ** 2 * I))
            hist = torch.cat([E[..., None], E[..., None], hist[..., 1:-1]], -1)
            t = t + 1
            for n, z in zip(self.state_names, (P, E, I, Pv, Ev, Iv)):
                rec[n].append(z)
            rec["eeg"].append(s["cy0"] * torch.einsum("bcn,bn->bc", lm_t, E - I) - v["y0"])
        out = {n: torch.stack(z, -1) for n, z in rec.items()}
        return out, {"x": torch.stack([P, E, I, Pv, Ev, Iv], -1), "history": hist, "t": t}


# %%
# Loading the published fits
# --------------------------
# Each ``sub_<i>_fittingresults_stim_exp.pkl`` holds the original fitting
# object, including the fitted model (``RNNJANSEN``) and the simulated TEP
# reported in the paper (``output_sim.eeg_test``). The pickles refer to the
# original classes by the module they were defined in (``__main__``), so
# we point the unpickler at ``whobpyt.archive.momi2023``. We keep the
# fitted model and the published simulation and let the rest (about 300 MB
# of fitting history per subject) go.
#
# ``params_from_archive`` turns a fitted ``RNNJANSEN`` into a
# :class:`~whobpyt.core.ParameterSet` of effective values. Besides the
# scalars this includes the fitted lead field (62 x 200), the fitted
# connection gains ``w_bb`` (200 x 200) and the channel offsets ``y0``.
ARCHIVE_MODULE = "whobpyt.archive.momi2023.jansen_rit"


class _ArchiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(ARCHIVE_MODULE if module == "__main__" else module, name)


def load_published_fit(i):
    """Return (fitted RNNJANSEN, published simulated TEP (62, 400))."""
    with open(os.path.join(data_dir, f"sub_{i}_fittingresults_stim_exp.pkl"), "rb") as f:
        fit = _ArchiveUnpickler(f).load()
    return fit.model, np.asarray(fit.output_sim.eeg_test)


def params_from_archive(rnn):
    """Effective parameter values of a fitted ``RNNJANSEN`` (``lb + relu(raw)``)."""
    def val(n):
        return getattr(rnn, n).detach().float()
    vals = {n: lb * torch.tensor(1.0) + torch.relu(val(n)) for n, lb in ARCHIVE_LB.items()}
    vals.update(vmax=val("vmax"), v0=val("v0"), r=val("r"), cy0=0.0001 * val("cy0"))
    ps = {n: Param(v.numpy()) for n, v in vals.items()}
    ps["ki"] = Param(val("ki").numpy().ravel())
    ps["y0"] = Param(val("y0").numpy().ravel())
    ps["lm"] = Param(val("lm").numpy())
    ps["w_bb"] = Param(val("w_bb").numpy())
    return ParameterSet(ps)


SUBJECTS = list(range(6))       # the subjects with published fits
published, eeg_published = [], []
for i in SUBJECTS:
    rnn, eeg_test = load_published_fit(i)
    if i == 0:
        rnn0 = rnn              # kept for the equivalence check
        assert np.allclose(rnn.sc, sc) and np.allclose(rnn.dist.numpy(), dist)
    published.append(params_from_archive(rnn))
    eeg_published.append(eeg_test)
eeg_published = np.stack(eeg_published)          # (6, 62, 400)

model = JansenRitMomi2023(sc, dist, published[0], dt=float(rnn0.step_size),
                          sample_period=rnn0.tr)
print(pd.DataFrame([{n: round(float(ps[n].value()), 3)
                     for n in ["a", "b", "g", "c1", "c2", "c3", "c4", "k", "mu", "std_in"]}
                    for ps in published], index=[f"sub {i}" for i in SUBJECTS]))

# %%
# Equivalence with the original code
# ----------------------------------
# Simulate subject 0's published fit with the original ``RNNJANSEN`` and
# with the subclass, from the same initial state, with the same TMS input
# and the *same noise*: the noise is drawn in the order the new model draws
# it (one ``randn(N)`` per integration step) and handed to the original
# model, which takes its noise as an argument. 100 samples to move away
# from the initial state, then the 400-sample TEP window with the pulse at
# 10-20 ms (samples 110-120), as in the original fitting code.
EQ_PRE = 100
n_eq = EQ_PRE + T
u_legacy = np.zeros((n_nodes, model.steps_per_sample, n_eq))   # (N, steps, samples)
u_legacy[:, :, EQ_PRE + 110:EQ_PRE + 120] = 1000.0
gen = torch.Generator().manual_seed(0)
x0 = 5 * torch.rand(n_nodes, 6, generator=gen)
h0 = 5 * torch.rand(n_nodes, 500, generator=gen)
# one draw per integration step, exactly as the model makes them (one large
# randn call would give a different sequence)
gen_noise = torch.Generator().manual_seed(1)
noise = torch.stack([torch.randn(n_nodes, generator=gen_noise)
                     for _ in range(n_eq * model.steps_per_sample)])
noise = noise.reshape(n_eq, model.steps_per_sample, n_nodes)

t0 = time.time()
WIN_ARCH = 50                      # samples per call of the original model
rnn0.batch_size = WIN_ARCH
X, hE, eeg_arch, E_arch = x0.clone(), h0.clone(), [], []
with torch.no_grad():
    for w in range(n_eq // WIN_ARCH):
        sl = slice(w * WIN_ARCH, (w + 1) * WIN_ARCH)
        noise_in = torch.zeros(n_nodes, model.steps_per_sample, WIN_ARCH, 3)
        noise_in[..., 0] = noise[sl].permute(2, 1, 0)              # noise on E only
        ext = torch.tensor(u_legacy[:, :, sl], dtype=torch.float32)
        nxt, hE = rnn0(ext, noise_in, torch.zeros(n_nodes, WIN_ARCH), X, hE)
        X = nxt["current_state"]
        eeg_arch.append(nxt["eeg_batch"])
        E_arch.append(nxt["E_batch"])
eeg_arch = torch.cat(eeg_arch, 1).numpy()
E_arch = torch.cat(E_arch, 1).numpy()
t_arch = time.time() - t0

t0 = time.time()
state = {"x": x0[None].clone(), "history": h0[None].clone()}
stim_eq = stimuli.from_array(model, u_legacy.transpose(0, 2, 1))   # (1, N, samples, steps)
with torch.no_grad():
    out, _ = model(state, n_eq, stim_eq, generator=torch.Generator().manual_seed(1))
eeg_new = out["eeg"][0].numpy()
t_new = time.time() - t0

err = np.abs(eeg_new - eeg_arch)
print(f"original code: {t_arch:.0f} s, subclass: {t_new:.0f} s")
print(f"EEG: max |difference| = {err.max():.2e} (EEG range {np.ptp(eeg_arch):.1f}); "
      f"relative {err.max() / np.abs(eeg_arch).max():.1e}")
print(f"excitatory interneuron state E: max |difference| = "
      f"{np.abs(out['E'][0].numpy() - E_arch).max():.2e}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3))
tt = np.arange(n_eq) - EQ_PRE - t0_sample
for c in range(0, 62, 6):
    axes[0].plot(tt, eeg_arch[c], color="0.6", lw=2.5)
    axes[0].plot(tt, eeg_new[c], color="C0", lw=0.8, ls="--")
axes[0].set_title("original (grey) vs subclass (dashed), 11 channels")
axes[0].set_xlabel("time (ms)")
axes[1].semilogy(tt, err.max(0) + 1e-12)
axes[1].set_title("max |difference| over channels")
axes[1].set_xlabel("time (ms)")
plt.tight_layout()

# %%
# The neural states agree to the last bit and the EEG to float32 rounding
# (about 1e-7 relative; the lead-field average reference is computed in a
# different order). The subclass is the model of the paper, and the
# published parameters can be used with it directly.

# %%
# The published fits, re-simulated with the current API
# ------------------------------------------------------
# All six subjects run as one batched simulation: the parameter sets are
# stacked into ``values`` (each ``(B, *shape)``, including the 200 x 200
# gains and the 62 x 200 lead fields), with ``K`` independent noise
# realisations per subject. The same batch carries the virtual lesions
# below: four conditions per subject (intact, and long-range connections
# cut at 20, 50 or 100 ms after the pulse).
#
# The published TEP (``eeg_test``) was a *single* noisy realisation. Here
# the model's TEP is the average over ``K`` realisations: the evoked
# response the model predicts, which is what the trial-averaged recording
# measures. In these fits the noise, which drives only the excitatory
# interneurons, changes the EEG very little (the printed spread is a few
# per cent), so the two agree closely.
K = 4
WARMUP = 1000                               # samples of warm-up (1 s), as the original test runs
CUTS_MS = [20, 50, 100]
conditions = ["intact"] + [f"cut at {c} ms" for c in CUTS_MS]
cut_abs = [1e9] + [WARMUP + t0_sample + c for c in CUTS_MS]   # absolute sample index
S_, C_ = len(SUBJECTS), len(conditions)

names = published[0].names
vals = {n: torch.stack([ps[n].value() for ps in published]) for n in names}   # (S, ...)
vals = {n: v.repeat_interleave(C_ * K, 0) for n, v in vals.items()}           # (S*C*K, ...)
vals["cut"] = torch.tensor(cut_abs, dtype=torch.float32).repeat_interleave(K).repeat(S_)

# TMS: a 10-sample pulse of amplitude 1000 at 10-20 ms, as in the paper's code
stim = stimuli.pulse(model, T, onset=t0_sample + 10, duration=10, amplitude=1000.0)
sim = Simulator(model)
t0 = time.time()
res = sim.run(n_samples=T, stimulus=stim, values=vals, warmup=WARMUP, seed=0, record=["eeg"])
print(f"{S_ * C_ * K} simulations in {time.time() - t0:.0f} s")
eeg_all = res["eeg"].reshape(S_, C_, K, 62, T)
evoked = eeg_all.mean(2)                                    # (S, C, 62, T)
spread = eeg_all[:, 0].std(1).mean() / evoked[:, 0].std()
print(f"s.d. across noise realisations / s.d. of the evoked response: {spread:.3f}")

# %%
# Agreement with the recorded TEPs over 0-300 ms, with
# :func:`~whobpyt.analysis.evoked_fit_statistics`: correlation over all
# channels and samples (``r``), median per-channel correlation, and
# correlation of the global field power (GFP, the s.d. over channels).
post = slice(t0_sample, T)
rows = []
for j, i in enumerate(SUBJECTS):
    st_new = evoked_fit_statistics(eeg_all[j, 0], teps[i], samples=post)
    st_pub = evoked_fit_statistics(eeg_published[j][None], teps[i], samples=post)
    rows.append({"subject": i, "r (published eeg_test)": st_pub["r"],
                 "r (current API, mean of K)": st_new["r"],
                 "r_channel (current API)": st_new["r_channel"],
                 "r_gfp (current API)": st_new["r_gfp"]})
fit_table = pd.DataFrame(rows).set_index("subject").round(2)
print(fit_table)

# %%
# Butterfly plots and topographies (MNE) for subject 0, at the peaks of the
# grand-average TEP: recorded (top) and simulated with the current API
# (bottom).
grand = epochs.average()
peaks = [grand.get_peak(ch_type="eeg", tmin=lo, tmax=hi)[1]
         for lo, hi in [(0.015, 0.04), (0.04, 0.1), (0.1, 0.15), (0.15, 0.2)]]
info = epochs.info
ts_args = dict(xlim=[-0.025, 0.3], units=dict(eeg="a.u."), scalings=dict(eeg=1))
topomap_args = dict(scalings=dict(eeg=1), units="a.u.")
emp0 = mne.EvokedArray(teps[0], info, tmin=times_ms[0] / 1000)
sim0 = mne.EvokedArray(evoked[0, 0], info, tmin=times_ms[0] / 1000)
emp0.plot_joint(times=peaks, ts_args=ts_args, topomap_args=topomap_args,
                title="Subject 0: recorded TEP")
sim0.plot_joint(times=peaks, ts_args=ts_args, topomap_args=topomap_args,
                title="Subject 0: published fit, simulated with the current API")

# %%
# Virtual lesions: is the late TEP driven by recurrent feedback?
# --------------------------------------------------------------
# For each subject and cut time, compare the GFP of the evoked response
# (pre-stimulus offset removed) with that of the intact model, as the area
# under the GFP in three windows. In the paper, removing the connections
# early suppressed the later TEP components, and removing them late left
# the earlier components unchanged.
def gfp(x):
    return x.std(-2)


# remove each simulation's pre-stimulus offset before computing GFP
base = evoked[..., :t0_sample].mean(-1, keepdims=True)
g = gfp(evoked - base)                                       # (S, C, T)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), gridspec_kw=dict(width_ratios=[2, 1]))
colors = ["k", "C3", "C1", "C2"]
for c in range(C_):
    m = g[:, c].mean(0)
    axes[0].plot(times_ms, m, color=colors[c], label=conditions[c])
    if c > 0:
        axes[0].axvline(CUTS_MS[c - 1], color=colors[c], ls=":", lw=1)
axes[0].set_xlim(-20, 300)
axes[0].set_xlabel("time (ms)")
axes[0].set_ylabel("GFP (a.u.)")
axes[0].set_title("Mean over 6 subjects")
axes[0].legend()

# GFP area in 3 windows, relative to intact
wins = {"20-50 ms": (20, 50), "50-100 ms": (50, 100), "100-300 ms": (100, 300)}
auc = {}
for wname, (lo, hi) in wins.items():
    sl = slice(t0_sample + lo, t0_sample + hi)
    a_int = g[:, 0, sl].sum(-1)
    auc[wname] = [100 * (g[:, c, sl].sum(-1) / a_int).mean() for c in range(1, C_)]
lesion_table = pd.DataFrame(auc, index=conditions[1:]).round(0)
print("GFP area relative to the intact model (%, mean over subjects):")
print(lesion_table)
xpos = np.arange(len(wins))
for c in range(1, C_):
    axes[1].bar(xpos + (c - 2) * 0.25, lesion_table.iloc[c - 1], width=0.25,
                color=colors[c], label=conditions[c])
axes[1].axhline(100, color="k", lw=0.8)
axes[1].set_xticks(xpos, list(wins))
axes[1].set_ylabel("% of intact GFP area")
axes[1].set_title("Effect of the lesion")
plt.tight_layout()

# %%
# The result matches the paper's conclusion. With the connections cut at
# 20 ms, the response after 50 ms almost disappears (about 10 % of the
# intact GFP area at 50-100 ms and 5 % at 100-300 ms); cut at 50 ms, the
# 100-300 ms response is still under 10 %; cut at 100 ms, about half of the
# late response remains. The late components are carried by activity that
# leaves the stimulated regions and comes back through the connectome, not by
# local ringing. (Right after an early cut the GFP briefly *grows*, to about
# 120 % at 20-50 ms: the coupling is diffusive, ``sum_j w_ij (E_j(t - d_ij)
# - E_i)``, so cutting it also removes the ``-E_i`` term that pulls the
# strongly driven stimulated regions back towards their neighbours.)

# %%
# Fitting a subject with the current API
# --------------------------------------
# The published fits estimated the scalar parameters together with the full
# lead field and all 40,000 connection gains, by plain RMSE with Adam for
# hundreds of epochs. That fit is too long for this page. Instead we
# re-estimate subject 0's eight scalar neural-mass parameters (``a``,
# ``b``, ``g``, ``c1``-``c4``, ``k``) with the lead field, gains and offsets
# held at their published values, starting from the paper's prior means,
# with the recipe from ``AGENTS.md``:
#
# * positive parameters with log-normal priors centred on the paper's
#   initial values (20 % s.d.; 50 % for ``g``),
# * a Gaussian likelihood (:class:`~whobpyt.inference.GaussianTimeSeries`)
#   with a fitted noise level ``sigma``. The dataset has only trial
#   averages, so there are no single trials to build a noise whitener from
#   (:meth:`~whobpyt.inference.NoiseWhitener.from_trials`, as in
#   :ref:`ex-tmseeg`); the residuals are treated as independent, which
#   makes the posterior below too narrow (see ``AGENTS.md``),
# * noise ensembles (``n_noise``) so that the ensemble mean is compared
#   with the trial-averaged TEP, 100-sample windows and re-warm-up before
#   each epoch.
#
# The delay parameter ``mu`` gets no gradient with integer delays, so it is
# held fixed.
SUB = 0
target = teps[SUB]
FIT = ["a", "b", "g", "c1", "c2", "c3", "c4", "k"]
prior_means = {"a": 101.0, "b": 51.0, "g": 1000.01, "c1": 135.01, "c2": 108.01,
               "c3": 33.76, "c4": 33.76, "k": 10.5}   # paper's starting values, effective
fit_model = JansenRitMomi2023(sc, dist, params_from_archive(rnn0), dt=model.dt,
                              sample_period=model.sample_period)
for n in FIT:
    sd = 0.5 if n == "g" else 0.2
    fit_model.params.add(n, Param(prior_means[n], fit=True, constraint=Positive(),
                                  prior=LogNormal(np.log(prior_means[n]), sd)))
stim_fit = stimuli.pulse(fit_model, T, onset=t0_sample + 10, duration=10, amplitude=1000.0)

FIT_WARMUP = 500
# start sigma at the RMS residual of the starting model, so it need not travel far
start_trials = Simulator(fit_model).run(n_samples=T, stimulus=stim_fit, warmup=FIT_WARMUP,
                                        seed=3, batch=K, record=["eeg"])["eeg"]
sigma0 = float(np.sqrt(((target - start_trials.mean(0)) ** 2).mean()))
objective = GaussianTimeSeries(sigma=sigma0)
print(f"initial sigma = {sigma0:.2f}")

EPOCHS = 10
N_NOISE = 4
fitter = Fitter(fit_model, objective, lr=0.01, n_noise=N_NOISE)
t0 = time.time()
fit = fitter.fit(target, stimulus=stim_fit, epochs=EPOCHS, window=100, warmup=FIT_WARMUP,
                 rewarmup=200, seed=0)
print(f"fit: {time.time() - t0:.0f} s")
adam_end = {n: float(fit_model.params[n].value().detach()) for n in FIT}

fig, axes = plt.subplots(1, 2, figsize=(10, 3))
axes[0].plot(np.ravel(fit.history["data_loss"]))
axes[0].set_xlabel("epoch")
axes[0].set_title("data term (neg. log-likelihood)")
for n in FIT:
    v = np.ravel(fit.history["params"][n])
    axes[1].plot(v / v[0], label=n)
axes[1].set_xlabel("epoch")
axes[1].set_title("parameters relative to start")
axes[1].legend(ncol=2, fontsize=8)
plt.tight_layout()

# %%
# Laplace posterior
# -----------------
# ``laplace`` first takes damped Newton steps from where Adam stopped
# towards the mode (``refine``; kept only if the objective improves on
# held-out noise), then fits a Gaussian with the Gauss-Newton curvature. It
# covers the eight scalars, conditional on the fixed lead field, gains,
# offsets and ``sigma``. ``apply=True`` writes the mode into the model.
t0 = time.time()
post_lap = laplace(fit_model, objective, target, window=100, stimulus=stim_fit,
                   warmup=FIT_WARMUP, n_noise=8, refine=3, apply=True)
print(f"laplace: {time.time() - t0:.0f} s; refinement rejected:",
      post_lap.info["refine_rejected"])
pub0 = published[0]
summary = pd.DataFrame([{**{k: r[k] for k in ("name", "mean", "std", "q2.5", "q97.5")},
                         "start (prior mean)": prior_means[r["name"]],
                         "after Adam": adam_end[r["name"]],
                         "published": float(pub0[r["name"]].value())}
                        for r in post_lap.summary()]).set_index("name").round(2)
print(summary)
print("posterior correlation:")
print(pd.DataFrame(post_lap.correlation.numpy(), index=post_lap.names,
                   columns=post_lap.names).round(2))

# %%
# Compare the TEP of the re-fitted model with the recording and with the
# published fit (same ensemble size).
fit_trials = Simulator(fit_model).run(n_samples=T, stimulus=stim_fit, warmup=WARMUP, seed=5,
                                      batch=K, record=["eeg"])["eeg"]
s_fit = evoked_fit_statistics(fit_trials, target, samples=post)
s_pub = evoked_fit_statistics(eeg_all[0, 0], target, samples=post)
print("published fit: " + ", ".join(f"{k} = {s_pub[k]:.2f}" for k in ("r", "r_channel", "r_gfp")))
print("re-fitted:     " + ", ".join(f"{k} = {s_fit[k]:.2f}" for k in ("r", "r_channel", "r_gfp")))

plt.figure(figsize=(7, 3))
plt.plot(times_ms, gfp(target - target[:, :t0_sample].mean(1, keepdims=True)), "k",
         label="recorded")
for x, lab, col in [(evoked[0, 0], "published fit", "C0"),
                     (fit_trials.mean(0), "re-fitted", "C1")]:
    plt.plot(times_ms, gfp(x - x[:, :t0_sample].mean(1, keepdims=True)), col, label=lab)
plt.xlabel("time (ms)")
plt.ylabel("GFP (a.u.)")
plt.title(f"Subject {SUB}")
plt.legend()
plt.tight_layout()

# %%
# How to read the fit. Ten epochs of Adam move the scalars by up to about
# 15 % from the paper's starting values, and the Newton refinement then
# moves several of them much further (for example ``c1`` and ``c2`` to about
# half their starting values), well outside the 20 % priors. The re-fitted
# model matches the recording about as well as the published fit (similar
# ``r``, lower GFP correlation), so the likelihood is nearly flat along
# these directions: the eight scalars trade off against each other (see
# the posterior correlations, e.g. ``b`` with ``c4`` and ``a`` with ``k``)
# and against the spatial parameters held fixed here. In the published fit
# the scalars stayed close to their starting values, and the lead field and
# connection gains absorbed most of the fit.
#
# The Laplace widths are therefore not a statement about these subjects'
# physiology: they are conditional on the fixed lead field and gains, and
# too narrow because the residuals are treated as independent. A fuller
# analysis would fit ``sigma`` jointly, use more epochs and ``refine=5``
# with ``n_noise=128`` (``AGENTS.md``), and compare several starts.

# %%
# Summary
# -------
# * The paper's model is a short subclass of the current ``JansenRit`` and
#   reproduces the original code to float32 precision with the published
#   parameters (equivalence check above).
# * Re-simulated with the current API, the published fits reproduce the
#   recorded TEPs about as well as the published simulations (table above;
#   the current-API numbers average ``K`` noise realisations, the published
#   ones are single realisations).
# * Virtual lesions in time, all run in one batched simulation, show that
#   the late TEP components depend on recurrent feedback through the
#   connectome.
# * Re-estimating subject 0's scalar parameters with
#   :class:`~whobpyt.inference.Fitter` and :func:`~whobpyt.inference.laplace`,
#   with the spatial parameters fixed, gives a fit of similar quality at
#   quite different values: with one TEP these parameters are weakly
#   identified, and the posterior widths are conditional and too narrow.
#
# What would let this run on the stock model: options in
# :class:`~whobpyt.models.JansenRit` for the coupling source and target
# populations (E to E here), a ``log1p`` connectivity transform, the
# stimulated population, the noise-driven populations, and lead-field
# normalisation; and a library way to switch the coupling off at a given
# time (the ``cut`` value here).
print(f"total run time: {time.time() - t_start:.0f} s")
plt.show()

# %%
# References
# ----------
# Momi, D., Wang, Z., Griffiths, J.D. (2023). "TMS-evoked responses are driven
# by recurrent large-scale network dynamics." eLife 12:e83232.
# https://doi.org/10.7554/eLife.83232
#
# Biabani, M., Fornito, A., Mutanen, T.P., Morrow, J., Rogasch, N.C. (2019).
# Characterizing and minimizing the contribution of sensory inputs to
# TMS-evoked potentials. Brain Stimulation 12, 1537-1552.
#
# Biabani, M., Fornito, A., Coxon, J.P., Fulcher, B.D., Rogasch, N.C. (2021).
# The correspondence between EMG and EEG measures of changes in cortical
# excitability following transcranial magnetic stimulation. J Physiol 599,
# 2907-2932.
