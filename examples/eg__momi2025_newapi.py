"""
.. _ex-momi2025-newapi:

==========================================================================================
Gradients of excitability and recurrence (Momi et al., 2025) with the current WhoBPyT API
==========================================================================================

This example revisits the multi-site intracerebral stimulation study of
Momi et al. (Nature Communications 2025) with the current WhoBPyT API
(:class:`~whobpyt.models.JansenRit`, :class:`~whobpyt.simulate.Simulator`,
:class:`~whobpyt.inference.Fitter`, :func:`~whobpyt.inference.laplace`,
:mod:`whobpyt.analysis`).

.. note::

   :ref:`ex-momi2025` is the exact replication of the paper: it runs the
   original code, kept in ``whobpyt.archive.momi2025``. This page is the
   current-API version. It uses the same data and the published model fit,
   shows that the current model reproduces the archived one to
   floating-point precision, and redoes the key analyses with current code.
   Some steps are shortened so that the page builds in a few minutes on a
   CPU.

Please read the `paper <https://doi.org/10.1038/s41467-025-58187-6>`_, and
cite it if you use this code:

Momi D., Wang Z., Parmigiani S., Mikulan E., Bastiaens S.P., Oveisi M.P.,
Kadak K., Gaglioti G., Waters A.C., Hill S., Pigorini A., Keller C.J.,
Griffiths J.D. (2025). "Stimulation mapping and whole-brain modeling reveal
gradients of excitability and recurrence in cortical networks." Nature
Communications 16, 3222,
`doi: 10.1038/s41467-025-58187-6 <https://doi.org/10.1038/s41467-025-58187-6>`_.

What the study found
--------------------
Thirty-six patients with drug-resistant epilepsy received intracerebral
electrical stimulation (iES) at 323 sites while scalp high-density EEG and
stereotactic EEG (sEEG) were recorded. Stimulation of high-order networks
(default mode, frontoparietal, ...) evoked larger late responses than
stimulation of low-order networks (visual, somatomotor): a gradient of
excitability along the cortical hierarchy. Whole-brain models fitted to each
session showed why: removing, in the fitted model, the connections that feed
activity back into the stimulated network ("virtual dissection") suppressed
the late responses of high-order networks much more than those of low-order
ones. The late responses depend on recurrent whole-brain feedback, and
high-order networks depend on it most.

What this page does
-------------------
1. Recompute the empirical excitability gradient (EEG and sEEG) from the
   evoked responses of all 323 sessions.
2. Load the published model fit, identify its differences from the standard
   :class:`~whobpyt.models.JansenRit`, express them as a small subclass, and
   check that it reproduces the archived model with the same noise.
3. Virtual dissection of the fitted model with the current
   :class:`~whobpyt.simulate.Simulator`, and the group-level dissection
   result from the published simulations of all sessions.
4. A batched in-silico version of the experiment: one fitted brain,
   stimulated in each of the seven networks, intact and dissected.
5. Refit the session's local parameters with :class:`~whobpyt.inference.Fitter`
   (MAP) and get a Laplace posterior.
"""

# %%
# Imports
# -------
import os
import pickle
import time
import warnings

import matplotlib.pyplot as plt
import mne
import nibabel as nib
import numpy as np
import torch
from scipy.signal import find_peaks

from whobpyt.analysis import evoked_fit_statistics
from whobpyt.archive.momi2025.jansen_rit import RNNJANSEN, ParamsJR, par
from whobpyt.core import LogNormal, Normal, Param, Positive
from whobpyt.datasets.fetchers import fetch_egmomi2025
from whobpyt.inference import Fitter, GaussianTimeSeries, laplace
from whobpyt.models import JansenRit
from whobpyt.simulate import Simulator, stimuli

warnings.filterwarnings("ignore", category=RuntimeWarning, module="mne")
torch.manual_seed(0)
t_start = time.time()

# %%
# Data
# ----
# The same files as :ref:`ex-momi2025` (about 6 GB; downloaded once to
# ``~/.whobpyt/data``, or to ``$WHOBPYT_DATA``).
data_folder = fetch_egmomi2025()
emp = os.path.join(data_folder, "empirical_data")

# Scalp EEG evoked responses of all sessions: (323 sessions, 185 channels,
# 1001 samples), 1 kHz, -300 ... 700 ms around the stimulus.
all_eeg_evoked = np.load(os.path.join(emp, "all_eeg_evoked.npy"))
# Single trials of one session (used for the channel layout, the time axis
# and, below, as a noise reference).
epo_eeg = mne.read_epochs(os.path.join(emp, "example_epoched.fif"), verbose=False)
times = epo_eeg.times
# Stimulated region of every session (Schaefer 1000-parcel, 7-network labels).
with open(os.path.join(emp, "dist_Schaefer_1000parcels_7net.pkl"), "rb") as f:
    stim_region = pickle.load(f)["stim_region"]

networks = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
# Yeo et al. (2011) network colours (the Limbic one is darkened for contrast).
net_colours = ["#781286", "#4682B4", "#00760E", "#C43AFA", "#A0B46E", "#E69422", "#CD3E4E"]


def network_of(label):
    """Network name contained in a Schaefer label, e.g. 'LH_Default_PFC_3'."""
    return next(n for n in networks if f"_{n}_" in f"_{label}_")


session_net = np.array([network_of(lab) for lab in stim_region])
print({n: int((session_net == n).sum()) for n in networks}, "sessions per network")

# %%
# 1. The empirical excitability gradient
# --------------------------------------
# The response strength of a session is its global mean field amplitude
# (GMFA, the s.d. across channels at each sample) relative to the
# pre-stimulus baseline (the first 300 samples), and the area under it in
# three windows that follow the peaks of the grand-average response. The
# computations follow the original analysis code exactly (including its
# normalisation constants), so the numbers are the same as in
# :ref:`ex-momi2025`.
BASE = slice(0, 300)


def network_means(per_session):
    """Average a (sessions, ...) array within each stimulated network."""
    return np.stack([per_session[session_net == n].mean(0) for n in networks])


trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 has only trapz


def window_auc(ts, bounds, norms, baseline):
    """Baseline-corrected area under ``ts`` in consecutive windows (dx = 5)."""
    return np.array([trapezoid(ts[a:b] - baseline, dx=5) / nrm
                     for (a, b), nrm in zip(zip(bounds[:-1], bounds[1:]), norms)])


def plot_auc_bars(auc, titles, ylabel, suptitle):
    fig, axes = plt.subplots(1, len(titles), figsize=(12, 3.5), sharey=True)
    for ax, vals, title in zip(axes, auc.T, titles):
        ax.bar(range(len(networks)), vals, color=net_colours)
        ax.set_xticks(range(len(networks)), networks, rotation=45)
        ax.set_title(title)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(suptitle)
    fig.tight_layout()


# Scalp EEG: GMFA per session, baseline-subtracted and rectified.
gmfa_eeg = all_eeg_evoked.std(1)
gmfa_eeg = np.abs(gmfa_eeg - gmfa_eeg[:, BASE].mean(1, keepdims=True))
net_gmfa = network_means(gmfa_eeg)
grand = (net_gmfa - net_gmfa[:, BASE].mean()).mean(0)

# The three largest local minima of the grand average within the first 700
# samples bound the analysis windows (as in the original code).
peaks, _ = find_peaks(-grand[:700], distance=1)
three = np.sort(peaks[np.argsort(grand[peaks])[::-1][:3]])
bounds = [300, *three]
auc_eeg = np.stack([window_auc(g, bounds, np.diff(bounds), g[BASE].mean()) for g in gmfa_eeg])
auc_eeg_net = network_means(auc_eeg) * 1e5
win_titles = [f"{times[a] * 1e3:.0f}-{times[b] * 1e3:.0f} ms" for a, b in zip(bounds[:-1], bounds[1:])]

fig, ax = plt.subplots(figsize=(9, 3))
for g, n, c in zip(net_gmfa, networks, net_colours):
    ax.plot(times * 1e3, g - g[BASE].mean(), color=c, lw=2, label=n)
ax.set_xlim(-100, 500)
ax.set_xlabel("time (ms)")
ax.set_ylabel("GMFA")
ax.legend(ncol=4, fontsize=8)
ax.set_title("Scalp EEG response, averaged by stimulated network")
fig.tight_layout()
plot_auc_bars(auc_eeg_net, win_titles, "AUC (a.u.)", "Scalp EEG: response strength by network")
print("EEG windows (ms):", win_titles)
print("EEG AUC by network:\n", dict(zip(networks, auc_eeg_net.round(2).tolist())))

# %%
# The same for sEEG. Here each contact is baseline-corrected first, and the
# windows are the fixed ones of the original analysis (-2-37, 37-78 and
# 78-400 ms).
with open(os.path.join(emp, "all_epo_seeg.pkl"), "rb") as f:
    all_epo_seeg = pickle.load(f)
gmfa_seeg = np.stack([(x - x[:, BASE].mean(1, keepdims=True)).std(0)
                      for x in all_epo_seeg.values()])
del all_epo_seeg
seeg_bounds = [298, 337, 378, 700]
auc_seeg = np.stack([window_auc(g, seeg_bounds, [33, 45, 319], g[BASE].mean()) for g in gmfa_seeg])
auc_seeg_net = network_means(auc_seeg) * 1e3
plot_auc_bars(auc_seeg_net,
              [f"{times[a] * 1e3:.0f}-{times[b] * 1e3:.0f} ms"
               for a, b in zip(seeg_bounds[:-1], seeg_bounds[1:])],
              "AUC (a.u.)", "sEEG: response strength by network")
print("sEEG AUC by network:\n", dict(zip(networks, auc_seeg_net.round(2).tolist())))

# %%
# In both modalities the late responses are larger when the stimulated
# region belongs to a high-order network (dorsal attention, frontoparietal
# control, default) than to the visual or somatomotor networks. The
# individual sessions vary a lot (see the paper's statistics); these bars
# are the network means.
#
# 2. The published model fit, old and new
# ---------------------------------------
# The dataset includes one session's fitted model, saved with the WhoBPyT
# version of the time as a pickle of the whole fitting object (3 GB, mostly
# training history). Its classes were defined in modules that no longer
# exist, so we unpickle the WhoBPyT objects as plain attribute containers and
# read the fitted values from them (tensors load normally). Only unpickle
# files from a source you trust.
class _Container:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("whobpyt."):
            return type(name, (_Container,), {})
        return super().find_class(module, name)


with open(os.path.join(data_folder, "example_fittingresults", "example-fittingresults.pkl"), "rb") as f:
    _fit = _LegacyUnpickler(f).load()
_m = _fit.model
PAR_NAMES = ["A", "a", "B", "b", "g", "g_f", "g_b", "c1", "c2", "c3", "c4", "std_in",
             "vmax", "v0", "r", "y0", "mu", "k", "cy0", "ki", "lm"]
published = {
    "params": {n: (getattr(_m.params, n).val.detach().numpy().copy(),
                   bool(getattr(_m.params, n).asLog)) for n in PAR_NAMES},
    # per-connection log-gains: w_ll (P->P), w_ff (P->E), w_bb (P->I)
    "gains": {w: _m._parameters[w].detach().numpy().copy() for w in ("w_ll", "w_ff", "w_bb")},
    "sc": np.asarray(_m.sc, dtype=float),       # log-normalised Schaefer-200 connectome
    "dist": _m.dist.numpy().astype(float),      # inter-regional distances (mm)
    "lm_initial": np.asarray(_m.lm, dtype=float),  # lead field before fitting (185 x 200)
    "eeg": np.asarray(_fit.trainingStats.outputs["eeg_testing"]),  # its simulated EEG
}
del _fit, _m

# %%
# Which session is it? Its simulated EEG matches the (normalised) evoked
# response of session 110 (r = 0.98); the next best session correlates
# about 0.86.
def normalised_target(evoked):
    """-100 ... 300 ms, scaled so the session's largest value is 2, average-referenced."""
    y = evoked[:, 200:600] / np.abs(evoked).max() * 2
    return y - y.mean(0, keepdims=True)


r_sessions = np.array([np.corrcoef(published["eeg"].ravel(), normalised_target(e).ravel())[0, 1]
                       for e in all_eeg_evoked])
SES = int(np.argmax(r_sessions))
stim_net = session_net[SES]
print(f"published fit = session {SES} (r = {r_sessions[SES]:.3f}; next best "
      f"{np.sort(r_sessions)[-2]:.3f}); stimulated region {stim_region[SES]} ({stim_net})")

# %%
# How the archived model differs from the standard Jansen-Rit model
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# ``whobpyt.archive.momi2025.RNNJANSEN`` has the equations of
# :class:`~whobpyt.models.JansenRit` with four differences:
#
# * **Feedback sign.** The delayed input to the inhibitory population enters
#   with a *plus* sign (standard model: minus).
# * **Laplacian.** The row-sum ("self") term of the coupling acts on the
#   current pyramidal output ``P`` for all three populations (standard
#   model: on ``E - I`` for the excitatory and inhibitory inputs).
# * **Mask.** The normalised coupling matrices are multiplied by a 0/1
#   ``mask``, the tool of the virtual dissection (the row sums use the
#   masked matrix).
# * **Parameter transforms.** Each parameter passes through a ReLU in the
#   forward pass, and ``mu`` and ``k`` get offsets: the conduction velocity
#   is ``0.1 + mu`` and the stimulus gain ``5 + k``.
#
# The stimulus enters as ``k * ki * u`` on the pyramidal population, as in
# the standard model, with per-region weights ``ki`` computed from the sEEG
# response around the stimulated contact.
#
# The first three are properties of the network coupling, so a subclass
# that changes :meth:`~whobpyt.models.JansenRit.connectivity` suffices.
# The Laplacian term is folded into the diagonal of each coupling matrix:
# the diagonal has zero delay, so the model applies it to the current ``P``
# (exactly what the archived model does), and ``use_laplacian=False`` turns
# off the standard version. The mask is a buffer, and can also be passed
# per batch member through ``values={'mask': ...}`` (declared in
# :meth:`~whobpyt.models.base.NeuralMassModel.extra_value_shapes`), so intact
# and dissected networks can run in one batch. The parameter transforms are
# applied once, when converting the published values.
class Momi2025JansenRit(JansenRit):
    """:class:`JansenRit` with the coupling of the Momi et al. (2025) model.

    Parameters
    ----------
    *args, **kwargs
        As :class:`~whobpyt.models.JansenRit` (``use_laplacian`` is fixed
        to False; the Laplacian is part of :meth:`connectivity`).
    mask : array, shape (N, N), optional
        Multiplies the normalised coupling (target x source). Default: ones.
    """

    def __init__(self, *args, mask=None, **kwargs):
        super().__init__(*args, use_laplacian=False, **kwargs)
        n = self.n_nodes
        self.register_buffer("mask", torch.ones(n, n) if mask is None
                             else torch.as_tensor(np.asarray(mask), dtype=torch.float32))

    def extra_value_shapes(self):
        return {"mask": (self.n_nodes, self.n_nodes)}

    def connectivity(self, v):
        """(B, N, N) coupling: masked, Laplacian on the diagonal, P->I sign flipped."""
        W = super().connectivity(v)
        mask = v.get("mask", self.mask)

        def fold(w):
            w = w * mask
            return w - torch.diag_embed(w.sum(-1))

        # forward() multiplies the P->I coupling by -1; the archived model adds it
        return {"p2p": fold(W["p2p"]), "p2e": fold(W["p2e"]), "p2i": -fold(W["p2i"])}


def momi2025_values(pub):
    """Published (archive) parameters -> values for :class:`Momi2025JansenRit`."""
    relu = lambda x: np.maximum(x, 0.0)
    vals = {}
    for name, (raw, as_log) in pub["params"].items():
        v = np.exp(raw) if as_log else raw
        if name == "mu":
            v = 0.1 + relu(v)
        elif name == "k":
            v = 5.0 + relu(v)
        elif name in ("A", "a", "B", "b", "g", "g_f", "g_b", "c1", "c2", "c3", "c4", "std_in"):
            v = relu(v)
        vals[name] = float(np.squeeze(v)) if np.size(v) == 1 else np.asarray(v, dtype=float)
    vals["ki"] = vals["ki"].ravel()
    vals.update(w_p2p=pub["gains"]["w_ll"], w_p2e=pub["gains"]["w_ff"], w_p2i=pub["gains"]["w_bb"])
    return vals


pub_values = momi2025_values(published)
print({k: round(v, 3) for k, v in pub_values.items() if isinstance(v, float)})
model = Momi2025JansenRit(published["sc"], published["dist"], params=pub_values)


def archive_model(pub):
    """The published fit as an archived ``RNNJANSEN`` (the paper's code)."""
    kw = {n: par(raw, asLog=as_log) for n, (raw, as_log) in pub["params"].items()}
    m = RNNJANSEN(ParamsJR(**kw), node_size=200, TRs_per_window=20, step_size=1e-4,
                  output_size=185, tr=1e-3, sc=pub["sc"], lm=pub["lm_initial"],
                  dist=pub["dist"], use_fit_gains=True, mask=np.ones((200, 200)))
    with torch.no_grad():
        for w in ("w_ll", "w_ff", "w_bb"):
            getattr(m, w).copy_(torch.as_tensor(pub["gains"][w]))
    return m


# %%
# Equivalence check
# ^^^^^^^^^^^^^^^^^
# Both models start from the same random state, get the same noise (both
# draw it from torch's global generator in the same order) and the same
# stimulus: 2000 units for 10 ms at samples 65-75 of the 400-sample
# (-100 ... 300 ms) epoch, as in the paper, after 1000 samples of rest.
# The archived model runs in its 20-sample windows, the new one through the
# :class:`~whobpyt.simulate.Simulator`.
WARM, T, ONSET = 1000, 400, 65
rng = np.random.default_rng(0)
x0 = torch.tensor(rng.uniform(-0.1, 0.1, (200, 3, 2)), dtype=torch.float32)  # (N, pop, [x, v])
h0 = torch.tensor(rng.uniform(0.0, 0.1, (200, 500)), dtype=torch.float32)    # delay history
h0[:, 0] = x0[:, 0, 0]

arch = archive_model(published)
u = np.zeros((200, 10, WARM + T, 3))
u[:, :, WARM + ONSET:WARM + ONSET + 10, 0] = 2000.0
torch.manual_seed(1)
t0 = time.time()
X, hE, eeg_arch = x0.clone(), h0.clone(), []
with torch.no_grad():
    for w in range((WARM + T) // 20):
        out, hE = arch(torch.tensor(u[:, :, w * 20:(w + 1) * 20], dtype=torch.float32), X, hE)
        X = out["current_state"]
        eeg_arch.append(out["eeg"].numpy())
eeg_arch = np.concatenate(eeg_arch, 1)[:, WARM:]
t_arch = time.time() - t0

state0 = {"x": torch.cat([x0[:, :, 0], x0[:, :, 1]], 1)[None],  # (1, N, 6): P, E, I, Pv, Ev, Iv
          "history": h0[None]}                                  # (1, N, 500)
stim_full = stimuli.pulse(model, WARM + T, onset=WARM + ONSET, duration=10, amplitude=2000.0)
torch.manual_seed(1)
t0 = time.time()
eeg_new = Simulator(model).run(n_samples=WARM + T, stimulus=stim_full, state=state0,
                               record=["eeg"])["eeg"][0, :, WARM:]
t_new = time.time() - t0
diff = np.abs(eeg_new - eeg_arch).max()
print(f"archived model {t_arch:.0f} s, current model {t_new:.0f} s")
print(f"max |difference| = {diff:.2e} (largest |EEG| = {np.abs(eeg_arch).max():.2f}); "
      f"r = {np.corrcoef(eeg_new.ravel(), eeg_arch.ravel())[0, 1]:.8f}")

t_ms = np.arange(T) - 100  # ms relative to t = 0 of the recording
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
axes[0].plot(t_ms, eeg_arch.std(0), "k", lw=3, label="archive (RNNJANSEN)")
axes[0].plot(t_ms, eeg_new.std(0), "C1--", label="current (Momi2025JansenRit)")
axes[0].set_ylabel("GMFA")
axes[0].legend(fontsize=8)
axes[0].set_title("Same parameters, state and noise")
axes[1].plot(t_ms, (eeg_new - eeg_arch).T, lw=0.5)
axes[1].set_title("difference, all channels")
for ax in axes:
    ax.set_xlabel("time (ms)")
fig.tight_layout()

# %%
# The two agree to float32 rounding (largest difference about 2e-6, i.e.
# below 1e-6 of the signal's range). They agree equally well with the noise
# switched off. The simulated response also resembles
# the one stored with the fit (r of about 0.7); it is not identical because
# the stored simulation used another random initial state and noise.
#
# 3. Virtual dissection
# ---------------------
# One session
# ^^^^^^^^^^^
# Following the paper, the dissection removes every connection *into* the
# stimulated network from regions outside it, from 80 samples into the epoch
# (-20 ms, just after the 10 ms stimulus) onwards. Activity can still leave
# the network, but cannot come back through the rest of the brain. The
# simulation runs in two parts that share the first: the
# :class:`~whobpyt.simulate.SimulationResult` keeps its ``final_state``, and
# the second part is run twice from it with the same noise seed, once with
# the intact and once with the dissected ``mask``.
#
# The network of each of the 200 regions comes from the Schaefer annotation
# files in the dataset.
anat = os.path.join(data_folder, "anatomical")
labels = [n.decode().replace("7Networks_", "")
          for h in ("lh", "rh")
          for n in nib.freesurfer.read_annot(
              os.path.join(anat, f"{h}.Schaefer2018_200Parcels_7Networks_order.annot"))[2][1:]]
region_net = np.array([network_of(lab) for lab in labels])


def dissection_mask(net):
    """Ones, except inputs to regions of ``net`` from regions outside it."""
    inside = region_net == net
    mask = np.ones((200, 200))
    mask[np.ix_(inside, ~inside)] = 0.0
    return mask


CUT = 80  # sample at which the connections are removed
sim = Simulator(model)
stim = stimuli.pulse(model, T, onset=ONSET, duration=10, amplitude=2000.0)
first = sim.run(n_samples=CUT, stimulus=stim[:, :, :CUT], warmup=WARM, seed=0)
second = {name: sim.run(n_samples=T - CUT, state=first.final_state, seed=1,
                        values={"mask": mask})
          for name, mask in [("intact", np.ones((200, 200))),
                             ("dissected", dissection_mask(stim_net))]}
eeg_vd = {name: np.concatenate([first["eeg"], res["eeg"]], -1)[0] for name, res in second.items()}

# AUC of the GMFA in the three windows of the paper's model analysis
# (0-37, 37-78 and 78-297 ms after t = 0), normalised as in the original code.
MODEL_BOUNDS, MODEL_NORMS = [100, 137, 178, 397], [37, 45, 322]


def model_auc(eeg):
    """``eeg`` (..., C, 400) -> AUC of its GMFA in the three windows, (..., 3)."""
    g = np.asarray(eeg).std(-2)
    flat = g.reshape(-1, g.shape[-1])
    out = np.stack([window_auc(x, MODEL_BOUNDS, MODEL_NORMS, x[:100].mean()) for x in flat])
    return out.reshape(*g.shape[:-1], 3)


plt.figure(figsize=(7, 3))
for (name, eeg), ls in zip(eeg_vd.items(), ["-", "--"]):
    plt.plot(t_ms, eeg.std(0), "k", ls=ls, label=name)
plt.axvline(CUT - 100, color="0.6", lw=0.8)
plt.xlabel("time (ms)")
plt.ylabel("GMFA")
plt.title(f"Session {SES}: {stim_net} stimulation, intact vs dissected")
plt.legend()
plt.tight_layout()
auc_ses = {name: model_auc(eeg) for name, eeg in eeg_vd.items()}
print("AUC intact   :", auc_ses["intact"].round(4))
print("AUC dissected:", auc_ses["dissected"].round(4))

# %%
# This session stimulated the default mode network. The early response
# (first window) is unchanged, since it happens before the cut, while the
# late response (78-297 ms) loses about half of its area once activity can
# no longer return to the network through the rest of the brain.

# %%
# All sessions (published simulations)
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Refitting all 323 sessions is far beyond a documentation build (each fit
# took hours). The dataset contains the paper's simulations of every fitted
# session, intact and dissected. The same AUC code gives the group result
# of the paper (Fig. 3B): dissection removes much more of the late response
# of high-order networks.
mr = np.load(os.path.join(data_folder, "virtual_dissection", "model_results.npy"),
             allow_pickle=True).item()
auc_change = model_auc(mr["eeg_test_lesion"]) - model_auc(mr["eeg_test"])   # (323, 3)
del mr
auc_change_net = network_means(auc_change)
plot_auc_bars(auc_change_net, ["0-37 ms", "37-78 ms", "78-297 ms"],
              "AUC dissected - intact",
              "Published fits, all sessions: effect of virtual dissection")
print("late-window AUC change by network (published fits):\n",
      dict(zip(networks, auc_change_net[:, 2].round(4).tolist())))

# %%
# 4. One brain, seven stimulation sites (batched)
# -----------------------------------------------
# The paper fitted one model per session. A cheaper in-silico version of
# the same question keeps one fitted brain (session 110's) and moves the
# stimulation site: one site per network, each simulated intact and
# dissected. With the current API this is a single batched simulation: the
# stimulation weights ``ki`` and the ``mask`` are given per batch member
# through ``values``.
#
# The site of each network is its left-hemisphere region closest to the
# others of the same network (the most central one), and the weights follow
# the paper's recipe: the site and its four nearest regions, weighted down
# linearly with distance (the session's own weights cover five regions too).
# This is an illustration with one connectome and one set of fitted gains,
# not a replication of the per-session analysis.
lh = np.array([lab.startswith("LH_") for lab in labels])
dist = published["dist"]
site_ki = []
for net in networks:
    idx = np.where((region_net == net) & lh)[0]
    site = idx[np.argmin(dist[np.ix_(idx, idx)].mean(1))]
    near = np.argsort(dist[site])[:5]
    w = np.zeros(200)
    w[near] = (dist[site, near].max() / 10 + 0.5) - dist[site, near] / 10
    site_ki.append(w)
    print(f"{net:>12}: site {labels[site]}")
site_ki = np.array(site_ki)                                    # (7, 200)
masks = np.stack([np.ones((200, 200))] * 7 + [dissection_mask(n) for n in networks])

t0 = time.time()
first7 = sim.run(n_samples=CUT, stimulus=stim[:, :, :CUT], warmup=WARM, seed=0,
                 values={"ki": site_ki})
state14 = {k: torch.cat([v, v]) for k, v in first7.final_state.items()}  # members 0-6 again
second14 = sim.run(n_samples=T - CUT, state=state14, seed=1,
                   values={"ki": np.concatenate([site_ki, site_ki]), "mask": masks})
eeg14 = np.concatenate([np.concatenate([first7["eeg"]] * 2), second14["eeg"]], -1)
print(f"14 simulations in one batch: {time.time() - t0:.0f} s")
auc14 = model_auc(eeg14)                                       # (14, 3)
sweep_change = auc14[7:] - auc14[:7]                            # dissected - intact

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for i, (net, c) in enumerate(zip(networks, net_colours)):
    axes[0].plot(t_ms, eeg14[i].std(0), color=c, label=net)
    axes[0].plot(t_ms, eeg14[7 + i].std(0), color=c, ls="--")
axes[0].set_xlabel("time (ms)")
axes[0].set_ylabel("GMFA")
axes[0].set_title("intact (solid) and dissected (dashed)")
axes[0].legend(fontsize=7, ncol=2)
axes[1].bar(range(7), sweep_change[:, 2], color=net_colours)
axes[1].set_xticks(range(7), networks, rotation=45)
axes[1].set_ylabel("late AUC, dissected - intact")
axes[1].set_title("one brain, seven stimulation sites")
fig.tight_layout()
rank_r = np.corrcoef(np.argsort(np.argsort(sweep_change[:, 2])),
                     np.argsort(np.argsort(auc_change_net[:, 2])))[0, 1]
print("late-window AUC change by network (one brain):\n",
      dict(zip(networks, sweep_change[:, 2].round(4).tolist())))
print(f"rank correlation with the published group result: {rank_r:.2f}")

# %%
# The result only partly agrees with the group analysis (rank correlation
# 0.36). Dissection reduces the late response for the frontoparietal,
# default, salience and limbic sites and leaves the visual and somatomotor
# sites unchanged, as in the paper, but the reductions are small, and the
# dorsal attention site responds *more* after dissection. One connectome,
# one set of gains fitted to a default-network stimulation, and a single
# site per network carry far less information than 323 personalised fits:
# this is an illustration of a batched experiment, not a test of the
# hypothesis.
#
# 5. Refitting the session with the current inference tools
# ---------------------------------------------------------
# The published fit estimated the scalar neural-mass parameters together
# with three 200 x 200 matrices of connection gains and the 185 x 200 lead
# field (about 135,000 parameters, 150 epochs). That is too slow for this
# page. Here we keep the fitted gains and lead field, restart the local
# parameters from standard values, and estimate
#
# * ``a``, ``b``: excitatory and inhibitory synaptic rate constants,
# * ``g``: the global coupling onto pyramidal cells (fixed at 200 in the
#   paper),
# * ``cy0``: the EEG scale, and ``y0``: one offset per channel,
#
# with :class:`~whobpyt.inference.Fitter` (a noise ensemble per step,
# 100-sample windows, as in :ref:`ex-tmseeg`) and a Laplace posterior at
# the end.
#
# The target is the session's evoked response, normalised as in the paper.
target = normalised_target(all_eeg_evoked[SES])                  # (185, 400)

# %%
# Likelihood. :ref:`ex-tmseeg` whitens the residuals with a noise model
# estimated from the session's single trials. Here single trials exist only
# for one other session (``example_epoched.fif``, session 0). We tried
# whitening with those as a proxy (``NoiseWhitener.from_trials``): the fit
# then shrank the response (``cy0`` fell six-fold, ``b`` to 11/s) and the
# explained variance of the evoked response fell from 0.77 to 0.36, i.e.
# the borrowed noise model weights the data in a way that does not suit
# this session. We therefore use an i.i.d. Gaussian likelihood, the
# probabilistic counterpart of the RMSE the paper minimised, with a fitted
# noise level ``sigma``. Its Laplace widths ignore the temporal and spatial
# correlations of the EEG noise and are therefore too narrow (by several
# times for Jansen-Rit models, see ``AGENTS.md``).
objective = GaussianTimeSeries(sigma=1.0)

# %%
# The model: the published fit with the four scalar parameters reset and
# made free. Priors are log-normal, centred on the standard Jansen-Rit rate
# constants and on the paper's coupling.
fitted = dict(
    a=Param(100.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(100.0), 0.2)),
    b=Param(50.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(50.0), 0.2)),
    g=Param(200.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(200.0), 0.5)),
    cy0=Param(1.0, fit=True, constraint=Positive(), prior=LogNormal(0.0, 2.0)),
)
fit_model = Momi2025JansenRit(published["sc"], published["dist"],
                              params={**pub_values, **fitted, "y0": np.zeros(185)})
fit_sim = Simulator(fit_model)

# Starting values of the nuisance parameters, as in :ref:`ex-tmseeg`: the
# baseline of a simulated ensemble gives the offsets, a least-squares fit
# the scale.
start_trials = fit_sim.run(n_samples=T, stimulus=stim, warmup=WARM, seed=1, batch=8)["eeg"]
offset = start_trials.mean(0)[:, :ONSET].mean(1)  # before the stimulus
start = start_trials.mean(0) - offset[:, None]
cy0_init = float((start * target).sum() / (start * start).sum())
fit_model.params["cy0"].set_value(cy0_init)
fit_model.params.add("y0", Param(cy0_init * offset, fit=True, prior=Normal(0.0, 10.0)))
objective.params["sigma"].set_value(float(np.sqrt(((target - cy0_init * start) ** 2).mean())))
print(f"initial cy0 = {cy0_init:.3f}")

# %%
# Fit (MAP). A short run: 30 epochs of four 100-sample windows with an
# ensemble of 4 noise realisations; every epoch starts after 200 samples of
# rest. A full fit would use 40-50 epochs and ``n_noise=8``.
EPOCHS = 30
t0 = time.time()
fit = Fitter(fit_model, objective, lr=0.01, n_noise=4, lr_overrides={"y0": 0.02}).fit(
    target, stimulus=stim, epochs=EPOCHS, window=100, warmup=WARM, rewarmup=200, seed=0)
print(f"fit: {time.time() - t0:.0f} s")

fig, axes = plt.subplots(1, 2, figsize=(9, 3))
axes[0].plot(np.ravel(fit.history["data_loss"]))
axes[0].set_xlabel("epoch")
axes[0].set_title("data term (neg. log-likelihood)")
for k in fitted:
    v = np.ravel(fit.history["params"][k])
    axes[1].plot(v / v[0], label=k)
axes[1].set_xlabel("epoch")
axes[1].set_title("parameters relative to start")
axes[1].legend()
fig.tight_layout()

# %%
# Laplace posterior over the four scalar parameters (the 185 offsets and
# ``sigma`` are held at their fitted values), after up to three Newton
# steps towards the exact mode.
t0 = time.time()
post = laplace(fit_model, objective, target, window=100, stimulus=stim, warmup=WARM,
               n_noise=8, refine=3, apply=True)
print(f"laplace: {time.time() - t0:.0f} s; refinement rejected: {post.info['refine_rejected']}")
print("published values: " + ", ".join(f"{k} = {pub_values[k]:.2f}" for k in ("a", "b", "g", "cy0")))
for row in post.summary():
    print(f"{row['name']:>4}: {row['mean']:8.3f} +/- {row['std']:.3f}   "
          f"(95% {row['q2.5']:.3f} .. {row['q97.5']:.3f})")
print("posterior correlation:\n", post.correlation.numpy().round(2))

# %%
# Fitted vs published model vs data, over 0-300 ms (samples 100-400):
# correlation over all channels and samples, median per-channel
# correlation, GFP correlation, and the fraction of the data's sum of
# squares explained (:func:`~whobpyt.analysis.evoked_fit_statistics`). The
# published model has a constant resting topography (its offset ``y0`` is a
# single number), which we remove by baseline correction (samples before the
# stimulus) so that only the evoked response is compared.
pub_trials = sim.run(n_samples=T, stimulus=stim, warmup=WARM, seed=2, batch=8)["eeg"]
pub_trials = pub_trials - pub_trials[..., :ONSET].mean(-1, keepdims=True)
new_trials = fit_sim.run(n_samples=T, stimulus=stim, warmup=WARM, seed=2, batch=8)["eeg"]
for label, x in [("published fit", pub_trials), ("refitted", new_trials)]:
    s = evoked_fit_statistics(x, target, samples=slice(100, T))
    print(f"{label:>13}: " + ", ".join(f"{k} = {s[k]:.2f}" for k in ("r", "r_channel", "r_gfp", "R2")))

evoked = mne.EvokedArray(target, epo_eeg.info, tmin=-0.1, verbose=False)
simulated = mne.EvokedArray(new_trials.mean(0), epo_eeg.info, tmin=-0.1, verbose=False)
peak_times = [evoked.get_peak(ch_type="eeg", tmin=lo, tmax=hi)[1]
              for lo, hi in [(0.0, 0.03), (0.03, 0.08), (0.08, 0.2)]]
ts_args = dict(units=dict(eeg="scaled units"), scalings=dict(eeg=1))
topomap_args = dict(scalings=dict(eeg=1), units="a.u.")
evoked.plot_joint(times=peak_times, ts_args=ts_args, topomap_args=topomap_args,
                  title=f"Session {SES}: data")
simulated.plot_joint(times=peak_times, ts_args=ts_args, topomap_args=topomap_args,
                     title=f"Session {SES}: refitted model")

# %%
# Results and caveats
# -------------------
# * The current :class:`~whobpyt.models.JansenRit`, with the coupling of
#   the paper expressed in a 20-line subclass, reproduces the archived model
#   to float32 precision when given the same state and noise.
# * The empirical excitability gradient and the group-level virtual
#   dissection result are recomputed from the dataset with the paper's
#   window definitions and normalisation, so they match
#   :ref:`ex-momi2025`.
# * The batched one-brain experiment (section 4) is an illustration of how
#   such questions can be asked in a single simulation; it is not the
#   paper's analysis, which used each session's own fit.
# * The refit (section 5) changes only four scalar parameters with the
#   published gains and lead field held fixed. Starting from the standard
#   values it moves ``a``, ``b`` and ``g`` by about 10-15 % (to about 110/s,
#   57/s and 219) and explains more of the evoked response than the
#   published parameters (R^2 about 0.96 vs 0.77 after baseline
#   correction; part of the gain is the 185 per-channel offsets, which the
#   published model did not have). The loss is still decreasing after 30
#   epochs, so these are not converged estimates. The Laplace widths are
#   conditional on the fixed gains, lead field, offsets and ``sigma``, and
#   use an i.i.d. noise model: they are far too narrow to be read as the
#   uncertainty of the paper's model. ``a``, ``b`` and ``cy0`` are strongly
#   correlated: faster synaptic kinetics can be traded against a larger
#   EEG scale.
print(f"total run time: {time.time() - t_start:.0f} s")
plt.show()

# %%
# References
# ----------
# Momi, D., Wang, Z., Parmigiani, S., Mikulan, E., Bastiaens, S.P., Oveisi,
# M.P., Kadak, K., Gaglioti, G., Waters, A.C., Hill, S., Pigorini, A.,
# Keller, C.J., Griffiths, J.D. (2025). "Stimulation mapping and whole-brain
# modeling reveal gradients of excitability and recurrence in cortical
# networks." Nature Communications 16, 3222.
# https://doi.org/10.1038/s41467-025-58187-6
