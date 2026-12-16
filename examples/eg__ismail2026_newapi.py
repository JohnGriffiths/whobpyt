"""
.. _ex-ismail2026-newapi:

=====================================================================
Ismail et al. 2026 with the current API: language lateralization
=====================================================================

This example redoes the whole-brain modelling of Ismail et al. (2026) with
the current WhoBPyT API: :class:`~whobpyt.models.JansenRit`,
:class:`~whobpyt.simulate.Simulator` and :mod:`~whobpyt.simulate.stimuli`,
:class:`~whobpyt.inference.Fitter` and :func:`~whobpyt.inference.laplace`,
and :mod:`whobpyt.analysis`. If you use it, please cite the paper:

Ismail M.M., Momi D., Wang Z., Bastiaens S.P., Oveisi M.P., Greiner H.M., Mabbott D.J.,
Griffiths J.D., Kadis D.S. (2026).
"Developmental disinhibition gates language lateralization in childhood."
Nature Communications, `doi: 10.1038/s41467-026-71918-7 <https://doi.org/10.1038/s41467-026-71918-7>`_.

.. note::

   :ref:`ex-ismail2026` is the exact replication: it runs the paper's own
   code, kept unchanged in ``whobpyt.archive.ismail2026``, and plots the
   simulations of the fully trained models shipped with the data. This page
   is the current-API version. It first shows that the archived model *is* a
   :class:`~whobpyt.models.JansenRit` (with one small difference in the lead
   field, handled by a five-line subclass), then refits the same subject with
   :class:`~whobpyt.inference.Fitter`, and repeats the paper's laterality
   analysis and a simple version of its inhibition manipulations on the new
   fits. The fits here are short, so that the documentation build runs the
   page in under ten minutes on a CPU; they are a demonstration, not the
   published result.

The steps:

1. load the same data as :ref:`ex-ismail2026` (MEG evoked responses for
   verb-generation and noise trials, the subject's connectome, distances and
   lead field),
2. map the archived model onto :class:`~whobpyt.models.JansenRit` and check
   numerically that the two simulate the same thing,
3. fit one model to the verb trials and one to the noise trials,
4. compare the fitted early (-100..400 ms) evoked MEG with the data and
   with the paper's fit, with a Laplace posterior for a few parameters,
5. simulate 1.3 s and compare the verb-minus-noise beta power (700-1200 ms)
   in left and right frontal regions (paper Fig. 1D), and
6. change local and interhemispheric inhibition in the fitted models and
   see how the predicted laterality moves.
"""
# sphinx_gallery_thumbnail_number = 7

# %%
# 0. The study in brief
# ---------------------
# Children and adolescents performed a covert auditory verb-generation task
# in MEG: on *verb* trials they heard a noun and silently generated a verb;
# on *noise* trials they heard speech-shaped noise. Personalised Jansen-Rit
# network models were fitted to each subject's early evoked MEG (-100 to
# 400 ms), separately for the two trial types. Without being fitted to it,
# the models then predicted the later (700-1200 ms) beta-band (13-30 Hz)
# desynchronisation in the left frontal lobe and synchronisation in the right
# that marks left-lateralised expressive language. Exploring the fitted
# parameters showed that local inhibition decreases with age while
# interhemispheric inhibition increases, and that the reduction of local
# inhibition lets pre-existing asymmetries in interhemispheric inhibition
# drive laterality.
#
# .. image:: /_static/Ismail2026_SummaryFigure.png
#   :alt: Ismail et al. 2026 summary figure
#   :align: center

# %%
# 1. Setup
# --------
import contextlib
import io
import os
import pickle
import time
import warnings

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

from whobpyt.analysis import evoked_fit_statistics, psd
from whobpyt.compat import stimulus_from_legacy
from whobpyt.core import LogNormal, Normal, Param, Positive
from whobpyt.datasets.fetchers import fetch_egismail2026
from whobpyt.inference import Fitter, GaussianTimeSeries, laplace
from whobpyt.models import JansenRit
from whobpyt.simulate import Simulator, stimuli

# The paper's original model, used only for the equivalence check below.
from whobpyt.archive.ismail2026.jansen_rit import ParamsModel, RNNJANSEN

warnings.filterwarnings("ignore", category=RuntimeWarning, module="mne")
torch.manual_seed(0)
np.random.seed(0)
t_start = time.time()

# %%
# 2. Data
# -------
# The same files and preprocessing as :ref:`ex-ismail2026`: trial-averaged
# MEG (273 channels, 1 kHz, -100..400 ms) for verb and noise trials, each
# scaled to a maximum of 1; the lead field reduced from three orientations
# to one per source; and the log-transformed, normalised structural
# connectome and distance matrix of the 184-region parcellation.
output_dir = fetch_egismail2026()

verb_meg_raw = np.load(os.path.join(output_dir, "verb_evoked.npy"))    # (channels, time)
noise_meg_raw = np.load(os.path.join(output_dir, "noise_evoked.npy"))
verb_meg = verb_meg_raw / np.abs(verb_meg_raw).max()
noise_meg = noise_meg_raw / np.abs(noise_meg_raw).max()

lm_3d = loadmat(os.path.join(output_dir, "leadfield_3d.mat"))["M"]   # (sources, sensors, 3)
lm = np.zeros_like(lm_3d[:, :, 0])
for src in range(lm_3d.shape[0]):
    u, d, v = np.linalg.svd(lm_3d[src])
    lm[src] = u[:, :3].dot(np.diag(d)).dot(v[0])
lm = lm.T / 1e-11 * 5                                                  # (channels, sources)

sc = np.log1p(pd.read_csv(os.path.join(output_dir, "weights.csv"), header=None).values)
sc = sc / np.linalg.norm(sc)
dist = np.loadtxt(os.path.join(output_dir, "distance.txt"))

n_nodes, (n_chans, T) = sc.shape[0], verb_meg.shape
onset = 100                                          # sample of t = 0 (the auditory stimulus)
times_ms = np.arange(T) - onset
# Regions 0-92 are in the right hemisphere, 93-183 in the left.
right = np.arange(n_nodes) < 93
# The auditory input goes to the left and right Heschl's gyri (three regions).
auditory = [2, 183, 5]
print(f"{n_nodes} regions, {n_chans} channels, {T} samples")

# %%
# 3. The archived model is a Jansen-Rit network
# ---------------------------------------------
# ``whobpyt.archive.ismail2026.RNNJANSEN`` has the same equations as
# :class:`~whobpyt.models.JansenRit`: three populations per region
# (pyramidal ``P``, called ``M`` in the archive; excitatory ``E``;
# inhibitory ``I``), long-range input from delayed ``P`` onto each of
# them through three separately gain-scaled copies of the connectome, and a
# lead field that maps ``E - I`` to the sensors. The paper's question about
# local versus interhemispheric inhibition is asked of *these* parameters:
#
# * **local inhibition**: the within-region loop through the inhibitory
#   population, set by ``c3`` and ``c4`` (and ``B``, ``b``);
# * **long-range (e.g. interhemispheric) inhibition**: the connections
#   from ``P`` in other regions onto the inhibitory population, i.e. the
#   gain ``g_b`` and the per-connection log-gains ``w_p2i`` (``w_bb`` in the
#   archive), restricted to pairs of regions in opposite hemispheres.
#
# So no new mechanism is needed. The differences are in bookkeeping:
#
# ========================  ====================================  ============================
# archive (``RNNJANSEN``)   value the equations use               current API
# ========================  ====================================  ============================
# ``w_ll, w_ff, w_bb``      ``exp(w) * sc``, norm-normalised      ``w_p2p, w_p2e, w_p2i``
# ``A, B``                  ``relu(A)``, ``relu(B)``              ``A, B``
# ``a, b``                  ``1 + relu(a)``, ``1 + relu(b)``      ``a, b``
# ``g, g_f, g_b, c1..c4``   ``0.01 + relu(.)``                    ``g, g_f, g_b, c1..c4``
# ``k``, ``ki``             ``0.5 + relu(k)``, ``relu(ki)``       ``k``, ``ki``
# ``mu``                    ``1.5 + relu(mu)`` (delay = dist/mu)  ``mu``
# ``std_in``                noise s.d. ``5 + exp(std_in)``        ``std_in`` (the s.d. itself)
# ``kE``, ``kI``            constant drive onto E and I           (none; 0 in the paper)
# lead-field rows           divided by their **L1** norm          divided by their L2 norm
# ========================  ====================================  ============================
#
# The archive stores raw numbers and applies a ``relu`` plus a lower bound
# inside the equations; :class:`~whobpyt.core.Param` stores the value and
# keeps positivity in its constraint, so we convert values once. The
# constant drives ``kE`` and ``kI`` are fixed at 0 in the paper's
# configuration, so we leave them out. The one real difference is the lead
# field: the archive normalises each row by ``sum(|lm|)`` (its code computes
# ``sqrt(lm**2).sum()``), the current model by ``sqrt(sum(lm**2))``. That
# only rescales channels, but channels by different amounts, so we
# reproduce it with a small subclass that overrides
# :meth:`~whobpyt.models.JansenRit.lead_field`:


class IsmailJansenRit(JansenRit):
    """:class:`~whobpyt.models.JansenRit` with the lead-field normalisation of
    Ismail et al. (2026): rows divided by their L1 norm, then average-referenced.
    """

    def lead_field(self, v):
        lm = v["lm"]                                       # (B, C, N)
        lm_t = lm / lm.abs().sum(-1, keepdim=True)
        return lm_t - lm_t.mean(-2, keepdim=True)


def archive_values(arc):
    """Parameter values of an archived ``RNNJANSEN``, as used by its equations."""
    def raw(name):
        return getattr(arc, name).detach().double()
    relu = torch.relu
    vals = dict(A=relu(raw("A")), a=1 + relu(raw("a")), B=relu(raw("B")), b=1 + relu(raw("b")),
                std_in=5 + torch.exp(raw("std_in")), mu=1.5 + relu(raw("mu")),
                k=0.5 + relu(raw("k")), ki=relu(raw("ki"))[:, 0],
                vmax=raw("vmax"), v0=raw("v0"), r=raw("r"), y0=raw("y0"), cy0=raw("cy0"),
                lm=raw("lm"), w_p2p=raw("w_ll"), w_p2e=raw("w_ff"), w_p2i=raw("w_bb"))
    for name in ("g", "g_f", "g_b", "c1", "c2", "c3", "c4"):
        vals[name] = 0.01 + relu(raw(name))
    return {k: v.numpy() for k, v in vals.items()}


# %%
# Now the check. Build the archived model with the paper's settings (from
# :ref:`ex-ismail2026`; its parameters start at random draws around their
# prior means) and perturb its three gain matrices so that the connectivity
# is not uniform. Copy its values into the subclass and into the plain
# :class:`~whobpyt.models.JansenRit`, start all three from the same state,
# give them the same auditory input (5000 for 40 ms from t = 0, as in the
# paper), and reseed PyTorch's global random number generator before each
# call so that they draw the same noise. (The archive draws its noise from
# the global generator, in the same order as the current model does when no
# ``generator`` is passed; the noise cannot be switched off in the archive,
# whose noise s.d. is at least 5.)
ki0 = np.zeros((n_nodes, 1))
ki0[auditory] = 1
par = ParamsModel("JR", A=[3.25, 0.1], a=[100, 1], B=[22, 0.5], b=[50, 1], g=[400, 1],
                  g_f=[10, 1], g_b=[10, 1], c1=[135, 1], c2=[135 * 0.8, 1],
                  c3=[135 * 0.25, 1], c4=[135 * 0.25, 1], std_in=[0, 1], vmax=[5, 0],
                  v0=[6, 0], r=[0.56, 0], y0=[-0.5, 0.05], mu=[1., 0.1], k=[5, 0.2],
                  kE=[0, 0], kI=[0, 0], cy0=[5, 0], ki=[ki0, 0],
                  lm=[lm + 0.01 * np.random.randn(n_chans, n_nodes),
                      .1 * np.ones((n_chans, n_nodes)) + 0.01 * np.random.randn(n_chans, n_nodes)])
CHECK_T = 150
archive = RNNJANSEN(n_nodes, CHECK_T, 0.0001, n_chans, 0.001, sc, lm, dist, True, False, par)
with contextlib.redirect_stdout(io.StringIO()):      # the archive prints its lead field
    archive.setModelParameters()
with torch.no_grad():
    for w in (archive.w_ll, archive.w_ff, archive.w_bb):
        w.add_(0.3 * torch.randn_like(w))

vals = archive_values(archive)
ported = IsmailJansenRit(sc, dist, params=vals)
plain = JansenRit(sc, dist, params=vals)

u = np.zeros((n_nodes, 10, CHECK_T))                  # archive layout: (N, steps, samples)
u[:, :, 20:60] = 5000
x0 = 0.02 * torch.rand(n_nodes, 6) - 0.01
h0 = 0.02 * torch.rand(n_nodes, 500) - 0.01
h0[:, 0] = x0[:, 0]
outs = {}
for name, mdl in [("archive", archive), ("IsmailJansenRit", ported), ("JansenRit", plain)]:
    torch.manual_seed(123)
    with torch.no_grad():
        if mdl is archive:
            o, _ = mdl(torch.tensor(u, dtype=torch.float32), x0.clone(), h0.clone())
            outs[name] = {"P": o["P_window"], "E": o["E_window"], "I": o["I_window"],
                          "meg": o["eeg_window"]}
        else:
            state = {"x": x0[None].clone(), "history": h0[None].clone()}
            o, _ = mdl(state, CHECK_T, stimulus_from_legacy(u))
            outs[name] = {"P": o["P"][0], "E": o["E"][0], "I": o["I"][0], "meg": o["eeg"][0]}

print("max |difference| / max |archive|:")
for name in ("IsmailJansenRit", "JansenRit"):
    rel = {k: float((outs[name][k] - outs["archive"][k]).abs().max() / outs["archive"][k].abs().max())
           for k in ("P", "E", "I", "meg")}
    print(f"  {name:>16}: " + ", ".join(f"{k} {v:.1e}" for k, v in rel.items()))

fig, axes = plt.subplots(1, 2, figsize=(10, 3))
t_chk = np.arange(CHECK_T) - 20
for i, col in enumerate([0, 100]):
    axes[0].plot(t_chk, outs["archive"]["P"][auditory[0] if i == 0 else col], "k", lw=3, alpha=0.4,
                 label="archive" if i == 0 else None)
    axes[0].plot(t_chk, outs["IsmailJansenRit"]["P"][auditory[0] if i == 0 else col], "C0--",
                 label="IsmailJansenRit" if i == 0 else None)
axes[0].set_title("source activity P (auditory region and region 100)")
for ch in (10, 150):
    axes[1].plot(t_chk, outs["archive"]["meg"][ch], "k", lw=3, alpha=0.4)
    axes[1].plot(t_chk, outs["IsmailJansenRit"]["meg"][ch], "C0--")
    axes[1].plot(t_chk, outs["JansenRit"]["meg"][ch], "C3:", lw=1)
axes[1].set_title("MEG, two channels (red: plain JansenRit)")
axes[0].legend()
for ax in axes:
    ax.set_xlabel("time from input onset (ms)")
plt.tight_layout()

# %%
# The source activity of the archived and the current model agrees to about
# 1e-6 of its range, i.e. to single-precision rounding (the current model
# gathers the delayed input once per output sample rather than once per
# integration step and sums in a different order). The MEG output agrees
# to the same precision once the lead field is normalised as in the
# archive; with the standard :class:`~whobpyt.models.JansenRit` lead field
# the dynamics are identical but the channel amplitudes differ (red dotted
# lines). From here on we use ``IsmailJansenRit``.

# %%
# 4. Model and parameters for fitting
# -----------------------------------
# The paper's fit (``Model_fitting`` in the archive) minimised
# ``10 * RMSE`` plus a Gaussian prior penalty, with Adam at ``lr = 0.05``
# for 250 epochs of two 250-sample windows, and fitted almost everything:
# the 13 scalar parameters, the three 184 x 184 gain matrices, the 273 x 184
# lead field and, through hyperparameters, the prior means and precisions
# themselves. The priors were narrow (e.g. ``a = 100 +/- 1``, ``c4 = 33.75 +/- 1``),
# so the scalars barely move and the gain matrices and lead field do most of
# the fitting.
#
# We keep the same structure, written with :class:`~whobpyt.core.Param`:
#
# * the three log-gain matrices ``w_p2p, w_p2e, w_p2i`` (``fit_gains=True``,
#   starting at 0.05 as in the paper). They carry the subject-specific,
#   hemisphere-specific connectivity on which the laterality analysis
#   depends;
# * the lead field ``lm``, with a Gaussian prior centred on the measured one;
# * the scalars ``A, a, B, b, g, g_f, g_b, c1..c4``, positive, with
#   log-normal priors centred on the paper's prior means and 10% wide
#   (looser than the paper's, which fixed them in practice);
# * nuisance parameters: one output offset ``y0`` per channel (a scalar in
#   the paper) and the MEG scale ``cy0`` (fixed at 5 in the paper), both
#   initialised from a simulation below so that the short fit does not
#   spend its epochs on the overall offset and amplitude.
#
# Fixed at the paper's starting values: the conduction velocity ``mu``
# (with integer delays it gets no gradient anyway), the noise s.d.
# ``std_in = 5 + exp(0) = 6``, and the input gain ``k = 5.5``. The paper
# fitted ``k`` too, but its input (5.5 x 5000) is far beyond the
# ``tanh`` input bound of 500, so the drive is saturated and ``k`` has no
# effect (its gradient is zero). The likelihood is
# :class:`~whobpyt.inference.GaussianTimeSeries` with a fitted noise level
# ``sigma``, i.e. the paper's squared-error loss made a proper likelihood,
# so that :func:`~whobpyt.inference.laplace` can give a posterior.
PRIOR_MEANS = dict(A=3.25, a=100.0, B=22.0, b=50.0, g=400.0, g_f=10.0, g_b=10.0,
                   c1=135.0, c2=108.0, c3=33.75, c4=33.75)


def make_model():
    params = {name: Param(v, fit=True, constraint=Positive(), prior=LogNormal(np.log(v), 0.1))
              for name, v in PRIOR_MEANS.items()}
    params.update(lm=Param(lm, fit=True, prior=Normal(lm, 1.0)),
                  y0=np.zeros(n_chans), cy0=1.0, k=5.5, mu=2.5, std_in=6.0, ki=ki0[:, 0])
    return IsmailJansenRit(sc, dist, params=params, fit_gains=True, gain_init=0.05)


verb_model, noise_model = make_model(), make_model()

# %%
# The auditory input: 5000 for 40 ms from t = 0, to every region, weighted
# by ``ki`` (1 for the three Heschl's gyrus regions, 0 elsewhere) and the
# gain ``k``. Stimuli have shape ``(1, regions, samples, steps per sample)``.
stim = stimuli.pulse(verb_model, T, onset=onset, duration=40, amplitude=5000.0)

# %%
# Starting point. Simulate 8 trials at the starting values (``cy0 = 1``,
# ``y0 = 0``). Their pre-stimulus mean is the model's constant offset
# topography, which becomes ``y0`` (the recording is baseline-corrected);
# ``cy0`` starts at the size of the least-squares scale between the model's
# response and the data. The trial-to-trial variance of the model is tiny
# compared with its evoked response (printed below), so one noise
# realisation per optimisation step is enough (``n_noise=1``); the paper
# also used one.


def initialise(model, target):
    trials = Simulator(model).run(n_samples=T, stimulus=stim, warmup=1000, seed=1, batch=8,
                                  record=["eeg"])["eeg"]                    # (8, C, T)
    offset = trials[:, :, :onset].mean((0, 2))
    evoked = trials.mean(0) - offset[:, None]
    cy0 = abs(float((evoked * target).sum() / (evoked ** 2).sum()))
    model.params.add("cy0", Param(cy0, fit=True, constraint=Positive(),
                                  prior=LogNormal(np.log(cy0), 1.0)))
    model.params.add("y0", Param(cy0 * offset, fit=True, prior=Normal(0.0, 1.0)))
    noise_ratio = float(trials.var(0).mean() / (evoked ** 2).mean())
    print(f"cy0 = {cy0:.3g}; model trial variance / evoked power = {noise_ratio:.4f}")


initialise(verb_model, verb_meg)
initialise(noise_model, noise_meg)

# %%
# 5. Fit
# ------
# Adam with 100-sample windows (one step per window, five per epoch) and
# ``rewarmup`` so that every epoch starts from rest, as in :ref:`ex-tmseeg`.
# Learning rates: ``0.01`` (1% relative steps) for the positive scalars,
# ``0.05`` for the log-gain matrices (the paper's rate), ``0.1`` for the
# lead field (its entries are of order 1) and ``0.02`` for the offsets
# (in data units). The noise level ``sigma`` of the likelihood starts at
# the RMS of the data.
#
# Each model gets ``EPOCHS`` epochs; the paper ran 250 (of two 250-sample
# windows), :ref:`ex-ismail2026` runs 2.
EPOCHS = 50
WARMUP = 1000
LR = {"w_p2p": 0.05, "w_p2e": 0.05, "w_p2i": 0.05, "lm": 0.1, "y0": 0.02}


def fit_condition(model, target, label):
    objective = GaussianTimeSeries(sigma=float(np.sqrt((target ** 2).mean())))
    fitter = Fitter(model, objective, lr=0.01, n_noise=1, lr_overrides=LR)
    t0 = time.time()
    result = fitter.fit(target, stimulus=stim, epochs=EPOCHS, window=100, warmup=WARMUP,
                        rewarmup=300, seed=0, verbose=False)
    print(f"{label}: {time.time() - t0:.0f} s, sigma = "
          f"{float(objective.params['sigma'].value().detach()):.3f}")
    return objective, result


verb_obj, verb_fit = fit_condition(verb_model, verb_meg, "verb")
noise_obj, noise_fit = fit_condition(noise_model, noise_meg, "noise")

fig, axes = plt.subplots(1, 2, figsize=(9, 3))
for res, label in [(verb_fit, "verb"), (noise_fit, "noise")]:
    axes[0].plot(np.ravel(res.history["data_loss"]), label=label)
axes[0].set_xlabel("epoch")
axes[0].set_title("data term (neg. log-likelihood)")
axes[0].legend()
for name in ("g", "g_b", "c3", "c4", "cy0"):
    p = np.ravel(verb_fit.history["params"][name])
    axes[1].plot(p / p[0], label=name)
axes[1].set_xlabel("epoch")
axes[1].set_title("verb model: parameters relative to start")
axes[1].legend(fontsize=8)
plt.tight_layout()

# %%
# 6. Fitted vs empirical early evoked MEG
# ---------------------------------------
# Simulate each fitted model (8 noise realisations) and compare the average
# with the data from 0 to 400 ms, next to the fully trained models of the
# paper (their simulations ship with the data, as used in
# :ref:`ex-ismail2026`). ``r``: correlation over all channels and samples;
# ``r_gfp``: correlation of the global field power; ``R2``: fraction of the
# data's sum of squares explained.
sims = {}
for model, target, label in [(verb_model, verb_meg, "verb"), (noise_model, noise_meg, "noise")]:
    sims[label] = Simulator(model).run(n_samples=T, stimulus=stim, warmup=WARMUP, seed=1,
                                       batch=8, record=["eeg"])["eeg"]        # (8, C, T)
paper_sim = {"verb": np.load(os.path.join(output_dir, "sim_verb_sensor.npy"))[:, :T],
             "noise": np.load(os.path.join(output_dir, "sim_noise_sensor.npy"))[:, :T]}
post_stim = slice(onset, T)
for label, target in [("verb", verb_meg), ("noise", noise_meg)]:
    for who, x in [("paper fit (250 epochs)", paper_sim[label][None]),
                   (f"new API ({EPOCHS} epochs)", sims[label])]:
        s = evoked_fit_statistics(x, target, samples=post_stim)
        print(f"{label:>5}, {who:>22}: r = {s['r']:.2f}, r_gfp = {s['r_gfp']:.2f}, "
              f"R2 = {s['R2']:.2f}")

# %%
# Butterfly plots and topographies, as in :ref:`ex-ismail2026` (Fig. 1C of
# the paper), for the data and the new fits.
with open(os.path.join(output_dir, "info_nosubjinfo.pkl"), "rb") as f:
    info = pickle.load(f)
for label, target in [("Verb", verb_meg), ("Noise", noise_meg)]:
    mne.EvokedArray(target, info, tmin=-0.1).plot_joint(
        title=f"Empirical {label}", show=False, times=[0.07, 0.1, 0.1585])
    mne.EvokedArray(sims[label.lower()].mean(0), info, tmin=-0.1).plot_joint(
        title=f"Simulated {label} (new API)", show=False, times=[0.07, 0.1, 0.1585])

# %%
# 7. Laplace posterior
# --------------------
# A Gaussian posterior around the fitted verb model for the parameters that
# the paper's argument is about: the long-range gains onto pyramidal and
# inhibitory populations (``g``, ``g_b``) and the local inhibitory loop
# (``c3``, ``c4``), with the other parameters held at their fitted values.
# The i.i.d. Gaussian likelihood treats every channel and sample as
# independent, which they are not (no single-trial sensor data ship with
# this example to build a :class:`~whobpyt.inference.NoiseWhitener`), so
# these widths are too narrow; read them as relative precisions and look
# at the correlations. The Gaussian is centred on the Adam estimate
# (``refine=0``). Newton refinement (``refine=k``) is the recommended
# finish, but with the noise ensemble of one that this fit uses, the
# held-out check in :func:`~whobpyt.inference.laplace` rejected the refined
# mode here; a larger ``n_noise`` would be needed, at several times the cost.
t0 = time.time()
post = laplace(verb_model, verb_obj, verb_meg, window=100, stimulus=stim, warmup=WARMUP,
               names=["g", "g_b", "c3", "c4"], n_noise=1, refine=0)
print(f"laplace: {time.time() - t0:.0f} s")
for row in post.summary():
    print(f"{row['name']:>4}: {row['mean']:8.2f} +/- {row['std']:.3f}   "
          f"(prior mean {PRIOR_MEANS[row['name']]:.2f})")
print("posterior correlation:\n", post.correlation.numpy().round(2))

# %%
# 8. Beyond the fitted window: beta power in frontal regions
# ----------------------------------------------------------
# The models were fitted to -100..400 ms only. Simulate them for 1.3 s and
# look at the source activity ``P`` from 700 to 1200 ms, where the data show
# beta desynchronisation in the left frontal lobe and synchronisation in the
# right during verb generation. This late activity is driven by the model's
# noise (the evoked response has died away), so we average the power over
# 16 noise realisations, the same for both models (common random numbers).
#
# Beta power (13-30 Hz) is from :func:`whobpyt.analysis.psd` (Welch, one
# 500-sample Hann segment). Empirically it is computed per trial from the
# source-projected MEG (shipped with the data) and averaged over trials.
# Positive verb-minus-noise power is ERS, negative ERD. The laterality index
# follows the paper's summary figure,
# ``LI = ((ERD_L + ERS_R) - (ERD_R + ERS_L)) / (ERD_L + ERS_R + ERD_R + ERS_L)``,
# summing each term over the frontal regions of that hemisphere; +1 is fully
# left-lateralised.
frontal = np.array([2, 7, 10, 17, 18, 24, 25, 26, 28, 30, 31, 33, 37, 38, 42, 50, 56, 59,
                    61, 62, 65, 66, 68, 71, 77, 78, 83, 91, 92, 94, 96, 98, 99, 100, 101, 102,
                    103, 108, 110, 113, 117, 125, 126, 129, 132, 133, 135, 137, 140, 142, 150,
                    158, 161, 172, 178, 180, 182, 183]) - 1
right_frontal, left_frontal = frontal[frontal < 93], frontal[frontal > 93]
LONG_T = 1300                                        # -100..1200 ms
late = slice(800, 1300)                              # 700..1200 ms


def beta_power(x):
    """Mean 13-30 Hz power of ``x`` (..., 500 samples)."""
    _, p = psd(torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32), fs=1000.0,
               nperseg=500, fmin=13, fmax=30)
    return p.mean(-1).numpy()


def laterality(diff):
    """Laterality index from verb-minus-noise beta power per region, (..., N)."""
    erd, ers = np.clip(-diff, 0, None), np.clip(diff, 0, None)
    left_side = erd[..., left_frontal].sum(-1) + ers[..., right_frontal].sum(-1)
    right_side = erd[..., right_frontal].sum(-1) + ers[..., left_frontal].sum(-1)
    return (left_side - right_side) / (left_side + right_side)


def hemi_means(diff):
    return diff[..., left_frontal].mean(-1), diff[..., right_frontal].mean(-1)


# Empirical source data: (regions, trials, 2000 samples from -500 ms).
emp_beta = {c: beta_power(np.load(os.path.join(output_dir, f"emp_{c}_source.npy"))[:, :, 1200:1700])
            .mean(1) for c in ("verb", "noise")}
paper_src = {c: np.load(os.path.join(output_dir, f"sim_{c}_source.npy")) for c in ("verb", "noise")}
diffs = {"Data": emp_beta["verb"] - emp_beta["noise"],
         "Paper fit": beta_power(paper_src["verb"][:, late]) - beta_power(paper_src["noise"][:, late])}

# %%
# 9. Local and interhemispheric inhibition
# ----------------------------------------
# The paper's manipulations change the fitted models' local inhibitory
# coupling and their interhemispheric long-range coupling and re-simulate.
# We run a simple version in one batched simulation per model: the fitted
# model, local inhibition ``c4`` scaled by 0.8 and 1.2, and the
# interhemispheric gains onto inhibitory populations (``w_p2i`` for pairs
# of regions in opposite hemispheres) scaled by 0.5 and 2 (``w`` is a log
# gain, so we add ``log(scale)``). The same change is applied to the verb
# and the noise model. Parameter sets go along the batch dimension
# (``values``), each repeated for 16 noise realisations. The spread of the
# laterality index over bootstrap resamples of the realisations shows how
# much of a difference is simulation noise.
inter = torch.as_tensor(right[:, None] != right[None, :])
variants = [("fitted", 1.0, 1.0), ("local inh. x0.8", 0.8, 1.0), ("local inh. x1.2", 1.2, 1.0),
            ("interhem. inh. x0.5", 1.0, 0.5), ("interhem. inh. x2", 1.0, 2.0)]
N_REP = 16
long_stim = stimuli.pulse(verb_model, LONG_T, onset=onset, duration=40, amplitude=5000.0)
sim_beta = {}
t0 = time.time()
for model, cond in [(verb_model, "verb"), (noise_model, "noise")]:
    with torch.no_grad():
        c4 = model.params["c4"].value().detach()
        w_p2i = model.params["w_p2i"].value().detach()
        c4_b = torch.stack([c4 * s for _, s, _ in variants])
        w_b = torch.stack([w_p2i + float(np.log(s)) * inter for _, _, s in variants])
    values = {"c4": c4_b, "w_p2i": w_b}
    for name in ("w_p2p", "w_p2e"):  # all three gain matrices must have the same batch size
        values[name] = model.params[name].value().detach().expand(len(variants), -1, -1)
    values = {k: v.repeat_interleave(N_REP, 0) for k, v in values.items()}
    src = Simulator(model).run(n_samples=LONG_T, stimulus=long_stim, warmup=WARMUP, seed=2,
                               values=values, record=["P"])["P"]          # (5 * 16, N, T)
    sim_beta[cond] = beta_power(src[..., late]).reshape(len(variants), N_REP, n_nodes)
print(f"1.3 s simulations: {time.time() - t0:.0f} s")
rep_diff = sim_beta["verb"] - sim_beta["noise"]               # (variants, realisations, N)
sim_diff = rep_diff.mean(1)                                    # (variants, N)
diffs["New-API fit"] = sim_diff[0]
boot = np.random.default_rng(0).integers(0, N_REP, (500, N_REP))
li_sd = laterality(rep_diff[:, boot].mean(2)).std(1)           # bootstrap s.d. per variant

# %%
# Fig. 1D of the paper for this subject: verb-minus-noise beta power in left
# and right frontal regions, for the data, the paper's fully trained models,
# and the short new-API fits. Units differ between data (source-projected
# MEG) and models (``P``), so each panel has its own axis; what matters is
# the sign pattern and the laterality index.
fig, axes = plt.subplots(1, 3, figsize=(8, 3))
for ax, (label, diff) in zip(axes, diffs.items()):
    left_mean, right_mean = hemi_means(diff)
    ax.bar([0, 1], [left_mean, right_mean], color=["#6a9ef9", "#e97773"])
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Left\nfrontal", "Right\nfrontal"])
    ax.set_title(f"{label}\nLI = {laterality(diff):.2f}", fontsize=10)
axes[0].set_ylabel("verb - noise beta power")
plt.tight_layout()
for label, diff in diffs.items():
    left_mean, right_mean = hemi_means(diff)
    print(f"{label:>12}: left {left_mean:+.3g}, right {right_mean:+.3g}, LI = {laterality(diff):+.2f}")

# %%
# The predicted laterality under the inhibition manipulations (error bars:
# bootstrap s.d. over the noise realisations):
li = laterality(sim_diff)
plt.figure(figsize=(6, 3))
plt.barh(np.arange(len(variants)), li, xerr=li_sd, color=["k"] + ["C0"] * 2 + ["C3"] * 2)
plt.yticks(np.arange(len(variants)), [v[0] for v in variants])
plt.axvline(0, color="k", lw=1)
plt.xlabel("laterality index (+1 = left)")
plt.title("Predicted laterality after manipulating inhibition")
plt.gca().invert_yaxis()
plt.tight_layout()
for (name, _, _), value, sd in zip(variants, li, li_sd):
    print(f"{name:>20}: LI = {value:+.2f} +/- {sd:.2f}")

# %%
# Results
# -------
# The numbers printed above are from this run (they are deterministic for a
# given PyTorch build; the values quoted here are from a 4-thread CPU run).
#
# * **Same model.** The archived ``RNNJANSEN`` and ``IsmailJansenRit``
#   agree to about 1e-6 of the signal range in every population and in the
#   MEG output, with matched noise. The plain
#   :class:`~whobpyt.models.JansenRit` differs only in the MEG output,
#   through its L2 lead-field normalisation.
# * **Early evoked MEG.** After 50 epochs the new-API fits are about as good
#   as the paper's 250-epoch fits: verb r = 0.80 and R^2 = 0.63 (paper 0.77
#   and 0.57), noise r = 0.70 and R^2 = 0.48 (paper 0.74 and 0.53), over
#   0-400 ms.
# * **Posterior.** The fitted ``g``, ``g_b`` and ``c4`` are well away from
#   their prior means (with about 136,000 data points the i.i.d. likelihood
#   overrides 10% priors). ``c3`` and ``c4`` are strongly anti-correlated
#   (about -0.9): the data constrain the local inhibitory loop, not the
#   two couplings separately. The widths are far too small to be taken at
#   face value (see section 7).
# * **Beta laterality: not reproduced.** The beta analysis code reproduces
#   the original example's numbers for the data (left -4.3e-8, right
#   +3.2e-7, LI = +0.49) and for the paper's simulations (left -2.2e-8,
#   right +2.6e-8, LI = +0.16): left ERD and right ERS. The new-API fits
#   predict lower beta power for verb than for noise trials in *both*
#   hemispheres, more on the right (LI about -0.3, bootstrap s.d. 0.02, so
#   this is not simulation noise). Fitting the early evoked response equally
#   well does not fix the late, noise-driven beta dynamics: the 50-epoch fit
#   and the paper's 250-epoch fit (whose LI comes from a single noise
#   realisation) end in different places of a large parameter space, and
#   this one does not generalise to the beta window. Generalisation should
#   be checked, not assumed, for any shorter or differently regularised fit.
# * **Inhibition manipulations.** In these fits, lowering local inhibition
#   (``c4`` x 0.8) moves the index towards the left (from about -0.32 to
#   -0.23), the direction of the paper's developmental argument, while
#   halving or doubling the interhemispheric gains onto inhibitory
#   populations changes it by less than two bootstrap s.d. Since the
#   baseline laterality is wrong for this subject, these are illustrations
#   of how to run the paper's manipulations with batched ``values``, not a
#   replication of its group-level findings.
#
# For the published results use :ref:`ex-ismail2026`. A full current-API
# refit would run more epochs (or several starts) and check the late beta
# prediction for each subject.
print(f"total run time: {time.time() - t_start:.0f} s")
plt.show()

# %%
# References
# ----------
# Ismail M.M., Momi D., Wang Z., Bastiaens S.P., Oveisi M.P., Greiner H.M.,
# Mabbott D.J., Griffiths J.D., Kadis D.S. (2026). "Developmental
# disinhibition gates language lateralization in childhood." Nature
# Communications. https://doi.org/10.1038/s41467-026-71918-7
