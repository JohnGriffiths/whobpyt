"""
.. _ex-tmseeg:

========================================================
Modelling TMS-EEG evoked responses
========================================================

This example fits a whole-brain Jansen-Rit model to an empirical
TMS-evoked potential (TEP), following Momi et al. (2023). It uses the
current WhoBPyT API (``whobpyt.core``, ``models``, ``simulate``,
``inference``):

1. load single-trial TMS-EEG epochs and average them into a TEP,
2. build a 200-region Jansen-Rit network (Schaefer-200 connectome, the
   subject's lead field and the TMS stimulation weights),
3. estimate a noise model for the likelihood from the single trials
   (:meth:`~whobpyt.inference.NoiseWhitener.from_trials`),
4. fit a small set of parameters by MAP estimation (:class:`~whobpyt.inference.Fitter`)
   and get a Gaussian posterior with :func:`~whobpyt.inference.laplace`,
5. compare the fitted and empirical evoked responses and topographies with MNE.

The fit here is a **short demonstration** so that the documentation build
runs it in a few minutes on one CPU. See the end of the page for the
settings of a full fit.
"""

# %%
# Imports
# -------
import os
import time
import warnings

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch

from whobpyt.analysis import evoked_fit_statistics
from whobpyt.core import LogNormal, Normal, Param, Positive
from whobpyt.datasets.fetchers import fetch_egtmseeg
from whobpyt.inference import Fitter, GaussianTimeSeries, NoiseWhitener, laplace
from whobpyt.models import JansenRit
from whobpyt.simulate import Simulator, stimuli

warnings.filterwarnings("ignore", category=RuntimeWarning, module="mne")
torch.manual_seed(0)
t_start = time.time()

# %%
# Empirical data
# --------------
# One subject's TMS-EEG recording: 100 epochs, 60 channels, 1 kHz,
# average-referenced and baseline-corrected. We keep -100..300 ms around the
# pulse (400 samples; the pulse is at sample 100) and rescale so that the
# largest value of the trial average is 4, as in earlier versions of this
# tutorial. The **same** factor is applied to the single trials, which are
# only used for the noise model.
data_dir = fetch_egtmseeg()
epochs = mne.read_epochs(os.path.join(data_dir, "Subject_1_low_voltage.fif"), verbose=False)
epochs.crop(-0.1, 0.3, include_tmax=False)
trials = epochs.get_data()                        # (100, 60, 400)
scale = 4.0 / np.abs(trials.mean(0)).max()
trials = trials * scale
tep = trials.mean(0)                              # (60, 400): the fitting target
n_trials, n_chans, T = trials.shape
onset = int(np.argmin(np.abs(epochs.times)))      # sample of the TMS pulse (t = 0)
print(f"{n_trials} trials, {n_chans} channels, {T} samples; pulse at sample {onset}")

# %%
# Anatomy: connectome, distances, lead field and stimulation site
# ----------------------------------------------------------------
# Structural connectivity: log-transformed streamline counts, normalised.
# Conduction delays come from the Euclidean distance between region centroids
# (mm) divided by ``mu`` (mm per output sample). The lead field maps the 200
# regions to the 60 electrodes; the model normalises its rows and
# average-references it, so its overall scale does not matter (the amplitude
# is set by ``cy0``). ``stim_weights`` says how strongly the TMS pulse drives
# each region (from an E-field model of the coil position).
sc = pd.read_csv(os.path.join(data_dir, "Schaefer2018_200Parcels_7Networks_count.csv"),
                 header=None, sep=" ").values.astype(float)
sc = np.log1p(sc) / np.linalg.norm(np.log1p(sc))
atlas = pd.read_csv(os.path.join(
    data_dir, "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.txt"))
xyz = atlas[["R", "A", "S"]].to_numpy(float)
dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
lead_field = np.load(os.path.join(data_dir, "Subject_1_low_voltage_lf.npy"))   # (60, 200)
stim_weights = np.load(os.path.join(data_dir, "stim_weights.npy")).ravel()     # (200,)
print("stimulated regions:", list(atlas["ROI Name"][stim_weights > 0]))

# %%
# Noise model from the single trials
# ----------------------------------
# The residual between model and TEP is not white: it is ongoing EEG, strongly
# correlated in time and across channels. :class:`~whobpyt.inference.NoiseWhitener`
# learns a linear map that whitens it (projection onto the non-null noise
# components, an AR(10) filter per component, a time-varying scale and spatial
# whitening). ``from_trials`` takes the single trials, ``(n_trials, C, T)``,
# and subtracts their mean itself, so the noise reference is the trial-to-trial
# variability. The Gaussian likelihood on whitened residuals is then a proper
# likelihood with the data's noise correlations. Whitened single-trial noise
# has unit variance, so for an average of 100 trials the fitted ``sigma``
# would be about 0.1 if the model fitted to within the noise; a larger value
# measures model misfit.
whitener = NoiseWhitener.from_trials(trials, order=10)
print("noise components kept:", whitener.project.shape[0], "of", n_chans)
objective = GaussianTimeSeries(sigma=1.0, whiten=whitener)

# %%
# Model and parameters
# --------------------
# Fixed parameters keep the values of the original study (Momi et al., 2023):
# feedforward/feedback gains ``g_f = g_b = 10``, input noise ``std_in = 10``,
# ``mu = 1.5`` and stimulus gain ``k = 5``. We fit a small set that the TEP can
# identify:
#
# * ``a``, ``b``: excitatory and inhibitory synaptic rate constants. They set
#   the time course (latencies and widths) of the local response.
# * ``g``: global coupling. It controls how much of the response is carried
#   to and back from the rest of the network, i.e. the later TEP components.
# * ``cy0``: EEG scale. The data are in rescaled, arbitrary units, so the
#   amplitude must be fitted; its prior is very wide and it is initialised
#   from the data below.
# * ``y0``: one offset per channel. The model's resting state projects
#   through the lead field to a constant topography, whereas the recording is
#   baseline-corrected; these 60 nuisance offsets absorb it. (They are
#   initialised from a simulation below and left out of the Laplace
#   posterior, which by default only includes parameters with at most 50
#   elements.)
#
# The original tutorial also fitted ``g_f``, ``g_b``, ``c1``-``c4``, the noise
# level, ``mu``, the whole 60 x 200 lead field and the 200 x 200 connection
# gains. With one TEP many of these trade off against each other (e.g.
# ``c1``-``c4`` with ``a``/``b`` and ``g``, the lead field and gains with
# everything), so their posterior would be mostly prior; a small set gives
# interpretable estimates and posterior widths (at a cost in fit quality, see
# the end of the page). All four are positive, with log-normal priors: ``a``
# and ``b`` centred on the standard Jansen-Rit values, ``g`` on 100 (as in
# the WhoBPyT benchmarks), and a very wide one on ``cy0``.
fitted = dict(
    a=Param(100.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(100.0), 0.2)),
    b=Param(50.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(50.0), 0.2)),
    g=Param(100.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(100.0), 0.5)),
    cy0=Param(1.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(1.0), 2.0)),
)
fixed = dict(g_f=10.0, g_b=10.0, std_in=10.0, mu=1.5, k=5.0, ki=stim_weights,
             y0=np.zeros(n_chans))
model = JansenRit(sc, dist, lead_field, params={**fixed, **fitted})

# %%
# The TMS pulse
# -------------
# A 10 ms rectangular input at t = 0, weighted per region by ``ki``
# (``stim_weights``). Stimuli have shape ``(1, regions, samples, steps per sample)``.
stim = stimuli.pulse(model, T, onset=onset, duration=10, amplitude=1000.0)

# %%
# Starting point
# --------------
# Simulate an ensemble of trials at the starting values (with ``cy0 = 1``,
# ``y0 = 0``) and use it to initialise the two nuisance parameters:
#
# * the average over the pre-stimulus baseline is the model's constant
#   offset topography; since the output is ``cy0 * (lead field @ (E - I)) - y0``,
#   setting ``y0`` to it (times ``cy0``) baseline-corrects the model;
# * ``cy0`` starts at the least-squares scale between the baseline-corrected
#   model response and the TEP.
#
# Both stay fitted; ``y0`` gets a weak prior. Starting the amplitude this way
# saves many epochs: at ``lr=0.01`` a parameter moves about 1 % per step.
WARMUP = 1000
sim = Simulator(model)
start_trials = sim.run(n_samples=T, stimulus=stim, warmup=WARMUP, seed=1, batch=8,
                       values={"cy0": torch.ones(1)})["eeg"]          # (8, C, T)
offset = start_trials.mean(0)[:, :onset].mean(1)
start_trials = start_trials - offset[:, None]
start = start_trials.mean(0)
cy0_init = float((start * tep).sum() / (start * start).sum())
model.params["cy0"].set_value(cy0_init)
model.params.add("y0", Param(cy0_init * offset, fit=True, prior=Normal(0.0, 10.0)))
start_trials = cy0_init * start_trials  # what the model now predicts before fitting
start = start_trials.mean(0)
print(f"initial cy0 = {cy0_init:.2f}")

# %%
# The likelihood's noise level ``sigma`` is fitted too; start it at the RMS of
# the whitened residual of the starting model, so it does not have to travel
# far either.
with torch.no_grad():
    res0 = whitener(torch.as_tensor(tep - start, dtype=torch.float32), t0=0)
objective.params["sigma"].set_value(float(res0.pow(2).mean().sqrt()))
print(f"initial sigma = {float(objective.params['sigma'].value().detach()):.2f}")


def gfp(x):
    """Global field power: s.d. across channels at each sample."""
    return x.std(-2)


times_ms = epochs.times * 1000
plt.figure(figsize=(7, 3))
plt.plot(times_ms, gfp(tep), "k", label="empirical TEP")
plt.plot(times_ms, gfp(start), "C1", label="model, starting values")
plt.xlabel("time (ms)")
plt.ylabel("GFP (scaled units)")
plt.legend()
plt.title("Before fitting")
plt.tight_layout()

# %%
# Fit (MAP)
# ---------
# The recipe from the fitting benchmarks (``AGENTS.md``): Adam with
# ``lr=0.01`` (1 % relative steps for log-scaled parameters), an ensemble of
# 8 noise realisations per step (the objective compares the ensemble mean
# with the TEP and removes the bias the model noise adds), 100-sample windows,
# and ``rewarmup`` so every epoch starts from rest. The offsets ``y0`` are in
# data units, so they get their own step size.
#
# One epoch is 4 windows (400 samples). With 200 regions each window costs a
# few seconds on one CPU; we run 20 epochs to keep the build short.
EPOCHS = 20
fitter = Fitter(model, objective, lr=0.01, n_noise=8, lr_overrides={"y0": 0.02})
t0 = time.time()
fit = fitter.fit(tep, stimulus=stim, epochs=EPOCHS, window=100, warmup=WARMUP,
                 rewarmup=400, seed=0)
print(f"fit: {time.time() - t0:.0f} s")
print({k: round(float(model.params[k].value().detach()), 2) for k in fitted},
      "sigma =", round(float(objective.params["sigma"].value().detach()), 3))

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
plt.tight_layout()

# %%
# Laplace posterior
# -----------------
# ``laplace`` first takes damped Newton steps to the exact mode (``refine``)
# with a fixed noise ensemble, then approximates the posterior by a Gaussian
# from the Gauss-Newton curvature. ``apply=True`` writes the refined mode back
# into the model. Only the scalar parameters are included; the offsets and
# ``sigma`` are held at their fitted values.
t0 = time.time()
post = laplace(model, objective, tep, window=100, stimulus=stim, warmup=WARMUP,
               n_noise=16, refine=2, apply=True)
print(f"laplace: {time.time() - t0:.0f} s; refinement rejected:",
      post.info["refine_rejected"])
for row in post.summary():
    print(f"{row['name']:>4}: {row['mean']:8.2f} +/- {row['std']:.2f}   "
          f"(95% {row['q2.5']:.2f} .. {row['q97.5']:.2f})")
print("posterior correlation:\n", post.correlation.numpy().round(2))

# %%
# Fitted vs empirical response
# ----------------------------
# Simulate the fitted model (an ensemble of 16 trials) and compare its
# average with the TEP over 0-300 ms: correlation over all channels and
# samples, median per-channel correlation, correlation of the global field
# power, and the fraction of the TEP's sum of squares explained (R^2; it can
# be negative). The last number is R^2 in the whitened space the likelihood
# works in. There, slow fluctuations that the ongoing EEG also produces
# count for little, and fast, reproducible deflections for a lot. Like the
# objective, it removes the contribution of the model's own noise in the
# ensemble average (which whitening amplifies).
fitted_trials = sim.run(n_samples=T, stimulus=stim, warmup=WARMUP, seed=2, batch=16)["eeg"]
fitted_tep = fitted_trials.mean(0)
post_stim = slice(onset, T)


def fit_stats(trials_sim):
    s = evoked_fit_statistics(trials_sim, tep, whitener=whitener, samples=post_stim)
    return {k: s[k] for k in ("r", "r_channel", "r_gfp", "R2", "R2_whitened")}


for label, x in [("starting values", start_trials), ("fitted", fitted_trials)]:
    print(f"{label:>15}: " + ", ".join(f"{k} = {v:.2f}" for k, v in fit_stats(x).items()))

plt.figure(figsize=(7, 3))
plt.plot(times_ms, gfp(tep), "k", label="empirical")
plt.plot(times_ms, gfp(fitted_tep), "C0", label="fitted model")
plt.plot(times_ms, gfp(start), "C1", lw=0.8, alpha=0.6, label="starting values")
plt.xlabel("time (ms)")
plt.ylabel("GFP (scaled units)")
plt.legend()
plt.title("Global field power")
plt.tight_layout()

# %%
# Butterfly plots and topographies with MNE, at the peaks of the empirical
# TEP. Top: empirical; bottom: fitted model (same units).
evoked = epochs.average()
evoked.data = tep.copy()
simulated = evoked.copy()
simulated.data = fitted_tep.copy()
peaks = [evoked.get_peak(ch_type="eeg", tmin=lo, tmax=hi)[1]
         for lo, hi in [(0.01, 0.02), (0.03, 0.05), (0.07, 0.15), (0.15, 0.20)]]
ts_args = dict(xlim=[-0.1, 0.3], units=dict(eeg="scaled units"), scalings=dict(eeg=1))
topomap_args = dict(scalings=dict(eeg=1), units="a.u.")
evoked.plot_joint(times=peaks, ts_args=ts_args, topomap_args=topomap_args,
                  title="Empirical TEP")
simulated.plot_joint(times=peaks, ts_args=ts_args, topomap_args=topomap_args,
                     title="Fitted model")

# %%
# Results
# -------
# The printed numbers above are the result of this run. Read them
# critically: this four-parameter model does **not** reproduce this TEP well.
#
# * The model's response is a damped oscillation at 40-100 ms with the
#   topography of the stimulated left sensorimotor regions. The recorded TEP
#   also has a sharp early (< 20 ms) part and a sustained 100-200 ms component
#   with different topographies. Correlations with the data are low (about
#   0.2 over all channels and samples, about 0.6 for the global field power),
#   and the model explains only a few percent of the TEP's sum of squares.
# * Because the shape does not match, the likelihood prefers a *smaller*
#   amplitude than the least-squares start: ``cy0`` shrinks during fitting.
#   The whitened R^2 below zero says the same: in the noise-weighted metric
#   the fitted response is still slightly worse than predicting no response.
# * The fitted ``sigma`` (about 0.3) is three times the 0.1 expected if the
#   model were exact for an average of 100 trials: the residual is model
#   misfit, not EEG noise. Fitting ``sigma`` widens the posterior
#   accordingly, but the Laplace widths remain conditional on this model (and
#   on ``y0`` and ``sigma``, which are held fixed).
# * The Newton refinement in ``laplace`` moves the estimates by several
#   posterior s.d.: after 20 epochs Adam has not converged. A full fit uses the
#   same code with ``EPOCHS = 40``-``50``, ``laplace(..., n_noise=128,
#   refine=5)``, and possibly ``n_starts > 1``; that takes roughly an hour on
#   one CPU.
#
# Better fits need a richer model of the spatial pattern. The earlier version
# of this tutorial (and Momi et al., 2023) also fitted the three 200 x 200
# connection-gain matrices (``JansenRit(..., fit_gains=True)``) and the
# 60 x 200 lead field, about 130,000 parameters. That fit, shipped with the
# dataset, correlates about 0.4 with this TEP, but with that many free
# parameters the scalar estimates are no longer well identified.
print(f"total run time: {time.time() - t_start:.0f} s")
plt.show()

# %%
# References
# ----------
# Momi, D., Wang, Z., Griffiths, J.D. (2023). "TMS-evoked responses are driven
# by recurrent large-scale network dynamics." eLife, 10.7554/eLife.83232.
# https://doi.org/10.7554/eLife.83232
