"""
.. _ex-getting-started:

========================================================
Getting started: simulate and fit a whole-brain model
========================================================

This tutorial walks through the core WhoBPyT workflow on a small toy network,
so it runs in a few minutes on a laptop CPU and needs no data downloads.

The purpose is to show the mechanics of simulation and gradient-based fitting
in a quick demo. The random anatomy, low-noise dynamics, and synthetic
target are deliberately simplified: this is not a neurobiologically realistic
example, nor evidence that a fitted model explains real brain responses.

You will:

1. build a toy connectome (structural connectivity, distances, and a lead field),
2. define Jansen-Rit neural mass model parameters, including which ones are
   learnable and their priors,
3. simulate a stimulus-evoked EEG response, and
4. fit a model to that EEG response using gradient descent, then estimate
   the uncertainty of the fitted parameters.

The same steps, applied to real TMS-EEG data, are shown in
:ref:`ex-tmseeg` and in the paper replications in the
:ref:`examples gallery <examples-gallery>`.
For real anatomy but still synthetic fitting targets, continue with
:ref:`ex-getting-started-connectome`, which explores alternative stimulation
sites and evoked-response propagation on the Momi 2023 connectome.
A shorter tour of the same API, including parameter sweeps and variational
inference, is in :ref:`ex-api-tour`.
"""

# %%
# Imports
# -------
#
# The pieces you need from WhoBPyT are:
#
# * :class:`~whobpyt.core.Param` for declaring a model parameter, with a
#   :class:`~whobpyt.core.Positive` constraint and a
#   :class:`~whobpyt.core.LogNormal` prior for the ones we fit,
# * :class:`~whobpyt.models.JansenRit`, the connectome-based Jansen-Rit
#   model with an EEG lead-field observer,
# * :class:`~whobpyt.simulate.Simulator` and
#   :mod:`whobpyt.simulate.stimuli` for running the model forward,
# * from :mod:`whobpyt.inference`: the likelihood
#   :class:`~whobpyt.inference.GaussianTimeSeries` with a
#   :class:`~whobpyt.inference.NoiseWhitener` noise model, the
#   :class:`~whobpyt.inference.Fitter` that runs gradient descent, and
#   :func:`~whobpyt.inference.laplace` for a Gaussian posterior.

import numpy as np
import torch
import matplotlib.pyplot as plt

from whobpyt.core import LogNormal, Param, Positive
from whobpyt.inference import Fitter, GaussianTimeSeries, NoiseWhitener, laplace
from whobpyt.models import JansenRit
from whobpyt.simulate import Simulator, stimuli

# Make the tutorial reproducible
rng = np.random.default_rng(42)
torch.manual_seed(42)

# sphinx_gallery_thumbnail_number = 2

# %%
# 1. Build a toy connectome
# -------------------------
#
# A whole-brain model needs:
#
# * a **structural connectivity** (SC) matrix, which sets the connection
#   strength between brain regions (nodes),
# * a **distance** matrix, which sets the conduction delays between regions,
# * a **lead field** matrix, which maps region (source) activity onto
#   EEG channels.
#
# In real analyses these come from diffusion MRI tractography, a brain
# parcellation, and an EEG head model. Here we make random ones.
# (:func:`whobpyt.io.toy_network` makes a similar random network in one line.)

n_nodes = 20      # number of brain regions
n_chans = 16      # number of EEG channels

# Random region coordinates (mm) -> Euclidean distance matrix
coords = rng.uniform(-60, 60, size=(n_nodes, 3))
dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

# Sparse, symmetric, log-scaled and normalized SC matrix
sc = rng.random((n_nodes, n_nodes)) * (rng.random((n_nodes, n_nodes)) < 0.3)
sc = (sc + sc.T) / 2
np.fill_diagonal(sc, 0)
sc = np.log1p(sc) / np.linalg.norm(np.log1p(sc))

# Random lead field (channels x regions)
lm = rng.normal(0, 0.1, size=(n_chans, n_nodes))

fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, mat, title in zip(axs, [sc, dist, lm],
                          ['Structural connectivity', 'Distance (mm)',
                           'Lead field']):
    im = ax.imshow(mat, cmap='viridis')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
axs[0].set_xlabel('Region'); axs[0].set_ylabel('Region')
axs[1].set_xlabel('Region')
axs[2].set_xlabel('Region'); axs[2].set_ylabel('Channel')
fig.tight_layout()

# %%
# 2. Define the model parameters
# ------------------------------
#
# :class:`~whobpyt.models.JansenRit` takes its parameters as a dictionary.
# Any parameter you do not mention keeps its default value
# (``whobpyt.models.jansen_rit.DEFAULTS``, the classic Jansen & Rit values).
#
# * A plain number, e.g. ``A=3.25``, is a **fixed** parameter.
# * ``Param(value, fit=True, ...)`` is a **learnable** parameter. ``value``
#   is where fitting starts.
# * ``constraint=Positive()`` keeps it positive: the optimiser works on the
#   log of the value (the *raw* parameter), so a learning rate of 0.01 is a
#   1% step whatever the parameter's scale.
# * ``prior=LogNormal(log(m), s)`` is the prior: the log of the value is
#   normal with mean ``log(m)`` and s.d. ``s``, i.e. a median of ``m`` and
#   a relative spread of about ``s`` (0.2 = 20%).
#
# ``ki`` sets which regions receive the external stimulus; here only
# region 0 is stimulated. We use moderate coupling ``g`` and low input
# noise ``std_in`` so the network returns to its resting state after a
# brief perturbation. Only three parameters are fitted: the excitatory and
# inhibitory synaptic rate constants ``a`` and ``b`` and the global
# coupling ``g``. Anatomy and observation scaling stay fixed, making this
# small inverse problem easier to interpret.
#
# The "true" values that generate the synthetic data are deliberately away
# from the prior medians (100, 50 and 100), so that the fit has to move the
# parameters away from where the prior puts them.

ki0 = np.zeros(n_nodes)
ki0[0] = 1

fixed = dict(A=3.25, B=22.0, g_f=10.0, g_b=10.0, std_in=1.0,
             y0=0.0, mu=1.5, k=5.0, cy0=50.0, ki=ki0)
true_values = dict(a=110.0, b=45.0, g=125.0)
prior_median = dict(a=100.0, b=50.0, g=100.0)
prior_sd = dict(a=20.0, b=10.0, g=20.0)   # as in the legacy version of this tutorial


def make_model(fit=False):
    """Model with the known generating values, or a model with learnable a, b, g."""
    if not fit:
        return JansenRit(sc, dist, lm, params={**fixed, **true_values})
    learnable = {
        name: Param(prior_median[name], fit=True, constraint=Positive(),
                    prior=LogNormal(np.log(prior_median[name]),
                                    prior_sd[name] / prior_median[name]))
        for name in true_values
    }
    return JansenRit(sc, dist, lm, params={**fixed, **learnable})


# %%
# 3. Create the model and simulate an evoked response
# ---------------------------------------------------
#
# The model integrates the neural mass equations with a step of
# ``dt = 0.1`` ms and outputs EEG every ``sample_period = 1`` ms (the
# defaults). A :class:`~whobpyt.simulate.Simulator` runs it forward.
#
# Stimuli have shape ``(1, regions, samples, integration steps per
# sample)``; :func:`~whobpyt.simulate.stimuli.pulse` builds a rectangular
# pulse, weighted per region by ``ki``. We deliver a 5 ms pulse after a
# 100 ms prestimulus baseline. Unlike the sustained drive used in some
# fitting examples, this short input lets us see the network's response
# *after* the pulse has ended.

n_samples = 600           # 100 ms baseline and 500 ms after stimulus onset
stim_onset = 100
pulse_samples = 5
n_trials = 8
settle = 2000             # samples (2 s) simulated and discarded before each run
tr = 0.001
times_ms = (np.arange(n_samples) - stim_onset) * tr * 1000

ref_model = make_model()
stim = stimuli.pulse(ref_model, n_samples, onset=stim_onset,
                     duration=pulse_samples, amplitude=100.0)


def simulate_trials(model, num_trials=n_trials, seed=0):
    """Settle the model, then simulate ``num_trials`` epochs with independent noise.

    The batch dimension runs the trials in parallel: ``batch=num_trials``
    gives every trial its own initial condition and noise realisation.
    Returns arrays of shape (trials, channels or regions, samples).
    """
    res = Simulator(model).run(n_samples=n_samples, stimulus=stim, warmup=settle,
                               batch=num_trials, seed=seed, record=['eeg', 'E', 'I'])
    return {name: res[name] for name in res.keys()}


def baseline_correct(data):
    """Subtract each channel's (or region's) prestimulus mean."""
    return data - data[..., :stim_onset].mean(axis=-1, keepdims=True)


def mark_stimulus(ax):
    ax.axhline(0, color='0.8', lw=0.7)
    ax.axvspan(0, pulse_samples * tr * 1000, color='0.5', alpha=0.2)
    ax.axvline(0, color='0.3', lw=0.8, ls='--')
    ax.set_xlim(times_ms[0], times_ms[-1])
    ax.set_xlabel('Time from stimulus (ms)')


target_trials = simulate_trials(ref_model, seed=0)
eeg_target = target_trials['eeg'].mean(axis=0)
evoked = baseline_correct(eeg_target)
gfp = np.sqrt(np.mean(evoked ** 2, axis=0))
peak_sample = stim_onset + np.argmax(gfp[stim_onset:])
peak_channel = np.argmax(np.abs(evoked[:, peak_sample]))
channel_colors = plt.cm.coolwarm(np.linspace(0.05, 0.95, n_chans))

# %%
# An evoked response is the **trial average**, not an arbitrary single noisy
# trajectory. Each trial starts with two seconds of settling, and we average
# eight trials with independent input noise. Baseline correction is applied
# for display only; fitting below uses the uncorrected model output.
#
# The right panel shows global field power (GFP): the root-mean-square
# voltage across the average-referenced channels. This avoids cancellation
# between positive and negative sensors. There is no temporal filtering or
# hand-crafted response template here: the waveform comes from the model.
# With a random toy connectome and lead field, these are illustrative
# dynamics, not predictions of specific human TMS-EEG components.

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for channel, color in enumerate(channel_colors):
    axs[0].plot(times_ms, evoked[channel], color=color, lw=1, alpha=0.8)
axs[0].set(title=f'Evoked EEG ({n_trials}-trial average)', ylabel='EEG (a.u.)')
single_trials = baseline_correct(target_trials['eeg'])
for trial in single_trials:
    axs[1].plot(times_ms, trial[peak_channel], color='0.7', lw=0.6, alpha=0.4)
axs[1].plot(times_ms, evoked[peak_channel], color='tab:blue', lw=2,
            label=f'Channel {peak_channel}: average')
axs[1].plot(times_ms, gfp, color='black', lw=1.5, label='Global field power')
axs[1].set(title='Single trials and stimulus-locked response', ylabel='EEG (a.u.)')
axs[1].legend(loc='upper right', fontsize=8)
for ax in axs:
    mark_stimulus(ax)
fig.tight_layout()

# %%
# The EEG is a projection of ``E - I``, the net postsynaptic potential
# entering the pyramidal population, not the state variable ``P`` itself.
# Plotting this source signal connects the sensor response to local and
# network activity. Only the red region receives direct stimulation;
# responses elsewhere arise through the connectome.

source_evoked = baseline_correct(
    (target_trials['E'] - target_trials['I']).mean(axis=0))
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(times_ms, source_evoked[1:].T, lw=1, color='tab:blue', alpha=0.4)
ax.plot(times_ms, source_evoked[0], lw=2, color='tab:red', label='Stimulated region')
ax.set(ylabel='Change in E - I (mV)', title='Source response: local drive and network propagation')
mark_stimulus(ax)
ax.legend(loc='upper right')
fig.tight_layout()

# %%
# 4. Fit a model to the EEG
# -------------------------
#
# Now treat the simulated EEG as if it were an empirical recording and fit a
# **new** model to it. Its parameters ``a``, ``b`` and ``g`` start at the
# prior medians, away from the generating values. We keep the initial
# prediction so that improvement is visible, rather than only showing a
# target and a final prediction.
#
# The fit follows the recipe that worked best in the parameter-recovery
# benchmarks (``benchmarks/`` in the repository):
#
# * **Likelihood.** :class:`~whobpyt.inference.GaussianTimeSeries` is a
#   Gaussian likelihood of the target given the simulated response. The
#   target is an average of only eight noisy trials, so its residual noise
#   is correlated over time and across channels.
#   :meth:`NoiseWhitener.from_model <whobpyt.inference.NoiseWhitener.from_model>`
#   estimates that noise structure from 64 simulated trials of the starting
#   model, and the likelihood whitens residuals with it. This is what makes
#   the posterior widths below meaningful. With real data, estimate it from
#   the single trials instead (``NoiseWhitener.from_trials``).
# * **Noise ensemble.** With ``n_noise=8``, every parameter update simulates
#   eight noise realisations and compares their mean with the target, as the
#   target is itself an average. Without this, fits drift toward parameters
#   that suppress the noise.
# * **Windows.** :meth:`Fitter.fit <whobpyt.inference.Fitter.fit>` runs the
#   model window by window (``window=100`` samples), compares each simulated
#   window with the matching part of the target, and updates the learnable
#   parameters by back-propagating through time. Each epoch first re-settles
#   the model at rest (``rewarmup``) so that every pass sees the stimulus from
#   the same starting point.
# * **Step size.** ``lr=0.01`` is a 1% step for log-scaled parameters.
#
# The full recipe runs 40 epochs; to keep the documentation build fast we
# run fewer, which is enough here because the truth is not far from the
# prior.

model = make_model(fit=True)
eeg_initial = simulate_trials(model, seed=1)['eeg'].mean(axis=0)

whitener = NoiseWhitener.from_model(model, n_samples, stimulus=stim, n_trials=64,
                                    warmup=settle, seed=2)
objective = GaussianTimeSeries(sigma=1.0, whiten=whitener)
fitter = Fitter(model, objective, lr=0.01, n_noise=8)
n_epochs = 25
fit = fitter.fit(eeg_target, stimulus=stim, epochs=n_epochs, window=100,
                 warmup=settle, rewarmup=400, seed=3, verbose=False)

# %%
# ``fit.history`` keeps the loss and the learnable parameter values after
# every epoch, which is useful for checking convergence. Each epoch uses new
# simulation noise, so the loss fluctuates around its trend.

fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
epochs_axis = np.arange(1, len(fit.loss) + 1)
axs[0].plot(epochs_axis, fit.loss, 'o-', ms=3)
axs[0].set(xlabel='Epoch', ylabel='Loss', title='Negative log posterior')
trajectories = {}
for ax, name in zip(axs[1:], true_values):
    trajectories[name] = np.array(
        [np.ravel(v)[fit.best_start] for v in fit.history['params'][name]])
    ax.plot(np.r_[0, epochs_axis], np.r_[prior_median[name], trajectories[name]],
            'o-', ms=3, label='Estimate')
    ax.axhline(true_values[name], color='k', ls=':', label='True value')
    ax.set(xlabel='Epoch', title=f'{name}')
axs[1].legend(fontsize=8)
fig.tight_layout()

# %%
# Posterior uncertainty with the Laplace approximation
# ----------------------------------------------------
#
# Gradient descent gives a point estimate. :func:`~whobpyt.inference.laplace`
# turns it into a Gaussian posterior: it takes up to five Newton steps to the
# exact mode (``refine=5``; Adam stops about one step away from it), writes
# the mode back into the model (``apply=True``), and uses the curvature of
# the negative log posterior there as the inverse covariance. The posterior
# is Gaussian in the raw (log) parameters, so it is log-normal in the values.
#
# Newton steps and curvature use one fixed noise ensemble. The recipe uses
# ``n_noise=128``; we use 32 to save time, which the benchmarks found
# sufficient at this (high) signal-to-noise ratio.

post = laplace(model, objective, eeg_target, window=100, stimulus=stim,
               warmup=settle, n_noise=32, refine=5, apply=True)
if post.info.get('refine_rejected'):
    print('Newton refinement rejected on held-out noise; kept the Adam estimate')

summary = {row['name']: row for row in post.summary()}
print(f"{'':4s}{'true':>8s}{'prior':>8s}{'posterior mean':>16s}{'s.d.':>7s}"
      f"{'95% interval':>18s}")
for name, truth in true_values.items():
    row = summary[name]
    print(f'{name:4s}{truth:8.1f}{prior_median[name]:8.1f}{row["mean"]:16.1f}'
          f'{row["std"]:7.1f}   [{row["q2.5"]:6.1f}, {row["q97.5"]:6.1f}]')

fig, axs = plt.subplots(1, 3, figsize=(11, 3))
for ax, name in zip(axs, true_values):
    row = summary[name]
    grid = np.linspace(row['mean'] - 4 * row['std'], row['mean'] + 4 * row['std'], 200)
    prior = model.params[name].prior.distribution()
    prior_pdf = prior.log_prob(torch.as_tensor(grid, dtype=torch.float32)).exp().numpy()
    draws = post.sample(4000, torch.Generator().manual_seed(0))[name].detach().numpy().ravel()
    ax.hist(draws, bins=50, density=True, color='tab:blue', alpha=0.6, label='Posterior')
    ax.plot(grid, prior_pdf, color='0.5', label='Prior')
    ax.axvline(true_values[name], color='k', ls=':', label='True value')
    ax.set(title=name, yticks=[])
axs[0].legend(fontsize=8)
fig.tight_layout()

# %%
# The posterior is much narrower than the prior: eight trials of 16-channel
# EEG constrain these three parameters well, and the true values should fall
# within a few posterior standard deviations of the estimates. Correlations
# between the parameters (here in raw, log space) are in
# ``post.correlation``:

print(post.correlation.numpy().round(2))

# %%
# Finally, compare trial-averaged predictions before and after fitting.
# RMSE is computed on the raw EEG across **all** channels and samples,
# while the overlay uses the channel selected from the target above. All
# predictions average the same number of trials as the target, with
# different noise, so they cannot match it exactly.

eeg_fit = simulate_trials(model, seed=1)['eeg'].mean(axis=0)
initial_rmse = np.sqrt(np.mean((eeg_initial - eeg_target) ** 2))
fitted_rmse = np.sqrt(np.mean((eeg_fit - eeg_target) ** 2))
print(f'All-channel RMSE: {initial_rmse:.2f} before, {fitted_rmse:.2f} after fitting')

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].plot(times_ms, evoked[peak_channel], color='black', lw=2, label='Target')
axs[0].plot(times_ms, baseline_correct(eeg_initial)[peak_channel],
            color='0.5', lw=1.5, ls='--', label='Before fitting')
axs[0].plot(times_ms, baseline_correct(eeg_fit)[peak_channel],
            color='tab:red', lw=1.5, label='After fitting')
axs[0].set(title=f'Channel {peak_channel}', ylabel='EEG (a.u.)')
axs[0].legend(fontsize=8)
for data, color, label in [(evoked, 'black', 'Target'),
                           (baseline_correct(eeg_initial), '0.5', 'Before fitting'),
                           (baseline_correct(eeg_fit), 'tab:red', 'After fitting')]:
    axs[1].plot(times_ms, np.sqrt(np.mean(data ** 2, axis=0)),
                color=color, lw=1.5, label=label)
axs[1].set(title=f'All-channel RMSE: {initial_rmse:.2f} to {fitted_rmse:.2f}',
           ylabel='Global field power (a.u.)')
axs[1].legend(fontsize=8)
for ax in axs:
    mark_stimulus(ax)
fig.tight_layout()

# %%
# This is a controlled synthetic-data fit: the model that generated the
# data is the model being fitted, with known anatomy and only three free
# parameters. It shows that the machinery works, not that parameters of a
# real brain are identifiable. Real analyses need real data, model checking
# and validation.
#
# Saving results
# --------------
#
# ``fit.save('my_fit.json')`` writes the training history and a summary.
# The fitted model's parameters are ordinary PyTorch state, so
# ``torch.save(model.state_dict(), 'model.pt')`` stores them.
#
# Next steps
# ----------
#
# * :ref:`ex-tmseeg` applies this workflow to real TMS-EEG data, with a real
#   connectome and lead field.
# * :ref:`ex-api-tour` adds parameter sweeps, multi-start fitting and
#   variational posteriors.
# * The :doc:`/documentation/usage/cookbook` has short recipes for common tasks.
# * The :doc:`/documentation/api/index` documents every class used above.
