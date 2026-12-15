"""
.. _ex-getting-started-connectome:

=====================================================================
Real connectome, synthetic EEG: stimulation, propagation, and fitting
=====================================================================

This follow-up to :ref:`ex-getting-started` replaces random anatomy with
the 200-region Schaefer connectome, tract distances, subject lead field,
and original motor-cortex stimulation weights used in :ref:`ex-momi2023`.
It uses the current WhoBPyT API (:class:`~whobpyt.models.JansenRit`,
:class:`~whobpyt.simulate.Simulator`, :class:`~whobpyt.inference.Fitter`
and :func:`~whobpyt.inference.laplace`), not the paper's archived
implementation or previously fitted parameters. :ref:`ex-api-tour` introduces
the same API on a toy network.

We first stimulate the original motor target and alternative motor and
visual targets, then vary coupling to explore spatiotemporal propagation.
Finally, we generate synthetic EEG, estimate parameters with uncertainty
from motor-site responses, and test the resulting model on held-out visual
stimulation. No empirical EEG or published fit is downloaded or used as a
fitting target.

Real anatomy does not make these simulations validated brain predictions.
The neural parameters, short pulse, low noise, and fixed stimulation maps
are controlled teaching choices, not a replication of the published study.
This larger example takes several minutes on a CPU and downloads anatomy
once into the standard WhoBPyT data cache.
"""

# %%
# 1. Load anatomical inputs, not empirical EEG
# ---------------------------------------------
#
# ``anatomy_only=True`` fetches five files: connectivity, tract distances,
# subject 1's lead field, the original stimulation weights, and the matching
# Schaefer atlas names and centroids. Parcel order is shared across these
# inputs. The group connectome and subject lead field are the combination
# used in the original example, not a single participant's complete anatomy.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from whobpyt.core import LogNormal, Param, Positive
from whobpyt.datasets.fetchers import fetch_egmomi2023
from whobpyt.inference import Fitter, GaussianTimeSeries, NoiseWhitener, laplace
from whobpyt.models import JansenRit
from whobpyt.simulate import Simulator, stimuli

# sphinx_gallery_thumbnail_number = 2

torch.manual_seed(42)
data_dir = Path(fetch_egmomi2023(anatomy_only=True))
sc = np.loadtxt(data_dir / 'Schaefer2018_200Parcels_7Networks_count.csv')
dist = np.loadtxt(data_dir / 'Schaefer2018_200Parcels_7Networks_distance.csv')
lm = np.load(data_dir / 'sub_1_leadfield', allow_pickle=False)
original_weights = np.load(data_dir / 'stim_weights.npy', allow_pickle=False).ravel()
atlas = pd.read_csv(
    data_dir / 'Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.txt')
labels = atlas['ROI Name'].str.strip().to_numpy()
coords = atlas[['R', 'A', 'S']].to_numpy(dtype=float)
n_nodes = len(labels)
n_chans = lm.shape[0]
assert sc.shape == dist.shape == (n_nodes, n_nodes)
assert lm.shape[1] == original_weights.size == n_nodes
assert np.array_equal(atlas['ROI Label'].to_numpy(), np.arange(1, n_nodes + 1))
assert all(np.isfinite(array).all() for array in [sc, dist, lm, original_weights])
sc = 0.5 * (sc + sc.T)
sc = np.log1p(sc) / np.linalg.norm(np.log1p(sc))

# %%
# 2. Choose stimulation targets in atlas space
# --------------------------------------------
#
# Start with the study's distributed left-motor stimulation map, unchanged.
# For the alternative sites, choose the right somatomotor parcel nearest
# the mirrored original peak and a left visual parcel near posterior cortex.
# These single-parcel inputs are idealized perturbations, not modeled coil
# electric fields. Matching their L2 norm to the original map controls input
# energy, but does not equate neural recruitment across sites.
#
# Change ``visual_coordinate`` or the ``site_weights`` dictionary to explore
# other atlas locations. Indices in arrays are zero-based; printed atlas
# parcel numbers are one-based.

motor_peak = int(np.argmax(original_weights))
mirrored_motor = coords[motor_peak] * np.array([-1, 1, 1])
right_motor_candidates = np.flatnonzero(
    np.char.find(labels.astype(str), 'RH_SomMot') >= 0)
right_motor = right_motor_candidates[np.argmin(
    np.linalg.norm(coords[right_motor_candidates] - mirrored_motor, axis=1))]
visual_coordinate = np.array([-15, -90, 0])
visual_candidates = np.flatnonzero(np.char.find(labels.astype(str), 'LH_Vis') >= 0)
visual_node = visual_candidates[np.argmin(
    np.linalg.norm(coords[visual_candidates] - visual_coordinate, axis=1))]
site_weights = {'Original motor': original_weights.copy()}
for site, node in [('Right motor', right_motor), ('Left visual', visual_node)]:
    weights = np.zeros(n_nodes)
    weights[node] = np.linalg.norm(original_weights)
    site_weights[site] = weights
sites = list(site_weights)

for site, weights in site_weights.items():
    peak_node = int(np.argmax(weights))
    print(f'{site}: parcel {peak_node + 1}, {labels[peak_node]}')

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
image = axs[0].imshow(sc, cmap='viridis')
axs[0].set(title='Momi 2023 structural connectome', xlabel='Parcel', ylabel='Parcel')
fig.colorbar(image, ax=axs[0], shrink=0.8)
axs[1].scatter(coords[:, 0], coords[:, 1], s=10, color='0.8')
site_colors = ['tab:red', 'tab:blue', 'tab:green']
for (site, weights), color in zip(site_weights.items(), site_colors):
    selected = weights > 0
    axs[1].scatter(coords[selected, 0], coords[selected, 1],
                   s=25 + 90 * weights[selected] / weights.max(),
                   color=color, label=site)
axs[1].set(title='Stimulation sites: axial centroid view',
           xlabel='Right (mm)', ylabel='Anterior (mm)', aspect='equal')
axs[1].legend(fontsize=8)
fig.tight_layout()

# %%
# 3. Define a controlled whole-brain simulation
# ---------------------------------------------
#
# Keep the three-population Jansen-Rit circuit, delayed anatomical coupling,
# and lead-field observation model. As in the quick demo, moderate coupling
# and low noise make the transient easy to inspect. These are not the
# high-noise, high-gain fitted settings from the archived Momi implementation.
# Parameters given as plain numbers are fixed; everything not listed keeps
# the defaults in ``whobpyt.models.jansen_rit.DEFAULTS``. Only inhibitory
# rate ``b`` and global coupling ``g`` will be estimated; fitting thousands
# of edges and lead-field entries would obscure this lesson.
#
# The model interprets ``dist / mu`` as delays in output samples. At 1 kHz,
# millimetre distances and ``mu=1.5`` correspond to 1.5 mm/ms (1.5 m/s).
# ``ki`` (per-region input weight) keeps its default of one everywhere: the
# spatial weights live in the stimulus tensor instead, so one model handles
# every stimulation site. Stimuli have shape ``(batch, regions, samples,
# steps_per_sample)``; stacking several along the first axis simulates them
# side by side in one call.

epoch_samples = 500
stim_onset = 100
pulse_samples = 5
warmup = 500            # samples of rest simulated and discarded before recording
fixed = dict(A=3.25, a=100.0, B=22.0, g_f=10.0, g_b=10.0, std_in=0.5, mu=1.5,
             k=5.0, cy0=50.0, y0=0.0)
generating = dict(b=50.0, g=100.0)
reference_model = JansenRit(sc, dist, lm, params={**fixed, **generating})
tr = reference_model.sample_period
times_ms = (np.arange(epoch_samples) - stim_onset) * tr * 1000


def make_stimulus(weights, model=reference_model):
    """A spatially weighted five-millisecond pulse, shape (1, N, T, steps)."""
    return stimuli.pulse(model, epoch_samples, stim_onset, pulse_samples, amplitude=100.0,
                         nodes=dict(enumerate(weights)))


def simulate(model, stimulus, seed=7, batch=None, values=None):
    """Settle at rest, then record EEG and source activity E - I, each (B, ., T)."""
    result = Simulator(model).run(n_samples=stimulus.shape[2], stimulus=stimulus,
                                  warmup=warmup, seed=seed, batch=batch, values=values,
                                  record=['eeg', 'E', 'I'])
    return {'eeg': result['eeg'], 'source': result['E'] - result['I']}


def baseline(data):
    """Baseline correction (over the prestimulus samples) for display."""
    return data - data[..., :stim_onset].mean(axis=-1, keepdims=True)


def rms(data):
    return np.sqrt(np.mean(data ** 2, axis=-2))


def mark_stimulus(ax):
    ax.axvspan(0, pulse_samples, color='0.5', alpha=0.2)
    ax.axvline(0, color='0.3', lw=0.8, ls='--')
    ax.set(xlabel='Time from stimulus (ms)', xlim=(times_ms[0], times_ms[-1]))


def plot_source_map(ax, values, title, limit):
    """Show parcel source activity in an axial atlas-centroid projection."""
    image = ax.scatter(coords[:, 0], coords[:, 1], c=values, s=18,
                       cmap='RdBu_r', vmin=-limit, vmax=limit, linewidths=0)
    ax.set(title=title, xlabel='Right (mm)', ylabel='Anterior (mm)', aspect='equal')
    ax.set_xlim(coords[:, 0].min() - 5, coords[:, 0].max() + 5)
    ax.set_ylim(coords[:, 1].min() - 5, coords[:, 1].max() + 5)
    return image


# %%
# 4. Forward simulations: change the stimulation site
# ----------------------------------------------------
#
# No optimization takes place here. The three sites run as one batched
# simulation: their stimuli are stacked along the batch axis, and each batch
# member is an independent copy of the network. Each site receives the same
# pulse timing and input norm after the same settling period. Members draw
# their own (low-amplitude) noise, so small differences in the background
# are noise; the evoked differences come from the intervention location
# and network dynamics. Heatmaps retain atlas parcel order and share a
# symmetric colour scale.

site_stimuli = {site: make_stimulus(weights) for site, weights in site_weights.items()}
batched = simulate(reference_model, torch.cat(list(site_stimuli.values())), batch=len(sites))
responses = {site: {key: value[i] for key, value in batched.items()}
             for i, site in enumerate(sites)}
source_limit = max(np.abs(baseline(recording['source'])).max()
                   for recording in responses.values())
fig, axs = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey='row',
                        layout='constrained')
for column, (site, recording) in enumerate(responses.items()):
    source = baseline(recording['source'])
    image = axs[0, column].imshow(
        source, origin='lower', aspect='auto', cmap='RdBu_r',
        vmin=-source_limit, vmax=source_limit,
        extent=[times_ms[0], times_ms[-1], 0.5, n_nodes + 0.5])
    axs[0, column].set(title=site, ylabel='Atlas parcel')
    axs[1, column].plot(times_ms, baseline(recording['eeg']).T, lw=0.6, alpha=0.5)
    axs[1, column].set(ylabel='EEG (a.u.)')
    for row in range(2):
        mark_stimulus(axs[row, column])
fig.colorbar(image, ax=axs[0].tolist(), label='Change in E - I (mV)', shrink=0.7)

# %%
# Plot source activity at three poststimulus latencies in atlas space. These
# centroid projections complement the parcel-by-time heatmaps above; they are
# not cortical surface renderings.

snapshot_times = [20, 50, 100]
snapshot_indices = [int(np.argmin(np.abs(times_ms - time))) for time in snapshot_times]
snapshot_limit = max(
    np.abs(baseline(recording['source'])[:, snapshot_indices]).max()
    for recording in responses.values())
fig, axs = plt.subplots(len(snapshot_times), len(responses), figsize=(12, 10),
                        sharex=True, sharey=True, layout='constrained')
for row, (snapshot_time, sample) in enumerate(zip(snapshot_times, snapshot_indices)):
    for column, (site, recording) in enumerate(responses.items()):
        image = plot_source_map(
            axs[row, column], baseline(recording['source'])[:, sample],
            f'{site}: {snapshot_time} ms', snapshot_limit)
fig.colorbar(image, ax=axs.ravel().tolist(), label='Change in E - I (mV)', shrink=0.8)

# %%
# 5. Forward simulations: vary coupling and measure propagation
# --------------------------------------------------------------
#
# Sweep global coupling while holding the original motor input fixed. The
# sweep is again one batched simulation: ``values={'g': ...}`` gives each
# batch member its own coupling, overriding the model's value without
# changing the model. Compare sensor GFP with source activity in parcels
# receiving **no direct input**. This separates network propagation from
# direct recruitment. The early (10-100 ms) and late (100-300 ms) summaries
# are descriptive windows, not claims about the origins of particular human
# TEP components.

coupling_values = [50.0, 100.0, 150.0]
undriven = original_weights == 0
early = (times_ms >= 10) & (times_ms < 100)
late = (times_ms >= 100) & (times_ms < 300)
swept = simulate(reference_model, site_stimuli['Original motor'],
                 values={'g': torch.tensor(coupling_values)})
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for i, coupling in enumerate(coupling_values):
    propagated = rms(baseline(swept['source'][i])[undriven])
    axs[0].plot(times_ms, rms(baseline(swept['eeg'][i])), label=f'g = {coupling:g}')
    axs[1].plot(times_ms, propagated, label=f'g = {coupling:g}')
    print(f'g={coupling:g}: undriven-parcel RMS, '
          f'early={propagated[early].mean():.4f}, late={propagated[late].mean():.4f} mV')
axs[0].set(title='Sensor global field power', ylabel='GFP (a.u.)')
axs[1].set(title='Propagation beyond directly stimulated parcels', ylabel='Source RMS (mV)')
for ax in axs:
    mark_stimulus(ax)
    ax.legend(fontsize=8)
fig.tight_layout()

# Compare the spatial source pattern at 50 ms across the same coupling sweep.
coupling_map_time = 50
coupling_map_sample = int(np.argmin(np.abs(times_ms - coupling_map_time)))
coupling_maps = baseline(swept['source'])[:, :, coupling_map_sample]
coupling_map_limit = np.abs(coupling_maps).max()
fig, axs = plt.subplots(1, len(coupling_values), figsize=(12, 3.8),
                        sharex=True, sharey=True, layout='constrained')
for ax, coupling, values in zip(axs, coupling_values, coupling_maps):
    image = plot_source_map(ax, values, f'g = {coupling:g}: {coupling_map_time} ms',
                            coupling_map_limit)
fig.colorbar(image, ax=axs.tolist(), label='Change in E - I (mV)', shrink=0.8)

# %%
# 6. Fit synthetic motor responses, not empirical recordings
# -----------------------------------------------------------
#
# Build one continuous synthetic experiment with an original-motor epoch
# followed by a right-motor epoch. Simulating the full sequence preserves
# any inter-epoch carryover; do not concatenate independently reset targets
# and pretend they form a continuous recording. To keep the fit affordable
# on a CPU, training epochs are 200 samples long (pulse at 20 ms), so the
# second pulse arrives while the late response to the first is still
# decaying. The target is an evoked response: the average of ``n_trials``
# independent noisy simulations of this sequence.
#
# Only these motor responses reach the optimizer. Visual stimulation is
# excluded entirely. Training uses the raw sensor time series, not GFP,
# selected peaks, baseline-corrected displays, or hidden source activity.
#
# ``b`` and ``g`` become :class:`~whobpyt.core.Param` objects with
# ``fit=True``. ``Positive()`` makes the optimizer work on their logarithms,
# so the learning rate is a relative step. The log-normal priors are
# deliberately broad (coefficients of variation 0.36 and 0.56) and their
# medians (55 and 90) are offset from the generating values (50 and 100), so
# they do not specify the exact answer. Fitting starts from the prior
# medians.

n_trials = 16
training_sites = ['Original motor', 'Right motor']
train_onset, train_samples = 20, 200
crop = slice(stim_onset - train_onset, stim_onset - train_onset + train_samples)
training_stimulus = torch.cat([site_stimuli[site][:, :, crop] for site in training_sites],
                              dim=2)
n_train = training_stimulus.shape[2]
training_trials = simulate(reference_model, training_stimulus, seed=17,
                           batch=n_trials)['eeg']
training_target = training_trials.mean(0)

priors = dict(b=LogNormal(np.log(55.0), 0.36), g=LogNormal(np.log(90.0), 0.56))
start = dict(b=55.0, g=90.0)
model = JansenRit(sc, dist, lm, params={
    **fixed, **{name: Param(start[name], fit=True, constraint=Positive(), prior=prior)
                for name, prior in priors.items()}})

# %%
# The fitting recipe follows the parameter-recovery benchmarks (see the
# "Fitting recommendations" in ``AGENTS.md``):
#
# * :class:`~whobpyt.inference.GaussianTimeSeries` is a proper Gaussian
#   likelihood, so the fit is a maximum a posteriori (MAP) estimate and the
#   curvature later gives a meaningful posterior width. Simulation noise is
#   correlated in time and across channels; a
#   :class:`~whobpyt.inference.NoiseWhitener` accounts for that. It is
#   estimated here from the single synthetic trials behind the target, as
#   it would be from single trials of a real recording
#   (``NoiseWhitener.from_model`` estimates it from model simulations
#   instead).
# * ``n_noise=8`` simulates an ensemble of noise realizations per parameter
#   set and compares the ensemble mean with the evoked target, removing the
#   bias that noise adds to a squared error.
# * Each optimizer step covers a ``window`` of 100 samples, and ``rewarmup``
#   re-settles the network at rest before every pass through the recording.
#
# Each window costs a forward and backward pass through the 200-region
# network for every ensemble member, a few seconds on one CPU core, so this
# demonstration runs 10 epochs. The benchmarked recipe uses about 40; with
# fewer, Adam stops short of the mode and the Newton steps below have more
# work to do.

fit_epochs = 10
whitener = NoiseWhitener.from_trials(training_trials)
objective = GaussianTimeSeries(sigma=1.0, whiten=whitener)
fitter = Fitter(model, objective, lr=0.01, n_noise=8)
fit = fitter.fit(training_target, stimulus=training_stimulus, epochs=fit_epochs, window=100,
                 warmup=warmup, rewarmup=400, seed=52)

# %%
# Adam stops about one step (1%) from the mode, or further after a short
# run. With data this informative, a 1% step spans many posterior standard
# deviations, which is why the training loss levels off noisily rather than
# converging. ``laplace(refine=k)`` takes up to ``k`` Newton steps to the mode of
# the same objective (checking the result on independent noise), writes it
# into the model (``apply=True``), and returns a Gaussian posterior from the
# curvature there, including the correlation between ``b`` and ``g``. The
# full recipe uses ``n_noise=128`` and ``refine=5``; here the ensemble and
# the number of steps are reduced for run time. A small ensemble makes the
# mode depend slightly on its particular noise realization.

posterior = laplace(model, objective, training_target, window=100,
                    stimulus=training_stimulus, warmup=warmup, n_noise=16, refine=2,
                    apply=True, seed=5)
summary = {row['name']: row for row in posterior.summary()}
estimate = {name: float(model.params[name].value().detach()) for name in priors}
for name in priors:
    print(f"{name}: generating {generating[name]:g}, prior median {start[name]:g}, "
          f"Adam {np.ravel(fit.history['params'][name][-1])[0]:.2f}, "
          f"posterior {summary[name]['mean']:.2f} +/- {summary[name]['std']:.2f} "
          f"(95% interval {summary[name]['q2.5']:.1f} to {summary[name]['q97.5']:.1f})")
print(f'posterior correlation of log {posterior.names[0]} and log {posterior.names[1]}:',
      round(float(posterior.correlation[0, 1]), 2))
print('Newton steps taken:', len(posterior.info['refine_steps']),
      '| rejected:', posterior.info['refine_rejected'])

fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
axs[0].plot(np.arange(1, len(fit.loss) + 1), fit.loss, 'o-')
axs[0].set(title='Training loss', xlabel='Epoch', ylabel='Neg. log posterior per window')
for ax, name in zip(axs[1:], priors):
    values = np.concatenate([[start[name]], np.ravel(fit.history['params'][name])])
    ax.plot(np.arange(len(values)), values, 'o-', label='Adam (MAP)')
    ax.errorbar(len(values), summary[name]['mean'], yerr=2 * summary[name]['std'], fmt='s',
                color='tab:red', capsize=4, label='Laplace mean +/- 2 s.d.')
    ax.axhline(generating[name], color='black', ls='--', label='Generating value')
    ax.set(title=f'Parameter {name}', xlabel='Epoch', ylabel='Value')
    ax.legend(fontsize=8)
fig.tight_layout()

# %%
# 7. Evaluate full propagation patterns and a held-out site
# ---------------------------------------------------------
#
# Simulate fresh predictions for all three sites without updating
# parameters, before fitting (prior medians) and after fitting (posterior
# mode), and compare them with the generating model. To compare parameters
# rather than noise realizations, these runs switch the input noise off
# (``std_in=0``): the noise-free response stands in for the evoked response
# at this low noise level. (Single noisy trials differ from each other by
# about 20% in normalized RMSE, which would hide the effect of fitting.) All
# three parameter sets and all three sites run as one batch of nine:
# ``values`` gives each member its own ``b``, ``g`` and ``std_in``.
# Each comparison includes every sensor and every poststimulus sample.
# Normalized RMSE divides error RMS by target RMS; lower is better.
# Correlation compares the flattened channel-by-time pattern, retaining sign,
# rather than only the shape of GFP. It can be high despite amplitude errors,
# so inspect both measures.
#
# Because the targets are simulated, we can also evaluate hidden source
# propagation in parcels that were not directly stimulated. This diagnostic
# is not available as ground truth when fitting real sensor recordings.

all_sites = torch.cat(list(site_stimuli.values()))
parameter_sets = {'target': generating, 'before': start, 'after': estimate}
values = {name: torch.tensor([s[name] for s in parameter_sets.values() for _ in sites])
          for name in priors}
values['std_in'] = torch.zeros(len(parameter_sets) * len(sites))
predicted = simulate(reference_model, all_sites.repeat(len(parameter_sets), 1, 1, 1),
                     seed=19, values=values)
targets, initial_predictions, fitted_predictions = (
    {site: {key: value[j * len(sites) + i] for key, value in predicted.items()}
     for i, site in enumerate(sites)}
    for j in range(len(parameter_sets)))


def pattern_error(prediction, target):
    """Normalized error over the complete baseline-corrected poststimulus pattern."""
    prediction = baseline(prediction)[:, stim_onset:]
    target = baseline(target)[:, stim_onset:]
    return np.sqrt(np.mean((prediction - target) ** 2) / np.mean(target ** 2))


metrics = []
fig, axs = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey='row',
                        layout='constrained')
for column, (site, target) in enumerate(targets.items()):
    before = initial_predictions[site]
    after = fitted_predictions[site]
    remote = site_weights[site] == 0
    target_pattern = baseline(target['eeg'])[:, stim_onset:].ravel()
    after_pattern = baseline(after['eeg'])[:, stim_onset:].ravel()
    metrics.append({
        'Site': site,
        'Role': 'Training' if site in training_sites else 'Held out',
        'EEG NRMSE before': pattern_error(before['eeg'], target['eeg']),
        'EEG NRMSE after': pattern_error(after['eeg'], target['eeg']),
        'EEG pattern correlation': np.corrcoef(target_pattern, after_pattern)[0, 1],
        'Remote source NRMSE before': pattern_error(before['source'][remote],
                                                    target['source'][remote]),
        'Remote source NRMSE after': pattern_error(after['source'][remote],
                                                   target['source'][remote]),
    })
    for recording, color, style, label in [
            (target, 'black', '-', 'Synthetic target'),
            (before, '0.5', '--', 'Before fitting'),
            (after, 'tab:red', '-', 'After fitting')]:
        axs[0, column].plot(times_ms, rms(baseline(recording['eeg'])),
                            color=color, ls=style, label=label)
        axs[1, column].plot(times_ms, rms(baseline(recording['source'])[remote]),
                            color=color, ls=style, label=label)
    role = 'training site' if site in training_sites else 'HELD OUT'
    axs[0, column].set(title=f'{site}: {role}', ylabel='Sensor GFP (a.u.)')
    axs[1, column].set(ylabel='Undriven-parcel source RMS (mV)')
    for row in range(2):
        mark_stimulus(axs[row, column])
        axs[row, column].legend(fontsize=7)
metrics = pd.DataFrame(metrics).set_index('Site')
print(metrics.round(3).to_string())

# %%
# Inspect the signed held-out spatiotemporal response directly. A GFP match
# alone could hide wrong sensor polarities or spatial patterns. The maps
# below share an amplitude scale and show every channel, including the
# residual rather than only a selected successful trace.
#
# In this run the motor-site fit recovers ``b`` and ``g`` closely, with a
# very narrow posterior: sixteen low-noise trials, a whitened likelihood and
# a fitted model identical to the generator make two global parameters
# highly identifiable. That precision is conditional on the model being
# right. With real recordings, model misspecification (wrong anatomy, fixed
# parameters, observation model) can shift estimates by far more than these
# posterior widths, and a held-out site is then a much harder test than it is
# here. Residual source error and parameter bias are reasons to explore
# additional interventions, longer fits, and alternative priors, not to
# claim unique parameter recovery.

held_out = 'Left visual'
held_target = baseline(targets[held_out]['eeg'])
held_prediction = baseline(fitted_predictions[held_out]['eeg'])
map_time = 50
map_sample = int(np.argmin(np.abs(times_ms - map_time)))
target_source = baseline(targets[held_out]['source'])[:, map_sample]
before_source = baseline(initial_predictions[held_out]['source'])[:, map_sample]
after_source = baseline(fitted_predictions[held_out]['source'])[:, map_sample]
source_limit = max(np.abs(target_source).max(), np.abs(before_source).max(),
                   np.abs(after_source).max())
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True,
                        layout='constrained')
for ax, values, title in zip(
        axs, [target_source, before_source, after_source],
        ['Synthetic target', 'Before fitting', 'After fitting']):
    image = plot_source_map(ax, values, f'{held_out}: {title}, {map_time} ms', source_limit)
fig.colorbar(image, ax=axs.tolist(), label='Change in E - I (mV)', shrink=0.8)
sensor_limit = np.abs(held_target).max()
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True, sharey=True,
                        layout='constrained')
for ax, values, title in zip(
        axs, [held_target, held_prediction, held_prediction - held_target],
        ['Held-out synthetic target', 'Prediction after motor-site fitting',
         'Prediction minus target']):
    image = ax.imshow(values, origin='lower', aspect='auto', cmap='RdBu_r',
                      vmin=-sensor_limit, vmax=sensor_limit,
                      extent=[times_ms[0], times_ms[-1], 0.5, n_chans + 0.5])
    ax.set(title=title, ylabel='EEG channel')
    mark_stimulus(ax)
fig.colorbar(image, ax=axs.tolist(), label='Baseline-corrected EEG (a.u.)', shrink=0.8)

# %%
# Further experiments and limitations
# -------------------------------------
#
# * Add atlas-selected targets to ``site_weights`` and retain a separate
#   held-out set. To estimate from another site's response, add that site to
#   ``training_sites`` and regenerate the continuous synthetic experiment.
# * Expand ``coupling_values`` or sweep several parameters at once
#   (``Simulator.sweep``) to ask which parts of the early/late propagation
#   change. A larger response is not necessarily more spatially widespread;
#   inspect the source maps and undriven parcels.
# * Run the full recipe (``fit_epochs=40``; ``laplace(..., n_noise=128,
#   refine=5)``) and check whether the generating values fall inside the
#   posterior intervals. Repeat with independent noise seeds, or with
#   ``Fitter(n_starts=4)`` from prior draws: similar EEG fits need not imply
#   unique neural parameters.
# * Compare against shuffled-connectome or delayed-feedback interventions
#   before attributing a particular component to recurrent propagation.
#
# Successful prediction here is a within-model synthetic recovery exercise:
# generator and fitted model share equations, anatomy, and observation model.
# It does not validate those assumptions against human data. The empirical
# workflow and published recurrent-feedback analyses are in :ref:`ex-momi2023`.
#
# Reference: Momi D, Wang Z, Griffiths JD (2023), *TMS-evoked responses are
# driven by recurrent large-scale network dynamics*, eLife 12:e83232.
# https://doi.org/10.7554/eLife.83232
