"""
.. _ex-fmri-npe:

====================================================================
Resting-state fMRI: Wong-Wang model and neural posterior estimation
====================================================================

Fit the reduced Wong-Wang (RWW) model with Balloon-Windkessel BOLD to
resting-state fMRI, and get a full posterior for its parameters, with
neural posterior estimation (NPE).

Resting-state BOLD is driven by noise. Two simulations with the same
parameters do not have matching time courses, so fitting time courses point
by point (as for evoked EEG) does not work. NPE instead learns, from many
simulations, how *summary statistics* of the BOLD (autocorrelation,
functional connectivity) depend on the parameters. It then reads off the
posterior for any data set in milliseconds, so it is "amortised" over subjects.

You will:

1. simulate resting BOLD on the 66-region Hagmann connectome,
2. compute 12 scale-free summary statistics,
3. simulate a bank of (parameters, statistics) pairs from the prior, with the
   subject's connectome treated as unknown,
4. train a conditional normalizing flow, and
5. read off the posterior of global coupling ``g`` and local excitation
   ``g_EE`` for a new synthetic subject, and check calibration.

To keep this page fast (about 4 minutes), the bank here has 4,000 short
simulations. The
full-size version (20,480 simulations of 1,200 TRs, about 10 minutes on a
24-CPU node) is ``benchmarks/fmri_npe.py``. On 1,024 held-out subjects it
recovers ``g`` with r = 0.99 and ``g_EE`` with r = 0.96, and its 90%
intervals contain the truth 91% of the time.
"""

# %%
# Imports
# -------
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from whobpyt.analysis import BOLD_SUMMARY_NAMES, bold_summaries
from whobpyt.core import Interval, Param, Uniform
from whobpyt.datasets.fetchers import fetch_eggriffiths2022
from whobpyt.inference import simulate_bank, train_flow
from whobpyt.models import WongWang
from whobpyt.simulate import Simulator

torch.manual_seed(0)
t_start = time.time()

# %%
# 1. Connectome and model
# -----------------------
# The template connectome is the Hagmann 66-region group matrix
# (symmetrised, log-transformed, unit norm). It is downloaded once into the
# WhoBPyT data cache.
w = np.loadtxt(Path(fetch_eggriffiths2022()) / "hagmann" / "weights.txt")
w = 0.5 * (w + w.T)
np.fill_diagonal(w, 0)
template = np.log1p(w) / np.linalg.norm(np.log1p(w))
n = template.shape[0]

# %%
# The two parameters to infer get uniform priors. An ``Interval``
# constraint maps each to an unbounded ("raw", here logit) coordinate, which
# is where the flow works, so posterior draws always stay inside the prior box.
# ``g_IE`` and ``g_EI`` keep their nominal values (see
# ``whobpyt.models.wong_wang.default_params``).
LO, HI = {"g": 10.0, "g_EE": 0.8}, {"g": 90.0, "g_EE": 3.2}
names = ["g", "g_EE"]
params = {k: Param(0.5 * (LO[k] + HI[k]), fit=True, constraint=Interval(LO[k], HI[k]),
                   prior=Uniform(LO[k], HI[k])) for k in names}
model = WongWang(template, params=params)

# %%
# The subject's own connectome is never known exactly. We model it as the
# template with independent log-normal noise (s.d. 0.2) on every connection,
# drawn afresh for each simulation. NPE then *marginalises* it: the
# posterior accounts for not knowing the subject's connectome.
def connectome_noise(B, gen):
    e = 0.2 * torch.randn(B, n, n, generator=gen)
    e = torch.tril(e, -1)
    return {"edge_gain": e + e.transpose(-1, -2)}


# %%
# 2. Simulate a "subject" and summarise its BOLD
# ----------------------------------------------
# One BOLD sample per TR. The model takes 14 Euler steps of 0.05 per sample,
# as in the original code of Griffiths et al. (2022). ``warmup`` discards
# the initial transient.
N_TR, WARMUP = 600, 50
truth = {"g": 62.0, "g_EE": 1.6}
gen = torch.Generator().manual_seed(123)
subject = Simulator(model, window=100).run(
    n_samples=N_TR, warmup=WARMUP, seed=123,
    values={**{k: torch.tensor([v]) for k, v in truth.items()}, **connectome_noise(1, gen)})
bold = torch.as_tensor(subject["bold"])               # (1, regions, TRs)
x_obs = bold_summaries(bold, template)[0]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(subject.time, subject["bold"][0, :5].T, lw=0.8)
ax[0].set(xlabel="model time", ylabel="BOLD", title="Simulated BOLD, 5 regions")
fc = np.corrcoef(subject["bold"][0])
im = ax[1].imshow(fc, cmap="RdBu_r", vmin=-1, vmax=1)
ax[1].set_title("Functional connectivity")
fig.colorbar(im, ax=ax[1])
fig.tight_layout()

for name, value in zip(BOLD_SUMMARY_NAMES, x_obs.tolist()):
    print(f"{name:28s} {value: .3f}")

# %%
# 3. Simulation bank from the prior
# ---------------------------------
# ``simulate_bank`` draws the raw parameters from their priors, adds the
# connectome noise, simulates in batches, and returns raw parameters and
# statistics. This is the expensive step, and it does not depend on any data.
summary = lambda out: bold_summaries(out["bold"], template)  # noqa: E731
theta, x = simulate_bank(model, names, summary, 4000, n_samples=N_TR, warmup=WARMUP,
                         chunk=500, seed=0, nuisance=connectome_noise)
print(f"{len(theta)} simulations, features {tuple(x.shape)}, "
      f"{time.time() - t_start:.0f} s so far")

# %%
# How informative are the statistics? Each one plotted against ``g``:
values = {k: model.params[k].value(theta[:, i]).numpy() for i, k in enumerate(names)}
fig, axes = plt.subplots(2, 6, figsize=(14, 4.5), sharex=True)
for j, a in enumerate(axes.flat):
    a.scatter(values["g"], x[:, j], s=2, c=values["g_EE"], cmap="viridis")
    a.set_title(BOLD_SUMMARY_NAMES[j], fontsize=8)
for a in axes[1]:
    a.set_xlabel("g")
fig.suptitle("Summary statistics vs g (colour: g_EE)")
fig.tight_layout()

# %%
# 4. Train the posterior estimator
# --------------------------------
# A conditional normalizing flow ``q(theta | statistics)`` is trained by
# maximum likelihood on the bank. A small network is enough for two
# parameters. The benchmark uses the defaults with an ensemble of 5.
est = train_flow(theta, x, n_layers=4, hidden=64, embed_dim=32, max_epochs=150,
                 patience=15, seed=0)
print(f"trained on {est.info['n_train']} pairs in {est.info['train_s']:.0f} s")

# %%
# 5. Posterior for the subject
# ----------------------------
# ``posterior`` returns a :class:`~whobpyt.inference.SamplePosterior` over the
# parameter values (constraints applied).
post = est.posterior(model.params, names, x_obs, n=4000)
draws = {k: v.numpy().ravel() for k, v in post.sample(4000).items()}
for row in post.summary():
    print(f"{row['name']:5s} {row['mean']:.2f} +- {row['std']:.2f}  "
          f"95% [{row['q2.5']:.2f}, {row['q97.5']:.2f}]  truth {truth[row['name']]}")

fig, ax = plt.subplots(figsize=(4.5, 4))
ax.scatter(draws["g"], draws["g_EE"], s=2, alpha=0.3)
ax.plot(truth["g"], truth["g_EE"], "r*", ms=14, label="truth")
ax.set(xlim=(LO["g"], HI["g"]), ylim=(LO["g_EE"], HI["g_EE"]), xlabel="g", ylabel="g_EE",
       title="Posterior draws (prior = whole box)")
ax.legend()
fig.tight_layout()

# %%
# The negative correlation between ``g`` and ``g_EE`` is a real trade-off:
# stronger global coupling and stronger local excitation both raise
# activity, so the data constrain a combination of them more tightly than
# either one alone. A point estimate would hide this.
#
# The marginal posteriors here are wide (for ``g``, roughly a third of the
# prior range) because the bank is small and the series are short (600
# TRs). With 1,200 TRs and 20,480 simulations (``benchmarks/fmri_npe.py``),
# the posterior s.d. of ``g`` is about 3, against a prior range of 80.
#
# Calibration check
# -----------------
# Posteriors are only useful if they are calibrated. Simulate new subjects
# from the prior, and for each one record where the truth falls within its
# posterior (its rank, between 0 and 1). For a calibrated estimator the ranks
# are uniform, and 90% intervals contain the truth 90% of the time.
theta_t, x_t = simulate_bank(model, names, summary, 100, n_samples=N_TR, warmup=WARMUP,
                             chunk=100, seed=99, nuisance=connectome_noise)
ranks, inside = [], []
for i in range(len(theta_t)):
    s = est.sample(x_t[i], 1000, seed=i)
    ranks.append((s < theta_t[i]).float().mean(0).numpy())
    lo, hi = torch.quantile(s, torch.tensor([0.05, 0.95]), dim=0)
    inside.append(((lo <= theta_t[i]) & (theta_t[i] <= hi)).numpy())
ranks, inside = np.array(ranks), np.array(inside)
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
for j, k in enumerate(names):
    ax[j].hist(ranks[:, j], bins=10, range=(0, 1))
    ax[j].set(title=f"{k}: 90% coverage {inside[:, j].mean():.2f}", xlabel="rank of truth")
    print(f"{k}: 90% intervals contain the truth for {inside[:, j].mean():.0%} of 100 test subjects")
fig.tight_layout()
print(f"total run time {time.time() - t_start:.0f} s")

# %%
# Next steps
# ----------
# * More and longer simulations sharpen the posterior. ``benchmarks/fmri_npe.py``
#   runs the full-size study, including which statistics carry the
#   information: autocorrelation alone gives r = 0.97 / 0.93 for g / g_EE;
#   FC alone gives r = 0.90 / 0.88.
# * Region-specific parameters, such as ``node_gain`` in
#   :class:`~whobpyt.models.WongWang`, need region-level statistics
#   (:func:`whobpyt.analysis.bold_node_summaries`). The
#   :ref:`200-region example <ex-fmri-npe-200>` shows which of them can be
#   recovered from a single scan, and why.
# * For empirical data, compute ``bold_summaries`` on the preprocessed BOLD
#   (regions x TRs), with the same number of TRs as the simulations.
plt.show()
