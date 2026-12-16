"""
.. _ex-fmri-npe-200:

==========================================================================
Resting-state fMRI at 200 regions: what can be recovered, and why
==========================================================================

The :ref:`previous example <ex-fmri-npe>` inferred two global parameters on
66 regions. This page covers the full-size problem: the Wong-Wang model on
the **Schaefer-200** parcellation, with **401 unknowns per subject**, fitted
by neural posterior estimation (NPE) to 20 minutes of resting BOLD (1,200 TRs
of 0.72 s, HCP timing).

It answers two questions:

1. **What works?** Results of the benchmark ``benchmarks/rww200.py``, which
   trained the estimator on 195,000 simulations (about 7 hours on 24 CPUs).
   They are loaded here from a small results file.
2. **Why?** A live experiment, run on this page in about two minutes. It
   measures how strongly each unknown changes the data compared with the
   run-to-run noise of a single scan. That signal-to-noise ratio predicts
   which unknowns are recovered and which are not.

Status at a glance
------------------

.. list-table::
   :header-rows: 1
   :widths: 28 14 16 42

   * - Unknown
     - Count
     - Status
     - Benchmark result (195k simulations)
   * - Global coupling ``g``
     - 1
     - ✅ works
     - r = 0.92–0.95 between truth and estimate; 90% intervals contain the
       truth 95% of the time
   * - Noise level ``sigma_in``
     - 1
     - ✅ works
     - r(log) = 0.99; calibrated except near the top of its range
   * - Local excitation ``g_EE``
     - 1
     - 🟡 partly
     - r = 0.56–0.65; calibrated, but wide intervals (trades off with ``g``)
   * - Regional noise pattern ``sigma_in_dev`` (δ)
     - 199
     - ✅ works
     - per-subject r = 0.64–0.68 across regions; calibrated (slightly
       conservative)
   * - Regional node gains ``node_gain`` (η)
     - 199
     - 🔴 weak
     - per-subject r = 0.23–0.30 on new connectomes; intervals mildly too
       narrow (86–89% coverage)

The status matches the prototype this code replaces (``whobpyt_rww_add``),
trained on the same number of simulations, and beats it for ``g``.
"""

# %%
# Imports
# -------
import io
import json
import math
import time
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from whobpyt.analysis import BOLD_SUMMARY_NAMES, bold_node_summaries
from whobpyt.core import Param
from whobpyt.datasets.fetchers import fetch_egschaefer200sc
from whobpyt.models import WongWang
from whobpyt.simulate import ConnectomePrior, Simulator

t_start = time.time()

# %%
# The model and its 401 unknowns
# ------------------------------
# The connectomes are the Schaefer-200 structural connectivity used by the
# benchmark: a group template and the matrices of the 180 training subjects
# of the benchmark (downloaded once, about 10 MB).
d = np.load(Path(fetch_egschaefer200sc()) / "sc.npz")
template = d["template"].astype(np.float64)
pool = d["sc"][d["train"]].astype(np.float64)
N = template.shape[0]

# %%
# Per subject, NPE infers:
#
# * three **global** parameters: coupling ``g``, local excitation ``g_EE``,
#   and the noise level ``sigma_in``;
# * a **regional noise pattern** δ (``sigma_in_dev``): region *i* gets noise
#   ``sigma_in * exp(δ_i)``. δ sums to zero, so it has 199 free values
#   (prior s.d. 0.8);
# * **node gains** η (``node_gain``): the subject's connectome is the
#   template with connection *i-j* scaled by ``exp(η_i + η_j)``. This is how
#   the subject's unknown connectome enters the model (prior s.d. 0.2, 199
#   free values). What η cannot express (the connectome *residual*) is
#   treated as a nuisance and marginalised.
#
# The values below are the reference point of the experiment.
model = WongWang(
    template,
    params=dict(g=50.0, g_EE=2.0, sigma_in=0.02, sigma_out=0.021,
                node_gain=Param.sum_zero(N, 0.2), sigma_in_dev=Param.sum_zero(N, 0.8)),
    dt=0.048, sample_period=0.72)

# %%
# NPE does not see the BOLD directly but **1,612 summary statistics**
# (:func:`~whobpyt.analysis.bold_node_summaries`): 12 global ones
# (autocorrelation, FC distribution, FC-SC similarity) and, per region, its
# mean FC, its autocorrelation at lags 1-5, the correlation of its FC row
# with its SC row, and its SC-weighted FC strength.
blocks = {"mean FC": 12, "autocorr. lag 1": 12 + N, "FC-SC r": 12 + 6 * N,
          "SC-weighted FC": 12 + 7 * N}


def features(result):
    return bold_node_summaries(torch.as_tensor(result["bold"]), template,
                               sc_weighted=True).double().numpy()


# %%
# Experiment: change one unknown at a time
# ----------------------------------------
# We simulate 16 independent 20-minute scans at the reference point, then
# the same 16 scans (same noise) with **one unknown moved by one prior
# standard deviation**:
#
# * ``g`` by 23 (prior range 10-90), ``g_EE`` by 0.69 (range 0.8-3.2),
#   ``sigma_in`` by a factor of 1.6 (log-uniform on 0.01-0.05);
# * δ and η: a random pattern over the 200 regions, drawn from their priors;
# * the connectome residual: another subject's connectome with its node
#   gains removed (the part NPE cannot infer and must average over).
#
# For every statistic, the shift of its mean is divided by its standard
# deviation across the 16 reference scans: a shift of 1 is as large as the
# run-to-run noise of a single scan.
S = 16
gen = torch.Generator().manual_seed(1)


def sum_zero_draw(sd):
    e = sd * torch.randn(N, generator=gen)
    return e - e.mean()


delta, eta = sum_zero_draw(0.8), sum_zero_draw(0.2)
other = ConnectomePrior(template, pool=pool, sig_xi=0.0).sample(1, gen)
a = other["node_gain"][0].double()
residual = (other["sc"][0].double() * torch.exp(-(a[:, None] + a[None, :]))).float()

conditions = {
    "reference": {},
    "g": {"g": 50.0 + 80 / math.sqrt(12)},
    "g_EE": {"g_EE": 2.0 + 2.4 / math.sqrt(12)},
    "sigma_in": {"sigma_in": 0.02 * math.exp(math.log(5) / math.sqrt(12))},
    "δ (regional noise)": {"sigma_in_dev": delta},
    "η (node gains)": {"node_gain": eta},
    "connectome residual": {"sc": residual},
}
sim = Simulator(model, window=200)
F = {}
for name, v in conditions.items():
    vals = {k: torch.as_tensor(x, dtype=torch.float32).expand(S, *torch.as_tensor(x).shape)
            for k, x in v.items()}
    F[name] = features(sim.run(n_samples=1200, warmup=100, seed=7, batch=S,
                               values=vals or None, record=["bold"]))
print(f"{len(conditions) * S} simulations of 200 regions in {time.time() - t_start:.0f} s")

ref_mean, ref_sd = F["reference"].mean(0), F["reference"].std(0)
z = {k: (F[k].mean(0) - ref_mean) / ref_sd for k in conditions if k != "reference"}

# %%
# **How much does each unknown move the data?** The bars show the
# root-mean-square shift over all 1,612 statistics, in units of single-scan
# noise. For the regional unknowns the right panel divides this by
# :math:`\sqrt{199}`, as their effect has to be shared among 199 values.
# (The dashed line is the noise of one scan.)
names = list(z)
total = np.array([np.sqrt(np.sum(z[k] ** 2)) for k in names])
per_value = total / np.array([1, 1, 1, math.sqrt(199), math.sqrt(199), math.sqrt(199)])
colors = ["C0", "C0", "C0", "C2", "C3", "0.6"]
ypos = np.arange(len(names))[::-1]          # first name at the top
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for a_, vals, title in ((ax[0], total, "Whole effect"),
                        (ax[1], per_value[:-1], "Per inferred value")):
    a_.barh(ypos[:len(vals)], vals, color=colors[:len(vals)])
    a_.axvline(1, color="k", lw=0.8, ls="--")
    a_.set(xscale="log", title=title, xlabel="shift / single-scan noise")
    for y, v in zip(ypos, vals):
        a_.text(v * 1.08, y, f"{v:.1f}", va="center", fontsize=8)
ax[0].set_yticks(ypos, names)
fig.tight_layout()

# %%
# The three global parameters each move the statistics by nearly 100 times
# the noise of one scan, so a single scan pins them down. The regional noise
# pattern δ moves them even more: about 30 noise units *per region*. Node
# gains η manage about 1 noise unit per region: **no more than the noise of
# one scan**. That is most of the story of what NPE can and cannot recover.
#
# The connectome residual (grey) moves the statistics less than η does. So
# the unknown connectome is not what hides η; the weakness of η's own effect
# is.
#
# Seeing it region by region
# --------------------------
# Plot each region's prior draw against the change in that region's mean FC.
# Left: in a single scan, which is all NPE gets for one subject. Right:
# averaged over the 16 scans, which removes most of the noise.
mfc = slice(blocks["mean FC"], blocks["mean FC"] + N)
fig, ax = plt.subplots(2, 2, figsize=(9, 7), sharex="row")
for row, (name, x) in enumerate((("δ (regional noise)", delta), ("η (node gains)", eta))):
    one = (F[name][0, mfc] - ref_mean[mfc]) / ref_sd[mfc]
    avg = z[name][mfc]
    for col, (y, label) in enumerate(((one, "one scan"), (avg, "average of 16 scans"))):
        r = np.corrcoef(x, y)[0, 1]
        ax[row, col].scatter(x, y, s=8, color="C2" if row == 0 else "C3", alpha=0.7)
        ax[row, col].set(title=f"{name}: {label}, r = {r:.2f}",
                         xlabel=f"{name.split()[0]} of the region (prior draw)",
                         ylabel="change in mean FC (noise s.d.)")
fig.tight_layout()

# %%
# δ is visible in a single scan (r ≈ −0.85): more noise in a region lowers its
# correlation with the rest of the brain. η has a clean signature (r > 0.9)
# once 16 scans are averaged, but in one scan it is mostly noise (r ≈ 0.2).
# This is the r that NPE reaches for η in the benchmark below. To recover
# η per subject you would need much more data per subject (several hours of
# scanning) or a statistic that is more sensitive to η.
#
# Why ``g_EE`` is harder than ``g``
# ---------------------------------
# Both parameters move the data a lot, but **in almost exactly the same
# direction**: raising either one changes every statistic in the same way
# (below, the 12 global ones). The data therefore pin down a combination of
# the two much better than each one separately. ``g`` has the wider prior and
# some effects of its own (on the regional statistics), so it comes out
# well; ``g_EE`` keeps a wide posterior.
cos = float(z["g"] @ z["g_EE"] / np.linalg.norm(z["g"]) / np.linalg.norm(z["g_EE"]))
fig, ax = plt.subplots(figsize=(10, 3.4))
xpos = np.arange(12)
ax.bar(xpos - 0.2, z["g"][:12], 0.4, label="g + 1 prior s.d.")
ax.bar(xpos + 0.2, z["g_EE"][:12], 0.4, label="g_EE + 1 prior s.d.")
ax.set_xticks(xpos, BOLD_SUMMARY_NAMES, rotation=35, ha="right", fontsize=8)
ax.set(ylabel="shift / single-scan noise",
       title=f"Effects of g and g_EE on the 12 global statistics (cosine similarity "
             f"over all statistics {cos:.2f})")
ax.legend()
fig.tight_layout()

# %%
# Benchmark results
# -----------------
# The benchmark trained the estimator on banks of 39k, 78k and 195k
# simulations (each with its own connectome drawn from the 180 training
# subjects), with two feature sets: the 1,612 statistics above ("v2") and
# v2 plus 500 principal components of the full FC matrix ("PCA"). Its
# results file (0.6 MB) holds only synthetic quantities. No connectome or
# node-gain vector is stored.
#
# Test sets:
#
# * **calibration**: 4,096 new draws from the prior;
# * **cohort**: 50 simulated subjects whose connectomes come from the
#   training subjects;
# * **new connectomes**: the 20 *held-out* subjects' own connectomes (3
#   simulations each), the realistic case of a new person.
#
# (The results file lives in the repository; outside it, for example in
# Colab, it is downloaded from GitHub.)
RESULTS = "benchmarks/results/rww200/figdata.npz"
RESULTS_URL = f"https://raw.githubusercontent.com/JohnGriffiths/whobpyt/overhaul/{RESULTS}"


def load_results():
    here = [Path.cwd(), Path.cwd().parent]
    if "__file__" in globals():
        here.insert(0, Path(__file__).resolve().parent.parent)
    for root in here:
        if (root / RESULTS).exists():
            return np.load(root / RESULTS)
    with urllib.request.urlopen(RESULTS_URL) as f:
        return np.load(io.BytesIO(f.read()))


R = load_results()
ev = {(t, n): json.loads(str(R[f"{t}_n{n}_eval"])) for t in ("v2", "pca500")
      for n in (40, 80, 200)}

# %%
# More simulations, better posteriors
# ++++++++++++++++++++++++++++++++++++
# Left: validation loss (negative log posterior density of held-out
# simulations; lower is better) during training. Right: recovery on the
# cohort as the bank grows. ``g`` is already good with 39k simulations;
# ``g_EE`` and δ keep improving up to 195k. η stays weak however many
# simulations are used, because the limit is the data, not the estimator
# (see the experiment above).
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for n, c in ((40, "C0"), (80, "C1"), (200, "C2")):
    v = R[f"v2_n{n}_val_nll"]
    ax[0].plot(v, color=c, label=f"{round(int(R[f'v2_n{n}_n_train']) / 1000)}k simulations")
ax[0].axhline(332.5, color="k", ls=":", lw=1, label="prototype (195k)")
ax[0].set(xlabel="epoch", ylabel="validation loss", ylim=(310, 520), title="Training (v2)")
ax[0].legend()
ntrain = [int(R[f"v2_n{n}_n_train"]) / 1000 for n in (40, 80, 200)]
curves = {"g (r)": lambda e: e["cohort"]["g"]["r"],
          "g_EE (r)": lambda e: e["cohort"]["g_EE"]["r"],
          "δ (median r)": lambda e: e["cohort"]["sigma_in_dev"]["r_within_median"],
          "η (median r)": lambda e: e["cohort"]["node_gain"]["r_within_median"]}
for (label, f), c in zip(curves.items(), ("C0", "C1", "C2", "C3")):
    ax[1].plot(ntrain, [f(ev["v2", n]) for n in (40, 80, 200)], "o-", color=c, label=label)
ax[1].set_xscale("log")
ax[1].minorticks_off()
ax[1].set(xticks=ntrain, xticklabels=[f"{n:.0f}k" for n in ntrain], xlabel="training simulations", ylabel="recovery", ylim=(0, 1),
          title="Recovery on the cohort (v2)")
ax[1].legend(fontsize=8)
fig.tight_layout()

# %%
# Global parameters: truth against estimate
# ++++++++++++++++++++++++++++++++++++++++++
# Posterior means for the 4,096 calibration draws (195k simulations, v2).
# ``g`` and ``sigma_in`` fall close to the diagonal. ``g_EE`` is informative
# but spread out, as the experiment predicted.
t = "v2"
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for a_, k, lim, log in ((ax[0], "g", (10, 90), False), (ax[1], "g_EE", (0.8, 3.2), False),
                        (ax[2], "sigma_in", (0.01, 0.05), True)):
    x, y = R[f"{t}_sbc_{k}_truth"], R[f"{t}_sbc_{k}_mean"]
    r = np.corrcoef(np.log(x), np.log(y))[0, 1] if log else np.corrcoef(x, y)[0, 1]
    cover = np.mean((x >= R[f"{t}_sbc_{k}_q05"]) & (x <= R[f"{t}_sbc_{k}_q95"]))
    a_.scatter(x, y, s=2, alpha=0.25)
    a_.plot(lim, lim, "k--", lw=0.8)
    a_.set(xlim=lim, ylim=lim, xlabel="true value", ylabel="posterior mean",
           title=f"{k}: r = {r:.2f}, 90% coverage {cover:.2f}")
    if log:
        a_.set(xscale="log", yscale="log")
fig.tight_layout()

# %%
# Are the posteriors honest?
# ++++++++++++++++++++++++++
# For each test draw, the rank of the truth among the posterior samples. A
# calibrated estimator gives a flat histogram (dashed line): its 90%
# intervals then contain the truth 90% of the time. A U-shape means
# intervals that are too narrow (overconfident), a hump means too wide.
fig, ax = plt.subplots(1, 5, figsize=(14, 2.8), sharey=True)
for a_, k in zip(ax[:3], ("g", "g_EE", "sigma_in")):
    a_.hist(R[f"{t}_sbc_{k}_rank"], bins=20, range=(0, 1), density=True, color="C0")
    a_.set_title(k)
for a_, k, label, c in ((ax[3], "delta", "δ (all regions)", "C2"),
                        (ax[4], "eta", "η (all regions)", "C3")):
    h = R[f"{t}_sbc_rankhist_{k}"]
    a_.bar(np.linspace(0.025, 0.975, 20), h / h.sum() * 20, width=0.05, color=c)
    a_.set_title(label)
for a_ in ax:
    a_.axhline(1, color="k", ls="--", lw=0.8)
    a_.set_xlabel("rank of truth")
ax[0].set_ylabel("density")
fig.tight_layout()

# %%
# * ``g`` and ``g_EE``: close to flat (coverage 0.95 and 0.92). The dip at
#   the left of ``g`` comes from the lower edge of its prior.
# * ``sigma_in``: calibrated overall (0.91), but the spike at the right
#   shows that when the true noise is near the top of its range (0.05) the
#   posterior sits slightly too low.
# * δ: a hump, so its intervals are a little too *wide* (0.93-0.94): safe.
# * η: U-shaped, so its intervals are a little too *narrow* (0.86 for
#   nominal 0.90). Another reason not to over-read the node gains.
#
# The regional noise pattern of one subject
# ++++++++++++++++++++++++++++++++++++++++++
# δ for one calibration draw, region by region (sorted by the true value),
# with the posterior mean and ±1 posterior s.d.
dt, dm, ds = (R[f"{t}_example_delta_{q}"] for q in ("truth", "mean", "sd"))
o = np.argsort(dt)
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.fill_between(np.arange(N), (dm - ds)[o], (dm + ds)[o], color="C2", alpha=0.25,
                label="posterior ±1 s.d.")
ax.plot(dm[o], color="C2", lw=1, label="posterior mean")
ax.plot(dt[o], "k", lw=1.5, label="truth")
ax.set(xlabel="region (sorted by true δ)", ylabel="δ (log noise deviation)",
       title=f"Regional noise of one simulated subject: r = {np.corrcoef(dt, dm)[0, 1]:.2f}")
ax.legend()
fig.tight_layout()

# %%
# Node gains: the trap of memorised connectomes
# ++++++++++++++++++++++++++++++++++++++++++++++
# Adding 500 principal components of the FC matrix (PCA) seems to more than
# double η recovery on the cohort. On the held-out subjects' connectomes, it
# barely helps. The cohort's connectomes come from the training subjects:
# with the full FC pattern the estimator learns to *recognise which training
# subject's connectome it is* and recalls its node gains. That does not
# transfer to a new person. Judge regional connectome estimates only on new
# connectomes.
fig, ax = plt.subplots(figsize=(8, 3.8))
groups = [("v2", "cohort"), ("v2", "realsc"), ("pca500", "cohort"), ("pca500", "realsc")]
data = [R[f"{t_}_{s}_r_eta"] for t_, s in groups]
bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False)
for patch, (t_, s) in zip(bp["boxes"], groups):
    patch.set_facecolor("C3" if s == "cohort" else "0.75")
for i, x in enumerate(data):
    ax.scatter(np.full(len(x), i + 1) + 0.12 * np.random.default_rng(i).standard_normal(len(x)),
               x, s=6, color="k", alpha=0.4, zorder=3)
ax.set_xticks([1, 2, 3, 4], ["v2\ncohort (training\nconnectomes)", "v2\nnew connectomes",
                             "PCA\ncohort (training\nconnectomes)", "PCA\nnew connectomes"])
ax.set(ylabel="η recovery per subject (r)", title="Node-gain recovery: memorisation vs new people")
ax.axhline(0, color="k", lw=0.6)
fig.tight_layout()

# %%
# Summary
# -------
# * **Use** the global parameters (``g``, ``sigma_in``, and ``g_EE`` with its
#   wider interval) and the regional noise pattern δ. They move the data
#   far more than the noise of one scan, and NPE recovers them with
#   calibrated uncertainty.
# * **Do not over-read** per-region node gains η from a single 20-minute scan.
#   Their effect is below single-scan noise, so the posterior stays close
#   to the prior (posterior s.d. 70-75% of the prior s.d.). Treat η as a
#   nuisance that absorbs connectome differences.
# * **Bank size** matters most for ``g_EE``: use about 200k simulations for
#   200 regions. The global parameters are already good with 40k.
# * **Test on new connectomes.** Cohort tests that reuse the training
#   subjects' connectomes overstate regional recovery.
#
# To reproduce the benchmark: ``benchmarks/rww200.py`` (simulation bank,
# training, evaluation; Slurm commands in ``benchmarks/README.md``). For
# the method on a smaller problem, see :ref:`ex-fmri-npe`.
print(f"total run time {time.time() - t_start:.0f} s")
plt.show()
