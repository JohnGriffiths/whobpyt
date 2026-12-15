"""
.. _ex-api-tour:

==================================================================
Tour of the new API: simulate, sweep, fit, and get posteriors
==================================================================

A quick tour of the ``whobpyt.core`` / ``models`` / ``simulate`` /
``inference`` API on a toy 6-region Jansen-Rit network. It runs on a laptop
CPU in a few minutes and needs no downloads.

You will:

1. declare parameters (fixed or fitted, with constraints and priors),
2. simulate an evoked response and run a batched parameter sweep,
3. fit two parameters by multi-start MAP estimation,
4. get a posterior with the Laplace approximation and with variational
   inference, and draw posterior predictive simulations.

The toy anatomy and synthetic target are for demonstration only.
"""

# %%
# Imports
# -------
import matplotlib.pyplot as plt
import numpy as np
import torch

from whobpyt.core import LogNormal, Param, Positive
from whobpyt.inference import Fitter, GaussianTimeSeries, VariationalFitter, laplace
from whobpyt.io import toy_network
from whobpyt.models import JansenRit
from whobpyt.simulate import Simulator, stimuli

torch.manual_seed(0)

# %%
# A model
# -------
# Parameters not mentioned keep the legacy defaults (``whobpyt.models.
# jansen_rit.DEFAULTS``). Plain numbers are fixed; a :class:`Param` with
# ``fit=True`` is estimated. ``Positive()`` keeps rate constants positive
# during optimisation, and the log-normal priors are centred on the
# Jansen & Rit values.
net = toy_network(n_nodes=6, n_channels=4, seed=0)
fixed = dict(g=500.0, std_in=0.0, cy0=50.0, y0=-2.0, mu=1.5, ki=np.eye(6)[0])

true_model = JansenRit(net["sc"], net["dist"], net["lead_field"], params=fixed)
print(true_model.params.summary()[:3])

# %%
# Simulate an evoked response
# ---------------------------
# Stimuli have shape ``(1, regions, samples, steps_per_sample)``; ``pulse``
# builds a rectangular input into region 0. ``warmup`` discards transients.
# The dynamics are noise-free here (``std_in=0``). We add Gaussian
# measurement noise of known s.d. to the "recording", so the posterior has a
# well-defined width. For noisy dynamics and trial-averaged data, see
# :ref:`ex-getting-started`.
T = 200
stim = stimuli.pulse(true_model, T, onset=20, duration=5, amplitude=1000.0, nodes=0)
sim = Simulator(true_model)
res = sim.run(n_samples=T, stimulus=stim, warmup=1000, seed=0)
clean = torch.as_tensor(res["eeg"][0])
noise_sd = float(0.2 * clean.std())
target = clean + noise_sd * torch.randn(clean.shape, generator=torch.Generator().manual_seed(1))

plt.figure(figsize=(6, 3))
plt.plot(res.time * 1000, target.T, lw=0.8)
plt.xlabel("time (ms)")
plt.ylabel("simulated EEG")
plt.title("Evoked response with measurement noise (target)")
plt.tight_layout()

# %%
# A parameter sweep is one batched simulation
# -------------------------------------------
sweep = sim.sweep({"a": [80.0, 100.0, 120.0]}, n_samples=T, stimulus=stim, warmup=1000, seed=0)
plt.figure(figsize=(6, 3))
for i, row in enumerate(sweep.meta["grid"]):
    plt.plot(sweep.time * 1000, sweep["eeg"][i, 0], label=f"a = {row['a']:.0f}")
plt.legend()
plt.xlabel("time (ms)")
plt.title("Channel 0 for three values of a")
plt.tight_layout()

# %%
# Fit a and b (multi-start MAP)
# -----------------------------
# Start away from the truth (a=100, b=50). ``n_starts=3`` optimises three
# parameter sets at once: the first from the given values, the others from
# prior draws. Each epoch re-settles the model (``rewarmup``) and fits the
# whole evoked response as one window. On a log scale (``Positive``) the
# learning rate is a relative step; 0.01 is the benchmarked default.
priors = dict(
    a=Param(85.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(100), 0.3)),
    b=Param(60.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(50), 0.3)),
)
model = JansenRit(net["sc"], net["dist"], net["lead_field"], params={**fixed, **priors})
objective = GaussianTimeSeries(sigma=noise_sd, fit_sigma=False)  # known noise s.d.
fitter = Fitter(model, objective, lr=0.01, n_starts=3)
fit = fitter.fit(target, stimulus=stim, epochs=25, window=T, warmup=1000, rewarmup=1000,
                 verbose=False)
print(fit.summary()["best_params"])

plt.figure(figsize=(6, 3))
plt.plot(np.asarray(fit.history["params"]["a"]), color="C0")
plt.plot(np.asarray(fit.history["params"]["b"]), color="C1")
plt.axhline(100, color="C0", ls=":")
plt.axhline(50, color="C1", ls=":")
plt.xlabel("epoch")
plt.title("a (blue) and b (orange) for each start; dotted = truth")
plt.tight_layout()

# %%
# Laplace posterior around the MAP estimate
# -----------------------------------------
# The curvature of the negative log posterior gives a Gaussian approximation
# with correlations. ``GaussianTimeSeries`` is a proper likelihood, so the
# uncertainty is meaningful (given the model and noise assumptions).
#
# Adam gets close to the mode but stops about one step (``lr``) away.
# ``refine=5`` first takes up to five Newton steps to the exact mode, and
# ``apply=True`` writes it back into the model. The curvature is the
# Gauss-Newton (Fisher) matrix by default (``post.info['hessian']``). For
# noisy dynamics, see the fitting recommendations in ``AGENTS.md`` (noise
# ensembles and a whitened likelihood, :class:`whobpyt.inference.NoiseWhitener`).
post = laplace(model, objective, target, window=T, stimulus=stim, warmup=1000,
               refine=5, apply=True)
print("refined estimate:", {k: round(model.params[k].value().item(), 2) for k in ("a", "b")})
for row in post.summary():
    print(row)
print("raw-space correlation:\n", post.correlation.numpy().round(2))

# %%
# Variational posterior
# ---------------------
# The same windowed loop, but each step draws parameter sets from a Gaussian
# ``q`` and maximises the evidence lower bound. ``fullrank`` captures the
# a-b correlation. ``q`` starts at the model's current values (here the
# Laplace mode), with s.d. ``init_scale`` on the raw (log) scale. Keep this
# and ``lr`` well below the expected relative posterior width: here about
# 0.3%. The two posteriors should roughly agree.
vf = VariationalFitter(model, objective, family="fullrank", n_samples=8, lr=0.005,
                       init_scale=0.005)
vf.fit(target, stimulus=stim, epochs=40, window=T, warmup=1000, rewarmup=1000, verbose=False)
for row in vf.posterior.summary():
    print(row)

# %%
# Posterior predictive simulations
# --------------------------------
# Posterior samples are value dictionaries that the Simulator accepts
# directly, so they run as one batch.
draws = vf.posterior.sample(16)
pred = Simulator(model).run(n_samples=T, stimulus=stim, warmup=1000, seed=1,
                            values={k: v.detach() for k, v in draws.items()})
plt.figure(figsize=(6, 3))
plt.plot(pred.time * 1000, pred["eeg"][:, 0].T, color="0.7", lw=0.8)
plt.plot(res.time * 1000, target[0], color="k", lw=0.8, label="target")
plt.plot(res.time * 1000, clean[0], color="r", lw=0.8, ls="--", label="noise-free")
plt.legend()
plt.xlabel("time (ms)")
plt.title("Posterior predictive, channel 0")
plt.tight_layout()
plt.show()
