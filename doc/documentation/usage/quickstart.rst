.. _quickstart:

==========
Quickstart
==========

Simulate a brain network, fit its parameters to data, and say how certain
the estimates are, in about 20 lines of Python. It runs on a laptop CPU in
a few minutes and downloads nothing.

.. code-block:: console

   $ pip install "whobpyt @ git+https://github.com/GriffithsLab/whobpyt.git"

(:doc:`Installation <installation>` has the other options.)

1. Simulate an evoked response
------------------------------

A **model** is a neural mass model on a connectome. Here: Jansen-Rit
dynamics on a random 6-region network, seen by 4 EEG channels. Plain numbers
set parameters; everything else keeps its standard value. A **stimulus** is
a short pulse into region 0, and a :class:`~whobpyt.simulate.Simulator` runs
the model, first letting it settle (``warmup``).

.. plot::
   :context: reset

   import numpy as np
   import matplotlib.pyplot as plt
   from whobpyt.io import toy_network
   from whobpyt.models import JansenRit
   from whobpyt.simulate import Simulator, stimuli

   net = toy_network(n_nodes=6, n_channels=4, seed=0)    # connectome, distances, lead field
   settings = dict(g=500.0, std_in=0.0, cy0=50.0, y0=-2.0, mu=1.5, ki=np.eye(6)[0])
   model = JansenRit(net["sc"], net["dist"], net["lead_field"], params=settings)

   stim = stimuli.pulse(model, 200, onset=20, duration=5, amplitude=1000.0, nodes=0)
   sim = Simulator(model).run(n_samples=200, stimulus=stim, warmup=300, seed=0)

   plt.figure(figsize=(7, 2.6))
   plt.axvspan(20, 25, color="0.85", label="stimulus")
   plt.plot(sim.time * 1000, sim["eeg"][0].T)
   plt.xlabel("time (ms)"); plt.ylabel("EEG (a.u.)"); plt.legend(loc="upper left")
   plt.title("Simulated evoked response, 4 channels")

``sim`` holds every output (``sim["eeg"]``, the regional states) with shape
``(batch, channels, time)``. The batch dimension is what makes the next step
one line.

2. Sweep a parameter
--------------------

``sweep`` runs a grid of parameter values as **one batched simulation**.
Here ``a``, the excitatory rate constant, sets the timescale of the response:

.. plot::
   :context: close-figs

   sweep = Simulator(model).sweep({"a": [70.0, 100.0, 130.0]}, n_samples=200,
                                  stimulus=stim, warmup=300, seed=0)

   plt.figure(figsize=(7, 2.6))
   plt.axvspan(20, 25, color="0.85")
   for i, row in enumerate(sweep.meta["grid"]):
       plt.plot(sweep.time * 1000, sweep["eeg"][i, 0], label=f"a = {row['a']:.0f}")
   plt.legend(); plt.xlabel("time (ms)"); plt.title("Channel 0 for three values of a")

3. Fit parameters to data
-------------------------

Now pretend the simulation is a recording: add measurement noise, forget
``a`` and ``b``, and estimate them. A :class:`~whobpyt.core.Param` with
``fit=True`` is estimated; it has a **constraint** (rate constants are
positive) and a **prior** (log-normal around the textbook value). The
:class:`~whobpyt.inference.Fitter` follows gradients *through the
simulation* towards the most probable values. In fifteen epochs it travels
down the long valley where ``a`` and ``b`` trade off against each other and
gets within about 5% of the answer; the next step finishes the job.

.. plot::
   :context: close-figs

   import torch
   from whobpyt.core import Param, Positive, LogNormal
   from whobpyt.inference import Fitter, GaussianTimeSeries

   clean = torch.as_tensor(sim["eeg"][0])
   noise_sd = float(0.2 * clean.std())
   data = clean + noise_sd * torch.randn(clean.shape, generator=torch.Generator().manual_seed(1))

   unknown = dict(
       a=Param(85.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(100), 0.3)),
       b=Param(60.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(50), 0.3)))
   model = JansenRit(net["sc"], net["dist"], net["lead_field"], params={**settings, **unknown})

   objective = GaussianTimeSeries(sigma=noise_sd, fit_sigma=False)   # Gaussian likelihood
   fit = Fitter(model, objective, lr=0.02).fit(data, stimulus=stim, epochs=15, window=200,
                                               warmup=300, rewarmup=300, verbose=False)

   path_a, path_b = np.ravel(fit.history["params"]["a"]), np.ravel(fit.history["params"]["b"])
   fig, ax = plt.subplots(figsize=(5, 3.4))
   ax.plot(path_a, path_b, "-o", ms=3, color="C0", label="Fitter, one dot per epoch")
   ax.plot(85, 60, "o", ms=9, mfc="none", mec="0.3", label="starting guess")
   ax.plot(100, 50, "k*", ms=14, label="true values")
   ax.set(xlabel="a", ylabel="b", title="Path of the estimate")
   ax.legend(fontsize=8)

4. Get the uncertainty
----------------------

:func:`~whobpyt.inference.laplace` polishes the estimate to the exact
optimum and fits a Gaussian posterior around it, including the correlation
between ``a`` and ``b``.

.. plot::
   :context: close-figs

   from whobpyt.inference import laplace

   post = laplace(model, objective, data, window=200, stimulus=stim,
                  warmup=300, refine=5, apply=True)
   samples = post.sample(2000)

   fig, ax = plt.subplots(figsize=(5, 3.4))
   ax.scatter(samples["a"], samples["b"], s=3, alpha=0.25, color="C0", label="posterior samples")
   ax.plot(path_a[-1], path_b[-1], "o", ms=7, color="C1", label="where the Fitter stopped")
   ax.plot(100, 50, "k*", ms=14, label="true values")
   ax.set(xlabel="a", ylabel="b", title="Posterior of a and b (zoomed in)")
   ax.legend(fontsize=8)

The posterior sits on the truth: a few Newton steps (``refine=5``) moved
the estimate from where the optimiser stopped to the exact optimum.
``post.summary()`` gives the numbers: mean, standard deviation and 95%
interval for each parameter (here about 99.7 ± 0.2 for ``a`` and
50.2 ± 0.3 for ``b``).

Where next
----------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: :fas:`rocket` Getting started
      :link: ex-getting-started
      :link-type: ref

      The same workflow explained step by step, with noisy dynamics,
      trial-averaged data and the benchmarked fitting recipe.

   .. grid-item-card:: :fas:`brain` Real data
      :link: ex-tmseeg
      :link-type: ref

      Fit a 200-region model to an empirical TMS-evoked potential.

   .. grid-item-card:: :fas:`wave-square` Resting-state fMRI
      :link: ex-fmri-npe
      :link-type: ref

      Wong-Wang + BOLD with neural posterior estimation.

   .. grid-item-card:: :fas:`star` What's new in 0.2
      :link: /documentation/whats_new
      :link-type: doc

      What changed since 0.1, and why the fits are now much better.
