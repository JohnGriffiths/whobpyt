.. _cookbook:

Cookbook
========

Short recipes for common WhoBPyT tasks. For complete, runnable walkthroughs,
start with :ref:`ex-getting-started` and :ref:`ex-api-tour`. For real data, see
:ref:`ex-tmseeg` (TMS-EEG) and :ref:`ex-fmri-npe` (resting fMRI).

The recipes use the current API (``whobpyt.core``, ``models``, ``simulate``,
``inference``). The legacy API (``ModelFitting``, ``JansenRitModel``,
``Parameter``) still works and is listed under :ref:`legacy-api`; the last
recipe shows how to move a legacy model over.

.. tip::

   The recipes build on each other and assume you have a connectome
   ``sc``, a distance matrix ``dist`` and a lead field ``lead_field``. To try
   them without any data, use the toy network:

   .. code-block:: python

      import numpy as np
      from whobpyt.io import toy_network
      from whobpyt.models import JansenRit

      net = toy_network(n_nodes=20, n_channels=8)
      sc, dist, lead_field = net["sc"], net["dist"], net["lead_field"]

.. contents:: Recipes
   :local:
   :depth: 1


Check your installation
-----------------------

.. code-block:: python

   import torch
   import whobpyt
   from whobpyt.models import MODELS

   print("PyTorch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
   print("models:", list(MODELS))

The command line gives the same information as JSON (convenient for scripts
and agents): ``whobpyt info --model jansen_rit``.


Download the example datasets
-----------------------------

Each example has a fetcher in ``whobpyt.datasets.fetchers``. Data are
downloaded once and reused after that. Each fetcher returns the path of the
folder it downloaded.

.. code-block:: python

   from whobpyt.datasets.fetchers import fetch_egtmseeg

   data_dir = fetch_egtmseeg()                          # default location
   data_dir = fetch_egtmseeg(dest_folder="/data/wbm")   # custom location
   data_dir = fetch_egtmseeg(redownload=True)           # force a fresh copy

The default location is ``~/.whobpyt/data``. Some datasets are several GB,
so to keep them off a small home directory set the ``WHOBPYT_DATA``
environment variable (for example ``export WHOBPYT_DATA=/scratch/whobpyt``)
before starting Python. :doc:`/documentation/about/datasets` lists every
fetcher and what it downloads.


Make a parameter fixed or fitted
--------------------------------

A plain number is fixed. A :class:`~whobpyt.core.Param` with ``fit=True`` is
estimated. Its ``constraint`` maps an unconstrained "raw" value, which is
what the optimiser and posteriors work on, to the parameter value. Its
``prior`` is on the value.

.. code-block:: python

   import numpy as np
   from whobpyt.core import Interval, LogNormal, Param, Positive, Uniform

   params = dict(
       A=3.25,                                                  # fixed
       a=Param(100.0, fit=True, constraint=Positive(),          # fitted on a log scale,
               prior=LogNormal(np.log(100), 0.2)),              # prior median 100, ~20% s.d.
       g=Param(50.0, fit=True, constraint=Interval(10, 90),     # fitted inside a box
               prior=Uniform(10, 90)),
   )
   model = JansenRit(sc, dist, lead_field, params=params)
   for row in model.params.summary():
       print(row["name"], row["value"], "fitted" if row["fit"] else "fixed")

Anything you don't pass keeps the model's default (see
``whobpyt.models.jansen_rit.DEFAULTS``). Positive parameters fit best on a log
scale (``Positive()`` with a ``LogNormal`` prior): the learning rate then acts
as a relative step.


Choose which regions are stimulated
-----------------------------------

Stimuli have shape ``(1, regions, samples, steps_per_sample)``. Build them with
:mod:`whobpyt.simulate.stimuli`:

.. code-block:: python

   from whobpyt.simulate import stimuli

   stim = stimuli.pulse(model, n_samples=600, onset=100, duration=5, amplitude=100.0,
                        nodes={12: 1.0, 13: 0.5})      # region -> weight; None = all
   stim.shape                                          # (1, 20, 600, 10)

For Jansen-Rit the input is also scaled by the per-region gain ``ki``.
``k * ki`` multiplies the stimulus, so a TMS target map can go in ``ki``:
``params=dict(ki=stim_weights, ...)``. Legacy ``(regions, steps, samples)``
arrays convert with ``whobpyt.compat.stimulus_from_legacy(u)``.


Simulate, and sweep parameters in one batch
-------------------------------------------

.. code-block:: python

   from whobpyt.simulate import Simulator

   sim = Simulator(model)
   res = sim.run(n_samples=600, stimulus=stim, warmup=2000, seed=0)
   eeg = res["eeg"]                 # (batch, channels, samples), numpy
   trials = sim.run(n_samples=600, stimulus=stim, warmup=2000, seed=0, batch=16)
   evoked = trials["eeg"].mean(0)   # 16 independent noise realisations, averaged

   sweep = sim.sweep({"g": [20, 50, 100], "a": [90, 110]}, n_samples=600,
                     stimulus=stim, warmup=2000, seed=0)   # 6 simulations at once
   sweep.meta["grid"]                                       # parameter set of each row

``Simulator.run`` returns a :class:`~whobpyt.simulate.SimulationResult`;
index it by output name to get a NumPy array. Any parameter can be batched
by passing ``values={name: (B, ...)}`` to ``run``: posterior draws,
multi-start fits and sweeps all use this.


Prepare EEG data from MNE
-------------------------

Data are plain arrays of shape ``(channels, samples)``, at the model's
sampling rate (1 kHz for ``JansenRit`` by default):

.. code-block:: python

   import mne

   epochs = mne.read_epochs("sub-01-epo.fif").crop(-0.1, 0.3)
   single = epochs.get_data()                     # (trials, channels, samples)
   scale = 4 / np.abs(single.mean(0)).max()       # put on a convenient scale
   single = single * scale
   evoked = single.mean(0)                        # the fitting target

Keep the single trials. They give the noise model for the likelihood
(next recipe).


Fit an evoked response, with a posterior
----------------------------------------

The benchmarked recipe (``benchmarks/README.md``):

.. code-block:: python

   from whobpyt.inference import Fitter, GaussianTimeSeries, NoiseWhitener, laplace

   # noise model: temporal and spatial correlations of the trial-to-trial residuals
   W = NoiseWhitener.from_trials(single)          # or NoiseWhitener.from_model(model, ...)
   objective = GaussianTimeSeries(sigma=1.0, whiten=W)

   fitter = Fitter(model, objective, lr=0.01, n_noise=8)
   result = fitter.fit(evoked, stimulus=stim, epochs=40, window=100,
                       warmup=2000, rewarmup=400)

   post = laplace(model, objective, evoked, window=100, stimulus=stim, warmup=2000,
                  n_noise=128, refine=5, apply=True)
   for row in post.summary():
       print(row["name"], row["mean"], row["std"], row["q2.5"], row["q97.5"])

* ``n_noise=8`` simulates an 8-member noise ensemble per step and compares its
  mean with the data. This removes the bias toward noise-suppressing parameters.
* ``laplace(refine=5, apply=True)`` takes Newton steps to the exact optimum,
  writes it into ``model``, and returns a Gaussian posterior with
  correlations (``post.correlation``).
* ``n_starts=4`` in ``Fitter`` runs several starting points as one batch.


Fit resting-state fMRI (neural posterior estimation)
----------------------------------------------------

Point-by-point time-series fits do not work for noise-driven resting
activity. Use summary statistics and NPE (:ref:`ex-fmri-npe`):

.. code-block:: python

   from whobpyt.analysis import bold_summaries
   from whobpyt.inference import simulate_bank, train_flow
   from whobpyt.models import WongWang

   rww = WongWang(template_sc, params=dict(        # template_sc: (regions, regions)
       g=Param(50.0, fit=True, constraint=Interval(10, 90), prior=Uniform(10, 90)),
       g_EE=Param(2.0, fit=True, constraint=Interval(0.8, 3.2), prior=Uniform(0.8, 3.2))))
   summary = lambda out: bold_summaries(out["bold"], template_sc)

   theta, x = simulate_bank(rww, ["g", "g_EE"], summary, 20000, n_samples=1200,
                            warmup=100)                     # once, from the prior
   estimator = train_flow(theta, x, n_ensemble=5)
   estimator.save("rww_npe.pt")

   # subject_bold: (regions, TRs), the same length as the simulations
   post = estimator.posterior(rww.params, ["g", "g_EE"],
                              summary({"bold": subject_bold[None]})[0])
   post.summary()                                  # mean, s.d. and 95% interval

The estimator is amortised: apply it to every subject without simulating
again. Reload it with ``NPEEstimator.load("rww_npe.pt")``. Building the bank
is the expensive step (about 10 minutes for 20,000 simulations on one
24-CPU node, see ``benchmarks/README.md``).


Track convergence
-----------------

.. code-block:: python

   import matplotlib.pyplot as plt
   from whobpyt.inference import EarlyStopping

   plt.plot(result.loss)                            # loss per epoch (best start)
   plt.plot(np.asarray(result.history["params"]["a"]))   # (epochs, n_starts)

``Fitter(callbacks=[EarlyStopping(patience=5)])`` stops when the loss has
stopped improving.


Save and reload
---------------

.. code-block:: python

   import json
   from pathlib import Path
   from whobpyt.core import ParameterSet
   from whobpyt.simulate import SimulationResult

   result.save("sub-01_fit")                        # history + summary, JSON
   res.save("sub-01_sim")                           # SimulationResult: .npz + .json
   Path("sub-01_params.json").write_text(json.dumps(model.params.spec()))  # values, priors

   res = SimulationResult.load("sub-01_sim")
   spec = json.loads(Path("sub-01_params.json").read_text())
   model = JansenRit(sc, dist, lead_field, params=ParameterSet.from_spec(spec))

The same steps can be driven by a YAML config from the command line:
``whobpyt fit configs/jr_toy_fit.yaml --out runs/jr_fit``.


Plot simulated EEG with MNE
---------------------------

Wrap a simulation in an ``Evoked`` with the empirical channel info to use
MNE's plotting functions, such as topographic maps. The model's lead field
must have one row per channel of ``epochs``, in the same order:

.. code-block:: python

   sim = mne.EvokedArray(res["eeg"][0] / scale, epochs.info, tmin=-0.1)
   sim.plot_joint()


Move a legacy model over
------------------------

A fitted legacy ``JansenRitModel`` (for example inside a saved
``ModelFitting`` pickle) converts in one call, parameters, priors and
connection gains included. With default options the new model gives the
same numbers as the old one:

.. code-block:: python

   import pickle
   from whobpyt.compat import stimulus_from_legacy

   with open("Subject_1_low_voltage_fittingresults_stim_exp.pkl", "rb") as f:
       fit = pickle.load(f)                       # a legacy ModelFitting object
   model = JansenRit.from_legacy(fit.model)

   u = np.zeros((model.n_nodes, 10, 400))         # legacy (regions, steps, samples)
   u[:, :, 100:110] = 1.0
   stim = stimulus_from_legacy(u)                 # -> (1, regions, samples, steps)

Legacy priors are kept on the raw (log) scale; the legacy prior penalty's
ReLU and learned prior precisions are not carried over (see
:meth:`~whobpyt.models.JansenRit.from_legacy`).
