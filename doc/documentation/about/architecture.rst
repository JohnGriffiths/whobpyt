.. _architecture:

Code architecture
=================

WhoBPyT is organised around a few interchangeable building blocks. Fitting
a model means choosing one of each:

.. list-table::
   :header-rows: 1
   :widths: 22 24 54

   * - Building block
     - Sub-package
     - Role
   * - Parameters
     - ``whobpyt.core``
     - ``Param``: a value, whether it is fitted, a constraint (raw ↔ value
       map) and a prior. ``ParameterSet`` holds a model's parameters and
       turns them into batched value dictionaries.
   * - Model
     - ``whobpyt.models``
     - Simulates brain activity: a neural mass per region, coupled through
       the connectome, plus the measurement model (lead field for EEG,
       Balloon-Windkessel for BOLD). ``JansenRit``, ``WongWang``,
       ``LinearNetwork``.
   * - Simulator
     - ``whobpyt.simulate``
     - Runs a model for any number of samples, batches of parameter sets or
       noise realisations, and stimuli. Returns a ``SimulationResult``.
   * - Objective
     - ``whobpyt.inference.objectives``
     - Scores simulated against observed data: Gaussian (optionally
       whitened) time-series likelihood, FC, PSD.
   * - Inference
     - ``whobpyt.inference``
     - ``Fitter`` (MAP / loss minimisation), ``laplace`` and
       ``VariationalFitter`` (Gaussian posteriors), ``npe`` (neural
       posterior estimation from simulations).

How these work internally (integration, delays, the windowed loop, noise
ensembles, posteriors) is described on the :doc:`implementation` page.


Typical workflow
----------------

Given a connectome ``sc``, distances ``dist`` and a lead field
``lead_field``, single EEG trials ``trials`` (trials × channels × samples)
and their average ``evoked``:

.. code-block:: python

   import numpy as np
   from whobpyt.core import LogNormal, Param, Positive
   from whobpyt.inference import Fitter, GaussianTimeSeries, NoiseWhitener, laplace
   from whobpyt.models import JansenRit
   from whobpyt.simulate import Simulator, stimuli

   model = JansenRit(sc, dist, lead_field, params=dict(                  # what to fit
       a=Param(100.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(100), 0.2))))
   stim = stimuli.pulse(model, 600, onset=100, duration=5, amplitude=100.0, nodes=0)

   sim = Simulator(model).run(n_samples=600, stimulus=stim, warmup=2000)  # simulate

   objective = GaussianTimeSeries(whiten=NoiseWhitener.from_trials(trials))
   Fitter(model, objective, lr=0.01, n_noise=8).fit(evoked, stimulus=stim, epochs=40,
                                                    window=100, warmup=2000, rewarmup=400)
   posterior = laplace(model, objective, evoked, window=100, stimulus=stim, warmup=2000,
                       n_noise=128, refine=5, apply=True)

See :ref:`ex-getting-started` for a complete, runnable version, and the
:ref:`cookbook` for short recipes.


Design rules
------------

These rules are what make the pieces interchangeable. ``AGENTS.md`` in the
repository lists them for contributors.

Batch dimension everywhere
   Parameter values reach a model as ``{name: (B, *shape)}``, states are
   ``(B, regions, ...)``, outputs ``(B, channels, samples)`` and objectives
   return ``(B,)``. The batch carries multi-start fits, noise ensembles,
   posterior draws and parameter sweeps, so they all cost one simulation.
   Batch members never interact; every model has a test for this.

Models are functional in their parameters
   ``forward(state, n_samples, stimulus, values, generator)`` returns
   ``(outputs, new_state)`` and reads parameters only from ``values``.
   The same model therefore serves simulation, fitting, sampling and sweeps.

Raw and value spaces
   Optimisers and posteriors act on unconstrained *raw* tensors. A
   parameter's constraint maps raw to value (``Positive``: exp;
   ``Interval``: scaled sigmoid). Priors are on the value, with the
   Jacobian added automatically.

Seeded randomness
   All noise comes from a ``torch.Generator`` passed in, so runs and
   gradients are reproducible, and fits can hold noise fixed.


What's included
---------------

Models (``whobpyt.models``)
   ``JansenRit`` (M/EEG): three-population Jansen-Rit with distance-dependent
   delays (integer ``'legacy'`` or differentiable ``'linear'``), connection
   gains, and a lead field. With default options it reproduces the
   legacy ``JansenRitModel`` exactly.
   ``WongWang`` (fMRI): reduced Wong-Wang with Balloon-Windkessel BOLD, as in
   Griffiths et al. (2022), plus per-region and per-connection log gains.
   ``LinearNetwork``: a stochastic linear network for testing and teaching.

Inference (``whobpyt.inference``)
   ``Fitter``, ``laplace``, ``VariationalFitter``, built-in NPE
   (``simulate_bank``, ``train_flow``, ``NPEEstimator``), adapters for the
   ``sbi`` package, objectives, and ``NoiseWhitener`` (a correlated-noise
   model for time-series likelihoods).

Analysis (``whobpyt.analysis``)
   Differentiable FC, PSD, and BOLD summary statistics.

Configs and command line (``whobpyt.io``, ``whobpyt`` CLI)
   YAML/JSON run configs (``whobpyt simulate|fit config.yaml``) and JSON
   model descriptions (``whobpyt info``), convenient for scripts and agents.

Legacy API and published code
   ``whobpyt.datatypes``, ``whobpyt.optimization``, ``whobpyt.run`` and
   ``JansenRitModel`` are the original API, kept working (see
   :ref:`legacy-api`). ``whobpyt.archive`` keeps the original code of published
   papers (Griffiths 2022, Momi 2023 and 2025, Ismail 2026). Their replications
   in the examples gallery use it to reproduce the published results exactly.


Extending WhoBPyT
-----------------

A new model subclasses :class:`whobpyt.models.NeuralMassModel`, sets
``state_names``, ``output_names`` and ``model_name``, implements
``initial_state`` and ``forward`` following the rules above, and is
registered in ``whobpyt.models.MODELS``. Its tests check shapes, determinism,
gradient flow and batch independence. Copy the existing ones in ``tests/``.

A new objective subclasses :class:`whobpyt.inference.Objective` and implements
``forward(outputs, target) -> (B,)``. If it is a proper negative
log-likelihood, set ``is_likelihood = True``; posteriors are calibrated only
then. If it is a sum of squared residuals, implement ``residual`` so
``laplace`` can use the fast Gauss-Newton curvature.
