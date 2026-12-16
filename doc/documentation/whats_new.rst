.. _whats-new:

==========================================
What's new: from WhoBPyT 0.1 to 0.2
==========================================

WhoBPyT 0.2 is a ground-up overhaul of how models are written, simulated and
fitted. The core idea is unchanged: neural mass models on a connectome,
written in PyTorch, with parameters estimated by gradient descent *through*
the simulation. What changes is the rest. Parameter estimates are now
**accurate and come with calibrated uncertainty**. The API is **batched and
composable**. **fMRI** is a first-class citizen, with simulation-based
inference that scales to 200 regions. Everything is **tested and
benchmarked**.

Nothing you rely on has been taken away. The 0.1 API still works,
numerically unchanged, and the code of published papers lives on in
:mod:`whobpyt.archive`.

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: :fas:`bullseye` 6–86× more accurate fits
      :link: wn-accuracy
      :link-type: ref

      Parameter-recovery error falls from 7–17% with the 0.1 fitter to
      0.1–2% on the same problems, from 6 to 200 regions.

   .. grid-item-card:: :fas:`chart-area` Posteriors, not just point estimates
      :link: wn-inference
      :link-type: ref

      Laplace, variational inference, neural posterior estimation and
      synthetic-likelihood VI, all checked for calibration.

   .. grid-item-card:: :fas:`layer-group` One batched, functional API
      :link: wn-api
      :link-type: ref

      ``Param`` → model → ``Simulator`` → ``Fitter``. Sweeps, multi-start
      fits and posterior samples all run as a single batched simulation.

   .. grid-item-card:: :fas:`brain` fMRI at 200 regions
      :link: wn-fmri
      :link-type: ref

      A reduced Wong-Wang + BOLD model with regional parameters,
      connectome priors and amortised Bayesian inference.

   .. grid-item-card:: :fas:`terminal` Configs, CLI and datasets
      :link: wn-tooling
      :link-type: ref

      Run whole experiments from a YAML file, and fetch example data with
      one call.

   .. grid-item-card:: :fas:`shield-halved` Nothing breaks
      :link: wn-compat
      :link-type: ref

      The 0.1 API is kept and tested against its own numerics; paper code
      is frozen in ``whobpyt.archive``.

.. contents:: On this page
   :local:
   :depth: 1


.. _wn-before-after:

Before and after
================

The same task in both versions: a Jansen-Rit network, fit two parameters to
an evoked EEG response, and report how certain the estimates are.

.. tab-set::

   .. tab-item:: 0.2 (new)

      .. code-block:: python

         import numpy as np
         from whobpyt.core import Param, Positive, LogNormal
         from whobpyt.models import JansenRit
         from whobpyt.simulate import stimuli
         from whobpyt.inference import Fitter, GaussianTimeSeries, laplace

         # Plain numbers are fixed; Param(..., fit=True) is estimated.
         model = JansenRit(sc, dist, lead_field, params=dict(
             a=Param(85.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(100), 0.3)),
             b=Param(60.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(50), 0.3)),
             ki=np.eye(n_regions)[0]))
         stim = stimuli.pulse(model, 600, onset=100, duration=5, amplitude=100.0, nodes=0)

         objective = GaussianTimeSeries(sigma=1.0)              # a proper likelihood
         Fitter(model, objective, lr=0.01, n_noise=8).fit(
             eeg, stimulus=stim, epochs=40, window=100, warmup=2000, rewarmup=400)
         post = laplace(model, objective, eeg, window=100, stimulus=stim,
                        warmup=2000, refine=5, apply=True)       # exact mode + posterior
         post.summary()                                          # mean, sd, intervals

   .. tab-item:: 0.1 (legacy, still works)

      .. code-block:: python

         from whobpyt.datatypes import Parameter as par, Timeseries
         from whobpyt.models.jansen_rit import JansenRitModel, JansenRitParams
         from whobpyt.optimization.custom_cost_JR import CostsJR
         from whobpyt.run import ModelFitting

         params = JansenRitParams(
             A=par(3.25), a=par(85, 100, 20, True, asRand=False),
             B=par(22),   b=par(60, 50, 10, True, asRand=False),
             g=par(100), g_f=par(10), g_b=par(10), c1=par(135), c2=par(108),
             c3=par(33.75), c4=par(33.75), std_in=par(1), vmax=par(5), v0=par(6),
             r=par(0.56), y0=par(0), mu=par(1.5), k=par(5), cy0=par(50),
             ki=par(ki0), lm=par(lm))
         model = JansenRitModel(params, node_size=n_regions, TRs_per_window=20,
                                step_size=1e-4, output_size=n_channels, tr=1e-3,
                                sc=sc, lm=lm, dist=dist,
                                use_fit_gains=False, use_fit_lfm=False)
         u = np.zeros((n_regions, 10, 600)); u[:, :, 100:105] = 100

         fit = ModelFitting(model, CostsJR(model))
         fit.train(u=u, empRecs=[Timeseries(eeg, 1e-3)], num_epochs=5,
                   TPperWindow=20, warmupWindow=20,
                   learningrate=0.5, lr_2ndLevel=0.01)
         # No uncertainty estimate.

What changed in that snippet:

* **Defaults are defaults.** Every Jansen-Rit parameter has its standard
  value; you name only what you change or fit.
* **Fitting is declared on the parameter**, with an explicit constraint and
  prior, instead of positional ``par(value, prior_mean, prior_var, fit,
  asRand)`` arguments.
* **Stimuli and outputs have documented shapes** (``(B, regions, samples,
  steps)`` and ``(B, channels, samples)``), and helpers build them.
* **The objective is a likelihood**, so the fit is a proper maximum a
  posteriori estimate and a posterior follows with one more call.


.. _wn-accuracy:

Fits you can trust
==================

Every claim on this page is backed by the benchmark suite in
``benchmarks/`` (see its ``README.md`` for protocols, all numbers and the
result files). The headline test is **parameter recovery**: simulate data
from known parameters, fit, and compare. All methods start from the same
prior means.

.. figure:: /_static/whatsnew/convergence.png
   :alt: Error during fitting, legacy versus new fitter
   :width: 100%
   :class: wn-figure

   The same four problems, the same starting point. The 0.1 fitter ends
   where it began (8.4% → 9.1% median error); the 0.2 ``Fitter`` converges to
   0.17%, before any refinement.

.. figure:: /_static/whatsnew/recovery_error.png
   :alt: Parameter recovery error, legacy versus new fitter, eight conditions
   :width: 100%
   :class: wn-figure

   Across eight benchmark conditions, from 6 toy regions to 200 regions with
   real anatomy and up to 7 fitted parameters, the error falls 6–86×. Each
   dot is one simulated subject with its own true parameters.

.. figure:: /_static/whatsnew/success_rate.png
   :alt: Share of fits within 10% of the truth
   :width: 100%
   :class: wn-figure

   A fit "succeeds" when every parameter is within 10% of the truth: 8% of
   legacy fits do, 85% of new ones. All remaining failures are the weakly
   identified feedforward gain ``g_f`` alone.

The new estimates are at the floor set by the data itself: fits started
*at the true values* do no better.

Why the old fitter fell short, and what fixed it
-------------------------------------------------

The benchmarks traced the gap to six causes. Each fix is now a default or a
one-line option.

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Problem
     - What happened
     - Fix in 0.2
   * - Step size on raw scales
     - A learning rate of 0.5 on parameters of order 100, plus the prior
       penalty, left the legacy fitter near its starting point.
     - Positive parameters are optimised on a log scale, where ``lr=0.01``
       is a 1% relative step.
   * - Noisy model vs averaged data
     - Comparing one noisy simulated trial with a trial average adds the
       model's own variance to the loss; fits drift toward
       noise-suppressing parameters (errors of 100–300%).
     - Noise ensembles with bias correction: ``Fitter(n_noise=8)``.
   * - Short windows
     - 20-sample windows give truncated, noisy gradients.
     - ``window=100`` is 5–10× more accurate; ``rewarmup`` re-settles
       the model before each recording.
   * - Adam never quite arrives
     - Adam's endpoint jitters about 1% around the optimum, many posterior
       standard deviations when data are informative.
     - ``laplace(refine=5)`` takes Newton steps to the exact mode.
   * - Overconfident likelihood
     - Treating evoked-response residuals as independent overcounts the
       information: intervals 3–30× too narrow.
     - :class:`~whobpyt.inference.NoiseWhitener` models the residual noise
       (autoregressive, time-varying, spatially correlated).
   * - Curvature biased by noise
     - At 200 regions the Gauss-Newton curvature of a noise-ensemble mean
       includes the noise itself; weakly identified directions looked ~5×
       too certain.
     - Debiased Gauss-Newton (``gn_debias=True``, default): 95% coverage
       0.71 → 0.91.

.. figure:: /_static/whatsnew/posterior_calibration.png
   :alt: Posterior calibration before and after the fixes
   :width: 100%
   :class: wn-figure

   A calibrated 95% interval contains the truth 95% of the time, and
   z-scores (error / posterior s.d.) have s.d. 1. The i.i.d. likelihood gave
   intervals up to 26× too narrow; whitening brings them to 0.7–2.0, and the
   debiased curvature fixes the 200-region case.


.. _wn-api:

A batched, functional API
=========================

The new library is organised as a pipeline of small, independent pieces.

.. code-block:: text

   whobpyt.core        Param, ParameterSet, constraints, priors
        │
   whobpyt.models      JansenRit · WongWang (+BOLD) · LinearNetwork
        │
   whobpyt.simulate    Simulator.run / .sweep, stimuli, ConnectomePrior
        │
   whobpyt.inference   Fitter · laplace · VariationalFitter · NPE · SL-VI · objectives
        │
   whobpyt.analysis    FC, PSD, BOLD summaries, goodness of fit

**A batch dimension everywhere.** Parameter values, states and outputs carry
a leading batch dimension ``B``. One simulation call can therefore run a
parameter sweep, the starts of a multi-start fit, a noise ensemble or a set
of posterior samples, all at once and on the GPU if you have one.

**Models are functional in their parameters.** ``model.forward`` takes the
parameter values as an argument, instead of reading internal state. The same
model object serves fitting, sampling and sweeping without copies.

**Raw and value spaces are separate.** Optimisers and posteriors work on
unconstrained "raw" numbers; each :class:`~whobpyt.core.Param` maps them to
its value through a constraint (``Positive``, ``Interval``, ``SumZero`` ...)
and evaluates its prior on the value, with the Jacobian handled for you.

**Seeded randomness.** All noise comes from a ``torch.Generator``, so every
simulation and fit is reproducible.

Concept map
-----------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 0.1
     - 0.2
   * - ``datatypes.Parameter`` (``par``)
     - :class:`~whobpyt.core.Param` (value, ``fit``, constraint, prior)
   * - ``JansenRitParams``
     - :class:`~whobpyt.core.ParameterSet`, or a plain ``dict`` of overrides
   * - ``models.jansen_rit.JansenRitModel``
     - :class:`~whobpyt.models.JansenRit`
   * - ``RNNWWD`` (paper code)
     - :class:`~whobpyt.models.WongWang`
   * - hand-written window loop with ``createIC`` / ``createDelayIC``
     - :meth:`Simulator.run <whobpyt.simulate.Simulator.run>` and
       :meth:`~whobpyt.simulate.Simulator.sweep`
   * - ``u`` array ``(regions, steps, samples)``
     - :mod:`whobpyt.simulate.stimuli`, shape ``(B, regions, samples, steps)``
   * - ``run.ModelFitting.train``
     - :meth:`Fitter.fit <whobpyt.inference.Fitter.fit>`
   * - ``CostsJR``
     - :class:`~whobpyt.inference.TimeSeriesRMSE` (closest),
       :class:`~whobpyt.inference.GaussianTimeSeries` (recommended)
   * - ``trainingStats``
     - :class:`~whobpyt.inference.FitResult` (``history``, ``summary()``, ``save()``)
   * - –
     - :func:`~whobpyt.inference.laplace`,
       :class:`~whobpyt.inference.VariationalFitter`,
       :mod:`~whobpyt.inference.npe`,
       :class:`~whobpyt.inference.SyntheticLikelihoodVI`
   * - ``whobpyt.depr``
     - :mod:`whobpyt.archive` (old name still imports)

:mod:`whobpyt.compat` converts legacy parameters
(:func:`~whobpyt.compat.param_from_legacy`) and stimulus arrays
(:func:`~whobpyt.compat.stimulus_from_legacy`).

The 0.1 examples are kept, with their code unchanged, in
:ref:`examples-legacy`. With the same random seed they print the same numbers
on 0.2 as on 0.1, and ``tests/test_legacy_imports.py`` checks that every 0.1
module still imports. Each paper replication also has a current-API companion
(:ref:`ex-momi2023-newapi`, :ref:`ex-momi2025-newapi`,
:ref:`ex-ismail2026-newapi`) that checks the new model against the archived one.


.. _wn-inference:

Bayesian inference
==================

0.1 returned a single parameter set. 0.2 returns a posterior distribution,
and offers four ways to get one. Choose by problem:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Method
     - What it does
     - Use it for
   * - :class:`~whobpyt.inference.Fitter`
     - MAP estimate; multi-start (``n_starts``), noise ensembles
       (``n_noise``), windowed truncated backpropagation, early stopping,
       ``keep_best``.
     - Point estimates; always the first step.
   * - :func:`~whobpyt.inference.laplace`
     - Gaussian posterior with correlations around the MAP, after optional
       Newton refinement. Gauss-Newton curvature by default (3× faster than
       the exact Hessian, little memory), debiased for noise ensembles.
     - Evoked responses (EEG/MEG, TMS-EEG); tens of parameters.
   * - :class:`~whobpyt.inference.VariationalFitter`
     - Mean-field, low-rank or full-rank Gaussian *q*, fitted through the
       same windowed loop.
     - A check on Laplace (start narrow, 100+ epochs). Benchmarked: not
       better calibrated than Laplace; mean-field too narrow.
   * - :mod:`~whobpyt.inference.npe`
     - Neural posterior estimation: simulate a bank from the prior, train a
       conditional normalising flow on summary statistics, then read off the
       posterior of any dataset in milliseconds. Built in, no extra
       dependency; ``sbi`` is an optional backend.
     - Noise-driven data (resting-state fMRI), many subjects, hundreds of
       parameters.
   * - :class:`~whobpyt.inference.SyntheticLikelihoodVI`
     - Full-rank Gaussian *q* with a Gaussian synthetic likelihood on
       summary features, gradients through the simulation; can start from
       an NPE posterior.
     - Refining one subject; per-connection weights
       (:class:`~whobpyt.inference.EdgeWeights`).

**Objectives** are modules you can combine
(:class:`~whobpyt.inference.Composite`):
:class:`~whobpyt.inference.GaussianTimeSeries` (with optional
:class:`~whobpyt.inference.NoiseWhitener`),
:class:`~whobpyt.inference.TimeSeriesRMSE`,
:class:`~whobpyt.inference.FCCorrelation`,
:class:`~whobpyt.inference.FCGaussian` and
:class:`~whobpyt.inference.PSDLogMSE`. Objectives that are proper likelihoods
say so (``is_likelihood``), and the uncertainty methods warn when they are not.

Calibration is tested: on the linear model, Laplace and full-rank VI
intervals contain the truth at the nominal rate (95% coverage 0.93–1.00);
on whitened Jansen-Rit problems, coverage is 0.86–1.00 at 20 regions and
0.89–0.91 at 200.


.. _wn-fmri:

fMRI and simulation-based inference
===================================

* :class:`~whobpyt.models.WongWang`: the reduced Wong-Wang model with
  Balloon-Windkessel BOLD. With default settings it reproduces the paper
  model (``RNNWWD``) exactly, including a detail worth knowing: the paper
  code integrates **14** steps of 0.05 s per 0.75 s TR, because
  ``0.75 // 0.05`` is 14 in floating point.
* **Regional heterogeneity:** per-region ``g_EE``, ``g_IE``, ``g_EI``,
  ``I_0`` and noise, optionally as sum-zero log-deviations
  (``regional=``, :meth:`Param.sum_zero <whobpyt.core.Param.sum_zero>`)
  so only identifiable contrasts are fitted.
* **HCP timing** (``dt=0.048``, ``sample_period=0.72``) and a per-simulation
  connectome (``values['sc']``).
* :class:`~whobpyt.simulate.ConnectomePrior`: treat each subject's
  connectome as unknown, drawn from a parametric prior or an empirical pool,
  and marginalise it in NPE.
* **Summary statistics** for BOLD:
  :func:`~whobpyt.analysis.bold_summaries` (12 scale-free statistics),
  :func:`~whobpyt.analysis.bold_node_summaries` (per-region) and
  :class:`~whobpyt.analysis.FCPCA`.

On held-out simulations NPE recovers global coupling with r = 0.99 and
calibrated intervals at 66 regions. At 200 regions, with 401 inferred
quantities (global and regional parameters, node gains) and 195,000
training simulations, it matches or beats the prototype it replaces:
calibrated 90% intervals (coverage 0.91–0.99 for the global parameters),
global coupling recovered with r = 0.94 against 0.87, and a slightly
better validation likelihood. The :ref:`200-region example <ex-fmri-npe-200>`
shows which parameters this works for, and why the regional node gains
remain weakly identified.

.. figure:: /_static/whatsnew/fmri_npe.png
   :alt: NPE recovery of fMRI parameters
   :width: 100%
   :class: wn-figure

   Neural posterior estimation on 1,024 held-out simulations (66 regions):
   global coupling ``g`` and local excitation ``g_EE`` are recovered with
   r = 0.99 and 0.96, close to the prototype it replaces (and clearly better
   from functional connectivity alone), and the rank histograms are flat
   (calibrated).


Jansen-Rit, refined
===================

:class:`~whobpyt.models.JansenRit` keeps the 0.1 numerics by default and adds
options, each off unless you ask:

* ``delay_mode='linear'``: fractional (interpolated) conduction delays, so
  the conduction velocity ``mu`` gets a gradient. Integer delays give it none.
* ``noise_scaling='sde'``: noise that scales correctly with the time step.
* ``fit_gains=True``: learnable connection gains; ``use_laplacian``,
  ``input_bound`` and ``state_bound`` are exposed.

Faster where it matters: the delay lookup no longer builds a dense
``(B, N, N, delay)`` tensor in the backward pass. One 100-sample window
(forward + backward) at 200 regions went from 58 s to 6 s, and the new
fitter needs about half the legacy time per epoch, noise ensemble included.


.. _wn-tooling:

Tools and data
==============

**Configs and a command line.** Describe a model, its parameters and a fit
in YAML; run it without writing Python:

.. code-block:: console

   $ whobpyt info --model jansen_rit          # parameters and defaults, as JSON
   $ whobpyt simulate configs/jr_toy_simulate.yaml --out runs/sim
   $ whobpyt fit configs/jr_toy_fit.yaml --out runs/fit

**Datasets.** ``whobpyt.datasets.fetchers`` downloads example data on first
use: Momi et al. 2023 and 2025, Ismail et al. 2026, Griffiths et al. 2022,
TMS-EEG, and the Schaefer-200 connectomes of 200 HCP subjects
(:func:`~whobpyt.datasets.fetchers.fetch_egschaefer200sc`). Downloads are
atomic, so an interrupted download never leaves a half-written file;
``WHOBPYT_DATA`` moves the data folder.

**Saving results.** ``FitResult.save`` and posterior summaries write plain
files you can reload.

**Built for AI coding assistants too.** ``AGENTS.md`` in the repository
explains the conventions (shapes, raw vs value, randomness), the method to
use for each problem, and the benchmarked fitting recipe, so tools such as
Claude Code or Copilot can use and extend WhoBPyT correctly.


.. _wn-compat:

Compatibility and migration
===========================

.. admonition:: Your 0.1 code keeps working
   :class: tip

   ``ModelFitting``, ``JansenRitModel``, ``par``, ``CostsJR`` and the rest of
   the legacy API are unchanged. A regression test
   (``tests/test_jr_legacy_equivalence.py``) checks that the new
   ``JansenRit`` with default options produces the same numbers as the
   legacy model.

* **Paper replications:** ``whobpyt/depr`` is now ``whobpyt/archive``
  (griffiths2022, momi2023, momi2025, ismail2026). ``import whobpyt.depr...``
  still works and returns the same modules, with a ``FutureWarning``.
* ``fetch_egismail2025`` is deprecated in favour of ``fetch_egismail2026``.
* Version: ``0.1.0.dev0`` → ``0.2.0.dev0``.

**Migrating a fit, step by step:**

1. Replace ``JansenRitParams(...)`` with a ``dict`` of only the parameters
   you change; wrap fitted ones in ``Param(value, fit=True,
   constraint=Positive(), prior=LogNormal(...))``
   (or convert with :func:`~whobpyt.compat.param_from_legacy`).
2. Build ``JansenRit(sc, dist, lead_field, params=...)``.
3. Build the stimulus with :mod:`~whobpyt.simulate.stimuli`
   (or :func:`~whobpyt.compat.stimulus_from_legacy`).
4. Replace ``ModelFitting(...).train(...)`` with
   ``Fitter(model, GaussianTimeSeries(...)).fit(...)``, using the recipe in
   :ref:`ex-getting-started`.
5. Add ``laplace(..., refine=5, apply=True)`` for the exact mode and its
   uncertainty.


New tutorials
=============

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Quickstart
      :link: usage/quickstart
      :link-type: doc

      Simulate, fit and get a posterior in about 20 lines.

   .. grid-item-card:: Getting started
      :link: ex-getting-started
      :link-type: ref

      The full workflow on a toy network.

   .. grid-item-card:: API tour
      :link: ex-api-tour
      :link-type: ref

      Sweeps, multi-start, Laplace and VI.

   .. grid-item-card:: Real connectome
      :link: ex-getting-started-connectome
      :link-type: ref

      Schaefer-200 anatomy, stimulation sites and propagation.

   .. grid-item-card:: TMS-EEG
      :link: ex-tmseeg
      :link-type: ref

      Fit an empirical TMS-evoked potential.

   .. grid-item-card:: Resting-state fMRI
      :link: ex-fmri-npe
      :link-type: ref

      Wong-Wang and neural posterior estimation.

   .. grid-item-card:: fMRI at 200 regions
      :link: ex-fmri-npe-200
      :link-type: ref

      401 unknowns per subject: what can be recovered, and why.


Known limitations
=================

We list what the benchmarks have not settled, so you can judge for
yourself:

* At very low signal-to-noise, Laplace intervals are still about 1.3–1.6×
  too narrow, probably because the posterior is not Gaussian there.
* The feedforward gain ``g_f`` is weakly identified by evoked responses;
  expect wide intervals.
* Real TMS-EEG fits explain about a third of the variance of held-out
  trials (split-half test r ≈ 0.6, against a noise ceiling of 0.93).
* At 200 regions, NPE needs on the order of 10⁵ simulations, and the
  regional node gains are only weakly recovered from one 20-minute scan
  (r ≈ 0.25): their effect on the data is about the size of single-scan
  noise (:ref:`ex-fmri-npe-200`).
* Not yet benchmarked: GPU runs, fitting ``mu``, FC/PSD objectives on
  evoked data.
