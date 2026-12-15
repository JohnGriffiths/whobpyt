Inference (``whobpyt.inference``)
=================================

.. currentmodule:: whobpyt.inference

Use this module to estimate a model's parameters from data: point estimates
by gradient descent through the simulation, Gaussian posteriors around them,
or posteriors learned from simulations. Pick the method by the kind of data
you have:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Data / goal
     - Method
   * - Evoked (trial-averaged) responses: M/EEG, TMS-EEG
     - :class:`Fitter` (MAP) with a whitened :class:`GaussianTimeSeries`,
       then :func:`laplace` for a Gaussian posterior. The recipe is in the
       :ref:`cookbook <cookbook>`.
   * - A posterior with the same windowed loop
     - :class:`VariationalFitter` (mean-field, low-rank or full-rank).
   * - Noise-driven data, e.g. resting-state fMRI
     - Neural posterior estimation: :func:`simulate_bank`, then
       :func:`train_flow`, then :meth:`NPEEstimator.posterior`. Train once,
       apply to every subject.
   * - Refining one subject's NPE posterior
     - :class:`SyntheticLikelihoodVI`, optionally with one weight per
       connection (:class:`EdgeWeights`).
   * - Using the external ``sbi`` package
     - :func:`whobpyt.inference.sbi.run_npe`.

The numbers behind these recommendations are in ``benchmarks/README.md``
in the repository; :doc:`/documentation/about/implementation` explains how
each method works.

Point estimates
---------------

.. autoclass:: Fitter
   :members: fit

.. autoclass:: FitResult
   :members: loss, summary, save

.. autoclass:: EarlyStopping

Posteriors
----------

.. autofunction:: laplace

.. autoclass:: VariationalFitter
   :members: fit

.. autoclass:: Posterior
   :members: sample, sample_raw, summary, apply_mean

.. autoclass:: GaussianPosterior
   :members: sample, summary, covariance, correlation, apply_mean

.. autoclass:: SamplePosterior
   :members: sample, summary

Objectives (``whobpyt.inference.objectives``)
---------------------------------------------

.. automodule:: whobpyt.inference.objectives

.. currentmodule:: whobpyt.inference

.. autoclass:: Objective
   :members: forward, residual, forward_ensemble

.. autoclass:: GaussianTimeSeries
.. autoclass:: TimeSeriesRMSE
.. autoclass:: FCCorrelation
.. autoclass:: FCGaussian
.. autoclass:: PSDLogMSE
.. autoclass:: Composite

Noise model (``whobpyt.inference.noise``)
-----------------------------------------

.. automodule:: whobpyt.inference.noise

.. currentmodule:: whobpyt.inference

.. autoclass:: NoiseWhitener
   :members: from_trials, from_model, forward

Neural posterior estimation (``whobpyt.inference.npe``)
-------------------------------------------------------

.. automodule:: whobpyt.inference.npe

.. currentmodule:: whobpyt.inference

.. autofunction:: simulate_bank
.. autofunction:: train_flow
.. autoclass:: NPEEstimator
   :members: sample, log_prob, posterior, save, load, load_extra
.. autoclass:: ConditionalFlow
   :members: log_prob, sample

.. autodata:: whobpyt.inference.npe.ARCH_REGULARISED

Synthetic-likelihood ADVI (``whobpyt.inference.synthetic_likelihood``)
----------------------------------------------------------------------

.. automodule:: whobpyt.inference.synthetic_likelihood

.. currentmodule:: whobpyt.inference

.. autoclass:: SyntheticLikelihoodVI
   :members: fit, elbo_surrogate
.. autofunction:: synthetic_likelihood_vi
.. autoclass:: EdgeWeights
   :members: to_matrix, from_matrix, log_prior
.. autoclass:: SyntheticLikelihoodPosterior
   :members: sample, sample_edges, apply_mean

External ``sbi`` package (``whobpyt.inference.sbi``)
----------------------------------------------------

Needs the optional dependency: ``pip install "whobpyt[sbi]"``.

.. automodule:: whobpyt.inference.sbi
   :members: RawPrior, make_simulator, psd_fc_summary, run_npe
