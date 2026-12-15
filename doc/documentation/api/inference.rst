Inference (``whobpyt.inference``)
=================================

Which method when: see ``AGENTS.md`` and ``benchmarks/README.md``. In short,
use :class:`~whobpyt.inference.Fitter` plus :func:`~whobpyt.inference.laplace`
for evoked responses, and :mod:`~whobpyt.inference.npe` for noise-driven
(resting-state) data.

Point estimates
---------------

.. autoclass:: whobpyt.inference.Fitter
   :members: fit

.. autoclass:: whobpyt.inference.FitResult
   :members: loss, summary, save

.. autoclass:: whobpyt.inference.EarlyStopping

Posteriors
----------

.. autofunction:: whobpyt.inference.laplace

.. autoclass:: whobpyt.inference.VariationalFitter
   :members: fit

.. autoclass:: whobpyt.inference.GaussianPosterior
   :members: sample, summary, covariance, correlation, apply_mean

.. autoclass:: whobpyt.inference.SamplePosterior
   :members: sample, summary

Neural posterior estimation
---------------------------

.. automodule:: whobpyt.inference.npe

.. autofunction:: whobpyt.inference.simulate_bank
.. autofunction:: whobpyt.inference.train_flow
.. autoclass:: whobpyt.inference.NPEEstimator
   :members: sample, log_prob, posterior, save, load, load_extra
.. autoclass:: whobpyt.inference.ConditionalFlow
   :members: log_prob, sample
.. autodata:: whobpyt.inference.npe.ARCH_REGULARISED
   :no-value:

Synthetic-likelihood ADVI
-------------------------

.. automodule:: whobpyt.inference.synthetic_likelihood

.. autoclass:: whobpyt.inference.SyntheticLikelihoodVI
   :members: fit, elbo_surrogate
.. autofunction:: whobpyt.inference.synthetic_likelihood_vi
.. autoclass:: whobpyt.inference.EdgeWeights
   :members: to_matrix, from_matrix, log_prior
.. autoclass:: whobpyt.inference.SyntheticLikelihoodPosterior
   :members: sample, sample_edges, apply_mean

External ``sbi`` package
------------------------

.. automodule:: whobpyt.inference.sbi
   :members: RawPrior, make_simulator, psd_fc_summary, run_npe

Objectives and noise models
---------------------------

.. automodule:: whobpyt.inference.objectives
   :members: Objective, Composite, GaussianTimeSeries, TimeSeriesRMSE, FCCorrelation, FCGaussian, PSDLogMSE

.. autoclass:: whobpyt.inference.NoiseWhitener
   :members: from_trials, from_model, forward
