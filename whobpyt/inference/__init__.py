"""Parameter estimation and posterior inference.

* :class:`Fitter` - MAP / loss minimisation by windowed truncated BPTT,
  with batched multi-start.
* :class:`VariationalFitter` - Gaussian variational posterior (mean-field,
  low-rank or full-rank), same loop.
* :func:`laplace` - Gaussian posterior from the Hessian at the MAP.
* :mod:`~whobpyt.inference.npe` - neural posterior estimation (built in):
  :func:`simulate_bank`, :func:`train_flow` -> :class:`NPEEstimator`.
* :class:`SyntheticLikelihoodVI` - ADVI with a Gaussian synthetic likelihood
  on summary features (refines e.g. an NPE posterior on one data set;
  optional per-edge connection weights, :class:`EdgeWeights`).
* :mod:`~whobpyt.inference.sbi` - adapters for the external ``sbi`` package.
* :mod:`~whobpyt.inference.objectives` - data-fit terms.
* :class:`NoiseWhitener` - correlated-noise model for time-series likelihoods.
"""

from . import noise, npe, objectives, sbi, synthetic_likelihood
from .fitter import EarlyStopping, FitResult, Fitter
from .laplace import laplace
from .noise import NoiseWhitener
from .npe import ARCH_REGULARISED, ConditionalFlow, NPEEstimator, simulate_bank, train_flow
from .objectives import (Composite, FCCorrelation, FCGaussian, GaussianTimeSeries, Objective,
                         PSDLogMSE, TimeSeriesRMSE)
from .posterior import GaussianPosterior, Posterior, SamplePosterior
from .synthetic_likelihood import (EdgeWeights, SyntheticLikelihoodPosterior,
                                   SyntheticLikelihoodVI, synthetic_likelihood_vi)
from .variational import VariationalFitter

__all__ = ["Fitter", "FitResult", "EarlyStopping", "VariationalFitter", "laplace",
           "Posterior", "GaussianPosterior", "SamplePosterior", "objectives", "sbi",
           "Objective", "Composite", "TimeSeriesRMSE", "GaussianTimeSeries", "FCCorrelation",
           "FCGaussian", "PSDLogMSE", "NoiseWhitener", "noise", "npe", "ConditionalFlow",
           "NPEEstimator", "simulate_bank", "train_flow", "ARCH_REGULARISED",
           "synthetic_likelihood", "SyntheticLikelihoodVI", "SyntheticLikelihoodPosterior",
           "EdgeWeights", "synthetic_likelihood_vi"]
