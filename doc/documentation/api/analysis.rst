Analysis (``whobpyt.analysis``)
===============================

.. currentmodule:: whobpyt.analysis

Use this module to turn simulated or recorded signals into the measures you
compare: functional connectivity, power spectra, summary statistics of BOLD,
and goodness-of-fit numbers for evoked responses. Everything here is written
in PyTorch and is differentiable, so the same functions serve objectives
(gradient fitting), summary features for neural posterior estimation, and
plain analysis in notebooks.

Connectivity and spectra
------------------------

.. autofunction:: fc
.. autofunction:: fc_similarity
.. autofunction:: lower_triangle
.. autofunction:: psd

BOLD summary statistics
-----------------------

Features for neural posterior estimation of resting-state fMRI
(:mod:`whobpyt.inference.npe`).

.. automodule:: whobpyt.analysis.summaries

.. currentmodule:: whobpyt.analysis

.. autofunction:: bold_summaries
.. autofunction:: bold_node_summaries
.. autofunction:: fc_lower

.. data:: BOLD_SUMMARY_NAMES

   Names of the 12 features returned by :func:`bold_summaries`, in order.

.. autoclass:: FCPCA
   :members: fit, transform, transform_signals, state_dict, from_state

Goodness of fit
---------------

.. autofunction:: evoked_fit_statistics
