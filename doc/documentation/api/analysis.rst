Analysis (``whobpyt.analysis``)
===============================

Differentiable measures used by objectives, summary statistics and notebooks.

.. autofunction:: whobpyt.analysis.fc
.. autofunction:: whobpyt.analysis.fc_similarity
.. autofunction:: whobpyt.analysis.lower_triangle
.. autofunction:: whobpyt.analysis.psd

BOLD summary statistics
-----------------------

.. automodule:: whobpyt.analysis.summaries
   :members: bold_summaries, bold_node_summaries, fc_lower

.. autoclass:: whobpyt.analysis.FCPCA
   :members: fit, transform, transform_signals, state_dict, from_state

Goodness of fit
---------------

.. autofunction:: whobpyt.analysis.evoked_fit_statistics
