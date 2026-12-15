Objective functions (legacy)
============================

The legacy cost functions, used with ``ModelFitting``. All of them inherit
from :class:`~whobpyt.datatypes.AbstractLoss`. They are fine for point
estimates but are not likelihoods, so they give no meaningful posterior
widths. Their current counterparts are in
:mod:`whobpyt.inference.objectives`: ``CostsJR`` corresponds to
:class:`~whobpyt.inference.TimeSeriesRMSE` with ``prior_weight=1`` (its
prior penalty differs), ``CostsFC`` and ``CostsFixedFC`` to
:class:`~whobpyt.inference.FCCorrelation`; for spectra use
:class:`~whobpyt.inference.PSDLogMSE`.

.. autoclass:: whobpyt.optimization.custom_cost_JR.CostsJR
   :members:

.. autoclass:: whobpyt.optimization.CostsTS
   :members:

.. autoclass:: whobpyt.optimization.CostsFC
   :members:

.. autoclass:: whobpyt.optimization.CostsFixedFC
   :members:

.. autoclass:: whobpyt.optimization.CostsFixedPSD
   :members:

.. autoclass:: whobpyt.optimization.CostsMean
   :members:

.. autoclass:: whobpyt.optimization.CostsPSD
   :members:
