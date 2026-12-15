Data types (legacy)
===================

Containers of the legacy API: ``Parameter`` (imported as ``par`` in older
scripts) for a value with an optional prior, ``Timeseries`` for a recording,
and ``TrainingStats`` for the history of a legacy fit. In the current API,
parameters are :class:`whobpyt.core.Param` objects and data are plain arrays.

.. autoclass:: whobpyt.datatypes.Parameter
   :members: value, npValue, to

.. autoclass:: whobpyt.datatypes.Timeseries
   :members: pyTS, npTS, npNodeByTime, npTimeByNodes, windowedTensor

.. autoclass:: whobpyt.datatypes.TrainingStats
   :members:
