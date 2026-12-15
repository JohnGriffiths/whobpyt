Base classes (legacy)
=====================

The abstract classes of the legacy API. Legacy models, objectives and
fitting paradigms inherit from them; they are kept so existing code keeps
working. New models subclass :class:`whobpyt.models.NeuralMassModel` and new
objectives :class:`whobpyt.inference.Objective` instead (see
:doc:`/documentation/about/architecture`).

.. autoclass:: whobpyt.datatypes.AbstractParams
   :members:

.. autoclass:: whobpyt.datatypes.AbstractNeuralModel
   :members: setModelParameters, createIC, createDelayIC, forward, info

.. autoclass:: whobpyt.datatypes.AbstractMeasurementModel
   :members: setModelParameters, createIC, forward, info

.. autoclass:: whobpyt.datatypes.AbstractLoss
   :members:

.. autoclass:: whobpyt.datatypes.AbstractFitting
   :members:
