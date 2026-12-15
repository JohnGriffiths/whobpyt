Models (``whobpyt.models``)
===========================

Every model subclasses :class:`~whobpyt.models.NeuralMassModel` and is
registered in ``whobpyt.models.MODELS``. See ``AGENTS.md`` for the
conventions (batch dimension, raw vs value parameters).

.. autoclass:: whobpyt.models.NeuralMassModel
   :members: initial_state, forward, resolve_values, extra_value_shapes, describe

Jansen-Rit (M/EEG)
------------------

.. autoclass:: whobpyt.models.JansenRit
   :members: from_legacy, initial_state, forward, connectivity

.. autofunction:: whobpyt.models.jansen_rit.default_params

Reduced Wong-Wang with BOLD (fMRI)
----------------------------------

.. automodule:: whobpyt.models.wong_wang

.. autoclass:: whobpyt.models.WongWang
   :members: initial_state, forward, laplacian, extra_value_shapes

.. autofunction:: whobpyt.models.wong_wang.default_params

Linear network
--------------

.. autoclass:: whobpyt.models.LinearNetwork
