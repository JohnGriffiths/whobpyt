Models (``whobpyt.models``)
===========================

.. currentmodule:: whobpyt.models

Use this module to build the brain model you want to simulate or fit:
:class:`JansenRit` for M/EEG and TMS-EEG, :class:`WongWang` for BOLD fMRI,
and :class:`LinearNetwork` as a fast, well-understood baseline. Every model
subclasses :class:`NeuralMassModel` and is listed by name in :data:`MODELS`,
which is how configs and the ``whobpyt`` command line find it. A model holds
its parameters in a :class:`~whobpyt.core.ParameterSet`; pass a ``dict`` of
overrides to change only some of them. To add a model of your own, see
:doc:`/documentation/about/architecture`.

.. list-table::
   :header-rows: 1
   :widths: 18 30 12 40

   * - Registry name
     - Class
     - Output
     - Data
   * - ``jansen_rit``
     - :class:`JansenRit`
     - ``eeg``
     - M/EEG, TMS-EEG (evoked responses)
   * - ``wong_wang``
     - :class:`WongWang`
     - ``bold``
     - fMRI (resting state)
   * - ``linear``
     - :class:`LinearNetwork`
     - ``y``
     - tests, teaching, method checks

Registry
--------

.. data:: MODELS

   ``dict`` mapping a registry name (``'jansen_rit'``, ``'wong_wang'``,
   ``'linear'``) to the model class.

.. autofunction:: get_model

Base class
----------

.. autoclass:: NeuralMassModel
   :members: initial_state, forward, resolve_values, extra_value_shapes, describe

Jansen-Rit (M/EEG)
------------------

.. autoclass:: JansenRit
   :members: from_legacy, initial_state, forward, connectivity

.. autofunction:: whobpyt.models.jansen_rit.default_params

.. data:: DEFAULTS
   :module: whobpyt.models.jansen_rit

   Default value and a one-line description of every scalar Jansen-Rit
   parameter, as ``{name: (value, description)}``. The values are those of
   the legacy ``JansenRitParams``.

Reduced Wong-Wang with BOLD (fMRI)
----------------------------------

.. automodule:: whobpyt.models.wong_wang

.. currentmodule:: whobpyt.models

.. autoclass:: WongWang
   :members: initial_state, forward, laplacian, extra_value_shapes

.. autofunction:: whobpyt.models.wong_wang.default_params

Linear network
--------------

.. automodule:: whobpyt.models.linear

.. currentmodule:: whobpyt.models

.. autoclass:: LinearNetwork

.. autofunction:: whobpyt.models.linear.default_params

The legacy Jansen-Rit classes (``JansenRitModel``, ``JansenRitParams``) are
documented under :doc:`legacy_models`.
