.. _legacy-api:

Legacy API
==========

The original API (``ModelFitting``, ``JansenRitModel``, ``Parameter``,
``Costs*``) is kept working, unchanged, so existing scripts still run, and
the paper replications in the :ref:`examples gallery <examples-gallery>`
use it. It is not being extended: new code should use the
:ref:`current API <api_reference>`.

.. list-table:: Where things moved
   :header-rows: 1
   :widths: 45 55

   * - Legacy
     - Current
   * - ``models.jansen_rit.JansenRitModel``, ``JansenRitParams``
     - :class:`whobpyt.models.JansenRit` (convert with
       :meth:`~whobpyt.models.JansenRit.from_legacy`)
   * - ``datatypes.Parameter`` (``par``)
     - :class:`whobpyt.core.Param` (convert with
       :func:`whobpyt.compat.param_from_legacy`)
   * - ``optimization.Costs*``
     - :mod:`whobpyt.inference.objectives`
   * - ``run.ModelFitting``
     - :class:`whobpyt.inference.Fitter` (fitting) and
       :class:`whobpyt.simulate.Simulator` (simulation)
   * - ``datatypes.Timeseries``
     - plain arrays ``(channels, samples)``
   * - legacy stimulus ``(regions, steps, samples)``
     - ``(1, regions, samples, steps)``, from
       :mod:`whobpyt.simulate.stimuli` or
       :func:`whobpyt.compat.stimulus_from_legacy`

``JansenRit`` with default options reproduces ``JansenRitModel``
numerically (``tests/test_jr_legacy_equivalence.py``).

Archived paper code (``whobpyt.archive``)
-----------------------------------------

.. py:module:: whobpyt.archive

The frozen code of published papers is a separate thing from the legacy
API. It lives in ``whobpyt.archive`` (``griffiths2022``, ``momi2023``,
``momi2025``, ``ismail2026``) so that the paper replications in the examples
gallery reproduce the published results exactly, and it is never changed.
The old name ``whobpyt.depr`` still imports, with a ``FutureWarning``. This
code is not documented here; read it alongside the replication examples.

Legacy API pages
----------------

.. toctree::
   :maxdepth: 2

   Models <legacy_models>
   Data types <datatypes>
   Objective functions <optimization>
   Model fitting & simulation <run>
   Base classes <base_classes>
   Plotting <visualization>
   Implementation details <legacy_implementation>
