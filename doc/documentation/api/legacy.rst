.. _legacy-api:

Legacy API
==========

The original API (``ModelFitting``, ``JansenRitModel``, ``Parameter``,
``Costs*``) is kept working for existing scripts and is what the paper
replications use. New code should use the current API; convert legacy
models with :meth:`whobpyt.models.JansenRit.from_legacy` and stimuli with
``whobpyt.compat.stimulus_from_legacy``. ``JansenRit`` with default options
reproduces ``JansenRitModel`` numerically (tested).

.. toctree::
   :maxdepth: 2

   Models <legacy_models>
   Data types <datatypes>
   Objective functions <optimization>
   Model fitting & simulation <run>
   Base classes <base_classes>
   Implementation details <legacy_implementation>
