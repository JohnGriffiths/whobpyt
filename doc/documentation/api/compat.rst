Converting legacy code (``whobpyt.compat``)
===========================================

.. currentmodule:: whobpyt.compat

Use this module to move a script written for the :ref:`legacy API
<legacy-api>` to the current one, one piece at a time. The legacy modules
themselves are unchanged and still importable. A whole legacy
``JansenRitModel`` converts with :meth:`whobpyt.models.JansenRit.from_legacy`,
which uses :func:`param_from_legacy` for each parameter. With default
options the converted model reproduces the legacy one numerically (this is
tested). See the :ref:`cookbook <cookbook>` for an example.

.. autofunction:: param_from_legacy
.. autofunction:: stimulus_from_legacy
