"""WhoBPyT: whole-brain modelling in PyTorch.

Current API
-----------
* :mod:`whobpyt.core`       - ``Param``, ``ParameterSet``, constraints, priors
* :mod:`whobpyt.models`     - ``JansenRit``, ``LinearNetwork`` (``MODELS`` registry)
* :mod:`whobpyt.simulate`   - ``Simulator``, ``stimuli``, ``SimulationResult``
* :mod:`whobpyt.inference`  - ``Fitter``, ``VariationalFitter``, ``laplace``, ``sbi``, objectives
* :mod:`whobpyt.analysis`   - ``fc``, ``fc_similarity``, ``psd``
* :mod:`whobpyt.io`         - configs; ``whobpyt`` command-line tool

Legacy API (unchanged): :mod:`whobpyt.datatypes`, :mod:`whobpyt.run`,
:mod:`whobpyt.optimization`, ``whobpyt.models.jansen_rit.JansenRitModel``.
See :mod:`whobpyt.compat` to convert.
"""

__version__ = "0.2.0.dev0"
