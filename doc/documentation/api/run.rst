Model fitting and simulation (legacy)
=====================================

The legacy fitting loops. ``ModelFitting`` fits a legacy model by windowed
back-propagation and also simulates it; how it works is described in
:doc:`legacy_implementation`. In the current API, fitting is done by
:class:`whobpyt.inference.Fitter` and simulation by
:class:`whobpyt.simulate.Simulator`.

.. autoclass:: whobpyt.run.ModelFitting
   :members: train, evaluate, simulate, save

Specialised fitting paradigms
-----------------------------

.. autoclass:: whobpyt.run.FittingFNGFPG
   :members: train, evaluate, simulate

.. autoclass:: whobpyt.run.FittingBatch
   :members: train, evaluate, simulate
