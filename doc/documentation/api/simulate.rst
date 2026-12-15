Simulation (``whobpyt.simulate``)
=================================

.. autoclass:: whobpyt.simulate.Simulator
   :members: run, sweep

.. autoclass:: whobpyt.simulate.SimulationResult
   :members: time, to_timeseries, summary, save, load

Connectome priors
-----------------

.. automodule:: whobpyt.simulate.connectomes

.. autoclass:: whobpyt.simulate.ConnectomePrior
   :members: sample, __call__

.. autofunction:: whobpyt.simulate.ls_node_gains

Stimuli
-------

.. automodule:: whobpyt.simulate.stimuli
   :members: pulse, sinusoid, from_array
