Simulation (``whobpyt.simulate``)
=================================

.. currentmodule:: whobpyt.simulate

Use this module to run a model forward: a single simulation, many noise
realisations (trials), or a grid of parameter values, all as one batch.
:class:`Simulator` handles warm-up, windowing and seeding and returns a
:class:`SimulationResult` of NumPy arrays. :mod:`~whobpyt.simulate.stimuli`
builds input tensors of the right shape, and :class:`ConnectomePrior` draws
subject connectomes around a template when the subject's own connectome is
unknown (for neural posterior estimation).

Simulator and results
---------------------

.. autoclass:: Simulator
   :members: run, sweep

.. autoclass:: SimulationResult
   :members: time, to_timeseries, summary, save, load

Stimuli
-------

.. automodule:: whobpyt.simulate.stimuli
   :members: pulse, sinusoid, from_array

Connectome priors
-----------------

.. automodule:: whobpyt.simulate.connectomes

.. currentmodule:: whobpyt.simulate

.. autoclass:: ConnectomePrior
   :members: sample, __call__

.. autofunction:: ls_node_gains
