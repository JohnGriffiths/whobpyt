Plotting (``whobpyt.visualization``, legacy)
============================================

.. currentmodule:: whobpyt.visualization

Quick plots of a legacy :class:`whobpyt.datatypes.Timeseries` (any object
with ``data``, ``step_size`` and ``npTS()``): its time courses, functional
connectivity or power spectrum. To use them with the current API, convert a
simulation first with :meth:`SimulationResult.to_timeseries
<whobpyt.simulate.SimulationResult.to_timeseries>`::

    from whobpyt.visualization import plot_timeseries
    plot_timeseries(res.to_timeseries("eeg"), "EEG")

For anything more, plot the NumPy arrays of a
:class:`~whobpyt.simulate.SimulationResult` directly, or use MNE (see the
:ref:`cookbook <cookbook>`).

.. autofunction:: plot_timeseries
.. autofunction:: plot_fc
.. autofunction:: plot_psd
