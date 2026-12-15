

.. image:: https://github.com/griffithslab/whobpyt/raw/main/doc/_static/whobpyt_logo_shire.png
   :target: https://griffithslab.github.io/whobpyt/
   :alt: whobpyt
   :align: center

*WhoBPyT* is a PyTorch-based Python library for mathematical modelling of large-scale brain network dynamics, obtuse literary allusion, and model-based analysis of neuroimaging and neurophysiology data.

It is developed primarily by researchers in the `Whole-Brain Modelling Group`_
at the `CAMH Krembil Centre for Neuroinformatics`_ & University of Toronto. 

See the `documentation pages`_ for further info on the motivation, design, usage of the WhoBPyT library, including examples of how we and others are using it to pursue our precious research questions in several neuroscience sub-fields. 

A selection of highlight info is also included below for your convenience. 

Happy Questing!


.. _Whole-Brain Modelling Group: https://www.grifflab.com

.. _CAMH Krembil Centre for Neuroinformatics: https://www.krembilneuroinformatics.ca

.. _documentation pages: https://griffithslab.github.io/whobpyt


Installation
------------

WhoBPyT needs Python 3.10 or newer. Install it, with the extra packages the
examples use, from GitHub::

    pip install "whobpyt[examples] @ git+https://github.com/GriffithsLab/whobpyt.git"

For development, clone the repository and run ``pip install -e ".[dev]"``.
See the `installation instructions`_ for details.

.. _installation instructions: https://griffithslab.github.io/whobpyt/documentation/usage/installation.html


Quick start
-----------

.. code-block:: python

    import numpy as np
    from whobpyt.core import Param, Positive, LogNormal
    from whobpyt.io import toy_network
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator, stimuli
    from whobpyt.inference import Fitter, GaussianTimeSeries, laplace

    net = toy_network(n_nodes=6, n_channels=4)
    model = JansenRit(net["sc"], net["dist"], net["lead_field"], params={
        "a": Param(90.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(100), 0.2)),
    })

    stim = stimuli.pulse(model, 300, onset=50, duration=5, amplitude=1000.0, nodes=0)
    sim = Simulator(model).run(n_samples=300, stimulus=stim, warmup=500, seed=0)  # sim["eeg"]: (1, 4, 300)
    data = sim["eeg"][0]   # or your own recording, shape (channels, samples)

    fit = Fitter(model, GaussianTimeSeries(), n_starts=4).fit(data, stimulus=stim, epochs=20, window=20)
    posterior = laplace(model, GaussianTimeSeries(), data, window=20, stimulus=stim)

Or, without writing code::

    whobpyt info --model jansen_rit
    whobpyt simulate configs/jr_toy_simulate.yaml --out runs/jr_sim
    whobpyt fit configs/jr_toy_fit.yaml --out runs/jr_fit

The package is organised as ``core`` (parameters, priors), ``models``,
``simulate``, ``inference`` (MAP, multi-start, Laplace, variational, SBI) and
``analysis``. The previous API (``whobpyt.datatypes``, ``whobpyt.run.ModelFitting``,
``JansenRitModel``) still works; ``whobpyt.compat`` converts legacy objects.
Contributors (human or AI) should read ``AGENTS.md``.
