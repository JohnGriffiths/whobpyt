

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

.. _quickstart page: https://griffithslab.github.io/whobpyt/documentation/usage/quickstart.html

.. _what's new: https://griffithslab.github.io/whobpyt/documentation/whats_new.html


Quick start
-----------

Simulate a network, fit two parameters to (simulated) EEG, and get their
posterior. Runs on a laptop CPU in a few minutes; see the
`quickstart page`_ for the figures.

.. code-block:: python

    import numpy as np, torch
    from whobpyt.io import toy_network
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator, stimuli
    from whobpyt.core import Param, Positive, LogNormal
    from whobpyt.inference import Fitter, GaussianTimeSeries, laplace

    net = toy_network(n_nodes=6, n_channels=4, seed=0)
    settings = dict(g=500.0, std_in=0.0, cy0=50.0, y0=-2.0, mu=1.5, ki=np.eye(6)[0])
    model = JansenRit(net["sc"], net["dist"], net["lead_field"], params=settings)
    stim = stimuli.pulse(model, 200, onset=20, duration=5, amplitude=1000.0, nodes=0)
    sim = Simulator(model).run(n_samples=200, stimulus=stim, warmup=300, seed=0)

    clean = torch.as_tensor(sim["eeg"][0])                 # (channels, samples)
    noise_sd = float(0.2 * clean.std())
    data = clean + noise_sd * torch.randn(clean.shape)      # or your own recording

    unknown = dict(
        a=Param(85.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(100), 0.3)),
        b=Param(60.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(50), 0.3)))
    model = JansenRit(net["sc"], net["dist"], net["lead_field"], params={**settings, **unknown})
    objective = GaussianTimeSeries(sigma=noise_sd, fit_sigma=False)
    Fitter(model, objective, lr=0.02).fit(data, stimulus=stim, epochs=15, window=200,
                                          warmup=300, rewarmup=300)
    post = laplace(model, objective, data, window=200, stimulus=stim, warmup=300,
                   refine=5, apply=True)
    print(post.summary())                                   # a ≈ 100, b ≈ 50, with intervals

Or, without writing code::

    whobpyt info --model jansen_rit
    whobpyt simulate configs/jr_toy_simulate.yaml --out runs/jr_sim
    whobpyt fit configs/jr_toy_fit.yaml --out runs/jr_fit

The package is organised as ``core`` (parameters, priors), ``models``,
``simulate``, ``inference`` (MAP, multi-start, Laplace, variational, SBI) and
``analysis``. The previous API (``whobpyt.datatypes``, ``whobpyt.run.ModelFitting``,
``JansenRitModel``) still works; ``whobpyt.compat`` converts legacy objects.
See `what's new`_ for everything that changed in 0.2, with benchmarks and a
migration guide. Code for exact replications of published papers is in
``whobpyt.archive``.
Contributors (human or AI) should read ``AGENTS.md``.
