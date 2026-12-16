.. _examples-gallery:

WhoBPyT Examples
================

Worked examples showing how to use WhoBPyT to build, fit, and analyse
whole-brain models of neuroimaging and neurophysiology data. Each one can be
downloaded as a Python script or a Jupyter notebook using the links at the
bottom of the example page.

**Tutorials** (current API):

* :ref:`ex-getting-started`: simulate and fit a Jansen-Rit model on a toy
  network, with posterior uncertainty. Start here.
* :ref:`ex-api-tour`: a quick tour of parameters, batched sweeps,
  multi-start fitting, Laplace and variational posteriors.
* :ref:`ex-getting-started-connectome`: real anatomy (Schaefer-200),
  alternative stimulation sites, propagation, and fitting synthetic
  evoked responses.
* :ref:`ex-tmseeg`: fit a whole-brain model to an empirical TMS-evoked
  potential.
* :ref:`ex-fmri-npe`: resting-state fMRI with the reduced Wong-Wang model
  and neural posterior estimation.

**Paper replications** reproduce published analyses with the original code
kept in ``whobpyt.archive`` (Momi et al. 2023, 2025; Ismail et al. 2026).
Each has a companion that redoes the analysis with the current API and checks
it against the original model: :ref:`ex-momi2023-newapi`,
:ref:`ex-momi2025-newapi`, :ref:`ex-ismail2026-newapi`.

**Original 0.1 examples** (:ref:`examples-legacy`): the 0.1 tutorials with
their code unchanged, showing that 0.1 code still runs.
