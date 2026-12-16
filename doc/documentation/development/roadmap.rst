.. _roadmap:

Roadmap
=======

This page lists what is known to be unfinished or untested, as recorded in
the benchmark notes (``benchmarks/README.md``) and the developer guide
(``AGENTS.md``) in the repository. It is a list of open questions, not of
promises or dates. If you want to work on one of them, please say so in an
`issue <https://github.com/GriffithsLab/whobpyt/issues>`__ first.

Where things stand
------------------

The current API (``whobpyt.core``, ``models``, ``simulate``, ``inference``,
``analysis``, ``io``) is the one to use for new work. The legacy API stays
importable and numerically unchanged, but is not being extended, and the
code of published papers is frozen in ``whobpyt.archive``.

Parameter recovery for Jansen-Rit evoked responses is benchmarked from 6 to
200 regions, and neural posterior estimation for Wong-Wang fMRI at 66 and
200 regions; the numbers are in ``benchmarks/README.md``.

Open questions in inference
---------------------------

Posteriors at low signal-to-noise
   Laplace posteriors with the whitened likelihood are calibrated at low
   noise, but about 1.6× too narrow at very low SNR, probably because the
   posterior is non-Gaussian there (a curved ridge in ``a``, ``b``, ``g``).
   Gaussian variational inference does not fix this: converged, it is as
   narrow as Laplace there. Non-Gaussian posteriors (simulation-based
   inference, flow-based variational families) should be compared on this
   case.

Variational inference converges slowly in its width
   ``VariationalFitter`` needs about 100 epochs for its mean, and longer for
   its width, which after a few hundred epochs still depends on its
   starting width (``init_scale``). A faster update of the width (separate
   learning rate, natural gradient) would remove the need for a good start.
   Mean-field is too narrow for correlated parameters.

Weakly identified parameters at 200 regions
   With the debiased Gauss-Newton curvature, the feedforward gain ``g_f``
   gets honest intervals but, on the noisy 200-region problem, a larger
   error (7.9% to 13.8%). Eight seeds are too few to tell whether this is
   noise.

Refinement at low SNR
   Newton refinement optimises one fixed noise ensemble. At low SNR this
   needs large ensembles (``n_noise=128``), which roughly doubles the cost.

Not yet tested
--------------

These work in the code but have no benchmark yet:

* running on GPU;
* a 68-region network;
* fitting the conduction velocity ``mu`` (needs ``delay_mode='linear'``);
* fitting the noise level ``std_in``;
* FC and PSD objectives;
* simulation-based inference on evoked responses.

Fitting real TMS-EEG
--------------------

On real TMS-EEG data (split-half fits of the ``eg__tmseeg`` recording) the
best fit so far reaches a test correlation of 0.59 against a data ceiling of
0.93. The limit is the model and the optimisation, not overfitting. Long
fits can become unstable and diverge, and ``keep_best`` only partly protects
against this. Better optimisation for these large (over 100,000 parameter)
fits is an open problem.

fMRI with neural posterior estimation
-------------------------------------

At 200 regions, with the prototype's 195,000 training simulations, the
results match or beat the original prototype (:ref:`ex-fmri-npe-200`).
Open questions:

* the regional node gains are weakly identified from one 20-minute scan,
  because their effect is about the size of single-scan noise. Statistics
  more sensitive to them, or several scans per subject, remain to be tried;
* ``g_EE`` moves the statistics in almost the same way as ``g`` and stays
  partly identified;
* ``sigma_in`` is estimated slightly too low near the top of its prior range;
* FC-PCA features memorise the training connectomes; the augmentation the
  prototype used against this (``--pool-eps``) has not been benchmarked here.

Housekeeping
------------

* The plotting functions in ``whobpyt.visualization`` still expect legacy
  ``Timeseries`` objects (convert with ``SimulationResult.to_timeseries``).
* The Schaefer-200 connectomes are hosted on Google Drive until they move
  to OSF.
