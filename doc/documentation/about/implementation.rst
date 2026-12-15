.. _implementation:

Algorithms and other implementation details
===========================================

This page describes how WhoBPyT simulates whole-brain models and estimates
their parameters. The :doc:`architecture` page describes how the classes are
organised. The legacy fitting loop (``ModelFitting``) is described under
:ref:`legacy-implementation`.

In short: a model is a PyTorch ``nn.Module`` whose ``forward`` integrates
coupled stochastic differential equations with tensor operations. The whole
simulation is therefore differentiable, and parameters can be fitted by
back-propagating a data-fit objective through it. Because every tensor has a
batch dimension, one simulation can carry many parameter sets or noise
realisations. Noise ensembles, multi-start fits, posterior draws and
simulation banks for NPE all build on that.


Simulation
----------

Integration
   Fixed-step Euler-Maruyama. Each output sample (1 ms for EEG; one TR for
   BOLD) is ``steps_per_sample = sample_period / dt`` integration steps.
   Jansen-Rit: ``dt = 0.1`` ms, 10 steps per sample. Wong-Wang: ``dt =
   0.05``, 14 steps per TR, as in the original code (``0.75 // 0.05`` is 14 in
   floating point).

Delays (Jansen-Rit)
   A history buffer of the pyramidal output, one column per past sample,
   travels with the state. The delay from region *i* to *j* is ``dist_ij /
   mu`` samples. ``delay_mode='legacy'`` truncates it to an integer
   (reproducing the original code, with no gradient for ``mu``).
   ``'linear'`` interpolates between samples, so ``mu`` can be fitted. The
   lookup is a single gather on the flattened ``(B, N·D)`` history; its cost
   grows with N², not N² × history length.

Noise
   Drawn from a ``torch.Generator``. Fits can replay the same noise
   (``fixed_noise=True``) or use fresh noise every epoch.

Batching
   ``Simulator.run(values={name: (B, ...)})`` and ``Simulator.sweep``
   simulate B parameter sets at once, with independent noise. A test
   requirement for every model: each batch member evolves exactly as if
   simulated alone.


Fitting (``Fitter``)
--------------------

Windowed truncated back-propagation
   The recording is split into windows (e.g. 100 samples). For each
   window the model is simulated from the state the previous window
   reached, the objective is evaluated, gradients flow back through that
   window only, and the state is detached and carried on. ``rewarmup``
   simulates that many samples without gradients (and without stimulus)
   before each later pass through a recording, so every epoch starts from
   a settled state rather than from where the last one ended.

Parameters and priors
   Adam acts on raw values. With ``prior_weight='auto'`` the negative log
   prior is spread over the windows, so one epoch minimises the negative
   log posterior (MAP). On a log scale (``Positive``) the learning rate is
   a relative step; ``lr=0.01`` is the benchmarked default.

Noise ensembles
   A noisy model's single simulation differs from a trial-averaged
   recording by its own noise. Minimising the squared error then favours
   parameters that suppress noise. With ``n_noise=K``, each parameter set is
   simulated K times. The objective compares the ensemble mean with the
   data and subtracts the ensemble variance over K, an unbiased estimate of
   the expected squared error.

Correlated-noise likelihood (``NoiseWhitener``)
   Residuals of an evoked response are temporally and spatially correlated
   (ongoing oscillations, volume conduction). Treating them as independent
   makes posteriors 3–30× too narrow. ``NoiseWhitener`` estimates, from
   single trials or model simulations:

   * a projection that removes the null space (e.g. an average reference);
   * a least-squares autoregressive filter per component;
   * a time-varying scale;
   * a spatial whitening matrix.

   ``GaussianTimeSeries(whiten=W)`` then applies the Gaussian likelihood to
   whitened residuals.

Multi-start
   ``n_starts=S`` optimises S parameter sets as one batch and reports the
   best.


Posteriors
----------

Laplace (``laplace``)
   A Gaussian at the mode, with covariance from the curvature of the
   negative log posterior with respect to the raw parameters.

   * **Window starts:** by default (``starts='fixed'``) each window starts
     from the state the model reaches at the current values, held fixed
     under perturbation, as in truncated back-propagation. The objective is
     then a sum of independent window terms, accumulated window by window.
     ``starts='consistent'`` instead re-settles the model and simulates the
     whole recording at every evaluated point (common noise; gradient and
     Jacobian by central differences): the objective the data define,
     without truncation.
   * **Curvature:** by default the Gauss-Newton (Fisher) matrix ``JᵀJ`` of
     the whitened ensemble-mean residual. ``J`` comes from central
     differences with common noise, with no autograd graph. The ensemble
     mean's Jacobian includes how each member's noise path moves with the
     parameters, which adds ``Cov(J_k)/K`` to ``JᵀJ``. ``gn_debias=True``
     (default) subtracts that, using the spread of the per-member Jacobians,
     and projects the data term onto the positive semi-definite matrices.
     Without it, weakly identified directions of noisy models look too
     certain: on 200-region Jansen-Rit, the curvature along the feedforward
     gain ``g_f`` was 5× too large. Optionally, the exact Hessian (double
     back-propagation).
   * **Refinement:** ``refine=k`` first takes up to k saddle-free Newton
     steps from the Adam endpoint to the mode, each capped at 0.5 per raw
     coordinate and with backtracking. A check on independent noise rejects
     the refined mode if it is worse there.

Variational (``VariationalFitter``)
   A mean-field, low-rank or full-rank Gaussian q, fitted by maximising the
   evidence lower bound with reparameterised samples. It uses the same
   windowed loop, with the samples as the batch.

Neural posterior estimation (``inference.npe``)
   ``simulate_bank`` draws parameters from the prior and simulates them in
   batches. Nuisance variables, such as an unknown subject connectome, are
   drawn per simulation and so marginalised. ``train_flow`` fits a
   conditional normalizing flow ``q(raw θ | features)`` by maximum
   likelihood: affine couplings with complementary random masks, conditioned
   on an embedding of standardised features, optionally as an ensemble. The
   trained estimator gives the posterior of any data set without further
   simulation. This is the method for noise-driven data such as resting
   fMRI. For hundreds of parameters and features (e.g. 200 regions with
   per-region parameters) the default flow overfits; ``ARCH_REGULARISED``
   (12 instead of 8 couplings, a deeper feature embedding, dropout 0.1) with
   ``weight_decay=1e-4, lr_plateau=True`` gave the lowest validation loss
   and better calibration in the 200-region prototype.

Synthetic-likelihood ADVI (``inference.synthetic_likelihood``)
   Refines a posterior (typically NPE's) on one data set.
   ``SyntheticLikelihoodVI`` fits a full-rank Gaussian ``q`` over the raw
   parameters, optionally with a mean-field block of one log-weight per
   template edge (``EdgeWeights``, e.g. ``WongWang``'s ``edge_gain`` with a
   ``N(0, σ²)`` prior), which NPE cannot handle at that dimension. The
   likelihood of the observed summary features is Gaussian, with mean
   estimated from K simulations per draw and covariance pooled from recent
   per-realisation residuals (full with shrinkage to the diagonal, or
   diagonal plus low rank), held fixed within a step. Gradients are
   pathwise through the whole simulation. The K simulations are split in
   halves A and B and the cross term ``(m_A - s)ᵀ P m_B`` is differentiated
   with one factor detached, so the noisy mean does not bias the fit toward
   low-noise parameters. The result is the tail average of ``q``, as a
   ``GaussianPosterior`` whose samples include the edge parameter. Any
   model, differentiable summary and nuisance inputs (``values``,
   ``nuisance``) work. It is costly (hundreds of steps, each a batch of
   simulations with back-propagation), and its uncertainty is that of a
   Gaussian ``q`` under a locally constant covariance.


Validation
----------

``tests/`` checks numerics against the legacy and published code
(``JansenRitModel``, ``RNNWWD``), batch independence, gradients, and
posteriors against analytic answers. ``benchmarks/`` measures parameter
recovery and calibration on synthetic data from 6 to 200 regions, comparing
methods and the legacy fitter. ``benchmarks/README.md`` has the results.
