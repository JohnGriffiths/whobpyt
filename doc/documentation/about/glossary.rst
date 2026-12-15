Glossary
========

.. glossary::
   :sorted:

   Whole-brain model (WBM)
      A dynamical systems model that simulates activity across many brain regions at once, using region-to-region coupling and neural state equations.

   Connectome-based neural mass model (CNMM)
      In this project, a neural mass model coupled by a structural connectivity matrix (``sc``), with optional distance-based delays (``dist``) and a measurement model.

   Neural mass model (NMM)
      A reduced biophysical model of population activity per region. In WhoBPyT, models subclass ``whobpyt.models.NeuralMassModel`` (``JansenRit``, ``WongWang``, ``LinearNetwork``).

   Structural connectivity (SC)
      The inter-regional coupling matrix used for long-range interactions (the ``sc`` argument of a model), often derived from diffusion MRI tractography.

   Distance matrix
      Pairwise inter-regional distances (``dist``). Divided by the conduction parameter ``mu``, they give delays in output samples.

   Lead field matrix
      A source-to-sensor projection matrix (``lead_field``, parameter ``lm``) that maps simulated source activity to M/EEG channel space.

   State variables
      Dynamical variables integrated by the model at each step. ``JansenRit``: ``P``, ``E``, ``I`` and their velocities ``Pv``, ``Ev``, ``Iv``. ``WongWang``: ``E``, ``I`` and the haemodynamic ``x``, ``f``, ``v``, ``q``.

   Output variables
      Simulated observables exposed by a model for fitting (``output_names``): ``eeg`` for ``JansenRit``, ``bold`` for ``WongWang``.

   Batch dimension
      The leading dimension ``B`` of every parameter value, state and output. It carries parameter sweeps, multi-start fits, noise ensembles and posterior draws, so these run as one simulation.

   Raw value
      The unconstrained number an optimiser or posterior works on. A parameter's constraint maps it to the parameter value (``Positive``: exp; ``Interval``: scaled sigmoid).

   Parameter object
      ``whobpyt.core.Param``: a value, whether it is fitted, a constraint and a prior. ``ParameterSet`` holds a model's parameters.

   Windowed fitting
      Truncated back-propagation through time: the recording is split into windows. Each window is simulated from the state the previous one reached, and gradients flow back through one window at a time.

   Noise ensemble
      ``n_noise`` simulations of the same parameters with independent noise. Fits compare the ensemble mean with the data and correct for the ensemble variance (``debias``).

   Objective function / loss
      A differentiable criterion minimised during fitting, subclassing ``whobpyt.inference.Objective``, e.g. ``GaussianTimeSeries``, ``FCCorrelation``, ``PSDLogMSE``. A likelihood (``is_likelihood = True``) is needed for calibrated posteriors.

   Whitened likelihood
      A Gaussian likelihood applied to residuals passed through a ``NoiseWhitener``, which removes their temporal and spatial correlations.

   MAP estimate
      Maximum a posteriori: the parameter values minimising the negative log posterior. This is what ``Fitter`` with ``prior_weight='auto'`` finds.

   Laplace approximation
      A Gaussian posterior centred at the mode, with covariance from the inverse curvature of the negative log posterior (``inference.laplace``).

   Neural posterior estimation (NPE)
      Simulation-based inference: a neural density estimator is trained on simulated (parameters, summary statistics) pairs to give ``p(parameters | statistics)`` for any data set (``inference.npe``).

   Summary statistics
      Low-dimensional features of the data used by NPE, e.g. BOLD autocorrelation and FC statistics (``analysis.bold_summaries``).

   External input / stimulus
      The input tensor ``(B or 1, regions, samples, steps_per_sample)`` supplied to a simulation, built with ``whobpyt.simulate.stimuli``. It is zero for resting-state modelling.

   Legacy API
      The original classes (``ModelFitting``, ``JansenRitModel``, ``whobpyt.datatypes.Parameter`` and ``Timeseries``, ``Costs*``). They are kept working and used by the paper replications; see :ref:`legacy-api`.
