# AGENTS.md — working on WhoBPyT

Guidance for AI coding agents (and humans) developing or using this repo.
`CLAUDE.md` points here.

## What this is

WhoBPyT simulates connectome-based neural mass models (Jansen-Rit for M/EEG,
reduced Wong-Wang with BOLD for fMRI, a linear network) in PyTorch and estimates their parameters from data by
gradient descent through the simulation, with Bayesian posteriors.

## Layout

| Path | Contents | Status |
|------|----------|--------|
| `whobpyt/core/` | `Param`, `ParameterSet`, constraints (incl. `SumZero`: raw (N-1,) -> value (N,)), priors | current |
| `whobpyt/models/` | `NeuralMassModel` base, `JansenRit`, `WongWang` (fMRI), `LinearNetwork`, registry `MODELS` | current |
| `whobpyt/simulate/` | `Simulator`, `SimulationResult`, `stimuli`, `ConnectomePrior` (connectome nuisance for NPE) | current |
| `whobpyt/inference/` | `Fitter` (MAP), `VariationalFitter`, `laplace`, `npe` (built-in NPE), `sbi`, `objectives` | current |
| `whobpyt/analysis/` | differentiable `fc`, `fc_similarity`, `psd`, BOLD summary statistics | current |
| `whobpyt/io/`, `whobpyt/cli.py` | YAML/JSON configs, `whobpyt` CLI | current |
| `whobpyt/compat.py` | legacy → current converters | current |
| `whobpyt/datatypes/`, `run/`, `optimization/`, `models/jansen_rit/jansen_rit.py` | legacy API (`ModelFitting`, `JansenRitModel`, `par`) | legacy, kept working; do not extend |
| `whobpyt/archive/` | frozen code for published papers (griffiths2022, momi2023/2025, ismail2026) | frozen; do not edit |
| `configs/` | example run configs | |
| `examples/` | sphinx-gallery scripts (`eg__*.py`) | |

## Environment and commands

```bash
# Python env with torch (lab machine):
PY=/external/rprshnas01/netdata_kcni/jglab/MemberSpaces/jdg/Software/miniforge3/envs/whobpyt_py312/bin/python
$PY -m pytest -q                      # full suite (pytest config puts this checkout first on sys.path)
$PY -m pytest -q -m "not slow"        # skip slower tests
$PY -m pytest -q tests/test_jr_legacy_equivalence.py   # numerics regression vs legacy
$PY -m whobpyt.cli info --model jansen_rit             # JSON: models + default params
$PY -m whobpyt.cli simulate configs/jr_toy_simulate.yaml --out runs/jr_sim
$PY -m whobpyt.cli fit configs/jr_toy_fit.yaml --out runs/jr_fit
```

The first import of `torch.optim` in a process can take ~40 s on the network
filesystem (torch lazily imports `torch._dynamo`); this is not a hang.

## Core conventions (read before changing code)

1. **Batch dimension everywhere.** Parameter values reach a model as a dict
   `{name: (B, *param_shape)}` (`ParameterSet.values()`); states are
   `(B, N, ...)`; outputs are `(B, channels, T)`; objectives return `(B,)`.
   `B` is used for multi-start fitting, posterior samples and sweeps. Never
   write code that assumes `B == 1`.
2. **Models are functional in their parameters.** `forward(state, n_samples,
   stimulus, values, generator) -> (outputs, new_state)`. Do not read
   `self.params[...]` inside `forward` except via `self.resolve_values(values)`.
3. **Raw vs value.** Optimisers and posteriors act on unconstrained raw
   tensors; `Param.constraint` maps raw → value. Priors are on the value by
   default and `Param.log_prior` adds the Jacobian. Keep this split.
4. **Stimulus shape** is `(B or 1, N, n_samples, steps_per_sample)`; build it
   with `whobpyt.simulate.stimuli`. Legacy `(N, steps, T)` arrays convert with
   `compat.stimulus_from_legacy`.
5. **Randomness** goes through the `generator` argument (seeded
   `torch.Generator`); never call `np.random` inside models.
6. **Legacy numerics are a contract.** `JansenRit` with default options must
   match the legacy `JansenRitModel` (test `test_jr_legacy_equivalence.py`).
   New numerical behaviour goes behind an option (e.g. `delay_mode='linear'`,
   `noise_scaling='sde'`), default off.
7. **Docstrings**: numpydoc, and state tensor shapes for every array argument.

## Adding a model

1. Create `whobpyt/models/<name>.py` subclassing `NeuralMassModel`; set
   `state_names`, `output_names`, `model_name`; implement `initial_state`
   and `forward` following the conventions above. Provide
   `default_params(...) -> ParameterSet`.
2. Register it in `whobpyt/models/__init__.py` (`MODELS`).
3. Tests: shapes for `B > 1`, determinism with a seeded generator, gradient
   flows to every fitted parameter, **batch independence** (each batch
   member, with noise off, equals the same member simulated alone, for
   batched states and batched parameter values; copy
   `tests/test_simulate.py::test_batch_members_are_independent`), and (if
   possible) a parameter-recovery test on noise-free synthetic data.

   Batch independence matters: noise ensembles, multi-start and posterior
   sampling all assume members don't interact. A batch-1 index passed to
   `torch.gather` returns batch-1 output, which silently broadcasts
   member 0's values to every member. That bug coupled all ensemble members
   of `JansenRit` until December 2026.

## Adding an objective

Subclass `whobpyt.inference.objectives.Objective`, implement
`forward(outputs, target) -> (B,)`. Set `is_likelihood = True` only if it is a
proper negative log-likelihood (needed for calibrated posteriors). Learnable
objective parameters go in `self.params` as `Param`s.

## Inference: which method when

- `Fitter` (MAP, `n_starts>1` for multi-start) — point estimates; the default.
- `laplace(...)` after MAP — fast Gaussian posterior with correlations, for
  scalar/small parameters. Needs a likelihood objective.
- `VariationalFitter(family='lowrank'|'fullrank'|'meanfield')` — posterior via
  the same windowed loop. A check on Laplace, not better calibrated (see
  `benchmarks/README.md`, "Variational inference"): use `fullrank`, start
  narrow (`init_scale` at or below the expected posterior s.d., or
  `init=<laplace posterior>`), run ≥100 epochs and check that q's s.d. has
  stopped changing; its width converges slowly and depends on the start.
  Mean-field is too narrow when parameters are correlated.
- `inference.npe` (`simulate_bank` → `train_flow` → `NPEEstimator.posterior`)
  — neural posterior estimation on summary statistics, no extra dependency;
  proper treatment of stochastic dynamics, amortised over subjects. The
  method of choice for resting-state fMRI (`analysis.bold_summaries`).
  `inference.sbi.run_npe(backend='sbi')` uses the `sbi` package instead.
  For hundreds of parameters/features (e.g. 200 regions with node gains) train
  with `train_flow(..., **ARCH_REGULARISED, weight_decay=1e-4, lr_plateau=True)`;
  the default flow overfits there. Unknown subject connectomes: draw them with
  `simulate.ConnectomePrior` (parametric or an empirical pool) as `nuisance`;
  it also supplies the least-squares `node_gain` target.
- `SyntheticLikelihoodVI` — full-rank Gaussian q fitted with a Gaussian
  synthetic likelihood on summary features, gradients through the whole
  simulation; start it from an NPE posterior (`init=`) to refine one subject,
  optionally with one weight per connection (`EdgeWeights`).

`prior_weight='auto'` makes one epoch minimise the negative log posterior.
The legacy objective (`CostsJR`) corresponds to `TimeSeriesRMSE` with
`prior_weight=1` and a different, ReLU-based prior penalty.

## Fitting recommendations (from `benchmarks/`, see `benchmarks/README.md`)

Recipe for an evoked (trial-averaged) response from a noisy model:

```python
from whobpyt.inference import Fitter, GaussianTimeSeries, NoiseWhitener, laplace
W = NoiseWhitener.from_model(model, T, stimulus=stim, n_trials=64, warmup=2000)
obj = GaussianTimeSeries(sigma=1.0, whiten=W)       # or NoiseWhitener.from_trials(single_trials)
Fitter(model, obj, lr=0.01, n_noise=8).fit(y, stimulus=stim, epochs=40, window=100,
                                            warmup=2000, rewarmup=400)
post = laplace(model, obj, y, window=100, stimulus=stim, warmup=2000,
               n_noise=128, refine=5, apply=True)  # exact mode + Gaussian posterior
                                                   # (Gauss-Newton curvature by default)
```

- Fitted positive parameters: `constraint=Positive()` with `LogNormal` priors,
  `lr≈0.01` (a relative step). Truths far from the prior need about 40–50 epochs.
- `n_noise=8` or more for noisy models: the objective compares the ensemble mean
  with the target and removes the noise bias. Without it, fits drift toward
  noise-suppressing parameters.
- `window=100` samples rather than 20 (5–10× more accurate).
- Finish with `laplace(refine=5, apply=True)`: Adam ends about one step (1%)
  from the mode, and the Newton steps remove that. They use one fixed noise
  ensemble: use `n_noise=128` (32 is enough at high SNR; at low SNR 128
  halves the error on weakly identified parameters). `info['refine_rejected']`
  reports when a held-out-noise check rejected the refinement. The default
  Gauss-Newton curvature (`hessian='gn'`) matches the exact Hessian on the
  benchmarks at a third of the time and little memory. It is debiased for the
  noise ensemble by default (`gn_debias=True`); without that, weakly
  identified directions of noisy models come out several times too certain
  (200 regions: 95% coverage 0.71 → 0.91, z s.d. 3.9 → 1.2). For large networks
  also pass `starts='consistent'`. Use `hessian='exact'`
  for objectives without a `residual`.
- Use a whitened likelihood (`whiten=NoiseWhitener...`) whenever posterior
  widths matter. With the i.i.d. likelihood, Jansen-Rit posteriors are 3–30×
  too narrow. Whitened: calibrated at low noise, about 1.6× too narrow at very low SNR.
- `n_starts>1` did not help on the benchmarks (they are unimodal from the prior
  mean); it is cheap insurance for wide priors.
- `rewarmup` before each recording so every epoch starts from rest.

## Gotchas

- Pointwise time-series losses on *stochastic* simulations compare different
  noise realisations; prefer evoked (low-noise) targets, FC/PSD objectives,
  `fixed_noise=True`, or SBI.
- Integer delays (`delay_mode='legacy'`) give zero gradient for `mu`.
- Fitting state carries across windows/epochs (as in the legacy code); use
  `rewarmup` to re-settle the model before each recording.
- Example datasets download to `~/.whobpyt/data` (several GB for the
  Momi datasets). Set `WHOBPYT_DATA=/some/large/disk` to put them elsewhere.
