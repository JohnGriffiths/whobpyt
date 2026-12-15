# whobpyt package layout

```
core/        Param, ParameterSet, constraints (raw <-> value), priors
models/      NeuralMassModel base, JansenRit, LinearNetwork, MODELS registry
simulate/    Simulator (batched, chunked, seeded), stimuli, SimulationResult
inference/   objectives, Fitter (MAP, multi-start), VariationalFitter, laplace, sbi
analysis/    differentiable FC and PSD
io/, cli.py  YAML/JSON configs and the `whobpyt` command
compat.py    legacy -> current converters

datatypes/, run/, optimization/, models/jansen_rit/jansen_rit.py   legacy API (kept working)
archive/     frozen code for exact replications of published papers (was depr/)
```

Data flow: `ParameterSet.values(raw)` -> `{name: (B, *shape)}` ->
`model.forward(state, n_samples, stimulus, values)` -> outputs `(B, C, T)` ->
`objective(outputs, target)` -> `(B,)` -> fitter adds `-log prior` and steps.

See `AGENTS.md` at the repository root for conventions.
