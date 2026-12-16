# Benchmarks

| Script | Question |
|---|---|
| `recovery.py` | Do fitted parameters match the parameters that generated the data? Legacy `ModelFitting` vs configurations of the new `Fitter`, optionally with a Laplace posterior. |
| `calibration.py` | Do Laplace / variational intervals on the linear model contain the truth at the nominal rate? |
| `report.py` | Tables (errors, success, posterior coverage) and trajectory figures from `recovery.py` output. |
| `reevaluate.py` | Re-score recovery results with 64-trial predicted responses. |
| `slurm_recovery.sh` | Run `recovery.py` on one cluster node (24 workers). |
| `objective_check.py`, `independence_check*.py`, `gradient_bias.py`, `loss_landscape.py`, `whitening_check.py` | Diagnostics used to find the problems described below. |

Results are JSON lines in `results/` (one row per condition × seed × method),
so runs can be resumed, extended and re-analysed.

```bash
PY=/external/rprshnas01/netdata_kcni/jglab/MemberSpaces/jdg/Software/miniforge3/envs/whobpyt_py312/bin/python
PYTHONPATH=. $PY benchmarks/recovery.py --out benchmarks/results/new.jsonl \
    --conditions small_lownoise --seeds 0 1 2 3 --methods legacy white_ens8_w100_refine --jobs 8
sbatch benchmarks/slurm_recovery.sh benchmarks/results/new.jsonl "small_highnoise" "$(seq -s ' ' 0 15)" \
    "white_ens8_w100_refine white_oracle_ens8_w100" 40          # cluster, 24 cores
$PY benchmarks/report.py benchmarks/results/new.jsonl --fig benchmarks/results/new.png
```

## Recovery protocol

This follows `examples/eg__getting_started.py`. It uses a toy connectome and Jansen-Rit with true
parameters drawn uniformly from a range around the prior means, per seed.
The target is an evoked EEG averaged over 8 trials (16 in `medium_many_noisy`):
600 samples, with a 5-sample pulse into region 0 at 100 ms. Every method starts
at the prior means. *Success* means every fitted parameter ends within 10% of the truth.

| condition | regions / channels | `std_in` | fitted parameters |
|---|---|---|---|
| `small_lownoise` | 6 / 4 | 1 | a, b, g |
| `small_highnoise` | 6 / 4 | 20 (low SNR) | a, b, g |
| `medium_lownoise` | 20 / 8 | 1 | a, b, g |
| `medium_many` | 20 / 8 | 1 | a, b, g, g_f, g_b, c1, c3 |
| `medium_many_noisy` | 20 / 8 | 10 | a, b, g, g_f, g_b, c1, c3 |
| `large_lownoise` | 200 / 60, real anatomy | 1 | a, b, g |
| `large_many` | 200 / 60, real anatomy | 1 | a, b, g, g_f, g_b, c1, c3 |
| `large_many_noisy` | 200 / 60, real anatomy | 10 | a, b, g, g_f, g_b, c1, c3 |

The `large_*` conditions use the `eg__tmseeg` data (`fetch_egtmseeg`):
the Schaefer-200 connectome (log1p, Frobenius-normalised), Euclidean
centroid distances, and subject 1's 60-channel lead field (rescaled to the toy
lead field's s.d.). The pulse enters through the TMS stimulation weights, not region 0. The
anatomy is the same for every seed; only the true parameters and the noise differ.
Residual noise in the target is about 2% of the clean signal's s.d. in `large_many`, and 21% in
`large_many_noisy`; `medium_many_noisy` is 11%.

Main methods (all in `METHODS` in `recovery.py`):

| name | what it is |
|---|---|
| `legacy` | `ModelFitting` + `CostsJR`, settings from the getting-started example |
| `map_lr01_ens8_w100` | `Fitter`: log-space parameters with log-normal priors, Gaussian likelihood, `lr=0.01`, `n_noise=8` (noise ensemble, bias-corrected), `window=100` |
| `white_ens8_w100_refine` | as above with a **whitened** likelihood (`NoiseWhitener.from_model` at the starting guess), then `laplace(refine=5, n_noise=32)` |
| `*_oracle_*` | same, but **started at the true values**: its error is the floor set by the data |

## Results (December 2026, 16 seeds for the small network and 8 for the medium networks, 40 epochs)

Median relative error per parameter (a / b / g) and success rate.
Legacy results use 25 epochs and 4 seeds; legacy barely moves after the first few epochs.

| condition | legacy | `map_lr01_ens8_w100` | whitened + refined mode | oracle (from truth) |
|---|---|---|---|---|
| small, low noise | 3.8 / 9.1 / 8.7 %, 1/4 | 0.2 / 0.2 / 0.3 %, 16/16 | 0.13 / 0.25 / 0.10 % | 0.3 / 0.3 / 0.3 % |
| small, high noise | 4.3 / 14.8 / 9.8 %, 1/4 | 1.0 / 4.9 / 3.2 %, 13/16 | 1.4 / 5.8 / 2.3 %, 15/16 | 2.0 / 4.4 / 2.1 % |
| medium, low noise | 3.6 / 8.5 / 9.2 %, 1/4 | 0.3 / 0.5 / 0.3 %, 8/8 | | 0.3 / 0.5 / 0.4 % |

Seven fitted parameters (a, b, g, g_f, g_b, c1, c3; 20 regions, 8 seeds), refined modes.
The figures are the median over parameters of the per-parameter median error, then success:

| condition | legacy | i.i.d. likelihood + refine | whitened + refine | oracle (from truth) |
|---|---|---|---|---|
| 7 params, low noise | 8.1 %, 0/8 | 0.6 %, 2/8 (g_f 13 %) | **0.2 %, 7/8** (g_f 3.6 %) | 0.6 %, 8/8 |
| 7 params, noisy | 17 %, 0/8 | 5.1 %, 0/8 (g_f 54 %) | **1.7 %, 4/8** (g_f 14 %) | 2.3 %, 5/8 |

`g_f` (the feedforward gain) is the weakly identified parameter; every other
parameter is recovered within about 2% even in the noisy case.

"Refined mode" is the Laplace mean after Newton refinement. On the same CPU,
the new fitter takes about half the legacy time per epoch (8-member ensemble included).

### Posterior calibration (Laplace, whitened likelihood, refined mode)

| condition | 95% coverage a / b / g | z s.d. (1 = calibrated) |
|---|---|---|
| small, low noise, `window=100` | 1.00 / 1.00 / 1.00 | 0.7 (slightly conservative) |
| small, low noise, `window=600` | 0.94 / 0.88 / 0.94 | 1.0 |
| small, high noise, `window=100` | 0.75 / 0.56 / 0.75 | 1.4–1.8 (too narrow) |
| small, high noise, `window=600` | 0.69 / 0.69 / 0.94 | 1.2–1.7 |
| 7 params, low noise | 1.00 (all parameters) | 0.8 |
| 7 params, noisy (`laplace_noise=32`) | 0.71 | 2.0 |
| 7 params, noisy (`laplace_noise=128`) | 0.86 | 1.4 |

For comparison, the i.i.d. Gaussian likelihood gives z s.d. of 3–4 (low noise)
and 23–30 (high noise): **do not use its posterior widths for Jansen-Rit**.
On the linear model (`calibration.py`, 40 replicates) Laplace and full-rank VI
are calibrated: 95% coverage 0.93–1.00, z s.d. 0.86–1.09.

### 200 regions (real anatomy, 60 stimulated/recorded channels, 8 seeds, CPU)

Laplace with `starts='consistent'`, `n_noise=128`, `refine=5`, about 3 h per fit
on 24 CPUs. "Plain GN" is the Gauss-Newton curvature of the ensemble-mean
residual; "debiased" is the default `gn_debias=True` (below).

| condition | curvature | median error | success | g_f error | 95% coverage | z s.d. |
|---|---|---|---|---|---|---|
| low noise, a/b/g | plain (64 members) | 0.07% | 8/8 | – | 0.96 | 1.2 |
| low noise, a/b/g | debiased | 0.08% | 8/8 | – | 0.83 | 1.4 |
| 7 params, low noise | plain | 0.21% | 1/8 | 10.3% | 0.71 | 3.9 |
| 7 params, low noise | **debiased** | 0.17% | 4/8 | **5.2%** | **0.91** | **1.2** |
| 7 params, noisy | plain | 1.41% | 2/8 | 7.9% | 0.77 | 1.9 |
| 7 params, noisy | **debiased** | 1.51% | 2/8 | 13.8% | **0.89** | **1.3** |

Fixed noise starts instead of consistent starts (`dgn128`) were cut short by the
12 h limit (7 fits). They gave similar results except one noisy fit with `g_f` 33% off;
use `starts='consistent'` at this size.
Files: `results/large_cdgn128.jsonl`, `large_cgn128.jsonl`, `large_cgn64.jsonl`,
`large_dgn128.jsonl`.

**Why the plain Gauss-Newton matrix was overconfident.** The curvature is built
from the Jacobian of the *ensemble-mean* residual, J̄ = mean over K members of J_k.
Each member's Jacobian carries its own noise-path term, so J̄ᵀJ̄ = E[J]ᵀE[J] +
Cov(J_k)/K: the noise adds spurious curvature. Along the weak `g_f` ridge at 200
regions this term dominated. The plain GN curvature along the line from mode to truth was 45
against a profile curvature of 9 (seed 6), so `g_f` intervals were about 2× too narrow
(z up to 20). The debiased matrix subtracts the between-member Jacobian
covariance divided by K and projects onto the positive semi-definite cone;
along the same line it gives 9.1. Refinement steps are limited to 0.5 per raw
coordinate (trust region), since the less curved matrix allows larger steps. On the
small/medium problems the change is negligible (`results/pair_small_medium_deb.jsonl`):
same errors, coverage within ±0.04. Debiasing needs enough members; use
`n_noise≥16`, 128 at low SNR.

## What was wrong, and what fixed it

In order of impact:

1. **Batch members were coupled (bug, fixed).** `JansenRit._delay_terms` passed
   a batch-1 index to `torch.gather`, whose output takes the index's shape.
   Every batch member therefore received member 0's delayed input. Noise-ensemble
   members shared a component (Var(ensemble mean) was 1.745× its
   independent value), so the bias correction failed. The expected loss was not
   minimised at the truth, and fits at high noise drifted 5–10% (a, b up, g down)
   even when started at the truth. Multi-start runs were coupled too. B=1 simulations (and the legacy-equivalence tests) were
   unaffected. Found with `objective_check.py` (512 replicates) and the
   `independence_check*.py` bisection. Now covered by
   `tests/test_simulate.py::test_batch_members_are_independent`. After the
   fix: ratio 0.998, and the loss is minimised at the truth.
2. **Noisy model vs a trial-averaged target is biased.** One simulated trial
   compared with an average adds the model's own variance to the loss.
   Fits then drift toward noise-suppressing parameters, with errors of
   100–300%. Fix: noise ensembles (`n_noise`) with the bias correction
   (`debias`, default on).
3. **The legacy fitter barely moves.** With lr 0.5 on parameters of order 100
   and its prior penalty, it ends near its starting point.
4. **Step size and windows.** In log space `lr` is a relative step: 0.05
   oscillates, 0.01 is reliable (the new default). 20-sample windows give
   truncated, noisy gradients; 100-sample windows are 5–10× more accurate.
   Truths far from the prior need about 40–50 epochs at lr 0.01. Cosine schedules from
   0.03–0.05 did not help.
5. **Adam stops about one step from the mode.** With lr 0.01 the endpoint jitters
   by about 1%, many posterior s.d. when the data are informative.
   `laplace(refine=k)` takes Newton steps on the exact objective, recovering
   the mode (low-noise error 0.1–0.25%).
6. **The i.i.d. likelihood overcounts information.** Residuals of an evoked
   average are ongoing, oscillatory, spatially mixed noise.
   `NoiseWhitener` (projection, least-squares AR, time-varying scale,
   spatial whitening) makes the residual white (`whitening_check.py`:
   autocorrelation ≈ 0; block-sum variance 0.8–1.1× white). An earlier
   Yule-Walker version left lag-1 correlation of 0.86.
   Whitening is estimated from 64 trials simulated at the starting guess. It
   works as well as one estimated at the truth.

7. **Delay lookup cost grew with N² × history (performance, fixed).** The
   delayed input gathered from a `(B, N, N, D)` expanded view of the history.
   That is cheap forward, but its backward allocated and zero-filled a
   dense (B, N, N, D) tensor every output sample (160M floats at N=200,
   D=500, B=8). The lookup is now one gather on the flattened `(B, N·D)`
   history. The instantaneous (sub-sample delay) product is also skipped when no
   connected pair needs it. One 100-sample window, forward + backward,
   at N=200, B=8, one thread: 58 s → 6 s. Covered by
   `tests/test_simulate.py::test_delay_lookup_matches_reference`.

## fMRI: reduced Wong-Wang + BOLD with built-in NPE (`fmri_npe.py`)

This reproduces the 2-parameter NPE study of the Bayesian RWW prototypes
(`whobpyt_rww_add/bayes_proto`) with the current API:
- **Model:** `WongWang` on the Hagmann-66 connectome, 1200 TRs.
- **Prior:** g ~ U(10, 90), g_EE ~ U(0.8, 3.2).
- **Connectome:** each subject's is unknown (template × exp(N(0, 0.2²)) per
  connection) and marginalised.
- **Features:** the 12 statistics of `analysis.bold_summaries`.
- **Bank and estimator:** 20,480 training simulations (12 CPU-minutes per 512 draws, about 10 minutes on one
  24-CPU node). An ensemble of 5 coupling flows (`inference.train_flow`), each trained in about 9 minutes.
- **Evaluation:** on 1,024 held-out prior draws (`results/fmri_npe/evaluation.jsonl`).

| features | g: r / MAE | g_EE: r / MAE | 50% / 90% coverage (g, g_EE) | prototype (r g / g_EE) |
|---|---|---|---|---|
| all 12 | 0.987 / 2.6 | 0.964 / 0.13 | 0.47, 0.50 / 0.91, 0.91 | 0.98 / 0.98 |
| autocorrelation only (0–6) | 0.973 / 3.4 | 0.934 / 0.17 | 0.48, 0.47 / 0.89, 0.88 | 0.96 / 0.96 |
| FC only (7–11) | 0.898 / 7.0 | 0.880 / 0.23 | 0.50, 0.52 / 0.91, 0.90 | 0.73 / 0.81 |

- **Calibration:** posteriors are calibrated, and rank histograms are close to uniform.
- **Comparison with the prototype:** the prototype's numbers are on its 50 study6 subjects. Ours on the first 50 held-out draws: g r 0.993, MAE 2.1; g_EE r 0.964, MAE 0.13. The prototype used a mixture-density network for this 2-parameter case. It was a little better on g_EE (MAE 0.09); the flow is better with FC-only features.
- **g–g_EE trade-off:** the mean posterior correlation between g and g_EE is −0.84 (the valley trade-off).

Point-estimate fitting of the same model (grid + gradient, `recovery_improved`) reached r 0.89 / 0.79.

The new model, `models.WongWang`, reproduces the paper's `RNNWWD` exactly (`tests/test_wong_wang.py`), including its
time step. `tr // step_size` = `0.75 // 0.05` = 14 in floating point, so the paper's code (and the
prototypes) integrate 14 steps of 0.05 per TR, not 15. The default `sample_period=0.7` keeps that.

## fMRI at 200 regions (`rww200.py`)

Reproduces the "regional noise + empirical SC" NPE of the Schaefer-200
Bayesian RWW prototype (`whobpyt_rww_add/bayes_proto/schaefer200`:
`genemp.py`, `bankemp.py`, `npehet.py`; results `out_emp` and `out_emp_pca`
in its `STATUS.md`) with the current API.

- **Model:** `WongWang` on the Schaefer-200 template, HCP timing
  (`dt=0.048, sample_period=0.72`: 15 steps per TR of 0.72 s), 1200 TRs after
  100 discarded, observation noise 0.021, g_IE / g_EI / I_0 nominal.
- **Inferred (401 coordinates):** g ~ U(10, 90) and g_EE ~ U(0.8, 3.2)
  (`Interval`, logit coordinates); shared state noise `sigma_in`
  log-uniform on [0.01, 0.05]; regional deviations `sigma_in_dev`
  (`Param.sum_zero(200, 0.8)`, effective noise `sigma_in * exp(dev)`); node
  gains `node_gain` (`Param.sum_zero(200, 0.2)`).
- **Connectome:** `ConnectomePrior(template, pool=<180 training subjects' SCs>,
  sig_xi=0.1)` as the nuisance of `simulate_bank`. It supplies each
  simulation's connectome and, as the `node_gain` target, its least-squares
  node gains relative to the template. SCs are read from the prototype's
  `data/sc.npz` (`--data`) on the lab machine, otherwise from
  `fetch_egschaefer200sc()` (Google Drive zip); nothing HCP-derived is copied into the repo (the
  test sets' connectomes are redrawn from it, seeded, at evaluation).
- **Features:** `bold_node_summaries(bold, template, sc_weighted=True)`
  (1612, "v2"), optionally plus `FCPCA(500)` scores fitted on the first 8
  bank files (8192 simulations).
- **Flow:** `train_flow(..., **ARCH_REGULARISED, weight_decay=1e-4,
  lr_plateau=True, patience=30, max_epochs=500)`, single flow.
- **Bank:** files of 1024 prior draws, 64 simulations per batch: about 6 min
  per file on 8 CPUs (0.35 s per simulation). 80 training files
  (81,920 draws); 4 files (4096) for calibration; "cohort" (50 draws from the
  training prior); "realsc" (the 20 held-out subjects' own SCs, 3 simulations
  each, target = their LS node gains). The whole bank (86 files, 4.9 GB, FC
  stored as float16) took 31 min of wall time with 14–20 concurrent 8-CPU jobs.
- **Training** on 24 CPUs: 40 files (38,912 training pairs after the 5%
  validation split): 6.5–10 s per epoch, early stop after about 210 epochs
  (24–36 min). 80 files (77,824 pairs): 13 s per epoch, stopped by the
  500-epoch cap while still improving (110 min). 200 files (194,560 pairs,
  as in the prototype; 96 GB RAM): 50 s per epoch, 500 epochs (7 h), still
  improving slowly after two learning-rate halvings. Evaluation: 2–3 min on
  8 CPUs.
- **Metrics** (as `npehet.py`): SBC-style 90% coverage (rank of the truth
  among 500 posterior draws within the central 90%), per parameter group,
  on the 4096 calibration draws; on cohort / realsc (2000 draws each):
  r and MAE of the posterior mean of g, g_EE; log-r of `sigma_in`;
  median within-subject r of the posterior means of η and δ with the truth,
  and their mean posterior sd over the prior sd; r(true SC, template) vs
  r(true SC, posterior-mean SC).

```bash
REPO=...; PY=...; L=$REPO/benchmarks/results/rww200
sbatch -p medium -c 8 --mem=16G -t 3:00:00 --array=0-85%20 -o $L/%x-%A_%a.log --wrap \
  "cd $REPO && PYTHONPATH=$REPO $PY benchmarks/rww200.py bank --n-train-tasks 80 --index \$SLURM_ARRAY_TASK_ID"
sbatch -p medium -c 24 --mem=64G -t 12:00:00 -o $L/%x-%j.log --wrap \
  "cd $REPO && PYTHONPATH=$REPO $PY benchmarks/rww200.py train --pca 500 --n-train-tasks 80 --threads 24"
sbatch -p medium -c 8 --mem=32G -t 6:00:00 -o $L/%x-%j.log --wrap \
  "cd $REPO && PYTHONPATH=$REPO $PY benchmarks/rww200.py evaluate --pca 500 --n-train-tasks 80 --threads 8"
$PY benchmarks/rww200.py report          # -> results/rww200/comparison.md
```

Results (`results/rww200/eval_*.json`, `comparison.md`; prototype numbers from
`out_emp*/summary.json`, trained on 194,560 pairs):

| Features | Source | Val. NLL | SBC g / g_EE / sigma / η / δ | g r (MAE) | g_EE r | δ r | η r | η sd ratio | SC r (template -> posterior) |
|---|---|---|---|---|---|---|---|---|---|
| v2 | prototype (194560 train), cohort | 332.5 | 0.95 / 0.92 / 0.95 / 0.86 / 0.93 | 0.87 (8.3) | 0.56 | 0.63 | 0.20 | 0.75 | 0.900 -> 0.900 (48%) |
| v2 | prototype (194560 train), realsc | 332.5 | 0.95 / 0.92 / 0.95 / 0.86 / 0.93 | 0.94 (6.8) | 0.72 | 0.63 | 0.22 | 0.75 | 0.910 -> 0.910 (43%) |
| v2 | whobpyt (38912 train), cohort | 445.3 | 0.90 / 0.90 / 0.97 / 0.81 / 0.89 | 0.92 (6.6) | 0.36 | 0.53 | 0.22 | 0.66 | 0.902 -> 0.903 (44%) |
| v2 | whobpyt (38912 train), realsc | 445.3 | 0.90 / 0.90 / 0.97 / 0.81 / 0.89 | 0.83 (9.7) | 0.37 | 0.55 | 0.24 | 0.66 | 0.910 -> 0.910 (40%) |
| v2 | whobpyt (77824 train), cohort | 384.3 | 0.94 / 0.91 / 0.99 / 0.83 / 0.92 | 0.94 (5.8) | 0.54 | 0.63 | 0.22 | 0.70 | 0.902 -> 0.903 (42%) |
| v2 | whobpyt (77824 train), realsc | 384.3 | 0.94 / 0.91 / 0.99 / 0.83 / 0.92 | 0.87 (8.7) | 0.50 | 0.62 | 0.21 | 0.70 | 0.910 -> 0.910 (37%) |
| v2 | whobpyt (194560 train), cohort | 330.5 | 0.95 / 0.93 / 0.91 / 0.86 / 0.93 | 0.94 (5.4) | 0.58 | 0.64 | 0.25 | 0.75 | 0.902 -> 0.903 (44%) |
| v2 | whobpyt (194560 train), realsc | 330.5 | 0.95 / 0.93 / 0.91 / 0.86 / 0.93 | 0.90 (8.1) | 0.63 | 0.64 | 0.24 | 0.75 | 0.910 -> 0.910 (43%) |
| pca500 | prototype (194560 train), cohort | 326.7 | 0.96 / 0.92 / 0.98 / 0.90 / 0.94 | 0.88 (8.2) | 0.57 | 0.66 | 0.52 | 0.69 | 0.900 -> 0.905 (82%) |
| pca500 | prototype (194560 train), realsc | 326.7 | 0.96 / 0.92 / 0.98 / 0.90 / 0.94 | 0.92 (7.5) | 0.71 | 0.67 | 0.26 | 0.70 | 0.910 -> 0.909 (35%) |
| pca500 | whobpyt (38912 train), cohort | 442.3 | 0.90 / 0.89 / 0.97 / 0.82 / 0.89 | 0.93 (5.8) | 0.45 | 0.56 | 0.31 | 0.63 | 0.902 -> 0.904 (58%) |
| pca500 | whobpyt (38912 train), realsc | 442.3 | 0.90 / 0.89 / 0.97 / 0.82 / 0.89 | 0.84 (9.2) | 0.37 | 0.54 | 0.29 | 0.63 | 0.910 -> 0.910 (43%) |
| pca500 | whobpyt (77824 train), cohort | 384.9 | 0.95 / 0.91 / 0.99 / 0.85 / 0.92 | 0.93 (6.0) | 0.56 | 0.64 | 0.43 | 0.66 | 0.902 -> 0.906 (70%) |
| pca500 | whobpyt (77824 train), realsc | 384.9 | 0.95 / 0.91 / 0.99 / 0.85 / 0.92 | 0.86 (8.5) | 0.50 | 0.63 | 0.27 | 0.67 | 0.910 -> 0.910 (40%) |
| pca500 | whobpyt (194560 train), cohort | 323.4 | 0.95 / 0.92 / 0.99 / 0.89 / 0.94 | 0.95 (5.6) | 0.65 | 0.67 | 0.56 | 0.69 | 0.902 -> 0.908 (76%) |
| pca500 | whobpyt (194560 train), realsc | 323.4 | 0.95 / 0.92 / 0.99 / 0.89 / 0.94 | 0.89 (8.3) | 0.56 | 0.68 | 0.30 | 0.70 | 0.910 -> 0.910 (38%) |

"SBC" columns: coverage on the 4096 calibration draws (η, δ: all 199/200
elements pooled). "η sd ratio": mean posterior sd over the prior sd 0.2
(as in the prototype). SC: mean r of the true connectome with the template
and with the posterior-mean connectome (share of simulations improved).

- **Training-set size dominates.** Validation NLL falls from 442–445 (39k)
  to 384–385 (78k) and 323–331 (195k); the prototype reached 327–333 with
  the same 195k. With 39k pairs
  the posteriors of the global parameters are slightly overconfident
  (90% coverage 0.89–0.90) and η is clearly overconfident (0.81).
- **At 195k (the prototype's training-set size) whobpyt matches or beats
  the prototype.** Validation NLL 330.5 (v2) and 323.4 (PCA) against 332.5
  and 326.7. Calibration g / g_EE / η / δ 0.95 / 0.92–0.93 / 0.86–0.89 /
  0.93–0.94 (prototype 0.95–0.96 / 0.92 / 0.86–0.90 / 0.93–0.94);
  `sigma_in` 0.91 (v2; too low near the top of its range) and 0.99 (PCA), prototype
  0.95 and 0.98. g r 0.94–0.95 on the cohort (prototype 0.87–0.88; MAE 5.5
  vs 8.2) and 0.89–0.90 on real SCs (0.92–0.94). g_EE caught up: r 0.58–0.65
  cohort, 0.56–0.63 real SC (prototype 0.56–0.57 and 0.71–0.72). δ r
  0.64–0.68 (0.63–0.67). η r 0.25 (v2) and 0.56 (PCA) on the cohort
  (prototype 0.20 and 0.52), 0.24 and 0.30 on real SCs (0.22 and 0.26).
- **At 78k the results already match the prototype** within its own spread:
  calibration g / g_EE / δ 0.94–0.95 / 0.91 / 0.92 (prototype 0.95–0.96 /
  0.92 / 0.93–0.94); `sigma_in` 0.99 (slightly underconfident; prototype
  0.95–0.98); η 0.83–0.85, mildly overconfident as in the prototype
  (0.86–0.90). δ within-subject r 0.62–0.64 (0.63–0.67); on the real-SC
  cohort η r 0.21 (v2) and 0.27 (PCA), prototype 0.22 and 0.26. g is
  recovered as well (r 0.93–0.94 cohort, 0.86–0.87 real SC; prototype
  0.87–0.88 and 0.92–0.94); g_EE is still lower (r 0.50–0.56 vs
  0.56–0.72), the parameter most likely to need the remaining data.
- **FC-PCA** raises η recovery only for connectomes from the training pool
  (cohort r 0.22 → 0.43; prototype 0.20 → 0.52); on held-out subjects'
  connectomes it barely helps (0.21 → 0.27), and no variant improves the
  posterior-mean connectome there. This is the pool-memorisation effect the
  prototype found (its fix: `ConnectomePrior(sig_pool_eps=...)`,
  `--pool-eps`). With fewer training pairs the effect is smaller.

**Why the results look like this:** `examples/eg__fmri_npe_200.py` (docs
gallery, "fMRI at 200 regions") measures how far each unknown moves the
summary statistics compared with the noise of one scan. It also plots the
results above from `results/rww200/figdata.npz` (written by
`rww200.py figdata`; synthetic quantities only). The global parameters move
the statistics by about 100 noise units, and δ by about 30 per region.
η moves them by about 1 per region, so it is weakly identified from one
scan whatever the bank size. `g` and `g_EE` move the statistics in almost the
same direction (cosine 0.99), which is why `g_EE` recovery stays partial.

**Differences from the prototype** (none should change the metrics beyond noise):
- Training set size: the prototype used 200 bank files (194,560 training
  pairs). Here 40, 80 and 200 files.
- Optimiser: the prototype's `out_emp*` used variant C's architecture with
  Adam and weight decay 1e-6 (`npehet.py`); here AdamW with weight decay
  1e-4 (`ARCH_REGULARISED` recipe). Prototype: GPU, 500 epochs (cap);
  here CPU, early stopping (patience 30).
- Sum-zero coordinates: Helmert basis (`SumZero`) instead of the prototype's
  QR basis (an orthogonal rotation of the same coordinates).
- `sigma_in` raw coordinate: log sigma with a uniform prior on it
  (`Positive` constraint, `prior_on='raw'`) instead of the logit of its
  position in the log box; the prior is the same, but posterior draws are
  not hard-bounded.
- Simulator noise and initial states come from torch generators instead of
  the prototype's NumPy/torch mix (same distributions).
- Test sets are built as in the prototype (calibration and cohort draws from
  the training prior, so they reuse pool connectomes); only the seeds differ.

## Real TMS-EEG: split-half fits of the empirical TEP (`tep_real.py`)

The `eg__tmseeg` recording (Schaefer-200, 62 channels) is fitted on the
average of the even trials and scored on the average of the odd trials. The
noise whitener comes from the even trials. Each fit is one 4-CPU job. The
split-half reliability of the data sets the ceiling: r 0.93, R² 0.85.
"r" is the correlation over channels × post-stimulus samples; "GFP" is the
correlation of global field power; "scale" is the least-squares gain the
prediction would need (1 = correct amplitude).

| model (fitted) | parameters | epochs, lr | test r | R² | GFP r | scale |
|---|---|---|---|---|---|---|
| scalar a, b, g, cy0 + channel offsets | 64 | 40, 0.01 | 0.21 | 0.04 | 0.50 | 1.77 |
| + per-region a, b, g | 664 | 40 | 0.37 | 0.09 | 0.50 | 2.48 |
| + connection gains + lead field | 132 067 | 40 | 0.35 | 0.09 | 0.53 | 2.09 |
| all of the above (+ k, g_f, g_b) | 132 664 | 40 | 0.44 | 0.13 | 0.52 | 2.44 |
| all | 132 664 | 200, 0.01 | 0.52 | 0.21 | 0.64 | 1.90 |
| per-region a, b, g only | 664 | 600, 0.01 | 0.52 | 0.22 | 0.69 | 1.71 |
| **all** | 132 664 | **600, 0.02** | **0.59** | **0.33** | 0.67 | 1.19 |
| all, `keep_best` | 132 664 | 1000, 0.02 | 0.58 | 0.33 | 0.59 | 0.92 |

- **No overfitting:** training and test r agree within 0.03 in every run,
  even with 132k parameters, so the split-half design is not what limits the fit.
  The limit is the model and the optimisation.
- **Long fits are unstable.** At 1000 epochs with lr 0.01, at 1500 epochs
  with lr 0.02, and at 1000 epochs with lr 0.03, the fit diverged or
  degraded (test r −0.04, 0.15 and 0.29). `Fitter.fit(keep_best=True)`
  returns the lowest-training-loss epoch, but the whitened loss and r
  disagree late in these runs, so it only partly protects. Gradient
  clipping at 10 made it worse.
- **The whitened likelihood matters for amplitude.** With the i.i.d.
  likelihood (200 epochs) r is similar (0.51), but the amplitude collapses
  (scale 0.29, R² −1.36).
- Fitting `g_f`/`g_b` or using a 20 ms pulse instead of 10 ms did not help at 40 epochs.
- The whitened R² stays ≤ 0 throughout. Whitening emphasises sharp early components,
  which this model does not produce.

Results: `results/tep_real/*.jsonl` (plus `*_evoked.npy`, the predicted evoked response).

## Variational inference (`recovery.py` `vi_*`, `vi_convergence.py`)

Does `VariationalFitter` (a Gaussian q fitted through the same windowed loop
by maximising the ELBO) give better-calibrated posteriors than the
recommended Laplace recipe, especially at low SNR where Laplace is too
narrow? Same problems, whitened likelihood and noise ensemble (8 members)
as the Laplace rows; 8 MC samples of q per step, Adam `lr=0.01`, 200 epochs
from the prior means; 8 seeds (7 for one run, whose last seed was killed for
memory). q's mean and s.d. are recorded after every epoch
(`vi_convergence.py`). Results in `results/vi/`; Laplace rows:
`vi/small_laplace_dgn128.jsonl`, `pair_small_medium_deb.jsonl`.

| method | condition | err% | succ | cov95 | z s.d. | min |
|---|---|---|---|---|---|---|
| Laplace (MAP + `laplace(refine=5)`) | small_lownoise | 0.12 | 8/8 | 1.00 | 0.5 | 7 |
| | small_highnoise | 1.34 | 3/8 | 0.71 | 1.5 | 4 |
| | medium_many_noisy | 1.13 | 4/8 | 0.84 | 1.4 | 10 |
| VI full-rank, q starts at s.d. 0.05 | small_lownoise | 0.35 | 8/8 | 1.00 | 0.2 | 17 |
| | small_highnoise | 2.03 | 4/8 | 0.92 | 1.1 | 17 |
| | medium_many_noisy | 1.16 | 1/8 | 0.93 | 0.9 | 50 |
| VI full-rank, q starts at s.d. 0.005 | small_lownoise | 0.21 | 8/8 | 0.96 | 1.0 | 32 |
| | small_highnoise | 2.59 | 4/8 | 0.71 | 1.6 | 32 |
| VI full-rank, started from Laplace (`lr=0.002`, 60 epochs) | small_lownoise | 0.10 | 8/8 | 0.96 | 0.7 | 12 |
| | small_highnoise | 1.36 | 4/8 | 0.71 | 1.5 | 12 |
| | medium_many_noisy | 1.15 | 4/8 | 0.80 | 1.3 | 35 |
| VI low-rank (rank 2) | medium_many_noisy | 1.37 | 2/8 | 0.84 | 1.5 | 51 |
| VI mean-field | small_lownoise | 0.34 | 8/8 | 1.00 | 0.4 | 17 |
| | small_highnoise | 1.68 | 3/8 | 0.54 | 2.5 | 17 |
| | medium_many_noisy | 1.17 | 2/8 | 0.68 | 2.4 | 26 |

("min": minutes per fit, including MAP and Laplace where used; the VI
times are on 16-CPU nodes shared by 16 fits.)

- **The width of q depends on where it starts.** Started wide (s.d. 0.05),
  q is still 5× too wide at low noise after 200 epochs (z s.d. 0.2, and
  falling slowly); started 10× narrower it ends calibrated at low noise (z
  s.d. 1.0) but as narrow as Laplace at high noise (1.6). The apparently
  honest high-noise intervals of the wide start (z s.d. 0.9–1.1) are
  therefore unconverged width, not a better posterior. Converged from
  below, **Gaussian VI is no better calibrated than Laplace at low SNR**,
  which supports the non-Gaussian-posterior explanation (a Gaussian q under
  the reverse KL cannot cover a curved ridge).
- **Laplace-started VI stays at Laplace** (z s.d. 1.3–1.5 at high noise).
- **Mean-field is clearly too narrow** when parameters are correlated (z
  s.d. 2.4–2.5 at high noise, 0.54–0.68 coverage). Low-rank is in between.
- **Convergence:** q's mean needs about 100 epochs (low noise: 1.0% error
  at 60, 0.37% at 100); its width converges more slowly, especially from
  above. Averaging q over the last quarter of the epochs lowers the
  low-noise error (0.09–0.14%), because a constant learning rate keeps the
  mean jittering.
- 32 MC samples instead of 8 (`vi_fr_s32`) and one draw per recording
  instead of per window (`resample='recording'`, `vi_fr_s8_rec`) made no
  clear difference.
- VI costs 3–5× the time of the Laplace recipe.

**Recommendation:** keep MAP + `laplace(refine=5, apply=True)`. Use
`VariationalFitter` as a check, full-rank, with `init_scale` at or below the
expected posterior s.d. (or `init=` a Laplace posterior) and at least 100
epochs; check that q's s.d. has stopped changing. For low-SNR posteriors,
non-Gaussian methods (SBI, or a flow-based q) remain to be compared.

## Open issues

- **Refinement ensemble size matters at low SNR.** Newton refinement optimises
  one fixed noise realisation. With `laplace_noise=32`, the weakly identified
  `g_f` moved from 7.8% (Adam endpoint) to 14% error on the noisy 7-parameter problem. This is
  mostly genuine: a held-out-noise check (`validate=True`, default) rejected
  only 1 of 8 refinements, and the posterior widens accordingly (`g_f` s.d.
  15–20%). With `laplace_noise=128`: median error 1.1% (vs 1.8%), `g_f` 7.2%,
  95% coverage 0.86 (vs 0.71), z s.d. 1.4 (vs 2.0), for 2.3× the time
  (`results/white3_many.jsonl` vs `white4_many_validated.jsonl`).
- High-noise posteriors are still about 1.6× too narrow, probably because the
  posterior is non-Gaussian (a curved ridge in a, b, g). Gaussian VI does
  not fix this (see "Variational inference"); a non-Gaussian q or SBI should
  be compared here.
- ~~Laplace cost~~ (addressed). Refinement needs a curvature matrix per Newton
  step. The exact Hessian takes d double-backward passes through a
  `laplace_noise`-member simulation, using 37 GB at 200 regions with 128 members.
  `laplace(hessian='gn')`, now the default for `GaussianTimeSeries`, uses the
  Gauss-Newton (Fisher) matrix of the whitened ensemble-mean residual.
  Its Jacobian comes from central differences with common noise, which needs no graph.
  On the 7-parameter problems it gives the same estimates and calibration as the exact Hessian
  (noisy, 128 members: median error 1.1%, 95% coverage 0.84 vs 0.86, z s.d. 1.43 vs 1.42).
  It is 3× faster end to end (9–10 vs 31 min per fit) (`results/gn_many.jsonl`).
  Forward-mode AD (`torch.func.jvp`) was 5–20× slower than a plain simulation, so it is not used.
- ~~VI benchmark~~ (done, see "Variational inference"). The width of q
  converges slowly, so it depends on `init_scale` within a few hundred
  epochs; a faster scale update (separate learning rate, natural gradient)
  would make VI usable without a good start.
- At 200 regions the noisy `g_f` error got worse with debiasing (7.9% → 13.8%)
  while its intervals became honest (z s.d. 1.3). 8 seeds are too few to tell
  whether this is noise.
- Not yet tested: GPU runs, 68 regions, fitting `mu` (`delay_mode='linear'`),
  `std_in`, FC/PSD objectives, SBI on the evoked problems. (Connection
  weights and real TMS-EEG data: see the section above.)

Result files from before the batch fix (`run2`–`run7`, `run4`, `run5*`,
`run6_*`) used coupled ensembles and are kept only for the record. Legacy
and single-trajectory rows (`legacy`, `new_map`, `new_rmse`,
`new_map_w100`, `map_lr01`) are unaffected.
