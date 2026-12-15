"""Parameter-recovery benchmark: legacy ModelFitting vs the new inference code.

Protocol (mirrors ``examples/eg__getting_started.py``):

* toy connectome; Jansen-Rit with known "true" a, b, g drawn per problem;
* target = trial-averaged evoked EEG (``n_trials`` noisy trials after 2 s of
  settling; 5-sample pulse into region 0 at sample 100; 600 samples);
* every method starts from the prior means (a=100, b=50, g=100) and fits a, b, g;
* evaluation: relative parameter error, and how well the fitted model's
  trial-averaged response matches a clean (many-trial) response of the
  true model (correlation and RMSE), plus run time.

Results are appended as JSON lines, one per (condition, seed, method), so
runs can be resumed and aggregated with ``benchmarks/report.py``.

Usage::

    python benchmarks/recovery.py --out benchmarks/results/run1.jsonl \
        --conditions small_lownoise small_highnoise --seeds 0 1 2 3 --epochs 25 --jobs 10
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch

# fitted parameters: name -> (prior mean, prior s.d., range the truth is drawn from)
ABG = {"a": (100.0, 20.0, (80, 120)), "b": (50.0, 10.0, (40, 60)),
       "g": (100.0, 20.0, (60, 140))}  # priors as in the getting-started example
MANY = {**ABG, "g_f": (10.0, 2.0, (7, 13)), "g_b": (10.0, 2.0, (7, 13)),
        "c1": (135.0, 27.0, (110, 160)), "c3": (33.75, 6.75, (27, 40))}
FIT_NAMES = tuple(ABG)  # default set (kept for the diagnostics scripts)
PRIOR_MEAN = {k: v[0] for k, v in ABG.items()}
PRIOR_SD = {k: v[1] for k, v in ABG.items()}

CONDITIONS = {
    # name: network size, noise, trials averaged in the target, fitted parameters
    "small_lownoise": dict(n_nodes=6, n_chans=4, std_in=1.0, n_trials=8, fit=ABG),
    "small_highnoise": dict(n_nodes=6, n_chans=4, std_in=20.0, n_trials=8, fit=ABG),
    "medium_lownoise": dict(n_nodes=20, n_chans=8, std_in=1.0, n_trials=8, fit=ABG),
    # 7 fitted parameters (gains and connectivity constants too)
    "medium_many": dict(n_nodes=20, n_chans=8, std_in=1.0, n_trials=8, fit=MANY),
    "medium_many_noisy": dict(n_nodes=20, n_chans=8, std_in=10.0, n_trials=16, fit=MANY),
    # standard size: real Schaefer-200 connectome, 60-channel lead field and TMS
    # stimulation weights (eg__tmseeg dataset); the same anatomy for every seed
    "large_lownoise": dict(n_nodes=200, n_chans=60, std_in=1.0, n_trials=8, fit=ABG,
                           anatomy="schaefer200"),
    "large_many": dict(n_nodes=200, n_chans=60, std_in=1.0, n_trials=8, fit=MANY,
                       anatomy="schaefer200"),
    "large_many_noisy": dict(n_nodes=200, n_chans=60, std_in=10.0, n_trials=16, fit=MANY,
                             anatomy="schaefer200"),
}


def fit_names(problem):
    return tuple(problem["cond"]["fit"])


def prior_mean(problem):
    return {k: v[0] for k, v in problem["cond"]["fit"].items()}

T, ONSET, PULSE, AMP, WINDOW, SETTLE = 600, 100, 5, 100.0, 20, 2000


# ----------------------------------------------------------------------------
def schaefer200():
    """Schaefer-200 connectome, centroid distances (mm), lead field and TMS weights."""
    import pandas as pd
    from whobpyt.datasets.fetchers import fetch_egtmseeg
    d = Path(fetch_egtmseeg())
    sc = pd.read_csv(d / "Schaefer2018_200Parcels_7Networks_count.csv", header=None,
                     sep=" ").values.astype(float)
    sc = np.log1p(sc) / np.linalg.norm(np.log1p(sc))
    atlas = pd.read_csv(d / "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm"
                        ".Centroid_RAS.txt")
    xyz = atlas[["R", "A", "S"]].to_numpy(float)
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    lf = np.load(d / "Subject_1_low_voltage_lf.npy")
    lf = lf * (0.1 / lf.std())  # same scale as toy_network's lead field
    ki = np.load(d / "stim_weights.npy").ravel()
    return {"sc": sc, "dist": dist, "lead_field": lf, "ki": ki / ki.max()}


def network(cond, seed):
    from whobpyt.io import toy_network
    if cond.get("anatomy") == "schaefer200":
        return schaefer200()
    return toy_network(cond["n_nodes"], cond["n_chans"], seed=seed)


def fixed_params(cond, n, ki=None):
    if ki is None:  # toy networks: stimulate region 0
        ki = np.zeros(n)
        ki[0] = 1
    return dict(A=3.25, B=22.0, g_f=10.0, g_b=10.0, std_in=cond["std_in"], y0=0.0, mu=1.5,
                k=5.0, cy0=50.0, ki=ki)


def make_problem(cond_name, seed):
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator, stimuli

    cond = CONDITIONS[cond_name]
    rng = np.random.default_rng(1000 + seed)
    net = network(cond, seed)
    true = {k: float(rng.uniform(*rng_range)) for k, (_, _, rng_range) in cond["fit"].items()}
    m = JansenRit(net["sc"], net["dist"], net["lead_field"],
                  params={**fixed_params(cond, cond["n_nodes"], net.get("ki")), **true})
    stim = stimuli.pulse(m, T, ONSET, PULSE, AMP)
    sim = Simulator(m, window=200)
    target = sim.run(n_samples=T, stimulus=stim, warmup=SETTLE, seed=seed,
                     batch=cond["n_trials"])["eeg"].mean(0)
    clean = sim.run(n_samples=T, stimulus=stim, warmup=SETTLE, seed=10_000 + seed,
                    batch=64)["eeg"].mean(0)
    return dict(cond=cond, cond_name=cond_name, seed=seed, net=net, true=true,
                target=target, clean=clean)


def evaluate(problem, est, seed=123):
    """Trial-averaged response of the model with estimated a, b, g vs the clean target."""
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator, stimuli
    cond, net = problem["cond"], problem["net"]
    m = JansenRit(net["sc"], net["dist"], net["lead_field"],
                  params={**fixed_params(cond, cond["n_nodes"], net.get("ki")), **est})
    stim = stimuli.pulse(m, T, ONSET, PULSE, AMP)
    with np.errstate(all="ignore"):
        pred = Simulator(m, window=200).run(n_samples=T, stimulus=stim, warmup=SETTLE,
                                            seed=seed, batch=cond["n_trials"])["eeg"].mean(0)
        clean = problem["clean"]
        r = float(np.corrcoef(pred.ravel(), clean.ravel())[0, 1])
        rmse = float(np.sqrt(np.mean((pred - clean) ** 2)))
    rel = {k: abs(est[k] - problem["true"][k]) / problem["true"][k] for k in fit_names(problem)}
    return {"est": est, "rel_err": rel, "max_rel_err": max(rel.values()),
            "resp_r": r, "resp_rmse": rmse,
            "clean_scale": float(np.sqrt(np.mean(clean ** 2)))}


# ----------------------------------------------------------------------------
# methods
# ----------------------------------------------------------------------------
def run_legacy(problem, epochs, **_):
    """Legacy ModelFitting + CostsJR exactly as in eg__getting_started.py."""
    from whobpyt.datatypes import Parameter as par, Timeseries
    from whobpyt.models.jansen_rit import JansenRitModel, JansenRitParams
    from whobpyt.optimization.custom_cost_JR import CostsJR
    from whobpyt.run import ModelFitting

    cond, net = problem["cond"], problem["net"]
    n = cond["n_nodes"]
    fp = fixed_params(cond, n, net.get("ki"))
    kw = dict(
        A=par(fp["A"]), B=par(fp["B"]), g_f=par(fp["g_f"]), g_b=par(fp["g_b"]),
        c1=par(135), c2=par(108), c3=par(33.75), c4=par(33.75), std_in=par(fp["std_in"]),
        vmax=par(5), v0=par(6), r=par(0.56), y0=par(fp["y0"]), mu=par(fp["mu"]),
        k=par(fp["k"]), cy0=par(fp["cy0"]), ki=par(fp["ki"][:, None]),
        lm=par(net["lead_field"]))
    kw.update({k: par(m0, m0, sd, True, asRand=False) for k, (m0, sd, _) in cond["fit"].items()})
    params = JansenRitParams(**kw)
    model = JansenRitModel(params, node_size=n, TRs_per_window=WINDOW, step_size=1e-4,
                           output_size=cond["n_chans"], tr=1e-3, sc=net["sc"],
                           lm=net["lead_field"], dist=net["dist"], use_fit_gains=False)
    u = np.zeros((n, 10, T))
    u[:, :, ONSET:ONSET + PULSE] = AMP
    fit = ModelFitting(model, CostsJR(model))
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        fit.train(u=u, empRecs=[Timeseries(problem["target"], 1e-3)], num_epochs=epochs,
                  TPperWindow=WINDOW, warmupWindow=20, learningrate=0.5, lr_2ndLevel=0.01)
    traj = {k: [float(np.ravel(v)[0]) for v in fit.trainingStats.fit_params[k]]
            for k in fit_names(problem)}
    est = {k: float(getattr(model.params, k).value().detach()) for k in fit_names(problem)}
    return est, traj


def _new_params(kind, start=None, fit=ABG):
    from whobpyt.core import LogNormal, Normal, Param, Positive
    start = start or {k: v[0] for k, v in fit.items()}
    if kind == "legacy_like":  # value space, Gaussian priors (same as legacy)
        return {k: Param(start[k], fit=True, prior=Normal(m0, sd))
                for k, (m0, sd, _) in fit.items()}
    # log space, log-normal priors with the same coefficient of variation
    return {k: Param(start[k], fit=True, constraint=Positive(),
                     prior=LogNormal(np.log(m0), sd / m0))
            for k, (m0, sd, _) in fit.items()}


def run_new(problem, epochs, *, params="log", objective="gaussian", lr=0.05, n_starts=1,
            window=WINDOW, fixed_noise=False, prior_weight="auto", scheduler=None,
            grad_clip=None, init="prior", n_noise=1, debias=True, start_at_truth=False,
            posterior=False, whiten=False, refine=0, laplace_noise=None, hessian="exact",
            starts="fixed", gn_debias=True, **_):
    from whobpyt.inference import Fitter, GaussianTimeSeries, TimeSeriesRMSE
    from whobpyt.models import JansenRit
    from whobpyt.simulate import stimuli

    cond, net = problem["cond"], problem["net"]
    m = JansenRit(net["sc"], net["dist"], net["lead_field"],
                  params={**fixed_params(cond, cond["n_nodes"], net.get("ki")),
                          **_new_params(params, problem["true"] if start_at_truth else None,
                                        cond["fit"])})
    stim = stimuli.pulse(m, T, ONSET, PULSE, AMP)
    W = None
    if whiten:  # noise model from 64 trials simulated at the starting guess
        from whobpyt.inference import NoiseWhitener
        W = NoiseWhitener.from_model(m, T, stimulus=stim, n_trials=64, warmup=SETTLE,
                                     seed=77_000 + problem["seed"], order=10)
    obj = (GaussianTimeSeries(sigma=1.0, debias=debias, whiten=W) if objective == "gaussian"
           else TimeSeriesRMSE(debias=debias))
    f = Fitter(m, obj, lr=lr, n_starts=n_starts, fixed_noise=fixed_noise, init=init,
               prior_weight=prior_weight, scheduler=scheduler, grad_clip=grad_clip,
               n_noise=n_noise)
    res = f.fit(problem["target"], stimulus=stim, epochs=epochs, window=window,
                warmup=SETTLE, rewarmup=400, seed=problem["seed"], verbose=False)
    b = res.best_start
    names = fit_names(problem)
    traj = {k: [float(np.ravel(v[b])[0]) for v in res.history["params"][k]] for k in names}
    est = {k: float(m.params[k].value().detach()) for k in names}
    if posterior:  # Laplace around the MAP, same objective and noise ensemble
        from whobpyt.inference import laplace
        t_lap = time.time()
        post = laplace(m, obj, problem["target"], window=window, stimulus=stim, warmup=SETTLE,
                       seed=problem["seed"], n_noise=laplace_noise or n_noise, names=list(names),
                       refine=refine, hessian=hessian, starts=starts, gn_debias=gn_debias)
        draws = post.sample(4000, torch.Generator().manual_seed(0))
        traj["_posterior"] = {}
        for k in names:
            x = draws[k].detach().numpy().ravel()
            t = problem["true"][k]
            lo, hi = np.quantile(x, [0.025, 0.975])
            traj["_posterior"][k] = {"mean": float(x.mean()), "sd": float(x.std()),
                                     "z": float((t - x.mean()) / x.std()),
                                     "in95": bool(lo <= t <= hi)}
        traj["_posterior"]["n_nonpositive_eigenvalues"] = post.info["n_nonpositive_eigenvalues"]
        traj["_posterior"]["refine_steps"] = post.info.get("refine_steps", [])
        traj["_posterior"]["refine_rejected"] = post.info.get("refine_rejected", False)
        traj["_posterior"]["laplace_s"] = time.time() - t_lap
        traj["_posterior"]["starts"] = post.info.get("starts", "fixed")
        traj["_posterior"]["gn_debias"] = post.info.get("gn_debias")
        traj["_sigma"] = float(obj.params["sigma"].value().detach())
    return est, traj


METHODS = {
    "legacy": (run_legacy, {}),
    # new loop, legacy-like objective: value-space Gaussian priors, RMSE, lr 0.5
    "new_rmse": (run_new, dict(params="legacy_like", objective="rmse", lr=0.5, prior_weight=1.0)),
    # MAP: log-space params, Gaussian likelihood (learned sigma), proper prior weighting
    "new_map": (run_new, dict()),
    "new_map_ms4": (run_new, dict(n_starts=4, fixed_noise=True)),
    "new_map_w100": (run_new, dict(window=100)),
    # round 2: smaller (relative) steps, noise ensembles matching the trial average
    "map_lr01": (run_new, dict(lr=0.01)),
    "map_lr01_ens8": (run_new, dict(lr=0.01, n_noise=8)),
    "map_lr01_ens8_w100": (run_new, dict(lr=0.01, n_noise=8, window=100)),
    "map_lr01_ens8_w100_nodebias": (run_new, dict(lr=0.01, n_noise=8, window=100, debias=False)),
    "map_lr01_ens8_ms4": (run_new, dict(lr=0.01, n_noise=8, n_starts=4, fixed_noise=True)),
    # reference: best config started at the true values (error floor set by data noise)
    "oracle_lr01_ens8_w100": (run_new, dict(lr=0.01, n_noise=8, window=100, start_at_truth=True)),
    "map_lr01_ens32_w100": (run_new, dict(lr=0.01, n_noise=32, window=100)),
    "map_lr01_ens8_w100_cos": (run_new, dict(lr=0.01, n_noise=8, window=100, scheduler="cosine")),
    "map_lr01_ens8_w100_laplace": (run_new, dict(lr=0.01, n_noise=8, window=100,
                                                 posterior=True)),
    # round 5: whitened (temporally/spatially correlated) Gaussian likelihood
    "white_ens8_w100": (run_new, dict(lr=0.01, n_noise=8, window=100, whiten=True,
                                      posterior=True)),
    "white_ens8_w600": (run_new, dict(lr=0.01, n_noise=8, window=600, whiten=True,
                                      posterior=True)),
    "white_oracle_ens8_w100": (run_new, dict(lr=0.01, n_noise=8, window=100, whiten=True,
                                             start_at_truth=True)),
    # round 6: convergence speed (larger first steps, decayed)
    "map_lr03_cos_ens8_w100": (run_new, dict(lr=0.03, n_noise=8, window=100,
                                             scheduler="cosine")),
    "map_lr05_cos_ens8_w100": (run_new, dict(lr=0.05, n_noise=8, window=100,
                                             scheduler="cosine")),
    # Laplace with Newton refinement of the mode and a larger ensemble
    "map_ens8_w100_refine": (run_new, dict(lr=0.01, n_noise=8, window=100, posterior=True,
                                           refine=5, laplace_noise=32)),
    "white_ens8_w100_refine": (run_new, dict(lr=0.01, n_noise=8, window=100, whiten=True,
                                             posterior=True, refine=5, laplace_noise=32)),
    "white_ens8_w100_refine128": (run_new, dict(lr=0.01, n_noise=8, window=100, whiten=True,
                                                posterior=True, refine=5, laplace_noise=128)),
    # Gauss-Newton (Fisher) curvature: forward-mode, no double backward
    "white_ens8_w100_gn32": (run_new, dict(lr=0.01, n_noise=8, window=100, whiten=True,
                                           posterior=True, refine=5, laplace_noise=32,
                                           hessian="gn", gn_debias=False)),
    "white_ens8_w100_gn128": (run_new, dict(lr=0.01, n_noise=8, window=100, whiten=True,
                                            posterior=True, refine=5, laplace_noise=128,
                                            hessian="gn", gn_debias=False)),
    # consistent window starts: refinement and curvature of the full-recording objective
    "white_ens8_w100_cgn64": (run_new, dict(lr=0.01, n_noise=8, window=100, whiten=True,
                                            posterior=True, refine=5, laplace_noise=64,
                                            hessian="gn", starts="consistent", gn_debias=False)),
    "white_ens8_w100_cgn128": (run_new, dict(lr=0.01, n_noise=8, window=100, whiten=True,
                                             posterior=True, refine=5, laplace_noise=128,
                                             hessian="gn", starts="consistent", gn_debias=False)),
    # debiased Gauss-Newton (laplace default from December 2026)
    "white_ens8_w100_dgn128": (run_new, dict(lr=0.01, n_noise=8, window=100, whiten=True,
                                             posterior=True, refine=5, laplace_noise=128,
                                             hessian="gn")),
    "white_ens8_w100_cdgn128": (run_new, dict(lr=0.01, n_noise=8, window=100, whiten=True,
                                              posterior=True, refine=5, laplace_noise=128,
                                              hessian="gn", starts="consistent")),
    "white_ens8_w600_refine": (run_new, dict(lr=0.01, n_noise=8, window=600, whiten=True,
                                             posterior=True, refine=5, laplace_noise=32)),
    "rmse_ens8": (run_new, dict(params="legacy_like", objective="rmse", lr=0.5,
                                prior_weight=1.0, n_noise=8)),
}


# ----------------------------------------------------------------------------
def run_one(job):
    cond_name, seed, method, epochs = job
    torch.set_num_threads(1)
    try:
        problem = make_problem(cond_name, seed)
        fn, kw = METHODS[method]
        t0 = time.time()
        est, traj = fn(problem, epochs, **kw)
        elapsed = time.time() - t0
        out = {"condition": cond_name, "seed": seed, "method": method, "epochs": epochs,
               "true": problem["true"], "time_s": elapsed, "traj": traj,
               **evaluate(problem, est)}
        out["init"] = evaluate(problem, prior_mean(problem))
        out["init"].pop("est")
        return out
    except Exception as e:  # keep the benchmark going; record the failure
        return {"condition": cond_name, "seed": seed, "method": method, "epochs": epochs,
                "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--conditions", nargs="+", default=["small_lownoise"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = p.parse_args(argv)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add((r["condition"], r["seed"], r["method"], r["epochs"]))
    jobs = [(c, s, m, a.epochs) for c in a.conditions for s in a.seeds for m in a.methods
            if (c, s, m, a.epochs) not in done]
    print(f"{len(jobs)} jobs ({len(done)} already done) on {a.jobs} workers", flush=True)

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.jobs) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(run_one, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            status = r.get("error") or (f"max_rel_err={r['max_rel_err']:.3f} "
                                        f"resp_r={r['resp_r']:.3f} t={r['time_s']:.0f}s")
            print(f"[{r['condition']} seed={r['seed']} {r['method']}] {status}", flush=True)


if __name__ == "__main__":
    main()
