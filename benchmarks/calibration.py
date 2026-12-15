"""Posterior calibration benchmark (simulation-based calibration, coverage form).

For each replicate: draw true parameters from the prior, simulate data with
Gaussian observation noise, fit (MAP), then compute posteriors with
:func:`laplace` and (optionally) :class:`VariationalFitter`. A calibrated
method's 50% / 95% intervals contain the truth in ~50% / ~95% of replicates,
and the z-scores ``(truth - mean) / sd`` have mean ~0 and s.d. ~1.

Model: LinearNetwork (deterministic dynamics) with ``obs_gain`` (enters
linearly) and ``tau`` (enters nonlinearly) unknown.

    python benchmarks/calibration.py --out benchmarks/results/calib.jsonl --reps 40 --jobs 4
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

T, WINDOW, OBS_SD = 200, 50, 0.3
PRIORS = {"obs_gain": ("normal", 1.0, 0.5), "tau": ("lognormal", np.log(0.02), 0.3)}


def _model(values=None, fit=False):
    from whobpyt.core import LogNormal, Normal, Param, Positive
    from whobpyt.models import LinearNetwork
    values = values or {"obs_gain": 1.0, "tau": 0.02}
    sc = np.array([[0, .3, 0], [.3, 0, .3], [0, .3, 0]])
    p = {"sigma": Param(1e-6, constraint=Positive()),
         "obs_gain": Param(values["obs_gain"], fit=fit, prior=Normal(1.0, 0.5)),
         "tau": Param(values["tau"], fit=fit, constraint=Positive(),
                      prior=LogNormal(np.log(0.02), 0.3))}
    return LinearNetwork(sc, params=p)


def _draw(rng):
    return {"obs_gain": float(rng.normal(1.0, 0.5)),
            "tau": float(np.exp(rng.normal(np.log(0.02), 0.3)))}


def _score(samples: dict, true: dict):
    out = {}
    for k, v in samples.items():
        x = v.detach().cpu().numpy().ravel()
        lo50, hi50 = np.quantile(x, [0.25, 0.75])
        lo95, hi95 = np.quantile(x, [0.025, 0.975])
        out[k] = {"mean": float(x.mean()), "sd": float(x.std()),
                  "z": float((true[k] - x.mean()) / (x.std() + 1e-12)),
                  "in50": bool(lo50 <= true[k] <= hi50), "in95": bool(lo95 <= true[k] <= hi95)}
    return out


def run_rep(job):
    rep, do_vi = job
    torch.set_num_threads(1)
    try:
        from whobpyt.inference import Fitter, GaussianTimeSeries, VariationalFitter, laplace
        from whobpyt.simulate import Simulator, stimuli
        rng = np.random.default_rng(rep)
        true = _draw(rng)
        gen_model = _model(true)
        stim = stimuli.pulse(gen_model, T, 10, 20, 5.0, nodes=0)
        x = Simulator(gen_model).run(n_samples=T, stimulus=stim, warmup=3000, seed=rep)["y"][0]
        y = torch.as_tensor(x + OBS_SD * rng.normal(size=x.shape), dtype=torch.float32)
        obj = GaussianTimeSeries(sigma=OBS_SD, fit_sigma=False)
        kw = dict(window=WINDOW, stimulus=stim, warmup=3000, rewarmup=0, verbose=False)
        result = {"rep": rep, "true": true}

        t0 = time.time()
        m = _model(fit=True)
        Fitter(m, obj, lr=0.05, n_starts=4, scheduler="cosine").fit(y, epochs=60, **kw)
        result["map"] = {k: float(m.params[k].value().detach()) for k in true}
        post = laplace(m, obj, y, window=WINDOW, stimulus=stim, warmup=3000)
        result["laplace"] = _score(post.sample(4000, torch.Generator().manual_seed(rep)), true)
        result["laplace_time_s"] = time.time() - t0

        if do_vi:
            t0 = time.time()
            m2 = _model(fit=True)
            vf = VariationalFitter(m2, obj, family="fullrank", n_samples=16, lr=0.03,
                                   scheduler="cosine")
            vf.fit(y, epochs=150, **kw)
            result["vi"] = _score(vf.posterior.sample(4000, torch.Generator().manual_seed(rep)),
                                  true)
            result["vi_time_s"] = time.time() - t0
        return result
    except Exception as e:
        return {"rep": rep, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}


def summarise(rows):
    ok = [r for r in rows if "error" not in r]
    lines = [f"{len(ok)} replicates ({len(rows) - len(ok)} failed)"]
    for method in ("laplace", "vi"):
        rs = [r for r in ok if method in r]
        if not rs:
            continue
        for k in PRIORS:
            z = np.array([r[method][k]["z"] for r in rs])
            c50 = np.mean([r[method][k]["in50"] for r in rs])
            c95 = np.mean([r[method][k]["in95"] for r in rs])
            lines.append(f"{method:8s} {k:9s} coverage50={c50:.2f} coverage95={c95:.2f} "
                         f"z mean={z.mean():+.2f} sd={z.std():.2f}  (n={len(rs)})")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=40)
    p.add_argument("--vi-reps", type=int, default=20)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--summary", action="store_true", help="only summarise an existing file")
    a = p.parse_args(argv)
    out = Path(a.out)
    if a.summary:
        print(summarise([json.loads(l) for l in out.read_text().splitlines()]))
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["rep"] for l in out.read_text().splitlines()
                if "error" not in json.loads(l)}
    jobs = [(r, r < a.vi_reps) for r in range(a.reps) if r not in done]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.jobs) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(run_rep, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"rep {r['rep']}: {r.get('error', 'ok')}", flush=True)
    print(summarise([json.loads(l) for l in out.read_text().splitlines()]))


if __name__ == "__main__":
    main()
