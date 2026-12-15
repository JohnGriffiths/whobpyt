"""Diagnostic: is the debiased ensemble objective minimised at the truth?

Theory: with K i.i.d. model trials, E[(mean_K - y)^2 - s^2/K] = (mu_theta - y)^2,
so with y = mu_true (the target noise removed by averaging many trials) the
expected objective difference L(theta) - L(theta_true) is
sum (mu_theta - mu_true)^2 >= 0. This script estimates that difference
with common random numbers, and checks Var(ensemble mean) = E[s^2]/K.

    python benchmarks/objective_check.py --reps 512 --jobs 24
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
COND, SEED, K = "small_highnoise", 0, 8
FACTORS = {"a": [0.97, 1.03], "b": [0.97, 1.03]}


def _model(true, override=None):
    import recovery as R
    from whobpyt.models import JansenRit
    prob = R.make_problem(COND, SEED)
    c, net = prob["cond"], prob["net"]
    v = dict(prob["true"]) if true is None else dict(true)
    v.update(override or {})
    return prob, JansenRit(net["sc"], net["dist"], net["lead_field"],
                           params={**R.fixed_params(c, c["n_nodes"]), **v})


def _run(m, batch, seed):
    import recovery as R
    from whobpyt.simulate import Simulator, stimuli
    stim = stimuli.pulse(m, R.T, R.ONSET, R.PULSE, R.AMP)
    return torch.as_tensor(Simulator(m, window=200).run(
        n_samples=R.T, stimulus=stim, warmup=R.SETTLE, seed=seed, batch=batch)["eeg"])


def mu_true(n=4096):
    torch.set_num_threads(24)
    prob, m = _model(None)
    return _run(m, n, 123_456).mean(0)


def job(args):
    rep, mu = args
    torch.set_num_threads(1)
    prob, m0 = _model(None)
    out = {}
    e = _run(m0, K, 900_000 + rep)
    d = ((e.mean(0) - mu) ** 2 - e.var(0, unbiased=True) / K).sum()
    out["truth"] = float(d)
    out["mean_sum"] = e.mean(0).numpy()
    out["s2K"] = float((e.var(0, unbiased=True) / K).sum())
    for p, fs in FACTORS.items():
        for f in fs:
            _, m = _model(None, {p: prob["true"][p] * f})
            e = _run(m, K, 900_000 + rep)
            out[f"{p}x{f}"] = float(((e.mean(0) - mu) ** 2 - e.var(0, unbiased=True) / K).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=512)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--out", default="benchmarks/results/objective_check.json")
    a = ap.parse_args()
    import multiprocessing as mp
    mu = mu_true()
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        res = pool.map(job, [(r, mu) for r in range(a.reps)])
    summary = {}
    base = np.array([r["truth"] for r in res])
    for p, fs in FACTORS.items():
        for f in fs:
            k = f"{p}x{f}"
            d = np.array([r[k] for r in res]) - base
            summary[k] = {"mean_diff": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d)))}
            print(f"{k:8s} E[L(theta)] - E[L(truth)] = {d.mean():10.1f} +- {summary[k]['se']:.1f}")
    means = np.stack([r["mean_sum"] for r in res])
    v_emp = float(means.var(0, ddof=1).sum())
    v_th = float(np.mean([r["s2K"] for r in res]))
    summary["var_mean_empirical"], summary["s2_over_K"] = v_emp, v_th
    print(f"Var(ensemble mean) summed = {v_emp:.1f};  E[s^2]/K summed = {v_th:.1f};  ratio {v_emp / v_th:.3f}")
    print(f"E[L(truth)] (should be ~0 + mu-estimation error) = {base.mean():.1f} +- {base.std(ddof=1) / np.sqrt(len(base)):.1f}")
    Path(a.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
