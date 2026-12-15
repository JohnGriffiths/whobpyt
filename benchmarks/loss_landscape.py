"""Diagnostic: where is the minimum of the *expected* objective?

Evaluates the (ensemble, debiased) objective without gradients at the true
parameters scaled by a few factors, one parameter at a time, averaged over
fresh targets and model noise, with common random numbers across factors.
Compare with gradient_bias.py: if the expected loss is minimised at the
truth but the mean gradient there is non-zero, the gradient estimator is
biased; if the minimum itself is shifted, the objective is.

    python benchmarks/loss_landscape.py --condition small_highnoise --seed 0 --reps 32
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
FACTORS = [0.9, 0.95, 1.0, 1.05, 1.1]


def loss_at(cond, seed, param, factor, rep, n_noise=8):
    import recovery as R
    from whobpyt.inference import GaussianTimeSeries
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator, stimuli
    torch.set_num_threads(1)
    prob = R.make_problem(cond, seed)
    c, net = prob["cond"], prob["net"]
    true = dict(prob["true"])
    m_true = JansenRit(net["sc"], net["dist"], net["lead_field"],
                       params={**R.fixed_params(c, c["n_nodes"]), **true})
    stim = stimuli.pulse(m_true, R.T, R.ONSET, R.PULSE, R.AMP)
    y = torch.as_tensor(Simulator(m_true, window=200).run(
        n_samples=R.T, stimulus=stim, warmup=R.SETTLE, seed=50_000 + rep,
        batch=c["n_trials"])["eeg"].mean(0), dtype=torch.float32)
    est = {**true, param: true[param] * factor}
    m = JansenRit(net["sc"], net["dist"], net["lead_field"],
                  params={**R.fixed_params(c, c["n_nodes"]), **est})
    ens = Simulator(m, window=200).run(n_samples=R.T, stimulus=stim, warmup=R.SETTLE,
                                       seed=90_000 + rep, batch=n_noise)["eeg"]
    obj = GaussianTimeSeries(sigma=1.0, fit_sigma=False, debias=True).bind(m)
    naive = GaussianTimeSeries(sigma=1.0, fit_sigma=False, debias=False).bind(m)
    e = {"eeg": torch.as_tensor(ens).unsqueeze(0)}
    return float(obj.forward_ensemble(e, y)), float(naive.forward_ensemble(e, y))


def _job(a):
    return a, loss_at(*a)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", default="small_highnoise")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reps", type=int, default=32)
    p.add_argument("--params", nargs="+", default=["a", "b"])
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--out")
    a = p.parse_args()
    import multiprocessing as mp
    jobs = [(a.condition, a.seed, prm, f, r) for prm in a.params for f in FACTORS
            for r in range(a.reps)]
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        res = pool.map(_job, jobs)
    out = {}
    for prm in a.params:
        out[prm] = {}
        base = np.array([v[0] for (c, s, pp, f, r), v in res if pp == prm and f == 1.0])
        for f in FACTORS:
            deb = np.array([v[0] for (c, s, pp, ff, r), v in res if pp == prm and ff == f])
            nai = np.array([v[1] for (c, s, pp, ff, r), v in res if pp == prm and ff == f])
            d = deb - base  # paired difference vs the truth (same target and noise seeds)
            out[prm][f] = {"debiased_minus_truth": float(d.mean()),
                           "se": float(d.std(ddof=1) / np.sqrt(len(d))),
                           "naive_mean": float(nai.mean())}
            print(f"{prm} x{f:<5} debiased loss - loss(truth) = {d.mean():9.1f} ± {out[prm][f]['se']:.1f}"
                  f"   naive mean = {nai.mean():9.1f}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
