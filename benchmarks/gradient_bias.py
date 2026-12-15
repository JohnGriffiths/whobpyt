"""Diagnostic: is the expected training gradient zero at the true parameters?

For a recovery problem, evaluate the windowed (truncated-BPTT) objective's
gradient with respect to the raw (log) parameters at the TRUE values, averaged
over many noise draws, for several window lengths. A non-zero mean gradient
means the objective as optimised is biased: the fit drifts away from the
truth even when started there.

    python benchmarks/gradient_bias.py --condition small_highnoise --seed 0 --reps 24
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))


def grad_at_truth(cond, seed, window, rep, grad_warmup=0, n_noise=8):
    import recovery as R
    from whobpyt.inference import GaussianTimeSeries
    from whobpyt.models import JansenRit
    from whobpyt.simulate import stimuli
    torch.set_num_threads(1)
    prob = R.make_problem(cond, seed)
    c, net = prob["cond"], prob["net"]
    m = JansenRit(net["sc"], net["dist"], net["lead_field"],
                  params={**R.fixed_params(c, c["n_nodes"]),
                          **R._new_params("log", prob["true"])})
    stim = stimuli.pulse(m, R.T, R.ONSET, R.PULSE, R.AMP)
    # sigma fixed at the true noise level of the target residual is unknown; use 1 (scale-free direction)
    obj = GaussianTimeSeries(sigma=1.0, fit_sigma=False).bind(m)
    # a fresh trial-averaged target per repetition: the expectation is over
    # both the data noise and the model noise
    from whobpyt.simulate import Simulator
    y = torch.as_tensor(Simulator(m, window=200).run(
        n_samples=R.T, stimulus=stim, warmup=R.SETTLE, seed=50_000 + rep,
        batch=c["n_trials"])["eeg"].mean(0), dtype=torch.float32)
    gen = torch.Generator().manual_seed(10_000 * rep + 7)
    raw = {k: m.params[k].raw.detach().clone().unsqueeze(0).requires_grad_(True) for k in R.FIT_NAMES}
    vals = m.params.values(raw)
    with torch.no_grad():
        state = m.initial_state(n_noise, generator=gen)
        _, state = m(state, R.SETTLE - grad_warmup, None, {k: v.detach() for k, v in vals.items()}, gen)
    if grad_warmup:  # let the gradient see how the pre-stimulus state depends on the parameters
        _, state = m(state, grad_warmup, None, vals, gen)
    total = 0.0
    for w in range(R.T // window):
        sl = slice(w * window, (w + 1) * window)
        out, state = m(state, window, stim[:, :, sl], vals, gen)
        ens = {k: v.unsqueeze(0) for k, v in out.items()}
        total = total + obj.forward_ensemble(ens, y[:, sl]).sum()
        state = m.detach_state(state)
    g = torch.autograd.grad(total, [raw[k] for k in R.FIT_NAMES])
    return [float(x) for x in g]


def _job(args):
    return args, grad_at_truth(*args)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", default="small_highnoise")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reps", type=int, default=24)
    p.add_argument("--windows", type=int, nargs="+", default=[100, 600])
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--grad-warmups", type=int, nargs="+", default=[0])
    p.add_argument("--out")
    a = p.parse_args()
    import multiprocessing as mp
    jobs = [(a.condition, a.seed, w, r, gw) for gw in a.grad_warmups for w in a.windows
            for r in range(a.reps)]
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        res = pool.map(_job, jobs)
    out = {}
    for gw in a.grad_warmups:
      for w in a.windows:
        g = np.array([v for (c, s, ww, r, gg), v in res if ww == w and gg == gw])
        mean, se = g.mean(0), g.std(0, ddof=1) / np.sqrt(len(g))
        out[f"{gw}_{w}"] = {"mean": mean.tolist(), "se": se.tolist(), "t": (mean / se).tolist()}
        print(f"grad_warmup {gw:4d} window {w:4d}: mean grad (a, b, g) = {np.round(mean, 2)}  SE = {np.round(se, 2)}  "
              f"t = {np.round(mean / se, 1)}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
