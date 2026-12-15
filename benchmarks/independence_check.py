"""Diagnostic: are noise-ensemble members of one simulation run independent?

Compares Var(mean of K members) with E[s^2]/K (ratio 1 if independent):
A) R separate runs (seeds) of K members;  B) one run of R*K members split into groups.
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
COND, SEED, K, R = "small_highnoise", 0, 8, 256


def _sim(batch, seed, **kw):
    import recovery as Rm
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator, stimuli
    prob = Rm.make_problem(COND, SEED)
    c, net = prob["cond"], prob["net"]
    m = JansenRit(net["sc"], net["dist"], net["lead_field"],
                  params={**Rm.fixed_params(c, c["n_nodes"]), **prob["true"]})
    stim = stimuli.pulse(m, Rm.T, Rm.ONSET, Rm.PULSE, Rm.AMP) if kw.get("stim", True) else None
    return Simulator(m, window=200).run(n_samples=Rm.T, stimulus=stim, warmup=kw.get("warmup", Rm.SETTLE),
                                        seed=seed, batch=batch)["eeg"]


def job(args):
    torch.set_num_threads(1)
    r, kw = args
    return _sim(K, 900_000 + r, **kw)


def ratio(groups):  # groups (R, K, C, T)
    means = groups.mean(1)
    return means.var(0, ddof=1).sum() / (groups.var(1, ddof=1).mean(0).sum() / K)


def main():
    for label, kw in [("stimulus, 2000 warm-up", {}), ("no stimulus", {"stim": False}),
                      ("stimulus, 10000 warm-up", {"warmup": 10000})]:
        with mp.get_context("spawn").Pool(24) as pool:
            A = np.stack(pool.map(job, [(r, kw) for r in range(R)]))
        torch.set_num_threads(24)
        B = _sim(R * K, 4242, **kw).reshape(R, K, *A.shape[2:])
        print(f"{label:26s} ratio A (separate runs) = {ratio(A):.3f}   ratio B (one run) = {ratio(B):.3f}",
              flush=True)
        # where in time is the excess? (per-sample ratio, channel-summed)
        ex = (A.mean(1).var(0, ddof=1) / (A.var(1, ddof=1).mean(0) / K)).mean(0)
        print("   ratio A by 100-sample block:", np.round(ex.reshape(6, -1).mean(1), 2), flush=True)


if __name__ == "__main__":
    main()
