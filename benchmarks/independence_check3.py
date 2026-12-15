"""Characterise the run-level shared component (see independence_check2.py)."""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))


def job(seed):
    import recovery as Rm
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator
    torch.set_num_threads(1)
    prob = Rm.make_problem("small_highnoise", 0)
    c, net = prob["cond"], prob["net"]
    m = JansenRit(net["sc"], net["dist"], net["lead_field"],
                  params={**Rm.fixed_params(c, c["n_nodes"]), **prob["true"]})
    r = Simulator(m, window=200).run(n_samples=600, warmup=2000, seed=seed, batch=16)
    x0 = m.initial_state(16, generator=torch.Generator().manual_seed(seed))
    return {k: r[k] for k in ("eeg", "P", "E", "I")}, x0["x"].numpy()


def main():
    with mp.get_context("spawn").Pool(24) as pool:
        res = pool.map(job, range(1000, 1192))
    for k in ("eeg", "P", "E", "I"):
        X = np.stack([r[0][k] for r in res])          # (R, 16, C/N, T)
        D = X - X.mean((0, 1))
        shared = D.mean(1)                              # (R, C, T) run-level component (+ noise/16)
        tm = shared.mean(-1)                            # time-average per run
        print(f"{k}: var of run-mean = {shared.var(0).mean():.4g}  expected if indep = "
              f"{D.var((0, 1)).mean() / 16:.4g};  of which time-constant part var = {tm.var(0).mean():.4g}",
              flush=True)
        # correlation of time-averaged run component with initial-state statistics
        x0 = np.stack([r[1] for r in res])              # (R, 16, N, 6)
        feats = x0.mean(1).reshape(len(res), -1)        # run-mean initial state per node/state
        tmf = tm.reshape(len(res), -1)
        cc = np.corrcoef(np.concatenate([tmf, feats], 1).T)[: tmf.shape[1], tmf.shape[1]:]
        print(f"   max |corr| of run component with run-mean initial state: {np.abs(cc).max():.2f}",
              flush=True)
        per_node = shared.var(0).mean(-1) / (D.var((0, 1)).mean(-1) / 16)
        print("   ratio per channel/node:", np.round(per_node, 2), flush=True)
        sp = np.abs(np.fft.rfft(shared - shared.mean(-1, keepdims=True), axis=-1)) ** 2
        f = np.fft.rfftfreq(600, 1e-3)
        print("   shared-component power peak at", f[sp.mean((0, 1)).argmax()], "Hz", flush=True)


if __name__ == "__main__":
    main()
