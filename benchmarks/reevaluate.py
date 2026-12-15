"""Re-score benchmark results with a low-noise evaluation (64-trial predicted responses).

    python benchmarks/reevaluate.py in.jsonl out.jsonl [--jobs 10]

Keeps each row and replaces ``resp_r``/``resp_rmse`` (and ``init``) with
values from 64-trial averages, so high-noise conditions are not capped by
evaluation noise.
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def _one(row):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import recovery as R
    if "error" in row:
        return row
    prob = R.make_problem(row["condition"], row["seed"])
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator, stimuli

    def score(est):
        cond, net = prob["cond"], prob["net"]
        m = JansenRit(net["sc"], net["dist"], net["lead_field"],
                      params={**R.fixed_params(cond, cond["n_nodes"]), **est})
        stim = stimuli.pulse(m, R.T, R.ONSET, R.PULSE, R.AMP)
        pred = Simulator(m, window=200).run(n_samples=R.T, stimulus=stim, warmup=R.SETTLE,
                                            seed=999, batch=64)["eeg"].mean(0)
        c = prob["clean"]
        return (float(np.corrcoef(pred.ravel(), c.ravel())[0, 1]),
                float(np.sqrt(np.mean((pred - c) ** 2))))

    row["resp_r"], row["resp_rmse"] = score(row["est"])
    row["init"]["resp_r"], row["init"]["resp_rmse"] = score(R.prior_mean(prob))
    row["eval"] = "64-trial"
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        res = pool.map(_one, rows)
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(res)} rows to {a.out}")


if __name__ == "__main__":
    main()
