"""Is a fitted estimate a better optimum than the truth? (diagnostic)

For finished recovery runs, evaluates the fitting objective (whitened,
debiased Gaussian; large noise ensemble, common noise) at the truth, the
Adam endpoint and the refined posterior mean. If the truth scores better,
the optimiser stopped early (or in a local optimum); if the estimate scores
better, the data prefer it (identifiability / noise).

    python benchmarks/optimum_check.py RESULTS.jsonl CONDITION SEED [K]
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import recovery as R  # noqa: E402


def main(path, cond, seed, K=128):
    torch.set_num_threads(1)
    from whobpyt.inference import GaussianTimeSeries, NoiseWhitener
    from whobpyt.inference.fitter import as_data_tensor
    from whobpyt.models import JansenRit
    from whobpyt.simulate import stimuli
    r = next(json.loads(l) for l in open(path)
             if json.loads(l)["condition"] == cond and json.loads(l)["seed"] == seed)
    prob = R.make_problem(cond, seed)
    net, c = prob["net"], prob["cond"]
    names = list(c["fit"])
    points = {"truth": prob["true"], "adam": r["est"],
              "posterior": {k: r["traj"]["_posterior"][k]["mean"] for k in names}}
    m = JansenRit(net["sc"], net["dist"], net["lead_field"],
                  params={**R.fixed_params(c, c["n_nodes"], net.get("ki")),
                          **R._new_params("log", None, c["fit"])})
    stim = stimuli.pulse(m, R.T, R.ONSET, R.PULSE, R.AMP)
    W = NoiseWhitener.from_model(m, R.T, stimulus=stim, n_trials=64, warmup=R.SETTLE,
                                 seed=77_000 + seed, order=10)
    obj = GaussianTimeSeries(sigma=1.0, whiten=W).bind(m)
    y = as_data_tensor(prob["target"], m.device)
    out = {}
    for name, p in points.items():
        vals = {k: torch.full((K,), float(v)) for k, v in p.items()}
        g = torch.Generator().manual_seed(4242)
        with torch.no_grad():
            st = m.initial_state(K, g)
            _, st = m(st, R.SETTLE, None, vals, g)
            o, _ = m(st, R.T, stim, vals, g)
            objective = float(obj.forward_ensemble({k: v[None] for k, v in o.items()}, y))
        out[name] = objective
        print(f"{cond} s{seed} {name:9s} objective {objective:.1f}  g_f {p['g_f']:.2f}", flush=True)
    print(json.dumps({"condition": cond, "seed": seed, **out}), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), int(a[3]) if len(a) > 3 else 128)
