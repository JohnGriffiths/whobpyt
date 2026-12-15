"""1-D objective profile: full simulation vs Laplace's fixed-window-start objective (diagnostic)

PARAM ``line`` instead moves all fitted parameters along the log-linear path
from the posterior mean (FACTOR 0) to the truth (FACTOR 1).

Scales one fitted parameter of a finished recovery run by FACTOR (others at
the posterior mean) and evaluates

* ``full``  - the whitened, debiased objective of a fresh simulation
  (warm-up + recording at the perturbed values), as in ``optimum_check.py``;
* ``fixed`` - the objective ``laplace`` differentiates: every window starts
  from the state reached at the *unperturbed* values.

Common noise across factors (same seeds), so profiles are smooth.

    python benchmarks/profile_check.py RESULTS.jsonl CONDITION SEED PARAM FACTOR [K]
"""
import json
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import recovery as R  # noqa: E402


def main(path, cond, seed, pname, factor, K=64, window=100):
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", 4)))
    from whobpyt.inference import GaussianTimeSeries, NoiseWhitener
    from whobpyt.inference.fitter import as_data_tensor
    from whobpyt.models import JansenRit
    from whobpyt.simulate import stimuli
    r = next(json.loads(l) for l in open(path)
             if json.loads(l)["condition"] == cond and json.loads(l)["seed"] == seed)
    prob = R.make_problem(cond, seed)
    net, c = prob["net"], prob["cond"]
    names = list(c["fit"])
    mode = {k: r["traj"]["_posterior"][k]["mean"] for k in names}
    m = JansenRit(net["sc"], net["dist"], net["lead_field"],
                  params={**R.fixed_params(c, c["n_nodes"], net.get("ki")),
                          **R._new_params("log", None, c["fit"])})
    stim = stimuli.pulse(m, R.T, R.ONSET, R.PULSE, R.AMP)
    W = NoiseWhitener.from_model(m, R.T, stimulus=stim, n_trials=64, warmup=R.SETTLE,
                                 seed=77_000 + seed, order=10)
    obj = GaussianTimeSeries(sigma=1.0, whiten=W).bind(m)
    y = as_data_tensor(prob["target"], m.device)
    v0 = {k: torch.full((K,), float(v)) for k, v in mode.items()}
    if pname == "line":  # log-linear path from the mode (factor 0) to the truth (factor 1)
        tr = prob["true"]
        v1 = {k: torch.full((K,), float(mode[k] * (tr[k] / mode[k]) ** factor)) for k in names}
    else:
        v1 = {**v0, pname: v0[pname] * factor}
    res = {}
    with torch.no_grad():
        # full: fresh simulation at the perturbed values
        g = torch.Generator().manual_seed(4242)
        st = m.initial_state(K, g)
        _, st = m(st, R.SETTLE, None, v1, g)
        tot = 0.0
        for w in range(R.T // window):
            o, st = m(st, window, stim[:, :, w * window:(w + 1) * window], v1,
                      torch.Generator().manual_seed(seed * 100003 + w))
            obj.set_window(w * window)
            tot += float(obj.forward_ensemble({k: v[None] for k, v in o.items()},
                                              y[:, w * window:(w + 1) * window]))
        res["full"] = tot
        # fixed: window starts from the unperturbed trajectory (as in laplace)
        g = torch.Generator().manual_seed(4242)
        st = m.initial_state(K, g)
        _, st = m(st, R.SETTLE, None, v0, g)
        tot = 0.0
        for w in range(R.T // window):
            sw = stim[:, :, w * window:(w + 1) * window]
            gw = lambda: torch.Generator().manual_seed(seed * 100003 + w)  # noqa: E731
            o, _ = m(st, window, sw, v1, gw())
            _, st = m(st, window, sw, v0, gw())
            obj.set_window(w * window)
            tot += float(obj.forward_ensemble({k: v[None] for k, v in o.items()},
                                              y[:, w * window:(w + 1) * window]))
        res["fixed"] = tot
        # consistent (laplace starts="consistent"): warm up at the unperturbed values,
        # re-settle N samples at the perturbed values, then simulate the recording
        for n_re in [int(x) for x in __import__("os").environ.get("RESETTLE", "").split(",") if x]:
            g = torch.Generator().manual_seed(4242)
            st = m.initial_state(K, g)
            _, st = m(st, R.SETTLE, None, v0, g)
            _, st = m(st, n_re, None, v1, torch.Generator().manual_seed(999))
            tot = 0.0
            for w in range(R.T // window):
                o, st = m(st, window, stim[:, :, w * window:(w + 1) * window], v1,
                          torch.Generator().manual_seed(seed * 100003 + w))
                obj.set_window(w * window)
                tot += float(obj.forward_ensemble({k: v[None] for k, v in o.items()},
                                                  y[:, w * window:(w + 1) * window]))
            res[f"cons{n_re}"] = tot
    print(json.dumps({"condition": cond, "seed": seed, "param": pname, "factor": factor,
                      "value": None if pname == "line" else mode[pname] * factor,
                      "truth": None if pname == "line" else prob["true"][pname], **res}),
          flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), a[3], float(a[4]), int(a[5]) if len(a) > 5 else 64)
