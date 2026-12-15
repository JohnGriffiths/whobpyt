"""Gauss-Newton curvature along the mode -> truth direction (diagnostic for ``g_f`` at 200 regions).

Compares d' H d from ``laplace(starts='consistent', hessian='gn')`` (sigma = 1,
the same objective as ``profile_check.py``) with the profile's second
difference along the same line. Also reports the curvature with prior.

    python benchmarks/gn_line_check.py RESULTS.jsonl CONDITION SEED [K]
"""
import json
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import recovery as R  # noqa: E402


def main(path, cond, seed, K=64):
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", 4)))
    from whobpyt.core import ParameterSet
    from whobpyt.inference import GaussianTimeSeries, NoiseWhitener, laplace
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
    obj = GaussianTimeSeries(sigma=1.0, whiten=W, fit_sigma=False).bind(m)
    ps = m.params
    with torch.no_grad():
        for k in names:
            ps[k].set_value(torch.tensor(float(mode[k])))
    post = laplace(m, obj, prob["target"], window=100, stimulus=stim, warmup=R.SETTLE,
                   n_noise=K, refine=0, starts="consistent", hessian="gn")
    H = torch.linalg.inv(post.covariance.double())
    tr = prob["true"]
    lay_names = [n for n in post.names] if hasattr(post, "names") else names
    # raw = log(value) for the log-normal parameters: line direction in raw space
    d = torch.tensor([float(torch.log(torch.tensor(tr[k] / mode[k]))) for k in lay_names],
                     dtype=torch.float64)
    print(json.dumps({"seed": seed, "names": lay_names, "dHd": float(d @ H @ d),
                      "sd_line": float((d @ post.covariance.double() @ d) ** 0.5),
                      "sd": {k: float(v) for k, v in zip(lay_names, post.covariance.diag().sqrt())},
                      "eig": post.info["hessian_eigenvalues"]}), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), int(a[3]) if len(a) > 3 else 64)
