"""Convergence of VariationalFitter runs from ``recovery.py`` (``vi_*`` methods).

    python benchmarks/vi_convergence.py results/vi/a.jsonl [...] [--at 10 20 50 100 200] [--avg 0.25]

``run_vi`` records q's mean and s.d. (value space, 2000 draws) after every
epoch in ``traj['_vi_epochs']``. For each method, condition and epoch count
this prints the same metrics as ``posterior_table.py``: median over
parameters of the median relative error of the posterior mean, success (all
parameters within 5%), 95% coverage (|z| < 1.96) and the s.d. of the
z-scores ``(truth - mean) / sd``. ``--avg f`` averages q's mean and s.d.
over the last fraction ``f`` of the epochs up to each count (iterate
averaging) instead of taking the last epoch.
"""
import argparse
import json
import statistics as st

import numpy as np


def summary_at(rows, epoch, avg=0.0):
    ks = list(rows[0]["true"])
    errs, zs, succ = {k: [] for k in ks}, [], 0
    for r in rows:
        worst = 0.0
        for k in ks:
            tr = np.asarray(r["traj"]["_vi_epochs"][k][:epoch])
            lo = max(0, epoch - max(1, int(round(avg * epoch)))) if avg else epoch - 1
            mean, sd = tr[lo:, 0].mean(), tr[lo:, 1].mean()
            t = r["true"][k]
            e = abs(mean / t - 1) * 100
            errs[k].append(e)
            worst = max(worst, e)
            zs.append((t - mean) / sd)
        succ += worst < 5
    med = st.median(st.median(v) for v in errs.values())
    zs = np.asarray(zs)
    return med, succ, float(np.mean(np.abs(zs) < 1.96)), float(zs.std())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--at", nargs="+", type=int, default=[10, 20, 40, 60, 100, 150, 200])
    p.add_argument("--avg", type=float, default=0.0)
    a = p.parse_args()
    groups = {}
    for path in a.paths:
        for line in open(path):
            r = json.loads(line)
            if "error" in r or "_vi_epochs" not in r.get("traj", {}):
                continue
            groups.setdefault((r["method"], r["condition"]), []).append(r)
    print(f"{'method':22s} {'condition':18s} {'n':>2s} {'epoch':>5s} {'err%':>6s} {'succ':>5s} "
          f"{'cov95':>5s} {'z sd':>5s}")
    for (m, c), rs in sorted(groups.items()):
        n_ep = min(len(next(iter(r["traj"]["_vi_epochs"].values()))) for r in rs)
        for e in [x for x in a.at if x <= n_ep]:
            med, succ, cov, zsd = summary_at(rs, e, a.avg)
            print(f"{m:22s} {c:18s} {len(rs):2d} {e:5d} {med:6.2f} {succ:2d}/{len(rs):<2d} "
                  f"{cov:5.2f} {zsd:5.2f}")


if __name__ == "__main__":
    main()
