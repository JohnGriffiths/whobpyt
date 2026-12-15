"""Summarise posterior accuracy and calibration from recovery result files.

    python benchmarks/posterior_table.py results/a.jsonl [results/b.jsonl ...] [--params]

Per (method, condition): seeds, median over parameters of the median
relative error of the posterior mean (Adam endpoint if there is no
posterior), success (all parameters within 5%), 95% coverage, s.d. of the
z-scores (1 = calibrated) and median run time. ``--params`` adds a row per
parameter (median error / median posterior s.d., both relative, and max |z|).
"""
import json
import statistics as st
import sys


def main(paths, per_param=False):
    groups = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if "error" in r:
                continue
            groups.setdefault((r["method"], r["condition"]), []).append(r)
    print(f"{'method':28s} {'condition':18s} {'n':>2s} {'err%':>6s} {'succ':>5s} "
          f"{'cov95':>5s} {'z sd':>5s} {'min':>5s}")
    for (m, c), rs in sorted(groups.items()):
        ks = list(rs[0]["true"])
        post = all("_posterior" in r["traj"] for r in rs)

        def est(r, k):
            return r["traj"]["_posterior"][k]["mean"] if post else r["est"][k]

        def err(r, k):
            return abs(est(r, k) / r["true"][k] - 1) * 100

        med = st.median(st.median(err(r, k) for r in rs) for k in ks)
        succ = sum(max(err(r, k) for k in ks) < 5 for r in rs)
        if post:
            zs = [r["traj"]["_posterior"][k]["z"] for r in rs for k in ks]
            cov = sum(abs(z) < 1.96 for z in zs) / len(zs)
            zsd = st.pstdev(zs)
        else:
            cov = zsd = float("nan")
        t = st.median(r["time_s"] for r in rs) / 60
        print(f"{m:28s} {c:18s} {len(rs):2d} {med:6.2f} {succ:2d}/{len(rs):<2d} "
              f"{cov:5.2f} {zsd:5.1f} {t:5.0f}")
        if per_param and post:
            for k in ks:
                e = st.median(err(r, k) for r in rs)
                sd = st.median(r["traj"]["_posterior"][k]["sd"] / r["true"][k] * 100 for r in rs)
                zmax = max(abs(r["traj"]["_posterior"][k]["z"]) for r in rs)
                print(f"{'':30s}{k:>8s}: err {e:5.2f}%  sd {sd:5.2f}%  max|z| {zmax:4.1f}")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a, "--params" in sys.argv)
