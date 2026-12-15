"""Aggregate recovery-benchmark JSON lines into tables and figures.

    python benchmarks/report.py benchmarks/results/run1.jsonl [--fig out.png]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np


def load(paths):
    rows = []
    for p in paths:
        for line in open(p):
            rows.append(json.loads(line))
    return rows


def table(rows, success_tol=0.10):
    ok = [r for r in rows if "error" not in r]
    groups = defaultdict(list)
    for r in ok:
        groups[(r["condition"], r["method"])].append(r)
    lines = []
    hdr = (f"{'condition':18s} {'method':26s} {'n':>2s} {'med|err| a':>10s} {'b':>6s} {'g':>6s} "
           f"{'all':>6s} {'success':>7s} {'resp_r':>12s} {'rmse/scale':>10s} {'init_r':>6s} "
           f"{'time':>6s} {'cov95':>6s}")
    lines.append("success: every fitted parameter within the tolerance; all: median over parameters;"
                 " cov95: 95% posterior interval coverage (Laplace runs)")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for (cond, meth), rs in sorted(groups.items()):
        err = {k: np.median([r["rel_err"][k] for r in rs]) for k in rs[0]["rel_err"]}
        err_all = np.median(list(err.values()))
        post = [r["traj"]["_posterior"] for r in rs if "_posterior" in r.get("traj", {})]
        cov = (np.mean([v["in95"] for p in post for k, v in p.items() if isinstance(v, dict)])
               if post else float("nan"))
        succ = np.mean([r["max_rel_err"] < success_tol for r in rs])
        rr = [r["resp_r"] for r in rs]
        rm = np.median([r["resp_rmse"] / r["clean_scale"] for r in rs])
        ir = np.median([r["init"]["resp_r"] for r in rs])
        t = np.median([r["time_s"] for r in rs])
        lines.append(f"{cond:18s} {meth:26s} {len(rs):2d} {err['a']:10.3f} {err['b']:6.3f} "
                     f"{err['g']:6.3f} {err_all:6.3f} {succ:7.2f} {np.median(rr):6.3f}({min(rr):.2f}) "
                     f"{rm:10.3f} {ir:6.3f} {t:6.0f} {cov:6.2f}")
    errs = [r for r in rows if "error" in r]
    if errs:
        lines.append(f"\n{len(errs)} failed runs:")
        for r in errs:
            lines.append(f"  {r['condition']} seed={r['seed']} {r['method']}: {r['error']}")
    return "\n".join(lines)


def figure(rows, path):
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    ok = [r for r in rows if "error" not in r]
    conds = sorted({r["condition"] for r in ok})
    meths = sorted({r["method"] for r in ok})
    fig, axs = plt.subplots(len(conds), 3, figsize=(13, 3.2 * len(conds)), squeeze=False)
    for i, c in enumerate(conds):
        for j, k in enumerate(("a", "b", "g")):
            ax = axs[i, j]
            for mi, m in enumerate(meths):
                for r in (r for r in ok if r["condition"] == c and r["method"] == m):
                    traj = np.asarray(r["traj"][k]) / r["true"][k] - 1
                    ax.plot(np.arange(1, len(traj) + 1), traj, color=f"C{mi}", alpha=0.6, lw=1,
                            label=m if r["seed"] == min(x["seed"] for x in ok) else None)
            ax.axhline(0, color="k", lw=0.7)
            ax.set_ylim(-0.6, 0.6)
            ax.set_title(f"{c}: {k} (relative error)")
            ax.set_xlabel("epoch")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--fig")
    a = p.parse_args(argv)
    rows = load(a.paths)
    print(table(rows))
    if a.fig:
        figure(rows, a.fig)
        print(f"figure: {a.fig}")


if __name__ == "__main__":
    main()
