"""Figures for the "What's new" docs page, drawn from saved benchmark results.

Usage (from the repository root; about 10 s on a CPU, no simulation)::

    PYTHONPATH=$PWD python doc/_scripts/make_whatsnew_figures.py [--out doc/_static/whatsnew]

It only reads ``benchmarks/results/*.jsonl`` (written by ``benchmarks/recovery.py``
and ``benchmarks/fmri_npe.py``) and writes these PNGs (nothing else):

``convergence.png``
    Error per epoch, legacy ``ModelFitting`` vs the new ``Fitter`` (6 regions, low noise).
``recovery_error.png``
    Parameter-recovery error per seed and condition, legacy vs new.
``success_rate.png``
    Share of fits with every parameter within 10% of the truth, legacy vs new.
``posterior_calibration.png``
    95% coverage and z-score s.d. before / after the whitened likelihood and the
    debiased Gauss-Newton curvature.
``fmri_npe.png``
    Built-in NPE on the reduced Wong-Wang fMRI model: accuracy vs the prototype,
    and rank histograms on 1,024 held-out draws.

Definitions follow ``benchmarks/README.md``: relative error = |estimate / truth - 1|;
the estimate is the Laplace posterior mean (refined mode) when the run has one,
otherwise the Adam endpoint (the same rule as ``benchmarks/posterior_table.py``);
success = every fitted parameter within 10% of the truth. Every number shown is
also printed, so the captions can be checked against the README tables.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS = os.path.join(REPO, "benchmarks", "results")
sys.path.insert(0, os.path.join(REPO, "benchmarks"))
from report import load  # noqa: E402  (benchmarks/report.py: JSON-lines reader)

import matplotlib  # noqa: E402

matplotlib.use("agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

# --------------------------------------------------------------------- style
LEGACY = "#a3a3a3"        # muted grey: legacy / "before"
NEW = "#1b64be"           # one strong accent: new Fitter / "after"
INK = "#191919"
INK2 = "#666666"          # secondary ink: ticks, subtitles, notes
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
SUCCESS_TOL = 0.10
DPI = 200                 # 7 in wide -> 1400 px, shown at ~700 px

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.labelsize": 10,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.minor.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "savefig.facecolor": SURFACE,
})


def title(fig, text, sub=None, y=0.985):
    """Finding-first title (left-aligned) plus an optional subtitle."""
    fig.text(0.012, y, text, ha="left", va="top", fontsize=12.5, fontweight="bold", color=INK)
    if sub:
        fig.text(0.012, y - 0.062 * 5.2 / fig.get_figheight(), sub, ha="left", va="top",
                 fontsize=9.5, color=INK2)


def note(fig, text, y=0.012):
    fig.text(0.012, y, text, ha="left", va="bottom", fontsize=8, color=INK2)


def xgrid(ax):
    ax.grid(axis="x", color=GRID, lw=0.8, which="major")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


# ---------------------------------------------------------------- data access
_cache: dict[str, list] = {}


def runs(files, condition, method):
    """Rows of ``recovery.py`` output for one condition and method (files may be a list)."""
    files = [files] if isinstance(files, str) else files
    out = []
    for f in files:
        if f not in _cache:
            _cache[f] = load([os.path.join(RESULTS, f)])
        out += [r for r in _cache[f]
                if "error" not in r and r["condition"] == condition and r["method"] == method]
    if not out:
        raise ValueError(f"no runs for {condition}/{method} in {files}")
    return out


def rel_errs(r):
    """Per-parameter relative error (posterior mean if the run has a posterior)."""
    post = r["traj"].get("_posterior")
    return {k: abs((post[k]["mean"] if post else r["est"][k]) / t - 1) for k, t in r["true"].items()}


def seed_error(r):
    return float(np.median(list(rel_errs(r).values())))


def success(r):
    return max(rel_errs(r).values()) < SUCCESS_TOL


def calib(rs):
    """95% coverage and s.d. of z-scores, pooled over seeds and parameters."""
    zs = [r["traj"]["_posterior"][k]["z"] for r in rs for k in r["true"]]
    return sum(abs(z) < 1.96 for z in zs) / len(zs), st.pstdev(zs)


LEGACY_LARGE = ["large_legacy_s0.jsonl", "large_legacy_s4.jsonl"]

# (group, label, legacy source, new source, footnote mark).  "New" is the README's
# recommended configuration: whitened likelihood + Newton-refined Laplace mode
# (debiased Gauss-Newton at 200 regions). The 20-region, 3-parameter case has only
# the i.i.d.-likelihood Adam run (`map_lr01_ens8_w100`), marked with a dagger.
CONDITIONS = [
    ("6 regions", "3 params, low noise",
     ("run1.jsonl", "small_lownoise", "legacy"),
     ("white2_small_low.jsonl", "small_lownoise", "white_ens8_w100_refine"), ""),
    ("6 regions", "3 params, high noise",
     ("run1.jsonl", "small_highnoise", "legacy"),
     ("white2_small_high.jsonl", "small_highnoise", "white_ens8_w100_refine"), ""),
    ("20 regions", "3 params, low noise",
     ("run1.jsonl", "medium_lownoise", "legacy"),
     ("fixed_medium.jsonl", "medium_lownoise", "map_lr01_ens8_w100"), "†"),
    ("20 regions", "7 params, low noise",
     ("run6_medium_many.jsonl", "medium_many", "legacy"),
     ("white2_many.jsonl", "medium_many", "white_ens8_w100_refine"), ""),
    ("20 regions", "7 params, noisy",
     ("run6_medium_many_noisy.jsonl", "medium_many_noisy", "legacy"),
     ("white2_many.jsonl", "medium_many_noisy", "white_ens8_w100_refine"), ""),
    ("200 regions, real anatomy", "3 params, low noise",
     (LEGACY_LARGE, "large_lownoise", "legacy"),
     ("large_cdgn128.jsonl", "large_lownoise", "white_ens8_w100_cdgn128"), ""),
    ("200 regions, real anatomy", "7 params, low noise",
     (LEGACY_LARGE, "large_many", "legacy"),
     ("large_cdgn128.jsonl", "large_many", "white_ens8_w100_cdgn128"), ""),
    ("200 regions, real anatomy", "7 params, noisy",
     (LEGACY_LARGE, "large_many_noisy", "legacy"),
     ("large_cdgn128.jsonl", "large_many_noisy", "white_ens8_w100_cdgn128"), ""),
]


def row_layout(groups):
    """y positions (top to bottom) with a gap and a header slot between groups."""
    ys, heads, y = [], [], 0.0
    prev = None
    for g in groups:
        if g != prev:
            y -= 0.55 if prev is None else 1.05
            heads.append((g, y + 0.62))
            prev = g
        ys.append(y)
        y -= 1.0
    return np.array(ys), heads


def condition_axis(ax, labels, ys, heads, x_head=0.012):
    """Condition tick labels plus bold group headers, left-aligned at figure x ``x_head``."""
    ax.set_yticks(ys, labels)
    tr = blended_transform_factory(ax.figure.transFigure, ax.transData)
    for g, yh in heads:
        ax.text(x_head, yh, g, transform=tr, ha="left", va="center",
                fontsize=9.5, fontweight="bold", color=INK)
    ax.set_ylim(ys.min() - 0.6, heads[0][1] + 0.45)


# -------------------------------------------------------------------- figures
def fig_convergence(out):
    """Error vs epoch, 6 regions low noise: legacy stalls, the new Fitter converges."""
    leg = runs("run1.jsonl", "small_lownoise", "legacy")
    new = runs("fixed_small_low.jsonl", "small_lownoise", "map_lr01_ens8_w100")
    seeds = {r["seed"] for r in leg} & {r["seed"] for r in new}   # same truths for both
    leg = [r for r in leg if r["seed"] in seeds]
    new = [r for r in new if r["seed"] in seeds]

    def curves(rs):
        cs = []
        for r in rs:
            t = r["true"]
            e0 = np.median(list(r["init"]["rel_err"].values()))
            per = np.array([np.abs(np.asarray(r["traj"][k]) / t[k] - 1) for k in t])
            cs.append(np.concatenate([[e0], np.median(per, axis=0)]) * 100)
        return cs

    fig, ax = plt.subplots(figsize=(7, 3.9))
    fig.subplots_adjust(left=0.1, right=0.72, top=0.8, bottom=0.17)
    res = {}
    for name, rs, c in (("legacy", leg, LEGACY), ("new", new, NEW)):
        cs = curves(rs)
        for cv in cs:
            ax.plot(np.arange(len(cv)), cv, color=c, lw=1, alpha=0.45, solid_capstyle="round")
        n = min(len(cv) for cv in cs)
        med = np.median([cv[:n] for cv in cs], axis=0)
        ax.plot(np.arange(n), med, color=c, lw=2.2, solid_capstyle="round")
        ax.plot(n - 1, med[-1], "o", ms=7, color=c, mec=SURFACE, mew=2)
        res[name] = (med[0], med[-1], len(rs), n - 1)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 40)
    ax.set_yticks([0.01, 0.1, 1, 10], ["0.01%", "0.1%", "1%", "10%"])
    ax.set_xlim(0, 41)
    ax.set_xlabel("epoch")
    ax.set_ylabel("median relative error of a, b, g")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(10, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.text(40, 11, "10% (success threshold)", color=INK2, fontsize=8, va="bottom", ha="right")
    l0, l1, ln, le = res["legacy"]
    n0, n1, nn, ne = res["new"]
    ax.text(le + 1.2, l1 * 0.75, f"legacy ModelFitting\n{l0:.1f}% \u2192 {l1:.1f}% in {le} epochs",
            va="top", fontsize=9, color=INK, clip_on=False)
    ax.text(ne + 1.5, n1, f"new Fitter\n{n0:.1f}% \u2192 {n1:.2f}%\nin {ne} epochs",
            va="center", fontsize=9, color=INK, clip_on=False)
    title(fig, f"Legacy fitting barely leaves its start; the new Fitter converges ({l1 / n1:.0f}× lower error)",
          f"Jansen-Rit, 6 regions, low noise; the same {len(seeds)} seeds (true parameters) for both, "
          "started at the prior means.\nThin lines: seeds; thick: median.")
    note(fig, "Sources: benchmarks/results/run1.jsonl (legacy), fixed_small_low.jsonl (map_lr01_ens8_w100:\n"
              "log-space parameters, lr 0.01, noise ensemble of 8, 100-sample windows; Adam only, no refinement).")
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"convergence: legacy {l0:.2f}% -> {l1:.2f}% ({ln} seeds, {le} ep); "
          f"new {n0:.2f}% -> {n1:.3f}% ({nn} seeds, {ne} ep)")


def fig_recovery(out):
    groups = [c[0] for c in CONDITIONS]
    labels = [c[1] + c[4] for c in CONDITIONS]
    ys, heads = row_layout(groups)
    fig, ax = plt.subplots(figsize=(7, 5.8))
    fig.subplots_adjust(left=0.3, right=0.88, top=0.875, bottom=0.185)
    ratios = []
    rng = np.random.default_rng(0)
    off = 0.19
    print("recovery error (median over seeds of per-seed median |rel err|):")
    for y, (_, lab, lsrc, nsrc, _) in zip(ys, CONDITIONS):
        meds = []
        for src, c, dy, mk in ((lsrc, LEGACY, off, "o"), (nsrc, NEW, -off, "o")):
            e = np.array([seed_error(r) for r in runs(*src)]) * 100
            jit = rng.uniform(-0.07, 0.07, len(e))
            ax.scatter(e, y + dy + jit, s=22, color=c, edgecolor=SURFACE, linewidth=0.8,
                       zorder=3, alpha=0.9)
            m = np.median(e)
            ax.plot([m, m], [y + dy - 0.17, y + dy + 0.17], color=INK if c == NEW else "#5c5c5c",
                    lw=2.2, solid_capstyle="round", zorder=4)
            meds.append((m, len(e)))
        ratio = meds[0][0] / meds[1][0]
        ratios.append(ratio)
        ax.text(1.015, y, f"{ratio:.0f}×", transform=ax.get_yaxis_transform(), va="center",
                ha="left", fontsize=10, fontweight="bold", color=INK)
        print(f"  {lab:22s} legacy {meds[0][0]:6.2f}% (n={meds[0][1]})  new {meds[1][0]:6.3f}% "
              f"(n={meds[1][1]})  ratio {ratio:.0f}x")
    ax.set_xscale("log")
    ax.set_xlim(0.01, 100)
    ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01%", "0.1%", "1%", "10%", "100%"])
    xgrid(ax)
    ax.axvline(10, color=INK2, lw=0.8, ls=(0, (1, 2)), zorder=1)
    condition_axis(ax, labels, ys, heads)
    ax.text(1.015, heads[0][1], "error\nratio", transform=ax.get_yaxis_transform(),
            fontsize=8, color=INK2, va="center")
    ax.set_xlabel("relative error per fit (median over fitted parameters, log scale)")
    handles = [Line2D([], [], marker="o", ls="", color=LEGACY, mec=SURFACE, ms=7, label="legacy ModelFitting"),
               Line2D([], [], marker="o", ls="", color=NEW, mec=SURFACE, ms=7, label="new Fitter"),
               Line2D([], [], color=INK2, lw=2.2, label="median")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.29, 0.945), ncol=3,
               handletextpad=0.3, columnspacing=1.2)
    title(fig, f"The new Fitter recovers Jansen-Rit parameters with {min(ratios):.0f}\u2013{max(ratios):.0f}\u00d7 "
               "lower error")
    note(fig, "Dots: one seed (true parameters drawn per seed); dotted line: 10%; error ratio = legacy median / "
              "new median.\nNew = whitened likelihood + Newton-refined Laplace mode; \u2020 i.i.d. likelihood, "
              "Adam endpoint. Sources (benchmarks/results/):\nrun1, run6_medium_many*, large_legacy_s0/s4, "
              "white2_small_*, white2_many, fixed_medium, large_cdgn128 (.jsonl).")
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def fig_success(out):
    groups = [c[0] for c in CONDITIONS]
    labels = [c[1] + c[4] for c in CONDITIONS]
    ys, heads = row_layout(groups)
    fig, ax = plt.subplots(figsize=(7, 5.6))
    fig.subplots_adjust(left=0.3, right=0.9, top=0.89, bottom=0.165)
    h = 0.34
    print("success (all params within 10%):")
    tot = {"legacy": [0, 0], "new": [0, 0]}
    fails = []   # new-Fitter failures: which parameters were off by >= 10%
    for y, (_, lab, lsrc, nsrc, _) in zip(ys, CONDITIONS):
        txt = []
        for name, src, c, dy in (("legacy", lsrc, LEGACY, h / 2 + 0.02), ("new", nsrc, NEW, -h / 2 - 0.02)):
            rs = runs(*src)
            k, n = sum(success(r) for r in rs), len(rs)
            if name == "new":
                fails += [sorted(p for p, e in rel_errs(r).items() if e >= SUCCESS_TOL)
                          for r in rs if not success(r)]
            tot[name][0] += k
            tot[name][1] += n
            frac = k / n * 100
            ax.barh(y + dy, max(frac, 0.6), height=h, color=c, linewidth=0)
            ax.text(max(frac, 0.6) + 1.2, y + dy, f"{k}/{n}", va="center", fontsize=8.5, color=INK)
            txt.append(f"{k}/{n}")
        print(f"  {lab:22s} legacy {txt[0]:5s} new {txt[1]}")
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    xgrid(ax)
    condition_axis(ax, labels, ys, heads)
    ax.set_xlabel("fits with every parameter within 10% of the truth")
    handles = [plt.Rectangle((0, 0), 1, 1, color=LEGACY, label="legacy ModelFitting"),
               plt.Rectangle((0, 0), 1, 1, color=NEW, label="new Fitter")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.29, 0.945), ncol=2,
               handlelength=1.0, handletextpad=0.4, columnspacing=1.2)
    lk, ln = tot["legacy"]
    nk, nn = tot["new"]
    title(fig, f"Fits now land within 10% of the truth {nk / nn:.0%} of the time, up from {lk / ln:.0%}")
    only_gf = sum(f == ["g_f"] for f in fails)
    note(fig, "Pooled over the conditions shown. New = whitened likelihood + Newton-refined Laplace mode; "
              "\u2020 i.i.d. likelihood, Adam endpoint.\n"
              f"{only_gf} of the {len(fails)} remaining failures miss on g_f alone (the weakly identified "
              "feedforward gain). Same sources as recovery_error.png.")
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"  pooled: legacy {lk}/{ln}, new {nk}/{nn}")


CALIB = [
    ("Likelihood: i.i.d. → whitened", "6 regions, low noise",
     ("fixed_small_low.jsonl", "small_lownoise", "map_ens8_w100_refine"),
     ("white2_small_low.jsonl", "small_lownoise", "white_ens8_w100_refine")),
    ("Likelihood: i.i.d. → whitened", "6 regions, high noise",
     ("fixed_small_high.jsonl", "small_highnoise", "map_ens8_w100_refine"),
     ("white2_small_high.jsonl", "small_highnoise", "white_ens8_w100_refine")),
    ("Likelihood: i.i.d. → whitened", "20 reg., 7 params, low noise",
     ("fixed_many.jsonl", "medium_many", "map_ens8_w100_refine"),
     ("white2_many.jsonl", "medium_many", "white_ens8_w100_refine")),
    ("Likelihood: i.i.d. → whitened", "20 reg., 7 params, noisy",
     ("fixed_many.jsonl", "medium_many_noisy", "map_ens8_w100_refine"),
     ("white2_many.jsonl", "medium_many_noisy", "white_ens8_w100_refine")),
    ("200 regions: plain → debiased Gauss-Newton", "7 params, low noise",
     ("large_cgn128.jsonl", "large_many", "white_ens8_w100_cgn128"),
     ("large_cdgn128.jsonl", "large_many", "white_ens8_w100_cdgn128")),
    ("200 regions: plain → debiased Gauss-Newton", "7 params, noisy",
     ("large_cgn128.jsonl", "large_many_noisy", "white_ens8_w100_cgn128"),
     ("large_cdgn128.jsonl", "large_many_noisy", "white_ens8_w100_cdgn128")),
]


def fig_calibration(out):
    groups = [c[0] for c in CALIB]
    ys, heads = row_layout(groups)
    vals = [(calib(runs(*b)), calib(runs(*a))) for _, _, b, a in CALIB]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 4.6), sharey=True,
                                 gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.12})
    fig.subplots_adjust(left=0.29, right=0.97, top=0.73, bottom=0.2)
    print("calibration (before -> after): coverage95, z s.d.")
    for y, (_, lab, _, _), ((cb, zb), (ca, za)) in zip(ys, CALIB, vals):
        for ax, b, a in ((a1, cb, ca), (a2, zb, za)):
            ax.plot([b, a], [y, y], color=AXIS, lw=2, zorder=2, solid_capstyle="round")
            ax.plot(b, y, "o", ms=8, color=LEGACY, mec=SURFACE, mew=1.5, zorder=3)
            ax.plot(a, y, "o", ms=8, color=NEW, mec=SURFACE, mew=1.5, zorder=4)
        print(f"  {lab:30s} cov {cb:.2f} -> {ca:.2f}   z s.d. {zb:.1f} -> {za:.1f}")
    a1.set_xlim(0, 1.04)
    a1.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    a1.axvline(0.95, color=INK, lw=1, zorder=1)
    a1.text(0.95, 1.0, " 0.95 target", transform=a1.get_xaxis_transform(), fontsize=8, color=INK2,
            ha="right", va="bottom")
    a1.set_xlabel("95% interval coverage (target 0.95)")
    a2.set_xscale("log")
    a2.set_xlim(0.5, 40)
    a2.set_xticks([0.5, 1, 2, 5, 10, 20, 40], ["0.5", "1", "2", "5", "10", "20", "40"])
    a2.axvline(1, color=INK, lw=1, zorder=1)
    a2.text(1, 1.0, "1 = calibrated", transform=a2.get_xaxis_transform(), fontsize=8, color=INK2,
            ha="left", va="bottom")
    a2.set_xlabel("s.d. of z-scores, log scale (>1: too narrow)")
    for ax in (a1, a2):
        xgrid(ax)
    condition_axis(a1, [c[1] for c in CALIB], ys, heads)
    handles = [Line2D([], [], marker="o", ls="", color=LEGACY, mec=SURFACE, ms=8, label="before"),
               Line2D([], [], marker="o", ls="", color=NEW, mec=SURFACE, ms=8, label="now (default)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.29, 0.845), ncol=2,
               handletextpad=0.3, columnspacing=1.2)
    zb_all = [v[0][1] for v in vals]
    za_all = [v[1][1] for v in vals]
    title(fig, "Whitening and debiased curvature make Laplace posteriors far better calibrated",
          f"z-score s.d. falls from {min(zb_all):.1f}\u2013{max(zb_all):.0f} to {min(za_all):.1f}\u2013"
          f"{max(za_all):.1f}; at low SNR intervals are still somewhat too narrow.\n"
          "Pooled over seeds and parameters (8\u201316 seeds per condition), Newton-refined Laplace mode.")
    note(fig, "Sources: benchmarks/results/fixed_small_low, fixed_small_high, fixed_many (i.i.d.); white2_small_low, "
              "white2_small_high,\nwhite2_many (whitened); large_cgn128 (plain GN), large_cdgn128 (debiased GN); "
              "all .jsonl, 128-member curvature at 200 regions.")
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# Prototype (bayes_proto, mixture-density network, its 50 study6 subjects): r for g / g_EE,
# from the table in benchmarks/README.md ("fMRI: reduced Wong-Wang + BOLD"); not in a result file.
PROTOTYPE_R = {"all": (0.98, 0.98), "ac": (0.96, 0.96), "fc": (0.73, 0.81)}
FEATURES = [("all", "all 12 features"), ("ac", "autocorrelation (7)"), ("fc", "FC only (5)")]


def fig_fmri(out):
    ev = {r["features"]: r for r in load([os.path.join(RESULTS, "fmri_npe", "evaluation.jsonl")])}
    fig = plt.figure(figsize=(7, 3.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], hspace=0.9, wspace=0.32,
                          left=0.29, right=0.98, top=0.7, bottom=0.2)
    ax = fig.add_subplot(gs[:, 0])
    # rows: feature set x parameter
    rows = [(f, lab, p) for f, lab in FEATURES for p in ("g", "g_EE")]
    ys = []
    y = 0.0
    for i, (f, lab, p) in enumerate(rows):
        if i and p == "g":
            y -= 0.6
        ys.append(y)
        y -= 1
    print("fMRI NPE held-out r (whobpyt vs prototype):")
    for y, (f, lab, p) in zip(ys, rows):
        r_new = ev[f][f"{p}_heldout_r"]
        r_old = PROTOTYPE_R[f][0 if p == "g" else 1]
        ax.plot([r_old, r_new], [y, y], color=AXIS, lw=2, zorder=2)
        ax.plot(r_old, y, "o", ms=8, color=LEGACY, mec=SURFACE, mew=1.5, zorder=3)
        ax.plot(r_new, y, "o", ms=8, color=NEW, mec=SURFACE, mew=1.5, zorder=4)
        print(f"  {f:4s} {p:5s} new {r_new:.3f} (MAE {ev[f][f'{p}_heldout_mae']:.2f}, "
              f"cov90 {ev[f][f'{p}_cover90']:.2f})  prototype {r_old:.2f}")
    ax.set_yticks(ys, [p for _, _, p in rows])
    for f, lab in FEATURES:
        yy = [y for y, r in zip(ys, rows) if r[0] == f]
        ax.text(0.012, np.mean(yy), lab.replace(" (", "\n("), transform=blended_transform_factory(fig.transFigure, ax.transData),
                ha="left", va="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_xlim(0.7, 1.0)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(min(ys) - 0.6, 0.6)
    xgrid(ax)
    ax.set_xlabel("correlation of posterior mean with truth (r)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=LEGACY, mec=SURFACE, ms=8, label="prototype"),
                       Line2D([], [], marker="o", ls="", color=NEW, mec=SURFACE, ms=8, label="whobpyt NPE")],
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.3, columnspacing=1)

    n = ev["all"]["n_heldout"]
    nb = len(ev["all"]["g_rank_hist"])
    exp = n / nb
    lo, hi = exp - 1.96 * np.sqrt(n * (1 / nb) * (1 - 1 / nb)), exp + 1.96 * np.sqrt(n * (1 / nb) * (1 - 1 / nb))
    for i, (p, name) in enumerate((("g", "g (global coupling)"), ("g_EE", "g_EE (local excitation)"))):
        a = fig.add_subplot(gs[i, 1])
        h = ev["all"][f"{p}_rank_hist"]
        a.axhspan(lo, hi, color="#efefef", lw=0, zorder=0)
        a.axhline(exp, color=INK2, lw=0.8, zorder=1)
        a.bar(np.arange(nb), h, width=0.82, color=NEW, linewidth=0, zorder=2)
        a.set_ylim(0, 160)
        a.set_yticks([0, 50, 100, 150])
        a.set_xticks([])
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.set_title(name, fontsize=9.5, color=INK, loc="left", pad=3)
        a.set_ylabel("draws", fontsize=9)
        if i == 1:
            a.set_xlabel("rank of truth among posterior samples\n(grey band: 95% range if uniform)",
                         fontsize=9)
        print(f"  rank hist {p}: {h} (uniform {exp:.0f}, 95% band {lo:.0f}-{hi:.0f})")
    rg, re_ = ev["all"]["g_heldout_r"], ev["all"]["g_EE_heldout_r"]
    title(fig, f"fMRI NPE: g (r = {rg:.2f}) and g_EE (r = {re_:.2f}) recovered, posteriors calibrated",
          f"Reduced Wong-Wang + BOLD, 66 regions, connectome marginalised; {n:,} held-out prior draws.\n"
          f"90% intervals contain the truth in {ev['all']['g_cover90']:.0%} (g) and "
          f"{ev['all']['g_EE_cover90']:.0%} (g_EE) of draws.")
    note(fig, "Sources: benchmarks/results/fmri_npe/evaluation.jsonl; prototype r from benchmarks/README.md "
              "(mixture-density network,\nits 50 subjects). Rank histograms: all 12 features, 10 bins.")
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=os.path.join(REPO, "doc", "_static", "whatsnew"))
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    fig_convergence(os.path.join(a.out, "convergence.png"))
    fig_recovery(os.path.join(a.out, "recovery_error.png"))
    fig_success(os.path.join(a.out, "success_rate.png"))
    fig_calibration(os.path.join(a.out, "posterior_calibration.png"))
    fig_fmri(os.path.join(a.out, "fmri_npe.png"))
    print(f"wrote 5 figures to {a.out}")


if __name__ == "__main__":
    main()
