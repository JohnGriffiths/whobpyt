"""fMRI (reduced Wong-Wang + BOLD) parameter recovery with built-in NPE.

Reproduces the 2-parameter NPE study of the Bayesian RWW prototypes
(``whobpyt_rww_add/bayes_proto``, results 2026-12-09) with the current API:

* model: :class:`whobpyt.models.WongWang` on the 66-region Hagmann connectome
  (``fetch_eggriffiths2022``), 1200 TRs after 100 discarded, state noise
  0.02, observation noise 0.021;
* prior: g ~ U(10, 90), g_EE ~ U(0.8, 3.2) (``Interval`` constraints, so
  the flow works on logit coordinates); g_IE, g_EI fixed at nominal;
* subject connectome unknown: template x exp(N(0, 0.2^2)) per connection
  (symmetric), marginalised as a nuisance;
* features: the 12 statistics of :func:`whobpyt.analysis.bold_summaries`
  (SC-relative ones use the template);
* bank: 42 x 512 prior draws; tasks 0-39 train, 40-41 held out for
  calibration and recovery metrics.

Usage::

    python benchmarks/fmri_npe.py bank --tasks 0-41 --jobs 24
    python benchmarks/fmri_npe.py train --features all ac fc
    python benchmarks/fmri_npe.py evaluate --features all ac fc
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).parent / "results" / "fmri_npe"
NAMES = ["g", "g_EE"]
LO, HI = {"g": 10.0, "g_EE": 0.8}, {"g": 90.0, "g_EE": 3.2}
N_TR, WARMUP, PER_TASK, SC_NOISE = 1200, 100, 512, 0.2
TRAIN_TASKS, HELD_OUT_TASKS = range(0, 40), range(40, 42)
FEATURES = {"all": list(range(12)), "ac": list(range(7)), "fc": list(range(7, 12))}


def template_sc():
    """Hagmann 66-region connectome: symmetrised, zero diagonal, log1p, unit norm."""
    from whobpyt.datasets.fetchers import fetch_eggriffiths2022
    w = np.loadtxt(Path(fetch_eggriffiths2022()) / "hagmann" / "weights.txt")
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0)
    w = np.log1p(w)
    return w / np.linalg.norm(w)


def make_model(sc):
    from whobpyt.core import Interval, Param, Uniform
    from whobpyt.models import WongWang
    fit = {k: Param(0.5 * (LO[k] + HI[k]), fit=True, constraint=Interval(LO[k], HI[k]),
                    prior=Uniform(LO[k], HI[k])) for k in NAMES}
    return WongWang(sc, params=dict(sigma_in=0.02, sigma_out=0.021, **fit))


def nuisance(sc):
    """Per-simulation symmetric log-normal connection noise on the template."""
    n = sc.shape[0]

    def draw(B, gen):
        e = SC_NOISE * torch.randn(B, n, n, generator=gen)
        e = torch.tril(e, -1)
        return {"edge_gain": e + e.transpose(-1, -2)}
    return draw


def run_task(task):
    torch.set_num_threads(1)
    from whobpyt.analysis import bold_summaries
    from whobpyt.inference import simulate_bank
    path = OUT / "bank" / f"task{task:03d}.pt"
    if path.exists():
        return task, "exists"
    sc = template_sc()
    m = make_model(sc)
    theta, x = simulate_bank(m, NAMES, lambda o: bold_summaries(o["bold"], sc), PER_TASK,
                             n_samples=N_TR, warmup=WARMUP, chunk=256, seed=task,
                             nuisance=nuisance(sc))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"theta": theta, "x": x}, path)
    return task, f"{len(theta)} ok"


def load(tasks):
    d = [torch.load(OUT / "bank" / f"task{t:03d}.pt") for t in tasks]
    return torch.cat([a["theta"] for a in d]), torch.cat([a["x"] for a in d])


def values(theta):
    """Raw (logit) -> parameter values, (M, 2) numpy."""
    m = make_model(np.eye(2))
    return np.stack([m.params[k].value(theta[:, i]).numpy() for i, k in enumerate(NAMES)], 1)


def evaluate(feat, n_draws=2000):
    from whobpyt.inference import NPEEstimator
    est = NPEEstimator.load(OUT / f"npe_{feat}.pt")
    theta, x = load(HELD_OUT_TASKS)
    x = x[:, FEATURES[feat]]
    truth = values(theta)
    post_mean, post_sd, cover50, cover90, ranks = [], [], [], [], []
    for i in range(len(theta)):
        d = values(est.sample(x[i], n_draws, seed=i))
        post_mean.append(d.mean(0))
        post_sd.append(d.std(0))
        q = np.quantile(d, [0.05, 0.25, 0.75, 0.95], axis=0)
        cover50.append((q[1] <= truth[i]) & (truth[i] <= q[2]))
        cover90.append((q[0] <= truth[i]) & (truth[i] <= q[3]))
        ranks.append((d < truth[i]).mean(0))
    pm, ps = np.array(post_mean), np.array(post_sd)
    res = {"features": feat, "n_heldout": len(theta), "n_train": est.info["n_train"]}
    for j, k in enumerate(NAMES):
        for tag, sl in (("heldout", slice(None)), ("first50", slice(0, 50))):
            res[f"{k}_{tag}_r"] = float(np.corrcoef(pm[sl, j], truth[sl, j])[0, 1])
            res[f"{k}_{tag}_mae"] = float(np.abs(pm[sl, j] - truth[sl, j]).mean())
        res[f"{k}_cover50"] = float(np.mean([c[j] for c in cover50]))
        res[f"{k}_cover90"] = float(np.mean([c[j] for c in cover90]))
        res[f"{k}_post_sd"] = float(ps[:, j].mean())
        res[f"{k}_rank_hist"] = np.histogram([r[j] for r in ranks], bins=10,
                                             range=(0, 1))[0].tolist()
    cs = [np.corrcoef(values(est.sample(x[i], 1000, seed=i)).T)[0, 1] for i in range(100)]
    res["mean_post_corr_g_gEE"] = float(np.mean(cs))
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["bank", "train", "evaluate"])
    p.add_argument("--tasks", default="0-41")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--features", nargs="+", default=["all"])
    p.add_argument("--ensemble", type=int, default=5)
    a = p.parse_args(argv)
    if a.stage == "bank":
        lo, hi = map(int, a.tasks.split("-"))
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            for t, status in pool.imap_unordered(run_task, range(lo, hi + 1)):
                print(f"task {t}: {status}", flush=True)
    elif a.stage == "train":
        from whobpyt.inference import train_flow
        torch.set_num_threads(a.jobs)
        theta, x = load(TRAIN_TASKS)
        for feat in a.features:
            est = train_flow(theta, x[:, FEATURES[feat]], n_ensemble=a.ensemble, verbose=True)
            est.save(OUT / f"npe_{feat}.pt")
            print(f"{feat}: trained on {est.info['n_train']} in {est.info['train_s']:.0f} s",
                  flush=True)
    else:
        torch.set_num_threads(a.jobs)
        with open(OUT / "evaluation.jsonl", "a") as f:
            for feat in a.features:
                r = evaluate(feat)
                f.write(json.dumps(r) + "\n")
                print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
