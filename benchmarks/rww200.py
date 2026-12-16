"""Resting fMRI at 200 regions: NPE with regional noise and an empirical connectome prior.

Reproduces, with the current API, the "regional-noise + empirical-SC" setting
of the Schaefer-200 Bayesian RWW prototype (``whobpyt_rww_add/bayes_proto/
schaefer200``: ``genemp.py``, ``bankemp.py``, ``npehet.py``; results
``out_emp`` (v2 features) and ``out_emp_pca`` (v2 + FC-PCA 500) in its
``STATUS.md``):

* model: :class:`whobpyt.models.WongWang` on the Schaefer-200 template,
  HCP timing (dt 0.048, 15 steps per TR of 0.72 s), 1200 TRs after 100
  discarded, observation noise 0.021, g_IE / g_EI / I_0 at nominal;
* inferred (401 raw coordinates): g ~ U(10, 90), g_EE ~ U(0.8, 3.2)
  (``Interval``: logit coordinates); shared state noise sigma_in
  log-uniform on [0.01, 0.05] (raw = log sigma_in, uniform prior on the raw
  value); regional log-deviations ``sigma_in_dev`` (sum zero, sd 0.8, 199
  coordinates); node gains ``node_gain`` (sum zero, 199 coordinates);
* subject connectome: :class:`whobpyt.simulate.ConnectomePrior` with the
  180 training subjects' SCs as the pool, extra node gains sd 0.1, no edge
  augmentation (``--pool-eps`` to add it); the node-gain target is the
  least-squares node-gain projection of the drawn connectome onto the
  template;
* features: ``bold_node_summaries(..., sc_weighted=True)`` (1612, the
  prototype's "v2"), optionally plus ``FCPCA(k=500)`` scores fitted on the
  first 8 bank files;
* flow: ``ARCH_REGULARISED`` (the prototype's variant C), AdamW weight
  decay 1e-4, plateau schedule, patience 30, at most 500 epochs.

Test sets: 4 x 1024 held-out prior draws (SBC-style 90% coverage); "cohort"
(50 draws from the training prior); "realsc" (the 20 held-out subjects'
own connectomes, 3 simulations each, node-gain target = their LS gains).
The bank stores simulations, features and FC only; the test sets' connectomes
(HCP-derived) are redrawn deterministically from ``--data`` at evaluation.

Usage (see ``benchmarks/README.md`` for the slurm commands)::

    python benchmarks/rww200.py bank --index $SLURM_ARRAY_TASK_ID   # 0..N_TRAIN+5
    python benchmarks/rww200.py train --pca 0        # and --pca 500
    python benchmarks/rww200.py evaluate --pca 0     # and --pca 500
    python benchmarks/rww200.py report
    python benchmarks/rww200.py figdata   # arrays for examples/eg__fmri_npe_200.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).parent / "results" / "rww200"
DATA = ("/external/rprshnas01/netdata_kcni/jglab/MemberSpaces/jdg/Code/whobpyt_rww_add/"
        "bayes_proto/schaefer200/data/sc.npz")
N_TR, WARMUP, PER_TASK, CHUNK = 1200, 100, 1024, 64
G_RANGE, GEE_RANGE, SIG_RANGE = (10.0, 90.0), (0.8, 3.2), (0.01, 0.05)
SIG_DELTA, SIG_ETA, SIG_XI = 0.8, 0.2, 0.1
NAMES = ["g", "g_EE", "sigma_in", "node_gain", "sigma_in_dev"]
N_TRAIN_TASKS = 40
SBC_TASKS = [900, 901, 902, 903]
SEEDS = {"cohort": 990, "realsc": 991}
PCA_FIT_TASKS = range(8)
COHORT_N, REALSC_REPEAT, REALSC_SUBJECTS = 50, 3, None  # None: all 20 held-out subjects


def tasks(n_train=N_TRAIN_TASKS):
    """Slurm array index -> bank task."""
    return list(range(n_train)) + SBC_TASKS + ["cohort", "realsc"]


def data_path(path=None):
    """sc.npz: ``path`` if given, else the lab copy if present, else downloaded
    with :func:`whobpyt.datasets.fetchers.fetch_egschaefer200sc`."""
    if path:
        return path
    if os.path.exists(DATA):
        return DATA
    from whobpyt.datasets.fetchers import fetch_egschaefer200sc
    return os.path.join(fetch_egschaefer200sc(), "sc.npz")


def load_sc(path=None):
    d = np.load(data_path(path))
    return d["template"].astype(np.float64), d["sc"][d["train"]].astype(np.float64), \
        d["sc"][d["test"]].astype(np.float64), d["ids"][d["test"]]


def make_model(template):
    from whobpyt.core import Interval, Param, Positive, Uniform
    from whobpyt.models import WongWang
    n = template.shape[0]
    params = dict(
        g=Param(50.0, fit=True, constraint=Interval(*G_RANGE), prior=Uniform(*G_RANGE)),
        g_EE=Param(2.0, fit=True, constraint=Interval(*GEE_RANGE), prior=Uniform(*GEE_RANGE)),
        sigma_in=Param(0.02, fit=True, constraint=Positive(), prior_on="raw",
                       prior=Uniform(math.log(SIG_RANGE[0]), math.log(SIG_RANGE[1]))),
        sigma_out=0.021,
        node_gain=Param.sum_zero(n, SIG_ETA),
        sigma_in_dev=Param.sum_zero(n, SIG_DELTA),
    )
    return WongWang(template, params=params, dt=0.048, sample_period=0.72)


def summary_fn(template):
    """BOLD -> [v2 features (12 + 8 N), FC lower triangle (N (N - 1) / 2)]."""
    from whobpyt.analysis import bold_node_summaries, fc_lower

    def f(o):
        b = torch.as_tensor(o["bold"])
        return torch.cat([bold_node_summaries(b, template, sc_weighted=True), fc_lower(b)], -1)
    return f


def values(model, theta):
    """Raw (M, 401) -> dict of parameter values (numpy)."""
    from whobpyt.core import ParameterSet
    ps = model.params
    raw = ParameterSet.unflatten(torch.as_tensor(theta, dtype=torch.float32), ps.layout(NAMES))
    return {k: ps[k].value(r).double().numpy() for k, r in raw.items()}


def fixed_connectomes(sc_true, gains):
    """Nuisance replaying given connectomes (M, N, N) with node-gain targets (M, N), in order."""
    sc_true, gains = torch.as_tensor(sc_true, dtype=torch.float64), torch.as_tensor(gains, dtype=torch.float64)
    pos = [0]

    def draw(B, gen):
        i = pos[0]
        pos[0] += B
        w, a = sc_true[i:i + B], gains[i:i + B]
        w = w / torch.linalg.matrix_norm(w, keepdim=True)
        resid = w * torch.exp(-(a[:, :, None] + a[:, None, :]))
        return {"sc": resid.float(), "node_gain": a.float()}
    return draw


def test_connectomes(task, template, train_sc, test_sc, pool_eps=0.0):
    """Connectomes (M, N, N), node-gain targets (M, N) and pool indices of a test set.

    Deterministic (seeded), so :func:`evaluate` redraws them instead of
    storing subject-derived connectomes in the bank. "cohort": draws from the
    training-pool prior; "realsc": the held-out subjects' own SCs (unit norm),
    target = their LS node gains.
    """
    from whobpyt.simulate import ConnectomePrior
    gen = torch.Generator().manual_seed(SEEDS[task])
    if task == "cohort":
        prior = ConnectomePrior(template, pool=train_sc, sig_xi=SIG_XI, sig_pool_eps=pool_eps)
        s = prior.sample(COHORT_N, gen)
        return s["sc"].double(), s["node_gain"].double(), {"pool_index": s["pool_index"]}
    k = np.repeat(np.arange(len(test_sc))[:REALSC_SUBJECTS], REALSC_REPEAT)
    prior = ConnectomePrior(template, pool=test_sc, sig_xi=0.0)
    w = prior.pool[k]
    return (w / torch.linalg.matrix_norm(w, keepdim=True), prior.pool_gains[k],
            {"test_index": torch.as_tensor(k)})


def run_bank(task, data=None, pool_eps=0.0):
    from whobpyt.core import ParameterSet
    from whobpyt.inference import simulate_bank
    from whobpyt.simulate import ConnectomePrior
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    torch.set_flush_denormal(True)
    name = task if isinstance(task, str) else f"bank_{task:03d}"
    path = OUT / "bank" / f"{name}.pt"
    if path.exists():
        return f"{path} exists"
    template, train_sc, test_sc, _ = load_sc(data)
    N = template.shape[0]
    m = make_model(template)
    summ = summary_fn(template)
    t0 = time.time()
    extra = {}
    if isinstance(task, int):
        prior = ConnectomePrior(template, pool=train_sc, sig_xi=SIG_XI, sig_pool_eps=pool_eps)
        theta, x = simulate_bank(m, NAMES, summ, PER_TASK, n_samples=N_TR, warmup=WARMUP,
                                 chunk=CHUNK, seed=task, nuisance=prior)
    else:
        seed = SEEDS[task]
        sc_true, gains, extra = test_connectomes(task, template, train_sc, test_sc, pool_eps)
        M = len(gains)
        ps = m.params
        torch.manual_seed(seed)
        raw = ps.sample_prior_raw(M, NAMES)
        raw["node_gain"] = ps["node_gain"].constraint.to_raw(gains.float())
        theta_in = ParameterSet.flatten(raw, ps.layout(NAMES))
        theta, x, idx = simulate_bank(m, NAMES, summ, M, n_samples=N_TR, warmup=WARMUP,
                                      chunk=CHUNK, seed=seed, theta=theta_in,
                                      nuisance=fixed_connectomes(sc_true, gains),
                                      return_index=True)
        # no connectomes are stored (they are HCP-derived): evaluate redraws them from --data
        extra = {k: v[idx] for k, v in extra.items()}
        extra.update(index=idx, pool_eps=pool_eps)
    nf = 12 + 8 * N
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"theta": theta, "F": x[:, :nf].clone(), "FC": x[:, nf:].half(),
                "seconds": time.time() - t0, **extra}, path)
    return f"{name}: {len(theta)} kept, {time.time() - t0:.0f} s"


def load_file(name):
    return torch.load(OUT / "bank" / f"{name}.pt", weights_only=False)


def load_features(names, pca):
    th, F = [], []
    for nm in names:
        p = OUT / "bank" / f"{nm}.pt"
        if not p.exists():
            print("missing", p, flush=True)
            continue
        d = torch.load(p, weights_only=False)
        f = d["F"]
        if pca is not None:
            f = torch.cat([f, pca.transform(d["FC"].float())], 1)
        th.append(d["theta"])
        F.append(f)
    th, F = torch.cat(th), torch.cat(F)
    ok = torch.isfinite(F).all(1) & torch.isfinite(th).all(1)
    return th[ok], F[ok]


def tag(pca, n_train=N_TRAIN_TASKS):
    """Output name: features, plus the number of training bank files if not the default."""
    return (f"pca{pca}" if pca else "v2") + ("" if n_train == N_TRAIN_TASKS else f"_n{n_train}")


def train(pca_k, n_train, max_epochs, threads):
    from whobpyt.analysis import FCPCA
    from whobpyt.inference import ARCH_REGULARISED, train_flow
    torch.set_num_threads(threads)
    t0 = time.time()
    pca = None
    if pca_k:
        fc = torch.cat([load_file(f"bank_{t:03d}")["FC"].float() for t in PCA_FIT_TASKS])
        pca = FCPCA(pca_k).fit(fc)
        del fc
        print(f"PCA fitted in {time.time() - t0:.0f} s", flush=True)
    theta, F = load_features([f"bank_{t:03d}" for t in range(n_train)], pca)
    print(f"training pairs {len(theta)}, features {F.shape[1]}", flush=True)
    est = train_flow(theta, F, **ARCH_REGULARISED, weight_decay=1e-4, lr_plateau=True,
                     patience=30, max_epochs=max_epochs, verbose=True)
    est.save(OUT / f"npe_{tag(pca_k, n_train)}.pt", names=NAMES,
             fc_pca=None if pca is None else pca.state_dict(), n_train_tasks=n_train)
    print(f"trained on {est.info['n_train']} in {est.info['train_s'] / 60:.0f} min, "
          f"best val NLL {min(est.info['val_nll'][0]):.2f}, epochs {len(est.info['val_nll'][0])}",
          flush=True)


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def evaluate(pca_k, threads, data=None, n_sbc_draws=500, n_draws=2000, n_train=N_TRAIN_TASKS):
    from whobpyt.analysis import FCPCA
    from whobpyt.inference import NPEEstimator
    torch.set_num_threads(threads)
    est = NPEEstimator.load(OUT / f"npe_{tag(pca_k, n_train)}.pt")
    pca = None if not est.extra.get("fc_pca") else FCPCA.from_state(est.extra["fc_pca"])
    template, train_sc, test_sc, _ = load_sc(data)
    N = template.shape[0]
    m = make_model(template)
    vc = est.info["val_nll"][0]
    res = {"features": tag(pca_k, n_train), "n_features": int(est.f_mean.numel()),
           "n_train": est.info["n_train"], "val_nll": float(min(vc)), "epochs": len(vc),
           "train_min": est.info["train_s"] / 60}
    # SBC-style coverage on held-out prior draws
    theta, F = load_features([f"bank_{t:03d}" for t in SBC_TASKS], pca)
    truth = values(m, theta)
    inside = {k: [] for k in NAMES}
    for i in range(len(theta)):
        d = values(m, est.sample(F[i], n_sbc_draws, seed=i))
        for k in NAMES:
            r = (d[k] < truth[k][i]).sum(0) / n_sbc_draws
            inside[k].append(np.abs(r - 0.5) <= 0.45)
    res["sbc_cover90"] = {k: float(np.mean(v)) for k, v in inside.items()}
    res["sbc_cover90"]["n"] = len(theta)
    # cohort / real-SC cohort
    tri = np.tril_indices(N, -1)
    for name in ("cohort", "realsc"):
        d = load_file(name)
        F = d["F"] if pca is None else torch.cat([d["F"], pca.transform(d["FC"].float())], 1)
        T = values(m, d["theta"])
        sc_all, gains, _ = test_connectomes(name, template, train_sc, test_sc,
                                            float(d.get("pool_eps", 0.0)))
        sc_true = sc_all[d["index"]].numpy()
        assert np.allclose(gains[d["index"]].numpy(), T["node_gain"], atol=1e-4), \
            f"{name}: redrawn connectomes do not match the bank"
        P = {k: {"mean": [], "q05": [], "q95": [], "sd": []} for k in NAMES}
        r_post, r_tmpl = [], []
        for i in range(len(F)):
            s = values(m, est.sample(F[i], n_draws, seed=10_000 + i))
            for k in NAMES:
                P[k]["mean"].append(s[k].mean(0))
                P[k]["sd"].append(s[k].std(0))
                q = np.percentile(s[k], [5, 95], axis=0)
                P[k]["q05"].append(q[0])
                P[k]["q95"].append(q[1])
            e = s["node_gain"][:500]
            w = np.mean([template * np.exp(a[:, None] + a[None, :]) for a in e], 0)
            r_post.append(_corr(w[tri], sc_true[i][tri]))
            r_tmpl.append(_corr(template[tri], sc_true[i][tri]))
        P = {k: {q: np.array(v) for q, v in p.items()} for k, p in P.items()}
        cov = lambda k: float(np.mean((T[k] >= P[k]["q05"]) & (T[k] <= P[k]["q95"])))
        out = {"n": len(F)}
        for k in ("g", "g_EE"):
            out[k] = dict(r=_corr(T[k], P[k]["mean"]),
                          mae=float(np.abs(T[k] - P[k]["mean"]).mean()), cover90=cov(k))
        out["sigma_in"] = dict(r_log=_corr(np.log(T["sigma_in"]), np.log(P["sigma_in"]["mean"])),
                               cover90=cov("sigma_in"))
        for k, sd in (("sigma_in_dev", SIG_DELTA), ("node_gain", SIG_ETA)):
            out[k] = dict(
                r_within_median=float(np.median([_corr(P[k]["mean"][i], T[k][i])
                                                 for i in range(len(F))])),
                post_to_prior_sd=float(P[k]["sd"].mean() / (sd * np.sqrt((N - 1) / N))),
                cover90=cov(k))
        out["node_gain"].update(rmse_post=float(np.sqrt(np.mean((P["node_gain"]["mean"] - T["node_gain"]) ** 2))),
                                rmse_prior=float(np.sqrt(np.mean(T["node_gain"] ** 2))))
        out["sc"] = dict(r_true_vs_template=float(np.mean(r_tmpl)),
                         r_true_vs_posterior_mean=float(np.mean(r_post)),
                         frac_improved=float(np.mean(np.array(r_post) > np.array(r_tmpl))))
        res[name] = out
    path = OUT / f"eval_{tag(pca_k, n_train)}.json"
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)
    return res


def figdata(threads, data=None, n_draws=500, out=None):
    """Small arrays for the gallery example ``examples/eg__fmri_npe_200.py``.

    Synthetic quantities only: truths, posterior means / sds / ranks of the
    global parameters, per-simulation recovery scores of the regional ones,
    the regional noise pattern of one example simulation (a prior draw), and
    the training curves. No connectome or node-gain vector (both are derived
    from HCP subjects) is stored.
    """
    from whobpyt.analysis import FCPCA
    from whobpyt.inference import NPEEstimator
    torch.set_num_threads(threads)
    template, _, _, _ = load_sc(data)
    m = make_model(template)
    D = {}
    for t in ("v2", "pca500"):
        for n_train in (40, 80, 200):
            p = OUT / f"npe_{tag(int(t[3:]) if t != 'v2' else 0, n_train)}.pt"
            est = NPEEstimator.load(p)
            D[f"{t}_n{n_train}_val_nll"] = np.asarray(est.info["val_nll"][0], np.float32)
            D[f"{t}_n{n_train}_n_train"] = est.info["n_train"]
            e = json.loads((OUT / f"eval_{tag(int(t[3:]) if t != 'v2' else 0, n_train)}.json").read_text())
            D[f"{t}_n{n_train}_eval"] = json.dumps(e)
        est = NPEEstimator.load(OUT / f"npe_{tag(int(t[3:]) if t != 'v2' else 0, 200)}.pt")
        pca = None if not est.extra.get("fc_pca") else FCPCA.from_state(est.extra["fc_pca"])
        sets = {"sbc": load_features([f"bank_{k:03d}" for k in SBC_TASKS], pca)}
        for nm in ("cohort", "realsc"):
            d = load_file(nm)
            F = d["F"] if pca is None else torch.cat([d["F"], pca.transform(d["FC"].float())], 1)
            sets[nm] = (d["theta"], F)
        for nm, (theta, F) in sets.items():
            T = values(m, theta)
            g = {k: dict(truth=T[k], mean=[], sd=[], rank=[], q05=[], q95=[])
                 for k in ("g", "g_EE", "sigma_in")}
            r_eta, r_delta, hist_eta, hist_delta = [], [], np.zeros(20), np.zeros(20)
            for i in range(len(F)):
                s = values(m, est.sample(F[i], n_draws, seed=20_000 + i))
                for k, v in g.items():
                    x = s[k].ravel()
                    v["mean"].append(x.mean()); v["sd"].append(x.std())
                    v["rank"].append(float((x < T[k][i].item()).mean()))
                    q = np.percentile(x, [5, 95]); v["q05"].append(q[0]); v["q95"].append(q[1])
                for k, rr, hh in (("node_gain", r_eta, hist_eta), ("sigma_in_dev", r_delta, hist_delta)):
                    rr.append(_corr(s[k].mean(0), T[k][i]))
                    hh += np.histogram((s[k] < T[k][i]).mean(0), bins=20, range=(0, 1))[0]
                if nm == "sbc" and i == 7:   # example simulation: regional noise pattern
                    D[f"{t}_example_delta_truth"] = T["sigma_in_dev"][i].astype(np.float32)
                    D[f"{t}_example_delta_mean"] = s["sigma_in_dev"].mean(0).astype(np.float32)
                    D[f"{t}_example_delta_sd"] = s["sigma_in_dev"].std(0).astype(np.float32)
            for k, v in g.items():
                for q, a in v.items():
                    D[f"{t}_{nm}_{k}_{q}"] = np.asarray(a, np.float32).ravel()
            D[f"{t}_{nm}_r_eta"] = np.asarray(r_eta, np.float32)
            D[f"{t}_{nm}_r_delta"] = np.asarray(r_delta, np.float32)
            D[f"{t}_{nm}_rankhist_eta"] = hist_eta
            D[f"{t}_{nm}_rankhist_delta"] = hist_delta
            print(t, nm, len(F), flush=True)
    path = Path(out) if out else OUT / "figdata.npz"
    np.savez_compressed(path, **D)
    print(path, path.stat().st_size / 1e6, "MB", flush=True)


#: Prototype results: ``out_emp`` (v2 features) and ``out_emp_pca`` (v2 + FC-PCA 500),
#: from their ``summary.json`` (also in STATUS.md, "Empirical-SC NPE ...").
PROTOTYPE = {
    "v2": dict(val_nll=332.5, n_train=194560,
               sbc=dict(g=0.946, g_EE=0.915, node_gain=0.857, sigma_in=0.955, sigma_in_dev=0.931),
               cohort=dict(g_r=0.866, g_mae=8.32, gEE_r=0.556, delta_r=0.630, eta_r=0.205,
                           eta_sd=0.748, sc="0.900 -> 0.900 (48%)"),
               realsc=dict(g_r=0.941, g_mae=6.79, gEE_r=0.724, delta_r=0.627, eta_r=0.221,
                           eta_sd=0.749, sc="0.910 -> 0.910 (43%)")),
    "pca500": dict(val_nll=326.7, n_train=194560,
                   sbc=dict(g=0.963, g_EE=0.919, node_gain=0.895, sigma_in=0.982,
                            sigma_in_dev=0.936),
                   cohort=dict(g_r=0.879, g_mae=8.21, gEE_r=0.570, delta_r=0.664, eta_r=0.515,
                               eta_sd=0.686, sc="0.900 -> 0.905 (82%)"),
                   realsc=dict(g_r=0.922, g_mae=7.48, gEE_r=0.713, delta_r=0.671, eta_r=0.257,
                               eta_sd=0.701, sc="0.910 -> 0.909 (35%)")),
}


def report():
    fmt = lambda v, d=2: "—" if v is None else (v if isinstance(v, str) else f"{v:.{d}f}")
    rows = ["| Features | Source | Val. NLL | SBC g / g_EE / sigma / η / δ | "
            "g r (MAE) | g_EE r | δ r | η r | η sd ratio | SC r (template -> posterior) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for t in ("v2", "pca500"):
        cands = [("prototype (194560 train)", PROTOTYPE[t])]
        for p in sorted(OUT.glob(f"eval_{t}*.json")):
            r = json.loads(p.read_text())
            new = dict(val_nll=r["val_nll"], sbc={k: r["sbc_cover90"][k] for k in NAMES})
            for nm in ("cohort", "realsc"):
                c = r[nm]
                new[nm] = dict(g_r=c["g"]["r"], g_mae=c["g"]["mae"], gEE_r=c["g_EE"]["r"],
                               delta_r=c["sigma_in_dev"]["r_within_median"],
                               eta_r=c["node_gain"]["r_within_median"],
                               eta_sd=c["node_gain"]["post_to_prior_sd"],
                               sc=f"{c['sc']['r_true_vs_template']:.3f} -> "
                                  f"{c['sc']['r_true_vs_posterior_mean']:.3f} "
                                  f"({100 * c['sc']['frac_improved']:.0f}%)")
            cands.append((f"whobpyt ({r['n_train']} train)", new))
        for src, v in cands:
            s = v["sbc"]
            sbc = " / ".join(fmt(s[k]) for k in ("g", "g_EE", "sigma_in", "node_gain",
                                                 "sigma_in_dev"))
            for nm in ("cohort", "realsc"):
                c = v[nm]
                rows.append(f"| {t} | {src}, {nm} | {fmt(v['val_nll'], 1)} | {sbc} | "
                            f"{fmt(c['g_r'])} ({fmt(c['g_mae'], 1)}) | {fmt(c['gEE_r'])} | "
                            f"{fmt(c['delta_r'])} | {fmt(c['eta_r'])} | {fmt(c['eta_sd'])} | "
                            f"{c['sc']} |")
    text = "\n".join(rows) + "\n"
    (OUT / "comparison.md").write_text(text)
    print(text)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["bank", "train", "evaluate", "report", "figdata"])
    p.add_argument("--index", type=int, help="bank: slurm array index into tasks()")
    p.add_argument("--task", help="bank: task number, 'cohort' or 'realsc'")
    p.add_argument("--n-train-tasks", type=int, default=N_TRAIN_TASKS)
    p.add_argument("--data", default=None,
                   help="sc.npz (template, sc, train, test, ids); default: lab copy or fetch_egschaefer200sc()")
    p.add_argument("--pool-eps", type=float, default=0.0)
    p.add_argument("--pca", type=int, default=0, help="FC-PCA components (0 = v2 only)")
    p.add_argument("--max-epochs", type=int, default=500)
    p.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    p.add_argument("--out", default=None, help="results directory (default results/rww200)")
    a = p.parse_args(argv)
    global OUT
    if a.out:
        OUT = Path(a.out)
    if a.stage == "bank":
        if a.index is not None:
            task = tasks(a.n_train_tasks)[a.index]
        else:
            task = a.task if a.task in SEEDS else int(a.task)
        print(run_bank(task, a.data, a.pool_eps), flush=True)
    elif a.stage == "train":
        train(a.pca, a.n_train_tasks, a.max_epochs, a.threads)
    elif a.stage == "evaluate":
        evaluate(a.pca, a.threads, a.data, n_train=a.n_train_tasks)
    elif a.stage == "figdata":
        figdata(a.threads, a.data)
    else:
        report()


if __name__ == "__main__":
    main()
