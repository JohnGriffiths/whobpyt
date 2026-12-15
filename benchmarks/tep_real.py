"""Fit the empirical TMS-evoked potential (``fetch_egtmseeg``) with models of increasing richness.

Split-half design: the model is fitted to the average of the even trials
(noise model from those trials too) and scored on the average of the odd
trials, so richer models (thousands of gains) are judged on what they
predict, not on what they memorise. The split-half reliability of the data
(even vs odd averages) is the ceiling.

    python benchmarks/tep_real.py NAME [--regional a,b] [--gains] [--lm]
        [--pulse MS] [--epochs E] [--fit-k] [--gain-sd S] [--out FILE]
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--regional", default="", help="comma list of a,b,g fitted per region")
    ap.add_argument("--gains", action="store_true", help="fit the three NxN connection gains")
    ap.add_argument("--gain-sd", type=float, default=0.5)
    ap.add_argument("--gain-lr", type=float, default=0.02)
    ap.add_argument("--lm", action="store_true", help="fit the lead field (prior: physical)")
    ap.add_argument("--fit-k", action="store_true", help="fit the stimulus gain k")
    ap.add_argument("--fit-gfb", action="store_true", help="fit g_f and g_b")
    ap.add_argument("--pulse", type=float, default=10.0, help="pulse duration (ms)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n-noise", type=int, default=8)
    ap.add_argument("--std-in", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--keep-best", action="store_true", help="keep the lowest-training-loss epoch")
    ap.add_argument("--grad-clip", type=float, default=None)
    ap.add_argument("--objective", choices=["white", "iid"], default="white",
                    help="whitened Gaussian likelihood, or i.i.d. Gaussian (no noise model)")
    ap.add_argument("--out", default=None, help="default results/tep_real/NAME.jsonl")
    args = ap.parse_args()
    if args.out is None:  # one file per run: parallel appends to one NFS file are unsafe
        d0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "tep_real")
        os.makedirs(d0, exist_ok=True)
        args.out = os.path.join(d0, f"{args.name}.jsonl")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    torch.manual_seed(args.seed)
    warnings.filterwarnings("ignore")

    import mne
    from whobpyt.analysis import evoked_fit_statistics
    from whobpyt.core import LogNormal, Normal, Param, Positive
    from whobpyt.datasets.fetchers import fetch_egtmseeg
    from whobpyt.inference import Fitter, GaussianTimeSeries, NoiseWhitener
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator, stimuli

    t0 = time.time()
    d = fetch_egtmseeg()
    ep = mne.read_epochs(os.path.join(d, "Subject_1_low_voltage.fif"), verbose=False)
    ep.crop(-0.1, 0.3, include_tmax=False)
    trials = ep.get_data()
    trials = trials * (4.0 / np.abs(trials.mean(0)).max())
    train, test = trials[0::2], trials[1::2]
    y_train, y_test = train.mean(0), test.mean(0)
    n_ch, T = y_train.shape
    onset = int(np.argmin(np.abs(ep.times)))
    post = slice(onset, T)

    sc = pd.read_csv(os.path.join(d, "Schaefer2018_200Parcels_7Networks_count.csv"),
                     header=None, sep=" ").values.astype(float)
    sc = np.log1p(sc) / np.linalg.norm(np.log1p(sc))
    atlas = pd.read_csv(os.path.join(
        d, "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.txt"))
    xyz = atlas[["R", "A", "S"]].to_numpy(float)
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    lf = np.load(os.path.join(d, "Subject_1_low_voltage_lf.npy"))
    ki = np.load(os.path.join(d, "stim_weights.npy")).ravel()
    N = sc.shape[0]

    W = NoiseWhitener.from_trials(train, order=10)
    obj = GaussianTimeSeries(sigma=1.0, whiten=W if args.objective == "white" else None)
    reg = set(filter(None, args.regional.split(",")))
    prior_mean = dict(a=100.0, b=50.0, g=100.0)
    prior_sd = dict(a=0.2, b=0.2, g=0.5)
    fitted = {}
    for k in ("a", "b", "g"):
        shape_val = np.full(N, prior_mean[k]) if k in reg else prior_mean[k]
        fitted[k] = Param(shape_val, fit=True, constraint=Positive(),
                          prior=LogNormal(np.log(prior_mean[k]), prior_sd[k]))
    fitted["cy0"] = Param(1.0, fit=True, constraint=Positive(), prior=LogNormal(0.0, 2.0))
    fixed = dict(g_f=10.0, g_b=10.0, std_in=args.std_in, mu=1.5, k=5.0, ki=ki,
                 y0=np.zeros(n_ch))
    if args.fit_k:
        fixed.pop("k")
        fitted["k"] = Param(5.0, fit=True, constraint=Positive(), prior=LogNormal(np.log(5.0), 1.0))
    if args.fit_gfb:
        for k in ("g_f", "g_b"):
            fixed.pop(k)
            fitted[k] = Param(10.0, fit=True, constraint=Positive(),
                              prior=LogNormal(np.log(10.0), 0.5))
    if args.gains:
        for w in ("w_p2p", "w_p2e", "w_p2i"):
            fitted[w] = Param(np.full((N, N), 0.05), fit=True, prior=Normal(0.05, args.gain_sd))
    if args.lm:
        s = float(lf.std())
        fitted["lm"] = Param(lf, fit=True, prior=Normal(torch.as_tensor(lf), 0.2 * s))
    m = JansenRit(sc, dist, lf, params={**fixed, **fitted})
    stim = stimuli.pulse(m, T, onset=onset, duration=int(round(args.pulse)), amplitude=1000.0)
    WARM = 1000
    sim = Simulator(m)

    # starting scale and per-channel offset (as in the tutorial)
    st = sim.run(n_samples=T, stimulus=stim, warmup=WARM, seed=1, batch=8,
                 values={"cy0": torch.ones(1)})["eeg"]
    off = st.mean(0)[:, :onset].mean(1)
    st = st - off[:, None]
    s0 = st.mean(0)
    c0 = float((s0 * y_train).sum() / (s0 * s0).sum())
    c0 = abs(c0) if c0 != 0 else 1.0
    m.params["cy0"].set_value(c0)
    m.params.add("y0", Param(c0 * off, fit=True, prior=Normal(0.0, 10.0)))

    lr_over = {"y0": 0.02}
    if args.gains:
        lr_over.update({w: args.gain_lr for w in ("w_p2p", "w_p2e", "w_p2i")})
    if args.lm:
        lr_over["lm"] = 0.01 * float(lf.std())
    f = Fitter(m, obj, lr=args.lr, n_noise=args.n_noise, lr_overrides=lr_over,
               grad_clip=args.grad_clip)
    res = f.fit(y_train, stimulus=stim, epochs=args.epochs, window=100, warmup=WARM,
                rewarmup=400, seed=args.seed, verbose=False, keep_best=args.keep_best)
    t_fit = time.time() - t0

    trials_fit = sim.run(n_samples=T, stimulus=stim, warmup=WARM, seed=2, batch=32)["eeg"]
    stats = {
        "train": evoked_fit_statistics(trials_fit, y_train, whitener=W, samples=post),
        "test": evoked_fit_statistics(trials_fit, y_test, whitener=W, samples=post),
        "ceiling": evoked_fit_statistics(train, y_test, whitener=W, samples=post),
    }
    scal = {k: float(m.params[k].value().detach().mean()) for k in m.params.fitted_names
            if m.params[k].value().numel() <= N}
    out = dict(name=args.name, args=vars(args), stats=stats, params=scal,
               loss=[float(np.ravel(x)[res.best_start]) for x in res.history["loss"]][-5:],
               n_fitted=int(sum(m.params[k].raw.numel() for k in m.params.fitted_names)),
               best_epoch=res.info.get("best_epoch"),
               time_s=time.time() - t0, fit_s=t_fit)
    print(json.dumps(out), flush=True)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    np.save(os.path.join(os.path.dirname(args.out), f"{args.name}_evoked.npy"),
            trials_fit.mean(0))


if __name__ == "__main__":
    main()
