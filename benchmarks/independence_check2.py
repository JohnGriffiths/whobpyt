"""Bisect the run-level dependence found by independence_check.py.

E) separate runs, widely spread random seeds;  F) runs of 2K members: covariance
between the two halves' means (0 if members are independent).
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from independence_check import K, R, _sim, ratio  # noqa: E402


def job(args):
    torch.set_num_threads(1)
    seed, batch = args
    return _sim(batch, seed)


def main():
    rng = np.random.default_rng(2024)
    with mp.get_context("spawn").Pool(24) as pool:
        E = np.stack(pool.map(job, [(int(s), K) for s in rng.integers(1, 2**62, R)]))
        print(f"E) spread seeds:   ratio = {ratio(E):.3f}", flush=True)
        F = np.stack(pool.map(job, [(900_000 + r, 2 * K) for r in range(R)]))
    m1, m2 = F[:, :K].mean(1), F[:, K:].mean(1)
    cov = ((m1 - m1.mean(0)) * (m2 - m2.mean(0))).mean(0).sum()
    var = 0.5 * (m1.var(0) + m2.var(0)).sum()
    print(f"F) halves of one run: corr(mean1, mean2) = {cov / var:.3f}  (0 if independent)", flush=True)
    print(f"   ratio within halves = {ratio(F[:, :K]):.3f}", flush=True)
    # which member positions share it? correlation between member i and j across runs
    D = F - F.mean(0)
    C = np.einsum("rict,rjct->ij", D, D) / np.sqrt(np.outer((D ** 2).sum((0, 2, 3)), (D ** 2).sum((0, 2, 3))))
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    print("   member-by-member correlation (16 x 16):\n", C, flush=True)


if __name__ == "__main__":
    main()
