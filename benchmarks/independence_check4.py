"""Is the run-level dependence caused by torch's normal sampler?

Separate runs of K members as in independence_check.py, but torch.randn is
replaced (in this process only) by draws from numpy's PCG64 generator, or by
torch's sampler with one scalar call per element.
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from independence_check import K, R, _sim, ratio  # noqa: E402

_orig = torch.randn


def job(args):
    torch.set_num_threads(1)
    seed, mode = args
    if mode == "numpy":
        rng = np.random.default_rng(seed)

        def randn(*shape, generator=None, device=None, dtype=None, **kw):
            return torch.as_tensor(rng.standard_normal(shape), dtype=torch.float32)
        torch.randn = randn
    elif mode == "per_element":  # torch sampler, one element at a time
        def randn(*shape, generator=None, **kw):
            if len(shape) == 2:
                return torch.stack([torch.cat([_orig(1, generator=generator, **kw)
                                               for _ in range(shape[1])]) for _ in range(shape[0])])
            return _orig(*shape, generator=generator, **kw)
        torch.randn = randn
    try:
        return _sim(K, seed)
    finally:
        torch.randn = _orig


def main():
    for mode in ("numpy", "per_element", "torch"):
        with mp.get_context("spawn").Pool(24) as pool:
            A = np.stack(pool.map(job, [(900_000 + r, mode) for r in range(R)]))
        print(f"{mode:11s} ratio Var(ensemble mean) / (E[s^2]/K) = {ratio(A):.3f}", flush=True)


if __name__ == "__main__":
    main()
