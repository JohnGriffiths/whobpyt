"""Diagnostic: how white is the whitened model noise?

At the true parameters of a recovery problem, fit NoiseWhitener on 64 trials
(at the truth, or at the prior mean as the benchmark does) and apply it to
256 held-out trials' deviations from the mean. Reports variance per 100-sample
block, autocorrelation, and the variance of 50-sample block sums relative to
white noise (1 = no long-range dependence).
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))


def main(cond="small_highnoise", seed=0):
    import recovery as R
    from whobpyt.inference import NoiseWhitener
    from whobpyt.models import JansenRit
    from whobpyt.simulate import Simulator, stimuli
    torch.set_num_threads(24)
    prob = R.make_problem(cond, seed)
    c, net = prob["cond"], prob["net"]

    def model(v):
        return JansenRit(net["sc"], net["dist"], net["lead_field"],
                         params={**R.fixed_params(c, c["n_nodes"]), **v})
    m = model(prob["true"])
    stim = stimuli.pulse(m, R.T, R.ONSET, R.PULSE, R.AMP)
    test = Simulator(m, window=200).run(n_samples=R.T, stimulus=stim, warmup=R.SETTLE, seed=5,
                                        batch=256)["eeg"]
    dev = torch.as_tensor(test - test.mean(0), dtype=torch.float32)
    for where, v in [("truth", prob["true"]), ("prior mean", R.prior_mean(prob))]:
        for order in (10, 30, 60):
            W = NoiseWhitener.from_model(model(v), R.T, stimulus=stim, n_trials=64,
                                         warmup=R.SETTLE, seed=77, order=order)
            z = W(dev).numpy()                              # (256, R, T-p)
            var_blocks = [z[..., i:i + 100].var() for i in range(0, z.shape[-1] - 99, 100)]
            ac = [float((z[..., k:] * z[..., :-k]).mean() / z.var()) for k in (1, 2, 5, 10, 25)]
            T2 = z.shape[-1] // 50 * 50
            sums = z[..., :T2].reshape(*z.shape[:-1], -1, 50).sum(-1)
            lrd = sums.var() / (50 * z.var())
            print(f"[{cond} whitener at {where:10s} AR({order:2d})] var by block "
                  f"{np.round(var_blocks, 2)}  acf(1,2,5,10,25) {np.round(ac, 3)}  "
                  f"var(50-sums)/white {lrd:.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
