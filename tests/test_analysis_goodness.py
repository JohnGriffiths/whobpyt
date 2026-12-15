import pytest
import numpy as np
import torch

from whobpyt.analysis import evoked_fit_statistics
from whobpyt.inference import NoiseWhitener


def test_perfect_and_null_fit():
    g = torch.Generator().manual_seed(0)
    y = torch.randn(5, 80, generator=g)
    s = evoked_fit_statistics(y[None].repeat(3, 1, 1), y)
    assert s["r"] == pytest.approx(1) and s["R2"] == pytest.approx(1) and s["scale"] == pytest.approx(1)
    s = evoked_fit_statistics(torch.zeros(2, 5, 80) + 1e-9 * torch.randn(2, 5, 80, generator=g), y)
    assert abs(s["R2"]) < 1e-6


def test_whitened_r2_is_debiased_for_model_noise():
    # the model's mean equals the target; its trials carry noise. The naive
    # whitened R2 would be < 1 by about 1/K; the debiased one is ~1.
    g = torch.Generator().manual_seed(1)
    trials = torch.randn(400, 4, 300, generator=g)
    W = NoiseWhitener.from_trials(trials, order=3)
    y = 3 * torch.sin(torch.linspace(0, 12, 300)).repeat(4, 1)
    K = 16
    sim = y + torch.randn(K, 4, 300, generator=g)
    s = evoked_fit_statistics(sim, y, whitener=W, samples=slice(50, None))
    assert s["R2_whitened"] == pytest.approx(1, abs=0.02)
    assert s["R2"] > 0.8

