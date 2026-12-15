"""Bridges between the legacy API (``whobpyt.datatypes``, ``whobpyt.run``)
and the current one (``whobpyt.core``, ``whobpyt.models``, ``whobpyt.simulate``,
``whobpyt.inference``).

The legacy modules are unchanged and still importable. These helpers let a
legacy script move over one piece at a time.
"""

from __future__ import annotations

import numpy as np
import torch

from .core import Normal, Param, Positive, Real


def param_from_legacy(p) -> Param:
    """Convert a legacy ``whobpyt.datatypes.Parameter`` to a :class:`Param`.

    The raw value is identical: ``asLog=True`` maps to
    ``Positive(lower=lb, transform='exp')`` and otherwise to
    ``Real(offset=lb)``. A legacy prior (on the raw value) becomes a
    ``Normal`` prior with ``prior_on='raw'``.
    """
    raw = p.val.detach().cpu().numpy().astype(float)
    lb = float(p.lb)
    if p.asLog:
        constraint, value = Positive(lb, "exp"), lb + np.exp(raw)
    else:
        constraint, value = Real(offset=lb), lb + raw
    prior = None
    if getattr(p, "fit_hyper", False) and hasattr(p, "prior_mean"):
        mean = p.prior_mean.detach().cpu().numpy()
        std = 1.0 / np.sqrt(p.prior_precision.detach().cpu().numpy())
        prior = Normal(mean, std)
    return Param(value, fit=bool(p.fit_par), prior=prior, constraint=constraint, prior_on="raw")


def stimulus_from_legacy(u) -> torch.Tensor:
    """Legacy stimulus ``(N, steps_per_TR, T)`` -> current ``(1, N, T, steps)``."""
    u = torch.as_tensor(np.asarray(u), dtype=torch.float32)
    return u.permute(0, 2, 1).unsqueeze(0).contiguous()
