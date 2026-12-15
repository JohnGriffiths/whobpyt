"""Bijective transforms between a parameter's value and an unconstrained space.

Optimizers and posterior approximations work on an unconstrained "raw"
vector ``u``. Each parameter maps ``u`` to its value ``x = f(u)`` through a
constraint, so a positive or bounded parameter can never leave its valid
range during fitting.

When a prior is defined on the value ``x``, the density of the raw value is
``p_u(u) = p_x(f(u)) * |df/du|``. :meth:`Constraint.log_abs_det_jacobian`
supplies the ``log |df/du|`` term, so MAP estimates, Laplace approximations
and variational posteriors computed in raw space are correct.
"""

from __future__ import annotations

import math

import torch
from torch.nn.functional import softplus


class Constraint:
    """Base class. Subclasses map raw ``u`` (any real) to a value ``x``."""

    def to_value(self, u: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def to_raw(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def log_abs_det_jacobian(self, u: torch.Tensor) -> torch.Tensor:
        """Elementwise ``log |d to_value(u) / du|``."""
        raise NotImplementedError

    def value_shape(self, raw_shape) -> torch.Size:
        """Shape of the value for a raw tensor of shape ``raw_shape`` (default: the same)."""
        return torch.Size(raw_shape)

    def spec(self) -> dict:
        """JSON-serialisable description, used by configs and summaries."""
        raise NotImplementedError

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v}" for k, v in self.spec().items() if k != "type")
        return f"{type(self).__name__}({args})"


class Real(Constraint):
    """No constraint: ``x = u + offset``.

    ``offset`` exists only to reproduce the legacy ``Parameter(lb=...)``
    without ``asLog``, where the value was ``lb + val``.
    """

    def __init__(self, offset: float = 0.0):
        self.offset = float(offset)

    def to_value(self, u):
        return u + self.offset if self.offset else u

    def to_raw(self, x):
        return x - self.offset if self.offset else x

    def log_abs_det_jacobian(self, u):
        return torch.zeros_like(u)

    def spec(self):
        return {"type": "real", "offset": self.offset} if self.offset else {"type": "real"}


class Positive(Constraint):
    """``x > lower``.

    Parameters
    ----------
    lower : float
        Lower bound.
    transform : {'exp', 'softplus'}
        ``'exp'`` gives ``x = lower + exp(u)``, which matches the legacy
        ``Parameter(asLog=True, lb=lower)`` exactly (raw = the legacy log
        value). ``'softplus'`` grows linearly for large ``u``, which is
        often better conditioned for gradient descent.
    """

    def __init__(self, lower: float = 0.0, transform: str = "exp"):
        if transform not in ("exp", "softplus"):
            raise ValueError("transform must be 'exp' or 'softplus'")
        self.lower = float(lower)
        self.transform = transform

    def to_value(self, u):
        if self.transform == "exp":
            return self.lower + torch.exp(u)
        return self.lower + softplus(u)

    def to_raw(self, x):
        y = x - self.lower
        if torch.any(y <= 0):
            raise ValueError(f"value must be > {self.lower} for a Positive constraint")
        if self.transform == "exp":
            return torch.log(y)
        return y + torch.log(-torch.expm1(-y))  # inverse softplus, stable

    def log_abs_det_jacobian(self, u):
        if self.transform == "exp":
            return u
        return -softplus(-u)  # log(sigmoid(u))

    def spec(self):
        return {"type": "positive", "lower": self.lower, "transform": self.transform}


class Interval(Constraint):
    """``lower < x < upper``, through a scaled logistic sigmoid."""

    def __init__(self, lower: float, upper: float):
        if not upper > lower:
            raise ValueError("upper must be greater than lower")
        self.lower, self.upper = float(lower), float(upper)

    def to_value(self, u):
        return self.lower + (self.upper - self.lower) * torch.sigmoid(u)

    def to_raw(self, x):
        p = (x - self.lower) / (self.upper - self.lower)
        if torch.any((p <= 0) | (p >= 1)):
            raise ValueError(f"value must lie in ({self.lower}, {self.upper})")
        return torch.log(p) - torch.log1p(-p)

    def log_abs_det_jacobian(self, u):
        return math.log(self.upper - self.lower) - softplus(-u) - softplus(u)

    def spec(self):
        return {"type": "interval", "lower": self.lower, "upper": self.upper}


def helmert_basis(n: int) -> torch.Tensor:
    """Orthonormal basis (n, n - 1) of the sum-to-zero subspace ``{x : sum(x) = 0}``.

    Columns ``k = 1..n-1``: ``(1, ..., 1, -k, 0, ..., 0) / sqrt(k (k + 1))``
    (the Helmert contrasts), in float64.
    """
    if n < 2:
        raise ValueError("a sum-to-zero basis needs n >= 2")
    H = torch.zeros(n, n - 1, dtype=torch.float64)
    for k in range(1, n):
        H[:k, k - 1] = 1.0
        H[k, k - 1] = -float(k)
        H[:, k - 1] /= math.sqrt(k * (k + 1))
    return H


class SumZero(Constraint):
    """Vector of ``n`` values that sum to zero, from ``n - 1`` free raw coordinates.

    ``x = H u`` with ``H`` (n, n - 1) an orthonormal basis of the sum-to-zero
    subspace (:func:`helmert_basis`); ``to_raw(x) = H^T x`` (which also
    projects out any mean of ``x``). Because ``H`` is orthonormal, the raw
    coordinates have the same scale as the values: ``u ~ N(0, s^2 I_{n-1})``
    is exactly the law of i.i.d. ``N(0, s^2)`` deviations centred to sum
    zero. Use it for log-deviations whose mean is not identifiable, such as
    regional deviations around a shared value or node gains of a connectome
    normalised to unit norm.

    The raw tensor has shape ``(..., n - 1)`` and the value ``(..., n)``.
    The map is an isometry onto the subspace, so ``log_abs_det_jacobian`` is
    zero. The natural prior is ``Normal(0, s)`` on the raw value
    (``Param(..., prior=Normal(0, s), prior_on='raw')``, or
    :meth:`whobpyt.core.Param.sum_zero`); ``Normal(0, s)`` on the value
    (``prior_on='value'``) gives the same density up to a constant and the
    same prior draws.

    Parameters
    ----------
    n : int
        Number of values (e.g. regions).
    """

    def __init__(self, n: int):
        self.n = int(n)
        self._H = helmert_basis(self.n)
        self._cache: dict = {}

    def basis(self, like: torch.Tensor) -> torch.Tensor:
        """The basis ``H`` (n, n - 1) on ``like``'s device and dtype."""
        key = (like.device, like.dtype)
        if key not in self._cache:
            self._cache[key] = self._H.to(device=like.device, dtype=like.dtype)
        return self._cache[key]

    def to_value(self, u):
        if u.shape[-1] != self.n - 1:
            raise ValueError(f"SumZero({self.n}) raw values need last dimension {self.n - 1}, "
                             f"got shape {tuple(u.shape)}")
        return u @ self.basis(u).T

    def to_raw(self, x):
        if x.shape[-1] != self.n:
            raise ValueError(f"SumZero({self.n}) values need last dimension {self.n}, "
                             f"got shape {tuple(x.shape)}")
        return x @ self.basis(x)

    def log_abs_det_jacobian(self, u):
        return torch.zeros_like(u)

    def value_shape(self, raw_shape):
        return torch.Size((*tuple(raw_shape)[:-1], self.n))

    def spec(self):
        return {"type": "sumzero", "n": self.n}


def constraint_from_spec(spec: dict | str | None) -> Constraint:
    """Build a constraint from :meth:`Constraint.spec` output (or a name)."""
    if spec is None:
        return Real()
    if isinstance(spec, str):
        spec = {"type": spec}
    spec = dict(spec)
    kind = spec.pop("type")
    return {"real": Real, "positive": Positive, "interval": Interval,
            "sumzero": SumZero}[kind](**spec)
