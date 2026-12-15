"""Model parameters: values, constraints, priors, and whether they are fitted.

Two classes:

* :class:`Param` - one (scalar or array) parameter. Its unconstrained
  ``raw`` tensor is a :class:`torch.nn.Parameter` when fitted and a buffer
  when fixed, so it is registered with PyTorch (``model.parameters()``,
  ``state_dict()``, ``.to(device)`` all see it).
* :class:`ParameterSet` - a named collection of ``Param`` that turns raw
  tensors into the value dictionary a model consumes.

Batching convention
-------------------
Models never read parameters directly. They receive a dictionary of values
from :meth:`ParameterSet.values`, where every tensor has a leading batch
dimension ``B``: shape ``(B, *param.shape)``. Fixed parameters have
``B = 1`` and broadcast. This lets one simulation evaluate many parameter
sets at once (multi-start optimisation, posterior samples, sweeps).

Example
-------
>>> from whobpyt.core import Param, ParameterSet, Positive, LogNormal
>>> ps = ParameterSet(
...     a=Param(100.0, fit=True, prior=LogNormal(4.6, 0.2), constraint=Positive()),
...     B=22.0,                      # plain numbers become fixed Params
... )
>>> v = ps.values()                 # {'a': tensor([100.]), 'B': tensor([22.])}
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping

import numpy as np
import torch

from .constraints import Constraint, Real, constraint_from_spec
from .priors import Prior, prior_from_spec

Tensor = torch.Tensor


class Param(torch.nn.Module):
    """One model parameter.

    Parameters
    ----------
    value : float, array-like or Tensor
        Initial value (on the constrained scale). Its shape is the
        parameter's shape: ``()`` for a global parameter, ``(N,)`` for one
        value per region, ``(N, N)`` for connection weights, etc.
    fit : bool
        Whether the parameter is optimised / inferred.
    prior : Prior, optional
        Prior distribution. Used by MAP fitting, variational inference,
        Laplace approximation and simulation-based inference. A fitted
        parameter without a prior has an improper flat prior.
    constraint : Constraint, optional
        Maps the unconstrained raw value to the parameter value. Default
        :class:`~whobpyt.core.constraints.Real` (no constraint).
    prior_on : {'value', 'raw'}
        Whether ``prior`` is a density on the value (default; the Jacobian
        correction is applied automatically) or on the raw value (used to
        reproduce legacy priors that were defined on the log value).
    doc : str
        Short description, shown by :meth:`ParameterSet.summary`.
    """

    def __init__(self, value, *, fit: bool = False, prior: Prior | None = None,
                 constraint: Constraint | None = None, prior_on: str = "value",
                 doc: str = ""):
        super().__init__()
        if prior_on not in ("value", "raw"):
            raise ValueError("prior_on must be 'value' or 'raw'")
        self.constraint = constraint if constraint is not None else Real()
        self.fit = bool(fit)
        self.prior = prior
        self.prior_on = prior_on
        self.doc = doc
        raw = self.constraint.to_raw(torch.as_tensor(np.asarray(value), dtype=torch.float32).clone())
        if self.fit:
            self.raw = torch.nn.Parameter(raw)
        else:
            self.register_buffer("raw", raw)

    # -- values ----------------------------------------------------------
    @property
    def shape(self) -> torch.Size:
        """Shape of the raw tensor (what optimisers, posteriors and ``layout`` see).

        Equal to :attr:`value_shape` except for constraints that change the
        dimension (:class:`~whobpyt.core.constraints.SumZero`).
        """
        return self.raw.shape

    @property
    def value_shape(self) -> torch.Size:
        """Shape of the value (what models receive, after the batch dimension)."""
        return self.constraint.value_shape(self.raw.shape)

    def value(self, raw: Tensor | None = None) -> Tensor:
        """The constrained value (differentiable). ``raw`` defaults to ``self.raw``."""
        return self.constraint.to_value(self.raw if raw is None else raw)

    def forward(self) -> Tensor:
        return self.value()

    def numpy(self) -> np.ndarray:
        return self.value().detach().cpu().numpy()

    @torch.no_grad()
    def set_value(self, value) -> None:
        self.raw.copy_(self.constraint.to_raw(torch.as_tensor(value, dtype=self.raw.dtype,
                                                              device=self.raw.device)))

    @torch.no_grad()
    def set_raw(self, raw: Tensor) -> None:
        self.raw.copy_(raw.reshape(self.shape))

    # -- priors ----------------------------------------------------------
    def log_prior(self, raw: Tensor | None = None) -> Tensor:
        """Log prior density of the raw value(s), summed over the parameter's own dims.

        ``raw`` may carry leading batch dims; the result has those dims.
        Includes ``log|d value / d raw|`` when the prior is on the value.
        """
        raw = self.raw if raw is None else raw
        n_own = len(self.shape)
        batch_shape = raw.shape[: raw.dim() - n_own]
        if self.prior is None:
            return raw.new_zeros(batch_shape)
        if self.prior_on == "raw":
            return self._sum_own(self.prior.log_prob(raw), raw.shape, batch_shape, n_own)
        value = self.value(raw)
        # value and raw shapes differ for dimension-changing constraints (SumZero): sum separately
        return (self._sum_own(self.prior.log_prob(value), value.shape, batch_shape, n_own)
                + self._sum_own(self.constraint.log_abs_det_jacobian(raw), raw.shape,
                                batch_shape, n_own))

    @staticmethod
    def _sum_own(lp, shape, batch_shape, n_own):
        lp = lp.expand(shape)
        return lp.reshape(*batch_shape, -1).sum(-1) if n_own else lp

    @torch.no_grad()
    def sample_raw(self, n: int) -> Tensor:
        """Draw ``n`` raw values from the prior, shape ``(n, *shape)``."""
        if self.prior is None:
            raise ValueError("cannot sample a parameter without a prior")
        shape = self.shape if self.prior_on == "raw" else self.value_shape
        s = self.prior.sample((n, *shape)) if self.prior.sample(()).dim() == 0 \
            else self.prior.sample((n,)).expand(n, *shape)
        s = s.to(self.raw.device)
        return s if self.prior_on == "raw" else self.constraint.to_raw(s)

    @classmethod
    def sum_zero(cls, n: int, sd: float, *, fit: bool = True, value=None,
                 doc: str = "") -> "Param":
        """A length-``n`` log-deviation that sums to zero, with an i.i.d. prior.

        Value ``(n,)`` = ``H u`` with raw ``u`` ``(n - 1,)`` and prior
        ``u ~ N(0, sd^2 I)`` (:class:`~whobpyt.core.constraints.SumZero`),
        i.e. ``N(0, sd^2)`` deviations per element centred to sum zero.
        Inference (NPE, Laplace, VI) then works on the ``n - 1`` identifiable
        coordinates. ``value`` (default zeros) is projected to sum zero.
        """
        from .constraints import SumZero
        from .priors import Normal
        v = np.zeros(n) if value is None else value
        return cls(v, fit=fit, prior=Normal(0.0, sd), constraint=SumZero(n), prior_on="raw",
                   doc=doc)

    # -- description -----------------------------------------------------
    def spec(self) -> dict:
        v = self.numpy()
        return {"value": v.tolist(), "fit": self.fit,
                "prior": None if self.prior is None else self.prior.spec(),
                "constraint": self.constraint.spec(), "prior_on": self.prior_on}

    @classmethod
    def from_spec(cls, spec) -> "Param":
        """Build from a number, a list, or a dict like :meth:`spec` returns."""
        if not isinstance(spec, Mapping):
            return cls(spec)
        return cls(spec["value"], fit=spec.get("fit", False),
                   prior=prior_from_spec(spec.get("prior")),
                   constraint=constraint_from_spec(spec.get("constraint")),
                   prior_on=spec.get("prior_on", "value"), doc=spec.get("doc", ""))

    def extra_repr(self) -> str:
        v = self.numpy()
        val = f"{v.item():.4g}" if v.size == 1 else f"shape={tuple(v.shape)}"
        return f"{val}, fit={self.fit}, constraint={self.constraint!r}"


def as_param(x) -> Param:
    return x if isinstance(x, Param) else Param.from_spec(x)


class ParameterSet(torch.nn.Module):
    """A named collection of :class:`Param`.

    Parameters are accessible as attributes (``ps.a``) and by key
    (``ps['a']``). Non-``Param`` values are converted with
    :meth:`Param.from_spec` (so plain numbers become fixed parameters).
    """

    def __init__(self, params: Mapping | None = None, **kwargs):
        super().__init__()
        self._names: list[str] = []
        for name, p in {**(params or {}), **kwargs}.items():
            self.add(name, p)

    # -- container protocol ----------------------------------------------
    def add(self, name: str, p) -> None:
        """Add or replace parameter ``name``."""
        if name in dir(torch.nn.Module):
            raise ValueError(f"'{name}' clashes with a torch.nn.Module attribute")
        self.add_module(name, as_param(p))
        if name not in self._names:
            self._names.append(name)

    def __getitem__(self, name: str) -> Param:
        return self._modules[name]

    def __contains__(self, name: str) -> bool:
        return name in self._names

    def __iter__(self):
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def items(self):
        return [(n, self[n]) for n in self._names]

    @property
    def names(self) -> list[str]:
        return list(self._names)

    @property
    def fitted_names(self) -> list[str]:
        return [n for n in self._names if self[n].fit]

    @property
    def device(self) -> torch.device:
        return next(iter(self.buffers()), next(iter(self.parameters()), torch.empty(0))).device

    # -- values ----------------------------------------------------------
    def raw(self, names: Iterable[str] | None = None) -> dict[str, Tensor]:
        """Current raw tensors (unbatched) for ``names`` (default: fitted)."""
        names = self.fitted_names if names is None else names
        return {n: self[n].raw for n in names}

    def values(self, raw: Mapping[str, Tensor] | None = None) -> dict[str, Tensor]:
        """Value dictionary for a model, every entry shaped ``(B, *shape)``.

        Parameters
        ----------
        raw : dict of Tensor, optional
            Batched raw values ``(B, *shape)`` overriding the stored ones
            for some parameters (this is how fitters and samplers drive the
            model). Parameters not in ``raw`` use their stored value with
            ``B = 1``.
        """
        raw = raw or {}
        out = {}
        for n in self._names:
            p = self[n]
            out[n] = p.value(raw[n]) if n in raw else p.value().unsqueeze(0)
        return out

    def log_prior(self, raw: Mapping[str, Tensor] | None = None) -> Tensor:
        """Total log prior of batched raw values, shape ``(B,)``.

        With ``raw=None`` uses the stored fitted values (``B = 1``).
        """
        if raw is None:
            raw = {n: r.unsqueeze(0) for n, r in self.raw().items()}
        terms = [self[n].log_prior(r) for n, r in raw.items()]
        return torch.stack(terms).sum(0) if terms else torch.zeros(1, device=self.device)

    def sample_prior_raw(self, n: int, names: Iterable[str] | None = None) -> dict[str, Tensor]:
        names = self.fitted_names if names is None else names
        return {k: self[k].sample_raw(n) for k in names}

    @torch.no_grad()
    def set_raw(self, raw: Mapping[str, Tensor]) -> None:
        """Write unbatched raw values back into the stored parameters."""
        for n, r in raw.items():
            self[n].set_raw(r)

    # -- flattening (Laplace, VI, SBI work on a flat vector) ---------------
    def layout(self, names: Iterable[str] | None = None) -> list[tuple[str, torch.Size]]:
        names = self.fitted_names if names is None else list(names)
        return [(n, self[n].shape) for n in names]

    @staticmethod
    def flatten(raw: Mapping[str, Tensor], layout) -> Tensor:
        """``{name: (B, *shape)}`` -> ``(B, D)``."""
        return torch.cat([raw[n].reshape(raw[n].shape[0], -1) for n, _ in layout], dim=-1)

    @staticmethod
    def unflatten(flat: Tensor, layout) -> dict[str, Tensor]:
        """``(B, D)`` -> ``{name: (B, *shape)}``."""
        out, i = {}, 0
        for n, shape in layout:
            k = math.prod(shape)
            out[n] = flat[:, i:i + k].reshape(flat.shape[0], *shape)
            i += k
        return out

    # -- description -----------------------------------------------------
    def summary(self) -> list[dict]:
        """One row per parameter (JSON-friendly; wrap in a DataFrame to view)."""
        rows = []
        for n, p in self.items():
            v = p.numpy()
            rows.append({"name": n, "shape": list(v.shape),
                         "value": float(v) if v.size == 1 else float(v.mean()),
                         "value_is_mean": v.size > 1, "fit": p.fit,
                         "prior": None if p.prior is None else p.prior.spec(),
                         "constraint": p.constraint.spec(), "doc": p.doc})
        return rows

    def spec(self) -> dict:
        return {n: p.spec() for n, p in self.items()}

    @classmethod
    def from_spec(cls, spec: Mapping) -> "ParameterSet":
        return cls({n: Param.from_spec(s) for n, s in spec.items()})

    def extra_repr(self) -> str:
        return f"fitted={self.fitted_names}"
