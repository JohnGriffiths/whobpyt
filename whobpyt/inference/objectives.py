"""Data-fit terms (objectives).

An objective compares one window of simulated output with data and returns
one value **per batch member**, shape ``(B,)``. Fitters add the
negative log prior and minimise the sum.

``is_likelihood`` says whether the value is a proper negative
log-likelihood. Only then are posteriors (Laplace, variational) and their
uncertainties meaningful; the legacy losses (RMSE, -log(0.5 + 0.5 r)) are
fine for point estimation but are not likelihoods.

Objectives may hold their own parameters (e.g. a learnable noise level).
These are :class:`~whobpyt.core.Param` objects in ``self.params`` and are
fitted as point estimates alongside the model.

Custom objectives: subclass :class:`Objective` and implement
``forward(sim, target) -> (B,)``.

Noise ensembles
---------------
When a fitter simulates K noise realisations per parameter set
(``n_noise=K``), it calls :meth:`Objective.forward_ensemble` with outputs
shaped ``(B, K, C, T)``. The default compares the ensemble mean with the
target. Squared-error objectives override it to remove the bias that the
simulation's own noise adds: ``E[(mean - y)^2] = (mu - y)^2 + Var/K``, so
they subtract the unbiased estimate ``s^2 / K``. Without this, fits of noisy
models to trial-averaged data drift toward parameters that suppress noise.
"""

from __future__ import annotations

import math

import torch

from ..analysis import fc, fc_similarity, lower_triangle, psd
from ..core import HalfNormal, Param, ParameterSet, Positive

Tensor = torch.Tensor


class Objective(torch.nn.Module):
    """Base class.

    Parameters
    ----------
    key : str
        Which model output/state to compare (e.g. ``'eeg'``). ``None``
        means the model's first output.
    """

    is_likelihood = False

    def __init__(self, key: str | None = None):
        super().__init__()
        self.key = key
        self.params = ParameterSet()
        self.t0 = None

    def set_window(self, start: int | None) -> None:
        """Called by fitters before each window: absolute index of its first sample.

        Only objectives with time-dependent parts (e.g. a whitener with a
        time-varying noise scale) use it.
        """
        self.t0 = start

    def sim(self, outputs: dict[str, Tensor]) -> Tensor:
        return outputs[self.key] if self.key is not None else next(iter(outputs.values()))

    def bind(self, model) -> "Objective":
        """Called by fitters: fill in defaults that depend on the model."""
        if self.key is None:
            self.key = model.output_names[0]
        return self

    def forward(self, outputs: dict[str, Tensor], target: Tensor) -> Tensor:
        raise NotImplementedError

    #: whether :meth:`residual` is implemented (enables Gauss-Newton curvature)
    has_residual = False

    def residual(self, sim: Tensor, target: Tensor) -> Tensor:
        """Residual ``r`` (B, M) with loss ``0.5 * |r|^2 + terms flat in sim``.

        ``sim`` (B, C, T) is the (ensemble-mean) simulated signal. Only
        objectives with ``has_residual = True`` implement it; :func:`laplace`
        then uses the Gauss-Newton (Fisher) curvature ``J^T J``.
        """
        raise NotImplementedError

    def forward_ensemble(self, outputs: dict[str, Tensor], target: Tensor) -> Tensor:
        """Loss for an ensemble ``{name: (B, K, C, T)}``; default: loss of the ensemble mean."""
        return self.forward({k: v.mean(1) for k, v in outputs.items()}, target)

    @staticmethod
    def _sq_err_debiased(ens: Tensor, target: Tensor) -> Tensor:
        """Unbiased estimate of ``(mu - y)^2`` per element from an ensemble (B, K, ...)."""
        K = ens.shape[1]
        m = ens.mean(1)
        sq = (m - target) ** 2
        if K > 1:
            sq = sq - ens.var(1, unbiased=True) / K
        return sq

    def __add__(self, other):
        return Composite([(1.0, self), (1.0, other)])

    def __rmul__(self, w: float):
        return Composite([(float(w), self)])


class Composite(Objective):
    """Weighted sum of objectives: ``0.5 * TimeSeriesRMSE() + FCCorrelation()``."""

    def __init__(self, terms):
        super().__init__(None)
        self.weights = [w for w, _ in terms]
        self.terms = torch.nn.ModuleList([o for _, o in terms])
        self.is_likelihood = all(o.is_likelihood for o in self.terms)
        for i, o in enumerate(self.terms):
            for n, p in o.params.items():
                self.params.add(f"t{i}_{n}", p)

    def bind(self, model):
        for o in self.terms:
            o.bind(model)
        return self

    def forward(self, outputs, target):
        return sum(w * o(outputs, target) for w, o in zip(self.weights, self.terms))

    def set_window(self, start):
        super().set_window(start)
        for o in self.terms:
            o.set_window(start)

    def forward_ensemble(self, outputs, target):
        return sum(w * o.forward_ensemble(outputs, target) for w, o in zip(self.weights, self.terms))

    def __add__(self, other):
        extra = list(zip(other.weights, other.terms)) if isinstance(other, Composite) else [(1.0, other)]
        return Composite(list(zip(self.weights, self.terms)) + extra)

    def __rmul__(self, w):
        return Composite([(w * wi, o) for wi, o in zip(self.weights, self.terms)])


class TimeSeriesRMSE(Objective):
    """Root-mean-square error between time series (the legacy ``CostsTS``).

    ``debias`` (default True) applies the ensemble bias correction (see the
    module docstring) when the fitter uses ``n_noise > 1``.
    """

    def __init__(self, key=None, debias: bool = True):
        super().__init__(key)
        self.debias = debias

    def forward(self, outputs, target):
        d = self.sim(outputs) - target
        return torch.sqrt((d ** 2).flatten(1).mean(-1))

    def forward_ensemble(self, outputs, target):
        if not self.debias:
            return super().forward_ensemble(outputs, target)
        sq = self._sq_err_debiased(self.sim(outputs), target)
        return torch.sqrt(sq.flatten(1).mean(-1).clamp_min(1e-12))


class GaussianTimeSeries(Objective):
    """Gaussian observation-noise likelihood for time series.

    ``data = sim + eps``, ``eps ~ N(0, sigma^2)`` i.i.d. Returns the
    negative log-likelihood summed over channels and samples. ``sigma`` is a
    learnable :class:`Param` (point estimate) unless ``fit_sigma=False``.

    ``whiten`` (a :class:`~whobpyt.inference.noise.NoiseWhitener`) applies
    the i.i.d. model to whitened residuals instead, i.e. a Gaussian with the
    temporal and spatial noise correlations of the noise reference. Use it
    whenever posterior widths matter: without it, correlated residuals are
    counted as independent and posteriors are much too narrow.
    """

    is_likelihood = True

    def __init__(self, key=None, sigma: float = 1.0, fit_sigma: bool = True,
                 sigma_prior=None, debias: bool = True, whiten=None):
        super().__init__(key)
        self.debias = debias
        self.whiten = whiten
        self.params.add("sigma", Param(sigma, fit=fit_sigma, constraint=Positive(),
                                       prior=sigma_prior if sigma_prior is not None
                                       else (HalfNormal(10 * sigma) if fit_sigma else None),
                                       doc="observation noise s.d."))

    def _w(self, x):
        return x if self.whiten is None else self.whiten(x, self.t0)

    def forward(self, outputs, target):
        sigma = self.params["sigma"].value()
        d = self._w(self.sim(outputs) - target).flatten(1)
        return self._nll((d ** 2).sum(-1), d.shape[-1], sigma)

    @staticmethod
    def _nll(sum_sq, n, sigma):
        return 0.5 * sum_sq / sigma ** 2 + n * torch.log(sigma) + 0.5 * n * math.log(2 * math.pi)

    has_residual = True

    def residual(self, sim, target):
        """Whitened residual over sigma, (B, C*T'): the loss is ``0.5 * |r|^2`` + const."""
        return (self._w(sim - target) / self.params["sigma"].value()).flatten(1)

    def forward_ensemble(self, outputs, target):
        if not self.debias:
            return super().forward_ensemble(outputs, target)
        sigma = self.params["sigma"].value()
        sq = self._sq_err_debiased(self._w(self.sim(outputs)), self._w(target)).flatten(1)
        return self._nll(sq.sum(-1), sq.shape[-1], sigma)


class FCCorrelation(Objective):
    """``-log(0.5 + 0.5 r)``, r = correlation of simulated and empirical FC (legacy ``CostsFC``).

    If ``target_fc`` is given (``(C, C)``), it is used instead of the FC of
    each data window (legacy ``CostsFixedFC``).
    """

    def __init__(self, key=None, target_fc=None):
        super().__init__(key)
        self.register_buffer("target_fc", None if target_fc is None
                             else torch.as_tensor(target_fc, dtype=torch.float32))

    def forward(self, outputs, target):
        emp = self.target_fc if self.target_fc is not None else fc(target)
        r = fc_similarity(fc(self.sim(outputs)), emp)
        return -torch.log(0.5 + 0.5 * r)


class FCGaussian(Objective):
    """Gaussian likelihood on Fisher-z transformed FC entries.

    ``atanh(FC_emp) ~ N(atanh(FC_sim), sigma^2)`` for each lower-triangle
    entry. A rough but proper likelihood for FC; ``sigma`` is learnable.
    """

    is_likelihood = True

    def __init__(self, key=None, target_fc=None, sigma: float = 0.3, fit_sigma: bool = True):
        super().__init__(key)
        self.register_buffer("target_fc", None if target_fc is None
                             else torch.as_tensor(target_fc, dtype=torch.float32))
        self.params.add("sigma", Param(sigma, fit=fit_sigma, constraint=Positive(),
                                       prior=HalfNormal(1.0) if fit_sigma else None))

    def forward(self, outputs, target):
        emp = self.target_fc if self.target_fc is not None else fc(target)
        clamp = 1 - 1e-4
        zs = torch.atanh(lower_triangle(fc(self.sim(outputs))).clamp(-clamp, clamp))
        ze = torch.atanh(lower_triangle(emp).clamp(-clamp, clamp))
        sigma = self.params["sigma"].value()
        n = zs.shape[-1]
        return (0.5 * ((zs - ze) ** 2).sum(-1) / sigma ** 2 + n * torch.log(sigma)
                + 0.5 * n * math.log(2 * math.pi))


class PSDLogMSE(Objective):
    """Mean squared difference of log power spectra (shape of the spectrum).

    Parameters
    ----------
    fs : float
        Sampling rate (Hz).
    fmin, fmax : float
        Frequency band compared.
    nperseg : int, optional
        Welch segment length (default: whole window).
    """

    def __init__(self, key=None, fs: float = 1000.0, fmin: float = 1.0, fmax: float = 45.0,
                 nperseg: int | None = None, eps: float = 1e-10):
        super().__init__(key)
        self.fs, self.fmin, self.fmax, self.nperseg, self.eps = fs, fmin, fmax, nperseg, eps

    def forward(self, outputs, target):
        x = self.sim(outputs)
        kw = dict(fs=self.fs, nperseg=self.nperseg or x.shape[-1], fmin=self.fmin, fmax=self.fmax)
        _, ps = psd(x, **kw)
        _, pe = psd(target, **kw)
        return ((torch.log(ps + self.eps) - torch.log(pe + self.eps)) ** 2).flatten(1).mean(-1)
