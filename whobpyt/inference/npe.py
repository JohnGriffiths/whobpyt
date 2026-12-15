"""Neural posterior estimation (NPE) without external dependencies.

Simulate a bank of (parameters, summary features) pairs from the prior,
train a conditional normalizing flow ``q(theta | features)`` on it by
maximum likelihood, then read off the posterior of any data set by
sampling the flow. Training is done once ("amortised"); each new subject
then takes milliseconds. Because the simulations include the model's noise,
NPE treats stochastic dynamics properly. It needs informative summary
features (e.g. :func:`whobpyt.analysis.bold_summaries` for resting fMRI)
and a moderate number of parameters (tens; benchmarked up to 67 with the
default flow). For hundreds of parameters and features (e.g. 200 regions
with per-region parameters) use the regularised architecture
:data:`ARCH_REGULARISED` with weight decay and the plateau schedule; the
default flow overfits there.

A single subject's NPE posterior can be refined on that subject's data with
:mod:`whobpyt.inference.synthetic_likelihood` (ADVI with a Gaussian
synthetic likelihood, optionally with per-edge connection weights).

The flow works on the *raw* (unconstrained) values of the chosen
parameters, standardised, so posteriors respect constraints such as
``Interval`` priors.

Nuisance variables (e.g. an unknown subject connectome around a template)
are marginalised by drawing them per simulation with ``nuisance`` and
leaving them out of ``names``.

Ported from the Bayesian RWW prototypes (``bayes_rww`` in the whobpyt_rww_add development tree):
RealNVP-style affine couplings with complementary random masks, conditioned
on an MLP embedding of the standardised features.

Example
-------
>>> theta, x = simulate_bank(model, ["g", "g_EE"], summary, 20000, n_samples=1200,
...                          warmup=100, seed=0)                       # doctest: +SKIP
>>> est = train_flow(theta, x)                                          # doctest: +SKIP
>>> post = est.posterior(model.params, ["g", "g_EE"], summary(observed))  # doctest: +SKIP
"""

from __future__ import annotations

import math
import time
from typing import Callable

import torch

from ..core import ParameterSet
from ..simulate import Simulator
from .posterior import SamplePosterior

Tensor = torch.Tensor


#: Regularised architecture for many parameters and features (``ConditionalFlow`` keywords).
#: Variant "C" of the 200-region Bayesian RWW prototype: 12 couplings with hidden
#: width 256, a 128-wide feature embedding through two 512-wide layers, dropout
#: 0.1, and no final elementwise layer. Train it with weight decay and the
#: plateau schedule::
#:
#:     train_flow(theta, x, **ARCH_REGULARISED, weight_decay=1e-4, lr_plateau=True,
#:                patience=30)
#:
#: Use it with hundreds of parameters / features (e.g. 200 regions with node
#: gains: 201 parameters, 1412 features), where the default flow overfits
#: (prototype: validation NLL rose from 269 to 656 after epoch 25). There it
#: gave the lowest validation NLL (255 vs 269) and better-calibrated global
#: parameters on real connectomes. For a few parameters keep the default.
ARCH_REGULARISED = dict(n_layers=12, hidden=256, embed_dim=128, embed_widths=(512, 512),
                        dropout=0.1, final_affine=False)


def _mlp(i, o, widths, dropout=0.0):
    """MLP ``i -> widths... -> o`` with GELU; Dropout after each hidden layer only if
    ``dropout > 0`` (so dropout-free networks keep their state-dict layer indices)."""
    layers, w0 = [], i
    for w in widths:
        layers += [torch.nn.Linear(w0, w), torch.nn.GELU()]
        if dropout > 0:
            layers.append(torch.nn.Dropout(dropout))
        w0 = w
    return torch.nn.Sequential(*layers, torch.nn.Linear(w0, o))


class _Coupling(torch.nn.Module):
    """Affine coupling: dimensions with mask 0 are scaled and shifted given the others.

    With an all-zero mask it is a conditional elementwise affine map (used
    as the final layer, and the only kind that acts when ``d == 1``).
    """

    def __init__(self, d, c, mask, hidden, dropout=0.0):
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = _mlp(d + c, 2 * d, (hidden, hidden), dropout)
        torch.nn.init.zeros_(self.net[-1].weight)  # start at the identity
        torch.nn.init.zeros_(self.net[-1].bias)

    def _st(self, x, e):
        s, t = self.net(torch.cat([x * self.mask, e], -1)).chunk(2, -1)
        s = 2.0 * torch.tanh(s / 2.0) * (1 - self.mask)
        return s, t * (1 - self.mask)

    def forward(self, x, e):  # data -> base
        s, t = self._st(x, e)
        return (x - t) * torch.exp(-s), -s.sum(-1)

    def inverse(self, z, e):  # base -> data
        s, t = self._st(z, e)
        return z * torch.exp(s) + t


class ConditionalFlow(torch.nn.Module):
    """Conditional density ``q(u | f)`` on R^d given features f (F,).

    Parameters
    ----------
    d, n_features : int
    n_layers : int
        Coupling layers (alternating complementary random masks), plus one
        final conditional elementwise affine layer if ``final_affine``.
    embed_dim, hidden : int
        Feature embedding width; hidden width of each coupling network
        (two hidden layers).
    embed_widths : tuple of int
        Hidden widths of the feature-embedding MLP
        ``n_features -> embed_widths... -> embed_dim``.
    dropout : float
        Dropout after every hidden layer (embedding and couplings); 0 adds
        no Dropout modules (state dicts of older flows still load).
    final_affine : bool
        Append the conditional elementwise affine layer. Always added when
        ``d == 1`` (couplings cannot act on one dimension).
    seed : int
        Seed of the random masks.

    The architecture is kept in ``self.arch`` (saved with
    :meth:`NPEEstimator.save`). See also :data:`ARCH_REGULARISED`.
    """

    def __init__(self, d: int, n_features: int, *, n_layers: int = 8, embed_dim: int = 128,
                 hidden: int = 256, embed_widths=(256,), dropout: float = 0.0,
                 final_affine: bool = True, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.d = d
        self.arch = dict(n_layers=int(n_layers), embed_dim=int(embed_dim), hidden=int(hidden),
                         embed_widths=tuple(int(w) for w in embed_widths),
                         dropout=float(dropout), final_affine=bool(final_affine))
        self.embed = torch.nn.Sequential(*_mlp(n_features, embed_dim, tuple(embed_widths), dropout),
                                         torch.nn.GELU())
        layers, mask = [], None
        for k in range(n_layers if d > 1 else 0):
            if k % 2 == 0:
                mask = torch.zeros(d)
                mask[torch.randperm(d, generator=g)[:d // 2]] = 1
            else:
                mask = 1 - mask
            layers.append(_Coupling(d, embed_dim, mask, hidden, dropout))
        if final_affine or not layers:
            layers.append(_Coupling(d, embed_dim, torch.zeros(d), hidden, dropout))
        self.layers = torch.nn.ModuleList(layers)

    def log_prob(self, u: Tensor, f: Tensor) -> Tensor:
        """``log q(u | f)`` for u (B, d), f (B, F) -> (B,)."""
        e = self.embed(f)
        ld = 0.0
        for layer in self.layers:
            u, l = layer(u, e)
            ld = ld + l
        return -0.5 * (u ** 2).sum(-1) - 0.5 * self.d * math.log(2 * math.pi) + ld

    @torch.no_grad()
    def sample(self, f: Tensor, n: int, generator: torch.Generator | None = None) -> Tensor:
        """n draws (n, d) given one feature vector f (F,) or (1, F)."""
        e = self.embed(f.reshape(1, -1)).expand(n, -1)
        z = torch.randn(n, self.d, generator=generator,
                        device=e.device if generator is None else generator.device).to(e.device)
        for layer in reversed(self.layers):
            z = layer.inverse(z, e)
        return z


class NPEEstimator(torch.nn.Module):
    """Trained flow(s) plus the standardisation of parameters and features.

    With several flows (``train_flow(n_ensemble=k)``), draws are split
    equally among them (an equal-weight mixture).
    """

    def __init__(self, flows, u_mean, u_std, f_mean, f_std, info=None):
        super().__init__()
        self.flows = torch.nn.ModuleList(flows)
        for k, v in dict(u_mean=u_mean, u_std=u_std, f_mean=f_mean, f_std=f_std).items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))
        self.info = info or {}
        self.extra: dict = {}

    def _f(self, features):
        f = torch.as_tensor(features, dtype=torch.float32, device=self.f_mean.device)
        return (f - self.f_mean) / self.f_std

    @torch.no_grad()
    def sample(self, features, n: int, seed: int = 0) -> Tensor:
        """n raw-parameter draws (n, d) for one data set's features (F,)."""
        gen = torch.Generator(device=self.f_mean.device).manual_seed(seed)
        f = self._f(features).reshape(1, -1)
        k = len(self.flows)
        sizes = [n // k + (i < n % k) for i in range(k)]
        z = torch.cat([fl.eval().sample(f, s, gen) for fl, s in zip(self.flows, sizes) if s], 0)
        return z * self.u_std + self.u_mean

    @torch.no_grad()
    def log_prob(self, theta, features) -> Tensor:
        """Mixture log-density of raw theta (B, d) given features (B, F)."""
        u = (torch.as_tensor(theta, dtype=torch.float32, device=self.u_mean.device)
             - self.u_mean) / self.u_std
        f = self._f(features)
        lp = torch.stack([fl.eval().log_prob(u, f) for fl in self.flows])
        return torch.logsumexp(lp, 0) - math.log(len(self.flows)) - torch.log(self.u_std).sum()

    def posterior(self, params: ParameterSet, names, features, n: int = 4000,
                  seed: int = 0) -> SamplePosterior:
        """Posterior of one data set as a :class:`SamplePosterior` over ``names``."""
        layout = params.layout(list(names))
        return SamplePosterior(params, layout, self.sample(features, n, seed).to(params.device),
                               info={"method": "npe", **self.info})

    _RESERVED = ("state", "d", "n_features", "n_flows", "flow_kwargs", "arch", "info")

    def save(self, path, **extra):
        """Save to ``path`` (``torch.save``).

        The flows' architecture is stored, so :meth:`load` rebuilds them.
        Extra keyword entries (e.g. the summary configuration, parameter
        names) are stored alongside; :meth:`load` returns them in
        ``est.extra`` and :meth:`load_extra` reads them alone.
        """
        bad = set(extra) & set(self._RESERVED)
        if bad:
            raise ValueError(f"reserved checkpoint keys: {sorted(bad)}")
        arch = getattr(self.flows[0], "arch", None) or self.info.get("flow_kwargs", {})
        state = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        torch.save({"state": state, "d": int(self.u_mean.numel()),
                    "n_features": int(self.f_mean.numel()), "n_flows": len(self.flows),
                    "arch": dict(arch), "flow_kwargs": self.info.get("flow_kwargs", {}),
                    "info": self.info, **extra}, path)

    @classmethod
    def load(cls, path, map_location="cpu") -> "NPEEstimator":
        """Load a checkpoint written by :meth:`save` (also those saved before the
        architecture was stored, which only have ``flow_kwargs``)."""
        ck = torch.load(path, weights_only=False, map_location=map_location)
        arch = ck.get("arch") or ck.get("flow_kwargs", {})
        flows = [ConditionalFlow(ck["d"], ck["n_features"], **arch) for _ in range(ck["n_flows"])]
        d, F = ck["d"], ck["n_features"]
        est = cls(flows, torch.zeros(d), torch.ones(d), torch.zeros(F), torch.ones(F), ck["info"])
        est.load_state_dict(ck["state"])
        est.extra = {k: v for k, v in ck.items() if k not in cls._RESERVED}
        return est.to(map_location) if map_location is not None else est

    @staticmethod
    def load_extra(path) -> dict:
        """Only the extra entries given to :meth:`save`."""
        ck = torch.load(path, weights_only=False, map_location="cpu")
        return {k: v for k, v in ck.items() if k not in NPEEstimator._RESERVED}


def train_flow(theta, features, *, n_ensemble: int = 1, max_epochs: int = 400,
               batch: int = 512, lr: float = 5e-4, patience: int = 25, val_fraction: float = 0.05,
               weight_decay: float = 1e-6, decoupled_weight_decay: bool | None = None,
               lr_plateau: bool = False, device=None, seed: int = 0, verbose: bool = False,
               **flow_kwargs) -> NPEEstimator:
    """Train ``q(theta | features)`` on simulated pairs.

    Parameters
    ----------
    theta : (M, d) raw parameter values (e.g. from :func:`simulate_bank`)
    features : (M, F) summary features
    n_ensemble : int
        Independently initialised flows (an ensemble is more robust).
    patience : int
        Early stopping on a held-out ``val_fraction`` of the pairs.
    weight_decay : float
        Weight decay (``1e-4`` with :data:`ARCH_REGULARISED`).
    decoupled_weight_decay : bool, optional
        AdamW (decoupled) instead of Adam's L2 penalty. Default: AdamW when
        ``weight_decay > 1e-5``, as in the prototype runs that chose
        :data:`ARCH_REGULARISED`; Adam otherwise (unchanged default).
    lr_plateau : bool
        Halve the learning rate after 10 epochs without improvement of the
        validation loss (``ReduceLROnPlateau``).
    device : str or torch.device, optional
        Training device (e.g. ``'cuda'``); the estimator is returned on it.
    **flow_kwargs
        Passed to :class:`ConditionalFlow` (``n_layers``, ``embed_dim``,
        ``hidden``, ``embed_widths``, ``dropout``, ``final_affine``); e.g.
        ``**ARCH_REGULARISED``.
    """
    device = torch.device(device) if device is not None else torch.device("cpu")
    theta = torch.as_tensor(theta, dtype=torch.float32).cpu()
    features = torch.as_tensor(features, dtype=torch.float32).cpu()
    u_mean, u_std = theta.mean(0), theta.std(0).clamp_min(1e-6)
    f_mean, f_std = features.mean(0), features.std(0) + 1e-6
    X = ((theta - u_mean) / u_std).to(device)
    C = ((features - f_mean) / f_std).to(device)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(X), generator=g)
    n_val = max(1, int(len(X) * val_fraction))
    vi, ti = perm[:n_val].to(device), perm[n_val:]
    if decoupled_weight_decay is None:
        decoupled_weight_decay = weight_decay > 1e-5
    Opt = torch.optim.AdamW if decoupled_weight_decay else torch.optim.Adam

    def val_nll(flow):
        with torch.no_grad():
            tot = sum(float(-flow.log_prob(X[c], C[c]).sum()) for c in vi.split(8192))
        return tot / len(vi)

    flows, history = [], []
    t0 = time.time()
    for k in range(n_ensemble):
        torch.manual_seed(seed + k)
        flow = ConditionalFlow(X.shape[1], C.shape[1], seed=seed + k, **flow_kwargs).to(device)
        opt = Opt(flow.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10) \
            if lr_plateau else None
        best, state, bad, curve = math.inf, None, 0, []
        for ep in range(max_epochs):
            flow.train()
            for b in torch.randperm(len(ti), generator=g).split(batch):
                idx = ti[b].to(device)
                loss = -flow.log_prob(X[idx], C[idx]).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
                opt.step()
            flow.eval()
            vl = val_nll(flow)
            curve.append(vl)
            if sched is not None:
                sched.step(vl)
            if vl < best - 1e-3:
                best, bad = vl, 0
                state = {n: v.detach().clone() for n, v in flow.state_dict().items()}
            else:
                bad += 1
            if verbose and ep % 10 == 0:
                print(f"flow {k} epoch {ep}: validation NLL {vl:.3f} (best {best:.3f}), "
                      f"lr {opt.param_groups[0]['lr']:.1e}, {time.time() - t0:.0f} s", flush=True)
            if bad >= patience:
                break
        if state is not None:  # None only if the validation loss was never finite
            flow.load_state_dict(state)
        flows.append(flow.eval())
        history.append(curve)
    info = {"n_train": int(len(ti)), "n_val": int(n_val), "val_nll": history,
            "flow_kwargs": dict(flow_kwargs), "arch": dict(flows[0].arch),
            "train": dict(lr=lr, batch=batch, weight_decay=weight_decay,
                          decoupled_weight_decay=bool(decoupled_weight_decay),
                          lr_plateau=lr_plateau, patience=patience),
            "train_s": time.time() - t0}
    return NPEEstimator(flows, u_mean, u_std, f_mean, f_std, info).to(device)


@torch.no_grad()
def simulate_bank(model, names, summary: Callable, n: int, *, n_samples: int, warmup: int = 0,
                  stimulus=None, chunk: int = 256, seed: int = 0, nuisance: Callable | None = None,
                  theta: Tensor | None = None, window: int = 200,
                  return_index: bool = False):
    """Simulate ``n`` (raw theta, features) pairs from the prior.

    Parameters
    ----------
    names : list of str
        Parameters to infer; every one needs a prior. Their raw values are
        drawn from it (unless ``theta`` (n, d) is given).
    summary : callable
        ``{output: (B, C, T)} -> (B, F)`` features (e.g. ``lambda o:
        bold_summaries(o['bold'], template_sc)``).
    nuisance : callable, optional
        ``(B, generator) -> {name: values (B, *shape)}``: other parameter
        values (or model inputs such as ``'sc'``) drawn per simulation and
        marginalised (not returned). If it returns a name in ``names``, the
        returned value is that parameter's *target*: it replaces the value
        drawn from the prior in the simulation, and its raw value
        (``constraint.to_raw``) replaces the corresponding entries of the
        returned ``theta``. Example:
        :class:`whobpyt.simulate.ConnectomePrior` draws a connectome
        (``'sc'``) and returns its node gains as the ``'node_gain'`` target.
    chunk : int
        Simulations per batch.
    return_index : bool
        Also return the indices (M,) of the kept simulations among the
        ``n`` (rows of ``theta`` if given; calls to ``nuisance`` see the
        simulations in order, ``chunk`` at a time), to match results with
        per-simulation information kept elsewhere (e.g. the connectomes of
        a held-out test set).

    Returns
    -------
    theta : (M, d) raw values, features : (M, F); simulations with
    non-finite features are dropped (M <= n). With ``return_index``, also
    index : (M,) int64.
    """
    ps = model.params
    layout = ps.layout(list(names))
    sim = Simulator(model, window=window)
    gen = torch.Generator().manual_seed(seed)
    if theta is None:
        torch.manual_seed(seed)  # prior sampling uses the global generator
        theta = ParameterSet.flatten(ps.sample_prior_raw(n, list(names)), layout)
    thetas, feats, index = [], [], []
    for i in range(0, len(theta), chunk):
        th = theta[i:i + chunk].to(model.device)
        raw = ParameterSet.unflatten(th, layout)
        vals = {k: ps[k].value(r) for k, r in raw.items()}
        if nuisance is not None:
            extra = nuisance(len(th), gen)
            targets = [k for k in extra if k in raw]
            for k in targets:  # the nuisance supplies this inferred parameter's value
                v = torch.as_tensor(extra[k], dtype=th.dtype, device=th.device)
                raw[k] = ps[k].constraint.to_raw(v).reshape(raw[k].shape)
            if targets:
                th = ParameterSet.flatten(raw, layout)
            vals.update(extra)
        res = sim.run(n_samples=n_samples, values=vals, warmup=warmup, stimulus=stimulus,
                      seed=seed * 1_000_003 + i)
        x = summary({k: torch.as_tensor(v) for k, v in res.data.items()})
        ok = torch.isfinite(x).all(-1).cpu()
        thetas.append(th.cpu()[ok])
        feats.append(x.cpu()[ok])
        index.append(torch.arange(i, i + len(th))[ok])
    if return_index:
        return torch.cat(thetas), torch.cat(feats), torch.cat(index)
    return torch.cat(thetas), torch.cat(feats)
