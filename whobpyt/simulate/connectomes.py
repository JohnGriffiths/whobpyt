"""Connectome priors: a distribution of subject connectomes around a template.

Used as a *nuisance* when inferring parameters with NPE
(:func:`whobpyt.inference.simulate_bank`): each simulation runs with its own
connectome, so the posterior accounts for not knowing the subject's exact
structural connectivity. The node gains (one log-gain per region) are
inferred; whatever else differs between subjects is marginalised.

Two priors (as in the Bayesian RWW prototype, ``ModelSpec.sample_prior``):

* parametric (``pool=None``): ``w_ij = template_ij exp(eta_i + eta_j +
  eps_ij)``, with node gains ``eta ~ N(0, sig_eta^2)`` centred to sum zero
  and symmetric per-edge deviations ``eps_ij ~ N(0, sig_eps^2)``. The
  node-gain target is ``eta``.
* empirical (``pool`` of K connectomes): ``w = pool[k] exp(xi_i + xi_j)``
  (times ``exp(eps_ij)``, ``eps_ij ~ N(0, sig_pool_eps^2)``, if
  ``sig_pool_eps > 0``), with ``k`` uniform and extra node gains
  ``xi ~ N(0, sig_xi^2)`` centred. The node-gain target is the
  least-squares node-gain projection of ``w`` onto the template
  (:func:`ls_node_gains`, computed exactly, edge noise included). Edge
  noise matters: without it an NPE trained on K pool members partly learns
  to recognise them, which flatters tests that reuse the pool.

Every connectome is scaled to unit Frobenius norm. A tensor of shape
(B, N, N) holds one connectome per simulation.
"""

from __future__ import annotations

import numpy as np
import torch

Tensor = torch.Tensor


def _sumzero_normal(B, n, sd, generator):
    x = sd * torch.randn(B, n, generator=generator, dtype=torch.float64)
    return x - x.mean(1, keepdim=True)


def _sym_noise(B, n, sd, generator):
    """Symmetric (B, n, n) noise, N(0, sd^2) below the diagonal, zero diagonal."""
    z = torch.tril(sd * torch.randn(B, n, n, generator=generator, dtype=torch.float64), -1)
    return z + z.transpose(-1, -2)


def _edges(w, template):
    """Upper-triangle edges present in both, as index tensors (I, J)."""
    e = torch.triu((template > 0) & (w > 0), 1)
    return torch.nonzero(e, as_tuple=True)


def _normal_pinv(I, J, n):
    """Pseudo-inverse of the normal matrix A^T A of the node-gain design (n, n)."""
    G = torch.zeros(n, n, dtype=torch.float64)
    one = torch.ones(len(I), dtype=torch.float64)
    G.index_put_((I, I), one, accumulate=True)
    G.index_put_((J, J), one, accumulate=True)
    G.index_put_((I, J), one, accumulate=True)
    G.index_put_((J, I), one, accumulate=True)
    return torch.linalg.pinv(G)


def _ls_from_edges(y, I, J, Gi, n):
    """Least-squares a (sum zero) for ``y_e ~ a_I[e] + a_J[e]`` given the normal pseudo-inverse."""
    b = torch.zeros(n, dtype=torch.float64)
    b.index_add_(0, I, y)
    b.index_add_(0, J, y)
    a = Gi @ b
    return a - a.mean()


def ls_node_gains(w, template) -> Tensor:
    """Least-squares node gains of connectome(s) ``w`` relative to ``template``.

    Finds ``a`` (sum zero) minimising ``sum (log(w_ij / template_ij) - a_i -
    a_j)^2`` over the edges present in both (upper triangle), i.e. the node
    gains that best explain ``w`` as ``template_ij exp(a_i + a_j)``.

    Parameters
    ----------
    w : array (N, N) or (B, N, N)
        Connectome(s); any positive scale (the scale goes into the mean,
        which is removed).
    template : array (N, N)

    Returns
    -------
    Tensor (N,) or (B, N), float64.
    """
    w = torch.as_tensor(np.asarray(w) if not torch.is_tensor(w) else w, dtype=torch.float64)
    T = torch.as_tensor(np.asarray(template) if not torch.is_tensor(template) else template,
                        dtype=torch.float64)
    if w.dim() == 3:
        return torch.stack([ls_node_gains(x, T) for x in w])
    n = T.shape[0]
    I, J = _edges(w, T)
    y = torch.log(w[I, J] / T[I, J])
    return _ls_from_edges(y, I, J, _normal_pinv(I, J, n), n)


class ConnectomePrior:
    """Prior over subject connectomes around a template (see the module docstring).

    Parameters
    ----------
    template : array (N, N)
        Group template (non-negative, symmetric).
    pool : array (K, N, N), optional
        Empirical connectomes; ``None`` for the parametric prior.
    sig_eps : float
        Parametric prior: s.d. of the per-edge log deviations.
    sig_xi : float
        Empirical prior: s.d. of the extra node gains applied to pool members.
    sig_pool_eps : float
        Empirical prior: s.d. of per-edge log noise added to pool members
        (augmentation; 0 = off).
    sig_eta : float
        Parametric prior: s.d. of the node gains (before centring). With the
        sum-zero node-gain parameter (``Param.sum_zero(N, sig_eta)``) this is
        also its prior s.d.
    gain_name : str
        Parameter name the node-gain target is returned under.

    Examples
    --------
    >>> prior = ConnectomePrior(template, pool=scs, sig_pool_eps=0.1)       # doctest: +SKIP
    >>> model = WongWang(template, params=dict(node_gain=Param.sum_zero(N, 0.3)))  # doctest: +SKIP
    >>> theta, x = simulate_bank(model, ["g", "node_gain"], summary, 20000,
    ...                          n_samples=1200, nuisance=prior)            # doctest: +SKIP

    Called as a nuisance, ``prior(B, generator)`` returns ``{'sc': residual,
    'node_gain': target}`` with ``residual_ij = w_ij exp(-target_i -
    target_j)``: the model applies the node gains to ``values['sc']``, so it
    simulates exactly ``w``, and ``simulate_bank`` records the target as the
    inferred node gains.
    """

    def __init__(self, template, pool=None, sig_eps: float = 0.2, sig_xi: float = 0.1,
                 sig_pool_eps: float = 0.0, sig_eta: float = 0.3, gain_name: str = "node_gain"):
        self.template = torch.as_tensor(np.asarray(template), dtype=torch.float64)
        self.n = n = self.template.shape[0]
        self.sig_eps, self.sig_xi = float(sig_eps), float(sig_xi)
        self.sig_pool_eps, self.sig_eta = float(sig_pool_eps), float(sig_eta)
        self.gain_name = gain_name
        self.pool = None if pool is None else torch.as_tensor(np.asarray(pool), dtype=torch.float64)
        self._pool_ls = None
        if self.pool is not None:
            if self.pool.dim() != 3 or tuple(self.pool.shape[1:]) != (n, n):
                raise ValueError(f"pool must have shape (K, {n}, {n})")
            self._pool_ls = []
            gains = []
            for w in self.pool:
                I, J = _edges(w, self.template)
                Gi = _normal_pinv(I, J, n)
                self._pool_ls.append((I, J, Gi))
                gains.append(_ls_from_edges(torch.log(w[I, J] / self.template[I, J]), I, J, Gi, n))
            #: Least-squares node gains of each pool member, (K, N).
            self.pool_gains = torch.stack(gains)

    def sample(self, B: int, generator: torch.Generator | None = None) -> dict[str, Tensor]:
        """Draw ``B`` connectomes.

        Returns
        -------
        dict with ``'sc'`` (B, N, N) float32, unit Frobenius norm;
        ``'node_gain'`` (B, N) float32, the node-gain target (sum zero); and,
        for an empirical prior, ``'pool_index'`` (B,).
        """
        n, T = self.n, self.template
        if self.pool is None:
            eta = _sumzero_normal(B, n, self.sig_eta, generator)
            eps = _sym_noise(B, n, self.sig_eps, generator)
            w = T * torch.exp(eta[:, :, None] + eta[:, None, :] + eps)
            out = {}
        else:
            k = torch.randint(len(self.pool), (B,), generator=generator)
            xi = _sumzero_normal(B, n, self.sig_xi, generator)
            w = self.pool[k] * torch.exp(xi[:, :, None] + xi[:, None, :])
            eta = self.pool_gains[k] + xi
            if self.sig_pool_eps > 0:
                eps = _sym_noise(B, n, self.sig_pool_eps, generator)
                w = w * torch.exp(eps)
                for b in range(B):
                    I, J, Gi = self._pool_ls[int(k[b])]
                    eta[b] += _ls_from_edges(eps[b, I, J], I, J, Gi, n)
            out = {"pool_index": k}
        w = w / torch.linalg.matrix_norm(w, keepdim=True)
        out.update(sc=w.float(), node_gain=eta.float())
        return out

    def __call__(self, B: int, generator: torch.Generator | None = None) -> dict[str, Tensor]:
        """Nuisance for :func:`~whobpyt.inference.simulate_bank`: ``{'sc', gain_name}``.

        ``'sc'`` (B, N, N) is the drawn connectome divided by the target's
        node gains, so the model (which multiplies by ``exp(g_i + g_j)``)
        simulates the drawn connectome; ``gain_name`` (B, N) is the target.
        """
        s = self.sample(B, generator)
        a = s["node_gain"].double()
        resid = s["sc"].double() * torch.exp(-(a[:, :, None] + a[:, None, :]))
        return {"sc": resid.float(), self.gain_name: s["node_gain"]}
