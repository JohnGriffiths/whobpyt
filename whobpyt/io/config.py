"""Run simulations and fits from a declarative config (YAML or JSON).

A config fully describes a run, so it can be versioned, shared, generated
by scripts or agents, and executed with the CLI (``whobpyt simulate|fit``)
or :func:`run_config`. Example (YAML)::

    model:
      name: jansen_rit
      network:                     # arrays: .npy, .csv/.txt, or a toy network
        toy: {n_nodes: 6, n_channels: 4, seed: 0}
      options: {dt: 0.0001, sample_period: 0.001}
      params:
        g: 500                     # fixed
        a: {value: 100, fit: true, constraint: positive,
            prior: {type: lognormal, mean: 4.605, std: 0.2}}
    simulate:
      duration: 1.0
      warmup: 500
      seed: 0
      stimulus: {type: pulse, onset: 200, duration: 10, amplitude: 1000, nodes: [0]}
    fit:
      data: eeg.npy                # (channels, samples)
      method: map                  # map | vi | laplace (after map)
      objective: {type: gaussian_timeseries}
      epochs: 20
      window: 20
      n_starts: 4

Relative paths are resolved against the config file's directory.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np

from ..models import get_model


def load_config(path) -> dict:
    """Read a YAML (``.yaml``/``.yml``) or JSON config; records its directory."""
    path = Path(path)
    text = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        import yaml
        cfg = yaml.safe_load(text)
    else:
        cfg = json.loads(text)
    cfg.setdefault("_base_dir", str(path.parent.resolve()))
    return cfg


def load_array(spec, base_dir=".") -> np.ndarray:
    """Load an array.

    ``spec`` is a path (``.npy``, ``.npz`` -> first array, ``.csv``/``.txt``),
    a nested list, or a dict ``{path, key, index}`` selecting array ``key``
    of an ``.npz`` and optionally batch member ``index`` (e.g. a saved
    simulation: ``{path: simulation.npz, key: eeg, index: 0}``).
    """
    if isinstance(spec, dict):
        p = Path(spec["path"])
        p = p if p.is_absolute() else Path(base_dir) / p
        with np.load(p) as z:
            arr = z[spec.get("key", z.files[0])]
        return arr[spec["index"]] if "index" in spec else arr
    if not isinstance(spec, (str, Path)):
        return np.asarray(spec, dtype=float)
    p = Path(spec)
    if not p.is_absolute():
        p = Path(base_dir) / p
    if p.suffix == ".npy":
        return np.load(p)
    if p.suffix == ".npz":
        with np.load(p) as z:
            return z[z.files[0]]
    delim = "," if p.suffix == ".csv" else None
    return np.loadtxt(p, delimiter=delim)


def toy_network(n_nodes: int = 6, n_channels: int = 4, seed: int = 0) -> dict:
    """A small random symmetric connectome, distance matrix and lead field (for demos/tests)."""
    rng = np.random.default_rng(seed)
    sc = rng.random((n_nodes, n_nodes))
    sc = (sc + sc.T) / 2
    np.fill_diagonal(sc, 0)
    sc = np.log1p(sc) / np.linalg.norm(np.log1p(sc))
    dist = rng.uniform(10, 60, size=(n_nodes, n_nodes))
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    lead_field = rng.normal(0, 0.1, size=(n_channels, n_nodes))
    return {"sc": sc, "dist": dist, "lead_field": lead_field}


def build_model(model_cfg: dict, base_dir="."):
    """Construct a model from the ``model`` section of a config."""
    cls = get_model(model_cfg["name"])
    net_cfg = dict(model_cfg.get("network", {}))
    net = toy_network(**net_cfg.pop("toy")) if "toy" in net_cfg else {}
    net.update({k: load_array(v, base_dir) for k, v in net_cfg.items()})
    sig = inspect.signature(cls.__init__).parameters
    kwargs = {k: v for k, v in net.items() if k in sig}
    params = {}
    for name, spec in (model_cfg.get("params") or {}).items():
        if isinstance(spec, dict) and isinstance(spec.get("value"), str):
            spec = {**spec, "value": load_array(spec["value"], base_dir)}
        elif isinstance(spec, str):
            spec = load_array(spec, base_dir)
        params[name] = spec
    from ..core import Param
    params = {k: Param.from_spec(v) for k, v in params.items()}
    return cls(**kwargs, params=params, **(model_cfg.get("options") or {}))


def _stimulus(model, spec, n_samples):
    from ..simulate import stimuli
    if spec is None:
        return None
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "pulse":
        return stimuli.pulse(model, n_samples, **spec)
    if kind == "sinusoid":
        return stimuli.sinusoid(model, n_samples, **spec)
    raise ValueError(f"unknown stimulus type '{kind}'")


def _objective(spec):
    from .. import inference as inf
    spec = dict(spec or {"type": "gaussian_timeseries"})
    kind = spec.pop("type")
    table = {"rmse": inf.TimeSeriesRMSE, "gaussian_timeseries": inf.GaussianTimeSeries,
             "fc_correlation": inf.FCCorrelation, "fc_gaussian": inf.FCGaussian,
             "psd": inf.PSDLogMSE}
    return table[kind](**spec)


def run_config(cfg: dict, task: str, out_dir=None) -> dict:
    """Run ``task`` ('simulate' or 'fit') from a loaded config; return a JSON summary.

    Outputs (if ``out_dir``): ``simulation.npz/json`` or ``fit.json``,
    ``fitted_params.json`` and ``posterior.json``.
    """
    base = cfg.get("_base_dir", ".")
    model = build_model(cfg["model"], base)
    out = Path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    summary = {"task": task, "model": model.describe()}

    if task == "simulate":
        from ..simulate import Simulator
        sc = dict(cfg.get("simulate", {}))
        n = int(round(sc.pop("duration", 1.0) / model.sample_period))
        stim = _stimulus(model, sc.pop("stimulus", None), n)
        res = Simulator(model, window=sc.pop("window", 200)).run(n_samples=n, stimulus=stim, **sc)
        summary["result"] = res.summary()
        if out:
            res.save(out / "simulation")
        return summary

    if task == "fit":
        from ..inference import Fitter, VariationalFitter, laplace
        fc = dict(cfg["fit"])
        data = load_array(fc.pop("data"), base)
        method = fc.pop("method", "map")
        objective = _objective(fc.pop("objective", None))
        fit_kw = {k: fc.pop(k) for k in ("epochs", "window", "warmup", "rewarmup", "seed")
                  if k in fc}
        stim = _stimulus(model, fc.pop("stimulus", None), data.shape[-1])
        cls = VariationalFitter if method == "vi" else Fitter
        fitter = cls(model, objective, **fc)
        res = fitter.fit(data, stimulus=stim, verbose=False, **fit_kw)
        summary["fit"] = res.summary()
        post = None
        if method == "vi":
            post = fitter.posterior
        elif method == "laplace":
            post = laplace(model, objective, data, window=fit_kw["window"], stimulus=stim,
                           warmup=fit_kw.get("warmup"))
        if post is not None:
            summary["posterior"] = post.summary()
        summary["fitted_params"] = model.params.summary()
        if out:
            res.save(out / "fit")
            (out / "fitted_params.json").write_text(json.dumps(model.params.spec(), indent=2))
            if post is not None:
                (out / "posterior.json").write_text(json.dumps(summary["posterior"], indent=2))
        return summary

    raise ValueError("task must be 'simulate' or 'fit'")
