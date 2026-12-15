"""Command-line interface. Every command prints JSON to stdout.

    whobpyt info [--model NAME]          models and their default parameters
    whobpyt simulate CONFIG [--out DIR]  run a simulation from a config
    whobpyt fit CONFIG [--out DIR]       fit parameters from a config

See :mod:`whobpyt.io.config` for the config format.
"""

from __future__ import annotations

import argparse
import json
import sys


def _info(model_name):
    from . import __version__
    from .io.config import build_model
    from .models import MODELS
    out = {"version": __version__, "models": sorted(MODELS)}
    if model_name:
        net = {"toy": {"n_nodes": 4, "n_channels": 2}}
        m = build_model({"name": model_name, "network": net})
        out["model"] = m.describe()
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="whobpyt", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("info", help="list models / show a model's parameters")
    pi.add_argument("--model")
    for name in ("simulate", "fit"):
        sp = sub.add_parser(name, help=f"{name} from a YAML/JSON config")
        sp.add_argument("config")
        sp.add_argument("--out", help="directory for outputs")
    args = p.parse_args(argv)

    if args.cmd == "info":
        result = _info(args.model)
    else:
        from .io.config import load_config, run_config
        result = run_config(load_config(args.config), args.cmd, args.out)
    json.dump(result, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
