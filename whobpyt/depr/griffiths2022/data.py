"""Data loading helpers for the Griffiths et al. (2022) example.

The HCP time series in the example dataset were saved as pandas DataFrames
with Python 2 and pandas 0.19. Current pandas cannot unpickle them, so
:func:`load_legacy_ts` reads them without pandas and returns the numbers.
"""

import pickle

import numpy as np


class _Stub:
    """Stand-in for any pandas class found in the pickle."""

    def __init__(self, *args, **kwargs):
        self.args = args

    def __setstate__(self, state):
        self.state = state


def _stub_factory(*args, **kwargs):
    stub = _Stub()
    stub.args = args
    return stub


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('__builtin__', 'builtins', 'copy_reg', 'copyreg') or module.startswith('numpy'):
            module = {'__builtin__': 'builtins', 'copy_reg': 'copyreg'}.get(module, module)
            return super().find_class(module, name)
        if name.endswith('NDArray'):  # pandas FrozenNDArray, an ndarray subclass
            return np.ndarray
        if name.startswith('_new') or name[0].islower():
            return _stub_factory
        return _Stub


def _float_arrays(obj, seen):
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == 'f' and obj.ndim == 2:
            yield obj
        elif obj.dtype == object:
            for item in obj.ravel():
                yield from _float_arrays(item, seen)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _float_arrays(item, seen)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _float_arrays(item, seen)
    elif isinstance(obj, _Stub):
        yield from _float_arrays(getattr(obj, 'args', ()), seen)
        yield from _float_arrays(getattr(obj, 'state', None), seen)


def load_legacy_ts(path):
    """Load an HCP region time series from the example dataset.

    Parameters
    ----------
    path : str
        Path to a ``*_rfMRI_REST1_LR_hpc200_clean__l2k8_sc33_ts.pkl`` file.

    Returns
    -------
    ndarray, shape (n_timepoints, n_regions)
        The BOLD time series (1200 TRs x 83 regions).
    """
    with open(path, 'rb') as f:
        obj = _LegacyUnpickler(f, encoding='latin1').load()
    arrays = list(_float_arrays(obj, set()))
    if not arrays:
        raise ValueError(f'No time series found in {path}')
    # pandas stores DataFrame blocks as (n_columns, n_rows)
    return max(arrays, key=lambda a: a.size).T
