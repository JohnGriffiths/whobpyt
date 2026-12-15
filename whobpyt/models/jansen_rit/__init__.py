"""Jansen-Rit models.

* :class:`JansenRit` - the current, batched implementation (use this).
* :class:`JansenRitModel`, :class:`JansenRitParams` - the legacy classes,
  kept so existing scripts keep working. Convert with
  :meth:`JansenRit.from_legacy`.
"""

from .jansen_rit import JansenRitModel, JansenRitParams
from .model import DEFAULTS, JansenRit, default_params

__all__ = ["JansenRit", "default_params", "DEFAULTS", "JansenRitModel", "JansenRitParams"]
