"""Whole-brain models.

=================  ===========================================  ===========
name               class                                        outputs
=================  ===========================================  ===========
``jansen_rit``     :class:`~whobpyt.models.jansen_rit.JansenRit`  ``eeg``
``linear``         :class:`~whobpyt.models.linear.LinearNetwork`  ``y``
=================  ===========================================  ===========

All models follow the interface in :mod:`whobpyt.models.base`. Add a model
by subclassing :class:`NeuralMassModel` and registering it in ``MODELS``
(see ``AGENTS.md``).
"""

from .base import NeuralMassModel
from .jansen_rit import JansenRit
from .linear import LinearNetwork
from .wong_wang import WongWang

MODELS = {"jansen_rit": JansenRit, "linear": LinearNetwork, "wong_wang": WongWang}


def get_model(name: str):
    """Model class by registry name."""
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"unknown model '{name}'; available: {sorted(MODELS)}") from None


__all__ = ["NeuralMassModel", "JansenRit", "LinearNetwork", "WongWang", "MODELS", "get_model"]
