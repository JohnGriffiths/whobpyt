"""Base class for simulatable, differentiable whole-brain models.

A model is a :class:`torch.nn.Module` that advances its state by one
*window* of output samples per :meth:`NeuralMassModel.forward` call. The
same call serves simulation (:class:`whobpyt.simulate.Simulator`) and
fitting (:mod:`whobpyt.inference`), which back-propagate through one window
at a time (truncated back-propagation through time).

Interface every model implements
--------------------------------
``initial_state(batch, generator) -> dict[str, Tensor]``
    A fresh state. Tensors have a leading batch dimension ``B``. Besides
    the dynamical variables this may contain buffers such as delay history.

``forward(state, n_samples, stimulus=None, values=None, generator=None)``
    Simulate ``n_samples`` output samples. Returns ``(outputs, new_state)``.
    ``outputs`` maps every name in ``output_names`` and ``state_names`` to a
    tensor of shape ``(B, channels, n_samples)``.

Shapes
------
* ``values[name]``: ``(B, *param_shape)`` - see :class:`ParameterSet`
  (plus any :meth:`NeuralMassModel.extra_value_shapes` entries).
* ``stimulus``: ``(B or 1, N, n_samples, steps_per_sample)`` - input at
  integration resolution. Build one with :mod:`whobpyt.simulate.stimuli`.
* outputs: ``(B, channels, n_samples)``.
"""

from __future__ import annotations

from typing import ClassVar

import torch

from ..core import ParameterSet

Tensor = torch.Tensor
State = dict[str, Tensor]


class NeuralMassModel(torch.nn.Module):
    """Base class. See the module docstring for the interface.

    Parameters
    ----------
    params : ParameterSet
        All model parameters (neural mass, coupling and observation model).
    dt : float
        Integration step, in seconds.
    sample_period : float
        Time between output samples, in seconds (e.g. 0.001 for 1 kHz EEG).
        Must be an integer multiple of ``dt``.
    """

    #: Names of the dynamical state variables, each returned as (B, N, T).
    state_names: ClassVar[tuple[str, ...]] = ()
    #: Names of the observed outputs (first one is the default fit target).
    output_names: ClassVar[tuple[str, ...]] = ()
    #: Registry name used by configs and the CLI.
    model_name: ClassVar[str] = ""

    def __init__(self, params: ParameterSet, dt: float, sample_period: float):
        super().__init__()
        ratio = sample_period / dt
        if abs(ratio - round(ratio)) > 1e-6 or round(ratio) < 1:
            raise ValueError(f"sample_period ({sample_period}) must be a multiple of dt ({dt})")
        self.params = params
        self.dt = float(dt)
        self.sample_period = float(sample_period)
        self.steps_per_sample = int(round(ratio))

    # -- interface ---------------------------------------------------------
    def initial_state(self, batch: int = 1, generator: torch.Generator | None = None) -> State:
        raise NotImplementedError

    def forward(self, state: State, n_samples: int, stimulus: Tensor | None = None,
                values: dict[str, Tensor] | None = None,
                generator: torch.Generator | None = None) -> tuple[dict[str, Tensor], State]:
        raise NotImplementedError

    # -- helpers -----------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return self.params.device

    def resolve_values(self, values: dict[str, Tensor] | None) -> dict[str, Tensor]:
        """Fill in any parameter not given in ``values`` from ``self.params``."""
        base = self.params.values()
        if values:
            base.update(values)
        return base

    def extra_value_shapes(self) -> dict[str, tuple[int, ...]]:
        """Non-parameter entries ``forward`` accepts in ``values``, ``{name: shape}``.

        Each is passed batched, ``(B, *shape)``. Default: none.
        """
        return {}

    @staticmethod
    def detach_state(state: State) -> State:
        """Cut the autograd graph between windows (truncated BPTT)."""
        return {k: v.detach() for k, v in state.items()}

    @staticmethod
    def batch_size(values: dict[str, Tensor], state: State) -> int:
        return max([v.shape[0] for v in values.values()] + [s.shape[0] for s in state.values()])

    def describe(self) -> dict:
        """JSON-friendly description (for logs, configs and agents)."""
        return {"model": self.model_name, "dt": self.dt, "sample_period": self.sample_period,
                "state_names": list(self.state_names), "output_names": list(self.output_names),
                "params": self.params.summary()}
