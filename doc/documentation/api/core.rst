Parameters and priors (``whobpyt.core``)
========================================

.. autoclass:: whobpyt.core.Param
   :members: value, value_shape, set_value, set_raw, log_prior, sample_raw, sum_zero, spec, from_spec

.. autoclass:: whobpyt.core.ParameterSet
   :members: values, raw, log_prior, sample_prior_raw, set_raw, layout, flatten, unflatten, summary, spec, from_spec

Constraints
-----------

.. autoclass:: whobpyt.core.Real
.. autoclass:: whobpyt.core.Positive
.. autoclass:: whobpyt.core.Interval
.. autoclass:: whobpyt.core.SumZero
.. autofunction:: whobpyt.core.helmert_basis

Priors
------

.. autoclass:: whobpyt.core.Normal
.. autoclass:: whobpyt.core.LogNormal
.. autoclass:: whobpyt.core.HalfNormal
.. autoclass:: whobpyt.core.Uniform
