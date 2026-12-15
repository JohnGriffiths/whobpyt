Parameters and priors (``whobpyt.core``)
========================================

.. currentmodule:: whobpyt.core

Use this module whenever you set up a model: it decides which parameters are
fixed and which are fitted, the range each one may take, and its prior. A
:class:`Param` holds a value, a ``fit`` flag, a constraint and a prior. A
:class:`ParameterSet` holds all of a model's parameters and hands them to the
model as a dictionary of batched tensors. Optimisers and posteriors work on
unconstrained *raw* numbers; the constraint maps raw to value, and priors are
on the value (the Jacobian is added for you). See the
:ref:`cookbook <cookbook>` for a short recipe.

Parameters
----------

.. autoclass:: Param
   :members: value, value_shape, set_value, set_raw, log_prior, sample_raw, sum_zero, spec, from_spec

.. autoclass:: ParameterSet
   :members: add, names, fitted_names, values, raw, log_prior, sample_prior_raw, set_raw, layout, flatten, unflatten, summary, spec, from_spec

.. autofunction:: as_param

Constraints
-----------

.. autoclass:: Constraint
   :members: to_value, to_raw, log_abs_det_jacobian, value_shape, spec

.. autoclass:: Real
.. autoclass:: Positive
.. autoclass:: Interval
.. autoclass:: SumZero
.. autofunction:: helmert_basis
.. autofunction:: constraint_from_spec

Priors
------

.. autoclass:: Prior
   :members: distribution, log_prob, sample, spec

.. autoclass:: Normal
.. autoclass:: LogNormal
.. autoclass:: HalfNormal
.. autoclass:: Uniform
.. autofunction:: prior_from_spec
