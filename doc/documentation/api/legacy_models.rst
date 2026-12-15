Legacy models
=============

The original Jansen-Rit implementation, kept unchanged for existing scripts
and the paper replications. Use :class:`whobpyt.models.JansenRit` for new
work; :meth:`JansenRit.from_legacy <whobpyt.models.JansenRit.from_legacy>`
converts a ``JansenRitModel``, and with default options the two give the
same numbers.

Jansen-Rit
----------

.. autoclass:: whobpyt.models.jansen_rit.JansenRitModel
   :members: forward, createIC, createDelayIC, setModelSCParameters, info

.. autoclass:: whobpyt.models.jansen_rit.JansenRitParams
