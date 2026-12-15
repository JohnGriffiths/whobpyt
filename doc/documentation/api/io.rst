Configs and command line (``whobpyt.io``)
=========================================

.. currentmodule:: whobpyt.io

Use this module when you want a run to be described by a file rather than a
script: a YAML or JSON config names the model, its network and parameters,
and what to simulate or fit. Configs are easy to version, share and generate
from other programs (including AI agents), and the ``whobpyt`` command runs
them. :func:`toy_network` is also handy on its own: it makes a small random
connectome, distance matrix and lead field for trying things out.

Command line
------------

Installing WhoBPyT adds a ``whobpyt`` command. Every sub-command prints JSON
to standard output.

.. code-block:: console

   $ whobpyt info                                   # version and available models
   $ whobpyt info --model jansen_rit                # a model's default parameters
   $ whobpyt simulate configs/jr_toy_simulate.yaml --out runs/jr_sim
   $ whobpyt fit configs/jr_toy_fit.yaml --out runs/jr_fit

``python -m whobpyt.cli`` does the same if the command is not on your
``PATH``. The two example configs are in the ``configs/`` folder of the
repository.

Config format
-------------

.. automodule:: whobpyt.io.config

.. currentmodule:: whobpyt.io

Functions
---------

.. autofunction:: load_config
.. autofunction:: run_config
.. autofunction:: build_model
.. autofunction:: load_array
.. autofunction:: toy_network
