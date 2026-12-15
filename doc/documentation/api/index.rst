.. _api_reference:

Python API Reference
====================

The public classes and functions of the ``whobpyt`` package, one page per
sub-package. Each page starts with a short note on when to use it.

A typical script uses :doc:`core` to declare parameters, :doc:`models` to
build a model, :doc:`simulate` to run it and :doc:`inference` to fit it.
:doc:`analysis` provides the measures in between; :doc:`io` runs the same
steps from a config file or the ``whobpyt`` command.

.. toctree::
   :maxdepth: 2
   :caption: Current API

   Parameters and priors <core>
   Models <models>
   Simulation <simulate>
   Inference <inference>
   Analysis <analysis>
   Configs and command line <io>
   Datasets <datasets>
   Converting legacy code <compat>

.. toctree::
   :maxdepth: 2
   :caption: Legacy API

   legacy
