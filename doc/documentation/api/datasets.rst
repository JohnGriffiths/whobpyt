Datasets (``whobpyt.datasets``)
===============================

.. currentmodule:: whobpyt.datasets.fetchers

Use these functions to download the example datasets used in the
:ref:`examples gallery <examples-gallery>` and the benchmarks. Each fetcher
downloads its dataset the first time it is called (later calls reuse the
copy on disk) and returns the folder it was saved to. Data go under
``~/.whobpyt/data``, or under the folder named by the ``WHOBPYT_DATA``
environment variable if it is set. :doc:`/documentation/about/datasets`
describes what each dataset contains.

Example datasets
----------------

.. autofunction:: fetch_egtmseeg
.. autofunction:: fetch_egmomi2023
.. autofunction:: fetch_egmomi2025
.. autofunction:: fetch_egismail2026
.. autofunction:: fetch_eggriffiths2022
.. autofunction:: fetch_egschaefer200sc
.. autofunction:: get_localdefaultdatapath

Older datasets
--------------

Kept so older scripts keep working. ``fetch_egismail2025`` is a deprecated
alias of :func:`fetch_egismail2026`.

.. autofunction:: fetch_hcpl2k8
.. autofunction:: fetch_MomiEtAlELife2023
.. autofunction:: fetch_egismail2025

Download helpers
----------------

.. autofunction:: pull_file
.. autofunction:: pull_folder

Synthetic data (legacy)
-----------------------

For new code, :func:`whobpyt.io.toy_network` gives a small random network
in the format the current models take.

.. autofunction:: whobpyt.datasets.gen_cube
