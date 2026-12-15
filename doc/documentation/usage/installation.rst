.. _installation:

============
Installation
============

WhoBPyT is a pure-Python package built on PyTorch. It runs on Linux, macOS
and Windows, with Python 3.10 or newer, on a laptop CPU or an NVIDIA GPU.

.. admonition:: In a hurry?
   :class: tip

   .. code-block:: console

      $ pip install "whobpyt[examples] @ git+https://github.com/GriffithsLab/whobpyt.git"

   then go to the :doc:`quickstart`. Nothing else is required.

Choose how to install
---------------------

.. tab-set::

   .. tab-item:: pip
      :sync: pip

      Use a fresh virtual environment so WhoBPyT's dependencies don't clash
      with other projects:

      .. code-block:: console

         $ python -m venv whobpyt-env
         $ source whobpyt-env/bin/activate          # Windows: whobpyt-env\Scripts\activate
         $ pip install "whobpyt[examples] @ git+https://github.com/GriffithsLab/whobpyt.git"

   .. tab-item:: conda / mamba
      :sync: conda

      .. code-block:: console

         $ conda create -n whobpyt python=3.12 pip
         $ conda activate whobpyt
         $ pip install "whobpyt[examples] @ git+https://github.com/GriffithsLab/whobpyt.git"

      WhoBPyT itself is installed with ``pip`` inside the conda environment;
      it is not on conda-forge.

   .. tab-item:: For development
      :sync: dev

      Clone the repository and install it in editable mode, with everything
      needed for the examples, the documentation and the tests:

      .. code-block:: console

         $ git clone https://github.com/GriffithsLab/whobpyt
         $ cd whobpyt
         $ pip install -e ".[dev]"
         $ pytest -m "not slow"                     # about 5 minutes

      See the :doc:`/documentation/development/contributing`.

   .. tab-item:: No install (browser)
      :sync: browser

      Every example page has **launch Binder** and Colab links, and
      the repository has a ready-made GitHub Codespace. See
      :doc:`running_in_colab` and :doc:`running_in_codespaces`.

.. note::

   **Pre-release.** The new API described in these pages is being developed
   on the ``overhaul`` branch. Until it is merged, install that branch:

   .. code-block:: console

      $ pip install "whobpyt[examples] @ git+https://github.com/JohnGriffiths/whobpyt.git@overhaul"

Check that it works
-------------------

.. code-block:: console

   $ python -c "import whobpyt; print(whobpyt.__version__)"
   $ whobpyt info --model jansen_rit           # lists the model's parameters as JSON

The first ``import torch`` in a new environment can take a little while
(tens of seconds on network file systems). That is PyTorch, not a hang.

What gets installed
-------------------

The core package needs only PyTorch, NumPy, SciPy, pandas, matplotlib,
seaborn, scikit-learn, PyYAML and requests. Optional extras add more:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Extra
     - Adds
   * - ``examples``
     - What the :ref:`examples gallery <examples-gallery>` uses: MNE-Python
       (EEG/MEG data and plots), nilearn and nibabel (brain images), h5py,
       openpyxl, pooch and gdown (dataset downloads).
   * - ``sbi``
     - The `sbi <https://sbi-dev.github.io/sbi/>`_ package, an optional backend for
       simulation-based inference (WhoBPyT's own neural posterior estimation
       needs nothing extra).
   * - ``docs``
     - Everything needed to build this website.
   * - ``test``
     - pytest.
   * - ``dev``
     - ``examples``, ``docs`` and ``test`` together.

Combine extras with commas, e.g. ``"whobpyt[examples,sbi] @ git+..."``.
Without any extra (``pip install "git+https://github.com/GriffithsLab/whobpyt.git"``)
you get the library alone, which is enough for the :doc:`quickstart`.

GPU
---

WhoBPyT uses whatever PyTorch you have. For an NVIDIA GPU, first install a
CUDA build of PyTorch following `pytorch.org <https://pytorch.org/get-started/locally/>`_,
then install WhoBPyT as above; pip keeps the PyTorch you already have. Check with:

.. code-block:: console

   $ python -c "import torch; print(torch.cuda.is_available())"

Example data
------------

Example datasets are downloaded on first use into ``~/.whobpyt/data``.
Some are several gigabytes; to keep them elsewhere (e.g. off a small home
quota), set an environment variable before running:

.. code-block:: console

   $ export WHOBPYT_DATA=/path/with/space

Troubleshooting
---------------

``ImportError: ... gdown`` / ``mne`` / ``nilearn``
   The examples need the ``examples`` extra:
   ``pip install "whobpyt[examples] @ git+https://github.com/GriffithsLab/whobpyt.git"``.

``scipy.special`` has no attribute ``sph_harm``
   MNE-Python 1.9 needs SciPy older than 1.15. The ``examples`` extra pins
   this; if you installed MNE yourself, run ``pip install "scipy<1.15"``.

pip is very slow resolving PyTorch, or downloads CUDA you don't need
   Install the CPU build first, then WhoBPyT:
   ``pip install torch --index-url https://download.pytorch.org/whl/cpu``.

Something else
   Please `open an issue <https://github.com/GriffithsLab/whobpyt/issues>`_
   with the full error and the output of ``pip list``.

Next steps
----------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: :fas:`bolt` Quickstart
      :link: quickstart
      :link-type: doc

      Simulate, fit and get a posterior in about 20 lines.

   .. grid-item-card:: :fas:`rocket` Getting-started tutorial
      :link: ex-getting-started
      :link-type: ref

      The full workflow, step by step, with explanations.
