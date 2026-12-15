.. _datasets:

Datasets
========

The examples in the :ref:`examples gallery <examples-gallery>` use small,
pre-processed example datasets. Each one has a fetcher function in
``whobpyt.datasets.fetchers`` that downloads it the first time it is needed
and returns the folder it was saved to:

.. code-block:: python

   from whobpyt.datasets.fetchers import fetch_egtmseeg

   data_dir = fetch_egtmseeg()   # downloads once, then reuses the copy on disk

Every fetcher also accepts ``dest_folder=`` to save somewhere else and
``redownload=True`` to replace an existing copy. Most datasets are hosted on
the `Open Science Framework (OSF) <https://osf.io>`__; the Schaefer-200
connectomes are a zip archive on Google Drive.

The :ref:`getting started tutorial <ex-getting-started>` makes its own toy
data and needs no download.


Where the data go
-----------------

By default, each dataset is saved in its own folder under
``~/.whobpyt/data``. Some are several GB (the Momi datasets in particular),
so if your home directory is small, point WhoBPyT at a larger disk with the
``WHOBPYT_DATA`` environment variable before starting Python:

.. code-block:: console

   $ export WHOBPYT_DATA=/scratch/$USER/whobpyt_data

All fetchers then use that folder instead (see
:func:`~whobpyt.datasets.fetchers.get_localdefaultdatapath`). In the file
list below, ``<data>`` stands for whichever of the two is in use.


Overview
--------

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - Fetcher
     - Used by
     - Contents
   * - ``fetch_egtmseeg``
     - :ref:`ex-tmseeg`
     - One subject's TMS-EEG epochs, lead field, and stimulation weights; a
       200-region Schaefer parcellation (structural connectivity and region
       centroids); and a pre-computed fitting result.
   * - ``fetch_egmomi2023``
     - :ref:`ex-momi2023`, :ref:`ex-getting-started-connectome`
     - Grand-average and single-trial TMS-EEG data; per-subject lead fields
       and fitting results for six subjects; structural connectivity,
       distance matrix and annotation files for the 200-region Schaefer
       parcellation.
   * - ``fetch_egmomi2025``
     - :ref:`ex-momi2025`
     - Intracerebral stimulation data (sEEG epochs and evoked scalp EEG),
       anatomical files (BEM, source space, head transform, parcellation),
       an example fitting result, and inputs for the virtual dissection
       analysis.
   * - ``fetch_egismail2026``
     - :ref:`ex-ismail2026`
     - Evoked MEG for verb generation and noise trials, empirical and
       simulated source and sensor time series, lead field, structural
       weights and distances.
   * - ``fetch_eggriffiths2022``
     - :ref:`ex-fmri-npe`
     - The data of Griffiths et al. (2022): the 66-region Hagmann
       connectome and HCP resting-state fMRI time series.
   * - ``fetch_egschaefer200sc``
     - 200-region fMRI benchmark (``benchmarks/rww200.py``)
     - Schaefer-200 structural connectomes of 200 HCP subjects, their
       group template, and a training / test split.


File details
------------

``fetch_egtmseeg`` → ``<data>/eg__tmseeg``
   ``Subject_1_low_voltage.fif`` (MNE epochs), ``Subject_1_low_voltage_lf.npy``
   (lead field), ``stim_weights.npy`` (which regions are stimulated),
   ``Schaefer2018_200Parcels_7Networks_count.csv`` (structural connectivity),
   ``Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.txt``
   (region coordinates), ``Subject_1_low_voltage_fittingresults_stim_exp.pkl``
   (a saved :class:`~whobpyt.run.ModelFitting` object).

``fetch_egmomi2023`` → ``<data>/eg__momi2023``
   ``sub_<n>_fittingresults_stim_exp.pkl`` and ``sub_<n>_leadfield`` for
   subjects 0-5, ``leadfield``, ``stim_weights.npy``, ``real_EEG``,
   ``only_high_trial.mat``, ``all_avg.mat_avg_high_epoched``,
   ``Schaefer2018_200Parcels_7Networks_count.csv``,
   ``Schaefer2018_200Parcels_7Networks_distance.csv``, and the left and right
   hemisphere ``.annot`` parcellation files.

``fetch_egmomi2025`` → ``<data>/eg__momi2025``
   Organised into sub-folders: ``anatomical/``, ``calculate_distance/``,
   ``empirical_data/``, ``example_fittingresults/`` and
   ``virtual_dissection/``.

``fetch_egismail2026`` → ``<data>/eg__ismail2026``
   ``verb_evoked.npy`` and ``noise_evoked.npy`` (evoked MEG),
   ``emp_*_source.npy`` and ``sim_*_source.npy`` / ``sim_*_sensor.npy``
   (empirical and simulated time series), ``leadfield_3d.mat``,
   ``weights.csv`` (structural connectivity), ``distance.txt``, and
   ``info.pkl`` / ``info_nosubjinfo.pkl`` (MNE measurement info).

``fetch_eggriffiths2022`` → ``<data>/eg__griffiths2022``
   Downloaded as one zipped OSF folder. ``hagmann/`` holds the 66-region
   Hagmann connectome (``weights.txt``, ``tract_lengths.txt``,
   ``centres.txt``) and the paper's synthetic-data results; ``hcp/`` holds
   resting-state BOLD time series of HCP subjects
   (``<subject>_rfMRI_REST1_LR_..._ts.pkl``).

``fetch_egschaefer200sc`` → ``<data>/eg__schaefer200_sc``
   Downloaded from Google Drive as one zip, which needs the ``gdown``
   package (included in ``pip install "whobpyt[examples]"``). ``sc.npz``
   holds ``sc`` (200 subject connectomes, 200 × 200 each), the group
   ``template`` (200 × 200) and its ``mask``, the ``train`` (180) and
   ``test`` (20) subject split, and the HCP subject ``ids``. ``README.txt``
   describes them.


Using your own data
-------------------

To model your own recordings you need, in a consistent parcellation:

* a structural connectivity matrix (regions × regions);
* for EEG/MEG (``JansenRit``), a distance matrix (regions × regions), used
  to compute conduction delays, and a lead field matrix (channels × regions);
* the recording itself, as a channels × samples array (for fMRI, regions ×
  TRs).

These are plain NumPy arrays; no special file format is needed. See the
:doc:`/documentation/usage/cookbook` for how to prepare EEG with MNE and
fit it.
