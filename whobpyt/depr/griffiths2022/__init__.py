"""Original model code for Griffiths et al. (2022).

Griffiths JD, Wang Z, Ather SH, Momi D, Rich S, Diaconescu A, McIntosh AR,
Shen K. "Deep Learning-Based Parameter Estimation for Neurophysiological
Models of Neuroimaging Data." bioRxiv (2022). doi:10.1101/2022.05.19.492664

This is the code used in the paper, kept so that the example
:ref:`ex-griffiths2022` reproduces its results. It predates and differs from
the current WhoBPyT API.

Modules
-------
rww
    PyTorch reduced Wong-Wang (RWW) model with BOLD output (``RNNWWD``) and
    its fitting class (``Model_fitting``).
rww_numpy
    NumPy RWW simulator (``WWD_test``) used to make synthetic data.
bifurcation
    Fixed-point and stability analysis of a single RWW node.
data
    Loader for the legacy HCP time series files.
"""
