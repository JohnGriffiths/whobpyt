"""Code written against whobpyt 0.1 still imports.

MODULES is every module of the 0.1 package (the ``main`` branch before the
overhaul), under its old name; NAMES is everything the 0.1 examples import.
The 0.1 examples themselves are kept in ``examples/legacy`` and run unchanged.
"""

import importlib
import warnings

import pytest

# These import models that were deleted before 0.1 (whobpyt.datatypes.AbstractLoss,
# whobpyt.models.optimization, ...), so they failed to import in 0.1 as well.
BROKEN_IN_01 = pytest.mark.xfail(raises=ImportError, strict=True,
                                 reason="already broken in whobpyt 0.1")

MODULES = [
    "whobpyt",
    "whobpyt.datasets",
    "whobpyt.datasets.dataload",
    "whobpyt.datasets.fetchers",
    "whobpyt.datasets.generators",
    "whobpyt.datatypes",
    "whobpyt.datatypes.abstract_fitting",
    "whobpyt.datatypes.abstract_loss",
    "whobpyt.datatypes.abstract_measurement_model",
    "whobpyt.datatypes.abstract_neural_model",
    "whobpyt.datatypes.abstract_params",
    "whobpyt.datatypes.outputs",
    "whobpyt.datatypes.parameter",
    "whobpyt.datatypes.timeseries",
    "whobpyt.depr",
    "whobpyt.depr.data",
    "whobpyt.depr.euclidean_distance",
    "whobpyt.depr.fit",
    "whobpyt.depr.ismail2026",
    "whobpyt.depr.ismail2026.jansen_rit",
    "whobpyt.depr.models",
    "whobpyt.depr.momi2023",
    "whobpyt.depr.momi2023.bar_plot",
    "whobpyt.depr.momi2023.jansen_rit",
    "whobpyt.depr.momi2023.pci",
    "whobpyt.depr.momi2025",
    "whobpyt.depr.momi2025.jansen_rit",
    "whobpyt.depr.objective",
    "whobpyt.depr.viz",
    "whobpyt.functions",
    "whobpyt.functions.arg_type_check",
    "whobpyt.functions.pytorch_funs",
    "whobpyt.models",
    "whobpyt.models.jansen_rit",
    "whobpyt.models.jansen_rit.jansen_rit",
    "whobpyt.optimization",
    "whobpyt.optimization.cost_FC",
    "whobpyt.optimization.cost_Mean",
    "whobpyt.optimization.cost_PSD",
    "whobpyt.optimization.cost_TS",
    "whobpyt.optimization.custom_cost_JR",
    pytest.param("whobpyt.optimization.custom_cost_LIN", marks=BROKEN_IN_01),
    pytest.param("whobpyt.optimization.custom_cost_RWW", marks=BROKEN_IN_01),
    pytest.param("whobpyt.optimization.custom_cost_mmRWW2", marks=BROKEN_IN_01),
    "whobpyt.run",
    "whobpyt.run.batch_fitting",
    "whobpyt.run.custom_fitting",
    "whobpyt.run.model_fitting",
    "whobpyt.visualization",
    "whobpyt.visualization.plotting",
]

NAMES = {
    "whobpyt.datatypes": ["Parameter", "Timeseries"],
    "whobpyt.models.jansen_rit": ["JansenRitModel", "JansenRitParams"],
    "whobpyt.optimization.custom_cost_JR": ["CostsJR"],
    "whobpyt.run": ["ModelFitting"],
    "whobpyt.datasets.fetchers": ["fetch_egmomi2023", "fetch_egmomi2025",
                                  "fetch_egismail2026", "fetch_egtmseeg"],
    "whobpyt.depr.momi2023.jansen_rit": ["ParamsJR", "Model_fitting", "RNNJANSEN",
                                         "Costs", "OutputNM"],
    "whobpyt.depr.momi2023.pci": [
        "calc_PCIst", "dimensionality_reduction", "calc_snr", "get_svd", "apply_svd",
        "state_transition_quantification", "recurrence_matrix", "distance2transition",
        "distance2recurrence", "diff_matrix", "calc_maxdim", "dimension_embedding",
        "preprocess_signal", "avgreference", "undersample_signal", "baseline_correct",
        "get_time_index", "bar_plot", "spider_plot"],
    "whobpyt.depr.momi2025.jansen_rit": ["par", "Recording", "method_arg_type_check",
                                         "dataloader", "RNNJANSEN", "ParamsJR", "CostsJR",
                                         "Model_fitting"],
    "whobpyt.depr.ismail2026.jansen_rit": ["ParamsModel", "RNNJANSEN", "Model_fitting",
                                           "dataloader"],
}


@pytest.fixture(autouse=True)
def _quiet_rename_warning():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "whobpyt.depr has been renamed", FutureWarning)
        yield


@pytest.mark.parametrize("name", MODULES)
def test_old_module_imports(name):
    importlib.import_module(name)


@pytest.mark.parametrize("module", sorted(NAMES))
def test_names_used_by_old_examples(module):
    mod = importlib.import_module(module)
    missing = [n for n in NAMES[module] if not hasattr(mod, n)]
    assert not missing


@pytest.mark.parametrize("sub", ["momi2023.jansen_rit", "momi2025.jansen_rit",
                                 "ismail2026.jansen_rit", "models", "fit"])
def test_depr_and_archive_are_the_same_module(sub):
    assert (importlib.import_module("whobpyt.depr." + sub)
            is importlib.import_module("whobpyt.archive." + sub))
