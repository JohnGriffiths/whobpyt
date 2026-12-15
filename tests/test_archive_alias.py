"""The old package name ``whobpyt.depr`` still imports the archived paper code."""

import importlib
import warnings


def test_depr_alias_returns_archive_modules():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        old = importlib.import_module('whobpyt.depr.griffiths2022.rww')
    new = importlib.import_module('whobpyt.archive.griffiths2022.rww')
    assert old is new
    assert new.__spec__.name == 'whobpyt.archive.griffiths2022.rww'
