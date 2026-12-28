"""PAHdb v4.00's records (``ames_suite.xml_index``), parsed once per test session for every module that needs them: the
parse takes ~33 s, and each module used to repeat it."""

import atexit
import os
import shutil
import tempfile

import pytest

_RECORDS = {}
_CACHE_DIR = []


def records():
    """The v4.00 records, or a skip when the dataset is not installed (no cache_dir: tests do not write to model data)."""
    if "v400" not in _RECORDS:
        from pycalima._datasets import DatasetUnavailable
        from pycalima.pahchem import ames_suite

        try:
            path = ames_suite.xml_path("pahdb-theoretical-v4-00")
        except DatasetUnavailable:
            pytest.skip("PAHdb v4.00 not installed")
        _RECORDS["v400"] = ames_suite.xml_index(path)
    return _RECORDS["v400"]


def cache_dir():
    """The pahchem table cache every test shares that builds Populations without testing the cache itself:
    ``$CALIMA_TEST_CACHE`` if set (a runner gives one fresh directory per run and commit to all its buckets: the keys
    must not be shared across commits), else one temporary directory per session, removed at exit (clean-up topic 9,
    A1). The writers are atomic (tmp + ``os.replace``), so parallel processes may share it. A test that monkeypatches
    what a stored table depends on must not pass it."""
    if not _CACHE_DIR:
        env = os.environ.get("CALIMA_TEST_CACHE")
        if env:
            os.makedirs(env, exist_ok=True)
            _CACHE_DIR.append(env)
        else:
            d = tempfile.mkdtemp(prefix="pahchem_test_cache_")
            atexit.register(shutil.rmtree, d, True)
            _CACHE_DIR.append(d)
    return _CACHE_DIR[0]
