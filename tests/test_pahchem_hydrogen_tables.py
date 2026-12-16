"""pahchem.hydrogen_tables: the bin mixture and the pahchem-nd v1 round trip."""
from types import SimpleNamespace

import numpy as np
import pytest

from pycalima.pahchem import hydrogen_observables as ho
from pycalima.pahchem import hydrogen_tables as htab


def test_bin_tables_is_the_weighted_mean():
    rng = np.random.default_rng(0)
    per_mol = rng.random((3, 2, 4, len(ho.OBSERVABLES)))          # [g0, nh, mol, obs]
    w = np.array([1.0, 0.0, 2.0, 1.0])
    t = htab.bin_tables(per_mol, w)
    for i, k in enumerate(ho.OBSERVABLES):
        assert np.allclose(t[k], (per_mol[..., i] * w).sum(axis=-1) / w.sum())


def test_written_carbon_table_reads_back(isolated_env):
    from pycalima.solvers.table_io import read_pah_nd_table

    axes = {"log_g0": np.array([0.0, 1.0]), "log_nh": np.array([1.0, 2.0, 3.0]), "log_t": np.array([2.0]),
            "log_xe": np.array([-4.0, -3.0])}
    shape = tuple(len(axes[a]) for a in htab.AXES)
    carbon = np.geomspace(1e-14, 1e-8, int(np.prod(shape))).reshape(shape)
    carbon[0, 0, 0, 0] = 0.0                                       # no carbon loss: the floor
    tables = {k: np.zeros(shape) for k in ho.OBSERVABLES} | {"carbon": carbon}
    mols = [SimpleNamespace(name="a", nc=24, nh=12), SimpleNamespace(name="b", nc=32, nh=14)]
    htab.write_bin(isolated_env, "bin_test", axes, tables, mols, [1.0, 1.0], {"field": "Draine 1978"})
    ax, values = read_pah_nd_table(isolated_env / "bin_test_carbon.dat")
    for a, v in zip(htab.AXES, ax):
        assert np.allclose(v, axes[a])
    expect = np.where(carbon > 0, np.log10(np.maximum(0.5 * carbon, 1e-300)), htab.FLOOR)
    assert np.allclose(values, expect, atol=1e-6)
    d = np.load(isolated_env / "bin_test.npz")
    assert d["nc_mean"] == pytest.approx(28.0) and np.allclose(d["carbon"], carbon)


def test_default_field_has_the_environments_old_stars():
    """The tables' field defaults to ``Environment``'s old-star light (``optical_isrf`` 1, gas-coupling doc section 4d),
    not the 0 the builder had until 2026-11-25 (pahchem audit)."""
    from dataclasses import fields

    from pycalima.pahchem import hydrogen_tables as HT
    from pycalima.pahchem.baseline import Environment

    default = next(f.default for f in fields(Environment) if f.name == "optical_isrf")
    assert HT.OPTICAL_ISRF == default == 1.0
    assert HT.environment(0.0, 2.0, 2.0, -4.0).optical_isrf == default


def test_hydrogen_tables_stamp_written_and_checked(isolated_env):
    """F-1 (clean-up topic 5b): every written table carries the pahchem-hydrogen v2 stamp, a code version and a hash of
    every Params field, in the .dat header and the npz; ``read_bin`` accepts it for the same Params and raises for other
    Params (a changed default included), another optical_isrf, other threshold_shifts tables (review R3) or an
    unstamped (older) npz."""
    from dataclasses import replace

    axes = {"log_g0": np.array([0.0]), "log_nh": np.array([2.0]), "log_t": np.array([2.0]), "log_xe": np.array([-4.0])}
    tables = {k: np.ones((1, 1, 1, 1)) for k in ho.OBSERVABLES}
    mols = [SimpleNamespace(name="a", nc=24, nh=12)]
    p = htab.default_params(superh_levels=8)
    htab.write_bin(isolated_env, "b", axes, tables, mols, [1.0], {"field": "Draine 1978"}, p)
    first = (isolated_env / "b_carbon.dat").read_text().splitlines()[0]
    line, keys = htab.stamp(p)
    assert first == line and first.startswith(f"# pahchem-hydrogen v{htab.STAMP_VERSION}; pycalima ")
    assert keys["params_hash"] in first and "superh_levels" in keys["params_repr"]
    d = htab.read_bin(isolated_env / "b.npz", p)
    assert int(d["stamp_version"]) == 2 and np.allclose(d["carbon"], 1.0)
    for other in (htab.default_params(), replace(p, h_superh_ds=12.0)):
        with pytest.raises(ValueError, match="rebuild"):
            htab.read_bin(isolated_env / "b.npz", other)
    with pytest.raises(ValueError, match="rebuild"):                  # built with optical_isrf 1, read for 0
        htab.read_bin(isolated_env / "b.npz", p, optical_isrf=0.0)
    from pycalima.pahchem import threshold_shifts as ts
    drift = dict(ts.DRIFT)
    ts.DRIFT[(3, 0)] = (0.0, 0.0)                                     # a table built before topic 5b item H
    try:
        with pytest.raises(ValueError, match="rebuild"):
            htab.read_bin(isolated_env / "b.npz", p)
    finally:
        ts.DRIFT.clear()
        ts.DRIFT.update(drift)
    np.savez(isolated_env / "old.npz", carbon=np.ones(1))
    with pytest.raises(ValueError, match="no pahchem-hydrogen v2 stamp"):
        htab.read_bin(isolated_env / "old.npz", p)
