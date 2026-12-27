"""pahchem's UV absorption cross sections (``photo.sigma_uv``): Berne+22's Malloci average (the default 2026-10-26 to 2026-10-31) and the
library that replaced it (``test_pahchem_uvlib.py``).

These need the fetched ``malloci2007-spectra`` (``calima-fetch-data fetch malloci2007-spectra``) and skip without it.
"""

from dataclasses import replace

import numpy as np
import pytest

from pycalima.pahchem import photo, population
from pycalima.pahchem.baseline import Params

E = np.linspace(1.0, 40.0, 781)


@pytest.fixture(autouse=True)
def _malloci():
    from pycalima._datasets import DatasetUnavailable
    from pycalima.pahchem import malloci2007

    try:
        malloci2007.spectra()
    except DatasetUnavailable:
        pytest.skip("malloci2007-spectra not fetched (calima-fetch-data fetch malloci2007-spectra)")


def test_default_is_the_octopus_library_and_the_malloci_average_stays_selectable():
    from pycalima.pahchem import uvlib
    if not uvlib.default_path().exists():
        pytest.skip("external_data/pahchem/pah_uv_library.npz is not bundled")
    assert Params().uv_cross_section == "octopus_library"
    assert np.array_equal(photo.sigma_uv(54, 0, E), uvlib.sigma_library(54, 0, E))
    assert np.array_equal(photo.sigma_uv(54, 0, E, "malloci_average"), photo.sigma_malloci_average(54, 0, E))
    assert not np.array_equal(photo.sigma_uv(54, 0, E), photo.sigma_uv(54, 0, E, "malloci_average"))
    assert np.array_equal(photo.sigma_uv(54, 0, E, "li_draine"), photo.sigma_li_draine(54, 0, E))
    with pytest.raises(ValueError):
        photo.sigma_uv(54, 0, E, "nope")


@pytest.mark.parametrize("z", [-1, 0, 1, 2])
def test_malloci_average_scales_with_n_c_inside_and_is_li_draine_outside(z):
    lo, hi = photo.MALLOCI_AVERAGE_RANGE_EV
    inside = (E >= lo) & (E <= hi)
    a, b = photo.sigma_malloci_average(54, z, E), photo.sigma_malloci_average(108, z, E)
    assert np.allclose(b[inside], 2.0 * a[inside])
    assert np.array_equal(a[~inside], photo.sigma_li_draine(54, z, E)[~inside])


@pytest.mark.parametrize("z", [-1, 0, 1, 2])
def test_malloci_average_lies_within_its_molecules(z):
    """The per-C mean sits between the per-C extremes of the nine molecules, at every energy inside the range."""
    from pycalima.pahchem import malloci2007

    spec = malloci2007.spectra()
    lo, hi = photo.MALLOCI_AVERAGE_RANGE_EV
    e = E[(E >= lo) & (E <= hi)]
    per_c = np.array([np.interp(e, *spec[m]["sigma"][z]) / spec[m]["nc"] for m in photo.MALLOCI_AVERAGE_MOLECULES])
    avg = photo.sigma_malloci_average(1, z, e)
    assert np.all(avg >= per_c.min(axis=0) * (1 - 1e-12)) and np.all(avg <= per_c.max(axis=0) * (1 + 1e-12))


def test_trications_take_the_dication_average():
    assert np.array_equal(photo.sigma_malloci_average(96, 3, E), photo.sigma_malloci_average(96, 2, E))


def test_malloci_molecule_takes_the_nearest_computed_charge_and_scales():
    from pycalima.pahchem import malloci2007

    # coronene's served anion file is C54H18-'s (left out): the anion takes the neutral
    assert np.array_equal(photo.sigma_malloci_molecule("coronene", -1, E), photo.sigma_malloci_molecule("coronene", 0, E))
    e, s = malloci2007.sigma_of("circumcoronene", 1)
    assert np.allclose(photo.sigma_malloci_molecule("circumcoronene", 1, E, nc=96),
                       96 / 54 * np.interp(E, e, s, left=0.0, right=0.0))


#: the basis keys of a synthetic C24H12 at Z = 0, +1 in a 40 000 K Kurucz field, for Params() and
#: Params(uv_cross_section="li_draine"); with ``c2h2_peri=None`` (BASE_KEYS_NO_PERI) and "trinquier17", topic 6's tuple
#: (BASE_KEYS_TOPIC6), at Z = +1. Topics 2-8 and topic 7's "dft" C2H2 law moved them in turn (their history is in git).
#: Clean-up topic 9 moves all of them: B1's physics salt and the Li & Draine model in every key, C1 and review R3
#: (BASIS_VERSION 18, 19). Recomputed at the merge of pahchem/cleanup 8ddf033 into pc/09-numerics.
BASE_KEYS = {("default", 0): "dee006c01b2da70efe91", ("default", 1): "9228b4657e0693f993e9",
             ("li_draine", 0): "d93a4276c8586a6c2c97", ("li_draine", 1): "46aad740f13989b4a8db"}
BASE_KEYS_NO_PERI = {("default", 1): "3d5bde0978cd73314353", ("li_draine", 1): "bdb87be5bfaaa68e86eb"}
BASE_KEYS_TOPIC6 = {("default", 1): "d74f7642e5381c6a35d0", ("li_draine", 1): "775c70fc53d654077483"}


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_li_draine_bases_key_their_cross_section():
    """The inputs always carry the cross section (clean-up topic 2), and since clean-up topic 9 (B1, C3) so do the keys:
    a Li & Draine input keys apart from the default's and from the same input without it (until then
    ``population._key_inputs`` left Li & Draine's out, so that bases stored before 2026-10-26 kept their keys)."""
    sp = {z: _species(z) for z in (0, 1)}
    mol = population.Molecule("x", 24, 12, {"solo": 0, "duo": 12, "trio": 0, "quartet": 0}, sp, {0: 0, 1: 0}, 7.2,
                              ionisation_ev={0: 7.2, 1: 11.0})
    for name, p in (("default", Params()), ("li_draine", Params(uv_cross_section="li_draine"))):
        for z in (0, 1):
            inp = population._basis_inputs(mol, z, ("kurucz", 40000), 100.0, 21.5 * 8065.54, p)
            assert population._basis_key(inp) == BASE_KEYS[(name, z)], (name, z)
            if name == "li_draine":                  # keyed apart from the same input without it (topic 9, B1, C3)
                bare = {k: v for k, v in inp.items() if k != "uv_cross_section"}
                assert population._basis_key(bare) not in (BASE_KEYS[(name, z)], BASE_KEYS[("default", z)])
        q = replace(p, c2h2_peri=None)
        assert population._basis_key(population._basis_inputs(mol, 1, ("kurucz", 40000), 100.0, 21.5 * 8065.54, q)) \
            == BASE_KEYS_NO_PERI[(name, 1)], name
        q = replace(p, c2h2_peri="trinquier17")
        assert population._basis_key(population._basis_inputs(mol, 1, ("kurucz", 40000), 100.0, 21.5 * 8065.54, q)) \
            == BASE_KEYS_TOPIC6[(name, 1)], name


def test_li_draine_params_warn():
    with pytest.warns(DeprecationWarning):
        Params(uv_cross_section="li_draine")


def test_the_builders_require_the_cross_section():
    """No builder defaults to Li & Draine any more (clean-up topic 2, A3): leaving the cross section out raises."""
    with pytest.raises(TypeError):
        population.absorption_sigma(24, 0, population.E_PH)
    mol = population.Molecule("x", 24, 12, {"solo": 0, "duo": 12, "trio": 0, "quartet": 0},
                              {0: _species()}, {0: 0}, 7.2)
    inp = population._basis_inputs(mol, 0, ("draine",), 200.0, 16.0 * 8065.54, Params())
    del inp["uv_cross_section"]
    with pytest.raises(TypeError):
        population.build_state_basis(**inp)


def _species(z=0):
    from pycalima.pahchem.molecule import PAHSpecies

    # a synthetic C24H12 mode set (3N - 6 = 102): 12 CH stretches, 12 CH in-plane, 12 out-of-plane, 66 skeletal
    f = np.concatenate([np.full(12, 3050.0), np.full(12, 1150.0), np.full(12, 850.0), np.geomspace(60.0, 1600.0, 66)])
    return PAHSpecies(24, 12, z, f, np.full(f.size, 1.0), "test")
