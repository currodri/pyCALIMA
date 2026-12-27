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
#: Params(uv_cross_section="li_draine"). Until clean-up topic 2 E2 they were those computed at the clean-up base 9ab7788
#: (16641d0dfa47b7698b62, 0f735ac83499f5e26a5b, 63b6ea86a81902cf9d18, d00d1ba0b6fbef9603f8: topic 2's other changes
#: kept every key); E2's photon grid from 0.5 eV (BASIS_VERSION 14, E_PH) changes all of them, these are its. Clean-up
#: topic 6, E2: the pericondensed C2H2 channel (``Params.c2h2_peri``, on by default) enters this quartet-free molecule's
#: Z = +1 inputs, so its Z = +1 keys move; with ``c2h2_peri=None`` they are E2's of topic 2 (BASE_KEYS_NO_PERI).
#: Clean-up topic 8 moves all of them again, not by J1 (``uv_model_key`` of the default "octopus" near-IR is the old key):
#: B1 (E_DEP's node below E_PH_MIN_EV, BASIS_VERSION 15), E1 (16) and review M1 (17, ``StateBasis.sink_total``), then
#: E2's default ``loss_products="sequential"`` (the inputs carry the sinks; with "cold" the keys are those of M1:
#: e1991881d3dfcf6c92d9, da9c453b48af54151215, b44464eae4b028a1848b, 764b6f058ca60419cd66; 08cc658b96dbb779cc06,
#: 0af75d4d2d230bdf99e6). Topic 7 follow-up 2: the "dft" law (8.05 eV / 70 at C24) moves the Z = +1 keys again;
#: "trinquier17", topic 6's tuple, keeps topic 8's Z = +1 keys (BASE_KEYS_TOPIC6)
BASE_KEYS = {("default", 0): "5e2f08214fef36603f1b", ("default", 1): "f124ce9e58f35fb0c27e",
             ("li_draine", 0): "bce9c9aa8db375e42c51", ("li_draine", 1): "cde626d61bc4b0ffb2ca"}
BASE_KEYS_NO_PERI = {("default", 1): "2ca582ec8229c0d5c5f3", ("li_draine", 1): "de7a3ac409ee79801786"}
BASE_KEYS_TOPIC6 = {("default", 1): "ac066d354b3faefe4e7c", ("li_draine", 1): "b53b07fe60757d60129a"}


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_li_draine_bases_keep_their_cache_keys():
    """The inputs always carry the cross section (clean-up topic 2), but the keys leave Li & Draine's out
    (``population._key_inputs``): a Li & Draine input keys as the same input without it, as before 2026-10-26. The keys
    are pinned (BASE_KEYS): topic 2 changed none until E2, which changed all; topic 8 changed all (B1, E1, review M1, the sequential default)."""
    sp = {z: _species(z) for z in (0, 1)}
    mol = population.Molecule("x", 24, 12, {"solo": 0, "duo": 12, "trio": 0, "quartet": 0}, sp, {0: 0, 1: 0}, 7.2,
                              ionisation_ev={0: 7.2, 1: 11.0})
    for name, p in (("default", Params()), ("li_draine", Params(uv_cross_section="li_draine"))):
        for z in (0, 1):
            inp = population._basis_inputs(mol, z, ("kurucz", 40000), 100.0, 21.5 * 8065.54, p)
            assert population._basis_key(inp) == BASE_KEYS[(name, z)], (name, z)
            if name == "li_draine":
                bare = {k: v for k, v in inp.items() if k != "uv_cross_section"}
                assert population._basis_key(bare) == BASE_KEYS[(name, z)]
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
