"""Molecules, modes and the vibrational cascade (clean-up topic 1): invariants of the library, the mode sets and the
factors on the Einstein A.

The PAHdb v4.00 tests need the v4.00 dataset (``pahdb-theoretical-v4-00``) and skip without it; the mode-file tests need
``model_data/PAH_states/``.
"""

import numpy as np
import pytest

from pycalima.pahchem import allain96, population
from pycalima.pahchem.baseline import Params, scaled_einstein_a
from pycalima.pahchem.molecule import CH_STRETCH_CM, PAHSpecies

_CACHE = {}


def _records():
    from pycalima import _paths
    from pycalima._datasets import DatasetUnavailable
    from pycalima.pahchem import ames_suite

    if "records" not in _CACHE:
        try:
            _CACHE["records"] = ames_suite.xml_index(ames_suite.xml_path("pahdb-theoretical-v4-00"),
                                                     _paths.get_model_data_dir() / "pahchem_pahdb_index")
        except DatasetUnavailable:
            pytest.skip("PAHdb v4.00 not installed")
    return _CACHE["records"]


def _v400(**kw):
    key = ("v400",) + tuple(sorted(kw.items()))
    if key not in _CACHE:
        _CACHE[key] = population.library_v400(_records(), **kw)
    return _CACHE[key]


def _sample(lib, n=20):
    """Every len/n-th molecule: a spread over N_C for the laptop (the full library on megatron's suite run is the same
    test with n = len)."""
    return lib[:: max(1, len(lib) // n)]


@pytest.fixture
def pah_states(model_data):
    states = model_data / "PAH_states"
    if not (states / "C24H12_0.dat").exists():
        pytest.skip("model_data/PAH_states/ has no PAHdb mode files")
    return states


# -- A1: allain96's stable sort -----------------------------------------------------------------------------------------
def test_allain_strip_breaks_ties_by_mode_order(pah_states):
    """``allain96.strip_h_modes`` drops, among equally intense modes, the first in mode order (as ``PAHSpecies.stripped``),
    so the kept modes are the same on every machine and for every call."""
    windows = ((2900.0, 3200.0), (1000.0, 1350.0), (650.0, 1000.0))
    for name in ("C24H12_0", "C54H18_0"):
        sp = PAHSpecies.from_states_file(pah_states / f"{name}.dat")
        f, a = np.asarray(sp.freqs_cm, float), np.asarray(sp.einstein_a, float)
        for n in (1, 2, 3):
            keep = np.ones(f.size, bool)
            ties = False
            for lo, hi in windows:
                cand = np.nonzero(keep & (f >= lo) & (f < hi))[0]
                ties |= np.unique(a[cand]).size < cand.size
                keep[cand[np.lexsort((cand, a[cand]))[:n]]] = False             # by intensity, then mode order
            assert ties
            got = allain96.strip_h_modes(sp, sp.nh - n)
            np.testing.assert_array_equal(got.freqs_cm, f[keep])
            np.testing.assert_array_equal(allain96.strip_h_modes(sp, sp.nh - n).einstein_a, got.einstein_a)


# -- A2: the charge ladder built outward from Z = 0 ---------------------------------------------------------------------
def test_v400_ladder_survives_an_unusable_anion_step():
    """A group whose -1 -> 0 step has no threshold (here: the anion's basis unknown, and too few molecules for a fit)
    loads with the ladder 0 ... +k and no EA, the cation side intact. Before, the loop from the anion up stopped there
    and the neutral -> cation threshold was a KeyError."""
    lib = _v400()
    mol = next(m for m in lib if m.name == "C24H12 (18)")
    assert min(mol.charges) == -1
    uids = set(mol.uids.values())
    recs = [dict(r) for r in _records() if r["uid"] in uids]
    whole = population.library_v400(recs)
    assert len(whole) == 1 and whole[0].ionisation_ev == mol.ionisation_ev        # the group alone: the same ladder
    for r in recs:
        if r["charge"] == -1:
            r["basis"] = "?"
    cut = population.library_v400(recs)
    assert len(cut) == 1
    m = cut[0]
    assert m.charges == tuple(range(0, max(mol.charges) + 1))
    assert m.ionisation_ev.get(-1) is None and m.ea_ev is None
    assert {z: m.ionisation_ev[z] for z in m.charges[:-1]} == {z: mol.ionisation_ev[z] for z in m.charges[:-1]}


def test_v400_ladders_are_contiguous_with_a_threshold_per_step():
    for m in _v400():
        zs = m.charges
        assert zs[0] <= 0 < zs[-1] and zs == tuple(range(zs[0], zs[-1] + 1))
        assert sorted(m.ionisation_ev) == list(zs[:-1])


# -- A3: one C-H stretch window -----------------------------------------------------------------------------------------
def test_ch_stretch_window_holds_the_n_h_aromatic_stretches():
    """On every sampled library state the modes in [2600, 3200) are those in [2900, 3200], N_H of them, so the shared
    window changed nothing for the intact library; ``stripped(n)`` removes N_H - n of them."""
    lo, hi = CH_STRETCH_CM
    for m in _sample(_v400()):
        for z, sp in m.species.items():
            f = np.asarray(sp.freqs_cm)
            new, old = (f >= lo) & (f < hi), (f >= 2900.0) & (f <= 3200.0)
            assert np.array_equal(new, old) and new.sum() == sp.nh, (m.name, z)
            for n in (1, 2, 3):
                g = np.asarray(sp.stripped(sp.nh - n).freqs_cm)
                assert ((g >= lo) & (g < hi)).sum() == sp.nh - n
            p = Params(stretch_scale=0.5)
            closed = sp.einstein_a * np.where((f >= lo) & (f <= hi), 0.5, 1.0)       # the scale's window before
            np.testing.assert_array_equal(scaled_einstein_a(sp, p), closed)


def test_stripped_removes_aliphatic_stretches_too():
    """With ``include_superh``, the aliphatic C-H stretches (2700-2900 cm^-1) are in the shared window: ``stripped``
    removes one C-H stretch per missing H from the aromatic and aliphatic ones together, and the scale reaches them."""
    lo, hi = CH_STRETCH_CM
    aliph = [m for m in _v400(include_superh=True) if m.edges.get("aliphatic", 0) > 0
             and np.any((m.species[0].freqs_cm >= lo) & (m.species[0].freqs_cm < 2900.0))]
    assert aliph
    for m in aliph[:5]:
        sp = m.species[0]
        f = np.asarray(sp.freqs_cm)
        win = (f >= lo) & (f < hi)
        for n in (1, 3):
            s = sp.stripped(sp.nh - n)
            g = np.asarray(s.freqs_cm)
            assert ((g >= lo) & (g < hi)).sum() == win.sum() - n
            a_win = np.asarray(s.einstein_a)[(g >= lo) & (g < hi)].sum()
            assert a_win == pytest.approx(sp.einstein_a[win].sum() * (sp.nh - n) / sp.nh, rel=1e-12)


# -- A4: ir_scale in one place ------------------------------------------------------------------------------------------
def test_ir_scale_acts_once_on_every_einstein_a(pah_states):
    sp = PAHSpecies.from_states_file(pah_states / "C24H12_1.dat")
    f = np.asarray(sp.freqs_cm)
    win = (f >= CH_STRETCH_CM[0]) & (f < CH_STRETCH_CM[1])
    base = scaled_einstein_a(sp, Params())
    np.testing.assert_array_equal(scaled_einstein_a(sp, Params(ir_scale=3.0)), 3.0 * base)
    both = scaled_einstein_a(sp, Params(ir_scale=3.0, stretch_scale=0.5))
    np.testing.assert_allclose(both[~win], 3.0 * base[~win], rtol=1e-15)
    np.testing.assert_allclose(both[win], 1.5 * base[win], rtol=1e-15)


def test_baseline_applies_ir_scale_once(pah_states):
    """BaselineModel's cascades at ir_scale = 3 hold 3x the IR rates of ir_scale = 1: the factor acts once, through
    ``scaled_einstein_a`` (it was also multiplied in at the two cascades before, which this would double)."""
    from pycalima.pahchem.baseline import BaselineModel

    sp = PAHSpecies.from_states_file(pah_states / "C24H12_0.dat")
    one = BaselineModel("C24", sp, Params(de_cm=400.0, e_max_ev=20.0))
    three = BaselineModel("C24", sp, Params(de_cm=400.0, e_max_ev=20.0, ir_scale=3.0))
    k1, k3 = one._cascade(12)[1].k_modes, three._cascade(12)[1].k_modes
    np.testing.assert_allclose(k3, 3.0 * k1, rtol=1e-12)


def test_population_honours_ir_scale_and_closes_the_energy():
    mol = next(m for m in _v400() if m.name == "C24H12 (18)")
    shape = ("draine",)
    pops = {s: population.Population([mol], {"all": (1.0, 1e4)}, params=Params(ir_scale=s)) for s in (1.0, 2.0)}
    keys = {s: population._basis_key(population._basis_inputs(p.library[0], 1, shape, p.de_cm, p.e_max_cm, p.p))
            for s, p in pops.items()}
    assert keys[1.0] != keys[2.0]
    b = pops[2.0].basis(mol, 1, shape)
    assert b.emitted.sum() == pytest.approx(b.absorbed + b.recombination, rel=1e-3)
    assert b.k_h[0] < pops[1.0].basis(mol, 1, shape).k_h[0]                       # faster IR cooling: less H loss


# -- A5: Population rejects the BaselineModel-only grid fields ----------------------------------------------------------
def test_population_rejects_baseline_grid_fields():
    mol = next(m for m in _v400() if m.name == "C24H12 (18)")
    population.Population([mol], {"all": (1.0, 1e4)})
    for over in ({"de_cm": 600.0}, {"e_max_ev": 30.0}):
        with pytest.raises(ValueError, match="BaselineModel"):
            population.Population([mol], {"all": (1.0, 1e4)}, params=Params(**over))


# -- B: PAHdb data QC ---------------------------------------------------------------------------------------------------
def test_v400_states_pass_the_qc():
    """No state of the QC'd library has a mode at or above QC_MAX_FREQ_CM, nor a giant mode carrying most of its 1000 K
    IR power; the stand-ins copy computed states, so they pass too."""
    from pycalima.pahchem import cooling

    for sup in (False, True):
        for m in _v400(include_superh=sup):
            for sp in m.species.values():
                f, a = np.asarray(sp.freqs_cm), np.asarray(sp.einstein_a)
                assert f.max() < population.QC_MAX_FREQ_CM
                intensity = a / (1.2512e-7 * f**2)
                p = f * cooling.thermal_mode_rates(f, a, population.QC_SHARE_T_K)
                i = np.argmax(intensity)
                assert not (intensity[i] > population.QC_GIANT_KM_MOL and p[i] / p.sum() > population.QC_GIANT_SHARE)


def test_qc_rule_reproduces_the_drop_list():
    """The records the rule drops from the QC-off library (both selections) are V400_QC_DROPPED; qc="off" restores them,
    and "drop" removes exactly the molecules whose neutral or cation failed, truncating the others' ladders."""
    by_uid = {r["uid"]: r for r in _records()}
    seen = set()
    for sup in (False, True):
        off = _v400(include_superh=sup, qc="off")
        for m in off:
            seen |= {u for u in m.uids.values() if population.qc_reason(by_uid[u])}
        on = {m.name: m for m in _v400(include_superh=sup)}
        for m in off:
            bad = {z for z, u in m.uids.items() if u in population.V400_QC_DROPPED}
            if bad & {0, 1}:
                assert m.name not in on
            elif bad:
                kept = on[m.name]
                assert not bad & set(kept.uids) and set(kept.uids) < set(m.uids)
            else:
                assert on[m.name].uids == m.uids
    assert seen == set(population.V400_QC_DROPPED)
    assert len(_v400(qc="off")) - len(_v400()) == 7                    # C98H28 (565) and six giant-mode cations
