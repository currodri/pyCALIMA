"""Molecules, modes and the vibrational cascade (clean-up topic 1): invariants of the library, the mode sets and the
factors on the Einstein A.

The PAHdb v4.00 tests need the v4.00 dataset (``pahdb-theoretical-v4-00``) and skip without it; the mode-file tests need
``model_data/PAH_states/``.
"""

from dataclasses import replace

import numpy as np
import pytest

from pycalima.pahchem import allain96, population
from pycalima.pahchem.baseline import Params, scaled_einstein_a
from pycalima.pahchem.molecule import CH_STRETCH_CM, PAHSpecies

_CACHE = {}


def _cache_dir():
    """The session's shared table cache (``v400_records.cache_dir``, clean-up topic 9, A1)."""
    import v400_records

    return v400_records.cache_dir()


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
    pops = {s: population.Population([mol], {"all": (1.0, 1e4)}, params=Params(ir_scale=s, loss_products="cold"), cache_dir=_cache_dir())
            for s in (1.0, 2.0)}                                                    # sink-free bases
    keys = {s: population._basis_key(population._basis_inputs(p.library[0], 1, shape, p.de_cm, p.e_max_cm, p.p))
            for s, p in pops.items()}
    assert keys[1.0] != keys[2.0]
    b = pops[2.0].basis(mol, 1, shape)
    assert b.emitted.sum() == pytest.approx(b.absorbed + b.recombination, rel=1e-3)
    assert b.ladder_h[0][0] < pops[1.0].basis(mol, 1, shape).ladder_h[0][0]       # faster IR cooling: less H loss


# -- A5: Population rejects the BaselineModel-only grid fields ----------------------------------------------------------
def test_population_rejects_baseline_grid_fields():
    mol = next(m for m in _v400() if m.name == "C24H12 (18)")
    population.Population([mol], {"all": (1.0, 1e4)}, cache_dir=_cache_dir())
    for over in ({"de_cm": 600.0}, {"e_max_ev": 30.0}):
        with pytest.raises(ValueError, match="BaselineModel"):
            population.Population([mol], {"all": (1.0, 1e4)}, params=Params(**over), cache_dir=_cache_dir())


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


# -- C1: recurrent fluorescence wired through the population (nothing switched on) --------------------------------------
def _coronene_cation_inputs(levels=()):
    from pycalima.pahchem import dos

    mol = population.extend_ladder(next(m for m in _v400() if m.name == "C24H12 (18)"))
    inp = population._basis_inputs(mol, 1, ("draine",), 100.0, 21.5 * dos.CM_PER_EV,
                                   Params(loss_products="cold"))        # sink-free (the default is sequential since topic 8)
    assert "rf_levels" not in inp                                        # the default (malloci07) gives none
    return mol, (inp | {"rf_levels": levels}) if levels else inp


def _malloci_coronene_cation():
    from pycalima._datasets import DatasetUnavailable
    from pycalima.pahchem import photo

    try:
        return photo.rf_levels(24, 1, "malloci07", "coronene")
    except DatasetUnavailable:
        pytest.skip("malloci2007-spectra not installed")


def test_population_rf_closes_the_energy_and_lowers_h_loss():
    """Malloci's coronene+ levels injected into C24H12+'s basis: emitted IR + RF power = absorbed + recombination,
    the ladder's H loss with RF <= without at every G0 node and well below it at G0 = 1 (the retired StateBasis.k_h gave
    0.47 there, as the code review's c05 found; ladder_h[0], which competes with H2/C2H2 loss, gives 0.565: a check
    within 0.03), and the ladder's states close too."""
    levels = _malloci_coronene_cation()
    _, plain = _coronene_cation_inputs()
    _, with_rf = _coronene_cation_inputs(levels)
    b0, b1 = population.build_state_basis(**plain), population.build_state_basis(**with_rf)
    assert b0.rf_power == 0.0 and b1.rf_power > 0.0
    for b in (b0, b1):
        assert b.emitted.sum() + b.rf_power == pytest.approx(b.absorbed + b.recombination, rel=1e-3)
        for e, r in zip(b.ladder_emitted, b.ladder_rf_power):
            assert e.sum() + r == pytest.approx(b.absorbed + b.recombination, rel=1e-3)
    assert np.all(b1.ladder_h <= b0.ladder_h * (1 + 1e-12))
    i1 = list(population.K_H_G0_GRID).index(1.0)                 # the state's own H loss (StateBasis.k_h until topic 9 C1)
    assert b1.ladder_h[0][i1] / b0.ladder_h[0][i1] == pytest.approx(0.57, abs=0.03)       # review R11: 0.565
    assert population._basis_key(with_rf) != population._basis_key(plain)


def test_states_without_levels_are_unchanged_by_the_rf_flag():
    """With no levels (the default source names no library molecule) the inputs, the key and the basis are the same with
    and without ``recurrent_fluorescence``; the population does not warn (RF off at the default is by design)."""
    from pycalima.pahchem import dos

    mol = population.extend_ladder(next(m for m in _v400() if m.name == "C24H12 (18)"))
    on = population._basis_inputs(mol, 1, ("draine",), 100.0, 21.5 * dos.CM_PER_EV, Params())
    off = population._basis_inputs(mol, 1, ("draine",), 100.0, 21.5 * dos.CM_PER_EV, Params(recurrent_fluorescence=False))
    assert population._basis_key(on) == population._basis_key(off)
    a, b = population.build_state_basis(**on), population.build_state_basis(**off)
    np.testing.assert_array_equal(a.emitted, b.emitted)
    np.testing.assert_array_equal(a.ladder_h, b.ladder_h)
    population._NO_RF_WARNED.clear()
    import warnings

    with warnings.catch_warnings():                      # population RF off at the default is by design: no warning
        warnings.simplefilter("error")
        population.Population([mol], {"all": (1.0, 1e4)}, cache_dir=_cache_dir())


def test_ion_responses_with_levels_above_their_grid():
    """uvlib levels on C24H12's cations: the ("ion", shape) responses, whose grids stop near 1.8 eV below most levels,
    run (a level above the grid raised in ``cooling.recurrent_fluorescence_rates`` before 2026-12-13); their IR power
    closes on the deposit to the grid's lowest bin without levels and does not exceed that with them; the bases close with RF (IR + RF = absorbed +
    recombination), and band_fluxes completes."""
    from pycalima.pahchem import dos
    from pycalima.pahchem.baseline import Environment

    mol = next(m for m in _v400() if m.name == "C24H12 (18)")
    shape = ("draine",)
    p = Params(rf_levels="uvlib", loss_products="cold")    # sink-free bases (the default is sequential since topic 8)
    pop = population.Population([mol], {"all": (1.0, 1e4)}, params=p, cache_dir=_cache_dir())
    flux, _ = pop.band_fluxes(Environment("test", 1e4, 5e4, 10.0, 500.0, 40000))
    assert np.all(np.isfinite(flux)) and np.all(flux > 0)
    lmol = pop.library[0]
    for z in (1, 2):
        b = pop.basis(lmol, z, shape)
        assert b.rf_power > 0.0
        assert b.emitted.sum() + b.rf_power == pytest.approx(b.absorbed + b.recombination, rel=2e-3)
        with_rf = population._response_inputs(lmol, z, pop.de_cm, pop.e_max_cm, p, ("ion", shape))
        assert with_rf[-1] == population.rf_levels(lmol, z, p)
        no_rf = with_rf[:-1]                              # (..., energies, weights, parent_odd): the same, no levels
        dep = (with_rf[7] @ with_rf[6]) * dos.CM_PER_EV   # mean deposit per row [cm^-1]
        for r_rf, r0, d in zip(population.deposit_response(*with_rf), population.deposit_response(*no_rf), dep):
            ir_rf, ir0 = r_rf[0][0].sum(), r0[0][0].sum()
            assert d - pop.de_cm <= ir0 <= d * (1 + 1e-9)    # what stays in the lowest bin is not radiated
            assert ir_rf <= ir0 * (1 + 1e-9)


def test_baseline_rf_levels_unchanged():
    """BaselineModel's levels at the defaults are Malloci's named spectra, as before; the bare parents' neutrals none."""
    from pycalima.pahchem import dos, photo
    from pycalima.pahchem.baseline import BaselineModel

    levels = _malloci_coronene_cation()
    sp = PAHSpecies(24, 12, 0, np.linspace(100.0, 3100.0, 102), np.ones(102))
    m = BaselineModel("C24", sp)
    assert m.rf_levels(1) == tuple((e * dos.CM_PER_EV, f) for e, f in photo.malloci_rf_levels("coronene", 1)) == levels
    assert m.rf_levels(0) == () and m.rf_levels(2) == ()
    assert BaselineModel("C24", sp, Params(recurrent_fluorescence=False)).rf_levels(1) == ()


def test_every_population_cascade_carries_the_levels(monkeypatch):
    """A spy on CascadeModel: with Params.rf_levels = "uvlib" on a cation, the basis (emission, ladder, loss grid and
    tables), the temperature shares, the responses and the super-H tables and yields build every cascade with the
    state's levels."""
    from pycalima.pahchem import dos, energy_me

    p = Params(rf_levels="uvlib")
    mol = population.extend_ladder(next(m for m in _v400() if m.name == "C24H12 (18)"))
    levels = population.rf_levels(mol, 1, p)
    assert levels and population.rf_levels(mol, 0, p) == () and population.rf_levels(mol, -1, p) == ()
    seen = []
    real = energy_me.CascadeModel.__init__

    def spy(self, *a, electronic=(), **k):
        seen.append(tuple(electronic))
        real(self, *a, electronic=electronic, **k)

    monkeypatch.setattr(energy_me.CascadeModel, "__init__", spy)
    inp = population._basis_inputs(mol, 1, ("draine",), 100.0, 21.5 * dos.CM_PER_EV, p)
    population.build_state_basis(**inp)
    population.emission_temperature_shares(**inp)
    population.deposit_response(*population._response_inputs(mol, 1, 100.0, 21.5 * dos.CM_PER_EV, p, "rec"))
    sh = population._superh_inputs(mol, 1, ("draine",), 100.0, 21.5 * dos.CM_PER_EV, replace(p, superh_levels=2))
    population.superh_loss_table(**sh)
    population.superh_event_yields(sh["freqs"], sh["einstein_a"], 2, sh["e0_ev"], sh["ds"], 45.0, rf_levels=levels)
    assert len(seen) > 8 and all(s == levels for s in seen)


def test_single_event_yields_sum_to_one_with_rf():
    """Y_H + Y_cold = 1 from every bin above the H-loss threshold, with the RF levels in the cascade (Y_cold: reaching
    E < E0, where no H can be lost)."""
    from pycalima.pahchem import dos

    levels = _malloci_coronene_cation()
    _, inp = _coronene_cation_inputs(levels)
    f, a = inp["freqs"], inp["einstein_a"]
    cm, E, counts, beta = population._loss_grid(f, a, 20.0, levels)
    pick = np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)
    kh = population._h_loss_rate(f, E, counts, pick, 12, (4.41, 12.0), (3.16, 10.0), beta)
    e0 = 4.41 * dos.CM_PER_EV
    y = cm.photon_yields({"H": kh, "cold": np.where(cm.energy_cm < e0, 1e15, 0.0)})
    above = cm.energy_cm >= e0
    np.testing.assert_allclose((y["H"] + y["cold"])[above], 1.0, atol=1e-12)


# -- D: the CH-stretch scales -------------------------------------------------------------------------------------------
def test_stretch_scales_touch_only_the_stretch_window(pah_states):
    from pycalima.pahchem.baseline import GAS_STRETCH_SCALE, MATRIX_STRETCH_SCALE

    sp = PAHSpecies.from_states_file(pah_states / "C54H18_1.dat")
    f = np.asarray(sp.freqs_cm)
    win = (f >= CH_STRETCH_CM[0]) & (f < CH_STRETCH_CM[1])
    assert win.any() and (~win).any()
    base = np.asarray(sp.einstein_a)
    for s in (GAS_STRETCH_SCALE, MATRIX_STRETCH_SCALE):
        a = scaled_einstein_a(sp, Params(stretch_scale=s))
        np.testing.assert_array_equal(a[~win], base[~win])
        np.testing.assert_allclose(a[win], s * base[win], rtol=1e-15)


def test_stretch_scale_choices():
    from pycalima.pahchem.baseline import (GAS_STRETCH_SCALE, LAB_STRETCH_SCALE, MATRIX_STRETCH_SCALE,
                                           stretch_scale_value)

    assert stretch_scale_value("lab") == MATRIX_STRETCH_SCALE == LAB_STRETCH_SCALE
    assert stretch_scale_value("matrix") == MATRIX_STRETCH_SCALE
    assert stretch_scale_value("gas") == GAS_STRETCH_SCALE
    assert stretch_scale_value("0.5") == 0.5
    assert GAS_STRETCH_SCALE > MATRIX_STRETCH_SCALE  # the gas-phase stretch is the weaker correction


def test_gas_stretch_scale_matches_its_derivation():
    """The script that derives GAS_STRETCH_SCALE (Yang+17 median, Lemmens+23 check) reproduces it to 0.01 dex."""
    import importlib.util
    from pathlib import Path

    from pycalima.pahchem.baseline import GAS_STRETCH_SCALE

    path = Path(__file__).resolve().parents[1] / "diagnostics" / "pahchem" / "check_gas_stretch_intensity.py"
    spec = importlib.util.spec_from_file_location("check_gas_stretch_intensity", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = mod.derive()
    assert d["yang17_median"] == pytest.approx(np.log10(GAS_STRETCH_SCALE), abs=0.01)
    assert d["lemmens23"] == pytest.approx(np.log10(GAS_STRETCH_SCALE), abs=0.02)


def test_ir_scale_reaches_the_bare_skeleton_and_the_attachment():
    """``ir_scale`` acts on the bare skeleton's loss inputs and event yields and on the anion's IR stabilisation, as on
    every other cascade; at ir_scale = 1 both take the raw Einstein A, bitwise."""
    from pycalima.pahchem import dos
    from pycalima.pahchem.attachment import Attachment, grid_excess_cm

    mol = population.extend_ladder(next(m for m in _v400() if m.name == "C24H12 (18)"))
    shape, e_max = ("draine",), 21.5 * dos.CM_PER_EV
    sp = population.bare_species(mol, 1)
    inp = {s: population._bare_inputs(mol, 1, shape, 100.0, e_max, Params(ir_scale=s)) for s in (1.0, 3.0)}
    np.testing.assert_array_equal(inp[1.0]["einstein_a"], sp.einstein_a)
    np.testing.assert_allclose(inp[3.0]["einstein_a"], 3.0 * np.asarray(sp.einstein_a), rtol=1e-15)
    assert population._bare_key(inp[1.0]) != population._bare_key(inp[3.0])
    ch = population.bare_channels(mol, Params())
    y1 = population.bare_event_yields(sp.freqs_cm, population._einstein_a(sp, Params()), ch, 15.0)[1]
    y3 = population.bare_event_yields(sp.freqs_cm, population._einstein_a(sp, Params(ir_scale=3.0)), ch, 15.0)[1]
    assert any(not np.allclose(y1[c], y3[c]) for c in y1)

    f = 1.0
    s1 = population.neutral_sticking(mol, 300.0, f, Params())
    neutral, anion = mol.species[0], mol.species[-1]
    raw = Attachment(neutral, anion, mol.ea_ev, population.chemistry.disc_radius_cm(mol.nc),
                     e_excess_cm=grid_excess_cm(300.0), capture_fraction=f)
    assert s1 == raw.sticking(300.0, np.array([0.0]), np.array([1.0]))
    assert population.neutral_sticking(mol, 300.0, f, Params(ir_scale=3.0)) > s1      # faster stabilisation
