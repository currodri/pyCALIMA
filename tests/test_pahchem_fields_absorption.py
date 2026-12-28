"""Invariants of pahchem's radiation fields and photoabsorption (clean-up topic 2, 2026-12-13): every field shape
normalised to G0, every cross section finite and non-negative and continuous at the grid's joins, the library's
Thomas-Reiche-Kuhn count, the photon grid's convergence, and the field-shape rules (the e_min cut, the G0 = 0 cell)."""
import warnings

import numpy as np
import pytest

from pycalima.pahchem import fields, photo, population, uvlib
from pycalima.pahchem.baseline import Environment

E_PH = population.E_PH
#: f per (cm^2 eV) of integrated cross section, m_e c / (pi e^2 h)
F_PER_CM2_EV = 9.1093837e-28 * 2.99792458e10 / (np.pi * 4.80320471e-10**2) / 4.135667696e-15
#: the population's field shapes at G0 = 1 (``population._unit_field``)
SHAPES = [("draine",), ("draine", 1.0), ("draine", 1e-3), ("kurucz", 10000), ("kurucz", 15000), ("kurucz", 40000),
          ("kurucz", 40000, 54.4), ("powerlaw", 1.2, 13.6, 1.0), ("powerlaw", 1.2, 1e4, 1.0),
          ("sum", ((("kurucz", 40000), 1.0), (("powerlaw", 1.2, 1e4, 100.0), 0.1)))]


def _lib():
    if not uvlib.default_path().exists():
        pytest.skip("external_data/pahchem/pah_uv_library.npz is not bundled")


def _malloci():
    from pycalima._datasets import DatasetUnavailable
    from pycalima.pahchem import malloci2007

    try:
        malloci2007.spectra()
    except DatasetUnavailable:
        pytest.skip("malloci2007-spectra not fetched")


def _options():
    """The ``Params.uv_cross_section`` values whose data are here."""
    _lib()
    try:
        _malloci()
        return photo.UV_CROSS_SECTIONS
    except pytest.skip.Exception:
        return tuple(o for o in photo.UV_CROSS_SECTIONS if o != "malloci_average")


# ---- G0 ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("shape", SHAPES[:-1], ids=repr)
def test_every_unit_field_has_g0_one(shape):
    """G0 (or, with no far UV, the intensity) of each shape's unit field is 1, and the 6-13.6 eV band the population's
    rates see (``flux_on`` on E_PH) holds it to 0.6 % (Kurucz 15 000 K 0.9947: its line structure on the grid)."""
    f = population._unit_field(shape)
    assert f.g0() == pytest.approx(1.0, rel=1e-9)
    m = (E_PH >= 6.0) & (E_PH <= 13.6)
    band = np.trapezoid((E_PH * f.flux_on(E_PH))[m], E_PH[m]) * fields.EV_ERG / fields.HABING_FLUX
    assert band == pytest.approx(1.0, rel=6e-3)


def test_summed_field_scales_with_its_parts():
    f = population._unit_field(SHAPES[-1])
    parts = sum(w * p.g0() for p, w in f.parts)
    assert f.g0() == pytest.approx(parts, rel=1e-6)


def test_unscaled_draine_and_mathis_g0():
    assert fields.draine1978().g0() == pytest.approx(1.675, abs=2e-3)
    assert fields.mathis1983().g0() == pytest.approx(1.126, abs=2e-3)


# ---- cross sections ------------------------------------------------------------------------------------------------

def test_every_cross_section_is_finite_and_non_negative():
    for m in _options():
        for nc in (10, 16, 24, 54, 96, 216, 300):
            for z in (-1, 0, 1, 2, 3):
                s = photo.sigma_uv(nc, z, E_PH, m)
                assert np.all(np.isfinite(s)) and s.min() >= 0.0, (m, nc, z)


def _jump(m, nc, z, e0, eps=1e-8):
    a, b = photo.sigma_uv(nc, z, np.array([e0 - eps, e0 + eps]), m)
    if a == b == 0.0:                  # a gap in the spectrum (compact C24 Z = 0 at 4.95-5.05 eV, shifted): continuous
        return 0.0
    return b / a - 1.0


@pytest.mark.parametrize("e0", [5.0, 13.6, 30.0, 310.0])
def test_cross_sections_are_continuous_at_the_joins(e0):
    """No option but the Malloci average steps at E_PH's joins (5, 13.6 eV), the Malloci range's ends (30 eV) or the
    K edge's hand-over to the atom (310 eV)."""
    for m in _options():
        if m == "malloci_average":
            continue
        for nc in (24, 54, 216):
            for z in (-1, 0, 1, 2):
                assert abs(_jump(m, nc, z, e0)) <= 1e-6, (m, nc, z)


def test_malloci_average_keeps_its_documented_steps():
    """Its hand-overs to Li & Draine are steps by design (``photo.sigma_malloci_average``): pinned so that a change shows."""
    _malloci()
    assert _jump("malloci_average", 54, 0, 5.0) == pytest.approx(0.54, abs=0.02)
    assert _jump("malloci_average", 54, 1, 5.0) == pytest.approx(0.37, abs=0.02)
    assert _jump("malloci_average", 54, 0, 30.0) == pytest.approx(-0.31, abs=0.02)


@pytest.mark.parametrize("name", ["octopus_library", "octopus_library_compact"])
@pytest.mark.parametrize("nc", [24, 54, 216])
def test_library_thomas_reiche_kuhn_count(name, nc):
    """f to 150 eV per carbon is 0.98-1.02 of the valence electrons per carbon, 4 + H/C (H/C of the circumcoronene
    family; the mixed anchors' differ by < 1 %)."""
    _lib()
    e = np.geomspace(0.05, 150.0, 20000)
    f = np.trapezoid(photo.sigma_uv(nc, 0, e, name), e) / nc * F_PER_CM2_EV
    h_c = {24: 0.5, 54: 1 / 3, 216: 36 / 216}[nc]
    assert f / (4.0 + h_c) == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("shape", [("draine", 1.0), ("kurucz", 40000), ("powerlaw", 1.2, 500.0, 1.0)], ids=repr)
def test_photon_rates_are_converged_on_e_ph(shape):
    """Absorption rates on E_PH agree with those on a 2x finer grid to 1e-3 (the population's grid is converged)."""
    _lib()
    f = population._unit_field(shape)
    fine = np.unique(np.concatenate([E_PH, 0.5 * (E_PH[1:] + E_PH[:-1])]))
    for nc, z in ((24, 0), (54, 1), (96, 0)):
        a = f.photon_rate(photo.sigma_uv(nc, z, E_PH), E_PH)
        b = f.photon_rate(photo.sigma_uv(nc, z, fine), fine)
        assert a == pytest.approx(b, rel=1e-3)


# ---- field shapes -----------------------------------------------------------------------------------------------

def _env(**kw):
    return Environment("t", kw.pop("g0", 100.0), 1.0, 1e-3, 100.0, **({"teff_k": None} | kw))


def test_field_shape_keys_of_ordinary_cells_are_unchanged():
    assert population.field_shape(_env()) == ("draine", 0.01)
    assert population.field_shape(_env(optical_isrf=0.0)) == ("draine",)
    assert population.field_shape(_env(field_e_min_ev=5.0)) == ("draine",)
    assert population.field_shape(_env(field_e_min_ev=2.0)) == ("draine", 0.01, 2.0)
    assert population.field_shape(_env(teff_k=15000)) == ("kurucz", 15000)
    assert population.field_shape(_env(teff_k=40000, field_e_max_ev=54.4)) == ("kurucz", 40000, 54.4)


def test_draine_field_honours_an_e_min_above_5_ev():
    """``field_e_min_ev = 6`` cuts the Draine fit at 6 eV (until 2026-12-13 the 5-6 eV photons stayed): no photons at
    5-6 eV, G0 still 1, and C54's absorption 0.72-0.74 of the uncut field's (the 5-6 eV share, check c01b)."""
    _lib()
    sh = population.field_shape(_env(field_e_min_ev=6.0))
    assert sh == ("draine", 0.0, 6.0)
    f = population._unit_field(sh)
    assert f.g0() == pytest.approx(1.0, rel=1e-9)
    F = f.flux_on(E_PH)
    assert np.all(F[(E_PH > 1.0) & (E_PH < 6.0 - 1e-9)] == 0.0)
    full = population._unit_field(("draine",))
    for z in (0, 1):
        s = photo.sigma_uv(54, z, E_PH)
        assert 0.70 < f.photon_rate(s, E_PH) / full.photon_rate(s, E_PH) < 0.76


def test_a_dark_draine_cell_drops_its_old_stars_with_a_warning():
    """G0 = 0 with old-star light raised ZeroDivisionError until 2026-12-13; it is now the plain Draine shape, whose
    rates G0 x basis vanish, and warns (once per process) that the old-star light is not represented."""
    population._DARK_OLD_STARS_WARNED.clear()
    with pytest.warns(UserWarning, match="old-star light"):
        sh = population.field_shape(_env(g0=0.0))
    assert sh == ("draine",)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        population.field_shape(_env(g0=0.0))                 # once only
    f = population.env_field(_env(g0=0.0))
    assert not np.any(f.photon_flux)


def test_group_tables_take_pahchems_mathis_field():
    """``group_tables`` normalises pahchem's own MMP83 field (``fields.mmp83_energy_density``) to G0 = 1, so that the
    old-star constants act on all of pahchem (clean-up topic 2, A5)."""
    from pycalima.pahchem import group_tables as gt

    E = gt.BG_GRID
    u = fields.mmp83_energy_density(E)
    band = E >= 6.0
    u = u * fields.HABING_FLUX / (2.99792458e10 * np.trapezoid(u[band], E[band]))
    assert np.allclose(gt._mathis_flux(), 2.99792458e10 * u / (E * fields.EV_ERG), rtol=1e-12, atol=0.0)


# ---- the old stars (MMP83; clean-up topic 2, D-item 1) ------------------------------------------------------------

#: the set pahchem took from the shared radiation_fields until 2026-12-13 (Paper I's W(4000 K) with MMP83's 3000 K term)
SHARED_OLD_STARS = ((7500.0, 1.0e-14), (4000.0, 1.65e-13), (3000.0, 4.0e-13))


def test_pahchem_mmp83_reproduces_the_shared_field_with_its_constants():
    """With the shared module's dilution factors the pahchem-local MMP83 field is the shared one, bit for bit."""
    from pycalima.models.tools.radiation_fields import Mathis83_radiation_field

    E = np.linspace(0.01, 14.0, 4001)
    assert np.array_equal(fields.mmp83_energy_density(E, SHARED_OLD_STARS), [Mathis83_radiation_field(e) for e in E])


def test_maragkoudakis2020_keeps_its_paper_s_field():
    """Their Fig. 2 needs the pre-2026-12-13 old stars: the reproduction's ISRF is the field it had, bit for bit."""
    from pycalima.models.tools.radiation_fields import Mathis83_radiation_field
    from pycalima.pahchem import maragkoudakis2020 as M

    assert M.OLD_STARS == SHARED_OLD_STARS
    f = fields.mathis1983(e_min=M.ISRF_E_MIN_EV, n=600, old_stars=M.OLD_STARS)
    E = f.energy_ev
    u = np.array([Mathis83_radiation_field(e) for e in E])
    assert np.array_equal(f.photon_flux, 2.99792458e10 * u / (E * fields.EV_ERG))


def test_mmp83_constants_change_only_the_old_stars():
    """MMP83's set (W(4000 K) 1.00e-13) leaves everything above the 5.04 eV break and G0 as they were, and lowers the
    old-star light by 13-19 % at 0.5-2.5 eV (the 15-23 % of the literature review was an estimate)."""
    from pycalima.models.tools.radiation_fields import Mathis83_radiation_field

    assert fields.MMP83_OLD_STARS == ((7500.0, 1.0e-14), (4000.0, 1.00e-13), (3000.0, 4.0e-13))
    E = np.linspace(0.3, 13.6, 2661)
    new, old = fields.mmp83_energy_density(E), np.array([Mathis83_radiation_field(e) for e in E])
    uv = E > fields.MMP83_BREAK_EV
    assert np.array_equal(new[uv], old[uv])
    vis = (E >= 0.5) & (E <= 2.5)
    assert np.all((new[vis] / old[vis] > 0.80) & (new[vis] / old[vis] < 0.88))
    assert np.all(new[~uv] < old[~uv])
    assert fields.mathis1983().g0() == pytest.approx(1.1264, abs=2e-4)


def test_only_old_star_shapes_take_the_old_stars_salt():
    salt = population._shape_salt
    assert salt(("draine",)) == b"" and salt(("kurucz", 15000)) == b"" and salt(("draine", 0.0, 6.0)) == b""
    assert salt(("draine", 0.01)) == f"old{population.OLD_STARS_VERSION}".encode() == salt(("draine", 2.0, 3.0))
    plain = ("sum", ((("kurucz", 40000), 1.0), (("powerlaw", 1.2, 1e4, 100.0), 0.1)))
    assert salt(plain) == f"sum{population.SUM_FIELD_VERSION}".encode()


# ---- deprecated Params options (decision D6) ---------------------------------------------------------------------

@pytest.mark.parametrize("name", ["li_draine", "malloci_average"])
def test_legacy_cross_sections_are_deprecated_as_params_values(name):
    from pycalima.pahchem.baseline import Params

    with pytest.warns(DeprecationWarning, match=name):
        Params(uv_cross_section=name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Params()
        Params(uv_cross_section="octopus_library_compact")


def test_the_legacy_functions_are_untouched():
    """The reproductions call the functions, which neither warn nor change (the snapshot comparison of clean-up topic 2
    holds them bitwise)."""
    _lib()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = photo.sigma_li_draine(54, 1, E_PH)
    assert np.all(np.isfinite(s)) and s.min() >= 0.0


# ---- RF levels read off a cross section (``photo.rf_levels_from_cross_section``; C1a) -----------------------------

E_RF = np.round(np.arange(0.02, 4.0 + 1e-9, 0.02), 10)            # the library's grid below 4 eV


def _gauss(e0, w=0.15, peak=1e-17, E=E_RF):
    return peak * np.exp(-0.5 * ((E - e0) / w) ** 2)


F_GAUSS = F_PER_CM2_EV * 1e-17 * 0.15 * np.sqrt(2.0 * np.pi)


def test_one_clean_band_gives_one_level():
    """A single band with no minimum after it is kept (until 2026-12-13 it gave no level at all)."""
    (e, f), = photo.rf_levels_from_cross_section(E_RF, _gauss(2.0))
    assert e == pytest.approx(2.0, abs=0.01) and f == pytest.approx(F_GAUSS, rel=0.01)


@pytest.mark.parametrize("seed", range(5))
def test_noise_does_not_split_or_move_a_band(seed):
    rng = np.random.default_rng(seed)
    (e, f), = photo.rf_levels_from_cross_section(E_RF, _gauss(2.0) * (1.0 + 1e-3 * rng.standard_normal(E_RF.size)))
    assert e == pytest.approx(2.0, abs=0.02) and f == pytest.approx(F_GAUSS, rel=0.02)


def test_a_band_reaching_past_e_max_is_kept_if_its_peak_is_inside():
    (e, f), = photo.rf_levels_from_cross_section(E_RF, _gauss(3.0))
    assert e == pytest.approx(3.0, abs=0.01) and f == pytest.approx(F_GAUSS, rel=0.01)
    assert photo.rf_levels_from_cross_section(E_RF, _gauss(3.3)) == []           # peak above e_max


def test_malloci_levels_of_baselinemodel_are_unchanged():
    """BaselineModel's coronene+ and circumcoronene+ levels (Malloci+07) are the same, bit for bit, as before the fix."""
    _malloci()
    assert photo.malloci_rf_levels("coronene", 1) == [(0.6, 0.00048221974781816556), (1.7, 0.06775506363257577),
                                                      (2.1, 0.008245551168158321), (2.85, 0.068261188692543)]
    assert photo.malloci_rf_levels("circumcoronene", 1) == [(1.05, 0.07554221240220779), (2.4, 1.078783473599917)]


# ---- shoulders split into levels of their own (``shoulders=True``; C1b) --------------------------------------------

@pytest.mark.parametrize("centre", [1.75, 1.76, 1.77])
def test_a_shoulder_becomes_its_own_level(centre):
    """The coronene+ case: a band 0.45 eV below one 6x stronger shows only as a shoulder (no minimum between them);
    it becomes a level within 0.03 eV of its position, the pair's f is conserved."""
    s = _gauss(centre - 0.45, peak=1e-17 / 6.0) + _gauss(centre)
    (e1, f1), (e2, f2) = photo.rf_levels_from_cross_section(E_RF, s, shoulders=True)
    assert e1 == pytest.approx(centre - 0.45, abs=0.03) and e2 == pytest.approx(centre, abs=0.03)
    assert f1 == pytest.approx(F_GAUSS / 6.0, rel=0.1) and f1 + f2 == pytest.approx(F_GAUSS * 7.0 / 6.0, rel=0.02)
    assert len(photo.rf_levels_from_cross_section(E_RF, s)) == 1                 # one level per band without it


@pytest.mark.parametrize("noise", [1e-3, 1e-2])
@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("shoulders", [False, True])
def test_a_single_noisy_band_stays_one_level(seed, noise, shoulders):
    """Up to 1 % noise neither a minimum nor a lobe cuts the band's top in two (RF_SHOULDER_MIN_SEP_EV)."""
    rng = np.random.default_rng(seed)
    s = _gauss(1.5) * (1.0 + noise * rng.standard_normal(E_RF.size))
    (e, f), = photo.rf_levels_from_cross_section(E_RF, s, shoulders=shoulders)
    assert e == pytest.approx(1.5, abs=0.03) and f == pytest.approx(F_GAUSS, rel=0.02)


@pytest.mark.parametrize("left,right", [(0.2, 0.2), (0.2, 0.1), (0.1, 0.2)])
def test_shoulders_on_both_sides_of_one_band_each_keep_their_strength(left, right):
    """A band with a shoulder on each side: each mirror would hold the other shoulder and the two would cancel (until
    clean-up topic 2 R2: f ~ 0 for both, one centre at 0.51 eV); each gets its own f and position."""
    s = _gauss(1.5) + _gauss(1.05, peak=left * 1e-17) + _gauss(1.95, peak=right * 1e-17)
    (e1, f1), (e2, f2), (e3, f3) = photo.rf_levels_from_cross_section(E_RF, s, shoulders=True)
    assert e1 == pytest.approx(1.05, abs=0.03) and e2 == pytest.approx(1.5, abs=0.01) and e3 == pytest.approx(1.95, abs=0.03)
    assert f1 == pytest.approx(left * F_GAUSS, rel=0.15) and f3 == pytest.approx(right * F_GAUSS, rel=0.15)
    assert f1 + f2 + f3 == pytest.approx((1.0 + left + right) * F_GAUSS, rel=0.01)


@pytest.mark.parametrize("nc,structure", [(24, "compact"), (24, "mixed"), (54, "mixed"), (96, "compact")])
def test_shoulders_conserve_the_band_strength(nc, structure):
    """Splitting moves strength between levels, never adds or loses it: sum f over 0.5-3.1 eV is the same."""
    E = uvlib.library()["energy_ev"]
    E = E[E <= 4.0]
    s = nc * uvlib.per_carbon(nc, 1, E, structure=structure)
    f_plain = sum(f for _, f in photo.rf_levels_from_cross_section(E, s, f_min=0.0))
    f_split = sum(f for _, f in photo.rf_levels_from_cross_section(E, s, f_min=0.0, shoulders=True))
    assert f_split == pytest.approx(f_plain, rel=0.02)


def test_uvlib_levels_take_the_shoulders_and_malloci_levels_do_not():
    from pycalima._datasets import DatasetUnavailable

    levels = photo.rf_levels(24, 1, "uvlib", structure="compact")
    assert any(abs(e / photo._CM_PER_EV - 1.31) <= 0.25 and f >= 1e-3 for e, f in levels)   # coronene+ D1
    try:
        m_levels = photo.rf_levels(24, 1, "malloci07", "coronene")
    except DatasetUnavailable:
        pytest.skip("malloci2007-spectra dataset not available")
    assert m_levels == tuple((e * photo._CM_PER_EV, f) for e, f in photo.malloci_rf_levels("coronene", 1))


# ---- uvlib RF levels from the library's molecules (``uvlib.rf_levels``; C2) ---------------------------------------

def _rf_molecule(label, z):
    t = uvlib._rf_table()
    im = int(np.nonzero(t["label"] == label)[0][0])
    k = (t["level_mol"] == im) & (t["level_z"] == z)
    return sorted(zip(t["level_e_ev"][k].tolist(), t["level_f"][k].tolist()))


@pytest.mark.parametrize("label,nc", [("coronene", 24), ("ovalene", 32), ("C54H18", 54), ("C96H24", 96), ("C216H36", 216)])
@pytest.mark.parametrize("z", [1, 2])
def test_compact_levels_at_an_anchor_are_the_molecule_s_own(label, nc, z):
    np.testing.assert_allclose(np.array(uvlib.rf_levels(nc, z, "compact")), np.array(_rf_molecule(label, z)), rtol=1e-12)


@pytest.mark.parametrize("structure", ["compact", "mixed"])
def test_rf_level_strength_is_continuous_in_nc(structure):
    """The summed f per carbon is the ln N_C interpolation of the molecules' (no jump across an anchor size), and a
    dication beyond +2 takes the dication's levels."""
    per_c = lambda n: sum(f for _, f in uvlib.rf_levels(n, 1, structure)) / n
    assert all(per_c(n) > 0.0 for n in range(12, 241))
    for a in (24, 32, 54, 96, 150):
        assert per_c(a - 1e-9) == pytest.approx(per_c(a + 1e-9), rel=1e-6)
    w = np.log(40.0 / 32.0) / np.log(54.0 / 32.0) if structure == "compact" else np.log(40.0 / 32.0) / np.log(42.0 / 32.0)
    hi = 54 if structure == "compact" else 42
    assert per_c(40) == pytest.approx((1.0 - w) * per_c(32) + w * per_c(hi), rel=1e-12)
    assert uvlib.rf_levels(40, 3, structure) == uvlib.rf_levels(40, 2, structure)


def test_rf_levels_have_cations_only_and_photo_takes_them():
    with pytest.raises(ValueError):
        uvlib.rf_levels(24, 0)
    assert photo.rf_levels(24, 0, "uvlib") == ()
    assert photo.rf_levels(30, 1, "uvlib", None, "mixed") == tuple(
        (e * photo._CM_PER_EV, f) for e, f in uvlib.rf_levels(30, 1, "mixed"))


# ---- the photon grid from 0.5 eV (clean-up topic 2, E2) ------------------------------------------------------------

def _grid_from(e_min):
    """E_PH as built from ``e_min`` (population's construction)."""
    fuv, step = population.E_PH_FUV, population._D_STEP
    vis = np.concatenate([fuv[0] + step * np.arange(-round(float(fuv[0] - e_min) / step), 0), [fuv[0] - 1e-6]])
    return np.concatenate([vis, fuv, population._euv_grid()])


def test_the_photon_grid_starts_at_half_an_ev_and_keeps_its_nodes_above_1_ev():
    assert population.E_PH_MIN_EV == 0.5 and E_PH[0] == pytest.approx(0.5, abs=1e-12)
    assert Environment("x", 1.0, 1.0, 1.0, 100.0, None).field_e_min_ev == population.E_PH_MIN_EV
    old = _grid_from(1.0)
    assert np.array_equal(E_PH, _grid_from(population.E_PH_MIN_EV))
    assert np.array_equal(E_PH[E_PH >= old[0]], old)
    assert np.all(np.isin(population.E_PH_VIS, population.E_DEP))


OLD_FIELDS = {("draine", 1.0): lambda: fields.draine1978(g0=1.0, e_min=1.0, old_stars=1.0),
              ("draine", 10.0): lambda: fields.draine1978(g0=1.0, e_min=1.0, old_stars=10.0),
              ("kurucz", 10000): lambda: fields.kurucz(10000, 1.0, e_min=1.0),
              ("kurucz", 40000): lambda: fields.kurucz(40000, 1.0, e_min=1.0),
              ("powerlaw", 1.2, fields.LYMAN_EV, 0.5): lambda: fields.powerlaw(1.2, 1.0, e_min=1.0, e_max=fields.LYMAN_EV)}


@pytest.mark.parametrize("shape", list(OLD_FIELDS))
def test_rates_above_1_ev_are_unchanged(shape):
    """The default shapes now reach 0.5 eV; their absorption rates restricted to E >= 1 eV are the 1 eV field's to
    1e-6 (Kurucz exactly; Draine + old stars and the power law build their own grid from e_min, so their flux on E_PH
    moves by <= 4.2e-6 pointwise, <= 3.7e-7 in the rates), and they do reach below 1 eV."""
    g = _grid_from(1.0)
    new, old = population._unit_field(shape).flux_on(E_PH), OLD_FIELDS[shape]().flux_on(g)
    m, mo = E_PH >= 1.0 - 1e-9, g >= 1.0 - 1e-9
    np.testing.assert_allclose(new[E_PH > 1.0 + 1e-9], old[g > 1.0 + 1e-9], rtol=5e-6, atol=0.0)
    for nc in (24, 54, 96):
        for z in (-1, 0, 1):
            a = np.trapezoid((new * photo.sigma_uv(nc, z, E_PH))[m], E_PH[m])
            b = np.trapezoid((old * photo.sigma_uv(nc, z, g))[mo], g[mo])
            assert a == pytest.approx(b, rel=1e-6, abs=0.0), (nc, z)
            if shape[0] == "kurucz":
                assert a == b
    assert new[E_PH < 1.0].max() > 0.0


def test_shapes_that_start_at_5_ev_are_unchanged():
    """("draine",), Draine without old stars, starts at 5 eV: its flux on the grid is the old one node for node, and its
    rates agree to the last bit or two (np.trapezoid's pairwise sum regroups over the 20 extra zero cells)."""
    f, g = population._unit_field(("draine",)), _grid_from(1.0)
    F, Fo = f.flux_on(E_PH), f.flux_on(g)
    assert np.all(F[E_PH < g[0]] == 0.0) and np.array_equal(F[E_PH >= g[0]], Fo)
    for z in (-1, 0, 1):
        s_new, s_old = photo.sigma_uv(54, z, E_PH), photo.sigma_uv(54, z, g)
        assert f.photon_rate(s_new, E_PH) == pytest.approx(f.photon_rate(s_old, g), rel=1e-14, abs=0.0)


@pytest.mark.parametrize("model", photo.UV_CROSS_SECTIONS)
def test_sigma_is_finite_and_non_negative_below_1_ev(model):
    E = E_PH[E_PH < 1.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for nc in (16, 24, 54, 96, 216):
            for z in (-1, 0, 1, 2):
                s = population.absorption_sigma(nc, z, E, model, detach_ea=0.47 if z == -1 else None)
                assert np.all(np.isfinite(s)) and s.min() >= 0.0, (model, nc, z)
