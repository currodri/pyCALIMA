"""The cosmic-ray-induced UV field (pycalima.pahchem.cr_uv) and its "cr_uv" field shape in the population."""

import numpy as np
import pytest

from pycalima.pahchem import cr_uv, population


def test_heays17_spectrum_is_a_cumulative_with_its_lyman_alpha_step():
    """The digitised Heays+17 Fig. 32: non-decreasing, 0.36 photons per (total) ionisation in all (their text), and
    Lyman alpha a step of about 15 % of it at 121.567 nm (their text; 13.5 % as digitised)."""
    lam, cum = cr_uv.heays17_per_total()
    assert np.all(np.diff(lam) > 0) and np.all(np.diff(cum) >= 0)
    assert cum[-1] == pytest.approx(0.36, abs=0.01)
    step = np.interp(121.568, lam, cum) - np.interp(121.567, lam, cum)
    assert 0.12 * cum[-1] < step < 0.16 * cum[-1]


def test_heays17_is_per_primary_ionisation():
    """Topic 7 follow-up F1: P(lambda) is per total ionisation (Gredel+89 eqs. 4-5), the "heays17" source per primary,
    times ZETA_TOT_OVER_PRIM = 1.75 (CRISpy's zeta_tot / zeta_prim at 1e21 cm^-2): 0.36 x 1.75 photons per primary
    ionisation, on the same wavelengths; the field on E_PH is exactly 1.75x the per-total spectrum's."""
    assert cr_uv.ZETA_TOT_OVER_PRIM == 1.75
    lam_t, cum_t = cr_uv.heays17_per_total()
    lam, cum = cr_uv.heays17()
    np.testing.assert_array_equal(lam, lam_t)
    np.testing.assert_allclose(cum, cum_t * cr_uv.ZETA_TOT_OVER_PRIM, rtol=1e-15)
    assert cum[-1] == pytest.approx(0.36 * cr_uv.ZETA_TOT_OVER_PRIM, abs=0.01 * cr_uv.ZETA_TOT_OVER_PRIM)
    E = population.E_PH
    per_primary = cr_uv.field(1e-16, energy_ev=E).photon_flux
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(cr_uv.SOURCES, "heays17_per_total", cr_uv.heays17_per_total)
        per_total = cr_uv.field(1e-16, source="heays17_per_total", energy_ev=E).photon_flux
    np.testing.assert_allclose(per_primary, cr_uv.ZETA_TOT_OVER_PRIM * per_total, rtol=1e-12, atol=0.0)


def test_crispy_table_is_read_as_it_is():
    """F1: the "crispy" table already carries zeta_tot / zeta_prim (``extract_crispy_cr_uv.py``), so ``crispy`` returns
    the file's values unchanged, the factor not applied a second time."""
    from pycalima import _paths

    with open(_paths.get_external_data_path("pahchem", "crispy_cr_uv_cumulative.csv")) as f:
        rows = [ln for ln in f if not ln.startswith("#")][1:]
    d = np.array([[float(x) for x in r.split(",")] for r in rows])
    lam, cum = cr_uv.crispy()
    np.testing.assert_array_equal(lam, d[:, 0])
    np.testing.assert_array_equal(cum, d[:, 1])


def test_signature_moved_with_the_per_primary_heays17(monkeypatch):
    """F1: FIELD_VERSION 3, and the "heays17" signature that keys the cached bases differs from the one of FIELD_VERSION
    2's per-total spectrum, so no basis built before is reused; "crispy"'s moves with the version alone."""
    assert cr_uv.FIELD_VERSION == 3
    now = cr_uv.signature("heays17")
    cr_uv.signature.cache_clear()
    try:
        monkeypatch.setattr(cr_uv, "FIELD_VERSION", 2)
        monkeypatch.setitem(cr_uv.SOURCES, "heays17", cr_uv.heays17_per_total)
        old = cr_uv.signature("heays17")
    finally:
        monkeypatch.undo()
        cr_uv.signature.cache_clear()
    assert old != now and cr_uv.signature("heays17") == now


def test_field_counts_every_photon_once_on_the_population_grid():
    """``cr_uv.field`` on E_PH: int F sigma_abs dE = zeta(H2) x(H2) times the photons generated at 1-13.6 eV, exactly,
    on the trapezoid every rate takes (``flux_on``; clean-up topic 7, J3: it saw 7.1 % fewer); linear in zeta(H2) and
    x(H2); nothing above 13.6 eV; Lyman alpha in one node."""
    E = population.E_PH
    for source in cr_uv.SOURCES:
        lam, cum = cr_uv.SOURCES[source]()
        for zeta, x in ((1e-16, 0.5), (3e-17, 0.2)):
            f = cr_uv.field(zeta, x, source, energy_ev=E)
            generated = zeta * x * (np.interp(cr_uv.HC_EV_NM / E[0], lam, cum)
                                    - np.interp(cr_uv.HC_EV_NM / 13.6, lam, cum))
            assert np.trapezoid(f.flux_on(E) * cr_uv.dust_absorption_per_h(E), E) == pytest.approx(generated, rel=1e-10)
            assert not f.photon_flux[E > 13.6].any()
    a, b = cr_uv.field(1e-16, 0.5, energy_ev=E), cr_uv.field(2e-16, 0.25, energy_ev=E)
    np.testing.assert_allclose(a.photon_flux, b.photon_flux, rtol=1e-12)
    i = int(np.argmin(np.abs(E - cr_uv.HC_EV_NM / 121.567)))
    assert a.photon_flux[i] > 5.0 * max(a.photon_flux[i - 2], a.photon_flux[i + 2])


def test_photon_budgets_of_the_sources():
    """G-CRUV (iii) (J4): photons per primary H2 ionisation, Heays+17 0.3627 (their "0.36", per total) x 1.75 = 0.6347
    (F1; 0.3627 and Phi 2225 before, when P(lambda) was read as per primary), CRISpy's escaping lines 1.217
    (``extract_crispy_cr_uv``); Phi = int F dE at zeta(H2) = 1e-17, x(H2) = 0.5 on E_PH: 3894 and 6077 photons
    cm^-2 s^-1, against Prasad & Tarafdar 83's 794, Cecchi-Pestellini & Aiello 92's ~1760 and Padovani+24's 457 (per
    total zeta; definitions differ) [2nd/read]. Recorded to 1 %."""
    E = population.E_PH
    for source, n, phi in (("heays17", 0.3627 * 1.75, 2225.0 * 1.75), ("crispy", 1.217, 6077.0)):
        assert cr_uv.SOURCES[source]()[1][-1] == pytest.approx(n, rel=0.01)
        assert np.trapezoid(cr_uv.field(1e-17, 0.5, source, energy_ev=E).flux_on(E), E) == pytest.approx(phi, rel=0.01)


def test_dust_absorption_matches_reference():
    """J3: the dust is Draine's (2003) R_V = 3.1 table (Princeton kext_albedo_WD_MW_3.1_60_D03.all) as Heays+17 took
    it, C_ext (1 - albedo) per H; read from that table at 7, 10.2 and 12 eV (2026-12-17), log-log interpolated as here."""
    ref = np.array([5.7111e-22, 9.5730e-22, 1.4005e-21])
    np.testing.assert_allclose(cr_uv.dust_absorption_per_h(np.array([7.0, 10.2, 12.0])), ref, rtol=1e-4, atol=0.0)


def test_primary_scale_and_the_cr_uv_environment():
    """The field scales with the primary zeta(H2) = 2 zeta_H, its sources being per primary ionisation (F1): g0 of
    ``cr_uv.environment`` is 2 zeta_H / 1e-16, its field shape "cr_uv", and its field g0 times the unit one."""
    env = cr_uv.environment("dark", 1e-16, 1.0, 1e-3, 10.0)
    assert env.g0 == pytest.approx(cr_uv.scale(1e-16)) and env.g0 == pytest.approx(2.0)
    shape = population.field_shape(env)
    assert shape[:3] == ("cr_uv", "heays17", 0.5) and shape[3] == cr_uv.signature("heays17")
    np.testing.assert_allclose(population.env_field(env).photon_flux,
                               env.g0 * population._unit_field(shape).photon_flux, rtol=1e-12)
    f = env.field()
    assert f.photon_rate(np.ones_like(f.energy_ev)) == pytest.approx(
        population.env_field(env).photon_rate(np.ones_like(population.E_PH), population.E_PH), rel=0.01)
