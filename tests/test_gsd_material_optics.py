"""Tests for bundled stx3141_supp material optics and GEMS effective-medium wiring in pycalima.gsd.optics."""

from __future__ import annotations

import miepython
import numpy as np
import pytest

from pycalima.gsd import export_ramses, materials, optics, spikes
from pycalima.gsd.grid import MassGrid
from pycalima.models.dust_charge import rt_group_charging as rg
from pycalima.models.dust_radiation import material_optics as mo


def test_miepython_sign_convention():
    """Confirm miepython uses m = n - i k (qext > qsca for Im(m) < 0)."""
    qext, qsca, _, _ = miepython.efficiencies(1.5 - 0.1j, 0.2, 0.5)
    assert qext > qsca > 0.0


@pytest.mark.parametrize("mat", ["iron", "forsterite", "enstatite", "mg_silicate", "iron_oxide"])
def test_bundled_material_nk_positive_and_continuous(mat):
    lam = np.geomspace(1e-3, 1e3, 200)
    m = optics.material_nk(mat, lam)
    assert m.shape == lam.shape
    assert np.all(np.isfinite(m))
    assert np.all(m.real > 0.0)
    assert np.all(m.imag <= 0.0)
    # Silicates must capture the strong FUV absorption peak near 0.10 um (k ~ 0.5-1.2)
    if mat in ("forsterite", "enstatite", "mg_silicate"):
        m_fuv = optics.material_nk(mat, np.array([0.10]))[0]
        assert -m_fuv.imag > 0.5, f"{mat} missing FUV peak: k(0.10 um)={-m_fuv.imag}"
        # Continuity across every UV/X-ray bridge seam (within 20% across a +/-0.5% step in lambda)
        for seam in (optics._HENKE_MAX_UM, optics._OXIDE_MIN_UM, optics._OXIDE_BLEND_LO_UM, 0.19604):
            pair = optics.material_nk(mat, np.array([seam * 0.995, seam * 1.005]))
            assert 0.8 < pair[0].real / pair[1].real < 1.25
            assert 0.5 < pair[0].imag / pair[1].imag < 2.0


def test_iron_magnetic_dipole_ir_enhancement_small_mx():
    """Metallic Fe in the far-IR has strong O(x^4) magnetic-dipole absorption in the |m| x < SMALL_MX regime."""
    lam = np.array([100.0])  # 100 um
    a_cm = np.array([5e-7])  # 5 nm -> |m| x ~ 0.065 < SMALL_MX = 0.1
    m = optics.material_nk("iron", lam)
    x = 2.0 * np.pi * a_cm[0] * 1e4 / lam[0]
    assert np.abs(m[0]) * x < mo.SMALL_MX
    q_ed_only = 4.0 * x * np.imag(-(m * m - 1.0) / (m * m + 2.0))
    f = optics.mie_per_gram("iron", 7.87)
    q_full = f(a_cm, lam)[0, 0, 0] * (4.0 / 3.0 * 7.87 * a_cm[0])
    assert q_full > 2.5 * q_ed_only[0]


def test_bruggeman_and_gems_limits():
    lam = np.array([0.1, 0.55, 1.0, 10.0, 100.0])
    m_en = optics.material_nk("enstatite", lam)
    m_fo = optics.material_nk("forsterite", lam)
    m_fe = optics.material_nk("iron", lam)
    assert np.allclose(optics.bruggeman_eps(m_en * m_en, m_fo * m_fo, 1.0), m_en * m_en)
    assert np.allclose(optics.bruggeman_eps(m_en * m_en, m_fo * m_fo, 0.0), m_fo * m_fo)
    # Lossy metal + dielectric Bruggeman root stays passive (Im(eps) <= 0)
    eps_mix = optics.bruggeman_eps(m_en * m_en, m_fe * m_fe, 0.9)
    assert np.all(np.isfinite(eps_mix)) and np.all(eps_mix.imag <= 0.0)

    m_gems0 = optics.gems_nk(lam, f_vol_fe=0.0, host="enstatite")
    assert np.allclose(m_gems0, m_en)

    m_gems10 = optics.gems_nk(lam, f_vol_fe=0.10, host="enstatite")
    assert np.all(m_gems10.real > 0.0) and np.all(m_gems10.imag <= 0.0)
    # 10% Fe0 inclusions strongly boost optical/NIR absorption over Fe-free enstatite (> 50x at 0.55-1.0 um)
    f_en = optics.mie_per_gram("enstatite", 3.19)
    f_gm = optics.gems_per_gram(f_vol_fe=0.10, host="enstatite")
    a = np.array([1e-5])
    c_en = f_en(a, np.array([0.55, 1.0]))[0, :, 0]
    c_gm = f_gm(a, np.array([0.55, 1.0]))[0, :, 0]
    assert np.all(c_gm > 50.0 * c_en)


def test_pseudo_bin_optics_and_dust_temperatures():
    groups = (rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1)
    a_edges = np.geomspace(1e-7, 2.5e-5, 5)
    for mat in ("iron", "forsterite", "enstatite", "mg_silicate", "iron_oxide"):
        rec = materials.get_material(mat)
        assert "optics" not in rec.proxies
        grid = MassGrid(4.0 / 3.0 * np.pi * rec.rho * a_edges ** 3, rec.rho)
        po = optics.material_optics(mat, grid, groups, n_nodes=8, cache=False)
        s = np.full(grid.n_bins, 0.5)
        kg, power, uv = po.absorption(s, photons=None, G0_bg=1.0)
        td = po.dust_temperature(s, power, T_cmb=2.725)
        assert np.all(np.isfinite(kg)) and np.all(kg > 0.0)
        assert np.all(np.isfinite(td)) and np.all((td > 5.0) & (td < 200.0))


def test_qabs_callable_broadcasting_spikes_and_ramses_guard(tmp_path):
    qfn = optics.qabs_callable("iron")
    assert isinstance(qfn(1e-6, 10.0), float)
    a1 = np.array([1e-7, 1e-6, 1e-5])
    e1 = np.array([5.0, 10.0, 13.6])
    assert qfn(a1, 10.0).shape == (3,)
    assert qfn(1e-6, e1).shape == (3,)
    assert qfn(a1, e1).shape == (3,)
    assert qfn(a1[:, None], e1[None, :]).shape == (3, 3)

    tab = spikes.SpikeYieldTable.build("iron", a_min=5e-8, a_max=5e-7, n_a=5, n_E=8, q_abs_fn=qfn)
    y = tab.desorption_flux(np.array([1e-7]), G0_bg=1.0)
    assert np.all(np.isfinite(y)) and y[0] >= 0.0

    chain = export_ramses.Chain("iron", 7.87, np.geomspace(1e-7, 1e-5, 4))
    t = export_ramses.pseudo_bin_optics(chain, n=3, n_nodes=8, lam_um=np.geomspace(0.05, 100.0, 20))
    assert t.shape == (3, 3, 20, 3) and np.all(np.isfinite(t)) and np.all(t >= 0.0)
    with pytest.raises(ValueError, match="allow_unsupported_material"):
        export_ramses.export_optics(tmp_path, 1, chain, n=2, n_nodes=4, lam_um=np.geomspace(0.1, 10.0, 5))


def test_optics_physics_hash_with_single_file_data():
    h = optics.optics_physics_hash()
    assert isinstance(h, str) and len(h) == 10
