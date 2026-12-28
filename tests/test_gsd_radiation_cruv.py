"""Tests for PR 3: MMP83 (C1) and unified CR-UV (U61) across pahchem and GSD."""
from __future__ import annotations

import numpy as np
import pytest

from pycalima.gsd import cell, pah_kernels as PK
from pycalima.models.dust_radiation.dust_emission import modified_mmp83_radiation_field
from pycalima.models.tools.radiation_fields import MMP83_OLD_STARS, Mathis83_radiation_field
from pycalima.pahchem import cr_uv, fields

pytestmark = pytest.mark.gsd_quick


def test_c1_mmp83_unified_across_radiation_fields_and_pahchem():
    """radiation_fields and pahchem.fields share the exact MMP83 Table B1 constants (W(4000 K) = 1.00e-13)."""
    assert fields.MMP83_OLD_STARS == MMP83_OLD_STARS == ((7500.0, 1.0e-14), (4000.0, 1.00e-13), (3000.0, 4.0e-13))
    E = np.linspace(0.05, 13.5, 500)
    shared = np.array([Mathis83_radiation_field(e) for e in E])
    local = fields.mmp83_energy_density(E)
    assert np.allclose(shared, local, rtol=1e-14, atol=0.0)


def test_c1_modified_mmp83_no_optical_overlap_below_2460_angstrom():
    """Draine (2011) modified_mmp83 must not add optical blackbodies into the 912-2460 A UV power-law band."""
    lam_uv = np.array([1000e-8, 1200e-8, 2000e-8, 2400e-8])  # cm (all <= 2460 A)
    u = modified_mmp83_radiation_field(lam_uv)
    # Expected UV power law + negligible CMB at 2000 A (no 7500 K blackbody bump)
    lam_um = lam_uv * 1e4
    expected_uv = np.array([
        1.287e-9 * lam_um[0] ** 4.4172,
        6.825e-13 * lam_um[1],
        2.373e-14 * lam_um[2] ** -0.6678,
        2.373e-14 * lam_um[3] ** -0.6678,
    ])
    assert np.allclose(u, expected_uv, rtol=1e-6)


def test_u61_habing_g0_magnitude_and_linearity():
    """heays17 at zeta_H = 1e-16, x_h2 = 0.5 gives G0 ~ 6.2e-4 Habing and scales strictly linearly in zeta and x_h2."""
    g0_ref = cr_uv.habing_g0(1e-16, x_h2=0.5, source="heays17")
    assert 5.0e-4 < g0_ref < 7.5e-4
    assert cr_uv.habing_g0(1e-17, x_h2=0.5, source="heays17") == pytest.approx(0.1 * g0_ref, rel=1e-12)
    assert cr_uv.habing_g0(1e-16, x_h2=0.25, source="heays17") == pytest.approx(0.5 * g0_ref, rel=1e-12)
    assert cr_uv.habing_g0(0.0, x_h2=0.5) == 0.0
    assert cr_uv.habing_g0(1e-16, x_h2=0.0) == 0.0
    g0_crispy = cr_uv.habing_g0(1e-16, x_h2=0.5, source="crispy")
    assert g0_crispy > g0_ref


def test_u61_group_fluxes_conserve_total_photons_across_layouts():
    """Cumulative-edge splitting makes sum(F_cr) invariant to the RT group layout."""
    F_1, _ = cr_uv.group_fluxes([0.1], [13.6], [True], zeta_h=1e-16, x_h2=0.5, source="heays17")
    L0, L1 = PK.standard_groups()
    F_8, e_8 = cr_uv.group_fluxes(L0, L1, np.ones(L0.size, bool), zeta_h=1e-16, x_h2=0.5, source="heays17")
    L0_a, L1_a = PK.agn_groups()
    F_12, _ = cr_uv.group_fluxes(L0_a, L1_a, np.ones(L0_a.size, bool), zeta_h=1e-16, x_h2=0.5, source="heays17")
    assert np.sum(F_8) == pytest.approx(float(F_1[0]), rel=1e-6)
    assert np.sum(F_12) == pytest.approx(float(F_1[0]), rel=1e-6)
    # 5.6-11.2 eV group dominates (~82% of photons) with mean energy ~8.5-8.7 eV
    assert F_8[2] / np.sum(F_8) > 0.75
    assert 8.0 < e_8[2] < 9.2


def test_u61_resolve_cr_uv_g0_no_double_scaling_and_atomic_zero():
    """resolve_cr_uv_g0 scales linearly with zeta (no double-scaling), gives 0 in atomic gas, and respects overrides."""
    inp_16 = cell.CellInputs(T=15.0, n_H=1e4, n_e=1e-6, gas={}, zeta_cr=1e-16, x_h2=0.5)
    inp_17 = cell.CellInputs(T=15.0, n_H=1e4, n_e=1e-6, gas={}, zeta_cr=1e-17, x_h2=0.5)
    g16 = cell.resolve_cr_uv_g0(inp_16)
    g17 = cell.resolve_cr_uv_g0(inp_17)
    assert g17 == pytest.approx(0.1 * g16, rel=1e-12)
    # Atomic gas (x_h2=None or 0) receives zero CR-UV
    assert cell.resolve_cr_uv_g0(cell.CellInputs(T=100.0, n_H=10.0, n_e=1e-2, gas={}, zeta_cr=1e-16)) == 0.0
    assert cell.resolve_cr_uv_g0(cell.CellInputs(T=100.0, n_H=10.0, n_e=1e-2, gas={}, zeta_cr=1e-16, x_h2=0.0)) == 0.0
    # Legacy fallback when zeta_cr=None and G0_cr=None
    assert cell.resolve_cr_uv_g0(cell.CellInputs(T=15.0, n_H=1e4, n_e=1e-6, gas={})) == pytest.approx(1.0e-4)
    # Explicit float G0_cr override scales once by zeta_cr / 1e-16
    inp_ov = cell.CellInputs(T=15.0, n_H=1e4, n_e=1e-6, gas={}, G0_cr=1e-4, zeta_cr=1e-17)
    assert cell.resolve_cr_uv_g0(inp_ov) == pytest.approx(1e-5, rel=1e-12)


def test_u61_cr_uv_photons_invariant_to_c_red():
    """Local CR-UV flux N_cr * c_red must not depend on reduced speed of light c_red."""
    L0, L1 = PK.standard_groups()
    inp_full = cell.CellInputs(T=15.0, n_H=1e4, n_e=1e-6, gas={}, zeta_cr=1e-16, x_h2=0.5, c_red=cell.C_CGS)
    inp_red = cell.CellInputs(T=15.0, n_H=1e4, n_e=1e-6, gas={}, zeta_cr=1e-16, x_h2=0.5, c_red=0.01 * cell.C_CGS)
    ph_full = cell._with_cr_uv_photons(None, L0, L1, inp_full, zero_external=True)
    ph_red = cell._with_cr_uv_photons(None, L0, L1, inp_red, zero_external=True)
    assert np.allclose(ph_full.N * inp_full.c_photons, ph_red.N * inp_red.c_photons, rtol=1e-14)
    assert np.allclose(ph_full.egy, ph_red.egy, rtol=1e-14)


def test_pr3_edge_cases_scalar_invalid_source_and_group_mismatch():
    """Scalar float input to modified_mmp83, invalid CR-UV source at zeta=0, and mismatched photon groups."""
    from pycalima.gsd.charging import PhotonGroups

    # Scalar float wavelength works without TypeError
    val = modified_mmp83_radiation_field(2000e-8)
    assert isinstance(val, float) and val > 0.0
    # Invalid CR-UV source raises even at zeta_h = 0
    with pytest.raises(ValueError, match="unknown CR-UV source"):
        cr_uv.group_fluxes([1.0], [13.6], [True], zeta_h=0.0, x_h2=0.5, source="bogus")
    # Mismatched photon group edges raise even when CR-UV is inactive
    ph_bad = PhotonGroups(np.array([0.5, 5.0]), np.array([5.0, 12.0]), np.zeros(2), np.array([2.0, 8.0]))
    inp_off = cell.CellInputs(T=100.0, n_H=10.0, n_e=1e-2, gas={})
    with pytest.raises(ValueError, match="do not match model groups"):
        cell._with_cr_uv_photons(ph_bad, np.array([1.0, 5.6]), np.array([5.6, 11.2]), inp_off)


def test_u61_dark_ice_receives_cr_uv_thermal_spikes():
    """In dark cores (dark=True, photons=None), CR-UV thermal spikes still fire via photons_cr."""
    from pycalima.gsd import ice
    from pycalima.gsd.spikes import SpikeYieldTable

    L0, L1 = PK.standard_groups()
    sp = SpikeYieldTable.build(material="silicate", a_min=5e-8, a_max=3e-6, n_a=8, n_E=12)
    inp = cell.CellInputs(T=15.0, n_H=1e4, n_e=1e-6, gas={"O": 1e-3}, zeta_cr=1e-15, x_h2=0.5)
    ph_cr = cell._cr_uv_photon_groups(L0, L1, inp)
    a = np.geomspace(5e-8, 2e-5, 6)
    st_no = ice.equilibrium_ice(a, 12.0, 1e-3, 15.0, 0.0, dark=True, G0_cr=cell.resolve_cr_uv_g0(inp),
                                zeta_cr=None, spikes=sp, photons_cr=None)
    st_cr = ice.equilibrium_ice(a, 12.0, 1e-3, 15.0, 0.0, dark=True, G0_cr=cell.resolve_cr_uv_g0(inp),
                                zeta_cr=None, spikes=sp, photons_cr=ph_cr)
    assert np.all(st_no.F_des_spike == 0.0)
    assert np.any(st_cr.F_des_spike > 0.0)
    assert st_cr.F_des_spike[0] > st_cr.F_des_spike[-1]
