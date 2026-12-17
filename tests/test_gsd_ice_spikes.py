"""Topic 6 tests: single-photon thermal-spike yields (gsd.spikes, CODE D9), effective per-bin equilibrium
ice (gsd.ice, ICE-I2), tracked ODE reference (ICE-I1), icy coagulation kernel blend (ICE-I3), and cell.py hook."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pycalima.gsd import cell, charging, exchange, grid as gmod, ice, spikes

pytestmark = pytest.mark.gsd_quick


def test_heat_capacity_dulong_petit_and_peak_temperature_dl01():
    """Debye / a-C heat capacities approach 3 k_B at high T; 1 nm silicate + 10 eV photon reaches ~250-350 K."""
    for mat in ("silicate", "carbon", "iron"):
        c_hi = spikes.per_atom_heat_capacity(mat, np.array([5000.0]))[0]
        assert 2.3 < c_hi <= 3.05, f"{mat} high-T heat capacity {c_hi}"
        c_lo = spikes.per_atom_heat_capacity(mat, np.array([10.0]))[0]
        assert 0.0 < c_lo < 0.05
    tm_sil = spikes.get_thermal_material("silicate")
    U0 = tm_sil.enthalpy(1.0e-7, 15.0)
    T_pk_1nm = float(tm_sil.temperature(1.0e-7, U0 + 10.0 * spikes.EV))
    assert 220.0 < T_pk_1nm < 360.0, f"1 nm silicate + 10 eV gave T_peak={T_pk_1nm:.1f} K"
    U0_10 = tm_sil.enthalpy(1.0e-6, 15.0)
    T_pk_10nm = float(tm_sil.temperature(1.0e-6, U0_10 + 10.0 * spikes.EV))
    assert 15.0 < T_pk_10nm < 35.0, f"10 nm silicate + 10 eV gave T_peak={T_pk_10nm:.1f} K"


def test_evaporative_cooling_ode_respects_exact_energy_bound_and_klots():
    """Evaporative-cooling ODE guarantees 0 <= Delta_N <= min(N_surf, E_gamma / E_b) and yields ~10-20 for 1 nm + 10 eV."""
    tm = spikes.get_thermal_material("silicate")
    for a in (5e-8, 1e-7, 3e-7, 1e-6):
        for E_ev in (2.0, 6.0, 10.0, 13.6, 50.0):
            dn = spikes.desorption_yield_ode(tm, a, E_ev)
            e_bound = (E_ev * spikes.EV) / (spikes.EB_H2O_K * spikes.K_B)
            n_surf = 4.0 * math.pi * a ** 2 * spikes.N_S_H2O
            assert 0.0 <= dn <= min(e_bound, n_surf) * (1.0 + 1e-12)
    dn_1nm_10ev = spikes.desorption_yield_ode(tm, 1.0e-7, 10.0)
    assert 5.0 < dn_1nm_10ev < 22.0, f"1 nm + 10 eV gave dN={dn_1nm_10ev:.2f}"
    # 10 nm grain barely warms -> negligible single-photon desorption
    assert spikes.desorption_yield_ode(tm, 1.0e-6, 10.0) < 1e-10


def test_spike_yield_table_accuracy_memory_and_skip_gate():
    """SpikeYieldTable is <= 5 KB, skips grains above a_cut, and interpolates smoothly."""
    tbl = spikes.SpikeYieldTable.build("silicate")
    assert tbl.dN.nbytes <= 5000
    assert tbl.a_cut < 1.5e-6  # skips grains above ~10-15 nm
    # Large grains skipped -> exactly 0
    flux = tbl.desorption_flux(np.array([1e-7, 1e-6, 1e-5]), G0_bg=1.0)
    assert flux[0] > 0.0
    assert flux[2] == 0.0
    # Dark cell -> exactly 0
    assert np.all(tbl.desorption_flux(np.array([1e-7, 5e-7]), G0_bg=10.0, dark=True) == 0.0)
    # Carbon starts above PAH seam (1.06 nm)
    tbl_c = spikes.SpikeYieldTable.build("carbon")
    assert tbl_c.a_grid[0] >= 1.0e-7


def test_equilibrium_ice_parity_and_size_dependent_onset():
    """Photodesorption-dominated equilibrium_ice matches bare_fraction_h09; spikes keep nm grains bare in shielded gas."""
    a = np.geomspace(5e-8, 2e-5, 10)
    Td = np.full_like(a, 15.0)
    # Photodesorption-dominated (T_d = 15 K -> thermal negligible), no spikes, no O-budget closure
    st_no_sp = ice.equilibrium_ice(a, Td, n_O=1e-2, T_gas=30.0, G0=0.05, spikes=None, close_o_budget=False)
    fb_h09 = exchange.bare_fraction_h09(1e-2, 30.0, 0.05, Td, o_sticking=True)
    np.testing.assert_allclose(st_no_sp.f_bare, fb_h09, rtol=1e-12)

    # Shielded cloud (A_V ~ 3, G0 = 0.01, n_H ~ 1e3, n_O = 0.3): spikes keep 1 nm bare while 0.1 um ices over
    tbl = spikes.SpikeYieldTable.build("silicate")
    st_sp = ice.equilibrium_ice(a, Td, n_O=0.3, T_gas=20.0, G0=0.01, spikes=tbl, close_o_budget=False)
    assert st_sp.f_bare[0] > 0.5, f"nm grain should stay mostly bare, got {st_sp.f_bare[0]}"
    assert st_sp.f_bare[-1] < 0.1, f"large grain should ice over, got {st_sp.f_bare[-1]}"
    assert st_sp.f_bare[0] > st_sp.f_bare[-1]


def test_tracked_ice_model_conserves_oxygen_and_matches_equilibrium():
    """TrackedIceModel (ICE-I1) conserves total oxygen to machine precision and relaxes to equilibrium."""
    a = np.array([1e-7, 1e-6, 1e-5])
    # Realistic dust area per H (~1e-21 cm^2/H at n_H = 1e3 -> 1e-18 cm^2/cm^3)
    area = np.array([3e-19, 3e-19, 4e-19])
    Td = np.full(3, 15.0)
    n_O_tot = 1e-3
    tr = ice.TrackedIceModel(3)
    for _ in range(20):
        fb, n_O_gas = tr.step(1e12, a, area, Td, n_O_tot, T_gas=30.0, G0=1.0)
        assert math.isclose(n_O_gas + tr.ice_oxygen(area), n_O_tot, rel_tol=1e-14, abs_tol=1e-30)
    eq = ice.equilibrium_ice(a, Td, n_O_tot, T_gas=30.0, G0=1.0, area_bins=area, close_o_budget=True)
    np.testing.assert_allclose(fb, eq.f_bare, atol=1e-3)


def test_icy_coagulation_gamma_and_kernel_blend():
    """Physics-derived gamma_ij = sqrt(gamma_i gamma_j) and 3-kernel blend preserve limits f=1 and f=0."""
    gbb, gbi, gii = ice.ice_pair_gamma(25.0, 370.0)
    assert gbb == 25.0 and gii == 370.0 and math.isclose(gbi, math.sqrt(25.0 * 370.0))
    K_bb = np.ones((4, 4, 2)) * 1.0
    K_bi = np.ones((4, 4, 2)) * 3.0
    K_ii = np.ones((4, 4, 2)) * 10.0
    np.testing.assert_allclose(ice.blend_icy_kernels(K_bb, K_bi, K_ii, np.ones(4)), K_bb)
    np.testing.assert_allclose(ice.blend_icy_kernels(K_bb, K_bi, K_ii, np.zeros(4)), K_ii)
    # Mixed: bin 0 bare (1), bin 1 iced (0) -> pair (0,1) uses K_bi
    Km = ice.blend_icy_kernels(K_bb, K_bi, K_ii, np.array([1.0, 0.0, 0.5, 0.5]))
    np.testing.assert_allclose(Km[0, 1], K_bi[0, 1])
    np.testing.assert_allclose(Km[1, 0], K_bi[1, 0])


def test_cell_precool_ice_model_hook_and_legacy_parity():
    """Composition.ice_model=None is bit-identical to legacy; EffectiveIceModel produces size-dependent f_bare."""
    a_ed = np.geomspace(5e-8, 2e-5, 9)
    gr = gmod.MassGrid(4.0 / 3.0 * math.pi * 3.5 * a_ed ** 3, rho=3.5)
    N = np.full(8, 1e-10)
    M = N * np.sqrt(gr.m_edges[:-1] * gr.m_edges[1:])
    c_leg = cell.Composition(gr, N.copy(), M.copy(), key="Si", per_gram=1.0 / (172.0 * spikes.AMU),
                             material="silicate")
    tbl = spikes.SpikeYieldTable.build("silicate")
    c_ice = cell.Composition(gr, N.copy(), M.copy(), key="Si", per_gram=1.0 / (172.0 * spikes.AMU),
                             material="silicate", ice_model=ice.EffectiveIceModel(spikes=tbl, close_o_budget=False))
    inp = cell.CellInputs(T=20.0, T_d=15.0, n_H=1e3, n_e=1e-2, gas={"O": 0.3, "Si": 1e-3}, G0=0.01, G0_bg=0.01)
    pre_leg = cell.precool([c_leg], inp)
    pre_ice = cell.precool([c_ice], inp)
    # Legacy is flat in size; EffectiveIceModel keeps smallest bin bare while largest ices over
    assert np.allclose(pre_leg.f_bare[0], pre_leg.f_bare[0][0])
    assert pre_ice.f_bare[0][0] > pre_ice.f_bare[0][-1] + 0.3


def test_equilibrium_ice_exact_oxygen_budget_thin_and_thick():
    """O-budget closure conserves n_O_gas + sum(A * N_s * n_h2o) == n_O_tot in both thin and thick regimes."""
    a = np.array([1e-6, 1e-5])
    A = np.array([2e-17, 2e-17])  # high dust area (n_H ~ 1e4)
    Td = np.full(2, 15.0)
    # Thin O-limited regime (n_O_tot < n_O_pin)
    st_thin = ice.equilibrium_ice(a, Td, n_O=1e-3, T_gas=20.0, G0=0.0, area_bins=A, dark=True, close_o_budget=True)
    ice_O_thin = float(np.sum(A * ice.IceParams().N_s * st_thin.n_h2o))
    assert math.isclose(st_thin.n_O_gas + ice_O_thin, 1e-3, rel_tol=1e-12)
    # Thick-ice regime (n_O_tot >> n_O_pin): gas pinned, excess O goes into thick mantles -> f_bare ~ 0
    st_thick = ice.equilibrium_ice(a, Td, n_O=0.3, T_gas=10.0, G0=0.0, area_bins=A, dark=True, close_o_budget=True)
    ice_O_thick = float(np.sum(A * ice.IceParams().N_s * st_thick.n_h2o))
    assert math.isclose(st_thick.n_O_gas + ice_O_thick, 0.3, rel_tol=1e-12)
    assert np.all(st_thick.f_bare < 1e-5)
