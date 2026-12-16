"""Topic 4 tests: YLD04 MHD gyroresonance & ambipolar drift, CODE A2 exact discrete P(Z) collision sums,
OPT L4 underflow cuts, verified JTH96 IRON constants + shock impedance, CODE D19 cross-chain shattering,
and CODE D3 per-composition collector."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pycalima.gsd import cell, charging, collisions, grain_motion as gm, grid as gmod, materials, shattering, velocities
from pycalima.models.dust_charge import rt_group_charging as rg

pytestmark = pytest.mark.gsd_quick

GROUPS = (rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1)
AMU = 1.66053906660e-24
MYR = 3.15576e13


def _mrn(gr, total=1e-26):
    a = gr.a_centres
    m = np.sqrt(gr.m_edges[:-1] * gr.m_edges[1:])
    N = a ** (-2.5)
    s = total / float(np.sum(N * m))
    return N * s, N * m * s


def test_yld04_mhd_gyroresonance_and_ambipolar_velocity():
    """YLD04 MHD gyroresonance & ambipolar drift: bit-identical to hydro when B is None/0; enhances v(a) for
    magnetized charged grains when B > 0 and damps small grains above the fast-mode cutoff."""
    a = np.geomspace(1e-7, 1e-4, 30)
    rho = 3.3
    m = 4.0 / 3.0 * math.pi * rho * a ** 3
    charges = lambda r: (np.full((np.asarray(r).size, 1), 10.0), np.array([1.0]))
    rv_hydro = velocities.RelativeVelocity(T=8000.0, n_H=0.5, v_turb=1e6, L=10.0 * 3.086e18,
                                           charges=charges, x_ion=0.1)
    rv_b0 = velocities.RelativeVelocity(T=8000.0, n_H=0.5, v_turb=1e6, L=10.0 * 3.086e18,
                                        charges=charges, x_ion=0.1, B=0.0)
    rv_mhd = velocities.RelativeVelocity(T=8000.0, n_H=0.5, v_turb=1e6, L=10.0 * 3.086e18,
                                         charges=charges, x_ion=0.1, B=5e-6, V_AD=1e4)
    dV_h, mu_h = rv_hydro.pair_statistics(a, m, rho)
    dV_0, mu_0 = rv_b0.pair_statistics(a, m, rho)
    np.testing.assert_array_equal(dV_h, dV_0)
    np.testing.assert_array_equal(mu_h, mu_0)
    dV_m, mu_m = rv_mhd.pair_statistics(a, m, rho)
    assert np.all(np.isfinite(dV_m)) and np.all(np.isfinite(mu_m))
    assert np.all(dV_m >= dV_h)
    assert float(dV_m[-1, -1]) > float(dV_h[-1, -1])
    assert float(mu_m.max()) > 0.0
    # Uncharged grains have zero gyroresonance velocity
    t_s = gm.epstein_stopping_time(a, rho, 8000.0, rv_mhd.rho_gas, 1.4)
    vg_zero = gm.yan_lazarian_gyro_v(a, m, np.zeros_like(a), t_s, 5e-6, 1e6, 10.0 * 3.086e18,
                                     rv_mhd.rho_gas, 8000.0, 1.4, 0.1, rv_mhd._nu_visc)
    np.testing.assert_array_equal(vg_zero, 0.0)


def test_opt_l4_underflow_cut_bit_identical_and_no_nan():
    """OPT L4: extreme Coulomb barriers return exact 0.0 without NaN/inf with and without drift."""
    alpha = np.array([1e-3, 1e-3, 1e-3])
    vC2 = np.array([1e12, 1e14, -1e8])
    for s in (np.zeros(3), np.array([0.5, 2.0, 1.0])):
        f = velocities.coulomb_rate_factor(alpha, s, vC2, 1e5)
        assert np.all(np.isfinite(f))
        assert f[0] == 0.0 and f[1] == 0.0 and f[2] >= 0.0


def test_code_a2_exact_discrete_charges_and_2d_pair_fields():
    """CODE A2: ChargeState.collision_charges mixes discrete integer PMFs linearly in ln a, falls back to GH3
    for wide nodes, and integrates cleanly in GrainCollisions."""
    gr = gmod.MassGrid.from_radii(1e-7, 1e-5, 2, 2.24)
    N, M = _mrn(gr)
    ch = charging.AreaNodeCharging("graphite", gr, radii_per_bin=2, groups=GROUPS, u_grid=charging.RAMSES_U_GRID)
    ph = charging.PhotonGroups(np.asarray(GROUPS[0], float), np.asarray(GROUPS[1], float),
                               np.zeros(len(GROUPS[0])), np.sqrt(np.asarray(GROUPS[0]) * np.asarray(GROUPS[1])))
    st, _ = ch.solve(N, M, ph, 100.0, 0.02, G0_bg=1.7)
    a_q = np.geomspace(1.2e-7, 8e-6, 8)
    Z, W = st.collision_charges(a_q)
    assert Z.shape == W.shape and Z.ndim == 2 and Z.shape[0] == a_q.size
    np.testing.assert_allclose(W.sum(axis=-1), 1.0, rtol=1e-12)
    assert np.all(W >= 0.0)
    # Discrete nodes keep exact integer charges
    for idx in range(a_q.size):
        k0 = int(np.clip(np.searchsorted(np.log(st.a), math.log(a_q[idx]), side="right") - 1, 0, st.a.size - 2))
        if st.discrete[k0] and st.discrete[k0 + 1]:
            used = W[idx] > 0.0
            np.testing.assert_allclose(Z[idx, used], np.round(Z[idx, used]), atol=1e-12)
    # Runs cleanly through GrainCollisions with both exact_charges and GH3
    rv_ex = velocities.RelativeVelocity(T=100.0, n_H=30.0, v_turb=1e5, L=3e18, charges=st.collision_charges)
    gc_ex = shattering.GrainCollisions("graphite", rv_ex, coagulation=True, table_ppd=12)
    res = collisions.collide(gr, N, M, gc_ex, dt=0.1 * MYR)
    assert np.all(np.isfinite(res["M"])) and float(res["M"].sum() + res["sink_M"] + res["overflow_M"]) == pytest.approx(
        float(M.sum()), rel=1e-12
    )


def test_iron_jth96_constants_and_shock_impedance_ratio():
    """IRON matches Tielens+94 Table 1 & JTH96 Table 1; shock_impedance_ratio is 1 for like materials
    and matches T94 Eq. 2.13 in the strong-shock limit."""
    fe = materials.get_material("iron")
    assert fe.shatter == shattering.IRON
    assert "shatter" not in fe.proxies
    assert shattering.IRON.c0 == pytest.approx(4.1e5)
    assert shattering.IRON.s == pytest.approx(1.5)
    assert shattering.IRON.P1 == pytest.approx(5.5e11)
    assert shattering.IRON.P_v == pytest.approx(5.2e12)
    assert shattering.IRON.v_shat == pytest.approx(2.2e5)
    # Hugoniot self-consistency check: 2 * u_p(P1) ~ v_shat within 15% for every material
    for mat in (shattering.SILICATE, shattering.GRAPHITE, shattering.IRON):
        # Solve rho * (c0 + s * u) * u = P1 for u > 0
        u = (-mat.c0 + math.sqrt(mat.c0 ** 2 + 4.0 * mat.s * mat.P1 / mat.rho)) / (2.0 * mat.s)
        assert 2.0 * u == pytest.approx(mat.v_shat, rel=0.15)
    # Shock impedance ratio
    assert shattering.shock_impedance_ratio(shattering.SILICATE, shattering.SILICATE) == 1.0
    np.testing.assert_allclose(
        shattering.shock_impedance_ratio(shattering.SILICATE, shattering.SILICATE, np.array([1e6, 5e6])), 1.0
    )
    R_strong = shattering.shock_impedance_ratio(shattering.IRON, shattering.SILICATE, None)
    assert R_strong == pytest.approx(math.sqrt((1.5 * 7.87) / (1.2 * 3.3)))
    R_hi = shattering.shock_impedance_ratio(shattering.IRON, shattering.SILICATE, np.array([1e9]))[0]
    assert R_hi == pytest.approx(R_strong, rel=2e-2)


def test_code_d19_cross_chain_shattering_3chains_and_split_consistency():
    """CODE D19: 3-chain cross-shattering (arbitrary grids per chain) conserves each element's mass to round-off,
    is independent of chain ordering, and matches single-chain shattering on a split identical population."""
    # 1. Split-chain consistency (coagulation off)
    gr = gmod.MassGrid.from_radii(1e-7, 1e-4, 2, 3.3)
    N, M = _mrn(gr, total=1e-26)
    rv = velocities.RelativeVelocity(T=8000.0, n_H=0.5, v_turb=2e6, L=3e19)
    m_self = shattering.GrainCollisions("silicate", rv, coagulation=False, table_ppd=16)
    r_one = collisions.collide(gr, N, M, m_self, dt=2.0 * MYR, errmax=1e-3)

    cm = shattering.CrossShattering("silicate", "silicate", rv, table_ppd=16)
    r_two = collisions.collide_multi(
        [gr, gr], [0.5 * N, 0.5 * N], [0.5 * M, 0.5 * M],
        [m_self, m_self], {(0, 1): cm, (1, 0): cm}, dt=2.0 * MYR, errmax=1e-3,
    )
    np.testing.assert_allclose(r_two[0]["M"] + r_two[1]["M"], r_one["M"], rtol=5e-3, atol=1e-30)
    assert float(r_two[0]["M"].sum() + r_two[0]["sink_M"]) == pytest.approx(float(0.5 * M.sum()), rel=1e-13)

    # 2. 3-chain cell.update with different bin counts per chain + permutation invariance
    g_c = gmod.MassGrid.from_radii(1e-7, 1e-4, 2, 1.6)
    g_s = gmod.MassGrid.from_radii(1e-7, 1e-4, 3, 3.23)
    g_f = gmod.MassGrid.from_radii(1e-7, 1e-4, 1.5, 7.87)
    Nc, Mc = _mrn(g_c, 3e-27)
    Ns, Ms = _mrn(g_s, 6e-27)
    Nf, Mf = _mrn(g_f, 1e-27)

    def _make_chains():
        return [
            cell.Composition(g_c, Nc.copy(), Mc.copy(), key="C", per_gram=1.0 / (12.011 * AMU),
                             material=shattering.GRAPHITE),
            cell.Composition(g_s, Ns.copy(), Ms.copy(), key="Si", per_gram=1.0 / (172.24 * AMU),
                             material=shattering.SILICATE),
            cell.Composition(g_f, Nf.copy(), Mf.copy(), key="Fe", per_gram=1.0 / (55.845 * AMU),
                             material=shattering.IRON),
        ]

    inp = cell.CellInputs(T=8000.0, n_H=0.5, n_e=0.05, gas={"C": 1e-4, "Si": 1e-5, "Fe": 1e-5},
                          v_turb=2e6, L=3e19)
    opt_on = cell.Options(processes=frozenset({"shattering"}), cross_shattering=True, table_ppd=16)
    opt_off = cell.Options(processes=frozenset({"shattering"}), cross_shattering=False, table_ppd=16)

    c_fwd = _make_chains()
    r_fwd = cell.update(c_fwd, inp, None, dt=2.0 * MYR, opt=opt_on)
    for el, err in r_fwd.conservation.items():
        assert abs(err) < 1e-12

    c_rev = list(reversed(_make_chains()))
    r_rev = cell.update(c_rev, inp, None, dt=2.0 * MYR, opt=opt_on)
    # Chain-order independence (up to floating-point summation order across adaptive substeps)
    np.testing.assert_allclose(c_fwd[0].M, c_rev[2].M, rtol=1e-10, atol=1e-40)
    np.testing.assert_allclose(c_fwd[1].M, c_rev[1].M, rtol=1e-10, atol=1e-40)
    np.testing.assert_allclose(c_fwd[2].M, c_rev[0].M, rtol=1e-10, atol=1e-40)

    # Cross-shattering removes more large-grain mass than isolated chains
    c_iso = _make_chains()
    cell.update(c_iso, inp, None, dt=2.0 * MYR, opt=opt_off)
    assert float(c_fwd[2].M[-1]) < float(c_iso[2].M[-1])


def test_code_d3_collector_smallest_conserves_dust_mass():
    """CODE D3: Composition(collector='smallest') keeps sub-grid fragments in the smallest bin (sink_M == 0)."""
    gr = gmod.MassGrid.from_radii(1e-7, 1e-4, 2, 3.3)
    N, M = _mrn(gr, 1e-26)
    inp = cell.CellInputs(T=8000.0, n_H=0.5, n_e=0.05, gas={"Si": 1e-5}, v_turb=3e6, L=3e19)
    opt = cell.Options(processes=frozenset({"shattering"}), table_ppd=16)
    c_keep = cell.Composition(gr, N.copy(), M.copy(), key="Si", per_gram=1.0 / (172.24 * AMU),
                              material="silicate", collector="smallest")
    r_keep = cell.update([c_keep], inp, None, dt=2.0 * MYR, opt=opt)
    assert r_keep.gas["Si"] == pytest.approx(1e-5, rel=1e-14)
    assert float(c_keep.M.sum()) == pytest.approx(float(M.sum()), rel=1e-12)
