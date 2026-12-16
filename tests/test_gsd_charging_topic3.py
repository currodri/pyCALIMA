"""Topic 3 tests: charging memory/speed compaction (OPT L0, float32 pool, P_tr float64, OPT L11, OPT L1+),
CODE A3 per-species ion recombination gating, and CODE D15 binary fission."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pycalima.gsd import cell, charging, grid as gmod
from pycalima.models.dust_charge import rt_group_charging as rg

pytestmark = pytest.mark.gsd_quick

GROUPS = (rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1)
M_H = charging.M_H
AMU = 1.66053906660e-24


def _photons(G0=1.7, T_bb=3e4, e_max=13.6):
    ev, kb = 1.602176634e-12, 8.617333262e-5
    L0, L1 = np.asarray(GROUPS[0], float), np.asarray(GROUPS[1], float)
    E = np.geomspace(0.1, L1[-1], 4000)
    uE = E ** 3 / np.expm1(np.minimum(E / (kb * T_bb), 700.0))
    b = (E >= 6.0) & (E <= 13.6)
    uE = uE * G0 * 5.33e-14 / np.trapezoid(uE[b], E[b])
    uE[E > e_max] = 0.0
    return charging.PhotonGroups.from_photon_density(E, uE / (E * ev), L0, L1)


def _state(gr, total=1e-26):
    a = gr.a_centres
    m = np.sqrt(gr.m_edges[:-1] * gr.m_edges[1:])
    N = a ** (-2.5)
    s = total / float(np.sum(N * m))
    return N * s, N * m * s


def test_opt_l0_and_float32_pool_memory_and_accuracy():
    """OPT L0 + deduplicated float32 pool (with P_tr in float64) cuts RAM dramatically and matches float64."""
    gr = gmod.MassGrid.from_radii(1e-7, 1e-5, 2, 3.3)
    N, M = _state(gr)
    pool = {}
    ch32 = charging.AreaNodeCharging("silicate", gr, radii_per_bin=3, groups=GROUPS,
                                     u_grid=charging.RAMSES_U_GRID, dtype=np.float32, shared_pool=pool)
    ch32_shared = charging.AreaNodeCharging("forsterite", gr, radii_per_bin=3, groups=GROUPS,
                                            u_grid=charging.RAMSES_U_GRID, dtype=np.float32, shared_pool=pool)
    ch64 = charging.AreaNodeCharging("silicate", gr, radii_per_bin=3, groups=GROUPS,
                                     u_grid=charging.RAMSES_U_GRID, dtype=np.float64)

    # Edge deduplication: n_bins * (3 - 1) + 1 unique tables, not n_bins * 3
    expected_unique = gr.n_bins * 2 + 1
    assert len(ch32._pool) == expected_unique
    # Second chain sharing the same charging material adds zero tables
    assert len(ch32_shared._pool) == expected_unique
    # P_tr stays float64 while K, H are float32
    sample_tab = ch32.node_tables[0][0]
    assert sample_tab["K"].dtype == np.float32
    assert sample_tab["P_tr"].dtype == np.float64
    # Base table RAM is ~2x smaller in float32 vs float64
    assert ch32.table_bytes() < 0.6 * ch64.table_bytes()

    ph = _photons(G0=1.7)
    for T, ne in ((100.0, 0.02), (8000.0, 0.1), (1e7, 3.6e-3)):
        st32, _ = ch32.solve(N, M, ph, T, ne, recomb="cell")
        st64, _ = ch64.solve(N, M, ph, T, ne, recomb="cell")
        # OPT L0: blended ChargeState tables omit full 3-D K/H and slice log10_Thot to 2 rows
        gt0 = st32.model.tables[0]
        assert "K" not in gt0.t and "H" not in gt0.t
        assert "Kg" in gt0.t and gt0.t["log10_Thot"].size == 2
        # Accuracy vs float64 within 1e-4
        np.testing.assert_allclose(st32.Zmean, st64.Zmean, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(st32.Zsigma, st64.Zsigma, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(st32.Gamma, st64.Gamma, rtol=1e-4, atol=1e-30)
        np.testing.assert_allclose(st32.Lambda, st64.Lambda, rtol=1e-4, atol=1e-30)
        np.testing.assert_allclose(st32.ion_focusing(1.0, cap=charging.NPZ_CAP),
                                   st64.ion_focusing(1.0, cap=charging.NPZ_CAP), rtol=1e-4)
        np.testing.assert_allclose(st32.alpha, st64.alpha, rtol=1e-4, atol=1e-30)


def test_code_a3_recomb_gate_shifts_low_ip_ions_and_preserves_legacy_default():
    """CODE A3: recomb_gate=False matches legacy ungated ions; recomb_gate=True gates low-IP ions at recomb_Zth."""
    gr = gmod.MassGrid.from_radii(1e-7, 1e-6, 1, 2.24)
    N, M = _state(gr)
    ph = _photons(G0=100.0)
    ch_off = charging.AreaNodeCharging("graphite", gr, radii_per_bin=2, groups=GROUPS,
                                       u_grid=charging.RAMSES_U_GRID, recomb_gate=False)
    ch_on = charging.AreaNodeCharging("graphite", gr, radii_per_bin=2, groups=GROUPS,
                                      u_grid=charging.RAMSES_U_GRID, recomb_gate=True)
    # Metal-dominated CNM/PDR gas (Fe+ with low IP = 7.9 eV, Z_th <= 0 on small grains)
    ions_tagged = [(0.1, 1.0, 55.845 * AMU, "Fe")]
    ions_plain = [(0.1, 1.0, 55.845 * AMU)]
    st_off_tagged, _ = ch_off.solve(N, M, ph, 100.0, 0.1, ions=ions_tagged)
    st_off_plain, _ = ch_off.solve(N, M, ph, 100.0, 0.1, ions=ions_plain)
    np.testing.assert_allclose(st_off_tagged.Zmean, st_off_plain.Zmean, rtol=1e-14)
    st_on, _ = ch_on.solve(N, M, ph, 100.0, 0.1, ions=ions_tagged)
    # Gating Fe+ recombination above Z_th removes positive ion capture -> grain charge is lower (or equal)
    assert np.all(st_on.Zmean <= st_off_tagged.Zmean + 1e-12)
    # Pure H+ at low charge (well below H+ Z_th) is identical
    ions_h = [(0.1, 1.0, M_H, "H")]
    st_h_off, _ = ch_off.solve(N, M, _photons(G0=0.01), 100.0, 0.1, ions=ions_h)
    st_h_on, _ = ch_on.solve(N, M, _photons(G0=0.01), 100.0, 0.1, ions=ions_h)
    np.testing.assert_allclose(st_h_on.Zmean, st_h_off.Zmean, rtol=1e-12, atol=1e-12)


def test_opt_l1_plus_disruption_skip_gate_avoids_solve_radii_in_cnm(monkeypatch):
    """OPT L1+: in cold/warm ISM cells where disruption cannot occur, precool skips solve_radii completely."""
    gr = gmod.MassGrid.from_radii(1e-7, 1e-5, 2, 3.3)
    N, M = _state(gr)
    ch = charging.AreaNodeCharging("silicate", gr, radii_per_bin=3, groups=GROUPS, u_grid=charging.RAMSES_U_GRID)
    calls = []
    orig = ch.solve_radii

    def spy(*args, **kwargs):
        calls.append(args[0])
        return orig(*args, **kwargs)

    monkeypatch.setattr(ch, "solve_radii", spy)
    c = cell.Composition(gr, N, M, key="Si", per_gram=1.0 / (172.24 * AMU), material="silicate", charging=ch)
    inp = cell.CellInputs(T=100.0, n_H=30.0, n_e=0.02, gas={"Si": 1e-5}, photons=_photons(G0=1.7))
    pre = cell.precool([c], inp)
    assert len(calls) == 0
    assert not pre.explosion[0].has(("th", "f", "em"))


@pytest.mark.parametrize("n_bins_dec", [1, 2, 4])
def test_code_d15_binary_fission_conserves_mass_and_doubles_number(n_bins_dec):
    """CODE D15: explosion_route='binary' conserves exact mass and doubles in-grid fragment number."""
    gr = gmod.MassGrid.from_radii(1e-7, 1e-5, n_bins_dec, 3.3)
    N = np.zeros(gr.n_bins)
    M = np.zeros(gr.n_bins)
    # Put grains in the top bin only so binary daughters (m/2) land inside the grid
    top = gr.n_bins - 1
    m_top = math.sqrt(gr.m_edges[top] * gr.m_edges[top + 1])
    N[top] = 1e-6
    M[top] = N[top] * m_top
    c = cell.Composition(gr, N, M, key="Si", per_gram=1.0 / (172.24 * AMU), material="silicate")
    # Constant rate only on top bin so daughters don't cascade
    a_mid = float(gr.a_edges[top])
    expl = (np.array([gr.a_edges[0], a_mid * 0.999, a_mid * 1.001, gr.a_edges[-1]]),
            np.array([0.0, 0.0, 1e-5, 1e-5]))
    opt = cell.Options(processes=frozenset({"explosion"}), explosion_route="binary", explosion_cascade=False)
    N1, M1, to_gas = cell._explode(c, gr, N.copy(), M.copy(), expl, dt=1e5, opt=opt)
    assert float(M1.sum()) + to_gas == pytest.approx(float(M.sum()), rel=1e-13)
    assert to_gas == 0.0
    # Each exploded parent (fraction 1 - exp(-k*dt)) produces 2 in-grid daughters -> net delta N = +dN
    dN_expected = float(N[top]) * (1.0 - math.exp(-1.0))
    assert float(N1.sum()) - float(N.sum()) == pytest.approx(dN_expected, rel=1e-6)
    # Invalid explosion_route is rejected
    with pytest.raises(ValueError, match="explosion_route"):
        cell._explode(c, gr, N.copy(), M.copy(), expl, dt=1e5, opt=cell.Options(explosion_route="invalid"))
