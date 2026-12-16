"""The compact area-node charge table without local photons (pycalima.gsd.isrf_table): its lookup's invariants on
synthetic planes, its file, and one small real build against the charge solve it tabulates."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pycalima.gsd import isrf_table as it
from pycalima.models.dust_charge import charging_isrf_tables as cit

pytestmark = pytest.mark.gsd_quick

LT = np.linspace(1.0, 6.0, 11)          # the block's T edge (1e4 K) is node 6
LX = np.linspace(-4.0, 2.0, 7)          # the block's x edge (1e-2) is node 2


def _synthetic(seed=0, nq=len(cit.QUANTITIES), material="graphite", dtype=np.float32):
    """Random planes on 3 radii; lambda_1 positive, sigma positive, magnitudes away from zero."""
    rng = np.random.default_rng(seed)
    radii = np.array([1e-7, 1e-6, 1e-5])
    iT, jX = it._block_index(LT, LX)
    q = rng.uniform(0.5, 3.0, (radii.size, nq, LT.size, LX.size))
    qb = rng.uniform(0.5, 3.0, (radii.size, 2, nq, iT, LX.size - jX))
    q[:, 2] -= 60.0
    qb[:, :, 2] -= 60.0
    return it.AreaNodeISRF(material, q, qb, radii, LT, LX, it.Y_NODES, dtype=dtype)


def test_lookup_at_the_nodes_returns_the_planes():
    t = _synthetic()
    G0 = 3.0
    for k, a in enumerate(t.radii):
        for i in (0, 4, 6, 7, 10):
            for j in (0, 1, 2, 5, 6):
                T, ne = 10.0 ** LT[i], G0 * 10.0 ** LX[j]
                for m, y in enumerate(t.y_nodes):
                    got = t.lookup(a, T, ne, G0, y * ne)
                    inside = i < t.iT and j >= t.jX
                    q = t.q[k, :, i, j] if (m == 0 or not inside) else t.qb[k, m - 1, :, i, j - t.jX]
                    np.testing.assert_allclose([got["Zmean"], got["Zsigma"], math.log(got["Gamma"] / G0),
                                                got["Lambda"] / (ne * math.sqrt(T))], q[:4], rtol=1e-13)
                    np.testing.assert_allclose(np.log(got["D"]), q[4:8], rtol=1e-13)
                    np.testing.assert_allclose(np.log(got["alpha"]), q[8:], rtol=1e-13)


def test_lookup_is_continuous_across_the_block_edges_and_clamps_y():
    t = _synthetic(1)
    G0, a = 1.0, 3e-7
    for lt, lx in ((4.0, -1.0), (2.0, -2.0)):          # on the block's edges, approached from both sides
        T, ne = 10.0 ** lt, G0 * 10.0 ** lx
        for dT, dx in ((1 + 1e-9, 1.0), (1 - 1e-9, 1.0), (1.0, 1 + 1e-9), (1.0, 1 - 1e-9)):
            a0 = t.lookup(a, T, ne, G0, 0.2 * ne)
            a1 = t.lookup(a, T * dT, ne * dx, G0, 0.2 * ne * dx)
            assert a1["Zmean"] == pytest.approx(a0["Zmean"], rel=1e-6)
            assert a1["Lambda"] == pytest.approx(a0["Lambda"], rel=1e-6)
    T, ne = 100.0, 1.0
    np.testing.assert_allclose(t.lookup(a, T, ne, G0, 1e-3 * ne)["Zmean"], t.lookup(a, T, ne, G0, 0.1 * ne)["Zmean"],
                               rtol=1e-15)
    np.testing.assert_allclose(t.lookup(a, T, ne, G0, 3.0 * ne)["Zmean"], t.lookup(a, T, ne, G0, ne)["Zmean"],
                               rtol=1e-15)


def test_radius_blend_scales_the_planes_as_powers_of_a():
    """Planes that are exact powers of a (<Z> ~ a, sigma ~ a^1/2, lambda_1 ~ a^2, Gamma_1 ~ a^2) are interpolated
    exactly between the radii in float64, and to < 1e-6 in float32."""
    for dt, tol in ((np.float64, 1e-12), (np.float32, 5e-6)):
        t = _synthetic(2, dtype=dt)
        for k, a in enumerate(t.radii):
            t.q[k, 0], t.q[k, 1], t.q[k, 3] = 5.0 * a / 1e-6, 2.0 * (a / 1e-6) ** 0.5, 7.0 * (a / 1e-6) ** 2
            t.q[k, 2] = math.log(1e-20) + 2.0 * math.log(a / 1e-6)
        for a in (1.3e-7, 4e-7, 2.2e-6, 9e-6):
            got = t.lookup(a, 10.0 ** 5.3, 10.0, 1.0)
            np.testing.assert_allclose(
                [got["Zmean"], got["Zsigma"], got["Gamma"], got["Lambda"] / (10.0 * 10 ** 2.65)],
                [5.0 * a / 1e-6, 2.0 * (a / 1e-6) ** 0.5, 1e-20 * (a / 1e-6) ** 2, 7.0 * (a / 1e-6) ** 2],
                rtol=tol,
            )


def test_float32_compaction_and_arbitrary_material_round_trip(isolated_env):
    """float32 storage halves AreaNodeISRF RAM, and arbitrary materials round-trip via format 2."""
    t64 = _synthetic(5, material="themis_ac", dtype=np.float64)
    t32 = _synthetic(5, material="themis_ac", dtype=np.float32)
    assert t32.table_bytes() == t64.table_bytes() // 2
    back = it.AreaNodeISRF.read(t32.write(isolated_env / "gsd_isrf_themis_ac.dat"), dtype=np.float32)
    assert back.material == "themis_ac"
    assert back.has_alpha
    np.testing.assert_allclose(back.q, t32.q, rtol=1e-6)
    np.testing.assert_allclose(back.qb, t32.qb, rtol=1e-6)


def test_precool_b8_uses_isrf_table_and_falls_back_when_ineligible():
    """CODE B8: precool serves no-RT-photon cells from Composition.isrf_table (using its exact D_z),
    and falls back to AreaNodeCharging when RT photons are present or z_max > 3."""
    from pycalima.gsd import cell, grid as gmod
    from pycalima.gsd.charging import PhotonGroups

    gr = gmod.MassGrid.from_radii(2e-7, 5e-6, 2, 2.24)
    tbl = _synthetic(7, material="graphite", dtype=np.float32)
    N = np.full(gr.n_bins, 1e-8)
    M = N * np.sqrt(gr.m_edges[:-1] * gr.m_edges[1:])
    c = cell.Composition(gr, N, M, key="C", per_gram=1.0 / (12.011 * 1.660539e-24),
                         material="graphite", isrf_table=tbl)
    inp = cell.CellInputs(T=100.0, n_H=10.0, n_e=0.02, gas={"C": 1e-3}, G0_bg=1.7,
                          stages={"C": np.array([0.1, 0.9])})
    pre = cell.precool([c], inp, recombination=True)
    assert pre.states[0] is not None
    assert pre.recombination[0] is not None
    a_star, D = pre.focus[0]
    expected_D1 = [tbl.lookup(float(a), 100.0, 0.02, 1.7)["D"][1] for a in a_star]
    np.testing.assert_allclose(D[:, 1], expected_D1, rtol=1e-12)
    # Ineligible when local RT photons are present -> falls back (no charging model here -> states[0] is None)
    ph = PhotonGroups(np.array([5.6, 11.2]), np.array([11.2, 13.6]), np.array([1e-3, 1e-4]), np.array([8.0, 12.0]))
    inp_rt = cell.CellInputs(T=100.0, n_H=10.0, n_e=0.02, gas={"C": 1e-3}, G0_bg=1.7, photons=ph,
                             stages={"C": np.array([0.1, 0.9])})
    pre_rt = cell.precool([c], inp_rt, recombination=True)
    assert pre_rt.states[0] is None
    # Ineligible when z_max > 3 -> falls back
    inp_z4 = cell.CellInputs(T=100.0, n_H=10.0, n_e=0.02, gas={"C": 1e-3}, G0_bg=1.7,
                             stages={"C": np.array([0.0, 0.0, 0.0, 0.0, 1.0])})
    pre_z4 = cell.precool([c], inp_z4, recombination=True)
    assert pre_z4.states[0] is None


def test_file_round_trip(isolated_env):
    t = _synthetic(3, nq=it.N_BASE)
    back = it.AreaNodeISRF.read(t.write(isolated_env / "gsd_isrf_graphite.dat"))
    assert back.material == "graphite" and not back.has_alpha
    for k in ("radii", "lT", "lX", "y_nodes", "q", "qb"):
        np.testing.assert_allclose(getattr(back, k), getattr(t, k), rtol=1e-14, atol=0, err_msg=k)


def test_a_real_node_is_the_exact_charge_of_the_effective_ion():
    """One radius at two (T, x) nodes of the block: the node is the exact-P(Z) mean charge of the solve with H+ at
    y n_e, as charging_isrf_tables builds WDB06isrf's nodes; y < 1 makes the grain more negative."""
    from pycalima.gsd.charging import RAMSES_U_GRID, bin_table
    from pycalima.models.dust_charge import rt_group_charging as rg

    lT, lX = np.array([2.0, 3.0]), np.array([0.0, 1.0])
    q, qb = it.build_radius("silicate", 1e-6, alpha=False, lT=lT, lX=lX)
    tab = bin_table("silicate", 1e-6, rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1, True, RAMSES_U_GRID)
    gt = rg.GroupChargingTable(tab, kernels="pchip")
    for m, y in enumerate(it.Y_NODES):
        v, _ = cit._node(gt, 10.0 ** lT[1], 10.0 ** lX[0], None, y)
        got = q[:, 1, 0] if m == 0 else qb[m - 1, :, 1, 0]
        np.testing.assert_allclose(got, v[:it.N_BASE], rtol=1e-10)
    assert qb[1, 0, 1, 0] < qb[0, 0, 1, 0] < q[0, 1, 0]


def test_isrf_cache_key_holds_the_y_node_values_and_the_table_source(monkeypatch):
    """Review B4 (2026-12-09): the compact tables' cache key holds the y nodes' values (not only their number) and
    charging_isrf_tables' source; the charge tables' physics_hash holds miepython's version."""
    import miepython

    from pycalima.gsd import charging as C

    h = it._isrf_hash(it.Y_NODES)
    assert len(h) == 10 and h == it._isrf_hash(np.array(it.Y_NODES))
    assert it._isrf_hash(it.Y_NODES * (1 + 1e-12)) != h
    p0 = C.physics_hash()
    try:
        monkeypatch.setattr(miepython, "__version__", "0.0.0")
        C.physics_hash.cache_clear()
        assert C.physics_hash() != p0
    finally:
        monkeypatch.undo()
        C.physics_hash.cache_clear()
    assert C.physics_hash() == p0
