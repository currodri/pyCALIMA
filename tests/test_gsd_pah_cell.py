"""Topic 5 tests: PAH lean operator (gsd.pah_cell), frozen-H tie-break, CODE D17 stiff fragment source,
PairRule 2-D charge weights (CODE A2), tabulated S_eff (release.cell_release_fn), and cell.py seam coupling."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pycalima.gsd import carbon, cell, charging, grid as gmod, pah_cell, pah_kernels as pk, pairs, release, shattering, velocities

pytestmark = pytest.mark.gsd_quick

AMU = 1.66053906660e-24
M_C = carbon.M_C
MYR = 3.15576e13


def _synthetic_anchor(name="C54H18", nc=54, nh0=18, k_cat=1e-12, k_erode=0.0):
    """Build a real ``AnchorKernels`` dataclass instance with 3 charges (-1, 0, +1) x 3 N_H rows,
    2 photon groups (group 0 invalid IR, group 1 valid FUV), and 2 slopes."""
    charges = (-1, 0, 1)
    nh_values = (nh0 - 1, nh0, nh0 + 1)
    nZ, nN = len(charges), len(nh_values)
    L0 = np.array([0.1, 5.6])
    L1 = np.array([1.0, 13.6])
    valid = np.array([False, True])
    why = ("below E_PH_MIN", "")
    alphas = np.array([-1.0, 5.0])
    e_mean = np.array([[0.3, 0.5], [10.0, 8.0]])
    lt = np.array([1.0, 2.0, 3.0, 4.0])
    jumps = ((1, 0), (-1, 0), (0, -1), (0, 1))
    obs = pk.OBSERVABLES
    photon_k = np.zeros((2, 2, len(jumps), nZ, nN))
    photon_w = np.zeros((2, 2, len(obs), nZ, nN))
    # Group 1 (FUV): photoionisation (dZ=+1) and H-loss (dN_H=-1)
    for a_idx in range(2):
        photon_k[1, a_idx, 0, :2, :] = 1e-17          # Z=-1->0, 0->+1
        photon_k[1, a_idx, 2, :, 1:] = 2e-18          # H-loss from nh0, nh0+1
        photon_w[1, a_idx, obs.index("heating"), :, :] = 1e-12 * 1e-17
        photon_w[1, a_idx, obs.index("carbon_cat"), :, :] = k_cat * nc * 1e-8
        photon_w[1, a_idx, obs.index("carbon_erode"), :, :] = k_erode * 1e-8
    # Collisions: e capture (dZ=-1), H+ recombination (dZ=+1), H addition (dN_H=+1), cooling
    coll_kinds = ("e", "H", "H+")
    coll_cols = (
        ("e", "jump", 1),
        ("H+", "jump", 0),
        ("H", "jump", 3),
        ("e", "obs", obs.index("cooling")),
    )
    coll = np.zeros((len(coll_cols), lt.size, nZ, nN))
    coll[0, :, 1:, :] = 1e-6      # e capture: Z=0->-1, +1->0
    coll[1, :, :2, :] = 2e-6      # H+ capture: Z=-1->0, 0->+1
    coll[2, :, :, :2] = 1e-10     # H addition: nh0-1->nh0, nh0->nh0+1
    coll[3, :, :, :] = 1e-22      # cooling per n_e
    return pk.AnchorKernels(
        name=name, nc=nc, nh0=nh0, edges={"duo": 6}, charges=charges, nh_values=nh_values,
        jumps=jumps, L0=L0, L1=L1, valid=valid, why=why, alphas=alphas, e_mean=e_mean,
        f_unit=np.ones((2, 2)), photon_k=photon_k, photon_w=photon_w, lt=lt,
        coll_kinds=coll_kinds, coll_cols=coll_cols, coll=coll, params={},
        meta={"source": "synthetic"}, observables=obs,
    )


def test_pair_rule_2d_charge_weights_matches_1d_and_no_crash():
    """PairRule._fractions supports 2-D per-radius charge weights (CODE A2) and matches 1-D weights."""
    layout = carbon.CarbonLayout(n_pah_bins=4, n_grain_bins=4)
    gr = layout.grid()
    rule = pairs.PairRule.from_layout(layout, gr)
    a = gr.a_centres
    m = gr.m_centres
    w_1d = np.array([0.2, 0.5, 0.3])
    rv1 = velocities.RelativeVelocity(
        T=100.0, n_H=30.0, v_turb=1e5, L=3e18,
        charges=lambda r: (np.tile(np.array([-1.0, 0.0, 1.0]), (len(r), 1)), w_1d),
    )
    rv2 = velocities.RelativeVelocity(
        T=100.0, n_H=30.0, v_turb=1e5, L=3e18,
        charges=lambda r: (np.tile(np.array([-1.0, 0.0, 1.0]), (len(r), 1)), np.tile(w_1d, (len(r), 1))),
    )
    gc1 = shattering.GrainCollisions("graphite", rv1, coagulation=True, pair_rule=rule)
    gc2 = shattering.GrainCollisions("graphite", rv2, coagulation=True, pair_rule=rule)
    ch1 = gc1.channels(a, m)
    ch2 = gc2.channels(a, m)
    assert len(ch1) == len(ch2)
    for c1, c2 in zip(ch1, ch2):
        np.testing.assert_allclose(c1.K, c2.K, rtol=1e-13)


def test_pah_kernels_frozen_h_tiebreak_in_photon_free_core():
    """Photon-free molecular core (F=0, n_HI=0) has multiple closed classes; solve selects intact N_H0 row."""
    anc = _synthetic_anchor()
    F_state, out = anc.solve(np.zeros(2), T=20.0, n_e=1e-4, n_h=0.0, ions=[("H+", 1e-4)])
    assert float(F_state.sum()) == pytest.approx(1.0, rel=1e-13)
    assert out["intact"] == pytest.approx(1.0, rel=1e-13)
    assert out["bare"] == 0.0 and out["superh"] == 0.0


@pytest.mark.parametrize("n_pah_bins", [1, 2, 4, 6])
def test_pah_cell_model_solve_and_invalid_group_masking(n_pah_bins):
    """PAHCellModel masks invalid IR groups, maps CellInputs.ions, and works for arbitrary n_pah_bins."""
    layout = carbon.CarbonLayout(n_pah_bins=n_pah_bins, n_grain_bins=4)
    gr = layout.grid()
    anchors = [_synthetic_anchor("C30H14", 30, 14), _synthetic_anchor("C150H30", 150, 30)]
    model = pah_cell.PAHCellModel(anchors, gr, n_pah_bins=n_pah_bins)
    N = np.full(gr.n_bins, 1e-7)
    M = N * np.sqrt(gr.m_edges[:-1] * gr.m_edges[1:])
    # Put nonzero flux in invalid IR group 0 AND valid FUV group 1 -> must NOT raise
    ph = charging.PhotonGroups(np.array([0.1, 5.6]), np.array([1.0, 13.6]),
                               np.array([1e-2, 1e-3]), np.array([0.4, 9.0]))
    st = model.solve(N, M, ph, T=100.0, n_e=0.02, n_HI=10.0, ions=[(0.02, 1.0, charging.M_H)], G0_bg=1.7)
    assert st.Zmean.size == n_pah_bins
    assert np.all(np.isfinite(st.heating)) and np.all(st.heating > 0.0)
    assert np.all(np.isfinite(st.cooling)) and np.all(st.cooling > 0.0)
    for zs, ps in st.P_Z:
        assert float(ps.sum()) == pytest.approx(1.0, rel=1e-12)


def test_pah_cell_advance_d17_stiff_source_and_erosion_conservation():
    """CODE D17 analytic stiff source reaches exact quasi-steady S/k at k*dt = 1e4 and conserves carbon."""
    layout = carbon.CarbonLayout(n_pah_bins=4, n_grain_bins=4)
    gr = layout.grid()
    anc = _synthetic_anchor("C54H18", 54, 18, k_cat=1e-2, k_erode=0.0)
    model = pah_cell.PAHCellModel([anc], gr, n_pah_bins=4)
    mb = 4
    N0 = np.full(mb, 1e-8)
    M0 = N0 * np.sqrt(gr.m_edges[:mb] * gr.m_edges[1:mb + 1])
    # Stiff regime: k_cat = 1e-2 s^-1, dt = 1e6 s -> k*dt = 1e4
    st = pah_cell.PAHCellState(
        a=gr.a_centres[:mb], nc=np.sqrt(gr.m_edges[:mb] * gr.m_edges[1:mb + 1]) / M_C,
        Zmean=np.zeros(mb), Zsigma=np.ones(mb), P_Z=[(np.array([0.0]), np.array([1.0]))] * mb,
        heating=np.zeros(mb), cooling=np.zeros(mb), alpha=np.zeros((mb, 10)),
        carbon_erode=np.zeros(mb), carbon_cat=1e-2 * (np.sqrt(gr.m_edges[:mb] * gr.m_edges[1:mb + 1]) / M_C),
        outputs=[{}] * mb,
    )
    dt = 1e6
    sN = np.full(mb, 1e-13)
    sM = sN * np.sqrt(gr.m_edges[:mb] * gr.m_edges[1:mb + 1])
    N1, M1, dM, jp = model.advance(N0, M0, st, dt, source_N=sN, source_M=sM)
    # Exact quasi-steady balance M1 = sM / k_cat
    np.testing.assert_allclose(M1, sM / st.k_cat, rtol=1e-6)
    # Exact carbon conservation: M1 + dM == M0 + sM * dt
    assert float(M1.sum()) + dM == pytest.approx(float(M0.sum() + sM.sum() * dt), rel=1e-13)


def test_cell_precool_and_update_with_pah_operator_conserves_carbon():
    """End-to-end cell.precool + cell.update with Composition.pah_operator conserves total carbon."""
    layout = carbon.CarbonLayout(n_pah_bins=4, n_grain_bins=4)
    gr = layout.grid()
    anc = _synthetic_anchor("C54H18", 54, 18, k_cat=1e-10, k_erode=1e-12)
    pah_op = pah_cell.PAHCellModel([anc], gr, n_pah_bins=4)
    N = np.full(gr.n_bins, 1e-9)
    M = N * np.sqrt(gr.m_edges[:-1] * gr.m_edges[1:])
    c = cell.Composition(gr, N.copy(), M.copy(), key="C", per_gram=1.0 / M_C,
                         material="graphite", molecular_bins=4, pah_operator=pah_op)
    ph = charging.PhotonGroups(np.array([0.1, 5.6]), np.array([1.0, 13.6]),
                               np.array([1e-3, 1e-2]), np.array([0.4, 9.0]))
    inp = cell.CellInputs(T=100.0, n_H=30.0, n_e=0.02, gas={"C": 1e-3}, photons=ph, G0_bg=1.7,
                          v_turb=1e6, L=3e19, n_HI=30.0)
    pre = cell.precool([c], inp, recombination=True)
    assert pre.pah_states[0] is not None
    assert np.all(pre.heating[0][:4] > 0.0)
    assert np.all(pre.cooling[0][:4] > 0.0)
    assert pre.recombination[0] is not None and np.all(pre.recombination[0][:4, 0] > 0.0)
    res = cell.update([c], inp, pre, dt=1e11, opt=cell.Options(processes=frozenset({"shattering"})))
    assert abs(res.conservation["C"]) < 1e-12
    assert res.gas["C"] >= 1e-3


def test_release_cell_release_fn_vectorized_seff():
    """release.cell_release_fn returns vectorized S_eff in [0, 1]: 1 without photons, suppressed under strong UV."""
    am = np.array([4e-8, 8e-8])[:, None]
    ah = np.array([1.2e-7, 1e-6, 1e-5])[None, :]
    seff_dark = release.cell_release_fn((3e-8, 1e-7), (1e-7, 1e-4), None, G0_bg=0.0, da_dt=1e-20)
    np.testing.assert_allclose(seff_dark(am, ah), 1.0)
    seff_uv = release.cell_release_fn((3e-8, 1e-7), (1e-7, 1e-4), None, G0_bg=1e3, da_dt=1e-22, y_pd=1e-6)
    vals = seff_uv(am, ah)
    assert vals.shape == (2, 3)
    assert np.all((vals >= 0.0) & (vals <= 1.0))
    assert vals[0, 0] < vals[0, 2]   # small 1.2 nm host releases more easily than 100 nm host


def test_real_cached_anchor_kernel_if_present():
    """Smoke test on real cached C22H12_2347.npz kernel if available locally (skipped in clean CI)."""
    p = Path("/Users/currodri/Documents/CALIMA_GSD_dev/studies/pah_lean_20261127/results/p2r2_kernels/C22H12_2347.npz")
    if not p.exists():
        pytest.skip("local p2r2_kernels cache not present")
    anc = pk.AnchorKernels.load(p)
    layout = carbon.CarbonLayout(n_pah_bins=4, n_grain_bins=4)
    gr = layout.grid()
    model = pah_cell.PAHCellModel([anc], gr, n_pah_bins=4)
    N = np.full(gr.n_bins, 1e-8)
    M = N * np.sqrt(gr.m_edges[:-1] * gr.m_edges[1:])
    # Photon-free molecular core (n_HI=0) must succeed via frozen-H tie-break
    st_core = model.solve(N, M, None, T=20.0, n_e=1e-4, n_HI=0.0, G0_bg=0.0, photon_free=True)
    assert np.all(np.isfinite(st_core.Zmean))
    # CNM with G0_bg=1.7
    st_cnm = model.solve(N, M, None, T=100.0, n_e=0.02, n_HI=30.0, G0_bg=1.7)
    assert np.all(st_cnm.heating > 0.0)
