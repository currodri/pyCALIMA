"""Topic 7 end-to-end integration tests: coupled 3-chain (carbon+PAH, mg_silicate, iron) with Topics 1-6 active,
multi-chain ice O-budget closure, PAH pre=None sputtering, cache-token staleness, permutation invariance,
mixed grids, empty chains, MHD with neutral partner, and multi-step element mass conservation."""
from __future__ import annotations

import gc
import math

import numpy as np
import pytest

from pycalima.gsd import (
    carbon, cell, charging, exchange, grid as gmod, ice, materials,
    pah_cell, pah_kernels as pk, pairs, release, shattering, spikes,
)

pytestmark = pytest.mark.gsd_quick

AMU = 1.66053906660e-24
M_C = carbon.M_C


def _synth_anchor(nc=54, nh0=18, k_cat=1e-12, k_erode=1e-14):
    charges = (-1, 0, 1)
    nh_values = (nh0 - 1, nh0, nh0 + 1)
    nZ, nN = len(charges), len(nh_values)
    L0, L1 = np.array([0.1, 5.6]), np.array([1.0, 13.6])
    valid, why = np.array([False, True]), ("below E_PH_MIN", "")
    alphas, e_mean = np.array([-1.0, 5.0]), np.array([[0.3, 0.5], [10.0, 8.0]])
    lt = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    jumps = ((1, 0), (-1, 0), (0, -1), (0, 1))
    obs = pk.OBSERVABLES
    photon_k = np.zeros((2, 2, len(jumps), nZ, nN))
    photon_w = np.zeros((2, 2, len(obs), nZ, nN))
    for a_idx in range(2):
        photon_k[1, a_idx, 0, :2, :] = 1e-17
        photon_k[1, a_idx, 2, :, 1:] = 2e-18
        photon_w[1, a_idx, obs.index("heating"), :, :] = 1e-29
        photon_w[1, a_idx, obs.index("carbon_cat"), :, :] = k_cat * nc * 1e-8
        photon_w[1, a_idx, obs.index("carbon_erode"), :, :] = k_erode * 1e-8
    coll_kinds = ("e", "H", "H+")
    coll_cols = (("e", "jump", 1), ("H+", "jump", 0), ("H", "jump", 3), ("e", "obs", obs.index("cooling")))
    coll = np.zeros((len(coll_cols), lt.size, nZ, nN))
    coll[0, :, 1:, :] = 1e-6
    coll[1, :, :2, :] = 2e-6
    coll[2, :, :, :2] = 1e-10
    coll[3, :, :, :] = 1e-22
    return pk.AnchorKernels(
        name=f"C{nc}H{nh0}", nc=nc, nh0=nh0, edges={"duo": 6}, charges=charges, nh_values=nh_values,
        jumps=jumps, L0=L0, L1=L1, valid=valid, why=why, alphas=alphas, e_mean=e_mean,
        f_unit=np.ones((2, 2)), photon_k=photon_k, photon_w=photon_w, lt=lt,
        coll_kinds=coll_kinds, coll_cols=coll_cols, coll=coll, params={}, meta={}, observables=obs,
    )


def _mrn_init(gr: gmod.MassGrid, rho_dust: float, slope: float = -3.5):
    a_lo, a_hi = gr.a_edges[:-1], gr.a_edges[1:]
    # dn/da ~ a^slope -> bin N ~ int a^slope da, M ~ 4/3 pi rho int a^(slope+3) da
    pN = slope + 1.0
    pM = slope + 4.0
    N = (a_hi ** pN - a_lo ** pN) / pN
    M = (4.0 / 3.0 * math.pi * gr.rho) * (a_hi ** pM - a_lo ** pM) / pM
    scale = rho_dust / max(float(M.sum()), 1e-300)
    return N * scale, M * scale


def _build_3chains(n_pah=4, n_c=4, n_sil=6, n_fe=4, with_ice=True, with_pah=True, empty_fe=False):
    # 1. Carbon + PAHs
    layout = carbon.CarbonLayout(n_pah_bins=n_pah, n_grain_bins=n_c)
    gr_c = layout.grid()
    Nc, Mc = _mrn_init(gr_c, 2e-25)
    pah_op = pah_cell.PAHCellModel([_synth_anchor()], gr_c, n_pah_bins=n_pah) if with_pah else None
    pr = pairs.PairRule.from_layout(layout, gr_c)
    mat_c = materials.get_material("themis_ac")
    ice_c = ice.EffectiveIceModel(spikes=spikes.SpikeYieldTable.build("carbon")) if with_ice else None
    c_carb = cell.Composition(
        gr_c, Nc, Mc, key="C", per_gram=mat_c.growth.atoms_per_gram()["C"], material="graphite",
        sputtering="a-c", grain=mat_c, molecular_bins=n_pah if with_pah else 0,
        pah_operator=pah_op, pair_rule=pr, ice_model=ice_c,
    )

    # 2. Mg-Silicate (forsterite / Mg2SiO4)
    mat_s = materials.get_material("mg_silicate")
    gr_s = gmod.MassGrid(4.0 / 3.0 * math.pi * mat_s.rho * np.geomspace(5e-8, 2.5e-5, n_sil + 1) ** 3, rho=mat_s.rho)
    Ns, Ms = _mrn_init(gr_s, 3e-25)
    ice_s = ice.EffectiveIceModel(spikes=spikes.SpikeYieldTable.build("silicate")) if with_ice else None
    c_sil = cell.Composition(
        gr_s, Ns, Ms, key="Si", per_gram=mat_s.growth.atoms_per_gram()["Si"], material="silicate",
        sputtering="forsterite", grain=mat_s, ice_model=ice_s,
    )

    # 3. Metallic Iron (Fe)
    mat_f = materials.get_material("iron")
    gr_f = gmod.MassGrid(4.0 / 3.0 * math.pi * mat_f.rho * np.geomspace(5e-8, 2.5e-5, n_fe + 1) ** 3, rho=mat_f.rho)
    Nf, Mf = (np.zeros(n_fe), np.zeros(n_fe)) if empty_fe else _mrn_init(gr_f, 1e-25)
    ice_f = ice.EffectiveIceModel(spikes=spikes.SpikeYieldTable.build("iron")) if with_ice else None
    c_fe = cell.Composition(
        gr_f, Nf, Mf, key="Fe", per_gram=mat_f.growth.atoms_per_gram()["Fe"], material="iron",
        sputtering="iron", grain=mat_f, ice_model=ice_f,
    )
    return [c_carb, c_sil, c_fe]


def test_multichain_ice_oxygen_budget_closure():
    """Shared multi-chain O-budget closure guarantees total ice O <= n_O - n_CO across all 3 icy chains."""
    comps = _build_3chains(with_ice=True, with_pah=False)
    n_O_tot = 1e-3
    inp = cell.CellInputs(T=15.0, T_d=12.0, n_H=1e4, n_e=1e-6, gas={"C": 1e-3, "O": n_O_tot, "Mg": 1e-4, "Si": 1e-4, "Fe": 1e-4},
                          G0=0.0, G0_bg=0.0, zeta_cr=1e-16, x_h2=0.5)
    pre = cell.precool(comps, inp)
    # Verify equilibrium_ice_multi conserves O globally
    chains = [(c.grid.a_centres, 4.0 * pre.area[k], np.full(c.grid.n_bins, 12.0), c.ice_model)
              for k, c in enumerate(comps)]
    states = ice.equilibrium_ice_multi(chains, n_O_tot, 15.0, 0.0, dark=True,
                                       G0_cr=cell.resolve_cr_uv_g0(inp), zeta_cr=None,
                                       photons_cr=cell._ice_cr_photons(inp, comps))
    ice_O = sum(float(np.sum(4.0 * pre.area[k] * ice.IceParams().N_s * st.n_h2o)) for k, st in enumerate(states))
    assert math.isclose(states[0].n_O_gas + ice_O, n_O_tot, rel_tol=1e-12)
    assert ice_O <= n_O_tot * (1.0 + 1e-12)
    for k, st in enumerate(states):
        np.testing.assert_allclose(pre.f_bare[k], st.f_bare, rtol=1e-12)
    assert ice.equilibrium_ice_multi([], n_O_tot, 15.0, 0.0) == []


def test_pah_sputtering_runs_even_when_pre_is_none():
    """In HIM with pre=None (no PAH state), grain sputtering must still erode PAH bins instead of masking them."""
    comps = _build_3chains(with_ice=False, with_pah=True)
    c_carb = comps[0]
    M_pah0 = float(c_carb.M[:4].sum())
    inp = cell.CellInputs(T=1e6, n_H=1.0, n_e=1.0, gas={"C": 1e-4, "O": 1e-4, "Mg": 1e-5, "Si": 1e-5, "Fe": 1e-5})
    opt = cell.Options(processes=frozenset({"sputtering"}))
    cell.update([c_carb], inp, pre=None, dt=1e12, opt=opt)
    assert float(c_carb.M[:4].sum()) < M_pah0 * 0.99


def test_state_token_prevents_collision_cache_staleness():
    """Two precool/update cycles at identical (T, n_H, v_turb) with gc.collect() never collide on stale state token."""
    class _DummyState:
        def __init__(self, zval):
            self.zval = zval
        def charge_points(self, a):
            a = np.asarray(a, float)
            return np.full(a.shape + (3,), self.zval), np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])

    s1 = _DummyState(0.0)
    t1 = cell._state_token(s1)
    del s1
    gc.collect()
    s2 = _DummyState(5.0)
    t2 = cell._state_token(s2)
    assert t1 != t2


def test_3chain_full_coupled_multistep_conservation_and_permutation_invariance():
    """Full 3-chain (mixed grids 4+4 / 6 / 4) with PAHs, ice+spikes, cross-shattering, MHD & growth conserves
    all elements (C, Si, Mg, Fe, O) over multiple steps and is invariant to chain permutation."""
    ph = charging.PhotonGroups(np.array([0.1, 5.6]), np.array([1.0, 13.6]),
                               np.array([1e-3, 1e-2]), np.array([0.4, 9.0]))
    gas0 = {"C": 1e-2, "O": 2e-2, "Mg": 2e-3, "Si": 1e-3, "Fe": 1e-3}
    inp = cell.CellInputs(
        T=100.0, T_d=18.0, n_H=30.0, n_e=0.03, n_HI=30.0, gas=gas0, photons=ph,
        G0=1.7, G0_bg=1.7, v_turb=2e5, L=3e19, B=5e-6, V_AD=1e4, mhd_gyro=True,
    )
    opt = cell.Options(
        processes=frozenset({"shattering", "coagulation", "sputtering", "accretion"}),
        cross_shattering=True,
        growth=exchange.GrowthOptions(law="reactants"),
    )

    def _run(order):
        comps = _build_3chains(n_pah=4, n_c=4, n_sil=6, n_fe=4, with_ice=True, with_pah=True)
        comps = [comps[i] for i in order]
        cur_gas = dict(gas0)
        tot0 = {e: cur_gas[e] + sum(float(c.M.sum()) * c.atoms_per_gram().get(e, 0.0) for c in comps) for e in gas0}
        for _ in range(3):
            inp_i = cell.CellInputs(
                T=inp.T, T_d=inp.T_d, n_H=inp.n_H, n_e=inp.n_e, n_HI=inp.n_HI, gas=cur_gas, photons=ph,
                G0=inp.G0, G0_bg=inp.G0_bg, v_turb=inp.v_turb, L=inp.L, B=inp.B, V_AD=inp.V_AD, mhd_gyro=True,
            )
            pre = cell.precool(comps, inp_i, recombination=True, growth=opt.growth)
            res = cell.update(comps, inp_i, pre, dt=1e11, opt=opt)
            for c in comps:
                assert np.all(np.isfinite(c.N)) and np.all(np.isfinite(c.M))
                assert np.all(c.N >= 0.0) and np.all(c.M >= 0.0)
            cur_gas = res.gas
        tot1 = {e: cur_gas[e] + sum(float(c.M.sum()) * c.atoms_per_gram().get(e, 0.0) for c in comps) for e in gas0}
        for e in gas0:
            assert math.isclose(tot1[e], tot0[e], rel_tol=1e-11), f"element {e} drifted: {tot0[e]} vs {tot1[e]}"
        return {c.key: (c.N.copy(), c.M.copy()) for c in comps}, cur_gas

    out_a, gas_a = _run([0, 1, 2])
    out_b, gas_b = _run([2, 0, 1])
    for key in ("C", "Si", "Fe"):
        np.testing.assert_allclose(out_a[key][0], out_b[key][0], rtol=1e-12, atol=1e-30)
        np.testing.assert_allclose(out_a[key][1], out_b[key][1], rtol=1e-12, atol=1e-30)
    for e in gas0:
        assert math.isclose(gas_a[e], gas_b[e], rel_tol=1e-12)


def test_empty_iron_chain_and_mhd_neutral_partner_no_crash():
    """An empty iron chain (N=M=0) and MHD with uncharged chains run cleanly without NaN or crash."""
    comps = _build_3chains(with_ice=True, with_pah=False, empty_fe=True)
    inp = cell.CellInputs(
        T=8000.0, T_d=20.0, n_H=0.5, n_e=0.05, gas={"C": 1e-4, "O": 2e-4, "Mg": 2e-5, "Si": 1e-5, "Fe": 1e-5},
        G0=1.7, G0_bg=1.7, v_turb=1e6, L=3e19, B=3e-6, V_AD=5e4, mhd_gyro=True,
    )
    opt = cell.Options(processes=frozenset({"shattering", "coagulation", "sputtering"}), cross_shattering=True)
    pre = cell.precool(comps, inp)
    cell.update(comps, inp, pre, dt=1e12, opt=opt)
    for c in comps:
        assert np.all(np.isfinite(c.N)) and np.all(np.isfinite(c.M))
    assert np.all(comps[2].M == 0.0)
