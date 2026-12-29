"""Tests for PR 4 (RAMSES Table Export Freeze): U45 folding cage sink, U52 hot_gas kernels +
uncontaminated ion_recomb + coll_cooling + 4-tuple ion tag mapping, U49 guard, ac_processing CR-UV,
export_freeze / verify_freeze manifest, and export_v2 wiring in export_all_grain_data."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pycalima.gsd import ac_processing as acp
from pycalima.gsd import cell as gcell
from pycalima.gsd import charging as gchg
from pycalima.gsd import export_ramses as er
from pycalima.gsd import materials as gmat
from pycalima.gsd import pah_cell as pc
from pycalima.gsd import pah_kernels as pk
from pycalima.gsd.carbon import M_C
from pycalima.gsd.grid import MassGrid
from pycalima.models.dust_charge import rt_group_charging as rg


def _synthetic_anchor(name="C96H24", nc=96, nh0=1, *, with_new_obs=True, fold_rate=1e-6,
                      cat_rate=2e-6, erode_rate=0.0, coll_cool=1e-12, ion_recomb_h=1e-9,
                      ion_knock_jump=5e-8):
    """Lightweight synthetic AnchorKernels for fast unit tests (no pahchem build required)."""
    charges = (0, 1)
    nh_vals = (0, 1)
    jumps = ((1, 0), (-1, 0), (0, -1))
    L0 = np.array([1.0, 6.0])
    L1 = np.array([6.0, 13.6])
    valid = np.array([True, True])
    why = ("", "")
    alphas = np.array([1.0])
    e_mean = np.array([[3.0], [9.5]])
    f_unit = np.array([[1e8], [1e8]])
    obs = pk.OBSERVABLES if with_new_obs else (
        "heating", "pah_heating", "cooling", "absorbed", "carbon_erode", "carbon_cat", "h2", "h_uptake", "e_source",
    )
    pk_arr = np.zeros((2, 1, len(jumps), 2, 2))
    pw_arr = np.zeros((2, 1, len(obs), 2, 2))
    # Tiny photon ionisation so steady state is well-defined
    pk_arr[1, 0, 0, 0, :] = 1e-18
    pw_arr[1, 0, obs.index("absorbed"), :, :] = 1e-18
    pw_arr[1, 0, obs.index("carbon_cat"), :, :] = cat_rate * nc / 1e8
    pw_arr[1, 0, obs.index("carbon_erode"), :, :] = erode_rate / 1e8
    if with_new_obs:
        pw_arr[1, 0, obs.index("fold"), :, :] = fold_rate / 1e8

    lt = np.array([2.0, 6.0])
    coll_kinds = ("e", "H", "H+", "He+")
    coll_cols = [
        ("e", "jump", 1),          # electron capture dZ=-1
        ("H+", "jump", 0),         # ion charge transfer dZ=+1
        ("H+", "jump", 2),         # hot-gas H-knockout dZ=0, dNH=-nh0 (NOT recombination!)
        ("He+", "jump", 0),
        ("He+", "jump", 2),
    ]
    coll_data = []
    # e capture
    c_e = np.zeros((2, 2, 2))
    c_e[:, 1, :] = 1e-7
    coll_data.append(c_e)
    # H+ jump 0 (recomb)
    c_h0 = np.zeros((2, 2, 2))
    c_h0[:, 0, :] = ion_recomb_h
    coll_data.append(c_h0)
    # H+ jump 2 (hot knockout)
    c_h2 = np.zeros((2, 2, 2))
    c_h2[1, :, 1] = ion_knock_jump
    coll_data.append(c_h2)
    # He+ jump 0
    c_he0 = np.zeros((2, 2, 2))
    c_he0[:, 0, :] = 0.5 * ion_recomb_h
    coll_data.append(c_he0)
    # He+ jump 2
    c_he2 = np.zeros((2, 2, 2))
    c_he2[1, :, 1] = 2.0 * ion_knock_jump
    coll_data.append(c_he2)

    if with_new_obs:
        coll_cols.append(("e", "obs", obs.index("coll_cooling")))
        c_cc = np.zeros((2, 2, 2))
        c_cc[1, :, :] = coll_cool
        coll_data.append(c_cc)

        coll_cols.append(("H+", "obs", obs.index("ion_recomb")))
        coll_data.append(c_h0.copy())

        coll_cols.append(("He+", "obs", obs.index("ion_recomb")))
        coll_data.append(c_he0.copy())

    return pk.AnchorKernels(
        name=name, nc=nc, nh0=nh0, edges={"solo": 0}, charges=charges, nh_values=nh_vals,
        jumps=jumps, L0=L0, L1=L1, valid=valid, why=why, alphas=alphas, e_mean=e_mean, f_unit=f_unit,
        photon_k=pk_arr, photon_w=pw_arr, lt=lt, coll_kinds=coll_kinds, coll_cols=tuple(coll_cols),
        coll=np.asarray(coll_data, float), params={}, meta={}, observables=obs,
    )


def test_u49_kernel_params_rejects_non_grid_top():
    p = pk.kernel_params()
    assert p.hot_gas is True
    assert p.passage_multifragmentation == "grid_top"
    with pytest.raises(ValueError, match="grid_top"):
        pk.kernel_params({"passage_multifragmentation": "hybrid"})
    with pytest.raises(ValueError, match="grid_top"):
        pk.kernel_params({"passage_multifragmentation": "chabot20"})


def test_u45_fold_size_gate_unscaled_and_cage_sink_conservation():
    # Two PAH bins: bin 0 has N_C ~ 35 (< 66, must NOT fold), bin 1 has N_C ~ 120 (>= 66, folds at anchor rate)
    anc = _synthetic_anchor("C96H24", nc=96, nh0=24, fold_rate=1e-5, cat_rate=2e-5)
    m_edges = np.array([20.0, 60.0, 240.0, 1000.0]) * M_C
    grid = MassGrid(m_edges, rho=2.2)
    op = pc.PAHCellModel([anc], grid, n_pah_bins=2)

    N0 = np.array([1.0, 1.0, 0.5])
    M0 = np.array([35.0 * M_C, 120.0 * M_C, 500.0 * M_C])
    photons = gchg.PhotonGroups(L0=np.array([1.0, 6.0]), L1=np.array([6.0, 13.6]),
                                N=np.array([0.0, 1e8 / pc.C_CGS]), egy=np.array([3.0, 9.5]))
    st = op.solve(N0, M0, photons, T=100.0, n_e=1e-2, n_HI=10.0)
    assert st.fold is not None
    # Bin 0 (< 66 C) is gated to 0 even though mapped to C96 anchor
    assert st.fold[0] == 0.0
    # Bin 1 (>= 66 C) takes anchor fold rate UNSCALED by nc_pah/anc_nc (120/96 != 1)
    assert np.isclose(st.fold[1], 1e-5, rtol=1e-12)

    # Advance with return_folded=True: exact carbon conservation M1 + destroyed + folded == M0
    dt = 1e4
    N1, M1, dM_gas, jp, fN, fM = op.advance(N0[:2], M0[:2], st, dt, return_folded=True)
    assert jp == 0.0
    assert fM > 0.0 and fN > 0.0
    assert np.isclose(M1.sum() + dM_gas + fM, M0[:2].sum(), rtol=1e-14, atol=0.0)
    # Branching fraction check on bin 1: k_fold / (k_cat + k_fold) = 1e-5 / (2e-5 + 1e-5) = 1/3
    rem1 = M0[1] - M1[1]
    assert np.isclose(fM / rem1, 1.0 / 3.0, rtol=1e-12)

    # End-to-end cell.update: cage_M accumulates folded carbon, gas receives only destroyed carbon, C conserved
    comp = gcell.Composition(
        grid=grid, N=N0.copy(), M=M0.copy(), key="C", per_gram=1.0 / M_C,
        material="graphite", molecular_bins=2, pah_operator=op,
    )
    inp = gcell.CellInputs(T=100.0, n_H=10.0, n_e=1e-2, n_HI=10.0, gas={"C": 1e-3}, photons=photons)
    pre = gcell.precool([comp], inp)
    res = gcell.update([comp], inp, pre, dt, opt=gcell.Options(processes=frozenset()))
    assert comp.cage_M == pytest.approx(fM, rel=1e-12)
    assert comp.cage_N == pytest.approx(fN, rel=1e-12)
    assert res.folded_M == [pytest.approx(fM, rel=1e-12)]
    assert abs(res.conservation["C"]) < 1e-13


def test_b2_map_ions_for_anchor_4tuple_tags_never_match_neutral_H():
    anc = _synthetic_anchor("C96H24", nc=96, nh0=24)
    m_p = 1.6726219e-24
    ions_4 = [
        (0.7, 1, m_p, "H"),         # H+ -> "H+" (NOT neutral "H"!)
        (0.1, 1, 4.0 * m_p, "He"),  # He+ -> "He+"
        (0.05, 2, 4.0 * m_p, "He"), # He2+ -> proxied onto "He+" (not dropped!)
        (0.02, 1, 16.0 * m_p, "O"), # O+ not in anc.coll_kinds -> folded into H+
        (0.03, 1, 12.0 * m_p, 6),   # numeric tag -> folded into H+
    ]
    mapped = dict(pc._map_ions_for_anchor(anc, n_e=0.9, ions=ions_4))
    assert "H" not in mapped
    assert mapped["He+"] == pytest.approx(0.15, rel=1e-12)
    assert mapped["H+"] > 0.7  # 0.7 + thermal-speed-weighted O+ and C+


def test_b3_ion_recomb_uncontaminated_and_backwards_compat():
    anc_new = _synthetic_anchor("C96H24", nc=96, nh0=24, with_new_obs=True,
                                ion_recomb_h=1e-9, ion_knock_jump=5e-8, coll_cool=1e-11)
    anc_old = _synthetic_anchor("C96H24", nc=96, nh0=24, with_new_obs=False,
                                ion_recomb_h=1e-9, ion_knock_jump=5e-8)
    F = np.array([0.0, 1e8])
    _, out_new = anc_new.solve(F, T=1e6, n_e=1.0, n_h=0.0, ions=[("H+", 1.0), ("He+", 0.1)])
    _, out_old = anc_old.solve(F, T=1e6, n_e=1.0, n_h=0.0, ions=[("H+", 1.0), ("He+", 0.1)])
    # New kernel excludes the 5e-8 hot knockout jump from alpha(H+); old kernel sums all jumps
    assert out_new["alpha(H+)"] <= 1.0e-9 + 1e-15
    assert out_new["coll_cooling"] == pytest.approx(1e-11, rel=1e-12)
    assert out_old["fold"] == 0.0
    assert out_old["coll_cooling"] == 0.0


def test_ac_processing_cr_uv_dark_core():
    model = acp.ACProcessingModel()
    inp_dark_no_cr = gcell.CellInputs(T=15.0, n_H=1e4, n_e=1e-4, n_HI=1.0, gas={"C": 1.0},
                                      G0_bg=0.0, zeta_cr=0.0, x_h2=0.5)
    inp_dark_cr = replace(inp_dark_no_cr, zeta_cr=1e-16)
    phot_cr = gcell._cr_uv_photon_groups(np.array([6.8]), np.array([13.6]), inp_dark_cr)
    assert acp.fuv_flux_photolysis(dark=True, photons_cr=None) == 0.0
    f_full = acp.fuv_flux_photolysis(dark=True, c_red=acp.C_L, photons_cr=phot_cr)
    assert f_full > 0.0
    # c_red invariance: reduced speed of light must leave CR-UV photolysis flux identical
    inp_dark_cr_red = replace(inp_dark_cr, c_red=0.01 * acp.C_L)
    phot_cr_red = gcell._cr_uv_photon_groups(np.array([6.8]), np.array([13.6]), inp_dark_cr_red)
    f_red = acp.fuv_flux_photolysis(dark=True, c_red=0.01 * acp.C_L, photons_cr=phot_cr_red)
    assert f_red == pytest.approx(f_full, rel=1e-12)
    e0 = model.erosion_speed(1e-6, n_HI=1.0, T_gas=15.0, dark=True, photons_cr=None)[0]
    e1 = model.erosion_speed(1e-6, n_HI=1.0, T_gas=15.0, dark=True, photons_cr=phot_cr)[0]
    assert float(e0) == 0.0 and float(e1) > 0.0


def test_export_freeze_and_verify_freeze(tmp_path, monkeypatch):
    from pycalima import _provenance

    monkeypatch.setattr(_provenance, "provenance_string", lambda: "pyCALIMA test-clean")
    chains = [
        er.Chain("graphite", 2.2, np.array([1e-6, 1e-5]), radii_per_bin=2),
        er.Chain("forsterite", 3.27, np.array([1e-6, 1e-5]), radii_per_bin=2),
    ]
    # Dirty check refuses unless allow_dirty=True
    monkeypatch.setattr(_provenance, "provenance_string", lambda: "pyCALIMA abc123-dirty")
    with pytest.raises(ValueError, match="dirty"):
        er.export_freeze(tmp_path / "dirty", chains, allow_unsupported_material=True, include_isrf=False)

    monkeypatch.setattr(_provenance, "provenance_string", lambda: "pyCALIMA abc123")
    # Custom groups refused when include_isrf=True
    with pytest.raises(ValueError, match="include_isrf"):
        er.export_freeze(tmp_path / "bad_grp", chains[:1], groups=([1.0], [13.6]), include_isrf=True)

    # Full freeze (skip ISRF to keep unit test < 2 s; test Process 5 + exchange + manifest + verify)
    out = tmp_path / "frozen"
    manifest = er.export_freeze(
        out, chains, n=2, n_nodes=16, allow_unsupported_material=True, include_isrf=False, include_exchange=True,
    )
    assert manifest["chains"][0]["ramses_readable"] is True
    assert manifest["chains"][1]["ramses_readable"] is False
    # Chain 2 keeps index 02 in exchange filename
    assert "gsd_exchange_Chain_02.dat" in manifest["files"]
    assert er.verify_freeze(out)["freeze_version"] == er.FREEZE_VERSION

    # Tampering or extra file caught by verify_freeze
    (out / "stray.dat").write_text("oops")
    with pytest.raises(ValueError, match="unlisted"):
        er.verify_freeze(out)
    (out / "stray.dat").unlink()

    p5 = out / "VERSION_gsd_p5.txt"
    p5.write_text(p5.read_text() + "tampered\n")
    with pytest.raises(ValueError, match="sha256"):
        er.verify_freeze(out)


def test_real_hot_gas_anchor_build_c24(tmp_path):
    """Build a tiny real AnchorKernels on C24H12 with hot_gas=True and verify coll_cooling, ion_recomb, and hot destruction."""
    from pycalima.pahchem import population as P
    from pycalima._datasets import DatasetUnavailable

    try:
        lib = P.library_v400()
    except DatasetUnavailable:
        pytest.skip("PAHdb v4.00 dataset unavailable")
    c24 = next(m for m in lib if m.nc == 24 and m.nh == 12)
    L0, L1 = np.array([6.0]), np.array([13.6])
    anc = pk.build_anchor(
        c24, L0=L0, L1=L1, alphas=(1.0,), lt=np.array([2.0, 6.0]),
        ions=("H+", "He+"), cache_dir=tmp_path / "cache", mp_g0=None, include_cr=False,
    )
    assert anc.params["hot_gas"] is True
    assert "fold" in anc.observables
    assert "coll_cooling" in anc.observables
    assert "ion_recomb" in anc.observables
    # Hot gas at 1e6 K: positive collisional cooling and positive carbon destruction (zero when hot_gas=False)
    _, out_hot = anc.solve(np.array([0.0]), T=1e6, n_e=1.0, n_h=0.0, ions=[("H+", 1.0), ("He+", 0.1)])
    assert out_hot["coll_cooling"] > 0.0
    assert out_hot["carbon"] > 0.0
    assert out_hot["fold"] == 0.0  # C24 < 66
    # Save & reload round-trip
    p = tmp_path / "c24.npz"
    anc.save(p)
    anc2 = pk.AnchorKernels.load(p, check_stamp=True)
    assert anc2.observables == anc.observables
