"""gsd.export_ramses: the RAMSES tables of a GSD chain for the dust precool (RAMSES process 5)."""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gsd_quick


def _read_optical(path):
    """lambda [um] and the per-gram C_abs, C_sca, C_rp of an ``averaged_cross_section``-format file."""
    rows = [ln for ln in open(path) if ln.strip() and not ln.startswith("#")]
    n = int(rows[0])
    isrf = np.array(rows[1].split(), float)
    data = np.array([r.split() for r in rows[2:2 + n]], float)
    return data[:, 0] * 1e-4, data[:, 1:], isrf


def test_chain_radii_share_the_bin_edges():
    from pycalima.gsd.export_ramses import Chain

    ch = Chain("silicate", 3.3, np.array([1e-7, 1e-6, 1e-5, 1e-4]), [2, 5, 3])
    r, idx = ch.radii()
    assert r.size == (2 - 1) + (5 - 1) + (3 - 1) + 1
    np.testing.assert_allclose(r[[idx[0][0], idx[0][-1], idx[1][-1], idx[2][-1]]], ch.a_edges, rtol=1e-15)
    assert idx[0][-1] == idx[1][0] and idx[1][-1] == idx[2][0]
    assert np.all(np.diff(r) > 0)


def test_the_radii_per_bin_default_to_3_and_a_chain_can_carry_its_own():
    """The user's decision of 2026-12-10: 3 radii per bin by default (AreaNodeCharging, Chain, --radii); a chain's
    fourth field material:rho:edges:r (one count, or r1/r2/... per bin) overrides --radii for that chain, so the
    chains of one export may differ (the decided layouts take one count for both chains: s14 2, carbon7 3)."""
    import inspect

    from pycalima.gsd import export_ramses as ex
    from pycalima.gsd.charging import AreaNodeCharging

    assert inspect.signature(AreaNodeCharging).parameters["radii_per_bin"].default == 3
    assert ex.Chain("silicate", 3.3, np.array([1e-7, 1e-6])).radii_per_bin == 3
    ch, own = ex._parse_chain("silicate:3.3:1e-7,1e-6,1e-5:2")
    assert own == [2] and ch.counts().tolist() == [2, 2]
    ch, own = ex._parse_chain("graphite:2.2:1e-7,1e-6,1e-5:3/4")
    assert own == [3, 4] and ch.counts().tolist() == [3, 4]
    ch, own = ex._parse_chain("graphite:2.2:1e-7,1e-6,1e-5")
    assert own is None and ch.counts().tolist() == [3, 3]
    with pytest.raises(ValueError):
        ex._parse_chain("graphite:2.2:1e-7,1e-6,1e-5:3/4/5")
    seen = {}

    def fake_export(out, chains, *args, **kw):
        seen["counts"] = [c.counts().tolist() for c in chains]
        return []

    import unittest.mock as um
    with um.patch.object(ex, "export", fake_export):
        ex.main(["out", "--chain", "silicate:3.3:1e-7,1e-6,1e-5:2", "--chain", "graphite:2.2:1e-7,1e-6,1e-5"])
        assert seen["counts"] == [[2, 2], [3, 3]]
        ex.main(["out", "--chain", "silicate:3.3:1e-7,1e-6,1e-5:2", "--chain", "graphite:2.2:1e-7,1e-6,1e-5",
                 "--radii", "4,5"])
        assert seen["counts"] == [[2, 2], [4, 5]]


def test_mie_per_gram_is_the_single_grain_cross_section_over_its_mass():
    from pycalima.gsd.export_ramses import mie_per_gram

    a, rho = np.array([3e-7, 1e-5]), 3.3
    f1, f2 = mie_per_gram("silicate", rho), mie_per_gram("silicate", 2 * rho)
    v = f1(a, [0.1, 1.0, 100.0])
    assert v.shape == (2, 3, 3) and np.all(v > 0)
    np.testing.assert_allclose(f2(a, [0.1, 1.0, 100.0]), v / 2, rtol=1e-14)
    assert np.all(v[..., 2] >= v[..., 0])                  # C_rp = C_abs + (1 - g) C_sca
    with pytest.raises(ValueError):
        mie_per_gram("themis_ac", 1.6)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from pycalima.gsd import export_ramses as ex
    from pycalima.gsd.charging import RAMSES_U_GRID

    out = tmp_path_factory.mktemp("gsd_export")
    ch = ex.Chain("silicate", 3.3, np.array([1e-6, 3e-6]), 2)
    files = ex.export(out, [ch], u_grid=RAMSES_U_GRID, n_nodes=4)
    return out, ch, files


def test_the_export_writes_every_chain_file(exported):
    out, ch, files = exported
    names = set(files)
    assert {"gsd_charging_Chain_01_R00.dat", "gsd_charging_Chain_01_R01.dat", "gsd_tdust_Chain_01.dat"} <= names
    assert {f"gsd_optics_DustBin_01_P{k}.txt" for k in range(5)} <= names
    assert (out / "VERSION_gsd_p5.txt").exists()


def test_the_radius_tables_are_the_charging_cache_tables(exported):
    from pycalima.gsd.charging import RAMSES_U_GRID, bin_table
    from pycalima.models.dust_charge import rt_group_charging as rg

    out, ch, _ = exported
    r, _ = ch.radii()
    for j, a in enumerate(r):
        back = rg.read_bin_table(out / f"gsd_charging_Chain_01_R{j:02d}.dat")
        ref = bin_table("silicate", float(a), rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1, True, RAMSES_U_GRID)
        assert back["a"] == pytest.approx(a, rel=1e-12) and back["U"].size == RAMSES_U_GRID["n"]
        for k in ("K", "H", "delta", "K_bg"):
            np.testing.assert_allclose(back[k], ref[k], rtol=1e-11, atol=0.0, err_msg=k)


def test_the_extreme_pseudo_bins_are_the_bin_edges_grains(exported):
    """Pseudo-bin 0 (s = 0) holds every grain at the bin's lower edge and pseudo-bin n-1 (s = 1) at its upper edge:
    their per-gram cross sections are the single grain's there."""
    from pycalima.gsd.export_ramses import RAMSES_LAMBDA_UM, mie_per_gram

    out, ch, _ = exported
    f = mie_per_gram("silicate", 3.3)
    lam = RAMSES_LAMBDA_UM[::40]
    for k, a in ((0, ch.a_edges[0]), (4, ch.a_edges[1])):
        lam_f, C, isrf = _read_optical(out / f"gsd_optics_DustBin_01_P{k}.txt")
        np.testing.assert_allclose(lam_f, RAMSES_LAMBDA_UM, rtol=1e-11)
        np.testing.assert_allclose(C[::40], f([a], lam)[0], rtol=1e-9)
        assert np.all(isrf > 0)


def test_the_dust_temperature_table_is_the_pseudo_bins_planck_mean(exported):
    out, ch, _ = exported
    rows = [ln for ln in open(out / "gsd_tdust_Chain_01.dat") if ln.strip() and not ln.startswith("#")]
    nb, n, nt = (int(x) for x in rows[0].split())
    T = np.array(rows[1].split(), float)
    assert (nb, n, nt) == (1, 5, T.size) and np.all(np.diff(T) > 0)
    kp = np.array([rows[2 + 2 * k].split() for k in range(n)], float)
    bg = np.array([rows[3 + 2 * k].split() for k in range(n)], float)
    assert np.all(kp > 0) and np.all(bg > 0)
    # the smaller grains of pseudo-bin 0 absorb more per gram in the UV than pseudo-bin 4's
    assert bg[0, 0] > bg[-1, 0]


def test_the_optics_and_dust_temperature_tables_carry_their_contract(exported):
    """Merged audit CODE B2: the T_d table and every pseudo-bin optics table carry '#@' contract lines that RAMSES
    checks against its run (dust_gsd_optics: material, density, edges, pseudo-bin count, index and state), as comment
    lines to every other reader (the data rows above read the same with or without them)."""
    from pycalima.gsd.export_ramses import CONTRACT_VERSION, read_contract
    from pycalima.gsd.optics import pseudo_states

    out, ch, _ = exported
    t = read_contract(out / "gsd_tdust_Chain_01.dat")
    assert int(t["gsd_contract"][0]) == CONTRACT_VERSION == 1
    assert t["material"] == ["silicate"] and float(t["rho"][0]) == 3.3
    np.testing.assert_array_equal(np.array(t["a_edges"], float), ch.a_edges)
    assert t["npseudo"] == ["5"]
    s = pseudo_states(5)
    for k in range(5):
        o = read_contract(out / f"gsd_optics_DustBin_01_P{k}.txt")
        assert int(o["gsd_contract"][0]) == 1 and o["material"] == ["silicate"] and float(o["rho"][0]) == 3.3
        np.testing.assert_array_equal(np.array(o["a_edges"], float), ch.a_edges[:2])
        assert o["pseudo"] == [str(k), "5"] and float(o["s_k"][0]) == s[k]
    # every contract line is a comment line of the header, before the first data row
    for f in ["gsd_tdust_Chain_01.dat"] + [f"gsd_optics_DustBin_01_P{k}.txt" for k in range(5)]:
        rows = (out / f).read_text().splitlines()
        first = next(i for i, ln in enumerate(rows) if ln.strip() and not ln.startswith("#"))
        assert all(i < first for i, ln in enumerate(rows) if ln.startswith("#@"))


def test_graphite_cell_optics_give_the_grains_temperature_in_the_uv_background():
    """material_optics('graphite') (RAMSES's per-bin optics): in the UV background at G0 = 1 a 0.1-0.3 um graphite bin
    sits at the 15-25 K of large interstellar grains, and the 0.3-1 um bin below it."""
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.optics import material_optics
    from pycalima.models.dust_charge import rt_group_charging as rg

    a = np.array([1e-5, 3e-5, 1e-4])
    grid = MassGrid(4.0 / 3.0 * np.pi * 2.2 * a ** 3, 2.2)
    po = material_optics("graphite", grid, (rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1), n_nodes=4, cache=False)
    s = np.full(2, 0.5)
    _, power, _ = po.absorption(s, None, 1.0)
    T = po.dust_temperature(s, power)
    assert np.all((T > 12.0) & (T < 25.0)) and T[0] > T[1]


@pytest.fixture(scope="module")
def graphite_optics():
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.optics import material_optics
    from pycalima.models.dust_charge import rt_group_charging as rg

    a = np.array([1e-6, 1e-5, 1e-4])
    grid = MassGrid(4.0 / 3.0 * np.pi * 2.2 * a ** 3, 2.2)
    return grid, material_optics("graphite", grid, (rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1), n_nodes=4, cache=False)


def test_dust_temperature_with_heating_is_the_balance_of_the_planck_emission(graphite_optics):
    """The heating hook (M5): none is the radiative inversion; a constant h is the radiative T of power + h; a
    collisional law c (T_gas - T) satisfies the balance and pulls T_d toward T_gas."""
    from pycalima.gsd.optics import SIGMA_SB

    _, po = graphite_optics
    s = np.full(2, 0.5)
    _, power, _ = po.absorption(s, None, 1.0)
    T0 = po.dust_temperature(s, power)
    np.testing.assert_allclose(po.dust_temperature(s, power, heating=lambda i, T: 0.0), T0, rtol=1e-12)
    h = 0.7 * power
    np.testing.assert_allclose(po.dust_temperature(s, power, heating=lambda i, T: h[i]), po.dust_temperature(s, power + h),
                               rtol=1e-12)
    Tg = 80.0
    for c in (1e-3, 1e9):
        law = lambda i, T, c=c: c * power[i] * (Tg - T)                                   # noqa: E731
        T = po.dust_temperature(s, power, heating=law)
        kp = po.planck_mean(s)
        lt, lg = np.log(po.planck_t), None
        for i in range(2):
            lg = np.log(4.0 * SIGMA_SB * po.planck_t ** 4 * kp[i])
            emit = np.exp(np.interp(np.log(T[i]), lt, lg))
            assert emit == pytest.approx(power[i] + law(i, T[i]), rel=1e-7)     # stiff at c = 1e9: du 1e-13
        assert np.all((T > T0) & (T < Tg))
        if c > 1:
            np.testing.assert_allclose(T, Tg, rtol=0.05)


def test_cmb_power_is_the_emission_at_t_cmb_and_floors_the_dust_temperature(graphite_optics):
    """Review P1 (2026-12-09): the CMB's absorbed power per gram is the emission at T_cmb (Kirchhoff), log-linear
    between the nodes, the lowest segment's T^(4+beta) below the 5 K node (continuous there); with no other power
    T_d = T_cmb (z = 2, 6), and a weak field at z = 6 sits above T_cmb; at z = 0 the term is below 1e-4 of the G0 = 1
    background's."""
    from pycalima.gsd.optics import SIGMA_SB, cmb_power

    _, po = graphite_optics
    s = np.full(2, 0.5)
    kp = po.planck_mean(s)
    lt = np.log(po.planck_t)
    for i in range(2):
        lg = np.log(4.0 * SIGMA_SB * po.planck_t ** 4 * kp[i])
        for T in (5.0, 8.175, 19.075, 300.0):
            assert cmb_power(lt, lg, T) == pytest.approx(float(np.exp(np.interp(np.log(T), lt, lg))), rel=1e-14)
        b = (lg[1] - lg[0]) / (lt[1] - lt[0])
        assert cmb_power(lt, lg, 2.725) == pytest.approx(np.exp(lg[0]) * (2.725 / 5.0) ** b, rel=1e-13)
        assert cmb_power(lt, lg, 5.0 * (1 - 1e-12)) == pytest.approx(np.exp(lg[0]), rel=1e-10)
        np.testing.assert_allclose(po.cmb_absorption(s, 19.075)[i], cmb_power(lt, lg, 19.075), rtol=1e-14)
    zero = np.zeros(2)
    for z in (2.0, 6.0):
        np.testing.assert_allclose(po.dust_temperature(s, zero, T_cmb=2.725 * (1 + z)), 2.725 * (1 + z), rtol=1e-10)
    _, power, _ = po.absorption(s, None, 0.1)
    T6 = po.dust_temperature(s, power, T_cmb=19.075)
    assert np.all(T6 > 19.075) and np.all(T6 > po.dust_temperature(s, power))
    _, p1, _ = po.absorption(s, None, 1.0)
    assert np.all(po.cmb_absorption(s, 2.725) < 1e-4 * p1)


def test_precool_grain_energy_without_charge_or_collisions_is_radiative(graphite_optics):
    from pycalima.gsd.cell import CellInputs, Composition, precool

    grid, po = graphite_optics
    N = np.array([1e-9, 1e-12])
    M = N * np.sqrt(grid.m_edges[:-1] * grid.m_edges[1:])
    inp = CellInputs(T=100.0, n_H=1.0, n_e=1e-2, gas={"C": 0.0}, G0_bg=1.0)
    p0 = precool([Composition(grid, N, M, "C", 1.0, None, optics=po)], inp)
    p1 = precool([Composition(grid, N, M, "C", 1.0, None, optics=po)], inp, grain_energy=True)
    np.testing.assert_allclose(p1.t_dust[0], p0.t_dust[0], rtol=1e-12)
    hot = precool([Composition(grid, N, M, "C", 1.0, None, optics=po,
                               collisional_heating=lambda inp, area, T: 1e-3 * area * (inp.T - T))], inp, grain_energy=True)
    assert np.all(hot.t_dust[0] > p0.t_dust[0])


def test_extinction_of_the_gsd_state_is_the_blended_pseudo_bins():
    """gsd.optics.extinction (M10): linear in the dust, a bin at a pseudo-bin's state gives that pseudo-bin's C_ext,
    and the small-grain state has the steeper near-UV curve (A(0.32 um)/A_V)."""
    from pycalima.gsd import export_ramses as ex
    from pycalima.gsd.optics import extinction, extinction_curve, pseudo_states

    ch = ex.Chain("silicate", 3.3, np.array([5e-6, 2.5e-5]), 2)
    lam = ex.RAMSES_LAMBDA_UM[100:150]
    tab = ex.pseudo_bin_optics(ch, n=5, n_nodes=4, lam_um=lam)          # [1, 5, lam, 3]
    g = ch.grid()
    eta = g.etas[0]
    for k, sk in enumerate(pseudo_states(5)):
        r = 1.0 + sk * (eta - 1.0)
        N, M = np.array([1.0]), np.array([r * g.m_edges[0]])
        np.testing.assert_allclose(extinction(g, N, M, tab), M[0] * (tab[0, k, :, 0] + tab[0, k, :, 1]), rtol=1e-12)
    N, M = np.array([1.0]), np.array([1.5 * g.m_edges[0]])
    np.testing.assert_allclose(extinction(g, 3 * N, 3 * M, tab), 3 * extinction(g, N, M, tab), rtol=1e-12)
    cs, rv_small = extinction_curve(extinction(g, N, M, tab), lam)
    cl, _ = extinction_curve(extinction(g, N, np.array([0.95 * g.m_edges[1]]), tab), lam)
    assert 1.0 < rv_small < 10.0 and cs[0] > cl[0]          # A(0.32 um) / A_V: the small grains' steeper curve
