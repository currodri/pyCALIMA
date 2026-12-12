"""The per-cell GSD operator (gsd.cell): area nodes, area-node charging, and precool/update against the modules they
call (the oracle), with conservation and the switches."""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gsd_quick

M_H = 1.6735575e-24
M_C = 12.011 * 1.66053906660e-24
YR = 3.15576e7
PC = 3.0857e18


def _carbon_state(grid, n_H, dust_to_gas=0.005):
    """A realisable MRN-like state: N ∝ a^-2.5 per bin, each bin's mean mass at the geometric mean of its edges."""
    a = grid.a_centres
    m = np.sqrt(grid.m_edges[:-1] * grid.m_edges[1:])
    N = a ** -2.5
    N *= dust_to_gas * 1.4 * M_H * n_H / np.sum(N * m)
    return N, N * m


@pytest.fixture(scope="module")
def carbon():
    from pycalima.gsd.carbon import CarbonLayout

    grid = CarbonLayout().grid()
    N, M = _carbon_state(grid, 30.0)
    return grid, N, M


def test_area_node_is_exact_for_area_and_volume(carbon):
    from pycalima.gsd.closures import area_node, pieces, radius_moments

    grid, N, M = carbon
    N, M = N.copy(), M.copy()
    N[3], M[3] = 0.0, 0.0
    a_star, w = area_node(grid, N, M)
    P = pieces(grid, N, M)
    filled = N > 0
    np.testing.assert_allclose((w * a_star ** 2)[filled], radius_moments(P, 2)[filled], rtol=1e-12)
    np.testing.assert_allclose((w * a_star ** 3)[filled], radius_moments(P, 3)[filled], rtol=1e-12)
    a_e = grid.a_edges
    assert np.all((a_star >= a_e[:-1]) & (a_star <= a_e[1:]))
    assert w[3] == 0.0 and a_star[3] == grid.a_centres[3]


@pytest.fixture(scope="module")
def silicate_charging():
    """Area-node charging of silicate on 3 bins, 2 table radii each (the bin edges; cached on disk)."""
    from pycalima.gsd.charging import AreaNodeCharging
    from pycalima.gsd.grid import MassGrid
    from pycalima.models.dust_charge import rt_group_charging as rg

    grid = MassGrid.from_radii(3e-7, 3e-5, 1.0, 3.3)
    groups = (rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1)
    return grid, AreaNodeCharging("silicate", grid, radii_per_bin=2, groups=groups)


def _isrf_photons(L0, L1, G0=1.0):
    from pycalima.gsd.charging import PhotonGroups

    ev, kb = 1.602176634e-12, 8.617333262e-5
    E = np.geomspace(0.1, 500.0, 6000)
    uE = E ** 3 / np.expm1(E / (kb * 3e4))
    b = (E >= 6) & (E <= 13.6)
    uE *= G0 * 5.33e-14 / np.trapezoid(uE[b], E[b])
    nE = uE / (E * ev)                                  # photons cm^-3 eV^-1
    return PhotonGroups.from_photon_density(E, nE, np.asarray(L0, float), np.asarray(L1, float))


def test_blend_table_returns_the_node_table_at_a_node(silicate_charging):
    from pycalima.models.dust_charge import rt_group_charging as rg

    _, ch = silicate_charging
    for i, radii in enumerate(ch.node_radii):
        for j, r in enumerate(radii):
            t = ch.table_at(i, r)
            ref = ch.node_tables[i][j]
            for k in rg.TABULATED_KEYS:
                np.testing.assert_allclose(t[k], ref[k], rtol=1e-12, atol=0.0, err_msg=k)
            assert t["Zmin"] == ref["Zmin"] and t["Zmax"] == ref["Zmax"]


def test_area_node_charge_at_a_node_radius_is_the_charging_models(silicate_charging):
    """At a table radius the blended table is that radius's own, so its solve is ``ChargingModel``'s there."""
    from pycalima.gsd.charging import ChargingModel
    from pycalima.models.dust_charge import rt_group_charging as rg

    _, ch = silicate_charging
    r = float(ch.node_radii[1][0])
    ph = _isrf_photons(ch.L0, ch.L1)
    ref = ChargingModel("silicate", [r], groups=(ch.L0, ch.L1)).solve(ph, 100.0, 1e-2)
    gt = rg.GroupChargingTable(ch.table_at(1, r), egy=ph.egy)
    got = gt.solve(ph.N, 2.99792458e10, 100.0, 1e-2, [(1e-2, 1.0, 1.67262192e-24)], recomb=None,
                   lattice=ch.lattice)
    np.testing.assert_allclose([got["Zmean"], got["Gamma"]], [ref.Zmean[0], ref.Gamma[0]], rtol=1e-10)


def test_effective_ion_gives_the_charge_of_the_ion_mixture(silicate_charging):
    """Singly charged ions enter the charge balance only through n_i / m_i^1/2: a mixture of H+, He+ and C+ and the
    one H+ at n_eff give the same charge and rates; He++ is kept as it is."""
    from pycalima.gsd.charging import M_H, effective_ions
    from pycalima.models.dust_charge import rt_group_charging as rg

    _, ch = silicate_charging
    ph = _isrf_photons(ch.L0, ch.L1)
    m_he, m_c = 6.6446573e-24, 12.011 * 1.66053906660e-24
    mix = [(3e-3, 1.0, M_H), (1e-3, 1.0, m_he), (4e-3, 2.0, m_he), (2e-3, 1.0, m_c)]
    eff = effective_ions(mix)
    assert eff[0][1:] == (1.0, M_H) and eff[1:] == [(4e-3, 2.0, m_he)]
    np.testing.assert_allclose(eff[0][0], 3e-3 + 1e-3 * np.sqrt(M_H / m_he) + 2e-3 * np.sqrt(M_H / m_c), rtol=1e-15)
    for i, j, T in ((0, 0, 100.0), (2, 1, 8e3)):
        gt = rg.GroupChargingTable(ch.table_at(i, float(ch.node_radii[i][j])), egy=ph.egy)
        r1 = gt.solve(ph.N, 2.99792458e10, T, 1e-2, mix, recomb=None, lattice=True)
        r2 = gt.solve(ph.N, 2.99792458e10, T, 1e-2, eff, recomb=None, lattice=True)
        for k in ("Zmean", "Zsigma", "Gamma", "Lambda"):
            np.testing.assert_allclose(r2[k], r1[k], rtol=1e-12, err_msg=k)


def test_gh3_is_the_gaussian_average_and_leaves_a_discrete_charge(silicate_charging):
    """``wide_gh3``: with its outer nodes on integer charges, the 3-point rule integrates a quadratic in Z exactly over
    the Gaussian of <Z>, sigma (the central node is the closure's value at <Z>); a discrete P(Z) keeps its exact sums;
    on a wide P(Z) the area-node solve takes the rule (``wide='gh3'``, the default) or the rates at <Z>
    (``wide='mean'``)."""
    from pycalima.gsd.charging import AreaNodeCharging, wide_gh3

    class Quadratic:
        t = {"Zmin": -1e9, "Zmax": 1e9}

        def _heating_cooling_arr(self, z):
            return 2.0 + 0.5 * z + 0.25 * z * z, 1.0 - z * z

    q = Quadratic()
    g0, l0 = q._heating_cooling_arr(30.0)
    r = wide_gh3(q, {"discrete": False, "Zmean": 30.0, "Zsigma": 3.0 * np.sqrt(3.0), "Gamma": g0, "Lambda": l0})
    np.testing.assert_allclose([r["Gamma"], r["Lambda"]], [2.0 + 15.0 + 0.25 * (900.0 + 27.0), 1.0 - 927.0],
                               rtol=1e-12)
    d = {"discrete": True, "Zmean": 1.0, "Zsigma": 0.5, "Gamma": 7.0, "Lambda": 3.0}
    assert wide_gh3(Quadratic(), dict(d)) == d
    grid, ch = silicate_charging
    mean = AreaNodeCharging("silicate", grid, radii_per_bin=2, groups=(ch.L0, ch.L1), wide="mean")
    N, M = _carbon_state(grid, 1.0)
    ph = _isrf_photons(ch.L0, ch.L1, 1e3)
    s3, _ = ch.solve(N, M, ph, 8e3, 1e-2)
    s1, _ = mean.solve(N, M, ph, 8e3, 1e-2)
    assert not s3.discrete[-1]
    np.testing.assert_array_equal(s3.Zmean, s1.Zmean)
    np.testing.assert_array_equal(s3.Gamma[s3.discrete], s1.Gamma[s1.discrete])
    assert s3.Gamma[-1] != s1.Gamma[-1] and abs(s3.Gamma[-1] / s1.Gamma[-1] - 1.0) < 0.1
    with pytest.raises(ValueError):
        AreaNodeCharging("silicate", grid, radii_per_bin=2, groups=(ch.L0, ch.L1), wide="gh5")


def test_precool_is_linear_in_the_dust_and_keeps_the_charges(silicate_charging):
    from pycalima.gsd.cell import CellInputs, Composition, precool

    grid, ch = silicate_charging
    N, M = _carbon_state(grid, 1.0)
    inp = CellInputs(T=100.0, n_H=1.0, n_e=1e-2, gas={"Si": 0.0}, photons=_isrf_photons(ch.L0, ch.L1))
    p1 = precool([Composition(grid, N, M, "Si", 1.0, None, charging=ch)], inp)
    p3 = precool([Composition(grid, 3 * N, 3 * M, "Si", 1.0, None, charging=ch)], inp)
    assert np.all(p1.heating[0] > 0) and np.all(p1.cooling[0] > 0)
    np.testing.assert_allclose(p3.heating[0], 3 * p1.heating[0], rtol=1e-12)
    np.testing.assert_allclose(p3.cooling[0], 3 * p1.cooling[0], rtol=1e-12)
    np.testing.assert_allclose(p3.states[0].Zmean, p1.states[0].Zmean, rtol=1e-12)
    # each state keeps its own cell: a later solve does not change an earlier state's tables
    z_before = p1.states[0].ion_focusing()
    precool([Composition(grid, N, M, "Si", 1.0, None, charging=ch)],
            CellInputs(T=8e3, n_H=1.0, n_e=1.0, gas={"Si": 0.0}, photons=_isrf_photons(ch.L0, ch.L1, 1e3)))
    np.testing.assert_allclose(p1.states[0].ion_focusing(), z_before, rtol=1e-12)


def _silicate_composition(grid, charging, n_H, refine=True, **kw):
    from pycalima.gsd.cell import Composition
    from pycalima.gsd.materials import get_material

    N, M = _carbon_state(grid, n_H)
    return Composition(grid, N, M, "Si", 1.0, get_material("silicate").shatter, charging=charging,
                       explosion_refine=refine, **kw)


def test_the_explosion_samples_are_the_area_nodes_without_refinement(silicate_charging):
    """explosion_refine off, with ``s_max`` (the rule before the disruption law): precool's explosion rate is the area
    nodes' alone (the behaviour before 2026-11-28)."""
    from pycalima.gsd.cell import CellInputs, precool

    grid, ch = silicate_charging
    inp = CellInputs(T=600.0, n_H=5e4, n_e=7.0, gas={"Si": 1.0}, photons=_isrf_photons(ch.L0, ch.L1, 2e4))
    c = _silicate_composition(grid, ch, 5e4, refine=False, s_max=1e10)
    pre = precool([c], inp)
    a, k = pre.explosion[0]
    np.testing.assert_array_equal(a, pre.states[0].a)
    np.testing.assert_array_equal(k, pre.states[0].explosion_rate(S_max=c.s_max))


def test_the_explosion_is_also_sampled_inside_the_bins_that_explode(silicate_charging, monkeypatch):
    """explosion_refine on, with ``s_max``. With a step-like rate (a stand-in for ChargeState.explosion_rate: 1e-10 s^-1 below 5 nm,
    0 above), the area nodes keep their rates, and each bin whose area node explodes, and the next bin up, adds its
    table radii, so the sink integrates the step over the bin. With no explosion anywhere, only the lowest bin's lower
    edge is added (one solve), at a zero rate."""
    from pycalima.gsd import charging as CH
    from pycalima.gsd.cell import K_EXPLODE_MIN, CellInputs, precool

    grid, ch = silicate_charging
    inp = CellInputs(T=600.0, n_H=5e4, n_e=7.0, gas={"Si": 1.0}, photons=_isrf_photons(ch.L0, ch.L1, 2e4))
    a_cut = 5e-7
    monkeypatch.setattr(CH.ChargeState, "explosion_rate",
                        lambda self, S_max=1e10, **kw: np.where(np.asarray(self.a) < a_cut, 1e-10, 0.0))
    pre = precool([_silicate_composition(grid, ch, 5e4, s_max=1e10)], inp)
    a, k = pre.explosion[0]
    st = pre.states[0]
    k_node = np.where(st.a < a_cut, 1e-10, 0.0)
    for ai, ki in zip(st.a, k_node, strict=True):
        assert k[np.searchsorted(a, ai)] == ki
    hot = np.flatnonzero(k_node > K_EXPLODE_MIN)
    if hot.size:
        for i in set(hot.tolist()) | {min(int(hot.max()) + 1, grid.n_bins - 1)}:
            assert np.all(np.isin(ch.node_radii[i], a))
    else:                                   # the step lies below every node: the lowest bin's edge finds it
        assert np.all(np.isin(ch.node_radii[0], a))
    assert np.all(np.diff(a) > 0)

    monkeypatch.setattr(CH.ChargeState, "explosion_rate", lambda self, S_max=1e10, **kw: np.zeros(np.size(self.a)))
    pre = precool([_silicate_composition(grid, ch, 5e4, s_max=1e10)], inp)
    a, k = pre.explosion[0]
    np.testing.assert_array_equal(np.setdiff1d(a, pre.states[0].a), grid.a_edges[:1])
    assert np.all(k == 0.0)


def test_a_bin_with_number_and_no_mass_is_empty_in_precool(silicate_charging):
    """A bin whose mass is gone and whose number is left (the transport can leave one) gives no area, heating,
    cooling or explosion samples: precool is that of the same state with the bin's number zero (RAMSES's precool
    zeroes its Nb, the cooling step the number; merged audit CODE B4)."""
    from dataclasses import replace

    from pycalima.gsd.cell import CellInputs, precool

    grid, ch = silicate_charging
    inp = CellInputs(T=600.0, n_H=5e4, n_e=7.0, gas={"Si": 1.0}, photons=_isrf_photons(ch.L0, ch.L1, 2e4))
    c = _silicate_composition(grid, ch, 5e4)
    c.M = c.M.copy()
    c.M[0] = 0.0
    p = precool([c], inp)
    p0 = precool([replace(c, N=np.where(c.M > 0.0, c.N, 0.0))], inp)
    assert c.N[0] > 0.0 and p.area[0][0] == 0.0 and p.weights[0][0] == 0.0 and p.heating[0][0] == 0.0
    for f in ("heating", "cooling", "weights", "area"):
        np.testing.assert_array_equal(getattr(p, f)[0], getattr(p0, f)[0])
    np.testing.assert_array_equal(p.explosion[0].a, p0.explosion[0].a)
    np.testing.assert_array_equal(p.explosion[0].k, p0.explosion[0].k)


def test_precool_refuses_a_charging_with_another_method(silicate_charging):
    """The charge is solved at the charging's area nodes: a composition whose ``AreaNodeCharging`` has another
    method is refused, and the same method by name or by default is accepted (merged audit CODE B10)."""
    from dataclasses import replace

    from pycalima.gsd.cell import CellInputs, precool
    from pycalima.gsd.closures import DEFAULT_METHOD

    grid, ch = silicate_charging
    inp = CellInputs(T=600.0, n_H=5e4, n_e=7.0, gas={"Si": 1.0}, photons=_isrf_photons(ch.L0, ch.L1, 2e4))
    c = _silicate_composition(grid, ch, 5e4)
    assert ch.method is None
    with pytest.raises(ValueError, match="method differs"):
        precool([replace(c, method="pl2m")], inp)
    p0, p1 = precool([c], inp), precool([replace(c, method=DEFAULT_METHOD)], inp)
    np.testing.assert_array_equal(p0.heating[0], p1.heating[0])


def test_precool_neutral_grains(carbon):
    from pycalima.gsd.cell import CellInputs, Composition, precool
    from pycalima.gsd.closures import pieces, radius_moments

    grid, N, M = carbon
    p = precool([Composition(grid, N, M, "C", 1.0 / M_C, None)], CellInputs(100.0, 30.0, 1e-3, {"C": 1.0}))
    assert p.states[0] is None and p.total_heating == 0.0 and p.total_cooling == 0.0
    np.testing.assert_allclose(p.area[0], np.pi * radius_moments(pieces(grid, N, M), 2), rtol=1e-12)


def _carbon_composition(grid, N, M):
    from pycalima.gsd.cell import Composition
    from pycalima.gsd.materials import get_material

    mat = get_material("themis_ac")
    return Composition(grid, N.copy(), M.copy(), "C", 1.0 / M_C, mat.shatter, sputtering="graphite",
                       sublimation=mat.sublimation_model(), grain=mat)


def test_the_sputtering_takes_the_cells_elements(carbon):
    """With ``CellInputs.elements`` the thermal sputtering sums the projectiles of the cell's ten RTZ elements, as
    RAMSES's set_sputtering_law sums its table over the cell's elements (merged audit CODE C5); without them the solar
    H, He, C, O gas. At 1e7 K metal-rich gas erodes 1 nm grains faster (here +19 % at three times solar metals), and
    update sputters along the cell's law."""
    from pycalima.gsd.cell import CellInputs, Options, update
    from pycalima.gsd.sputtering import ELEMENTS, SOLAR_IONS, cell_ions, erosion_rate, sputter

    solar = {"H": 1.0, "He": 0.0851, "C": 2.69e-4, "N": 6.76e-5, "O": 4.90e-4, "Ne": 8.51e-5, "Mg": 3.98e-5,
             "Si": 3.24e-5, "S": 1.32e-5, "Fe": 3.16e-5}
    n_H = 0.01
    rich = {e: n_H * x * (1.0 if e in ("H", "He") else 3.0) for e, x in solar.items()}
    ions = cell_ions(rich, n_H)
    assert [z for _, z, _ in ions] == [z for z, _ in ELEMENTS.values()]
    assert ions[0] == (1.008, 1, 1.0) and ions[-1][2] == pytest.approx(3.0 * 3.16e-5, rel=1e-12)
    with pytest.raises(ValueError, match="no sputtering projectile data"):
        cell_ions({"Ar": 1e-6}, n_H)
    grid, N, M = carbon
    c = _carbon_composition(grid, N, M)
    f_rich = c.erosion(1e7, n_H, rich)
    f_sol = c.erosion(1e7, n_H)
    a = np.array([1e-7, 1e-5])
    np.testing.assert_array_equal(f_sol(a), erosion_rate("graphite", 1e7, n_H, rho=grid.rho, ions=SOLAR_IONS)(a))
    assert f_rich(a)[0] / f_sol(a)[0] - 1.0 == pytest.approx(0.19, abs=0.01)
    dt = 1e4 * YR
    inp = CellInputs(T=1e7, n_H=n_H, n_e=1.2 * n_H, gas={"C": rich["C"]}, elements=rich)
    update([c], inp, None, dt, Options(processes=frozenset({"sputtering"})))
    N1, M1, _dM = sputter(grid, N.copy(), M.copy(), f_rich, dt, method=c.method)
    np.testing.assert_array_equal(c.N, N1)
    np.testing.assert_array_equal(c.M, M1)


def test_the_erosion_cache_is_bounded(carbon):
    """``Composition.erosion`` keeps at most ``EROSION_CACHE`` cell conditions, dropping the oldest first; a dropped
    condition is computed again, equal (merged audit CODE B10)."""
    from pycalima.gsd import cell as gcell
    from pycalima.gsd.sputtering import SOLAR_IONS

    grid, N, M = carbon
    c = _carbon_composition(grid, N, M)
    a = np.array([1e-7, 1e-5])
    first = c.erosion(1e6, 0.01)(a)
    for i in range(gcell.EROSION_CACHE + 5):
        c.erosion(1e6 * (1.0 + 0.01 * (i + 1)), 0.01)
    assert len(c._erosion) == gcell.EROSION_CACHE
    assert (1e6, 0.01, SOLAR_IONS) not in c._erosion
    np.testing.assert_array_equal(c.erosion(1e6, 0.01)(a), first)


def test_update_equals_the_modules_in_order(carbon):
    """The oracle: collide, then sputter, then exchange_step, called directly, give update's result to round-off. With
    the 'gd89' law the exchange is today's ``exchange_step`` bit for bit. (What grows past the top kept apart:
    ``Options.top_deposit = False``; the deposit's own oracle is the next test.)"""
    from pycalima.gsd.cell import CellInputs, Options, update
    from pycalima.gsd.exchange import GrowthOptions
    from pycalima.gsd.collisions import collide
    from pycalima.gsd.exchange import Population, exchange_step
    from pycalima.gsd.materials import get_material
    from pycalima.gsd.shattering import GrainCollisions
    from pycalima.gsd.sputtering import erosion_rate, sputter
    from pycalima.gsd.velocities import RelativeVelocity

    grid, N, M = carbon
    T, n_H, dt = 3e4, 30.0, 1e6 * YR
    gas0 = {"C": 1e-4 * n_H}
    c = _carbon_composition(grid, N, M)
    inp = CellInputs(T=T, n_H=n_H, n_e=1e-2, gas=gas0, v_turb=2.6e5, L=10.0 * PC)
    res = update([c], inp, None, dt, Options(growth=GrowthOptions(law="gd89"), top_deposit=False))

    rv = RelativeVelocity(T=T, n_H=n_H, mu=1.4, v_turb=2.6e5, L=10.0 * PC)
    model = GrainCollisions(get_material("themis_ac").shatter, rv, law="KT10", alpha_f=3.3, coagulation=True,
                            a_frag_min=float(grid.a_edges[0]), collector="remove", n_speed=4, table_ppd=24, threads=1)
    r = collide(grid, N.copy(), M.copy(), model, dt, errmax=1e-3)
    gas = {"C": gas0["C"] + r["sink_M"] / M_C}
    N1, M1, dM = sputter(grid, r["N"], r["M"], erosion_rate("graphite", T, n_H, rho=grid.rho), dt)
    gas["C"] += dM / M_C
    pop = Population(get_material("themis_ac").sublimation_model(), grid, N1.copy(), M1.copy(),
                     np.full(grid.n_bins, 20.0), nucleation=False)
    exchange_step([pop], gas, T, dt)

    assert np.array_equal(c.N, pop.N) and np.array_equal(c.M, pop.M) and res.gas["C"] == gas["C"]
    assert res.keys == ["C"] and res.d_stages["C"][0] == pytest.approx(res.gas["C"] - gas0["C"], rel=1e-12)
    assert c.overflow_M == pytest.approx(r["overflow_M"] + pop.overflow_M, rel=1e-12, abs=1e-300)
    assert abs(res.conservation["C"]) < 1e-14
    # dUU as RAMSES's gsd_dust_update: the gas element and the chain's total (with the overflow) against its start
    # plus the trace floor, not bin by bin
    from pycalima.gsd.cell import X_TRACE
    floor = X_TRACE * (gas0["C"] * M_C + M.sum()) + 1e-60
    duu = max(abs(res.gas["C"] - gas0["C"]) / gas0["C"], abs(c.M.sum() + c.overflow_M - M.sum()) / (M.sum() + floor))
    assert res.duu == pytest.approx(duu, rel=1e-12) and res.duu > 0.0


@pytest.mark.parametrize("process", ["collisions", "accretion"])
def test_update_deposits_what_grows_past_the_top_in_the_top_bin_as_ramses(carbon, process):
    """On a grid without the overflow bin, what the collisions or the exchange grow past the top goes into the top
    bin right after each, as RAMSES's gsd_top_deposit (merged audit CODE C1): N_top, M_top += oN, oM, then N_top
    raised to M_top / m_max. The oracle: collide (or exchange_step), then the deposit, called directly. Nothing is
    kept apart, and the elements are conserved."""
    from pycalima.gsd.cell import CellInputs, Options, update
    from pycalima.gsd.collisions import collide
    from pycalima.gsd.exchange import GrowthOptions, Population, exchange_step
    from pycalima.gsd.materials import get_material
    from pycalima.gsd.shattering import GrainCollisions
    from pycalima.gsd.velocities import RelativeVelocity

    grid, N, M = carbon
    N, M = N.copy(), M.copy()
    N[-1], M[-1] = 50.0 * N[-1], 50.0 * M[-1]                         # the top bin full, so that it grows past
    T, n_H, dt, L = 20.0, 1e4, 3e7 * YR, 0.1 * PC
    gas0 = {"C": 3e-4 * n_H}
    c = _carbon_composition(grid, N, M)
    inp = CellInputs(T=T, n_H=n_H, n_e=1e-4, gas=gas0, v_turb=2.6e5, L=L)
    if process == "collisions":
        res = update([c], inp, None, dt, Options(processes=frozenset({"shattering", "coagulation"})))
        rv = RelativeVelocity(T=T, n_H=n_H, mu=1.4, v_turb=2.6e5, L=L)
        model = GrainCollisions(get_material("themis_ac").shatter, rv, law="KT10", alpha_f=3.3, coagulation=True,
                                a_frag_min=float(grid.a_edges[0]), collector="remove", n_speed=4, table_ppd=24,
                                threads=1)
        r = collide(grid, N.copy(), M.copy(), model, dt, errmax=1e-3)
        N1, M1, oN, oM = r["N"], r["M"], r["overflow_N"], r["overflow_M"]
    else:
        res = update([c], inp, None, dt, Options(processes=frozenset({"accretion"}),
                                                  growth=GrowthOptions(law="gd89", co="none")))
        pop = Population(get_material("themis_ac").sublimation_model(), grid, N.copy(), M.copy(),
                         np.full(grid.n_bins, 20.0), nucleation=False)
        exchange_step([pop], dict(gas0), T, dt)
        N1, M1, oN, oM = pop.N, pop.M, pop.overflow_N, pop.overflow_M
    assert oM > 0.0                                                   # it grew past the top
    N2, M2 = N1.copy(), M1.copy()
    N2[-1], M2[-1] = N2[-1] + oN, M2[-1] + oM
    N2[-1] = max(N2[-1], M2[-1] / grid.m_edges[-1])
    assert np.array_equal(c.N, N2) and np.array_equal(c.M, M2) and c.overflow_M == 0.0
    assert c.M[-1] / c.N[-1] <= grid.m_edges[-1] * (1.0 + 1e-15)
    assert abs(res.conservation["C"]) < 1e-14


def test_update_with_every_process_off_changes_nothing(carbon):
    from pycalima.gsd.cell import CellInputs, Options, update

    grid, N, M = carbon
    c = _carbon_composition(grid, N, M)
    res = update([c], CellInputs(1e4, 30.0, 1e-2, {"C": 1.0}), None, 1e6 * YR, Options(processes=frozenset()))
    assert np.array_equal(c.N, N) and np.array_equal(c.M, M)
    assert res.gas == {"C": 1.0} and res.duu == 0.0


def test_update_rejects_unknown_processes(carbon):
    from pycalima.gsd.cell import CellInputs, Options, update

    grid, N, M = carbon
    with pytest.raises(ValueError, match="unknown processes"):
        update([_carbon_composition(grid, N, M)], CellInputs(1e4, 30.0, 1e-2, {"C": 1.0}), None, 1.0,
               Options(processes=frozenset({"melting"})))


def _precool_with_explosion(grid, N, M, k_of_a):
    """A precool by hand: neutral grains with a given explosion rate at the area nodes."""
    from pycalima.gsd.cell import Precool
    from pycalima.gsd.closures import area_node

    a_star, w = area_node(grid, N, M)
    z = np.zeros(grid.n_bins)
    return Precool([z], [z], [None], [w], [np.pi * w * a_star ** 2], [(a_star, k_of_a(a_star))])


def test_explosion_at_a_constant_rate_removes_both_moments_exactly(carbon):
    from pycalima.gsd.cell import CellInputs, Options, update

    grid, N, M = carbon
    k, dt = 2e-14, 3e13
    pre = _precool_with_explosion(grid, N, M, lambda a: np.full(np.shape(a), k))
    c = _carbon_composition(grid, N, M)
    res = update([c], CellInputs(100.0, 30.0, 1e-2, {"C": 1.0}), pre, dt,
                 Options(processes=frozenset({"explosion"}), explosion_route="gas"))
    np.testing.assert_allclose(c.N, N * np.exp(-k * dt), rtol=1e-12)
    np.testing.assert_allclose(c.M, M * np.exp(-k * dt), rtol=1e-12)
    assert res.gas["C"] == pytest.approx(1.0 + M.sum() * (1 - np.exp(-k * dt)) / M_C, rel=1e-12)
    assert abs(res.conservation["C"]) < 1e-14


def test_explosion_to_fragments_conserves_carbon_and_keeps_the_bins_realisable(carbon):
    """A steep rate (large grains explode): the fragments stay on the grid, carbon is conserved, every bin keeps a
    mean mass inside its edges, and the mass moves to smaller grains."""
    from pycalima.gsd.cell import CellInputs, Options, update

    grid, N, M = carbon
    pre = _precool_with_explosion(grid, N, M, lambda a: 1e-13 * (np.asarray(a) / 1e-5) ** 4)
    c = _carbon_composition(grid, N, M)
    res = update([c], CellInputs(100.0, 30.0, 1e-2, {"C": 1.0}), pre, 1e13, Options(processes=frozenset({"explosion"})))
    assert abs(res.conservation["C"]) < 1e-14
    assert res.gas["C"] == pytest.approx(1.0, rel=1e-12)          # fragments from the grid's lowest edge up
    filled = c.N > 0
    mbar = c.M[filled] / c.N[filled]
    assert np.all(mbar >= grid.m_edges[:-1][filled] * (1 - 1e-12)) and np.all(mbar <= grid.m_edges[1:][filled] * (1 + 1e-12))
    a = grid.a_centres
    assert np.sum(c.M * a) / c.M.sum() < np.sum(M * a) / M.sum()
    assert c.M[-1] < M[-1] and c.M[0] > M[0]


def test_explosion_route_must_be_known(carbon):
    from pycalima.gsd.cell import CellInputs, Options, update

    grid, N, M = carbon
    pre = _precool_with_explosion(grid, N, M, lambda a: np.full(np.shape(a), 1e-14))
    with pytest.raises(ValueError, match="explosion_route"):
        update([_carbon_composition(grid, N, M)], CellInputs(100.0, 30.0, 1e-2, {"C": 1.0}), pre, 1e13,
               Options(processes=frozenset({"explosion"}), explosion_route="ions"))


def test_update_with_the_pair_rule_equals_collide_with_it():
    """Carbon's pair rule through the cell: in cold dense gas the molecules freeze onto the grains, as collide gives
    with the same rule, and carbon is conserved."""
    from pycalima.gsd.carbon import CarbonLayout
    from pycalima.gsd.cell import CellInputs, Options, update
    from pycalima.gsd.collisions import collide
    from pycalima.gsd.materials import get_material
    from pycalima.gsd.pairs import PairRule
    from pycalima.gsd.shattering import GrainCollisions
    from pycalima.gsd.velocities import RelativeVelocity

    layout = CarbonLayout()
    grid = layout.grid()
    N, M = _carbon_state(grid, 1e4)
    rule = PairRule.from_layout(layout, grid)
    c = _carbon_composition(grid, N, M)
    c.pair_rule = rule
    dt = 1e5 * YR
    res = update([c], CellInputs(10.0, 1e4, 1e-4, {"C": 1.0}), None, dt,
                 Options(processes=frozenset({"coagulation", "shattering"}), top_deposit=False))  # (collide's own)
    model = GrainCollisions(get_material("themis_ac").shatter, RelativeVelocity(T=10.0, n_H=1e4, mu=1.4),
                            coagulation=True, a_frag_min=float(grid.a_edges[0]), collector="remove", threads=1,
                            pair_rule=rule)
    r = collide(grid, N.copy(), M.copy(), model, dt, errmax=1e-3)
    np.testing.assert_allclose(c.N, r["N"], rtol=1e-12)
    np.testing.assert_allclose(c.M, r["M"], rtol=1e-12)
    assert c.M[:4].sum() < M[:4].sum() * (1 - 1e-3)                # the molecules freeze out
    assert abs(res.conservation["C"]) < 1e-14


def _accreting_inputs():
    """Cold dense gas with all the carbon available: the largest grains grow past 1 um within the step."""
    from pycalima.gsd.cell import CellInputs

    return CellInputs(T=20.0, n_H=1e4, n_e=1e-4, gas={"C": 3e-4 * 1e4})


def _accreting(**kw):
    """Accretion alone with the default law, all the gas carbon available (no CO cut: these tests are about the
    overflow and the molecular bins; the CO rules have their own tests)."""
    from pycalima.gsd.cell import Options
    from pycalima.gsd.exchange import GrowthOptions

    return Options(processes=frozenset({"accretion"}), growth=GrowthOptions(co="none"), **kw)


def test_a_passive_overflow_bin_is_the_grid_below_plus_what_grew_past_it(carbon):
    """While the overflow bin is (nearly) empty, update runs on the grid below it: bit-identical to a run without the
    bin, whose top-of-grid collector holds exactly what the passive bin receives."""
    from pycalima.gsd.cell import Options, update

    grid, N, M = carbon
    opt = _accreting(top_deposit=False)                             # the plain grid keeps it apart, as the bin does
    plain = _carbon_composition(grid, N, M)
    r0 = update([plain], _accreting_inputs(), None, 3e7 * YR, opt)
    go = grid.with_overflow(1e-3)
    over = _carbon_composition(go, np.append(N, 0.0), np.append(M, 0.0))
    r1 = update([over], _accreting_inputs(), None, 3e7 * YR, opt)
    assert plain.overflow_M > 0.0                                   # grains did grow past 1 um
    assert np.array_equal(over.N[:-1], plain.N) and np.array_equal(over.M[:-1], plain.M)
    assert over.M[-1] == plain.overflow_M and over.overflow_M == 0.0
    assert r1.gas == r0.gas and abs(r1.conservation["C"]) < 1e-14
    assert r1.overflow_share[0] == pytest.approx(over.M[-1] / over.M.sum()) and r0.overflow_share == [0.0]


def test_an_active_overflow_bin_is_an_ordinary_bin(carbon):
    """Above the gate the bin is computed like any other: update equals a run on the same edges with no overflow
    flag."""
    from pycalima.gsd.cell import Options, update
    from pycalima.gsd.grid import MassGrid

    grid, N, M = carbon
    go = grid.with_overflow(1e-3)
    N1, M1 = np.append(N, 1e-3 * N[-1]), np.append(M, 1e-3 * N[-1] * go.m_edges[-2] * 2.0)
    opt = _accreting(top_deposit=False)                             # past the active bin: kept apart in both
    a = _carbon_composition(go, N1, M1)
    ref = _carbon_composition(MassGrid(go.m_edges, go.rho), N1, M1)
    assert M1[-1] > opt.overflow_gate * M1.sum()                    # active from the start
    ra = update([a], _accreting_inputs(), None, 3e7 * YR, opt)
    rr = update([ref], _accreting_inputs(), None, 3e7 * YR, opt)
    assert np.array_equal(a.N, ref.N) and np.array_equal(a.M, ref.M) and ra.gas == rr.gas
    assert a.overflow_M == ref.overflow_M and ra.overflow_share[0] == pytest.approx(a.M[-1] / a.M.sum())


def test_strict_mode_raises_when_the_overflow_bin_fills_up(carbon):
    from pycalima.gsd.cell import Options, update

    grid, N, M = carbon
    go = grid.with_overflow(1e-3)
    c = _carbon_composition(go, np.append(N, N[-1]), np.append(M, M[-1] * 5.0))
    with pytest.raises(RuntimeError, match="overflow bin holds"):
        update([c], _accreting_inputs(), None, 1e3 * YR, _accreting(strict=True))


@pytest.mark.parametrize("route", ["fragments", "gas"])
def test_a_vanishing_explosion_rate_leaves_the_bins_finite_and_conserves(carbon, route):
    """k dt down to 1e-30: the surviving number fraction rounds to 1 before the mass fraction does. That mass without
    number stays in its bin; nothing becomes NaN, and carbon is conserved."""
    from pycalima.gsd.cell import CellInputs, Options, update

    grid, N, M = carbon
    pre = _precool_with_explosion(grid, N, M, lambda a: np.geomspace(1e-60, 1e-20, np.size(a)))
    c = _carbon_composition(grid, N, M)
    res = update([c], CellInputs(100.0, 30.0, 1e-2, {"C": 1.0}), pre, 1e10,
                 Options(processes=frozenset({"explosion"}), explosion_route=route))
    assert np.all(np.isfinite(c.N)) and np.all(np.isfinite(c.M))
    assert abs(res.conservation["C"]) < 1e-14
    np.testing.assert_allclose(c.M, M, rtol=1e-9)


def test_a_p_of_z_wider_than_ramses_cap_takes_the_gaussian_factors():
    """As RAMSES (GSD_NPZ = 1024), a P(Z) on more than ``NPZ_CAP`` charges takes staging's Gaussian WD99 factor at the
    solve's <Z>, sigma; one on at most the cap is summed exactly (code review M2)."""
    from types import SimpleNamespace

    from pycalima.gsd.charging import NPZ_CAP, ChargeState
    from pycalima.models.dust_charge.coulomb_focusing import coulomb_factors
    from pycalima.models.dust_charge.shared_physics import DS87_J_function_vec

    a, T = np.array([1e-5, 2e-5]), 1e6
    res = [dict(Zmean=300.0, Zsigma=70.0, discrete=True, Gamma=0.0), dict(Zmean=50.0, Zsigma=5.0, discrete=True,
                                                                          Gamma=0.0)]
    st = ChargeState(SimpleNamespace(a=a, lattice=False), res, dict(T=T))
    win = [np.arange(-212.0, -212.0 + NPZ_CAP + 1), np.arange(30.0, 30.0 + NPZ_CAP)]   # 1025 and 1024 charges
    st.exact_distribution = lambda k: (win[k], np.full(win[k].size, 1.0 / win[k].size))
    D = st.ion_focusing(2.0, cap=NPZ_CAP)
    assert D[0] == coulomb_factors(300.0, 70.0, T, 1e-5, 2)[3]
    Z = win[1]
    assert D[1] == float(np.full(Z.size, 1.0 / Z.size) @ DS87_J_function_vec(Z, 2.0 + 0 * Z, 2e-5 + 0 * Z, T + 0 * Z))
    assert st.ion_focusing(2.0)[0] != D[0]                              # no cap: the exact sum


def test_gd89_without_a_grain_record_books_the_uptake_at_the_compositions_per_gram(carbon):
    """With ``grain = None`` the composition's per_gram, not the sublimation model's unit, is the key atoms per gram
    of the exchange: a per_gram 20 % off the model's still conserves the key element (code review B8)."""
    from pycalima.gsd.cell import CellInputs, Composition, Options, update
    from pycalima.gsd.exchange import GrowthOptions
    from pycalima.gsd.materials import get_material

    grid, N, M = carbon
    mat = get_material("themis_ac")
    c = Composition(grid, N.copy(), M.copy(), "C", 1.2 / M_C, mat.shatter, sublimation=mat.sublimation_model())
    res = update([c], CellInputs(20.0, 1e4, 1e-4, {"C": 1e-4 * 1e4}), None, 1e12,
                 Options(processes=frozenset({"accretion"}), growth=GrowthOptions(law="gd89", co="none")))
    assert c.M.sum() + c.overflow_M > 1.01 * M.sum()                  # it grew
    assert abs(res.conservation["C"]) < 1e-13


def test_a_sublimation_model_of_another_density_is_refused(carbon):
    """graphite's GD89 model (2.24 g/cm3) on THEMIS a-C's grid (1.6) would scale the uptake rate by the density ratio."""
    from pycalima.gsd.cell import CellInputs, Options, update
    from pycalima.gsd.exchange import GrowthOptions
    from pycalima.models.dust_radiation.sublimation_kinetics import get_sublimation_model

    grid, N, M = carbon
    c = _carbon_composition(grid, N, M)
    c.sublimation = get_sublimation_model("graphite", "GD89")
    with pytest.raises(ValueError, match="density"):
        update([c], CellInputs(20.0, 1e4, 1e-4, {"C": 1.0}), None, 1e10,
               Options(processes=frozenset({"accretion"}), growth=GrowthOptions(law="gd89")))


def test_molecular_bins_skip_the_grain_explosion_and_accretion(carbon):
    """With molecular_bins = 4 (CarbonLayout's PAH bins), a constant explosion rate and accretion both leave bins 0-3
    exactly as they were: a molecule's charge and fission come from the PAH operator (R1), and molecular growth is off.
    The grain bins above still explode and grow, and carbon is conserved."""
    from pycalima.gsd.cell import CellInputs, Options, update

    grid, N, M = carbon
    pre = _precool_with_explosion(grid, N, M, lambda a: np.full(np.shape(a), 2e-14))
    c = _carbon_composition(grid, N, M)
    c.molecular_bins = 4
    res = update([c], CellInputs(100.0, 30.0, 1e-2, {"C": 1.0}), pre, 3e13,
                 Options(processes=frozenset({"explosion"}), explosion_route="gas"))
    assert np.array_equal(c.N[:4], N[:4]) and np.array_equal(c.M[:4], M[:4])
    np.testing.assert_allclose(c.M[4:], M[4:] * np.exp(-2e-14 * 3e13), rtol=1e-12)
    assert abs(res.conservation["C"]) < 1e-14
    c = _carbon_composition(grid, N, M)
    c.molecular_bins = 4
    res = update([c], _accreting_inputs(), None, 3e7 * YR, _accreting())
    assert np.array_equal(c.N[:4], N[:4]) and np.array_equal(c.M[:4], M[:4])
    assert c.M[4:].sum() > M[4:].sum() * (1 + 1e-3) and abs(res.conservation["C"]) < 1e-14


def test_the_default_u_grid_keeps_the_cache_names_and_ramses_grid_has_its_own():
    from pycalima.gsd import charging as ch

    L0, L1 = ch.AGN_GROUP_L0, ch.AGN_GROUP_L1
    assert ch._table_path("silicate", 1e-6, L0, L1) == ch._table_path("silicate", 1e-6, L0, L1, ch.U_GRID)
    assert ch._table_path("silicate", 1e-6, L0, L1, ch.RAMSES_U_GRID) != ch._table_path("silicate", 1e-6, L0, L1)


def test_area_node_tables_on_the_ramses_u_grid():
    """RAMSES's 401 potentials to 1 kV (``RAMSES_U_GRID``): every node table on that grid, the blend at a node the
    node's table, and the charge in a diffuse cell within 1e-3 charges of the default grid's."""
    from pycalima.gsd.charging import RAMSES_U_GRID, AreaNodeCharging
    from pycalima.gsd.grid import MassGrid
    from pycalima.models.dust_charge import rt_group_charging as rg

    grid = MassGrid.from_radii(3e-7, 3e-5, 1.0, 3.3)
    groups = (rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1)
    a = AreaNodeCharging("silicate", grid, radii_per_bin=2, groups=groups)
    b = AreaNodeCharging("silicate", grid, radii_per_bin=2, groups=groups, u_grid=RAMSES_U_GRID)
    for radii, tabs in zip(b.node_radii, b.node_tables):
        for t in tabs:
            assert np.asarray(t["U"]).size == RAMSES_U_GRID["n"]
            assert np.isclose(np.max(t["U"]), RAMSES_U_GRID["u_max"])
    N, M = _carbon_state(grid, 1.0)
    ph = _isrf_photons(a.L0, a.L1)
    sa, _ = a.solve(N, M, ph, 100.0, 1e-2)
    sb, _ = b.solve(N, M, ph, 100.0, 1e-2)
    np.testing.assert_allclose(sb.Zmean, sa.Zmean, atol=1e-3, rtol=0.0)


def test_precool_depends_on_the_photons_only_through_c_red_n(silicate_charging):
    """The photon rates are fluxes c_red N_g: c_red 1e-3 c with 1e3 the photons gives the same charge and heating."""
    import dataclasses

    from pycalima.gsd.cell import CellInputs, Composition, precool

    grid, ch = silicate_charging
    N, M = _carbon_state(grid, 1.0)
    ph = _isrf_photons(ch.L0, ch.L1)
    ph3 = dataclasses.replace(ph, N=ph.N * 1e3)
    inp = CellInputs(T=100.0, n_H=1.0, n_e=1e-2, gas={"Si": 0.0}, photons=ph)
    inp3 = CellInputs(T=100.0, n_H=1.0, n_e=1e-2, gas={"Si": 0.0}, photons=ph3, c_red=2.99792458e7)
    p1 = precool([Composition(grid, N, M, "Si", 1.0, None, charging=ch)], inp)
    p3 = precool([Composition(grid, N, M, "Si", 1.0, None, charging=ch)], inp3)
    np.testing.assert_allclose(p3.states[0].Zmean, p1.states[0].Zmean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p3.heating[0], p1.heating[0], rtol=1e-12)
    np.testing.assert_allclose(p3.cooling[0], p1.cooling[0], rtol=1e-12)


def test_precool_recombination_is_area_weighted_and_leaves_the_rest_unchanged(silicate_charging):
    from pycalima.gsd.cell import CellInputs, Composition, precool
    from pycalima.models.dust_charge import rt_group_charging as rg

    grid, ch = silicate_charging
    N, M = _carbon_state(grid, 1.0)
    inp = CellInputs(T=100.0, n_H=1.0, n_e=1e-2, gas={"Si": 0.0}, photons=_isrf_photons(ch.L0, ch.L1))
    p0 = precool([Composition(grid, N, M, "Si", 1.0, None, charging=ch)], inp)
    p1 = precool([Composition(grid, N, M, "Si", 1.0, None, charging=ch)], inp, recombination=True)
    p3 = precool([Composition(grid, 3 * N, 3 * M, "Si", 1.0, None, charging=ch)], inp, recombination=True)
    assert p0.recombination == [None] and p0.states[0].alpha is None
    for k in ("heating", "cooling", "weights"):
        np.testing.assert_array_equal(getattr(p1, k)[0], getattr(p0, k)[0])
    rec = p1.recombination[0]
    assert rec.shape == (grid.n_bins, len(rg.RECOMB_IONS)) and np.all(rec >= 0.0) and np.any(rec > 0.0)
    np.testing.assert_allclose(rec, p1.weights[0][:, None] * p1.states[0].alpha, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(p3.recombination[0], 3 * rec, rtol=1e-12)


def test_sticking_plus_release_is_the_capture_rate(silicate_charging):
    """Review P3 (2026-12-09): an ion that hits a grain sticks (the growth law's alpha s) or recombines and leaves,
    never both. With ``precool(..., growth=...)`` the grain recombination of each formula element's ion is (1 - alpha s)
    of its capture into recombination C_rec (the precool without growth), with the law's own alpha s; the growth law
    sticks alpha s of the full capture C = area v D_1 (``CellLaw``'s G nodes, all charges). So, per grain bin, sticking
    of the recombining collisions plus release is C_rec, and the sticking plus the release plus the collisions that
    neither stick nor recombine is C. The other ions keep their recombination."""
    from pycalima.gsd import materials
    from pycalima.gsd.cell import CellInputs, Composition, precool
    from pycalima.gsd.exchange import CellLaw, GrowthOptions, growth_stick
    from pycalima.models.dust_charge import rt_group_charging as rg

    grid, ch = silicate_charging
    N, M = _carbon_state(grid, 1.0)
    mat = materials.get_material("silicate")
    apg = mat.growth.atoms_per_gram()
    els = mat.growth.elements
    gas = {e: 1e-6 for e in els}
    stages = {e: [0.0, 1.0] for e in els}                     # every formula element singly ionised
    inp = CellInputs(T=100.0, n_H=1.0, n_e=1e-2, gas=gas, stages=stages, T_d=30.0,
                     photons=_isrf_photons(ch.L0, ch.L1), G0=1.0)
    key = "Si"
    gopt = GrowthOptions(ice="none")
    comp = lambda: Composition(grid, N, M, key, apg[key], None, charging=ch, grain=mat)   # noqa: E731
    p0 = precool([comp()], inp, recombination=True)
    p1 = precool([comp()], inp, recombination=True, growth=gopt)
    C_rec, R = p0.recombination[0], p1.recombination[0]
    names = [n for n, _m, _ip in rg.RECOMB_IONS]
    stick = growth_stick(mat, gopt, inp.T, np.full(grid.n_bins, inp.T_d), p1.f_bare[0])
    a_star, D = p1.focus[0]
    law = CellLaw(mat, grid, gopt, inp.T, np.full(grid.n_bins, inp.T_d), gas, stages, p1.area[0] / np.pi, a_star,
                  D=D, f_bare=p1.f_bare[0])
    F = law.element_fluxes()
    Fk = F[law.key]
    nu_k = law.nu[law.key]
    for j, name in enumerate(names):
        if name not in els:
            np.testing.assert_array_equal(R[:, j], C_rec[:, j])
            continue
        als = law.alpha[name] * law.s_ice
        lam = 1.0 if name == law.key else min(1.0, (law.nu[name] / nu_k) * (Fk / F[name]))
        f_stick = als * lam
        np.testing.assert_allclose(stick[name], als, rtol=1e-14)
        C = p1.area[0] * law.v[name] * D[:, 1]                  # captures per ion per second, all charges
        S_eff = f_stick * C                                     # CODE A4 stoichiometric sticking per ion
        np.testing.assert_allclose(R[:, j], (1.0 - f_stick) * C_rec[:, j], rtol=1e-14)
        np.testing.assert_allclose(f_stick * C_rec[:, j] + R[:, j], C_rec[:, j], rtol=1e-13)
        rest = (1.0 - f_stick) * (C - C_rec[:, j])              # neither stick nor recombine
        np.testing.assert_allclose(S_eff + R[:, j] + rest, C, rtol=1e-12)
        assert np.all(R[:, j] < C_rec[:, j]) and np.all(f_stick > 0.0)
    # CODE C6 (2): cell-integrated sticking matches stoichiometric uptake per element
    S_key_tot = float(np.sum(gas[law.key] * law.alpha[law.key] * law.s_ice * p1.area[0] * law.v[law.key] * D[:, 1]))
    for name in els:
        lam = 1.0 if name == law.key else min(1.0, (law.nu[name] / nu_k) * (Fk / F[name]))
        S_e_tot = float(np.sum(gas[name] * law.alpha[name] * law.s_ice * lam * p1.area[0] * law.v[name] * D[:, 1]))
        assert S_e_tot == pytest.approx((law.nu[name] / nu_k) * S_key_tot, rel=1e-12)


def test_a_cell_without_photons_has_no_photoprocess(silicate_charging):
    """F22 (the user's decision of 2026-12-10): no RT photons (every N_g <= SMALL_NP) and no UV background. The charge is
    the collisional one (the solve with no photons: Gamma = 0, the same charge as photons=None), the explosion samples
    are those of no photons, and the bare fraction has no photodesorption (0 below 100 K, 1 above). With a UV background
    or photons above SMALL_NP the cell is not F22 and keeps the bare fraction's G0 floor."""
    import dataclasses

    from pycalima.gsd.cell import SMALL_NP, CellInputs, precool

    grid, ch = silicate_charging
    ph = _isrf_photons(ch.L0, ch.L1)
    trace = dataclasses.replace(ph, N=np.full(ph.N.size, SMALL_NP))
    above = dataclasses.replace(ph, N=np.full(ph.N.size, 1e-40))
    kw = dict(T=50.0, n_H=10.0, n_e=1e-3, gas={"Si": 1e-5, "O": 3e-3}, T_d=15.0)
    assert CellInputs(**kw).photon_free and CellInputs(**kw, photons=trace).photon_free
    assert not CellInputs(**kw, photons=above).photon_free
    assert not CellInputs(**kw, photons=trace, G0_bg=1.0).photon_free
    c = _silicate_composition(grid, ch, 10.0)
    p0 = precool([c], CellInputs(**kw))
    p1 = precool([c], CellInputs(**kw, photons=trace, G0=1e-50))
    np.testing.assert_array_equal(p1.states[0].Zmean, p0.states[0].Zmean)
    np.testing.assert_array_equal(p1.heating[0], 0.0)
    np.testing.assert_array_equal(p1.explosion[0].a, p0.explosion[0].a)
    np.testing.assert_array_equal(p1.explosion[0].k, p0.explosion[0].k)
    assert np.all(p1.cooling[0] > 0.0) and np.all(p1.states[0].Zmean < 0.0)
    # the bare fraction: CODE D5 internal CR-induced UV floor applies in dark cells when G0_cr > 0,
    # and G0_cr = 0 recovers strict zero-photodesorption (0.0 below 100 K)
    assert np.all(p1.f_bare[0] > 0.0) and np.all(p1.f_bare[0] < 1.0)
    p1_nocr = precool([c], CellInputs(**kw, photons=trace, G0=1e-50, G0_cr=0.0))
    np.testing.assert_array_equal(p1_nocr.f_bare[0], 0.0)
    pb = precool([c], CellInputs(**kw, photons=trace, G0_bg=1e-6))
    assert np.all(pb.f_bare[0] > 0.0) and np.all(pb.f_bare[0] < 1.0)


def test_the_bare_fraction_without_photons_is_ice_below_100_k():
    """bare_fraction_h09(dark=True) with CODE D5: internal CR-induced UV floor G0_cr applies in dark cells
    whenever G0_cr > 0; with G0_cr = 0.0 cold dust is fully iced (0) and warm dust smoothly sublimates (~1)."""
    from pycalima.gsd.exchange import bare_fraction_h09

    Td = np.array([10.0, 50.0, 115.0, 300.0])
    for G0 in (0.0, 1e-8, 1.7):
        f0 = bare_fraction_h09(1e-4, 100.0, G0, Td, dark=True, G0_cr=0.0)
        assert f0[0] == 0.0 and f0[1] == 0.0 and f0[2] > 0.999 and f0[3] == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_array_equal(
            bare_fraction_h09(1e-4, 100.0, G0, np.array([10.0, 50.0, 99.9, 100.0, 300.0]),
                              dark=True, G0_cr=0.0, o_sticking=False),
            [0, 0, 0, 1, 1],
        )
    np.testing.assert_array_equal(bare_fraction_h09(0.0, 100.0, 0.0, Td, dark=True, G0_cr=0.0), 1.0)
    f_dark = bare_fraction_h09(1e-4, 100.0, 1.7, Td, dark=True)
    f_lit0 = bare_fraction_h09(1e-4, 100.0, 0.0, Td, dark=False)
    np.testing.assert_array_equal(f_dark, f_lit0)
    assert np.all((f_dark[:2] > 0.0) & (f_dark[:2] < 1.0)) and np.all(f_dark[2:] > 0.999)


def test_the_photo_threshold_is_the_neutral_grains_photoemission_threshold():
    """F22 on the photo-active groups (the UV groups, the user's choice of 2026-12-11): a bin's photo-threshold is the
    smallest IP(Z = 0, a) = W + e^2/a (1/2 + 2 (3 A)/a) over its radii, at its top radius as IP falls with a; the
    layouts s14, carbon7 and the p5 bench (graphite to 1 um in each) give 4.40072 eV, below the photodesorption band's
    5.6 eV, so only the IR group (0.1-1 eV) is masked. Silicate alone (W = 8 eV) gives 5.6 eV: groups 1 and 2."""
    from pycalima.gsd.charging import PD_BAND_LO, photo_threshold
    from pycalima.models.dust_charge import rt_group_charging as rg
    from pycalima.models.dust_charge.shared_physics import E_STATC

    ev = 1.602176634e-12

    def ip0(W, a):
        e2a = E_STATC ** 2 / a / ev
        return W + 0.5 * e2a + 2.0 * e2a * (0.3e-8 / a)

    for mat, W, (lo, hi) in (("graphite", 4.4, (1.05e-7, 2.00461286e-7)), ("silicate", 8.0, (1e-7, 2e-6)),
                             ("graphite", 4.4, (3e-6, 1e-4))):
        np.testing.assert_allclose(photo_threshold(mat, lo, hi), ip0(W, hi), rtol=1e-15)
        assert photo_threshold(mat, lo, hi) < ip0(W, lo)
    L1 = np.asarray(rg.DEFAULT_GROUP_L1)
    e = min(PD_BAND_LO, photo_threshold("graphite", 5.310031469e-06, 1e-4), photo_threshold("silicate", 1e-7, 1e-4))
    np.testing.assert_allclose(e, 4.40072, rtol=0, atol=5e-6)
    np.testing.assert_array_equal(L1 > e, [False] + [True] * 7)
    e_si = min(PD_BAND_LO, photo_threshold("silicate", 1e-7, 1e-4))
    np.testing.assert_array_equal(L1 > e_si, [False, False] + [True] * 6)


def test_a_cell_with_photons_in_the_ir_group_only_has_no_photoprocess(silicate_charging):
    """F22 on the photo-active groups: photons in a group below the photo-threshold (here silicate's: groups 1 and 2,
    up to 5.6 eV) do not make a photoprocess. precool sets ``CellInputs.photo_active`` from the compositions and then
    gives the cell with photons in groups 1-2 only and no UV background the no-photon cell's charge, explosion samples
    and bare fraction (no photodesorption); without the mask (every group active) the cell is not F22. With UV the
    mask changes nothing."""
    import dataclasses

    from pycalima.gsd.cell import CellInputs, photo_active, precool

    grid, ch = silicate_charging
    c = _silicate_composition(grid, ch, 10.0)
    ph = _isrf_photons(ch.L0, ch.L1)
    act = photo_active([c], ch.L1)
    np.testing.assert_array_equal(act, [False, False] + [True] * 6)
    N_ir = np.zeros(ph.N.size)
    N_ir[:2] = [3e-2, 1e-3]
    ir = dataclasses.replace(ph, N=N_ir)
    kw = dict(T=50.0, n_H=10.0, n_e=1e-3, gas={"Si": 1e-5, "O": 3e-3}, T_d=15.0)
    assert not CellInputs(**kw, photons=ir).photon_free
    assert CellInputs(**kw, photons=ir, photo_active=act).photon_free
    assert not CellInputs(**kw, photons=ir, photo_active=act, G0_bg=1e-3).photon_free
    p0 = precool([c], CellInputs(**kw))
    p1 = precool([c], CellInputs(**kw, photons=ir))
    np.testing.assert_array_equal(p1.states[0].Zmean, p0.states[0].Zmean)
    np.testing.assert_array_equal(p1.heating[0], 0.0)
    np.testing.assert_array_equal(p1.explosion[0].k, p0.explosion[0].k)
    np.testing.assert_array_equal(p1.f_bare[0], p0.f_bare[0])
    p1_nocr = precool([c], CellInputs(**kw, photons=ir, G0_cr=0.0))
    np.testing.assert_array_equal(p1_nocr.f_bare[0], 0.0)
    # with UV: the mask the precool sets changes nothing (every group as given)
    kw_uv = {**kw, "photons": ph}
    pa = precool([c], CellInputs(**kw_uv))
    pb = precool([c], CellInputs(**kw_uv, photo_active=np.ones(ph.N.size, bool)))
    for k in ("heating", "cooling", "f_bare"):
        np.testing.assert_array_equal(getattr(pa, k)[0], getattr(pb, k)[0])
    np.testing.assert_array_equal(pa.states[0].Zmean, pb.states[0].Zmean)
    assert np.all(pa.heating[0] > 0.0)
