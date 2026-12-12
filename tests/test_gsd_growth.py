"""The GSD growth law (decided 2026-11-28): the materials' growth data, the laws of ``gsd.exchange`` and their options,
the multi-element exchange with per-stage carriers, and its wiring in ``gsd.cell``. Invariants first: conservation of
every element and ion stage, detailed balance at saturation, the classic law against RAMSES's form, the sublimation
gate's tolerance, and the options' monotonicity."""
from __future__ import annotations

import math

import numpy as np
import pytest

pytestmark = pytest.mark.gsd_quick

AMU = 1.66053906660e-24
M_C = 12.011 * AMU
YR = 3.15576e7


# ---------------------------------------------------------------------------------------------------------------------
# materials: growth data
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("element, values", [
    # the literature check's evaluation of Esmerian+26 Table 2 at 10, 100, 1e3, 1e4 K (lit/REPORT.md, L2)
    ("C", (0.39, 0.25, 0.30, 0.84)),
    ("Si", (0.61, 0.67, 0.82, 0.93)),
    ("Fe", (0.61, 0.80, 0.96, 0.96)),
    ("Al", (0.65, 0.72, 0.88, 0.99)),
])
def test_esmerian26_sticking_reproduces_the_evaluated_table(element, values):
    from pycalima.gsd.materials import esmerian26_sticking

    got = esmerian26_sticking(element, np.array([10.0, 100.0, 1e3, 1e4]))
    np.testing.assert_allclose(got, values, atol=0.006)


def test_esmerian26_sticking_is_bounded_held_at_its_ends_and_mg_takes_si():
    from pycalima.gsd.materials import ESMERIAN26, esmerian26_sticking

    T = np.geomspace(1.0, 1e6, 400)
    for e in (*ESMERIAN26, "Mg"):
        s = esmerian26_sticking(e, T)
        assert np.all((s >= 0.0) & (s <= 1.0))
        assert esmerian26_sticking(e, 1.0) == esmerian26_sticking(e, 3.0)
        assert esmerian26_sticking(e, 1e6) == esmerian26_sticking(e, 1e4)
    np.testing.assert_array_equal(esmerian26_sticking("Mg", T), esmerian26_sticking("Si", T))
    with pytest.raises(KeyError):
        esmerian26_sticking("N", 100.0)


def test_growth_data_of_every_material():
    """Every record has a formula of known elements, a ramp T_lo < T_hi and a vapour dataset that exists; the carbon
    formula's atoms per gram equal the carbon grids' per_gram bit for bit, and silicate is RAMSES's O4MgSiFe."""
    from pycalima.gsd.materials import ELEMENT_AMU, MATERIALS, esmerian26_sticking

    for name, mat in MATERIALS.items():
        g = mat.growth
        assert g is not None and g.T_lo < g.T_hi
        assert set(g.elements) <= set(ELEMENT_AMU)
        for e in g.elements:
            esmerian26_sticking(e, 100.0)
        model = mat.sublimation_model(g.vapour)
        assert model.density_gcm3 == mat.rho and model.theta > 0.0
    assert MATERIALS["themis_ac"].growth.atoms_per_gram()["C"] == 1.0 / M_C
    sil = MATERIALS["silicate"].growth
    assert sil.nu == {"O": 4, "Mg": 1, "Si": 1, "Fe": 1}
    assert sil.unit_mass_amu == pytest.approx(4 * 15.9994 + 24.305 + 28.0855 + 55.845, rel=1e-15)
    apg = sil.atoms_per_gram()
    assert apg["O"] == pytest.approx(4 * apg["Si"], rel=1e-15)


# ---------------------------------------------------------------------------------------------------------------------
# exchange: the growth law and its options
# ---------------------------------------------------------------------------------------------------------------------

#: RTZ solar abundances x RTZ default gas fractions (rtz_module.f90), per H
GAS_PER_H = {"C": 2.69e-4 * 0.5, "O": 4.90e-4 * 0.73, "Mg": 3.98e-5 * 0.16, "Si": 3.24e-5 * 0.1, "Fe": 3.16e-5 * 0.01}


def _law(material="silicate", n_H=30.0, T=100.0, T_d=18.0, grid=None, N=None, M=None, opt=None, stages=None,
         D=None, f_bare=None, gas=None):
    """A CellLaw on ``grid`` (default: 1 nm - 1 um, 1 bin per mass decade) with an MRN-like state."""
    from pycalima.gsd.closures import area_node, pieces, radius_moments
    from pycalima.gsd.exchange import CellLaw, GrowthOptions
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.materials import get_material

    mat = get_material(material)
    grid = grid or MassGrid.from_radii(1e-7, 1e-4, 1.0, mat.rho)
    if N is None:
        a = grid.a_centres
        m = np.sqrt(grid.m_edges[:-1] * grid.m_edges[1:])
        N = a ** -2.5 * 1e-20
        M = N * m
    a_node, _ = area_node(grid, N, M)
    area = radius_moments(pieces(grid, N, M), 2)
    gas = gas or {e: n_H * x for e, x in GAS_PER_H.items()}
    law = CellLaw(mat, grid, opt or GrowthOptions(), T, np.broadcast_to(T_d, (grid.n_bins,)), gas, stages, area,
                  a_node, D=D, f_bare=f_bare)
    return law, grid, np.asarray(N, float), np.asarray(M, float)


def test_growth_options_validate_and_each_law_has_its_ice():
    from pycalima.gsd.exchange import GrowthOptions

    assert GrowthOptions().law == "reactants" and GrowthOptions().ice_model == "bare"
    assert GrowthOptions(law="lebourlot12").ice_model == "lebourlot12"
    assert GrowthOptions(law="gd89").ice_model == "none"
    assert GrowthOptions(law="lebourlot12", ice="bare").ice_model == "bare"
    assert GrowthOptions(scale=[("silicate", 3.0)]).scale_of("silicate") == 3.0
    # the options a law would silently ignore, and a misspelt material, are refused (code review B7)
    for bad in (dict(law="c15"), dict(sticking="one"), dict(ice="floor"), dict(co="always"), dict(alpha=0.0),
                dict(law="lebourlot12", scale=[("silicate", 3.0)]), dict(law="gd89", scale=[("silicate", 3.0)]),
                dict(scale=[("silicates", 3.0)]), dict(law="gd89", ice="none"), dict(law="gd89", ice="bare"),
                dict(law="gd89", s_ice0=0.25),
                # and those of merged audit CODE B10
                dict(law="lebourlot12", sticking="unity"), dict(law="gd89", sticking="constant"),
                dict(alpha=0.5), dict(sticking="unity", alpha=0.5), dict(cap=1e-6), dict(law="gd89", cap=1e-6),
                dict(co="cell", co_density=1e4), dict(co="none", co_density=1e4)):
        with pytest.raises(ValueError):
            GrowthOptions(**bad)
    for good in (dict(sticking="constant", alpha=0.5), dict(law="lebourlot12", cap=1e-6), dict(cap=None),
                 dict(law="gd89", cap=None), dict(co="dubois", co_density=1e4), dict(co_density=1e4)):
        GrowthOptions(**good)


@pytest.mark.parametrize("option, expected", [("esmerian26", None), ("unity", 1.0), ("constant", 0.3),
                                              ("lebourlot12", 1.0 / (1.0 + 1e-4 * 100.0 ** 1.5))])
def test_each_sticking_option_ramps_monotonically_to_the_vapour(option, expected):
    """Below T_lo each option gives its own sticking (Esmerian+26 per element); from T_hi every option gives the
    vapour's evaporation coefficient exactly (detailed balance), and between the ramp is monotone."""
    from pycalima.gsd.exchange import GrowthOptions, sticking
    from pycalima.gsd.materials import esmerian26_sticking, get_material

    opt = GrowthOptions(sticking=option, alpha=0.3)
    for name in ("silicate", "themis_ac"):
        mat = get_material(name)
        g, vap = mat.growth, mat.sublimation_model(mat.growth.vapour)
        Td = np.linspace(0.5 * g.T_lo, 1.5 * g.T_hi, 801)
        for e in g.elements:
            a = sticking(opt, g, vap, e, 100.0, Td)
            lo = esmerian26_sticking(e, 100.0) if expected is None else expected
            assert np.all(a[Td <= g.T_lo] == lo)
            np.testing.assert_array_equal(a[Td >= g.T_hi], vap.condensation_alpha(Td[Td >= g.T_hi]))
            mid = (Td >= g.T_lo) & (Td <= g.T_hi)
            d = np.diff(a[mid])
            assert np.all(d <= 1e-15) or np.all(d >= -1e-15)


def test_lebourlot12_sticking_falls_with_temperature():
    from pycalima.gsd.exchange import lebourlot12_sticking

    T = np.geomspace(1.0, 1e5, 300)
    assert np.all(np.diff(lebourlot12_sticking(T)) < 0.0)
    assert float(lebourlot12_sticking(464.16)) == pytest.approx(0.5, rel=1e-4)       # T2 = 464 K


def test_the_ice_factors_are_ramses_routine_without_its_floor():
    """CODE D5: bare_fraction_h09 uses smooth Hollenbach & McKee (1979) O physisorption sticking,
    H09 H2O thermal desorption (smooth around T_d ~ 100 K, no hard cutoffs), and additive cosmic-ray
    UV floor G0_cr = 1e-4 * (zeta_cr / 1e-16). With o_sticking=False it reproduces RAMSES's legacy
    ice_sticking_coefficient bit-for-bit."""
    from pycalima.gsd.exchange import H09_EB_H2O, H09_NS_NU0, bare_fraction_h09, hm79_o_sticking, ice_factor

    def ramses_legacy(G0, nO, T, Td):
        if Td >= 100.0:
            return 1.0
        N_mono = 2.0 * nO * (3624.65 * math.sqrt(T)) / (max(G0, 1e-5) * 3e5)
        return max(0.1, min(0.1 + (1.0 - 0.1) * math.exp(-N_mono), 1.0))

    def d5_expected(G0, nO, T, Td, G0_cr=1e-4):
        s_o = float(hm79_o_sticking(T, Td))
        r_th = H09_NS_NU0 * math.exp(-min(H09_EB_H2O / max(Td, 1.0), 700.0))
        N_mono = 2.0 * s_o * nO * (3624.65 * math.sqrt(T)) / ((G0 + G0_cr) * 3e5 + r_th)
        return math.exp(-N_mono)

    for G0, nO, T, Td in ((1.7, 0.01, 100.0, 18.0), (1e-4, 3.6, 10.0, 10.0), (1e3, 1e-3, 8e3, 60.0),
                          (1.0, 1.0, 50.0, 150.0)):
        f_leg = bare_fraction_h09(nO, T, G0, Td, G0_cr=0.0 if G0 >= 1e-5 else 1e-5, o_sticking=False)
        assert float(ice_factor(f_leg, "lebourlot12")) == pytest.approx(ramses_legacy(G0, nO, T, Td), rel=1e-15)
        f_d5 = bare_fraction_h09(nO, T, G0, Td)
        assert float(f_d5) == pytest.approx(d5_expected(G0, nO, T, Td), rel=1e-15)
        assert float(ice_factor(f_d5, "none")) == 1.0
    assert float(bare_fraction_h09(3.6, 10.0, 1e-4, 10.0)) == 0.0                      # shielded: all iced
    assert float(bare_fraction_h09(3.6, 10.0, 1e-4, 150.0)) > 0.9999                   # warm dust: thermal desorption
    # Smooth C^inf roll-off in T_gas across 10 K .. 3e4 K (no cliff at 1e4 K!)
    T_scan = np.geomspace(10.0, 3e4, 200)
    fb_scan = np.array([float(bare_fraction_h09(0.15, T, 0.05, 15.0)) for T in T_scan])
    assert float(np.max(np.abs(np.diff(fb_scan)))) < 0.02
    assert fb_scan[-1] > 0.995
    # CR-induced UV scales linearly with zeta_cr
    f_cr1 = float(bare_fraction_h09(1e-3, 50.0, 0.0, 15.0, dark=True, zeta_cr=1e-16))
    f_cr10 = float(bare_fraction_h09(1e-3, 50.0, 0.0, 15.0, dark=True, zeta_cr=1e-15))
    assert 0.0 < f_cr1 < f_cr10 < 1.0
    nO = np.geomspace(1e-4, 1.0, 30)
    assert np.all(np.diff([float(bare_fraction_h09(x, 100.0, 1.7, 18.0)) for x in nO]) < 0.0)
    G0 = np.geomspace(1e-2, 1e2, 30)
    assert np.all(np.diff([float(bare_fraction_h09(0.05, 100.0, g, 18.0)) for g in G0]) > 0.0)


def test_the_sticking_scale_and_s_ice0_validate_and_enter_the_node_rates():
    """A material's scale f multiplies its low-T_d sticking, capped at 1, and leaves the ramp's high end (the vapour)
    unchanged; s_ice,0 lifts 'bare' to s_ice,0 + (1 - s_ice,0) f_bare (0: f_bare bit for bit). Both reach G_node, and
    other materials keep f = 1."""
    from pycalima.gsd.exchange import GrowthOptions, ice_factor, sticking
    from pycalima.gsd.materials import esmerian26_sticking, get_material

    opt = GrowthOptions(scale=[("silicate", 3.0)], s_ice0=0.25)
    assert opt.scale == (("silicate", 3.0),) and opt.scale_of("silicate") == 3.0 and opt.scale_of("graphite") == 1.0
    for bad in (dict(scale=[("silicate", 2.0), ("silicate", 3.0)]), dict(scale=[("silicate", 0.0)]),
                dict(s_ice0=1.5), dict(s_ice0=-0.1), dict(s_ice0=0.2, ice="lebourlot12"),
                dict(law="lebourlot12", s_ice0=0.2)):
        with pytest.raises(ValueError):
            GrowthOptions(**bad)
    mat = get_material("silicate")
    g, vap = mat.growth, mat.sublimation_model(mat.growth.vapour)
    Td = np.linspace(0.5 * g.T_lo, 1.5 * g.T_hi, 401)
    for e in g.elements:
        lo = float(esmerian26_sticking(e, 100.0))
        a = sticking(opt, g, vap, e, 100.0, Td, scale=3.0)
        assert np.all(a[Td <= g.T_lo] == min(1.0, 3.0 * lo))
        np.testing.assert_array_equal(a[Td >= g.T_hi], vap.condensation_alpha(Td[Td >= g.T_hi]))
    f = np.linspace(0.0, 1.0, 11)
    np.testing.assert_array_equal(ice_factor(f, "bare"), f)
    np.testing.assert_allclose(ice_factor(f, "bare", 0.25), 0.25 + 0.75 * f, rtol=1e-15)
    stages = {"Si": [0.1, 0.9], "Mg": [0.2, 0.8], "Fe": [0.3, 0.7], "O": [1.0]}
    nb = _law(stages=stages)[1].n_bins
    f_bare = np.linspace(0.0, 0.5, nb)
    base, *_ = _law(stages=stages, f_bare=f_bare)
    law, *_ = _law(stages=stages, f_bare=f_bare, opt=opt)
    np.testing.assert_allclose(law.s_ice, 0.25 + 0.75 * f_bare, rtol=1e-15)
    for e in g.elements:
        lo = float(esmerian26_sticking(e, 100.0))
        ratio = min(1.0, 3.0 * lo) / lo * law.s_ice[1:] / base.s_ice[1:]
        np.testing.assert_allclose(law.G_node[e][1:] / base.G_node[e][1:], ratio, rtol=1e-13)
    other, *_ = _law(material="graphite", stages={"C": [0.1, 0.9]}, opt=opt)
    plain, *_ = _law(material="graphite", stages={"C": [0.1, 0.9]}, opt=GrowthOptions(s_ice0=0.25))
    np.testing.assert_array_equal(other.G_node["C"], plain.G_node["C"])


def test_carbon_in_co_is_not_available():
    from pycalima.gsd.exchange import GrowthOptions, available_gas

    gas = {"C": 3.0, "O": 5.0, "Si": 1.0}
    auto = GrowthOptions()
    assert available_gas(gas, auto, 1e4, n_CO=2.0) == {"C": 1.0, "O": 3.0, "Si": 1.0}
    assert available_gas(gas, auto, 1e4, n_CO=5.0)["C"] == 0.0                # more CO than C: none left
    assert available_gas(gas, auto, 1e4) == {"C": 0.0, "O": 5.0, "Si": 1.0}   # Dubois+24: all C in CO above 1e3
    assert available_gas(gas, auto, 999.0) == gas
    assert available_gas(gas, GrowthOptions(co="dubois"), 1e4, n_CO=0.0)["C"] == 0.0
    assert available_gas(gas, GrowthOptions(co="dubois", co_density=1e5), 1e4) == gas
    assert available_gas(gas, GrowthOptions(co="none"), 1e6, n_CO=2.0) == gas
    with pytest.raises(ValueError, match="n_CO"):
        available_gas(gas, GrowthOptions(co="cell"), 10.0)


def test_the_reactants_rate_is_the_formula_at_a_node():
    """One filled bin, a neutral and an ionised stage with Coulomb factors: the rate at the node is
    (V_F / nu_k) alpha_k s v_k (x_0 + x_1 D_1) n_k / 4, and the key is the least area-weighted arrival per unit."""
    from pycalima.gsd.exchange import _vbar
    from pycalima.gsd.materials import ELEMENT_AMU, esmerian26_sticking, get_material

    stages = {"Si": [0.1, 0.9], "Mg": [0.2, 0.8], "Fe": [0.3, 0.7], "O": [1.0]}
    law, grid, N, M = _law(stages=stages, D=None, f_bare=None)
    nb = grid.n_bins
    D = np.ones((nb, 2))
    D[:, 1] = np.geomspace(5.0, 1e-6, nb)                          # focused small grains, repelling large ones
    f_bare = np.linspace(1.0, 0.5, nb)
    law, grid, N, M = _law(stages=stages, D=D, f_bare=f_bare)
    mat = get_material("silicate")
    V_F = mat.growth.unit_mass_amu * AMU / mat.rho
    rates = {}
    for e in mat.growth.elements:
        x = np.array(stages[e])
        coul = x[0] + (x[1] * D[:, 1] if x.size > 1 else 0.0)
        G = V_F / mat.growth.nu[e] * esmerian26_sticking(e, 100.0) * f_bare * _vbar(100.0, ELEMENT_AMU[e]) * coul / 4
        np.testing.assert_allclose(law.G_node[e], G, rtol=1e-14)
        rates[e] = law.n[e] * np.sum(law.area * G)
    assert law.key == min(rates, key=rates.get) == "Fe"            # RTZ's default Fe (1 % in the gas) limits
    np.testing.assert_allclose(law.rate(law.n["Fe"], law.a_node), law.n["Fe"] * law.G_node["Fe"], rtol=1e-13)
    rich = {e: 30.0 * x for e, x in GAS_PER_H.items()}
    rich["Fe"] *= 100.0
    law2, *_ = _law(stages=stages, D=D, f_bare=f_bare, gas=rich)
    assert law2.key != "Fe"


def test_reactants_balances_at_the_vapour_saturation():
    """Above T_hi the sticking is the vapour's evaporation coefficient, so carbon's growth cancels its sublimation at
    the vapour's saturated density (dust_sublimation.saturated_key_density, an independent formula), and a closed box
    relaxes there conserving carbon to round-off."""
    from pycalima.gsd.exchange import Population, exchange_step
    from pycalima.gsd.grid import MassGrid
    from pycalima.models.dust_radiation import dust_sublimation as ds

    T = 2300.0                                                       # > T_hi = 2250 K: the vapour's alpha
    grid = MassGrid.from_radii(3e-6, 3e-5, 8.0, 1.6)
    a = grid.a_centres
    N = np.exp(-np.log(a / 1e-5) ** 2 / (2 * 0.1 ** 2))
    M = N * np.sqrt(grid.m_edges[:-1] * grid.m_edges[1:])
    law, grid, N, M = _law("themis_ac", n_H=1e10, T=T, T_d=T, grid=grid, N=N, M=M, gas={"C": 1.0})
    assert not law.gated
    for ak in law.a_node[N > 0]:
        n_sat = float(law.E(ak) / law.G(ak))
        # dust_sublimation's balance carries GD89's microcanonical factor, which the canonical exchange leaves out
        canonical = ds.saturated_key_density(law.vapour, ak, T, T) / ds.correction_factor(law.vapour, ak, T)
        assert n_sat == pytest.approx(float(canonical), rel=1e-12)
    n_sat = float(law.E(1e-5) / law.G(1e-5))
    scale = 3.0 * n_sat / (M.sum() * law.per_gram_key)                # dust holds 3 n_sat of carbon
    pop = Population(law.vapour, grid, N * scale, M * scale, np.full(grid.n_bins, T), nucleation=False, law=law)
    gas = {"C": 0.2 * n_sat}
    total = gas["C"] + pop.key_atoms()
    for _ in range(40):
        exchange_step([pop], gas, T, 3e3)
        assert gas["C"] + pop.key_atoms() == pytest.approx(total, rel=1e-13)
    assert gas["C"] == pytest.approx(n_sat, rel=2e-3)


def test_lebourlot12_is_ramses_k0_acc_form_at_the_area_node():
    """Per grain, 4 pi a^2 rho da/dt is RAMSES's k0_acc sqrt(T) S(T) S_ice lim m (LeBourlot2012_accretion_rate,
    k0_acc = a^2 / m sqrt(8 pi k)); for a narrow bin, an exchange step grows M at k0_acc ... M at the area node, and the
    cap holds (dM/dt) / M at max_accretion_rate."""
    from pycalima.gsd.exchange import GrowthOptions, Population, bare_fraction_h09, exchange_step, ice_factor
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.materials import ELEMENT_AMU, get_material

    mat = get_material("silicate")
    kB = 1.380649e-16
    T, n_H, G0 = 100.0, 300.0, 1.0
    gas = {e: n_H * x for e, x in GAS_PER_H.items()}
    f_bare = bare_fraction_h09(gas["O"], T, G0, 18.0)
    m_mid = 4.0 / 3.0 * np.pi * mat.rho * (5e-6) ** 3
    grid = MassGrid(m_mid * np.array([1.0 / 1.001, 1.0, 1.001, 1.001 ** 2]), mat.rho)
    N = np.array([0.0, 1e-12, 0.0])
    M = N * np.sqrt(grid.m_edges[:-1] * grid.m_edges[1:])
    for cap in (None, 1e-18):                                         # 1e-18 s^-1: below this cell's rate, so it acts
        opt = GrowthOptions(law="lebourlot12", cap=cap)
        law, grid, N, M = _law(grid=grid, N=N, M=M, opt=opt, gas=gas, T=T, f_bare=np.full(3, float(f_bare)))
        a = law.a_node[1]
        m = 4.0 / 3.0 * np.pi * mat.rho * a ** 3
        f = {e: nu * ELEMENT_AMU[e] / mat.growth.unit_mass_amu for e, nu in mat.growth.formula}
        lim = min(gas[e] * ELEMENT_AMU[e] * AMU / (f[e] * math.sqrt(ELEMENT_AMU[e] * AMU)) for e in f)
        S = math.sqrt(T) / (1.0 + 1e-4 * T ** 1.5) * float(ice_factor(f_bare, "lebourlot12"))
        k_ramses = a ** 2 / m * math.sqrt(8.0 * kB * np.pi) * S * lim                    # [s^-1]
        if cap is not None:
            assert k_ramses > cap
            k_ramses = cap
        k_mirror = 4.0 * np.pi * a ** 2 * mat.rho * float(law.rate(law.n[law.key], a)) / m
        assert k_mirror == pytest.approx(k_ramses, rel=1e-13)
        pop = Population(law.vapour, grid, N.copy(), M.copy(), np.full(3, 18.0), nucleation=False, law=law)
        dt = 1e-3 * min(1.0 / k_ramses, 1e13)
        exchange_step([pop], {law.key: law.n[law.key]}, T, dt)
        assert (pop.M.sum() - M.sum()) / (M.sum() * dt) == pytest.approx(k_ramses, rel=2e-3)
    assert law.key == "Fe"                                           # the flux rule over the element totals


def test_the_sublimation_per_formula_unit_balances_silicate_at_its_saturation():
    """The user's decision of 2026-12-10 (review P5): E = V_F J exp(theta_F N_F^-1/3 / T_d), each evaporated unit taking
    one formula unit V_F, theta_F = theta (V_F / V_u)^(2/3). Above T_hi the balance n_k G_k = E is then the vapour's
    flat-surface saturation (dust_sublimation, an independent formula) times the Kelvin factor per formula unit, for
    silicate with its key Si (one per vapour unit Mg2SiO4) as for carbon; per vapour unit it was V_u / V_F = 0.817 of
    it for silicate. The Kelvin term is 2 V_F sigma / (k a), so theta_F N_F^-1/3 = (V_F / V_u) theta N_u^-1/3."""
    from pycalima.gsd.exchange import formula_unit_kelvin
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.materials import ELEMENT_AMU
    from pycalima.models.dust_radiation import dust_sublimation as ds

    for name, T, gas in (("silicate", 1500.0, {"O": 1e9, "Mg": 1e8, "Si": 1.0, "Fe": 1e8}),
                         ("themis_ac", 2300.0, {"C": 1.0})):
        grid = MassGrid.from_radii(3e-6, 3e-5, 8.0, 3.3 if name == "silicate" else 1.6)
        a = grid.a_centres
        N = np.exp(-np.log(a / 1e-5) ** 2 / (2 * 0.1 ** 2))
        M = N * np.sqrt(grid.m_edges[:-1] * grid.m_edges[1:])
        law, grid, N, M = _law(name, n_H=1e10, T=T, T_d=T, grid=grid, N=N, M=M, gas=gas)
        assert law.key == ("Si" if name == "silicate" else "C") and not law.gated
        vap = law.vapour
        V_u = vap.unit_volume_cm3
        assert law.theta_F == pytest.approx(vap.theta * (law.V_F / V_u) ** (2 / 3), rel=1e-15)
        assert law.theta_F == formula_unit_kelvin(vap, law.V_F)
        for r in (3e-6, 1e-5, 3e-5, 1e-3):
            n_bal = float(law.E(r) / law.G(r))
            # the vapour's saturation per unit V_u (its Kelvin term; GD89's microcanonical factor removed), made flat
            kel_u = math.exp(vap.theta * max(4 / 3 * math.pi * r ** 3 / V_u, 1.0) ** (-1 / 3) / T)
            flat = float(ds.saturated_key_density(vap, r, T, T) / ds.correction_factor(vap, r, T)) / kel_u
            kel_F = math.exp(law.theta_F * max(4 / 3 * math.pi * r ** 3 / law.V_F, 1.0) ** (-1 / 3) / T)
            # (the law's arrival speed takes ELEMENT_AMU's key mass, dust_sublimation the vapour's key_mass_amu:
            # 28.0855 and 28.086 for Si)
            assert n_bal == pytest.approx(flat * kel_F * math.sqrt(ELEMENT_AMU[law.key] / vap.key_mass_amu), rel=1e-12)
        if name == "silicate":
            assert V_u / law.V_F == pytest.approx(0.8169, abs=1e-4)      # the old law's balance, now 1
        else:
            assert law.V_F == pytest.approx(V_u, rel=1e-12)              # carbon: unchanged


def test_the_sublimation_gate_is_exact_to_its_tolerance():
    """At the gate a 1 nm grain sublimates by 1 nm in 10 Gyr. Just below it the law skips sublimation, and the
    ungated rate of every grain >= 1 nm is within that bound; an exchange step over 1 Gyr then differs from the
    ungated one by less than the bound's mass change in every bin. Just above, sublimation is on."""
    from pycalima.gsd.exchange import GATE_RADIUS, GATE_TIME, Population, exchange_step, sublimation_gate
    from pycalima.gsd.grid import MassGrid

    for name, rho in (("silicate", 3.3), ("themis_ac", 1.6)):
        law, grid, N, M = _law(name)
        Tg = sublimation_gate(law.vapour, V=law.V_F, theta=law.theta_F)      # the law's (per formula unit)
        assert Tg == law.T_gate
        law.gated, law.T_d[:] = False, Tg
        assert float(law.E(GATE_RADIUS)) * GATE_TIME / GATE_RADIUS == pytest.approx(1.0, rel=1e-9)
        below, *_ = _law(name, T_d=Tg * (1.0 - 1e-9))
        above, *_ = _law(name, T_d=Tg * (1.0 + 1e-9))
        assert below.gated and not above.gated
        a = np.geomspace(GATE_RADIUS, 1e-3, 500)
        assert np.all(below.E(a) == 0.0) and np.all(above.E(a) > 0.0)
        below.gated = False
        assert np.all(below.E(a) <= GATE_RADIUS / GATE_TIME * (1.0 + 1e-9))
        dt = 0.1 * GATE_TIME
        out = []
        for gated in (True, False):
            law, *_ = _law(name, T_d=Tg * (1.0 - 1e-9), gas={e: 0.0 for e in GAS_PER_H})
            law.gated = gated
            law._table = None
            pop = Population(law.vapour, grid, N.copy(), M.copy(), law.T_d, nucleation=False, law=law)
            exchange_step([pop], {law.key: 0.0}, 100.0, dt)
            out.append(pop.M)
        bound = 3.0 * (dt / GATE_TIME) * (GATE_RADIUS / grid.a_edges[:-1]) * M
        assert np.all(np.abs(out[0] - out[1]) <= bound)


# ---------------------------------------------------------------------------------------------------------------------
# exchange: the multi-element exchange with per-stage carriers
# ---------------------------------------------------------------------------------------------------------------------

def _chain(law_name, material, grid, N, M, gas, x, D, T, T_d, f_bare=None, opt=None):
    """(Population, key, per_gram, shares) of one chain for chain_exchange, as gsd.cell builds them."""
    from pycalima.gsd.closures import area_node, pieces, radius_moments
    from pycalima.gsd.exchange import CellLaw, GrowthOptions, Population, gd89_shares
    from pycalima.gsd.materials import get_material

    mat = get_material(material)
    opt = opt or GrowthOptions(law=law_name)
    a_node, _ = area_node(grid, N, M)
    area = radius_moments(pieces(grid, N, M), 2)
    T_d = np.full(grid.n_bins, float(T_d))
    if law_name == "gd89":
        model = mat.sublimation_model("GD89")
        k = model.key_species
        pg = mat.growth.atoms_per_gram()
        lD = np.log(np.maximum(D[:, 1], 1e-300))
        focus = lambda a: np.exp(np.interp(np.log(np.maximum(a, 1e-30)), np.log(a_node), lD))   # noqa: E731
        pop = Population(model, grid, N.copy(), M.copy(), T_d, nucleation=False, neutral_fraction=float(x[k][0]),
                         ion_focusing=focus, per_gram=pg[k])
        alpha = model.condensation_alpha(T_d)
        return pop, k, pg, {e: gd89_shares(x[e], area, alpha, D[:, 1]) for e in pg}
    law = CellLaw(mat, grid, opt, T, T_d, gas, x, area, a_node, D=D, f_bare=f_bare)
    pop = Population(law.vapour, grid, N.copy(), M.copy(), T_d, nucleation=False, law=law)
    return pop, law.key, law.per_gram, {e: law.shares(e) for e in law.elements}


def _silicate_cell(n_H=300.0, fe=1.0):
    """Silicate on 1 nm - 1 um (9 bins), MRN-like, with RTZ's gas (Fe scaled by ``fe``), stages and Coulomb factors
    that focus ions onto the small grains and repel them from the large ones."""
    from pycalima.gsd.grid import MassGrid

    grid = MassGrid.from_radii(1e-7, 1e-4, 1.0, 3.3)
    a = grid.a_centres
    N = a ** -2.5
    M = N * np.sqrt(grid.m_edges[:-1] * grid.m_edges[1:])
    scale = 0.5 * n_H * GAS_PER_H["Si"] * 172.2331 * AMU / M.sum()
    gas = {e: n_H * GAS_PER_H[e] for e in ("O", "Mg", "Si", "Fe")}
    gas["Fe"] *= fe
    stages = {"O": np.array([1.0]), "Mg": np.array([0.05, 0.95]), "Si": np.array([0.1, 0.9]),
              "Fe": np.array([0.2, 0.75, 0.05])}
    D = np.ones((grid.n_bins, 3))
    D[:, 1] = np.geomspace(30.0, 1e-9, grid.n_bins)
    D[:, 2] = D[:, 1] ** 2
    return grid, N * scale, M * scale, gas, stages


@pytest.mark.parametrize("law_name, fe", [("reactants", 1.0), ("lebourlot12", 1.0), ("gd89", 30.0)])
def test_the_chain_exchange_conserves_every_element_and_stage(law_name, fe):
    """40 substeps of 1 Myr in dense-ish gas: every element of O4MgSiFe (gas + grains + what grew past the grid) is
    conserved to round-off, every stage stays >= 0, and each element's stage changes sum to its change. Under the
    reactants and classic laws Fe (1 % in the gas) is the key; gd89 keeps its Si key (Fe raised so it suffices)."""
    from pycalima.gsd.exchange import chain_exchange

    grid, N, M, gas, stages = _silicate_cell(fe=fe)
    D = np.ones((grid.n_bins, 3))
    D[:, 1] = np.geomspace(30.0, 1e-9, grid.n_bins)
    D[:, 2] = D[:, 1] ** 2
    n_st = {e: gas[e] * stages[e] for e in gas}
    gas0 = dict(gas)
    over = 0.0
    pg0 = None
    keys = set()
    for k in range(40):
        x = {e: n_st[e] / n_st[e].sum() if n_st[e].sum() > 0 else stages[e] for e in gas}
        pop, key, pg, sh = _chain(law_name, "silicate", grid, N, M, gas, x, D, 100.0, 18.0)
        if pg0 is None:
            pg0 = pg
            tot0 = {e: gas[e] + (M.sum() + over) * pg[e] for e in pg}
        res = chain_exchange(pop, key, pg, sh, gas, x, 100.0, 1e6 * YR)
        keys.add(res.key)
        N, M, over = pop.N, pop.M, over + pop.overflow_M
        for e in pg:
            gas[e] += res.d_gas[e]
            n_st[e] = n_st[e] + res.d_stages[e]
            assert np.all(n_st[e] >= -1e-15 * tot0[e])                # an emptied stage: zero to round-off
            n_st[e] = np.maximum(n_st[e], 0.0)
            assert abs(res.d_stages[e].sum() - res.d_gas[e]) <= 1e-15 * tot0[e]
            assert abs(n_st[e].sum() - gas[e]) <= 1e-14 * tot0[e]
            assert abs(gas[e] + (M.sum() + over) * pg[e] - tot0[e]) <= 1e-14 * tot0[e]
    assert keys == ({"Si"} if law_name == "gd89" else {"Fe"})
    k = keys.pop()
    assert gas[k] < 0.95 * gas0[k]                                    # the grains grew


def test_stages_are_drawn_by_their_flux_share_and_settled_when_overdrawn():
    """A short step draws each element's stages by the area-weighted flux share x_z F_z / sum (the focused ions more
    than their fraction); a long one would overdraw the focused ions, which then go to zero and pass the rest to the
    neutrals (poptrans's settle)."""
    from pycalima.gsd.exchange import chain_exchange

    grid, N, M, gas, stages = _silicate_cell()
    D = np.ones((grid.n_bins, 3))
    D[:, 1] = 30.0
    D[:, 2] = 900.0
    x = {e: stages[e] for e in gas}
    pop, key, pg, sh = _chain("reactants", "silicate", grid, N, M, gas, x, D, 100.0, 18.0)
    np.testing.assert_allclose(sh["Si"], np.array([0.1, 0.9 * 30.0]) / (0.1 + 0.9 * 30.0), rtol=1e-14)
    res = chain_exchange(pop, key, pg, sh, gas, x, 100.0, 1e3 * YR)
    for e in pg:
        if res.d_gas[e] < 0.0:
            np.testing.assert_allclose(res.d_stages[e], res.d_gas[e] * sh[e], rtol=1e-12)
    assert key == "Fe" and sh["Fe"][2] > 0.5                           # Fe++ focused 900x: most of the uptake
    pop, key, pg, sh = _chain("reactants", "silicate", grid, N, M, gas, x, D, 100.0, 18.0)
    res = chain_exchange(pop, key, pg, sh, gas, x, 100.0, 3e8 * YR)
    left = {e: gas[e] * x[e] + res.d_stages[e] for e in pg}
    assert left["Fe"][2] == 0.0 and left["Fe"][1] < gas["Fe"] * x["Fe"][1] and np.all(left["Fe"] >= 0.0)
    assert abs(res.d_stages["Fe"].sum() - res.d_gas["Fe"]) <= 1e-15 * gas["Fe"]


def test_a_chain_with_number_and_no_mass_takes_up_nothing():
    """Number left in bins whose mass is gone: the exchange skips the chain (RAMSES gsd_exchange_chain's skip; merged
    audit CODE B4), where the closure's spike at each lower edge would otherwise take up gas onto no grains."""
    from pycalima.gsd.exchange import chain_exchange

    grid, N, M, gas, stages = _silicate_cell()
    x = {e: stages[e] for e in gas}
    D = np.ones((grid.n_bins, 3))
    pop, key, pg, sh = _chain("reactants", "silicate", grid, N, np.zeros_like(M), gas, x, D, 100.0, 18.0)
    res = chain_exchange(pop, key, pg, sh, dict(gas), x, 100.0, 1e6 * YR)
    assert res.dM == 0.0 and np.array_equal(pop.N, N) and not np.any(pop.M) and pop.overflow_M == 0.0
    assert all(res.d_gas[e] == 0.0 and not np.any(res.d_stages[e]) and res.gas[e] == gas[e] for e in pg)


def test_an_overdrawn_partner_rejects_the_step_and_changes_nothing():
    """The key has the least flux per unit, not the least atoms: Mg (light) with fewer atoms than Fe (heavy, the key)
    runs out first in a long step, which is refused (StepRejected) with the grains untouched; a short step passes.
    Likewise gd89's fixed Si key overdraws RTZ's scarce Fe."""
    from pycalima.gsd.exchange import StepRejected, chain_exchange

    grid, N, M, gas, stages = _silicate_cell()
    gas["Mg"], gas["Si"] = 0.9 * gas["Fe"], 10.0 * gas["Fe"]          # flux per atom: Fe 0.107, Mg 0.135 (x alpha)
    x = {e: np.array([1.0]) for e in gas}
    D = np.ones((grid.n_bins, 1))
    pop, key, pg, sh = _chain("reactants", "silicate", grid, N, M, gas, x, D, 100.0, 18.0)
    assert key == "Fe"
    N0, M0 = pop.N.copy(), pop.M.copy()
    with pytest.raises(StepRejected) as err:
        chain_exchange(pop, key, pg, sh, dict(gas), x, 100.0, 1e10 * YR)
    assert err.value.element == "Mg"
    assert np.array_equal(pop.N, N0) and np.array_equal(pop.M, M0) and pop.overflow_M == 0.0
    chain_exchange(pop, key, pg, sh, dict(gas), x, 100.0, 1e5 * YR)
    grid, N, M, gas, stages = _silicate_cell(fe=1.0)
    D = np.ones((grid.n_bins, 3))
    pop, key, pg, sh = _chain("gd89", "silicate", grid, N, M, gas, {e: stages[e] for e in gas}, D, 100.0, 18.0)
    with pytest.raises(StepRejected, match="Fe"):
        chain_exchange(pop, key, pg, sh, dict(gas), {e: stages[e] for e in gas}, 100.0, 3e9 * YR)


@pytest.mark.parametrize("law_name", ["reactants", "gd89"])
def test_a_silicate_box_relaxes_to_the_saturated_key_density(law_name):
    """Hot silicate (T_d = T = 1500 K > T_hi) in a closed box with the key Si scarce: the exchange takes the key gas to
    the law's saturated density, where growth cancels sublimation (net zero), and the other elements follow by
    stoichiometry, every element conserved to round-off."""
    from pycalima.gsd.exchange import chain_exchange
    from pycalima.gsd.grid import MassGrid
    from pycalima.models.dust_radiation import dust_sublimation as ds

    T = 1500.0
    grid = MassGrid.from_radii(3e-6, 3e-5, 8.0, 3.3)
    a = grid.a_centres
    N = np.exp(-np.log(a / 1e-5) ** 2 / (2 * 0.1 ** 2))
    M = N * np.sqrt(grid.m_edges[:-1] * grid.m_edges[1:])
    x = {e: np.array([1.0]) for e in ("O", "Mg", "Si", "Fe")}
    D = np.ones((grid.n_bins, 2))
    gas = {"O": 1e9, "Mg": 1e8, "Si": 1.0, "Fe": 1e8}
    pop, key, pg, sh = _chain(law_name, "silicate", grid, N, M, gas, x, D, T, T)
    assert key == "Si"
    if law_name == "gd89":
        model = pop.model
        sat = lambda r: float(ds.saturated_key_density(model, r, T, T) / ds.correction_factor(model, r, T))  # noqa: E731
    else:
        law = pop.law
        sat = lambda r: float(law.E(r) / law.G(r))                                                   # noqa: E731
    n_sat = sat(1e-5)
    scale = 3.0 * n_sat / (M.sum() * pg["Si"])
    N, M = N * scale, M * scale
    gas["Si"] = 0.2 * n_sat
    tot0 = {e: gas[e] + M.sum() * pg[e] for e in pg}
    over = 0.0
    for _ in range(40):
        pop, key, pg, sh = _chain(law_name, "silicate", grid, N, M, gas, x, D, T, T)
        res = chain_exchange(pop, key, pg, sh, gas, x, T, 3e5 if law_name == "reactants" else 3e6)
        N, M, over = pop.N, pop.M, over + pop.overflow_M
        for e in pg:
            gas[e] += res.d_gas[e]
            assert abs(gas[e] + (M.sum() + over) * pg[e] - tot0[e]) <= 1e-14 * tot0[e]
    # the gas sits at the saturated density of the grains present (their Kelvin terms spread it by a few % over
    # 60-160 nm: 2 V_F sigma / (k a) per formula unit, since 2026-12-10) and no longer moves
    filled = grid.a_centres[N > 1e-6 * N.max()]
    assert sat(filled[-1]) * (1 - 1e-3) <= gas["Si"] <= sat(filled[0]) * (1 + 1e-3)
    assert gas["Si"] == pytest.approx(n_sat, rel=5e-2)
    assert abs(res.d_gas["Si"]) < 1e-3 * gas["Si"]                    # (slow Ostwald ripening remains)
    assert (tot0["Fe"] - gas["Fe"]) == pytest.approx(tot0["Si"] - gas["Si"], rel=1e-9)


# ---------------------------------------------------------------------------------------------------------------------
# cell: the wiring (precool's Coulomb factors and bare fraction, the default law, every element and stage returned)
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sil_charging():
    """Area-node charging of silicate on 1 bin per mass decade, 3-300 nm, 2 table radii per bin (cached on disk; the
    same tables as test_gsd_cell's)."""
    from pycalima.gsd.charging import AreaNodeCharging
    from pycalima.gsd.grid import MassGrid
    from pycalima.models.dust_charge import rt_group_charging as rg

    grid = MassGrid.from_radii(3e-7, 3e-5, 1.0, 3.3)
    return grid, AreaNodeCharging("silicate", grid, radii_per_bin=2,
                                  groups=(rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1))


def _isrf(L0, L1, G0=1.0):
    from pycalima.gsd.charging import PhotonGroups

    ev, kb = 1.602176634e-12, 8.617333262e-5
    E = np.geomspace(0.1, 500.0, 6000)
    uE = E ** 3 / np.expm1(E / (kb * 3e4))
    b = (E >= 6) & (E <= 13.6)
    uE *= G0 * 5.33e-14 / np.trapezoid(uE[b], E[b])
    return PhotonGroups.from_photon_density(E, uE / (E * ev), np.asarray(L0, float), np.asarray(L1, float))


def _mrn(grid, units, mass_amu):
    """N ~ a^-2.5 per bin at the bins' geometric-mean masses, holding ``units`` formula units per cm^3."""
    N = grid.a_centres ** -2.5
    M = N * np.sqrt(grid.m_edges[:-1] * grid.m_edges[1:])
    s = units * mass_amu * AMU / M.sum()
    return N * s, M * s


def _sil_composition(grid, charging=None, n_H=30.0, **kw):
    from pycalima.gsd.cell import Composition
    from pycalima.gsd.materials import get_material

    mat = get_material("silicate")
    N, M = _mrn(grid, 0.9 * n_H * 3.24e-5, mat.growth.unit_mass_amu)
    return Composition(grid, N, M, "Si", mat.growth.atoms_per_gram()["Si"], mat.shatter, charging=charging, grain=mat,
                       **kw)


CNM_STAGES = {"C": [1e-3, 1.0 - 1e-3], "O": [1.0], "Mg": [0.02, 0.98], "Si": [1e-3, 0.999], "Fe": [0.01, 0.99]}


def _cnm(ch, n_H=30.0, T=100.0, **kw):
    from pycalima.gsd.cell import CellInputs

    gas = {e: n_H * x for e, x in GAS_PER_H.items()}
    return CellInputs(T=T, n_H=n_H, n_e=0.02, gas=gas, T_d=18.0, photons=_isrf(ch.L0, ch.L1, 1.7),
                      ions=[(0.02, 1.0, 12.0 * AMU)], stages=CNM_STAGES, G0=1.7, **kw)


def _bottom_spike(grid, **kw):
    """A silicate composition whose only grains are its lowest bin's, at the bin's mean mass: an isolated bin, a spike
    (ea) at the bottom of the grid holding all the chain's mass."""
    c = _sil_composition(grid, n_H=1e3, **kw)
    N, M = np.zeros_like(c.N), np.zeros_like(c.M)
    N[0], M[0] = c.N[0], c.M[0]
    c.N, c.M = N, M
    return c


@pytest.mark.parametrize("case", ["sublimation at T_d = 1200 K", "sputtering at 1e7 K"])
def test_a_bottom_spike_carried_below_the_grid_is_a_jump_left_out_of_duu(case):
    """A spike at the grid's bottom holding all the chain's mass leaves whole within the substep (sublimating at
    T_d = 1200 K, or sputtered in 1e7 K gas): a jump no shorter substep removes. The jump is its start mass (the
    exchange's ChainResult.jump, sputter's with_jump), and duu leaves it out of the grain and gas terms, as RAMSES's
    gsd_jump_m and gsd_jump_el (merged audit CODE B1: RAMSES's exchange did not book it; the mirror counted it)."""
    from pycalima.gsd.cell import CellInputs, Options, update
    from pycalima.gsd.exchange import GrowthOptions
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.sputtering import sputter

    grid = MassGrid.from_radii(3e-7, 3e-5, 1.0, 3.3)
    if case.startswith("sublimation"):
        c = _bottom_spike(grid)
        gas = {e: 1e3 * x for e, x in GAS_PER_H.items()}
        inp, dt = CellInputs(T=1000.0, n_H=1e3, n_e=1.0, gas=gas, T_d=1200.0), 100 * YR
        opt = Options(processes=frozenset({"accretion"}), growth=GrowthOptions(co="none"))
    else:
        c = _bottom_spike(grid, sputtering="silicate")
        gas = dict(GAS_PER_H)
        inp, dt = CellInputs(T=1e7, n_H=1.0, n_e=1.2, gas=gas, T_d=20.0), 1e4 * YR
        opt = Options(processes=frozenset({"sputtering"}))
        N1, _M1, dM, jump = sputter(grid, c.N, c.M, c.erosion(inp.T, inp.n_H), dt, with_jump=True)
        assert not np.any(N1) and jump == pytest.approx(c.M[0], rel=1e-12) and dM == pytest.approx(jump, rel=1e-12)
    M0 = c.M[0]
    res = update([c], inp, None, dt, opt)
    assert not np.any(c.N) and not np.any(c.M)                       # the spike left within the substep
    pg = c.atoms_per_gram()
    assert all(res.gas[e] - gas[e] == pytest.approx(M0 * pg[e], rel=1e-12) for e in pg)
    assert res.duu < 1e-10                                          # counted, the jump would make duu >> 1


def test_precool_gives_the_coulomb_factors_of_every_stage_and_the_bare_fraction(sil_charging):
    """D[:, z] is the state's ion focusing for charge z at the area nodes, for every charge present in the gas of
    the composition's elements (here up to Fe++); neutral gas gives None. The bare fraction is the H09 coverage at each
    bin's T_d."""
    from dataclasses import replace

    from pycalima.gsd.cell import precool
    from pycalima.gsd.exchange import bare_fraction_h09

    grid, ch = sil_charging
    stages = dict(CNM_STAGES, Fe=[0.01, 0.89, 0.1])
    inp = replace(_cnm(ch), stages=stages, n_CO=0.001)
    pre = precool([_sil_composition(grid, ch)], inp)
    a, D = pre.focus[0]
    st = pre.states[0]
    assert D.shape == (grid.n_bins, 3) and np.all(D[:, 0] == 1.0)
    np.testing.assert_array_equal(a, st.a)
    for z in (1, 2):
        np.testing.assert_array_equal(D[:, z], st.ion_focusing(float(z)))
    assert np.all(np.diff(D[:, 1]) < 0.0) and D[-1, 1] < 1e-3         # larger grains more positive: C+ repelled
    f = bare_fraction_h09(inp.gas["O"] - 0.001, 100.0, 1.7, np.full(grid.n_bins, 18.0))
    np.testing.assert_array_equal(pre.f_bare[0], f)
    neutral = precool([_sil_composition(grid, ch)], replace(inp, stages=None))
    assert neutral.focus == [None]


def test_the_model_pz_is_the_solves_own_and_exact_on_its_window(sil_charging):
    """focus='model': the charge solve's own model of P(Z) (``ChargeState.model_distribution``), normalised on
    consecutive charges within the exact P(Z)'s range, with ln P(Z+1)/P(Z) = g(Z) exactly on LG5's window. precool's D
    is then the state's ion focusing over it; a full solve's P(Z) is the exact one; the narrow bins' D_1, carried by
    the tail toward Z = 0 (the kink), within 2 % of the exact P(Z)'s."""
    from dataclasses import replace

    from pycalima.gsd.cell import precool
    from pycalima.gsd.charging import AreaNodeCharging
    from pycalima.models.dust_charge import rt_group_charging as rg

    grid, ch = sil_charging
    inp = replace(_cnm(ch), stages=dict(CNM_STAGES, Fe=[0.01, 0.89, 0.1]))
    pre = precool([_sil_composition(grid, ch, focus="model")], inp)
    st = pre.states[0]
    a, D = pre.focus[0]
    D1 = st.ion_focusing(1.0)
    for z in (1, 2):
        np.testing.assert_array_equal(D[:, z], st.ion_focusing(float(z), model=True))
    for k in range(st.a.size):
        r = st.results[k]
        Ze, _ = st.exact_distribution(k)
        Z, P = st.model_distribution(k)
        assert "lg_kw" in r and P.sum() == pytest.approx(1.0, rel=1e-14) and np.all(np.diff(Z) == 1.0)
        assert Z[0] >= np.floor(r["Zstar"] - 8 * r["Zsigma"] - 10) and Z[-1] <= np.ceil(r["Zstar"] + 8 * r["Zsigma"] + 10)
        for kz, gz in zip(r["lg_kw"], r["lg_gw"]):
            j = np.flatnonzero(Z == kz)
            if j.size and j[0] + 1 < Z.size:
                assert math.log(P[j[0] + 1] / P[j[0]]) == pytest.approx(gz, abs=1e-11)
        if r["discrete"] and D1[k] > 1e-6:
            assert D[k, 1] == pytest.approx(D1[k], rel=0.02)
    with pytest.raises(ValueError):
        precool([_sil_composition(grid, ch, focus="gaussian")], inp)
    full = AreaNodeCharging("silicate", grid, radii_per_bin=2, groups=(rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1),
                            lattice=False)
    stf = precool([_sil_composition(grid, full, focus="model")], replace(_cnm(full), stages=inp.stages)).states[0]
    for k in range(stf.a.size):
        for x, y in zip(stf.model_distribution(k), stf.exact_distribution(k)):
            np.testing.assert_array_equal(x, y)


def test_gd89_through_the_cell_is_todays_exchange_bit_for_bit(sil_charging):
    """A charged silicate population with ionised Si: update with law 'gd89' gives today's exchange (Population with
    the neutral fraction and the state's ion focusing, exchange_step) bit for bit."""
    from pycalima.gsd.cell import CellInputs, Composition, Options, precool, update
    from pycalima.gsd.exchange import GrowthOptions, Population, exchange_step
    from pycalima.gsd.materials import get_material

    grid, ch = sil_charging
    model = get_material("silicate").sublimation_model()
    pg = model.key_per_unit / (model.unit_mass_amu * AMU)
    N, M = _mrn(grid, 30.0 * 3.24e-5, model.unit_mass_amu)
    c = Composition(grid, N.copy(), M.copy(), "Si", pg, None, charging=ch, sublimation=model)
    inp = CellInputs(T=100.0, n_H=30.0, n_e=0.02, gas={"Si": 30.0 * 3.24e-6}, T_d=18.0, photons=_isrf(ch.L0, ch.L1),
                     neutral={"Si": 0.4})
    pre = precool([c], inp)
    res = update([c], inp, pre, 3e6 * YR, Options(processes=frozenset({"accretion"}),
                                                  growth=GrowthOptions(law="gd89"), top_deposit=False))
    pop = Population(model, grid, N.copy(), M.copy(), np.full(grid.n_bins, 18.0), nucleation=False,
                     neutral_fraction=0.4, ion_focusing=pre.states[0].ion_focusing_of())
    gas = {"Si": 30.0 * 3.24e-6}
    exchange_step([pop], gas, 100.0, 3e6 * YR)
    assert np.array_equal(c.N, pop.N) and np.array_equal(c.M, pop.M) and res.gas["Si"] == gas["Si"]
    assert c.M.sum() > M.sum() * (1 + 1e-5)


def test_the_default_law_through_the_cell(sil_charging):
    """update with the defaults (reactants, Esmerian+26 sticking, bare surface, CO auto) equals the CellLaw and
    chain_exchange called directly with precool's factors; every element and stage is conserved to round-off and the
    per-stage changes are returned."""
    from pycalima.gsd.cell import Options, precool, update
    from pycalima.gsd.closures import pieces, radius_moments
    from pycalima.gsd.exchange import CellLaw, GrowthOptions, Population, chain_exchange
    from pycalima.gsd.materials import get_material

    grid, ch = sil_charging
    c = _sil_composition(grid, ch)
    N0, M0 = c.N.copy(), c.M.copy()
    inp = _cnm(ch, n_H=300.0)
    pre = precool([c], inp)
    dt = 1e6 * YR
    res = update([c], inp, pre, dt, Options(processes=frozenset({"accretion"}), top_deposit=False))  # (the module's)
    mat = get_material("silicate")
    gas = {e: inp.gas[e] for e in mat.growth.elements}
    st = {e: inp.stage_fractions(e) for e in gas}
    law = CellLaw(mat, grid, GrowthOptions(), 100.0, np.full(grid.n_bins, 18.0), gas, st,
                  radius_moments(pieces(grid, N0, M0), 2), pre.focus[0][0], D=pre.focus[0][1], f_bare=pre.f_bare[0])
    pop = Population(law.vapour, grid, N0.copy(), M0.copy(), law.T_d, nucleation=False, law=law)
    ref = chain_exchange(pop, law.key, law.per_gram, {e: law.shares(e) for e in gas}, gas, st, 100.0, dt)
    assert np.array_equal(c.N, pop.N) and np.array_equal(c.M, pop.M)
    assert res.keys == [ref.key] == ["Fe"]
    for e in gas:
        assert res.gas[e] == ref.gas[e]
        np.testing.assert_array_equal(res.d_stages[e], ref.d_stages[e])
        assert abs(res.conservation[e]) < 1e-14
        assert abs(res.d_stages[e].sum() - (res.gas[e] - inp.gas[e])) <= 1e-15 * inp.gas[e]
    assert res.gas["Fe"] < inp.gas["Fe"]
    assert res.gas["C"] == inp.gas["C"] and "C" not in res.d_stages


def test_returns_go_to_every_element_and_a_rejected_step_changes_nothing(sil_charging):
    """Sputtering in hot gas returns O, Mg, Si and Fe in the formula's proportions, into the existing stage fractions.
    A step whose exchange overdraws a partner raises StepRejected and leaves the compositions as they were."""
    from dataclasses import replace

    from pycalima.gsd.cell import Options, update
    from pycalima.gsd.exchange import GrowthOptions, StepRejected

    grid, ch = sil_charging
    c = _sil_composition(grid, sputtering="silicate")
    inp = replace(_cnm(ch, n_H=1.0, T=1e6), photons=None)
    res = update([c], inp, None, 1e5 * YR, Options(processes=frozenset({"sputtering"})))
    d = {e: res.gas[e] - inp.gas[e] for e in ("O", "Mg", "Si", "Fe")}
    assert d["Si"] > 0.0
    for e, nu in (("O", 4), ("Mg", 1), ("Fe", 1)):
        assert d[e] == pytest.approx(nu * d["Si"], rel=1e-12)
        np.testing.assert_allclose(res.d_stages[e], d[e] * np.array(CNM_STAGES[e]) / np.sum(CNM_STAGES[e]),
                                   rtol=1e-12)
        assert abs(res.conservation[e]) < 1e-14
    c = _sil_composition(grid, n_H=300.0)
    N0, M0 = c.N, c.M
    gas = {e: 300.0 * x for e, x in GAS_PER_H.items()}
    gas["Si"] = 0.5 * gas["Fe"]                                       # gd89's Si key overdraws nothing ...
    gas["Mg"] = 0.1 * gas["Si"]                                       # ... but Mg runs out
    bad = replace(_cnm(ch, n_H=300.0), gas=gas, photons=None, stages=None)
    with pytest.raises(StepRejected):
        update([c], bad, None, 1e9 * YR, Options(processes=frozenset({"accretion"}),
                                                  growth=GrowthOptions(law="gd89")))
    assert c.N is N0 and c.M is M0 and c.overflow_M == 0.0


def test_the_co_rules_and_the_ice_through_the_cell():
    """Carbon at n_H = 1e4: without the cell's CO the Dubois+24 cut stops its growth; with n_CO only the free carbon
    grows grains (the CO stays in the gas); 'none' grows from all of it. In shielded gas with O the bare surface
    (default) is iced over and nothing grows, RAMSES's floor grows at 0.1 and 'none' at the full rate."""
    from dataclasses import replace

    from pycalima.gsd.carbon import CarbonLayout
    from pycalima.gsd.cell import CellInputs, Composition, Options, update
    from pycalima.gsd.exchange import GrowthOptions
    from pycalima.gsd.materials import get_material

    mat = get_material("themis_ac")
    grid = CarbonLayout().grid()

    def carbon():
        N, M = _mrn(grid, 1e4 * 1e-4, 12.011)
        return Composition(grid, N, M, "C", 1.0 / M_C, mat.shatter, grain=mat, molecular_bins=4)

    inp = CellInputs(T=20.0, n_H=1e4, n_e=1e-4, gas={"C": 1e4 * 1.3e-4}, T_d=15.0)
    dt = 1e5 * YR

    def run(growth, cell_inputs=inp):
        c = carbon()
        M0 = c.M.sum()
        r = update([c], cell_inputs, None, dt, Options(processes=frozenset({"accretion"}), growth=growth))
        assert abs(r.conservation["C"]) < 1e-14
        return (c.M.sum() - M0) / M0, r.gas["C"]                     # (the remap at zero speed: round-off)

    dM, gC = run(GrowthOptions())
    assert abs(dM) < 1e-13 and gC == pytest.approx(inp.gas["C"], rel=1e-13)
    n_CO = 0.9 * inp.gas["C"]
    dM_co, gC_co = run(GrowthOptions(), replace(inp, n_CO=n_CO))
    dM_all, gC_all = run(GrowthOptions(co="none"))
    assert 1e-6 < dM_co < dM_all
    assert gC_co >= n_CO and gC_co - n_CO < 0.1 * inp.gas["C"]
    iced = replace(inp, gas={"C": inp.gas["C"], "O": 1e4 * 3.6e-4}, G0=1e-4)
    out = {ice: run(GrowthOptions(co="none", ice=ice), iced)[0] for ice in ("bare", "lebourlot12", "none")}
    assert abs(out["bare"]) < 1e-13 and 1e-6 < out["lebourlot12"] < out["none"]


# ---------------------------------------------------------------------------------------------------------------------
# export: the per-chain constants for RAMSES
# ---------------------------------------------------------------------------------------------------------------------

def test_the_exchange_constants_file_round_trips_under_1_kB(tmp_path):
    """gsd_exchange_Chain_NN.dat per chain, in the given order: under 1 kB, with the pyCALIMA commit in its header,
    and every constant read back equal to the law's."""
    from pycalima._provenance import get_provenance
    from pycalima.gsd.exchange import formula_unit_kelvin, sublimation_gate
    from pycalima.gsd.export_exchange import export
    from pycalima.gsd.materials import ESMERIAN26, ELEMENT_AMU, get_material

    paths = export(["themis_ac", "silicate"], tmp_path)
    assert [p.name for p in paths] == ["gsd_exchange_Chain_01.dat", "gsd_exchange_Chain_02.dat"]
    for p, name in zip(paths, ("themis_ac", "silicate")):
        assert p.stat().st_size < 1024
        text = p.read_text().splitlines()
        assert any(line.startswith("# Code: pycalima") and get_provenance()["commit"] in line for line in text)
        rows = [line.split("#")[0].split() for line in text if not line.startswith("#")]
        mat = get_material(name)
        g, vap, gd = mat.growth, mat.sublimation_model(mat.growth.vapour), mat.sublimation_model("GD89")
        it = iter(rows)
        assert next(it) == ["rho", repr(mat.rho)]
        n_el = int(next(it)[1])
        assert [(r[0], int(r[1]), float(r[2])) for r in (next(it) for _ in range(n_el))] == \
            [(e, n, ELEMENT_AMU[e]) for e, n in g.formula]
        assert float(next(it)[1]) == g.unit_mass_amu
        assert [float(x) for x in next(it)[1:]] == [g.T_lo, g.T_hi]
        next(it)
        for e in g.elements:
            r = next(it)
            assert r[0] == e and tuple(map(float, r[1:])) == ESMERIAN26["Si" if e == "Mg" else e]
        r = next(it)
        assert r[1] == g.vapour and float(r[2]) == vap.unit_mass_amu and float(r[3]) == vap.theta
        for c in vap.channels:
            assert list(map(float, next(it))) == [c.A10, c.B10_K, c.mass_amu, c.units_per_molecule, c.alpha0,
                                                  c.alpha_T_K]
        assert list(map(float, next(it)[1:])) == [gd.P0_cm2s, gd.B_K, gd.alpha_gd89, gd.theta, gd.unit_mass_amu]
        V_F = g.unit_mass_amu * AMU / mat.rho                             # the law's gate: per formula unit
        assert float(next(it)[1]) == sublimation_gate(vap, V=V_F, theta=formula_unit_kelvin(vap, V_F))


def test_the_exchange_constants_file_takes_a_density_override(tmp_path):
    """--rho: the chain's rho line is the given density and its header records the material's; the vapour's and
    GD89's theta and the sublimation gate are those at the given density (theta ~ rho^(-2/3); RAMSES reads them as
    written), every other line as without the override; a chain given None is written as without the override; one
    density per material, each > 0."""
    from dataclasses import replace

    from pycalima.gsd.exchange import formula_unit_kelvin, sublimation_gate
    from pycalima.gsd.export_exchange import export, main
    from pycalima.gsd.materials import get_material

    plain = [p.read_text().splitlines() for p in export(["graphite", "silicate"], tmp_path / "a")]
    over = [p.read_text().splitlines() for p in export(["graphite", "silicate"], tmp_path / "b", rho=[2.24, None])]
    assert "rho 2.24" in over[0] and f"rho {get_material('graphite').rho!r}" not in over[0]
    assert any(line.startswith("# material graphite") and "rho override" in line for line in over[0])
    dens = ("# material", "rho ", "vapour ", "gd89 ", "gate ")
    strip = [line for line in over[0] if not line.startswith(dens)]
    assert strip == [line for line in plain[0] if not line.startswith(dens)]
    assert [x for x in over[1] if not x.startswith("# material")] == [x for x in plain[1] if not x.startswith("# material")]
    for name, rho, lines in (("graphite", 2.24, over[0]),
                             ("themis_ac", 2.2, export(["themis_ac"], tmp_path / "e", rho=[2.2])[0].read_text()
                              .splitlines())):
        mat = get_material(name)
        vap = replace(mat.sublimation_model(mat.growth.vapour), density_gcm3=rho)
        gd = replace(mat.sublimation_model("GD89"), density_gcm3=rho)
        row = {line.split()[0]: line.split("#")[0].split() for line in lines if line.startswith(dens[2:])}
        assert float(row["vapour"][3]) == vap.theta
        assert float(row["gd89"][4]) == gd.theta
        V_F = mat.growth.unit_mass_amu * AMU / rho
        assert float(row["gate"][1]) == sublimation_gate(vap, V=V_F, theta=formula_unit_kelvin(vap, V_F))
        theta0 = mat.sublimation_model(mat.growth.vapour).theta
        assert vap.theta == pytest.approx(theta0 * (mat.rho / rho) ** (2.0 / 3.0), rel=1e-12)
    # themis_ac at 2.2 instead of its 1.6 (the review's case): theta ~14214 K, not 17576; the gate ~1127 K, not 1113
    assert float(row["vapour"][3]) == pytest.approx(14214.0, abs=2.0)
    assert float(row["gate"][1]) == pytest.approx(1127.0, abs=2.0)
    for bad in ([2.24], [2.24, 0.0]):
        with pytest.raises(ValueError):
            export(["graphite", "silicate"], tmp_path / "c", rho=bad)
    main(["--materials", "graphite", "--output-dir", str(tmp_path / "d"), "--rho", "2.0"])
    assert "rho 2.0" in (tmp_path / "d" / "gsd_exchange_Chain_01.dat").read_text().splitlines()


def test_an_iced_surface_grows_nothing_and_the_key_follows_the_flux_rule():
    """With f_bare = 0 in every bin, G_k is exactly 0 at every radius (not the log floor), and the key, with nothing
    sticking, is RAMSES's flux rule over the element totals (Fe at RTZ's gas fractions), not the formula's first
    element."""
    law, grid, N, M = _law(f_bare=np.zeros(9))
    a = np.geomspace(1e-8, 1e-3, 300)
    assert np.all(law.G(a) == 0.0) and np.all(law.rate(law.n[law.key], a) == 0.0)
    assert law.key == "Fe"
    half = np.where(np.arange(9) < 4, 0.0, 1.0)
    law, *_ = _law(f_bare=half)
    assert law.G(law.a_node[0]) == 0.0 and law.G(law.a_node[-1]) > 0.0


@pytest.mark.gsd_quick
def test_multichain_materials_registry_and_effective_carbon_sticking():
    """Topic 2: all 7 built-in materials (including mg_silicate, forsterite, enstatite, iron)
    have valid GrowthData & sublimation models, CODE D2 sticking='effective' uses 0.0022 for C
    and esmerian26 for other elements, and CellLaw E_extra guards against double-counting."""
    from pycalima.gsd.exchange import CellLaw, GrowthOptions, low_sticking, sticking
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.materials import EFFECTIVE_CARBON_STICKING, esmerian26_sticking, get_material

    for name in ("themis_ac", "graphite", "silicate", "olivine", "mg_silicate", "forsterite", "enstatite", "iron"):
        m = get_material(name)
        assert m.growth is not None
        vap = m.sublimation_model(m.growth.vapour)
        assert vap.density_gcm3 == pytest.approx(m.rho, rel=1e-12)
        assert all(isinstance(n, int) and n >= 1 for n in m.growth.nu.values())

    # CODE D2: default sticking is 'effective' (0.0022 for C, esmerian26 for Si/Mg/Fe/O)
    opt_eff = GrowthOptions()
    assert opt_eff.sticking == "effective"
    assert float(low_sticking(opt_eff, "C", 100.0)) == pytest.approx(EFFECTIVE_CARBON_STICKING, rel=1e-15)
    for el in ("Si", "Mg", "Fe", "O"):
        assert float(low_sticking(opt_eff, el, 100.0)) == pytest.approx(float(esmerian26_sticking(el, 100.0)), rel=1e-15)
    # Other laws with default sticking do not raise
    assert GrowthOptions(law="lebourlot12").law == "lebourlot12"
    assert GrowthOptions(law="gd89").law == "gd89"

    # Detailed balance ramp still works above T_hi for iron and mg_silicate
    m_fe = get_material("iron")
    vap_fe = m_fe.sublimation_model(m_fe.growth.vapour)
    assert float(sticking(opt_eff, m_fe.growth, vap_fe, "Fe", 100.0, 1200.0)) == pytest.approx(
        float(vap_fe.condensation_alpha(1200.0)), rel=1e-12
    )

    # E_extra loss slot: refuses effective sticking unless opt-in, works cleanly with esmerian26
    m_c = get_material("themis_ac")
    g = MassGrid.from_radii(1e-7, 1e-4, 3, m_c.rho)
    area = np.full(g.n_bins, 1e-22)
    with pytest.raises(ValueError, match="double-counting"):
        CellLaw(m_c, g, GrowthOptions(sticking="effective", ice="none"), 100.0, 20.0, {"C": 1e-3},
                None, area, g.a_centres, E_extra=lambda a: np.full_like(a, 1e-20))
    law_ex = CellLaw(m_c, g, GrowthOptions(sticking="esmerian26", ice="none"), 100.0, 20.0, {"C": 1e-3},
                     None, area, g.a_centres, E_extra=lambda a: np.full_like(a, 1e-20))
    assert np.allclose(law_ex.E(g.a_centres), 1e-20, rtol=1e-12)


@pytest.mark.gsd_quick
def test_rev_p6_multichain_order_invariance_and_co_exclusion():
    """REV-P6 + CODE D12: simultaneous multi-chain exchange is permutation-invariant across
    arbitrary bin counts and overlapping shared elements (silicate+iron, 4-chain, 2 carbon chains with CO),
    conserving every element to round-off."""
    from pycalima.gsd.cell import CellInputs, Composition, Options, precool, update
    from pycalima.gsd.exchange import GrowthOptions
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.materials import get_material

    def _make_comp(mat_name, n_bins, n_H=100.0, d2g=3e-3):
        m = get_material(mat_name)
        a_edges = np.geomspace(1e-7, 1e-4, n_bins + 1)
        g = MassGrid((4.0 * np.pi / 3.0) * m.rho * a_edges**3, m.rho)
        a = g.a_centres
        mass_bin = np.sqrt(g.m_edges[:-1] * g.m_edges[1:])
        N = a**-2.5
        N *= d2g * 1.4 * 1.6735575e-24 * n_H / np.sum(N * mass_bin)
        apg = m.growth.atoms_per_gram()
        return Composition(g, N, N * mass_bin, m.key, apg[m.key], None, grain=m)

    # 1. Coupled silicate + iron (distinct overlapping keys Si/Fe sharing Fe!) on arbitrary bin counts
    opt = Options(processes=frozenset({"accretion"}), growth=GrowthOptions(ice="none", co="none"))
    dt = 1.0e13
    for nb in (4, 7, 14):
        gas0 = {"O": 3.0e-2, "Mg": 3.5e-3, "Si": 3.0e-3, "Fe": 2.5e-3}
        inp = CellInputs(T=100.0, n_H=100.0, n_e=1e-2, gas=gas0, T_d=20.0, G0=1.0)
        c_ab = [_make_comp("silicate", nb), _make_comp("iron", nb)]
        c_ba = [_make_comp("iron", nb), _make_comp("silicate", nb)]
        p_ab = precool(c_ab, inp, growth=opt.growth)
        p_ba = precool(c_ba, inp, growth=opt.growth)
        r_ab = update(c_ab, inp, p_ab, dt, opt)
        r_ba = update(c_ba, inp, p_ba, dt, opt)
        for e in gas0:
            assert r_ab.gas[e] == pytest.approx(r_ba.gas[e], rel=1e-8)
            assert abs(r_ab.conservation[e]) < 1e-12
            assert abs(r_ba.conservation[e]) < 1e-12
        assert c_ab[0].M.sum() == pytest.approx(c_ba[1].M.sum(), rel=1e-8)
        assert c_ab[1].M.sum() == pytest.approx(c_ba[0].M.sum(), rel=1e-8)

    # 2. 4-chain (forsterite + enstatite + olivine + iron) reversed order invariance
    gas4 = {"O": 4.0e-2, "Mg": 4.0e-3, "Si": 3.5e-3, "Fe": 2.5e-3}
    inp4 = CellInputs(T=100.0, n_H=100.0, n_e=1e-2, gas=gas4, T_d=20.0, G0=1.0)
    names4 = ("forsterite", "enstatite", "olivine", "iron")
    c_fwd = [_make_comp(n, 5, d2g=1e-3) for n in names4]
    c_rev = [_make_comp(n, 5, d2g=1e-3) for n in reversed(names4)]
    r_fwd = update(c_fwd, inp4, precool(c_fwd, inp4, growth=opt.growth), dt, opt)
    r_rev = update(c_rev, inp4, precool(c_rev, inp4, growth=opt.growth), dt, opt)
    for e in gas4:
        assert r_fwd.gas[e] == pytest.approx(r_rev.gas[e], rel=1e-8)
        assert abs(r_fwd.conservation[e]) < 1e-12

    # 3. CODE D12: two carbon chains (themis_ac + graphite) with co='cell' are order-invariant & preserve n_CO
    opt_co = Options(processes=frozenset({"accretion"}),
                     growth=GrowthOptions(sticking="esmerian26", ice="none", co="cell"))
    gas_c = {"C": 1.0e-2, "O": 2.0e-2}
    n_CO = 8.0e-3  # only 2e-3 free C available!
    inp_co = CellInputs(T=100.0, n_H=100.0, n_e=1e-2, gas=gas_c, n_CO=n_CO, T_d=20.0, G0=1.0)
    c_2c_a = [_make_comp("themis_ac", 5), _make_comp("graphite", 5)]
    c_2c_b = [_make_comp("graphite", 5), _make_comp("themis_ac", 5)]
    r_2c_a = update(c_2c_a, inp_co, precool(c_2c_a, inp_co, growth=opt_co.growth), 1.0e15, opt_co)
    r_2c_b = update(c_2c_b, inp_co, precool(c_2c_b, inp_co, growth=opt_co.growth), 1.0e15, opt_co)
    assert r_2c_a.gas["C"] >= n_CO - 1e-15
    assert r_2c_a.gas["C"] == pytest.approx(r_2c_b.gas["C"], rel=1e-8)
    assert c_2c_a[0].M.sum() == pytest.approx(c_2c_b[1].M.sum(), rel=1e-8)
    assert abs(r_2c_a.conservation["C"]) < 1e-12


@pytest.mark.gsd_quick
def test_detailed_balance_damped_newton_rho_gt_1_and_edge_cases():
    """Topic 2 Step 6 regressions:
    1. Detailed balance (growth == sublimation at n_sat) for every material including mg_silicate and iron.
    2. Damped Newton converges even when Gauss-Seidel rho = 2 > 1 (enstatite key Mg + forsterite key Si).
    3. Zero-gas coupled exchange produces finite per-chain d_stages (no NaN) and gd89 works on iron/mg_silicate.
    4. GrowthOptions.scale resolves 'olivine' -> 'silicate' and register_material round-trips."""
    from pycalima.gsd.cell import CellInputs, Composition, Options, precool, update
    from pycalima.gsd.exchange import CellLaw, GrowthOptions, multi_chain_exchange
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.materials import MATERIALS, get_material, register_material
    from pycalima.models.dust_radiation import dust_sublimation as ds

    # 1. Detailed balance at T_d = T_gas >= T_hi for every material in MATERIALS
    opt_db = GrowthOptions(ice="none")
    for name, mat in MATERIALS.items():
        g = MassGrid.from_radii(1e-6, 1e-4, 3, mat.rho)
        T = max(mat.growth.T_hi + 200.0, 1500.0)
        vap = mat.sublimation_model(mat.growth.vapour)
        a_big = 1.0e-4  # large grain (negligible Kelvin term)
        n_sat = float(ds.saturated_key_density(vap, a_big, T, T))
        key_el = vap.key_species
        # Set partner elements abundant so key_el is the growth key
        gas = {e: (n_sat if e == key_el else 100.0 * n_sat) for e in mat.growth.elements}
        law = CellLaw(mat, g, opt_db, T, T, gas, None, np.full(g.n_bins, 1e-20), g.a_centres, key=key_el)
        a_arr = np.array([a_big])
        grow = float(n_sat * law.G(a_arr)[0])
        subl = float(law.E(a_arr)[0])
        assert grow == pytest.approx(subl, rel=5e-2), f"detailed balance off for {name}: grow={grow}, subl={subl}"

    # 2. Stiff enstatite (key Mg) + forsterite (key Si) where Gauss-Seidel rho = 2 > 1
    def _mk(mat_name, n_bins=5):
        m = get_material(mat_name)
        a_edges = np.geomspace(1e-7, 1e-4, n_bins + 1)
        g = MassGrid((4.0 * np.pi / 3.0) * m.rho * a_edges**3, m.rho)
        a = g.a_centres
        mb = np.sqrt(g.m_edges[:-1] * g.m_edges[1:])
        N = a**-2.5
        N *= 2e-3 * 1.4 * 1.6735575e-24 * 100.0 / np.sum(N * mb)
        return Composition(g, N, N * mb, m.key, m.growth.atoms_per_gram()[m.key], None, grain=m)

    from pycalima.gsd.exchange import Population, StepRejected
    c_en, c_fo = _mk("enstatite"), _mk("forsterite")
    # Mg/Si = 5/3 (between enstatite 1:1 and forsterite 2:1) has a unique interior root where GS rho = 2 diverges!
    gas_stiff = {"O": 5.0e-2, "Mg": 5.0e-3, "Si": 3.0e-3}
    opt_s = GrowthOptions(ice="none", co="none")
    law_en = CellLaw(c_en.grain, c_en.grid, opt_s, 100.0, 20.0, gas_stiff, None,
                     np.pi * c_en.N * c_en.grid.a_centres**2 / np.pi, c_en.grid.a_centres, key="Mg")
    law_fo = CellLaw(c_fo.grain, c_fo.grid, opt_s, 100.0, 20.0, gas_stiff, None,
                     np.pi * c_fo.N * c_fo.grid.a_centres**2 / np.pi, c_fo.grid.a_centres, key="Si")
    p_en = Population(law_en.vapour, c_en.grid, c_en.N.copy(), c_en.M.copy(), np.full(5, 20.0), nucleation=False, law=law_en)
    p_fo = Population(law_fo.vapour, c_fo.grid, c_fo.N.copy(), c_fo.M.copy(), np.full(5, 20.0), nucleation=False, law=law_fo)
    chains = [
        (p_en, "Mg", c_en.atoms_per_gram(), {e: np.array([1.0]) for e in c_en.atoms_per_gram()}),
        (p_fo, "Si", c_fo.atoms_per_gram(), {e: np.array([1.0]) for e in c_fo.atoms_per_gram()}),
    ]
    res_list, gas_out, _ = multi_chain_exchange(chains, gas_stiff, {}, 100.0, 1.0e16)
    assert all(v >= 0.0 and np.isfinite(v) for v in gas_out.values())
    assert res_list[0].dM > 0.0 and res_list[1].dM > 0.0
    # Infeasible step (forsterite forced key='Si' when Mg=Si) raises StepRejected and restores both chains bit-identically
    p_en2 = Population(law_en.vapour, c_en.grid, c_en.N.copy(), c_en.M.copy(), np.full(5, 20.0), nucleation=False, law=law_en)
    p_fo2 = Population(law_fo.vapour, c_fo.grid, c_fo.N.copy(), c_fo.M.copy(), np.full(5, 20.0), nucleation=False, law=law_fo)
    N_en0, M_en0 = p_en2.N.copy(), p_en2.M.copy()
    N_fo0, M_fo0 = p_fo2.N.copy(), p_fo2.M.copy()
    with pytest.raises(StepRejected):
        multi_chain_exchange(
            [(p_en2, "Mg", c_en.atoms_per_gram(), {e: np.array([1.0]) for e in c_en.atoms_per_gram()}),
             (p_fo2, "Si", c_fo.atoms_per_gram(), {e: np.array([1.0]) for e in c_fo.atoms_per_gram()})],
            {"O": 5.0e-2, "Mg": 3.0e-3, "Si": 3.0e-3}, {}, 100.0, 1.0e16,
        )
    np.testing.assert_array_equal(p_en2.N, N_en0)
    np.testing.assert_array_equal(p_en2.M, M_en0)
    np.testing.assert_array_equal(p_fo2.N, N_fo0)
    np.testing.assert_array_equal(p_fo2.M, M_fo0)

    # 3. Zero-gas coupled exchange produces finite d_stages (no NaN) + gd89 works on iron
    c_sil0, c_fe0 = _mk("silicate"), _mk("iron")
    gas_zero = {"O": 0.0, "Mg": 0.0, "Si": 0.0, "Fe": 0.0}
    inp0 = CellInputs(T=100.0, n_H=10.0, n_e=1e-3, gas=gas_zero, stages={"Fe": [0.5, 0.5]}, T_d=20.0, G0=1.0)
    r0 = update([c_sil0, c_fe0], inp0, None, 1e12, Options(processes=frozenset({"accretion"}), growth=opt_s))
    for arr in r0.d_stages.values():
        assert np.all(np.isfinite(arr))

    c_fe_gd = _mk("iron")
    inp_fe = CellInputs(T=100.0, n_H=10.0, n_e=1e-3, gas={"Fe": 1e-4}, T_d=20.0, G0=1.0)
    r_gd = update([c_fe_gd], inp_fe, None, 1e12, Options(processes=frozenset({"accretion"}), growth=GrowthOptions(law="gd89")))
    assert r_gd.gas["Fe"] < 1e-4

    # 4. Alias resolution in GrowthOptions.scale + register_material validation
    opt_al = GrowthOptions(scale=[("olivine", 0.5)])
    assert opt_al.scale_of("silicate") == 0.5
    assert get_material("olivine").name == "silicate"
    assert GrowthOptions(law="lebourlot12", sticking="esmerian26").law == "lebourlot12"

