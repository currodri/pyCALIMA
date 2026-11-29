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
    for bad in (dict(law="c15"), dict(sticking="one"), dict(ice="floor"), dict(co="always"), dict(alpha=0.0)):
        with pytest.raises(ValueError):
            GrowthOptions(**bad)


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
    """'lebourlot12' is RAMSES's ice_sticking_coefficient, written here as the Fortran; 'bare' is its bare fraction
    exp(-N_mono) with no floor (s_ice,0 = 0), falling with the O density and rising with the field; no ice at
    T_d >= 100 K."""
    from pycalima.gsd.exchange import bare_fraction_h09, ice_factor

    def ramses(G0, nO, T, Td):
        if Td >= 100.0:
            return 1.0
        N_mono = 2.0 * nO * (3624.65 * math.sqrt(T)) / (max(G0, 1e-5) * 3e5)
        return max(0.1, min(0.1 + (1.0 - 0.1) * math.exp(-N_mono), 1.0))

    for G0, nO, T, Td in ((1.7, 0.01, 100.0, 18.0), (1e-4, 3.6, 10.0, 10.0), (1e3, 1e-3, 8e3, 60.0),
                          (1.0, 1.0, 50.0, 150.0)):
        f = bare_fraction_h09(nO, T, G0, Td)
        assert float(ice_factor(f, "lebourlot12")) == pytest.approx(ramses(G0, nO, T, Td), rel=1e-15)
        assert float(ice_factor(f, "none")) == 1.0
    assert float(bare_fraction_h09(3.6, 10.0, 1e-4, 10.0)) == 0.0                      # shielded: all iced
    assert float(bare_fraction_h09(3.6, 10.0, 1e-4, 100.0)) == 1.0
    nO = np.geomspace(1e-4, 1.0, 30)
    assert np.all(np.diff([float(bare_fraction_h09(x, 100.0, 1.7, 18.0)) for x in nO]) < 0.0)
    G0 = np.geomspace(1e-2, 1e2, 30)
    assert np.all(np.diff([float(bare_fraction_h09(0.05, 100.0, g, 18.0)) for g in G0]) > 0.0)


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


def test_the_sublimation_gate_is_exact_to_its_tolerance():
    """At the gate a 1 nm grain sublimates by 1 nm in 10 Gyr. Just below it the law skips sublimation, and the
    ungated rate of every grain >= 1 nm is within that bound; an exchange step over 1 Gyr then differs from the
    ungated one by less than the bound's mass change in every bin. Just above, sublimation is on."""
    from pycalima.gsd.exchange import GATE_RADIUS, GATE_TIME, Population, exchange_step, sublimation_gate
    from pycalima.gsd.grid import MassGrid

    for name, rho in (("silicate", 3.3), ("themis_ac", 1.6)):
        law, grid, N, M = _law(name)
        Tg = sublimation_gate(law.vapour)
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
    # the gas sits at the saturated density of the grains present (their Kelvin terms spread it by ~1 % over
    # 30-300 nm) and no longer moves
    filled = grid.a_centres[N > 1e-6 * N.max()]
    assert sat(filled[-1]) * (1 - 1e-3) <= gas["Si"] <= sat(filled[0]) * (1 + 1e-3)
    assert gas["Si"] == pytest.approx(n_sat, rel=1e-2)
    assert abs(res.d_gas["Si"]) < 1e-3 * gas["Si"]                    # (slow Ostwald ripening remains)
    assert (tot0["Fe"] - gas["Fe"]) == pytest.approx(tot0["Si"] - gas["Si"], rel=1e-9)
