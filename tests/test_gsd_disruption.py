"""The disruption law on the grain bins (CALIMA_GSD_dev studies/disruption_law_20261208, DESIGN.md sec. 7 L0):
``ChargeState.disruption_rates`` and its steps, the window fix, the charge cap, and in ``gsd.cell`` the samples, the
explosion's steps and cascade, and the field emission's erosion."""
from __future__ import annotations

import math

import numpy as np
import pytest

pytestmark = pytest.mark.gsd_quick

M_H = 1.67262192e-24
C_CGS = 2.99792458e10
MYR = 3.15576e13
PER_GRAM_SI = 1.0 / (172.24 * 1.66053906660e-24)       # Si atoms per gram of MgFeSiO4

#: name: (blackbody T [K], E_max [eV], G0, n_H, T [K], n_e): the explosion-regime cells of the studies
CELLS = {
    "hot1e7": (3e4, 13.6, 1.7, 3e-3, 1e7, 3.6e-3),
    "hot1e6": (3e4, 13.6, 1.7, 3e-3, 1e6, 3.6e-3),
    "HII": (4e4, 500.0, 1e4, 1e3, 8000.0, 1e3),
}


def _photons(L0, L1, T_bb, e_max, G0):
    from pycalima.gsd.charging import PhotonGroups

    ev, kb = 1.602176634e-12, 8.617333262e-5
    E = np.geomspace(0.1, L1[-1], 8000)
    uE = E ** 3 / np.expm1(np.minimum(E / (kb * T_bb), 700.0))
    b = (E >= 6) & (E <= 13.6)
    uE = uE * G0 * 5.33e-14 / np.trapezoid(uE[b], E[b])
    uE[E > e_max] = 0.0
    return PhotonGroups.from_photon_density(E, uE / (E * ev), np.asarray(L0, float), np.asarray(L1, float))


@pytest.fixture(scope="module")
def silicate():
    """Silicate on 0.5-20 nm (29 bins, 3 table radii each; the tables are cached on disk)."""
    from pycalima.gsd.charging import AreaNodeCharging
    from pycalima.gsd.grid import MassGrid
    from pycalima.models.dust_charge import rt_group_charging as rg

    grid = MassGrid.from_radii(5e-8, 2e-6, 6, 3.3)
    return grid, AreaNodeCharging("silicate", grid, radii_per_bin=3,
                                  groups=(rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1))


def _inputs(ch, cell, key="Si"):
    from pycalima.gsd.cell import CellInputs

    T_bb, e_max, G0, n_H, T, n_e = CELLS[cell]
    return CellInputs(T=T, n_H=n_H, n_e=n_e, gas={key: 1e-6 * n_H}, photons=_photons(ch.L0, ch.L1, T_bb, e_max, G0))


def _state(grid, slope=-2.5, total=1e-26):
    a = grid.a_centres
    m = np.sqrt(grid.m_edges[:-1] * grid.m_edges[1:])
    N = a ** slope
    N *= total / np.sum(N * m)
    return N, N * m


def _composition(grid, ch, **kw):
    from pycalima.gsd.cell import Composition
    from pycalima.gsd.materials import get_material

    N, M = _state(grid)
    return Composition(grid, N, M, "Si", PER_GRAM_SI, get_material("silicate").shatter, charging=ch, **kw)


def _solve(grid, ch, cell):
    inp = _inputs(ch, cell)
    c = _composition(grid, ch)
    return c.charging.solve(c.N, c.M, inp.photons, inp.T, inp.n_e, inp.ions)[0]


# -- ChargeState ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cell", sorted(CELLS))
def test_the_continuum_law_with_the_legacy_window_is_explosion_rate_bit_for_bit(silicate, cell):
    from pycalima.models.dust_charge import disruption as D

    grid, ch = silicate
    st = _solve(grid, ch, cell)
    for S, E in ((1e10, 3e8), (1e9, 3e8), (1e11, 6e8)):
        r = st.disruption_rates(D.continuum(S, E), grid.rho, window="legacy")
        assert np.array_equal(r["k"], st.explosion_rate(S, E))


@pytest.mark.parametrize("cell", sorted(CELLS))
def test_the_steps_at_the_top_are_the_rate(silicate, cell):
    """k_n of ``disruption_steps`` at n = Z_top + 1 is ``disruption_rates``' k to 1e-12 (the steps sum their window
    with a running log-sum-exp and the vectorised Up)."""
    from pycalima.models.dust_charge import disruption as D

    grid, ch = silicate
    st = _solve(grid, ch, cell)
    for law in (D.SILICATE, D.CARBON):
        n0 = np.ones(grid.n_bins, int)
        r = st.disruption_rates(law, grid.rho, steps=(n0, np.full(grid.n_bins, 4000)))
        for k in range(grid.n_bins):
            first, kn = r["k_n"][k]
            n = int(r["z_top"][k]) + 1
            if r["k"][k] > 0.0:
                assert first <= n < first + kn.size
                assert kn[n - first] == pytest.approx(r["k"][k], rel=1e-12)
            elif kn.size and first <= n < first + kn.size:
                assert kn[n - first] == 0.0


def test_the_window_fix_is_continuous_and_agrees_with_a_long_window(silicate):
    """Silicate at 1e7 K, 5.9-6.35 nm, Z_c of S = 1e10 (DESIGN.md sec. 4.1): the legacy window drops P(Z) below
    Z_c - 1 where Z_c - 1 < floor(Z* - 10 sigma - 10), a x2 jump between 6.175 and 6.2 nm; the fixed one agrees with a
    2000-charge window to 1e-10 and changes by at most 3 % between radii 0.025 nm apart."""
    from pycalima.models.dust_charge import disruption as D

    grid, ch = silicate
    inp = _inputs(ch, "hot1e7")
    radii = np.arange(5.9, 6.351, 0.025) * 1e-7
    i = int(np.searchsorted(grid.a_edges, radii[0]) - 1)
    assert grid.a_edges[i] <= radii[0] and radii[-1] <= grid.a_edges[i + 1]
    st = ch.solve_radii(i, radii, inp.photons, inp.T, inp.n_e, inp.ions)
    law = D.continuum(1e10)
    fixed = st.disruption_rates(law, grid.rho)["k"]
    legacy = st.disruption_rates(law, grid.rho, window="legacy")["k"]
    for k, a in enumerate(radii):
        gt = st.model.tables[k]
        st._set(k)
        zc = math.ceil(a * a * math.sqrt(4 * math.pi * 1e10) / 4.8032047e-10)
        Z = np.arange(float(max(gt.t["Zmin"], zc - 1 - 2000)), float(zc))
        lnf = np.concatenate([[0.0], np.cumsum(gt._g_arr(Z[:-1]))])
        m = lnf.max()
        ref = gt._rates(float(zc - 1))[0] * math.exp(lnf[-1] - (m + math.log(np.exp(lnf - m).sum())))
        assert fixed[k] == pytest.approx(ref, rel=1e-10)
    assert np.max(np.abs(np.diff(np.log(fixed)))) < math.log(1.03)
    assert np.max(np.abs(np.diff(np.log(legacy)))) > math.log(1.5)


def test_the_cap_truncates_where_the_charge_reaches_the_top_and_nowhere_else(silicate):
    """``ChargeState.capped``: radii whose exact P(Z) stays at or below Z_top are unchanged bit for bit; elsewhere the
    distributions end at Z_top, the mean falls and the heating is X_c + (1 - p) (X_solve - X_e) (the truncated exact
    sum plus the solve's closure error in the share left); where the cap takes almost everything (hot gas, 0.5-5 nm)
    the mean is at most Z_top."""
    from pycalima.models.dust_charge import disruption as D

    grid, ch = silicate
    for cell in ("hot1e7", "HII"):
        st = _solve(grid, ch, cell)
        z_top = D.SILICATE.top(st.a, D.atoms(st.a, grid.rho, D.SILICATE.m_atom))[0]
        cp = st.capped(z_top)
        for k in range(st.a.size):
            Ze, Pe = st.exact_distribution(k)
            if Ze[-1] <= z_top[k]:
                assert k not in cp._capped
                assert cp.Zmean[k] == st.Zmean[k] and cp.Zsigma[k] == st.Zsigma[k]
                assert cp.Gamma[k] == st.Gamma[k] and cp.Lambda[k] == st.Lambda[k]
                np.testing.assert_array_equal(cp.exact_distribution(k)[0], Ze)
                continue
            Zc, Pc = cp.exact_distribution(k)
            assert Zc[-1] <= z_top[k] and Pc.sum() == pytest.approx(1.0, rel=1e-12)
            np.testing.assert_array_equal(cp.model_distribution(k)[0], Zc)
            p = float(Pe[Ze > z_top[k]].sum())
            assert cp.Zmean[k] <= st.Zmean[k]
            if p > 1.0 - 1e-6:
                assert cp.Zmean[k] <= z_top[k] + 1e-5 and cp.Zsigma[k] <= st.Zsigma[k]
            gt = st.model.tables[k]
            st._set(k)
            ge, _ = gt._heating_cooling_arr(Ze)
            gc, _ = gt._heating_cooling_arr(Zc)
            assert cp.Gamma[k] == pytest.approx(Pc @ gc + (1 - p) * (st.Gamma[k] - Pe @ ge), rel=1e-12)
        if cell == "hot1e7":
            assert len(cp._capped) > 0


# -- gsd.cell --------------------------------------------------------------------------------------------------------

def test_a_composition_takes_the_law_of_its_material_or_the_old_rule_with_s_max(silicate):
    from pycalima.models.dust_charge import disruption as D

    grid, ch = silicate
    c = _composition(grid, ch)
    assert c.law() == (D.SILICATE, False) and c.capped()
    c = _composition(grid, ch, s_max=1e10)
    assert c.law() == (D.continuum(1e10), True) and not c.capped()
    c = _composition(grid, ch, disruption=D.CARBON, charge_cap=None)
    assert c.law() == (D.CARBON, False) and not c.capped()
    with pytest.raises(ValueError, match="not both"):
        _composition(grid, ch, s_max=1e10, disruption=D.CARBON).law()


@pytest.mark.parametrize("cell", sorted(CELLS))
def test_the_samples_carry_the_rates_and_the_steps_between_them(silicate, cell):
    """``DisruptionSamples.rate``: at a sample, the rate of its own charge state (1e-12), zero for the other
    channels; between two samples, at fixed n = Z_top(a) + 1, the log-linear interpolation of the exact per-charge
    rates of the two samples' states (1e-10)."""
    from pycalima.gsd.cell import _CATASTROPHIC, _EMISSION, precool

    grid, ch = silicate
    c = _composition(grid, ch)
    pre = precool([c], _inputs(ch, cell))
    s = pre.explosion[0]
    assert np.all(np.diff(s.a) > 0)
    for chans in (_CATASTROPHIC, _EMISSION):
        r = s.rate(s.a, chans)
        on = np.isin(s.channel, chans) & (s.a >= s.a_min)
        np.testing.assert_allclose(r[on], np.maximum(s.k[on], 1e-300) * (s.k[on] > 0) + 1e-300 * (s.k[on] == 0),
                                   rtol=1e-12)
        assert np.all(r[~on] == 0.0)
    # between the samples: the rate of the two samples' charges at n = Z_top(a) + 1, log-linear in a
    rng = np.random.default_rng(1)
    j = rng.integers(0, s.a.size - 1, 40)
    a = np.exp(np.log(s.a[j]) + rng.random(40) * (np.log(s.a[j + 1]) - np.log(s.a[j])))
    z, chan = s.top(a)
    got = s.rate(a, ("th", "f", "em"))
    for q in range(a.size):
        n = int(z[q]) + 1
        lk = []
        for jj in (j[q], j[q] + 1):
            first, kn = s.n_first[jj], s.k_n[jj]
            v = kn[n - first] if first <= n < first + kn.size else 0.0
            lk.append(math.log(max(v, 1e-300)))
        w = (math.log(a[q]) - math.log(s.a[j[q]])) / (math.log(s.a[j[q] + 1]) - math.log(s.a[j[q]]))
        assert got[q] == pytest.approx(math.exp((1 - w) * lk[0] + w * lk[1]), rel=1e-10)


def test_an_empty_bin_whose_node_has_a_rate_refines_the_filled_bin_above(silicate, monkeypatch):
    """The refinement fix: the bin above any node with a rate is refined even when that node's bin is empty (before,
    only above a filled one), so the threshold between them is resolved."""
    from pycalima.gsd import charging as CH
    from pycalima.gsd.cell import precool

    grid, ch = silicate
    real = CH.ChargeState.disruption_rates
    a_cut = float(grid.a_edges[6])

    def stepped(self, law, rho, steps=None, window="fixed", max_window=20000):
        r = real(self, law, rho, steps, window, max_window)
        r["k"] = np.where(np.asarray(self.a) < a_cut, 1e-10, 0.0)
        return r

    monkeypatch.setattr(CH.ChargeState, "disruption_rates", stepped)
    # the bins solved at their table radii, recorded (an empty bin's area node can coincide with its middle table
    # radius to the bit, as on Linux, so the samples' radii alone do not tell whether it was solved)
    solved = []
    real_solve = type(ch).solve_radii

    def recording(self, i, radii, *args, **kw):
        if np.array_equal(np.asarray(radii, float), np.asarray(self.node_radii[i], float)):
            solved.append(int(i))
        return real_solve(self, i, radii, *args, **kw)

    monkeypatch.setattr(type(ch), "solve_radii", recording)
    c = _composition(grid, ch)
    c.N[5], c.M[5] = 0.0, 0.0                    # the last bin with a rate is empty
    s = precool([c], _inputs(ch, "HII")).explosion[0]
    assert 6 in solved                                    # the filled bin above it is refined
    assert np.all(np.isin(ch.node_radii[6], s.a))
    assert 5 not in solved                                # the empty bin itself is not solved
    assert not any(i > 6 for i in solved)                 # nor the bins above the threshold


def test_the_field_emission_conserves_mass_and_number_and_has_the_law_s_speed(silicate):
    """Emission alone in hot gas: the speed at the samples is -nu m R / (4 pi a^2 rho) of their rate (1e-12); update's
    bins are the remap along it (``EMISSION_TABLE_POINTS``, walked cell by cell); grains plus gas conserve silicon to 1e-12, and the number
    changes only by the grains that shrink below the grid."""
    from dataclasses import replace

    from pycalima.gsd.cell import EMISSION_TABLE_POINTS, Options, _emission_speed, precool, update
    from pycalima.gsd.remap import advance, remap, velocity_table

    grid, ch = silicate
    inp = _inputs(ch, "hot1e6")
    c = _composition(grid, ch)
    pre = precool([c], inp)
    s = pre.explosion[0]
    assert s.has(("em",))
    v = _emission_speed(s)(s.a)
    on = (s.channel == "em") & (s.a >= s.a_min) & (s.k > 0)
    m = s.law.m_atom
    np.testing.assert_allclose(v[on], -s.law.nu_em * m * s.k[on] / (4 * math.pi * s.a[on] ** 2 * grid.rho), rtol=1e-12)
    N0, M0 = c.N.copy(), c.M.copy()
    dt = 1e-3 * MYR
    # the emission alone: the explosion's channels without a rate ('emission' needs 'explosion', merged audit C4)
    cat = np.isin(s.channel, ("th", "f"))
    pre.explosion[0] = replace(s, k=np.where(cat, 0.0, s.k),
                               k_n=[np.zeros_like(v) if q else v for q, v in zip(cat, s.k_n, strict=True)])
    assert not pre.explosion[0].has(("th", "f"))
    res = update([c], inp, pre, dt, Options(processes=frozenset({"explosion", "emission"})))
    assert abs(res.conservation["Si"]) < 1e-12
    table = velocity_table(_emission_speed(s), grid.a_edges[0] * 0.3, grid.a_edges[-1] * 3.0, EMISSION_TABLE_POINTS)
    N1, M1, lost, oN, oM = remap(grid, N0, M0, lambda a: advance(table, a, dt, walk=True))
    np.testing.assert_array_equal(c.N, N1)
    assert lost > 0.0 and oN < 1e-15 * N0.sum() and N1.sum() + lost + oN == pytest.approx(N0.sum(), rel=1e-12)
    assert c.M.sum() < M0.sum()
    assert res.gas["Si"] - inp.gas["Si"] == pytest.approx((M0.sum() - c.M.sum()) * PER_GRAM_SI, rel=1e-9)


def test_emission_without_explosion_is_refused(silicate):
    """'emission' without 'explosion' raises, as RAMSES refuses gsd_field_emission without gsd_coulomb_explosion: its
    precool computes the samples the emission erodes along with the explosion only (merged audit CODE C4)."""
    from pycalima.gsd.cell import Options, precool, update

    grid, ch = silicate
    inp = _inputs(ch, "hot1e6")
    c = _composition(grid, ch)
    pre = precool([c], inp)
    N0, M0 = c.N.copy(), c.M.copy()
    with pytest.raises(ValueError, match="'emission' needs 'explosion'"):
        update([c], inp, pre, 1e-3 * MYR, Options(processes=frozenset({"emission", "sputtering"})))
    assert np.array_equal(c.N, N0) and np.array_equal(c.M, M0)


def test_the_emission_erosion_walks_the_characteristics_cell_by_cell():
    """The field emission's velocity spans hundreds of decades (a sample without a rate gives 1e-300 s^-1, a subnormal
    velocity), where the tabled advance's cumulative crossing times overflow and lose the fast cells' times against the
    slow ones' (RAMSES's L2 op 33 found bins emptied). The walk (``sputter(walk=True)``, the emission's) is
    ``advance_one`` cell by cell, as RAMSES's gsd_advance: above a subnormal region, grains move by the exact
    a e^(-k t) of a velocity -k a."""
    from pycalima.gsd import _kernels as K
    from pycalima.gsd.remap import advance, velocity_table

    a_split, k, dt = 1e-6, 1e-7, 1e6

    def v(a):
        a = np.asarray(a, float)
        return np.where(a < a_split, -1e-311, -k * a)

    table = velocity_table(v, 1e-8, 1e-4, 20000)
    x = np.geomspace(1.3e-6, 5e-5, 50)
    walk = advance(table, x, dt, walk=True)
    np.testing.assert_array_equal(walk, [K.advance_one(*table, float(xi), dt) for xi in x])
    np.testing.assert_allclose(walk, x * math.exp(-k * dt), rtol=1e-12)


def test_without_the_emission_process_the_law_only_explodes(silicate):
    from pycalima.gsd.cell import Options, precool, update

    grid, ch = silicate
    inp = _inputs(ch, "hot1e6")
    c = _composition(grid, ch)
    pre = precool([c], inp)
    N0 = c.N.copy()
    update([c], inp, pre, 1e-3 * MYR, Options(processes=frozenset({"explosion"})))
    em = pre.explosion[0].top(grid.a_edges[1:])[1] == "em"          # bins wholly in the emission range
    np.testing.assert_array_equal(c.N[em], N0[em])


def _cascade_case():
    """A steep explosion rate by hand (neutral grains), k dt >> 1 above 5 nm: each generation's fragments land in bins
    that explode again."""
    from pycalima.gsd.cell import Composition, Precool
    from pycalima.gsd.closures import area_node
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.materials import get_material

    grid = MassGrid.from_radii(3e-8, 3e-5, 8, 3.3)
    N, M = _state(grid, -3.5)
    a_star, w = area_node(grid, N, M)
    a_s = np.geomspace(grid.a_edges[0], grid.a_edges[-1], 200)
    k_s = 1e-10 * (a_s / 5e-7) ** 6
    z = np.zeros(grid.n_bins)
    pre = Precool([z], [z], [None], [w], [np.pi * w * a_star ** 2], [(a_s, k_s)])
    return grid, N, M, pre, (lambda: Composition(grid, N.copy(), M.copy(), "Si", 1.0,
                                                 get_material("silicate").shatter))


def test_the_explosion_cascade_takes_the_substep_out_of_the_result():
    """P4 (studies/code_review_20261209): one step of dt against 100 of dt / 100 with the same rates. Without the
    cascade the fragments of exploding grains wait for the next step, so one step leaves the exploding range far
    fuller than 100 do; with it the two agree on the mass outside the exploding range to 1 % and conserve."""
    from pycalima.gsd.cell import CellInputs, Options, update

    grid, N, M, pre, make = _cascade_case()
    inp = CellInputs(100.0, 1.0, 1e-3, {"Si": 1.0})
    dt = 1e13
    out = {}
    for cascade in (False, True):
        opt = Options(processes=frozenset({"explosion"}), explosion_cascade=cascade)
        one = make()
        res = update([one], inp, pre, dt, opt)
        assert abs(res.conservation["Si"]) < 1e-12
        many = make()
        for _ in range(100):
            update([many], inp, pre, dt / 100, opt)
        out[cascade] = (one, many)
    hot = grid.a_centres > 5e-7
    for cascade, (one, many) in out.items():
        miss = abs(one.M[hot].sum() - many.M[hot].sum()) / many.M.sum()
        rest = abs(one.M[~hot].sum() / many.M[~hot].sum() - 1.0)
        if cascade:
            assert rest < 0.01 and miss < 0.01
        else:
            assert miss > 0.05
