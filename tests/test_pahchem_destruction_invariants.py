"""Invariants of carbon-skeleton loss and destruction (clean-up topic 6, A1): the books of ``destruction_rates`` (G-book),
its frozen key set (G-keys: ``gsd.pah_kernels`` raises on unknown keys), the inverse-Laplace channels' canonical
average (G-ilt), the RRKM channels against transition-state theory (G-c2h2), the top charge and the proton barrier
(G-top), and Léger+89's own numbers (G-Leger); on PAHdb v4.00's C22H14 (301), C24H12, C54H18 and C96H24, Kurucz 40 kK
cut at 13.6 eV, G0 1e2 and 1e4, n_H 1e4, n_e 1, T 500 K.

Ported from the topic's code-scan checks (results/pahchem/cleanup_2026-12/06-destruction/code, c02, c03, c05, c06).
"""
from dataclasses import replace

import numpy as np
import pytest

from pycalima.pahchem import dos, impact, rates
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import (C2H2_PERI_DFT, C2H2_PERI_DICATION, C2H2_PERI_NAMED, CARBON_LOSS, Environment,
                                      Params, c2h2_peri_channel)

NAMES = ("C22H14 (301)", "C24H12 (18)", "C54H18 (37)", "C96H24 (108)")
WINDOWS = {"all": (1.0, 1e4)}
G0S = (1e2, 1e4)
KB_EV = 8.617333262e-5
H_EV_S = 4.135667696e-15
#: the keys of ``destruction_rates`` that are not bare-skeleton channels (``gsd.pah_kernels._NOT_CHANNELS`` holds them):
#: frozen, since the GSD kernels raise on any other
FROZEN = {"C2H2", "explosions", "Cp", "Cp_atoms", "cr_beyond", "hot_beyond", "knockout", "events", "carbon"}
_CACHE = {}


def _env(g0):
    return Environment("pdr", g0, 1e4, 1.0, 500.0, 40000)


def _cache_dir():
    """The session's shared table cache (``v400_records.cache_dir``, clean-up topic 9, A1)."""
    import v400_records

    return v400_records.cache_dir()


def _raw(names=NAMES):
    if "lib" not in _CACHE:
        import v400_records

        _CACHE["lib"] = P.library_v400(v400_records.records())
    by = {m.name: m for m in _CACHE["lib"]}
    return [by[n] for n in names]


def _pop(branch):
    if branch not in _CACHE:
        p = Params() if branch == "charge_averaged" else replace(Params(), hydrogen_chain="joint", superh_levels=0)
        _CACHE[branch] = P.Population(_raw(), WINDOWS, params=p, cache_dir=_cache_dir())
    return _CACHE[branch]


def _books(pop, d):
    """(events, carbon) recomputed from the parts of ``destruction_rates``' output ``d`` (G-book)."""
    events, carbon = np.zeros(len(pop.library)), np.zeros(len(pop.library))
    for s, mol in enumerate(pop.library):
        nc_lost = {name: n for name, n, *_ in P.bare_channels(mol, pop.p)}
        parts = [k for k in d if k not in ("events", "carbon", "Cp_atoms")]
        events[s] = sum(d[k][s] for k in parts)
        carbon[s] = (sum(nc_lost.get(k, 0) * d[k][s] for k in parts) + 2.0 * d["C2H2"][s] + d["knockout"][s]
                     + mol.nc * (d["explosions"][s] + d["cr_beyond"][s] + d["hot_beyond"][s]) + d["Cp_atoms"][s])
    return events, carbon


# -- G-book, G-keys -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("branch", ["charge_averaged", "joint"])
@pytest.mark.parametrize("g0", G0S)
def test_destruction_books_close(branch, g0):
    """G-book: "events" = the sum of every part but "Cp_atoms" and "carbon" = sum n_C(channel) rate + 2 C2H2 + knockout
    + N_C (explosions + cr_beyond + hot_beyond) + Cp_atoms, both to 1e-12, in both branches; every part >= 0."""
    pop = _pop(branch)
    d = pop.destruction_rates(_env(g0))
    events, carbon = _books(pop, d)
    np.testing.assert_allclose(d["events"], events, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(d["carbon"], carbon, rtol=1e-12, atol=0.0)
    for k, v in d.items():
        assert np.all(v >= 0.0), k
    assert np.all(d["events"] > 0.0)


@pytest.mark.parametrize("branch", ["charge_averaged", "joint"])
@pytest.mark.parametrize("routing", ["fragmentation_chain", "grid_top", "hybrid"])
def test_destruction_books_close_with_passages(branch, routing):
    """G-book7 (clean-up topic 7, H3): with cosmic rays (zeta 1e-16) and thermal electrons and protons (1e5 K), the books
    close with the beyond passages' carbon c_b in place of N_C (cr_beyond + hot_beyond): events to 1e-12 as in G-book,
    and c_b (the carbon left over by the other parts) between 0 and N_C (cr_beyond + hot_beyond), equal to it under
    "grid_top" (every beyond passage leaves the grid) and, on the charge-averaged chain, to ``_beyond_carbon``, all to
    1e-12; the beyond passages are non-zero."""
    key = ("passages", branch, routing)
    if key not in _CACHE:
        p = Params(hot_gas=True, passage_multifragmentation=routing)
        if branch == "joint":
            p = replace(p, hydrogen_chain="joint", superh_levels=0)
        _CACHE[key] = P.Population(_raw(NAMES[1:3]), WINDOWS, params=p, cache_dir=_cache_dir())
    pop = _CACHE[key]
    env = Environment("hot", 1.0, 1.0, 1.0, 1e5, 40000, ions=(("H+", 1.0),), zeta_cr=1e-16)
    d = pop.destruction_rates(env)
    events, carbon = _books(pop, d)
    np.testing.assert_allclose(d["events"], events, rtol=1e-12, atol=0.0)
    beyond = d["cr_beyond"] + d["hot_beyond"]
    nc = np.array([m.nc for m in pop.library], float)
    c_b = d["carbon"] - (carbon - nc * beyond)
    assert np.all(beyond > 0.0) and np.all(c_b >= -1e-12 * d["carbon"])
    assert np.all(c_b <= nc * beyond + 1e-12 * d["carbon"])
    if routing == "grid_top":
        np.testing.assert_allclose(c_b, nc * beyond, rtol=0.0, atol=1e-12 * d["carbon"].max())
    if branch == "charge_averaged":
        np.testing.assert_allclose(c_b, pop._beyond_carbon(env), rtol=0.0, atol=1e-12 * d["carbon"].max())


@pytest.mark.parametrize("g0", G0S)
def test_destruction_key_set_is_frozen(g0):
    """G-keys: both branches return the frozen keys and the bare skeleton's channels (``bare_channels``) only, the same
    set; ``gsd.pah_kernels.carbon_split`` splits each molecule's joint observables."""
    from pycalima.gsd.pah_kernels import carbon_split

    env = _env(g0)
    ca, jt = _pop("charge_averaged"), _pop("joint")
    channels = {name for m in ca.library for name, *_ in P.bare_channels(m, ca.p)}
    assert set(ca.destruction_rates(env)) == FROZEN | channels
    assert set(jt.destruction_rates(env)) == set(ca.destruction_rates(env))
    assert set(ca.loss_rates(env)) == set(jt.loss_rates(env)) == {"C2H2", "Hp"}
    for W, mol in zip(jt.joint_state_observables(env), jt.library):
        assert set(W) - FROZEN - channels <= {"h2", "heating", "cooling", "absorbed", "Hp"}
        carbon_split(W, float(mol.nc), {name: n for name, n, *_ in P.bare_channels(mol, jt.p)})


# -- G-ilt, G-c2h2 --------------------------------------------------------------------------------------------------
def _ilt_entries():
    out = [(f"{key} {name}", a, e0) for key, (form, frags) in CARBON_LOSS.items() if form == "ilt"
           for name, (_, a, e0) in frags.items()]
    return out + [("fold", *P.BARE_FOLD)]


@pytest.mark.parametrize("entry", _ilt_entries(), ids=lambda e: e[0])
def test_inverse_laplace_canonical_average_is_arrhenius(entry):
    """G-ilt: every inverse-Laplace channel (Léger+89 eq. 8) on PAHdb's bare C24 at a 1 cm^-1 grain: the canonical
    average equals A exp(-E0/kT) within 1e-3 at 1500-4000 K."""
    _, a, e0 = entry
    f = np.sort(np.asarray(_raw(("C24H12 (18)",))[0].bare[0].freqs_cm, float))
    E, counts = dos.beyer_swinehart(f, 60.0 * dos.CM_PER_EV, 1.0)
    k = rates.inverse_laplace_arrhenius(E, counts, a, e0 * dos.CM_PER_EV)
    for T in (1500.0, 2500.0, 4000.0):
        assert rates.thermal_rate(E, counts, k, T) / (a * np.exp(-e0 / (KB_EV * T))) == pytest.approx(1.0, abs=1e-3)


def _lnq(freqs, T):
    return float(-np.sum(np.log(-np.expm1(-np.asarray(freqs) / (dos.KB_CM * T)))))


@pytest.mark.parametrize("channel, grain, tol", [("C2H2", 1.0, 0.03), ("C2H2", 0.5, 0.02), ("Hp", 1.0, 0.02)])
def test_rrkm_thermal_average_is_transition_state_theory(channel, grain, tol):
    """G-c2h2: the RRKM channels of ``loss_extras`` (C2H2, the C-C stretch removed; Hp, the H-loss transition state) on
    C22H14+'s modes, counted to 25 eV: <k>_RRKM = (kT/h) (Q_TS/Q) exp(-E0/kT) at 800-1500 K, within 2 %; for C2H2 on the
    loss grids' 1 cm^-1 grain within 3 % (0.976: the loose transition state's lowest mode, 9.6 cm^-1, is rounded to the
    grain; 0.99 at 0.5 cm^-1)."""
    mol = P.calibrate_thresholds(_raw(("C22H14 (301)",)), Params())[0]
    name, e0, ds, _, coord = next(c for c in P.loss_extras(mol, 1, mol.nh, Params()) if c[0] == channel)
    f = np.sort(np.asarray(mol.species[1].freqs_cm, float))
    ts = rates.transition_state_for_entropy(f, coord, ds, n_scaled=5)
    E, counts = dos.beyer_swinehart(f, 25.0 * dos.CM_PER_EV, grain)
    k = rates.rrkm(E, counts, ts, e0 * dos.CM_PER_EV, degeneracy=1.0)
    for T in (800.0, 1000.0, 1500.0):
        tst = KB_EV * T / H_EV_S * np.exp(_lnq(ts, T) - _lnq(f, T) - e0 / (KB_EV * T))
        assert rates.thermal_rate(E, counts, k, T) / tst == pytest.approx(1.0, abs=tol), (channel, T)


def test_loss_grid_c2h2_rate_matches_an_untilted_count():
    """G-c2h2 (grain): C110H30+'s C2H2 rate at 20 eV on the population's loss grid (1 cm^-1, tilted where the count
    would overflow) is within 3 % of the rate on an untilted 1 cm^-1 count (the soft transition-state modes are 2-10
    cm^-1 for N_C >= 30)."""
    p = Params()
    mol = P.calibrate_thresholds(_raw(("C110H30 (183)",)), p)[0]
    sp = mol.species[1]
    f = np.sort(np.asarray(sp.freqs_cm, float))
    a = np.asarray(sp.einstein_a, float)[np.argsort(np.asarray(sp.freqs_cm, float))]
    extra = [c for c in P.loss_extras(mol, 1, mol.nh, p) if c[0] == "C2H2"]
    cm, E, counts, beta = P._loss_grid(f, a, 45.0)
    pick = np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)
    i = int(np.argmin(np.abs(cm.energy_cm / dos.CM_PER_EV - 20.0)))
    k_grid = P._extra_rates(f, E, counts, pick, beta, extra)["C2H2"][i]
    E1, c1 = dos.beyer_swinehart(f, 21.0 * dos.CM_PER_EV, 1.0)
    _, e0, ds, deg, coord = extra[0]
    k1 = rates.rrkm(E1, c1, rates.transition_state_for_entropy(f, coord, ds, n_scaled=5), e0 * dos.CM_PER_EV,
                    degeneracy=deg)
    j = int(np.argmin(np.abs(E1 - cm.energy_cm[i])))
    assert k_grid / k1[j] == pytest.approx(1.0, abs=0.03)


# -- G-top, G-Leger -------------------------------------------------------------------------------------------------
def test_top_charge_is_monotone_and_pinned():
    """G-top: ``impact.coulomb_limit`` does not decrease over N_C 20-500, with the tops of its docstring (C96 19, C110 20,
    C150 24, C216 29, C400 40; Holm+11's rule C150 26, C216 32)."""
    from pycalima.models.dust_charge import disruption

    tops = [impact.coulomb_limit(n) for n in range(20, 501)]
    assert all(b >= a for a, b in zip(tops, tops[1:]))
    assert {n: impact.coulomb_limit(n) for n in (96, 110, 150, 216, 400)} == {96: 19, 110: 20, 150: 24, 216: 29, 400: 40}
    assert impact.coulomb_limit(150, disruption.HOLM11) == 26
    assert impact.coulomb_limit(216, disruption.HOLM11) == 32


def test_proton_barrier_bounded_and_falling_with_charge():
    """G-top: the proton-emission E0 of ``loss_extras`` (max(D, B, 0)) is >= 0 and does not rise with z along the
    extended ladders of C24H12, C54H18 and C96H24."""
    p = Params()
    for mol in P.calibrate_thresholds(_raw(("C24H12 (18)", "C54H18 (37)", "C96H24 (108)")), p):
        mol = P.extend_ladder(mol, p.disruption)
        e0 = [dict((c[0], c[1]) for c in P.loss_extras(mol, z, mol.nh, p))["Hp"] for z in mol.charges if z >= 1]
        assert min(e0) >= 0.0 and all(b <= a + 1e-12 for a, b in zip(e0, e0[1:])), (mol.name, e0)


def _leger_modes(n):
    """Léger+89 Table 1's dehydrogenated mode column, scaled to 3N - 6 modes (lit/scripts/leger_k.py)."""
    n2 = {1650: 5, 1550: 5, 1450: 9, 1350: 2, 1050: 3, 950: 9, 650: 7, 550: 7, 450: 5, 350: 9, 250: 1, 150: 4}
    s = 3 * n - 6
    out = [f for f, c in n2.items() for _ in range(int(round(c * s / 66.0)))]
    out += [650] * max(s - len(out), 0)
    return np.array(sorted(out[:s]), float)


def test_leger89_rates_reproduce_their_size_scale():
    """G-Leger: the "leger89" channels (C + C2 + C3) on Léger+89's own modes at U = 10 eV: within x3 of 1e-10 s^-1 at
    N_C 26 and <= 1e-12 s^-1 at N_C 30 (their critical size for survival)."""
    form, frags = CARBON_LOSS["leger89"]
    k = {}
    for n in (26, 30):
        E, counts = dos.beyer_swinehart(_leger_modes(n), 10.5 * dos.CM_PER_EV, 1.0)
        i = int(np.argmin(np.abs(E - 10.0 * dos.CM_PER_EV)))
        k[n] = sum(rates.inverse_laplace_arrhenius(E, counts, a, e0 * dos.CM_PER_EV)[i] for _, a, e0 in frags.values())
    assert 1e-10 / 3 <= k[26] <= 3e-10
    assert k[30] <= 1e-12


# -- G-Cp (EUV; megatron) -------------------------------------------------------------------------------------------
@pytest.mark.slow
def test_cp_and_explosions_on_the_fractions_of_the_states_that_take_them():
    """G-Cp (clean-up topic 6, C2): in an EUV cell with two charge solves (``_two_solves``), past an emission-limited
    top (C150H30) "Cp" = f(N_H = 0) sum_z f_deh past(z) to 1e-12 and "Cp_atoms" >= "Cp" >= 0; past a thermodynamic top
    (C24H12) "explosions" = sum_z f_mix past(z), f_mix = p(N_H0) f + (1 - p(N_H0)) f_deh, to 1e-12."""
    pop = P.Population(_raw(("C24H12 (18)", "C150H30 (612)")), WINDOWS, cache_dir=_cache_dir())
    ne = 1e4 * 100.0 / 1e6
    env = Environment("euv", 1e4, 1.0, ne, 1e4, 40000, field_e_max_ev=100.0, ions=(("H+", ne),))
    assert pop._two_solves(env) and pop._routed().tolist() == [False, True]
    d = pop.destruction_rates(env)
    f, fd = pop.charge_matrix(env), pop._charge_deh(env)
    past = pop._past_top(env, pop._single_up(env))[0]
    p0, p = pop._bare_share(env), pop.intact_fractions(env)
    assert d["Cp"][1] == pytest.approx(p0[1] * (fd[1] * past[1]).sum(), rel=1e-12, abs=0.0)
    assert d["Cp_atoms"][1] >= d["Cp"][1] > 0.0
    mix = p[0] * f[0] + (1.0 - p[0]) * fd[0]
    assert d["explosions"][0] == pytest.approx((mix * past[0]).sum(), rel=1e-12, abs=0.0)
    assert d["Cp"][0] == 0.0 and d["explosions"][1] == 0.0


def test_fission_barrier_is_the_disruption_laws():
    """G-const (clean-up topic 6, G1): ``impact.FISSION_BARRIER`` is ``disruption.HOLM11_BARRIER``, one definition."""
    from pycalima.models.dust_charge import disruption

    assert impact.FISSION_BARRIER is disruption.HOLM11_BARRIER
    assert not hasattr(impact, "COLD_CHARGE_PER_C")


def test_fold_starts_at_c66():
    """D-3 (the user's D5): folding into a cage is a bare-skeleton channel from N_C 66 (Zhen+14: planar C60H20+ does not
    fold), none below; the other channels do not depend on N_C."""
    p = Params()
    names = lambda nc: [c[0] for c in P.bare_channels(type("M", (), {"nc": nc})(), p)]     # noqa: E731
    assert P.BARE_FOLD_MIN_NC == 66
    assert "fold" not in names(60) and "fold" not in names(65) and "fold" in names(66)
    assert [n for n in names(66) if n != "fold"] == names(65)


# -- B1/B2: the deep states' C2H2 (G-cover, G-mono) --------------------------------------------------------------------
CATA = ("C22H14 (301)", "C32H18 (535)")


def _cata():
    if "cata" not in _CACHE:
        _CACHE["cata"] = P.Population(_raw(CATA), WINDOWS, cache_dir=_cache_dir())
    return _CACHE["cata"]


def test_deep_table_round_trips_the_basis_ladder():
    """``deep_c2h2_table`` on the ladder's own members N_H0-2 and N_H0-3 (C22H14+ and ++) reproduces the bases' C2H2
    tables (``Population._ladders``) to 1e-12: the deep members are built as the ladder is."""
    pop = _cata()
    shape = P.field_shape(_env(1e3))
    lad = pop._ladders(shape)[2]
    mol = pop.library[0]
    for z in (1, 2):
        inp = P._deep_inputs(mol, z, shape, pop.de_cm, pop.e_max_cm, pop.p)
        solo = mol.edges.get("solo", 0)
        members = []
        for k in (2, 3):
            n = mol.nh - k
            sp = mol.species[z].stripped(n)
            members.append((np.asarray(sp.freqs_cm, float), np.asarray(P._einstein_a(sp, pop.p), float), n,
                            bool(k % 2 == 0 and n > solo), P.loss_extras(mol, z, n, pop.p)))
        got = P.deep_c2h2_table(**(inp | {"members": tuple(members)}))
        np.testing.assert_allclose(got, lad[0, z - pop.zmin, 2:4], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("g0", (1e2, 1e3))
def test_deep_states_lose_c2h2(g0, monkeypatch):
    """G-cover (clean-up topic 6, B1, the user's D1 with explicit tables): the deep members N_H = 2 ... N_H0-4 add their
    own C2H2 (``_deep_c2h2_losses``): "C2H2" exceeds the same rate with them zeroed by exactly their term, which is >= the
    deep states' share f(deep) x their smallest charge-weighted table rate; where they hold >= 25 % of the chain
    (C22H14 at G0 1e2 and 1e3, C32H18 at 1e3) they give >= half of it (measured 0.80, 1.00, 1.00; review R4: the earlier
    bound on the emitting members passed with the deep term removed). N_H = 0 and 1 carry an explicit zero; the joint
    chain at superh 0 (threshold shifts "none") agrees within 10 % (G-AD6)."""
    env = _env(g0)
    pop = _cata()
    c2 = pop.loss_rates(env)["C2H2"]
    dlc = pop._deposit_losses(env)[2]
    term = pop._deep_c2h2_losses(env, dlc)
    fd = pop._charge_deh(env)
    deep = pop._deep_c2h2(env)
    with monkeypatch.context() as m:
        m.setattr(pop, "_deep_c2h2_losses", lambda e, d: np.zeros(len(pop.library)))
        bare = pop.loss_rates(env)["C2H2"]
    assert np.all(np.abs((c2 - bare) - term) <= 1e-8 * c2 + 1e-6 * term), (c2 - bare, term)   # summation round-off
    for s, (p, mol) in enumerate(zip(pop._chain_distributions(env), pop.library)):
        assert np.all(deep[s][:, :2] == 0.0) and np.all(deep[s][:, mol.nh - 3:] == 0.0)
        mem = np.arange(2, mol.nh - 3)
        f_deep = float(np.sum(np.asarray(p)[mem]))
        k_min = min(float(fd[s] @ deep[s][:, n]) for n in mem)
        assert c2[s] > bare[s] and term[s] >= f_deep * k_min > 0.0, (mol.name, term[s], f_deep * k_min)
        if f_deep >= 0.25:
            assert term[s] >= 0.5 * c2[s], (mol.name, term[s], c2[s])
    pc = replace(Params(), threshold_shifts="none")
    a = P.Population(_raw(CATA), WINDOWS, params=pc).destruction_rates(env)
    j = P.Population(_raw(CATA), WINDOWS, params=replace(pc, hydrogen_chain="joint", superh_levels=0)).destruction_rates(env)
    for k in ("events", "carbon"):
        np.testing.assert_allclose(j[k], a[k], rtol=0.10)


def test_catacondensed_destruction_rises_through_the_deep_states():
    """G-mono where the deep states hold the molecule (clean-up topic 6, B1): "events" and "carbon" of C22H14 (G0 1e2 -
    2e3) and C32H18 (G0 1e2 - 3e3) do not fall as G0 rises (before: C32H18 fell x4000 between G0 5e2 and 2.5e3). Beyond, at
    the final defaults (235039c), C22H14 dips and recovers (1.59e-6 at G0 2e3, 1.25e-6 at 1e4, 3.19e-6 at 1e5; the
    deepest dip on the 31-node sweep, x1.44, is 3.2e3 -> 2e4) and C32H18 falls x12.6 from 3e3 to 1e5, as the chain
    strips it to the bare skeleton, whose carbon loss is slower than the deep states' C2H2 (UNRESOLVED U44)."""
    pop = _cata()
    g0s = np.geomspace(1e2, 3e3, 9)
    ev = np.array([pop.destruction_rates(_env(g))["events"] for g in g0s])
    ca = np.array([pop.destruction_rates(_env(g))["carbon"] for g in g0s])
    upto = {0: g0s <= 2e3, 1: g0s <= 3e3}
    for s, sel in upto.items():
        assert np.all(np.diff(ev[sel, s]) >= 0.0) and np.all(np.diff(ca[sel, s]) >= 0.0), (s, ev[:, s])


# -- D-1/D-2: the bare skeleton's IR (G-bareIR) -------------------------------------------------------------------------
HC_K = 1.4387769


def _power(sp, T=800.0):
    f, a = np.asarray(sp.freqs_cm, float), np.asarray(sp.einstein_a, float)
    return float(np.sum(a * f / np.expm1(HC_K * f / T)))


def test_bare_ir_laws_reproduce_their_fits():
    """G-bareIR (ii): BARE_IR_LAW and BARE_IR_LAW_CATION are the fits of ln R(800 K) on ln N_C over PAHdb v4.00's pairs
    (bare skeleton over its parent's stripped(0); 175 neutral, 18 cation pairs), coefficients within 1 %."""
    import v400_records
    from pycalima.pahchem import ames_suite

    recs = v400_records.records()
    bare = {}
    for r in recs:
        if r["pure_ch"] and r["nh"] == 0 and r.get("carbon_graph") and r["uid"] is not None:
            bare.setdefault(r["carbon_graph"], {}).setdefault(r["charge"], r)
    for z, law, n_pairs in ((0, P.BARE_IR_LAW, 175), (1, P.BARE_IR_LAW_CATION, 18)):
        rows = []
        for r in recs:
            if (r["pure_ch"] and r["nh"] > 0 and r["charge"] == z and z in bare.get(r.get("carbon_graph"), {})
                    and r["n_ch2"] == 0 and r["n_ch3"] == 0):
                try:
                    st = ames_suite.species_from_record(r, "parent").stripped(0)
                except ValueError:
                    continue
                rows.append((r["nc"], _power(ames_suite.species_from_record(bare[r["carbon_graph"]][z], "b")) / _power(st)))
        a = np.array(rows)
        b, ln_a = np.polyfit(np.log(a[:, 0]), np.log(a[:, 1]), 1)
        assert len(a) == n_pairs
        assert np.exp(ln_a) == pytest.approx(law[0], rel=0.01) and b == pytest.approx(law[1], rel=0.01)


@pytest.mark.parametrize("name", ["C24H12 (18)", "C54H18 (37)", "C96H24 (108)"])
def test_bare_substitute_within_x3_of_pahdb(name):
    """G-bareIR (i): without PAHdb's bare skeleton (``bare_species`` of the molecule with ``bare`` removed), the bare
    skeleton's carbon loss at z 0 and +1 (+2 for C96) is within x3 of PAHdb's own at G0 1e2-1e5 (Kurucz 40 kK cut at
    13.6 eV). In-sample for the cations: these skeletons are in BARE_IR_LAW_CATION's fit."""
    p = Params()
    mol = P.extend_ladder(P.calibrate_thresholds(_raw((name,)), p)[0], p.disruption)
    sub = replace(mol, bare=None, _cache={})
    shape = P.field_shape(_env(1e3))
    nodes = P.g0_nodes(shape)
    idx = [int(np.argmin(np.abs(np.log(nodes / g)))) for g in (1e2, 1e3, 1e4, 1e5)]
    for z in [z for z in sorted(mol.bare) if z in mol.charges]:
        carbon = []
        for m in (mol, sub):
            t = P.bare_loss_table(**P._bare_inputs(m, z, shape, 100.0, p.e_max_ev * dos.CM_PER_EV, p))
            carbon.append(np.array([sum(t[c][i] * n for c, n in (("C", 1), ("C2", 2), ("C3", 3))) for i in idx]))
        r = carbon[1] / carbon[0]
        assert np.all((r > 1 / 3) & (r < 3)), (name, z, r)


# -- E2: the pericondensed C2H2 channel (G-c2h2) -----------------------------------------------------------------------
def test_pericondensed_c2h2_channel_is_tst_and_slower_than_the_end_ring():
    """E2 (the user's D3): C24H12+ and ++ (no quartet H) carry "C2H2" with ``Params.c2h2_peri``'s E0 and dS (the "dft"
    default, topic 7 follow-up 2: 8.05 eV / 70 at z +1, 7.05 / 53.6 at +2), degeneracy 1, neutral and anion none; on C24H12+'s modes its RRKM thermal average is TST within 2 % at 800-1500 K
    (0.5 cm^-1 grain), and at a fixed E (10-30 eV) its k(E) lies below the end-ring channel's (4.50 eV, same dS) on the
    same modes; with ``c2h2_peri=None`` the channel is gone."""
    p = Params()
    mol = P.calibrate_thresholds(_raw(("C24H12 (18)",)), p)[0]
    ch = {z: {c[0]: c for c in P.loss_extras(mol, z, mol.nh, p)} for z in mol.charges}
    assert "C2H2" not in ch[0] and "C2H2" not in ch[-1]
    assert ch[1]["C2H2"][1:4] == (8.05, 70.0, 1.0) and ch[2]["C2H2"][1:4] == (7.05, 53.6, 1.0)
    assert all(c[0] != "C2H2" for c in P.loss_extras(mol, 1, mol.nh, replace(p, c2h2_peri=None)))
    _, e0, ds, deg, coord = ch[1]["C2H2"]
    f = np.sort(np.asarray(mol.species[1].freqs_cm, float))
    ts = rates.transition_state_for_entropy(f, coord, ds, n_scaled=5)
    E, counts = dos.beyer_swinehart(f, 30.0 * dos.CM_PER_EV, 0.5)
    k = rates.rrkm(E, counts, ts, e0 * dos.CM_PER_EV, degeneracy=deg)
    for T in (800.0, 1000.0, 1500.0):
        tst = KB_EV * T / H_EV_S * np.exp(_lnq(ts, T) - _lnq(f, T) - e0 / (KB_EV * T))
        assert rates.thermal_rate(E, counts, k, T) / tst == pytest.approx(1.0, abs=0.02), T
    k_end = rates.rrkm(E, counts, ts, p.c2h2_loss[0] * dos.CM_PER_EV, degeneracy=deg)
    sel = (E >= 10.0 * dos.CM_PER_EV) & (E <= 30.0 * dos.CM_PER_EV)
    assert np.all(k[sel] < k_end[sel])



# -- topic 7 follow-up 2: the DFT size law of the pericondensed C2H2 (the user's decision of 2026-12-23) ---------------
def test_c2h2_peri_dft_law_anchors_continuity_and_charges():
    """"dft": the anchors exact (C16 7.60 eV / 80, C24 8.05 / 70), held outside them, continuous and monotone in N_C
    between them (E0 up, dS down, steps of 1/8 of the span), z >= +2 C2H2_PERI_DICATION (7.05 / 53.6) at every N_C."""
    (n1, e1, s1), (n2, e2, s2) = C2H2_PERI_DFT
    assert c2h2_peri_channel(n1, 1, "dft") == (e1, s1) == (7.60, 80.0)
    assert c2h2_peri_channel(n2, 1, "dft") == (e2, s2) == (8.05, 70.0)
    assert c2h2_peri_channel(10, 1, "dft") == (e1, s1) and c2h2_peri_channel(384, 1, "dft") == (e2, s2)
    v = np.array([c2h2_peri_channel(n, 1, "dft") for n in range(n1, n2 + 1)])
    assert np.all(np.diff(v[:, 0]) > 0.0) and np.all(np.diff(v[:, 1]) < 0.0)
    d = np.diff(v, axis=0)
    np.testing.assert_allclose(d, np.broadcast_to(d[0], d.shape), rtol=1e-9, atol=0.0)    # linear: equal steps
    for n in (10, 16, 20, 24, 54, 384):
        for z in (2, 3, 5):
            assert c2h2_peri_channel(n, z, "dft") == C2H2_PERI_DICATION == (7.05, 53.6)


def test_c2h2_peri_tuple_and_named_values():
    """The tuple form gives (E0 at z +1 or at z >= +2, dS) as before 2026-12-23, on any N_C; "trinquier17" is the topic-6
    tuple and "fit_b" the ad hoc one; ``loss_extras`` carries them unchanged (degeneracy 1, 1600 cm^-1); an unknown name
    raises; None is off."""
    t = (7.35, 6.93, 53.6)
    for n in (16, 24, 54):
        assert c2h2_peri_channel(n, 1, t) == (7.35, 53.6) and c2h2_peri_channel(n, 3, t) == (6.93, 53.6)
    assert C2H2_PERI_NAMED == {"trinquier17": (7.86, 7.05, 53.6), "fit_b": (7.86, 7.05, 135.0)}
    for name, tup in C2H2_PERI_NAMED.items():
        assert all(c2h2_peri_channel(54, z, name) == c2h2_peri_channel(54, z, tup) for z in (1, 2))
    mol = P.calibrate_thresholds(_raw(("C54H18 (37)",)), Params())[0]
    for v, z in ((t, 1), (t, 2), ("trinquier17", 1), ("fit_b", 2), ("dft", 1)):
        c = {x[0]: x for x in P.loss_extras(mol, z, mol.nh, replace(Params(), c2h2_peri=v))}["C2H2"]
        assert c == ("C2H2", *c2h2_peri_channel(mol.nc, z, v), 1.0, 1600.0)
    assert c2h2_peri_channel(24, 1, None) is None
    with pytest.raises(ValueError):
        c2h2_peri_channel(24, 1, "dft_b3lyp")


#: the DFT k_eff(E) [s^-1] of C2H2 loss (quantum, B3LYP symmetric-path VTST, pre-equilibrated with Trinquier's wells)
#: at 15, 20, 25, 30, 35, 40 eV: pyrene+ and coronene+ (clean-up topic 7, routing/dft/REPORT.md sections P and C;
#: its keff_pyr1.npz / keff_cor1.npz)
DFT_KEFF_EV = (15.0, 20.0, 25.0, 30.0, 35.0, 40.0)
DFT_KEFF = {16: (227.0, 4.78e6, 6.45e8, 1.80e10, 1.86e11, 9.94e11),
            24: (3.66e-5, 16.7, 3.06e4, 3.37e6, 6.39e7, 5.59e8)}


def test_c2h2_peri_dft_law_reproduces_the_dft_keff():
    """The gate of topic 7 follow-up 2: pahchem's RRKM (PAHdb v4.00 modes, pyrene+ UID 360 and coronene+ UID 18, the
    loss grid's tilted counts, ``loss_extras``' transition state and degeneracy) with the "dft" law reproduces the DFT
    k_eff at 15-40 eV: rms of log10(k / k_DFT) within 0.2 dex. The fits' own rms over 12-40 eV is 0.149 / 0.166 dex;
    the old channel (7.86 / 53.6) misses by 1.7 / 0.5 dex. Each point within 0.4 dex."""
    import v400_records
    from pycalima.pahchem import ames_suite

    rec = next(r for r in v400_records.records() if r["uid"] == 360)
    pyr = ames_suite.species_from_record(rec, "PAHdb v4.00 UID 360").freqs_cm
    cor = P.calibrate_thresholds(_raw(("C24H12 (18)",)), Params())[0].species[1].freqs_cm
    e = np.array(DFT_KEFF_EV)
    for nc, freqs in ((16, pyr), (24, cor)):
        f = np.sort(np.asarray(freqs, float))
        top = P.LOSS_E_MAX_EV * dos.CM_PER_EV + 200.0
        beta = dos.count_tilt(f, top)
        E, counts = dos.beyer_swinehart(f, top, beta=beta)
        e0, ds = c2h2_peri_channel(nc, 1, "dft")
        k = rates.rrkm(E, counts, rates.transition_state_for_entropy(f, 1600.0, ds, n_scaled=5), e0 * dos.CM_PER_EV,
                       degeneracy=1.0, beta=beta)
        r = np.log10(np.interp(e * dos.CM_PER_EV, E, k) / np.array(DFT_KEFF[nc]))
        assert np.sqrt(np.mean(r ** 2)) < 0.2 and np.all(np.abs(r) < 0.4), (nc, r)

# -- D9: opt-in bare-skeleton RF ----------------------------------------------------------------------------------------
def test_bare_rf_is_opt_in_and_cools():
    """D9 (the user's decision, opt-in): with ``Params.bare_rf`` off the bare tables' inputs and disk keys are those of
    before (no "rf_levels"); on, one level of k_F = 1e7 s^-1 at 2 eV (Léger+88 eq. 3), its own key, and less carbon lost
    per 13.6 eV deposit by bare C24 (PAHdb) than without."""
    from pycalima.pahchem import cooling

    p0, p1 = Params(), replace(Params(), bare_rf=True)
    mol = P.calibrate_thresholds(_raw(("C24H12 (18)",)), p0)[0]
    shape = P.field_shape(_env(1e3))
    i0 = P._bare_inputs(mol, 0, shape, 100.0, p0.e_max_ev * dos.CM_PER_EV, p0)
    i1 = P._bare_inputs(mol, 0, shape, 100.0, p0.e_max_ev * dos.CM_PER_EV, p1)
    assert "rf_levels" not in i0 and P._bare_key(i0) != P._bare_key(i1)
    (e_cm, f), = P.bare_rf_levels(p1)
    assert e_cm == pytest.approx(2.0 * dos.CM_PER_EV) and cooling.RF_A_PER_F * e_cm**2 * f == pytest.approx(1e7)
    sp = P.bare_species(mol, 0)
    ch = P.bare_channels(mol, p0)
    out = []
    for rf in ((), P.bare_rf_levels(p1)):
        e, Y = P.bare_event_yields(sp.freqs_cm, P._einstein_a(sp, p0), ch, 30.0, rf)
        out.append(sum(n * np.interp(13.6 * dos.CM_PER_EV, e, Y[c]) for c, n, *_ in ch))
    assert 0.0 < out[1] < out[0]


# -- F-2/F-3: BaselineModel and the RAMSES export (G-BM) -----------------------------------------------------------------
def _v400():
    import v400_records

    return v400_records.records()


def test_pahdb_bare_skeletons_by_charge():
    """F-3: ``export_pah_tables.pahdb_bare_skeletons`` takes PAHdb v4.00's bare skeletons of a parent's framework by
    charge, those ``library_v400`` attaches (C96H24: UIDs 708, 709, 710 at 0, +1, +2; C24H12 and C54H18 at 0, +1)."""
    from pycalima.pahchem.export_pah_tables import PARENT_UIDS, pahdb_bare_skeletons

    recs = _v400()
    assert {z: u for z, (u, _) in pahdb_bare_skeletons(PARENT_UIDS[96], recs).items()} == {0: 708, 1: 709, 2: 710}
    for nc, name in ((24, "C24H12 (18)"), (54, "C54H18 (37)"), (96, "C96H24 (108)")):
        skel = pahdb_bare_skeletons(PARENT_UIDS[nc], recs)
        mol = _raw((name,))[0]
        assert sorted(skel) == sorted(mol.bare)
        for z, (_, sp) in skel.items():
            assert sp.nh == 0 and sp.nc == nc and np.array_equal(sp.freqs_cm, mol.bare[z].freqs_cm)


def test_pahdb_bare_skeletons_name_the_missing_xml(monkeypatch):
    """F-3: without PAHdb v4.00 the export raises a FileNotFoundError naming the XML file."""
    from pycalima._datasets import DatasetUnavailable
    from pycalima.pahchem import ames_suite
    from pycalima.pahchem.export_pah_tables import PAHDB_XML, pahdb_bare_skeletons

    def missing(*_):
        raise DatasetUnavailable("not installed")
    monkeypatch.setattr(ames_suite, "xml_path", missing)
    with pytest.raises(FileNotFoundError, match=PAHDB_XML.replace(".", r"\.")):
        pahdb_bare_skeletons(108)


@pytest.mark.parametrize("name, key", [("C24H12 (18)", "C24"), ("C54H18 (37)", "C54"), ("C96H24 (108)", "C96")])
def test_baseline_carbon_loss_matches_the_population(name, key):
    """G-BM (i) (F-2, the user's D6): BaselineModel.carbon_loss_rates on PAHdb's bare skeletons by charge, fold included
    (C96), against the population's bare tables at z 0 and +1 (G0 1e3, Kurucz 40 kK cut at 13.6 eV): within 2 %
    (measured 0.994-0.998 with the population's thresholds). Since clean-up topic 9 (G2, C19) BaselineModel takes the
    ladder's thresholds itself (``LADDER_THRESHOLDS``, the bare skeleton at the intact one); with Andrews+16's own (C96
    6.46 / 9.56 eV at N_H = 0 against the ladder's 6.01 / 7.86) the neutral ran x1.21-1.47 high.
    (Compared as ratios: ``pytest.approx``'s default abs tolerance, 1e-12, would pass any rate of 1e-24.)"""
    from pycalima.pahchem.baseline import BaselineModel
    from pycalima.pahchem.export_pah_tables import PARENT_UIDS, pahdb_bare_skeletons

    mol = _raw((name,))[0]
    pop = P.Population([mol], WINDOWS, cache_dir=_cache_dir())
    env = _env(1e3)
    shape = P.field_shape(env)
    stack = {c: pop._interp_g0(t, env.g0, shape) for c, t in pop._bare_stack(shape).items()}
    bare = {z: sp for z, (_, sp) in pahdb_bare_skeletons(PARENT_UIDS[mol.nc], _v400()).items()}
    r = BaselineModel(key, mol.species[0], Params()).carbon_loss_rates(env, bare)
    channels = P.bare_channels(mol, pop.p)
    assert any(c[0] == "fold" for c in channels) == (mol.nc >= 66)
    for z in (0, 1):
        want = sum(n * stack[c][0, z - pop.zmin] for c, n, *_ in channels)
        assert want > 0.0
        assert abs(r[z] / want - 1.0) < 0.02, (z, r[z], want)


def test_baseline_thresholds_are_the_population_ladder():
    """``baseline.LADDER_THRESHOLDS`` (BaselineModel's thresholds at N_H0, clean-up topic 9 G2) are the population's
    calibrated ladder of the three parents (``state_threshold``, the top one ``top_threshold``) to their 4 decimals."""
    from pycalima.pahchem.baseline import LADDER_THRESHOLDS, BaselineModel

    for name, key in (("C24H12 (18)", "C24"), ("C54H18 (37)", "C54"), ("C96H24 (108)", "C96")):
        mol = P.calibrate_thresholds(_raw((name,)))[0]
        bm = BaselineModel(key, None, Params())
        for z, ip in LADDER_THRESHOLDS[key].items():
            assert ip == pytest.approx(float(P.state_threshold(mol, z)), abs=5e-5), (name, z)
            assert bm.ionisation_energy(z, mol.nh) == ip
