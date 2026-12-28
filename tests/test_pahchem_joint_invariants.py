"""Invariants of the joint (Z, N_H) chain (``Params.hydrogen_chain = "joint"``; clean-up topic 5b, A1): the H budget per
molecule with Eley-Rideal counted once, the observable weights against the public functions, and the banded GTH solve
against a 200-digit dense solve; on PAHdb v4.00's C24H12, C54H18 and C96H24 on the cold-limit ladder, in four cells,
with the default super-H chemistry ("andrews16", 4 levels) and the deep one (8 levels).

Ported from the topic's code-scan checks (results/pahchem/cleanup_2026-12/05b-joint-superh/code, c03, c06, c10b).
"""
from dataclasses import replace

import numpy as np
import pytest

from pycalima.pahchem import hydrogen_observables as ho
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

NAMES = ("C24H12 (18)", "C54H18 (37)", "C96H24 (108)")
WINDOWS = {"all": (1.0, 1e4)}
#: the code scan's cells (c03): NGC 7023's PDR, translucent gas, topic 4's dense cell, and the Orion Bar's shielded side
CELLS = {
    "NGC7023 PDR": Environment("NGC7023 PDR", 2600.0, 2e4, 3.2, 500.0, None, ions=(("C+", 2.8),)),
    "translucent": Environment("t", 0.1, 500.0, 0.07, 50.0, None, ions=(("C+", 0.07), ("Mg+", 1e-3))),
    "dense (topic 4)": Environment("dense", 1e-2, 1e3, 1e-2, 50.0, None, ions=(("C+", 1e-2),)),
    "orion_shielded": Environment("b", 5.0, 5e3, 0.7, 100.0, None),
}
CHAINS = {"andrews16 K4": dict(hydrogen_chain="joint"),
          "deep K8": dict(hydrogen_chain="joint", superh_chemistry="deep", superh_levels=8)}
_CACHE = {}


def _cache_dir():
    """The session's shared table cache (``v400_records.cache_dir``, clean-up topic 9, A1)."""
    import v400_records

    return v400_records.cache_dir()


def _raw(names=NAMES):
    if "lib" not in _CACHE:
        import v400_records

        _CACHE["lib"] = P.library_v400(v400_records.records())
    return [m for m in _CACHE["lib"] if m.name in names]


def _pop(params):
    key = ("pop", params)
    if key not in _CACHE:
        _CACHE[key] = P.Population(_raw(), WINDOWS, params=params, cache_dir=_cache_dir())
    return _CACHE[key]


def h_budget(net, F):
    """{"net", "uptake", "atoms", "protons", "h2", "er"} [H s^-1]: sum dN_H x flux, the H taken up (dN_H > 0), and the H
    released as atoms, in protons, in photolytic H2 (two each) and by Eley-Rideal abstraction (one H of the molecule
    each, the other from the gas). A sequential event (clean-up topic 8, E2) of n H with h H2 releases h H2 and
    n - 2h atoms."""
    out = dict.fromkeys(("net", "uptake", "atoms", "protons", "h2", "er"), 0.0)
    for p in net.processes:
        flux = float((F * p.rate).sum())
        out["net"] += p.dnh * flux
        if p.dnh > 0:
            out["uptake"] += p.dnh * flux
        elif p.dnh < 0:
            if p.name.startswith("Eley-Rideal"):
                assert p.dnh == -1 and p.h2_released == 1
                out["er"] += flux
            elif "proton" in p.name:
                assert p.h2_released == 0
                out["protons"] += -p.dnh * flux
            else:
                assert -p.dnh >= 2 * p.h2_released
                out["h2"] += p.h2_released * flux
                out["atoms"] += (-p.dnh - 2 * p.h2_released) * flux
    return out


@pytest.mark.parametrize("chain", list(CHAINS))
@pytest.mark.parametrize("cell", list(CELLS))
def test_joint_h_budget_counts_er_once(chain, cell):
    """In the steady state every molecule's H budget closes: sum dN_H x flux = 0, and the H taken up (H addition,
    associative detachment) leaves as atoms, protons, two per photolytic H2 and ONE per Eley-Rideal H2, whose second
    H comes from the gas (code scan F15)."""
    pop = _pop(replace(Params(), **CHAINS[chain]))
    env = CELLS[cell]
    for mol, net in zip(pop.library, pop.joint_networks(env)):
        F = net.steady_state_closed()
        b = h_budget(net, F)
        assert b["uptake"] > 0.0, mol.name
        assert abs(b["net"]) <= 1e-12 * b["uptake"], mol.name
        out = b["atoms"] + b["protons"] + 2.0 * b["h2"] + b["er"]
        assert out == pytest.approx(b["uptake"], rel=1e-12), mol.name
        assert net.h2_formation_rate(F) == pytest.approx(b["h2"] + b["er"], rel=1e-12), mol.name


@pytest.mark.parametrize("chain", list(CHAINS))
@pytest.mark.parametrize("cell", list(CELLS))
def test_joint_observables_equal_public_functions(chain, cell):
    """``hydrogen_observables.steady_observables`` (the weights of ``joint_state_observables`` on the networks' steady
    state) gives Population's public functions to round-off: heating, cooling, h2, carbon, the shares and <N_H>."""
    pop = _pop(replace(Params(), **CHAINS[chain]))
    env = CELLS[cell]
    o = ho.steady_observables(pop, env)
    sm = pop.hydrogenation_summary(env)
    nh0 = np.array([m.nh for m in pop.library])
    exact = {"heating": pop.photoelectric_heating(env)[0], "cooling": pop.recombination_cooling(env)[0],
             "carbon": pop.destruction_rates(env)["carbon"], "h2": sm["h2"], "superh": sm["superh"],
             "at_cap": sm["at_cap"], "intact": sm["intact"], "bare": sm["bare"], "n_h": sm["x"] * nh0}
    for k, v in exact.items():
        assert o[k] == pytest.approx(v, rel=1e-12, abs=1e-300), k
    assert o["dehydrogenated"] + o["bare"] == pytest.approx(sm["dehydrogenated"], rel=1e-12, abs=1e-300)


@pytest.mark.slow
@pytest.mark.parametrize("lp, span", [("cold", 1e-100), ("sequential", 1e-80)])
def test_joint_gth_matches_mpmath(lp, span):
    """The banded GTH solve (``PAHNetwork.steady_state_closed``) of C54H18's deep chain (8 levels) in the dense cell,
    whose shares span 1e-118 ... 1 with cold products (1e-90 ... 1 with the sequential default; review R2-L2), against a
    200-digit dense LU solve of the same closed class: ln F within 1e-10 (the code scan found 1.4e-14; a float64 dense
    solve is off by x2400 there)."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 200
    pop = P.Population(_raw(("C54H18 (37)",)), WINDOWS, params=replace(Params(loss_products=lp), **CHAINS["deep K8"]), cache_dir=_cache_dir())
    net, = pop.joint_networks(CELLS["dense (topic 4)"])
    F = net.steady_state_closed()
    R = net.transition_matrix()
    keep = np.nonzero(F.ravel() > 0)[0]
    Rk = R[np.ix_(keep, keep)]
    n = len(keep)
    Q = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            if i != j and Rk[i, j]:
                Q[j, i] += mp.mpf(Rk[i, j])
                Q[i, i] -= mp.mpf(Rk[i, j])
    big = int(np.argmax(F.ravel()[keep]))
    for j in range(n):
        Q[big, j] = 1
    b = mp.matrix(n, 1)
    b[big] = 1
    ref = np.array([float(v) for v in mp.lu_solve(Q, b)])
    got = F.ravel()[keep]
    ok = ref > 1e-300
    assert ref[ok].min() < span
    assert np.max(np.abs(np.log(got[ok]) - np.log(ref[ok]))) <= 1e-10


# -- the anions' H uptake (clean-up topic 5b, B1 and B2; the user's D1) ------------------------------------------------
def _process(net, name):
    return next(p.rate for p in net.processes if p.name == name)


def test_joint_anion_uptake_below_nh0_is_ad_only():
    """Below N_H0 a joint-chain anion takes up H by associative detachment alone (Demarais+12; clean-up topic 5a D1, 5b
    B1), under every ``anion_h_addition``: its row of "H addition" is 0 there and its dN_H = +1 rate is
    ASSOCIATIVE_DETACHMENT n(H)."""
    env = CELLS["NGC7023 PDR"]
    for rule in ("none", "as_neutral", "scaled"):
        pop = _pop(replace(Params(), hydrogen_chain="joint", anion_h_addition=rule))
        for mol, net in zip(pop.library, pop.joint_networks(env)):
            a = net.charges.index(-1)
            up = sum((p.rate[a] for p in net.processes if p.dnh > 0), np.zeros(len(net.nh_values)))
            assert np.all(_process(net, "H addition")[a, :mol.nh] == 0.0)
            assert np.allclose(up[:mol.nh], P.ASSOCIATIVE_DETACHMENT * env.n_h, rtol=1e-14, atol=0.0)


def test_joint_anion_rule_options():
    """Above N_H0 the anions add H by ``anion_h_addition``: "none" (the default) not at all, "as_neutral" at the
    neutral's rate over the neutral's barrier, "scaled" at ANION_SCALED_ADDITION (0.07) of it; the rest of the network
    is the same under every value. Unknown values are refused."""
    assert Params().anion_h_addition == "none"
    env = CELLS["orion_shielded"]
    nets = {rule: _pop(replace(Params(), hydrogen_chain="joint", anion_h_addition=rule)).joint_networks(env)
            for rule in ("none", "as_neutral", "scaled")}
    for s, mol in enumerate(_raw()):
        net = nets["none"][s]
        a, n, nh0 = net.charges.index(-1), net.charges.index(0), mol.nh
        add = {rule: _process(v[s], "H addition") for rule, v in nets.items()}
        assert np.all(add["none"][a, nh0:] == 0.0)
        assert np.array_equal(add["as_neutral"][a, nh0:-1], add["as_neutral"][n, nh0:-1])
        assert np.allclose(add["scaled"][a, nh0:], P.ANION_SCALED_ADDITION * add["as_neutral"][a, nh0:], rtol=1e-14)
        for rule, v in nets.items():
            other = np.delete(np.arange(len(net.charges)), a)
            assert np.array_equal(add[rule][other], add["none"][other])
            for p, q in zip(v[s].processes, net.processes):
                assert p.name == q.name
                if p.name != "H addition":
                    assert np.array_equal(p.rate, q.rate), (rule, p.name)
    with pytest.raises(ValueError, match="anion_h_addition"):
        P.Population(_raw(), WINDOWS, params=replace(Params(), hydrogen_chain="joint", anion_h_addition="all"), cache_dir=_cache_dir())


def test_joint_anion_rules_are_bitwise_without_super_h():
    """G-AD's strict part: with no super-hydrogenated states (K = 0) every anion rule gives the same joint chain,
    bitwise. It guards that the rule stays out of N_H < N_H0 (associative detachment alone there, B1): a rule leaking
    below N_H0 would break it."""
    env = CELLS["translucent"]
    base = replace(Params(), hydrogen_chain="joint", superh_levels=0, threshold_shifts="none")
    ref = _pop(base)._chain_distributions(env)
    for rule in ("as_neutral", "scaled"):
        for d, r in zip(_pop(replace(base, anion_h_addition=rule))._chain_distributions(env), ref):
            assert np.array_equal(d, r)


@pytest.mark.parametrize("cell", ["NGC7023 PDR", "orion_shielded"])
def test_joint_superh_matches_baseline_by_process(cell):
    """The joint chain's super-H network against BaselineModel's (Andrews+16), C54H18, process by process at N_H0 - 1
    ... N_H0 + 4 (code scan c11): H addition of every charge, associative detachment and Eley-Rideal are the same rates,
    the anions' addition included under the default rule "none" (BaselineModel gives anions none), with the cations'
    first four steps as Andrews' (``superh_cation_kept = "andrews16"``)."""
    from pycalima.pahchem.baseline import BaselineModel

    p = replace(Params(), hydrogen_chain="joint", superh_cation_kept="andrews16")
    pop = P.Population(_raw(("C54H18 (37)",)), WINDOWS, params=p, cache_dir=_cache_dir())
    mol = pop.library[0]
    env = CELLS[cell]
    bm = BaselineModel("C54", mol.species[0], p, mol.species[-1])
    nb, nj = bm.network(bm.photo_rates(env), env), pop.joint_networks(env)[0]
    cols = np.arange(mol.nh - 1, mol.nh + 5)
    names = {"add": (("H addition, cations", "H addition, neutrals"), ("H addition",)),
             "AD": (("associative detachment",), ("associative detachment",)),
             "ER": (("Eley-Rideal",), ("Eley-Rideal abstraction",))}
    for z in (-1, 0, 1):
        ib, ij = nb.charges.index(z), nj.charges.index(z)
        for key, (bn, jn) in names.items():
            rb = sum((q.rate[ib] for q in nb.processes if q.name in bn), np.zeros(len(nb.nh_values)))[cols]
            rj = sum((q.rate[ij] for q in nj.processes if q.name in jn), np.zeros(len(nj.nh_values)))[cols]
            assert np.allclose(rj, rb, rtol=1e-12, atol=0.0), (z, key)


# -- super-H chemistry options (clean-up topic 5b, C2-C4; the user's D2-D4) ----------------------------------------------
def test_superh_loss_takes_andrews_entropy_and_perturbations_bracket_it():
    """D2: dS of the extra H's loss is Andrews+16 Table 2's 55.6 J/K/mol (Ling+95's odd H) in both models; the
    PERTURBATIONS bracket it with the value before (12, ad hoc) and Boschman+15's 20.9, changing nothing else."""
    from pycalima.pahchem.baseline import PERTURBATIONS

    assert Params().h_superh_ds == 55.6 and Params().h_superh_e0 == (1.40, 1.55)
    lo, hi = PERTURBATIONS["superH dS 55.6 -> 12 / 20.9"]
    assert lo == {"h_superh_ds": 12.0} and hi == {"h_superh_ds": 20.9}


def test_baseline_superh_loss_reads_its_entropy(model_data):
    """BaselineModel's extra-H loss (RRKM over a transition state of entropy ``h_superh_ds``) rises from dS 12 to 55.6 at
    every energy, towards the high-energy limit exp(ddS/R) from below (12.5 near threshold to 180 against 189 for
    coronene's first extra H)."""
    from pycalima.pahchem.baseline import BaselineModel
    from pycalima.pahchem.molecule import PAHSpecies

    f = model_data / "PAH_states" / "C24H12_0.dat"
    if not f.exists():
        pytest.skip("model_data/PAH_states/ has no C24H12 modes")
    sp = PAHSpecies.from_states_file(f)
    k = {}
    for ds in (12.0, 55.6):
        bm = BaselineModel("C24", sp, replace(Params(), h_superh_ds=ds))
        k[ds] = bm._channel_rate(bm.nh0 + 1, 0, "H")
    live = k[12.0] > 0.0
    assert np.array_equal(live, k[55.6] > 0.0) and live.sum() > 100
    q, limit = k[55.6][live] / k[12.0][live], np.exp((55.6 - 12.0) / 8.314462618)
    assert np.all(q > 1.0) and np.all(q <= limit * (1 + 1e-9)) and q.max() > 0.9 * limit


def test_cation_kept_barriers_follow_the_option():
    """D3: the cation's first four extra H take ``superh_cation_kept``'s barriers on steps j = 1 and 3 (after an odd
    parent's shift), in both super-H chemistries: Boschman+12's measured 72 / 43 meV by default, Boschman+15's 28 / 46,
    or Andrews' none; the neutral's barriers, the deep steps (j >= 4) and the anions (unless they take the cation's
    pattern) do not move. Unknown values are refused."""
    for chem in ({}, {"superh_chemistry": "deep", "superh_levels": 24}):
        ref = Params(hydrogen_chain="joint", superh_cation_kept="andrews16", **chem)
        for name, want in (("boschman12", {1: 0.072, 3: 0.043}), ("boschman15", {1: 0.028, 3: 0.046}),
                           ("andrews16", {})):
            q = replace(ref, superh_cation_kept=name)
            for odd in (False, True):
                for j in range(20):
                    b = lambda pp, z: P.superh_addition_barrier(j, z, pp, odd)        # noqa: E731
                    jj = j + int(odd)
                    assert b(q, 1) == (want.get(jj, 0.0) if jj < 4 else b(ref, 1))
                    assert b(q, 0) == b(ref, 0) and b(q, -1) == b(ref, -1)
                    assert b(replace(q, superh_anion_barriers="cation"), -1) == b(q, 1)
    assert Params().superh_cation_kept == "boschman12"
    with pytest.raises(ValueError, match="superh_cation_kept"):
        P.superh_addition_barrier(1, 1, Params(hydrogen_chain="joint", superh_cation_kept="cazaux16"))


def test_superh_disk_key_ignores_the_addition_options():
    """G-cache: the super-H loss tables on disk are keyed by ``superh_loss_table``'s inputs alone, so the anion rule, the
    cation barriers and the Eley-Rideal normalisation (which enter the network, not the tables) leave the key alone,
    while dS (D2) moves it."""
    mol = P.calibrate_thresholds(_raw(("C54H18 (37)",)))[0]
    shape = ("draine",)
    key = lambda q: P._superh_key(P._superh_inputs(mol, 1, shape, 100.0, 21.5 * P.dos.CM_PER_EV, q))   # noqa: E731
    base = Params(hydrogen_chain="joint")
    for over in ({"superh_cation_kept": "andrews16"}, {"superh_cation_kept": "boschman15"},
                 {"anion_h_addition": "as_neutral"}, {"anion_h_addition": "scaled"},
                 {"eley_rideal_norm": "aliphatic_site"}):
        assert key(replace(base, **over)) == key(base), over
    assert key(replace(base, h_superh_ds=12.0)) != key(base)


def test_er_normalisation_scales_with_the_site_count():
    """D4: with ``eley_rideal_norm = "aliphatic_site"`` the abstraction of N_H0 + j runs 2j times the once-per-molecule
    rate (Mennella+12's per-site cross section), the rest of the network unchanged, and the H budget still closes with
    Eley-Rideal counted once per H2; "deep" refuses it (it takes j sites)."""
    env = CELLS["dense (topic 4)"]
    one = _pop(replace(Params(), hydrogen_chain="joint")).joint_networks(env)
    site = _pop(replace(Params(), hydrogen_chain="joint", eley_rideal_norm="aliphatic_site")).joint_networks(env)
    for mol, n1, n2 in zip(_raw(), one, site):
        extra = np.maximum(np.arange(len(n1.nh_values)) - mol.nh, 0)
        er1, er2 = _process(n1, "Eley-Rideal abstraction"), _process(n2, "Eley-Rideal abstraction")
        assert np.any(er1 > 0.0)
        assert np.allclose(er2, er1 * 2 * extra[None, :], rtol=1e-14, atol=0.0)
        for p, q in zip(n1.processes, n2.processes):
            if p.name != "Eley-Rideal abstraction":
                assert np.array_equal(p.rate, q.rate), p.name
        F = n2.steady_state_closed()
        b = h_budget(n2, F)
        assert b["atoms"] + b["protons"] + 2.0 * b["h2"] + b["er"] == pytest.approx(b["uptake"], rel=1e-12)
    with pytest.raises(ValueError, match="eley_rideal_norm"):
        P.Population(_raw(), WINDOWS, params=replace(Params(), hydrogen_chain="joint", superh_chemistry="deep",
                                                      superh_levels=8, eley_rideal_norm="aliphatic_site"), cache_dir=_cache_dir())


def test_loss_rates_hp_equals_the_networks_proton_flux_joint():
    """C5: in the joint chain ``loss_rates``' "Hp" is the network's own proton flux ("proton loss" and the deposits'
    "a proton lost" over the steady state), so super-hydrogenated states take none of the parent's proton table and the
    states below N_H0 - 3 keep theirs; coronene in an EUV field to 100 eV at 1e4 K (fission on, the default). A
    regression guard: it recomputes the code's own sum."""
    env = Environment("euv", 1e3, 1e2, 1.0, 1e4, 15000, field_e_max_ev=100.0)
    pop = P.Population(_raw(("C24H12 (18)",)), WINDOWS, params=replace(Params(), hydrogen_chain="joint"), cache_dir=_cache_dir())
    net, = pop.joint_networks(env)
    F = net.steady_state_closed()
    flux = sum(float((F * q.rate).sum()) for q in net.processes
               if q.name == "proton loss" or q.name.endswith("a proton lost"))
    assert flux > 0.0
    assert pop.loss_rates(env)["Hp"][0] == pytest.approx(flux, rel=1e-12)


@pytest.mark.parametrize("chain", list(CHAINS))
def test_joint_h_uptake_equals_observables(chain):
    """E1: ``hydrogenation_summary`` in the joint chain gives "h_uptake" (NaN before) equal to the observables' weights,
    "er" the Eley-Rideal H2 (with the photolytic H2 it makes up "h2") and "h_sink" = h_uptake + er - the H atoms
    released (G-H); the charge-averaged chain has "er" 0 and the same h_sink as ``gas_rates``. A regression guard on the
    summary's bookkeeping (``h_budget`` recomputes the code's own sums); the independent invariant is
    ``test_joint_h_budget_counts_er_once``."""
    env = CELLS["translucent"]
    pop = _pop(replace(Params(), **CHAINS[chain]))
    sm, o = pop.hydrogenation_summary(env), ho.steady_observables(pop, env)
    assert np.all(sm["h_uptake"] > 0.0) and np.all(sm["er"] > 0.0)
    assert sm["h_uptake"] == pytest.approx(o["h_uptake"], rel=1e-12)
    for s, net in enumerate(pop.joint_networks(env)):
        b = h_budget(net, net.steady_state_closed())
        assert sm["er"][s] == pytest.approx(b["er"], rel=1e-12)
        assert sm["h2"][s] == pytest.approx(b["h2"] + b["er"], rel=1e-12)
        assert sm["h_sink"][s] == pytest.approx(b["uptake"] + b["er"] - b["atoms"], rel=1e-12)
    ca = _pop(Params())
    sc = ca.hydrogenation_summary(env)
    x = np.full(len(ca.library), 1e-7)
    assert np.all(sc["er"] == 0.0)
    assert float(x @ sc["h_sink"]) == pytest.approx(ca.gas_rates(env, x)["h_sink"], rel=1e-12)


def test_joint_build_memo_is_bitwise():
    """F-3: ``_joint_build`` is memoised per environment; the memo is bitwise a fresh build for its three consumers
    (``joint_networks``, ``_joint_distributions``, ``_joint_weights``), and ``joint_networks`` hands out copies, so a
    caller that scales a rate (the GSD closure does) leaves the next call alone."""
    env = CELLS["NGC7023 PDR"]
    pop = P.Population(_raw(), WINDOWS, params=replace(Params(), hydrogen_chain="joint"))
    fresh = P.Population(_raw(), WINDOWS, params=replace(Params(), hydrogen_chain="joint"))
    nets = pop.joint_networks(env)
    for p in nets[0].processes:
        p.rate = 3.0 * p.rate
    again = pop.joint_networks(env)
    assert pop._joint_build(env) is pop._joint_build(env)
    built = fresh._joint_build_new(env)
    for n1, (_, n2, d2, *_) in zip(again, built):
        assert [p.name for p in n1.processes] == [p.name for p in n2.processes]
        for p, q in zip(n1.processes, n2.processes):
            assert np.array_equal(p.rate, q.rate), p.name
    for (lo, F, h2, d), (lo2, F2, h22, d2) in zip(pop._joint_distributions(env), fresh._joint_distributions(env)):
        assert lo == lo2 and np.array_equal(F, F2) and h2 == h22 and np.array_equal(d, d2)
    for w1, w2 in zip(pop._joint_weights(env), fresh._joint_weights(env)):
        assert set(w1) == set(w2) and all(np.array_equal(w1[k], w2[k]) for k in w1)


def test_population_warns_on_aliphatic_records():
    """G1 (the user's D8): a PAHdb record with aliphatic H (``library_v400(include_superh=True)``) makes Population warn
    that its CH2 H take the aromatic loss energetics (U35); a pure aromatic library does not, and nothing else moves."""
    import warnings

    import v400_records

    wide = P.library_v400(v400_records.records(), include_superh=True)
    aliph = next(m for m in wide if m.edges.get("aliphatic", 0) > 0 and m.nc == 54)
    with pytest.warns(UserWarning, match="aliphatic H"):
        P.Population([aliph] + _raw(("C54H18 (37)",)), WINDOWS, cache_dir=_cache_dir())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P.Population(_raw(), WINDOWS, cache_dir=_cache_dir())


# -- the shifted thresholds' own bases (clean-up topic 8, M2; the user's decision of 12-24, exact shifted bases) ---------
@pytest.mark.parametrize("cell", ["translucent", "NGC7023 PDR"])
def test_joint_member_loss_rates_are_their_shifted_bases(cell, monkeypatch):
    """Under the joint chain each member N_H0 - k of charge Z takes its photon-driven H and H2 loss rates from the basis
    at its own threshold (``Population.shifted_basis`` at ``_member_shifts``' d_k): the tables ``_ladders`` hands the
    network are those bases', every G0 node bitwise, and the rates the network's (cold-products) chain is given at the
    cell's G0 (0.1, low; 2600, a high node) are their interpolation; the sequential shares come from the same bases'
    tables. Members with d = 0 keep the intact basis's."""
    pop = P.Population(_raw(("C24H12 (18)",)), WINDOWS, params=Params(hydrogen_chain="joint", loss_products="cold"))
    env = CELLS[cell]
    shape = pop._shape(env)
    mol = pop.library[0]
    th, th2 = pop._ladders(shape)[:2]
    shifted_any = False
    for z in pop._live_charges(mol, shape):
        d = pop._member_shifts(mol, z)
        shifted_any |= any(d)
        for k in range(min(4, mol.nh)):
            b = pop.shifted_basis(mol, z, shape, d[k])
            assert np.array_equal(th[0, z - pop.zmin, k], b.ladder_h[k]) and np.array_equal(th2[0, z - pop.zmin, k],
                                                                                            b.ladder_h2[k])
    assert shifted_any
    caps = []
    orig = P._chain_rates

    def spy(nh0, solo, lh, lh2, *a):
        caps.append((np.array(lh), np.array(lh2)))
        return orig(nh0, solo, lh, lh2, *a)

    monkeypatch.setattr(P, "_chain_rates", spy)
    pop.joint_networks(env)                        # the H steps of each charge come first, then the deposits'
    want = pop._interp_g0(th, env.g0, shape)[0]
    lo = pop._live_charges(mol, shape)[0] - pop.zmin
    got = [c[0] for c in caps[:len(pop._live_charges(mol, shape))]]
    for a, lh in enumerate(got):
        np.testing.assert_array_equal(lh, want[lo + a])


def test_joint_sequential_shares_are_their_shifted_bases():
    """The sequential shares of each shifted member are the shifted inputs' own ``build_seq_tables`` row (M2)."""
    pop = P.Population(_raw(("C24H12 (18)",)), WINDOWS, params=Params(hydrogen_chain="joint"), cache_dir=_cache_dir())
    env = CELLS["NGC7023 PDR"]
    shape = pop._shape(env)
    mol = pop.library[0]
    jh = pop._seq_ladders(shape)[0]
    z = 0
    d = pop._member_shifts(mol, z)
    k = int(np.argmax(np.abs(d)))
    assert d[k] != 0.0
    t = P.build_seq_tables(**pop._seq_inputs(mol, z, shape, d[k]))
    np.testing.assert_array_equal(jh[0, z - pop.zmin, k], t.jh[k])
    t0 = P.build_seq_tables(**pop._seq_inputs(mol, z, shape))
    np.testing.assert_array_equal(jh[0, z - pop.zmin, 0], t0.jh[0])


def test_unshifted_joint_chain_builds_no_shifted_bases():
    """With ``threshold_shifts = "none"`` (d = 0 at every N_H) the joint chain's bases are the intact ones, the same
    objects, and no shifted basis is built (M2: the books are then today's)."""
    pop = P.Population(_raw(("C24H12 (18)",)), WINDOWS, params=Params(hydrogen_chain="joint", threshold_shifts="none"))
    env = CELLS["NGC7023 PDR"]
    shape = pop._shape(env)
    pop.energy_budget(env)
    mol = pop.library[0]
    for z in pop._live_charges(mol, shape):
        assert pop._member_shifts(mol, z) == (0.0,) * 4
        assert pop.basis(mol, z, shape) is pop.shifted_basis(mol, z, shape, 0.0)
    assert not any(isinstance(k[-1], tuple) and k[-1][:1] == ("shift",) for k in mol._cache if isinstance(k, tuple) and k)
    assert not any(isinstance(k, tuple) and k[:1] == ("composite",) for k in mol._cache)


def test_joint_member_temperature_shares_are_their_shifted_bases():
    """Under the default ("tdep") band convention each shifted member N_H0 - k weighs its modes with the emission-
    temperature shares of its own threshold (``temperature_shares`` at d_k; M2): its ``_hydrogenation_bands`` row is its
    modes through the window matrix of those shares, which differ from the intact ones; member 0 keeps the intact shares."""
    from pycalima.pahchem import band_conventions as bc

    pop = P.Population(_raw(("C24H12 (18)",)), WINDOWS, params=Params(hydrogen_chain="joint"), cache_dir=_cache_dir())
    assert pop.band_convention.kind == "tdep"
    env = CELLS["NGC7023 PDR"]
    shape = pop._shape(env)
    mol = pop.library[0]
    B = pop._hydrogenation_bands(shape)
    z = 0
    d = pop._member_shifts(mol, z)
    k = int(np.argmax(np.abs(d)))
    assert d[k] != 0.0
    W0, Wk = pop.temperature_shares(mol, z, shape), pop.temperature_shares(mol, z, shape, d[k])
    assert not np.allclose(W0, Wk)
    for j, dj in ((0, 0.0), (k, d[k])):
        W = pop.temperature_shares(mol, z, shape, dj)
        want = sum(e_ @ bc.tdep_window_matrix(pop.band_convention, np.asarray(f_, dtype=float), mol.nc, z, pop.windows,
                                              pop.local, W)
                   for f_, e_ in pop._member_modes(pop.basis(mol, z, shape))[j])
        np.testing.assert_allclose(B[0, z - pop.zmin, j], want, rtol=1e-12, atol=0.0)


def test_joint_superh_states_emit_from_their_shifted_bases():
    """Under the joint chain (``superh_emission`` "parent") the super-hydrogenated states at a shifted threshold leave
    ``emission_weights``' k = 0 for their own shares (``_superh_states``), which together keep the joint shares of
    N_H0 and above, row by row; each emits member 0 of its ``shifted_basis`` (M2), and ``band_fluxes`` is the sum of
    the bases', the deposits', the deep states' and theirs."""
    pop = P.Population(_raw(("C24H12 (18)",)), {"3.3": (3.2, 3.4), "all": (1.0, 1e4)},
                       params=Params(hydrogen_chain="joint"), cache_dir=_cache_dir())
    env = CELLS["NGC7023 PDR"]
    shape = pop._shape(env)
    mol = pop.library[0]
    sh = pop._superh_states(env)
    assert sh and all(d != 0.0 for _, _, d, _ in sh)
    lo, F = pop._joint_distributions(env)[0][:2]
    W = pop.emission_weights(env)
    k0 = W[0, lo:lo + F.shape[0], 0].copy()
    for _, z, _, w in sh:
        k0[z - pop.zmin - lo] += w
    np.testing.assert_allclose(k0, F[:, mol.nh] + F[:, mol.nh + 1:].sum(axis=1), rtol=1e-12, atol=0.0)
    want = np.zeros(len(pop.bands))
    for _, z, d, w in sh:
        b = pop.shifted_basis(mol, z, shape, d)
        want += env.g0 * w * sum(e_ @ pop._window_matrix(mol, z, shape, f_, d) for f_, e_ in pop._member_modes(b)[0])
    np.testing.assert_allclose(pop.superh_bands(env)[0], want, rtol=1e-12, atol=0.0)
    Fb = pop.band_fluxes(env)[0]
    parts = (env.g0 * np.einsum("szk,szkb->sb", W, pop._hydrogenation_bands(shape)) + pop._deposit_bands_any(env, W)
             + pop._deep_bands(env) + pop.superh_bands(env))
    np.testing.assert_allclose(Fb, parts, rtol=1e-12, atol=0.0)
    tab = pop.superh_mode_table(env)[0]
    np.testing.assert_allclose(sum(float(np.sum(e_)) for _, e_ in tab),
                               sum(env.g0 * w * float(np.sum(e_)) for _, z, d, w in sh
                                   for _, e_ in pop._superh_modes(mol, z, shape, d)), rtol=1e-12)


def test_joint_deep_states_take_their_own_cascade_start():
    """With ``deep_emission`` under the joint chain each state below the ladder is heated from the cascade start of
    its own threshold (``_extra_shifts``; M2): its IR is ``deep_state_emission`` on the inputs at its d alone, bitwise,
    and differs from the intact start's where d is not 0."""
    pop = P.Population(_raw(("C24H12 (18)",)), WINDOWS, params=Params(hydrogen_chain="joint"), deep_emission=True, cache_dir=_cache_dir())
    env = CELLS["NGC7023 PDR"]
    shape = pop._shape(env)
    mol = pop.library[0]
    moved = False
    for s, z, deep, r in pop._deep_states(shape):
        ds = pop._extra_shifts(mol, z)
        for j, (member, (e_, rf_)) in enumerate(zip(deep, r)):
            inp = P._basis_inputs(mol, z, shape, pop.de_cm, pop.e_max_cm, pop.p, ds[j]) | {"deep": (member,)}
            e1, rf1 = P.deep_state_emission(**inp)[0]
            assert np.array_equal(e_, e1) and rf_ == rf1
            if ds[j] and np.sum(e_) > 0.0:
                inp0 = P._basis_inputs(mol, z, shape, pop.de_cm, pop.e_max_cm, pop.p) | {"deep": (member,)}
                moved |= not np.allclose(P.deep_state_emission(**inp0)[0][0], e_)
    assert moved


@pytest.mark.parametrize("cell", ["translucent", "orion_shielded"])
def test_joint_budget_closes_with_no_threshold_mismatch(cell):
    """With every (Z, N_H) at its own threshold (its basis, absorbed power, captures at IP + d and the neutral's
    attachment kinetic energy at its own rate; M2) the joint chain's energy budget closes to 1e-8 of the absorbed power
    (1e-10 measured; 4e-6 in the shielded cell before) and "joint_threshold_mismatch" is zeros (kept one release)."""
    pop = P.Population(_raw(("C24H12 (18)",)), WINDOWS, params=Params(hydrogen_chain="joint"), cache_dir=_cache_dir())
    B = pop.energy_budget(CELLS[cell])
    assert np.all(B["joint_threshold_mismatch"] == 0.0)
    assert np.all(np.abs(B["closure"]) <= 1e-8 * B["absorbed"])
    assert np.all(B["nonemitting"] >= -1e-12 * B["absorbed"])          # review 3, C4: the residual hides no sign error


def test_joint_budget_closes_where_only_the_shifted_states_ionise():
    """Review 3, C1: a charge whose intact threshold lies above the field's cut while its super-hydrogenated states, at
    lower thresholds, still ionise (``_live``'s C34H16 at +2 under a 30 kK star): the shifted bases bake the captures
    into them, and the deposit tensor subtracts them at each N_H's own k_up, not gated on the intact one (0 there).
    Before the fix the capture was counted twice, a closure of -1.9e-8 of the absorbed power."""
    pop = P.Population(_raw(("C34H16 (7203)",)), WINDOWS, params=Params(hydrogen_chain="joint"), cache_dir=_cache_dir())
    env = Environment("k30 G0 1e3 dense", 1e3, 1e5, 1.0, 100.0, 30000)
    mol, shape = pop.library[0], pop._shape(env)
    assert any(pop._input_and_k_up(mol, z, shape, 0.0)[1] == 0.0 and z + 1 in pop._live_charges(mol, shape)
               for z in pop._live_charges(mol, shape))
    B = pop.energy_budget(env)
    assert np.all(np.abs(B["closure"]) <= 1e-10 * B["absorbed"])
    assert np.all(B["nonemitting"] >= -1e-12 * B["absorbed"])          # review 3, C4


def test_joint_nonemitting_without_dehydrogenated_emission_is_the_shifted_inputs():
    """Review 3, C2: with the joint chain but without ``dehydrogenated_emission`` every N_H emits the intact parent's
    basis while it takes in at its own threshold (M2), so "nonemitting" is G0 sum_(Z, N_H) F (input(d) - input(0))
    (2.3 % of the absorbed power for C24H12 in NGC 7023's PDR), and the budget still closes."""
    pop = P.Population(_raw(("C24H12 (18)",)), WINDOWS, params=Params(hydrogen_chain="joint"),
                       dehydrogenated_emission=False, cache_dir=_cache_dir())
    env = CELLS["NGC7023 PDR"]
    B = pop.energy_budget(env)
    shape, mol = pop._shape(env), pop.library[0]
    lo, F = pop._joint_distributions(env)[0][:2]
    live = pop._live_charges(mol, shape)
    x = 0.0
    for a in range(F.shape[0]):
        z = pop.zs[lo + a]
        if z in live:
            x0 = pop._input_power(mol, z, shape, 0.0)
            x += sum(F[a, m] * (pop._input_power(mol, z, shape, float(pop._threshold_shift(mol, m, z))) - x0)
                     for m in range(F.shape[1]))
    assert env.g0 * x > 1e-2 * B["absorbed"][0]
    np.testing.assert_allclose(B["nonemitting"][0], env.g0 * x, rtol=1e-9)
    assert abs(B["closure"][0]) <= 1e-10 * B["absorbed"][0]


def test_shifted_bases_book_the_old_threshold_mismatch():
    """Cross-check of M2 against the formula it replaces (review M2's term (a), ``_joint_ion_energy``): at each shifted
    member and super-hydrogenated state, the photon heating its own basis books less the intact basis's, less the
    change of its absorbed power (the anion's sigma moves with its EA), is the photon energy the intact yield ionises
    that the shifted one does not; and each capture set at a shift deposits IP + d plus the electron's energies."""
    from pycalima.pahchem import dos

    pop = P.Population(_raw(("C24H12 (18)",)), WINDOWS, params=Params(hydrogen_chain="joint"), cache_dir=_cache_dir())
    env = CELLS["NGC7023 PDR"]
    shape = pop._shape(env)
    mol = pop.library[0]
    jion, jpe = pop._joint_ion_energy(shape)[0], pop._joint_pe(shape)[0]
    A0 = pop._pe_stack(shape)[1][0]
    seen = 0
    for z in pop._live_charges(mol, shape):
        i = z - pop.zmin
        h0 = pop.basis(mol, z, shape).absorbed
        ms = [mol.nh - k for k in range(1, 4)] + [mol.nh + j for j in range(1, int(pop.p.superh_levels) + 1)]
        for m in ms:
            d = float(pop._threshold_shift(mol, m, z))
            if not d:
                continue
            got = (pop.shifted_basis(mol, z, shape, d).absorbed - h0) / dos.CM_PER_EV - (jpe[1][i, m] - A0[i])
            want = jion[i, 0] - jion[i, 1 + m]
            # review 3, C5: per member (they agree to round-off), so a sign error in the anion's small shifts fails
            assert abs(got - want) <= 1e-6 * abs(want) + 1e-12 * abs(jion[i, 0]), (z, m, got, want)
            seen += 1
        if z < max(mol.charges):
            e0 = pop._flow_energies(mol, z, "rec")[0]
            for w, mask in pop._rec_groups(mol, z, mol.nh + int(pop.p.superh_levels) + 1):
                d = 0.0 if w == "rec" else w[1]
                assert all(float(pop._threshold_shift(mol, m, z)) == d for m in np.nonzero(mask)[0])
                np.testing.assert_allclose(pop._flow_energies(mol, z, w)[0], e0 + d, rtol=0, atol=1e-12)
    assert seen > 0
