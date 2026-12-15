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


def _raw(names=NAMES):
    if "lib" not in _CACHE:
        import v400_records

        _CACHE["lib"] = P.library_v400(v400_records.records())
    return [m for m in _CACHE["lib"] if m.name in names]


def _pop(params):
    key = ("pop", params)
    if key not in _CACHE:
        _CACHE[key] = P.Population(_raw(), WINDOWS, params=params)
    return _CACHE[key]


def h_budget(net, F):
    """{"net", "uptake", "atoms", "protons", "h2", "er"} [H s^-1]: sum dN_H x flux, the H taken up (dN_H > 0), and the H
    released as atoms, in protons, in photolytic H2 (two each) and by Eley-Rideal abstraction (one H of the molecule
    each, the other from the gas)."""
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
            elif p.h2_released:
                assert p.dnh == -2 * p.h2_released
                out["h2"] += p.h2_released * flux
            elif "proton" in p.name:
                out["protons"] += -p.dnh * flux
            else:
                out["atoms"] += -p.dnh * flux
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
def test_joint_gth_matches_mpmath():
    """The banded GTH solve (``PAHNetwork.steady_state_closed``) of C54H18's deep chain (8 levels) in the dense cell,
    whose shares span 1e-118 ... 1, against a 200-digit dense LU solve of the same closed class: ln F within 1e-10
    (the code scan found 1.4e-14; a float64 dense solve is off by x2400 there)."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 200
    pop = P.Population(_raw(("C54H18 (37)",)), WINDOWS, params=replace(Params(), **CHAINS["deep K8"]))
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
    assert ref[ok].min() < 1e-100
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
        P.Population(_raw(), WINDOWS, params=replace(Params(), hydrogen_chain="joint", anion_h_addition="all"))


def test_joint_anion_rules_are_bitwise_without_super_h():
    """G-AD's strict part: with no super-hydrogenated states the anion rule has nothing to act on, so every value gives
    the same joint chain, bitwise."""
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

    p = replace(Params(), hydrogen_chain="joint")
    pop = P.Population(_raw(("C54H18 (37)",)), WINDOWS, params=p)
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
