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
