"""Invariants of the hydrogenation chain on the default (charge-averaged) path (clean-up topic 5a, A1): the H budget per
molecule, the deposits counted once, the chain solvers against a dense solve of the chain's own rates, the energy
closure of the loss cascade, and the H2 class of an odd parent; on PAHdb v4.00's C24H12, C54H18 and C96H24 on the
cold-limit ladder.

Ported from the topic's code-scan checks (results/pahchem/cleanup_2026-12/05-hydrogenation/code, c02, c04, c05, c11).
The chain's inputs are captured where ``Population._chain_distributions`` hands them to ``_chain_distribution``.
"""
import warnings
from dataclasses import replace

import numpy as np
import pytest

from pycalima.pahchem import population as P
from pycalima.pahchem import rates
from pycalima.pahchem.baseline import Environment, Params

NAMES = ("C24H12 (18)", "C54H18 (37)", "C96H24 (108)")
WINDOWS = {"all": (1.0, 1e4)}
#: the topic's cells: c04's four, the C54 transition cell (Draine G0 2e3 without old stars, n_H 100, T 100 K,
#: n_e 0.1 sqrt(G0)) and topic 4's dense C54 cell
CELLS = {
    "V14 diffuse": Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None, ions=(("C+", 7e-3), ("H+", 1e-3))),
    "NGC7023 PDR": Environment("NGC7023 PDR", 2600.0, 2e4, 3.2, 500.0, None, ions=(("C+", 2.8),)),
    "Orion Bar": Environment("Orion Bar", 3e4, 5e4, 7.0, 500.0, None, ions=(("C+", 7.0),), optical_isrf=0.0),
    "translucent": Environment("t", 0.1, 500.0, 0.07, 50.0, None, ions=(("C+", 0.07), ("Mg+", 1e-3))),
    "C54 transition": Environment("x", 2e3, 100.0, 0.1 * np.sqrt(2e3), 100.0, None, optical_isrf=0.0),
    "dense (topic 4)": Environment("dense", 1e-2, 1e3, 1e-2, 50.0, None, ions=(("C+", 1e-2),)),
}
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


def _pop(params=Params()):
    key = ("pop", params)
    if key not in _CACHE:
        _CACHE[key] = P.Population(_raw(), WINDOWS, params=params, cache_dir=_cache_dir())
    return _CACHE[key]


def _captured(pop, env, monkeypatch):
    """(distributions, [(nh0, n_solo, lh, lh2, k_add, per_mol, per_h)] per molecule) of the chain at ``env``, solved
    afresh (not from the memo)."""
    caps = []
    orig = P._chain_distribution

    def spy(*a):
        caps.append(a)
        return orig(*a)

    pop.charge_matrix(env)                  # its fission iterations solve chains at trial fractions: not these
    pop._chains.pop(env, None)
    with monkeypatch.context() as m:
        m.setattr(P, "_chain_distribution", spy)
        dists = pop._chain_distributions(env)
    assert len(caps) == len(pop.library)
    return dists, caps


@pytest.fixture(scope="module")
def chains():
    """{cell: (pop, distributions, captured inputs)} with "cold" products (the chain of single steps these invariants
    check; the default until clean-up topic 8, E2: the sequential chain's are in the "sequential" tests below)."""
    mp = pytest.MonkeyPatch()
    pop = _pop(COLD)
    out = {cell: (pop, *_captured(pop, env, mp)) for cell, env in CELLS.items()}
    mp.undo()
    return out


@pytest.fixture(scope="module")
def seq_chains():
    """{cell: (pop, distributions, [(K, k_add)] per molecule)} of the default chain ("sequential" products, -n jumps),
    captured where ``_chain_distributions`` hands them to ``_chain_distribution_jumps`` (review R2-L2: the twins of the
    cold checks below that had none)."""
    mp = pytest.MonkeyPatch()
    pop = _pop(Params())
    assert pop.p.loss_products == "sequential"
    orig = P._chain_distribution_jumps
    out = {}
    for cell in ("C54 transition", "V14 diffuse", "translucent", "dense (topic 4)"):
        env, caps = CELLS[cell], []

        def spy(*a):
            caps.append(a)
            return orig(*a)

        pop.charge_matrix(env)
        pop._chains.pop(env, None)
        mp.setattr(P, "_chain_distribution_jumps", spy)
        dists = pop._chain_distributions(env)
        mp.undo()
        assert len(caps) == len(pop.library)
        out[cell] = (pop, dists, caps)
    return out


# -- the H budget -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cell", list(CELLS))
def test_h_added_equals_h_lost_plus_twice_the_h2(chains, cell):
    """Per molecule in steady state: H added (sum over N_H < N_H0 of f k_add) = H lost as atoms (protons included) +
    2 x H2 released, to 1e-10 of the larger side; the distribution sums to 1 and is >= 0."""
    _, dists, caps = chains[cell]
    for p, (nh0, solo, lh, lh2, k_add, per_mol, per_h) in zip(dists, caps):
        assert p.sum() == pytest.approx(1.0, abs=1e-12) and np.all(p >= 0.0)
        kH, kH2 = P._chain_rates(nh0, solo, lh, lh2, per_mol, per_h)
        added = k_add * p[:nh0].sum()
        lost = float(p @ kH) + 2.0 * float(p @ kH2)
        assert abs(added - lost) <= 1e-10 * max(added, lost, 1e-300), (cell, nh0, added, lost)


@pytest.mark.parametrize("cell", ["C54 transition", "V14 diffuse"])
def test_hydrogen_tracking_chains_carry_the_populations_rates(chains, cell):
    """``hydrogen_tracking.population_chains`` builds its networks from ``Population._chain_terms``, the rates the
    population's own chain solves: the same H loss, H2 loss and addition, bitwise."""
    from pycalima.pahchem import hydrogen_tracking as ht

    pop, _, caps = chains[cell]
    for net, (nh0, solo, lh, lh2, k_add, per_mol, per_h) in zip(ht.population_chains(pop, CELLS[cell]), caps):
        kH, kH2 = P._chain_rates(nh0, solo, lh, lh2, per_mol, per_h)
        rate = {p.name: p.rate[0] for p in net.processes}
        assert np.array_equal(rate["H loss"], kH) and np.array_equal(rate["H2 loss"], kH2)
        assert np.array_equal(rate["H addition"], np.where(np.arange(nh0 + 1) < nh0, k_add, 0.0))


@pytest.mark.parametrize("cell", ["C54 transition", "V14 diffuse"])
def test_hydrogen_tracking_chains_carry_the_sequential_jumps(seq_chains, cell):
    """The sequential twin of the test above: ``population_chains``' processes are the jumps K[m, n - 1, h] the
    population's chain solves and its addition, bitwise; every non-zero (n, h) has its process."""
    from pycalima.pahchem import hydrogen_tracking as ht

    pop, _, caps = seq_chains[cell]
    for net, (K, k_add) in zip(ht.population_chains(pop, CELLS[cell]), caps):
        nh0 = K.shape[0] - 1
        rate = {(-p.dnh, p.h2_released): p.rate[0] for p in net.processes if p.dnh < 0}
        for n in range(1, K.shape[1] + 1):
            for h in range(K.shape[2]):
                if K[:, n - 1, h].any():
                    assert np.array_equal(rate[(n, h)], K[:, n - 1, h]), (n, h)
        add = next(p.rate[0] for p in net.processes if p.dnh > 0)
        assert np.array_equal(add, np.where(np.arange(nh0 + 1) < nh0, k_add, 0.0))


# -- each deposit counted once --------------------------------------------------------------------------------------------
def _by_type(pop, env, f):
    """{type: _deposit_losses(by_state=True)} with ``_flow_terms`` filtered to one deposit type: "rec" (captures),
    "ion" (photoionisation products), "aug" (C 1s products), "heat" (charge-transfer heat and passages)."""
    terms = pop._flow_terms(env)
    keep = {"rec": lambda w: w == "rec", "ion": lambda w: isinstance(w, tuple) and w[0] == "ion",
            "aug": lambda w: w == "aug", "heat": lambda w: w == "heat"}
    out = {}
    try:
        for typ, k in keep.items():
            pop._terms[env] = [(s, [t for t in plain if k(t[1])], passages if typ == "heat" else [])
                               for s, plain, passages in terms]
            pop._kernels.pop(env, None)
            out[typ] = pop._deposit_losses(env, f, by_state=True)
    finally:
        pop._terms[env] = terms
        pop._kernels.pop(env, None)
    return out


@pytest.mark.parametrize("cell", list(CELLS))
def test_photon_and_deposit_sources_sum_to_the_chain_rates(chains, cell):
    """The chain's charge-averaged H and H2 loss rates of N_H0 ... N_H0-3 are the photon tables (H + protons; H2) plus
    the deposits of every type, each type once: the types sum to the total deposit, and photons + deposits to the
    chain's rates, to 1e-10 of the largest; N_H0's on the intact charge fractions, the others on the dehydrogenated
    ones (``_charge_deh``, D1)."""
    pop, _, caps = chains[cell]
    for s, (_, _, lh, lh2, _, per_mol, per_h) in enumerate(caps):
        assert per_mol == 0.0 and per_h == 0.0                    # no routed top, no hot gas in these cells
    _check_sources(pop, CELLS[cell], caps, cell)


#: review R5: hot gas (``Params.hot_gas``, thermal ions' H knock-outs, per_h ~2.6e-13 s^-1 per H atom) with atomic H and
#: anions: T 3e4 K, G0 0.01, n_H 1e4, n_e = n(H+) 0.1, where f and f_deh differ by up to 0.89 (the largest split of a
#: scan over T 3e4-3e5 K, G0 0.01-1, n_H 1e2-1e4)
HOT = Environment("hot", 1e-2, 1e4, 0.1, 3e4, None, ions=(("H+", 0.1),))


def test_photon_and_deposit_sources_sum_to_the_chain_rates_in_hot_gas_with_anions(monkeypatch):
    """Review R5: ``test_photon_and_deposit_sources_sum_to_the_chain_rates`` where per_h > 0 and f, f_deh split (``HOT``):
    the intact molecule's per_h difference folded into lh[:, 0] is N_H0 (per_h(f) - per_h(f_deh))."""
    pop = _pop(Params(hot_gas=True, loss_products="cold"))           # the chain of single steps (as ``chains``)
    _, caps = _captured(pop, HOT, monkeypatch)
    assert np.abs(pop.charge_matrix(HOT) - pop._charge_deh(HOT)).max() > 0.5
    assert all(c[6] > 0.0 for c in caps)
    _check_sources(pop, HOT, caps, "hot")


def _check_sources(pop, env, caps, cell):
    shape = pop._shape(env)            # the cell's own: every charge live where it has passages (clean-up topic 7, F-2)
    tab_h, tab_h2, _, tab_hp = pop._ladders(shape)
    src = {}
    for which, f in (("int", pop.charge_matrix(env)), ("deh", pop._charge_deh(env))):
        ph = np.einsum("sz,szk->sk", f, pop._interp_g0(tab_h, env.g0, shape) + pop._interp_g0(tab_hp, env.g0, shape))
        ph2 = np.einsum("sz,szk->sk", f, pop._interp_g0(tab_h2, env.g0, shape))
        total = pop._deposit_losses(env, f, by_state=True)
        plain = pop._deposit_losses(env, f)
        types = _by_type(pop, env, f)
        for c in range(4):
            summed = sum(t[c] for t in types.values())
            assert np.allclose(summed, total[c], rtol=1e-10, atol=1e-10 * max(np.abs(total[c]).max(), 1e-300))
            assert np.allclose(total[c].sum(axis=1), plain[c], rtol=1e-10, atol=1e-300)
        src[which] = (ph + plain[0] + plain[3], ph2 + plain[1])
    hot = pop._hot_rates(env)
    ko = {w: ((f * hot["knockout_h"]).sum(axis=1) if hot is not None else np.zeros(len(pop.library)))
          for w, f in (("int", pop.charge_matrix(env)), ("deh", pop._charge_deh(env)))}
    for s, (nh0, _, lh, lh2, _, per_mol, per_h) in enumerate(caps):
        fold = nh0 * (ko["int"][s] - ko["deh"][s])                 # the intact molecule's per_h difference
        for got, (a, b), extra in ((lh, (src["int"][0][s], src["deh"][0][s]), fold),
                                   (lh2, (src["int"][1][s], src["deh"][1][s]), 0.0)):
            want = np.concatenate([a[:1] + extra, b[1:]])
            assert np.allclose(want, got, rtol=1e-10, atol=1e-10 * max(np.abs(got).max(), 1e-300)), (cell, s)


# -- the chain solve against a dense solve ---------------------------------------------------------------------------------
def _dense(kH, kH2, k_add, digits=60):
    """f(N_H) of the chain's generator in ``digits`` digits (mpmath null space, the diagonal the exact negative sum)."""
    mp = pytest.importorskip("mpmath")
    n = kH.size
    with mp.workdps(digits):
        Q = mp.zeros(n, n)
        for m in range(n):
            if m >= 1:
                Q[m, m - 1] += mp.mpf(float(kH[m]))
            if m >= 2:
                Q[m, m - 2] += mp.mpf(float(kH2[m]))
            if m < n - 1:
                Q[m, m + 1] += mp.mpf(float(k_add))
            Q[m, m] = -mp.fsum(Q[m, j] for j in range(n) if j != m)
        A = Q.T
        for j in range(n):
            A[n - 1, j] = 1
        b = mp.zeros(n, 1)
        b[n - 1] = 1
        x = mp.lu_solve(A, b)
        return np.array([float(v) for v in x])


@pytest.mark.parametrize("cell", list(CELLS))
def test_chain_solvers_agree_with_a_dense_solve(chains, cell):
    """The numba kernel, ``_chain_exact`` and a 60-digit dense solve of the same rates agree to 1e-10 in ln f wherever
    f > 1e-300."""
    _, dists, caps = chains[cell]
    for p, (nh0, solo, lh, lh2, k_add, per_mol, per_h) in zip(dists, caps):
        kH, kH2 = P._chain_rates(nh0, solo, lh, lh2, per_mol, per_h)
        d = _dense(kH, kH2, k_add)
        solvers = {"kernel": p}
        if k_add > 0.0:
            solvers["exact"] = P._chain_exact(kH, kH2, k_add)
        on = d > 1e-300
        for name, x in solvers.items():
            ok = on & (x > 0.0)
            assert np.array_equal(ok, on), (cell, nh0, name)
            assert np.max(np.abs(np.log(x[on]) - np.log(d[on]))) <= 1e-10, (cell, nh0, name)


# -- the loss cascade's energy ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["C24H12 (18)", "C54H18 (37)"])
def test_loss_cascade_conserves_energy(name):
    """The multiphoton steady state of the intact cation with its H and H2 sinks (``energy_me``, cold re-injection):
    absorbed power = radiated + what the sinks carry off (sum_j P_j k_out_j E_j), to 1e-12 of the absorbed, at G0 1 and
    1e4 (Draine, no old stars). The sinks' share is printed (C24H12+: 0.29, the emission bases radiate it; topic 8)."""
    p = Params()
    pop = _pop()
    mol = next(m for m in pop.library if m.name == name)
    shape = ("draine",)
    inp = P._basis_inputs(mol, 1, shape, 100.0, 21.5 * P.dos.CM_PER_EV, p)
    field1 = P._unit_field(shape)
    sigma = P.absorption_sigma(mol.nc, 1, P.E_PH, inp["uv_cross_section"], inp["sigma_scale"], inp.get("detach_ea"))
    e_dep = P.deposit_grid(field1, sigma, inp["yield_"])
    h = P.deposit_spectrum(field1, sigma, inp["yield_"], inp["threshold_ev"], False, None, e_dep)
    freqs = np.asarray(inp["freqs"], float)
    cm, E, counts, beta = P._loss_grid(freqs, inp["einstein_a"], P._loss_ceiling(e_dep, h))
    pick = np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)
    kh = P._h_loss_rate(freqs, E, counts, pick, mol.nh, p.h_even, p.h_odd, beta)
    kh2 = rates.rrkm(E, counts, rates.transition_state_for_entropy(freqs, 3050.0, p.h2[1], n_scaled=5),
                     p.h2[0] * P.dos.CM_PER_EV, degeneracy=2, beta=beta)[pick]
    for g in (1.0, 1e4):
        s = cm.steady_state(e_dep, g * h, {"H": kh, "H2": kh2})
        sink = float(s.probability @ ((kh + kh2) * cm.energy_cm))
        assert abs(s.absorbed_power - s.radiated_power - sink) <= 1e-12 * s.absorbed_power, (name, g)
        print(f"{name}+ G0 {g:g}: sinks carry {sink / s.absorbed_power:.3f} of the absorbed power")


# -- the H2 class -------------------------------------------------------------------------------------------------------
def test_h2_loss_follows_the_parents_parity_class():
    """H2 loss acts on the members of the parent's parity class above the solo count (N_H0, N_H0-2), whatever the parity
    of N_H0: an odd parent (C27H13, a pi radical) has it on N_H 13 and 11, not on the even 12 and 10."""
    import v400_records

    lib = P.library_v400(v400_records.records(), min_nc=27, max_nc=27)
    odd = next(m for m in lib if m.name == "C27H13 (66)")
    inp = P._basis_inputs(P.calibrate_thresholds([odd])[0], 0, ("draine",), 100.0, 21.5 * P.dos.CM_PER_EV, Params())
    assert [(n, ok) for _, _, n, ok in inp["ladder"]] == [(13, True), (12, False), (11, True), (10, False)]


# -- options Population does not read -------------------------------------------------------------------------------------
# -- associative detachment in the charge-averaged chain (D1) -----------------------------------------------------------
@pytest.mark.parametrize("cell", ["C54 transition", "V14 diffuse", "dense (topic 4)"])
def test_dehydrogenated_charge_fractions_balance_with_associative_detachment(cell):
    """``_charge_deh``: the intact chain's steady state with PAH- + H -> PAH + e- at ASSOCIATIVE_DETACHMENT n(H) added to
    the anion's up-steps: no net flux crosses any cut (to 1e-12 of the larger side), the fractions sum to 1, and the
    anion share is below the intact one."""
    pop = _pop()
    env = CELLS[cell]
    f, fd = pop.charge_matrix(env), pop._charge_deh(env)
    assert fd is not f and np.allclose(fd.sum(axis=1), 1.0, atol=1e-12)
    up = pop._single_up(env)
    up[:, 0] += P.ASSOCIATIVE_DETACHMENT * env.n_h
    down = pop._capture_rates(env.temperature_k) * env.n_e + pop._proton_down(env, f)
    live = pop._live(P.field_shape(env))
    for s in range(len(pop.library)):
        for i in range(len(pop.zs) - 1):
            if live[s, i] and live[s, i + 1]:
                a, b = fd[s, i] * up[s, i], fd[s, i + 1] * down[s, i + 1]
                assert abs(a - b) <= 1e-12 * max(a, b), (cell, pop.library[s].name, i)
    assert np.all(fd[:, 0] <= f[:, 0])


@pytest.mark.parametrize("cell", ["C54 transition", "V14 diffuse"])
def test_per_k_dehydrogenated_thresholds(cell):
    """``Params.fdeh_thresholds = "per_k"`` (clean-up topic 9, H1, U33): with no threshold shifts its three solves are
    the intact one and the chain is "intact"'s to 1e-14; with the ladder's shifts f_1 ... f_3 are normalised charge
    fractions, f_1 is ``_charge_deh``'s, and f_2, f_3 differ from it (the chain's N_H0-2 and N_H0-3 take them)."""
    env = CELLS[cell]
    flat, flat_k = _pop(Params(threshold_shifts="none")), _pop(Params(threshold_shifts="none", fdeh_thresholds="per_k"))
    assert flat._charge_deh_k(env) is None
    fk = flat_k._charge_deh_k(env)
    for a in fk:
        np.testing.assert_allclose(a, flat._charge_deh(env), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(flat_k.charge_matrix(env), flat.charge_matrix(env), rtol=1e-14, atol=1e-14)
    for a, b in zip(flat_k._chain_distributions(env), flat._chain_distributions(env)):
        np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-14)
    pk = _pop(Params(fdeh_thresholds="per_k"))
    fk = pk._charge_deh_k(env)
    assert fk[0] is pk._charge_deh(env)
    for a in fk:
        assert np.allclose(a.sum(axis=1), 1.0, atol=1e-12) and np.all(a >= 0.0)
    assert not np.allclose(fk[1], fk[0], rtol=1e-6, atol=0.0)
    with pytest.raises(ValueError, match="fdeh_thresholds"):
        P.Population(_raw(), WINDOWS, params=Params(fdeh_thresholds="pk"), cache_dir=_cache_dir()).charge_matrix(env)


@pytest.mark.parametrize("cell", ["C54 transition", "V14 diffuse"])
def test_chain_addition_of_anions_is_associative_detachment(chains, cell):
    """The chain's H addition below N_H0 is the dehydrogenated charge fractions' average of the cations' and neutrals'
    rates and, for the anion, ASSOCIATIVE_DETACHMENT n(H) alone (the "as_neutral" addition does not reach it); the
    emission weights take the intact fractions at k = 0 and the dehydrogenated ones below."""
    pop, _, caps = chains[cell]
    env = CELLS[cell]
    fd = pop._charge_deh(env)
    add = pop._addition_rates(env)
    add[:, 0] = P.ASSOCIATIVE_DETACHMENT * env.n_h
    for s, cap in enumerate(caps):
        assert cap[4] == pytest.approx(float(fd[s] @ add[s]), rel=1e-12)
    W, f = pop.emission_weights(env), pop.charge_matrix(env)
    h = pop.hydrogenation_fractions(env)[0]
    assert np.allclose(W[:, :, 0], f * h[:, None, 0], rtol=1e-12, atol=0.0)
    assert np.allclose(W[:, :, 1:], fd[:, :, None] * h[:, None, 1:], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("cell", ["C54 transition", "V14 diffuse"])
def test_sequential_chain_addition_of_anions_is_associative_detachment(seq_chains, cell):
    """The sequential twin of the test above: the jump chain's addition is the same dehydrogenated-fraction average,
    the anion's ASSOCIATIVE_DETACHMENT n(H) alone."""
    pop, _, caps = seq_chains[cell]
    env = CELLS[cell]
    fd = pop._charge_deh(env)
    add = pop._addition_rates(env)
    add[:, 0] = P.ASSOCIATIVE_DETACHMENT * env.n_h
    for s, (_, k_add) in enumerate(caps):
        assert k_add == pytest.approx(float(fd[s] @ add[s]), rel=1e-12)


def test_no_atomic_h_no_anion_or_ad_all_keep_one_charge_solve():
    """Where the dehydrogenated molecules' charge fractions cannot differ (no atomic H; no anion slot; associative
    detachment out of every anion, "all", which the intact solve has already), ``_charge_deh`` is ``charge_matrix``
    itself, and the chain's addition is the intact fractions' average (the anion's ASSOCIATIVE_DETACHMENT n(H))."""
    from dataclasses import replace

    no_h = replace(CELLS["C54 transition"], n_h=0.0)
    pop = _pop()
    assert pop._charge_deh(no_h) is pop.charge_matrix(no_h)
    assert np.all(pop._chain_terms(no_h)[2] == 0.0)
    env = CELLS["C54 transition"]
    allp = _pop(Params(associative_detachment="all"))
    f = allp.charge_matrix(env)
    assert allp._charge_deh(env) is f
    add = allp._addition_rates(env)
    add[:, 0] = P.ASSOCIATIVE_DETACHMENT * env.n_h
    assert np.array_equal(allp._chain_terms(env)[2], np.einsum("sz,sz->s", f, add))
    mol = _raw(("C54H18 (37)",))[0]
    keep = lambda d: {z: v for z, v in d.items() if z >= 0}            # noqa: E731
    no_anion = P.Population([replace(mol, species=keep(mol.species), uids=keep(mol.uids),
                                     ionisation_ev=keep(mol.ionisation_ev), ea_ev=None, _cache={})], WINDOWS)
    assert no_anion.zmin == 0
    f = no_anion.charge_matrix(env)
    assert no_anion._charge_deh(env) is f
    assert np.array_equal(no_anion._chain_terms(env)[2], np.einsum("sz,sz->s", f, no_anion._addition_rates(env)))


# -- H2 and H uptake (E1) ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cell", list(CELLS))
def test_h2_and_h_sink_close_the_chains_h_budget(chains, cell):
    """``hydrogenation_summary``'s "h2" is the chain's H2 release, sum f kH2 of the rates it solves (to 1e-12), and
    "h_uptake" its H addition; ``gas_rates``' h_sink (2 h2_source + the H-bearing states' protons, review R3) equals the
    H uptake less the neutral H atoms released (gate G-H2, to 1e-12 of the uptake: that difference cancels where the
    molecules are bare)."""
    pop, dists, caps = chains[cell]
    env = CELLS[cell]
    summ = pop.hydrogenation_summary(env)
    for s, (p, (nh0, solo, lh, lh2, k_add, per_mol, per_h)) in enumerate(zip(dists, caps)):
        kH, kH2 = P._chain_rates(nh0, solo, lh, lh2, per_mol, per_h)
        assert summ["h2"][s] == pytest.approx(float(p @ kH2), rel=1e-12, abs=1e-300)
        assert summ["h_uptake"][s] == pytest.approx(k_add * float(p[:nh0].sum()), rel=1e-12, abs=1e-300)
    x = np.array([1e-7, 3e-7, 2e-7])
    g = pop.gas_rates(env, x)
    flows = pop._chain_h_flows(env)
    want = float(x @ (flows["h_uptake"] - flows["h_atoms"]))
    assert g["h_sink"] >= 0.0
    assert abs(g["h_sink"] - want) <= 1e-12 * float(x @ flows["h_uptake"]), (cell, g["h_sink"], want)


def test_population_raises_on_rate_form_while_baseline_keeps_it():
    """``Params.rate_form`` sets BaselineModel's rates only: a Population raises on anything but "rrkm" (before clean-up
    topic 5a it ignored it silently), while BaselineModel still takes "arrhenius_te" (its k(E) changes)."""
    from dataclasses import replace

    from pycalima.pahchem.baseline import BaselineModel

    with pytest.raises(ValueError, match="rate_form sets BaselineModel's rates only"):
        P.Population(_raw(("C24H12 (18)",)), WINDOWS, params=replace(Params(), rate_form="arrhenius_te"), cache_dir=_cache_dir())
    sp = _raw(("C24H12 (18)",))[0].species[0]
    ka = BaselineModel("C24", sp, Params())._channel_rate(12, 1, "H")
    kb = BaselineModel("C24", sp, replace(Params(), rate_form="arrhenius_te"))._channel_rate(12, 1, "H")
    assert ka.shape == kb.shape and not np.allclose(ka, kb)


# -- sequential loss products (F1, Params.loss_products = "sequential") ------------------------------------------------
SEQ = Params(loss_products="sequential")
#: "cold" spelled out: the default is "sequential" since clean-up topic 8, E2
COLD = Params(loss_products="cold")
SEQ_CELLS = ("C54 transition", "V14 diffuse")


def _seq_k(pop, env):
    """[K[m, n - 1, h]] of every molecule of the sequential chain at ``env`` (``Population._h_jump_rates``)."""
    lh, lh2, k_add, per_mol, per_h = pop._chain_terms(env)
    return pop._h_jump_rates(env, lh, lh2, per_mol, per_h), k_add


def test_sequential_outcomes_conserve_probability():
    """``SeqCascade``: each column of the outcome distribution sums to 1, and the H-first (H2-first) events sum to the
    cold single-event yields P(H) (P(H2)), to 1e-12, for C24H12+ (every H-loss event above 13.6 eV removes >= 2 H). Without
    the pericondensed C2H2 of clean-up topic 6, E2 (``c2h2_peri=None``): with it, a hot product can lose C2H2 after its
    first H (up to 2e-3 of the H-first events above 14 eV end with one H)."""
    mol = P.calibrate_thresholds(_raw(("C24H12 (18)",)))[0]
    p = replace(Params(), c2h2_peri=None)
    inp = P._basis_inputs(mol, 1, ("draine",), 100.0, 21.5 * 8065.54, p)
    for ker in ("klots", "zero"):
        sq = P.SeqCascade(inp["ladder"], inp["extras"], mol.edges.get("solo", 0), p.h_even, p.h_odd, p.h2, 45.0, ker)
        _, Y = P._single_event_yields(*inp["ladder"][0], p.h_even, p.h_odd, p.h2, 45.0, inp["extras"][0])
        vh, vh2 = sq.first(0)
        assert np.abs(sq.outcomes(0).sum(axis=0) - 1.0).max() <= 1e-12
        assert np.abs(vh.sum(axis=0) - Y["H"]).max() <= 1e-12
        assert np.abs(vh2.sum(axis=0) - Y["H2"]).max() <= 1e-12
        n_o, _ = P.seq_outcomes()
        e = sq.energy_cm >= 14.0 * 8065.54
        assert np.all(vh[n_o == 1][:, e].sum(axis=0) <= 1e-6 * vh[:, e].sum(axis=0))


def test_sequential_tables_sum_to_the_cold_tables():
    """The sequential photon tables summed over outcomes are the bases' ladder_h and ladder_h2 (to 1e-12)."""
    pop = _pop(SEQ)
    shape = P.field_shape(CELLS["C54 transition"])
    jh, jh2, _, _ = pop._seq_ladders(shape)
    th, th2, _, _ = pop._ladders(shape)
    assert np.abs(jh.sum(axis=3) - th).max() <= 1e-12 * th.max()
    assert np.abs(jh2.sum(axis=3) - th2).max() <= 1e-12 * th2.max()


@pytest.mark.parametrize("cell", SEQ_CELLS)
def test_sequential_with_an_infinite_ker_is_cold(cell):
    """With a KER that takes the whole residual energy (``Params.loss_ker`` 1e3 eV, the test hook) every event removes
    one H or one H2: the sequential chain is the cold chain (1e-10 in ln f where f > 1e-300) and so is its H2."""
    env = CELLS[cell]
    cold, seq = _pop(COLD), _pop(Params(loss_products="sequential", loss_ker=1e3))
    for a, b in zip(cold._chain_distributions(env), seq._chain_distributions(env)):
        on = a > 1e-300
        assert np.array_equal(on, b > 1e-300)
        assert np.max(np.abs(np.log(a[on]) - np.log(b[on]))) <= 1e-10, cell
    np.testing.assert_allclose(seq._chain_h_flows(env)["h2"], cold._chain_h_flows(env)["h2"], rtol=1e-10, atol=1e-300)


@pytest.mark.parametrize("cell", SEQ_CELLS)
def test_sequential_h_budget_closes_with_jumps(cell):
    """With -n jumps the H taken equals the H atoms (protons included) + 2 x H2 released, to 1e-10 of the uptake, and an
    event removing n H counts n (-H-H: 2 H atoms, no H2)."""
    pop = _pop(SEQ)
    fl = pop._chain_h_flows(CELLS[cell])
    lost = fl["h_atoms"] + fl["protons"] + 2.0 * fl["h2"]
    assert np.all(np.abs(fl["h_uptake"] - lost) <= 1e-10 * np.maximum(fl["h_uptake"], 1e-300)), cell


@pytest.mark.parametrize("cell", SEQ_CELLS)
def test_sequential_events_sum_to_the_cold_losses_between_the_nodes(cell):
    """At a G0 between the table nodes (2e3, 1.7) the sequential events summed over outcomes are the cold chain's H and
    H2 losses (its lh + lh2 less the single steps the sequential chain keeps), to round-off (review S1: each outcome
    interpolated log-log on its own summed to 2.6e-2 less for C54H18)."""
    env = CELLS[cell]
    assert not np.isin(env.g0, P.K_H_G0_GRID)
    cold, seq = _pop(COLD), _pop(SEQ)
    lh_c, lh2_c = cold._chain_terms(env)[:2]
    lh_s, lh2_s = seq._chain_terms(env)[:2]
    jh, jh2 = seq._chain_jumps(env)
    want = (lh_c + lh2_c) - (lh_s + lh2_s)
    assert np.all(np.abs((jh + jh2).sum(axis=2) - want) <= 1e-12 * np.maximum(want.max(axis=1, keepdims=True), 1e-300))


def _dense_jumps(K, k_add, digits=60):
    mp = pytest.importorskip("mpmath")
    Kn = K.sum(axis=2)
    n = Kn.shape[0]
    with mp.workdps(digits):
        Q = mp.zeros(n, n)
        for m in range(n):
            for q in range(1, min(m, Kn.shape[1]) + 1):
                Q[m, m - q] += mp.mpf(float(Kn[m, q - 1]))
            if m < n - 1:
                Q[m, m + 1] += mp.mpf(float(k_add))
            Q[m, m] = -mp.fsum(Q[m, j] for j in range(n) if j != m)
        A = Q.T
        for j in range(n):
            A[n - 1, j] = 1
        b = mp.zeros(n, 1)
        b[n - 1] = 1
        return np.array([float(v) for v in mp.lu_solve(A, b)])


@pytest.mark.parametrize("cell", SEQ_CELLS)
def test_jump_kernels_agree_with_a_dense_solve(cell):
    """The jump chain's numba kernel and ``_chain_jumps_exact`` agree with a 60-digit dense solve to 1e-10 in ln f
    (f > 1e-300); the least squares (``_chain_jumps_numpy``, the solve without addition) to 1e-8 absolute (it resolves f only to
    ~1e-9 absolute, as the cold chain's least squares, pahchem audit m2)."""
    K, k_add = _seq_k(_pop(SEQ), CELLS[cell])
    for Ks, ka in zip(K, k_add):
        d = _dense_jumps(Ks, ka)
        on = d > 1e-300
        for x in (P._chain_distribution_jumps(Ks, ka), P._chain_jumps_exact(Ks.sum(axis=2), ka)):
            assert np.array_equal(on, x > 1e-300)
            assert np.max(np.abs(np.log(x[on]) - np.log(d[on]))) <= 1e-10, cell
        assert np.max(np.abs(P._chain_jumps_numpy(Ks, ka) - d)) <= 1e-8, cell


def test_sequential_option_checks():
    """loss_ker takes its three forms and loss_products its two; "sequential" builds on both chains (topic 8, E2)."""
    from dataclasses import replace

    lib = _raw(("C24H12 (18)",))
    P.Population(lib, WINDOWS, params=replace(SEQ, hydrogen_chain="joint"), cache_dir=_cache_dir())
    with pytest.raises(ValueError, match="loss_ker"):
        P.Population(lib, WINDOWS, params=replace(SEQ, loss_ker="hot"), cache_dir=_cache_dir())
    with pytest.raises(ValueError, match="loss_products"):
        P.Population(lib, WINDOWS, params=replace(SEQ, loss_products="warm"), cache_dir=_cache_dir())


@pytest.mark.parametrize("cell", SEQ_CELLS)
def test_joint_sequential_jumps_conserve_probability_and_follow_the_averaged_chain(cell):
    """E2 (U27): under "sequential" the joint (Z, N_H) chain takes the loss events by outcome, n H removed (h as H2), of
    the charge-averaged chain's distribution: every column of its generator (the rates out of a state) sums to 0, it
    holds -n jumps, and its f(N_H) marginal is as close to the charge-averaged chain's as under "cold" (the two chains
    differ by design: a charge per N_H, shifted thresholds, super-H states; within 5 % + 1e-3 of the cold gap)."""
    from dataclasses import replace

    env = CELLS[cell]
    gaps = {}
    for lp in ("cold", "sequential"):
        params = Params(loss_products=lp)
        joint, avg = _pop(replace(params, hydrogen_chain="joint")), _pop(params)
        gaps[lp] = 0.0
        for s, ((_, F), p, net) in enumerate(zip(joint.joint_fractions(env), avg._chain_distributions(env),
                                                 joint.joint_networks(env))):
            Q = net.generator()
            assert np.abs(np.asarray(Q.sum(axis=0))).max() <= 1e-12 * np.abs(Q.diagonal()).max()
            if lp == "sequential":
                assert any(q.dnh <= -2 and q.h2_released == 0 for q in net.processes)
            gaps[lp] = max(gaps[lp], float(np.abs(F.sum(axis=0)[:p.size] - p).max()))
    assert gaps["sequential"] <= 1.05 * gaps["cold"] + 1e-3, gaps


def _one_charge(name):
    """``name``'s neutral alone (no ion or anion species, ``charge_ladder = "library"``): a population with one live
    charge, where the joint chain has nothing to resolve in Z."""
    mol = _raw((name,))[0]
    keep = lambda d: {z: v for z, v in d.items() if z == 0}             # noqa: E731
    return replace(mol, species=keep(mol.species), uids=keep(mol.uids), ionisation_ev=keep(mol.ionisation_ev),
                   ea_ev=None, _cache={})


@pytest.mark.parametrize("lp", ["cold", "sequential"])
@pytest.mark.parametrize("name", ["C24H12 (18)", "C54H18 (37)"])
def test_joint_chain_with_one_charge_is_the_averaged_chain(name, lp):
    """Review R2-L3, the exact gate: with one live charge, unshifted thresholds and no super-H states the joint chain's
    N_H marginal is the charge-averaged chain's, to 1e-10 in ln f (f > 1e-300) and 1e-12 absolute, under both loss
    products (under "sequential" the joint per-charge events, H2-first ones included, map as the averaged chain's)."""
    base = Params(threshold_shifts="none", superh_levels=0, loss_products=lp, charge_ladder="library")
    mol = _one_charge(name)
    avg = P.Population([mol], WINDOWS, params=base, cache_dir=_cache_dir())
    joint = P.Population([mol], WINDOWS, params=replace(base, hydrogen_chain="joint"), cache_dir=_cache_dir())
    env = CELLS["C54 transition"]
    assert avg.zs == (0,) and avg._live(avg._shape(env)).all()
    a, j = avg._chain_distributions(env)[0], joint._chain_distributions(env)[0]
    on = a > 1e-300
    assert np.array_equal(on, j > 1e-300)
    assert np.max(np.abs(np.log(j[on]) - np.log(a[on]))) <= 1e-10
    assert np.abs(j - a).max() <= 1e-12


def test_joint_chain_warns_on_events_past_the_budget(monkeypatch):
    """Review R2-L1: the joint chain warns once, per charge, on the events past SEQ_N_MAX as ``_h_jump_rates`` does
    (the threshold forced to -1 here so that any event trips it)."""
    base = Params(threshold_shifts="none", superh_levels=0, charge_ladder="library", hydrogen_chain="joint")
    joint = P.Population([_one_charge("C24H12 (18)")], WINDOWS, params=base)
    monkeypatch.setattr(P, "SEQ_OVER_WARN", -1.0)
    with pytest.warns(UserWarning, match=r"sequential losses: .* Z = \+0 N_H0-"):
        joint.joint_networks(CELLS["C54 transition"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        joint._warn_seq_over(np.ones((1, 1, P.N_EMITTING, P.SEQ_SLOTS)), CELLS["C54 transition"])   # once only


def test_population_chains_take_the_sequential_jumps():
    """E2: ``hydrogen_tracking.population_chains`` under "sequential" carries the chain's events by outcome, and its
    steady state is the population's (``_chain_distributions``)."""
    from pycalima.pahchem import hydrogen_tracking

    pop = _pop(SEQ)
    for cell in SEQ_CELLS:
        env = CELLS[cell]
        for net, p in zip(hydrogen_tracking.population_chains(pop, env), pop._chain_distributions(env)):
            assert any(q.dnh <= -2 and q.h2_released == 0 for q in net.processes)
            assert np.allclose(net.steady_state()[0], p, rtol=1e-6, atol=1e-12)


# -- review findings (R1-R5) ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cell", ["translucent", "V14 diffuse"])
def test_deposit_emission_of_dehydrogenated_members_takes_their_charge_fractions(cell, monkeypatch):
    """Review R1: the deposits' emission of N_H0 is evaluated on charge_matrix's fractions and that of N_H0-1 ... on
    ``_charge_deh``'s, as ``emission_weights`` weights the bases: with f_deh replaced by f, N_H0's part is unchanged
    (bitwise) and the dehydrogenated members' part moves."""
    env = CELLS[cell]
    pop = P.Population(_raw(), WINDOWS)
    h = pop.emission_weights(env).sum(axis=1)
    h0, h1 = h.copy(), h.copy()
    h0[:, 1:], h1[:, 0] = 0.0, 0.0
    a0, a1 = pop._deposit_bands(env, h0), pop._deposit_bands(env, h1)
    assert pop._two_solves(env)
    monkeypatch.setattr(pop, "_charge_deh", pop.charge_matrix)
    b0, b1 = pop._deposit_bands(env, h0), pop._deposit_bands(env, h1)
    assert np.array_equal(a0, b0)
    assert np.abs(a1[0] - b1[0]).max() > 1e-6 * np.abs(b1[0]).max()          # C24H12, whose f_deh differs


def _proton_mismatch(pop, env, x):
    """|chain protons - proton_source| / proton_source (review R2): the protons h_sink holds (``_chain_h_flows``, h_sink
    = 2 h2_source + them) against ``gas_rates``' proton_source, and proton_source."""
    g = pop.gas_rates(env, x)
    chain = float(x @ pop._chain_h_flows(env)["protons"])
    return abs(chain - g["proton_source"]) / g["proton_source"], g["proton_source"]


@pytest.mark.parametrize("cell", ["translucent", "dense (topic 4)"])
def test_h_sink_holds_proton_source_to_proton_downs_approximation(chains, cell):
    """Review R2: h_sink - 2 h2_source (the chain's H-bearing protons) is ``proton_source`` to the approximation of
    ``_proton_down`` (its deposits on f for every N_H, the chain's N_H0-1 ... on f_deh), within 1e-3 (5.5e-4 in the
    translucent cell, 8e-6 dense)."""
    pop = chains[cell][0]
    r, ps = _proton_mismatch(pop, CELLS[cell], np.array([1e-7, 3e-7, 2e-7]))
    assert ps > 0.0 and r <= 1e-3, (cell, r)


@pytest.mark.parametrize("cell", ["translucent", "dense (topic 4)"])
def test_sequential_h_sink_holds_proton_source_to_proton_downs_approximation(seq_chains, cell):
    """The sequential twin of the test above (its protons are the jumps' n - 2h atoms that are protons), within 1e-3."""
    pop = seq_chains[cell][0]
    r, ps = _proton_mismatch(pop, CELLS[cell], np.array([1e-7, 3e-7, 2e-7]))
    assert ps > 0.0 and r <= 1e-3, (cell, r)


@pytest.mark.slow
def test_h_sink_holds_proton_source_with_a_routed_top():
    """Review R2 with a routed top (``_routed``: C150H30, C216H36), the 100 eV field of ``check_charge_ladder_euv`` at psi
    1e6: the past-top protons are weighted (1 - f(N_H = 0)) f_mix in proton_source, over the chain's H-bearing states in
    h_sink; within 1e-2."""
    names = ("C24H12 (18)", "C150H30 (612)", "C216H36 (615)")
    pop = P.Population(_raw(names), WINDOWS, cache_dir=_cache_dir())
    assert pop._routed().any()
    ne = 1e4 * 100 / 1e6
    env = Environment("euv", 1e4, 1e3, ne, 1e4, 40000, field_e_max_ev=100.0, ions=(("H+", ne),))
    r, ps = _proton_mismatch(pop, env, np.array([1e-7, 1e-7, 1e-7]))
    assert ps > 0.0 and r <= 1e-2, r


# -- second review (S1-S4) ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cell", ["translucent", "hot"])
def test_loss_rates_protons_are_the_chains_proton_flow(cell):
    """Clean-up topic 6, C1 (G-Hp): ``loss_rates``' "Hp" is every proton the charge-averaged chain emits,
    ``_chain_h_flows``' "protons" (the deep states and the past-top protons included), to 1e-12; it is at least the
    emitting states' share (review S4's quantity: ``_chain_terms``' lhp weighted by the hydrogenation fractions)."""
    pop, env = (_pop(Params(hot_gas=True)), HOT) if cell == "hot" else (_pop(), CELLS[cell])
    assert pop._two_solves(env)
    hp = pop.loss_rates(env)["Hp"]
    np.testing.assert_allclose(hp, pop._chain_h_flows(env)["protons"], rtol=1e-12, atol=0.0)
    h = pop.emission_weights(env).sum(axis=1)
    emitting = (h * pop._chain_terms(env, protons=True)[5]).sum(axis=1)
    assert np.all(hp >= emitting * (1.0 - 1e-12))


def test_bare_skeleton_destruction_takes_the_dehydrogenated_fractions(monkeypatch):
    """Review S4: ``destruction_rates`` takes the bare skeleton's deposits at ``_charge_deh``'s fractions (before:
    charge_matrix's), and its events move when those are replaced by charge_matrix's (C54H18 in the translucent cell:
    x3.1 in "C", 6.5e-116 -> 2.0e-115 s^-1)."""
    env = CELLS["translucent"]
    pop = P.Population(_raw(), WINDOWS)
    assert pop._two_solves(env)
    seen, flows = [], pop._deposit_flows

    def spy(e, f=None):
        seen.append(f)
        return flows(e, f)
    monkeypatch.setattr(pop, "_deposit_flows", spy)
    a = pop.destruction_rates(env)
    assert any(f is not None and np.array_equal(f, pop._charge_deh(env)) for f in seen)
    monkeypatch.setattr(pop, "_charge_deh", pop.charge_matrix)
    b = pop.destruction_rates(env)
    assert a["C"][1] > 2.0 * b["C"][1]


def test_sequential_deposit_response_sums_to_the_cold_yields():
    """Review S2: ``deposit_response_seq`` summed over outcomes is ``deposit_response``'s P(H), P(H2) of every member, on a
    capture set ("rec" of C24H12 and C54H18 neutrals), to 1e-12; ``Population._response_seq`` is it."""
    pop = _pop(SEQ)
    for mol in pop.library[:2]:
        inp = P._response_inputs(mol, 0, pop.de_cm, pop.e_max_cm, pop.p, "rec")
        R = P.deposit_response_seq(*inp, n_solo=mol.edges.get("solo", 0), loss_ker="klots")
        D = P.deposit_response(*inp)
        assert R.shape[0] == len(D) and R.shape[1] == len(D[0])
        for row, members in enumerate(D):
            for m, (_, p_h, p_h2, _, _) in enumerate(members):
                assert abs(R[row, m, 0].sum() - p_h) <= 1e-12, (mol.name, row, m)
                assert abs(R[row, m, 1].sum() - p_h2) <= 1e-12, (mol.name, row, m)
        assert np.array_equal(pop._response_seq(mol, 0, "rec"), R)


def test_sequential_deposit_jumps_sum_to_the_deposit_losses():
    """Review S2: ``_deposit_jumps`` summed over outcomes is ``_deposit_losses``' H and H2 losses (charge_matrix's and
    f_deh's fractions, translucent cell), to 1e-12 of the largest."""
    pop, env = _pop(SEQ), CELLS["translucent"]
    for f in (pop.charge_matrix(env), pop._charge_deh(env)):
        dh, dh2 = pop._deposit_jumps(env, f)
        dlh, dlh2, _, _ = pop._deposit_losses(env, f)
        assert dlh.max() > 0.0
        assert np.abs(dh.sum(axis=2) - dlh).max() <= 1e-12 * dlh.max()
        assert np.abs(dh2.sum(axis=2) - dlh2).max() <= 1e-12 * max(dlh2.max(), 1e-300)


def test_sequential_tables_close_the_energy_with_a_zero_ker():
    """Review S2: ``build_seq_tables`` of C24H12+ and C54H18+ (C54 transition shape): with KER = 0 the products keep
    what the H and H2 sinks take less E0 per event, reinjected = sink_power - sink_extras - E0(H) sum jh - E0(H2) sum jh2
    (to 1e-10 of the sink; sink_extras the C2H2 and proton channels', which are not followed),
    with "klots" 0 <= reinjected <= that, with an infinite KER reinjected = 0; sink_power is the same for all three."""
    pop = _pop(SEQ)
    shape = P.field_shape(CELLS["C54 transition"])
    for mol in pop.library[:2]:
        inp = pop._seq_inputs(mol, 1, shape)
        t = {k: P.build_seq_tables(**(inp | {"loss_ker": k})) for k in ("zero", "klots", 1e3)}
        sq = P.SeqCascade(inp["ladder"], inp["extras"], inp["n_solo"], pop.p.h_even, pop.p.h_odd, pop.p.h2, 45.0,
                          "zero", inp.get("parent_odd", False))
        for k in range(4):
            sink = t["zero"].sink_power[k]
            assert sink.max() > 0.0, (mol.name, k)
            e_h, e_h2 = sq.e0_cm(k)
            assert np.all(t["zero"].sink_extras[k] >= 0.0) and np.all(t["zero"].sink_extras[k] <= sink)
            kept0 = (sink - t["zero"].sink_extras[k] - e_h * t["zero"].jh[k].sum(axis=0)
                     - e_h2 * t["zero"].jh2[k].sum(axis=0))
            assert np.abs(t["zero"].reinjected[k] - kept0).max() <= 1e-10 * sink.max(), (mol.name, k)
            assert np.all(t["klots"].reinjected[k] >= 0.0)
            assert np.all(t["klots"].reinjected[k] <= kept0 * (1.0 + 1e-12) + 1e-300)
            assert np.all(t[1e3].reinjected[k] == 0.0)
            for v in ("klots", 1e3):
                assert np.array_equal(t[v].sink_power[k], sink)
    pw = pop.loss_power(CELLS["C54 transition"])                      # between the nodes
    assert np.all(pw["reinjected"] >= 0.0) and np.all(pw["reinjected"] <= pw["sink"] * (1.0 + 1e-12))


def test_sequential_h_atoms_count_every_h_of_an_event_without_h2():
    """Review S2: with the H2 channel shut (its E0 1e3 eV) and KER = 0 the chain releases no H2, and its H atoms
    (protons included) are sum_m p(m) sum_n n K[m, n - 1] over events removing n H (C24H12, V14 diffuse cell), where
    events of n >= 2 exist."""
    pop = P.Population(_raw(("C24H12 (18)",)), WINDOWS,
                       params=Params(loss_products="sequential", loss_ker="zero", h2=(1e3, 40.0)), cache_dir=_cache_dir())
    env = CELLS["V14 diffuse"]
    lh, lh2, _, per_mol, per_h = pop._chain_terms(env)
    K = pop._h_jump_rates(env, lh, lh2, per_mol, per_h)
    fl = pop._chain_h_flows(env)
    n = np.arange(1, P.SEQ_N_MAX + 1)
    for s, p in enumerate(pop._chain_distributions(env)):
        assert np.all(K[s][:, :, 1:] == 0.0)
        assert (p @ K[s][:, 1:, 0].sum(axis=1)) > 1e-6 * (p @ K[s][:, 0, 0])
        assert fl["h2"][s] == 0.0
        want = float(p @ (K[s][:, :, 0] * n).sum(axis=1))
        assert abs(fl["h_atoms"][s] + fl["protons"][s] - want) <= 1e-12 * want


@pytest.mark.parametrize("cell", ["V14 diffuse", "C54 transition"])
def test_cold_ignores_loss_ker_bitwise(cell):
    """Review S2: under "cold" products (the default until clean-up topic 8, E2) ``Params.loss_ker`` changes nothing,
    bitwise (the chain, its H flows), and the cold chain never builds the sequential tables."""
    a, b = _pop(COLD), _pop(Params(loss_products="cold", loss_ker="zero"))
    env = CELLS[cell]
    for x, y in zip(a._chain_distributions(env), b._chain_distributions(env)):
        assert np.array_equal(x, y)
    for k, v in a._chain_h_flows(env).items():
        assert np.array_equal(v, b._chain_h_flows(env)[k])
    assert not any(isinstance(k, tuple) and k[0] == "seq" for k in b._arrays)


def test_sequential_over_share_is_the_jumps_past_the_budget():
    """Review S2: ``seq_over_share`` is the share of ``_chain_jumps``' events in SEQ_OVER, in [0, 1], and <= 1e-3 at
    G0 <= 1e4 for N_C >= 24 (C54 transition and V14 diffuse cells)."""
    pop = _pop(SEQ)
    for cell in ("C54 transition", "V14 diffuse"):
        env = CELLS[cell]
        sh = pop.seq_over_share(env)
        jh, jh2 = pop._chain_jumps(env)
        tot = (jh + jh2).sum(axis=2)
        on = tot > 0.0
        np.testing.assert_allclose(sh[on], ((jh + jh2)[:, :, P.SEQ_OVER])[on] / tot[on], rtol=1e-14, atol=0.0)
        assert np.all(sh >= 0.0) and sh.max() <= 1e-3, cell


def test_sequential_responses_are_batched_and_stored_bitwise(tmp_path, monkeypatch):
    """Review2 §8: ``_response_seq`` is built in ``_responses_seq``' batch (through ``_run_jobs``) and stored on disk;
    each R is bitwise the old in-memory call, ``deposit_response_seq`` on the inputs' head with the molecule's n_solo and
    ``Params.loss_ker``, and a fresh Population reads the same R back from disk without building any."""
    env = CELLS["translucent"]
    mol = _raw(("C24H12 (18)",))
    monkeypatch.setattr(P, "_RESPONSE_SEQ_MEMO", {})     # built here, not taken from an earlier test's process memo
    a = P.Population(mol, WINDOWS, cache_dir=tmp_path)
    a._loss_kernel(env, seq=True)
    assert a._resp_seq and (tmp_path / "responses_seq").is_dir()
    for (i, z, which), R in a._resp_seq.items():
        m = a.library[0]
        inp = P._response_inputs(m, z, a.de_cm, a.e_max_cm, a.p, which)
        old = P.deposit_response_seq(*inp[:10], n_solo=m.edges.get("solo", 0), loss_ker=a.p.loss_ker,
                                     coarse=P._coarse_response(inp))          # the "heat" sets' bin (review R3)
        assert np.array_equal(old, R), which
    monkeypatch.setattr(P, "_RESPONSE_SEQ_MEMO", {})
    monkeypatch.setattr(P, "_build_response_seq", lambda inp: pytest.fail("rebuilt a stored response"))
    b = P.Population(mol, WINDOWS, cache_dir=tmp_path)
    b._loss_kernel(env, seq=True)
    assert set(a._resp_seq) != set() and len(b._resp_seq) == len(a._resp_seq)
    for k, R in a._resp_seq.items():
        kb = (id(b.library[0]),) + k[1:]
        assert np.array_equal(b._resp_seq[kb], R)
