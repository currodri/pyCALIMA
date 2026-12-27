"""The charge balance with the gas (clean-up topic 4): invariants of the electron budget, the charge solve, the
recombination energy, the attachment kernels and the capture factors, on PAHdb v4.00's C24H12 and C54H18 on the
cold-limit ladder.

Ported from the topic's code-scan checks (results/pahchem/cleanup_2026-12/04-charge-balance/code, c01-c03, c05).
"""
import numpy as np
import pytest

from pycalima.pahchem import chemistry, dos
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

NAMES = ("C24H12 (18)", "C54H18 (37)")
WINDOWS = {"all": (1.0, 1e4)}
#: c01's cells: V14 diffuse (C+, H+) and a dense cloud (G0 1e-3, the old stars kept; Mg+ and C+)
DIFFUSE = Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None, ions=(("C+", 7e-3), ("H+", 1e-3)))
DENSE = Environment("dense", 1e-3, 1e4, 1e-3, 10.0, None, ions=(("Mg+", 1e-4), ("C+", 1e-4)))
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


# -- the electron budget ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ad", ["dehydrogenated", "all"])
@pytest.mark.parametrize("env", [DIFFUSE, DENSE], ids=["diffuse", "dense"])
def test_electron_source_is_the_protons_less_the_ion_driven_up_flux(ad, env):
    """``gas_rates``: charge transfer and mutual neutralisation free no electron, so in steady state electron_source =
    proton_source - (the ions' up-flux inside the chain), to 1e-12 of the capture flux, on the charge fractions the
    budget is evaluated on (``f_mix``: the intact and the dehydrogenated molecules' weighted by the chain, clean-up
    topic 5a D1, gate G-mix); no net flux crosses any cut of the intact chain (to 1e-12 of the larger of its two
    sides)."""
    pop = _pop(Params(associative_detachment=ad))
    x = np.ones(len(pop.library))
    g = pop.gas_rates(env, x)
    fm, f = g["f_mix"], g["f"]
    cap = pop._capture_rates(env.temperature_k) * env.n_e
    tops = np.array([max(m.charges) - pop.zmin for m in pop.library])
    ion_flux = fm * pop._ion_up(env)
    ion_in_chain = sum(ion_flux[s, :tops[s]].sum() for s in range(len(pop.library)))
    capture_flux = (fm * cap).sum()
    assert abs(g["electron_source"] - (g["proton_source"] - ion_in_chain)) <= 1e-12 * capture_flux
    up = pop._single_up(env)
    down = cap + pop._proton_down(env, f)
    live = pop._live(P.field_shape(env))
    for s in range(len(pop.library)):
        for i in range(len(pop.zs) - 1):
            if live[s, i] and live[s, i + 1]:
                a, b = f[s, i] * up[s, i], f[s, i + 1] * down[s, i + 1]
                assert abs(a - b) <= 1e-12 * max(a, b), (pop.library[s].name, i)


C24_TRANSITION = Environment("x", 0.3, 100.0, 0.1 * np.sqrt(0.3), 100.0, None, optical_isrf=0.0)


@pytest.mark.parametrize("env", [DIFFUSE, DENSE, C24_TRANSITION], ids=["diffuse", "dense", "C24 transition"])
def test_gas_heating_and_cooling_take_the_electron_budgets_fractions(env):
    """``gas_rates``' gamma_pe and lambda_rec are on f_mix, the fractions of its electron budget (clean-up topic 5a,
    D1b), to round-off; against charge_matrix's f they differ by <= 4 % for C24H12 and <= 1e-4 for C54H18."""
    pop = _pop()
    for s in range(len(pop.library)):
        x = np.zeros(len(pop.library))
        x[s] = 1.0
        g = pop.gas_rates(env, x)
        gm, lm = pop.photoelectric_heating(env, g["f_mix"])[0][s], pop.recombination_cooling(env, g["f_mix"])[0][s]
        assert g["gamma_pe"] == pytest.approx(gm, rel=1e-14, abs=0.0)
        assert g["lambda_rec"] == pytest.approx(lm, rel=1e-14, abs=0.0)
        tol = 0.04 if pop.library[s].nc < 54 else 1e-4
        assert abs(gm / pop.photoelectric_heating(env)[0][s] - 1.0) <= tol, (pop.library[s].name, env.name)
        assert abs(lm / pop.recombination_cooling(env)[0][s] - 1.0) <= tol, (pop.library[s].name, env.name)


# -- the charge solve against an exact dense solve --------------------------------------------------------------------
def _exact_stationary(Q, digits=40):
    """The steady state x Q = 0, sum x = 1, of the generator Q in ``digits`` digits (mpmath), with Q's diagonal the
    exact negative sum of its off-diagonals. A float null space of the same Q is off by up to ~1e-6 where f ~ 1e-10
    (clean-up topic 4 review, R3: its round-off in the diagonal, not the chain, sets the difference)."""
    mp = pytest.importorskip("mpmath")
    n = Q.shape[0]
    with mp.workdps(digits):
        A = mp.matrix(n, n)
        for r in range(n):
            for c in range(n):
                if r != c and Q[c, r] != 0.0:
                    A[r, c] = mp.mpf(float(Q[c, r]))
        for c in range(n):
            A[c, c] = -mp.fsum(mp.mpf(float(Q[c, k])) for k in range(n) if k != c and Q[c, k] != 0.0)
        for c in range(n):
            A[n - 1, c] = mp.mpf(1)
        b = mp.matrix(n, 1)
        b[n - 1] = mp.mpf(1)
        x = mp.lu_solve(A, b)
        return np.array([float(x[i]) for i in range(n)])


def _dense_agreement(pop, env, f, with_protons):
    """(max |f - f_exact| / f over f > 1e-10, max |row sum| / max |Q|): the generator Q of each molecule's live slots
    from the solve's own arrays (steps landing on no live slot dropped, as the chain drops them), its exact steady
    state (``_exact_stationary``)."""
    live = pop._live(P.field_shape(env))
    up = pop._single_up(env)
    down = pop._capture_rates(env.temperature_k) * env.n_e
    if with_protons:
        down = down + pop._proton_down(env, f)
    steps = pop._jump_rates(env, up)
    steps = [up] if steps is None else steps
    worst, rows = 0.0, 0.0
    for s in range(len(pop.library)):
        idx = np.nonzero(live[s])[0]
        n = idx.size
        Q = np.zeros((n, n))
        for a, i in enumerate(idx):
            for j, k in enumerate(steps, start=1):
                if k[s, i] > 0.0 and a + j < n:
                    Q[a, a] -= k[s, i]
                    Q[a, a + j] += k[s, i]
            if a > 0:
                Q[a, a] -= down[s, i]
                Q[a, a - 1] += down[s, i]
        rows = max(rows, float(np.abs(Q.sum(axis=1)).max() / np.abs(Q).max()))
        v = _exact_stationary(Q)
        m = f[s, idx] > 1e-10
        worst = max(worst, float(np.max(np.abs(f[s, idx][m] - v[m]) / f[s, idx][m])))
    return worst, rows


@pytest.mark.parametrize("psi", [1e2, 1e5])
def test_plain_chain_matches_the_dense_solve(psi):
    """Draine field (a 13.6 eV cut: single steps only), default Params (the protons of ``Params.fission`` included)."""
    T, ne = 100.0, 0.1
    env = Environment("x", psi * ne / np.sqrt(T), 30.0, ne, T, None)
    pop = _pop()
    f = pop.charge_matrix(env)
    worst, rows = _dense_agreement(pop, env, f, True)
    assert worst <= 1e-6 and rows <= 1e-12 and np.all(f >= 0.0)


def test_jump_chain_matches_the_dense_solve():
    """A power law to 1 keV: C 1s Auger steps of +1 to +3, every charge live; ``Params.fission`` off."""
    T, ne = 100.0, 0.1
    env = Environment("x", 1e4 * ne / np.sqrt(T), 30.0, ne, T, None, field_powerlaw=1.2, field_e_max_ev=1e3)
    pop = _pop(Params(fission=False))
    f = pop.charge_matrix(env)
    assert pop._jump_rates(env, pop._single_up(env)) is not None
    worst, rows = _dense_agreement(pop, env, f, False)
    assert worst <= 1e-6 and rows <= 1e-12 and np.all(f >= 0.0)


# -- the recombination energy -----------------------------------------------------------------------------------------
def test_recombination_deposits_ip_plus_the_kinetic_energy_and_cools_by_the_kinetic_energy():
    """Per state z fed by captures F = f(z+1) alpha(z+1) n_e: what the bases bake (at the IP) plus the "rec" flows equals
    F (IP + <E_k>), and ``recombination_cooling`` is F <E_k>, both to 1e-12. The IP is the ladder's: the basis', the
    "rec" response's and ``state_threshold`` agree, for z = 0 and 1 after the calibration too."""
    env = Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None)
    pop = _pop()
    shape = P.field_shape(env)
    f = pop.charge_matrix(env)
    cap = pop._capture_rates(env.temperature_k) * env.n_e
    ke = pop._capture_energy(env.temperature_k)
    k_up = pop._stack(shape)[0]
    lam = pop.recombination_cooling(env)[1] / chemistry.EV_ERG
    flows = pop._deposit_flows(env, f)
    checked = set()
    for s, mol in enumerate(pop.library):
        live = pop._live_charges(mol, shape)
        for z in live:
            if z + 1 not in live or z >= max(mol.charges):
                continue
            i = z - pop.zmin
            F = f[s, i + 1] * cap[s, i + 1]
            if F <= 0.0:
                continue
            ip = float(P.state_threshold(mol, z))
            ip_rec = P._response_inputs(mol, z, pop.de_cm, pop.e_max_cm, pop.p, "rec")[6][0]
            b = pop.basis(mol, z, shape)
            ip_basis = b.recombination / b.k_up / dos.CM_PER_EV
            assert ip_rec == pytest.approx(ip, abs=1e-12) and ip_basis == pytest.approx(ip, abs=1e-12)
            baked = f[s, i] * env.g0 * k_up[s, i] * ip_basis
            dep = baked + sum((r - bk) * (ip_rec + P.REC_KE_NODES_EV[idx])
                              for s2, z2, w, idx, r, bk in flows if s2 == s and z2 == z and w == "rec")
            want = F * (ip + ke[s, i + 1])
            assert abs(dep - want) <= 1e-12 * want
            assert abs(lam[s, i + 1] - F * ke[s, i + 1]) <= 1e-12 * F * ke[s, i + 1]
            checked.add(z)
    assert {-1, 0, 1} <= checked


# -- attachment -------------------------------------------------------------------------------------------------------
def test_attachment_kernels_agree_on_library_anions():
    """``_stabilisation`` and ``_cascade_yield`` (numba where installed) against their NumPy loops on C24H12- and
    C54H18-, to 1e-12."""
    from pycalima.pahchem import attachment as A
    from pycalima.pahchem import cooling
    from pycalima.pahchem.baseline import scaled_einstein_a

    for mol in P.calibrate_thresholds(_raw()):
        an = mol.species[-1]
        a_an = np.asarray(scaled_einstein_a(an, Params()), float)
        at = A.Attachment(mol.species[0], an, mol.ionisation_ev[-1], chemistry.disc_radius_cm(mol.nc),
                          e_excess_cm=20000.0, anion_einstein_a=a_an)
        _, counts = dos.beyer_swinehart(an.freqs_cm, at.energy_cm[-1], at.grain)
        km = cooling.mode_emission_rates(at.energy_cm, counts, an.freqs_cm, a_an, window_cm=20.0)
        steps = np.maximum(np.rint(np.asarray(an.freqs_cm) / at.grain).astype(np.int64), 1)
        kt = at.k_ir + at.k_detach
        assert np.max(np.abs(at.p_stab - A._stabilisation_numpy(km, kt, steps, at.i_ea))) <= 1e-12
        src = at.k_detach * at.eps_detach
        w = A._cascade_yield(np.ascontiguousarray(km), kt, steps, at.i_ea, src)
        assert np.max(np.abs(w - A._cascade_yield_numpy(km, kt, steps, at.i_ea, src))) <= 1e-12 * w.max()


def test_autodetachment_obeys_detailed_balance_at_500_k():
    """The thermal detachment flux of a 30-mode toy anion equals f times the capture flux at 500 K, to 1 %
    (Saha with microreversibility; ``test_pahchem_attachment`` holds it at 800 and 1500 K)."""
    from pycalima.pahchem.attachment import ERG_PER_CM, HBAR_CGS, ME_G, Attachment, capture_cross_section
    from pycalima.pahchem.molecule import PAHSpecies

    kb, T, ea = 1.380649e-16, 500.0, 0.3
    rng = np.random.default_rng(1)
    fn = np.sort(rng.uniform(150, 1600, 30)).round()
    neutral = PAHSpecies(12, 0, 0, fn, np.ones(30))
    anion = PAHSpecies(12, 0, -1, (0.97 * fn).round(), np.ones(30))
    at = Attachment(neutral, anion, ea, 3e-8, e_excess_cm=40000.0, grain_cm=1.0, capture_fraction=0.1)
    kt = dos.KB_CM * T
    _, ca = dos.beyer_swinehart(anion.freqs_cm, at.energy_cm[-1], 1.0)
    En, cn = dos.beyer_swinehart(neutral.freqs_cm, at.energy_cm[-1], 1.0)
    boltz = ca * np.exp(-at.energy_cm / kt)
    kd_mean = at.k_detach @ boltz / boltz.sum()
    e = np.arange(1, 40 * int(kt)) * ERG_PER_CM
    maxwell = np.sqrt(e) * np.exp(-e / (kb * T))
    k_cap = 0.1 * capture_cross_section(e / ERG_PER_CM, 3e-8) * np.sqrt(2 * e / ME_G) @ maxwell / maxwell.sum()
    h = 2 * np.pi * HBAR_CGS
    k_eq = ((2 * 1 / 2) * (2 * np.pi * ME_G * kb * T / h**2) ** 1.5
            * (cn @ np.exp(-En / kt)) / boltz.sum() * np.exp(-ea * dos.CM_PER_EV / kt))
    assert kd_mean / k_cap == pytest.approx(k_eq, rel=1e-2)


# -- the capture factors ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("temperature_k", [10.0, 100.0, 300.0, 1e3])
def test_hot_gas_capture_stop_factors_are_one_in_cold_gas(temperature_k):
    """``capture_stop_factors``: in cold gas every arrival is below the stopping peak, so the factors on the capture
    rate and energy are 1 (to 1e-12) for z = 0, 1, 2 to 1e3 K: ``Params.hot_gas`` changes nothing there. (Until
    clean-up topic 7, D-1, the dication's tail was already capped at 1e3 K, rate factor 1 - 8e-8.)"""
    mol = P.extend_ladder(P.calibrate_thresholds(_raw())[0])
    p = Params(hot_gas=True)
    for z in (0, 1, 2):
        r = P.capture_stop_factors(mol, z, temperature_k, p, P.capture_stopping(mol, z, p))
        assert np.allclose(r, 1.0, rtol=0.0, atol=1e-12), (z, r)


@pytest.mark.parametrize("temperature_k", [3e3, 1e4])
@pytest.mark.parametrize("z", [2, 3])
def test_hot_gas_capture_stop_factors_of_multiply_charged_states_are_one_below_1e4_k(z, temperature_k):
    """What the singly charged states do (factors 1 to 1e-2 at <= 1e4 K, arrivals below a ~20 eV stopping peak) holds
    for z = 2, 3 since clean-up topic 7 (D-1: the peak at the neutral's impact energy, t0 + U). Before, C24H12 z = 2
    gave (0.904, 0.848, 0.443) at 1e4 K and z = 3 (0.902, 0.876, 0.327), a strict xfail."""
    mol = P.extend_ladder(P.calibrate_thresholds(_raw())[0])
    p = Params(hot_gas=True)
    r = P.capture_stop_factors(mol, z, temperature_k, p, P.capture_stopping(mol, z, p))
    assert np.allclose(r, 1.0, rtol=0.0, atol=1e-2), r


@pytest.mark.parametrize("temperature_k", [3e3, 1e4])
def test_capture_stop_peak_rule_leaves_singly_charged_states_alone(temperature_k):
    """G-C13 (clean-up topic 7, D-1): at <= 1e4 K the peak rule max(argmax, t0 + U) leaves the neutral where the argmax
    alone put it, to 1e-12, and the cation to 1e-6: its peak moves from 17.8 to 20.4 eV (C24H12), which only the
    Maxwellian tail above ~18 eV feels (9e-8 of the factors at 1e4 K). A neutral P_stop peaked at the grid's bottom gives
    the argmax rule."""
    mol = P.extend_ladder(P.calibrate_thresholds(_raw())[0])
    p = Params(hot_gas=True)
    floor = np.eye(P.CAPTURE_STOP_EV.size)[0]
    for z, tol in ((0, 1e-12), (1, 1e-6)):
        ps = P.capture_stopping(mol, z, p)
        new, old = P.capture_stop_factors(mol, z, temperature_k, p, ps), P.capture_stop_factors(mol, z, temperature_k, p, ps, floor)
        np.testing.assert_allclose(new, old, rtol=tol, atol=0.0)


# -- the redirect past an emission-limited top (A2, UNRESOLVED C11) ---------------------------------------------------
def test_redirect_moves_only_the_steps_past_the_top():
    """``_redirect_steps`` on toy arrays, +1 to +3 steps, molecule top 11. Live slots 0-3 only (the live top below the
    molecule's): every step lands at or below the top, so nothing moves (an IndexError before A2: C11). Every slot live:
    the steps from slots 9 and 10 that pass the top land on it by the share ``redirect``, the rest are untouched; a
    molecule with redirect 0 is untouched."""
    top = np.array([11, 11])
    rng = np.random.default_rng(2)
    steps = [rng.uniform(0.1, 1.0, (2, 12)) for _ in range(3)]
    live = np.zeros((2, 12), dtype=bool)
    live[0, :4] = True
    live[1, :] = True
    out = P._redirect_steps(steps, live, top, np.array([0.7, 0.0]))
    assert all(np.array_equal(o, k) for o, k in zip(out, steps))
    live[0, :] = True
    out = P._redirect_steps(steps, live, top, np.array([0.7, 0.0]))
    want = [k.copy() for k in steps]
    want[0][0, 10] += 0.7 * steps[1][0, 10] + 0.7 * steps[2][0, 10]        # 10 -> 12, 13: onto the top (+1)
    want[1][0, 9] += 0.7 * steps[2][0, 9]                                   # 9 -> 12: onto the top (+2)
    for o, w in zip(out, want):
        assert np.allclose(o, w, rtol=1e-15, atol=0.0)
    assert all(np.array_equal(o[1], k[1]) for o, k in zip(out, steps))


def test_jump_steps_to_non_live_slots_below_the_top_carry_no_rate():
    """The ``_live`` rule: a slot is live if the one below ionises in the field, and a +j step needs more than the j
    thresholds, so every jump step landing on a non-live slot at or below the molecule's top has rate exactly 0
    (``_redirect_steps`` leaves them alone). Knockout double ionisation of C54H18, C96H24, C150H30 and C216H36 (the
    larger two with IP0 + IP1 < 13.6 eV) in a Kurucz 40 kK field cut at 13.6 eV (the live tops below the molecules'
    tops) and to 100 eV; ``Params.fission`` off, so that no basis is needed."""
    names = ("C54H18 (37)", "C96H24 (108)", "C150H30 (612)", "C216H36 (615)")
    pop = P.Population(_raw(names), WINDOWS, params=Params(double_ionisation="knockout", fission=False), cache_dir=_cache_dir())
    checked = 0
    for e_max in (13.6, 100.0):
        env = Environment("euv", 1e4, 0.1, 100.0, 1e4, 40000, field_e_max_ev=e_max)
        live = pop._live(P.field_shape(env))
        steps = pop._jump_rates(env, pop._single_up(env))
        assert steps is not None
        top = np.array([max(m.charges) - pop.zmin for m in pop.library])
        for j, k in enumerate(steps, start=1):
            for s in range(len(pop.library)):
                for i in np.nonzero(live[s])[0]:
                    if i + j <= top[s] and not live[s, i + j]:
                        assert k[s, i] == 0.0, (pop.library[s].name, i, j, e_max)
                        checked += j > 1
    assert checked > 0


@pytest.mark.slow
def test_knockout_ladders_of_check_charge_ladder_euv_solve_at_every_psi():
    """C11 (c02c): ``Params(double_ionisation="knockout")``, the five molecules of ``check_charge_ladder_euv`` (C150H30 and
    C216H36 routed), Kurucz 40 kK cut at 13.6 eV and at 100 eV, psi 1e2-1e6: every psi solves (an IndexError before
    clean-up topic 4 A2), every live state of the solve balances its in- and out-flux to 1e-12, and the solve agrees
    with the exact dense solve (``_exact_stationary``) to 1e-6 where f > 1e-10. A float null space was off by up to
    8.7e-6 there (its own round-off: the review measured the chain within 8.6e-15 of the exact solve)."""
    names = ("C24H12 (18)", "C54H18 (37)", "C96H24 (108)", "C150H30 (612)", "C216H36 (615)")
    pop = P.Population(P.shift_thresholds(_raw(names), P.CALIBRATED_SHIFTS), WINDOWS,
                       params=Params(double_ionisation="knockout"), cache_dir=_cache_dir())
    assert pop._routed().any()
    for e_max in (13.6, 100.0):
        for psi in np.logspace(2, 6, 9):
            ne = 1e4 * 100 / psi
            env = Environment("euv", 1e4, 1e-3 * ne, ne, 1e4, 40000, field_e_max_ev=e_max, ions=(("H+", ne),))
            f = pop.charge_matrix(env)
            assert np.all(np.isfinite(f)) and np.all(f >= 0.0)
            worst, rows, balance = _dense_agreement_redirected(pop, env, f)
            assert worst <= 1e-6 and rows <= 1e-12 and balance <= 1e-12, (e_max, psi, worst, balance)


def _dense_agreement_redirected(pop, env, f, f_min=1e-10):
    """``_dense_agreement`` with the protons of ``Params.fission`` and the redirect of the steps past a routed top
    (``_routed``: the H-bearing share 1 - f(N_H = 0) of them lands on the top), at the converged f, over f > ``f_min``;
    and the solve's worst state balance |(f Q)_a| / (in + out flux of a) over f > 1e-10."""
    live = pop._live(P.field_shape(env))
    up = pop._single_up(env)
    down, p0 = pop._proton_down(env, f, with_p0=True)
    down = down + pop._capture_rates(env.temperature_k) * env.n_e
    routed = pop._routed()
    steps = pop._jump_rates(env, up)
    if steps is not None and routed.any():
        top = np.array([max(m.charges) - pop.zmin for m in pop.library])
        steps = P._redirect_steps(steps, live, top, np.where(routed, 1.0 - p0, 0.0))
    steps = [up] if steps is None else steps
    worst, rows, balance = 0.0, 0.0, 0.0
    for s in range(len(pop.library)):
        idx = np.nonzero(live[s])[0]
        n = idx.size
        Q = np.zeros((n, n))
        for a, i in enumerate(idx):
            for j, k in enumerate(steps, start=1):
                if k[s, i] > 0.0 and a + j < n:
                    Q[a, a] -= k[s, i]
                    Q[a, a + j] += k[s, i]
            if a > 0:
                Q[a, a] -= down[s, i]
                Q[a, a - 1] += down[s, i]
        rows = max(rows, float(np.abs(Q.sum(axis=1)).max() / np.abs(Q).max()))
        v = _exact_stationary(Q)
        fs = f[s, idx]
        m = fs > f_min
        worst = max(worst, float(np.max(np.abs(fs[m] - v[m]) / fs[m])))
        flux = np.abs(Q) * fs[:, None]
        on = fs > 1e-10
        balance = max(balance, float(np.max((np.abs(fs @ Q) / (flux.sum(axis=0) + flux.sum(axis=1)))[on])))
    return worst, rows, balance


# -- clear errors in place of silent failures (A3, A4) ----------------------------------------------------------------
def test_gas_rates_raise_under_the_joint_chain():
    """Its rates are the intact chain's while f is the joint marginal (F2): it raises until clean-up topic 5 builds the
    joint per-(Z, N_H) rates."""
    pop = P.Population(_raw(), WINDOWS, params=Params(hydrogen_chain="joint"), cache_dir=_cache_dir())
    with pytest.raises(NotImplementedError, match="joint"):
        pop.gas_rates(DIFFUSE, np.ones(len(pop.library)))


@pytest.mark.parametrize("fission", [True, False])
def test_charge_matrix_raises_without_electrons(fission):
    """n_e = 0 gave NaN (plain chain) or a LinAlgError (the proton iteration; F4): it raises a ValueError."""
    pop = _pop(Params(fission=fission))
    with pytest.raises(ValueError, match="n_e must be > 0"):
        pop.charge_matrix(Environment("no electrons", 1.0, 30.0, 0.0, 100.0, None))


def test_jump_chain_solves_without_runtime_warnings():
    """``_chain_fractions`` takes the logs of live slots only, so a jump-chain solve with non-live slots (knockout in
    a Kurucz field cut at 13.6 eV) or every slot live (a power law to 1 keV) warns of nothing: the "invalid value in
    subtract" of every jump-chain solve hid real NaNs (F4)."""
    import warnings

    names = ("C150H30 (612)", "C216H36 (615)")
    knock = P.Population(_raw(names), WINDOWS, params=Params(double_ionisation="knockout", fission=False), cache_dir=_cache_dir())
    cut = Environment("euv", 1e4, 0.1, 100.0, 1e4, 40000, field_e_max_ev=13.6)
    power = Environment("x", 10.0, 30.0, 0.1, 100.0, None, field_powerlaw=1.2, field_e_max_ev=1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        f = knock.charge_matrix(cut)
        assert knock._jump_rates(cut, knock._single_up(cut)) is not None and not knock._live(P.field_shape(cut)).all()
        g = _pop(Params(fission=False)).charge_matrix(power)
    assert np.all(np.isfinite(f)) and np.all(np.isfinite(g))


# -- the capture clip (A6) --------------------------------------------------------------------------------------------
def test_capture_clip_warns_where_it_binds():
    """``capture_t_power`` 0.25 on C54H18+ at 10 K exceeds the classical limit 1/0.82: the factor is clipped there with a
    warning (once per model and power); the default capture never reaches the clip."""
    import warnings
    from types import SimpleNamespace

    mol = SimpleNamespace(nc=54)
    P._CLIP_WARNED.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for z in (0, 1, 2):
            for T in (10.0, 100.0, 1e3, 1e4):
                assert P._capture_factor(mol, z, Params(), T) <= P.CAPTURE_MAX
    p = Params(capture_t_power=0.25)
    with pytest.warns(UserWarning, match="clipped at the classical limit"):
        assert P._capture_factor(mol, 1, p, 10.0) == P.CAPTURE_MAX
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert P._capture_factor(mol, 1, p, 50.0) == P.CAPTURE_MAX            # warned once already


# -- the cation sticking fit (C1) -------------------------------------------------------------------------------------
def _relabelled_csv(tmp_path, monkeypatch, edit):
    """chemistry's fits read a copy of pah_electron_recombination.csv changed by ``edit`` (a DataFrame -> DataFrame)."""
    import pandas as pd

    from pycalima import _paths

    src = _paths.get_external_data_path("pahchem/pah_electron_recombination.csv")
    t = edit(pd.read_csv(src, comment="#"))
    f = tmp_path / "pah_electron_recombination.csv"
    t.to_csv(f, index=False)
    monkeypatch.setattr(_paths, "get_external_data_path", lambda *a: f)
    chemistry._LAB_STICKING.clear()
    chemistry._LAB_FIT.clear()


def test_lab_cold_fits_the_photo_ions_and_the_old_fit_took_the_vendams_point(tmp_path, monkeypatch):
    """"cold" is the 4 FlAPI points (``ion_source`` photo: N_C 10-16), N_s 23.5 and b 2.73; with the VENDAMS naphthalene
    relabelled as a photo-ion it is the 5-point fit before clean-up topic 4 (N_s 23.94, b 2.63), which moved s by <= 0.03
    at N_C 16-40 and by < 1e-3 from N_C 54 (G-lab)."""
    chemistry._LAB_STICKING.clear()
    n_s, b, n = chemistry.lab_sticking_fit("cold")
    assert n == 4 and abs(n_s - 23.5) <= 0.5 and abs(b - 2.73) <= 0.05
    new = chemistry.lab_sticking(np.arange(10, 1001), "cold")
    _relabelled_csv(tmp_path, monkeypatch, lambda t: t.assign(ion_source=np.where(t.method == "VENDAMS", "photo", t.ion_source)))
    old_fit = chemistry.lab_sticking_fit("cold")
    old = chemistry.lab_sticking(np.arange(10, 1001), "cold")
    chemistry._LAB_STICKING.clear()
    assert old_fit[2] == 5 and old_fit[0] == pytest.approx(23.937, abs=2e-3) and old_fit[1] == pytest.approx(2.631, abs=2e-3)
    nc = np.arange(10, 1001)
    assert np.abs(new - old)[(nc >= 16) & (nc <= 40)].max() <= 0.03 and np.abs(new - old)[nc >= 54].max() < 1e-3


def test_lab_pahs_and_lab_trend_ignore_the_ion_source(tmp_path, monkeypatch):
    """The "pahs" fit and the power law of every point do not read ``ion_source``: bitwise the same without the column."""
    chemistry._LAB_STICKING.clear()
    chemistry._LAB_FIT.clear()
    pahs, trend = chemistry.lab_sticking_fit("pahs"), chemistry.lab_recombination_fit()
    _relabelled_csv(tmp_path, monkeypatch, lambda t: t.drop(columns="ion_source"))
    assert chemistry.lab_sticking_fit("pahs") == pahs and chemistry.lab_recombination_fit() == trend
    chemistry._LAB_STICKING.clear()
    chemistry._LAB_FIT.clear()


# -- the ion-reaction energy (D-1) ------------------------------------------------------------------------------------
TRANSLUCENT = Environment("translucent", 0.1, 500.0, 0.07, 50.0, None, ions=(("C+", 0.07), ("Mg+", 1e-3)))


@pytest.mark.parametrize("env", [DIFFUSE, TRANSLUCENT], ids=["diffuse", "translucent"])
def test_charge_transfer_onto_neutrals_deposits_its_exothermicity_in_the_cation(env):
    """``_ion_heat`` (D-1): every ion with IP(X) > IP(0) leaves k_L (IP(X) - IP(0)) in PAH+ at every T: the heat rows of
    the neutral carry sum k de to 1e-12 and their rates sum to <= sum k; no row on any other charge without hot gas
    (mutual neutralisation deposits nothing); the "heat" flows land on the cation at f(0) times those rates."""
    pop = _pop()
    heat = pop._ion_heat(env)
    i0 = -pop.zmin
    for s, mol in enumerate(pop.library):
        assert set(k for k in heat if k[0] == s) == {(s, i0)}
        k, de = [], []
        for ion, n in env.ions:
            d = chemistry.IONS[ion][1] - float(P.state_threshold(mol, 0))
            if d > 0.0:
                k.append(n * chemistry.ion_neutral_rate(mol.nc, mol.nh, ion))
                de.append(d)
        rows = heat[(s, i0)]
        nodes = np.array([P.HEAT_NODES_EV[j] for j, _ in rows])
        rates = np.array([r for _, r in rows])
        assert abs(rates @ nodes - np.dot(k, de)) <= 1e-12 * np.dot(k, de)
        assert rates.sum() <= sum(k) * (1.0 + 1e-12)
    f = pop.charge_matrix(env)
    got, want = {}, {}
    for s, z, which, idx, rate, baked in pop._deposit_flows(env, f):
        if which == "heat":
            assert z == 1
            got[(s, idx)] = got.get((s, idx), 0.0) + rate
    for (s, i), rows in heat.items():
        for j, r in rows:
            want[(s, j)] = want.get((s, j), 0.0) + f[s, i] * r
    assert got.keys() == want.keys() and all(got[k] == pytest.approx(want[k], rel=1e-14) for k in got)


def test_ions_below_the_threshold_and_cells_without_ions_deposit_nothing():
    """Na+ (IP 5.14 eV, below every PAH's IP) leaves no heat row, with the adducts on too (unmeasured: they deposit
    nothing); a cell without ions has no row and no "heat" flow, so its results are those before D-1 (G-inv)."""
    from dataclasses import replace

    pop = _pop(Params(metal_adducts=True))
    assert pop._ion_heat(replace(DIFFUSE, ions=(("Na+", 1e-3),))) == {}
    assert P.ion_up_rate(pop.library[0], 0, replace(DIFFUSE, ions=(("Na+", 1e-3),)), pop.p) > 0.0     # the adduct
    bare = replace(DIFFUSE, ions=())
    plain = _pop()
    assert plain._ion_heat(bare) == {}
    assert not any(fl[2] == "heat" for fl in plain._deposit_flows(bare))


# -- F1: sticking_neutral is BaselineModel's --------------------------------------------------------------------------
def test_population_raises_on_a_fixed_neutral_sticking():
    """The population takes f s_e from ``attachment_model``; a number in ``Params.sticking_neutral`` (BaselineModel's)
    raises instead of being ignored (clean-up topic 4, F1, decision D7). Cations never read it."""
    mol = P.calibrate_thresholds(_raw(("C24H12 (18)",)))[0]
    p = Params(sticking_neutral=0.5)
    with pytest.raises(ValueError, match="BaselineModel only"):
        P.capture_coefficient(mol, 0, 100.0, p)
    with pytest.raises(ValueError, match="BaselineModel only"):
        P.Population([mol], WINDOWS, params=p, cache_dir=_cache_dir()).charge_matrix(DIFFUSE)
    assert P.capture_coefficient(mol, 1, 100.0, p) == P.capture_coefficient(mol, 1, 100.0, Params())
