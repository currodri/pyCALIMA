"""The charge balance with the gas (clean-up topic 4): invariants of the electron budget, the charge solve, the
recombination energy, the attachment kernels and the capture factors, on PAHdb v4.00's C24H12 and C54H18 on the
cold-limit ladder.

Ported from the topic's code-scan checks (results/pahchem/cleanup_2026-12/04-charge-balance/code, c01-c03, c05).
"""
import numpy as np
import pytest
from scipy.linalg import null_space

from pycalima.pahchem import chemistry, dos
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

NAMES = ("C24H12 (18)", "C54H18 (37)")
WINDOWS = {"all": (1.0, 1e4)}
#: c01's cells: V14 diffuse (C+, H+) and a dense cloud (G0 1e-3, the old stars kept; Mg+ and C+)
DIFFUSE = Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None, ions=(("C+", 7e-3), ("H+", 1e-3)))
DENSE = Environment("dense", 1e-3, 1e4, 1e-3, 10.0, None, ions=(("Mg+", 1e-4), ("C+", 1e-4)))
_CACHE = {}


def _raw():
    if "raw" not in _CACHE:
        import v400_records

        lib = P.library_v400(v400_records.records())
        _CACHE["raw"] = [m for m in lib if m.name in NAMES]
    return _CACHE["raw"]


def _pop(params=Params()):
    key = ("pop", params)
    if key not in _CACHE:
        _CACHE[key] = P.Population(_raw(), WINDOWS, params=params)
    return _CACHE[key]


# -- the electron budget ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ad", ["dehydrogenated", "all"])
@pytest.mark.parametrize("env", [DIFFUSE, DENSE], ids=["diffuse", "dense"])
def test_electron_source_is_the_protons_less_the_ion_driven_up_flux(ad, env):
    """``gas_rates``: charge transfer and mutual neutralisation free no electron, so in steady state electron_source =
    proton_source - (the ions' up-flux inside the chain), to 1e-12 of the capture flux; no net flux crosses any cut of
    the chain (to 1e-12 of the larger of its two sides)."""
    pop = _pop(Params(associative_detachment=ad))
    x = np.ones(len(pop.library))
    g = pop.gas_rates(env, x)
    f = g["f"]
    cap = pop._capture_rates(env.temperature_k) * env.n_e
    tops = np.array([max(m.charges) - pop.zmin for m in pop.library])
    ion_flux = f * pop._ion_up(env)
    ion_in_chain = sum(ion_flux[s, :tops[s]].sum() for s in range(len(pop.library)))
    capture_flux = (f * cap).sum()
    assert abs(g["electron_source"] - (g["proton_source"] - ion_in_chain)) <= 1e-12 * capture_flux
    up = pop._single_up(env)
    down = cap + pop._proton_down(env, f)
    live = pop._live(P.field_shape(env))
    for s in range(len(pop.library)):
        for i in range(len(pop.zs) - 1):
            if live[s, i] and live[s, i + 1]:
                a, b = f[s, i] * up[s, i], f[s, i + 1] * down[s, i + 1]
                assert abs(a - b) <= 1e-12 * max(a, b), (pop.library[s].name, i)


# -- the charge solve against a dense null-space solve ----------------------------------------------------------------
def _dense_agreement(pop, env, f, with_protons):
    """(max |f - f_dense| / f over f > 1e-10, max |row sum| / max |Q|): the generator Q of each molecule's live slots
    from the solve's own arrays (steps landing on no live slot dropped, as the chain drops them), its null vector."""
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
        v = null_space(Q.T)[:, 0]
        v = v / v.sum()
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
    rate and energy are 1 (to 1e-12) for z = 0, 1, 2 to 300 K, and for z = 0, 1 to 1e3 K: ``Params.hot_gas`` changes
    nothing there. The dication's P_stop peaks at its lowest energies (C24H12++: 1.33 eV), so at 1e3 K its tail above
    the peak is already capped (rate factor 1 - 8e-8, energy 1 - 4e-6), a hot-gas question for clean-up topic 7."""
    mol = P.extend_ladder(P.calibrate_thresholds(_raw())[0])
    p = Params(hot_gas=True)
    for z in ((0, 1, 2) if temperature_k <= 300.0 else (0, 1)):
        r = P.capture_stop_factors(mol, z, temperature_k, p, P.capture_stopping(mol, z, p))
        assert np.allclose(r, 1.0, rtol=0.0, atol=1e-12), (z, r)
