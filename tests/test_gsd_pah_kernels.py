"""Per-anchor kernels of pahchem's joint (Z, N_H) chain (``pycalima.gsd.pah_kernels``; step P2 of the GSD plan)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pycalima.gsd import pah_kernels as PK

pytestmark = pytest.mark.gsd_quick

ANCHOR = "C22H12 (2347)"           # the smallest compact anchor (CALIMA_GSD_dev studies/pah_lean_20261127, P1)
LT_TEST = (1.0, 2.0, 3.0)
IONS_TEST = ("C+", "H+")
GAS = {"n_e": 0.03, "n_h": 40.0, "T": 100.0, "ions": (("C+", 0.02), ("H+", 0.01))}


def test_electrons_per_event_counts_the_charge_step_in_the_name():
    e = PK.electrons_per_event
    assert e("ionisation (dZ +1)") == 1 and e("ionisation (dZ +2)") == 2 and e("ionisation (dZ +3)") == 3
    assert e("ionisation (dZ +3) past the top, 2 protons emitted") == 3     # the protons carry charge, not electrons
    assert e("electron capture (dZ -1)") == -1 and e("deposit dZ -1, a proton lost") == -1
    assert e("deposit dZ +2, an H lost") == 2 and e("deposit dZ +3, H2 lost") == 3
    assert e("associative detachment") == 1
    assert e("H loss") == e("proton loss") == e("H addition") == e("Eley-Rideal abstraction") == 0


def test_differences_merge_jumps_and_count_two_and_three_electron_steps():
    """dZ +2 and +3 steps free 2 and 3 electrons (C 1s), merged jumps add, and the ions' steps free none."""
    shape = (3, 2)
    one = np.ones(shape)
    procs = {("ionisation (dZ +2)", 2, 0, 0): 2.0 * one, ("deposit dZ +3, H2 lost", 3, -2, 1): 1.0 * one,
             ("deposit dZ +1, a proton lost", 0, -1, 0): 0.5 * one, ("H loss", 0, -1, 0): 0.25 * one,
             ("electron capture (dZ -1)", -1, 0, 0): 7.0 * one}
    obs = {k: np.zeros(shape) for k in ("heating", "cooling", "absorbed", "carbon_erode", "carbon_cat")}
    reg_procs = {("electron capture (dZ -1)", -1, 0, 0): 7.0 * one}            # the regulariser's: cancels exactly
    on, reg = ((0, 1, 2), (0, 1), procs, obs), ((0, 1, 2), (0, 1), reg_procs, obs)
    jumps, w = PK._diff(on, reg, 0.5)
    assert set(jumps) == {(2, 0), (3, -2), (0, -1)}
    assert np.allclose(jumps[(0, -1)], 1.5) and np.allclose(jumps[(2, 0)], 4.0)
    assert np.allclose(w["e_source"], (2 * 2.0 + 3 * 1.0 + 1 * 0.5) / 0.5)
    assert np.allclose(w["h2"], 2.0)
    assert not PK._diff(on, reg, 0.5, ion=True)[1]["e_source"].any()


def test_negative_differences_beyond_round_off_raise():
    shape = (2, 2)
    obs = {k: np.zeros(shape) for k in ("heating", "cooling", "absorbed", "carbon_erode", "carbon_cat")}
    on = ((0, 1), (0, 1), {("H loss", 0, -1, 0): np.ones(shape)}, obs)
    reg = ((0, 1), (0, 1), {("H loss", 0, -1, 0): 2.0 * np.ones(shape)}, obs)
    with pytest.raises(ValueError, match="negative beyond round-off"):
        PK._diff(on, reg, 1.0)


def test_carbon_split_covers_every_destruction_key():
    """The bare skeleton's C+ past an emission-limited top ("Cp_atoms", one C per charge past it) erode; its events
    ("Cp") are not a sink."""
    shape = (2, 3)
    W = {k: np.full(shape, v) for k, v in (("C", 1.0), ("C2", 2.0), ("C2H2", 0.5), ("knockout", 0.0), ("explosions", 1e-3),
                                           ("Cp", 0.25), ("Cp_atoms", 0.3), ("cr_beyond", 0.0), ("hot_beyond", 0.0))}
    W["carbon"] = 1.0 + 2 * 2.0 + 2 * 0.5 + 0.3 + 22 * 1e-3
    W["carbon"] = np.full(shape, W["carbon"])
    erode, cat = PK.carbon_split(W, 22.0, {"C": 1, "C2": 2})
    assert np.allclose(erode, 6.3) and np.allclose(cat, 0.022)
    with pytest.raises(ValueError, match="not split"):
        PK.carbon_split(W, 22.0, {"C": 1})                       # the C2 channel left out


def test_the_standard_groups_without_kernels_are_flagged():
    """Only the 0.1-1 eV group, below pahchem's photon grid; the C K edge groups build since PR #40."""
    L0, L1 = PK.standard_groups()
    valid, why = PK.group_validity(L0, L1)
    assert L0.size == 8 and list(valid) == [False] + [True] * 7
    assert "1 eV" in why[0] and not any(why[1:])
    agn = PK.group_validity(*PK.agn_groups())[0]
    assert agn.size == 12 and list(agn) == [False] + [True] * 11


@pytest.fixture(scope="module")
def anchor(tmp_path_factory):
    """The smallest anchor's kernels on two groups, 5.6-11.2 eV and the top one, 54.42-500 eV (to the C K edge), with
    two slopes and three T nodes, and pahchem's own population."""
    from pycalima.pahchem import hydrogen_tables as HT

    try:
        by = {m.name: m for m in HT.library()}
    except Exception as e:                       # no PAHdb v4.00 index or XML here
        pytest.skip(f"pahchem's PAHdb v4.00 library is not available: {e}")
    mol = by[ANCHOR]
    cache = tmp_path_factory.mktemp("pahchem_population_basis")
    k = PK.build_anchor(mol, L0=(0.1, 5.6, 54.42), L1=(1.0, 11.2, 500.0), alphas=(1.0, 5.0), lt=LT_TEST,
                        ions=IONS_TEST, cache_dir=cache)
    return mol, k, PK.population(mol, cache_dir=cache)


def _cell(k, g0=PK.G0_LIN, slope=0, g=1):
    """Group fluxes of group g's basis of slope ``slope`` at ``g0``, and their mean energies."""
    F, egy = np.zeros(k.L0.size), np.zeros(k.L0.size)
    F[g] = g0 * k.f_unit[g, slope]
    egy[g] = k.e_mean[g, slope]
    return F, egy


def test_kernels_state_their_params_and_hold_every_charge(anchor):
    mol, k, pop = anchor
    assert k.params["hydrogen_chain"] == "joint" and k.params["cosmic_rays"] is True and k.params["all_charges_live"] is True
    assert k.edges["quartet"] == 0
    assert k.charges == tuple(pop.library[0].charges)            # the ladder to the cold limit, every charge live
    assert k.nh_values == tuple(range(mol.nh + k.params["superh_levels"] + 1))
    assert not k.valid[0] and k.valid[1] and k.valid[2]


def _ion_column_violations(k, ions):
    """The ions' collision columns that break charge transfer: every rate and observable finite and >= 0, every jump
    dZ = +1 and dN_H <= 0, and dN_H < 0 only out of the neutral. Charge transfer onto the neutral deposits IP(X) - IP0 in
    PAH+ (pahchem clean-up topic 4 D-1, an upper bound: UNRESOLVED U23/C17), which can shed H or H2 and heats the
    PAH; out of every other charge the only jump is (1, 0). Each column is c[T, Z, N_H], so its source Z is its row."""
    bad = []
    z0 = k.charges.index(0)
    for (kind, block, i), c in zip(k.coll_cols, k.coll, strict=True):
        if kind not in ions:
            continue
        if not (np.all(np.isfinite(c)) and np.all(c >= 0.0)):
            bad.append((kind, block, i, "negative or not finite"))
        if block != "jump":
            continue
        dz, dnh = k.jumps[i]
        if dz != 1 or dnh > 0:
            bad.append((kind, block, i, f"jump ({dz}, {dnh})"))
        elif dnh < 0 and np.any(np.delete(c, z0, axis=1) != 0.0):
            bad.append((kind, block, i, f"jump ({dz}, {dnh}) out of Z != 0"))
    return bad


def test_rates_are_non_negative(anchor):
    """Photon and collision rates are >= 0; the ions' columns are charge transfer (``_ion_column_violations``)."""
    _, k, _ = anchor
    assert np.all(k.photon_k >= 0.0)
    e = k.observables.index("e_source")
    assert np.all(np.delete(k.photon_w, e, axis=2) >= 0.0)
    for (kind, block, i), c in zip(k.coll_cols, k.coll, strict=True):
        if block == "jump" or k.observables[i] != "e_source":
            assert np.all(c >= 0.0), (kind, block, i)
    ions = {kind for kind, block, _ in k.coll_cols if kind not in ("e", "H")}
    assert ions == set(IONS_TEST)
    assert not _ion_column_violations(k, ions)


def test_photon_rates_are_linear_in_the_group_fluxes(anchor):
    _, k, _ = anchor
    # Test strict linearity in the single-photon regime (G0 <= G0_LIN = 1.0; above G0_LIN v3 multiphoton is nonlinear).
    F, egy = _cell(k, g0=0.1)
    K1, W1 = k.photon_rates(F, egy)
    K2, W2 = k.photon_rates(3.7 * F, egy)
    assert np.allclose(K2, 3.7 * K1, rtol=1e-14, atol=0.0) and np.allclose(W2, 3.7 * W1, rtol=1e-14, atol=0.0)
    # between the slopes: linear in the mean photon energy, so the halfway energy gives the mean of the two
    mid = np.array([0.0, 0.5 * (k.e_mean[1, 0] + k.e_mean[1, 1]), 0.0])
    Km, _ = k.photon_rates(F, mid)
    assert np.allclose(Km, 0.5 * F[1] * (k.photon_k[1, 0] + k.photon_k[1, 1]), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("g", [1, 2])
def test_merged_jumps_conserve_each_states_rates(anchor, g):
    """At a basis node the merged jumps hold every pahchem process: per jump and per state, the same total rate."""
    _, k, pop = anchor
    F, egy = _cell(k, g=g)
    env = PK.photon_environment(PK.G0_LIN, 1.0, k.L0[g], k.L1[g], **GAS)
    K, _ = k.rates(F, GAS["T"], GAS["n_e"], GAS["n_h"], GAS["ions"], egy)
    net = pop.joint_networks(env)[0]
    truth = {}
    for p in net.processes:
        truth[(p.dz, p.dnh)] = truth.get((p.dz, p.dnh), 0.0) + p.rate
    assert set(k.jumps) >= {key for key, r in truth.items() if r.any()}
    for j, key in enumerate(k.jumps):
        t = truth.get(key, np.zeros(k.shape))
        assert np.allclose(K[j], t, rtol=1e-9, atol=1e-12 * float(np.max(t, initial=0.0))), key
    out_k, out_t = K.sum(axis=0), sum(truth.values())
    assert np.allclose(out_k, out_t, rtol=1e-9, atol=0.0)


@pytest.mark.parametrize("g", [1, 2])
def test_the_steady_state_matches_pahchem_at_a_basis_node(anchor, g):
    """The kernels' steady state and outputs are pahchem's at a basis node, in the far UV and to the C K edge (the PAH
    heating apart: ``test_the_pah_heating_matches_pahchem_at_a_basis_node``)."""
    from pycalima.pahchem import population as P

    _, k, pop = anchor
    F, egy = _cell(k, g=g)
    env = PK.photon_environment(PK.G0_LIN, 1.0, k.L0[g], k.L1[g], **GAS)
    state, out = k.solve(F, GAS["T"], GAS["n_e"], GAS["n_h"], GAS["ions"], egy)
    assert state.min() >= 0.0 and state.sum() == pytest.approx(1.0, abs=1e-12)
    net = pop.joint_networks(env)[0]
    Ft = net.steady_state_closed()
    assert np.allclose(state, Ft, rtol=0.0, atol=1e-10)
    W = pop.joint_state_observables(env)[0]
    nets0 = pop.joint_networks(replace(env, ions=()))[0]            # the ions' steps free no electron
    truth = {"heating": (W["heating"] * Ft).sum(), "cooling": (W["cooling"] * Ft).sum(),
             "absorbed": (W["absorbed"] * Ft).sum(), "carbon": (W["carbon"] * Ft).sum(),
             "h2": sum((p.h2_released * p.rate * Ft).sum() for p in net.processes),
             "h_uptake": sum((p.dnh * p.rate * Ft).sum() for p in net.processes if p.dnh > 0),
             "e_source": sum((PK.electrons_per_event(p.name) * p.rate * Ft).sum() for p in nets0.processes)}
    assert out["pah_heating"] > 0.0
    for name, v in truth.items():
        assert out[name] == pytest.approx(v, rel=1e-8, abs=1e-30), name
    own = pop.library[0]
    fz = Ft.sum(axis=1)
    for ion, _ in GAS["ions"]:
        one = replace(env, ions=((ion, 1.0),))
        z = list(k.charges)
        alpha = fz[z.index(-1)] * P.ion_up_rate(own, -1, one, pop.p) + fz[z.index(0)] * P.ion_up_rate(own, 0, one, pop.p)
        assert out[f"alpha({ion})"] == pytest.approx(alpha, rel=1e-10)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="gsd/pah_kernels.py gives the super-hydrogenated states the intact parent's k = 0 power, while pahchem's joint chain emits those at a shifted threshold from their own shifted "
                   "bases (since clean-up topic 8, M2)")
@pytest.mark.parametrize("g", [1, 2])
def test_the_pah_heating_matches_pahchem_at_a_basis_node(anchor, g):
    """The kernels' "pah_heating" is pahchem's at a basis node: the bases' power on the emission shares
    (``emission_weights``, not the kernels' member map), the super-hydrogenated states at a shifted threshold on
    member 0 of their own basis (``_superh_states``), and the joint deposits."""
    from pycalima.pahchem import chemistry, dos
    from pycalima.pahchem import population as P

    _, k, pop = anchor
    F, egy = _cell(k, g=g)
    env = PK.photon_environment(PK.G0_LIN, 1.0, k.L0[g], k.L1[g], **GAS)
    _, out = k.solve(F, GAS["T"], GAS["n_e"], GAS["n_h"], GAS["ions"], egy)
    Ft = pop.joint_networks(env)[0].steady_state_closed()
    shape = P.field_shape(env)
    superh = sum(w * sum(float(np.sum(e_)) for _, e_ in pop._superh_modes(pop.library[s], z, shape, d))
                 for s, z, d, w in pop._superh_states(env))
    truth = (env.g0 * ((pop.emission_weights(env) * pop.state_powers(shape)).sum() + superh)
             + (pop.joint_deposit_powers(env)[0] * Ft[None]).sum()) * chemistry.EV_ERG / dos.CM_PER_EV
    assert out["pah_heating"] == pytest.approx(truth, rel=1e-8, abs=1e-30)


def test_kernels_round_trip_through_their_file(anchor, tmp_path):
    _, k, _ = anchor
    path = tmp_path / f"{PK.slug(k.name)}.npz"
    k.save(path)
    r = PK.AnchorKernels.load(path)
    for name in ("L0", "L1", "valid", "alphas", "e_mean", "f_unit", "photon_k", "photon_w", "lt", "coll"):
        assert np.array_equal(getattr(r, name), getattr(k, name)), name
    for name in ("name", "nc", "nh0", "edges", "charges", "nh_values", "jumps", "why", "coll_kinds", "coll_cols",
                 "params", "meta", "observables"):
        assert getattr(r, name) == getattr(k, name), name
    F, egy = _cell(k)
    assert r.solve(F, 100.0, 0.1, 10.0, egy=egy)[1] == k.solve(F, 100.0, 0.1, 10.0, egy=egy)[1]


def test_flux_in_a_group_without_kernels_raises(anchor):
    _, k, _ = anchor
    F = np.array([1e8, 0.0, 0.0])
    with pytest.raises(ValueError, match="groups without kernels"):
        k.photon_rates(F)
    with pytest.raises(ValueError, match="no collision columns"):
        k.collision_rates(100.0, 1.0, 1.0, ions=(("Fe+", 1.0),))

def test_collision_columns_follow_a_power_law_in_t_between_nodes(anchor):
    """A column with k ~ T^p is reproduced between its nodes (log rate linear in log T), and signed columns
    (the electrons) linearly."""
    _, k, _ = anchor
    kk = replace(k, coll=k.coll.copy())
    p_cap = next(p for p, (kind, block, i) in enumerate(k.coll_cols) if kind == "e" and block == "jump")
    T = 10.0 ** np.asarray(k.lt)
    kk.coll[p_cap] = np.where(k.coll[p_cap] > 0, 1.0, 0.0) * (T ** -0.7)[:, None, None]
    j, u = kk._t_weights(10.0 ** 1.37)
    v = kk._interp_t(p_cap, j, u)
    on = k.coll[p_cap, j] > 0
    assert np.allclose(v[on], (10.0 ** 1.37) ** -0.7, rtol=1e-12)
    p_e = next(p for p, (kind, block, i) in enumerate(k.coll_cols) if kind == "e" and block == "obs"
               and k.observables[i] == "e_source")
    assert np.allclose(kk._interp_t(p_e, j, u), (1 - u) * k.coll[p_e, j] + u * k.coll[p_e, j + 1], rtol=1e-14)


def _synthetic_v3_anchor():
    """Minimal self-contained FORMAT_VERSION = 3 AnchorKernels (runs without PAHdb XML)."""
    L0 = np.array([0.1, 1.0, 5.6])
    L1 = np.array([1.0, 5.6, 11.2])
    valid = np.array([False, True, True])
    why = ("below 1 eV", "", "")
    alphas = np.array([1.0, 5.0])
    e_mean = np.array([[0.5, 0.5], [2.5, 2.0], [8.5, 7.0]])
    f_unit = np.array([[0.0, 0.0], [5.0e8, 6.0e8], [1.0e8, 1.2e8]])
    charges, nh_values = (-1, 0, 1), (0, 1, 2)
    jumps = ((-1, 0), (0, -1), (0, 1), (1, 0))
    G, A, J, O, Z, N = 3, 2, len(jumps), len(PK.OBSERVABLES), 3, 3
    pk = np.zeros((G, A, J, Z, N))
    pw = np.zeros((G, A, O, Z, N))
    obs_abs = PK.OBSERVABLES.index("absorbed")
    obs_heat = PK.OBSERVABLES.index("heating")
    # Linear photoionisation (jump 3: dZ=+1, zero on top Z row) and absorbed power
    pk[1:, :, 3, :-1, :] = 1e-18
    pk[2, :, 1, :, 1:] = 1e-19  # H loss (dN_H=-1, zero on N_H=0) at G0=1
    pw[1, :, obs_abs] = 1e-12 * 1e-18
    pw[2, :, obs_abs] = 1e-11 * 1e-18
    pw[2, :, obs_heat] = 2e-12 * 1e-18
    # Multiphoton column: jump 1 (H loss) superlinear ~ G0^0.5 in kappa (R ~ G0^1.5)
    mp_g0 = np.array([1.0, 10.0, 100.0, 1e4])
    mp_cols = (("jump", 1),)
    mp_k = np.zeros((1, G, A, mp_g0.size, Z, N))
    for ig, g0 in enumerate(mp_g0):
        mp_k[0, 2, :, ig, :, 1:] = 1e-19 * (g0 ** 0.5)
    # Cosmic-ray 2-basis columns: ionisation (jump 3: dZ=+1, zero on top Z row) and heating
    cr_cols = (("jump", 3), ("obs", obs_heat))
    cr_L = np.zeros((2, Z, N))
    cr_H = np.zeros((2, Z, N))
    cr_L[0, :-1, :], cr_L[1] = 1e-16, 1e-28
    cr_H[0, :-1, :], cr_H[1] = 2e-15, 2e-27
    lt = np.array([1.0, 2.0, 3.0])
    coll_kinds = ("e", "H", "H+")
    coll_cols = (("e", "jump", 0), ("H", "jump", 2), ("H+", "jump", 3))
    coll = np.zeros((3, 3, Z, N))
    coll[0, :, 1:, :] = 1e-7   # e- capture (dZ=-1, zero on Z=-1)
    coll[1, :, :, :-1] = 1e-9  # H addition (dN_H=+1, zero on N_H=2)
    coll[2, :, :-1, :] = 1e-8  # H+ recombination (dZ=+1, zero on Z=+1)
    return PK.AnchorKernels(
        "C22H12_synth", 22, 2, {"quartet": 0}, charges, nh_values, jumps, L0, L1, valid, why,
        alphas, e_mean, f_unit, pk, pw, lt, coll_kinds, coll_cols, coll, {}, {}, PK.OBSERVABLES,
        mp_g0, mp_cols, mp_k, cr_cols, cr_L, cr_H,
    )


def test_v3_roundtrip_and_v2_backwards_compat(tmp_path):
    k3 = _synthetic_v3_anchor()
    p3 = tmp_path / "v3.npz"
    k3.save(p3)
    r3 = PK.AnchorKernels.load(p3)
    assert r3.has_v3 and r3.mp_cols == k3.mp_cols and r3.cr_cols == k3.cr_cols
    assert np.allclose(r3.mp_k, k3.mp_k) and np.allclose(r3.cr_L, k3.cr_L) and np.allclose(r3.cr_H, k3.cr_H)

    # Strip v3 fields -> writes version 2 (no mp_cols/cr_cols keys in header) and loads cleanly
    k2 = replace(k3, mp_g0=None, mp_cols=(), mp_k=None, cr_cols=(), cr_L=None, cr_H=None)
    p2 = tmp_path / "v2.npz"
    k2.save(p2)
    with np.load(p2) as d:
        import json
        h2 = json.loads(str(d["header"]))
        assert h2["version"] == 2 and "mp_cols" not in h2 and "cr_cols" not in h2
    r2 = PK.AnchorKernels.load(p2)
    assert not r2.has_v3 and r2.mp_k is None and r2.cr_L is None
    with pytest.warns(RuntimeWarning, match="v2 kernel without cosmic-ray columns"):
        r2.cr_rates(1e-16)
    with pytest.raises(ValueError, match="finite and >= 0"):
        k3.rates(np.zeros(3), 100.0, 0.1, 10.0, zeta_cr=-1e-17)
    with pytest.raises(ValueError, match="finite and >= 0"):
        k3.rates(np.zeros(3), 100.0, 0.1, 10.0, zeta_cr=float("nan"))


def test_v3_multiphoton_and_cross_group_absorbed_power():
    k = _synthetic_v3_anchor()
    # Single group 2 at G0 = 100 -> kappa_mp = 1e-19 * 10 = 1e-18 -> R = 100 * f_unit * 1e-18
    F = np.array([0.0, 0.0, 100.0 * k.f_unit[2, 0]])
    egy = np.array([0.5, 2.5, k.e_mean[2, 0]])
    K100, _ = k.photon_rates(F, egy)
    assert np.allclose(K100[1, :, 1:], F[2] * 1e-18, rtol=1e-12)
    # Single group at G0 = 0.5 (below mp_g0[0]=1) clamps to G0=1 (matches linear v2)
    F_lo = np.array([0.0, 0.0, 0.5 * k.f_unit[2, 0]])
    K_lo, _ = k.photon_rates(F_lo, egy)
    assert np.allclose(K_lo[1, :, 1:], F_lo[2] * 1e-19, rtol=1e-12)
    # Adding strong optical group 1 (50x f_unit[1], low absorption) raises P_tot by 26x (not 51x!)
    F_mix = np.array([0.0, 50.0 * k.f_unit[1, 0], 1.0 * k.f_unit[2, 0]])
    K_mix, _ = k.photon_rates(F_mix, egy)
    # P_1 = 50 * 5e8 * 1e-30 = 2.5e-20; P_2 = 1e8 * 1e-29 = 1e-21 -> P_tot / P_unit_2 = 26 -> kappa ~ sqrt(26)
    assert np.allclose(K_mix[1, :, 1:], F_mix[2] * 1e-19 * np.sqrt(26.0), rtol=1e-12)


def test_v3_cosmic_rays_two_basis_and_pah_cell():
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.pah_cell import PAHCellModel
    from pycalima.pahchem import cosmic_rays

    k = _synthetic_v3_anchor()
    zl = cosmic_rays.shape_zeta("L", cosmic_rays.STANDARD_COLUMN) / cosmic_rays.H2_PER_H
    zh = cosmic_rays.shape_zeta("H", cosmic_rays.STANDARD_COLUMN) / cosmic_rays.H2_PER_H
    Kl, Wl = k.cr_rates(zl)
    Kh, Wh = k.cr_rates(zh)
    assert np.allclose(Kl[3], k.cr_L[0]) and np.allclose(Kh[3], k.cr_H[0])
    # Midpoint blend is exact linear combination
    zm = 0.5 * (zl + zh)
    Km, _ = k.cr_rates(zm)
    assert np.allclose(Km[3], 0.5 * (k.cr_L[0] + k.cr_H[0]), rtol=1e-12)
    # Dark core (photon_free=True, n_HI > 0) still receives CR ionisation and heating
    grid = MassGrid(np.array([1e-22, 1e-20]), 1.6)
    model = PAHCellModel([k], grid, n_pah_bins=1)
    st0 = model.solve(np.array([1e-6]), np.array([1e-27]), None, 15.0, 1e-4, n_HI=2.0, photon_free=True, zeta_cr=0.0)
    st_cr = model.solve(np.array([1e-6]), np.array([1e-27]), None, 15.0, 1e-4, n_HI=2.0, photon_free=True, zeta_cr=zh)
    assert st_cr.heating[0] > st0.heating[0] and st_cr.Zmean[0] > st0.Zmean[0]


def test_v3_live_pahchem_multiphoton_and_cr(anchor):
    """Verify v3 multiphoton at G0 = 1e3 and CR at midpoint + 2*ZETA_H directly against pahchem."""
    from pycalima.pahchem import cosmic_rays

    _, k, pop = anchor
    assert k.has_v3 and k.mp_k is not None and k.cr_L is not None
    # Single-group G0 = 1000 (on-node) and G0 = 300 (off-node log-log interpolation) match pahchem
    for g0_test, atol in ((1000.0, 1e-7), (300.0, 1e-5)):
        F, egy = _cell(k, g0=g0_test, g=1)
        env = PK.photon_environment(g0_test, 1.0, k.L0[1], k.L1[1], **GAS)
        st_k, _ = k.solve(F, GAS["T"], GAS["n_e"], GAS["n_h"], GAS["ions"], egy)
        Ft = pop.joint_networks(env)[0].steady_state_closed()
        assert np.allclose(st_k, Ft, rtol=0.0, atol=atol), g0_test
    # CR midpoint & above ZETA_H match pahchem
    zl = cosmic_rays.shape_zeta("L", cosmic_rays.STANDARD_COLUMN) / cosmic_rays.H2_PER_H
    zh = cosmic_rays.shape_zeta("H", cosmic_rays.STANDARD_COLUMN) / cosmic_rays.H2_PER_H
    for z in (0.5 * (zl + zh), 2.0 * zh):
        env_cr = PK._cr_only_env(PK.photon_environment(PK.G0_TINY, 1.0, k.L0[1], k.L1[1], **GAS), z)
        K_k, _ = k.rates(np.zeros(k.L0.size), GAS["T"], GAS["n_e"], GAS["n_h"], GAS["ions"], zeta_cr=z)
        net = pop.joint_networks(env_cr)[0]
        truth = {}
        for p in net.processes:
            truth[(p.dz, p.dnh)] = truth.get((p.dz, p.dnh), 0.0) + p.rate
        for j, key in enumerate(k.jumps):
            t = truth.get(key, np.zeros(k.shape))
            assert np.allclose(K_k[j], t, rtol=1e-6, atol=1e-10 * float(np.max(t, initial=0.0))), (z, key)
