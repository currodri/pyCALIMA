"""Population fits of observed PAH bands (M7d): the machinery's invariants.

The PAHdb-based tests need PAHdb v3.20 ($CALIMA_PAHDB_DIR, manual dataset
``pahdb-theoretical-v3-20``) and skip without it; the others run anywhere.
"""

import re

import numpy as np
import pytest

from pycalima.pahchem import dos, emission, population
from pycalima.pahchem.baseline import E_PH, Environment

_CACHE = {}
WINDOWS = {"3.3": (3.2, 3.36), "6.2": (6.0, 6.6), "11.2": (11.1, 11.8), "12.7": (12.3, 13.1)}


def _cache_dir():
    """The session's shared table cache (``v400_records.cache_dir``, clean-up topic 9, A1)."""
    import v400_records

    return v400_records.cache_dir()


def _ascii():
    from pycalima._datasets import DatasetUnavailable
    from pycalima.pahchem import ames_suite

    try:
        return ames_suite.ascii_path()
    except DatasetUnavailable:
        pytest.skip("PAHdb v3.20 not installed (calima-fetch-data import pahdb-theoretical-v3-20 ...)")


def _library():
    if "lib" not in _CACHE:
        _CACHE["lib"] = population.library_m20(_ascii())
    return _CACHE["lib"]


def _all_anions():
    if "all_anions" not in _CACHE:
        _CACHE["all_anions"] = population.library_m20(_ascii(), all_anions=True)
    return _CACHE["all_anions"]


def _numeric_window(freqs, strength, lo_um, hi_um, local):
    grid = np.arange(400.0, 4000.0, 0.05)
    s = emission.spectrum(freqs, strength, grid)
    m = (grid >= 1e4 / hi_um) & (grid <= 1e4 / lo_um)
    flux = s[m].sum() * 0.05
    if local:
        lam = 1e4 / grid[m]
        f1, f2 = np.interp([1e4 / lo_um, 1e4 / hi_um], grid, s)
        flux -= ((f1 + (f2 - f1) * (lam - lo_um) / (hi_um - lo_um)).sum() * 0.05)
    return flux


@pytest.mark.parametrize("local", [False, True])
def test_band_matrix_equals_numeric_integral_of_the_spectrum(local):
    freqs = np.array([3050.0, 1610.0, 890.0, 845.0, 790.0, 1300.0])
    strength = np.array([1.0, 0.5, 2.0, 1.0, 0.7, 0.3])
    M = population._band_matrix(freqs, WINDOWS, local=tuple(WINDOWS) if local else ())
    for b, (lo, hi) in WINDOWS.items():
        got = strength @ M[:, list(WINDOWS).index(b)]
        assert got == pytest.approx(_numeric_window(freqs, strength, lo, hi, local), rel=2e-3, abs=1e-6)


def test_local_baseline_removes_a_line_far_outside_the_window():
    M = population._band_matrix([2000.0], {"11.2": (11.1, 11.8)}, local=("11.2",))
    M0 = population._band_matrix([2000.0], {"11.2": (11.1, 11.8)})
    assert abs(M[0, 0]) < 1e-2 * M0[0, 0]        # left: the line's curvature across the window


def test_fit_recovers_a_synthetic_population():
    rng = np.random.default_rng(1)
    F = rng.uniform(0.05, 1.0, size=(20, 8))
    bands = [f"b{i}" for i in range(8)]
    true = np.zeros(20)
    true[[2, 7, 15]] = [3.0, 1.0, 0.5]
    model = true @ F
    obs = dict(zip(bands, model / model[0]))
    res = population.fit_abundances(F, obs, "b0")
    assert res["chi2"] < 1e-8
    for b in bands:
        assert res["ratios"][b] == pytest.approx(obs[b], rel=1e-6)
    # with the true species only, the weights themselves come back (normalised to b0)
    sub = population.fit_abundances(F[[2, 7, 15]], obs, "b0")
    assert sub["weights"] == pytest.approx(true[[2, 7, 15]] / model[0], rel=1e-6)


def test_bootstrap_is_reproducible_and_non_negative():
    rng = np.random.default_rng(2)
    F = rng.uniform(0.05, 1.0, size=(6, 5))
    obs = dict(zip("abcde", (np.ones(6) @ F) / (np.ones(6) @ F)[0]))
    b1 = population.bootstrap(F, obs, "a", n=20, seed=3)
    b2 = population.bootstrap(F, obs, "a", n=20, seed=3)
    assert np.array_equal(b1, b2) and (b1 >= 0).all()


def test_population_statistics_counts_edge_hydrogens():
    lib = [population.Molecule("a", 24, 12, {"solo": 0, "duo": 12, "trio": 0, "quartet": 0}, {}, {}, 7.0),
           population.Molecule("b", 54, 18, {"solo": 6, "duo": 12, "trio": 0, "quartet": 0}, {}, {}, 6.0)]
    s = population.population_statistics(lib, [1.0, 1.0])
    assert s["mean_nc"] == pytest.approx(39.0)
    assert s["solo/duo"] == pytest.approx(6.0 / 24.0)
    assert s["solo/trio"] == np.inf
    assert population.population_statistics(lib, [1.0, 1.0], by="carbon")["mean_nc"] == pytest.approx(
        (24**2 + 54**2) / 78.0)


# -- PAHdb ----------------------------------------------------------------------------------------
def test_m20_sample_uids_match_their_v3_20_formulas():
    from pycalima.pahchem import ames_suite, maragkoudakis2020

    s = maragkoudakis2020.sample()
    meta = ames_suite.read_metadata(_ascii(), s.uid)
    for r in s.itertuples():
        m = re.match(r"C(\d+)H(\d+)", meta[r.uid]["FORMULA"])
        assert (int(m[1]), int(m[2]), meta[r.uid]["CHARGE"]) == (r.nc, r.nh, r.charge), r.uid


def test_library_m20_pairs_and_dft_energetics():
    lib = _library()
    assert len(lib) == 133
    assert sum(m.ea_ev is not None for m in lib) == 38
    for m in lib:
        assert sum(m.edges.values()) <= m.nh
        assert 3.5 < m.ip_ev < 8.0          # lowest: C82H24 (561), 3.76 eV
        assert m.ea_ev is None or 0.0 < m.ea_ev < m.ip_ev
    c54 = next(m for m in lib if m.name == "C54H18 (37)")
    assert c54.ip_ev == pytest.approx(6.14, abs=0.3)       # Andrews+16 Table A.1 (Malloci+07)
    nc, ip = np.array([m.nc for m in lib]), np.array([m.ip_ev for m in lib])
    assert np.corrcoef(np.log(nc), ip)[0, 1] < -0.5



def test_all_anions_extends_but_keeps_the_table_h3_anions():
    lib, ext = _library(), _all_anions()
    assert [m.name for m in lib] == [m.name for m in ext]
    assert sum(m.ea_ev is not None for m in ext) == 94          # anions matched by bond graph
    for a, b in zip(lib, ext):
        if -1 in a.uids:
            assert b.uids[-1] == a.uids[-1]
        if b.ea_ev is not None:
            assert 0.0 < b.ea_ev < b.ip_ev and b.species[-1].charge == -1 and b.species[-1].nc == b.nc

def test_charge_balance_follows_the_conditions():
    lib = _library()
    mol = next(m for m in lib if m.ea_ev is not None and m.nc >= 40)
    base = Environment("test", 1e4, 5e4, 10.0, 500.0, 40000)
    f = population.charge_fractions(mol, base)
    assert sum(f.values()) == pytest.approx(1.0) and set(f) == {-1, 0, 1}
    brighter = population.charge_fractions(mol, Environment("g", 1e5, 5e4, 10.0, 500.0, 40000))
    denser = population.charge_fractions(mol, Environment("e", 1e4, 5e4, 100.0, 500.0, 40000))
    assert brighter[1] > f[1] > denser[1]
    assert brighter[-1] < f[-1] < denser[-1]


def test_emitted_band_energy_equals_absorbed_heating():
    mol = next(m for m in _library() if m.name == "C54H18 (37)")
    pop = population.Population([mol], {"all": (1.0, 1e4)}, cache_dir=_cache_dir())
    env = Environment("test", 1e4, 5e4, 10.0, 500.0, 40000)
    for z in mol.charges:
        b = pop.basis(mol, z, population.field_shape(env))
        absorbed = env.g0 * (b.absorbed + b.recombination)                  # photons plus recombination heating
        assert pop.state_band_fluxes(mol, z, env)[0] + env.g0 * b.rf_power == pytest.approx(absorbed, rel=0.01)


def test_recombination_heating_deposits_the_threshold_at_the_ionisation_rate():
    from pycalima.pahchem import dos
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in population.library_m20(_ascii()) if m.name == "C54H18 (37)")
    shape = ("kurucz", 40000)
    on = population.Population([mol], {"all": (1.0, 1e4)}, cache_dir=_cache_dir())
    off = population.Population([mol], {"all": (1.0, 1e4)}, params=Params(recombination_heating=False), cache_dir=_cache_dir())
    b0, b1 = on.basis(mol, 0, shape), on.basis(mol, 1, shape)
    assert b0.recombination == pytest.approx(b0.k_up * mol.ionisation_ev[0] * dos.CM_PER_EV)
    assert b1.recombination == pytest.approx(b1.k_up * on.library[0].ionisation_ev[1] * dos.CM_PER_EV)
    library = population.Population([mol], {"all": (1.0, 1e4)}, params=Params(charge_ladder="library"), cache_dir=_cache_dir())
    assert library.basis(mol, 1, shape).recombination == 0.0                # the top of the chain
    assert off.basis(mol, 0, shape).recombination == 0.0
    assert b0.emitted.sum() + b0.rf_power == pytest.approx(b0.absorbed + b0.recombination, rel=0.01)
    assert b0.emitted.sum() > 1.2 * off.basis(mol, 0, shape).emitted.sum()  # neutrals: tens of per cent more power


def test_photoelectron_power_is_the_partitioned_excess_energy():
    """int sigma Y F p (E - IP) dE: zero above the field's edge, linear in p, and the analytic value for flat inputs."""
    from pycalima.pahchem import fields, photo

    field = fields.draine1978(g0=1.0)
    sigma, y = np.full(E_PH.size, 1e-16), np.ones(E_PH.size)
    ip = 7.0
    on = E_PH >= ip
    exact = np.trapezoid((1e-16 * (E_PH - ip) * field.flux_at(E_PH))[on], E_PH[on])
    assert photo.photoelectron_power(field, sigma, y, E_PH, ip, 1.0) == pytest.approx(exact, rel=2e-3)
    assert photo.photoelectron_power(field, sigma, y, E_PH, ip, 0.46) == pytest.approx(
        0.46 * photo.photoelectron_power(field, sigma, y, E_PH, ip, 1.0))
    assert photo.photoelectron_power(field, sigma, y, E_PH, 13.6, 1.0) == 0.0


def test_photoelectric_heating_shares_the_charge_balance_rates():
    """Per state, Gamma / (p k_up) is the mean photoelectron excess, between 0 and 13.6 - IP, with k_up the basis
    rate that sets the charge balance; the anion detaches with p = 1; eps falls as gamma = G0 T^0.5 / n_e rises."""
    from pycalima.pahchem import photo

    mol = next(m for m in _library() if m.name == "C54H18 (37)")
    pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    env = Environment("test", 1e3, 1e4, 3.0, 300.0, 40000)
    shape = population.field_shape(env)
    G, _ = pop._pe_stack(shape)
    own = pop.library[0]                                                    # its ladder, to the cold limit
    live = pop._live_charges(own, shape)
    for z in live[:-1]:
        p = 1.0 if z < 0 else photo.PHOTOELECTRON_PARTITION
        mean_excess = G[0, z - pop.zmin] / (p * pop.basis(own, z, shape).k_up)
        assert 0.0 < mean_excess < 13.6 - own.ionisation_ev[z]
    # neither the last state the field reaches nor the top of the chain ionises
    assert G[0, live[-1] - pop.zmin] == 0.0 and G[0, max(own.charges) - pop.zmin] == 0.0
    gamma, gz, eps = pop.photoelectric_heating(env)
    assert gamma[0] == pytest.approx(gz[0].sum()) and 0.0 < eps[0] < 0.2
    from dataclasses import replace

    from pycalima.pahchem.baseline import Params

    _, gz5, _ = population.Population([mol], WINDOWS, params=replace(Params(), photoelectron_partition=0.5), cache_dir=_cache_dir()).photoelectric_heating(env)
    i0, i1 = 0 - pop.zmin, 1 - pop.zmin
    assert gz5[0, i0] == pytest.approx(gz[0, i0] * 0.5 / photo.PHOTOELECTRON_PARTITION)
    if -1 in mol.charges:
        assert gz5[0, -1 - pop.zmin] == pytest.approx(gz[0, -1 - pop.zmin])     # detachment: p = 1 either way
    assert gz5[0, i1] == 0.0 or gz5[0, i1] == pytest.approx(gz[0, i1] * 0.5 / photo.PHOTOELECTRON_PARTITION)
    _, _, eps_hi = pop.photoelectric_heating(Environment("bright", 1e5, 1e4, 3.0, 300.0, 40000))
    assert eps_hi[0] < eps[0]                                              # more charge, higher barrier


def test_statistical_detachment_gives_slow_electrons_and_bounded_efficiency():
    """detachment = "statistical": the yield is a probability at least the prompt WD01 share; detached electrons
    carry less than E - EA (mostly thermionic, < 0.5 eV above ~6 eV); with anions present the PE efficiency
    stays in the BT94/WD01 range instead of the ~0.3-0.6 that full-excess electrons give."""
    from pycalima.models.dust_charge.shared_physics import photodetachment_cross_section_vec
    from pycalima.pahchem import photo
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)
    y, ek = population.statistical_detachment(mol)
    fuv = slice(population.E_PH_VIS.size, population.E_PH_VIS.size + E_PH.size)   # the 5-13.6 eV part
    y, ek = y[fuv], ek[fuv]
    assert np.array_equal(population.E_PH[fuv], E_PH)
    ea = mol.ionisation_ev[-1]
    prompt = photodetachment_cross_section_vec(E_PH, ea, -1) / photo.sigma_li_draine(mol.nc, -1, E_PH)
    assert np.all((y >= np.clip(prompt, 0, 1) - 1e-12) & (y <= 1 + 1e-12))
    assert np.all(ek[E_PH > ea] < E_PH[E_PH > ea] - ea) and np.all(ek[E_PH > 7.0] < 0.5)
    env = Environment("cnm", 1.7, 0.0, 0.04, 100.0, None)
    att = {"attachment_model": "constant"}                                     # f = 1: anion-rich, so detachment decides
    stat = population.Population([mol], WINDOWS, params=Params(detachment="statistical", **att), cache_dir=_cache_dir())
    assert stat.charge_matrix(env)[0, -1 - stat.zmin] > 0.1                 # anions matter here
    assert 0.0 < stat.photoelectric_heating(env)[2][0] < 0.08
    jochims = population.Population([mol], WINDOWS, params=Params(detachment="jochims", **att), cache_dir=_cache_dir())
    assert jochims.photoelectric_heating(env)[2][0] > 0.15                     # full-excess electrons


@pytest.mark.parametrize("name, shifts", [("C30H14 (7277)", {-1: 0.37, 0: 0.6, 1: 0.64, 2: 0.64}),
                                          ("C32H14 (591)", {})])
def test_detachment_near_the_ea_leaves_no_negative_internal_energy(name, shifts):
    """Anions whose EA lies a few meV below a node of E_PH: C30H14 (7277)- with the calibrated threshold shifts (EA
    1.0207 eV, 4.3 meV below 1.025 eV) and C32H14 (591)- with the DFT ones (EA 0.9974 eV, 2.6 meV below 1.0 eV). There
    the delayed electron's mean energy on the attachment grid exceeded the excess, and ``ionisation_deposits`` raised
    (E_int -2.8e-10 and -4.2e-10 eV; three DFT-threshold anions of v4.00 did). The detached electron takes at most
    E - EA, so E_int >= 0."""
    from pycalima import _paths
    from pycalima._datasets import DatasetUnavailable
    from pycalima.pahchem.baseline import Params

    try:
        lib = population.library_v400(min_nc=21, cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")
    except DatasetUnavailable:
        pytest.skip("PAHdb v4.00 not installed")
    mol = next(m for m in population.shift_thresholds(lib, shifts) if m.name.startswith(name))
    params, ea, e = Params(), mol.ionisation_ev[-1], population.E_PH
    above = e > ea
    assert 0.0 < e[above].min() - ea < 0.005
    assert np.all(population.electron_energy(mol, -1, params)[above] <= e[above] - ea + 1e-12)
    shape = population.field_shape(Environment("cell", 15.35, 816.3, 7.99, 61.35, 15000, optical_isrf=0.0))
    (dz, k, e_int, _), = population.ionisation_deposits(mol, -1, params, shape)
    assert dz == 1 and k > 0.0 and np.all(e_int >= 0.0)


@pytest.mark.parametrize("detachment", ["jochims", "statistical"])
def test_ionising_photons_heat_conserves_the_absorbed_energy(detachment):
    """With ``ionising_photons_heat``, internal energy + electron energy + binding work = absorbed energy, for
    every charge (the anion's detached electron takes all, or the statistical share, of the excess)."""
    from pycalima.pahchem import photo
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)
    p = Params(ionising_photons_heat=True, detachment=detachment)
    field = population._unit_field(("kurucz", 40000, 500.0))
    for z in mol.charges:
        inp = population._basis_inputs(mol, z, ("kurucz", 40000, 500.0), 200.0, 1e5, p)
        sigma = photo.sigma_li_draine(mol.nc, z, population.E_PH)
        h = population.deposit_spectrum(field, sigma, inp["yield_"], inp["threshold_ev"], True, inp["electron_ev"])
        kept = np.trapezoid(h * population.E_DEP, population.E_DEP)
        out = field.photon_rate(sigma * inp["yield_"] * (inp["electron_ev"] + inp["threshold_ev"]), population.E_PH)
        assert (kept + out) / field.photon_rate(sigma * population.E_PH, population.E_PH) == pytest.approx(1.0, abs=1e-3)


def test_photoelectron_energy_conserves_the_excess_and_follows_the_measured_share():
    """<E_k> + E_int = E - IP; share 0.46 up to 13.6 eV, the Hrodmarsson+25 means to 21.9 eV, then a constant E_int."""
    from pycalima.pahchem import photo

    E = np.array([5.0, 8.0, 13.6, 18.0, 21.9, 50.0, 300.0])
    ke, ei = photo.photoelectron_energy(E, 6.5)
    assert np.allclose(ke + ei, np.clip(E - 6.5, 0, None)) and ke[0] == 0.0 == ei[0]
    assert ke[1] == pytest.approx(0.46 * 1.5) and ke[2] == pytest.approx(0.46 * 7.1)
    assert ke[3] == pytest.approx(0.56 * 11.5) and ei[5] == pytest.approx(ei[4]) == pytest.approx(ei[6])


def test_neutral_reference_reads_a_charge_state_on_its_neutral_ladder():
    """``reference_ev``: a state of threshold T reads the shares at E - (T - IP0). The neutral is unchanged, the excess still
    splits exactly, below 13.6 eV a charged state keeps the constant share, and far above every charge keeps the neutral's
    hole."""
    from pycalima.pahchem import photo

    E = np.linspace(5.0, 300.0, 2000)
    ip0 = 6.5
    assert np.array_equal(photo.photoelectron_energy(E, ip0, reference_ev=ip0)[0], photo.photoelectron_energy(E, ip0)[0])
    hole = photo.photoelectron_energy(np.array([300.0]), ip0)[1][0]
    for thr in (9.3, 12.1, 25.0, 40.0):
        ke, ei = photo.photoelectron_energy(E, thr, reference_ev=ip0)
        assert np.allclose(ke + ei, np.clip(E - thr, 0.0, None))
        lo = (E >= thr) & (E <= 13.6)
        assert np.allclose(ke[lo], 0.46 * (E[lo] - thr))
        assert np.allclose(ei[E - thr > 21.9 - ip0], hole)


def test_neutral_reference_leaves_lyman_cut_heating_alone_but_the_anions():
    """In a field cut at 13.6 eV the shifted reading changes no neutral and no cation (their shifted energies stay below
    13.6 eV, where the share is constant): with the anion's electron taking E - EA (Jochims), Gamma_PE per charge is the same."""
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.name == "C54H18 (37)")
    env = Environment("pdr", 1e3, 1e4, 1.0, 500.0, 40000)
    g = {r: population.Population([mol], WINDOWS, params=Params(detachment="jochims", photoelectron_reference=r), cache_dir=_cache_dir())
         .photoelectric_heating(env)[1] for r in ("photon", "neutral")}
    assert np.allclose(g["photon"], g["neutral"], rtol=1e-12, atol=0.0) and g["photon"].any()


def test_euv_grid_leaves_lyman_cut_fields_unchanged_and_closes_the_energy():
    """For a field cut at 13.6 eV the EUV grid adds nothing (rates as on the 5-13.6 eV grid alone). With EUV and
    ionising deposits, every absorbed eV ends up as vibrational deposit, photoelectron energy or ionisation
    work; the EUV raises the charge and the heating, and the top state's ionisations are reported."""
    from dataclasses import replace

    from pycalima.pahchem import dos, photo
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.name == "C54H18 (37)")
    fuv = population.E_PH <= 13.6
    pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    own = pop.library[0]                                                    # its ladder, to the cold limit
    f1 = population._unit_field(("kurucz", 40000))
    for z in pop._live_charges(own, ("kurucz", 40000)):
        sig = photo.sigma_uv(mol.nc, z, population.E_PH)
        y = population._yield(own, z, pop.p)
        assert pop.basis(own, z, ("kurucz", 40000)).k_up == pytest.approx(
            photo.ionisation_rate(f1, sig[fuv], y[fuv], population.E_PH[fuv]), rel=1e-6)
    heat = population.Population([mol], WINDOWS, params=replace(Params(), ionising_photons_heat=True, ionisation_heating=False), cache_dir=_cache_dir())
    shape = ("kurucz", 40000, 99.0)
    fe = population._unit_field(shape)
    own = heat.library[0]
    for z in heat._live_charges(own, shape):                                # every state, highly charged ones too
        b = heat.basis(own, z, shape)
        sig = photo.sigma_uv(mol.nc, z, population.E_PH)
        thr = population.state_threshold(own, z)
        y = population._yield(own, z, heat.p)
        ke = population.electron_energy(own, z, heat.p)                     # the bases' electron (the "neutral" reading)
        parts = (b.absorbed / dos.CM_PER_EV + thr * b.k_up
                 + photo.photoelectron_power(fe, sig, y, population.E_PH, thr, electron_energy_ev=ke))
        assert parts == pytest.approx(fe.photon_rate(sig * population.E_PH, population.E_PH), rel=1e-3)
    cut = Environment("cut", 1e4, 1e3, 30.0, 500.0, 40000)
    euv = Environment("euv", 1e4, 1e3, 30.0, 500.0, 40000, 99.0)
    z_mean = lambda env: float(heat.charge_matrix(env)[0] @ np.array(heat.zs))      # noqa: E731
    assert z_mean(euv) > z_mean(cut)
    assert heat.photoelectric_heating(euv)[0][0] > 2.0 * heat.photoelectric_heating(cut)[0][0]
    assert heat.chain_overflow(cut)[0] == 0.0 < heat.chain_overflow(euv)[0]


@pytest.mark.parametrize("double", ["none", "knockout"])
def test_ionisation_heating_closes_each_ionisation_in_its_product(double):
    """``Params.ionisation_heating``: out of every state below the top, the product's deposit, the electrons' energy (as
    Gamma_PE takes it, ``_pe_stack``) and the ionisation work add up to the energy the ionising absorptions take, with one
    electron and with two; the rates are the charge chain's; one event's IR in the product is its mean deposit; and the
    band power rises by exactly those deposits."""
    from pycalima.pahchem import photo
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.name == "C54H18 (37)")
    shape = ("kurucz", 40000, 99.0)                                  # below the C 1s edge: valence only
    f1 = population._unit_field(shape)
    pops = {h: population.Population([mol], {"all": (1.0, 1e4)}, params=Params(double_ionisation=double, ionisation_heating=h), cache_dir=_cache_dir())
            for h in (False, True)}
    pop = pops[True]
    own = pop.library[0]
    G, _ = pop._pe_stack(shape)
    k_up, k2 = pop._stack(shape), pop._double_stack(shape)
    live = pop._live_charges(own, shape)
    for z in live[:-1]:                                              # the top state's ionisations leave the chain
        i = z - pop.zmin
        rows = population.ionisation_deposits(own, z, pop.p, shape)
        k = {dz: kk for dz, kk, _, _ in rows}
        assert sum(k.values()) == pytest.approx(k_up[0, i], rel=1e-9)
        assert k.get(2, 0.0) == pytest.approx(k2[0, i], rel=1e-9, abs=1e-300)
        sigma, y = population.valence_sigma(own, z, pop.p, shape), population._yield(own, z, pop.p)
        dep = sum(kk * float(w @ e) for _, kk, e, w in rows)
        work = k.get(1, 0.0) * population.state_threshold(own, z) + k.get(2, 0.0) * population.double_threshold(own, z)
        assert dep + G[0, i] + work == pytest.approx(f1.photon_rate(sigma * y * population.E_PH, population.E_PH), rel=1e-9)
    for z in (1, 2):
        rows = population.ionisation_products(own, z, pop.p, shape)
        assert [r[0] for r in rows] == ([1, 2] if double == "knockout" and z == 2 else [1])
        for (_, _, e, w), members in zip(rows, pop._response(own, z, ("ion", shape))[1]):
            assert members[0][0].sum() / dos.CM_PER_EV == pytest.approx(float(w @ e), rel=5e-3)
    env = Environment("euv", 1e4, 1e3, 30.0, 500.0, 40000, 99.0)
    F = {h: p_.band_fluxes(env)[0][0, 0] for h, p_ in pops.items()}
    h = pop.hydrogenation_fractions(env)[0][0]
    flows = [(z, idx, rate) for _, z, which, idx, rate, _ in pop._deposit_flows(env) if which == ("ion", shape)]
    added = sum(rate * float(np.sum(h[: len(m)] * [em.sum() for em, *_ in m[:population.N_EMITTING]]))
                for z, idx, rate in flows for m in [pop._response(own, z, ("ion", shape))[1][idx]])
    assert flows and F[True] - F[False] == pytest.approx(added, rel=1e-2)          # the window misses Lorentzian wings
    with pytest.raises(ValueError, match="twice"):
        population.Population([mol], WINDOWS, params=Params(ionising_photons_heat=True), cache_dir=_cache_dir())


def test_cosmic_rays_ionise_in_the_dark_and_deposit_what_their_passages_leave():
    """``Params.cosmic_rays``: an Environment with zeta_cr needs it. In a dim cloud with few electrons the passages raise
    the charge, more with more zeta; the heat their flows deposit is zeta f(Z) times each state's passage heat
    (``cr_passages``, split on the heat nodes keeping the mean), less the steps past the cold limit; and G0 below the k_H
    table continues each rate's first log-log slope."""
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.nc <= 24)
    dark = lambda zeta: Environment("dark", 1e-2, 1e3, 1e-6, 20.0, None, optical_isrf=0.0, zeta_cr=zeta)  # noqa: E731
    with pytest.raises(ValueError, match="cosmic_rays"):
        population.Population([mol], WINDOWS, params=Params(cosmic_rays=False), cache_dir=_cache_dir()).charge_matrix(dark(1e-16))
    pop = population.Population([mol], WINDOWS, params=Params(cosmic_rays=True), cache_dir=_cache_dir())
    zs = np.array(pop.zs, dtype=float)
    zbar = [float(pop.charge_matrix(dark(z))[0] @ zs) for z in (0.0, 1e-16, 1e-15)]
    assert zbar[0] < zbar[1] < zbar[2]
    env = dark(1e-15)
    f = pop.charge_matrix(env)[0]
    cr = pop._cr_rates(env)
    own = pop.library[0]
    expect = 0.0
    for z in own.charges:
        k_node = cr["k_node"][(0, z - pop.zmin)]
        for dz in range(k_node.shape[0]):
            if z + dz <= max(own.charges):
                expect += f[z - pop.zmin] * float(k_node[dz] @ population.HEAT_NODES_EV)
    got = sum(rate * population.HEAT_NODES_EV[idx] for _, _, which, idx, rate, _ in pop._deposit_flows(env) if which == "heat")
    assert got == pytest.approx(expect, rel=1e-12) and got > 0.0
    assert pop.cr_beyond(env)[0] >= 0.0
    g = population.K_H_G0_GRID
    tab = np.array([[2.0, 2.0 * g[1]], [3.0, 3.0 * g[1] ** 2]]) * np.ones((1, 1))
    tab = np.concatenate([tab, np.ones((2, g.size - 2))], axis=1)
    assert pop._interp_g0(tab, 0.1) == pytest.approx([0.2, 0.03])
    assert pop._interp_g0(tab, g[0]) == pytest.approx([2.0, 3.0])


def test_a_dark_cloud_at_g0_zero_is_the_limit_of_a_dim_one():
    """G0 = 0 (cosmic rays only): every photon rate is 0, the limit of ``_interp_g0``'s continuation below the k_H table,
    so the fission default's proton emission (which reads those tables in every charge solve) solves there too, and the
    charge meets that of G0 -> 0, linearly (single photons). Before 2026-11-26 it raised (check_dense_cloud_charge.py's
    G0 = 0 cross-check). Since clean-up topic 7 (J1) the cell holds the CR-induced UV field (G0 2 here), so the dim
    cells are a sum of it and G0 x Draine: the gap is linear from G0 1e-6 down to a round-off floor of ~1e-8 (2e-8 at
    G0 1e-10, from 1e-8 and 1e-10 before)."""
    from pycalima.pahchem.baseline import Params

    assert Params().fission
    mol = next(m for m in _library() if m.nc <= 24)
    pop = population.Population([mol], WINDOWS, params=Params(cosmic_rays=True), cache_dir=_cache_dir())
    dark = lambda g0: Environment("dark", g0, 1e3, 1e-6, 20.0, None, optical_isrf=0.0, zeta_cr=1e-16)  # noqa: E731
    f = pop.charge_matrix(dark(0.0))
    assert np.isfinite(f).all() and f.sum() == pytest.approx(1.0)
    gap = [np.abs(pop.charge_matrix(dark(g0)) - f).max() for g0 in (1e-6, 1e-8)]
    assert gap[0] > 0.0 and gap[1] == pytest.approx(1e-2 * gap[0], rel=1e-2)
    tab = np.ones((2, population.K_H_G0_GRID.size))
    assert np.array_equal(pop._interp_g0(tab, 0.0), [0.0, 0.0])
    with pytest.raises(ValueError, match="outside"):
        pop._interp_g0(tab, -1e-3)


def test_draine_cells_below_their_old_star_light_get_nodes_about_them():
    """``g0_nodes`` (audit 2026-11-25, bug 2): K_H_G0_GRID, the same object, for every shape but a Draine one with more
    old-star light per unit G0 than at G0 = optical_isrf (r > 1). There: 13 increasing nodes whose top holds
    OLD_STARS_NODE_MAX x the old stars; a cell with optical_isrf 1 on node 2; every cell of the shape (optical_isrf =
    r G0) with optical_isrf 0.1 ... OLD_STARS_NODE_MAX on the grid, a dusty cell with optical_isrf 2000 at G0 20 too
    (it shares r = 100 with G0 0.01, optical_isrf 1); read by ``_interp_g0`` with no extrapolation."""
    from dataclasses import replace

    K = population.K_H_G0_GRID
    for shape in (("draine",), ("draine", 1.0), ("draine", 1e-2), ("kurucz", 30000), ("powerlaw", 1.0, 13.6, 1.0)):
        assert population.g0_nodes(shape) is K
    for g0 in (0.9, 0.1, 1e-2, 1e-3, 1e-4):
        shape = population.field_shape(Environment("cell", g0, 1e2, 1e-2, 100.0, None))      # optical_isrf 1
        nodes = population.g0_nodes(shape)
        assert nodes.size == K.size and np.all(np.diff(nodes) > 0)
        assert nodes[-1] * shape[1] == pytest.approx(population.OLD_STARS_NODE_MAX, rel=1e-12)
        assert nodes[2] == pytest.approx(g0, rel=1e-12)
    for g0, optical in ((0.01, 1.0), (20.0, 2000.0), (1e3, 1e4), (0.05, 0.12), (1e-2, 0.99e5)):     # all r > 1
        shape = population.field_shape(replace(Environment("cell", g0, 1e2, 1e-2, 100.0, None), optical_isrf=optical))
        nodes = population.g0_nodes(shape)
        assert nodes[0] <= g0 <= nodes[-1]
    pop = population.Population(_library()[:1], WINDOWS, cache_dir=_cache_dir())
    shape = population.field_shape(Environment("cell", 1e-3, 1e2, 1e-2, 100.0, None))
    nodes = population.g0_nodes(shape)
    tab = np.stack([nodes, nodes ** 2])                               # power laws: log-log exact between nodes
    assert pop._interp_g0(tab, 3e-3, shape) == pytest.approx([3e-3, 9e-6], rel=1e-12)
    with pytest.raises(ValueError, match="optical_isrf <= OLD_STARS_NODE_MAX"):     # optical_isrf 1e6, off the grid
        pop._interp_g0(tab, 1e3, shape)


def test_an_odd_parent_under_old_star_light_gets_both_its_parity_and_its_nodes(monkeypatch):
    """#26 and #29 together: an odd-N_H0 parent's basis under an old-star Draine shape below G0 = 1 hands both its parity
    (``parent_odd``) and its shape's nodes (``g0_nodes``) to every ladder table (keyword-only in ``_loss_tables``, so a
    positional mix-up cannot pass one for the other): changing either changes the tables."""
    from pycalima.pahchem.baseline import Params

    _, lib = _v400()
    mol = next(m for m in lib if m.nh % 2 == 1 and m.nc <= 30)
    shape = population.field_shape(Environment("dense", 1e-2, 1e4, 1e-1, 100.0, None))
    inp = population._basis_inputs(mol, 0, shape, 100.0, 21.5 * population.dos.CM_PER_EV, Params())
    assert inp["parent_odd"] is True and population.g0_nodes(shape) is not population.K_H_G0_GRID
    both = population.build_state_basis(**inp).ladder_h
    even = population.build_state_basis(**{k: v for k, v in inp.items() if k != "parent_odd"}).ladder_h
    nodes = population.g0_nodes
    monkeypatch.setattr(population, "g0_nodes", lambda sh: nodes(sh) * 1.5)
    moved = population.build_state_basis(**inp).ladder_h
    assert np.isfinite(both).all()
    assert not np.allclose(both, even, rtol=1e-6) and not np.allclose(both, moved, rtol=1e-6)


def test_a_large_pah_in_shielded_gas_with_old_stars_gets_its_basis():
    """C268H52 at G0 0.01 with the old stars (optical_isrf 1): on K_H_G0_GRID its top node held 1e6 x Draine and 1e8 x
    the old stars, and the multiphoton cascade did not converge at LOSS_E_CAP_EV; on ``g0_nodes`` it builds, finite."""
    from pycalima.pahchem.baseline import Params

    _, lib = _v400()
    mol = next(m for m in lib if m.name == "C268H52 (6432)")
    shape = population.field_shape(Environment("dense", 1e-2, 1e5, 1e-1, 100.0, None))
    b = population.build_state_basis(**population._basis_inputs(mol, 0, shape, 100.0, 21.5 * population.dos.CM_PER_EV,
                                                                 Params()))
    assert np.isfinite(b.ladder_h).all()


def test_c2h2_loss_and_proton_emission_open_where_their_physics_allows():
    """``population.loss_extras``: C2H2 loss from end rings (quartet H; ``Params.c2h2_loss``) or, for pericondensed
    skeletons, the compact channel (``Params.c2h2_peri``, clean-up topic 6 E2: at a higher barrier, none with
    ``c2h2_peri=None``), only from Z >= +1, where it was measured (pahchem audit m9), proton emission only from Z >= +1 over max(the ladder's H+ dissociation energy, ``impact.fission_barrier``). For a compact closed-shell PAH
    of 20-32 C at +4 the barrier (< 4.1 eV) is below the H loss's 4.41 eV, so a hot deposit sheds more protons than H atoms
    (a radical's weakest C-H, 3.16 eV, would not); the extra
    sinks compete, and never raise the H-loss yield of the same deposit."""
    from dataclasses import replace

    from pycalima.pahchem import dos, impact
    from pycalima.pahchem.baseline import Params, c2h2_peri_channel

    lib = _library()
    p = Params()
    cata = next(m for m in lib if m.edges.get("quartet", 0) > 0)
    peri = next(m for m in lib if m.edges.get("quartet", 0) == 0 and 20 <= m.nc <= 32 and m.nh % 2 == 0)   # closed shell
    names = lambda m, z: [c[0] for c in population.loss_extras(population.extend_ladder(m), z, m.nh, p)]   # noqa: E731
    assert "C2H2" in names(cata, 1) and "C2H2" in names(cata, 2) and "C2H2" in names(peri, 1)
    e0 = lambda m, z, q: dict((c[0], c[1]) for c in population.loss_extras(population.extend_ladder(m), z, m.nh, q))  # noqa: E731
    assert e0(peri, 1, p)["C2H2"] == c2h2_peri_channel(peri.nc, 1, p.c2h2_peri)[0] > e0(cata, 1, p)["C2H2"]
    assert "C2H2" not in e0(peri, 1, replace(p, c2h2_peri=None))
    assert "C2H2" not in names(cata, 0) and "C2H2" not in names(cata, -1)
    assert "Hp" not in names(peri, 0) and "Hp" in names(peri, 1)
    cor = population.extend_ladder(peri)
    hp = dict((c[0], c) for c in population.loss_extras(cor, 4, cor.nh, p))["Hp"]
    d = p.h_even[0] + population.IE_H_EV - population.state_threshold(cor, 3)
    assert hp[1] == pytest.approx(max(d, float(impact.fission_barrier(cor.nc, 4))))
    assert hp[1] < p.h_even[0]
    inp = {f: population._response_inputs(cor, 4, 100.0, 45.0 * dos.CM_PER_EV, q, "rec")
           for f, q in (("on", p), ("off", replace(p, fission=False)))}
    on, off = (population.deposit_response(*inp[f]) [0][0] for f in ("on", "off"))
    assert on[4] > on[1] > 0.0 and on[1] <= off[1] and off[4] == 0.0


def test_bare_skeletons_cool_as_calibrated_and_are_destroyed_only_where_stripped():
    """``bare_species``: without PAHdb modes, the parent's stripped(0) frequencies with the Einstein A times BARE_IR_LAW
    (the neutral; cations BARE_IR_LAW_CATION);
    folding only from N_C BARE_FOLD_MIN_NC (66). ``destruction_rates``: nothing from the bare skeleton where no molecule is bare (a large
    PAH in a mild field), C loss where a small one is stripped, more in a stronger field; the parts add up to the events,
    and the carbon lost to the channels' atoms."""
    from pycalima.pahchem.baseline import Params

    lib = _library()
    small = next(m for m in lib if m.nc <= 24)
    big = next(m for m in lib if m.nc >= 54)
    sp, st = population.bare_species(small, 0), small.species[0].stripped(0)
    a, b = population.BARE_IR_LAW
    assert np.array_equal(sp.freqs_cm, st.freqs_cm) and np.allclose(sp.einstein_a, st.einstein_a * a * small.nc ** b)
    assert all(c[0] != "fold" for c in population.bare_channels(small, Params()))
    assert any(c[0] == "fold" for c in population.bare_channels(population.extend_ladder(big), Params())) == (big.nc >= population.BARE_FOLD_MIN_NC)
    pop = population.Population([small, big], WINDOWS, params=Params(loss_products="cold"), cache_dir=_cache_dir())   # the chain of single steps
    d = {g: pop.destruction_rates(Environment("pdr", g, 1e4, 1.0, 500.0, 40000)) for g in (1e3, 1e5)}
    p0 = {g: [float(c[0]) for c in pop._chain_distributions(Environment("pdr", g, 1e4, 1.0, 500.0, 40000))] for g in d}
    bare = lambda r, s: sum(r[c[0]][s] for c in population.bare_channels(pop.library[s], pop.p))   # noqa: E731
    assert p0[1e3][1] < 1e-30 and bare(d[1e3], 1) < 1e-30            # the exact chain's tail (lstsq rounded it to 0)
    assert p0[1e5][0] > 0.5 and 0.0 < bare(d[1e3], 0) < bare(d[1e5], 0)
    for r in d.values():
        parts = [v for c, v in r.items() if c not in ("events", "carbon", "Cp_atoms")]
        assert np.allclose(r["events"], sum(parts))
        n = {c[0]: c[1] for c in population.bare_channels(pop.library[0], pop.p)}
        expect = sum(n[c] * r[c][0] for c in n) + 2.0 * r["C2H2"][0] + pop.nc[0] * (
            r["explosions"][0] + r["cr_beyond"][0] + r["hot_beyond"][0]) + r["Cp_atoms"][0]
        assert r["carbon"][0] == pytest.approx(expect, rel=1e-12)


def test_v400_bare_skeletons_attach_by_carbon_framework():
    """PAHdb v4.00's N_H = 0 entries share their parent's carbon graph: coronene, circumcoronene and C96H24 carry theirs,
    and ``bare_species`` takes it (at the charge, else the nearest computed)."""
    from pycalima import _paths
    from pycalima._datasets import DatasetUnavailable

    try:
        lib = population.library_v400(cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")
    except DatasetUnavailable:
        pytest.skip("PAHdb v4.00 not installed")
    by = {m.name: m for m in lib}
    for name in ("C24H12 (18)", "C54H18 (37)", "C96H24 (108)"):
        m = by[name]
        assert m.bare and 0 in m.bare and all(sp.nh == 0 and sp.nc == m.nc for sp in m.bare.values())
        assert population.bare_species(m, 0) is m.bare[0]
        assert population.bare_species(m, 9) is m.bare[max(m.bare)]


def test_hot_gas_electrons_ionise_and_strip_only_where_the_gas_is_hot():
    """``Params.hot_gas``: thermal electrons' passages (``hot_passages``) raise the charge of a PAH in 1e6 K gas and strip it
    where no H re-hydrogenates it, and do nothing measurable at 100 K (no electron reaches 1 eV). The gas's ions
    (``hot_ion_passages``) heat it too, knock out C atoms (one C each in ``destruction_rates``) and H atoms (in the
    chain's H loss), and nothing without ions."""
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.nc <= 24)
    hot = lambda T, ions=(("H+", 1.0),): Environment("hot", 1.0, 1e-4, 1.0, T, None, optical_isrf=0.0,   # noqa: E731
                                                     ions=ions)
    on = population.Population([mol], WINDOWS, params=Params(hot_gas=True), cache_dir=_cache_dir())
    off = population.Population([mol], WINDOWS, params=Params(hot_gas=False), cache_dir=_cache_dir())
    zs = np.array(on.zs, dtype=float)
    assert on.charge_matrix(hot(1e6))[0] @ zs > off.charge_matrix(hot(1e6))[0] @ zs + 0.5
    assert on.destruction_rates(hot(1e6))["events"][0] > off.destruction_rates(hot(1e6))["events"][0]
    k_node, beyond, power = population.hot_passages(on.library[0], 0, on.p, 100.0)[:3]
    assert k_node[1:].sum() < 1e-30 and power < 1e-28
    d, bare = on.destruction_rates(hot(1e6)), on.destruction_rates(hot(1e6, ()))
    assert d["knockout"][0] > 0.0 and bare["knockout"][0] == 0.0 and off.destruction_rates(hot(1e6))["knockout"][0] == 0.0
    with_ions, without = on._hot_rates(hot(1e6)), on._hot_rates(hot(1e6, ()))
    assert np.all(with_ions["power"] >= without["power"]) and with_ions["power"].sum() > without["power"].sum()
    assert with_ions["knockout_h"].max() > 0.0 and not without["knockout_h"].any()
    dlh = on._deposit_losses(hot(1e6))[0]
    assert np.all(dlh >= on._deposit_losses(hot(1e6, ()), f=on.charge_matrix(hot(1e6)))[0] - 1e-30)
    *hi, ko = population.hot_ion_passages(on.library[0], 0, 1e6, "He+")
    kn, b, pw = hi[:3]
    assert kn[1:].sum() == 0.0 and pw > 0.0 and set(ko) == {"C", "H"}
    # the collisional cooling (pahchem audit M2): what the passages take from the gas, none without hot gas
    x = np.ones(1)
    assert on.gas_rates(hot(1e6), x)["lambda_coll"] > 0.0 and off.gas_rates(hot(1e6), x)["lambda_coll"] == 0.0


def test_hot_gas_bounds_the_capture_of_fast_electrons_and_lets_ions_ionise_cations():
    """``capture_stop_factors``: a captured electron must lose its energy in the molecule (WD01 Sect. 3.1), so in hot gas
    the capture falls with T (nothing changes at 1e3-1e4 K) and the electrons captured are slower than those arriving.
    ``ion_up_rate``: with ``Params.hot_gas`` the ions take electrons from cations, by ``chemistry.ion_cation_transfer``
    with the endothermic deficit above the atom's IP (He+ 24.6 eV, H+ 13.6 eV), and none without it."""
    from pycalima.pahchem import chemistry
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.name == "C54H18 (37)")
    p = Params(hot_gas=True)
    for z in mol.charges[1:3]:                                     # the states that capture
        ps = population.capture_stopping(mol, z)
        assert ps.max() <= 1.0 and ps[-1] < 1e-6
        f = [population.capture_stop_factors(mol, z, T, p, ps) for T in (1e3, 1e4, 1e5, 1e6, 1e7)]
        assert f[0][0] == pytest.approx(1.0, rel=1e-12) and f[1][0] == pytest.approx(1.0, rel=1e-6)
        assert f[2][0] > f[3][0] > f[4][0] > 0.0 and f[3][1] < 1.0
    hot = lambda ion: Environment("hot", 1.0, 1e-4, 1.0, 1e6, None, optical_isrf=0.0, ions=((ion, 1.0),))   # noqa: E731
    for z in mol.charges[1:-1]:
        thr = population.state_threshold(mol, z)
        for ion, ip in (("H+", 13.598), ("He+", 24.587)):
            if z < 1:                                               # the ion-neutral reaction, exothermic only
                assert (population.ion_up_rate(mol, z, hot(ion), p) > 0.0) == (thr < ip)
                continue
            k = chemistry.ion_cation_transfer(mol.nc, mol.nh, z, ion, 1e6, deficit_ev=max(thr - ip, 0.0))
            assert population.ion_up_rate(mol, z, hot(ion), p) == pytest.approx(k, rel=1e-12) and k > 0.0
            assert population.ion_up_rate(mol, z, hot(ion), Params()) == 0.0


def test_endothermic_ion_transfer_follows_the_threshold_law():
    """``chemistry.ion_cation_transfer``'s ``deficit_ev``: a deficit the Coulomb barrier's energy covers changes nothing
    (the ion leaves neutral, so that energy comes back); above it the rate falls with the deficit, by at most
    (1 + y) e^-y with y = (deficit - barrier) / kT, and less so in hotter gas. ``transfer_cooling`` takes each deficit
    from the gas: zero for exothermic transfers and without hot gas."""
    from pycalima.pahchem import chemistry
    from pycalima.pahchem.baseline import Params

    nc, nh, z = 54, 18, 3
    theta = chemistry.ds87_barrier_ev(nc, z)
    for T in (1e5, 1e6):
        k0 = chemistry.ion_cation_transfer(nc, nh, z, "H+", T)
        assert chemistry.ion_cation_transfer(nc, nh, z, "H+", T, deficit_ev=0.9 * theta) == k0
        d = theta + np.array([0.5, 2.0, 5.0, 10.0])
        k = np.array([chemistry.ion_cation_transfer(nc, nh, z, "H+", T, deficit_ev=x) for x in d])
        y = (d - theta) / (chemistry.KB_EV * T)
        assert np.all(np.diff(k) < 0.0) and np.all(k < k0)
        eps = np.array([chemistry.capture_efficiency_mean(nc, nh, z, "H+", T, deficit_ev=x) for x in d])
        eps0 = chemistry.capture_efficiency_mean(nc, nh, z, "H+", T)
        np.testing.assert_allclose(k / k0, (1.0 + y) * np.exp(-y) * eps / eps0, rtol=1e-12)
        assert np.all(eps <= eps0)                                  # the faster ions that remain capture less
    ratio = [chemistry.ion_cation_transfer(nc, nh, z, "H+", T, deficit_ev=theta + 5.0) / chemistry.ion_cation_transfer(
        nc, nh, z, "H+", T) for T in (1e5, 1e6, 1e7)]
    assert ratio[0] < ratio[1] < ratio[2] < 1.0

    mol = next(m for m in _library() if m.name == "C54H18 (37)")
    hot = Environment("hot", 1.0, 1e-4, 1.0, 1e6, None, optical_isrf=0.0, ions=(("H+", 1.0),))
    for q in mol.charges:
        d = population.transfer_deficit(mol, q, "H+") if q >= 1 else 0.0
        cool = population.transfer_cooling(mol, q, hot, Params(hot_gas=True))
        assert cool == (pytest.approx(d * population.ion_up_rate(mol, q, hot, Params(hot_gas=True)), rel=1e-12)
                        if d > 0.0 else 0.0)
        assert population.transfer_cooling(mol, q, hot, Params()) == 0.0


def test_collisions_take_the_photons_cross_section_and_key_on_it():
    """pahchem audit m6: the cosmic-ray, escape-table and hot-electron collisions and the capture's stopping use the
    molecule's photon cross section (``Params.uv_cross_section``) below ``impact.join_ev``, and their cache keys hold it."""
    from pycalima.pahchem import impact, photo
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _all_anions() if m.name == "C54H18 (37)")
    ld, oc = Params(uv_cross_section="li_draine"), Params()
    for key in (lambda p: population._cr_key(mol, 0, p, "L"), lambda p: population._escape_key(mol, 0, p),
                lambda p: population._hot_key(mol, 0, p, 1e6, None)):
        assert key(ld) != key(oc)
    w = impact.w_grid()
    lo = w < impact.join_ev(oc.uv_cross_section)
    np.testing.assert_array_equal(impact.oscillator_strength(mol.nc, mol.nh, 1, w, oc.uv_cross_section)[lo],
                                  impact.F_PER_CM2_EV * photo.sigma_uv(mol.nc, 1, w[lo], oc.uv_cross_section))
    assert not np.allclose(population.capture_stopping(mol, 1, ld), population.capture_stopping(mol, 1, oc))


def test_an_anion_absorbs_at_least_what_it_photodetaches():
    """``absorption_sigma`` (pahchem audit m8): WD01's photodetachment is part of the anion's absorption, which is raised
    to it where it lies below, so its prompt share needs no clip (C24H12-, EA 0.48 eV, was clipped with the Octopus
    library); the other charges, and detachment models that do not use it, keep ``photo.sigma_uv``. Only the anion's
    basis inputs carry the EA."""
    from pycalima.models.dust_charge.shared_physics import photodetachment_cross_section_vec as det
    from pycalima.pahchem import photo
    from pycalima.pahchem.baseline import Params

    E = population.E_PH
    sigma = photo.sigma_uv(24, -1, E, "octopus_library")
    assert np.any(det(E, 0.48, -1) > sigma)
    np.testing.assert_array_equal(population.absorption_sigma(24, -1, E, "octopus_library", 1.0, 0.48),
                                  np.maximum(sigma, det(E, 0.48, -1)))
    mol = next(m for m in _all_anions() if m.name == "C54H18 (37)")
    p = Params()
    lo = E <= 13.6
    prompt = det(E, mol.ionisation_ev[-1], -1)
    assert np.all((population._yield(mol, -1, p) * population.state_sigma(mol, -1, p))[lo] >= prompt[lo] * (1.0 - 1e-12))
    for z, q in ((0, p), (-1, Params(detachment="jochims"))):
        assert population._detach_ea(mol, z, q) is None
        np.testing.assert_array_equal(population.state_sigma(mol, z, q), photo.sigma_uv(mol.nc, z, E, q.uv_cross_section))
    inp = {z: population._basis_inputs(mol, z, ("draine",), 10.0, 4.0e5, p) for z in (-1, 0)}
    assert inp[-1]["detach_ea"] == mol.ionisation_ev[-1] and "detach_ea" not in inp[0]


def test_ions_take_electrons_from_cations_at_the_c60_capture_and_leave_the_exothermicity_as_heat():
    """``chemistry.capture_efficiency``: the Rapp-Francis fit to Moretto-Capelle+04's H+, H2+ and H3+ + C60 capture holds
    their figure (to the reading's ~20 %) where it is fitted, and falls with speed; ``capture_efficiency_mean`` lies
    between its values at the ends of the energies averaged. ``Population._ion_heat`` (``Params.hot_gas``): each
    exothermic transfer onto a cation leaves IP(X) - IP(PAH^z) in the product, split between two heat nodes keeping its
    mean; without hot gas only the transfers onto the neutral do (at every T, since clean-up topic 4 D-1)."""
    from pycalima._paths import get_external_data_path
    from pycalima.pahchem import chemistry
    from pycalima.pahchem.baseline import Params

    with open(get_external_data_path("pahchem", "moretto2004_fig2_capture.csv")) as f:
        rows = [line.strip().split(",") for line in f if not line.startswith("#")][1:]
    e, sig = (np.array([float(r[i]) for r in rows]) for i in (1, 2))
    fit = e <= chemistry.CAPTURE_FIT_MAX_KEV_AMU
    ratio = chemistry.capture_efficiency(e[fit]) * chemistry.C60_GEOMETRIC_CM2 / (sig[fit] * 1e-16)
    assert np.all(np.abs(np.log(ratio)) < np.log(1.25))
    assert np.all(np.diff(chemistry.capture_efficiency(np.geomspace(1e-4, 50.0, 30))) < 0.0)
    for T in (1e5, 1e6, 1e7):
        eps = chemistry.capture_efficiency_mean(54, 18, 3, "He+", T)
        kt_amu = chemistry.KB_EV * T / (chemistry._reduced_mass_g("He+", 54, 18) / chemistry.AMU_G) * 1e-3
        assert chemistry.capture_efficiency(50.0 * kt_amu) < eps < chemistry.capture_efficiency(1e-4 * kt_amu)
    with pytest.raises(ValueError):
        chemistry.ion_cation_transfer(54, 18, 0, "H+", 1e6)

    mol = next(m for m in _library() if m.name == "C54H18 (37)")
    env = Environment("hot", 1.0, 1e-4, 1.0, 1e6, None, optical_isrf=0.0, ions=(("H+", 1.0), ("He+", 0.1)))
    pop = population.Population([mol], WINDOWS, params=Params(hot_gas=True), cache_dir=_cache_dir())
    heat = pop._ion_heat(env)
    cold = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    assert heat and set(cold._ion_heat(env)) == {(0, -cold.zmin)}                     # the neutral's only
    assert all(heat[k] == v for k, v in cold._ion_heat(env).items())
    mol = pop.library[0]                                            # its cold-limit ladder
    for z in mol.charges:
        rows = heat.get((0, z - pop.zmin), [])
        k, de = [], []
        for ion, n in env.ions:
            d = chemistry.IONS[ion][1] - population.state_threshold(mol, z)
            if z >= 1 and d > 0.0:
                k.append(n * chemistry.ion_cation_transfer(mol.nc, mol.nh, z, ion, 1e6))
                de.append(d)
            elif z == 0 and d > 0.0:
                k.append(n * chemistry.ion_neutral_rate(mol.nc, mol.nh, ion))
                de.append(d)
        assert bool(rows) == bool(k)
        if k:
            nodes = np.array([population.HEAT_NODES_EV[j] for j, _ in rows])
            rates = np.array([r for _, r in rows])
            assert rates @ nodes == pytest.approx(np.dot(k, de), rel=1e-12)
            assert rates.sum() <= sum(k) * (1.0 + 1e-12)


def test_a_capture_deposits_the_threshold_and_the_electron_s_kinetic_energy():
    """``_deposit_flows``' "rec" flows (pahchem audit M2): a capture into z deposits IP(z) plus the captured electron's mean
    kinetic energy (``_capture_energy``), split between the two REC_KE_NODES_EV about it keeping its mean, at the capture
    rate f(z+1) alpha(z+1) n_e; the energy the bases emit (the IP alone, at k_up) is replaced once, on node 0."""
    mol = next(m for m in _library() if m.nc <= 24)
    pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    env = Environment("t", 2e4, 5e4, 30.0, 1e4, 40000)
    f = pop.charge_matrix(env)
    cap = pop._capture_rates(env.temperature_k) * env.n_e
    ke = pop._capture_energy(env.temperature_k)
    acc = {}
    for _, z, which, idx, rate, baked in pop._deposit_flows(env, f):
        if which == "rec":
            a = acc.setdefault(z, [0.0, 0.0, 0.0])
            a[0] += rate
            a[1] += rate * population.REC_KE_NODES_EV[idx]
            a[2] += baked
    assert acc
    for z, (rate, energy, baked) in acc.items():
        i = z - pop.zmin
        assert rate == pytest.approx(f[0, i + 1] * cap[0, i + 1], rel=1e-12)
        assert energy == pytest.approx(rate * ke[0, i + 1], rel=1e-12) and 0.5 < ke[0, i + 1] < 4.0
        assert baked > 0.0
        inp = population._response_inputs(pop.library[0], z, pop.de_cm, pop.e_max_cm, pop.p, "rec")
        np.testing.assert_allclose(inp[6], population.state_threshold(pop.library[0], z) + population.REC_KE_NODES_EV)


def test_past_an_emission_limited_top_a_molecule_emits_rather_than_exploding():
    """``Population._routed`` (pahchem audit A2): with ``Params.fission``, a molecule whose top is the field-emission
    limit of ``Params.disruption``, below floor(0.2 N_C) (N_C >= 100 at the seam law, ~115 at Holm+11's), returns to the
    top from a step past it, with an H less while it has one, one C less (a C+ emitted, the grains' channel) once bare;
    a small one, whose top is the cold limit, explodes; without fission every one does. The C+ leaves through
    ``destruction_rates``' "Cp" and "Cp_atoms" (one C per charge past the top), not "explosions"."""
    from pycalima.models.dust_charge import disruption
    from pycalima.pahchem import impact
    from pycalima.pahchem.baseline import Params

    lib = _library()
    small, big = next(m for m in lib if m.nc <= 24), next(m for m in lib if m.nc >= 130)
    for law in (disruption.PAH, disruption.HOLM11):
        pop = population.Population([small, big], WINDOWS, params=Params(disruption=law), cache_dir=_cache_dir())
        for m in pop.library:
            assert max(m.charges) == impact.coulomb_limit(m.nc, law)
        assert pop._routed().tolist() == [False, True]
        assert [impact.coulomb_channel(m.nc, law) for m in pop.library] == ["th", "em"]
    assert impact.coulomb_limit(big.nc, disruption.PAH) < impact.coulomb_limit(big.nc, disruption.HOLM11)
    assert not population.Population([small, big], WINDOWS, params=Params(fission=False), cache_dir=_cache_dir())._routed().any()
    pop = population.Population([small, big], WINDOWS, cache_dir=_cache_dir())
    env = Environment("hii", 1e6, 1.0, 1e2, 1e4, 40000, field_e_max_ev=100.0)
    r, boom = pop.destruction_rates(env), pop.chain_overflow(env, destruction=True)
    assert boom[1] > 0.0 and r["explosions"][1] == 0.0 and r["Cp"][1] == pytest.approx(boom[1], rel=1e-12)
    assert r["Cp_atoms"][1] >= r["Cp"][1] and r["Cp"][0] == 0.0 and r["Cp_atoms"][0] == 0.0
    assert r["explosions"][0] == pytest.approx(boom[0], rel=1e-12)


def test_the_cosmic_ray_induced_field_charges_pahs_more_as_zeta_rises():
    """A dark cloud lit only by the cosmic-ray-induced UV (``cr_uv.environment``, the "cr_uv" field shape): the charge
    chain runs on it, and <Z> rises with zeta_H (more photodetachment and photoionisation against the same captures)."""
    from pycalima.pahchem import cr_uv
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.nc <= 24)
    pop = population.Population([mol], WINDOWS, params=Params(fission=False), cache_dir=_cache_dir())
    zs = np.array(pop.zs, dtype=float)
    z = [pop.charge_matrix(cr_uv.environment("dark", zeta, 1.0, 1e-3, 10.0))[0] @ zs for zeta in (1e-17, 1e-15)]
    assert z[1] > z[0]


def test_photons_below_5ev_detach_anions_and_leave_the_higher_thresholds_alone():
    """The 1-5 eV grid: a field cut at 5 eV gives the rates of the old 5-13.6 eV grid; the photons below 5 eV only
    reach the anion's detachment (EA ~1.5 eV), not the neutral's or the cation's thresholds, and every state absorbs
    more (the cations in the visible). The Draine shape carries the old stars per unit G0."""
    from pycalima.pahchem import fields, photo

    mol = next(m for m in _library() if m.name == "C54H18 (37)")
    pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    full, cut = ("kurucz", 40000), ("kurucz", 40000, 13.6, 5.0)
    uncut = fields.kurucz(40000, 1.0)
    for z in mol.charges[:-1]:
        b_full, b_cut = pop.basis(mol, z, full), pop.basis(mol, z, cut)
        y_fuv = population._yield(mol, z, pop.p, energy_ev=E_PH)
        assert b_cut.k_up == pytest.approx(
            photo.ionisation_rate(uncut, photo.sigma_uv(mol.nc, z, E_PH), y_fuv, E_PH), rel=1e-6)
        if mol.ionisation_ev[z] < 5.0:
            assert b_full.k_up > 1.05 * b_cut.k_up
        else:
            assert b_full.k_up == pytest.approx(b_cut.k_up, rel=1e-9)
        assert b_full.absorbed > b_cut.absorbed
    lo = Environment("lo", 1.7, 50.0, 8e-3, 80.0, None)
    hi = Environment("hi", 170.0, 50.0, 8e-3, 80.0, None)
    assert population.field_shape(Environment("old", 1.7, 50.0, 8e-3, 80.0, None, field_e_min_ev=5.0)) == ("draine",)
    E = np.linspace(1.0, 4.9, 20)
    for env in (lo, hi):
        f = population._unit_field(population.field_shape(env))
        assert env.g0 * f.flux_at(E) == pytest.approx(fields.old_stars_flux(E), rel=1e-4)


def test_recombination_cooling_takes_kt_per_capture_and_grows_with_temperature():
    """Each captured electron takes kT Lambda~/J~ (DS87): ~1 kT on cations (focused), 1.5-2 kT on neutrals. The
    cooling is the charge balance's capture flux times that energy, and at fixed gamma it rises against the
    photoelectric heating with T (BT94: it matters above ~3e3 K)."""
    from pycalima.pahchem import chemistry

    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)        # neutral capture needs the anion
    pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    for T in (100.0, 8000.0):
        e = pop._capture_energy(T)[0] / (chemistry.KB_EV * T)
        assert 1.0 <= e[1 - pop.zmin] < 1.3 and 1.45 < e[0 - pop.zmin] < 2.0
    ratio = []
    for T, ne in ((300.0, 3.0), (8000.0, 3.0 * np.sqrt(8000.0 / 300.0))):          # same gamma = G0 T^0.5 / n_e
        env = Environment("x", 1e4, 0.0, ne, T, None)
        lam, lz = pop.recombination_cooling(env)
        f = pop.charge_matrix(env)[0]
        flux = ne * f * pop._capture_rates(T)[0] * pop._capture_energy(T)[0] * chemistry.EV_ERG
        assert lam[0] == pytest.approx(flux.sum()) and np.allclose(lz[0], flux)
        ratio.append(lam[0] / pop.photoelectric_heating(env)[0][0])
    assert ratio[1] > 3.0 * ratio[0]


def test_ion_collision_rates_match_their_lab_anchors():
    """Mutual neutralisation is 0.58 x DS87 (the Shuman+14 law for C50H18- + C+ at 300 K, 7.9e-8); the ion-neutral
    rate is 0.9 x Langevin (anthracene + C+ measured 3 +- 1.5e-9 at 293 K, Canosa+95)."""
    from pycalima.pahchem import chemistry

    mu = 12.011 * (50 * 12.011 + 18 * 1.008) / (12.011 + 50 * 12.011 + 18 * 1.008)
    assert chemistry.mutual_neutralisation(50, 18, -1, "C+", 300.0) == pytest.approx(2.7e-7 * mu**-0.5, rel=0.02)
    assert 1.5e-9 < chemistry.ion_neutral_rate(14, 10, "C+") < 4.5e-9
    assert chemistry.mutual_neutralisation(50, 18, -1, "H+", 100.0) > chemistry.mutual_neutralisation(50, 18, -1, "H+", 300.0)


def test_ions_neutralise_anions_and_charge_neutrals_above_their_threshold():
    """C+ in cold neutral gas removes PAH anions (mutual neutralisation competes with photodetachment) and adds
    cations by charge transfer; an ion whose atom's IP is below the molecule's does nothing unless adducts are on;
    the scalar and vectorised chains agree with ions."""
    from dataclasses import replace

    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)
    pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    bare = Environment("cnm", 1.7, 30.0, 0.04, 100.0, None)
    cplus = replace(bare, ions=(("C+", 0.04),))
    f0, f1 = pop.charge_matrix(bare)[0], pop.charge_matrix(cplus)[0]
    i_m, i_p = -1 - pop.zmin, 1 - pop.zmin
    assert f1[i_m] < f0[i_m] and f1[i_p] > f0[i_p]
    own = pop.library[0]                                                    # its ladder, to the cold limit
    scalar = population.charge_fractions(own, cplus)
    assert np.allclose([scalar[z] for z in own.charges], f1[[z - pop.zmin for z in own.charges]], rtol=1e-6, atol=1e-300)
    low = ("Na+", 0.04)                                                     # IP(Na) 5.14 eV < any PAH IP
    assert population.ion_up_rate(mol, 0, replace(bare, ions=(low,))) == 0.0
    assert population.ion_up_rate(mol, 0, replace(bare, ions=(low,)), Params(metal_adducts=True)) > 0.0


def test_gas_rates_conserve_charge_in_steady_state():
    """Without ions the PAHs make as many electrons as they capture; with ions the net electron source equals minus
    the ion-driven up-flux (the PAHs pass the ions' charge to electrons), and alpha(X) is the abundance-weighted
    flux of each ion."""
    from dataclasses import replace

    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)
    pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    bare = Environment("cnm", 1.7, 30.0, 0.04, 100.0, None)
    x = np.array([3e-7])
    r0 = pop.gas_rates(bare, x)
    made = float(x @ (r0["f"] * bare.g0 * pop._stack(population.field_shape(bare))).sum(axis=1))
    assert abs(r0["electron_source"] - r0["proton_source"]) < 1e-9 * made and r0["alpha_mn"] == {}
    env = replace(bare, ions=(("C+", 0.04), ("H+", 1e-3)))
    r = pop.gas_rates(env, x)
    ion_flux = sum(r["alpha_mn"][i] * n + r["alpha_ct"][i] * n for i, n in env.ions)
    assert r["electron_source"] - r["proton_source"] == pytest.approx(-ion_flux, rel=1e-6)
    assert r["alpha_mn"]["C+"] > 0 and r["carbon_accretion"] == pytest.approx(0.4 * r["alpha_ct"]["C+"])
    assert r["gamma_pe"] > 0 and r["lambda_rec"] > 0


def test_double_ionisation_raises_the_charge_and_conserves_electrons():
    """Below the double threshold (fields cut at 13.6 eV) "knockout" changes nothing; in a 30 eV field it raises <Z>,
    and the electrons made (two per double step) still equal those captured."""
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)
    one = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    two = population.Population([mol], WINDOWS, params=Params(double_ionisation="knockout"), cache_dir=_cache_dir())
    cut = Environment("pdr", 1e4, 1e2, 10.0, 1e3, 40000)
    assert np.allclose(two.charge_matrix(cut), one.charge_matrix(cut), rtol=1e-12, atol=1e-300)
    euv = Environment("hii", 1e4, 1e-3, 1.0, 1e4, 40000, field_e_max_ev=30.0)
    zs = np.array(one.zs, dtype=float)
    assert (two.charge_matrix(euv) @ zs)[0] > (one.charge_matrix(euv) @ zs)[0]
    x = np.array([3e-7])
    r = two.gas_rates(euv, x)
    k2 = euv.g0 * two._double_stack(population.field_shape(euv))
    assert k2.max() > 0.0
    made = float(x @ (r["f"] * (euv.g0 * two._stack(population.field_shape(euv)) + k2)).sum(axis=1))
    assert abs(r["electron_source"] - r["proton_source"]) < 1e-9 * made                 # protons carry charge off too


def test_kshell_auger_raises_the_charge_in_x_rays_and_conserves_electrons():
    """Fields that do not reach the C K edge are unchanged; in a power law to 2 keV the Auger decays raise <Z> over one
    electron per C 1s absorption ("single"), and the electrons made still equal those captured."""
    from dataclasses import replace

    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)
    auger = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    single = population.Population([mol], WINDOWS, params=Params(kshell="single"), cache_dir=_cache_dir())
    euv = Environment("hii", 1e4, 1e-3, 1.0, 1e4, 40000, field_e_max_ev=100.0)
    assert auger._kshell_stack(population.field_shape(euv)) is None
    assert np.array_equal(auger.charge_matrix(euv), single.charge_matrix(euv))
    xray = Environment("xdr", 1e4, 1e-3, 100.0, 1e4, None, field_e_max_ev=2000.0, field_powerlaw=1.0)     # psi = 1e4
    zs = np.array(auger.zs, dtype=float)
    assert (auger.charge_matrix(xray) @ zs)[0] > (single.charge_matrix(xray) @ zs)[0]
    hot = replace(xray, n_e=1.0)          # psi = 1e6, at the cold limit: the +2 and +3 steps past it are explosions
    assert auger.chain_overflow(hot)[0] > single.chain_overflow(hot)[0]
    x = np.array([3e-7])
    r = auger.gas_rates(xray, x)
    k_up = xray.g0 * auger._stack(population.field_shape(xray))
    assert abs(r["electron_source"]) < 1e-9 * float(x @ (r["f"] * k_up).sum(axis=1))
    assert r["gamma_pe"] > single.gas_rates(xray, x)["gamma_pe"]          # the ~250 eV Auger electrons heat


def test_a_summed_field_is_its_parts_with_nothing_between_them():
    """``Environment.field_sum``: the unit field of ("sum", ...) is the weighted sum of its parts' unit fields, with no
    flux between them (an AGN's far UV cut at 13.6 eV and its X-rays above a column's cut leave the EUV out); G0 is the
    far-UV part's and the X-rays carry w times it as energy flux. ``Environment.field`` gives the same field."""
    from pycalima.pahchem import fields

    uv, xr = ("powerlaw", 0.5, 13.6, 1.0), ("powerlaw", 0.9, 1e4, 1400.0)
    env = Environment("agn", 1e4, 1e4, 10.0, 300.0, None, field_sum=((uv, 1.0), (xr, 0.3)))
    f = population.env_field(env)
    assert f.g0() == pytest.approx(1e4, rel=1e-9)
    E, F = f.energy_ev, f.photon_flux
    hi = E > 1e3
    assert np.trapezoid(E[hi] * F[hi], E[hi]) * fields.EV_ERG / fields.HABING_FLUX == pytest.approx(0.3e4, rel=1e-6)
    assert not f.flux_at(np.geomspace(14.0, 1390.0, 50)).any()
    parts = population._unit_field(uv).flux_at(E) + 0.3 * population._unit_field(xr).flux_at(E)
    assert F == pytest.approx(1e4 * parts, rel=1e-12)
    assert env.field().photon_flux == pytest.approx(F, rel=1e-12)


#: summed fields of band-cut power laws that abut where E_PH's cells either side differ: at 15.2 eV (0.32 / 0.02 eV)
#: and 24.59 eV (0.16 / 0.40 eV) with slopes -3, 1 and 12; and at 13.6 eV (0.025 eV / 1e-6 eV)
ABUTTING_SUMS = (((("powerlaw", -3.0, 15.2, 13.6), 1.0), (("powerlaw", 1.0, 24.59, 15.2), 0.7),
                  (("powerlaw", 12.0, 54.42, 24.59), 0.3)),
                 ((("powerlaw", 1.0, 13.6, 11.2), 1.0), (("powerlaw", 12.0, 15.2, 13.6), 2.0)))


@pytest.mark.parametrize("parts", ABUTTING_SUMS)
def test_a_summed_field_of_abutting_bands_has_the_rates_of_its_parts(parts):
    """A summed field's single-photon rates are the sums of its parts' (w x each part's) to round-off: its photons,
    the absorbed power, the ionisation rate and the photoelectrons' power, the heating spectrum and the deposits; and so
    at any G0 (``env_field``) and through ``scaled``. Each part counts its own half cell at an edge it shares
    (``fields.RadiationField.parts``).

    From PR #41 until 2026-11-29 the summed field held the mean of the two sides at a shared node, under the node's
    whole weight: -1.8 % of the photons of two nu^-1 groups that meet at 15.2 eV. That field (the summed spectrum
    without its parts) is kept here to show that the test sees the difference."""
    from pycalima.pahchem import fields, photo

    E = population.E_PH
    summed = population._unit_field(("sum", parts))
    units = [(population._unit_field(s), w) for s, w in parts]
    spectrum_only = fields.RadiationField(summed.energy_ev, summed.photon_flux)
    ip = 7.1
    sigma, y = photo.sigma_li_draine(24, 0, E), photo.yield_jochims1996(E, ip)
    e_dep = population.deposit_grid(summed, sigma, y)

    def rates(f):
        """Photons, absorbed power, ionisation rate, photoelectric power, heating spectrum and deposits of ``f``."""
        return [f.photon_rate(np.ones(E.size), E), f.photon_rate(sigma * E, E), photo.ionisation_rate(f, sigma, y, E),
                photo.photoelectron_power(f, sigma, y, E, ip), photo.heating_spectrum(f, sigma, y, E),
                population.deposit_spectrum(f, sigma, y, ip, True, photo.photoelectron_energy(population.E_PH, ip)[0], e_dep=e_dep)]

    def check(got, want, k=1.0):
        for g, v in zip(got, want, strict=True):       # the spectra's round-off on the scale of each
            assert g == pytest.approx(k * v, rel=1e-12, abs=1e-14 * k * np.abs(v).max())

    per_part = [rates(f) for f, _ in units]
    total = [sum(w * r[i] for (_, w), r in zip(units, per_part, strict=True)) for i in range(len(per_part[0]))]
    assert all(np.any(np.asarray(v) > 0.0) for v in total)
    check(rates(summed), total)
    env = Environment("sum", 30.0, 1.0, 1.0, 100.0, None, optical_isrf=0.0, field_sum=parts)
    check(rates(population.env_field(env)), total, 30.0)
    check(rates(env.field()), total, 30.0)
    check(rates(summed.scaled(5.0)), total, 5.0 / summed.intensity())
    assert abs(rates(spectrum_only)[0] / total[0] - 1.0) > 1e-3          # the photons before the fix


@pytest.mark.parametrize("parts", ABUTTING_SUMS)
def test_a_summed_fields_photoionisation_deposits_are_its_parts(parts):
    """``ionisation_deposits`` (the joint chain's ``_photo_deposits``, on E_PH's trapezoid weights) of a summed field is
    the sum of its parts': for every charge step, the rate and the internal energy it deposits, also at a shifted
    threshold."""
    from pycalima.pahchem.baseline import Params

    mol, = _v400_parents(("C24H12 (18)",))
    p = Params()

    def deposits(shape, shift):
        out = {}
        for z in mol.charges[:-1]:
            for dz, k, e_int, w in population.ionisation_deposits(mol, z, p, shape, shift, shift):
                out[(z, dz)] = out.get((z, dz), 0.0) + k * np.array([1.0, float(w @ e_int)])
        return out

    for shift in (0.0, 0.4):
        got = deposits(("sum", parts), shift)
        want = {}
        for s, w in parts:
            for key, v in deposits(s, shift).items():
                want[key] = want.get(key, 0.0) + w * v
        assert got.keys() == want.keys() and got
        for key, v in want.items():
            assert got[key] == pytest.approx(v, rel=1e-12), key


def test_a_summed_field_of_parts_apart_is_unchanged_by_its_parts():
    """Where no two parts abut (an AGN's far UV to 13.6 eV and its X-rays above 1.4 keV), the summed field's own
    spectrum already counts its photons as its parts do: its rates on E_PH and on the C 1s grid are the same with and
    without the parts (``fields.RadiationField.parts``, 2026-11-29), to round-off."""
    from pycalima.pahchem import fields

    uv, xr = ("powerlaw", 0.5, 13.6, 1.0), ("powerlaw", 0.9, 1e4, 1400.0)
    summed = population._unit_field(("sum", ((uv, 1.0), (xr, 0.3))))
    spectrum_only = fields.RadiationField(summed.energy_ev, summed.photon_flux)
    for E in (population.E_PH, population.K_GRID):
        assert summed.flux_on(E) == pytest.approx(spectrum_only.flux_on(E), rel=1e-13, abs=0.0)
    assert summed.g0() == pytest.approx(spectrum_only.g0(), rel=1e-13)


def test_kshell_steps_keep_every_charge_live_so_x_rays_explode_only_past_the_ladder_top():
    """In a field that reaches the C K edge every charge is live: the Auger steps (+2, +3) reach past the states the
    valence photons reach. Before 2026-11-19 an X-ray-only field's live ladder stopped at +1, and every C 1s absorption
    landed past it as a Coulomb explosion; with n_e = 10 cm^-3 the molecule stays near neutral, far below its cold
    limit, and explodes at a small fraction of its C 1s absorption rate."""
    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)
    pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    xray = Environment("xr", 1e3, 1e4, 10.0, 300.0, None, field_powerlaw=0.9, field_e_min_ev=1400.0, field_e_max_ev=1e4)
    shape = population.field_shape(xray)
    own = pop.library[0]
    assert pop._kshell_on(shape) and pop._live_charges(own, shape) == own.charges
    f = pop.charge_matrix(xray)
    k_c1s = xray.g0 * float((pop._kshell_stack(shape)["k"].sum(axis=0) * f).sum())
    assert k_c1s > 0.0 and pop.chain_overflow(xray)[0] < 1e-3 * k_c1s


def test_dissociative_recombination_strips_in_x_rays_and_leaves_plain_chains_alone(monkeypatch):
    """X-rays only: no photon deposits (the loss tables are 0 and stay 0), so captures and Auger decays are the H loss,
    and dissociative recombination lowers f(N_H0). A plain chain (no C 1s, no ions, no ionisation heating) keeps its
    band fluxes but for the captured electrons' kinetic energy (pahchem audit M2), ~kT on an IP of ~6 eV: without it the
    captures run at the rate and energy the bases emit them at. The losses' kernel (``_loss_kernel``) is the flows'
    responses summed one by one, at any charge fractions."""
    from dataclasses import replace

    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)
    on = population.Population([mol], WINDOWS)
    off = population.Population([mol], WINDOWS, params=Params(recombination_dissociation=False))
    xray = Environment("xdr", 1e4, 1e4, 1e-2, 1e3, None, field_e_min_ev=300.0, field_e_max_ev=1e4, field_powerlaw=1.0)
    tab = on._ladders(population.field_shape(xray))[0]
    assert not tab.any() and not on._interp_g0(tab, xray.g0).any()
    assert on.hydrogenation_fractions(xray)[0][0, 0] < off.hydrogenation_fractions(xray)[0][0, 0]
    for f in (on.charge_matrix(xray), np.random.default_rng(1).random((1, len(on.zs)))):
        ref = np.zeros((4, 1, len(on.zs), population.N_EMITTING))
        for s, z, which, idx, rate, _ in on._deposit_flows(xray, f):
            for k, (_, *p) in enumerate(on._response(on.library[s], z, which)[1][idx]):
                ref[:, s, z - on.zmin, k] += rate * np.asarray(p)
        assert ref.any() and np.allclose(np.array(on._deposit_losses(xray, f, by_state=True)), ref, rtol=1e-12, atol=0.0)
    pdr = Environment("pdr", 1e3, 1e4, 1.0, 500.0, 40000)
    chain = population.Population([mol], WINDOWS, params=Params(ionisation_heating=False, fission=False))
    F = chain.band_fluxes(pdr)[0]
    W = chain.emission_weights(pdr)
    plain = pdr.g0 * np.einsum("szk,szkb->sb", W, chain._hydrogenation_bands(population.field_shape(pdr)))
    assert np.all(F >= plain) and np.allclose(F, plain, rtol=2e-2)
    monkeypatch.setattr(population.Population, "_capture_energy", lambda self, t: np.zeros((1, len(self.zs))))
    # and without associative detachment, which takes the dehydrogenated anions out by a step the bases do not hold:
    # their attachments then exceed their photodetachments (clean-up topic 5a, D1 and review R1)
    monkeypatch.setattr(population, "ASSOCIATIVE_DETACHMENT", 0.0)
    chain = population.Population([mol], WINDOWS, params=Params(ionisation_heating=False, fission=False))
    plain = pdr.g0 * np.einsum("szk,szkb->sb", chain.emission_weights(pdr),
                               chain._hydrogenation_bands(population.field_shape(pdr)))
    assert np.allclose(chain.band_fluxes(pdr)[0], plain, rtol=1e-9)


def test_deposit_spectra_carry_the_deposits_and_vanish_in_plain_chains(monkeypatch):
    """The spectrum of the deposits integrates to their flows times the IR per deposit; a plain chain (no C 1s, no
    ions, no ionisation heating) carries only its captured electrons' kinetic energy (pahchem audit M2), and without it
    nothing. The fits' shaped path (band_shape) carries the same power."""
    from pycalima.pahchem import spectral_fit
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)
    pop = population.Population([mol], WINDOWS, params=Params(loss_products="cold"))   # the members' IR (no products)
    nu = np.linspace(200.0, 4000.0, 3801)
    pdr = Environment("pdr", 1e3, 1e4, 1.0, 500.0, 40000)
    plain = Params(ionisation_heating=False, fission=False, loss_products="cold")       # protons carry part of the down flux, the bases assume none
    ke = population.Population([mol], WINDOWS, params=plain).deposit_spectra(pdr, nu)
    full = pop.deposit_spectra(pdr, nu)                                     # the photoionisation products
    assert ke.sum() > 0.0 and full.sum() > ke.sum()
    with monkeypatch.context() as m:
        m.setattr(population.Population, "_capture_energy", lambda self, t: np.zeros((1, len(self.zs))))
        # associative detachment takes the dehydrogenated anions out by a step the bases do not hold: their attachments
        # (onto z = -1, at f_deh) are then the only deposits left (clean-up topic 5a, D1 and review R1); without it none
        chain = population.Population([mol], WINDOWS, params=plain)
        assert chain._two_solves(pdr)
        assert not chain._differing_flows(pdr)
        assert [fl[1:3] for fl in chain._differing_flows(pdr, chain._charge_deh(pdr))] == [(-1, "rec")]
        m.setattr(population, "ASSOCIATIVE_DETACHMENT", 0.0)
        assert not population.Population([mol], WINDOWS, params=plain).deposit_spectra(pdr, nu).any()
    xray = Environment("xdr", 1e4, 1e4, 1e-2, 1e3, None, field_e_min_ev=300.0, field_e_max_ev=1e4, field_powerlaw=1.0)
    h = pop.emission_weights(xray).sum(axis=1)
    expect = 0.0
    for s, z, which, idx, rate, baked in pop._deposit_flows(xray):
        members = pop._response(pop.library[s], z, which)[1][idx]   # the population's molecule: ladder to the cold limit
        expect += (rate - baked) * sum(h[s, k] * em.sum() for k, (em, *_) in enumerate(members[:4]))
    for dP in (pop.deposit_spectra(xray, nu, fwhm_cm=15.0, shift_cm=0.0),
               pop.deposit_spectra(xray, nu, band_shape=spectral_fit.BandShape())):
        assert np.trapezoid(dP[0], nu) == pytest.approx(expect, rel=0.03)


def test_deposit_powers_split_the_deposits_by_the_charge_that_emits_them():
    """``deposit_powers`` puts each deposit's IR power on its product state: its slots add up to the deposits'
    spectrum's integral, each slot is the integral of ``deposit_spectra`` restricted to that charge, and an anion's
    photodetachment heats the neutral, not the anion."""
    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)
    pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    nu = np.linspace(1.0, 5000.0, 49991)           # every mode: a small deposit emits much of its power below 200 cm^-1
    env = Environment("df", 1e3, 3e4, 100.0, 660.0, 40000)          # an anion-rich front (gamma ~ 260)
    dE = pop.deposit_powers(env)[0]
    i0 = 0 - pop.zmin
    assert pop.charge_matrix(env)[0, -1 - pop.zmin] > 0.1 and dE[i0] > 0.0
    assert dE.sum() == pytest.approx(np.trapezoid(pop.deposit_spectra(env, nu, fwhm_cm=15.0, shift_cm=0.0)[0], nu), rel=0.01)
    for i in np.nonzero(dE)[0]:
        part = pop.deposit_spectra(env, nu, fwhm_cm=15.0, shift_cm=0.0, charges={pop.zs[i]})[0]
        assert np.trapezoid(part, nu) == pytest.approx(dE[i], rel=0.01)
    flows = [fl for fl in pop._differing_flows(env) if isinstance(fl[2], tuple) and fl[1] == 0]
    assert flows, "the anion's photodetachment lands on the neutral"


def test_joint_deposit_powers_put_each_deposit_on_the_state_that_emits_it():
    """``joint_deposit_powers`` is ``deposit_powers`` per (Z, N_H) state of the joint chain: with unshifted thresholds
    (the joint chain's flows are then the charge-averaged chain's) and charge and hydrogenation independent (the
    product of the joint state's marginals, as ``deposit_powers`` takes them), each emitting charge's sum is its slot of
    ``deposit_powers``; an anion's photodetachment heats the neutral."""
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.ea_ev is not None and m.nc >= 40)
    pop = population.Population([mol], WINDOWS, params=Params(hydrogen_chain="joint", threshold_shifts="none"), cache_dir=_cache_dir())
    env = Environment("df", 1e3, 3e4, 100.0, 660.0, 40000)          # an anion-rich front (gamma ~ 260)
    D = pop.joint_deposit_powers(env)[0]
    (charges, F), = pop.joint_fractions(env)
    lo = charges[0] - pop.zmin
    assert D.shape == (len(charges), *F.shape)
    product = np.outer(F.sum(axis=1), F.sum(axis=0))
    dE = pop.deposit_powers(env)[0]
    got = np.array([(D[j] * product).sum() for j in range(len(charges))])
    assert dE[lo:lo + len(charges)].any() and not np.delete(dE, np.arange(lo, lo + len(charges))).any()
    assert np.allclose(got, dE[lo:lo + len(charges)], rtol=1e-10, atol=1e-12 * np.abs(dE).max())
    assert got[list(charges).index(0)] > 0.0
    with pytest.raises(ValueError, match="joint"):
        population.Population([mol], WINDOWS, cache_dir=_cache_dir()).joint_deposit_powers(env)


def test_the_joint_chain_builds_in_fields_reaching_the_c_k_edge():
    """C 1s products lose an H with probability ~1, so their deposits move nearly all of each +2 and +3 step. The
    check that the deposits stay within their step compared each with what the earlier ones had left, whose round-off
    raised in every field reaching the edge (C22H12 at 2e-18 of the step, GSD P2 2026-11-28); it now allows the whole
    step's round-off. The top RT group, 54.42-500 eV, at G0 1e-30 and 1: the deposits and the steps they ride on keep
    the C 1s rate, and the steady state is a distribution."""
    from pycalima import _paths
    from pycalima._datasets import DatasetUnavailable
    from pycalima.pahchem.baseline import Params

    try:
        lib = population.library_v400(min_nc=21, cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")
    except DatasetUnavailable:
        pytest.skip("PAHdb v4.00 not installed")
    mol = next(m for m in lib if m.name == "C22H12 (2347)")
    pop = population.Population([mol], WINDOWS, params=Params(hydrogen_chain="joint"))
    for g0 in (1e-30, 1.0):
        env = Environment("top group", g0, 1.0, 1.0, 100.0, None, ions=(), optical_isrf=0.0, field_powerlaw=1.0,
                          field_e_min_ev=54.42, field_e_max_ev=500.0)
        shape = population.field_shape(env)
        assert pop._kshell_on(shape)
        net = pop.joint_networks(env)[0]
        F = net.steady_state_closed()
        assert F.min() >= 0.0 and F.sum() == pytest.approx(1.0, abs=1e-12)
        steps = pop._jump_rates(env, env.g0 * pop._k_up(shape))
        lo = net.charges[0] - pop.zmin
        for j in (2, 3):                    # out of the anion every +2 and +3 step lands inside the ladder
            carried = sum(p.rate[0] for p in net.processes if f"dZ +{j}" in p.name)
            assert np.allclose(carried, steps[j - 1][0, lo], rtol=1e-12, atol=0.0)


def test_the_joint_chain_adds_up_over_the_bands_of_a_field():
    """The joint chain's photoionisation and its deposits are linear in the spectrum. Split a field into bands with
    edges at midpoints between nodes of E_PH, where the split is exact on the grid: each process summed over the bands
    is the whole field's, at every (Z, N_H) state. Each N_H's deposits are its own, photon energy by photon energy
    (``_photo_deposits``). Until 2026-11-29 a shifted threshold's deposits took the intact ones times one ratio over the
    whole field, and the bands' sum was off by 5-20 % for C22H12 (GSD P2)."""
    import itertools

    from pycalima.pahchem.baseline import Params

    mol = min((m for m in _library() if m.ea_ev is not None), key=lambda m: m.nc)
    # every charge live, so that every band's network has the same states (the cosmic-ray flag did that whatever zeta
    # until clean-up topic 7, F-2; now only cells with passages have every charge live)
    pop = population.Population([mol], WINDOWS, params=Params(hydrogen_chain="joint"), cache_dir=_cache_dir())
    pop._live = lambda shape: pop.present.copy()
    E = population.E_PH

    def env(lo, hi):
        return Environment("band", 1.0, 1.0, 1.0, 100.0, None, ions=(), optical_isrf=0.0, field_powerlaw=1.0,
                           field_e_min_ev=lo, field_e_max_ev=hi)

    def photo(e):
        return {p.name: p.rate for p in pop.joint_networks(e)[0].processes
                if p.name.startswith(("ionisation (dZ +1)", "deposit dZ +1"))}

    mids = 0.5 * (E[:-1] + E[1:])
    edges = [1.0, *(float(mids[np.argmin(np.abs(mids - t))]) for t in (5.6, 11.2)), 24.59]
    whole, total = photo(env(1.0, 24.59)), {}
    ff = population.env_field(env(1.0, 24.59))
    for lo, hi in itertools.pairwise(edges):
        fb = population.env_field(env(lo, hi))
        nodes = E[(E > lo) & (E < hi)]
        scale = float(np.median(ff.flux_at(nodes) / fb.flux_at(nodes)))         # the band's photons in the field's
        for k, r in photo(env(lo, hi)).items():
            total[k] = total.get(k, 0.0) + scale * r
    assert set(total) == set(whole) and any(k.startswith("deposit") for k in whole)
    for k, r in whole.items():                          # 1e-6: the bands' own field grids, not the chain
        assert np.allclose(total[k], r, rtol=1e-6, atol=1e-9 * float(np.max(r))), k


def test_vectorised_charges_equal_the_scalar_chain():
    """The charge chain of a Population (every molecule's row at once) is the scalar chain ``charge_fractions`` of each,
    without proton emission, which the scalar chain lacks. The rows are independent, so a sample of the M20 library with
    anions covers the vectorisation; ``_k_up`` needs no basis, so none is built (and it is the bases' k_up)."""
    from pycalima.pahchem.baseline import Params

    lib = _all_anions()[::7]
    pop = population.Population(lib, WINDOWS, params=Params(fission=False))
    for env in (Environment("a", 2e4, 1e5, 100.0, 700.0, 40000), Environment("b", 7e4, 5e4, 10.0, 700.0, 40000),
                Environment("c", 1e3, 3e4, 5.0, 700.0, None)):
        f = pop.charge_matrix(env)
        for s, m in enumerate(lib):
            own = pop.library[s]                                            # its ladder, to the cold limit
            ref = population.charge_fractions(own, env, pop.p)
            for z in own.charges:
                assert f[s, z - pop.zmin] == pytest.approx(ref[z], rel=1e-9, abs=1e-14)
    assert not any(k[0] == "basis" for m in pop.library for k in m._cache if isinstance(k, tuple))
    one = population.Population(lib[:2], WINDOWS, params=pop.p)
    shape = population.field_shape(Environment("a", 2e4, 1e5, 100.0, 700.0, 40000))
    assert np.array_equal(one._k_up(shape), one._stack(shape))


def test_h_loss_table_interpolates_the_multiphoton_steady_state():
    """The state's own H-loss table (``StateBasis.ladder_h[0]``) per unit G0 does not fall with G0, and ``_interp_g0`` of
    the H-only multiphoton steady state on the G0 nodes is the direct steady state at a midpoint within 0.1 % (until
    clean-up topic 9, C1, this was the basis's own ``k_h`` table, now retired)."""
    from pycalima.pahchem import energy_me, photo, rates

    mol = next(m for m in _library() if m.nc <= 24)
    pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    shape = ("kurucz", 40000)
    b = pop.basis(mol, 1, shape)
    kh = b.ladder_h[0]
    assert np.all(np.diff(kh / population.K_H_G0_GRID) >= -1e-12 * kh[1:] / population.K_H_G0_GRID[1:])
    g0 = np.sqrt(population.K_H_G0_GRID[8] * population.K_H_G0_GRID[9])
    sp = mol.species[1]
    sigma = photo.sigma_uv(mol.nc, 1, population.E_PH)
    own = pop.library[0]                         # the population's copy: its ladder, so +1 is not the top state
    h = population.deposit_spectrum(population._unit_field(shape), sigma, population._yield(own, 1),
                                    population.state_threshold(own, 1), False, None)
    cm = energy_me.CascadeModel(sp.freqs_cm, sp.einstein_a, pop.e_max_cm, pop.de_cm)
    E, counts = dos.beyer_swinehart(sp.freqs_cm, cm.energy_cm[-1] + 200.0)
    ts = rates.transition_state_for_entropy(sp.freqs_cm, 3050.0, pop.p.h_even[1], n_scaled=5)
    k = rates.rrkm(E, counts, ts, pop.p.h_even[0] * dos.CM_PER_EV, degeneracy=mol.nh)
    k = k[np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)]
    table = np.array([cm.steady_state(population.E_DEP, g * h, {"H": k}).rates["H"]
                      for g in population.g0_nodes(shape)])
    direct = cm.steady_state(population.E_DEP, g0 * h, {"H": k}).rates["H"]
    # 1e-5 here with PCHIP (clean-up topic 9, F1); 5 % was the log-log chord's tolerance (review R11)
    assert float(pop._interp_g0(table, g0, shape)) == pytest.approx(direct, rel=1e-3)


def test_basis_disk_cache_round_trips(tmp_path):
    mol = next(m for m in population.library_m20(_ascii()) if m.name == "C54H18 (37)")   # fresh: no memory cache
    env = Environment("test", 1e4, 5e4, 10.0, 500.0, 40000)
    first = population.Population([mol], WINDOWS, cache_dir=tmp_path)
    F1, _ = first.band_fluxes(env)
    assert len(list(tmp_path.glob("*.npz"))) == len(first._live_charges(first.library[0], population.field_shape(env)))
    mol2 = next(m for m in population.library_m20(_ascii()) if m.name == "C54H18 (37)")
    second = population.Population([mol2], WINDOWS, cache_dir=tmp_path)
    F2, _ = second.band_fluxes(env)
    assert np.array_equal(F1, F2)
    assert second.intact_fraction(mol2, env) == first.intact_fraction(mol, env)


_TWO_PROCESS_SCRIPT = """
import sys
import numpy as np
from pycalima.pahchem import population
from pycalima.pahchem.baseline import Environment
mol = next(m for m in population.library_m20(sys.argv[1]) if m.name == sys.argv[2])
pop = population.Population([mol], {"all": (1.0, 1e4)}, cache_dir=sys.argv[3])
env = Environment("test", 1e3, 1e4, 1.0, 500.0, 40000)
F, _ = pop.band_fluxes(env)
np.save(sys.argv[4], np.concatenate([F.ravel(), pop.charge_matrix(env).ravel(), pop.energy_budget(env)["absorbed"]]))
"""


def test_two_processes_sharing_a_cache_dir_give_identical_arrays(tmp_path):
    """Clean-up topic 9, A1: the test suite's buckets share one cache_dir (``v400_records.cache_dir``). Two processes
    started together on one empty directory (both build, the last rename wins) and a third reading what they stored
    give bitwise the same charge fractions, bands and absorbed power."""
    import os
    import subprocess
    import sys

    mol = next(m for m in _library() if m.nc <= 24)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path), CALIMA_WORKERS="1")
    cache = tmp_path / "cache"
    runs = [subprocess.Popen([sys.executable, "-c", _TWO_PROCESS_SCRIPT, str(_ascii()), mol.name, str(cache),
                              str(tmp_path / f"{i}.npy")], env=env) for i in range(2)]
    assert [p.wait(timeout=1200) for p in runs] == [0, 0]
    subprocess.run([sys.executable, "-c", _TWO_PROCESS_SCRIPT, str(_ascii()), mol.name, str(cache),
                    str(tmp_path / "2.npy")], env=env, check=True, timeout=1200)
    a, b, c = (np.load(tmp_path / f"{i}.npy") for i in range(3))
    assert np.array_equal(a, b) and np.array_equal(a, c)
    assert not list(cache.rglob("*.tmp*"))


def _ulp(v, direction):
    """``v`` with every float (arrays, scalars, inside tuples and dicts) moved by one ulp towards ``direction``."""
    if isinstance(v, np.ndarray) and v.dtype.kind == "f":
        return np.nextafter(v, direction)
    if isinstance(v, (float, np.floating)):
        return float(np.nextafter(v, direction))
    if isinstance(v, tuple):
        return tuple(_ulp(u, direction) for u in v)
    if isinstance(v, dict):
        return {k: _ulp(u, direction) for k, u in v.items()}
    return v


def test_cache_keys_hold_under_one_ulp_changes_of_their_grids_and_inputs(monkeypatch):
    """Every disk key (bases, bare and super-H tables, deposit responses, escape tables, cosmic-ray and hot-gas passages)
    is the same when each float of its grids (E_PH, E_DEP, the G0 nodes, HEAT_NODES_EV, ESCAPE_T_GRID, REC_KE_NODES_EV,
    ``impact.w_grid``) and of its inputs moves by one ulp, as np.geomspace's grids do between machines (``_feed``), and
    changes when a grid or a threshold moves by 1e-6 of itself."""
    from dataclasses import replace

    from pycalima.pahchem import impact

    mol, = _v400_parents(("C24H12 (18)",))
    pop = _joint([mol])
    own, p, shape = pop.library[0], pop.p, ("kurucz", 40000)
    d = (pop._threshold_shift(own, own.nh + 2, 1), pop._threshold_shift(own, own.nh + 2, 0))
    grids = ("E_PH", "E_DEP", "K_H_G0_GRID", "HEAT_NODES_EV", "ESCAPE_T_GRID", "REC_KE_NODES_EV")
    w_grid = impact.w_grid

    def inputs(m):
        a = (pop.de_cm, pop.e_max_cm, p)
        return ([population._basis_inputs(m, 1, shape, *a), population._bare_inputs(m, 1, shape, *a),
                 population._superh_inputs(m, 1, shape, *a)],
                [population._response_inputs(m, 2, *a, w) for w in ("rec", ("ion", shape), ("ion", shape, *d))])

    def keys(tables, responses, m):
        return ([f(t) for f, t in zip((population._basis_key, population._bare_key, population._superh_key), tables,
                                      strict=True)]
                + [population._response_key(r) for r in responses]
                + [population._escape_key(m, 2, p), population._cr_key(m, 1, p, "L"), population._hot_key(m, 1, p, 1e6, None)])

    tables, responses = inputs(own)
    ref = keys(tables, responses, own)
    assert len(set(ref)) == len(ref)
    for direction in (np.inf, -np.inf):
        with monkeypatch.context() as mp:
            for g in grids:
                mp.setattr(population, g, np.nextafter(getattr(population, g), direction))
            mp.setattr(impact, "w_grid", lambda *a, to=direction, **k: np.nextafter(w_grid(*a, **k), to))
            moved = replace(own, ionisation_ev=_ulp(own.ionisation_ev, direction), _cache={})
            assert keys(_ulp(tables, direction), _ulp(responses, direction), moved) == ref
    with monkeypatch.context() as mp:
        mp.setattr(population, "E_PH", population.E_PH * (1.0 + 1e-6))
        assert population._basis_key(tables[0]) != ref[0]
    moved = replace(own, ionisation_ev={z: v * (1.0 + 1e-6) for z, v in own.ionisation_ev.items()}, _cache={})
    assert population._escape_key(moved, 2, p) != ref[-3]


def test_every_key_takes_the_physics_salt(monkeypatch):
    """G-keys (clean-up topic 9, B1): each input of ``_keys.physics_salt`` changed alone (a machinery version, the data
    files' digest, the calibrated shifts, the ladder step fit, the old-star light) changes every disk key: the bases,
    bare and super-H tables, deep C2H2 and deep-emission tables, sequential tables, deposit and sequential responses,
    escape tables and the cosmic-ray and hot-gas passages."""
    from pycalima.pahchem import _keys, fields

    mol, = _v400_parents(("C24H12 (18)",))
    pop = population.Population([mol], WINDOWS)
    m, p, shape = pop.library[0], pop.p, ("kurucz", 40000)
    a = (pop.de_cm, pop.e_max_cm, p)

    def keys():
        b = population._basis_inputs(m, 1, shape, *a)
        r = population._response_inputs(m, 1, *a, "rec")
        return [population._basis_key(b), population._bare_key(population._bare_inputs(m, 1, shape, *a)),
                population._superh_key(population._superh_inputs(m, 1, shape, *a)), population._deep_key(b),
                population._deep_emit_key(b), population._seq_key(dict(b, n_solo=0, loss_ker="klots")),
                population._response_key(r), population._response_seq_key(r), population._escape_key(m, 2, p),
                population._cr_key(m, 1, p, "L"), population._hot_key(m, 1, p, 1e6, None),
                population._hot_key(m, 1, p, 1e6, "H+")]

    ref = keys()
    assert len(set(ref)) == len(ref)
    changes = [(_keys, "BASIS_VERSION", _keys.BASIS_VERSION + 1), (_keys, "RESPONSE_VERSION", 99),
               (_keys, "SEQ_VERSION", 99), (_keys, "LOSS_MACHINERY_VERSION", 2), (_keys, "data_digest", lambda: "x"),
               (population, "CALIBRATED_SHIFTS", {**population.CALIBRATED_SHIFTS, 1: 0.34}),
               (population, "LADDER_STEP_FIT", (0.5785, 16.0542)), (fields, "MMP83_BREAK_EV", 5.05)]
    for mod, name, value in changes:
        with monkeypatch.context() as mp:
            mp.setattr(mod, name, value)
            moved = keys()
        assert all(x != y for x, y in zip(moved, ref, strict=True)), name
    assert keys() == ref


def test_the_salt_does_not_depend_on_where_the_malloci_spectra_are(monkeypatch):
    """Clean-up topic 9, review R2: whether the Malloci+07 dataset is located changes no key of the default physics,
    only those of a cross section that reads it ("malloci_*")."""
    from pycalima.pahchem import _keys

    salts = []
    for digest in ("absent", "abc123"):
        with monkeypatch.context() as mp:
            _keys.malloci_digest.cache_clear()
            mp.setattr(_keys, "malloci_digest", lambda d=digest: d)
            salts.append((_keys.physics_salt(), _keys.physics_salt("octopus_library@x"),
                          _keys.physics_salt("malloci_average")))
    assert salts[0][0] == salts[1][0] == salts[0][1] == salts[1][1]
    assert salts[0][2] != salts[1][2] and salts[0][2] != salts[0][0]


def test_populations_without_a_cache_share_their_bases():
    """Bases are kept per process by their inputs (``_BASIS_MEMO``): a population differing only in what a basis does not
    read (capture_scale) takes the first one's."""
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.nc <= 24)
    shape = population.field_shape(Environment("pdr", 1e3, 1e4, 1.0, 500.0, 40000))
    first = population.Population([mol], WINDOWS).basis(mol, 0, shape)
    assert population.Population([mol], WINDOWS, params=Params(capture_scale=0.5)).basis(mol, 0, shape) is first


def test_pools_default_to_at_most_eight_workers_unless_calima_workers_says(monkeypatch):
    """... of the cores the process may run on: its affinity where the OS has one (a taskset; clean-up topic 9, D3),
    else os.cpu_count."""
    monkeypatch.delenv("CALIMA_WORKERS", raising=False)
    monkeypatch.delattr(population.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(population.os, "cpu_count", lambda: 64)
    assert population.default_workers() == population.POOL_WORKERS_MAX == 8 and population.default_workers(3) == 3
    monkeypatch.setattr(population.os, "cpu_count", lambda: 2)
    assert population.default_workers() == 2
    monkeypatch.setattr(population.os, "cpu_count", lambda: 64)
    monkeypatch.setattr(population.os, "sched_getaffinity", lambda pid: {160, 161, 162}, raising=False)
    assert population.default_workers() == 3
    monkeypatch.setenv("CALIMA_WORKERS", "32")
    assert population.default_workers() == 32 and population.default_workers(1) == 1


def test_escape_tables_are_keyed_by_what_they_read_and_kept_on_disk(tmp_path, monkeypatch):
    """Populations differing in parameters an escape table does not read share it (``_escape_key``), a threshold moves
    it; ``prepare_escape`` stores the tables, and a process that has none reads them back unchanged."""
    from dataclasses import replace

    from pycalima.pahchem.baseline import Params

    p = Params()
    first = population.Population([next(m for m in _library() if m.nc <= 24)], WINDOWS, cache_dir=tmp_path)
    mol = first.library[0]
    key = population._escape_key(mol, 2, p)
    assert key == population._escape_key(mol, 2, replace(p, fission=False, c2h2_loss=None, cosmic_rays=True))
    assert key != population._escape_key(population.shift_thresholds([mol], {2: 0.5})[0], 2, p)
    xray = Environment("xdr", 1e4, 1e4, 1e-2, 1e3, None, field_e_min_ev=300.0, field_e_max_ev=1e4, field_powerlaw=1.0)
    shape = population.field_shape(xray)
    monkeypatch.setattr(population, "_ESCAPE_TABLES", {})
    first.prepare_escape(shape, workers=1)
    built = dict(population._ESCAPE_TABLES)
    assert built and len(list((tmp_path / "escape").glob("*.npz"))) == len(built)
    monkeypatch.setattr(population, "_ESCAPE_TABLES", {})
    monkeypatch.setattr(population, "escape_table", lambda *a: pytest.fail("rebuilt a stored escape table"))
    second = population.Population([first.library[0]], WINDOWS, params=replace(p, fission=False), cache_dir=tmp_path)
    second.prepare_escape(shape, workers=1)
    assert population._ESCAPE_TABLES.keys() == built.keys()
    assert all(np.array_equal(population._ESCAPE_TABLES[k], v) for k, v in built.items())


def test_hot_passages_are_kept_on_disk_and_shared(tmp_path, monkeypatch):
    """``prepare_hot`` stores the thermal electrons' and ions' passages under ``_hot_key``; a population differing in
    what they do not read (capture_scale), in a process that has none, reads them back unchanged. The memory entries
    are keyed on Params (electrons and ions alike, review finding 3), so the second population holds its own entries,
    filled from the disk without a rebuild."""
    from dataclasses import replace

    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.nc <= 24)
    p = Params(hot_gas=True)
    monkeypatch.setattr(population, "_HOT_MEMO", {})
    first = population.Population([mol], WINDOWS, params=p, cache_dir=tmp_path)
    first.prepare_hot(1e6, workers=1, ions=("He+",))
    ref = {k: v for k, v in first.library[0]._cache.items() if k[0] in ("hot", "hot_ion")}
    assert len(list((tmp_path / "hot").glob("*.npz"))) == len(ref) == 2 * len(first.library[0].charges)
    monkeypatch.setattr(population, "_HOT_MEMO", {})
    monkeypatch.setattr(population, "_build_hot", lambda job: pytest.fail("rebuilt a stored passage"))
    second = population.Population([mol], WINDOWS, params=replace(p, capture_scale=0.5), cache_dir=tmp_path)
    second.prepare_hot(1e6, workers=1, ions=("He+",))
    assert all(k[-1] == p for k in ref)
    for k, v in ref.items():
        w = second.library[0]._cache[(*k[:-1], second.p)]
        (nv, kv), (nw, kw) = ((v, None), (w, None)) if k[0] == "hot" else (v, w)   # ions: (PassageNodes, knock-outs)
        assert all(np.array_equal(a, b) for a, b in zip(nv, nw)) and kv == kw


def test_bare_event_yields_agree_wherever_two_grid_tops_both_reach():
    """A loss grid's yield at a bin depends on the bins below only (``CascadeModel.photon_yields``), so a bare skeleton's
    yields built to a higher top agree where both grids reach: ``destruction_rates`` builds one per molecule."""
    from pycalima.pahchem.baseline import Params

    mol = population.extend_ladder(next(m for m in _library() if m.nc <= 24))
    sp, ch = population.bare_species(mol, 1), population.bare_channels(mol, Params())
    e1, y1 = population.bare_event_yields(sp.freqs_cm, sp.einstein_a, ch, 45.0)
    e2, y2 = population.bare_event_yields(sp.freqs_cm, sp.einstein_a, ch, 120.0)
    assert e2.size > e1.size and np.array_equal(e2[: e1.size], e1)
    assert all(np.allclose(y2[c][: e1.size], y1[c], rtol=1e-12, atol=0.0) for c in y1)


def test_large_compact_pahs_stay_intact_in_the_orion_bar():
    """C96H24 stays intact at the Atomic most-ionising corner; C54H18, near threshold, does not (the network
    gives 0.000 for C54H18 there)."""
    from pycalima.pahchem import conditions

    lib = _library()
    c54 = next(m for m in lib if m.name == "C54H18 (37)")
    c96 = next(m for m in lib if m.name == "C96H24 (108)")
    env = conditions.bracketing_environments("orion_bar", "Atomic")["most ionising"]
    pop = population.Population([c54, c96], WINDOWS, cache_dir=_cache_dir())
    chain = pop.intact_fractions(env)
    assert chain[1] > 0.9 and chain[0] < chain[1]


# -- PAHdb XML and the v4.00 library ----------------------------------------------------------------
def _benzene(scale=1.0, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    a = np.arange(6) * np.pi / 3
    c = np.c_[1.39 * np.cos(a), 1.39 * np.sin(a), np.zeros(6)] * scale
    h = np.c_[2.47 * np.cos(a), 2.47 * np.sin(a), np.zeros(6)] * scale
    xyz = np.vstack([c, h]) + jitter * rng.standard_normal((12, 3))
    return [6] * 6 + [1] * 6, xyz


def test_bond_graph_hash_ignores_geometry_but_not_connectivity():
    from pycalima.pahchem import ames_suite

    t, x = _benzene()
    h0 = ames_suite.bond_graph_hash(t, x)
    assert ames_suite.bond_graph_hash(*_benzene(scale=1.02, jitter=0.02, seed=3)) == h0   # a charge state's geometry
    t2, x2 = list(t), x.copy()
    x2[6] = x2[0] + (x2[1] - x2[0]) * 0.5 + np.array([0.0, 0.0, 1.09])  # move one H onto a C-C bond: other graph
    assert ames_suite.bond_graph_hash(t2, x2) != h0


def _v400():
    import v400_records

    if "v400" not in _CACHE:
        recs = v400_records.records()
        _CACHE["v400"] = (recs, population.library_v400(recs))
    return _CACHE["v400"]


def test_v400_xml_frequencies_are_used_as_written():
    from pycalima._paths import get_model_data_dir
    from pycalima.pahchem.molecule import PAHSpecies

    recs, _ = _v400()
    rec = next(r for r in recs if r["uid"] == 37)
    f = get_model_data_dir() / "PAH_states" / "C54H18_0.dat"
    if not f.exists():
        pytest.skip("PAH_states not generated")
    ref = PAHSpecies.from_states_file(f)
    assert rec["formula"] == "C54H18" and rec["basis"] == "6-31G*"
    assert np.allclose(np.sort(rec["freqs_cm"]), np.sort(ref.freqs_cm))


def test_v400_library_charge_ladders_and_thresholds():
    _, lib = _v400()
    assert len(lib) > 1300
    assert sum(2 in m.charges for m in lib) > 700
    for m in lib:
        zs = m.charges
        assert zs == tuple(range(zs[0], zs[-1] + 1)) and 0 in zs and 1 in zs
        th = [m.ionisation_ev[z] for z in zs[:-1]]
        assert all(b > a for a, b in zip(th, th[1:])), m.name
    c54 = next(m for m in lib if m.name == "C54H18 (37)")
    assert c54.charges == (-1, 0, 1, 2, 3)
    assert c54.ionisation_ev[0] == pytest.approx(6.14, abs=0.4)          # Andrews+16 Table A.1 (Malloci+07)
    assert c54.ionisation_ev[1] == pytest.approx(8.91, abs=0.4)


def test_v400_aromatic_library_holds_only_edge_h():
    """Every H of the default library sits on an aromatic edge; super-H isomers whose PAHdb tags miss
    the extra H (C96H25, UIDs 684-690) are aliphatic and come in only with include_superh."""
    recs, lib = _v400()
    assert all(sum(m.edges[e] for e in population.EDGES) == m.nh for m in lib)
    assert not {684, 685, 686, 687, 688, 689, 690} & {m.uids[0] for m in lib}
    full = population.library_v400(recs, include_superh=True)
    extra = [m for m in full if m.edges["aliphatic"] > 0]
    assert len(full) == len(lib) + len(extra)
    assert {684, 682, 190} <= {m.uids[0] for m in extra}
    assert all(sum(m.edges[e] for e in population.EDGES) + m.edges["aliphatic"] == m.nh for m in full)
    assert all(m.edges["ch3"] <= m.edges["aliphatic"] for m in full)


# -- charge-input options -------------------------------------------------------------------------
def test_charge_inputs_move_the_charge_balance_the_right_way():
    from pycalima.pahchem.baseline import Params

    lib = _all_anions()
    mol = [m for m in lib if m.ea_ev is not None and m.nc >= 40][:3]
    env = Environment("t", 2e4, 5e4, 30.0, 700.0, 40000)
    base = population.Population(mol, WINDOWS).charge_matrix(env)
    hi_ip = population.Population(population.shift_thresholds(mol, {0: 0.6}), WINDOWS).charge_matrix(env)
    slow = population.Population(mol, WINDOWS, params=Params(capture_scale=0.5)).charge_matrix(env)
    i0, i1 = 1, 2                                     # slots of Z = 0, +1 (zs = -1, 0, 1)
    assert (hi_ip[:, i1] < base[:, i1]).all() and (slow[:, i1] > base[:, i1]).all()
    assert (hi_ip[:, i0] > base[:, i0]).all()
    shifted = population.shift_thresholds(mol, {0: 0.6, -1: 0.3})
    for a, b in zip(mol, shifted):
        assert b.ip_ev == pytest.approx(a.ip_ev + 0.6) and b.ea_ev == pytest.approx(a.ea_ev + 0.3)
        assert b._cache == {} and a.ionisation_ev[0] == a.ip_ev       # the input is not modified


def test_associative_detachment_leaves_the_parent_anion_unless_asked():
    """Demarais+12 measured PAH- + H on dehydrogenated anions: the chain (N_H0) has none by default."""
    from pycalima.pahchem.baseline import Params

    _, lib = _v400()
    mol = next(m for m in lib if m.name == "C54H18 (37)")
    env = Environment("t", 2.0, 50.0, 0.01, 100.0, None)
    no_h = Environment("t", 2.0, 0.0, 0.01, 100.0, None)
    f = population.charge_fractions(mol, env)
    assert f == pytest.approx(population.charge_fractions(mol, no_h), rel=1e-12)
    f_all = population.charge_fractions(mol, env, Params(associative_detachment="all"))
    assert f_all[-1] < f[-1]
    assert population.anion_associative_detachment(Params(associative_detachment="all")) == 7.8e-10
    with pytest.raises(ValueError):
        population.anion_associative_detachment(Params(associative_detachment="some"))


def test_wenzel_yield_is_the_cation_one_only():
    """Wenzel+20 measured cation -> dication: the dication takes Jochims', as in the baseline."""
    from pycalima.pahchem import photo

    _, lib = _v400()
    mol = next(m for m in lib if m.name == "C54H18 (37)")
    E = np.linspace(8.0, 13.6, 50)
    assert np.allclose(population._yield(mol, 1, energy_ev=E), photo.yield_wenzel2020(E, mol.ionisation_ev[1], mol.nc))
    assert np.allclose(population._yield(mol, 2, energy_ev=E), photo.yield_jochims1996(E, mol.ionisation_ev[2]))


def test_coulomb_escape_caps_only_the_unmeasured_charges():
    """coulomb_escape leaves Z <= +1 (measured) alone and lowers Z >= +2 and the top state's overflow, y2 the most."""
    from pycalima.pahchem.baseline import Params

    _, lib = _v400()
    mol = population.extend_ladder(next(m for m in lib if m.name == "C54H18 (37)"))
    E = np.geomspace(5.0, 100.0, 120)
    none, win, y2 = (Params(coulomb_escape=c) for c in ("none", "window", "y2"))
    for z in mol.charges:
        y0, yw, yy = (population._yield(mol, z, p, energy_ev=E) for p in (none, win, y2))
        if z <= 1:
            assert np.array_equal(yw, y0) and np.array_equal(yy, y0)
        else:
            assert np.all(yy <= yw + 1e-12) and np.all(yw <= y0 + 1e-12) and yw[-1] < y0[-1]
    with pytest.raises(ValueError):
        population._yield(mol, 2, Params(coulomb_escape="sphere"), energy_ev=E)


def test_unit_detachment_leaves_an_anion_nothing_to_emit():
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _all_anions() if m.ea_ev is not None)
    pop = population.Population([mol], WINDOWS, params=Params(detachment="unity", recombination_heating=False), cache_dir=_cache_dir())
    b = pop.basis(mol, -1, ("kurucz", 40000, 13.6, 5.0))                 # every photon above the EA detaches
    assert b.absorbed == 0.0 and not b.emitted.any() and b.k_up > 0.0
    assert pop.basis(mol, -1, ("kurucz", 40000)).absorbed > 0.0          # 1 eV - EA: absorbed, not detached
    # with recombination heating the anion still emits what electron attachment deposits (EA per event)
    hot = population.Population([mol], WINDOWS, params=Params(detachment="unity"), cache_dir=_cache_dir())
    bh = hot.basis(mol, -1, ("kurucz", 40000, 13.6, 5.0))
    assert bh.absorbed == 0.0 and bh.emitted.sum() == pytest.approx(bh.recombination, rel=0.01) and bh.recombination > 0


def test_lab_recombination_factor_is_the_falp_power_law():
    from pycalima.pahchem import chemistry

    a, b, n = chemistry.lab_recombination_fit()
    assert n == 9 and b == pytest.approx(1.01, abs=0.1)          # 9 points: one fluoranthene duplicate removed
    f = chemistry.lab_recombination_factor([6, 16, 54, 100])
    assert f[0] < 0.2 and 0.1 < f[1] < 0.4 and np.all(np.diff(f) > 0)
    assert chemistry.lab_recombination_factor(1000, cap=3.0) == 3.0


def test_lab_capture_slows_small_and_speeds_large_cation_recombination():
    from pycalima.pahchem.baseline import Params

    lib = _all_anions()
    small = next(m for m in lib if m.nc <= 30)
    large = next(m for m in lib if m.nc >= 130)
    env = Environment("t", 2e4, 5e4, 30.0, 700.0, 40000)
    for mol, more_ionised in ((small, True), (large, False)):
        f0 = population.charge_fractions(mol, env)[1]
        f1 = population.charge_fractions(mol, env, Params(capture_model="lab_trend"))[1]
        assert (f1 > f0) == more_ionised


@pytest.mark.parametrize("subset", ("cold", "pahs"))
def test_lab_sticking_rises_with_size_saturates_at_one_and_follows_its_data(subset):
    """The saturating fit to the lab recombination data: monotone, in (0, 1], 1 for large PAHs, and within x3 of every point it
    is fitted to (the systematic scatter of the data: the two naphthalene measurements differ by 3x). "cold" takes the
    photo-ion rows (``ion_source``, clean-up topic 4 C1), "pahs" every PAH."""
    import pandas as pd

    from pycalima._paths import get_external_data_path
    from pycalima.pahchem import chemistry

    n = np.arange(6, 400)
    s = chemistry.lab_sticking(n, subset)
    assert np.all((s > 0) & (s <= 1)) and np.all(np.diff(s) >= 0) and s[-1] == pytest.approx(1.0)
    t = pd.read_csv(get_external_data_path("pahchem/pah_electron_recombination.csv"), comment="#")
    t = t[(t.n_c >= 10) & ((t.ion_source == "photo") if subset == "cold" else True)]
    ratio = t.k_cm3_s.to_numpy() / np.array([chemistry.electron_capture(x, 1, 300.0) for x in t.n_c])
    model = chemistry.lab_sticking(t.n_c.to_numpy(float), subset)
    assert np.all(np.abs(np.log10(model / ratio)) < np.log10(3.0))
    with pytest.raises(ValueError):
        chemistry.lab_sticking(54, "hot")


def test_cation_capture_models_and_t_power_touch_cations_only():
    from pycalima.pahchem import chemistry
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in population.library_m20(_ascii()) if m.nc <= 30)
    for model in ("lab_cold", "lab_pahs"):
        p = Params(capture_model=model)
        assert population._capture_factor(mol, 0, p) == 1.0
        assert population._capture_factor(mol, 1, p) == pytest.approx(float(chemistry.lab_sticking(mol.nc, model.split("_")[1])))
    p = Params(capture_model="bt94", capture_t_power=0.25)
    assert population._capture_factor(mol, 1, p, 300.0) == pytest.approx(1.0)
    assert population._capture_factor(mol, 1, p, 3000.0) == pytest.approx(10.0 ** -0.25)
    assert population._capture_factor(mol, 0, p, 3000.0) == 1.0
    w = Params(capture_model="wd01")
    assert population._capture_factor(mol, 0, w, 1000.0) == 1.0
    assert all(0.05 < population._capture_factor(m, 1, w, 1000.0) < 0.5 for m in (mol,))       # WD01's sticking ~0.1-0.3
    with pytest.raises(ValueError, match="capture_model"):
        population._capture_factor(mol, 1, Params(capture_model="hot"))


def test_attachment_fraction_models_meet_their_anchors_and_feed_attachment_and_detachment():
    """f per molecule: "constant" is Params.attachment_fraction; the EA and size logistics rise monotonically from attachment_f_low
    to 1, through ~0.003 at the small-PAH anchors and ~1 at C60's; the same f enters the neutral's sticking."""
    from dataclasses import replace

    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _all_anions() if m.ea_ev is not None)
    assert population.attachment_fraction(mol, Params(attachment_model="constant", attachment_fraction=0.2)) == 0.2
    size = Params(attachment_model="size")
    f = [population.attachment_fraction(replace(mol, nc=n, _cache={}), size) for n in (14, 24, 60, 216)]
    assert f[0] < f[1] < 0.006 and f[2] > 0.6 and f[3] > 0.99
    ea = Params(attachment_model="ea", attachment_ea_half=2.5)
    g = [population.attachment_fraction(replace(mol, ionisation_ev={**mol.ionisation_ev, -1: e}, _cache={}), ea) for e in (0.5, 0.97, 2.68)]
    assert g[0] < g[1] < 0.006 and g[2] > 0.6
    assert population.attachment_sticking(mol, 300.0, size) == pytest.approx(
        population.attachment_fraction(mol, size) * population.neutral_sticking(mol, 300.0, population.attachment_fraction(mol, size)))
    with pytest.raises(ValueError, match="attachment_model"):
        population.attachment_fraction(mol, Params(attachment_model="x"))


def test_capture_cannot_exceed_the_classical_limit():
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in population.library_m20(_ascii()) if m.nc >= 130)
    assert population._capture_factor(mol, 1, Params(capture_model="lab_trend")) <= population.CAPTURE_MAX
    with pytest.raises(ValueError, match="classical limit"):
        population._capture_factor(mol, 1, Params(capture_scale=3.0))


def test_stretch_scale_moves_power_out_of_the_ch_stretch_only():
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.name == "C54H18 (37)")
    env = Environment("test", 1e4, 5e4, 10.0, 500.0, 40000)
    wins = {"3.3": (3.2, 3.36), "all": (1.0, 1e4)}
    base = population.Population([mol], wins, cache_dir=_cache_dir())
    lab = population.Population([mol], wins, params=Params(stretch_scale=population.LAB_STRETCH_SCALE), cache_dir=_cache_dir())
    for z in mol.charges:
        b0, b1 = base.state_band_fluxes(mol, z, env), lab.state_band_fluxes(mol, z, env)
        assert b1[1] == pytest.approx(b0[1], rel=0.01)                      # same total power
        assert 0.4 < b1[0] / b0[0] < 0.75                                    # the 3.3 um band roughly halves
    a = population._einstein_a(mol.species[0], Params(stretch_scale=0.5))
    f = mol.species[0].freqs_cm
    s = (f >= 2900) & (f <= 3200)
    assert np.allclose(a[s], 0.5 * mol.species[0].einstein_a[s]) and np.allclose(a[~s], mol.species[0].einstein_a[~s])


def test_chain_reproduces_the_baseline_network_given_its_rates():
    """The dehydrogenation chain solver, fed the baseline's own (Z, N_H) rates, gives the network's f(N_H0)."""
    from pycalima._paths import get_model_data_dir
    from pycalima.pahchem import chemistry
    from pycalima.pahchem.andrews16 import CORONENE_GEOMETRIC_A2, PARENTS
    from pycalima.pahchem.baseline import BaselineModel, Params
    from pycalima.pahchem.molecule import PAHSpecies

    d = get_model_data_dir() / "PAH_states"
    if not (d / "C54H18_0.dat").exists():
        pytest.skip("PAH_states not generated")
    sp = {z: PAHSpecies.from_states_file(d / f"C54H18_{z}.dat") for z in (-1, 0)}
    base = BaselineModel("C54", sp[0], Params(uv_cross_section="malloci_average"), anion=sp[-1])
    nc, nh0, n_solo = PARENTS["C54"]
    # recorded with the Malloci average (0.000 and 0.650 with Li & Draine; only the cross section changed), which this test pins: the
    # library default gives other values (the check is that the chain follows the network for whatever the rates are).
    # Since clean-up topic 9 (G2, C19) BaselineModel takes the ladder's thresholds: f_net 0.019 -> 0.032 (atomic) and
    # 0.875 -> 0.892 (DF3). The charge-averaged chain sits x1.7-1.8 above the network in the atomic cell under both
    # (0.032 vs 0.019 before, 0.057 vs 0.032 now): its tolerance there is 0.03, 0.02 in DF3
    for env, expected, tol in ((Environment("Atomic most", 7.1e4, 5e4, 10.0, 722.0, 40000), 0.032, 0.03),
                               (Environment("DF3 most", 5e3, 3.5e3, 0.49, 661.0, 40000), 0.892, 0.02)):
        pr = base.photo_rates(env)
        net = base.network(pr, env)
        fss = net.steady_state()
        fz = net.charge_fractions(fss)
        lh = sum(fz[z] * np.array([pr[(z, nh0 - k)].get("H", 0.0) for k in range(4)]) for z in base.charges)
        lh2 = sum(fz[z] * np.array([pr[(z, nh0 - k)].get("H2", 0.0) for k in range(4)]) for z in base.charges)
        neutral = 0.07 * chemistry.cross_section_rate(env.temperature_k, CORONENE_GEOMETRIC_A2 * nc / 24.0)
        k_add = sum(fz[z] * (1.4e-10 if z > 0 else neutral) * env.n_h for z in base.charges)
        f_net = net.hydrogenation_fractions(fss)[nh0]
        assert f_net == pytest.approx(expected, abs=0.01)
        assert population._chain_distribution(nh0, n_solo, lh, lh2, k_add)[nh0] == pytest.approx(f_net, abs=tol)


def _hydrogenation_pair():
    from pycalima.pahchem.baseline import Params

    mols = [next(m for m in _library() if m.nc == n) for n in (24, 54)]
    p = Params(loss_products="cold")             # every state emits what it absorbs (no products carry energy away)
    return (population.Population(mols, WINDOWS, params=p),
            population.Population(mols, WINDOWS, params=p, dehydrogenated_emission=False))


def test_dehydrogenated_states_emit_what_they_absorb():
    """N_H0-1 ... N_H0-3 are heated by the same deposits as N_H0, so each emits the same total power."""
    pop, _ = _hydrogenation_pair()
    E = pop.state_powers(("kurucz", 40000))
    ok = E[:, :, :1] > 0
    assert np.allclose(np.where(ok, E[:, :, 1:], 1.0), np.where(ok, E[:, :, :1], 1.0), rtol=1e-6)


def test_hydrogenation_shares_and_the_unmodelled_rest_add_up():
    pop, _ = _hydrogenation_pair()
    for env in (Environment("dim", 1e2, 1e4, 10.0, 500.0, 40000), Environment("hot", 1e4, 1e3, 10.0, 500.0, 40000)):
        h, deep = pop.hydrogenation_fractions(env)
        assert np.all(h >= 0) and np.allclose(h.sum(axis=1) + deep, 1.0)
        assert np.allclose(h[:, 0], pop.intact_fractions(env))
        assert np.allclose(pop.emitting_fractions(env), h.sum(axis=1))


def test_dehydrogenated_emission_lowers_the_ch_bands_and_leaves_intact_molecules_alone():
    """C54H18 stays intact here: both treatments give its bands. C24H14 is partly stripped: its total power falls to its
    share in the emitting states (the rest is not modelled) and its C-H bands fall against the C-C 6.2 um band (3.3/6.2
    and 11.2/6.2; by less since its catacondensed end rings lose C2H2 too, ``Params.c2h2_loss``)."""
    pop, old = _hydrogenation_pair()
    env = Environment("dim", 1e2, 1e4, 10.0, 500.0, 40000)
    F, _ = pop.band_fluxes(env)
    F0, _ = old.band_fluxes(env)
    assert F[1] == pytest.approx(F0[1], rel=1e-6)
    assert F[0].sum() / F0[0].sum() == pytest.approx(pop.emitting_fractions(env)[0], rel=0.01)
    assert F[0, 0] / F[0, 1] < 0.99 * F0[0, 0] / F0[0, 1] and F[0, 2] / F[0, 1] < 0.99 * F0[0, 2] / F0[0, 1]
    nu = np.linspace(600.0, 3300.0, 2000)
    assert np.allclose(pop.spectra(env, nu)[1], old.spectra(env, nu)[1], rtol=1e-6, atol=0.0)


def test_chain_kernel_balances_every_cut_and_matches_the_least_squares():
    """The exact chain (log recursion, pahchem audit m2) passes no net flux across any cut, to round-off; its numba copy
    is the same; the least squares agrees on the entries it resolves. With the per-molecule and per-H terms too."""
    rng = np.random.default_rng(5)
    for nh0 in (2, 5, 12, 30):
        for i in range(5):
            lh, lh2 = 10 ** rng.uniform(-8, -2, 4), 10 ** rng.uniform(-9, -3, 4)
            k_add = 10 ** rng.uniform(-7, -2)
            extra = (10 ** rng.uniform(-8, -4), 10 ** rng.uniform(-9, -5)) if i % 2 else (0.0, 0.0)
            fast = population._chain_distribution(nh0, nh0 // 3, lh, lh2, k_add, *extra)
            exact = population._chain_exact(*population._chain_rates(nh0, nh0 // 3, lh, lh2, *extra), k_add)
            slow = population._chain_distribution_numpy(nh0, nh0 // 3, lh, lh2, k_add, *extra)
            assert fast.sum() == pytest.approx(1.0) and np.all(fast >= 0)
            np.testing.assert_allclose(fast, exact, rtol=1e-12, atol=0.0)
            kH, kH2 = population._chain_rates(nh0, nh0 // 3, lh, lh2, *extra)
            for m in range(nh0):
                down = fast[m + 1] * (kH[m + 1] + kH2[m + 1]) + (fast[m + 2] * kH2[m + 2] if m + 2 <= nh0 else 0.0)
                assert fast[m] * k_add == pytest.approx(down, rel=1e-10)
            assert fast == pytest.approx(slow, abs=1e-8)


def test_h_loss_values_count_the_h_lost_from_the_parent():
    """``_h_values``: the first loss's (E0, dS), degeneracy N_H, after an even number of H lost from the parent, the
    radical's (degeneracy 1) after an odd one. N_H's parity for an even parent as before; an odd-N_H0 parent (a pi
    radical) starts on the first loss (pahchem audit 2026-11-25, bug 4)."""
    ev, od = (4.41, 12.0), (3.16, 10.0)
    for nh0 in (12, 27):
        for k in range(6):
            nh = nh0 - k
            assert population._h_values(nh, ev, od, nh0 % 2 == 1) == ((ev, nh) if k % 2 == 0 else (od, 1))
    assert population._h_values(12, ev, od) == (ev, 12) and population._h_values(11, ev, od) == (od, 1)


def test_odd_parents_alone_change_their_keys_and_shift_their_super_h_barriers():
    """Only an odd-N_H0 parent carries ``parent_odd`` (basis inputs; response inputs after (weights, True)), so every even
    parent keeps its stored bases and responses; its H2 channel follows the H lost from the parent; its super-H barriers
    are an even parent's one step along, at every charge and in both chemistries."""
    from pycalima.pahchem.baseline import Params

    _, lib = _v400()
    even = next(m for m in lib if m.nh % 2 == 0 and m.nc <= 30)
    odd = next(m for m in lib if m.nh % 2 == 1 and m.nc <= 40)
    p, e_max = Params(loss_products="cold"), 21.5 * population.dos.CM_PER_EV   # the layout without products' sinks
    ie = population._basis_inputs(even, 0, ("draine",), 100.0, e_max, p)
    io = population._basis_inputs(odd, 0, ("draine",), 100.0, e_max, p)
    assert "parent_odd" not in ie and io["parent_odd"] is True
    assert all(not ok for k, (*_, ok) in enumerate(io["ladder"]) if k % 2 == 1)
    for which in ("rec", "aug"):
        re_ = population._response_inputs(even, 0, 100.0, e_max, p, which)
        ro = population._response_inputs(odd, 0, 100.0, e_max, p, which)
        assert len(re_) == 7 and len(ro) == 9 and ro[7] is None and ro[8] is True
        assert population._response_rows(ro) == len(ro[6]) and population._response_rows(re_) == len(re_[6])
    for q in (Params(hydrogen_chain="joint"), Params(hydrogen_chain="joint", superh_chemistry="deep", superh_levels=24)):
        for z in (-1, 0, 1):
            for j in range(20):
                assert population.superh_addition_barrier(j, z, q, True) == population.superh_addition_barrier(j + 1, z, q)
        assert population.superh_addition_barrier(0, 0, q, True) == 0.0        # the radical's first extra H: no barrier


def test_odd_parents_first_extra_h_closes_the_shell():
    """In the joint chain an even parent's first extra H makes a pi radical (IP0 down, the EA up or held), and an odd
    parent's closes the shell (IP0 up, EA down; ``law_shift(parent_odd=True)``); the odd parent's second extra H is a
    radical again, at the parent's thresholds."""
    _, lib = _v400()
    even = next(m for m in lib if m.nh % 2 == 0 and m.nc <= 30 and -1 in m.charges)
    odd = next(m for m in lib if m.nh % 2 == 1 and m.nc <= 40 and -1 in m.charges)
    pop = _joint([even, odd])
    assert pop._threshold_shift(even, even.nh + 1, 0) < 0.0 <= pop._threshold_shift(even, even.nh + 1, -1)
    assert pop._threshold_shift(odd, odd.nh + 1, 0) > 0.0 > pop._threshold_shift(odd, odd.nh + 1, -1)
    assert all(pop._threshold_shift(odd, odd.nh + 2, z) == 0.0 for z in (-1, 0, 1))


def test_deep_loss_grids_pass_the_round_off_guard():
    """A large PAH's responses on the 325 eV grid of hot-gas deposits pass ``deposit_response``'s round-off guard: its
    single-event yields gather up to ~n ulp over the grid's n bins (13107 here), and the guard allows RECURSION_ULPS x
    n x eps. With ROUND_OFF alone, C185H37 (6440) at Z = -1, one H lost (P(H) 1 + 1.2-1.3e-12), raised there and stopped
    the GSD line's hot_k8 run; the allowance stays far below any real error."""
    from dataclasses import replace

    from pycalima.pahchem.baseline import Params

    _, lib = _v400()
    mol = next(m for m in lib if m.name == "C185H37 (6440)")
    p = replace(Params(), hydrogen_chain="joint", hot_gas=True, superh_levels=8, superh_chemistry="deep")
    inp = population._basis_inputs(mol, -1, ("draine",), 100.0, 21.5 * dos.CM_PER_EV, p)
    extras = [inp["extras"][1]] if inp["extras"] else []
    out = population.deposit_response([inp["ladder"][1]], 100.0, tuple(p.h_even), tuple(p.h_odd), tuple(p.h2), extras,
                                      population.HEAT_NODES_EV, parent_odd=bool(inp.get("parent_odd")))
    assert all(0.0 <= v <= 1.0 for row in out for (_, *probs) in row for v in probs)
    n = int(np.floor(population.HEAT_NODES_EV.max() * dos.CM_PER_EV / 200.0)) + 1
    assert population.RECURSION_ULPS * np.finfo(float).eps * n < 2e-11


def _ladder_molecules():
    """A cation-only molecule and one with its anion (N_C >= 50): both take LADDER_STEP_FIT's +1 -> +2 step."""
    return [_library()[0], next(m for m in _library() if -1 in m.charges and m.nc >= 50)]


def test_extend_ladder_reaches_the_cold_limit_with_stand_ins_and_constant_steps():
    """The ladder runs to floor(0.2 N_C) (``impact.coulomb_limit``). The states above the highest computed charge take
    its modes, the computed thresholds stay, and the new ones rise by the last computed step (LADDER_STEP_FIT's for a
    molecule with no computed dication)."""
    from dataclasses import replace

    from pycalima.pahchem import impact

    a, b = population.LADDER_STEP_FIT
    for mol in _ladder_molecules():
        ext = population.extend_ladder(mol)
        z_top = impact.coulomb_limit(mol.nc)
        assert ext.charges == tuple(range(min(mol.charges), z_top + 1))
        assert ext.stand_ins == tuple(range(2, z_top + 1))
        assert all(ext.species[z] is mol.species[1] for z in ext.stand_ins)
        assert all(ext.ionisation_ev[z] == v for z, v in mol.ionisation_ev.items())
        steps = np.diff([ext.ionisation_ev[z] for z in range(0, z_top)])
        assert np.allclose(steps, a + b / np.sqrt(mol.nc))
        assert population.top_threshold(ext) == pytest.approx(ext.ionisation_ev[z_top - 1] + steps[-1])
        assert population.extend_ladder(ext) is ext
    mol = _library()[0]                                    # C22H14: the fit's step is 4.07 eV
    fit = a + b / np.sqrt(mol.nc)
    for ip1, step in ((10.1, 3.6), (9.3, fit)):            # a computed step within LADDER_STEP_TOL, one 31 % off
        dication = replace(mol, species=mol.species | {2: mol.species[1]}, ionisation_ev={0: 6.5, 1: ip1}, _cache={})
        ext = population.extend_ladder(dication)
        assert ext.stand_ins[0] == 3
        assert ext.ionisation_ev[1] == ip1
        assert np.allclose(np.diff([ext.ionisation_ev[z] for z in range(1, max(ext.charges))]), step)
        anion = replace(dication, ionisation_ev={-1: 0.5} | dication.ionisation_ev)    # one step down, the same rule
        assert population.anion_valence_threshold(anion) == pytest.approx(6.5 - step)


def test_extended_ladders_repeat_only_steps_near_the_conductor_fit():
    """Over PAHdb v4.00 every step ``extend_ladder`` repeats lies within LADDER_STEP_TOL of LADDER_STEP_FIT: a molecule's
    computed step where it does (unchanged), the fit's where it does not (audit 2026-11-25, bug 1: C115H29's 0.48 eV
    step reached +16 below 13.6 eV)."""
    from pycalima.pahchem import impact

    _, lib = _v400()
    a, b = population.LADDER_STEP_FIT
    replaced = 0
    for mol in lib:
        top, z_top = max(mol.charges), impact.coulomb_limit(mol.nc)
        if top < 2 or z_top <= top:
            continue
        ext = population.extend_ladder(mol)
        fit = a + b / np.sqrt(mol.nc)
        computed = mol.ionisation_ev[top - 1] - mol.ionisation_ev[top - 2]
        steps = np.diff([ext.ionisation_ev[z] for z in range(top - 1, z_top)])
        assert np.all(np.abs(steps / fit - 1.0) <= population.LADDER_STEP_TOL + 1e-12)
        if abs(computed / fit - 1.0) <= population.LADDER_STEP_TOL:
            assert np.allclose(steps, computed, rtol=1e-12)
        else:
            replaced += 1
    assert replaced > 0


def test_cold_limit_ladder_gives_no_basis_to_states_the_field_cannot_reach():
    """In a field cut at 13.6 eV a state above +1 is live only if every threshold below it is under 13.6 eV (WD01 eq. 22);
    the others hold f = 0 exactly and get no basis. Among the computed charges the balance is the library ladder's (the
    same ratio of neighbours); only the states above them are new. The population maps the caller's molecules to its
    copies."""
    from pycalima.pahchem import fields
    from pycalima.pahchem.baseline import Params

    mols = _ladder_molecules()
    new = population.Population(mols, WINDOWS)
    old = population.Population(mols, WINDOWS, params=Params(charge_ladder="library"))
    env = Environment("cloud", 10.0, 50.0, 10.0 * np.sqrt(100.0) / 1e3, 100.0, None)          # psi = 1e3
    shape = population.field_shape(env)
    f = new.charge_matrix(env)
    for s, m in enumerate(new.library):
        reach = tuple(z for z in m.charges if z < 2 or all(m.ionisation_ev[k] < fields.LYMAN_EV for k in range(1, z)))
        assert new._live_charges(m, shape) == reach and max(reach) < max(m.charges)
        dead = [z for z in m.charges if z not in reach]
        assert np.all(f[s, [z - new.zmin for z in dead]] == 0.0)
        assert all(new._ckey(shape, z, m) not in m._cache for z in dead)
    fo = old.charge_matrix(env)
    assert new.zmin == old.zmin
    for s, m in enumerate(mols):
        i = [z - new.zmin for z in m.charges]
        assert f[s, i[1:]] / f[s, i[:-1]] == pytest.approx(fo[s, i[1:]] / fo[s, i[:-1]], rel=1e-12)
    assert new.basis(mols[1], 1, shape) is new.basis(new.library[1], 1, shape)
    with pytest.raises(ValueError, match="charge_ladder"):
        population.Population(mols, WINDOWS, params=Params(charge_ladder="x"))


def test_compact_state_spectra_hold_every_emitting_state_and_no_unreachable_basis():
    """``spectral_fit.state_table`` and ``molecule_table`` skip the states with f = 0 (``Population._live``) as the
    population's own tables do (each PDRs4All worker otherwise built all of them, serially). The compact state spectra
    (one row per live state with modes) and the deposits the bases do not hold (``deposit_spectra``) give the spectra
    ``molecule_spectra`` sums from the modes (``molecule_table``, with ``deposit_modes``), the band-shape fit's, and so do
    ``Population.spectra`` and the split by charge."""
    from pycalima.pahchem import spectral_fit

    pop = population.Population(_ladder_molecules(), WINDOWS)
    env = Environment("cloud", 10.0, 50.0, 10.0 * np.sqrt(100.0) / 1e3, 100.0, None)          # psi = 1e3
    shape = population.field_shape(env)
    nu = np.linspace(500.0, 3200.0, 50)
    S = spectral_fit.shaped_state_spectra(pop, shape, nu)
    P = spectral_fit.molecule_spectra(pop, env, nu)
    for m in pop.library:
        dead = [z for z in m.charges if z not in pop._live_charges(m, shape)]
        assert dead and all(pop._ckey(shape, z, m) not in m._cache for z in dead)
    assert S.rows.shape[0] < len(pop.library) * len(pop.zs) * population.N_EMITTING / 2
    W = pop.emission_weights(env)
    dP = pop.deposit_spectra(env, nu, band_shape=spectral_fit.BandShape())
    assert dP.any()                                                         # the photoionisation products' heat
    assert env.g0 * S.combine(W) + dP == pytest.approx(P, rel=1e-12)
    w = np.arange(1.0, len(pop.library) + 1.0)
    assert S.by_slot(W, w, len(pop.zs)).sum(axis=0) == pytest.approx(w @ S.combine(W), rel=1e-12)
    # the population's own, with BandShape()'s fixed lines (15 cm^-1 Lorentzians shifted by -15 cm^-1)
    assert pop.spectra(env, nu, fwhm_cm=15.0, shift_cm=-15.0) == pytest.approx(P, rel=1e-12)


def test_highly_charged_states_ionise_only_above_their_threshold_and_conserve_energy():
    """A state whose threshold lies above Y_UNITY_EV ionises from it on, not below: unit yield there (Jochims+96 from it
    with ``yield_euv="continued"``). In an EUV field its non-ionising deposits run above E_DEP on the photon
    nodes (``deposit_grid``), and its IR power is its non-ionising absorption plus the energy each recombination into it
    leaves."""
    from dataclasses import replace

    from pycalima.pahchem import photo
    from pycalima.pahchem.baseline import Params

    pop = population.Population(_ladder_molecules()[1:], WINDOWS, params=Params(loss_products="cold"), cache_dir=_cache_dir())   # sink-free bases
    mol = pop.library[0]
    z = next(z for z in mol.charges[:-1] if mol.ionisation_ev[z] > 25.0)
    th = mol.ionisation_ev[z]
    y = population._yield(mol, z)
    assert np.all(y[population.E_PH < th] == 0.0) and np.all(y[population.E_PH >= th] == 1.0)
    yc = population._yield(mol, z, replace(Params(), yield_euv="continued"))
    np.testing.assert_array_equal(yc, photo.yield_jochims1996(population.E_PH, th))
    shape = population.field_shape(Environment("hii", 1e5, 1.0, 1e2, 1e4, 40000, field_e_max_ev=100.0))
    assert z in pop._live_charges(mol, shape)
    sigma = photo.sigma_uv(mol.nc, z, population.E_PH, pop.p.uv_cross_section)
    grid = population.deposit_grid(population._unit_field(shape), sigma, y)
    assert grid[-1] >= th > population.E_DEP[-1]
    b = pop.basis(mol, z, shape)
    assert b.emitted.sum() + b.rf_power == pytest.approx(b.absorbed + b.recombination, rel=1e-3)


def test_multiphoton_loss_ceiling_rises_until_converged():
    """For the largest PAHs, multiphoton heating at G0 = 1e6 runs past 45 eV (LOSS_E_MAX_EV): there the clamped jumps
    exceed LOSS_OVERFLOW_TOL of the loss rate, so the ceiling rises, and the converged k_H equals that at the cap."""
    from pycalima.pahchem import photo
    from pycalima.pahchem.baseline import Params

    p = Params()
    mol = max(_library(), key=lambda m: m.nc)
    shape = population.field_shape(Environment("pdr", 1e4, 1e4, 1.0, 1000.0, None))
    inp = population._basis_inputs(mol, 0, shape, 100.0, 21.5 * dos.CM_PER_EV, p)
    freqs, a_ein, nh, h2_ok = inp["ladder"][0]
    field1 = population._unit_field(shape)
    sigma = photo.sigma_uv(mol.nc, 0, population.E_PH, p.uv_cross_section)
    e_dep = population.deposit_grid(field1, sigma, inp["yield_"])
    h = population.deposit_spectrum(field1, sigma, inp["yield_"], inp["threshold_ev"], False, None, e_dep)
    cm, E, counts, beta = population._loss_grid(freqs, a_ein, population.LOSS_E_MAX_EV)
    k = population._h_loss_rate(freqs, E, counts, np.rint(cm.energy_cm / (E[1] - E[0])).astype(int), nh, p.h_even,
                                p.h_odd, beta)
    assert not population._loss_converged(cm.steady_state(e_dep, population.K_H_G0_GRID[-1] * h, {"H": k}),
                                          population.LOSS_E_MAX_EV)
    kh, *_ = population._loss_tables(freqs, a_ein, nh, h2_ok, h, p.h_even, p.h_odd, p.h2, e_dep=e_dep)
    kh_cap, *_ = population._loss_tables(freqs, a_ein, nh, h2_ok, h, p.h_even, p.h_odd, p.h2, e_dep=e_dep,
                                        e_max_ev=population.LOSS_E_CAP_EV)
    assert kh == pytest.approx(kh_cap, rel=0.02)
    with pytest.raises(ValueError, match="not converged"):              # unconverged at the cap: an error (audit m5)
        population._loss_converged(cm.steady_state(e_dep, population.K_H_G0_GRID[-1] * h, {"H": k}),
                                   population.LOSS_E_CAP_EV)


def test_anion_valence_threshold_is_one_coulomb_step_down_the_ladder():
    """2 IP(0) - IP(+1) with the molecule's own IP(+1); without one, LADDER_STEP_FIT's step (the one extend_ladder
    gives it), so the library and cold-limit ladders agree; never below the EA."""
    from dataclasses import replace

    mol = next(m for m in _library() if -1 in m.charges and m.nc >= 50 and 1 not in m.ionisation_ev)
    a, b = population.LADDER_STEP_FIT
    th = mol.ionisation_ev
    assert population.anion_valence_threshold(mol) == pytest.approx(max(th[0] - (a + b / np.sqrt(mol.nc)), th[-1]))
    assert population.anion_valence_threshold(population.extend_ladder(mol)) == pytest.approx(
        population.anion_valence_threshold(mol))
    fit = a + b / np.sqrt(mol.nc)
    for step, used in ((0.9 * fit, 0.9 * fit), (0.6 * fit, fit)):     # its own step, unless LADDER_STEP_TOL off the fit
        computed = replace(mol, species=mol.species | {2: mol.species[1]}, ionisation_ev=th | {1: th[0] + step},
                           _cache={})
        assert population.anion_valence_threshold(computed) == pytest.approx(max(th[0] - used, th[-1]))


# -- the joint (Z, N_H) chain (Params.hydrogen_chain = "joint") -------------------------------------------------------------
def _v400_parents(names=("C24H12 (18)", "C54H18 (37)")):
    from pycalima import _paths
    from pycalima._datasets import DatasetUnavailable

    if "v400_parents" not in _CACHE:
        try:
            lib = population.library_v400(cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")
        except DatasetUnavailable:
            pytest.skip("PAHdb v4.00 not installed")
        _CACHE["v400_parents"] = {m.name: m for m in lib}
    return [_CACHE["v400_parents"][n] for n in names]


def _joint(lib, **over):
    from dataclasses import replace

    from pycalima.pahchem.baseline import Params

    return population.Population(lib, WINDOWS, params=replace(Params(), hydrogen_chain="joint", **over))


def test_joint_chain_of_a_single_charge_is_the_charge_averaged_chain():
    """A molecule with one charge state (no charge dynamics, ``charge_ladder = "library"``): with no super-hydrogenated
    states and no threshold shift the joint network is the N_H chain itself, so its steady state is the charge-averaged
    chain's to round-off, over every N_H (the GTH solve against the chain's exact recursion)."""
    from dataclasses import replace

    from pycalima.pahchem.baseline import Params

    mol, = _v400_parents(("C54H18 (37)",))
    one = replace(mol, species={0: mol.species[0]}, uids={0: mol.uids[0]}, ionisation_ev={0: mol.ionisation_ev[0]},
                  ea_ev=None, _cache={})
    base = Params(charge_ladder="library")
    avg = population.Population([one], WINDOWS, params=base)
    joint = population.Population([one], WINDOWS, params=replace(base, hydrogen_chain="joint", superh_levels=0,
                                                                  threshold_shifts="none"))
    for env in (Environment("edge", 1e4, 1e3, 10.0, 100.0, None), Environment("pdr", 1e3, 1e4, 1.4, 100.0, None)):
        pa, = avg._chain_distributions(env)
        pj, = joint._chain_distributions(env)
        assert np.allclose(pj, pa, rtol=1e-9, atol=1e-300)


def test_joint_chain_is_the_charge_averaged_one_where_charge_is_fast():
    """With no super-hydrogenated states and no threshold shift, the joint chain's marginals are the charge-averaged
    chain's where charge exchange is much faster than the hydrogen chemistry (G0 = n_H = 1e3, coronene stripped,
    circumcoronene intact): f(Z | N_H) is then the intact molecule's. Both hold associative detachment of the
    dehydrogenated anions (Demarais+12; the averaged chain since clean-up topic 5a D1, through its dehydrogenated charge
    fractions). At circumcoronene's transition (G0 1e4, n_H 1e3) that moved the averaged chain's intact share from
    0.524 to 0.550, against the joint chain's 0.552 since its dehydrogenated anions also take associative detachment
    alone (clean-up topic 5b, B1; 0.555 with their "as_neutral" addition before)."""
    lib = _v400_parents()
    env = Environment("lit", 1e3, 1e3, 3.0, 100.0, None)
    avg = population.Population(lib, WINDOWS, cache_dir=_cache_dir())
    joint = _joint(lib, superh_levels=0, threshold_shifts="none")
    assert np.allclose(joint.charge_matrix(env), avg.charge_matrix(env), atol=1e-3)
    for pa, pj in zip(avg._chain_distributions(env), joint._chain_distributions(env)):
        assert pj.size == pa.size and np.allclose(pj, pa, atol=1e-3)
    edge = Environment("lit", 1e4, 1e3, 3.0, 100.0, None)
    pa, pj = avg._chain_distributions(edge)[1], joint._chain_distributions(edge)[1]
    assert np.allclose(pj, pa, atol=1e-2)


def test_joint_chain_is_a_normalised_steady_state_with_consistent_marginals():
    """The shares of every molecule sum to 1 and are >= 0; charge_matrix and the hydrogenation marginal are its sums;
    the emission weights hold every share that emits, the super-hydrogenated states in k = 0, or, at a shifted
    threshold, in their own shares (``_superh_states``; clean-up topic 8, M2)."""
    lib = _v400_parents()
    pop = _joint(lib)
    env = Environment("shielded", 1e-2, 1e2, 1.4e-2, 100.0, None)
    f, W = pop.charge_matrix(env), pop.emission_weights(env)
    for s, ((zs, F), mol) in enumerate(zip(pop.joint_fractions(env), pop.library)):
        assert F.shape == (len(zs), mol.nh + pop.p.superh_levels + 1)
        assert np.all(F >= 0.0) and F.sum() == pytest.approx(1.0, abs=1e-12)
        lo = zs[0] - pop.zmin
        assert np.allclose(f[s, lo:lo + len(zs)], F.sum(axis=1), atol=1e-14)
        emit = F[:, mol.nh - min(population.N_EMITTING, mol.nh) + 1:].sum()
        sh = sum(w for s_, _, _, w in pop._superh_states(env) if s_ == s)
        assert W[s].sum() + sh == pytest.approx(emit, abs=1e-12)
    sm = pop.hydrogenation_summary(env)
    assert np.allclose(sm["intact"] + sm["superh"] + sm["dehydrogenated"], 1.0, atol=1e-12)


def test_joint_networks_are_the_joint_chains_own():
    """``joint_networks`` (for the GSD hydrogen tracking): each molecule's network has its live charges and N_H = 0 ...
    N_H0 + superh_levels, its closed-class steady state is ``joint_fractions`` exactly and its H2 formation
    ``hydrogenation_summary``'s "h2" (one source of rates and solve), and the only processes that add H are H addition
    and associative detachment. Scaling those by lambda > 1 raises <N_H> (the closure's direction)."""
    lib = _v400_parents()
    pop = _joint(lib, associative_detachment="all")
    for env in (Environment("shielded", 1e-2, 1e2, 1.4e-2, 100.0, None), Environment("pdr", 1e4, 1e4, 1.4, 100.0, None)):
        nets, jf, h2 = pop.joint_networks(env), pop.joint_fractions(env), pop.hydrogenation_summary(env)["h2"]
        assert len(nets) == len(jf) == len(lib)
        for s, (net, (zs, F)) in enumerate(zip(nets, jf)):
            assert net.charges == tuple(zs) and net.nh_values == tuple(range(F.shape[1]))
            G = net.steady_state_closed()
            assert np.array_equal(G, F)
            assert net.h2_formation_rate(G) == pytest.approx(h2[s], rel=1e-13)
            adds = {p.name for p in net.processes if p.dnh > 0}
            assert adds == {"H addition", "associative detachment"}
            for p in net.processes:
                if p.dnh > 0:
                    p.rate = 3.0 * p.rate
            nh = np.arange(F.shape[1])
            assert net.steady_state_closed().sum(axis=0) @ nh > F.sum(axis=0) @ nh
    with pytest.raises(ValueError, match="joint"):
        population.Population(lib, WINDOWS, cache_dir=_cache_dir()).joint_networks(env)


def test_anion_super_h_barriers_are_the_neutrals_or_with_the_bracket_the_cations():
    """``Params.superh_anion_barriers``: "neutral" (default) gives an anion the neutral's barrier, "cation" (a bracket) the
    cation's, at every step, in both chemistries and for odd parents too; other values are refused."""
    from pycalima.pahchem.baseline import Params

    for chem in ({}, {"superh_chemistry": "deep", "superh_levels": 24}):
        base = Params(hydrogen_chain="joint", **chem)
        bracket = Params(hydrogen_chain="joint", superh_anion_barriers="cation", **chem)
        for odd in (False, True):
            for j in range(20):
                b = lambda q, z: population.superh_addition_barrier(j, z, q, odd)        # noqa: E731
                assert b(base, -1) == b(base, 0) and b(bracket, -1) == b(base, 1) and b(bracket, 0) == b(base, 0)
    with pytest.raises(ValueError, match="superh_anion_barriers"):
        population.superh_addition_barrier(0, -1, Params(hydrogen_chain="joint", superh_anion_barriers="anion"))


def test_associative_detachment_all_follows_the_thermochemistry():
    """With "all" the intact and super-H anions detach by H as exp(-max(EA - D, 0) / kT), D the extra H's binding
    (``superh_e0``, Z = 0): C24H12's (EA 0.5 eV) unchanged, C54H18's (EA ~1.5 eV) endothermic, ~1e-6 at 100 K; the
    dehydrogenated anions (Demarais+12) keep the measured rate."""
    from pycalima.pahchem import chemistry
    from pycalima.pahchem.baseline import Params

    lib = _v400_parents()
    pop = _joint(lib, associative_detachment="all")
    env = Environment("shielded", 1e-2, 1e2, 1.4e-2, 100.0, None)
    ad = population.ASSOCIATIVE_DETACHMENT * env.n_h
    d = population.superh_e0(Params(), 0)
    for mol, net in zip(pop.library, pop.joint_networks(env)):
        rate = next(p for p in net.processes if p.name == "associative detachment").rate[net.charges.index(-1)]
        nh0 = mol.nh
        assert np.allclose(rate[:nh0], ad, rtol=1e-12)
        ea = mol.ionisation_ev[-1] + np.array([pop._threshold_shift(mol, m, -1) for m in range(nh0, rate.size - 1)])
        want = ad * np.exp(-np.maximum(ea - d, 0.0) / (chemistry.KB_EV * env.temperature_k))
        assert np.allclose(rate[nh0:-1], want, rtol=1e-12, atol=0.0)
        if mol.ionisation_ev[-1] > d:
            assert rate[nh0] < 1e-3 * ad
        else:
            assert rate[nh0] == pytest.approx(ad, rel=1e-12)


def test_joint_state_observables_sum_to_the_steady_state_functions():
    """``joint_state_observables`` (for the GSD scoring): one weight per (Z, N_H) state of ``joint_networks``' grid, and
    at F = ``joint_fractions`` sum(W F) is photoelectric_heating, its eps (over "absorbed"), recombination_cooling,
    hydrogenation_summary's "h2" and every destruction_rates entry, which the joint chain computes from them."""
    lib = _v400_parents()
    pop = _joint(lib)
    for env in (Environment("shielded", 1e-2, 1e2, 1.4e-2, 100.0, None), Environment("pdr", 1e4, 1e4, 1.4, 100.0, None)):
        obs, jf, nets = pop.joint_state_observables(env), pop.joint_fractions(env), pop.joint_networks(env)
        gamma, _, eps = pop.photoelectric_heating(env)
        ref = {"heating": gamma, "cooling": pop.recombination_cooling(env)[0], "h2": pop.hydrogenation_summary(env)["h2"],
               **pop.destruction_rates(env)}
        for s, (w, (zs, F), net) in enumerate(zip(obs, jf, nets)):
            assert set(ref) | {"absorbed"} == set(w)
            for name, W in w.items():
                assert W.shape == F.shape == net.shape and np.all(W >= 0.0)
                if name in ref:
                    assert (W * F).sum() == pytest.approx(ref[name][s], rel=1e-12, abs=1e-300), name
            assert gamma[s] / (w["absorbed"] * F).sum() == pytest.approx(eps[s], rel=1e-12)
        assert np.all(ref["carbon"] > 0.0) and np.all(ref["heating"] > 0.0)
    with pytest.raises(ValueError, match="joint"):
        population.Population(lib, WINDOWS, cache_dir=_cache_dir()).joint_state_observables(env)


def test_joint_observables_follow_the_networks_thresholds_and_deposit_shares():
    """Without threshold shifts the heating and cooling weights are the intact states' at every N_H, so the joint
    heating is charge_matrix times ``_pe_stack``; with the DFT ladder (coronene) the CH2 radical N_H0 + 1, whose IP is
    1.3 eV lower, heats more per neutral, the stripped neutral less. A deposit's C2H2 losses (``loss_rates``; coronene,
    with no end rings, has deposit protons only, so C2H2 is 0 here; run without the pericondensed channel of clean-up topic
    6, E2, ``c2h2_peri=None``, whose deep members the formula below does not hold) are taken in its source state's share:
    where F is the product of its marginals, the sum is the charge-averaged chain's (the marginals times
    ``_deposit_losses``)."""
    lib = _v400_parents(("C24H12 (18)",))
    env = Environment("euv", 1e3, 1e2, 1.0, 1e4, 15000, field_e_max_ev=100.0)
    shape = population.field_shape(env)
    flat, dft = _joint(lib, threshold_shifts="none", c2h2_peri=None), _joint(lib, c2h2_peri=None)
    nh0, lo = lib[0].nh, flat.joint_fractions(env)[0][0][0] - flat.zmin
    w, = flat.joint_state_observables(env)
    (zs, F), = flat.joint_fractions(env)
    f = flat.charge_matrix(env)[0]
    G = flat._pe_stack(shape)[0][0]
    assert np.allclose(w["heating"], w["heating"][:, :1]) and np.allclose(w["cooling"], w["cooling"][:, :1])
    assert flat.photoelectric_heating(env)[0][0] == pytest.approx(env.g0 * (f * G).sum() * population.chemistry.EV_ERG,
                                                                  rel=1e-12)
    wd, = dft.joint_state_observables(env)
    n = -dft.zmin - lo
    assert wd["heating"][n, nh0 + 1] > 1.1 * wd["heating"][n, nh0] > 1.1 * wd["heating"][n, 0]
    # the deposits' C2H2 in the source state's own share, against the product of the marginals; the super-hydrogenated
    # states take only their own C2H2 (none by default; clean-up topic 5b, C5), and "Hp" is the network's proton flux
    # (tests/test_pahchem_joint_invariants.py)
    p = F.sum(axis=0)
    h = np.zeros(population.N_EMITTING)
    for k in range(min(population.N_EMITTING, nh0)):
        h[k] = p[nh0 - k]
    product = np.outer(F.sum(axis=1), p)
    weights, = flat._joint_weights(env, bare=False)
    tab = flat._interp_g0(flat._ladders(shape)[2], env.g0)[0]
    dl = flat._deposit_losses(env)
    assert dl[2][0].sum() + dl[3][0].sum() > 0.0
    assert (weights["C2H2"] * product).sum() == pytest.approx(f @ tab @ h + h @ dl[2][0], rel=1e-10, abs=1e-300)


def test_super_hydrogenated_states_fill_in_shielded_gas_and_empty_under_uv():
    """Coronene and circumcoronene: in shielded gas H addition outruns the photo-loss of the extra H and the
    Eley-Rideal abstraction releases H2; under a strong field the extra H go and <N_H>/N_H0 <= 1. With anions adding H
    as neutrals (the bracket "as_neutral"), both fill; with the default "none" (clean-up topic 5b, D1) circumcoronene,
    mostly anionic there, stays near N_H0 (0.004 super-H against 1.000 when its anions add H), coronene fills alike."""
    lib = _v400_parents()
    pop = _joint(lib, anion_h_addition="as_neutral")
    default = _joint(lib).hydrogenation_summary(Environment("shielded", 1e-3, 1e4, 1.4, 100.0, None))
    shielded = pop.hydrogenation_summary(Environment("shielded", 1e-3, 1e4, 1.4, 100.0, None))
    assert default["superh"][0] > 0.9 and default["superh"][1] < 0.1 * shielded["superh"][1]
    lit = pop.hydrogenation_summary(Environment("pdr", 1e4, 1e4, 1.4, 100.0, None))
    assert np.all(shielded["superh"] > 10.0 * lit["superh"]) and np.all(shielded["x"] > 1.0)
    assert np.all(lit["x"] <= 1.0 + 1e-3) and np.all(lit["superh"] < 1e-2)
    assert np.all(shielded["h2"] > 0.0)
    avg = population.Population(lib, WINDOWS, cache_dir=_cache_dir()).hydrogenation_summary(Environment("pdr", 1e4, 1e4, 1.4, 100.0, None))
    assert np.all(np.isfinite(avg["h2"])) and np.all(avg["h2"] >= 0.0)        # photolytic H2 (clean-up topic 5a, E1)


def test_andrews_ip_shift_lowers_the_cation_share_of_the_dehydrogenated_states_only():
    """``threshold_shifts = "andrews16"`` (the joint chain's rule from 2026-11-08): ``ip_shift_per_h`` raises the IPs of
    the dehydrogenated states. Where coronene is stripped and charge is fast, its bare states are less ionised than
    without the shift, while the EA (the anion share) and the super-H states keep the intact thresholds."""
    lib = _v400_parents(("C24H12 (18)",))
    env = Environment("pdr", 1e3, 1e4, 1.4, 100.0, None)
    shifted, flat = _joint(lib, threshold_shifts="andrews16"), _joint(lib, threshold_shifts="none")
    (zs, Fs), = shifted.joint_fractions(env)
    (_, Ff), = flat.joint_fractions(env)
    z = np.array(zs)
    cat = lambda F, j: F[z > 0, j].sum() / F[:, j].sum()                    # noqa: E731
    assert Fs[:, 0].sum() > 0.5 and cat(Fs, 0) < 0.8 * cat(Ff, 0)
    r = shifted._threshold_factors(population.field_shape(env))[0][0]
    nh0 = lib[0].nh
    assert np.all(r[-1 - shifted.zmin] == 1.0)                              # the anion (EA): unshifted
    assert np.all(r[:, nh0:] == 1.0) and np.all(r[-shifted.zmin:, :nh0] <= 1.0)
    assert shifted._attachment_factors(env.temperature_k) == {}


def test_dft_thresholds_of_the_joint_chain():
    """``threshold_shifts = "dft_ladder"`` (the default): every threshold of each N_H follows the Delta-SCF size laws.
    Coronene, stripped where charge is fast: its dehydrogenated anions bind (EA +1.06-1.19 eV), so they detach less and
    the neutrals attach more, and the anion share of the bare states rises; the CH2 radical (N_H0 + 1) ionises more
    (IP0 1.3 eV lower), the super-H anion detaches less. The steady state stays normalised. With the calibrated EA
    (0.48 eV, the default) the unshifted chain already holds a bare anion share ~1e-4, near its sticking ceiling f, so
    the rise is modest (x1.7; x2e7 on PAHdb's 0.11 eV)."""
    lib = _v400_parents(("C24H12 (18)",))
    env = Environment("pdr", 1e3, 1e4, 1.4, 100.0, None)
    dft, flat = _joint(lib), _joint(lib, threshold_shifts="none")
    nh0, a, n = lib[0].nh, -1 - dft.zmin, -dft.zmin
    r = dft._threshold_factors(population.field_shape(env))[0][0]
    att = dft._attachment_factors(env.temperature_k)[0]
    assert np.all(r[a, :nh0] < 1.0) and r[a, nh0] == 1.0 and r[a, nh0 + 1] < 1.0
    assert np.all(att[:nh0] > 1.0) and att[nh0] == 1.0 and att[nh0 + 1] > 1.0
    assert r[n, nh0 + 1] > 1.0 and np.all(r[n, :nh0] < 1.0)
    (zs, Fd), = dft.joint_fractions(env)
    (_, Ff), = flat.joint_fractions(env)
    z = np.array(zs)
    assert Fd.sum() == pytest.approx(1.0, abs=1e-12) and np.all(Fd >= 0.0)
    anion = lambda F: F[z < 0, 0].sum() / F[:, 0].sum()                     # noqa: E731
    assert Fd[:, 0].sum() > 0.5 and anion(Fd) > anion(Ff)


def test_dft_threshold_shifts_ignore_a_calibration_of_the_library():
    """The ladder laws compare the DFT thresholds: a library shifted by ``shift_thresholds`` (CALIBRATED_SHIFTS, by the
    caller or by the population's default calibration) gets the same shift at every N_H, so its calibration is not
    counted twice, and the offsets add up over successive shifts."""
    mol, = _v400_parents(("C24H12 (18)",))
    cal = population.shift_thresholds([mol], population.CALIBRATED_SHIFTS)[0]
    twice = population.shift_thresholds(population.shift_thresholds([mol], {-1: 0.2})[0:1], {-1: 0.17, 0: 0.6})[0]
    assert cal.threshold_offsets[-1] == pytest.approx(0.37) and twice.threshold_offsets[-1] == pytest.approx(0.37)
    pop, pop_cal = _joint([mol]), _joint([cal])
    for m in range(mol.nh + pop.p.superh_levels + 1):
        for z in (-1, 0, 1):
            ref = pop._threshold_shift(mol, m, z)
            assert pop_cal._threshold_shift(cal, m, z) == pytest.approx(ref, abs=1e-12)
            assert pop._threshold_shift(pop._own(mol), m, z) == pytest.approx(ref, abs=1e-12)


def test_a_band_below_the_intact_threshold_still_ionises_the_super_h_neutral():
    """A field band below the intact neutral's IP0 but above its first super-H state's (whose IP0 is lower) ionises that
    state, in ``valence_ionisation_rates`` and in the joint chain (``_threshold_factors``' absolute part). Until
    2026-11-25 such a state took the ratio 1 times the intact state's zero, so band-split fields lost its ionisation. In
    the full field the intact state ionises, and the ratios carry every shift as before (no absolute part)."""
    from pycalima.pahchem.baseline import Environment

    mol, = _v400_parents(("C54H18 (37)",))
    pop = _joint([mol])
    own, i = pop.library[0], -pop.zmin
    nh0 = own.nh
    d1 = pop._threshold_shift(own, nh0 + 1, 0)
    e_cut = float(population.state_threshold(own, 0)) + 0.5 * d1                  # between the two IP0s
    assert d1 < -0.3
    env = Environment("band", 1.0, 1e2, 1.4e-2, 100.0, None, field_powerlaw=1.0, field_e_min_ev=1.0,
                      field_e_max_ev=e_cut)
    shape = population.field_shape(env)
    k = pop.valence_ionisation_rates(shape)[0]
    assert k[i, nh0] == 0.0 < k[i, nh0 + 1]
    net, = pop.joint_networks(env)
    ion = next(q for q in net.processes if q.name == "ionisation (dZ +1)").rate
    zi = list(net.charges).index(0)
    assert ion[zi, nh0] == 0.0 < ion[zi, nh0 + 1] == pytest.approx(env.g0 * k[i, nh0 + 1], rel=1e-12)
    r, a = pop._threshold_factors(("draine",))
    assert not np.any(a[0]) and np.all(pop.valence_ionisation_rates(("draine",))[0][i] > 0.0)


def test_a_shifted_yield_is_zero_below_its_threshold_and_the_law_above():
    """``_shifted_yield``: a state's yield with its threshold shifted by d (the joint chain's N_H) is exactly zero below
    thr + d and Jochims+96 at thr + d above it, for d of either sign, on E_PH and on a fine grid. Where the intact
    threshold lies in a coarse cell of E_PH (13.600001-13.91 eV) and d < 0, the intact yield interpolated at E - d (the
    callers' until 2026-11-30) is non-zero below thr + d, so a field cut at 13.6 eV ionised the state (C196H38 at +5);
    the shifted yield is zero there, and so is its rate."""
    from pycalima.pahchem import photo

    mol, = _v400_parents(("C24H12 (18)",))
    pop = _joint([mol])
    own, p = pop.library[0], pop.p
    for z in (0, 1):                                     # N_C 24: Jochims for both (no Wenzel, no Coulomb window)
        thr = float(population.state_threshold(own, z))
        for d in (0.3, -0.312):
            for E in (population.E_PH, np.linspace(thr - 1.0, thr + 3.0, 40001)):
                y = population._shifted_yield(own, z, p, d, E)
                lab = E < population.Y_UNITY_EV - 1.0
                assert np.all(y[E < thr + d] == 0.0) and np.all(y[E > thr + d + 1e-9] > 0.0)
                np.testing.assert_allclose(y[lab], photo.yield_jochims1996(E[lab], thr + d), rtol=0.0, atol=1e-14)
    # the C196H38 case: a +2 whose intact threshold is 13.731 eV, shifted by -0.086 eV, under Draine's field (to 13.6 eV)
    z, d = 2, -0.086
    cell = population.shift_thresholds([own], {z: 13.731 - float(population.state_threshold(own, z))})[0]
    E = population.E_PH
    assert not np.any((E > 13.600001) & (E < 13.731))                       # inside E_PH's 13.600001-13.91 eV cell
    y = population._shifted_yield(cell, z, p, d)
    interp = np.interp(E - d, E, population._yield(cell, z, p), left=0.0, right=1.0)
    assert np.all(y[E < 13.731 + d] == 0.0) and interp[E == 13.6][0] > 0.0
    sigma = photo.sigma_uv(cell.nc, z, E, p.uv_cross_section)
    field1 = population._unit_field(("draine",))
    assert photo.ionisation_rate(field1, sigma, y, E) == 0.0 < photo.ionisation_rate(field1, sigma, interp, E)


def test_a_step_out_of_the_live_top_extends_the_live_set_and_books_no_explosion():
    """In a field band below the intact cation's IP(+1) but above the lowest of its shifted ones (C24H12 at N_H0+2, 0.31
    eV lower), the joint chain's +1 ionises at those N_H, so +2 is live (``_live``) and their ionisations land on it;
    +2 ionises at no N_H there (IP(+2) ~ 15 eV), so nothing leaves the chain: no Coulomb explosion. Until 2026-11-30 +2
    was not live (the intact thresholds alone decided) and each of those steps was booked as an explosion of the whole
    molecule. The charge-averaged chain, which has no shifts, keeps its live set."""
    from pycalima.pahchem.baseline import Environment

    mol, = _v400_parents(("C24H12 (18)",))
    pop = _joint([mol])
    own, i1 = pop.library[0], 1 - pop.zmin
    nn = own.nh + pop.p.superh_levels + 1
    d = np.array([pop._threshold_shift(own, m, 1) for m in range(nn)])
    ip1 = float(population.state_threshold(own, 1))
    e_cut = ip1 + 0.5 * d.min()                                                  # between the two IP(+1)s
    assert d.min() < -0.3
    env = Environment("band", 10.0, 1e2, 1.4e-2, 100.0, None, field_powerlaw=1.0, field_e_min_ev=1.0,
                      field_e_max_ev=e_cut)
    shape = population.field_shape(env)
    assert pop._live_charges(own, shape) == (-1, 0, 1, 2)
    averaged = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    assert averaged._live_charges(averaged.library[0], shape) == (-1, 0, 1)
    k = pop.valence_ionisation_rates(shape)[0]
    reach = ip1 + d < e_cut
    assert np.all(k[i1, ~reach] == 0.0) and np.all(k[i1, reach] > 0.0) and not np.any(k[i1 + 1])
    net, = pop.joint_networks(env)
    up = sum(q.rate for q in net.processes if q.name.startswith(("ionisation (dZ +1)", "deposit dZ +1")))
    assert up[list(net.charges).index(1), reach] == pytest.approx(env.g0 * k[i1, reach], rel=1e-12)
    assert pop.chain_overflow(env)[0] == 0.0
    (zs, F), = pop.joint_fractions(env)
    assert zs[-1] == 2 and F[-1].sum() > 0.0 and F.sum() == pytest.approx(1.0, abs=1e-12)


def test_population_calibrates_the_pahdb_v400_thresholds_by_default():
    """``Params.threshold_calibration``: "measured" (the default) adds CALIBRATED_SHIFTS to the PAHdb v4.00 molecules
    the caller has not shifted, on copies; "none" keeps the DFT thresholds. A molecule the caller shifted (a scan) and
    one of another source are kept as they are under both, so no threshold is shifted twice."""
    from dataclasses import replace

    from pycalima.pahchem.baseline import Params

    mol, = _v400_parents(("C24H12 (18)",))
    scan = population.shift_thresholds([mol], {0: 0.3})[0]
    dft = population.shift_thresholds([mol], {})[0]                       # the scripts' empty --ip-shift
    other = replace(mol, source="pahdb-v3.20", _cache={})
    lib = [mol, scan, dft, other]
    cal = population.Population(lib, WINDOWS)
    raw = population.Population(lib, WINDOWS, params=replace(Params(), threshold_calibration="none"))
    assert mol.threshold_offsets == {}                                    # the caller's molecule is not modified
    for z, v in mol.ionisation_ev.items():
        dz = population.CALIBRATED_SHIFTS.get(z, 0.0)
        assert cal._own(mol).ionisation_ev[z] == pytest.approx(v + dz)
        assert cal._own(mol).threshold_offsets[z] == pytest.approx(dz)
        assert raw._own(mol).ionisation_ev[z] == v
        for p in (cal, raw):
            assert p._own(scan).ionisation_ev[z] == scan.ionisation_ev[z]
            assert p._own(other).ionisation_ev[z] == v
            assert p._own(dft).ionisation_ev[z] == v
    with pytest.raises(ValueError, match="threshold_calibration"):
        population.Population(lib, WINDOWS, params=replace(Params(), threshold_calibration="nope"))


def test_super_h_loss_rises_with_the_extra_h_and_stays_below_absorption():
    """``superh_loss_table``: the loss of an extra H of N_H0 + j grows with j (path degeneracy j) and never exceeds the
    state's absorption rate (one loss per absorbed photon at most)."""
    from pycalima.pahchem import photo
    from pycalima.pahchem.baseline import Params

    mol, = _v400_parents(("C24H12 (18)",))
    p = Params(hydrogen_chain="joint")
    shape = population.field_shape(Environment("ism", 1.0, 30.0, 0.0042, 100.0, None))
    inp = population._superh_inputs(mol, 0, shape, 100.0, 21.5 * population.dos.CM_PER_EV, p)
    t = population.superh_loss_table(**inp)
    k = t["H"][:, 0]
    assert t["H"].shape == (p.superh_levels, p.superh_levels, population.K_H_G0_GRID.size)
    assert not t["H"][:, 1:].any() and not t["C2H2"].any()            # BaselineModel's: one extra H per photon
    assert np.all(np.diff(k, axis=0) >= 0.0)
    field1 = population._unit_field(shape)
    r_abs = np.trapezoid(population.state_sigma(mol, 0, p) * field1.flux_at(population.E_PH), population.E_PH)
    assert np.all(k <= population.K_H_G0_GRID[None, :] * r_abs * (1.0 + 1e-6))


def test_super_h_tables_round_trip_through_the_disk_cache(tmp_path, monkeypatch):
    """``prepare_superh`` stores each live state's {"H", "C2H2"} table under ``_superh_key`` (SUPERH_VERSION 2: arrays h
    and c, never the one-H k that older code reads from its own v1 files); a fresh population reads them back unchanged
    instead of rebuilding them."""
    from pycalima.pahchem.baseline import Params

    p = Params(hydrogen_chain="joint", superh_levels=2)
    shape = population.field_shape(Environment("ism", 1.0, 30.0, 0.0042, 100.0, None))
    fresh = lambda: next(m for m in population.library_m20(_ascii()) if m.nc <= 24)     # noqa: E731  (no memory cache)
    first = population.Population([fresh()], WINDOWS, params=p, cache_dir=tmp_path)
    first.prepare_superh(shape, workers=1)
    ref = {k: v for k, v in first.library[0]._cache.items() if k[0] == "superh"}
    files = sorted((tmp_path / "superh").glob("*.npz"))
    assert ref and len(files) == len(ref)
    for f in files:
        with np.load(f) as d:
            assert sorted(d.files) == ["c", "h"]
    monkeypatch.setattr(population, "superh_loss_table", lambda **kw: pytest.fail("rebuilt a stored table"))
    second = population.Population([fresh()], WINDOWS, params=p, cache_dir=tmp_path)
    second.prepare_superh(shape, workers=1)
    for k, v in ref.items():
        w = second.library[0]._cache[k]
        assert np.array_equal(v["H"], w["H"]) and np.array_equal(v["C2H2"], w["C2H2"])


def test_deep_super_h_losses_split_each_first_loss_into_its_outcomes():
    """``superh_chemistry = "deep"``: each loss of an extra H leaves its product at E - E0, which may lose again, so a photon
    removes n = 1 ... j of the j extra H. The events' rates sum to the first loss's (BaselineModel's one-H table) at every
    level and G0, and the deeper states lose several per photon; the single-event outcomes of a deposit are a
    distribution. Murga+22's C2H2 channel is off by default and, opt-in, takes its share of the events."""
    from pycalima.pahchem.baseline import Params

    mol, = _v400_parents(("C24H12 (18)",))
    shape = population.field_shape(Environment("ism", 1.0, 30.0, 0.0042, 100.0, None))
    table = lambda **over: population.superh_loss_table(**population._superh_inputs(                # noqa: E731
        mol, 0, shape, 100.0, 21.5 * population.dos.CM_PER_EV, Params(hydrogen_chain="joint", superh_levels=6, **over)))
    one, deep = table(), table(superh_chemistry="deep")
    assert np.allclose(deep["H"].sum(axis=1), one["H"][:, 0], rtol=1e-9, atol=0.0)
    assert not deep["C2H2"].any()
    g = -1
    assert deep["H"][0, 0, g] > 0.0 and np.all(deep["H"][1:, 1:, g].sum(axis=1) > deep["H"][1:, 0, g])
    mean_n = (deep["H"][:, :, g] @ np.arange(1, 7)) / deep["H"][:, :, g].sum(axis=1)
    assert np.all(np.diff(mean_n) > 0.0) and mean_n[-1] > 2.0
    sp = mol.species[0]
    e_cl, Q = population.superh_event_yields(sp.freqs_cm, sp.einstein_a, 6, 1.4, 12.0, population.LOSS_E_MAX_EV, True)
    for j, q in enumerate(Q):
        assert q.shape == (j + 2, e_cl.size) and np.all(q >= 0.0) and np.allclose(q.sum(axis=0), 1.0, atol=1e-12)
    c = table(superh_chemistry="deep", superh_carbon_loss="murga22")
    assert np.all(c["C2H2"][:, g] > 0.0) and np.all(np.diff(c["C2H2"][:, g]) > 0.0)


def test_deep_super_h_barriers_alternate_with_the_cation_magic_numbers():
    """``superh_addition_barrier``: "andrews16" and the first four steps of "deep" are BaselineModel's (0.06 / 0.035 eV on
    the neutral's first and third extra H, none for the cation); above, Boschman+15's alternation, the neutral's on even
    steps and the cation's one H later, with Cazaux+16's DFT on the cation's closed-shell steps +5, +11, +17 (or
    Boschman's there with "boschman15"). Unknown choices and ladders past +24 are refused."""
    from pycalima.pahchem.baseline import Params

    a, d = Params(), Params(superh_chemistry="deep")
    b = Params(superh_chemistry="deep", superh_magic_barriers="boschman15")
    bar = population.superh_addition_barrier
    for j in range(population.SUPERH_KEPT_STEPS):
        for z in (-1, 0, 1):
            assert bar(j, z, d) == bar(j, z, a)
    assert [bar(j, 0, a) for j in range(4)] == [0.06, 0.0, 0.035, 0.0] and bar(6, 0, a) == 0.0
    for j in range(4, 24):
        assert (bar(j, 0, d) > 0.0) == (j % 2 == 0) and bar(j, -1, d) == bar(j, 0, d)
        assert (bar(j, 1, b) > 0.0) == (j % 2 == 1) and bar(j, 2, b) == bar(j, 1, b)
        if j % 2 == 1:
            assert bar(j, 1, b) == bar(j - 1, 0, d)
    assert [bar(j, 1, d) for j in (5, 11, 17)] == [0.11, 0.17, 0.32] and bar(7, 1, d) == bar(7, 1, b)
    with pytest.raises(ValueError, match="superh_chemistry"):
        bar(5, 0, Params(superh_chemistry="boschman"))
    with pytest.raises(ValueError, match="at most 24"):
        population._check_superh(Params(superh_chemistry="deep", superh_levels=25))


def test_deep_super_h_chain_holds_fewer_extra_h_and_its_observables_sum():
    """At the same cap, the deep chemistry (several extra H per photon, Eley-Rideal per extra H) holds coronene and
    circumcoronene less super-hydrogenated in shielded gas than BaselineModel's; its networks carry the multi-H events,
    and ``joint_state_observables`` still sum to the steady-state functions. Murga+22's C2H2 adds to the carbon loss."""
    lib = _v400_parents()
    env = Environment("shielded", 1e-2, 1e2, 1.4e-2, 100.0, None)
    one, deep = _joint(lib), _joint(lib, superh_chemistry="deep")
    x1, xd = one.hydrogenation_summary(env)["x"], deep.hydrogenation_summary(env)["x"]
    assert np.all(xd < x1)
    names = {p.name for p in deep.joint_networks(env)[0].processes}
    assert "photo-loss of 2 extra H" in names and not any("extra H" in p.name for p in one.joint_networks(env)[0].processes)
    murga = _joint(lib, superh_chemistry="deep", superh_carbon_loss="murga22")
    d, dm = deep.destruction_rates(env), murga.destruction_rates(env)
    assert np.all(dm["C2H2"] > d["C2H2"]) and np.all(dm["carbon"] > d["carbon"])
    for pop in (deep, murga):
        ref = {"heating": pop.photoelectric_heating(env)[0], "h2": pop.hydrogenation_summary(env)["h2"],
               **pop.destruction_rates(env)}
        for s, (w, (_, F)) in enumerate(zip(pop.joint_state_observables(env), pop.joint_fractions(env))):
            for name, r in ref.items():
                assert (w[name] * F).sum() == pytest.approx(r[s], rel=1e-12, abs=1e-300), name


def test_loss_model_memo_is_bitwise_and_cuts_the_builds(monkeypatch):
    """Clean-up topic 9, A4: under the default sequential products a deposit response asks for each member's loss
    cascade twice, for its single-event sinks (``_loss_grid``) and for its products' cascade (``SeqCascade``). Built
    with ``_loss_model``'s memo, the responses ("rec" and the heat nodes' "heat" to 320 eV) are bitwise those built with
    every model constructed anew (``deposit_response`` and ``deposit_response_seq``), from fewer constructions; built
    again (the yields' memos cleared), they take every loss cascade from the memo."""
    from pycalima.pahchem import energy_me

    mol = next(m for m in _library() if m.nc <= 24)
    pop = population.Population([mol], WINDOWS)

    class Never(dict):
        def __contains__(self, key):
            return False

    builds = []
    real = energy_me.CascadeModel.__init__

    def counted(self, *a, **k):
        builds.append(a[3] if len(a) > 3 else k.get("de_cm"))
        real(self, *a, **k)
    monkeypatch.setattr(energy_me.CascadeModel, "__init__", counted)

    def build():
        builds.clear()
        population._YIELD_MEMO.clear()
        population._RATE_MEMO.clear()
        out = []
        for w in ("rec", "heat"):
            r = population._build_response(population._response_inputs(mol, 0, pop.de_cm, pop.e_max_cm, pop.p, w))
            out += [[[x[0] for x in row] for row in r], [[x[1:] for x in row] for row in r], r.budget,
                    population._build_response_seq(pop._seq_response_inputs(mol, 0, w))]
        return out, sum(d in (population.LOSS_DE_CM, population.RESPONSE_DE_CM) for d in builds), len(builds)

    with monkeypatch.context() as mp:
        mp.setattr(population, "_LOSS_MODEL_MEMO", Never())
        off, loss_off, n_off = build()
    population._LOSS_MODEL_MEMO.clear()
    on, loss_on, n_on = build()
    again, loss_again, _ = build()
    assert 0 < loss_on < loss_off and n_on - loss_on == n_off - loss_off and loss_again == 0
    assert _same(off, on) and _same(on, again)


def _same(x, y):
    """x and y bitwise alike: arrays, floats, and dicts, lists and tuples of them."""
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(_same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(_same(u, v) for u, v in zip(x, y))
    return np.array_equal(x, y)


def test_byte_lru_evicts_and_rebuilds_identically():
    """Clean-up topic 9, A6: ``_ByteLRU`` keeps the most recently used values within its byte bound (the newest always),
    and a value evicted and rebuilt is identical."""
    m = population._ByteLRU(3 * 800)
    make = lambda i: (np.full(100, float(i)), {"k": np.arange(0)})              # noqa: E731  (800 bytes each)
    for i in range(3):
        m[i] = make(i)
    assert list(m) == [0, 1, 2] and m.nbytes == 2400
    m[0]                                                                         # 0 is now the most recent
    m[3] = make(3)
    assert list(m) == [2, 0, 3] and 1 not in m and m.nbytes == 2400
    m[1] = make(1)
    assert np.array_equal(m[1][0], make(1)[0])
    big = population._ByteLRU(10)
    big["x"] = make(9)
    assert list(big) == ["x"]                                                    # past the bound, but the newest
    del m[1]
    assert m.nbytes == 1600 and m.pop(3)[0][0] == 3.0 and m.nbytes == 800


def test_g0_interpolation_is_a_monotone_cubic_through_the_nodes():
    """Clean-up topic 9, F1 (the user's D3): ``_interp_g0`` is PCHIP in (ln G0, ln k): through every node to 1e-12; a
    table rising with G0 (single photons below, a multiphoton k ~ G0^2 above, the crossover that biased the log-log chord
    high) stays rising on a fine G0 grid and is closer to the exact curve at the midpoints than the chord; G0 = 0 gives
    0, below the grid the first interval's slope continues, and a rate 0 at both nodes stays 0."""
    nodes = population.K_H_G0_GRID
    exact = lambda g: 1e-9 * g + 1e-15 * g ** 2                                 # noqa: E731
    table = np.array([exact(nodes), np.zeros(nodes.size)])
    f = lambda g: population.Population._interp_g0(None, table, g)               # noqa: E731
    assert np.allclose([f(g)[0] for g in nodes], exact(nodes), rtol=1e-12, atol=0.0)
    fine = np.geomspace(nodes[0], nodes[-1], 2001)
    k = np.array([f(g)[0] for g in fine])
    assert np.all(np.diff(k) > 0.0) and all(f(g)[1] == 0.0 for g in fine[::100])
    mid = np.sqrt(nodes[1:] * nodes[:-1])
    cubic = np.abs(np.array([f(g)[0] for g in mid]) / exact(mid) - 1.0)
    chord = np.abs(np.sqrt(exact(nodes[1:]) * exact(nodes[:-1])) / exact(mid) - 1.0)
    assert np.max(cubic) < 0.25 * np.max(chord)
    assert np.all(f(0.0) == 0.0)
    assert f(0.1)[0] == pytest.approx(table[0, 0] * 0.1 ** (np.log(table[0, 1] / table[0, 0]) / np.log(nodes[1])),
                                      rel=1e-12)


def test_response_loss_grids_above_45_ev_take_the_coarser_bin(monkeypatch):
    """Clean-up topic 9, F2 (the user's D4 b): the deposit responses whose loss grid rises above LOSS_E_MAX_EV ("heat",
    to 320 eV) take bins of RESPONSE_DE_CM (400 cm^-1), the others LOSS_DE_CM: a "rec" response, of the neutral and of
    a cation (whose ceiling passes 45 eV: review R3), is bitwise the same under any RESPONSE_DE_CM, and the "heat"
    response's loss probabilities at 400 are within 1 % (absolute 2e-3) of 200's (the scan: P_H <= 0.6 %)."""
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.nc <= 24)
    pop = population.Population([mol], WINDOWS, params=Params(loss_products="cold"))
    assert population.RESPONSE_DE_CM == 400.0 and population._response_loss_de(45.0, True) == population.LOSS_DE_CM
    assert population._response_loss_de(55.0) == population.LOSS_DE_CM
    own = pop.library[0]                                 # its cold-limit ladder: +1 captures at IP(+1 -> +2)
    rec_in = population._response_inputs(own, 1, pop.de_cm, pop.e_max_cm, pop.p, "rec")
    assert population._response_loss_ceiling(max(rec_in[6])) > population.LOSS_E_MAX_EV   # the case R3 found
    assert not population._coarse_response(rec_in)
    out = {}
    for de in (200.0, 400.0):
        monkeypatch.setattr(population, "RESPONSE_DE_CM", de)
        population._YIELD_MEMO.clear()
        population._RATE_MEMO.clear()
        population._LOSS_MODEL_MEMO.clear()
        out[de] = [population._build_response(population._response_inputs(mol, 0, pop.de_cm, pop.e_max_cm, pop.p, w))
                   for w in ("rec", "heat")] + [population._build_response(rec_in)]
    (rec2, heat2, cat2), (rec4, heat4, cat4) = out[200.0], out[400.0]
    assert _same([[x[1:] for x in row] for row in rec2], [[x[1:] for x in row] for row in rec4])
    assert _same([[x[1:] for x in row] for row in cat2], [[x[1:] for x in row] for row in cat4])
    p2, p4 = (np.array([[x[1:] for x in row] for row in r]) for r in (heat2, heat4))
    assert np.all(np.abs(p4 - p2) <= 1e-2 * p2 + 2e-3)


def test_draine_old_star_shapes_are_kept_lru_and_rebuild_bitwise(monkeypatch):
    """Clean-up topic 9, D4: a population keeps the per-shape arrays of the last DRAINE_SHAPES_KEPT old-star Draine
    shapes (one per G0); an evicted shape leaves no key in ``_arrays`` or a molecule's ``_cache``, and a cell whose
    shape comes back gives bitwise what a fresh population gives."""
    monkeypatch.setattr(population, "DRAINE_SHAPES_KEPT", 1)
    mol = next(m for m in _library() if m.nc <= 24)
    cells = [Environment("d", g0, 1e3, 1.0, 100.0, None) for g0 in (10.0, 30.0)]
    shapes = [population.field_shape(e) for e in cells]
    assert shapes[0] != shapes[1] and all(sh[0] == "draine" and len(sh) == 2 for sh in shapes)
    pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    first = pop.band_fluxes(cells[0]), pop.charge_matrix(cells[0])
    pop.band_fluxes(cells[1])
    assert list(pop._draine_shapes) == [shapes[1]]
    for d in (pop._arrays, *(m._cache for m in pop.library)):
        assert not any(isinstance(k, tuple) and any(isinstance(e, tuple) and tuple(e) == shapes[0] for e in k) for k in d)
    pop._charges.clear(); pop._chains.clear(); pop._charges_deh.clear()
    again = pop.band_fluxes(cells[0]), pop.charge_matrix(cells[0])
    fresh = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    want = fresh.band_fluxes(cells[0]), fresh.charge_matrix(cells[0])
    def flat(x):
        return [np.asarray(v) for v in (x.values() if isinstance(x, dict) else x)]
    for a, b, c in zip(first, again, want):
        assert all(np.array_equal(u, v) and np.array_equal(u, w) for u, v, w in zip(flat(a), flat(b), flat(c)))



def _leaves(x):
    if isinstance(x, dict):
        return [v for k in sorted(x, key=repr) for v in [repr(k)] + _leaves(x[k])]
    if isinstance(x, (tuple, list)):
        return [v for e in x for v in _leaves(e)]
    return [np.asarray(x)]


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_map_cells_pool_equals_the_serial_calls_bitwise(start_method):
    """Clean-up topic 9, D3: ``map_cells`` over 12 cells (2 shapes) in 2 workers of a fresh population (forked: its
    memos inherited, empty here; spawned: a population rebuilt from the constructor's arguments) gives bitwise what the
    serial calls give."""
    import multiprocessing as mp

    if start_method not in mp.get_all_start_methods():
        pytest.skip(f"no {start_method} start method here")
    mol = next(m for m in _library() if m.nc <= 24)
    cells = [Environment(f"c{i}", g0, 1e3, n_e, 100.0, ts) for i, (ts, g0, n_e) in
             enumerate((ts, g0, n_e) for ts in (None, 40000) for g0 in (10.0, 100.0, 1e3) for n_e in (0.1, 1.0))]
    serial = population.Population([mol], WINDOWS, cache_dir=_cache_dir()).map_cells(cells, workers=1)
    pooled = population.Population([mol], WINDOWS, cache_dir=_cache_dir()).map_cells(cells, workers=2,
                                                                                    start_method=start_method)
    assert len(pooled) == len(serial) == 12 and all(set(r) == set(population.MAP_CELL_QUANTITIES) for r in pooled)
    for a, b in zip(serial, pooled):
        la, lb = _leaves(a), _leaves(b)
        assert len(la) == len(lb) and all(np.array_equal(u, v) for u, v in zip(la, lb))


def test_spectra_rows_are_stored_and_read_bitwise(tmp_path, monkeypatch):
    """Clean-up topic 9, D1: the rows of ``hydrogenation_state_spectra`` and ``deposit_spectra`` are stored on disk; a
    fresh population reads them without building any and gives bitwise the spectra built without the store, and a run
    killed while storing leaves only *.tmp files."""
    mol = next(m for m in _library() if m.nc <= 24)
    env = Environment("pdr", 1e3, 1e4, 1.0, 500.0, 40000)
    nu = np.linspace(500.0, 3300.0, 561)
    store = tmp_path / "spectra"
    orig = population.Population._spectra_file
    monkeypatch.setattr(population.Population, "_spectra_file", lambda self, *a: store / orig(self, *a).name)

    def run():
        pop = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
        return pop.spectra(env, nu), pop.deposit_spectra(env, nu)

    built = run()
    files = sorted(store.glob("*.npy"))
    assert any(f.name.startswith("hstate-") for f in files) and any(f.name.startswith("deposit-") for f in files)
    with monkeypatch.context() as m:
        m.setattr(population, "_spectra_rows", lambda job: pytest.fail("a stored row was rebuilt"))
        read = run()
    for f in files:                                    # the store against rows built anew, without it
        f.unlink()
    with monkeypatch.context() as m:
        m.setattr(population.Population, "_spectra_file", lambda self, *a: None)
        fresh = run()
    for a, b, c in zip(built, read, fresh):
        assert np.array_equal(a, b) and np.array_equal(a, c)

    def killed(src, dst):
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(population.os, "replace", killed)
        with pytest.raises(KeyboardInterrupt):
            run()
    left = list(store.iterdir())
    assert left and all(f.name.endswith(".tmp.npy") for f in left)


@pytest.mark.parametrize("convention", ["sourced", "sourced_tdep"])
def test_stored_state_rows_of_a_joint_population_are_its_own(tmp_path, monkeypatch, convention):
    """Clean-up topic 9, review R1: a charge-averaged and a joint population sharing one spectra store each read their
    own state-spectra rows (the joint chain's members emit at their shifted thresholds), under a constant and a "tdep"
    convention: the joint rows read after the charge-averaged ones are stored equal those built without a store."""
    from pycalima.pahchem.baseline import Params

    mol = next(m for m in _library() if m.nc <= 24)
    shape = population.field_shape(Environment("pdr", 1e3, 1e4, 1.0, 500.0, 40000))
    nu = np.linspace(500.0, 3300.0, 561)
    orig = population.Population._spectra_file
    monkeypatch.setattr(population.Population, "_spectra_file",
                        lambda self, *a: None if (f := orig(self, *a)) is None else tmp_path / f.name)
    joint = Params(hydrogen_chain="joint", superh_levels=0)

    def rows(params):
        pop = population.Population([mol], WINDOWS, params=params, cache_dir=_cache_dir(), band_convention=convention)
        return pop, np.asarray(pop.hydrogenation_state_spectra(shape, nu).rows)

    _, ca = rows(Params())
    pop, shared = rows(joint)
    assert any(d for z in pop._live_charges(pop.library[0], shape) for d in pop._member_shifts(pop.library[0], z))
    with monkeypatch.context() as m:
        m.setattr(population.Population, "_spectra_file", lambda self, *a: None)
        _, fresh = rows(joint)
    assert np.array_equal(shared, fresh) and not np.array_equal(shared, ca)
