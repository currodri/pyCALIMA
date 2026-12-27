"""Band conventions (``pahchem.band_conventions``): profiles, window fractions, emission-temperature shares.

The library tests need PAHdb v3.20 ($CALIMA_PAHDB_DIR) and skip without it; the others run anywhere.
"""

import numpy as np
import pytest

from pycalima.pahchem import band_conventions as bc
from pycalima.pahchem import population
from pycalima.pahchem.baseline import Environment

WINDOWS = {"3.3": (3.2, 3.36), "6.2": (6.0, 6.6), "11.0": (10.9, 11.1), "11.2": (11.1, 11.8), "12.7": (12.3, 13.1)}
FREQS = np.array([3050.0, 1610.0, 1300.0, 1150.0, 908.0, 890.0, 845.0, 790.0, 500.0])


def _cache_dir():
    """The session's shared table cache (``v400_records.cache_dir``, clean-up topic 9, A1)."""
    import v400_records

    return v400_records.cache_dir()


def _numeric_window(freqs, strength, shift, fwhm, eta, lo_um, hi_um, local):
    grid = np.arange(100.0, 6000.0, 0.02)
    s = bc.line_spectrum(freqs, strength, grid, shift, fwhm, eta)
    m = (grid >= 1e4 / hi_um) & (grid <= 1e4 / lo_um)
    flux = s[m].sum() * 0.02
    if local:
        lam = 1e4 / grid[m]
        f1, f2 = np.interp([1e4 / lo_um, 1e4 / hi_um], grid, s)
        flux -= ((f1 + (f2 - f1) * (lam - lo_um) / (hi_um - lo_um)).sum() * 0.02)
    return flux


@pytest.mark.parametrize("local", [False, True])
def test_lorentzian_window_matrix_equals_the_legacy_band_matrix(local):
    loc = tuple(WINDOWS) if local else ()
    M = bc.window_matrix(FREQS, WINDOWS, loc, np.full(FREQS.size, -15.0), 15.0, 1.0)
    assert np.allclose(M, population._band_matrix(FREQS, WINDOWS, loc), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("eta", [1.0, 0.562, 0.0])
def test_window_matrix_equals_the_numeric_integral_of_the_lines(local, eta):
    rng = np.random.default_rng(1)
    strength = rng.uniform(0.2, 2.0, FREQS.size)
    shift = rng.uniform(-20.0, 5.0, FREQS.size)
    fwhm = rng.uniform(3.0, 30.0, FREQS.size)
    loc = tuple(WINDOWS) if local else ()
    M = bc.window_matrix(FREQS, WINDOWS, loc, shift, fwhm, eta)
    for b, (lo, hi) in WINDOWS.items():
        got = strength @ M[:, list(WINDOWS).index(b)]
        assert got == pytest.approx(_numeric_window(FREQS, strength, shift, fwhm, eta, lo, hi, local), rel=3e-3, abs=1e-5)


@pytest.mark.parametrize("eta", [1.0, 0.5, 0.0])
def test_lines_integrate_to_their_strength(eta):
    grid = np.arange(-2e5, 2e5, 0.05)
    s = bc.line_spectrum([0.0], [2.5], grid, 0.0, 8.0, eta)
    assert s.sum() * 0.05 == pytest.approx(2.5, rel=2e-4)


def test_named_conventions_and_validation():
    assert bc.get("legacy") is bc.LEGACY and bc.get(bc.SOURCED) is bc.SOURCED
    with pytest.raises(ValueError):
        bc.get("nope")
    with pytest.raises(ValueError):
        bc.BandConvention("x", kind="other")
    with pytest.raises(ValueError):
        bc.BandConvention("x", t_map="other")
    assert bc.BandConvention("q", t_map=("factor", 0.5)).t_classical(FREQS, 800.0) == pytest.approx(400.0)


def test_energy_matching_has_the_low_temperature_plateau_and_the_classical_limit():
    T = np.array([25.0, 100.0, 300.0, 800.0, 3000.0, 3e4])
    tc = bc.classical_temperature(FREQS, T)
    assert np.all(np.diff(tc) > 0.0) and np.all(tc < T)
    assert tc[0] < 1e-3 * T[0]                       # the modes freeze out: no shift at low T
    zero_point = FREQS.sum() / 2.0 / (FREQS.size * 0.6950348)
    assert tc[-1] == pytest.approx(T[-1] - zero_point, rel=1e-3)   # E_vib -> s k T - sum(h nu)/2


def test_sourced_lines_follow_the_class_laws():
    """Cold: the v4.00 positions (solos +3 cm^-1); hot: red shifts and broader lines; CH a pseudo-Voigt."""
    cls = bc.mode_classes(FREQS)
    sh0, fw0, eta = bc.SOURCED_TDEP.lines_at(FREQS, 96, 0, 0.0, 0.0)
    assert np.all(sh0[cls == bc.SOLO] == 3.0) and np.all(sh0[cls != bc.SOLO] == 0.0)
    t = 800.0
    sh, fw, _ = bc.SOURCED_TDEP.lines_at(FREQS, 96, 0, t, bc.classical_temperature(FREQS, t))
    laws = cls != bc.OTHER
    assert np.all(sh[laws] - sh0[laws] <= 0.0) and np.all(fw[laws] > fw0[laws])
    moving = np.isin(cls, (0, 1, 2, 3, bc.SOLO, 5))     # Mai's trio/quartet slope is 0 at N_C 80-130
    assert np.all(sh[moving] - sh0[moving] < 0.0)
    assert eta[cls == 0][0] == pytest.approx(0.562) and np.all(eta[cls != 0] == 1.0)
    cation = bc.BandConvention("c", cation_solo_offset_cm=7.0).lines_at(FREQS, 96, 1, 0.0, 0.0)[0]
    assert np.all(cation[cls == bc.SOLO] == 10.0) and np.all(cation[cls != bc.SOLO] == 0.0)
    # the constant convention is the T-dependent one at the class's T_REP
    shc, fwc, _ = bc.SOURCED.constant_lines(FREQS, 96, 0)
    T = np.array([bc.SOURCED.t_rep(c, 96) for c in cls])
    shr, fwr, _ = bc.SOURCED_TDEP.lines_at(FREQS, 96, 0, T, bc.classical_temperature(FREQS, T))
    assert np.allclose(shc, shr) and np.allclose(fwc, fwr)


def test_class_temperature_shares_are_normalised_per_class():
    rng = np.random.default_rng(2)
    X = rng.uniform(0.0, 1.0, (FREQS.size, 40))
    T = np.linspace(50.0, 1500.0, 40)
    W = bc.class_temperature_shares(FREQS, X, T)
    present = np.unique(bc.mode_classes(FREQS))
    assert np.allclose(W[present].sum(axis=1), 1.0)
    assert np.all(W[[c for c in range(bc.N_CLASSES) if c not in present]] == 0.0)


def test_tdep_window_matrix_at_one_temperature_is_the_window_matrix_there():
    W = np.zeros((bc.N_CLASSES, bc.T_MID.size))
    t = 20
    W[:, t] = 1.0
    M = bc.tdep_window_matrix(bc.SOURCED_TDEP, FREQS, 54, 0, WINDOWS, (), W)
    sh, fw, et = bc.SOURCED_TDEP.lines_at(FREQS, 54, 0, bc.T_MID[t], bc.classical_temperature(FREQS, bc.T_MID[t]))
    assert np.allclose(M, bc.window_matrix(FREQS, WINDOWS, (), sh, fw, et))


def test_tdep_spectrum_is_the_per_bin_loop_to_round_off():
    """Clean-up topic 9, D2: ``tdep_spectrum`` (every kept bin of a class in one ``line_spectrum``) is the per-bin loop
    it replaced to 1e-13 of the spectrum's peak at every grid point, and conserves the power to 1e-14: shares spread
    over every bin, one class without shares (the constant lines) and bins below ``min_share`` folded."""
    rng = np.random.default_rng(9)
    f = np.concatenate([FREQS, rng.uniform(500.0, 3100.0, 60)])
    strength = rng.uniform(0.1, 1.0, f.size)
    W = rng.uniform(0.0, 1.0, (bc.N_CLASSES, bc.T_MID.size)) ** 4
    W[bc.mode_classes(f)[0]] = 0.0
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-300)
    grid = np.arange(400.0, 3400.0, 0.5)

    def loop(conv, min_share=1e-4):
        cls, t_cl, out = bc.mode_classes(f), conv.t_classical(f, bc.T_MID), np.zeros(grid.size)
        for c in np.unique(cls):
            m, w = cls == c, W[c]
            keep = np.flatnonzero(w >= min_share * w.max()) if w.max() > 0 else np.zeros(0, int)
            if keep.size == 0:
                sh, fw, et = conv.constant_lines(f, 54, 1)
                out += bc.line_spectrum(f[m], strength[m], grid, sh[m], fw[m], et[m])
                continue
            ww = np.zeros(keep.size)
            np.add.at(ww, np.abs(np.arange(w.size)[:, None] - keep[None, :]).argmin(axis=1), w)
            for t, share in zip(keep, ww):
                sh, fw, et = conv.lines_at(f[m], 54, 1, bc.T_MID[t], t_cl[t])
                out += bc.line_spectrum(f[m], share * strength[m], grid, sh, fw, et)
        return out

    new, old = bc.tdep_spectrum(bc.SOURCED_TDEP, f, strength, 54, 1, grid, W), loop(bc.SOURCED_TDEP)
    assert np.max(np.abs(new - old)) <= 1e-13 * old.max()
    assert abs(new.sum() / old.sum() - 1.0) <= 1e-14


def test_bin_temperatures_tilt_where_the_count_overflows():
    """Clean-up topic 8, G2: a large PAH on a high-energy grid (534 modes to 60 eV, where the plain state count
    overflows float64) gets microcanonical bin temperatures from the tilted count, rising with E and within 2 % of the
    canonical one at the top; on a grid where the plain count fits they are the untilted ones, bitwise."""
    from pycalima.pahchem import dos

    f = np.linspace(60.0, 3100.0, 534)
    e = np.arange(0.0, 60.0 * dos.CM_PER_EV, 100.0)
    assert dos.count_tilt(f, e[-1] + 200.0, 2.0) > 0.0                    # the plain count overflows here
    T = bc.bin_temperatures(f, e)
    assert np.all(np.diff(T[1:]) > 0.0)
    assert T[-1] == pytest.approx(dos.canonical_temperature(f, e[-1:])[0], rel=0.02)
    small = np.arange(0.0, 5.0 * dos.CM_PER_EV, 100.0)
    assert dos.count_tilt(f, small[-1] + 200.0, 2.0) == 0.0                 # where it fits: the untilted count, as before
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        E, c = dos.beyer_swinehart(f, small[-1] + 200.0, 2.0)
        ref = np.interp(small, E, dos.microcanonical_temperature(E, dos.smoothed_log_density(E, c, 200.0)))
    np.testing.assert_array_equal(bc.bin_temperatures(f, small)[1:], ref[1:])


# -- with the library -------------------------------------------------------------------------------------
def _molecule():
    from pycalima._datasets import DatasetUnavailable
    from pycalima.pahchem import ames_suite

    try:
        path = ames_suite.ascii_path()
    except DatasetUnavailable:
        pytest.skip("PAHdb v3.20 not installed (calima-fetch-data import pahdb-theoretical-v3-20 ...)")
    return next(m for m in population.library_m20(path) if m.name == "C54H18 (37)")


def test_default_population_is_the_sourced_tdep_convention():
    """Clean-up topic 8, G2 (the user's D3a): the default band convention is "sourced_tdep" (``band_conventions.DEFAULT``;
    "legacy" until then): the default population's bands and spectra are bitwise those of an explicit sourced_tdep one."""
    mol = _molecule()
    env = Environment("test", 1e4, 5e4, 10.0, 500.0, 40000)
    shape = population.field_shape(env)
    a = population.Population([mol], WINDOWS, cache_dir=_cache_dir())
    b = population.Population([mol], WINDOWS, band_convention="sourced_tdep", cache_dir=_cache_dir())
    assert bc.DEFAULT == "sourced_tdep" and a.band_convention is bc.SOURCED_TDEP
    assert np.array_equal(a._hydrogenation_bands(shape), b._hydrogenation_bands(shape))
    nu = np.arange(600.0, 3300.0, 1.0)
    assert np.array_equal(a.state_spectra(shape, nu), b.state_spectra(shape, nu))


def test_legacy_bracket_is_the_lorentzian_of_the_members():
    """The "legacy" bracket (the default until clean-up topic 8, G2): each state's spectrum is its members' modes as
    Lorentzians of FWHM 15 cm^-1 shifted -15 cm^-1 (``emission.spectrum``)."""
    mol = _molecule()
    env = Environment("test", 1e4, 5e4, 10.0, 500.0, 40000)
    shape = population.field_shape(env)
    a = population.Population([mol], WINDOWS, band_convention="legacy", cache_dir=_cache_dir())
    nu = np.arange(600.0, 3300.0, 1.0)
    bas = a.basis(mol, 0, shape)
    # the intact member's own lines and, under the default sequential products (clean-up topic 8, E1/E2), its products'
    want = sum(population.emission.spectrum(f_, e_, nu, 15.0, -15.0) for f_, e_ in a._member_modes(bas)[0])
    assert np.allclose(a.state_spectra(shape, nu)[0, -a.zmin], want, rtol=1e-12, atol=0.0)


def test_tdep_window_memo_is_bitwise_the_unmemoised_path(monkeypatch):
    """Clean-up topic 8, G2: ``Population._window_matrix`` memoises the "tdep" matrices (per shape, the last TDEP_WINDOW_SHAPES); the band
    fluxes of two cells of a shape and of a cell of another shape are bitwise those built with the memo bypassed, the
    matrices are built once per state and mode set, and a new shape joins the memo (clean-up topic 9, A6)."""
    mol = _molecule()
    cells = [Environment("a", 1e4, 5e4, 10.0, 500.0, 40000), Environment("b", 3e3, 1e4, 3.0, 300.0, 40000),
             Environment("c", 1e4, 5e4, 10.0, 500.0, 25000)]
    memo = population.Population([mol], WINDOWS, band_convention="sourced_tdep")
    calls = []
    build = bc.tdep_window_matrix
    monkeypatch.setattr(bc, "tdep_window_matrix",
                        lambda *a: calls.append((next(reversed(memo._tdep_windows)), a[3], a[1].tobytes())) or build(*a))
    got = [memo.band_fluxes(e)[0] for e in cells]
    assert len(calls) == len(set(calls)) and next(reversed(memo._tdep_windows)) == population.field_shape(cells[2])
    assert len(memo._tdep_windows) == 2                    # topic 9, A6: the earlier shape is kept too

    plain = population.Population([mol], WINDOWS, band_convention="sourced_tdep")

    def unmemoised(self, mol_, z, shape, freqs, shift=0.0):
        return build(self.band_convention, freqs, mol_.nc, z, self.windows, self.local,
                     self.temperature_shares(mol_, z, shape, shift))
    monkeypatch.setattr(population.Population, "_window_matrix", unmemoised)
    for e, g in zip(cells, got):
        assert np.array_equal(plain.band_fluxes(e)[0], g)


@pytest.mark.parametrize("name", ["sourced", "sourced_tdep"])
def test_band_conventions_conserve_the_emitted_energy(name):
    """A window over the whole spectrum holds every state's IR power, as for the legacy lines."""
    mol = _molecule()
    env = Environment("test", 1e4, 5e4, 10.0, 500.0, 40000)
    pop = population.Population([mol], {"all": (1.0, 1e4)}, band_convention=name, cache_dir=_cache_dir())
    for z in mol.charges:
        b = pop.basis(mol, z, population.field_shape(env))
        absorbed = env.g0 * (b.absorbed + b.recombination)
        assert pop.state_band_fluxes(mol, z, env)[0] + env.g0 * b.rf_power == pytest.approx(absorbed, rel=0.01)


def test_emission_temperature_shares_are_normalised_and_order_the_classes():
    mol = _molecule()
    env = Environment("test", 1e4, 5e4, 10.0, 500.0, 40000)
    pop = population.Population([mol], WINDOWS, band_convention="sourced_tdep", cache_dir=_cache_dir())
    shape = population.field_shape(env)
    for z in mol.charges:
        W = pop.temperature_shares(mol, z, shape)
        rows = W.sum(axis=1)
        assert np.all(np.isclose(rows, 1.0) | (rows == 0.0))
        t_mean = W[rows > 0] @ bc.T_MID
        assert np.all((t_mean > 100.0) & (t_mean < 3000.0))
        # the CH stretches leave the hottest bins (they emit early in the cascade), the oop modes the coolest
        assert (W[0] @ bc.T_MID) > (W[4:7].sum(axis=0) / max(W[4:7].sum(), 1e-300) @ bc.T_MID)
