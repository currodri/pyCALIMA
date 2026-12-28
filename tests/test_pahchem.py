"""pahchem: method cards and the gates of the benchmark ladder.

A method card records the inputs of a published PAH model. The invariants here
keep the cards honest: every number names where in the paper it comes from,
and every card cites a bibliography entry that exists.
"""

from __future__ import annotations

import re
from importlib import resources
from pathlib import Path

import pytest
from _gates import record_gate

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

CARDS = sorted(
    p for p in resources.files("pycalima.pahchem").joinpath("method_cards").iterdir()
    if p.name.endswith(".toml")
)
REFS_BIB = Path(__file__).resolve().parents[1] / "docs" / "refs.bib"
REQUIRED_SECTIONS = {"card", "species", "dissociation", "targets"}
NUMERIC_KEYS = {"value", "E_act", "efficiency"}


def _load(card):
    with card.open("rb") as fh:
        return tomllib.load(fh)


def _inline_tables(node, path=()):
    """Yield (path, table) for every table holding a number to be sourced."""
    if isinstance(node, dict):
        if NUMERIC_KEYS & node.keys():
            yield path, node
        for key, value in node.items():
            yield from _inline_tables(value, path + (key,))


def test_there_are_method_cards():
    assert {c.name for c in CARDS} >= {"andrews16.toml", "montillaud13.toml"}


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c.name)
def test_card_has_required_sections(card):
    data = _load(card)
    assert REQUIRED_SECTIONS <= data.keys(), REQUIRED_SECTIONS - data.keys()
    assert data["card"]["citation"]


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c.name)
def test_card_bib_key_is_in_the_bibliography(card):
    key = _load(card)["card"]["bib_key"]
    assert re.search(r"@\w+\{" + re.escape(key) + ",", REFS_BIB.read_text())


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c.name)
def test_every_number_has_a_source_and_confidence(card):
    tables = list(_inline_tables(_load(card)))
    assert tables
    for path, table in tables:
        where = ".".join(path)
        assert table.get("source"), f"{card.name}: {where} has no source"
        assert table.get("confidence") in {"A", "B", "C", "D", "E"}, (
            f"{card.name}: {where} has no A-E confidence")


# ===========================================================================
# M1: statistical mechanics (level 0 of the benchmark ladder)
# ===========================================================================

import numpy as np

from pycalima.pahchem import dos
from pycalima.pahchem.molecule import CH_STRETCH_CM, PAHSpecies


def _random_modes(n, seed=0):
    """Incommensurate frequencies spread like a PAH's, 50-3100 cm^-1."""
    rng = np.random.default_rng(seed)
    return np.sort(np.exp(rng.uniform(np.log(50.0), np.log(3100.0), n)))


@pytest.fixture
def pah_states(model_data):
    states = model_data / "PAH_states"
    if not (states / "C54H18_0.dat").exists():
        pytest.skip("model_data/PAH_states/ has no PAHdb mode files")
    return states


def _anion(states, formula):
    """The PAHdb anion modes the statistical neutral sticking needs."""
    path = states / f"{formula}_-1.dat"
    if not path.exists():
        pytest.skip(f"model_data/PAH_states/ has no {path.name}")
    return PAHSpecies.from_states_file(path)


@pytest.mark.parametrize("freqs", [
    [1000],
    [300, 410, 520, 777, 900, 1013, 1250, 1600],
    [150, 150, 150, 433, 433, 1200, 1201, 2999, 3001, 3050],
])
def test_beyer_swinehart_equals_direct_count(freqs):
    """With frequencies on the grid, the two counts must agree exactly."""
    e_bs, c_bs = dos.beyer_swinehart(freqs, 6000.0)
    e_dc, c_dc = dos.direct_count(freqs, 6000.0)
    assert np.array_equal(e_bs, e_dc)
    assert np.array_equal(c_bs, c_dc)


@pytest.mark.parametrize("beta", [0.0, 1e-4])
def test_beyer_swinehart_memo_gives_the_fresh_count(monkeypatch, beta):
    """The memo's counts (any grid from the longest computed: a shorter grid is its exact prefix) equal a fresh count
    bit for bit, with and without the tilt; what it returns is a copy, and it stays within BS_MEMO_BYTES."""
    from collections import OrderedDict

    monkeypatch.setattr(dos, "_BS_MEMO", OrderedDict())
    f = _random_modes(40)
    long_e, long_c = dos.beyer_swinehart(f, 30000.0, 2.0, beta)
    for e_max in (30000.0, 12345.0, 3001.0):
        e, c = dos.beyer_swinehart(f, e_max, 2.0, beta)
        n = c.size
        assert n == int(np.floor(e_max / 2.0)) + 1 and np.array_equal(e, long_e[:n])
        assert np.array_equal(c, dos._bs_counts(dos._frequencies(f), n, 2.0, beta))
    c[:] = -1.0                                                       # a caller's change does not reach the memo
    assert np.array_equal(dos.beyer_swinehart(f, 30000.0, 2.0, beta)[1], long_c)
    assert len(dos._BS_MEMO) == 1
    monkeypatch.setattr(dos, "BS_MEMO_BYTES", long_c.nbytes + 1)
    dos.beyer_swinehart(f + 1.0, 30000.0, 2.0, beta)                  # another state: the oldest goes
    assert len(dos._BS_MEMO) == 1 and sum(v.nbytes for v in dos._BS_MEMO.values()) <= dos.BS_MEMO_BYTES


def test_whitten_rabinovitch_density_is_derivative_of_sum():
    """Holds to 3 %: the published piecewise w(E') has a derivative jump at
    E' = 1 (measured 2.6 % there), and is smooth elsewhere."""
    f = _random_modes(30)
    E = np.linspace(0.5, 4.0, 3001) * 0.5 * f.sum()
    log_sum, log_rho = dos.whitten_rabinovitch(f, E)
    numeric = np.log(np.gradient(np.exp(log_sum - log_sum[0]), E)) + log_sum[0]
    away = np.abs(E / (0.5 * f.sum()) - 1.0) > 0.05
    assert np.max(np.abs(log_rho - numeric)[2:-2]) < 0.03
    assert np.max(np.abs(log_rho - numeric)[2:-2][away[2:-2]]) < 0.005


def test_whitten_rabinovitch_within_3_percent_above_zpe_for_30_modes():
    """Measured 2.2 % at E = E_z for PAH-like (50-3100 cm^-1) frequencies."""
    f = _random_modes(30)
    ez = 0.5 * f.sum()
    E, counts = dos.beyer_swinehart(f, 4.0 * ez)
    N = np.cumsum(counts)
    for frac in (1.0, 2.0, 3.9):
        i = int(frac * ez)
        log_sum, _ = dos.whitten_rabinovitch(f, E[i])
        assert abs(np.exp(log_sum - np.log(N[i])) - 1.0) < 0.03, frac


@pytest.mark.parametrize("T", [50.0, 300.0, 1000.0, 5000.0])
def test_canonical_temperature_inverts_thermal_energy(T):
    f = _random_modes(60)
    assert dos.canonical_temperature(f, dos.thermal_energy(f, T)) == pytest.approx(T, rel=1e-8)


def test_species_rejects_a_mode_count_other_than_3n_minus_6():
    with pytest.raises(ValueError, match="3N-6"):
        PAHSpecies(nc=24, nh=12, charge=0, freqs_cm=np.ones(100))


def test_species_loads_pahdb_states_file(pah_states):
    sp = PAHSpecies.from_states_file(pah_states / "C54H18_0.dat")
    assert (sp.nc, sp.nh, sp.charge, sp.n_modes) == (54, 18, 0, 210)
    assert sp.formula == "C54H18"
    assert 1.0 < sp.zpe_cm / dos.CM_PER_EV < 20.0


@pytest.mark.parametrize("name, tolerance", [("C24H12_0.dat", 0.04), ("C54H18_0.dat", 0.10)])
def test_whitten_rabinovitch_error_grows_with_mode_count(pah_states, name, tolerance):
    """Measured: -3 % (C24H12) and -9 % (C54H18) at E = E_z, so WR is a check,
    not the production state count. A larger error means a regression."""
    sp = PAHSpecies.from_states_file(pah_states / name)
    E, counts = dos.beyer_swinehart(sp.freqs_cm, 2.0 * sp.zpe_cm)
    N = np.cumsum(counts)
    for frac in (1.0, 2.0):
        i = int(frac * sp.zpe_cm)
        log_sum, _ = dos.whitten_rabinovitch(sp.freqs_cm, E[i])
        assert abs(np.exp(log_sum - np.log(N[i])) - 1.0) < tolerance, frac


@pytest.mark.parametrize("name", ["C24H12_0.dat", "C54H18_0.dat", "C96H24_0.dat"])
def test_microcanonical_temperature_tends_to_canonical(pah_states, name):
    """T_micro / T_can - 1 = O(1/s); classically exactly 1/(s-1).

    Measured: within 3 % from 1 eV up, with s (T_micro/T_can - 1) falling
    monotonically to 1.1-1.3 at 20 eV.
    """
    sp = PAHSpecies.from_states_file(pah_states / name)
    s = sp.n_modes
    E, counts = dos.beyer_swinehart(sp.freqs_cm, 21.0 * dos.CM_PER_EV)
    T_micro = dos.microcanonical_temperature(E, dos.smoothed_log_density(E, counts, 200.0))
    rel = []
    for e_ev in (1.0, 2.0, 5.0, 10.0, 20.0):
        i = int(e_ev * dos.CM_PER_EV)
        rel.append(T_micro[i] / dos.canonical_temperature(sp.freqs_cm, E[i]) - 1.0)
    rel = np.array(rel)
    assert np.all((rel > 0.0) & (rel < 0.03)), rel
    assert np.all(np.diff(rel) < 0), rel                # approaches the limit from above
    assert 0.8 < s * rel[-1] < 1.5, s * rel


def test_thermal_energy_matches_tielens_table_per_mode(pah_states):
    """Tielens (2005) E-T relation for circumcoronene is energy per mode.

    The legacy pah_temperature.py scaled it by N_C (54) instead of the number
    of modes (210). Measured: U(T)/(3N-6) is 1-12 % below the table (it was
    2-7 % with the legacy loader's double-scaled frequencies, 2.1 % too low).
    """
    from pycalima._paths import get_external_data_path

    sp = PAHSpecies.from_states_file(pah_states / "C54H18_0.dat")
    table = np.loadtxt(get_external_data_path(
        "E-Trelation_neutral_circumcoronene_Tielens2005.csv"), delimiter=",")
    T, e_per_mode_ev = table[table[:, 0] >= 150.0].T
    ours = dos.thermal_energy(sp.freqs_cm, T) / sp.n_modes / dos.CM_PER_EV
    assert np.all(np.abs(ours / e_per_mode_ev - 1.0) < 0.13)


# ===========================================================================
# M2: unimolecular rates (levels 0-1)
# ===========================================================================

from pycalima.pahchem import rates

EV = dos.CM_PER_EV


@pytest.fixture(scope="module")
def coronene_grid():
    """C24H12-like modes; the identities below hold for any mode set.

    The grid reaches 40 eV so that the Boltzmann weight at 2000 K (mean
    energy ~18 eV for 102 modes) is not truncated.
    """
    f = _random_modes(102, seed=3)
    E, counts = dos.beyer_swinehart(f, 40.0 * EV)
    return f, E, counts


def _ln_q(freqs, T):
    return -np.sum(np.log(-np.expm1(-np.asarray(freqs) / (dos.KB_CM * T))))


@pytest.mark.parametrize("T", [500.0, 1000.0, 2000.0])
def test_inverse_laplace_arrhenius_averages_to_arrhenius(coronene_grid, T):
    """<k(E)>_T = A exp(-E0/kT) exactly: the form is the inverse Laplace
    transform of the Arrhenius law."""
    _, E, counts = coronene_grid
    k = rates.inverse_laplace_arrhenius(E, counts, 6.8e17, 4.8 * EV)
    expected = 6.8e17 * np.exp(-4.8 * EV / (dos.KB_CM * T))
    assert rates.thermal_rate(E, counts, k, T) == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize("T", [500.0, 1000.0, 2000.0])
def test_rrkm_averages_to_transition_state_theory(coronene_grid, T):
    """<k(E)>_T = (kT/h) Q_TS/Q exp(-E0/kT).

    Exact for the frequencies the grid actually counts, which Beyer-Swinehart
    rounds to whole grains: that rounding alone moves a ~30 cm^-1 mode's Q by
    ~1 %, so Q is evaluated on the rounded frequencies.
    """
    f, E, counts = coronene_grid
    ts = rates.transition_state_for_entropy(f, 3050.0, 44.8)
    k = rates.rrkm(E, counts, ts, 4.6 * EV)
    tst = (rates.KB_J_K * T / rates.H_J_S
           * np.exp(_ln_q(np.rint(ts), T) - _ln_q(np.rint(f), T))
           * np.exp(-4.6 * EV / (dos.KB_CM * T)))
    assert rates.thermal_rate(E, counts, k, T) == pytest.approx(tst, rel=0.005)


def test_transition_state_has_the_requested_entropy(coronene_grid):
    f, _, _ = coronene_grid
    for n_scaled in (None, 5):
        for dS in (-53.1, 0.0, 44.8):
            ts = rates.transition_state_for_entropy(f, 3050.0, dS, n_scaled=n_scaled)
            assert ts.size == f.size - 1
            got = (rates.vibrational_entropy(ts, 1000.0) - rates.vibrational_entropy(f, 1000.0))
            assert got * rates.R_J_MOL_K == pytest.approx(dS, abs=1e-6)


def test_rates_vanish_below_threshold_and_grow_above(coronene_grid):
    f, E, counts = coronene_grid
    i0 = int(4.6 * EV)
    for k in (rates.inverse_laplace_arrhenius(E, counts, 1e16, 4.6 * EV),
              rates.rrkm(E, counts, rates.transition_state_for_entropy(f, 3050.0, 10.0), 4.6 * EV),
              rates.rrk(E, f.size, 1e16, 4.6 * EV)):
        assert np.all(k[:i0 - 1] == 0.0)
        assert np.all(np.diff(k[i0 + 200:]) >= 0.0)


def test_rrk_tends_to_the_prefactor():
    assert rates.rrk(1e12, 100, 3e16, 4.6 * EV) == pytest.approx(3e16, rel=1e-4)


def _legacy_modes_file(path, tmp_path):
    """A copy of a PAHdb mode file with SCALE = 1, so that the legacy loader (which
    multiplies the already-scaled FREQUENCY by SCALE again) reads the same modes."""
    lines = []
    for line in path.read_text().splitlines():
        t = line.split()
        if t and line.lstrip()[0] not in "\\|" and len(t) >= 4:
            t[3] = "1.0000"
            line = " ".join(t)
        lines.append(line)
    out = tmp_path / path.name
    out.write_text("\n".join(lines) + "\n")
    return out


def test_effective_temperature_form_matches_legacy(pah_states, tmp_path):
    """Same physics as models.PAH_photophysics.pah_mol_data, on the same modes."""
    from pycalima.models.PAH_photophysics.pah_mol_data import compute_rrkm_dissociation_rate

    sp = PAHSpecies.from_states_file(pah_states / "C54H18_0.dat")
    path = _legacy_modes_file(pah_states / "C54H18_0.dat", tmp_path)
    for e_ev in (6.0, 10.0, 20.0):
        ours = rates.arrhenius_effective_temperature(sp.freqs_cm, e_ev * EV, 4.6 * EV, 44.8)
        assert ours == pytest.approx(compute_rrkm_dissociation_rate(str(path), e_ev, 4.6, 44.8), rel=1e-5)


def test_montillaud13_fig3_coronene(pah_states):
    """k = A rho(E-E0)/rho(E), A = 6.8e17 s^-1, E0 = 4.8 eV (Montillaud+13 eq. 3).

    Measured against the digitised Fig. 3: -0.11 to -0.26 dex at 7-15 eV, a
    near-constant offset from using PAHdb neutral modes where Montillaud used
    Malloci+07 modes (method card: modes).
    """
    import pandas as pd
    from pycalima._paths import get_external_data_path

    sp = PAHSpecies.from_states_file(pah_states / "C24H12_0.dat")
    E, counts = dos.beyer_swinehart(sp.freqs_cm, 16.0 * EV)
    k = rates.inverse_laplace_arrhenius(E, counts, 6.8e17, 4.8 * EV)
    fig = pd.read_csv(get_external_data_path("dissoc_rate_coronene_Montillaud.csv"), skiprows=1)
    x, y = fig.iloc[:, 0].dropna().to_numpy(), fig.iloc[:, 1].dropna().to_numpy()
    dex = np.log10(k[(x * EV).astype(int)] / y)
    assert np.all(np.abs(dex) < 0.3), dex
    assert np.ptp(dex) < 0.2, dex                  # shape: offset, not slope


_C96_FIG5 = pytest.mark.xfail(strict=True, reason=(
    "C96H24 sits uniformly ~0.4 dex above Andrews+16 Fig. 5 (median 0.37 H loss, 0.32 H2 loss). It was "
    "~0.2 dex with the legacy loader's double-scaled frequencies, which were 2.1 % too low by accident. "
    "PAHdb v2.00 modes (B3LYP/4-31G x 0.958, the level the card states) give 0.03-0.06 dex more, so the mode "
    "set is not the cause; their C96 T(E) or modes are not published."))


@pytest.mark.parametrize("name", ["C24H12", "C54H18", pytest.param("C96H24", marks=_C96_FIG5)])
@pytest.mark.parametrize("channel, E_act, dS", [("H-loss", 4.6, 44.8), ("H2-loss", 3.52, -53.1)])
def test_andrews16_fig5_rates(pah_states, name, channel, E_act, dS):
    """Andrews+16 Table 2 parameters with the T_e form, against Fig. 5.

    Points within 1.5 eV of E_act are dropped: the curves are steep there and
    a small digitising error in E is a large one in k. Measured elsewhere
    (C24, C54): median |dex| 0.05-0.17, max 0.58, at the threshold end.
    """
    from pycalima._paths import get_external_data_path

    sp = PAHSpecies.from_states_file(pah_states / f"{name}_0.dat")
    d = np.loadtxt(get_external_data_path(f"{channel}_{name}_Andrews16.csv"), delimiter=",")
    d = d[d[:, 0] > E_act + 1.5]
    k = rates.arrhenius_effective_temperature(sp.freqs_cm, d[:, 0] * EV, E_act * EV, dS)
    dex = np.abs(np.log10(k / d[:, 1]))
    assert np.median(dex) < 0.25 and dex.max() < 0.6, np.round(dex, 2)


# ===========================================================================
# M2: laboratory gates (level 2) -- West+18 iPEPICO, Jochims+94 PIMS
# ===========================================================================

from pycalima.pahchem import labdata

# Reactions whose ESI k(E) was computed with the Table 1 E0 (E0 fitted to the
# ESI k(E) within 0.01 eV of Table 1), and the integer reaction-path degeneracy
# that k(E) implies. Others differ: R16 implies E0 = 2.61 eV (Table 1: 2.63);
# R5, R8-R10, R14, R15, R18, R20 by 0.03-0.28 eV; R6, R12, R13, R17, R19 and
# R21-R23 by ~1 eV with a non-integer degeneracy, so their ESI columns do not
# match Table 1.
WEST_CLEAN = {1: 1, 2: 6, 3: 2, 4: 1, 7: 1, 24: 2, 25: 1}


@pytest.fixture(scope="module")
def west_esi():
    from pycalima._datasets import DatasetUnavailable

    try:
        return labdata.west2018_esi()
    except DatasetUnavailable:
        pytest.skip("west2018-esi not installed (calima-fetch-data import west2018-esi ...)")


def test_jochims94_table1_obeys_their_eq1():
    """E_int = AP - IP + <E_th> (eq. 1): a check of the transcription.

    Rows flagged c (isomerisation) or d (isotopic shift) add a term; skipped.
    """
    t = labdata.jochims94_table(1)
    t = t[t["flag"].isna() & t["ip_eV"].notna()]
    checked = 0
    for ch in ("H", "H2", "C2H2"):
        rows = t[t[f"ap_{ch}_eV"].notna() & t[f"eint_{ch}_eV"].notna()]
        resid = rows[f"ap_{ch}_eV"] - rows["ip_eV"] + rows["eth_eV"] - rows[f"eint_{ch}_eV"]
        assert np.all(np.abs(resid) <= 0.05), resid
        checked += len(rows)
    assert checked >= 15


def test_rrk_reproduces_jochims94_table2():
    """k = nu ((E - E0)/E)^(s-1), nu = 1e16 s^-1, E0 = 2.8 eV (their eq. 2).

    Measured: every printed E_int(calc) and E_crit(calc) to 0.01 eV.
    """
    from scipy.optimize import brentq

    for name, row in labdata.jochims94_table(2).iterrows():
        s = int(row["s_minus_1"]) + 1
        for k, col in ((1e4, "eint_calc_eV"), (1e2, "ecrit_calc_eV")):
            E = brentq(lambda e: np.log(rates.rrk(e * EV, s, 1e16, 2.8 * EV)) - np.log(k), 2.81, 60.0)
            assert E == pytest.approx(row[col], abs=0.006), (name, col, E)


def test_west2018_table1_is_complete():
    """The iPEPICO column of West+18 Table 1 (E0 +-0.25 to +-1.3 eV, dS +-13 to +-100 J/K/mol per reaction); the
    APCI-CID column, 0.2-1.1 eV lower (coronene+ 3.7 +- 0.1 against 4.41 +- 0.83), is not carried."""
    t = labdata.west2018_table1()
    assert list(t.index) == list(range(1, 26))
    assert (t["E0_err_eV"] > 0).all() and (t["dS_err_J_K_mol"] > 0).all()
    assert t["ie_eV"].between(6.5, 8.5).all()


@pytest.mark.parametrize("n, sigma", sorted(WEST_CLEAN.items()))
def test_rrkm_reproduces_west2018_esi_rates(west_esi, n, sigma):
    """Their B3LYP frequencies and Table 1 E0 in our rrkm give their k(E).

    Measured: median 0.0002-0.01 dex over 10 eV, the larger where Table 1
    rounds E0 to 0.01 eV (R7). A code check of rrkm against minimal-PEPICO:
    it reproduces their own RRKM k(E) on their inputs, so 0.02 dex is
    legitimate; the measured E0 (+-0.25 to +-1.3 eV) is not tested here.
    """
    r = west_esi[n]
    E0 = labdata.west2018_table1().loc[n, "E0_eV"] * EV
    grid, counts = dos.beyer_swinehart(r.reactant_freqs_cm, r.energy_cm.max() + 10.0)
    k = rates.rrkm(grid, counts, r.ts_freqs_cm, E0, degeneracy=sigma, window_cm=1.0)
    ours = k[np.rint(r.energy_cm).astype(int)]
    ok = (r.k_s > 0) & (ours > 0)
    dex = np.abs(np.log10(ours[ok] / r.k_s[ok]))
    record_gate(f"west2018_rrkm_R{n}", {"median_dex": np.median(dex), "max_dex": dex.max()}, kind="lab",
                paper="West+18", target="ESI k(E) (their RRKM)", quantity="|log10(ours/theirs)|",
                tolerance="median < 0.02, max < 0.05 dex", paper_uncertainty="their own calculation (E0 +-0.25-1.3 eV)")
    assert ok.sum() > 100
    assert np.median(dex) < 0.02 and dex.max() < 0.05, (np.median(dex), dex.max())


@pytest.mark.parametrize("n", [1, 4, 7, 24, 25])
def test_west2018_transition_states_follow_their_convention(west_esi, n):
    """Their TS: the reactant less one C-H stretch, with the 5 lowest modes
    scaled to give dS(1000 K). Our builder reproduces it to 2 %."""
    r = west_esi[n]
    rx, ts = np.sort(r.reactant_freqs_cm), np.sort(r.ts_freqs_cm)
    dS = labdata.west2018_table1().loc[n, "dS_J_K_mol"]
    theirs = (rates.vibrational_entropy(ts, 1000.0) - rates.vibrational_entropy(rx, 1000.0)) * rates.R_J_MOL_K
    assert theirs == pytest.approx(dS, abs=1.0)
    ours = rates.transition_state_for_entropy(rx, 3100.0, dS, n_scaled=5)
    assert np.max(np.abs(ours / ts - 1.0)) < 0.02


# ===========================================================================
# M3: radiation fields, absorption, IR cascade, internal-energy master equation
# ===========================================================================

from pycalima.pahchem import cooling, energy_me, fields, photo

E_PH = np.linspace(5.0, 13.6, 345)


def test_isrf_g0_values():
    """Habing G0: Draine (1978) 1.7 and Mathis et al. (1983) 1.14 in the literature."""
    assert fields.draine1978().g0() == pytest.approx(1.67, abs=0.02)
    assert fields.mathis1983().g0() == pytest.approx(1.13, abs=0.02)


@pytest.mark.parametrize("make", [lambda: fields.draine1978(g0=37.0),
                                  lambda: fields.blackbody(30000.0, 37.0),
                                  lambda: fields.kurucz(15000, 37.0)])
def test_fields_scale_to_the_requested_g0(make):
    f = make()
    assert f.g0() == pytest.approx(37.0, rel=1e-10)
    assert f.scaled(370.0).photon_rate(np.ones_like(E_PH), E_PH) == pytest.approx(
        10 * f.photon_rate(np.ones_like(E_PH), E_PH), rel=1e-10)


def test_old_star_light_below_5ev_does_not_scale_with_g0():
    """Below 5 eV the ISRF is old-star light (Mathis+83's blackbodies), which G0 neither measures nor scales, as in
    Meudon PDR. Draine's far-UV fit stops at 5 eV; added old stars leave G0 and the far UV unchanged, and a Kurucz
    field cut at e_min integrates above it exactly as the uncut one."""
    lo = np.linspace(1.0, 4.9, 40)
    for g0 in (1.7, 170.0):
        d = fields.draine1978(g0=g0, e_min=1.0, old_stars=2.0)
        assert d.g0() == pytest.approx(g0, rel=1e-10)
        assert d.flux_at(lo) == pytest.approx(2.0 * fields.old_stars_flux(lo), rel=1e-4)     # log-linear between nodes
        assert d.flux_at(E_PH) == pytest.approx(fields.draine1978(g0=g0).flux_at(E_PH), rel=1e-12)
        m = fields.mathis1983(g0=g0, fixed_optical=True)
        assert m.g0() == pytest.approx(g0, rel=1e-10)
        assert m.flux_at(lo) == pytest.approx(fields.mathis1983().flux_at(lo), rel=1e-12)
    assert fields.draine1978(e_min=1.0).flux_at(lo).max() == 0.0
    full, cut = fields.kurucz(40000, 10.0), fields.kurucz(40000, 10.0, e_min=5.0)
    assert cut.flux_at(np.array([4.99])) == 0.0
    sig = np.ones_like(E_PH)
    assert cut.photon_rate(sig, E_PH) == pytest.approx(full.photon_rate(sig, E_PH), rel=1e-12)


def test_band_cut_fields_count_their_photons_once():
    """A field cut at a band edge counts its photons once on pahchem's photon grid (``RadiationField.flux_on``): the
    cell beyond a cut holds the field only up to its edge.

    - A flat band field gives its analytic photon count, whether its edges are nodes of E_PH or not.
    - The bases of the RTZ groups of a power law add up to the whole field's photons.
    - A summed field of abutting bands is the whole band.
    - A Kurucz star cut at 13.6 eV reaches the cut (a node there), as its e_min cut always did.

    Before 2026-11-29 the trapezoid took the field to fall linearly to zero across the cell beyond each edge: +4 % of
    the 15.2-24.59 eV group's photons for a nu^-1 field, whose 15.2 eV node has a 0.32 eV cell below it."""
    from pycalima.models.dust_charge.rt_group_charging import DEFAULT_GROUP_L0, DEFAULT_GROUP_L1
    from pycalima.pahchem import population

    E = population.E_PH                    # 1-500 eV (baseline's E_PH is the far UV only)
    one = np.ones(E.size)
    for lo, hi in ((5.6, 11.2), (15.2, 24.59), (24.59, 54.42), (5.61, 11.19)):
        flat = fields.RadiationField(np.linspace(lo, hi, 50), np.ones(50))
        assert flat.photon_rate(one, E) == pytest.approx(hi - lo, rel=1e-12)
    full = fields.powerlaw(1.0, 1.0, e_min=1.0, e_max=500.0)
    parts = 0.0
    for lo, hi in zip(DEFAULT_GROUP_L0[1:], DEFAULT_GROUP_L1[1:], strict=True):
        band = fields.powerlaw(1.0, 1.0, e_min=lo, e_max=hi)
        mid = np.sqrt(lo * hi)
        parts += band.photon_rate(one, E) * full.flux_at(mid) / band.flux_at(mid)
    assert parts == pytest.approx(full.photon_rate(one, E), rel=1e-6)
    band = fields.powerlaw(1.0, 1.0, e_min=15.2, e_max=24.59)
    true = np.trapezoid(band.photon_flux, band.energy_ev)
    assert np.trapezoid(band.flux_at(E), E) / true - 1.0 > 0.03          # the trapezoid before the cut rule
    assert band.photon_rate(one, E) == pytest.approx(true, rel=1e-3)
    lo_band, hi_band = ("powerlaw", 1.0, 11.2, 1.0), ("powerlaw", 1.0, 54.42, 11.2)
    whole = population._unit_field(("powerlaw", 1.0, 54.42, 1.0))
    w = [whole.flux_at(np.array([e]))[0] / population._unit_field(s).flux_at(np.array([e]))[0]
         for s, e in ((lo_band, 5.0), (hi_band, 20.0))]
    summed = population._unit_field(("sum", ((lo_band, w[0]), (hi_band, w[1]))))
    assert summed.photon_rate(one, E) == pytest.approx(whole.photon_rate(one, E), rel=1e-6)
    star = fields.kurucz(40000, 1.0)                  # the Lyman cut has its node: the star's flux reaches 13.6 eV
    assert star.energy_ev[-1] == fields.LYMAN_EV and star.photon_flux[-1] > 0.0
    assert star.flux_on(np.array([13.575, 13.6]))[0] > 0.0


def test_li_draine_radius_and_cross_section():
    assert photo.li_draine_radius_um(468) == pytest.approx(1e-3)
    for nc, Z in ((24, 0), (54, 1), (96, 0)):
        s = photo.sigma_li_draine(nc, Z, E_PH)
        assert np.all(np.isfinite(s)) and np.all(s > 0)
        per_c = np.trapezoid(s, E_PH) / nc                 # cm^2 eV per C atom
        assert 2e-17 < per_c < 2e-16, (nc, Z, per_c)


def test_malloci_and_li_draine_agree_for_coronene(malloci2007):
    """Measured: int sigma dE over 5-13.6 eV differs by 18 %."""
    ld = np.trapezoid(photo.sigma_li_draine(24, 0, E_PH), E_PH)
    ma = np.trapezoid(photo.sigma_malloci_coronene(0, E_PH), E_PH)
    assert ld / ma == pytest.approx(1.0, abs=0.3)


@pytest.mark.parametrize("yield_", [lambda E: photo.yield_jochims1996(E, 7.0),
                                    lambda E: photo.yield_lepage2001(E, 7.0),
                                    lambda E: photo.yield_lepage2001(E, 7.0, form="lepage01")])
def test_ionisation_yields_are_probabilities_and_vanish_below_ip(yield_):
    E = np.linspace(4.0, 20.0, 400)
    y = yield_(E)
    assert np.all((y >= 0) & (y <= 1))
    assert np.all(y[E < 7.0] == 0)


def test_lepage_yield_in_um_units_exceeds_montillaud_transcription_below_d():
    """Le Page+01 eq. 14 is in um^-1; Montillaud+13 eq. 1 keeps b with E in eV.
    Same at d (~14.9 eV), Le Page's higher below: 0.16 against 0.018 at 7.5 eV
    for coronene (c = 1)."""
    E = np.array([7.5, 10.0, 14.88])
    lp = photo.yield_lepage2001(E, 7.02, form="lepage01")
    m13 = photo.yield_lepage2001(E, 7.02)
    assert lp[0] == pytest.approx(0.16, abs=0.01) and m13[0] == pytest.approx(0.018, abs=0.002)
    assert lp[-1] == pytest.approx(m13[-1], rel=1e-3)
    assert np.all(lp >= m13)


def test_heating_and_ionisation_add_up_to_absorption(malloci2007):
    f = fields.draine1978(g0=10.0)
    sigma = photo.sigma_malloci_coronene(1, E_PH)
    Y = photo.yield_jochims1996(E_PH, 11.5)
    total = f.photon_rate(sigma, E_PH)
    assert (np.trapezoid(photo.heating_spectrum(f, sigma, Y, E_PH), E_PH)
            + photo.ionisation_rate(f, sigma, Y, E_PH)) == pytest.approx(total, rel=1e-10)


def test_single_oscillator_emits_at_n_times_A():
    """One mode with n quanta emits at n A (the v -> v-1 rate is v A)."""
    nu, A = 1000.0, 3.0
    E, counts = dos.beyer_swinehart([nu], 10 * nu)
    k = cooling.mode_emission_rates(E, counts, [nu], [A], window_cm=1.0,
                                    at_cm=np.arange(1, 10) * nu)
    assert np.allclose(k[0], A * np.arange(1, 10))


def test_mode_emission_rates_kernel_matches_the_numpy_loop(monkeypatch):
    """The numba kernel (when installed) gives the NumPy recurrence's numbers exactly."""
    f = _random_modes(40, seed=3)
    E, counts = dos.beyer_swinehart(f, 8.0 * EV)
    a_ein = np.linspace(1.0, 10.0, f.size)
    for at in (None, np.linspace(0.2, 7.5, 50) * EV):
        fast = cooling.mode_emission_rates(E, counts, f, a_ein, at_cm=at)
        monkeypatch.setattr(cooling, "HAVE_NUMBA", False)
        slow = cooling.mode_emission_rates(E, counts, f, a_ein, at_cm=at)
        monkeypatch.undo()
        assert np.array_equal(fast, slow)


def test_tilted_counts_give_the_untilted_densities_and_rates(monkeypatch):
    """A tilt beta (``dos.beyer_swinehart``) returns c(E) exp(-beta E) by the same recursion. The log density, the mode
    and recurrent-fluorescence rates (numba kernel and NumPy loop), RRKM and the inverse-Laplace rates from the tilted
    counts equal those of the plain counts: the tilt cancels."""
    f = _random_modes(40, seed=5)
    a_ein = np.linspace(1.0, 10.0, f.size)
    E, c = dos.beyer_swinehart(f, 10.0 * EV)
    beta = 1.5e-3
    _, ct = dos.beyer_swinehart(f, 10.0 * EV, beta=beta)
    nz = c > 0
    assert np.array_equal(ct > 0, nz)
    assert np.allclose(ct[nz] * np.exp(beta * E[nz]), c[nz], rtol=1e-11, atol=0)
    l0, l1 = dos.smoothed_log_density(E, c, 100.0), dos.smoothed_log_density(E, ct, 100.0, beta=beta)
    fin = np.isfinite(l0)
    assert np.array_equal(fin, np.isfinite(l1)) and np.allclose(l1[fin], l0[fin], rtol=0, atol=1e-10)
    at = np.linspace(0.2, 9.5, 40) * EV
    k0 = cooling.mode_emission_rates(E, c, f, a_ein, at_cm=at)
    assert np.allclose(cooling.mode_emission_rates(E, ct, f, a_ein, at_cm=at, beta=beta), k0, rtol=1e-10, atol=0)
    monkeypatch.setattr(cooling, "HAVE_NUMBA", False)
    assert np.allclose(cooling.mode_emission_rates(E, ct, f, a_ein, at_cm=at, beta=beta), k0, rtol=1e-10, atol=0)
    monkeypatch.undo()
    rf = cooling.recurrent_fluorescence_rates(E, c, [8000.0], [0.07], at_cm=at)
    assert np.allclose(cooling.recurrent_fluorescence_rates(E, ct, [8000.0], [0.07], at_cm=at, beta=beta), rf,
                       rtol=1e-10, atol=0)
    ts = 0.98 * f[1:]
    assert np.allclose(rates.rrkm(E, ct, ts, 3.0 * EV, beta=beta), rates.rrkm(E, c, ts, 3.0 * EV), rtol=1e-9, atol=0)
    assert np.allclose(rates.inverse_laplace_arrhenius(E, ct, 1e16, 3.0 * EV, beta=beta),
                       rates.inverse_laplace_arrhenius(E, c, 1e16, 3.0 * EV), rtol=1e-9, atol=0)


def test_count_tilt_only_where_the_plain_count_would_overflow():
    """No tilt where the count fits float64. Where it would overflow (600 PAH-like modes to 40 eV), the tilted count is
    finite and the emission rates it gives below 10 eV equal the plain count's on a 10 eV grid."""
    assert dos.count_tilt(_random_modes(40), 10.0 * EV) == 0.0
    f = _random_modes(600, seed=2)
    a_ein = np.linspace(1.0, 10.0, f.size)
    with pytest.raises(OverflowError):
        dos.beyer_swinehart(f, 40.0 * EV, 2.0)
    beta = dos.count_tilt(f, 40.0 * EV, 2.0)
    assert beta > 0.0
    E, ct = dos.beyer_swinehart(f, 40.0 * EV, 2.0, beta=beta)
    assert np.isfinite(ct).all() and ct[-1] > 0.0
    E10, c10 = dos.beyer_swinehart(f, 10.0 * EV, 2.0)
    at = np.linspace(1.0, 9.5, 30) * EV
    assert np.allclose(cooling.mode_emission_rates(E, ct, f, a_ein, at_cm=at, beta=beta),
                       cooling.mode_emission_rates(E10, c10, f, a_ein, at_cm=at), rtol=1e-9, atol=0)


@pytest.fixture(scope="module")
def toy_cascade():
    """60 PAH-like modes, A_i = 1-10 s^-1, and one channel with E0 = 3 eV."""
    f = _random_modes(60, seed=7)
    A = np.random.default_rng(7).uniform(1.0, 10.0, f.size)
    cm = energy_me.CascadeModel(f, A, e_max_cm=25.0 * EV, de_cm=50.0)
    E, counts = dos.beyer_swinehart(f, 25.0 * EV + 200.0)
    k = rates.inverse_laplace_arrhenius(E, counts, 1e16, 3.0 * EV)
    return cm, {"X": k[np.rint(cm.energy_cm).astype(int)]}


def test_photon_yields_are_probabilities(toy_cascade):
    cm, ch = toy_cascade
    Y = cm.photon_yields(ch)["X"]
    assert np.all((Y >= 0) & (Y <= 1 + 1e-12))
    assert np.all(Y[cm.energy_cm < 3.0 * EV] == 0)
    assert Y[-1] > 0.99                                  # k >> k_IR at 25 eV


def _toy_heating(g0):
    f = fields.draine1978(g0=g0)
    return photo.heating_spectrum(f, photo.sigma_li_draine(20, 0, E_PH), np.zeros_like(E_PH), E_PH)


def test_steady_state_conserves_energy(toy_cascade):
    """Absorbed power = radiated power + energy carried off by dissociation."""
    cm, ch = toy_cascade
    h = _toy_heating(1e4)
    no_loss = cm.steady_state(E_PH, h, {})
    assert no_loss.radiated_power == pytest.approx(no_loss.absorbed_power, rel=1e-6)
    ss = cm.steady_state(E_PH, h, ch)
    carried = ss.probability @ (ch["X"] * cm.energy_cm)
    assert ss.radiated_power + carried == pytest.approx(ss.absorbed_power, rel=1e-6)


@pytest.mark.parametrize("g0", [1e-2, 1.0, 1e4, 1e6])
def test_banded_steady_state_equals_the_sparse_solve(toy_cascade, g0):
    """The banded LU + Sherman-Morrison path of steady_state against the general
    sparse solve it replaced (measured <= 5e-11 on PAHdb C24-C96 grids)."""
    cm, ch = toy_cascade
    h = _toy_heating(g0)
    for channels in ({}, ch):
        a, b = cm.steady_state(E_PH, h, channels), cm._steady_state_sparse(E_PH, h, channels)
        assert np.allclose(a.probability, b.probability, rtol=1e-8, atol=1e-12 * b.probability.max())
        for c in channels:
            assert a.rates[c] == pytest.approx(b.rates[c], rel=1e-8)
        assert a.absorbed_power == pytest.approx(b.absorbed_power, rel=1e-8)


def test_steady_state_reduces_to_single_photon_yields_at_low_g0(toy_cascade):
    cm, ch = toy_cascade
    Y = cm.photon_yields(ch)["X"]
    for g0 in (1.0, 10.0):
        h = _toy_heating(g0)
        single = np.trapezoid(h * np.interp(E_PH * EV, cm.energy_cm, Y), E_PH)
        ss = cm.steady_state(E_PH, h, ch)
        assert ss.rates["X"] == pytest.approx(single, rel=0.01)
        assert ss.rates["X"] <= np.trapezoid(h, E_PH)


def test_cooling_tends_to_the_thermal_approximation(pah_states, tmp_path):
    """Measured for C24H12: P_micro/P_thermal = 0.95 at 1 eV, 0.999 at 40 eV."""
    from pycalima.models.PAH_photophysics.pah_mol_data import compute_thermal_ir_rate

    sp = PAHSpecies.from_states_file(pah_states / "C24H12_0.dat")
    path = _legacy_modes_file(pah_states / "C24H12_0.dat", tmp_path)
    E, counts = dos.beyer_swinehart(sp.freqs_cm, 41.0 * EV, 2.0)
    at = np.array([1.0, 3.0, 8.0, 20.0, 40.0]) * EV
    micro = cooling.cooling_rate(sp.freqs_cm, cooling.mode_emission_rates(
        E, counts, sp.freqs_cm, sp.einstein_a, at_cm=at))
    thermal = np.array([cooling.cooling_rate(sp.freqs_cm, cooling.thermal_mode_rates(
        sp.freqs_cm, sp.einstein_a, dos.canonical_temperature(sp.freqs_cm, e))) for e in at])
    legacy = np.array([compute_thermal_ir_rate(str(path), e / EV)[2] * e for e in at])
    assert np.allclose(thermal, legacy, rtol=1e-5)
    ratio = micro / thermal
    assert np.all((ratio > 0.9) & (ratio <= 1.0)) and np.all(np.diff(ratio) > 0), ratio
    assert ratio[-1] > 0.995


@pytest.mark.parametrize("name", ["C24H12", "C96H24"])
def test_andrews16_fig5_ir_rate(pah_states, name):
    """k_IR(E) = (dE/dt)/E (Andrews+16 eq. 3) against Fig. 5.

    Measured: within 0.22 dex (C24H12) and 0.26 dex (C96H24).
    """
    from pycalima._paths import get_external_data_path

    sp = PAHSpecies.from_states_file(pah_states / f"{name}_0.dat")
    d = np.loadtxt(get_external_data_path(f"kIR_{name}_Andrews16.csv"), delimiter=",")
    d = d[d[:, 0] > 0.5]
    E, counts = dos.beyer_swinehart(sp.freqs_cm, d[:, 0].max() * EV + 200.0, 2.0)
    k = cooling.cooling_rate(sp.freqs_cm, cooling.mode_emission_rates(
        E, counts, sp.freqs_cm, sp.einstein_a, at_cm=d[:, 0] * EV)) / (d[:, 0] * EV)
    assert np.all(np.abs(np.log10(k / d[:, 1])) < 0.3)


def test_circumcoronene_becomes_multiphoton(pah_states):
    """C54H18 H loss: single-photon below G0 ~ 10, ~G0^2 above (measured
    enhancement 1.01, 1.5, 6, 56 at G0 = 1, 1e2, 1e3, 1e4)."""
    sp = PAHSpecies.from_states_file(pah_states / "C54H18_0.dat")
    cm = energy_me.CascadeModel(sp.freqs_cm, sp.einstein_a, e_max_cm=45.0 * EV, de_cm=100.0)
    ch = {"H": rates.arrhenius_effective_temperature(sp.freqs_cm, cm.energy_cm, 4.6 * EV, 44.8)}
    Y = cm.photon_yields(ch)["H"]
    sigma, ion = photo.sigma_li_draine(54, 0, E_PH), photo.yield_jochims1996(E_PH, 6.14)
    enh = []
    for g0 in (1.0, 1e3, 1e4):
        h = photo.heating_spectrum(fields.draine1978(g0=g0), sigma, ion, E_PH)
        single = np.trapezoid(h * np.interp(E_PH * EV, cm.energy_cm, Y), E_PH)
        enh.append(cm.steady_state(E_PH, h, ch).rates["H"] / single)
    assert enh[0] == pytest.approx(1.0, abs=0.03)
    assert 3.0 < enh[1] < 15.0 and 30.0 < enh[2] < 120.0, enh
    assert 0.8 < np.log10(enh[2] / enh[1]) < 1.1, enh       # slope ~ 2 in G0


# --- Monte Carlo check of the master equation (continuous E, no binning) ---

from pycalima.pahchem import montecarlo


def test_monte_carlo_matches_photon_yields(toy_cascade):
    cm, ch = toy_cascade
    Y = np.interp(5.0 * EV, cm.energy_cm, cm.photon_yields(ch)["X"])
    n = 2000
    y = montecarlo.MonteCarlo(cm, ch, seed=1).photon_yields(5.0 * EV, n)["X"]
    assert abs(y - Y) < 3.0 * np.sqrt(Y * (1 - Y) / n), (y, Y)


def test_monte_carlo_matches_multiphoton_steady_state():
    """A barrier (8 eV) that one 5-13.6 eV photon rarely clears: the rate is
    ~4e5 times the single-photon value at G0 = 1e8. Measured MC/ME = 0.95,
    z = -0.8, with 3000 photons (~200 events)."""
    f = _random_modes(60, seed=7)
    A = np.random.default_rng(7).uniform(1.0, 10.0, f.size)
    cm = energy_me.CascadeModel(f, A, e_max_cm=45.0 * EV, de_cm=50.0)
    E, counts = dos.beyer_swinehart(f, 45.0 * EV + 200.0)
    k = rates.inverse_laplace_arrhenius(E, counts, 1e16, 8.0 * EV)
    ch = {"X": k[np.rint(cm.energy_cm).astype(int)]}
    h = _toy_heating(1e8)
    me = cm.steady_state(E_PH, h, ch).rates["X"]
    n_ph = 1500
    mc = montecarlo.MonteCarlo(cm, ch, E_PH, h, seed=4).steady_rates(n_ph)["X"]
    events = me / np.trapezoid(h, E_PH) * n_ph
    assert events > 50
    assert abs(mc - me) < 3.0 * me / np.sqrt(events), (mc, me, events)


# ===========================================================================
# M4: (Z, N_H) network and collisional rate coefficients
# ===========================================================================

from pycalima.pahchem import chemistry
from pycalima.pahchem.network import PAHNetwork


def test_ds87_copy_is_bitwise_the_original():
    """Clean-up topic 9, A3: ``chemistry.J_function_DS87`` (pahchem's copy, so a capture coefficient no longer imports
    models.PAH_photophysics, seaborn and pandas) is bitwise ``pah_charge_utils.J_function_DS87`` on a (Z, q, a, T)
    grid spanning tau 1e-4-1e4 and nu -6...+6, both signs of the projectile."""
    from pycalima.models.PAH_photophysics.pah_charge_utils import J_function_DS87 as original
    from pycalima.pahchem.chemistry import J_function_DS87 as copy

    n = 0
    for z in range(-3, 7):
        for q in (-1, 1, 2):
            for a in (3e-8, 1e-7, 1e-6):
                for t in np.geomspace(1.0, 1e8, 33):
                    assert copy(z, q, a, float(t)) == original(z, q, a, float(t)), (z, q, a, t)
                    n += 1
    assert n == 10 * 3 * 3 * 33


@pytest.mark.parametrize("T", [50.0, 100.0, 500.0])
def test_eley_rideal_reproduces_andrews16_eq10(T):
    """sigma_er = 0.06 A^2 (Mennella+12) gives 8.7e-13 sqrt(T/100) cm^3 s^-1."""
    k = chemistry.cross_section_rate(T, 0.06)
    assert k == pytest.approx(8.7e-13 * np.sqrt(T / 100.0), rel=0.01)


def test_electron_capture_orders_and_low_t_scaling():
    """Coulomb focusing: attractive > neutral > repulsive; for a cation at
    low T the DS87 J~ ~ 1/tau, so the coefficient goes as T^-1/2."""
    T = 100.0
    k = {z: chemistry.electron_capture(24, z, T) for z in (-1, 0, 1, 2)}
    assert k[2] > k[1] > k[0] > k[-1] > 0
    slope = np.log(chemistry.electron_capture(24, 1, 40.0) / chemistry.electron_capture(24, 1, 20.0)) / np.log(2)
    assert slope == pytest.approx(-0.5, abs=0.05)


def _toy_network(g0=1.0, ne=0.1, nH=100.0, T=100.0):
    """Coronene-like: Z = -1..2, N_H = 0..14 (N_H0 = 12). Rates are illustrative."""
    net = PAHNetwork(charges=(-1, 0, 1, 2), nh_values=range(0, 15))
    nz, nn = net.shape
    nh = np.array(net.nh_values)[None, :] * np.ones((nz, 1))
    z = np.array(net.charges)[:, None] * np.ones((1, nn))
    ion = np.where(z < 2, 1e-8 * g0 * (1.0 + 0.1 * (z + 1)), 0.0)
    rec = np.where(z > -1, [[chemistry.electron_capture(24, int(q), T) * ne] * nn for q in net.charges], 0.0)
    h_loss = np.where(nh > 0, 3e-9 * g0 * np.where(nh > 12, 1e2, 1.0), 0.0)
    h2_loss = np.where((nh >= 2) & (nh % 2 == 0) & (nh <= 12), 2e-10 * g0, 0.0)
    add = np.where(nh < 14, chemistry.cross_section_rate(T, 1.1) * nH, 0.0)
    er = np.where(nh > 12, chemistry.cross_section_rate(T, 0.06) * nH, 0.0)
    net.add("photoionisation", ion, dz=+1)
    net.add("recombination", rec, dz=-1)
    net.add("H loss", h_loss, dnh=-1)
    net.add("H2 loss", h2_loss, dnh=-2, h2_released=1)
    # neutrals and cations add H; anions by associative detachment, to (0, N_H + 1)
    net.add("H addition", np.where(z >= 0, add, 0.0), dnh=+1)
    net.add("associative detachment", np.where(z == -1, add, 0.0), dz=+1, dnh=+1)
    net.add("Eley-Rideal", er, dnh=-1, h2_released=1)
    return net


def test_network_generator_conserves_probability():
    Q = _toy_network().generator()
    assert np.allclose(np.asarray(Q.sum(axis=0)).ravel(), 0.0, atol=1e-20)


def test_network_rejects_rates_that_leave_the_state_space():
    net = PAHNetwork(charges=(0, 1), nh_values=range(0, 3))
    with pytest.raises(ValueError, match="outside"):
        net.add("bad", 1.0, dnh=+1)                 # N_H = 2 has nowhere to go


def test_network_steady_state_is_normalised_and_reached_in_time():
    net = _toy_network(g0=1e3, ne=0.1, nH=1e3)
    f = net.steady_state()
    assert f.sum() == pytest.approx(1.0) and np.all(f >= 0)
    f0 = net.zeros()
    f0[1, 12] = 1.0                                    # neutral, normally hydrogenated
    late = net.evolve(f0, [1e14])[-1]
    assert np.allclose(late, f, atol=1e-6)


def test_reducible_network_takes_the_closed_class_gth():
    """Clean-up topic 9, E1: without H addition (n_H = 0) every hydrogenated state is transient and the chain reducible;
    ``steady_state`` then gives ``steady_state_closed``'s banded GTH (until then the sparse LU): normalised, exactly 0 on
    the transient states, each closed state in balance to 1e-14 of its outflow."""
    net = _toy_network(g0=1e2, ne=0.1, nH=0.0)
    f = net.steady_state()
    assert np.array_equal(f, net.steady_state_closed())
    assert f.sum() == pytest.approx(1.0, abs=1e-14) and np.all(f[:, 1:] == 0.0) and np.all(f[:, 0] > 0.0)
    R = net.transition_matrix()
    p = f.ravel()
    inflow, outflow = p @ R, p * R.sum(axis=1)
    on = p > 0
    assert np.max(np.abs(inflow[on] - outflow[on]) / outflow[on]) <= 1e-14


def test_network_balances_hydrogen_at_steady_state():
    """Net H-atom flux into the PAH population is zero at steady state."""
    net = _toy_network(g0=1e2, nH=1e3)
    f = net.steady_state()
    flux = net.fluxes(f)
    dnh = {p.name: p.dnh for p in net.processes}
    gained = sum(flux[n] * dnh[n] for n in flux)
    scale = sum(abs(flux[n] * dnh[n]) for n in flux)
    assert abs(gained) < 1e-8 * scale


def test_gth_reproduces_an_exact_chain_over_150_decades():
    """A birth-death chain with populations falling to ~1e-150: the closed form is a
    product of rate ratios. GTH (network.steady_state) gets every entry to relative
    precision (measured 2e-15)."""
    n = 60
    up, down = np.full(n - 1, 1e-3), np.full(n - 1, 3.4e-1)
    net = PAHNetwork(charges=(0,), nh_values=range(n))
    net.add("up", np.r_[up, 0.0][None, :], dnh=+1)
    net.add("down", np.r_[0.0, down][None, :], dnh=-1)
    exact = np.concatenate([[1.0], np.cumprod(up / down)])
    exact /= exact.sum()
    assert exact[-1] < 1e-140
    assert np.allclose(net.steady_state().ravel(), exact, rtol=1e-12, atol=0.0)


def test_gth_survives_a_chain_rising_beyond_the_float_range():
    """The mirror case: the first state is ~1e-600 of the last (a fully hydrogenated
    100 C PAH against its bare anion, Allain's HI region). GTH builds p relative to
    state 0, so the ratios overflowed to inf and the solution to nan; rescaling on
    the way makes it exact (pahchem-audit fixes, 2026-10-20)."""
    from pycalima.pahchem.network import gth_stationary

    n = 60
    R = np.zeros((n, n))
    R[np.arange(n - 1), np.arange(1, n)] = 1e12           # up
    R[np.arange(1, n), np.arange(n - 1)] = 1.0            # down
    p = gth_stationary(R)
    assert np.all(np.isfinite(p)) and p.sum() == pytest.approx(1.0)
    assert p[-2] / p[-1] == pytest.approx(1e-12, rel=1e-12)


@pytest.mark.parametrize("use_numba", [True, False])
def test_banded_gth_equals_the_dense_one(use_numba, monkeypatch):
    """``gth_banded`` on random banded chains whose rates span 30 decades, and on the 150-decade birth-death chain: the
    same populations as the dense ``gth_stationary`` to relative round-off, through the numba kernel and the NumPy one;
    rates outside the band raise, a reducible chain returns None."""
    from pycalima.pahchem import network
    from pycalima.pahchem.network import gth_banded, gth_stationary

    if use_numba and not network.HAVE_NUMBA:
        pytest.skip("numba not installed")
    monkeypatch.setattr(network, "HAVE_NUMBA", use_numba)
    rng = np.random.default_rng(7)
    for n, band in ((40, 3), (120, 9), (300, 25)):
        i, j = np.indices((n, n))
        R = np.where((np.abs(i - j) <= band) & (rng.random((n, n)) < 0.6), 10.0 ** rng.uniform(-15, 15, (n, n)), 0.0)
        R[np.arange(n - 1), np.arange(1, n)] += 1e-3                   # keep it irreducible
        R[np.arange(1, n), np.arange(n - 1)] += 1e-3
        dense, banded = gth_stationary(R), gth_banded(R, band)
        assert np.allclose(banded, dense, rtol=1e-11, atol=0.0)
    n = 60
    R = np.zeros((n, n))
    R[np.arange(n - 1), np.arange(1, n)] = 1e-3
    R[np.arange(1, n), np.arange(n - 1)] = 3.4e-1
    exact = np.concatenate([[1.0], np.cumprod(np.full(n - 1, 1e-3 / 3.4e-1))])
    assert np.allclose(gth_banded(R, 1), exact / exact.sum(), rtol=1e-12, atol=0.0)
    with pytest.raises(ValueError, match="beyond the band"):
        gth_banded(R, 0)
    R[5, 4] = 0.0                                                        # state 5 can no longer reach 0 ... 4
    assert gth_banded(R, 1) is None


def test_closed_class_steady_state_of_a_network():
    """``PAHNetwork.steady_state_closed``: on an irreducible network it is ``steady_state`` (GTH in another order); with
    transient states (here N_H = 3 and the anion, left and never re-entered) they hold 0 and the closed class keeps GTH's
    relative accuracy over 150 decades, where ``steady_state``'s sparse fallback floors at ~1e-16 of the peak; two closed
    classes raise."""
    net = _toy_network(g0=1e2, nH=1e3)
    assert np.allclose(net.steady_state_closed(), net.steady_state(), rtol=1e-11, atol=0.0)

    n = 60
    up, down = np.full(n - 1, 1e-3), np.full(n - 1, 3.4e-1)
    net = PAHNetwork(charges=(-1, 0), nh_values=range(n + 1))
    up_ = np.zeros((2, n + 1))
    up_[1, :n - 1] = up
    down_ = np.zeros((2, n + 1))
    down_[1, 1:n] = down
    down_[1, n] = 5.0                                        # N_H = n: left for n - 1, never entered
    net.add("up", up_, dnh=+1).add("down", down_, dnh=-1)
    net.add("detachment", np.r_[[np.full(n + 1, 2.0)], [np.zeros(n + 1)]], dz=+1)   # the anion only empties
    exact = np.concatenate([[1.0], np.cumprod(up / down)])
    exact /= exact.sum()
    f = net.steady_state_closed()
    assert np.all(f[0] == 0.0) and f[1, n] == 0.0
    assert np.allclose(f[1, :n], exact, rtol=1e-12, atol=0.0) and exact[-1] < 1e-140

    two = PAHNetwork(charges=(0,), nh_values=range(4))
    two.add("pair a", np.array([[1.0, 0.0, 0.0, 0.0]]), dnh=+1).add("pair a back", np.array([[0.0, 1.0, 0.0, 0.0]]), dnh=-1)
    two.add("pair b", np.array([[0.0, 0.0, 1.0, 0.0]]), dnh=+1).add("pair b back", np.array([[0.0, 0.0, 0.0, 1.0]]), dnh=-1)
    with pytest.raises(ValueError, match="2 closed classes"):
        two.steady_state_closed()


def test_every_state_of_a_baseline_network_is_balanced(pah_states):
    """C54H18 at G0 = 0.1, nH = 100: the fully dehydrogenated fraction is ~1e-92,
    far below the ~1e-16 a general linear solve resolves (it returned 2e-16 noise).
    With GTH each state's net flux is <= 1e-12 of its own in + out flux (measured
    3e-16), so the tiny populations are physical."""
    from pycalima.pahchem.baseline import BaselineModel, Environment, Params

    model = BaselineModel("C54", PAHSpecies.from_states_file(pah_states / "C54H18_0.dat"), Params(),
                          _anion(pah_states, "C54H18"))
    pr = model.photo_rates(Environment("t", 0.1, 1.0, 1.0, 100.0, teff_k=None))
    net = model.network(pr, Environment("t", 0.1, 100.0, 1e-2, 100.0, teff_k=None))
    f = net.steady_state().ravel()
    R = net.transition_matrix()
    inflow, outflow = f @ R, f * R.sum(axis=1)
    tot = inflow + outflow
    ok = tot > 0
    assert np.max(np.abs(inflow - outflow)[ok] / tot[ok]) < 1e-12
    assert 0.0 < f.reshape(net.shape)[:, 0].sum() < 1e-40


def test_baseline_associative_detachment_takes_the_population_constant(pah_states):
    """BaselineModel's network uses ``population.ASSOCIATIVE_DETACHMENT`` (Demarais+12) for PAH- + H, on the
    dehydrogenated anions by default and on every anion below the N_H cap with "all" (clean-up topic 4, A5)."""
    from pycalima.pahchem import population
    from pycalima.pahchem.baseline import BaselineModel, Environment, Params

    env = Environment("t", 0.1, 100.0, 1e-2, 100.0, teff_k=None)
    for ad in ("dehydrogenated", "all"):
        model = BaselineModel("C54", PAHSpecies.from_states_file(pah_states / "C54H18_0.dat"),
                              Params(associative_detachment=ad, sticking_neutral=0.5))
        net = model.network({(z, n): {} for z in model.charges for n in model.nh_values}, env)
        k = next(p.rate for p in net.processes if p.name == "associative detachment")
        assert set(np.unique(k)) == {0.0, population.ASSOCIATIVE_DETACHMENT * env.n_h}
        assert k[model.charges.index(-1), model.nh_values.index(model.nh0 - 1)] > 0.0
        assert (k[model.charges.index(-1), model.nh_values.index(model.nh0)] > 0.0) == (ad == "all")
        assert model.sticking_neutral(100.0) == 0.5                 # BaselineModel keeps the number (topic 4, F1)


def test_baseline_associative_detachment_from_the_nh_cap_lands_on_the_cap(pah_states):
    """With "all", PAH- + H from the network's top N_H cannot add the H, so it detaches onto the neutral at the cap
    (dz = +1, dnh = 0; clean-up topic 4, F2, decision D8). Before, the anions there had no way out but photodetachment:
    in the dense cell of c09d C54's f(-1) was 0.905 (99.9 % at N_H0 + 4); now 0.0125, the population's 0.0124.
    "dehydrogenated" gets no such process (bitwise unchanged)."""
    from pycalima.pahchem import population
    from pycalima.pahchem.baseline import BaselineModel, Environment, Params

    env = Environment("dense", 1e-2, 1e3, 1e-2, 50.0, teff_k=None)
    sp, an = PAHSpecies.from_states_file(pah_states / "C54H18_0.dat"), _anion(pah_states, "C54H18")
    nets = {}
    for ad in ("dehydrogenated", "all"):
        bm = BaselineModel("C54", sp, Params(associative_detachment=ad), an)
        nets[ad] = (bm, bm.network(bm.photo_rates(env), env))
    bm, net = nets["all"]
    cap = next(p for p in net.processes if p.name == "associative detachment, at the N_H cap")
    top = len(bm.nh_values) - 1
    assert cap.dz == 1 and cap.dnh == 0
    assert np.count_nonzero(cap.rate) == 1 and cap.rate[bm.charges.index(-1), top] == population.ASSOCIATIVE_DETACHMENT * env.n_h
    f = net.steady_state().reshape(len(bm.charges), len(bm.nh_values))
    assert f[bm.charges.index(-1)].sum() < 0.05
    assert not any(p.name == cap.name for p in nets["dehydrogenated"][1].processes)


def test_baseline_captures_electrons_as_the_population_does(pah_states):
    """On cations BT94 times ``Params.capture_model``'s factor (``population._capture_factor``); on neutrals the
    parent's attachment fraction (``population.attachment_fraction``) times the statistical s_e at it, which is at most
    f. ``capture_model="bt94"``, ``attachment_model="constant"`` give the baseline's sticking of before (1 and f = 1)."""
    from types import SimpleNamespace

    from pycalima.pahchem import chemistry, population
    from pycalima.pahchem.baseline import BaselineModel, Params

    sp, an = PAHSpecies.from_states_file(pah_states / "C24H12_0.dat"), _anion(pah_states, "C24H12")
    new = BaselineModel("C24", sp, Params(), an)
    old = BaselineModel("C24", sp, Params(capture_model="bt94", attachment_model="constant"), an)
    T = 100.0
    assert new.attachment_fraction() == pytest.approx(population.attachment_fraction(SimpleNamespace(nc=24), Params()))
    assert old.attachment_fraction() == 1.0
    assert 0.0 < new.sticking_neutral(T) <= new.attachment_fraction() and new.sticking_neutral(T) != old.sticking_neutral(T)
    kn, ko = new.capture_coefficients(T), old.capture_coefficients(T)
    for i, z in enumerate(new.charges):
        s = new.sticking_neutral(T) if z == 0 else float(chemistry.lab_sticking(24, "cold"))
        if z >= 0:
            assert kn[i] == pytest.approx(chemistry.electron_capture(24, z, T, sticking=s))
        if z >= 1:
            assert ko[i] == pytest.approx(chemistry.electron_capture(24, z, T))


def test_charge_chain_matches_the_four_state_closed_form():
    """A pure charge network is the four_state_charge_fractions of PAH_charge."""
    from pycalima.models.PAH_charge.PAH_photoelectric_heating import four_state_charge_fractions

    k_att, k_det, k_pe0, k_pe1, k_rec1, k_rec2, ne = 3e-9, 2e-8, 5e-8, 1e-9, 4e-6, 9e-6, 0.05
    net = PAHNetwork(charges=(-1, 0, 1, 2), nh_values=(12,))
    net.add("up", np.array([[k_det], [k_pe0], [k_pe1], [0.0]]), dz=+1)
    net.add("down", np.array([[0.0], [k_att * ne], [k_rec1 * ne], [k_rec2 * ne]]), dz=-1)
    f = net.steady_state()[:, 0]
    expected = four_state_charge_fractions(k_att, k_det, k_pe0, k_pe1, k_rec1, k_rec2, ne)
    assert np.allclose(f, expected, rtol=1e-10)


def test_charge_balance_depends_on_g0_over_ne_only():
    """With photo-rates proportional to G0 and capture to n_e, scaling both by
    the same factor leaves every fraction unchanged (the gamma parameter)."""
    a = _toy_network(g0=10.0, ne=0.01, nH=0.0).steady_state()
    b = _toy_network(g0=1e3, ne=1.0, nH=0.0).steady_state()
    assert np.allclose(a.sum(axis=1), b.sum(axis=1), atol=1e-12)


def test_measured_cation_recombination_implies_sticking_below_one_rising_with_size():
    """Measured k_rec (C6-C16 cations, 300 K) over capture with s_e = 1 at the
    Li & Draine radius: 0.03-0.35, rising with N_C, reaching 1 near N_C ~ 20.
    So s_e(cation) ~ 1 is an extrapolation for C24-C96, and WD01's
    s_e = 0.5(1 - exp(-a/l_e)) ~ 0.1 already underestimates pyrene+."""
    from pycalima.pahchem.photo import li_draine_radius_um

    t = labdata.electron_recombination()
    assert t["n_c"].between(6, 16).all() and t["k_cm3_s"].between(1e-7, 1e-5).all()
    ratio = np.array([k / chemistry.electron_capture(n, 1, 300.0, disc_factor=1.0,
                                                     radius_cm=li_draine_radius_um(n) * 1e-4)
                      for n, k in zip(t["n_c"], t["k_cm3_s"])])
    assert np.all((ratio > 0.01) & (ratio < 1.0)), ratio
    slope, intercept = np.polyfit(t["n_c"], np.log10(ratio), 1)
    assert slope > 0
    assert 15.0 < -intercept / slope < 35.0                 # N_C where s_e -> 1


def test_stripped_species_keeps_3n_minus_6_and_removes_ch_modes(pah_states):
    sp = PAHSpecies.from_states_file(pah_states / "C54H18_0.dat")
    bare = sp.stripped(0)
    assert bare.n_modes == 3 * 54 - 6
    assert not np.any(bare.freqs_cm > 2900.0)                 # no C-H stretch left
    assert sp.stripped(10).n_modes == 3 * 64 - 6


def test_stripped_species_breaks_ties_by_mode_order(pah_states):
    """Among equally intense modes (a symmetric molecule's IR-inactive ones) ``stripped`` drops the first in mode order,
    so the choice is the same on every machine. NumPy's default sort is not stable and broke such ties by its CPU's SIMD
    kernel: the laptop and megatron dropped different modes of coronene and circumcoronene."""
    for name in ("C24H12_0", "C54H18_0"):
        sp = PAHSpecies.from_states_file(pah_states / f"{name}.dat")
        f, a = np.asarray(sp.freqs_cm, float), np.asarray(sp.einstein_a, float)
        for n in (1, 2, 3):
            keep = np.ones(f.size, bool)
            for lo, hi in (CH_STRETCH_CM, (1050.0, 1350.0), (700.0, 950.0)):
                cand = np.nonzero(keep & (f >= lo) & (f < hi))[0]
                assert np.unique(a[cand]).size < cand.size                      # ties to break
                keep[cand[np.lexsort((cand, a[cand]))[:n]]] = False             # by intensity, then mode order
            np.testing.assert_array_equal(sp.stripped(sp.nh - n).freqs_cm, f[keep])


@pytest.mark.parametrize("parent, dehydrogenated", [("C96H24_0", "C96H23_0"), ("C96H24_0", "C96H22_0"),
                                                    ("C54H18_1", "C54H17_1")])
def test_stripped_modes_cool_as_pahdb_dehydrogenated_species(pah_states, parent, dehydrogenated):
    """A few H lost (the population's range): the stripped modes' thermal IR power at 800 and 1500 K is
    within 10 % of the PAHdb DFT species of the same N_H (0.91-1.09 measured)."""
    files = [pah_states / f"{n}.dat" for n in (parent, dehydrogenated)]
    if not all(f.exists() for f in files):
        pytest.skip(f"model_data/PAH_states/ lacks {parent} or {dehydrogenated}")
    sp, ref = (PAHSpecies.from_states_file(f) for f in files)
    mine = sp.stripped(ref.nh)

    def power(s, t):
        f = np.asarray(s.freqs_cm, float)
        return np.sum(np.asarray(s.einstein_a) * f / np.expm1(f / (dos.KB_CM * t)))

    for t in (800.0, 1500.0):
        assert power(mine, t) / power(ref, t) == pytest.approx(1.0, abs=0.10), t


# ===========================================================================
# M5: reproductions of published models through their method cards
# ===========================================================================


_MONTILLAUD_CACHE = {}


@pytest.fixture
def montillaud_c54(pah_states):
    """Their stated model (parent modes for every state); built once per session."""
    from pycalima.pahchem.montillaud13 import Montillaud13

    if "C54" not in _MONTILLAUD_CACHE:
        sp = PAHSpecies.from_states_file(pah_states / "C54H18_0.dat")
        _MONTILLAUD_CACHE["C54"] = Montillaud13(sp, "C54", modes="parent", e_max_ev=40.0, de_cm=300.0)
    return _MONTILLAUD_CACHE["C54"]


# A point on the digitised 50 % contour of Montillaud+13 Fig. 10 (C54H18).
M13_G0, M13_NH = 44.4561, 1275.63
M13_GAP = ("pahchem's C54H18 needs ~1.4 dex more G0 than Montillaud+13 Fig. 10. With their A and E0 "
           "and PAHdb modes, its threshold energy (k_diss = k_IR) is 19.5 eV against their 17 eV, so "
           "their k(E) is ~10x faster or their k_IR slower: their Malloci modes (scaling?) and Monte "
           "Carlo k_IR(E) are not published. Remove this marker when it passes.")


def _m13_dehydrogenated(model, g0):
    net = model.network(model.photo_rates(g0), 0.5 * M13_NH, 1.4e-4 * M13_NH, 100.0)
    return net.steady_state()[:, 0].sum()


M13_OFFSET_DEX = 1.38          # measured at clean-up topic 10 B1 (2026-12-27), as at 0e7ea2e and ab8dac0


def test_montillaud13_fig10_contour_offset(montillaud_c54):
    """Our 50 % contour lies +1.38 dex in G0 above theirs at nH = 1276 (f = 0.012,
    0.052, 0.23, 0.57 at +1.2, +1.24, +1.3, +1.4; re-measured at clean-up topic 10
    B1; the +1.24 recorded in 2026-10 had already moved to +1.38 when the
    clean-up began at ab8dac0, not bisected). A regression on the documented gap, not agreement:
    the crossing stays within 0.1 dex of the measured offset."""
    lo = _m13_dehydrogenated(montillaud_c54, M13_G0 * 10 ** (M13_OFFSET_DEX - 0.1))
    hi = _m13_dehydrogenated(montillaud_c54, M13_G0 * 10 ** (M13_OFFSET_DEX + 0.1))
    record_gate("montillaud13_fig10_offset", {"f(+1.28)": lo, "f(+1.48)": hi}, kind="regression",
                paper="Montillaud+13", target="Fig. 10, 50 % contour of C54H18 at nH = 1276",
                quantity="f(N_H = 0) at the measured offset -+0.1 dex", tolerance="crossing at +1.38 +- 0.1 dex",
                paper_uncertainty="none stated (H addition 50 %)")
    assert lo < 0.5 < hi


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=M13_GAP)
def test_montillaud13_fig10_agreement(montillaud_c54):
    f = _m13_dehydrogenated(montillaud_c54, M13_G0)
    record_gate("montillaud13_fig10_agreement", f, kind="reproduction", paper="Montillaud+13",
                target="Fig. 10, 50 % contour of C54H18 at nH = 1276", quantity="f(N_H = 0) at their G0",
                tolerance="0.25-0.75 (strict xfail)", paper_uncertainty="none stated")
    assert 0.25 < f < 0.75


def _threshold_energy_ev(sp, E0_ev, A=6.8e17):
    """E where k_diss (inverse Laplace) first exceeds the IR photon-emission rate."""
    E, counts = dos.beyer_swinehart(sp.freqs_cm, 30.0 * EV, 2.0)
    at = np.arange(5.0, 29.0, 0.05) * EV
    k_ir = cooling.mode_emission_rates(E, counts, sp.freqs_cm, sp.einstein_a, at_cm=at).sum(axis=0)
    k = rates.inverse_laplace_arrhenius(E, counts, A, E0_ev * EV)[np.rint(at / 2.0).astype(int)]
    return at[np.argmax(k > k_ir)] / EV


def test_montillaud13_coronene_threshold_energy(pah_states):
    """Sect. 6.1: E_th ~ 9.6 eV for coronene; ours 10.25 eV (PAHdb neutral modes)."""
    sp = PAHSpecies.from_states_file(pah_states / "C24H12_0.dat")
    assert _threshold_energy_ev(sp, 4.8) == pytest.approx(9.6, abs=1.0)


@pytest.mark.xfail(strict=True, reason=M13_GAP)
def test_montillaud13_circumcoronene_threshold_energy(pah_states):
    """Sect. 6.1: E_th ~ 17 eV for C54H18; ours 19.5 eV."""
    sp = PAHSpecies.from_states_file(pah_states / "C54H18_0.dat")
    assert _threshold_energy_ev(sp, 4.8) == pytest.approx(17.0, abs=1.0)


@pytest.mark.parametrize("name, nh, nh0, n_solo, table, tol", [
    ("C24H12", 12, 12, 0, "table_B1_coronene.csv", 0.5),
    ("C24H12", 13, 12, 0, "table_B1_coronene.csv", 0.5),       # superH with parent modes
    ("C54H18", 18, 18, 6, "table_B2_circumcoronene.csv", 0.5),
    ("C96H24", 24, 24, 12, "table_B3_circumcircumcoronene.csv", 0.6),
])
def test_andrews16_eq7_emulation_reproduces_table_b(pah_states, malloci2007, name, nh, nh0, n_solo, table, tol):
    """Andrews+16 Table B is eq. 7, the sink-free average of k_i over the
    stationary distribution. With all absorptions heating and a Kurucz 15000 K
    field, measured max |dex| over the channels at G0 = 1e2: 0.10 (C24H12),
    0.11 (C24H13), 0.17 (C54H18), 0.35 (C96H24) (re-measured at clean-up
    topic 10; 0.17, 0.08, 0.27, 0.52 recorded earlier). With ionising photons removed from the
    heating it is -0.5 to -1.5 dex, which is the evidence for the
    all-absorptions-heat reading. Tolerance 0.5 dex (0.6 for C96H24): Table B
    fits their own code with no error bars, and the card's own ambiguities
    (eq. 8 k_IR weighting, whether ionising photons heat) are ~0.5 dex, so no
    row is held tighter than the paper (topic 10 D1(b); C24 was 0.3)."""
    import pandas as pd
    from pycalima._paths import get_external_data_path
    from pycalima.pahchem.andrews16 import Andrews16State, channels

    sp = PAHSpecies.from_states_file(pah_states / f"{name}_0.dat")
    st = Andrews16State(sp, nh0, n_solo, 0)
    st.k = {c: rates.arrhenius_effective_temperature(sp.freqs_cm, st.cm.energy_cm, Ea * EV, dS)
            for c, (Ea, dS) in channels(nh, nh0, n_solo, 0).items()}
    sigma = (photo.sigma_malloci_coronene(0, E_PH) if sp.nc == 24 else photo.sigma_li_draine(sp.nc, 0, E_PH))
    g0 = 1e2
    r = st.rates(E_PH, sigma, fields.kurucz(15000, g0))
    row = pd.read_csv(get_external_data_path(table)).query("Z == 0 and NH == @nh").iloc[0]
    dex = {c: float(np.log10(k / 10 ** sum(row[f"{c}_loss_p{i}"] * np.log10(g0) ** i for i in range(5))))
           for c, k in r.k_eq7.items()}
    record_gate(f"andrews16_tableB_{name[:3]}H{nh}", dex, kind="reproduction", paper="Andrews+16",
                target="Table B, k_i(G0 = 1e2) of eq. 7", quantity="log10(ours/theirs) per channel",
                tolerance=f"{tol} dex", paper_uncertainty="no error bars; ~0.5 dex from the card's ambiguities")
    for c, d in dex.items():
        assert abs(d) < tol, (c, d)
    assert sum(r.network_rates.values()) <= r.r_abs


def test_andrews16_neutral_sticking_rises_with_ea(pah_states):
    """Andrews+16 App. A.3: the neutral sticking rises with EA (which falls with N_H, eq. 1) and is unity for
    EA >~ 1 eV. The network used sticking 1 for every neutral, which overstated coronene attachment
    (EA 0.47 eV) by orders of magnitude."""
    from pycalima.pahchem import chemistry
    from pycalima.pahchem.andrews16 import Andrews16Model

    modes = {}
    for f in sorted(pah_states.glob("C24*.dat")):
        sp = PAHSpecies.from_states_file(f)
        modes[(sp.charge, sp.nh)] = sp
    if (-1, 12) not in modes:
        pytest.skip("model_data/PAH_states/ has no C24H12_-1.dat")
    m = Andrews16Model("C24", modes, de_cm=150.0)
    s = [m.sticking_neutral(nh, 100.0) for nh in (8, 12, 14)]           # EA 0.87, 0.47, 0.27 eV
    assert s[0] > 0.9 and s[0] > s[1] > s[2] and s[1] < 0.1
    net = m.network(m.photo_rates(1e2), 1e4, 1.0, 100.0)
    rec = next(p for p in net.processes if p.name == "recombination")
    z0, n12 = m.charges.index(0), m.nh_values.index(12)
    assert rec.rate[z0, n12] == pytest.approx(chemistry.electron_capture(24, 0, 100.0, sticking=s[1]))
    assert Andrews16Model("C24", modes, sticking_neutral=1.0).sticking_neutral(12, 100.0) == 1.0


def test_baseline_rates_are_physical_and_respond_to_g0(pah_states):
    """Baseline (sink cascades): every photo-rate <= r_abs; more UV per H atom
    means more dehydrogenation and more cations."""
    from dataclasses import replace
    from pycalima.pahchem.baseline import BaselineModel, Environment, Params

    sp = PAHSpecies.from_states_file(pah_states / "C54H18_0.dat")
    model = BaselineModel("C54", sp, Params(de_cm=600.0, e_max_ev=40.0), _anion(pah_states, "C54H18"))
    low = Environment("low", 1e3, 1e4, 4.0, 400.0)
    high = replace(low, g0=1e5)
    pr = model.photo_rates(high)
    r_abs = fields.kurucz(15000, high.g0).photon_rate(photo.sigma_li_draine(54, 0, E_PH), E_PH)
    assert all(v.get("H", 0) + v.get("H2", 0) <= r_abs for (z, _), v in pr.items() if z == 0)
    s_low, s_high = model.summary(low), model.summary(high, pr)
    assert s_high["f_dehydrogenated"] > s_low["f_dehydrogenated"]
    assert s_high["f_cation"] > s_low["f_cation"]


def test_h2_formation_counts_eley_rideal_and_h2_loss():
    net = _toy_network(g0=1e2, nH=1e3)
    f = net.steady_state()
    flux = net.fluxes(f)
    assert net.h2_formation_rate(f) == pytest.approx(flux["H2 loss"] + flux["Eley-Rideal"])


# ===========================================================================
# M6: N-D tables for the solver and RAMSES
# ===========================================================================

def _toy_axes():
    return {"log_g0": np.array([0.0, 2.0, 4.0]), "log_nh": np.array([1.0, 3.0]),
            "log_t": np.array([2.0, 3.0]), "log_xe": np.array([-5.0, -4.0, -3.0])}


def test_pahchem_nd_table_round_trip_and_clamping(tmp_path):
    from pycalima.pahchem.export_pah_tables import write_nd_table
    from pycalima.solvers.table_io import build_pah_photolysis_interpolator_nd, read_pah_nd_table

    axes = _toy_axes()
    grid = np.meshgrid(*axes.values(), indexing="ij")
    values = 1.5 * grid[0] - 0.7 * grid[1] + 0.2 * grid[2] + 0.1 * grid[3]      # multilinear
    path = tmp_path / "pahchem_dissociation_PAHBin_01.dat"
    write_nd_table(path, axes, values, ["# test"])
    ax, back = read_pah_nd_table(path)
    assert all(np.allclose(a, b) for a, b in zip(ax, axes.values()))
    assert np.allclose(back, values, atol=1e-6)
    ev, _ = build_pah_photolysis_interpolator_nd(path)
    assert ev(1.0, 2.0, 2.5, -4.5) == pytest.approx(1.5 - 1.4 + 0.5 - 0.45, abs=1e-6)
    assert ev(9.0, 2.0, 2.5, -4.5) == pytest.approx(ev(4.0, 2.0, 2.5, -4.5))    # clamped


def test_solver_loads_pahchem_table_and_passes_t_and_xe(tmp_path):
    from types import SimpleNamespace
    from pycalima.pahchem.export_pah_tables import write_nd_table
    from pycalima.solvers.dust_init import _load_pah_photolysis_table
    from pycalima.solvers.dust_rates import pah_photolysis_rate

    axes = _toy_axes()
    grid = np.meshgrid(*axes.values(), indexing="ij")
    write_nd_table(tmp_path / "pahchem_dissociation_PAHBin_01.dat", axes, -10.0 + grid[2] + grid[3], ["#"])
    interp, ndim = _load_pah_photolysis_table("PAHBin_01", tmp_path, "pahchem")
    assert ndim == 4 and interp is not None
    assert _load_pah_photolysis_table("PAHBin_01", tmp_path, "RM2026") == (None, 2)

    m_c = 12.011 * 1.66054e-24
    pb = SimpleNamespace(is_cluster=False, dissociation_interp=interp, dissociation_ndim=4,
                         mpah=54 * m_c, bin_index=0, smallr_pah=0.0)
    state = SimpleNamespace(local_G0=100.0, local_nH=100.0, local_Tk=1000.0, local_ne=0.01,
                            el_names=["H", "He", "C"], el_atomic_mass_g=[1.0, 4.0, m_c], pah_bins=[pb])
    y_dust, dydt_gas, dydt_dust = np.array([1e-20]), np.zeros(3), np.zeros(1)
    pah_photolysis_rate(state, np.zeros(3), y_dust, dydt_gas, dydt_dust)
    k = 10 ** (-10.0 + 3.0 + np.log10(0.01 / 100.0))                     # log T = 3, log x_e = -4
    assert -dydt_dust[0] == pytest.approx(k * 1e-20 / pb.mpah * 2 * m_c, rel=1e-6)
    assert dydt_gas[2] == pytest.approx(-dydt_dust[0])


def test_pahchem_carbon_loss_falls_with_density(pah_states):
    """At fixed G0 more H atoms keep the skeleton hydrogenated, so less of it
    is bare and carbon loss drops; k_C2 tracks the bare fraction."""
    from pycalima.pahchem.baseline import BaselineModel, Params
    from pycalima.pahchem.export_pah_tables import compute_bin_table

    sp = PAHSpecies.from_states_file(pah_states / "C54H18_0.dat")
    bare = PAHSpecies.from_states_file(pah_states / "C54_0.dat")
    model = BaselineModel("C54", sp, Params(de_cm=600.0, e_max_ev=40.0), _anion(pah_states, "C54H18"))
    axes = {"log_g0": np.array([4.0]), "log_nh": np.array([1.0, 2.0, 4.0]),
            "log_t": np.array([2.0]), "log_xe": np.array([-4.0])}
    log_k, aux = compute_bin_table(model, bare, axes, progress=lambda *_: None)
    k = log_k[0, :, 0, 0]
    assert np.all(np.diff(k) < 0), k
    assert aux["f_bare"][0, 0, 0, 0] > 0.9 > aux["f_bare"][0, 2, 0, 0]


def test_pahchem_carbon_loss_parameter_sets(pah_states):
    """Bare C54 at G0 = 1e4 (Draine, neutral), in carbon atoms per second.

    Measured (de = 200 or 600 cm^-1 alike): Micelotta+10b 6.1e-8, Leger+89
    C+C2+C3 1.5e-12, C60+ cage 5.2e-15. The default is Leger+89
    (pahchem_baseline.toml)."""
    from pycalima.pahchem.baseline import BaselineModel, Environment, Params

    sp = PAHSpecies.from_states_file(pah_states / "C54H18_0.dat")
    bare = PAHSpecies.from_states_file(pah_states / "C54_0.dat")
    env = Environment("t", 1e4, 1.0, 1.0, 100.0, teff_k=None)
    r = {name: BaselineModel("C54", sp, Params(carbon_loss=name, de_cm=600.0, e_max_ev=40.0))
         .carbon_loss_rates(env, bare)[0] for name in ("micelotta10b", "leger89", "c60_cage", "c60_berne15")}
    assert Params().carbon_loss == "leger89"
    assert r["micelotta10b"] > 1e3 * r["leger89"] > 1e5 * r["c60_cage"] > 0, r
    assert r["c60_cage"] > r["c60_berne15"] > 0, r     # Matt+01's is the faster C60 set below ~9200 K (topic 6, D-4)


def test_carbon_loss_cache_follows_the_bare_skeleton(pah_states):
    """G-BM (ii), clean-up topic 6 F-1: on one BaselineModel a second ``carbon_loss_rates`` call with another bare
    skeleton returns that skeleton's rates, those of a fresh model, not the first call's (C24 at G0 1e3: x30 before)."""
    from dataclasses import replace

    from pycalima.pahchem.baseline import BaselineModel, Environment, Params

    sp = PAHSpecies.from_states_file(pah_states / "C24H12_0.dat")
    other = replace(sp.stripped(0), einstein_a=10.0 * sp.stripped(0).einstein_a)
    env = Environment("t", 1e3, 1.0, 1.0, 100.0, teff_k=None)
    bm = BaselineModel("C24", sp, Params(de_cm=600.0, e_max_ev=40.0))
    first, second = bm.carbon_loss_rates(env), bm.carbon_loss_rates(env, other)
    fresh = BaselineModel("C24", sp, Params(de_cm=600.0, e_max_ev=40.0)).carbon_loss_rates(env, other)
    assert second[0] != first[0] and second == fresh


def test_export_header_records_the_pahdb_bare_uids(pah_states, tmp_path):
    """F-3 (clean-up topic 6): ``export_pah_tables.main`` takes each bin's bare skeletons by charge from PAHdb v4.00 and
    records their UIDs in the table header (one G0 node, one n_H, T and x_e). The default config's one PAH bin with a
    PAHdb parent takes C54H18 (UIDs +0: 704, +1: 705), checked here; C96's (708, 709, 710) are checked in
    test_pahdb_bare_skeletons_by_charge."""
    import v400_records

    from pycalima.pahchem import export_pah_tables as X

    axes = {"log_g0": np.array([3.0]), "log_nh": np.array([2.0]), "log_t": np.array([2.0]), "log_xe": np.array([-3.0])}
    with pytest.warns(UserWarning, match="stale"):          # v1 is stale until the v2 re-export (topic 9, G1)
        out = X.main(output_dir=tmp_path, axes=axes, states_dir=pah_states, workers=1, records=v400_records.records())
    files = sorted(tmp_path.glob("pahchem_dissociation_*.dat"))
    assert out["file_count"] == len(files) > 0
    for f in files:
        head = "".join(line for line in f.read_text().splitlines(True) if line.startswith("#"))
        assert "bare skeleton PAHdb v4.00 UIDs" in head
    c54 = [f for f in files if "molecule C54H18;" in f.read_text()]
    assert c54
    uids = X.pahdb_bare_skeletons(X.PARENT_UIDS[54], v400_records.records())
    want = "bare skeleton PAHdb v4.00 UIDs " + ", ".join(f"{z:+d}: {u}" for z, (u, _) in sorted(uids.items()))
    for f in c54:
        assert want in f.read_text(), want


def test_table_writers_are_atomic(tmp_path, monkeypatch):
    """Clean-up topic 9, A2: a write that fails half-way (here: an unformattable value after ten good ones; a pickle
    that raises after writing some bytes) leaves the old file as it was and no temporary file; a good write replaces
    it. ``export_pah_tables.write_nd_table`` / ``atomic_write`` (also ``hydrogen_tables.write_bin``) and the PAHdb
    index pickle of ``ames_suite.xml_index``."""
    import pickle

    from pycalima.pahchem import ames_suite
    from pycalima.pahchem import export_pah_tables as X

    axes = {k: np.array([0.0]) for k in ("log_g0", "log_nh", "log_t", "log_xe")}
    path = tmp_path / "t.dat"
    X.write_nd_table(path, axes, np.array([1.0]), ["# old"])
    old = path.read_bytes()
    with pytest.raises(ValueError):
        X.write_nd_table(path, axes, np.array([1.0] * 10 + ["x"], dtype=object), ["# new"])
    assert path.read_bytes() == old and sorted(tmp_path.iterdir()) == [path]
    X.write_nd_table(path, axes, np.array([2.0]), ["# new"])
    assert path.read_bytes() != old and sorted(tmp_path.iterdir()) == [path]

    xml = tmp_path / "x.xml"
    xml.write_text("<pahdatabase/>")
    monkeypatch.setattr(ames_suite, "read_xml", lambda p: [{"uid": 1}])
    cache = tmp_path / "idx"
    assert ames_suite.xml_index(xml, cache) == [{"uid": 1}]
    (pkl,) = cache.iterdir()
    good = pkl.read_bytes()

    def half(obj, fh, protocol=None):
        fh.write(b"\x80\x05trunc")
        raise OSError("killed")
    pkl.unlink()
    monkeypatch.setattr(pickle, "dump", half)
    with pytest.raises(OSError):
        ames_suite.xml_index(xml, cache)
    assert list(cache.iterdir()) == []                   # no truncated pickle for the next reader to crash on
    monkeypatch.undo()
    monkeypatch.setattr(ames_suite, "read_xml", lambda p: [{"uid": 1}])
    ames_suite.xml_index(xml, cache)
    assert pkl.read_bytes() == good


def test_table_stamps_follow_the_physics_and_the_params(tmp_path, monkeypatch):
    """Clean-up topic 9, B2 (C14): ``_keys.table_stamp`` changes with a Params default and with the physics salt; a
    pahchem-nd table or a group table whose stamp no longer matches the code warns when read, and one that matches
    does not; the table values are untouched by the stamp."""
    import warnings
    from dataclasses import fields, replace

    from pycalima.pahchem import _keys, group_tables
    from pycalima.pahchem import export_pah_tables as X
    from pycalima.pahchem.baseline import Params
    from pycalima.solvers import table_io

    p = Params()
    s0 = _keys.table_stamp(p)
    f = next(f for f in fields(p) if isinstance(getattr(p, f.name), float))
    assert _keys.table_stamp(replace(p, **{f.name: getattr(p, f.name) * 1.5})) != s0
    axes = {k: np.array([0.0, 1.0]) for k in ("log_g0", "log_nh", "log_t", "log_xe")}
    vals = np.arange(16.0).reshape(2, 2, 2, 2)
    X.write_nd_table(tmp_path / "t.dat", axes, vals, [f"# Stamp: {s0}"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = table_io.read_pah_nd_table(tmp_path / "t.dat")[1]
        assert group_tables.stale_stamps(f"x=1 {s0}", p) == []
    assert np.array_equal(got, vals)
    monkeypatch.setattr(_keys, "LOSS_MACHINERY_VERSION", 99)
    with pytest.warns(UserWarning, match="physics salt"):
        table_io.read_pah_nd_table(tmp_path / "t.dat")
    assert len(group_tables.stale_stamps(f"x=1 {s0}", replace(p, **{f.name: 0.0}))) == 2


@pytest.mark.slow
def test_v2_export_round_trips_and_is_the_population_at_its_nodes(tmp_path):
    """Clean-up topic 9, G1 (the user's D1): ``export_v2``'s two-bin test export (C24H12 and C54H18 bins, 2 x 1 x 1 x 1 x 2
    nodes, zeta 0 and 1e-16): ``read_pah_nd_table_v2`` gives back the axes and every column exactly (%.17g) without a
    stale-stamp warning; a cell is ``v2_cell`` of a fresh Population at that node to 1e-12, its carbon column
    ``destruction_rates``' "carbon" / 2; the shares lie in [0, 1] and cation + anion <= 1 (to 1e-12), the fold rate >= 0;
    ``read_pah_nd_table`` refuses a v2 file."""
    import warnings

    import v400_records

    from pycalima.pahchem import export_pah_tables as X
    from pycalima.pahchem import population as P
    from pycalima.solvers import table_io

    lib = [m for m in P.library_v400(v400_records.records(), min_nc=24, max_nc=54)   # one molecule per bin: a test
           if m.name in ("C24H12 (18)", "C54H18 (37)")]
    axes = {"log_g0": np.array([0.0, 3.0]), "log_nh": np.array([2.0]), "log_t": np.array([2.0]),
            "log_xe": np.array([-3.0]), "log_zeta": np.array([X.ZETA_OFF, -16.0])}
    paths = X.export_v2([("b24", 24, 25), ("b54", 54, 55)], tmp_path, axes=axes, library=lib,
                        cache_dir=v400_records.cache_dir(), progress=lambda m: None)
    assert len(paths) == 2
    for path in paths:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got_axes, cols = table_io.read_pah_nd_table_v2(path)
        assert [a.tolist() for a in got_axes] == [axes[k].tolist() for k in X.V2_AXES]
        assert tuple(cols) == X.V2_COLUMNS
        for c in ("f_cation", "f_anion", "f_dehydrogenated", "f_bare"):
            assert np.all((cols[c] >= 0.0) & (cols[c] <= 1.0 + 1e-12)), c   # a sum of shares: 1 + 1 ulp on megatron
        assert np.all(cols["f_cation"] + cols["f_anion"] <= 1.0 + 1e-12)
        assert np.all(cols["log_k_fold"] >= X.FLOOR) and np.all(cols["h2_per_pah_per_s"] >= 0.0)
        with pytest.raises(ValueError, match="v2"):
            table_io.read_pah_nd_table(path)
    from pycalima.pahchem.group_tables import nc_range_weights

    mols = [m for m, x in zip(lib, nc_range_weights(lib, 54, 55)) if x > 0.0]
    pop = P.Population(mols, {"all": (1.0, 1e4)}, cache_dir=v400_records.cache_dir())
    cols = table_io.read_pah_nd_table_v2(paths[1])[1]
    node = (1, 0, 0, 0, 1)
    env = X.v2_environment(*(axes[k][i] for k, i in zip(X.V2_AXES, node)))
    want = X.v2_cell(pop, np.ones(len(mols)), env)
    for c in X.V2_COLUMNS:
        assert cols[c][node] == pytest.approx(want[c], rel=1e-12, abs=0.0), c
    assert 10.0 ** cols["log_k_carbon"][node] == pytest.approx(0.5 * np.mean(pop.destruction_rates(env)["carbon"]),
                                                               rel=1e-12)
    assert env.zeta_cr == 1e-16 and X.v2_environment(0.0, 2.0, 2.0, -3.0, X.ZETA_OFF).zeta_cr == 0.0


def test_conditions_card_has_sources_and_brackets():
    """environments/orion_bar.toml: every quantity has a source, an A-E confidence and
    `stated`; the least-ionising corner has the lower G0 sqrt(T)/n_e."""
    from pycalima.pahchem import conditions

    card = conditions.load("orion_bar")
    for t in card["region"]["templates"]:
        for q in ("g0", "n_h", "n_h_atomic", "t_gas"):
            e = card[t][q]
            assert e["source"] and e["confidence"] in "ABCDE" and isinstance(e["stated"], bool), (t, q)
        assert ("n_e" in card[t]) != ("x_e" in card[t]), t
        env = conditions.bracketing_environments("orion_bar", t)
        gamma = {k: v.g0 * np.sqrt(v.temperature_k) / v.n_e for k, v in env.items()}
        assert all(v.n_h <= conditions.bounds(card[t]["n_h"])[1] for v in env.values()), t   # atomic <= total
        assert gamma["least ionising"] < gamma["most ionising"], t
