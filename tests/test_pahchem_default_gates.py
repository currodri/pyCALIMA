"""Default-model gates (clean-up topic 10 F1, the user's D5(b)): pahchem's defaults, ``Params()``, against published data
and models.

The reproductions run their papers' configurations, so none of them tests the default model. These gates do. Each one
records its value (``tests/_gates.py``) and asserts only a wide band: the source's own uncertainty, or a stated
model-disagreement band. A miss outside the band is a strict xfail recorded as an open problem (UNRESOLVED), never closed
by tuning a default.

- G1: cation electron recombination at 300 K of the default capture (``lab_cold``) against the measurements, 2 sigma.
- G2: <Z> of C24H12 and C54H18 at psi = G0 sqrt(T)/n_e = 1e2, 1e3, 1e4 (Draine, 100 K) against WD01 per grain, |d<Z>| <= 0.5.
- G3: the 50 % total-dehydrogenation G0 of C54H18 at Montillaud+13's Fig. 10 cell, recorded only (UNRESOLVED U66, with G4).
- G4: k_H(G0 = 1e2-1e4) of neutral C24H12 and C54H18 from the default bases (Kurucz 15 kK) against Andrews+16's network
  rate r_abs P_H (their model through pahchem's emulation; Table B's eq. 7 recorded alongside), 1 dex.

G2-G4 build the default bases and sequential-product tables of two molecules in three field shapes: G2's shape alone took
58 min cold on the laptop with 2 workers (topic 10, 2026-12-27; nearly all of it the sequential tables), seconds warm.
They are ``slow`` (megatron), read and write the shared basis cache that the check scripts use
(``<model_data>/pahchem_population_basis``, keyed on the physics), and depend on clean-up topic 9's speed-ups (A4/A5) to
be cheap cold.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from _gates import record_gate

from pycalima.pahchem import labdata
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

# --- G1 ----------------------------------------------------------------------------------------------------------------

_LAB = labdata.electron_recombination()

#: G1 cations outside their band at 2026-12-27 (UNRESOLVED U64, not tuned)
G1_MISSES = {
    "benzene": "model/measured 0.16 (-2.8 sigma), an extrapolation: lab_cold is fitted at N_C 10-16 and benzene has N_C = 6",
    "acenaphthene": "model/measured 2.85 (+4.6 sigma) on a photo-ion (FlAPI) rate lab_cold is fitted to: its own fit residual "
                    "is +3.1 sigma in log; azulene (N_C 10) recombines 2.2x faster than acenaphthene (N_C 12), which no "
                    "sticking rising with N_C can follow",
}


def _g1_params():
    return [pytest.param(sp, id=sp, marks=[pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"G1 (UNRESOLVED U64): {G1_MISSES[sp]}")]
                         if sp in G1_MISSES else []) for sp in dict.fromkeys(_LAB.species)]


@pytest.mark.parametrize("species", _g1_params())
def test_g1_default_capture_recombines_cations_as_measured(species):
    """The default capture coefficient of the cation (BT94 x ``lab_cold`` sticking, which depends on N_C only; equal to the
    fit's own model) against the measured alpha(300 K) within twice the quoted uncertainty (27-60 %). Where two
    measurements of one cation disagree beyond their errors (naphthalene: Abouelaziz+93 3e-7, Wiens+15 9e-7, both from
    charge-transfer ions), the band spans both. Photo-ions (FlAPI): azulene, acenaphthene, anthracene, pyrene, the four
    rates lab_cold is fitted to; charge-transfer ions (FALP-MS, VENDAMS, possibly internally hot): benzene, naphthalene,
    phenanthrene, fluoranthene.

    So for the four photo-ion cations G1 is partly a self-consistency check of the fit, not an independent test of the
    default; the four charge-transfer ones are independent of it. The band is linear in the quoted error, as the papers
    give it: where 2 sigma exceeds 100 % (fluoranthene, 60 %) its lower edge is 0, so that cation cannot fail low. No floor
    is added (it would be ad hoc)."""
    rows = _LAB[_LAB.species == species]
    nc = int(rows.n_c.iloc[0])
    k = P.capture_coefficient(types.SimpleNamespace(nc=nc, name=species), 1, 300.0, Params())
    lo = float(np.min(rows.k_cm3_s * np.clip(1.0 - 2.0 * rows.err_frac, 0.0, None)))
    hi = float(np.max(rows.k_cm3_s * (1.0 + 2.0 * rows.err_frac)))
    record_gate(f"G1_{species}", {"model": k, "measured": rows.k_cm3_s.tolist(), "band": [lo, hi],
                                  "n_sigma": ((k / rows.k_cm3_s - 1.0) / rows.err_frac).tolist(),
                                  "ion_source": rows.ion_source.tolist()},
                kind="default", paper="; ".join(rows.source),
                target="alpha(300 K) of the cation" + (" (a lab_cold fit point)" if (rows.ion_source == "photo").all() else ""),
                quantity="capture coefficient [cm^3 s^-1]", tolerance="2 sigma (spanning disagreeing measurements)",
                paper_uncertainty=", ".join(f"{e:.0%}" for e in rows.err_frac), topic="F1 G1")
    assert lo <= k <= hi


# --- G2-G4: Population(Params()) ---------------------------------------------------------------------------------------

NAMES = ("C24H12 (18)", "C54H18 (37)")


@pytest.fixture(scope="module")
def default_population():
    from pycalima import _paths
    from pycalima._datasets import DatasetUnavailable

    basis_dir = _paths.get_model_data_dir() / "pahchem_population_basis"
    if not basis_dir.is_dir():
        # never start the cold build (58 min on the laptop) by accident: the hub and megatron have the shared cache
        pytest.skip(f"no shared basis cache at {basis_dir}")
    try:
        lib = P.library_v400(cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")
    except DatasetUnavailable:
        pytest.skip("PAHdb v4.00 not installed (pahdb-theoretical-v4-00)")
    by = {m.name: m for m in lib}
    if not all(n in by for n in NAMES):
        pytest.skip("needs the PAHdb v4.00 library (pahdb-theoretical-v4-00)")
    return P.Population([by[n] for n in NAMES], {"all": (1.0, 1e4)}, params=Params(),
                        cache_dir=basis_dir)


#: G2 cells outside |d<Z>| <= 0.5 at 2026-12-27 (UNRESOLVED U65, not tuned)
G2_MISSES = {("C54H18 (37)", 1e4): "<Z> 0.20 against WD01's 0.82 (d<Z> = -0.62)"}


def _wd01_mean_charge(nc, n_e, temperature_k):
    """<Z> of WD01's graphite grain of the same carbon count, a = 10 A (N_C/468)^(1/3), in the Mathis field at G = 1 Habing
    (check_wd01b_alpha's own code path; models/dust_charge is not edited)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnostics" / "pahchem"))
    import check_wd01b_alpha as W

    r = W._alpha_full((1.0 / W.mathis_G(), n_e, temperature_k, "graphite", float(W.radius_cm(nc)), "WD01"))
    return float(r[len(W.R.ION_INDEX) + 2])


def _g2_params():
    return [pytest.param(n, psi, id=f"{n.split()[0]}-psi{psi:g}",
                         marks=[pytest.mark.slow] + ([pytest.mark.xfail(strict=True, raises=AssertionError,
                                                                               reason=f"G2 (UNRESOLVED U65): "
                                                                                             f"{G2_MISSES[(n, psi)]}")]
                                                     if (n, psi) in G2_MISSES else []))
            for psi in (1e2, 1e3, 1e4) for n in NAMES]


@pytest.mark.parametrize("name, psi", _g2_params())
def test_g2_default_mean_charge_against_wd01(default_population, name, psi):
    """<Z> at G0 = 1 (Draine with old stars), T = 100 K, n_e = sqrt(T)/psi, n_H = 0, n(H+) = n_e, against WD01 per grain.
    WD01 is a published model with its own grain physics (Mathis field, bulk graphite), so the band is a model-disagreement
    band, |d<Z>| <= 0.5, as check_wd01_per_size's 0.36-0.48 offsets at psi <= 1e3 suggest."""
    pop = default_population
    T = 100.0
    ne = np.sqrt(T) / psi
    f = pop.charge_matrix(Environment("g2", 1.0, 0.0, ne, T, None, ions=(("H+", ne),)))
    s = NAMES.index(name)
    z = float(f[s] @ np.array(pop.zs, float))
    z_wd = _wd01_mean_charge(pop.library[s].nc, ne, T)
    record_gate(f"G2_{name.split()[0]}_psi{psi:g}", {"pahchem": z, "wd01": z_wd, "delta": z - z_wd}, kind="default",
                paper="Weingartner & Draine 2001", target="<Z> per grain", quantity="<Z>", tolerance="|d<Z>| <= 0.5",
                paper_uncertainty="model (no stated error)", topic="F1 G2")
    assert abs(z - z_wd) <= 0.5


@pytest.mark.slow
def test_g3_default_c54_dehydrogenation_at_montillaud_fig10(default_population):
    """f(N_H = 0) of C54H18 on a G0 scan (1e2-1e6) at Montillaud+13's Fig. 10 cell (nH = 1276, n(H) = 0.5 nH,
    n_e = 1.4e-4 nH, 100 K, Draine without old stars: Population has no Mathis shape), and the 50 % G0 against their
    contour point (G0 44.46). Recorded only: the montillaud13 module's own offset there is +1.38 dex
    (test_montillaud13_fig10_contour_offset), and check_montillaud13_fig10 --model population measured a median +3.13
    on the full grid (topic 5a)."""
    g0_m13, nh = 44.4561, 1275.63
    pop = default_population
    g0 = 10 ** np.arange(2.0, 6.01, 0.125)
    s = NAMES.index("C54H18 (37)")
    fz = np.array([pop._chain_distributions(Environment("m13", g, 0.5 * nh, 1.4e-4 * nh, 100.0, None,
                                                        optical_isrf=0.0))[s][0] for g in g0])
    i = int(np.argmax(fz > 0.5))
    # i = 0: above 0.5 at the first node, or never; no crossing on the scan, recorded as NaN and failed below
    off = float(np.interp(0.5, fz[i - 1:i + 1], np.log10(g0[i - 1:i + 1])) - np.log10(g0_m13)) if i > 0 else float("nan")
    record_gate("G3_C54H18_fig10_offset", {"offset_dex": off, "f_nh0": dict(zip(np.log10(g0).round(3), fz))},
                kind="default", paper="Montillaud+13", target="Fig. 10, 50 % contour at nH = 1276",
                quantity="log G0(50 %) - log G0(theirs)", tolerance="recorded only",
                paper_uncertainty="none stated", topic="F1 G3")
    assert i > 0, f"no 50 % crossing of f(N_H = 0) on G0 = {g0[0]:g}-{g0[-1]:g} (f = {fz[0]:.3g}-{fz[-1]:.3g})"
    assert np.all((fz >= 0) & (fz <= 1 + 1e-9)) and np.all(np.diff(fz) >= -1e-9)    # a fraction, rising with G0


#: G4 cells outside 1 dex at 2026-12-27 (UNRESOLVED U66, with U28: the default H loss is ~1 dex slower than Andrews',
#: as G3 is +3.12 dex past Montillaud's contour), log10(ours / Andrews' network rate)
G4_MISSES = {("C24H12 (18)", 1e2): -1.09, ("C24H12 (18)", 1e3): -1.12, ("C24H12 (18)", 1e4): -1.19,
             ("C54H18 (37)", 1e3): -1.13, ("C54H18 (37)", 1e4): -1.32}
G4_PARENTS = {"C24H12 (18)": ("C24H12", 12, 0, "table_B1_coronene.csv"),
              "C54H18 (37)": ("C54H18", 18, 6, "table_B2_circumcoronene.csv")}


def _g4_params():
    return [pytest.param(n, g, id=f"{n.split()[0]}-G0{g:g}",
                         marks=[pytest.mark.slow] + ([pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
                             f"G4 (UNRESOLVED U66, with U28): {G4_MISSES[(n, g)]:+.2f} dex against Andrews' network rate"))]
                             if (n, g) in G4_MISSES else []))
            for n in G4_PARENTS for g in (1e2, 1e3, 1e4)]


def _andrews_network_rate(formula, nh0, n_solo, g0):
    """(r_abs P_H, eq. 7 k_H) [s^-1] of pahchem's Andrews+16 emulation (``andrews16.Andrews16State``) in the Kurucz
    15000 K field: the inputs of test_andrews16_eq7_emulation_reproduces_table_b."""
    from pycalima import _paths
    from pycalima.pahchem import fields, photo, rates
    from pycalima.pahchem.andrews16 import Andrews16State, channels
    from pycalima.pahchem.molecule import PAHSpecies

    path = _paths.get_model_data_dir() / "PAH_states" / f"{formula}_0.dat"
    if not path.exists():
        pytest.skip("model_data/PAH_states/ has no PAHdb mode files")
    sp = PAHSpecies.from_states_file(path)
    st = Andrews16State(sp, nh0, n_solo, 0)
    ev = 8065.544
    st.k = {c: rates.arrhenius_effective_temperature(sp.freqs_cm, st.cm.energy_cm, ea * ev, ds)
            for c, (ea, ds) in channels(nh0, nh0, n_solo, 0).items()}
    e = np.linspace(5.0, 13.6, 345)
    sigma = photo.sigma_malloci_coronene(0, e) if sp.nc == 24 else photo.sigma_li_draine(sp.nc, 0, e)
    r = st.rates(e, sigma, fields.kurucz(15000, g0))
    return r.network_rates["H"], r.k_eq7["H"]


@pytest.mark.parametrize("name, g0", _g4_params())
def test_g4_default_k_h_against_andrews16(default_population, malloci2007, name, g0):
    """The first-H-loss photo-rate of the neutral intact parent in the Kurucz 15000 K field from the default basis (West+18
    RRKM, sequential products, default cross sections) against Andrews+16's network rate r_abs P_H, within 1 dex.

    The target is pahchem's own emulation of Andrews+16 (``andrews16``, on Malloci+07 coronene or Li & Draine sigma), not a
    published number: their network rate was never tabulated. So G4 compares the default with another pahchem
    configuration, validated only through eq. 7 against Table B.

    Like for like: both are rates per molecule in the field, bounded by its absorption rate. Table B is not: it tabulates
    their eq. 7, the sink-free average of k_H(T) over the temperature distribution, which for coronene exceeds the
    absorption rate ~50x (1.5e-4 against 2.4e-6 s^-1 at G0 = 1e2). Andrews' network rate is r_abs P_H with P_H from their
    eq. 8, computed with pahchem's emulation of their model (``andrews16``), which reproduces Table B to 0.10-0.35 dex
    (test_andrews16_eq7_emulation_reproduces_table_b); Table B's eq. 7 value is recorded alongside. 1 dex is a
    model-disagreement band: the two H-loss laws differ by design (RRKM against Arrhenius T_e)."""
    import pandas as pd

    from pycalima._paths import get_external_data_path

    formula, nh0, n_solo, table = G4_PARENTS[name]
    pop = default_population
    mol = pop._own(pop.library[NAMES.index(name)])                 # StateBasis.k_h_at until clean-up topic 9 (C1)
    ours = P.first_h_loss_rate(P._basis_inputs(mol, 0, ("kurucz", 15000), pop.de_cm, pop.e_max_cm, pop.p), g0)
    network, eq7 = _andrews_network_rate(formula, nh0, n_solo, g0)
    row = pd.read_csv(get_external_data_path(table)).query("Z == 0 and NH == @nh0").iloc[0]
    table_b = 10 ** sum(row[f"H_loss_p{i}"] * np.log10(g0) ** i for i in range(5))
    dex = float(np.log10(max(ours, 1e-300) / network))
    record_gate(f"G4_{formula}_G0{g0:g}", {"ours": ours, "andrews_network": network, "dex": dex,
                                           "table_b_eq7": table_b, "emulation_eq7": eq7},
                kind="default", paper="pahchem emulation of Andrews+16 (andrews16)",
                target="network rate r_abs P_H of the emulation, not a published number (Table B eq. 7 recorded)",
                quantity="log10(ours/theirs) of k_H", tolerance="1 dex", paper_uncertainty="no error bars (their model)",
                topic="F1 G4")
    assert abs(dex) <= 1.0
