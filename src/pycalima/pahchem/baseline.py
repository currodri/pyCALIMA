"""The pahchem baseline model of one PAH family, for the sensitivity analysis.

Unlike ``montillaud13`` and ``andrews16``, this is pahchem's own physics, with
each input taken from the laboratory-gated pieces where they exist. The values
and their sources are in ``method_cards/pahchem_baseline.toml``.

- **Dissociation.** RRKM with transition states built from the West et al.
  (2018) iPEPICO (E0, dS(1000 K)) by their convention (5 lowest modes
  scaled). The path degeneracy is N_H for aromatic H loss and 1 for the
  odd-H radical, as their ESI k(E) implies
  (docs/physics/pah-photophysics/molecules-cascade.md).
  Superhydrogenated H loss uses E0 = 1.4 / 1.55 eV (Andrews+16).
- **Cascade.** The microcanonical IR cascade and multiphoton steady state of
  ``energy_me``, **with** dissociation sinks: rates are physical, at most
  r_abs.
- **Absorption.** Li & Draine sigma per charge; Jochims+96 yields, except
  cation -> dication with Wenzel+20 where it applies (N_C >= 32); ionising
  photons deposit nothing.
- **Charge and H chemistry.** the population ladder's IP/EA at N_H0 (``LADDER_THRESHOLDS``;
  Andrews+16's Table A.1 until clean-up topic 9), shifted at
  N_H != N_H0 by the Delta-SCF ladders of ``threshold_shifts`` (Andrews' 0.1 eV
  per missing H before 2026-11-10); BT94 electron capture with the population's sticking
  (``BaselineModel.capture_coefficients``: the cation factor of
  ``Params.capture_model``, and on neutrals the attachment fraction times the
  statistical s_e of ``attachment``); the Andrews+16 H addition,
  associative detachment and Eley-Rideal.

``Params`` holds every knob. ``sensitivity`` perturbs them one at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from pycalima.models.dust_charge import disruption
from pycalima.pahchem import chemistry, dos, energy_me, fields, photo, rates, threshold_shifts
from pycalima.pahchem.andrews16 import CORONENE_GEOMETRIC_A2, IONISATION, PARENTS
from pycalima.pahchem.molecule import CH_STRETCH_CM
from pycalima.pahchem.network import PAHNetwork

E_PH = np.linspace(5.0, 13.6, 345)

#: the thresholds [eV] of z -> z + 1 (z = -1 the EA) of the three parents at N_H0 on the population's ladder: PAHdb v4.00
#: (C24H12 (18), C54H18 (37), C96H24 (108)) under the default ``threshold_calibration`` "measured" (``population.
#: calibrate_thresholds``, ``state_threshold``; the top one is ``top_threshold``), for Andrews+16's charges. BaselineModel
#: takes them since clean-up topic 9 (G2, C19, the user's D2): before, Andrews+16 Table A.1's (C96 IP0 5.68, EA 0.56),
#: whose shifted bare skeleton put C96's neutral 0.45 eV above the ladder's. Pinned to the population by
#: test_pahchem_destruction_invariants::test_baseline_thresholds_are_the_population_ladder
LADDER_THRESHOLDS = {"C24": {-1: 0.4841, 0: 7.3855, 1: 10.9092},
                     "C54": {-1: 1.5172, 0: 6.5105, 1: 8.9623, 2: 12.0715},
                     "C96": {-1: 2.1392, 0: 6.0136, 1: 7.8566, 2: 10.3880, 3: 12.6094}}


#: CH stretch modes scaled by ``Params.stretch_scale``: ``molecule.CH_STRETCH_CM`` [cm^-1], half-open [2600, 3200),
#: the window ``PAHSpecies.stripped`` removes from. The aliphatic CH2/CH3 stretches (2700-3000) are included: the scale
#: is measured on aromatic stretches only, and is assumed to hold for them as well.
#: lab / DFT ratio of the CH stretch to CH oop intensity, -0.29 dex: the median of 35 neutrals in the matrix-isolation
#: calibration (check_lab_band_strengths.py: PAHdb v4.00 6-31G* against PAHdb experimental v3.10), calibrated on
#: neutrals and applied to every charge. A matrix calibration, not for gas-phase emission (matrix and gas ratios
#: disagree, Lemmens+23 Intro). Opt-in: the default ``stretch_scale`` is 1, decided on the PDRs4All refit (clean-up
#: topic 8, D4): at 1 the model's 3.3/(11.0+11.2) is 0.70 of the observed for sourced_tdep (0.56-0.80 across the band
#: conventions), and "gas" and "matrix" lower it to 0.5-0.6 for a 2-4 % lower rms; the deficit is open (UNRESOLVED U57),
#: "gas" and "matrix" are brackets
MATRIX_STRETCH_SCALE = 10.0 ** -0.29
#: the former name of MATRIX_STRETCH_SCALE (until 2026-12)
LAB_STRETCH_SCALE = MATRIX_STRETCH_SCALE
#: the gas-phase counterpart, -0.17 dex (diagnostics/pahchem/check_gas_stretch_intensity.py): the median over
#: naphthalene, anthracene, pyrene and coronene of log10 1/(1 + x), with x = +45 / +11 / +54 / +60 % the B3LYP/6-31G*
#: C-H stretch intensities above the gas-phase experiment (Yang+17 section 2). Yang+17 compare absolute stretch
#: intensities, not stretch/oop: -0.17 dex holds only if the oop intensities are right in absolute terms, which no source
#: tests. Lemmens+23's oop/stretch factor 0.66 (-0.18 dex, sect. 3.1) is measured on PAHdb v3.20 (B3LYP/4-31G); their
#: ESI Table S2 gives the coronene family's 11.2/3.3 ratio within 4 % between 4-31G and 6-31G(d,p) (coronene 0.63 /
#: 0.65, C54H18 0.53 / 0.52, C96H24 0.44 / 0.44), so it carries over to v4.00 (6-31G*, no p on H: assumed alike) and
#: agrees with -0.17 dex; larger basis sets raise the ratio x1.4-1.5 (N07D). Mackie+22 find ~x2 (supports -0.29). The gas-phase 3 um band
#: is redistributed by Fermi resonances (Maltseva+15/16), so a harmonic stretch scale is an average over the band.
#: Calibrated on neutrals, applied to every charge; opt-in
GAS_STRETCH_SCALE = 10.0 ** -0.17
#: the stretch-scale choices of the fit scripts (``stretch_scale_value``)
STRETCH_SCALES = {"matrix": MATRIX_STRETCH_SCALE, "lab": MATRIX_STRETCH_SCALE, "gas": GAS_STRETCH_SCALE}


def stretch_scale_value(choice):
    """``Params.stretch_scale`` of a fit script's choice: "matrix" (or its old name "lab"), "gas", or a number."""
    return STRETCH_SCALES[choice] if choice in STRETCH_SCALES else float(choice)

def scaled_einstein_a(sp, params):
    """``sp.einstein_a`` with every mode times ``params.ir_scale`` and the CH-stretch modes (``CH_STRETCH_CM``,
    half-open) also times ``params.stretch_scale``: the Einstein A every cascade of every model uses, so both factors
    act in one place (until 2026-12 ``ir_scale`` acted in BaselineModel alone, and Population and FamilyEmission
    ignored it)."""
    if params.stretch_scale == 1.0 and params.ir_scale == 1.0:
        return sp.einstein_a
    f = sp.freqs_cm
    a = sp.einstein_a if params.ir_scale == 1.0 else sp.einstein_a * params.ir_scale
    if params.stretch_scale == 1.0:
        return a
    return a * np.where((f >= CH_STRETCH_CM[0]) & (f < CH_STRETCH_CM[1]), params.stretch_scale, 1.0)


@dataclass(frozen=True)
class Params:
    # dissociation: (E0 [eV], dS(1000 K) [J/K/mol]), RRKM with West+18's transition-state convention (clean-up topic 5a, B1).
    # Measured on cations (iPEPICO); applied to every charge and size. DFT puts the coronene cation's first H at 4.86-5.2 eV
    # (Holm+11, Paris+14, Castellanos+18a), above the lab's 4.41, and the neutral 0.1-0.5 eV below the cation; the
    # dication's sign is disputed (Holm -0.5, Paris +0.34 eV against the cation); no anion data. Ling+95 and Ling &
    # Lifshitz 98 print dS in eu (Andrews+16's 44.8 / 55.6 / -53.1 are those x 4.184; West+18's "literature" column prints
    # them under J/K/mol, mislabelled). The critical G0 is uncertain by orders of magnitude over West's own pairs
    # (diagnostics/pahchem/check_hydrogenation_sensitivity.py), not by the +-0.2 eV of earlier statements.
    # h_even: the first H, West+18 Table 1 R20 coronene+, 4.41 +- 0.83 eV, dS 12 +- 44 J/K/mol (1000 K)
    h_even: tuple = (4.41, 12.0)
    # h_odd: the radical's second H. E0: West+18 sect. 4.2's average of the sp2 second-H losses, earlier published data
    # included (Table 1's six sp2 radicals R10, R12, R16, R18, R23, R25 give 3.06 eV; all eight second-H entries 3.36).
    # dS: chosen, ~ the mean of Table 1's eight (10.6, scatter 28); not a West number
    h_odd: tuple = (3.16, 10.0)
    # h2: West+18 Table 1 R15 perylene+, 4.58 +- 1.3 eV, dS 40 +- 69 (R22 DB[a,e]P: 4.46, 56); the direct channel only
    # (Castellanos+18a: H2 through aliphatic isomers dominates for N_C >= 32, not modelled)
    h2: tuple = (4.58, 40.0)
    # population, both chains: what an H or H2 loss leaves (clean-up topic 5a, F1; the user's D5 (c), opt-in until topic
    # 8). "sequential" (the default since topic 8, E2, the user's D1 "sequential + sinks"): the product keeps
    # E - E0 - KER and may lose more H in the same event (``population.SeqCascade``), so the loss tables become rates of
    # events removing n = 1 ... 4 H (``Population._seq_ladders``; n > 4 counted as 4 and reported), the chains take -n
    # jumps (the joint chain the same events per charge, U27), and the emission cascades take the losses as sinks while
    # the products re-emit (E1). "cold": the product starts cold, and every loss event removes one H or one H2. ``loss_ker``: the kinetic energy each loss carries off, "klots" (k_B T
    # of the product at E - E0, statistical: no PAH measurement besides Ling+95's MIKES KER of pyrene+, 0.24-0.35 eV for H
    # and 0.61 eV for H2, at microseconds and high excess energy), "zero" (the upper bound on further losses), or a
    # number [eV] (a test hook: a huge one gives "cold"). Ling+95 checked (p. 48: 0.35 / 0.24 / 0.61 eV, the second
    # field-free region of a ZAB-2F, microseconds); Hansen+24: the KER is statistical at the product temperature, with
    # the finite-heat-capacity correction E/2C
    loss_products: str = "sequential"
    loss_ker: str | float = "klots"
    # the loss of an extra H of a super-hydrogenated state (both models; clean-up topic 5b, C1, C2):
    # - E0 (Z <= 0, Z > 0): Andrews+16 Table 2 from Bauschlicher & Ricca 2014 (C96H25, duo H); the lowest published value
    #   (cations 1.5-3.6 eV: Reitsma+14, Cazaux+16, Boschman+15 2.9; neutrals 1.45-3.25 eV: Rauls & Hornekaer 08; the
    #   solo position 2.2 / 1.8 / 2.3 eV). Flat in N_H: parity of E0 on hold (U31; the user's D2 of 2026-12-15).
    # - dS(1000 K) [J/K/mol]: 55.6, Andrews+16 Table 2 / Murga+22 Table 3, Ling+95's odd-H value (13.3 eu x 4.184), the
    #   dS published with this E0 (the user's D2 of 2026-12-15). Before: 12.0, West+18 R20's aromatic first-H dS, not a
    #   super-H value (ad hoc); Boschman+15 Table A.2 gives 20.9. The loss rate is x189 between 12 and 55.6 (x2.9 to 20.9).
    #   PERTURBATIONS brackets both
    h_superh_e0: tuple = (1.40, 1.55)        # Z <= 0, Z > 0
    h_superh_ds: float = 55.6
    # BaselineModel only (a Population raises on anything but "rrkm"): "rrkm", or "arrhenius_te", Andrews+16's "RRKM in
    # the Arrhenius form (Tielens 2005)" with their Table 2 values: the 2005 book's eqs 6.73-6.80 with the canonical T(E)
    # in place of the microcanonical Tm (rate x0.5-0.8 for coronene); the book warns of an order-of-magnitude error at
    # low E; Andrews+16 print no T_e formula. A comparison only
    rate_form: str = "rrkm"
    # BaselineModel only: "parent" (every N_H on the parent's modes) or "stripped" (PAHSpecies.stripped per N_H).
    # Population always strips N_H0-1 ... N_H0-3, i.e. "stripped", whatever this says
    modes: str = "parent"
    # photophysics
    # sigma_scale: a sensitivity factor on the photons' cross sections. The collisions (cosmic rays, hot gas, the C 1s
    # electrons) do not take it: scaling df/dW would break the Thomas-Reiche-Kuhn sum rule that fixes Bethe's I
    # (impact), so sensitivity runs with it vary the photons only (clean-up topic 7, C3; the user's D14)
    sigma_scale: float = 1.0
    # UV absorption (``photo.sigma_uv``): our Octopus TD-DFT library (``uvlib``; the default since 2026-11-01, with the neutrals' bands
    # shifted up 0.4 eV, a calibration to measured band positions: mean -0.03 eV, RMS 0.18 eV on 7 bands in pyrene, ovalene and
    # HBC, TD-LDA -0.43 / 0.46 eV (clean-up topic 2, D1); "octopus_library_tdlda" keeps TD-LDA's positions), Berne+22's Malloci+07 average per C at 5-30 eV with Li & Draine outside ("malloci_average", the default from 2026-10-26),
    # or "li_draine" everywhere (before); these two are deprecated (DEPRECATED_UV_CROSS_SECTIONS)
    uv_cross_section: str = "octopus_library"
    # population only: the ions' absorption below 1.8 eV (``photo.NIR_IONS``; clean-up topic 8, J1, the user's D6): "octopus"
    # (the default, the UV model's own), "dl07" (DL07's Mattioda-based near-IR law, an opt-in bracket) or "cut_1p1" (none
    # below 1.12 eV, an opt-in bracket); keyed into ``photo.uv_model_key``
    nir_ions: str = "octopus"
    ir_scale: float = 1.0                    # ad hoc sensitivity factor on every IR Einstein A (scaled_einstein_a); not an RF proxy
    yield_model: str = "jochims"             # or "lepage": Le Page+01's law in Montillaud+13's eV form (both models; Population ramps it to unity above 13.6 eV; until clean-up topic 3 C2 Population took eq. 14 as printed, photo.yield_lepage2001(form="lepage01"))
    yield_cation: str = "wenzel"             # Z = +1 where Wenzel+20 applies (N_C >= 32, IP2 < 11.3); or "jochims"
    # population only, above the threshold in the EUV: "unity20" (unit yield above max(population.Y_UNITY_EV, T), a step at
    # 20 eV; the top state only there) or "continued" (opt-in, clean-up topic 3 C1: each law to its own end, Jochims+96
    # unity at T + 9.2 eV, Wenzel+20's beta above 15 eV, the top state Jochims at its threshold). With "continued" a
    # Wenzel cation of N_C 32-49 (beta < 1) absorbs without ionising up to the field's top: its cascades then run to
    # ~530 eV in a field to 500 eV and beyond (C43H17+ in X-rays: 12.7 GB and 320 s for one state, 1 s before).
    # "unity20" stays the default (the user's decision on clean-up topic 3, 2026-12-14) and "continued" an opt-in, for two
    # reasons: Wenzel+20's beta is measured to 20 eV only, and "continued" holds it constant beyond, a non-ionising share
    # with no data behind it; and in library mode (uncalibrated ladders, 1382 of 1417 v4.00 tops below 13.6 eV) and in the
    # group tables' +2 the top state's Jochims+96 yield starts below 13.6 eV, so it ionises out of the chain in FUV
    # fields. The cold-limit default ladders are not affected (lowest top threshold 21.87 eV)
    yield_euv: str = "unity20"
    # population only, Z >= +2 (no yield measured): "none" (the lab laws, unity above max(20 eV, IP)), "window" (opt-in
    # bound: capped by photo.yield_coulomb_window, the Coulomb-bound electrons autoionising against relaxation, u_c from
    # the Z = +1 data) or "y2" (WD01's escape fraction, none of them autoionising; excluded at Z = +1)
    coulomb_escape: str = "none"
    # population only: "knockout" (opt-in) removes two electrons in photo.double_fraction of the photoionisations of
    # Z >= 0 above IP(Z) + IP(Z+1) (dz = +2; from the state below the cold limit, a Coulomb explosion); "none" one each
    double_ionisation: str = "none"
    # population only: C 1s absorption (population.kshell_rates): "auger" (the default since 2026-11-03: the photoelectron
    # plus Auger decay, +1 to +3 per absorption, to 10 keV) or "single" (before: one electron each, as the valence, to 500 eV)
    kshell: str = "auger"
    ionising_photons_heat: bool = False
    # charge
    capture_scale: float = 1.0               # ad hoc sensitivity factor on the capture of every charge, the neutral attachment included (not above 1/0.82)
    detachment: str = "valence"              # population only (BaselineModel detaches with Jochims at the EA); anion photodetachment: "valence" (statistical + valence photodetachment; default since 2026-10-25, the only one passing V2 and V14), "statistical" (population: WD01 prompt + detailed-balance delayed), "jochims" (Jochims at the EA, every electron taking E - EA; the default before) or "unity" above it
    # cation capture (population and BaselineModel): "lab_cold" (chemistry.lab_sticking on the photo-ion data, the
    # default since 2026-11-02; FlAPI only since clean-up topic 4 C1, 4 points: N_s 23.5, b 2.73, before 23.9, 2.63 with
    # the charge-transfer VENDAMS naphthalene; measured at N_C 10-16 only, s <= 0.37, its rise to 1 by N_C ~ 40 the
    # form's, an extrapolation; Gatchell+24's modelled C60+ is 0.44x it), "lab_pahs" (every PAH
    # point; comparison), "bt94" (sticking 1, the default before; comparison), "lab_trend" (chemistry.lab_recombination_factor;
    # comparison) or "wd01" (comparison: population.wd01_capture_ratio). docs/physics/pah-photophysics/charge-balance.md
    capture_model: str = "lab_cold"
    capture_cap: float | None = None         # comparison: upper bound on the lab_trend factor (None: the power law as fitted)
    # charge ladder (population only): "cold_limit" (the default since 2026-11-02: up to floor(0.2 N_C),
    # impact.coulomb_limit; states above the highest computed charge are stand-ins, population.extend_ladder) or
    # "library" (the charges the library computed, its top state holding the higher charges; before)
    charge_ladder: str = "cold_limit"
    # ad hoc sensitivity: cation capture x (T/300 K)^-capture_t_power; 0.25 steepens BT94's ~T^-1/2 to ~T^-0.75, the mean of
    # Hamberg+11's C6D6+ T^-0.69 and C6D7+ T^-0.83 (benzene-type dissociative-recombination ions; no PAH measured).
    # Clipped at 1/0.82 (with a warning, population._capture_factor) below ~150 K for N_C >= 40
    capture_t_power: float = 0.0
    stretch_scale: float = 1.0               # Einstein A of the CH stretches (CH_STRETCH_CM), every cascade; MATRIX_STRETCH_SCALE or GAS_STRETCH_SCALE
    recombination_heating: bool = True       # population only: each recombination into a state deposits its threshold
    # population only: those deposits also drive H and H2 loss (dissociative recombination; population.deposit_response),
    # the default since 2026-11-03; False: they only heat the IR, as before
    recombination_dissociation: bool = True
    # population only: each photoionisation (detachment) leaves its product the internal energy E - IP - <E_k>
    # (photo.photoelectron_energy; the anion's statistical_detachment), followed down the product's own cascade (IR, H and
    # H2 loss; population.ionisation_deposits), the default since 2026-11-03; False: that energy is lost, as before. Not with
    # ionising_photons_heat, which puts it in the absorbing state's cascade instead (Montillaud's and the BaselineModel's)
    ionisation_heating: bool = True
    # population only: where the measured photoelectron shares (photo.photoelectron_energy, neutrals) are read for a state
    # of threshold T: "neutral" (the default since 2026-11-04: at hv - (T - IP(0)), the molecule's neutral ladder shifted
    # rigidly by its charge, as the Octopus ladders shift) or "photon" (at the photon energy, every state alike; before)
    photoelectron_reference: str = "neutral"
    # population and group_tables: the share of the excess the photoelectron carries below 13.6 eV (Z >= 0; anions detach
    # with 1 unless detachment is "statistical" or "valence"), Berne+22's coronene 0.46 (photo.PHOTOELECTRON_PARTITION);
    # above 13.6 eV photo.PARTITION_NODES scaled to join it. One value for the charge chain's deposits, the
    # photoelectric heating and the group tables (clean-up topic 3, A3: before, photoelectric_heating's argument did not
    # reach the deposits). Opt-in: "hrodmarsson25", the share by excess energy of nine C13-C20 molecules
    # (photo.PARTITION_EXCESS, 0.86 at 0.5 eV to 0.48 at 6 eV), or Hrodmarsson+25's own linear law, 0.55 (a float).
    # It reaches the collisional deposits too since clean-up topic 7 (C1): population.escape_table (the C 1s electrons'
    # collisions), cr_passages and hot_passages pass it to impact.deposition, and it is in their cache keys. Until then
    # they took 0.46 whatever this was (clean-up topic 3, R3)
    photoelectron_partition: float | str = photo.PHOTOELECTRON_PARTITION
    # population only: cosmic-ray passages (impact.passage_spectrum of cosmic_rays.standard_spectra, per unit
    # Environment.zeta_cr) in the charge chain (+dz steps) and as deposits (E* on population.HEAT_NODES_EV, the state's own
    # with dz = 0), with the CR-induced UV field (cr_uv, clean-up topic 7, J1). Every charge state is then live in the
    # cells with zeta_cr > 0, so they cost bases the photons alone would not need; at zeta_cr = 0 nothing changes (F-2).
    # Default True since clean-up topic 7 (L1, the user's D8); False: an Environment with zeta_cr > 0 raises
    cosmic_rays: bool = True
    # population only: every charge state of the ladder live in every cell, whatever the field and the passages
    # (Population._live). gsd.pah_kernels needs one state set across all its bases; it adds no process and changes no
    # rate (a state the cell does not reach keeps f = 0). Until clean-up topic 7 (F-2) Params.cosmic_rays did this in
    # every cell, which the kernels relied on (the user's choice of 2026-12-18, option (b))
    all_charges_live: bool = False
    # population only: thermal electrons of the gas at Environment.temperature_k and n_e pass through the PAHs
    # (impact.passage_spectrum of impact.maxwellian_flux, focused by Draine & Sutin 1987's image potential,
    # impact.ds87_cross_section, clean-up topic 7 I1), as cosmic rays do: charge steps, heat, the passages beyond; with
    # Environment.ions, the thermal ions too. Opt-in (hot, shocked gas; 2026-11-04): every charge is live in the cells
    # with T > 0 and particles (clean-up topic 7, F-2; before, in every cell). Kept opt-in by the user (clean-up topic 9,
    # D10, 2026-12-27): in 100-3000 K gas it moves C24 loss events by <= 1.3 % and <Z> by <= 3e-6 at x3.6-10 the cost,
    # and where it matters (3e4-1e5 K) see UNRESOLVED U52
    hot_gas: bool = False
    # population with hot_gas: the energy an elastic collision of a thermal ion must give a C or H atom to knock it out
    # (impact.thermal_ion_passages' t0_ev): "stockett15" (the default, impact.KNOCKOUT_T0_EV: C 23.3 eV, Stockett+15's
    # semi-empirical displacement energy on cations, their MD alone 27.0; H 9 eV after Chen+14 and Postma+14, not
    # checked) or "micelotta10" (Micelotta+10a's 7.5 eV for C and H: ~1e3x more knock-outs at 3e4 K, 21x at 1e5 K;
    # clean-up topic 7, M1, the user's D11)
    knockout_t0: str = "stockett15"
    # population with cosmic_rays or hot_gas: the electrons' ionisations. "model" (the default): the Bethe collisions'
    # own (impact.deposition), 1.16-1.54x BEB(HF) at 30 eV-5 keV, more for larger PAHs (G2, clean-up topic 7, K1);
    # "beb_hf": the valence ionisations scaled to sigma_BEB / sigma_model of the neutral (population.beb_ion_share, BEB
    # from a size fit to eight computed PAHs, impact.beb_hf_sigma), the rest exciting at E* = W; held at 1 where the
    # model is below BEB (near the threshold). Opt-in (the user's D6(b); K2)
    electron_ionisation: str = "model"
    # population with cosmic_rays or hot_gas: which deposits of a passage destroy the molecule (into "cr_beyond" /
    # "hot_beyond"). "grid_top" (the default, the routing before clean-up topic 7; the holding position D2b(i)): only the
    # products beyond the E* grid (320 eV) or CR_DZ_MAX charges, N_C carbon each. It underestimates destruction above
    # ~50 eV: a product inside the grid is one cascade with one loss (a 300 eV coronene loses one H2). The routing of
    # large deposits is under study (UNRESOLVED U49, the user's decision of 2026-12-18: a literature study before a
    # default). Opt-ins: "fragmentation_chain" (H2, D2b(iv)): a product with E* >= population.PASSAGE_FC_MIN_EV (30 eV)
    # with probability min(1, C_FC(E*)) and min(N_C, C_FC) carbon, C_FC impact.FragmentationChain's expected carbon loss
    # on population.passage_fc_channels, Micelotta+10b's comparison set (C2 at 4.6 eV), not topic 6's barriers
    # (c2h2_peri 7.86 / 7.05 eV, the bare skeleton's Leger+89 channels; with those, C24++ gives 0.28x (CR) and 0.10x
    # (hot electrons) Chabot's events, topic 7 A3(ii)-bis); "chabot20" (D2b(ii)): every product with
    # E* >= impact.multifragmentation_energy(N_C, its charge), N_C carbon; "hybrid" (clean-up topic 7-R, phase 2): the
    # population's own loss chain per product charge (population.passage_hybrid_chain: H, H2, C2H2 by structure and
    # charge, proton emission, then the bare skeleton's Leger+89 channels and fold; impact.MemberChain; a fold is
    # destroyed with 0 C), then multifragmentation "H first", smoothed: from E' = E* - (the chain's H shell) =
    # population.PASSAGE_MF_EV_PER_C N_C to PASSAGE_MF_WINDOW times that, P -> 1 and Chabot+20 eq. 12's carbon
    # (population.passage_hybrid), net of the first event the population books itself (population.passage_destruction)
    passage_multifragmentation: str = "grid_top"
    # population, "hybrid" only: a C2H2+ charge-separation channel for products at q >= 2 (population.
    # charge_separation_barrier: the larger of Huo+22's coronene dissociation-energy law, a lower bound, and our fit to
    # Holm+11's proton-emission barriers, which vanishes near q = 2.2 sqrt(N_C), just above the top charge; coronene
    # 7.0 / 4.54 / 3.95 eV at q 2 / 3 / 4; the neutral fragment's C2H2 transition state). Confidence C for the form, D beyond N_C 24 and q > 5
    # (U51); False: none (clean-up topic 7-R, phase 2)
    passage_charge_separation: bool = False
    # population only: C2H2 loss of PAHs with catacondensed end rings (a quartet of edge H), the loss of their first carbon:
    # RRKM (E0 [eV], dS(1000 K) [J/K/mol]) of Ling & Lifshitz 1998 Table 2 (anthracene+: 4.50 eV, +12.8 eu, a loose
    # transition state, path degeneracy 1 for its two end rings; phenanthrene+ 3.99 eV, +12.3 eu, x19-52 faster at a
    # fixed E: a 4.0-4.5 eV band); None: no C2H2 loss. Above C16 untested (anthracene+'s barrier carried to any end ring).
    # End rings only: pericondensed cations take ``c2h2_peri`` (below; on by default since clean-up topic 6, E2), whose
    # evidence is West+18 CID, Wolf+16 and Hrodmarsson+23 (~1e-5 to 1e-4 of their H loss; topic 6, E1)
    c2h2_loss: tuple | None = (4.50, 53.6)
    # population only: C2H2 loss of pericondensed cations (no quartet H, z >= 1; the user's D3 of 2026-12-16, clean-up topic
    # 6 E2), resolved per molecule by ``c2h2_peri_channel``. "dft" (the default; the user's decision of 2026-12-23, clean-up
    # topic 7): z = +1 the B3LYP size law C2H2_PERI_DFT (7.60 eV / 80 J/K/mol at C16 to 8.05 / 70 at C24, linear in N_C,
    # held outside), z >= +2 C2H2_PERI_DICATION (7.05 / 53.6). A key of C2H2_PERI_NAMED: "trinquier17" (the topic-6 value
    # (7.86, 7.05, 53.6), a bracket) or "fit_b" (ad hoc, opt-in: (7.86, 7.05, 135)). Or a tuple (E0 at z = +1 [eV], E0 at
    # z >= +2 [eV], dS(1000 K) [J/K/mol]). Path degeneracy 1 throughout, the same E0 at every N_H >= 2 (an assumption:
    # no N_H-dependent barrier is known). Neutrals and anions get none (audit m9). None: off
    c2h2_peri: str | tuple | None = "dft"
    # population only: hot ions emit protons (charge -1, one H less) over the larger of impact.fission_barrier (Holm+11)
    # and the H+ dissociation energy (the H-loss E0 + IE(H) - IP(z-1)), with the H-loss transition state; False: none
    fission: bool = True
    # population only: the top charge and what a step past it does (``impact.coulomb_limit``, ``impact.coulomb_channel``):
    # the disruption law PAHs share with the grain bins (pycalima.models.dust_charge.disruption, the user's choice of
    # 2026-12-09). Past an emission-limited top a molecule emits an ion and returns to the top, a proton while it holds H
    # and a C+ once bare; past a thermodynamic or fracture top it explodes. disruption.HOLM11: the rule before it
    disruption: disruption.DisruptionLaw = disruption.PAH
    # BaselineModel only: "statistical" (f x s_e, BaselineModel.sticking_neutral) or a fixed f s_e. The population takes
    # f s_e from attachment_model and raises on anything but "statistical"
    sticking_neutral: float | str = "statistical"
    # PAH- + H -> PAH(0, N_H+1) + e (Demarais+12, measured on dehydrogenated anions): "dehydrogenated" (N_H < N_H0
    # only; none in the population's intact charge chain, which holds N_H0; the dehydrogenated molecules' charge solve and
    # the charge-averaged hydrogenation chain's anion addition have it, clean-up topic 5a D1) or "all" (every anion:
    # Andrews+16; before 2026-10-26).
    # In the population's joint chain "all" weighs the intact and super-hydrogenated anions by exp(-max(EA - D, 0) / kT),
    # D the extra H's binding (h_superh_e0, Z <= 0), since 2026-11-25: endothermic for EA > 1.40 eV (C54H18 and up).
    # BaselineModel keeps Andrews+16's rule (their EAs made it exothermic)
    associative_detachment: str = "dehydrogenated"
    # comparison: f with attachment_model "constant": share of classical captures on a neutral that form the anion
    # (``attachment.Attachment.capture_fraction``; autodetachment scales with it by detailed balance). 1 is the classical limit
    attachment_fraction: float = 1.0
    # f per molecule (population.attachment_fraction; the population and BaselineModel): "size" (the
    # default since 2026-11-02: attachment_f_low + (1 - attachment_f_low) / (1 + (attachment_nc_half / N_C)^attachment_nc_power)),
    # "constant" (f = attachment_fraction; 1 before) or "ea" (a logistic in the electron affinity: attachment_f_low + (1 -
    # attachment_f_low) / (1 + exp(-(EA - attachment_ea_half) / attachment_ea_width))); "constant" and "ea" are comparisons.
    # Anchors, in the 0.82 pi (0.9 sqrt(N_C) A)^2 capture convention (chemistry): anthracene ~0.002 (Canosa+94,
    # Moustefaoui+98, flow tubes, collisionally saturated); coronene f s_e ~0.005 within x10 (Denifl+05; the size logistic
    # gives 1.2e-3 at 300 K); C60 0.72 / 0.47 at 400 / 625 K (Viggiano+10 Table I), x3 on the absolute scale, >= 1 with the
    # cage radius 3.54 A. Carelli+13's ~0.003 for perylene and coronene is an upper bound from theory, disputed by Flower &
    # Pineau des Forets 2026. Between C24 and C60 nothing is measured (Tielens 2021, Sect. 8.7.2): the logistic is set by
    # its two anchors, and WD01 eq. 28 (centre N_C 20, steepness 1 per C) fits the same data
    # (docs/physics/pah-photophysics/charge-balance.md)
    attachment_model: str = "size"
    attachment_ea_half: float = 2.0
    attachment_ea_width: float = 0.2
    attachment_nc_half: float = 50.0
    attachment_nc_power: float = 10.0
    attachment_f_low: float = 0.003
    # ion-PAH collisions (population; Environment.ions): efficiencies on DS87 (anions) and Langevin (neutrals)
    mn_efficiency: float = 0.58
    ion_neutral_efficiency: float = 0.9
    metal_adducts: bool = False              # [M-PAH]+ of Na+, Mg+, Fe+, Si+ below the charge-transfer threshold
    # hydrogen chemistry (clean-up topic 5a, B2). Cation H addition [cm^3 s^-1]: 1.4 +- 0.7e-10, Betts+06 coronene+ at
    # 298 K (Demarais thesis Table 3.1); normal cations C10-C24 give 1.4-1.9e-10, size-independent (Betts+06, Le Page+97/99).
    # Held flat in T (none measured), size and N_H. The dehydrogenated cations go by spin state, not N_H parity: the
    # closed-shell C10H7+ <= 5e-11, the triplet C16H9+ ~1.6e-10 (Le Page+99a/b); Montillaud+13 scale by y/x and take
    # 5e-11 for odd states
    addition_cation: float = 1.4e-10
    # ad hoc sensitivity factor on the neutral addition (and the joint chain's anion brackets), 0.07 of the geometric rate
    # (``population.Population._addition_rates``): Andrews+16 p. 10's assumption, Demarais's 7 % of the Langevin rate for
    # cations applied to the geometric one. No gas-phase H + neutral PAH rate or cross section is measured (Rauls &
    # Hornekaer 08 give DFT barriers only, on intact coronene: 60 meV for the first H, 0 the second, 30 meV the third);
    # films 0.7-13 A^2 per molecule (Thrower+12, Mennella+12) against the code's 2.5; Montillaud+13 0, or 3e-13 / 3e-11
    addition_neutral_scale: float = 1.0
    # Eley-Rideal abstraction of an extra H [A^2]: Mennella+12's cross section per aliphatic C-D on films. Boschman+15
    # apply it per reactive C, Andrews+16 eq. 9 once per molecule (``eley_rideal_norm``); Foley+18's gas phase gives
    # >= 0.45 A^2 (only its 1:2 ratio is robust). Andrews (ER inefficient, < 1 %) and Boschman (efficient above 200 K)
    # disagree
    eley_rideal_a2: float = 0.06
    # population "joint", superh_chemistry "andrews16" only: how many abstraction sites a super-hydrogenated state has
    # (clean-up topic 5b, C4; the user's D4): "molecule" (the default, once per molecule, Andrews+16 eq. 9 as printed) or
    # "aliphatic_site" (opt-in: per aliphatic H, 2j at N_H0 + j, Mennella+12's definition of the cross section). "deep"
    # takes it per extra H, j (Boschman+15 per reactive C, approximated by j), and refuses "aliphatic_site"
    eley_rideal_norm: str = "molecule"
    # population only: how charge and hydrogenation are solved. "charge_averaged" (the default): the intact molecule's
    # charge chain, then N_H = 0 ... N_H0 with its rates averaged over that charge (charge and hydrogenation independent, no
    # super-hydrogenated states). "joint" (opt-in, 2026-11-08): one (Z, N_H) network per molecule from bare to
    # N_H0 + superh_levels, with this module's super-H chemistry (h_superh_e0, addition barriers, Eley-Rideal) and the
    # thresholds of each N_H shifted by ip_shift_per_h (population, "Joint hydrogenation")
    hydrogen_chain: str = "charge_averaged"
    superh_levels: int = 4
    # population "joint" only: the IR of the super-hydrogenated states N_H0 + j (clean-up topic 8, I1; the user's D5).
    # "parent" (the default): they emit on the parent's modes (``emission_weights`` folds them into N_H0). "ch_split"
    # (opt-in): each level its own cascade on the parent's modes with the aromatic C-H stretches' A x (N_H0 - j) / N_H0
    # and 2j aliphatic C-H stretches at 2850-2950 cm^-1, each of r_z x the parent's mean aromatic A per bond
    # (population.SUPERH_ALIPHATIC_RATIO: Yang+20 Table 9)
    superh_emission: str = "parent"
    # population "joint" only: H addition to the intact and super-hydrogenated anions (N_H >= N_H0). Demarais+12 saw AD
    # only on dehydrogenated anions (C14H9- + H -> C14H10- "is not observed", flow tube at ~0.5 Torr He); Andrews+16 use
    # AD for anions; nothing is measured for H + intact anions. "none" (the default since clean-up topic 5b, the user's
    # D1 of 2026-12-15: 5a's D1 at every N_H, as BaselineModel and Andrews+16), "as_neutral" (a labelled bracket, no
    # measurement: the neutral's full geometric rate over its barrier; the default 2026-11-08 ... 2026-12-15, which made
    # C54 in the Orion Bar's shielded gas 0.850 super-H against 0.032) or "scaled" (a bracket: 0.07 of that,
    # population.ANION_SCALED_ADDITION, the dehydrogenated neutrals' rule). Below N_H0 the anions take associative
    # detachment alone under every value (both chains; clean-up topic 5a D1, 5b B1)
    anion_h_addition: str = "none"
    # population "joint" only: H addition to super-hydrogenated cations [cm^3 s^-1]; None: addition_cation at every step
    # (Andrews+16). A bracket: Montillaud+13 and Murga+20 take 1e-12
    addition_cation_superh: float | None = None
    # population "joint" only (both superh_chemistry): the barriers on the cation's first four extra H (j = 0 ... 3, after
    # an odd parent's shift; population.SUPERH_CATION_KEPT_EV; clean-up topic 5b, C3, the user's D3 of 2026-12-15):
    # "boschman12" (the default: Boschman+12's measured 0.072 +- 0.006 eV on coronene+'s second extra H and 0.043 +- 0.008
    # eV on its fourth, the text after their eq. 6; gas-phase ion trap, one molecule), "boschman15" (Boschman+15 Table
    # A.1 one step on, 0.028 / 0.046 eV) or "andrews16" (none, Andrews+16's flat 1.4e-10, Betts+06 at 300 K on intact
    # cations; the rule before). BaselineModel keeps Andrews'
    superh_cation_kept: str = "boschman12"
    # population "joint" only: the chemistry of the super-hydrogenated states (2026-11-15; docs/physics/pah-photophysics/open-questions.md):
    # - "andrews16": this module's (barriers 0.06 / 0.035 eV on the neutral's first and third extra H, Andrews+16's
    #   paraphrase of Rauls & Hornekaer 08, whose own values are 60 / 0 / 30 meV, then 4th-6th barrierless and 20 meV at
    #   the 7th; Boschman+15 give 28 / 46 meV at j = 0 / 2; the cation's first four per superh_cation_kept;
    #   Eley-Rideal once per molecule (eley_rideal_norm), one extra H per photon or deposit);
    # - "deep" (opt-in): those first four steps kept, above them Boschman+15's alternating barriers (cations' on odd
    #   steps) with the magic-number steps of superh_magic_barriers, Eley-Rideal per extra H, and each photon or deposit
    #   removing as many extra H as its energy allows (population._superh_outcomes; at most SUPERH_DEEP_MAX levels).
    superh_chemistry: str = "andrews16"
    # "deep" only: the cation's closed-shell steps +5 -> +6, +11 -> +12, +17 -> +18: "cazaux16" (DFT, 0.11 / 0.17 / 0.32 eV,
    # the user's choice of 2026-11-15) or "boschman15" (Table A.1, 0.064 / 0.052 / 0.039 eV), a bracket
    superh_magic_barriers: str = "cazaux16"
    # population "joint" only, with anion_h_addition "as_neutral" or "scaled": the super-H addition barriers of anions,
    # "neutral" (the default: the neutral's) or "cation" (opt-in, a labelled bracket, unsourced, 2026-11-25): an anion has the cation's
    # electron parity at every N_H, so it takes the cations' pattern, the magic steps of superh_magic_barriers included,
    # which stops the "deep" chain's anions at +17. Nothing is measured for H on an intact PAH anion; only the barrier
    # changes, the rate stays the neutral's geometric one
    superh_anion_barriers: str = "neutral"
    # population "joint" only: carbon loss of the super-hydrogenated states, "none" (the default: no RRKM parameters
    # exist for large PAHs) or "murga22" (opt-in, a labelled bracket: Murga+22's fitted C2H2 E0(N_H / N_H0), dS 10 cal)
    superh_carbon_loss: str = "none"
    # the thresholds at N_H != N_H0 (since 2026-11-10; pahchem.threshold_shifts):
    # - "dft_ladder": the Delta-SCF shifts. BaselineModel adds LADDER, its three parents' own; the population's "joint"
    #   chain adds law_shift, the ladder's size laws, to every threshold, the EA in detachment and attachment too
    #   (population._threshold_factors, _attachment_factors).
    # - "andrews16": ip_shift_per_h per missing H. BaselineModel applies it to every threshold, the EA too, and as much
    #   lower per extra H (Andrews' rule). The joint chain applies it to the IPs of dehydrogenated states only (its
    #   behaviour from 2026-11-08). Both were the defaults before.
    # - "none": the intact thresholds at every N_H.
    # Andrews' rule is too high for the IPs, and wrong for the EA (a step of +1.2 eV at C24's first missing H) and for
    # super-H states (C24H13's IP 1.29 eV lower, its EA 0.95 higher; Sebree+10's measured 1-hydronaphthyl IP, 1.5 eV
    # below naphthalene's, supports the ladder there). The population's charge-averaged chain keeps the intact
    # thresholds at every N_H, its dehydrogenated charge solve included: at superh_levels 0 the joint chain differs from
    # it by this threshold effect alone (up to 0.16 in f(N_H0); clean-up topic 5b, D-1, the user's D5; U33)
    threshold_shifts: str = "dft_ladder"
    # population only, the charge-averaged chain: the thresholds of its dehydrogenated charge solve (U33; clean-up topic 9,
    # H1, the user's D6). "intact" (the default): the intact thresholds at every N_H < N_H0, one solve. "per_k" (opt-in):
    # the ladder's own thresholds (threshold_shifts' valence IPs, EA and the neutral's attachment) for N_H0-1 ... N_H0-3
    # in the chain, one solve each; every other dehydrogenated consumer (addition, the bare skeleton, past-top and
    # protons, deep and fold destruction, the deposit flows, f_mix, emission_weights) at N_H0-1. The C 1s and multiple
    # electron jumps keep the intact thresholds. An opt-in approximation of the joint chain, which treats it exactly
    fdeh_thresholds: str = "intact"
    # the rise of a threshold per missing H [eV], 0.1 after Andrews+16 eq. 1, from Malloci+08 (B3LYP Delta-SCF IP1 of
    # coronene's even states, 0.103 eV per H), with threshold_shifts "andrews16"
    ip_shift_per_h: float = 0.1
    # population and group_tables only: PAHdb v4.00's B3LYP/6-31G* thresholds against the measured ones
    # (population.calibrate_thresholds). "measured" (the default since 2026-11-11; per step since clean-up topic 3:
    # EA +0.37, IP1 +0.60, IP2 +0.33, IP3 and up +0.64, the ladder continued on the DFT step) adds
    # population.CALIBRATED_SHIFTS to the v4.00 molecules not already shifted by the caller; "measured_v1" (a comparison)
    # the calibration before (IP2 +0.64, the ladder continued on the calibrated step, population.CALIBRATED_SHIFTS_V1);
    # "none" keeps the DFT values. BaselineModel's thresholds are the "measured" ladder's
    # (LADDER_THRESHOLDS, fixed: they do not follow this option)
    threshold_calibration: str = "measured"
    # carbon loss of the bare skeleton (a key of CARBON_LOSS)
    carbon_loss: str = "leger89"
    # population only: recurrent fluorescence of the bare skeleton, one effective level (population.BARE_RF_LEVEL, Léger+88
    # eq. 3, Delta E 2 eV, k_F 1e7 s^-1: an ad hoc stand-in pending computed levels; the user's D9 of 2026-12-16). Off by
    # default: no RF for N_H = 0
    bare_rf: bool = False
    # recurrent fluorescence of the charges in RF_SPECTRA (H-bearing states; not the bare skeleton)
    recurrent_fluorescence: bool = True
    # where the RF levels come from (photo.rf_levels): "malloci07" (the default: BaselineModel's named parents,
    # RF_SPECTRA; population molecules get no Malloci levels, so population RF is off at the default, pending clean-up
    # topic 2, which settles the low-lying levels), "uvlib" (opt-in: the Octopus library's cations, every Z >= +1 state
    # of both models; it failed the C0 gate of 2026-12-13 against Malloci+07, diagnostics/pahchem/check_rf_levels.py) or
    # "none"
    rf_levels: str = "malloci07"
    # numerics, BaselineModel only: Population raises on other values (its grids are its constructor's de_cm and
    # e_max_ev, and population.LOSS_DE_CM / LOSS_E_MAX_EV for the loss cascades)
    de_cm: float = 200.0
    e_max_ev: float = 45.0

    def __post_init__(self):
        if str(self.uv_cross_section).split("@")[0] in DEPRECATED_UV_CROSS_SECTIONS:
            import warnings

            warnings.warn(f"Params.uv_cross_section={self.uv_cross_section!r} is deprecated (clean-up topic 2, decision D6): "
                          "a legacy comparison option, to be removed; the reproductions call photo.sigma_li_draine and "
                          "photo.sigma_malloci_* directly", DeprecationWarning, stacklevel=3)


#: ``Params.uv_cross_section`` values kept only as history comparisons (decision D6, 2026-12-13): they warn
#: (DeprecationWarning) and go at a milestone the user picks. The functions stay for the reproductions.
DEPRECATED_UV_CROSS_SECTIONS = ("li_draine", "malloci_average")


@dataclass(frozen=True)
class Environment:
    name: str
    g0: float
    n_h: float           # atomic H [cm^-3]
    n_e: float           # [cm^-3]
    temperature_k: float
    teff_k: int | None = 15000   # Kurucz template; None for the Draine (1978) ISRF shape
    field_e_max_ev: float = fields.LYMAN_EV   # Kurucz cut: 13.6 eV for neutral gas; higher to let EUV in (population)
    ions: tuple = ()                          # ((name, n [cm^-3]), ...) of chemistry.IONS, inputs like n_e (population)
    field_e_min_ev: float = 0.5               # lowest photon energy the field reaches (population only; BaselineModel
    #                                           integrates 5-13.6 eV; 5.0: as before 2026-10-24)
    optical_isrf: float = 1.0                 # old-star light below 5 eV, x the solar circle's, not scaled by g0 (Draine shape, population)
    field_powerlaw: float | None = None       # F_nu ~ nu^-alpha from field_e_min_ev to field_e_max_ev instead of a star (population);
    #                                           field_e_min_ev > 13.6: X-rays only, and g0 is their energy flux in Habing units
    zeta_cr: float = 0.0                      # primary cosmic-ray ionisation rate per H [s^-1], RAMSES-RTZ's input, an input like
    #                                           n_e (population with Params.cosmic_rays; cosmic_rays.standard_spectra), with
    #                                           RTZ's zeta(H2) = 2 zeta_H (cosmic_rays.H2_PER_H; Glassgold & Langer give 2.3)
    field_cr_uv: str | None = None            # the cosmic-ray-induced field of pahchem.cr_uv (a source name) instead of a star;
    #                                           g0 is then zeta(H2) / 1e-16 (cr_uv.scale; build with cr_uv.environment)
    cr_uv_x_h2: float = 0.5                   # n(H2) / n_H of that field (cr_uv.X_H2_REF)
    field_sum: tuple = ()                     # ((shape, w), ...): a sum of population field shapes (population.field_shape keys)
    #                                           instead of a star, w = that part's intensity per unit g0 (e.g. an AGN's far UV
    #                                           at w = 1 plus its column-cut X-rays at w = F_X / G0; population)

    def field(self):
        if self.field_sum:
            from pycalima.pahchem import population

            return population.env_field(self)
        if self.field_cr_uv is not None:
            from pycalima.pahchem import cr_uv

            return cr_uv.field(self.g0 * cr_uv.ZETA_REF, self.cr_uv_x_h2, self.field_cr_uv)
        if self.field_powerlaw is not None:
            return fields.powerlaw(self.field_powerlaw, self.g0, e_min=self.field_e_min_ev, e_max=self.field_e_max_ev)
        return (fields.kurucz(self.teff_k, self.g0, e_max=self.field_e_max_ev) if self.teff_k is not None
                else fields.draine1978(g0=self.g0))


#: Recurrent fluorescence: parent -> {Z: Malloci+07 TD-DFT cross-section file of that cation}.
#: The levels are its bands at 0.5-3.1 eV, one per band at the peak, with the integrated f
#: (photo.rf_levels_from_cross_section): C24H12+ (0.60 eV, 4.8e-4), (1.70, 0.068), (2.10, 0.008),
#: (2.85, 0.068); C54H18+ (1.05, 0.076), (2.40, 1.08). Equilibrium-geometry values, which "severely underestimate"
#: measured RF (Subramani+25 sect. 2; their trajectory-averaged D1 f of two C12H8 cations are x3 and x30 TD-DFT's): a lower bound. ``malloci2007`` also holds the dications of both
#: (and spectra of 38 more cations); no spectrum exists for C96H24+, so RF is off there
#: (docs/physics/pah-photophysics/open-questions.md).
RF_SPECTRA = {"C24": {1: "coronene"}, "C54": {1: "circumcoronene"}}      # malloci2007-spectra names

#: Carbon loss from the bare skeleton: name -> (rate form, {fragment: (n_C, A [s^-1] or dS [J/K/mol], E0 [eV])}).
#:
#: - "leger89": Leger+89 Table 2, from graphite sublimation, inverse-Laplace form (their eq. 8; grade C; the default).
#: - "c60_cage": C2 loss of the C60 cage, Matt+01 (5e19 s^-1, 10.0 eV) as Berné+15 section 2.2.4 quote it (Matt+01 itself
#:   not read): the faster of the two literature C60 sets, x148 Berné's standard at 2000 K and x18 at 3000 K (equal at
#:   ~9200 K). Until clean-up topic 6 (D-4) labelled "the slow bound".
#: - "c60_berne15": C2 loss of the C60 cage, Berné+15's standard (2.0e20 s^-1, 11.1 eV; Zhang+92, Gluch+04 11.2 eV),
#:   inverse-Laplace form; opt-in (the user's D4 of 2026-12-16).
#: - "micelotta10b": C2H2 loss from small cations raised to a 1e8 yr lifetime (Micelotta+10b, as
#:   Murga & Wiebe 2022 "Arrh. 2"), RRKM, E0 lifetime-calibrated (1e8 yr for 50 C; their fit 3.65 eV); not a
#:   bare-skeleton value, the fast bound (grade D).
CARBON_LOSS = {
    "leger89": ("ilt", {"C": (1, 6.2e15, 7.37), "C2": (2, 3.5e17, 8.49), "C3": (3, 1.5e18, 7.97)}),
    "c60_cage": ("ilt", {"C2": (2, 5.0e19, 10.0)}),
    "c60_berne15": ("ilt", {"C2": (2, 2.0e20, 11.1)}),
    "micelotta10b": ("rrkm", {"C2": (2, 10.0 * 4.184, 4.6)}),
}


#: z = +1 C2H2 loss of pericondensed cations (``Params.c2h2_peri`` "dft"; the user's decision of 2026-12-23): ((N_C, E0
#: [eV], dS(1000 K) [J/K/mol]) of pyrene+ and coronene+). The source is the B3LYP/6-31G* symmetric-path variational TST
#: of clean-up topic 7 (routing/dft/REPORT.md sections P and C). It is pre-equilibrated with Trinquier+17a/b's isomer
#: wells, with quantum state counts, and its path degeneracies (2 and 4 for pyrene+, 6 for coronene+) are inside dS.
#: 6-311G** and D3(BJ) checks shift the bottleneck by -0.2 to -0.46 eV and +0.3 eV.
#: The values are its k_eff(E) refitted over 12-40 eV in pahchem's own RRKM: PAHdb v4.00 modes (pyrene+ UID 360,
#: coronene+ UID 18), the transition state ``rates.transition_state_for_entropy(f, 1600, dS, n_scaled=5)``, degeneracy 1;
#: rms 0.149 and 0.166 dex. The report's fit on the B3LYP parent modes, 7.70 / 80 and 8.10 / 70 (rms 0.15 and 0.17),
#: lies 0.05-0.10 eV higher, inside the method uncertainty above. Linear in N_C between the anchors; pyrene's below C16
#: and coronene's above C24 (``c2h2_peri_channel``): two sizes computed, no size law beyond them
C2H2_PERI_DFT = ((16, 7.60, 80.0), (24, 8.05, 70.0))
#: z >= +2 (E0 [eV], dS(1000 K) [J/K/mol]) under "dft": Trinquier+17b Table 9's coronene++ direct-route transition state
#: (ZPE-corrected) with anthracene+'s dS (Ling & Lifshitz 1998), the topic-6 value, kept by the user's decision of
#: 2026-12-23. The DFT of clean-up topic 7 gives coronene++ 6.75 / 45 (B3LYP modes; 6.70 / 45 refitted on PAHdb modes,
#: routing/dft/REPORT.md section C), x0.7-2.5 of this one at 20-40 eV
C2H2_PERI_DICATION = (7.05, 53.6)
#: named tuple values of ``Params.c2h2_peri`` ((E0 at z = +1 [eV], E0 at z >= +2 [eV], dS(1000 K) [J/K/mol])):
#: - "trinquier17": the topic-6 default (until 2026-12-23), a bracket. E0: Trinquier+17b Table 9, coronene+ and ++ direct
#:   route (computed); dS: anthracene+'s (Ling & Lifshitz 1998), at every size;
#: - "fit_b": AD HOC, opt-in (the user's decision of 2026-12-23). The topic-7 phase-1 fit to the DFTB MD (Gatchell+15,
#:   Simon+17) and Huo+22 data, keeping Trinquier's E0. No DFT transition state is that loose: the bottleneck entropies
#:   found are 45-96 J/K/mol (routing/dft/REPORT.md section C), and the DFTB data may carry DFTB's own barrier deficit.
C2H2_PERI_NAMED = {"trinquier17": (7.86, 7.05, 53.6), "fit_b": (7.86, 7.05, 135.0)}


def c2h2_peri_channel(nc, z, choice):
    """(E0 [eV], dS(1000 K) [J/K/mol]) of the C2H2 loss of a pericondensed PAH of ``nc`` C at charge z >= 1 under
    ``Params.c2h2_peri`` = ``choice``, or None for choice None.

    "dft": C2H2_PERI_DFT at z = +1, linear in N_C between its anchors and held outside them, and C2H2_PERI_DICATION at
    z >= +2. A key of C2H2_PERI_NAMED or a tuple (E0 at z = +1, E0 at z >= +2, dS): E0 by charge, one dS."""
    if choice is None:
        return None
    if isinstance(choice, str):
        if choice == "dft":
            if z >= 2:
                return C2H2_PERI_DICATION
            (n1, e1, s1), (n2, e2, s2) = C2H2_PERI_DFT
            x = min(max((float(nc) - n1) / (n2 - n1), 0.0), 1.0)
            return ((1.0 - x) * e1 + x * e2, (1.0 - x) * s1 + x * s2)
        if choice not in C2H2_PERI_NAMED:
            raise ValueError(f"c2h2_peri must be 'dft', one of {sorted(C2H2_PERI_NAMED)}, a tuple or None, not {choice!r}")
        choice = C2H2_PERI_NAMED[choice]
    e1, e2, ds = choice
    return (float(e1 if z == 1 else e2), float(ds))

NGC7023_EDGE = Environment("NGC 7023 NW edge (A_V ~ 0)", 4100.0, 1.35e4, 3.9, 470.0, 15000)
ORION_BAR_ATOMIC = Environment("Orion Bar atomic PDR", 2.0e4, 5.0e4, 7.0, 500.0, 40000)


class BaselineModel:
    """pahchem baseline for one parent ("C24", "C54" or "C96"): a comparison model for hydrogenation, not the default
    path (``population.Population``). Parent modes for every N_H by default (``Params.modes``), recurrent fluorescence
    on (Malloci levels, ``RF_SPECTRA``), a field of 5-13.6 eV scaled by G0, and associative detachment as the only H
    uptake of anions. V11 (``check_pah_h2_formation``) and the Andrews+16 checks validate this model (and
    ``Andrews16Model``), not Population (clean-up topic 5a, B3).

    ``anion`` is the parent anion's PAHSpecies, needed by the statistical
    neutral sticking (``Params.sticking_neutral = "statistical"``).

    Its super-hydrogenated states are Andrews+16's, whatever the population's joint-chain options say: N_H runs to
    N_H0 + 4 (``nh_values``, not ``Params.superh_levels``), anions add no H (associative detachment only), cations add
    at ``addition_cation`` with no barrier, Eley-Rideal once per molecule; it reads ``h_superh_e0`` and ``h_superh_ds``
    (shared with the population) but not ``anion_h_addition``, ``addition_cation_superh``, ``superh_chemistry``,
    ``superh_cation_kept`` or ``eley_rideal_norm`` (clean-up topic 5b, E2).
    """

    def __init__(self, parent, species, params=Params(), anion=None):
        self.parent, self.species, self.p, self.anion = parent, species, params, anion
        self.nc, self.nh0, self.n_solo = PARENTS[parent]
        self.charges = tuple(sorted(IONISATION[parent]))            # Andrews+16's charges (Table A.1)
        self.nh_values = tuple(range(0, self.nh0 + 5))
        self._cm = {}
        self._sticking = {}

    def attachment_fraction(self):
        """f of the parent: ``population.attachment_fraction`` under ``Params`` (the size logistic by default), as the
        population gives a molecule of this N_C and the ladder's EA (``LADDER_THRESHOLDS``)."""
        from types import SimpleNamespace

        from pycalima.pahchem import population

        th = LADDER_THRESHOLDS[self.parent]
        return population.attachment_fraction(SimpleNamespace(nc=self.nc, ea_ev=th.get(-1), ionisation_ev=th), self.p)

    def capture_coefficients(self, temperature_k):
        """Electron capture coefficient of each charge [cm^3 s^-1], as the population's (``population.capture_coefficient``):
        BT94 with the neutral's ``sticking_neutral`` and the cation factor of ``Params.capture_model`` (``lab_cold``
        by default), ``capture_scale`` on every charge. Until 2026-11-02 the baseline took sticking 1 on cations
        whatever ``capture_model``."""
        from pycalima.pahchem import population

        return np.array([chemistry.electron_capture(self.nc, z, temperature_k,
                                                    sticking=self.sticking_neutral(temperature_k) if z == 0 else 1.0)
                         * population._capture_factor(self, z, self.p, temperature_k) for z in self.charges])

    def sticking_neutral(self, temperature_k):
        """Electron sticking coefficient of the neutral at gas temperature T.

        A number in ``Params.sticking_neutral`` is used as given. With
        "statistical" it is the parent's ``attachment_fraction`` f times the s_e of
        ``attachment.Attachment`` (with that capture fraction) for the parent and its
        anion (PAHdb modes, the ladder's EA, ``LADDER_THRESHOLDS``), the neutral's internal
        energy being its radiative P(E) under the Draine field at G0 = 1. Against the
        ground state (the population's) that P(E) changes s_e by < 10 % for C54 and
        C96 up to G0 = 1e4, but not for C24H12 (0.78x at G0 = 1). Every
        N_H takes the parent's value. Until 2026-11-02 f was ``Params.attachment_fraction`` whatever
        ``attachment_model``.
        """
        s = self.p.sticking_neutral
        if not isinstance(s, str):
            return float(s)
        if s != "statistical":
            raise ValueError(f"sticking_neutral must be a number or 'statistical', not {s!r}")
        if self.anion is None:
            raise ValueError("statistical neutral sticking needs the anion's modes (BaselineModel(anion=...))")
        key = round(float(temperature_k), 6)
        if key not in self._sticking:
            from pycalima.pahchem.attachment import Attachment, grid_excess_cm

            if "neutral_pe" not in self._cm:             # the neutral's radiative P(E) under Draine G0 = 1
                cm = energy_me.CascadeModel(self.species.freqs_cm, scaled_einstein_a(self.species, self.p),
                                            e_max_cm=16.0 * dos.CM_PER_EV, de_cm=10.0, grain_cm=1.0)
                sigma = photo.sigma_uv(self.nc, 0, E_PH, photo.uv_model_key(self.p.uv_cross_section, self.p.nir_ions))
                _, h = self._absorption(fields.draine1978(g0=1.0), sigma, 0, self.nh0)
                self._cm["neutral_pe"] = (cm.energy_cm, cm.steady_state(E_PH, h, {}).probability)
            akey = ("attachment", grid_excess_cm(temperature_k))     # the grid holds the electrons' Maxwellian
            f = self.attachment_fraction()
            if akey not in self._cm:
                self._cm[akey] = Attachment(self.species, self.anion, LADDER_THRESHOLDS[self.parent][-1],
                                            chemistry.disc_radius_cm(self.nc), e_excess_cm=akey[1],
                                            capture_fraction=f,
                                            anion_einstein_a=scaled_einstein_a(self.anion, self.p))
            e_n, p_n = self._cm["neutral_pe"]
            self._sticking[key] = f * self._cm[akey].sticking(temperature_k, e_n, p_n)
        return self._sticking[key]

    # -- per-state molecular inputs ------------------------------------------
    def _modes(self, nh):
        if self.p.modes == "stripped" and nh < self.nh0:
            return self.species.stripped(nh)
        return self.species

    def rf_levels(self, z):
        """Recurrent-fluorescence levels [(E_n cm^-1, f)] of charge z, or (): ``photo.rf_levels`` of ``Params.rf_levels``
        (the ``RF_SPECTRA`` spectra by default)."""
        if not self.p.recurrent_fluorescence:
            return ()
        name = RF_SPECTRA.get(self.parent, {}).get(z) if self.p.rf_levels == "malloci07" else None
        return photo.rf_levels(self.nc, z, self.p.rf_levels, name, photo.rf_structure(self.p.uv_cross_section))

    def _cascade(self, nh, z=None):
        """Cascade of state N_H; with ``z``, including that charge's RF levels."""
        sp = self._modes(nh)
        levels = self.rf_levels(z) if z is not None else ()
        key = (sp.n_modes if self.p.modes == "stripped" else "parent", levels)
        if key not in self._cm:
            cm = energy_me.CascadeModel(sp.freqs_cm, scaled_einstein_a(sp, self.p),
                                        e_max_cm=self.p.e_max_ev * dos.CM_PER_EV, de_cm=self.p.de_cm,
                                        electronic=levels)
            E, counts = dos.beyer_swinehart(sp.freqs_cm, cm.energy_cm[-1] + 200.0)
            self._cm[key] = (sp, cm, E, counts, {})
        return self._cm[key]

    def _channel_rate(self, nh, z, name):
        sp, cm, E, counts, cache = self._cascade(nh)
        p = self.p
        if name == "H" and nh > self.nh0:
            e0, ds, sigma = p.h_superh_e0[1 if z > 0 else 0], p.h_superh_ds, nh - self.nh0
        elif name == "H":
            (e0, ds), sigma = (p.h_even, nh) if nh % 2 == 0 else (p.h_odd, 1)
        else:
            (e0, ds), sigma = p.h2, 2
        key = (name, e0, ds, sigma)
        if key not in cache:
            if p.rate_form == "rrkm":
                ts = rates.transition_state_for_entropy(sp.freqs_cm, 3050.0, ds, n_scaled=5)
                k = rates.rrkm(E, counts, ts, e0 * dos.CM_PER_EV, degeneracy=sigma)
            else:   # Andrews+16 Table 2 effective-temperature form (no degeneracy)
                from pycalima.pahchem.andrews16 import H_LOSS_EVEN, H_LOSS_ODD, H2_LOSS, H_LOSS_SUPERH
                ea, dsa = (H_LOSS_SUPERH["Z>0" if z > 0 else "Z<=0"] if nh > self.nh0 else
                           (H_LOSS_EVEN if nh % 2 == 0 else H_LOSS_ODD) if name == "H" else H2_LOSS)
                cache[key] = rates.arrhenius_effective_temperature(sp.freqs_cm, cm.energy_cm,
                                                                   ea * dos.CM_PER_EV, dsa)
                return cache[key]
            cache[key] = k[np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)]
        return cache[key]

    def _channels(self, nh, z):
        ch = {}
        if nh > 0:
            ch["H"] = self._channel_rate(nh, z, "H")
        if nh <= self.nh0 and nh % 2 == 0 and nh > self.n_solo and nh >= 2:
            ch["H2"] = self._channel_rate(nh, z, "H2")
        return ch

    def ionisation_energy(self, z, nh):
        """Threshold z (Z -> Z+1; z = -1 the EA) of state N_H: the population ladder's at N_H0 (``LADDER_THRESHOLDS``;
        Andrews+16 Table A.1's until clean-up topic 9, G2), shifted per ``Params.threshold_shifts``."""
        ip = LADDER_THRESHOLDS[self.parent].get(z)
        if ip is None:
            return None
        if self.p.threshold_shifts == "dft_ladder":
            return ip + threshold_shifts.ladder_shift(self.parent, nh - self.nh0, z)
        if self.p.threshold_shifts == "andrews16":
            return ip + self.p.ip_shift_per_h * (self.nh0 - nh)
        if self.p.threshold_shifts == "none":
            return ip
        raise ValueError(f"threshold_shifts must be 'dft_ladder', 'andrews16' or 'none', not {self.p.threshold_shifts!r}")

    # -- rates -----------------------------------------------------------------
    def photo_rates(self, env):
        """{(Z, N_H): {"H", "H2", "ion"}} [s^-1] with physical (sink) cascades."""
        field = env.field()
        out = {}
        for z in self.charges:
            sigma = photo.sigma_uv(self.nc, z, E_PH, photo.uv_model_key(self.p.uv_cross_section, self.p.nir_ions)) * self.p.sigma_scale
            for nh in self.nh_values:
                y, h = self._absorption(field, sigma, z, nh)
                ch = self._channels(nh, z)
                rec = dict(self._cascade(nh, z)[1].steady_state(E_PH, h, ch).rates) if ch else {}
                rec["ion"] = photo.ionisation_rate(field, sigma, y, E_PH)
                out[(z, nh)] = rec
        return out

    def _absorption(self, field, sigma, z, nh):
        """(ionisation yield, heating spectrum) of state (Z, N_H)."""
        ip = self.ionisation_energy(z, nh)
        if ip is None or ip >= 13.6:
            y = np.zeros_like(E_PH)
        elif z == 1 and self.p.yield_cation == "wenzel" and self.nc >= 32 and ip < 11.3:
            y = photo.yield_wenzel2020(E_PH, ip, self.nc)
        elif self.p.yield_model == "lepage":
            y = photo.yield_lepage2001(E_PH, ip, form="montillaud13")
        else:
            y = photo.yield_jochims1996(E_PH, ip)
        heat_y = np.zeros_like(E_PH) if self.p.ionising_photons_heat else y
        return y, photo.heating_spectrum(field, sigma, heat_y, E_PH)

    def carbon_loss_rates(self, env, bare=None):
        """{Z: carbon atoms lost per second} of the bare skeleton (N_H = 0), one cascade per charge on the bare skeleton of
        that charge, as the population's (``population.bare_channels``: ``CARBON_LOSS[params.carbon_loss]`` and, from
        N_C ``population.BARE_FOLD_MIN_NC``, folding into a cage, which removes the PAH but no carbon). The channels
        compete with each other and with IR cooling; the result is sum_channel n_C k_channel.

        ``bare``: {Z: PAHSpecies} of the bare skeletons by charge (``export_pah_tables.pahdb_bare_skeletons``; a charge
        PAHdb did not compute takes the nearest one, as ``population.bare_species``), or one PAHSpecies for every charge,
        or None: the stand-in ``species.stripped(0)`` with its Einstein A times ``population.BARE_IR_LAW`` (BaselineModel
        holds the neutral parent's modes only, so its cations cannot take the population's cation law: the export always
        passes PAHdb's skeletons). An RRKM entry builds its transition state by removing the C-C stretch nearest
        1600 cm^-1 and scaling the 5 lowest modes to its dS. Sources and confidence are in the card.

        Clean-up topic 6 (F-1, F-2; the user's D6): until then one mode set for every charge, ``stripped(0)`` without the
        law by default, no fold channel, and a cache that ignored ``bare``, so the C96 bin ran ~5e4x above the
        population.
        """
        from types import SimpleNamespace

        from pycalima.pahchem import population

        channels = population.bare_channels(SimpleNamespace(nc=self.nc), self.p)
        field = env.field()
        out = {}
        for z in self.charges:
            sp = self._bare_skeleton(z, bare)
            # keyed on the skeleton's modes and the channels (F-1: until then on "bare" alone, so a second call with
            # another ``bare`` returned the first's rates, x30 for C24: 1.31e-7 instead of 4.38e-9)
            key = ("bare", np.asarray(sp.freqs_cm, float).tobytes(), np.asarray(sp.einstein_a, float).tobytes(), channels)
            if key not in self._cm:
                cm = energy_me.CascadeModel(sp.freqs_cm, scaled_einstein_a(sp, self.p),
                                            e_max_cm=self.p.e_max_ev * dos.CM_PER_EV, de_cm=self.p.de_cm)
                E, counts = dos.beyer_swinehart(sp.freqs_cm, cm.energy_cm[-1] + 200.0)
                pick = np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)
                self._cm[key] = (cm, population._bare_rates(sp.freqs_cm, E, counts, pick, 0.0, channels))
            cm, k = self._cm[key]
            sigma = photo.sigma_uv(self.nc, z, E_PH, photo.uv_model_key(self.p.uv_cross_section, self.p.nir_ions)) * self.p.sigma_scale
            # the bare skeleton at the intact ladder threshold, as the population's bare tables take it (state_threshold;
            # clean-up topic 9, G2: before, threshold_shifts' -4 H slope extended to N_H = 0, C96 IP0 6.46 eV)
            _, h = self._absorption(field, sigma, z, self.nh0)
            r = cm.steady_state(E_PH, h, k).rates
            out[z] = float(sum(n * r[name] for name, n, *_ in channels))
        return out

    def _bare_skeleton(self, z, bare):
        """The PAHSpecies of the bare skeleton at charge z for ``carbon_loss_rates``' ``bare``."""
        from pycalima.pahchem import population

        if isinstance(bare, dict) and bare:
            return bare[min(bare, key=lambda q: (abs(q - z), q))]
        if bare is not None and not isinstance(bare, dict):
            return bare
        st = self.species.stripped(0)
        a, b = population.BARE_IR_LAW
        return replace(st, einstein_a=st.einstein_a * a * self.nc ** b)

    def network(self, photo_rates, env):
        from pycalima.pahchem.population import ASSOCIATIVE_DETACHMENT

        p, T = self.p, env.temperature_k
        net = PAHNetwork(self.charges, self.nh_values)
        Z = np.array(self.charges)[:, None] * np.ones((1, len(self.nh_values)), int)
        NH = np.array(self.nh_values)[None, :] * np.ones((len(self.charges), 1), int)
        get = lambda key: np.array([[photo_rates[(z, n)].get(key, 0.0) for n in self.nh_values]
                                    for z in self.charges])
        top_z, top_nh = max(self.charges), max(self.nh_values)
        net.add("H loss", get("H"), dnh=-1)
        net.add("H2 loss", get("H2"), dnh=-2, h2_released=1)
        net.add("photoionisation", np.where(Z < top_z, get("ion"), 0.0), dz=+1)
        per_z = self.capture_coefficients(T)                               # independent of N_H
        capture = np.repeat(per_z[:, None], len(self.nh_values), axis=1)
        net.add("electron capture", np.where(Z > min(self.charges), capture * env.n_e, 0.0), dz=-1)
        sigma_geo = CORONENE_GEOMETRIC_A2 * self.nc / 24.0
        barrier = np.select([NH == self.nh0, NH == self.nh0 + 2], [0.06, 0.035], 0.0)
        neutral = p.addition_neutral_scale * np.where(
            NH < self.nh0, 0.07 * chemistry.cross_section_rate(T, sigma_geo),
            chemistry.cross_section_rate(T, sigma_geo, barrier))
        can_add = NH < top_nh
        net.add("H addition, cations", np.where((Z > 0) & can_add, p.addition_cation * env.n_h, 0.0), dnh=+1)
        net.add("H addition, neutrals", np.where((Z == 0) & can_add, neutral * env.n_h, 0.0), dnh=+1)
        ad_from = {"dehydrogenated": NH < self.nh0, "all": can_add}[p.associative_detachment]
        net.add("associative detachment", np.where((Z == -1) & ad_from, ASSOCIATIVE_DETACHMENT * env.n_h, 0.0), dz=+1, dnh=+1)
        # From the N_H cap it lands on the cap (clean-up topic 4, F2; D8). Assumed: the H that detaches the electron
        # leaves again, so dnh = 0 takes no H from the gas, and no H2 is counted from this path
        # (check_pah_h2_formation.py counts only the plain "associative detachment" flux).
        if p.associative_detachment == "all":
            net.add("associative detachment, at the N_H cap",
                    np.where((Z == -1) & (NH == top_nh), ASSOCIATIVE_DETACHMENT * env.n_h, 0.0), dz=+1)
        er = chemistry.cross_section_rate(T, p.eley_rideal_a2) * env.n_h
        net.add("Eley-Rideal", np.where(NH > self.nh0, er, 0.0), dnh=-1, h2_released=1)
        return net

    def summary(self, env, photo_rates=None):
        """Observables of the steady state at ``env``."""
        pr = self.photo_rates(env) if photo_rates is None else photo_rates
        net = self.network(pr, env)
        f = net.steady_state()
        fh = np.array(list(net.hydrogenation_fractions(f).values()))
        nh = np.array(self.nh_values)
        fz = net.charge_fractions(f)
        return {"f_dehydrogenated": float(fh[nh < self.nh0].sum()),
                "f_superhydrogenated": float(fh[nh > self.nh0].sum()),
                "mean_nh_over_nh0": float(fh @ nh / self.nh0),
                "f_cation": float(sum(v for z, v in fz.items() if z > 0)),
                "f_anion": float(fz.get(-1, 0.0)),
                "h2_per_pah_per_s": net.h2_formation_rate(f)}


#: One-at-a-time perturbations: name -> Params overrides (low, high).
PERTURBATIONS = {
    "H-loss E0 (even) +-0.5 eV": ({"h_even": (3.91, 12.0)}, {"h_even": (4.91, 12.0)}),
    "H-loss dS +-40 J/K/mol": ({"h_even": (4.41, -28.0)}, {"h_even": (4.41, 52.0)}),
    "H-loss E0 (odd) +-0.5 eV": ({"h_odd": (2.66, 10.0)}, {"h_odd": (3.66, 10.0)}),
    "H2-loss E0 +-0.5 eV": ({"h2": (4.08, 40.0)}, {"h2": (5.08, 40.0)}),
    "superH H-loss E0 +-0.3 eV": ({"h_superh_e0": (1.1, 1.25)}, {"h_superh_e0": (1.7, 1.85)}),
    # clean-up topic 5b, D2: the dS before (West+18 R20's aromatic first H, ad hoc) and Boschman+15 Table A.2's
    "superH dS 55.6 -> 12 / 20.9": ({"h_superh_ds": 12.0}, {"h_superh_ds": 20.9}),
    "rate form: Andrews Arrhenius-T_e": ({"rate_form": "arrhenius_te"}, None),
    "mode set: stripped per state": ({"modes": "stripped"}, None),
    "UV cross section x0.5 / x2": ({"sigma_scale": 0.5}, {"sigma_scale": 2.0}),
    # ``ir_scale`` changes the cooling rates (their competition with the losses and RF, the multiphoton heating), not
    # the energy a closed cascade radiates
    "IR x3 (ad hoc rate sensitivity; harmonic IR cooling rates match storage-ring data within ~2, Stockett+23/25; "
    "anharmonic enhancement positive but unquantified)": (None, {"ir_scale": 3.0}),
    "recurrent fluorescence off": ({"recurrent_fluorescence": False}, None),
    "ionisation yield: Le Page": ({"yield_model": "lepage"}, None),
    "cation ionisation yield: Jochims": ({"yield_cation": "jochims"}, None),
    "ionising photons heat": ({"ionising_photons_heat": True}, None),
    "thresholds: Andrews' 0.1 eV per H": ({"threshold_shifts": "andrews16"}, None),
    "electron capture x/6.5 (range)": ({"capture_scale": 1 / 6.5}, {"capture_scale": 1.0}),
    "neutral sticking 1e-2": ({"sticking_neutral": 1e-2}, None),
    "cation H addition x0.5 / x2": ({"addition_cation": 0.7e-10}, {"addition_cation": 2.8e-10}),
    "neutral H addition x/3": ({"addition_neutral_scale": 1 / 3}, {"addition_neutral_scale": 3.0}),
    "Eley-Rideal sigma x/3": ({"eley_rideal_a2": 0.02}, {"eley_rideal_a2": 0.18}),
}
#: Perturbations that leave the photo-rates unchanged (reuse them).
CHEMISTRY_ONLY = {"electron capture x/6.5 (range)", "neutral sticking 1e-2", "cation H addition x0.5 / x2",
                  "neutral H addition x/3", "Eley-Rideal sigma x/3"}


def sensitivity(parent, species, env, base=Params(), keys=None, anion=None):
    """{perturbation: (summary_low, summary_high)} plus "baseline"."""
    model = BaselineModel(parent, species, base, anion)
    base_pr = model.photo_rates(env)
    out = {"baseline": model.summary(env, base_pr)}
    for name in (keys or PERTURBATIONS):
        pair = []
        for over in PERTURBATIONS[name]:
            if over is None:
                pair.append(None)
                continue
            m = BaselineModel(parent, species, replace(base, **over), anion)
            pair.append(m.summary(env, base_pr if name in CHEMISTRY_ONLY else None))
        out[name] = tuple(pair)
    return out
