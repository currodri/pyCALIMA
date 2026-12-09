(physics-pahchem-status)=
# PAHchem: current state (2026-11-25)

This page is the entry point to the state of `pycalima.pahchem`. It says where
each kind of information lives, which pages and figures are dated snapshots,
and what is still open. It does not repeat the numbers: they stay in the pages
it points to.

These older pages are kept as dated records, and each says so at the top:
- {doc}`pahchem-briefing` and its figures: 2026-10-20, figures rebuilt on
  2026-10-26;
- {doc}`pahchem-audit`: the audit of 2026-10-20;
- {doc}`pahchem-pdrs4all-comparison`: 2026-10-21.

Results and plots are not in git. Paths below that start with `results/` are
under the results directory (`calima-paths` shows where it resolves). Every
folder there is labelled in `results/pahchem/README.md` and
`results/plots/pahchem/README.md`, and superseded runs are in
`results/pahchem/archive/`.

## 1. Where to look

| Question | Current source | Notes |
|---|---|---|
| What each part computes, and every gate's result | {doc}`pahchem-spec`, "Status" | milestone by milestone, M1–M7, then the cosmic rays |
| Charge, gas coupling, hot gas, the joint (Z, N$_{\rm H}$) chain | {doc}`pahchem-gas-coupling` §2.2b–2.2i and §4 | up to 2026-11-11 |
| The verdict of every benchmark | `diagnostics/pahchem/briefing_benchmarks.csv` | 172 rows with `status`, `cause` and `needs`; last edited 2026-11-05 |
| Disagreements with published models and data | {doc}`pahchem-briefing` §D; {doc}`pahchem-spec`, M5 and the extended targets | summary in §5 |
| Uncertainties still to model, decisions still open | this page, §6 | |
| Data we need and cannot get | {doc}`pahchem-data-requests` | summary in §7 |
| UV cross sections | {doc}`pahchem-uv-absorption` | band positions still an open decision (§5) |
| Carrying the physics into RAMSES | `diagnostics/pahchem/pahrt/README.md`, branch `feature/pahrt` | 2026-11-24; frozen 2026-11-25, when the GSD line restarted from main (§3) |
| Audits after 2026-10-20 | `results/pahchem/audit_2026-11-04/REPORT.md`, `results/pahchem/audit_open_2026-11-06/README.md` | the fixes are on main (PRs #11 and #12) |
| The external audit of 2026-11-25 | its claims were checked against the code; the verified fixes are PRs #18 (cache format), #24 (C 1s live states) and #25–#29, all on main since 2026-11-25 (§2) | its spin-degeneracy, attachment-temperature and solver-trap claims did not hold |

To list the open benchmarks with their cause and what they need:

```bash
python -c "import csv; r=[l for l in open('diagnostics/pahchem/briefing_benchmarks.csv') if l[0] != '#']; [print(x['id'], '|', x['cause'], '|', x['needs']) for x in csv.DictReader(r) if x['status'] == 'OPEN']"
```

Replace `'OPEN'` with `'PARTIAL'` for the partial ones.

## 2. The defaults on main, and when they changed

A result is current only if it was computed after the last default change
that can move it. The figure dates of §8 are read against this table.

| Since | Default (`Params`, {mod}`pycalima.pahchem.baseline`) | Described in |
|---|---|---|
| 2026-10-25 | `detachment = "valence"` | {doc}`pahchem-gas-coupling` §4b |
| 2026-11-01 | `uv_cross_section = "octopus_library"`; the neutrals' bands shifted +0.4 eV, labelled ad hoc | {doc}`pahchem-uv-absorption` §4e, §5 |
| 2026-11-02 | `capture_model = "lab_cold"`, `attachment_model = "size"`, both stated as extrapolations | {doc}`pahchem-gas-coupling` §2.2b |
| 2026-11-02 | `charge_ladder = "cold_limit"` | §2.2c |
| 2026-11-03 | `kshell = "auger"`, `recombination_dissociation = True`, `ionisation_heating = True` | §2.2c |
| 2026-11-04 | `photoelectron_reference = "neutral"`; proton emission, C$_2$H$_2$ loss and the destruction of bare skeletons | §2.2c, §2.2e, §2.2f |
| 2026-11-05/06 | the fixes of the 2026-11-04 audit: collisions, hot gas, the CR-induced UV, the ladder top | the audit reports of §1 |
| 2026-11-11 | `threshold_shifts = "dft_ladder"`, `threshold_calibration = "measured"` | §2.2h, §2.2i |
| 2026-11-25 | every present charge live in fields reaching the C K edge (PR #24; before, C 1s Auger steps out of the top live state were booked as Coulomb explosions); stored super-H tables rebuilt (`SUPERH_VERSION` 2, PR #18) | §2.2c, §2.2h |
| 2026-11-25 | the audit's fixes. The charge ladder repeats a computed step only within 25 % of the conductor fit, else it takes the fit (PR #25; 28 molecules, of which C$_{115}$H$_{29}$ reached +16 below 13.6 eV). Odd-N$_{
m H0}$ parents (57 π radicals) count H-loss values and super-H barriers from the parent (PR #26; their intact H loss was far too fast). Cells with old-star light above their G$_0$ (`optical_isrf` > G$_0$) get multiphoton tables on G$_0$ nodes that follow their field shape (PR #29; before, the old stars were scaled with every node, and cells below G$_0$ = 1 were extrapolated). The group tables' anion absorbs with `state_sigma` (PR #27; +0.04 % on the bin K) | §2.2c, §2.2h, §4d |
| 2026-11-25 | PR #32: in a field band below a state's intact threshold, the states of lower threshold keep their own ionisation (`valence_ionisation_rates`; full fields unchanged, except the opt-in joint chain's live top in fields cut at 13.6 eV, whose super-H states' ionisations were booked as explosions until PR #47); `hydrogen_tables` takes `Environment`'s old-star light (`optical_isrf` 1, was 0); `calima-export` runs the legacy `pahchem_dissociation_tables` only on request (`--stages`); the loss yields' round-off guard allows ~n ulp over n bins (the hot-gas grids) | §2.2h, {doc}`/cli/calima-export` |
| 2026-11-26 | PR #33: dark clouds at G0 = 0 solve again with the fission default (`_interp_g0` gives the photon rates their limit, 0; they had raised since 2026-11-05). PR #35, opt-in joint chain: an odd parent's first super-H IP0 is fitted to the ΔSCF of C$_{27}$H$_{13}$, C$_{31}$H$_{15}$ and C$_{43}$H$_{17}$ (0.20 eV below the ladder's law; effect ≤ 0.008). The fits' deposits (98 % product-state ionisation heat, not captures) count on the charge state that emits them, in `fit_pdrs4all_spectra`'s shares (RESULT_VERSION 10, `Population.deposit_powers`) and the briefing's split; since 2026-11-03 the shares had left them out. The Orion Bar card's fronts take n$_{\rm H}$ = P/T for P = 3 × 10⁷ – 2 × 10⁸ K cm$^{-3}$ and n$_e$ = x$_e$ n$_{\rm H}$ (5.6–48 cm$^{-3}$), as the Atomic PDR, instead of the recombination lines' n$_e$ = 60–100 of the denser C$^+$/C/CO layer (kept as `n_e_crrl`) |
| 2026-11-29 | PR #40, opt-in joint chain: it builds in fields reaching the C K edge, which raised in every one (the deposit check took the round-off of what earlier deposits had left of a charge step, and C 1s products, which lose an H with probability ~1, left a residual of round-off size). `Population.joint_deposit_powers`: the deposits' IR power per (Z, N$_{\rm H}$) state, on the charge that emits them (as `deposit_powers`, PR #38), linear in the state | §2.2h |
| 2026-11-29 | PR #41: band-cut fields count their photons once (`RadiationField.flux_on`: the trapezoid of a cut integrand, a band edge on a node half-weighted; before, each edge counted half a cell beyond it, +4 % of the 15.2–24.59 eV group's photons), summed fields' abutting parts half each at their edge, and Kurucz fields reach their e$_{\rm max}$ cut (a node there). Draine cells ≤ 1e-7; a 40 kK star: ⟨Z⟩ +0.005, heating +0.5 %, carbon loss up to +7 %. Stored bases and tables rebuilt (`BASIS_VERSION` 11, `BARE_VERSION` 2, `SUPERH_VERSION` 3). The briefing's Orion Bar fits (40 kK star), refitted on 2026-11-29: the same best cells, the cation shares +0.002, the rms ≤ 5 × 10⁻⁵ ({doc}`pahchem-briefing` §B) | §2.2c |
| 2026-11-29 | PR #42, opt-in joint chain: each N$_{\rm H}$'s photoionisation deposits at its own shifted threshold, photon energy by photon energy (`Population._photo_deposits`; before, the intact deposits times one ratio over the whole field, which made the chain non-linear in the spectrum). C$_{22}$H$_{12}$'s deposit IR power −0.7 to −5.5 % in the five phases, C$_{54}$H$_{18}$'s H$_2$ up to +3 %; the charge-averaged chain unchanged (so are the briefing's fits and gas-coupling checks, rerun 2026-11-29) | §2.2h |
| 2026-11-29 | PR #45: a summed field (`Environment.field_sum`) counts each part's photons as the part alone does (`RadiationField.parts`: the sum of the parts' `flux_on`, each keeping its own half cell at an edge it shares), so its single-photon rates are the sums of its parts'. Since PR #41 two abutting parts had held the mean of the two sides at their shared node, under the node's whole weight. That was wrong where E$_{\rm PH}$'s cells differ on the two sides. For a pair of RT groups at 15.2 eV (cells 0.32 / 0.02 eV) the photons were off by −1.8 % at α = 1, −2.8 % at α = −3 and +1.6 % at α = 12; at the other edges ≤ 0.3 % at 13.6, up to −1.1 % at 24.59 and ≤ 0.2 % at 54.42 eV. C$_{22}$H$_{12}$'s absorbed power in all seven groups at α = 1 was −1.1 % (found by the GSD kernels' V1). Parts that do not touch (an AGN's far UV and X-rays) and every other field are unchanged. Only the summed shapes' stored bases and tables are rebuilt (`SUM_FIELD_VERSION` 2) | §2.2c |
| 2026-11-30 | PR #47, opt-in joint chain: each N$_{\rm H}$'s shifted yield is its yield law at E − shift (`population._shifted_yield`; before, the intact yield on E$_{\rm PH}$ interpolated at E − shift, which across E$_{\rm PH}$'s 13.6–13.91 eV cell ionised C$_{196}$H$_{38}$'s +5 from 13.51 eV instead of 13.65), and a charge is live if the one below ionises at any N$_{\rm H}$ (`Population._live`; since PR #32 the ionisations of the live top's super-H states had been booked as Coulomb explosions of the whole molecule). In the GSD P0 truth (33 molecules, 214 cells; CALIMA_GSD_dev `studies/pah_lean_20261127`) C$_{196}$H$_{38}$'s carbon loss, all such explosions (1.1 × 10⁻⁸ C s⁻¹ in the PDR at 40 kK), is now 0, and C$_{34}$H$_{16}$ and C$_{28}$H$_{14}$ reach +3 instead of exploding: their carbon loss falls by up to 16 dex in dense and shielded gas and stays in the PDR and WNM. Every other output moves ≤ 3 × 10⁻⁴ (⟨ΔN$_{\rm H}$⟩ ≤ 0.002 H); the charge-averaged chain is unchanged. Both chains: `PAHSpecies.stripped` breaks intensity ties by mode order (NumPy's default sort broke them by CPU: the laptop and megatron dropped different modes of 19 of the 33 P0 molecules); in P0 the carbon loss moves ≤ 2.5 %, H$_2$ ≤ 0.9 %, ⟨Z⟩ ≤ 7 × 10⁻⁴, the default chain's band fluxes ≤ 0.5 %. Disk keys are the same on every machine (`_feed`: floats to 2⁻³² of each value and 2⁻⁴⁰ of an array's largest; np.geomspace's grids differed in the last bit), so every stored basis and table is rebuilt once (`BASIS_VERSION` 12, `BARE_VERSION` 3, `SUPERH_VERSION` 4, `RESPONSE_VERSION` 6, `ESCAPE_VERSION` 2, `CR_VERSION` 5, `HOT_VERSION` 2) | §2.2c, §2.2h |
| 2026-12-09 | PR #49, `disruption = disruption.PAH`: the top charge comes from the disruption law PAHs share with the GSD grain bins ({mod}`pycalima.models.dust_charge.disruption`; CALIMA_GSD_dev `studies/disruption_law_20261208`, the user's choices of 2026-12-09), Z$_{\rm top}$ = min(⌊0.2 N$_{\rm C}$⌋, ⌈min(x$_f$, x$_{em}$)⌉ − 1) with x$_{em}^2$ = (E$_\infty$ a$^2$/e)$^2$ + c$_{em}^2$ N$_{\rm C}$, c$_{em}$ = 1.81 from C$_{60}$'s +14 instead of Holm+11's 2.19. Tops fall by 1–3 for N$_{\rm C}$ ≥ 100 only (C$_{110}$ +22 → +20, C$_{150}$ +26 → +24, C$_{216}$ +32 → +29), and the emission-limited range starts at N$_{\rm C}$ 100 (was ~115). Past an emission-limited top a bare skeleton now emits a C$^+$ and leaves the library one carbon smaller (`destruction_rates` "Cp", "Cp_atoms"; `gas_rates` "carbon_ion_source") instead of exploding. Measured effect (6 molecules × EUV ψ 10⁴, 10⁶, X-rays G0-equivalent 10⁴): only C$_{110}$H$_{26}$ under X-rays changes, its explosions past +22 (lifetime 2.6 Myr) becoming proton emissions past +20 (~10²⁵ yr); the GSD P0 truth is unchanged to the bit. The opt-in hot-gas carbon loss of N$_{\rm C}$ ≥ 100 at their tops (≳ 3 × 10⁶ K) is one carbon per step instead of the whole molecule (not rerun). `Params(disruption=disruption.HOLM11)` gives the rule before | {doc}`pahchem-gas-coupling` §2.2e |

Off by default (opt-in): `cosmic_rays`, `hot_gas`, `coulomb_escape`,
`double_ionisation`, `hydrogen_chain = "joint"` (since 2026-11-25 an odd-N$_{\rm H0}$ parent's super-H thresholds take
the ladder one H later, from a ΔSCF ladder of C$_{31}$H$_{15}$; since 2026-11-26 the first super-H IP0 is fitted to C$_{27}$H$_{13}$, C$_{31}$H$_{15}$ and C$_{43}$H$_{17}$, and the EA past +2 H is known to fall 0.1–0.5 eV below the law; {doc}`pahchem-gas-coupling` §2.2h), the deep super-hydrogenated chain (`superh_chemistry = "deep"`,
PR #18; molecules with N$_{\rm C}$ ≳ 100 still reach its +24 cap in shielded and dense gas), and every band convention
other than `legacy` (`Population(band_convention=...)`). Two brackets of PR #28: anions with the cations' super-H
barriers (`superh_anion_barriers = "cation"`), and `associative_detachment = "all"`, now weighed by its
thermochemistry (EA < D).

## 3. Work that is not on main

| Where | What | State |
|---|---|---|
| `feature/gsd` | the GSD implementation, restarted from main on 2026-11-25 | its design is to be set first |
| `feature/pahchem-even-superh-34` | ΔSCF +3/+4 H of the even ladder parents (C24H12, C54H18, C96H24; `make_ladder.py --superh 4`), to test the threshold laws' "+3 = +1, +4 = +2" extension, under which the odd parents' EA drifts 0.14–0.50 eV low ({doc}`pahchem-gas-coupling` §2.2h) | DIaL3 686526–686530, submitted 2026-11-26; a drift term for every parent waits on the results |
| `feature/pahrt` (holds `study/pahrt` and the GSD branch `feature/gsd-a3c`) | how much of pahchem can enter RAMSES as bin-averaged kernels with a per-cell solver | frozen at the restart (5ff3c12), kept as the record. It had decided, on 2026-11-24, equilibrium per cell for every PAH bin with nothing tracked |

## 4. What passes

The benchmark file (2026-11-05) holds 73 PASS, 57 PARTIAL, 31 OPEN and 11
WITHDRAWN rows:

| Milestone | PASS | PARTIAL | OPEN | WITHDRAWN |
|---|---|---|---|---|
| M1, statistical mechanics | 3 | 1 | 0 | 0 |
| M2, rates and laboratory gates | 9 | 0 | 2 | 0 |
| M3, photophysics and the master equation | 8 | 1 | 1 | 0 |
| M4, the (Z, N$_{\rm H}$) network | 4 | 2 | 1 | 0 |
| M5, reproductions of published models | 21 | 12 | 15 | 0 |
| M6, RAMSES tables | 1 | 0 | 1 | 0 |
| M7, emission and observations | 11 | 6 | 10 | 10 |
| CR, cosmic-ray collisions | 7 | 3 | 1 | 1 |
| GC, PAH–gas coupling | 9 | 32 | 0 | 0 |

The foundations hold: M1–M4, the emission of one molecule and of a family
(M7a, M7b), and the cosmic-ray gates G1 and G4 pass ({doc}`pahchem-spec`,
"Status"). Most of the gas-coupling rows are PARTIAL for the reasons in §5.

How current these verdicts are:
- The GC rows, the PDRs4All fits, the cosmic-ray and the hot-gas rows run
  pahchem's own defaults, so they predate the threshold calibration of
  2026-11-11. {doc}`pahchem-gas-coupling` marks its CR and hot-gas numbers
  "to be rerun".
- The reproductions take each paper's stated inputs where given
  (`src/pycalima/pahchem/method_cards/`). Where an input is unstated they fall
  back on pahchem's choices, so only a rerun shows whether a later default
  moved them.

## 5. Disagreements with published models and data

Each line is one or more rows of the benchmark file, with its section in
{doc}`pahchem-spec`. The briefing's figures D01–D08 show the first group, as
of 2026-10-26.

**Published models (M5).** Most of these gaps trace to inputs the papers do not
state; each has an author question in {doc}`pahchem-data-requests`.
- **Montillaud+13 Fig. 10:** our contours of total dehydrogenation sit
  +1.0 to +1.5 dex higher in G$_0$ with parent modes, and +0.3 to +0.8 dex
  with modes stripped per missing H. E$_{\rm th}$(C$_{54}$H$_{18}$) is 19.5 eV
  against their 17 eV.
- **Andrews+16, NGC 7023:**
  - we keep C$_{54}$H$_{18}$ ≥ 97 % normally hydrogenated, while their Fig. 7
    needs a k$_{\rm IR}$ ~10³ smaller;
  - the charge has the right shape but is 2–3× off in γ;
  - their C$_{96}$ k(E) is matched only to ~0.4 dex, unexplained.
- **Murga+20/22 (SHIVA):**
  - partial destruction is 1–4 dex high (rms 2.5 dex);
  - the two papers need opposite readings of SHIVA's p(E);
  - model b of Murga+22 is largely resolved (PAHs ≥ 6 Å within 0.05), apart
    from PDR 2 (+0.12 to +0.17);
  - Murga+20 Fig. 3 charges match in 48–57 of 66.
- **Allain+96:**
  - the dissociation of PAH 50 C is −1.4 dex from their paper I Table 4;
  - our network destruction times are 1–2 dex shorter than theirs;
  - our small PAHs are too dehydrogenated.
- **Le Page+01/03:** naphthalene$^+$ needs E$_0$ ≈ 4.2 eV, not their 4.5 eV.
  The charge fractions are off by up to 0.07.
- **Laboratory against laboratory:** the West+18 and Jochims+94 H-loss
  thresholds differ by 0.7–1.4 eV. This is carried as an uncertainty on E$_0$.
- **Gate G2, electron-impact ionisation:** our model is 0.99–1.80× our own
  BEB(HF) over 15 eV–5 keV, depending on the molecule. The fix is a decision,
  not more modelling (§6).

**Gas balances (GC).**
- **Diffuse ISM (Wolfire+08 C$^+$ neutralisation and C I/C II; Lepp+88
  metals):** these pass only if the PAH carbon sits mostly in
  N$_{\rm C}$ ≳ 50, because of the size-dependent attachment. This is read as a
  constraint on the PAH size distribution, not as a failure.
- **Tielens 2021 PDR charge:** pahchem is less ionised, because its electron
  capture is 2.2× Tielens'.
- **EUV charge against WDB06:** pahchem charges higher above ψ ~ 10$^5$,
  through the unit yield of multiply charged ions above 20 eV. No yield has
  been measured above +1 → +2.
- **Hot gas against Micelotta+10b:**
  - for N$_{\rm C}$ = 50, carbon loss by electrons is 0.05–0.4× theirs above
    3×10$^5$ K;
  - ion knock-outs are 1.7–2.8× theirs.

**Observations (M7).**
- **PDRs4All, Orion Bar:**
  - with C$_{54}$H$_{18}$, 3.3/11.2 is ×1.7–2.1 high in the H II and atomic
    templates, and 12.7/11.2 is ×1.5–1.7 low;
  - the fitted edge-structure ratios differ from Khan+25's, but the band
    assignment is model-dependent, so this is open rather than a
    contradiction;
  - the stated conditions are too wide to test the charge: every observed
    ratio lies inside the model range.
- **The 3.4 µm complex:** PAHdb's aliphatic species give 3.4/3.29 ≈ 0.01–0.02,
  against 0.35–0.51 observed. CH$_2$ and CH$_3$ side groups on the fitted
  population give it with 2.3–4.5 % aliphatic carbon.
- **The Demyk+26 laboratory laws:** applied to the population, they put the
  3.29 µm band ~11 cm$^{-1}$ too blue and too narrow.
- **ERE:** the efficiency follows the cation fraction, which is the wrong
  trend with U.
- **Not reproducible from the papers:** the binned results of
  Maragkoudakis+20 and Rigopoulou+21.

## 6. Uncertainties still to model, and open decisions

**Decisions open.**
- **Band shapes and positions** (`pahchem.band_conventions`). The `legacy`
  default puts the 11.2 µm band at 11.39 µm. The sourced conventions change
  11.0/11.2 by about 2×. Until a default is chosen, band-ratio tests of the
  charge depend on the convention. The choice is tied to a PDRs4All refit,
  which waits until the physics settles.
- **UV band positions:** the neutrals' +0.4 ± 0.1 eV shift is ad hoc and is
  not applied to the ions ({doc}`pahchem-uv-absorption` §5b).
- **Gate G2:** adopt BEB for the electron dz = +1 rate, or scale the
  Li & Draine dipole strength.
- **EUV yields of multiply charged ions:** the default is a unit yield above
  max(20 eV, IP); the `coulomb_escape` bound is opt-in.
- **Hot gas:** it stays opt-in. The per-bin sputtering tables computed through
  pahchem are deferred.

**Physics resting on stand-ins or extrapolations.**
- **Electron capture and attachment** are extrapolated beyond the laboratory
  sizes: C$_{16}$–C$_{54}$ for cations, C$_{24}$–C$_{60}$ for attachment. No
  single attachment fraction fits every observation
  (`results/pahchem/capture_study_2026-10-26/RESULTS.md`).
- **Charges above the computed ones (+2 to +3):** they take the IR and UV of the
  top computed state.
- **Bare skeletons:**
  - their IR cooling comes from a size law (rms ×2);
  - the fission barriers are fitted to five PAHs no larger than C$_{24}$.
- **Cosmic rays:**
  - the secondary electrons are not wired in (the CRISpy spectra are in
    `results/pahchem/cr_secondary_electrons/`);
  - the CR-induced UV is Heays+17's.
- **Super-hydrogenation:**
  - the +4 cap binds in shielded and dense gas;
  - the deep chain (PR #18) has no physical stop for large PAHs.
- **Attachment to radicals:** their attachment fraction has not been measured.
- **Missing carriers:**
  - aliphatic side groups for the 3.4 µm complex;
  - clusters or VSGs for the 11.25 µm component;
  - cations or N-substituted species for the blue shift of the CC bands.
- **Sensitivity ranking** ({doc}`pahchem-spec`, M5). Four inputs each move
  C$_{54}$H$_{18}$'s dehydrogenation by ~1 dex: per-state modes, the UV cross
  section, the H/H$_2$-loss barriers and the IR/RF cooling. The ranking was
  computed in early October, before the UV library and the new sticking. Its
  ordering is what sets the data requests.

**Not done yet.**
- M6: the end-to-end check of the RAMSES tables. It is now part of the
  per-cell solver of `feature/pahrt`, frozen on 2026-11-25. Its README lists the open issues:
  - the averaged hydrogenation of bins 1–2;
  - fast fluctuations;
  - charges above +2;
  - multiphoton heating and the field shape;
  - the in-bin shape.
- The WD01 cross-check of the M4 charge balance.
- The storage-ring RF decay curves.
- The audit's item m13 (the baseline's folding).
- `results/pahchem/octopus_library/` is the 57-state build of 2026-10-29. It is
  named in {doc}`pahchem-uv-absorption` §0 and read by
  `diagnostics/pahchem/octopus/shift_sensitivity.py`, but it is older than the
  shipped anchor file (92 states, rebuilt on 2026-11-06). It needs a rebuild
  with `diagnostics/pahchem/octopus/build_library.py`.

## 7. Missing data

{doc}`pahchem-data-requests` holds the list, ranked by the sensitivity ranking
(it was last edited on 2026-11-11):
- **T1, spectra-style DFT (ask now).** Per-state modes along the hydrogenation
  ladder, and IP/EA ladders. Our own B3LYP ladders cover
  N$_{\rm H0}$ − 4 … N$_{\rm H0}$ + 2 since 2026-11-10; higher-level values and
  the deeper and bare states are still wanted.
- **T2, reaction paths.** The H- and H$_2$-loss barriers.
- **T3, excited states.** UV cross sections per state, and the electronic
  states behind RF and the ERE.
- **Asked of others:**
  - the recombination of large cations (no measurement above C$_{16}$);
  - ML-MD spectra of ions;
  - CH-stretch intensities at N$_{\rm C}$ ~ 100;
  - the aliphatic carriers;
  - the Demyk+26 laws for larger PAHs;
  - the Mackie+18 VPT2 intensities.
- **Questions to authors:** Montillaud/Joblin, Candian/Tielens (Andrews+16),
  Murga/Wiebe (SHIVA) and Allain/Léger.

The `needs` column of the benchmark file names the measurement each PARTIAL or
OPEN row lacks. Examples:
- the EUV yields of PAH ions above +1;
- absolute C 1s ion yields;
- the dissociative-recombination branching of PAH cations;
- photoelectron spectra of PAH cations;
- anion photodetachment yields;
- the size distribution of diffuse-ISM PAHs.

The literature still to be supplied is in {doc}`pahchem-gas-coupling` §5.

## 8. Figures: which are current

| Figures | Made | Status |
|---|---|---|
| `results/plots/pahchem/briefing/` (sets A–E) | 2026-11-29 | rebuilt from main aa767db (PRs #39–#43), current. Steps 1–2b ran on megatron (`results/plots/pahchem/briefing_megatron_2026-11-29.log`). The fits B1–B7 are a refit with the arguments of the 2026-11-26 refit `dc805a9e65a5`, i.e. the 2026-11-02 fit's (new key `affebd7a2442`: the code's versions changed; the fronts at n$_{\rm H}$ = P/T and n$_e$ = x$_e$ n$_{\rm H}$, the charge shares counting the deposits on the state that emits them), drawn on the laptop with LaTeX by `plot_briefing_fits.py`. Their numbers are in {doc}`pahchem-briefing` §B: all five at γ ≈ 1–1.3 × 10⁴ with cations 0.49–0.55, as on 11-26 (PR #41 moved the cation shares by +0.002). The fronts' spectra fit an anion and a cation branch equally well, so the card's n$_e$ chooses (`results/pahchem/df_foreground_2026-11-26/`); the dense-layer scenario (n$_e$ = 60–100, fit `7f9370a188c6`) is in `compare_rebuild_2026-11-26/deposit_attribution/`. The scorecards A1 and E00 come from the fixed verdict table `briefing_benchmarks.csv` (2026-10-19/25), not from the rerun. E10 (Berné+22 step by step) and D08 (the 3.4 µm survey) cannot be regenerated here and stay the old figures. The 11-25/26 set is in `archive_2026-11-29_before_refit/`, the 10-20/26 set in `archive_2026-11-25_before_rebuild/` |
| `results/plots/pahchem/pahchem_*.png`, the gas-coupling checks | 2026-11-29 | current: rerun with the briefing on main aa767db. Against 11-25/26 they agree to the printed precision except: the Orion Bar atomic phase's ⟨Z⟩ +0.01 in every N$_{\rm C}$ bin (E14, E15; PR #41's 40 kK star), the H$_2$ formation's photo-addition ξ +1 % at G$_0$/n(H) = 10, and the WDB06 grains drawn for comparison in the hot-gas and K-shell figures (PR #39's gas-electron secondaries: at 10⁵ K the WDB06 grains of C$_{54}$H$_{18}$'s and C$_{216}$H$_{36}$'s radius go from ⟨Z⟩ 0.47 to 0.23 and 3.37 to 2.50). What moved before is in {doc}`pahchem-gas-coupling` §4 |
| `results/plots/pahchem/cr_impact_*.png` | 2026-11-29 | current (rerun with the briefing, unchanged). The lifetimes are 1.2–2.6× those of 2026-11-01, and the hot-cation 3.3 µm signature has been gone since f35e199 (2026-11-04; {doc}`pahchem-spec`) |
| `results/plots/pahchem/pahchem_hot_gas_*.png` | 2026-11-29 | current: pahchem's curves unchanged; the WDB06 comparison moved by PR #39 (row above). Above 10⁶ K the carbon loss is 1.3–2.5× that of 2026-11-04 ({doc}`pahchem-gas-coupling`, hot gas, "Result") |
| `results/plots/pahchem/pahchem_kshell_auger.png` | 2026-11-29 | current, after the live-state fix (PR #24); rerun with the briefing, pahchem's ⟨Z⟩ unchanged, WDB06's by ≤ 0.03 (PR #39). Barely moved: C150's ⟨Z⟩ at ψ = 10⁶ is 19.49, against 19.55 on 2026-11-03 |
| `results/plots/pahchem/dft_oddparent_2026-11-25/`, `odd_parent_thresholds/` | 2026-11-25/26 | current: the odd-parent law, its three-size test (`odd_parent_overnight.png`), and its effect on the chemistry |
| `results/plots/pahchem/` reproductions (`demyk2026_reproduction`, `sidegroups_34um*`, `sizelaw_33um`, `saykally_pyrene`, ...) | 2026-10-19/21 | each paper's own inputs; not rerun since |
| the PAHrt study (`results/pahrt_study/`, made on `feature/pahrt`) | 2026-11-24 | the record of the frozen `feature/pahrt`; predates the audit's fixes of 2026-11-25 |

The briefing set was rebuilt on 2026-11-25/26 (steps 1–2b on megatron, 16 workers, ~3 h) and again on 2026-11-29
(12 workers, 3.2 h, and the fit 1.1 h: every cache was cold after PR #41's version bumps). The numbers that moved
are corrected where the pages quote them: {doc}`pahchem-gas-coupling` §4 and its hot-gas "Result", the cosmic-ray
section of {doc}`pahchem-spec`, and {doc}`pahchem-briefing`'s §B and C12/C13. The briefing page's text is otherwise still the
10-20/26 snapshot.
