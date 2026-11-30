# PAHchem: briefing figures (2026-10-20)

```{important}
A dated snapshot: the text is of 2026-10-20 to 2026-10-26. The figures were rebuilt on 2026-11-25/26 from main 839612d, and the 10-26 set is archived; they were rebuilt again on 2026-11-29 from main aa767db, with B1–B7 refitted (§B); {doc}`pahchem-status` §8 says which are current and where the numbers that moved are corrected (C12 and C13 here). The current state is in {doc}`pahchem-status`.
```

```{note}
Updated after the code audit of 2026-10-20 ({doc}`pahchem-audit`):
- **Fixes applied.** Seven bugs were fixed (C1–C7), and the figures and
  numbers below come from the fixed code.
- **The emission cation share changed.** It was counted from photon heating
  only (C6); it is 0.48–0.51, not the 0.57–0.60 of the first version.
- **The other fit results are unchanged** by the fixes: rms, γ, ⟨N$_C$⟩ and
  the band shape.
```

This page goes with the figure set in `<plots dir>/pahchem/briefing/` (run
`calima-paths` to see where the plots dir resolves). It covers five things:
- what pahchem can already reproduce;
- how a model spectrum is computed and fitted to the PDRs4All Orion Bar spectra;
- what those fits imply;
- what is still wrong or unexplained;
- what the PAHs give the gas: charge, ion neutralisation, photoelectric heating and recombination cooling,
  against the published balances (section E, added 2026-10-25).

The figures are in presentation order:
- **A**: overview;
- **B**: spectral fits;
- **C**: reproduced benchmarks;
- **D**: open problems;
- **E**: PAH–gas coupling ({doc}`pahchem-gas-coupling` §4).

Each entry gives the result, then the points to discuss. The full record is
{doc}`pahchem-spec`. The questions for collaborators are in
{doc}`pahchem-data-requests`. The fits of section B are set against the
PDRs4All methods in {doc}`pahchem-pdrs4all-comparison`.

```{admonition} Regenerating the set
`diagnostics/pahchem/make_briefing.sh <PAH_states dir> <West+18 ESI .xlsx>`,
run from the worktree root with `$CALIMA_PAHDB_DIR` set, rebuilds every
figure in pyCALIMA's style (`pycalima.plotting_style`).
- The benchmark runners take ~30 min, and the gas-coupling runs of section E ~2.5 h more (`SKIP_RUNS=1`
  reuses the figures in the plots dir; `BERNE_DIR` adds the Berné+22 step-by-step figure).
- The spectral fits are not refitted: they are read from the cached
  `fit_pdrs4all_spectra.py --fit-shape` result. The numbers on this page are
  from key `392313363fe8` (refitted 2026-10-20 after the audit fixes, 5 eV
  photon grid). `make_briefing.sh` takes the newest cached fit without
  aliphatics, which is now `14f2f8878d10` (2026-10-24, photons from 1 eV;
  {doc}`pahchem-gas-coupling` §4d), unless `FIT_CACHE` names another
  (`FIT_CACHE=results/pahchem_spectral_shape_392313363fe8.pkl` reproduces this
  page). A refit needs the Van De Putte+25
  templates (CDS J/A+A/701/A111, in `results/pahchem/data/vdp25/`) and takes
  ~1 min with numba installed (`--workers`, one template per process).
- Figures superseded before this date are kept in
  `<plots dir>/pahchem/archive_2026-10-08/`.
```

## A. Overview

**A1 — benchmark scorecard.** These are all 151 comparisons recorded in
{doc}`pahchem-spec` (131) and {doc}`pahchem-gas-coupling` (20, milestone GC, added 2026-10-25), grouped by
milestone. Verdicts are taken from those pages
(table: `diagnostics/pahchem/briefing_benchmarks.csv`, one row each, with the
metric, cause and spec line).

| Verdict | Count | Meaning |
|---|---|---|
| Reproduced | 72 | within the stated tolerance |
| Partly | 36 | some of it, or within a looser bound |
| Fails or open | 32 | |
| Withdrawn | 11 | |

- **The statistical-mechanics, rate and photophysics layers (M1–M3)** pass
  almost everywhere.
- **The published models (M5)** are where the open items concentrate. Almost
  every one traces back to an input the authors did not publish (section D).
- **The withdrawn items (M7)** are the band-ratio fits of 2026-10-06/07.
  Review finding C1 removed them: observed bands measured over the Chown+24
  spline were compared with raw model bands. The spectral fits of section B
  replace them.

## B. The Orion Bar spectral fits

### B1 — how a model spectrum is built

The four panels follow one molecule (C$_{119}$H$_{29}$, PAHdb UID 3300, the
largest single contributor in DF2) through the chain. These are the steps:

1. **Excitation and cascade, per charge state.**
   - Each state absorbs the stellar field: a 40 000 K Kurucz atmosphere for
     θ¹ Ori C, times the Li & Draine (2001) cross section.
   - Every absorbed photon starts the exact microcanonical IR cascade on that
     state's PAHdb v4.00 modes (`emission.cascade_photons`), folded with the
     state's heating spectrum.
   - Recombination heating is included: each recombination leaves the
     ionisation energy in vibrations.
   - Single-photon heating holds at these G$_0$, so the result is a fixed
     basis at G$_0$ = 1, scaled by G$_0$.
   - Panel 1 shows the IR power per mode for the neutral and the cation. The
     cation puts its power into the 6–9 µm CC modes, the neutral into the
     11.2 µm CH out-of-plane modes.
2. **Band profile.** Each mode becomes a band with a shift and a width per
   mode class (CH stretch, CC, CH out-of-plane, other).
   - The shifts and widths stand for anharmonicity at the emission
     temperature. One set is shared by every molecule and fitted per
     template (`spectral_fit.BandShape`).
   - Gaussians fit better than Lorentzians in all five templates.
   - The DFT CH-stretch intensities are scaled down by the laboratory factor
     $10^{-0.29}$ (matrix-isolation band strengths, 59 species).
3. **Charge balance from the stated local conditions.** The charges are
   computed from conditions that pahchem does not predict: G$_0$, n$_{\rm H}$,
   n$_e$ and T are read from `environments/orion_bar.toml`, each with its source.
   - A chain over charge states balances photoionisation (Jochims+96 yield;
     Wenzel+20 for cations with N$_{\rm C}$ ≥ 32) against electron capture
     (BT94; statistical sticking for neutrals).
   - The IPs are calibrated: the v4.00 IPs and EAs are low against measured
     values, so they are shifted by +0.37 eV (anion), +0.60 eV (neutral) and
     +0.64 eV (cation and dication).
   - The molecule's spectrum is the f-weighted sum of its states (panel 3).
   - Each molecule is also passed through a dehydrogenation chain at the same
     conditions. It is kept only where its intact fraction is ≥ 0.5 (the
     numbers on this page; since 2026-10-25 N$_{\rm H0}$−1 … −3 emit as well
     and the filter is on their joint share, which changes these fits by
     ≤ 2 %: {doc}`pahchem-spec`, "Dehydrogenated states emit").
4. **Fit.** One non-negative least squares over the whole library: 1424
   PAHdb v4.00 molecules, N$_{\rm C}$ = 22–268.
   - Only the abundances are fitted.
   - The continuum is fitted at the same time: positive cubic B-splines with
     knots 1.5 µm apart, set separately in each segment.
   - Fitted range: 3.1–3.65 µm (NIRSpec) and 5–15 µm (MRS), on a uniform
     2.5 cm$^{-1}$ grid, so every cm$^{-1}$ weighs the same.
   - Gas lines are removed with running medians and masked. The Chown+24
     artefacts (12.2, 13.7–13.95, 14.3 µm) are masked.
   - This is repeated over a 4 × 3 × 4 grid of each template's stated G$_0$,
     n$_{\rm H}$ and n$_e$ (or x$_e$) ranges. The band shape is refitted at
     the best cell and the scan repeated.

The point of this design is that the observed spectrum and every model go
through the same continuum rule. Band ratios over an observer's spline could
not do that (finding C1).

### B2–B6 — the five templates

Each figure has three parts:
- **Spectrum.** The observed spectrum (black, gas lines removed), the fitted
  continuum (grey) and the PAH emission stacked by the charge of the state that
  emits it: anions, neutrals, cations, dications and higher. Each class includes
  its share of the deposits the bases do not hold (in the fit since
  2026-11-03): mostly the product-state ionisation heat (a photodetached anion's
  E − EA − ⟨E$_k$⟩ is emitted by the neutral, a photoionised neutral's by the
  cation), with captures at their actual rate and the C 1s Auger excitation.
  The thin dark line is the model total.
- **Residual**, in per cent of the segment's mean intensity.
- **Header:** the best cell of the stated conditions and the fitted band
  shape.

The refit of 2026-11-29 on main aa767db (key `affebd7a2442`, with the arguments of the 2026-11-26 refit
`dc805a9e65a5`, i.e. the 11-02 fit's; the fronts' n$_{\rm H}$ from the pressure across the front, n$_{\rm H}$ = P/T,
and n$_e$ = x$_e$ n$_{\rm H}$, as the Atomic PDR; the charge shares count the deposits on the state that emits them):

| | H II | Atomic | DF1 | DF2 | DF3 |
|---|---|---|---|---|---|
| rms residual (% of mean I$_\nu$) | 4.6 | 9.5 | 8.8 | 6.2 | 5.5 |
| best γ = G$_0$T$^{1/2}$/n$_e$ | 1.1e4 | 1.1e4 | 1.3e4 | 1.2e4 | 1.3e4 |
| cation share of the PAH emission (Z ≥ +1) | 0.49 | 0.51 | 0.55 | 0.52 | 0.54 |
| of which dications and higher | 0.07 | 0.08 | 0.09 | 0.08 | 0.09 |
| anion share | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| deposits' share (in the classes above) | 0.11 | 0.11 | 0.11 | 0.11 | 0.10 |
| ⟨N$_{\rm C}$⟩, carbon-weighted | 82 | 85 | 85 | 86 | 83 |
| continuum / (continuum + PAH), 5–15 µm | 0.70 | 0.37 | 0.41 | 0.53 | 0.61 |
| molecules with w > 0 | 85 | 89 | 91 | 65 | 59 |
| CH stretch shift / FWHM (cm$^{-1}$) | −29 / 42 | −29 / 36 | −29 / 33 | −29 / 30 | −29 / 31 |
| CC shift, CH oop shift, other FWHM (cm$^{-1}$) | +17, +1, 6 | +18, +1, 6 | +18, 0, 7 | +20, +4, 10 | +19, +3, 11 |

**What moved since the refit of 2026-11-26** (`dc805a9e65a5`): almost nothing. The same best cells in all five
templates; the cation shares +0.002 (0.489 → 0.491, 0.512 → 0.515, 0.550 → 0.551, 0.522 → 0.524, 0.540 → 0.542), the
dications +0.001 (Atomic 0.074 → 0.075, which rounds to 0.08), the deposits' share +0.0003; the rms by ≤ 5 × 10⁻⁵
(DF3 5.449 → 5.454 %, which rounds to 5.5); the band shape by ≤ 0.2 cm$^{-1}$; ⟨N$_{\rm C}$⟩ by ≤ 0.13; 1–2 molecules
fewer with w > 0 in H II, the Atomic PDR and DF1. The cause is pahchem PR #41: the fits' 40 000 K Kurucz star now
reaches its 13.6 eV cut (a node there; before, it stopped at the table's 13.55 eV) and its photons are counted once at
the band edges, so the bases' absorbed power and photoionisation at 40 kK rise by a few 0.1 % ({doc}`pahchem-status`
§2: ⟨Z⟩ +0.005 and heating +0.5 % for a 40 kK star), and the H II and Atomic PDR cells' G$_0$ (given in the card as
F$_\nu$ at 1030 Å) move by +0.1 %. PRs #40 and #42 change the opt-in joint chain only; the fits use the
charge-averaged chain.

The deposits are mostly the product-state ionisation heat (a photoionised neutral's E − IP − ⟨E$_k$⟩ emitted by
the cation; a photodetached anion's by the neutral), with captures at their actual rate and the C 1s Auger
excitation. Until 2026-11-26 the figures stacked them as a separate layer labelled "captures, Auger" and the
charge shares left them out.

**The fronts' density** (diagnostic: `results/pahchem/df_foreground_2026-11-26/`, figure
`results/plots/pahchem/df_foreground_2026-11-26/df_scans.png`):
- **The card sets the fronts' charge, not the spectra.** Each front's spectrum fits an anion branch (γ ≈ 3 × 10²)
  and a cation branch (γ ≈ 1–1.5 × 10⁴) to within 2–6 % in rms (n$_e$ opened to 1–100 cm$^{-3}$ as a
  diagnostic), and an Atomic-template foreground at a free amplitude does not decide between them.
- **Three cards so far.** To 2026-10-26 the fronts took n$_{\rm H}$ from the isochoric Meudon H$_2$ fits (1–3.5 ×
  10⁴; n$_e$ 1.4–5.6): γ ≈ 10⁴. From 2026-10-26 they took the carbon recombination lines' n$_e$ = 60–100
  cm$^{-3}$ (Cuadrado+19) with n$_{\rm H}$ = 4 × 10⁵ – 10⁶: the anion branch at the low-γ edge. Since
  2026-11-26 they take n$_{\rm H}$ = P/T for P = 3 × 10⁷ – 2 × 10⁸ K cm$^{-3}$ (HD, Zannese+ PDRs4All XVII, to the
  compressed gas behind the H/H$_2$ transition, Zannese+26 and Goicoechea+16), so n$_{\rm H}$ = 4 × 10⁴ – 3 × 10⁵
  and n$_e$ = 5.6–48 cm$^{-3}$.
- **Why the pressure range.** The recombination lines trace the denser C$^+$/C/CO layer (Cuadrado+19's own words),
  and no paper reconciles them with the H$_2$-based densities; the literature's picture is a pressure gradient from
  ~(3–9) × 10⁷ in the H$_2$- and HD-emitting gas to ~2 × 10⁸ in the compressed gas. The PAH bands are UV-pumped and
  weight the illuminated gas. The rule is the Atomic PDR's.
- **The result.** The fronts' best γ is 1.2–1.3 × 10⁴, inside their scans (5.4 × 10² – 2.4 × 10⁴), with G$_0$ ≈
  3 × 10³ inside its range and n$_e$ ≈ 6 cm$^{-3}$ at the low end of its (the HD pressure). The cation branch fits
  DF2 and DF3 better than the anion branch did (rms 6.2 vs 6.3 %, 5.5 vs 5.7 %) and DF1 slightly worse (8.8 vs
  8.6 %). PDRs4All's own PAH ionisation analysis (Maragkoudakis+, PDRs4All XVIII, arXiv:2601.23282) finds the
  cation-to-neutral ratio only ~1.5× lower at the fronts than in the Atomic PDR, as here.
- **The dense-layer scenario** (the card's `n_e_crrl`, fit `7f9370a188c6`): γ = 2.6–3.3 × 10² at the edge,
  neutrals 0.62–0.66, anions 0.24–0.28, cations 0.10, deposits 0.30 (mostly photodetachment heat on the
  neutrals); rms 8.6, 6.3, 5.7 %. Its figures are in `compare_rebuild_2026-11-26/deposit_attribution/`.

What to look at:
- **In H II and the Atomic PDR the 6.2, 7.7, 8.6 and 11.2 µm bands are carried
  by cations and neutrals.** The 7.7 µm complex is mostly cations; 11.2 µm is
  mostly neutrals. The fronts look the same: cations 0.52–0.55, anions 0.01.
- **The 3.4 µm complex is not in the model.** It is the large positive
  residual at 3.40–3.6 µm in every template. The PAHdb aliphatic species
  cannot produce the observed 3.4/3.29 (section D, D08). A separate 3.1–3.65
  µm fit with CH$_2$ and CH$_3$ side groups on this population does
  ({doc}`pahchem-spec`, "Aliphatic side groups on the fitted population").
- **The 3.25 µm shoulder** of the 3.29 band is over-predicted (negative
  residual).
- **The Atomic PDR 8.6 µm band** is under-predicted. This is the worst fit
  (10 %).
- **The residuals at 5–6 µm** are larger, but the intensity there is low.

### B7 — what the fits imply

The panels show, per template:
- the rms;
- γ: the scanned range (grey), the allowed cells (blue) and the best cell;
- the cation share of the emitted PAH power;
- ⟨N$_{\rm C}$⟩;
- the continuum share;
- the number of molecules in the fit.

Results:
- **One band shape and one physics fit all five templates** to 5–10 %.
- **The best γ is 1.1–1.3 × 10⁴ in all five.** In H II and the Atomic PDR it is at the low edge of their scans (≈
  10⁴ to 2.6–2.8 × 10⁵); at the fronts it is inside theirs (5.4 × 10² – 2.4 × 10⁴). The Δχ² < 9 cells are two to
  four cells.
- **Cations carry 0.49–0.55 of the emission in every template**, anions 0.01. ⟨N$_{\rm C}$⟩ ≈ 82–86 in every
  template. The share counts all the emitted power: photon
  heating, recombination heating and the deposits, each on the state that emits it. In the 10-20 fit, counted
  from photon heating alone, it was 0.57–0.60, because recombination heats neutrals much more than cations (audit
  fix C6).

Caveats to raise:
- **The PDR templates' best cells sit at the low-γ edge of their stated conditions**: G$_0$ at the low end (1.8 ×
  10⁴) and n$_e$ near the high end (42–48 cm$^{-3}$). So those fits want less ionisation than the stated
  conditions allow. At the fronts γ and G$_0$ are inside their ranges, n$_e$ at its low end.
- **Δχ² < 9 is an approximate scale.** It uses s² = sse$_{\min}$/(n − p),
  with no calibrated uncertainties (step 3 of the review). So the allowed
  ranges are indicative only.
- **The continuum is fitted, not measured.** Its share (0.4–0.7) is degenerate
  with the band wings. The knot spacing is the recipe systematic.
- **The CC shift of +17 to +20 cm$^{-1}$ is a blue shift.** It cannot be
  thermal (Mai+25 MLMD laws give red shifts), so it points at the carriers:
  cations or N substitution. The CH and out-of-plane shifts are consistent
  with the MLMD temperature laws.
- **These fits do not test the charge physics by themselves.** Over the stated
  conditions the model's charge-sensitive ratios already span all the
  observed values. The test is that the γ the fit picks agrees with the
  stated conditions.

## C. Reproduced benchmarks

Each figure overlays pahchem on the published curve. The thick translucent
curve is the paper's, the dashed line or marker is pahchem's, computed from
the paper's own stated inputs.

- **C01 — West+18 iPEPICO RRKM** (7 reactions of PAH cations). This is a code
  check: with their B3LYP frequencies, transition states and Table 1 E$_0$,
  `rates.rrkm` gives their k(E) to a median 0.0002–0.01 dex.
- **C02 — Montillaud+13 Fig. 3** (coronene k(E) with their A and E$_0$).
  - The match is to −0.04…+0.02 dex ({doc}`pahchem-audit`, section 2).
  - They used Malloci modes, we use PAHdb neutral modes.
- **C03 — Andrews+16 Fig. 5** (H and H$_2$ loss and k$_{\rm IR}$ for
  C$_{24}$H$_{12}$, C$_{54}$H$_{18}$, C$_{96}$H$_{24}$).
  - C$_{24}$ and C$_{54}$ are within a median 0.05–0.17 dex.
  - C$_{96}$ sits ~0.4 dex high, a strict xfail with no explanation yet.
  - k$_{\rm IR}$ is within 0.26 dex.
- **C04 — Andrews+16 Table B is their sink-free eq. 7.**
  - Table B and Fig. 6 count events per absorbed photon. They are not
    per-molecule rates; the network uses r$_{\rm abs}$P ≤ r$_{\rm abs}$.
  - This is why every earlier reproduction failed.
  - Emulating eq. 7 gives Table B to ~0.5 dex, but only if ionising photons
    heat as well.
- **C05 — Allain+96 II Fig. 10** (hydrogenation against size, Orion Bar and
  NGC 7027).
  - Within 1.6 and 3.4 points from 24 C up.
  - The 10–16 C Orion Bar PAHs are 10–19 points too dehydrogenated (strict
    xfail).
- **C06 — Le Page+01 Fig. 10** (H-loss photodissociation rate of six classes
  against size). Within 0.21 dex for 6–150 C.
- **C07 — Murga+22 charge along the Orion Bar** against their Figshare f(a, Z).
  - The modal charge agrees in 92–100 % of the points.
  - It reproduces only with an inferred configuration: s$_e$ = 1, MMP83
    field, no ions.
  - The H II region needs an EUV component (Kurucz 40 kK × 4, our inference).
- **C08 — exact cascade against the AmesPAHdb thermal cascade.**
  - All bands but 3.3 µm agree to 1 % at 4–12 eV.
  - The 3.3 µm difference is expected physics: the thermal approximation
    over-predicts it at low energy.
- **C09 — Maragkoudakis+20 Fig. 2**, molecule by molecule (120 neutrals, 116
  cations, 35 anions).
  - The median log(ours/paper) is +0.001.
  - This needs the suite's own cross section.
- **C10 — recurrent fluorescence against Borja+26** (naphthalene⁺,
  anthracene⁺, pyrene⁺).
  - The allowed transitions are within 0.18 dex.
  - The forbidden D1 is −0.14 to +0.49 dex off. Their Herzberg–Teller and
    Duschinsky treatment is beyond the band rule used here.
- **C11–C13 — cosmic-ray collisions (primary CRs).** Gates G1 (stopping
  against NIST polystyrene, 1–7 %) and G4 (Micelotta+11: crossover sizes and
  Table 2 lifetimes) pass. The figures show three things:
  - **C11, the energy left per passage:** ~9 eV mean for protons and
    electrons; CNO and Fe-group nuclei reach hundreds of eV.
  - **C12, lifetimes against N(H$_2$):** C$_{54}$H$_{18}$ 47–220 Myr (L) and
    1.9–2.8 Myr (H) unattenuated; 770–1180 Myr (L) at 10$^{22}$ cm$^{-2}$ (rebuild of
    2026-11-25; 17–66, 0.8–1.0 and 300–450 Myr in the 10-20 set).
  - **C13, the CR-excited IR spectrum:** ionised products' 3.3/11.2 is
    ×0.97–1.19 against UV excitation at the same charge. The 10-20 set showed a
    hot-cation signature (×1.65–1.78), which went with f35e199 (2026-11-04;
    {doc}`pahchem-spec`, cosmic rays).
- **C14 — the secondary-electron spectrum per ζ** from CRISpy's Spencer–Fano
  degradation in H$_2$.
  - It passes the CSDA check against NIST ESTAR (0.98–1.00 at 10–30 keV).
  - Its ζ$_{\rm sec}$/ζ$_{\rm prim}$ = 0.75–0.95 matches Ivlev+21's 0.8–1.1.
  - Coulomb losses empty the sub-10 eV electrons for x$_e$ ≳ 10⁻⁵.
  - It is not yet used by the collision code.

## D. Errors and inconsistencies

Most of these are not errors in pahchem. They come from inputs the published
models did not state, and each has a request in {doc}`pahchem-data-requests`.
D01, D02 and D04 should be read as order-of-magnitude benchmarks, not as
tuning targets.

- **D01 — Montillaud+13 Fig. 10** (where C$_{54}$H$_{18}$ is totally
  dehydrogenated, in G$_0$–n$_{\rm H}$).
  - With parent modes for every state, which is their stated model, our
    contours sit +1.0 to +1.5 dex higher in G$_0$.
  - With modes stripped per missing H, they sit +0.3 to +0.8 dex higher
    (+0.28/+0.59/+0.84 at 90/50/10 %). The earlier +0.0 to +0.6 came from the
    old stripping, which removed the most intense C–H modes first (audit fix
    C1).
  - E$_{\rm th}$(C$_{54}$H$_{18}$) is 19.5 eV against their 17 eV. With
    k$_{\rm IR}$ taken as the energy-loss rate (dE/dt)/E and cation modes, it
    matches theirs to 0.25 eV for C$_{24}$, C$_{54}$ and C$_{66}$. That
    definition explains 0.4–0.55 dex of the Fig. 10 gap
    ({doc}`pahchem-audit`, section 2).
  - *Needs:* whether their k$_{\rm IR}$ is the energy e-folding rate, and
    their C$_{54}$ modes (request to Joblin/Montillaud).
- **D02 — Andrews+16 NGC 7023** (Fig. 7, hydrogenation; Fig. 8, charge).
  - We keep C$_{54}$H$_{18}$ ≥ 97 % normally hydrogenated. Their Fig. 7 needs
    a k$_{\rm IR}$ ~10³ smaller in their eq. 8.
  - The charge has the right shape but is shifted 2–3× in γ.
  - *Needs:* the G$_n$ normalisation, the temperature range in eq. 8, their
    s$_e$ values (request to Candian/Tielens).
- **D03 — Murga+20 Fig. 4** (C$_2$H$_2$ produced per molecule).
  - Full destruction (Orion A$_V$ = 0.1, neutrals) is exact.
  - Partial destruction is 1–4 dex high (rms 2.5 dex).
  - With channel competition (dotted) it improves to 1.2 dex rms, but
    Murga+22 contradicts that.
  - The two papers also need opposite readings of SHIVA's p(E).
  - *Needs:* author answers.
- **D04 — Murga+22 model b** (hydrogenation through the Orion Bar),
  **largely resolved** by audit fix C3.
  - 3.3 Å PAHs agree within 0.03.
  - **The fix.** The Figshare chains fix M22's rates: the bin step is
    0.5 N$_{H0}$, Eley–Rideal removes 2 H, and the addition laws differ from
    M20's printed ones. With these rates, PAHs ≥ 6 Å stay normal as in
    Figshare: ⟨X$_H$/X$_{H0}$⟩ within +0.00 to +0.05 in PDR 1, DF and MC.
    With M20's rates as printed they were 60–90 % super-hydrogenated.
  - **What remains:**
    - PDR 2, +0.12 to +0.17 at 6–8.7 Å;
    - 5 Å in DF and MC, 0.18 more dehydrogenated.
  - *Needs:* the authors to confirm the bin step and the 2-H Eley–Rideal
    event, and the PDR 2 super-H loss.
- **D05 — West+18 against Jochims+94 H-loss thresholds.** The two
  laboratories differ by 0.7–1.4 eV at k = 10⁴ s⁻¹. That is a laboratory
  systematic on the H-loss E$_0$, larger than either's quoted error, and it is
  carried as an uncertainty.
- **D06 — gate G2, electron-impact ionisation** (improved, not closed).
  - Reference: our BEB(HF). It reproduces Krishnadas+24's 28.1 and 31.0 Å²
    peaks to 2 %; the Appl. Sci. OVGF values are 12–15 % higher.
  - **Fixed.** The slow-electron denominator was Kim's excitation form,
    T + IP + W, used for ionisation too. Ionising collisions now use Kim's
    ionisation form, T + B + U with U = 2B (audit C5), and σ below N$_C$ = 21
    scales with volume (C4).
  - **Effect.** pahchem/BEB over 15 eV–5 keV is now 0.99–1.41 (anthracene),
    1.10–1.55 (coronene) and 1.39–1.80 (C$_{54}$H$_{18}$), against
    1.28–2.58 before.
  - **What remains** at keV (×1.2–1.4) is the Li & Draine dipole strength,
    which is 1.2–1.5× the TD-DFT cross section at the ionising energies.
  - Energy deposition (G1) is unaffected.
  - *Decision pending:* adopt BEB for the ionisation rate, or scale the
    Li & Draine σ.
- **D07 — sensitivity ranking** (C$_{54}$H$_{18}$, NGC 7023 edge and Orion Bar
  atomic PDR; one input varied at a time).
  - Four inputs each move dehydrogenation by ~1 dex: per-state modes, UV
    cross section, H/H$_2$-loss barriers (lowering them matters more than
    raising them), IR/RF cooling.
  - Charge is set by the cross section and electron capture.
  - This ranking orders the DFT requests (T1.1 per-state modes, T2 barriers).
- **D08 — the 3.4 µm aliphatic complex** (kept in its original style: the
  templates are needed to redraw it).
  - The PAHdb v4.00 aliphatic species give 3.4/3.29 ≈ 0.01–0.02 (library
    median; the best single species, C$_{96}$H$_{28}$, gives 0.64), against
    the observed 0.35–0.51.
  - This is a gap in the library, not a band-profile problem.
  - CH$_2$ and CH$_3$ side groups radiating from the fitted population's own
    cascades give the complex with 2.3–4.5 % aliphatic carbon
    ({doc}`pahchem-spec`, "Aliphatic side groups on the fitted population").
  - *Needs:* aliphatic carrier spectra (Oxford group, Thatte+26).

Other open items without a figure here: the ERE from cation RF has the wrong
trend with U; the end-to-end check of the RAMSES tables (M6) has not been
run; and the WD01 charge cross-check has not been done.

## Points for discussion

1. **Montillaud, Andrews and Murga.** Do we accept order-of-magnitude
   agreement where the inputs are unpublished, and close those three with
   the author questions rather than more modelling?
2. **The Orion Bar fits.**
   - Every best cell is at the low-γ edge of the stated conditions (γ ≈ 10⁴ in the PDR templates, ≈ 3 × 10²
     at the fronts, 2026-11-26). Is that a result, or a sign that the stated G$_0$ (from O I fluorescence for
     the Atomic PDR, assumed for the DFs) is too high for the PAH layer?
   - The fronts' spectra fit an anion branch (γ ≈ 3 × 10²) and a cation branch (γ ≈ 10⁴) to within 2–6 % in rms,
     so the stated n$_e$ chooses. Since 2026-11-26 the card takes the pressure across the front (n$_e$ 5.6–48,
     the cation branch) and keeps the recombination lines' n$_e$ = 60–100 of the C$^+$/C/CO layer as the
     dense-layer scenario (the anion branch). A spatially resolved n$_e$ at the H/H$_2$ front would settle it.
   - Next step: calibrated uncertainties (step 3), then per-pixel fits.
3. **The CC blue shift and the 3.4 µm gap** both point at missing carriers.
   They set the priority of the DFT requests: aliphatic side groups on large
   PAHs, cations, N-substituted species.
4. **Gate G2.** Adopt BEB(HF) for the electron dz = +1 rate, or fix the
   model's dipole strength and denominator?
5. **The secondary electrons.** When should they go into the collision rates,
   given that G2 sets how many of them ionise?
