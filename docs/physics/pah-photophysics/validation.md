(pah-photophysics-validation)=
# Validation

CALIMA's PAH photophysics is checked against laboratory measurements, against published models run in their own configuration, and, for its default settings (`Params()`), against both. This page lists what is checked, how closely CALIMA agrees, and where it does not. Every disagreement below is recorded in the test suite as a strict expected failure (`xfail`), not tuned away, and the open ones are collected in {doc}`open-questions`.

## What validation means here

The checks come in three kinds, and they answer different questions.

- **Laboratory gates** compare a model ingredient with a measurement, or with the calculation that reduces a measurement to a rate. They test the data and the numerical method, not the default model as a whole.
- **Reproductions** run CALIMA in the configuration of one published paper (that paper's field, rates, species list and conventions) and compare with the paper's own result. They test whether CALIMA's machinery can recover a published model when given the same inputs. Each paper's inputs are written down value by value in a *method card*, `src/pycalima/pahchem/method_cards/<paper>.toml`, with the section or table each value comes from and a grade: **A** experiment, **B** benchmarked theory, **C** theory, **D** extrapolation, **E** assumption. A card entry that the paper does not state is marked `unspecified`; those are the places where a reproduction can legitimately differ and where it records what it chose. The cards are read by the reproduction modules (`pycalima.pahchem.allain96`, `andrews16`, `montillaud13`, `lepage01`, `micelotta2011`, `murga2020`, `murga2022`, `maragkoudakis2020`, `demyk2026`, `mackie2018`, listed in {doc}`/api/pahchem`) and checked against the module source by a test, so a card cannot drift from the code.
- **Default-model gates** (G1–G5 and the ionisation-yield shape) run `Params()` with no paper's configuration, against laboratory data or published models. They test what a user gets by default.

Every tolerance follows the source's own stated uncertainty, or, where it states none, the spread of its data or of the competing measurements, and is never tighter. Where a paper gives no error bar (most model papers), the tolerance is set by the ambiguity of the reproduction itself, for instance 0.5 dex on {cite:t}`val-Andrews2016`'s Table B, which is the spread from the card's unresolved choices. A gate is therefore a statement of the form "CALIMA agrees to within what the reference can resolve", and a tolerance is never widened to make a gate pass. A miss outside the tolerance is a strict `xfail`: the suite fails if it ever starts to pass, which is the signal to remove the marker.

## The gates

{numref}`tbl-val-gates` lists one row per paper or gate family, from the gate log of the full suite; {numref}`fig-val-summary` shows every ratio gate with the tolerance it was asserted against. Deviations are in dex, $\log_{10}(\mathrm{model}/\mathrm{target})$.

:::{table} Gates by paper: the quantity compared, the value measured, the asserted tolerance, and the status (pass, or strict `xfail`).
:name: tbl-val-gates

| Source | Quantity | Measured | Tolerance | Status |
|---|---|---|---|---|
| **Laboratory** | | | | |
| {cite:t}`val-West2018` (7 of R1–R25) | RRKM $k(E)$ from their reaction energies and entropies against their rates, $\lvert\Delta\log_{10}k\rvert$ | median 0.002–0.016, max 0.025 | median 0.02, max 0.05 | pass |
| **Reproductions** | | | | |
| {cite:t}`val-Allain1996a` Table 4 | H, H$_2$, C$_2$H$_2$ loss rates of C$_{14}$H$_{10}$, C$_{16}$H$_{10}$, C$_{24}$H$_{12}$ | within 0.09 dex | 0.15 dex | pass |
| {cite:t}`val-Andrews2016` Table B | $k_{\rm H}$, $k_{\rm H_2}$ of C$_{24}$H$_{12}$, C$_{24}$H$_{13}$, C$_{54}$H$_{18}$, C$_{96}$H$_{24}$ | $-0.35$ to $+0.11$ dex | 0.5 dex (0.6 for C$_{96}$) | pass |
| {cite:t}`val-Montillaud2013` Fig. 10 | 50 % dehydrogenation contour of C$_{54}$H$_{18}$ | our contour at $+1.38$ dex in $G_0$ ($f = 1.5\times10^{-20}$ at theirs) | 0.25–0.75 at their $G_0$ | strict `xfail` |
| | the offset itself, as a regression | $f(+1.28) = 0.16$, $f(+1.48) = 0.74$ | crossing at $+1.38\pm0.1$ dex | pass |
| {cite:t}`val-LePage2001` Fig. 9 | C$_{24}$H$_{12}^+$ H-loss rate $k(E)$ | max 0.23 dex | 0.25 dex | pass |
| {cite:t}`val-LePage2003` Fig. 9 | fraction of C$_{24}$ with $N_{\rm H}\le2$; five mid-size and large species | 0.81; five species at 0.26–0.60, within 0–0.05 of the card's reading of the 3-D bars | $>0.8$; 0.05–0.12 | pass |
| {cite:t}`val-Micelotta2011` | electron lifetimes at $T_0$ = 4.5, 7.5, 15 eV; crossover $N_{\rm C}$ at $f = 0.5$, 1 | $\le 4.5$ %; 152 vs 150; 319 vs 280 (14 %) | 6 %; 10 %; 15 % | pass |
| {cite:t}`val-Murga2022` | lowest-bin fraction in four regions | 0.99/0.95, 0.95/0.93, 1.00/1.00, 0.86/0.86 (PDR 1, PDR 2, DF, MC; ours/theirs) | 0.05 | pass |
| {cite:t}`val-Maragkoudakis2020` Fig. 2 | median 11.2/3.3 per charge state | 0.0005–0.0013 dex | 0.003 dex | pass |
| {cite:t}`val-Rigopoulou2021` Fig. 1 | band-peak positions, rms | 0.016 (max 0.049) | 0.025 (max 0.06) | pass |
| {cite:t}`val-Demyk2026` | 6.9/3.3 of 6H-pyrene and methylpyrene | 0.90 vs 1.08; 0.16 vs 0.19 | 20 % | pass |
| **Default model** | | | | |
| G1, {cite:t}`val-Novotny2005`, {cite:t}`val-Biennier2006`, and others | cation electron capture at 300 K, 8 PAHs | 0.74–1.32 of measured for six; benzene 0.16, acenaphthene 2.85 | $2\sigma$ of each measurement | 6 pass, 2 strict `xfail` |
| G2, {cite:t}`val-WeingartnerDraine2001` | $\Delta\langle Z\rangle$, C$_{24}$H$_{12}$ and C$_{54}$H$_{18}$ at $\psi=10^2$–$10^4$ | $-0.44$ to $+0.11$; C$_{54}$H$_{18}$ at $\psi=10^4$: $-0.62$ | $\lvert\Delta\langle Z\rangle\rvert\le0.5$ | 5 pass, 1 strict `xfail` |
| G3, {cite:t}`val-Montillaud2013` | $G_0$ for half-bare C$_{54}$H$_{18}$ | $+3.12$ dex | recorded only | recorded |
| G4, {cite:t}`val-Andrews2016` | $k_{\rm H}$ against their network rate | $-0.90$ to $-1.32$ dex | 1 dex | 1 pass, 5 strict `xfail` |
| G5, {cite:t}`val-Maragkoudakis2020` | 11.2/3.3 at 8 eV, 24 neutrals with $N_{\rm C}\ge50$, against their fitted track | median $+0.03$ dex (range $-0.04$ to $+0.13$) | $\lvert\mathrm{median}\rvert\le0.3$ dex | pass |
| {cite:t}`val-Hrodmarsson2025` | ionisation-yield shape at 9–15 eV | 0.43–0.84 of the measured total ion yield | 25 % (9–10 eV), 15 % (11–15 eV) | 6 strict `xfail` |
| | absolute scale at 17 eV | 24.4–24.9 Mb per C against 22 | 50 % | pass |
:::

::::{figure} ../../_static/pah_photophysics/10-validation/gate_summary.png
:name: fig-val-summary
:width: 100%
:alt: Every ratio gate as log10(model/target) with its asserted tolerance, grouped into laboratory, reproduction and default-model gates; the failures all sit in the default-model group.

Every ratio gate as $\log_{10}(\mathrm{model}/\mathrm{target})$ (points), with the interval it was asserted against (grey bars), for the laboratory gate, the reproductions and the default-model gates. Crosses are strict expected failures. Gates on an absolute or maximum deviation (West+18, Le Page+01) are drawn at $+\lvert\mathrm{dex}\rvert$. The G1 band for fluoranthene reaches below the axis because its $2\sigma$ lower edge is zero. Gates that are not ratios (Montillaud's regression, Murga+22, Le Page+03, Rigopoulou+21, G2, G3) are in the table and in {numref}`fig-val-default`.
::::

The pass/fail pattern is the main result. The laboratory-derived and paper-configuration checks pass, with the exceptions below. The failures are all in the default model, where CALIMA's choices differ from each paper's.

## The reproductions

Each paragraph names the paper, what CALIMA recovers and how closely. The reproductions that do not agree fully say so; the places where a paper does not publish an input are recorded as `unspecified` on its card.

**{cite:t}`val-Allain1996a` (loss rates).** Their Table 4 rates for the loss of H, H$_2$ and C$_2$H$_2$ from C$_{14}$H$_{10}$, C$_{16}$H$_{10}$ and C$_{24}$H$_{12}$ are recovered to 0.09 dex or better in two interstellar fields (card `allain96.toml`, module `pycalima.pahchem.allain96`). Their paper II network is not: a 50-carbon PAH is 1.4 dex below Table 4, because its hydrogen count and infrared rate are not stated; the steady-state destruction time of pyrene and ovalene is 1–2 dex shorter than their Table 5 (CALIMA is more dehydrogenated), and the ionised fraction of 50- and 100-carbon PAHs in the Orion Bar is 9–10 percentage points above their Fig. 7, because CALIMA's photoionisation cross section is higher than theirs. These are strict `xfail`s.

**{cite:t}`val-Andrews2016` (H and H$_2$ loss).** CALIMA's rates reproduce their Table B within 0.35 dex for the three parents (card `andrews16.toml`, module `pycalima.pahchem.andrews16`). The paper has no error bars, and the card's own ambiguities (the infrared-rate weighting, whether ionising photons heat) allow about 0.5 dex.

**{cite:t}`val-Montillaud2013` (dehydrogenation).** This is a partial reproduction. In their configuration CALIMA's C$_{54}$H$_{18}$ becomes half bare at a $G_0$ that is $+1.38$ dex above their Fig. 10 contour (the table gives $f=1.5\times10^{-20}$ at their $G_0$), recorded as a strict `xfail`. The cause is that CALIMA's threshold energy for H loss is 19.5 eV against their 17 eV, so their $k(E)$ is either about ten times faster or their infrared rate is slower; their Monte Carlo infrared rate and mode scaling are not published. The offset is pinned by a regression gate at $+1.38\pm0.1$ dex so that it cannot drift unnoticed (card `montillaud13.toml`).

**{cite:t}`val-LePage2001` and {cite:t}`val-LePage2003`.** The H-loss rate of coronene cations is reproduced to 0.23 dex, and the dehydrogenated and mid-size charge fractions of their Fig. 9 to within the stated bands. Two checks fail as strict `xfail`s: naphthalene cations with the Table 2 activation energy of 4.5 eV give a rate that is too low (a value near 4.2 eV recovers theirs, and the energy they used is not stated), and with CALIMA's own ionisation rate their charge fractions in Fig. 4 are off by up to 0.07 (card `lepage01.toml`, module `pycalima.pahchem.lepage01`).

**{cite:t}`val-Micelotta2011` (cosmic-ray and electron destruction).** Electron lifetimes at the three initial temperatures agree to 4.5 %, the crossover carbon number at $f = 0.5$ is 152 against their 150, and at $f=1$ it is 319 against their 280, which is 14 % and close to its 15 % tolerance (card `micelotta2011.toml`, module `pycalima.pahchem.micelotta2011`). Their text gives these crossovers as approximate, and the tolerances follow that and the factor of about three the paper itself attaches to the lifetimes.

**{cite:t}`val-Murga2020` and {cite:t}`val-Murga2022` (hydrogenation networks).** The full-destruction results of Murga+20's Fig. 4 agree, and so do the small-PAH dehydrogenation fractions of Murga+22 in all four of their regions (cards `murga2020.toml`, `murga2022.toml`, data from their Figshare deposits). Two comparisons do not agree, both strict `xfail`s. The partial-destruction points of Murga+20 are off: CALIMA's acetylene loss per molecule is 1–4 dex above their Fig. 4 where destruction is partial, and a competing-channel variant is better on average but not for small and large PAHs separately; the threshold handling of their Monte Carlo is not published. In Murga+22's PDR 2 region the larger PAHs keep a super-hydrogenated top bin that their output leaves empty, and the files do not show why.

**{cite:t}`val-Maragkoudakis2020` and {cite:t}`val-Rigopoulou2021` (band ratios and spectra).** CALIMA's 11.2/3.3 ratio of their 308 species reproduces their Fig. 2 to a median 0.001 dex per charge state, and PAHdb UID 742 after a 5 and a 12.4 eV photon reproduces the band peaks of their Fig. 1 to 0.016 rms, once the stated inputs are used (modules `pycalima.pahchem.maragkoudakis2020`, `rigopoulou2021`). Both need PAHdb and skip without it. These tests check that CALIMA recovers their calculation, not that the calculation is right; G5 below uses the same ratio against the default model.

**{cite:t}`val-Demyk2026` (hydrogenated and methylated pyrene).** The 6.9/3.3 band ratios are 14–16 % below theirs (0.90 against 1.08 for 6H-pyrene, 0.16 against 0.19 for methylpyrene), inside the 20 % tolerance, which reflects their excitation-dependent mode lists (card `demyk2026.toml`, module `pycalima.pahchem.demyk2026`).

**{cite:t}`val-Mackie2018` (anharmonic cascade).** The CH-stretch cascade spectra of 6H-pyrene are compared with the paper's supplement at 3 and 9 eV, with a regression limit at the present level of agreement (0.13 and 0.15 rms of the peak-normalised spectrum); the paper gives no uncertainty for its spectra, and CALIMA omits their Darling–Dennison polyads and Wang–Landau sampling. The gate needs the supplement and PAHdb v4.00 and skips without them.

## The default-model gates

The reproductions run each paper's configuration, so none of them tests the settings a user gets from `Params()`. The default-model gates do, and the table above shows where they fail. {numref}`fig-val-default` shows four of them.

::::{figure} ../../_static/pah_photophysics/10-validation/default_gates.png
:name: fig-val-default
:width: 100%
:alt: Four panels: mean charge against Weingartner and Draine, dehydrogenation of C54H18 against Montillaud, H-loss rate against Andrews, and the ionisation-yield shape against Hrodmarsson.

The default model against published results. (a) G2: $\langle Z\rangle$ of C$_{24}$H$_{12}$ and C$_{54}$H$_{18}$ against {cite:t}`val-WeingartnerDraine2001` (open symbols, with the $\pm0.5$ band) at three $\psi=G_0\sqrt{T}/n_e$; the points are offset horizontally for clarity. (b) G3: the bare fraction of C$_{54}$H$_{18}$ at {cite:t}`val-Montillaud2013`'s Fig. 10 cell, with their 50 % point (red) and CALIMA's (dashed). (c) G4: $k_{\rm H}$ against the $G_0$ of {cite:t}`val-Andrews2016`'s network (open symbols). (d) The shape of the neutral ionisation cross section, normalised at 17 eV, against the mean and range of the total ion yields of eight PAHs of {cite:t}`val-Hrodmarsson2025`.
::::

**G1, electron capture by cations.** At 300 K CALIMA's default capture rate matches six of eight measured cations within twice the quoted error (anthracene, azulene, pyrene, phenanthrene, fluoranthene, naphthalene). The two misses are both understood. Benzene is 0.16 times its measurement, an extrapolation: the sticking fit is made on PAHs of 10–16 carbons and benzene has six. Acenaphthene is 2.85 times its measurement; that rate is one of the points the sticking fit is made to, and it is the fit's own outlier (a $+3.1\sigma$ residual in the logarithm), because azulene at 10 carbons recombines 2.2 times faster than acenaphthene at 12, which no sticking that rises with size can follow. For the four photo-ion measurements G1 is partly a consistency check of the fit, not an independent test. Not tuned.

**G2, mean charge.** Against the grain charging of {cite:t}`val-WeingartnerDraine2001` in the same gas (100 K), CALIMA's $\langle Z\rangle$ lies within 0.5 for five of six cases. C$_{54}$H$_{18}$ at $\psi=10^4$ misses: CALIMA gives $\langle Z\rangle=0.20$ where they give 0.82 ($\Delta\langle Z\rangle=-0.62$), and C$_{24}$H$_{12}$ at the same $\psi$ is at $-0.44$, so the gap widens with $\psi$ at both sizes. This is a comparison between two models with no stated error, and the band of 0.5 is a statement of how far they are expected to differ.

**G3, dehydrogenation at Montillaud's cell.** With the default settings C$_{54}$H$_{18}$ becomes half bare at a $G_0$ that is $+3.12$ dex above their contour, against $+1.38$ dex when CALIMA runs their configuration. The default value is recorded, not gated. The two offsets point the same way as G4, which is the suspected common cause, a default H-loss rate that is too slow.

**G4, H loss.** The default $k_{\rm H}$ is 1.1–1.3 dex below the network rate of Andrews+16 (the rate at which they absorb photons times the probability that the absorption removes an H atom) in five of six cells (C$_{24}$H$_{12}$ at $G_0=10^2$, $10^3$, $10^4$; C$_{54}$H$_{18}$ at $10^3$, $10^4$), and 0.90 dex below for C$_{54}$H$_{18}$ at $G_0=10^2$, which passes. The target is CALIMA's own emulation of Andrews+16 (`pycalima.pahchem.andrews16`), not their published figures; the Table B polynomial, which the emulation reproduces within the reproduction's tolerance, lies higher still. Not tuned.

**G5, the 11.2/3.3 ratio.** For 24 neutral PAHs with at least 50 carbons after one 8 eV photon, with the default band convention (`sourced_tdep`), CALIMA's 11.2/3.3 lies a median of $+0.03$ dex from the track {cite:t}`val-Maragkoudakis2020` fit to their own model (range $-0.04$ to $+0.13$). This passes against a 0.3 dex tolerance. It tests a band ratio on given inputs, not a fit, and is the one default-model gate on emission.

**The ionisation-yield shape.** The default photoionisation cross section of neutral PAHs (the absorption cross section times the yield law of {cite:t}`val-Jochims1996`) is normalised at 17 eV. Against the total ion yields {cite:t}`val-Hrodmarsson2025` measured for eight PAHs of 13–20 carbons, which are proportional to the cross section, CALIMA is 0.43–0.84 of the data between 9 and 15 eV (0.48, 0.43, 0.61, 0.51, 0.64 and 0.84 at 9, 10, 11, 12, 13.6 and 15 eV), where the data spread is $\pm15$–26 %. The data rise linearly from 10 to 17 eV and the model is lower and steeper. Either the yield ramp or the absorption-cross-section shape at 9–15 eV is responsible, and deciding which needs a literature comparison rather than a fit. The absolute value at 17 eV is 24.4–24.9 Mb per carbon, consistent with the 22 Mb the paper imposes.

These are recorded as strict expected failures in `tests/test_pahchem_default_gates.py` and `tests/test_pahchem_hrodmarsson2025.py`, not tuned, and are tracked in {doc}`open-questions` (see in particular the entries on the neutral yield shape at 9–13.6 eV, on cation recombination beyond 16 carbons and on the dehydrogenation transition).

## What is not gated

The following comparisons exist only as check scripts under `diagnostics/pahchem/`, or not at all. Their results are recorded in the scripts' output, not asserted by the test suite.

- **Checked by a script only:** the Andrews+16 NGC 7023 hydrogenation (Fig. 7; CALIMA's C$_{54}$H$_{18}$ stays at least 97 % normally hydrogenated against their partial dehydrogenation) and charge fractions (Fig. 8); the Murga+22 second-to-first step ratio (1.257 against 1.250); West+18 reaction energies against the {cite:t}`val-Jochims1994` appearance energies; the WD01 charge-balance ingredients, block by block; charge-sensitive band ratios and the 7.7, 12.7 and 3.3 $\mu$m bands against the PDRs4All Orion Bar spectra, and the Khan+25 solo/duo/trio structure of the 11.2 $\mu$m band; matrix-isolation band strengths of 59 species against the PAHdb DFT intensities (carbon–carbon modes 1.2–1.3 times, the CH stretch about twice too strong); the aliphatic 3.4 $\mu$m band templates and the Demyk+26 laws applied to a population; the extended red emission efficiency; the cosmic-ray secondary-electron spectrum against ESTAR; the photoelectric heating efficiency against Bakes and Tielens and against {cite:t}`val-Berne2022`; $\mathrm{C^+}$ neutralisation, C I/C II and $x_e$ in the diffuse medium against Wolfire+08, WD01b and Lepp+88; recombination against Thi+20; $\mathrm{H_2}$ formation on PAHs against Andrews+16, Castellanos+18 and Habart+04; and the dense-cloud charge balance.
- **Checked by nothing:** a comparison of recurrent-fluorescence cooling with the Martin+13, Bernard+23 and Subramani+25 storage-ring measurements; autodetachment lifetimes against Khatymov+11 (the nearest check is pentacene against Iida+21); binned diagnostics of Maragkoudakis+20 and Rigopoulou+21 (Figs. 5–11) and the window-based ratios of the latter's Fig. 8.

Some of these scripts, notably the hydrogenation, 3.4 $\mu$m and ERE ones, show disagreements of an order of magnitude or more with the observations; they are described on the topic pages and in {doc}`open-questions`, not here.

## Running the gates and building the table

Every gate records the value it measured as well as asserting its tolerance, so a failing gate is logged too. Set `CALIMA_GATE_LOG` to a file, run the suite, and build the table from the log and the run's junit file:

```bash
CALIMA_GATE_LOG=gates.jsonl pytest --junitxml=junit.xml
python diagnostics/pahchem/build_gate_table.py gates.jsonl --junit junit.xml --sha $(git rev-parse --short HEAD)
```

This writes `gates_<sha>.csv` with one row per gate (source, target, quantity, tolerance, the source's own uncertainty, the measured value, status). A suite split into buckets passes all its logs and junit files at once, and a rerun's record replaces an earlier one. The default-model gates G2–G4 are marked `slow` (`pytest -m slow` runs only the slow ones, `-m 'not slow'` skips them); they build the default bases of two molecules, which is fast (tens of seconds) on the shared basis cache and slow (about an hour) on a cold one. They need that cache and PAHdb v4.00 and skip without them, and the PAHdb-based reproductions, the Hrodmarsson+25 shape test (the Zenodo deposit), the Mackie+18 and the Demyk+26 gates skip likewise, so a clean checkout runs the rest.

The figures on this page do not run any gate: `diagnostics/pahchem/docs_figures/10_validation.py` reads a committed copy of the gate table, `docs/_static/pah_photophysics/10-validation/gates.csv` (refreshed with its `--rebuild` option from a new `gates_<sha>.csv`).

## References

```{bibliography}
:filter: docname in docnames
:style: plain
:keyprefix: val-
:labelprefix: val-
```
