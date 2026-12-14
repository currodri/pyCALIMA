(pah-photophysics-open-questions)=
# Open questions and missing data

The choices still open, and the data that would settle them. Each topic page
gives the details.

## Decisions still open

- **IR band shapes and positions.** The `legacy` convention puts the 11.2 µm
  band at 11.39 µm. The sourced conventions change the 11.0/11.2 ratio by
  about 2×, so band-ratio tests of the charge depend on the convention.
  ({doc}`emission`)
- **UV band positions.** The neutrals' bands are shifted up by 0.4 eV, a calibration on seven measured bands
  in pyrene, ovalene and HBC (mean $-0.03$ eV, rms 0.18 eV); the ions are not shifted. A per-molecule shift
  from hybrid-functional spectra did not reproduce the measurements, so the choice between this and TD-LDA's
  own positions rests on three molecules. ({doc}`absorption`)
- **Electron-impact ionisation (dz = +1).** Either adopt the binary-encounter
  Bethe (BEB) cross section, or scale the Li & Draine dipole strength.
  ({doc}`energetic-particles`)
- **EUV yields of multiply charged ions.** The default is a unit yield above max(20 eV, threshold) for every
  charge. No yield of a PAH dication or higher ion is measured, and the cations' 0.8 to 0.98 at 18 to 20 eV
  (Zhen et al. 2016, Wenzel et al. 2020) are branching ratios, so upper bounds. Continuing each law to its own end
  is the opt-in `yield_euv="continued"`. It stays an opt-in because Wenzel et al.'s plateau is measured to 20 eV
  only and, held flat into the X-rays, leaves 1 to 15 % of the X-ray absorptions of cations of 32 to 49 carbons
  without ionising, and because for some molecules the highest state's ramp then starts below 13.6 eV. The two
  rules differ in the ionisation rate of the highest charges by factors of 0.2 to 0.4 in a hot-star field and 0.6 to
  0.75 in a power law, and in the mean charge by 1 to 2 in the most extreme EUV case. What would settle it is
  a yield measurement on a trapped dication (a Wenzel-type experiment on PAH$^{2+}$) and a physical argument for the
  high-energy limit of the cation yield. ({doc}`photoionisation`)
- **Recurrent fluorescence in the population.** It is off by default, because population molecules have no
  Malloci et al. (2007) levels, and the TD-DFT library levels fail the check that would let them stand in:
  for C$_{24}$H$_{12}^+$ the rate is outside a factor 2 of Malloci's, and it steps by up to a factor 7 between
  neighbouring sizes. What would settle it is measured cation bands and strengths below 1.1 eV for 24 to 54
  carbon atoms, TD-DFT of coronene$^+$ at its Jahn-Teller geometry, and a level rule that is smooth in size.
  ({doc}`molecules-cascade`, {doc}`absorption`)
- **PAHdb v4.00 frequency scale factors.** The data carry 0.9794 / 0.9691 / 0.9597 (Bauschlicher et al. 2018),
  while Ricca et al. (2025, section 2.1) print 0.964 / 0.979 / 0.975. The frequencies are used as written, so
  the band positions follow the data. ({doc}`molecules-cascade`)
- **Hot gas.** It is off by default. The per-bin sputtering tables computed
  through pahchem are not built yet. ({doc}`energetic-particles`)

## Physics resting on extrapolations

- **Electron capture and attachment** are measured only for small molecules:
  C₁₆–C₅₄ for cations and C₂₄–C₆₀ for attachment. They are extrapolated beyond
  those sizes. ({doc}`charge-balance`)
- **Absorption below 1 eV.** The low-lying bands of ions are TD-LDA's, and no measurement constrains them below
  about 0.5 eV. They carry up to 9.5 % of the energy the ions absorb in the Draine field with old stars, and up
  to 19 % of the photodetachment of coronene$^-$. Near-infrared strengths of large cations and anions, and
  anion photodetachment near threshold, are needed. ({doc}`absorption`)
- **Size interpolation of the cross section in cool fields.** The size rule is within 4 % in far-UV fields but
  up to 15 to 18 % where light below 5 eV counts, and up to a factor 4 for neutrals in a 3000 K blackbody,
  because it mixes two absorption edges. Interpolating at fixed energy over the gap, or more library sizes,
  would reduce it. ({doc}`absorption`)
- **Our coronene$^+$ calculation** uses the neutral's symmetric geometry (no Jahn-Teller distortion), and its
  0.6 eV band is about 27 times weaker than Malloci et al.'s, which may partly be their window's floor.
  ({doc}`absorption`)
- **Charges above the computed ones** take the IR and UV of the highest computed state, and their thresholds
  continue on the DFT step law with the shift of the third step. That step is measured on four values only (and
  unidentified isomers), measured minus the model's IP$(+2\to+3)$ has a median of $+0.35$ eV and a range of $-0.6$ to
  $+0.5$ eV, and the measured third step exceeds the second by 0.2 to 0.6 eV where DFT gives nearly equal steps. More
  dication-to-trication (and higher) appearance energies with identified isomers, and a hybrid-functional
  $\Delta$SCF of dication to trication with diffuse functions, would settle it. ({doc}`photoionisation`)
- **The photoelectron share below 13.6 eV** is 0.46, coronene's, the only measurement in the library's size range. The
  nine molecules of C$_{13}$ to C$_{20}$ (Hrodmarsson et al. 2025) give 0.86 falling to 0.48 between 0.5 and 6 eV
  of excess energy, with no size trend there, and their authors warn that extrapolating to larger PAHs is not
  trivial (more electronic states should lower the share). The opt-in `photoelectron_partition="hrodmarsson25"`
  raises the heating below 13.6 eV by up to 1.8 times. Photoelectron spectra of coronene or larger PAHs over a
  wide photon-energy range would settle it. ({doc}`photoionisation`)
- **The shape of the neutral yield at 9 to 13.6 eV.** Jochims et al.'s (1996) ramp rests on six molecules of
  C$_6$ to C$_{18}$, and the extension to 50 carbons or more is the authors' conjecture. It lies below Verstraete
  et al.'s (1990) coronene (0.40 against 0.625 at 11 eV) and below the total ion yield of Hrodmarsson et al. divided by
  a cross section (indicative, since it depends on the cross section's shape). Absolute cross sections and ion
  yields on the same molecules of 24 or more carbons would settle it. ({doc}`photoionisation`)
- **Above 21.9 eV the ion keeps its 21.9 eV hole energy** (about 6 eV), and the electron takes the rest. No PAH
  photoelectron spectrum resolves the partition above 22 eV. He II photoelectron spectra and coincidence
  measurements above 22 eV would test it. ({doc}`photoionisation`)
- **Double photoionisation** (opt-in) is one curve for every size and charge, drawn through measurements that
  disagree: coronene and pentacene (lower limits), C$_{60}$ and C$_{60}^+$, which differ by up to a factor 2 at
  large excess energy. Nothing is measured above $+1$, and pyrene shows a resonance that one curve cannot
  hold. Double-to-single ratios for PAH cations and for larger PAHs are needed. ({doc}`photoionisation`)
- **Anion photodetachment near threshold.** The prompt part is the Weingartner & Draine (2001) cross section, fitted
  roughly to C$_6$F$_6^-$, and no absolute photodetachment cross section of a PAH anion is measured. Near
  threshold, detachment is dominated by resonances (tetracene$^-$). In the Draine field with old stars
  about 9 % of the photodetachment of C$_{24}$H$_{12}^-$ comes from photons below 1 eV, about half of it prompt,
  and the WD01 floor on the absorption adds 2.2 % to the rate (nothing from C$_{54}^-$ up). Absolute
  PAH-anion cross sections from threshold to 3 eV, and near-infrared strengths of large anions, would settle
  it. ({doc}`photoionisation`)
- **Carbon 1s Auger decay** takes its mean excitation of 17.3 eV from benzene, since no PAH Auger spectrum exists,
  and its double-Auger share of 9 % lies in the lower half of 7 to 12 % (a fit through the measured hydrocarbons
  gives 11 to 12 % for aromatic carbon). ({doc}`photoionisation`)
- **Bare skeletons** take their IR cooling from a size law, and their fission
  barriers are fitted to PAHs no larger than C₂₄. ({doc}`destruction`)
- **Cosmic rays.** The secondary electrons are not included, and the
  cosmic-ray-induced UV is Heays et al. (2017)'s. ({doc}`energetic-particles`)
- **Super-hydrogenation.** Four extra H is the cap, and it binds in shielded
  and dense gas. ({doc}`hydrogenation`)
- **Recurrent fluorescence** is below the storage-ring rates in every model: about 0.5 times for tetracene$^+$
  and 0.2 times for anthracene$^+$ with the Malloci et al. (2007) levels, because equilibrium-geometry oscillator
  strengths are a lower bound. No RF is measured for neutrals or anions. ({doc}`molecules-cascade`)
- **Anharmonicity** is not in the density of states or the rates. The harmonic cascade is within a factor 2 of
  measured IR cooling, and the effect on $\rho(E)$ at 5 to 15 eV is not quantified in the sources.
  ({doc}`molecules-cascade`)
- **C-H stretch intensities** are PAHdb's as released. Matrix-isolation ($-0.29$ dex) and gas-phase ($-0.17$ dex)
  scales are opt-in, calibrated on neutrals only. ({doc}`molecules-cascade`)
- **Dehydrogenated modes** are the parent's, stripped of C-H modes. They miss the bands a dehydrogenated state
  gains, and fail for dications and bare skeletons. ({doc}`molecules-cascade`)
- **Missing carriers:**
  - aliphatic side groups for the 3.4 µm complex;
  - clusters for the 11.25 µm component;
  - species for the blue shift of the CC bands. ({doc}`emission`)

## Data wanted

- Vibrational modes, ionisation potentials and electron affinities along the
  hydrogenation ladder, beyond what our own B3LYP calculations cover.
- Barriers for H and H₂ loss.
- UV cross sections of each charge and hydrogenation state, and gas-phase spectra of compact neutral PAHs of
  54 or more carbon atoms to test the band positions.
- The recombination rates of large cations (none measured above C₁₆).
- EUV ionisation yields of PAH ions above +1, and absolute C 1s ion yields; measured Auger spectra of a PAH.
- The products of dissociative recombination of PAH cations.
- Photoelectron spectra of PAH cations, and photodetachment yields of anions.
