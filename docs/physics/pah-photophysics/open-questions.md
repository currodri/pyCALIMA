(pah-photophysics-open-questions)=
# Open questions and missing data

The choices still open, and the data that would settle them. Each topic page
gives the details.

## Decisions still open

- **IR band shapes and positions.** The `legacy` convention puts the 11.2 µm
  band at 11.39 µm. The sourced conventions change the 11.0/11.2 ratio by
  about 2×, so band-ratio tests of the charge depend on the convention.
  ({doc}`emission`)
- **UV band positions.** The neutrals' bands are shifted by +0.4 eV, an ad hoc
  shift; the ions are not shifted. ({doc}`absorption`)
- **Electron-impact ionisation (dz = +1).** Either adopt the binary-encounter
  Bethe (BEB) cross section, or scale the Li & Draine dipole strength.
  ({doc}`energetic-particles`)
- **EUV yields of multiply charged ions.** The default is a unit yield above
  max(20 eV, IP). ({doc}`photoionisation`)
- **Recurrent fluorescence in the population.** It is off by default, because population molecules have no
  Malloci et al. (2007) levels; the alternative TD-DFT library levels disagree with them by large factors.
  The choice is settled with the absorption cross sections. ({doc}`molecules-cascade`, {doc}`absorption`)
- **PAHdb v4.00 frequency scale factors.** The data carry 0.9794 / 0.9691 / 0.9597 (Bauschlicher et al. 2018),
  while Ricca et al. (2025, section 2.1) print 0.964 / 0.979 / 0.975. The frequencies are used as written, so
  the band positions follow the data. ({doc}`molecules-cascade`)
- **Hot gas.** It is off by default. The per-bin sputtering tables computed
  through pahchem are not built yet. ({doc}`energetic-particles`)

## Physics resting on extrapolations

- **Electron capture and attachment** are measured only for small molecules:
  C₁₆–C₅₄ for cations and C₂₄–C₆₀ for attachment. They are extrapolated beyond
  those sizes. ({doc}`charge-balance`)
- **Charges above the computed ones** take the IR and UV of the highest
  computed state. ({doc}`photoionisation`)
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
- UV cross sections of each charge and hydrogenation state.
- The recombination rates of large cations (none measured above C₁₆).
- EUV ionisation yields of PAH ions above +1, and absolute C 1s ion yields.
- The products of dissociative recombination of PAH cations.
- Photoelectron spectra of PAH cations, and photodetachment yields of anions.
