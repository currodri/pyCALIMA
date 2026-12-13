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
