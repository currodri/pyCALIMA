(pah-photophysics-open-questions)=
# Open questions and missing data

The choices still open, and the data that would settle them. Each topic page
gives the details.

## Decisions still open

- **IR band shapes and positions.** The default `sourced_tdep` convention puts the
  Orion Bar atomic PDR's 11.2 µm peak at 11.218 µm (observed 11.207 µm); the former
  default, `legacy`, put it at 11.39 µm. The conventions change the 11.0/11.2 ratio by
  about 2×, so band-ratio tests of the charge depend on the convention, and every
  convention gives 11.0/11.2 4 to 15 times the observed ratio. ({doc}`emission`)
- **The 3.3 µm deficit.** With the PAHdb intensities as released (`stretch_scale = 1`),
  the model's 3.3/(11.0+11.2) is 0.70 of the Orion Bar's (0.56 to 0.80 across the band
  conventions); the gas-phase and matrix stretch scales make it weaker still. Gas-phase
  stretch and out-of-plane intensities at PAHdb v4.00's level of theory would test it.
  ({doc}`molecules-cascade`)
- **UV band positions.** The neutrals' bands are shifted up by 0.4 eV, a calibration on seven measured bands
  in pyrene, ovalene and HBC (mean $-0.03$ eV, rms 0.18 eV); the ions are not shifted. A per-molecule shift
  from hybrid-functional spectra did not reproduce the measurements, so the choice between this and TD-LDA's
  own positions rests on three molecules. ({doc}`absorption`)
- **Electron-impact ionisation.** The default is the dipole (Bethe) model; `electron_ionisation = "beb_hf"`
  (binary-encounter Bethe on Hartree-Fock orbitals) is the opt-in alternative. The two differ by 1.16 to 1.54 only
  for $N_{\rm C} \gtrsim 24$, where no data exist: no absolute cross section of naphthalene or any larger PAH has
  been measured. The only planar aromatics measured are benzene, toluene and indene (Bull, Lee & Vallance 2014,
  to 285 eV, ±4 %; peaks 15.05, 18.13 and 22.69 Å$^2$). Against them both models give 0.73 to 0.88 of the
  measurement at 100 to 285 eV, inside the 25 % check, but both are extrapolated below their library and fit range
  there and coincide, so the test does not separate them. C$_{60}$ has about 0.64 Å$^2$ per carbon atom at 100 eV
  (Foltin et al. 1998), against about 2.5 for the small aromatics; both models and every additivity-type theory
  overshoot it 2 to 3 times, and no quantitative explanation is published. The default stays the dipole model.
  What would settle it is an absolute cross section of naphthalene or a larger PAH. ({doc}`energetic-particles`)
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
- **Routing of large energy deposits (cosmic rays and hot gas).** The default, `passage_multifragmentation =
  "grid_top"`, destroys a molecule only for deposits above 320 eV or past 15 charges, and each such passage
  destroys it once with all its carbon. Below that, one deposit is one cascade and one loss, so the default
  underestimates destruction above about 50 eV (a 300 eV coronene loses one H$_2$ in it). The opt-in `"hybrid"`
  (the molecule's own channels, then multifragmentation) is not validated. Its C$_2$H$_2$ route decides the result at 20
  to 60 eV, and no C$_2$H$_2$ setting reproduces the coronene$^{2+}$ band at both 20 and 40 eV. A DFT study of
  the C$_2$H$_2$ route of coronene cations is running. What would settle it is that result, and measured
  carbon-loss yields of PAH ions above about 50 eV. ({doc}`energetic-particles`)
- **Hot gas.** It is opt-in. In ionised gas at $3\times10^4$ to $10^5$ K the population strips PAHs of their
  hydrogen, and the bare skeleton then loses carbon (C$_3$ loss below $N_{\rm C}$ = 66, folding above), which gives
  C$_{54}$H$_{18}$ about 600 times Micelotta et al.'s (2010b) carbon loss at $3\times10^4$ K. The excess is
  collisional, not photonic. Which collision channel dominates has not been broken down. From about $10^6$ K the carbon loss
  is above theirs again (C$_{54}$H$_{18}$ 3 to 19 times, C$_{96}$H$_{24}$ 12 to 80 times), probably through explosions
  at the top charge. A measured or computed
  carbon-loss rate of a bare or nearly bare PAH in a hot-electron or ion bath at $10^4$ to $10^5$ K would settle
  it. The per-bin sputtering tables computed through pahchem are not built yet. ({doc}`energetic-particles`)
- **Cosmic-ray-induced UV field strength.** pahchem's default source (Heays et al. 2017, per total ionisation
  following Gredel et al. 1989), its opt-in `"crispy"` source, and the floor that the grain model's ice
  photodesorption takes, $10^{-4}$ Habing at $\zeta_{\rm H} = 10^{-16}$ s$^{-1}$ (close to Prasad & Tarafdar 1983), are
  up to about 12 times apart. The field is to be defined once, when CRISpy joins pyCALIMA. ({doc}`energetic-particles`)
## Physics resting on extrapolations

- **Cation recombination beyond $N_{\rm C}$ = 16.** The sticking of electrons on cations rests on four photo-ion rates
  of 10 to 16 carbon atoms (azulene, acenaphthene, anthracene, pyrene), which reach $s = 0.37$. The rise to $s = 1$ by
  about 40 carbon atoms is the shape of $1 - \exp[-(N_{\rm C}/N_s)^b]$, not a measurement. The measurements disagree
  by up to a factor 3 between ions made by photoionisation and by charge transfer (acenaphthene, and the two
  naphthalene values), so the shape is not robust: adding the charge-transfer ions moves $s$ at 24 carbon atoms by
  0.03, and counting one naphthalene value as a photo-ion would move it by 0.17. Gatchell et al.'s (2024) model of
  C$_{60}^+$ lies at 0.44 of the curve. The same $s$ is used for every positive charge. Photo-ion recombination rates
  of cations of 24 or more carbon atoms, or of C$_{60}^+$, would settle it. ({doc}`charge-balance`)
- **Attachment share between 24 and 60 carbon atoms, and whether it follows size or electron affinity.** The
  logistic in $N_{\rm C}$ rests on two ends: anthracene and coronene, which give $f \approx 0.002$ to 0.005 (coronene's
  $f\,s_e$ is 0.005 within a factor 10 against 1.2$\times10^{-3}$ in the model), and C$_{60}$, which gives
  $f \approx 0.5$ to 0.7, or above 1 with the cage radius, with the scale uncertain by 3. Pentacene$^-$ needs
  $f \approx 0.009$ to 0.08 against the logistic's 0.0033. WD01's logistic centred at 20 carbon atoms fits the
  same low-mass data, and the logistic in electron affinity (opt-in) gives 0.05 for pentacene. No attachment
  measurement exists between 24 and 60 carbon atoms. Thermal attachment rates of PAHs of 24 to 60 carbon atoms with
  known electron affinities, and pentacene$^-$ modes, would settle it. ({doc}`charge-balance`)
- **Intact PAH$^-$ + H.** Associative detachment is measured only on dehydrogenated anions (Demarais et al. 2012,
  $7.8\times10^{-10}$ cm$^3$ s$^{-1}$, $\pm$ 50 %). The default gives it to the dehydrogenated molecules' anions alone: their
  charge distribution has it, the intact molecule's does not. For an intact
  anion it would decide the anion fraction of dense gas wherever $7.8\times10^{-10}\,n({\rm H})$ exceeds the photodetachment
  rate, from $n({\rm H})$ = 9 to 84 cm$^{-3}$ with old-star light and from 0.03 to 0.05 cm$^{-3}$ without. At $10^4$ cm$^{-3}$
  the anion fraction of C$_{24}$H$_{12}$ to C$_{96}$H$_{24}$ is $4\times10^{-5}$ to 0.24 with the default and $3\times10^{-7}$ to $3\times10^{-4}$ if
  it applies to every anion (with old-star light). The anion fraction of dense C$_{54}$H$_{18}$ also differs between the
  population (0.52) and the comparison model `BaselineModel` (0.97), through the photodetachment field alone: the population's
  starts at 0.5 eV and the comparison model's at 5 eV. A measurement or a calculation of PAH$^-$ + H for an intact
  anion would settle it. ({doc}`charge-balance`, {doc}`hydrogenation`)
- **Where the energy of ion reactions goes.** A charge transfer onto a neutral deposits all of IP(X) $-$ IP(0) in the
  cation, an upper bound, and a mutual neutralisation deposits nothing, its energy going to the atom's excitation.
  In a translucent cloud the mutual neutralisation releases 160 times the charge-transfer energy. Product-state
  resolved charge transfer and mutual neutralisation on PAHs would settle it. ({doc}`charge-balance`)
- **H addition to neutral PAHs.** No gas-phase rate or cross section of H + a neutral, dehydrogenated PAH is measured. The
  default, 0.07 of the geometric rate ($\sigma_{\rm geo}$ = 35.7 Å$^2$ $N_{\rm C}/24$), is Andrews et al.'s (2016) transfer of
  Demarais et al.'s cation efficiency (7 % of the Langevin rate) to a different reference rate. It is $3.6\times10^{-11}$ cm$^3$ s$^{-1}$ for
  C$_{24}$H$_{12}$ at 100 K, an effective cross section of 2.5 Å$^2$. Films give 0.7 to 13 Å$^2$ per molecule (Thrower et al. 2012;
  Mennella et al. 2012), calculations only barriers on intact coronene (60 meV for the first H, none for the second, 30 meV
  for the third; Rauls & Hornekær 2008), and Montillaud et al. (2013) take zero, or $3\times10^{-13}$ to $3\times10^{-11}$. Multiplying the rate by 3 moves the
  transition $G_0$ by 1.25 (C$_{96}$H$_{24}$), 1.6 (C$_{54}$H$_{18}$) and 3 (C$_{24}$H$_{12}$). Gas-phase rates or cross sections of H + radical PAHs, from theory or
  experiment, would settle it. ({doc}`hydrogenation`)
- **Loss parameters beyond coronene-type cations.** One $(E_0, \Delta S)$ pair per channel serves every charge and size. It is
  measured on cations of up to 24 carbon atoms (West et al. 2018: $\pm$ 0.6 to 1.3 eV, $\pm$ 28 to 100 J K$^{-1}$ mol$^{-1}$), and the
  radical's pair mixes subsets: the six sp$^2$ second-H fits average 3.06 eV and $\Delta S$ = 5.8, all eight 3.36 eV and 10.6, and
  the default takes West et al.'s 3.16 eV (which includes earlier data) with $\Delta S$ = 10. DFT puts the cation's first H at
  4.86 to 5.2 eV (Holm et al. 2011; Paris et al. 2014; Castellanos et al. 2018a) against the measured 4.41 eV, the neutral's
  0.1 to 0.5 eV lower, and the dication's sign is disputed ($-0.5$ eV, Holm et al.; $+0.34$ eV, Paris et al.); no anion is
  measured. The transition $G_0$ of C$_{54}$H$_{18}$ changes by a factor of up to 16 over West et al.'s second-H pairs. **The degeneracy**: the model
  takes $\sigma = N_{\rm H}$ for the first H and 1 for the radical's, while West et al.'s supporting data assign it site by
  site (coronene$^+$: 12 = $N_{\rm H}$, reproduced exactly at $E_0$ = 4.34 eV; the first H of dibenzo[a,l]pyrene: 2; the second
  H: 1, 2 or 5). Calculated barriers of each site, with $\Delta S$ for each charge, and iPEPICO or collision-induced k(E) of
  cations above 24 carbon atoms and of neutrals and anions, would settle it. ({doc}`hydrogenation`)
- **Rates of the deeper states.** The loss rates are computed for $N_{\rm H,0}$ to $N_{\rm H,0}-3$. States with more H lost take
  those of $N_{\rm H,0}-2$ (an even number lost; the H loss scaled by $N_{\rm H}$) or $N_{\rm H,0}-3$ (an odd number), which is
  ad hoc. Giving every state its own stripped modes multiplies the transition $G_0$ by 0.91, 0.54 and 0.65 for C$_{24}$H$_{12}$,
  C$_{54}$H$_{18}$ and C$_{96}$H$_{24}$, so the mapping can decide C$_{54}$H$_{18}$'s transition, and those modes are poor themselves
  (dehydrogenated modes, above). Modes along the dehydrogenation ladder would let the deep states have their own rates.
  ({doc}`hydrogenation`)
- **Kinetic energy release and sequential losses.** By default (since clean-up topic 8) the product of an H loss keeps
  $E - E_0 -$ KER and may lose again, with a statistical KER, on both chains; the emission cascades take the losses as
  sinks and the products re-emit, so the energy the losses remove is no longer radiated too. `loss_products="cold"`
  restarts the product cold. The only measurements are Ling et al.'s (1995) for the pyrene cation (0.35 eV for H, 0.24 eV
  for the consecutive H, 0.61 eV for H$_2$), at microseconds and high excess energy, none near threshold. Measured KER
  distributions of H loss from PAH cations near threshold would settle it. ({doc}`hydrogenation`)
- **No anchor for interstellar hydrogenation.** Montillaud et al. (2013) and Andrews et al. (2016) disagree by about two orders of
  magnitude on when C$_{54}$H$_{18}$ dehydrogenates; this model needs 2.9 to 3.4 orders of magnitude more $G_0/n({\rm H})$ than
  Montillaud et al. and keeps C$_{54}$H$_{18}$ intact in NGC 7023, where Andrews et al. find it partly dehydrogenated. Ekern et al.
  (1997, 1998) measured no critical size (cations of up to 24 carbon atoms dehydrogenate fully in multiphoton lamp conditions). Only
  model-to-model comparisons exist. Observed hydrogenation states (aliphatic-to-aromatic band ratios, a 5.1 to 5.2 $\mu$m C-C
  band) or laboratory k(E) at low rates would settle it. ({doc}`hydrogenation`)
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
- **C₂H₂ loss of large and pericondensed cations.** The end-ring barrier (4.50 eV) is measured on cations of up to 16 carbon
  atoms and carried to every end ring and to dications. The pericondensed channel (7.86 eV for the cation, 7.05 eV for
  the dication) is a DFT barrier computed for pyrene and coronene only, with anthracene$^+$'s entropy, a degeneracy of 1 and no size dependence;
  the same barrier is applied at every $N_{\rm H}$. Transition-state frequencies of coronene$^+$ and of larger pericondensed
  cations, and k(E) of C₂H₂ loss from a cation above 24 carbon atoms, would settle it. ({doc}`destruction`)
- **Deep-state C₂H₂ loss.** States that have lost many H keep their end ring's barrier, or the pericondensed one. No
  measurement or calculation exists on a dehydrogenated end ring, and for N$_{\rm H}$ = 1 the model has no carbon channel at all.
  The deposits that the tables do not hold take the nearest same-parity state's response. Barriers of C₂H₂ loss
  along the dehydrogenation ladder of one end-ring and one pericondensed cation would settle it. ({doc}`destruction`)
- **The bare skeleton's IR and recurrent fluorescence.** PAHdb has bare skeletons for a few sizes (C₂₄ and C₅₄, C₆₆, C₉₆ and
  204 neutrals of 14 to 34 carbon atoms), and the other sizes take a size law fitted to them (rms $\times$1.95 for neutrals, $\times$1.28 for
  cations). The bare ground states are polyradicals with many spin states within a few kcal mol$^{-1}$, and BP86 gives 1.9 to
  3.6 times less IR than B3LYP. Recurrent fluorescence is off by default (`bare_rf` is one ad hoc level at 2 eV, $10^7$ s$^{-1}$).
  Measured RF is for C$_N^+$ rings and chains, not flakes. Electronic levels and oscillator strengths of the bright states
  of bare C₂₄ (a singlet) and C₅₄ and C₉₆ (high spin), and IR spectra of bare flakes, would settle it. ({doc}`destruction`)
- **Folding: size limit and rate.** The fold ($10^{15}$ s$^{-1}$, 4.0 eV) is Berné et al.'s (2015) value from molecular dynamics of
  C₉₆ and C₃₈₄, applied to C₆₆ only, and the model takes it from $N_{\rm C} = 66$. Zhen et al. (2014) see planar C₆₀H₂₀$^+$ fragment
  without forming a cage and C₆₆ and C₇₈ fold after losing C₂, which is the opposite order. Folding rates of other sizes and
  charges, and the order of C₂ loss and folding, would settle it. ({doc}`destruction`)
- **C₂ loss of the C₆₀ cage.** The opt-in `c60_cage` and `c60_berne15` replace the bare skeleton's carbon loss by the C₂ loss of
  a C₆₀ cage. The two literature sets differ by factors of 148 at 2000 K and 18 at 3000 K, and neither is a measurement of
  a PAH flake; the default (Léger et al. 1989, graphite) is not one either. A measured C₂ loss rate of C₆₀$^+$ and of
  a C₆₆ cage as a function of energy would settle it. ({doc}`destruction`)
- **The proton-emission barrier beyond C₂₄ and $q$ = 10.** Holm et al.'s DFT barrier fit covers $N_{\rm C} \le 24$ at $q$ = 3 to 10
  (rms 0.28 eV; coronene 0.14 to 0.43 eV above it), is used to $N_{\rm C}$ = 400, and its transition state is the H loss's. Their
  C₂H₂$^+$ emission barrier (naphthalene) is lower than the proton's. Barriers and transition-state frequencies of proton and
  C₂H₂$^+$ emission from PAH ions of 54 or more carbon atoms and charges above 3 would settle it. ({doc}`destruction`)
- **The top charge for $N_{\rm C} \ge 60$.** Holm et al.'s stable ions are of up to 24 carbon atoms, and C₆₀ is
  the only anchor above that (12 charges seen intact, 14 computed; the model gives 12). Chabot et al.'s (2020) $4/60$
  is a boundary for hot ions. The top of larger PAHs is the grain law's emission term, an extrapolation. A measured
  or calculated highest charge of a PAH of 54 or more carbon atoms (coronene's larger relatives, a fullerene above C₆₀) would
  settle it. ({doc}`destruction`)
- **Multifragmentation of large PAHs.** The hybrid routing lets a deposit break the bare skeleton from
  $E^* - E_{\rm H}$ = 1.3 $N_{\rm C}$ eV (the onset of C$_{60}^+$; that of C$_{60}^{4+}$ is half of it, Martin et al. 2008), over a factor 3 in energy (C$_{60}$'s
  transition spans 80 to 240 eV), after the hydrogen has gone first. The best-supported picture (Zhen et al. 2014;
  simulations of C$_{60}$ and C$_{240}$) rests on one measured size, C$_{60}$, and is extrapolated. No PAH of 40 or more
  carbon atoms has data above about 40 eV. The mean energy per bond (7.4 eV, C$_{60}$'s) is 5 to 6 eV for coronene
  in Chabot et al.'s (2020) fits. Carbon-loss and fragment-size measurements of a PAH of 54 or more carbon atoms at
  50 to 300 eV of internal energy would settle it. ({doc}`energetic-particles`)
- **The C$_2$H$_2^+$ charge-separation barrier at high charge.** The opt-in channel (`passage_charge_separation`) uses
  the larger of Huo et al.'s (2022) coronene dissociation energies (7.0 and 3.8 eV at $q$ = 2 and 3, which are
  products minus parent and so lower bounds on a barrier) and our fit to Holm et al.'s (2011) barriers for proton emission,
  which vanishes near $q = 2.2\sqrt{N_{\rm C}}$, just above the top charge. The only published computed
  C$_2$H$_2^+$ transition states are for naphthalene at $q$ = 3 to 5 (Holm et al. 2011), up to 2.4 eV below the
  proton law. The channel still speeds the carbon loss of PAHs of 100 or more carbon atoms in hot gas by
  4 to 11 times at $10^6$ K. Computed barriers of C$_2$H$_2^+$ emission from coronene and larger ions at $q$ = 3
  to 8 would settle it. ({doc}`energetic-particles`)
- **The hole left by a close collision.** An ionising close collision on a valence oscillator leaves the hole a
  photon of the same energy would. A binary-encounter split of the energy (Kim & Rudd 1994) would put less of it
  into the ion. It is not implemented. Measured yields of doubly charged and
  fragment ions from electron impact on a PAH would show which holds. ({doc}`energetic-particles`)
- **Charge-beyond passages on large PAHs.** Passages that take a molecule more than 15 charges, or past its top,
  are 74 % of the passages of C$_{216}$ in the cosmic-ray dark cell, and 38 % of C$_{96}$'s. They count as
  events, with all the carbon. For emission-limited molecules the carbon booked in the chain may be low. How
  such a molecule shares its excess charge between emission and fragmentation is not measured.
  ({doc}`energetic-particles`)
- **Cosmic rays.** The secondary electrons that the primary ionisation produces (about 30 eV each) are not
  included, which leaves out about a factor 2 of the ionisation and the heat. CRISpy's secondary spectrum
  would add them. The heavy nuclei are normalised to add 0.51 of the protons' ionisation (Padovani et al. 2009), with the
  abundances of the Particle Data Group, which hold at 10.6 GeV per nucleon and are carried to every energy. ({doc}`energetic-particles`)
- **H on intact and super-hydrogenated anions.** Nothing is measured. Demarais et al. (2012) saw associative detachment on
  dehydrogenated anions only, and no association product. The joint chain therefore gives such anions no H uptake
  (`anion_h_addition = "none"`); the neutral's rate ("as_neutral") or 7 % of it ("scaled") are brackets, and in shielded
  gas they move the super-hydrogenated share of C$_{54}$H$_{18}$ from 0.03 to 0.85. Bauschlicher & Bakes (2001) calculate
  the addition as exothermic. A gas-phase measurement of PAH$^-$ + H on an intact or hydrogen-rich anion, or its calculated
  barrier and branching between association and detachment, would settle it. ({doc}`hydrogenation`)
- **The loss parameters of the extra H.** The binding energy of 1.40 (anions, neutrals) and 1.55 eV (cations) is Andrews et al.'s
  (2016) from one calculation of an H on a duo position of C$_{96}$H$_{25}$, and it is the lowest value in the literature: the
  cation's first seven extra H bind with 1.5 to 2.7 eV (Reitsma et al. 2014; 1.95 to 3.6 eV, Cazaux et al. 2016), the neutral's
  with 1.45 eV (first H) to about 3.25 eV (second, closed shell; Rauls & Hornekær 2008). It is held flat, and its
  alternation with parity is not modelled. The entropy of 55.6 J K$^{-1}$ mol$^{-1}$ is Ling et al.'s (1995) odd-H value used
  by Andrews et al. and Murga et al. (2022); Boschman et al. (2015) give 20.9, which lowers the loss rate by a factor 65. Measured
  or calculated $(E_0, \Delta S)$ for each charge and step, and k(E) of hydrogen-rich PAH ions, would settle it. ({doc}`hydrogenation`)
- **The addition barriers of the extra H.** Only coronene$^+$'s second and fourth extra H are measured (72 $\pm$ 6 and
  43 $\pm$ 8 meV, Boschman et al. 2012). The neutral's are DFT on coronene (60, 0 and 30 meV for the first three, Rauls &
  Hornekær 2008; 28, 46 and 64 meV, Boschman et al. 2015), the cation's beyond the fourth are Boschman et al.'s table shifted
  by one H with Cazaux et al.'s (2016) three magic-number steps, and the cross sections are films' (1.1 and 0.06 Å$^2$ per site,
  Mennella et al. 2012) against Thrower et al.'s (2012) 0.7 Å$^2$ per molecule and Foley et al.'s (2018) gas-phase 0.45 Å$^2$ or
  more for abstraction. Eley-Rideal abstraction is applied once per molecule by Andrews et al. and per reactive site by
  Boschman et al., and the two conclude differently on H$_2$ formation. Gas-phase barriers and cross sections of the neutral
  and the larger cations, site by site, would settle it. ({doc}`hydrogenation`)
- **Threshold shifts past +4 H.** The ionisation potentials and electron affinities of the super-hydrogenated states are
  our own B3LYP $\Delta$SCF to +4, on one isomer per count of C$_{24}$, C$_{54}$ and C$_{96}$; past +4 they follow the parity pattern,
  and nothing is computed beyond the three sizes. The one measurement is the 1-hydronaphthyl ionisation potential (Sebree et
  al. 2010). $\Delta$SCF of the states at +5 to +8 and of other isomers and sizes would settle it. ({doc}`hydrogenation`)
- **Observables of the super-hydrogenated states.** They are assigned the parent's emission and absorption, which holds for
  the total power and not for the 3.3 $\mu$m band, whose aromatic CH count falls by a third for coronene at +4. The ratio of
  the 3.4 to the 3.3 $\mu$m band is a proxy built on the CH counts, and methyl groups give the same bands (Yang et al. 2020).
  Computed spectra of the hydrogenated states of each charge, and an observed 3.4 $\mu$m carrier that separates the two
  origins, would settle it. ({doc}`hydrogenation`, {doc}`emission`)
- **PAHdb records of super-hydrogenated molecules.** A record with aliphatic H takes the aromatic loss energies (4.41 and
  3.16 eV) for its CH$_2$ H and, in the joint chain, extra H on top of its own. `Population` warns when a library contains
  one. A mapping of these records onto the super-hydrogenated states of their parent, or loss energies for aliphatic H,
  would settle it. ({doc}`hydrogenation`)
- **Recurrent fluorescence** is below the storage-ring rates in every model: about 0.5 times for tetracene$^+$
  and 0.2 times for anthracene$^+$ with the Malloci et al. (2007) levels, because equilibrium-geometry oscillator
  strengths are a lower bound. No RF is measured for neutrals or anions. ({doc}`molecules-cascade`)
- **Anharmonicity** is not in the density of states or the rates. The harmonic cascade is within a factor 2 of
  measured IR cooling, and the effect on $\rho(E)$ at 5 to 15 eV is not quantified in the sources.
  ({doc}`molecules-cascade`)
- **C-H stretch intensities** are PAHdb's as released. Matrix-isolation ($-0.29$ dex) and gas-phase ($-0.17$ dex)
  scales are opt-in, calibrated on neutrals only. ({doc}`molecules-cascade`)
- **Dehydrogenated modes** are the parent's, stripped of C-H modes, for up to three H lost. The IR power is right within a few
  per cent for one or two H lost, but 2.4 to 2.6 times too high for dications and 0.08 to 0.18 of the right value for bare
  skeletons, because a dehydrogenated state gains bands (a weak 5.1 $\mu$m C-C band, the bare skeleton's strong C-C band)
  that no rescaling of the parent's modes produces. States with more H lost have no modes at all
  and take the loss rates of the states above them. Computed modes along the dehydrogenation ladder, for the neutrals and ions
  of the library, would settle it. ({doc}`molecules-cascade`, {doc}`hydrogenation`)
- **Missing carriers:**
  - aliphatic side groups for the 3.4 µm complex;
  - clusters for the 11.25 µm component;
  - species for the blue shift of the CC bands. ({doc}`emission`)

## Data wanted

- Vibrational modes, ionisation potentials and electron affinities along the
  hydrogenation ladder, beyond what our own B3LYP calculations cover.
- Barriers and k(E) for H and H₂ loss of neutral, anionic and large (above 24 carbon atoms) PAHs, site by site, and the rate of H + a neutral PAH radical.
- Barriers and k(E) of C₂H₂ loss from large and dehydrogenated cations, and the electronic levels of bare carbon flakes.
- UV cross sections of each charge and hydrogenation state, and gas-phase spectra of compact neutral PAHs of
  54 or more carbon atoms to test the band positions.
- Photo-ion recombination rates of cations of 24 or more carbon atoms or of C₆₀⁺ (none measured above C₁₆), and
  thermal attachment rates of PAHs of 24 to 60 carbon atoms with known electron affinities.
- The rate of PAH⁻ + H for an intact anion, and product-state-resolved charge transfer and mutual neutralisation on PAHs.
- EUV ionisation yields of PAH ions above +1, and absolute C 1s ion yields; measured Auger spectra of a PAH.
- The products of dissociative recombination of PAH cations.
- Photoelectron spectra of PAH cations, and photodetachment yields of anions.
- Absolute electron-impact ionisation cross sections of PAHs, and of C$_{60}$ from threshold to 1000 eV (Foltin et al.
  1998), to test the dipole model.
- Carbon-loss and fragment-size yields of PAH ions of 40 or more carbon atoms at 50 to 300 eV, and barriers of
  C$_2$H$_2^+$ emission from large PAH ions.
- Carbon-loss rates of a bare PAH in a hot gas, and the ionisation-state distribution of PAHs in ionised gas at
  $10^4$ to $10^5$ K.
