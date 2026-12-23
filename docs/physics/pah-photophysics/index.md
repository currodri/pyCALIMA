(pah-photophysics)=
# PAH photophysics (`pycalima.pahchem`)

`pycalima.pahchem` follows individual PAH molecules through the interstellar
radiation field and gas. It covers each molecule's charge and hydrogenation
states, its vibrational energy after each absorption, and what it emits, loses
or gives to the gas. Its outputs are:

- the charge and hydrogenation distributions of each molecule;
- the IR spectrum;
- the photoelectric heating and recombination cooling of the gas;
- the rates of H, H₂ and carbon loss;
- the per-bin tables that the solver and RAMSES read.

The inputs are the physical conditions (radiation field, $n_{\rm H}$, $n_e$,
$T$, ion abundances, cosmic-ray ionisation rate). pahchem does not predict
them.

```{mermaid}
%%{init: {"themeVariables": {"fontSize": "16px"}, "flowchart": {"nodeSpacing": 35, "rankSpacing": 45}}}%%
flowchart LR
    field["Radiation field,<br/>cosmic rays, hot gas"]
    gas["Gas: n_e, n_H, T, ions"]
    abs["Absorption<br/>and ionisation"]
    casc["Vibrational cascade<br/>(IR, recurrent fluorescence)"]
    charge["Charge balance"]
    hyd["Hydrogenation<br/>H / H₂ loss"]
    dest["Carbon loss<br/>and destruction"]
    out["IR spectrum, gas heating,<br/>loss rates, RAMSES tables"]
    field --> abs --> casc
    gas --> charge
    abs --> charge
    casc --> hyd
    casc --> dest
    gas --> hyd
    charge --> out
    hyd --> out
    dest --> out
    casc --> out
```

## The default model

Every choice is a field of `pycalima.pahchem.baseline.Params`. The defaults
are:

| Process | Default | Page |
|---|---|---|
| UV absorption | `uv_cross_section = "octopus_library"` (Octopus TD-DFT library, neutrals shifted up 0.4 eV) | {doc}`absorption` |
| Vibrational modes, cooling | `modes = "parent"`, `recurrent_fluorescence = True`, `rf_levels = "malloci07"` (RF in the baseline parents only; off in the population) | {doc}`molecules-cascade` |
| Photoionisation yield | `yield_model = "jochims"`, `yield_cation = "wenzel"`, `yield_euv = "unity20"` (Coulomb window and double ionisation off: `coulomb_escape = "none"`, `double_ionisation = "none"`) | {doc}`photoionisation` |
| Charge ladder | `charge_ladder = "cold_limit"`, `threshold_shifts = "dft_ladder"`, `threshold_calibration = "measured"` (per-step shifts, the ladder continued on the DFT step) | {doc}`photoionisation` |
| Inner-shell ionisation | `kshell = "auger"` | {doc}`photoionisation` |
| Photoelectrons | `photoelectron_partition = 0.46`, `photoelectron_reference = "neutral"`, `ionisation_heating = True` | {doc}`photoionisation` |
| Anion photodetachment | `detachment = "valence"` | {doc}`photoionisation` |
| Electron capture and attachment | `capture_model = "lab_cold"` (cation sticking fitted to four photo-ion rates), `attachment_model = "size"` (a logistic in $N_{\rm C}$ with `attachment_f_low = 0.003`, `attachment_nc_half = 50`, `attachment_nc_power = 10`), `sticking_neutral = "statistical"` | {doc}`charge-balance` |
| Ion collisions | `ion_neutral_efficiency = 0.9`, `mn_efficiency = 0.58`, `associative_detachment = "dehydrogenated"`, `metal_adducts = False` | {doc}`charge-balance` |
| Recombination | `recombination_heating = True`, `recombination_dissociation = True` | {doc}`charge-balance` |
| H and H₂ loss | `rate_form = "rrkm"` with West et al.'s (2018) $(E_0\ [{\rm eV}], \Delta S\ [{\rm J\,K^{-1}\,mol^{-1}}])$: `h_even = (4.41, 12.0)` (first H, $\sigma = N_{\rm H}$), `h_odd = (3.16, 10.0)` (the radical's H, $\sigma = 1$), `h2 = (4.58, 40.0)`; own stripped modes for $N_{\rm H,0} \ldots N_{\rm H,0}-3$ (`modes = "parent"` is `BaselineModel`'s); `loss_products = "sequential"` with `loss_ker = "klots"` (`"cold"` is the bracket) | {doc}`hydrogenation` |
| Hydrogenation chain | `hydrogen_chain = "charge_averaged"` ($N_{\rm H} = 0 \ldots N_{\rm H,0}$, rates averaged over the charge; the dehydrogenated molecules have their own charge distribution, with `associative_detachment = "dehydrogenated"`); H addition `addition_cation = 1.4e-10` cm³ s⁻¹ and, on neutrals, 0.07 of the geometric rate (`addition_neutral_scale = 1.0`); the opt-in `hydrogen_chain = "joint"` solves $(Z, N_{\rm H})$ together up to $N_{\rm H,0}$ + `superh_levels = 4` extra H: `superh_chemistry = "andrews16"`, `anion_h_addition = "none"`, `superh_cation_kept = "boschman12"`, `h_superh_e0 = (1.40, 1.55)`, `h_superh_ds = 55.6`, `eley_rideal_a2 = 0.06` Å² once per molecule (`eley_rideal_norm = "molecule"`), `threshold_shifts = "dft_ladder"` | {doc}`hydrogenation` |
| Carbon loss, top charge | `c2h2_loss = (4.50, 53.6)` for end rings and `c2h2_peri = (7.86, 7.05, 53.6)` (pericondensed cations: on), `carbon_loss = "leger89"`, folding of the bare skeleton from $N_{\rm C}$ = 66, `bare_rf = False` (bare recurrent fluorescence off), `fission = True`, `disruption = disruption.PAH` | {doc}`destruction` |
| Cosmic rays, hot gas | `cosmic_rays = True` (acts only where the cell has $\zeta_{\rm CR} > 0$; the CR-induced UV field is then added automatically, `source = "heays17"`); Padovani et al.'s L and H blend, nuclei at 0.51 of the protons' ionisation; Draine & Sutin focusing; `knockout_t0 = "stockett15"` (23.3 eV); `electron_ionisation = "model"`; `passage_multifragmentation = "grid_top"` (opt-ins `"fragmentation_chain"`, `"chabot20"`, `"hybrid"`; under study), `passage_charge_separation = False`; `hot_gas = False` (opt-in) | {doc}`energetic-particles` |
| IR band shapes | the `sourced_tdep` band convention (`legacy`, `sourced` and `pahdb400` are brackets); `stretch_scale = 1` | {doc}`emission`, {doc}`molecules-cascade` |

```{toctree}
:maxdepth: 1

molecules-cascade
absorption
photoionisation
charge-balance
hydrogenation
destruction
energetic-particles
emission
numerics
validation
open-questions
```
