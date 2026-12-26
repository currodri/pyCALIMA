(pah-photophysics)=
# PAH photophysics (`pycalima.pahchem`)

The `pycalima.pahchem` module of CALIMA follows individual PAH molecules through
the interstellar radiation field and gas. It tracks each molecule's charge and
hydrogenation states, its vibrational energy after each absorption or impact,
and what it emits, loses, or returns to the gas. Its outputs are:

- the charge and hydrogenation distributions of each molecule;
- the IR spectrum;
- the photoelectric heating and recombination cooling of the gas;
- the rates of H, H₂ and carbon loss;
- the per-bin tables that the solver and RAMSES read.

The inputs are the physical conditions (radiation field, total hydrogen density
$n_{\rm H}$, atomic hydrogen density $n({\rm H})$ (`Environment.n_h`), electron density
$n_e$, gas temperature $T$, ion abundances, and cosmic-ray ionisation rate
$\zeta_{\rm CR}$); CALIMA takes these from the environment rather than predicting them.

:::{note}
Across the PAH physics pages, **clickable paper citations** render in blue
(linked to each page's `## References` list), equations are numbered and linked
as `Eq. (N)`, and three callout colours flag distinct information:
**teal** for background theory, **amber** for CALIMA design choices and
calibrations differing from the literature, and **crimson** for inline open
questions and missing data.
:::

```{mermaid}
%%{init: {"themeVariables": {"fontSize": "16px"}, "flowchart": {"nodeSpacing": 35, "rankSpacing": 45}}}%%
flowchart LR
    field["Radiation field,<br/>cosmic rays, hot gas"]
    gas["Gas: n_e, n(H), n_H, T, ions"]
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
    hyd --> dest
    gas --> hyd
    charge --> out
    hyd --> out
    dest --> out
    casc --> out
```

## The default model

Most choices are fields of `pycalima.pahchem.baseline.Params` (summarised in
{numref}`tbl-pah-default-params`; the CR-UV spectrum is configured on
`Environment.field_cr_uv` and IR band conventions on the emission model). Key departures
from earlier literature are discussed in the individual topic pages (note that
{doc}`emission`, {doc}`numerics`, and {doc}`validation` are pending pages).

:::{table} Default parameters of CALIMA's PAH photophysics model (`Params`).
:name: tbl-pah-default-params

| Process | Default | Page |
|---|---|---|
| UV absorption | `uv_cross_section = "octopus_library"` (Octopus TD-DFT library, neutrals shifted up 0.4 eV) | {doc}`absorption`, {doc}`octopus-library` |
| Vibrational modes, cooling | `modes = "parent"` (`BaselineModel` only; `Population` uses stripped modes for $N_{\rm H,0} \ldots N_{\rm H,0}-3$), `recurrent_fluorescence = True`, `rf_levels = "malloci07"` (RF in the baseline parents only; off in `Population`) | {doc}`molecules-cascade` |
| Photoionisation yield | `yield_model = "jochims"`, `yield_cation = "wenzel"`, `yield_euv = "unity20"` (Coulomb window and double ionisation off: `coulomb_escape = "none"`, `double_ionisation = "none"`) | {doc}`photoionisation` |
| Charge ladder | `charge_ladder = "cold_limit"`, `threshold_shifts = "dft_ladder"`, `threshold_calibration = "measured"` (per-step shifts, the ladder continued on the DFT step) | {doc}`photoionisation` |
| Inner-shell ionisation | `kshell = "auger"` | {doc}`photoionisation` |
| Photoelectrons | `photoelectron_partition = 0.46`, `photoelectron_reference = "neutral"`, `ionisation_heating = True` | {doc}`photoionisation` |
| Anion photodetachment | `detachment = "valence"` | {doc}`photoionisation` |
| Electron capture and attachment | `capture_model = "lab_cold"` (cation sticking fitted to four photo-ion rates), `attachment_model = "size"` (a logistic in $N_{\rm C}$ with `attachment_f_low = 0.003`, `attachment_nc_half = 50`, `attachment_nc_power = 10`), `sticking_neutral = "statistical"` | {doc}`charge-balance` |
| Ion collisions | `ion_neutral_efficiency = 0.9`, `mn_efficiency = 0.58`, `associative_detachment = "dehydrogenated"`, `metal_adducts = False` | {doc}`charge-balance` |
| Recombination | `recombination_heating = True`, `recombination_dissociation = True` | {doc}`charge-balance` |
| H and H₂ loss | `rate_form = "rrkm"` with {cite:t}`pahidx-West2018` $(E_0\ [{\rm eV}], \Delta S\ [{\rm J\,K^{-1}\,mol^{-1}}])$: `h_even = (4.41, 12.0)` (first H, degeneracy $= N_{\rm H}$), `h_odd = (3.16, 10.0)` (radical H, degeneracy $= 1$), `h2 = (4.58, 40.0)`; own stripped modes for $N_{\rm H,0} \ldots N_{\rm H,0}-3$ (`modes = "parent"` is `BaselineModel`'s); `loss_products = "sequential"` with `loss_ker = "klots"` (`"cold"` is a bracket) | {doc}`hydrogenation` |
| Hydrogenation chain | `hydrogen_chain = "charge_averaged"` ($N_{\rm H} = 0 \ldots N_{\rm H,0}$, rates averaged over the charge; dehydrogenated molecules have their own charge distribution with `associative_detachment = "dehydrogenated"`); H addition `addition_cation = 1.4e-10` cm³ s⁻¹ and on neutrals $0.07\times$ geometric (`addition_neutral_scale = 1.0`); opt-in `hydrogen_chain = "joint"` solves $(Z, N_{\rm H})$ to $N_{\rm H,0}$ + `superh_levels = 4`: `superh_chemistry = "andrews16"`, `anion_h_addition = "none"`, `superh_cation_kept = "boschman12"`, `h_superh_e0 = (1.40, 1.55)`, `h_superh_ds = 55.6`, `eley_rideal_a2 = 0.06` Å² per molecule (`eley_rideal_norm = "molecule"`), `threshold_shifts = "dft_ladder"` | {doc}`hydrogenation` |
| Carbon loss, top charge | `c2h2_loss = (4.50, 53.6)` for end rings and `c2h2_peri = (7.86, 7.05, 53.6)` (pericondensed cations: on), `carbon_loss = "leger89"`, folding of bare skeleton from $N_{\rm C} = 66$, `bare_rf = False`, `fission = True`, `disruption = disruption.PAH` | {doc}`destruction` |
| Cosmic rays, hot gas | `cosmic_rays = True` (active when $\zeta_{\rm CR} > 0$, adding CR-induced UV via `Environment.field_cr_uv = None` which defaults at runtime to `"heays17"`); L and H blend of {cite:t}`pahidx-Padovani2018`, nuclei at $0.51\times$ proton ionisation; {cite:t}`pahidx-DraineSutin1987` focusing; `knockout_t0 = "stockett15"` (23.3 eV); `electron_ionisation = "model"`; `passage_multifragmentation = "grid_top"` (opt-ins `"fragmentation_chain"`, `"chabot20"`, `"hybrid"`); `passage_charge_separation = False`; `hot_gas = False` | {doc}`energetic-particles` |
| IR band shapes | `sourced_tdep` band convention (`legacy`, `sourced`, `pahdb400` are brackets); `stretch_scale = 1` | {doc}`emission`, {doc}`molecules-cascade` |

:::

```{admonition} Calibration overview: where CALIMA differs from standard templates
:class: calima-choice

Unlike earlier ISM models that extrapolate bulk graphite spheres or fixed
templates across all sizes {cite:p}`pahidx-LiDraine2001,pahidx-WeingartnerDraine2001`,
CALIMA derives rates per molecule and per charge/(de)hydrogenation state
{cite:p}`pahidx-RodriguezMontero2026`. Wherever laboratory data are scarce
(e.g., neutral UV band positions, deep-state IR modes, high-energy
photoionisation yields), CALIMA either adopts an explicit calibration annotated on
the relevant page or leaves alternative prescriptions selectable through `Params`.
```

```{toctree}
:maxdepth: 1

molecules-cascade
absorption
octopus-library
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

## References

```{bibliography}
:filter: docname in docnames
:keyprefix: pahidx-
:labelprefix: pahidx-
```
