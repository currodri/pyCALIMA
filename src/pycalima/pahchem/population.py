"""Which PAH population explains a set of observed bands, at stated conditions.

A library of molecules is given. Each molecule's charge balance and
hydrogenation follow from the local conditions through pahchem's physics. Only
the molecules' abundances are fitted. In outline:

- **Library** (``library_v400``, PAHdb v4.00: every pure C/H skeleton with a
  neutral and a cation, charges -1 ... +3, after a data QC that drops
  ``V400_QC_DROPPED``; ``library_m20``, the Maragkoudakis+20 sample of PAHdb v3.20, for
  comparison). A molecule's thresholds are the DFT total-energy differences
  of its charge states (TOTAL_E, adiabatic; grade C), where both states share
  one functional and basis; a step between states of different levels ends
  the ladder, as a gap does. Its edge-H counts (solo, duo, trio, quartet) are
  PAHdb's.
- **Charge** (``charge_fractions``). A chain over the molecule's charge states
  (``Molecule.ionisation_ev`` holds the threshold of each step z -> z+1).
  PAHdb v4.00's thresholds are raised to the measured ones by CALIBRATED_SHIFTS
  (``Params.threshold_calibration``, the default since 2026-11-11). The
  ingredients are the baseline's:

  - the UV cross section of ``Params.uv_cross_section`` (``photo.sigma_uv``;
    the Octopus TD-DFT library by default);
  - Jochims+96 yields at the DFT threshold (photodetachment at the EA), and
    Wenzel+20 for the cation where it applies (N_C >= 32, IP < 11.3 eV; it was
    measured on cation -> dication only, so the dication takes Jochims');
  - BT94 electron capture, with the cation sticking of ``Params.capture_model``
    (``lab_cold`` by default) and the statistical s_e of ``attachment`` for
    neutrals;
  - associative detachment of anions with H: in the intact molecule's chain only with
    ``Params.associative_detachment = "all"`` (``anion_associative_detachment``: measured on dehydrogenated anions,
    and the chain holds N_H0); the dehydrogenated molecules' charge fractions have it under both values (``_charge_deh``,
    Hydrogenation below), as the joint chain's dehydrogenated anions do.

  The chain runs to the cold Coulomb limit floor(0.2 N_C) (``extend_ladder``,
  ``Params.charge_ladder``). The states above the highest computed charge are
  stand-ins with its modes, and the states a field cannot reach get no basis
  (``Population._live``). Ionisation out of the top is Coulomb explosion
  (``chain_overflow``). With ``charge_ladder = "library"`` (before 2026-11-02)
  the chain stops at the library's highest charge (+1 for PAHdb v3.20, which
  has no dications): that state holds the higher charges, emitting as itself,
  and absorbs without ionising below Y_UNITY_EV (below its extrapolated threshold, ``top_threshold``, with
  ``Params.yield_euv`` "continued").
- **Hydrogenation** (``intact_fractions``). A dehydrogenation chain per
  molecule, N_H = N_H0 ... 0, with H loss (one step), H2 loss (two steps) and
  H addition, solved in steady state at each environment; f(N_H0) is the
  intact fraction. The baseline's rules apply:

  - H loss uses West+18's first-H (E0, dS) with degeneracy N_H after an even
    number of H lost from the parent, and the odd-H radical values with
    degeneracy 1 after an odd one (``_h_values``);
  - H2 loss (degeneracy 2) applies to the members of the parent's parity class
    (N_H0, N_H0-2, ...) above the solo count;
  - H addition is 1.4e-10 n_H for cations and 0.07 of the geometric rate for
    neutrals; anions add H by associative detachment alone (Demarais+12,
    ``ASSOCIATIVE_DETACHMENT`` n_H; clean-up topic 5a, D1).

  The rates are RRKM on the molecule's own modes for N_H0, and on
  ``PAHSpecies.stripped`` modes for N_H0-1 ... N_H0-3, each with its own
  multiphoton cascade (tabulated on ``K_H_G0_GRID``). Deeper even (odd)
  states take the N_H0-2 (N_H0-3) rates, the even-H degeneracy scaled by N_H.
  N_H0's rates are averaged over the intact molecule's charge fractions
  (``charge_matrix``), the dehydrogenated states' over those of a second charge
  solve with the anions' associative detachment (``_charge_deh``; clean-up
  topic 5a, D1, gated against the joint chain); charge and hydrogenation
  independent within each, no super-hydrogenated states. The
  single first-step ratio k_add / (k_add + k_H) of earlier versions
  (``intact_fractions(method="single")``, removed in clean-up topic 5a G1)
  missed the radical runaway near threshold (review B: 0.87 against 0.00 for
  C54H18 at the Atomic most-ionising corner).

  A loss product keeps E - E0 - KER by default (``Params.loss_products =
  "sequential"``, clean-up topic 5a F1, the default since topic 8 E2) and may
  lose more H in the same event (``SeqCascade``): the tables hold events
  removing n = 1 ... 4 H (``Population._seq_ladders``, the deposits'
  ``_deposit_jumps``) and both chains take -n jumps (``_chain_jump_rates``;
  the joint chain per charge). "cold" restarts it cold. C24H12 at G0 0.3
  (Draine, n_e 0.1 sqrt(G0)): f(N_H0) 0.604 (cold) -> 0.573; C54H18 at G0 2e3:
  0.505 -> 0.491. ``Population.loss_power`` gives the
  energy the losses take and the part the products keep (topic 8).
- **Joint hydrogenation** (``Params.hydrogen_chain = "joint"``, opt-in,
  2026-11-08; ``Population._joint_distributions``). One (Z, N_H) network per
  molecule, N_H = 0 ... N_H0 + ``superh_levels``, solved for its steady state
  (``network.gth_banded``), as Montillaud+13, Boschman+15 and Andrews+16 do;
  no published model averages over charge. It adds the super-hydrogenated
  states with BaselineModel's (Andrews+16) chemistry (``Params.superh_chemistry``
  "andrews16"; "deep" continues it past +4 with Boschman+15's alternating
  barriers, Cazaux+16's closed-shell cation steps, abstraction per extra H and
  multi-H photo-loss, to +24), Eley-Rideal H2, and associative detachment as
  the anions' only H uptake below N_H0 (above it ``Params.anion_h_addition``,
  none by default; clean-up topic 5b, D1). With no super-hydrogenated states,
  unshifted thresholds and that anion rule it is the charge-averaged chain to
  ~2e-4 in f(N_H0) (gate G-AD).

  Thresholds by N_H (``Params.threshold_shifts``, "dft_ladder" by default since
  2026-11-10; the user's D5 of 2026-12-15): the joint chain shifts every
  threshold of each N_H by the Delta-SCF ladders' size laws
  (``threshold_shifts.law_shift``), the super-hydrogenated states' and the EA
  (in detachment and attachment) included. The charge-averaged chain and its
  dehydrogenated charge solve keep the intact thresholds at every N_H, so the
  gap between the two chains at ``superh_levels = 0`` IS the threshold effect:
  up to 0.16 in f(N_H0) (C54H18 at Draine G0 2e3, 0.54 -> 0.66) and 1.4 in
  <N_H> (U33, topic 9). Sebree+10's 1-hydronaphthyl IP (1.5 eV below
  naphthalene's) supports the ladder for super-H states; "andrews16" (+0.1 eV
  per missing H on the IPs only) is Malloci+08's coronene-only number.

  Valid for PDR and diffuse gas. In UV-shielded gas H addition can outrun the
  photo-loss of the extra H and the molecules climb to the ladder's top
  ("at_cap" of ``hydrogenation_summary``: where it holds more than a few per
  cent the cap, not the chemistry, sets the super-hydrogenation; report it with
  every super-H quantity). With the anion and entropy defaults (topic 5b
  G-cap, Draine 100 K) C54 and C96 stay below the cap in every chain (at_cap
  < 0.011 in andrews16 K=4, < 2e-7 in deep K=8-24), but coronene still binds
  in dense gas with old-star light (n_H 1e4, G0 1e-3, optical_isrf 1: at_cap
  0.97 in andrews16 K=4, 0.39 / 0.32 / 0.18 in deep K=8 / 12 / 24).
- **Emission** (``Population.band_fluxes``). The exact microcanonical cascade
  of each charge state for one absorbed photon (``emission.cascade_photons``),
  folded with that state's heating spectrum. Recurrent fluorescence (RF):
  ``Params.rf_levels`` names the source of the electronic levels
  (``rf_levels``, ``photo.rf_levels``); every cascade of an H-bearing state
  (emission, ladder, loss tables, responses, super-H tables; not the bare
  skeleton) carries them, and the power they radiate is
  ``StateBasis.rf_power``. The default, "malloci07", names BaselineModel's
  parents only: population molecules get no Malloci levels, so population
  RF is off at the default. "uvlib" (the Octopus library molecules' own
  cation levels, ``uvlib.rf_levels``, since clean-up topic 2 C2) is opt-in:
  it failed the gate for the default (G-RF, 2026-12-13; ``photo.rf_levels``
  has the numbers). With
  ``dehydrogenated_emission`` (the default since 2026-10-25) N_H0-1 ...
  N_H0-3 emit too, on their stripped
  modes, in the chain's proportions (``emission_weights``); the share below
  N_H0-3 is not modelled (``hydrogenation_fractions``), as the stripped modes
  of a bare skeleton are 5-12x too weak against PAHdb's (``PAHSpecies.stripped``).
  The chain is nearly all-or-nothing: a molecule is mostly intact or mostly
  past N_H0-3, so the unmodelled share, not N_H0-1 ... N_H0-3, decides where
  dehydrogenation matters. Single-photon heating holds for
  these sizes at G0 <~ 1e5. The bands use the PAHdb Lorentzian (FWHM 15 cm^-1,
  redshift 15 cm^-1), integrated analytically over the caller's wavelength
  windows, which should be the windows of the observations.
- **Cost.** Heating is single-photon and every field is a fixed shape times G0
  (a Draine field with old-star light, which does not scale with G0, is one
  shape per G0: ``field_shape``), so per charge state and field shape a
  ``StateBasis`` at G0 = 1 holds the IR
  power per mode, the photo-ionisation (or detachment) rate and the absorbed
  power, each G0 times its basis value. H loss is not linear in G0: for small
  PAHs two photons within one cooling time dominate it. So the basis
  tabulates k_H(G0) from the full multiphoton steady state on
  ``K_H_G0_GRID`` and interpolates in log-log.
- **Recombination heating** (``Params.recombination_heating``). In steady state
  each ionisation (or detachment) out of state z is balanced by a recombination
  (or attachment) into z, which leaves the threshold energy (IP, or EA) in
  vibrations. So state z is also heated at rate k_up(z) with that energy, and
  its cascade adds k_up(z) x (emission after an energy deposit IP_z) to the IR
  power. This too is linear in G0. Not in the bases: the electron's kinetic
  energy (~kT; the "rec" flows of ``Population._deposit_flows`` add it, so a
  capture deposits IP + <E_k>); the energy the ion keeps after photoionisation (E - IP - KE)
  and the H loss the recombination energy drives, which ``Population._deposit_flows``
  adds per event (``Params.ionisation_heating``, ``recombination_dissociation``;
  the k_H table is photon-driven only). Bases are built once (in parallel, ``Population.prepare``) and kept
  on disk (``cache_dir``), keyed by a hash of their inputs. An environment
  then costs a few vectorised array operations over the whole library.
- **Fit** (``fit_abundances``). Non-negative least squares on the band fluxes
  relative to a reference band, each weighted by its relative uncertainty.
  With fewer bands than molecules the solution is not unique: NNLS returns at
  most n_bands molecules. ``bootstrap`` refits under perturbed observations to
  show which conclusions survive. Size and edge statistics
  (``population_statistics``) are the robust outputs, not the individual
  species.

"""

from __future__ import annotations

import copy
import functools
import hashlib
import logging
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import NamedTuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pycalima.pahchem import chemistry, dos, emission, energy_me, fields, impact, photo, rates, threshold_shifts
from pycalima.pahchem._keys import (  # noqa: F401  versions, key hashing and the physics salt (clean-up topic 9, B1)
    BARE_RF_VERSION, BARE_VERSION, BASIS_VERSION, CR_VERSION, DEEP_C2H2_VERSION, DEEP_EMIT_VERSION, ESCAPE_VERSION,
    HOT_VERSION, KEY_BITS, KEY_FLOOR_BITS, LOSS_MACHINERY_VERSION, OLD_STARS_VERSION, RESPONSE_VERSION, SEQ_VERSION,
    SPECTRA_VERSION, SUM_FIELD_VERSION, SUPERH_VERSION, TSHARES_VERSION, _feed, _file_digest, _key_floats, physics_salt)
from pycalima.pahchem.andrews16 import CORONENE_GEOMETRIC_A2
from pycalima.pahchem.baseline import E_PH as E_PH_FUV
from pycalima.pahchem.baseline import (  # noqa: F401
    CH_STRETCH_CM, GAS_STRETCH_SCALE, LAB_STRETCH_SCALE, MATRIX_STRETCH_SCALE, Params, c2h2_peri_channel,
    scaled_einstein_a, stretch_scale_value)

try:  # optional accelerator (the ``accel`` extra); the NumPy path gives the same numbers
    from numba import njit
    HAVE_NUMBA = True
except ModuleNotFoundError:  # pragma: no cover - exercised only without numba
    HAVE_NUMBA = False

HARTREE_EV = 27.211386
_FORMULA_CH = re.compile(r"C\d+H\d+[+-]*")
EDGES = ("solo", "duo", "trio", "quartet")

#: the pools' size when none is given: $CALIMA_WORKERS, else the cores up to this. Each worker holds one cascade at a
#: time, 1.0-3.4 GB for a C24-C216 deposit response (perf audit of 2026-11-05), so a laptop's memory sets the bound;
#: a larger machine raises it through the variable.
POOL_WORKERS_MAX = 8


def default_workers(workers=None):
    """``workers`` if given, else $CALIMA_WORKERS, else min(POOL_WORKERS_MAX, the cores this process may run on: its
    affinity, ``os.sched_getaffinity``, where the OS has one, so a ``taskset`` is respected; else ``os.cpu_count``;
    clean-up topic 9, D3)."""
    if workers is not None:
        return int(workers)
    env = os.environ.get("CALIMA_WORKERS")
    if env:
        return int(env)
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return min(POOL_WORKERS_MAX, cores)


#: the work [s] done in this process before the rest of a batch goes to a pool (``_run_jobs``): a pool's start and its
#: workers' empty memos cost ~1-3 s, more than a few cheap jobs here (16 responses in 1.5 s after an X-ray cell)
POOL_AFTER_S = 2.0


def _run_jobs(build, jobs, workers, keep):
    """keep(job, build(job)) for each of ``jobs`` in order: in this process while the work takes under POOL_AFTER_S,
    the rest (if more than 4) in a pool of ``workers``."""
    import time

    t0, i = time.perf_counter(), 0
    while i < len(jobs) and (workers <= 1 or len(jobs) - i <= 4 or time.perf_counter() - t0 < POOL_AFTER_S):
        keep(jobs[i], build(jobs[i]))
        i += 1
    if i < len(jobs):
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as ex:
            for job, r in zip(jobs[i:], ex.map(build, jobs[i:])):
                keep(job, r)

#: the end of the two yield ramps above 13.6 eV (Le Page's law, ``Params.yield_model`` "lepage", and the anion's
#: valence photodetachment, ``statistical_detachment``), and with ``Params.yield_euv`` "unity20" (the default; "continued"
#: is opt-in, see ``Params.yield_euv`` for why) the energy above which every state ionises (or detaches) on absorption. The lab yields reach ~1 by 15-20 eV, of neutrals
#: (Jochims+96; Verstraete+90's unity near 17.7 eV is a normalisation, sigma_ion = sigma_abs at the maximum, not a
#: measurement) and of cations (Zhen+16 0.8-0.9 at 18 eV; Wenzel+20 0.87-0.98 at 20 eV: branching ratios, upper bounds
#: on the yield). Nothing is measured at Z >= +2. With ``Params.yield_euv`` "continued" each law runs to its own end instead.
#: Not WDB06: their eq. 15 (a <= 6 A) restores WD01's y0 only and keeps the Coulomb-escape factor y2, which the cation
#: yields exceed ~2x. A state whose threshold lies above it (highly charged) ionises from its threshold on, not below
#: (``_yield``); no yield above +1 -> +2 has been measured.
Y_UNITY_EV = 20.0
#: the RAMSES-RTZ group edges above 13.6 eV, the PARTITION_NODES energies, the C K absorption edge (Henke's 284.2 eV,
#: ``impact.K_RESONANCE_EV``) and the neutral's C 1s ionisation energy (K_IONISATION_EV) [eV]
EUV_NODES_EV = (15.2, 18.0, 20.0, 21.9, 24.59, 54.42, 284.2, 291.0)


def _euv_grid(e_max_ev=500.0, n=161):
    """Log-spaced from 13.6 eV with EUV_NODES_EV, plus a node 1e-6 eV above 13.6 eV: fields cut at the Lyman limit
    then fall to zero at once, and no trapezoid or interpolation spreads their edge over the first EUV step."""
    g = np.unique(np.concatenate([np.geomspace(E_PH_FUV[-1], e_max_ev, n), EUV_NODES_EV, [E_PH_FUV[-1] + 1e-6]]))
    return g[g > E_PH_FUV[-1]]


_D_STEP = (E_PH_FUV[-1] - E_PH_FUV[0]) / (E_PH_FUV.size - 1)
#: lowest photon energy of the population [eV]: below 5 eV photons detach anions (EA ~0.5-2.5 eV) and heat the cations,
#: which absorb in the near IR. 0.5 eV since clean-up topic 2 (E2, the user's decision, 2026-12-13): with 1 eV (the RTZ
#: 1-5.6 eV group's edge, before) Draine + old stars put up to 9.5 % of a mixed C54 ion's absorbed energy and ~19 % of
#: coronene-'s prompt detachment below the grid (diagnostics/pahchem/check_sub1ev.py). The ions' bands there are
#: TD-LDA's, which no measurement checks below ~0.5 eV, and the RF levels stop at 0.5 eV too
E_PH_MIN_EV = 0.5
#: photon-energy grid of the population [eV]: 0.5-5 eV in the baseline's 0.025 eV steps with a node 1e-6 eV below
#: 5 eV (fields cut at 5 eV then fall to zero at once), the baseline's 5-13.6 eV grid, then log-spaced to 500 eV
E_PH_VIS = np.concatenate([E_PH_FUV[0] + _D_STEP * np.arange(-round(float(E_PH_FUV[0] - E_PH_MIN_EV) / _D_STEP), 0),
                           [E_PH_FUV[0] - 1e-6]])
E_PH = np.concatenate([E_PH_VIS, E_PH_FUV, _euv_grid()])
# Above E_PH's 500 eV top the non-1s absorption is counted nowhere: 2.5-3.6 % of sigma there, <= 0.5 % of the 1s photons
# of an alpha = 1.2 power law (clean-up topic 2, F9); the C 1s part goes to 10 keV with ``Params.kshell`` "auger".
#: energy-deposit grid of the cascades [eV]. Non-ionising absorptions deposit E (above E_DEP's top: ``deposit_grid``); ionisations
#: deposit the ion's internal energy (``photo.photoelectron_energy``) if ``Params.ionising_photons_heat`` (in the absorbing
#: state; ``Params.ionisation_heating`` puts it in the product, ``ionisation_deposits``). It holds
#: every 0.5-13.6 eV photon node (so cut fields integrate exactly as before), steps of the same 0.025 eV from 0.1 to
#: 21 eV, and nodes 1e-6 eV outside 5 and 13.6 eV for sharp edges, and 1e-6 eV below E_PH_MIN_EV, where the photon grid
#: starts (clean-up topic 8, B1: without it the trapezoid over E_DEP counted the 0.475-0.5 eV ramp, 0.0125 eV times
#: the integrand at 0.5 eV, on top: +67 % of coronene-'s absorbed rate, whose detachment-raised absorption sits at
#: 0.5-0.55 eV); the lowest 0.1 eV (a fraction of a cascade bin) is left out.
E_DEP = np.unique(np.concatenate([E_PH_FUV[0] + _D_STEP * np.arange(-int(round((E_PH_FUV[0] - 0.1) / _D_STEP)),
                                                                    int(round((21.0 - E_PH_FUV[0]) / _D_STEP)) + 1),
                                  E_PH_FUV, [E_PH_MIN_EV - 1e-6, E_PH_FUV[0] - 1e-6, E_PH_FUV[-1] + 1e-6]]))


@dataclass
class Molecule:
    """One PAH skeleton and its charge states in the library."""

    name: str                      # formula plus PAHdb neutral UID, e.g. "C54H18 (37)"
    nc: int
    nh: int
    edges: dict                    # {"solo": n_H, ...}, edge H atoms by class
    species: dict                  # {Z: PAHSpecies}
    uids: dict                     # {Z: PAHdb UID}
    ip_ev: float                   # neutral -> cation
    ea_ev: float | None = None     # anion -> neutral, if the anion is in the library
    ip_source: str = "dft"         # or "fit" (``library_m20``: an IP from its a + b / sqrt(N_C) fit)
    ionisation_ev: dict | None = None   # {z: threshold of z -> z+1 [eV]}; default from ip_ev, ea_ev
    source: str = "pahdb-v3.20"
    stand_in_from: int | None = None    # the highest computed charge, where ``extend_ladder`` added stand-ins above it
    bare: dict | None = None            # {Z: PAHSpecies} of the bare skeleton (N_H = 0) where PAHdb computed it (``library_v400``)
    threshold_offsets: dict = field(default_factory=dict)   # {z: eV} ``shift_thresholds`` added to the DFT thresholds
    # the whole calibration ``shift_thresholds`` applied ({z: eV}, also for steps the molecule lacks), and how
    # ``extend_ladder`` continues the ladder: "dft" (on the DFT step, then the calibration of min(z, 2); clean-up topic 3) or
    # "measured_v1" (the calibrated step repeated, before); ``extension_step``. "dft" is the default of every molecule,
    # ``library_m20``'s and hand-built ones too, whose extended ladders therefore moved with LADDER_STEP_FIT (R5)
    ladder_shifts: dict = field(default_factory=dict)
    ladder_rule: str = "dft"
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        if self.ionisation_ev is None:
            self.ionisation_ev = {0: self.ip_ev} | ({-1: self.ea_ev} if self.ea_ev is not None else {})
        zs = self.charges
        if zs and zs != tuple(range(zs[0], zs[-1] + 1)):
            raise ValueError(f"{self.name}: charge states {zs} are not contiguous")

    @property
    def charges(self):
        return tuple(sorted(self.species))

    @property
    def stand_ins(self):
        """The charges whose modes are a stand-in (the highest computed charge's; ``extend_ladder``)."""
        return () if self.stand_in_from is None else tuple(z for z in self.charges if z > self.stand_in_from)


def library_m20(path=None, min_nc=0, all_anions=False):
    """[Molecule] of the Maragkoudakis+20 sample with N_C >= ``min_nc``.

    Charge states are matched by bond graph (``ames_suite.read_ascii_graphs``),
    not by formula and edge-H counts, which isomers share.

    - The cation is the sample cation with the neutral's bond graph. This
      corrects one M20 row pairing, C66H18 (714).
    - The anion is the anion with that graph: from Table H3, or with
      ``all_anions`` from the whole of PAHdb v3.20, Table H3's first.

    ``path`` is the PAHdb v3.20 ASCII file (default ``ames_suite.ascii_path()``).

    The molecules take ``Molecule.ladder_rule`` "dft" and no calibration (``calibrate_thresholds`` leaves them), so their
    ladders above the highest computed charge continue on LADDER_STEP_FIT, refitted in clean-up topic 3 (B1): not bitwise
    to before (R5).
    """
    from pycalima.pahchem import ames_suite, maragkoudakis2020

    path = ames_suite.ascii_path() if path is None else path
    sample = maragkoudakis2020.sample()
    if all_anions:
        with open(path, encoding="utf-8", errors="replace") as fh:
            every = [int(line.split()[1]) for line in fh if line.startswith("UID:")]
        full_meta = ames_suite.read_metadata(path, every)
        pool = [u for u, m in full_meta.items() if m.get("CHARGE") == -1 and _FORMULA_CH.fullmatch(m.get("FORMULA", ""))]
        meta = {u: full_meta[u] for u in set(sample.uid) | set(pool)}
    else:
        full_meta = None
        meta = ames_suite.read_metadata(path, sample.uid)
        pool = list(sample[sample.charge == -1].uid)
    sp = ames_suite.read_ascii(path, sample.uid)
    key = lambda u: (meta[u]["FORMULA"].rstrip("+-"),) + tuple(meta[u][f"N_{e.upper()}"] for e in EDGES)
    pairs = sample[sample.charge >= 0].uid.to_numpy().reshape(-1, 2).copy()
    for u0, u1 in pairs:
        if meta[u0]["CHARGE"] != 0 or meta[u1]["CHARGE"] != 1 or key(u0) != key(u1):
            raise ValueError(f"PAHdb UIDs {u0}, {u1} are not a neutral-cation pair")
    graph = ames_suite.read_ascii_graphs(path, set(sample.uid) | set(pool))
    cations = {}
    for u in sample[sample.charge == 1].uid:
        cations.setdefault(graph[u], []).append(u)
    fixed = []
    for i, (u0, u1) in enumerate(pairs):
        match = cations.get(graph[u0], [])
        if u1 not in match and len(match) == 1:
            pairs[i, 1] = match[0]
            fixed.append((int(u0), int(u1), int(match[0])))
    unmatched = [i for i, (u0, u1) in enumerate(pairs) if graph[u1] != graph[u0]]
    if unmatched:                                    # the partner is not in the sample: search all v3.20 cations
        if full_meta is None:
            with open(path, encoding="utf-8", errors="replace") as fh:
                every = [int(line.split()[1]) for line in fh if line.startswith("UID:")]
            full_meta = ames_suite.read_metadata(path, every)
        allmeta = full_meta
        extra = [u for u, m in allmeta.items() if m.get("CHARGE") == 1 and _FORMULA_CH.fullmatch(m.get("FORMULA", ""))]
        g_extra = ames_suite.read_ascii_graphs(path, extra)
        for i in unmatched:
            u0, u1 = pairs[i]
            match = [u for u in extra if g_extra[u] == graph[u0]]
            if len(match) == 1:
                pairs[i, 1] = match[0]
                graph[match[0]] = g_extra[match[0]]
                meta[match[0]] = allmeta[match[0]]
                fixed.append((int(u0), int(u1), int(match[0])))
    anions_by_graph = {}
    for u in pool:
        anions_by_graph.setdefault(graph[u], []).append(u)
    h3 = set(sample[sample.charge == -1].uid)
    pick = lambda us: us if len(us) == 1 else [u for u in us if u in h3]       # Table H3 first among isomers
    anion = {}
    for u0, _ in pairs:
        us = pick(anions_by_graph.get(graph[u0], []))
        if len(us) == 1:
            anion[u0] = us[0]
    sp |= ames_suite.read_ascii(path, [u for u in set(anion.values()) | set(pairs[:, 1]) if u not in sp])
    level = lambda u: (meta[u]["METHOD"].lstrip("RU").upper(), meta[u]["BASIS"].replace("?", "4-31G"))
    same = lambda a, b: level(a) == level(b)
    de = lambda a, b: (meta[b]["TOTAL_E"] - meta[a]["TOTAL_E"]) * HARTREE_EV
    good = np.array([[sp[u0].nc, de(u0, u1)] for u0, u1 in pairs if same(u0, u1)])
    coef = np.polyfit(good[:, 0] ** -0.5, good[:, 1], 1)
    out = []
    for u0, u1 in sorted(pairs.tolist(), key=lambda p: (sp[p[0]].nc, sp[p[0]].nh, p[0])):
        if sp[u0].nc < min_nc:
            continue
        ok = same(u0, u1)
        uids = {0: u0, 1: u1} | ({-1: anion[u0]} if ok and u0 in anion and same(anion[u0], u0) else {})
        out.append(Molecule(f"{key(u0)[0]} ({u0})", sp[u0].nc, sp[u0].nh, dict(zip(EDGES, key(u0)[1:])),
                            {z: sp[u] for z, u in uids.items()}, uids,
                            de(u0, u1) if ok else float(np.polyval(coef, sp[u0].nc ** -0.5)),
                            de(uids[-1], u0) if -1 in uids else None, "dft" if ok else "fit"))
    return out


#: PAHdb data QC (``qc_reason``, ``library_v400(qc="drop")``). Rule 1: no mode above QC_MAX_FREQ_CM (the highest C-H
#: stretch of the library is 3166 cm^-1). Rule 2 (the user's decision of 2026-12-13): the most intense mode above
#: QC_GIANT_KM_MOL (2.7x the 99th percentile of the library states' strongest bands, 7440 km/mol; median 502) carrying more
#: than QC_GIANT_SHARE of the state's thermal IR power at QC_SHARE_T_K: one mode that would carry most of the cascade's
#: energy, 30-1500x the median, the signature of a B3LYP artefact
QC_MAX_FREQ_CM = 3300.0
QC_GIANT_KM_MOL, QC_GIANT_SHARE, QC_SHARE_T_K = 2.0e4, 0.5, 1000.0

#: the PAHdb v4.00 records ``library_v400`` drops by ``qc_reason`` (default selection and include_superh alike):
#: {UID: reason}, as diagnostics/pahchem/check_pahdb_qc.py writes it
V400_QC_DROPPED = {
    562: "C82H24 (561)+: 47687 km/mol at 1709 cm^-1, 86 % of the 1000 K IR power",
    566: "C98H28 (565)+: mode at 3938 cm^-1 above 3300 cm^-1",
    4434: "C98H28 (565)++: mode at 4440 cm^-1 above 3300 cm^-1",
    6294: "C48H26 (3912)++: 22593 km/mol at 1754 cm^-1, 78 % of the 1000 K IR power",
    6536: "C84H24 (6512)+: 767221 km/mol at 1747 cm^-1, 91 % of the 1000 K IR power",
    7388: "C116H32 (7389)-: 304495 km/mol at 1665 cm^-1, 87 % of the 1000 K IR power",
    9398: "C94H26 (9408)+: 23682 km/mol at 1632 cm^-1, 51 % of the 1000 K IR power",
    9470: "C94H26 (9481)+: 23849 km/mol at 1643 cm^-1, 55 % of the 1000 K IR power",
    9649: "C94H26 (563)+: 295437 km/mol at 1796 cm^-1, 91 % of the 1000 K IR power",
    10180: "C60H20 (10190)+: 355549 km/mol at 1758 cm^-1, 91 % of the 1000 K IR power",
}


def qc_reason(record):
    """Why the PAHdb record (``ames_suite.read_xml``) fails the data QC (QC_MAX_FREQ_CM, QC_GIANT_KM_MOL), or None."""
    f = np.asarray(record["freqs_cm"], dtype=float)
    intensity = np.asarray(record["intensity"], dtype=float)
    if f.max() >= QC_MAX_FREQ_CM:
        return f"mode at {f.max():.0f} cm^-1 above {QC_MAX_FREQ_CM:.0f} cm^-1"
    i = int(np.argmax(intensity))
    if intensity[i] > QC_GIANT_KM_MOL:
        x = np.minimum(f / (dos.KB_CM * QC_SHARE_T_K), 700.0)
        power = intensity * f**3 / np.expm1(x)                  # A h nu n(T), A ~ nu^2 I
        share = power[i] / power.sum()
        if share > QC_GIANT_SHARE:
            return f"{intensity[i]:.0f} km/mol at {f[i]:.0f} cm^-1, {100 * share:.0f} % of the 1000 K IR power"
    return None


def library_v400(records=None, min_nc=21, max_nc=384, include_superh=False, cache_dir=None, qc="drop"):
    """[Molecule] of PAHdb v4.00: every pure C/H skeleton with a neutral and a cation.

    - **Grouping.** Charge states are grouped by ``ames_suite.bond_graph_hash``
      (one bond graph is one molecule). Where PAHdb holds two entries of one
      graph and charge, the lower UID is kept: 47 such groups in v4.00, all
      differing, by at most 5.3 cm^-1 in a mode among the library's molecules
      (24 cm^-1 for C16H16+, below min_nc). The newer entries (107xx) look
      like recomputations, unconfirmed by PAHdb, so the older are kept.
    - **Charges.** The contiguous ladder around Z = 0, from -1 up to +3, built
      outward from Z = 0: up while each step z -> z+1 has a threshold, and
      down likewise, so an unusable anion step drops the anion alone.
    - **Thresholds.** Step z -> z+1 is E(z+1) - E(z) from TOTAL_E where both
      states share a functional and basis (6-31G* for nearly all). A step between
      states computed at different levels is unusable and ends the ladder like a
      gap; no v4.00 molecule needs more: C28H16- (BP86/6-31+G*) has no cation, and
      C212H44++ (4-31G) is dropped for EA > IP. Until clean-up topic 3 (A2) such a
      step took a fit a + b / sqrt(N_C) over the consistent pairs (``ip_source``
      "fit"), which no molecule of the library used (UNRESOLVED C7).
    - **Selection.** min_nc <= N_C <= max_nc, H-bearing; species with H off
      the aromatic edges (super-hydrogenated, methylated, side chains) only
      with ``include_superh`` (they are separate molecules: their bond graph
      differs). Such H are those beyond PAHdb's solo...quintet counts, or
      tagged CH2/CH3: the tags miss the extra H of seven C96H25 isomers
      (UIDs 684-690). ``edges`` then also holds "aliphatic", the number of
      those H (vinyl H included), and "ch3", PAHdb's count of H in CH3 groups.
      ``Population`` treats them as any record (it warns, ``ALIPHATIC_RECORD_WARNING``): their CH2 H take the
      aromatic h_even / h_odd loss (4.41 / 3.16 eV), not the super-H E0, and the joint chain stacks its extra H on
      top of the record's N_H (C54H18 (828), 2 aliphatic H, at NGC 7023: f(N_H0) 1.000 charge-averaged, while its
      parent sheds them, super-H 0.124; clean-up topic 5b, G1; the physics is topic 8's, U35).
    - **Dropped.** Molecules whose thresholds do not rise with charge (three in
      v4.00: C127H31 and C277H45 with IP2 < IP1, C212H44 with EA > IP), and the
      1522 skeletons with a neutral and a dication but no cation, which the
      charge chain cannot reach.
    - **Bare skeletons** (``Molecule.bare``): PAHdb's N_H = 0 entries with the
      molecule's carbon framework (``carbon_graph``), by charge: 204 of v4.00's
      3107 H-bearing neutrals have one (N_C 14-34, 54, 66, 96).
    - **Data QC** (``qc="drop"``, the default since 2026-12; ``"off"``: as
      before). A record failing ``qc_reason`` is dropped from its group before
      the ladder is built, so a failed neutral or cation removes the molecule
      (and its stand-ins), a failed dication ends the ladder at +1, and a
      failed anion starts it at 0. v4.00 loses ``V400_QC_DROPPED``:
      rule 1, C98H28 (565)+ and ++ (3938 and 4440 cm^-1 modes carrying 51 and
      57 % of a 10 eV cascade's energy); rule 2, the cations of C84H24 (6512),
      C60H20 (10190), C94H26 (563), C82H24 (561), C94H26 (9481) and (9408)
      (each molecule goes), the anion of C116H32 (7389) and the dication of
      C48H26 (3912). Not caught, and kept: C216H36 (615)++ (88846 km/mol at
      1007 cm^-1, no single mode dominating) and C52H18 (10470), whose 35733
      km/mol at 92 cm^-1 lies below every IR window but is suspicious.

    ``records`` defaults to ``ames_suite.xml_index`` of the v4.00 dataset
    (cached in ``cache_dir``).
    """
    from pycalima.pahchem import ames_suite

    if records is None:
        records = ames_suite.xml_index(ames_suite.xml_path("pahdb-theoretical-v4-00"), cache_dir)
    # the bare skeletons PAHdb computed (N_H = 0, pure carbon), by their carbon framework: a molecule's shares its graph
    bare = {}
    for r in sorted(records, key=lambda r: r["uid"] if r["uid"] is not None else 10**9):
        if r["pure_ch"] and r["nh"] == 0 and r.get("carbon_graph") and r["uid"] is not None:
            bare.setdefault(r["carbon_graph"], {}).setdefault(r["charge"], r)
    off_edge = lambda r: r["nh"] - sum(r[f"n_{e}"] for e in (*EDGES, "quintet"))
    keep = [r for r in records if r["pure_ch"] and min_nc <= r["nc"] <= max_nc and r["nh"] > 0
            and (include_superh or (r["n_ch2"] == 0 and r["n_ch3"] == 0 and off_edge(r) == 0))
            and -1 <= r["charge"] <= 3]
    groups = {}
    for r in sorted(keep, key=lambda r: r["uid"]):
        groups.setdefault(r["graph"], {}).setdefault(r["charge"], r)
    level = lambda r: (str(r["method"]).lstrip("RU").upper(), r["basis"])
    if qc not in ("drop", "off"):
        raise ValueError(f"qc must be 'drop' or 'off', not {qc!r}")
    if qc == "drop":
        dropped = {}
        for g in groups.values():
            for z in [z for z in g if qc_reason(g[z])]:
                dropped[g[z]["uid"]] = qc_reason(g[z])
                del g[z]
        if dropped:
            logging.getLogger(__name__).info("library_v400: %d records fail the data QC (V400_QC_DROPPED)", len(dropped))
    out = []
    for g in groups.values():
        if 0 not in g or 1 not in g:
            continue
        neu = g[0]
        thresholds = {}

        def step(z):                                 # threshold of z -> z+1 [eV], or None if unusable
            a, b = g[z], g[z + 1]
            if level(a) == level(b) and a["basis"] != "?":
                return (b["total_e"] - a["total_e"]) * HARTREE_EV
            return None                              # mismatched levels end the ladder, as a gap does

        # the ladder outward from Z = 0: up from the neutral, then down from it, each stopping at its first gap or
        # unusable step (until 2026-12 one loop from the anion up stopped at an unusable -1 -> 0 and lost the cation side)
        hi = 0
        while hi + 1 in g and (t := step(hi)) is not None:
            thresholds[hi] = t
            hi += 1
        lo = 0
        while lo - 1 in g and (t := step(lo - 1)) is not None:
            thresholds[lo - 1] = t
            lo -= 1
        if hi < 1:
            continue                                     # no usable neutral -> cation step
        zs = list(range(lo, hi + 1))
        th = [thresholds[z] for z in zs[:-1]]
        if any(b <= a for a, b in zip(th, th[1:])):
            continue                                     # non-physical ladder (module docstring)
        species = {z: ames_suite.species_from_record(g[z], f"PAHdb v4.00 UID {g[z]['uid']}") for z in zs}
        formula = re.sub(r"[+-]\d*$", "", neu["formula"])
        edges = {e: neu[f"n_{e}"] for e in EDGES} | (
            {"aliphatic": off_edge(neu), "ch3": neu["n_ch3"]} if include_superh else {})
        sk = bare.get(neu.get("carbon_graph"))
        out.append(Molecule(f"{formula} ({neu['uid']})", neu["nc"], neu["nh"], edges, species, {z: g[z]["uid"] for z in zs},
                            thresholds[0], thresholds.get(-1), "dft",
                            {z: thresholds[z] for z in zs[:-1]}, "pahdb-v4.00",
                            bare={z: ames_suite.species_from_record(r, f"PAHdb v4.00 UID {r['uid']} (bare)")
                                  for z, r in sk.items()} if sk else None))
    return sorted(out, key=lambda m: (m.nc, m.nh, m.uids[0]))


# -- charge ----------------------------------------------------------------------------------------
def _yield(mol, z, params=Params(), energy_ev=E_PH):
    """Ionisation (or detachment) yield out of charge z on ``energy_ev`` (default E_PH); zero at the top of the chain.

    As the baseline (``Params``): Jochims+96 (or ``yield_model="lepage"``, Le
    Page+01's law in Montillaud+13's eV form, ramped to unity above 13.6 eV; with "continued", Jochims+96 for states whose
    threshold lies above 13.6 eV), and Wenzel+20 for the cation where it applies
    (``yield_cation``; measured on cation -> dication only, as the baseline). Anions detach with the same yield at the EA,
    or with unit yield above it (``detachment="unity"``). Above 13.6 eV each law runs to its own end
    (``yield_euv="continued"``, opt-in since clean-up topic 3 C1) or steps to unity at Y_UNITY_EV ("unity20", the default:
    Wenzel+20's beta is measured to 20 eV only, and in library mode the top state's Jochims+96 yield would start in FUV).
    """
    E = np.asarray(energy_ev, dtype=float)
    if params.yield_euv not in ("continued", "unity20"):
        raise ValueError(f"yield_euv must be 'continued' or 'unity20', not {params.yield_euv!r}")
    if z == max(mol.charges):
        # the top state ionises out of the chain (``chain_overflow``): unit yield above max(Y_UNITY_EV, threshold)
        # ("unity20", the default), or Jochims+96 from its own threshold (``top_threshold``; "continued", clean-up topic 3 C1)
        if params.yield_euv == "unity20":
            return _coulomb_escape(mol, z, params, E, (E >= max(Y_UNITY_EV, top_threshold(mol))).astype(float))
        return np.clip(_coulomb_escape(mol, z, params, E, photo.yield_jochims1996(E, top_threshold(mol))), 0.0, 1.0)
    threshold = mol.ionisation_ev[z]
    if z == -1 and params.detachment == "unity":
        return (E >= threshold).astype(float)
    if z == -1 and params.detachment in ("statistical", "valence"):
        # a copy: the cached array is shared (clean-up topic 3, A4)
        return statistical_detachment(mol, params, energy_ev=E, valence=params.detachment == "valence")[0].copy()
    if z == 1 and params.yield_cation == "wenzel" and mol.nc >= 32 and threshold < 11.3:   # cation -> dication only
        y = photo.yield_wenzel2020(E, threshold, mol.nc)
    elif params.yield_model == "lepage":
        # Le Page's law in Montillaud+13's eV form, as BaselineModel (the form that fits Verstraete+90's coronene yields;
        # until clean-up topic 3, C2, Le Page+01 eq. 14 as printed, still photo.yield_lepage2001(form="lepage01")), is
        # fitted up to 13.6 eV and is a bump about d = 14.89 eV, falling back to zero above it; above 13.6 eV it rises
        # linearly to unity at Y_UNITY_EV instead (as the anion's statistical detachment does). A state whose threshold
        # lies at or above 13.6 eV has no Le Page part: its ramp would start from 0 below the threshold and jump at it
        # (C54 +3/+4/+5: 0.199/0.636/1.0), so under "continued" it takes Jochims+96 from its threshold, as the top
        # state does (clean-up topic 3, R2); "unity20" keeps the ramp
        lyman = E_PH_FUV[-1]
        if params.yield_euv == "continued" and threshold >= lyman:
            y = photo.yield_jochims1996(E, threshold)
        else:
            y_ly = float(photo.yield_lepage2001(lyman, threshold, form="montillaud13"))
            y = np.where(E <= lyman, photo.yield_lepage2001(E, threshold, form="montillaud13"),
                         y_ly + (1.0 - y_ly) * np.clip((E - lyman) / (Y_UNITY_EV - lyman), 0.0, 1.0))
    else:
        y = photo.yield_jochims1996(E, threshold)
    # none below the threshold. "continued" (opt-in, clean-up topic 3 C1): each law to its own end, Jochims+96 unity at
    # T + 9.2 eV, Wenzel+20 its beta above 15 eV; "unity20" (the default): unity above max(Y_UNITY_EV, threshold), a step
    # at 20 eV (and at the threshold of states above 20 eV)
    if params.yield_euv == "unity20":
        y = np.where(E >= max(Y_UNITY_EV, threshold), 1.0, y)
    y = _coulomb_escape(mol, z, params, E, np.where(E < threshold, 0.0, y))
    return np.clip(y, 0.0, 1.0)


def _shifted_yield(mol, z, params, shift, energy_ev=E_PH):
    """``_yield`` of charge z >= 0 on ``energy_ev`` with its threshold raised by ``shift`` [eV] (the joint chain's N_H,
    ``Population._threshold_shift``): the yield law moved rigidly, Y(E - shift), evaluated at E - shift itself, so that it
    is zero below the shifted threshold exactly. For Jochims+96 it is the law at the shifted threshold; Wenzel+20's
    breakpoints, Y_UNITY_EV and the Coulomb window move with it. The anion takes the molecule with that EA instead
    (``_with_ea``).

    Until 2026-11-30 the callers interpolated the intact yield tabulated on E_PH at E - shift. Across a coarse cell of
    E_PH that spread the yield below the shifted threshold: from 13.514 eV instead of 13.645 for C196H38 (6418) at +5,
    whose intact threshold lies in the 13.600001-13.91 eV cell, so a field cut at 13.6 eV ionised it
    (CALIMA_GSD_dev studies/pah_lean_20261127, "P0 rebuild")."""
    return _yield(mol, z, params, energy_ev=np.asarray(energy_ev, dtype=float) - shift)


#: ionisation energy of atomic H [eV]: proton emission costs the H loss plus IE(H) less the ion's IP(z - 1 -> z)
IE_H_EV = 13.598


def loss_extras(mol, z, n_h, params):
    """((name, E0 [eV], dS(1000 K) [J/K/mol], path degeneracy, reaction-coordinate mode [cm^-1]), ...): the loss channels of
    hydrogenation state N_H = ``n_h`` of charge z besides H and H2, as ``rates.rrkm`` takes them.

    - "C2H2" (``Params.c2h2_loss``): only for a skeleton with catacondensed end rings (PAHdb's quartet H), degeneracy 1/2
      per end ring (Ling & Lifshitz 1998 fitted 1 for anthracene's two), the C-C stretch as reaction coordinate (as
      ``impact``'s West+18 channel). The parameters are Ling & Lifshitz 1998 Table 2's anthracene+ (4.50 eV, +12.8 eu,
      sigma 1); their phenanthrene+ has 3.99 eV (+12.3 eu), x19-52 faster at a fixed E: the end-ring barrier is known to a
      4.0-4.5 eV band. For N_C >~ 30 it is anthracene+'s barrier carried to any end ring (a local reaction), untested:
      no data above C16 (West+18 Table 1, L&L C14). Pericondensed parents take their own channel (below; until clean-up topic 6, E2, none): their
      cations do lose C2H2 at high E or long times (West+18 p. 12 CID, Wolf+16 D 6.3 eV, Hrodmarsson+23), at ~1e-5 to 1e-4 of
      their H loss (an estimate; clean-up topic 6, E1). Only for cations and above (pahchem audit m9, the user's choice
      of 2026-11-06): West+18's cations (Table 1, E0 2.6-5.2 eV) bracket the parameters; no barrier is measured or
      computed for a neutral or an anion, whose hot relatives (benzene, 1-naphthol, azulene at 193 nm) lose H instead.
      Dications and above take the cation's, untested (their C2Hx+ losses are mostly charge separation).
      Pericondensed cations take ``Params.c2h2_peri`` instead (the user's D3 of 2026-12-16, clean-up topic 6 E2; on by
      default), resolved by ``baseline.c2h2_peri_channel``. The default "dft" (the user's decision of 2026-12-23) is
      the B3LYP symmetric-path VTST of clean-up topic 7 (routing/dft/REPORT.md sections P and C; B3LYP/6-31G*, 6-311G**
      and D3(BJ) checks). For z = +1, its quantum k_eff(E), fitted over 12-40 eV on PAHdb modes, gives 7.60 eV / 80
      J/K/mol for pyrene+ and 8.05 / 70 for coronene+ (rms 0.15-0.17 dex), linear in N_C between them and held outside
      (``baseline.C2H2_PERI_DFT``). z >= +2 keeps Trinquier+17b's coronene++ 7.05 eV with anthracene+'s dS 53.6
      (``baseline.C2H2_PERI_DICATION``; DFT 6.70-6.75 / 45, x0.7-2.5). "trinquier17" is the topic-6 value (7.86 / 7.05
      eV, 53.6), a bracket; "fit_b" is ad hoc (dS 135). Degeneracy 1 (the fits put the path degeneracy in dS); the same
      E0 at every N_H >= 2 (assumed). It feeds the same "C2H2" name: a molecule has one of the two channels.
    - "Hp" (``Params.fission``): proton emission from z >= +1 (to z - 1, one H less), over max(D, B): D = the member's H-loss
      E0 + IE_H_EV - IP(z - 1 -> z) (the ladder's; within 0.4 eV of Holm+11's Table V: 11.0 against 11.4 eV at q 1, 7.7
      against 8.0 at q 2), B = ``impact.fission_barrier``;
      the H-loss transition state (dS, degeneracy N_H for even N_H, the radical's for odd), an assumption: Holm+11
      computed barriers, not transition-state frequencies. A barrier at or below 0 (above the barrier's charge limit)
      leaves the barrierless RRKM rate, E0 = 0. B's fit covers N_C <= 24 at q 3-10 only and its anchor is not the top
      charge's (``impact.FISSION_BARRIER``; clean-up topic 6, G2). D takes the intact ladder's threshold at every N_H:
      the joint chain's threshold shifts (``Population._threshold_shift``) are not applied to it (G4)."""
    out = []
    quartets = mol.edges.get("quartet", 0) / 4.0
    if params.c2h2_loss is not None and quartets > 0 and n_h >= 2 and z >= 1:
        out.append(("C2H2", float(params.c2h2_loss[0]), float(params.c2h2_loss[1]), 0.5 * quartets, 1600.0))
    elif params.c2h2_peri is not None and quartets == 0 and n_h >= 2 and z >= 1:
        e0, ds = c2h2_peri_channel(mol.nc, z, params.c2h2_peri)
        out.append(("C2H2", e0, ds, 1.0, 1600.0))
    if params.fission and z >= 1 and n_h >= 1:
        (e0_h, ds_h), deg = _h_values(n_h, params.h_even, params.h_odd, mol.nh % 2 == 1)
        d_hp = e0_h + IE_H_EV - float(state_threshold(mol, z - 1))
        out.append(("Hp", max(d_hp, float(impact.fission_barrier(mol.nc, z)), 0.0), float(ds_h), float(deg), 3050.0))
    return tuple(out)


def _extra_rates(freqs, E, counts, pick, beta, extra):
    """{name: k(E) on the loss grid} of ``loss_extras``' channels."""
    return {name: rates.rrkm(E, counts, rates.transition_state_for_entropy(freqs, coord, ds, n_scaled=5), e0 * dos.CM_PER_EV,
                             degeneracy=deg, beta=beta)[pick]
            for name, e0, ds, deg, coord in extra}


def _coulomb_escape(mol, z, params, E, y):
    """``y`` capped for z >= 2 by ``photo.yield_coulomb_window`` with D = (z+1) times the state's IP step
    (``Params.coulomb_escape``: "window" at u_c = ``photo.ESCAPE_DEPTH``, "y2" at u_c = inf); "none" leaves it."""
    if params.coulomb_escape not in ("none", "window", "y2"):
        raise ValueError(f"coulomb_escape must be 'none', 'window' or 'y2', not {params.coulomb_escape!r}")
    if params.coulomb_escape == "none" or z < 2:
        return y
    ip = float(state_threshold(mol, z))
    depth = (z + 1) * (ip - float(state_threshold(mol, z - 1)))
    u_c = photo.ESCAPE_DEPTH if params.coulomb_escape == "window" else np.inf
    return np.minimum(y, photo.yield_coulomb_window(E, ip, depth, u_c))


def double_threshold(mol, z):
    """IP(z) + IP(z+1) [eV]: the photon energy that takes charge z to z + 2 (z below the top of the chain)."""
    return float(state_threshold(mol, z)) + float(state_threshold(mol, z + 1))


def _lands(live, j):
    """lands[s, slot]: a step of +j from the slot reaches a live slot of the same molecule."""
    out = np.zeros_like(live)
    if j < live.shape[1]:                          # a step longer than the chain lands nowhere
        out[:, : live.shape[1] - j] = live[:, j:]
    return out


def _redirect_steps(steps, live, top, redirect):
    """``steps`` (``ups[j-1]``[s, slot], the rate of slot -> slot+j) with the share ``redirect[s]`` of each live slot's
    +j step (j >= 2) that passes the molecule's top slot ``top[s]`` added to the step landing on the top
    (``Population._charge_solve``, ``_routed``). A step landing on a non-live slot at or below the top is left alone: the
    chain drops it (``_chain_fractions``). Its rate is 0, since a slot is live if the one below ionises in the field
    (``Population._live``) and a +j step from i needs more than IP(i) + ... + IP(i+j-1). Until clean-up topic 4 (A2,
    UNRESOLVED C11) those steps were redirected too, indexing past the step list (IndexError) where the live top lay
    j or more below the molecule's top."""
    out = [k.copy() for k in steps]
    for j in range(2, len(steps) + 1):
        gone = live & ~_lands(live, j)
        for s_ in np.nonzero(redirect > 0.0)[0]:
            for i in np.nonzero(gone[s_])[0]:
                if i + j > top[s_] and top[s_] - i >= 1:          # past the top, from below it: it lands on the top
                    out[top[s_] - i - 1][s_, i] += redirect[s_] * steps[j - 1][s_, i]
    return out


def _chain_fractions(ups, down, live):
    """f[s, slot]: the steady state of charge chains with up steps of +1, +2, ... (``ups[j-1]``[s, slot]: the rate of
    slot -> slot+j) and single down steps (down, slot -> slot-1), each molecule on its live slots (contiguous from its
    lowest). No net flux crosses any cut: f(i+1) down(i+1) = sum over j and 0 <= m < j of f(i-m) k_j(i-m), summed in logs;
    a step that would land on no live slot is a loss the chain does not follow (``Population.chain_overflow``)."""
    n, m = live.shape
    ks = [np.where(_lands(live, j), k, 0.0) for j, k in enumerate(ups, start=1)]
    with np.errstate(divide="ignore"):
        lk, l_down = [np.log(k) for k in ks], np.log(down)
    first = live.argmax(axis=1)
    logf = np.full((n, m), -np.inf)
    logf[np.arange(n), first] = 0.0
    for i in range(m - 1):
        on = live[:, i + 1] & (first < i + 1)         # live slots only: a non-live one has down = 0 (log -inf - -inf)
        terms = [logf[on, i - mm] + lk[j - 1][on, i - mm] for j in range(1, len(ks) + 1) for mm in range(j) if i - mm >= 0]
        logf[on, i + 1] = np.logaddexp.reduce(np.stack(terms), axis=0) - l_down[on, i + 1]
    f = np.exp(logf - logf.max(axis=1, keepdims=True))
    return f / f.sum(axis=1, keepdims=True)


# -- C 1s (K-shell) absorption (stage 3, 2026-11-03) ------------------------------------------------------------------
#: the neutral's C 1s ionisation energy [eV], where the photoelectron is free (Verner+96's atomic 291.0 eV; benzene's gas
#: value is 290.42 eV): E_K(0) of ``kshell_branching``. The 1s vacancies start below it, at sigma_K's first point
#: (282.1 eV, the 1s -> pi* resonances: the "stay" branch). Not ``impact.K_RESONANCE_EV`` (284.2 eV, Henke's absorption
#: edge, where the collisions' K vacancies start: collisions at 282.1-284.2 eV take the valence outcome while photons
#: there take the K branching, a mismatch from Henke's df/dW); until clean-up topic 3 (A6) this was population.K_EDGE_EV too
K_IONISATION_EV = 291.0
#: per K vacancy (docs/physics/pah-photophysics/open-questions.md): the fluorescence yield of C (Krause 1979, JPCRD 8, 307,
#: Table 3: 2.8e-3), and the share of the Auger decays that eject two electrons, 9 % (range 7-12 %): the C 1s hydrocarbons of
#: Sci. Rep. 8, 16405 (2018, Hult Roos+18), Table 1 (CH4 6.3, C2H2 8.2, C2H4 8.5, C2H6 8.8 %), at an aromatic carbon's
#: valence-electron count. Their own fit, DA = 0.415 N_ve + 5.46 %, gives 11-12 % for aromatic C (N_ve 13-16) but
#: over-predicts the measured hydrocarbons (10.4 against 8.5 % for C2H4): 9 % sits in the lower half of 7-12 %
K_FLUORESCENCE, K_DOUBLE_AUGER = 2.8e-3, 0.09
#: the doubly charged ion's mean excitation after a C KVV Auger decay [eV]: ``impact.K_AUGER_EXCITATION_EV`` (17.3 eV,
#: Huo+23's mean over the benzene Auger spectrum of Carniato+20, Fig. 3b, who state no mean themselves; no PAH Auger
#: spectrum exists), its one owner, for the photoabsorptions here and the collisions there
K_AUGER_EXCITATION_EV = impact.K_AUGER_EXCITATION_EV
#: energies above K_AUGER_EXCITATION_EV [eV] on which a C 1s product's extra heat from its outgoing electrons is held: each
#: has its ``deposit_response``, and ``impact.escape_outcomes``' E* is split between neighbouring nodes keeping its mean
HEAT_NODES_EV = np.concatenate([np.arange(0.0, 20.0, 2.5), np.geomspace(20.0, 320.0, 13)])
#: kinetic energies [eV] on which the outgoing electrons' outcomes are tabulated (``escape_table``), interpolated in ln T.
#: Below the first an electron cannot collide in the model: a loss is at most T/2 (Moeller) and ``impact``'s lowest
#: oscillator is at 0.5 eV
ESCAPE_T_GRID = np.geomspace(1.0, 1.2e4, 33)
#: E* bin width of the outcomes [eV], and the charges a single outgoing electron's collisions may add that are followed
ESCAPE_DE, ESCAPE_DZ_MAX = 0.5, 12
#: the probability an outcome may leave the grids (E* above the top heat node, more charges than followed) before it is
#: an error: none is dropped silently
ESCAPE_BEYOND_TOL = 1e-4


def _nbytes(v, seen=None):
    """The bytes of the arrays in ``v`` (arrays, tuples, lists, dicts and objects' attributes, each array once)."""
    seen = set() if seen is None else seen
    if id(v) in seen:
        return 0
    seen.add(id(v))
    if isinstance(v, np.ndarray):
        return v.nbytes
    if isinstance(v, dict):
        return sum(_nbytes(u, seen) for u in v.values())
    n = sum(_nbytes(u, seen) for u in v) if isinstance(v, (tuple, list)) else 0
    return n + (sum(_nbytes(u, seen) for u in vars(v).values()) if hasattr(v, "__dict__") else 0)


class _ByteLRU(OrderedDict):
    """A process memo bounded by the bytes of its values (``_nbytes``): the least recently used entries leave once the
    total passes ``max_bytes`` (the newest always stays). A dict otherwise; values must not be mutated by their readers
    (clean-up topic 9, A4/A6: until then the response, yield and rate memos grew without bound, 1.5-2.4 GB in a hot
    cell)."""

    def __init__(self, max_bytes):
        super().__init__()
        self.max_bytes = int(max_bytes)
        self._sizes = {}

    def __getitem__(self, key):
        v = super().__getitem__(key)
        self.move_to_end(key)
        return v

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        self._sizes[key] = _nbytes(value)
        while len(self) > 1 and sum(self._sizes.values()) > self.max_bytes:
            self.popitem(last=False)

    def __delitem__(self, key):
        super().__delitem__(key)
        self._sizes.pop(key, None)

    def pop(self, key, *default):
        if len(default) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {1 + len(default)}")
        if key not in self:
            if default:
                return default[0]
            raise KeyError(key)
        value = dict.__getitem__(self, key)
        super().__delitem__(key)
        self._sizes.pop(key, None)
        return value

    def popitem(self, last=True):
        if not self:
            raise KeyError("dictionary is empty")
        key = next(reversed(self) if last else iter(self))
        value = dict.__getitem__(self, key)
        super().__delitem__(key)
        self._sizes.pop(key, None)
        return key, value

    def clear(self):
        super().clear()
        self._sizes.clear()

    @property
    def nbytes(self):
        return sum(self._sizes.values())


#: ``escape_table`` and ``deposit_response`` results of this process, keyed by what they depend on, so that every
#: Population shares them (populations differing only in other parameters, the tests, the checks' on/off pairs);
#: each bounded to MEMO_BYTES, least recently used out (clean-up topic 9, A6). The bound is per memo: the seven
#: ``_ByteLRU``s of this module may hold 7 x MEMO_BYTES (1.75 GiB) together, in each pool worker too (review R9)
MEMO_BYTES = 256 * 2**20
_ESCAPE_TABLES, _RESPONSE_MEMO = _ByteLRU(MEMO_BYTES), _ByteLRU(MEMO_BYTES)
_RESPONSE_SEQ_MEMO = _ByteLRU(MEMO_BYTES)  # ``_response_seq_key`` -> ``deposit_response_seq``


def _collision_constants():
    """The module constants of ``impact`` that every collision table reads (``escape_table``, ``cr_passages``,
    ``hot_passages``), for their cache keys: the K edge and the Auger excitation, Kim's U/B and the energy below which
    his scaling applies, the joins of the oscillator strengths, the nuclei's speed floor and polystyrene's I. Clean-up
    topic 7 (C2): before, only K_AUGER_EXCITATION_EV was in a key (``_cr_key``), and the rest held through version bumps."""
    return (impact.K_RESONANCE_EV, impact.K_AUGER_EXCITATION_EV, impact.U_OVER_B_VALENCE, impact.U_OVER_B_K_SHELL,
            impact.BE_SCALING_MAX_EV, impact.W_JOIN_EV, impact.OCTOPUS_JOIN_EV, impact.T_MIN_PER_U_EV,
            impact.POLYSTYRENE["I_ev"])


def _cr_constants():
    """The module constants of ``cosmic_rays`` that ``cr_passages`` reads (the Padovani+18 spectra and the nuclei), for
    ``_cr_key`` (clean-up topic 7, C2)."""
    from dataclasses import astuple

    from pycalima.pahchem import cosmic_rays

    return (astuple(cosmic_rays.PROTONS_L), astuple(cosmic_rays.PROTONS_H), astuple(cosmic_rays.ELECTRONS),
            cosmic_rays.PDG2022_GROUPS, cosmic_rays.PDG2022_H, cosmic_rays.NUCLEI_ETA)


def _ion_constants():
    """The module constants of ``impact`` that ``hot_ion_passages`` reads (the disc's jellium, the friction table by its
    content, the knock-on thresholds, the atoms and Ziegler's exponent), for ``_hot_key`` (clean-up topic 7, C2)."""
    return (impact.JELLIUM, impact.JELLIUM_EXTENT_AU, _file_digest(impact.FRICTION_FILE),
            tuple((k, tuple(sorted(v.items()))) for k, v in sorted(impact.KNOCKOUT_T0_MODELS.items())),
            tuple(sorted(impact.ATOMS.items())), impact.ZIEGLER_EPS1,
            impact.ZIEGLER_M)


#: the electron energies [eV] on which ``beb_ion_share`` is tabulated (held at its ends: below, the model's own; above, the
#: ratio of two Bethe-like asymptotes)
BEB_T_GRID = np.geomspace(15.0, 5.0e3, 24)
ELECTRON_IONISATION = ("model", "beb_hf")


def beb_ion_share(mol, params):
    """T -> the share of an electron's valence ionisations kept (``impact.Collisions.ion_share``) under
    ``Params.electron_ionisation``: None for "model"; for "beb_hf", sigma_BEB / sigma_model of the neutral at T
    (``impact.beb_hf_sigma``; the model's dz >= 1 with the neutral's IP and yield), at most 1, on BEB_T_GRID, applied
    at every charge (BEB is computed for neutrals only; clean-up topic 7, K2)."""
    if params.electron_ionisation not in ELECTRON_IONISATION:
        raise ValueError(f"electron_ionisation must be one of {ELECTRON_IONISATION}, not {params.electron_ionisation!r}")
    if params.electron_ionisation == "model":
        return None
    key = ("beb_share", params)
    if key not in mol._cache:
        ip = _ladder_ip(mol, 0)
        y = lambda w: _yield(mol, 0, params, energy_ev=w)               # noqa: E731
        model = np.array([impact.deposition(impact.impact_collisions(impact.ELECTRON, float(t), mol.nc, mol.nh, 0,
                                                                     ip_ev=ip, uv_model=params.uv_cross_section),
                                            ip, y, e_max=2.0 * float(t)) for t in BEB_T_GRID])
        sig = np.array([(d.total(1) + d.total(2)) / 1e-16 for d in model])
        mol._cache[key] = np.minimum(impact.beb_hf_sigma(mol.nc, mol.nh, BEB_T_GRID) / sig, 1.0)
    f = mol._cache[key]
    return lambda t: float(np.interp(np.log(t), np.log(BEB_T_GRID), f))


def _ion_share_key(mol, params):
    """What ``beb_ion_share`` feeds into the passage keys: the choice, and the shares themselves for "beb_hf"."""
    f = beb_ion_share(mol, params)
    return (params.electron_ionisation, None if f is None else np.array([f(t) for t in BEB_T_GRID]))


def kshell_escape(mol, z, params):
    """W -> the probability that a C 1s electron of charge z, excited to W, leaves (``_photoelectron``'s pe: 1 above
    E_K(z), in the Coulomb window as ``Params.coulomb_escape`` says, 0 below it on the 1s -> pi* resonances): the
    collisions' ``impact.deposition`` ``k_escape``, so that their K vacancies take the photoabsorptions' charge step
    (clean-up topic 7, E1)."""
    return lambda w: _photoelectron(mol, z, params, w)[0]


def impact_ladder(mol, z, params, dz_max):
    """[(IP, yield, hole, k_escape) of charge z + k, k = 0 ... min(dz_max, top - z)]: the states a passage or an outgoing
    electron ionises the molecule through (``impact.passage_spectrum``, ``impact.escape_outcomes``), so that its k-th
    ionisation costs IP(z + k) (pahchem audit M1). Past the top a passage destroys the molecule, and its collisions there
    take the top state's (``impact._poisson_chain``). ``hole``: None (``impact.deposition``'s partition), or for the
    anion the internal energy its photodetachment leaves at W (``ionisation_deposits``: W - EA less ``electron_energy``,
    0 under Params.detachment "jochims"; pahchem audit m7). ``k_escape``: ``kshell_escape`` (clean-up topic 7, E1)."""
    top = max(mol.charges)
    out = []
    for k in range(min(dz_max, max(top - z, 0)) + 1):
        zk = z + k
        hole = None
        if zk < 0:
            thr = float(state_threshold(mol, zk))
            e1 = np.where(E_PH > thr, E_PH - thr - electron_energy(mol, zk, params), 0.0)   # 0 where nothing ionises
            hole = lambda w, e1=e1: np.interp(w, E_PH, e1)                     # noqa: E731
        out.append((_ladder_ip(mol, zk), (lambda w, zk=zk: _yield(mol, min(zk, top), params, energy_ev=w)), hole,
                    kshell_escape(mol, zk, params)))
    return out


def escape_table(mol, z, params):
    """P[T, dz, E* bin] on ESCAPE_T_GRID: what an outgoing electron of each energy does to charge z on its way out,
    ``impact.escape_outcomes`` with ``impact.impact_collisions`` on the molecule (Bethe on its oscillator strengths, below
    ``impact.join_ev`` its photons' cross section ``Params.uv_cross_section``, pahchem audit m6; the polystyrene low-speed correction, Kim's binary-encounter scaling for slow electrons) and z's threshold and yield.
    A distant ionising collision leaves the photoionisation's mean hole (``photo.photoelectron_energy`` with
    ``Params.photoelectron_partition`` under ``Params.photoelectron_reference``), as the population's photons do (``Params.ionisation_heating``; "none", no E*,
    before 2026-11-04); close collisions keep the hole (``impact.deposition``). Cached per process under ``_escape_key``
    (``Population.prepare_escape`` keeps them on disk)."""
    key = _escape_key(mol, z, params)
    if key not in _ESCAPE_TABLES:
        ip = _ladder_ip(mol, z)
        y = lambda w: _yield(mol, z, params, energy_ev=w)               # noqa: E731
        ladder = impact_ladder(mol, z, params, ESCAPE_DZ_MAX)
        share = beb_ion_share(mol, params)
        rows = []
        for t in ESCAPE_T_GRID:
            f = None if share is None else share(float(t))
            chain = [(replace(impact.impact_collisions(impact.ELECTRON, float(t), mol.nc, mol.nh, z + k, ip_ev=ipk,
                                                       uv_model=params.uv_cross_section), ion_share=f), ipk, yk, hk, sk)
                     for k, (ipk, yk, hk, sk) in enumerate(ladder)]
            P, beyond = impact.escape_outcomes(chain[0][0], mol.nc, ip, y, de=ESCAPE_DE,
                                               e_max=float(HEAT_NODES_EV[-1]), dz_max=ESCAPE_DZ_MAX, chain=chain,
                                               partition=params.photoelectron_partition,
                                               reference_ev=photoelectron_reference(mol, params))
            if beyond > ESCAPE_BEYOND_TOL:
                raise ValueError(f"{mol.name} {z:+d}: an outgoing {t:.0f} eV electron leaves the outcome grid with P {beyond:.1e}")
            rows.append(P)
        _ESCAPE_TABLES[key] = np.array(rows)
    return _ESCAPE_TABLES[key]


def _escape_key(mol, z, params):
    """Key of ``escape_table`` (memory and disk): everything it depends on, as ``_cr_key``, so that populations differing
    in parameters it does not read (fission, C2H2 loss, cosmic rays, ...) share it."""
    h = hashlib.sha1(f"escape{ESCAPE_VERSION}".encode() + physics_salt())
    w = impact.w_grid()
    for v in (mol.nc, mol.nh, z, tuple(sorted(mol.ionisation_ev.items())), photoelectron_reference(mol, params),
              ESCAPE_T_GRID, ESCAPE_DE, ESCAPE_DZ_MAX, HEAT_NODES_EV, photo.PARTITION_NODES, photo.PHOTOELECTRON_PARTITION,
              photo.uv_model_key(params.uv_cross_section, params.nir_ions), params.photoelectron_partition, _collision_constants(),
              *_ion_share_key(mol, params)):
        _feed(h, v)
    for ip, y, hole, esc in impact_ladder(mol, z, params, ESCAPE_DZ_MAX):   # every state its collisions ionise through
        _feed(h, ip)
        _feed(h, np.asarray(esc(w), dtype=float))
        _feed(h, np.asarray(y(w), dtype=float))
        if hole is not None:
            _feed(h, np.asarray(hole(w), dtype=float))
    return h.hexdigest()[:20]


def _build_escape(job):
    return escape_table(*job)


def _log_t_weights(t_ev):
    """(collide, i, w): whether each energy is on ESCAPE_T_GRID (below its first node no collision is possible), and its
    neighbours i, i+1 and weight w of linear interpolation in ln T there. Energies above the grid are an error."""
    t = np.asarray(t_ev, dtype=float)
    if np.any(t > ESCAPE_T_GRID[-1]):
        raise ValueError(f"outgoing electron of {t.max():.0f} eV above ESCAPE_T_GRID")
    collide = t >= ESCAPE_T_GRID[0]
    lt = np.log(ESCAPE_T_GRID)
    x = np.log(np.where(collide, t, ESCAPE_T_GRID[0]))
    i = np.minimum(np.searchsorted(lt, x, side="right") - 1, lt.size - 2)   # x = the last node: its lower interval
    return collide, i, (x - lt[i]) / (lt[i + 1] - lt[i])


def _node_split(e_ev):
    """S[bin, node]: E* bin centres split between the neighbouring HEAT_NODES_EV keeping the mean (all inside the nodes)."""
    nodes = HEAT_NODES_EV
    if e_ev.min() < nodes[0] or e_ev.max() > nodes[-1]:
        raise ValueError("E* outside the heat nodes")
    j = np.minimum(np.searchsorted(nodes, e_ev, side="right") - 1, nodes.size - 2)
    w = (e_ev - nodes[j]) / (nodes[j + 1] - nodes[j])
    S = np.zeros((e_ev.size, nodes.size))
    S[np.arange(e_ev.size), j] = 1.0 - w
    S[np.arange(e_ev.size), j + 1] = w
    return S


def _convolve(a, b):
    """Linear 2-D convolution of non-negative (dz, E*) distributions on their full support, a.shape + b.shape - 1 along
    each axis (nothing is cut); FFT round-off below 0 is set to 0 after checking it is round-off (``impact.FFT_ROUND_OFF``)."""
    shape = (a.shape[0] + b.shape[0] - 1, a.shape[1] + b.shape[1] - 1)
    full = np.fft.irfft2(np.fft.rfft2(a, s=shape) * np.fft.rfft2(b, s=shape), s=shape)
    if full.min() < -impact.FFT_ROUND_OFF * max(full.max(), 1e-300):
        raise ValueError("convolution negative beyond round-off")
    return np.maximum(full, 0.0)


#: photon grid of the K-shell rates [eV]: the measured edge from its first point (282.1 eV), then to 10 keV
K_GRID = np.unique(np.concatenate([np.arange(282.0, 320.0 + 1e-9, 0.05), np.geomspace(320.0, 1e4, 400), [K_IONISATION_EV]]))


def sigma_kshell(nc, params, energy_ev):
    """The C 1s part of the state's cross section [cm^2]: the library's (``uvlib.sigma_k_shell``, the measured edge when its
    anchors carry it) for the Octopus models, N_C times Verner's atomic C 1s for the others."""
    if str(params.uv_cross_section).startswith("octopus_library"):
        from pycalima.pahchem import uvlib
        return uvlib.sigma_k_shell(nc, energy_ev)
    from pycalima.models.dust_charge import wdb06_atomic
    return nc * wdb06_atomic.photoionisation_cross_section("C", "1s", np.asarray(energy_ev, dtype=float))


def _ladder_ip(mol, z):
    """IP(z) [eV] on the cold-limit ladder, continued past the top state with its last step (with ``Molecule.ladder_rule``
    "dft" its last DFT step, plus the calibration of min(z, 2), as ``extend_ladder``)."""
    top = max(mol.charges)
    if z <= top:
        return float(state_threshold(mol, z))
    if mol.ladder_rule == "dft":
        s = _extension_shift
        step = float(state_threshold(mol, top)) - s(mol, top) - _dft_threshold(mol, top - 1)
        return float(state_threshold(mol, top)) - s(mol, top) + (z - top) * step + s(mol, z)
    step = float(state_threshold(mol, top)) - float(state_threshold(mol, top - 1))
    return float(state_threshold(mol, top)) + (z - top) * step


def _photoelectron(mol, z, params, energy_ev):
    """(pe, free, e_k, depth): the probability a C 1s photoelectron of charge z escapes at each energy, whether it leaves
    from the continuum (above the edge), the edge E_K(z) [eV] and the Coulomb window's depth D [eV] (``kshell_branching``)."""
    E = np.asarray(energy_ev, dtype=float)
    ip = _ladder_ip(mol, z)
    e_k = K_IONISATION_EV + ip - float(mol.ionisation_ev[0])
    depth = max(z + 1, 0) * (_ladder_ip(mol, z + 1) - ip)
    free = E >= e_k
    in_window = ~free & (E >= e_k - depth) if depth > 0 else np.zeros_like(free)
    u = (e_k - E[in_window]) / depth if depth > 0 else np.zeros(0)
    if params.coulomb_escape == "none":
        bound = np.ones_like(u)
    elif params.coulomb_escape == "window":
        bound = 1.0 / (1.0 + (photo.ESCAPE_DEPTH / u) ** 1.5)          # u > 0 inside the window
    else:
        bound = np.zeros_like(u)
    pe = free.astype(float)
    pe[in_window] = bound
    return pe, free, e_k, depth


def kshell_branching(mol, z, params, energy_ev):
    """(P[0..3] of dz per C 1s absorption on ``energy_ev``, E_K(z) [eV], depth D [eV]).

    The 1s electron lands at E' = E - E_K(z), E_K(z) = K_IONISATION_EV + IP(z) - IP(0) (the core level shifts with the charge as the
    valence does). Above 0 it escapes. In the Coulomb window, -D <= E' < 0 with D = (z+1) times the ion's IP step, it is bound
    and escapes as the valence electrons do there (``Params.coulomb_escape``: all with "none", 1 / (1 + (u_c/u)^1.5) with
    "window", none with "y2"). Below the window (the 1s -> pi* resonances) it stays. The hole then fluoresces (K_FLUORESCENCE)
    or Auger-decays, ejecting one electron or two (K_DOUBLE_AUGER). dz counts the escaping electrons, before the outgoing
    electrons' collisions (``kshell_rates``)."""
    pe, _, e_k, depth = _photoelectron(mol, z, params, energy_ev)
    w, f = K_FLUORESCENCE, K_DOUBLE_AUGER
    P = np.array([(1 - pe) * w, pe * w + (1 - pe) * (1 - w) * (1 - f), pe * (1 - w) * (1 - f) + (1 - pe) * (1 - w) * f,
                  pe * (1 - w) * f])
    return P, e_k, depth


def _escape_mix(tab, t_ev, weights):
    """sum_E weights(E) P(T(E)): the outgoing-electron outcome of ``escape_table`` mixed over energies ``t_ev`` with
    ``weights`` (no collision, P = delta(0, 0), for those below ESCAPE_T_GRID)."""
    collide, i, w = _log_t_weights(t_ev)
    wt = np.asarray(weights, dtype=float)
    node = np.zeros(ESCAPE_T_GRID.size)
    np.add.at(node, i[collide], (wt * (1.0 - w))[collide])
    np.add.at(node, i[collide] + 1, (wt * w)[collide])
    out = np.tensordot(node, tab, axes=1)
    out[0, 0] += float(wt[~collide].sum())
    return out


def kshell_rates(mol, z, params, field1):
    """C 1s absorption by charge z in ``field1`` (G0 = 1): (k[j - 1] [s^-1] for dz = j = 1 ... J on K_GRID, k_node[j - 1, i]
    the same with the product's extra heat on HEAT_NODES_EV[i], the over-count in the valence rate (the 1s absorption on E_PH
    that k_up counts as one ionisation at the valence yield), the electrons' power [eV s^-1], the power absorbed above E_PH's
    top [eV s^-1]).

    Per absorption (``kshell_branching``): the photoelectron, at E - E_K(z), escapes from the continuum above the edge,
    escapes slowly (~0 eV) from the Coulomb window as ``Params.coulomb_escape`` says, or stays below it; the hole fluoresces
    or Auger-decays with one electron or two. Each branch has its own Auger energy, so that the absorbed photon is
    accounted for (clean-up topic 3, D-1; until then every branch took the free one, which created E_K - E per window
    event and gave the stay branch a second charge's IP):
    - free: one electron at e_a1 = E_K - IP(z) - IP(z+1) - K_AUGER_EXCITATION_EV, or two sharing e_a1 - IP(z+2);
    - window: the bound photoelectron's E - E_K (< 0) taken from the Auger electron, e_a1 - (E_K - E), or two sharing
      that less IP(z+2);
    - stay (1s -> pi*, one charge fewer): one at E - IP(z) - K_AUGER_EXCITATION_EV, or two sharing that less IP(z+1).
    Each outgoing electron collides on its way out on the table (``escape_table``) of the charge it leaves: the free
    photoelectron and the stay branch's Auger electron that of z + 1, the free and window branches' Auger electrons that of
    z + 2, both at most the top (clean-up topic 7, E2; before, every one took z + 2's): its extra charges and E* are
    convolved over the electrons, the photoelectron's and the window and stay Auger electrons' mixed over the spectrum
    first (a double Auger's two electrons from the mixture of their half energies: the means exact).
    The product keeps K_AUGER_EXCITATION_EV + E*; the fluorescence branch (0.3 %) is given the same, an overestimate for it
    (+0.2 % of the K absorbed power, the photon taking the rest).
    The electrons' power is what the absorbed photons leave after the fluorescence photons, the products' heat and the
    charges' ionisation energies on the ladder (R1: closed by construction; before, each collisional charge was priced at
    the IP of z+2)."""
    E = K_GRID
    tw = _trapezoid_weights(E)
    rate = sigma_kshell(mol.nc, params, E) * params.sigma_scale * field1.flux_on(E) * tw   # per K_GRID node [s^-1]
    pe, free, e_k, _ = _photoelectron(mol, z, params, E)
    ip = [_ladder_ip(mol, z + i) for i in range(3)]
    xk = K_AUGER_EXCITATION_EV
    e_a1 = e_k - ip[0] - ip[1] - xk
    w, f = K_FLUORESCENCE, K_DOUBLE_AUGER
    # the three branches: weights per K_GRID node [s^-1], (single, double) Auger energies [eV] per node
    branches = {"free": (rate * free, np.full_like(E, e_a1), np.full_like(E, e_a1 - ip[2])),
                "window": (rate * np.where(free, 0.0, pe), e_a1 - (e_k - E), e_a1 - (e_k - E) - ip[2]),
                "stay": (rate * (1.0 - pe), E - ip[0] - xk, E - ip[0] - ip[1] - xk)}
    branches = {name: tuple(v[r_b > 0.0] for v in (r_b, a1, a2)) for name, (r_b, a1, a2) in branches.items()}
    for name, (r_b, a1, a2) in branches.items():
        if np.any(a2 < 0.0):                     # >= 139 eV over the cold-limit ladders
            raise ValueError(f"C 1s Auger energy {a2.min():.1f} eV < 0 ({name}) for {mol.name} at {z:+d}: "
                             "thresholds inconsistent")
    top = max(mol.charges)
    tab1, tab2 = escape_table(mol, min(z + 1, top), params), escape_table(mol, min(z + 2, top), params)
    n_dz, n_e = tab2.shape[1], tab2.shape[2]
    t_photo = np.where(free, E - e_k, 0.0)

    def auger(r_b, a1, a2, tab):
        """[dz, E*] of the hole's decay per event of a branch: fluorescence (no electron), one electron, two; the
        electrons on ``tab``."""
        wt = r_b / r_b.sum()
        A = np.zeros((2 * n_dz + 1, n_e))
        A[0, 0] += w
        A[1:1 + n_dz] += (1 - w) * (1 - f) * _escape_mix(tab, a1, wt)
        d2 = _escape_mix(tab, 0.5 * a2, wt)
        A[2:] += (1 - w) * f * _convolve(d2, d2)[:, :n_e]
        return A

    # the photo part of each branch [dz, E*]: free photoelectrons collide (dz +1 and their outcome); window ones escape
    # (dz +1, ~0 eV); stay ones remain (dz 0)
    full = np.zeros((3 * n_dz + 1, 2 * n_e - 1))
    for name, (r_b, a1, a2) in branches.items():
        if r_b.sum() <= 0.0:
            continue
        M = np.zeros((n_dz + 1, n_e))
        if name == "free":
            M[1:] += _escape_mix(tab1, t_photo[free & (rate > 0.0)], r_b)
        else:
            M[int(name == "window"), 0] = float(r_b.sum())
        c = _convolve(M, auger(r_b, a1, a2, tab1 if name == "stay" else tab2))
        full[:c.shape[0], :c.shape[1]] += c
    total = float(full.sum())
    R = full[:, :n_e]
    beyond = 1.0 - float(R.sum()) / total if total > 0.0 else 0.0
    if beyond > ESCAPE_BEYOND_TOL:
        raise ValueError(f"{mol.name} {z:+d}: C 1s products beyond {HEAT_NODES_EV[-1]:.0f} eV of E* with P {beyond:.1e}")
    e_star = np.arange(n_e) * ESCAPE_DE
    k_node = R[1:] @ _node_split(e_star)              # [dz - 1, node]; dz = 0 changes no charge and is not followed
    k = k_node.sum(axis=1)
    # the electrons' power by subtraction (clean-up topic 3, R1): what is absorbed less the fluorescence photons (the rest
    # of each fluorescing branch), the products' K_AUGER_EXCITATION_EV + E* and the charges' work IP(z) ... IP(z+dz-1) on
    # the ladder (``_ladder_ip`` past the top). Until R1 each outgoing electron's collisional charges were priced at
    # IP(zp) (residual up to 5.7e-3 of the absorbed power, the gas heating overstated)
    ips = np.cumsum([_ladder_ip(mol, z + i) for i in range(k.size)])
    fluo = rate * w * (free * (e_k - ip[0] - xk) + np.where(free, 0.0, pe) * (E - ip[0] - xk) + (1.0 - pe) * E)
    power = float(np.sum(rate * E) - np.sum(fluo) - np.sum(k_node * (xk + HEAT_NODES_EV[None, :])) - np.sum(k * ips))
    hi = E > E_PH[-1]
    absorbed_hi = float(np.sum(np.where(hi, rate * E, 0.0)))
    s_ph = sigma_kshell(mol.nc, params, E_PH) * params.sigma_scale
    over = photo.ionisation_rate(field1, s_ph, _yield(mol, z, params), E_PH)
    return k, k_node, float(over), power, absorbed_hi


# -- cosmic rays (Params.cosmic_rays, Environment.zeta_cr; 2026-11-04) -----------------------------------------------
#: the charges a passage may add that are followed, and the E* grid of ``impact.passage_outcomes`` [eV]: to the top of
#: HEAT_NODES_EV, beyond which a product is "beyond" whatever the grid (clean-up topic 7, F-1: 512 eV before, the same
#: k_node, beyond and heat to 1e-12 and ~30 % slower; for the thermal ions since review finding 4, whose deposits in the
#: top cell went wholly beyond, +2-6 % of their beyond at 1e7 K)
CR_DZ_MAX, CR_DE_EV, CR_E_MAX_EV = 15, 1.0, 320.0


#: charges an emission-limited molecule's passages are followed past max(CR_DZ_MAX, top - z), so that D3's Cp_atoms
#: clause sees the charge-beyond products the grid holds (the rest beyond stay at N_C, an upper bound)
CR_DZ_PAST = 5


def _passage_dz(mol, z, params):
    """(dz_max, top - z or None) of a state's passages: CR_DZ_MAX, or for a molecule whose step past the top emits
    (``impact.coulomb_channel`` "em", ``Population._routed``) max(CR_DZ_MAX, top - z) + CR_DZ_PAST and its top - z."""
    top = max(mol.charges)
    em = (params.fission and top == impact.coulomb_limit(mol.nc, params.disruption)
          and impact.coulomb_channel(mol.nc, params.disruption) == "em")
    d = max(CR_DZ_MAX, top - z) + CR_DZ_PAST if em else CR_DZ_MAX
    return d, (top - z if em else None)


def cr_passages(mol, z, params, protons="L", n_h2=None):
    """Cosmic-ray passages through charge z in the unscaled shape ``cosmic_rays.projectile_spectra(protons, n_h2)`` (n_h2
    ``cosmic_rays.STANDARD_COLUMN`` by default; the population blends L and H per zeta, ``cosmic_rays.blend_weights``):
    (k_node[dz, node] [s^-1] for dz = 0 ... CR_DZ_MAX with the product's E* on HEAT_NODES_EV, split keeping the mean;
    the rate of passages beyond them, E* above the top node or more than CR_DZ_MAX charges; the heat deposited inside
    [eV s^-1]). ``impact.passage_spectrum`` on the molecule's oscillator strengths (below ``impact.join_ev`` its photons'
    cross section ``Params.uv_cross_section``, pahchem audit m6), Poisson collisions per passage, each
    distant ionisation leaving the photons' mean hole (``Params.photoelectron_partition``), with z's threshold and yield."""
    from pycalima.pahchem import cosmic_rays

    ip = _ladder_ip(mol, z)
    y = lambda w: _yield(mol, z, params, energy_ev=w)                   # noqa: E731
    spectra = cosmic_rays.projectile_spectra(protons, cosmic_rays.STANDARD_COLUMN if n_h2 is None else n_h2)
    share = beb_ion_share(mol, params)
    d, top_dz = _passage_dz(mol, z, params)
    ps = impact.passage_spectrum(mol.nc, mol.nh, z, ip, spectra, y, de=CR_DE_EV,
                                 e_max=CR_E_MAX_EV, dz_max=d, partition=params.photoelectron_partition,
                                 ladder=impact_ladder(mol, z, params, d), uv_model=params.uv_cross_section,
                                 reference_ev=photoelectron_reference(mol, params),
                                 ion_share=None if share is None else (lambda p, t: share(t) if p.is_electron else None))
    return _passage_nodes(ps, mol.nc, lambda e, n: passage_destruction(mol, z, params, e, n), top_dz)


#: the routings of ``Params.passage_multifragmentation`` (``passage_destruction``)
PASSAGE_ROUTINGS = ("fragmentation_chain", "chabot20", "grid_top", "hybrid")
#: the lowest E* [eV] a passage's product is destroyed at under "fragmentation_chain" (opt-in, D2b(iv); the default
#: "grid_top" routes nothing inside the grid, an underestimate above ~50 eV; the routing is under study, U49)
PASSAGE_FC_MIN_EV = 30.0
#: FragmentationChain's E* step [eV] for ``passage_destruction``
PASSAGE_FC_DE_EV = 0.5


def passage_fc_channels(nh):
    """The loss channels of ``passage_destruction``'s FragmentationChain (those of ``check_cr_impact`` and of topic 7's
    A3(ii)): H (4.41 eV, 12 J/K/mol, N_H paths), H2 (4.58 eV, 40 J/K/mol) and Micelotta+10b's C2 (4.6 eV, 41.84
    J/K/mol). Micelotta's comparison set, not topic 6's barriers (the population's own C2H2 and bare-skeleton channels,
    which move C_FC = 1 from ~17 to ~49 eV on C24H12, A3(ii)-bis); which set, and whether this routing, is under study
    (UNRESOLVED U49). "fragmentation_chain" is opt-in."""
    return (impact.Channel("H", 4.41, 12.0, float(nh), 3050.0, 0, 1), impact.Channel("H2", 4.58, 40.0, 2.0, 3050.0, 0, 2),
            impact.Channel("C2", 4.6, 41.84, 1.0, 1600.0, 2, 0))


def passage_fc_carbon(mol, z, params, e):
    """C_FC(E*) on ``e`` [eV]: ``impact.FragmentationChain``'s expected carbon loss of charge z (its modes and scaled
    Einstein A; the daughters keep them, FragmentationChain's assumption), its H loss at most N_H (H4). Not capped at
    N_C: the carbon channel is not depleted (a known limit, clean-up topic 7, A3(ii))."""
    key = ("passage_fc", z, params)
    if key not in mol._cache:
        sp = mol.species[z]
        spec = SimpleNamespace(freqs_cm=sp.freqs_cm, einstein_a=_einstein_a(sp, params), nh=mol.nh)
        fc = impact.FragmentationChain(spec, passage_fc_channels(mol.nh), e_max_ev=CR_E_MAX_EV,
                                       de_ev=PASSAGE_FC_DE_EV, nh=mol.nh)
        mol._cache[key] = (fc.e, fc.lost(fc.e)[0])
    ef, c = mol._cache[key]
    return np.interp(e, ef, c)


# -- "hybrid" (clean-up topic 7-R, phase 2; opt-in): the population's own loss chain, multifragmentation above it ----
#: the multifragmentation switch, "H first" (UNRESOLVED U50, the user's decision of 2026-12-21 after LIT SIZE A5-A8):
#: large PAHs lose their H first (Zhen+14, N_C >= 60; Berne & Tielens 12), then the bare skeleton breaks at C60's
#: 1.3 eV per C (routing phase 1 T4: range 1.15-1.5): C60+'s onset of small fragments, ~80 eV (Campbell+96, quoted by
#: Martin+08 p. 8). Charged C60 starts lower: Martin+08 measure the C60^4+ onset at 40 eV of internal energy (0.67 eV
#: per C) and find no 4+/5+ difference; Qian+13 (p. 4) give the onsets of the AD -> MF transition as 72 eV (3+) and 55
#: eV (4+), ending at 135 and 109 eV. The switch here is charge-independent: a known limitation (for q >= 2 products
#: 1.3 is an upper estimate of the onset). The switch is a condition on E' = E* - H(E*)
#: (E0_H + PASSAGE_MF_H_KE_EV), the E* left once the chain's H are lost: it opens at E' = E1 = PASSAGE_MF_EV_PER_C N_C
#: [eV] and is full at PASSAGE_MF_WINDOW E1, linear in ln E' between (C60's transition spreads over 80-240 eV, a factor
#: 3). H-rich large molecules switch near 1.3 N_C + 5.4 N_H (C96H24 ~254 eV); small ones, whose chain loses C before
#: the H are gone, earlier. No PAH data above ~40 eV: for large PAHs an extrapolation (confidence B for the form, C for
#: 1.3)
PASSAGE_MF_EV_PER_C = 1.3
PASSAGE_MF_WINDOW = 3.0
#: Chabot+20 eq. 12's mean energy per fragment [eV]: their C60 value (the vaporisation heat of bulk carbon). It fits
#: C60's mean large-fragment size below 100 eV (10-20 % low) and is 2x low at 250 eV, where 10 eV fits (their Fig. 8);
#: on PAHs smaller values fit (5-6 eV: Chabot+20's fit of eq. 12 to Lawicki+11's He2+ coronene fragments, not a value
#: stated in Lawicki+11). 7.4 lies between the two
#: and holds where the routed products lie: the passages' E* spectra fall steeply, most products being below 100 eV
PASSAGE_MF_BOND_EV = 7.4
#: the kinetic energy each lost H carries away [eV]: with the H-loss barrier (``Params.h_even``), the E* per H lost that
#: eq. 12 does not see (LIT 7-R Q5: N_H (4.4 + ~1) eV; Chabot's skeletons are bare)
PASSAGE_MF_H_KE_EV = 1.0
#: (a [eV], b [eV], N_ref) of the C2H2+ charge-separation channel (``Params.passage_charge_separation``), q >= 2:
#: max(0, a - b q sqrt(N_ref / N_C)), through Huo+22 (PRA 106, 063104) Fig. 7c's coronene dissociation energies, 7.0 eV
#: at q 2 and 3.8 eV at q 3 (0.6 eV at q 4, where they have 1.0), with the charge over the disc's radius, q / sqrt(N_C),
#: as ``impact.FISSION_BARRIER``'s Coulomb lowering: a lower bound, E0 is its maximum with that barrier law
#: (``charge_separation_barrier``, U51). The transition state is the molecule's neutral-fragment C2H2 one (the z >= 2 dS of ``Params.c2h2_peri`` / ``c2h2_loss``'s dS,
#: PASSAGE_CS_DS without one), degeneracy 1: an assumption too
PASSAGE_CS_BARRIER = (13.4, 3.2, 24.0)
PASSAGE_CS_DS = 53.6
#: the IR cascade's bin [cm^-1] of the hybrid chain's survival (``FragmentationChain``'s)
PASSAGE_HYBRID_DE_CM = 100.0


def charge_separation_barrier(nc, q):
    """E0 [eV] of the C2H2+ charge separation at charge q >= 2: the larger of PASSAGE_CS_BARRIER's law, max(0, 13.4 -
    3.2 q sqrt(24 / N_C)), and Holm+11's barrier law ``impact.fission_barrier`` (6.30 - 2.88 q / sqrt(N_C), the proton
    emission's).

    UNRESOLVED U51, the user's decision of 2026-12-21 after LIT SIZE B2-B5: the first law was fitted to Huo+22's
    adiabatic dissociation energies for coronene (q 2-3: 7.0, 3.8 eV), a lower bound on the barrier (the transition
    state lies above the products). Alone it reached 0 far below the top charge for large N_C (C216 from q 13, top 29).
    The barrier law 6.30 - 2.88 q / sqrt(N_C) is our fit to Holm+11 Fig. 7's H+ (proton-emission) barriers, not
    printed there; it vanishes near q = 2.2 sqrt(N_C), just above the top. Coronene: 7.0 / 4.54 / 3.95 eV at q 2 / 3 /
    4. Confidence C for the form, D beyond N_C 24 and q > 5. Still opt-in (``Params.passage_charge_separation``).

    What the papers say about it (topic 7 papers check; recorded, not changed): Holm+11's only C2H2+ transition state
    (naphthalene, Fig. 6) lies 0.45 / 2.4 eV below the law at q = 4 / 5; Holm+11 Table V gives coronene's C2H2+
    dissociation energy as 7.6 eV at q = 2 (Huo's law: 7.0); Martin+12 (p. 4, Table I) find that anthracene^2+ loses
    C2H2+ at ~4 eV more mean energy than neutral C2H2 (14.3 against 10.4 eV), and C2H2+ is only 15 % of its fission
    products (C3H3+, C4H3+ larger), so the barrier here (5.0 eV at q = 2, N_C = 14) may be low."""
    a, b, n_ref = PASSAGE_CS_BARRIER
    return max(0.0, a - b * float(q) * np.sqrt(n_ref / float(nc)), float(impact.fission_barrier(nc, q)))


def _hybrid_members(mol, q0, params):
    """The hybrid chain's graph for a product of charge q0: (channel specs [(Channel, kind, form, A or dS, terminal,
    booked)], members [(kind, [(channel index, path degeneracy, member reached)])]). Member b (N_H + 1) + h is the
    member with h H lost at charge q0 - b; b runs to charge 0 (proton emission and charge separation lower it by one;
    q0 <= 0 has one block). The channels are the population's:

    - h < N_H, on the ladder: H with ``_h_values`` (h_even / h_odd by parity, degeneracy the member's N_H or 1), H2
      (``Params.h2``, degeneracy 2) where the basis ladder has it (an even number lost, N_H > the solo H), and
      ``loss_extras``' "C2H2" (end ring or pericondensed by structure and charge; none for q <= 0) and "Hp" (to charge
      q - 1); with ``Params.passage_charge_separation`` C2H2+ (q >= 2, ``charge_separation_barrier``, to q - 1);
    - h = N_H, the bare skeleton: ``bare_channels`` (C, C2, C3 lost, the member unchanged: the carbon channels are not
      depleted; "fold" ends the chain).

    "booked": the channels the population itself counts on a product it keeps (the first event's C2H2 of its response;
    the bare channels of a molecule without H), ``passage_hybrid``."""
    nh, per = mol.nh, mol.nh + 1
    qs = list(range(q0, -1, -1)) if q0 >= 1 else [q0]
    index, specs, members = {}, [], []

    def chan(key, ch, kind, form, par, terminal=False, booked=False):
        if key not in index:
            index[key] = len(specs)
            specs.append((ch, kind, form, par, terminal, booked))
        return index[key]

    cata = mol.edges.get("quartet", 0) > 0
    # the q >= 2 channel's dS (C2H2_PERI_DICATION's under "dft")
    own = params.c2h2_loss if cata else c2h2_peri_channel(mol.nc, 2, params.c2h2_peri)
    ds_cs = float(own[-1]) if own is not None else PASSAGE_CS_DS
    for b, q in enumerate(qs):
        for h in range(per):
            n_h, m, row = nh - h, b * per + h, []
            if n_h == 0:
                for name, n, form, a, e0 in bare_channels(mol, params):
                    c = chan(("bare", name), impact.Channel(name, e0, a if form != "ilt" else 0.0, 1.0, 1600.0, n, 0),
                             "bare", form, a, terminal=(name == "fold"), booked=(nh == 0 and n > 0))
                    row.append((c, 1.0, m))
                members.append(("bare", row))
                continue
            (e0, ds), deg = _h_values(n_h, params.h_even, params.h_odd, nh % 2 == 1)
            row.append((chan(("H", e0, ds), impact.Channel("H", e0, ds, 1.0, 3050.0, 0, 1), "ladder", "rrkm", ds),
                        float(deg), m + 1))
            if h % 2 == 0 and n_h >= 2 and n_h > mol.edges.get("solo", 0):
                e0, ds = params.h2
                row.append((chan(("H2",), impact.Channel("H2", e0, ds, 1.0, 3050.0, 0, 2), "ladder", "rrkm", ds),
                            2.0, m + 2))
            for name, e0, ds, deg, coord in loss_extras(mol, q, n_h, params):
                if name == "C2H2":
                    c = chan(("C2H2", e0, ds, coord), impact.Channel("C2H2", e0, ds, 1.0, coord, 2, 2), "ladder", "rrkm",
                             ds, booked=True)
                    row.append((c, float(deg), m + 2))
                elif name == "Hp":
                    c = chan(("Hp", e0, ds, coord), impact.Channel("Hp", e0, ds, 1.0, coord, 0, 1), "ladder", "rrkm", ds)
                    row.append((c, float(deg), m + per + 1))
            if params.passage_charge_separation and q >= 2 and n_h >= 2:
                e0 = charge_separation_barrier(mol.nc, q)
                c = chan(("C2H2+", e0, ds_cs), impact.Channel("C2H2+", e0, ds_cs, 1.0, 1600.0, 2, 2), "ladder", "rrkm",
                         ds_cs)
                row.append((c, 1.0, m + per + 2))
            members.append(("ladder", row))
    return specs, members


def _hybrid_k(freqs, spec, energy_ev):
    """k(E) [s^-1] of one hybrid channel (degeneracy 1) on ``freqs``: RRKM with Whitten-Rabinovitch counts, or the
    inverse-Laplace form A rho(E - E0) / rho(E) of ``bare_channels``' "ilt" (Leger+89 eq. 8), both as
    ``impact.FragmentationChain``'s."""
    ch, _, form, a, *_ = spec
    if form != "ilt":
        return impact.rrkm_whitten_rabinovitch(freqs, ch, energy_ev)
    E = np.maximum(np.asarray(energy_ev, dtype=float), 1e-3) * dos.CM_PER_EV
    e0 = ch.e0_ev * dos.CM_PER_EV
    lr = dos.whitten_rabinovitch(freqs, E)[1]
    lr0 = dos.whitten_rabinovitch(freqs, np.maximum(E - e0, 1e-3))[1]
    return np.where(E > e0, a * np.exp(lr0 - lr), 0.0)


def passage_hybrid_chain(mol, q, params):
    """``impact.MemberChain`` of a passage's product of charge q (``_hybrid_members``' graph), on 0 ... CR_E_MAX_EV at
    PASSAGE_FC_DE_EV, cached on the molecule per (q, params). Rates, survival and kinetic release: the ladder's on the
    charge-q state's modes and scaled Einstein A (its daughters keep them, ``FragmentationChain``'s assumption, at every
    charge the chain reaches), the bare skeleton's on ``bare_species(mol, q)``'s. A member's survival is its channel
    set's IR cascade (``energy_me.CascadeModel.photon_yields``, to CR_E_MAX_EV) at the path degeneracies of the first
    member holding that set (the most H; its branching takes its own); no recurrent fluorescence. ``first``: the
    "booked" channels."""
    key = ("passage_hybrid", q, params)
    if key not in mol._cache:
        specs, members = _hybrid_members(mol, q, params)
        e = np.arange(0.0, CR_E_MAX_EV + 0.5 * PASSAGE_FC_DE_EV, PASSAGE_FC_DE_EV)
        sp, bsp = mol.species[q], bare_species(mol, q)
        modes = {"ladder": (np.asarray(sp.freqs_cm, dtype=float), _einstein_a(sp, params)),
                 "bare": (np.asarray(bsp.freqs_cm, dtype=float), _einstein_a(bsp, params))}
        cms = {kind: energy_me.CascadeModel(f_, a_, e_max_cm=e[-1] * dos.CM_PER_EV, de_cm=PASSAGE_HYBRID_DE_CM)
               for kind, (f_, a_) in modes.items() if any(mk == kind for mk, _ in members)}
        k = np.array([_hybrid_k(modes[s[1]][0], s, e) for s in specs])
        kc = {kind: np.array([_hybrid_k(modes[kind][0], s, cm.energy_cm / dos.CM_PER_EV) if s[1] == kind else
                              np.zeros(cm.n) for s in specs]) for kind, cm in cms.items()}
        kts = {}
        for kind, (f_, _) in modes.items():
            log_rho = dos.whitten_rabinovitch(f_, np.maximum(e, 1e-3) * dos.CM_PER_EV)[1]
            with np.errstate(divide="ignore", invalid="ignore"):
                kt = 1.0 / (np.gradient(log_rho, e * dos.CM_PER_EV) * dos.CM_PER_EV)
            kts[kind] = np.nan_to_num(kt, nan=0.0, posinf=0.0, neginf=0.0)
        n_c, n_m = len(specs), len(members)
        scale, enabled, dest = np.zeros((n_c, n_m)), np.zeros((n_c, n_m), bool), np.zeros((n_c, n_m), int)
        dest[:] = np.arange(n_m)[None, :]
        p_diss, kt = np.zeros((n_m, e.size)), np.zeros((n_m, e.size))
        sets = {}
        for m, (kind, row) in enumerate(members):
            for c, deg, d in row:
                scale[c, m], enabled[c, m], dest[c, m] = deg, True, d
            kt[m] = kts[kind]
            sk = (kind, tuple(sorted(c for c, _, _ in row)))
            if sk not in sets:
                cm = cms[kind]
                tot = sum((deg * kc[kind][c] for c, deg, _ in row), np.zeros(cm.n))
                y = np.clip(cm.photon_yields({"all": tot})["all"], 0.0, 1.0) if row else np.zeros(cm.n)
                sets[sk] = np.interp(e, cm.energy_cm / dos.CM_PER_EV, y)
            p_diss[m] = sets[sk]
        mol._cache[key] = impact.MemberChain(e, [s[0] for s in specs], k, scale, enabled, dest, p_diss, kt,
                                             terminal=[s[4] for s in specs], first=[s[5] for s in specs])
    return mol._cache[key]


def _hybrid_warm(states, params):
    """Build ``passage_hybrid_chain`` of every product charge of ``states`` [(mol, z)] (z ... min(top, z + CR_DZ_MAX))
    in this process, under "hybrid", before the passages go to worker processes (``_light`` sends them along): else
    each job rebuilds the chains of its products (C216H36: ~30 per state, ion and temperature)."""
    if params.passage_multifragmentation != "hybrid":
        return
    for mol, z in states:
        for q in range(z, min(max(mol.charges), z + CR_DZ_MAX) + 1):
            passage_hybrid_chain(mol, q, params)


def _light(mol, params):
    """A copy of ``mol`` for a worker process: no bases, only its hybrid chains under ``params`` (``_hybrid_warm``;
    ``impact.MemberChain`` keeps member 0's curves only, a few kB each)."""
    return replace(mol, _cache={k: v for k, v in mol._cache.items()
                                if isinstance(k, tuple) and len(k) == 3 and k[0] == "passage_hybrid" and k[2] == params})


def passage_hybrid(mol, q, params, e):
    """(P_dest, C, p_1, c_1) on ``e`` [eV] of a passage's product of charge q under "hybrid": the probability that it
    is destroyed (a C lost, or the bare skeleton folds: ``impact.MemberChain.p_destroyed``), its expected carbon loss,
    and the probability that its first loss is one the population books on a product it keeps, with that loss's carbon
    (``passage_hybrid_chain``'s ``p_first``, ``c_first``: 2 p_1 for the C2H2 of a molecule with H, the C, C2, C3 of the
    bare channels without).

    Multifragmentation ("H first", smoothed; PASSAGE_MF_EV_PER_C, PASSAGE_MF_WINDOW): on E' = E* - H(E*) (E0_H +
    PASSAGE_MF_H_KE_EV), the E* left once the chain's H(E*) are lost (made non-decreasing in E* by a running maximum,
    since H(E*) can rise faster than one per E0_H + PASSAGE_MF_H_KE_EV), a weight w(E') = 0 up to E1 =
    PASSAGE_MF_EV_PER_C N_C, 1 from PASSAGE_MF_WINDOW E1, linear in ln E' between. Then

        P = P_dest + w (1 - P_dest),   C = C_chain + w max(0, C_12 - C_chain)  (capped at N_C)

    with ``passage_hybrid_chain``'s P_dest and C_chain, and C_12 Chabot+20 eqs. 12-15's carbon on E': N_f = E'/E_bond
    (5/6)(1 - q / N_C) fragments (q at most the top: eq. 13's Coulomb fragments are none), half of them C2 and half
    sharing the rest, the carbon outside the largest: N_f for N_f <= 2 and N_C - 2 (N_C - N_f) / N_f above. The
    sequential losses are a floor. At the ramp's end E' = 3.9 N_C, so C_12 >> 1: no product counts as destroyed with
    less than one carbon lost (the 1.3 (N_C + N_H) switch of phase 2 had such bands, review P2 R2). Basis: LIT SIZE
    A5-A8 (H first supported for N_C >= 60, Zhen+14; the skeleton at C60's 1.3 eV per C); no PAH data above ~40 eV, so
    for large PAHs an extrapolation."""
    ch = passage_hybrid_chain(mol, q, params)
    e = np.asarray(e, dtype=float)
    nc = float(mol.nc)
    ep = np.maximum.accumulate(np.maximum(ch.e - ch.hydrogen * (params.h_even[0] + PASSAGE_MF_H_KE_EV), 0.0))
    e1 = PASSAGE_MF_EV_PER_C * nc
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.clip(np.log(np.maximum(ep, 1e-300) / e1) / np.log(PASSAGE_MF_WINDOW), 0.0, 1.0)
    nf = ep / PASSAGE_MF_BOND_EV * (5.0 / 6.0) * (1.0 - q / nc)
    c12 = np.where(nf <= 2.0, nf, nc - 2.0 * (nc - nf) / np.maximum(nf, 2.0))
    p_all = np.minimum(1.0, ch.p_destroyed + w * (1.0 - ch.p_destroyed))     # (the chain's sum can exceed 1 by 1 ulp)
    c_all = np.minimum(nc, ch.carbon + w * np.maximum(0.0, c12 - ch.carbon))
    return (np.interp(e, ch.e, p_all), np.interp(e, ch.e, c_all), np.interp(e, ch.e, ch.p_first),
            np.interp(e, ch.e, ch.c_first))


def passage_destruction(mol, z, params, e, n_dz):
    """(P[dz, k], C[dz, k]) for a passage's product of charge z + dz with E* = e[k] (<= CR_E_MAX_EV): the probability
    that it is destroyed (``Params.passage_multifragmentation``; it then counts in "cr_beyond" / "hot_beyond") and the
    carbon it loses per product, the unconditional mean; None for "grid_top" (the default: no product inside the grid is
    destroyed, an underestimate above ~50 eV; the routing is under study, UNRESOLVED U49). Clean-up topic 7, H2-H3: under
    "fragmentation_chain" P = min(1, C_FC) and C = min(N_C, C_FC(E*)) (D3's "else <C_FC>": A3(ii) measured
    <C_FC> >= N_C / 2 only beyond the grid, which keeps N_C, ``_passage_nodes``); under "chabot20" C = N_C P (the
    molecule multifragments).

    Under "hybrid" (clean-up topic 7-R, phase 2) each product on its own charge q = z + dz, from ``passage_hybrid``'s
    P_dest, C, p_1 and c_1 at every E* (no floor; a fold counts in P_dest with no carbon). A product the population
    keeps still loses carbon by its own first event (its response's C2H2, 2 C, with probability ~p_1; the bare channels
    of a molecule without H), so that the total stays the chain's P_dest and C:

        P = (P_dest - p_1) / (1 - p_1)  clipped to [0, 1],   C = C_chain - c_1 (1 - P)  clipped to [0, N_C P]

    (p_1 the chain's, on Whitten-Rabinovitch counts, against the response's tilted Beyer-Swinehart ones: a few per cent
    apart; routing phase 1). Products past the molecule's top charge are not routed: the population's top-charge
    routing (``impact.coulomb_channel``: explosion, or emission back to the top) takes them, as under "grid_top", so
    that charge separation, proton emission and the Coulomb routing count no product twice."""
    route = params.passage_multifragmentation
    if route not in PASSAGE_ROUTINGS:
        raise ValueError(f"passage_multifragmentation must be one of {PASSAGE_ROUTINGS}, not {route!r}")
    if route == "grid_top":
        return None
    e = np.asarray(e, dtype=float)
    if route == "chabot20":
        q = z + np.arange(n_dz)[:, None]
        p = (e[None, :] >= impact.multifragmentation_energy(mol.nc, q)).astype(float)
        return p, mol.nc * p
    if route == "hybrid":
        P_, C_ = np.zeros((n_dz, e.size)), np.zeros((n_dz, e.size))
        for dz in range(min(n_dz, max(mol.charges) - z + 1)):
            pc, c, p1, c1 = passage_hybrid(mol, z + dz, params, e)
            with np.errstate(divide="ignore", invalid="ignore"):
                P_[dz] = np.clip(np.where(p1 < 1.0, (pc - p1) / (1.0 - p1), 1.0), 0.0, 1.0)
            C_[dz] = np.clip(c - c1 * (1.0 - P_[dz]), 0.0, float(mol.nc) * P_[dz])
        return P_, C_
    c = np.where(e >= PASSAGE_FC_MIN_EV, passage_fc_carbon(mol, z, params, e), 0.0)
    return (np.broadcast_to(np.minimum(1.0, c), (n_dz, e.size)),
            np.broadcast_to(np.minimum(float(mol.nc), c), (n_dz, e.size)))


def _routing_key(mol, z, params):
    """What ``passage_destruction`` reads, for the passage keys."""
    route = params.passage_multifragmentation
    if route == "chabot20":
        return (route, impact.MULTIFRAGMENTATION_C60)
    if route == "fragmentation_chain":
        sp = mol.species[z]
        return (route, PASSAGE_FC_MIN_EV, PASSAGE_FC_DE_EV, tuple(passage_fc_channels(mol.nh)),
                np.asarray(sp.freqs_cm, dtype=float), np.asarray(_einstein_a(sp, params), dtype=float))
    if route == "hybrid":
        from pycalima.pahchem.baseline import CARBON_LOSS

        top = max(mol.charges)
        form, frags = CARBON_LOSS[params.carbon_loss]
        out = [route, PASSAGE_MF_EV_PER_C, PASSAGE_MF_WINDOW, PASSAGE_MF_BOND_EV, PASSAGE_MF_H_KE_EV, PASSAGE_CS_BARRIER, PASSAGE_CS_DS,
               PASSAGE_HYBRID_DE_CM, PASSAGE_FC_DE_EV, impact.FISSION_BARRIER, IE_H_EV, BARE_FOLD, BARE_FOLD_MIN_NC,
               tuple(params.h_even), tuple(params.h_odd), tuple(params.h2), params.c2h2_loss,
               tuple(c2h2_peri_channel(mol.nc, q, params.c2h2_peri) or () for q in (1, 2)), params.fission, params.passage_charge_separation, form, tuple(sorted(frags.items())),
               mol.edges.get("quartet", 0), mol.edges.get("solo", 0), top,
               tuple(float(state_threshold(mol, q)) for q in range(0, top))]
        for q in range(z, min(top, z + CR_DZ_MAX) + 1):     # the products' charges: each chain's modes and rates
            for sp in (mol.species[q], bare_species(mol, q)):
                out += [np.asarray(sp.freqs_cm, dtype=float), np.asarray(_einstein_a(sp, params), dtype=float)]
        return tuple(out)
    return (route,)


class PassageNodes(NamedTuple):
    """``_passage_nodes``' books of one state's passages [s^-1, eV s^-1, C s^-1 per molecule or per unit density].

    The molecule's side: ``k_node[dz, node]`` (dz = 0 ... CR_DZ_MAX, the products it follows, E* on HEAT_NODES_EV),
    ``beyond`` (the passages that leave the library: E* past the grid's top, more than CR_DZ_MAX charges, or routed
    by ``Params.passage_multifragmentation``), ``heat`` (the E* of the products it follows), ``beyond_c`` (the carbon
    of the beyond passages but the charge-beyond ones of an emission-limited molecule) and ``past`` (those: their
    charges past the top, sum R max(0, z + dz - top), booked as C+ by the bare share, ``Population._beyond_carbon``).
    The gas's side (review 7-H, finding 1): ``gas_heat`` the E* and ``gas_k[dz]`` the rate by dz of the beyond passages
    whose E* and dz the grid knows (the routed products and the charge-beyond ones), which the gas spends whatever the
    molecule's fate: ``Population.gas_rates`` books their electrons and ionisation work as those of the followed
    passages (in the chain, or past its top), so both stand at every routing. The passages
    ``impact.passage_spectrum`` puts beyond its own grid (E* > CR_E_MAX_EV, or dz past its dz_max) are in neither
    gas book: their E* and dz are not known, and their rate bounds the error of lambda_coll and the electron source
    (low by at most that share: per ionising passage ~1e-12 for thermal electrons at 1e5-1e6 K, 3-4e-4 for cosmic
    rays, C24H12 and C54H18 at z 0; UNRESOLVED U48)."""

    k_node: np.ndarray
    beyond: float
    heat: float
    beyond_c: float
    past: float = 0.0
    gas_heat: float = 0.0
    gas_k: np.ndarray = None


#: the per-state scalars of ``PassageNodes`` the population stacks [s, slot], by stack name ("power" is its "heat")
STACK_FIELDS = {"beyond": "beyond", "beyond_c": "beyond_c", "power": "heat", "past": "past", "gas_heat": "gas_heat"}


def _gas_dz(zs):
    """The length of the stacked ``PassageNodes.gas_k`` [dz, s, slot] of a population over charges ``zs``: dz = 0 ...
    max(CR_DZ_MAX, top - z) + CR_DZ_PAST (``_passage_dz``)."""
    return CR_DZ_MAX + len(zs) + CR_DZ_PAST + 1


def _nodes_save(path, nodes, ko=None):
    """Store ``PassageNodes`` (and the ions' knock-outs) at ``path``, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **nodes._asdict(), **({} if ko is None else {f"ko_{x}": v for x, v in ko.items()}))
    os.replace(tmp, path)


def _nodes_load(d):
    """(``PassageNodes``, the knock-outs or None) of a file ``_nodes_save`` wrote."""
    nodes = PassageNodes(d["k_node"], *(float(d[f]) for f in PassageNodes._fields[1:-1]), d["gas_k"])
    ko = {x[3:]: float(d[x]) for x in d.files if x[:3] == "ko_"}
    return nodes, (ko or None)


def _passage_nodes(ps, nc, destroyed=None, top_dz=None):
    """``PassageNodes`` of ``impact.passage_spectrum``'s {projectile: Passages}: the products' E* on HEAT_NODES_EV (split
    keeping the mean) for dz <= CR_DZ_MAX, the rest beyond. ``destroyed``: a callable (e, n_dz) -> (P, C) or None
    (``passage_destruction``): P of the products inside goes to beyond, its heat with it, losing C carbon per product;
    the other passages beyond lose N_C each, an upper bound (D3), but the charge-beyond ones (dz > CR_DZ_MAX inside the
    E* grid) of an emission-limited molecule, ``top_dz`` = top - z given, which go to ``past`` (D3's Cp_atoms clause).
    The routed and charge-beyond products also go to the gas's books, ``gas_heat`` and ``gas_k``."""
    ps = [v for v in ps.values() if v is not None]
    if not ps:
        return PassageNodes(np.zeros((CR_DZ_MAX + 1, HEAT_NODES_EV.size)), 0.0, 0.0, 0.0, gas_k=np.zeros(CR_DZ_MAX + 1))
    e = ps[0].e
    R = sum(v.P for v in ps) * ps[0].de                                  # [dz, k] passages [s^-1]
    inside = e <= HEAT_NODES_EV[-1]
    dz = np.arange(R.shape[0])
    gas_k = np.zeros(R.shape[0])
    gone = gone_c = g_heat = past = 0.0
    if R.shape[0] > CR_DZ_MAX + 1:                    # charge-beyond products the grid holds (an emission-limited top)
        X = R[CR_DZ_MAX + 1:, inside]
        n = X.sum(axis=1)
        gone += float(n.sum())
        if top_dz is None:
            gone_c += float(nc) * float(n.sum())
        else:
            past = float(n @ np.maximum(dz[CR_DZ_MAX + 1:] - top_dz, 0))
        g_heat += float((X * e[inside]).sum())
        gas_k[CR_DZ_MAX + 1:] += n
        beyond_rest = float(R[CR_DZ_MAX + 1:, ~inside].sum())
        R = R[:CR_DZ_MAX + 1]
    else:
        beyond_rest = 0.0
    if destroyed is not None:
        PC = destroyed(e[inside], R.shape[0])
        if PC is not None:
            moved = R[:, inside] * PC[0]
            gone, gone_c = gone + float(moved.sum()), gone_c + float((R[:, inside] * PC[1]).sum())
            g_heat += float((moved * e[inside]).sum())
            gas_k[:R.shape[0]] += moved.sum(axis=1)
            R = R.copy()
            R[:, inside] -= moved
    k_node = R[:, inside] @ _node_split(e[inside])
    out = float(sum(v.beyond for v in ps)) + float(R[:, ~inside].sum()) + beyond_rest
    return PassageNodes(k_node, out + gone, float((R[:, inside] * e[inside]).sum()), float(nc) * out + gone_c,
                        past, g_heat, gas_k)


#: thermal electrons' kinetic energies [eV] from 1 eV (below which the model allows no collision: ESCAPE_T_GRID) to
#: HOT_T_SPAN kT, at HOT_N_T log-spaced points
HOT_T_SPAN, HOT_N_T = 40.0, 48


def hot_passages(mol, z, params, temperature_k):
    """Thermal electrons' passages through charge z per unit n_e [cm^-3] at ``temperature_k`` (Maxwellian,
    ``impact.maxwellian_flux``, focused on the PAH by its charge and the electron's image, ``impact.coulomb_focus``'s
    DS87 default since clean-up topic 7, I1): as ``cr_passages``."""
    kt = 8.617333262e-5 * float(temperature_k)
    t = np.geomspace(1.0, max(HOT_T_SPAN * kt, 10.0), HOT_N_T)
    ip = _ladder_ip(mol, z)
    y = lambda w: _yield(mol, z, params, energy_ev=w)                   # noqa: E731
    spectra = [(impact.ELECTRON, impact.maxwellian_flux(impact.ELECTRON, temperature_k, 1.0))]
    share = beb_ion_share(mol, params)
    d, top_dz = _passage_dz(mol, z, params)
    ps = impact.passage_spectrum(mol.nc, mol.nh, z, ip, spectra, y, t_grid={"e": t}, focus=True, de=CR_DE_EV,
                                 e_max=CR_E_MAX_EV, dz_max=d, partition=params.photoelectron_partition,
                                 ladder=impact_ladder(mol, z, params, d), uv_model=params.uv_cross_section,
                                 reference_ev=photoelectron_reference(mol, params),
                                 ion_share=None if share is None else (lambda p, tt: share(tt)))
    return _passage_nodes(ps, mol.nc, lambda e, n: passage_destruction(mol, z, params, e, n), top_dz)


def hot_ion_passages(mol, z, temperature_k, ion, params=Params()):
    """Thermal ions ``ion`` (a name of ``chemistry.IONS``, its charge the count of "+") through charge z per unit ion
    density [cm^-3] at ``temperature_k``: ``impact.thermal_ion_passages`` (heat at dz = 0: friction on the valence
    electrons and elastic collisions below threshold), as ``cr_passages``, and {"C", "H": knock-outs [s^-1]} over the
    thresholds of ``Params.knockout_t0`` (``impact.KNOCKOUT_T0_MODELS``)."""
    if params.knockout_t0 not in impact.KNOCKOUT_T0_MODELS:
        raise ValueError(f"knockout_t0 must be one of {tuple(impact.KNOCKOUT_T0_MODELS)}, not {params.knockout_t0!r}")
    el = ion.rstrip("+")
    ps, ko = impact.thermal_ion_passages(mol.nc, el, temperature_k, 1.0, z, len(ion) - len(el), nh=mol.nh,
                                         de=CR_DE_EV, e_max=CR_E_MAX_EV, dz_max=CR_DZ_MAX,
                                         t0_ev=impact.KNOCKOUT_T0_MODELS[params.knockout_t0])
    return (*_passage_nodes({ion: ps}, mol.nc, lambda e, n: passage_destruction(mol, z, params, e, n)), ko)


#: the hot passages of this process by ``_hot_key`` (populations differing in parameters they do not read share them)
_HOT_MEMO = _ByteLRU(MEMO_BYTES)


def _hot_key(mol, z, params, temperature_k, ion):
    """Key of the passages through charge z at ``temperature_k`` (memory and disk): of the thermal electrons
    (``hot_passages``) when ``ion`` is None, else of that ion (``hot_ion_passages``); everything they depend on, as
    ``_cr_key``."""
    h = hashlib.sha1(f"hot{HOT_VERSION}".encode() + physics_salt())
    for v in (mol.nc, mol.nh, z, float(temperature_k), ion, CR_DZ_MAX, CR_DE_EV, CR_E_MAX_EV, HEAT_NODES_EV):
        _feed(h, v)
    d, top_dz = _passage_dz(mol, z, params)
    for v in (*_routing_key(mol, z, params), d, -1 if top_dz is None else top_dz):
        _feed(h, v)
    if ion is not None:
        _feed(h, _ion_constants())
        _feed(h, params.knockout_t0)
        return h.hexdigest()[:20]
    w = impact.w_grid()
    for v in (tuple(sorted(mol.ionisation_ev.items())), photoelectron_reference(mol, params), HOT_T_SPAN, HOT_N_T,
              photo.PARTITION_NODES, photo.PHOTOELECTRON_PARTITION, photo.uv_model_key(params.uv_cross_section, params.nir_ions),
              params.photoelectron_partition, _collision_constants(), *_ion_share_key(mol, params)):
        _feed(h, v)
    for ip, y, hole, esc in impact_ladder(mol, z, params, d):           # every state the passages ionise through
        _feed(h, ip)
        _feed(h, np.asarray(esc(w), dtype=float))
        _feed(h, np.asarray(y(w), dtype=float))
        if hole is not None:
            _feed(h, np.asarray(hole(w), dtype=float))
    return h.hexdigest()[:20]


def _build_stop(job):
    return capture_stopping(*job)


def _build_hot(job):
    mol, z, params, temperature_k, ion = job
    return hot_passages(mol, z, params, temperature_k) if ion is None else hot_ion_passages(mol, z, temperature_k, ion, params)


def _cr_key(mol, z, params, protons):
    """Disk key of ``cr_passages`` of shape ``protons``: everything it depends on."""
    h = hashlib.sha1(f"cr{CR_VERSION}".encode() + physics_salt())
    from pycalima.pahchem import cosmic_rays
    w = impact.w_grid()
    for v in (mol.nc, mol.nh, z, tuple(sorted(mol.ionisation_ev.items())), protons, cosmic_rays.STANDARD_COLUMN,
              photoelectron_reference(mol, params), CR_DZ_MAX, CR_DE_EV, CR_E_MAX_EV, HEAT_NODES_EV,
              photo.PARTITION_NODES, photo.PHOTOELECTRON_PARTITION, photo.uv_model_key(params.uv_cross_section, params.nir_ions),
              params.photoelectron_partition, _collision_constants(), _cr_constants(), *_ion_share_key(mol, params),
              *_routing_key(mol, z, params)):
        _feed(h, v)
    d, top_dz = _passage_dz(mol, z, params)
    for v in (d, -1 if top_dz is None else top_dz):
        _feed(h, v)
    for ip, y, hole, esc in impact_ladder(mol, z, params, d):           # every state the passages ionise through
        _feed(h, ip)
        _feed(h, np.asarray(esc(w), dtype=float))
        _feed(h, np.asarray(y(w), dtype=float))
        if hole is not None:
            _feed(h, np.asarray(hole(w), dtype=float))
    return h.hexdigest()[:20]


def _build_cr(job):
    mol, z, params, protons = job
    return cr_passages(mol, z, params, protons)


#: the two shapes the standard spectrum blends (``cosmic_rays.blend_weights``)
CR_SHAPES = ("L", "H")


#: (a, b) of the DFT step IP(+1 -> +2) - IP(0 -> +1) = a + b / sqrt(N_C) [eV], fitted (unweighted) over the 683 even-N_H0
#: molecules of ``library_v400`` (after its data QC) whose neutral, cation and dication have DFT thresholds (rms 0.16 eV;
#: 3.86, 2.76, 2.22 eV at N_C 24, 54, 96): the DFT step of a molecule with no computed dication (``extension_step``).
#: Since clean-up topic 3 (B1); before, LADDER_STEP_FIT_V1, stated as over "743 molecules, rms 0.24 eV", a basis that does
#: not reproduce (740 records, rms 0.27 eV over both parities), and compared with calibrated steps
LADDER_STEP_FIT = (0.5785, 16.0541)
#: the fit of ``Params.threshold_calibration = "measured_v1"`` (before clean-up topic 3), compared with calibrated steps
LADDER_STEP_FIT_V1 = (0.4640, 16.9086)

#: a computed step further than this (relative) from LADDER_STEP_FIT is not a conductor's e^2/C (``ladder_step``): 1.3 %
#: of the even-N_H0 molecules with a dication but 35 % of the odd ones, whose charge states PAHdb computed partly with
#: RB3LYP, partly with UB3LYP (C89H27: 0.91 eV against the fit's 2.26, which put +9 below 13.6 eV; found
#: 2026-11-25). The comparison is DFT step with DFT fit (``Molecule.ladder_rule`` "dft")
LADDER_STEP_TOL = 0.25


def ladder_step(mol, computed=None):
    """The Coulomb step [eV] the ladder repeats beyond (and below) the computed charges: ``computed``, a step of the
    molecule's own thresholds (DFT with ``Molecule.ladder_rule`` "dft", calibrated with "measured_v1"), when it lies within
    LADDER_STEP_TOL of the rule's fit (LADDER_STEP_FIT, LADDER_STEP_FIT_V1), else the fit (also with no computed step)."""
    a, b = LADDER_STEP_FIT if mol.ladder_rule == "dft" else LADDER_STEP_FIT_V1
    fit = a + b / np.sqrt(mol.nc)
    if computed is None or abs(computed / fit - 1.0) > LADDER_STEP_TOL:
        return float(fit)
    return float(computed)


def _dft_threshold(mol, z):
    """Threshold z of ``mol`` less the calibration ``shift_thresholds`` added to it (``Molecule.threshold_offsets``)."""
    return float(mol.ionisation_ev[z]) - mol.threshold_offsets.get(z, 0.0)


def _extension_shift(mol, z):
    """The calibration [eV] of an extended threshold z -> z + 1: that of min(z, 2) (``Molecule.ladder_shifts``); IP(z >= 3)
    is unmeasured and takes IP3's."""
    return float(mol.ladder_shifts.get(min(z, 2), 0.0))


def extension_step(mol):
    """The step [eV] ``extend_ladder`` repeats above the highest computed charge c: with ``Molecule.ladder_rule`` "dft" the
    molecule's own DFT step IP(c - 1 -> c) - IP(c - 2 -> c - 1) (``ladder_step``: the fit without a computed dication, or
    with one too far from it); with "measured_v1" the same of the calibrated thresholds."""
    c = mol.stand_in_from if mol.stand_in_from is not None else max(mol.charges)
    if c < 2 or c - 2 not in mol.ionisation_ev:
        return ladder_step(mol)
    if mol.ladder_rule == "dft":
        return ladder_step(mol, _dft_threshold(mol, c - 1) - _dft_threshold(mol, c - 2))
    return ladder_step(mol, mol.ionisation_ev[c - 1] - mol.ionisation_ev[c - 2])


def extend_ladder(mol, law=None):
    """``mol`` with its charges up to its top charge (``impact.coulomb_limit`` with the disruption law ``law``, default
    ``Params.disruption``'s; ``Params.charge_ladder = "cold_limit"``); ``mol`` itself if it reaches it already.

    - **Thresholds** continue the last computed DFT step (``extension_step``), as for a charged conductor (each charge
      adds e^2/C), and as ``top_threshold`` assumes: they reproduce PAHdb's +2 -> +3 of C54H18 and C96H24 to 0.07 eV.
      Each extended threshold then takes the calibration of min(z, 2) (``Molecule.ladder_shifts``, CALIBRATED_SHIFTS by
      default: IP3's +0.64, measured as AE3+, for every z >= 2). Ovalene's IP3 is 13.84 eV against Wenzel+20's 13.9.
      A molecule with no computed dication takes its DFT step from LADDER_STEP_FIT, and so does one whose computed step
      is more than LADDER_STEP_TOL off the fit (``ladder_step``; mostly odd-N_H0 radicals). One rule for both kinds
      since clean-up topic 3 (B1): before, a molecule with a dication repeated its calibrated step (the DFT step +0.04
      eV, the IP2 and IP1 shifts' difference), one without took the uncalibrated fit; that rule is
      ``Molecule.ladder_rule`` "measured_v1" (``Params.threshold_calibration = "measured_v1"``).
    - **Stand-ins:** the states above the highest computed charge take its modes (``Molecule.stand_ins``):
      multiply charged spectra are cation-like (Bakes+01, Malloci+07, Banhatti+21) and no prescription for their
      change beyond +2 is published. Their UV cross section is +2's (``photo.sigma_uv``), as WD01 and Draine & Li 2007
      give every ion one.
    """
    from pycalima.pahchem import impact

    z_top, top = impact.coulomb_limit(mol.nc, law), max(mol.charges)
    if z_top <= top:
        return mol
    if top < 1:
        raise ValueError(f"{mol.name}: extend_ladder needs a computed cation")
    th = dict(mol.ionisation_ev)
    step = extension_step(mol)
    off = dict(mol.threshold_offsets)
    if mol.ladder_rule == "dft":
        base = _dft_threshold(mol, top - 1)
        for z in range(top, z_top):
            base = base + step
            off[z] = _extension_shift(mol, z)
            th[z] = base + off[z]
    else:
        if top == 1:
            th[1] = th[0] + step
        for z in range(max(top, 2), z_top):
            th[z] = th[z - 1] + step
    species = mol.species | {z: mol.species[top] for z in range(top + 1, z_top + 1)}
    return replace(mol, species=species, ionisation_ev=th, stand_in_from=top, _cache={},
                   threshold_offsets=off if mol.ladder_rule == "dft" else mol.threshold_offsets)


def top_threshold(mol):
    """Ionisation energy out of the top state [eV], extrapolated from the last two steps of the ladder (or
    the last step plus 3 eV): only for the electron energy of the EUV ionisations that leave the chain. With
    ``Molecule.ladder_rule`` "dft" the extrapolation is of the DFT thresholds, plus the top's calibration (min(top, 2),
    as ``extend_ladder``)."""
    zs = sorted(mol.ionisation_ev)
    if len(zs) >= 2:
        if mol.ladder_rule == "dft":
            a, b = _dft_threshold(mol, zs[-1]), _dft_threshold(mol, zs[-2])
            return 2.0 * a - b + _extension_shift(mol, zs[-1] + 1)
        return 2.0 * mol.ionisation_ev[zs[-1]] - mol.ionisation_ev[zs[-2]]
    return mol.ionisation_ev[zs[-1]] + 3.0


def state_threshold(mol, z):
    return top_threshold(mol) if z == max(mol.charges) else mol.ionisation_ev[z]


def electron_energy(mol, z, params=Params(), energy_ev=E_PH):
    """<E_k> [eV] of the electron of each ionisation (detachment) out of charge z on ``energy_ev``: the share
    ``Params.photoelectron_partition`` of the excess over ``state_threshold`` for Z >= 0 (``photo.photoelectron_energy``),
    the energies of ``statistical_detachment`` for the anion with ``Params.detachment`` "statistical" or "valence", and
    with "jochims" or "unity" all of the excess E - EA at every energy (partition 1: the share is capped at 1 above
    13.6 eV too; C24H12- at 30 eV takes 29.5 eV)."""
    if z == -1 and params.detachment in ("statistical", "valence"):
        return statistical_detachment(mol, params, energy_ev=energy_ev, valence=params.detachment == "valence")[1]
    return photo.photoelectron_energy(energy_ev, state_threshold(mol, z), 1.0 if z < 0 else params.photoelectron_partition,
                                      reference_ev=photoelectron_reference(mol, params))[0]


def photoelectron_reference(mol, params):
    """The ``reference_ev`` of ``photo.photoelectron_energy`` under ``Params.photoelectron_reference``: the molecule's neutral
    IP with "neutral", None (the photon energy) with "photon"."""
    if params.photoelectron_reference not in ("photon", "neutral"):
        raise ValueError(f"photoelectron_reference must be 'photon' or 'neutral', not {params.photoelectron_reference!r}")
    return float(mol.ionisation_ev[0]) if params.photoelectron_reference == "neutral" else None


def kshell_applies(params, shape):
    """True if C 1s absorption follows its own branching (``Params.kshell`` "auger") and the field of ``shape`` reaches the edge."""
    if params.kshell not in ("auger", "single"):
        raise ValueError(f"kshell must be 'auger' or 'single', not {params.kshell!r}")
    return params.kshell == "auger" and _unit_field(shape).energy_ev.max() >= K_GRID[0]


def absorption_sigma(nc, z, energy_ev, uv_cross_section, sigma_scale=1.0, detach_ea=None):
    """The absorption cross section [cm^2] of charge z on ``energy_ev``: ``photo.sigma_uv`` times ``sigma_scale``, and for an
    anion whose EA ``detach_ea`` is given (``_detach_ea``) at least the WD01 photodetachment cross section (eq. 20) that
    ``statistical_detachment`` takes as its prompt share, which is part of the absorption. Before 2026-11-06 the share was
    clipped at 1 where it lay above (pahchem audit m8: C24H12- up to 2.9x at 1.5-2.4 eV with the Octopus library, 61x with
    Li & Draine; none from N_C 96).

    ``uv_cross_section`` is required (``Params.uv_cross_section``), here and in the basis and table builders that call
    this: until clean-up topic 2 (2026-12-13) they defaulted to "li_draine", not ``Params``' default, and a caller that
    left it out (diagnostics/pahchem/check_plateau_carriers.py) ran on Li & Draine silently."""
    if uv_cross_section is None:
        raise TypeError("uv_cross_section is required (Params.uv_cross_section)")
    sigma = photo.sigma_uv(nc, z, energy_ev, uv_cross_section) * sigma_scale
    if detach_ea is None:
        return sigma
    from pycalima.models.dust_charge.shared_physics import photodetachment_cross_section_vec

    return np.maximum(sigma, photodetachment_cross_section_vec(np.asarray(energy_ev, dtype=float), detach_ea, -1))


def _detach_ea(mol, z, params):
    """The EA ``absorption_sigma`` raises the anion's absorption with: with ``Params.detachment`` "statistical" or
    "valence" (WD01's prompt photodetachment), else None."""
    return float(mol.ionisation_ev[-1]) if z == -1 and params.detachment in ("statistical", "valence") else None


def state_sigma(mol, z, params, energy_ev=E_PH):
    """``absorption_sigma`` of charge z of ``mol`` under ``params``."""
    return absorption_sigma(mol.nc, z, energy_ev, photo.uv_model_key(params.uv_cross_section, params.nir_ions),
                            params.sigma_scale, _detach_ea(mol, z, params))


def valence_sigma(mol, z, params, shape):
    """The state's cross section on E_PH less its C 1s part when that has its own branching (``kshell_applies``)."""
    sigma = state_sigma(mol, z, params)
    if kshell_applies(params, shape):
        sigma = sigma - sigma_kshell(mol.nc, params, E_PH) * params.sigma_scale
    return sigma


def ionisation_deposits(mol, z, params, shape, shift=0.0, ref_shift=0.0):
    """[(dz, k [s^-1], E_int [eV], w)] of the valence photoionisations (detachments) out of charge z under ``shape`` at G0 = 1
    (none out of the top state, whose ionisations leave the chain): their rate k and, on the photon nodes of E_PH where they
    happen, the internal energy E_int = E - threshold - <E_k> each leaves the product z + dz, with the share w of the events
    there (sum 1).

    - dz = 1: one electron with the <E_k> of ``electron_energy`` (``photo.photoelectron_energy``, the measured partition at
      ``Params.photoelectron_partition``; for the anion ``statistical_detachment``'s mean over its prompt, valence and delayed
      branches, whose deposits are not followed one by one).
    - dz = 2: the double ionisations of ``Params.double_ionisation``, the two electrons sharing the excess over
      ``double_threshold`` as one would.

    The same sigma (``valence_sigma``), yield and partition as the charge balance (``Population._jump_rates``) and the
    photoelectric heating (``Population._pe_stack``), so the absorbed energy closes: deposits, electrons and ionisation
    work. E_int is the mean at each photon energy; the spread of the photoelectron spectra about it is not followed, which
    for the H loss of the product (convex in E_int) makes it a lower bound. The C 1s products are ``kshell_rates``'.

    ``shift`` [eV] raises the state's threshold, at each photon energy, as the joint chain raises it at an N_H
    (``Population._threshold_shift``; ``Population._pe_state`` the same for the photoelectrons):

    - Z >= 0: the yield moved rigidly, Y(E - shift) (``_shifted_yield``: zero below the shifted threshold exactly), and
      the electron's share read on the neutral's IP raised by ``ref_shift``;
    - the anion: the molecule with that EA (``_with_ea``).

    The internal energy is left over the shifted threshold, and the double ionisation keeps the intact thresholds."""
    shifted = shift != 0.0 or ref_shift != 0.0
    key = ("ion_deposits", z, params, shape) + ((float(shift), float(ref_shift)) if shifted else ())
    if key in mol._cache:
        return mol._cache[key]
    out = []
    if z < max(mol.charges):
        field1 = _unit_field(shape)
        c = _with_ea(mol, shift) if z == -1 and shift != 0.0 else mol
        y = _yield(c, z, params)
        thr = float(state_threshold(c, z))
        if z >= 0 and shift != 0.0:
            y = _shifted_yield(mol, z, params, shift)
            thr += shift
        rate = valence_sigma(c, z, params, shape) * y * field1.flux_on(E_PH) * _trapezoid_weights(E_PH)
        if z >= 0:
            ref = photoelectron_reference(mol, params)
            e1 = photo.photoelectron_energy(E_PH, thr, params.photoelectron_partition,
                                            reference_ev=None if ref is None else ref + ref_shift)[1]
            p2 = (photo.double_fraction(E_PH, double_threshold(mol, z)) if params.double_ionisation == "knockout"
                  else np.zeros(E_PH.size))
        else:
            e1 = E_PH - thr - electron_energy(c, z, params)
            p2 = np.zeros(E_PH.size)
        rows = [(1, rate * (1.0 - p2), e1)]
        if np.any(p2 > 0.0):
            rows.append((2, rate * p2, photo.photoelectron_energy(E_PH, double_threshold(mol, z), params.photoelectron_partition,
                                                                  reference_ev=photoelectron_reference(mol, params))[1]))
        for dz, w, e in rows:
            on = w > 0.0
            k = float(w.sum())
            if k > 0.0:
                out.append((dz, k, _round_off(e[on], 0.0, None, f"{mol.name} {z:+d}: internal energy after ionisation [eV]"),
                            w[on] / k))
    mol._cache[key] = out
    return out


def ionisation_products(mol, z, params, shape):
    """[(dz, k, E_int, w)] of the photoionisations that land on charge z: ``ionisation_deposits`` of z - 1 (dz = 1) and of
    z - 2 (dz = 2), in that order (the rows of the state's ("ion", shape) ``deposit_response``)."""
    return [d for dz in (1, 2) if z - dz in mol.species for d in ionisation_deposits(mol, z - dz, params, shape) if d[0] == dz]


def anion_valence_threshold(mol):
    """Threshold [eV] for removing a valence electron (not the extra one) from the anion, which leaves the neutral
    excited: the molecule's own ladder one Coulomb step down, 2 IP(0) - IP(+1), as WD01 eq. 2 steps IP_V(Z) with
    the charge. Without an IP(+1) (no computed dication, the "library" ladder), or with one whose step is more than
    LADDER_STEP_TOL off the fit, the step is LADDER_STEP_FIT's (``ladder_step``), the one ``extend_ladder`` gives such
    a molecule, so both ladders agree. At least the EA. C24H12 3.55, C54H18 3.75, C96H24 3.88 eV with the calibrated
    shifts. With ``Molecule.ladder_rule`` "dft" (since clean-up topic 3, B1) the step is the DFT one, IP(0) - step_DFT, so
    the anion's valence threshold does not move with the IP2 calibration (+0.04 eV against the calibrated step of
    "measured_v1"). Until 2026-11-02 the step without an IP(+1) was WD01's e^2/a (1 + 0.3 A/a) at the disc radius, which is
    0.78x (0.73-0.85x) the DFT steps: the threshold was ~0.5 eV higher. The floor at the EA holds for 26 v4.00 molecules
    (2 IP(0) - IP(+1) < EA, e.g. C76H22 (6614): 2.02 against 3.14 eV): their valence photoemission starts at the EA, on
    top of the prompt detachment, as a conductor's would (EA = IP(0) less one step)."""
    th = mol.ionisation_ev
    if mol.ladder_rule == "dft":
        ipv = th[0] - ladder_step(mol, _dft_threshold(mol, 1) - _dft_threshold(mol, 0) if 1 in th else None)
    else:
        ipv = th[0] - ladder_step(mol, th[1] - th[0] if 1 in th else None)
    return max(float(ipv), float(th[-1]))


def statistical_detachment(mol, params=Params(), grain_cm=10.0, energy_ev=E_PH, valence=False):
    """(Y, <E_k> [eV]) on ``energy_ev`` (default E_PH) of photodetachment of the anion: prompt plus delayed
    (``Params.detachment`` = "statistical"), and with ``valence`` (``Params.detachment`` = "valence") the prompt
    removal of a valence electron too. Any grid works, also below 5 eV, where the photons above the EA detach too.

    - Prompt: the WD01 photodetachment cross section (eq. 20, ``shared_physics.photodetachment_cross_section_vec``,
      threshold EA; WD01 fitted it roughly to C6F6- (Christophorou+94), not to a PAH: no absolute PAH-anion
      photodetachment cross section is measured), as a share of the absorption (``absorption_sigma``, at least that cross section); the electron takes
      E - EA.
    - Valence (``valence``): of the other absorptions, a share y_v leaves promptly with a valence electron, the
      neutral left excited: WD01's valence-band photoemission of a negative grain (their eq. 2 and Sect. 2), with
      pahchem's photoionisation yield (``photo.yield_jochims1996``) above ``anion_valence_threshold`` and the
      photoelectron share of the excess (``photo.photoelectron_energy``). Without it a large anion, whose delayed
      detachment loses to IR emission, keeps its electron in the UV (C96H24 0.75 anionic in Tielens' diffuse
      cloud, against his 0.13).
    - Delayed: every other absorption converts internally and the anion, at internal energy E, autodetaches with
      the detailed-balance probability P_det(E) before IR emission takes it below EA (``attachment``,
      ``Attachment.delayed_detachment``); the electron leaves with the autodetachment spectrum's mean energy, a
      few 0.1 eV: thermionic emission after internal conversion (the mechanism: Bull, West & Verlet 2015, PCCP 17,
      32464, tetracenyl C18H11-, from the abstract; Iida+21 for pentacene-). The rest stays as vibrational energy.
    """
    grid = np.asarray(energy_ev, dtype=float)
    f_att = attachment_fraction(mol, params)
    ref = photoelectron_reference(mol, params)
    key = ("detach_stat", params.ir_scale, params.stretch_scale, params.sigma_scale, photo.uv_model_key(params.uv_cross_section, params.nir_ions), float(grain_cm), grid.tobytes(), bool(valence),
           f_att, ref, params.photoelectron_partition)
    if key not in mol._cache:
        from pycalima.models.dust_charge.shared_physics import photodetachment_cross_section_vec
        from pycalima.pahchem.attachment import Attachment

        ea = mol.ionisation_ev[-1]
        lyman = E_PH_FUV[-1]
        lo = grid <= lyman
        E = np.append(grid[lo], lyman)                    # with 13.6 eV, where the EUV ramp starts
        sigma = absorption_sigma(mol.nc, -1, E, photo.uv_model_key(params.uv_cross_section, params.nir_ions),
                                 params.sigma_scale, ea)
        y_p = np.divide(photodetachment_cross_section_vec(E, ea, -1), sigma, out=np.zeros_like(E), where=sigma > 0)
        # not kept after: its arrays are ~0.5 MB a molecule (0.4 GB for v4.00), and the result is cached by grid
        at = Attachment(mol.species[0], mol.species[-1], ea, chemistry.disc_radius_cm(mol.nc),
                        e_excess_cm=(lyman - ea + 0.5) * dos.CM_PER_EV, grain_cm=grain_cm, capture_fraction=f_att,
                        anion_einstein_a=scaled_einstein_a(mol.species[-1], params))
        p_det, eps_cm = at.delayed_detachment(E * dos.CM_PER_EV)
        if valence:
            ipv = anion_valence_threshold(mol)
            y_v = photo.yield_jochims1996(E, ipv)
            ek_v = photo.photoelectron_energy(E, ipv, params.photoelectron_partition, reference_ev=ref)[0]
        else:
            ipv, y_v, ek_v = ea, np.zeros_like(E), np.zeros_like(E)
        rest = (1.0 - y_p) * (1.0 - y_v)                 # absorptions that convert internally
        y = np.clip(y_p + (1.0 - y_p) * y_v + rest * p_det, 0.0, 1.0)    # the sum strays above 1 by round-off (A4)
        ek = np.divide(y_p * np.clip(E - ea, 0.0, None) + (1.0 - y_p) * y_v * ek_v
                       + rest * p_det * eps_cm / dos.CM_PER_EV, y, out=np.zeros_like(E), where=y > 0)
        # above 13.6 eV: valence photoemission from the anion, rising to unity at Y_UNITY_EV, with the
        # electron energy of photo.photoelectron_energy (threshold the valence one, else EA)
        hi = grid[~lo]
        y_out, ek_out = np.empty_like(grid), np.empty_like(grid)
        y_out[lo], ek_out[lo] = y[:-1], ek[:-1]          # in the input order: the grid need not be sorted
        y_out[~lo] = np.clip(y[-1] + (1.0 - y[-1]) * (hi - lyman) / (Y_UNITY_EV - lyman), 0.0, 1.0)
        ek_out[~lo] = photo.photoelectron_energy(hi, ipv, params.photoelectron_partition,
                                                 reference_ev=ref if valence else None)[0]   # EA: not the ladder
        if not valence:
            # "statistical" (clean-up topic 3, D-2): the yield of 13.6 eV, y(13.6), keeps its mixture's molecule, which
            # keeps that mixture's mean internal energy E_int(13.6) = 13.6 - EA - <E_k>(13.6), and its electron takes
            # E - EA - E_int(13.6); only the ramp's increment takes the photoemission energy. Until then every electron
            # above 13.6 eV took that, a jump in <E_k> (C96H24- 0.16 -> 5.3 eV). Energy is conserved and the molecule's
            # internal energy stays on the deposit grid ("valence" keeps the rule of before)
            e_int = max(lyman - ea - ek[-1], 0.0)
            ek_out[~lo] = np.divide(y[-1] * (hi - ea - e_int) + (y_out[~lo] - y[-1]) * ek_out[~lo], y_out[~lo],
                                    out=np.zeros_like(hi), where=y_out[~lo] > 0)
        mol._cache[key] = (y_out, ek_out)
    return mol._cache[key]


def _with_ea(mol, shift_ev):
    """A copy of ``mol`` with its EA raised by ``shift_ev`` [eV] (a fresh cache): the joint chain's dehydrogenated and
    super-hydrogenated anions (``Population._threshold_factors``, ``_attachment_factors``)."""
    th = dict(mol.ionisation_ev)
    th[-1] = th[-1] + shift_ev
    return replace(mol, ionisation_ev=th, ea_ev=th[-1], _cache={})


#: The calibration of PAHdb v4.00's thresholds, {z: eV} added to step z -> z+1 (``Params.threshold_calibration``
#: "measured", the default since 2026-11-11, ``calibrate_thresholds``; per step since clean-up topic 3, B1). v4.00's
#: thresholds are adiabatic B3LYP/6-31G* (``library_v400``). Each step is calibrated on its own measured set
#: (diagnostics/pahchem/check_ip_calibration.py; calibrate_charge_inputs.py for the Cagliari compilation, Malloci+07):
#:
#: - EA (z = -1) +0.37, n = 6: v4.00 - measured -0.39 eV, v4.00 - Malloci's 6-31+G* -0.35. It is the diffuse functions
#:   6-31G* lacks: 6-31+G* raises the EA by a median 0.34 eV (Malloci+07, 24 molecules; our Delta-SCF runs, 7: 0.28-0.42),
#:   from 0.44 at N_C 16 to 0.26 at 96, and matches the measured EAs (5 of 6 within 0.1 eV). A constant is within
#:   ~0.1 eV to N_C ~ 100 and 0.1-0.15 eV high beyond, where the EA exceeds ~2 eV and s_e has reached f.
#: - IP1 (z = 0) +0.60, n = 16: v4.00 - measured -0.62 eV (-0.48 to -0.70), B3LYP's known underestimate.
#: - IP2 (z = 1) +0.33, n = 9: the direct cation -> dication appearance energies AE2+ (Zhen+16 Table 1, Wenzel+20
#:   Table 1) - v4.00, median +0.33 eV (mean 0.33, range 0.14-0.70; coronene +0.37, ovalene +0.33). An appearance
#:   energy lies between the adiabatic and the vertical value (the Cagliari vertical - adiabatic of this step: median
#:   0.17 eV), so the adiabatic shift is ~+0.16 to +0.33. Until clean-up topic 3, +0.64: from the neutral -> dication
#:   double-ionisation onsets (Tobita+94, Schroeder+01, via the Cagliari "IP2_exp") less IP1, which are upper limits on
#:   the cation's step (Tobita+94 eq. 5 and p. 1064-1065: the dication's Franck-Condon energy, and direct double
#:   ionisation's slow Wannier rise at threshold; coronene 18.7 - 7.20 = 11.5 eV against AE2+ 10.95).
#: - IP3 (z = 2) +0.64, n = 3-5: AE3+ (Wenzel+20 14.1, 13.9, 13.9 eV; Zhen+16 14.75 for the dibenzopyrenes) against the
#:   DFT ladder extended (``extend_ladder``): ovalene (UID 4) +0.70; C30H14, C36H18 and the C24H14 isomers scatter more.
#:   The measured third step is larger than the second (UNRESOLVED U14). IP(z >= 3) is unmeasured and takes IP3's.
#:
#: The shift is not monotonic in z (0.60, 0.33, 0.64): each step is calibrated on its own data.
CALIBRATED_SHIFTS = {-1: 0.37, 0: 0.60, 1: 0.33, 2: 0.64}
#: ``Params.threshold_calibration = "measured_v1"``: the calibration before clean-up topic 3 (IP2 and IP3 +0.64), with
#: the ladder continued on the calibrated step (``Molecule.ladder_rule`` "measured_v1", LADDER_STEP_FIT_V1); a comparison
CALIBRATED_SHIFTS_V1 = {-1: 0.37, 0: 0.6, 1: 0.64, 2: 0.64}


def shift_thresholds(library, shifts_ev, ladder="dft"):
    """Copies of the molecules with each step z -> z+1 raised by ``shifts_ev[z]`` [eV] (fresh caches), the shifts
    added to their ``threshold_offsets`` (and the whole table to ``ladder_shifts``, for the steps ``extend_ladder`` adds):
    the joint chain's ladder laws compare the DFT thresholds (``Population._threshold_shift``), and
    ``calibrate_thresholds`` leaves shifted molecules alone. ``ladder``: the molecules' ``ladder_rule``, "dft" or
    "measured_v1".

    For calibrating DFT thresholds (CALIBRATED_SHIFTS, the default; other shifts for scans).
    """
    from dataclasses import replace

    if ladder not in ("dft", "measured_v1"):
        raise ValueError(f"ladder must be 'dft' or 'measured_v1', not {ladder!r}")
    out = []
    for m in library:
        th = {z: v + shifts_ev.get(z, 0.0) for z, v in m.ionisation_ev.items()}
        off = {z: m.threshold_offsets.get(z, 0.0) + shifts_ev.get(z, 0.0) for z in th}
        full = {z: m.ladder_shifts.get(z, 0.0) + shifts_ev.get(z, 0.0) for z in set(m.ladder_shifts) | set(shifts_ev)}
        out.append(replace(m, ionisation_ev=th, ip_ev=th[0], ea_ev=th.get(-1), threshold_offsets=off, ladder_shifts=full,
                           ladder_rule=ladder, _cache={}))
    return out


def calibrate_thresholds(library, params=Params()):
    """``library`` under ``Params.threshold_calibration``: "measured" gives the PAHdb v4.00 molecules that carry no
    shift yet (``threshold_offsets`` empty) CALIBRATED_SHIFTS (``shift_thresholds``), their ladders continued on the DFT
    step; "measured_v1" CALIBRATED_SHIFTS_V1, continued on the calibrated step (before clean-up topic 3: bitwise the
    thresholds of then); "none" leaves them (the DFT ladder, continued on the DFT step). Molecules the
    caller shifted (an explicit calibration, a scan of other shifts; ``shift_thresholds(lib, {})`` too, which keeps
    the DFT thresholds) and other sources (``library_m20``'s PAHdb v3.20, mostly 4-31G; hand-built molecules) are kept
    as they are. Those keep ``Molecule.ladder_rule`` "dft", so since clean-up topic 3 (B1) their extended ladders
    continue on the refitted LADDER_STEP_FIT, not bitwise to before (R5). ``Population`` and
    ``group_tables.build_bin_table`` call it."""
    mode = params.threshold_calibration
    if mode not in ("measured", "measured_v1", "none"):
        raise ValueError(f"threshold_calibration must be 'measured', 'measured_v1' or 'none', not {mode!r}")
    if mode == "none":
        return list(library)
    shifts, rule = (CALIBRATED_SHIFTS, "dft") if mode == "measured" else (CALIBRATED_SHIFTS_V1, "measured_v1")
    return [shift_thresholds([m], shifts, rule)[0] if m.source == "pahdb-v4.00" and not m.threshold_offsets else m
            for m in library]


#: the ``attachment.Attachment`` of each neutral-anion pair of this process, by its modes, EA, size and grid (populations
#: copy their molecules, ``extend_ladder``, and would each build it again: 0.2 s per molecule), the last STICKING_MEMO
_STICKING_MEMO, STICKING_MEMO = {}, 2048


def neutral_sticking(mol, temperature_k, capture_fraction=1.0, params=Params()):
    """Statistical s_e of the neutral (``attachment``), the neutral in its vibrational ground state, per anion
    formed with ``capture_fraction`` f of the classical captures (``attachment.Attachment``; ``attachment_sticking``
    gives f s_e, what multiplies the capture rate). The anion's IR stabilisation takes ``scaled_einstein_a`` of
    ``params`` (only its ``ir_scale`` and ``stretch_scale`` matter here).

    The baseline instead uses the neutral's radiative P(E) under the Draine
    field at G0 = 1, a steady state of ~7 s per molecule. For C24H12 that P(E)
    has a mean of 59 cm^-1 and gives 0.77-0.80 of the ground-state s_e at
    10-1000 K (clean-up topic 4, c09c), so the ground state taken here is about
    25 % high for small-EA neutrals (f s_e ~1e-3). An earlier check found no
    difference for C26H16, C72H22 and C216H36.
    """
    from pycalima.pahchem.attachment import Attachment, grid_excess_cm

    if mol.ea_ev is None:
        raise ValueError(f"{mol.name}: no anion in the library, so no neutral sticking")
    akey = ("attachment", grid_excess_cm(temperature_k), float(capture_fraction),   # the grid holds the Maxwellian
            float(params.ir_scale), float(params.stretch_scale))
    if akey not in mol._cache:
        h = hashlib.sha1(b"attachment")
        neutral, anion = mol.species[0], mol.species[-1]
        a_anion = np.asarray(scaled_einstein_a(anion, params), dtype=float)
        for v in (np.asarray(neutral.freqs_cm, dtype=float), np.asarray(anion.freqs_cm, dtype=float),
                  a_anion, float(mol.ea_ev), mol.nc, akey):
            _feed(h, v)
        key = h.hexdigest()
        if key not in _STICKING_MEMO:
            if len(_STICKING_MEMO) >= STICKING_MEMO:
                del _STICKING_MEMO[next(iter(_STICKING_MEMO))]
            _STICKING_MEMO[key] = (Attachment(neutral, anion, mol.ea_ev, chemistry.disc_radius_cm(mol.nc),
                                              e_excess_cm=akey[1], capture_fraction=capture_fraction,
                                              anion_einstein_a=a_anion), {})
        mol._cache[akey] = _STICKING_MEMO[key]
    at, done = mol._cache[akey]
    t = round(float(temperature_k), 6)
    if t not in done:
        done[t] = at.sticking(temperature_k, np.array([0.0]), np.array([1.0]))
    return done[t]


def attachment_fraction(mol, params=Params()):
    """f of this molecule: a logistic in N_C (``attachment_model="size"``, the default since 2026-11-02; measured at N_C <= 24 and
    at C60 only, an extrapolation in between), ``Params.attachment_fraction`` ("constant") or a logistic in its electron affinity
    ("ea"; the anion's detachment threshold ``ionisation_ev[-1]``). The same f sets the attachment and, by detailed balance, the
    anion's autodetachment (``statistical_detachment``)."""
    if params.attachment_model == "constant":
        return params.attachment_fraction
    lo = params.attachment_f_low
    if params.attachment_model == "size":
        return float(lo + (1.0 - lo) / (1.0 + (params.attachment_nc_half / mol.nc) ** params.attachment_nc_power))
    if params.attachment_model != "ea":
        raise ValueError(f"attachment_model must be 'constant', 'ea' or 'size', not {params.attachment_model!r}")
    ea = mol.ionisation_ev.get(-1) if mol.ea_ev is not None else None
    if ea is None:
        return params.attachment_fraction
    return float(lo + (1.0 - lo) / (1.0 + np.exp(-(ea - params.attachment_ea_half) / params.attachment_ea_width)))


def attachment_sticking(mol, temperature_k, params=Params()):
    """What multiplies the classical capture on the neutral: f (``attachment_fraction``) times the statistical s_e at that f
    (``neutral_sticking``). ``Params.sticking_neutral`` other than "statistical" is BaselineModel's and raises here."""
    if not (isinstance(params.sticking_neutral, str) and params.sticking_neutral == "statistical"):
        raise ValueError(f"sticking_neutral = {params.sticking_neutral!r} is BaselineModel only; the population takes "
                         "f s_e from attachment_model")
    f = attachment_fraction(mol, params)
    return f * neutral_sticking(mol, temperature_k, f, params)


def capture_coefficient(mol, z, temperature_k, params=Params()):
    """Electron capture coefficient of charge z [cm^3 s^-1]: BT94/DS87 (``chemistry.electron_capture``), with the
    statistical sticking on the neutral (``attachment_sticking``) and the cation factor of ``Params.capture_model``."""
    st = attachment_sticking(mol, temperature_k, params) if z == 0 else 1.0
    return chemistry.electron_capture(mol.nc, z, temperature_k, sticking=st) * _capture_factor(mol, z, params, temperature_k)


def capture_energy(mol, z, temperature_k):
    """Mean kinetic energy a captured electron takes from the gas [eV]: kT Lambda~/J~ of Draine & Sutin 1987
    (eqs. 3.4-3.6) at the capture radius (``chemistry.disc_radius_cm``)."""
    from pycalima.models.dust_charge.shared_physics import DS87_lambda_scalar

    a = chemistry.disc_radius_cm(mol.nc)
    return (chemistry.KB_EV * temperature_k * DS87_lambda_scalar(z, -1, a, temperature_k)
            / chemistry.J_function_DS87(z, -1, a, temperature_k))


#: kinetic energies at infinity [eV] on which an arriving electron's stopping probability is tabulated (``capture_stopping``)
CAPTURE_STOP_EV = np.geomspace(1.0, 1.0e5, 41)


def capture_stopping(mol, z, params=Params()):
    """P_stop on CAPTURE_STOP_EV: the probability that an electron arriving on charge z with that kinetic energy at
    infinity loses enough crossing the molecule to stay (``impact.stopping_probability``): its energy at infinity, or on
    an anion all it has at the surface. Its collisions are at the impact energy (``impact.coulomb_focus``), with z's
    threshold for Kim's scaling and the oscillator strengths of ``Params.uv_cross_section``, as in ``hot_passages``."""
    u = -float(z) * impact.E2_EV_CM / impact.disc_radius_cm(mol.nc)       # the electron's potential energy there
    ip = _ladder_ip(mol, z)
    w = impact.w_grid()
    df = impact.oscillator_strength(mol.nc, mol.nh, z, w, params.uv_cross_section)
    out = np.zeros(CAPTURE_STOP_EV.size)
    for i, e in enumerate(CAPTURE_STOP_EV):
        t = e - u
        if t <= 0.0:
            continue
        c = impact.collisions(impact.ELECTRON, t, df, w, correction=impact.low_speed_correction(impact.ELECTRON, t),
                              ip_ev=ip)
        out[i] = impact.stopping_probability(c, mol.nc, e - max(u, 0.0))
    return out


def capture_stop_factors(mol, z, temperature_k, params, p_stop, p_stop0=None):
    """(rate, energy): the factors on ``capture_coefficient`` and ``capture_energy`` of charge z in hot gas
    (``Params.hot_gas``) when a captured electron must lose its energy in the molecule (Weingartner & Draine 2001,
    Sect. 3.1; ``p_stop`` = ``capture_stopping``). An arrival at E sticks with the effective low-energy sticking s
    (``attachment_sticking`` x ``_capture_factor``) up to the stopping peak, and with min(s, P_stop(E)) above it, the
    bound of energy conservation (the user's choice, 2026-11-04). Arrivals weigh E exp(-E/kT) g(E), with
    ``impact.coulomb_focus``'s DS87 g, as ``hot_passages`` (clean-up topic 7, I1; before, the classical 1 - U/E).

    The peak (clean-up topic 7, D-1; a modelling rule, no PAH data, UNRESOLVED U54) is max(argmax of P_stop on
    CAPTURE_STOP_EV, t0 + U): t0 the neutral's argmax (``p_stop0``, ``capture_stopping`` of z = 0, computed if None;
    ~24 eV for C24H12: below it the collisions lack the channels that capture slow electrons, vibrations and
    resonances) and U = -z e^2 / R the electron's potential energy at the surface, so the same impact energy sets the peak
    at every charge. Until topic 7 the peak was the argmax alone, which for z >= 2 sits at the bottom of the grid
    (P_stop rises towards it under the Coulomb attraction: C24H12++ 1.33 eV, z = 3 the 1 eV floor), so almost every
    arrival lay "above the peak" (C24H12 z = 2: rate 0.904, energy_low 0.443 at 1e4 K). With the rule the factors of
    z = 2, 3 are 1 at <= 1e4 K, as those of z <= 1; z = 0 is unchanged and z = 1 moves only where arrivals reach
    ~20 eV (C24H12 at 1e5 K: rate 0.826 -> 0.856).
    Returns (rate, energy, energy_low): the factor on the capture rate, on the
    mean kinetic energy of the captured electrons, and on the part of it the passages do not hold, the captures at or
    below the peak (those above it lose their energy in passages that ``hot_passages`` counts already). Recombination
    cooling and the "rec" deposit take energy_low (pahchem audit M2)."""
    kt = chemistry.KB_EV * float(temperature_k)
    u = -float(z) * impact.E2_EV_CM / impact.disc_radius_cm(mol.nc)
    s = (attachment_sticking(mol, temperature_k, params) if z == 0 else 1.0) * _capture_factor(mol, z, params,
                                                                                               temperature_k)
    e = np.geomspace(1e-3 * kt, 50.0 * kt, 400)
    w = impact._trapezoid_weights(np.log(e)) * e * e * np.exp(-e / kt) * impact.coulomb_focus(impact.ELECTRON, z,
                                                                                                mol.nc, e)[0]
    if s <= 0.0 or w.sum() <= 0.0:
        return 1.0, 1.0, 1.0
    p0 = capture_stopping(mol, 0, params) if p_stop0 is None else p_stop0
    e_peak = max(CAPTURE_STOP_EV[int(np.argmax(p_stop))], CAPTURE_STOP_EV[int(np.argmax(p0))] + u)
    ps = np.interp(np.log(e), np.log(CAPTURE_STOP_EV), p_stop)
    low = e <= e_peak
    stick = np.where(low, s, np.minimum(s, ps))
    if (w * stick).sum() <= 0.0:
        return 0.0, 1.0, 1.0
    rate = float((w * stick).sum() / (w.sum() * s))
    mean = (w * e).sum() / w.sum()
    energy = float(((w * stick * e).sum() / (w * stick).sum()) / mean)
    energy_low = float(((w * np.where(low, stick, 0.0) * e).sum() / (w * stick).sum()) / mean)
    return rate, energy, energy_low


def ion_up_rate(mol, z, env, params=Params()):
    """Rate [s^-1] at which ions take the molecule from charge z to z + 1 at ``env`` (``env.ions``).

    Anions: mutual neutralisation with every ion (``chemistry.mutual_neutralisation``). Neutrals: the ion-neutral
    reaction (``chemistry.ion_neutral_rate``) for ions whose atom's IP exceeds the molecule's, plus the [M-PAH]+
    adducts of ``chemistry.ADDUCT_IONS`` below it if ``Params.metal_adducts``. Cations and above: none without
    ``Params.hot_gas`` (a Coulomb barrier, below ~1e4 K); with it the transfers of ``chemistry.ion_cation_transfer``
    (anchored on H+ + C60, Moretto-Capelle+04): exothermic where the atom's IP lies above the state's threshold, and
    endothermic below it, by the threshold law (``deficit_ev``, the user's choice of 2026-11-06; before, they were not
    followed). Out of the top state it is an overflow (``chain_overflow``, pahchem audit m10).
    """
    up = 0.0
    for ion, n in getattr(env, "ions", ()):
        if z == -1:
            up += n * chemistry.mutual_neutralisation(mol.nc, mol.nh, -1, ion, env.temperature_k, params.mn_efficiency)
        elif z == 0:
            if chemistry.IONS[ion][1] > mol.ionisation_ev[0] or (params.metal_adducts and ion in chemistry.ADDUCT_IONS):
                up += n * chemistry.ion_neutral_rate(mol.nc, mol.nh, ion, params.ion_neutral_efficiency)
        elif z >= 1 and params.hot_gas:
            up += n * chemistry.ion_cation_transfer(mol.nc, mol.nh, z, ion, env.temperature_k,
                                                    deficit_ev=transfer_deficit(mol, z, ion))
    return up


def transfer_deficit(mol, z, ion):
    """[eV]: by how much ``ion``'s charge transfer onto charge z (z >= 1) is endothermic, the state's threshold less the
    atom's IP; 0 if it is exothermic."""
    return max(float(state_threshold(mol, z)) - chemistry.IONS[ion][1], 0.0)


def transfer_cooling(mol, z, env, params=Params()):
    """[eV s^-1]: what the endothermic transfers out of charge z (``ion_up_rate``) take from the gas, each its deficit
    (``transfer_deficit``) from the pair's kinetic energy; the product keeps none of it."""
    if z < 1 or not params.hot_gas:
        return 0.0
    out = 0.0
    for ion, n in getattr(env, "ions", ()):
        d = transfer_deficit(mol, z, ion)
        if d > 0.0:
            out += n * d * chemistry.ion_cation_transfer(mol.nc, mol.nh, z, ion, env.temperature_k, deficit_ev=d)
    return out


def env_field(env):
    """The radiation field of a ``baseline.Environment`` as the population sees it: G0 times ``_unit_field`` of its
    ``field_shape`` (with the E_PH_MIN_EV start and the unscaled old stars of a Draine cell)."""
    f1 = _unit_field(field_shape(env))
    return fields.RadiationField(f1.energy_ev, env.g0 * f1.photon_flux, f1.name,
                                 tuple((f, env.g0 * w) for f, w in f1.parts), f1.lines)


#: PAH- + H -> PAH(0, N_H+1) + e- [cm^3 s^-1] (Demarais+12, measured on dehydrogenated anions)
ASSOCIATIVE_DETACHMENT = 7.8e-10
#: ``Params.anion_h_addition = "scaled"`` (a bracket, clean-up topic 5b D1): the joint chain's intact and
#: super-hydrogenated anions add H at this share of the geometric rate over the neutral's barrier, the rule Andrews+16
#: p. 10 gives the dehydrogenated neutrals (Demarais's 7 % of Langevin for cations); nothing is measured for H + an
#: intact PAH anion
ANION_SCALED_ADDITION = 0.07


def anion_associative_detachment(params=Params()):
    """k [cm^3 s^-1] of associative detachment by H out of the anion of the charge chain, which holds N_H0: zero
    with ``Params.associative_detachment = "dehydrogenated"`` (the default; Demarais+12 measured it on
    dehydrogenated anions only), ``ASSOCIATIVE_DETACHMENT`` with "all" (every anion, as Andrews+16 and pahchem
    before 2026-10-26). The dehydrogenated molecules' charge solve (``Population._charge_deh``) and the hydrogenation
    chain's anion addition (``Population._chain_terms``) take ``ASSOCIATIVE_DETACHMENT`` under both settings
    (clean-up topic 5a, D1)."""
    if params.associative_detachment not in ("dehydrogenated", "all"):
        raise ValueError(f"associative_detachment must be 'dehydrogenated' or 'all', not {params.associative_detachment!r}")
    return ASSOCIATIVE_DETACHMENT if params.associative_detachment == "all" else 0.0


def charge_fractions(mol, env, params=Params()):
    """{Z: f} at ``env`` (a ``baseline.Environment``): every charge of ``mol``'s plain chain, with no jump steps and no
    protons (``Population.charge_matrix`` has both). For tests and ``check_dense_cloud_charge`` only."""
    field_ = env_field(env)
    T = env.temperature_k
    zs = mol.charges
    f = {zs[0]: 1.0}
    for z in zs[:-1]:
        sigma = state_sigma(mol, z, params)
        up = photo.ionisation_rate(field_, sigma, _yield(mol, z, params), E_PH)
        if z == -1:
            up += anion_associative_detachment(params) * env.n_h
        up += ion_up_rate(mol, z, env, params)
        s = attachment_sticking(mol, T, params) if z + 1 == 0 else 1.0
        down = chemistry.electron_capture(mol.nc, z + 1, T, sticking=s) * _capture_factor(mol, z + 1, params, T) * env.n_e
        f[z + 1] = f[z] * up / down
    total = sum(f.values())
    return {z: v / total for z, v in f.items()}


# -- emission and hydrogenation ---------------------------------------------------------------
def _band_matrix(freqs_cm, windows_um, local=(), fwhm_cm=15.0, shift_cm=-15.0):
    """M[i, b]: fraction of a Lorentzian line at mode i inside window b (``emission.spectrum`` profile): the fixed-line
    case of ``band_conventions.window_matrix`` (one shift and FWHM, eta 1; clean-up topic 8, L8: the copy it was agreed
    with it to 1.4e-16). For the bands in ``local``, the line's own value at the window edges is taken off as a
    baseline linear in wavelength (F_nu against lambda, as in the observed measurement), integrated over nu.
    """
    from pycalima.pahchem import band_conventions as bc

    return bc.window_matrix(freqs_cm, windows_um, local, shift_cm, fwhm_cm, 1.0)


@functools.lru_cache(maxsize=None)
def _unit_field(shape):
    """The field of ``shape`` at G0 = 1.

    - ("kurucz", T_eff[, e_max_ev[, e_min_ev]]): the star's whole spectrum from ``E_PH_MIN_EV`` (or e_min_ev);
    - ("draine",): Draine's (1978) far-UV fit from 5 eV, nothing below;
    - ("draine", r[, e_min_ev]): the same plus r x the solar-circle old-star light below 5 eV (``fields.old_stars_flux``),
      r = ``Environment.optical_isrf`` / G0, so that G0 times this field leaves the old stars unscaled; r = 0 with
      e_min_ev > 5 eV is the fit cut at e_min_ev (``field_shape``);
    - ("cr_uv", source, x_h2, signature): the cosmic-ray-induced field at zeta(H2) = ``cr_uv.ZETA_REF`` (``cr_uv.field``
      on E_PH), so that "G0" is zeta(H2) / 1e-16, RTZ's scale factor; ``cr_uv.signature`` keys the cached bases;
    - ("sum", ((shape, w), ...)): sum_i w_i x the unit field of shape i (``Environment.field_sum``), zero between the
      parts (an AGN's far UV, cut at 13.6 eV, and its X-rays above a column's cut leave the EUV out). Its rates are its
      parts': its ``flux_on`` is sum_i w_i x part i's (``fields.RadiationField.parts``), so two parts that abut each
      count their own half cell at the node they share. Its spectrum (``photon_flux`` on its grid, ``flux_at``) holds
      the mean of the two sides there; with the nodes 1e-9 either side of each edge its trapezoid counts the parts'
      photons node by node, to a few 1e-9.
    """
    if shape[0] == "cr_uv":
        from pycalima.pahchem import cr_uv

        return cr_uv.field(cr_uv.ZETA_REF, shape[2], shape[1], energy_ev=E_PH)
    if shape[0] == "sum":                      # ("sum", ((shape, w), ...)): zero nodes just outside each part's edges
        parts = [(_unit_field(s), w) for s, w in shape[1]]
        E = np.unique(np.concatenate([np.concatenate([f.energy_ev, f.energy_ev[[0, -1]] * (1.0 + np.array([-1e-9, 1e-9]))])
                                      for f, _ in parts]))
        vals = [w * f.flux_at(E) for f, w in parts]
        total = sum(vals)
        for v in vals:          # the spectrum, where parts abut: the mean of the two sides at their shared node
            on = np.nonzero(v > 0.0)[0]
            for i, beyond in ((on[0], on[0] - 1), (on[-1], on[-1] + 1)) if on.size else ():
                if 0 <= beyond < E.size and total[beyond] - v[beyond] > 0.0:
                    v[i] *= 0.5
        return fields.RadiationField(E, sum(vals), "sum", tuple(parts))     # the rates: the parts' own flux_on
    if shape[0] == "kurucz":
        e_max = shape[2] if len(shape) > 2 else fields.LYMAN_EV
        e_min = shape[3] if len(shape) > 3 else E_PH_MIN_EV
        return fields.kurucz(shape[1], 1.0, e_max=e_max, e_min=e_min)
    if shape[0] == "powerlaw":                 # ("powerlaw", alpha, e_max_ev, e_min_ev)
        return fields.powerlaw(shape[1], 1.0, e_min=shape[3], e_max=shape[2])
    if len(shape) == 1:
        return fields.draine1978(g0=1.0)
    e_min = shape[2] if len(shape) > 2 else E_PH_MIN_EV
    return fields.draine1978(g0=1.0, e_min=e_min, old_stars=shape[1])


def _current_cr_uv(shape):
    """``shape`` with every "cr_uv" part's signature (``cr_uv.signature``) the current one: a "sum" may be given a part
    built before the field changed, and ``_unit_field`` builds today's field whatever the tuple says, so the tuple, the
    caches' key, must say the same (clean-up topic 7, review finding 2)."""
    if shape[0] == "cr_uv":
        from pycalima.pahchem import cr_uv

        return (*shape[:3], cr_uv.signature(shape[1]))
    if shape[0] == "sum":
        return ("sum", tuple((_current_cr_uv(tuple(sh)), float(w)) for sh, w in shape[1]))
    return shape


_DARK_OLD_STARS_WARNED = []


def _warn_dark_old_stars():
    """Warn once per process that a G0 = 0 Draine cell drops its old-star light (``field_shape``)."""
    if not _DARK_OLD_STARS_WARNED:
        import warnings

        _DARK_OLD_STARS_WARNED.append(True)
        warnings.warn("a G0 = 0 Draine cell: its old-star light (Environment.optical_isrf) is not represented "
                      "(rates are G0 x the basis); the cell has cosmic rays only", stacklevel=3)


def field_shape(env):
    """The field-shape key of a ``baseline.Environment``; the keys carry their cuts only where they differ from
    13.6 eV and ``E_PH_MIN_EV``.

    The Draine shape carries the old-star light per unit G0, ``optical_isrf / g0`` (none if the field starts at
    5 eV or above): one shape per G0 for such cells, within which every rate is again G0 times its basis value.

    - ``field_e_min_ev`` above 5 eV cuts the Draine fit there, ("draine", 0.0, e_min); until clean-up topic 2
      (2026-12-13) it was ignored and the 5-6 eV photons stayed (+26-28 % of C54's absorptions for a 6 eV cut).
    - A G0 = 0 Draine cell is ("draine",) and drops its old-star light, with a warning (once per process): G0 x the
      basis cannot hold a field that does not scale with G0. Until clean-up topic 2 it raised ZeroDivisionError.
    """
    if getattr(env, "field_cr_uv", None) is not None:
        from pycalima.pahchem import cr_uv

        return ("cr_uv", str(env.field_cr_uv), float(getattr(env, "cr_uv_x_h2", 0.5)), cr_uv.signature(env.field_cr_uv))
    if getattr(env, "field_sum", ()):
        return ("sum", tuple((_current_cr_uv(tuple(sh)), float(w)) for sh, w in env.field_sum))
    e_min = float(getattr(env, "field_e_min_ev", E_PH_MIN_EV))
    if getattr(env, "field_powerlaw", None) is not None:
        return ("powerlaw", float(env.field_powerlaw), float(env.field_e_max_ev), e_min)
    if env.teff_k is None:
        optical = float(getattr(env, "optical_isrf", 0.0))
        if e_min > fields.DRAINE_E_MIN_EV:            # a cut inside the far UV: the fit from e_min, no old stars
            return ("draine", 0.0, e_min)
        if optical <= 0.0 or e_min == fields.DRAINE_E_MIN_EV:
            return ("draine",)
        if env.g0 == 0.0:
            # a dark cell (cosmic rays only, ``_interp_g0``): rates are G0 x the basis, so the old-star light of a
            # G0 = 0 cell cannot be represented and is dropped (clean-up topic 2, decision D5; an old-star-only field
            # stays open: deferred by the user in clean-up topic 9, F3, UNRESOLVED C2)
            _warn_dark_old_stars()
            return ("draine",)
        r = optical / env.g0
        return ("draine", r) if e_min == E_PH_MIN_EV else ("draine", r, e_min)
    e_max = float(getattr(env, "field_e_max_ev", fields.LYMAN_EV))
    if e_min != E_PH_MIN_EV:
        return ("kurucz", int(env.teff_k), e_max, e_min)
    return ("kurucz", int(env.teff_k)) if e_max == fields.LYMAN_EV else ("kurucz", int(env.teff_k), e_max)


#: G0 at which the bases' loss tables (``StateBasis.ladder_h`` ...) are tabulated (the multiphoton steady state at each); a Draine shape with old-star
#: light has its own nodes (``g0_nodes``)
K_H_G0_GRID = np.geomspace(1.0, 1e6, 13)
#: the old-star light (``Environment.optical_isrf``, solar-circle units) at the top node of a Draine shape's tables: the
#: shape's cells are on its grid for optical_isrf 0.1 ... OLD_STARS_NODE_MAX; C268H52's cascade converges there
OLD_STARS_NODE_MAX = 1e5


def has_cr_uv(shape):
    """Whether a field shape holds the cosmic-ray-induced field: "cr_uv", or a "sum" with a "cr_uv" part."""
    return shape[0] == "cr_uv" or (shape[0] == "sum" and any(has_cr_uv(sh) for sh, _ in shape[1]))


#: the CR-UV source ``Population._cell_env`` adds (``cr_uv.SOURCES``)
CR_UV_SOURCE = "heays17"


class _PassageShape(tuple):
    """A field shape (``field_shape``) of a cell with passages (``Population._passages_on``: cosmic rays at zeta > 0, hot
    gas with particles), as ``Population._shape`` returns it: the same field, read the same way by every function of a
    shape, and the same disk keys (``_feed`` takes it as the tuple it is), but a different memory key, since every
    charge is live in it (``Population._live``) and the per-shape stacks hold more states. A cell without passages keeps
    the plain shape, so a population with ``Params.cosmic_rays`` is bitwise the one without at zeta = 0 (clean-up
    topic 7, F-2; before, the flag alone made every charge live: the first charge_matrix 120 s against 11 s)."""

    def __eq__(self, other):
        return isinstance(other, _PassageShape) and tuple.__eq__(self, other)

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(("passages", tuple(self)))

    def __reduce__(self):
        return (_PassageShape, (tuple(self),))


def _in_cell(method):
    """Population methods taking an Environment ``env``: ``env`` as the population sees the cell
    (``Population._cell_env``), so that every method reads the same field."""
    import inspect

    names = list(inspect.signature(method).parameters)
    i = names.index("env")

    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        if "env" in kwargs:
            kwargs["env"] = self._cell_env(kwargs["env"])
        elif len(args) >= i:
            args = (*args[:i - 1], self._cell_env(args[i - 1]), *args[i:])
        return method(self, *args, **kwargs)
    return wrapped


def g0_nodes(shape):
    """The G0 nodes of ``shape``'s multiphoton tables, K_H_G0_GRID.size of them: K_H_G0_GRID, except for a Draine shape
    with more old-star light per unit G0 than a cell at G0 = ``optical_isrf`` has (("draine", r[, e_min]) with r > 1,
    ``field_shape``): its nodes are K_H_G0_GRID scaled to end at OLD_STARS_NODE_MAX / r.

    The tables multiply the whole unit field by each node, the old stars too, which is exact at the cell's own G0 (where
    they are the cell's ``optical_isrf``). On K_H_G0_GRID a cell below G0 = optical_isrf (G0 < 1 by default) lay below
    every node, each at >= optical_isrf / G0 times its old-star light, and its rates were extrapolated down from the
    multiphoton regime (C96H24+ super-H loss 8.7x low at G0 1e-3); at G0 0.01 the top node held 1e8 x the old stars and
    C268H52's cascade did not converge. With these nodes the old stars at the top stay at OLD_STARS_NODE_MAX x the solar
    circle. The shape holds only r, so its cells are every (G0, optical_isrf) with optical_isrf = r G0; they lie on the
    grid for optical_isrf 0.1 ... OLD_STARS_NODE_MAX, those with optical_isrf 10^(m/2) / 10 exactly on node m (1: the
    third). (pahchem audit 2026-11-25, bug 2.) Every other shape, the cells at G0 >= optical_isrf included, keeps
    K_H_G0_GRID, its results and its stored tables.

    A "sum" takes the old-star light of its Draine parts, sum w r over its ("draine", r[, e_min]) parts of weight w: the
    other parts (the CR-UV ``Population._cell_env`` adds) bring none, so a cell with cosmic rays keeps the nodes of its
    own Draine shape (clean-up topic 7, review finding 1: until then a "sum" took K_H_G0_GRID, undoing the audit's
    nodes in every zeta > 0 cell below G0 = optical_isrf)."""
    if shape[0] == "sum":
        r = sum(float(w) * float(sh[1]) for sh, w in shape[1] if sh[0] == "draine" and len(sh) > 1)
    else:
        r = float(shape[1]) if shape[0] == "draine" and len(shape) > 1 else 0.0
    if r > 1.0:
        return K_H_G0_GRID * (OLD_STARS_NODE_MAX / r / K_H_G0_GRID[-1])
    return K_H_G0_GRID


@dataclass(frozen=True)
class StateBasis:
    """One charge state under one field shape; rates at G0 = 1, except the ladder's loss tables on ``g0_nodes``. The
    first-H-loss table k_h (and ``k_h_at``) is gone since clean-up topic 9 (C1, BASIS_VERSION 18): nothing read it after
    topic 5a G1 but the G4 gate, which takes it from ``first_h_loss_rate``; ladder_h[0] is the state's own H loss."""

    freqs_cm: np.ndarray
    emitted: np.ndarray          # IR power per mode at G0 = 1 [cm^-1 s^-1]
    k_up: float                  # photo-ionisation or detachment rate at G0 = 1 [s^-1]
    absorbed: float              # photon heating power at G0 = 1 [cm^-1 s^-1]
    recombination: float = 0.0   # recombination heating power at G0 = 1 [cm^-1 s^-1] (included in emitted)
    ladder_h: np.ndarray | None = None    # (4, K_H_G0_GRID): H-loss rates of N_H0 ... N_H0-3 [s^-1]
    ladder_h2: np.ndarray | None = None   # (4, K_H_G0_GRID): H2-loss rates of the same states [s^-1]
    # N_H0-1 ... N_H0-3 (as far as the ladder goes): their modes and IR power per mode at G0 = 1, heated as
    # this state (the same sigma, yield and recombinations: ``build_state_basis``)
    ladder_freqs: tuple = ()
    ladder_emitted: tuple = ()
    ladder_c2h2: np.ndarray | None = None   # (4, K_H_G0_GRID): C2H2-loss rates of N_H0 ... N_H0-3 [s^-1] (``loss_extras``)
    ladder_hp: np.ndarray | None = None     # (4, K_H_G0_GRID): proton-emission rates of the same states [s^-1]
    # recurrent fluorescence (``Params.rf_levels``): the power the electronic levels radiate at G0 = 1 [cm^-1 s^-1], not
    # in ``emitted`` (emitted.sum() + rf_power = absorbed + recombination), and that of the ladder's states
    rf_power: float = 0.0
    ladder_rf_power: tuple = ()
    # single-event sinks in the emission cascades (``Params.loss_products`` "sequential", clean-up topic 8 E1), per member
    # N_H0 ... N_H0-3 at G0 = 1 [cm^-1 s^-1]: E0 + KER of the losses, the product energy not re-emitted, and the products'
    # IR, ((member index i, IR power per mode of member i), ...) per member; None and () in sink-free bases
    sink_bound: np.ndarray | None = None
    sink_dropped: np.ndarray | None = None
    product_emitted: tuple = ()
    # the energy each member's own single-event losses take (E of the bin they happen in; ``_sink_emission``'s "sink"),
    # per member at G0 = 1 [cm^-1 s^-1]: bound + dropped + what the products re-emit or keep in the floor (topic 8 review
    # M1); None in sink-free bases
    sink_total: np.ndarray | None = None
    # the joint chain's composite basis (``Population.basis`` under ``Params.hydrogen_chain = "joint"``, topic 8 M2): each
    # member's own photon heating and recombination power at G0 = 1 [cm^-1 s^-1], N_H0 ... N_H0-3, where its threshold is
    # shifted (``_threshold_shift``); None elsewhere (every member takes ``absorbed`` and ``recombination``)
    member_absorbed: tuple | None = None
    member_recombination: tuple | None = None


#: the CH-stretch scale, its window and ``ir_scale`` live in ``baseline.scaled_einstein_a`` (every cascade applies them)
_einstein_a = scaled_einstein_a


#: classical upper limit of the factor on BT94 capture. BT94 with sticking 1 already holds the Coulomb
#: focusing and the image potential (Draine & Sutin J~), so only the 0.82 disc factor can rise to 1 (review B).
CAPTURE_MAX = 1.0 / 0.82


#: ``Params.capture_model``: "bt94" (sticking 1), "lab_trend" (``chemistry.lab_recombination_factor``, a power law over all nine
#: lab points), "lab_cold" (the default since 2026-11-02) and "lab_pahs" (``chemistry.lab_sticking``, saturating at 1, fitted to
#: the photo-ion (FlAPI) or to every PAH point at N_C 10-16; above that an extrapolation), "wd01" (WD01's capture by a graphite sphere
#: of the same carbon count over BT94's, for comparison only)
CAPTURE_MODELS = ("bt94", "lab_trend", "lab_cold", "lab_pahs", "wd01")


def wd01_capture_ratio(nc, z, temperature_k):
    """WD01's electron capture by a graphite sphere of radius 10 A (N_C/468)^(1/3) with WD01's sticking, over BT94's
    (``chemistry.electron_capture``, sticking 1) at charge z: the "wd01" capture model, a comparison, not physics of a PAH."""
    from pycalima.models.dust_charge import shared_physics as sp

    a = 1e-7 * (nc / 468.0) ** (1.0 / 3.0)
    k = sp.collisional_rates_electrons_vector(np.array([a]), np.array([float(z), float(z) + 1.0]), 1.0, float(temperature_k),
                                              sp.electron_sticking_coefficient_graphite)[0]
    return float(k) / chemistry.electron_capture(nc, z, temperature_k)


#: (capture_model, capture_t_power) of the clips of ``_capture_factor`` already warned of
_CLIP_WARNED = set()


def _capture_factor(mol, z, params, temperature_k=300.0):
    """Factor on BT94 capture by charge z: the cation sticking of ``Params.capture_model`` and ``capture_t_power`` (cations and
    dications only).

    The lab trend is capped at ``CAPTURE_MAX`` (and at ``capture_cap`` if
    lower). A ``capture_scale`` that alone exceeds the classical limit raises. Every factor is clipped at
    ``CAPTURE_MAX``, the classical limit 1/0.82, with a warning once per (capture_model, capture_t_power) where the clip
    binds (clean-up topic 4, A6): with ``capture_t_power`` 0.25 the C54H18 and C96H24 cations' 2.34, 1.57 and 1.32 at
    10, 50 and 100 K became 1.22 silently, so the T^-0.75 of the label does not hold below ~150 K for N_C >~ 40.
    """
    if params.capture_scale > CAPTURE_MAX * (1 + 1e-12):
        raise ValueError(f"capture_scale {params.capture_scale} exceeds the classical limit {CAPTURE_MAX:.3f}")
    if params.capture_model not in CAPTURE_MODELS:
        raise ValueError(f"capture_model must be one of {CAPTURE_MODELS}, not {params.capture_model!r}")
    f = params.capture_scale
    if z >= 1 and params.capture_model == "lab_trend":
        cap = CAPTURE_MAX if params.capture_cap is None else min(params.capture_cap, CAPTURE_MAX)
        f *= float(chemistry.lab_recombination_factor(mol.nc, cap))
    elif z >= 1 and params.capture_model in ("lab_cold", "lab_pahs"):
        f *= float(chemistry.lab_sticking(mol.nc, params.capture_model.split("_")[1]))
    elif z >= 1 and params.capture_model == "wd01":
        f *= wd01_capture_ratio(mol.nc, z, temperature_k)
    if z >= 1 and params.capture_t_power:
        f *= (float(temperature_k) / 300.0) ** (-params.capture_t_power)
    if f > CAPTURE_MAX and (params.capture_model, params.capture_t_power) not in _CLIP_WARNED:
        import warnings

        _CLIP_WARNED.add((params.capture_model, params.capture_t_power))
        warnings.warn(f"capture factor {f:.3g} (capture_model {params.capture_model!r}, capture_t_power "
                      f"{params.capture_t_power}; {mol.nc} C, charge {z}, {float(temperature_k):g} K) clipped at the "
                      f"classical limit 1/0.82 (population.CAPTURE_MAX); warned once per model and power", stacklevel=2)
    return min(f, CAPTURE_MAX)


def rf_levels(mol, z, params):
    """Recurrent-fluorescence levels ((E_n [cm^-1], f), ...) of state z of ``mol``: ``photo.rf_levels`` of
    ``Params.rf_levels`` (with the uvlib structure of ``Params.uv_cross_section``), () without
    ``Params.recurrent_fluorescence``. "malloci07" names no library molecule, so it gives none. Every cascade of the
    state's H-bearing members takes them (emission, loss tables, responses, super-H tables); the bare skeleton does
    not."""
    if not params.recurrent_fluorescence:
        return ()
    return photo.rf_levels(mol.nc, z, params.rf_levels, None, photo.rf_structure(params.uv_cross_section))


def _basis_inputs(mol, z, shape, de_cm, e_max_cm, params, shift=0.0):
    """``build_state_basis``' inputs of (mol, z) under ``shape``. ``shift`` [eV] (the joint chain's threshold shift of
    an N_H, ``Population._threshold_shift``; clean-up topic 8, M2): Z >= 0 takes the yield moved rigidly
    (``_shifted_yield``) and its threshold and recombination energy raised by it; the anion is the molecule with that EA
    (``_with_ea``), its sigma, yield and thresholds with it. Only then does "threshold_shift" enter the inputs (and the
    key): at 0 the inputs, and so the bases, are the intact ones."""
    if shift:
        if z < 0:
            inp = _basis_inputs(_with_ea(mol, shift), z, shape, de_cm, e_max_cm, params)
        else:
            if params.ionising_photons_heat:
                raise ValueError("shifted thresholds (the joint chain's bases) do not take ionising_photons_heat")
            inp = _basis_inputs(mol, z, shape, de_cm, e_max_cm, params)
            inp["yield_"] = _shifted_yield(mol, z, params, shift)
            inp["threshold_ev"] = inp["threshold_ev"] + shift
            if inp["recomb_ev"]:
                inp["recomb_ev"] = inp["recomb_ev"] + shift
        inp["threshold_shift"] = float(shift)
        return inp
    sp = mol.species[z]
    levels = rf_levels(mol, z, params)
    top = z == max(mol.charges)
    recomb = float(mol.ionisation_ev[z]) if (params.recombination_heating and not top) else 0.0
    ladder, extras = [], []
    for k in range(4):
        n = mol.nh - k
        if n < 1:
            break
        s_ = sp if k == 0 else sp.stripped(n)
        ladder.append((s_.freqs_cm, _einstein_a(s_, params), n, bool(k % 2 == 0 and n > mol.edges.get("solo", 0))))
        extras.append(loss_extras(mol, z, n, params))
    return dict(freqs=sp.freqs_cm, einstein_a=_einstein_a(sp, params), nc=mol.nc, nh=mol.nh, z=z, yield_=_yield(mol, z, params),
                shape=shape, de_cm=de_cm, e_max_cm=e_max_cm, h_even=tuple(params.h_even),
                sigma_scale=params.sigma_scale, recomb_ev=recomb, ladder=tuple(ladder),
                h_odd=tuple(params.h_odd), h2=tuple(params.h2), threshold_ev=float(state_threshold(mol, z)), extras=tuple(extras),
                ionising_heat=bool(params.ionising_photons_heat),
                # the UV cross section, always (Li & Draine's too since clean-up topic 9, B1: C3)
                uv_cross_section=photo.uv_model_key(params.uv_cross_section, params.nir_ions),
                # the anion's absorption raised to its photodetachment (``absorption_sigma``; enters the key only then)
                **({"detach_ea": _detach_ea(mol, z, params)} if _detach_ea(mol, z, params) is not None else {}),
                # only then does the electron's share enter the basis (and its key)
                **({"electron_ev": electron_energy(mol, z, params)} if params.ionising_photons_heat else {}),
                # an odd-N_H0 parent (a pi radical; ``_h_values``): enters the key only then
                **({"parent_odd": True} if mol.nh % 2 == 1 else {}),
                # recurrent-fluorescence levels (``rf_levels``): enter the inputs and the key only when there are some
                **({"rf_levels": levels} if levels else {}),
                # sequential products (clean-up topic 8, E1): the emission cascades take the single-event losses as sinks
                # and the products re-emit (``_sink_emission``); "cold" keeps the sink-free bases and their keys
                **({"sinks": ("seq", int(mol.edges.get("solo", 0)), _seq_ker(params.loss_ker))}
                   if params.loss_products == "sequential" else {}))


def _has_old_stars(shape):
    return shape[0] == "draine" and len(shape) > 1 and float(shape[1]) > 0.0


def _shape_salt(shape):
    """What the stored bases and tables of ``shape`` key on besides its name: SUM_FIELD_VERSION for a summed field
    (with the salts of its parts, where they have one), OLD_STARS_VERSION for a Draine shape with old-star light."""
    if shape[0] == "sum":
        return f"sum{SUM_FIELD_VERSION}".encode() + b"".join(_shape_salt(tuple(sh)) for sh, _ in shape[1])
    return f"old{OLD_STARS_VERSION}".encode() if _has_old_stars(shape) else b""


def _basis_key(inp):
    """Cache key of a basis: its inputs and every grid of build_state_basis (``_feed``)."""
    h = hashlib.sha1()
    h.update(f"v{BASIS_VERSION}".encode() + physics_salt(inp.get("uv_cross_section")) + _shape_salt(inp["shape"]))
    for v in (E_PH, g0_nodes(inp["shape"]), E_DEP, LOSS_E_MAX_EV, LOSS_DE_CM, RESPONSE_DE_CM, LOSS_OVERFLOW_TOL,
              LOSS_STEP_EV, LOSS_E_CAP_EV, photo.PARTITION_NODES):
        _feed(h, v)
    for k in sorted(inp):
        h.update(k.encode())
        _feed(h, inp[k])
    return h.hexdigest()[:20]


#: energy grid of the multiphoton loss cascades (the baseline's): two-photon states reach ~27 eV, and the
#: 16 eV emission grid cut that tail off, underestimating k_H by orders of magnitude near threshold. 45 eV holds
#: three 13.6 eV photons. A state that absorbs harder photons without ionising (``deposit_grid``) starts with the same
#: headroom above its hardest deposit (``_loss_ceiling``). The ceiling then rises by LOSS_STEP_EV until the jumps
#: clamped at it at the top of K_H_G0_GRID (``SteadyState.overflow``, an upper bound on the losses they could add) are
#: below LOSS_OVERFLOW_TOL of the loss rate there, up to LOSS_E_CAP_EV (raising there): at G0 = 1e6 C54 and C96 converge at 45 eV,
#: C150 at 60 and C268 at 75 (multiphoton heating of large PAHs). The state counts are tilted where they would
#: overflow (``dos.count_tilt``). Until 2026-11-02 the ceiling dropped to 30 or 20 eV for N_C >~ 150 instead, which
#: underestimated their k_H at G0 = 1e6 46x (C150).
LOSS_E_MAX_EV, LOSS_DE_CM = 45.0, 200.0
#: the bin [cm^-1] of the "heat" responses' loss grids above LOSS_E_MAX_EV (``_response_loss_de``: the hot-gas and
#: cosmic-ray passages' and the ions' deposits to 335 eV, whose transfer grows as n^2): clean-up topic 9, F2, the user's
#: D4 (b). Against 200: k_H <= 2.8e-3, P_H(10 eV) <= 0.6 %, P_H(20, 40 eV) <= 5e-4 (topic 9 scan, M7). Only that set
#: (``_coarse_response``): the captures (whose ceiling passes 45 eV for z >= +1), the photon sets ("aug", "ion"), the
#: bases' sinks and every grid to LOSS_E_MAX_EV keep LOSS_DE_CM, so the photon-only cells are unchanged (review R3:
#: until then the ceiling alone decided, and every cation's capture response took 400).
RESPONSE_DE_CM = 400.0
LOSS_OVERFLOW_TOL, LOSS_STEP_EV, LOSS_E_CAP_EV = 1e-2, 15.0, 150.0
#: the deposit responses' loss grids (``_response_loss_ceiling``) rise above LOSS_E_MAX_EV in steps of this [eV]
RESPONSE_CEILING_STEP_EV = 10.0


def _response_loss_ceiling(top_ev):
    """Ceiling [eV] of the loss grid of a deposit response whose hardest deposit is ``top_ev``: LOSS_E_MAX_EV, or 5.5 eV
    above it (its upper bin and the old headroom) rounded up to RESPONSE_CEILING_STEP_EV, one value for
    ``deposit_response``'s yields, ``_sink_emission``'s sinks and ``deposit_response_seq`` (clean-up topic 8: they took
    top + 5.0 and top + 5.5, a new float per response set, so above 40 eV every loss grid was built twice per call and
    none was reused; hot-gas cells ran 14-18x slower under "sequential"). A loss yield at E depends on the bins below E
    alone (``CascadeModel.photon_yields``), so the step changes the yields only through the count tilt (round-off)."""
    need = float(top_ev) + 5.5
    if need <= LOSS_E_MAX_EV:
        return LOSS_E_MAX_EV
    return LOSS_E_MAX_EV + RESPONSE_CEILING_STEP_EV * np.ceil((need - LOSS_E_MAX_EV) / RESPONSE_CEILING_STEP_EV)


def _response_loss_de(e_max_ev, coarse=False):
    """The bin [cm^-1] of a deposit response's loss grid to ``e_max_ev`` (``_response_loss_ceiling``): RESPONSE_DE_CM
    for a "heat" response (``coarse``, ``_coarse_response``) above LOSS_E_MAX_EV, else LOSS_DE_CM."""
    return RESPONSE_DE_CM if coarse and float(e_max_ev) > LOSS_E_MAX_EV else LOSS_DE_CM


def _coarse_response(inp):
    """Whether ``_response_inputs``' ``inp`` is a "heat" set (its deposits are HEAT_NODES_EV exactly: no other set's
    are), the one whose loss grids take RESPONSE_DE_CM (review R3)."""
    e = np.asarray(inp[6], dtype=float)
    return e.shape == HEAT_NODES_EV.shape and bool(np.array_equal(e, HEAT_NODES_EV))


def _loss_converged(state, e_max_ev):
    """True if a loss cascade's ``SteadyState`` at the top of K_H_G0_GRID clamps few enough jumps (LOSS_OVERFLOW_TOL);
    raises if not at LOSS_E_CAP_EV (pahchem audit m5: it returned silently there)."""
    loss = sum(state.rates.values())
    if state.overflow <= LOSS_OVERFLOW_TOL * loss:
        return True
    if e_max_ev >= LOSS_E_CAP_EV:
        raise ValueError(f"multiphoton loss cascade not converged at {e_max_ev:g} eV (LOSS_E_CAP_EV): clamped jumps "
                         f"{state.overflow:.3e} s^-1 against a loss rate of {loss:.3e} s^-1")
    return False

#: hydrogenation states that emit per charge state: N_H0 and the ladder's N_H0-1 ... N_H0-3 (``StateBasis``)
N_EMITTING = 4
#: environments whose hydrogenation chains a Population keeps (``_chain_distributions``): the 48 cells of a PDRs4All
#: template, ~0.5 MB each for v4.00
CHAIN_MEMO = 64
#: what a deposit of the joint chain loses with its charge step, in its process name (``Population.joint_networks``)
JOINT_DEPOSIT_LOSS = {"H": "an H", "H2": "H2", "Hp": "a proton"}
#: environments whose flow coefficients and loss kernel a Population keeps (``_flow_terms``, ``_loss_kernel``): tens of
#: MB each for v4.00, and the charge fixed point and the flows' consumers ask for one environment at a time
FLOW_MEMO = 2
#: the charge fractions and the protons hot ions emit are iterated until no fraction moves by more than FISSION_TOL
#: (absolute, relative to itself): the small fractions to 1e-12 of themselves
FISSION_TOL, FISSION_ITER_MAX = (1e-18, 1e-12), 400
#: ``_anderson`` rejects a mixed row that moves any state more than a factor e^ANDERSON_LN_MAX (10) from g's row and takes
#: g's step instead (clean-up topic 7: once the leading states have converged the least squares is ill-conditioned, its
#: weights sqrt(x) leave the states holding ~1e-15 unconstrained, and the extrapolation put a whole row on a top charge
#: holding 1e-15; C54H18 in a dark cell at zeta 1e-16 without CR-UV never converged, while plain iteration does)
ANDERSON_LN_MAX = np.log(10.0)


@dataclass(frozen=True)
class StateSpectra:
    """Spectra of the states that hold molecules, one row each: ``rows[r]`` on the caller's grid is state (molecule
    ``s[r]``, charge slot ``slot[r]`` = z - zmin, hydrogenation N_H0 - ``k[r]``), at G0 = 1. The dense S[s, slot, k, i]
    is zero everywhere else: with the cold-limit ladder 91 % of v4.00 under the Orion Bar field (7329 of 78320 charge
    states live), 1.6 GB on the fit grid against these rows' 0.16 GB."""

    rows: np.ndarray             # (n_states, n_nu)
    s: np.ndarray
    slot: np.ndarray
    k: np.ndarray
    n_mol: int

    def _sum(self, values, groups, n_groups):
        from scipy.sparse import csr_matrix

        return np.asarray(csr_matrix((values, (groups, np.arange(self.s.size))), shape=(n_groups, self.s.size)) @ self.rows)

    def combine(self, W):
        """P[s, i] = sum over slot and k of W[s, slot, k] S[s, slot, k, i] (W: ``Population.emission_weights``)."""
        return self._sum(W[self.s, self.slot, self.k], self.s, self.n_mol)

    def by_slot(self, W, weights, n_slots):
        """Z[slot, i] = sum over s and k of weights[s] W[s, slot, k] S[s, slot, k, i]: the spectrum by charge slot."""
        return self._sum(np.asarray(weights)[self.s] * W[self.s, self.slot, self.k], self.slot, n_slots)

    def state(self, s, slot, k):
        """S[s, slot, k, :] (zeros for a state without a row)."""
        r = np.flatnonzero((self.s == s) & (self.slot == slot) & (self.k == k))
        return self.rows[r[0]] if r.size else np.zeros(self.rows.shape[1])


def deposit_grid(field, sigma, yield_):
    """The deposit grid of one state: E_DEP, and above it, where the state absorbs without ionising (a threshold above
    E_DEP's top, highly charged states in EUV fields), the photon nodes of E_PH up to the first at which every
    absorption ionises again."""
    non = np.asarray(sigma) * (1.0 - np.asarray(yield_, dtype=float)) * field.flux_on(E_PH)
    above = np.nonzero((E_PH > E_DEP[-1]) & (non > 0.0))[0]
    if not above.size:
        return E_DEP
    last = min(int(above[-1]) + 1, E_PH.size - 1)
    return np.concatenate([E_DEP, E_PH[(E_PH > E_DEP[-1]) & (np.arange(E_PH.size) <= last)]])


def deposit_spectrum(field, sigma, yield_, threshold_ev, ionising_heat, electron_ev, e_dep=None):
    """h(e_dep) [s^-1 eV^-1]: the rate at which absorptions leave internal energy E_dep in the molecule.

    Non-ionising absorptions, sigma (1 - Y) F, deposit the photon energy. Ionisations, sigma Y F, deposit the ion's
    internal energy if ``ionising_heat``, else nothing (as before 2026-10-22): E - threshold - <E_k>, with the
    electron's <E_k> on E_PH from ``electron_ev`` (``electron_energy``, so that the anion's detached electron and
    the energy left behind add up to the excess), required with ``ionising_heat`` (None otherwise). Until clean-up
    topic 3 (A5) it defaulted to ``photo.photoelectron_energy`` at the photon reference and partition 0.46, which no
    caller in pahchem used and which differed from ``Params``' defaults.
    Each photon bin's rate is split between its two neighbouring deposit bins, conserving the rate. ``e_dep``: the
    state's grid (``deposit_grid``; E_DEP by default).
    """
    e_dep = E_DEP if e_dep is None else e_dep
    F = field.flux_on(E_PH)
    y = np.asarray(yield_, dtype=float)
    non = np.asarray(sigma) * (1.0 - y) * F
    if np.any(non[E_PH > e_dep[-1]] > 0.0):
        raise ValueError("non-ionising absorption above the deposit grid (see deposit_grid)")
    h = np.interp(e_dep, E_PH, non, left=0.0, right=0.0)
    if ionising_heat:
        w = np.asarray(sigma) * y * F * _trapezoid_weights(E_PH)          # ionisations per photon bin [s^-1]
        if electron_ev is None:
            raise ValueError("ionising_heat needs electron_ev (electron_energy)")
        e_int = np.clip(E_PH - threshold_ev - np.asarray(electron_ev, dtype=float), 0.0, None)
        keep = (w > 0) & (e_int >= e_dep[0]) & (e_int <= e_dep[-1])
        i = np.clip(np.searchsorted(e_dep, e_int[keep], side="right") - 1, 0, e_dep.size - 2)
        f = (e_int[keep] - e_dep[i]) / (e_dep[i + 1] - e_dep[i])
        dep = np.zeros(e_dep.size)
        np.add.at(dep, i, (1.0 - f) * w[keep])
        np.add.at(dep, i + 1, f * w[keep])
        h = h + dep / _trapezoid_weights(e_dep)
    return h


def _trapezoid_weights(x):
    """w_i with sum_i w_i f_i = trapezoid(f, x)."""
    x = np.asarray(x, dtype=float)
    w = np.zeros(x.size)
    dx = np.diff(x)
    w[:-1] += 0.5 * dx
    w[1:] += 0.5 * dx
    return w


def _loss_ceiling(e_dep, h):
    """Ceiling of a state's loss cascade [eV]: LOSS_E_MAX_EV, or the same headroom above its hardest deposit."""
    top = float(e_dep[np.nonzero(h > 0.0)[0][-1]]) if np.any(h > 0.0) else 0.0
    return max(LOSS_E_MAX_EV, top + LOSS_E_MAX_EV - fields.LYMAN_EV)


def _loss_grid(freqs, einstein_a, e_max_ev=LOSS_E_MAX_EV, rf_levels=(), de_cm=LOSS_DE_CM):
    """(CascadeModel, E, counts, beta) of the multiphoton loss cascade up to ``e_max_ev``, cooling by IR and by the
    recurrent fluorescence of ``rf_levels``: the state counts tilted by beta where they would overflow
    (``dos.count_tilt``; the rates are those of the untilted counts)."""
    cm = _loss_model(freqs, einstein_a, e_max_ev, rf_levels, de_cm)
    top = cm.energy_cm[-1] + 200.0
    beta = dos.count_tilt(freqs, top)
    E, counts = dos.beyer_swinehart(freqs, top, beta=beta)
    if not (np.isfinite(counts).all() and np.isfinite(cm.k_modes).all()):
        raise ValueError(f"loss cascade to {e_max_ev:g} eV is not finite")
    return cm, E, counts, beta


#: the loss cascades of ``_loss_model`` of this process, keyed by their exact inputs; least recently used out past 256
#: MiB (335 eV grids hold ~30 MB each, 45 eV ones ~4 MB). Until clean-up topic 9 (A4) 32 models, keyed through
#: ``_feed`` (floats rounded), and ``_loss_grid`` built its own outside it.
_LOSS_MODEL_MEMO = _ByteLRU(256 * 2**20)


def _loss_model(freqs, einstein_a, e_max_ev, rf_levels=(), de_cm=LOSS_DE_CM):
    """``energy_me.CascadeModel(freqs, einstein_a, e_max_ev, de_cm, electronic=rf_levels)``: the loss cascade of
    ``_loss_grid`` (``_single_event_yields``, ``bare_event_yields``, ``superh_event_yields``) and of ``SeqCascade``,
    which ask for the same member's model one after the other (the sequential products' sinks and their cascade), from
    a memo keyed by the exact inputs: bitwise a new construction (CascadeModels are not mutated after it). Clean-up topic
    9, A4: until then ``_loss_grid`` built every one anew."""
    f_, a_ = np.asarray(freqs, dtype=float), np.asarray(einstein_a, dtype=float)
    key = (f_.tobytes(), a_.tobytes(), float(e_max_ev), float(de_cm), tuple(tuple(map(float, r)) for r in rf_levels))
    if key not in _LOSS_MODEL_MEMO:
        _LOSS_MODEL_MEMO[key] = energy_me.CascadeModel(freqs, einstein_a, e_max_ev * dos.CM_PER_EV, de_cm,
                                                       electronic=rf_levels)
    return _LOSS_MODEL_MEMO[key]


def _h_values(nh, h_even, h_odd, parent_odd=False):
    """((E0, dS), degeneracy) of the loss of one H from the member with ``nh`` H: the first loss's (``h_even``, degeneracy
    N_H) after an even number of H lost from the parent, the radical's (``h_odd``, West+18's second H, degeneracy 1)
    after an odd one. For an even-N_H0 parent that is N_H's parity; an odd-N_H0 parent (``parent_odd``) is a pi radical
    whose C-H bonds are the aromatic ones, so it starts on the first loss (until 2026-11-25 it took the radical's values,
    and its N_H0 - 1 the first loss's: pahchem audit, bug 4)."""
    return (h_even, nh) if (nh + int(parent_odd)) % 2 == 0 else (h_odd, 1)


def _h_loss_rate(freqs, E, counts, pick, nh, h_even, h_odd, beta=0.0, parent_odd=False):
    """RRKM H loss on the loss grid, with ``_h_values``' (E0, dS) and degeneracy."""
    (e0, ds), deg = _h_values(nh, h_even, h_odd, parent_odd)
    return rates.rrkm(E, counts, rates.transition_state_for_entropy(freqs, 3050.0, ds, n_scaled=5),
                      e0 * dos.CM_PER_EV, degeneracy=deg, beta=beta)[pick]


def _loss_tables(freqs, einstein_a, nh, h2_ok, h, h_even, h_odd, h2, grid=None, e_dep=None, e_max_ev=None, extra=(), *,
                 parent_odd=False, nodes=K_H_G0_GRID, rf_levels=()):
    """(k_H, k_H2, {name: k}) on K_H_G0_GRID for one hydrogenation state: RRKM sinks competing in its multiphoton cascade,
    with the channels ``extra`` of ``loss_extras``.
    ``grid``: this state's ``_loss_grid`` (to ``e_max_ev``) and H-loss rate, if already built ((cm, E, counts, beta),
    k_H(E)); ``e_dep``: the grid of the deposits ``h`` (``deposit_grid``; E_DEP by default); ``e_max_ev``: the
    ceiling to start from (``_loss_ceiling`` by default), raised until converged (LOSS_OVERFLOW_TOL)."""
    _, ch, states, _ = _loss_states(freqs, einstein_a, nh, h2_ok, h, h_even, h_odd, h2, grid, e_dep, e_max_ev, extra,
                                    parent_odd=parent_odd, nodes=nodes, rf_levels=rf_levels)
    out = {c: [s.rates[c] for s in states] for c in ch}
    kh2 = np.array(out["H2"]) if "H2" in out else np.zeros(K_H_G0_GRID.size)
    return np.array(out["H"]), kh2, {c: np.array(v) for c, v in out.items() if c not in ("H", "H2")}


def _loss_states(freqs, einstein_a, nh, h2_ok, h, h_even, h_odd, h2, grid=None, e_dep=None, e_max_ev=None, extra=(), *,
                 parent_odd=False, nodes=K_H_G0_GRID, rf_levels=()):
    """(CascadeModel, {channel: k(E)}, [SteadyState per node], ceiling [eV]) of ``_loss_tables``' converged cascade
    (its arguments): the tables are the states' rates; ``Population._seq_ladders`` also takes their P(E)."""
    e_dep = E_DEP if e_dep is None else e_dep
    e_max = _loss_ceiling(e_dep, h) if e_max_ev is None else e_max_ev
    while True:
        if grid is None:
            cm, E, counts, beta = _loss_grid(freqs, einstein_a, e_max, rf_levels)
            pick = np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)
            k_h = _h_loss_rate(freqs, E, counts, pick, nh, h_even, h_odd, beta, parent_odd)
        else:
            (cm, E, counts, beta), k_h = grid
            pick = np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)
            grid = None                                  # rebuilt above it if it does not converge
        ch = {"H": k_h}
        if h2_ok:
            ch["H2"] = rates.rrkm(E, counts, rates.transition_state_for_entropy(freqs, 3050.0, h2[1], n_scaled=5),
                                  h2[0] * dos.CM_PER_EV, degeneracy=2, beta=beta)[pick]
        ch |= _extra_rates(freqs, E, counts, pick, beta, extra)
        states = [cm.steady_state(e_dep, g * h, ch) for g in nodes]
        if _loss_converged(states[-1], e_max):
            return cm, ch, states, e_max
        e_max = min(e_max + LOSS_STEP_EV, LOSS_E_CAP_EV)


# -- the bare skeleton (N_H = 0) and its destruction (2026-11-04) ----------------------------------------------------
#: (a, b): a bare skeleton without PAHdb modes takes its parent's ``stripped(0)`` modes (their frequencies set its state
#: counts) with the Einstein A times R = a N_C^b, the ratio of the thermal IR power at 800 K of PAHdb v4.00's bare skeletons
#: to their parents' stripped(0). This law is the neutral one (z <= 0): 175 matched neutral pairs, N_C 14-96, rms x1.95
#: about the law; ~11 at N_C 20, 6.6 (C54), 5.9 (C66), 4.7 (C96); the N_C >= 50 pairs sit -0.15 in ln below it.
#: stripped(0) lacks the C-C bands that carry a bare skeleton's emission (``PAHSpecies.stripped``), so it would cool
#: 4-12x too slowly. Refitted in clean-up topic 6 (D-2; before (54.66, -0.522) on 166 pairs, within 10 % at N_C 24-216)
BARE_IR_LAW = (64.31, -0.571)
#: (a, b) and the N_C range of the cation law (z >= 1), the same ratio for PAHdb's bare cations over their cation
#: parents' stripped(0): 18 z = +1 pairs on four skeletons (C24, C54, C66, C96), rms x1.28; N_C is held at 24 and 96
#: outside that range (the user's D2 of 2026-12-16). A cation parent's stripped(0) already carries strong C-C bands, so
#: the neutral law cooled the cations 2-10x too fast (carbon loss x0.05-0.44 of PAHdb's own skeletons, A3(ii)); the
#: neutral law on the neutral parent was x3-800 off the other way. Leaving one skeleton out moves the held-out carbon
#: loss by x0.7-2.3 (impl/d2_bare_law_loo). Dications take it too (C96++ within x0.70-1.18 of PAHdb). A fit to
#: Bauschlicher & Ricca 2013's B3LYP intensities (PAHdb's source) on four skeletons: BP86 gives x1.9 (cation) and x3.6
#: (dication) less IR, the stated bracket
BARE_IR_LAW_CATION, BARE_IR_LAW_CATION_NC = (0.0505, 0.921), (24, 96)
#: folding of a bare flake into a cage (a fullerene: the PAH gone), (A [s^-1], E_a [eV]) in the inverse-Laplace form:
#: Berné, Montillaud & Joblin 2015 (A&A 577, A133) Table 2, a model (from the MD of C96 and C384 by Lebedeva+12, not
#: read here); for N_C >= BARE_FOLD_MIN_NC = 66 (the user's D5 of 2026-12-16; 60 before, Berné+15's "between 60 and 66
#: C" for the precursors, which is not a folding limit: they apply the rate to C66 only). Zhen+14 see planar C60H20+
#: fragment without forming a cage while C66 and C78 fold, after losing C2 first; Berné+15 fold first, "by many orders of
#: magnitude". The order here is Berné's: fold competes with C loss from N_H = 0 (UNRESOLVED U39). The change took the
#: fold sink from the 213 library molecules with N_C 60-65 (120 at C60, 72 at C64): their bare skeletons lose carbon
#: instead. With the pericondensed C2H2 (E2) the fold mattered only at G0 1e5 (Kurucz 40 kK cut at 13.6 eV, n_H 1e4):
#: events x0.0054 (median; x8.6e-6 to 1), carbon x1 (up to x202); at G0 <= 1e4 its share of the events was <= 8e-13
#: (all 213; without E2, an 8-molecule sample lived x1e6-1e9 longer at G0 1e2-1e5)
BARE_FOLD, BARE_FOLD_MIN_NC = (1.0e15, 4.0), 66
#: (Delta E [eV], k_F [s^-1]) of the bare skeleton's one effective recurrent-fluorescence level with ``Params.bare_rf``
#: (the user's D9 of 2026-12-16, opt-in): Léger+88 eq. 3, k_RF(E) = k_F rho(E - Delta E) / rho(E), through
#: ``cooling.recurrent_fluorescence_rates`` (f = k_F / (RF_A_PER_F nu^2) = 0.057 at 2 eV). An ad hoc stand-in, pending
#: computed levels of bare flakes (follow-up study S-RF); it agrees with Berné+15 eq. 1 within ~10 % at the crossing
#: (lit/scripts/rf_bare.out)
BARE_RF_LEVEL = (2.0, 1.0e7)
#: ``destruction_rates``' event keys other than the bare skeleton's channels, in the order "events" sums them
DESTRUCTION_LEAVES = ("C2H2", "explosions", "Cp", "cr_beyond", "hot_beyond", "knockout")


def bare_rf_levels(params):
    """((E_n [cm^-1], f), ...) of the bare skeleton's recurrent fluorescence: ``BARE_RF_LEVEL`` with ``Params.bare_rf``,
    else ()."""
    from pycalima.pahchem.cooling import RF_A_PER_F

    if not params.bare_rf:
        return ()
    e_cm = BARE_RF_LEVEL[0] * dos.CM_PER_EV
    return ((e_cm, BARE_RF_LEVEL[1] / (RF_A_PER_F * e_cm**2)),)


def bare_species(mol, z):
    """The bare skeleton of ``mol`` (N_H = 0) at charge z: PAHdb's (``Molecule.bare``, at z or the nearest charge it
    computed), else the charge-z parent's ``stripped(0)`` with its Einstein A times BARE_IR_LAW (z <= 0) or
    BARE_IR_LAW_CATION at N_C clipped to BARE_IR_LAW_CATION_NC (z >= 1; clean-up topic 6, D-1: until then BARE_IR_LAW at
    every z)."""
    if mol.bare:
        return mol.bare[min(mol.bare, key=lambda q: (abs(q - z), q))]
    st = mol.species[z].stripped(0)
    if z <= 0:
        (a, b), n, tag = BARE_IR_LAW, mol.nc, "BARE_IR_LAW"
    else:
        (a, b), n, tag = BARE_IR_LAW_CATION, float(np.clip(mol.nc, *BARE_IR_LAW_CATION_NC)), "BARE_IR_LAW_CATION"
    return replace(st, einstein_a=st.einstein_a * a * n ** b, source=f"{st.source} (bare, {tag})")


def bare_channels(mol, params):
    """((name, carbon atoms lost, form, A [s^-1] or dS [J/K/mol], E0 [eV]), ...): the bare skeleton's destruction channels,
    ``baseline.CARBON_LOSS[params.carbon_loss]`` (Léger+89 Table 2 by default: C, C2 and C3 from graphite sublimation) and,
    for N_C >= BARE_FOLD_MIN_NC, folding into a cage (BARE_FOLD, no carbon lost)."""
    from pycalima.pahchem.baseline import CARBON_LOSS

    form, frags = CARBON_LOSS[params.carbon_loss]
    out = [(name, int(n), form, float(a), float(e0)) for name, (n, a, e0) in frags.items()]
    if mol.nc >= BARE_FOLD_MIN_NC:
        out.append(("fold", 0, "ilt", BARE_FOLD[0], BARE_FOLD[1]))
    return tuple(out)


def _bare_rates(freqs, E, counts, pick, beta, channels):
    """{name: k(E) on the loss grid} of ``bare_channels``: inverse-Laplace (Léger+89 eq. 8) or RRKM with the C-C stretch."""
    out = {}
    for name, _, form, a, e0 in channels:
        if form == "ilt":
            k = rates.inverse_laplace_arrhenius(E, counts, a, e0 * dos.CM_PER_EV, beta=beta)
        else:
            k = rates.rrkm(E, counts, rates.transition_state_for_entropy(freqs, 1600.0, a, n_scaled=5), e0 * dos.CM_PER_EV,
                           beta=beta)
        out[name] = k[pick]
    return out


def bare_loss_table(freqs, einstein_a, channels, nc, z, yield_, shape, sigma_scale, threshold_ev, ionising_heat=False,
                    electron_ev=None, uv_cross_section=None, detach_ea=None, rf_levels=()):
    """{channel: rate [s^-1] on K_H_G0_GRID} of the bare skeleton (``freqs``, ``einstein_a``) at charge z under ``shape``:
    its ``bare_channels`` competing in its multiphoton cascade, heated as the state (its sigma, yield and deposits); the
    ceiling rises as ``_loss_tables``' does; ``rf_levels``: its recurrent fluorescence (``bare_rf_levels``), cooling it
    with the IR. Top-level, so it runs in worker processes."""
    field1 = _unit_field(shape)
    sigma = absorption_sigma(nc, z, E_PH, uv_cross_section, sigma_scale, detach_ea)
    e_dep = deposit_grid(field1, sigma, yield_)
    h = deposit_spectrum(field1, sigma, yield_, threshold_ev, ionising_heat, electron_ev, e_dep)
    if not np.any(h > 0.0):                          # no photon deposits (X-rays only): no photon-driven destruction
        return {c[0]: np.zeros(K_H_G0_GRID.size) for c in channels}
    f_ = np.asarray(freqs, dtype=float)
    e_max = _loss_ceiling(e_dep, h)
    while True:
        cm, E, counts, beta = _loss_grid(f_, einstein_a, e_max, rf_levels)
        pick = np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)
        ch = _bare_rates(f_, E, counts, pick, beta, channels)
        out = {c: [] for c in ch}
        for g in g0_nodes(shape):
            s = cm.steady_state(e_dep, g * h, ch)
            for c in ch:
                out[c].append(s.rates[c])
        if _loss_converged(s, e_max):
            return {c: np.array(v) for c, v in out.items()}
        e_max = min(e_max + LOSS_STEP_EV, LOSS_E_CAP_EV)


def _bare_inputs(mol, z, shape, de_cm, e_max_cm, params):
    """``bare_loss_table``'s inputs for state z of ``mol`` under ``shape``: the intact state's sigma, yield, threshold
    and deposits (the joint chain's threshold shifts, ``Population._threshold_shift``, are not applied to the bare
    skeleton; clean-up topic 6, G4)."""
    inp = _basis_inputs(mol, z, shape, de_cm, e_max_cm, params)
    sp = bare_species(mol, z)
    keep = ("nc", "z", "yield_", "shape", "sigma_scale", "threshold_ev", "ionising_heat", "electron_ev", "uv_cross_section",
            "detach_ea")
    rf = bare_rf_levels(params)
    return {k: inp[k] for k in keep if k in inp} | dict(freqs=np.asarray(sp.freqs_cm, dtype=float),
                                                        einstein_a=np.asarray(_einstein_a(sp, params), dtype=float),
                                                        channels=bare_channels(mol, params)) | (
        {"rf_levels": rf} if rf else {})                 # only with Params.bare_rf: the default keys are unchanged


def _bare_key(inp):
    h = hashlib.sha1(f"bare{BARE_VERSION}".encode() + physics_salt(inp.get("uv_cross_section")) + _shape_salt(inp["shape"])
                     + (f"rf{BARE_RF_VERSION}".encode() if inp.get("rf_levels") else b""))
    for v in (E_PH, E_DEP, g0_nodes(inp["shape"]), LOSS_E_MAX_EV, LOSS_DE_CM, LOSS_OVERFLOW_TOL, LOSS_STEP_EV,
              LOSS_E_CAP_EV, photo.PARTITION_NODES, photo.PHOTOELECTRON_PARTITION):
        _feed(h, v)
    for k in sorted(inp):
        h.update(k.encode())
        _feed(h, inp[k])
    return h.hexdigest()[:20]


def _build_bare(inp):
    return bare_loss_table(**inp)


def bare_event_yields(freqs, einstein_a, channels, e_max_ev, rf_levels=()):
    """(loss-grid energies [cm^-1], {channel: P(E)}): the single-event destruction yields of a bare skeleton after a deposit
    E (``CascadeModel.photon_yields``), for the deposits the tables do not hold (``Population._deposit_flows``);
    ``rf_levels`` as ``bare_loss_table``'s."""
    h = hashlib.sha1(b"bare-yields")
    for v in (np.asarray(freqs, dtype=float), np.asarray(einstein_a, dtype=float), tuple(channels), float(e_max_ev),
              LOSS_DE_CM) + ((tuple(rf_levels), BARE_RF_VERSION) if rf_levels else ()):
        _feed(h, v)
    key = h.hexdigest()
    if key not in _YIELD_MEMO:
        f_ = np.asarray(freqs, dtype=float)
        cl, E, counts, beta = _loss_grid(f_, einstein_a, e_max_ev, rf_levels)
        pick = np.rint(cl.energy_cm / (E[1] - E[0])).astype(int)
        _YIELD_MEMO[key] = (cl.energy_cm, cl.photon_yields(_bare_rates(f_, E, counts, pick, beta, channels)))
    return _YIELD_MEMO[key]


# -- C2H2 loss of the deep dehydrogenated states (clean-up topic 6, B1/B2) -------------------------------------------------


def deep_c2h2_members(mol, z, params):
    """N_H = 2 ... N_H0 - 4 of state z of ``mol`` that lose C2H2 (``loss_extras``): the deep dehydrogenated states, past the
    ladder's N_H0 ... N_H0 - 3, of a cation with catacondensed end rings (``Params.c2h2_loss``) or of a pericondensed one
    (``Params.c2h2_peri``, E2); () for z <= 0 or with the molecule's channel off. An assumption (UNRESOLVED U44): the end
    ring stays intact, and keeps anthracene+'s barrier, down to N_H = 2 (the pericondensed barrier is held likewise);
    N_H = 1 has no carbon channel (an explicit zero)."""
    cata = mol.edges.get("quartet", 0) > 0
    if z < 1 or (params.c2h2_loss if cata else params.c2h2_peri) is None:
        return ()
    return tuple(range(2, mol.nh - 3))


def _deep_inputs(mol, z, shape, de_cm, e_max_cm, params):
    """``deep_c2h2_table``'s inputs for state z of ``mol`` under ``shape``: the state's deposits (sigma, yield, threshold,
    as its basis), and per deep member its own ``stripped(n)`` modes, H2 class and ``loss_extras``, as the basis ladder
    builds N_H0 ... N_H0 - 3."""
    inp = _basis_inputs(mol, z, shape, de_cm, e_max_cm, params)
    keep = ("nc", "z", "yield_", "shape", "sigma_scale", "threshold_ev", "ionising_heat", "electron_ev", "uv_cross_section",
            "detach_ea", "h_even", "h_odd", "h2", "rf_levels", "parent_odd")
    solo = mol.edges.get("solo", 0)
    members = []
    for n in deep_c2h2_members(mol, z, params):
        sp = mol.species[z].stripped(n)
        members.append((np.asarray(sp.freqs_cm, dtype=float), np.asarray(_einstein_a(sp, params), dtype=float), int(n),
                        bool((mol.nh - n) % 2 == 0 and n > solo), loss_extras(mol, z, n, params)))
    return {k: inp[k] for k in keep if k in inp} | {"members": tuple(members)}


def deep_c2h2_table(nc, z, yield_, shape, sigma_scale, threshold_ev, members, h_even, h_odd, h2, ionising_heat=False,
                    electron_ev=None, uv_cross_section=None, detach_ea=None, rf_levels=(), parent_odd=False):
    """C2H2-loss rates [s^-1] on the shape's G0 nodes, [member, node], of the deep members (``deep_c2h2_members``) of one
    state: each its own ``_loss_tables`` (stripped(n) modes, H, H2, C2H2 and proton emission competing in its multiphoton
    cascade) on the state's deposits, as the basis ladder's members. Top-level, so it runs in worker processes."""
    nodes = g0_nodes(shape)
    out = np.zeros((len(members), nodes.size))
    field1 = _unit_field(shape)
    sigma = absorption_sigma(nc, z, E_PH, uv_cross_section, sigma_scale, detach_ea)
    e_dep = deposit_grid(field1, sigma, yield_)
    h = deposit_spectrum(field1, sigma, yield_, threshold_ev, ionising_heat, electron_ev, e_dep)
    if not np.any(h > 0.0):                          # no photon deposits: no photon-driven loss
        return out
    for i, (f_, a_, n_, ok_, extra) in enumerate(members):
        kx = _loss_tables(f_, a_, n_, ok_, h, h_even, h_odd, h2, None, e_dep, None, extra, parent_odd=parent_odd,
                          nodes=nodes, rf_levels=rf_levels)[2]
        out[i] = kx.get("C2H2", 0.0)
    return out


def _deep_key(inp):
    # BASIS_VERSION (in ``physics_salt`` since topic 9, B1) too: the deep tables run on the bases' machinery (review R6)
    h = hashlib.sha1(f"deep-c2h2{DEEP_C2H2_VERSION}".encode() + physics_salt(inp.get("uv_cross_section")) + _shape_salt(inp["shape"]))
    for v in (E_PH, E_DEP, g0_nodes(inp["shape"]), LOSS_E_MAX_EV, LOSS_DE_CM, LOSS_OVERFLOW_TOL, LOSS_STEP_EV,
              LOSS_E_CAP_EV, photo.PARTITION_NODES, photo.PHOTOELECTRON_PARTITION):
        _feed(h, v)
    for k in sorted(inp):
        h.update(k.encode())
        _feed(h, inp[k])
    return h.hexdigest()[:20]


def _build_deep(inp):
    return deep_c2h2_table(**inp)


# -- super-hydrogenated states (Params.hydrogen_chain = "joint", 2026-11-08) ---------------------------------------------

#: Boschman+15 (arXiv 1504.08276) Table A.1: coronene's H-addition barriers [eV] above N_H0, on the neutral's step
#: N_H0 + j -> N_H0 + j + 1 (from its closed-shell states, j even); the cation's are the same one H later (j odd), and
#: the other steps have none. ``Params.superh_chemistry = "deep"`` takes them from j = SUPERH_KEPT_STEPS on, for every
#: molecule (they are coronene's; the user's choice of 2026-11-15)
BOSCHMAN15_BARRIERS_EV = {0: 0.028, 2: 0.046, 4: 0.064, 6: 0.035, 8: 0.030, 10: 0.052, 12: 0.033, 14: 0.033, 16: 0.039,
                          18: 0.034, 20: 0.049, 22: 0.049}
#: Cazaux+16 (Sci. Rep. 6, 19835, p. 4) MPW1K barriers [eV] of coronene's cation on its closed-shell (magic-number) steps
#: +5 -> +6, +11 -> +12, +17 -> +18, 2-8x Boschman+15's there (``Params.superh_magic_barriers``). Their zero-point
#: convention is unclear (Table 1 has 0.01 against a parenthesised 0.06), so these may be ~0.05 eV low
CAZAUX16_MAGIC_EV = {5: 0.11, 11: 0.17, 17: 0.32}
#: ``Params.superh_cation_kept``: the cation's barriers [eV] on its first four extra H, step j (after an odd parent's
#: shift) -> j + 1, the others none. "boschman12": Boschman+12 (ApJ 761, L33), coronene+ in an ion trap, 72 +- 6 meV on
#: the second extra H and 40-43 (+- 8) meV on the fourth, the text after their eq. 6 (measured); "boschman15": Boschman+15
#: Table A.1 one step on (the cations' pattern, "Boschman in prep."); "andrews16": none (Andrews+16's flat rate)
SUPERH_CATION_KEPT_EV = {"boschman12": {1: 0.072, 3: 0.043}, "boschman15": {1: 0.028, 3: 0.046}, "andrews16": {}}
#: the steps N_H0 + j -> N_H0 + j + 1 with j below this that "deep" keeps as BaselineModel has them (the user's choice
#: of 2026-11-15): 0.06 / 0.035 eV on the neutral's first and third, none on the cation's
SUPERH_KEPT_STEPS = 4
#: the deepest ladder of "deep": Boschman+15's table ends at +24 (coronene fully hydrogenated)
SUPERH_DEEP_MAX = 24
#: Murga+22 (arXiv 2111.05583) Table 3: E0 = a + b x [eV] of the C2H2 loss of a super-hydrogenated state, x = N_H / N_H0,
#: for Z < 0, Z = 0, Z > 0, with dS 10.0 cal K^-1 mol^-1. Fitted to Rapacioli+18's fragmentation of hydrogenated coronene:
#: "a parameter describing the yield of destruction rather than the activation energy". Their ladder's top bin is
#: centred on x = 1.74, which holds E0 above it (``Params.superh_carbon_loss = "murga22"``, a labelled bracket;
#: MURGA22_X_TOP is our choice: Murga+22 fit to x = 2)
MURGA22_C2H2_E0 = {-1: (7.3, -2.7), 0: (7.5, -2.9), 1: (7.2, -2.6)}
MURGA22_C2H2_DS = 10.0 * 4.184
MURGA22_X_TOP = 1.74


def _check_superh(params):
    for name, ok in (("superh_chemistry", ("andrews16", "deep")), ("superh_magic_barriers", ("cazaux16", "boschman15")),
                     ("superh_carbon_loss", ("none", "murga22")), ("superh_anion_barriers", ("neutral", "cation")),
                     ("superh_cation_kept", tuple(SUPERH_CATION_KEPT_EV)), ("eley_rideal_norm", ("molecule", "aliphatic_site"))):
        if getattr(params, name) not in ok:
            raise ValueError(f"{name} must be one of {ok}, not {getattr(params, name)!r}")
    if params.superh_chemistry == "deep" and params.eley_rideal_norm != "molecule":
        raise ValueError('superh_chemistry "deep" takes Eley-Rideal per extra H; eley_rideal_norm sets "andrews16" only')
    if params.superh_chemistry == "deep" and int(params.superh_levels) > SUPERH_DEEP_MAX:
        raise ValueError(f'superh_chemistry "deep" holds at most {SUPERH_DEEP_MAX} extra H (Boschman+15), '
                         f"not superh_levels = {params.superh_levels}")


def superh_e0(params, z):
    """E0 [eV] of the loss of an extra H at charge z: ``Params.h_superh_e0`` (Z <= 0, Z > 0), Andrews+16 as BaselineModel."""
    return float(params.h_superh_e0[1 if z > 0 else 0])


def superh_addition_barrier(j, z, params, parent_odd=False):
    """The barrier [eV] of the H addition N_H0 + j -> N_H0 + j + 1 at charge z (anions as neutrals, or as cations with
    ``Params.superh_anion_barriers = "cation"``), by
    ``Params.superh_chemistry``: "andrews16", BaselineModel's on the neutral (0.06 / 0.035 eV on its first and third
    extra H), the cation's ``Params.superh_cation_kept`` (SUPERH_CATION_KEPT_EV; BaselineModel's none with "andrews16");
    "deep", those below SUPERH_KEPT_STEPS and above them Boschman+15's alternation
    (BOSCHMAN15_BARRIERS_EV), the cation's magic-number steps at ``Params.superh_magic_barriers``' ("cazaux16":
    CAZAUX16_MAGIC_EV; "boschman15": the table's). The pattern follows the electron count: an odd-N_H0 parent
    (``parent_odd``, a pi radical) is one step along it, so its first extra H closes the shell without a barrier
    (since 2026-11-25; pahchem audit, bug 4)."""
    j = j + int(parent_odd)
    _check_superh(params)
    if z < 0 and params.superh_anion_barriers == "cation":
        z = 1
    if params.superh_chemistry == "andrews16" or j < SUPERH_KEPT_STEPS:
        return SUPERH_CATION_KEPT_EV[params.superh_cation_kept].get(j, 0.0) if z > 0 else {0: 0.06, 2: 0.035}.get(j, 0.0)
    if z > 0:
        if params.superh_magic_barriers == "cazaux16" and j in CAZAUX16_MAGIC_EV:
            return CAZAUX16_MAGIC_EV[j]
        return BOSCHMAN15_BARRIERS_EV.get(j - 1, 0.0)
    return BOSCHMAN15_BARRIERS_EV.get(j, 0.0)


def superh_c2h2_e0(nh0, levels, z):
    """[E0 [eV]] of ``MURGA22_C2H2_E0``'s C2H2 loss of N_H0 + j, j = 1 ... ``levels``, at charge z (x held at
    MURGA22_X_TOP above it)."""
    a, b = MURGA22_C2H2_E0[int(np.sign(z))]
    return [a + b * min((nh0 + j) / nh0, MURGA22_X_TOP) for j in range(1, levels + 1)]


def _superh_rates(freqs, E, counts, pick, beta, levels, e0_ev, ds, c2h2_e0=None):
    """([k_j(E)], [k_C,j(E)] or None) on the loss grid, j = 1 ... ``levels``: the loss of one of the j extra H of state
    N_H0 + j, RRKM with E0 ``e0_ev`` and dS(1000 K) ``ds``, its transition state built as the aromatic H loss's, path
    degeneracy j (as BaselineModel), on the parent's modes (the extra H's own, CH2 groups, are not computed); with
    ``c2h2_e0`` (one E0 per level, ``superh_c2h2_e0``) the C2H2 loss, dS MURGA22_C2H2_DS, the C-C stretch as reaction
    coordinate and one path (as ``loss_extras``' end-ring channel)."""
    k1 = rates.rrkm(E, counts, rates.transition_state_for_entropy(freqs, 3050.0, ds, n_scaled=5), e0_ev * dos.CM_PER_EV,
                    degeneracy=1, beta=beta)[pick]
    kc = None
    if c2h2_e0 is not None:
        kc = [_extra_rates(freqs, E, counts, pick, beta, (("C2H2", e0, MURGA22_C2H2_DS, 1.0, 1600.0),))["C2H2"]
              for e0 in c2h2_e0]
    return [j * k1 for j in range(1, levels + 1)], kc


def _superh_outcomes(cm, kh, kc, e0_ev, chain):
    """[Q_j], j = 0 ... levels: Q_j[n, bin] (n = 0 ... j, and j + 1 for "C") the outcome of one heating event of N_H0 + j
    started in a bin of ``cm``'s grid, cooling with no further photon: n extra H lost and the molecule left intact, or
    (row j + 1) lost to C2H2 (``kc``). With ``chain`` each H loss leaves its product N_H0 + j - 1 at E - E0 (the kinetic
    energy release, ~0.1-0.2 eV, neglected: a slight overestimate of the losses), which may lose again
    (``CascadeModel.photon_yields`` with the product's outcomes as channels: exact on the grid); without, one H at most
    (the product is not followed)."""
    Q = [np.vstack([np.ones(cm.n), np.zeros(cm.n)])]
    e_after = cm.energy_cm - e0_ev * dos.CM_PER_EV
    for j in range(1, len(kh) + 1):
        k_h = kh[j - 1]
        k_c = kc[j - 1] if kc is not None else np.zeros(cm.n)
        if chain:     # the product's outcomes at E - E0 (cold, Q[0] = no loss, below the grid)
            prev = np.array([np.interp(e_after, cm.energy_cm, q, left=q[0]) for q in Q[j - 1]])
        else:
            prev = np.zeros((j + 1, cm.n))
            prev[0] = 1.0
        ch = {n: k_h * prev[n - 1] for n in range(1, j + 1)}
        ch["C"] = k_c + k_h * prev[j]
        Y = cm.photon_yields(ch)
        q = np.zeros((j + 2, cm.n))
        for n in range(1, j + 1):
            q[n] = Y[n]
        q[j + 1] = Y["C"]
        q[0] = np.clip(1.0 - q[1:].sum(axis=0), 0.0, 1.0)
        Q.append(q)
    return Q


def superh_loss_table(freqs, einstein_a, nc, z, yield_, shape, sigma_scale, threshold_ev, levels, e0_ev, ds,
                      ionising_heat=False, electron_ev=None, uv_cross_section=None, detach_ea=None, chain=False,
                      c2h2_e0=None, rf_levels=()):
    """{"H": k[j - 1, n - 1, K_H_G0_GRID], "C2H2": k[j - 1, K_H_G0_GRID]} [s^-1]: the photon-driven losses of the
    super-hydrogenated states N_H0 + j, j = 1 ... ``levels``, of charge z under ``shape``: the events that remove n of its
    extra H (n = 1 ... j), and those that end in C2H2 loss (``c2h2_e0``, else 0). ``_superh_rates`` in the state's
    multiphoton cascade, heated as the state (its sigma, yield and deposits); each H loss at energy E followed by its
    product's single event from E - E0 with ``chain`` (``_superh_outcomes``), else one H per event. The events' rates
    sum to the first loss's at every level. The ceiling rises as ``_loss_tables``' does. Top-level, so it runs in worker
    processes."""
    field1 = _unit_field(shape)
    sigma = absorption_sigma(nc, z, E_PH, uv_cross_section, sigma_scale, detach_ea)
    e_dep = deposit_grid(field1, sigma, yield_)
    h = deposit_spectrum(field1, sigma, yield_, threshold_ev, ionising_heat, electron_ev, e_dep)
    out = {"H": np.zeros((levels, levels, K_H_G0_GRID.size)), "C2H2": np.zeros((levels, K_H_G0_GRID.size))}
    if levels == 0 or not np.any(h > 0.0):           # no photon deposits (X-rays only): no photon-driven loss
        return out
    f_ = np.asarray(freqs, dtype=float)
    e_max = _loss_ceiling(e_dep, h)
    while True:
        cm, E, counts, beta = _loss_grid(f_, einstein_a, e_max, rf_levels)
        pick = np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)
        kh, kc = _superh_rates(f_, E, counts, pick, beta, levels, e0_ev, ds, c2h2_e0)
        Q = _superh_outcomes(cm, kh, kc, e0_ev, chain) if chain else None
        e_after = cm.energy_cm - e0_ev * dos.CM_PER_EV
        done = True
        for j, k in enumerate(kh, start=1):
            sinks = {"H": k} if kc is None else {"H": k, "C2H2": kc[j - 1]}
            prev = None
            if Q is not None:
                prev = np.array([np.interp(e_after, cm.energy_cm, q, left=q[0]) for q in Q[j - 1]])
            for g, gi in enumerate(g0_nodes(shape)):
                s = cm.steady_state(e_dep, gi * h, sinks)
                if prev is None:
                    out["H"][j - 1, 0, g] = s.rates["H"]
                    out["C2H2"][j - 1, g] = s.rates.get("C2H2", 0.0)
                else:                                 # the first loss's flux at each E, split by its product's outcome
                    flux = s.probability * k
                    out["H"][j - 1, :j, g] = prev[:j] @ flux
                    out["C2H2"][j - 1, g] = s.rates.get("C2H2", 0.0) + prev[j] @ flux
            done = done and _loss_converged(s, e_max)
        if done:
            return out
        e_max = min(e_max + LOSS_STEP_EV, LOSS_E_CAP_EV)


def _superh_inputs(mol, z, shape, de_cm, e_max_cm, params):
    """``superh_loss_table``'s inputs for state z of ``mol`` under ``shape``: the state's own (parent) modes; "deep"
    (``Params.superh_chemistry``) adds the chain, "murga22" (``Params.superh_carbon_loss``) the C2H2 loss's E0s (each only
    when set, so the stored tables of the default keep their keys)."""
    _check_superh(params)
    inp = _basis_inputs(mol, z, shape, de_cm, e_max_cm, params)
    keep = ("nc", "z", "yield_", "shape", "sigma_scale", "threshold_ev", "ionising_heat", "electron_ev", "uv_cross_section",
            "detach_ea", "freqs", "einstein_a", "rf_levels")
    out = {k: inp[k] for k in keep if k in inp} | dict(levels=int(params.superh_levels), e0_ev=superh_e0(params, z),
                                                       ds=float(params.h_superh_ds))
    if params.superh_chemistry == "deep":
        out["chain"] = True
    if params.superh_carbon_loss == "murga22":
        out["c2h2_e0"] = tuple(superh_c2h2_e0(mol.nh, int(params.superh_levels), z))
    return out


def _superh_key(inp):
    h = hashlib.sha1(f"superh{SUPERH_VERSION}".encode() + physics_salt(inp.get("uv_cross_section")) + _shape_salt(inp["shape"]))
    for v in (E_PH, E_DEP, g0_nodes(inp["shape"]), LOSS_E_MAX_EV, LOSS_DE_CM, LOSS_OVERFLOW_TOL, LOSS_STEP_EV,
              LOSS_E_CAP_EV, photo.PARTITION_NODES, photo.PHOTOELECTRON_PARTITION):
        _feed(h, v)
    for k in sorted(inp):
        h.update(k.encode())
        _feed(h, inp[k])
    return h.hexdigest()[:20]


def _build_superh(inp):
    return superh_loss_table(**inp)


def superh_event_yields(freqs, einstein_a, levels, e0_ev, ds, e_max_ev, chain=False, c2h2_e0=None, rf_levels=()):
    """(loss-grid energies [cm^-1], [Q_j]): ``_superh_outcomes`` of N_H0 + j, j = 0 ... levels, after a deposit E
    (Q_j[n] n extra H lost, Q_j[j + 1] C2H2), for the deposits the tables do not hold (``Population._deposit_flows``)."""
    h = hashlib.sha1(b"superh-yields")
    for v in ((np.asarray(freqs, dtype=float), np.asarray(einstein_a, dtype=float), int(levels), float(e0_ev), float(ds),
               float(e_max_ev), LOSS_DE_CM, bool(chain), () if c2h2_e0 is None else tuple(c2h2_e0))
              + ((tuple(rf_levels),) if rf_levels else ())):
        _feed(h, v)
    key = h.hexdigest()
    if key not in _YIELD_MEMO:
        f_ = np.asarray(freqs, dtype=float)
        cl, E, counts, beta = _loss_grid(f_, einstein_a, e_max_ev, rf_levels)
        pick = np.rint(cl.energy_cm / (E[1] - E[0])).astype(int)
        kh, kc = _superh_rates(f_, E, counts, pick, beta, levels, e0_ev, ds, c2h2_e0)
        _YIELD_MEMO[key] = (cl.energy_cm, _superh_outcomes(cl, kh, kc, e0_ev, chain))
    return _YIELD_MEMO[key]


def _cascade_start(freqs, einstein_a, nc, z, yield_, shape, de_cm, e_max_cm, sigma_scale, recomb_ev, threshold_ev,
                   ionising_heat, electron_ev, uv_cross_section, detach_ea=None, rf_levels=()):
    """(h(e_dep), k_up, recombination power, CascadeModel, start, e_dep) of one state at G0 = 1, e_dep its
    ``deposit_grid``; the model and start are None when nothing is left to emit (every absorption ionises or
    detaches, and no recombination heats). The cascade reaches ``e_max_cm``, or 0.5 eV above the state's hardest
    deposit and its recombination energy where those lie higher (highly charged states)."""
    field1 = _unit_field(shape)
    sigma = absorption_sigma(nc, z, E_PH, uv_cross_section, sigma_scale, detach_ea)
    e_dep = deposit_grid(field1, sigma, yield_)
    h = deposit_spectrum(field1, sigma, yield_, threshold_ev, ionising_heat, electron_ev, e_dep)
    k_up = float(photo.ionisation_rate(field1, sigma, yield_, E_PH))
    recomb_power = k_up * recomb_ev * dos.CM_PER_EV
    if not np.any(h > 0.0) and recomb_power <= 0.0:
        return h, k_up, recomb_power, None, None, e_dep
    need = (max(float(e_dep[-1]), recomb_ev) + 0.5) * dos.CM_PER_EV
    cm = energy_me.CascadeModel(freqs, einstein_a, e_max_cm if need <= e_max_cm else need, de_cm, electronic=rf_levels)
    # molecules placed on the cascade grid by the deposits (trapezoid over e_dep, split between the two
    # neighbouring bins) and the recombinations, then followed down once: the same photons as weighting
    # emission.cascade_photons by them, in O(modes x bins) instead of O(modes x bins^2)
    e = e_dep * dos.CM_PER_EV / cm.de_cm
    j = np.floor(e).astype(int)
    w = e - j
    start = np.zeros(cm.n)
    hw = h * _trapezoid_weights(e_dep)
    np.add.at(start, j, (1.0 - w) * hw)
    np.add.at(start, j + 1, w * hw)
    if recomb_power > 0.0:
        x = recomb_ev * dos.CM_PER_EV / cm.de_cm
        i0 = int(np.floor(x))
        start[i0] += k_up * (1.0 - (x - i0))
        start[i0 + 1] += k_up * (x - i0)
    return h, k_up, recomb_power, cm, start, e_dep


def emission_temperature_shares(freqs, einstein_a, nc, z, yield_, shape, de_cm, e_max_cm, sigma_scale, recomb_ev=0.0,
                                threshold_ev=0.0, ionising_heat=False, electron_ev=None, uv_cross_section=None,
                                detach_ea=None, rf_levels=(), **_):
    """W[class, T bin]: how each mode class's IR power is spread over emission temperature (``band_conventions``)
    for the state of these ``_basis_inputs`` (N_H0; the dehydrogenated states take the same shares). The cascade
    of ``build_state_basis``, followed per bin; zeros when the state does not emit."""
    from pycalima.pahchem import band_conventions as bc

    _, _, _, cm, start, _ = _cascade_start(np.asarray(freqs, dtype=float), einstein_a, nc, z, yield_, shape, de_cm, e_max_cm,
                                           sigma_scale, recomb_ev, threshold_ev, ionising_heat, electron_ev, uv_cross_section,
                                           detach_ea, rf_levels)
    if cm is None:
        return np.zeros((bc.N_CLASSES, bc.T_MID.size))
    X = emission.emission_by_energy(cm, start)
    return bc.class_temperature_shares(freqs, X, bc.bin_temperatures(freqs, cm.energy_cm))


#: per-bond intensity of an aliphatic over an aromatic C-H stretch, z <= 0 and z >= 1: Yang+20 Table 9, the means of
#: their per-molecule ratios (the ratios of the means, 2.01 / 5.07, are the bracket); ``superh_modes``
SUPERH_ALIPHATIC_RATIO = {"neutral": 1.98, "cation": 7.73}
#: where ``superh_modes`` places the aliphatic C-H stretches [cm^-1] (Pauzat & Ellinger 01: 3.38-3.50 um)
SUPERH_ALIPHATIC_CM = (2850.0, 2950.0)


def superh_modes(freqs, einstein_a, nh0, j, z):
    """(freqs, A) of the super-hydrogenated N_H0 + j on the parent's modes (``Params.superh_emission`` "ch_split"; clean-up
    topic 8, I1): the aromatic C-H stretches (``molecule.CH_STRETCH_CM``) at A x (N_H0 - j) / N_H0 (``hydrogen_observables
    .ch_counts``), and 2j aliphatic stretches spread evenly over SUPERH_ALIPHATIC_CM, each of SUPERH_ALIPHATIC_RATIO x the
    parent's mean aromatic intensity per bond (intensity A / nu^2). The parent's other modes stay: the 3j modes a C-H bond
    adds besides its stretch, and the softer skeleton, are not modelled."""
    from pycalima.pahchem.molecule import CH_STRETCH_CM

    f, a = np.asarray(freqs, dtype=float), np.asarray(einstein_a, dtype=float).copy()
    st = (f >= CH_STRETCH_CM[0]) & (f < CH_STRETCH_CM[1])
    s_bond = float(np.sum(a[st] / f[st] ** 2)) / nh0
    a[st] *= (nh0 - j) / nh0
    f_ali = np.linspace(*SUPERH_ALIPHATIC_CM, 2 * j)
    r = SUPERH_ALIPHATIC_RATIO["neutral" if z <= 0 else "cation"]
    return np.concatenate([f, f_ali]), np.concatenate([a, r * s_bond * f_ali ** 2])


def _extra_members(mol, z, params, deep):
    """((freqs, A, N_H), ...): the states ``deep_state_emission`` follows for (mol, z): with ``deep`` those below the
    ladder, N_H0 - N_EMITTING ... 1 on ``PAHSpecies.stripped`` and N_H = 0 on ``bare_species`` (F1); with
    ``Params.superh_emission`` "ch_split" the super-hydrogenated N_H0 + 1 ... N_H0 + superh_levels (``superh_modes``, I1)."""
    out = []
    if deep:
        for n in range(mol.nh - N_EMITTING, -1, -1):
            s_ = bare_species(mol, z) if n == 0 else mol.species[z].stripped(n)
            out.append((np.asarray(s_.freqs_cm, dtype=float), _einstein_a(s_, params), n))
    if params.superh_emission == "ch_split":
        sp = mol.species[z]
        for j in range(1, int(params.superh_levels) + 1):
            out.append((*superh_modes(sp.freqs_cm, _einstein_a(sp, params), mol.nh, j, z), mol.nh + j))
    return tuple(out)


def _deep_emit_inputs(mol, z, shape, de_cm, e_max_cm, params, deep=True):
    """``_basis_inputs`` of (mol, z) and "deep": ``_extra_members`` (clean-up topic 8, F1 and I1)."""
    return _basis_inputs(mol, z, shape, de_cm, e_max_cm, params) | {"deep": _extra_members(mol, z, params, deep)}


def _deep_emit_groups(mol, z, shape, de_cm, e_max_cm, params, deep, shifts):
    """[(indices, inputs)]: ``_deep_emit_inputs`` split by the members' threshold shifts ``shifts`` (one per
    ``_extra_members`` entry; the joint chain's, clean-up topic 8 M2): each group's "deep" the members at one shift d, on
    ``_basis_inputs`` at d. One group, the unsplit inputs, when every shift is 0."""
    inp = _deep_emit_inputs(mol, z, shape, de_cm, e_max_cm, params, deep)
    if not any(shifts):
        return [(tuple(range(len(inp["deep"]))), inp)]
    out = []
    for d in sorted(set(shifts)):
        idx = tuple(j for j, dj in enumerate(shifts) if dj == d)
        out.append((idx, _basis_inputs(mol, z, shape, de_cm, e_max_cm, params, d)
                    | {"deep": tuple(inp["deep"][j] for j in idx)}))
    return out


def _deep_emit_key(inp):
    return f"d{DEEP_EMIT_VERSION}-{_basis_key(inp)}"


def deep_state_emission(freqs, einstein_a, nc, z, yield_, shape, de_cm, e_max_cm, sigma_scale, recomb_ev=0.0,
                        threshold_ev=0.0, ionising_heat=False, electron_ev=None, uv_cross_section=None, detach_ea=None,
                        rf_levels=(), deep=(), **_):
    """((IR power per mode, RF power), ...) [cm^-1 s^-1 at G0 = 1] of the states below the ladder (``_deep_emit_inputs``'
    "deep", in its order), heated by the deposits of the state's basis (sigma and yield do not depend on N_H), each on
    its own modes and the same cascade grid as the ladder (``build_state_basis``; clean-up topic 8, F1). Sink-free under
    every ``loss_products``: their losses take nothing from their IR here (an upper bound on it)."""
    _, _, _, cm, start, _ = _cascade_start(np.asarray(freqs, dtype=float), einstein_a, nc, z, yield_, shape, de_cm, e_max_cm,
                                           sigma_scale, recomb_ev, threshold_ev, ionising_heat, electron_ev, uv_cross_section,
                                           detach_ea, rf_levels)
    out = []
    for f_, a_, _ in deep:
        if cm is None:
            out.append((np.zeros(len(f_)), 0.0))
            continue
        out.append(_ir_and_rf(energy_me.CascadeModel(f_, a_, (cm.n - 1) * cm.de_cm, de_cm, electronic=rf_levels), start))
    return tuple(out)


def _build_deep_emission(inp):
    return deep_state_emission(**inp)


def _basis_input_power(freqs, einstein_a, nc, z, yield_, shape, de_cm, e_max_cm, sigma_scale, recomb_ev=0.0,
                       threshold_ev=0.0, ionising_heat=False, electron_ev=None, uv_cross_section=None, detach_ea=None,
                       rf_levels=(), **_):
    """(absorbed + recombination [cm^-1 s^-1 at G0 = 1], k_up [s^-1 at G0 = 1]) of ``build_state_basis`` for these
    ``_basis_inputs``, by the same expressions (bitwise its ``StateBasis.absorbed + recombination`` and ``k_up``)
    without the cascade: a state that takes no basis of its own (the joint chain's shifted states below the ladder;
    clean-up topic 8, M2)."""
    h, k_up, recomb_power, cm, _, e_dep = _cascade_start(np.asarray(freqs, dtype=float), einstein_a, nc, z, yield_, shape,
                                                      de_cm, e_max_cm, sigma_scale, recomb_ev, threshold_ev,
                                                      ionising_heat, electron_ev, uv_cross_section, detach_ea, rf_levels)
    if cm is None:
        return 0.0, k_up
    if not np.any(h > 0.0):
        return 0.0 + float(recomb_power), k_up
    return float(np.trapezoid(h * e_dep * dos.CM_PER_EV, e_dep)) + float(recomb_power), k_up


def _composite_basis(b, shifted):
    """The joint chain's composite of the intact basis ``b`` and ``shifted`` [StateBasis or None per member k] (clean-up
    topic 8, M2): member k >= 1's IR, RF, loss tables, sinks and products, photon heating and recombination power from
    shifted[k] (the basis at member k's own threshold, full ladder), the rest (k_up, member 0) from ``b``. Each
    shifted basis has the same members, so member k of it is member k here."""
    from dataclasses import replace as _replace

    # the members' modes: the intact basis's, or a shifted one's where the intact state emits nothing (no ladder)
    freqs = max([b.ladder_freqs] + [x.ladder_freqs for x in shifted if x is not None], key=len)
    n_l = len(freqs)

    def member(x, k):
        """member k >= 1 of basis x: (IR per mode, RF power)."""
        if k - 1 < len(x.ladder_emitted):
            return x.ladder_emitted[k - 1], (x.ladder_rf_power[k - 1] if k - 1 < len(x.ladder_rf_power) else 0.0)
        return np.zeros(len(freqs[k - 1])), 0.0

    em, rf = [], []
    for k in range(1, n_l + 1):
        e_, r_ = member(shifted[k] if shifted[k] is not None else b, k)
        em.append(e_)
        rf.append(r_)
    tabs = {}
    for name in ("ladder_h", "ladder_h2", "ladder_c2h2", "ladder_hp"):
        t = getattr(b, name)
        t = np.zeros((4, K_H_G0_GRID.size)) if t is None else np.array(t, dtype=float)
        for k in range(1, 4):
            x = shifted[k]
            if x is not None:
                v = getattr(x, name)
                if v is None:
                    t[k] = 0.0
                elif v.shape[1] == t.shape[1]:
                    t[k] = v[k]
                else:
                    raise ValueError(f"{name}: node counts differ between the intact and the shifted basis")
        tabs[name] = t
    sinks = {}
    for name in ("sink_bound", "sink_dropped", "sink_total"):
        t = getattr(b, name)
        if t is None and any(x is not None and getattr(x, name) is not None for x in shifted[1:4]):
            t = np.zeros(4)      # review 3, S1: the intact state emits nothing (``_cascade_start``), a shifted member does
        if t is not None:
            t = np.array(t, dtype=float)
            for k in range(1, 4):
                x = shifted[k]
                if x is not None:
                    t[k] = getattr(x, name)[k] if getattr(x, name) is not None else 0.0
        sinks[name] = t
    prods = list(b.product_emitted)
    if any(x is not None and x.product_emitted for x in shifted[1:4]):
        prods += [()] * (4 - len(prods))                                         # review 3, S1, as the sinks
    for k in range(1, min(4, len(prods))):
        if shifted[k] is not None:
            prods[k] = shifted[k].product_emitted[k] if k < len(shifted[k].product_emitted) else ()
    absorbed = tuple(b.absorbed if (k == 0 or shifted[k] is None) else shifted[k].absorbed for k in range(4))
    recomb = tuple(b.recombination if (k == 0 or shifted[k] is None) else shifted[k].recombination for k in range(4))
    return _replace(b, ladder_freqs=tuple(freqs), ladder_emitted=tuple(em), ladder_rf_power=tuple(rf), **tabs, **sinks,
                    product_emitted=tuple(prods), member_absorbed=absorbed, member_recombination=recomb)


def build_state_basis(freqs, einstein_a, nc, nh, z, yield_, shape, de_cm, e_max_cm, h_even, sigma_scale, recomb_ev=0.0,
                      ladder=(), h_odd=(3.16, 10.0), h2=(4.58, 40.0), threshold_ev=0.0, ionising_heat=False,
                      electron_ev=None, uv_cross_section=None, extras=(), detach_ea=None, parent_odd=False,
                      rf_levels=(), sinks=None, threshold_shift=0.0):
    """``StateBasis`` of one charge state (module docstring); top-level, so it runs in worker processes.

    ``recomb_ev`` is the energy each recombination (attachment) into this state
    deposits; the heating rate is this state's own k_up (steady state).
    ``rf_levels``: the state's recurrent-fluorescence levels, in every cascade (emission, ladder, loss tables); the
    power they radiate is ``rf_power`` (``ladder_rf_power``), outside ``emitted``.
    ``sinks``: None, the sink-free cascades (every member radiates its whole input; "cold" products), or ("cold",) or
    ("seq", n_solo, loss_ker): each member's emission cascade takes its single-event loss channels as sinks
    (``_sink_emission``; clean-up topic 8, E1), field-independent so the bases stay single-photon; with (n_solo,
    loss_ker) ("seq") the products cascade in their turn on their own modes, their IR booked on the member
    (``StateBasis.product_emitted``), and ``sink_bound`` / ``sink_dropped`` hold the rest.
    ``threshold_shift``: the label of shifted inputs (``_basis_inputs``); the shift is in the yield and thresholds.
    """
    h, k_up, recomb_power, cm, start, e_dep = _cascade_start(freqs, einstein_a, nc, z, yield_, shape, de_cm, e_max_cm,
                                                             sigma_scale, recomb_ev, threshold_ev, ionising_heat,
                                                             electron_ev, uv_cross_section, detach_ea, rf_levels)
    if cm is None:                                     # every absorption ionises or detaches: nothing to emit
        return StateBasis(np.asarray(freqs, dtype=float), np.zeros(len(freqs)), k_up, 0.0)
    sink_book = None
    if sinks is None:
        emitted, rf_power = _ir_and_rf(cm, start)
        # the dehydrogenated states of the ladder, heated by the same deposits (sigma and yield do not depend on N_H
        # here), each on its own modes (``PAHSpecies.stripped``), on the same cascade grid
        l_freqs, l_emitted, l_rf = [], [], []
        for f_, a_, _, _ in ladder[1:]:
            cm_k = energy_me.CascadeModel(f_, a_, (cm.n - 1) * cm.de_cm, de_cm, electronic=rf_levels)
            l_freqs.append(np.asarray(f_, dtype=float))
            e_k, r_k = _ir_and_rf(cm_k, start)
            l_emitted.append(e_k)
            l_rf.append(r_k)
    else:                                              # E1: single-event sinks, sequential products re-emit
        models = {0: cm}
        own, rfs, bound, dropped, total, prods = [], [], np.zeros(4), np.zeros(4), np.zeros(4), []
        for k in range(len(ladder)):
            r = _sink_emission(ladder, extras, de_cm, (cm.n - 1) * cm.de_cm, start, k, h_even, h_odd, h2, parent_odd,
                               rf_levels, None if sinks[0] == "cold" else tuple(sinks[1:]), models)
            own.append(r["ir"][k][0])
            rfs.append(float(r["rf"][0]))
            bound[k], dropped[k], total[k] = r["bound"][0], r["dropped"][0], r["sink"][0]
            prods.append(tuple((i, v[0]) for i, v in sorted(r["ir"].items()) if i != k))
        emitted, rf_power = own[0], rfs[0]
        l_freqs = [np.asarray(f_, dtype=float) for f_, *_ in ladder[1:]]
        l_emitted, l_rf = own[1:], rfs[1:]
        sink_book = dict(sink_bound=bound, sink_dropped=dropped, product_emitted=tuple(prods), sink_total=total)
    if not np.any(h > 0.0):           # no photon deposits (X-rays only: every absorption ionises): no photon-driven loss
        return StateBasis(np.asarray(freqs, dtype=float), emitted, k_up, 0.0,
                          float(recomb_power), np.zeros((4, K_H_G0_GRID.size)), np.zeros((4, K_H_G0_GRID.size)),
                          tuple(l_freqs), tuple(l_emitted), rf_power=rf_power, ladder_rf_power=tuple(l_rf),
                          **(sink_book or {}))
    # the state's loss grid serves the first ladder step (the same modes); its ceiling rises until the multiphoton
    # cascade converges (LOSS_OVERFLOW_TOL), and the ladder starts from it
    cl, E, counts, beta, pick, k, e_loss = _basis_ceiling(freqs, einstein_a, nh, h_even, e_dep, h, shape, rf_levels)
    lh, lh2 = np.zeros((4, K_H_G0_GRID.size)), np.zeros((4, K_H_G0_GRID.size))
    lx = {"C2H2": np.zeros((4, K_H_G0_GRID.size)), "Hp": np.zeros((4, K_H_G0_GRID.size))}
    for i, (f_, a_, n_, ok_) in enumerate(ladder):
        grid = _ladder_grid(i, f_, a_, n_, freqs, einstein_a, nh, (cl, E, counts, beta), pick, k, h_even, h_odd,
                            parent_odd)
        lh[i], lh2[i], kx = _loss_tables(f_, a_, n_, ok_, h, h_even, h_odd, h2, grid, e_dep, e_loss,
                                         extras[i] if extras else (), parent_odd=parent_odd, nodes=g0_nodes(shape),
                                         rf_levels=rf_levels)
        for c, v in kx.items():
            lx[c][i] = v
    out = StateBasis(np.asarray(freqs, dtype=float), emitted, k_up,
                     float(np.trapezoid(h * e_dep * dos.CM_PER_EV, e_dep)), float(recomb_power), lh, lh2,
                     tuple(l_freqs), tuple(l_emitted), lx["C2H2"], lx["Hp"], rf_power, tuple(l_rf), **(sink_book or {}))
    if not (np.isfinite(out.emitted).all()
            and all(np.isfinite(e).all() for e in out.ladder_emitted)
            and np.isfinite([out.k_up, out.absorbed]).all()):
        raise ValueError(f"basis of N_C {nc}, Z {z} is not finite")
    return out


def _basis_ceiling(freqs, einstein_a, nh, h_even, e_dep, h, shape, rf_levels=()):
    """(CascadeModel, E, counts, beta, pick, k_H(E), ceiling [eV]) of the state's own loss grid in ``build_state_basis``:
    its ceiling rises until the multiphoton cascade at the top G0 node converges (LOSS_OVERFLOW_TOL), and the ladder's
    tables start from it. Until clean-up topic 9 (C1) every node was solved, for the retired ``StateBasis.k_h``."""
    e_loss = _loss_ceiling(e_dep, h)
    while True:
        cl, E, counts, beta = _loss_grid(freqs, einstein_a, e_loss, rf_levels)
        pick = np.rint(cl.energy_cm / (E[1] - E[0])).astype(int)
        # the even-H values with degeneracy N_H for any N_H (ladder[0] takes the odd-H ones for odd N_H, so it shares
        # this rate only for even N_H); the convergence test reads the top node alone
        k = rates.rrkm(E, counts, rates.transition_state_for_entropy(freqs, 3050.0, h_even[1], n_scaled=5),
                       h_even[0] * dos.CM_PER_EV, degeneracy=nh, beta=beta)[pick]
        top = cl.steady_state(e_dep, g0_nodes(shape)[-1] * h, {"H": k})
        if _loss_converged(top, e_loss):
            return cl, E, counts, beta, pick, k, e_loss
        e_loss = min(e_loss + LOSS_STEP_EV, LOSS_E_CAP_EV)


def first_h_loss_rate(inp, g0):
    """k_H [s^-1] at ``g0`` of the state of ``inp`` (``_basis_inputs``): the H-only multiphoton steady state on the
    state's own loss grid, what the retired ``StateBasis.k_h`` tabulated on the G0 nodes (clean-up topic 9, C1). Solved
    on demand and not stored; nothing in the model reads it (``ladder_h`` is the H loss that competes with H2 and C2H2
    loss). Its one reader is the G4 gate against Andrews+16."""
    opt = {"recomb_ev": 0.0, "threshold_ev": 0.0, "ionising_heat": False, "electron_ev": None, "uv_cross_section": None,
           "detach_ea": None, "rf_levels": ()}                                    # build_state_basis's defaults
    h, _, _, cm, _, e_dep = _cascade_start(*(inp[n] for n in ("freqs", "einstein_a", "nc", "z", "yield_", "shape",
                                                              "de_cm", "e_max_cm", "sigma_scale")),
                                           *(inp.get(n, d) for n, d in opt.items()))
    if cm is None or not np.any(h > 0.0):
        return 0.0
    cl, _, _, _, _, k, _ = _basis_ceiling(inp["freqs"], inp["einstein_a"], inp["nh"], inp["h_even"], e_dep, h,
                                          inp["shape"], inp.get("rf_levels", ()))
    return float(cl.steady_state(e_dep, float(g0) * h, {"H": k}).rates["H"])


def _ladder_grid(i, f_, a_, n_, freqs, einstein_a, nh, grid, pick, k, h_even, h_odd, parent_odd):
    """The ``grid`` argument of ``_loss_tables`` for ladder member i: the state's own loss grid and H-loss rate when the
    member is the state itself (its modes), else None."""
    if not (i == 0 and n_ == nh and np.array_equal(f_, freqs) and np.array_equal(a_, einstein_a)):
        return None
    cl, E, counts, beta = grid
    return (grid, k if (nh + int(parent_odd)) % 2 == 0
            else _h_loss_rate(freqs, E, counts, pick, nh, h_even, h_odd, beta, parent_odd))


def _ir_and_rf(cm, start):
    """(IR power per mode, RF power) [cm^-1 s^-1] of the molecules ``start`` places on the bins of ``cm``, cascading down
    (``emission.emission_by_energy``): the RF levels' rows (if any) after the IR modes."""
    X = emission.emission_by_energy(cm, start, with_rf=True).sum(axis=1)
    return cm.freqs_cm[:cm.n_ir] * X[:cm.n_ir], float(cm.freqs_cm[cm.n_ir:] @ X[cm.n_ir:])


#: how far a quantity bounded by construction may stray past its bound by round-off before it is an error (``_round_off``)
ROUND_OFF = 1e-12
#: a recursion over n grid bins gathers up to ~n ulp: each bin's single-event yield is a weighted mean of lower bins' plus
#: its own few ulp. Its guard allows RECURSION_ULPS x n x eps (at least ROUND_OFF): the 325 eV loss grid of the hot-gas
#: responses has 13107 bins, n eps = 2.9e-12, and C268H52 / C185H37 reached P = 1 + 2.3e-12 / 1.3e-12 there, which
#: ROUND_OFF alone turned into the error that stopped the GSD line's hot_k8 run (pahchem 2026-11-25)
RECURSION_ULPS = 4.0


def _round_off(x, lo, hi, what, tol=ROUND_OFF):
    """``x`` clipped to [lo, hi] (None: open) after checking it strays past them by round-off only (``tol``, ROUND_OFF by
    default, relative to the bound's scale), so that a clip never hides an error. The recursions behind the probabilities
    and rates it guards sum the same terms in different orders: 1-2 ulp past their bounds (audit of 2026-11-03), and up
    to ~n ulp over a recursion of n bins (``RECURSION_ULPS``)."""
    x = np.asarray(x, dtype=float)
    scale = max(abs(lo) if lo is not None else 0.0, abs(hi) if hi is not None else 0.0, 1.0)
    if (not np.all(np.isfinite(x)) or (lo is not None and np.any(x < lo - tol * scale))
            or (hi is not None and np.any(x > hi + tol * scale))):
        raise ValueError(f"{what} outside [{lo}, {hi}] by more than round-off: {x.min():.17g} .. {x.max():.17g}")
    return np.clip(x, lo, hi)


def _emission_many(model, starts):
    """Photons per IR mode emitted down the cascade of ``model`` from each row of ``starts`` (molecules over its bins):
    ``emission.emission_by_energy`` summed over the bins, for several starts in one pass."""
    A = np.array(starts, dtype=float)
    if energy_me.HAVE_NUMBA:
        return energy_me._cascade_down_numba(model.k_modes, model._lo, model._hi, model._w, A, model.n_ir, False)[:, :, 0]
    X = np.zeros((A.shape[0], model.n_ir))
    for j in range(model.n - 1, 0, -1):
        a = A[:, j]
        if not np.any(a > 0.0):
            continue
        km = model.k_modes[:, j]
        lo, hi, w = model._lo[:, j], model._hi[:, j], model._w[:, j]
        to_self = km * ((1.0 - w) * (lo == j) + w * (hi == j))
        denom = km.sum() - to_self.sum()
        if denom <= 0.0:
            continue                                   # cannot emit: the cascade ends here
        X += np.outer(a, km[: model.n_ir] / denom)
        np.add.at(A.T, lo, np.outer(np.where(lo < j, (1.0 - w) * km, 0.0) / denom, a))
        np.add.at(A.T, hi, np.outer(np.where(hi < j, w * km, 0.0) / denom, a))
    return X


def _ladder_freqs(ladder, i):
    """The modes of member i of ``ladder`` (N_H0 - i): its own for i < len(ladder), past it those of the member two below
    of the same parity (``SeqCascade.spec``)."""
    L = len(ladder)
    return np.asarray(ladder[i if i < L else i - 2 * ((i - L) // 2 + 1)][0], dtype=float)


def _response_modes(ladder, resp, idx, k):
    """[(freqs, IR power per mode)] of member k of row ``idx`` of a ``DepositResponse``: its own modes and, with
    sequential products, its products' (clean-up topic 8, E1)."""
    out = [(np.asarray(ladder[k][0], dtype=float), np.asarray(resp[idx][k][0], dtype=float))]
    budget = getattr(resp, "budget", ())
    if budget:
        out += [(_ladder_freqs(ladder, i), np.asarray(v, dtype=float)) for i, v in budget[idx][k]["products"].items()]
    return out


class DepositResponse(list):
    """``deposit_response``'s result: [[(emitted, p_h, p_h2, p_c2h2, p_hp) per member] per row], with ``budget``
    [[{"rf", "sink", "bound", "dropped", "floor", "products"} per member] per row] [cm^-1 per deposit]: the energy the
    member's recurrent fluorescence radiates, the energy its losses take (``_sink_emission``: E of their bin; split into
    E0 + KER, "bound", and what is not re-emitted, "dropped"), the floor, and with sequential products ("products")
    {member i: IR power per mode of member i} of its products (clean-up topic 8, B2/B7/E1)."""

    budget: list = ()


def deposit_response(ladder, de_cm, h_even, h_odd, h2, extras, energies_ev, weights=None, parent_odd=False, rf_levels=(),
                     seq=None, coarse=False):
    """What one deposit of each of ``energies_ev`` does to a state, per molecule placed there: for each member of its
    hydrogenation ladder (``_basis_inputs``' ``ladder``: N_H0, N_H0-1, ..., with ``extras``' channels), (IR power per mode
    [cm^-1 per deposit], P(H loss), P(H2 loss), P(C2H2 loss), P(proton emission)), as [[(emitted, p_h, p_h2, p_c2h2, p_hp)
    per member] per energy] (a ``DepositResponse``, whose ``budget`` books the rest of the energy). With ``weights``
    (rows x energies, each row summing to 1) one result per row instead: the mean over that row's deposits, exact, the
    cascade and the single-event yields being linear in the starts (one event of a spread of deposits,
    ``ionisation_products``).

    The emission follows the cascade of ``build_state_basis``, every deposit split between its two neighbouring bins, with
    the single-event loss channels as sinks (``_sink_emission``; clean-up topic 8, B2: until then the cascade radiated
    the energy the losses take too). ``seq`` = (n_solo, loss_ker) (``Params.loss_products`` "sequential", E1): the
    products cascade in their turn (``budget``'s "products"); None: they take their energy with them ("cold"). The
    losses are the single-event yields of the loss cascade (``CascadeModel.photon_yields``, the same RRKM rates as the
    basis's ``_loss_tables``): field-independent, for deposits the bases do not hold (``Population._deposit_flows``).
    ``rf_levels``: the state's recurrent-fluorescence levels, in both cascades (the IR power then falls short of the
    deposit by what they radiate, ``budget``'s "rf")."""
    energies_ev = np.asarray(energies_ev, dtype=float)
    W = None if weights is None else np.asarray(weights, dtype=float)
    if W is not None:
        _round_off(W.sum(axis=1), 1.0, 1.0, "deposit weights per row")
    out = DepositResponse([] for _ in range(energies_ev.size if W is None else W.shape[0]))
    out.budget = [[] for _ in range(len(out))]
    top = float(energies_ev.max())
    models = {}
    for m, (f_, a_, n_, h2_ok) in enumerate(ladder):
        f_ = np.asarray(f_, dtype=float)
        top_cm = (top + 0.5) * dos.CM_PER_EV                            # every deposit's upper bin inside
        if m not in models:
            models[m] = energy_me.CascadeModel(f_, a_, top_cm, de_cm, electronic=rf_levels)
        cm = models[m]
        x = energies_ev * dos.CM_PER_EV / cm.de_cm
        i0 = np.floor(x).astype(int)
        starts = np.zeros((energies_ev.size, cm.n))
        starts[np.arange(energies_ev.size), i0] = 1.0 - (x - i0)
        starts[np.arange(energies_ev.size), i0 + 1] += x - i0
        res = _sink_emission(ladder, extras, de_cm, top_cm, starts if W is None else W @ starts, m, h_even, h_odd, h2,
                             parent_odd, rf_levels, seq, models, coarse)
        emitted = res["ir"][m]
        ceil = _response_loss_ceiling(top)
        e_cl, Y = _single_event_yields(f_, a_, n_, h2_ok, h_even, h_odd, h2, ceil, extras[m] if extras else (),
                                       parent_odd, rf_levels, _response_loss_de(ceil, coarse))
        tol = max(ROUND_OFF, RECURSION_ULPS * np.finfo(float).eps * e_cl.size)   # the yields' recursion up e_cl
        p = {c: _round_off(np.interp(energies_ev * dos.CM_PER_EV, e_cl, y), 0.0, 1.0, f"P({c}) per deposit", tol)
             for c, y in Y.items()}
        if W is not None:
            p = {c: _round_off(W @ v, 0.0, 1.0, f"P({c}) per event") for c, v in p.items()}
        get = lambda c, i: float(p[c][i]) if c in p else 0.0              # noqa: E731
        products = {i: v for i, v in res["ir"].items() if i != m}
        for i in range(len(out)):
            out[i].append((emitted[i], get("H", i), get("H2", i), get("C2H2", i), get("Hp", i)))
            ir = sum(float(v[i].sum()) for v in res["ir"].values())
            out.budget[i].append({"rf": float(res["rf"][i]), "sink": float(res["sink"][i]),
                                  "bound": float(res["bound"][i]), "dropped": float(res["dropped"][i]),
                                  "floor": float(res["start"][i] - ir - res["rf"][i] - res["bound"][i]
                                                 - res["dropped"][i]),
                                  "products": {j: v[i] for j, v in products.items()}})
    return out


#: ``_single_event_yields`` of this process, keyed by its inputs: they depend on the ladder member alone, not on the field,
#: so every state sharing its modes (stand-ins) and every response set and field shape reuse them (0.2-0.4 MB each,
#: pahchem audit m1)
_YIELD_MEMO = _ByteLRU(MEMO_BYTES)


def _single_event_yields(f_, a_, n_, h2_ok, h_even, h_odd, h2, e_max_ev, extra=(), parent_odd=False, rf_levels=(),
                         de_cm=LOSS_DE_CM):
    """(loss-grid energies [cm^-1], {"H": P(E), "H2": P(E), and those of ``extra``}): the single-event loss yields of one
    ladder member (``CascadeModel.photon_yields`` with the RRKM rates of the basis's ``_loss_tables``) on its loss grid to
    ``e_max_ev``."""
    h = hashlib.sha1()
    for v in (f_, np.asarray(a_, dtype=float), n_, h2_ok, tuple(h_even), tuple(h_odd), tuple(h2), float(e_max_ev),
              tuple(extra), float(de_cm)) + ((True,) if parent_odd else ()) + ((tuple(rf_levels),) if rf_levels else ()):
        _feed(h, v)
    key = h.hexdigest()
    if key not in _YIELD_MEMO:
        cl, E, counts, beta = _loss_grid(f_, a_, e_max_ev, rf_levels, de_cm)
        pick = np.rint(cl.energy_cm / (E[1] - E[0])).astype(int)
        ch = {"H": _h_loss_rate(f_, E, counts, pick, n_, h_even, h_odd, beta, parent_odd)}
        if h2_ok:
            ch["H2"] = rates.rrkm(E, counts, rates.transition_state_for_entropy(f_, 3050.0, h2[1], n_scaled=5),
                                  h2[0] * dos.CM_PER_EV, degeneracy=2, beta=beta)[pick]
        ch |= _extra_rates(f_, E, counts, pick, beta, extra)
        _YIELD_MEMO[key] = (cl.energy_cm, cl.photon_yields(ch))
        _RATE_MEMO[key] = (cl.energy_cm, ch)
    return _YIELD_MEMO[key]


#: the channel rates behind ``_single_event_yields``, by the same keys (clean-up topic 8: the emission cascades' sinks)
_RATE_MEMO = _ByteLRU(MEMO_BYTES)


def _single_event_rates(f_, a_, n_, h2_ok, h_even, h_odd, h2, e_max_ev, extra=(), parent_odd=False, rf_levels=(),
                        de_cm=LOSS_DE_CM):
    """(loss-grid energies [cm^-1], {channel: k(E) [s^-1]}): the RRKM rates of ``_single_event_yields`` (its arguments)."""
    h = hashlib.sha1()
    for v in (f_, np.asarray(a_, dtype=float), n_, h2_ok, tuple(h_even), tuple(h_odd), tuple(h2), float(e_max_ev),
              tuple(extra), float(de_cm)) + ((True,) if parent_odd else ()) + ((tuple(rf_levels),) if rf_levels else ()):
        _feed(h, v)
    key = h.hexdigest()
    if key not in _RATE_MEMO:
        _YIELD_MEMO.pop(key, None)
        _single_event_yields(f_, a_, n_, h2_ok, h_even, h_odd, h2, e_max_ev, extra, parent_odd, rf_levels, de_cm)
    return _RATE_MEMO[key]


def _rates_on(energy_cm, e_cl, k):
    """k(E) of the loss grid ``e_cl`` on the cascade's ``energy_cm``: log-linear between the nodes (the RRKM rates rise
    by orders of magnitude over a bin), 0 where both neighbours are 0."""
    k = np.asarray(k, dtype=float)
    lk = np.interp(energy_cm, e_cl, np.log(np.maximum(k, 1e-300)))
    return np.where(lk > np.log(1e-290), np.exp(lk), 0.0)


#: the channels of the emission cascades' sinks, in order (``_sink_emission``): H and H2 loss, then ``loss_extras``'
SINK_CHANNELS = ("H", "H2", "C2H2", "Hp")


def _sink_emission(ladder, extras, de_cm, top_cm, starts, first, h_even, h_odd, h2, parent_odd=False, rf_levels=(),
                   seq=None, models=None, coarse=False):
    """The emission cascade of ladder member ``first`` from ``starts`` (rows of molecules over its bins, on a
    ``CascadeModel`` to ``top_cm`` with bins ``de_cm``), with its single-event loss channels as sinks (clean-up topic 8,
    B2/E1: the rates of ``_single_event_yields``, on the loss grid of ``deposit_response``, log-linear on the cascade's
    bins), so that a loss takes the energy of the bin it happens in rather than the cascade radiating it too.

    ``seq`` None ("cold" products): a loss removes its bin's energy E, booked as ``bound`` (E0 + KER) and ``dropped``
    (the rest, the product's internal energy, which "cold" drops). That split takes Klots' KER whatever
    ``Params.loss_ker`` is (the "cold" keys hold no loss_ker; topic 8 review L2): it only labels the energy, their sum
    and every emitted photon are the same under any KER. ``seq`` =
    (n_solo, loss_ker) ("sequential"): after an H (H2) loss the product member i + 1 (i + 2) starts at E' = E - E0 - KER
    and cascades in its turn, on its own modes and sinks (``SeqCascade.spec``), up to SEQ_N_MAX H removed per start; what
    passes the budget, reaches the bare skeleton, or leaves by C2H2 loss or proton emission is ``dropped``.

    Returns {"ir": {member i: IR power per mode [rows, modes of i]}, "rf": [rows], "bound": [rows], "dropped": [rows],
    "sink": [rows], "start": [rows], "stuck": [rows]} [cm^-1 per molecule of the start]: ``sink`` the energy the first
    member's losses take (E of their bin), ``start`` the energy placed; start - IR - RF - bound - dropped is the floor,
    what stays in bins that can neither emit nor be lost, and ``stuck`` that floor counted directly (the molecules
    ``energy_me.cascade_with_sinks`` leaves there times their bins' energy; topic 8 review M4). ``models`` (member -> CascadeModel) is reused between calls."""
    models = {} if models is None else models
    n_solo, ker = (0, "klots") if seq is None else (int(seq[0]), seq[1])
    top_ev = top_cm / dos.CM_PER_EV
    ceil = _response_loss_ceiling(top_ev - 0.5)
    sq = SeqCascade(ladder, extras, n_solo, h_even, h_odd, h2, ceil, ker, parent_odd, rf_levels,
                    _response_loss_de(ceil, coarse))

    def model(i):
        if i not in models:
            f_, a_ = sq.spec(i)[:2]
            models[i] = energy_me.CascadeModel(np.asarray(f_, dtype=float), a_, top_cm, de_cm, electronic=rf_levels)
        return models[i]

    def sinks(i, cm):
        f_, a_, n_, ok, extra = sq.spec(i)
        e_cl, ch = _single_event_rates(np.asarray(f_, dtype=float), a_, n_, ok, h_even, h_odd, h2, sq.e_max_ev, extra,
                                       parent_odd, rf_levels, sq.de_cm)
        return np.array([_rates_on(cm.energy_cm, e_cl, ch[c]) if c in ch else np.zeros(cm.n) for c in SINK_CHANNELS])

    def residual(i, c, e_cm):
        e_av = e_cm - sq.e0_cm(i)[c]
        if sq.ker == "zero":
            ker_cm = 0.0
        elif sq.ker == "klots":
            ker_cm = np.interp(np.maximum(e_av, 0.0), sq.energy_cm, sq._kt_cm(i + 1 + c))
        else:
            ker_cm = sq.ker * dos.CM_PER_EV
        return np.maximum(e_av - ker_cm, 0.0)

    A0 = np.array(starts, dtype=float, ndmin=2)
    cm0 = model(first)
    rows = A0.shape[0]
    out = {"ir": {}, "rf": np.zeros(rows), "bound": np.zeros(rows), "dropped": np.zeros(rows), "sink": np.zeros(rows),
           "start": A0 @ cm0.energy_cm, "stuck": np.zeros(rows)}
    todo = {(first, 0): A0}
    while todo:
        i, b = min(todo)
        A = todo.pop((i, b))
        cm = model(i)
        X, R, S = energy_me.cascade_with_sinks(cm, A, sinks(i, cm), rows=cm.freqs_cm.size, stuck=True)
        out["stuck"] += S @ cm.energy_cm
        ir = cm.freqs_cm[:cm.n_ir] * X[:, :cm.n_ir]
        out["ir"][i] = out["ir"][i] + ir if i in out["ir"] else ir
        out["rf"] += X[:, cm.n_ir:] @ cm.freqs_cm[cm.n_ir:]
        e = cm.energy_cm
        if i == first:
            out["sink"] += R.sum(axis=1) @ e
        out["dropped"] += R[:, 2:].sum(axis=1) @ e                        # C2H2 loss, proton emission: not followed
        for c, dn in ((0, 1), (1, 2)):
            if not R[:, c].any():
                continue
            e_res = residual(i, c, e)
            out["bound"] += R[:, c] @ (e - e_res)
            if seq is None or b + dn > SEQ_N_MAX or sq.spec(i + dn) is None:
                out["dropped"] += R[:, c] @ e_res
                continue
            child = model(i + dn)
            x = e_res / child.de_cm
            j = np.clip(np.floor(x).astype(int), 0, child.n - 2)
            w = x - j
            # each bin's products split between the two child bins about E' (the dense (n x n) transfer matrix of
            # topic 8 E1 made hot-gas grids of ~1e4 bins 14-18x slower under "sequential"; equal to round-off)
            S = np.zeros((R.shape[0], child.n))
            np.add.at(S.T, j, (R[:, c] * (1.0 - w)).T)
            np.add.at(S.T, j + 1, (R[:, c] * w).T)
            todo[(i + dn, b + dn)] = todo[(i + dn, b + dn)] + S if (i + dn, b + dn) in todo else S
    return out


# -- the product's residual energy: sequential losses (clean-up topic 5a, F1; ``Params.loss_products``) ---------------
#: outcomes of one loss event: n H removed (0 ... SEQ_N_MAX), h of them as H2 (0 ... SEQ_H_MAX), in slot n (SEQ_H_MAX + 1)
#: + h (``seq_slot``), and slot SEQ_OVER for the events that would remove more than SEQ_N_MAX (the chain counts them as
#: SEQ_N_MAX H atoms; ``Population.seq_over_share`` reports their share)
SEQ_N_MAX = 4
SEQ_H_MAX = SEQ_N_MAX // 2
SEQ_OVER = (SEQ_N_MAX + 1) * (SEQ_H_MAX + 1)
SEQ_SLOTS = SEQ_OVER + 1
#: above this share of the event rate in SEQ_OVER the chain warns (PLAN_v1 F1)
SEQ_OVER_WARN = 1e-3


def seq_slot(n, h):
    """The outcome slot of an event removing n H, h of them as H2."""
    return n * (SEQ_H_MAX + 1) + h


def seq_outcomes():
    """(n[o], h[o]) of every outcome slot o, SEQ_OVER counted as (SEQ_N_MAX, 0): an over-budget event's H2 are counted as
    H atoms and it removes SEQ_N_MAX H (H2 then H, H, H: 4 H atoms, no H2), within its share (warned above
    SEQ_OVER_WARN; review S3)."""
    n = np.array([o // (SEQ_H_MAX + 1) for o in range(SEQ_OVER)] + [SEQ_N_MAX])
    h = np.array([o % (SEQ_H_MAX + 1) for o in range(SEQ_OVER)] + [0])
    return n, h


def _seq_shift(G, dn, dh):
    """The outcomes G[o, ...] of what follows a step removing dn H (dh H2), counted from before the step."""
    out = np.zeros_like(G)
    out[SEQ_OVER] = G[SEQ_OVER]
    for n in range(SEQ_N_MAX + 1):
        for h in range(SEQ_H_MAX + 1):
            o = seq_slot(n, h)
            if not G[o].any():
                continue
            if n + dn > SEQ_N_MAX or h + dh > SEQ_H_MAX:
                raise ValueError(f"sequential outcome ({n}, {h}) shifted by ({dn}, {dh}) leaves the slots")
            out[seq_slot(n + dn, h + dh)] = G[o]
    return out


def _seq_ker(loss_ker):
    """``Params.loss_ker`` checked: "klots", "zero" or a number >= 0 [eV]."""
    if loss_ker in ("klots", "zero"):
        return loss_ker
    if isinstance(loss_ker, (int, float)) and not isinstance(loss_ker, bool) and loss_ker >= 0.0:
        return float(loss_ker)
    raise ValueError(f'loss_ker must be "klots", "zero" or a number >= 0 [eV], not {loss_ker!r}')


class SeqCascade:
    """The single-event loss cascades of a hydrogenation ladder with sequential products (``Params.loss_products``
    "sequential"): after an H (H2) loss from member i at internal energy E, member i+1 (i+2) starts at
    E' = max(E - E0 - KER, 0) and follows its own single-event cascade (``CascadeModel.photon_yields``, the RRKM rates of
    ``_single_event_yields``), which may lose more, up to SEQ_N_MAX H counted per event. Its proton emission and C2H2
    loss (``loss_extras``) end the sequence as it is (they stay the cold tables' single steps).

    The members past the ladder (N_H0 - 4, ...) take the modes and channels of the member two below of the same parity, as
    the chain does (``_chain_rates``), with their own N_H in the H-loss degeneracy (``_h_values``) and the H2 channel
    above ``n_solo`` for an even number lost; the bare skeleton (N_H = 0) loses no H. KER (``Params.loss_ker``): "klots",
    k_B T of the product at E - E0 (its microcanonical temperature, ``dos.whitten_rabinovitch``), "zero", or a number
    [eV]. Every grid is the loss grid to ``e_max_ev`` (bins ``de_cm``: LOSS_DE_CM, or RESPONSE_DE_CM for the "heat"
    responses above LOSS_E_MAX_EV), the same for every member; E' between two bins takes
    the outcomes interpolated between them.

    ``outcomes(i, b)`` is G[o, j], the outcome distribution (slots ``seq_slot``, SEQ_OVER past the budget b) of member i
    placed at bin j, the no-loss outcome included: each column sums to 1. ``first(i, b)`` splits its loss part by the
    first step, (V_H, V_H2); ``sources(i)`` gives the outcomes of one H (H2) loss of member i at each E (and E'), which
    the steady-state tables weight by P(E) k(E) (``build_seq_tables``)."""

    def __init__(self, ladder, extras, n_solo, h_even, h_odd, h2, e_max_ev, loss_ker="klots", parent_odd=False,
                 rf_levels=(), de_cm=LOSS_DE_CM):
        self.ladder, self.extras = tuple(ladder), tuple(extras)
        self.nh0 = int(self.ladder[0][2])
        self.n_solo, self.h_even, self.h_odd, self.h2 = int(n_solo), tuple(h_even), tuple(h_odd), tuple(h2)
        self.e_max_ev, self.ker = float(e_max_ev), _seq_ker(loss_ker)
        self.parent_odd, self.rf_levels = bool(parent_odd), tuple(rf_levels)
        self.de_cm = float(de_cm)            # the "heat" responses' above LOSS_E_MAX_EV: RESPONSE_DE_CM (topic 9, F2, R3)
        n = int(np.floor(self.e_max_ev * dos.CM_PER_EV / self.de_cm)) + 1        # ``CascadeModel``'s grid
        self.energy_cm = np.arange(n) * self.de_cm
        self._prod, self._G, self._first, self._kt = {}, {}, {}, {}

    def spec(self, i):
        """(freqs, einstein_a, N_H, h2_ok, extras) of member i (N_H0 - i H), None for the bare skeleton."""
        n = self.nh0 - i
        if n < 1:
            return None
        L = len(self.ladder)
        j = i if i < L else i - 2 * ((i - L) // 2 + 1)
        f_, a_, _, ok = self.ladder[j]
        if i >= L:
            ok = i % 2 == 0 and n > self.n_solo
        return f_, a_, n, bool(ok), (self.extras[j] if self.extras else ())

    def e0_cm(self, i):
        """(E0 of the H loss, E0 of the H2 loss) of member i [cm^-1]."""
        (e0, _), _ = _h_values(self.nh0 - i, self.h_even, self.h_odd, self.parent_odd)
        return e0 * dos.CM_PER_EV, self.h2[0] * dos.CM_PER_EV

    def _product(self, i):
        """(CascadeModel, k_H, k_H2, k of the other channels) of member i on the loss grid (None: bare)."""
        if i not in self._prod:
            sp = self.spec(i)
            if sp is None:
                self._prod[i] = None
            else:
                f_, a_, n, ok, extra = sp
                f_ = np.asarray(f_, dtype=float)
                # the rates are ``_single_event_rates``' (memoised, the same formulas), the cascade the recent
                # ``_loss_model``: a SeqCascade per response set rebuilt both for every product (clean-up topic 8)
                cm = _loss_model(f_, a_, self.e_max_ev, self.rf_levels, self.de_cm)
                if cm.n != self.energy_cm.size:
                    raise ValueError("sequential cascade: the loss grids differ")
                _, ch = _single_event_rates(f_, a_, n, ok, self.h_even, self.h_odd, self.h2, self.e_max_ev, extra,
                                            self.parent_odd, self.rf_levels, self.de_cm)
                kh = ch["H"]
                kh2 = ch["H2"] if ok else np.zeros(cm.n)
                kx = sum((ch[e[0]] for e in extra), np.zeros(cm.n))
                self._prod[i] = (cm, kh, kh2, kx)
        return self._prod[i]

    def _kt_cm(self, i):
        """k_B T(E) [cm^-1] of member i (the source's modes for the bare skeleton) on the grid, from its
        Whitten-Rabinovitch density (0 at E = 0)."""
        if i not in self._kt:
            sp = self.spec(i)
            f_ = np.asarray((sp if sp is not None else self.spec(next(j for j in range(i, -1, -1) if self.spec(j))))[0],
                            dtype=float)
            _, lr = dos.whitten_rabinovitch(f_, self.energy_cm[1:])
            kt = dos.KB_CM * dos.microcanonical_temperature(self.energy_cm[1:], lr)
            self._kt[i] = np.concatenate([[0.0], np.where(np.isfinite(kt), kt, 0.0)])
        return self._kt[i]

    def residual(self, i, c):
        """E' [cm^-1] on the grid: the energy member i + 1 (c = 0, an H loss) or i + 2 (c = 1, H2) starts with."""
        e_av = self.energy_cm - self.e0_cm(i)[c]
        if self.ker == "zero":
            ker = 0.0
        elif self.ker == "klots":
            ker = np.interp(np.maximum(e_av, 0.0), self.energy_cm, self._kt_cm(i + 1 + c))
        else:
            ker = self.ker * dos.CM_PER_EV
        return np.maximum(e_av - ker, 0.0)

    def _at(self, G, e_cm):
        """G[o, j] interpolated at energies ``e_cm`` (on or below the grid)."""
        x = np.asarray(e_cm, dtype=float) / self.de_cm
        j = np.clip(np.floor(x).astype(int), 0, self.energy_cm.size - 2)
        w = np.clip(x - j, 0.0, 1.0)
        return G[:, j] * (1.0 - w) + G[:, j + 1] * w

    def sources(self, i, b=SEQ_N_MAX):
        """(S_H[o, j], S_H2[o, j]): the outcomes, counted from member i, of an H (H2) loss of member i at bin j with b H
        left in the budget (S_H2 None without the H2 channel)."""
        sp = self.spec(i)
        out = []
        for c, (dn, dh) in enumerate(((1, 0), (2, 1))):
            if c == 1 and not sp[3]:
                out.append(None)
            elif b < dn:
                S = np.zeros((SEQ_SLOTS, self.energy_cm.size))
                S[SEQ_OVER] = 1.0
                out.append(S)
            else:
                out.append(_seq_shift(self._at(self.outcomes(i + dn, b - dn), self.residual(i, c)), dn, dh))
        return tuple(out)

    def first(self, i, b=SEQ_N_MAX):
        """(V_H[o, j], V_H2[o, j]): the probabilities that member i, placed at bin j, loses H (H2) first and ends in
        outcome o (b H in the budget)."""
        if (i, b) not in self._first:
            cm, kh, kh2, kx = self._product(i)
            S_h, S_h2 = self.sources(i, b)
            ch = {("H", o): kh * S_h[o] for o in np.nonzero(S_h.any(axis=1))[0]}
            if S_h2 is not None:
                ch |= {("H2", o): kh2 * S_h2[o] for o in np.nonzero(S_h2.any(axis=1))[0]}
            ch["other"] = kx
            Y = cm.photon_yields(ch)
            V = np.zeros((2, SEQ_SLOTS, cm.n))
            for c, y in Y.items():
                if c != "other":
                    V[0 if c[0] == "H" else 1, c[1]] = y
            self._first[(i, b)] = (V[0], V[1])
        return self._first[(i, b)]

    def outcomes(self, i, b=SEQ_N_MAX):
        """G[o, j]: outcome distribution of member i placed at bin j, b H in the budget (``SeqCascade``)."""
        if (i, b) not in self._G:
            if self.spec(i) is None:
                G = np.zeros((SEQ_SLOTS, self.energy_cm.size))
                G[seq_slot(0, 0)] = 1.0
            else:
                vh, vh2 = self.first(i, b)
                G = vh + vh2
                G[seq_slot(0, 0)] += np.maximum(1.0 - G.sum(axis=0), 0.0)
            self._G[(i, b)] = G
        return self._G[(i, b)]


@dataclass(frozen=True)
class SeqTables:
    """The sequential photon tables of one charge state under one field shape (``build_seq_tables``), on its
    ``g0_nodes``: for ladder member k, the rate of events removing n H (h as H2) that start with an H loss, jh[k, o, node]
    [s^-1] (o: ``seq_slot``, SEQ_OVER), and with an H2 loss, jh2; sink_power[k, node] the internal energy the losses
    take [cm^-1 s^-1] (sum P(E) k(E) E over every channel, H, H2, C2H2 and protons: the multiphoton counterpart of the
    single-photon bases' sinks, clean-up topic 8) and
    reinjected[k, node] the part the products keep (E', which the "cold" products would not); sink_extras[k, node] the
    part of sink_power the C2H2 loss and proton emission take (not followed, so never reinjected). Sums over o of jh
    (jh2) are the basis's ladder_h (ladder_h2) to round-off."""

    jh: np.ndarray
    jh2: np.ndarray
    sink_power: np.ndarray
    reinjected: np.ndarray
    sink_extras: np.ndarray


def build_seq_tables(freqs, einstein_a, nc, nh, z, yield_, shape, de_cm, e_max_cm, h_even, sigma_scale, recomb_ev=0.0,
                     ladder=(), h_odd=(3.16, 10.0), h2=(4.58, 40.0), threshold_ev=0.0, ionising_heat=False,
                     electron_ev=None, uv_cross_section=None, extras=(), detach_ea=None, parent_odd=False, rf_levels=(),
                     n_solo=0, loss_ker="klots", sinks=None, threshold_shift=0.0):
    """``SeqTables`` of one charge state (``Population._seq_inputs``: ``_basis_inputs`` with ``n_solo`` and
    ``loss_ker``): the steady states of ``build_state_basis``' loss tables (the same ceilings, ``_basis_ceiling`` and
    ``_loss_states``), each loss followed by its products' cascades (``SeqCascade.sources``). Top-level, so it runs in
    worker processes."""
    nodes = g0_nodes(shape)
    L, nn = 4, nodes.size
    out = SeqTables(np.zeros((L, SEQ_SLOTS, nn)), np.zeros((L, SEQ_SLOTS, nn)), np.zeros((L, nn)), np.zeros((L, nn)),
                    np.zeros((L, nn)))
    freqs = np.asarray(freqs, dtype=float)
    field1 = _unit_field(shape)
    sigma = absorption_sigma(nc, z, E_PH, uv_cross_section, sigma_scale, detach_ea)
    e_dep = deposit_grid(field1, sigma, yield_)
    h = deposit_spectrum(field1, sigma, yield_, threshold_ev, ionising_heat, electron_ev, e_dep)
    if not np.any(h > 0.0):                  # no photon deposits: no photon-driven loss (as ``build_state_basis``)
        return out
    cl, E, counts, beta, pick, k, e_loss = _basis_ceiling(freqs, einstein_a, nh, h_even, e_dep, h, shape, rf_levels)
    seqs = {}
    for i, (f_, a_, n_, ok_) in enumerate(ladder):
        grid = _ladder_grid(i, f_, a_, n_, freqs, einstein_a, nh, (cl, E, counts, beta), pick, k, h_even, h_odd,
                            parent_odd)
        cm, ch, states, e_max = _loss_states(f_, a_, n_, ok_, h, h_even, h_odd, h2, grid, e_dep, e_loss,
                                             extras[i] if extras else (), parent_odd=parent_odd, nodes=nodes,
                                             rf_levels=rf_levels)
        if e_max not in seqs:
            seqs[e_max] = SeqCascade(ladder, extras, n_solo, h_even, h_odd, h2, e_max, loss_ker, parent_odd, rf_levels)
        sq = seqs[e_max]
        P = np.array([s.probability for s in states])                    # [node, bin]
        S_h, S_h2 = sq.sources(i)
        out.jh[i] = (S_h @ (P * ch["H"]).T)
        sink, kept = ch["H"] * cm.energy_cm, ch["H"] * sq.residual(i, 0)
        if "H2" in ch:
            out.jh2[i] = (S_h2 @ (P * ch["H2"]).T)
            sink, kept = sink + ch["H2"] * cm.energy_cm, kept + ch["H2"] * sq.residual(i, 1)
        extra = np.zeros_like(sink)
        for c in ch:                          # C2H2 loss and proton emission (``loss_extras``; clean-up topic 8, B3)
            if c not in ("H", "H2"):
                extra = extra + ch[c] * cm.energy_cm
        out.sink_power[i] = P @ (sink + extra)
        out.sink_extras[i] = P @ extra
        out.reinjected[i] = P @ kept
    return out


def deposit_response_seq(ladder, de_cm, h_even, h_odd, h2, extras, energies_ev, weights=None, parent_odd=False,
                         rf_levels=(), seq=None, n_solo=0, loss_ker="klots", coarse=False):
    """R[row, member, c, o]: what one deposit (or one row of ``weights``, as ``deposit_response``) does to each member
    of the ladder with sequential products: the probability of a loss event starting with an H (c = 0) or H2 (c = 1)
    loss and ending in outcome o (``SeqCascade.first``, on the loss grid of ``deposit_response``'s single-event yields;
    the sum over o is its P(H), P(H2)). ``seq`` = (n_solo, loss_ker), the tail ``_response_inputs`` appends under
    "sequential" (topic 8 review, suite failure 2), takes the place of ``n_solo`` and ``loss_ker``."""
    if seq is not None:
        n_solo, loss_ker = int(seq[0]), seq[1]
    energies_ev = np.asarray(energies_ev, dtype=float)
    W = None if weights is None else np.asarray(weights, dtype=float)
    top = float(energies_ev.max())
    ceil = _response_loss_ceiling(top)
    sq = SeqCascade(ladder, extras, n_solo, h_even, h_odd, h2, ceil, loss_ker, parent_odd, rf_levels,
                    _response_loss_de(ceil, coarse))
    R = np.zeros((energies_ev.size if W is None else W.shape[0], len(ladder), 2, SEQ_SLOTS))
    for m in range(len(ladder)):
        for c, V in enumerate(sq.first(m)):
            v = sq._at(V, energies_ev * dos.CM_PER_EV).T                   # [energy, o]
            R[:, m, c] = v if W is None else W @ v
    return R


#: kinetic energies [eV] above IP at which a capture's deposit is held ("rec"): the captured electron brings its own
#: (``capture_energy``, ~kT-2kT), split between the two nodes about it keeping its mean (pahchem audit M2; until
#: 2026-11-05 a capture deposited the IP alone, while the recombination cooling took the kinetic energy from the gas)
REC_KE_NODES_EV = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
#: the field-independent sets of responses a state may need: "rec", one capture into it (its threshold plus the
#: REC_KE_NODES_EV of the captured electron; none for the top
#: state); "aug", a C 1s product, K_AUGER_EXCITATION_EV plus each of HEAT_NODES_EV (only in fields that reach the edge);
#: "heat", a cosmic-ray passage's product, each of HEAT_NODES_EV (``Params.cosmic_rays``); ("rec", shift), the joint
#: chain's capture into an N_H whose threshold is shifted (``Population._rec_groups``; clean-up topic 8, M2).
#: A third, ("ion", shape), holds the photoionisations landing on it in that field shape (``ionisation_products``)
RESPONSE_SETS = ("rec", "aug")


def _response_inputs(mol, z, de_cm, e_max_cm, params, which):
    """(ladder, de_cm, h_even, h_odd, h2, extras, energies[, weights[, parent_odd[, rf_levels]]]) of ``deposit_response``
    for set ``which`` of state z: an odd-N_H0 parent appends (weights, True), RF levels (``rf_levels``) append
    (weights, parent_odd, levels), so the other keys stay as they were."""
    inp = _basis_inputs(mol, z, ("draine",), de_cm, e_max_cm, params)
    head = (inp["ladder"], de_cm, tuple(params.h_even), tuple(params.h_odd), tuple(params.h2), inp["extras"])
    odd = (True,) if inp.get("parent_odd") else ()
    levels = inp.get("rf_levels", ())
    # sequential products (clean-up topic 8, E1) append (weights, parent_odd, levels, (n_solo, loss_ker))
    seq = tuple(inp["sinks"][1:]) if "sinks" in inp and inp["sinks"][0] == "seq" else None

    def tail(weights):
        if seq is not None:
            return (weights, bool(odd), levels, seq)
        if levels:
            return (weights, bool(odd), levels)
        return (weights,) + odd if (odd or weights is not None) else ()

    if which == "rec":
        ip = float(state_threshold(mol, z)) if z < max(mol.charges) else 0.0
        return head + (tuple(ip + REC_KE_NODES_EV),) + tail(None)
    if which[0] == "rec":                          # ("rec", shift): a capture at the shifted threshold (topic 8, M2)
        ip = float(state_threshold(mol, z)) + float(which[1]) if z < max(mol.charges) else 0.0
        return head + (tuple(ip + REC_KE_NODES_EV),) + tail(None)
    if which == "aug":
        return head + (tuple(K_AUGER_EXCITATION_EV + HEAT_NODES_EV),) + tail(None)
    if which == "heat":
        return head + (tuple(HEAT_NODES_EV),) + tail(None)
    if len(which) == 2:                            # ("ion", shape): the intact states' products
        rows = ionisation_products(mol, z, params, which[1])
    else:                                          # ("ion", shape, shift, ref_shift): the single step out of z - 1 at them
        rows = [r for r in ionisation_deposits(mol, z - 1, params, which[1], which[2], which[3]) if r[0] == 1]
    energies = np.concatenate([e for _, _, e, _ in rows])
    W = np.zeros((len(rows), energies.size))
    at = np.cumsum([0] + [e.size for _, _, e, _ in rows])
    for r, (_, _, _, w) in enumerate(rows):
        W[r, at[r]:at[r + 1]] = w
    return head + (energies,) + tail(W)


def _response_rows(inp):
    """The rows of ``deposit_response``'s result for ``_response_inputs``' ``inp``: the weights' rows, else the energies."""
    w = inp[7] if len(inp) > 7 else None
    return len(inp[6]) if w is None else int(np.asarray(w).shape[0])


def _response_key(inp):
    h = hashlib.sha1(f"r{RESPONSE_VERSION}".encode() + physics_salt())
    for v in (LOSS_E_MAX_EV, LOSS_DE_CM, RESPONSE_DE_CM, RESPONSE_CEILING_STEP_EV, *inp):
        _feed(h, v)
    return h.hexdigest()[:20]


def _build_response(inp):
    return deposit_response(*inp, coarse=_coarse_response(inp))


def _response_seq_key(inp):
    """Cache key of ``deposit_response_seq`` for ``_response_inputs``' ``inp`` (which ends in the (n_solo, loss_ker) tail
    under "sequential"): ``_response_key``'s inputs with RESPONSE_VERSION, SEQ_VERSION and SEQ_N_MAX."""
    h = hashlib.sha1(f"q{RESPONSE_VERSION}.{SEQ_VERSION}".encode() + physics_salt())
    for v in (LOSS_E_MAX_EV, LOSS_DE_CM, RESPONSE_DE_CM, RESPONSE_CEILING_STEP_EV, SEQ_N_MAX, *inp):
        _feed(h, v)
    return h.hexdigest()[:20]


def _build_response_seq(inp):
    return deposit_response_seq(*inp, coarse=_coarse_response(inp))


def _build(inp):
    return build_state_basis(**inp)


def _seq_key(inp):
    """Cache key of ``build_seq_tables``: the basis's (``_basis_key``) with ``n_solo``, ``loss_ker`` and SEQ_VERSION."""
    h = hashlib.sha1(f"s{SEQ_VERSION}".encode())
    _feed(h, _basis_key({k: v for k, v in inp.items() if k not in ("n_solo", "loss_ker", "sinks")}))
    _feed(h, (inp["n_solo"], inp["loss_ker"], SEQ_N_MAX))
    return h.hexdigest()[:20]


def _build_seq(job):
    return build_seq_tables(**job[2])


#: ``StateBasis`` of this process by ``_basis_key``, the last BASIS_MEMO of them: populations without a ``cache_dir`` and
#: with the same basis inputs (differing in capture_scale, kshell, double_ionisation, ...) build each once (0.02-0.05 MB
#: each); with one, the disk cache does this
_BASIS_MEMO, BASIS_MEMO = {}, 4096


def _remember_basis(key, b):
    if len(_BASIS_MEMO) >= BASIS_MEMO:
        del _BASIS_MEMO[next(iter(_BASIS_MEMO))]
    _BASIS_MEMO[key] = b


def _build_shares(inp):
    return emission_temperature_shares(**inp)


_NO_RF_WARNED = []
#: ``Population``'s warning for PAHdb records with aliphatic (super-hydrogenating) H (``library_v400(include_superh=True)``)
ALIPHATIC_RECORD_WARNING = ("{n} library molecule(s) with aliphatic H (e.g. {name}): their CH2 H take the aromatic "
                            "h_even/h_odd loss (4.41/3.16 eV), not the super-H E0; in the joint chain extra H are "
                            "stacked on top (clean-up topic 5b, G1; U35)")


#: the terms of ``Population._joint_deposit_book`` (``_joint_deposit_tensor``'s ``book`` axis)
JOINT_BOOK = ("input", "ir", "rf", "bound", "dropped", "floor", "nonemitting", "heat")

#: ``Population.band_fluxes`` and ``spectra`` warn once per molecule when the states no member emits hold more than this
#: share of its absorbed power (clean-up topic 8, B4)
NONEMITTING_WARN = 1e-3


def _part_share(part, h0):
    """The share of a molecule's deposits a ``Population._flow_parts`` part serves: all (slice(None)), N_H0's h0
    (slice(0, 1)) or the dehydrogenated states' 1 - h0 (slice(1, None))."""
    if part.start is None and part.stop is None:
        return 1.0
    return h0 if part.stop == 1 else 1.0 - h0


def _warn_no_rf():
    """Warn once per process that an explicit non-default ``Params.rf_levels`` gives no state of the library a level
    (at the default, "malloci07", population RF is off by design: no population molecule has Malloci levels)."""
    if not _NO_RF_WARNED:
        import warnings

        warnings.warn("no RF levels in the population; RF is off here (Params.rf_levels gives no library state a level)",
                      stacklevel=3)
        _NO_RF_WARNED.append(True)


#: field shapes whose "tdep" window matrices ``Population._window_matrix`` keeps (clean-up topic 9, A6)
TDEP_WINDOW_SHAPES = 3
#: the Draine shapes with old-star light (("draine", optical_isrf / G0): one per G0) whose per-shape arrays a Population
#: keeps in ``_arrays`` and its molecules' ``_cache``; the least recently used one's are dropped past it (rebuilt,
#: bitwise, if it comes back; clean-up topic 9, D4: a G0 scan of such cells grew without bound). Only those: the Draine
#: shapes with a cut (("draine", r, e_min)) and the "sum" shapes of the zeta > 0 cells (one per G0 and zeta, CR-UV per
#: G0, ``_cell_env``) are not bounded, so a scan over them (``export_pah_tables.export_v2``'s G0 x zeta axes: ~7x the
#: builds of its zeta = 0 nodes) keeps every one (review R5, open)
DRAINE_SHAPES_KEPT = 4


def _line_spectrum_of(conv, nc, z, freqs, emitted, nu, fwhm_cm, shift_cm, shares, band_shape=None):
    """``Population._line_spectrum`` (``band_shape``: ``spectral_fit.shaped_spectrum``) for the population's band
    convention ``conv``, with the "tdep" convention's temperature ``shares`` given; top-level, so that the spectra rows
    are built in worker processes (clean-up topic 9, D1)."""
    from pycalima.pahchem import band_conventions as bc

    if band_shape is not None:
        from pycalima.pahchem import spectral_fit

        return spectral_fit.shaped_spectrum(freqs, emitted, nu, band_shape)
    if fwhm_cm is not None or shift_cm is not None or conv.kind == "legacy":
        return emission.spectrum(freqs, emitted, nu, 15.0 if fwhm_cm is None else fwhm_cm,
                                 -15.0 if shift_cm is None else shift_cm)
    if conv.kind in ("constant", "pahdb"):
        sh, fw, et = conv.constant_lines(freqs, nc, z)
        return bc.line_spectrum(freqs, emitted, nu, sh, fw, et)
    return bc.tdep_spectrum(conv, freqs, emitted, nc, z, nu, shares)


def _canonical(v):
    """``v`` as nested tuples of plain values and arrays for ``_feed``: dicts by sorted items, dataclasses by their
    fields, so that a key never goes through an object's repr."""
    import dataclasses

    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return (type(v).__name__,) + tuple((f.name, _canonical(getattr(v, f.name))) for f in dataclasses.fields(v))
    if isinstance(v, dict):
        return tuple((repr(k), _canonical(x)) for k, x in sorted(v.items(), key=lambda kv: repr(kv[0])))
    if isinstance(v, (tuple, list)):
        return tuple(_canonical(x) for x in v)
    return v


def _spectra_rows_item(item):
    return _spectra_rows(item[2])


def _spectra_rows(job):
    """R[row, nu]: each row the sum of the line spectra of its modes [(freqs, emitted, shares)], ``job`` = (rows, nu, conv,
    nc, z, fwhm_cm, shift_cm, band_shape): the stored rows of ``hydrogenation_state_spectra`` and ``deposit_spectra``."""
    rows, nu, conv, nc, z, fwhm_cm, shift_cm, band_shape = job
    return np.array([sum(_line_spectrum_of(conv, nc, z, f_, e_, nu, fwhm_cm, shift_cm, w_, band_shape)
                         for f_, e_, w_ in row) for row in rows]).reshape(-1, np.size(nu))


#: what ``Population.map_cells`` computes per cell
MAP_CELL_QUANTITIES = ("charge_matrix", "emission_weights", "band_fluxes")
#: the population a ``map_cells`` worker serves (inherited on fork, built by ``_map_init`` otherwise)
_MAP_POP = None


def _map_init(spec):
    """A ``map_cells`` worker's start: its bases run serially, and without fork it builds its population from ``spec``,
    the constructor's arguments (``Population._spec``)."""
    global _MAP_POP
    os.environ["CALIMA_WORKERS"] = "1"
    if spec is not None:
        given, windows, local, de_cm, e_max_ev, params, cache_dir, deh, convention, deep = spec
        _MAP_POP = Population(given, windows, local, de_cm, e_max_ev, params, cache_dir, deh, convention, deep)


def _map_cell(env, what):
    return {w: getattr(_MAP_POP, w)(env) for w in what}


class Population:
    """Band fluxes, charge and intact fractions of a library at an environment (module docstring).

    ``windows_um`` is {band: (lo, hi)} in um, the windows of the observations;
    the bands in ``local`` take off a linear baseline across their window, as
    the observations did (``_band_matrix``). ``cache_dir`` keeps the state
    bases on disk (None: memory only). ``band_convention`` (``band_conventions``; a name or a
    ``BandConvention``) sets the band positions and profiles of the band fluxes and spectra: by default
    ``band_conventions.DEFAULT`` ("sourced_tdep" since clean-up topic 8, G2); "legacy" is the Lorentzian 15 / -15 cm^-1
    of ``_band_matrix``.

    Recurrent fluorescence: population molecules get no Malloci+07 levels, so population RF is off unless
    ``Params.rf_levels="uvlib"`` (opt-in; it failed the C0 gate of 2026-12-13), pending clean-up topic 2.
    """

    def __init__(self, library, windows_um, local=(), de_cm=100.0, e_max_ev=21.5, params=Params(), cache_dir=None,
                 dehydrogenated_emission=True, band_convention="sourced_tdep", deep_emission=False):
        from pycalima.pahchem import band_conventions

        self.band_convention = band_conventions.get(band_convention)
        given = list(library)
        # the constructor's arguments, from which ``map_cells``' spawned workers build their own population
        self._spec = (given, dict(windows_um), tuple(local), de_cm, e_max_ev, params, cache_dir,
                      dehydrogenated_emission, band_convention, deep_emission)
        if params.charge_ladder not in ("cold_limit", "library"):
            raise ValueError(f"charge_ladder must be 'cold_limit' or 'library', not {params.charge_ladder!r}")
        if params.hydrogen_chain not in ("charge_averaged", "joint"):
            raise ValueError(f"hydrogen_chain must be 'charge_averaged' or 'joint', not {params.hydrogen_chain!r}")
        if params.loss_products not in ("cold", "sequential"):
            raise ValueError(f"loss_products must be 'cold' or 'sequential', not {params.loss_products!r}")
        _seq_ker(params.loss_ker)
        if params.anion_h_addition not in ("none", "as_neutral", "scaled"):
            raise ValueError(f"anion_h_addition must be 'none', 'as_neutral' or 'scaled', not {params.anion_h_addition!r}")
        if not (isinstance(params.superh_levels, int) and params.superh_levels >= 0):
            raise ValueError(f"superh_levels must be an integer >= 0, not {params.superh_levels!r}")
        if params.hydrogen_chain == "joint":
            _check_superh(params)
        photo.uv_model_key("li_draine", params.nir_ions)              # raises on an unknown nir_ions
        if params.superh_emission not in ("parent", "ch_split"):
            raise ValueError(f"superh_emission must be 'parent' or 'ch_split', not {params.superh_emission!r}")
        if params.superh_emission == "ch_split" and params.hydrogen_chain != "joint":
            raise ValueError('superh_emission "ch_split" needs hydrogen_chain "joint" (the other chain has no super-H states)')
        aliphatic = [m for m in given if m.edges.get("aliphatic", 0) > 0]
        if aliphatic:
            import warnings

            warnings.warn(ALIPHATIC_RECORD_WARNING.format(n=len(aliphatic), name=aliphatic[0].name), stacklevel=2)
        if (params.recurrent_fluorescence and params.rf_levels not in ("malloci07", "none")
                and not any(rf_levels(m, z, params) for m in given for z in m.charges)):
            _warn_no_rf()
        if params.de_cm != Params.de_cm or params.e_max_ev != Params.e_max_ev:
            raise ValueError(f"Params.de_cm ({params.de_cm:g}) and e_max_ev ({params.e_max_ev:g}) set BaselineModel's grid "
                             f"only: a Population's cascades take its constructor's de_cm and e_max_ev, its loss cascades "
                             f"population.LOSS_DE_CM and LOSS_E_MAX_EV")
        if params.rate_form != "rrkm":                      # clean-up topic 5a, A3 (it was silently ignored)
            raise ValueError(f"rate_form sets BaselineModel's rates only; Population's loss tables are RRKM (not "
                             f"{params.rate_form!r})")
        if params.ionisation_heating and params.ionising_photons_heat:
            raise ValueError("ionisation_heating (the product's cascade) and ionising_photons_heat (the absorbing state's) "
                             "would count the energy an ionisation leaves twice: choose one")
        # the calibrated thresholds and the ladder to the cold limit, on copies (``calibrate_thresholds``,
        # ``extend_ladder``); the caller's molecules map to them (``_own``)
        own = calibrate_thresholds(given, params)
        self.library = ([extend_ladder(m, params.disruption) for m in own] if params.charge_ladder == "cold_limit"
                        else own)
        self.windows, self.p = dict(windows_um), params
        # True: N_H0 ... N_H0-3 emit in proportion to the hydrogenation chain (``emission_weights``); False: the
        # intact molecule alone, as before 2026-10-25 (its callers then filter on ``intact_fractions``)
        self.dehydrogenated_emission = bool(dehydrogenated_emission)
        # True: the states below the ladder emit too (``deep_weights``, ``deep_state_emission``; clean-up topic 8, F1).
        # Opt-in: the bare C24 skeleton that then dominates coronene in diffuse gas gives 6.2/11.2 of 9-32 (A3(ii))
        self.deep_emission = bool(deep_emission)
        self.local = tuple(local)
        self._tdep_windows = OrderedDict()          # _window_matrix's memo of the "tdep" matrices, per shape
        self._draine_shapes = OrderedDict()          # the old-star Draine shapes in use, oldest first (DRAINE_SHAPES_KEPT)
        self.bands = tuple(self.windows)
        self.de_cm, self.e_max_cm = float(de_cm), e_max_ev * dos.CM_PER_EV
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self.zmin = min(min(m.charges) for m in self.library)
        self.zs = tuple(range(self.zmin, max(max(m.charges) for m in self.library) + 1))
        self.present = np.array([[z in m.species for z in self.zs] for m in self.library])
        self.nc = np.array([m.nc for m in self.library], dtype=float)
        self._index = {id(m): s for s, m in enumerate(given)} | {id(m): s for s, m in enumerate(self.library)}
        self._arrays = {}
        self._capture = {}
        self._chains = {}                # environment -> ``_chain_distributions``, the last CHAIN_MEMO of them
        self._charges = {}               # environment -> ``charge_matrix``, the last CHAIN_MEMO of them
        self._charges_deh = {}           # environment -> ``_charge_deh`` (the dehydrogenated molecules'), alongside
        self._charges_deh_k = {}         # environment -> ``_charge_deh_k`` (Params.fdeh_thresholds "per_k"), alongside
        self._ion_ups = {}               # environment -> ``_ion_up``, the last CHAIN_MEMO of them
        self._ion_heats = {}             # environment -> ``_ion_heat``, the last CHAIN_MEMO of them
        self._terms = {}                 # environment -> ``_flow_terms``, the last FLOW_MEMO of them
        self._kernels = {}               # environment -> ``_loss_kernel``, the last FLOW_MEMO of them
        self._kernels_seq = {}           # environment -> ``_loss_kernel(seq=True)``, the last FLOW_MEMO of them
        self._resp_seq = {}              # (id(mol), z, which) -> ``deposit_response_seq``
        self._nonemit_warned = set()     # molecules ``_warn_nonemitting`` has warned of
        self._seq_warned = False
        self._resp = {}                  # (id(mol), z) -> ``_response``
        self._resp_keys = {}             # the same -> its disk key (``deposit_spectra``'s stored rows)
        self._joints = {}                # environment -> ``_joint_distributions``, the last CHAIN_MEMO of them
        self._joint_wts = {}             # (environment, bare) -> ``_joint_weights``, the last FLOW_MEMO of them
        self._joint_builds = {}          # environment -> ``_joint_build``, the last FLOW_MEMO of them

    def _own(self, mol):
        """The population's copy of ``mol`` (its ladder extended, ``extend_ladder``), or ``mol`` if not in it."""
        s = self._index.get(id(mol))
        return mol if s is None else self.library[s]

    def _cell_env(self, env):
        """``env`` as the population sees the cell (every method taking an Environment, ``_in_cell``). Idempotent.

        With ``Params.cosmic_rays`` and zeta_cr > 0 the cosmic-ray-induced UV field (``cr_uv``) joins the cell's field
        unless it holds one already (clean-up topic 7, J1, the user's D5a(b), automatic at any G0): a "sum" of the
        field's own shape (or parts) at weight 1 and ("cr_uv", "heays17", cr_uv_x_h2, signature) at
        ``cr_uv.scale(zeta_cr) / g0``; at g0 = 0 (a dark cell) the CR-UV field alone, g0 = ``cr_uv.scale(zeta_cr)``.
        A cell of its own (G0, zeta) ratio is a shape of its own, with its bases. Before, the field was the caller's
        to add (F-3 warned once when it was missing). Elsewhere ``env`` itself."""
        if not (self.p.cosmic_rays and getattr(env, "zeta_cr", 0.0) > 0.0):
            return env
        sh = field_shape(env)
        if has_cr_uv(sh):
            return env
        from pycalima.pahchem import cr_uv

        g = cr_uv.scale(env.zeta_cr)
        if env.g0 <= 0.0:
            return replace(env, g0=g, field_cr_uv=CR_UV_SOURCE, field_sum=())
        part = (("cr_uv", CR_UV_SOURCE, float(env.cr_uv_x_h2), cr_uv.signature(CR_UV_SOURCE)), g / env.g0)
        own = tuple(sh[1]) if sh[0] == "sum" else ((tuple(sh), 1.0),)
        return replace(env, field_cr_uv=None, field_sum=own + (part,))

    @_in_cell
    def cell_shape(self, env):
        """The field shape the population reads ``env`` with (``_cell_env``, ``_shape``): pass it to the functions of a
        shape (``basis``, ``prepare``, ``_live_charges``) for that cell."""
        return self._shape(env)

    def _passages_on(self, env):
        """Whether the cell has passages: cosmic rays (``Params.cosmic_rays``, zeta_cr > 0) or hot gas
        (``Params.hot_gas``, T > 0 and electrons or ions)."""
        if self.p.cosmic_rays and getattr(env, "zeta_cr", 0.0) > 0.0:
            return True
        return bool(self.p.hot_gas and env.temperature_k > 0.0
                    and (env.n_e > 0.0 or any(n > 0.0 for _, n in getattr(env, "ions", ()))))

    def _shape(self, env):
        """The field shape of the cell (``field_shape``), a ``_PassageShape`` where it has passages."""
        sh = field_shape(env)
        if sh[0] == "draine" and len(sh) == 2:                 # one per G0: keep the last DRAINE_SHAPES_KEPT (D4)
            self._draine_shapes[sh] = None
            self._draine_shapes.move_to_end(sh)
            while len(self._draine_shapes) > DRAINE_SHAPES_KEPT:
                self._forget_shape(self._draine_shapes.popitem(last=False)[0])
        return _PassageShape(sh) if self._passages_on(env) else sh

    def _forget_shape(self, shape):
        """Drop the entries of ``_arrays`` and of the molecules' ``_cache`` whose key holds ``shape`` (plain or as a
        ``_PassageShape``) as an element (``DRAINE_SHAPES_KEPT``)."""
        target = tuple(shape)

        def held(k):
            return isinstance(k, tuple) and any(isinstance(e, tuple) and len(e) == 2 and isinstance(e[0], str)
                                                and e[0] == "draine" and tuple(e) == target for e in k)
        for d in (self._arrays, *(m._cache for m in self.library)):
            for k in [k for k in d if held(k)]:
                del d[k]

    def _live(self, shape):
        """live[s, slot]: the states that can hold molecules under ``shape``. Above +1 only photoionisation raises the
        charge (ions and associative detachment act on -1 and 0), so a state is live if the one below is and ionises in
        this field shape (k_up > 0); the others have f = 0 at every G0 and get no basis. A ladder to the cold limit then
        costs only the states the field reaches (in a field cut at 13.6 eV, those whose threshold from below is under
        13.6 eV, as WD01 eq. 22). Where C 1s absorption has its own branching (``_kshell_on``), every state is live: its
        +2 and +3 steps reach past the states the valence photons reach, and were counted as Coulomb explosions before
        2026-11-19 (an X-ray field's whole K-shell rate out of the live top).

        With the joint chain the one below ionises if it does at any N_H, at the lowest of its shifted thresholds
        (``_threshold_shift``, ``_shifted_yield``: a yield is non-zero from its threshold on, so the lowest decides).
        Until 2026-11-30 only the intact threshold counted, and the joint chain booked the ionisations of the live top's
        states of lower threshold (super-hydrogenated, or dehydrogenated with ``threshold_shifts = "andrews16"``) as
        Coulomb explosions of the whole molecule, though they land on the next charge, inside the ladder: C34H16 (7203)
        and C28H14 (2226) at +2 under Kurucz 20-40 kK stars, whose N_H0+2 states ionise from 13.51 and 13.60 eV.

        Passages (cosmic rays, hot gas) make every charge live in the cells that have them: their shape is a
        ``_PassageShape`` (``_shape``). Until clean-up topic 7 (F-2) the flags alone did, whatever the cell.
        ``Params.all_charges_live`` makes every charge live in every cell (``gsd.pah_kernels``: one state set for all its
        bases)."""
        key = ("live", shape)
        if key not in self._arrays and (isinstance(shape, _PassageShape) or self._kshell_on(shape)
                                        or self.p.all_charges_live):
            self._arrays[key] = self.present.copy()        # passages and C 1s Auger steps (+1 ... +3) reach every charge
        if key not in self._arrays:
            field1 = _unit_field(shape)
            live = self.present.copy()
            K = int(self.p.superh_levels)
            for s, mol in enumerate(self.library):
                for z in mol.charges:
                    if z < 2:
                        continue
                    i = z - self.zmin
                    if live[s, i - 1]:
                        sigma = photo.sigma_uv(mol.nc, z - 1, E_PH, photo.uv_model_key(self.p.uv_cross_section, self.p.nir_ions)) * self.p.sigma_scale
                        shifts = ([self._threshold_shift(mol, m, z - 1) for m in range(mol.nh + K + 1)]
                                  if self._joint_on() else [])
                        y = _shifted_yield(mol, z - 1, self.p, min([0.0, *shifts]))
                        live[s, i] = photo.ionisation_rate(field1, sigma, y, E_PH) > 0.0
                    else:
                        live[s, i] = False
            self._arrays[key] = live
        return self._arrays[key]

    def _live_charges(self, mol, shape):
        """The live charges of ``mol`` (one of the population's) under ``shape`` (``_live``)."""
        row = self._live(shape)[self._index[id(mol)]]
        return tuple(z for z in mol.charges if row[z - self.zmin])

    # -- bases -----------------------------------------------------------------------------------
    def _ckey(self, shape, z, mol=None):
        """Memory-cache key: everything a basis can depend on (the disk cache keys on the inputs themselves). The plain
        field shape: a state's basis does not depend on the passages (``_PassageShape``), so the cells with and without
        them share it and a passage cell builds only its extra charges' bases."""
        th = tuple(sorted(mol.ionisation_ev.items())) if mol is not None else ()
        return ("basis", tuple(shape), z, self.de_cm, self.e_max_cm, self.p, th)

    def _load(self, key):
        f = None if self.cache_dir is None else self.cache_dir / f"{key}.npz"
        if f is None or not f.exists():
            return None
        d = np.load(f)
        n_l = sum(1 for k in range(1, 4) if f"ladder_freqs_{k}" in d)
        return StateBasis(d["freqs_cm"], d["emitted"], float(d["k_up"]), float(d["absorbed"]),
                          float(d["recombination"]) if "recombination" in d else 0.0,
                          d["ladder_h"] if "ladder_h" in d else None, d["ladder_h2"] if "ladder_h2" in d else None,
                          tuple(d[f"ladder_freqs_{k}"] for k in range(1, n_l + 1)),
                          tuple(d[f"ladder_emitted_{k}"] for k in range(1, n_l + 1)),
                          d["ladder_c2h2"] if "ladder_c2h2" in d else None, d["ladder_hp"] if "ladder_hp" in d else None,
                          float(d["rf_power"]) if "rf_power" in d else 0.0,
                          tuple(float(v) for v in d["ladder_rf_power"]) if "ladder_rf_power" in d else (),
                          d["sink_bound"] if "sink_bound" in d else None,
                          d["sink_dropped"] if "sink_dropped" in d else None,
                          self._load_products(d), d["sink_total"] if "sink_total" in d else None)

    @staticmethod
    def _load_products(d):
        """``StateBasis.product_emitted`` from a stored basis: arrays "prod_<k>_<i>" (none in sink-free bases)."""
        names = [n for n in d.files if n.startswith("prod_")]
        if not names:
            return ()
        by_k = {}
        for n in names:
            k, i = (int(v) for v in n[5:].split("_"))
            by_k.setdefault(k, []).append((i, d[n]))
        return tuple(tuple(sorted(by_k.get(k, []), key=lambda t: t[0])) for k in range(max(by_k) + 1))

    def _stored(self, inp):
        """(key, stored basis or None) of ``inp``: on disk, or without ``cache_dir`` this process's (``_BASIS_MEMO``).
        Until 2026-11-30 a basis stored under the key before ``_feed`` (2026-10-20) was linked to the new one; that key
        held BASIS_VERSION too, so it found nothing after version 4."""
        key = _basis_key(inp)
        if self.cache_dir is None:
            return key, _BASIS_MEMO.get(key)
        return key, self._load(key)

    def _save(self, key, b):
        if self.cache_dir is None:
            _remember_basis(key, b)
        else:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            # written under a temporary name and renamed, so a concurrent reader never sees half a file
            tmp = self.cache_dir / f"{key}.{os.getpid()}.tmp.npz"
            np.savez(tmp, freqs_cm=b.freqs_cm, emitted=b.emitted, k_up=b.k_up,
                     absorbed=b.absorbed, recombination=b.recombination,
                     ladder_h=b.ladder_h if b.ladder_h is not None else np.zeros((4, K_H_G0_GRID.size)),
                     ladder_h2=b.ladder_h2 if b.ladder_h2 is not None else np.zeros((4, K_H_G0_GRID.size)),
                     ladder_c2h2=b.ladder_c2h2 if b.ladder_c2h2 is not None else np.zeros((4, K_H_G0_GRID.size)),
                     ladder_hp=b.ladder_hp if b.ladder_hp is not None else np.zeros((4, K_H_G0_GRID.size)),
                     rf_power=b.rf_power, ladder_rf_power=np.array(b.ladder_rf_power, dtype=float),
                     **{f"ladder_freqs_{k + 1}": f_ for k, f_ in enumerate(b.ladder_freqs)},
                     **{f"ladder_emitted_{k + 1}": e for k, e in enumerate(b.ladder_emitted)},
                     **({"sink_bound": b.sink_bound, "sink_dropped": b.sink_dropped, "sink_total": b.sink_total}
                        if b.sink_bound is not None else {}),
                     **{f"prod_{k}_{i}": e for k, prods in enumerate(b.product_emitted) for i, e in prods})
            os.replace(tmp, self.cache_dir / f"{key}.npz")

    def prepare(self, shape, workers=None):
        """Give every live state (``_live``) its basis under ``shape``: from memory, the disk cache, or built in parallel."""
        todo = []
        for mol in self.library:
            for z in self._live_charges(mol, shape):
                for d in (0.0,) + self._basis_shifts(mol, z):      # the joint chain's shifted bases too (M2)
                    ck = self._ckey(shape, z, mol) + ((("shift", d),) if d else ())
                    if ck in mol._cache:
                        continue
                    inp = _basis_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p, d)
                    key, b = self._stored(inp)
                    if b is None:
                        todo.append((mol, ck, key, inp))
                    else:
                        mol._cache[ck] = b
        if not todo:
            return
        workers = default_workers(workers)

        def keep(t, b):
            mol, ck, key, _ = t
            mol._cache[ck] = b
            self._save(key, b)

        if workers > 1 and len(todo) > 4:
            from concurrent.futures import ProcessPoolExecutor, as_completed

            # each basis is stored as it arrives, so a failing state does not discard the others
            failed = None
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futures = {ex.submit(_build, t[3]): t for t in todo}
                for fut in as_completed(futures):
                    try:
                        keep(futures[fut], fut.result())
                    except Exception as exc:      # noqa: BLE001 - re-raised once the rest are stored
                        failed = failed or exc
            if failed is not None:
                raise failed
        else:
            for t in todo:
                keep(t, _build(t[3]))

    def basis(self, mol, z, shape):
        """``StateBasis`` of ``mol`` (the population's copy, ``_own``) at charge z under ``shape``. Under the joint chain
        with shifted thresholds (``_member_shifts``) the composite of ``_composite_basis``: each member N_H0 - k from the
        basis at its own threshold (clean-up topic 8, M2), so that every consumer of the members (their IR, sinks, loss
        tables, books) takes the shifted state's."""
        mol = self._own(mol)
        b = self.shifted_basis(mol, z, shape, 0.0)
        d = self._member_shifts(mol, z)
        if not any(d):
            return b
        ck = ("composite",) + self._ckey(shape, z, mol)
        if ck not in mol._cache:
            mol._cache[ck] = _composite_basis(b, [self.shifted_basis(mol, z, shape, dk) if dk else None for dk in d])
        return mol._cache[ck]

    def shifted_basis(self, mol, z, shape, shift):
        """``StateBasis`` of (mol, z) under ``shape`` with its threshold shifted by ``shift`` [eV] (``_basis_inputs``);
        at 0 the intact basis. Memory and disk cached like every basis."""
        mol = self._own(mol)
        ck = self._ckey(shape, z, mol) + ((("shift", float(shift)),) if shift else ())
        if ck not in mol._cache:
            inp = _basis_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p, shift)
            key, b = self._stored(inp)
            if b is None:
                b = _build(inp)
                self._save(key, b)
            mol._cache[ck] = b
        return mol._cache[ck]

    def _member_shifts(self, mol, z):
        """(d_0, ..., d_3) [eV]: the threshold shift of charge z at N_H0 - k (``_threshold_shift``) under the joint chain,
        0 past the ladder (N_H < 1) and with any other chain. d_0 is 0 (the intact molecule's)."""
        if not self._joint_on():
            return (0.0,) * N_EMITTING
        mol = self._own(mol)
        d = tuple(float(self._threshold_shift(mol, mol.nh - k, z)) if mol.nh - k >= 1 else 0.0 for k in range(N_EMITTING))
        if d[0] != 0.0:
            raise ValueError(f"{mol.name}: the shift of N_H0 itself is {d[0]} eV, not 0")
        return d

    def _basis_shifts(self, mol, z):
        """The distinct non-zero shifts whose bases (mol, z) needs (``shifted_basis``): its members' and its emitting
        super-hydrogenated states' (``_superh_shifts``)."""
        return tuple(sorted({d for d in self._member_shifts(mol, z) + self._superh_shifts(mol, z) if d}))

    def _superh_shifts(self, mol, z):
        """(d_1, ..., d_K) [eV]: the threshold shifts of charge z at N_H0 + j, j = 1 ... superh_levels, where those states
        emit as the parent (the joint chain with ``dehydrogenated_emission`` and ``Params.superh_emission`` "parent");
        () elsewhere. Each emits from ``shifted_basis`` at its d_j, member 0 (``_superh_states``; clean-up topic 8,
        M2)."""
        if not (self._joint_on() and self.dehydrogenated_emission and self.p.superh_emission != "ch_split"):
            return ()
        mol = self._own(mol)
        return tuple(float(self._threshold_shift(mol, mol.nh + j, z)) for j in range(1, int(self.p.superh_levels) + 1))

    def _input_power(self, mol, z, shape, shift):
        """absorbed + recombination [cm^-1 s^-1 at G0 = 1] of (mol, z) at threshold ``shift``: the intact basis's at 0,
        a built shifted basis's, else ``_basis_input_power`` (memory cached); bitwise the same either way (M2)."""
        return self._input_and_k_up(mol, z, shape, shift)[0]

    def _input_and_k_up(self, mol, z, shape, shift):
        """(``_input_power``, k_up [s^-1 at G0 = 1]) of (mol, z) at threshold ``shift``."""
        mol = self._own(mol)
        if not shift:
            b = self.shifted_basis(mol, z, shape, 0.0)
            return b.absorbed + b.recombination, b.k_up
        ck = self._ckey(shape, z, mol) + (("shift", float(shift)),)
        if ck in mol._cache:
            b = mol._cache[ck]
            return b.absorbed + b.recombination, b.k_up
        ck = ("inpower",) + ck
        if ck not in mol._cache:
            mol._cache[ck] = _basis_input_power(**_basis_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p, shift))
        return mol._cache[ck]

    def _rec_groups(self, mol, z, nn):
        """[(which, mask[N_H])]: the capture sets into charge z of the joint chain, per group of N_H = 0 ... nn - 1 with
        the same threshold shift d (``_threshold_shift``): "rec" at d = 0, ("rec", d) else, each capture depositing its
        state's own threshold IP + d plus the electron's energy (clean-up topic 8, M2)."""
        key = ("rec_groups", id(mol), z, nn)
        if key not in self._arrays:
            groups = {}
            for m in range(nn):
                groups.setdefault(float(self._threshold_shift(mol, m, z)), []).append(m)
            out = []
            for d, ms in sorted(groups.items()):
                mask = np.zeros(nn, dtype=bool)
                mask[ms] = True
                out.append(("rec" if d == 0.0 else ("rec", d), mask))
            self._arrays[key] = out
        return self._arrays[key]

    def _rec_sets(self, shape):
        """[(s, z, which)]: the shifted capture sets of ``_rec_groups`` of every live state, for ``_responses``."""
        K = int(self.p.superh_levels)
        return [(s, z, w) for s, mol in enumerate(self.library) for z in self._live_charges(mol, shape)
                if z < max(mol.charges) and z + 1 in self._live_charges(mol, shape)
                for w, _ in self._rec_groups(mol, z, mol.nh + K + 1) if w != "rec"]

    def _superh_states(self, env):
        """[(s, z, d, w)]: the super-hydrogenated states that emit at a shifted threshold (``_superh_shifts``), their
        joint shares w summed per (z, d) over N_H0 + j; those at d = 0 stay in ``emission_weights``' k = 0 (M2)."""
        out = []
        if not any(self._superh_shifts(mol, z) for mol in self.library for z in mol.charges):
            return out
        shape = self._shape(env)
        for s, ((lo, F, *_), mol) in enumerate(zip(self._joint_distributions(env), self.library)):
            live = set(self._live_charges(mol, shape))
            for a in range(F.shape[0]):
                z = self.zs[lo + a]
                if z not in live:
                    continue
                acc = {}
                for j, d in enumerate(self._superh_shifts(mol, z), start=1):
                    if d and mol.nh + j < F.shape[1]:
                        acc[d] = acc.get(d, 0.0) + float(F[a, mol.nh + j])
                out.extend((s, z, d, w) for d, w in sorted(acc.items()) if w > 0.0)
        return out

    def _superh_modes(self, mol, z, shape, d):
        """[(freqs, IR power per mode at G0 = 1)]: member 0 of ``shifted_basis`` at d, its products' after it."""
        return self._member_modes(self.shifted_basis(mol, z, shape, d))[0]

    @_in_cell
    def superh_bands(self, env):
        """dF[s, band]: the band power of the super-hydrogenated states at shifted thresholds (``_superh_states``) per
        molecule, each on its shifted basis's member 0 and temperature shares (M2); 0 without them."""
        shape = self._shape(env)
        dF = np.zeros((len(self.library), len(self.bands)))
        for s, z, d, w in self._superh_states(env):
            mol = self.library[s]
            dF[s] += w * sum(e_ @ self._window_matrix(mol, z, shape, f_, d) for f_, e_ in self._superh_modes(mol, z, shape, d))
        return env.g0 * dF

    @_in_cell
    def superh_spectra(self, env, nu_cm, fwhm_cm=None, shift_cm=None, band_shape=None):
        """dP[s, i]: the IR spectrum of the super-hydrogenated states at shifted thresholds per molecule, with the line
        profiles of ``_line_spectrum`` or ``band_shape``, as ``deep_spectra`` (M2)."""
        from pycalima.pahchem import spectral_fit

        nu = np.asarray(nu_cm, dtype=float)
        shape = self._shape(env)
        dP = np.zeros((len(self.library), nu.size))
        for s, z, d, w in self._superh_states(env):
            mol = self.library[s]
            dP[s] += w * sum(spectral_fit.shaped_spectrum(f_, e_, nu, band_shape) if band_shape is not None
                             else self._line_spectrum(mol, z, shape, f_, e_, nu, fwhm_cm, shift_cm, d)
                             for f_, e_ in self._superh_modes(mol, z, shape, d))
        return env.g0 * dP

    @_in_cell
    def superh_mode_table(self, env):
        """{s: [(freqs [cm^-1], IR power per mode [cm^-1 s^-1 per molecule])]}: the modes of the super-hydrogenated states
        at shifted thresholds, weighted by their shares and G0 (what ``spectral_fit.molecule_table`` packs; M2)."""
        out = {}
        shape = self._shape(env)
        for s, z, d, w in self._superh_states(env):
            out.setdefault(s, []).extend((f_, env.g0 * w * e_) for f_, e_ in self._superh_modes(self.library[s], z, shape, d))
        return out

    # -- band conventions --------------------------------------------------------------------------
    def _shares_file(self, inp):
        from pycalima.pahchem import band_conventions as bc

        if self.cache_dir is None:
            return None
        # what the shares depend on besides the basis (clean-up topic 8, B6): the classes (the rows), the temperature
        # edges (the columns) and ``bin_temperatures``' defaults
        import inspect

        h = hashlib.sha1(f"t{TSHARES_VERSION}".encode())
        defaults = {k: v.default for k, v in inspect.signature(bc.bin_temperatures).parameters.items()
                    if v.default is not inspect.Parameter.empty}
        for v in (repr(bc.CLASSES), bc.T_EDGES, tuple(sorted(defaults.items()))):
            _feed(h, v)
        return self.cache_dir / "tshares" / f"{_basis_key(inp)}-t{TSHARES_VERSION}-{h.hexdigest()[:12]}.npy"

    def temperature_shares(self, mol, z, shape, shift=0.0):
        """W[class, T bin] of ``emission_temperature_shares`` for ``mol`` at charge z (memory and disk cached), at the
        threshold ``shift`` (``_basis_inputs``; the joint chain's shifted members, clean-up topic 8 M2)."""
        mol = self._own(mol)
        ck = ("tshares",) + self._ckey(shape, z, mol) + ((("shift", float(shift)),) if shift else ())
        if ck not in mol._cache:
            inp = _basis_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p, shift)
            f = self._shares_file(inp)
            if f is not None and f.exists():
                W = np.load(f)
            else:
                W = emission_temperature_shares(**inp)
                self._save_shares(f, W)
            mol._cache[ck] = W
        return mol._cache[ck]

    @staticmethod
    def _save_shares(f, W):
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npy")
            np.save(tmp, W)
            os.replace(tmp, f)

    def prepare_temperature_shares(self, shape, workers=None):
        """Build the ``temperature_shares`` of every state under ``shape`` (only "tdep" conventions use them),
        in parallel like ``prepare``."""
        todo = []
        for mol in self.library:
            for z in self._live_charges(mol, shape):
                extra = self._extra_shifts(mol, z) if (self._deep_on() or self.p.superh_emission == "ch_split") else ()
                for d in (0.0,) + tuple(sorted(set(self._basis_shifts(mol, z)) | {x for x in extra if x})):
                    ck = ("tshares",) + self._ckey(shape, z, mol) + ((("shift", d),) if d else ())
                    if ck in mol._cache:
                        continue
                    inp = _basis_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p, d)
                    f = self._shares_file(inp)
                    if f is not None and f.exists():
                        mol._cache[ck] = np.load(f)
                    else:
                        todo.append((mol, ck, f, inp))
        workers = default_workers(workers)
        if workers > 1 and len(todo) > 4:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=workers) as ex:
                for (mol, ck, f, _), W in zip(todo, ex.map(_build_shares, [t[3] for t in todo])):
                    mol._cache[ck] = W
                    self._save_shares(f, W)
        else:
            for mol, ck, f, inp in todo:
                mol._cache[ck] = W = emission_temperature_shares(**inp)
                self._save_shares(f, W)

    def _window_matrix(self, mol, z, shape, freqs, shift=0.0):
        """M[i, band] of the population's band convention for modes ``freqs`` of ``mol`` at charge z (a "tdep" one with
        the temperature shares at threshold ``shift``: the joint chain's shifted members, M2).

        The "tdep" matrices are memoised for the TDEP_WINDOW_SHAPES latest field shapes (clean-up topic 8, G2; one
        shape until topic 9, A6, so that alternating shapes rebuilt everything): every deposit's members and
        every environment of a shape ask for the same few mode sets, and each matrix is a sum of window matrices over the
        temperature bins. The key holds all the matrix depends on: the molecule, the state's basis key (``_ckey``: shape,
        z, the parameters, the thresholds), which sets its ``temperature_shares``, the modes' bytes, the convention, the
        windows and ``local``. A few shapes at a time bound the memory (v400 at the fits' 10 bands: ~0.4 GiB per shape
        if every state is live); the arrays are read-only (callers only contract them)."""
        from pycalima.pahchem import band_conventions as bc

        conv = self.band_convention
        if conv.kind == "legacy":
            return _band_matrix(freqs, self.windows, self.local)
        if conv.kind in ("constant", "pahdb"):
            sh, fw, et = conv.constant_lines(freqs, mol.nc, z)
            return bc.window_matrix(freqs, self.windows, self.local, sh, fw, et)
        mol = self._own(mol)
        f = np.ascontiguousarray(freqs, dtype=float)
        sk = tuple(shape)
        if sk in self._tdep_windows:
            self._tdep_windows.move_to_end(sk)
        else:
            self._tdep_windows[sk] = {}
            while len(self._tdep_windows) > TDEP_WINDOW_SHAPES:
                self._tdep_windows.popitem(last=False)
        memo = self._tdep_windows[sk]
        ck = (mol.name, mol.nc, mol.nh) + self._ckey(shape, z, mol) + (
            f.size, hashlib.sha1(f.tobytes()).hexdigest(), conv, tuple(self.windows.items()), tuple(self.local),
            float(shift))
        M = memo.get(ck)
        if M is None:
            M = bc.tdep_window_matrix(conv, f, mol.nc, z, self.windows, self.local,
                                      self.temperature_shares(mol, z, shape, shift))
            M.flags.writeable = False
            memo[ck] = M
        return M

    def _line_spectrum(self, mol, z, shape, freqs, emitted, nu, fwhm_cm, shift_cm, threshold_shift=0.0):
        """IR power per cm^-1 on ``nu``: fixed Lorentzians (``fwhm_cm``, ``shift_cm``) if given, else the convention."""
        return _line_spectrum_of(self.band_convention, mol.nc, z, freqs, emitted, nu, fwhm_cm, shift_cm,
                                 self._row_shares(mol, z, shape, fwhm_cm, shift_cm, None, threshold_shift))

    def _row_shares(self, mol, z, shape, fwhm_cm, shift_cm, band_shape, threshold_shift=0.0):
        """The temperature shares a line spectrum of (mol, z) takes: the "tdep" convention's without a fixed profile or
        ``band_shape``, else None."""
        if band_shape is not None or fwhm_cm is not None or shift_cm is not None or self.band_convention.kind != "tdep":
            return None
        return self.temperature_shares(mol, z, shape, threshold_shift)

    def _spectra_file(self, kind, keys, nu, fwhm_cm, shift_cm, band_shape):
        """cache_dir/spectra/<kind>-<hash>.npy: stored spectra rows (clean-up topic 9, D1), keyed on ``keys`` (the
        basis, response and shares keys the rows are built from), the frequencies' bytes, the band convention and its
        laws (``band_conventions``' module constants) and SPECTRA_VERSION. None (rows not stored) without a cache_dir or
        with a fixed profile (``fwhm_cm``, ``shift_cm``) or ``band_shape``: those are a fit's trials, each used once
        (review R8)."""
        from pycalima.pahchem import band_conventions as bc

        if self.cache_dir is None or fwhm_cm is not None or shift_cm is not None or band_shape is not None:
            return None
        h = hashlib.sha1(f"s{SPECTRA_VERSION}-{kind}".encode())
        h.update(hashlib.sha1(np.ascontiguousarray(nu, dtype="<f8").tobytes()).digest())
        # by value, not by repr, which np.set_printoptions changes (review R12)
        laws = tuple((k, _canonical(v)) for k, v in sorted(vars(bc).items()) if k.isupper() and not callable(v))
        for v in (tuple(keys), _canonical(self.band_convention), laws):
            _feed(h, v)
        return self.cache_dir / "spectra" / f"{kind}-{h.hexdigest()[:24]}.npy"

    def _row_keys(self, mol, z, shape, shifts, fwhm_cm, shift_cm, band_shape):
        """The keys rows of (mol, z) under ``shape`` depend on through their modes and shares: the key of every basis
        they are built from, the unshifted one and the shifted members' at each threshold shift in ``shifts`` (the joint
        chain's, ``_composite_basis``), under every convention (review R1: outside "tdep" only the unshifted one was
        keyed, so a joint population read a charge-averaged one's rows); under "tdep" also the shares' files
        (``_shares_file``) at those shifts."""
        keys = tuple(_basis_key(_basis_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p, d)) if d else
                     _basis_key(_basis_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p))
                     for d in sorted({0.0, *shifts}))
        if self._row_shares(mol, z, shape, fwhm_cm, shift_cm, band_shape, 0.0) is not None:
            keys += tuple(self._shares_file(_basis_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p, d)).name
                          for d in shifts)
        return keys

    def _stored_rows(self, todo):
        """{tag: R} of ``todo`` [(tag, file, job)]: each read from its file, else built (``_spectra_rows``, the rest pooled
        past POOL_AFTER_S by ``_run_jobs``) and stored atomically (a killed run leaves only *.tmp files, which nothing
        removes: review R12, as for every other store of the cache_dir)."""
        out, build = {}, []
        for tag, f, job in todo:
            if f is not None and f.exists():
                out[tag] = np.load(f)
            else:
                build.append((tag, f, job))

        def keep(item, R):
            tag, f, _ = item
            out[tag] = R
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npy")
                np.save(tmp, R)
                os.replace(tmp, f)
        _run_jobs(_spectra_rows_item, build, default_workers(), keep)
        return out

    def _stack(self, shape):
        """k_up[s, slot] at G0 = 1; 0 where absent (the log k_H table beside it went with ``StateBasis.k_h``, clean-up topic
        9 C1). The band power is ``_stack_bands``: split off in
        clean-up topic 8, G2, so that the charge solves, which need k_up alone, do not build the "tdep" convention's
        temperature shares of every state."""
        key = ("stack", shape)
        if key not in self._arrays:
            self.prepare(shape)
            n, m = len(self.library), len(self.zs)
            k_up = np.zeros((n, m))
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    k_up[s, z - self.zmin] = self.basis(mol, z, shape).k_up
            self._arrays[key] = k_up
        return self._arrays[key]

    def _stack_bands(self, shape):
        """B[s, slot, band]: each live state's band power at G0 = 1 (the population's convention); 0 where absent."""
        key = (shape, tuple(self.windows.items()), self.local, self.band_convention)
        if key not in self._arrays:
            self.prepare(shape)
            B = np.zeros((len(self.library), len(self.zs), len(self.bands)))
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    b = self.basis(mol, z, shape)
                    B[s, z - self.zmin] = sum(e_ @ self._window_matrix(mol, z, shape, f_)
                                              for f_, e_ in self._member_modes(b)[0])
            self._arrays[key] = B
        return self._arrays[key]

    def _k_up(self, shape):
        """k_up[s, slot] at G0 = 1 [s^-1]: each live state's photoionisation (detachment) rate, the one its basis holds
        (``_cascade_start``: the same sigma, yield and field), without building the basis: the charge chain alone needs no
        more (with ``Params.fission`` its proton emission needs the loss tables, and so the bases)."""
        key = ("k_up", shape)
        if key not in self._arrays:
            field1 = _unit_field(shape)
            k = np.zeros((len(self.library), len(self.zs)))
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    sigma = state_sigma(mol, z, self.p)
                    k[s, z - self.zmin] = photo.ionisation_rate(field1, sigma, _yield(mol, z, self.p), E_PH)
            self._arrays[key] = k
        return self._arrays[key]

    def _double_stack(self, shape):
        """k2[s, slot]: the part of k_up (G0 = 1) that removes two electrons (``Params.double_ionisation``), the same
        sigma, field and yield times ``photo.double_fraction`` above ``double_threshold``; 0 for anions, the top state
        (every ionisation out of it is an explosion) and with "none"."""
        key = ("double", shape)
        if key not in self._arrays:
            if self.p.double_ionisation not in ("none", "knockout"):
                raise ValueError(f"double_ionisation must be 'none' or 'knockout', not {self.p.double_ionisation!r}")
            if self.p.double_ionisation != "none" and self.p.ionising_photons_heat:
                raise ValueError("double_ionisation is not combined with ionising_photons_heat: the bases' deposits take one electron")
            k2 = np.zeros((len(self.library), len(self.zs)))
            if self.p.double_ionisation == "knockout":
                field1 = _unit_field(shape)
                for s, mol in enumerate(self.library):
                    for z in self._live_charges(mol, shape):
                        if 0 <= z < max(mol.charges):
                            sigma = self._valence_sigma(mol, z, shape)
                            y2 = _yield(mol, z, self.p) * photo.double_fraction(E_PH, double_threshold(mol, z))
                            k2[s, z - self.zmin] = photo.ionisation_rate(field1, sigma, y2, E_PH)
            self._arrays[key] = k2
        return self._arrays[key]

    def _kshell_on(self, shape):
        """True if C 1s absorption follows its own branching (``Params.kshell`` "auger") and the field reaches the edge."""
        return kshell_applies(self.p, shape)

    def _valence_sigma(self, mol, z, shape):
        """The state's cross section on E_PH less its C 1s part when that has its own branching (``_kshell_on``)."""
        return valence_sigma(mol, z, self.p, shape)

    def _kshell_stack(self, shape):
        """``kshell_rates`` of every live state at G0 = 1: {"k": [J, s, slot] (dz = 1 ... J), "k_node": {(s, slot):
        [J, node]}, "over", "power", "absorbed_hi": [s, slot]}; None unless ``_kshell_on``."""
        key = ("kshell", shape)
        if key not in self._arrays:
            out = None
            if self._kshell_on(shape):
                self.prepare_escape(shape)
                field1 = _unit_field(shape)
                n, m = len(self.library), len(self.zs)
                rows = {}
                over, power, hi = np.zeros((n, m)), np.zeros((n, m)), np.zeros((n, m))
                for s, mol in enumerate(self.library):
                    for z in self._live_charges(mol, shape):
                        i = z - self.zmin
                        k, k_node, over[s, i], power[s, i], hi[s, i] = kshell_rates(mol, z, self.p, field1)
                        rows[(s, i)] = (k, k_node)
                J = max(r[0].size for r in rows.values())
                K = np.zeros((J, n, m))
                for (s, i), (k, _) in rows.items():
                    K[: k.size, s, i] = k
                out = {"k": K, "k_node": {si: r[1] for si, r in rows.items()}, "over": over, "power": power,
                       "absorbed_hi": hi}
            self._arrays[key] = out
        return self._arrays[key]

    def _escape_file(self, key):
        return None if self.cache_dir is None else self.cache_dir / "escape" / f"{key}.npz"

    def prepare_escape(self, shape, workers=None):
        """``escape_table`` of the C 1s products of every live state under ``shape`` (z + 1 and z + 2, at most the top:
        ``kshell_rates``): from memory, the disk cache (``cache_dir``/escape) or computed (``_run_jobs``)."""
        todo = {}
        for mol in self.library:
            for zp in sorted({min(z + d, max(mol.charges)) for z in self._live_charges(mol, shape) for d in (1, 2)}):
                key = _escape_key(mol, zp, self.p)
                if key in _ESCAPE_TABLES or key in todo:
                    continue
                path = self._escape_file(key)
                if path is not None and path.exists():
                    with np.load(path) as d:
                        _ESCAPE_TABLES[key] = d["P"]
                else:
                    todo[key] = (replace(mol, _cache={}), zp, self.p)    # light copies: no bases travel to the workers

        def keep(job, P):
            key = _escape_key(*job)
            _ESCAPE_TABLES[key] = P
            path = self._escape_file(key)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez_compressed(tmp, P=P)
                os.replace(tmp, path)
        _run_jobs(_build_escape, list(todo.values()), default_workers(workers), keep)

    def _ion_stack(self, shape):
        """{(s, slot): [(dz, k at G0 = 1)]}: the photoionisations landing on each live state (``ionisation_products``), the
        rows of its ("ion", shape) response; empty without ``Params.ionisation_heating``."""
        key = ("ion", shape)
        if key not in self._arrays:
            out = {}
            if self.p.ionisation_heating:
                for s, mol in enumerate(self.library):
                    for z in self._live_charges(mol, shape):
                        rows = ionisation_products(mol, z, self.p, shape)
                        if rows:
                            out[(s, z - self.zmin)] = [(dz, k) for dz, k, _, _ in rows]
            self._arrays[key] = out
        return self._arrays[key]

    # -- cosmic rays ------------------------------------------------------------------------------------------------
    def _cr_file(self, key):
        return None if self.cache_dir is None else self.cache_dir / "cosmic_rays" / f"{key}.npz"

    def prepare_cr(self, workers=None):
        """``cr_passages`` of every state in both shapes of the blend (CR_SHAPES; field-independent): from memory, the disk
        cache (``cache_dir``/cosmic_rays) or computed in parallel."""
        todo = []
        for mol in self.library:
            for z in mol.charges:
                for shape in CR_SHAPES:
                    ck = ("cr", z, shape, self.p)
                    if ck in mol._cache:
                        continue
                    key = _cr_key(mol, z, self.p, shape)
                    f = self._cr_file(key)
                    if f is not None and f.exists():
                        with np.load(f) as d:
                            mol._cache[ck] = _nodes_load(d)[0]
                    else:
                        todo.append((mol, z, ck, f, shape))
        workers = default_workers(workers)

        def keep(t, r):
            mol, _, ck, f, _ = t
            mol._cache[ck] = r
            if f is not None:
                _nodes_save(f, r)
        if workers > 1 and len(todo) > 2:
            from concurrent.futures import ProcessPoolExecutor

            _hybrid_warm([(t[0], t[1]) for t in todo], self.p)
            with ProcessPoolExecutor(max_workers=workers) as ex:     # light copies: no bases travel to the workers
                for t, r in zip(todo, ex.map(_build_cr, [(_light(t[0], self.p), t[1], self.p, t[4]) for t in todo])):
                    keep(t, r)
        else:
            for t in todo:
                keep(t, cr_passages(t[0], t[1], self.p, t[4]))

    def _cr_stack(self, shape):
        """{"k": [J, s, slot] (dz = 1 ... J), "k_node": {(s, slot): [dz, node]} (dz = 0 ... J), "gas_k" [dz, s, slot]
        (``PassageNodes.gas_k``) and STACK_FIELDS [s, slot]}: ``cr_passages`` of every state in the unscaled ``shape``
        ("L" or "H"); None without ``Params.cosmic_rays``."""
        key = ("cr", shape)
        if key not in self._arrays:
            out = None
            if self.p.cosmic_rays:
                self.prepare_cr()
                n, m = len(self.library), len(self.zs)
                K, G = np.zeros((CR_DZ_MAX, n, m)), np.zeros((_gas_dz(self.zs), n, m))
                out, nodes = {name: np.zeros((n, m)) for name in STACK_FIELDS}, {}
                for s, mol in enumerate(self.library):
                    for z in mol.charges:
                        r = mol._cache[("cr", z, shape, self.p)]
                        for name, fld in STACK_FIELDS.items():
                            out[name][s, z - self.zmin] = getattr(r, fld)
                        G[: r.gas_k.size, s, z - self.zmin] = r.gas_k
                        nodes[(s, z - self.zmin)] = r.k_node
                        K[: r.k_node.shape[0] - 1, s, z - self.zmin] = r.k_node[1:].sum(axis=1)
                out |= {"k": K, "gas_k": G, "k_node": nodes}
            self._arrays[key] = out
        return self._arrays[key]

    @_in_cell
    def _cr_rates(self, env):
        """The passages of ``env``'s cosmic rays [s^-1 per molecule], ``_cr_stack``'s keys: the standard spectrum of its
        zeta_cr, a_L L + a_H H (``cosmic_rays.blend_weights``); None without cosmic rays."""
        if getattr(env, "zeta_cr", 0.0) <= 0.0:
            return None
        if not self.p.cosmic_rays:
            raise ValueError("Environment.zeta_cr > 0 needs a Population with Params.cosmic_rays")
        from pycalima.pahchem import cosmic_rays

        key = ("cr_rates", float(env.zeta_cr))
        if key not in self._arrays:
            a = dict(zip(CR_SHAPES, cosmic_rays.blend_weights(env.zeta_cr)))
            st = {sh: self._cr_stack(sh) for sh in CR_SHAPES}
            mix = lambda name: sum(a[sh] * st[sh][name] for sh in CR_SHAPES)          # noqa: E731
            self._arrays[key] = {"k": mix("k"), "gas_k": mix("gas_k"), **{name: mix(name) for name in STACK_FIELDS},
                                 "k_node": {si: sum(a[sh] * st[sh]["k_node"][si] for sh in CR_SHAPES) for si in st["L"]["k_node"]}}
        return self._arrays[key]

    def prepare_hot(self, temperature_k, workers=None, ions=()):
        """``hot_passages`` of every state at ``temperature_k`` (per unit n_e, field-independent), ``hot_ion_passages``
        of each of ``ions`` (names of ``chemistry.IONS``; per unit ion density) and the captures' ``capture_stopping``:
        from memory, the disk cache (``cache_dir``/hot) or computed in parallel."""
        t = round(float(temperature_k), 6)
        # both keyed on Params: the ions' passages read knockout_t0 and the routing (clean-up topic 7, review finding 3:
        # the ions' key lacked it, so populations sharing molecules took each other's knock-outs)
        key = lambda z, ion: ("hot", z, t, self.p) if ion is None else ("hot_ion", z, t, ion, self.p)  # noqa: E731
        todo = []
        for mol in self.library:
            for z in mol.charges:
                for ion in (None, *ions):
                    if key(z, ion) in mol._cache:
                        continue
                    hk = _hot_key(mol, z, self.p, t, ion)
                    path = None if self.cache_dir is None else self.cache_dir / "hot" / f"{hk}.npz"
                    if hk not in _HOT_MEMO and path is not None and path.exists():
                        with np.load(path) as d:
                            nodes, ko = _nodes_load(d)
                            _HOT_MEMO[hk] = nodes if ion is None else (nodes, ko or {})
                    if hk in _HOT_MEMO:
                        mol._cache[key(z, ion)] = _HOT_MEMO[hk]
                    else:
                        todo.append((mol, z, ion, hk, path))
        workers = default_workers(workers)

        def keep(t_, r):
            mol, z, ion, hk, path = t_
            if ion is not None:                          # hot_ion_passages: (*PassageNodes, knock-outs)
                r = (PassageNodes(*r[:-1]), r[-1])
            mol._cache[key(z, ion)] = _HOT_MEMO[hk] = r
            if path is not None:
                _nodes_save(path, *((r,) if ion is None else r))
        if workers > 1 and len(todo) > 2:
            from concurrent.futures import ProcessPoolExecutor

            _hybrid_warm([(m, z) for m, z, *_ in todo], self.p)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                jobs = [(_light(m, self.p), z, self.p, t, ion) for m, z, ion, *_ in todo]
                for t_, r in zip(todo, ex.map(_build_hot, jobs)):
                    keep(t_, r)
        else:
            for t_ in todo:
                keep(t_, _build_hot((t_[0], t_[1], self.p, t, t_[2])))
        self.prepare_stopping(workers)

    @_in_cell
    def _hot_rates(self, env):
        """The thermal electrons' and ions' passages at ``env`` [s^-1 per molecule], ``_cr_stack``'s keys: ``hot_passages``
        at its temperature times n_e plus ``hot_ion_passages`` of each of ``env.ions`` times its density; and
        "knockout_c" [s, slot] (C knock-outs per molecule), "knockout_h" (H knock-outs per H atom) [s^-1]. None without
        ``Params.hot_gas``."""
        if not self.p.hot_gas:
            return None
        t = round(float(env.temperature_k), 6)
        ions = tuple((name, float(n)) for name, n in env.ions if n > 0.0)
        key = ("hot_rates", t, float(env.n_e), ions)
        if key not in self._arrays:
            self.prepare_hot(t, ions=tuple(dict(ions)))
            n, m = len(self.library), len(self.zs)
            K, G = np.zeros((CR_DZ_MAX, n, m)), np.zeros((_gas_dz(self.zs), n, m))
            out, nodes = {name: np.zeros((n, m)) for name in STACK_FIELDS}, {}
            ko_c, ko_h = np.zeros((n, m)), np.zeros((n, m))
            for s, mol in enumerate(self.library):
                for z in mol.charges:
                    r = mol._cache[("hot", z, t, self.p)]
                    k_node = env.n_e * r.k_node
                    G[: r.gas_k.size, s, z - self.zmin] += env.n_e * r.gas_k
                    v = {name: env.n_e * getattr(r, fld) for name, fld in STACK_FIELDS.items()}
                    i = z - self.zmin
                    for name, dens in ions:
                        ri, ko = mol._cache[("hot_ion", z, t, name, self.p)]
                        k_node = k_node + dens * ri.k_node
                        G[: ri.gas_k.size, s, z - self.zmin] += dens * ri.gas_k
                        v = {nm: v[nm] + dens * getattr(ri, fld) for nm, fld in STACK_FIELDS.items()}
                        ko_c[s, i] += dens * ko.get("C", 0.0)
                        ko_h[s, i] += (dens * ko.get("H", 0.0) / mol.nh) if mol.nh else 0.0
                    nodes[(s, i)] = k_node
                    for nm in STACK_FIELDS:
                        out[nm][s, i] = v[nm]
                    K[: k_node.shape[0] - 1, s, i] = k_node[1:].sum(axis=1)
            self._arrays[key] = {"k": K, "gas_k": G, "k_node": nodes, **out, "knockout_c": ko_c, "knockout_h": ko_h}
        return self._arrays[key]

    @_in_cell
    def _passages(self, env):
        """The passages of every source at ``env`` (cosmic rays, ``_cr_rates``; thermal electrons and ions,
        ``_hot_rates``), summed; None when there are none. The sum drops ``_hot_rates``' "knockout_c" and "knockout_h":
        harmless, since their consumers (``destruction_rates``, the H chain) read ``_hot_rates`` directly (clean-up
        topic 7, B4; code scan c13)."""
        srcs = [r for r in (self._cr_rates(env), self._hot_rates(env)) if r is not None]
        if not srcs:
            return None
        if len(srcs) == 1:
            return srcs[0]
        a, b = srcs
        return {"k": a["k"] + b["k"], "gas_k": a["gas_k"] + b["gas_k"], **{nm: a[nm] + b[nm] for nm in STACK_FIELDS},
                "k_node": {si: a["k_node"][si] + b["k_node"][si] for si in a["k_node"]}}

    @_in_cell
    def hot_beyond(self, env):
        """Thermal electrons' and ions' passages per molecule [s^-1] beyond the heat nodes or CR_DZ_MAX charges
        (``cr_beyond``)."""
        hot = self._hot_rates(env)
        if hot is None:
            return np.zeros(len(self.library))
        return (self.charge_matrix(env) * hot["beyond"]).sum(axis=1)

    @_in_cell
    def cr_beyond(self, env):
        """Cosmic-ray passages per molecule [s^-1] that destroy it (``cr_passages``): those that leave more than
        HEAT_NODES_EV's top or more than CR_DZ_MAX charges, and the products ``Params.passage_multifragmentation`` routes
        there under an opt-in routing (none under the default "grid_top", an underestimate above ~50 eV; under study,
        U49; clean-up topic 7, H2). Not followed (their
        charge steps and heat are not in the chain)."""
        cr = self._cr_rates(env)
        if cr is None:
            return np.zeros(len(self.library))
        return (self.charge_matrix(env) * cr["beyond"]).sum(axis=1)

    @_in_cell
    def _beyond_carbon(self, env):
        """Carbon per molecule [C s^-1] that the passages in ``cr_beyond`` + ``hot_beyond`` remove: N_C for those beyond
        the grid (an upper bound, D3), ``passage_destruction``'s C (min(N_C, C_FC(E*)) under "fragmentation_chain") for
        the products ``Params.passage_multifragmentation`` routes there from inside it (clean-up topic 7, the D3 book); for the charge-beyond passages of an emission-limited
        molecule (``_routed``), one C+ per charge past the top from the bare share, as "Cp_atoms" (review 7-H, finding
        3; ``PassageNodes.past``), and none from the H-bearing share, whose steps past the top emit protons."""
        f = self.charge_matrix(env)
        srcs = [r for r in (self._cr_rates(env), self._hot_rates(env)) if r is not None]
        out = sum(((f * r["beyond_c"]).sum(axis=1) for r in srcs), np.zeros(len(self.library)))
        if any(r["past"].any() for r in srcs):
            out = out + self._bare_share(env) * sum((self._charge_deh(env) * r["past"]).sum(axis=1) for r in srcs)
        return out

    # -- deposits the bases do not hold (captures, photoionisation products, the C 1s Auger excitation) ----------------
    def _response_file(self, key):
        return None if self.cache_dir is None else self.cache_dir / "responses" / f"{key}.npz"

    def _response(self, mol, z, which):
        """(ladder, ``deposit_response``) of set ``which`` (RESPONSE_SETS) of state z: from memory, the disk cache
        (``cache_dir``/responses) or computed."""
        k = (id(mol), z, which)
        if k not in self._resp:
            inp = _response_inputs(mol, z, self.de_cm, self.e_max_cm, self.p, which)
            key = _response_key(inp)
            path = self._response_file(key)
            if key in _RESPONSE_MEMO:
                r = _RESPONSE_MEMO[key]
                if path is not None and not path.exists():   # another population's memo: store it here too (topic 9, L1)
                    self._save_response(path, r)
            elif path is not None and path.exists():
                r = self._load_response(path, len(inp[0]), _response_rows(inp))
            else:
                r = _build_response(inp)
                self._save_response(path, r)
            _RESPONSE_MEMO[key] = r
            self._resp[k] = (inp[0], r)
            self._resp_keys[k] = key
        return self._resp[k]

    @staticmethod
    def _load_response(path, n_members, n_rows):
        """The ``DepositResponse`` stored by ``_save_response``."""
        with np.load(path) as d:
            r = DepositResponse([[(d[f"e_{i}_{m}"], float(d["ph"][i, m]), float(d["ph2"][i, m]), float(d["pc"][i, m]),
                                   float(d["php"][i, m])) for m in range(n_members)] for i in range(n_rows)])
            prods = {}
            for name in d.files:
                if name.startswith("p_"):
                    i, m, j = (int(v) for v in name[2:].split("_"))
                    prods.setdefault((i, m), {})[j] = d[name]
            r.budget = [[{"rf": float(d["rf"][i, m]), "sink": float(d["sink"][i, m]), "bound": float(d["bound"][i, m]),
                          "dropped": float(d["dropped"][i, m]), "floor": float(d["floor"][i, m]),
                          "products": dict(sorted(prods.get((i, m), {}).items()))}
                         for m in range(n_members)] for i in range(n_rows)]
        return r

    @staticmethod
    def _save_response(path, r):
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        book = {k: np.array([[b[k] for b in row] for row in r.budget]) for k in ("rf", "sink", "bound", "dropped", "floor")}
        np.savez(tmp, ph=np.array([[x[1] for x in row] for row in r]), ph2=np.array([[x[2] for x in row] for row in r]),
                 pc=np.array([[x[3] for x in row] for row in r]), php=np.array([[x[4] for x in row] for row in r]),
                 **{f"e_{i}_{m}": x[0] for i, row in enumerate(r) for m, x in enumerate(row)}, **book,
                 **{f"p_{i}_{m}_{j}": v for i, row in enumerate(r.budget) for m, b in enumerate(row)
                    for j, v in b["products"].items()})
        os.replace(tmp, path)

    def _response_sets(self, s, z, shape):
        """The response sets state z of molecule s needs under ``shape``: "rec"; "aug" where ``_kshell_on``; ("ion", shape)
        where photoionisations land on it (``_ion_stack``)."""
        sets = list(RESPONSE_SETS if self._kshell_on(shape) else ("rec",)) + (
            ["heat"] if isinstance(shape, _PassageShape) else [])
        return sets + ([("ion", shape)] if (s, z - self.zmin) in self._ion_stack(shape) else [])

    def prepare_responses(self, shape, workers=None):
        """``_response`` of every live state under ``shape`` (``_response_sets``), the missing ones computed in parallel."""
        self._responses([(s, z, which) for s, mol in enumerate(self.library) for z in self._live_charges(mol, shape)
                         for which in self._response_sets(s, z, shape)], workers)

    def _responses(self, sets, workers=None):
        """``_response`` of each (s, z, which) of ``sets``: those in neither memory nor the disk cache computed together
        (``_run_jobs``, ``default_workers``), so that the flows' consumers never build them one by one."""
        todo, seen = [], set()
        for s, z, which in sets:
            mol = self.library[s]
            if (id(mol), z, which) in self._resp:
                continue
            inp = _response_inputs(mol, z, self.de_cm, self.e_max_cm, self.p, which)
            key = _response_key(inp)
            path = self._response_file(key)
            if key not in _RESPONSE_MEMO and key not in seen and (path is None or not path.exists()):
                seen.add(key)
                todo.append(inp)

        def keep(inp, r):
            key = _response_key(inp)
            self._save_response(self._response_file(key), r)
            _RESPONSE_MEMO[key] = r
        _run_jobs(_build_response, todo, default_workers(workers), keep)
        for s, z, which in sets:
            self._response(self.library[s], z, which)

    @_in_cell
    def _deposit_flows(self, env, f=None):
        """[(s, z, which, index, rate, baked)] of the deposits the bases do not hold, per molecule [s^-1] (charge fractions
        ``f``, by default ``charge_matrix``'s): captures into z
        (``recombination_heating``; "rec"), at f(z+1) alpha(z+1) n_e, with the rate the bases emit them at
        (f(z) G0 k_up(z)) to be replaced; the photoionisations landing on z (``ionisation_heating``; ("ion", shape), row
        ``index`` of ``_ion_stack``), at f(z - dz) G0 k; the C 1s products z + j ("aug", heat node ``index``), at
        f(z) G0 k_node; the passages' products ("heat", ``_passages``) and the ions' charge transfer onto cations
        ("heat", ``_ion_heat``)."""
        f = self.charge_matrix(env) if f is None else f
        flows = []
        for s, plain, passages in self._flow_terms(env):
            for z, which, idx, i, a, b, keep, ib, ba, bb in plain:
                r = f[s, i] * a * b
                if keep or r > 0.0:
                    flows.append((s, z, which, idx, r, 0.0 if ib is None else f[s, ib] * ba * bb))
            for zp, parents in passages:                  # the passages' products, summed over their parents per node
                r = 0.0
                for i, k in parents:
                    r = r + f[s, i] * k
                for node in np.nonzero(r > 0.0)[0]:
                    if HEAT_NODES_EV[node] > 0.0:          # E* = 0 heats nothing (its charge step is in the chain)
                        flows.append((s, zp, "heat", int(node), float(r[node]), 0.0))
        return flows

    @_in_cell
    def _flow_terms(self, env):
        """[(s, plain, passages)]: ``_deposit_flows`` at ``env`` as coefficients of the charge fractions, the part that
        does not change while ``charge_matrix`` iterates. ``plain``: (z, which, index, slot, a, b, keep, baked slot, ba,
        bb), a flow of rate f[s, slot] a b and baked f[s, baked slot] ba bb (none: 0), kept at rate 0 only if ``keep``;
        ``passages``: (z', [(slot, k_node[node])]), the passages' products summed over their parents. The last FLOW_MEMO
        environments are kept."""
        if env in self._terms:
            return self._terms[env]
        shape = self._shape(env)
        cap = self._capture_rates(env.temperature_k) * env.n_e
        ke = np.minimum(self._capture_energy(env.temperature_k), REC_KE_NODES_EV[-1])
        k_up = self._stack(shape)
        ks = self._kshell_stack(shape)
        ion = self._ion_stack(shape)
        cr = self._passages(env)
        ion_heat = self._ion_heat(env)
        out = []
        for s, mol in enumerate(self.library):
            live = set(self._live_charges(mol, shape))
            plain = []
            for z in live:
                i = z - self.zmin
                if z + 1 in live:                           # out of the top: an overflow (chain_overflow)
                    for node, k in ion_heat.get((s, i), ()):
                        plain.append((z + 1, "heat", node, i, k, 1.0, True, None, 0.0, 0.0))
                if self.p.recombination_heating and z < max(mol.charges) and z + 1 in live:
                    # the capture deposits IP + the electron's kinetic energy, at the two nodes about it; the bases emit
                    # the IP alone, which is replaced once (node 0)
                    e = float(ke[s, i + 1])
                    j = min(int(np.searchsorted(REC_KE_NODES_EV, e, side="right")) - 1, REC_KE_NODES_EV.size - 2)
                    u = (e - REC_KE_NODES_EV[j]) / (REC_KE_NODES_EV[j + 1] - REC_KE_NODES_EV[j])
                    c = cap[s, i + 1]
                    base = (i, env.g0, k_up[s, i])
                    if j == 0:
                        plain.append((z, "rec", 0, i + 1, c, 1.0 - u, True, *base))
                    else:
                        plain += [(z, "rec", 0, i + 1, 0.0, 0.0, True, *base), (z, "rec", j, i + 1, c, 1.0 - u, False, None, 0.0, 0.0)]
                    plain.append((z, "rec", j + 1, i + 1, c, u, False, None, 0.0, 0.0))
                for r, (dz, k) in enumerate(ion.get((s, i), ())):
                    plain.append((z, ("ion", shape), r, i - dz, env.g0, k, True, None, 0.0, 0.0))
                if ks is not None and (s, i) in ks["k_node"]:
                    k_node = ks["k_node"][(s, i)]
                    for j in range(1, k_node.shape[0] + 1):
                        if z + j not in live:
                            continue                             # past the cold limit: an explosion (chain_overflow)
                        for node in np.nonzero(k_node[j - 1] > 0.0)[0]:
                            plain.append((z + j, "aug", int(node), i, env.g0, k_node[j - 1, node], True, None, 0.0, 0.0))
            passages = {}
            if cr is not None:
                for z in live:
                    k_node = cr["k_node"][(s, z - self.zmin)]
                    for dz in range(k_node.shape[0]):
                        if z + dz in live:                # past the cold limit: an explosion (chain_overflow)
                            passages.setdefault(z + dz, []).append((z - self.zmin, k_node[dz]))
            out.append((s, plain, list(passages.items())))
        if len(self._terms) >= FLOW_MEMO:
            del self._terms[next(iter(self._terms))]
        self._terms[env] = out
        return out

    @_in_cell
    def _deposit_losses(self, env, f=None, by_state=False):
        """(dlh, dlh2, dlc, dlhp)[s, k]: the H, H2, C2H2 loss and proton-emission rates [s^-1 per molecule, as the
        charge-averaged chain takes them] of ``_deposit_flows`` (charge fractions ``f``): dissociative recombination
        (``Params.recombination_dissociation``), the photoionisation, C 1s and cosmic-ray products' heat; the loss tables
        hold the photon deposits only (thermal ions' H knock-outs, per H atom, are the chain's own term:
        ``_chain_distributions``). ``by_state``: [s, slot, k], per product state."""
        f = self.charge_matrix(env) if f is None else f
        dst, src, P = self._loss_kernel(env)
        x = f.ravel()[src]
        size = len(self.library) * len(self.zs) * N_EMITTING
        # float: without any flow (a molecule with one charge state) bincount of the empty weights returns integers
        out = np.array([np.bincount(dst, weights=P[:, c] * x, minlength=size) for c in range(4)], dtype=float)
        out = out.reshape(4, len(self.library), len(self.zs), N_EMITTING)
        return tuple(out) if by_state else tuple(out.sum(axis=2))

    @_in_cell
    def _loss_kernel(self, env, seq=False):
        """(dst, src, P[entry, 4]): ``_deposit_losses`` as the linear map of the charge fractions it is,
        out[c].ravel()[dst] += P[:, c] f.ravel()[src] (dst over [s, slot, member], src over [s, slot]), from
        ``_flow_terms``: the flows' responses summed once per environment rather than once per iteration of
        ``charge_matrix`` (the same sums to round-off). The last FLOW_MEMO environments are kept. ``seq``: P[entry, 2,
        SEQ_SLOTS], the sequential events of the same flows (``_response_seq``, ``_deposit_jumps``)."""
        memo = self._kernels_seq if seq else self._kernels
        if env in memo:
            return memo[env]
        m = len(self.zs)
        terms = self._flow_terms(env)
        use = lambda which: which != "rec" or self.p.recombination_dissociation      # noqa: E731
        sets = dict.fromkeys([(s, z, w) for s, plain, _ in terms for z, w, *_ in plain if use(w)]
                             + [(s, zp, "heat") for s, _, passages in terms for zp, _ in passages])
        self._responses(sets)
        if seq:
            self._responses_seq(sets)
        rows = {}                                   # (s, z, which) -> [members, 4] per index
        dst, src, P = [], [], []

        def add(s, z, which, idx, i, c):
            if (s, z, which) not in rows:
                rows[(s, z, which)] = (self._response_seq(self.library[s], z, which) if seq else
                                       [np.array([p for _, *p in members], dtype=float).reshape(-1, 4)
                                        for members in self._response(self.library[s], z, which)[1]])
            R = rows[(s, z, which)][idx]
            dst.append((s * m + z - self.zmin) * N_EMITTING + np.arange(R.shape[0]))
            src.append(np.full(R.shape[0], s * m + i))
            P.append(c * R)
        for s, plain, passages in terms:
            for z, which, idx, i, a, b, *_ in plain:
                if use(which) and a * b != 0.0:
                    add(s, z, which, idx, i, a * b)
            for zp, parents in passages:
                for i, k in parents:
                    for node in np.nonzero((k > 0.0) & (HEAT_NODES_EV > 0.0))[0]:
                        add(s, zp, "heat", int(node), i, float(k[node]))
        cat = lambda v, shape: np.concatenate(v) if v else np.zeros(shape)           # noqa: E731
        kernel = (cat(dst, 0).astype(np.int64), cat(src, 0).astype(np.int64), cat(P, (0, 2, SEQ_SLOTS) if seq else (0, 4)))
        if len(memo) >= FLOW_MEMO:
            del memo[next(iter(memo))]
        memo[env] = kernel
        return kernel

    def _seq_response_inputs(self, mol, z, which):
        """``_response_inputs`` under "sequential" (they end in the (n_solo, loss_ker) tail ``deposit_response_seq``
        reads); raises otherwise."""
        inp = _response_inputs(mol, z, self.de_cm, self.e_max_cm, self.p, which)
        if len(inp) != 11:
            raise ValueError(f"{mol.name}: sequential responses need Params.loss_products = 'sequential'")
        return inp

    def _response_seq_file(self, key):
        return None if self.cache_dir is None else self.cache_dir / "responses_seq" / f"{key}.npy"

    def _response_seq(self, mol, z, which):
        """R[row, member, c, o] of ``deposit_response_seq`` for set ``which`` of state z (``_response_inputs``): from
        memory, the disk cache (``cache_dir``/responses_seq) or computed (``_responses_seq`` builds the missing ones of a
        batch in parallel; review2 §8: until then every one was built here, serially, in memory only)."""
        k = (id(mol), z, which)
        if k not in self._resp_seq:
            inp = self._seq_response_inputs(mol, z, which)
            key = _response_seq_key(inp)
            path = self._response_seq_file(key)
            if key in _RESPONSE_SEQ_MEMO:
                R = _RESPONSE_SEQ_MEMO[key]
                if path is not None and not path.exists():   # as ``_response`` (topic 9, L1)
                    self._save_response_seq(path, R)
            elif path is not None and path.exists():
                R = np.load(path)
            else:
                R = _build_response_seq(inp)
                self._save_response_seq(path, R)
            _RESPONSE_SEQ_MEMO[key] = R
            self._resp_seq[k] = R
        return self._resp_seq[k]

    @staticmethod
    def _save_response_seq(path, R):
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, R)
        os.replace(tmp, path)

    def _responses_seq(self, sets, workers=None):
        """``_response_seq`` of each (s, z, which) of ``sets``, those in neither memory nor the disk cache computed
        together (``_run_jobs``), as ``_responses``."""
        todo, seen = [], set()
        for s, z, which in sets:
            mol = self.library[s]
            if (id(mol), z, which) in self._resp_seq:
                continue
            inp = self._seq_response_inputs(mol, z, which)
            key = _response_seq_key(inp)
            path = self._response_seq_file(key)
            if key not in _RESPONSE_SEQ_MEMO and key not in seen and (path is None or not path.exists()):
                seen.add(key)
                todo.append(inp)

        def keep(inp, R):
            key = _response_seq_key(inp)
            self._save_response_seq(self._response_seq_file(key), R)
            _RESPONSE_SEQ_MEMO[key] = R
        _run_jobs(_build_response_seq, todo, default_workers(workers), keep)
        for s, z, which in sets:
            self._response_seq(self.library[s], z, which)

    @_in_cell
    def _deposit_jumps(self, env, f):
        """(jh, jh2)[s, k, o]: the sequential loss events of ``_deposit_flows`` at charge fractions ``f`` per molecule
        [s^-1], by outcome (``seq_slot``) and first step (H, H2), summed over the product states' charge as
        ``_deposit_losses``."""
        dst, src, P = self._loss_kernel(env, seq=True)
        x = f.ravel()[src]
        size = len(self.library) * len(self.zs) * N_EMITTING
        out = np.zeros((2, size, SEQ_SLOTS))
        for c in range(2):
            np.add.at(out[c], dst, P[:, c] * x[:, None])
        out = out.reshape(2, len(self.library), len(self.zs), N_EMITTING, SEQ_SLOTS).sum(axis=2)
        return out[0], out[1]

    @_in_cell
    def _differing_flows(self, env, f=None):
        """``_deposit_flows`` (at charge fractions ``f``, by default ``charge_matrix``'s) that differ from what the bases
        emit by more than round-off (none in a plain chain: its captures run at k_up), their responses prepared
        (``_responses``)."""
        flows = [fl for fl in self._deposit_flows(env, f)
                 if abs(fl[4] - fl[5]) > ROUND_OFF * max(abs(fl[4]), abs(fl[5]))]
        self._responses(dict.fromkeys((s, z, which) for s, z, which, *_ in flows))
        return flows

    @_in_cell
    def _flow_parts(self, env):
        """[(members, flows)]: ``_differing_flows`` and the hydrogenation members (a slice of k) they emit for, as
        ``emission_weights`` weights the bases: N_H0 on ``charge_matrix``'s fractions and N_H0-1 ... on ``_charge_deh``'s
        where two charge solves exist (clean-up topic 5a, review R1: before, every member took charge_matrix's), else
        every member on the one."""
        if not self._two_solves(env):
            return [(slice(None), self._differing_flows(env))]
        return [(slice(0, 1), self._differing_flows(env)),
                (slice(1, None), self._differing_flows(env, self._charge_deh(env)))]

    @_in_cell
    def _deposit_bands(self, env, h):
        """dF[s, band]: the IR band power of ``_deposit_flows`` per molecule, weighted by the hydrogenation shares
        ``h``[s, k], less the captures the bases already emit; each member's flows on its own charge fractions
        (``_flow_parts``)."""
        shape = self._shape(env)
        key = ("deposit_bands", shape, tuple(self.windows.items()), self.local, self.band_convention)
        RB = self._arrays.setdefault(key, {})       # (s, z, which) -> band powers [index, k, band] per deposit
        dF = np.zeros((len(self.library), len(self.bands)))
        for part, flows in self._flow_parts(env):
            for s, z, which, idx, rate, baked in flows:
                if (s, z, which) not in RB:
                    mol = self.library[s]
                    ladder, resp = self._response(mol, z, which)
                    RB[(s, z, which)] = [np.array([sum(e_ @ self._window_matrix(mol, z, shape, f_)
                                                       for f_, e_ in _response_modes(ladder, resp, i, k))
                                                   for k in range(len(members[:N_EMITTING]))])
                                         for i, members in enumerate(resp)]
                b = RB[(s, z, which)][idx]
                dF[s] += (rate - baked) * (h[s, : b.shape[0]][part] @ b[part])
        return dF

    def _deposit_shares(self, env):
        """h[s, k]: the hydrogenation shares the deposits emit with, ``emission_weights`` summed over charge; with
        ``Params.superh_emission`` "ch_split" the super-hydrogenated states folded into N_H0 again, as the joint deposits
        emit them (``joint_deposit_powers``: as the parent; clean-up topic 8, I1 and K1)."""
        h = self.emission_weights(env).sum(axis=1)
        if self.p.superh_emission == "ch_split":
            D = self.deep_weights(env)
            for s, mol in enumerate(self.library):
                h[s, 0] += sum(D[s][:, j].sum() for j, n in enumerate(self._extra_nh(mol)) if n > mol.nh)
        return h

    def _extra_nh(self, mol):
        """The N_H of ``_extra_members``' states of ``mol``, in its order (``deep_weights``' columns)."""
        K = int(self.p.superh_levels) if self.p.superh_emission == "ch_split" else 0
        return (list(range(mol.nh - N_EMITTING, -1, -1)) if self._deep_on() else []) + [mol.nh + j for j in range(1, K + 1)]

    def _deposit_bands_any(self, env, W):
        """The deposits' band powers: the joint chain's own with ``Params.hydrogen_chain = "joint"`` (clean-up topic 8, K1;
        ``joint_deposit_bands``), else ``_deposit_bands`` on the hydrogenation shares of ``W``."""
        return self.joint_deposit_bands(env) if self._joint_on() else self._deposit_bands(env, W.sum(axis=1))

    @_in_cell
    def joint_deposit_bands(self, env):
        """dF[s, band] of the joint chain's deposits (``joint_deposit_powers``' flows and rates, each emitting member's
        modes through the band convention), summed over the joint distribution (clean-up topic 8, K1)."""
        shape = self._shape(env)

        def measure(mol, z, f_, e_, d):
            return e_ @ self._window_matrix(mol, z, shape, f_, d)
        return np.array(self._joint_deposit_tensor(env, measure, len(self.bands), contract=True)).reshape(
            len(self.library), len(self.bands))

    @_in_cell
    def joint_deposit_spectra(self, env, nu_cm, fwhm_cm=None, shift_cm=None, band_shape=None):
        """dP[s, i]: the IR spectrum of the joint chain's deposits per molecule, as ``joint_deposit_bands`` with the line
        profiles of ``_line_spectrum`` or ``band_shape`` (clean-up topic 8, K1)."""
        from pycalima.pahchem import spectral_fit

        nu = np.asarray(nu_cm, dtype=float)
        shape = self._shape(env)

        def measure(mol, z, f_, e_, d):
            if band_shape is not None:
                return spectral_fit.shaped_spectrum(f_, e_, nu, band_shape)
            return self._line_spectrum(mol, z, shape, f_, e_, nu, fwhm_cm, shift_cm, d)
        return np.array(self._joint_deposit_tensor(env, measure, nu.size, contract=True)).reshape(len(self.library), nu.size)

    @_in_cell
    def deposit_modes(self, env):
        """{s: [(freqs [cm^-1], IR power per mode [cm^-1 s^-1 per molecule])]}: the modes of ``_deposit_flows``, weighted by
        the hydrogenation shares and less the captures the bases emit, as ``deposit_spectra`` takes them (its spectrum is
        these modes under its line profiles); what ``spectral_fit.molecule_table`` packs with the bases' modes."""
        h = self.emission_weights(env).sum(axis=1)
        out = {}
        for part, flows in self._flow_parts(env):
            for s, z, which, idx, rate, baked in flows:
                w = rate - baked
                ladder, resp = self._response(self.library[s], z, which)
                members = list(enumerate(resp[idx][:N_EMITTING]))[part]
                for k, _ in members:
                    if h[s, k] > 0.0:
                        out.setdefault(s, []).extend((f_, w * h[s, k] * e_) for f_, e_ in _response_modes(ladder, resp, idx, k))
        return out

    @_in_cell
    def deposit_spectra(self, env, nu_cm, fwhm_cm=None, shift_cm=None, band_shape=None, charges=None):
        """dP[s, i]: the IR spectrum of ``_deposit_flows`` per molecule [cm^-1 s^-1 per cm^-1], weighted by the hydrogenation
        shares and less the captures the bases emit, as ``_deposit_bands``: with the line profiles of ``_line_spectrum``,
        or ``band_shape`` (``spectral_fit.BandShape``, the fitted spectra's). Rows are built only for the flows that differ
        from what the bases hold by more than round-off (none in a plain chain: its captures run at k_up). ``charges``:
        only the flows landing on these charges, the states that emit them (default all; ``deposit_powers``)."""

        nu = np.asarray(nu_cm, dtype=float)
        shape = self._shape(env)
        conv = self.band_convention if fwhm_cm is None and shift_cm is None and band_shape is None else None
        key = ("deposit_spectra", shape, hashlib.sha1(nu.tobytes()).hexdigest(), fwhm_cm, shift_cm, conv, band_shape)
        rows = self._arrays.setdefault(key, {})
        h = self.emission_weights(env).sum(axis=1)
        dP = np.zeros((len(self.library), nu.size))
        parts = self._flow_parts(env)
        # the missing rows first, from the disk (under the response and shares keys) or built in a pool (clean-up topic
        # 9, D1; ``_stored_rows``)
        todo, seen = [], set()
        for _, flows in parts:
            for s, z, which, idx, _, _ in flows:
                tag = (s, z, which, idx)
                if (charges is not None and z not in charges) or tag in rows or tag in seen:
                    continue
                seen.add(tag)
                mol = self.library[s]
                ladder, resp = self._response(mol, z, which)
                w_ = self._row_shares(mol, z, shape, fwhm_cm, shift_cm, band_shape)
                job = ([[(f_, e_, w_) for f_, e_ in _response_modes(ladder, resp, idx, k)]
                        for k in range(len(resp[idx][:N_EMITTING]))], nu, self.band_convention, mol.nc, z, fwhm_cm,
                       shift_cm, band_shape)
                f = None if self.cache_dir is None else self._spectra_file(
                    "deposit", self._row_keys(mol, z, shape, [0.0], fwhm_cm, shift_cm, band_shape)
                    + (self._resp_keys[(id(mol), z, which)], int(idx)), nu, fwhm_cm, shift_cm, band_shape)
                todo.append((tag, f, job))
        rows.update(self._stored_rows(todo))
        for part, flows in parts:
            for s, z, which, idx, rate, baked in flows:
                if charges is not None and z not in charges:
                    continue
                w = rate - baked
                R = rows[(s, z, which, idx)]
                dP[s] += w * (h[s, : R.shape[0]][part] @ R[part])
        return dP

    @_in_cell
    def deposit_powers(self, env):
        """dE[s, slot]: the total IR power of ``_deposit_flows`` per molecule [cm^-1 s^-1], by the charge slot that emits it
        (the flow's product state), weighted by the hydrogenation shares and less the captures the bases emit: the
        deposits' counterpart of ``state_powers`` (at G0 = 1, times the emission weights and G0), and what
        ``deposit_spectra`` integrates to over all frequencies."""
        h = self.emission_weights(env).sum(axis=1)
        dE = np.zeros((len(self.library), len(self.zs)))
        for part, flows in self._flow_parts(env):
            for s, z, which, idx, rate, baked in flows:
                ladder, resp = self._response(self.library[s], z, which)
                e = np.array([sum(float(np.sum(e_)) for _, e_ in _response_modes(ladder, resp, idx, k))
                              for k in range(len(resp[idx][:N_EMITTING]))])
                dE[s, z - self.zmin] += (rate - baked) * (h[s, : e.size][part] @ e[part])
        return dE

    @_in_cell
    def _jump_rates(self, env, up):
        """[k1, ..., kJ] [s^-1] at ``env``: ``up`` (single steps at env: photo, and ions where given) less the C 1s
        absorption and the double ionisations it counts, with those as their +1 ... +J steps (``_kshell_stack``,
        ``_double_stack``); None when there are none, the plain chain."""
        shape = self._shape(env)
        ks, k2v = self._kshell_stack(shape), self._double_stack(shape)
        cr = self._passages(env)
        if ks is None and not k2v.any() and cr is None:
            return None
        jk = ks["k"] if ks is not None else np.zeros((2,) + up.shape)
        over = ks["over"] if ks is not None else 0.0
        single = up - env.g0 * (over + k2v)          # >= 0: sigma - sigma_K >= 0 and P2 <= DOUBLE_MAX
        bad = single < -ROUND_OFF * np.abs(up)
        if np.any(bad):
            raise ValueError(f"valence single ionisation < 0 beyond round-off ({single[bad].min():.3e} s^-1)")
        steps = [np.maximum(single, 0.0) + env.g0 * jk[0]]                  # the round-off below 0 only
        steps += [env.g0 * jk[j] for j in range(1, jk.shape[0])]
        steps[1] = steps[1] + env.g0 * k2v
        if cr is not None:                                # +1 ... +CR_DZ_MAX steps of the passages
            steps += [np.zeros_like(up) for _ in range(cr["k"].shape[0] - len(steps))]
            for j in range(cr["k"].shape[0]):
                steps[j] = steps[j] + cr["k"][j]
        return steps

    def _member_modes(self, b):
        """[[(freqs, IR power per mode at G0 = 1)] per member k]: ``_state_modes`` with, under sequential products, each
        member's products' modes after its own (``_product_modes``; clean-up topic 8, E1); empty lists past the ladder."""
        return [([(f_, e_)] if f_.size else []) + (self._product_modes(b, k) if f_.size else [])
                for k, (f_, e_) in enumerate(self._state_modes(b))]

    def _state_modes(self, b):
        """[(freqs, IR power per mode at G0 = 1)] of N_H0 ... N_H0-3 of basis ``b``; empty past the ladder."""
        out = [(b.freqs_cm, b.emitted)] + list(zip(b.ladder_freqs, b.ladder_emitted))
        return out + [(np.zeros(0), np.zeros(0))] * (N_EMITTING - len(out))

    def _product_modes(self, b, k):
        """[(freqs, IR power per mode at G0 = 1)] of the products of member k of basis ``b`` (sequential products,
        ``StateBasis.product_emitted``; clean-up topic 8, E1): booked on member k's weight with the products' modes."""
        if k >= len(b.product_emitted):
            return []
        return [(self._member_freqs(b, i), e) for i, e in b.product_emitted[k]]

    def _member_freqs(self, b, i):
        """The modes of hydrogenation member i (N_H0 - i) of basis ``b``: its own and the ladder's for i < 4, past them
        those of the member two below of the same parity (``SeqCascade.spec``)."""
        own = (b.freqs_cm,) + tuple(b.ladder_freqs)
        L = len(own)
        j = i if i < L else i - 2 * ((i - L) // 2 + 1)
        return own[j]

    def _hydrogenation_bands(self, shape):
        """B[s, slot, k, band]: band power of N_H0 - k at G0 = 1, k < ``N_EMITTING``; 0 where absent."""
        key = ("hbands", shape, tuple(self.windows.items()), self.local, self.band_convention)
        if key not in self._arrays:
            self.prepare(shape)
            if self.band_convention.kind == "tdep":
                self.prepare_temperature_shares(shape)
            B = np.zeros((len(self.library), len(self.zs), N_EMITTING, len(self.bands)))
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    ds = self._member_shifts(mol, z)
                    for k, modes in enumerate(self._member_modes(self.basis(mol, z, shape))):
                        if modes:
                            B[s, z - self.zmin, k] = sum(e_ @ self._window_matrix(mol, z, shape, f_, ds[k])
                                                         for f_, e_ in modes)
            self._arrays[key] = B
        return self._arrays[key]

    def state_powers(self, shape):
        """E[s, slot, k]: total IR power of N_H0 - k at G0 = 1 [cm^-1 s^-1] (photon and recombination heating)."""
        key = ("hpower", shape)
        if key not in self._arrays:
            self.prepare(shape)
            E = np.zeros((len(self.library), len(self.zs), N_EMITTING))
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    for k, modes in enumerate(self._member_modes(self.basis(mol, z, shape))):
                        E[s, z - self.zmin, k] = sum(float(np.sum(e_)) for _, e_ in modes)
            self._arrays[key] = E
        return self._arrays[key]

    def joint_state_powers(self, shape):
        """[E_s[slot, N_H] per molecule]: total photon-driven IR power at G0 = 1 [cm^-1 s^-1] for every state (Z, N_H)
        of the joint chain, covering the intact/dehydrogenated ladder (``state_powers``), super-hydrogenated states at
        shifted thresholds (``_superh_shifts`` / ``_superh_modes``; UNRESOLVED C20), and deep/ch_split states
        (``_deep_states`` IR column only, never RF; UNRESOLVED U54)."""
        key = ("joint_hpower", shape, self._deep_on(), self.p.superh_emission)
        if key not in self._arrays:
            base = self.state_powers(shape)
            out = []
            for s, mol in enumerate(self.library):
                nh0 = mol.nh
                nn = nh0 + self.p.superh_levels + 1
                E = np.zeros((len(self.zs), nn))
                if not self.dehydrogenated_emission:
                    E[:, :] = base[s, :, 0:1]
                else:
                    kmax = min(N_EMITTING, nh0 + 1)
                    for k in range(kmax):
                        E[:, nh0 - k] = base[s, :, k]
                    if self.p.superh_levels > 0:
                        E[:, nh0 + 1:] = base[s, :, 0:1]
                    for z in self._live_charges(mol, shape):
                        slot = z - self.zmin
                        for j, d in enumerate(self._superh_shifts(mol, z), start=1):
                            if d and nh0 + j < nn:
                                E[slot, nh0 + j] = sum(float(np.sum(e_)) for _, e_ in self._superh_modes(mol, z, shape, d))
                out.append(E)
            if self._deep_on() or self.p.superh_emission == "ch_split":
                for s, z, members, results in self._deep_states(shape):
                    slot = z - self.zmin
                    E = out[s]
                    for (_, _, nh), (e_ir, _rf) in zip(members, results):
                        if 0 <= nh < E.shape[1]:
                            E[slot, nh] = float(np.sum(e_ir))
            self._arrays[key] = out
        return self._arrays[key]

    def _ladders(self, shape):
        """H, H2, C2H2-loss and proton-emission tables of the ladders N_H0 ... N_H0-3, each (s, slot, 4, K_H_G0_GRID); 0 where
        absent."""
        key = ("ladders", shape)
        if key not in self._arrays:
            self.prepare(shape)
            tabs = np.zeros((4, len(self.library), len(self.zs), 4, K_H_G0_GRID.size))
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    b = self.basis(mol, z, shape)
                    if b.absorbed > 0.0:          # no photon deposits, no photon-driven loss (bases before 2026-11-03: NaN)
                        for t, v in enumerate((b.ladder_h, b.ladder_h2, b.ladder_c2h2, b.ladder_hp)):
                            if v is not None:
                                tabs[t, s, z - self.zmin] = v
            self._arrays[key] = tuple(tabs)
        return self._arrays[key]

    def _seq_on(self):
        return self.p.loss_products == "sequential"

    def _seq_inputs(self, mol, z, shape, shift=0.0):
        """``build_seq_tables``' inputs: ``_basis_inputs`` (at threshold ``shift``) with the solo count and
        ``Params.loss_ker``."""
        return _basis_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p, shift) | {
            "n_solo": int(mol.edges.get("solo", 0)), "loss_ker": _seq_ker(self.p.loss_ker)}

    def _seq_ladders(self, shape, workers=None):
        """(jh, jh2, sink_power, reinjected): the ``SeqTables`` of every live state under ``shape``, jh and jh2 (s, slot,
        4, SEQ_SLOTS, nodes), the powers (s, slot, 4, nodes); 0 where absent. From memory, the disk cache
        (``cache_dir``/seq) or built (``_run_jobs``). Built only when asked for: under "cold" by ``loss_power`` alone."""
        key = ("seq", shape, _seq_ker(self.p.loss_ker))
        if key not in self._arrays:
            self.prepare(shape)
            nn = g0_nodes(shape).size
            jh, jh2 = (np.zeros((len(self.library), len(self.zs), 4, SEQ_SLOTS, nn)) for _ in range(2))
            sp, rp = (np.zeros((len(self.library), len(self.zs), 4, nn)) for _ in range(2))

            superh = {}

            def place(s, z, t, rows, d=None):
                if d is not None and d in self._superh_shifts(self.library[s], z):
                    superh[(s, z, d)] = np.array(t.sink_power[0])
                i = z - self.zmin
                jh[s, i, rows], jh2[s, i, rows], sp[s, i, rows], rp[s, i, rows] = (t.jh[rows], t.jh2[rows],
                                                                                   t.sink_power[rows], t.reinjected[rows])

            def path(inp):
                return None if self.cache_dir is None else self.cache_dir / "seq" / f"{_seq_key(inp)}.npz"

            def keep(job, t):
                place(job[0], job[1], t, job[3], job[2].get("threshold_shift", 0.0))
                f = path(job[2])
                if f is not None:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    tmp = f.with_suffix(f".{os.getpid()}.tmp.npz")
                    np.savez(tmp, jh=t.jh, jh2=t.jh2, sink_power=t.sink_power, reinjected=t.reinjected,
                             sink_extras=t.sink_extras)
                    os.replace(tmp, f)

            todo = []
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    # the joint chain's members at their own thresholds take their rows from the shifted tables (M2)
                    ds = self._member_shifts(mol, z)
                    for d in (0.0,) + self._basis_shifts(mol, z):
                        rows = np.array([dk == d for dk in ds])
                        if d == 0.0 and not self.basis(mol, z, shape).absorbed > 0.0:
                            continue
                        if d != 0.0 and not self.shifted_basis(mol, z, shape, d).absorbed > 0.0:
                            continue
                        inp = self._seq_inputs(mol, z, shape, d)
                        f = path(inp)
                        if f is not None and f.exists():
                            with np.load(f) as dd:
                                place(s, z, SeqTables(dd["jh"], dd["jh2"], dd["sink_power"], dd["reinjected"],
                                                      dd["sink_extras"]), rows, d)
                        else:
                            todo.append((s, z, inp, rows))
            _run_jobs(_build_seq, todo, default_workers(workers), keep)
            self._arrays[key] = (jh, jh2, sp, rp)
            self._arrays[("seq_superh",) + key[1:]] = superh
        return self._arrays[key]

    @_in_cell
    def loss_power(self, env):
        """{"sink": [s, slot, k], "reinjected": [s, slot, k], "deposits": [s, slot, k]} [cm^-1 s^-1]: the internal energy
        the photon-driven losses of N_H0 - k take from the multiphoton cascade at ``env`` per molecule in the state (sum
        P(E) k(E) E over the H, H2, C2H2 and proton channels; C2H2 and protons since clean-up topic 8, B3), the part of
        the H and H2 losses' the products keep with ``Params.loss_ker`` (E - E0 - KER, which "sequential" passes on and
        "cold" drops), and the energy the deposits' single-event losses take (``_deposit_book``, B2), per molecule of the
        species, on the member and charge they land on, as ``deposit_powers`` weights them. Under either
        ``Params.loss_products`` (the tables are ``_seq_ladders``')."""
        shape = self._shape(env)
        _, _, sp, rp = self._seq_ladders(shape)
        sink = self._interp_g0(sp, env.g0, shape)
        return {"sink": sink, "reinjected": self._interp_share(rp[..., None, :], sp, env.g0, shape)[..., 0] * sink,
                "deposits": self._deposit_book(env)["sink_by_state"]}

    def _superh_sink(self, env):
        """{(s, z, d): sink power} [cm^-1 s^-1 per molecule in the state]: ``loss_power``'s "sink" of member 0 of the
        sequential tables at d, the super-hydrogenated states of ``_superh_states`` (built by ``_seq_ladders``; M2)."""
        shape = self._shape(env)
        self._seq_ladders(shape)
        tab = self._arrays[("seq_superh", shape, _seq_ker(self.p.loss_ker))]
        return {k: float(self._interp_g0(v[None, :], env.g0, shape)[0]) for k, v in tab.items()}

    @_in_cell
    def _deposit_book(self, env):
        """{term: [s]} [cm^-1 s^-1 per molecule]: the energy books of ``_deposit_flows`` as ``deposit_powers`` weights them
        (the hydrogenation shares, less the captures the bases emit; ``DepositResponse.budget``): "input" (the deposits'
        energy, for the members of the part a flow serves), "ir" (the members' own modes and, with sequential products,
        their products'), "rf", "bound" (E0 + KER of the losses), "dropped" (product energy not re-emitted), "floor",
        "nonemitting" (the deposits landing on the deeper states, which no member emits), and "sink_by_state" [s, slot, k]
        (bound + dropped by the member and charge they land on). Clean-up topic 8 (B2-B4, B7, B8)."""
        h = self._deposit_shares(env)
        n = len(self.library)
        out = {k: np.zeros(n) for k in ("input", "ir", "rf", "bound", "dropped", "floor", "nonemitting")}
        out["sink_by_state"] = np.zeros((n, len(self.zs), N_EMITTING))
        out["by_charge"] = np.zeros((n, len(self.zs)))             # ir + rf + bound + dropped + floor, by product charge
        for part, flows in self._flow_parts(env):
            for s, z, which, idx, rate, baked in flows:
                w = rate - baked
                mol = self.library[s]
                _, resp = self._response(mol, z, which)
                e, W = self._flow_energies(mol, z, which)
                e_in = float(e[idx] if W is None else W[idx] @ e) * dos.CM_PER_EV
                members, book = resp[idx][:N_EMITTING], resp.budget[idx][:N_EMITTING]
                hk = np.zeros(N_EMITTING)
                hk[:len(members)] = h[s, :len(members)]
                mask = np.zeros(N_EMITTING, dtype=bool)
                mask[part] = True
                share = _part_share(part, h[s, 0])
                out["input"][s] += w * share * e_in
                emit = 0.0
                for k, ((em, *_), b) in enumerate(zip(members, book)):
                    if not mask[k] or hk[k] == 0.0:
                        continue
                    ir = float(np.sum(em)) + sum(float(np.sum(v)) for v in b["products"].values())
                    for t, v in (("ir", ir), ("rf", b["rf"]), ("bound", b["bound"]), ("dropped", b["dropped"]),
                                 ("floor", b["floor"])):
                        out[t][s] += w * hk[k] * v
                    out["sink_by_state"][s, z - self.zmin, k] += w * hk[k] * (b["bound"] + b["dropped"])
                    out["by_charge"][s, z - self.zmin] += w * hk[k] * e_in
                    emit += hk[k]
                out["nonemitting"][s] += w * (share - emit) * e_in
        return out

    @_in_cell
    def _charge_occupancy(self, env):
        """O[s, slot]: the share of each molecule in each charge state, every hydrogenation state included, as the
        emission weights split them: the joint chain's charge marginal; else f(Z) on N_H0 and ``_charge_deh``'s on the
        dehydrogenated states (with ``dehydrogenated_emission``), else ``charge_matrix``'s."""
        if self._joint_on():
            O = np.zeros((len(self.library), len(self.zs)))
            for s, (lo, F, *_) in enumerate(self._joint_distributions(env)):
                O[s, lo:lo + F.shape[0]] = F.sum(axis=1)
            return O
        f = self.charge_matrix(env)
        if not self.dehydrogenated_emission:
            return f
        h0 = self.hydrogenation_fractions(env)[0][:, 0]
        return f * h0[:, None] + self._charge_deh(env) * (1.0 - h0)[:, None]

    def _basis_book(self, b, k):
        """{term: float} [cm^-1 s^-1 at G0 = 1] of member k of basis ``b``: "input" (photon and recombination heating),
        "ir" (its modes and, with sequential products, its products'), "rf", "bound", "dropped" (its single-event
        losses' energy, E1: none in sink-free bases) and "floor" (the rest: what stays in bins that cannot emit); outside
        the sum, "sink" (the whole energy its own losses take, ``StateBasis.sink_total``: bound + dropped + its products'
        IR, RF and floor; review M1)."""
        inp = b.absorbed + b.recombination
        if b.member_absorbed is not None and k < len(b.member_absorbed):      # the joint chain's shifted member (M2)
            inp = b.member_absorbed[k] + b.member_recombination[k]
        if k == 0:
            ir, rf = float(np.sum(b.emitted)), b.rf_power
        elif k - 1 < len(b.ladder_emitted):
            ir = float(np.sum(b.ladder_emitted[k - 1]))
            rf = b.ladder_rf_power[k - 1] if k - 1 < len(b.ladder_rf_power) else 0.0
        else:
            return {"input": inp, "ir": 0.0, "rf": 0.0, "bound": 0.0, "dropped": 0.0, "floor": 0.0, "sink": 0.0}
        ir += sum(float(np.sum(e)) for _, e in self._product_modes(b, k))
        bound = float(b.sink_bound[k]) if b.sink_bound is not None else 0.0
        dropped = float(b.sink_dropped[k]) if b.sink_dropped is not None else 0.0
        sink = float(b.sink_total[k]) if b.sink_total is not None else 0.0
        return {"input": inp, "ir": ir, "rf": rf, "bound": bound, "dropped": dropped,
                "floor": inp - ir - rf - bound - dropped, "sink": sink}

    @_in_cell
    def energy_budget(self, env):
        """{term: [s]} [cm^-1 s^-1 per molecule]: where the energy each molecule takes in goes at ``env`` (clean-up topic
        8, B4).

        In: "absorbed" (the photons, G0 sum_Z O(Z) A(Z) on E_PH, ``_pe_stack``; O ``_charge_occupancy``; with the joint
        chain each (Z, N_H) its own, ``_joint_pe``), "capture_ke" (the captured electrons' kinetic energy,
        ``recombination_cooling``'s rates on O; with the joint chain the neutral's attachment at each N_H's own rate,
        ``_attachment_factors``, as its capture deposits take it: clean-up topic 8 M2, until then a 4e-6 residual of the
        closure in the shielded Orion Bar cell) and "heat_in" (the "heat"
        deposits: charge transfer of thermal ions, cosmic-ray and hot-gas passages). Out: "ir_bases", "ir_deposits" (the
        products' IR included with sequential products), "ir_deep" and "rf_deep" (the states below the ladder, F1:
        ``deep_weights``, sink-free), "rf_bases", "rf_deposits" (B7), "pe" (photoelectrons on O),
        "bound" (E0 + KER of the single-event losses, bases and deposits), "dropped" (product energy not re-emitted:
        "cold" products, C2H2 loss, protons, past SEQ_N_MAX), "floor" (B8: what stays in cascade bins that cannot emit:
        C24H12 z 0 and +2 keep 0.07-0.3 % per deposit, their 87.8 cm^-1 modes being IR-inactive), "nonemitting" (what the
        states no member emits absorb: since F1 the deposits landing below the ladder, and the bases only without
        ``dehydrogenated_emission``; with the joint chain but without ``dehydrogenated_emission`` every N_H emits the
        intact parent's basis while it takes in at its own threshold, M2, so the difference, G0 sum F (input(d) -
        input(0)), lands here: 2.3 % of the absorbed power for C24H12 in NGC 7023's PDR; review 3, C2),
        "ionisation_stored" (the ionisation energy the photo-ups and
        photodetachments store less what the captures release in the molecule: nonzero where charge transfer, mutual
        neutralisation or associative detachment change the charge; with the joint chain at its own shifted
        photo-ups and attachments at their own thresholds IP + d, ``_joint_stored``), "joint_threshold_mismatch"
        (zeros, kept for one release; review M2: what the intact thresholds of the bases and of the capture deposits
        left unbooked under the joint chain's shifted ones, (a) the photon energy the bases' yields ionise that the
        shifted yields do not, ``_joint_ion_energy``, and (b) the shift times each photoionisation; since clean-up
        topic 8 M2 every (Z, N_H) takes the basis of its own threshold, its absorbed power, ``_joint_pe``, and its
        captures at IP + d, ``_rec_groups``, so nothing is left). "closure" is in - out.
        Outside the books: "multiphoton" (``loss_power``'s multiphoton loss energy less the bases' whole single-event
        sinks, ``StateBasis.sink_total``, the products' re-emission included: what the single-photon bases radiate
        although multiphoton losses take it; under "cold" the bases are sink-free and it is the whole loss energy; review
        M1: until then "sequential" subtracted bound + dropped only and counted the products' IR as multiphoton; U53),
        and "nonemitting_share"
        (nonemitting over absorbed)."""
        shape = self._shape(env)
        n = len(self.library)
        W = self.emission_weights(env)
        O = self._charge_occupancy(env)
        G, A = self._pe_stack(shape)
        out = {"absorbed": env.g0 * (O * A).sum(axis=1) * dos.CM_PER_EV,
               "pe": env.g0 * (O * G).sum(axis=1) * dos.CM_PER_EV,
               "capture_ke": env.n_e * (O * self._capture_rates(env.temperature_k)
                                        * self._capture_energy(env.temperature_k)).sum(axis=1) * dos.CM_PER_EV}
        terms = ("input", "ir", "rf", "bound", "dropped", "floor", "sink")
        bk = {t: np.zeros(n) for t in terms}
        inp_states = np.zeros(n)
        for s, mol in enumerate(self.library):
            for z in self._live_charges(mol, shape):
                i = z - self.zmin
                b = self.basis(mol, z, shape)
                inp_states[s] += env.g0 * O[s, i] * (b.absorbed + b.recombination)
                for k in range(N_EMITTING):
                    if W[s, i, k] == 0.0:
                        continue
                    book = self._basis_book(b, k)
                    for t in terms:
                        bk[t][s] += env.g0 * W[s, i, k] * book[t]
        sh = self._superh_states(env)
        for s, z, d, w in sh:              # M2: the super-hydrogenated states at shifted thresholds, member 0 of their basis
            book = self._basis_book(self.shifted_basis(self.library[s], z, shape, d), 0)
            for t in terms:
                bk[t][s] += env.g0 * w * book[t]
        D = self.deep_weights(env)
        deep_ir, deep_rf = np.zeros(n), np.zeros(n)
        for s, z, deep, r in self._deep_states(shape):          # F1: the states below the ladder, sink-free
            mol = self.library[s]
            ds = self._extra_shifts(mol, z)                      # M2: each at its own threshold
            for j, (e_, rf_) in enumerate(r):
                w = env.g0 * D[s][z - self.zmin, j]
                if w > 0.0:
                    ir_j = float(np.sum(e_))
                    x = self._input_power(mol, z, shape, ds[j])
                    bk["input"][s] += w * x
                    deep_ir[s] += w * ir_j
                    deep_rf[s] += w * rf_
                    bk["floor"][s] += w * (x - ir_j - rf_)
        dep = self._deposit_book(env)
        h0 = self._deposit_shares(env)[:, 0]
        heat = np.zeros(n)
        for part, flows in self._flow_parts(env):
            for s, z, which, idx, rate, baked in flows:
                if which == "heat":
                    e, _ = self._flow_energies(self.library[s], z, which)
                    heat[s] += (rate - baked) * _part_share(part, h0[s]) * float(e[idx]) * dos.CM_PER_EV
        out["heat_in"] = heat
        # the ionisation energy the photo-ups store less what the captures release in the molecule: 0 when they balance
        # state by state; the charge transfers and mutual neutralisations make up the difference in steady state
        k_up = self._stack(shape)
        cap = (self._capture_rates(env.temperature_k) * env.n_e if self.p.recombination_heating
               else np.zeros((n, len(self.zs))))
        stored = np.zeros(n)
        for s, mol in enumerate(self.library):
            live = self._live_charges(mol, shape)
            for z in live:
                i = z - self.zmin
                if z < max(mol.charges) and z + 1 in live:
                    stored[s] += float(state_threshold(mol, z)) * (env.g0 * k_up[s, i] * O[s, i] - cap[s, i + 1] * O[s, i + 1])
        out["ionisation_stored"] = stored * dos.CM_PER_EV
        out["joint_threshold_mismatch"] = np.zeros(n)
        if self._joint_on():         # review M2: the joint chain's own photo-ups, attachments and photoelectrons
            stored_j, shift_j = self._joint_stored(env, shape)
            out["ionisation_stored"] = stored_j * dos.CM_PER_EV
            pe = np.zeros(n)
            jpe = self._joint_pe(shape)
            for s, (lo, F, *_) in enumerate(self._joint_distributions(env)):
                sl = slice(lo, lo + F.shape[0])
                pe[s] = float(np.sum(jpe[s][0][sl] * F))
            out["pe"] = env.g0 * pe * dos.CM_PER_EV
            # M2: each (Z, N_H) absorbs and takes in at its own threshold (the anion's sigma with its EA, _with_ea; the
            # shifted bases' heating and recombination, _input_power), where it is shifted
            dA, dX = np.zeros(n), np.zeros(n)
            K = int(self.p.superh_levels)
            for s, (lo, F, *_) in enumerate(self._joint_distributions(env)):
                mol = self.library[s]
                live = set(self._live_charges(mol, shape))
                for a in range(F.shape[0]):
                    z = self.zs[lo + a]
                    if z not in live:
                        continue
                    i = z - self.zmin
                    x0 = None
                    for m in range(min(F.shape[1], mol.nh + K + 1)):
                        d = float(self._threshold_shift(mol, m, z))
                        if jpe[s][1][i, m] != A[s, i]:
                            dA[s] += F[a, m] * (jpe[s][1][i, m] - A[s, i])
                        if d:
                            x0 = self._input_power(mol, z, shape, 0.0) if x0 is None else x0
                            dX[s] += F[a, m] * (self._input_power(mol, z, shape, d) - x0)
            out["absorbed"] = out["absorbed"] + env.g0 * dA * dos.CM_PER_EV
            inp_states = inp_states + env.g0 * dX
            # and the neutral's attachments at each N_H's own rate (``_attachment_factors``, as the capture deposits)
            r_att = self._attachment_factors(env.temperature_k)
            if self.p.recombination_heating:
                for s, (lo, F, *_) in enumerate(self._joint_distributions(env)):
                    a0 = -self.zmin - lo
                    if s in r_att and 1 <= a0 < F.shape[0]:
                        i0 = -self.zmin
                        out["capture_ke"][s] += (env.n_e * self._capture_rates(env.temperature_k)[s, i0]
                                                 * self._capture_energy(env.temperature_k)[s, i0]
                                                 * float(np.sum(F[a0] * (r_att[s][:F.shape[1]] - 1.0))) * dos.CM_PER_EV)
            out["joint_threshold_mismatch"] = np.zeros(n)
        if self._joint_on():               # K1, review M3: every deposit term and heat_in from the joint chain's own flows
            dep = self._joint_deposit_book(env)
            out["heat_in"] = dep["heat"]
        out |= {"ir_bases": bk["ir"], "ir_deposits": dep["ir"], "rf_bases": bk["rf"], "rf_deposits": dep["rf"],
                "ir_deep": deep_ir, "rf_deep": deep_rf,
                "bound": bk["bound"] + dep["bound"], "dropped": bk["dropped"] + dep["dropped"],
                "floor": bk["floor"] + dep["floor"], "nonemitting": (inp_states - bk["input"]) + dep["nonemitting"]}
        out["closure"] = (out["absorbed"] + out["capture_ke"] + out["heat_in"]
                          - sum(out[t] for t in ("ir_bases", "ir_deposits", "ir_deep", "rf_bases", "rf_deposits", "rf_deep",
                                                 "pe", "bound",
                                                 "dropped", "floor", "nonemitting", "ionisation_stored",
                                                 "joint_threshold_mismatch")))
        lp = self.loss_power(env)
        out["multiphoton"] = np.einsum("szk,szk->s", W, lp["sink"]) - bk["sink"]
        if sh:                             # M2: theirs from the sequential tables at their thresholds, member 0
            sps = self._superh_sink(env)
            for s, z, d, w in sh:
                out["multiphoton"][s] += w * sps.get((s, z, d), 0.0)  # review 3, S2: absorbing nothing, no table
        out["nonemitting_share"] = np.divide(out["nonemitting"], out["absorbed"], out=np.zeros(n),
                                             where=out["absorbed"] > 0)
        return out

    def _joint_stored(self, env, shape):
        """([s], [s]) [eV s^-1 per molecule]: ``energy_budget``'s stored ionisation energy with the joint chain's own rates
        (topic 8 review M2): each (Z, N_H) state's valence photoionisation (detachment) at its shifted threshold, as
        ``_joint_build`` takes it (``_threshold_factors``), and the neutral's attachment by ``_attachment_factors``,
        on the joint distribution F, times each N_H's threshold IP + d, which its captures release (their deposits at
        it, ``_rec_groups``; clean-up topic 8, M2: until then the intact IP, the shift x photo-up rate returned as the
        second array). The second array is zeros (kept for ``energy_budget``'s "joint_threshold_mismatch")."""
        k_up = self._stack(shape)
        ks = self._kshell_stack(shape)
        vps = np.maximum(env.g0 * (self._k_up(shape) - (ks["over"] if ks is not None else 0.0) - self._double_stack(shape)),
                         0.0)
        r_ip, a_ip = self._threshold_factors(shape)
        r_att = self._attachment_factors(env.temperature_k)
        cap = (self._capture_rates(env.temperature_k) * env.n_e if self.p.recombination_heating
               else np.zeros((len(self.library), len(self.zs))))
        out, extra = np.zeros(len(self.library)), np.zeros(len(self.library))
        for s, (lo, F, *_) in enumerate(self._joint_distributions(env)):
            mol = self.library[s]
            for a in range(F.shape[0] - 1):
                i, z = lo + a, self.zs[lo + a]
                if z >= max(mol.charges):
                    continue
                up = env.g0 * k_up[s, i] + (r_ip[s][i] - 1.0) * vps[s, i] + env.g0 * a_ip[s][i]
                down = cap[s, i + 1] * (r_att[s] if (z + 1 == 0 and s in r_att) else 1.0)
                out[s] += float(state_threshold(mol, z)) * float(np.sum(F[a] * up - F[a + 1] * down))
                d = np.array([self._threshold_shift(mol, m, z) for m in range(F.shape[1])], dtype=float)
                if d.any():              # M2: each N_H's own threshold IP + d, which its captures release (_rec_groups)
                    out[s] += float(np.sum(d * (F[a] * up - F[a + 1] * down)))
        return out, extra

    def _joint_ion_energy(self, shape):
        """{s: E[slot, m + 1]} [eV s^-1 at G0 = 1]: the photon energy each live state's valence photoionisation
        (detachment) takes, int E sigma Y F dE, column 0 with the intact threshold (as the bases take it) and column
        1 + m at N_H = m with the joint chain's shifted one (``_threshold_factors``' yields; topic 8 review M2): their
        difference is absorbed power the bases book as ionisation that the joint chain leaves in the molecule."""
        key = ("joint_ion_energy", shape)
        if key not in self._arrays:
            field1 = _unit_field(shape)
            K = int(self.p.superh_levels)
            out = {}
            for s, mol in enumerate(self.library):
                nn = mol.nh + K + 1
                E = np.zeros((len(self.zs), nn + 1))
                for z in self._live_charges(mol, shape):
                    i = z - self.zmin
                    sigma = self._valence_sigma(mol, z, shape)
                    E[i, :] = field1.photon_rate(sigma * _yield(mol, z, self.p) * E_PH, E_PH)
                    memo = {0.0: E[i, 0]}
                    for m in range(nn):
                        d = float(self._threshold_shift(mol, m, z))
                        if d not in memo:
                            if z >= 0:
                                memo[d] = field1.photon_rate(sigma * _shifted_yield(mol, z, self.p, d) * E_PH, E_PH)
                            else:
                                c = _with_ea(mol, d)
                                memo[d] = field1.photon_rate(self._valence_sigma(c, z, shape) * _yield(c, z, self.p) * E_PH,
                                                             E_PH)
                        E[i, 1 + m] = memo[d]
                out[s] = E
            self._arrays[key] = out
        return self._arrays[key]

    def _warn_nonemitting(self, env, W):
        """Warn once per population for the molecules whose states no member emits hold more than NONEMITTING_WARN of
        their absorbed power at the bases (clean-up topic 8, B4; ``energy_budget`` books it); each molecule once."""
        shape = self._shape(env)
        O = self._charge_occupancy(env)
        D = self.deep_weights(env)
        new = []
        sh = {}
        for s, z, d, w in self._superh_states(env):
            sh[(s, z)] = sh.get((s, z), 0.0) + w * self._input_power(self.library[s], z, shape, d)
        for s, mol in enumerate(self.library):
            if s in self._nonemit_warned:
                continue
            tot, emit = 0.0, 0.0
            for z in self._live_charges(mol, shape):
                b = self.basis(mol, z, shape)
                x = b.absorbed + b.recombination
                tot += O[s, z - self.zmin] * x
                if b.member_absorbed is None:
                    emit += W[s, z - self.zmin].sum() * x
                else:                       # M2: each member at its own threshold
                    emit += sum(W[s, z - self.zmin, k] * (b.member_absorbed[k] + b.member_recombination[k])
                                for k in range(N_EMITTING))
                ds = self._extra_shifts(mol, z)
                if not any(ds):
                    emit += D[s][z - self.zmin].sum() * x
                else:
                    emit += sum(w * self._input_power(mol, z, shape, ds[j])
                                for j, w in enumerate(D[s][z - self.zmin]) if w > 0.0)
                emit += sh.get((s, z), 0.0)
            if tot > 0.0 and (tot - emit) > NONEMITTING_WARN * tot:
                self._nonemit_warned.add(s)
                new.append(((tot - emit) / tot, mol.name))
        if new:
            import warnings

            share, name = max(new)
            warnings.warn(f"{len(new)} molecule(s) hold more than {NONEMITTING_WARN:g} of their absorbed power in states no "
                          f"member emits (deeper than the ladder), up to {share:.3g} ({name}); Population.energy_budget "
                          "books it", stacklevel=3)

    # -- the states below the ladder (clean-up topic 8, F1) ---------------------------------------------------------------
    def prepare_deep_emission(self, shape, workers=None):
        """``deep_state_emission`` of every live state under ``shape``: from memory, the disk cache (``cache_dir``/deep_emit)
        or computed in parallel."""
        todo = []
        deep = self._deep_on()
        parts = {}                  # (id(mol), ck) -> [mol, members, {j: (IR, RF)}]: the shift groups' results (M2)

        def done(mol, ck, idx, r):
            entry = parts[(id(mol), ck)]
            entry[2].update(zip(idx, r))
            if len(entry[2]) == len(entry[1]):
                mol._cache[ck] = (entry[1], tuple(entry[2][j] for j in range(len(entry[1]))))

        for mol in self.library:
            for z in self._live_charges(mol, shape):
                ck = ("deep_emit", shape, z, self.de_cm, self.e_max_cm, self.p, deep)
                if ck in mol._cache:
                    continue
                groups = _deep_emit_groups(mol, z, shape, self.de_cm, self.e_max_cm, self.p, deep,
                                           self._extra_shifts(mol, z))
                members = _extra_members(mol, z, self.p, deep)
                if not members:
                    mol._cache[ck] = ((), ())
                    continue
                parts[(id(mol), ck)] = [mol, members, {}]
                for idx, inp in groups:
                    f = None if self.cache_dir is None else self.cache_dir / "deep_emit" / f"{_deep_emit_key(inp)}.npz"
                    if f is not None and f.exists():
                        with np.load(f) as d:
                            r = tuple((d[f"e_{j}"], float(d["rf"][j])) for j in range(len(inp["deep"])))
                        done(mol, ck, idx, r)
                    else:
                        todo.append((mol, ck, f, inp, idx))

        def keep(t, r):
            mol, ck, f, inp, idx = t
            done(mol, ck, idx, r)
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez(tmp, rf=np.array([x[1] for x in r]), **{f"e_{j}": x[0] for j, x in enumerate(r)})
                os.replace(tmp, f)
        workers = default_workers(workers)
        if workers > 1 and len(todo) > 2:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=workers) as ex:
                for t, r in zip(todo, ex.map(_build_deep_emission, [t[3] for t in todo])):
                    keep(t, r)
        else:
            for t in todo:
                keep(t, deep_state_emission(**t[3]))

    def _deep_states(self, shape):
        """[(s, z, ((freqs, A, N_H), ...), ((IR per mode, RF), ...))] of every live state with states below the ladder;
        none without ``deep_emission``."""
        out = []
        if not (self._deep_on() or self.p.superh_emission == "ch_split"):
            return out
        self.prepare_deep_emission(shape)
        for s, mol in enumerate(self.library):
            for z in self._live_charges(mol, shape):
                deep, r = mol._cache[("deep_emit", shape, z, self.de_cm, self.e_max_cm, self.p, self._deep_on())]
                if deep:
                    out.append((s, z, deep, r))
        return out

    def _deep_on(self):
        return self.deep_emission and self.dehydrogenated_emission

    def _extra_shifts(self, mol, z):
        """(d_j, ...) [eV]: the threshold shift of each of ``_extra_members``' states of (mol, z) at its N_H
        (``_extra_nh``) under the joint chain, which heats each from the cascade start of its own threshold
        (``_deep_emit_groups``; clean-up topic 8, M2); zeros with any other chain."""
        mol = self._own(mol)
        nhs = self._extra_nh(mol)
        if not self._joint_on():
            return (0.0,) * len(nhs)
        return tuple(float(self._threshold_shift(mol, n, z)) for n in nhs)

    @_in_cell
    def deep_weights(self, env):
        """[D[slot, j] per molecule]: the share of each molecule in charge slot and the N_H of ``_extra_members``' j: the
        states below the ladder with ``deep_emission`` (the opt-in, with ``dehydrogenated_emission``; F1) and the
        super-hydrogenated ones with ``Params.superh_emission`` "ch_split" (I1). The joint shares with
        ``Params.hydrogen_chain = "joint"``, else ``_charge_deh``'s f(Z) times the chain's f(N_H), as ``emission_weights``
        splits the ladder's."""
        nhs = [self._extra_nh(mol) for mol in self.library]
        out = [np.zeros((len(self.zs), len(n))) for n in nhs]
        if not any(nhs):
            return out
        if self._joint_on():
            for s, (lo, F, *_) in enumerate(self._joint_distributions(env)):
                for j, n in enumerate(nhs[s]):
                    if n < F.shape[1]:
                        out[s][lo:lo + F.shape[0], j] = F[:, n]
            return out
        f_deh = self._charge_deh(env)
        for s, p in enumerate(self._chain_distributions(env)):
            for j, n in enumerate(nhs[s]):
                out[s][:, j] = f_deh[s] * p[n]
        return out

    def _deep_bands(self, env):
        """dF[s, band]: the IR band power of the states below the ladder per molecule (``deep_weights``)."""
        shape = self._shape(env)
        key = ("deep_bands", shape, tuple(self.windows.items()), self.local, self.band_convention)
        RB = self._arrays.setdefault(key, {})
        D = self.deep_weights(env)
        dF = np.zeros((len(self.library), len(self.bands)))
        for s, z, deep, r in self._deep_states(shape):
            w = D[s][z - self.zmin]
            if not np.any(w > 0.0):
                continue
            if (s, z) not in RB:
                ds = self._extra_shifts(self.library[s], z)
                RB[(s, z)] = np.array([e_ @ self._window_matrix(self.library[s], z, shape, f_, ds[j])
                                       for j, ((f_, _, _), (e_, _)) in enumerate(zip(deep, r))])
            dF[s] += w @ RB[(s, z)]
        return env.g0 * dF

    @_in_cell
    def deep_modes(self, env):
        """{s: [(freqs [cm^-1], IR power per mode [cm^-1 s^-1 per molecule])]}: the modes of the states below the ladder,
        weighted by ``deep_weights`` and G0 (what ``spectral_fit.molecule_table`` packs with the bases' modes)."""
        D = self.deep_weights(env)
        out = {}
        for s, z, deep, r in self._deep_states(self._shape(env)):
            for j, ((f_, _, _), (e_, _)) in enumerate(zip(deep, r)):
                w = D[s][z - self.zmin, j]
                if w > 0.0:
                    out.setdefault(s, []).append((f_, env.g0 * w * e_))
        return out

    @_in_cell
    def deep_spectra(self, env, nu_cm, fwhm_cm=None, shift_cm=None, band_shape=None):
        """dP[s, i]: the IR spectrum of the states below the ladder per molecule [cm^-1 s^-1 per cm^-1] (``deep_weights``),
        with the line profiles of ``_line_spectrum`` or ``band_shape``, as ``deposit_spectra``."""
        from pycalima.pahchem import spectral_fit

        nu = np.asarray(nu_cm, dtype=float)
        shape = self._shape(env)
        conv = self.band_convention if fwhm_cm is None and shift_cm is None and band_shape is None else None
        key = ("deep_spectra", shape, hashlib.sha1(nu.tobytes()).hexdigest(), fwhm_cm, shift_cm, conv, band_shape)
        rows = self._arrays.setdefault(key, {})
        D = self.deep_weights(env)
        dP = np.zeros((len(self.library), nu.size))
        for s, z, deep, r in self._deep_states(shape):
            w = D[s][z - self.zmin]
            if not np.any(w > 0.0):
                continue
            if (s, z) not in rows:
                mol = self.library[s]
                ds = self._extra_shifts(mol, z)
                rows[(s, z)] = np.array([spectral_fit.shaped_spectrum(f_, e_, nu, band_shape) if band_shape is not None
                                         else self._line_spectrum(mol, z, shape, f_, e_, nu, fwhm_cm, shift_cm, ds[j])
                                         for j, ((f_, _, _), (e_, _)) in enumerate(zip(deep, r))])
            dP[s] += w @ rows[(s, z)]
        return env.g0 * dP

    def _interp_share(self, parts, total, g0, shape):
        """parts[..., o, node] / total[..., node] at ``g0``, linear in ln G0 between ``g0_nodes`` (the first node's below
        them, 0 at G0 = 0 and where the total is 0): the shares of a table whose total ``_interp_g0`` interpolates. Their
        product with it keeps that total (review S1: each part interpolated log-log on its own summed to less, -2.6e-2
        for C54H18 between the nodes)."""
        nodes = g0_nodes(shape)
        t = np.asarray(total)[..., None, :]
        w = np.divide(parts, t, out=np.zeros(np.broadcast(parts, t).shape), where=t > 0.0)
        if g0 == 0.0:
            return np.zeros(w.shape[:-1])
        if g0 <= nodes[0]:
            return w[..., 0]
        x = np.log(g0)
        i = max(min(np.searchsorted(np.log(nodes), x), nodes.size - 1), 1)
        u = (x - np.log(nodes[i - 1])) / (np.log(nodes[i]) - np.log(nodes[i - 1]))
        return w[..., i - 1] * (1.0 - u) + w[..., i] * u

    @_in_cell
    def _chain_jumps(self, env, f=None, f_deh=None, f_deh_k=None):
        """(jh, jh2)[s, k, o] [s^-1]: the sequential loss events of N_H0 ... N_H0-3 by outcome (``seq_slot``) that start
        with an H (H2) loss, the photon tables' (``_seq_ladders``) and the deposits' (``_deposit_jumps``), averaged over
        the charge fractions as ``_chain_terms`` averages lh and lh2: k = 0 over ``f``, k >= 1 over ``f_deh``."""
        given = f is not None
        f = self.charge_matrix(env) if f is None else f
        if f_deh is None:
            if given and self._two_solves(env):
                raise ValueError("f given without f_deh: the dehydrogenated molecules' charge fractions differ here")
            f_deh = f if given else self._charge_deh(env)
        shape = self._shape(env)
        tab, tab2 = self._seq_ladders(shape)[:2]
        th, th2, _, _ = self._ladders(shape)
        # the outcome shares times the cold totals as ``_chain_terms`` interpolates them (review S1)
        rh = self._interp_share(tab, th, env.g0, shape) * self._interp_g0(th, env.g0, shape)[..., None]
        rh2 = self._interp_share(tab2, th2, env.g0, shape) * self._interp_g0(th2, env.g0, shape)[..., None]
        dh, dh2 = self._deposit_jumps(env, f)
        jh = np.einsum("sz,szko->sko", f, rh) + dh
        jh2 = np.einsum("sz,szko->sko", f, rh2) + dh2
        for cols, fd in self._deh_columns(env, f, f_deh, f_deh_k):
            dh, dh2 = self._deposit_jumps(env, fd)
            jh[:, cols] = (np.einsum("sz,szko->sko", fd, rh) + dh)[:, cols]
            jh2[:, cols] = (np.einsum("sz,szko->sko", fd, rh2) + dh2)[:, cols]
        return jh, jh2

    def _deh_columns(self, env, f, f_deh, f_deh_k=None):
        """[(columns, f_d)]: the chain's dehydrogenated columns k = 1 ... (N_H0-1 ... N_H0-3, ``_chain_terms`` and
        ``_chain_jumps``) and their charge fractions: all on ``f_deh``, or with ``Params.fdeh_thresholds = "per_k"``
        k = 1, 2 and 3 on ``_charge_deh_k``'s own (``f_deh_k``, those of ``_charge_deh_k`` when f_deh is its stored
        f_1); none where f_deh is f."""
        if f_deh is f:
            return []
        if not self._per_k():
            return [(slice(1, None), f_deh)]
        if f_deh_k is None:
            if self._charges_deh.get(env) is not f_deh:
                raise ValueError("per_k: f_deh given without f_deh_k (N_H0-2 and N_H0-3's charge fractions)")
            f_deh_k = self._charge_deh_k(env)
        return [(slice(1, 2), f_deh_k[0]), (slice(2, 3), f_deh_k[1]), (slice(3, None), f_deh_k[2])]

    @_in_cell
    def _h_jump_rates(self, env, lh, lh2, per_mol, per_h, f=None, f_deh=None, f_deh_k=None):
        """[K[m, n - 1, h]] of every molecule (``_chain_jump_rates``) from ``_chain_terms``' single steps and
        ``_chain_jumps``; warns once when the events past SEQ_N_MAX exceed SEQ_OVER_WARN of a member's events."""
        jh, jh2 = self._chain_jumps(env, f, f_deh, f_deh_k)
        self._warn_seq_over(jh + jh2, env)
        return [_chain_jump_rates(mol.nh, mol.edges.get("solo", 0), lh[s], lh2[s], jh[s], jh2[s], per_mol[s], per_h[s])
                for s, mol in enumerate(self.library)]

    def _warn_seq_over(self, events, env, live=None):
        """Warns once per Population when the events past SEQ_N_MAX (slot SEQ_OVER) exceed SEQ_OVER_WARN of a member's
        sequential loss events; ``events`` [s, k, o] (the averaged chain) or [s, slot, k, o] (the joint chain, per
        charge; ``live`` [s, slot] masks the states without molecules)."""
        if self._seq_warned:
            return
        tot = events.sum(axis=-1)
        share = np.divide(events[..., SEQ_OVER], tot, out=np.zeros_like(tot), where=tot > 0.0)
        if live is not None:
            share = np.where(live[..., None], share, 0.0)
        if share.max(initial=0.0) <= SEQ_OVER_WARN:
            return
        import warnings

        self._seq_warned = True
        at = np.unravel_index(np.argmax(share), share.shape)
        s, k = at[0], at[-1]
        where = f" Z = {self.zs[at[1]]:+d}" if share.ndim == 3 else ""
        warnings.warn(f"sequential losses: {share[at]:.2e} of the events of {self.library[s].name}{where} N_H0-{k} "
                      f"would remove more than {SEQ_N_MAX} H (counted as {SEQ_N_MAX} H atoms, no H2) at G0 {env.g0:g}",
                      stacklevel=4)

    @_in_cell
    def seq_over_share(self, env):
        """[s, k]: the share of the sequential loss events of N_H0 - k (``_chain_jumps``) that would remove more than
        SEQ_N_MAX H (counted as SEQ_N_MAX), 0 where it has none."""
        jh, jh2 = self._chain_jumps(env)
        tot = (jh + jh2).sum(axis=2)
        return np.divide((jh + jh2)[:, :, SEQ_OVER], tot, out=np.zeros_like(tot), where=tot > 0.0)

    def _capture_rates(self, temperature_k):
        """alpha[s, slot]: electron capture coefficient of each state [cm^3 s^-1] (0 for a lowest state)."""
        t = round(float(temperature_k), 6)
        if t not in self._capture:
            a = np.zeros((len(self.library), len(self.zs)))
            if self.p.hot_gas:
                self.prepare_stopping()
            for s, mol in enumerate(self.library):
                for z in mol.charges[1:]:
                    a[s, z - self.zmin] = capture_coefficient(mol, z, temperature_k, self.p)
                    if self.p.hot_gas:                           # a fast electron must lose its energy to stay
                        a[s, z - self.zmin] *= capture_stop_factors(mol, z, t, self.p, *self._stops(mol, z))[0]
            self._capture[t] = a
        return self._capture[t]

    def _stops(self, mol, z):
        """(P_stop of z, P_stop of the neutral) of ``mol`` (``capture_stopping``; ``prepare_stopping`` holds both)."""
        uv = self.p.uv_cross_section
        if ("stop", 0, uv) not in mol._cache:
            mol._cache[("stop", 0, uv)] = capture_stopping(mol, 0, self.p)
        return mol._cache[("stop", z, uv)], mol._cache[("stop", 0, uv)]

    def prepare_stopping(self, workers=None):
        """``capture_stopping`` of every state that captures (field- and temperature-independent), in parallel."""
        uv = self.p.uv_cross_section
        todo = [(mol, z) for mol in self.library for z in mol.charges[1:] if ("stop", z, uv) not in mol._cache]
        workers = default_workers(workers)
        if workers > 1 and len(todo) > 2:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=workers) as ex:
                for (mol, z), r in zip(todo, ex.map(_build_stop, [(replace(m, _cache={}), z, self.p) for m, z in todo])):
                    mol._cache[("stop", z, uv)] = r
        else:
            for mol, z in todo:
                mol._cache[("stop", z, uv)] = capture_stopping(mol, z, self.p)

    # -- an environment --------------------------------------------------------------------------
    @_in_cell
    def charge_matrix(self, env):
        """f[s, slot]: the charge fractions of every molecule over ``self.zs`` (0 for the states its field cannot reach,
        ``_live``). With ``Params.fission`` the protons hot ions emit are down-steps too (``_proton_down``); their rates
        depend on the hydrogenation, which depends on the charge, so the two are iterated to FISSION_TOL (raises past
        FISSION_ITER_MAX; ``_anderson``). Past an emission-limited top (``_routed``) the H-bearing share 1 - f(N_H = 0) lands
        on the top, which also couples the two. The last CHAIN_MEMO environments are kept. ``env.n_e`` must be > 0
        (raises): without electrons the chain has no down-steps (the plain chain gave NaN, the proton iteration a
        LinAlgError; clean-up topic 4, A4)."""
        if env in self._charges:
            return self._charges[env]
        if not env.n_e > 0.0:
            raise ValueError(f"n_e must be > 0: {env.n_e!r} (an environment without electrons has no steady charge)")
        if self._joint_on():                                 # the marginal of the joint (Z, N_H) chain
            f = np.zeros((len(self.library), len(self.zs)))
            for s, (lo, F, *_) in enumerate(self._joint_distributions(env)):
                f[s, lo:lo + F.shape[0]] = F.sum(axis=1)
            if len(self._charges) >= CHAIN_MEMO:
                del self._charges[next(iter(self._charges))]
            self._charges[env] = f
            return f
        if self._two_solves(env):
            f, f_deh = self._charge_pair(env)
            if len(self._charges_deh) >= CHAIN_MEMO:
                del self._charges_deh[next(iter(self._charges_deh))]
            self._charges_deh[env] = f_deh
        else:
            f = self._charge_solve(env, None)
            if self.p.fission:
                routed = self._routed()

                def g(x):
                    down, p0 = self._proton_down(env, x, with_p0=True)
                    return self._charge_solve(env, down, np.where(routed, 1.0 - p0, 0.0) if routed.any() else None)
                f = _anderson(g, f, FISSION_TOL, FISSION_ITER_MAX, "charge and proton emission")
        if len(self._charges) >= CHAIN_MEMO:
            del self._charges[next(iter(self._charges))]
        self._charges[env] = f
        return f

    def _ad_chain(self):
        """Whether the charge-averaged hydrogenation chain has anions, whose H uptake below N_H0 is then associative
        detachment alone (``_chain_terms``; clean-up topic 5a, D1)."""
        return self.zmin == -1 and not self._joint_on()

    @_in_cell
    def _two_solves(self, env):
        """Whether the dehydrogenated molecules' charge fractions differ from the intact ones (``_charge_deh``): anions,
        atomic H, and associative detachment out of dehydrogenated anions only (``Params.associative_detachment =
        "dehydrogenated"``; with "all" the intact solve has it already) or ``Params.fdeh_thresholds = "per_k"`` (their own
        thresholds, ``_per_k``)."""
        return self._ad_deh(env) or self._per_k()

    @_in_cell
    def _ad_deh(self, env):
        """Whether the dehydrogenated charge solve adds the anion's associative detachment (``_charge_solve``'s ``ad``)."""
        return self._ad_chain() and env.n_h > 0.0 and self.p.associative_detachment == "dehydrogenated"

    def _per_k(self):
        """Whether ``Params.fdeh_thresholds`` is "per_k" in the charge-averaged chain (clean-up topic 9, H1, U33): the
        dehydrogenated charge fractions at N_H0-1 ... N_H0-3 with the ladder's own thresholds (``_charge_deh_k``)."""
        mode = self.p.fdeh_thresholds
        if mode not in ("intact", "per_k"):
            raise ValueError(f"fdeh_thresholds must be 'intact' or 'per_k', not {mode!r}")
        return mode == "per_k" and not self._joint_on()

    @_in_cell
    def _charge_deh(self, env):
        """f_deh[s, slot]: the charge fractions of the dehydrogenated molecules (N_H < N_H0) at ``env``: ``charge_matrix``'s
        chain with associative detachment out of the anion, PAH- + H -> PAH(0, N_H + 1) + e- at ``ASSOCIATIVE_DETACHMENT``
        n(H) (Demarais+12, measured on dehydrogenated anions), and the same rates otherwise: the photo and ion steps, the
        captures and the protons of ``_proton_down`` (charge-averaged over the whole chain, as the intact solve has them).
        ``charge_matrix`` itself (``_two_solves`` false) where they cannot differ (clean-up topic 5a, D1)."""
        f = self.charge_matrix(env)
        if not self._two_solves(env):
            return f
        if env not in self._charges_deh:                       # evicted on its own: solve the pair again
            del self._charges[env]
            f = self.charge_matrix(env)
        return self._charges_deh[env]

    @_in_cell
    def _charge_deh_k(self, env):
        """(f_1, f_2, f_3)[s, slot]: with ``Params.fdeh_thresholds = "per_k"`` the dehydrogenated charge fractions at
        N_H0-1, N_H0-2 and N_H0-3 (and below), each with the ladder's own thresholds (``_deh_shift``); f_1 is
        ``_charge_deh``'s. Rule: the ladder's own thresholds for N_H0-1 ... N_H0-3 in the chain (``_chain_terms``,
        ``_chain_jumps``), every other dehydrogenated consumer at N_H0-1. An opt-in approximation of the joint chain,
        which treats the thresholds exactly. None with "intact"."""
        if not self._per_k():
            return None
        self._charge_deh(env)
        if env not in self._charges_deh_k:
            del self._charges[env]
            self.charge_matrix(env)
        return self._charges_deh_k[env]

    @_in_cell
    def _deh_shift(self, env, k):
        """(dup[s, slot], att[s]): the single up-steps' change at N_H = N_H0 - k (k >= 1, floored at N_H = 0) from the
        ladder's thresholds (``_threshold_factors``: the valence photoionisation and detachment moved, as the joint chain
        takes them; the C 1s and multiple-electron part stays) and the neutral's attachment factor there
        (``_attachment_factors``, 1 without an anion)."""
        shape = self._shape(env)
        ks = self._kshell_stack(shape)
        vps = np.maximum(env.g0 * (self._k_up(shape) - (ks["over"] if ks is not None else 0.0) - self._double_stack(shape)),
                         0.0)
        r_ip, a_ip = self._threshold_factors(shape)
        r_att = self._attachment_factors(env.temperature_k)
        dup, att = np.zeros_like(vps), np.ones(len(self.library))
        for s, mol in enumerate(self.library):
            m = max(mol.nh - k, 0)
            dup[s] = (r_ip[s][:, m] - 1.0) * vps[s] + env.g0 * a_ip[s][:, m]
            if s in r_att:
                att[s] = r_att[s][m]
        return dup, att

    @_in_cell
    def _charge_pair(self, env):
        """(f, f_deh): ``charge_matrix`` and ``_charge_deh`` solved together; with ``Params.fission`` the protons couple
        them through the chain (``_proton_down`` of both), so the pair is iterated as one (``_anderson``, row-wise).
        With ``Params.fdeh_thresholds = "per_k"`` f_deh is N_H0-1's and N_H0-2's, N_H0-3's are solved alongside
        (``_charge_deh_k``, stored in ``_charges_deh_k``): the ladder's own thresholds for N_H0-1 ... N_H0-3 in the
        chain, every other dehydrogenated consumer at N_H0-1 (an opt-in approximation of the joint chain)."""
        ad = self._ad_deh(env)
        if not self._per_k():
            f, f_deh = self._charge_solve(env, None), self._charge_solve(env, None, ad=ad)
            if not self.p.fission:
                return f, f_deh
            n = len(self.library)
            routed = self._routed()

            def g(x):
                down, p0 = self._proton_down(env, x[:n], with_p0=True, f_deh=x[n:])
                redirect = np.where(routed, 1.0 - p0, 0.0) if routed.any() else None
                return np.vstack([self._charge_solve(env, down, redirect), self._charge_solve(env, down, redirect, ad=ad)])
            x = _anderson(g, np.vstack([f, f_deh]), FISSION_TOL, FISSION_ITER_MAX, "charge and proton emission")
            return x[:n], x[n:]
        n = len(self.library)
        x = np.vstack([self._charge_solve(env, None)] + [self._charge_solve(env, None, ad=ad, k=k) for k in (1, 2, 3)])
        if self.p.fission:
            routed = self._routed()

            def g(x):
                fk = (x[n:2 * n], x[2 * n:3 * n], x[3 * n:])
                down, p0 = self._proton_down(env, x[:n], with_p0=True, f_deh=fk[0], f_deh_k=fk)
                redirect = np.where(routed, 1.0 - p0, 0.0) if routed.any() else None
                return np.vstack([self._charge_solve(env, down, redirect)]
                                 + [self._charge_solve(env, down, redirect, ad=ad, k=k) for k in (1, 2, 3)])
            x = _anderson(g, x, FISSION_TOL, FISSION_ITER_MAX, "charge and proton emission")
        if len(self._charges_deh_k) >= CHAIN_MEMO:
            del self._charges_deh_k[next(iter(self._charges_deh_k))]
        self._charges_deh_k[env] = (x[n:2 * n], x[2 * n:3 * n], x[3 * n:])
        return x[:n], self._charges_deh_k[env][0]

    @_in_cell
    def _proton_down(self, env, f, with_p0=False, f_deh=None, f_deh_k=None):
        """down[s, slot] [s^-1 per molecule in the state]: the protons it emits at charge fractions ``f``, the loss tables'
        at G0 and the deposits' landing on it (per molecule there), each over the hydrogenation distribution of the chain
        (``_chain_distributions`` at ``f`` and the dehydrogenated molecules' ``f_deh``, by default ``_charge_deh``'s; the
        states past N_H0-3 take its mapping, the bare skeleton none). The deposits per molecule are ``f``'s for every
        N_H. ``with_p0``: (down, the bare share f(N_H = 0) of each molecule's chain)."""
        if f_deh is None and self._two_solves(env):
            f_deh = self._charge_deh(env)
        shape = self._shape(env)
        tab = self._interp_g0(self._ladders(shape)[3], env.g0, shape)                       # [s, slot, k]
        losses = self._deposit_losses(env, f, by_state=True)                         # one pass over the flows
        dep = losses[3]                                                              # [s, slot, k], per molecule
        per = tab + np.divide(dep, f[:, :, None], out=np.zeros_like(dep), where=f[:, :, None] > 0.0)
        chains = self._chain_distributions(env, f, tuple(x.sum(axis=1) for x in losses), f_deh=f_deh, f_deh_k=f_deh_k)
        down = np.zeros_like(f)
        for s, mol in enumerate(self.library):
            p = np.asarray(chains[s])
            for i in np.nonzero(per[s].any(axis=1))[0]:
                down[s, i] = p @ _deep_rates(mol.nh, per[s, i])
        if with_p0:
            return down, np.array([float(c[0]) for c in chains])
        return down

    @_in_cell
    def _ion_up(self, env):
        """up[s, slot] [s^-1]: the ions' up-steps of every state (``ion_up_rate``; out of the top, an overflow); the last
        CHAIN_MEMO environments are kept (``charge_matrix`` iterates on them)."""
        if env not in self._ion_ups:
            up = np.zeros((len(self.library), len(self.zs)))
            for s, mol in enumerate(self.library):
                for z in mol.charges:
                    up[s, z - self.zmin] = ion_up_rate(mol, z, env, self.p)
            if len(self._ion_ups) >= CHAIN_MEMO:
                del self._ion_ups[next(iter(self._ion_ups))]
            self._ion_ups[env] = up
        return self._ion_ups[env]

    @_in_cell
    def _ion_heat(self, env):
        """{(s, slot): [(node, k)]} [s^-1 per molecule in the slot]: the exothermic charge transfers out of the slot leave
        IP(X) - IP(PAH^z) in the product z + 1, split between the two HEAT_NODES_EV about it keeping its mean (its "heat"
        responses), the rule of the user's choice of 2026-11-05:

        - onto the neutral (z = 0, at every T; clean-up topic 4 D-1, the user's decision D4 of 2026-12-14; before, none):
          every ion with IP(X) > IP(0) at its ``chemistry.ion_neutral_rate``, de = IP(X) - IP(0) into PAH+. All of it to
          PAH+ is an upper bound: the share the atom keeps as excitation and the pair as kinetic energy are unmeasured.
          The 40 % of C+ + PAH that accretes the C (Canosa+95) deposits the same de, also an upper bound. The [M-PAH]+
          adducts below the threshold (``Params.metal_adducts``, unmeasured) deposit nothing;
        - onto cations (z >= 1, ``Params.hot_gas``, ``ion_up_rate``): de = IP(X) - IP(PAH^z); an endothermic one leaves
          nothing (its deficit is the gas's, ``transfer_cooling``).

        Mutual neutralisation (z = -1) deposits nothing: its exothermicity IP(X) - EA goes mostly into the atom's
        excitation (the Landau-Zener crossing at large R), unmeasured for PAH-. The last CHAIN_MEMO environments are
        kept."""
        if env not in self._ion_heats:
            heat = {}

            def add(s, i, k, de):
                j = min(int(np.searchsorted(HEAT_NODES_EV, de, side="right")) - 1, HEAT_NODES_EV.size - 2)
                u = (de - HEAT_NODES_EV[j]) / (HEAT_NODES_EV[j + 1] - HEAT_NODES_EV[j])
                rows = heat.setdefault((s, i), [])
                rows += [(j, k * (1.0 - u))] if j > 0 else []   # E* = 0 heats nothing
                rows.append((j + 1, k * u))

            for s, mol in enumerate(self.library):
                for z in mol.charges:
                    if z == 0 and z + 1 in mol.charges:
                        for ion, n in getattr(env, "ions", ()):
                            de = chemistry.IONS[ion][1] - state_threshold(mol, 0)
                            if de > 0.0:
                                add(s, z - self.zmin, n * chemistry.ion_neutral_rate(mol.nc, mol.nh, ion,
                                                                                    self.p.ion_neutral_efficiency), de)
                    elif z >= 1 and self.p.hot_gas:
                        for ion, n in getattr(env, "ions", ()):
                            de = chemistry.IONS[ion][1] - state_threshold(mol, z)
                            if de > 0.0:
                                add(s, z - self.zmin, n * chemistry.ion_cation_transfer(mol.nc, mol.nh, z, ion,
                                                                                       env.temperature_k), de)
            if len(self._ion_heats) >= CHAIN_MEMO:
                del self._ion_heats[next(iter(self._ion_heats))]
            self._ion_heats[env] = heat
        return self._ion_heats[env]

    @_in_cell
    def _single_up(self, env, ions=True):
        """up[s, slot] [s^-1]: the single up-steps of every state at ``env``: photoionisation and photodetachment at G0
        (``_k_up``), the anions' associative detachment and (``ions``) the ions' charge transfer (``_ion_up``)."""
        up = env.g0 * self._k_up(self._shape(env))
        if self.zmin == -1:
            up[:, 0] += anion_associative_detachment(self.p) * env.n_h
        if ions and getattr(env, "ions", ()):
            up = up + self._ion_up(env)
        return up

    def _routed(self):
        """routed[s]: an ionisation past the molecule's top emits an ion, not a Coulomb explosion (pahchem audit A2, the
        user's choice of 2026-11-05). With ``Params.fission`` where the top is the emission limit of the disruption law
        (``impact.coulomb_channel`` "em", which lies strictly below floor(0.2 N_C): N_C >= 100 by default, C110 +20,
        C150 +24, C216 +29): the next charge emits at once, so the molecule returns to the top with one atom less. While
        it holds H that is a proton; the bare skeleton emits a C+ (the user's choice of 2026-12-09, as the grains' ion
        field emission; before it, the bare skeleton exploded) and leaves the library one carbon smaller, a sequential
        loss ("Cp", "Cp_atoms" of ``destruction_rates``)."""
        if not self.p.fission:
            return np.zeros(len(self.library), dtype=bool)
        law = self.p.disruption
        return np.array([max(m.charges) == impact.coulomb_limit(m.nc, law) and impact.coulomb_channel(m.nc, law) == "em"
                         for m in self.library])

    @_in_cell
    def _past_top(self, env, up):
        """(rate, past, freed)[s, slot] [s^-1 per molecule in the state] of the steps from ``up`` (single steps; with the
        C 1s, double and passage steps of ``_jump_rates``) that land past the top: their rate, the charges they carry past
        it, and the charges they add (j for a +j step)."""
        live = self._live(self._shape(env))
        steps = self._jump_rates(env, up)
        steps = [up] if steps is None else steps
        top = np.array([max(m.charges) - self.zmin for m in self.library])
        idx = np.arange(len(self.zs))
        rate, past, freed = (np.zeros_like(up) for _ in range(3))
        for j, k in enumerate(steps, start=1):
            kk = np.where(live & ~_lands(live, j), k, 0.0)
            rate += kk
            past += kk * np.maximum(idx[None, :] + j - top[:, None], 0)
            freed += j * kk
        return rate, past, freed

    @_in_cell
    def _charge_solve(self, env, extra_down, redirect=None, ad=False, k=0):
        """``charge_matrix``'s chain with the down-steps ``extra_down`` [s, slot] added to the captures. ``redirect[s]``:
        the share of a molecule's steps past its top that land on the top instead (``_routed``: they emit their charges
        past it as protons), the rest a loss the chain does not follow. ``ad``: with the anion's associative detachment,
        ``ASSOCIATIVE_DETACHMENT`` n(H) (``_charge_deh``; only where ``_single_up`` has none). ``k`` >= 1: the
        thresholds of N_H0 - k (``_deh_shift``; ``Params.fdeh_thresholds = "per_k"``)."""
        shape = self._shape(env)
        live = self._live(shape)
        up = self._single_up(env)
        if ad:
            up[:, 0] += ASSOCIATIVE_DETACHMENT * env.n_h
        down = self._capture_rates(env.temperature_k) * env.n_e
        if k:
            dup, att = self._deh_shift(env, k)
            up = up + dup
            if self.zmin == -1:
                down = down.copy()
                down[:, 1] *= att                                # the neutral's captures that form the anion
        if extra_down is not None:
            down = down + extra_down
        steps = self._jump_rates(env, up)
        if steps is not None and redirect is not None and np.any(redirect > 0.0):
            top = np.array([max(m.charges) - self.zmin for m in self.library])
            steps = _redirect_steps(steps, live, top, redirect)
        if steps is not None:
            return _chain_fractions(steps, down, live)
        both = live[:, :-1] & live[:, 1:]
        logr = np.zeros_like(up[:, :-1])
        with np.errstate(divide="ignore"):              # a state no step reaches (k_up = 0) has f = 0 exactly
            logr[both] = np.log(up[:, :-1][both]) - np.log(down[:, 1:][both])
        logf = np.concatenate([np.zeros((len(self.library), 1)), np.cumsum(logr, axis=1)], axis=1)
        logf = np.where(live, logf, -np.inf)
        f = np.exp(logf - logf.max(axis=1, keepdims=True))
        return f / f.sum(axis=1, keepdims=True)

    def _pe_stack(self, shape):
        """(G[s, slot] photoelectron power, A[s, slot] absorbed power on E_PH), both at G0 = 1 [eV s^-1]; 0 where absent.

        G is ``photo.photoelectron_power`` with each state's own sigma, yield and threshold (``_yield``,
        ``mol.ionisation_ev``) and ``Params.photoelectron_partition``, so it shares the charge balance's rates and the
        deposits' electrons; anions detach with partition 1.
        """
        key = ("pe", shape)
        if key not in self._arrays:
            n, m = len(self.library), len(self.zs)
            G, A = np.zeros((n, m)), np.zeros((n, m))
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    G[s, z - self.zmin], A[s, z - self.zmin] = self._pe_state(mol, z, shape)
            ks = self._kshell_stack(shape)
            if ks is not None:                      # the C 1s photo- and Auger electrons, and the absorption above E_PH
                G, A = G + ks["power"], A + ks["absorbed_hi"]
            self._arrays[key] = (G, A)
        return self._arrays[key]

    def _pe_state(self, mol, z, shape, shift=0.0, ref_shift=0.0):
        """(G, A) [eV s^-1 at G0 = 1] of charge z of ``mol``: ``_pe_stack``'s photoelectron power of the valence electrons
        and absorbed power on E_PH (the C 1s part is ``_kshell_stack``'s), its threshold z raised by ``shift`` [eV] (the
        joint chain's N_H, ``_threshold_shift``). Z >= 0: the yield moved rigidly (``_shifted_yield``), as
        ``_threshold_factors`` moves it, and the electron the excess over the shifted threshold, the measured shares read
        against the neutral's IP raised by ``ref_shift`` (``Params.photoelectron_reference`` "neutral"); the double
        ionisation keeps the intact thresholds, as the joint chain keeps its rate. The anion: the molecule with that EA
        (``_with_ea``)."""
        field1 = _unit_field(shape)
        partition = self.p.photoelectron_partition
        c = _with_ea(mol, shift) if z == -1 and shift != 0.0 else mol
        A = field1.photon_rate(state_sigma(c, z, self.p) * E_PH, E_PH)
        sigma = self._valence_sigma(c, z, shape)                 # the C 1s electrons are added by _pe_stack
        y = _yield(c, z, self.p)
        if z >= 0 and (shift != 0.0 or ref_shift != 0.0):
            y = _shifted_yield(mol, z, self.p, shift)
            ref = photoelectron_reference(mol, self.p)
            ek = photo.photoelectron_energy(E_PH, state_threshold(mol, z) + shift, partition,
                                            reference_ev=None if ref is None else ref + ref_shift)[0]
        else:
            ek = electron_energy(c, z, self.p)
        if self.p.double_ionisation != "none" and 0 <= z < max(mol.charges):
            # a double ionisation's two electrons share the excess over IP(z) + IP(z+1) as one would
            dip = double_threshold(mol, z)
            p2 = photo.double_fraction(E_PH, dip)
            ek = (1.0 - p2) * ek + p2 * photo.photoelectron_energy(
                E_PH, dip, partition, reference_ev=photoelectron_reference(mol, self.p))[0]
        G = photo.photoelectron_power(field1, sigma, y, E_PH, state_threshold(c, z), electron_energy_ev=ek)
        return G, A

    def _joint_pe(self, shape):
        """{s: (G[slot, m], A[slot, m])} [eV s^-1 at G0 = 1], m = N_H = 0 ... N_H0 + superh_levels: ``_pe_stack`` per
        N_H, each live state's valence threshold shifted as ``_threshold_factors`` shifts its rate (``_pe_state``; the
        neutral's shift at that N_H is the reference's), the C 1s part the intact state's. The joint chain's heating and
        absorbed power (``joint_state_observables``)."""
        key = ("joint_pe", shape)
        if key not in self._arrays:
            G0, A0 = self._pe_stack(shape)
            ks = self._kshell_stack(shape)
            K = int(self.p.superh_levels)
            out = {}
            for s, mol in enumerate(self.library):
                nn = mol.nh + K + 1
                G, A = np.repeat(G0[s][:, None], nn, axis=1), np.repeat(A0[s][:, None], nn, axis=1)
                for z in self._live_charges(mol, shape):
                    i = z - self.zmin
                    d = [self._threshold_shift(mol, m, z) for m in range(nn)]
                    d0 = [self._threshold_shift(mol, m, 0) if z > 0 else 0.0 for m in range(nn)]
                    memo = {}
                    for m in range(nn):
                        if d[m] == 0.0 and d0[m] == 0.0:
                            continue
                        if (d[m], d0[m]) not in memo:
                            g, a = self._pe_state(mol, z, shape, d[m], d0[m] if z > 0 else d[m])
                            if ks is not None:
                                g, a = g + ks["power"][s, i], a + ks["absorbed_hi"][s, i]
                            memo[(d[m], d0[m])] = (g, a)
                        G[i, m], A[i, m] = memo[(d[m], d0[m])]
                out[s] = (G, A)
            self._arrays[key] = out
        return self._arrays[key]

    @_in_cell
    def photoelectric_heating(self, env, f=None):
        """Gas heating by photoelectrons at ``env``: (Gamma[s] [erg s^-1 per molecule], Gamma_z[s, slot], eps[s]).

        Gamma_z = G0 f(z) int sigma Y F gamma (E - IP_z) dE over the charge fractions ``f`` [s, slot] (by default
        ``charge_matrix``'s; ``gas_rates`` passes its f_mix, clean-up topic 5a D1b),
        gamma = ``Params.photoelectron_partition`` for Z >= 0 below 13.6 eV and ``photo.photoelectron_energy`` above, and 1
        for detachment at every energy (``electron_energy``); with ``Params.detachment = "statistical"`` or ``"valence"`` the anion's electrons take the energies of
        ``statistical_detachment`` (prompt E - EA, valence the photoelectron share above
        ``anion_valence_threshold``, delayed ~0.1 eV). The top state's EUV ionisations
        (``chain_overflow``) heat the gas too, although the chain does not follow their charge. eps is the photoelectric efficiency, Gamma over
        the power the molecule absorbs on E_PH: all of it, 0.5-500 eV (0.5-13.6 eV for fields cut at the Lyman limit; from 1 eV before clean-up topic 2 E2), as
        Berné+22 and WD01 define it and as the observed I_gas / (I_PAH + I_gas) measures it (5-13.6 eV before
        2026-10-24; BT94's 6-13.6 eV convention differs).
        Recombination cooling is not subtracted here. With ``Params.hydrogen_chain = "joint"`` the sums of
        ``joint_state_observables``' weights over the joint steady state: each N_H with its own threshold (``_joint_pe``).
        """
        if self._joint_on():
            if f is not None:
                raise ValueError("photoelectric_heating takes no charge fractions with hydrogen_chain='joint'")
            gz, absorbed = np.zeros((len(self.library), len(self.zs))), np.zeros(len(self.library))
            for s, ((lo, F, *_), w) in enumerate(zip(self._joint_distributions(env), self._joint_charge_weights(env))):
                gz[s, lo:lo + F.shape[0]] = (w["heating"] * F).sum(axis=1)
                absorbed[s] = float((w["absorbed"] * F).sum())
            gamma = gz.sum(axis=1)
            return gamma, gz, np.divide(gamma, absorbed, out=np.zeros_like(gamma), where=absorbed > 0)
        G, A = self._pe_stack(self._shape(env))
        f = self.charge_matrix(env) if f is None else f
        gz = env.g0 * f * G * chemistry.EV_ERG
        gamma = gz.sum(axis=1)
        absorbed = env.g0 * (f * A).sum(axis=1) * chemistry.EV_ERG
        return gamma, gz, np.divide(gamma, absorbed, out=np.zeros_like(gamma), where=absorbed > 0)

    def _capture_energy(self, temperature_k):
        """E[s, slot]: mean kinetic energy an electron captured by each state takes from the gas [eV], kT Lambda~/J~
        of Draine & Sutin 1987 (eqs. 3.4-3.6) at the capture radius (``chemistry.disc_radius_cm``); in hot gas
        (``Params.hot_gas``) that of the captures below the stopping peak, the rest being in the passages
        (``capture_stop_factors``' energy_low)."""
        t = round(float(temperature_k), 6)
        key = ("capture_energy", t)
        if key not in self._capture:
            E = np.zeros((len(self.library), len(self.zs)))
            if self.p.hot_gas:
                self.prepare_stopping()
            for s, mol in enumerate(self.library):
                for z in mol.charges[1:]:
                    E[s, z - self.zmin] = capture_energy(mol, z, t)
                    if self.p.hot_gas:
                        E[s, z - self.zmin] *= capture_stop_factors(mol, z, t, self.p, *self._stops(mol, z))[2]
            self._capture[key] = E
        return self._capture[key]

    @_in_cell
    def recombination_cooling(self, env, f=None):
        """Gas cooling by electron capture at ``env``: (Lambda[s] [erg s^-1 per molecule], Lambda_z[s, slot]).

        Lambda_z = n_e f(z) alpha(z) <E>(z): the capture rate at the charge fractions ``f`` [s, slot] (by default
        ``charge_matrix``'s; ``gas_rates`` passes its f_mix, clean-up topic 5a D1b; BT94/DS87 capture, the
        statistical sticking on neutrals, ``Params.capture_model``) times the kinetic energy each captured electron
        takes, ``_capture_energy`` (~kT on cations, 1.5-2 kT on neutrals). For neutrals the DS87 flux-weighted
        energy is used for the stuck electrons as well (their energy-dependent sticking is not followed). With
        ``Params.hydrogen_chain = "joint"`` the sums of ``joint_state_observables``' weights over the joint steady state
        (the neutral's attachment per N_H).
        """
        if self._joint_on():
            if f is not None:
                raise ValueError("recombination_cooling takes no charge fractions with hydrogen_chain='joint'")
            lz = np.zeros((len(self.library), len(self.zs)))
            for s, ((lo, F, *_), w) in enumerate(zip(self._joint_distributions(env), self._joint_charge_weights(env))):
                lz[s, lo:lo + F.shape[0]] = (w["cooling"] * F).sum(axis=1)
            return lz.sum(axis=1), lz
        f = self.charge_matrix(env) if f is None else f
        lz = env.n_e * f * self._capture_rates(env.temperature_k) * self._capture_energy(env.temperature_k) * chemistry.EV_ERG
        return lz.sum(axis=1), lz

    @_in_cell
    def gas_rates(self, env, abundance):
        """What the PAHs give a gas network at ``env``, for ``abundance[s]`` molecules per H nucleus.

        Per H nucleus, from one steady state of ``charge_matrix``:

        - ``alpha_mn[ion]``, ``alpha_ct[ion]`` [cm^3 s^-1]: dn(X+)/dt = -(alpha_mn + alpha_ct) n(X+) n_H, mutual
          neutralisation on anions and ion-neutral reactions on neutrals (``ion_up_rate``);
        - ``alpha_ct_cations[ion]`` [cm^3 s^-1]: the same for charge transfer onto cations, in hot gas only
          (``Params.hot_gas``);
        - ``carbon_accretion`` [cm^3 s^-1]: the share of C+ + PAH0 that keeps the C (0.4, Canosa+95), within
          alpha_ct["C+"]; the rest returns C to the gas;
        - ``electron_source`` [s^-1]: electrons made by photoionisation, photodetachment and associative detachment
          minus those captured (in steady state it equals the protons emitted, ``proton_source``, minus the ion-driven
          up-flux: PAHs pass the ions' charge to electrons, and theirs to protons), plus the electrons of the passages
          that leave the library with known dz (``PassageNodes.gas_k``: the routed products and the charge-beyond ones,
          booked as the followed steps', in the chain or past its top; review 7-H, finding 1), which the chain's
          budget does not hold. The passages beyond ``impact.passage_spectrum``'s own grid free electrons not counted
          (a lower bound by their share, U48);
        - ``proton_source`` [s^-1]: protons hot ions emit (``Params.fission``; ``_proton_down`` at ``f``, and past a
          emission-limited top, ``_routed``), an H+ source. It is the chain's protons (``_chain_h_flows``) to the
          approximation of ``_proton_down``, whose deposits per molecule are on charge_matrix's f for every N_H while the
          chain's N_H0-1 ... take f_deh's, and whose past-top protons are weighted (1 - f(N_H = 0)) f_mix rather than over
          the chain's H-bearing states (clean-up topic 5a, review R2: 5.5e-4 in the translucent cell); ``carbon_ion_source`` [s^-1]: the C+ the bare skeletons emit past
          an emission-limited top (``_routed``); ``electron_overflow`` [s^-1]: the electrons freed by the steps past the
          top that the chain does not follow (the explosions and the bare skeletons' C+ emissions; ionisation events
          before 2026-11-05);
        - ``gamma_pe``, ``lambda_rec`` [erg s^-1]: photoelectric heating and recombination cooling;
        - ``lambda_coll`` [erg s^-1]: in hot gas (``Params.hot_gas``) the collisional cooling, what the thermal electrons'
          and ions' passages take from the gas: the heat they leave in the molecule (``_hot_rates`` power) and the
          ionisation work of their charge steps, IP(z) + ... + IP(z+j-1) for +j (the ejected electrons' kinetic energy
          returns to the gas), the passages leaving the library with known E* and dz included (``PassageNodes.gas_heat``
          and ``gas_k``; review 7-H, finding 1: a routing changes the molecule's fate, not what the gas spends). The
          stopped electrons' energy is here, not in ``lambda_rec`` (pahchem audit M2: it was
          1.6-112x lambda_rec for C54H18 and C216H36 at 1e5-1e7 K, and not reported). With ``env.ions`` also the
          deficits of the endothermic charge transfers onto cations (``transfer_cooling``);
        - ``f``: the charge fractions [s, slot] over ``self.zs`` (``charge_matrix``'s, the intact molecules');
          ``f_deh``: the dehydrogenated molecules' (``_charge_deh``), ``f_mix``: the two weighted by the chain,
          f(N_H0) f + (1 - f(N_H0)) f_deh, on which every charge term above is evaluated (each solve closes its own
          electron budget, so the mixture does; the dehydrogenated anions' associative detachment frees its electron
          in electron_source), ``gamma_pe`` and ``lambda_rec`` included (clean-up topic 5a, D1b: until then they stayed
          on f; the change is <= 4 % for C24H12 near its transition and <= 1e-4 for C54H18 and larger).

        - ``h2_source`` [s^-1]: the H2 the chain releases, sum_s x_s "h2" of ``hydrogenation_summary`` (photolytic H2
          only, a lower limit: no Eley-Rideal, no isomer-mediated H2); ``h_sink`` [s^-1]: the H atoms it takes less the
          neutral H atoms it releases, in steady state 2 h2_source + the protons of the chain's H-bearing states
          (``_chain_h_flows``), returned in that form (exact and >= 0; clean-up topic 5a, E1 and review R3: the difference
          of the uptake and the release cancelled where the molecules are bare). ``proton_source`` holds those protons
          (to its approximation, above).

        Do not add h2_source to an H2 formation rate that already holds the PAHs: a grain-surface rate whose surface
        integrates PAH sizes (``models/dust_chemistry/dust_h2_formation.py``, Cazaux & Tielens, depending on the size
        range it is fed), an empirical total R(H2) (Jura-type, 3e-17 cm^3 s^-1), which contains every channel, or
        BaselineModel's ``h2_formation_rate`` (``export_pah_tables.py``), which adds Eley-Rideal on super-H states.

        Not with ``Params.hydrogen_chain = "joint"`` (raises): its photo rates and captures would be the intact N_H0
        state's while f is the joint marginal, which breaks the electron budget (6 % of the capture flux in the V14
        diffuse cell; with ``Params.fission`` it raised inside ``_proton_down``). A joint version (the network's dZ
        fluxes, Eley-Rideal H2, the H sink) has no consumer: RAMSES solves the charge-averaged chain per cell since
        2026-11-24 and GSD is paused (the user's D10 of 2026-12-15; UNRESOLVED C16, topic 9).
        """
        if self._joint_on():
            raise NotImplementedError("gas_rates with hydrogen_chain='joint': its rates are the intact chain's, not the "
                                      "joint (Z, N_H) chain's; a joint version has no consumer yet (UNRESOLVED C16, "
                                      "clean-up topic 9)")
        x = np.asarray(abundance, dtype=float)
        f_int = self.charge_matrix(env)
        f_deh = self._charge_deh(env)
        f, ad_deh = f_int, np.zeros(len(self.library))
        if f_deh is not f_int:                    # the dehydrogenated molecules' share, with its associative detachment
            p = self.intact_fractions(env)[:, None]
            f = p * f_int + (1.0 - p) * f_deh
            ad_deh = (1.0 - p[:, 0]) * f_deh[:, 0] * ASSOCIATIVE_DETACHMENT * env.n_h
        k_up = self._stack(self._shape(env))
        photo_up = env.g0 * k_up
        photo_up[:, -1] = 0.0
        tops = np.array([max(m.charges) - self.zmin for m in self.library])
        photo_up[np.arange(len(self.library)), tops] = 0.0                     # no chain step out of the top state
        steps = self._jump_rates(env, env.g0 * k_up)
        if steps is not None:
            # a +j step frees j electrons; the steps past the top leave the chain (chain_overflow)
            live = self._live(self._shape(env))
            photo_up = sum(j * np.where(_lands(live, j), k, 0.0) for j, k in enumerate(steps, start=1))
        if self.zmin == -1:
            photo_up[:, 0] += anion_associative_detachment(self.p) * env.n_h   # it frees an electron too
        capture = self._capture_rates(env.temperature_k) * env.n_e
        alpha_mn, alpha_ct, alpha_cat = {}, {}, {}
        for ion, _ in getattr(env, "ions", ()):
            unit = replace(env, ions=((ion, 1.0),))
            mn = np.array([f[s, -1 - self.zmin] * ion_up_rate(m, -1, unit, self.p) if -1 in m.charges else 0.0
                           for s, m in enumerate(self.library)])
            ct = np.array([f[s, 0 - self.zmin] * ion_up_rate(m, 0, unit, self.p) if 1 in m.charges else 0.0
                           for s, m in enumerate(self.library)])
            cat = np.array([sum(f[s, z - self.zmin] * ion_up_rate(m, z, unit, self.p) for z in m.charges if z >= 1)
                            for s, m in enumerate(self.library)])
            alpha_mn[ion], alpha_ct[ion], alpha_cat[ion] = float(x @ mn), float(x @ ct), float(x @ cat)
        gamma = self.photoelectric_heating(env, f)[0]
        lam = self.recombination_cooling(env, f)[0]
        protons = (f * self._proton_down(env, f_int)).sum(axis=1) if self.p.fission else np.zeros(len(self.library))
        # the steps past the top: the H-bearing share of an emission-limited top's lands on it (``_routed``), freeing its
        # electrons and emitting its charges past the top as protons; the rest leave the chain (chain_overflow)
        routed = self._routed()
        stay = np.where(routed, 1.0 - self._bare_share(env), 0.0) if routed.any() else np.zeros(len(self.library))
        freed = (f * self._past_top(env, env.g0 * k_up)[2]).sum(axis=1)
        past = (f * self._past_top(env, self._single_up(env))[1]).sum(axis=1)
        protons = protons + stay * past
        cplus = np.where(routed, 1.0 - stay, 0.0) * past          # the bare skeleton's C+, one per charge past the top
        # the passages the molecule's books send beyond but the gas's keep (``PassageNodes.gas_k``; review 7-H, 1): their
        # electrons as the followed steps', in the chain or past its top (stay of those in electron_source, the rest in
        # electron_overflow)
        gas_in, gas_past = np.zeros(len(self.library)), np.zeros(len(self.library))
        ps = self._passages(env)
        if ps is not None and ps["gas_k"].any():
            live = self._live(self._shape(env))
            for j in range(1, ps["gas_k"].shape[0]):
                lands = _lands(live, j)
                gas_in += (f * j * np.where(lands, ps["gas_k"][j], 0.0)).sum(axis=1)
                gas_past += (f * j * np.where(lands, 0.0, ps["gas_k"][j])).sum(axis=1)
        lam_coll = np.zeros(len(self.library))
        hot = self._hot_rates(env)
        if hot is not None:
            work = np.zeros_like(f)
            for s_, mol in enumerate(self.library):
                for z in mol.charges:
                    i = z - self.zmin
                    cum = np.cumsum([_ladder_ip(mol, z + q) for q in range(hot["gas_k"].shape[0] - 1)])
                    work[s_, i] = float(hot["k"][:, s_, i] @ cum[:hot["k"].shape[0]] + hot["gas_k"][1:, s_, i] @ cum)
            cool = np.zeros_like(f)
            for s_, mol in enumerate(self.library):
                for z in mol.charges:
                    cool[s_, z - self.zmin] = transfer_cooling(mol, z, env, self.p)
            lam_coll = (f * (hot["power"] + hot["gas_heat"] + work + cool)).sum(axis=1) * chemistry.EV_ERG
        flows = self._chain_h_flows(env)
        return {"alpha_mn": alpha_mn, "alpha_ct": alpha_ct, "alpha_ct_cations": alpha_cat, "proton_source": float(x @ protons),
                "h2_source": float(x @ flows["h2"]), "h_sink": float(x @ (2.0 * flows["h2"] + flows["protons"])),
                "carbon_accretion": 0.4 * alpha_ct.get("C+", 0.0),
                "electron_source": float(x @ ((f * photo_up).sum(axis=1) - (f * capture).sum(axis=1) + stay * freed + ad_deh
                                              + gas_in + stay * gas_past)),
                "electron_overflow": float(x @ ((1.0 - stay) * (freed + gas_past))), "carbon_ion_source": float(x @ cplus),
                "gamma_pe": float(x @ gamma), "lambda_rec": float(x @ lam), "lambda_coll": float(x @ lam_coll), "f": f_int,
                "f_deh": f_deh, "f_mix": f}

    # -- the bare skeleton and destruction ---------------------------------------------------------------------------
    def prepare_bare(self, shape, workers=None):
        """``bare_loss_table`` of every live state under ``shape``: from memory, the disk cache (``cache_dir``/bare) or
        computed in parallel."""
        todo = []
        for mol in self.library:
            for z in self._live_charges(mol, shape):
                ck = ("bare", shape, z, self.de_cm, self.e_max_cm, self.p)
                if ck in mol._cache:
                    continue
                inp = _bare_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p)
                f = None if self.cache_dir is None else self.cache_dir / "bare" / f"{_bare_key(inp)}.npz"
                if f is not None and f.exists():
                    with np.load(f) as d:
                        mol._cache[ck] = {c: d[c] for c in d.files}
                else:
                    todo.append((mol, ck, f, inp))
        workers = default_workers(workers)

        def keep(t, r):
            mol, ck, f, _ = t
            mol._cache[ck] = r
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez(tmp, **r)
                os.replace(tmp, f)
        if workers > 1 and len(todo) > 2:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=workers) as ex:
                for t, r in zip(todo, ex.map(_build_bare, [t[3] for t in todo])):
                    keep(t, r)
        else:
            for t in todo:
                keep(t, bare_loss_table(**t[3]))

    def _bare_stack(self, shape):
        """{channel: [s, slot, K_H_G0_GRID]}: the bare skeletons' photon-driven destruction rates (``bare_loss_table``),
        0 where a molecule lacks the channel or the state is not live."""
        key = ("bare", shape)
        if key not in self._arrays:
            self.prepare_bare(shape)
            out = {}
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    for c, v in mol._cache[("bare", shape, z, self.de_cm, self.e_max_cm, self.p)].items():
                        out.setdefault(c, np.zeros((len(self.library), len(self.zs), K_H_G0_GRID.size)))[s, z - self.zmin] = v
            self._arrays[key] = out
        return self._arrays[key]

    def prepare_deep(self, shape, workers=None):
        """``deep_c2h2_table`` of every live state with deep C2H2 members (``deep_c2h2_members``) under ``shape``: from
        memory, the disk cache (``cache_dir``/deep_c2h2) or computed in parallel. Built only when the C2H2 losses are asked
        for (``loss_rates``, ``destruction_rates``, ``joint_state_observables``)."""
        todo = []
        for mol in self.library:
            for z in self._live_charges(mol, shape):
                ck = ("deep_c2h2", shape, z, self.de_cm, self.e_max_cm, self.p)
                if ck in mol._cache or not deep_c2h2_members(mol, z, self.p):
                    continue
                inp = _deep_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p)
                f = None if self.cache_dir is None else self.cache_dir / "deep_c2h2" / f"{_deep_key(inp)}.npz"
                if f is not None and f.exists():
                    with np.load(f) as d:
                        mol._cache[ck] = d["k"]
                else:
                    todo.append((mol, ck, f, inp))

        def keep(t, r):
            mol, ck, f, _ = t
            mol._cache[ck] = r
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez(tmp, k=r)
                os.replace(tmp, f)
        workers = default_workers(workers)
        if workers > 1 and len(todo) > 2:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=workers) as ex:
                for t, r in zip(todo, ex.map(_build_deep, [t[3] for t in todo])):
                    keep(t, r)
        else:
            for t in todo:
                keep(t, deep_c2h2_table(**t[3]))

    def _deep_c2h2(self, env):
        """[k[slot, N_H]] [s^-1 per molecule in the state], N_H = 0 ... N_H0, of every molecule at ``env``'s G0: the deep
        members' C2H2 loss (``deep_c2h2_table``, interpolated in G0), 0 elsewhere (N_H = 0, 1, the ladder's N_H0 ...
        N_H0 - 3, z <= 0, and skeletons without a C2H2 channel: pericondensed ones only with ``Params.c2h2_peri=None``,
        since clean-up topic 6, E2)."""
        shape = self._shape(env)
        key = ("deep_c2h2", shape)
        if key not in self._arrays:
            self.prepare_deep(shape)
            tabs = []
            for mol in self.library:
                t = np.zeros((len(self.zs), mol.nh + 1, g0_nodes(shape).size))
                for z in self._live_charges(mol, shape):
                    members = deep_c2h2_members(mol, z, self.p)
                    if members:
                        t[z - self.zmin, list(members)] = mol._cache[("deep_c2h2", shape, z, self.de_cm, self.e_max_cm,
                                                                      self.p)]
                tabs.append(t)
            self._arrays[key] = tabs
        return [self._interp_g0(t, env.g0, shape) for t in self._arrays[key]]

    def _flow_energies(self, mol, z, which):
        """(energies [eV], weights rows or None) of the deposits of response set ``which`` of state z (``_response_inputs``)."""
        key = ("flow_energies", id(mol), z, which)
        if key not in self._arrays:
            inp = _response_inputs(mol, z, self.de_cm, self.e_max_cm, self.p, which)
            self._arrays[key] = (np.asarray(inp[6], dtype=float), inp[7] if len(inp) > 7 else None)
        return self._arrays[key]

    @_in_cell
    def destruction_rates(self, env):
        """Per molecule at ``env``: the ways it leaves the library [s^-1] and their books. The chain is quasi-static:
        these are slow leaks from its steady state.

        ============== ================================================================================== ===============
        key            what                                                                               C per event
        ============== ================================================================================== ===============
        "fold", "C",   the bare skeleton's destruction channels (``bare_channels``): its share            the channel's
        "C2", "C3",    f(N_H = 0) of the chain on the dehydrogenated charge fractions ``_charge_deh``,    own count, per
        ...            photon-driven from ``_bare_stack`` and after the deposits the tables do not hold   molecule
                       (``bare_event_yields``)
        "C2H2"         ``loss_rates``                                                                     2
        "explosions"   ``chain_overflow`` past a thermodynamic or fracture top                            N_C
        "Cp"           ``chain_overflow`` past an emission-limited top (``_routed``): the bare            (in Cp_atoms)
                       skeleton's C+ emissions
        "cr_beyond"    ``cr_beyond``                                                                      see below
        "hot_beyond"   ``hot_beyond``                                                                     see below
        "knockout"     thermal ions' C knock-outs (``_hot_rates``)                                        1
        "Cp_atoms"     the C+ ions "Cp" emits, one per charge past the top [C s^-1]; not an event         1 per ion
        "events"       the sum of the event keys above (not "Cp_atoms"): the rate of leaving the library
        "carbon"       the C atoms lost per second, the events times their counts [C s^-1]
        ============== ================================================================================== ===============

        An event is the molecule leaving the library, so its lifetime is 1 / "events"; "carbon" is in C s^-1 (clean-up
        topic 7, H1, closing U43 on this definition). Micelotta's criteria are conversions for comparisons only: the
        time to lose a share f of the carbon, tau = f N_C / "carbon", with f = 1/3 for MJT11 (``impact.lifetime_yr``)
        and 2/3 for MJT10b; MJT10b's tau_0 = N_C / (dN_C/dt) at the start, while a loss rate proportional to the carbon
        left takes ln 3 tau_0 to lose 2/3 of it.

        "cr_beyond" and "hot_beyond" hold the passages beyond the grid (E* past HEAT_NODES_EV's top, more than CR_DZ_MAX
        charges), N_C carbon each, an upper bound (clean-up topic 7, H3, the user's D3: FragmentationChain's C_FC is
        >= N_C / 2 over them, 106-138 C for C24-C96 at 320 eV-5 keV, A3(ii)), and the products inside it that
        ``Params.passage_multifragmentation`` destroys (H2), min(N_C, C_FC(E*)) carbon per product under
        "fragmentation_chain" (N_C under "chabot20"; ``_beyond_carbon``). The default "grid_top" routes none, so a
        product inside the grid (E* <= 320 eV) is one cascade with one loss, an underestimate above ~50 eV; the routing
        is under study (UNRESOLVED U49), and FragmentationChain's channels are Micelotta's comparison set, not topic 6's
        barriers. Known limits: FragmentationChain's carbon
        channel is not depleted (C_FC passes N_C), it and Chabot's line differ by 1e2-1e6 for N_C >= 54 in hot gas, and
        on C216H36 74 % of the cosmic rays' beyond passages leave by charge (dz > 15), not by E*.

        ``_destruction_parts`` gives the keys up to "Cp_atoms", ``_destruction_books`` "events" and "carbon" (clean-up
        topic 6, H1; shared with the joint chain). With ``Params.hydrogen_chain = "joint"``: the sums of
        ``joint_state_observables``' weights over the joint steady state (the bare skeleton's own charge shares
        f(Z, N_H = 0), each deposit in its source state's share)."""
        if self._joint_on():
            W = self._joint_weights(env, bare=True)
            return self._joint_sums(W, env, [k for k in W[0] if k not in ("Hp", "h2")])
        out = self._destruction_parts(env)
        channels = [c for c in out if c not in DESTRUCTION_LEAVES + ("Cp_atoms",)]
        out["events"], out["carbon"] = self._destruction_books(out, channels, self._nc_lost(channels), self.nc,
                                                               self._beyond_carbon(env))
        return out

    @_in_cell
    def _destruction_parts(self, env):
        """``destruction_rates``' keys up to "Cp_atoms" on the charge-averaged chain (the table there), without the books."""
        shape = self._shape(env)
        f = self.charge_matrix(env)
        f_deh = self._charge_deh(env)     # the bare skeleton is a dehydrogenated member (review S4: before, on f)
        p0 = np.array([float(c[0]) for c in self._chain_distributions(env)])
        out = {}
        for c, tab in self._bare_stack(shape).items():
            out[c] = p0 * np.einsum("sz,sz->s", f_deh, self._interp_g0(tab, env.g0, shape))
        flows = [fl for fl in self._deposit_flows(env, f_deh)
                 if p0[fl[0]] > 0.0 and (fl[2] != "rec" or self.p.recombination_dissociation)]
        top = {}       # one loss grid per molecule, to its largest deposit: a yield depends on the bins below it only
        for s, z, which, *_ in flows:
            energies, _ = self._flow_energies(self.library[s], z, which)
            top[s] = max(top.get(s, LOSS_E_MAX_EV), float(energies.max()) + 5.0)
        for s, z, which, idx, rate, _ in flows:
            mol = self.library[s]
            sp = bare_species(mol, z)
            energies, W = self._flow_energies(mol, z, which)
            e_cl, Y = bare_event_yields(sp.freqs_cm, _einstein_a(sp, self.p), bare_channels(mol, self.p), top[s],
                                         bare_rf_levels(self.p))
            for c, y in Y.items():
                p = np.interp(energies * dos.CM_PER_EV, e_cl, y)
                pe = float(W[idx] @ p) if W is not None else float(p[idx])
                out.setdefault(c, np.zeros(len(self.library)))[s] += rate * p0[s] * pe
        out["C2H2"] = self.loss_rates(env)["C2H2"]
        boom, routed = self.chain_overflow(env, destruction=True), self._routed()
        out["explosions"] = np.where(routed, 0.0, boom)
        out["Cp"] = np.where(routed, boom, 0.0)            # past an emission-limited top, the bare skeleton's C+
        out["cr_beyond"] = self.cr_beyond(env)
        out["hot_beyond"] = self.hot_beyond(env)
        hot = self._hot_rates(env)
        out["knockout"] = (f * hot["knockout_c"]).sum(axis=1) if hot is not None else np.zeros(len(self.library))
        # one C+ per charge carried past the top (a +j step from below can carry more than one)
        out["Cp_atoms"] = (np.where(routed, p0 * (f_deh * self._past_top(env, self._single_up(env))[1]).sum(axis=1), 0.0)
                           if routed.any() else np.zeros(len(self.library)))
        return out

    @staticmethod
    def _destruction_books(parts, channels, nc_lost, nc, beyond_carbon):
        """("events", "carbon") of ``destruction_rates`` from its ``parts`` (per molecule, or per joint state):
        ``channels`` the bare skeleton's channel names, ``nc_lost`` {name: C atoms per event}, ``nc`` N_C (arrays over
        the library, or one molecule's numbers) and ``beyond_carbon`` the carbon of "cr_beyond" + "hot_beyond"
        [C s^-1] (``_beyond_carbon``). The carbon per event of the table in ``destruction_rates``."""
        events = sum((parts[c] for c in list(channels) + list(DESTRUCTION_LEAVES)), 0.0)
        carbon = sum((nc_lost.get(c, 0) * parts[c] for c in channels), 0.0) + 2.0 * parts["C2H2"] + parts["knockout"] \
            + nc * parts["explosions"] + beyond_carbon + parts["Cp_atoms"]
        return events, carbon

    @_in_cell
    def loss_rates(self, env):
        """{"C2H2": C2H2 losses, "Hp": proton emissions} [s^-1 per molecule] at ``env``.

        - "C2H2": the loss tables at its G0 and the deposits (``_deposit_losses``; N_H0's on ``charge_matrix``'s
          fractions, the others on ``_charge_deh``'s), weighted over charge and the emitting hydrogenation states
          N_H0 ... N_H0-3 (``emission_weights``), plus the deep members N_H = 2 ... N_H0-4 on their own tables
          (``_deep_c2h2_losses``; clean-up topic 6, B1). N_H = 1 and the bare skeleton lose none. A C2H2 loss destroys
          the molecule as the library holds it (C_{N-2}H_{N_H-2} is another).
        - "Hp": every proton the chain emits, ``_chain_h_flows``' "protons" (the tables' and the deposits' of every
          H-bearing state, the states past N_H0-3 on the chain's mapping, and those past an emission-limited top), the
          quantity the joint chain returns too (clean-up topic 6, C1; until then the emitting states' tables and deposits
          only, 2.6e-29 instead of 1.6e-15 s^-1 for C22H14 at G0 1e4).

        With ``Params.hydrogen_chain = "joint"`` each deposit's losses are taken in its source state's own share
        (``_joint_weights``), not in the product of the charge and hydrogenation marginals, and "Hp" is the network's
        proton flux."""
        if self._joint_on():
            return self._joint_sums(self._joint_weights(env, bare=False), env, ("C2H2", "Hp"))
        W = self.emission_weights(env)
        shape = self._shape(env)
        tab_c = self._ladders(shape)[2]
        dlc = self._deposit_losses(env)[2]
        if self._two_solves(env):         # N_H0-1 ... on their own charge fractions, as emission_weights (review S4)
            dc = self._deposit_losses(env, self._charge_deh(env))[2]
            dlc = np.concatenate([dlc[:, :1], dc[:, 1:]], axis=1)
        h = W.sum(axis=1)
        c2h2 = np.einsum("szk,szk->s", W, self._interp_g0(tab_c, env.g0, shape)) + (h * dlc).sum(axis=1)
        if self.dehydrogenated_emission:
            c2h2 = c2h2 + self._deep_c2h2_losses(env, dlc)
        return {"C2H2": c2h2, "Hp": self._chain_h_flows(env)["protons"]}

    def _deep_c2h2_losses(self, env, dlc):
        """[s] [s^-1 per molecule]: the C2H2 losses of the deep members N_H = 2 ... N_H0 - 4 (``deep_c2h2_members``) of the
        charge-averaged chain, sum_N_H f(N_H) [sum_z f_deh(z) k(z, N_H) + the deposits'] (clean-up topic 6, B1, the
        user's D1 with A3(i)'s explicit tables: until then none, so that C32H18 (535) lived 2.1 yr at G0 316 and 2300 yr
        at G0 3160). k: each member's own table (``deep_c2h2_table``). The deposits the tables do not hold take the
        same-parity N_H0 - 2 / N_H0 - 3 member's response (``dlc``, per molecule; the responses hold N_H0 ... N_H0 - 3
        only): the remaining mapping (U44)."""
        out = np.zeros(len(self.library))
        members = [np.array(deep_c2h2_members(m, max(m.charges), self.p), dtype=int) for m in self.library]
        if not any(m.size for m in members):
            return out
        f_deh = self._charge_deh(env)
        deep = self._deep_c2h2(env)
        for s, (p, mol) in enumerate(zip(self._chain_distributions(env), self.library)):
            m = members[s]
            if m.size == 0:
                continue
            ref = np.where((mol.nh - 2) % 2 == m % 2, 2, 3)
            out[s] = float(np.asarray(p)[m] @ (f_deh[s] @ deep[s][:, m] + dlc[s, ref]))
        return out

    def _nc_lost(self, names):
        """{name: [s]}: the C atoms each molecule loses per event of its bare skeleton's channel ``name``
        (``bare_channels`` of that molecule; 0 where it lacks the channel or the name is no channel), clean-up topic 6,
        C3 (until then one dictionary over the library, right only while a name means one carbon count everywhere)."""
        own = [{name: n for name, n, *_ in bare_channels(m, self.p)} for m in self.library]
        return {c: np.array([float(d.get(c, 0)) for d in own]) for c in names}

    @_in_cell
    def chain_overflow(self, env, destruction=False):
        """Steps out of each molecule's ladder that the chain does not hold [s^-1 per molecule]: the ionisations, and the
        ions' charge transfers (counted since 2026-11-05, pahchem audit m10), that land past the top state
        (``_past_top``). With ``Params.charge_ladder = "cold_limit"`` the molecule leaves the library: all of them are
        Coulomb explosions ("explosions" of ``destruction_rates``), or past an emission-limited top (``_routed``) only the
        bare skeleton's share f(N_H = 0) leaves, by C+ emission ("Cp"), the H-bearing rest emitting protons and staying.
        With "library", EUV photons above Y_UNITY_EV out of the library's top charge, a truncation that is harmless where
        it is small against the chain's rates.

        ``destruction`` (``destruction_rates``; clean-up topic 6, C2): the steps on the charge fractions of the states that
        take them, as "Cp_atoms" and the bare tables do: past an emission-limited top f(N_H = 0) on ``_charge_deh``'s
        fractions; past any other top the intact share on ``charge_matrix``'s and the dehydrogenated rest on
        ``_charge_deh``'s (``gas_rates``' f_mix). Until then both on ``charge_matrix``'s, so that "Cp_atoms" >= "Cp" could
        fail where the two solves differ. Without it (the diagnostics) ``charge_matrix``'s, as before; the two agree
        wherever ``_two_solves`` is False."""
        if self._joint_on():                     # the steps the joint network drops, over its states (_joint_build)
            return np.array([float((dropped * F).sum()) for _, F, _, dropped in self._joint_distributions(env)])
        f = self.charge_matrix(env)
        past = self._past_top(env, self._single_up(env))[0]
        routed = self._routed()
        f_deh = self._charge_deh(env) if destruction else f
        if f_deh is f:
            rate = (f * past).sum(axis=1)
            if routed.any():
                rate = np.where(routed, self._bare_share(env) * rate, rate)
            return rate
        p = self.intact_fractions(env)[:, None]
        rate = ((p * f + (1.0 - p) * f_deh) * past).sum(axis=1)
        if routed.any():
            rate = np.where(routed, self._bare_share(env) * (f_deh * past).sum(axis=1), rate)
        return rate

    @_in_cell
    def _bare_share(self, env):
        """p0[s]: the bare skeleton's share f(N_H = 0) of each molecule's hydrogenation chain at ``env``."""
        return np.array([float(c[0]) for c in self._chain_distributions(env)])

    def map_cells(self, envs, what=MAP_CELL_QUANTITIES, workers=None, start_method=None):
        """[{name: self.name(env)} for env in envs], ``name`` over ``what`` (a subset of MAP_CELL_QUANTITIES), the cells
        shared out in contiguous chunks to a pool of ``default_workers(workers)`` processes (clean-up topic 9, D3); one
        worker or one cell runs here. Each worker builds the bases its cells need, through the disk cache
        (``cache_dir``) when there is one, so give a population a cache before pooling; order the cells by field shape
        so that a worker's chunk reuses its memos. With the "fork" start method (``start_method``, else
        multiprocessing's default: "fork" on Linux before Python 3.14, "spawn" on macOS) the workers inherit this
        population and its memos; with "spawn" or "forkserver" each builds a fresh one from the constructor's arguments
        and rebuilds the memos it needs. The workers' bases run serially inside them ($CALIMA_WORKERS = 1). The
        results equal the serial calls bitwise; this population's memos do not learn the pooled cells."""
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        envs, what = list(envs), tuple(what)
        bad = [w for w in what if w not in MAP_CELL_QUANTITIES]
        if bad:
            raise ValueError(f"map_cells computes {MAP_CELL_QUANTITIES}, not {bad}")
        workers = min(default_workers(workers), len(envs))
        if workers <= 1:
            return [{w: getattr(self, w)(env) for w in what} for env in envs]
        ctx = mp.get_context(start_method)
        global _MAP_POP
        _MAP_POP = self                                    # what forked workers inherit
        spec = None if ctx.get_start_method() == "fork" else self._spec
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_map_init,
                                     initargs=(spec,)) as ex:
                return list(ex.map(_map_cell, envs, [what] * len(envs), chunksize=-(-len(envs) // workers)))
        finally:
            _MAP_POP = None

    @_in_cell
    def band_fluxes(self, env):
        """(F[s, b] band power per molecule, weighted over charge and hydrogenation (``emission_weights``),
        {name: {Z: f}}) for the whole library."""
        f = self.charge_matrix(env)
        W = self.emission_weights(env)
        self._warn_nonemitting(env, W)
        F = env.g0 * np.einsum("szk,szkb->sb", W, self._hydrogenation_bands(self._shape(env)))
        F = F + self._deposit_bands_any(env, W)              # captures at their actual rate, the Auger excitation
        F = F + self._deep_bands(env)                        # the states below the ladder (clean-up topic 8, F1)
        F = F + self.superh_bands(env)                       # the super-H states at shifted thresholds (M2)
        fz = {m.name: {z: float(f[s, z - self.zmin]) for z in m.charges} for s, m in enumerate(self.library)}
        return F, fz

    def state_spectra(self, shape, nu_cm, fwhm_cm=None, shift_cm=None):
        """S[s, slot, i]: IR power per cm^-1 of every state at G0 = 1 on ``nu_cm``: fixed Lorentzians of ``fwhm_cm``
        and ``shift_cm`` (``emission.spectrum``; a missing one takes 15 or -15) if either is given, else the
        population's band convention (legacy: 15 / -15)."""
        nu = np.asarray(nu_cm, dtype=float)
        conv = self.band_convention if fwhm_cm is None and shift_cm is None else None
        key = ("spectra", shape, hashlib.sha1(nu.tobytes()).hexdigest(), fwhm_cm, shift_cm, conv)
        if key not in self._arrays:
            self.prepare(shape)
            S = np.zeros((len(self.library), len(self.zs), nu.size))
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    b = self.basis(mol, z, shape)
                    S[s, z - self.zmin] = sum(self._line_spectrum(mol, z, shape, f_, e_, nu, fwhm_cm, shift_cm)
                                              for f_, e_ in self._member_modes(b)[0])
            self._arrays[key] = S
        return self._arrays[key]

    def hydrogenation_state_spectra(self, shape, nu_cm, fwhm_cm=None, shift_cm=None, band_shape=None):
        """``StateSpectra``: IR power per cm^-1 of N_H0 - k of every live state with modes at G0 = 1 (``state_spectra``
        per k; the dehydrogenated states take the emission-temperature shares of N_H0, under the joint chain at their own
        threshold shift, M2); with ``band_shape``
        (``spectral_fit.BandShape``) that shape's profiles, as ``deposit_spectra`` (clean-up topic 8, C5)."""

        nu = np.asarray(nu_cm, dtype=float)
        conv = self.band_convention if fwhm_cm is None and shift_cm is None and band_shape is None else None
        key = ("hspectra", shape, hashlib.sha1(nu.tobytes()).hexdigest(), fwhm_cm, shift_cm, conv, band_shape)
        if key not in self._arrays:
            self.prepare(shape)
            if conv is not None and conv.kind == "tdep":
                self.prepare_temperature_shares(shape)
            # each state's rows (N_H0 - k with modes) stored on disk under its basis and shares keys (clean-up topic 9,
            # D1; ``_stored_rows``), the missing ones built in a pool
            todo, index = [], []
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    ds = self._member_shifts(mol, z)
                    ks, rows = [], []
                    for k, modes in enumerate(self._member_modes(self.basis(mol, z, shape))):
                        if modes:
                            w_ = self._row_shares(mol, z, shape, fwhm_cm, shift_cm, band_shape, ds[k])
                            rows.append([(f_, e_, w_) for f_, e_ in modes])
                            ks.append(k)
                    if not ks:
                        continue
                    index += [(s, z - self.zmin, k) for k in ks]
                    f = None if self.cache_dir is None else self._spectra_file(
                        "hstate", self._row_keys(mol, z, shape, sorted(set(ds[k] for k in ks)), fwhm_cm, shift_cm,
                                                 band_shape) + (tuple(ks),), nu, fwhm_cm, shift_cm, band_shape)
                    todo.append(((s, z), f, (rows, nu, self.band_convention, mol.nc, z, fwhm_cm, shift_cm, band_shape)))
            got = self._stored_rows(todo)
            R = [got[tag] for tag, _, _ in todo]
            s_, slot, k_ = np.array(index, dtype=np.int64).reshape(-1, 3).T
            self._arrays[key] = StateSpectra(np.concatenate(R) if R else np.zeros((0, nu.size)), s_, slot, k_,
                                             len(self.library))
        return self._arrays[key]

    @_in_cell
    def spectra(self, env, nu_cm, **profile):
        """P[s, i]: the spectrum of every molecule, its charge and hydrogenation states at ``env`` (weighted by
        ``emission_weights``) [cm^-1 s^-1 per cm^-1]."""
        S = self.hydrogenation_state_spectra(self._shape(env), nu_cm, **profile)
        W = self.emission_weights(env)
        self._warn_nonemitting(env, W)
        dep = (self.joint_deposit_spectra(env, nu_cm, **profile) if self._joint_on()
               else self.deposit_spectra(env, nu_cm, **profile))
        return env.g0 * S.combine(W) + dep + self.deep_spectra(env, nu_cm, **profile) + self.superh_spectra(env, nu_cm,
                                                                                                           **profile)

    @_in_cell
    def state_band_fluxes(self, mol, z, env):
        """Band power per molecule of charge z [cm^-1 s^-1], one value per band."""
        mol = self._own(mol)
        b = self.basis(mol, z, self._shape(env))
        return env.g0 * sum(e_ @ self._window_matrix(mol, z, self._shape(env), f_) for f_, e_ in self._member_modes(b)[0])

    def _interp_g0(self, table, g0, shape=None):
        """Interpolation of rate tables (..., nodes) at ``g0`` by a monotone cubic in (ln G0, ln k) (PCHIP; log-log linear
        until clean-up topic 9, F1), the nodes ``g0_nodes(shape)`` (K_H_G0_GRID without a shape). Below the grid (shielded and dark gas, where cosmic rays matter) each rate continues its first interval's
        log-log slope: 1 where single photons dominate at G0 = 1, up to 2.02 where two photons do (large PAHs, 2026-11-04
        tables), whose single-photon floor below is then not followed. At G0 = 0 (a dark cloud, cosmic rays only) every
        rate is 0, that continuation's limit. A Draine shape with old stars has nodes around its cells' G0
        (``g0_nodes``), so they need no extrapolation."""
        nodes = K_H_G0_GRID if shape is None else g0_nodes(shape)
        if not 0.0 <= g0 <= nodes[-1]:
            why = "" if nodes is K_H_G0_GRID else (f": this Draine shape's nodes hold its cells with optical_isrf <= "
                                                   f"OLD_STARS_NODE_MAX ({OLD_STARS_NODE_MAX:g}), not {shape[1] * g0:g}")
            raise ValueError(f"G0 {g0:g} outside [0, {nodes[-1]:g}] of the k_H table{why}")
        if g0 == 0.0:                                    # no photons: their rates vanish (the fission default's
            return np.zeros(np.shape(table)[:-1])        # proton emission reads them in every charge solve)
        lt = np.log(np.maximum(table, 1e-300))
        if g0 < nodes[0]:
            slope = (lt[..., 1] - lt[..., 0]) / (np.log(nodes[1]) - np.log(nodes[0]))
            out = np.exp(lt[..., 0] + slope * (np.log(g0) - np.log(nodes[0])))
            return np.where(table[..., 0] == 0.0, 0.0, out)
        from scipy.interpolate import PchipInterpolator

        x = np.log(g0)
        i = max(min(np.searchsorted(np.log(nodes), x), nodes.size - 1), 1)
        # monotone cubic (PCHIP) in (ln G0, ln k) on the nodes (clean-up topic 9, F1, the user's D3): the chord of the
        # log-log line was biased high in the single -> multiphoton crossover, up to +4.9 % at the midpoints of the 160
        # tables checked; PCHIP 0.92 %. It keeps monotone tables monotone and passes through the nodes.
        out = np.exp(PchipInterpolator(np.log(nodes), lt, axis=-1)(x))
        # a rate that is 0 at both nodes stays 0, not 1e-300: no photon deposits (X-rays only), whose tiny floor would
        # make the hydrogenation chain's rate ratios overflow
        return np.where((table[..., i - 1] == 0.0) & (table[..., i] == 0.0), 0.0, out)

    @_in_cell
    def intact_fractions(self, env):
        """f(N_H0) of every molecule at ``env`` (module docstring, Hydrogenation). With ``Params.hydrogen_chain = "joint"``
        the share at N_H0 alone: the super-hydrogenated states are not in it, while ``hydrogenation_fractions`` folds
        them into k = 0 (they emit as the parent)."""
        return np.array([p[mol.nh] for p, mol in zip(self._chain_distributions(env), self.library)])

    @_in_cell
    def _addition_rates(self, env, anions=True):
        """H addition rate of every state [s^-1], (s, slot): ``Params.addition_cation`` n(H) for cations (1.4 +- 0.7e-10,
        Betts+06 coronene+ at 298 K, held flat in T, size and N_H; Montillaud+13 scale it by y/x and take 5e-11 for odd
        states), 0.07 of the geometric rate (35.7 A^2 x N_C / 24, ``chemistry.cross_section_rate``) times
        ``Params.addition_neutral_scale`` for the rest (anions none with ``anions=False``: the joint chain's dehydrogenated
        anions, which take associative detachment alone, clean-up topic 5a D1 and 5b B1; the charge-averaged chain
        replaces the anion's entry with associative detachment itself, ``_chain_terms``). The 0.07 is
        Andrews+16 p. 10's assumption, Demarais's 7 % of the Langevin rate for cations transferred to the geometric rate:
        nothing is measured for H + a neutral (dehydrogenated) PAH (films: 0.7-13 A^2 per molecule, Thrower+12, Mennella+12,
        against 2.5 here; Montillaud+13 0, or 3e-13 / 3e-11). Params has the sources (clean-up topic 5a, B2)."""
        z = np.array(self.zs)[None, :]
        neutral = 0.07 * self.p.addition_neutral_scale * chemistry.cross_section_rate(
            env.temperature_k, CORONENE_GEOMETRIC_A2 * self.nc[:, None] / 24.0)
        out = np.where(z > 0, self.p.addition_cation, neutral) * env.n_h
        return out if anions else np.where(z < 0, 0.0, out)

    @_in_cell
    def _chain_terms(self, env, f=None, deposit_losses=None, f_deh=None, protons=False, f_deh_k=None):
        """(lh[s, k], lh2[s, k], k_add[s], per_mol[s], per_h[s]): the rates of the charge-averaged hydrogenation chain of
        every molecule (``_chain_rates`` maps them onto N_H = 0 ... N_H0): the H loss (protons included) and H2 loss of
        N_H0 ... N_H0-3 from the photon tables and the deposits (``deposit_losses``, by default ``_deposit_losses`` at
        ``f``), the H addition below N_H0, and the H losses of every H-bearing state per molecule and per H atom. The
        intact molecule's (lh[:, 0], lh2[:, 0]) are averaged over the charge fractions ``f`` (``charge_matrix``'s by
        default), the dehydrogenated ones' over ``f_deh`` (``_charge_deh``'s by default; with ``f`` given, ``f`` itself
        unless ``_two_solves``, which then needs both): their losses with their own deposits (``_deposit_losses`` at
        ``f_deh``), the addition, per_mol and per_h (the intact molecule's difference in the last two is in lh[:, 0]).

        The addition of anions is associative detachment alone, ``ASSOCIATIVE_DETACHMENT`` n(H) (Demarais+12, measured on
        dehydrogenated anions; clean-up topic 5a, D1, under both ``Params.associative_detachment``): the chain adds H
        below N_H0 only. ``Params.anion_h_addition`` does not reach it. The one builder of ``_chain_distributions`` and
        ``hydrogen_tracking.population_chains``. ``protons``: also lhp[s, k], the proton emission within lh (the tables'
        and the deposits'), averaged alike (``_chain_h_flows``). With ``Params.loss_products = "sequential"`` lh and lh2
        hold only the single steps outside ``_chain_jumps``' events (the protons, and the intact molecule's difference
        in per_mol and per_h)."""
        given = f is not None
        f = self.charge_matrix(env) if f is None else f
        if f_deh is None:
            if given and self._two_solves(env):
                raise ValueError("f given without f_deh: the dehydrogenated molecules' charge fractions differ here")
            f_deh = f if given else self._charge_deh(env)
        shape = self._shape(env)
        tab_h, tab_h2, _, tab_hp = self._ladders(shape)
        seq = self._seq_on()
        if seq:            # "sequential": the H and H2 losses are ``_chain_jumps``' events; the protons stay single steps
            rate_h = self._interp_g0(tab_hp, env.g0, shape)
            rate_h2 = np.zeros_like(rate_h)
        else:
            rate_h = self._interp_g0(tab_h, env.g0, shape) + self._interp_g0(tab_hp, env.g0, shape)
            rate_h2 = self._interp_g0(tab_h2, env.g0, shape)
        # charge-averaged loss rates; a proton emitted is an H lost (its charge step is the charge chain's)
        lh = np.einsum("sz,szk->sk", f, rate_h)
        lh2 = np.einsum("sz,szk->sk", f, rate_h2)
        dlh, dlh2, _, dlhp = self._deposit_losses(env, f) if deposit_losses is None else deposit_losses   # the deposits
        if seq:
            dlh = dlh2 = np.zeros_like(dlhp)
        lh, lh2 = lh + dlh + dlhp, lh2 + dlh2
        if protons:
            rate_hp = self._interp_g0(tab_hp, env.g0, shape)
            lhp = np.einsum("sz,szk->sk", f, rate_hp) + dlhp
        for cols, fd in self._deh_columns(env, f, f_deh, f_deh_k):   # N_H0-1 ... N_H0-3 on the dehydrogenated fractions
            dlh, dlh2, _, dlhp = self._deposit_losses(env, fd)
            if seq:
                dlh = dlh2 = np.zeros_like(dlhp)
            lh[:, cols] = (np.einsum("sz,szk->sk", fd, rate_h) + dlh + dlhp)[:, cols]
            lh2[:, cols] = (np.einsum("sz,szk->sk", fd, rate_h2) + dlh2)[:, cols]
            if protons:
                lhp[:, cols] = (np.einsum("sz,szk->sk", fd, rate_hp) + dlhp)[:, cols]
        add = self._addition_rates(env)
        if self._ad_chain():
            add[:, 0] = ASSOCIATIVE_DETACHMENT * env.n_h     # slot 0 is the anion
        k_add = np.einsum("sz,sz->s", f_deh, add)
        # every H-bearing state: the protons of the steps past an emission-limited top (one H per charge past it, whatever
        # N_H), and the thermal ions' H knock-outs (N_H times the rate per atom, pahchem audit m3)
        routed = self._routed()
        hot = self._hot_rates(env)

        def per(fz):
            pm = (np.where(routed, (fz * self._past_top(env, self._single_up(env))[1]).sum(axis=1), 0.0)
                  if routed.any() else np.zeros(len(self.library)))
            return pm, (fz * hot["knockout_h"]).sum(axis=1) if hot is not None else np.zeros(len(self.library))
        per_mol, per_h = per(f_deh)
        if f_deh is not f:
            pm, ph = per(f)
            lh[:, 0] += (pm - per_mol) + np.array([m.nh for m in self.library]) * (ph - per_h)
            if protons:
                lhp[:, 0] += pm - per_mol
        if protons:
            return lh, lh2, k_add, per_mol, per_h, lhp
        return lh, lh2, k_add, per_mol, per_h

    @_in_cell
    def _chain_h_flows(self, env):
        """{name: [s]} [per molecule per s] of the charge-averaged chain's steady state at ``env``: "h2" the H2 released
        (photolytic H2 loss), "h_uptake" the H atoms taken (addition, associative detachment included), "h_atoms" the
        neutral H atoms released and "protons" the protons emitted by the H-bearing states (the tables', the deposits'
        and those past an emission-limited top). In steady state h_uptake = h_atoms + protons + 2 h2."""
        lh, lh2, k_add, per_mol, per_h, lhp = self._chain_terms(env, protons=True)
        out = {k: np.zeros(len(self.library)) for k in ("h2", "h_uptake", "h_atoms", "protons")}
        K = self._h_jump_rates(env, lh, lh2, per_mol, per_h) if self._seq_on() else None
        n_ev, h_ev = np.arange(1, SEQ_N_MAX + 1)[:, None], np.arange(SEQ_H_MAX + 1)[None, :]
        for s, (p, mol) in enumerate(zip(self._chain_distributions(env), self.library)):
            solo = mol.edges.get("solo", 0)
            kHp, _ = _chain_rates(mol.nh, solo, lhp[s], np.zeros_like(lh2[s]), per_mol[s], 0.0)
            out["h_uptake"][s] = k_add[s] * float(p[:mol.nh].sum())
            out["protons"][s] = float(p @ kHp)
            if K is None:
                kH, kH2 = _chain_rates(mol.nh, solo, lh[s], lh2[s], per_mol[s], per_h[s])
                out["h2"][s] = float(p @ kH2)
                out["h_atoms"][s] = float(p @ kH) - out["protons"][s]
            else:                  # an event removing n H, h of them as H2, releases n - 2h H atoms (protons included)
                out["h2"][s] = float(p @ (K[s] * h_ev).sum(axis=(1, 2)))
                out["h_atoms"][s] = float(p @ (K[s] * (n_ev - 2 * h_ev)).sum(axis=(1, 2))) - out["protons"][s]
        return out

    @_in_cell
    def _chain_distributions(self, env, f=None, deposit_losses=None, f_deh=None, f_deh_k=None):
        """[f(N_H), N_H = 0 ... N_H0] of every molecule: the chain, its rates averaged over the charge fractions (``f``, by
        default ``charge_matrix``'s; ``f_deh`` below N_H0, ``_chain_terms``). Those of the last CHAIN_MEMO environments
        are kept: a spectral fit asks for each cell's several times, scan after scan (not those of a given ``f``,
        ``charge_matrix``'s iterations, which pass their ``_deposit_losses`` too)."""
        given = f is not None
        if self._joint_on():                                 # the N_H marginal of the joint chain, N_H0 + superh_levels long
            if given or deposit_losses is not None:
                raise ValueError("the joint chain takes no charge fractions or deposit losses: it solves them itself")
            return [F.sum(axis=0) for _, F, *_ in self._joint_distributions(env)]
        if not given and env in self._chains:
            return self._chains[env]
        lh, lh2, k_add, per_mol, per_h = self._chain_terms(env, f, deposit_losses, f_deh, f_deh_k=f_deh_k)
        if self._seq_on():                                   # -n jumps (``_chain_jump_rates``)
            K = self._h_jump_rates(env, lh, lh2, per_mol, per_h, f, f_deh, f_deh_k)
            out = [_chain_distribution_jumps(K[s], k_add[s]) for s in range(len(self.library))]
        else:
            out = [_chain_distribution(mol.nh, mol.edges.get("solo", 0), lh[s], lh2[s], k_add[s], per_mol[s], per_h[s])
                   for s, mol in enumerate(self.library)]
        if given:
            return out
        if len(self._chains) >= CHAIN_MEMO:
            del self._chains[next(iter(self._chains))]                         # the oldest
        self._chains[env] = out
        return out

    @_in_cell
    def hydrogenation_fractions(self, env):
        """(h[s, k], deeper[s]): steady-state shares of N_H0 - k for the states that emit (k < ``N_EMITTING``,
        N_H >= 1, as far as the ladder has modes) and of the rest, which is not modelled (deeper states, whose
        stripped modes are not good enough: ``PAHSpecies.stripped``). With ``Params.hydrogen_chain = "joint"`` the
        super-hydrogenated states are in k = 0: they emit as the parent (their CH2 groups' own modes are not computed)."""
        h = np.zeros((len(self.library), N_EMITTING))
        for s, (p, mol) in enumerate(zip(self._chain_distributions(env), self.library)):
            for k in range(min(N_EMITTING, mol.nh)):          # N_H = N_H0 - k >= 1
                h[s, k] = p[mol.nh - k]
            h[s, 0] += p[mol.nh + 1:].sum()                   # "joint": the super-hydrogenated states emit as the parent
        return h, np.clip(1.0 - h.sum(axis=1), 0.0, 1.0)

    @_in_cell
    def emission_weights(self, env):
        """W[s, slot, k]: share of molecule s in charge slot and hydrogenation N_H0 - k. With
        ``dehydrogenated_emission`` the charge fractions times ``hydrogenation_fractions`` (charge and hydrogenation
        taken as independent within the intact and the dehydrogenated molecules, as in the chain): k = 0 on
        ``charge_matrix``'s f(Z), k >= 1 on ``_charge_deh``'s (clean-up topic 5a, D1); or with ``Params.hydrogen_chain =
        "joint"`` the joint shares, the super-hydrogenated states in k = 0 (with ``Params.superh_emission`` "ch_split" in
        ``deep_weights`` instead; those at a shifted threshold in ``_superh_states``, clean-up topic 8 M2); otherwise
        f(Z) at k = 0."""
        f = self.charge_matrix(env)
        if self._joint_on() and self.dehydrogenated_emission:       # the joint shares, not a product
            W = np.zeros((len(self.library), len(self.zs), N_EMITTING))
            for s, ((lo, F, *_), mol) in enumerate(zip(self._joint_distributions(env), self.library)):
                rows = slice(lo, lo + F.shape[0])
                for k in range(min(N_EMITTING, mol.nh)):
                    W[s, rows, k] = F[:, mol.nh - k]
                if self.p.superh_emission != "ch_split":            # else they emit their own (``deep_weights``)
                    sh = np.array([[bool(d) for d in self._superh_shifts(mol, z)][:F.shape[1] - mol.nh - 1]
                                   for z in self.zs[lo:lo + F.shape[0]]], dtype=bool).reshape(F.shape[0], -1)
                    if not sh.any():
                        W[s, rows, 0] += F[:, mol.nh + 1:].sum(axis=1)  # the super-hydrogenated states emit as the parent
                    else:                    # those at a shifted threshold emit their own (``_superh_states``, M2)
                        W[s, rows, 0] += np.where(sh, 0.0, F[:, mol.nh + 1:]).sum(axis=1)
            return W
        if not self.dehydrogenated_emission:
            h = np.zeros((len(self.library), N_EMITTING))
            h[:, 0] = 1.0
        else:
            h = self.hydrogenation_fractions(env)[0]
            f_deh = self._charge_deh(env)
            if f_deh is not f:
                W = f_deh[:, :, None] * h[:, None, :]
                W[:, :, 0] = f * h[:, None, 0]
                return W
        return f[:, :, None] * h[:, None, :]

    @_in_cell
    def emitting_fractions(self, env):
        """Share of each molecule that emits: f(N_H0 ... N_H0-3) with ``dehydrogenated_emission``, else the
        intact fraction (what the callers' ``intact_min`` filters on)."""
        if self.dehydrogenated_emission:
            return self.hydrogenation_fractions(env)[0].sum(axis=1)
        return self.intact_fractions(env)

    @_in_cell
    def intact_fraction(self, mol, env):
        return float(self.intact_fractions(env)[self._index[id(mol)]])

    # -- the joint (Z, N_H) chain (Params.hydrogen_chain = "joint", 2026-11-08) ---------------------------------------------
    def _joint_on(self):
        return self.p.hydrogen_chain == "joint"

    def prepare_superh(self, shape, workers=None):
        """``superh_loss_table`` of every live state under ``shape``: from memory, the disk cache (``cache_dir``/superh) or
        computed in parallel."""
        todo = []
        for mol in self.library:
            for z in self._live_charges(mol, shape):
                ck = ("superh", shape, z, self.de_cm, self.e_max_cm, self.p)
                if ck in mol._cache:
                    continue
                inp = _superh_inputs(mol, z, shape, self.de_cm, self.e_max_cm, self.p)
                f = None if self.cache_dir is None else self.cache_dir / "superh" / f"{_superh_key(inp)}.npz"
                if f is not None and f.exists():
                    with np.load(f) as d:
                        mol._cache[ck] = {"H": d["h"], "C2H2": d["c"]}
                else:
                    todo.append((mol, ck, f, inp))

        def keep(t, r):
            mol, ck, f, _ = t
            mol._cache[ck] = r
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez(tmp, h=r["H"], c=r["C2H2"])
                os.replace(tmp, f)
        workers = default_workers(workers)
        if workers > 1 and len(todo) > 2:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=workers) as ex:
                for t, r in zip(todo, ex.map(_build_superh, [t[3] for t in todo])):
                    keep(t, r)
        else:
            for t in todo:
                keep(t, superh_loss_table(**t[3]))

    def _superh_stack(self, shape):
        """(S[s, slot, j - 1, n - 1, K_H_G0_GRID], C[s, slot, j - 1, K_H_G0_GRID]): the photon-driven events of N_H0 + j,
        j = 1 ... superh_levels, that remove n of its extra H, and those that end in C2H2 loss (``superh_loss_table``); 0
        where the state is not live."""
        key = ("superh", shape)
        if key not in self._arrays:
            self.prepare_superh(shape)
            K = int(self.p.superh_levels)
            S = np.zeros((len(self.library), len(self.zs), K, K, K_H_G0_GRID.size))
            C = np.zeros((len(self.library), len(self.zs), K, K_H_G0_GRID.size))
            for s, mol in enumerate(self.library):
                for z in self._live_charges(mol, shape):
                    t = mol._cache[("superh", shape, z, self.de_cm, self.e_max_cm, self.p)]
                    S[s, z - self.zmin], C[s, z - self.zmin] = t["H"], t["C2H2"]
            self._arrays[key] = (S, C)
        return self._arrays[key]

    def _threshold_shift(self, mol, m, z):
        """The shift [eV] of threshold z (z = -1 the EA) of ``mol`` at N_H = m, per ``Params.threshold_shifts``:
        "dft_ladder", ``threshold_shifts.law_shift`` (every threshold, the super-hydrogenated states' too, an odd-N_H0
        parent's with ``parent_odd``); "andrews16",
        ``Params.ip_shift_per_h`` per missing H on the IPs only (the joint chain from 2026-11-08); "none", 0."""
        mode = self.p.threshold_shifts
        if mode == "dft_ladder":                         # the laws take the DFT thresholds, less any calibration
            off = mol.threshold_offsets
            ip0 = float(state_threshold(mol, 0)) - off.get(0, 0.0) if 0 in mol.charges else None
            ea = mol.ionisation_ev[-1] - off.get(-1, 0.0) if -1 in mol.ionisation_ev else None
            return threshold_shifts.law_shift(mol.nc, m - mol.nh, z, ip0, ea, parent_odd=mol.nh % 2 == 1)
        if mode == "andrews16":
            return float(self.p.ip_shift_per_h) * max(mol.nh - m, 0) if z >= 0 else 0.0
        if mode == "none":
            return 0.0
        raise ValueError(f"threshold_shifts must be 'dft_ladder', 'andrews16' or 'none', not {mode!r}")

    def _ad_thermo(self, mol, nh0, top_m, T):
        """exp(-max(dH, 0) / kT) of PAH(N_H)- + H -> PAH(N_H + 1) + e-, N_H = N_H0 ... top_m - 1: dH = EA(N_H) - D, the EA
        of ``_threshold_shift`` and D the binding of the extra H in the neutral product, taken as the loss E0
        (``superh_e0``, Z = 0, 1.40 eV by default; the binding is E0 plus the reverse addition barrier, <= 0.06 eV, ~E0).
        Endothermic from EA > D: C54H18 +0.12, C96H24 +0.74, C150H30 +1.17 eV, most molecules from N_C ~ 20 (pahchem
        audit 2026-11-25). The dehydrogenated anions Demarais+12 measured bind the H by ~4.7 eV and are not weighed.

        One D at every level is a LOWER BOUND on it (clean-up topic 5b, B3): 1.40 eV is the radical-forming steps'
        (Andrews+16 Table 2), while an H that closes the shell (an odd N_H - N_H0 neutral product of an even parent) binds
        by ~2.1-3.25 eV (Rauls & Hornekaer 08 3.25 eV for coronene's second H; Reitsma+14 2.1-2.7; Cazaux+16 >= 2.6 on
        the cation), so this over-suppresses those steps. Opt-in ("all") only; U31."""
        d = superh_e0(self.p, 0)
        ea = float(mol.ionisation_ev[-1]) + np.array([self._threshold_shift(mol, m, -1) for m in range(nh0, top_m)])
        return np.exp(-np.maximum(ea - d, 0.0) / (chemistry.KB_EV * T))

    def _threshold_factors(self, shape):
        """({s: r[slot, m]}, {s: a[slot, m]}), m = N_H = 0 ... N_H0 + superh_levels: each live state's valence
        photoionisation rate (the anion's detachment) at N_H = m with the thresholds of ``_threshold_shift``,
        - r: over the intact state's, where the intact state has one (1 with no shift);
        - a: absolute, per unit G0 [s^-1], where it has none: a field band below the intact threshold that a state of
          lower threshold still ionises (a super-H neutral or cation in a band-split field; 0 elsewhere). Until
          2026-11-25 those states took r = 1 times the intact state's zero (GSD restart note: "an absolute accessor is
          needed").

        - Z >= 0: the intact state's yield moved rigidly (``_shifted_yield``, its yield law at E - shift: zero below the
          shifted threshold exactly), with the same sigma and field. Until 2026-11-30 the intact yield on E_PH was
          interpolated at E - shift, which across E_PH's 13.6-13.91 eV cell ionised states whose shifted threshold lies
          above a 13.6 eV cut (C196H38 at +5 from 13.514 eV, not 13.645).
        - The anion: ``_yield`` (the statistical detachment) and sigma (WD01's photodetachment part) of the molecule with
          that EA (``_with_ea``). Its valence-detachment threshold follows the shifted EA only where the EA is the higher
          (``anion_valence_threshold``); the IPs it is otherwise drawn from keep the intact molecule's."""
        key = ("ip_shift", shape)
        if key not in self._arrays:
            field1 = _unit_field(shape)
            K = int(self.p.superh_levels)
            out, absolute = {}, {}
            for s, mol in enumerate(self.library):
                m = np.arange(mol.nh + K + 1)
                r, a = np.ones((len(self.zs), m.size)), np.zeros((len(self.zs), m.size))
                for z in self._live_charges(mol, shape):
                    d = [self._threshold_shift(mol, mm, z) for mm in m]
                    if not any(d):
                        continue
                    sigma = self._valence_sigma(mol, z, shape)
                    y = _yield(mol, z, self.p)
                    base = photo.ionisation_rate(field1, sigma, y, E_PH)
                    if z >= 0:
                        memo = {}
                        for dd in d:
                            if dd not in memo:
                                memo[dd] = photo.ionisation_rate(field1, sigma, _shifted_yield(mol, z, self.p, dd), E_PH)
                        k = np.array([memo[dd] for dd in d])
                    else:
                        memo = {0.0: base}
                        for dd in d:
                            if dd not in memo:
                                c = _with_ea(mol, dd)
                                memo[dd] = photo.ionisation_rate(field1, self._valence_sigma(c, z, shape),
                                                                 _yield(c, z, self.p), E_PH)
                        k = np.array([memo[dd] for dd in d])
                    if base > 0.0:
                        r[z - self.zmin] = k / base
                    else:
                        a[z - self.zmin] = k
                out[s], absolute[s] = r, a
            self._arrays[key] = (out, absolute)
        return self._arrays[key]

    def valence_ionisation_rates(self, shape):
        """{s: k[slot, m]} [s^-1 per unit G0], m = N_H = 0 ... N_H0 + superh_levels: each live state's valence
        photoionisation (the anion's detachment) in ``shape`` at every N_H, absolute: sigma x yield x the unit field, with
        the thresholds of ``_threshold_shift`` (``_threshold_factors``); 0 for the charges the field cannot reach. Linear in
        the field, so a band-split field's rates are the sum of its bands' (each band's own normalisation aside)."""
        field1 = _unit_field(shape)
        r, a = self._threshold_factors(shape)
        out = {}
        for s, mol in enumerate(self.library):
            k = np.zeros_like(r[s])
            for z in self._live_charges(mol, shape):
                i = z - self.zmin
                base = photo.ionisation_rate(field1, self._valence_sigma(mol, z, shape), _yield(mol, z, self.p), E_PH)
                k[i] = base * r[s][i] + a[s][i]
            out[s] = k
        return out

    def _attachment_factors(self, temperature_k):
        """{s: r[m]}, m = N_H = 0 ... N_H0 + superh_levels: the neutral's electron attachment at N_H = m over the intact
        one's, for the molecules with an anion whose EA shifts (``_threshold_shift``): ``capture_coefficient`` of the
        molecule with that EA (``_with_ea``). The statistical s_e rises with the EA, as its detachment falls: the
        same ``attachment.Attachment`` sets both (detailed balance). f, the share of captures that form the anion, is a
        function of N_C (``attachment_fraction``), the same at every N_H."""
        key = ("att_shift", round(float(temperature_k), 6))
        if key not in self._arrays:
            K = int(self.p.superh_levels)
            out = {}
            for s, mol in enumerate(self.library):
                if -1 not in mol.charges or 0 not in mol.charges:
                    continue
                d = [self._threshold_shift(mol, mm, -1) for mm in range(mol.nh + K + 1)]
                base = capture_coefficient(mol, 0, temperature_k, self.p) if any(d) else 0.0
                if base <= 0.0:
                    continue
                memo = {}
                r = np.ones(len(d))
                for j, dd in enumerate(d):
                    if dd != 0.0:
                        if dd not in memo:
                            memo[dd] = capture_coefficient(_with_ea(mol, dd), 0, temperature_k, self.p) / base
                        r[j] = memo[dd]
                out[s] = r
            self._arrays[key] = out
        return self._arrays[key]

    @_in_cell
    def _joint_build(self, env):
        """``_joint_build_new`` at ``env``, the last FLOW_MEMO environments kept (clean-up topic 5b, F-3: one table node
        or GSD kernel asked for it three times, 93 % of its cost). Read-only: ``joint_networks`` hands out copies."""
        if env not in self._joint_builds:
            if len(self._joint_builds) >= FLOW_MEMO:
                del self._joint_builds[next(iter(self._joint_builds))]
            self._joint_builds[env] = self._joint_build_new(env)
        return self._joint_builds[env]

    @_in_cell
    def _joint_build_new(self, env):
        """[(lo, network.PAHNetwork, dropped[slot - lo, N_H], deposits, cplus)] of every molecule at ``env``: its (Z, N_H)
        network over its live charges (slots lo, lo + 1, ...) and N_H = 0 ... N_H0 + superh_levels, the one source of the
        joint chain's rates (``joint_networks``, ``_joint_distributions``, ``_joint_weights``); dropped, the rate of the
        steps it leaves out (past the top, and not landed on it), per molecule in each state; deposits,
        ``_joint_deposits``'; cplus[slot - lo, N_H], past an emission-limited top (``_routed``, the top live), the C+ the
        dropped steps emit per molecule in each state (one per charge past the top beyond its N_H protons), else None.
        What the processes hold (``joint_networks`` lists them by name):

        - **Charge steps** (dN_H = 0): those of ``charge_matrix``'s chain (photoionisation and detachment, C 1s,
          double ionisation, passages and ions' charge transfer as ``_jump_rates``; captures), the same at every N_H except
          the valence single photoionisation and detachment, scaled by ``_threshold_factors``, and the neutral's
          attachment, by ``_attachment_factors`` (each with its deposits). Steps past the top are dropped, as there,
          or past an emission-limited top (``_routed``) land on it with an H less per charge carried past.
        - **H steps** per charge: the ladders' photon-driven H, H2 loss and protons (dZ = -1, dN_H = -1) of N_H0 ...
          N_H0-3, deeper states by ``_chain_rates``' mapping; the thermal ions' H knock-outs; H addition as
          ``_addition_rates`` below N_H0, none on anions (associative detachment alone; clean-up topic 5b, B1). Above it
          the super-hydrogenated states, by ``Params.superh_chemistry``: the photon-driven loss of their extra H
          (``_superh_stack``: one per photon, or with "deep" n = 1 ... j of them), H addition (cations
          ``Params.addition_cation``, neutrals the geometric rate, anions by ``Params.anion_h_addition``: none by default,
          the brackets the geometric rate or 0.07 of it; each over the barrier of ``superh_addition_barrier``),
          Eley-Rideal abstraction (``Params.eley_rideal_a2``, one H2 each; once per molecule, per aliphatic H with
          ``Params.eley_rideal_norm = "aliphatic_site"``, or per extra H with "deep"); associative detachment of anions
          below N_H0 (``Params.associative_detachment``: every anion below the top with "all").
        - **Deposits** (``_flow_terms``: recombination, photoionisation products, C 1s products, passages): each event
          lands as its charge step does, and with its product's loss probabilities (``_response``; super-H states
          ``superh_event_yields``, n extra H with "deep") one or two H less, or a proton less: those shares of its
          charge step are moved, not added.
        """
        from pycalima.pahchem.network import PAHNetwork

        shape = self._shape(env)
        live = self._live(shape)
        p, K = self.p, int(self.p.superh_levels)
        T, n_h, g0 = env.temperature_k, env.n_h, env.g0
        k_up = self._k_up(shape)
        ion_up = self._ion_up(env) if getattr(env, "ions", ()) else np.zeros_like(k_up)
        up = g0 * k_up + ion_up
        steps = self._jump_rates(env, up)
        steps = [up] if steps is None else steps
        ks = self._kshell_stack(shape)
        vps = np.maximum(g0 * (k_up - (ks["over"] if ks is not None else 0.0) - self._double_stack(shape)), 0.0)
        # Non-valence part of the dZ=+1 step (ion transfer + K-shell +1 + passages +1): summed directly with zero
        # subtraction so replacing vps -> r_ip * vps at r_ip = 0 neither cancels tiny ion_up rates nor double-counts
        # C 1s / double-ionisation channels above 282 eV.
        ps = self._passages(env)
        ks_1 = g0 * ks["k"][0] if ks is not None else np.zeros_like(k_up)
        ps_1 = ps["k"][0] if ps is not None else np.zeros_like(k_up)
        non_vps_1 = ion_up + ks_1 + ps_1
        down = self._capture_rates(T) * env.n_e
        tab_h, tab_h2, _, tab_hp = self._ladders(shape)
        lh, lh2, lhp = (self._interp_g0(t, g0, shape) for t in (tab_h, tab_h2, tab_hp))
        seq = self._seq_on()
        if seq:          # "sequential" (topic 8, E2): the loss events by outcome, as ``_chain_jumps`` takes them per charge
            tab_s, tab_s2 = self._seq_ladders(shape)[:2]
            rh = self._interp_share(tab_s, tab_h, g0, shape) * lh[..., None]
            rh2 = self._interp_share(tab_s2, tab_h2, g0, shape) * lh2[..., None]
            # the warning of ``_h_jump_rates``, per charge: photon events plus the deposits' by source state (review R2-L1)
            dst, src, P = self._loss_kernel(env, seq=True)
            ev = rh + rh2
            np.add.at(ev.reshape(-1, SEQ_SLOTS), src * N_EMITTING + dst % N_EMITTING, P.sum(axis=1))
            self._warn_seq_over(ev, env, live)
        if K:
            SH, SC = (self._interp_g0(t, g0, shape) for t in self._superh_stack(shape))
        k_add = self._addition_rates(env, anions=False)    # below N_H0 anions take associative detachment alone (B1)
        hot = self._hot_rates(env)
        per_h = hot["knockout_h"] if hot is not None else np.zeros_like(k_add)
        routed = self._routed()
        r_ip, a_ip = self._threshold_factors(shape)
        r_att = self._attachment_factors(T)
        er = chemistry.cross_section_rate(T, p.eley_rideal_a2) * n_h
        deep = p.superh_chemistry == "deep"
        ad_all = anion_associative_detachment(replace(p, associative_detachment="all")) * n_h
        terms = self._flow_terms(env)
        use = lambda which: which != "rec" or p.recombination_dissociation      # noqa: E731
        sets = dict.fromkeys([(s, z, w) for s, plain, _ in terms for z, w, *_ in plain if use(w)]
                             + [(s, zp, "heat") for s, _, passages in terms for zp, _ in passages]
                             + self._photo_deposit_sets(shape)
                             + (self._rec_sets(shape) if p.recombination_dissociation and p.recombination_heating else []))
        self._responses(sets)
        if seq:
            self._responses_seq(sets)
        out = []
        for s, mol in enumerate(self.library):
            on = np.nonzero(live[s])[0]
            lo, nz = int(on[0]), int(on[-1] - on[0] + 1)
            if on.size != nz:
                raise ValueError(f"{mol.name}: its live charges are not contiguous")
            nh0, nn = mol.nh, mol.nh + K + 1
            sl = slice(lo, lo + nz)
            zc = np.array(self.zs[sl])
            iz = np.arange(nz)[:, None] * np.ones((1, nn), dtype=int)
            net = PAHNetwork(tuple(int(z) for z in zc), tuple(range(nn)))

            def add(name, rate, dz, dnh, h2=0):
                try:
                    net.add(name, rate, dz, dnh, h2)
                except ValueError as e:
                    raise ValueError(f"{mol.name}: {e}") from None

            # charge steps, per dZ, before the deposits move their shares
            C = {j: np.repeat(k[s, sl][:, None], nn, axis=1) for j, k in enumerate(steps, start=1)}
            C[1] = np.maximum(non_vps_1[s, sl][:, None] + r_ip[s][sl] * vps[s, sl][:, None] + g0 * a_ip[s][sl], 0.0)
            C[-1] = np.repeat(down[s, sl][:, None], nn, axis=1)
            a0 = -self.zmin - lo                                 # the neutral's slot: its attachment shifts with the EA
            r_cap = r_att.get(s) if 1 <= a0 < nz else None
            if r_cap is not None:
                C[-1][a0] *= r_cap
            # H steps of each charge
            HL, H2L, HP, A = (np.zeros((nz, nn)) for _ in range(4))
            SQ = {}                                    # (n, h) -> the sequential events removing n H, h as H2 (E2)
            for a in range(nz):
                if seq:
                    J = _chain_jump_rates(nh0, mol.edges.get("solo", 0), np.zeros(4), np.zeros(4), rh[s, lo + a],
                                          rh2[s, lo + a])
                    _seq_split(J, a, nn, SQ, rows=nz)
                else:
                    kH, kH2 = _chain_rates(nh0, mol.edges.get("solo", 0), lh[s, lo + a], lh2[s, lo + a])
                    HL[a, :nh0 + 1], H2L[a, :nh0 + 1] = kH, kH2
                HP[a, :nh0 + 1] = _deep_rates(nh0, lhp[s, lo + a])
                A[a, :nh0] = k_add[s, lo + a]
            if seq:
                HL += SQ.pop((1, 0), 0.0)
                H2L += SQ.pop((2, 1), 0.0)
            HL += per_h[s, sl][:, None] * np.arange(nn)[None, :]
            XH = {}                                    # n -> the photon-driven events that remove n >= 2 extra H
            if K:
                HL[:, nh0 + 1:] += SH[s, sl, :, 0]
                for n in range(2, K + 1):
                    XH[n] = np.zeros((nz, nn))
                    XH[n][:, nh0 + n:] = SH[s, sl, n - 1:, n - 1]
                sigma_geo = CORONENE_GEOMETRIC_A2 * mol.nc / 24.0
                cation = p.addition_cation if p.addition_cation_superh is None else p.addition_cation_superh
                for j in range(K):                                 # N_H0 + j -> N_H0 + j + 1
                    for a, z in enumerate(zc):
                        b = superh_addition_barrier(j, int(z), p, mol.nh % 2 == 1)
                        if z > 0:
                            A[a, nh0 + j] = cation * np.exp(-b / (chemistry.KB_EV * T)) * n_h
                        elif z < 0 and p.anion_h_addition == "none":           # the default (clean-up topic 5b, D1)
                            A[a, nh0 + j] = 0.0
                        else:                  # neutrals; anions with the brackets "as_neutral" (x1) and "scaled" (x0.07)
                            scale = ANION_SCALED_ADDITION if z < 0 and p.anion_h_addition == "scaled" else 1.0
                            A[a, nh0 + j] = (scale * p.addition_neutral_scale * chemistry.cross_section_rate(T, sigma_geo, b)
                                             * n_h)
            # Eley-Rideal: once per molecule ("andrews16", Andrews+16 eq. 9), per aliphatic H with eley_rideal_norm
            # "aliphatic_site" (2j, Mennella+12's definition), or per extra H ("deep": Boschman+15 per reactive C,
            # approximated by j)
            extra = np.maximum(np.arange(nn) - nh0, 0)
            sites = extra if deep else 2 * extra if p.eley_rideal_norm == "aliphatic_site" else 1.0
            ER = np.where(extra > 0, er * sites, 0.0)[None, :] * np.ones((nz, 1))
            AD = np.zeros((nz, nn))
            if zc[0] == -1 and nz > 1:
                top_m = nh0 if p.associative_detachment == "dehydrogenated" else nn - 1
                AD[0, :top_m] = ad_all
                if top_m > nh0:                    # "all": the intact and super-H anions, by their thermochemistry
                    AD[0, nh0:top_m] *= self._ad_thermo(mol, nh0, top_m, T)
            if (HP[0] > 0.0).any():
                raise ValueError(f"{mol.name}: proton emission out of its lowest live charge")
            # deposits: a share of each event's charge step lands with H, H2 or a proton less
            photo1 = r_ip[s][sl] * vps[s, sl][:, None] + g0 * a_ip[s][sl]    # the valence photoionisation at each N_H
            deposits = self._joint_deposits(s, mol, terms, use, shape, photo1, lo, nz, nn, r_cap)
            dep = {}                                       # (dZ of the charge step, what is lost) -> (rate, dZ, dN_H, H2)
            # the steps before any deposit moves its share: the round-off allowed is the whole step's, not that of what
            # the earlier deposits left (C 1s products lose H with probability ~1, so their deposits move nearly all of
            # each +j step, and the last one met a residual of round-off size: C22H12 raised at 2e-18 of its step)
            whole = {dz: v.copy() for dz, v in C.items()}
            for z_prod, which, idx, i_src, c, pe, _ in deposits:
                a, b = i_src - lo, (z_prod - self.zmin) - lo
                dz = b - a
                # ("xH", n): n >= 2 extra H in one event; ("seq", n, h): n H, h as H2, of a sequential loss (E2)
                multi = [k for k in pe if isinstance(k, tuple)]
                moved = c * (pe["H"] + pe["H2"] + pe["Hp"] + sum((pe[k] for k in multi), np.zeros(nn)))
                if dz != 0:
                    if dz not in C:
                        raise ValueError(f"{mol.name}: a deposit of dZ {dz} has no charge step to move")
                    short = moved - C[dz][a]
                    if np.any(short > ROUND_OFF * np.maximum(whole[dz][a], 1e-300)):
                        raise ValueError(f"{mol.name}: deposits of dZ {dz} exceed the charge step they ride on")
                    C[dz][a] = np.maximum(C[dz][a] - moved, 0.0)
                for key, dnh, dzz, h2 in (("H", -1, 0, 0), ("H2", -2, 0, 1), ("Hp", -1, -1, 0),
                                          *[(k, -k[1], 0, k[2] if k[0] == "seq" else 0) for k in multi]):
                    r = c * pe[key]
                    if r.any():
                        rate = dep.setdefault((dz, key), (np.zeros((nz, nn)), dz + dzz, dnh, h2))[0]
                        rate[a] += r
            for (dz, key), (rate, dz_, dnh, h2) in dep.items():
                lost = (JOINT_DEPOSIT_LOSS[key] if isinstance(key, str) else f"{key[1]} extra H" if key[0] == "xH"
                        else f"{key[1]} H ({key[2]} as H2)")
                add(f"deposit dZ {dz:+d}, {lost} lost", rate, dz_, dnh, h2)
            for (n, h), rate in sorted(SQ.items()):
                if rate.any():
                    add(f"photo-loss of {n} H ({h} as H2)", rate, 0, -n, h2=h)
            add("H loss", HL, 0, -1)
            for n, rate in XH.items():
                if rate.any():
                    add(f"photo-loss of {n} extra H", rate, 0, -n)
            add("H2 loss", H2L, 0, -2, h2=1)
            add("proton loss", HP, -1, -1)
            add("Eley-Rideal abstraction", ER, 0, -1, h2=1)
            add("H addition", A, 0, +1)
            add("associative detachment", AD, +1, +1)
            top_live = lo + nz - 1 == max(mol.charges) - self.zmin
            dropped = np.zeros((nz, nn))                   # the steps out of the library: its explosions, or its C+
            cplus = np.zeros((nz, nn))                     # past an emission-limited top: the C+ they emit
            nh_idx = np.arange(nn)
            for dz, rate in C.items():
                if dz < 0:
                    add(f"electron capture (dZ {dz:+d})", np.where(iz + dz >= 0, rate, 0.0), dz, 0)
                    continue
                inside = iz + dz < nz
                add(f"ionisation (dZ {dz:+d})", np.where(inside, rate, 0.0), dz, 0)
                dropped += np.where(inside, 0.0, rate)
                if routed[s] and top_live:                      # past an emission-limited top: a proton per charge
                    for past in range(1, dz + 1):                  # from slot nz - 1 + past - dz, to the top
                        a = nz - 1 + past - dz
                        if a < 0:
                            continue
                        land = np.zeros((nz, nn))
                        land[a, past:] = rate[a, past:]
                        if land.any():
                            add(f"ionisation (dZ {dz:+d}) past the top, {past} proton{'s' * (past > 1)} emitted", land,
                                dz - past, -past)
                            dropped -= land
                        # the states with fewer H than charges past: N_H protons, then past - N_H C+ (they leave)
                        short = nh_idx < past
                        cplus[a, short] += rate[a, short] * (past - nh_idx[short])
            out.append((lo, net, np.maximum(dropped, 0.0), deposits, cplus if routed[s] and top_live else None))
        return out

    @_in_cell
    def _joint_distributions(self, env):
        """[(lo, F[slot - lo, N_H], h2, dropped)] of every molecule at ``env``: the steady state of its network of
        ``_joint_build`` (``PAHNetwork.steady_state_closed``), h2, the H2 it releases per molecule per second (H2 loss and
        Eley-Rideal abstraction, ``PAHNetwork.h2_formation_rate``), and the network's dropped steps (``_joint_build``). The
        last CHAIN_MEMO environments are kept."""
        if env in self._joints:
            return self._joints[env]
        out = []
        for (lo, net, dropped, *_), mol in zip(self._joint_build(env), self.library):
            try:
                F = net.steady_state_closed()
            except ValueError as e:
                raise ValueError(f"{mol.name}: {e}") from None
            out.append((lo, F, net.h2_formation_rate(F), dropped))
        if len(self._joints) >= CHAIN_MEMO:
            del self._joints[next(iter(self._joints))]
        self._joints[env] = out
        return out

    def _joint_deposits(self, s, mol, terms, use, shape, photo1, lo, nz, nn, r_cap=None):
        """[(z_prod, which, index, source slot, c[N_H], {"H", "H2", "Hp": P[N_H]}, P[4, member])] of molecule s.

        - The deposit flows of ``_flow_terms`` per molecule in their source state (an attachment's scaled by ``r_cap``,
          ``_attachment_factors``).
        - In place of their valence photoionisations, ``_photo_deposits``: per group of N_H with the same threshold
          shifts, at the network's own rate ``photo1`` [slot - lo, N_H] (the shifted ionisation, ``_threshold_factors``)
          with that group's deposits, photon energy by photon energy.
        - Each with its product's loss probabilities at each N_H: ``_response``'s for N_H0 ... N_H0-3, the deeper by
          ``_chain_rates``' mapping, the extra H's of super-hydrogenated states from ``superh_event_yields``; and the
          product's own loss probabilities (H, H2, C2H2, proton) of its members N_H0 ... N_H0-3 (``_response``)."""
        p, K, nh0 = self.p, int(self.p.superh_levels), mol.nh
        solo = mol.edges.get("solo", 0)
        _, plain, passages = terms[s]
        single = lambda z, which, i: isinstance(which, tuple) and which[0] == "ion" and (z - self.zmin) - i == 1  # noqa: E731
        flows = []
        for z, which, idx, i, a, b, *_ in plain:
            if not (use(which) and a * b != 0.0 and not single(z, which, i)):
                continue
            groups = self._rec_groups(mol, z, nn) if which == "rec" else ()
            if len(groups) > 1 or (groups and groups[0][0] != "rec"):      # M2: each N_H's capture at IP + d
                att = (z - self.zmin) - i == -1 and r_cap is not None and self.zs[i] == 0
                for w, mask in groups:
                    flows.append((z, w, idx, i, np.where(mask, a * b, 0.0) * (r_cap if att else 1.0)))
            else:
                flows.append((z, which, idx, i, a * b))
        flows += [(zp, "heat", int(node), i, float(k[node])) for zp, parents in passages for i, k in parents
                  for node in np.nonzero((k > 0.0) & (HEAT_NODES_EV > 0.0))[0]]
        if p.ionisation_heating:
            for a in range(nz - 1):
                for which, idx, mask in self._photo_deposits(mol, lo + a, shape, nn):
                    c = np.where(mask, photo1[a], 0.0)
                    if c.any():
                        flows.append((self.zs[lo + a + 1], which, idx, lo + a, c))
        top = max([LOSS_E_MAX_EV] + [float(self._flow_energies(mol, z, w)[0].max()) + 5.0 for z, w, *_ in flows])
        out = []
        for z, which, idx, i, c in flows:
            members = self._response(mol, z, which)[1][idx]
            P4 = np.zeros((3, 4))
            P = np.array([m_[1:] for m_ in members[:N_EMITTING]], dtype=float).reshape(-1, 4).T   # H, H2, C2H2, Hp
            P4[:, :P.shape[1]] = P[[0, 1, 3]]
            pH, pH2 = _chain_rates(nh0, solo, P4[0], P4[1])
            pe = {"H": np.zeros(nn), "H2": np.zeros(nn), "Hp": np.zeros(nn), "C": np.zeros(nn)}
            pe["H"][:nh0 + 1], pe["H2"][:nh0 + 1], pe["Hp"][:nh0 + 1] = pH, pH2, _deep_rates(nh0, P4[2])
            if p.loss_products == "sequential":      # E2: the events by outcome (``_response_seq``), mapped as the chain's
                R = np.zeros((4, 2, SEQ_SLOTS))
                r = self._response_seq(mol, z, which)[idx][:N_EMITTING]
                R[:r.shape[0]] = r
                SQ = {}
                _seq_split(_chain_jump_rates(nh0, solo, np.zeros(4), np.zeros(4), R[:, 0], R[:, 1]), 0, nn, SQ, rows=1)
                pe["H"][:nh0 + 1] = SQ.pop((1, 0), np.zeros((1, nn)))[0, :nh0 + 1]
                pe["H2"][:nh0 + 1] = SQ.pop((2, 1), np.zeros((1, nn)))[0, :nh0 + 1]
                for (n, h), v in SQ.items():
                    if v.any():
                        pe[("seq", n, h)] = v[0]
            if K:
                sp = mol.species[z]
                c2 = tuple(superh_c2h2_e0(nh0, K, z)) if p.superh_carbon_loss == "murga22" else None
                e_cl, Q = superh_event_yields(sp.freqs_cm, _einstein_a(sp, p), K, superh_e0(p, z), p.h_superh_ds, top,
                                              p.superh_chemistry == "deep", c2, rf_levels(mol, z, p))
                energies, W = self._flow_energies(mol, z, which)
                for j in range(1, K + 1):
                    for row in range(1, j + 2):                    # n = 1 ... j extra H lost, then C2H2
                        y = np.interp(energies * dos.CM_PER_EV, e_cl, Q[j][row])
                        v = float(W[idx] @ y) if W is not None else float(y[idx])
                        if row > j:
                            pe["C"][nh0 + j] = v
                        elif row == 1:
                            pe["H"][nh0 + j] = v
                        elif v > 0.0:
                            pe.setdefault(("xH", row), np.zeros(nn))[nh0 + j] = v
            dz = (z - self.zmin) - i
            if np.ndim(c):                                   # a photoionisation's, at its rate at each N_H
                cm = c
            elif dz == -1 and r_cap is not None and self.zs[i] == 0:      # an attachment's deposit: as the attachment
                cm = c * r_cap
            else:
                cm = c * np.ones(nn)
            out.append((z, which, idx, i, cm, pe, P))
        return out

    def _photo_deposits(self, mol, i, shape, nn):
        """[(which, index, mask[N_H])]: the valence photoionisation (detachment) deposits of the joint chain out of slot i
        under ``shape``, per group of N_H = 0 ... nn - 1 with the same threshold shifts, as ``_joint_pe`` takes them: the
        state's own (``_threshold_shift``) and, for a cation, the neutral's as the photoelectron reference. Each group's
        response set holds ``ionisation_deposits`` at those shifts, photon energy by photon energy: ("ion", shape, shift,
        ref_shift), row 0; the unshifted group's is the intact states' ("ion", shape), row 0.

        Before 2026-11-29 every N_H took the intact deposits times one ratio over the whole field. That made the chain
        non-linear in the spectrum: C22H12's deposit flow was up to 2x low in a field cut at 13.6 eV (GSD P2,
        CALIMA_GSD_dev studies/pah_lean_20261127)."""
        key = ("photo_dep", id(mol), i, shape, nn)
        if key not in self._arrays:
            z = self.zs[i]
            groups = {}
            for m in range(nn):
                d = float(self._threshold_shift(mol, m, z))
                d0 = float(self._threshold_shift(mol, m, 0)) if z > 0 else d
                groups.setdefault((d, d0), []).append(m)
            out = []
            for (d, d0), ms in groups.items():
                if not any(r[0] == 1 for r in ionisation_deposits(mol, z, self.p, shape, d, d0)):
                    continue
                mask = np.zeros(nn, dtype=bool)
                mask[ms] = True
                out.append((("ion", shape) if d == 0.0 and d0 == 0.0 else ("ion", shape, d, d0), 0, mask))
            self._arrays[key] = out
        return self._arrays[key]

    def _photo_deposit_sets(self, shape):
        """[(s, z, which)]: the shifted response sets of ``_photo_deposits`` of every molecule's live states under
        ``shape``, for ``_responses`` to build together."""
        if not self.p.ionisation_heating:
            return []
        live, K = self._live(shape), int(self.p.superh_levels)
        out = []
        for s, mol in enumerate(self.library):
            on = np.nonzero(live[s])[0]
            for i in range(int(on[0]), int(on[-1])):
                out += [(s, self.zs[i + 1], w) for w, _, _ in self._photo_deposits(mol, i, shape, mol.nh + K + 1)
                        if len(w) > 2]
        return out

    @_in_cell
    def joint_fractions(self, env):
        """[(charges, F[Z, N_H])] of every molecule at ``env`` with ``Params.hydrogen_chain = "joint"``: its live charges
        and the steady-state shares of each (Z, N_H), N_H = 0 ... N_H0 + superh_levels (``_joint_distributions``)."""
        if not self._joint_on():
            raise ValueError('joint_fractions needs Params.hydrogen_chain = "joint"')
        return [(self.zs[lo:lo + F.shape[0]], F) for lo, F, *_ in self._joint_distributions(env)]

    @_in_cell
    def joint_networks(self, env):
        """[network.PAHNetwork] of every molecule at ``env`` with ``Params.hydrogen_chain = "joint"``: the joint chain's own
        networks (``_joint_build``), fresh copies on each call (the caller may change them). ``joint_fractions`` is ``steady_state_closed()`` of each,
        and ``hydrogenation_summary``'s "h2" its ``h2_formation_rate`` of that state. Charges: the molecule's live ones (as
        ``joint_fractions``); nh_values: 0 ... N_H0 + superh_levels.

        The processes, by name (dZ, dN_H; H2 released):

        - "ionisation (dZ +j)" (+j, 0), j = 1 ... (single, double, C 1s and passage steps, ions' charge transfer), and
          "electron capture (dZ -1)" (-1, 0): each less the shares its deposits move;
        - "ionisation (dZ +j) past the top, k proton(s) emitted" (j - k, -k): past an emission-limited top (``_routed``),
          the landing on the top with k H less;
        - "H loss" (0, -1: photo-loss, the extra H of super-H states, hot ions' knock-outs), "H2 loss" (0, -2; 1),
          "proton loss" (-1, -1); with ``Params.superh_chemistry = "deep"`` also "photo-loss of n extra H" (0, -n),
          n >= 2, the photons that remove several;
        - "Eley-Rideal abstraction" (0, -1; 1), "H addition" (0, +1), "associative detachment" (+1, +1);
        - "deposit dZ d, an H lost" (d, -1), "..., H2 lost" (d, -2; 1), "..., a proton lost" (d - 1, -1): the share of
          charge step d (-1: recombination; 0: a cosmic-ray passage that only heats; > 0: ionisation) whose product loses
          H, summed over its flows; with "deep" also "..., n extra H lost" (d, -n).

        The only processes with dN_H > 0 are "H addition" and "associative detachment". States that are left but never
        re-entered are transient and hold 0 in the steady state; ``steady_state_closed`` handles them, ``steady_state``
        falls back to a sparse solve."""
        if not self._joint_on():
            raise ValueError('joint_networks needs Params.hydrogen_chain = "joint"')
        return [copy.deepcopy(net) for _, net, *_ in self._joint_build(env)]

    @_in_cell
    def joint_state_observables(self, env):
        """[{name: W[Z, N_H]}] of every molecule at ``env`` with ``Params.hydrogen_chain = "joint"``, on ``joint_networks``'
        charges and nh_values: each observable as a weight of the joint chain's states, O = sum(W * F) per molecule. At
        F = ``joint_fractions`` the sum is the steady-state function's (the joint chain computes those from these
        weights); at a state F(t) of a network's ``evolve``, it is that state's.

        - "heating" [erg s^-1]: ``photoelectric_heating(env)``, and "absorbed" [erg s^-1], the absorbed power
          its eps is over. Each N_H's valence threshold is shifted as the network shifts its photoionisation (detachment)
          rate (``_joint_pe``), so the electrons are the network's and take the excess over their own threshold.
        - "cooling" [erg s^-1]: ``recombination_cooling(env)``, with the neutral's attachment per N_H of the network.
        - "h2" [s^-1]: ``hydrogenation_summary(env)["h2"]``, the H2 the network's processes release.
        - Every key of ``destruction_rates(env)`` [s^-1; "carbon" in C atoms s^-1]: the bare skeleton's channels (at
          N_H = 0: its photon-driven tables and the deposits landing on it), "C2H2" (``loss_rates``), "explosions" (the
          network's dropped steps, ``_joint_build``; past an emission-limited top "Cp" instead, with the C+ they emit
          "Cp_atoms"), "cr_beyond", "hot_beyond", "knockout", "events" and "carbon".

        A deposit's losses (C2H2, and the bare skeleton's events) are taken in its source state's own share, F[Z_src, N_H]:
        the rate per molecule there, times its product's loss probability at that N_H. The charge-averaged chain multiplies
        the charge marginal by the hydrogenation marginal instead (``_deposit_losses``). Not here: band powers, whose
        deposit part (``_deposit_bands``, shared with ``spectra``) is still that product."""
        if not self._joint_on():
            raise ValueError('joint_state_observables needs Params.hydrogen_chain = "joint"')
        out = []
        for w, c, (_, F, *_) in zip(self._joint_weights(env, bare=True), self._joint_charge_weights(env),
                                    self._joint_distributions(env)):
            out.append({**c, **{k: v for k, v in w.items() if k != "Hp"}})
        return out

    @_in_cell
    def _joint_deposit_book(self, env):
        """{JOINT_BOOK term: [s]} [cm^-1 s^-1 per molecule]: the joint chain's deposit books, every term from its own flows
        and distribution (``_joint_deposit_tensor`` with ``book``; topic 8 review M3: before, only the IR was the joint
        chain's and the rest ``_deposit_book``'s charge-averaged flows)."""
        T = np.array(self._joint_deposit_tensor(env, contract=True, book=True)).reshape(len(self.library), len(JOINT_BOOK))
        return {t: T[:, i] for i, t in enumerate(JOINT_BOOK)}

    @_in_cell
    def joint_deposit_powers(self, env):
        """[D[j, slot - lo, N_H]] [cm^-1 s^-1 per molecule in the state] of every molecule at ``env`` with
        ``Params.hydrogen_chain = "joint"``, on ``joint_networks``' charges (slots lo, lo + 1, ...) and nh_values: the IR
        power of ``_deposit_flows`` that charge slot lo + j emits, the flow's product state as in ``deposit_powers``, per
        molecule in the flow's source state. The power charge lo + j emits is sum(D[j] * F) for any state F[Z, N_H].

        - Each flow runs at the joint chain's rate (``_joint_deposits``): an attachment's scaled by the attachment shift,
          a valence photoionisation's at the shifted ionisation of its N_H, with that N_H's own deposits photon energy
          by photon energy (``_photo_deposits``).
        - Its product emits at the source's N_H: N_H0 ... N_H0-3 on their own modes, the super-hydrogenated states as
          the parent, the deeper states not at all (``emission_weights``).
        - Less the captures the bases emit: f(z) G0 k_up(z) in the product state's own share, at its N_H.

        At an F with charge and hydrogenation independent (the product of its marginals) and unshifted thresholds
        (``Params.threshold_shifts = "none"``), the sums are ``deposit_powers``."""
        return [D[..., 0] for D in self._joint_deposit_tensor(env)]

    def _joint_deposit_tensor(self, env, measure=None, size=1, contract=False, book=False):
        """``joint_deposit_powers`` with a trailing axis: ``measure``(mol, z, freqs, IR per mode, shift) -> array[size] of
        each response member's modes, ``shift`` the member's threshold shift (``_member_shifts``: its "tdep" temperature
        shares, as the bases'; review 3, C7) (default: their total IR, size 1); with ``contract`` sum(D[j] * F) over the emitting
        charges j and the source states of ``_joint_distributions``' F, an array[size] per molecule (clean-up topic 8,
        K1: the joint deposits' bands and spectra). With ``book`` the energy books instead, the axis JOINT_BOOK
        (``_deposit_book``'s terms and "heat", the "heat" deposits' energy, ``energy_budget``'s heat_in; topic 8 review
        M3): each flow's energy, its emitting member's IR (products included), RF, bound, dropped and floor
        (``DepositResponse.budget``), and at the N_H no member emits its energy as "nonemitting"."""
        if not self._joint_on():
            raise ValueError('joint_deposit_powers needs Params.hydrogen_chain = "joint"')
        if book:
            size = len(JOINT_BOOK)
        if measure is None:
            def measure(mol, z, f_, e_, d):
                return np.array([float(np.sum(e_))])
        shape = self._shape(env)
        live, K = self._live(shape), int(self.p.superh_levels)
        r_ip, a_ip = self._threshold_factors(shape)
        r_att = self._attachment_factors(env.temperature_k)
        ks = self._kshell_stack(shape)                  # the valence photoionisation, as _joint_build takes it
        vps = np.maximum(env.g0 * (self._k_up(shape) - (ks["over"] if ks is not None else 0.0) - self._double_stack(shape)),
                         0.0)
        terms = self._flow_terms(env)
        self._responses(dict.fromkeys([(s, z, w) for s, plain, _ in terms for z, w, *_ in plain]
                                      + [(s, zp, "heat") for s, _, passages in terms for zp, _ in passages]
                                      + self._photo_deposit_sets(shape) + self._rec_sets(shape)))
        out = []
        dists = self._joint_distributions(env) if contract else None
        for s, plain, passages in terms:
            mol = self.library[s]
            on = np.nonzero(live[s])[0]
            lo, nz = int(on[0]), int(on[-1] - on[0] + 1)
            nh0, nn = mol.nh, mol.nh + K + 1
            kmap = np.zeros(nn, dtype=int)            # the emitting member of each N_H; -1: none (as _joint_weights)
            if self.dehydrogenated_emission:
                kmax = min(N_EMITTING, nh0)
                kmap[:nh0 + 1] = -1
                kmap[nh0 - kmax + 1:nh0 + 1] = np.arange(kmax)[::-1]
            a0 = -self.zmin - lo                                 # the neutral's slot (as _joint_build)
            r_cap = r_att.get(s) if 1 <= a0 < nz else None
            D = np.zeros((nz, nz, nn, size))

            def emitted(z, which, idx, mol=mol, kmap=kmap):
                """``measure`` per deposit [cm^-1] of row idx of the state z's response, at each N_H: [N_H, size]."""
                ladder, resp = self._response(mol, z, which)
                if book:
                    e, W = self._flow_energies(mol, z, which)
                    e_in = float(e[idx] if W is None else W[idx] @ e) * dos.CM_PER_EV
                    heat = e_in if which == "heat" else 0.0
                    rows = [[e_in, sum(float(np.sum(v)) for _, v in _response_modes(ladder, resp, idx, k)), b["rf"],
                             b["bound"], b["dropped"], b["floor"], 0.0, heat]
                            for k, b in enumerate(resp.budget[idx][:N_EMITTING])]
                    rows = np.array(rows, dtype=float).reshape(-1, size)
                    ok = (kmap >= 0) & (kmap < rows.shape[0])
                    none = np.array([e_in, 0.0, 0.0, 0.0, 0.0, 0.0, e_in, heat])
                    return np.where(ok[:, None], rows[np.clip(kmap, 0, max(rows.shape[0] - 1, 0))] if rows.shape[0]
                                    else none, none)
                ds = self._member_shifts(mol, z)
                e = np.array([sum((measure(mol, z, f_, e_, ds[k]) for f_, e_ in _response_modes(ladder, resp, idx, k)),
                                  np.zeros(size)) for k in range(len(resp[idx][:N_EMITTING]))]).reshape(-1, size)
                ok = ((kmap >= 0) & (kmap < e.shape[0]))[:, None]
                return np.where(ok, e[np.clip(kmap, 0, max(e.shape[0] - 1, 0))] if e.shape[0] else 0.0, 0.0)

            for z, which, idx, i, a, b, _, ib, ba, bb in plain:
                j = z - self.zmin - lo
                dz = (z - self.zmin) - i
                if isinstance(which, tuple) and which[0] == "ion" and dz == 1:
                    continue                                          # per N_H below (_photo_deposits)
                groups = self._rec_groups(mol, z, nn) if which == "rec" else ()
                if len(groups) > 1 or (groups and groups[0][0] != "rec"):
                    # M2: each N_H's capture at its own IP + d, and the bases bake it at their own k_up (that threshold's)
                    e = sum(mask[:, None] * emitted(z, w, idx) for w, mask in groups)
                    # (G0 x each N_H's own k_up, with no gate on the intact one: a charge whose intact threshold lies
                    # above the field's cut still bakes the captures of its shifted states; review 3, C1)
                    baked = None if ib is None else np.array(
                        [self._input_and_k_up(mol, z, shape, self._threshold_shift(mol, m, z))[1] for m in range(nn)])
                else:
                    e, baked = emitted(z, which, idx), None
                if a * b != 0.0:
                    c = a * b * np.ones(nn)
                    if dz == -1 and r_cap is not None and self.zs[i] == 0:
                        c = c * r_cap
                    D[j, i - lo] += c[:, None] * e
                if baked is not None:                                   # what the shifted bases already emit
                    D[j, ib - lo] -= ba * baked[:, None] * e
                elif ib is not None and ba * bb != 0.0:                  # what the bases already emit
                    D[j, ib - lo] -= ba * bb * e
            if self.p.ionisation_heating:
                for a in range(nz - 1):
                    i = lo + a
                    photo1 = r_ip[s][i] * vps[s, i] + env.g0 * a_ip[s][i]
                    for which, idx, mask in self._photo_deposits(mol, i, shape, nn):
                        D[a + 1, a] += np.where(mask, photo1, 0.0)[:, None] * emitted(self.zs[i + 1], which, idx)
            for zp, parents in passages:
                j = zp - self.zmin - lo
                for i, k in parents:
                    for node in np.nonzero((k > 0.0) & (HEAT_NODES_EV > 0.0))[0]:
                        D[j, i - lo] += float(k[node]) * emitted(zp, "heat", int(node))
            if contract:
                lo_f, F = dists[s][0], dists[s][1]
                if lo_f != lo or F.shape != D.shape[1:3]:
                    raise ValueError(f"{mol.name}: the joint deposits' states are not the joint distribution's")
                out.append(np.einsum("jinq,in->q", D, F))
            else:
                out.append(D)
        return out

    @_in_cell
    def _joint_charge_weights(self, env):
        """[{"heating", "absorbed", "cooling", "coll_cooling": W[slot - lo, N_H]}] [erg s^-1 per molecule in the state]
        of every molecule at ``env`` (``joint_state_observables``): the photoelectron and absorbed powers of
        ``_joint_pe``, n_e alpha <E> of each capture (``recombination_cooling``), the neutral's attachment scaled per
        N_H (``_attachment_factors``), and hot-gas collisional cooling (``lambda_coll`` when ``Params.hot_gas``)."""
        pe = self._joint_pe(self._shape(env))
        cool = env.n_e * self._capture_rates(env.temperature_k) * self._capture_energy(env.temperature_k) * chemistry.EV_ERG
        r_att = self._attachment_factors(env.temperature_k)
        hot = self._hot_rates(env)
        out = []
        for s, (lo, F, *_) in enumerate(self._joint_distributions(env)):
            nz, nn = F.shape
            sl = slice(lo, lo + nz)
            G, A = pe[s]
            c = np.repeat(cool[s, sl][:, None], nn, axis=1)
            a0 = -self.zmin - lo                              # the neutral's slot, as in _joint_build
            if s in r_att and 1 <= a0 < nz:
                c[a0] *= r_att[s]
            cc = np.zeros((nz, nn), float)
            if hot is not None:
                mol = self.library[s]
                for z in mol.charges:
                    i = z - self.zmin
                    if lo <= i < lo + nz:
                        cum = np.cumsum([_ladder_ip(mol, z + q) for q in range(hot["gas_k"].shape[0] - 1)])
                        work = float(hot["k"][:, s, i] @ cum[:hot["k"].shape[0]] + hot["gas_k"][1:, s, i] @ cum)
                        tc = float(transfer_cooling(mol, z, env, self.p))
                        cc[i - lo, :] = (float(hot["power"][s, i]) + float(hot["gas_heat"][s, i]) + work + tc) * chemistry.EV_ERG
            out.append({"heating": env.g0 * G[sl] * chemistry.EV_ERG, "absorbed": env.g0 * A[sl] * chemistry.EV_ERG,
                        "cooling": c, "coll_cooling": cc})
        return out

    @_in_cell
    def _joint_weights(self, env, bare=True):
        """[{name: W[slot - lo, N_H]}] [s^-1 per molecule in the state] of every molecule at ``env``, from one
        ``_joint_build``: "C2H2" of ``loss_rates`` (the ladders' tables of the emitting states N_H0 ... N_H0-3 and the deep
        members' own, N_H = 2 ... N_H0-4 (``deep_c2h2_table``, clean-up topic 6 B2), or every N_H <= N_H0 the parent's
        without ``dehydrogenated_emission``, as ``emission_weights``; their deposits in the source state's own share, the
        deep members' on the same-parity N_H0-2/-3 response; the super-hydrogenated states their own,
        ``Params.superh_carbon_loss``), "Hp" (the network's
        proton steps, "proton loss" and the deposits' "a proton lost"; clean-up topic 5b, C5), "explosions"
        (the network's dropped steps; past an emission-limited top "Cp" and "Cp_atoms" instead), "cr_beyond", "hot_beyond",
        "knockout" (as ``destruction_rates``) and "h2" (the H2 of
        the network's processes); with ``bare``, also the bare skeleton's channels, "events" and "carbon"
        (``destruction_rates``). The last FLOW_MEMO are kept."""
        key = (env, bool(bare))
        if key in self._joint_wts:
            return self._joint_wts[key]
        shape = self._shape(env)
        lc = self._interp_g0(self._ladders(shape)[2], env.g0, shape)
        cr, hot = self._cr_rates(env), self._hot_rates(env)
        tabs = {c: self._interp_g0(t, env.g0, shape) for c, t in self._bare_stack(shape).items()} if bare else {}
        K = int(self.p.superh_levels)
        sc = self._interp_g0(self._superh_stack(shape)[1], env.g0, shape) if K else None
        deep_m = [np.array(deep_c2h2_members(m, max(m.charges), self.p), dtype=int) for m in self.library]
        deep = self._deep_c2h2(env) if self.dehydrogenated_emission and any(m.size for m in deep_m) else None
        out, beyond_c = [], []         # beyond_c: the beyond passages' carbon (the D3 book), outside the frozen keys
        for s, ((lo, net, dropped, deposits, cplus), mol) in enumerate(zip(self._joint_build(env), self.library)):
            nz, nn = net.shape
            nh0, sl = mol.nh, slice(lo, lo + nz)
            per_slot = lambda r: np.repeat(r[s, sl][:, None], nn, axis=1)            # noqa: E731
            kmap = np.zeros(nn, dtype=int)            # the loss tables' member of each N_H; -1: none (the deeper states)
            if self.dehydrogenated_emission:
                kmax = min(N_EMITTING, nh0)
                kmap[:nh0 + 1] = -1
                kmap[nh0 - kmax + 1:nh0 + 1] = np.arange(kmax)[::-1]
            # C2H2: the loss tables' and the deposits' of the states N_H <= N_H0, the super-hydrogenated states only
            # their own (``Params.superh_carbon_loss``; clean-up topic 5b, C5: until then they also took the parent's
            # table, built without their 1.4 eV H-loss sink)
            on = (kmap >= 0) & (np.arange(nn) <= nh0)
            W = {}
            w = np.zeros((nz, nn))
            w[:, on] = lc[s, sl][:, kmap[on]]
            for _, _, _, i_src, cm, pe, P in deposits:
                ok = on & (kmap < P.shape[1])
                w[i_src - lo, ok] += cm[ok] * P[2, kmap[ok]]
                w[i_src - lo] += cm * pe["C"]
            if self.dehydrogenated_emission and deep_m[s].size:  # the deep members' own tables, B2 (as loss_rates)
                m = deep_m[s]
                ref = np.where((nh0 - 2) % 2 == m % 2, 2, 3)
                w[:, m] += deep[s][sl][:, m]
                for _, _, _, i_src, cm, pe, P in deposits:
                    ok = ref < P.shape[1]
                    w[i_src - lo, m[ok]] += cm[m[ok]] * P[2, ref[ok]]
            W["C2H2"] = w
            if K:
                W["C2H2"][:, nh0 + 1:] += sc[s, sl]
            # Hp: the network's own protons (its "proton loss" and the deposits' "a proton lost"; C5: until then the
            # parent's table on the super-hydrogenated states, which the network does not hold, and none on the states
            # below N_H0 - 3, which it does)
            W["Hp"] = sum((q.rate for q in net.processes
                           if q.name == "proton loss" or q.name.endswith(JOINT_DEPOSIT_LOSS["Hp"] + " lost")),
                          np.zeros((nz, nn)))
            zero = np.zeros((nz, nn))
            W["explosions"] = dropped if cplus is None else zero      # past an emission-limited top: C+, not explosions
            W["Cp"] = zero if cplus is None else dropped
            W["Cp_atoms"] = zero if cplus is None else cplus
            W["cr_beyond"] = per_slot(cr["beyond"]) if cr is not None else zero
            W["hot_beyond"] = per_slot(hot["beyond"]) if hot is not None else zero
            bc = sum((per_slot(r["beyond_c"]) for r in (cr, hot) if r is not None), zero)
            for r in (cr, hot):                    # the bare states' C+ past an emission-limited top (review 7-H, 3)
                if r is not None:
                    bc[:, 0] = bc[:, 0] + r["past"][s, sl]
            beyond_c.append(bc)
            W["knockout"] = per_slot(hot["knockout_c"]) if hot is not None else zero
            W["h2"] = sum((p.h2_released * p.rate for p in net.processes if p.h2_released), zero)
            if bare:                       # at N_H = 0: the tables, and the deposits landing on the bare skeleton
                for c, t in tabs.items():
                    W[c] = zero.copy()
                    W[c][:, 0] = t[s, sl]
                top = max([LOSS_E_MAX_EV] + [float(self._flow_energies(mol, z, w)[0].max()) + 5.0
                                             for z, w, *_ in deposits])
                yields = {}
                for z, which, idx, i_src, cm, *_ in deposits:
                    if cm[0] <= 0.0:
                        continue
                    if z not in yields:
                        sp = bare_species(mol, z)
                        yields[z] = bare_event_yields(sp.freqs_cm, _einstein_a(sp, self.p), bare_channels(mol, self.p), top,
                                                 bare_rf_levels(self.p))
                    e_cl, Y = yields[z]
                    energies, Wf = self._flow_energies(mol, z, which)
                    for c, y in Y.items():
                        pp = np.interp(energies * dos.CM_PER_EV, e_cl, y)
                        W.setdefault(c, zero.copy())[i_src - lo, 0] += cm[0] * (float(Wf[idx] @ pp) if Wf is not None
                                                                                 else float(pp[idx]))
            out.append(W)
        if bare:
            channels = list(dict.fromkeys(c for W in out for c in W if c not in
                                          DESTRUCTION_LEAVES + ("Hp", "Cp_atoms", "h2")))
            for s, W in enumerate(out):
                nc_lost = {name: n for name, n, *_ in bare_channels(self.library[s], self.p)}     # C3: per molecule
                zero = np.zeros_like(W["C2H2"])
                for c in channels:
                    W.setdefault(c, zero.copy())
                W["events"], W["carbon"] = self._destruction_books(W, channels, nc_lost, self.nc[s], beyond_c[s])
        if len(self._joint_wts) >= FLOW_MEMO:
            del self._joint_wts[next(iter(self._joint_wts))]
        self._joint_wts[key] = out
        return out

    def _joint_sums(self, weights, env, names):
        """{name: [s]} of sum(W * F) over each molecule's joint steady state (``_joint_distributions``)."""
        J = self._joint_distributions(env)
        return {k: np.array([float((w[k] * F).sum()) for w, (_, F, *_) in zip(weights, J)]) for k in names}

    @_in_cell
    def hydrogenation_summary(self, env):
        """{name: [s]} of the hydrogenation at ``env``: "x" <N_H>/N_H0, the shares "intact" (N_H0), "superh" (> N_H0),
        "dehydrogenated" (< N_H0), "bare" (0) and "at_cap" (N_H0 + superh_levels, the top of the ladder: where it holds
        more than a few per cent, the cap, not the chemistry, sets the super-hydrogenation), "h2", the H2 released per
        molecule per second, "h_uptake", the H atoms it takes per second, "er", its Eley-Rideal H2 per second, and
        "h_sink", the gas H atoms it consumes per second, h_uptake + er - the neutral H atoms it releases (protons are
        not returned as atoms).

        "h2": with "joint" the H2 loss and, with super-hydrogenated states, Eley-Rideal abstraction; on the
        charge-averaged chain (since clean-up topic 5a, E1; NaN before) the photolytic H2, direct H2 loss of the chain's
        own rates (``_chain_h_flows``) only: no Eley-Rideal (no super-hydrogenated states, "er" 0), and the
        isomer-mediated H2 of Castellanos+18a is not modelled, so it is a lower limit. "h_uptake": the H addition
        (associative detachment included); with "joint" the network's sum of dN_H x flux over its steps with dN_H > 0
        (clean-up topic 5b, E1; NaN before). In steady state the molecule's H budget closes as
        h_uptake = H atoms + protons + 2 x photolytic H2 + 1 x er: an Eley-Rideal H2 takes one H of the molecule and one
        of the gas."""
        keys = ("x", "intact", "superh", "dehydrogenated", "bare", "at_cap", "h2", "h_uptake", "er", "h_sink")
        out = {k: np.zeros(len(self.library)) for k in keys}
        joint = self._joint_distributions(env) if self._joint_on() else None
        flows = self._chain_h_flows(env) if joint is None else self._joint_h_flows(env)
        for s, (pn, mol) in enumerate(zip(self._chain_distributions(env), self.library)):
            nh = np.arange(pn.size)
            out["x"][s] = float(pn @ nh) / mol.nh
            out["intact"][s], out["bare"][s] = pn[mol.nh], pn[0]
            out["superh"][s], out["dehydrogenated"][s] = pn[mol.nh + 1:].sum(), pn[:mol.nh].sum()
            out["at_cap"][s] = pn[-1] if self._joint_on() and self.p.superh_levels > 0 else 0.0
            out["h2"][s] = joint[s][2] if joint is not None else flows["h2"][s]
        out["h_uptake"] = flows["h_uptake"]
        out["er"] = flows["er"] if joint is not None else np.zeros(len(self.library))
        out["h_sink"] = out["h_uptake"] + out["er"] - flows["h_atoms"]
        return out

    @_in_cell
    def _joint_h_flows(self, env):
        """{"h_uptake", "er", "h_atoms", "protons": [s]} [per molecule per s] of the joint chain's steady state at ``env``,
        from its networks' processes: the H taken (dN_H > 0), the Eley-Rideal H2, the neutral H atoms released (dN_H < 0
        steps that release no H2 and no proton) and the protons ("proton loss", the deposits' "a proton lost", the
        landings past an emission-limited top)."""
        out = {k: np.zeros(len(self.library)) for k in ("h_uptake", "er", "h_atoms", "protons")}
        for s, ((_, net, *_), (_, F, *_)) in enumerate(zip(self._joint_build(env), self._joint_distributions(env))):
            for q in net.processes:
                flux = float((F * q.rate).sum())
                if q.dnh > 0:
                    out["h_uptake"][s] += q.dnh * flux
                elif q.dnh < 0 and q.name.startswith("Eley-Rideal"):
                    out["er"][s] += flux
                elif q.dnh < 0 and not q.h2_released:
                    out["protons" if "proton" in q.name else "h_atoms"][s] += -q.dnh * flux
        return out


def _chain_rates(nh0, n_solo, lh, lh2, per_mol=0.0, per_h=0.0):
    """(kH[m], kH2[m]), m = N_H = 0 ... N_H0, of the chain. ``lh``, ``lh2``: H and H2 loss rates of N_H0 ... N_H0-3.
    Deeper states take the N_H0-2 (N_H0-3) rates after an even (odd) number of H lost, H loss scaled by N_H in N_H0-2's
    class (degeneracy N_H, ``_h_values``). H2 loss only in that class, above the solo count. ``per_mol`` adds to every H-bearing state's H loss as it is (protons
    from past the ladder top, one per event), ``per_h`` times N_H (knock-outs, one per H atom)."""
    n = nh0 + 1
    kH, kH2 = np.zeros(n), np.zeros(n)
    for m in range(nh0 + 1):                     # m = number of H
        k = nh0 - m
        if k < 4:
            kH[m], kH2[m] = lh[k], lh2[k]
        else:
            ref = 2 if (nh0 - 2) % 2 == m % 2 else 3
            ref_n = nh0 - ref
            kH[m] = lh[ref] * (m / ref_n if ref == 2 and ref_n > 0 else 1.0)
            kH2[m] = lh2[ref] if (ref == 2 and m > n_solo) else 0.0
        if m >= 1:
            kH[m] += per_mol + per_h * m
    kH[0] = kH2[0] = 0.0
    if n > 1:
        kH2[1] = 0.0
    return kH, kH2


def _chain_distribution_numpy(nh0, n_solo, lh, lh2, k_add, per_mol=0.0, per_h=0.0):
    """Steady-state f(N_H), N_H = 0 ... N_H0, of the chain (H loss, H2 loss, H addition up to N_H0; ``_chain_rates``) by
    least squares on its generator: the reference of ``_chain_distribution``, and its solve when no H is added. Entries
    below ~1e-16 of the largest are round-off (pahchem audit m2)."""
    n = nh0 + 1
    kH, kH2 = _chain_rates(nh0, n_solo, lh, lh2, per_mol, per_h)
    Q = np.zeros((n, n))
    for m in range(n):
        if m >= 1:
            Q[m, m - 1] += kH[m]
        if m >= 2:
            Q[m, m - 2] += kH2[m]
        if m < nh0:
            Q[m, m + 1] += k_add
        Q[m, m] = -Q[m].sum()
    A = np.vstack([Q.T, np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    p = np.clip(np.linalg.lstsq(A, b, rcond=None)[0], 0.0, None)
    return p / p.sum()


def _chain_exact(kH, kH2, k_add):
    """f(N_H) of the chain with ``_chain_rates``' kH, kH2 and the addition k_add > 0, exactly: no net flux crosses any
    cut, f(m) k_add = f(m+1) (kH + kH2)(m+1) + f(m+2) kH2(m+2), recursed down from N_H0 in logs (pahchem audit m2: the
    least squares left f(N_H = 0) of C54H18 at 2.6e-17 against 2.1e-43)."""
    n = kH.size
    lf = np.full(n, -np.inf)
    lf[n - 1] = 0.0
    lk = np.log(k_add)
    for m in range(n - 2, -1, -1):
        a = lf[m + 1] + np.log(kH[m + 1] + kH2[m + 1]) if kH[m + 1] + kH2[m + 1] > 0.0 else -np.inf
        b = lf[m + 2] + np.log(kH2[m + 2]) if m + 2 < n and kH2[m + 2] > 0.0 else -np.inf
        hi = max(a, b)
        lf[m] = -np.inf if hi == -np.inf else hi + np.log(np.exp(a - hi) + np.exp(b - hi)) - lk
    p = np.exp(lf - lf.max())
    return p / p.sum()


if HAVE_NUMBA:
    @njit(cache=True)
    def _chain_distribution_numba(nh0, n_solo, lh, lh2, k_add, per_mol, per_h):
        n = nh0 + 1
        kH, kH2 = np.zeros(n), np.zeros(n)
        for m in range(nh0 + 1):
            k = nh0 - m
            if k < 4:
                kH[m], kH2[m] = lh[k], lh2[k]
            else:
                ref = 2 if (nh0 - 2) % 2 == m % 2 else 3
                ref_n = nh0 - ref
                kH[m] = lh[ref] * (m / ref_n if ref == 2 and ref_n > 0 else 1.0)
                kH2[m] = lh2[ref] if (ref == 2 and m > n_solo) else 0.0
            if m >= 1:
                kH[m] += per_mol + per_h * m
        kH[0] = kH2[0] = 0.0
        if n > 1:
            kH2[1] = 0.0
        lf = np.full(n, -np.inf)
        lf[n - 1] = 0.0
        lk = np.log(k_add)
        for m in range(n - 2, -1, -1):
            a = lf[m + 1] + np.log(kH[m + 1] + kH2[m + 1]) if kH[m + 1] + kH2[m + 1] > 0.0 else -np.inf
            b = lf[m + 2] + np.log(kH2[m + 2]) if m + 2 < n and kH2[m + 2] > 0.0 else -np.inf
            hi = max(a, b)
            if hi == -np.inf:
                lf[m] = -np.inf
            else:
                lf[m] = hi + np.log(np.exp(a - hi) + np.exp(b - hi)) - lk
        p = np.exp(lf - lf.max())
        return p / p.sum()


def _anderson_rejected(what, row):
    """Called each time ``_anderson`` rejects an extrapolated row (ANDERSON_LN_MAX); nothing: a hook for tests."""


def _anderson(g, x0, tol, it_max, what, m=5):
    """The fixed point x = g(x) of charge fractions (one row per molecule, each summing to 1), from ``x0``, by Anderson
    mixing of the last ``m`` iterates, molecule by molecule (the rows are coupled only within themselves), in ln x: the
    fractions span hundreds of decades, and there no mixed iterate turns negative or puts molecules in a state that holds
    none (x = 0). The least squares is weighted by the fractions, so the states that hold molecules lead it; each mixed row
    is normalised to 1, and one that moves a state more than e^ANDERSON_LN_MAX from g's row is replaced by g's (the row's
    history restarts). Converged when g moves no entry by more than ``tol`` = (absolute, relative) of the entry; raises
    past ``it_max`` iterations.

    Type-II Anderson mixing (Walker & Ni 2011) with m = 5 and no damping (beta = 1). The ln-10 (ANDERSON_LN_MAX) guard
    with its history restart is pahchem's own safeguard, not a published one; the nearest published ones are Zhang+20's
    restarts and Toth & Kelley 2015's bound on sum |alpha| (clean-up topic 9, E2). Measured (topic 9 scan, check 4):
    1-2 map evaluations in PDR, diffuse and shielded cells, 18 (plain iteration 44) in a dark cell at zeta 1e-16,
    agreeing with plain iteration to 5e-9, the guard never firing there."""
    atol, rtol = tol
    x = x0
    hist = [[] for _ in range(x0.shape[0])]                  # per row: [(ln x, ln g(x))] on the states that hold molecules
    for _ in range(it_max):
        gx = g(x)
        step = float(np.max(np.abs(gx - x) / (atol + rtol * np.abs(gx))))
        if step <= 1.0:
            return gx
        new = gx.copy()
        for r in range(gx.shape[0]):
            on = (gx[r] > 0.0) & (x[r] > 0.0)
            if not np.array_equal(on, gx[r] > 0.0):              # g fills a state x left empty: take its step
                hist[r] = []
                continue
            if hist[r] and not np.array_equal(on, hist[r][-1][2]):
                hist[r] = []                                 # the states holding molecules changed: start again
            hist[r] = (hist[r] + [(np.log(x[r][on]), np.log(gx[r][on]), on)])[-(m + 1):]
            if len(hist[r]) < 2:
                continue
            Y = np.array([h[0] for h in hist[r]])
            G = np.array([h[1] for h in hist[r]])
            w = np.sqrt(gx[r][on])                           # the fractions lead the least squares
            F = (G - Y) * w
            dF, dG = np.diff(F, axis=0).T, np.diff(G, axis=0).T
            gamma = np.linalg.lstsq(dF, F[-1], rcond=None)[0]
            ly = G[-1] - dG @ gamma
            ly = ly - (ly.max() + np.log(np.exp(ly - ly.max()).sum()))         # normalised, as G[-1] is
            if not np.all(np.abs(ly - G[-1]) <= ANDERSON_LN_MAX):        # non-finite rows too (review 7-H, 4)
                hist[r] = []                     # an ill-conditioned extrapolation: take g's step and start again
                _anderson_rejected(what, r)
                continue
            row = np.zeros_like(gx[r])
            row[on] = np.exp(ly - ly.max())
            new[r] = row / row.sum()
        x = new
    raise ValueError(f"{what} not converged in {it_max} iterations (last step {step:.1e} of the tolerance)")


def _deep_rates(nh0, rates4):
    """k[N_H], N_H = 0 ... N_H0, of a rate given for N_H0 ... N_H0-3 (``rates4``), with the chain's mapping of the deeper
    states (``_chain_distribution_numpy``: the N_H0-2 or N_H0-3 rate of the same parity, scaled by N_H in N_H0-2's class); none
    for the bare skeleton."""
    k = np.zeros(nh0 + 1)
    for m in range(1, nh0 + 1):
        j = nh0 - m
        if j < 4:
            k[m] = rates4[j]
        else:
            ref = 2 if (nh0 - 2) % 2 == m % 2 else 3
            ref_n = nh0 - ref
            k[m] = rates4[ref] * (m / ref_n if ref == 2 and ref_n > 0 else 1.0)
    return k


def _chain_distribution(nh0, n_solo, lh, lh2, k_add, per_mol=0.0, per_h=0.0):
    """Steady-state f(N_H), N_H = 0 ... N_H0, of the chain (``_chain_rates``): exact (``_chain_exact``, through its numba
    copy when available); without H addition the least squares of ``_chain_distribution_numpy``."""
    if not k_add > 0.0:
        return _chain_distribution_numpy(nh0, n_solo, lh, lh2, k_add, per_mol, per_h)
    if HAVE_NUMBA:
        return _chain_distribution_numba(int(nh0), int(n_solo), np.ascontiguousarray(lh, dtype=float),
                                         np.ascontiguousarray(lh2, dtype=float), float(k_add), float(per_mol),
                                         float(per_h))
    return _chain_exact(*_chain_rates(nh0, n_solo, lh, lh2, per_mol, per_h), float(k_add))


# -- the chain with -n jumps (Params.loss_products = "sequential", clean-up topic 5a F1) ---------------------------------
def _chain_jump_rates(nh0, n_solo, lh, lh2, jh, jh2, per_mol=0.0, per_h=0.0):
    """K[m, n - 1, h] [s^-1], m = N_H = 0 ... N_H0: the rate of events removing n H (h of them as H2) from N_H = m, the
    sequential chain's generalisation of ``_chain_rates``. ``jh``, ``jh2`` [k, o]: the event rates of N_H0 ... N_H0-3 by
    outcome (``seq_slot``, SEQ_OVER as SEQ_N_MAX H atoms) that start with an H (H2) loss; ``lh``, ``lh2`` [k]: their
    single-step losses outside them (protons; with ``_chain_rates``' meaning). Deeper states take ``_chain_rates``' mapping:
    the N_H0-2 (N_H0-3) member of the same parity, the H-first events scaled by N_H in N_H0-2's class, the H2-first ones
    only there and above the solo count; per_mol and per_h remove one H. N_H = 1 loses no H2; an event removing more H
    than the state holds strips it bare (n = m, at most m // 2 of them as H2)."""
    n_o, h_o = seq_outcomes()
    K = np.zeros((nh0 + 1, SEQ_N_MAX, SEQ_H_MAX + 1))
    for m in range(1, nh0 + 1):
        k = nh0 - m
        if k < 4:
            ref, scale, h2_on = k, 1.0, True
        else:
            ref = 2 if (nh0 - 2) % 2 == m % 2 else 3
            ref_n = nh0 - ref
            scale = m / ref_n if ref == 2 and ref_n > 0 else 1.0
            h2_on = ref == 2 and m > n_solo
        h2_on = h2_on and m >= 2
        for w, j in ((scale, jh[ref]),) + (((1.0, jh2[ref]),) if h2_on else ()):
            for o in np.nonzero(j)[0]:
                n = min(int(n_o[o]), m)
                if n >= 1:
                    K[m, n - 1, min(int(h_o[o]), n // 2)] += w * j[o]
        K[m, 0, 0] += lh[ref] * scale + per_mol + per_h * m
        if h2_on:
            K[m, 1, 1] += lh2[ref]
    return K


def _seq_split(J, a, nn, out, rows):
    """Adds ``_chain_jump_rates``' J[m, n - 1, h] (m = N_H = 0 ... N_H0) to out[(n, h)][a, m], arrays (rows, nn) over
    charge slot and N_H: the joint chain's sequential events by outcome (topic 8, E2)."""
    for n in range(1, J.shape[1] + 1):
        for h in range(J.shape[2]):
            v = J[:, n - 1, h]
            if v.any():
                out.setdefault((n, h), np.zeros((rows, nn)))[a, :v.size] += v


def _chain_jumps_numpy(K, k_add):
    """Steady-state f(N_H) of the chain with jumps K[m, n - 1, h] (``_chain_jump_rates``) and addition k_add up to N_H0, by
    least squares on its generator: the reference of ``_chain_distribution_jumps``, and its solve without addition."""
    Kn = K.sum(axis=2)
    n = Kn.shape[0]
    Q = np.zeros((n, n))
    for m in range(n):
        for q in range(1, min(m, SEQ_N_MAX) + 1):
            Q[m, m - q] += Kn[m, q - 1]
        if m < n - 1:
            Q[m, m + 1] += k_add
        Q[m, m] = -Q[m].sum()
    A = np.vstack([Q.T, np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    p = np.clip(np.linalg.lstsq(A, b, rcond=None)[0], 0.0, None)
    return p / p.sum()


def _chain_jumps_exact(Kn, k_add):
    """f(N_H) of the chain with jumps Kn[m, n - 1] (summed over h) and addition k_add > 0, exactly: no net flux crosses any
    cut, f(m) k_add = sum over j = m+1 ... m+SEQ_N_MAX of f(j) sum_{n >= j - m} Kn[j, n - 1] (+1 is the only up-step),
    recursed down from N_H0 in logs, as ``_chain_exact``."""
    n = Kn.shape[0]
    lf = np.full(n, -np.inf)
    lf[n - 1] = 0.0
    lk = np.log(k_add)
    for m in range(n - 2, -1, -1):
        terms = []
        for j in range(m + 1, min(m + SEQ_N_MAX, n - 1) + 1):
            r = Kn[j, j - m - 1:].sum()
            if r > 0.0 and lf[j] > -np.inf:
                terms.append(lf[j] + np.log(r))
        if terms:
            hi = max(terms)
            lf[m] = hi + np.log(sum(np.exp(t - hi) for t in terms)) - lk
    p = np.exp(lf - lf.max())
    return p / p.sum()


if HAVE_NUMBA:
    @njit(cache=True)
    def _chain_jumps_numba(Kn, k_add):
        """``_chain_jumps_exact`` compiled."""
        n, q = Kn.shape
        lf = np.full(n, -np.inf)
        lf[n - 1] = 0.0
        lk = np.log(k_add)
        t = np.empty(q)
        for m in range(n - 2, -1, -1):
            nt = 0
            for j in range(m + 1, min(m + q, n - 1) + 1):
                r = 0.0
                for c in range(j - m - 1, q):
                    r += Kn[j, c]
                if r > 0.0 and lf[j] > -np.inf:
                    t[nt] = lf[j] + np.log(r)
                    nt += 1
            if nt > 0:
                hi = t[0]
                for i in range(1, nt):
                    hi = max(hi, t[i])
                acc = 0.0
                for i in range(nt):
                    acc += np.exp(t[i] - hi)
                lf[m] = hi + np.log(acc) - lk
        p = np.exp(lf - lf.max())
        return p / p.sum()


def _chain_distribution_jumps(K, k_add):
    """Steady-state f(N_H), N_H = 0 ... N_H0, of the chain with jumps K[m, n - 1, h] (``_chain_jump_rates``): exact
    (``_chain_jumps_exact``, through its numba copy when available); without H addition the least squares of
    ``_chain_jumps_numpy``."""
    if not k_add > 0.0:
        return _chain_jumps_numpy(K, k_add)
    Kn = np.ascontiguousarray(np.asarray(K, dtype=float).sum(axis=2))
    if HAVE_NUMBA:
        return _chain_jumps_numba(Kn, float(k_add))
    return _chain_jumps_exact(Kn, float(k_add))


# -- fitting -----------------------------------------------------------------------------------
def fit_abundances(F, observed, reference, rel_err=0.15, floor=0.01, stiffness=1e4):
    """Abundances w >= 0 whose band ratios best match ``observed`` (chi^2 in ratio space).

    ``F`` is (n_molecules, n_bands), its columns in the order of ``observed``
    (a {band: ratio to the reference band} dict that also holds the reference
    band, as 1). Each species is put per unit reference flux, G = F / F_ref, so
    the model ratios are sum_s v_s G[s, b] with sum_s v_s = 1 (v_s the
    species' share of the reference band). NNLS minimises
    sum_b ((model_b - observed_b) / err_b)^2 with that sum held by a row of
    weight ``stiffness``. err_b is rel_err * observed[b] and ``floor`` in
    quadrature. Species with no reference flux get w = 0; a ValueError if none
    has any (clean-up topic 8, C6: NaN weights before). Returns w (numbers,
    normalised so that the model reference band is 1), the model ratios, and
    chi^2 over the bands other than the reference.
    """
    from scipy.optimize import nnls

    F = np.asarray(F, dtype=float)
    if not np.isfinite(F).all():
        raise ValueError("band fluxes are not finite")
    bands = list(observed)
    k = bands.index(reference)
    others = [i for i in range(len(bands)) if i != k]
    y = np.array([observed[b] for b in bands], dtype=float)
    err = np.hypot(rel_err * y, floor)
    ok = F[:, k] > 0.0
    if not ok.any():
        raise ValueError(f"no species has flux in the reference band {reference!r}")
    G = F[ok] / F[ok, k:k + 1]
    A = np.vstack([G[:, others].T / err[others, None], stiffness * np.ones((1, ok.sum()))])
    v, _ = nnls(A, np.concatenate([y[others] / err[others], [stiffness]]))
    v /= v.sum()
    w = np.zeros(len(F))
    w[ok] = v / F[ok, k]
    model = v @ G
    return {"weights": w, "ratios": dict(zip(bands, model)),
            "chi2": float((((model - y) / err)[others] ** 2).sum())}


def bootstrap(F, observed, reference, rel_err=0.15, floor=0.01, n=200, seed=0):
    """Weights of ``n`` fits, every observed ratio but the reference scattered by its uncertainty.

    The scatter is lognormal by rel_err plus normal by ``floor``, clipped at zero. The reference band is held at 1, so
    the correlation every ratio carries through it is ignored (its own error is not scattered); the literature's
    estimate is a Monte Carlo perturbation within the data errors (UNRESOLVED, with topic 10).
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        obs = {b: (v if b == reference else
                   max(v * np.exp(rel_err * rng.standard_normal()) + floor * rng.standard_normal(), 0.0))
               for b, v in observed.items()}
        out.append(fit_abundances(F, obs, reference, rel_err, floor)["weights"])
    return np.array(out)


def population_statistics(library, weights, by="number"):
    """Mean N_C and edge-H ratios of a weighted population.

    The weights are numbers of molecules; ``by="carbon"`` weights each
    molecule by N_C for the mean N_C instead. The edge ratios are the total
    H atoms per class, the quantity Khan+25 infer from the 11-14 um bands.
    """
    w = np.asarray(weights, dtype=float)
    nc = np.array([m.nc for m in library], dtype=float)
    edges = {e: float(w @ np.array([m.edges[e] for m in library], dtype=float)) for e in EDGES}
    wn = w * nc if by == "carbon" else w
    out = {"mean_nc": float(wn @ nc / wn.sum()), "n_species": int((w > 0).sum())}
    for e in EDGES[1:]:
        out[f"solo/{e}"] = edges["solo"] / edges[e] if edges[e] > 0 else np.inf
    return out
