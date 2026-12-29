"""Per-anchor kernels of pahchem's joint (Z, N_H) chain, for the PAH lean operator (step P2 of the GSD plan).

The molecular bins of the carbon GSD (``carbon.CarbonLayout``: N_C 20-400) are in equilibrium per cell, solved from the
cell's RT photon groups and gas (decided 2026-11-24; the PAHrt-Lean design, CALIMA_GSD_dev/PLAN.md). Each bin is
represented by compact anchor molecules (no quartet H, R6), and each anchor by these kernels. They are read from pahchem
itself (``Population.joint_networks``, ``Population.joint_state_observables``); nothing of its physics is
re-implemented here.

- **Merged jumps.** Every process of the anchor's joint network is summed into the distinct (dZ, dN_H) jump it makes
  (``AnchorKernels.jumps``). What depends on the process rather than on the jump, the H2 it releases and the
  electrons it frees, goes into the observables.
- **Photon kernels,** per RT group g = [L0, L1] and in-group slope alpha (``ALPHAS``): each jump's rate and each
  observable per unit group photon flux F [cm^-2 s^-1], kappa = k / F. They come from pahchem's band-limited power law
  (``Environment.field_powerlaw``, F_nu ~ nu^-alpha) at G0 = ``G0_LIN``.

  - Single-photon processes are linear in the field, so their kappa holds at any flux: photoionisation, detachment and
    the H loss of their products.
  - The multiphoton ones (H, H2, proton and C2H2 loss and the bare skeleton's channels, ``population.K_H_G0_GRID``)
    are tabulated on ``G0_MP_NODES`` (``FORMAT_VERSION = 3``) as ``mp_k`` [cm^2] for only the G0-dependent columns
    (``mp_cols``), and evaluated via absorbed-power-weighted cross-group ``G0_g = P_tot / P_unit_g`` (P4).
  - Cosmic-ray passages (``FORMAT_VERSION = 3``, P6) are stored as exact 2-basis Padovani+18 ``L`` and ``H`` columns
    (``cr_cols``, ``cr_L``, ``cr_H``) and blended via ``pahchem.cosmic_rays.blend_weights(zeta_cr)`` for any primary
    rate ``zeta_cr`` [s^-1 per H] (RAMSES-RTZ convention, ``zeta(H2) = 2 * zeta_cr``).
  - A cell's group takes the kernel at its mean photon energy, linear between the slopes' mean energies
    (``e_mean``).
- **Collision columns** on log10 T (``LT``): the rates and observables per unit n_e, per unit n(H I) and per unit
  density of each ion (``coll_kinds``). Only the non-zero columns are stored (``coll_cols``). A cell takes them
  linearly in log rate against log T where both nodes are positive, else linearly (``_interp_t``). Linear in the
  rate overstated H2 and H uptake by 28-120 % halfway between nodes in CNM and translucent gas: the super-H addition
  barriers make those rates steep in T. In log rate the error there is 3-8 % (P2's V1, case d).
- **Observables** (``OBSERVABLES``), per molecule in each state (Z, N_H), so that O = sum W F for any state F:

  - "heating" [erg s^-1]: the photoelectric heating of the gas;
  - "pah_heating" [erg s^-1]: the PAH's own heating, the IR power it emits (``_pah_heating``):

    - the bases' photon and recombination heating of each state (``Population.joint_state_powers``): the intact and
      dehydrogenated ladder N_H0 ... N_H0 - 3, super-hydrogenated states at their shifted thresholds (``_superh_modes``,
      UNRESOLVED C20), and deeply dehydrogenated/bare states N_H < N_H0 - 3 when ``deep_emission=True`` (``_deep_states``
      IR column, UNRESOLVED U54; note that deep photon bases carry ``k_up * recomb_ev``, matching ``pahchem.energy_budget``);
    - the deposits' IR power (``Population.joint_deposit_powers``, PR #40): the product-state ionisation heat, the
      captures, the C 1s Auger excitation, less the captures the bases emit. pahchem puts each on the charge that emits
      it (PR #38); the weight sums them over the emitting charges, in the source state's share, so that sum W F is
      the molecule's total. The split by emitting charge is not kept; deep states have zero entries in
      ``joint_deposit_powers``;
  - "cooling" [erg s^-1]: the recombination cooling;
  - "absorbed" [erg s^-1]: the absorbed power;
  - "carbon_erode" [C atoms s^-1]: the sequential losses: the bare skeleton's C, C2 and C3 channels, C2H2 (2 C each),
    the hot ions' knock-outs and, past an emission-limited top, the C+ the bare skeleton emits (pahchem's "Cp_atoms",
    one C per charge past the top; the disruption law's ion field emission, the user's choice of 2026-12-09);
  - "carbon_cat" [C atoms s^-1]: the losses of the whole molecule in one event, N_C each. These are the explosions,
    the steps past a thermodynamic top (past an emission-limited one the H-bearing share lands on the top with a proton
    emitted, and the bare skeleton emits C+, in carbon_erode), and the passages beyond the chain. A per-moment sink
    takes carbon_cat / N_C [s^-1].
    carbon_erode + carbon_cat is pahchem's "carbon" (checked at the build). Folding into a cage loses no carbon and is
    in neither.
  - "h2" [s^-1]: the H2 released, the processes with ``h2_released``;
  - "h_uptake" [s^-1]: the H atoms taken from the gas, dN_H times the rate of the processes with dN_H > 0;
  - "e_source" [s^-1]: the free electrons made (``electrons_per_event``):

    - "ionisation (dZ +j)" (also past the top) and "deposit dZ d" with d > 0 free j or d (+2 and +3 with C 1s);
    - captures and "deposit dZ -1" take one;
    - associative detachment frees one;
    - the ions' charge steps free none: the ion takes the electron.

Each basis is the difference between an environment and its regulariser, n_e = n(H I) = ``N_REG`` at G0 =
``G0_TINY`` under the same field shape. pahchem's observables solve the network's steady state, and a photon-only network
has none. The rates add up across inputs, so the difference holds the basis's input alone. ``T_PHOTON_K`` is the
photon bases' temperature (no photon rate depends on T).

**Params (R7).** ``KERNEL_PARAMS`` over pahchem's defaults:

- the joint chain (opt-in in pahchem);
- ``all_charges_live=True``, so that every charge is live in every basis. It adds no process and changes no rate.
  Without it pahchem's live set depends on the field shape, and a group's basis would hold no rates out of the charges
  only other groups reach.
- ``cosmic_rays=True``, enabling extraction of the exact 2-basis L/H cosmic-ray columns (P6) in
  ``FORMAT_VERSION = 3`` (at ``zeta_cr = 0`` it adds no process).

Everything else is pahchem's default: fission routing (R1), the C 1s live-state stack (R2), the charge ladder to the
cold limit, the super-H chain to N_H0 + 4. No ad hoc factor enters (R5). The kernels store their Params
(``AnchorKernels.params``).

**Groups not built** (``valid`` False, ``why``): those with upper edge at or below the kernels' lowest photon energy
(``KERNEL_E_MIN_EV``, 0.5 eV). For any group straddling ``KERNEL_E_MIN_EV`` (such as the standard 0.1-1 eV group),
``f_unit`` and ``e_mean`` are normalised to the full ``[L0, L1]`` power law while pahchem rates are integrated over
``[KERNEL_E_MIN_EV, L1]``, so ``kappa * F_group`` never double-counts sub-0.5 eV photons. The groups reaching the C K
edge (from 282 eV, ``population.K_GRID``) are built since PR #40 (2026-11-29).

The builder caches pahchem's bases on disk (``Population``'s ``cache_dir``). ``prepare`` builds them per (molecule,
shape) in parallel, and ``build_molecules`` then assembles and saves each molecule's kernels.
"""
from __future__ import annotations

import hashlib
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

#: 2 (2026-11-29): "pah_heating"; 3 (2026-12-17): split multiphoton kappa_mp(G0) (P4) & exact 2-basis L/H cosmic rays (P6);
#: 4 (2026-12-28): shifted super-H & deep-state pah_heating (C20/U54), 0.5 eV full-group normalisation (B1), physics_stamp (C14)
FORMAT_VERSION = 4
#: manual bump when kernel-side or unversioned joint-chain physics changes (part of ``physics_stamp``)
#: 2 (2026-12-28): hot_gas=True default (U52), coll_cooling, fold observable (U45), and uncontaminated ion_recomb
KERNEL_PHYSICS_VERSION = 2
#: default ``Population(..., deep_emission=...)`` for v4 GSD kernels (U54: photon-driven IR upper bound for deep/bare states)
DEFAULT_DEEP_EMISSION = True
#: default G0 nodes for multiphoton kappa_mp(G0) tables (matches pahchem's 13-point half-decade K_H_G0_GRID)
G0_MP_NODES = np.geomspace(1.0, 1e6, 13)
#: relative threshold above G0_LIN to classify a photon jump/observable column as multiphoton
MP_REL_TOL = 1e-6
#: pahchem Params beyond its defaults (R7; module docstring; U52 hot_gas baked into LT collision columns)
KERNEL_PARAMS = {"hydrogen_chain": "joint", "cosmic_rays": True, "hot_gas": True, "all_charges_live": True}
#: in-group slopes of the photon bases (F_nu ~ nu^-alpha, photon flux per eV ~ E^-(alpha + 1)): from a rising E^2 (a
#: hot star's Rayleigh-Jeans side) to a Wien-like E^-13 (a 10 kK star across 5.6-11.2 eV). The PAHrt-Lean guidelines'
#: four (the frozen kernels had seven)
ALPHAS = (-3.0, 1.0, 5.0, 12.0)
#: the photon bases' G0: pahchem's lowest multiphoton-table node (``population.K_H_G0_GRID[0]``), so no basis holds its
#: extrapolation below the grid
G0_LIN = 1.0
#: the regulariser: G0 (its photon part cancels in the differences), n_e and n(H I) [cm^-3]
G0_TINY = 1e-30
N_REG = 1.0
#: the photon bases' temperature [K]
T_PHOTON_K = 100.0
#: log10 T [K] of the collision columns (3 K - 1e8 K; hot gas and cosmic rays are P6's)
LT = np.round(np.arange(0.5, 8.0 + 1e-9, 0.1), 6)
OBSERVABLES = ("heating", "pah_heating", "cooling", "coll_cooling", "absorbed", "carbon_erode", "carbon_cat", "fold",
               "h2", "h_uptake", "e_source", "ion_recomb")
#: the bare skeleton's destruction keys of ``joint_state_observables`` that are not channels
_NOT_CHANNELS = {"C2H2", "explosions", "Cp", "Cp_atoms", "cr_beyond", "hot_beyond", "knockout", "events", "carbon",
                 "h2", "heating", "cooling", "coll_cooling", "absorbed"}


def standard_groups():
    """(L0, L1) [eV] of the eight standard CALIMA/RTZ groups, 0.1 eV - 0.5 keV."""
    from pycalima.models.dust_charge.rt_group_charging import DEFAULT_GROUP_L0, DEFAULT_GROUP_L1

    return np.asarray(DEFAULT_GROUP_L0, float), np.asarray(DEFAULT_GROUP_L1, float)


def agn_groups():
    """(L0, L1) [eV] of the twelve AGN groups to 10 keV (``charging.AGN_GROUPS``; optional, R3)."""
    from pycalima.gsd.charging import AGN_GROUP_L0, AGN_GROUP_L1

    return np.asarray(AGN_GROUP_L0, float), np.asarray(AGN_GROUP_L1, float)


#: the lowest photon energy pahchem integrates over [eV] (literal matching ``population.E_PH_MIN_EV`` = 0.5 eV to keep
#: the ``pahchem`` import lazy). Groups with L0 < KERNEL_E_MIN_EV < L1 normalise ``f_unit`` and ``e_mean`` to the full
#: [L0, L1] power law so runtime ``F_g * kappa_g`` is exact per full-group photon (B1).
KERNEL_E_MIN_EV = 0.5


def group_validity(L0, L1):
    """(valid[g], why[g]): the groups the kernels are built for, and why the others are not (module docstring)."""
    L0, L1 = np.asarray(L0, float), np.asarray(L1, float)
    if L0.shape != L1.shape or np.any(L0 <= 0.0) or np.any(L1 <= L0):
        raise ValueError("each group needs 0 < L0 < L1")
    valid = L1 > KERNEL_E_MIN_EV
    why = tuple("" if v else f"below the kernels' lowest photon energy ({KERNEL_E_MIN_EV:g} eV)" for v in valid)
    return valid, why


def electrons_per_event(name):
    """Free electrons a photon- or collision-driven event of process ``name`` makes (negative: captured).

    - "ionisation (dZ +j)...", "electron capture (dZ -1)" and "deposit dZ d, ..." make the charge step in their name.
      A proton emitted or lost takes no electron, so it is the name's step, not the process's dZ.
    - Associative detachment frees 1.
    - Every other process frees 0.

    The ions' steps are not counted here; ``build_anchor`` gives them 0."""
    if name.startswith(("ionisation (dZ", "electron capture (dZ", "deposit dZ")):
        return int(name.split("dZ ")[1].split(")")[0].split(",")[0])
    return 1 if name == "associative detachment" else 0


def carbon_split(W, nc, channels):
    """(erode, cat) [C atoms s^-1 per molecule in each state] of one molecule's ``joint_state_observables`` W
    (module docstring): ``channels`` {name: C atoms lost} of the bare skeleton (``population.bare_channels``)."""
    erode = sum(n * W[c] for c, n in channels.items()) + 2.0 * W["C2H2"] + W["knockout"] + W["Cp_atoms"]
    cat = nc * (W["explosions"] + W["cr_beyond"] + W["hot_beyond"])
    scale = float(np.max(np.abs(W["carbon"]))) if np.size(W["carbon"]) else 0.0
    if np.max(np.abs(erode + cat - W["carbon"]), initial=0.0) > 1e-12 * scale:
        raise ValueError("carbon_erode + carbon_cat differ from pahchem's carbon: a destruction key is not split")
    return erode, cat


def photon_environment(g0, alpha, lo, hi, n_e=N_REG, n_h=N_REG, T=T_PHOTON_K, ions=()):
    """A pahchem ``Environment`` with the band-limited power law F_nu ~ nu^-alpha on [lo, hi] eV at ``g0``."""
    from pycalima.pahchem.baseline import Environment

    return Environment("pah_kernels", float(g0), float(n_h), float(n_e), float(T), teff_k=None, ions=tuple(ions),
                       optical_isrf=0.0, field_powerlaw=float(alpha), field_e_min_ev=float(lo), field_e_max_ev=float(hi))


def _powerlaw_integral(p, a, b):
    """Exact integral of E^(p - 1) dE from a to b (a, b > 0)."""
    if abs(p) < 1e-12:
        return float(np.log(b / a))
    return float((b**p - a**p) / p)


def band_photons(env, full_lo=None):
    """(photon flux [cm^-2 s^-1], mean photon energy [eV]) of ``env``'s field at G0 = 1 (pahchem's ``env_field``).
    When ``full_lo`` < ``env.field_e_min_ev`` (a group straddling ``KERNEL_E_MIN_EV``), extends the same power-law
    amplitude F_nu ~ nu^-alpha down to ``full_lo`` so ``f_unit`` and ``e_mean`` cover the full RT group [full_lo, hi]."""
    from pycalima.pahchem import population as P

    f = P.env_field(replace(env, g0=1.0))
    E, n = f.energy_ev, f.photon_flux
    flux = float(np.trapezoid(n, E))
    lo = float(env.field_e_min_ev)
    hi = float(env.field_e_max_ev)
    if full_lo is not None and float(full_lo) < lo:
        alpha = float(env.field_powerlaw)
        fl = float(full_lo)
        n_full = _powerlaw_integral(-alpha, fl, hi)
        n_sub = _powerlaw_integral(-alpha, lo, hi)
        u_full = _powerlaw_integral(1.0 - alpha, fl, hi)
        return flux * (n_full / n_sub), u_full / n_full
    return flux, float(np.trapezoid(n * E, E)) / flux


def kernel_params(params_kw=None):
    """pahchem ``Params`` of the kernels: ``KERNEL_PARAMS`` and ``params_kw`` over its defaults (the joint chain
    always). Rejects non-``'grid_top'`` ``passage_multifragmentation`` fast before building (UNRESOLVED U49:
    ``carbon_split`` books ``N_C`` per beyond passage)."""
    from pycalima.pahchem import population as P

    kw = {**KERNEL_PARAMS, **(params_kw or {})}
    if kw["hydrogen_chain"] != "joint":
        raise ValueError("the kernels read the joint (Z, N_H) chain: hydrogen_chain must be 'joint'")
    pm = kw.get("passage_multifragmentation", "grid_top")
    if pm != "grid_top":
        raise ValueError(f"AnchorKernels.carbon_split currently requires passage_multifragmentation='grid_top' "
                         f"(UNRESOLVED U49), got {pm!r}")
    return P.Params(**kw)


def population(mol, params_kw=None, cache_dir=None, deep_emission=DEFAULT_DEEP_EMISSION):
    """pahchem's ``Population`` of the molecule ``mol`` with ``kernel_params``; its bases are cached in ``cache_dir``
    (default model_data/pahchem_population_basis)."""
    from pycalima import _paths
    from pycalima.pahchem import population as P

    cache = _paths.get_model_data_dir() / "pahchem_population_basis" if cache_dir is None else Path(cache_dir)
    return P.Population([mol], {"all": (1.0, 1e4)}, params=kernel_params(params_kw), cache_dir=cache,
                        deep_emission=bool(deep_emission))


def _molecule_digest(mol):
    """Compact SHA-1 digest of a molecule's structure, thresholds, and vibrational modes (for ``physics_stamp``)."""
    from pycalima.pahchem import _keys

    h = hashlib.sha1()
    _keys._feed(h, (int(mol.nc), int(mol.nh), sorted((str(k), int(v)) for k, v in mol.edges.items()),
                    sorted((int(z), float(e)) for z, e in getattr(mol, "ionisation_ev", {}).items())))
    for z in sorted(mol.species):
        sp = mol.species[z]
        _keys._feed(h, (int(z), np.asarray(sp.freqs_cm, float), np.asarray(sp.einstein_a, float)))
    return h.hexdigest()[:16]


def current_physics_stamp(params=None, *, mol=None, L0=None, L1=None, alphas=ALPHAS, lt=LT, ions=None,
                          mp_g0=G0_MP_NODES, include_cr=None, deep_emission=DEFAULT_DEEP_EMISSION):
    """Deterministic JSON-safe physics & build-input stamp for FORMAT_VERSION = 4 kernels (UNRESOLVED C14)."""
    from pycalima.pahchem import _keys
    from pycalima.pahchem import group_tables as GT

    p = kernel_params() if params is None else params
    if L0 is None or L1 is None:
        L0, L1 = standard_groups()
    ions_t = tuple(GT.ION_NAMES if ions is None else ions)
    inc_cr = bool(p.cosmic_rays) if include_cr is None else bool(include_cr)
    stamp = {
        "kernel_physics_version": int(KERNEL_PHYSICS_VERSION),
        "physics_salt": _keys.physics_salt(uv=p.uv_cross_section).decode(),
        "params_hash": _keys.params_hash(p),
        "cr_version": int(_keys.CR_VERSION),
        "hot_version": int(_keys.HOT_VERSION),
        "escape_version": int(_keys.ESCAPE_VERSION),
        "bare_version": int(_keys.BARE_VERSION),
        "bare_rf_version": int(_keys.BARE_RF_VERSION),
        "superh_version": int(_keys.SUPERH_VERSION),
        "deep_c2h2_version": int(_keys.DEEP_C2H2_VERSION),
        "deep_emit_version": int(_keys.DEEP_EMIT_VERSION),
        "kernel_e_min_ev": float(KERNEL_E_MIN_EV),
        "deep_emission": bool(deep_emission),
        "include_cr": inc_cr,
        "L0": [float(x) for x in np.asarray(L0, float)],
        "L1": [float(x) for x in np.asarray(L1, float)],
        "alphas": [float(x) for x in np.asarray(alphas, float)],
        "lt": [float(x) for x in np.asarray(lt, float)],
        "ions": list(ions_t),
        "mp_g0": None if mp_g0 is None else [float(x) for x in np.asarray(mp_g0, float)],
    }
    if mol is not None:
        stamp["molecule_digest"] = _molecule_digest(mol)
    return stamp


def _warn_if_stale_stamp(path, anc):
    """Emit a UserWarning if ``anc`` has no v4 ``physics_stamp`` or its stamp differs from the live code/data."""
    if anc.physics_stamp is None:
        warnings.warn(f"{path}: kernel file has no FORMAT_VERSION=4 physics_stamp; rebuild recommended",
                      UserWarning, stacklevel=3)
        return
    try:
        from pycalima.pahchem import population as P

        valid_fields = {f.name for f in P.Params.__dataclass_fields__.values()}
        raw_kw = anc.meta.get("kernel_params") or {}
        # Skip non-JSON dataclass objects serialized as strings (e.g. DisruptionLaw) so defaults aren't corrupted
        p_kw = {}
        for k, v in raw_kw.items():
            if k not in valid_fields:
                continue
            if k == "disruption" and isinstance(v, (str, dict)):
                continue
            p_kw[k] = tuple(v) if isinstance(v, list) else v
        p = kernel_params(p_kw)
        ions = tuple(k for k in anc.coll_kinds if k not in ("e", "H"))
        expected = current_physics_stamp(
            p, L0=anc.L0, L1=anc.L1, alphas=anc.alphas, lt=anc.lt, ions=ions,
            mp_g0=anc.mp_g0, include_cr=(anc.cr_L is not None),
            deep_emission=bool(anc.physics_stamp.get("deep_emission", DEFAULT_DEEP_EMISSION)),
        )
    except Exception as exc:
        warnings.warn(f"{path}: could not verify physics_stamp ({exc})", UserWarning, stacklevel=3)
        return
    diffs = [k for k in expected if anc.physics_stamp.get(k) != expected[k]]
    if diffs:
        warnings.warn(f"{path}: stale kernel physics_stamp (differs in {', '.join(diffs)}); rebuild recommended",
                      UserWarning, stacklevel=3)


def _pah_heating(pop, env, net):
    """W[Z, N_H] [erg s^-1 per molecule in the state]: the PAH heating (module docstring) on ``net``'s states, the bases'
    IR power at the state's G0 (via ``Population.joint_state_powers``: ladder + shifted super-H + deep/ch_split states;
    deep photon bases include ``k_up * recomb_ev``, matching ``pahchem.energy_budget``) and the deposits'
    (``joint_deposit_powers``) summed over the charges that emit them (zero on deep states)."""
    from pycalima.pahchem import chemistry, dos
    from pycalima.pahchem import population as P

    lo = int(net.charges[0]) - pop.zmin
    E = pop.joint_state_powers(P.field_shape(env))[0][lo:lo + len(net.charges), :len(net.nh_values)]
    return (env.g0 * E + pop.joint_deposit_powers(env)[0].sum(axis=0)) * (chemistry.EV_ERG / dos.CM_PER_EV)


def _cr_only_env(env, zeta_cr):
    """Return ``env`` with ``zeta_cr`` set and a zero-weight ``cr_uv`` part so ``Population._cell_env`` does not
    auto-inject CR-induced UV photons into direct-CR kernel columns (UNRESOLVED U61: GSD supplies CR-UV via radiation
    groups, and ``G0_TINY`` would otherwise divide ``cr_uv.scale`` by 1e-30)."""
    from pycalima.pahchem import cr_uv, population as P

    cr_part = (("cr_uv", P.CR_UV_SOURCE, float(env.cr_uv_x_h2), cr_uv.signature(P.CR_UV_SOURCE)), 0.0)
    return replace(env, zeta_cr=zeta_cr, field_cr_uv=None, field_sum=((P.field_shape(env), 1.0), cr_part))


def _read(pop, env):
    """(charges, nh_values, {(name, dZ, dN_H, H2): rate[Z, N_H]}, {observable: W[Z, N_H]}) of the population's one
    molecule at ``env``: its joint network's processes, and the observables of ``joint_state_observables`` ("heating",
    "cooling", "absorbed", and carbon split by ``carbon_split``) and "pah_heating" (``_pah_heating``)."""
    from pycalima.pahchem import population as P

    net = pop.joint_networks(env)[0]
    W = pop.joint_state_observables(env)[0]
    mol = pop.library[0]
    procs = {}
    for p in net.processes:
        key = (p.name, int(p.dz), int(p.dnh), int(p.h2_released))
        procs[key] = procs.get(key, 0.0) + p.rate
    obs = {k: np.asarray(W[k], float) for k in ("heating", "cooling", "absorbed")}
    obs["coll_cooling"] = np.asarray(W.get("coll_cooling", np.zeros_like(obs["cooling"])), float)
    obs["pah_heating"] = _pah_heating(pop, env, net)
    channels = {name: n for name, n, *_ in P.bare_channels(mol, pop.p)}
    extra = set(W) - _NOT_CHANNELS - set(channels)
    if extra:
        raise ValueError(f"{mol.name}: unknown destruction keys {sorted(extra)} in joint_state_observables")
    obs["carbon_erode"], obs["carbon_cat"] = carbon_split(W, float(mol.nc), channels)
    obs["fold"] = np.asarray(W.get("fold", np.zeros_like(obs["carbon_erode"])), float)
    if getattr(env, "ions", ()):
        ion_up = pop._ion_up(env)[0]
        lo = net.charges[0] - pop.zmin
        nz, nn = net.shape
        obs["ion_recomb"] = np.repeat(np.asarray(ion_up[lo:lo + nz], float)[:, None], nn, axis=1)
    else:
        obs["ion_recomb"] = np.zeros_like(obs["cooling"])
    return net.charges, net.nh_values, procs, obs


@dataclass
class AnchorKernels:
    """One anchor's kernels on its states (``charges`` x ``nh_values``; every charge of its ladder, module docstring).

    - ``jumps``: the (dZ, dN_H) of each merged jump; ``observables``: ``OBSERVABLES``.
    - Groups: ``L0``, ``L1`` [eV], ``valid``, ``why``; ``alphas``; ``e_mean`` [G, A], the mean photon energy of each
      basis [eV]; ``f_unit`` [G, A], its group photon flux at G0 = 1 [cm^-2 s^-1].
    - ``photon_k`` [G, A, J, Z, N]: kappa [cm^2]; ``photon_w`` [G, A, O, Z, N]: the observables per unit flux.
    - ``lt``: log10 T [K]; ``coll_kinds``: "e", "H", then the ions; ``coll_cols``: (kind, "jump" or "obs", index) of each
      stored column; ``coll`` [C, T, Z, N]: the columns per unit density [cm^3 s^-1, or the observable's unit times
      cm^3].
    - ``params``: the pahchem Params (``dataclasses.asdict``); ``meta``: the build's other settings.
    - FORMAT_VERSION = 3 optional fields: ``mp_g0`` [n_g0], ``mp_cols`` (``("jump"|"obs", index)``),
      ``mp_k`` [M, G, A, n_g0, Z, N] (multiphoton ``kappa_mp(G0)``), ``cr_cols``, ``cr_L`` [C_cr, Z, N],
      ``cr_H`` [C_cr, Z, N] (exact 2-basis Padovani+18 cosmic-ray rates)."""

    name: str
    nc: int
    nh0: int
    edges: dict
    charges: tuple
    nh_values: tuple
    jumps: tuple
    L0: np.ndarray
    L1: np.ndarray
    valid: np.ndarray
    why: tuple
    alphas: np.ndarray
    e_mean: np.ndarray
    f_unit: np.ndarray
    photon_k: np.ndarray
    photon_w: np.ndarray
    lt: np.ndarray
    coll_kinds: tuple
    coll_cols: tuple
    coll: np.ndarray
    params: dict
    meta: dict
    observables: tuple = OBSERVABLES
    # -- FORMAT_VERSION = 3 optional fields (appended with defaults for v2 & positional-constructor compatibility) --
    mp_g0: np.ndarray | None = None          # [n_g0] G0 nodes of multiphoton kappa_mp (typically 1..1e6)
    mp_cols: tuple = ()                      # (("jump"|"obs", index), ...) columns with G0-dependent kappa_mp
    mp_k: np.ndarray | None = None           # [M, G, A, n_g0, Z, N] kappa_mp [cm^2 or obs*cm^2]
    cr_cols: tuple = ()                      # (("jump"|"obs", index), ...) columns with cosmic-ray rates
    cr_L: np.ndarray | None = None           # [C_cr, Z, N] unscaled Padovani+18 L-basis rates
    cr_H: np.ndarray | None = None           # [C_cr, Z, N] unscaled Padovani+18 H-basis rates
    # -- FORMAT_VERSION = 4 optional field --
    physics_stamp: dict | None = None        # physics & build-input digest (C14)

    @property
    def shape(self):
        return len(self.charges), len(self.nh_values)

    @property
    def has_v3(self) -> bool:
        """True if this anchor carries FORMAT_VERSION = 3+ multiphoton or cosmic-ray tables."""
        return self.mp_g0 is not None or self.cr_L is not None

    # -- file format -------------------------------------------------------------------------------------------
    def save(self, path):
        """Write the kernels to ``path`` (npz: the arrays and a JSON header; version 4 when ``physics_stamp`` is
        present, else 3 when v3 arrays present, else 2)."""
        ver = 4 if self.physics_stamp is not None else (3 if self.has_v3 else 2)
        head = {"version": ver, "name": self.name, "nc": int(self.nc), "nh0": int(self.nh0),
                "edges": {k: int(v) for k, v in self.edges.items()}, "charges": [int(z) for z in self.charges],
                "nh_values": [int(n) for n in self.nh_values], "jumps": [list(map(int, j)) for j in self.jumps],
                "why": list(self.why), "coll_kinds": list(self.coll_kinds),
                "coll_cols": [[k, b, int(i)] for k, b, i in self.coll_cols], "observables": list(self.observables),
                "params": self.params, "meta": self.meta}
        arrays = dict(L0=self.L0, L1=self.L1, valid=self.valid, alphas=self.alphas, e_mean=self.e_mean,
                      f_unit=self.f_unit, photon_k=self.photon_k, photon_w=self.photon_w, lt=self.lt, coll=self.coll)
        if ver >= 3:
            head["mp_cols"] = [[b, int(i)] for b, i in self.mp_cols]
            head["cr_cols"] = [[b, int(i)] for b, i in self.cr_cols]
            if self.mp_g0 is not None and self.mp_k is not None:
                arrays["mp_g0"] = np.asarray(self.mp_g0, float)
                arrays["mp_k"] = np.asarray(self.mp_k, float)
            if self.cr_L is not None and self.cr_H is not None:
                arrays["cr_L"] = np.asarray(self.cr_L, float)
                arrays["cr_H"] = np.asarray(self.cr_H, float)
        if ver >= 4:
            head["physics_stamp"] = self.physics_stamp
        path = Path(path)
        tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
        try:
            np.savez_compressed(tmp, header=json.dumps(head, default=str), **arrays)
            os.replace(tmp, path)
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise

    @classmethod
    def load(cls, path, *, check_stamp=True):
        """The kernels written by ``save`` (supports format versions 2, 3, and 4). When ``check_stamp`` is True, emits a
        ``UserWarning`` if the file has no v4 ``physics_stamp`` or if its stamp differs from the live code/data."""
        with np.load(path) as d:
            head = json.loads(str(d["header"]))
            if head["version"] not in (2, 3, 4):
                raise ValueError(f"{path}: kernel format {head['version']}, expected 2, 3, or {FORMAT_VERSION}")
            arr = {k: d[k] for k in d.files if k != "header"}
        mp_cols = tuple((b, int(i)) for b, i in head.get("mp_cols", ()))
        cr_cols = tuple((b, int(i)) for b, i in head.get("cr_cols", ()))
        stamp = head.get("physics_stamp")
        anc = cls(head["name"], head["nc"], head["nh0"], head["edges"], tuple(head["charges"]),
                  tuple(head["nh_values"]), tuple(tuple(j) for j in head["jumps"]), arr["L0"], arr["L1"],
                  arr["valid"].astype(bool), tuple(head["why"]), arr["alphas"], arr["e_mean"], arr["f_unit"],
                  arr["photon_k"], arr["photon_w"], arr["lt"], tuple(head["coll_kinds"]),
                  tuple((k, b, int(i)) for k, b, i in head["coll_cols"]), arr["coll"], head["params"], head["meta"],
                  tuple(head["observables"]), arr.get("mp_g0"), mp_cols, arr.get("mp_k"), cr_cols,
                  arr.get("cr_L"), arr.get("cr_H"), stamp)
        if check_stamp:
            _warn_if_stale_stamp(path, anc)
        return anc

    # -- a cell's rates ----------------------------------------------------------------------------------------
    def slope_weights(self, g, egy=None):
        """(a0, a1, t) of group g: the slopes bracketing the mean photon energy ``egy`` [eV], linear in it and clamped to
        the bases' range; ``egy`` None: the slope alpha = 1."""
        if egy is None:
            a = int(np.argmin(np.abs(self.alphas - 1.0)))
            return a, a, 0.0
        em = self.e_mean[g]
        order = np.argsort(em)
        x = em[order]
        if egy <= x[0]:
            return int(order[0]), int(order[0]), 0.0
        if egy >= x[-1]:
            return int(order[-1]), int(order[-1]), 0.0
        j = int(np.searchsorted(x, egy)) - 1
        return int(order[j]), int(order[j + 1]), float((egy - x[j]) / (x[j + 1] - x[j]))

    def _t_weights(self, T):
        lt = np.log10(T)
        j = int(np.clip(np.searchsorted(self.lt, lt) - 1, 0, self.lt.size - 2))
        return j, float(np.clip((lt - self.lt[j]) / (self.lt[j + 1] - self.lt[j]), 0.0, 1.0))

    def _interp_t(self, p, j, u):
        """Column p at weight u between the T nodes j and j + 1: log rate linear in log T where both nodes are > 0, else
        linear (zeros, the signed electron columns)."""
        a, b = self.coll[p, j], self.coll[p, j + 1]
        pos = (a > 0.0) & (b > 0.0)
        la = np.log(np.where(pos, a, 1.0))
        lb = np.log(np.where(pos, b, 1.0))
        return np.where(pos, np.exp((1.0 - u) * la + u * lb), (1.0 - u) * a + u * b)

    def _densities(self, n_e, n_h, ions):
        dens = {"e": float(n_e), "H": float(n_h)}
        for ion, n in ions:
            if ion not in self.coll_kinds:
                raise ValueError(f"{self.name}: no collision columns for the ion {ion!r}")
            dens[ion] = dens.get(ion, 0.0) + float(n)
        return dens

    def _mp_weights(self, g0_arr):
        """Bracketing ``mp_g0`` indices and log-G0 interpolation weights for state-dependent ``g0_arr[Z, N]``.

        Clamped below ``mp_g0[0]`` (preserving v2 behaviour at G0 <= G0_LIN) and above ``mp_g0[-1]`` (1e6).
        """
        lg_nodes = np.log(self.mp_g0)
        lg = np.clip(np.log(np.maximum(g0_arr, self.mp_g0[0])), lg_nodes[0], lg_nodes[-1])
        idx = np.clip(np.searchsorted(lg_nodes, lg, side="right") - 1, 0, lg_nodes.size - 2)
        u = (lg - lg_nodes[idx]) / (lg_nodes[idx + 1] - lg_nodes[idx])
        nz, nn = self.shape
        iz, ih = np.indices((nz, nn))
        return idx, u, iz, ih

    @staticmethod
    def _interp_mp_with_weights(k_nodes, idx, u, iz, ih):
        """Log-log interpolate ``k_nodes[n_g0, Z, N]`` using precomputed ``_mp_weights``; linear in ln(G0) at zeros."""
        a = k_nodes[idx, iz, ih]
        b = k_nodes[idx + 1, iz, ih]
        pos = (a > 0.0) & (b > 0.0)
        la = np.log(np.where(pos, a, 1.0))
        lb = np.log(np.where(pos, b, 1.0))
        return np.where(pos, np.exp((1.0 - u) * la + u * lb), (1.0 - u) * a + u * b)

    def _interp_mp(self, k_nodes, g0_arr):
        """Log-log interpolate multiphoton kernel ``k_nodes[n_g0, Z, N]`` at state-dependent ``g0_arr[Z, N]``.

        Clamped below ``mp_g0[0]`` (preserving v2 behaviour at G0 <= G0_LIN) and above ``mp_g0[-1]`` (1e6).
        Where either bracketing node is <= 0, falls back to linear interpolation in ln(G0).
        """
        return self._interp_mp_with_weights(k_nodes, *self._mp_weights(g0_arr))

    def photon_rates(self, F, egy=None):
        """(K[J, Z, N] [s^-1], W[O, Z, N]): the photon-driven jumps and observables of the group photon fluxes ``F``
        [cm^-2 s^-1] (``egy``: each group's mean photon energy, or None). Groups that are not ``valid`` must carry no
        flux.

        For FORMAT_VERSION = 3 kernels with ``mp_k`` populated, multiphoton columns (``mp_cols``) are evaluated at the
        absorbed-power-weighted effective G0 per state (``G0_g = P_tot / P_unit_g``; reduces identically to pahchem
        ``F_g / f_unit_g`` for a single group and prevents spurious optical-band G0 inflation).
        """
        F = np.asarray(F, float)
        if F.shape != self.L0.shape:
            raise ValueError(f"{self.name}: {F.size} group fluxes for {self.L0.size} groups")
        if np.any(F < 0.0):
            raise ValueError("group photon fluxes must be >= 0")
        if np.any((F > 0.0) & ~self.valid):
            bad = list(np.nonzero((F > 0.0) & ~self.valid)[0])
            raise ValueError(f"{self.name}: flux in groups without kernels {bad}: {[self.why[g] for g in bad]}")
        K = np.zeros((len(self.jumps), *self.shape))
        W = np.zeros((len(self.observables), *self.shape))
        active = np.nonzero(F > 0.0)[0]
        if active.size == 0:
            return K, W
        weights = {}
        for g in active:
            a0, a1, t = self.slope_weights(g, None if egy is None else egy[g])
            weights[g] = (a0, a1, t)
            K += F[g] * ((1.0 - t) * self.photon_k[g, a0] + t * self.photon_k[g, a1])
            W += F[g] * ((1.0 - t) * self.photon_w[g, a0] + t * self.photon_w[g, a1])
        if self.mp_k is not None and self.mp_g0 is not None and len(self.mp_cols) > 0:
            obs_abs = self.observables.index("absorbed")
            P_tot = W[obs_abs].copy()
            # Remove linear contribution for multiphoton columns and replace with G0-dependent kappa_mp(G0_g)
            for block, idx in self.mp_cols:
                if block == "jump":
                    K[idx] = 0.0
                else:
                    W[idx] = 0.0
            for g in active:
                a0, a1, t = weights[g]
                # Interpolate the product f_unit * w_abs (G0=1 absorbed power) rather than factors separately,
                # so B1's inverse scaling of f_unit and w_abs in groups straddling KERNEL_E_MIN_EV cancels cleanly.
                f0, f1 = float(self.f_unit[g, a0]), float(self.f_unit[g, a1])
                p_unit_g = (1.0 - t) * (f0 * self.photon_w[g, a0, obs_abs]) + t * (f1 * self.photon_w[g, a1, obs_abs])
                g0_fallback = F[g] * ((1.0 - t) / max(f0, 1e-300) + t / max(f1, 1e-300))
                g0_g = np.where(p_unit_g > 0.0, P_tot / np.where(p_unit_g > 0.0, p_unit_g, 1.0), g0_fallback)
                mp_w = self._mp_weights(g0_g)
                for m, (block, idx) in enumerate(self.mp_cols):
                    k_nodes = (1.0 - t) * self.mp_k[m, g, a0] + t * self.mp_k[m, g, a1]
                    val = F[g] * self._interp_mp_with_weights(k_nodes, *mp_w)
                    if block == "jump":
                        K[idx] += val
                    else:
                        W[idx] += val
        return K, W

    def cr_rates(self, zeta_cr: float):
        """(K[J, Z, N] [s^-1], W[O, Z, N]): cosmic-ray jumps and observables at primary CR ionisation rate
        ``zeta_cr`` [s^-1 per H] (RAMSES-RTZ convention; ``zeta(H2) = 2 * zeta_cr``).

        Uses exact 2-basis Padovani+18 L/H blending via ``pahchem.cosmic_rays.blend_weights(zeta_cr)``. Raises on
        negative or non-finite ``zeta_cr``; returns zeros when ``zeta_cr == 0`` (and warns once if ``zeta_cr > 0`` on
        a v2 kernel lacking CR columns).
        """
        import warnings

        K = np.zeros((len(self.jumps), *self.shape))
        W = np.zeros((len(self.observables), *self.shape))
        z = float(zeta_cr)
        if not np.isfinite(z) or z < 0.0:
            raise ValueError(f"zeta_cr must be finite and >= 0, got {z}")
        if z == 0.0:
            return K, W
        if self.cr_L is None or self.cr_H is None:
            warnings.warn(
                f"{self.name}: zeta_cr={z:.3e} s^-1 requested on a v2 kernel without cosmic-ray columns; "
                "rebuild kernels with FORMAT_VERSION=3",
                RuntimeWarning,
                stacklevel=2,
            )
            return K, W
        if len(self.cr_cols) == 0:
            return K, W
        from pycalima.pahchem import cosmic_rays

        a_l, a_h = cosmic_rays.blend_weights(z)
        for p, (block, idx) in enumerate(self.cr_cols):
            val = a_l * self.cr_L[p] + a_h * self.cr_H[p]
            if block == "jump":
                K[idx] += val
            else:
                W[idx] += val
        return K, W

    def collision_rates(self, T, n_e, n_h, ions=()):
        """(K[J, Z, N] [s^-1], W[O, Z, N]): the collision-driven jumps and observables at T [K], n_e, n(H I) and the
        ions ((name, n [cm^-3]), ...), between the columns' T nodes as ``_interp_t`` (clamped to them)."""
        j, u = self._t_weights(T)
        dens = self._densities(n_e, n_h, ions)
        K = np.zeros((len(self.jumps), *self.shape))
        W = np.zeros((len(self.observables), *self.shape))
        for p, (kind, block, i) in enumerate(self.coll_cols):
            n = dens.get(kind, 0.0)
            if n == 0.0:
                continue
            v = n * self._interp_t(p, j, u)
            if block == "jump":
                K[i] += v
            else:
                W[i] += v
        return K, W

    def ion_rates(self, T):
        """{ion: K[J, Z, N]} [cm^3 s^-1]: each ion's jump columns per unit density at T."""
        j, u = self._t_weights(T)
        out = {}
        for p, (kind, block, i) in enumerate(self.coll_cols):
            if kind in ("e", "H") or block != "jump":
                continue
            K = out.setdefault(kind, np.zeros((len(self.jumps), *self.shape)))
            K[i] += self._interp_t(p, j, u)
        return out

    def ion_recomb_rates(self, T):
        """{ion: R[Z, N]} [cm^3 s^-1]: each ion's neutralisation (recombination / charge-transfer / mutual-neutralisation)
        rate per unit density at T, excluding hot-gas knockouts and friction-heat H/H2 loss. Falls back to summing
        ``ion_rates(T)`` on older or synthetic kernels that do not store ``ion_recomb`` columns."""
        if "ion_recomb" in self.observables:
            idx_ir = self.observables.index("ion_recomb")
            j, u = self._t_weights(T)
            out = {}
            for p, (kind, block, i) in enumerate(self.coll_cols):
                if kind in ("e", "H") or block != "obs" or i != idx_ir:
                    continue
                out[kind] = out.get(kind, np.zeros(self.shape)) + self._interp_t(p, j, u)
            if out:
                return out
        return {ion: K.sum(axis=0) for ion, K in self.ion_rates(T).items()}

    def rates(self, F, T, n_e, n_h, ions=(), egy=None, zeta_cr: float = 0.0):
        """(K[J, Z, N], W[O, Z, N]) of a cell: ``photon_rates`` + ``collision_rates`` + ``cr_rates(zeta_cr)``."""
        z = float(zeta_cr)
        if not np.isfinite(z) or z < 0.0:
            raise ValueError(f"zeta_cr must be finite and >= 0, got {z}")
        Kp, Wp = self.photon_rates(F, egy)
        Kc, Wc = self.collision_rates(T, n_e, n_h, ions)
        if z > 0.0:
            Kr, Wr = self.cr_rates(z)
            return Kp + Kc + Kr, Wp + Wc + Wr
        return Kp + Kc, Wp + Wc

    def network(self, K):
        """A pahchem ``network.PAHNetwork`` on the anchor's states with the merged jumps' rates K[J, Z, N]."""
        from pycalima.pahchem.network import PAHNetwork

        net = PAHNetwork(self.charges, self.nh_values)
        for (dz, dnh), r in zip(self.jumps, K, strict=True):
            if r.any():
                net.add(f"jump dZ {dz:+d} dN_H {dnh:+d}", r, dz, dnh)
        return net

    def outputs(self, F, W, T=None, ions=()):
        """{name: value} of the state F[Z, N] (any, e.g. a steady state) with observables W[O, Z, N]: f(Z) ("f(+1)",
        ...), "z_mean", "z_width", each observable, "carbon" (their sum), "alpha(<ion>)" [cm^3 s^-1] for each ion of
        ``ions`` at T, and the hydrogenation shares ("bare", "dehydrogenated", "intact", "superh", "dnh")."""
        z, nh = np.asarray(self.charges), np.asarray(self.nh_values)
        fz = F.sum(axis=1)
        out = {f"f({int(q):+d})": float(f) for q, f in zip(z, fz, strict=True)}
        out["z_mean"] = float(fz @ z)
        out["z_width"] = float(np.sqrt(max(fz @ z**2 - out["z_mean"] ** 2, 0.0)))
        for o, k in enumerate(self.observables):
            out[k] = float((W[o] * F).sum())
        out.setdefault("coll_cooling", 0.0)
        out.setdefault("fold", 0.0)
        out.setdefault("ion_recomb", 0.0)
        out["carbon"] = out["carbon_erode"] + out["carbon_cat"]
        if ions:
            Ki = self.ion_recomb_rates(T)
            for ion, _ in ions:
                out[f"alpha({ion})"] = float((Ki[ion] * F).sum()) if ion in Ki else 0.0
        fn = F.sum(axis=0)
        out["bare"] = float(fn[nh == 0].sum())
        out["dehydrogenated"] = float(fn[(nh > 0) & (nh < self.nh0)].sum())
        out["intact"] = float(fn[nh == self.nh0].sum())
        out["superh"] = float(fn[nh > self.nh0].sum())
        out["dnh"] = float(fn @ (nh - self.nh0))
        return out

    def solve(self, F, T, n_e, n_h, ions=(), egy=None, zeta_cr: float = 0.0):
        """(state F[Z, N], ``outputs``) of a cell: the steady state of the kernels' full network (pahchem's
        ``steady_state_closed``). When multiple closed classes exist (e.g. a photon-free molecular core with
        ``n_HI = 0`` where hydrogenation is frozen and each N_H row forms its own closed class), selects the closed
        class containing the intact hydrogenation row ``N_H = nh0``."""
        K, W = self.rates(F, T, n_e, n_h, ions, egy, zeta_cr=zeta_cr)
        net = self.network(K)
        try:
            state = net.steady_state_closed()
        except ValueError as exc:
            if "closed classes" not in str(exc):
                raise
            state = self._solve_frozen_h(net)
        return state, self.outputs(state, W, T, ions)

    def _solve_frozen_h(self, net):
        """Tie-break when hydrogenation is frozen (multiple closed classes): restrict to the closed class
        reachable from the intact ground state ``(Z = 0, N_H = self.nh0)`` and solve via GTH."""
        import scipy.sparse
        import scipy.sparse.csgraph
        from pycalima.pahchem.network import gth_banded

        nz, nn = self.shape
        order = np.arange(nz * nn).reshape(self.shape).T.ravel()
        R = net.transition_matrix()[np.ix_(order, order)]
        A = scipy.sparse.csr_matrix(R)
        ncomp, lab = scipy.sparse.csgraph.connected_components(A, directed=True, connection="strong")
        rows, cols = A.nonzero()
        leaky = np.zeros(ncomp, dtype=bool)
        if rows.size:
            leaky[np.unique(lab[rows][lab[rows] != lab[cols]])] = True
        closed = np.nonzero(~leaky)[0]
        # Locate intact ground state (N_H == nh0, Z == 0); rate_matrix uses index nh_idx * nz + z_idx
        nh_idx = int(np.argmin(np.abs(np.asarray(self.nh_values) - self.nh0)))
        z_idx = int(np.argmin(np.abs(np.asarray(self.charges))))
        start = nh_idx * nz + z_idx
        c_start = int(lab[start])
        if c_start in closed:
            chosen = c_start
        else:
            # Follow reachability from intact ground state to a closed class
            reach = set(scipy.sparse.csgraph.breadth_first_order(A, start, directed=True, return_predecessors=False))
            hit = [c for c in closed if any(int(lab[s]) == c for s in reach)]
            chosen = hit[0] if hit else int(closed[0])
        sub = np.flatnonzero(lab == chosen)
        p = np.zeros(R.shape[0], float)
        if sub.size == 1:
            p[sub[0]] = 1.0
        else:
            R_sub = R[np.ix_(sub, sub)]
            i, j = np.nonzero(R_sub)
            band = int(np.max(np.abs(i - j))) if i.size else 0
            p_sub = gth_banded(R_sub, band)
            if p_sub is None:
                raise ValueError("selected closed class is not irreducible")
            p[sub] = p_sub
        return p.reshape(nn, nz).T


#: round-off allowed below 0 in a basis difference (clipped to 0), relative to each state's larger term, and
#: ``DIFF_FLOOR`` of the larger term's maximum over the states (where a step's deposits move all of it, its residual is
#: round-off of the step, whatever G0); beyond it the build raises
DIFF_RTOL = 1e-10
DIFF_FLOOR = 1e-14


def _clip(d, a, b, what):
    """d = a - b with the round-off below 0 set to 0; raises past ``DIFF_RTOL`` of max(|a|, |b|) plus ``DIFF_FLOOR``
    of its maximum over the states."""
    big = np.maximum(np.abs(a), np.abs(b))
    tol = DIFF_RTOL * big + DIFF_FLOOR * float(np.max(big, initial=0.0))
    if np.any(d < -tol):
        raise ValueError(f"{what}: a basis difference is negative beyond round-off ({float(d.min()):.3e})")
    return np.where(d < 0.0, 0.0, d)


def _diff(on, reg, scale, ion=False):
    """({jump (dZ, dN_H): rate}, {observable: W}) of (on - reg) / scale (``_read`` tuples), differenced process by process
    (a process of the regulariser cancels exactly) and then merged. "h2", "h_uptake" and "e_source" come from the
    processes (``electrons_per_event``; ``ion``: the ions' steps, which free none)."""
    _, _, p1, o1 = on
    _, _, p0, o0 = reg
    zero = np.zeros_like(next(iter(o1.values())))
    jumps = {}
    obs = {k: _clip(o1[k] - o0[k], o1[k], o0[k], k) / scale for k in o1}
    obs.update(h2=zero.copy(), h_uptake=zero.copy(), e_source=zero.copy())
    for key in set(p1) | set(p0):
        a, b = p1.get(key, zero), p0.get(key, zero)
        r = _clip(a - b, a, b, key[0]) / scale
        if not r.any():
            continue
        name, dz, dnh, h2 = key
        jumps[(dz, dnh)] = jumps.get((dz, dnh), 0.0) + r
        obs["h2"] += h2 * r
        if dnh > 0:
            obs["h_uptake"] += dnh * r
        if not ion:
            obs["e_source"] += electrons_per_event(name) * r
    return jumps, obs


def build_anchor(mol, L0=None, L1=None, alphas=ALPHAS, lt=LT, ions=None, params_kw=None, cache_dir=None,
                 mp_g0=G0_MP_NODES, include_cr=None, deep_emission=DEFAULT_DEEP_EMISSION, hot_workers=None):
    """``AnchorKernels`` (FORMAT_VERSION = 4) of the pahchem molecule ``mol`` on groups [L0, L1] (default
    ``standard_groups``), with in-group slopes ``alphas``, collision columns on ``lt``, multiphoton ``kappa_mp(G0)``
    tables on ``mp_g0`` (set ``mp_g0=None`` to skip), exact 2-basis Padovani+18 L/H cosmic-ray columns
    (``include_cr=None`` follows ``kernel_params(params_kw).cosmic_rays``), and ``deep_emission`` (default True)."""
    from pycalima.pahchem import _keys, cosmic_rays
    from pycalima.pahchem import group_tables as GT
    from pycalima.pahchem import population as P

    if L0 is None or L1 is None:
        L0, L1 = standard_groups()
    L0, L1 = np.asarray(L0, float), np.asarray(L1, float)
    alphas, lt = np.asarray(alphas, float), np.asarray(lt, float)
    mp_nodes = None if mp_g0 is None else np.asarray(mp_g0, float)
    if mp_nodes is not None and (mp_nodes.ndim != 1 or mp_nodes.size < 2 or not np.all(np.diff(mp_nodes) > 0.0)
                                 or not np.isclose(mp_nodes[0], G0_LIN)):
        raise ValueError(f"mp_g0 must be strictly increasing starting at G0_LIN={G0_LIN}")
    ions = tuple(GT.ION_NAMES if ions is None else ions)
    valid, why = group_validity(L0, L1)
    if not valid.any():
        raise ValueError(f"no group with kernels: every group has L1 <= {KERNEL_E_MIN_EV:g} eV")
    pop = population(mol, params_kw, cache_dir, deep_emission=deep_emission)
    include_cr = bool(pop.p.cosmic_rays) if include_cr is None else bool(include_cr)
    own = pop.library[0]
    G, A = L0.size, alphas.size
    e_mean, f_unit = np.zeros((G, A)), np.zeros((G, A))
    states = None

    def read(env):
        nonlocal states
        r = _read(pop, env)
        if states is None:
            states = (r[0], r[1])
        elif (r[0], r[1]) != states:
            raise ValueError(f"{mol.name}: the joint network's states differ between bases ({r[0]} x {len(r[1])})")
        return r

    if pop.p.hot_gas:
        # Prepare electron hot passages at T_PHOTON_K once before photon bases so build_molecules(workers>1) never
        # spawns a nested ProcessPoolExecutor inside the photon loop.
        pop.prepare_hot(T_PHOTON_K, workers=hot_workers, ions=())
    photon = {}
    photon_mp = {}
    for g in np.nonzero(valid)[0]:
        lo, hi = max(L0[g], KERNEL_E_MIN_EV), L1[g]
        for a, alpha in enumerate(alphas):
            f_unit[g, a], e_mean[g, a] = band_photons(photon_environment(1.0, alpha, lo, hi), full_lo=L0[g])
            reg = read(photon_environment(G0_TINY, alpha, lo, hi))
            photon[(g, a)] = _diff(read(photon_environment(G0_LIN, alpha, lo, hi)), reg, G0_LIN * f_unit[g, a])
            if mp_nodes is not None:
                photon_mp[(g, a, 0)] = photon[(g, a)]
                for ig in range(1, mp_nodes.size):
                    g0_m = float(mp_nodes[ig])
                    photon_mp[(g, a, ig)] = _diff(read(photon_environment(g0_m, alpha, lo, hi)), reg,
                                                  g0_m * f_unit[g, a])
    # Collision & CR basis: pin to the first valid FUV/UV group (L1 >= 5 eV, else L0 >= 1 eV, else first valid)
    valid_idx = np.nonzero(valid)[0]
    fuv_idx = [int(g) for g in valid_idx if L1[g] >= 5.0] or [int(g) for g in valid_idx if L0[g] >= 1.0]
    g_b = fuv_idx[0] if fuv_idx else int(valid_idx[0])
    lo_b, hi_b, a_b = max(L0[g_b], KERNEL_E_MIN_EV), L1[g_b], alphas[0]
    kinds = ("e", "H", *ions)
    coll = {}
    for t, lgt in enumerate(lt):
        T_k = 10.0**lgt
        if pop.p.hot_gas:
            # Batch-prepare electrons + all ions once per T node to avoid spawning per-ion pools inside _hot_rates
            pop.prepare_hot(T_k, workers=hot_workers, ions=ions)
        env0 = photon_environment(G0_TINY, a_b, lo_b, hi_b, T=T_k)
        reg = read(env0)
        for kind in kinds:
            env = (replace(env0, n_e=N_REG + 1.0) if kind == "e" else replace(env0, n_h=N_REG + 1.0) if kind == "H"
                   else replace(env0, ions=((kind, 1.0),)))
            coll[(kind, t)] = _diff(read(env), reg, 1.0, ion=kind not in ("e", "H"))
    # Exact 2-basis Padovani+18 L/H cosmic-ray columns at ZETA_L -> (1, 0) and ZETA_H -> (0, 1)
    cr_raw = {}
    if include_cr:
        env_cr0 = photon_environment(G0_TINY, a_b, lo_b, hi_b)
        reg_cr = read(env_cr0)
        zeta_l = cosmic_rays.shape_zeta("L", cosmic_rays.STANDARD_COLUMN) / cosmic_rays.H2_PER_H
        zeta_h = cosmic_rays.shape_zeta("H", cosmic_rays.STANDARD_COLUMN) / cosmic_rays.H2_PER_H
        cr_raw["L"] = _diff(read(_cr_only_env(env_cr0, zeta_l)), reg_cr, 1.0)
        cr_raw["H"] = _diff(read(_cr_only_env(env_cr0, zeta_h)), reg_cr, 1.0)
    keys = set()
    for jumps, _ in list(photon.values()) + list(photon_mp.values()) + list(coll.values()) + list(cr_raw.values()):
        keys |= {k for k, r in jumps.items() if np.any(r != 0.0)}
    jumps = tuple(sorted(keys))
    shape = (len(states[0]), len(states[1]))
    pk = np.zeros((G, A, len(jumps), *shape))
    pw = np.zeros((G, A, len(OBSERVABLES), *shape))
    for (g, a), (jr, ob) in photon.items():
        for j, key in enumerate(jumps):
            pk[g, a, j] = jr.get(key, 0.0)
        for o, k in enumerate(OBSERVABLES):
            pw[g, a, o] = ob[k]
    # Compact multiphoton columns: keep only jumps/observables whose kappa(G0) varies with G0 beyond MP_REL_TOL
    mp_cols, mp_data = [], []
    if mp_nodes is not None:
        n_g0 = mp_nodes.size
        for j, key in enumerate(jumps):
            arr = np.zeros((G, A, n_g0, *shape))
            for (g, a, ig), (jr, _) in photon_mp.items():
                arr[g, a, ig] = jr.get(key, 0.0)
            ref = arr[:, :, 0:1]
            scale = np.maximum(np.max(np.abs(arr)), np.max(np.abs(ref)))
            if scale > 0.0 and np.max(np.abs(arr - ref)) > MP_REL_TOL * scale:
                mp_cols.append(("jump", j))
                mp_data.append(arr)
        for o, k in enumerate(OBSERVABLES):
            arr = np.zeros((G, A, n_g0, *shape))
            for (g, a, ig), (_, ob) in photon_mp.items():
                arr[g, a, ig] = ob[k]
            ref = arr[:, :, 0:1]
            scale = np.maximum(np.max(np.abs(arr)), np.max(np.abs(ref)))
            if scale > 0.0 and np.max(np.abs(arr - ref)) > MP_REL_TOL * scale:
                mp_cols.append(("obs", o))
                mp_data.append(arr)
    mp_k = np.array(mp_data) if mp_data else (np.zeros((0, G, A, mp_nodes.size, *shape)) if mp_nodes is not None else None)
    # Compact cosmic-ray L/H columns
    cr_cols, cr_l_list, cr_h_list = [], [], []
    if include_cr:
        for j, key in enumerate(jumps):
            rl = cr_raw["L"][0].get(key, np.zeros(shape))
            rh = cr_raw["H"][0].get(key, np.zeros(shape))
            if np.any(rl != 0.0) or np.any(rh != 0.0):
                cr_cols.append(("jump", j))
                cr_l_list.append(rl)
                cr_h_list.append(rh)
        for o, k in enumerate(OBSERVABLES):
            rl, rh = cr_raw["L"][1][k], cr_raw["H"][1][k]
            if np.any(rl != 0.0) or np.any(rh != 0.0):
                cr_cols.append(("obs", o))
                cr_l_list.append(rl)
                cr_h_list.append(rh)
    cr_L = np.array(cr_l_list) if cr_l_list else (np.zeros((0, *shape)) if include_cr else None)
    cr_H = np.array(cr_h_list) if cr_h_list else (np.zeros((0, *shape)) if include_cr else None)
    cols, data = [], []
    for kind in kinds:
        for j, key in enumerate(jumps):
            c = np.array([coll[(kind, t)][0].get(key, np.zeros(shape)) for t in range(lt.size)])
            if np.any(c != 0.0):
                cols.append((kind, "jump", j))
                data.append(c)
        for o, k in enumerate(OBSERVABLES):
            c = np.array([coll[(kind, t)][1][k] for t in range(lt.size)])
            if np.any(c != 0.0):
                cols.append((kind, "obs", o))
                data.append(c)
    stamp = current_physics_stamp(pop.p, mol=own, L0=L0, L1=L1, alphas=alphas, lt=lt, ions=ions, mp_g0=mp_nodes,
                                  include_cr=include_cr, deep_emission=pop._deep_on())
    meta = {"g0_lin": G0_LIN, "g0_tiny": G0_TINY, "n_reg": N_REG, "t_photon_k": T_PHOTON_K,
            "kernel_params": {**KERNEL_PARAMS, **(params_kw or {})}, "source": own.name,
            "cr_convention": "primary_per_H_RTZ", "code_version": _keys.code_version()}
    return AnchorKernels(own.name, int(own.nc), int(own.nh), dict(own.edges), tuple(states[0]), tuple(states[1]),
                         jumps, L0, L1, valid, why, alphas, e_mean, f_unit, pk, pw, lt, kinds, tuple(cols),
                         np.array(data) if data else np.zeros((0, lt.size, *shape)), _params_dict(pop.p), meta,
                         OBSERVABLES, mp_nodes, tuple(mp_cols), mp_k, tuple(cr_cols), cr_L, cr_H, stamp)


def _params_dict(p):
    """The pahchem Params as a JSON-safe dict."""
    return json.loads(json.dumps(asdict(p), default=str))


def slug(name):
    """A file name for a molecule name ("C22H12 (2347)" -> "C22H12_2347")."""
    return name.replace(" (", "_").replace(")", "").replace(" ", "_")


def _prepare_job(job):
    """Build and cache pahchem's bases (including deep/shifted emission) of one molecule under one photon basis shape."""
    import time
    from pycalima.pahchem import population as P

    mol, alpha, lo, hi, params_kw, cache_dir, deep_emission = job
    t = time.time()
    pop = population(mol, params_kw, cache_dir, deep_emission=deep_emission)
    env = photon_environment(G0_LIN, alpha, lo, hi)
    pop.joint_networks(env)
    pop.joint_state_powers(P.field_shape(env))
    return mol.name, float(alpha), float(lo), float(hi), time.time() - t


def prepare(mols, L0=None, L1=None, alphas=ALPHAS, params_kw=None, cache_dir=None, workers=1,
            deep_emission=DEFAULT_DEEP_EMISSION):
    """Build pahchem's bases of every (molecule, photon basis shape) on ``workers`` processes, the largest molecules and
    hardest groups first; yields each job's (name, alpha, lo, hi, seconds). ``build_molecules`` then reads them from
    ``cache_dir``."""
    if L0 is None or L1 is None:
        L0, L1 = standard_groups()
    valid, _ = group_validity(L0, L1)
    jobs = [(m, a, max(L0[g], KERNEL_E_MIN_EV), L1[g], params_kw, cache_dir, deep_emission) for m in mols
            for g in np.nonzero(valid)[0] for a in alphas]
    jobs.sort(key=lambda j: (-j[0].nc, -j[3]))
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            yield from ex.map(_prepare_job, jobs)
    else:
        yield from map(_prepare_job, jobs)


def _build_job(job):
    import time
    import zipfile

    mol, L0, L1, params_kw, cache_dir, out, deep_emission, force, hot_workers = job
    path = Path(out) / f"{slug(mol.name)}.npz"
    t = time.time()
    need = bool(force)
    if not need and path.exists():
        try:
            expected = current_physics_stamp(kernel_params(params_kw), mol=mol, L0=L0, L1=L1,
                                             deep_emission=deep_emission)
            with np.load(path) as d:
                head = json.loads(str(d["header"]))
                need = head.get("version") != FORMAT_VERSION or head.get("physics_stamp") != expected
        except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile):
            need = True
    elif not path.exists():
        need = True
    if need:
        build_anchor(mol, L0, L1, params_kw=params_kw, cache_dir=cache_dir,
                     deep_emission=deep_emission, hot_workers=hot_workers).save(path)
    return mol.name, str(path), time.time() - t


def build_molecules(mols, out, L0=None, L1=None, params_kw=None, cache_dir=None, workers=1,
                    deep_emission=DEFAULT_DEEP_EMISSION, force=False):
    """``build_anchor`` of each of ``mols`` into ``out``/<slug>.npz (files already at ``FORMAT_VERSION`` with a
    matching ``physics_stamp`` are kept unless ``force=True``; older, stale, or truncated files are rebuilt), one
    molecule per process, the largest first; yields (name, path, seconds)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hw = 1 if workers > 1 else None
    jobs = sorted(((m, L0, L1, params_kw, cache_dir, out, deep_emission, force, hw) for m in mols),
                  key=lambda j: -j[0].nc)
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            yield from ex.map(_build_job, jobs)
    else:
        yield from map(_build_job, jobs)
