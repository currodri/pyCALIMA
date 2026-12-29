"""Load initial conditions for the dust chemistry ODE solver from a JSON file.

Public API
----------
``load_initial_conditions(config_path)``
    Parse the JSON file and return ``(DustChemistryState, y_gas_0, y_dust_0)``.

JSON schema
-----------
See ``configs/example_ic.json`` for a complete example::

    {
        "model_data_dir": "model_data",          // optional, default auto-detected
        "environment": {
            "gas_temperature_K": 100.0,
            "hydrogen_number_density_cm3": 100.0,
            "electron_number_density_cm3": 1e-3,
            "radiation_field_G0": 1.0,
            "radiation_field_model": "habing",   // informational
            "dust_temperature_K": 20.0,          // required by dust_sublimation;
                                                 // a bin may override it
            "mean_molecular_weight": 1.4
        },
        "elemental_abundances": {
            "H":  {"mass_fraction": 0.706},
            ...
        },
        "dust_bins": [
            {
                "id": "DustBin_01",
                "composition": "graphite",
                "grain_size_micron": 0.01,
                "grain_density_gcm3": 2.24,
                "elements": [{"name": "C", "mass_fraction": 1.0}],
                "initial_mass_density_gcm3": 8e-28,
                "sticking_coefficient": 1.0,
                "nhmax_acc": 1e4,
                "nh_coa": 0.1,
                "coagulation_partner": "DustBin_02"   // optional bin id
            },
            ...
        ],
        "pah_bins": [
            {
                "id": "PAHbin_01",
                "nc": 54,
                "nc_min": 24,
                "initial_mass_density_gcm3": 1e-29
            },
            ...
        ],
        "physics": {
            "dust_accretion": true,
            "dust_sputtering": true,
            "dust_sublimation": true,
            "dust_coagulation": true,
            "pah_accretion": false,
            "pah_photolysis": false
        },
        "solver": {
            "type": "rk4",
            "t_end_Myr": 100.0,
            "h_init_s": 1e10,
            "h_min_s": 1.0,
            "h_max_Myr": 1.0,
            "errmax": 0.1,
            "countmax": 10000
        }
    }
"""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path
from typing import Tuple

import numpy as np

# pycalima._paths is a leaf module that imports nothing from models/ or
# solvers/, so this preserves the property that solvers/ does not depend on
# models/. Note this is the model-agnostic model_data root: unlike
# models.grain_size_config.get_model_data_dir() it does not append a
# `model_name` subdirectory, matching the behaviour the solver configs have
# always had.
from pycalima._paths import get_model_data_dir

from .chemistry_state import (
    AU2G,
    ELEMENT_ATOMIC_MASSES_G,
    ELEMENT_NAMES,
    N_ELEMENTS,
    DustBinParams,
    DustChemistryState,
    NucleationParams,
    PAHBinParams,
)
from .table_io import (
    build_sputtering_interpolator,
    build_pah_photolysis_interpolator,
    build_pah_photolysis_interpolator_nd,
    build_pah_sputtering_interpolator,
    read_isrf_charging_table,
)

# ---------------------------------------------------------------------------
# Physical constants (CGS)
# ---------------------------------------------------------------------------

KB_CGS: float = 1.3806488e-16   # Boltzmann constant [erg K⁻¹]
MH_CGS: float = 1.6726219e-24   # Proton mass [g]
GNEWT: float  = 6.6743e-8        # Gravitational constant [cm³ g⁻¹ s⁻²]
PI: float = math.pi
SEC2YR: float = 3.1536e7         # seconds per year [s yr⁻¹]
SEC2MYR: float = 3.1536e13       # seconds per Myr  [s Myr⁻¹]


def freefall_time_s(nH: float, mu: float = 1.4) -> float:
    """Local free-fall time in seconds.

    ``t_ff = sqrt(3π / (32 G ρ))``

    Parameters
    ----------
    nH : float
        Hydrogen number density [cm⁻³].
    mu : float
        Mean molecular weight (default 1.4 for neutral gas).

    Returns
    -------
    float
        Free-fall time [s].
    """
    rho = max(nH, 1e-300) * MH_CGS * mu
    return math.sqrt(3.0 * PI / (32.0 * GNEWT * rho))

# Sputtering tables exist for these ion species (atomic-number-keyed)
# Must match the naming used in CALIMA's export_sputtering_rates_bins.py
_ION_SPECIES = [
    ("H",  1),
    ("He", 2),
    ("C",  6),
    ("N",  7),
    ("O",  8),
    ("Ne", 10),
    ("Mg", 12),
    ("Si", 14),
    ("S",  16),
    ("Fe", 26),
]

# PAH sputtering species: electrons (Z=0) plus ions
_PAH_SPUTTERING_SPECIES = [
    ("electrons", 0),
    ("H",  1),
    ("He", 2),
    ("C",  6),
    ("O",  8),
]


# ---------------------------------------------------------------------------
# Pre-computation helpers
# ---------------------------------------------------------------------------

def _k0_accretion(asize_cm: float, sgrain: float, sticking: float = 1.0) -> float:
    """Accretion rate constant k₀_acc [cm³ g⁻⁰·⁵ K⁻⁰·⁵ s⁻¹].

    The grain-growth rate per unit dust density (Dubois et al. 2024 / CALIMA):

        rate [s⁻¹] = k0_acc × √T × y_gas[e] / (el_mfrac × √m_e_g)

    where  k0_acc = π a² S √(8 k_B / π) / m_grain .
    The sticking coefficient S is included here; no further T-dependent
    suppression is applied in accretion_rate().
    """
    m_grain = (4.0 / 3.0) * PI * asize_cm ** 3 * sgrain
    cross_section = PI * asize_cm ** 2
    return cross_section * sticking * math.sqrt(8.0 * KB_CGS / PI) / m_grain


def _k0_coagulation(asize_cm: float, sgrain: float) -> float:
    """Coagulation rate constant k₀_coa [cm³ g⁻¹ s⁻¹].

    From Aoyama et al. (2017)

        rate [s⁻¹] = k0_coa × y_dust[small_bin] / n_H

    k0_coa = √(8/(3π)) × π (2a)² / m_grain  ≡ collision cross section / mass.
    """
    m_grain = (4.0 / 3.0) * PI * asize_cm ** 3 * sgrain
    return math.sqrt(8.0 / (3.0 * PI)) * PI * (2.0 * asize_cm) ** 2 / m_grain


def _resolve_table(data_dir: Path, name: str) -> Path:
    """Resolve *name* inside *data_dir*, tolerating a bin-id case difference.

    The solver configurations spell PAH bins ``PAHbin_01`` while the exporters
    write ``PAHBin_01``, so an exact lookup finds the table on a
    case-insensitive filesystem (macOS) and misses it on a case-sensitive one
    (Linux, and therefore CI). Rather than depend on that, match
    case-insensitively when the exact name is absent.

    Returns the exact path when nothing matches, so that callers can still
    test ``.exists()`` and treat a genuinely absent table as "not exported
    yet".
    """
    exact = data_dir / name
    if exact.exists():
        return exact
    if not data_dir.is_dir():
        return exact
    lowered = name.lower()
    for candidate in data_dir.iterdir():
        if candidate.name.lower() == lowered:
            return candidate
    return exact


def _load_sputtering_tables(bin_id: str, data_dir: Path) -> dict:
    """Load thermal sputtering tables for all ion species for *bin_id*.

    Returns a dict mapping ``element_name → evaluate_fn`` where
    ``evaluate_fn(T, phi=0.0)`` gives the rate in [µm yr⁻¹ cm³].
    Missing table files are silently skipped.
    """
    interps: dict = {}
    for el_name, Z in _ION_SPECIES:
        fname = _resolve_table(data_dir, f"sputtering_{bin_id}_Z_{Z}")
        if not fname.exists():
            continue
        try:
            evaluate_fn, _ = build_sputtering_interpolator(fname)
            interps[el_name] = evaluate_fn
        except Exception:
            pass  # corrupt table – skip gracefully
    return interps


def _load_pah_photolysis_table(bin_id: str, data_dir: Path, model: str = "RM2026"):
    """Load the PAH photolysis table of *bin_id* for ``models.photolysis_model``.

    ``"pahchem"`` reads ``pahchem_dissociation_<bin>.dat``: a callable
    ``(log10 G0, log10 nH, log10 T, log10 x_e) -> log10(rate)``, ndim 4.
    Any other value reads the legacy ``dissociation_<bin>.dat``: a callable
    ``(log10 G0, log10 nH) -> log10(rate)``, ndim 2.

    Returns
    -------
    (callable or None, ndim)
        None if the file does not exist.
    """
    if model == "pahchem":
        fname_v2 = _resolve_table(data_dir, f"pahchem_v2_{bin_id}.dat")
        if fname_v2.exists():
            from scipy.interpolate import RegularGridInterpolator
            from pycalima.solvers.table_io import read_pah_nd_table_v2

            axes_v2, cols_v2 = read_pah_nd_table_v2(fname_v2)
            # Slice at zeta_cr = 0 (index 0, ZETA_OFF) for the 4-D (log_g0, log_nh, log_t, log_xe) solver interface
            grid_4d = tuple(axes_v2[:4])
            vals_4d = np.asarray(cols_v2["log_k_carbon"][..., 0], dtype=float)
            interp = RegularGridInterpolator(grid_4d, vals_4d, method="linear", bounds_error=False, fill_value=None)
            lo = np.array([ax[0] for ax in grid_4d], dtype=float)
            hi = np.array([ax[-1] for ax in grid_4d], dtype=float)

            def _eval_v2(log_g0, log_nh, log_t, log_xe):
                pt = np.clip(np.array([log_g0, log_nh, log_t, log_xe], dtype=float), lo, hi)
                return float(interp(pt)[0])

            return _eval_v2, 4
        fname = _resolve_table(data_dir, f"pahchem_dissociation_{bin_id}.dat")
        if not fname.exists():
            return None, 4
        return build_pah_photolysis_interpolator_nd(fname)[0], 4
    fname = _resolve_table(data_dir, f"dissociation_{bin_id}.dat")
    if not fname.exists():
        return None, 2
    try:
        evaluate_fn, _ = build_pah_photolysis_interpolator(fname)
        return evaluate_fn, 2
    except Exception:
        return None, 2


def _load_pah_sputtering_tables(bin_id: str, data_dir: Path) -> dict:
    """Load PAH sputtering 1-D T-tables for all ion species for *bin_id*.

    Returns a dict mapping ``species_name → evaluate_fn(T)``
    where ``evaluate_fn(T)`` gives J [cm³ s⁻¹].
    Keys: ``'electrons'``, ``'H'``, ``'He'``, ``'C'``, ``'O'`` etc.
    """
    interps: dict = {}
    for species_name, Z in _PAH_SPUTTERING_SPECIES:
        fname = _resolve_table(data_dir, f"sputtering_{bin_id}_Z_{Z}")
        if not fname.exists():
            continue
        try:
            evaluate_fn, _ = build_pah_sputtering_interpolator(fname)
            interps[species_name] = evaluate_fn
        except Exception:
            pass
    return interps


def _load_erosion_rate_table(bin_id: str, data_dir: Path):
    """Load pre-computed GD89 sublimation/erosion-rate table for *bin_id*.

    Returns ``(interp, a_table_cm)``: a callable ``(T_dust_K) -> epsilon
    [s^-1]`` interpolating the table produced by
    ``models.dust_radiation.dust_sublimation.write_sublimation_rate_tables``,
    and the grain radius the table was computed for (from its header; ``None``
    if the header does not give it). Returns ``(None, None)`` when the file
    does not exist or cannot be read.

    The expected file is ``<data_dir>/sublimation_rate_{bin_id}.dat`` (falling back to
    ``erosion_rate_{bin_id}.dat``), with two columns: dust temperature [K] and
    the rate. Current exporters write ``log10(epsilon/[s^-1])`` and say so in
    the ``# Columns:`` header; tables without that header are older exports
    holding linear epsilon. Lines starting with ``#`` are comments.

    ``log10 epsilon`` is interpolated linearly in T (epsilon spans ~20
    decades across the table). Below the first row epsilon is 0, since the
    exporter drops rows whose timescale exceeds 10 Hubble times; above the
    last row the last value is held.
    """
    fname = _resolve_table(data_dir, f"sublimation_rate_{bin_id}.dat")
    if not fname.exists():
        fname = _resolve_table(data_dir, f"erosion_rate_{bin_id}.dat")
    if not fname.exists():
        return None, None
    try:
        with open(fname) as fh:
            header = [line for line in fh if line.startswith("#")]
        is_log10 = any("log10(epsilon" in line for line in header)
        a_table_cm = None
        for line in header:
            m = re.search(r"Grain radius \(representative\): (\S+) cm", line)
            if m:
                a_table_cm = float(m.group(1))
        data = np.loadtxt(fname, comments="#")
        if data.ndim != 2 or data.shape[1] < 2:
            return None, None
        T_tab = data[:, 0]
        log_eps_tab = data[:, 1] if is_log10 else np.log10(data[:, 1])

        def interp(T_dust_K):
            return 10.0 ** np.interp(T_dust_K, T_tab, log_eps_tab, left=-np.inf)

        return interp, a_table_cm
    except Exception:
        return None, None


def _parse_nucleation(entries, dust_bins, config_path):
    """Build NucleationParams from the config's ``nucleation`` list.

    Each entry names the ``target_bin`` receiving the new grains, the
    ``key_element``, and the GD89 constants of the composition
    (``evaporation_prefactor_cm2s``, ``binding_energy_K``,
    ``surface_energy_K``, ``monomer_mass_amu``; ``density_gcm3`` defaults to the
    bin's grain density, ``alpha`` to 0.1). ``neutral_fraction`` (default 1),
    ``gas_temperature_K`` and ``cluster_temperature_K`` (default: local gas
    temperature and the target bin's dust temperature) are optional.
    ``models.dust_radiation.dust_sublimation.nucleation_parameters`` returns
    the constants for graphite and silicate.
    """
    by_id = {db.bin_id: db for db in dust_bins}
    out = []
    for e in entries:
        db = by_id.get(e.get("target_bin"))
        if db is None:
            raise ValueError(f"nucleation target_bin {e.get('target_bin')!r} is not a "
                             f"dust bin of {config_path}.")
        key = e["key_element"]
        if key not in db.el_names:
            raise ValueError(f"nucleation key_element {key!r} is not in the elements "
                             f"of {db.bin_id} ({config_path}).")
        if e.get("cluster_temperature_K") is None and db.dust_temperature_K is None:
            raise ValueError(
                f"nucleation into {db.bin_id} needs a cluster temperature: set "
                f'"cluster_temperature_K" or the bin\'s "dust_temperature_K" '
                f"({config_path}).")
        rho = float(e.get("density_gcm3", db.sgrain))
        m_mon = float(e["monomer_mass_amu"]) * AU2G
        key_index = ELEMENT_NAMES.index(key)
        out.append(NucleationParams(
            target_bin=db.bin_index,
            key_index=key_index,
            key_mass_g=ELEMENT_ATOMIC_MASSES_G[key_index],
            evaporation_prefactor=float(e["evaporation_prefactor_cm2s"]),
            binding_energy_K=float(e["binding_energy_K"]),
            surface_energy_K=float(e["surface_energy_K"]),
            monomer_volume_cm3=m_mon / rho,
            alpha=float(e.get("alpha", 0.1)),
            neutral_fraction=float(e.get("neutral_fraction", 1.0)),
            gas_temperature_K=(None if e.get("gas_temperature_K") is None
                               else float(e["gas_temperature_K"])),
            cluster_temperature_K=(None if e.get("cluster_temperature_K") is None
                                   else float(e["cluster_temperature_K"])),
        ))
    return out


def _table_condensation_alpha(bin_id: str, data_dir: Path):
    """Condensation coefficient written in the header of the bin's
    sublimation table (``# Condensation alpha (at 1500 K): x``), or None."""
    fname = _resolve_table(data_dir, f"sublimation_rate_{bin_id}.dat")
    if not fname.exists():
        return None
    with open(fname) as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            m = re.search(r"Condensation alpha[^:]*:\s*(\S+)", line)
            if m:
                return float(m.group(1))
    return None


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

def load_initial_conditions(
    config_path: str | Path,
) -> Tuple[DustChemistryState, np.ndarray, np.ndarray]:
    """Load dust chemistry initial conditions from a JSON file.

    Parameters
    ----------
    config_path :
        Path to the initial conditions JSON file.

    Returns
    -------
    state : DustChemistryState
    y_gas : ndarray, shape (n_elements,)
        Gas-phase element mass densities [g cm⁻³].
    y_dust : ndarray, shape (npah + ndust,)
        PAH (first) and dust mass densities [g cm⁻³].
    """
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    # ------------------------------------------------------------------
    # Resolve paths
    # ------------------------------------------------------------------
    # "model_data_dir" is optional. Missing, null or "auto" means "resolve via
    # pycalima._paths" ($CALIMA_MODEL_DATA -> $CALIMA_DATA/model_data ->
    # ./model_data -> the per-user data directory). A *relative* value is
    # resolved against the config file rather than the process CWD, so a
    # config and its tables can be moved together.
    raw_mdd = cfg.get("model_data_dir")
    if raw_mdd in (None, "", "auto"):
        model_data_dir = get_model_data_dir()
    else:
        model_data_dir = Path(raw_mdd).expanduser()
        if not model_data_dir.is_absolute():
            model_data_dir = (config_path.parent / model_data_dir).resolve()

    if not model_data_dir.is_dir():
        raise FileNotFoundError(
            f"model_data directory not found: {model_data_dir}\n"
            f"Generate the rate tables first:  calima-export\n"
            f"Or point at an existing set:      export CALIMA_MODEL_DATA=/path/to/model_data\n"
            f'Or set "model_data_dir" in {config_path}.'
        )

    sputtering_dir = model_data_dir / "thermal_sputtering_data"
    pah_photolysis_dir = model_data_dir / "PAH_dissociation_data"
    pah_sputtering_dir = model_data_dir / "pah_sputtering_data"
    sublimation_dir = model_data_dir / "dust_sublimation"

    # ------------------------------------------------------------------
    # Gas environment
    # ------------------------------------------------------------------
    env = cfg["environment"]
    local_Tk = float(env["gas_temperature_K"])
    local_nH = float(env["hydrogen_number_density_cm3"])
    local_mu = float(env.get("mean_molecular_weight", 1.4))
    local_rho = float(
        env.get("gas_mass_density_gcm3", local_nH * MH_CGS * local_mu)
    )
    local_ne = float(env.get("electron_number_density_cm3", 1.0e-4 * local_nH))
    local_G0 = float(env.get("radiation_field_G0", 1.0))
    # Grain temperature for sublimation; a bin's own value overrides it.
    local_Tdust = (
        float(env["dust_temperature_K"]) if "dust_temperature_K" in env else None
    )
    # Grain potential seen by condensing ions; a bin's own value overrides it.
    local_Ugrain = float(env.get("grain_potential_V", 0.0))

    # ------------------------------------------------------------------
    # Elemental abundances → y_gas
    # ------------------------------------------------------------------
    y_gas = np.zeros(N_ELEMENTS, dtype=np.float64)
    for el_cfg in cfg.get("elemental_abundances", {}).items():
        el_name, props = el_cfg
        if el_name in ELEMENT_NAMES:
            mfrac = float(props.get("mass_fraction", 0.0))
            y_gas[ELEMENT_NAMES.index(el_name)] = mfrac * local_rho

    # ------------------------------------------------------------------
    # Dust bins
    # ------------------------------------------------------------------
    dust_cfgs = cfg.get("dust_bins", [])
    dust_bins: list[DustBinParams] = []
    subl_size_mismatch: list[str] = []

    for bd in dust_cfgs:
        bin_id = bd["id"]
        composition = bd.get("composition", "graphite")
        asize_um = float(bd["grain_size_micron"])
        asize_cm = asize_um * 1.0e-4
        sgrain = float(bd["grain_density_gcm3"])
        mgrain = (4.0 / 3.0) * PI * asize_cm ** 3 * sgrain
        sticking = float(bd.get("sticking_coefficient", 1.0))

        # Element composition
        el_names: list[str] = []
        el_indices: list[int] = []
        el_mfracs: list[float] = []
        for ec in bd.get("elements", []):
            ename = ec["name"]
            if ename in ELEMENT_NAMES:
                el_names.append(ename)
                el_indices.append(ELEMENT_NAMES.index(ename))
                el_mfracs.append(float(ec["mass_fraction"]))

        k0_acc = _k0_accretion(asize_cm, sgrain, sticking)
        k0_coa = _k0_coagulation(asize_cm, sgrain)
        sput_interps = _load_sputtering_tables(bin_id, sputtering_dir)
        erosion_interp, erosion_a_cm = _load_erosion_rate_table(bin_id, sublimation_dir)
        if (erosion_interp is not None and erosion_a_cm is not None
                and abs(erosion_a_cm / asize_cm - 1.0) > 0.01):
            subl_size_mismatch.append(
                f"{bin_id} ({asize_um:g} um here, {erosion_a_cm * 1e4:g} um in the table)"
            )

        # Uniform-ISRF charging table (for Coulomb enhancement in accretion/sputtering)
        isrf_file = model_data_dir / "dust_charging_isrf_data" / f"dust_charging_isrf_{bin_id}.dat"
        isrf_table = read_isrf_charging_table(isrf_file) if isrf_file.exists() else None

        # Grain mass range for fragment distribution (shattering)
        amin_um = float(bd.get("amin_micron", asize_um * 0.5))
        amax_um = float(bd.get("amax_micron", asize_um * 2.0))
        amin_cm = amin_um * 1.0e-4
        amax_cm = amax_um * 1.0e-4
        mgrain_min = (4.0 / 3.0) * PI * amin_cm ** 3 * sgrain
        mgrain_max = (4.0 / 3.0) * PI * amax_cm ** 3 * sgrain

        db = DustBinParams(
            bin_id=bin_id,
            composition=composition,
            bin_index=len(dust_bins),
            asize_micron=asize_um,
            asize_cm=asize_cm,
            sgrain=sgrain,
            mgrain=mgrain,
            el_names=el_names,
            el_indices=el_indices,
            el_mfractions=el_mfracs,
            k0_acc=k0_acc,
            k0_coa=k0_coa,
            sputtering_interps=sput_interps,
            erosion_rate_interp=erosion_interp,
            condensation_alpha=_table_condensation_alpha(bin_id, sublimation_dir),
            dust_temperature_K=(
                float(bd["dust_temperature_K"]) if "dust_temperature_K" in bd
                else local_Tdust
            ),
            grain_potential_V=float(bd.get("grain_potential_V", local_Ugrain)),
            isrf_table=isrf_table,
            nhmax_acc=float(bd.get("nhmax_acc", 1.0e4)),
            nh_coa=float(bd.get("nh_coa", 0.1)),
            catastrophic_spec_energy=float(
                bd.get("catastrophic_specific_energy_erg_g", 1.0e7)
            ),
            mgrain_min=mgrain_min,
            mgrain_max=mgrain_max,
            interact_pah=bool(bd.get("interact_pah", False)),
            vthresh_coag=float(bd.get("vthresh_coag_cm_s", 1.0e4)),
        )
        # Store the coag-partner ID as a string; resolve to index below
        if "coagulation_partner" in bd:
            db.coag_partner_index = bd["coagulation_partner"]  # type: ignore[assignment]
        dust_bins.append(db)

    # Resolve coagulation partner string IDs → integer indices
    id_to_idx = {db.bin_id: db.bin_index for db in dust_bins}
    for db in dust_bins:
        if isinstance(db.coag_partner_index, str):
            db.coag_partner_index = id_to_idx.get(db.coag_partner_index)

    # ------------------------------------------------------------------
    # PAH bins
    # ------------------------------------------------------------------
    pah_cfgs = cfg.get("pah_bins", [])
    pah_bins: list[PAHBinParams] = []

    for pb in pah_cfgs:
        bin_id = pb["id"]
        nc = int(pb.get("nc", 54))
        nc_min = int(pb.get("nc_min", 24))
        nc_max = int(pb.get("nc_max", nc * 2))
        spah = float(pb.get("grain_density_gcm3", 2.24))
        mpah = float(pb.get("mpah_g", nc * 12.011 * AU2G))
        mpah_min = nc_min * 12.011 * AU2G
        mpah_max = nc_max * 12.011 * AU2G
        apah_cm = (3.0 * mpah / (4.0 * PI * spah)) ** (1.0 / 3.0)

        # Load photolysis and sputtering tables
        dissociation_interp, dissociation_ndim = _load_pah_photolysis_table(
            bin_id, pah_photolysis_dir, str(cfg.get("models", {}).get("photolysis_model", "RM2026")))
        sput_interps_pah = _load_pah_sputtering_tables(bin_id, pah_sputtering_dir)

        pah_bin = PAHBinParams(
            bin_id=bin_id,
            bin_index=len(pah_bins),
            nc=nc,
            nc_min=nc_min,
            nc_max=nc_max,
            mpah=mpah,
            spah=spah,
            fpah=float(pb.get("fpah", 0.1)),
            apah_cm=apah_cm,
            mpah_min=mpah_min,
            mpah_max=mpah_max,
            dissociation_interp=dissociation_interp,
            dissociation_ndim=dissociation_ndim,
            sputtering_interps=sput_interps_pah,
            is_cluster=bool(pb.get("is_cluster", False)),
            dust_index_interact=int(pb.get("dust_index_interact", -1)),
            nd_bins=int(pb.get("nd_bins_interact", 0)),
        )
        pah_bins.append(pah_bin)

    # ------------------------------------------------------------------
    # y_dust initial conditions  (PAH bins first, then dust bins)
    # ------------------------------------------------------------------
    npah = len(pah_bins)
    ndust = len(dust_bins)
    y_dust = np.zeros(npah + ndust, dtype=np.float64)

    for i, bd in enumerate(dust_cfgs):
        y_dust[npah + i] = float(bd.get("initial_mass_density_gcm3", 0.0))

    for i, pb in enumerate(pah_cfgs):
        y_dust[i] = float(pb.get("initial_mass_density_gcm3", 0.0))

    # ------------------------------------------------------------------
    # Subtract initial dust metals from gas-phase budget.
    #
    # elemental_abundances in the config represents the *total* metal budget
    # (gas + dust) at the reference state.  The metals already locked in the
    # initial dust must be removed from y_gas so that the conserved quantity
    #   y_gas[el] + Σ_bins( y_dust[b] × el_mfrac[b] )
    # equals the true gas-phase metal supply at t = 0.
    # Without this correction, y_gas over-counts by the initial dust content,
    # allowing accretion to produce more dust than the total metal budget.
    # ------------------------------------------------------------------
    for i, bd in enumerate(dust_cfgs):
        rho_dust_i = y_dust[npah + i]
        if rho_dust_i <= 0.0:
            continue
        for ec in bd.get("elements", []):
            ename = ec.get("name", "")
            if ename in ELEMENT_NAMES:
                el_idx = ELEMENT_NAMES.index(ename)
                el_mfrac = float(ec.get("mass_fraction", 0.0))
                y_gas[el_idx] = max(0.0, y_gas[el_idx] - rho_dust_i * el_mfrac)

    # ------------------------------------------------------------------
    # Physics flags and solver settings
    # ------------------------------------------------------------------
    phys = cfg.get("physics", {})
    if phys.get("dust_sublimation", False):
        missing = [db.bin_id for db in dust_bins if db.dust_temperature_K is None]
        if missing:
            raise ValueError(
                f"dust_sublimation is enabled but no dust temperature is set "
                f"for {missing}. The sublimation tables are functions of the "
                f"grain temperature, not the gas temperature: set "
                f'"dust_temperature_K" in "environment" or in each dust bin '
                f"of {config_path}."
            )
        if subl_size_mismatch:
            # epsilon = |da/dt|/a scales as 1/a, so the rate is off by roughly
            # the size ratio.
            warnings.warn(
                "sublimation tables were exported for a different grain size "
                f"than the solver bin: {', '.join(subl_size_mismatch)}. "
                "Re-export with a grain-size JSON that matches the solver config.",
                stacklevel=2,
            )
    solver_cfg = cfg.get("solver", {})
    models_cfg = cfg.get("models", {})
    condensation_balance = str(models_cfg.get("condensation_balance", "flux"))
    nucleation = []
    if phys.get("dust_nucleation", False):
        if not cfg.get("nucleation"):
            raise ValueError(
                f'dust_nucleation is enabled but {config_path} has no "nucleation" '
                "list (target_bin, key_element and the GD89 constants).")
        nucleation = _parse_nucleation(cfg["nucleation"], dust_bins, config_path)
    if phys.get("dust_condensation", False):
        if phys.get("dust_accretion", False):
            # Both are the same gas-grain collisions; together they double count.
            raise ValueError(
                "dust_condensation and dust_accretion are both enabled: they "
                "count the same gas-grain collisions twice. Use accretion for "
                "cold ISM grains and condensation (with dust_sublimation) for "
                f"hot grains near their sublimation temperature ({config_path})."
            )
        if condensation_balance not in ("flux", "pressure"):
            raise ValueError(
                f"condensation_balance must be 'flux' or 'pressure', "
                f"not {condensation_balance!r} ({config_path})."
            )
        if condensation_balance == "pressure" and any(
                db.dust_temperature_K is None for db in dust_bins):
            raise ValueError(
                "condensation_balance 'pressure' needs a dust temperature: set "
                f'"dust_temperature_K" in "environment" ({config_path}).'
            )
        if not phys.get("dust_sublimation", False):
            warnings.warn(
                "dust_condensation without dust_sublimation is one-way growth "
                "with no evaporation to balance it.",
                stacklevel=2,
            )
    turb_cfg = cfg.get("turbulence", {})

    # Turbulent velocity and injection scale (convert from km/s and pc)
    _PC2CM = 3.085677581e18  # 1 pc in cm
    local_sigma = float(turb_cfg.get("local_sigma_km_s", 0.0)) * 1.0e5
    local_dx = float(turb_cfg.get("local_dx_pc", 0.0)) * _PC2CM

    state = DustChemistryState(
        local_Tk=local_Tk,
        local_nH=local_nH,
        local_rho=local_rho,
        local_ne=local_ne,
        local_G0=local_G0,
        local_mu=local_mu,
        ndust=ndust,
        npah=npah,
        dust_bins=dust_bins,
        pah_bins=pah_bins,
        el_names=list(ELEMENT_NAMES),
        el_atomic_mass_g=list(ELEMENT_ATOMIC_MASSES_G),
        errmax=float(solver_cfg.get("errmax", 0.1)),
        countmax=int(solver_cfg.get("countmax", 10000)),
        # Physics flags
        dust_accretion=bool(phys.get("dust_accretion", False)),
        dust_sputtering=bool(phys.get("dust_sputtering", False)),
        dust_sublimation=bool(phys.get("dust_sublimation", False)),
        dust_condensation=bool(phys.get("dust_condensation", False)),
        dust_nucleation=bool(phys.get("dust_nucleation", False)),
        dust_coagulation=bool(phys.get("dust_coagulation", False)),
        dust_shattering=bool(phys.get("dust_shattering", False)),
        pah_accretion=bool(phys.get("pah_accretion", False)),
        pah_photolysis=bool(phys.get("pah_photolysis", False)),
        pah_sputtering=bool(phys.get("pah_sputtering", False)),
        pah_coalescence=bool(phys.get("pah_coalescence", False)),
        pah_cluster_evaporation=bool(phys.get("pah_cluster_evaporation", False)),
        pah_freezing=bool(phys.get("pah_freezing", False)),
        # Model selection
        coagulation_model=str(models_cfg.get("coagulation_model", "Aoyama2017")),
        shattering_model=str(models_cfg.get("shattering_model", "turbulent")),
        dust_velocity_model=str(models_cfg.get("dust_velocity_model", "Ormel2007")),
        coalescence_model=str(models_cfg.get("coalescence_model", "Totton2012")),
        dust_sputtering_model=str(models_cfg.get("dust_sputtering_model", "kirchschlager")),
        photolysis_model=str(models_cfg.get("photolysis_model", "RM2026")),
        pah_sputtering_model=str(models_cfg.get("pah_sputtering_model", "RM2026")),
        cluster_evaporation_model=str(
            models_cfg.get("cluster_evaporation_model", "Montillaud2014")
        ),
        slope_frag_func=float(models_cfg.get("slope_frag_func", 0.7 / 3.0)),
        # Recondensation
        condensation_coefficient=float(models_cfg.get("condensation_coefficient", 0.1)),
        condensation_balance=condensation_balance,
        condensation_ion_fraction=float(models_cfg.get("condensation_ion_fraction", 0.0)),
        nucleation=nucleation,
        # Turbulent environment
        local_sigma=local_sigma,
        local_dx=local_dx,
        radiation_field_model=env.get("radiation_field_model", "habing"),
    )

    return state, y_gas, y_dust
