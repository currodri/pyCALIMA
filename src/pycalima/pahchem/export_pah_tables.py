#!/usr/bin/env python
"""Export pahchem PAH carbon-loss (photolysis) tables for RAMSES-CALIMA.

For each PAH bin whose N_C maps onto a parent with PAHdb modes (C24H12,
C54H18, C96H24 in ``model_data/PAH_states``), this writes
``model_data/<model>/PAH_dissociation_data/pahchem_dissociation_<bin>.dat``,
the carbon-loss rate per molecule in C2 units, log10 k [s^-1] (carbon atoms
lost per second / 2, the unit the solver and RAMSES convert with 2 m_C), on
four axes:
log10 G0 (Habing; Draine 1978 shape), log10 nH [cm^-3], log10 T [K] and
log10 x_e = n_e/nH.

The physics is ``pahchem.baseline``:

    k = sum_Z f(Z, N_H = 0) r_C(Z) / 2,

- f comes from the (Z, N_H) network at steady state, with the H-bearing
  states' physical (sink) photo-rates;
- r_C is the carbon atoms lost per second by the bare skeleton, which
  compact PAHs reach before losing carbon (Zhen+14; Montillaud+13): C, C2
  and C3 loss with the Leger+89 graphite parameters by default
  (``baseline.CARBON_LOSS``) and folding into a cage from N_C 66
  (``population.bare_channels``), on PAHdb v4.00's own bare skeleton of
  each charge (``pahdb_bare_skeletons``: C24 and C54 at 0, +1; C96 at 0, +1,
  +2, UIDs 708-710; other charges the nearest), read from the PAHdb XML
  (clean-up topic 6, F-3; until then ``C*_0.dat`` for every charge, and the
  stripped parent without the IR law where that file was missing, C96);
- the atomic H density is taken as nH.

Carbon loss does not feed back on f: it is slow compared with the
hydrogenation exchange.

A companion ``pahchem_state_<bin>.npz`` holds, on the same grid:
- the cation and anion fractions;
- the fraction dehydrogenated (N_H < N_H0) and the fully dehydrogenated
  fraction;
- the H2 formation rate per PAH.

File format (``read_pah_nd_table`` in ``solvers.table_io``):

    lines starting with '#'   header, including "# Format: pahchem-nd v1"
    ndim                      (4)
    n_1 ... n_ndim            axis lengths, in the order G0, nH, T, x_e
    axis values               n_1 + ... + n_ndim lines, one value each
    table values              prod(n_i) lines, C order (x_e fastest)

Bins without a parent (N_C outside 16-150, e.g. cluster bins) are skipped.

**This v1 export is stale** (clean-up topic 9, G1, the user's D1): BaselineModel's physics (no cosmic rays, no
sequential products, Draine 5-13.6 eV), kept with a warning until the full re-export at the RAMSES milestone. Its
successor is ``export_v2`` (format "pahchem-nd v2", on ``population.Population``):

- **Bins.** A set of PAHdb v4.00 molecules with weights (``group_tables.nc_range_weights``: equal weights for the
  complete molecules with nc_min <= N_C < nc_max), the population's charge-averaged chain (its defaults).
- **Field.** One shape per table: Draine 1978 scaled by G0, no old-star light (``optical_isrf = 0``), to 13.6 eV.
- **Axes** (``V2_AXES``): log10 G0 [Habing], log10 n_H [cm^-3], log10 T [K], log10 x_e = n_e / n_H, log10 zeta_cr
  [s^-1 per H]; the zeta node ``ZETA_OFF`` (-99) is zeta_cr = 0 (a reader takes it below the lowest finite node).
  n(H) = n_H, no ions.
- **Columns** (``V2_COLUMNS``), each the bin's weighted mean per molecule: log10 of the carbon atoms lost per second / 2
  (v1's unit; ``destruction_rates`` "carbon"), log10 of the fold (cage-forming, no carbon lost; U45) events per second
  (floor ``FLOOR``; no fold channel below ``population.BARE_FOLD_MIN_NC``), the cation, anion, dehydrogenated (N_H < N_H0) and bare (N_H = 0) shares, every hydrogenation
  state's charge included (``_charge_occupancy``, ``hydrogenation_summary``), and the H2 released per PAH per second.
- **File.** As v1, with a "# Columns:" line, the values one cell per line (its columns space-separated, %.17g: the
  doubles round-trip) and B2's "# Stamp:" line; written atomically (``atomic_write``); read by
  ``solvers.table_io.read_pah_nd_table_v2``.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.models.grain_size_config import (get_bins, get_export_parameters, get_header_lines,
                                               get_lognormal_parameters, get_model_data_dir,
                                               set_config_path)

DEFAULT_AXES = {"log_g0": (-1.0, 6.0, 0.5), "log_nh": (-1.0, 6.0, 0.5),
                "log_t": (1.0, 4.0, 0.5), "log_xe": (-5.0, -1.0, 1.0)}
PARENT_FILES = {24: ("C24", "C24H12_0.dat", "C24H12_-1.dat"),
                54: ("C54", "C54H18_0.dat", "C54H18_-1.dat"),
                96: ("C96", "C96H24_0.dat", "C96H24_-1.dat")}
#: PAHdb v4.00 UID of each parent's neutral (coronene, circumcoronene, circumcircumcoronene), whose carbon framework
#: names its bare skeletons
PARENT_UIDS = {24: 18, 54: 37, 96: 108}
PAHDB_XML = "pahdb-complete-theoretical-v4.00.xml"
FLOOR = -100.0


def axes_from_config():
    cfg = get_export_parameters("pahchem_dissociation", defaults={})
    out = {}
    for name, (lo, hi, step) in DEFAULT_AXES.items():
        lo, hi, step = cfg.get(name, (lo, hi, step))
        out[name] = np.round(np.arange(lo, hi + 0.5 * step, step), 10)
    return out


def parent_for(nc):
    """The parent key closest to N_C, or None if N_C is outside 16-150."""
    if not 16 <= nc <= 150:
        return None
    return min(PARENT_FILES, key=lambda p: abs(np.log(p / nc)))


def pahdb_bare_skeletons(parent_uid, records=None, cache_dir=None):
    """{Z: (UID, PAHSpecies)} of PAHdb v4.00's bare skeletons (N_H = 0, pure carbon) with the carbon framework
    (``carbon_graph``) of the neutral of ``parent_uid``, the lower UID per charge, as ``population.library_v400`` attaches
    them (C96H24, UID 108: 708, 709, 710 at 0, +1, +2). ``records``: ``ames_suite.xml_index`` of the v4.00 XML (read,
    and cached in ``cache_dir``, if None); without the XML a FileNotFoundError names it."""
    from pycalima._datasets import DatasetUnavailable
    from pycalima.pahchem import ames_suite

    if records is None:
        try:
            path = ames_suite.xml_path("pahdb-theoretical-v4-00")
        except DatasetUnavailable as e:
            raise FileNotFoundError(f"export_pah_tables reads the bare skeletons from PAHdb v4.00 ({PAHDB_XML}), which is "
                                    f"not installed: {e}") from e
        records = ames_suite.xml_index(path, cache_dir)
    parent = next((r for r in records if r["uid"] == parent_uid and r["charge"] == 0), None)
    if parent is None or not parent.get("carbon_graph"):
        raise ValueError(f"PAHdb v4.00 has no neutral UID {parent_uid} with a carbon framework")
    out = {}
    for r in sorted(records, key=lambda r: r["uid"] if r["uid"] is not None else 10**9):
        if (r["pure_ch"] and r["nh"] == 0 and r["uid"] is not None and r.get("carbon_graph") == parent["carbon_graph"]
                and r["charge"] not in out):
            out[r["charge"]] = (r["uid"], ames_suite.species_from_record(r, f"PAHdb v4.00 UID {r['uid']} (bare)"))
    if not out:
        raise ValueError(f"PAHdb v4.00 has no bare skeleton of UID {parent_uid}'s framework")
    return out


def compute_bin_table(model, bare, axes, progress=print):
    """log10 k (C2 units) and the companion fractions on the four axes."""
    from pycalima.pahchem.baseline import Environment

    shape = tuple(len(axes[k]) for k in ("log_g0", "log_nh", "log_t", "log_xe"))
    log_k = np.full(shape, FLOOR)
    aux = {k: np.zeros(shape) for k in ("f_cation", "f_anion", "f_dehydrogenated",
                                        "f_bare", "h2_per_pah_per_s")}
    nh_vals = np.array(model.nh_values)
    for i, lg in enumerate(axes["log_g0"]):
        t0 = time.time()
        env0 = Environment("table", 10**lg, 1.0, 1.0, 100.0, teff_k=None)
        pr = model.photo_rates(env0)
        r_c = model.carbon_loss_rates(env0, bare)
        for j, ln in enumerate(axes["log_nh"]):
            for t, lt in enumerate(axes["log_t"]):
                for x, lx in enumerate(axes["log_xe"]):
                    env = Environment("table", 10**lg, 10**ln, 10**(ln + lx), 10**lt, teff_k=None)
                    net = model.network(pr, env)
                    f = net.steady_state()
                    bare_z = f[:, 0]
                    k = 0.5 * float(sum(bare_z[iz] * r_c[z] for iz, z in enumerate(model.charges)))
                    idx = (i, j, t, x)
                    log_k[idx] = np.log10(k) if k > 10**FLOOR else FLOOR
                    fz = f.sum(axis=1)
                    aux["f_cation"][idx] = fz[np.array(model.charges) > 0].sum()
                    aux["f_anion"][idx] = fz[np.array(model.charges) < 0].sum()
                    aux["f_dehydrogenated"][idx] = f[:, nh_vals < model.nh0].sum()
                    aux["f_bare"][idx] = bare_z.sum()
                    aux["h2_per_pah_per_s"][idx] = net.h2_formation_rate(f)
        progress(f"  log G0 = {lg:+.2f}: {time.time() - t0:.0f} s")
    return log_k, aux


def _v400_records():
    """PAHdb v4.00's records (``pahdb_bare_skeletons``), the index cached under the model data's pahchem_pahdb_index."""
    from pycalima._datasets import DatasetUnavailable
    from pycalima.pahchem import ames_suite

    try:
        path = ames_suite.xml_path("pahdb-theoretical-v4-00")
    except DatasetUnavailable as e:
        raise FileNotFoundError(f"export_pah_tables reads the bare skeletons from PAHdb v4.00 ({PAHDB_XML}), which is not "
                                f"installed: {e}") from e
    return ames_suite.xml_index(path, _paths.get_model_data_dir() / "pahchem_pahdb_index")


def atomic_write(path, write):
    """``write(tmp)`` to a temporary file next to ``path``, then renamed onto it: a kill or an error half-way leaves the
    old file (or none), never half a table (clean-up topic 9, A2). The temporary name keeps ``path``'s suffix, so
    ``np.savez`` adds none."""
    path = Path(path)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_nd_table(path, axes, values, header_lines):
    names = ("log_g0", "log_nh", "log_t", "log_xe")

    def write(tmp):
        with open(tmp, "w", encoding="utf-8") as fh:
            for line in header_lines:
                fh.write(line + "\n")
            fh.write("# Format: pahchem-nd v1; axes log10 G0 [Habing], log10 nH [cm^-3], "
                     "log10 T [K], log10 x_e; values C order (last axis fastest)\n")
            fh.write(f"{len(names)}\n")
            fh.write(" ".join(str(len(axes[n])) for n in names) + "\n")
            for n in names:
                for v in axes[n]:
                    fh.write(f"{v:.6f}\n")
            for v in np.asarray(values).ravel(order="C"):
                fh.write(f"{v:.6f}\n")
    atomic_write(path, write)


def _bin_table(task):
    """compute_bin_table for one bin, from picklable inputs (a process-pool task)."""
    from pycalima.pahchem.baseline import BaselineModel, Params
    from pycalima.pahchem.molecule import PAHSpecies

    key, parent_file, bare, anion_file, params, axes = task
    species = PAHSpecies.from_states_file(parent_file)
    anion = PAHSpecies.from_states_file(anion_file) if anion_file else None
    model = BaselineModel(key, species, params or Params(), anion)
    return compute_bin_table(model, bare, axes, progress=lambda message: None)


#: pahchem-nd v2 (``export_v2``): the axes, their default nodes and the columns
V2_AXES = ("log_g0", "log_nh", "log_t", "log_xe", "log_zeta")
ZETA_OFF = -99.0
DEFAULT_AXES_V2 = {**{k: np.round(np.arange(lo, hi + 0.5 * st, st), 10) for k, (lo, hi, st) in DEFAULT_AXES.items()},
                   "log_zeta": np.concatenate([[ZETA_OFF], np.round(np.arange(-18.0, -15.0 + 0.25, 0.5), 10)])}
V2_COLUMNS = ("log_k_carbon", "log_k_fold", "f_cation", "f_anion", "f_dehydrogenated", "f_bare", "h2_per_pah_per_s")


def v2_environment(log_g0, log_nh, log_t, log_xe, log_zeta):
    """The population Environment of one v2 node (``export_v2``)."""
    from pycalima.pahchem.baseline import Environment

    n_h = 10.0 ** log_nh
    return Environment("table", 10.0 ** log_g0, n_h, n_h * 10.0 ** log_xe, 10.0 ** log_t, None, optical_isrf=0.0,
                       zeta_cr=0.0 if log_zeta <= ZETA_OFF else 10.0 ** log_zeta)


def v2_cell(pop, weights, env):
    """{column: value} of ``V2_COLUMNS`` for the bin (``pop``'s library, ``weights``) at ``env``."""
    w = np.asarray(weights, float) / float(np.sum(weights))
    d = pop.destruction_rates(env)
    O = pop._charge_occupancy(env)
    zs = np.array(pop.zs)
    h = pop.hydrogenation_summary(env)

    def lg(x):
        return float(np.log10(x)) if x > 10.0 ** FLOOR else FLOOR
    return {"log_k_carbon": lg(0.5 * float(w @ d["carbon"])), "log_k_fold": lg(float(w @ d.get("fold", np.zeros(len(w))))),
            "f_cation": float(w @ O[:, zs > 0].sum(axis=1)), "f_anion": float(w @ O[:, zs < 0].sum(axis=1)),
            "f_dehydrogenated": float(w @ h["dehydrogenated"]), "f_bare": float(w @ h["bare"]),
            "h2_per_pah_per_s": float(w @ h["h2"])}


def compute_bin_table_v2(pop, weights, axes, progress=print):
    """{column: array} on ``axes`` (``V2_AXES`` order) for one bin: ``v2_cell`` at every node."""
    shape = tuple(len(axes[k]) for k in V2_AXES)
    out = {c: np.zeros(shape) for c in V2_COLUMNS}
    for i, lg in enumerate(axes["log_g0"]):
        t0 = time.time()
        for idx in np.ndindex(shape[1:]):
            env = v2_environment(lg, *(axes[k][j] for k, j in zip(V2_AXES[1:], idx)))
            for c, v in v2_cell(pop, weights, env).items():
                out[c][(i, *idx)] = v
        progress(f"  log G0 = {lg:+.2f}: {time.time() - t0:.0f} s")
    return out


def write_nd_table_v2(path, axes, columns, header_lines):
    """A pahchem-nd v2 file (``export_v2``), atomically."""
    names = [c for c in V2_COLUMNS if c in columns]

    def write(tmp):
        with open(tmp, "w", encoding="utf-8") as fh:
            for line in header_lines:
                fh.write(line + "\n")
            fh.write("# Format: pahchem-nd v2; axes log10 G0 [Habing], log10 nH [cm^-3], log10 T [K], log10 x_e, "
                     f"log10 zeta_cr [s^-1] ({ZETA_OFF:g}: zeta_cr = 0); values C order (last axis fastest), one cell per "
                     "line\n")
            fh.write("# Columns: " + " ".join(names) + "\n")
            fh.write(f"{len(V2_AXES)}\n")
            fh.write(" ".join(str(len(axes[n])) for n in V2_AXES) + "\n")
            for n in V2_AXES:
                for v in axes[n]:
                    fh.write(f"{v:.17g}\n")
            flat = np.stack([np.asarray(columns[c], float).ravel(order="C") for c in names], axis=1)
            for row in flat:
                fh.write(" ".join(f"{v:.17g}" for v in row) + "\n")
    atomic_write(path, write)


def export_v2(bins, output_dir, axes=None, params=None, library=None, cache_dir=None, progress=print):
    """Write one pahchem-nd v2 table per bin (the module docstring): ``bins`` [(label, nc_min, nc_max)], N_C in
    [nc_min, nc_max) (``group_tables.nc_range_weights``); ``library`` the population's raw library (``library_v400()``
    by default); ``cache_dir`` the population's table cache. Returns the paths written."""
    from pycalima.pahchem import cr_uv, population
    from pycalima.pahchem._keys import table_stamp
    from pycalima.pahchem.baseline import Params
    from pycalima.pahchem.group_tables import nc_range_weights

    params = params or Params()
    axes = DEFAULT_AXES_V2 if axes is None else axes
    lib = population.library_v400() if library is None else library
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for label, lo, hi in bins:
        w = nc_range_weights(lib, lo, hi)
        mols = [m for m, x in zip(lib, w) if x > 0.0]
        if not mols:
            progress(f"[{label}] no complete molecule with {lo} <= N_C < {hi}; skipped")
            continue
        pop = population.Population(mols, {"all": (1.0, 1e4)}, params=params, cache_dir=cache_dir)
        progress(f"[{label}] {len(mols)} molecules, N_C {lo}-{hi}")
        cols = compute_bin_table_v2(pop, np.ones(len(mols)), axes, progress=progress)
        header = ["# pahchem PAH destruction, charge and hydrogenation per molecule (pahchem-nd v2)",
                  "# Script: pahchem/export_pah_tables.py (export_v2)",
                  f"# Bin: {label}; {len(mols)} PAHdb v4.00 molecules with {lo} <= N_C < {hi}, equal weights: "
                  + ", ".join(m.name for m in mols),
                  "# Physics: pahchem.population (charge-averaged chain, its defaults); Draine 1978 x G0, no old stars, "
                  f"to 13.6 eV; n(H) = nH; no ions; the CR-UV field of the zeta > 0 nodes at x(H2) = {cr_uv.X_H2_REF:g} "
                  "(cr_uv.X_H2_REF, its reference gas; the H chemistry takes atomic gas)",
                  "# Units: log_k_carbon log10(C atoms lost s^-1 / 2), log_k_fold log10(fold events s^-1) (floor -100); "
                  "f_* shares; h2_per_pah_per_s [s^-1]",
                  f"# Stamp: {table_stamp(params)}"]
        path = out_dir / f"pahchem_v2_{label}.dat"
        write_nd_table_v2(path, axes, cols, header)
        written.append(path)
        progress(f"  wrote {path}")
    return written


def export_v2_from_config(config_path=None, output_dir=None, axes=None, params=None, library=None, cache_dir=None,
                          progress=print):
    """Export ``pahchem-nd v2`` tables for all free-PAH bins in the active grain-size config (Draine+21 ``N_C``
    edges from each bin's ``amin``/``amax`` in ``get_lognormal_parameters``, sharing rounded interior boundaries
    between neighbouring bins so no molecules fall in gaps). Returns the summary dict expected by
    ``export_all_grain_data``."""
    if config_path:
        set_config_path(config_path)
    out_dir = Path(output_dir) if output_dir else get_model_data_dir(create=True) / "PAH_dissociation_data"
    pah_bins = sorted(get_bins(is_pah=True), key=lambda b: (b["composition"], b["bin_rank"], b["index"]))
    raw = []
    for b in pah_bins:
        lp = get_lognormal_parameters(b["id"], model_name="basic")
        amin_um = float(lp["amin"]) if "amin" in lp and lp["amin"] is not None else float(lp["a0"]) / 1.5**(1.0 / 3.0)
        amax_um = float(lp["amax"]) if "amax" in lp and lp["amax"] is not None else float(lp["a0"]) * 1.5**(1.0 / 3.0)
        nc_lo = max(1, int(round(418.0 * (amin_um * 1e4 / 10.0) ** 3)))
        nc_hi = max(nc_lo + 1, int(round(418.0 * (amax_um * 1e4 / 10.0) ** 3)))
        raw.append([b["id"], b["composition"], nc_lo, nc_hi])
    # Share exact integer interior boundaries between adjacent bins of the same composition
    for i in range(len(raw) - 1):
        if raw[i][1] == raw[i + 1][1] and abs(raw[i][3] - raw[i + 1][2]) <= 2:
            raw[i + 1][2] = raw[i][3]
    nc_bins = [(bid, lo, hi) for bid, _comp, lo, hi in raw]
    written = export_v2(nc_bins, out_dir, axes=axes, params=params, library=library, cache_dir=cache_dir,
                        progress=progress)
    return {"output_dir": str(out_dir), "file_count": len(written), "tables_generated": len(written)}


def main(config_path=None, output_dir=None, axes=None, states_dir=None, params=None, workers=None, records=None):
    """Write the tables of every free-PAH bin; bins run in parallel.

    STALE (v1, BaselineModel): warns; ``export_v2`` is its successor (clean-up topic 9, G1).

    ``workers``: processes for the bins (default: one per bin, up to
    ``population.default_workers``: $CALIMA_WORKERS, else min(8, cores);
    1 runs them in this process). ``records``: PAHdb v4.00's
    ``ames_suite.xml_index`` (read from the dataset if None; ``pahdb_bare_skeletons``).
    """
    from concurrent.futures import ProcessPoolExecutor

    from pycalima.pahchem._keys import table_stamp
    from pycalima.pahchem.baseline import Params
    from pycalima.pahchem.molecule import PAHSpecies
    from pycalima.pahchem.population import default_workers

    import warnings
    warnings.warn("export_pah_tables (pahchem-nd v1) runs BaselineModel's physics (no cosmic rays, no sequential "
                  "products, Draine 5-13.6 eV): stale until the full re-export on Population (export_v2, pahchem-nd v2) "
                  "at the RAMSES milestone (clean-up topic 9, G1)", stacklevel=2)
    if config_path:
        set_config_path(config_path)
    axes = axes_from_config() if axes is None else axes
    out_dir = Path(output_dir) if output_dir else get_model_data_dir(create=True) / "PAH_dissociation_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    states = Path(states_dir) if states_dir else _paths.get_model_data_dir() / "PAH_states"
    jobs = []
    for b in get_bins(is_pah=True):
        a0_um = get_lognormal_parameters(b["id"], model_name="basic")["a0"]
        nc = int(418 * (a0_um * 1e4 / 10.0) ** 3)              # Draine+21 eq. 8
        parent = parent_for(nc)
        if parent is None:
            print(f"[{b['id']}] N_C = {nc}: no PAHdb parent; skipped (cluster bins: see docs/physics/pah-photophysics/open-questions.md)")
            continue
        key, fparent, fanion = PARENT_FILES[parent]
        if not (states / fparent).exists():
            print(f"[{b['id']}] missing {states / fparent}; skipped")
            continue
        species = PAHSpecies.from_states_file(states / fparent)
        if records is None:
            records = _v400_records()
        skel = pahdb_bare_skeletons(PARENT_UIDS[parent], records)
        bare = {z: sp for z, (_, sp) in skel.items()}
        uids = {z: uid for z, (uid, _) in skel.items()}
        print(f"[{b['id']}] N_C = {nc} -> {species.formula} (bare: PAHdb v4.00 UIDs {uids})")
        anion = states / fanion if (states / fanion).exists() else None
        task = (key, states / fparent, bare, anion, params, axes)
        jobs.append((b, nc, species, uids, task))

    n_workers = min(len(jobs), default_workers()) if workers is None else max(1, int(workers))
    if n_workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            tables = list(pool.map(_bin_table, [job[-1] for job in jobs]))
    else:
        tables = [_bin_table(job[-1]) for job in jobs]

    written = []
    for (b, nc, species, uids, _), (log_k, aux) in zip(jobs, tables):
        header = get_header_lines(
            "pahchem carbon-loss (photolysis) rate per molecule", "pahchem/export_pah_tables.py",
            bin_info=f"PAH Bin: {b['id']} (N_C = {nc}; molecule {species.formula}; bare skeleton PAHdb v4.00 "
                     f"UIDs {', '.join(f'{z:+d}: {u}' for z, u in sorted(uids.items()))}, other charges the nearest)",
            val_desc="Values: log10(k [s^-1]), carbon atoms lost per second / 2; floor -100 = no carbon loss")
        header += ["# WARNING: stale physics (BaselineModel; clean-up topic 9, G1): the successor is export_v2, "
                   "pahchem-nd v2 on Population",
                   f"# Physics: pahchem.baseline (method_cards/pahchem_baseline.toml), carbon loss "
                   f"'{(params or Params()).carbon_loss}'; Draine 1978 field shape; n(H) = nH",
                   f"# Stamp: {table_stamp(params or Params())}"]
        path = out_dir / f"pahchem_dissociation_{b['id']}.dat"
        write_nd_table(path, axes, log_k, header)
        atomic_write(out_dir / f"pahchem_state_{b['id']}.npz", lambda tmp: np.savez(tmp, **axes, **aux))
        written.append(path)
        print(f"  wrote {path}")
    return {"output_dir": str(out_dir), "file_count": len(written), "tables_generated": len(written)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--workers", type=int, default=None, help="processes for the bins (default: one per bin, up to $CALIMA_WORKERS or 8)")
    args = ap.parse_args()
    main(config_path=args.config, output_dir=args.output_dir, workers=args.workers)
