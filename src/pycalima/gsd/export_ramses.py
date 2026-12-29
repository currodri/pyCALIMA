"""RAMSES-CALIMA tables of the GSD's grain chains for the dust precool (RAMSES process 5: the area-node charging, the
pseudo-bin RT optics and the dust temperature; CALIMA_GSD_dev studies/ramses_p5_20261130).

A chain is one composition's contiguous grain bins on one grid (``gsd.grid.MassGrid``: its radius edges, one
density). For chain NN (in the run's order, from 01) and its bins, numbered as RAMSES's dust bins (DustBin_MM, from
``first_bin``):

- ``gsd_charging_Chain_NN_Rjj.dat``, j = 00 ...: the WDB06rt table (``rt_group_charging`` format 3, the file
  RAMSES reads per dust bin today) of each radius of the area-node charging (``charging.AreaNodeCharging``):
  ``radii_per_bin`` radii per bin, geometric from edge to edge, neighbouring bins sharing their edge radius, so
  sum(r_i - 1) + 1 tables. RAMSES blends the two radii bracketing a bin's area node per unit area at fixed potential
  (``charging.blend_table``).
- ``gsd_optics_DustBin_MM_Pk.txt``, k = 0 ... n-1: the per-gram C_abs, C_sca and C_rp (cm^2 per g; C_rp = C_abs +
  (1 - g) C_sca) of bin MM's pseudo-bin k, the PL2M profile at in-bin state s_k (``optics.pseudo_bin_tables``,
  s_k = (1 - cos(pi k/(n - 1)))/2), on the 241 wavelengths of RAMSES's ``averaged_cross_section_DustBin_MM.txt`` and
  in its format (with the Mathis-ISRF averages): each is an ordinary dust bin of RAMSES's RT optics (SED polling,
  the IR means, the shielding bands; decided 2026-11-18). The single-grain cross sections are the staging exporter's
  (``dust_oppacity.compute_component_cross_sections_mie``): Mie on Draine's graphite (1/3-2/3) or suvSil, with the
  X-ray extension.
- ``gsd_tdust_Chain_NN.dat``: per bin and pseudo-bin, what the cell's dust temperature needs per gram
  (``optics.PseudoBinOptics``): the Planck-mean absorption on its 48 temperature nodes, and the absorbed power and
  6.8-13.6 eV photons of the UV background at G0 = 1 Habing (the Mathis shape over 1-13.6 eV).
- ``VERSION_gsd_p5.txt``: the code, its commit, the chains, the radii.

The optics and dust-temperature tables carry their contract (merged audit CODE B2): lines ``#@ key values`` after the
header, which RAMSES checks against its run (``dust_gsd_optics``: gsd_optics_init) and stops on a mismatch, so that a
table for another layout of the same bin count is refused. Every other reader takes them as comments (RAMSES's
optics reader of staging included). Both tables give ``#@ gsd_contract 1``, ``#@ material`` (the chain's: RAMSES
takes graphite for a carbon-only chain, else silicate), ``#@ rho`` [g cm^-3] and ``#@ a_edges`` [cm] (the chain's
nb + 1 radius edges in the T_d table, the bin's two in an optics table); the T_d table ``#@ npseudo n``, an optics
table ``#@ pseudo k n`` and ``#@ s_k`` (its in-bin state). ``read_contract`` reads them back.

    python -m pycalima.gsd.export_ramses OUTDIR --chain graphite:2.2:4e-7,3e-6,1e-4 --chain silicate:3.3:1e-7,2e-6,1e-4
        [--radii 3 | --radii 3,5 (per bin)] [--u-grid ramses|default] [--n-pseudo 5] [--n-nodes 64]

The radii per bin: 3 by default (``--radii``, ``Chain.radii_per_bin``; it was 5 until the user's decision of
2026-12-10). A chain can carry its own as a fourth field, ``material:rho:edges:r`` (one count for its bins, or
``r1/r2/...`` one per bin), which overrides ``--radii`` for that chain. The decided counts are per layout, for both
of its chains (graphite and silicate on the same edges): s14 (the stretched 14-bin grid) at 2, ``--radii 2``; carbon7
(CarbonLayout's 7 grain bins) at 3, the default (CALIMA_GSD_dev studies/ramses_p5_20261130, the table check of run 6:
s14 at r = 2 within 0.62 of the rule in both chains, carbon7 at r = 2 failing it at 1.21 in graphite's bin 2). RAMSES
infers each bin's count from the radius tables, so the chains may differ (e.g. ``--chain graphite:2.2:<edges>:3
--chain silicate:3.3:<edges>:2``).

The groups are RAMSES's 8 (``rt_group_charging.DEFAULT_GROUP_L0/L1``) unless ``--groups`` gives a JSON pair.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .optics import mie_per_gram  # noqa: F401  (the single-grain optics of the tables)

#: RAMSES's wavelengths of the per-bin optical tables [um] (``export_dust_optical_properties``)
RAMSES_LAMBDA_UM = np.logspace(-3, 3, 241)


@dataclass
class Chain:
    """One chain: its material (any material accepted by ``optics.mie_per_gram``, e.g. 'graphite', 'silicate', 'iron',
    'forsterite', 'enstatite', 'mg_silicate', 'iron_oxide'; note that RAMSES's Fortran ``gsd_optics_init`` contract
    currently expects 'graphite' or 'silicate' until extended), density [g cm^-3], radius edges [cm] and the radii per
    bin of its charging tables (an int, or one per bin)."""
    material: str
    rho: float
    a_edges: np.ndarray
    radii_per_bin: object = 3

    def grid(self):
        from .grid import MassGrid

        a = np.asarray(self.a_edges, float)
        return MassGrid(4.0 / 3.0 * np.pi * self.rho * a ** 3, self.rho)

    def counts(self):
        nb = np.asarray(self.a_edges).size - 1
        return np.broadcast_to(np.asarray(self.radii_per_bin, int), (nb,)).copy()

    def radii(self):
        """(the chain's radii, in order, the edges shared; for each bin the indices of its radii in that list)."""
        a = np.asarray(self.a_edges, float)
        out, idx = [], []
        for i, n in enumerate(self.counts()):
            if n < 2:
                raise ValueError("radii_per_bin must be at least 2 (the bin's edges)")
            r = np.geomspace(a[i], a[i + 1], int(n))
            if out:
                r = r[1:]                                   # the lower edge is the previous bin's upper one
                first = len(out) - 1
            else:
                first = 0
            out.extend(float(x) for x in r)
            idx.append(list(range(first, len(out))))
        return np.array(out), idx


def _header(title, bin_info, val_desc):
    from pycalima.models.grain_size_config import get_header_lines

    return get_header_lines(title=title, script_name="pycalima/gsd/export_ramses.py", bin_info=bin_info,
                            val_desc=val_desc)


def export_charging(out, ichain, chain, groups, u_grid=None, cache=True):
    """The chain's radius tables (module doc). Returns the file names."""
    from pycalima.models.dust_charge import rt_group_charging as rg

    from .charging import bin_table, charging_material, physics_hash

    L0, L1 = (tuple(float(x) for x in g) for g in groups)
    wmat = charging_material(chain.material)
    radii, idx = chain.radii()
    names = []
    for j, r in enumerate(radii):
        bins = [i for i, ix in enumerate(idx) if j in ix]
        tab = dict(bin_table(wmat, float(r), L0, L1, cache, u_grid))
        tab["version"] = int(round(float(tab["version"])))     # the disk cache keeps it as a float; RAMSES reads an int
        with tempfile.TemporaryDirectory() as td:
            p = rg.write_bin_table(tab, Path(td) / "t.dat")
            body = Path(p).read_text()
        name = f"gsd_charging_Chain_{ichain:02d}_R{j:02d}.dat"
        head = _header("GSD area-node charging: one radius of a chain (WDB06rt table)",
                       f"Chain {ichain:02d} ({chain.material}, charged as {wmat}, rho {chain.rho:.6g}), radius {j} of "
                       f"{radii.size}: a = {r:.15e} cm, serves bins {bins} of the chain",
                       f"U grid {tab['U'].size} nodes to {float(np.max(tab['U'])):g} V; charging physics hash "
                       f"{physics_hash()}")
        Path(out, name).write_text("\n".join(head) + "\n" + body)
        names.append(name)
    return names


#: the version of the tables' contract lines (module doc; RAMSES dust_gsd_optics reads version 1)
CONTRACT_VERSION = 1


def contract_lines(chain, a_edges, **extra):
    """The ``#@`` contract lines of a table of ``chain`` (module doc): the version, material, density, the radius edges
    ``a_edges`` [cm], then ``extra`` (key: a value or a sequence of values) in order."""
    def fmt(v):
        if isinstance(v, (int, np.integer)):
            return f"{int(v):d}"
        return f"{float(v):.17e}"

    out = [f"#@ gsd_contract {CONTRACT_VERSION:d}", f"#@ material {chain.material}", f"#@ rho {fmt(chain.rho)}",
           "#@ a_edges " + " ".join(fmt(float(a)) for a in np.asarray(a_edges, float))]
    for k, v in extra.items():
        vals = v if isinstance(v, (list, tuple)) else [v]
        out.append(f"#@ {k} " + " ".join(fmt(x) for x in vals))
    return out


def read_contract(path):
    """The ``#@`` contract lines of a table (module doc) as {key: [values as str]}."""
    out = {}
    for ln in Path(path).read_text().splitlines():
        if ln.startswith("#@"):
            w = ln[2:].split()
            if w:
                out[w[0]] = w[1:]
    return out


def _write_optical(path, lam_um, C, info, contract=()):
    from pycalima.models.dust_radiation.dust_oppacity import compute_isrf_averaged_cross_sections

    wav_cm = np.asarray(lam_um) * 1e-4
    isrf = compute_isrf_averaged_cross_sections(wavelengths_cm=wav_cm, C_abs=C[:, 0], C_sca=C[:, 1], C_rp=C[:, 2])
    lines = _header("Dust optical properties (GSD pseudo-bin)", info,
                    "Columns: lambda[Angstrom] C_abs[cm^2/g_dust] C_sca[cm^2/g_dust] C_rp[cm^2/g_dust]")
    lines += list(contract)
    lines += ["# NWAV", f"{wav_cm.size:d}", "# ISRF-average: Mathis83, energy range [0.1, 13.6] eV",
              "# ISRF_AVG_CROSS_SECTIONS_CM2: C_abs_ISRF C_sca_ISRF C_rp_ISRF",
              f"{isrf['C_abs_isrf']: .12E} {isrf['C_sca_isrf']: .12E} {isrf['C_rp_isrf']: .12E}", "# "]
    lines += [f"{wav_cm[j] * 1e8:20.12e} {C[j, 0]:20.12e} {C[j, 1]:20.12e} {C[j, 2]:20.12e}" for j in range(wav_cm.size)]
    Path(path).write_text("\n".join(lines) + "\n")


def pseudo_bin_optics(chain, n=5, n_nodes=64, lam_um=RAMSES_LAMBDA_UM):
    """[bin, n, lam, 3]: the per-gram C_abs, C_sca, C_rp of every bin's n pseudo-bins (``optics.pseudo_bin_tables``)."""
    from .optics import pseudo_bin_tables

    f = mie_per_gram(chain.material, chain.rho)
    return pseudo_bin_tables(chain.grid(), lambda a: f(a, lam_um), n=n, n_nodes=n_nodes)


#: Materials currently accepted by RAMSES's Fortran ``gsd_optics_init`` contract check.
RAMSES_CONTRACT_MATERIALS = ("graphite", "silicate")


def _check_ramses_material(material, allow_unsupported_material=False):
    if not allow_unsupported_material and material not in RAMSES_CONTRACT_MATERIALS:
        raise ValueError(
            f"RAMSES gsd_optics_init currently accepts only {RAMSES_CONTRACT_MATERIALS}, got {material!r}; "
            "pass allow_unsupported_material=True to export anyway"
        )


def export_optics(out, first_bin, chain, n=5, n_nodes=64, lam_um=RAMSES_LAMBDA_UM,
                  allow_unsupported_material=False):
    """The chain's pseudo-bin optical tables (module doc). Returns the file names."""
    from .optics import pseudo_states

    _check_ramses_material(chain.material, allow_unsupported_material)

    tab = pseudo_bin_optics(chain, n, n_nodes, lam_um)
    s = pseudo_states(n)
    a = np.asarray(chain.a_edges, float)
    names = []
    for i in range(tab.shape[0]):
        for k in range(n):
            name = f"gsd_optics_DustBin_{first_bin + i:02d}_P{k}.txt"
            _write_optical(Path(out, name), lam_um, tab[i, k],
                           f"Bin ID: DustBin_{first_bin + i:02d}, Composition: {chain.material}, GSD pseudo-bin {k} of "
                           f"{n} (in-bin state s = {s[k]:.15e}), bin edges {a[i]:.15e} - {a[i + 1]:.15e} cm, "
                           f"rho {chain.rho:.6g}, PL2M profile on {n_nodes} nodes",
                           contract_lines(chain, a[i:i + 2], pseudo=(int(k), int(n)), s_k=float(s[k])))
            names.append(name)
    return names


def export_tdust(out, ichain, chain, groups, n=5, n_nodes=64, allow_unsupported_material=False):
    """The chain's per-gram dust-temperature table (module doc): per bin and pseudo-bin, the Planck-mean absorption on
    ``PseudoBinOptics.planck_t``, the background's absorbed power and 6.8-13.6 eV photons at G0 = 1."""
    from .optics import PseudoBinOptics

    _check_ramses_material(chain.material, allow_unsupported_material)

    f = mie_per_gram(chain.material, chain.rho)
    po = PseudoBinOptics(chain.grid(), lambda a, lam: f(a, lam)[..., 0], groups, n=n, n_nodes=n_nodes)
    nb = chain.grid().n_bins
    name = f"gsd_tdust_Chain_{ichain:02d}.dat"
    head = _header("GSD per-gram dust temperature tables of a chain (pseudo-bins)",
                   f"Chain {ichain:02d} ({chain.material}, rho {chain.rho:.6g}), {nb} bins x {n} pseudo-bins",
                   "Lines: nbin npseudo nT; T nodes [K]; then per bin and pseudo-bin: kappa_P(T) [cm^2 g^-1] on the T "
                   "nodes, then P_bg [erg s^-1 g^-1] and the 6.8-13.6 eV photons [s^-1 g^-1] at G0 = 1 Habing")
    lines = head + contract_lines(chain, chain.a_edges, npseudo=int(n))
    lines += [f"{nb:d} {n:d} {po.planck_t.size:d}", " ".join(f"{t:.15e}" for t in po.planck_t)]
    for i in range(nb):
        for k in range(n):
            lines.append(" ".join(f"{v:.15e}" for v in po.fixed["planck"][i, k]))
            lines.append(f"{po.fixed['bg_power'][i, k]:.15e} {po.fixed['bg_uv'][i, k]:.15e}")
    Path(out, name).write_text("\n".join(lines) + "\n")
    return [name], po


def export(out, chains, groups=None, u_grid=None, n=5, n_nodes=64, cache=True, allow_unsupported_material=False):
    """Every chain's tables (module doc), in ``out``. Returns {file: description}."""
    from pycalima.models.dust_charge import rt_group_charging as rg
    from pycalima._provenance import provenance_string

    groups = (rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1) if groups is None else groups
    os.makedirs(out, exist_ok=True)
    files, first = {}, 1
    lines = [f"pycalima/gsd/export_ramses.py; {provenance_string()}",
             f"groups L0 {list(groups[0])} L1 {list(groups[1])}; U grid {u_grid}; {n} pseudo-bins on {n_nodes} nodes"]
    for ic, ch in enumerate(chains, start=1):
        radii, _ = ch.radii()
        for f in export_charging(out, ic, ch, groups, u_grid, cache):
            files[f] = "charging radius"
        for f in export_optics(out, first, ch, n, n_nodes,
                               allow_unsupported_material=allow_unsupported_material):
            files[f] = "pseudo-bin optics"
        for f in export_tdust(out, ic, ch, groups, n, n_nodes,
                              allow_unsupported_material=allow_unsupported_material)[0]:
            files[f] = "dust temperature"
        lines.append(f"Chain {ic:02d}: {ch.material}, rho {ch.rho}, DustBin_{first:02d}-{first + len(ch.a_edges) - 2:02d}, "
                     f"edges {list(map(float, ch.a_edges))} cm, radii per bin {ch.counts().tolist()}, "
                     f"{radii.size} radius tables")
        first += len(ch.a_edges) - 1
    Path(out, "VERSION_gsd_p5.txt").write_text("\n".join(lines) + "\n")
    return files


#: version of ``VERSION_gsd_freeze.json`` written by ``export_freeze``
FREEZE_VERSION = 1


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_freeze(out, chains, *, groups=None, u_grid=None, n=5, n_nodes=64, cache=True,
                  allow_unsupported_material=False, include_isrf=True, include_exchange=True,
                  pah_anchors=None, pah_cache_dir=None, workers=1, force_pah=False, allow_dirty=False):
    """Export a self-consistent, physics-stamped RAMSES GSD table bundle and ``VERSION_gsd_freeze.json`` manifest.

    Writes Process 5 tables (``export``), optional compact ISRF tables (``isrf_table.AreaNodeISRF``), optional
    growth/sublimation tables (``export_exchange.write_chain``, preserving original 1-based chain indices), and
    optional ``FORMAT_VERSION = 4`` PAH ``AnchorKernels`` (``.npz``). Refuses a ``-dirty`` git tree unless
    ``allow_dirty=True``, and refuses custom ``groups`` when ``include_isrf=True`` (ISRF tables are fixed to the
    standard 8 groups). Writes ``VERSION_gsd_freeze.json`` atomically last with per-file SHA-256 digests.
    """
    from pycalima._provenance import provenance_string
    from pycalima.models.dust_charge import rt_group_charging as rg
    from pycalima.pahchem._keys import table_stamp

    from . import charging as _ch
    from . import export_exchange as _ee
    from . import isrf_table as _it
    from . import materials as _mat
    from . import pah_kernels as _pk

    prov = provenance_string()
    if not allow_dirty and "-dirty" in prov:
        raise ValueError(f"Refusing to freeze tables from a dirty git tree ({prov}); commit changes or pass "
                         "allow_dirty=True")
    def_groups = (tuple(float(x) for x in rg.DEFAULT_GROUP_L0), tuple(float(x) for x in rg.DEFAULT_GROUP_L1))
    use_groups = def_groups if groups is None else (tuple(float(x) for x in groups[0]),
                                                    tuple(float(x) for x in groups[1]))
    if include_isrf and (not np.allclose(use_groups[0], def_groups[0]) or not np.allclose(use_groups[1], def_groups[1])):
        raise ValueError("include_isrf=True requires the default 8 RT groups (AreaNodeISRF is fixed to DEFAULT_GROUP_L0/L1)")

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = dict(export(out_dir, chains, use_groups, u_grid, n, n_nodes, cache,
                        allow_unsupported_material=allow_unsupported_material))
    files["VERSION_gsd_p5.txt"] = "process 5 summary"

    if include_isrf:
        seen_wmat = []
        for ch in chains:
            wmat = _ch.charging_material(ch.material)
            if wmat not in seen_wmat:
                seen_wmat.append(wmat)
        for wmat in seen_wmat:
            t_isrf = _it.AreaNodeISRF.build(wmat, alpha=True, workers=workers, cache=cache)
            fname = f"gsd_isrf_{wmat}.dat"
            t_isrf.write(out_dir / fname, prov)
            files[fname] = "compact ISRF charging"

    if include_exchange:
        for ic, ch in enumerate(chains, start=1):
            try:
                rec = _mat.get_material(ch.material)
            except (KeyError, ValueError):
                rec = None
            if rec is not None and rec.growth is not None:
                fname = f"gsd_exchange_Chain_{ic:02d}.dat"
                _ee.write_chain(ch.material, out_dir / fname, rho=ch.rho)
                files[fname] = "growth/sublimation constants"

    if pah_anchors:
        pah_dir = out_dir / "pah_kernels"
        for _name, path_str, _sec in _pk.build_molecules(
            pah_anchors, pah_dir, L0=use_groups[0], L1=use_groups[1],
            cache_dir=pah_cache_dir, workers=workers, force=force_pah,
        ):
            rel = str(Path(path_str).relative_to(out_dir))
            files[rel] = "PAH anchor kernel"

    chain_meta = []
    first = 1
    for ic, ch in enumerate(chains, start=1):
        nb = len(ch.a_edges) - 1
        chain_meta.append({
            "index": ic,
            "material": ch.material,
            "charging_material": _ch.charging_material(ch.material),
            "rho": float(ch.rho),
            "a_edges": [float(x) for x in ch.a_edges],
            "radii_per_bin": ch.counts().tolist(),
            "first_bin": first,
            "n_bins": nb,
            "ramses_readable": ch.material in RAMSES_CONTRACT_MATERIALS,
        })
        first += nb

    file_records = {}
    for rel in sorted(files):
        p = out_dir / rel
        file_records[rel] = {"role": files[rel], "sha256": _sha256(p), "bytes": int(p.stat().st_size)}

    manifest = {
        "freeze_version": FREEZE_VERSION,
        "provenance": prov,
        "charging_physics_hash": _ch.physics_hash(),
        "pah_kernel_format_version": int(_pk.FORMAT_VERSION),
        "pah_kernel_physics_version": int(_pk.KERNEL_PHYSICS_VERSION),
        "pah_table_stamp": table_stamp(_pk.kernel_params()),
        "groups": {"L0": list(use_groups[0]), "L1": list(use_groups[1])},
        "u_grid": None if u_grid is None else {"n": int(np.asarray(u_grid).size), "min": float(np.min(u_grid)),
                                               "max": float(np.max(u_grid))},
        "n_pseudo": int(n),
        "n_nodes": int(n_nodes),
        "chains": chain_meta,
        "files": file_records,
    }
    mpath = out_dir / "VERSION_gsd_freeze.json"
    tmp = out_dir / f".VERSION_gsd_freeze.tmp.{os.getpid()}.json"
    try:
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, mpath)
    finally:
        if tmp.exists():
            tmp.unlink()
    return manifest


def verify_freeze(out_dir, *, allow_extra_files=False, check_pah_stamps=True):
    """Verify a frozen RAMSES table directory against its ``VERSION_gsd_freeze.json`` manifest.

    Checks manifest integrity, per-file SHA-256 digests, absence of unlisted files (unless ``allow_extra_files``),
    optics/tdust ``#@`` contract consistency, and PAH kernel format/stamps. Returns the manifest dict or raises
    ``ValueError`` listing every discrepancy.
    """
    from . import pah_kernels as _pk

    root = Path(out_dir)
    mpath = root / "VERSION_gsd_freeze.json"
    if not mpath.exists():
        raise ValueError(f"Missing freeze manifest: {mpath}")
    manifest = json.loads(mpath.read_text())
    errors = []
    if manifest.get("freeze_version") != FREEZE_VERSION:
        errors.append(f"freeze_version {manifest.get('freeze_version')} != {FREEZE_VERSION}")

    listed = set(manifest.get("files", {}).keys())
    for rel, rec in sorted(manifest.get("files", {}).items()):
        p = root / rel
        if not p.exists():
            errors.append(f"missing file: {rel}")
            continue
        if int(p.stat().st_size) != int(rec["bytes"]):
            errors.append(f"size mismatch for {rel}: {p.stat().st_size} != {rec['bytes']}")
        digest = _sha256(p)
        if digest != rec["sha256"]:
            errors.append(f"sha256 mismatch for {rel}")
        if rec["role"] == "dust temperature":
            c = read_contract(p)
            if not c or c.get("gsd_contract") != [str(CONTRACT_VERSION)]:
                errors.append(f"invalid contract in {rel}")
        elif rec["role"] == "pseudo-bin optics":
            c = read_contract(p)
            if not c or c.get("gsd_contract") != [str(CONTRACT_VERSION)]:
                errors.append(f"invalid contract in {rel}")
        elif rec["role"] == "PAH anchor kernel" and check_pah_stamps:
            try:
                anc = _pk.AnchorKernels.load(p, check_stamp=False)
                if anc.physics_stamp is None:
                    errors.append(f"{rel}: missing physics_stamp")
                else:
                    if anc.physics_stamp.get("kernel_physics_version") != manifest.get("pah_kernel_physics_version"):
                        errors.append(f"{rel}: kernel_physics_version mismatch")
                    if anc.physics_stamp.get("table_stamp") != manifest.get("pah_table_stamp"):
                        errors.append(f"{rel}: pah_table_stamp mismatch")
            except Exception as exc:
                errors.append(f"{rel}: failed to load AnchorKernels ({exc})")

    if not allow_extra_files:
        actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
        actual.discard("VERSION_gsd_freeze.json")
        extra = sorted(actual - listed)
        if extra:
            errors.append(f"unlisted files present: {extra}")

    if errors:
        raise ValueError("Freeze verification failed:\n  - " + "\n  - ".join(errors))
    return manifest


def _parse_chain(text):
    """'material:rho:edges' or 'material:rho:edges:r' (r one count, or r1/r2/... per bin) -> (Chain, its own radii
    per bin or None)."""
    parts = text.split(":")
    if len(parts) not in (3, 4):
        raise ValueError(f"a chain is material:rho:edges[:r], got {text!r}")
    ch = Chain(parts[0], float(parts[1]), np.array([float(x) for x in parts[2].split(",")]))
    own = None
    if len(parts) == 4:
        own = [int(x) for x in parts[3].split("/")]
        nb = ch.a_edges.size - 1
        if len(own) not in (1, nb):
            raise ValueError(f"chain {text!r}: {len(own)} radii counts for {nb} bins")
        ch.radii_per_bin = own[0] if len(own) == 1 else own
    return ch, own


def main(argv=None):
    from .charging import RAMSES_U_GRID, U_GRID

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--chain", action="append", required=True,
                    help="material:rho:a_edge0,a_edge1,... [cm][:r] (r: this chain's radii per bin, or r1/r2/... per bin)")
    ap.add_argument("--radii", default="3", help="radii per bin of the chains without their own: one count, or a comma "
                    "list per bin of those chains")
    ap.add_argument("--u-grid", choices=("ramses", "default"), default="ramses")
    ap.add_argument("--groups", default=None, help="JSON [L0, L1] [eV]")
    ap.add_argument("--n-pseudo", type=int, default=5)
    ap.add_argument("--n-nodes", type=int, default=64)
    ap.add_argument("--allow-unsupported-material", action="store_true",
                    help="allow materials outside RAMSES_CONTRACT_MATERIALS ('graphite', 'silicate')")
    ap.add_argument("--freeze", action="store_true",
                    help="write full frozen bundle (Process 5 + ISRF + exchange + VERSION_gsd_freeze.json)")
    ap.add_argument("--no-isrf", action="store_true", help="with --freeze, skip gsd_isrf_*.dat")
    ap.add_argument("--no-exchange", action="store_true", help="with --freeze, skip gsd_exchange_Chain_*.dat")
    ap.add_argument("--allow-dirty", action="store_true", help="with --freeze, allow exporting from a dirty git tree")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    parsed = [_parse_chain(c) for c in a.chain]
    chains = [ch for ch, _ in parsed]
    rest = [ch for ch, own in parsed if own is None]
    counts = [int(x) for x in a.radii.split(",")]
    if len(counts) > 1:
        if len(counts) != sum(ch.a_edges.size - 1 for ch in rest):
            raise ValueError("--radii as a list needs one count per bin of the chains without their own")
        k = 0
        for ch in rest:
            nb = ch.a_edges.size - 1
            ch.radii_per_bin = counts[k:k + nb]
            k += nb
    else:
        for ch in rest:
            ch.radii_per_bin = counts[0]
    groups = None if a.groups is None else tuple(json.loads(a.groups))
    u_grid = RAMSES_U_GRID if a.u_grid == "ramses" else U_GRID
    if a.freeze:
        manifest = export_freeze(
            a.out, chains, groups=groups, u_grid=u_grid, n=a.n_pseudo, n_nodes=a.n_nodes,
            allow_unsupported_material=a.allow_unsupported_material,
            include_isrf=not a.no_isrf, include_exchange=not a.no_exchange,
            workers=a.workers, allow_dirty=a.allow_dirty,
        )
        print(f"froze {len(manifest['files'])} files to {a.out}")
    else:
        files = export(a.out, chains, groups, u_grid, a.n_pseudo, a.n_nodes,
                       allow_unsupported_material=a.allow_unsupported_material)
        print(f"wrote {len(files)} files to {a.out}")


if __name__ == "__main__":
    main()
