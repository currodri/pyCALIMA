#!/usr/bin/env python3
"""Recurrent-fluorescence levels from the Octopus TD-DFT library (``uvlib``) against Malloci+07, and their effect.

The levels are read off a cross section by ``photo.rf_levels_from_cross_section`` (one level per band at 0.5-3.1 eV,
f >= 1e-4), from:
- ``uvlib``: N_C x ``uvlib.per_carbon(N_C, Z)`` on the library's own energy grid, "mixed" (the default structure: the mean
  over the isomers of a size) and "compact" (the circumcoronene family);
- Malloci+07 (``malloci2007``), the named molecules, as ``BaselineModel`` takes for coronene+ and circumcoronene+.

1. The levels at every uvlib anchor (C16 ... C216, Z = -1 ... +2) and Malloci's for the coronenes; C-fig0 shows the
   levels against N_C by charge (uvlib mixed and compact; the 39 Malloci cations and their dications as points).
2. **The gate (C0).** k_RF(E), the total RF photon rate, of C24H12+ and C54H18+ on their PAHdb v4.00 modes, uvlib
   against Malloci at 4-10 eV: within ~x2 passes.
3. ``--effect``: the multiphoton k_H on K_H_G0_GRID, the single-event Y_H at 6 / 8 / 10 / 12 eV, and the IR share of the
   deposited energy (Draine shape, the population's inputs), without RF, with Malloci's and with uvlib's levels, for
   C24H12+, C54H18+, C96H24+, C150H30+ and C54H18++; and the time of one CascadeModel with and without levels. C-fig1.
4. ``--measured``: k_RF(E) of anthracene+ (C14H10) and tetracene+ (C18H12) on their PAHdb v4.00 modes (the records
   exist; ``library_v400`` stops at N_C 21) against the storage-ring rates of Martin+13 and Bernard+23 (Table 3,
   iterated), with Malloci's and uvlib's levels (tetracene, N_C 18, is inside uvlib's range by interpolation between C16
   and C24; anthracene, N_C 14, is held at C16, an extrapolation). C-fig0b.

    python diagnostics/pahchem/check_rf_levels.py [--effect] [--measured] [--outdir DIR] [--json FILE]
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.pahchem import ames_suite, dos, emission, energy_me, malloci2007, photo, population, uvlib
from pycalima.pahchem.baseline import Params

ANCHORS = (16, 24, 32, 42, 54, 96, 150, 216)
E_GATE_EV = np.arange(4.0, 10.01, 0.5)
#: measured RF rates [s^-1] at internal energy [eV]: Bernard+23 Table 3 (tetracene+, iterated; no error bars), Martin+13
#: (anthracene+)
MEASURED = {"C18H12": ("tetracene", [(7.0, 139.0), (7.4, 217.0), (8.0, 391.0), (8.2, 466.0), (8.6, 648.0), (9.0, 874.0),
                                    (9.4, 1150.0)], "Bernard+23"),
            "C14H10": ("anthracene", [(6.6, 120.0), (6.7, 200.0), (6.8, 250.0)], "Martin+13")}


def uvlib_levels(nc, z, structure="mixed"):
    """((E_n [eV], f), ...) of the uvlib levels of (N_C, Z): ``photo.rf_levels`` "uvlib" (the molecules' own levels,
    ``uvlib.rf_levels``, since clean-up topic 2 C2; before, the levels of the per-carbon anchor spectrum, read below
    3.3 eV), none for Z < +1."""
    return tuple((e / photo._CM_PER_EV, f) for e, f in photo.rf_levels(nc, z, "uvlib", None, structure))


def malloci_levels(name, z):
    return tuple(photo.malloci_rf_levels(name, z))


def records():
    return ames_suite.xml_index(ames_suite.xml_path("pahdb-theoretical-v4-00"),
                                _paths.get_model_data_dir() / "pahchem_pahdb_index")


def v400_species(formula, z, edges):
    """PAHSpecies of the lowest-UID v4.00 record of ``formula`` (no charge sign), charge z and edge counts ``edges``."""
    hits = [r for r in records() if r["pure_ch"] and r["charge"] == z and re.sub(r"[+-]\d*$", "", r["formula"]) == formula
            and all(r[f"n_{k}"] == v for k, v in edges.items())]
    r = min(hits, key=lambda r: r["uid"])
    return ames_suite.species_from_record(r, f"PAHdb v4.00 UID {r['uid']}")


def k_rf(sp, levels, e_ev, e_max_ev=12.0, de_cm=50.0):
    """Total RF photon rate and RF power [eV s^-1] at e_ev on the modes of ``sp``."""
    lv = [(e * dos.CM_PER_EV, f) for e, f in levels]
    cm = energy_me.CascadeModel(sp.freqs_cm, sp.einstein_a, e_max_ev * dos.CM_PER_EV, de_cm, electronic=lv)
    j = np.rint(np.asarray(e_ev) * dos.CM_PER_EV / de_cm).astype(int)
    k = cm.k_modes[cm.n_ir:]
    return k.sum(axis=0)[j], (cm.freqs_cm[cm.n_ir:] @ k)[j] / dos.CM_PER_EV, cm.k_ir[j] - k.sum(axis=0)[j]


def fmt(levels):
    return "[" + ", ".join(f"({e:.2f}, {f:.3g})" for e, f in levels) + "]"


def part_levels(out):
    print("1. uvlib levels at the anchors, (E_n eV, f):")
    res = {}
    for structure in ("mixed", "compact"):
        for nc in ANCHORS:
            for z in (-1, 0, 1, 2):
                lv = uvlib_levels(nc, z, structure)
                res[f"{structure} C{nc} {z:+d}"] = lv
                if structure == "mixed" or nc in (24, 54):
                    print(f"  {structure:7s} C{nc:<3d} Z={z:+d}: {fmt(lv)}")
    print("  Malloci+07:")
    for name in ("coronene", "circumcoronene"):
        for z in (1, 2):
            lv = malloci_levels(name, z)
            res[f"malloci {name} {z:+d}"] = lv
            print(f"    {name:15s} Z={z:+d}: {fmt(lv)}")
    out["levels"] = {k: [list(x) for x in v] for k, v in res.items()}
    mall = {}
    for name, d in malloci2007.spectra().items():
        for z in (1, 2):
            if z in d["sigma"]:
                mall[f"{name} {z}"] = (d["nc"], z, [list(x) for x in photo.rf_levels_from_cross_section(*d["sigma"][z])])
    out["malloci_all"] = mall


def part_gate(out):
    print("\n2. Gate: total k_RF(E) uvlib / Malloci at 4-10 eV on the PAHdb v4.00 cation modes")
    lib = {m.name: m for m in population.library_v400(records())}
    gate = {}
    for mname, mal in (("C24H12 (18)", "coronene"), ("C54H18 (37)", "circumcoronene")):
        mol = lib[mname]
        for z in (1, 2):
            sp = mol.species[z] if z in mol.species else None
            if sp is None:
                continue
            km, pm, kir = k_rf(sp, malloci_levels(mal, z), E_GATE_EV)
            row = {"E": E_GATE_EV.tolist(), "malloci": km.tolist(), "malloci_power": pm.tolist(), "k_ir": kir.tolist()}
            for structure in ("mixed", "compact"):
                ku, pu, _ = k_rf(sp, uvlib_levels(mol.nc, z, structure), E_GATE_EV)
                row[structure], row[structure + "_power"] = ku.tolist(), pu.tolist()
                r, rp = ku / km, pu / pm
                print(f"  {mname} Z={z:+d} {structure:7s}: k_RF ratio {r.min():.2f}-{r.max():.2f} "
                      f"(4 / 6 / 8 / 10 eV: {r[0]:.2f} / {r[4]:.2f} / {r[8]:.2f} / {r[12]:.2f}); RF power ratio "
                      f"{rp.min():.2f}-{rp.max():.2f}" + ("" if z == 2 else
                                                          f"  -> {'PASS' if (0.5 <= r).all() and (r <= 2).all() else 'FAIL'}"))
            print(f"      Malloci k_RF at 4 / 6 / 8 / 10 eV: {km[0]:.3g} / {km[4]:.3g} / {km[8]:.3g} / {km[12]:.3g} s^-1; "
                  f"k_IR {kir[0]:.3g} / {kir[4]:.3g} / {kir[8]:.3g} / {kir[12]:.3g}")
            gate[f"{mname} {z:+d}"] = row
    out["gate"] = gate


def part_measured(out):
    print("\n4. Measured RF rates: model / measured")
    res = {}
    for formula, (name, pts, ref) in MEASURED.items():
        edges = {"solo": 2, "duo": 0, "quartet": 8} if formula == "C14H10" else {"solo": 4, "duo": 0, "quartet": 8}
        sp = v400_species(formula, 1, edges)
        e = np.array([p[0] for p in pts])
        k_meas = np.array([p[1] for p in pts])
        grid = np.arange(5.0, 11.01, 0.1)
        row = {"E_meas": e.tolist(), "k_meas": k_meas.tolist(), "ref": ref, "grid": grid.tolist(), "source": sp.source}
        nc = sp.nc
        where = "interpolated (C16-C24)" if nc >= 16 else "held at C16 (extrapolated)"
        for tag, lv in (("malloci", malloci_levels(name, 1)), ("uvlib mixed", uvlib_levels(nc, 1, "mixed")),
                        ("uvlib compact", uvlib_levels(nc, 1, "compact"))):
            k_at, _, _ = k_rf(sp, lv, e)
            k_grid, _, _ = k_rf(sp, lv, grid)
            r = k_at / k_meas
            row[tag] = {"levels": [list(x) for x in lv], "k_grid": k_grid.tolist(), "ratio": r.tolist()}
            print(f"  {name}+ ({sp.source}) {tag:13s}{' ' + where if tag.startswith('uvlib') else ''}: levels {fmt(lv)}; "
                  f"model/measured {r.min():.2f}-{r.max():.2f} (median {np.median(r):.2f})")
        res[formula] = row
    out["measured"] = res


def part_effect(out):
    print("\n3. Effect on the population's cascades (Draine shape), and the cost of the levels")
    lib = {m.name: population.extend_ladder(m) for m in population.library_v400(records())}
    params, shape = Params(), ("draine",)
    eff = {}
    cases = [("C24H12 (18)", 1, "coronene"), ("C54H18 (37)", 1, "circumcoronene"), ("C96H24 (108)", 1, None),
             ("C150H30 (155)", 1, None), ("C54H18 (37)", 2, "circumcoronene")]
    for mname, z, mal in cases:
        mol = lib[mname] if mname in lib else next(m for k, m in lib.items() if k.startswith(mname.split()[0] + " "))
        inp = population._basis_inputs(mol, z, shape, 100.0, 21.5 * dos.CM_PER_EV, params)
        field1 = population._unit_field(shape)
        sigma = population.absorption_sigma(mol.nc, z, population.E_PH, inp["uv_cross_section"], 1.0,
                                            inp.get("detach_ea"))
        e_dep = population.deposit_grid(field1, sigma, inp["yield_"])
        h = population.deposit_spectrum(field1, sigma, inp["yield_"], inp["threshold_ev"], False, None, e_dep)
        f, a = inp["freqs"], inp["einstein_a"]
        variants = {"no RF": (), "uvlib mixed": uvlib_levels(mol.nc, z, "mixed"),
                    "uvlib compact": uvlib_levels(mol.nc, z, "compact")}
        if mal:
            variants["Malloci"] = malloci_levels(mal, z)
        row = {}
        for tag, lv in variants.items():
            el = tuple((e * dos.CM_PER_EV, fo) for e, fo in lv)
            t0 = time.time()
            cl = energy_me.CascadeModel(f, a, 45.0 * dos.CM_PER_EV, population.LOSS_DE_CM, electronic=el)
            t_cm = time.time() - t0
            top = cl.energy_cm[-1] + 200.0
            beta = dos.count_tilt(f, top)
            E, counts = dos.beyer_swinehart(f, top, beta=beta)
            pick = np.rint(cl.energy_cm / (E[1] - E[0])).astype(int)
            kh = population._h_loss_rate(f, E, counts, pick, mol.nh, params.h_even, params.h_odd, beta)
            t0 = time.time()
            k_h = [cl.steady_state(e_dep, g * h, {"H": kh}).rates["H"] for g in population.K_H_G0_GRID]
            t_ss = time.time() - t0
            y = cl.photon_yields({"H": kh})["H"]
            jj = [int(round(e * dos.CM_PER_EV / cl.de_cm)) for e in (6, 8, 10, 12)]
            cm = energy_me.CascadeModel(f, a, 21.5 * dos.CM_PER_EV, 100.0, electronic=el)
            x = e_dep * dos.CM_PER_EV / cm.de_cm
            j = np.floor(x).astype(int)
            w = x - j
            start = np.zeros(cm.n)
            hw = h * population._trapezoid_weights(e_dep)
            np.add.at(start, j, (1 - w) * hw)
            np.add.at(start, j + 1, w * hw)
            ir = float(f @ emission.emission_by_energy(cm, start).sum(axis=1))
            row[tag] = {"levels": [list(v) for v in lv], "k_h": list(map(float, k_h)), "y_h": y[jj].tolist(),
                        "ir_share": ir / float(start @ cm.energy_cm), "t_cascade_s": t_cm, "t_steady_s": t_ss}
        base = row["no RF"]
        print(f"  {mname} Z={z:+d}:")
        for tag, r in row.items():
            kr = np.array(r["k_h"]) / np.array(base["k_h"])
            yr = np.array(r["y_h"]) / np.maximum(np.array(base["y_h"]), 1e-300)
            print(f"    {tag:13s} k_H/k_H(no RF) at G0 = 1 / 1e2 / 1e4 / 1e6: "
                  f"{' / '.join(f'{kr[list(population.K_H_G0_GRID).index(g)]:.3g}' for g in (1.0, 1e2, 1e4, 1e6))}; "
                  f"Y_H ratio at 6/8/10/12 eV {' / '.join(f'{v:.2f}' for v in yr)}; IR share {r['ir_share']:.3f}; "
                  f"cascade {r['t_cascade_s']:.2f} s, {len(population.K_H_G0_GRID)} steady states {r['t_steady_s']:.2f} s")
        eff[f"{mname} {z:+d}"] = row
    out["effect"] = {"g0": population.K_H_G0_GRID.tolist(), "cases": eff}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--effect", action="store_true")
    ap.add_argument("--measured", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    out = {}
    part_levels(out)
    part_gate(out)
    if args.measured:
        part_measured(out)
    if args.effect:
        part_effect(out)
    if args.json:
        args.json.write_text(json.dumps(out, indent=0))
        print("wrote", args.json)


if __name__ == "__main__":
    main()
