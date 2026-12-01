"""How many charging-table radii per bin the area-node charge needs (RAMSES process 5's table check, M11).

``charging.AreaNodeCharging`` charges each bin at its area node a* from the tables of the two bracketing radii of
``radii_per_bin`` radii, geometric from edge to edge, blended per unit area at fixed potential (``blend_table``).
This script sets each bin's blended charge against the direct table at random a* inside the bin, for 2, 3 and 5
radii, in the five illustrative phases of the grain-operator study (fields cut at 13.6 eV), an H II cell and a hot
cell, with LG5 (the NGSD=1 default) and the full solve.

Pass, per bin and radius count, by the user's rule of 2026-11-30 (``--rule relative``, the default; CALIMA_GSD_dev
studies/ramses_p5_20261130 DESIGN.md section 10.5):
- |d<Z>| / max(1, |<Z>|) <= 0.05 in the cells below 1e6 K;
- |dGamma| and |dLambda| <= 1 % of max(Gamma, Lambda), the grain's larger energy exchange with the gas, in every
  cell: each rate is judged where it matters, and the hot cell's Gamma against the cooling;
- the explosion rate within 10 % wherever it exceeds 1e-20 s^-1 (both below it count as equal);
- a sample whose direct and blended solves fall on opposite sides of the solve's narrow/wide switch (sigma =
  ``rt_group_charging.SIGMA_DISCRETE``; their ``discrete`` flags differ) is not judged: the step there is the solve's
  (a wide P(Z) takes Gamma and Lambda at its mean), which no table spacing removes. Such samples are counted, and
  their worst errors recorded.
``--rule relative10`` is the user's target of 2026-12-01 ("an error of 1-10 % is fine ... the smallest tables"):
|d<Z>| / max(1, |<Z>|) <= 0.10 below 1e6 K and |dGamma|, |dLambda| <= 10 % of max(Gamma, Lambda), over every sample,
those across the switch included; the explosion rate is reported, not judged.
``--wide gh3`` (default) gives both solves the area-node solve's closure of a wide P(Z), ``gsd.charging.wide_gh3``;
``--wide mean`` the rates at <Z>.
``--rule absolute`` is the pre-registered rule (DESIGN.md section 5): |d<Z>| <= 0.05 charges, |dGamma|/Gamma and
|dLambda|/Lambda <= 1 % in every cell and every sample, the explosion as above. The fewest radii that pass in every
cell, per bin, are printed, with the tables and memory per node that implies for RAMSES (neighbouring bins share their
edge radius).

    python diagnostics/gsd/check_area_node_tables.py OUTDIR [--layouts bench,carbon7,s14] [--radii 2,3,5]
        [--n-random 20] [--workers 1] [--u-grid ramses|default] [--seed 5] [--rule relative|relative10|absolute]
        [--wide gh3|mean]

Writes OUTDIR/area_node_tables.json, .txt and .png. The direct tables are cached as every ``bin_table`` (the
``gsd_charging`` dataset cache); a 1 um bin's random radii take ~1 s each to build.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np

#: name: (G0 [Habing], n_H, T [K], n_e, field top [eV]): the grain-operator study's phases (illustrative), cut at
#: 13.6 eV; an H II cell (a 4e4 K blackbody to the groups' top) and a hot cell
CELLS = {"WNM": (1.7, 0.5, 8000.0, 0.012, 13.6), "CNM": (1.7, 40.0, 80.0, 0.024, 13.6),
         "translucent": (10.0, 300.0, 50.0, 0.14, 13.6), "PDR": (2e4, 5e4, 600.0, 7.0, 13.6),
         "dense": (0.01, 1e4, 15.0, 1e-3, 13.6), "HII": (1e3, 10.0, 8000.0, 10.0, 500.0),
         "hot": (1.7, 1.0, 1e6, 1.2, 13.6)}
#: the pre-registered rule (--rule absolute), over every sample
TOL = dict(dZ=0.05, dGamma=0.01, dLambda=0.01, dexpl=0.10)
#: the user's rule of 2026-11-30 (--rule relative), over the samples on one side of the solve's narrow/wide switch:
#: dZrel = |d<Z>| / max(1, |<Z>|) (not in the hot cell), dGx / dLx = |dGamma| / |dLambda| over max(Gamma, Lambda)
TOL_REL = dict(dZrel=0.05, dGx=0.01, dLx=0.01, dexplx=0.10)
#: the user's target of 2026-12-01 (--rule relative10), over every sample
TOL_10 = dict(dZ10=0.10, dG10=0.10, dL10=0.10)
#: the worst errors of the samples across the switch (recorded, not judged), and their count
CROSS = ("dGcross", "dZcross", "n_cross")
HOT = ("hot",)
K_EXPLODE_MIN = 1e-20
MIB = 2.0 ** 20


def photons(L0, L1, G0, top, T_bb=3e4):
    """A blackbody at T_bb normalised to G0 Habing in 6-13.6 eV, zero above ``top`` [eV]."""
    from pycalima.gsd.charging import PhotonGroups

    ev, kb = 1.602176634e-12, 8.617333262e-5
    E = np.geomspace(0.1, 500.0, 6000)
    uE = E ** 3 / np.expm1(E / (kb * T_bb))
    b = (E >= 6) & (E <= 13.6)
    uE *= G0 * 5.33e-14 / np.trapezoid(uE[b], E[b])
    uE[E > top] = 0.0
    return PhotonGroups.from_photon_density(E, uE / (E * ev), np.asarray(L0, float), np.asarray(L1, float))


def layouts(which):
    """name -> list of chains (label, charging material, radius edges [cm], rho)."""
    from pycalima.gsd.carbon import CarbonLayout

    out = {}
    if "bench" in which:
        out["bench"] = [("graphite", "graphite", np.array([4e-7, 3e-6, 1e-4]), 2.2),
                        ("silicate", "silicate", np.array([1e-7, 2e-6, 1e-4]), 3.3)]
    if "carbon7" in which:
        lay = CarbonLayout()
        g = lay.grid()
        e = g.a_edges[4:]                                   # the 7 grain bins above N_C 400
        out["carbon7"] = [("graphite", "graphite", e, 1.6), ("silicate", "silicate", e, 3.3)]
    if "s14" in which:
        sys.path.insert(0, os.path.expanduser("~/Documents/CALIMA_GSD_dev/studies/grid_optimisation_20261127/scripts"))
        sys.path.insert(0, os.environ.get("P5_GRIDS", ""))
        from grids import stretched

        e = stretched(14, 0.48, 0.55, k_nano=5)
        out["s14"] = [("graphite", "graphite", e, 1.6), ("silicate", "silicate", e, 3.3)]
    return out


def _explosion(gt, res, a, env):
    from pycalima.gsd.charging import ChargeState

    st = ChargeState(SimpleNamespace(a=np.array([a]), tables=[gt], lattice=env["lattice"]), [res], env)
    return float(st.explosion_rate(S_max=1e10)[0])


def check_bin(task):
    """One bin: errors of the blended charge against the direct table, per radius count, cell and closure."""
    from pycalima.gsd.charging import bin_table, blend_table
    from pycalima.models.dust_charge import rt_group_charging as rg

    from pycalima.gsd.charging import wide_gh3

    material, a_lo, a_hi, radii_counts, n_random, seed, u_grid, L0, L1, wide = task
    closure = wide_gh3 if wide == "gh3" else (lambda gt, r: r)
    rng = np.random.default_rng(seed)
    a_rand = np.exp(rng.uniform(math.log(a_lo), math.log(a_hi), n_random))
    nodes = {r: np.geomspace(a_lo, a_hi, r) for r in radii_counts}
    tabs = {r: [bin_table(material, float(x), L0, L1, True, u_grid) for x in nodes[r]] for r in radii_counts}
    worst = {r: {c: {k: 0.0 for k in (*TOL, *TOL_REL, *TOL_10, *CROSS)} for c in CELLS} for r in radii_counts}
    for a in a_rand:
        direct = bin_table(material, float(a), L0, L1, True, u_grid)
        for cname, (G0, n_H, T, n_e, top) in CELLS.items():
            ph = photons(L0, L1, G0, top)
            ions = [(n_e, 1.0, 1.67262192e-24)]
            env = dict(T=T, n_e=n_e, ions=ions, G0_bg=0.0, N=np.array(ph.N, float), c_red=2.99792458e10)
            for lattice in (True, False):
                env["lattice"] = lattice
                gd = rg.GroupChargingTable(direct, egy=ph.egy)
                rd = closure(gd, gd.solve(ph.N, 2.99792458e10, T, n_e, ions, recomb=None, lattice=lattice))
                kd = _explosion(gd, rd, a, env)
                for r in radii_counts:
                    x = nodes[r]
                    j = int(np.clip(np.searchsorted(x, a, side="right") - 1, 0, x.size - 2))
                    gb = rg.GroupChargingTable(blend_table(tabs[r][j], tabs[r][j + 1], a), egy=ph.egy)
                    rb = closure(gb, gb.solve(ph.N, 2.99792458e10, T, n_e, ions, recomb=None, lattice=lattice))
                    kb = _explosion(gb, rb, a, env)
                    w = worst[r][cname]
                    dz = abs(rb["Zmean"] - rd["Zmean"])
                    w["dZ"] = max(w["dZ"], dz)
                    if rd["Gamma"] > 0:
                        w["dGamma"] = max(w["dGamma"], abs(rb["Gamma"] / rd["Gamma"] - 1.0))
                    lam_d, lam_b = rd["Lambda"] + rd["Lambda_auto"], rb["Lambda"] + rb["Lambda_auto"]
                    if lam_d > 0:
                        w["dLambda"] = max(w["dLambda"], abs(lam_b / lam_d - 1.0))
                    dk = abs(kb - kd) / max(kd, kb) if max(kd, kb) > K_EXPLODE_MIN else 0.0
                    w["dexpl"] = max(w["dexpl"], dk)
                    scale = max(abs(rd["Gamma"]), abs(lam_d))
                    dg = abs(rb["Gamma"] - rd["Gamma"]) / scale if scale > 0 else 0.0
                    if cname not in HOT:
                        w["dZ10"] = max(w["dZ10"], dz / max(1.0, abs(rd["Zmean"])))
                    w["dG10"] = max(w["dG10"], dg)
                    if scale > 0:
                        w["dL10"] = max(w["dL10"], abs(lam_b - lam_d) / scale)
                    if bool(rb["discrete"]) != bool(rd["discrete"]):
                        w["n_cross"] += 1
                        w["dGcross"] = max(w["dGcross"], dg)
                        w["dZcross"] = max(w["dZcross"], dz / max(1.0, abs(rd["Zmean"])))
                        continue
                    if cname not in HOT:
                        w["dZrel"] = max(w["dZrel"], dz / max(1.0, abs(rd["Zmean"])))
                    w["dGx"] = max(w["dGx"], dg)
                    if scale > 0:
                        w["dLx"] = max(w["dLx"], abs(lam_b - lam_d) / scale)
                    w["dexplx"] = max(w["dexplx"], dk)
    return dict(material=material, a_lo=a_lo, a_hi=a_hi, worst=worst)


def table_mib(u_grid, n_g=8, n_ts=31, n_th=61):
    """(node-shared, per rank) MiB of one radius table in RAMSES: K, H on (U, T_s, groups) and the four hot-gas tables
    on (U, T) shared; the collapsed K_gT, H_gT and their secants per rank."""
    n_u = u_grid["n"]
    return (2 * n_u * n_ts * n_g + 4 * n_u * n_th) * 8 / MIB, 4 * n_g * n_u * 8 / MIB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layouts", default="bench,carbon7,s14")
    ap.add_argument("--radii", default="2,3,5")
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--u-grid", choices=("ramses", "default"), default="ramses")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--rule", choices=("relative", "relative10", "absolute"), default="relative")
    ap.add_argument("--wide", choices=("gh3", "mean"), default="gh3")
    a = ap.parse_args()
    from pycalima.gsd.charging import RAMSES_U_GRID, U_GRID
    from pycalima.models.dust_charge import rt_group_charging as rg

    os.makedirs(a.out, exist_ok=True)
    u_grid = RAMSES_U_GRID if a.u_grid == "ramses" else U_GRID
    radii = tuple(int(x) for x in a.radii.split(","))
    L0, L1 = rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1
    lays = layouts(a.layouts.split(","))
    tasks, keys = [], []
    for lname, chains in lays.items():
        for k, (label, mat, e, rho) in enumerate(chains):
            for i in range(e.size - 1):
                tasks.append((mat, float(e[i]), float(e[i + 1]), radii, a.n_random, a.seed + 1000 * k + i, u_grid,
                              L0, L1, a.wide))
                keys.append((lname, label, i))
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(a.workers) as ex:
            results = list(ex.map(check_bin, tasks))
    else:
        results = [check_bin(t) for t in tasks]
    shared, per_rank = table_mib(u_grid)
    rules = {"relative": TOL_REL, "relative10": TOL_10, "absolute": TOL}
    tol = rules[a.rule]
    report = {"rule": a.rule, "wide": a.wide, "tolerance": tol, "tolerance_absolute": TOL, "tolerance_relative": TOL_REL,
              "tolerance_relative10": TOL_10,
              "u_grid": u_grid, "radii": radii, "n_random": a.n_random, "cells": CELLS,
              "table_mib_shared": shared, "table_mib_rank": per_rank, "layouts": {}}
    lines = [f"area-node table check: u_grid {u_grid}, radii {radii}, {a.n_random} random a* per bin, LG5 and full, "
             f"wide closure {a.wide}",
             f"rule {a.rule}, tolerance {tol}; one radius table {shared:.2f} MiB node-shared + {per_rank:.3f} MiB per "
             f"rank", ""]
    for lname in lays:
        rows = [(k, r) for k, r in zip(keys, results) if k[0] == lname]
        report["layouts"][lname] = []
        n_tab = 0
        for (_, label, i), res in rows:
            need = {}
            for rule, t in rules.items():
                need[rule] = next((r for r in radii if all(res["worst"][r][c][q] <= t[q] for c in CELLS for q in t)),
                                  None)
            worst_r = {r: {q: max(res["worst"][r][c][q] for c in CELLS) for q in (*TOL, *TOL_REL, *TOL_10, *CROSS)}
                       for r in radii}
            report["layouts"][lname].append(dict(chain=label, bin=i, a_lo=res["a_lo"], a_hi=res["a_hi"],
                                                 radii_needed=need[a.rule], radii_needed_by_rule=need,
                                                 worst=worst_r, worst_cells=res["worst"]))
            if a.rule == "relative10":
                per_r = [f"r={r}: dZ {w['dZ10']:.2e} dG {w['dG10']:.2e} dL {w['dL10']:.2e} (dk {w['dexplx']:.2e})"
                         for r, w in worst_r.items()]
            elif a.rule == "relative":
                per_r = [f"r={r}: dZrel {w['dZrel']:.2e} dGx {w['dGx']:.2e} dLx {w['dLx']:.2e} dk {w['dexplx']:.2e}"
                         f" cross {int(w['n_cross'])} (dG {w['dGcross']:.2e})" for r, w in worst_r.items()]
            else:
                per_r = [f"r={r}: dZ {w['dZ']:.2e} dG {w['dGamma']:.2e} dL {w['dLambda']:.2e} dk {w['dexpl']:.2e}"
                         for r, w in worst_r.items()]
            lines.append(f"{lname:8s} {label:9s} bin {i:2d} {res['a_lo']*1e7:8.3f}-{res['a_hi']*1e7:8.2f} nm: "
                         f"needs r = {need[a.rule]} (absolute rule: {need['absolute']}); " + "; ".join(per_r))
        for label in {row[0][1] for row in rows}:
            need = [x["radii_needed"] for x in report["layouts"][lname] if x["chain"] == label]
            rr = [n if n is not None else max(radii) for n in need]
            n_tab += sum(n - 1 for n in rr) + 1
        n5 = sum(sum(max(radii) - 1 for x in report["layouts"][lname] if x["chain"] == lab) + 1
                 for lab in {row[0][1] for row in rows})
        n_open = sum(x["radii_needed"] is None for x in report["layouts"][lname])
        report["layouts"][lname + "_tables"] = dict(needed=n_tab, at_r_max=n5, mib_node=n_tab * shared,
                                                    mib_node_r_max=n5 * shared, mib_rank=n_tab * per_rank,
                                                    bins_beyond_r_max=n_open)
        if n_open:
            lines.append(f"{lname}: {n_open} bins need more than r = {max(radii)} (counted at r = {max(radii)})")
        lines.append(f"{lname}: {n_tab} radius tables at the radii needed ({n_tab * shared:.1f} MiB per node, "
                     f"{n_tab * per_rank:.2f} MiB per rank); at r = {max(radii)}: {n5} ({n5 * shared:.1f} MiB)")
        lines.append("")
    open(os.path.join(a.out, "area_node_tables.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(report, open(os.path.join(a.out, "area_node_tables.json"), "w"), indent=1, default=float)
    print("\n".join(lines))
    figure(report, os.path.join(a.out, "area_node_tables.png"), a.rule)


def figure(report, path, rule="relative"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pycalima.plotting_style import use_calima_style

    use_calima_style()
    radii = report["radii"]
    lays = [k for k in report["layouts"] if not k.endswith("_tables")]
    fig, axes = plt.subplots(len(lays), 2, figsize=(10, 2.8 * len(lays)), squeeze=False)
    if rule == "relative10":
        panels = (("dZ10", r"$\max|\Delta\langle Z\rangle|/\max(1,|\langle Z\rangle|)$"),
                  ("dG10", r"$\max|\Delta\Gamma|/\max(\Gamma,\Lambda)$"))
    elif rule == "relative":
        panels = (("dZrel", r"$\max|\Delta\langle Z\rangle|/\max(1,|\langle Z\rangle|)$"),
                  ("dGx", r"$\max|\Delta\Gamma|/\max(\Gamma,\Lambda)$"))
    else:
        panels = (("dZ", r"$\max|\Delta\langle Z\rangle|$"), ("dGamma", r"$\max|\Delta\Gamma|/\Gamma$"))
    for row, lname in zip(axes, lays):
        for ax, (q, lab) in zip(row, panels):
            for r, mk in zip(radii, ("o", "s", "^", "v", "D", "P")):
                for chain, ls in (("graphite", "-"), ("silicate", "--")):
                    xs = [math.sqrt(x["a_lo"] * x["a_hi"]) * 1e7 for x in report["layouts"][lname] if x["chain"] == chain]
                    ys = [max(x["worst"][r][q], 1e-12) for x in report["layouts"][lname] if x["chain"] == chain]
                    ax.plot(xs, ys, ls, marker=mk, ms=4, label=f"{chain}, $r = {r}$")
            ax.axhline(report["tolerance"][q], color="k", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(r"bin centre $a$ [nm]", fontsize=14)
            ax.set_ylabel(lab, fontsize=14)
            ax.set_title(lname, fontsize=12)
            ax.minorticks_on()
            ax.tick_params(which="both", axis="both", direction="in", bottom=True, left=True, top=True, right=True)
            ax.tick_params(which="major", length=5)
            ax.tick_params(which="minor", length=2.6)
    axes[0][0].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    main()
