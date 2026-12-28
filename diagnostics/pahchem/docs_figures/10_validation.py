#!/usr/bin/env python3
"""Figures and gate table of the validation page, into docs/_static/pah_photophysics/10-validation/.

1. gate_summary.png: every ratio gate as log10(model/target), with the tolerance interval it was asserted against,
   by kind (laboratory, reproductions, default model).
2. default_gates.png: the default-model comparisons: (a) <Z> against Weingartner & Draine 2001, (b) the dehydrogenation
   of C54H18 at Montillaud+13's Fig. 10 cell, (c) the H-loss rate against Andrews+16's network rate, (d) the neutral
   ionisation-yield shape against Hrodmarsson+25.

Nothing here runs a gate: both figures read ``gates.csv`` in the output directory, a committed copy of the gate log
(columns id, paper, quantity, tolerance, kind, status, measured). To refresh that copy from the suite's gate tables
(built by ``diagnostics/pahchem/build_gate_table.py``; a later file's row replaces an earlier one of the same id):

    python diagnostics/pahchem/docs_figures/10_validation.py --rebuild gates_A.csv [gates_B.csv ...]

Run:  MPLBACKEND=Agg PYTHONPATH=src python diagnostics/pahchem/docs_figures/10_validation.py [--outdir DIR]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

OUTDIR = Path(__file__).resolve().parents[3] / "docs/_static/pah_photophysics/10-validation"
KEEP = ["id", "paper", "quantity", "tolerance", "kind", "status", "measured"]
BLUE, RED, GREY = "#1f4e79", "#c0392b", "#7f7f7f"


def style():
    import matplotlib
    matplotlib.use("Agg")
    from pycalima.plotting_style import use_calima_style

    use_calima_style()


def ticks(ax):
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", bottom=True, top=True, left=True, right=True)
    ax.tick_params(which="major", length=5)


def rebuild(paths, outdir):
    rows = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            rows[r["id"]] = {k: r[k] for k in KEEP}
    with open(outdir / "gates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=KEEP)
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: r["id"]))
    print(f"{len(rows)} gates -> {outdir / 'gates.csv'}")


def load(outdir):
    out = {}
    for r in csv.DictReader(open(outdir / "gates.csv")):
        r["value"] = json.loads(r["measured"])
        out[r["id"]] = r
    return out


def dex_points(g):
    """(group, row label, [(dex, lo, hi, status)]): every ratio gate as log10(model/target) and its tolerance interval."""
    L = np.log10
    rows = []

    def add(group, label, pts):
        if pts:
            rows.append((group, label, pts))

    west = [(g[k]["value"]["max_dex"], -0.05, 0.05, g[k]["status"]) for k in sorted(g) if k.startswith("west2018")]
    add("Laboratory", r"West+18 RRKM, max over R1-R25 (7)", west)
    g1 = []
    for k in sorted(g):
        if not k.startswith("G1_"):
            continue
        v = g[k]["value"]
        for m in v["measured"]:
            lo = L(max(v["band"][0] / m, 1e-3))
            g1.append((L(v["model"] / m), lo, L(v["band"][1] / m), g[k]["status"]))
    add("Default model", r"G1 cation capture, 300 K (8 PAHs)", g1)
    al = [(x, -0.15, 0.15, g[k]["status"]) for k in sorted(g) if k.startswith("allain96") for x in g[k]["value"].values()]
    add("Reproductions", r"Allain+96 Table 4 (H, H$_2$, C$_2$H$_2$)", al)
    an = []
    for k in sorted(g):
        if k.startswith("andrews16_tableB"):
            t = 0.6 if "C96" in k else 0.5
            an += [(x, -t, t, g[k]["status"]) for x in g[k]["value"].values()]
    add("Reproductions", r"Andrews+16 Table B (H, H$_2$)", an)
    add("Reproductions", r"Le Page+01 Fig. 9, max over $E$",
        [(g["lepage01_fig9_coronene_k"]["value"]["max_dex"], -0.25, 0.25, g["lepage01_fig9_coronene_k"]["status"])])
    add("Reproductions", r"Maragkoudakis+20 Fig. 2, medians",
        [(x, -0.003, 0.003, g["maragkoudakis2020_fig2"]["status"]) for x in g["maragkoudakis2020_fig2"]["value"].values()])
    mi = []
    for k in sorted(g):
        if k.startswith("micelotta2011"):
            v = g[k]["value"]
            ours = v.get("ours_yr", v.get("ours"))
            theirs = v.get("theirs_yr", v.get("theirs"))
            tol = 0.06 if "lifetime" in k else (0.10 if "f0p5" in k else 0.15)
            mi.append((L(ours / theirs), L(1 - tol), L(1 + tol), g[k]["status"]))
    add("Reproductions", r"Micelotta+11 lifetimes, crossovers", mi)
    add("Reproductions", r"Demyk+26 6.9/3.3",
        [(L(g[k]["value"]["ours"] / g[k]["value"]["theirs"]), L(0.8), L(1.2), g[k]["status"])
         for k in sorted(g) if k.startswith("demyk2026")])
    g4 = [(g[k]["value"]["dex"], -1.0, 1.0, g[k]["status"]) for k in sorted(g) if k.startswith("G4_")]
    add("Default model", r"G4 H loss vs Andrews network (6 cells)", g4)
    add("Default model", r"G5 11.2/3.3 at 8 eV, median",
        [(g[k]["value"]["median_dex"], -0.3, 0.3, g[k]["status"]) for k in g if k.startswith("G5_")])
    tiy = []
    for k in sorted(g, key=lambda s: float(s.rsplit("_", 1)[1][:-2]) if s.startswith("hrodmarsson2025_tiy") else 0):
        if k.startswith("hrodmarsson2025_tiy"):
            v = g[k]["value"]
            tol = 0.25 if k.endswith(("9eV", "10eV")) else 0.15
            tiy.append((L(v["model"] / v["data"]), L(1 - tol), L(1 + tol), g[k]["status"]))
    add("Default model", r"Hrodmarsson+25 ion-yield shape, 9-15 eV (6)", tiy)
    return rows


def fig_summary(g, outdir):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = dex_points(g)
    order = {"Laboratory": 0, "Reproductions": 1, "Default model": 2}
    rows.sort(key=lambda r: order[r[0]])
    fig, ax = plt.subplots(figsize=(8.0, 6.4))
    y, ys, labels, seps = 0, [], [], []
    last = None
    rng = np.random.default_rng(1)
    for grp, label, pts in rows:
        if last is not None and grp != last:
            seps.append(y - 0.5)
            y += 1
        last = grp
        n = len(pts)
        for i, (d, lo, hi, st) in enumerate(pts):
            yy = y + (i - (n - 1) / 2) * 0.07
            ax.plot([max(lo, -1.6), min(hi, 1.6)], [yy, yy], color=GREY, lw=1.6, alpha=0.5, solid_capstyle="butt", zorder=1)
            bad = st != "pass"
            ax.plot(d, yy, "x" if bad else "o", color=RED if bad else BLUE, ms=7 if bad else 5, mew=1.8 if bad else 0, zorder=3)
        ys.append(y)
        labels.append(label)
        y += 1
    ax.axvline(0, color="k", lw=0.8)
    for s in seps:
        ax.axhline(s, color="k", lw=0.5, ls=":")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-1.6, 1.0)
    ax.set_xlabel(r"$\log_{10}$(model / target)")
    ticks(ax)
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="", label="pass"),
                       Line2D([], [], marker="x", color=RED, ls="", mew=1.8, ms=7, label="strict xfail"),
                       Line2D([], [], color=GREY, lw=1.6, alpha=0.5, label="asserted tolerance")],
              loc="lower left", fontsize=8, frameon=True, framealpha=0.9)
    start = {}
    for grp, yy in zip([r[0] for r in rows], ys):
        start.setdefault(grp, yy)
    for grp, yy in start.items():
        ax.text(0.99, yy - 0.42, grp, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8,
                style="italic", color="k")
    fig.tight_layout()
    fig.savefig(outdir / "gate_summary.png", dpi=160)
    plt.close(fig)


def fig_default(g, outdir):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.4))
    a, b, c, d = axes.ravel()
    # (a) <Z>
    for name, col, mk, dx in (("C24H12", BLUE, "o", -0.04), ("C54H18", RED, "s", 0.04)):
        ks = sorted((k for k in g if k.startswith(f"G2_{name}")), key=lambda k: float(k.split("psi")[1]))
        psi = [np.log10(float(k.split("psi")[1])) + dx for k in ks]
        z = [g[k]["value"]["pahchem"] for k in ks]
        w = [g[k]["value"]["wd01"] for k in ks]
        a.errorbar(psi, w, yerr=0.5, fmt="none", ecolor=col, alpha=0.5, capsize=3, lw=1)
        a.plot(psi, w, mk, mfc="none", color=col, ms=8, label=rf"WD01, C$_{{{name[1:3]}}}$H$_{{{name[4:]}}}$ ($\pm 0.5$)")
        a.plot(psi, z, mk, color=col, ms=6, label=rf"CALIMA, C$_{{{name[1:3]}}}$H$_{{{name[4:]}}}$")
    a.set_xlabel(r"$\log_{10}\psi$ ($\psi = G_0\sqrt{T}/n_e$)")
    a.set_ylabel(r"$\langle Z\rangle$")
    a.legend(fontsize=7, frameon=False, loc="upper left")
    a.set_title("(a) G2: mean charge", fontsize=9)
    # (b) G3
    v = g["G3_C54H18_fig10_offset"]["value"]
    lg = np.array([float(k) for k in v["f_nh0"]])
    f = np.array(list(v["f_nh0"].values()))
    b.plot(lg, f, color=BLUE, lw=1.8, label=r"CALIMA default C$_{54}$H$_{18}$")
    b.axhline(0.5, color=GREY, lw=0.8, ls=":")
    g0m = np.log10(44.4561)
    b.axvline(g0m, color=RED, lw=1.5, label=r"Montillaud+13: half bare at $G_0 = 44$")
    b.axvline(g0m + v["offset_dex"], color=BLUE, lw=1.0, ls="--")
    b.annotate("", xy=(g0m + v["offset_dex"], 0.12), xytext=(g0m, 0.12), arrowprops=dict(arrowstyle="->", color="k"))
    b.text(g0m + v["offset_dex"] / 2, 0.16, rf"+{v['offset_dex']:.2f} dex", ha="center", fontsize=8)
    b.set_xlabel(r"$\log_{10} G_0$")
    b.set_ylabel(r"$f(N_{\rm H}=0)$")
    b.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.1, 0.95))
    b.set_title("(b) G3: bare fraction, Fig. 10 cell", fontsize=9)
    # (c) G4
    for name, col, mk in (("C24H12", BLUE, "o"), ("C54H18", RED, "s")):
        ks = sorted((k for k in g if k.startswith(f"G4_{name}")), key=lambda k: float(k.split("_G0")[1]))
        g0 = [float(k.split("_G0")[1]) for k in ks]
        lab = rf"C$_{{{name[1:3]}}}$H$_{{{name[4:]}}}$"
        c.loglog(g0, [g[k]["value"]["ours"] for k in ks], mk + "-", color=col, ms=6, label=f"CALIMA {lab}")
        c.loglog(g0, [g[k]["value"]["andrews_network"] for k in ks], mk + "--", mfc="none", color=col, ms=7,
                 label=f"Andrews+16 network {lab}")
    c.set_xlabel(r"$G_0$ (Habing)")
    c.set_ylabel(r"$k_{\rm H}$ (s$^{-1}$)")
    c.legend(fontsize=7, frameon=False, loc="lower right")
    c.set_title("(c) G4: H-loss rate", fontsize=9)
    # (d) ionisation yield shape
    ks = sorted((k for k in g if k.startswith("hrodmarsson2025_tiy")), key=lambda k: float(k.rsplit("_", 1)[1][:-2]))
    hv = [float(k.rsplit("_", 1)[1][:-2]) for k in ks]
    mod = [g[k]["value"]["model"] for k in ks]
    dat = np.array([g[k]["value"]["data"] for k in ks])
    rg = np.array([g[k]["value"]["data_range"] for k in ks])
    d.errorbar(hv, dat, yerr=[dat - rg[:, 0], rg[:, 1] - dat], fmt="o", color=RED, capsize=3, ms=5,
               label="Hrodmarsson+25 (range of 8 PAHs)")
    d.plot(hv, mod, "s-", color=BLUE, ms=5, label="CALIMA default")
    d.set_yscale("log")
    d.set_xlabel(r"photon energy (eV)")
    d.set_ylabel(r"$\sigma_{\rm ion}(h\nu)/\sigma_{\rm ion}(17\,{\rm eV})$")
    d.legend(fontsize=7, frameon=False, loc="lower right")
    d.set_title("(d) ionisation-yield shape", fontsize=9)
    for ax in axes.ravel():
        ticks(ax)
    fig.tight_layout()
    fig.savefig(outdir / "default_gates.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    ap.add_argument("--rebuild", type=Path, nargs="+", help="gate tables (gates_<sha>.csv) to copy into gates.csv")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    if a.rebuild:
        rebuild(a.rebuild, a.outdir)
    style()
    g = load(a.outdir)
    fig_summary(g, a.outdir)
    fig_default(g, a.outdir)


if __name__ == "__main__":
    main()
