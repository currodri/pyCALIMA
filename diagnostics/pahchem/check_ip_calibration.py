#!/usr/bin/env python3
"""The calibration of PAHdb v4.00's ionisation thresholds against measured values (clean-up topic 3, B0; gate G-IP).

v4.00's thresholds are adiabatic B3LYP/6-31G* (``population.library_v400``). Measured:

- IP1 and EA: the Cagliari compilation's measured values (external_data/cagliari_pah_database.csv; NIST);
- AE2+ (cation -> dication appearance energies, direct): Zhen+16 Table 1 (anthracene, pyrene, tetracene, perylene,
  benzo[ghi]perylene, coronene; the two dibenzopyrenes, reported per isomer) and Wenzel+20 Table 1 (benzobisanthene
  C30H14 = Cagliari's dibenzo[bc,ef]coronene, ovalene C32H14, DBPP C36H18, dicoronylene C48H20);
- AE3+ (dication -> trication): Wenzel+20 14.1, 13.9, 13.9 eV (C30H14, C32H14, C36H18), Zhen+16 14.75 eV (the
  dibenzopyrenes, C24H14).

Not the Cagliari "IP2_exp" (Tobita+94, Schroeder+01): those are neutral -> dication double-ionisation onsets, whose
difference from IP1 is an upper limit on the cation's step (Tobita+94 eq. 5, p. 1064: the dication's Franck-Condon
energy, and the slow Wannier rise of direct double ionisation at threshold, p. 1064-1065; coronene 18.7 - 7.20 =
11.5 eV against Zhen's AE2+ 10.95).

Isomers: "unique" (one v4.00 isomer of the formula), else the isomer whose DFT IP1 is nearest Malloci's adiabatic IP1
plus the median v4.00 - Malloci offset of the unique matches ("nearest", as calibrate_charge_inputs.py), or every
isomer (C24H14, C36H18: not in the Cagliari table; reported per isomer, not in the medians).

Model thresholds per option (decision D1 of the topic):
- a: {EA 0.37, IP1 0.60, IP2 0.64, IP3 0.64}, the ladder extended with the calibrated step (``"measured_v1"``);
- b: IP2 +0.33, the rest as a;
- c: {0.37, 0.60, 0.33, 0.64}, the ladder extended on the DFT step, then s(min(z, 2)) (``"measured"`` since topic 3);
- code: the library under ``Params()``, as ``Population`` builds it (``calibrate_thresholds``, ``extend_ladder``).

Gate G-IP (the topic's PLAN): (1) |median(AE2+ - IP2)| <= 0.10 eV over the 9 AE2+ molecules; (2) coronene and ovalene
IP2 <= AE2+ + 0.10 eV; (3) ovalene (UID 4) IP3 within [-0.4, +0.1] eV of 13.9; (4) IP1 and EA medians unchanged
(+-0.01 eV) from option a; (5) every ladder rises, valence threshold >= EA, C 1s e_a2 > 0; (6) the extension step equals
step_DFT for both kinds of molecule (|d| <= 1e-12).

    python diagnostics/pahchem/check_ip_calibration.py [--cache-dir DIR] [--fig-dir DIR]
"""
import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from pycalima import _paths
from pycalima._paths import get_external_data_path
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Params

AE2 = {"Anthracene": 11.7, "Pyrene": 11.7, "Tetracene": 10.9, "Perylene": 10.75, "Benzo[g,h,i]perylene": 10.85,
       "Coronene": 10.95, "Dibenzo[bc,ef]coronene": 10.2, "Ovalene": 10.0, "Dicoronylene": 9.1}
#: per isomer, formulas outside the Cagliari table: (formula, AE2+, AE3+, source)
PER_ISOMER = {"C24H14 (dibenzopyrenes)": ("C24H14", 10.65, 14.75, "Zhen+16"), "C36H18 (DBPP)": ("C36H18", 10.0, 13.9, "Wenzel+20")}
AE3 = {"Dibenzo[bc,ef]coronene": 14.1, "Ovalene": 13.9}
#: LADDER_STEP_FIT on post-QC DFT even-N_H0 steps (topic 3, option c), and the fit before it (option a, "measured_v1")
FIT_DFT, FIT_V1 = (0.5785, 16.0541), (0.4640, 16.9086)
OPTIONS = {"a": ({-1: 0.37, 0: 0.60, 1: 0.64, 2: 0.64}, "calibrated"), "b": ({-1: 0.37, 0: 0.60, 1: 0.33, 2: 0.64}, "calibrated"),
           "c": ({-1: 0.37, 0: 0.60, 1: 0.33, 2: 0.64}, "dft")}


def dft(m, z):
    return float(m.ionisation_ev[z]) - m.threshold_offsets.get(z, 0.0)


def option_ladder(m, opt):
    """{z: threshold} of the raw (uncalibrated) v4.00 molecule ``m`` up to z = 2 under option a/b/c."""
    s, rule = OPTIONS[opt]
    th = {z: v + s.get(z, 0.0) for z, v in m.ionisation_ev.items()}
    top = max(m.charges)
    fit = FIT_DFT if rule == "dft" else FIT_V1
    f = fit[0] + fit[1] / np.sqrt(m.nc)
    if rule == "dft":
        own = m.ionisation_ev[1] - m.ionisation_ev[0] if 1 in m.ionisation_ev else None
        step = own if own is not None and abs(own / f - 1.0) <= P.LADDER_STEP_TOL else f
        base = m.ionisation_ev[top - 1]
        for z in range(top, 3):
            base = base + step
            th[z] = base + s[min(z, 2)]
    else:
        own = th[1] - th[0] if 1 in th else None
        step = own if own is not None and abs(own / f - 1.0) <= P.LADDER_STEP_TOL else f
        for z in range(top, 3):
            th[z] = th[z - 1] + step
    return th


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache-dir", default=str(_paths.get_model_data_dir() / "pahchem_pahdb_index"))
    ap.add_argument("--fig-dir", default=None)
    args = ap.parse_args()
    lib = P.library_v400(min_nc=9, cache_dir=args.cache_dir)
    code = {m.name: m for m in (P.extend_ladder(x) for x in P.calibrate_thresholds(lib, Params()))}
    by_formula = defaultdict(list)
    for m in lib:
        by_formula[m.name.split()[0]].append(m)
    cag = pd.read_csv(get_external_data_path("cagliari_pah_database.csv")).set_index("name")
    uniq = [(n, by_formula[r.formula][0]) for n, r in cag.iterrows() if len(by_formula.get(r.formula, [])) == 1]
    off = float(np.median([m.ionisation_ev[0] - cag.loc[n, "IP1_adiab_eV"] for n, m in uniq]))
    print(f"v4.00 - Malloci adiabatic IP1, unique matches: median {off:+.3f} eV (n = {len(uniq)})")

    def match(name):
        r = cag.loc[name]
        c = by_formula[r.formula]
        if len(c) == 1:
            return c[0], "unique"
        return min(c, key=lambda m: abs(m.ionisation_ev[0] - off - r.IP1_adiab_eV)), "nearest"

    cols = ("DFT", "a", "b", "c", "code")
    print("\nAE2+ (measured) - model IP(+1 -> +2) [eV]")
    print(f"{'molecule':24s} {'v4.00':14s} {'match':8s} {'AE2+':>6s} " + " ".join(f"{c:>6s}" for c in cols))
    res2 = defaultdict(list)
    rows2 = []
    for name, ae in AE2.items():
        m, how = match(name)
        th = {"DFT": m.ionisation_ev[1], **{o: option_ladder(m, o)[1] for o in "abc"}, "code": code[m.name].ionisation_ev[1]}
        for c in cols:
            res2[c].append(ae - th[c])
        rows2.append((name, m, how, ae, th))
        print(f"{name:24s} {m.name:14s} {how:8s} {ae:6.2f} " + " ".join(f"{ae - th[c]:+6.2f}" for c in cols))
    print(f"{'median':24s} {'':14s} {'':8s} {'':6s} " + " ".join(f"{np.median(res2[c]):+6.2f}" for c in cols))
    print(f"{'mean':24s} {'':14s} {'':8s} {'':6s} " + " ".join(f"{np.mean(res2[c]):+6.2f}" for c in cols))
    print("\nAE3+ (measured) - model IP(+2 -> +3) [eV]; model IP2 and IP3 of the code")
    rows3 = []
    for name, ae3 in AE3.items():
        m, how = match(name)
        th = {"DFT_ext": m.ionisation_ev[1] + (m.ionisation_ev[1] - m.ionisation_ev[0]),
              **{o: option_ladder(m, o)[2] for o in "abc"}, "code": code[m.name].ionisation_ev[2]}
        rows3.append((name, m, ae3, th))
        print(f"  {name:24s} {m.name:14s} {how:8s} AE3+ {ae3:5.2f}: " + "  ".join(f"{k} {ae3 - v:+.2f}" for k, v in th.items())
              + f"   code IP2 {code[m.name].ionisation_ev[1]:.3f}, IP3 {code[m.name].ionisation_ev[2]:.3f}")
    for label, (formula, ae2, ae3, src) in PER_ISOMER.items():
        print(f"  {label} ({src}; AE2+ {ae2}, AE3+ {ae3}), per isomer:")
        for m in by_formula[formula]:
            th2 = {o: option_ladder(m, o) for o in "abc"}
            print(f"    {m.name:14s} AE2+ - IP2: " + "  ".join(f"{o} {ae2 - th2[o][1]:+.2f}" for o in "abc")
                  + f" code {ae2 - code[m.name].ionisation_ev[1]:+.2f};  AE3+ - IP3: "
                  + "  ".join(f"{o} {ae3 - th2[o][2]:+.2f}" for o in "abc") + f" code {ae3 - code[m.name].ionisation_ev[2]:+.2f}")
    # IP1 and EA against measured, all matches with data
    ip1, ea = defaultdict(list), defaultdict(list)
    for name, r in cag.iterrows():
        if r.formula not in by_formula:
            continue
        m, _ = match(name)
        if np.isfinite(r.IP1_exp_eV):
            for o in "ac":
                ip1[o].append(option_ladder(m, o)[0] - r.IP1_exp_eV)
            ip1["code"].append(code[m.name].ionisation_ev[0] - r.IP1_exp_eV)
            ip1["DFT"].append(m.ionisation_ev[0] - r.IP1_exp_eV)
        if np.isfinite(r.EA_exp_eV) and -1 in m.ionisation_ev:
            for o in "ac":
                ea[o].append(option_ladder(m, o)[-1] - r.EA_exp_eV)
            ea["code"].append(code[m.name].ionisation_ev[-1] - r.EA_exp_eV)
            ea["DFT"].append(m.ionisation_ev[-1] - r.EA_exp_eV)
    print("\nmodel - measured medians [eV]: IP1 (n = %d) " % len(ip1["a"]) + "  ".join(f"{k} {np.median(v):+.3f}" for k, v in ip1.items())
          + ";  EA (n = %d) " % len(ea["a"]) + "  ".join(f"{k} {np.median(v):+.3f}" for k, v in ea.items()))

    # -- gate G-IP on the code's ladder -------------------------------------------------------------------------
    full = [P.extend_ladder(x) for x in P.calibrate_thresholds(P.library_v400(cache_dir=args.cache_dir), Params())]
    g = {}
    g[1] = abs(np.median(res2["code"])) <= 0.10
    cor = next(r for r in rows2 if r[0] == "Coronene")
    ova = next(r for r in rows2 if r[0] == "Ovalene")
    g[2] = all(r[4]["code"] <= r[3] + 0.10 for r in (cor, ova))
    ova3 = next(r for r in rows3 if r[0] == "Ovalene")
    d3 = ova3[3]["code"] - ova3[2]
    g[3] = -0.4 <= d3 <= 0.1 and ova3[1].name == "C32H14 (4)"
    g[4] = abs(np.median(ip1["code"]) - np.median(ip1["a"])) <= 0.01 and abs(np.median(ea["code"]) - np.median(ea["a"])) <= 0.01
    mono = all(all(b > a for a, b in zip(t, t[1:])) for t in ([float(P.state_threshold(m, z)) for z in m.charges] for m in full))
    val = all(P.anion_valence_threshold(m) >= m.ionisation_ev[-1] for m in full if -1 in m.ionisation_ev)
    ea2 = min(P.K_IONISATION_EV + P._ladder_ip(m, z) - m.ionisation_ev[0] - sum(P._ladder_ip(m, z + i) for i in range(3))
              - P.K_AUGER_EXCITATION_EV for m in full for z in m.charges if z >= 0)
    g[5] = mono and val and ea2 > 0.0
    worst = 0.0
    kinds = defaultdict(int)
    for m in full:
        c = m.stand_in_from
        if c is None:
            continue
        step_dft = P.extension_step(m) if hasattr(P, "extension_step") else np.nan
        zs = [z for z in sorted(m.ionisation_ev) if z >= c]
        used = [dft(m, z) - dft(m, z - 1) for z in zs if z - 1 in m.ionisation_ev]
        worst = max([worst] + [abs(u - step_dft) for u in used])
        kinds["with dication" if c >= 2 else "without dication"] += 1
    g[6] = worst <= 1e-12
    print(f"\nG-IP on the code's ladder (Params(), {len(full)} molecules; extended: {dict(kinds)}):")
    print(f"  1 |median(AE2+ - IP2)| = {abs(np.median(res2['code'])):.3f} eV <= 0.10: {g[1]}")
    print(f"  2 coronene IP2 - AE2+ = {cor[4]['code'] - cor[3]:+.3f}, ovalene {ova[4]['code'] - ova[3]:+.3f} (<= +0.10): {g[2]}")
    print(f"  3 ovalene (UID 4) IP3 - 13.9 = {d3:+.3f} in [-0.4, +0.1]: {g[3]}")
    print(f"  4 IP1 median {np.median(ip1['code']):+.3f} (a {np.median(ip1['a']):+.3f}), EA {np.median(ea['code']):+.3f} "
          f"(a {np.median(ea['a']):+.3f}), within 0.01: {g[4]}")
    print(f"  5 monotonic {mono}, valence >= EA {val}, min e_a2 {ea2:.1f} eV: {g[5]}")
    print(f"  6 max |extension step - step_DFT| {worst:.2e}: {g[6]}")
    print("G-IP " + ("PASSES" if all(g.values()) else "FAILS: items " + ", ".join(str(k) for k, v in g.items() if not v)))

    if args.fig_dir:
        figures(Path(args.fig_dir), rows2, rows3, lib, cols, res2)


def figures(fig_dir, rows2, rows3, lib, cols, res2):
    import matplotlib.pyplot as plt

    try:
        from pycalima.plotting import use_calima_style
        use_calima_style()
    except Exception:
        pass

    def ticks(a):
        a.minorticks_on()
        a.tick_params(which="both", direction="in", top=True, right=True, bottom=True, left=True)

    # B-fig1: residuals per molecule and option
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.6), gridspec_kw={"width_ratios": [3, 1.3]})
    x = np.arange(len(rows2))
    mk = {"DFT": ("0.5", "x"), "a": ("C0", "o"), "b": ("C2", "s"), "c": ("C1", "D")}
    for j, c in enumerate(("DFT", "a", "b", "c")):
        ax[0].plot(x + 0.12 * (j - 1.5), [r[3] - r[4][c] for r in rows2], mk[c][1], color=mk[c][0], ms=4,
                   label=f"{c} (median {np.median(res2[c]):+.2f})")
    ax[0].axhline(0.0, color="k", lw=0.6)
    ax[0].axhspan(-0.1, 0.1, color="0.9", zorder=0)
    ax[0].set_xticks(x, [r[0].replace("Dibenzo[bc,ef]coronene", "C30H14").replace("Benzo[g,h,i]perylene", "BghiP") for r in rows2],
                     rotation=40, ha="right", fontsize=7)
    ax[0].set_ylabel(r"AE$^{2+}$ $-$ model IP(+1$\to$+2) [eV]")
    ax[0].legend(fontsize=7, ncol=2)
    x3 = np.arange(len(rows3))
    for j, c in enumerate(("DFT_ext", "a", "b", "c")):
        col = mk.get(c, ("0.5", "x"))
        ax[1].plot(x3 + 0.12 * (j - 1.5), [r[2] - r[3][c] for r in rows3], col[1], color=col[0], ms=4, label=c)
    ax[1].axhline(0.0, color="k", lw=0.6)
    ax[1].axhspan(-0.1, 0.4, color="0.9", zorder=0)
    ax[1].set_xticks(x3, ["C30H14", "ovalene"], fontsize=7)
    ax[1].set_xlim(-0.5, len(rows3) - 0.5)
    ax[1].set_ylabel(r"AE$^{3+}$ $-$ model IP(+2$\to$+3) [eV]")
    for a in ax:
        ticks(a)
    fig.tight_layout()
    fig.savefig(fig_dir / "B-fig1_ae_residuals.png", dpi=150)
    plt.close(fig)

    # B-fig2: IP(Z) against N_C for z = 0, 1, 2, and one large-Z threshold, DFT / option a / option c
    sel = [m for m in lib if 24 <= m.nc <= 216]
    fig, ax = plt.subplots(1, 3, figsize=(10.0, 3.4), sharex=True)
    for j, z in enumerate((0, 1, 2)):
        for lab, getter, col in (("DFT (extended on DFT steps)", lambda m: option_ladder(replace(m), "c")[z] - {0: 0.6, 1: 0.33, 2: 0.64}[z], "0.6"),
                                 ("a: measured_v1 (= c at IP1)", lambda m: option_ladder(m, "a")[z], "C0"),
                                 ("c: per-step, DFT extension", lambda m: option_ladder(m, "c")[z], "C1")):
            nc = np.array([m.nc for m in sel])
            v = np.array([getter(m) for m in sel])
            ax[j].plot(nc, v, ".", ms=1.5, color=col, alpha=0.5)
            bins = np.unique(np.geomspace(24, 217, 14).astype(int))
            med = [np.median(v[(nc >= lo) & (nc < hi)]) if ((nc >= lo) & (nc < hi)).any() else np.nan for lo, hi in zip(bins, bins[1:])]
            ax[j].plot(np.sqrt(bins[1:] * bins[:-1]), med, "-", color=col, lw=1.5, label=lab)
        ax[j].set_title(f"IP({z:+d}$\\to${z + 1:+d})", fontsize=9)
        ax[j].set_xscale("log")
        ax[j].set_xticks([24, 50, 100, 200], ["24", "50", "100", "200"])
        ax[j].xaxis.set_minor_formatter(plt.NullFormatter())
        ax[j].set_xlabel(r"$N_\mathrm{C}$")
        ticks(ax[j])
    for r in rows2:
        if r[1].nc >= 24:
            ax[1].plot(r[1].nc, r[3], "k*", ms=7)
    for r in rows3:
        ax[2].plot(r[1].nc, r[2], "k*", ms=7)
    ax[2].plot([36], [13.9], "k*", ms=7)
    ax[2].plot([24], [14.75], "k*", ms=7, label="measured AE (Zhen+16, Wenzel+20)")
    ax[0].set_ylabel("threshold [eV]")
    ax[0].legend(fontsize=6)
    ax[2].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fig_dir / "B-fig2_ip_vs_nc.png", dpi=150)
    plt.close(fig)
    print("wrote", fig_dir / "B-fig1_ae_residuals.png", fig_dir / "B-fig2_ip_vs_nc.png")


if __name__ == "__main__":
    main()
