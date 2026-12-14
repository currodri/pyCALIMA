#!/usr/bin/env python3
"""The hybrid-functional shift of each neutral PAH's bands, d_k, and its test against measured bands (clean-up topic 2, B0).

**d_k.** For each neutral with a B3LYP/def2-SVP sTD-DFT run (std2 ``tda.dat``; ``-ax 0.2 -e 10 -rpa``), the sticks are
broadened with the library's width s0 = 0.15 eV, and d_k is the difference of the f-weighted mean energies, hybrid minus
TD-LDA, over [E_LO, E_HI] for TD-LDA and [E_LO + d_k, E_HI + d_k] for the hybrid (solved by fixed-point iteration, so
that bands moving out of the window at the top are not counted as moving down). TD-LDA's f is kept: only positions move,
as with the uniform shift (``build_library.shift_bands``). No band assignment is needed, which is where band-by-band
matching failed (October 2026).

**Gate G-B** (PLAN_v1 section 3): on the measured bands (``ANCHORS``), the per-molecule-shifted TD-LDA position
(TD-LDA + d_k) against measurement: |mean signed error| <= 0.10 eV, RMS <= 0.20 eV, RMS below the uniform +0.4 eV's, no
band over-corrected by more than +0.25 eV, at least 7 bands in at least 4 molecules; and d_k must not vary by more than
0.2 eV between neighbouring anchors without a stated reason.

Inputs: the per-state TD-LDA spectra (``pah_sigma_library.npz`` of ``build_library.py``, ``sigma_cm2_tdlda``), the
sTD-DFT runs (``--hybrid DIR``, any number; ``<label>[_+0|_0]_b3lyp_def2-svp.stddft/tda.dat``) and, for HBC (not in the
library), its Octopus TD-LDA run (``--hbc-run``).

Writes ``neutral_shifts.csv`` (label, N_C, structure, d_k) and ``gate_gb.txt`` to ``--out``, and figures B-fig1
(band errors; d_k against N_C) to ``--plots``.

    derive_neutral_shift.py --states <pah_sigma_library.npz> --hybrid DIR [DIR ...] [--hbc-run DIR] --out DIR --plots DIR
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

S0 = 0.15                     # eV, the library's width (build_library.S0)
E_LO, E_HI = 0.5, 6.0         # eV, the TD-LDA window of the centroid
UNIFORM = 0.4                 # eV, the shipped uniform shift
#: measured bands: (molecule, band, measured [eV, gas or gas-corrected], TD-LDA position [eV], source)
ANCHORS = (
    ("pyrene", "S2", 3.98, 3.38, "vapour centroid at 423 K (Thony & Rossi 1997); TD-LDA band centroid (Oct. 2026)"),
    ("pyrene", "S3", 4.81, 4.15, "same"),
    ("pyrene", "5.3 eV band", 5.48, 5.03, "same"),
    ("ovalene", "S1 (B2u)", 2.405 + 0.10, 2.40, "p-H2 origin 2.405 eV (Weber+26) + ~0.1 to the vertical"),
    ("ovalene", "strongest, 327 nm", 3.792 * 1.0025, 3.29, "Ne 3.792 eV (Ruiterkamp+02) + 0.25 % to gas"),
    ("ovalene", "215.8 nm", 5.745 * 1.0025, 5.50, "Ne 5.745 eV (Ruiterkamp+02) + 0.25 % to gas"),
    ("HBC", "S1", 2.86, 2.46, "jet false origin 4335 A (Kokkin+08); TD-LDA onset (Oct. 2026), not a band centroid"),
)
COMPACT = ("pyrene", "coronene", "ovalene", "C54H18", "C96H24", "C150H30", "C216H36")


def sticks(path):
    """(E [eV], f) of the excited states in a std2 ``tda.dat`` (DATXY block: index, E, f_length, ...)."""
    out, on = [], False
    for line in Path(path).read_text().splitlines():
        if line.strip() == "DATXY":
            on = True
            continue
        p = line.split()
        if on and len(p) >= 3 and re.fullmatch(r"\d+", p[0]):
            out.append((float(p[1]), float(p[2])))
    return np.array(out)


def broadened(st, E, s0=S0):
    """sum_i f_i G(E - E_i) [per eV], Gaussian of standard deviation s0."""
    return (st[:, 1][None, :] * np.exp(-0.5 * ((E[:, None] - st[:, 0][None, :]) / s0) ** 2)).sum(axis=1) / (s0 * np.sqrt(2 * np.pi))


def centroid(E, s, lo, hi):
    k = (E >= lo) & (E <= hi)
    return float(np.trapezoid(E[k] * s[k], E[k]) / np.trapezoid(s[k], E[k]))


def shift_of(E, s_td, s_hy, d0=UNIFORM, tol=1e-5):
    """d with centroid(hybrid, [E_LO + d, E_HI + d]) - centroid(TD-LDA, [E_LO, E_HI]) = d."""
    c_td = centroid(E, s_td, E_LO, E_HI)
    d = d0
    for _ in range(200):
        new = centroid(E, s_hy, E_LO + d, E_HI + d) - c_td
        if abs(new - d) < tol:
            return new
        d = 0.5 * (d + new)
    raise RuntimeError("the centroid shift did not converge")


def shift_fixed_f(E, s_td, s_hy, lo=E_LO, hi=None):
    """The variant at fixed f: the hybrid's centroid from ``lo`` up to where it holds TD-LDA's f in [lo, hi], minus
    TD-LDA's centroid over [lo, hi]."""
    hi = E_HI if hi is None else hi
    k = (E >= lo) & (E <= hi)
    f_td = np.trapezoid(s_td[k], E[k])
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (s_hy[1:] + s_hy[:-1]) * np.diff(E))])
    cum -= np.interp(lo, E, cum)
    up = E >= lo
    return centroid(E, s_hy, lo, float(np.interp(f_td, cum[up], E[up]))) - centroid(E, s_td, lo, hi)


def find_tda(label, roots):
    names = [f"{label}_+0", f"{label}_0", label]
    for r in roots:
        for n in names:
            p = Path(r) / f"{n}_b3lyp_def2-svp.stddft" / "tda.dat"
            if p.exists():
                return p
    return None


def structure_of(label):
    return "compact" if label in COMPACT else "isomer"


def main():
    global E_HI
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--states", type=Path, required=True)
    ap.add_argument("--hybrid", type=Path, nargs="+", required=True)
    ap.add_argument("--hbc-run", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plots", type=Path, required=True)
    ap.add_argument("--method", choices=("window", "fixed_f"), default="window",
                    help="window: the centroid over a window that moves with d (the plan's rule); fixed_f: at TD-LDA's f")
    ap.add_argument("--e-hi", type=float, default=E_HI, help="top of the TD-LDA window [eV] (default 6)")
    ap.add_argument("--tag", default="", help="suffix of the output files and the figure")
    a = ap.parse_args()
    E_HI = a.e_hi
    shift = shift_of if a.method == "window" else shift_fixed_f
    a.out.mkdir(parents=True, exist_ok=True)
    a.plots.mkdir(parents=True, exist_ok=True)
    z = np.load(a.states)
    E = np.round(np.arange(0.02, 12.0 + 1e-9, 0.01), 10)
    Elib = z["energy_ev"]
    rows, missing = [], []
    for i in np.nonzero(z["z"] == 0)[0]:
        label = str(z["label"][i])
        p = find_tda(label, a.hybrid)
        if p is None:
            missing.append(label)
            continue
        s_td = np.interp(E, Elib, z["sigma_cm2_tdlda"][i])
        s_hy = broadened(sticks(p), E)
        rows.append((label, int(z["nc"][i]), structure_of(label), shift(E, s_td, s_hy), str(p)))
    if a.hbc_run is not None:
        import build_library as B
        st, _ = B.build(a.hbc_run, 42, 18)
        Eh, sh = st["final"]
        p = find_tda("HBC", a.hybrid)
        rows.append(("HBC", 42, "validation", shift(E, np.interp(E, Eh, sh), broadened(sticks(p), E)), str(p)))
    rows.sort(key=lambda r: (r[1], r[2] != "compact", r[0]))
    with open(a.out / f"neutral_shifts{a.tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "nc", "structure", "d_ev", "tda"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], f"{r[3]:.4f}", r[4]])
    d = {r[0]: r[3] for r in rows}
    lines = [f"d_k (hybrid sTD-DFT minus TD-LDA centroid shift, method {a.method}, window {E_LO}-{E_HI} eV, s0 {S0} eV):"]
    lines += [f"  {r[0]:16s} N_C {r[1]:3d} {r[2]:10s} d = {r[3]:+.3f} eV" for r in rows]
    if missing:
        lines.append(f"  no hybrid run for: {missing}")
    # gate G-B
    err = {"TD-LDA": [], f"uniform +{UNIFORM}": [], "per-molecule d_k": []}
    lines.append("\nmeasured bands: calculated - measured [eV] (TD-LDA, uniform +0.4, per-molecule d_k)")
    used = []
    for mol, band, meas, td, src in ANCHORS:
        if mol not in d:
            lines.append(f"  {mol} {band}: no d_k, left out")
            continue
        used.append(mol)
        e = (td - meas, td + UNIFORM - meas, td + d[mol] - meas)
        for k, v in zip(err, e):
            err[k].append(v)
        lines.append(f"  {mol:8s} {band:18s} meas {meas:.3f} TD-LDA {td:.2f}: {e[0]:+.3f} {e[1]:+.3f} {e[2]:+.3f}   [{src}]")
    stats = {k: (float(np.mean(v)), float(np.sqrt(np.mean(np.square(v)))), float(np.max(v))) for k, v in err.items()}
    for k, (m, r, mx) in stats.items():
        lines.append(f"  {k:18s} mean {m:+.3f} RMS {r:.3f} max {mx:+.3f}")
    m, r, mx = stats["per-molecule d_k"]
    n_b, n_m = len(err["TD-LDA"]), len(set(used))
    # neighbouring anchors: the mean d_k per anchor size, compact and mixed
    sizes = sorted({r[1] for r in rows if r[2] != "validation"})
    mean_d = {st: [np.mean([r[3] for r in rows if r[1] == n and (st == "mixed" and r[2] != "validation" or r[2] == "compact")])
                   if any(r[1] == n and (st == "mixed" and r[2] != "validation" or r[2] == "compact") for r in rows) else np.nan
                   for n in sizes] for st in ("compact", "mixed")}
    jumps = {st: [(sizes[j], sizes[j + 1], abs(v[j + 1] - v[j])) for j in range(len(v) - 1) if np.isfinite(v[j]) and np.isfinite(v[j + 1])]
             for st, v in mean_d.items()}
    lines.append("\nmean d_k per anchor size: " + "; ".join(
        f"{st}: " + ", ".join(f"C{n} {v:+.3f}" for n, v in zip(sizes, vals) if np.isfinite(v)) for st, vals in mean_d.items()))
    worst_jump = max(j[2] for st in jumps for j in jumps[st])
    checks = {"|mean| <= 0.10": abs(m) <= 0.10, "RMS <= 0.20": r <= 0.20,
              "RMS below uniform": r < stats[f"uniform +{UNIFORM}"][1], "max over-correction <= +0.25": mx <= 0.25,
              ">= 7 bands": n_b >= 7, ">= 4 molecules": n_m >= 4,
              "neighbouring anchors within 0.2 eV": worst_jump <= 0.2}
    lines.append(f"\nG-B on {n_b} bands in {n_m} molecules ({sorted(set(used))}):")
    lines += [f"  {k:36s} {'PASS' if v else 'FAIL'}" for k, v in checks.items()]
    lines.append(f"  largest jump of the mean d_k between neighbouring anchors: {worst_jump:.3f} eV")
    lines.append("G-B " + ("PASSES" if all(checks.values()) else "FAILS"))
    txt = "\n".join(lines)
    print(txt)
    (a.out / f"gate_gb{a.tag}.txt").write_text(txt + "\n")

    import matplotlib.pyplot as plt

    from pycalima.plotting_style import use_calima_style
    use_calima_style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    names = [f"{m} {b}" for m, b, *_ in ANCHORS if m in d]
    y = np.arange(len(names))[::-1]
    for (k, v), mk in zip(err.items(), "o^s"):
        ax[0].plot(v, y, mk, ms=6, label=k)
    ax[0].axvline(0, color="k", lw=0.8)
    ax[0].axvspan(-0.1, 0.1, color="0.92", lw=0)
    ax[0].set_yticks(y, names, fontsize=8)
    ax[0].set_xlabel(r"calculated $-$ measured band position [eV]")
    ax[0].legend(frameon=False, fontsize=8)
    for st, mk, c in (("compact", "o", "C0"), ("isomer", "s", "C1"), ("validation", "D", "C2")):
        pts = [(r[1], r[3]) for r in rows if r[2] == st]
        if pts:
            ax[1].plot(*zip(*pts), mk, color=c, ms=5, label=st if st != "validation" else "HBC (not in the library)")
    for st, ls in (("compact", "-"), ("mixed", "--")):
        ax[1].plot(sizes, mean_d[st], ls, color="0.4", lw=0.9, label=f"anchor mean, {st}")
    ax[1].axhline(UNIFORM, color="0.6", ls=":", lw=0.9, label="uniform +0.4")
    ax[1].set_xscale("log")
    ax[1].set_xlabel(r"$N_{\rm C}$")
    ax[1].set_ylabel(r"$d_k$ [eV]")
    ax[1].legend(frameon=False, fontsize=7)
    for a_ in ax:
        a_.minorticks_on()
        a_.tick_params(which="both", direction="in", bottom=True, top=True, left=True, right=True)
        a_.tick_params(which="major", length=5)
        a_.tick_params(which="minor", length=2.6)
    ax[0].tick_params(axis="y", which="minor", left=False, right=False)
    fig.tight_layout()
    fig.savefig(a.plots / f"B-fig1_band_errors_and_shifts{a.tag}.png", dpi=200)
    print("figure:", a.plots / f"B-fig1_band_errors_and_shifts{a.tag}.png")


if __name__ == "__main__":
    main()
