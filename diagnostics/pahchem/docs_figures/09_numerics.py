#!/usr/bin/env python3
"""Figures of the numerics page, into docs/_static/pah_photophysics/09-numerics/.

1. g0_interpolation_error.png: the error of the G0 interpolation of the multiphoton loss tables at the midpoints of the
   13 nodes, log-log linear against the monotone cubic (PCHIP) CALIMA uses.
2. cost.png: (a) the warm time of one molecule's three per-cell products with the spectra rows stored on disk and
   recomputed in every process; (b) the cold and warm time of the same cell, with the rows stored.

Nothing here builds a basis or runs a Population. The figures read two small committed files in the output directory:
``g0_interpolation_error.csv`` (per midpoint, the median, 90th percentile and maximum of |interpolated / direct - 1|
over 160 loss tables) and ``cost_timings.csv`` (one molecule, C24H12, on a laptop, one process). To rebuild the first
from the full per-table errors (a JSON list of {"lin": [12 values], "pchip": [12 values], ...}):

    python diagnostics/pahchem/docs_figures/09_numerics.py --rebuild-interp f1_pchip.json

Run:  MPLBACKEND=Agg PYTHONPATH=src python diagnostics/pahchem/docs_figures/09_numerics.py [--outdir DIR]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

OUTDIR = Path(__file__).resolve().parents[3] / "docs/_static/pah_photophysics/09-numerics"
BLUE, RED, GREY = "#1f4e79", "#c0392b", "#7f7f7f"
NODES = np.geomspace(1.0, 1e6, 13)            # population.K_H_G0_GRID, 0.5 dex apart


def style():
    import matplotlib
    matplotlib.use("Agg")
    from pycalima.plotting_style import use_calima_style

    use_calima_style()


def ticks(ax):
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", bottom=True, top=True, left=True, right=True)
    ax.tick_params(which="major", length=5)


def rebuild_interp(path, outdir):
    r = json.load(open(path))
    mid = np.sqrt(NODES[1:] * NODES[:-1])
    E = {k: np.abs(np.array([x[k] for x in r])) for k in ("lin", "pchip")}
    with open(outdir / "g0_interpolation_error.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["g0_mid", "lin_median", "lin_p90", "lin_max", "pchip_median", "pchip_p90", "pchip_max"])
        for i, g in enumerate(mid):
            row = [g]
            for k in ("lin", "pchip"):
                row += [np.median(E[k][:, i]), np.percentile(E[k][:, i], 90), E[k][:, i].max()]
            w.writerow([f"{v:.4g}" for v in row])
    print(f"{len(r)} tables: max {E['lin'].max():.2%} (linear) {E['pchip'].max():.2%} (PCHIP); "
          f"median {np.median(E['lin']):.1e} {np.median(E['pchip']):.1e}")


def fig_interp(outdir):
    import matplotlib.pyplot as plt

    tab = np.genfromtxt(outdir / "g0_interpolation_error.csv", delimiter=",", names=True)
    d = {k: tab[k] for k in tab.dtype.names}
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    floor = 1e-7
    for key, col, lab in (("lin", RED, "log-log linear"), ("pchip", BLUE, "PCHIP (CALIMA)")):
        ax.fill_between(d["g0_mid"], np.maximum(d[f"{key}_median"], floor), d[f"{key}_max"], color=col, alpha=0.12, lw=0)
        ax.plot(d["g0_mid"], d[f"{key}_max"], color=col, lw=2, marker="s", ms=4, label=f"{lab}: largest, {100 * d[f'{key}_max'].max():.2f}\\%")
        ax.plot(d["g0_mid"], np.maximum(d[f"{key}_median"], floor), color=col, lw=1.3, ls="--", marker="o", ms=3,
                label=f"{lab}: median over tables")
    for g in NODES:
        ax.axvline(g, color=GREY, lw=0.4, alpha=0.5, zorder=0)
    ax.axhline(0.01, color="k", ls=":", lw=1)
    ax.text(2.2, 0.0115, r"1\%", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 0.3)
    ax.set_xlabel(r"$G_0$ at the midpoint of two nodes [Habing]")
    ax.set_ylabel(r"$|k_{\rm interpolated}/k_{\rm direct}-1|$")
    ticks(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(outdir / "g0_interpolation_error.png", dpi=160)
    plt.close(fig)


def fig_cost(outdir):
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(outdir / "cost_timings.csv")))
    stages = [("band_fluxes_s", "band fluxes"), ("state_spectra_s", "state spectra"), ("deposit_spectra_s", "deposit spectra")]

    def get(cell, mode, rows_):
        r = next(x for x in rows if x["cell"] == cell and x["mode"] == mode and x["spectra_rows"] == rows_)
        return [float(r[k]) for k, _ in stages]

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    y0, labels = [], []
    pos = 0.0
    for cell, name in (("pdr", "PDR cell"), ("hot", "hot cell (1e5 K)")):
        for j, (k, lab) in enumerate(stages):
            for rows_, col, hatch, off in (("recomputed", GREY, "///", 0.2), ("stored", BLUE, None, -0.2)):
                v = get(cell, "warm", rows_)[j]
                ax.barh(pos + off, v, height=0.36, color=col, hatch=hatch, edgecolor="white" if hatch else col, lw=0,
                        label=("rows recomputed in every process" if rows_ == "recomputed" else "rows stored on disk")
                        if (cell == "pdr" and j == 0) else None)
                ax.text(v * 1.15, pos + off, f"{v:.3g} s", va="center", fontsize=7)
            y0.append(pos)
            labels.append(f"{name}\n{lab}" if j == 0 else lab)
            pos += 1.0
        pos += 0.6
    ax.set_yticks(y0)
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(3e-3, 600)
    ax.set_xlabel("warm time per cell [s]")
    ax.set_title("(a) warm cache: the spectra rows", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ticks(ax)
    ax.tick_params(axis="y", which="both", left=False, right=False)

    ax = axes[1]
    x = np.arange(2)
    cold = [sum(get(c, "cold", "stored")) for c in ("pdr", "hot")]
    warm = [sum(get(c, "warm", "stored")) for c in ("pdr", "hot")]
    ax.bar(x - 0.18, cold, 0.34, color=RED, label="cold cache")
    ax.bar(x + 0.18, warm, 0.34, color=BLUE, label="warm cache")
    for xi, c, w in zip(x, cold, warm):
        ax.text(xi - 0.18, c * 1.15, f"{c:.0f} s", ha="center", fontsize=7)
        ax.text(xi + 0.18, w * 1.15, f"{w:.1f} s", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["PDR cell", "hot cell\n(1e5 K)"], fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(0.3, 600)
    ax.set_ylabel("time per cell [s]")
    ax.set_title("(b) total, rows stored", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ticks(ax)
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    fig.tight_layout()
    fig.savefig(outdir / "cost.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    ap.add_argument("--rebuild-interp", type=Path, help="per-table error JSON to condense into g0_interpolation_error.csv")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    if a.rebuild_interp:
        rebuild_interp(a.rebuild_interp, a.outdir)
    style()
    fig_interp(a.outdir)
    fig_cost(a.outdir)
    print(f"figures -> {a.outdir}")


if __name__ == "__main__":
    main()
