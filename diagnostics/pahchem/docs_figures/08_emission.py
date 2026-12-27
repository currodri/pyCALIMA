#!/usr/bin/env python3
"""Figures of the IR emission (clean-up topic 8), into results/plots/pahchem/cleanup_2026-12/08-emission/.

1. conventions.png: C24H12, C24H12+ and C54H18 after one 10 eV photon under the band conventions legacy, sourced,
   sourced_tdep and pahdb400; inset 10.5-11.8 um with 11.207 um (the observed band) and 11.195 um marked.
2. positions.png: the shift against T of the CH (x1.0, the default since G3, and the x0.75 bracket), 6.2 um and solo
   classes for coronene and ovalene, at classical T by energy matching, against the lab points (Joblin+95 / Pech+02
   coronene 6.2 slope; ovalene solo: Joblin+94 Table 3 gas 877 at 820 K, Ne matrix 885, jet-cooled 884.0 of
   Lemmens+21, and Candian & Sarre 15's -0.0114 slope).
3. budget.png: the energy books per cell (``Population.energy_budget``) of C24H12 and C54H18 in the four cells of the
   emission invariants, for the default, sequential products (E1), the deep states (F1, opt-in) and the joint chain
   (K1).
4. ratios.png: 6.2, 7.7 and 3.3 over 11.0 + 11.2, and 11.0/11.2, of each charge state of C24H12 and C54H18 at G0 = 1
   (V14's field) per convention and CH stretch scale (1, gas, matrix).
5. pdrs4all.png: the PDRs4All Orion Bar refit per convention and stretch scale (G-PDR; ``--gpdr DIR[=LABEL] ...``
   hold the pickles of fit_pdrs4all_spectra, each labelled with the commit it ran at, a later directory's fit replacing
   an earlier one's of the same convention and stretch): residual, 11.2 um peak and band ratios against the observed.
6. hydrogenation.png: (a) C24H12 in V14's cell with and without the deep states (F1); (b) the 3.2-3.6 um band of
   coronene N_H0 + 2 and + 4 (neutral and cation) under the parent's modes and under ``superh_emission = "ch_split"``.

Fields are cut at 13.6 eV; figures 1-4 and 6 run on the laptop (about 15 minutes with CALIMA_WORKERS=1).

    python diagnostics/pahchem/docs_figures/08_emission.py --outdir DIR [--only N ...] [--cache DIR] [--gpdr DIR[=LABEL] ...]
"""
import argparse
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.pahchem import band_conventions as bc
from pycalima.pahchem import dos, emission, energy_me
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import STRETCH_SCALES, Environment, Params

OUTDIR = Path(__file__).resolve().parents[3] / "results/plots/pahchem/cleanup_2026-12/08-emission"
COL = ["#1f4e79", "#c0392b", "#e69f00", "#2e8b57", "#7f7f7f", "#8e44ad", "k"]
NAMES = ("C24H12 (18)", "C54H18 (37)")
LABELS = {"C24H12 (18)": r"C$_{24}$H$_{12}$", "C54H18 (37)": r"C$_{54}$H$_{18}$"}
CONVS = ("legacy", "sourced", "sourced_tdep", "pahdb400")
CELLS = {
    "V14 diffuse": Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None, ions=(("C+", 7e-3), ("H+", 1e-3))),
    "NGC7023 PDR": Environment("NGC7023 PDR", 2600.0, 2e4, 3.2, 500.0, None, ions=(("C+", 2.8),)),
    "translucent": Environment("t", 0.1, 500.0, 0.07, 50.0, None, ions=(("C+", 0.07), ("Mg+", 1e-3))),
    "C54 transition": Environment("x", 2e3, 100.0, 0.1 * np.sqrt(2e3), 100.0, None, optical_isrf=0.0),
}
WINDOWS = {"3.3": (3.20, 3.36), "3.4": (3.36, 3.48), "6.2": (6.0, 6.6), "7.7": (7.05, 8.15), "11.0": (10.9, 11.1),
           "11.2": (11.1, 11.8), "all": (1.0, 1e4)}


def style():
    import matplotlib
    matplotlib.use("Agg")
    from pycalima.plotting_style import use_calima_style

    use_calima_style()


def ticks(ax):
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", bottom=True, top=True, left=True, right=True)
    ax.tick_params(which="major", length=5)
    ax.tick_params(which="minor", length=2.6)
    ax.grid(False)


def save(fig, path):
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def library():
    f = _paths.get_model_data_dir() / "pahchem_pahdb_index"
    by = {m.name: m for m in P.library_v400(cache_dir=f)}
    return [by[n] for n in NAMES]


def population(lib, cache, params=Params(), **kw):
    return P.Population(lib, WINDOWS, params=params, cache_dir=cache, **kw)


# -- figure 1 ------------------------------------------------------------------------------------------------------
def one_photon(sp, params, e_ev=10.0, de_cm=100.0, modes=None):
    """(freqs, IR per mode, shares[class, T bin]) of ``sp`` (or ``modes``: (freqs, A)) after one photon of ``e_ev``."""
    f, a = (np.asarray(sp.freqs_cm, dtype=float), P._einstein_a(sp, params)) if modes is None else modes
    cm = energy_me.CascadeModel(f, a, 21.5 * dos.CM_PER_EV, de_cm)
    start = np.zeros(cm.n)
    x = e_ev * dos.CM_PER_EV / de_cm
    i = int(np.floor(x))
    start[i], start[i + 1] = 1.0 - (x - i), x - i
    X = emission.emission_by_energy(cm, start)
    shares = bc.class_temperature_shares(f, X, bc.bin_temperatures(f, cm.energy_cm))
    return f, f * X.sum(axis=1), shares


def conv_spectrum(name, f, e, nc, z, shares, nu):
    conv = bc.get(name)
    if conv.kind == "legacy":
        return emission.spectrum(f, e, nu, 15.0, -15.0)
    if conv.kind in ("constant", "pahdb"):
        return bc.line_spectrum(f, e, nu, *conv.constant_lines(f, nc, z))
    return bc.tdep_spectrum(conv, f, e, nc, z, nu, shares)


def fig_conventions(lib, outdir):
    import matplotlib.pyplot as plt

    um = np.linspace(3.0, 15.0, 6000)
    nu = 1e4 / um
    cases = ((lib[0], 0), (lib[0], 1), (lib[1], 0))
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 8.0), sharex=True)
    for ax, (mol, z) in zip(axes, cases):
        f, e, sh = one_photon(mol.species[z], Params())
        ins = ax.inset_axes([0.60, 0.42, 0.37, 0.52])
        for c, name in enumerate(CONVS):
            S = conv_spectrum(name, f, e, mol.nc, z, sh, nu) * nu**2 / 1e4         # per um
            ax.plot(um, S / S.max(), color=COL[c], lw=1.0, label=name.replace("_", r"\_"))
            m = (um > 10.5) & (um < 11.8)
            ins.plot(um[m], S[m] / S[m].max(), color=COL[c], lw=1.0)
        for x, ls in ((11.207, "-"), (11.195, ":")):
            ins.axvline(x, color="k", lw=0.7, ls=ls)
        ins.set_xlim(10.5, 11.8)
        ticks(ins)
        ins.tick_params(labelsize=7)
        charge = {0: "", 1: r"$^{+}$"}[z]
        ax.text(0.02, 0.88, LABELS[mol.name] + charge + ", one 10 eV photon", transform=ax.transAxes)
        ax.set_ylabel(r"$F_\lambda$ (peak = 1)")
        ticks(ax)
    axes[0].legend(loc="center left", fontsize=8, frameon=False)
    axes[-1].set_xlabel(r"$\lambda$ [$\mu$m]")
    axes[0].text(0.60, 0.30, r"inset: 11.207 (solid), 11.195 $\mu$m (dotted)", transform=axes[0].transAxes, fontsize=7)
    save(fig, outdir / "conventions.png")


# -- figure 2 ------------------------------------------------------------------------------------------------------
def fig_positions(lib, outdir):
    import matplotlib.pyplot as plt

    T = np.linspace(50.0, 1500.0, 120)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    co = lib[0].species[0]
    f = np.asarray(co.freqs_cm, dtype=float)
    tcl = np.array([bc.classical_temperature(f, t) for t in T])
    old = replace(bc.SOURCED_TDEP, ch_factor=bc.CH_MAI_FACTOR)
    for ax, (cname, c), lab in zip(axes, (("ch", 0), ("cc62", 1), ("solo", bc.SOLO)),
                                   (r"C--H stretch", r"6.2 $\mu$m (C--C)", r"solo out-of-plane")):
        for nc, ls, mlab in ((24, "-", "coronene"), (32, "--", "ovalene")):
            chi = bc.SOURCED_TDEP.class_law(c, nc)[0]
            ax.plot(T, chi * tcl, color=COL[0], ls=ls, label=f"{mlab}, default")
            if cname == "ch":
                ax.plot(T, old.class_law(c, nc)[0] * tcl, color=COL[1], ls=ls, label=f"{mlab}, x0.75 (bracket)")
        if cname == "cc62":
            ax.plot(T, -0.0382 * (T - T[0]) + (bc.SOURCED_TDEP.class_law(c, 24)[0] * tcl)[0], color=COL[3], lw=1.0,
                    ls=":", label="coronene lab slope $-0.038$")
        if cname == "solo":
            ax.plot([4.0, 820.0], [885.0 - 884.0, 877.0 - 884.0], "s", color=COL[2], ms=4,
                    label="ovalene, Joblin+94 (matrix, gas)")
            ax.plot([0.0], [0.0], "o", color=COL[3], ms=4, label="jet-cooled 884.0 (Lemmens+21)")
            ax.plot(T, -0.0114 * T, color=COL[3], lw=1.0, ls=":", label=r"$-0.0114$ (C\&S 15)")
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel(r"$T$ [K]")
        ticks(ax)
        ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    axes[0].set_ylabel(r"shift [cm$^{-1}$]")
    fig.tight_layout()
    save(fig, outdir / "positions.png")


# -- figure 3 ------------------------------------------------------------------------------------------------------
#: every out-term of ``Population.energy_budget``, so each bar closes at 1 (topic 8 review); "ionisation_stored" and the
#: joint chain's "joint_threshold_mismatch" are signed (stored ionisation is negative where charge transfer and mutual
#: neutralisation release more than the photo-ups store) and drawn below 0 then (hatched)
TERMS = (("ir_bases", "IR bases"), ("ir_deposits", "IR deposits"), ("ir_deep", "IR deep (F1)"), ("rf_bases", "RF bases"),
         ("rf_deposits", "RF deposits"), ("rf_deep", "RF deep"), ("pe", "photoelectrons"), ("bound", "loss sinks"),
         ("dropped", "dropped"), ("floor", "floor"), ("nonemitting", "non-emitting"),
         ("ionisation_stored", "ionisation stored"), ("joint_threshold_mismatch", "joint threshold mismatch"))
TERM_COL = COL[:6] + ["#5dade2", "#f5b7b1", "#a9cce3", "#1abc9c", "#7dcea0", "#ec7063", "#a04000"]


def fig_budget(lib, cache, outdir):
    import matplotlib.pyplot as plt

    variants = (("cold", Params(loss_products="cold"), {}), ("sequential", Params(loss_products="sequential"), {}),
                ("deep", Params(loss_products="sequential"), {"deep_emission": True}),
                ("joint", Params(hydrogen_chain="joint", loss_products="sequential"), {}))
    rows = []
    for vname, params, kw in variants:
        pop = population(lib, cache, params, **kw)
        for cell, env in CELLS.items():
            B = pop.energy_budget(env)
            for s, m in enumerate(pop.library):
                A = B["absorbed"][s] + B["capture_ke"][s] + B["heat_in"][s]
                rows.append((vname, cell, m.name, {t: B[t][s] / A for t, _ in TERMS}))
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 6.5), sharex=True)
    for ax, name in zip(axes, NAMES):
        sel = [r for r in rows if r[2] == name]
        x = np.arange(len(sel))
        top, low = np.zeros(len(sel)), np.zeros(len(sel))
        for c, (t, lab) in enumerate(TERMS):
            v = np.array([r[3][t] for r in sel])
            pos = np.maximum(v, 0.0)
            neg = np.minimum(v, 0.0)
            ax.bar(x, pos, bottom=top, color=TERM_COL[c], label=lab, width=0.8)
            if np.any(neg < 0.0):
                ax.bar(x, neg, bottom=low, color=TERM_COL[c], width=0.8, hatch="//", edgecolor="w", lw=0.0)
            top += pos
            low += neg
        ax.plot(x, top + low, "_", color="k", ms=9, mew=1.2, label="sum (closure: 1)")
        ax.axhline(1.0, color="k", lw=0.5, ls=":")
        ax.axhline(0.0, color="k", lw=0.5)
        ax.set_xticks(x, [f"{r[1]}\n{r[0]}" for r in sel], rotation=90, fontsize=6.5)
        ax.set_ylabel("share of the input")
        ax.text(0.01, 0.92, LABELS[name], transform=ax.transAxes)
        ticks(ax)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    axes[0].legend(ncol=7, fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout()
    save(fig, outdir / "budget.png")


# -- figure 4 ------------------------------------------------------------------------------------------------------
def fig_ratios(lib, cache, outdir):
    import matplotlib.pyplot as plt

    env = CELLS["V14 diffuse"]
    fig, axes = plt.subplots(2, 4, figsize=(11.0, 5.2), sharex="col")
    for r, (stretch, ls) in enumerate(((1.0, "-"), ("gas", "--"), ("matrix", ":"))):
        sc = 1.0 if stretch == 1.0 else STRETCH_SCALES[stretch]
        for c, conv in enumerate(CONVS):
            pop = P.Population(lib, WINDOWS, params=Params(stretch_scale=sc), cache_dir=cache, band_convention=conv)
            shape = pop._shape(env)
            for row, mol in enumerate(pop.library):
                zs = [z for z in pop._live_charges(mol, shape) if -1 <= z <= 3]
                F = np.array([pop.state_band_fluxes(mol, z, env) for z in zs])
                d = dict(zip(WINDOWS, F.T))
                den = d["11.0"] + d["11.2"]
                for k, (num, lab) in enumerate((("6.2", "6.2"), ("7.7", "7.7"), ("3.3", "3.3"))):
                    axes[row, k].plot(zs, d[num] / den, color=COL[c], ls=ls, marker="o", ms=2.5,
                                      label=f"{conv.replace('_', chr(92) + '_')}" if (row == 0 and r == 0) else None)
                    axes[row, k].set_ylabel(rf"{lab} / (11.0 + 11.2)" if row == 0 else rf"{lab} / (11.0 + 11.2)")
                axes[row, 3].plot(zs, d["11.0"] / d["11.2"], color=COL[c], ls=ls, marker="o", ms=2.5)
                axes[row, 3].set_ylabel("11.0 / 11.2")
    for row, name in enumerate(NAMES):
        axes[row, 0].text(0.05, 0.88, LABELS[name], transform=axes[row, 0].transAxes)
        for ax in axes[row]:
            ax.set_yscale("log")
            ticks(ax)
    for ax in axes[1]:
        ax.set_xlabel("charge $Z$")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
    axes[0, 3].text(0.03, 0.05, "solid: stretch 1; dashed: gas; dotted: matrix", transform=axes[0, 3].transAxes, fontsize=6.5)
    fig.tight_layout()
    save(fig, outdir / "ratios.png")


# -- figure 5 ------------------------------------------------------------------------------------------------------
#: the knot of fit_pdrs4all_spectra's cells the G-PDR table reads (impl/gpdr/gpdr_table.py)
GPDR_KNOT = 1.5


def gpdr_best(gpdr):
    """[(tag, template, rms, 11.2 peak, observed 11.2 peak)]: per G-PDR pickle (``fit_pdrs4all_spectra.run``) and VdP25
    template, the best cell (least sse at GPDR_KNOT), as the G-PDR table selects it (topic 8 review L3). ``gpdr``: one
    directory or several "DIR[=LABEL]" (LABEL, the commit, appended to the tag; a later directory's fit of a convention
    and stretch replaces an earlier one's)."""
    rows = {}
    for item in ([gpdr] if isinstance(gpdr, (str, Path)) else gpdr):
        where, _, label = str(item).partition("=")
        for f in sorted(Path(where).glob("pahchem_spectral_fit_*.pkl")):
            with open(f, "rb") as fh:
                d = pickle.load(fh)
            tag = f"{d.get('band_convention', 'legacy')} / stretch {d['args'].get('stretch_scale')}"
            for t, v in d.items():
                if not isinstance(v, dict) or "cells" not in v:
                    continue
                best = min(v["cells"], key=lambda c: c[GPDR_KNOT]["sse"])
                rows[(tag, t)] = (tag + (f" ({label})" if label else ""), t, best[GPDR_KNOT]["rms"],
                                  best[GPDR_KNOT]["peak_um"], d["observed_peak_um"][t])
    return list(rows.values())


def fig_pdrs4all(gpdr, outdir):
    import matplotlib.pyplot as plt

    rows = gpdr_best(gpdr)
    if not rows:
        print("no G-PDR pickles in", gpdr)
        return
    templates = sorted({r[1] for r in rows})
    order = {"1": 0, "gas": 1, "matrix": 2}

    def by_convention(tag):                         # convention, then stretch 1, gas, matrix
        conv, stretch = tag.split(" / stretch ")
        stretch = stretch.split(" (")[0]
        return conv, order.get(stretch, 3), stretch
    tags = sorted(dict.fromkeys(r[0] for r in rows), key=by_convention)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6))
    w = 0.8 / len(templates)
    for c, t in enumerate(templates):
        sel = {r[0]: r for r in rows if r[1] == t}
        x = np.array([i for i, g in enumerate(tags) if g in sel]) + (c - 0.5 * (len(templates) - 1)) * w
        axes[0].bar(x, [sel[g][2] for g in tags if g in sel], width=w, color=COL[c % len(COL)],
                    label=t.replace("_", r"\_"))
        axes[1].plot(x, [sel[g][3] for g in tags if g in sel], "o", ms=3, color=COL[c % len(COL)])
        axes[1].axhline(next(iter(sel.values()))[4], color=COL[c % len(COL)], lw=0.7, ls=":")
    axes[1].axhline(11.207, color="k", lw=0.7)
    peaks = [r[3] for r in rows] + [r[4] for r in rows] + [11.207]      # the reference line inside the limits
    pad = 0.05 * (max(peaks) - min(peaks))
    axes[1].set_ylim(min(peaks) - pad, max(peaks) + pad)
    for ax in axes:
        ax.set_xticks(range(len(tags)), [g.replace("_", r"\_") for g in tags], rotation=90, fontsize=6)
        ticks(ax)
    axes[0].legend(fontsize=6, frameon=False)
    axes[0].set_ylabel("rms residual (best cell)")
    axes[1].set_ylabel(r"11.2 peak [$\mu$m] (dotted: observed)")
    fig.tight_layout()
    save(fig, outdir / "pdrs4all.png")


# -- figure 6 ------------------------------------------------------------------------------------------------------
def fig_hydrogenation(lib, cache, outdir):
    import matplotlib.pyplot as plt

    um = np.linspace(3.0, 15.0, 6000)
    nu = 1e4 / um
    env = CELLS["V14 diffuse"]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6))
    for c, (lab, kw) in enumerate((("ladder only (default)", {}), ("with the deep states (F1)", {"deep_emission": True}))):
        pop = population(lib, cache, Params(), **kw)
        S = pop.spectra(env, nu)[0] * nu**2 / 1e4
        axes[0].plot(um, S, color=COL[c], lw=1.0, label=lab)
    axes[0].set_xlabel(r"$\lambda$ [$\mu$m]")
    axes[0].set_ylabel(r"$F_\lambda$ [cm$^{-1}$ s$^{-1}$ $\mu$m$^{-1}$]")
    axes[0].text(0.02, 0.90, LABELS[NAMES[0]] + r", V14 cell ($G_0$ 1.7)", transform=axes[0].transAxes)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    um2 = np.linspace(3.15, 3.65, 1500)
    nu2 = 1e4 / um2
    mol = lib[0]
    for c, (z, j) in enumerate(((0, 2), (0, 4), (1, 2), (1, 4))):
        sp = mol.species[z]
        f, e, sh = one_photon(sp, Params())
        S = bc.line_spectrum(f, e, nu2, *bc.SOURCED.constant_lines(f, mol.nc, z)) * nu2**2 / 1e4
        f2, a2 = P.superh_modes(sp.freqs_cm, P._einstein_a(sp, Params()), mol.nh, j, z)
        f3, e3, _ = one_photon(None, Params(), modes=(f2, a2))
        S2 = bc.line_spectrum(f3, e3, nu2, *bc.SOURCED.constant_lines(f3, mol.nc, z)) * nu2**2 / 1e4
        tag = rf"$Z={z}$, $N_{{H0}}+{j}$"
        axes[1].plot(um2, S / S.max(), color=COL[c], lw=1.0, ls="--")
        axes[1].plot(um2, S2 / S.max(), color=COL[c], lw=1.0, label=tag)
    axes[1].set_xlabel(r"$\lambda$ [$\mu$m]")
    axes[1].set_ylabel(r"$F_\lambda$ (parent's peak = 1)")
    axes[1].text(0.02, 0.90, r"coronene, one 10 eV photon; dashed: parent's modes", transform=axes[1].transAxes, fontsize=7)
    axes[1].legend(fontsize=7, frameon=False, loc="upper right")
    for ax in axes:
        ticks(ax)
    fig.tight_layout()
    save(fig, outdir / "hydrogenation.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--only", nargs="*", type=int, default=[1, 2, 3, 4, 6])
    ap.add_argument("--cache", default=None, help="Population cache_dir")
    ap.add_argument("--gpdr", nargs="+", default=None,
                    help="directories of the G-PDR pickles (figure 5), each DIR or DIR=LABEL (the commit); later ones win")
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    style()
    lib = library()
    cache = Path(a.cache) if a.cache else None
    if 1 in a.only:
        fig_conventions(lib, outdir)
    if 2 in a.only:
        fig_positions(lib, outdir)
    if 3 in a.only:
        fig_budget(lib, cache, outdir)
    if 4 in a.only:
        fig_ratios(lib, cache, outdir)
    if 5 in a.only and a.gpdr:
        fig_pdrs4all(a.gpdr, outdir)
    if 6 in a.only:
        fig_hydrogenation(lib, cache, outdir)


if __name__ == "__main__":
    main()
