#!/usr/bin/env python3
"""Figures of docs/physics/pah-photophysics/molecules-cascade.md, into docs/_static/pah_photophysics/01-molecules-cascade/.

1. census.png: the library's molecules by size, stacked by the highest charge PAHdb computed for them.
2. temperature.png: microcanonical and canonical temperature against internal energy (C24H12, C54H18).
3. cascade.png: k_IR(E), k_RF(E) and the H-loss rate of coronene+ (PAHdb v4.00 modes, Malloci+07 levels), and the
   mean internal energy against time after a 10 eV absorption, with and without RF.
4. rf_storage_ring.png: k_RF(E) of tetracene+ and anthracene+ against the storage-ring rates.
5. qc.png: two PAHdb v4.00 spectra the data QC drops, with their outlier modes.

It also prints the numbers the page quotes (census, RF model / measured). Runs in about two minutes on the laptop.

    python diagnostics/pahchem/docs_figures/01_molecules_cascade.py [--outdir DIR]
"""
import argparse
import re
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.pahchem import ames_suite, dos, energy_me, population, uvlib
from pycalima.pahchem import photo
from pycalima.pahchem.baseline import Params

REPO = Path(__file__).resolve().parents[3]
OUTDIR = REPO / "docs" / "_static" / "pah_photophysics" / "01-molecules-cascade"
#: measured RF rates [s^-1] at internal energy [eV]: Bernard+23 Table 3 (tetracene+, iterated), Martin+13 (anthracene+)
MEASURED = {"C18H12": ("tetracene", [(7.0, 139.0), (7.4, 217.0), (8.0, 391.0), (8.2, 466.0), (8.6, 648.0), (9.0, 874.0),
                                    (9.4, 1150.0)], "Bernard+23"),
            "C14H10": ("anthracene", [(6.6, 120.0), (6.7, 200.0), (6.8, 250.0)], "Martin+13")}
C_IR, C_RF, C_H, C_DATA, C_ALT = "#1f4e79", "#c0392b", "#7f7f7f", "k", "#e69f00"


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


def legend(ax, **kw):
    ax.legend(frameon=False, fontsize=11, **kw)


def records():
    return ames_suite.xml_index(ames_suite.xml_path("pahdb-theoretical-v4-00"),
                                _paths.get_model_data_dir() / "pahchem_pahdb_index")


# -- figure 1 ------------------------------------------------------------------------------------------------------
def fig_census(lib, out):
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    top = {z: np.array([m.nc for m in lib if max(m.species) == z]) for z in (1, 2, 3)}
    print("census: molecules by highest computed charge", {z: len(v) for z, v in top.items()})
    bins = np.geomspace(21, 270, 25)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.hist([top[1], top[2], top[3]], bins=bins, stacked=True, color=["#9ecae1", C_IR, C_RF],
            label=["highest charge $+1$", "highest charge $+2$", "highest charge $+3$"])
    ax.set_xscale("log")
    ax.set_xlabel(r"carbon atoms $N_{\rm C}$", fontsize=15)
    ax.set_ylabel("molecules per bin", fontsize=15)
    ax.set_xticks([25, 50, 100, 200])
    ax.set_xticklabels(["25", "50", "100", "200"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ticks(ax)
    legend(ax, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "census.png", dpi=200)
    plt.close(fig)


# -- figure 2 ------------------------------------------------------------------------------------------------------
def fig_temperature(lib, out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    by = {m.name: m for m in lib}
    for (name, label), col in zip((("C24H12 (18)", r"C$_{24}$H$_{12}$"), ("C54H18 (37)", r"C$_{54}$H$_{18}$")), (C_IR, C_RF)):
        f = by[name].species[0].freqs_cm
        top = 20.0 * dos.CM_PER_EV
        beta = dos.count_tilt(f, top + 200.0)
        E, counts = dos.beyer_swinehart(f, top + 200.0, beta=beta)
        lr = dos.smoothed_log_density(E, counts, 200.0, beta)
        t_mic = dos.microcanonical_temperature(E, lr)
        e_ev = E / dos.CM_PER_EV
        sel = (e_ev > 0.5) & (e_ev < 20.0)
        t_can = dos.canonical_temperature(f, E[sel])
        ax.plot(e_ev[sel], t_mic[sel], color=col, lw=1.8, label=f"{label}, microcanonical")
        ax.plot(e_ev[sel], t_can, color=col, lw=1.8, ls="--", label=f"{label}, canonical")
        j = np.argmin(np.abs(e_ev[sel] - 10.0))
        print(f"temperature {name}: T_micro(10 eV) {t_mic[sel][j]:.0f} K, T_can(10 eV) {t_can[j]:.0f} K")
        for e0 in (1.0, 2.0, 5.0):
            j = np.argmin(np.abs(e_ev[sel] - e0))
            print(f"    {e0} eV: T_micro / T_can = {t_mic[sel][j] / t_can[j]:.3f}")
    ax.set_xlabel(r"internal energy $E$ (eV)", fontsize=15)
    ax.set_ylabel(r"temperature (K)", fontsize=15)
    ax.set_xlim(0.5, 20)
    ticks(ax)
    legend(ax, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "temperature.png", dpi=200)
    plt.close(fig)


# -- figure 3 ------------------------------------------------------------------------------------------------------
def fig_cascade(lib, out):
    import matplotlib.pyplot as plt
    from scipy.integrate import solve_ivp

    sp = {m.name: m for m in lib}["C24H12 (18)"].species[1]
    p = Params()
    levels = tuple((e * dos.CM_PER_EV, f) for e, f in photo.malloci_rf_levels("coronene", 1))
    print("cascade: coronene+ RF levels (eV, f):", [(round(e / dos.CM_PER_EV, 2), round(f, 4)) for e, f in levels])
    cm = energy_me.CascadeModel(sp.freqs_cm, sp.einstein_a, 16.0 * dos.CM_PER_EV, 50.0, electronic=levels)
    e_ev = cm.energy_cm / dos.CM_PER_EV
    k_rf = cm.k_modes[cm.n_ir:].sum(axis=0)
    k_ir = cm.k_ir - k_rf
    top = cm.energy_cm[-1] + 200.0
    beta = dos.count_tilt(sp.freqs_cm, top)
    E, counts = dos.beyer_swinehart(sp.freqs_cm, top, beta=beta)
    pick = np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)
    k_h = population._h_loss_rate(sp.freqs_cm, E, counts, pick, sp.nh, p.h_even, p.h_odd, beta)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.6))
    sel = e_ev >= 2.0
    a.semilogy(e_ev[sel], k_ir[sel], color=C_IR, lw=1.8, label="IR")
    a.semilogy(e_ev[sel], k_rf[sel], color=C_RF, lw=1.8, label="recurrent fluorescence")
    a.semilogy(e_ev[sel], np.where(k_h[sel] > 0, k_h[sel], np.nan), color=C_H, lw=1.8, ls="--", label="H loss")
    a.set_ylim(1e-2, 1e7)
    a.set_xlabel(r"internal energy $E$ (eV)", fontsize=14)
    a.set_ylabel(r"rate (s$^{-1}$)", fontsize=14)
    a.set_xlim(2, 16)
    a.text(0.05, 0.95, r"(a) C$_{24}$H$_{12}^{+}$", transform=a.transAxes, va="top", fontsize=12)
    ticks(a)
    legend(a, loc="upper left", bbox_to_anchor=(0.0, 0.86))

    def mean_energy(rate_modes):                      # dE/dt = -sum_i h nu_i k_i(E): continuous cooling, no dissociation
        power = rate_modes.T @ cm.freqs_cm[:rate_modes.shape[0]]
        f = lambda t, y: -np.interp(y[0], cm.energy_cm, power)
        t = np.geomspace(1e-4, 3e1, 200)
        sol = solve_ivp(f, (0, t[-1]), [10.0 * dos.CM_PER_EV], t_eval=t, rtol=1e-8, atol=1e-3, method="LSODA")
        return sol.t, sol.y[0] / dos.CM_PER_EV
    t1, e1 = mean_energy(cm.k_modes[:cm.n_ir])
    t2, e2 = mean_energy(cm.k_modes)
    b.loglog(t1, e1, color=C_IR, lw=1.8, label="IR only")
    b.loglog(t2, e2, color=C_RF, lw=1.8, label="IR and RF")
    b.set_ylim(0.3, 12)
    b.set_xlabel(r"time after absorption (s)", fontsize=14)
    b.set_ylabel(r"mean internal energy (eV)", fontsize=14)
    b.text(0.05, 0.05, "(b) from 10 eV, no dissociation", transform=b.transAxes, va="bottom", fontsize=12)
    ticks(b)
    legend(b, loc="upper right")
    for tt, ee, lab in ((t1, e1, "IR only"), (t2, e2, "IR and RF")):
        print(f"cascade: time to cool 10 -> 2 eV, {lab}: {np.interp(-2.0, -ee, tt):.3g} s")
    for e0 in (4, 6, 8, 10):
        j = int(round(e0 * dos.CM_PER_EV / cm.de_cm))
        print(f"cascade: E {e0} eV: k_IR {k_ir[j]:.3g}, k_RF {k_rf[j]:.3g}, k_H {k_h[j]:.3g} s^-1")
    fig.tight_layout()
    fig.savefig(out / "cascade.png", dpi=200)
    plt.close(fig)


# -- figure 4 ------------------------------------------------------------------------------------------------------
def v400_species(formula, z, edges, recs):
    hits = [r for r in recs if r["pure_ch"] and r["charge"] == z and re.sub(r"[+-]\d*$", "", r["formula"]) == formula
            and all(r[f"n_{k}"] == v for k, v in edges.items())]
    r = min(hits, key=lambda r: r["uid"])
    return ames_suite.species_from_record(r, f"PAHdb v4.00 UID {r['uid']}"), r["uid"]


def k_rf_ir(sp, levels, e_ev, e_max_ev=12.0, de_cm=50.0):
    lv = [(e * dos.CM_PER_EV, f) for e, f in levels]
    cm = energy_me.CascadeModel(sp.freqs_cm, sp.einstein_a, e_max_ev * dos.CM_PER_EV, de_cm, electronic=lv)
    j = np.rint(np.asarray(e_ev) * dos.CM_PER_EV / de_cm).astype(int)
    k_rf = cm.k_modes[cm.n_ir:].sum(axis=0)
    return k_rf[j], (cm.k_ir - k_rf)[j]


def uvlib_levels(nc, z):
    e = uvlib.library()["energy_ev"]
    e = e[e <= 3.3]
    return tuple(photo.rf_levels_from_cross_section(e, nc * uvlib.per_carbon(nc, z, e, structure="mixed")))


def fig_rf(recs, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6))
    grid = np.arange(5.0, 11.01, 0.1)
    for ax, (formula, (name, pts, ref)), lab, sub in zip(
            axes, MEASURED.items(), (r"(a) tetracene$^{+}$", r"(b) anthracene$^{+}$"), (r"Bernard+23", r"Martin+13")):
        edges = {"solo": 2, "duo": 0, "quartet": 8} if formula == "C14H10" else {"solo": 4, "duo": 0, "quartet": 8}
        sp, uid = v400_species(formula, 1, edges, recs)
        e_m = np.array([q[0] for q in pts])
        k_m = np.array([q[1] for q in pts])
        mal = tuple(photo.malloci_rf_levels(name, 1))
        k_mal, _ = k_rf_ir(sp, mal, grid)
        k_at, _ = k_rf_ir(sp, mal, e_m)
        _, k_ir = k_rf_ir(sp, mal, grid)
        k_uv, _ = k_rf_ir(sp, uvlib_levels(sp.nc, 1), grid)
        r = k_at / k_m
        print(f"RF {name}+ (UID {uid}, {ref}): Malloci levels {[(round(e, 2), round(f, 4)) for e, f in mal]}; "
              f"model/measured {r.min():.2f}-{r.max():.2f}, median {np.median(r):.2f}")
        for e, km, kk in zip(e_m, k_m, k_at):
            print(f"    {e:.1f} eV: measured {km:.0f}, model {kk:.0f} s^-1")
        ax.semilogy(grid, k_mal, color=C_RF, lw=1.8, label="RF, Malloci+07 levels")
        ax.semilogy(grid, k_uv, color=C_ALT, lw=1.8, ls="--", label="RF, TD-DFT library levels")
        ax.semilogy(grid, k_ir, color=C_IR, lw=1.8, label="IR")
        ax.plot(e_m, k_m, "o", color=C_DATA, ms=5, label=sub)
        ax.set_xlabel(r"internal energy $E$ (eV)", fontsize=14)
        ax.text(0.05, 0.95, lab, transform=ax.transAxes, va="top", fontsize=12)
        ax.set_ylim(1.0, 3e4)
        ticks(ax)
    axes[0].set_ylabel(r"rate (s$^{-1}$)", fontsize=14)
    legend(axes[0], loc="lower right")
    legend(axes[1], loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "rf_storage_ring.png", dpi=200)
    plt.close(fig)


# -- figure 5 ------------------------------------------------------------------------------------------------------
def fig_qc(recs, out):
    import matplotlib.pyplot as plt

    by = {r["uid"]: r for r in recs}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True)
    for ax, uid, lab in zip(axes, (6536, 566), (r"(a) C$_{84}$H$_{24}^{+}$", r"(b) C$_{98}$H$_{28}^{+}$")):
        r = by[uid]
        f, inten = np.asarray(r["freqs_cm"]), np.asarray(r["intensity"])
        worst = int(np.argmax(f)) if f.max() >= population.QC_MAX_FREQ_CM else int(np.argmax(inten))
        ax.vlines(f, 1e-3, inten, color=C_IR, lw=0.8)
        ax.plot(f[worst], inten[worst], "o", color=C_RF, ms=6)
        ax.axhline(population.QC_GIANT_KM_MOL, color=C_H, lw=1.0, ls="--")
        ax.axvline(population.QC_MAX_FREQ_CM, color=C_H, lw=1.0, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(1e-2, 2e6)
        ax.set_xlim(0, 4600)
        ax.set_xlabel(r"wavenumber (cm$^{-1}$)", fontsize=14)
        ax.text(0.05, 0.95, lab, transform=ax.transAxes, va="top", fontsize=12)
        print(f"qc UID {uid}: {population.qc_reason(r)}")
        ticks(ax)
    axes[0].set_ylabel(r"intensity (km mol$^{-1}$)", fontsize=14)
    axes[0].text(150, 2.4e4, r"$2\times10^{4}$ km mol$^{-1}$", fontsize=10, va="bottom", color=C_H)
    axes[1].text(3250, 3e-2, r"3300 cm$^{-1}$", fontsize=10, ha="right", color=C_H)
    fig.tight_layout()
    fig.savefig(out / "qc.png", dpi=200)
    plt.close(fig)


def print_tables(recs, lib):
    import collections

    for sup in (False, True):
        l = population.library_v400(recs, include_superh=sup)
        c = collections.Counter(z for m in l for z in m.species)
        print(f"census include_superh={sup}: {len(l)} molecules, states by charge {sorted(c.items())}, "
              f"N_C {min(m.nc for m in l)}-{max(m.nc for m in l)}, odd N_H {sum(m.nh % 2 for m in l)}")
    print("QC table:")
    by = {r["uid"]: r for r in recs}
    for uid, why in sorted(population.V400_QC_DROPPED.items()):
        r = by[uid]
        print(f"  {uid}\t{r['formula']}\t{why}")
    print("C52H18 10470:", by[10470]["formula"], by[10470]["charge"], float(np.max(by[10470]["intensity"])),
          float(np.asarray(by[10470]["freqs_cm"])[np.argmax(by[10470]["intensity"])]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    style()
    recs = records()
    lib = population.library_v400(recs)
    print_tables(recs, lib)
    fig_census(lib, args.outdir)
    fig_temperature(lib, args.outdir)
    fig_cascade(lib, args.outdir)
    fig_rf(recs, args.outdir)
    fig_qc(recs, args.outdir)


if __name__ == "__main__":
    main()
