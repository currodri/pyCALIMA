#!/usr/bin/env python3
"""Figures of docs/physics/pah-photophysics/charge-balance.md, into docs/_static/pah_photophysics/04-charge-balance/.

1. cation_sticking.png: the cation sticking s(N_C) = k_rec / k_BT94 at 300 K, the measured points, the default fit,
   the comparison curves and Gatchell et al.'s modelled C60+.
2. attachment.png: the attachment fraction f and f s_e (300 K) against N_C, with the anchors.
3. pentacene_survival.png: the survival of hot pentacene^- against its internal energy, the model at three values of f
   against Iida et al. (2021).
4. charge_distribution.png: <Z> against psi for three sizes in a Draine field, and the charge fractions of C54H18.
5. anion_vs_nH.png: the anion fraction against n(H) in a dense cell, with and without associative detachment of the
   intact anion, with and without old-star light.
6. energy_budget.png: the power the charge balance moves between the gas, the molecule and the atom, per absorbed
   photon power, against psi, in a diffuse and a translucent cell.

It also prints the numbers the page quotes. Every field is cut at 13.6 eV and the library is three molecules, so it
runs in a few minutes on the laptop (one process, four numba threads).

    python diagnostics/pahchem/docs_figures/04_charge_balance.py [--outdir DIR] [--only NAME ...]
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pycalima import _paths
from pycalima._paths import get_external_data_path
from pycalima.pahchem import chemistry
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

REPO = Path(__file__).resolve().parents[3]
OUTDIR = REPO / "docs" / "_static" / "pah_photophysics" / "04-charge-balance"
sys.path.insert(0, str(REPO / "diagnostics" / "pahchem"))

COL = ["#1f4e79", "#c0392b", "#e69f00", "#2e8b57", "#7f7f7f", "#8e44ad", "k"]
NAMES = ("C24H12 (18)", "C54H18 (37)", "C96H24 (108)")
LABELS = (r"C$_{24}$H$_{12}$", r"C$_{54}$H$_{18}$", r"C$_{96}$H$_{24}$")
SIZE_COL = dict(zip(NAMES, COL[:3]))

#: e- + C60+ at 300 K [cm^3 s^-1], Gatchell+24 Table A.1 (a Landau-Zener model, not a measurement)
GATCHELL_C60 = 9.6e-6
#: anthracene attachment [cm^3 s^-1] at T [K], Moustefaoui+98 (CRESU, normalised to Canosa+94's flow tube at 300 K)
ANTHRACENE_LAB = {48: 1.7e-9, 75: 8.4e-10, 170: 2.6e-9, 300: 1.0e-9}
#: C60 attachment [cm^3 s^-1] at T [K], Viggiano+10 Table I (recommended averages), uncertain by a factor 3
C60_LAB = {400: 1.2e-6, 625: 8e-7}
C60_FACTOR = 3.0
C60_CAGE_CM = 3.54e-8
#: coronene f s_e from Denifl+05 (sigma 3.8e-16 cm^2 at 0 eV, ~4e-9 cm^3 s^-1) over pahchem's capture, within a factor 10
DENIFL_FSE, DENIFL_FACTOR = 0.005, 10.0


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
    kw.setdefault("fontsize", 10)
    ax.legend(frameon=False, **kw)


def save(fig, path):
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def library():
    return P.library_v400(cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")


def three(lib):
    by = {m.name: m for m in lib}
    return [by[n] for n in NAMES]


def population(mols, params=Params()):
    return P.Population(mols, {"all": (1.0, 1e4)}, params=params,
                        cache_dir=_paths.get_model_data_dir() / "pahchem_population_basis")


def psi_env(psi, g0=1.7, t=100.0, n_h=50.0, **kw):
    """The Draine-field cell with n_e set by psi = G0 sqrt(T) / n_e."""
    return Environment("psi", g0, n_h, g0 * np.sqrt(t) / psi, t, None, **kw)


# -- figure 1 ------------------------------------------------------------------------------------------------------
def fig_cation_sticking(out):
    import matplotlib.pyplot as plt
    import pandas as pd

    t = pd.read_csv(get_external_data_path("pahchem/pah_electron_recombination.csv"), comment="#")
    t = t[t.n_c >= 10].copy()
    t["s"] = t.k_cm3_s / [chemistry.electron_capture(n, 1, 300.0) for n in t.n_c]
    nc = np.geomspace(8.0, 300.0, 300)
    n_s, b, n = chemistry.lab_sticking_fit("cold")
    print(f"lab_cold: N_s {n_s:.2f}, b {b:.3f}, {n} points; lab_pahs {chemistry.lab_sticking_fit('pahs')}")
    for x in (16, 24, 30, 40, 54):
        print(f"  s({x}) = {float(chemistry.lab_sticking(x)):.3f}")
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    ax.axvspan(16.5, 300.0, color=COL[2], alpha=0.10, lw=0)
    ax.text(18, 1.35, "extrapolation", ha="left", fontsize=11, color="0.35")
    ax.plot(nc, chemistry.lab_sticking(nc, "cold"), color=COL[0], lw=2.2, label=r"default: photo-ion points fitted")
    ax.plot(nc, chemistry.lab_sticking(nc, "pahs"), color=COL[3], ls="-.", lw=1.6,
            label=r"every PAH point fitted (comparison)")
    ax.plot(nc, [P.wd01_capture_ratio(x, 1, 300.0) for x in nc], color=COL[2], ls=":", lw=2.0,
            label=r"graphite sphere of WD01 (comparison)")
    for meth, mk, fc, dx, lab in (("FlAPI", "o", "k", 1.0, "FlAPI photo-ions (fitted)"),
                                  ("FALP-MS", "o", "none", 0.96, "FALP-MS charge-transfer ions"),
                                  ("VENDAMS", "s", "none", 1.04, "VENDAMS charge-transfer ions")):
        q = t[t.method == meth]
        ax.errorbar(q.n_c * dx, q.s, yerr=[q.s - q.s / (1 + q.err_frac), q.s * q.err_frac], fmt=mk, mfc=fc, mec="k",
                    ecolor="k", ms=6, capsize=2, lw=1, label=lab)
    g = GATCHELL_C60 / chemistry.electron_capture(60, 1, 300.0)
    ax.plot([60], [g], "*", color=COL[1], ms=13, mec="k", mew=0.5, label=rf"C$_{{60}}^+$, Gatchell et al. model ({g:.2f})")
    ax.set(xscale="log", yscale="log", xlim=(8, 300), ylim=(0.02, 2.0), xlabel=r"$N_{\rm C}$",
           ylabel=r"cation sticking $s$ (300 K)")
    legend(ax, fontsize=9.5, loc="lower right")
    ticks(ax)
    save(fig, out / "cation_sticking.png")


# -- figure 2 ------------------------------------------------------------------------------------------------------
def fig_attachment(lib, out):
    import matplotlib.pyplot as plt

    p = Params()
    cal = P.calibrate_thresholds([m for m in lib if -1 in m.charges and m.nc <= 160], p)
    cor = next(m for m in cal if m.name == NAMES[0])
    cal = cal[::3]
    nc = np.geomspace(6.0, 300.0, 200)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"wspace": 0.28})
    for a in (ax, bx):
        a.axvspan(24.0, 60.0, color="0.93", zorder=0)
    ax.text(np.sqrt(24.0 * 60.0), 7e-4, "no data", ha="center", fontsize=10, color="0.4")
    bx.text(np.sqrt(24.0 * 60.0), 7e-5, "no data", ha="center", fontsize=10, color="0.4")
    # (a) f
    ax.loglog(nc, [P.attachment_fraction(SimpleNamespace(nc=x), p) for x in nc], color=COL[0], lw=2.2,
              label=r"size logistic (default)")
    fe = np.array([P.attachment_fraction(m, Params(attachment_model="ea")) for m in cal])
    ax.scatter([m.nc for m in cal], fe, s=7, color=COL[2], alpha=0.55, lw=0, label=r"EA logistic (comparison)")
    fa = [k / chemistry.electron_capture(14, 0, x) for x, k in ANTHRACENE_LAB.items()]
    g = np.sqrt(min(fa) * max(fa))
    ax.errorbar([14], [g], yerr=[[g - min(fa)], [max(fa) - g]], fmt="s", color="k", mfc="none", ms=7, capsize=3,
                lw=1.2, label=r"anthracene, flow tubes")
    for x, mk in ((400, "o"), (625, "s")):
        k = C60_LAB[x]
        f = k / chemistry.electron_capture(60, 0, x)
        cage = k / chemistry.electron_capture(60, 0, x, disc_factor=1.0, radius_cm=C60_CAGE_CM)
        dx = 0.96 if x == 400 else 1.04
        ax.errorbar([60 * dx], [f], yerr=[[f - f / C60_FACTOR], [f * (C60_FACTOR - 1)]], fmt=mk, color="k", ms=7,
                    capsize=3, lw=1.2, label=rf"C$_{{60}}$, {x} K" + (r" (factor 3)" if x == 400 else ""))
        ax.plot([60 * dx], [cage], mk, mfc="none", mec="k", ms=7, label=r"C$_{60}$, cage radius" if x == 400 else None)
        print(f"C60 at {x} K: f {f:.2f}, with the cage radius and a sphere {cage:.2f}")
    f_lo, f_hi = 0.0088, 0.081
    ax.plot([22, 22], [f_lo, f_hi], color=COL[3], lw=5, solid_capstyle="butt", label=r"pentacene$^-$, Iida et al.")
    ax.set(xlim=(5.0, 300.0), ylim=(5e-4, 4.0), xlabel=r"$N_{\rm C}$", ylabel=r"attachment fraction $f$")
    # (b) f s_e
    fs = np.array([P.attachment_sticking(m, 300.0, p) for m in cal])
    bx.scatter([m.nc for m in cal], fs, s=7, color=COL[0], alpha=0.6, lw=0, label=r"library anions, defaults (300 K)")
    bx.errorbar([24], [DENIFL_FSE], yerr=[[DENIFL_FSE * (1 - 1 / DENIFL_FACTOR)], [DENIFL_FSE * (DENIFL_FACTOR - 1)]],
                fmt="D", color="k", ms=7, capsize=3, lw=1.2, label=r"coronene, Denifl et al. (factor 10)")
    bx.plot([24], [P.attachment_sticking(cor, 300.0, p)], "D", mfc="none", mec=COL[0], mew=1.5, ms=8,
            label=r"coronene, model")
    print(f"coronene f s_e(300 K): model {P.attachment_sticking(cor, 300.0, p):.3g}")
    for lo, hi in ((14, 24), (40, 120)):
        q = [(m.nc >= lo) & (m.nc <= hi) for m in cal]
        q = np.array(q)
        if q.any():
            print(f"  f s_e at N_C {lo}-{hi}: {q.sum()} anions, median {np.median(fs[q]):.3g}")
    bx.set(xscale="log", yscale="log", xlim=(5.0, 300.0), ylim=(5e-5, 4.0), xlabel=r"$N_{\rm C}$",
           ylabel=r"$f\,s_e$, the factor on the capture rate")
    ax.set_title("(a) share of captures that form the anion", fontsize=12)
    bx.set_title(r"(b) the same times the survival $s_e$", fontsize=12)
    for a in (ax, bx):
        legend(a, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
        ticks(a)
    save(fig, out / "attachment.png")


# -- figure 3 ------------------------------------------------------------------------------------------------------
def fig_pentacene(out):
    import matplotlib.pyplot as plt

    import check_iida21_pentacene as I

    mol = I.pentacene()
    res = I.run(mol)
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    ax.plot(I.IIDA_SURVIVAL[:, 0], I.IIDA_SURVIVAL[:, 1], "k-", lw=2.4, label=r"Iida et al. (2021)")
    colours = {"f = 1": COL[3], "default (size)": COL[0], '"ea" logistic': COL[2]}
    names = {"f = 1": r"$f = 1$", "default (size)": r"default $f = 0.0033$", '"ea" logistic': r"EA logistic, $f = 0.049$"}
    for label, ls in (("neutral modes", "-"), ("cation modes", "--")):
        r = res[label]
        for fl, c in colours.items():
            ax.plot(I.E_EV, r["surv"][fl], color=c, ls=ls, lw=1.8, label=names[fl] if ls == "-" else None)
        print(label, {fl: round(r["half"][fl], 2) for fl in colours}, "f for Iida's half point", round(r["f_iida"], 4))
    ax.plot([], [], color="0.4", ls="-", label=r"neutral's modes")
    ax.plot([], [], color="0.4", ls="--", label=r"cation's modes")
    ax.set(xlim=(1.4, 3.6), ylim=(-0.02, 1.05), xlabel=r"internal energy of the anion (eV)",
           ylabel=r"survival against detachment")
    legend(ax, fontsize=10, loc="upper right")
    ticks(ax)
    save(fig, out / "pentacene_survival.png")


# -- figure 4 ------------------------------------------------------------------------------------------------------
def fig_charge_distribution(mols, out):
    import matplotlib.pyplot as plt

    pop = population(mols)
    zs = np.array(pop.zs, dtype=float)
    psi = np.geomspace(10.0, 1e6, 26)
    runs = {t: np.array([pop.charge_matrix(psi_env(x, t=t)) for x in psi]) for t in (100.0, 20.0, 1000.0)}
    f = runs[100.0]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.0, 4.7), gridspec_kw={"wspace": 0.22})
    for s, (m, lab) in enumerate(zip(mols, LABELS)):
        ax.plot(psi, f[:, s] @ zs, color=COL[s], lw=2.2, label=lab)
    for t, ls in ((20.0, ":"), (1000.0, "--")):
        ax.plot(psi, runs[t][:, 1] @ zs, color=COL[1], ls=ls, lw=1.5)
    ax.plot([], [], color=COL[1], ls=":", lw=1.5, label=r"C$_{54}$H$_{18}$, 20 K")
    ax.plot([], [], color=COL[1], ls="--", lw=1.5, label=r"C$_{54}$H$_{18}$, 1000 K")
    ax.axhline(0.0, color="0.7", lw=0.8, zorder=0)
    ax.set(xscale="log", xlim=(10, 1e6), xlabel=r"$\psi = G_0\sqrt{T}/n_e$ (K$^{1/2}$ cm$^3$)",
           ylabel=r"mean charge $\langle Z\rangle$")
    ax.set_title(r"(a) three sizes at 100 K", fontsize=12)
    legend(ax, fontsize=10, loc="upper left")
    ticks(ax)
    for z, c in ((-1, COL[5]), (0, COL[0]), (1, COL[1]), (2, COL[2]), (3, COL[3])):
        i = list(zs).index(z)
        bx.plot(psi, f[:, 1, i], color=c, lw=2.0, label=f"$Z = {z:+d}$" if z else "$Z = 0$")
    bx.set(xscale="log", xlim=(10, 1e6), ylim=(0, 1.02), xlabel=r"$\psi = G_0\sqrt{T}/n_e$ (K$^{1/2}$ cm$^3$)",
           ylabel=r"fraction of C$_{54}$H$_{18}$")
    bx.set_title(r"(b) the charge states of C$_{54}$H$_{18}$", fontsize=12)
    legend(bx, fontsize=10, loc="upper right")
    ticks(bx)
    for s, lab in enumerate(NAMES):
        zb = f[:, s] @ zs
        up = np.flatnonzero((zb[:-1] < 0) & (zb[1:] >= 0))
        psi0 = float(np.exp(np.interp(0.0, zb[up[0]:up[0] + 2], np.log(psi[up[0]:up[0] + 2])))) if up.size else float("nan")
        print(f"{lab}: <Z> = 0 at psi {psi0:.3g}; <Z> at psi 1e3, 1e4, 1e5: "
              f"{[round(float(np.interp(x, psi, zb)), 3) for x in (1e3, 1e4, 1e5)]}")
    d = max(abs(runs[t][:, 1] @ zs - f[:, 1] @ zs).max() for t in (20.0, 1000.0))
    print(f"C54H18 <Z> at 20 and 1000 K against 100 K: largest difference {d:.3f}")
    save(fig, out / "charge_distribution.png")


# -- figure 5 ------------------------------------------------------------------------------------------------------
def fig_anion_vs_nh(mols, out):
    import matplotlib.pyplot as plt

    pops = {k: population(mols, Params(associative_detachment=k)) for k in ("dehydrogenated", "all")}
    nh = np.logspace(-2, 4, 25)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, opt in zip(axes, (1.0, 0.0)):
        res, kdet = {}, None
        for k, pop in pops.items():
            rows = []
            for x in nh:
                env = Environment("dense", 1e-3, x, 1e-3, 10.0, None, optical_isrf=opt)
                rows.append(pop.charge_matrix(env)[:, 0])
                if kdet is None:
                    kdet = env.g0 * pop._k_up(P.field_shape(env))[:, 0]
            res[k] = np.array(rows)
        cross = kdet / P.ASSOCIATIVE_DETACHMENT
        for s, lab in enumerate(LABELS):
            ax.loglog(nh, np.maximum(res["dehydrogenated"][:, s], 1e-9), color=COL[s], lw=2.2,
                      label=f"{lab}, default" if opt == 1.0 else None)
            ax.loglog(nh, np.maximum(res["all"][:, s], 1e-9), color=COL[s], lw=1.6, ls="--",
                      label=f"{lab}, every anion" if opt == 1.0 else None)
            ax.axvline(cross[s], color=COL[s], lw=0.8, ls=":")
        print(f"old stars {opt:.0f}: photodetachment {np.array2string(kdet, precision=3)} s^-1; crossover n(H) "
              f"{np.array2string(cross, precision=3)} cm^-3")
        for i in (0, 12, 24):
            print(f"  n(H) {nh[i]:8.3g}: default {np.array2string(res['dehydrogenated'][i], precision=3)}; "
                  f"every anion {np.array2string(res['all'][i], precision=3)}")
        ax.set_title("with old-star light" if opt else "without old-star light", fontsize=12)
        ax.set_xlabel(r"$n({\rm H})$ (cm$^{-3}$)")
        ax.set_ylim(1e-6, 1.6)
        ticks(ax)
    axes[0].set_ylabel(r"anion fraction $f(Z=-1)$")
    h, lab = axes[0].get_legend_handles_labels()
    legend(axes[1], handles=h, labels=lab, fontsize=9.5, loc="lower left")
    save(fig, out / "anion_vs_nH.png")


# -- figure 6 ------------------------------------------------------------------------------------------------------
def fig_energy(mols, out):
    import matplotlib.pyplot as plt

    import check_ion_reaction_energy as B

    cells = {"diffuse cloud": B.CELLS["V14 diffuse"], "translucent cloud": B.CELLS["translucent"]}
    sweeps = {"diffuse cloud": np.logspace(1.5, 5, 13), "translucent cloud": np.logspace(0.5, 4, 13)}
    pop = population(mols[1:2])
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (cell, env) in zip(axes, cells.items()):
        rows = [B.budget(pop, B.at_psi(env, x)) for x in sweeps[cell]]
        q = lambda k: np.array([r[k][0] / r["absorbed"][0] for r in rows])      # noqa: E731
        psi = sweeps[cell]
        ax.plot(psi, q("pe"), color=COL[3], lw=2.0, label=r"photoelectric heating $\Gamma_{\rm pe}$ (gas gains)")
        ax.plot(psi, q("cool"), color=COL[4], lw=2.0, ls="-.", label=r"recombination cooling $\Lambda_{\rm rec}$ (gas loses)")
        ax.plot(psi, q("rec"), color=COL[0], lw=2.0, label=r"recombination deposit, IP $+ E_k$ (molecule)")
        ax.plot(psi, q("ct_dep"), color=COL[1], lw=2.0, label=r"charge transfer, deposited (molecule)")
        ax.plot(psi, q("mn"), color=COL[5], lw=1.8, ls="--", label=r"mutual neutralisation (atom, not deposited)")
        cell_psi = env.g0 * np.sqrt(env.temperature_k) / env.n_e
        ax.axvline(cell_psi, color="0.75", lw=1, ls=":", zorder=0)
        ax.set(xscale="log", yscale="log", ylim=(1e-6, 3.0), xlabel=r"$\psi = G_0\sqrt{T}/n_e$ (K$^{1/2}$ cm$^3$)")
        ax.set_title(f"{cell} (dotted: its own $\\psi$)", fontsize=12)
        ticks(ax)
        k = int(np.argmin(abs(np.log(psi / cell_psi))))
        print(f"{cell}, C54H18 at psi {psi[k]:.3g}: " + ", ".join(f"{n} {q(n)[k]:.3g}" for n in ("pe", "cool", "rec", "ct_dep", "mn")))
    axes[0].set_ylabel(r"power / absorbed photon power, C$_{54}$H$_{18}$")
    legend(axes[0], fontsize=9, loc="lower left")
    save(fig, out / "energy_budget.png")


FIGS = ("cation_sticking", "attachment", "pentacene_survival", "charge_distribution", "anion_vs_nH", "energy_budget")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    ap.add_argument("--only", nargs="*", choices=FIGS, default=FIGS)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    style()
    lib = library()
    mols = three(lib)
    if "cation_sticking" in args.only:
        fig_cation_sticking(args.outdir)
    if "attachment" in args.only:
        fig_attachment(lib, args.outdir)
    if "pentacene_survival" in args.only:
        fig_pentacene(args.outdir)
    if "charge_distribution" in args.only:
        fig_charge_distribution(mols, args.outdir)
    if "anion_vs_nH" in args.only:
        fig_anion_vs_nh(mols, args.outdir)
    if "energy_budget" in args.only:
        fig_energy(mols, args.outdir)


if __name__ == "__main__":
    main()
