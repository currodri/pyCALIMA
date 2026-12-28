#!/usr/bin/env python3
"""Figures of docs/physics/pah-photophysics/hydrogenation.md (the joint chain and the super-hydrogenated states), into
docs/_static/pah_photophysics/05b-joint-superh/.

1. superh_share.png: the super-hydrogenated share of C24H12, C54H18 and C96H24 against G0, joint chain, at n_H = 10^2 and
   10^4 cm^-3, with and without the old-star light, for the two chemistries ("andrews16" to N_H0 + 4, "deep" to + 8).
2. energetics.png: (a) the H-addition barrier of the n-th extra H, the code's against the calculations and the
   measurement; (b) the binding energy of the n-th extra H (the loss E0), the code's flat values against the
   calculations.
3. er_h2.png: the Eley-Rideal H2 and the photolytic H2 released per molecule against G0 / n_H (joint chain, "andrews16").
4. charge_given_nh.png: the anion and cation shares f(Z | N_H) of C24H12 (G0 = 0.3) and C54H18 (G0 = 2e3), each at its
   transition, in the joint chain with the Delta-SCF threshold shifts and with the intact molecule's thresholds at every N_H.

It also prints the numbers the page quotes. Every field is cut at 13.6 eV (the Draine field, with or without the
old-star light, which lies below 5 eV) and the library is three molecules, so it runs on the laptop (4 workers, 4 numba
threads, about 10 minutes). Conditions: T = 100 K and n_e = 1e-4 n_H (figures 1, 3), n_e = 0.1 sqrt(G0) (figure 4, as
05a).

    python diagnostics/pahchem/docs_figures/05b_joint_superh.py [--outdir DIR] [--only NAME ...]
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

REPO = Path(__file__).resolve().parents[3]
OUTDIR = REPO / "docs" / "_static" / "pah_photophysics" / "05b-joint-superh"

COL = ["#1f4e79", "#c0392b", "#e69f00", "#2e8b57", "#7f7f7f", "#8e44ad", "k"]
NAMES = ("C24H12 (18)", "C54H18 (37)", "C96H24 (108)")
LABELS = (r"C$_{24}$H$_{12}$", r"C$_{54}$H$_{18}$", r"C$_{96}$H$_{24}$")
JOINT = replace(Params(), hydrogen_chain="joint")
DEEP = replace(JOINT, superh_chemistry="deep", superh_levels=8)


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


def population(mols, params):
    return P.Population(mols, {"all": (1.0, 1e4)}, params=params,
                        cache_dir=_paths.get_model_data_dir() / "pahchem_population_basis")


def env_of(g0, n_h, optical_isrf, n_e=None):
    """Draine field (cut at 13.6 eV) plus ``optical_isrf`` times the old-star light, T = 100 K, n_e = 1e-4 n_H."""
    return Environment("x", g0, n_h, 1e-4 * n_h if n_e is None else n_e, 100.0, None, optical_isrf=optical_isrf)


# -- figure 1 ------------------------------------------------------------------------------------------------------
def fig_superh_share(pops, out):
    import matplotlib.pyplot as plt

    g0s = np.geomspace(1e-4, 10.0, 11)
    fig, axs = plt.subplots(2, 2, figsize=(11.0, 8.2), sharex=True, sharey=True, gridspec_kw={"wspace": 0.06, "hspace": 0.08})
    for r, (chem, pop) in enumerate(zip((r'andrews16 chemistry, $N_{\rm H,0}+4$', r'deep chemistry, $N_{\rm H,0}+8$'), pops)):
        for c, n_h in enumerate((1e2, 1e4)):
            ax = axs[r, c]
            for iso, ls, lw in ((1.0, "-", 2.1), (0.0, ":", 1.7)):
                sh = np.array([pop.hydrogenation_summary(env_of(g, n_h, iso))["superh"] for g in g0s])
                cap = np.array([pop.hydrogenation_summary(env_of(g, n_h, iso))["at_cap"] for g in g0s]) if iso == 1.0 else None
                for s in range(3):
                    ax.plot(g0s, sh[:, s], color=COL[s], ls=ls, lw=lw,
                            label=LABELS[s] if (r == 0 and c == 0 and iso == 1.0) else None)
                print(f"{chem} n_H {n_h:g} optical_isrf {iso:g}: super-H share at G0 {g0s[0]:.0e} / {g0s[len(g0s) // 2]:.0e} / "
                      f"{g0s[-1]:.0e}: " + "; ".join(f"{LABELS[s]} {sh[0, s]:.3f} / {sh[len(g0s) // 2, s]:.3f} / {sh[-1, s]:.3f}"
                                                      for s in range(3)))
                if cap is not None:
                    print("    at_cap max over G0 (C24, C54, C96): " + ", ".join(f"{cap[:, s].max():.3g}" for s in range(3)))
            ax.set(xscale="log", ylim=(-0.02, 1.02))
            ax.set_title(rf"{chem}, $n_{{\rm H}} = 10^{{{np.log10(n_h):.0f}}}$ cm$^{{-3}}$", fontsize=11)
            ticks(ax)
            if r == 1:
                ax.set_xlabel(r"$G_0$ (Habing units)")
            if c == 0:
                ax.set_ylabel(r"super-hydrogenated share $\sum_{N_{\rm H} > N_{\rm H,0}} f$")
    axs[0, 0].plot([], [], color="0.3", ls="-", lw=2.1, label="with old-star light")
    axs[0, 0].plot([], [], color="0.3", ls=":", lw=1.7, label="Draine field alone")
    legend(axs[0, 0], fontsize=9.5, loc="upper right")
    save(fig, out / "superh_share.png")


# -- figure 2 ------------------------------------------------------------------------------------------------------
def fig_energetics(out):
    import matplotlib.pyplot as plt

    n = np.arange(1, 15)                                  # the n-th extra H is the step j = n - 1 -> n
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.0, 4.9), gridspec_kw={"wspace": 0.22})
    deep = replace(Params(), superh_chemistry="deep")
    book = replace(Params(), superh_cation_kept="andrews16")
    for z, lab, col in ((0, "neutral", COL[0]), (1, "cation", COL[1])):
        bar_a = np.array([1e3 * P.superh_addition_barrier(k - 1, z, Params()) for k in n])
        bar_d = np.array([1e3 * P.superh_addition_barrier(k - 1, z, deep) for k in n])
        ax.plot(n[bar_d > 0], bar_d[bar_d > 0], "s", mfc="none", mec=col, ms=8.5, label=f"{lab}, \"deep\"")
        ax.plot(n[bar_a > 0], bar_a[bar_a > 0], "o", color=col, ms=5.2, label=f"{lab}, \"andrews16\" (default)")
    ax.errorbar([2, 4], [72, 43], yerr=[[6, 8], [6, 8]], fmt="D", color="k", ms=6, capsize=3,
                label="measured, coronene$^+$ (Boschman et al. 2012)")
    ax.plot([1, 3, 7], [60, 30, 20], "^", color=COL[0], mfc="white", ms=8, mew=1.4, label=r"DFT, coronene (Rauls \& Hornek\ae r 2008)")
    ax.plot([6, 12, 18], [110, 170, 320], "v", color=COL[1], mfc="white", ms=8, mew=1.4,
            label="DFT, coronene$^+$ magic steps (Cazaux et al. 2016)")
    ax.text(14.4, 205, "all other steps\nare barrierless", fontsize=9.5, ha="right", color="0.3")
    ax.set(xlim=(0.4, 14.6), ylim=(-8, 350), xlabel=r"extra H added, $n = N_{\rm H} - N_{\rm H,0}$ after the step",
           ylabel="addition barrier (meV)")
    ax.set_title("(a) barriers of the step to the $n$-th extra H", fontsize=12)
    legend(ax, fontsize=8.3, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ticks(ax)
    print("barriers [meV] n = 1 ... 8, neutral andrews16: ", [round(1e3 * P.superh_addition_barrier(k - 1, 0, Params())) for k in range(1, 9)],
          "cation default:", [round(1e3 * P.superh_addition_barrier(k - 1, 1, Params())) for k in range(1, 9)])
    # (b) the loss energy: the code's flat values, then the calculations
    nn = np.arange(1, 9)
    bx.axhline(1.40, color=COL[0], lw=2.0, label=r"code: anion and neutral, 1.40 eV")
    bx.axhline(1.55, color=COL[1], lw=2.0, label=r"code: cation, 1.55 eV")
    bx.plot(np.arange(1, 8), [2.7, 2.6, 2.1, 2.7, 2.5, 1.5, 2.4], "o", color=COL[1], mfc="white", ms=7, mew=1.4,
            label="DFT, coronene$^+$ (Reitsma et al. 2014)")
    bx.plot([1, 2, 7], [1.45, 3.25, 1.5], "^", color=COL[0], mfc="white", ms=8, mew=1.4, label=r"DFT, coronene (Rauls \& Hornek\ae r 2008)")
    bx.errorbar([5], [2.9], yerr=[[0.1], [0.1]], fmt="^", color=COL[0], mfc="white", ms=8, mew=1.4, capsize=3)
    bx.axhspan(1.95, 3.6, xmin=0.0, xmax=1.0, color=COL[1], alpha=0.10, lw=0)
    bx.text(8.4, 3.55, "Cazaux et al. (2016), coronene$^+$,\n1.95 to 3.6 eV", fontsize=9, ha="right", va="top", color=COL[1])
    bx.set(xlim=(0.4, 8.6), ylim=(0.8, 4.9), xlabel=r"extra H removed, the $n$-th", ylabel=r"binding energy $E_0$ (eV)")
    bx.set_title("(b) loss of an extra H", fontsize=12)
    legend(bx, fontsize=8.8, loc="upper left", ncol=1)
    ticks(bx)
    save(fig, out / "energetics.png")


# -- figure 3 ------------------------------------------------------------------------------------------------------
def fig_er(pop, out):
    import matplotlib.pyplot as plt

    ratio = np.geomspace(1e-6, 3.0, 17)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.0, 4.7), gridspec_kw={"wspace": 0.24})
    for n_h, ls in ((1e2, "-"), (1e4, "--")):
        er, ph = [], []
        for r in ratio:
            s = pop.hydrogenation_summary(env_of(r * n_h, n_h, 1.0))
            er.append(s["er"])
            ph.append(np.maximum(s["h2"] - s["er"], 0.0))
        er, ph = np.array(er), np.array(ph)
        for s in range(3):
            nm = rf"{LABELS[s]}, $n_{{\rm H}} = 10^{{{np.log10(n_h):.0f}}}$"
            ax.plot(ratio, np.maximum(er[:, s], 1e-30), color=COL[s], ls=ls, lw=2.0, label=nm)
            bx.plot(ratio, np.maximum(ph[:, s], 1e-30), color=COL[s], ls=ls, lw=2.0, label=nm)
            k, l = int(np.argmax(er[:, s])), int(np.argmax(ph[:, s]))
            print(f"{LABELS[s]}, n_H {n_h:g}: ER peaks at {er[k, s]:.3g} s^-1 (G0/n_H {ratio[k]:.2g}); photolytic H2 "
                  f"peaks at {ph[l, s]:.3g} s^-1 (G0/n_H {ratio[l]:.2g})")
    for a, t in ((ax, r"(a) Eley-Rideal H$_2$ (super-H states)"), (bx, r"(b) photolytic H$_2$ (H$_2$ loss)")):
        a.set(xscale="log", yscale="log", ylim=(1e-14, 1e-6), xlabel=r"$G_0/n_{\rm H}$ (cm$^3$)",
              ylabel=r"H$_2$ released per molecule (s$^{-1}$)")
        a.set_title(t, fontsize=12)
        ticks(a)
    legend(ax, fontsize=8.5, loc="upper right", ncol=2)
    save(fig, out / "er_h2.png")


# -- figure 4 ------------------------------------------------------------------------------------------------------
def fig_charge(mols, out):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.7), gridspec_kw={"wspace": 0.24})
    for ax, (k, g0) in zip(axs, ((0, 0.3), (1, 2e3))):
        env = Environment("x", g0, 100.0, 0.1 * np.sqrt(g0), 100.0, None, optical_isrf=0.0)
        nh0 = mols[k].nh
        for shifts, ls, lw in (("dft_ladder", "-", 2.2), ("none", "--", 1.6)):
            pop = population([mols[k]], replace(JOINT, threshold_shifts=shifts))
            (zs, F), = pop.joint_fractions(env)
            zs = np.asarray(zs)
            pn = F.sum(axis=0)
            ok = pn > 1e-10
            cond = F / np.maximum(pn, 1e-300)[None, :]
            nh = np.arange(F.shape[1])
            an, ca = cond[zs == -1].sum(axis=0), cond[zs > 0].sum(axis=0)
            ax.plot(nh[ok], an[ok], color=COL[1], ls=ls, lw=lw, marker="o", ms=3.8, label="anion" if (k == 0 and ls == "-") else None)
            ax.plot(nh[ok], ca[ok], color=COL[0], ls=ls, lw=lw, marker="s", ms=3.8, label="cation or higher" if (k == 0 and ls == "-") else None)
            summ = pop.hydrogenation_summary(env)
            print(f"{LABELS[k]} at G0 {g0:g}, thresholds {shifts}: f(N_H0) {summ['intact'][0]:.3f}, super-H "
                  f"{summ['superh'][0]:.4f}, <N_H>/N_H0 {summ['x'][0]:.3f}; anion share at N_H0 / N_H0-1 / N_H0-2 "
                  f"{an[nh0]:.3g} / {an[nh0 - 1]:.3g} / {an[nh0 - 2]:.3g}; cation share at N_H0 / N_H0+1 / N_H0-1 "
                  f"{ca[nh0]:.3g} / {ca[nh0 + 1]:.3g} / {ca[nh0 - 1]:.3g}")
        ax.axvline(nh0, color="0.5", ls=":", lw=1.0)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.set(yscale="log", ylim=(1e-5, 1.5), xlabel=r"$N_{\rm H}$", ylabel=r"$f(Z\,|\,N_{\rm H})$")
        ax.set_title(rf"({'ab'[k]}) {LABELS[k]}, $G_0 = {g0:g}$", fontsize=12)
        ticks(ax)
    axs[0].plot([], [], color="0.3", ls="-", lw=2.2, label="thresholds shifted with $N_{\\rm H}$ (default)")
    axs[0].plot([], [], color="0.3", ls="--", lw=1.6, label="intact thresholds at every $N_{\\rm H}$")
    legend(axs[0], fontsize=9, loc="lower left")
    save(fig, out / "charge_given_nh.png")


FIGURES = ("superh_share", "energetics", "er", "charge")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    ap.add_argument("--only", nargs="*", choices=FIGURES, default=FIGURES)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    style()
    mols = three(library()) if set(a.only) - {"energetics"} else []
    if "superh_share" in a.only:
        fig_superh_share([population(mols, JOINT), population(mols, DEEP)], a.outdir)
    if "energetics" in a.only:
        fig_energetics(a.outdir)
    if "er" in a.only:
        fig_er(population(mols, JOINT), a.outdir)
    if "charge" in a.only:
        fig_charge(mols, a.outdir)


if __name__ == "__main__":
    main()
