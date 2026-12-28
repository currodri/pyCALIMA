#!/usr/bin/env python3
"""Figures of docs/physics/pah-photophysics/absorption.md, into docs/_static/pah_photophysics/02-fields-absorption/.

1. fields.png: the radiation-field shapes at G0 = 1 (energy flux per logarithmic energy interval).
2. sigma.png: sigma per C of C54 by charge, 0.5-30 eV and 10 eV-10 keV (the library's EUV and X-ray part).
3. band_positions.png: calculated minus measured neutral band positions (TD-LDA and the default +0.4 eV), and the
   shift's effect on the neutral C54 spectrum.
4. sub1ev.png: sigma below 5 eV by charge, and the share of the absorbed energy below 1 eV against stellar temperature.
5. rf_levels.png: sigma per C of C24H12+ and C54H18+ below 3.5 eV, the library's compact spectrum against Malloci et
   al. (2007), with the levels read off each.

It also prints the numbers the page quotes. Runs in about a minute on the laptop.

    python diagnostics/pahchem/docs_figures/02_fields_absorption.py [--outdir DIR]
"""
import argparse
from pathlib import Path

import numpy as np

from pycalima.pahchem import fields, malloci2007, photo, uvlib

REPO = Path(__file__).resolve().parents[3]
OUTDIR = REPO / "docs" / "_static" / "pah_photophysics" / "02-fields-absorption"
COL = ["#1f4e79", "#c0392b", "#e69f00", "#2e8b57", "#7f7f7f", "#8e44ad", "k"]
CHARGE_COL = {-1: "#8e44ad", 0: "#1f4e79", 1: "#c0392b", 2: "#e69f00"}
#: measured neutral bands: (molecule, band, measured [eV, gas or gas-corrected], TD-LDA position [eV])
BANDS = (("pyrene", "S$_2$", 3.98, 3.38), ("pyrene", "S$_3$", 4.81, 4.15), ("pyrene", "5.3 eV band", 5.48, 5.03),
         ("ovalene", "S$_1$", 2.505, 2.40), ("ovalene", "327 nm band", 3.792 * 1.0025, 3.29),
         ("ovalene", "216 nm band", 5.745 * 1.0025, 5.50), ("HBC", "S$_1$", 2.86, 2.46))
SHIFT_EV = 0.4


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
    kw.setdefault("fontsize", 11)
    ax.legend(frameon=False, **kw)


def zlab(z):
    return f"$Z = {z:+d}$" if z else "$Z = 0$"


def save(fig, path):
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


# -- figure 1 ------------------------------------------------------------------------------------------------------
def fig_fields(out):
    import matplotlib.pyplot as plt

    E = np.geomspace(0.5, 100.0, 1500)
    shapes = [
        ("Draine (1978)", fields.draine1978(1.0, e_min=0.5), "-", COL[0]),
        ("Draine + old stars", fields.draine1978(1.0, e_min=0.5, old_stars=1.0), "-", COL[1]),
        ("Mathis et al. (1983)", fields.mathis1983(1.0), "--", COL[2]),
        ("Kurucz 10 000 K", fields.kurucz(10000, 1.0, e_min=0.5), "-", COL[3]),
        ("Kurucz 40 000 K", fields.kurucz(40000, 1.0, e_max=100.0, e_min=0.5), "-", COL[5]),
        (r"power law $\alpha = 1.2$", fields.powerlaw(1.2, 1.0, e_min=1.0, e_max=1e4), "-.", "k"),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for name, f, ls, c in shapes:
        flux = f.flux_at(E)
        ax.loglog(E, E ** 2 * flux * fields.EV_ERG, ls, color=c, lw=1.6, label=name)
        print(f"  {name:24s} G0 = {f.g0():.4f}")
    ax.axvspan(6.0, 13.6, color="0.92", zorder=0)
    ax.text(9.0, 3e-7, "G$_0$ band", ha="center", fontsize=12, color="0.35")
    ax.set_xlim(0.5, 100)
    ax.set_ylim(1e-7, 1.0)
    ax.set_xlabel(r"photon energy $E$ [eV]", fontsize=15)
    ax.set_ylabel(r"$E^2 F(E)$ [erg cm$^{-2}$ s$^{-1}$]", fontsize=15)
    ax.tick_params(labelsize=13)
    ticks(ax)
    legend(ax, loc="upper right", ncol=2, fontsize=10)
    save(fig, out / "fields.png")


# -- figure 2 ------------------------------------------------------------------------------------------------------
def fig_sigma(out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    E1 = np.linspace(0.5, 30.0, 4000)
    E2 = np.geomspace(10.0, 1e4, 5000)
    for z in (-1, 0, 1, 2):
        ax[0].semilogy(E1, uvlib.sigma_library(54, z, E1) / 54, color=CHARGE_COL[z], lw=1.4, label=zlab(z))
        ax[1].loglog(E2, uvlib.sigma_library(54, z, E2) / 54, color=CHARGE_COL[z], lw=1.2)
    ax[0].set_ylim(1e-21, 3e-16)
    ax[0].set_xlabel(r"photon energy $E$ [eV]", fontsize=15)
    ax[0].set_ylabel(r"$\sigma / N_{\rm C}$ [cm$^2$]", fontsize=15)
    ax[1].set_xlabel(r"photon energy $E$ [eV]", fontsize=15)
    ax[1].set_ylim(1e-23, 2e-16)
    ax[1].axvline(284.0, color="0.6", lw=0.8, ls=":")
    ax[1].text(250, 1e-21, "C 1s edge", rotation=90, ha="right", va="center", fontsize=12)
    for a in ax:
        a.tick_params(labelsize=13)
        ticks(a)
    legend(ax[0], loc="lower right", ncol=2)
    ax[0].text(0.03, 0.95, r"(a) C$_{54}$, valence", transform=ax[0].transAxes, va="top", fontsize=13)
    ax[1].text(0.97, 0.95, "(b) EUV and X-ray", transform=ax[1].transAxes, va="top", ha="right", fontsize=13)
    fig.tight_layout()
    save(fig, out / "sigma.png")


# -- figure 3 ------------------------------------------------------------------------------------------------------
def fig_bands(out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
    y = np.arange(len(BANDS))[::-1]
    td = np.array([b[3] - b[2] for b in BANDS])
    sh = td + SHIFT_EV
    ax[0].axvspan(-0.2, 0.2, color="0.92", zorder=0)
    ax[0].axvline(0, color="k", lw=0.8)
    ax[0].plot(td, y, "o", color=COL[0], ms=8, label="TD-LDA")
    ax[0].plot(sh, y, "^", color=COL[1], ms=8, label=r"default (+0.4 eV)")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([f"{b[0]} {b[1]}" for b in BANDS], fontsize=12)
    ax[0].set_xlabel(r"calculated $-$ measured [eV]", fontsize=15)
    ax[0].set_xlim(-0.8, 0.9)
    ax[0].tick_params(axis="x", labelsize=13)
    legend(ax[0], loc="lower right")
    print(f"  TD-LDA mean {td.mean():+.2f} rms {np.sqrt((td ** 2).mean()):.2f};"
          f" shifted mean {sh.mean():+.2f} rms {np.sqrt((sh ** 2).mean()):.2f}")
    E = np.linspace(1.0, 10.0, 3000)
    for pos, c, lab in (("tdlda", COL[0], "TD-LDA"), ("shifted", COL[1], "default")):
        s = uvlib.sigma_library(54, 0, E, positions=pos, structure="compact") / 54
        ax[1].plot(E, s * 1e17, color=c, lw=1.5, label=lab)
    ax[1].set_xlabel(r"photon energy $E$ [eV]", fontsize=15)
    ax[1].set_ylabel(r"$\sigma / N_{\rm C}$ [$10^{-17}$ cm$^2$]", fontsize=15)
    ax[1].tick_params(labelsize=13)
    legend(ax[1], loc="upper left")
    ax[1].text(0.97, 0.05, r"neutral C$_{54}$H$_{18}$", transform=ax[1].transAxes, ha="right", fontsize=13)
    for a in ax:
        ticks(a)
    ax[0].tick_params(axis="y", which="both", left=False, right=False)
    fig.tight_layout()
    save(fig, out / "band_positions.png")


# -- figure 4 ------------------------------------------------------------------------------------------------------
def fig_sub1ev(out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    E = np.linspace(0.3, 5.0, 4000)
    for z in (-1, 0, 1):
        s = uvlib.sigma_library(54, z, E) / 54
        ax[0].semilogy(E, np.maximum(s, 1e-30), color=CHARGE_COL[z], lw=1.5, label=zlab(z))
    ax[0].axvline(1.0, color="0.5", lw=0.8)
    ax[0].set_ylim(1e-22, 3e-16)
    ax[0].set_xlabel(r"photon energy $E$ [eV]", fontsize=15)
    ax[0].set_ylabel(r"$\sigma / N_{\rm C}$ [cm$^2$]", fontsize=15)
    ax[0].text(0.03, 0.95, r"C$_{54}$", transform=ax[0].transAxes, va="top", fontsize=13)
    legend(ax[0], loc="lower right")
    Eg = np.round(np.arange(0.3, 13.6 + 1e-9, 0.005), 6)
    T = np.array([2500, 3000, 3500, 4000, 5000, 6000])
    for z in (-1, 0, 1):
        s = uvlib.sigma_library(54, z, Eg)
        share = []
        for t in T:
            F = fields.blackbody(float(t), 1.0, e_min=0.3, n=4000).flux_at(Eg)
            en = np.trapezoid(Eg * s * F, Eg)
            lo = Eg < 1.0
            share.append(np.trapezoid((Eg * s * F)[lo], Eg[lo]) / en)
        ax[1].semilogy(T, share, "o-", color=CHARGE_COL[z], lw=1.4, label=zlab(z))
        print(f"  C54 Z={z:+d} share below 1 eV, blackbody 2500-6000 K:", np.round(share, 4))
    ax[1].set_xlabel(r"blackbody temperature [K]", fontsize=15)
    ax[1].set_ylabel(r"absorbed energy below 1 eV / total", fontsize=15)
    ax[1].set_ylim(1e-4, 1)
    legend(ax[1], loc="upper right")
    for a in ax:
        a.tick_params(labelsize=13)
        ticks(a)
    fig.tight_layout()
    save(fig, out / "sub1ev.png")


# -- figure 5 ------------------------------------------------------------------------------------------------------
def fig_rf(out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    spec = malloci2007.spectra()
    for a, nc, name, lab in ((ax[0], 24, "coronene", r"C$_{24}$H$_{12}^+$"), (ax[1], 54, "circumcoronene", r"C$_{54}$H$_{18}^+$")):
        em, sm = spec[name]["sigma"][1]
        k = em <= 3.5
        E = np.linspace(0.3, 3.5, 3000)
        a.semilogy(em[k], np.maximum(sm[k] / nc, 1e-24), color=COL[4], lw=1.4, label="Malloci et al. (2007)")
        a.semilogy(E, np.maximum(uvlib.sigma_library(nc, 1, E, structure="compact") / nc, 1e-24), color=COL[0], lw=1.4,
                   label="library, compact")
        lm = photo.rf_levels(nc, 1, "malloci07", name)
        ll = photo.rf_levels(nc, 1, "uvlib", None, "compact")
        a.plot([l[0] / 8065.54 for l in lm], [1.3e-16] * len(lm), "|", color=COL[4], ms=14, mew=2)
        a.plot([l[0] / 8065.54 for l in ll], [2.5e-16] * len(ll), "|", color=COL[0], ms=14, mew=2)
        a.set_ylim(1e-21, 6e-16)
        a.set_xlim(0.3, 3.5)
        a.set_xlabel(r"photon energy $E$ [eV]", fontsize=15)
        a.text(0.03, 0.72, lab, transform=a.transAxes, fontsize=14)
        a.tick_params(labelsize=13)
        ticks(a)
        print(f"  {name}+ Malloci levels (eV, f):", [(round(l[0] / 8065.54, 2), round(l[1], 4)) for l in lm])
        print(f"  {name}+ library levels (eV, f):", [(round(l[0] / 8065.54, 2), round(l[1], 4)) for l in ll])
    ax[0].set_ylabel(r"$\sigma / N_{\rm C}$ [cm$^2$]", fontsize=15)
    legend(ax[0], loc="lower right")
    fig.tight_layout()
    save(fig, out / "rf_levels.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    style()
    for f in (fig_fields, fig_sigma, fig_bands, fig_sub1ev, fig_rf):
        print(f.__name__)
        f(a.outdir)


if __name__ == "__main__":
    main()
