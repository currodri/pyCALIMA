#!/usr/bin/env python3
"""Figures of docs/physics/pah-photophysics/photoionisation.md, into docs/_static/pah_photophysics/03-photoionisation/.

1. thresholds.png: IP(Z -> Z+1) against N_C for the first three steps, the DFT values and the calibrated ones, with
   the measured points.
2. yields.png: Y(E) by charge of C54H18, the default and the opt-in "continued".
3. double_ionisation.png: the measured double-to-total shares against the opt-in knock-out curve.
4. photoelectron_share.png: the photoelectron's share of the excess energy, against photon and excess energy.
5. anion_detachment.png: yield and mean electron energy of anion photodetachment, three sizes.
6. kshell.png: C 1s branching and the electrons' energy of one charge state.

It also prints the numbers the page quotes (the threshold comparison table, the C 1s closure, the energy budget).
Single-molecule functions only; about two minutes on the laptop, most of it the PAHdb v4.00 index.

    python diagnostics/pahchem/docs_figures/03_photoionisation.py [--outdir DIR] [--only NAME ...]
"""
import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pycalima import _paths
from pycalima._paths import get_external_data_path
from pycalima.pahchem import ames_suite, hrodmarsson2025 as H, photo, population as P
from pycalima.pahchem.baseline import Params

REPO = Path(__file__).resolve().parents[3]
OUTDIR = REPO / "docs" / "_static" / "pah_photophysics" / "03-photoionisation"
COL = ["#1f4e79", "#c0392b", "#e69f00", "#2e8b57", "#7f7f7f", "#8e44ad", "k"]
SIZE_COL = {"C24H12 (18)": "#1f4e79", "C54H18 (37)": "#c0392b", "C96H24 (108)": "#e69f00"}

#: measured cation -> dication appearance energies AE2+ [eV] (Zhen+16 Table 1; Wenzel+20 Table 1: C30H14, C32H14, C48H20)
AE2 = {"Anthracene": 11.7, "Pyrene": 11.7, "Tetracene": 10.9, "Perylene": 10.75, "Benzo[g,h,i]perylene": 10.85,
       "Coronene": 10.95, "Dibenzo[bc,ef]coronene": 10.2, "Ovalene": 10.0, "Dicoronylene": 9.1}
#: dication -> trication appearance energies AE3+ [eV] (Wenzel+20: C30H14 14.1, C32H14 13.9; C36H18 13.9, Zhen+16:
#: dibenzopyrenes C24H14 14.75; the isomers are not identified, so these are compared per isomer)
AE3 = {"Dibenzo[bc,ef]coronene": 14.1, "Ovalene": 13.9}
PER_ISOMER = {"C24H14": (10.65, 14.75), "C36H18": (10.0, 13.9)}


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


def records():
    return ames_suite.xml_index(ames_suite.xml_path("pahdb-theoretical-v4-00"),
                                _paths.get_model_data_dir() / "pahchem_pahdb_index")


def dft(m, z):
    """Threshold z of ``m`` less the calibration added to it."""
    return float(m.ionisation_ev[z]) - m.threshold_offsets.get(z, 0.0)


def code_library(lib, params=Params()):
    return [P.extend_ladder(x) for x in P.calibrate_thresholds(lib, params)]


def named(code, name):
    return next(m for m in code if m.name == name)


# -- figure 1 ------------------------------------------------------------------------------------------------------
def fig_thresholds(lib, code, out):
    import matplotlib.pyplot as plt
    import pandas as pd

    by_formula = defaultdict(list)
    for m in lib:
        by_formula[m.name.split()[0]].append(m)
    codes = {m.name: m for m in code}
    cag = pd.read_csv(get_external_data_path("cagliari_pah_database.csv")).set_index("name")
    uniq = [(n, by_formula[r.formula][0]) for n, r in cag.iterrows() if len(by_formula.get(r.formula, [])) == 1]
    off = float(np.median([m.ionisation_ev[0] - cag.loc[n, "IP1_adiab_eV"] for n, m in uniq]))

    def match(name):
        r = cag.loc[name]
        c = by_formula[r.formula]
        if len(c) == 1:
            return c[0]
        return min(c, key=lambda m: abs(m.ionisation_ev[0] - off - r.IP1_adiab_eV))

    # the comparison table: measured - DFT, and measured - calibrated model, per step
    res = {"EA": ([], []), "IP1": ([], []), "IP2": ([], []), "IP3": ([], [])}
    pts = {"IP1": [], "IP2": [], "IP3": []}
    for name, r in cag.iterrows():
        if r.formula not in by_formula:
            continue
        m = match(name)
        c = codes[m.name]
        if np.isfinite(r.IP1_exp_eV):
            res["IP1"][0].append(r.IP1_exp_eV - dft(m, 0))
            res["IP1"][1].append(r.IP1_exp_eV - c.ionisation_ev[0])
            pts["IP1"].append((m.nc, r.IP1_exp_eV))
        if np.isfinite(r.EA_exp_eV) and -1 in m.ionisation_ev:
            res["EA"][0].append(r.EA_exp_eV - dft(m, -1))
            res["EA"][1].append(r.EA_exp_eV - c.ionisation_ev[-1])
    for name, ae in AE2.items():
        m = match(name)
        res["IP2"][0].append(ae - dft(m, 1))
        res["IP2"][1].append(ae - codes[m.name].ionisation_ev[1])
        pts["IP2"].append((m.nc, ae))
    for name, ae in AE3.items():
        m = match(name)
        res["IP3"][0].append(ae - float(dft(codes[m.name], 2)))
        res["IP3"][1].append(ae - codes[m.name].ionisation_ev[2])
        pts["IP3"].append((m.nc, ae))
    for formula, (_, ae3) in PER_ISOMER.items():
        for m in by_formula[formula]:
            res["IP3"][0].append(ae3 - float(dft(codes[m.name], 2)))
            res["IP3"][1].append(ae3 - codes[m.name].ionisation_ev[2])
        pts["IP3"].append((by_formula[formula][0].nc, ae3))
    print("measured - model [eV]: step, n, DFT median / rms, calibrated median / rms, calibrated min..max")
    for k, (d, c) in res.items():
        d, c = np.array(d), np.array(c)
        if k == "IP3":
            print("  IP3 measured - DFT extension, per comparison:", " ".join(f"{v:+.2f}" for v in d))
        print(f"  {k:4s} n = {d.size:3d}  DFT {np.median(d):+.2f} / {d.std():.2f}   calibrated {np.median(c):+.3f} / {c.std():.2f}"
              f"   {c.min():+.2f} .. {c.max():+.2f}")
    print("  ovalene IP3 calibrated", codes["C32H14 (4)"].ionisation_ev[2], "AE3+ 13.9")

    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    sel = [m for m in code if 24 <= m.nc <= 216]
    nc = np.array([m.nc for m in sel])
    bins = np.unique(np.geomspace(24, 217, 12).astype(int))
    mid = np.sqrt(bins[1:] * bins[:-1])
    for z, c, lab in ((0, COL[0], r"IP$(0\to+1)$"), (1, COL[1], r"IP$(+1\to+2)$"), (2, COL[2], r"IP$(+2\to+3)$")):
        for getter, ls, lw in ((lambda m: dft(m, z), "--", 1.2), (lambda m: float(m.ionisation_ev[z]), "-", 1.8)):
            v = np.array([getter(m) for m in sel])
            med = [np.median(v[(nc >= lo) & (nc < hi)]) if ((nc >= lo) & (nc < hi)).any() else np.nan
                   for lo, hi in zip(bins, bins[1:])]
            ax.plot(mid, med, ls, color=c, lw=lw, label=lab if ls == "-" else None)
        key = {0: "IP1", 1: "IP2", 2: "IP3"}[z]
        x, y = np.array(pts[key]).T
        ax.plot(x, y, "o", color=c, mfc="white", ms=6, mew=1.5)
    ax.plot([], [], "--", color="0.4", lw=1.2, label="DFT (B3LYP/6-31G*)")
    ax.plot([], [], "o", color="0.4", mfc="white", ms=6, mew=1.5, label="measured")
    ax.set_xscale("log")
    ax.set_xticks([24, 50, 100, 200])
    ax.set_xticklabels(["24", "50", "100", "200"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"carbon atoms $N_{\rm C}$", fontsize=15)
    ax.set_ylabel(r"ionisation threshold [eV]", fontsize=15)
    ax.tick_params(labelsize=13)
    ticks(ax)
    legend(ax, loc="upper right", fontsize=11)
    save(fig, out / "thresholds.png")


# -- figure 2 ------------------------------------------------------------------------------------------------------
def fig_yields(code, out):
    import matplotlib.pyplot as plt

    m = named(code, "C54H18 (37)")
    E = np.linspace(5.0, 40.0, 7001)
    zs = [0, 1, 2, 3, 5, max(m.charges)]
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True)
    for a, rule, title in zip(ax, ("unity20", "continued"), ("default", r"opt-in \texttt{continued}")):
        for i, z in enumerate(zs):
            zl = f"{z:+d}" if z else "0"
            lab = f"$Z = {zl}$" if z != max(m.charges) else f"$Z = {zl}$ (top)"
            a.plot(E, P._yield(m, z, Params(yield_euv=rule), energy_ev=E), color=cmap(i / (len(zs) - 1)), lw=1.8, label=lab)
        a.axvline(13.6, color="0.6", lw=0.9, ls=":")
        a.set_xlabel(r"photon energy [eV]", fontsize=15)
        a.set_xlim(5, 40)
        a.set_ylim(-0.02, 1.05)
        a.tick_params(labelsize=13)
        ticks(a)
    ax[0].set_title(r"default: unit yield above 20 eV", fontsize=13)
    ax[1].set_title(r"opt-in: each law to its own end", fontsize=13)
    ax[0].set_ylabel(r"ionisation yield $Y$", fontsize=15)
    legend(ax[0], loc="center right", fontsize=11)
    fig.tight_layout()
    save(fig, out / "yields.png")


# -- figure 3 ------------------------------------------------------------------------------------------------------
def fig_double(out):
    import matplotlib.pyplot as plt

    style_ = {"hartman13 coronene": ("^", COL[0], r"coronene, Hartman+13 (lower limit)"),
              "hartman13 pentacene": ("v", COL[3], r"pentacene, Hartman+13 (lower limit)"),
              "kafle08": ("s", COL[1], r"C$_{60}$, Kafle+08"),
              "baral16": ("o", COL[2], r"C$_{60}^+$, Baral+16")}
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for key, (mk, c, lab) in style_.items():
        x, v = np.array([(x, v) for s, x, v, _ in photo.DOUBLE_SHARE_POINTS if s.startswith(key)]).T
        ax.plot(x, v, mk, color=c, ms=6, mfc="none" if key.startswith("hartman") else c, label=lab)
    X = np.linspace(0.0, 210.0, 500)
    ax.plot(X, photo.double_fraction(X, 0.0), "k-", lw=1.8, label=r"opt-in curve (0.25, 22 eV)")
    ax.set_xlim(0, 210)
    ax.set_ylim(0, 0.56)
    ax.set_xlabel(r"$x = E - {\rm IP}(Z) - {\rm IP}(Z+1)$ [eV]", fontsize=15)
    ax.set_ylabel(r"double / (single + double)", fontsize=15)
    ax.tick_params(labelsize=13)
    ticks(ax)
    legend(ax, loc="lower right", fontsize=11)
    save(fig, out / "double_ionisation.png")


# -- figure 4 ------------------------------------------------------------------------------------------------------
def fig_share(out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True)
    hv_all, sh_all, ex_all = [], [], []
    for i, (name, (ie, _)) in enumerate(H.IE.items()):
        m = H.molecule(name)
        Pm = np.clip(m["matrix"], 0, None)
        mean = (Pm @ m["ke"]) / np.maximum(Pm.sum(1), 1e-300)
        k = m["hv_pes"] > ie + 0.5
        hv, sh = m["hv_pes"][k], mean[k] / (m["hv_pes"][k] - ie)
        lab = "nine measured molecules, C$_{13}$ to C$_{20}$" if i == 0 else None
        ax[0].plot(hv, sh, color="0.75", lw=0.7, label=lab)
        ax[1].plot(hv - ie, sh, color="0.75", lw=0.7)
    ip = 7.3                                                   # coronene's neutral IP
    E = np.linspace(ip + 0.3, 22.5, 600)
    for a, xs in ((ax[0], E), (ax[1], E - ip)):
        a.plot(xs, photo.photoelectron_energy(E, ip)[0] / (E - ip), "-", color=COL[1], lw=2.0,
               label=r"default (0.46, then the nodes)" if a is ax[0] else None)
        a.plot(xs, photo.photoelectron_energy(E, ip, "hrodmarsson25")[0] / (E - ip), "--", color=COL[0], lw=2.0,
               label=r"opt-in \texttt{hrodmarsson25}" if a is ax[0] else None)
    x_n, s_n = np.array(photo.PARTITION_EXCESS).T
    ax[1].plot(x_n, s_n, "o", color=COL[0], ms=4)
    ax[0].fill_between([7.3, 10.5], 0.40, 0.52, color=COL[2], alpha=0.4, lw=0, label=r"coronene $0.46\pm0.06$ (Berné+22)")
    ax[1].fill_between([0.0, 3.2], 0.40, 0.52, color=COL[2], alpha=0.4, lw=0)
    ax[0].axvline(13.6, color="0.5", lw=0.9, ls=":")
    ax[0].set_xlabel(r"photon energy $h\nu$ [eV]", fontsize=15)
    ax[1].set_xlabel(r"excess energy $h\nu - {\rm IP}$ [eV]", fontsize=15)
    ax[0].set_ylabel(r"$\langle E_k\rangle / (h\nu - {\rm IP})$", fontsize=15)
    ax[0].set_xlim(7.5, 22.5)
    ax[1].set_xlim(0, 15)
    ax[0].set_ylim(0.3, 1.0)
    for a in ax:
        a.tick_params(labelsize=13)
        ticks(a)
    legend(ax[0], loc="upper right", fontsize=10)
    ax[1].text(0.97, 0.95, r"neutral with IP = 7.3 eV", transform=ax[1].transAxes, ha="right", va="top", fontsize=12)
    fig.tight_layout()
    save(fig, out / "photoelectron_share.png")


# -- figure 5 ------------------------------------------------------------------------------------------------------
def fig_anion(code, out):
    import matplotlib.pyplot as plt

    E = np.unique(np.concatenate([np.linspace(0.5, 20.0, 3000), [13.6 - 1e-6, 13.6, 13.6 + 1e-6]]))
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for name, c in SIZE_COL.items():
        m = named(code, name)
        sub = f"C$_{{{m.nc}}}$H$_{{{m.nh}}}^-$ (EA {m.ionisation_ev[-1]:.2f} eV)"
        for det, ls in (("valence", "-"), ("statistical", "--")):
            m._cache.clear()
            y, ek = P.statistical_detachment(m, Params(detachment=det), energy_ev=E, valence=det == "valence")
            ax[0].plot(E, y, ls, color=c, lw=1.8, label=sub if det == "valence" else None)
            ax[1].plot(E, np.where(y >= 0.1, ek, np.nan), ls, color=c, lw=1.8)   # not drawn where almost nothing detaches
            i = np.searchsorted(E, 13.6)
            print(f"  {m.name:14s} {det:11s} <E_k> at 13.6 -/+ {ek[i - 1]:.3f} / {ek[i + 1]:.3f}, at 20 eV {ek[-1]:.2f}; "
                  f"Y at EA+0.5 {y[np.searchsorted(E, m.ionisation_ev[-1] + 0.5)]:.3f}, Y(20) {y[-1]:.2f}")
    ax[0].plot([], [], "-", color="0.3", lw=1.8, label=r"default \texttt{valence}")
    ax[0].plot([], [], "--", color="0.3", lw=1.8, label=r"opt-in \texttt{statistical}")
    ax[0].set_ylabel(r"detachment yield $Y$", fontsize=15)
    ax[1].set_ylabel(r"mean electron energy $\langle E_k\rangle$ [eV]", fontsize=15)
    for a in ax:
        a.axvline(13.6, color="0.6", lw=0.9, ls=":")
        a.set_xlabel(r"photon energy [eV]", fontsize=15)
        a.set_xlim(0.5, 20)
        a.tick_params(labelsize=13)
        ticks(a)
    ax[0].set_ylim(0, 1.05)
    handles, labels = ax[0].get_legend_handles_labels()
    ax[1].legend(handles, labels, frameon=False, loc="upper left", fontsize=10)
    fig.tight_layout()
    save(fig, out / "anion_detachment.png")


# -- figure 6 ------------------------------------------------------------------------------------------------------
def fig_kshell(code, out):
    import matplotlib.pyplot as plt

    m, z, p = named(code, "C54H18 (37)"), 3, Params()
    E = np.linspace(282.0, 330.0, 3000)
    prob, e_k, depth = P.kshell_branching(m, z, p, E)
    pe, free, _, _ = P._photoelectron(m, z, p, E)
    ip = [P._ladder_ip(m, z + i) for i in range(3)]
    X, w, f = P.K_AUGER_EXCITATION_EV, P.K_FLUORESCENCE, P.K_DOUBLE_AUGER
    e_a1 = e_k - ip[0] - ip[1] - X
    t_ph = np.where(free, E - e_k, 0.0)
    win, stay = np.where(free, 0.0, pe), 1.0 - pe

    def aug(a1, a2):
        return (1 - w) * ((1 - f) * a1 + f * a2)

    # the electrons' mean energy per absorption (photoelectron and Auger, before they collide), branch by branch
    mean_e = (free * (t_ph + aug(e_a1, e_a1 - ip[2])) + win * aug(e_a1 - (e_k - E), e_a1 - (e_k - E) - ip[2])
              + stay * aug(E - ip[0] - X, E - ip[0] - ip[1] - X))
    # what the photon leaves for them: E less the excitation X of the product, the work of the charges removed, and the
    # fluorescence photon's share
    work = (free + win) * ((1 - w) * ((1 - f) * (ip[0] + ip[1]) + f * sum(ip)) + w * ip[0]) \
        + stay * (1 - w) * ((1 - f) * ip[0] + f * (ip[0] + ip[1]))
    avail = E - X - work - w * ((free + win) * (E - ip[0] - X - free * t_ph) + stay * (E - X))
    print(f"  C 1s of {m.name} +{z}: E_K = {e_k:.1f} eV, window depth {depth:.1f} eV, "
          f"max |electrons - available| = {np.max(np.abs(mean_e - avail)):.2e} eV")
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for j, c in zip(range(4), (COL[4], COL[0], COL[1], COL[2])):
        ax[0].plot(E, prob[j], color=c, lw=1.8, label=rf"$\Delta z = {j}$")
    ax[1].plot(E, mean_e, "-", color=COL[0], lw=2.0, label=r"photoelectron and Auger electrons")
    ax[1].plot(E, avail, "--", color="k", lw=1.2, label=r"energy left by the photon")
    for a in ax:
        a.axvspan(e_k - depth, e_k, color="0.9", zorder=0)
        a.axvline(e_k, color="0.5", ls=":", lw=1.0)
        a.set_xlabel(r"photon energy [eV]", fontsize=15)
        a.set_xlim(282, 330)
        a.tick_params(labelsize=13)
        ticks(a)
    ax[0].text(e_k - 0.5 * depth, 0.45, "Coulomb\nwindow", ha="center", fontsize=11, color="0.35")
    ax[0].set_ylabel(r"$P(\Delta z)$ per C 1s absorption", fontsize=15)
    ax[1].set_ylabel(r"electrons' energy per absorption [eV]", fontsize=15)
    legend(ax[0], loc="center right", fontsize=11)
    legend(ax[1], loc="upper left", fontsize=11)
    fig.tight_layout()
    save(fig, out / "kshell.png")


# -- the energy budget (printed) -----------------------------------------------------------------------------------
def budget(code):
    """Per absorbed photon: electrons' kinetic energy, ionisation work, internal energy, valence absorption only."""
    p = Params()
    stub = SimpleNamespace(p=p, _valence_sigma=lambda mol, z, shape, p=p: P.valence_sigma(mol, z, p, shape))
    m = named(code, "C54H18 (37)")
    fields = {"Draine": ("draine",), "40 000 K star, to 100 eV": ("kurucz", 40000, 100.0)}
    print("energy budget of C54H18 per absorbed energy [share of the absorbed power]: electrons, ionisation work, internal; "
          "mean absorbed photon [eV]; closure")
    for fn, shape in fields.items():
        fld = P._unit_field(shape)
        for z in (0, 1, 2, 3):
            G, A = P.Population._pe_state(stub, m, z, shape)
            sigma = P.state_sigma(m, z, p)
            y = P._yield(m, z, p)
            k_ion = fld.photon_rate(sigma * y, P.E_PH)
            k_abs = fld.photon_rate(sigma, P.E_PH)
            work = k_ion * float(P.state_threshold(m, z))
            rows = P.ionisation_deposits(m, z, p, shape)
            e_ion = sum(k * float(np.dot(w, e)) for _, k, e, w in rows)
            e_non = fld.photon_rate(sigma * (1.0 - y) * P.E_PH, P.E_PH)
            e_int = e_ion + e_non
            print(f"  {fn:26s} Z = {z:+d}: electrons {G / A:.3f}, work {work / A:.3f}, internal {e_int / A:.3f}; "
                  f"<E_abs> {A / k_abs:.2f} eV; closure {1.0 - (G + work + e_int) / A:+.1e}; ionisations per absorption {k_ion / k_abs:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    ap.add_argument("--only", nargs="*", default=None, help="thresholds yields double share anion kshell budget")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    style()
    lib = P.library_v400(records(), min_nc=9)
    code = code_library(lib)
    todo = {"thresholds": lambda: fig_thresholds(lib, code, a.outdir), "yields": lambda: fig_yields(code, a.outdir),
            "double": lambda: fig_double(a.outdir), "share": lambda: fig_share(a.outdir),
            "anion": lambda: fig_anion(code, a.outdir), "kshell": lambda: fig_kshell(code, a.outdir),
            "budget": lambda: budget(code)}
    for name, f in todo.items():
        if a.only is None or name in a.only:
            print(name)
            f()


if __name__ == "__main__":
    main()
