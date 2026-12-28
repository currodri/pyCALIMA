#!/usr/bin/env python3
"""Figures of docs/physics/pah-photophysics/destruction.md, into docs/_static/pah_photophysics/06-destruction/.

1. k_of_E.png: k(E) of every loss channel against the IR photon rate. Top row: the cations C22H14+ (an end ring),
   C24H12+ and C54H18+ (pericondensed): H, H2, C2H2 and H+. Bottom row: the bare skeletons C24, C66 and C96 of PAHdb:
   C, C2, C3 and the fold, with Montillaud+13's energies at which carbon loss equals IR cooling.
2. top_charge.png: (a) the top charge against N_C (thermodynamic, emission-limited, the proton-emission rule, Chabot+20's 4/60,
   the data); (b) the proton-emission barrier against Holm+11's points.
3. survival_size.png: the smallest size whose lifetime exceeds 1e7 yr against G0, with the literature.
4. lifetime.png: the lifetime against G0 of two catacondensed and four pericondensed molecules.
5. bare_ir.png: (a) the bare-skeleton IR laws against PAHdb's pairs; (b) the bare carbon loss of the stand-in against PAHdb's
   own skeletons.
6. bare_rf_fullerene.png: (a) bare-skeleton carbon loss at G0 = 1 with and without bare_rf (26 -> 22 C survival shift);
   (b) C66H20 destruction lifetime vs. n(H) at NGC 7023 5'' (G0 = 2e5) and 2e4, showing the cavity-density regime
   against the bare folding floor (1.04 days), C60 cage survival (c60_berne15), and NGC 7023 age.

It also prints the numbers the page quotes. Every field is cut at 13.6 eV (Kurucz 40 kK, n_H = 1e4, n_e = 1 cm^-3, T = 500 K),
so it runs on a laptop. Figures 3 and 4 build the deep-state C2H2 tables of their molecules (a few minutes each, cached).

    python diagnostics/pahchem/docs_figures/06_destruction.py [--outdir DIR] [--only NAME ...] [--workers N]
"""
import argparse
import re
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.pahchem import dos, rates
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import BaselineModel, Environment, Params

warnings.simplefilter("ignore")
REPO = Path(__file__).resolve().parents[3]
OUTDIR = REPO / "docs" / "_static" / "pah_photophysics" / "06-destruction"
YR = 3.15576e7

COL = ["#1f4e79", "#c0392b", "#e69f00", "#2e8b57", "#7f7f7f", "#8e44ad", "k", "#17becf"]
CATA = ("C22H14 (301)", "C32H18 (535)")
PERI = ("C24H12 (18)", "C32H14 (4)", "C40H16 (625)", "C48H18 (35)", "C54H18 (37)", "C66H20 (115)", "C80H20 (719)")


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
    kw.setdefault("fontsize", 9)
    ax.legend(frameon=False, **kw)


def save(fig, path):
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def tex(name):
    """C24H12 (18) -> C$_{24}$H$_{12}$."""
    return re.sub(r"(\d+)", r"$_{\1}$", name.split()[0])


def library():
    return P.library_v400(cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")


def env(g0, n_h=1e4, n_e=1.0, t=500.0):
    return Environment("pdr", g0, n_h, n_e, t, 40000)


# -- figure 1 ------------------------------------------------------------------------------------------------------
def k_ir(f, a, E, counts):
    """IR photon emission rate [s^-1] of the microcanonical ensemble: sum_i A_i sum_v>=1 rho(E - v nu_i) / rho(E)."""
    de = E[1] - E[0]
    tot = np.zeros_like(E)
    for nu, ai in zip(f, a):
        d = max(int(round(nu / de)), 1)
        x = np.zeros_like(counts)
        x[d:] = counts[:-d]
        n = int(np.ceil(x.size / d)) * d
        xp = np.zeros(n)
        xp[:x.size] = x
        tot += ai * np.cumsum(xp.reshape(-1, d), axis=0).ravel()[:x.size]
    return tot / np.maximum(counts, 1e-300)


def crossing(E_ev, k, kir):
    i = np.where((k > kir) & (E_ev > 3))[0]
    return E_ev[i[0]] if i.size else np.nan


def fig_k_of_e(lib, out):
    import matplotlib.pyplot as plt

    p = Params()
    by = {m.name: m for m in P.calibrate_thresholds(lib, p)}
    fig, axs = plt.subplots(2, 3, figsize=(13.0, 8.4), gridspec_kw={"wspace": 0.26, "hspace": 0.3})
    for ax, name in zip(axs[0], ("C22H14 (301)", "C24H12 (18)", "C54H18 (37)")):
        mol = by[name]
        sp = mol.species[1]
        order = np.argsort(np.asarray(sp.freqs_cm, float))
        f = np.asarray(sp.freqs_cm, float)[order]
        a = np.asarray(P._einstein_a(sp, p), float)[order]
        emax = 40.0
        E, counts = dos.beyer_swinehart(f, emax * dos.CM_PER_EV, 2.0)
        ev = E / dos.CM_PER_EV
        sel = ev > 1
        (e0, ds), nh = p.h_even, mol.nh
        kh = rates.rrkm(E, counts, rates.transition_state_for_entropy(f, 3050.0, ds, n_scaled=5), e0 * dos.CM_PER_EV,
                        degeneracy=nh)
        ax.plot(ev[sel], kh[sel], color=COL[0], lw=2, label=rf"H ($E_0$ = {e0:.2f} eV)")
        e2, ds2 = p.h2
        kh2 = rates.rrkm(E, counts, rates.transition_state_for_entropy(f, 3050.0, ds2, n_scaled=5), e2 * dos.CM_PER_EV,
                         degeneracy=2)
        ax.plot(ev[sel], kh2[sel], color=COL[3], lw=2, label=rf"H$_2$ ({e2:.2f} eV)")
        for nm, e0x, dsx, deg, coord in P.loss_extras(mol, 1, nh, p):
            k = rates.rrkm(E, counts, rates.transition_state_for_entropy(f, coord, dsx, n_scaled=5), e0x * dos.CM_PER_EV,
                           degeneracy=deg)
            if nm == "C2H2":
                peri = not mol.edges.get("quartet", 0)
                ax.plot(ev[sel], k[sel], color=COL[1], lw=2, ls="--" if peri else "-",
                        label=rf"C$_2$H$_2$, {'pericondensed' if peri else 'end ring'} ({e0x:.2f} eV)")
            else:
                ax.plot(ev[sel], k[sel], color=COL[2], lw=2, label=rf"H$^+$ ({e0x:.2f} eV)")
        kir = k_ir(f, a, E, counts)
        ax.plot(ev[sel], kir[sel], color="k", lw=1.2, label="IR photons")
        ax.set(yscale="log", ylim=(1e-6, 1e12), xlim=(0, emax), xlabel="internal energy $E$ (eV)",
               ylabel=r"$k(E)$ (s$^{-1}$)")
        ax.set_title(rf"{tex(name)}$^+$", fontsize=12)
        legend(ax, fontsize=8, loc="upper left")
        ticks(ax)
        cross = {nm: crossing(ev, k_, kir) for nm, k_ in (("H", kh), ("H2", kh2))}
        for nm, e0x, dsx, deg, coord in P.loss_extras(mol, 1, nh, p):
            if nm == "C2H2":
                k_c2h2 = rates.rrkm(E, counts, rates.transition_state_for_entropy(f, coord, dsx, n_scaled=5),
                                    e0x * dos.CM_PER_EV, degeneracy=deg)
                cross["C2H2"] = crossing(ev, k_c2h2, kir)
        print(f"{name}+: k = k_IR at H {cross['H']:.1f} eV, H2 {cross['H2']:.1f} eV, C2H2 {cross.get('C2H2', np.nan):.2f} eV")
    mont = {"C24H12 (18)": 15.0, "C66H20 (115)": 37.0, "C96H24 (108)": 54.0}
    for ax, name in zip(axs[1], mont):
        mol = by[name]
        sp = mol.bare[0]
        order = np.argsort(np.asarray(sp.freqs_cm, float))
        f = np.asarray(sp.freqs_cm, float)[order]
        a = np.asarray(P._einstein_a(sp, p), float)[order]
        emax = 70.0
        E, counts = dos.beyer_swinehart(f, emax * dos.CM_PER_EV, 4.0)
        ev = E / dos.CM_PER_EV
        sel = ev > 1
        ch = P.bare_channels(mol, p)
        k = P._bare_rates(f, E, counts, np.arange(E.size), 0.0, ch)
        ksum = np.zeros_like(E)
        for (nm, nn, *_), c in zip(ch, (COL[0], COL[3], COL[2], COL[5])):
            ax.plot(ev[sel], k[nm][sel], color=c, lw=2, ls=":" if nm == "fold" else "-",
                    label={"C": "C", "C2": r"C$_2$", "C3": r"C$_3$", "fold": "fold into a cage"}[nm])
            if nn:
                ksum += k[nm]
        kir = k_ir(f, a, E, counts)
        ax.plot(ev[sel], kir[sel], color="k", lw=1.2, label="IR photons")
        ex = crossing(ev, ksum, kir)
        ax.axvline(mont[name], color=COL[4], ls=":", lw=1.5, label=f"Montillaud+13, {mont[name]:.0f} eV")
        ax.axvline(ex, color=COL[1], ls="--", lw=1.2, label=f"carbon loss = IR rate, {ex:.1f} eV")
        print(f"bare {name}: sum of the carbon channels = k_IR at {ex:.1f} eV (Montillaud+13 {mont[name]:.0f})")
        ax.set(yscale="log", ylim=(1e-10, 1e12) if name == "C24H12 (18)" else (1e-6, 1e17), xlim=(0, emax),
               xlabel="internal energy $E$ (eV)", ylabel=r"$k(E)$ (s$^{-1}$)")
        ax.set_title(rf"bare {tex(name).split('H')[0]}", fontsize=12)
        if name == "C24H12 (18)":
            legend(ax, fontsize=7.5, loc="lower right", ncol=2)
        else:
            legend(ax, fontsize=7.5, loc="upper left")
        ticks(ax)
    save(fig, out / "k_of_E.png")


# -- figure 2 ------------------------------------------------------------------------------------------------------
HOLM = {10: {3: 3.55, 4: 2.65, 5: 1.3, 6: 0.65}, 12: {3: 3.85, 4: 3.15, 5: 2.15, 6: 1.4},
        14: {3: 3.8, 4: 3.25, 5: 2.2, 6: 1.5}, 16: {4: 3.95, 5: 2.35, 6: 1.7, 7: 0.75, 8: 0.3},
        24: {5: 3.5, 6: 3.15, 7: 2.55, 8: 1.8, 9: 1.25, 10: 0.85}}


def fig_top_charge(out):
    import matplotlib.pyplot as plt
    from pycalima.models.dust_charge import disruption
    from pycalima.pahchem import impact

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.0, 4.7), gridspec_kw={"wspace": 0.24})
    n = np.arange(10, 501)
    top = np.array([impact.coulomb_limit(int(x)) for x in n])
    ch = np.array([impact.coulomb_channel(int(x)) for x in n])
    holm = np.array([impact.coulomb_limit(int(x), disruption.HOLM11) for x in n])
    ax.plot(n[ch != "em"], top[ch != "em"], "o", color=COL[0], ms=2.2, label="top charge: explodes past it")
    ax.plot(n[ch == "em"], top[ch == "em"], "o", color=COL[1], ms=2.2, label="top charge: emits an ion past it")
    ax.plot(n, np.floor(0.2 * n), color="0.55", ls=":", lw=1.6, label=r"thermodynamic limit $\lfloor 0.2\,N_{\rm C}\rfloor$")
    ax.plot(n, holm, color=COL[2], lw=1.3, label=r"proton-emission rule $2.19\sqrt{N_{\rm C}}$ (upper end of the law)")
    ax.plot(n, 4.0 / 60.0 * n, color=COL[5], ls="--", lw=1.3, label=r"Chabot+20's $4/60$ (hot-ion boundary)")
    ax.plot([10, 12, 14, 16, 24], [2, 2, 2, 3, 4], "ks", ms=5, label="Holm+11, stable cold ions")
    ax.plot([60], [12], "k^", ms=7, label=r"C$_{60}^{12+}$ seen intact")
    ax.plot([60], [14], "kv", ms=7, mfc="none", label=r"C$_{60}$ computed limit (14)")
    ax.set(xscale="log", yscale="log", xlabel=r"$N_{\rm C}$", ylabel="top charge", xlim=(10, 500), ylim=(1.5, 120))
    ax.set_title("(a) the top charge", fontsize=12)
    legend(ax, fontsize=8, loc="upper left")
    ticks(ax)
    X, Y = [], []
    for c, (nc, v) in zip(COL, HOLM.items()):
        x = np.array(list(v)) / np.sqrt(nc)
        bx.plot(x, list(v.values()), "o", color=c, ms=5, label=rf"Holm+11, $N_{{\rm C}}$ = {nc}")
        X += list(x)
        Y += list(v.values())
    X, Y = np.array(X), np.array(Y)
    a, b = impact.FISSION_BARRIER
    xs = np.linspace(0, 3, 50)
    bx.plot(xs, a - b * xs, "k-", lw=1.8, label=rf"$B_{{\rm H^+}}$ = {a:.2f} $-$ {b:.2f} $Z/\sqrt{{N_{{\rm C}}}}$ eV")
    res = Y - (a - b * X)
    print(f"B fit: rms {np.sqrt(np.mean(res ** 2)):.3f} eV over {len(X)} points, max |residual| {abs(res).max():.2f} eV")
    for nc, c in ((24, COL[1]), (54, COL[2]), (96, COL[3])):
        t = impact.coulomb_limit(nc)
        bx.axvline((t + 1) / np.sqrt(nc), color=c, ls=":", lw=1.4, label=rf"C$_{{{nc}}}$ at its top charge + 1")
        print(f"C{nc}: top {t} ({impact.coulomb_channel(nc)}), B(top + 1) = {a - b * (t + 1) / np.sqrt(nc):.2f} eV")
    bx.set(xlabel=r"$Z/\sqrt{N_{\rm C}}$", ylabel=r"proton-emission barrier $B_{\rm H^+}$ (eV)", xlim=(0, 3.3), ylim=(-0.5, 4.5))
    bx.set_title("(b) the proton-emission barrier", fontsize=12)
    legend(bx, fontsize=8, loc="upper right")
    ins = bx.inset_axes([0.07, 0.08, 0.3, 0.26])
    ins.plot(X, res, "k.", ms=4)
    ins.axhline(0, color="0.6", lw=0.8)
    ins.set_ylabel("residual (eV)", fontsize=8)
    ins.tick_params(labelsize=7)
    ticks(bx)
    ticks(ins)
    save(fig, out / "top_charge.png")


# -- figures 3 and 4 -----------------------------------------------------------------------------------------------
def sweep(lib, workers):
    """{name: events [s^-1] on G0} of the default population over CATA + PERI (charge-averaged chain)."""
    by = {m.name: m for m in lib}
    names = CATA + PERI
    g0s = np.geomspace(1.0, 3e5, 12)
    pop = P.Population([by[n] for n in names], {"all": (1.0, 1e4)},
                       cache_dir=_paths.get_model_data_dir() / "pahchem_population_basis")
    ev = np.zeros((len(names), g0s.size))
    for i, g in enumerate(g0s):
        e = env(g)
        shape = P.field_shape(e)
        pop.prepare(shape, workers=workers)
        pop.prepare_responses(shape, workers=workers)
        pop.prepare_bare(shape, workers=workers)
        d = pop.destruction_rates(e)
        ev[:, i] = d["events"]
        print(f"G0 {g:9.3g}: " + " ".join(f"{n.split()[0]} {v:.2e}" for n, v in zip(names, d["events"])), flush=True)
    return names, g0s, ev


def survival(names, ev, thr):
    """Per G0: the smallest N_C of PERI such that it and every larger sampled one live longer than ``thr`` yr
    (nan if even the largest does not; the smallest sampled N_C if all do)."""
    ncs = [int(n[1:n.index("H")]) for n in PERI]
    life = np.array([1.0 / np.maximum(ev[names.index(n)], 1e-300) / YR for n in PERI])
    out = []
    for j in range(life.shape[1]):
        k = len(ncs)
        while k > 0 and life[k - 1, j] > thr:
            k -= 1
        out.append(ncs[k] if k < len(ncs) else np.nan)
    return np.array(out, float)


def fig_survival(names, g0s, ev, out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    y7 = survival(names, ev, 1e7)
    y5, y8 = survival(names, ev, 1e5), survival(names, ev, 1e8)
    ax.fill_between(g0s, np.fmin(y5, y8), np.fmax(y5, y8), step="mid", color=COL[0], alpha=0.15, lw=0,
                    label=r"lifetime $10^5$ to $10^8$ yr")
    ax.step(g0s, y7, where="mid", color=COL[0], lw=2.4, label=r"lifetime $10^7$ yr")
    ax.add_patch(plt.Rectangle((1e3, 40), 9e3, 15, fc="none", ec=COL[1], lw=1.6))
    ax.text(1.1e3, 56.5, "Allain+96: 40 to 55 C", color=COL[1], fontsize=9)
    ax.errorbar([1.7], [35], yerr=[[5], [5]], fmt="s", color=COL[6], ms=5, capsize=3)
    ax.text(2.6, 31, "Le Page+03: 30 to 40 C\n(hydrogenated, $\\chi$ = 1)", fontsize=8.5, va="top")
    ax.annotate("", xy=(2.6e3, 66), xytext=(2.6e3, 80), arrowprops=dict(arrowstyle="->", color=COL[4]))
    ax.text(2.9e3, 76, "Montillaud+13: bare C$_{66}$\nsurvives several Myr (NGC 7023)", fontsize=8.5, color=COL[4], va="center")
    ax.annotate("", xy=(2e5, 84), xytext=(2e5, 69), arrowprops=dict(arrowstyle="->", color=COL[5]))
    ax.text(1.9e5, 90, "Berné+15: C$_{66}$H$_{20}$ stripped in days\n(survival size above 66; not reproduced)",
            fontsize=8.5, color=COL[5], ha="right")
    ax.set(xscale="log", xlabel=r"$G_0$ (Habing units)", ylabel=r"survival size $N_{\rm C}$", xlim=(1, 3e5), ylim=(15, 100))
    legend(ax, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.8))
    ticks(ax)
    save(fig, out / "survival_size.png")
    print("survival size (1e7 yr): " + ", ".join(f"G0 {g:.3g}: {v:g}" for g, v in zip(g0s, y7)))
    print("survival size (1e5 yr): " + ", ".join(f"{v:g}" for v in y5))
    print("survival size (1e8 yr): " + ", ".join(f"{v:g}" for v in y8))


def fig_lifetime(names, g0s, ev, out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    show = ("C22H14 (301)", "C32H18 (535)", "C24H12 (18)", "C48H18 (35)", "C54H18 (37)", "C66H20 (115)")
    for c, n in zip(COL, show):
        ls = "--" if n in CATA else "-"
        ax.plot(g0s, 1.0 / np.maximum(ev[names.index(n)], 1e-300) / YR, ls=ls, color=c, lw=2, marker="o", ms=3.5,
                label=tex(n) + (" (end rings)" if n in CATA else ""))
    ax.axhline(1e7, color="0.6", lw=0.9)
    ax.text(1.2, 1.4e7, r"$10^7$ yr", fontsize=8.5, color="0.4")
    ax.set(xscale="log", yscale="log", xlabel=r"$G_0$ (Habing units)", ylabel="lifetime (yr)", xlim=(1, 3e5),
           ylim=(1e-2, 1e30))
    legend(ax, fontsize=9, loc="upper right", ncol=2)
    ticks(ax)
    save(fig, out / "lifetime.png")


# -- figure 5 ------------------------------------------------------------------------------------------------------
HC_K = 1.4387769


def power(sp, T=800.0):
    f, a = np.asarray(sp.freqs_cm, float), np.asarray(sp.einstein_a, float)
    return float(np.sum(a * f / np.expm1(HC_K * f / T)))


def law_pairs():
    """{z: [(N_C, IR power of PAHdb's bare skeleton / its parent's stripped(0) at 800 K)]}."""
    from pycalima.pahchem import ames_suite

    recs = ames_suite.xml_index(ames_suite.xml_path("pahdb-theoretical-v4-00"),
                                _paths.get_model_data_dir() / "pahchem_pahdb_index")
    bare = {}
    for r in recs:
        if r["pure_ch"] and r["nh"] == 0 and r.get("carbon_graph") and r["uid"] is not None:
            bare.setdefault(r["carbon_graph"], {}).setdefault(r["charge"], r)
    out = {}
    for z in (0, 1, 2):
        rows = []
        for r in recs:
            if not (r["pure_ch"] and r["nh"] > 0 and r["charge"] == z and z in bare.get(r.get("carbon_graph"), {})
                    and r["n_ch2"] == 0 and r["n_ch3"] == 0):
                continue
            try:
                st = ames_suite.species_from_record(r, "parent").stripped(0)
            except ValueError:
                continue
            b = ames_suite.species_from_record(bare[r["carbon_graph"]][z], "bare")
            rows.append((r["nc"], power(b) / power(st)))
        out[z] = np.array(rows, float)
    return out


def fig_bare_ir(lib, out):
    import matplotlib.pyplot as plt
    from types import SimpleNamespace

    by = {m.name: m for m in lib}
    p = Params()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.0, 4.8), gridspec_kw={"wspace": 0.26})
    pairs = law_pairs()
    n = np.geomspace(10, 400, 100)
    (a_c, b_c), lim = P.BARE_IR_LAW_CATION, P.BARE_IR_LAW_CATION_NC
    for z, c, m in ((0, COL[0], "o"), (1, COL[1], "s"), (2, COL[2], "^")):
        arr = pairs[z]
        ax.plot(arr[:, 0], arr[:, 1], m, color=c, ms=4, alpha=0.65, label=f"PAHdb pairs, charge {z:+d} ({len(arr)})")
        law = (P.BARE_IR_LAW[0] * arr[:, 0] ** P.BARE_IR_LAW[1] if z == 0 else a_c * np.clip(arr[:, 0], *lim) ** b_c)
        rms_about = np.exp(np.sqrt(np.mean(np.log(arr[:, 1] / law) ** 2)))
        rms_cen = np.exp(np.std(np.log(arr[:, 1] / law)))
        print(f"bare IR law, charge {z:+d}: {len(arr)} pairs, min {arr[:, 1].min():.2f}, med {np.median(arr[:, 1]):.2f}, "
              f"max {arr[:, 1].max():.2f}, rms_about x{rms_about:.3f}, rms_cen x{rms_cen:.3f}")
    for nm in ("C24H12 (18)", "C54H18 (37)", "C66H20 (115)", "C96H24 (108)"):
        mol_z = by[nm]
        p0_z = power(mol_z.bare[0])
        msg = f"bare 800 K power ratios {nm.split()[0]}: +1/0={power(mol_z.bare[1]) / p0_z:.2f}"
        if 2 in mol_z.bare:
            msg += f", +2/0={power(mol_z.bare[2]) / p0_z:.2f}"
        print(msg)
    ax.plot(n, P.BARE_IR_LAW[0] * n ** P.BARE_IR_LAW[1], "-", color=COL[0], lw=2, label=r"neutral law $64.3\,N_{\rm C}^{-0.571}$")
    ax.plot(n, a_c * np.clip(n, *lim) ** b_c, "-", color=COL[1], lw=2,
            label=r"cation law $0.0505\,N_{\rm C}^{0.921}$ ($N_{\rm C}$ held at 24 to 96)")
    ax.set(xscale="log", yscale="log", xlabel=r"$N_{\rm C}$", ylabel=r"IR power, bare skeleton / parent stripped of H (800 K)")
    ax.set_title("(a) the IR laws", fontsize=12)
    legend(ax, fontsize=8, loc="upper right")
    ticks(ax)
    g0s = np.geomspace(1e2, 1e5, 7)
    for c, (name, key) in zip(COL, (("C24H12 (18)", "C24"), ("C54H18 (37)", "C54"), ("C96H24 (108)", "C96"))):
        mol = by[name]
        bm = BaselineModel(key, mol.species[0], p)
        for z, ls, mk in ((0, "-", "o"), (1, "--", "s")):
            if z not in mol.bare:
                continue
            new = P.bare_species(SimpleNamespace(bare={}, species=mol.species, nc=mol.nc), z)
            dat = np.array([bm.carbon_loss_rates(env(g), mol.bare[z])[z] for g in g0s])
            sub = np.array([bm.carbon_loss_rates(env(g), new)[z] for g in g0s])
            bx.plot(g0s, dat, ls, color=c, lw=1.8, marker=mk, ms=4)
            bx.plot(g0s, sub, ":", color=c, lw=1.8)
            print(f"{key} z {z:+d}: stand-in / PAHdb carbon loss at G0 1e2 ... 1e5: " + " ".join(f"{x:.2f}" for x in sub / dat))
    for c, nm in zip(COL, (r"C$_{24}$", r"C$_{54}$", r"C$_{96}$")):
        bx.plot([], [], color=c, lw=2, label=nm)
    bx.plot([], [], "k-o", ms=4, label="PAHdb's skeleton, neutral")
    bx.plot([], [], "k--s", ms=4, label="PAHdb's skeleton, cation")
    bx.plot([], [], "k:", label="the stand-in (laws of panel a)")
    bx.set(xscale="log", yscale="log", xlabel=r"$G_0$ (Habing units)", ylabel=r"bare carbon loss (C s$^{-1}$)",
           ylim=(1e-27, 1e3))
    bx.set_title("(b) carbon loss, stand-in against PAHdb's skeleton", fontsize=12)
    legend(bx, fontsize=8, loc="upper left", ncol=2)
    ticks(bx)
    save(fig, out / "bare_ir.png")


# -- figure 6 ------------------------------------------------------------------------------------------------------
def fig_bare_rf_fullerene(lib, out):
    import matplotlib.pyplot as plt

    by = {m.name: m for m in lib}
    p0, p1 = Params(), replace(Params(), bare_rf=True)
    cache = _paths.get_model_data_dir() / "pahchem_population_basis"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"wspace": 0.27})

    # Panel (a): Bare survival limit at G0 = 1 with bare_rf off vs on (C22 .. C30)
    rf_names = ("C22H12 (284)", "C24H12 (18)", "C26H14 (2294)", "C28H14 (2226)", "C30H16 (2044)")
    mols_rf = [by[n] for n in rf_names]
    ncs = np.array([m.nc for m in mols_rf], float)
    pop_off = P.Population(mols_rf, {"all": (1.0, 1e4)}, params=p0, cache_dir=cache)
    pop_on = P.Population(mols_rf, {"all": (1.0, 1e4)}, params=p1, cache_dir=cache)
    for lbl, e_ref, c, mk in (("Kurucz 40 kK", Environment("k40", 1.0, 100.0, 0.1, 100.0, 40000, optical_isrf=0.0), COL[0], "o"),
                              ("Draine 1978", Environment("dr", 1.0, 100.0, 0.1, 100.0, None, optical_isrf=0.0), COL[3], "s")):
        sh = P.field_shape(e_ref)
        r_off, r_on = [], []
        for i, m in enumerate(mols_rf):
            n_ch = {nm: nn for nm, nn, *_ in P.bare_channels(m, p0)}
            r_off.append(sum(n_ch.get(k, 0) * float(pop_off._interp_g0(t, 1.0, sh)[i, 1]) for k, t in pop_off._bare_stack(sh).items()))
            r_on.append(sum(n_ch.get(k, 0) * float(pop_on._interp_g0(t, 1.0, sh)[i, 1]) for k, t in pop_on._bare_stack(sh).items()))
        ax.plot(ncs, r_off, "-", color=c, lw=2.0, marker=mk, ms=5, label=f"{lbl}, RF off")
        ax.plot(ncs, r_on, "--", color=c, lw=2.0, marker=mk, ms=5, mfc="white", label=f"{lbl}, bare RF on")
        print(f"bare_rf G0=1 {lbl}: off={[f'{x:.2e}' for x in r_off]} on={[f'{x:.2e}' for x in r_on]}")
    ax.axhline(3.5e-12, color=COL[1], ls=":", lw=1.6, label=r"Le Page+03 C$^+$ insertion ($3.5\times 10^{-12}$ s$^{-1}$)")
    ax.set(yscale="log", xlabel=r"bare carbon count $N_{\rm C}$", ylabel=r"bare carbon loss rate at $G_0 = 1$, $Z = 0$ (C s$^{-1}$)",
           xlim=(21.5, 30.5), ylim=(1e-17, 1e-9))
    ax.set_title("(a) Bare-skeleton RF lowers survival threshold", fontsize=11.5)
    legend(ax, fontsize=8.3, loc="lower left")
    ticks(ax)

    # Panel (b): C66H20 lifetime vs n(H) in NGC 7023 cavity vs dense PDR, plus C60 survival
    m66, m54 = by["C66H20 (115)"], by["C54H18 (37)"]
    pop66 = P.Population([m66], {"all": (1.0, 1e4)}, params=p0, cache_dir=cache)
    nhs = np.geomspace(50.0, 2e4, 15)
    bx.axvspan(1e2, 1e3, color=COL[2], alpha=0.13, label=r"NGC 7023 cavity $n({\rm H})$ (Bern\'e+15 Fig. 3)")
    bx.axhspan(1e4, 5e5, color="0.75", alpha=0.28, label=r"NGC 7023 nebula age ($10^4$--$5\times 10^5$ yr)")
    for lbl, g0, teff, T, c, ls in (
        (r"5'' ($G_0 = 2\times 10^5$, 40 kK)", 2e5, 40000, 300.0, COL[0], "-"),
        (r"5'' ($G_0 = 2\times 10^5$, 15 kK)", 2e5, 15000, 300.0, COL[5], "--"),
        (r"$\approx 12''$ ($G_0 = 2\times 10^4$, 40 kK)", 2e4, 40000, 300.0, COL[3], "-."),
    ):
        taus = []
        for n_h in nhs:
            ev = pop66.destruction_rates(Environment("b15", g0, float(n_h), 1e-4 * float(n_h), T, teff, optical_isrf=0.0))["events"][0]
            taus.append(1.0 / max(float(ev), 1e-300) / YR)
        bx.plot(nhs, taus, ls=ls, color=c, lw=2.1, label=lbl)
    # Computed reference floors and C60 survival (no hardcoded constants)
    e5_cav = Environment("b15_5cav", 2e5, 100.0, 0.01, 300.0, 40000, optical_isrf=0.0)
    sh5 = P.field_shape(e5_cav)
    pop66.prepare(sh5)
    pop66.prepare_responses(sh5)
    pop66.prepare_bare(sh5)
    r_fold_bare = float(pop66._interp_g0(pop66._bare_stack(sh5)["fold"], e5_cav.g0, sh5)[0, 1])
    tau_fold_bare = 1.0 / r_fold_bare / YR
    pop54_c60 = P.Population([m54], {"all": (1.0, 1e4)}, params=replace(p0, carbon_loss="c60_berne15"), cache_dir=cache)
    pop54_c60.prepare(sh5)
    pop54_c60.prepare_responses(sh5)
    pop54_c60.prepare_bare(sh5)
    r_c60_bare = 2.0 * float(pop54_c60._interp_g0(pop54_c60._bare_stack(sh5)["C2"], e5_cav.g0, sh5)[0, 1]) / 2.0
    tau_c60 = 1.0 / r_c60_bare / YR
    tau_default_1e4 = 1.0 / max(float(pop66.destruction_rates(Environment("b15_1e4", 2e5, 1e4, 1.0, 300.0, 40000, optical_isrf=0.0))["events"][0]), 1e-300) / YR
    bx.axhline(tau_fold_bare, color="k", ls=":", lw=1.3, label=rf"Bare C$_{{66}}$ fold time at 5'' ({tau_fold_bare * 365.25:.1f} days)")
    bx.axhline(tau_c60, color=COL[1], ls=(0, (5, 2)), lw=1.5, label=r"C$_{60}$ C$_2$-loss lifetime at 5'' (c60-berne15, C$_{54}$ proxy)")
    bx.plot([1e4], [tau_default_1e4], "ks", ms=6, label=r"dense PDR default ($n({\rm H}) = 10^4$ cm$^{-3}$)")
    bx.set(xscale="log", yscale="log", xlabel=r"atomic hydrogen density $n({\rm H})$ (cm$^{-3}$)",
           ylabel=r"$\mathrm{C_{66}H_{20}}$ destruction / fold lifetime (yr)", xlim=(50.0, 2e4), ylim=(1.5e-3, 3e15))
    bx.set_title(r"(b) C$_{66}$H$_{20}$ stripping and fullerene window at NGC 7023", fontsize=11.5)
    legend(bx, fontsize=7.4, loc="upper left", ncol=2)
    ticks(bx)
    save(fig, out / "bare_rf_fullerene.png")


FIGURES = ("k_of_E", "top_charge", "survival", "bare_ir", "bare_rf_fullerene")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    ap.add_argument("--only", nargs="*", choices=FIGURES, default=FIGURES)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    style()
    lib = library() if set(a.only) - {"top_charge"} else []
    if "k_of_E" in a.only:
        fig_k_of_e(lib, a.outdir)
    if "top_charge" in a.only:
        fig_top_charge(a.outdir)
    if "bare_ir" in a.only:
        fig_bare_ir(lib, a.outdir)
    if "bare_rf_fullerene" in a.only:
        fig_bare_rf_fullerene(lib, a.outdir)
    if "survival" in a.only:
        names, g0s, ev = sweep(lib, a.workers)
        fig_survival(names, g0s, ev, a.outdir)
        fig_lifetime(names, g0s, ev, a.outdir)


if __name__ == "__main__":
    main()
