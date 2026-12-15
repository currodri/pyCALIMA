#!/usr/bin/env python3
"""Figures of docs/physics/pah-photophysics/hydrogenation.md, into docs/_static/pah_photophysics/05a-hydrogenation/.

1. loss_rates.png: (a) the rates of H loss (first and radical), H2 loss and IR emission of C24H12+ against internal
   energy; (b) the probability that a hot cation of N_H0 hydrogens ends by losing H or H2 rather than cooling, against
   its energy, for C24H12, C54H18 and C96H24.
2. distribution_c24.png: f(N_H) of C24H12 at four values of G0 (the odd/even alternation).
3. intact_share.png: (a) the intact share f(N_H0) and the emitting share (N_H0 ... N_H0-3) against G0 for the three
   sizes; (b) the anion fraction of the intact and of the dehydrogenated molecules.
4. h2_release.png: (a) the H2 released per molecule per second against G0/n_H, (b) the share of the H atoms taken up
   that leave as H2.
5. tornado.png: the factor on the transition G0 (f(N_H0) = 1/2) when West et al.'s other (E0, dS) pairs, the neutral
   addition rate and the cation addition rate are swapped in, one at a time (every variant rebuilds its loss tables:
   about 3 minutes on 4 workers).
6. sequential.png: (a) the loss events by number of H removed against deposited energy, C24H12+, "cold" against
   "sequential"; (b) f(N_H) of C24H12 at G0 = 0.3 with both.

It also prints the numbers the page quotes. Every field is cut at 13.6 eV (the Draine field without old stars) and the
library is three molecules, so it runs on the laptop (4 workers, 4 numba threads).

    python diagnostics/pahchem/docs_figures/05a_hydrogenation.py [--outdir DIR] [--only NAME ...]
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.pahchem import dos
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

REPO = Path(__file__).resolve().parents[3]
OUTDIR = REPO / "docs" / "_static" / "pah_photophysics" / "05a-hydrogenation"
sys.path.insert(0, str(REPO / "diagnostics" / "pahchem"))

COL = ["#1f4e79", "#c0392b", "#e69f00", "#2e8b57", "#7f7f7f", "#8e44ad", "k"]
NAMES = ("C24H12 (18)", "C54H18 (37)", "C96H24 (108)")
LABELS = (r"C$_{24}$H$_{12}$", r"C$_{54}$H$_{18}$", r"C$_{96}$H$_{24}$")
EV = dos.CM_PER_EV
#: the G0 range where each size goes from intact to dehydrogenated (n_H = 100 cm^-3)
SCANS = (np.geomspace(1e-3, 1e1, 41), np.geomspace(1e2, 3e4, 41), np.geomspace(1e4, 1e6, 33))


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


def env_of(g0, n_h=100.0):
    """The Draine field without old stars (13.6 eV cut), T = 100 K and n_e = 0.1 sqrt(G0)."""
    return Environment("x", g0, n_h, 0.1 * np.sqrt(g0), 100.0, None, optical_isrf=0.0)


# -- figure 1 ------------------------------------------------------------------------------------------------------
def loss_inputs(mol, params):
    shape = P.field_shape(env_of(1.0))
    return P._basis_inputs(mol, 1, shape, 100.0, 21.5 * EV, params)


def fig_loss_rates(pops, out):
    import matplotlib.pyplot as plt

    p = Params()
    mols = [pop.library[0] for pop in pops]
    inp = loss_inputs(mols[0], p)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.0, 4.7), gridspec_kw={"wspace": 0.24})
    cm = None
    for k, (ls, lab) in enumerate((("-", r"H, first loss ($\sigma = N_{\rm H}$)"), ("--", r"H, radical ($\sigma = 1$)"))):
        f_, a_, n_, h2_ok = inp["ladder"][k]
        cm, E, counts, beta = P._loss_grid(f_, a_, 30.0)
        pick = np.rint(cm.energy_cm / (E[1] - E[0])).astype(int)
        kh = P._h_loss_rate(f_, E, counts, pick, n_, p.h_even, p.h_odd, beta)
        x = cm.energy_cm / EV
        ax.plot(x, kh, color=COL[0], ls=ls, lw=2.2 if k == 0 else 1.8, label=lab)
        if k == 0:
            from pycalima.pahchem import rates

            kh2 = rates.rrkm(E, counts, rates.transition_state_for_entropy(f_, 3050.0, p.h2[1], n_scaled=5),
                             p.h2[0] * EV, degeneracy=2, beta=beta)[pick]
            ax.plot(x, kh2, color=COL[1], lw=2.0, label=r"H$_2$ ($\sigma = 2$)")
            ax.plot(x, cm.k_ir, color=COL[3], lw=2.0, ls="-.", label="IR emission")
            i = np.flatnonzero(kh > cm.k_ir)
            print(f"C24H12+: k_H(first) = k_IR at {x[i[0]]:.2f} eV (k = {kh[i[0]]:.3g} s^-1); "
                  f"k_H at 10 eV {np.interp(10.0, x, kh):.3g}, k_IR {np.interp(10.0, x, cm.k_ir):.3g}")
    ax.set(yscale="log", xlim=(2, 25), ylim=(1e-4, 1e9), xlabel="internal energy (eV)", ylabel=r"rate (s$^{-1}$)")
    ax.set_title(r"(a) C$_{24}$H$_{12}^+$ and its radical C$_{24}$H$_{11}^+$", fontsize=12)
    legend(ax, fontsize=10, loc="lower right")
    ticks(ax)
    for s, (mol, lab) in enumerate(zip(mols, LABELS)):
        i2 = loss_inputs(mol, p)
        e_cl, Y = P._single_event_yields(*i2["ladder"][0], p.h_even, p.h_odd, p.h2, 45.0, i2["extras"][0])
        x = e_cl / EV
        tot = Y["H"] + Y["H2"]
        bx.plot(x, tot, color=COL[s], lw=2.2, label=lab)
        bx.plot(x, Y["H2"], color=COL[s], lw=1.4, ls=":")
        j = int(np.argmax(tot > 0.5))
        print(f"{lab}+: loss yield (H + H2) reaches 1/2 at {x[j]:.1f} eV; at 13.6 eV {np.interp(13.6, x, tot):.3g}, "
              f"at 10 eV {np.interp(10.0, x, tot):.3g}; H2 share at 13.6 eV {np.interp(13.6, x, Y['H2'] / np.maximum(tot, 1e-300)):.2g}")
    bx.plot([], [], color="0.4", ls=":", lw=1.4, label=r"of which H$_2$")
    bx.set(yscale="log", xlim=(5, 40), ylim=(1e-8, 2.0), xlabel="energy absorbed (eV)", ylabel="probability of losing H or H$_2$")
    bx.set_title(r"(b) the cation of $N_{\rm H,0}$ hydrogens", fontsize=12)
    legend(bx, fontsize=10, loc="lower right")
    ticks(bx)
    save(fig, out / "loss_rates.png")


# -- figure 2 ------------------------------------------------------------------------------------------------------
def fig_distribution(pops, out):
    import matplotlib.pyplot as plt

    pop = pops[0]
    nh0 = pop.library[0].nh
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    for g0, c in zip((0.03, 0.1, 0.3, 1.0), (COL[3], COL[0], COL[1], COL[2])):
        d = pop._chain_distributions(env_of(g0))[0]
        ax.plot(np.arange(d.size), d, "o-", color=c, ms=4.5, lw=1.4, label=rf"$G_0 = {g0:g}$")
        print(f"C24H12 at G0 {g0:g}: f(12) {d[12]:.3f}, f(11) {d[11]:.3f}, f(10) {d[10]:.3f}, f(0) {d[0]:.2e}, "
              f"even states {d[::2].sum():.3f}")
    ax.set(yscale="log", ylim=(1e-8, 2.0), xlim=(-0.5, nh0 + 0.5), xlabel=r"$N_{\rm H}$", ylabel=r"$f(N_{\rm H})$")
    legend(ax, fontsize=10, loc="lower right")
    ticks(ax)
    save(fig, out / "distribution_c24.png")


# -- figure 3 ------------------------------------------------------------------------------------------------------
def sci(x):
    """x in LaTeX: 0.36, 2.0 x 10^3."""
    if 0.01 <= x < 100:
        return f"{x:.2g}"
    m, e = f"{x:.1e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def g0_half(pop, g0s):
    """G0 where f(N_H0) of the first molecule falls to 1/2 (log interpolation along ``g0s``)."""
    nh0 = pop.library[0].nh
    f = np.array([pop._chain_distributions(env_of(g))[0][nh0] for g in g0s])
    return float(np.exp(np.interp(0.5, f[::-1], np.log(g0s)[::-1])))


def fig_intact(pops, out):
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.0, 4.7), gridspec_kw={"wspace": 0.24})
    for s, (pop, g0s, lab) in enumerate(zip(pops, SCANS, LABELS)):
        mol = pop.library[0]
        half = g0_half(pop, g0s)
        rel = np.geomspace(1e-2, min(10.0, 9e5 / half), 41)       # the k_H tables end at G0 = 1e6
        g0s = half * rel
        fi, em, fa, fd = [], [], [], []
        for g0 in g0s:
            env = env_of(g0)
            d = pop._chain_distributions(env)[0]
            fi.append(d[mol.nh])
            em.append(d[max(mol.nh - 3, 0):].sum())
            fa.append(pop.charge_matrix(env)[0, 0])
            fd.append(pop._charge_deh(env)[0, 0])
        fi, em = np.array(fi), np.array(em)
        name = rf"{lab} ($G_{{0,1/2}} = {sci(half)}$)"
        ax.plot(rel, fi, color=COL[s], lw=2.2, label=name)
        ax.plot(rel, em, color=COL[s], lw=1.4, ls="--")
        bx.plot(rel, fa, color=COL[s], lw=2.2, label=lab + ", intact")
        bx.plot(rel, fd, color=COL[s], lw=1.6, ls="--", label=lab + ", dehydrogenated")
        env_h = env_of(half)                                       # the grid has no node at G0_half itself
        em_h = pop._chain_distributions(env_h)[0][max(mol.nh - 3, 0):].sum()
        fa_h, fd_h = pop.charge_matrix(env_h)[0, 0], pop._charge_deh(env_h)[0, 0]
        k10, k90 = (float(np.exp(np.interp(v, fi[::-1], np.log(rel)[::-1]))) for v in (0.9, 0.1))
        print(f"{lab}: f(N_H0) = 1/2 at G0 {half:.3g}; emitting share {em_h:.3f} there; f from 0.9 to 0.1 over "
              f"G0/G0_half {k10:.3g} to {k90:.3g}; anion share intact / dehydrogenated at G0_half: {fa_h:.3g} / {fd_h:.3g}; "
              f"at 0.1 G0_half {fa[len(rel) // 3]:.3g} / {fd[len(rel) // 3]:.3g}")
    ax.plot([], [], color="0.4", lw=1.4, ls="--", label=r"emitting share ($N_{\rm H,0}$ to $N_{\rm H,0}-3$)")
    ax.set(xscale="log", ylim=(-0.02, 1.02), xlabel=r"$G_0 / G_{0,1/2}$ ($n_{\rm H} = 100$ cm$^{-3}$)", ylabel=r"$f(N_{\rm H,0})$")
    ax.set_title("(a) the intact share", fontsize=12)
    legend(ax, fontsize=10, loc="lower left")
    ticks(ax)
    bx.set(xscale="log", yscale="log", ylim=(1e-8, 2.0), xlabel=r"$G_0 / G_{0,1/2}$ ($n_{\rm H} = 100$ cm$^{-3}$)",
           ylabel=r"anion fraction $f(Z=-1)$")
    bx.set_title("(b) the anion share of the two charge solves", fontsize=12)
    legend(bx, fontsize=8.5, loc="lower left", ncol=1)
    ticks(bx)
    save(fig, out / "intact_share.png")


# -- figure 4 ------------------------------------------------------------------------------------------------------
def fig_h2(pops, out):
    import matplotlib.pyplot as plt

    ratio = np.geomspace(1e-4, 1e2, 31)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.0, 4.7), gridspec_kw={"wspace": 0.24})
    for n_h, ls in ((100.0, "-"), (1e4, "--")):
        for s, (pop, lab) in enumerate(zip(pops, LABELS)):
            h2, up = [], []
            for r in ratio:
                fl = pop._chain_h_flows(env_of(r * n_h, n_h))
                h2.append(fl["h2"][0])
                up.append(fl["h_uptake"][0])
            h2, up = np.array(h2), np.array(up)
            nm = rf"{lab}, $n_{{\rm H}} = 10^{{{np.log10(n_h):.0f}}}$"
            ax.plot(ratio, h2, color=COL[s], ls=ls, lw=2.0, label=nm)
            bx.plot(ratio, 2.0 * h2 / np.maximum(up, 1e-300), color=COL[s], ls=ls, lw=2.0, label=nm)
            k = int(np.argmax(h2))
            print(f"{lab}, n_H {n_h:g}: h2 peaks at {h2[k]:.3g} s^-1 at G0/n_H {ratio[k]:.3g}; "
                  f"share of the uptake to H2 there {2 * h2[k] / up[k]:.3g}")
    ax.set(xscale="log", yscale="log", ylim=(1e-18, 1e-4), xlabel=r"$G_0/n_{\rm H}$ (cm$^3$)",
           ylabel=r"H$_2$ released per molecule (s$^{-1}$)")
    ax.set_title(r"(a) H$_2$ released", fontsize=12)
    legend(ax, fontsize=8.5, loc="upper left", ncol=2)
    ticks(ax)
    bx.set(xscale="log", yscale="log", ylim=(1e-6, 2.0), xlabel=r"$G_0/n_{\rm H}$ (cm$^3$)",
           ylabel=r"share of the H taken up that leaves as H$_2$")
    bx.set_title(r"(b) where the H atoms go", fontsize=12)
    ticks(bx)
    save(fig, out / "h2_release.png")


# -- figure 5 ------------------------------------------------------------------------------------------------------
def fig_tornado(lib, out):
    import matplotlib.pyplot as plt

    import check_hydrogenation_sensitivity as S

    mols = three(lib)
    cache = _paths.get_model_data_dir() / "pahchem_population_basis"
    res = {}
    for name, (p, cached, odd) in S.variants().items():
        pop = P.Population(mols, S.WINDOWS, params=p, cache_dir=cache if cached else None)
        res[name] = [S.g0_half(pop, s, m.nh, odd_scale=odd) for s, m in enumerate(pop.library)]
        print(f"  {name}: " + ", ".join(f"{g:.3g}" for g in res[name]), flush=True)
    ref = np.array(res["default"])
    groups = (("h_odd", r"second H: West et al.'s eight pairs"), ("h_even", r"first H: six pairs"),
              ("h2", r"H$_2$: two pairs"), ("neutral addition", r"neutral addition $\times$0.1 to 5"),
              ("cation addition", r"cation addition $\times$0.5, 0.36"))
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    y0 = np.arange(len(groups))[::-1]
    for s, lab in enumerate(LABELS):
        for i, (key, _) in enumerate(groups):
            v = [res[k][s] / ref[s] for k in res if k.startswith(key)]
            lo, hi = np.log10(min(v)), np.log10(max(v))
            ax.plot([lo, hi], [y0[i] + (1 - s) * 0.22] * 2, color=COL[s], lw=7, solid_capstyle="butt",
                    label=lab if i == 0 else None)
            print(f"{key} {lab}: x{min(v):.2g} to x{max(v):.2g}")
    ax.axvline(0.0, color="k", lw=0.8)
    ax.set_yticks(y0)
    ax.set_yticklabels([g[1] for g in groups], fontsize=11)
    ax.set(xlabel=r"$\log_{10}\,(G_{0,1/2}\,/\,G_{0,1/2}^{\rm default})$")
    legend(ax, fontsize=10, loc="lower right")
    ticks(ax)
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    print("default G0_half:", ", ".join(f"{g:.3g}" for g in ref))
    save(fig, out / "tornado.png")


# -- figure 6 ------------------------------------------------------------------------------------------------------
def fig_sequential(lib, out):
    import matplotlib.pyplot as plt

    mols = three(lib)[:1]
    p = Params()
    pops = {"cold (default)": population(mols),
            "sequential, Klots KER": population(mols, replace(p, loss_products="sequential")),
            "sequential, KER 0": population(mols, replace(p, loss_products="sequential", loss_ker="zero"))}
    mol = pops["cold (default)"].library[0]
    n_o, _ = P.seq_outcomes()
    inp = loss_inputs(mol, p)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.0, 4.7), gridspec_kw={"wspace": 0.24})
    e_cl, Y = P._single_event_yields(*inp["ladder"][0], p.h_even, p.h_odd, p.h2, 45.0, inp["extras"][0])
    x = e_cl / EV
    ax.plot(x, Y["H"] + Y["H2"], "k-", lw=1.2, label="cold: H or H$_2$")
    sq = P.SeqCascade(inp["ladder"], inp["extras"], mol.edges.get("solo", 0), p.h_even, p.h_odd, p.h2, 45.0, "klots")
    G = sq.outcomes(0)
    for n in (1, 2, 3, 4):
        ax.plot(x, G[n_o == n].sum(0) - (G[P.SEQ_OVER] if n == 4 else 0.0), color=COL[n - 1], lw=2.0,
                label=rf"sequential, $n = {n}$")
        print(f"C24H12+ event with n = {n}: at 13.6 eV {np.interp(13.6, x, G[n_o == n].sum(0)):.3g}; at 25 eV "
              f"{np.interp(25.0, x, G[n_o == n].sum(0)):.3g}")
    ax.plot(x, G[P.SEQ_OVER], color="0.45", lw=1.8, ls="--", label=r"sequential, $n > 4$ (as 4)")
    ax.set(yscale="log", xlim=(6, 40), ylim=(1e-8, 2.0), xlabel="energy absorbed (eV)", ylabel="probability of the event")
    ax.set_title(r"(a) C$_{24}$H$_{12}^+$ ($N_{\rm H,0}$)", fontsize=12)
    legend(ax, fontsize=9.5, loc="lower right")
    ticks(ax)
    g0 = 0.3
    for (lab, pop), (c, ls) in zip(pops.items(), ((COL[4], "-"), (COL[1], "-"), (COL[3], ":"))):
        d = pop._chain_distributions(env_of(g0))[0]
        bx.plot(np.arange(d.size), d, "o", color=c, ms=4.5, ls=ls, lw=1.3, label=rf"{lab}: $f(N_{{\rm H,0}})$ = {d[-1]:.3f}")
        print(f"C24H12 at G0 {g0}: {lab}: f(N_H0) {d[-1]:.4f}, <N_H> {d @ np.arange(d.size):.3f}")
    bx.set(yscale="log", ylim=(1e-6, 2.0), xlabel=r"$N_{\rm H}$", ylabel=r"$f(N_{\rm H})$")
    bx.set_title(r"(b) C$_{24}$H$_{12}$ at $G_0 = 0.3$", fontsize=12)
    legend(bx, fontsize=9.5, loc="lower left")
    ticks(bx)
    save(fig, out / "sequential.png")


FIGURES = ("loss_rates", "distribution", "intact_share", "h2", "tornado", "sequential")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    ap.add_argument("--only", nargs="*", choices=FIGURES, default=FIGURES)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    style()
    lib = library()
    mols = three(lib)
    need = {"loss_rates", "distribution", "intact_share", "h2"} & set(a.only)
    pops = [population([m]) for m in mols] if need else []
    if "loss_rates" in a.only:
        fig_loss_rates(pops, a.outdir)
    if "distribution" in a.only:
        fig_distribution(pops, a.outdir)
    if "intact_share" in a.only:
        fig_intact(pops, a.outdir)
    if "h2" in a.only:
        fig_h2(pops, a.outdir)
    if "tornado" in a.only:
        fig_tornado(lib, a.outdir)
    if "sequential" in a.only:
        fig_sequential(lib, a.outdir)


if __name__ == "__main__":
    main()
