#!/usr/bin/env python3
"""The critical G0 of hydrogenation over West+18's own (E0, dS) pairs and the addition band (clean-up topic 5a, C3).

G0_half, where the intact share f(N_H0) of the charge-averaged chain falls to 0.5, of C24H12, C54H18 and C96H24 on a
Draine field without old stars (n_H 100, T 100 K, n_e 0.1 sqrt(G0)), one change at a time:

- ``h_odd`` replaced by each of West+18 Table 1's eight second-H pairs (R4, R7, R10, R12, R16, R18, R23, R25);
- ``h_even`` by each first-H pair of a normally hydrogenated reactant (R8, R11, R14, R17, R19, R20, R21);
- ``h2`` by R15 and R22;
- the neutral (and "as_neutral" anion) addition x0.1, x0.3, x3, x5 (``addition_neutral_scale``; films 0.7-13 A^2 per
  molecule against the code's 2.5, Thrower+12 and Mennella+12);
- the cation addition x0.5 (Betts+06's +-50 %) and x0.36 (5e-11, the closed-shell C10H7+ bound of Le Page+99a, which
  Montillaud+13 take for every odd state).

Moving along West's fitted pairs keeps each fit's E0-dS correlation, which +-0.2 eV on E0 alone does not; their error
bars (+-0.6-1.3 eV, +-28-100 J/K/mol) are far wider. Reported, not pass/fail; nothing is tuned to it. With ``--plot`` the
tornado C3-fig (log10 G0_half / default). The loss-parameter variants rebuild every basis in memory (~12 s each on 4
workers); ~5 min in all.

Measured 2026-12-14 (default G0_half 0.354 / 1.6e3 / 1.34e5 for C24 / C54 / C96), factor on G0_half over each group:
h_odd 0.76-1.4 / 0.31-6.4 / 0.33-2.9; h_even 0.95-1.0 / 0.52-1.0 / 0.53-1.0; h2 0.69-1.0 / 0.66-1.0 / 0.70-1.0; neutral
addition 0.10-4.9 / 0.30-2.6 / 0.81-1.4; cation addition 1.0 / 0.94-0.95 / 0.84-0.88. The second-H pair dominates for
C54 and C96, the neutral addition for C24.
"""
import argparse
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.pahchem import labdata
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

NAMES = ("C24H12 (18)", "C54H18 (37)", "C96H24 (108)")
WINDOWS = {"all": (1.0, 1e4)}
SECOND_H = (4, 7, 10, 12, 16, 18, 23, 25)
FIRST_H = (8, 11, 14, 17, 19, 20, 21)
H2 = (15, 22)


def env(g0):
    return Environment("x", g0, 100.0, 0.1 * np.sqrt(g0), 100.0, None, optical_isrf=0.0)


def g0_half(pop, s, nh0, lo=1e-3, hi=1e6, it=30):
    f = lambda g: pop._chain_distributions(env(g))[s][nh0] - 0.5                    # noqa: E731
    if f(lo) < 0 or f(hi) > 0:
        return np.nan
    a, b = np.log10(lo), np.log10(hi)
    for _ in range(it):
        m = 0.5 * (a + b)
        if f(10 ** m) > 0:
            a = m
        else:
            b = m
    return 10 ** (0.5 * (a + b))


def variants():
    B = Params()
    t1 = labdata.west2018_table1()
    pair = lambda n: (float(t1.loc[n, "E0_eV"]), float(t1.loc[n, "dS_J_K_mol"]))           # noqa: E731
    out = {"default": (B, True)}
    for n in SECOND_H:
        out[f"h_odd = R{n} {pair(n)}"] = (replace(B, h_odd=pair(n)), False)
    for n in FIRST_H:
        out[f"h_even = R{n} {pair(n)}"] = (replace(B, h_even=pair(n)), False)
    for n in H2:
        out[f"h2 = R{n} {pair(n)}"] = (replace(B, h2=pair(n)), False)
    for x in (0.1, 0.3, 3.0, 5.0):
        out[f"neutral addition x{x:g}"] = (replace(B, addition_neutral_scale=x), True)
    for x in (0.5, 0.36):
        out[f"cation addition x{x:g}"] = (replace(B, addition_cation=x * B.addition_cation), True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--library", type=Path, default=None, help="a pickled raw library_v400 (else built from PAHdb)")
    ap.add_argument("--plot", type=Path, default=None, help="write the tornado C3-fig here")
    args = ap.parse_args()
    lib = pickle.load(open(args.library, "rb")) if args.library else P.library_v400(
        cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")
    by = {m.name: m for m in lib}
    mols = [by[n] for n in NAMES]
    cache = _paths.get_model_data_dir() / "pahchem_population_basis"
    res = {}
    for name, (p, cached) in variants().items():
        pop = P.Population(mols, WINDOWS, params=p, cache_dir=cache if cached else None)
        res[name] = [g0_half(pop, s, m.nh) for s, m in enumerate(pop.library)]
        ref = res["default"]
        print(f"{name:34s} " + " | ".join(f"{m.name.split()[0]} G0_half {g:9.3g} ({g / r:5.2f}x)"
                                          for m, g, r in zip(mols, res[name], ref)), flush=True)
    span = {k: [np.nanmin([res[v][s] for v in res if v.startswith(k)]) / res["default"][s] for s in range(3)]
            + [np.nanmax([res[v][s] for v in res if v.startswith(k)]) / res["default"][s] for s in range(3)]
            for k in ("h_odd", "h_even", "h2", "neutral addition", "cation addition")}
    print("\nspan over each group, min / max factor on G0_half (C24, C54, C96):")
    for k, v in span.items():
        print(f"  {k:18s} " + ", ".join(f"{a:.2g}-{b:.2g}" for a, b in zip(v[:3], v[3:])))
    if args.plot:
        plot(res, args.plot)


def plot(res, out):
    import matplotlib.pyplot as plt

    try:
        from pycalima.plotting_style import use_calima_style

        use_calima_style()
    except ImportError:
        pass
    names = [k for k in res if k != "default"]
    ref = np.array(res["default"])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 6.2), sharey=True)
    y = np.arange(len(names))[::-1]
    for s, ax in enumerate(axes):
        v = np.log10(np.array([res[k][s] for k in names]) / ref[s])
        col = ["C0" if k.startswith("h_odd") else "C1" if k.startswith("h_even") else "C2" if k.startswith("h2")
               else "C3" if k.startswith("neutral") else "C4" for k in names]
        ax.barh(y, np.nan_to_num(v), color=col, height=0.7)
        ax.axvline(0.0, color="k", lw=0.8)
        ax.set(xlabel=r"$\log_{10}\,G_{0,1/2}/G_{0,1/2}^{\rm default}$",
               title=f"{NAMES[s].split()[0]}: $G_{{0,1/2}}$ = {ref[s]:.3g}")
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True, bottom=True, left=True)
        ax.tick_params(axis="y", which="minor", left=False, right=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([k.replace("_", r"\_") for k in names], fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
