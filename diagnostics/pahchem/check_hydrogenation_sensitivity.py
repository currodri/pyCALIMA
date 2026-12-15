#!/usr/bin/env python3
"""The critical G0 of hydrogenation over West+18's own (E0, dS) pairs and the addition band (clean-up topic 5a, C3).

G0_half, where the intact share f(N_H0) of the charge-averaged chain falls to 0.5, of C24H12, C54H18 and C96H24 on a
Draine field without old stars (n_H 100, T 100 K, n_e 0.1 sqrt(G0)), one change at a time:

- ``h_odd`` replaced by each of West+18 Table 1's eight second-H pairs (R4, R7, R10, R12, R16, R18, R23, R25);
- ``h_even`` by each first-H pair of a normally hydrogenated reactant (R8, R11, R14, R17, R19, R20; not R21, C24H14+,
  a super-hydrogenated reactant);
- ``h2`` by R15 and R22;
- the neutral (and "as_neutral" anion) addition x0.1, x0.3, x3, x5 (``addition_neutral_scale``; films 0.7-13 A^2 per
  molecule against the code's 2.5, Thrower+12 and Mennella+12);
- the cation addition x0.5 (Betts+06's +-50 %) on every state, and x0.36 (5e-11, the closed-shell C10H7+ bound of Le
  Page+99a, which Montillaud+13 take for every odd state) on the odd states only (N_H0 - N_H odd, the radicals): the
  chain has one addition rate below N_H0, so this variant solves its cut recursion with that rate per state
  (``chain_odd``).

Moving along West's fitted pairs keeps each fit's E0-dS correlation, which +-0.2 eV on E0 alone does not; their error
bars (+-0.6-1.3 eV, +-28-100 J/K/mol) are far wider. Reported, not pass/fail; nothing is tuned to it. With ``--plot`` the
tornado C3-fig (log10 G0_half / default). The loss-parameter variants rebuild every basis in memory (~12 s each on 4
workers); ~5 min in all.

Measured at the post-D1 head (clean-up topic 5a, review R6, 2026-12-15; default G0_half 0.361 / 2.0e3 / 1.36e5 for
C24 / C54 / C96; 0.354 / 1.6e3 / 1.34e5 before D1), factor on G0_half over each group: h_odd 0.76-1.4 / 0.35-5.5 /
0.34-2.9; h_even 0.99-1.05 / 0.79-1.0 / 0.75-1.0; h2 0.68-1.0 / 0.69-1.0 / 0.71-1.0; neutral addition 0.11-4.9 /
0.66-2.2 / 0.83-1.4; cation addition x0.5 1.0 / 0.97 / 0.88, x0.36 on the odd states 1.0 / 0.98 / 0.92. The second-H
pair dominates for C54 and C96, the neutral addition for C24. ~3 min on 3 workers.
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
FIRST_H = (8, 11, 14, 17, 19, 20)
H2 = (15, 22)


def env(g0):
    return Environment("x", g0, 100.0, 0.1 * np.sqrt(g0), 100.0, None, optical_isrf=0.0)


def chain_odd(pop, e, s, scale):
    """f(N_H) of molecule s at ``e`` with the cations' share of the addition times ``scale`` from the odd states (N_H0 -
    N_H odd) only: the chain's rates (``Population._chain_terms``), its cut recursion with a per-state addition."""
    lh, lh2, k_add, per_mol, per_h = pop._chain_terms(e)
    mol = pop.library[s]
    nh0 = mol.nh
    kH, kH2 = P._chain_rates(nh0, mol.edges.get("solo", 0), lh[s], lh2[s], per_mol[s], per_h[s])
    zs = np.array(pop.zs)
    cation = float((pop._charge_deh(e)[s] * pop._addition_rates(e)[s])[zs > 0].sum())
    ka = np.array([k_add[s] - (1.0 - scale) * cation if (nh0 - m) % 2 == 1 else k_add[s] for m in range(nh0 + 1)])
    lf = np.full(nh0 + 1, -np.inf)
    lf[nh0] = 0.0
    for m in range(nh0 - 1, -1, -1):
        a = lf[m + 1] + np.log(kH[m + 1] + kH2[m + 1]) if kH[m + 1] + kH2[m + 1] > 0 else -np.inf
        b = lf[m + 2] + np.log(kH2[m + 2]) if m + 2 <= nh0 and kH2[m + 2] > 0 else -np.inf
        lf[m] = np.logaddexp(a, b) - np.log(ka[m])
    p = np.exp(lf - lf.max())
    return p / p.sum()


def g0_half(pop, s, nh0, lo=1e-3, hi=1e6, it=30, odd_scale=None):
    if odd_scale is None:
        f = lambda g: pop._chain_distributions(env(g))[s][nh0] - 0.5                # noqa: E731
    else:
        f = lambda g: chain_odd(pop, env(g), s, odd_scale)[nh0] - 0.5               # noqa: E731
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
    out = {"default": (B, True, None)}
    for n in SECOND_H:
        out[f"h_odd = R{n} {pair(n)}"] = (replace(B, h_odd=pair(n)), False, None)
    for n in FIRST_H:
        out[f"h_even = R{n} {pair(n)}"] = (replace(B, h_even=pair(n)), False, None)
    for n in H2:
        out[f"h2 = R{n} {pair(n)}"] = (replace(B, h2=pair(n)), False, None)
    for x in (0.1, 0.3, 3.0, 5.0):
        out[f"neutral addition x{x:g}"] = (replace(B, addition_neutral_scale=x), True, None)
    out["cation addition x0.5"] = (replace(B, addition_cation=0.5 * B.addition_cation), True, None)
    out["cation addition x0.36, odd states"] = (B, True, 0.36)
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
    for name, (p, cached, odd) in variants().items():
        pop = P.Population(mols, WINDOWS, params=p, cache_dir=cache if cached else None)
        res[name] = [g0_half(pop, s, m.nh, odd_scale=odd) for s, m in enumerate(pop.library)]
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
