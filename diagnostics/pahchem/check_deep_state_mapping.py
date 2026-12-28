#!/usr/bin/env python3
"""The deeper-state mapping of the hydrogenation chain, bracketed (clean-up topic 5a, C1; UNRESOLVED U26).

The charge-averaged chain computes H and H2 loss on each state's own modes for N_H0 ... N_H0-3 only; deeper states take
the N_H0-2 rates (even class, H loss scaled by N_H) or the N_H0-3 ones (odd class), ``population._chain_rates``. That
mapping is ad hoc. This check builds the photon-driven loss tables of every member N_H0 ... 1 on its own stripped modes
(``PAHSpecies.stripped``, each member its own multiphoton cascade, ``population._loss_tables``) and solves the chain with
them, the deposits' losses and the addition kept as the default chain has them, against the default mapping. Neither is
right: stripped modes of deep states are themselves poor (U6: bare skeletons 0.08-0.18 of PAHdb's IR power), so the
shift between the two is the bracket. No PAHdb v4.00 or DIaL3 modes of dehydrogenated C24H12, C54H18 or C96H24 are in
the library (the DIaL3 states are clean-up topic 5b's), so the third variant of the plan is not here.

Prints, per molecule, f(N_H0), <N_H> and f(N_H = 0) of the two variants in the four c03 cells and along a G0 scan
(Draine without old stars, n_H 100, T 100 K, n_e 0.1 sqrt(G0)), and G0_half (f(N_H0) = 0.5) on that scan. Members 0-3
on own modes reproduce the bases' ladder tables (printed: the default chain against the own-mode chain with the mapping
kept). With ``--plot`` the figure C1-fig. Takes ~5 min on 4 workers (the own-mode tables, cached in ``--cache``).

Measured 2026-12-14: the reproduction holds to <= 3e-15; G0_half default / own modes C24 0.351 / 0.318 (0.91x), C54
1.56e3 / 844 (0.54x), C96 1.3e5 / 8.45e4 (0.65x). C24 is bare in every variant at the c03 cells (V14 <N_H> 0.18 / 0.08);
C54 and C96 do not move there. Own modes make the larger molecules less resistant, the direction BaselineModel takes.
"""
import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

NAMES = ("C24H12 (18)", "C54H18 (37)", "C96H24 (108)")
WINDOWS = {"all": (1.0, 1e4)}
CELLS = {
    "V14 diffuse": Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None, ions=(("C+", 7e-3), ("H+", 1e-3))),
    "NGC7023 PDR": Environment("NGC7023 PDR", 2600.0, 2e4, 3.2, 500.0, None, ions=(("C+", 2.8),)),
    "Orion Bar": Environment("Orion Bar", 3e4, 5e4, 7.0, 500.0, None, ions=(("C+", 7.0),), optical_isrf=0.0),
    "translucent": Environment("t", 0.1, 500.0, 0.07, 50.0, None, ions=(("C+", 0.07), ("Mg+", 1e-3))),
}
G0_SCAN = np.geomspace(1e-2, 1e6, 57)


def scan_env(g0, n_h=100.0):
    return Environment("x", g0, n_h, 0.1 * np.sqrt(g0), 100.0, None, optical_isrf=0.0)


def _own_job(args):
    mol, z, shape, de_cm, e_max_cm, p = args
    return own_tables(mol, z, shape, de_cm, e_max_cm, p)


def own_tables(mol, z, shape, de_cm, e_max_cm, p):
    """(H + protons, H2)[member k = 0 ... N_H0 - 1, node]: the photon-driven loss tables of N_H0 - k on its own modes,
    heated by state z's deposits in ``shape`` (as ``build_state_basis`` heats its ladder)."""
    inp = P._basis_inputs(mol, z, shape, de_cm, e_max_cm, p)
    h, _, _, _, _, e_dep = P._cascade_start(np.asarray(inp["freqs"], float), inp["einstein_a"], inp["nc"], z, inp["yield_"],
                                            shape, de_cm, e_max_cm, inp["sigma_scale"], inp["recomb_ev"],
                                            inp["threshold_ev"], inp["ionising_heat"], inp.get("electron_ev"),
                                            inp["uv_cross_section"], inp.get("detach_ea"), inp.get("rf_levels", ()))
    nodes = P.g0_nodes(shape)
    out_h, out_h2 = np.zeros((mol.nh, nodes.size)), np.zeros((mol.nh, nodes.size))
    if not np.any(h > 0.0):
        return out_h, out_h2
    sp = mol.species[z]
    solo = mol.edges.get("solo", 0)
    for k in range(mol.nh):
        n = mol.nh - k
        s_ = sp if k == 0 else sp.stripped(n)
        lh, lh2, kx = P._loss_tables(s_.freqs_cm, P._einstein_a(s_, p), n, bool(k % 2 == 0 and n > solo), h, p.h_even,
                                     p.h_odd, p.h2, None, e_dep, None, P.loss_extras(mol, z, n, p),
                                     parent_odd=mol.nh % 2 == 1, nodes=nodes, rf_levels=inp.get("rf_levels", ()))
        out_h[k] = lh + kx.get("Hp", 0.0)
        out_h2[k] = lh2
    return out_h, out_h2


class OwnModes:
    """Own-mode loss tables of every live state of ``pop``, per field shape, cached on disk."""

    def __init__(self, pop, cache, workers):
        self.pop, self.cache, self.workers, self.tabs = pop, Path(cache), workers, {}
        self.cache.mkdir(parents=True, exist_ok=True)

    def get(self, shape):
        if shape in self.tabs:
            return self.tabs[shape]
        pop = self.pop
        key = hashlib.sha1(repr((shape, [m.name for m in pop.library], pop.p, P.BASIS_VERSION)).encode()).hexdigest()[:16]
        f = self.cache / f"own_{key}.pkl"
        if f.exists():
            self.tabs[shape] = pickle.load(open(f, "rb"))
            return self.tabs[shape]
        jobs = [(s, z) for s, mol in enumerate(pop.library) for z in pop._live_charges(mol, shape)]
        args = [(pop.library[s], z, shape, pop.de_cm, pop.e_max_cm, pop.p) for s, z in jobs]
        if self.workers > 1:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=self.workers) as ex:
                res = list(ex.map(_own_job, args))
        else:
            res = [_own_job(a) for a in args]
        tabs = {(s, z): r for (s, z), r in zip(jobs, res)}
        pickle.dump(tabs, open(f, "wb"))
        self.tabs[shape] = tabs
        return tabs


def chains(pop, own, env, deep="own"):
    """{name: (f(N_H) default, f(N_H) own)} per molecule at ``env``; ``deep="mapped"`` keeps the default mapping below
    N_H0-3 with the own-mode tables above (the reproduction check)."""
    f = pop.charge_matrix(env)
    shape = P.field_shape(env)
    lh, lh2, k_add, per_mol, per_h = pop._chain_terms(env)
    tab_h, tab_h2, _, tab_hp = pop._ladders(shape)
    ph = np.einsum("sz,szk->sk", f, pop._interp_g0(tab_h, env.g0, shape) + pop._interp_g0(tab_hp, env.g0, shape))
    ph2 = np.einsum("sz,szk->sk", f, pop._interp_g0(tab_h2, env.g0, shape))
    T = own.get(shape)
    out = {}
    for s, mol in enumerate(pop.library):
        nh0, solo = mol.nh, mol.edges.get("solo", 0)
        d_def = np.asarray(pop._chain_distributions(env)[s])
        dep_h, dep_h2 = lh[s] - ph[s], lh2[s] - ph2[s]
        kH, kH2 = P._chain_rates(nh0, solo, dep_h, dep_h2, per_mol[s], per_h[s])    # the deposits, mapped as default
        oh, oh2 = np.zeros(nh0 + 1), np.zeros(nh0 + 1)
        for z in pop._live_charges(mol, shape):
            th, th2 = T[(s, z)]
            w = f[s, z - pop.zmin]
            oh[1:] += w * pop._interp_g0(th[::-1], env.g0, shape)                       # member k -> N_H = N_H0 - k
            oh2[1:] += w * pop._interp_g0(th2[::-1], env.g0, shape)
        if deep == "mapped":
            m4 = np.array([oh[nh0 - k] for k in range(4)]), np.array([oh2[nh0 - k] for k in range(4)])
            oh, oh2 = P._chain_rates(nh0, solo, *m4)
        kH, kH2 = kH + oh, kH2 + oh2
        kH[0] = kH2[0] = 0.0
        kH2[1] = 0.0
        d_own = P._chain_exact(kH, kH2, k_add[s]) if k_add[s] > 0 else P._chain_distribution_numpy(
            nh0, solo, np.zeros(4), np.zeros(4), 0.0)
        out[mol.name] = (d_def, d_own)
    return out


def stats(d, nh0):
    return d[nh0], float(d @ np.arange(d.size)), d[0]


def g0_half(g0, fi):
    fi = np.asarray(fi)
    i = np.nonzero((fi[:-1] >= 0.5) & (fi[1:] < 0.5))[0]
    if i.size == 0:
        return np.nan
    i = i[0]
    return float(10 ** np.interp(0.5, [fi[i + 1], fi[i]], np.log10([g0[i + 1], g0[i]])))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=_paths.get_model_data_dir() / "pahchem_population_basis" / "deep_own")
    ap.add_argument("--workers", type=int, default=P.default_workers())
    ap.add_argument("--library", type=Path, default=None, help="a pickled raw library_v400 (else built from PAHdb)")
    ap.add_argument("--plot", type=Path, default=None, help="write the figure C1-fig here")
    args = ap.parse_args()

    lib = pickle.load(open(args.library, "rb")) if args.library else P.library_v400(
        cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")
    by = {m.name: m for m in lib}
    pop = P.Population([by[n] for n in NAMES], WINDOWS, params=Params(),
                       cache_dir=_paths.get_model_data_dir() / "pahchem_population_basis")
    own = OwnModes(pop, args.cache, args.workers)

    print("reproduction (own-mode tables for N_H0 ... N_H0-3, the default mapping below): max |df| against the default")
    for g0 in (0.3, 2e3, 1e5):
        r = chains(pop, own, scan_env(g0), deep="mapped")
        print(f"  G0 {g0:g}: " + ", ".join(f"{k.split()[0]} {np.max(np.abs(a - b)):.1e}" for k, (a, b) in r.items()))

    print("\nthe c03 cells: f(N_H0), <N_H>, f(0); default mapping | own stripped modes for every member")
    for cell, env in CELLS.items():
        r = chains(pop, own, env)
        print(f"  {cell}")
        for name, (a, b) in r.items():
            nh0 = by[name].nh
            print(f"    {name:13s} default {stats(a, nh0)[0]:.3f} {stats(a, nh0)[1]:6.2f} {stats(a, nh0)[2]:.3f} | own "
                  f"{stats(b, nh0)[0]:.3f} {stats(b, nh0)[1]:6.2f} {stats(b, nh0)[2]:.3f}")

    print("\nG0 scan (Draine without old stars, n_H 100, T 100 K, n_e 0.1 sqrt(G0)): G0_half of f(N_H0)")
    res = {name: ([], []) for name in NAMES}
    for g0 in G0_SCAN:
        for name, (a, b) in chains(pop, own, scan_env(g0)).items():
            res[name][0].append(a)
            res[name][1].append(b)
    for name in NAMES:
        nh0 = by[name].nh
        fa = [d[nh0] for d in res[name][0]]
        fb = [d[nh0] for d in res[name][1]]
        ga, gb = g0_half(G0_SCAN, fa), g0_half(G0_SCAN, fb)
        print(f"  {name:13s} G0_half default {ga:.3g}, own modes {gb:.3g} ({gb / ga:.2f}x)")
        for g0, a, b in zip(G0_SCAN[::4], res[name][0][::4], res[name][1][::4]):
            print(f"      G0 {g0:8.2g}: f(N_H0) {a[nh0]:.3f} / {b[nh0]:.3f}, <N_H> {a @ np.arange(a.size):6.2f} / "
                  f"{b @ np.arange(b.size):6.2f}, f(0) {a[0]:.3f} / {b[0]:.3f}")
    if args.plot:
        plot(res, by, args.plot)


def plot(res, by, out):
    import matplotlib.pyplot as plt

    try:
        from pycalima.plotting_style import use_calima_style

        use_calima_style()
    except ImportError:
        pass
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for i, name in enumerate(NAMES):
        nh0 = by[name].nh
        x = G0_SCAN / 100.0
        ax.plot(x, [d[nh0] for d in res[name][0]], f"C{i}-", lw=2, label=f"{name.split()[0]} default mapping")
        ax.plot(x, [d[nh0] for d in res[name][1]], f"C{i}--", lw=2, label=f"{name.split()[0]} own stripped modes")
        ax.plot(x, [d[0] for d in res[name][1]], f"C{i}:", lw=1.2)
    ax.axvline(0.01, color="0.4", lw=1, ls="-.")
    ax.text(0.011, 0.55, "Andrews+16: coronene bare\nfor $G_0 \\geq 0.01\\,n({\\rm H})$", fontsize=7, color="0.3")
    ax.text(1.2e-4, 0.12, "Montillaud+13:\nC$_{24}$ 99.5\\,\\% bare", fontsize=7, color="0.3")
    ax.set(xscale="log", xlabel=r"$G_0/n_{\rm H}$ [cm$^3$] (Draine, $n_{\rm H} = 100$ cm$^{-3}$, $T = 100$ K)",
           ylabel=r"$f(N_{\rm H,0})$ (solid, dashed); $f(N_{\rm H}=0)$ own modes (dotted)", ylim=(-0.02, 1.02))
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True, bottom=True, left=True)
    ax.legend(fontsize=7, loc="center", bbox_to_anchor=(0.45, 0.28))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
