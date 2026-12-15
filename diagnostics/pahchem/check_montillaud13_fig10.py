#!/usr/bin/env python3
"""Montillaud+13 Fig. 10 for C54H18: where 10/50/90 % is totally dehydrogenated.

Validates the ``montillaud13`` module (their model run through pahchem) by default; ``--model population`` runs the
default path (Population's charge-averaged chain) instead (clean-up topic 5a, B3 and C4).

Runs pahchem.montillaud13 on a (G0, nH) grid at their Fig. 10 conditions
(Mathis ISRF, T = 100 K, n(H) = 0.5 nH, n_e = 1.4e-4 nH) and prints, for each
digitised contour point, log G0(ours) - log G0(theirs) at the same nH.

Measured, median offset (range): ``--modes parent`` rerun at clean-up topic 5a (2026-12-14; +1.5 / +1.2 / +1.0
on 2026-10-24), ``--modes stripped`` on 2026-10-24:

| Contour | ``--modes parent`` | ``--modes stripped`` |
|---|---|---|
| 10 % | +1.62 (+1.48 to +1.81) | +0.84 (+0.59 to +1.20) |
| 50 % | +1.38 (+1.03 to +1.49) | +0.59 (-0.05 to +0.95) |
| 90 % | +1.15 (+0.84 to +1.19) | +0.28 (-0.40 to +0.38) |

Before the 2026-10-20 stripping fix (pahchem-audit, C1) the stripped variant gave +0.46 / +0.25 / -0.08, and
+0.60 / +0.35 / +0.00 before the 2026-10-06 frequency fix.

``--modes parent`` is their model: Sect. 3.7 implies parent modes for every
hydrogenation state. ``stripped`` is a pahchem sensitivity variant. With
their A and E0 and PAHdb modes, our C54H18 threshold energy is 19.5 eV
against their 17 eV (coronene: 10.25 against 9.6). So their k(E) is ~10x
faster or their k_IR slower, through inputs they do not publish (Malloci
modes, Monte Carlo k_IR). Takes ~1 min with parent modes and ~10 min with
stripped modes.

``--model population`` (topic 5a C4, 2026-12-14, rerun after D1 on 2026-12-15 (review R6): the medians unchanged, C24's
crossing 0.0113 -> 0.0114; no tuning): Population's f(N_H = 0) for C54H18 on the same grid, in
the Draine field without old stars (Population has no Mathis shape), with the v400 library's PAHdb modes. Median
offsets +3.36 (+3.18 to +3.58) / +3.13 (+3.00 to +3.29) / +2.91 (+2.81 to +2.94): the default chain strips C54 at a
G0 ~10^3 times higher than Montillaud's model, ~1.7 dex beyond the ``montillaud13`` module's own parent-mode
reproduction. C24H12's f(N_H = 0) crosses 0.5 at G0/n(H) = 0.011 at every n_H (bare over the whole grid for
n_H <= 100), Andrews+16's coronene threshold 0.01 n(H). Takes ~2 min (bases cached).
"""
import argparse
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.models.PAH_photophysics.PAH_photophysics import read_sections
from pycalima.pahchem.baseline import Environment, Params
from pycalima.pahchem.molecule import PAHSpecies
from pycalima.pahchem.montillaud13 import Montillaud13


def population_grids(g0, nh, library=None, names=("C24H12 (18)", "C54H18 (37)")):
    """{name: f(N_H = 0)[g0, nh]} of Population's charge-averaged chain at Montillaud's conditions."""
    import pickle

    from pycalima.pahchem import population as P

    lib = pickle.load(open(library, "rb")) if library else P.library_v400(
        cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")
    by = {m.name: m for m in lib}
    pop = P.Population([by[n] for n in names], {"all": (1.0, 1e4)}, params=Params(),
                       cache_dir=_paths.get_model_data_dir() / "pahchem_population_basis")
    out = {n: np.zeros((g0.size, nh.size)) for n in names}
    for i, g in enumerate(g0):
        for j, n in enumerate(nh):
            env = Environment("m13", g, 0.5 * n, 1.4e-4 * n, 100.0, None, optical_isrf=0.0)
            for name, d in zip(names, pop._chain_distributions(env)):
                out[name][i, j] = d[0]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modes", choices=("parent", "stripped"), default="parent")
    ap.add_argument("--states-dir", type=Path, default=_paths.get_model_data_dir() / "PAH_states")
    ap.add_argument("--de-cm", type=float, default=100.0)
    ap.add_argument("--model", choices=("montillaud13", "population"), default="montillaud13")
    ap.add_argument("--library", type=Path, default=None, help="population: a pickled raw library_v400")
    args = ap.parse_args()

    nh = 10 ** np.arange(1.0, 5.01, 0.25)
    if args.model == "population":
        g0 = 10 ** np.arange(0.0, 5.51, 0.125)
        grids = population_grids(g0, nh, args.library)
        F = grids["C54H18 (37)"]
        c24 = grids["C24H12 (18)"]
        print("Population C24H12, G0 where f(N_H = 0) = 0.5 (G0/n(H) in brackets):")
        for j in range(0, nh.size, 4):
            c = c24[:, j]
            if c.min() < 0.5 < c.max():
                g = 10 ** np.interp(0.5, c, np.log10(g0))
                print(f"  n_H {nh[j]:7.0e}: G0 {g:.3g} ({g / (0.5 * nh[j]):.3g})")
            else:
                print(f"  n_H {nh[j]:7.0e}: f(N_H = 0) {c.min():.3f} to {c.max():.3f} over G0 {g0[0]:g} to {g0[-1]:g}")
        print("Population C54H18 f(N_H = 0) against Montillaud+13 Fig. 10:")
    else:
        sp = PAHSpecies.from_states_file(args.states_dir / "C54H18_0.dat")
        model = Montillaud13(sp, "C54", modes=args.modes, de_cm=args.de_cm)
        g0 = 10 ** np.arange(0.0, 4.01, 0.25)
        F = model.hydrogenation_grid(g0, nh)
    contours = read_sections("montillaud13_hydrogenation_fraction_C54.csv")
    for level, (x, y) in zip((0.1, 0.5, 0.9), contours):
        offsets = []
        for G, n in zip(np.array(x, float), np.array(y, float)):
            if not nh[0] <= n <= nh[-1]:
                continue
            j = np.interp(np.log10(n), np.log10(nh), np.arange(nh.size))
            column = np.array([np.interp(j, np.arange(nh.size), F[i]) for i in range(g0.size)])
            if column.min() < level < column.max():
                offsets.append(np.interp(level, column, np.log10(g0)) - np.log10(G))
        offsets = np.array(offsets)
        print(f"{level:.0%} contour: log G0 offset median {np.median(offsets):+.2f} "
              f"(range {offsets.min():+.2f} to {offsets.max():+.2f}, {offsets.size} points)")


if __name__ == "__main__":
    main()
