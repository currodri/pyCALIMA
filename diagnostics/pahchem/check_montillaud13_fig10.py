#!/usr/bin/env python3
"""Montillaud+13 Fig. 10 for C54H18: where 10/50/90 % is totally dehydrogenated.

Validates the ``montillaud13`` module (their model run through pahchem), not the default path (clean-up topic 5a, B3).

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
"""
import argparse
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.models.PAH_photophysics.PAH_photophysics import read_sections
from pycalima.pahchem.molecule import PAHSpecies
from pycalima.pahchem.montillaud13 import Montillaud13


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modes", choices=("parent", "stripped"), default="parent")
    ap.add_argument("--states-dir", type=Path, default=_paths.get_model_data_dir() / "PAH_states")
    ap.add_argument("--de-cm", type=float, default=100.0)
    args = ap.parse_args()

    sp = PAHSpecies.from_states_file(args.states_dir / "C54H18_0.dat")
    model = Montillaud13(sp, "C54", modes=args.modes, de_cm=args.de_cm)
    g0 = 10 ** np.arange(0.0, 4.01, 0.25)
    nh = 10 ** np.arange(1.0, 5.01, 0.25)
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
