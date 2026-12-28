#!/usr/bin/env python3
"""The gas-phase C-H stretch intensity scale, ``baseline.GAS_STRETCH_SCALE``, from the literature.

The stretch scale is the lab / DFT ratio of the C-H stretch to the C-H out-of-plane (oop) intensity, applied to the
Einstein A of the stretch modes (``Params.stretch_scale``).

- **Adopted: Yang+17 section 2.** B3LYP/6-31G* puts the C-H stretch intensities of naphthalene, anthracene, pyrene and
  coronene 45 / 11 / 54 / 60 % above the gas-phase experiment, so the scale of each is log10 1 / (1 + x) and the
  constant is the median of the four. This takes the DFT oop intensities as right in absolute terms.
- **Check: Lemmens+23**, whose oop / stretch ratio factor 0.66 gives log10 0.66 = -0.18 dex by another method.
- **The matrix-isolation value**, ``MATRIX_STRETCH_SCALE`` = -0.29 dex (the median of 35 neutrals,
  check_lab_band_strengths.py), for comparison: matrix isolation weakens the stretches more than the gas phase does.

The gas-phase 3 um band is redistributed by Fermi resonances (Maltseva+15/16), so a harmonic stretch scale is an average
over the band. Both constants are calibrated on neutrals and applied to every charge; both are opt-in.

    python diagnostics/pahchem/check_gas_stretch_intensity.py [--outdir DIR]
"""
import argparse
from pathlib import Path

import numpy as np

from pycalima import _paths

#: Yang+17 section 2: B3LYP/6-31G* C-H stretch intensity above the gas-phase experiment (fraction)
YANG17_EXCESS = {"naphthalene": 0.45, "anthracene": 0.11, "pyrene": 0.54, "coronene": 0.60}
#: Lemmens+23: the oop / stretch intensity ratio factor
LEMMENS23_FACTOR = 0.66
#: check_lab_band_strengths.py: the matrix-isolation median [dex]
MATRIX_DEX = -0.29


def derive():
    """{"per_molecule": {name: dex}, "yang17_median": dex, "lemmens23": dex, "matrix": dex}."""
    per = {k: float(np.log10(1.0 / (1.0 + x))) for k, x in YANG17_EXCESS.items()}
    return {"per_molecule": per, "yang17_median": float(np.median(list(per.values()))),
            "lemmens23": float(np.log10(LEMMENS23_FACTOR)), "matrix": MATRIX_DEX}


def main():
    from pycalima.pahchem import baseline

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outdir", type=Path, default=_paths.get_plots_dir() / "pahchem")
    args = ap.parse_args()
    d = derive()
    for k, v in d["per_molecule"].items():
        print(f"  Yang+17 {k:12s} +{100 * YANG17_EXCESS[k]:.0f} %: {v:+.3f} dex")
    print(f"  Yang+17 median: {d['yang17_median']:+.3f} dex (adopted)")
    print(f"  Lemmens+23 x{LEMMENS23_FACTOR}: {d['lemmens23']:+.3f} dex (check)")
    print(f"  matrix isolation: {d['matrix']:+.2f} dex")
    gas = np.log10(baseline.GAS_STRETCH_SCALE)
    print(f"  baseline.GAS_STRETCH_SCALE = 10^{gas:+.3f}: reproduced to {abs(gas - d['yang17_median']):.3f} dex")
    print(f"  baseline.MATRIX_STRETCH_SCALE = 10^{np.log10(baseline.MATRIX_STRETCH_SCALE):+.3f}")
    figure(d, args.outdir)


def figure(d, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pycalima.plotting_style import use_calima_style

    use_calima_style()
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    names = list(d["per_molecule"])
    x = np.arange(len(names))
    ax.plot(x, list(d["per_molecule"].values()), "o", color="k", label=r"Yang+17, per molecule (gas)")
    ax.axhline(d["yang17_median"], color="k", lw=1.2, label=f"Yang+17 median, {d['yang17_median']:+.2f} dex (adopted)")
    ax.axhline(d["lemmens23"], color="C0", ls="--", lw=1.2, label=f"Lemmens+23, {d['lemmens23']:+.2f} dex (gas)")
    ax.axhline(d["matrix"], color="C3", ls=":", lw=1.5, label=f"matrix isolation, {d['matrix']:+.2f} dex (35 neutrals)")
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylim(-0.4, 0.05)
    ax.set_ylabel(r"$\log_{10}$ C--H stretch scale (lab/DFT)", fontsize=13)
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", bottom=True, left=True, top=True, right=True)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.tick_params(which="major", length=5)
    ax.tick_params(which="minor", length=2.6)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    outdir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(outdir / "D-fig1_ch_stretch_scale_by_source.png", dpi=200)
    plt.close(fig)
    print("saved", outdir / "D-fig1_ch_stretch_scale_by_source.png")


if __name__ == "__main__":
    main()
