#!/usr/bin/env python3
"""The cosmic-ray-induced UV photons that escape the H2 lines, from CRISpy, as pahchem.cr_uv's "crispy" source.

CRISpy (crispy_cr) excites the Lyman-Werner levels of H2 by cosmic-ray protons (x its heavy-nuclei factor 1.51) and
the secondary electrons of its Spencer-Fano degradation (MCCC cross sections), from the Padovani+18 L spectrum and
primary electrons attenuated by CSDA through N(H2). ``crispy_cr.radiation.cr_uv.escaping_line_photons`` gives the
photons per line that escape local trapping: cold para-H2 (all in v = 0, J = 0), the lines to (v'', J'') = (0, 0) and
(0, 1) opaque, the rest escaping, as CRISpy's own Padovani+24 comparison (tests/test_cr_uv.py) takes it. Its
emission is per *total* ionisation (zeta of CRISpy: protons x 1.51, primary electrons, secondaries); pahchem.cr_uv
normalises per *primary* zeta(H2), so the photons are multiplied by zeta_tot / zeta_prim at the same column.

Lines below the Lyman limit (91.18 nm, gas-absorbed) are dropped; Lyman alpha from H atoms is not in CRISpy's lines
(Heays+17's 15 %). The table is the cumulative photons per primary ionisation at every 0.05 nm (each line counted from
the first node above it; pahchem's field cells are 0.2 nm wide at 100 nm), the format of heays17_cr_uv_cumulative.csv.

Needs crispy_cr, its extracted H2 / Lyman-Werner caches and the MCCC tree; run with CRISpy's interpreter:
  CRISPY_MCCC_DIR=~/Documents/GitHub/MCCC_H2 ~/Documents/GitHub/CRISpy/.venv/bin/python \\
      diagnostics/pahchem/extract_crispy_cr_uv.py --out src/pycalima/data/external_data/pahchem/crispy_cr_uv_cumulative.csv
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np

import crispy_cr
from crispy_cr import _paths
from crispy_cr.cosmicrays import spectra
from crispy_cr.cosmicrays.degradation import Degradation
from crispy_cr.cosmicrays.excitation import CRExcitation, feeder_matrix
from crispy_cr.cosmicrays.transport import HEAVY_NUCLEI_FACTOR, IonisationModel, ionisation_rate
from crispy_cr.io.mccc import read_h2_elastic, read_h2_processes, read_h2_proton_processes, read_h2_rotational
from crispy_cr.molecule.electronic import LymanWernerLines
from crispy_cr.molecule.h2data import H2Data
from crispy_cr.radiation.cr_uv import LYMAN_LIMIT_UM, escaping_line_photons


def crispy_version() -> str:
    root = Path(crispy_cr.__file__).resolve().parents[2]
    out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log-n", type=float, default=21.0, help="log10 N(H2) of the column [cm^-2]")
    args = ap.parse_args()
    root = _paths.get_mccc_dir()
    h2, lw = H2Data.load(), LymanWernerLines.load()
    model = IonisationModel.build(spectra.PROTONS_L, spectra.ELECTRONS)
    deg = Degradation(read_h2_processes(root), elastic=read_h2_elastic(root))
    crx = CRExcitation(model, deg, read_h2_proton_processes(root), read_h2_rotational(root))
    n = 10.0**args.log_n
    r = crx.rates(n)
    _, _, info = feeder_matrix(h2, lw, r)
    jp = model.csda_p.attenuated(model.protons, model.E, n)
    je = model.csda_e.attenuated(model.electrons, model.E, n)
    z_prim = HEAVY_NUCLEI_FACTOR * ionisation_rate(jp, model.E, model.sigma_p) + ionisation_rate(je, model.E, model.sigma_e)
    x = np.zeros(h2.nlev)
    x[h2.index(0, 0)] = 1.0
    esc = np.where(np.isin(lw.lower, [h2.index(0, 0), h2.index(0, 1)]), 0.0, 1.0)
    per_total = escaping_line_photons(x, info["lw_excitation"] / r.zeta, lw, esc)
    lam_nm = 1e7 / lw.energy_cm
    keep = lam_nm >= LYMAN_LIMIT_UM * 1e3
    ratio = r.zeta / z_prim
    order = np.argsort(lam_nm[keep])
    lam, ph = lam_nm[keep][order], per_total[keep][order] * ratio
    cum = np.cumsum(ph)
    grid = np.round(np.arange(91.15, lam[-1] + 0.1, 0.05), 3)      # every line counted at the first node above it
    cum_grid = np.concatenate([[0.0], cum])[np.searchsorted(lam, grid, side="right")]
    print(f"N(H2) 1e{args.log_n:g}: zeta_tot / zeta_prim {ratio:.3f}; escaping photons above the Lyman limit "
          f"{per_total[keep].sum():.3f} per total, {cum[-1]:.3f} per primary ionisation "
          f"({per_total[~keep].sum():.3f} per total below it, dropped); Heays+17: 0.363 per primary")
    head = (f"# Cosmic-ray-induced UV photons escaping the H2 lines, cumulative from short wavelengths, per PRIMARY H2\n"
            f"# ionisation: CRISpy {crispy_version()} (crispy_cr.radiation.cr_uv.escaping_line_photons), Padovani+18 L protons\n"
            f"# (x 1.51 heavy nuclei) and primary electrons through N(H2) = 1e{args.log_n:g} cm^-2, Spencer-Fano secondaries (MCCC),\n"
            f"# cold para-H2 (v = 0, J = 0), lines to (0,0) and (0,1) opaque. CRISpy's per-total emission x zeta_tot / zeta_prim\n"
            f"# = {ratio:.4f}. Lines below 91.18 nm dropped; no Lyman alpha. diagnostics/pahchem/extract_crispy_cr_uv.py.\n")
    with open(args.out, "w") as f:
        f.write(head + "wavelength_nm,cumulative_photons_per_ionisation\n")
        for g, c in zip(grid, cum_grid):
            f.write(f"{g:.3f},{c:.6g}\n")


if __name__ == "__main__":
    main()
