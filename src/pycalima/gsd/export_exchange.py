"""Export each GSD chain's growth and sublimation constants for RAMSES-CALIMA (``gsd_exchange_Chain_NN.dat``).

One small text file per chain (under 1 kB), in the order of RAMSES's dust chemtypes, holding what the growth laws of
``gsd.exchange`` read (``GrowthOptions``, decided 2026-11-28):

- the formula unit: each element, its stoichiometry and mass [amu], and the unit's mass;
- the sticking ramp T_lo, T_hi [K] and, per element, the Esmerian+26 Table 2 coefficients (Mg carries Si's);
- the vapour of the 'reactants' and 'lebourlot12' laws: its unit mass, theta and its channels
  (A10, B10, mass, units per molecule, alpha0, alpha_T), J = sum_c n_c alpha_c P_c / sqrt(2 pi m_c k T);
- the GD89 constants of the 'gd89' law (P0, B, alpha, theta, unit mass);
- the sublimation gate's T_d.

The rest of each law is in closed form in the code (S(T), the ice coverage, the CO cut). Every file records the
pyCALIMA commit that wrote it.

    python -m pycalima.gsd.export_exchange --materials themis_ac silicate --output-dir DIR
"""
from __future__ import annotations

import argparse
import datetime
from pathlib import Path

from pycalima import _paths
from pycalima._provenance import provenance_string

from .exchange import sublimation_gate
from .materials import ELEMENT_AMU, ESMERIAN26, ESMERIAN26_PROXY, ESMERIAN26_T, get_material


def _f(x) -> str:
    return repr(float(x))


def chain_lines(material: str) -> list:
    """The file's lines for one material (``materials.get_material``)."""
    mat = get_material(material)
    g = mat.growth
    vap = mat.sublimation_model(g.vapour)
    gd = mat.sublimation_model("GD89")
    lines = ["# gsd_exchange: growth/sublimation constants of one GSD chain (pycalima.gsd.export_exchange)",
             f"# Code: {provenance_string()}",
             f"# material {mat.name} date {datetime.date.today().isoformat()}",
             f"rho {_f(mat.rho)}",
             f"formula {len(g.formula)}  # element nu m[amu]"]
    lines += [f"{e} {n} {_f(ELEMENT_AMU[e])}" for e, n in g.formula]
    lines += [f"m_F {_f(g.unit_mass_amu)}",
              f"ramp {_f(g.T_lo)} {_f(g.T_hi)}",
              f"esm26 {_f(ESMERIAN26_T[0])} {_f(ESMERIAN26_T[1])}  # element b0..b4"]
    lines += [f"{e} " + " ".join(_f(b) for b in ESMERIAN26[ESMERIAN26_PROXY.get(e, e)]) for e in g.elements]
    lines += [f"vapour {g.vapour} {_f(vap.unit_mass_amu)} {_f(vap.theta)} {len(vap.channels)}"
              "  # unit[amu] theta[K]; A10 B10 m units a0 aT"]
    lines += [f"{_f(c.A10)} {_f(c.B10_K)} {_f(c.mass_amu)} {int(c.units_per_molecule)} {_f(c.alpha0)} "
              f"{_f(c.alpha_T_K)}" for c in vap.channels]
    lines += [f"gd89 {_f(gd.P0_cm2s)} {_f(gd.B_K)} {_f(gd.alpha_gd89)} {_f(gd.theta)} {_f(gd.unit_mass_amu)}",
              f"gate {_f(sublimation_gate(vap))}"]
    return lines


def write_chain(material: str, path) -> Path:
    """Write one chain's file; returns its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chain_lines(material)) + "\n")
    return path


def export(materials, output_dir=None) -> list:
    """``gsd_exchange_Chain_NN.dat`` for each material, NN = 01, 02, ... in the given (RAMSES chemtype) order."""
    out = Path(output_dir) if output_dir else _paths.get_model_data_dir(create=True) / "gsd_tables"
    return [write_chain(m, out / f"gsd_exchange_Chain_{k:02d}.dat") for k, m in enumerate(materials, start=1)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--materials", nargs="+", required=True, help="the chains' materials, in RAMSES's chemtype order")
    ap.add_argument("--output-dir", default=None, help="default: model_data/gsd_tables")
    a = ap.parse_args(argv)
    for p in export(a.materials, a.output_dir):
        print(p, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
