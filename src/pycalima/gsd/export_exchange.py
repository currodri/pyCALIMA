"""Export each GSD chain's growth and sublimation constants for RAMSES-CALIMA (``gsd_exchange_Chain_NN.dat``).

One small text file per chain (under 1 kB), in the order of RAMSES's dust chemtypes, holding what the growth laws of
``gsd.exchange`` read (``GrowthOptions``, decided 2026-11-28):

- the formula unit: each element, its stoichiometry and mass [amu], and the unit's mass;
- the sticking ramp T_lo, T_hi [K] and, per element, the Esmerian+26 Table 2 coefficients (Mg carries Si's);
- the vapour of the 'reactants' and 'lebourlot12' laws: its unit mass, theta and its channels
  (A10, B10, mass, units per molecule, alpha0, alpha_T), J = sum_c n_c alpha_c P_c / sqrt(2 pi m_c k T);
- the GD89 constants of the 'gd89' law (P0, B, alpha, theta, unit mass);
- the sublimation gate's T_d, of the sublimation per formula unit (``exchange.CellLaw.E``: V_F and theta_F; the
  user's decision of 2026-12-10). RAMSES computes theta_F from the vapour's theta and its V_F, V_u.

The rest of each law is in closed form in the code (S(T), the ice coverage, the CO cut). Every file records the
pyCALIMA commit that wrote it. ``--rho`` sets a chain's grain density where the run's (RAMSES ``sgrain``) differs from
the material's; the file then records both (the volume per formula unit V_F = m_F / rho is RAMSES's), and the vapour's
and GD89's theta and the sublimation gate are those at the given density.

    python -m pycalima.gsd.export_exchange --materials themis_ac silicate --output-dir DIR [--rho 1.6 3.3]
"""
from __future__ import annotations

import argparse
import datetime
from dataclasses import replace
from pathlib import Path

from pycalima import _paths
from pycalima._provenance import provenance_string

from .exchange import _AMU, formula_unit_kelvin, sublimation_gate
from .materials import ELEMENT_AMU, ESMERIAN26, ESMERIAN26_PROXY, ESMERIAN26_T, get_material


def _f(x) -> str:
    return repr(float(x))


def chain_lines(material: str, rho=None) -> list:
    """The file's lines for one material (``materials.get_material``); ``rho`` [g cm^-3] overrides its density."""
    mat = get_material(material)
    if rho is not None and not float(rho) > 0.0:
        raise ValueError(f"rho must be > 0, not {rho!r}")
    g = mat.growth
    vap = mat.sublimation_model(g.vapour)
    gd = mat.sublimation_model("GD89")
    if rho is not None:
        # theta ~ (m_unit / rho)^(2/3) and the gate (V_unit, theta) at the run's density, as RAMSES reads them and as
        # the mirror's cell takes them (its sublimation model at the grid's density)
        vap = replace(vap, density_gcm3=float(rho))
        gd = replace(gd, density_gcm3=float(rho))
    lines = ["# gsd_exchange: growth/sublimation constants of one GSD chain (pycalima.gsd.export_exchange)",
             f"# Code: {provenance_string()}",
             f"# material {mat.name} date {datetime.date.today().isoformat()}"
             + ("" if rho is None else f" rho override (the material's {_f(mat.rho)})"),
             f"rho {_f(mat.rho if rho is None else rho)}",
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
              f"gate {_f(_gate(vap, g, mat.rho if rho is None else rho))}"]
    return lines


def _gate(vap, g, rho):
    """The sublimation gate of the law's E per formula unit (``CellLaw``: V_F = m_F / rho, theta_F)."""
    V_F = g.unit_mass_amu * _AMU / float(rho)
    return sublimation_gate(vap, V=V_F, theta=formula_unit_kelvin(vap, V_F))


def write_chain(material: str, path, rho=None) -> Path:
    """Write one chain's file (``rho``: ``chain_lines``); returns its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chain_lines(material, rho)) + "\n")
    return path


def export(materials, output_dir=None, rho=None) -> list:
    """``gsd_exchange_Chain_NN.dat`` for each material, NN = 01, 02, ... in the given (RAMSES chemtype) order.
    ``rho``: one density per material (None: the materials'), each None or a value [g cm^-3]."""
    out = Path(output_dir) if output_dir else _paths.get_model_data_dir(create=True) / "gsd_tables"
    rho = [None] * len(materials) if rho is None else list(rho)
    if len(rho) != len(materials):
        raise ValueError(f"{len(rho)} densities for {len(materials)} materials")
    return [write_chain(m, out / f"gsd_exchange_Chain_{k:02d}.dat", r)
            for k, (m, r) in enumerate(zip(materials, rho), start=1)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--materials", nargs="+", required=True, help="the chains' materials, in RAMSES's chemtype order")
    ap.add_argument("--output-dir", default=None, help="default: model_data/gsd_tables")
    ap.add_argument("--rho", nargs="+", type=float, default=None,
                    help="the chains' grain densities [g cm^-3], one per material (default: the materials')")
    a = ap.parse_args(argv)
    for p in export(a.materials, a.output_dir, a.rho):
        print(p, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
