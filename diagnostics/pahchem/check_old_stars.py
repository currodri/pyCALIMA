"""The old-star light of the ISRF: three sets of MMP83-type dilution factors and what they do to PAH absorption.

- "shared": what pahchem took until clean-up topic 2 (2026-12-13), ``models.tools.radiation_fields``'s (7500, 4000,
  3000 K; W 1e-14, 1.65e-13, 4e-13): Paper I's 4000 K term with MMP83's 3000 K one.
- "MMP83": Mathis, Mezger & Panagia (1983) p. 213, section 2.1 (W 1e-14, 1.00e-13, 4e-13), as Li & Draine (2001)
  quote it; ``fields.MMP83_OLD_STARS``, pahchem's since 2026-12-13.
- "BD12": Brandt & Draine (2012), (7000, 4000, 3000 K; 1e-14, 1.65e-13, 5e-13).

Prints, per set, the photon absorption rates of C24/C54/C96 at Z = 0 and +1 (the default cross section) in the Draine
field plus the old stars (r = 1, population E_PH) and in the Mathis field, and the rates of the cross sections the
reproductions use in ``fields.mathis1983``; writes the figure D-fig1.

    python diagnostics/pahchem/check_old_stars.py [--out DIR]
"""
import argparse
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.pahchem import fields, photo, population

SETS = {"shared (before)": ((7500.0, 1.0e-14), (4000.0, 1.65e-13), (3000.0, 4.0e-13)),
        "MMP83 (now)": fields.MMP83_OLD_STARS,
        "BD12": ((7000.0, 1.0e-14), (4000.0, 1.65e-13), (3000.0, 5.0e-13))}
C_CGS = 2.99792458e10


def old_flux(E, stars):
    u = np.where((E > 0.0) & (E <= fields.MMP83_BREAK_EV), fields.mmp83_energy_density(E, stars), 0.0)
    return C_CGS * u / (E * fields.EV_ERG)


def mathis(stars, e_min=0.5):
    E = np.linspace(e_min, fields.LYMAN_EV, 1311)
    return fields.RadiationField(E, C_CGS * fields.mmp83_energy_density(E, stars) / (E * fields.EV_ERG), "Mathis")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or _paths.get_plots_dir("pahchem/cleanup_2026-12/02-fields-absorption")
    out.mkdir(parents=True, exist_ok=True)
    E = population.E_PH
    w = population._trapezoid_weights(E)
    rates = {}
    print("photon absorption rates, set / shared (before)")
    print(f"{'state':10s} {'field':18s} " + " ".join(f"{k:>16s}" for k in SETS))
    for nc in (24, 54, 96):
        for z in (0, 1):
            s = photo.sigma_uv(nc, z, E)
            for fname in ("Draine + old, r=1", "Mathis 0.5-13.6"):
                vals = []
                for stars in SETS.values():
                    if fname.startswith("Draine"):
                        F = population._unit_field(("draine",)).flux_on(E) + np.where(
                            E < fields.DRAINE_E_MIN_EV, old_flux(E, stars), 0.0)
                        vals.append(float(np.sum(s * F * w)))
                    else:
                        vals.append(mathis(stars).photon_rate(np.interp(mathis(stars).energy_ev, E, s)))
                rates[(nc, z, fname)] = vals
                print(f"C{nc} Z{z:+d}    {fname:18s} " + " ".join(f"{v / vals[0]:16.4f}" for v in vals))
    print("\nreproductions' cross sections in fields.mathis1983 (0.5-13.6 eV; maragkoudakis2020 from 0.1 eV), MMP83 / shared:")
    cases = [("li_draine C54 Z0", lambda e: photo.sigma_li_draine(54, 0, e), 0.5),
             ("li_draine C54 Z+1", lambda e: photo.sigma_li_draine(54, 1, e), 0.5),
             ("amespahdb N_C 50 Z0", lambda e: photo.sigma_amespahdb(50, 0, e), 0.1),
             ("amespahdb N_C 50 Z+1", lambda e: np.clip(photo.sigma_amespahdb(50, 1, e), 0, None), 0.1)]
    try:
        from pycalima.pahchem import malloci2007
        malloci2007.spectra()
        cases += [("Malloci coronene Z0", lambda e: photo.sigma_malloci_molecule("coronene", 0, e), 0.5),
                  ("Malloci coronene Z+1", lambda e: photo.sigma_malloci_molecule("coronene", 1, e), 0.5)]
    except Exception as exc:                                  # noqa: BLE001 - optional data
        print("  (Malloci spectra not fetched:", exc, ")")
    for name, sig, e0 in cases:
        r = [mathis(st, e0).photon_rate(sig(mathis(st, e0).energy_ev)) for st in SETS.values()]
        print(f"  {name:22s} " + " ".join(f"{v / r[0]:8.4f}" for v in r))

    import matplotlib.pyplot as plt

    from pycalima.plotting_style import use_calima_style
    use_calima_style()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    Eo = np.linspace(0.3, 5.04, 600)
    for (name, stars), ls in zip(SETS.items(), ("-", "--", ":")):
        ax[0].plot(Eo, Eo * old_flux(Eo, stars), ls, label=name)
    ax[0].set_xlabel("photon energy [eV]")
    ax[0].set_ylabel(r"$E\,F_E$ of the old stars [photons cm$^{-2}$ s$^{-1}$]")
    ax[0].set_title("solar-circle old-star light (MMP83 type)")
    ax[0].legend(frameon=False)
    labels, x = [], np.arange(6)
    for k, (name, _) in enumerate(SETS.items()):
        v = [rates[(nc, z, "Draine + old, r=1")][k] / rates[(nc, z, "Draine + old, r=1")][0]
             for nc in (24, 54, 96) for z in (0, 1)]
        ax[1].plot(x, v, "os^"[k], label=name)
    ax[1].set_xticks(x, [f"C{nc} Z{z:+d}" for nc in (24, 54, 96) for z in (0, 1)])
    ax[1].set_ylabel("absorption rate / shared set")
    ax[1].set_title(r"Draine + old stars ($r=1$), default $\sigma$")
    ax[1].legend(frameon=False)
    for a_ in ax:
        a_.minorticks_on()
        a_.tick_params(which="both", direction="in", bottom=True, top=True, left=True, right=True)
        a_.tick_params(which="major", length=5)
        a_.tick_params(which="minor", length=2.6)
    ax[1].tick_params(axis="x", which="minor", bottom=False, top=False)
    fig.tight_layout()
    p = out / "D-fig1_old_stars.png"
    fig.savefig(p, dpi=200)
    print("figure:", p)


if __name__ == "__main__":
    main()
