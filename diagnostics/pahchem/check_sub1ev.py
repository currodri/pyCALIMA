"""How much absorption and anion photodetachment the population's 1 eV grid floor leaves out (clean-up topic 2, E1).

The population's photon grid started at 1 eV (the RTZ 1-5.6 eV group's edge) until this check found enough below it
to move ``population.E_PH_MIN_EV`` to 0.5 eV (E2, the user's decision); it still measures the share below 1 eV. On a
0.3-13.6 eV grid this measures, for C24/C54/C96 at Z = -1, 0, +1:

- the share of the absorbed energy, int E sigma F dE, below 1 eV (and what it adds to the population's 1-13.6 eV total);
- the same in absorbed photons;
- for the anions, the share of photodetachment by photons with EA < E < 1 eV: of the prompt WD01 detachment
  (``shared_physics.photodetachment_cross_section_vec``) and, as an upper bound, of every absorption above the EA.

Cross sections: the default Octopus library (``octopus_library``, positions "shifted", the shifted neutrals zero below
0.42 eV as ``build_library.shift_bands`` gives them with ``left=0``, F8), its TD-LDA positions, and ``sigma_amespahdb``
(clipped at 0) for comparison. Fields: blackbodies 2500-6000 K, Draine + old stars (r = 1, 10; ``fields.draine1978``),
Kurucz 10 000 K. EAs: coronene 0.47 eV (measured); C54 and C96 WD01's graphite rule (1.92, 2.42 eV), plus a coronene
scan. Writes E-fig1.

    python diagnostics/pahchem/check_sub1ev.py [--out DIR]
"""
import argparse
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.models.dust_charge.shared_physics import photodetachment_cross_section_vec
from pycalima.pahchem import fields, photo, uvlib

E = np.round(np.arange(0.3, 13.6 + 1e-9, 0.005), 6)
SIZES = (24, 54, 96)
CHARGES = (-1, 0, 1)
EA = {24: 0.47, 54: 1.92, 96: 2.42}
BB_T = (2500, 3000, 3500, 4000, 5000, 6000)


def sigma(option, nc, z):
    if option == "amespahdb":
        return np.clip(photo.sigma_amespahdb(nc, z, E), 0.0, None)
    s = uvlib.sigma_library(nc, z, E, positions=option)
    if option == "shifted" and z == 0:
        s = np.where(E < 0.02 + uvlib.library()["shift_ev"], 0.0, s)      # F8: nothing is transported below there
    return s


def field_set():
    out = {f"blackbody {t} K": fields.blackbody(t, 1.0, e_min=0.3, n=4000) for t in BB_T}
    out["Draine + old, r = 1"] = fields.draine1978(1.0, e_min=0.3, old_stars=1.0)
    out["Draine + old, r = 10"] = fields.draine1978(1.0, e_min=0.3, old_stars=10.0)
    out["Kurucz 10 000 K"] = fields.kurucz(10000, 1.0, e_min=0.3)
    return out


def shares(F, s):
    """(energy share below 1 eV, energy below 1 / energy at 1-13.6, photon share below 1 eV)."""
    lo = E < 1.0
    en = np.trapezoid(E * s * F, E)
    en_lo = np.trapezoid((E * s * F)[lo], E[lo])
    ph = np.trapezoid(s * F, E)
    ph_lo = np.trapezoid((s * F)[lo], E[lo])
    return en_lo / en, en_lo / (en - en_lo), ph_lo / ph


def detach_shares(F, s, ea):
    """(prompt WD01 detachment share from EA < E < 1 eV, absorption-above-EA share from EA < E < 1 eV)."""
    above, sub = E > ea, (E > ea) & (E < 1.0)
    pd = photodetachment_cross_section_vec(E, ea, -1)
    a = np.trapezoid(pd * F, E)
    b = np.trapezoid(np.where(sub, pd, 0.0) * F, E)
    c = np.trapezoid(np.where(above, s, 0.0) * F, E)
    d = np.trapezoid(np.where(sub, s, 0.0) * F, E)
    return (b / a if a > 0 else 0.0), (d / c if c > 0 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or _paths.get_plots_dir("pahchem/cleanup_2026-12/02-fields-absorption")
    out.mkdir(parents=True, exist_ok=True)
    flds = {k: f.flux_at(E) for k, f in field_set().items()}
    res = {}
    for opt in ("shifted", "tdlda", "amespahdb"):
        print(f"\n== {opt}: absorbed energy below 1 eV / total (0.3-13.6 eV) [and / the 1-13.6 eV total]; photons below 1 eV")
        print(f"{'field':22s} " + " ".join(f"C{nc}Z{z:+d}".rjust(19) for nc in SIZES for z in CHARGES))
        for fname, F in flds.items():
            row = []
            for nc in SIZES:
                for z in CHARGES:
                    r = shares(F, sigma(opt, nc, z))
                    res[(opt, fname, nc, z)] = r
                    row.append(f"{r[0]:6.3f}[{r[1]:5.3f}] {r[2]:5.3f}")
            print(f"{fname:22s} " + " ".join(x.rjust(19) for x in row))
    print("\n== anion photodetachment from EA < E < 1 eV: prompt WD01 share, absorption-above-EA share (default sigma)")
    for fname, F in flds.items():
        row = []
        for nc in SIZES:
            p, b = detach_shares(F, sigma("shifted", nc, -1), EA[nc])
            res[("detach", fname, nc)] = (p, b)
            row.append(f"C{nc} (EA {EA[nc]:.2f}) {p:6.3f} {b:6.3f}")
        print(f"  {fname:22s} " + "   ".join(row))
    print("\n== coronene anion, EA scan, Draine + old r = 1: prompt share, absorption share")
    for ea in (0.4, 0.47, 0.6, 0.8, 1.0):
        p, b = detach_shares(flds["Draine + old, r = 1"], sigma("shifted", 24, -1), ea)
        print(f"  EA {ea:.2f}: {p:.3f} {b:.3f}")
    worst = max((v[0], k) for k, v in res.items() if k[0] == "shifted" and not k[1].startswith("blackbody"))
    worst_d = max((v[1], v[0], k) for k, v in res.items() if k[0] == "detach" and not k[1].startswith("blackbody"))
    print(f"\nD4 test, default sigma and default field shapes (Draine + old, Kurucz): largest energy share below 1 eV "
          f"{worst[0]:.4f} at {worst[1]}; largest anion detachment share below 1 eV (absorption bound, prompt) "
          f"{worst_d[0]:.4f}, {worst_d[1]:.4f} at {worst_d[2]}")

    import matplotlib.pyplot as plt

    from pycalima.plotting_style import use_calima_style
    use_calima_style()
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    k = E <= 5.0
    for z, ls in ((-1, ":"), (0, "-"), (1, "--")):
        for opt, c in (("shifted", "C0"), ("tdlda", "C1"), ("amespahdb", "C2")):
            ax[0].semilogy(E[k], sigma(opt, 54, z)[k] / 54, ls, color=c, lw=1.0,
                           label=f"{opt}, Z = {z:+d}" if z == 0 or opt == "shifted" else None)
    ax[0].axvline(1.0, color="0.5", lw=0.8)
    ax[0].set_ylim(1e-22, 1e-16)
    ax[0].set_xlabel("photon energy [eV]")
    ax[0].set_ylabel(r"$\sigma$ per C [cm$^2$] (C$_{54}$)")
    ax[0].legend(frameon=False, fontsize=7)
    for nc, mk in zip(SIZES, "os^"):
        for z, c in zip(CHARGES, ("C2", "C0", "C3")):
            ax[1].plot(BB_T, [res[("shifted", f"blackbody {t} K", nc, z)][0] for t in BB_T], mk + "-", color=c, ms=4, lw=0.8,
                       label=f"C{nc} Z = {z:+d}")
    ax[1].axhline(0.03, color="0.5", ls="--", lw=0.8)
    ax[1].set_xlabel(r"blackbody $T$ [K]")
    ax[1].set_ylabel("absorbed energy below 1 eV / total")
    ax[1].set_yscale("log")
    ax[1].legend(frameon=False, fontsize=6, ncol=3)
    names = ["Draine + old, r = 1", "Draine + old, r = 10", "Kurucz 10 000 K"]
    x = np.arange(len(names))
    for j, (nc, z) in enumerate([(n, q) for n in SIZES for q in CHARGES]):
        ax[2].plot(x + 0.08 * (j - 4), [res[("shifted", n, nc, z)][0] for n in names], "os^"[SIZES.index(nc)],
                   color=("C2", "C0", "C3")[CHARGES.index(z)], ms=4)
    ax[2].plot(x, [res[("detach", n, 24)][1] for n in names], "kx", ms=7, label="C24- detachment (EA 0.47), bound")
    ax[2].axhline(0.03, color="0.5", ls="--", lw=0.8)
    ax[2].axhline(0.10, color="0.5", ls=":", lw=0.8)
    ax[2].set_xticks(x, ["Draine+old\n$r=1$", "Draine+old\n$r=10$", "Kurucz\n10 kK"])
    ax[2].set_ylabel("share below 1 eV")
    ax[2].set_yscale("log")
    ax[2].legend(frameon=False, fontsize=7)
    for a_ in ax:
        a_.minorticks_on()
        a_.tick_params(which="both", direction="in", bottom=True, top=True, left=True, right=True)
        a_.tick_params(which="major", length=5)
        a_.tick_params(which="minor", length=2.6)
    ax[2].tick_params(axis="x", which="minor", bottom=False, top=False)
    fig.tight_layout()
    p = out / "E-fig1_sub1ev.png"
    fig.savefig(p, dpi=200)
    print("figure:", p)


if __name__ == "__main__":
    main()
