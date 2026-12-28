#!/usr/bin/env python3
"""Pentacene- delayed detachment against Iida et al. 2021 (PRA 104, 043114), clean-up topic 4, E1.

Iida+21 stored C22H14- in an electrostatic ring and fitted its spontaneous and laser-induced neutral yields with a
statistical model: detachment rate k_d(E) by detailed balance (their eq. 2; k_d = 0.31 s^-1 at E = 2 eV and 2.6e4 s^-1
at 3.5 eV, Fig. 3a and Sect. III), IR emission with a common factor S_v = 1.7 on the DFT A coefficients (the 8 strongest
modes give k_v = 64.6 s^-1 at 2 eV, Fig. 3b), threshold 1.43 eV; and the survival probability f(E_ini) of an anion
started at E_ini (Fig. 10, Monte Carlo: ~1 below 1.8 eV, 0.5 near 2.5 eV, ~0 above 2.9 eV).

pahchem's ``attachment.Attachment`` builds the same k_d from the capture cross section 0.82 pi a^2 (a = 0.9 sqrt(N_C) A)
times the capture fraction f, and the IR cascade from the anion's modes. PAHdb v4.00 has no pentacene anion (UID 307
has charges 0, 1, 2), so the neutral's and the cation's modes and A (scaled as the population does,
``baseline.scaled_einstein_a``) stand in, with EA 1.392 eV (the Cagliari value). This prints, for both stand-ins:

- k_d(2.0 eV), k_d(3.5 eV) and their ratio at f = 1, against Iida's 0.31, 2.6e4 s^-1 and 8.4e4;
- k_IR(2.0 eV) against Iida's 64.6 s^-1 (8 modes, S_v 1.7 included);
- the survival 1 - P_det at f = 1, at the default f (``population.attachment_fraction``, size logistic) and at the
  "ea" logistic evaluated at EA 1.392 eV (the raw record has no EA, so the population's "ea" model would fall back to
  ``Params.attachment_fraction``), and where it crosses 0.5.

The population builds pentacene-'s ``Attachment`` with f = ``attachment_fraction`` (``statistical_detachment``), so at
the default f the model's anion detaches later (higher E) than at f = 1. With ``--fig`` it draws E-fig1.

Results (2026-12-14, grain 10 cm^-1 as in ``statistical_detachment``), neutral / cation stand-ins:

- k_d at f = 1: 2.1 / 2.1 s^-1 at 2 eV (Iida 0.31, x6.8) and 1.2e5 s^-1 at 3.5 eV (Iida 2.6e4, x4.6); ratio 5.6e4 / 5.8e4
  against 8.4e4 (x0.67 / x0.70; the test in tests/test_pahchem_attachment.py asks for x2);
- k_IR(2 eV) 5.2 / 37.5 s^-1 against Iida's 64.6;
- survival 0.5 at 2.04 / 2.24 eV (f = 1), 2.66 / 3.01 eV (default f 0.0033), 2.32 / 2.59 eV ("ea" f 0.049), against
  Iida's ~2.52 eV. At f = 1 the stand-ins detach too early, at the default f too late; Iida's curve lies between the
  "ea" and the size logistic: f = 0.0088 / 0.081 puts the 0.5 at 2.52 eV, 2.7x / 25x the size logistic's 0.0033.
  Without pentacene- modes the stand-ins' k_IR spans x7, so this brackets f rather than measures it.

    check_iida21_pentacene.py [--fig out.png]
"""
import argparse

import numpy as np

from pycalima import _paths
from pycalima.pahchem import chemistry, dos
from pycalima.pahchem import population as P
from pycalima.pahchem.attachment import Attachment
from pycalima.pahchem.baseline import Params, scaled_einstein_a

EA_EV = 1.392
IIDA_KD = {2.0: 0.31, 3.5: 2.6e4}
IIDA_KV_2EV = 64.6
#: Iida+21 Fig. 10, the Monte Carlo curve read by eye (about +-0.03 in f, +-0.03 eV)
IIDA_SURVIVAL = np.array([(1.8, 1.0), (2.0, 0.995), (2.1, 0.98), (2.2, 0.94), (2.3, 0.84), (2.4, 0.70), (2.5, 0.53),
                          (2.6, 0.33), (2.7, 0.16), (2.8, 0.06), (2.9, 0.015), (3.0, 0.0)])
E_EV = np.round(np.arange(1.40, 4.001, 0.02), 3)


def pentacene():
    lib = P.library_v400(cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")
    return next(m for m in lib if m.name == "C22H14 (307)")


def fractions(mol, params=Params()):
    """{label: f}: 1, the default (size) and the "ea" logistic at EA_EV (as ``attachment_fraction`` writes it)."""
    lo = params.attachment_f_low
    f_ea = lo + (1.0 - lo) / (1.0 + np.exp(-(EA_EV - params.attachment_ea_half) / params.attachment_ea_width))
    return {"f = 1": 1.0, "default (size)": P.attachment_fraction(mol, params), '"ea" logistic': float(f_ea)}


def attachment(mol, stand, f, grain_cm=10.0, params=Params()):
    """pentacene-'s ``Attachment`` with ``stand``'s modes as the anion's, to 4.4 eV of internal energy."""
    return Attachment(mol.species[0], stand, EA_EV, chemistry.disc_radius_cm(mol.nc),
                      e_excess_cm=(4.4 - EA_EV) * dos.CM_PER_EV, grain_cm=grain_cm, capture_fraction=f,
                      anion_einstein_a=np.asarray(scaled_einstein_a(stand, params), float))


def half_point(e, surv):
    """E where the survival crosses 0.5 (linear), nan if it does not."""
    i = np.flatnonzero((surv[:-1] >= 0.5) & (surv[1:] < 0.5))
    if not i.size:
        return np.nan
    i = i[0]
    return float(np.interp(0.5, [surv[i + 1], surv[i]], [e[i + 1], e[i]]))


def f_at_iida_half(mol, stand, target_ev=2.52):
    """f at which the stand-in's survival crosses 0.5 at Iida's ~2.52 eV (bisection in log f; k_d scales with f)."""
    lo, hi = np.log(1e-4), 0.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        p, _ = attachment(mol, stand, float(np.exp(mid))).delayed_detachment(E_EV * dos.CM_PER_EV)
        lo, hi = (lo, mid) if half_point(E_EV, 1.0 - p) < target_ev else (mid, hi)
    return float(np.exp(0.5 * (lo + hi)))


def run(mol):
    """{stand-in: {"kd", "kir", "surv": {f label: array}, "half": {...}, "f": {...}}}."""
    fs = fractions(mol)
    out = {}
    for label, stand in (("neutral modes", mol.species[0]), ("cation modes", mol.species[1])):
        r = {"f": fs, "surv": {}, "half": {}}
        for fl, f in fs.items():
            at = attachment(mol, stand, f)
            p, _ = at.delayed_detachment(E_EV * dos.CM_PER_EV)
            r["surv"][fl] = 1.0 - p
            r["half"][fl] = half_point(E_EV, 1.0 - p)
            if f == 1.0:
                r["e_cm"], r["kd_curve"] = at.energy_cm, at.k_detach
                r["kd"] = {e: float(np.interp(e * dos.CM_PER_EV, at.energy_cm, at.k_detach)) for e in IIDA_KD}
                r["kir"] = float(np.interp(2.0 * dos.CM_PER_EV, at.energy_cm, at.k_ir))
        r["f_iida"] = f_at_iida_half(mol, stand)
        out[label] = r
    return out


def report(res):
    iida_ratio = IIDA_KD[3.5] / IIDA_KD[2.0]
    print(f"pentacene- (C22H14 (307), PAHdb v4.00 stand-in modes, EA {EA_EV} eV; Iida+21 threshold 1.43 eV)")
    for label, r in res.items():
        kd = r["kd"]
        print(f"\n  {label}:")
        print(f"    k_d at f = 1: 2.0 eV {kd[2.0]:.3g} s^-1 (Iida 0.31), 3.5 eV {kd[3.5]:.3g} s^-1 (Iida 2.6e4); "
              f"ratio {kd[3.5] / kd[2.0]:.3g} (Iida {iida_ratio:.3g}, x{kd[3.5] / kd[2.0] / iida_ratio:.2f})")
        print(f"    k_IR(2.0 eV) {r['kir']:.3g} s^-1 (Iida 64.6, 8 modes with S_v 1.7)")
        print(f"    f that puts the survival's 0.5 at Iida's 2.52 eV: {r['f_iida']:.3g}")
        for fl, f in r["f"].items():
            s = r["surv"][fl]
            at = {e: float(np.interp(e, E_EV, s)) for e in (2.0, 2.5, 2.8)}
            print(f"    survival, {fl} (f {f:.4g}): 0.5 at {r['half'][fl]:.3f} eV (Iida ~2.52); at 2.0 / 2.5 / 2.8 eV "
                  f"{at[2.0]:.3f} / {at[2.5]:.3f} / {at[2.8]:.3f} (Iida 0.995 / 0.53 / 0.06)")


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pycalima.plotting_style import use_calima_style

    use_calima_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot(IIDA_SURVIVAL[:, 0], IIDA_SURVIVAL[:, 1], "k-", lw=2.2, label="Iida+21 Fig. 10 (Monte Carlo, by eye)")
    colours = {"f = 1": "C0", "default (size)": "C3", '"ea" logistic': "C2"}
    styles = {"neutral modes": "-", "cation modes": "--"}
    for label, r in res.items():
        for fl, f in r["f"].items():
            name = fl if f == 1.0 else f"{fl.replace(chr(34), '')}, f = {f:.3g}"
            ax.plot(E_EV, r["surv"][fl], ls=styles[label], color=colours[fl], lw=1.4, label=f"{label}, {name}")
    ax.axvline(EA_EV, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel(r"initial internal energy $E_{\rm ini}$ (eV)")
    ax.set_ylabel(r"survival $1 - P_{\rm det}$")
    ax.set_xlim(1.4, 4.0)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ins = ax.inset_axes([0.66, 0.52, 0.31, 0.42])
    for label, r in res.items():
        ins.semilogy(r["e_cm"] / dos.CM_PER_EV, np.where(r["kd_curve"] > 0, r["kd_curve"], np.nan), ls=styles[label],
                     color="C0", lw=1.2)
    ins.plot(list(IIDA_KD), list(IIDA_KD.values()), "ko", ms=4)
    ins.set_xlim(1.4, 4.0)
    ins.set_ylim(1e-3, 1e7)
    ins.set_xlabel(r"$E$ (eV)", fontsize=7)
    ins.set_ylabel(r"$k_d$, $f = 1$ (s$^{-1}$)", fontsize=7, labelpad=1)
    ins.tick_params(labelsize=6)
    for a in (ax, ins):
        a.tick_params(which="both", direction="in", top=True, right=True, bottom=True, left=True)
        a.minorticks_on()
    ax.set_title(r"E1: C$_{22}$H$_{14}^-$ survival against Iida+21 (stand-in modes, EA 1.392 eV)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fig", help="write E-fig1 here")
    args = ap.parse_args()
    res = run(pentacene())
    report(res)
    if args.fig:
        figure(res, args.fig)


if __name__ == "__main__":
    main()
