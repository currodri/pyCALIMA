#!/usr/bin/env python3
"""Which (E0, sigma) West+18's own k(E) imply: the convention behind the code's degeneracies (clean-up topic 5a, C2).

West+18 (PCCP 20, 7195) publish (E0, dS(1000 K)) per reaction in Table 1 and, in the ESI (Table S1, dataset
``west2018-esi``), each reaction's B3LYP reactant and transition-state frequencies and the k(E) of their fit. Their
eq. 1 is RRKM with "sigma the reaction degeneracy" and N_TS, rho "vibrational and rotational"; sigma is not printed.
The code takes sigma = N_H for the first H and 1 for the radical's second H (``population._h_values``), and the
test ``test_rrkm_reproduces_west2018_esi_rates`` already shows that 7 reactions (``WEST_CLEAN``) match Table 1's E0
with an integer sigma on vibrations alone.

For every reaction of Table 1 this check feeds the ESI's own reactant and TS frequencies into RRKM and fits the ESI
ln k(E) for (E0, sigma) (E0 from the flatness of ln(k_ESI / k(E; E0, 1)) over the ESI's energies, sigma from its
level), in three state counts: vibrations only (``rates.rrkm``), and with a 2D or a 3D classical external rotor
convolved into both N_TS and rho with the same constants (the ESI gives none for the TS, "--"). It also reports the E0
implied at sigma = N_H (the reactant's H count) and at sigma = 1, and the share of coronene+'s E(k = 1e4 s^-1) gap
(ESI 13.27 eV against the code's 13.65 eV) that the mode set (PAHdb against West's frequencies) and the TS (the code's
dS builder against West's TS) carry. No code changes follow from it: if the first-H sigma = N_H is not West's
convention, that is a question for the user.

Measured 2026-12-14 (vibrations only). That the ESI's k(E) are vibrational rests mainly on R20's exact integer sigma
12.00 at rms 0.000: a 2D rotor also fits R20 (sigma 12.17, rms 0.001), and the rotors worsen the other clean fits only
slightly. Per reaction:
the ESI k(E) of R1, R4, R5, R7, R16, R25 fit sigma 1, R10 sigma 5, R18 sigma 2, R24 (first H, N_H 14) sigma 2 and R20
(coronene+, first H) sigma 12 = N_H, all with rms ~0. R8, R11, R14, R15, R17, R19 fit no constant sigma (rms 0.16-0.5);
R12, R21, R22, R23 give sigma ~0 (a mismatched TS column, presumably). So sigma = N_H holds for coronene+, where the 12 H
are equivalent; elsewhere the ESI's sigma is per site, and the second H is not always 1. Coronene+'s E(k = 1e4): ESI
13.275 eV, code 13.653 eV; of the +0.378 eV gap the ESI's own E0 (4.339 eV implied, Table 1 4.41) carries +0.284 eV
(~75 %), PAHdb's modes against West's +0.104 and the TS builder -0.010: the factor 1.65 is an E0 offset, not a
degeneracy. The per-reaction sigma and E0 above are the output's "Summary" lines (for the docs; per-site sigma is a later
study, UNRESOLVED).

Run (needs the west2018-esi dataset: ``calima-fetch-data import west2018-esi ...``); ~10 min (the grid search).
"""
import argparse
import pickle
import re
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import convolve

from pycalima import _paths
from pycalima.pahchem import dos, labdata, rates

EV = dos.CM_PER_EV
ROT_BIN_CM = 10
FIRST_H = (1, 5, 8, 11, 14, 17, 19, 20, 21, 24)
SECOND_H = (4, 7, 10, 12, 16, 18, 23, 25)
H2 = (15, 22)


def n_h(formula):
    return int(re.match(r"C\d+H(\d+)", formula).group(1))


def k_rrkm(rx, ts, E0_cm, sigma, rot, e_max):
    """RRKM on a 1 cm^-1 grid: vibrations (rot 0) or with a classical external rotor of ``rot`` (2 or 3) degrees of
    freedom convolved into both the reactant density and the TS sum of states (identical rotational constants: the
    constants cancel, the convolution does not)."""
    if rot == 0:
        grid, c = dos.beyer_swinehart(rx, e_max, 1.0)
        return grid, rates.rrkm(grid, c, ts, E0_cm, degeneracy=sigma, window_cm=1.0)
    grid, c = dos.beyer_swinehart(rx, e_max, 1.0)
    _, ct = dos.beyer_swinehart(ts, e_max, 1.0)
    # rebinned to ROT_BIN_CM and convolved directly (sums of positive terms: an FFT loses the low-energy states to
    # round-off against the high-energy ones, which are ~1e30 larger)
    nb = grid.size // ROT_BIN_CM
    c10 = c[:nb * ROT_BIN_CM].reshape(nb, ROT_BIN_CM).sum(axis=1)
    ct10 = ct[:nb * ROT_BIN_CM].reshape(nb, ROT_BIN_CM).sum(axis=1)
    e10 = (np.arange(nb) + 0.5) * ROT_BIN_CM
    ker = e10 ** (rot / 2.0 - 1.0)                       # classical rotor density ~ E^(r/2 - 1)
    rho = convolve(c10, ker, method="direct")[:nb] / ROT_BIN_CM
    wt = np.cumsum(convolve(ct10, ker, method="direct")[:nb])
    with np.errstate(divide="ignore"):
        lw = np.log(wt)
        n_ts = np.where(e10 - E0_cm > e10[0], np.exp(np.interp(e10 - E0_cm, e10, lw, left=-np.inf)), 0.0)
        k = np.where(rho > 0, sigma * rates.C_CM_S * n_ts / rho, 0.0)
    return e10, k


def fit(r, rot, sigma_fixed=None):
    """(E0 [eV], sigma, rms of ln(k_ESI / k_fit)) of reaction ``r``'s ESI k(E)."""
    e_max = r.energy_cm.max() + 10.0
    ok = r.k_s > 0

    def resid(e0_ev):
        grid, k = k_rrkm(r.reactant_freqs_cm, r.ts_freqs_cm, e0_ev * EV, 1.0, rot, e_max)
        kk = np.interp(r.energy_cm[ok], grid, k)
        good = kk > 0
        if good.sum() < 0.8 * ok.sum():
            return None
        return np.log(r.k_s[ok][good]) - np.log(kk[good])

    def cost(e0_ev):
        d = resid(e0_ev)
        if d is None:
            return 1e3
        return float(np.mean((d - np.log(sigma_fixed)) ** 2)) if sigma_fixed else float(np.var(d))

    e_hi = (r.energy_cm[ok].min()) / EV - 0.02
    grid_e0 = np.arange(0.5, e_hi, 0.02)
    c = [cost(e) for e in grid_e0]
    e_best = grid_e0[int(np.argmin(c))]
    res = minimize_scalar(cost, bounds=(max(0.3, e_best - 0.05), min(e_hi, e_best + 0.05)), method="bounded",
                          options={"xatol": 1e-4})
    d = resid(res.x)
    sig = float(np.exp(np.mean(d))) if sigma_fixed is None else sigma_fixed
    return float(res.x), sig, float(np.sqrt(np.mean((d - np.log(sig)) ** 2)))


def e_at(grid, k, k_target):
    """E [eV] where k(E) first reaches k_target."""
    i = np.nonzero(k >= k_target)[0]
    if i.size == 0 or i[0] == 0:
        return np.nan
    i = i[0]
    return float(np.interp(np.log(k_target), np.log(k[i - 1:i + 1]), grid[i - 1:i + 1])) / EV


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--library", type=Path, default=None, help="a pickled raw library_v400 (else built from PAHdb)")
    args = ap.parse_args()
    esi = labdata.west2018_esi()
    t1 = labdata.west2018_table1()

    print("Per reaction: Table 1 (E0, dS); the (E0, sigma) the ESI k(E) implies on the ESI's own frequencies, vibrations")
    print("only and with a 2D / 3D classical rotor (rms of ln k residual); E0 at sigma = N_H and at sigma = 1 (vib).")
    hdr = (f"{'R':>3} {'reactant':9} {'kind':6} {'T1 E0':>6} {'dS':>4} | {'vib E0':>6} {'sigma':>6} {'rms':>6} | "
           f"{'2D E0':>6} {'sigma':>6} {'rms':>6} | {'3D E0':>6} {'sigma':>6} {'rms':>6} | {'N_H':>3} {'E0@N_H':>6} "
           f"{'rms':>6} | {'E0@1':>6} {'rms':>6}")
    print(hdr)
    rows = {}
    for n in sorted(esi):
        r = esi[n]
        row = t1.loc[n]
        kind = "1st H" if n in FIRST_H else "2nd H" if n in SECOND_H else "H2" if n in H2 else "C-loss"
        nh = n_h(row["reactant"])
        v, r2, r3 = fit(r, 0), fit(r, 2), fit(r, 3)
        fn = fit(r, 0, sigma_fixed=float(nh))
        f1 = fit(r, 0, sigma_fixed=1.0)
        rows[n] = (kind, nh, v, r2, r3, fn, f1)
        print(f"{n:3d} {row['reactant']:9} {kind:6} {row['E0_eV']:6.2f} {row['dS_J_K_mol']:4.0f} | {v[0]:6.3f} {v[1]:6.2f} "
              f"{v[2]:6.3f} | {r2[0]:6.3f} {r2[1]:6.2f} {r2[2]:6.3f} | {r3[0]:6.3f} {r3[1]:6.2f} {r3[2]:6.3f} | {nh:3d} "
              f"{fn[0]:6.3f} {fn[2]:6.3f} | {f1[0]:6.3f} {f1[2]:6.3f}", flush=True)

    print("\nSummary (vibrations only, the convention the ESI's own k(E) follow if their rms is small):")
    for kind in ("1st H", "2nd H", "H2"):
        sel = [(n, x) for n, x in rows.items() if x[0] == kind]
        print(f"  {kind}: " + "; ".join(f"R{n} sigma {x[2][1]:.2f} (N_H {x[1]}), E0 {x[2][0]:.2f} vs Table "
                                         f"{t1.loc[n, 'E0_eV']:.2f}" for n, x in sel))

    # coronene+: the E(k = 1e4) gap, ESI 13.27 against the code's 13.65 eV
    r = esi[20]
    e0, ds = t1.loc[20, "E0_eV"], t1.loc[20, "dS_J_K_mol"]
    e_max = 22.0 * EV
    out = {"ESI": e_at(r.energy_cm, r.k_s, 1e4)}
    g, k = k_rrkm(r.reactant_freqs_cm, r.ts_freqs_cm, e0 * EV, 12.0, 0, e_max)
    out["West reactant + West TS, sigma 12"] = e_at(g, k, 1e4)
    ts = rates.transition_state_for_entropy(r.reactant_freqs_cm, 3050.0, ds, n_scaled=5)
    g, k = k_rrkm(r.reactant_freqs_cm, ts, e0 * EV, 12.0, 0, e_max)
    out["West reactant + dS-built TS, sigma 12"] = e_at(g, k, 1e4)
    from pycalima.pahchem import population as P

    lib = pickle.load(open(args.library, "rb")) if args.library else P.library_v400(
        cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index", min_nc=24, max_nc=24)
    sp = next(m for m in lib if m.name == "C24H12 (18)").species[1]
    grid, c = dos.beyer_swinehart(sp.freqs_cm, e_max, 1.0)
    ts = rates.transition_state_for_entropy(sp.freqs_cm, 3050.0, ds, n_scaled=5)
    out["code: PAHdb modes + dS-built TS, sigma 12"] = e_at(grid, rates.rrkm(grid, c, ts, e0 * EV, degeneracy=12.0,
                                                                                 window_cm=1.0), 1e4)
    print("\ncoronene+ (R20) E(k = 1e4 s^-1) [eV]:")
    for name, v in out.items():
        print(f"  {name:45s} {v:.3f}")
    a, b, cc, d = out.values()
    print(f"  gap code - ESI {d - a:+.3f} eV: West's TS -> dS-built TS {cc - b:+.3f}, West's modes -> PAHdb {d - cc:+.3f}, "
          f"the ESI against West's own frequencies at Table 1's E0 and sigma 12 {b - a:+.3f}")
    v = rows[20][2]
    print(f"  the ESI's own k(E) imply E0 {v[0]:.3f} eV and sigma {v[1]:.2f} (Table 1: {e0} eV); at sigma 12, "
          f"E0 {rows[20][5][0]:.3f} eV")
    print(f"  of the gap, the ESI's own E0 carries {b - a:+.3f} eV ({(b - a) / (d - a):.0%}) and PAHdb's modes against West's "
          f"{d - cc:+.3f} eV: an E0 offset, not a degeneracy")
    r2 = rows[20][3]
    print(f"  vibrations only rests mainly on R20's integer sigma {v[1]:.2f} (rms {v[2]:.3f}); a 2D rotor fits it too "
          f"(sigma {r2[1]:.2f}, rms {r2[2]:.3f})")


if __name__ == "__main__":
    main()
