#!/usr/bin/env python3
"""Where the energy of the ion reactions goes, per channel (clean-up topic 4, D-0 and D-1).

Charge transfer onto a neutral, X+ + PAH -> X + PAH+, releases IP(X) - IP(0); mutual neutralisation, X+ + PAH- ->
X + PAH, releases IP(X) - EA. Per molecule (C24H12, C54H18, C96H24, C216H36 of PAHdb v4.00 on the cold-limit ladder, the
defaults) and cell, against the photon power the molecule absorbs and the recombination deposit (captures x (IP + <E_k>)):

- ``ct``: the charge-transfer exothermicity, sum over ions with IP(X) > IP(0) of f(0) n(X) k_L (IP(X) - IP(0));
- ``ct_dep``: what ``Population._ion_heat`` deposits of it in PAH+ (since D-1 all of it, an upper bound; before, none
  below the hot-gas path);
- ``mn``: the mutual-neutralisation exothermicity f(-1) n(X) k_MN (IP(X) - EA), which no deposit takes (the atom's);
- ``ir``: the molecule's IR power (G0 x the bases' over the emission weights, plus ``deposit_powers``), ``pe`` and
  ``cool``: photoelectric heating and recombination cooling, all per molecule [eV s^-1].

``ir`` is weighted by ``emission_weights`` (the hydrogenation states that emit), while ``absorbed``, ``ct`` and
``ct_dep`` are per molecule at its intact N_H. So the IR change agrees with ``ct`` only where the emission weights put
the molecule at N_H0: the translucent cell, where G-heat was checked (0.9998-1.000). In the diffuse and PDR cells C24H12
is dehydrogenated, its weights at N_H0 ~0, and its IR change ~0 though ct is not.

Cells: the V14 diffuse cloud (C+, H+), a translucent cell (G0 0.1, n_H 500, n_e 0.07, 50 K; C+ and Mg+) and the NGC 7023
PDR (C+). ``--npz`` also writes these over a psi = G0 sqrt(T) / n_e sweep through n_e (ions scaled with it) in each cell.

Results (2026-12-14, before D-1), C24H12, C54H18, C96H24, C216H36, over the absorbed power: charge transfer 6e-4, 3e-4,
2e-4, 1e-4 in the diffuse cell; 0.019, 9e-4, 4e-4, 2e-4 in the translucent cell; 3e-5-7e-5 in the NGC 7023 PDR. Mutual
neutralisation 5e-6, 1.6e-3, 2.7e-3, 1.3e-3 (diffuse); 3.2e-3, 0.165, 0.119, 0.045 (translucent); <= 9e-5 (PDR). The
2-17 % of the code scan (c11a) is mostly mutual neutralisation; the charge transfer is large only for C24H12, whose
anion is rare. After D-1, ct_dep = ct in every cell and the translucent cell's IR power rises by 0.9998-1.000
x ct (C24H12-C216H36); the charge fractions do not change.

    check_ion_reaction_energy.py [--npz out.npz]
"""
import argparse

import numpy as np

from pycalima import _paths
from pycalima.pahchem import chemistry, dos
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment

NAMES = ("C24H12 (18)", "C54H18 (37)", "C96H24 (108)", "C216H36 (615)")
CELLS = {"V14 diffuse": Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None, ions=(("C+", 7e-3), ("H+", 1e-3))),
         "translucent": Environment("translucent", 0.1, 500.0, 0.07, 50.0, None, ions=(("C+", 0.07), ("Mg+", 1e-3))),
         "NGC 7023 PDR": Environment("NGC7023 PDR", 2600.0, 2e4, 3.2, 500.0, None, ions=(("C+", 2.8),))}
PSI = {"V14 diffuse": np.logspace(1.5, 5, 15), "translucent": np.logspace(0.5, 4, 15), "NGC 7023 PDR": np.logspace(3, 6, 13)}
KEYS = ("absorbed", "rec", "ct", "ct_dep", "mn", "ir", "pe", "cool")


def population():
    lib = [m for m in P.library_v400(cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index") if m.name in NAMES]
    return P.Population(lib, {"all": (1.0, 1e4)}, cache_dir=_paths.get_model_data_dir() / "pahchem_population_basis")


def at_psi(env, psi):
    """``env`` at psi through n_e, its ions scaled with n_e (one field shape per cell)."""
    q = env.g0 * np.sqrt(env.temperature_k) / psi / env.n_e
    return Environment(env.name, env.g0, env.n_h, env.n_e * q, env.temperature_k, None,
                       ions=tuple((i, n * q) for i, n in env.ions))


def budget(pop, env):
    """{key: [s]} per molecule [eV s^-1] (KEYS)."""
    shape = P.field_shape(env)
    f = pop.charge_matrix(env)
    n = len(pop.library)
    out = {k: np.zeros(n) for k in KEYS}
    out["absorbed"] = (f * pop._pe_stack(shape)[1]).sum(axis=1) * env.g0
    cap = pop._capture_rates(env.temperature_k) * env.n_e
    ke = pop._capture_energy(env.temperature_k)
    heat = pop._ion_heat(env)
    for s, mol in enumerate(pop.library):
        live = pop._live_charges(mol, shape)
        for z in live:
            i = z - pop.zmin
            if z + 1 in live and z < max(mol.charges):
                out["rec"][s] += f[s, i + 1] * cap[s, i + 1] * (float(P.state_threshold(mol, z)) + ke[s, i + 1])
                out["ct_dep"][s] += f[s, i] * sum(k * P.HEAT_NODES_EV[j] for j, k in heat.get((s, i), ()) if z == 0)
        for ion, x in env.ions:
            ipx = chemistry.IONS[ion][1]
            if -1 in live:
                ea = float(P.state_threshold(mol, -1))
                out["mn"][s] += f[s, -1 - pop.zmin] * x * chemistry.mutual_neutralisation(
                    mol.nc, mol.nh, -1, ion, env.temperature_k, pop.p.mn_efficiency) * (ipx - ea)
            ip0 = float(P.state_threshold(mol, 0))
            if 1 in live and ipx > ip0:
                out["ct"][s] += f[s, -pop.zmin] * x * chemistry.ion_neutral_rate(
                    mol.nc, mol.nh, ion, pop.p.ion_neutral_efficiency) * (ipx - ip0)
    w, E = pop.emission_weights(env), pop.state_powers(shape)
    out["ir"] = (env.g0 * (w * E).sum(axis=(1, 2)) + pop.deposit_powers(env).sum(axis=1)) / dos.CM_PER_EV
    out["pe"] = pop.photoelectric_heating(env)[0] / chemistry.EV_ERG
    out["cool"] = pop.recombination_cooling(env)[0] / chemistry.EV_ERG
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", default=None, help="also write the psi sweeps here")
    args = ap.parse_args()
    pop = population()
    names = [m.name.split(" ")[0] for m in pop.library]
    print("per molecule:", ", ".join(names))
    save = {}
    for cell, env in CELLS.items():
        b = budget(pop, env)
        print(f"\n{cell} (G0 {env.g0:g}, n_e {env.n_e:g}, T {env.temperature_k:g} K, ions {env.ions})")
        for k in ("ct", "ct_dep", "mn"):
            print(f"  {k:6s} / absorbed {np.array2string(b[k] / b['absorbed'], precision=4)}   / rec deposit "
                  f"{np.array2string(b[k] / b['rec'], precision=4)}")
        print(f"  IR / absorbed {np.array2string(b['ir'] / b['absorbed'], precision=5)}; pe / absorbed "
              f"{np.array2string(b['pe'] / b['absorbed'], precision=4)}; cooling / absorbed "
              f"{np.array2string(b['cool'] / b['absorbed'], precision=4)}")
        for k, v in b.items():
            save[f"{cell}|nominal|{k}"] = v
        if args.npz:
            sweep = [budget(pop, at_psi(env, p)) for p in PSI[cell]]
            save[f"{cell}|psi"] = PSI[cell]
            for k in KEYS:
                save[f"{cell}|{k}"] = np.array([x[k] for x in sweep])
    if args.npz:
        np.savez(args.npz, names=np.array(names), **save)
        print("wrote", args.npz)


if __name__ == "__main__":
    main()
