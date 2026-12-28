"""What the hydrogenation of PAHs changes, per (Z, N_H) state: the observables of pahchem's joint (Z, N_H) chain.

No RAMSES reader since 2026-11-24 (RAMSES solves the PAH hydrogenation in equilibrium per cell, the charge-averaged
chain). Kept for the paused GSD side (``gsd/pah_kernels.py`` uses the joint APIs these weights come from) and
diagnostics: ``hydrogen_tables`` averages them over bins, ``hydrogen_tracking`` evolves states they score. They judge
the joint chain (``Params.hydrogen_chain = "joint"``) on what the hydrogenation changes, not on the state shares (the
literature review in results/carbon_plan/pah_hydrogenation_review/, 2026-11-15). Per molecule [per second, or erg
s^-1]:

- **carbon**: C atoms lost (``Population.destruction_rates``' "carbon"): the bare skeleton's destruction channels, the
  C2H2 loss of the emitting states N_H0 ... N_H0-3 (the super-hydrogenated states their own, none by default), the
  explosions past the top charge and the passages beyond the chain (a whole molecule each), the bare skeleton's C+ past
  an emission-limited top (one per charge), the thermal ions' knock-outs;
- **heating**: photoelectric heating (``Population.photoelectric_heating``); **cooling**: recombination cooling
  (``Population.recombination_cooling``);
- **h2**: H2 released (H2 loss and Eley-Rideal abstraction: the network's processes with ``h2_released``);
  **h_uptake**: H atoms taken by the molecule (the processes with dN_H > 0, H addition and associative detachment;
  ``Population.hydrogenation_summary``'s "h_uptake"). The gas loses h_uptake + Eley-Rideal H2 - the H atoms released
  (its "h_sink"): an Eley-Rideal H2 takes one H from the molecule and one from the gas;
- **absorbed**: the UV power absorbed (the denominator of ``photoelectric_heating``'s efficiency);
- **uv_aro**, **uv_ali**: absorbed power times the aromatic and the aliphatic CH count of the state. Each extra H
  makes a CH2 out of an aromatic CH (N_H0 - j aromatic CH, 2j aliphatic) until no aromatic CH is left; a
  dehydrogenated state has N_H aromatic CH. The 3.3 and 3.4 um bands follow these first moments (linear in each,
  Murga+22 App. A); their ratio times the band-strength ratio A3.4/A3.3 per bond (an input) is a proxy for I3.4/I3.3;
- the shares **bare** (N_H = 0), **dehydrogenated** (0 < N_H < N_H0), **intact**, **superh** (> N_H0), **at_cap**
  (the top of the ladder, N_H0 + ``superh_levels``: where it holds more than a few per cent the cap, not the chemistry,
  sets the super-hydrogenation), **cation**, **anion**, and **n_h** (<N_H>).

Each is a weight W[Z, N_H] per molecule (``state_weights``) on its ``Population.joint_networks`` network's charges and
nh_values, so that O = sum W F (``observe``) for any state F: a steady state, or one evolved along a path
(``hydrogen_tracking.evolve_piecewise``). At F = ``joint_fractions`` the weights give Population's own steady-state
functions (tests/test_pahchem_hydrogen_observables.py). Carbon, heating, cooling and absorbed are
``Population.joint_state_observables``' weights, which take the network's own rates (each N_H's shifted threshold, the
per-N_H attachment, the explosions) and each deposit's C2H2 in its source state's own share. (A provisional fallback
built from Population internals, for a pahchem without ``joint_state_observables``, was removed in clean-up topic 5b,
F-2: it was unreachable.)
"""
from __future__ import annotations

import numpy as np

OBSERVABLES = ("carbon", "heating", "cooling", "h2", "h_uptake", "absorbed", "uv_aro", "uv_ali",
               "bare", "dehydrogenated", "intact", "superh", "at_cap", "cation", "anion", "n_h")


def ch_counts(nh, nh0):
    """(aromatic, aliphatic) CH counts of N_H = ``nh`` (array) for a parent with N_H0 = ``nh0`` (module docstring)."""
    nh = np.asarray(nh)
    extra = np.maximum(nh - nh0, 0)
    aro = np.maximum(np.minimum(nh, nh0) - extra, 0)
    return aro, nh - aro


def state_weights(pop, env, nets=None):
    """[{name: W[Z, N_H]}] of every molecule of ``pop`` (a joint-chain ``population.Population``) at ``env``: the weights
    of ``OBSERVABLES`` on the charges and nh_values of its ``joint_networks`` (``nets``, built if not given)."""
    if not pop._joint_on():
        raise ValueError('state_weights needs Params.hydrogen_chain = "joint"')
    nets = pop.joint_networks(env) if nets is None else nets
    rates = pop.joint_state_observables(env)
    out = []
    for s, (mol, net) in enumerate(zip(pop.library, nets)):
        nh, z = np.asarray(net.nh_values), np.asarray(net.charges)
        nh0 = mol.nh
        w = {k: np.asarray(rates[s][k], dtype=float) for k in ("carbon", "heating", "cooling", "absorbed")}
        if any(v.shape != net.shape for v in w.values()):
            raise ValueError(f"{mol.name}: joint_state_observables' weights are not on its network's states")
        aro, ali = ch_counts(nh, nh0)
        w["uv_aro"], w["uv_ali"] = w["absorbed"] * aro[None, :], w["absorbed"] * ali[None, :]
        w["h2"] = sum((q.h2_released * q.rate for q in net.processes if q.h2_released), np.zeros(net.shape))
        w["h_uptake"] = sum((q.dnh * q.rate for q in net.processes if q.dnh > 0), np.zeros(net.shape))
        ones = np.ones(net.shape)
        for name, sel in (("bare", nh == 0), ("dehydrogenated", (nh > 0) & (nh < nh0)), ("intact", nh == nh0),
                          ("superh", nh > nh0), ("at_cap", (nh == nh.max()) & (nh > nh0))):
            w[name] = ones * sel[None, :]
        w["cation"], w["anion"] = ones * (z > 0)[:, None], ones * (z < 0)[:, None]
        w["n_h"] = ones * nh[None, :]
        out.append(w)
    return out


def observe(weights, f):
    """{name: sum W F} of one molecule's weights and its state f[Z, N_H] (or a stack [..., Z, N_H])."""
    f = np.asarray(f, dtype=float)
    return {k: (w * f).sum(axis=(-2, -1)) for k, w in weights.items()}


def steady_observables(pop, env):
    """{name: [s]}: ``OBSERVABLES`` of every molecule in the joint chain's steady state at ``env``: ``steady_state_closed``
    of its ``joint_networks``, built once (``joint_fractions`` solves the same networks)."""
    nets = pop.joint_networks(env)
    W = state_weights(pop, env, nets)
    obs = [observe(w, net.steady_state_closed()) for w, net in zip(W, nets)]
    return {k: np.array([o[k] for o in obs]) for k in OBSERVABLES}
