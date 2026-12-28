"""Effective per-bin equilibrium ice model (ICE-I2), tracked ODE reference (ICE-I1), and icy modifiers (ICE-I3).

All fluxes are consistently expressed per **total grain surface area** ``4 pi a^2`` [molecules cm^-2 s^-1]:

- Accretion: ``F_acc = s_O(T_gas, T_d) * n_O * v_O(T_gas) / 4`` (Hollenbach & McKee 1979 Eq. 3.7 sticking).
- Photodesorption: ``F_pd = (G0 + G0_cr) * F0 * Y_pd / 4`` (Hollenbach et al. 2009; Oberg et al. 2009).
- Equilibrium thermal desorption: ``F_th = N_s * nu_0 * exp(-E_b / T_d)`` (Hollenbach+09 Table 1).
- Single-photon thermal-spike desorption: ``F_spike(a) = sum_g R_abs,g(a) * Delta_N(a, E_g) / (4 pi a^2)``
  from ``gsd.spikes.SpikeYieldTable`` (CODE D9).

With zero extra hydro tracers (RAMSES-ready), ``equilibrium_ice`` closes the oxygen budget in closed form
for ``f_bare`` when thick ice pins the gas-phase O density, and ``TrackedIceModel`` provides the pyCALIMA-only
per-bin ODE reference to measure equilibration timescales.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .exchange import H09_EB_H2O, H09_G0_CR_REF, H09_LAYERS, H09_V_O, H09_ZETA_CR_REF, hm79_o_sticking
from .spikes import C_L, N_S_H2O, NU_H2O, SpikeYieldTable


@dataclass(frozen=True)
class IceParams:
    """Physical constants of the H2O-dominated ice mantle model (total-area convention)."""

    N_s: float = N_S_H2O                 # cm^-2, surface binding site density
    nu_0: float = NU_H2O                 # s^-1, Hollenbach+09 vibrational frequency (2.6e12 s^-1)
    E_b_K: float = H09_EB_H2O            # K, H2O binding energy E_b / k_B (4800 K)
    F0: float = 1.0e8                    # photons cm^-2 s^-1 per Habing G0
    Y_pd: float = 3.0e-3                 # H2O+OH FUV photodesorption yield (Oberg+09 / RAMSES F0*Y=3e5)
    layers_per_h2o: float = H09_LAYERS   # total mantle monolayers per H2O monolayer (2.0)
    G0_cr_ref: float = H09_G0_CR_REF     # Habing, CR-induced FUV floor at zeta_cr_ref
    zeta_cr_ref: float = H09_ZETA_CR_REF # s^-1, reference CR ionisation rate
    gamma_ice: float = 370.0             # erg cm^-2, H2O ice surface energy (Dominik & Tielens 1997)


@dataclass
class IceState:
    """Per-bin equilibrium ice state returned by ``equilibrium_ice``."""

    f_bare: np.ndarray        # ice-free surface fraction in [0, 1]
    n_h2o: np.ndarray         # equilibrium H2O monolayers (ratio F_acc / F_des)
    n_O_gas: float            # effective gas-phase O density [cm^-3] after optional budget closure
    F_acc: np.ndarray         # total-area accretion flux [cm^-2 s^-1]
    F_des_phot: np.ndarray    # total-area FUV + CR-UV photodesorption flux [cm^-2 s^-1]
    F_des_th: np.ndarray      # total-area equilibrium thermal desorption flux [cm^-2 s^-1]
    F_des_spike: np.ndarray   # total-area single-photon thermal-spike desorption flux [cm^-2 s^-1]


def equilibrium_ice(a_bins, T_d, n_O: float, T_gas: float, G0: float, area_bins=None,
                    photons=None, G0_bg: float = 0.0, c_red: float = C_L, dark: bool = False,
                    G0_cr: float | None = None, zeta_cr: float | None = None,
                    spikes: SpikeYieldTable | None = None, params: IceParams = IceParams(),
                    close_o_budget: bool = True, q_abs_fn=None, photons_cr=None) -> IceState:
    """Per-bin equilibrium ice coverage (ICE-I2) in consistent total-area units.

    When ``close_o_budget=True`` and ``area_bins`` (grain surface area per cm^3, ``4 pi a^2 N``) is given,
    closes the oxygen budget ``n_O_gas + sum(A_i N_s n_h2o,i) == n_O`` in closed form (exact first-order
    solution in the sub-monolayer regime, and pinned gas O with thick-ice excess when ``n_O`` exceeds the
    surface desorption capacity).
    """
    a = np.atleast_1d(np.asarray(a_bins, float))
    Td = np.broadcast_to(np.asarray(T_d, float), a.shape).copy()
    T_f = max(float(T_gas), 0.0)
    n_O_tot = max(float(n_O), 0.0)

    # Effective Habing field including CR-induced UV floor
    G0_cr_base = params.G0_cr_ref if G0_cr is None else float(G0_cr)
    G0_cr_eff = G0_cr_base if zeta_cr is None else G0_cr_base * (max(float(zeta_cr), 0.0) / params.zeta_cr_ref)
    G0_eff = max(G0_cr_eff, 0.0) if dark else max(float(G0) + max(G0_cr_eff, 0.0), 0.0)

    # Total-area desorption fluxes [molecules cm^-2 s^-1]
    F_des_phot = np.full_like(a, 0.25 * G0_eff * params.F0 * params.Y_pd)
    F_des_th = params.N_s * params.nu_0 * np.exp(-np.minimum(params.E_b_K / np.maximum(Td, 1.0), 700.0))
    if spikes is not None:
        G0_sp = 0.0 if dark else (float(G0) if photons is None else float(G0_bg))
        F_des_spike = spikes.desorption_flux(a, photons=photons, G0_bg=G0_sp, c_red=c_red,
                                             dark=dark, q_abs_fn=q_abs_fn)
        if photons_cr is not None:
            F_des_spike = F_des_spike + spikes.desorption_flux(
                a, photons=photons_cr, G0_bg=0.0, c_red=c_red, dark=False, q_abs_fn=q_abs_fn
            )
    else:
        F_des_spike = np.zeros_like(a)
    F_des = F_des_phot + F_des_th + F_des_spike

    # Total-area accretion rate per unit n_O: k_acc,i = s_O(T_gas, T_d,i) * v_O(T_gas) / 4 [cm/s]
    s_o = hm79_o_sticking(T_f, Td)
    k_acc = 0.25 * s_o * (H09_V_O * math.sqrt(T_f))

    # Closed-form O budget closure (for f_bare only; does not mutate RTZ gas tracers)
    n_O_eff = n_O_tot
    n_h2o = None
    if close_o_budget and area_bins is not None and n_O_tot > 0.0:
        A = np.broadcast_to(np.asarray(area_bins, float), a.shape)
        denom_o = float(np.sum(A * k_acc))
        if denom_o > 0.0:
            n_O_pin = float(np.sum(A * F_des)) / denom_o
            if np.any((F_des <= 0.0) & (A * k_acc > 0.0)):
                n_O_lin = 0.0
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio_lin = np.where(F_des > 0.0, A * k_acc / np.where(F_des > 0.0, F_des, 1.0), 0.0)
                n_O_lin = n_O_tot / (1.0 + params.N_s * float(np.sum(ratio_lin)))
            if n_O_lin <= n_O_pin:
                n_O_eff = n_O_lin
            else:
                # Thick-ice regime: gas O pinned at n_O_pin; remaining O distributed into thick mantles
                n_O_eff = max(n_O_pin, 0.0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    n_base = np.where(F_des > 0.0, n_O_eff * k_acc / np.where(F_des > 0.0, F_des, 1.0), np.inf)
                thick = (A > 0.0) & (k_acc * n_O_tot > F_des)
                ice_thin = params.N_s * float(np.sum(np.where(thick, 0.0, A * n_base)))
                o_thick = max(n_O_tot - n_O_eff - ice_thin, 0.0)
                a_thick = float(np.sum(A[thick]))
                if a_thick > 0.0 and o_thick > 0.0:
                    n_extra = o_thick / (params.N_s * a_thick)
                    n_h2o = np.where(thick, n_extra, n_base)

    F_acc = n_O_eff * k_acc
    if n_h2o is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            n_h2o = np.where(F_acc <= 0.0, 0.0, np.where(F_des > 0.0, F_acc / F_des, np.inf))
    f_bare = np.exp(-np.minimum(params.layers_per_h2o * n_h2o, 700.0))
    return IceState(f_bare, n_h2o, n_O_eff, F_acc, F_des_phot, F_des_th, F_des_spike)


class TrackedIceModel:
    """Per-bin ODE tracked ice reference (ICE-I1, pyCALIMA validation only).

    Evolves per-bin H2O monolayer counts ``n_h2o[i]`` with exact oxygen conservation
    ``n_O_gas + sum_i A_i * N_s * n_h2o[i] == n_O_tot``.
    """

    def __init__(self, n_bins: int, params: IceParams = IceParams()):
        self.n_bins = int(n_bins)
        self.params = params
        self.n_h2o = np.zeros(self.n_bins, float)

    def ice_oxygen(self, area_bins) -> float:
        """Oxygen atoms locked in ice per cm^3 [cm^-3]."""
        A = np.asarray(area_bins, float)
        return float(np.sum(A * self.params.N_s * self.n_h2o))

    def f_bare(self) -> np.ndarray:
        return np.exp(-np.minimum(self.params.layers_per_h2o * self.n_h2o, 700.0))

    def step(self, dt: float, a_bins, area_bins, T_d, n_O_tot: float, T_gas: float, G0: float,
             photons=None, G0_bg: float = 0.0, c_red: float = C_L, dark: bool = False,
             G0_cr: float | None = None, zeta_cr: float | None = None,
             spikes: SpikeYieldTable | None = None, n_sub: int = 8) -> tuple[np.ndarray, float]:
        """Advance ``n_h2o`` over ``dt`` [s] preserving exact O conservation; returns ``(f_bare, n_O_gas)``."""
        dt_f = float(dt)
        if dt_f <= 0.0:
            n_O_g = max(float(n_O_tot) - self.ice_oxygen(area_bins), 0.0)
            return self.f_bare(), n_O_g
        a = np.asarray(a_bins, float)
        A = np.asarray(area_bins, float)
        Td = np.broadcast_to(np.asarray(T_d, float), a.shape)
        # Evaluate fixed desorption fluxes & accretion speed once per call
        eq = equilibrium_ice(a, Td, 1.0, T_gas, G0, area_bins=None, photons=photons, G0_bg=G0_bg,
                             c_red=c_red, dark=dark, G0_cr=G0_cr, zeta_cr=zeta_cr, spikes=spikes,
                             params=self.params, close_o_budget=False)
        k_acc = eq.F_acc / self.params.N_s               # monolayers s^-1 per unit n_O
        r_des = (eq.F_des_phot + eq.F_des_th + eq.F_des_spike) / self.params.N_s  # monolayers s^-1 at theta=1

        lam_O = float(np.sum(A * self.params.N_s * k_acc))
        n_steps = min(max(int(n_sub), int(math.ceil(lam_O * dt_f)), 1), 256)
        h = dt_f / n_steps
        for _ in range(n_steps):
            n_O_gas = max(float(n_O_tot) - self.ice_oxygen(A), 0.0)
            sub_ml = self.n_h2o <= 1.0
            n_O_bar = n_O_gas * (-math.expm1(-min(lam_O * h, 700.0)) / (lam_O * h)) if lam_O * h > 1e-8 else n_O_gas
            acc_ml = k_acc * n_O_bar
            x = r_des * h
            surv = np.exp(-np.minimum(x, 700.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                fac = np.where(x > 1e-8, -np.expm1(-np.minimum(x, 700.0)) / np.where(r_des > 0.0, r_des, 1.0),
                               h * (1.0 - 0.5 * x + x * x / 6.0))
            n_sub_next = self.n_h2o * surv + acc_ml * fac
            # Thick bins: split substep exactly if a bin crosses n_h2o = 1 downward
            net_des = r_des - acc_ml
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = np.where((~sub_ml) & (net_des > 0.0), (self.n_h2o - 1.0) / np.where(net_des > 0.0, net_des, 1.0), np.inf)
            crosses = (~sub_ml) & (t1 < h)
            h_rem = np.where(crosses, np.maximum(h - t1, 0.0), 0.0)
            x_rem = r_des * h_rem
            surv_rem = np.exp(-np.minimum(x_rem, 700.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                fac_rem = np.where(x_rem > 1e-8, -np.expm1(-np.minimum(x_rem, 700.0)) / np.where(r_des > 0.0, r_des, 1.0),
                                   h_rem * (1.0 - 0.5 * x_rem + x_rem * x_rem / 6.0))
            n_thick_next = np.where(crosses, surv_rem + acc_ml * fac_rem, np.maximum(self.n_h2o + (acc_ml - r_des) * h, 0.0))
            n_next = np.where(sub_ml, n_sub_next, n_thick_next)
            ice_O = float(np.sum(A * self.params.N_s * n_next))
            if ice_O > float(n_O_tot) and ice_O > 0.0:
                n_next *= float(n_O_tot) / ice_O
            self.n_h2o = np.maximum(n_next, 0.0)
        n_O_gas = max(float(n_O_tot) - self.ice_oxygen(A), 0.0)
        return self.f_bare(), n_O_gas


def ice_pair_gamma(gamma_bare: float, gamma_ice: float = 370.0) -> tuple[float, float, float]:
    """Return ``(gamma_bb, gamma_bi, gamma_ii)`` [erg cm^-2] using geometric mean ``gamma_ij = sqrt(gamma_i gamma_j)``."""
    gb = float(gamma_bare)
    gi = float(gamma_ice)
    return gb, math.sqrt(gb * gi), gi


def blend_icy_kernels(K_bb: np.ndarray, K_bi: np.ndarray, K_ii: np.ndarray, f_bare: np.ndarray) -> np.ndarray:
    """Blend bare-bare, bare-ice, and ice-ice collision kernels by per-bin surface coverage ``f_bare`` (ICE-I3).

    For pair ``(i, j)`` with bare fractions ``(f_i, f_j)``:
    ``K_ij = f_i f_j K_bb + [f_i (1 - f_j) + (1 - f_i) f_j] K_bi + (1 - f_i)(1 - f_j) K_ii``.
    Supports leading ``(n_bins, n_bins, ...)`` array shapes.
    """
    f = np.clip(np.asarray(f_bare, float), 0.0, 1.0)
    fi = f[:, None]
    fj = f[None, :]
    w_bb = fi * fj
    w_ii = (1.0 - fi) * (1.0 - fj)
    w_bi = 1.0 - w_bb - w_ii
    extra = (1,) * (K_bb.ndim - 2)
    return (w_bb.reshape(w_bb.shape + extra) * K_bb
            + w_bi.reshape(w_bi.shape + extra) * K_bi
            + w_ii.reshape(w_ii.shape + extra) * K_ii)


@dataclass
class EffectiveIceModel:
    """Opt-in per-composition ice operator stored on ``Composition.ice_model`` (ICE-I2 / CODE D9)."""

    params: IceParams = IceParams()
    spikes: SpikeYieldTable | None = None
    close_o_budget: bool = True

    def bare_fraction(self, a_bins, T_d, n_O: float, T_gas: float, G0: float, area_bins=None,
                      photons=None, G0_bg: float = 0.0, c_red: float = C_L, dark: bool = False,
                      G0_cr: float | None = None, zeta_cr: float | None = None, photons_cr=None) -> np.ndarray:
        """Compute per-bin ``f_bare`` in ``[0, 1]``."""
        st = equilibrium_ice(a_bins, T_d, n_O, T_gas, G0, area_bins=area_bins, photons=photons,
                             G0_bg=G0_bg, c_red=c_red, dark=dark, G0_cr=G0_cr, zeta_cr=zeta_cr,
                             spikes=self.spikes, params=self.params, close_o_budget=self.close_o_budget,
                             photons_cr=photons_cr)
        return st.f_bare


def equilibrium_ice_multi(chains, n_O: float, T_gas: float, G0: float, photons=None, G0_bg: float = 0.0,
                          c_red: float = C_L, dark: bool = False, G0_cr: float | None = None,
                          zeta_cr: float | None = None, photons_cr=None) -> list[IceState]:
    """Close the oxygen budget simultaneously across multiple icy compositions sharing one cell's gas O.

    ``chains`` is a sequence of ``(a_bins, area_bins, T_d, ice_model)`` tuples. Guarantees
    ``n_O_gas + sum_c sum_i A_{c,i} * N_s * n_h2o_{c,i} <= n_O`` across all chains combined.
    """
    if not chains:
        return []
    n_O_tot = max(float(n_O), 0.0)
    per_chain = []
    for a_bins, area_bins, T_d, model in chains:
        st0 = equilibrium_ice(
            a_bins, T_d, 1.0, T_gas, G0, area_bins=None, photons=photons, G0_bg=G0_bg, c_red=c_red,
            dark=dark, G0_cr=G0_cr, zeta_cr=zeta_cr, spikes=model.spikes, params=model.params,
            close_o_budget=False, photons_cr=photons_cr,
        )
        A = np.broadcast_to(np.asarray(area_bins, float), st0.F_acc.shape).copy()
        F_des = st0.F_des_phot + st0.F_des_th + st0.F_des_spike
        per_chain.append((A, st0.F_acc, F_des, st0, model.params))

    # Concatenate across all chains for a single global oxygen closure
    A_all = np.concatenate([p[0] for p in per_chain])
    k_all = np.concatenate([p[1] for p in per_chain])
    F_all = np.concatenate([p[2] for p in per_chain])
    Ns_all = np.concatenate([np.full(p[0].shape, p[4].N_s) for p in per_chain])

    denom_o = float(np.sum(A_all * k_all))
    n_O_eff = n_O_tot
    n_h2o_all = None
    if denom_o > 0.0 and n_O_tot > 0.0:
        n_O_pin = float(np.sum(A_all * F_all)) / denom_o
        if np.any((F_all <= 0.0) & (A_all * k_all > 0.0)):
            n_O_lin = 0.0
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio_lin = np.where(F_all > 0.0, Ns_all * A_all * k_all / np.where(F_all > 0.0, F_all, 1.0), 0.0)
            n_O_lin = n_O_tot / (1.0 + float(np.sum(ratio_lin)))
        if n_O_lin <= n_O_pin:
            n_O_eff = n_O_lin
        else:
            n_O_eff = max(n_O_pin, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                n_base = np.where(F_all > 0.0, n_O_eff * k_all / np.where(F_all > 0.0, F_all, 1.0), np.inf)
            thick = (A_all > 0.0) & (k_all * n_O_tot > F_all)
            ice_thin = float(np.sum(np.where(thick, 0.0, Ns_all * A_all * n_base)))
            o_thick = max(n_O_tot - n_O_eff - ice_thin, 0.0)
            denom_thick = float(np.sum(Ns_all[thick] * A_all[thick]))
            if denom_thick > 0.0 and o_thick > 0.0:
                n_h2o_all = np.where(thick, o_thick / denom_thick, n_base)

    if n_h2o_all is None:
        F_acc_all = n_O_eff * k_all
        with np.errstate(divide="ignore", invalid="ignore"):
            n_h2o_all = np.where(F_acc_all <= 0.0, 0.0, np.where(F_all > 0.0, F_acc_all / F_all, np.inf))

    states = []
    offset = 0
    for A, k_acc, F_des, st0, params in per_chain:
        nb = A.size
        nh = n_h2o_all[offset:offset + nb]
        offset += nb
        fb = np.exp(-np.minimum(params.layers_per_h2o * nh, 700.0))
        states.append(IceState(fb, nh, n_O_eff, n_O_eff * k_acc, st0.F_des_phot, st0.F_des_th, st0.F_des_spike))
    return states
