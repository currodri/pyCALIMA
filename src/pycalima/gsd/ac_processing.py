"""Opt-in explicit a-C(:H) UV photolysis and H-atom chemical sputtering loss (Topic 8).

Provides a physically grounded carbon erosion speed ``E_extra(a) >= 0`` [cm s^-1] that plugs directly into
Topic 2's ``exchange.CellLaw(..., E_extra=...)`` loss slot (solved together with accretion in one backward-Euler
exchange step, avoiding operator-splitting error when gain and loss nearly cancel):

- **UV photolysis (Alata et al. 2014, A&A 569, A119; 2015, A&A 584, A123):** in the H-active outer skin of
  thickness ``d_skin = 1.5 nm`` (``hydrogen.skin_fraction``), UV cleavage of C-H bonds (6.8-13.6 eV,
  ``Y_CH = 0.02``) balances H-atom re-hydrogenation (``hydrogen.k_h``) at local skin equilibrium
  ``x_eq = (k_UV x_min + k_H x_max) / (k_UV + k_H)``. With ``CH4 / H2 = 0.03`` (``b_C = 0.03 / 2.12 = 0.0142``
  C atoms lost per H atom cleaved; lower bound, range 0.014-0.03 including C2 hydrocarbons), the radial erosion
  speed is ``E_phot(a) = (a / 3) * f_skin(a) * b_C * R_H_loss * f_bare(a)``, which saturates at
  ``d_skin * b_C * R_H_loss * f_bare`` for ``a >> d_skin``.
- **H-atom chemical sputtering (opt-in, default off ``eta_chem = 0``):** when enabled, writes H-only chemical
  erosion as ``E_chem(a) = (M_C / rho) * eta_chem * (sigma_f(T) / SIGMA_F) * F_H * f_bare(a)``, sharing the
  Mennella+06 70 K activation barrier with ``hydrogen.sigma_f``.

Default ``Composition.ac_processing = None`` leaves legacy and Topic 2 effective-sticking runs bit-identical.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .carbon import M_C
from .hydrogen import (
    H_PER_C_PLATEAU,
    KB,
    M_H_G,
    SIGMA_F,
    UV_RANGE_EV,
    X_H_FLOOR,
    Y_CH,
    k_h,
    sigma_f,
    skin_fraction,
)

C_L = 2.99792458e10         # cm / s
EV = 1.602176634e-12        # erg / eV
X_MIN_BULK = X_H_FLOOR / (1.0 - X_H_FLOOR)   # H/C at lab UV floor X_H = 0.05 (~0.0526)
X_MAX_BULK = H_PER_C_PLATEAU                  # H/C at H-atom saturation plateau (0.65)

_MATHIS_FUV_PER_G0: float | None = None


def _mathis_fuv_flux_per_g0() -> float:
    """6.8-13.6 eV photon flux [photons cm^-2 s^-1] per unit Habing G0 (Mathis 1983 ISRF)."""
    global _MATHIS_FUV_PER_G0
    if _MATHIS_FUV_PER_G0 is None:
        from pycalima.models.tools.radiation_fields import Mathis83_radiation_field

        _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        E_hab = np.union1d(np.linspace(6.0, 13.6, 200), np.array([11.2]))
        u_hab_arr = np.array([Mathis83_radiation_field(float(e)) for e in E_hab], float)
        u_hab = float(_trapz(u_hab_arr, E_hab))
        E_uv = np.union1d(np.linspace(UV_RANGE_EV[0], UV_RANGE_EV[1], 200), np.array([11.2]))
        u_uv = np.array([Mathis83_radiation_field(float(e)) for e in E_uv], float)
        n_E = u_uv * (5.29e-14 / max(u_hab, 1e-300)) / (E_uv * EV)
        _MATHIS_FUV_PER_G0 = float(C_L * _trapz(n_E, E_uv))
    return _MATHIS_FUV_PER_G0


def fuv_flux_photolysis(photons=None, G0_bg: float = 0.0, c_red: float = C_L, dark: bool = False,
                        photons_cr=None) -> float:
    """Optically thin 6.8-13.6 eV photon flux [photons cm^-2 s^-1] driving a-C(:H) skin photolysis.

    ``photons_cr`` (optional ``PhotonGroups`` built with ``N = F_cr / c_red`` by ``cell._cr_uv_photon_groups``) is
    added even when ``dark=True``, multiplied by ``c_red`` so the resulting flux is ``c_red``-invariant (UNRESOLVED U61).
    """
    F_tot = 0.0
    e_lo, e_hi = UV_RANGE_EV
    if not dark:
        if photons is not None:
            L0 = np.asarray(photons.L0, float)
            L1 = np.asarray(photons.L1, float)
            N_p = np.asarray(photons.N, float)
            for lo, hi, ng in zip(L0, L1, N_p):
                if ng <= 0.0 or hi <= lo:
                    continue
                ov = max(0.0, min(float(hi), e_hi) - max(float(lo), e_lo))
                if ov > 0.0:
                    F_tot += float(c_red) * float(ng) * (ov / (float(hi) - float(lo)))
        if G0_bg > 0.0:
            F_tot += float(G0_bg) * _mathis_fuv_flux_per_g0()
    if photons_cr is not None:
        L0 = np.asarray(photons_cr.L0, float)
        L1 = np.asarray(photons_cr.L1, float)
        N_p = np.asarray(photons_cr.N, float)
        for lo, hi, ng in zip(L0, L1, N_p):
            if ng <= 0.0 or hi <= lo:
                continue
            ov = max(0.0, min(float(hi), e_hi) - max(float(lo), e_lo))
            if ov > 0.0:
                F_tot += float(c_red) * float(ng) * (ov / (float(hi) - float(lo)))
    return float(F_tot)


@dataclass(frozen=True)
class ACProcessingParams:
    """Laboratory parameters of explicit a-C(:H) UV photolysis and optional H chemical sputtering."""

    d_skin: float = 1.5e-7          # cm, H penetration skin depth (1.5 nm, Mennella+02/06)
    b_C: float = 0.03 / 2.12        # C atoms lost per H atom cleaved (Alata+14/15 CH4/H2=0.03 -> 0.01415)
    Y_CH: float = Y_CH              # C-H bonds cleaved per UV photon absorbed (0.02, Alata+14)
    sigma_c_uv: float = 7.0e-18     # cm^2 / C, intrinsic small-grain FUV absorption (Y_CH*sigma = 1.4e-19)
    x_min: float = X_MIN_BULK       # H/C at UV processing floor
    x_max: float = X_MAX_BULK       # H/C at H-atom saturation plateau (0.65)
    eta_chem: float = 0.0           # opt-in H-only chemical sputtering yield per H-addition (default off)


def skin_equilibrium_h(k_uv: float, k_h_rate: float, x_min: float = X_MIN_BULK,
                       x_max: float = X_MAX_BULK) -> tuple[float, float]:
    """Return ``(x_eq, R_H_loss)`` in the H-active skin: steady H/C and H-loss rate per skin C atom [s^-1]."""
    ku = max(float(k_uv), 0.0)
    kh = max(float(k_h_rate), 0.0)
    tot = ku + kh
    if tot <= 0.0:
        return float(x_max), 0.0
    x_eq = (ku * float(x_min) + kh * float(x_max)) / tot
    r_h_loss = (ku * kh / tot) * max(float(x_max) - float(x_min), 0.0)
    return float(x_eq), float(r_h_loss)


@dataclass
class ACProcessingModel:
    """Opt-in explicit a-C(:H) carbon-loss model stored on ``Composition.ac_processing``."""

    params: ACProcessingParams = ACProcessingParams()
    rho: float = 1.6
    allow_effective: bool = False

    def erosion_speed(self, a_cm, n_HI: float, T_gas: float, f_bare=1.0, photons=None, G0_bg: float = 0.0,
                      c_red: float = C_L, dark: bool = False,
                      photons_cr=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(E_tot, E_phot, E_chem)`` radial erosion speeds [cm s^-1] (all >= 0) at radii ``a_cm``."""
        a = np.asarray(a_cm, float)
        fb = np.clip(np.broadcast_to(np.asarray(f_bare, float), a.shape), 0.0, 1.0)
        p = self.params
        T_f = max(float(T_gas), 1.0)
        n_h = max(float(n_HI), 0.0)

        # 1. Optically thin skin UV photolysis (Alata+14/15)
        F_uv = fuv_flux_photolysis(photons=photons, G0_bg=G0_bg, c_red=c_red, dark=dark, photons_cr=photons_cr)
        k_uv_skin = p.Y_CH * p.sigma_c_uv * F_uv
        k_h_skin = float(k_h(n_h, T_f))
        _, r_h_loss = skin_equilibrium_h(k_uv_skin, k_h_skin, p.x_min, p.x_max)
        f_sk = skin_fraction(a, p.d_skin)
        E_phot = (np.maximum(a, 0.0) / 3.0) * f_sk * p.b_C * r_h_loss * fb

        # 2. Optional H-atom chemical sputtering (default off: eta_chem = 0), sharing Mennella+06 70 K barrier
        if p.eta_chem > 0.0 and n_h > 0.0:
            v_h = math.sqrt(8.0 * KB * T_f / (math.pi * M_H_G))
            act = float(sigma_f(T_f)) / SIGMA_F
            F_H = 0.25 * n_h * v_h
            E_chem = (M_C / float(self.rho)) * p.eta_chem * act * F_H * fb
        else:
            E_chem = np.zeros_like(a, dtype=float)

        return E_phot + E_chem, E_phot, E_chem

    def make_callable(self, a_nodes, f_bare, n_HI: float, T_gas: float, photons=None, G0_bg: float = 0.0,
                      c_red: float = C_L, dark: bool = False, photons_cr=None):
        """Return a vectorized ``E_extra(a)`` [cm s^-1] callable for ``exchange.CellLaw``."""
        la_n = np.log(np.maximum(np.asarray(a_nodes, float), 1e-30))
        fb_n = np.clip(np.broadcast_to(np.asarray(f_bare, float), la_n.shape), 0.0, 1.0)

        def _e_extra(a_arr):
            a = np.asarray(a_arr, float)
            fb = np.interp(np.log(np.maximum(a, 1e-30)), la_n, fb_n)
            return self.erosion_speed(a, n_HI=n_HI, T_gas=T_gas, f_bare=fb, photons=photons,
                                      G0_bg=G0_bg, c_red=c_red, dark=dark, photons_cr=photons_cr)[0]

        return _e_extra
