"""Single-photon thermal-spike desorption yields for nano-grains (CODE D9).

Precomputes compact 2-D tables ``Delta_N(a, E_gamma)`` [molecules desorbed per absorbed photon] for
silicate, carbonaceous (a-C(:H)), and iron grains without running a per-cell stochastic ``P(T)``
matrix solver.

Physics (all parameters from published models, zero ad-hoc tuning):

- **Heat capacities:** Draine & Li (2001, ApJ 551, 807, Eq. 11) 2-D + 3-D Debye model for silicates
  (``Theta_1 = 500 K`` weight 2/3, ``Theta_2 = 1500 K`` weight 1/3, ``3 N_a - 6`` modes,
  ``n_atom = 0.0858 A^-3``); harmonic a-C(:H) model (``carbon_heat_capacity.per_atom``) for carbon;
  3-D Debye model (``Theta_D = 470 K``, ``n_atom = 8.49e22 cm^-3``) for metallic iron.
- **Evaporative cooling ODE:** during a single-photon thermal spike, radiative cooling ``P_IR(a, T)``
  competes with evaporative cooling ``E_b k_des(T_eff) N_ice``. Changing variables from time ``t`` to
  internal energy ``U`` yields a non-stiff ODE ``dN_ice/dU = k_des N_ice / (P_IR + E_b k_des N_ice)``
  strictly bounded in ``[0, 1/E_b]``, automatically guaranteeing exact energy conservation
  ``Delta_N <= E_gamma / E_b``.
- **Klots finite-bath temperature:** ``T_eff(U) = T(U - E_b / 2)`` (exact microcanonical correction,
  zero free parameters).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pycalima.models.dust_radiation import carbon_heat_capacity as chc

K_B = 1.380649e-16          # erg / K
EV = 1.602176634e-12        # erg / eV
H_P = 6.62607015e-27        # erg s
C_L = 2.99792458e10         # cm / s
AMU = 1.66053906660e-24     # g

# H2O ice desorption constants (Hollenbach et al. 2009, ApJ 690, 1497, Table 1)
N_S_H2O = 1.0e15            # cm^-2, surface binding sites
EB_H2O_K = 4800.0           # K, H2O binding energy E_b / k_B
NU_H2O = 2.6e12             # s^-1, Hollenbach+09 1.6e11 * sqrt(E_b[K] / m_H2O[amu])

# Reference temperature & IR wavelength grids (built once per material)
_T_GRID = np.geomspace(3.0, 5000.0, 400)
_LAM_IR = np.geomspace(1.0, 3000.0, 160)   # um

# Material atom densities [cm^-3], mass densities [g/cm^3], and Rayleigh IR opacities
# kappa_100 [cm^2/g at 100 um] with spectral index beta (Draine & Lee 1984 / Draine 2011 Ch. 24).
_MATERIAL_SPECS = {
    "silicate":    dict(kind="silicate", rho=3.5,  n_atom=8.58e22, kappa100=30.0, beta=2.0, a_min=3.5e-8),
    "mg_silicate": dict(kind="silicate", rho=3.21, n_atom=8.58e22, kappa100=30.0, beta=2.0, a_min=3.5e-8),
    "carbon":      dict(kind="carbon",   rho=1.6,  n_atom=None,    kappa100=30.0, beta=2.0, a_min=1.06e-7),
    "graphite":    dict(kind="carbon",   rho=2.24, n_atom=None,    kappa100=30.0, beta=2.0, a_min=1.06e-7),
    "themis_ac":   dict(kind="carbon",   rho=1.6,  n_atom=None,    kappa100=30.0, beta=2.0, a_min=1.06e-7),
    "iron":        dict(kind="iron",     rho=7.87, n_atom=8.49e22, kappa100=20.0, beta=2.0, a_min=3.5e-8),
}


def _resolve_material_key(material: str) -> str:
    key = str(material).lower().strip()
    if key in _MATERIAL_SPECS:
        return key
    if "sil" in key or "oliv" in key or "forst" in key or "pyrox" in key:
        return "silicate"
    if "iron" in key or key == "fe":
        return "iron"
    if "carb" in key or "graph" in key or "ac" in key or "cm20" in key:
        return "carbon"
    raise ValueError(f"unknown spike material {material!r}; choose from {tuple(_MATERIAL_SPECS)}")


def per_atom_heat_capacity(material: str, T, e_gap: float = 0.1) -> np.ndarray:
    """Heat capacity per atom [units of k_B] at temperature ``T`` [K].

    - Silicate: Draine & Li (2001, Eq. 11) 2/3 * 2-D Debye(500 K) + 1/3 * 3-D Debye(1500 K), scaled by 3
      so the high-T Dulong-Petit limit is ``3 k_B`` per atom.
    - Carbon: harmonic a-C(:H) model (``carbon_heat_capacity.per_atom``) at band gap ``e_gap`` [eV].
    - Iron: 3-D Debye model with ``Theta_D = 470 K``.
    """
    spec = _MATERIAL_SPECS[_resolve_material_key(material)]
    T_arr = np.atleast_1d(np.asarray(T, float))
    kind = spec["kind"]
    if kind == "silicate":
        return 2.0 * chc.debye(2, 500.0, T_arr) + 1.0 * chc.debye(3, 1500.0, T_arr)
    if kind == "carbon":
        return chc.per_atom(T_arr, e_gap)
    if kind == "iron":
        return 3.0 * chc.debye(3, 470.0, T_arr)
    raise AssertionError(kind)


@dataclass(frozen=True)
class ThermalMaterial:
    """Precomputed enthalpy ``u(T)`` [erg/atom] and Rayleigh IR cooling power ``p_ir_vol(T)`` [erg s^-1 cm^-3]."""

    name: str
    rho: float
    n_atom: float
    e_gap: float
    a_min: float
    T: np.ndarray
    c_atom: np.ndarray       # erg / K / atom (bulk per-atom; finite grain multiplies by N_a - 2)
    u_atom: np.ndarray       # erg / atom (bulk per-atom; finite grain multiplies by N_a - 2)
    p_ir_vol: np.ndarray     # erg / s / cm^3 in the Rayleigh limit

    def n_atoms(self, a_cm):
        a = np.asarray(a_cm, float)
        return (4.0 / 3.0 * math.pi * a ** 3) * self.n_atom

    def enthalpy(self, a_cm, T):
        """Internal energy U(a, T) [erg] for a grain of radius ``a_cm`` [cm] at temperature ``T`` [K]."""
        n_eff = np.maximum(self.n_atoms(a_cm) - 2.0, 1.0)
        return n_eff * np.interp(np.asarray(T, float), self.T, self.u_atom)

    def temperature(self, a_cm, U_erg):
        """Inverse of ``enthalpy``: T(a, U) [K]."""
        n_eff = np.maximum(self.n_atoms(a_cm) - 2.0, 1.0)
        u = np.maximum(np.asarray(U_erg, float), 0.0) / n_eff
        return np.interp(u, self.u_atom, self.T)

    def ir_power(self, a_cm, T):
        """Radiative cooling power P_IR(a, T) [erg/s] in the Rayleigh limit."""
        vol = 4.0 / 3.0 * math.pi * np.asarray(a_cm, float) ** 3
        lt = np.log(np.clip(np.asarray(T, float), self.T[0], self.T[-1]))
        lp = np.interp(lt, np.log(self.T), np.log(np.maximum(self.p_ir_vol, 1e-300)))
        return vol * np.exp(lp)


_THERMAL_CACHE: dict[tuple, ThermalMaterial] = {}


def get_thermal_material(material: str, e_gap: float = 0.1, ir_power_per_gram=None) -> ThermalMaterial:
    """Return a cached ``ThermalMaterial`` for ``material`` (zero external dataset dependency)."""
    key_name = _resolve_material_key(material)
    cache_key = (key_name, round(float(e_gap), 4), ir_power_per_gram)
    if ir_power_per_gram is None and cache_key in _THERMAL_CACHE:
        return _THERMAL_CACHE[cache_key]
    spec = _MATERIAL_SPECS[key_name]
    rho = float(spec["rho"])
    if spec["n_atom"] is None:
        n_atom = rho / (chc.mean_atomic_mass(e_gap) * AMU)
    else:
        n_atom = float(spec["n_atom"])
    c_atom = per_atom_heat_capacity(key_name, _T_GRID, e_gap=e_gap) * K_B
    h = np.concatenate([[0.5 * c_atom[0] * _T_GRID[0]], 0.5 * (c_atom[1:] + c_atom[:-1]) * np.diff(_T_GRID)])
    u_atom = np.cumsum(h)
    if ir_power_per_gram is not None:
        p_ir_vol = rho * np.asarray(ir_power_per_gram(_T_GRID), float)
    else:
        # Rayleigh-limit IR emission: 4 pi int (rho * kappa(lam)) B_lam(T) dlam
        kappa = float(spec["kappa100"]) * (100.0 / _LAM_IR) ** float(spec["beta"])
        lam = _LAM_IR * 1e-4
        p_ir_vol = np.empty(_T_GRID.size)
        for k, t in enumerate(_T_GRID):
            x = np.minimum(H_P * C_L / (lam * K_B * t), 700.0)
            p_ir_vol[k] = 4.0 * math.pi * rho * np.trapezoid(
                kappa * 2.0 * H_P * C_L ** 2 / lam ** 5 / np.expm1(x), lam
            )
    tm = ThermalMaterial(key_name, rho, n_atom, float(e_gap), float(spec["a_min"]),
                         _T_GRID, c_atom, u_atom, p_ir_vol)
    if ir_power_per_gram is None:
        _THERMAL_CACHE[cache_key] = tm
    return tm


def desorption_yield_ode(tm: ThermalMaterial, a_cm: float, E_ev: float, T_eq: float = 15.0,
                         E_b_K: float = EB_H2O_K, nu_0: float = NU_H2O, N_s: float = N_S_H2O,
                         n_steps: int = 128) -> float:
    """Molecules desorbed ``Delta_N(a, E)`` from a full monolayer (``theta = 1``) during one thermal spike.

    Integrates the non-stiff energy-domain evaporative-cooling ODE from ``U_0 = U(T_eq) + E_gamma`` down to
    ``U_eq = U(T_eq)`` using the exact Klots finite-bath temperature ``T_eff(U) = T(U - E_b / 2)``.
    Analytically guarantees ``0 <= Delta_N <= min(4 pi a^2 N_s, E_gamma / E_b)``.
    """
    E_erg = float(E_ev) * EV
    E_b = float(E_b_K) * K_B
    if E_erg <= 0.5 * E_b or a_cm <= 0.0:
        return 0.0
    U_eq = float(tm.enthalpy(a_cm, T_eq))
    U_0 = U_eq + E_erg
    T_peak = float(tm.temperature(a_cm, U_0))
    if T_peak <= T_eq:
        return 0.0
    # Quick threshold gate: if even at T_peak desorption is negligible (< 1e-18 molecules)
    T_eff_max = float(tm.temperature(a_cm, max(U_0 - 0.5 * E_b, 0.0)))
    if T_eff_max <= 0.0 or E_b_K / T_eff_max > 120.0:
        return 0.0

    N_surf = 4.0 * math.pi * float(a_cm) ** 2 * float(N_s)
    # Integrate from U_0 down to U_lo = max(U_eq, U_min_active) on log-T grid for high resolution near T_peak
    T_lo = max(float(T_eq), float(E_b_K) / 100.0)
    if T_lo >= T_peak:
        return 0.0
    T_nodes = np.geomspace(T_peak, T_lo, int(n_steps) + 1)
    U_nodes = np.asarray(tm.enthalpy(a_cm, T_nodes), float)
    U_nodes[0] = U_0
    # Pre-evaluate T_eff and P_IR at step midpoints
    U_mid = 0.5 * (U_nodes[:-1] + U_nodes[1:])
    dU = np.maximum(U_nodes[:-1] - U_nodes[1:], 0.0)
    T_mid = np.asarray(tm.temperature(a_cm, U_mid), float)
    T_eff = np.asarray(tm.temperature(a_cm, np.maximum(U_mid - 0.5 * E_b, 0.0)), float)
    P_mid = np.asarray(tm.ir_power(a_cm, T_mid), float)
    with np.errstate(over="ignore", divide="ignore"):
        k_mid = np.where(T_eff > 0.0, float(nu_0) * np.exp(-np.minimum(float(E_b_K) / np.maximum(T_eff, 1e-30), 700.0)), 0.0)

    # Exact midpoint-RK2 step for dN/dU = k N / (P + E_b k N) with N decreasing as U decreases
    N = N_surf
    for k_i, p_i, du_i in zip(k_mid, P_mid, dU):
        if k_i <= 0.0 or du_i <= 0.0 or N <= 0.0:
            continue
        r1 = k_i * N / (p_i + E_b * k_i * N)
        N_half = max(N - 0.5 * du_i * r1, 0.0)
        r2 = k_i * N_half / (p_i + E_b * k_i * N_half)
        N = max(N - du_i * r2, 0.0)
    return float(max(N_surf - N, 0.0))


def _default_qabs(a_cm, E_ev):
    """Simple Rayleigh/geometric UV-optical Q_abs(a, E) fallback when no explicit optics table is passed.

    Q_abs ~ min(1, 2 pi a / lambda) = min(1, a * E / (h_bar c)) for small grains in the FUV/optical.
    """
    # h_bar * c = 1.9732698e-5 eV cm
    x = np.asarray(a_cm, float) * np.asarray(E_ev, float) / 1.9732698e-5
    return np.minimum(1.0, x)


@dataclass
class SpikeYieldTable:
    """Compact 2-D precomputed table of single-photon desorption yields ``Delta_N(a, E)`` [molecules/photon].

    Memory footprint: ``28 x 20`` float64 = **4.48 KB** per material (RAMSES-ready).
    """

    material: str
    a_grid: np.ndarray        # cm, shape (n_a,)
    E_grid: np.ndarray        # eV, shape (n_E,)
    dN: np.ndarray            # molecules/photon at theta=1, shape (n_a, n_E)
    a_cut: float              # cm, skip-gate radius above which dN < 1e-12 across all E
    E_b_K: float = EB_H2O_K
    nu_0: float = NU_H2O
    N_s: float = N_S_H2O
    rate_per_G0: np.ndarray | None = None   # molecules / s / grain per unit Mathis G0 on a_grid
    q_abs_fn: object = None                 # optional custom Q_abs(a_cm, E_ev) stored at build time

    @classmethod
    def build(cls, material: str = "silicate", a_min: float | None = None, a_max: float = 3.0e-6,
              n_a: int = 28, E_min: float = 1.0, E_max: float = 100.0, n_E: int = 20,
              T_eq: float = 15.0, E_b_K: float = EB_H2O_K, nu_0: float = NU_H2O, N_s: float = N_S_H2O,
              e_gap: float = 0.1, ir_power_per_gram=None, q_abs_fn=None) -> "SpikeYieldTable":
        """Precompute ``Delta_N(a, E)`` and 1-D Mathis ISRF background spike rate on ``a_grid``."""
        from pycalima.models.tools.radiation_fields import Mathis83_radiation_field

        tm = get_thermal_material(material, e_gap=e_gap, ir_power_per_gram=ir_power_per_gram)
        a_lo = tm.a_min if a_min is None else float(a_min)
        a_grid = np.geomspace(a_lo, float(a_max), max(int(n_a), 2))
        E_grid = np.geomspace(float(E_min), float(E_max), max(int(n_E), 2))
        dN = np.zeros((a_grid.size, E_grid.size), float)
        for i, a in enumerate(a_grid):
            for j, E in enumerate(E_grid):
                dN[i, j] = desorption_yield_ode(tm, float(a), float(E), T_eq=T_eq,
                                                E_b_K=E_b_K, nu_0=nu_0, N_s=N_s)
        active = np.any(dN > 1e-12, axis=1)
        a_cut = float(a_grid[np.nonzero(active)[0][-1]]) if np.any(active) else float(a_grid[0])

        # Precompute 1-D Mathis ISRF (1..13.6 eV) spike desorption rate per grain per unit G0
        qfn = _default_qabs if q_abs_fn is None else q_abs_fn
        E_isrf = np.geomspace(1.0, 13.6, 64)
        u_E = np.array([Mathis83_radiation_field(float(x)) for x in E_isrf], float)
        hab = E_isrf >= 6.0
        u_hab = float(np.trapezoid(u_E[hab], E_isrf[hab]))
        # Photon flux density dF/dE [photons cm^-2 s^-1 eV^-1] per unit Habing G0 (5.29e-14 erg cm^-3)
        dF_dE = C_L * u_E * (5.29e-14 / max(u_hab, 1e-300)) / (E_isrf * EV)
        tbl = cls(tm.name, a_grid, E_grid, dN, a_cut, float(E_b_K), float(nu_0), float(N_s),
                  q_abs_fn=q_abs_fn)
        dN_isrf = tbl.yield_molecules(a_grid[:, None], E_isrf[None, :])
        q_isrf = qfn(a_grid[:, None], E_isrf[None, :])
        area = math.pi * a_grid[:, None] ** 2
        tbl.rate_per_G0 = np.trapezoid(area * q_isrf * dF_dE[None, :] * dN_isrf, E_isrf, axis=1)
        return tbl

    def yield_molecules(self, a_cm, E_ev) -> np.ndarray:
        """Bilinearly interpolate ``Delta_N(a, E)`` [molecules/photon] in ``(ln a, ln E)``."""
        a, E = np.broadcast_arrays(np.asarray(a_cm, float), np.asarray(E_ev, float))
        la = np.log(self.a_grid)
        lE = np.log(self.E_grid)
        fa = (np.log(np.maximum(a, 1e-30)) - la[0]) / max(la[-1] - la[0], 1e-30) * (la.size - 1)
        fE = (np.log(np.maximum(E, 1e-30)) - lE[0]) / max(lE[-1] - lE[0], 1e-30) * (lE.size - 1)
        out_of_hi_a = a > self.a_cut * 1.0001
        out_of_lo_E = E < self.E_grid[0]
        fa = np.clip(fa, 0.0, la.size - 1 - 1e-9)
        fE = np.clip(fE, 0.0, lE.size - 1 - 1e-9)
        ia, iE = fa.astype(int), fE.astype(int)
        wa, wE = fa - ia, fE - iE
        val = ((1.0 - wa) * ((1.0 - wE) * self.dN[ia, iE] + wE * self.dN[ia, iE + 1])
               + wa * ((1.0 - wE) * self.dN[ia + 1, iE] + wE * self.dN[ia + 1, iE + 1]))
        return np.where(out_of_hi_a | out_of_lo_E, 0.0, np.maximum(val, 0.0))

    def desorption_flux(self, a_cm, photons=None, G0_bg: float = 0.0, c_red: float = C_L,
                        dark: bool = False, q_abs_fn=None) -> np.ndarray:
        """Per-total-area spike desorption flux ``F_spike(a)`` [molecules cm^-2 s^-1] at ``theta = 1``.

        ``F_spike(a) = sum_g R_abs,g(a) * Delta_N(a, E_g) / (4 pi a^2)`` (total-area units, matching
        ``ice.equilibrium_ice``). Grains with ``a > a_cut`` are skipped at O(1) cost.
        """
        a = np.asarray(a_cm, float)
        out = np.zeros_like(a, dtype=float)
        if dark:
            return out
        active = (a > 0.0) & (a <= self.a_cut * 1.0001)
        if not np.any(active):
            return out
        a_act = a[active]
        rate = np.zeros_like(a_act)
        qfn = (self.q_abs_fn if self.q_abs_fn is not None else _default_qabs) if q_abs_fn is None else q_abs_fn
        if photons is not None:
            N_p = np.asarray(photons.N, float)
            egy = np.asarray(photons.egy, float)
            for ng, eg in zip(N_p, egy):
                if ng > 0.0 and eg >= self.E_grid[0]:
                    F_g = float(c_red) * float(ng)
                    R_abs = math.pi * a_act ** 2 * qfn(a_act, float(eg)) * F_g
                    rate += R_abs * self.yield_molecules(a_act, float(eg))
        if G0_bg > 0.0 and self.rate_per_G0 is not None:
            la = np.log(self.a_grid)
            r_bg = np.interp(np.log(np.maximum(a_act, 1e-30)), la, self.rate_per_G0, left=self.rate_per_G0[0], right=0.0)
            rate += float(G0_bg) * r_bg
        out[active] = rate / (4.0 * math.pi * a_act ** 2)
        return out
