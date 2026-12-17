"""Composition-resolved stellar dust yields and arbitrary-grid GSD seeding (Topic 10).

Bridges ``pycalima.galaxysam.yield_models`` (Nozawa et al. 2003 Pop III CCSN dust tables & size
distributions) with compact, zero-external-data parameterizations for finite-metallicity CCSNe
(Bianchi & Schneider 2007; Marassi+19; Schneider & Maiolino 2024) and AGB stars (Ferrarotti & Gail
2006; Zhukovska et al. 2008), and projects injected dust masses onto any ``gsd.grid.MassGrid`` with
exact mass conservation and strict bin ``(N, M)`` realizability.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .grid import MassGrid


@dataclass(frozen=True)
class StellarDustYield:
    """Dust mass [M_sun] injected by one star, mapped onto pyCALIMA GSD chains."""

    m_carbon: float
    m_silicate: float
    m_iron: float
    channel: str             # 'CCSN' or 'AGB'
    a_char_cm: dict = field(hash=False, compare=False)  # characteristic post-RS / AGB grain radius per chain [cm]


def ccsn_dust_yield(M_star: float, Z: float = 0.014, f_surv: float = 0.15) -> StellarDustYield:
    """Post-reverse-shock CCSN dust yield [M_sun] for progenitor mass ``M_star`` in ``[8, 40] M_sun``.

    Parameterized against Bianchi & Schneider (2007), Marassi et al. (2019), and Schneider & Maiolino
    (2024): reverse-shock survival ``f_surv`` (span 0.01-0.5, default 0.15) preferentially preserves
    larger grains (``a_char ~ 60-120 nm``). Returns zeros outside ``[8, 40] M_sun``.
    """
    m = float(M_star)
    fs = min(max(float(f_surv), 0.0), 1.0)
    if m < 8.0 or m > 40.0 or fs <= 0.0:
        return StellarDustYield(0.0, 0.0, 0.0, "CCSN", {"carbon": 1e-5, "mg_silicate": 8e-6, "iron": 6e-6})
    # Pre-reverse-shock dust mass scales roughly linearly from ~0.15 M_sun (8 M_sun) to ~0.9 M_sun (30 M_sun)
    m_pre = 0.15 + 0.75 * min((m - 8.0) / 22.0, 1.0)
    # Weak metallicity modulation (Pop III vs solar C/silicate ratio; Bianchi & Schneider 2007)
    z_fac = min(max(float(Z) / 0.014, 0.0), 1.0)
    f_sil = 0.55 + 0.05 * z_fac
    f_carb = 0.30 - 0.05 * z_fac
    f_fe = 1.0 - f_sil - f_carb
    return StellarDustYield(
        m_carbon=m_pre * f_carb * fs,
        m_silicate=m_pre * f_sil * fs,
        m_iron=m_pre * f_fe * fs,
        channel="CCSN",
        a_char_cm={"carbon": 1.0e-5, "mg_silicate": 8.0e-6, "iron": 6.0e-6},
    )


def agb_dust_yield(M_star: float, Z: float = 0.014) -> StellarDustYield:
    """AGB dust yield [M_sun] for initial mass ``M_star`` in ``[1, 8] M_sun`` (Ferrarotti & Gail 2006; Zhukovska+08).

    Includes:

    - Low-mass O-rich AGB (``1.0 <= M < M_c_lo``): modest silicate + iron scaling with Z.
    - Carbon-star window (``M_c_lo <= M <= M_c_hi``): shifts down at low Z (``M_c_lo ~ 1.25-1.5 M_sun``,
      ``M_c_hi ~ 3.5-4.0 M_sun``), dominated by carbonaceous dust (weakly Z-dependent via dredge-up).
    - Hot-bottom-burning O-rich AGB (``M_c_hi < M <= 8 M_sun``): silicate + iron scaling linearly with Z.
    """
    m = float(M_star)
    z_rel = max(float(Z) / 0.014, 0.0)
    if m < 1.0 or m > 8.0:
        return StellarDustYield(0.0, 0.0, 0.0, "AGB", {"carbon": 1e-5, "mg_silicate": 1e-5, "iron": 5e-6})
    m_c_lo = 1.25 + 0.25 * min(z_rel, 1.0)
    m_c_hi = 3.5 + 0.5 * min(z_rel, 1.0)
    if m_c_lo <= m <= m_c_hi:
        # Carbon star: ~1e-3 to 1e-2 M_sun of carbon dust (peak near 2.5-3 M_sun)
        x = (m - m_c_lo) / max(m_c_hi - m_c_lo, 0.1)
        m_c = 1.0e-2 * math.sin(math.pi * x) ** 1.2 * (0.4 + 0.6 * min(z_rel, 1.0))
        return StellarDustYield(m_c, 0.0, 0.0, "AGB", {"carbon": 1.0e-5, "mg_silicate": 1.0e-5, "iron": 5.0e-6})
    if m < m_c_lo:
        m_sil = 1.5e-3 * z_rel * (m - 0.9)
        m_fe = 2.0e-4 * z_rel * (m - 0.9)
    else:
        # HBB O-rich AGB (4-8 M_sun)
        m_sil = 1.2e-2 * z_rel * ((m - m_c_hi) / (8.0 - m_c_hi)) ** 0.7
        m_fe = 2.0e-3 * z_rel * ((m - m_c_hi) / (8.0 - m_c_hi)) ** 0.7
    return StellarDustYield(0.0, max(m_sil, 0.0), max(m_fe, 0.0), "AGB",
                            {"carbon": 1.0e-5, "mg_silicate": 1.0e-5, "iron": 5.0e-6})


def imf_integrated_yields(Z: float = 0.014, f_surv: float = 0.15) -> dict[str, dict[str, float]]:
    """Kroupa-IMF-weighted CCSN and AGB dust yields [M_sun dust per M_sun stars formed]."""
    # Kroupa (2001) IMF: xi(m) ~ m^-1.3 (0.08..0.5), m^-2.3 (0.5..100)
    m_all = np.geomspace(0.08, 100.0, 800)
    xi = np.where(m_all < 0.5, m_all ** -1.3 * (0.5 ** -1.0), m_all ** -2.3)
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    m_tot_imf = float(_trapz(m_all * xi, m_all))

    out = {"CCSN": {"carbon": 0.0, "mg_silicate": 0.0, "iron": 0.0},
           "AGB":  {"carbon": 0.0, "mg_silicate": 0.0, "iron": 0.0}}
    for ch, lo, hi, fn in [("CCSN", 8.0, 40.0, lambda mm: ccsn_dust_yield(mm, Z=Z, f_surv=f_surv)),
                           ("AGB", 1.0, 8.0, lambda mm: agb_dust_yield(mm, Z=Z))]:
        mg = np.geomspace(lo, hi, 200)
        w = mg ** -2.3 / m_tot_imf
        ys = [fn(float(mm)) for mm in mg]
        for key, attr in (("carbon", "m_carbon"), ("mg_silicate", "m_silicate"), ("iron", "m_iron")):
            out[ch][key] = float(_trapz(w * np.array([getattr(y, attr) for y in ys]), mg))
    return out


def seed_chain_moments(grid: MassGrid, rho_dust: float, a_0_cm: float, sigma: float = 0.5,
                       n_sub: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Project a log-normal nucleation/post-RS size distribution onto an arbitrary ``MassGrid``.

    ``dn/dln a ~ exp(-(ln(a / a_0))^2 / (2 sigma^2))``. The in-grid profile is renormalised over the grid so
    total mass equals ``rho_dust`` to machine precision (if the distribution lies entirely outside the grid,
    mass is deposited into the nearest edge bin) and every bin satisfies strict realizability
    ``m_lo <= M_i / N_i <= m_hi``.
    """
    rho_d = max(float(rho_dust), 0.0)
    nb = grid.n_bins
    if rho_d <= 0.0:
        return np.zeros(nb, float), np.zeros(nb, float)
    a0 = max(float(a_0_cm), 1e-12)
    sig = max(float(sigma), 1e-3)
    n_pts = max(int(n_sub), 2)
    N = np.zeros(nb, float)
    M = np.zeros(nb, float)
    c_vol = 4.0 / 3.0 * math.pi * float(grid.rho)
    for i in range(nb):
        a_lo, a_hi = float(grid.a_edges[i]), float(grid.a_edges[i + 1])
        la = np.linspace(math.log(a_lo), math.log(a_hi), n_pts)
        a = np.exp(la)
        w = np.exp(-0.5 * ((la - math.log(a0)) / sig) ** 2)
        _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        N[i] = float(_trapz(w, la))
        M[i] = float(_trapz(w * c_vol * a ** 3, la))
    m_sum = float(M.sum())
    if m_sum <= 0.0:
        # Distribution lies entirely outside grid: deposit into nearest edge bin at geometric mean mass
        idx = 0 if a0 <= grid.a_edges[0] else nb - 1
        m_c = math.sqrt(float(grid.m_edges[idx] * grid.m_edges[idx + 1]))
        M[idx] = rho_d
        N[idx] = rho_d / m_c
        return N, M
    scale = rho_d / m_sum
    N *= scale
    M *= scale
    # Enforce strict bin realizability
    N = np.where(M > 0.0, np.clip(N, M / grid.m_edges[1:], M / grid.m_edges[:-1]), 0.0)
    return N, M
