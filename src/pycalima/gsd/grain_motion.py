"""Grain-grain relative velocities and collision energetics, as matrices over grain pairs.

Components, added in quadrature (Guillet et al. 2020, A&A 643, A17, Sect. 3):

* Brownian motion, dv = (8 k T / pi m_red)**1/2;
* turbulence, Ormel & Cuzzi (2007), their full closed-form expression
  (continuous across the tightly coupled, intermediate and heavy regimes),
  driven at a scale L with velocity v_g (Guillet+20 and Marchand+21 take the
  Jeans length and v_g = c_s);
* ambipolar drift of charged grains through the neutrals (Guillet+20, Eq. 18):
  a grain with Hall factor Gamma = omega_c t_s moves at
  -Gamma**2/(1+Gamma**2) V_AD along the drift and Gamma/(1+Gamma**2) V_AD across it.

Stopping times are Epstein, t_s = rho_s a / (rho_g v_th), v_th = (8 k T / pi mu m_H)**1/2.

With ``y_star="approx"`` the result matches ``solvers.grain_dynamics._ormel2007``
(the RAMSES mirror) for the same driving (v_g, tau_L, tau_eta);
``tests/test_gsd_grain_motion.py`` holds the two together. ``gsd.velocities``
builds the collision operator's ``RelativeVelocity`` on these functions.
"""

from __future__ import annotations

import math

import numpy as np

KB_CGS = 1.380649e-16
MH_CGS = 1.6735575e-24
G_CGS = 6.67430e-8
C_CGS = 2.99792458e10
E_STATC = 4.8032047e-10


def thermal_speed(T, mu):
    return math.sqrt(8.0 * KB_CGS * T / (math.pi * mu * MH_CGS))


def sound_speed(T, mu, gamma=5.0 / 3.0):
    return math.sqrt(gamma * KB_CGS * T / (mu * MH_CGS))


def jeans_length(T, rho_gas, mu, gamma=5.0 / 3.0):
    """L_J = c_s (pi / G rho)**1/2."""
    return sound_speed(T, mu, gamma) * math.sqrt(math.pi / (G_CGS * rho_gas))


def reynolds_marchand21(nH):
    """Re = 6.2e7 (n_H / 1e5 cm^-3)**1/2 (Marchand+21, Eq. 49; Guillet+20)."""
    return 6.2e7 * math.sqrt(nH / 1e5)


def epstein_stopping_time(a, rho_s, T, rho_gas, mu):
    return rho_s * a / (rho_gas * thermal_speed(T, mu))


def brownian_dv(T, m):
    """Mean relative thermal speed of every pair, (8 k T / pi m_red)^1/2."""
    m = np.asarray(m, dtype=float)
    return np.sqrt(8.0 * KB_CGS * T * (m[:, None] + m[None, :]) / (math.pi * m[:, None] * m[None, :]))


def brownian_rms(T, m):
    """rms relative thermal velocity of every pair, (3 k T / m_red)^1/2: combine
    this (not the mean speed) in quadrature with other rms velocities."""
    m = np.asarray(m, dtype=float)
    return np.sqrt(3.0 * KB_CGS * T * (m[:, None] + m[None, :]) / (m[:, None] * m[None, :]))


def brownian_rms_cross(T, m1, m2):
    """rms relative thermal velocity between two grain populations of masses m1, m2."""
    m1, m2 = np.asarray(m1, dtype=float), np.asarray(m2, dtype=float)
    return np.sqrt(3.0 * KB_CGS * T * (m1[:, None] + m2[None, :]) / (m1[:, None] * m2[None, :]))


def ormel_cuzzi_y_star(St):
    """y* = t* / t_s, the boundary between class I and class II eddies in units of
    the stopping time: root in (0, 1.6] of (2/3) y (y-1)**2 - 1/(1+y) = -St/(1+St)
    (Ormel & Cuzzi 2007, Eq. 21d; the left side increases monotonically). Tends to
    y_a = 1.6 for St << 1 and to 0 for St >> 1. Vectorised bisection."""
    St = np.asarray(St, dtype=float)
    rhs = -St / (1.0 + St)
    lo, hi = np.zeros_like(St), np.full_like(St, 1.6)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f = 2.0 / 3.0 * mid * (mid - 1.0) ** 2 - 1.0 / (1.0 + mid) - rhs
        lo = np.where(f < 0.0, mid, lo)
        hi = np.where(f < 0.0, hi, mid)
    return 0.5 * (lo + hi)


def ormel_cuzzi_dv(t_s, v_g, tau_L, tau_eta, y_star="exact", form="full"):
    """Turbulent relative velocity of every pair, from the full closed-form
    expression of Ormel & Cuzzi (2007, Eqs. 16-18), continuous in the stopping
    times, with V_g**2 = 3/2 v_g**2 (as ``_ormel2007``):

        dV**2 = dV_I**2 + dV_II**2,
        dV_I**2 / V_g**2 = (St1 - St2)/(St1 + St2) [St1**2/(St12* + St1) - St1**2/(1 + St1) - (1 <-> 2)],
        dV_II**2 / V_g**2 = sum_i [St12* - Re**-1/2 + St_i**2/(St_i + St12*) - St_i**2/(St_i + Re**-1/2)],

    St = t_s / tau_L, Re**-1/2 = tau_eta / tau_L, St12* = max(St1*, St2*)
    clipped to [Re**-1/2, 1], with St* = y*(St) St below St = 1 and 1 above. ``y_star``: ``"exact"`` (Eq. 21d) or
    ``"approx"`` (y* = y_a = 1.6, their Sect. 3.2.1; < 10 % different). Their
    regime formulas (Eqs. 26-29) are the limits St12* = Re**-1/2, the fully
    intermediate regime, and St12* = 1; switching between them, as
    ``_ormel2007`` once did, leaves jumps of up to x2.4 at the boundaries.

    form="limits" switches between those limit formulas instead (tightly coupled
    Eq. 27 for t1 < t_eta, intermediate Eq. 28 below t_L, heavy Eq. 29 above), as
    Guillet et al. (2020) and the previous RAMSES do: needed to reproduce their
    results, it runs up to x2.4 faster than the full form near t_eta.
    """
    t_s = np.asarray(t_s, dtype=float)
    if form == "limits":
        t1 = np.maximum(t_s[:, None], t_s[None, :])
        t2 = np.minimum(t_s[:, None], t_s[None, :])
        St1, St2 = t1 / tau_L, t2 / tau_L
        x = np.where(St1 > 0.0, St2 / np.where(St1 > 0.0, St1, 1.0), 0.0)
        tight = (tau_L / tau_eta) * (St1 - St2) ** 2
        inter = (3.2 - (1.0 + x) + 2.0 / (1.0 + x) * (1.0 / 2.6 + x ** 3 / (1.6 + x))) * St1
        heavy = 1.0 / (1.0 + St1) + 1.0 / (1.0 + St2)
        return np.sqrt(1.5 * v_g ** 2 * np.where(t1 < tau_eta, tight, np.where(t1 < tau_L, inter, heavy)))
    St = t_s / tau_L
    Se = tau_eta / tau_L
    ys = ormel_cuzzi_y_star(St) if y_star == "exact" else np.full_like(St, 1.6)
    # t* = t_L once t_s >= t_L (their Sect. 3.2.1): all eddies are class II.
    # Continuous, since y*(St = 1) = 1 exactly
    Sstar = np.where(St >= 1.0, 1.0, ys * St)
    St1, St2 = St[:, None], St[None, :]
    S12 = np.clip(np.maximum(Sstar[:, None], Sstar[None, :]), Se, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cls1 = lambda S: S ** 2 / (S12 + S) - S ** 2 / (1.0 + S)
        dI = np.where(St1 + St2 > 0.0, (St1 - St2) / (St1 + St2) * (cls1(St1) - cls1(St2)), 0.0)
    cls2 = lambda S: S12 - Se + S ** 2 / (S + S12) - S ** 2 / (S + Se)
    dII = cls2(St1) + cls2(St2)
    return np.sqrt(1.5 * v_g ** 2 * np.maximum(dI + dII, 0.0))


def ormel_cuzzi_dv_cross(t_s1, t_s2, v_g, tau_L, tau_eta, y_star="exact", form="full"):
    """Ormel & Cuzzi (2007) turbulent relative velocity between two distinct grain populations (t_s1, t_s2)."""
    t_s1, t_s2 = np.asarray(t_s1, dtype=float), np.asarray(t_s2, dtype=float)
    if form == "limits":
        t1 = np.maximum(t_s1[:, None], t_s2[None, :])
        t2 = np.minimum(t_s1[:, None], t_s2[None, :])
        St1, St2 = t1 / tau_L, t2 / tau_L
        x = np.where(St1 > 0.0, St2 / np.where(St1 > 0.0, St1, 1.0), 0.0)
        tight = (tau_L / tau_eta) * (St1 - St2) ** 2
        inter = (3.2 - (1.0 + x) + 2.0 / (1.0 + x) * (1.0 / 2.6 + x ** 3 / (1.6 + x))) * St1
        heavy = 1.0 / (1.0 + St1) + 1.0 / (1.0 + St2)
        return np.sqrt(1.5 * v_g ** 2 * np.where(t1 < tau_eta, tight, np.where(t1 < tau_L, inter, heavy)))
    St_a, St_b = t_s1 / tau_L, t_s2 / tau_L
    Se = tau_eta / tau_L
    ys_a = ormel_cuzzi_y_star(St_a) if y_star == "exact" else np.full_like(St_a, 1.6)
    ys_b = ormel_cuzzi_y_star(St_b) if y_star == "exact" else np.full_like(St_b, 1.6)
    Sstar_a = np.where(St_a >= 1.0, 1.0, ys_a * St_a)
    Sstar_b = np.where(St_b >= 1.0, 1.0, ys_b * St_b)
    St1, St2 = St_a[:, None], St_b[None, :]
    S12 = np.clip(np.maximum(Sstar_a[:, None], Sstar_b[None, :]), Se, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cls1 = lambda S: S ** 2 / (S12 + S) - S ** 2 / (1.0 + S)
        dI = np.where(St1 + St2 > 0.0, (St1 - St2) / (St1 + St2) * (cls1(St1) - cls1(St2)), 0.0)
    cls2 = lambda S: S12 - Se + S ** 2 / (S + S12) - S ** 2 / (S + Se)
    dII = cls2(St1) + cls2(St2)
    return np.sqrt(1.5 * v_g ** 2 * np.maximum(dI + dII, 0.0))


def mean_collision_speed(dV, V_lim=np.inf, mu=0.0):
    """Mean relative speed of the collisions that stick, <dv> = int_0^V v f(v) dv
    (Guillet et al. 2020, Eqs. 18-19 and Appendix C; Flower et al. 2005).

    The relative velocity is a Gaussian of rms dV (variance dV^2 / 3 per axis)
    shifted by a systematic drift mu (e.g. ambipolar), so its speed follows the
    skewed Maxwellian f(v) = (alpha / sqrt(pi) mu) v [exp(-alpha^2 (v - mu)^2)
    - exp(-alpha^2 (v + mu)^2)], alpha = (3/2)^1/2 / dV; collisions faster than
    the sticking limit V_lim bounce. Limits: mu = 0 gives their Eq. 18,
    (8 / 3 pi)^1/2 dV [1 - (1 + chi^2) exp(-chi^2)], chi = alpha V_lim; with
    V_lim = inf and mu = 0, the Maxwellian mean speed (8 / 3 pi)^1/2 dV.
    Arrays broadcast. The kernel is then K = sigma <dv>.
    """
    from scipy.special import erf

    dV, V, mu = np.broadcast_arrays(np.asarray(dV, dtype=float), np.asarray(V_lim, dtype=float),
                                    np.asarray(mu, dtype=float))
    out = np.zeros(dV.shape)
    ok = dV > 0.0
    al = np.where(ok, math.sqrt(1.5) / np.where(ok, dV, 1.0), 0.0)
    finite = np.isfinite(V)
    # mu ~ 0: their Eq. 18 (no cancellation)
    small = ok & (al * mu < 1e-3)
    chi = np.where(finite, al * np.where(finite, V, 0.0), np.inf)
    with np.errstate(over="ignore", invalid="ignore"):
        eq18 = math.sqrt(8.0 / (3.0 * math.pi)) * dV * np.where(finite, 1.0 - (1.0 + chi ** 2) * np.exp(-chi ** 2), 1.0)
    out = np.where(small, eq18, out)
    # general case: <dv> = alpha / (sqrt(pi) mu) [I(mu) - I(-mu)],
    # I(s) = int_{-s}^{V-s} (u + s)^2 exp(-alpha^2 u^2) du
    gen = ok & ~small
    if gen.any():
        a, m, Vg = al[gen], mu[gen], V[gen]

        def F(u, s):
            e = np.exp(-(a * u) ** 2)
            return (math.sqrt(math.pi) / (4.0 * a ** 3) * erf(a * u) - u * e / (2.0 * a ** 2)
                    - s * e / a ** 2 + s ** 2 * math.sqrt(math.pi) / (2.0 * a) * erf(a * u))

        def F_top(s):          # u -> V - s, or +inf
            fin = np.isfinite(Vg)
            u = np.where(fin, Vg - s, 0.0)
            inf_val = math.sqrt(math.pi) / (4.0 * a ** 3) + s ** 2 * math.sqrt(math.pi) / (2.0 * a)
            return np.where(fin, F(u, s), inf_val)

        I = lambda s: F_top(s) - F(-s, s)
        out[gen] = a / (math.sqrt(math.pi) * m) * (I(m) - I(-m))
    return out


def ambipolar_dv(t_s, m, Z, B, V_AD):
    """Relative ambipolar drift velocity of every pair (Guillet+20, Eq. 18).

    Gamma = omega_c t_s with omega_c = Z e B / (m c); the sign of Z sets the
    sense of the gyration, so oppositely charged grains drift apart across the field.
    """
    return ambipolar_dv_cross(t_s, m, Z, t_s, m, Z, B, V_AD)


def ambipolar_dv_cross(t_s1, m1, Z1, t_s2, m2, Z2, B, V_AD):
    """Relative ambipolar drift velocity between two grain populations (Guillet+20, Eq. 18)."""
    t_s1, m1, Z1 = (np.asarray(v, dtype=float) for v in (t_s1, m1, Z1))
    t_s2, m2, Z2 = (np.asarray(v, dtype=float) for v in (t_s2, m2, Z2))
    G1 = Z1 * E_STATC * B / (m1 * C_CGS) * t_s1
    G2 = Z2 * E_STATC * B / (m2 * C_CGS) * t_s2
    par1, perp1 = G1 ** 2 / (1.0 + G1 ** 2), G1 / (1.0 + G1 ** 2)
    par2, perp2 = G2 ** 2 / (1.0 + G2 ** 2), G2 / (1.0 + G2 ** 2)
    return float(V_AD) * np.sqrt((par1[:, None] - par2[None, :]) ** 2 + (perp1[:, None] - perp2[None, :]) ** 2)


#: ion-neutral momentum-transfer rate coefficient <sigma v>_in [cm^3 s^-1] (Draine, Roberge & Dalgarno 1983)
SIGMA_V_IN = 1.9e-9


def yan_lazarian_gyro_v(a, m, Z_rms, t_s, B, v_turb, L, rho_gas, T, mu=1.4, x_ion=None, nu_visc=None, n_H=None):
    """MHD fast-mode gyroresonance grain velocity v_gyro(a) [cm/s] (Yan, Lazarian & Draine 2004, ApJ 616, 895).

    Charged grains with Larmor frequency ``omega_L = |Z_rms| e B / (m c)`` and magnetization parameter
    ``Gamma_L = omega_L t_s > 1`` resonate with fast magnetosonic modes at ``k_res = omega_L / v_ph``
    (``v_ph = sqrt(v_A^2 + c_s^2)``) when ``k_res * L >= 1``, following a Kraichnan ``k^-3/2`` cascade from driving
    scale ``L`` down to the damping cutoff ``k_c = min(k_c,visc, k_c,in)`` (viscous and ion-neutral ambipolar
    damping). Returns 0 when ``B <= 0``, ``v_turb <= 0``, ``L <= 0``, ``Z_rms == 0``, or ``k_res * L < 1``.
    """
    a, m, Z_rms, t_s = (np.asarray(v, dtype=float) for v in (a, m, Z_rms, t_s))
    if B is None or B <= 0.0 or v_turb <= 0.0 or L <= 0.0 or rho_gas <= 0.0:
        return np.zeros_like(a)
    v_A = float(B) / math.sqrt(4.0 * math.pi * float(rho_gas))
    c_s = sound_speed(float(T), float(mu))
    v_ph = math.sqrt(v_A * v_A + c_s * c_s)
    # Fast-mode damping cutoff k_c [cm^-1]
    k_c = np.inf
    if nu_visc is not None and nu_visc > 0.0:
        k_c = min(k_c, (v_turb ** 2 / (nu_visc * v_ph * math.sqrt(L))) ** (2.0 / 3.0))
    if x_ion is not None and 0.0 < x_ion < 0.99 and v_A > 0.0:
        n_h_eff = (float(rho_gas) / (1.4 * MH_CGS)) if n_H is None else float(n_H)
        n_i = float(x_ion) * n_h_eff
        nu_ni = max(n_i * SIGMA_V_IN, 1e-30)
        k_in = (2.0 * nu_ni * v_turb ** 2 / (v_A * v_A * v_ph * math.sqrt(L))) ** (2.0 / 3.0)
        k_c = min(k_c, k_in)
    omega_L = np.abs(Z_rms) * E_STATC * float(B) / (m * C_CGS)
    Gamma_L = omega_L * t_s
    k_res = omega_L / max(v_ph, 1e-30)
    # Kraichnan fast-mode amplitude only where resonant scale lies inside the cascade (k_res * L >= 1)
    M_A = v_turb / max(v_A, 1e-30)
    v_drive = v_turb * min(1.0, M_A)
    kL = k_res * float(L)
    amp = np.where(kL >= 1.0, v_drive * np.maximum(kL, 1.0) ** (-0.25), 0.0)
    mag = Gamma_L / np.sqrt(1.0 + Gamma_L * Gamma_L)
    if np.isfinite(k_c) and k_c > 0.0:
        damp = np.exp(-np.minimum((k_res / k_c) ** 2, 746.0))
    else:
        damp = 1.0
    return np.where(omega_L > 0.0, amp * mag * damp, 0.0)


def reduced_mass(m):
    m = np.asarray(m, dtype=float)
    return m[:, None] * m[None, :] / (m[:, None] + m[None, :])


def coulomb_factor(a, m, Z, dv):
    """Coulomb focusing of point charges, max(1 - E_C / E_kin, 0), with
    E_C = Z_i Z_j e**2 / (a_i + a_j) and E_kin = m_red dv**2 / 2 (as in
    Vallucci-Goy et al. 2024): 0 for a barrier the pair cannot climb, > 1 for
    opposite charges."""
    a, Z = np.asarray(a, dtype=float), np.asarray(Z, dtype=float)
    E_C = Z[:, None] * Z[None, :] * E_STATC ** 2 / (a[:, None] + a[None, :])
    E_kin = 0.5 * reduced_mass(m) * dv ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(E_kin > 0.0, 1.0 - E_C / E_kin, np.where(E_C > 0.0, 0.0, 1.0))
    return np.maximum(f, 0.0)


def rolling_energy(gamma_s, a_mono, xi_crit=2e-7):
    """E_roll = 6 pi**2 xi_crit gamma_s a_mu for monomers of radius 2 a_mu
    (Dominik & Tielens 1997; Marchand+21, Eq. 51). a_mono: reduced monomer radius."""
    return 6.0 * math.pi ** 2 * xi_crit * gamma_s * a_mono
