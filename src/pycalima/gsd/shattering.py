"""Shattering and sticking of grains of one material (collision models for
``collisions.collide``).

Every collision is evaluated from the side of each grain, as in Hirashita &
Kobayashi (2013, HK13; Earth Planets Space 65, 1083): grain 1 colliding
with grain 2 at relative speed v loses an ejected mass M_ej,1 and keeps a
remnant m1 - M_ej,1, and likewise for grain 2. Two ejecta laws:

* ``"KT10"`` (Kobayashi & Tanaka 2010, Icarus 206, 735, in the form of HK13
  eqs. 6-9): M_ej = phi / (1 + phi) m1, phi = E_imp / (m1 Q*_D),
  E_imp = m1 m2 v^2 / (2 (m1 + m2)), Q*_D = P1 / (2 rho).
* ``"JTH96"`` (Jones, Tielens & Hollenbach 1996 as written in HK13 eqs.
  2-4; Hirashita & Yan 2009, HY09): M_ej = f_M M with the shocked mass

      M / m2 = (1 + 2R) / (2 (1 + R)^(9/16)) sigma_r^(-1/9)
               [M_r^2 / (sigma_1 M_1^2)]^(8/9),

  M_r = v / c0, M_1 = 2 phi1 / (1 + (1 + 4 s phi1)^(1/2)), phi1 = P1 /
  (rho c0^2), sigma(M) = 0.30 (s + 1/M - 0.11)^1.3 / (s + 1/M - 1),
  sigma_1 = sigma(M_1), sigma_r = sigma(M_r / (1 + R)), R = 1 (same
  material); the whole grain is ejected if M > m1 / 2. HY09 prints the
  exponent as 0.13 and omits the factor 2; HK13's form is used.

Fragments follow dN/da ~ a^-alpha_f (alpha_f = 3.3) from ``a_frag_min`` to
a_f,max = (0.0204 f)^(1/3) a1, f = M_ej / m1 (Guillet et al. 2009, HK13 eq.
5); if a_f,max < a_frag_min they go to the collector (HK13 removes them,
HY09 keeps them in the smallest bin).

Shattering occurs above ``v_shat`` (HY09 Table 2). With ``coagulation`` on,
grains stick below the Chokshi et al. (1993) threshold of HY09 eq. 8,

    v_coag = 2.14 F_stick [(a1^3 + a2^3) / (a1 + a2)^3]^(1/2)
             gamma^(5/6) / (E^(1/3) R12^(5/6) rho^(1/2)),

R12 = a1 a2 / (a1 + a2), 1/E = 2 (1 - nu^2) / E_Y for one material (the
Hertzian reduced modulus of Chokshi et al. 1993; HY09 print (1 - nu)^2,
which pyCALIMA used until 2026-11-26: v_coag was low by
((1 + nu)/(1 - nu))^(1/3), x0.89 for nu = 0.17, x0.69 for graphite's 0.5),
F_stick = 10; between the thresholds they bounce.

Relative velocities come either from a ``velocities.RelativeVelocity``
(Brownian + Ormel & Cuzzi 2007 turbulence + optional drift, with the
skewed-Maxwellian speed distribution): shattering is then ``n_speed``
channels of equal collision flux above v_shat at their quantile speeds, and
sticking the flux below v_coag, both continuous in grain size and gas
state; or from a callable ``velocity(a1, a2)`` returning a list of (weight,
v [cm/s]) arrays, e.g. ``hy09_directions(v_of_a)``, the four cases v1 + v2,
``|v1 - v2|``, v1, v2 of HY09/HK13 with weight 1/4 each, with hard thresholds
(kept for the HK13 benchmarks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import math

import numpy as np

from pycalima.gsd._jit import njit

from .collisions import (Channel, _bounded_hw, _deposit_segment, _fragments, _node_lo, run_rows,
                         threads_for)
from .velocities import DV_MIN, RelativeVelocity, coulomb_rate_factor, flux_quantile, log_flux_above

_E2 = 4.80320471e-10 ** 2


@dataclass(frozen=True)
class ShatterMaterial:
    """Material constants of HY09 Table 2 (cgs; v_shat in cm/s)."""

    name: str
    rho: float
    c0: float
    s: float
    v_shat: float
    P1: float
    P_v: float
    gamma: float
    E_young: float
    nu: float

    @property
    def Q_D(self) -> float:
        """Q*_D = P1 / (2 rho) [erg/g] (HK13 eq. 9)."""
        return self.P1 / (2.0 * self.rho)


SILICATE = ShatterMaterial("silicate", 3.3, 5.0e5, 1.2, 2.7e5, 3.0e11, 5.4e12, 25.0, 5.4e11, 0.17)
GRAPHITE = ShatterMaterial("graphite", 2.2, 1.8e5, 1.9, 1.2e5, 4.0e10, 5.8e12, 12.0, 3.4e10, 0.5)
#: metallic iron: Hugoniot & shattering from Tielens+94 Table 1 and Jones, Tielens & Hollenbach (1996, ApJ 469, 740)
#: Table 1 (c0 = 4.1 km/s, s = 1.5, Pv = 5.2e12, v_shat = 2.2 km/s; P1 = 5.5e11 dyn/cm^2 corrects JTH96 Table 1's
#: 10x decimal typo 0.055 -> 0.55 x 10^12 so 2 u_p(P1) = 2.4 km/s matches v_shat = 2.2 km/s). Metallic Fe elastic
#: constants: gamma = 2000 erg/cm^2 (surface energy of solid Fe), E_young = 2.1e12 dyn/cm^2, nu = 0.29.
IRON = ShatterMaterial("iron", 7.87, 4.1e5, 1.5, 2.2e5, 5.5e11, 5.2e12, 2000.0, 2.1e12, 0.29)
MATERIALS = {"silicate": SILICATE, "graphite": GRAPHITE, "iron": IRON}


def _sigma(Mach, s):
    x = s + 1.0 / Mach
    return 0.30 * (x - 0.11) ** 1.3 / (x - 1.0)


def shock_impedance_ratio(mat_target: ShatterMaterial, mat_proj: ShatterMaterial, v=None):
    """Shock-impedance ratio R = u_p / u_t for projectile ``mat_proj`` hitting target ``mat_target``.

    For identical materials returns 1.0 exactly. For unlike materials with relative speed ``v`` [cm/s], solves the
    exact linear-Hugoniot pressure-matching quadratic ``rho_t (c_t + s_t u_t) u_t = rho_p (c_p + s_p u_p) u_p`` with
    ``u_t + u_p = v`` (reducing to Tielens+94 Eq. 2.13 ``sqrt(s_t rho_t / (s_p rho_p))`` as ``v -> inf``). When
    ``v`` is None, returns the Tielens+94 Eq. 2.13 strong-shock limit."""
    if mat_target == mat_proj:
        return 1.0 if v is None else np.ones_like(np.asarray(v, float))
    if v is None:
        return math.sqrt((mat_target.s * mat_target.rho) / (mat_proj.s * mat_proj.rho))
    vv = np.maximum(np.asarray(v, float), 1e-30)
    rt, ct, st = mat_target.rho, mat_target.c0, mat_target.s
    rp, cp, sp = mat_proj.rho, mat_proj.c0, mat_proj.s
    # Solve (rt*st - rp*sp) u_t^2 + (rt*ct + rp*cp + 2*rp*sp*v) u_t - rp*(cp*v + sp*v^2) = 0
    A = rt * st - rp * sp
    B = rt * ct + rp * cp + 2.0 * rp * sp * vv
    C = -rp * (cp * vv + sp * vv * vv)
    disc = np.maximum(B * B - 4.0 * A * C, 0.0)
    # Numerically stable root for all A (positive, negative, or zero) without catastrophic cancellation
    ut = -2.0 * C / (B + np.sqrt(disc))
    ut = np.clip(ut, 1e-30 * vv, (1.0 - 1e-15) * vv)
    return (vv - ut) / ut


def jth96_shocked_mass_ratio(material: ShatterMaterial, v, R=1.0):
    """M / m_projectile, the mass shocked to P1 per unit projectile mass
    (HK13 eq. 2 without f_M; Tielens+94 eq. 2.25 for general impedance ratio R)."""
    v = np.asarray(v, float)
    R = np.asarray(R, float)
    phi1 = material.P1 / (material.rho * material.c0 ** 2)
    M1 = 2.0 * phi1 / (1.0 + np.sqrt(1.0 + 4.0 * material.s * phi1))
    sig1 = _sigma(M1, material.s)
    Mr = np.maximum(v, 1e-30) / material.c0
    sigr = _sigma(Mr / (1.0 + R), material.s)
    return ((1.0 + 2.0 * R) / (2.0 * (1.0 + R) ** (9.0 / 16.0)) * sigr ** (-1.0 / 9.0)
            * (Mr ** 2 / (sig1 * M1 ** 2)) ** (8.0 / 9.0))


def ejected_mass(material, m1, m2, v, law="KT10", f_M=0.4, R=1.0):
    """Mass ejected from grain m1 hit by m2 at relative speed v."""
    m1 = np.asarray(m1, float)
    m2 = np.asarray(m2, float)
    if law == "KT10":
        E = 0.5 * m1 * m2 / (m1 + m2) * np.asarray(v, float) ** 2
        phi = E / (m1 * material.Q_D)
        return phi / (1.0 + phi) * m1
    if law == "JTH96":
        M = m2 * jth96_shocked_mass_ratio(material, v, R=R)
        return np.where(M > 0.5 * m1, m1, np.minimum(f_M * M, m1))
    raise ValueError(f"unknown ejecta law {law!r}")


def coagulation_threshold(material, a1, a2, F_stick=10.0):
    """HY09 eq. 8 (Chokshi et al. 1993) [cm/s], with CTH93's reduced modulus 1/E = 2 (1 - nu^2) / E_Y (module doc).

    F_stick = 10 (Blum 2000, via YLD04/HY09) and a dry surface energy (~10x the 0.025 J m^-2 of CTH93) are two
    explanations of the same laboratory gap (Kimura+15, Steinpilz+19): use one, not both."""
    a1 = np.asarray(a1, float)
    a2 = np.asarray(a2, float)
    R12 = a1 * a2 / (a1 + a2)
    E = material.E_young / (2.0 * (1.0 - material.nu ** 2))
    return (2.14 * F_stick * np.sqrt((a1 ** 3 + a2 ** 3) / (a1 + a2) ** 3)
            * material.gamma ** (5.0 / 6.0) / (E ** (1.0 / 3.0) * R12 ** (5.0 / 6.0)
                                              * np.sqrt(material.rho)))


def hy09_directions(v_of_a: Callable):
    """Relative velocities v1 + v2, ``|v1 - v2|``, v1 and v2, weight 1/4 each,
    from a velocity dispersion v(a) (HY09 s. 2.2; HK13 s. 2.2).

    v(a) should be continuous: rates are evaluated at the bin nodes, and a
    node sitting on a jump (e.g. HK13's step at a_c) switches them on and off
    as it moves, which makes the sub-step control chatter. Smooth steps over
    ~10% in a."""

    def velocity(a1, a2):
        v1 = np.asarray(v_of_a(a1), float)
        v2 = np.asarray(v_of_a(a2), float)
        v1, v2 = np.broadcast_arrays(v1, v2)
        return [(0.25, v1 + v2), (0.25, np.abs(v1 - v2)), (0.25, v1), (0.25, v2)]

    return velocity


class GrainCollisions:
    """Shattering (and optionally sticking) for one material.

    ``velocity``: a ``RelativeVelocity`` (continuous; recommended) or a
    callable (a1, a2) -> list of (weight, v) arrays (``hy09_directions``).
    ``n_speed``: flux-quantile channels for shattering with a
    ``RelativeVelocity``; with its ``charges``, rates include Coulomb
    focusing/barriers averaged over the charge points of both grains, and
    impact speeds the mean-charge barrier. ``table_ppd`` (default 24; None
    for the exact direct evaluation): if set, the rates
    and impact speeds are tabulated per environment on a log-radius grid with
    this many points per decade and interpolated (call ``refresh()`` after
    mutating a drift or charge provider in place; new numbers or new provider
    objects are detected). With the table, pairs whose
    number and mass rates are both below ``prune`` times the totals are
    skipped (1e-12, far below the 1e-8 the step control resolves).
    ``n_speed`` = 4 is converged to ~1% against 8 in a 10 Myr WIM run; 2
    costs ~3% and halves the time.
    ``a_frag_min`` [cm] is the smallest fragment (HK13: the grid minimum).
    ``collector``: ``"remove"`` (HK13) or ``"smallest"`` (HY09).
    ``pair_rule``: a ``pairs.PairRule`` for carbon's molecules (no molecule-molecule outcome; molecule + larger
    particle by impact speed); it needs a ``RelativeVelocity`` and ``collector="remove"``, and takes the generic
    pair sum (the fused table paths have no destroy channel). None (default): every pair as grains."""

    def __init__(self, material, velocity, law="KT10", alpha_f=3.3, f_M=0.4,
                 a_frag_min=3e-8, collector="remove", coagulation=False, F_stick=10.0,
                 v_shat: Optional[float] = None, n_speed=4, table_ppd: Optional[float] = 24,
                 threads: Optional[int] = None, prune: float = 1e-12, pair_rule=None):
        if pair_rule is not None:
            if not isinstance(velocity, RelativeVelocity):
                raise ValueError("pair_rule needs a RelativeVelocity")
            if collector != "remove":
                raise ValueError("pair_rule needs collector='remove' (destroyed molecules go to the gas)")
        self.pair_rule = pair_rule
        self.material = MATERIALS[material] if isinstance(material, str) else material
        self.velocity = velocity
        self.law = law
        self.alpha_f = float(alpha_f)
        self.f_M = f_M
        self.a_frag_min = float(a_frag_min)
        self.collector = collector
        self.coagulation = coagulation
        self.F_stick = F_stick
        self.v_shat = self.material.v_shat if v_shat is None else float(v_shat)
        self.n_speed = int(n_speed)
        self.table_ppd = table_ppd
        self.threads = threads
        self.prune = float(prune)
        self._table = None

    def _shatter_products(self, a1, m1, m2, v):
        mej = ejected_mass(self.material, m1, m2, v, self.law, self.f_M)
        f = np.clip(mej / m1, 0.0, 1.0)
        a_hi = (0.0204 * f) ** (1.0 / 3.0) * a1
        return m1 - mej, mej, a_hi

    def channels(self, a, m):
        if isinstance(self.velocity, RelativeVelocity):
            return self._distributed_channels(a, m)
        A1, A2 = a[:, None], a[None, :]
        M1, M2 = m[:, None], m[None, :]
        sig = np.pi * (A1 + A2) ** 2
        lo = np.full(np.broadcast(A1, A2).shape, self.a_frag_min)
        v_c = coagulation_threshold(self.material, A1, A2, self.F_stick) if self.coagulation else None
        out = []
        for wt, v in self.velocity(A1, A2):
            v = np.broadcast_to(np.asarray(v, float), lo.shape)
            K = np.where(v > self.v_shat, wt * sig * v, 0.0)
            if np.any(K > 0):
                r1, e1, h1 = self._shatter_products(A1, M1, M2, v)
                r2, e2, h2 = self._shatter_products(A2, M2, M1, v)
                out.append(Channel(K, rem1=r1, frag1=e1, a_hi1=h1, a_lo1=lo,
                                   rem2=r2, frag2=e2, a_hi2=h2, a_lo2=lo))
            if self.coagulation:
                Kc = np.where(v < v_c, wt * sig * v, 0.0)
                if np.any(Kc > 0):
                    out.append(Channel(Kc, rem1=M1 + M2))
        if not out:
            out.append(Channel(np.zeros(lo.shape)))
        return out

    def refresh(self):
        """Drop the pair table (the environment changed)."""
        self._table = None

    def _pair_fields(self, a, m):
        """Total shattering rate coefficient, impact speeds of the n_speed
        flux-quantile channels, and sticking rate coefficient for all pairs."""
        vel = self.velocity
        A1, A2 = a[:, None], a[None, :]
        M1, M2 = m[:, None], m[None, :]
        sig = np.pi * (A1 + A2) ** 2
        dV, mu = vel.pair_statistics(a, m, self.material.rho)
        alpha = np.sqrt(1.5) / np.maximum(dV, DV_MIN)
        s = alpha * mu
        v_mean = vel.collision_speeds(dV, mu, 0.0, 1)[0]
        m_red = M1 * M2 / (M1 + M2)
        v_c = coagulation_threshold(self.material, A1, A2, self.F_stick) if self.coagulation else None
        if vel.charges is None:
            vC2m = np.zeros_like(sig)
            f_shat = flux_above_(alpha * self.v_shat, s)
            f_stick = -np.expm1(log_flux_above(alpha * v_c, s)) if self.coagulation else None
        else:
            Z, wz = vel.charges(a)
            Z, wz = np.asarray(Z, float), np.asarray(wz, float)
            if wz.ndim == 1:
                Zm = Z @ wz
                W = np.broadcast_to(wz[None, :], Z.shape)
            else:
                Zm = np.sum(Z * wz, axis=-1)
                W = wz
            vC2m = 2.0 * _E2 * Zm[:, None] * Zm[None, :] / ((A1 + A2) * m_red)
            f_shat = np.zeros_like(sig)
            f_stick = np.zeros_like(sig) if self.coagulation else None
            n_q = Z.shape[1]
            for i in range(n_q):
                wi = W[:, i][:, None]
                if not np.any(wi > 0.0):
                    continue
                zi = Z[:, i][:, None]
                for j in range(n_q):
                    wj = W[:, j][None, :]
                    ww = wi * wj
                    if not np.any(ww > 0.0):
                        continue
                    vC2 = 2.0 * _E2 * zi * Z[:, j][None, :] / ((A1 + A2) * m_red)
                    f_shat += ww * coulomb_rate_factor(alpha, s, vC2, self.v_shat)
                    if self.coagulation:
                        lo_i = np.sqrt(np.maximum(-vC2, 0.0))
                        hi_i = np.sqrt(np.maximum(v_c ** 2 - vC2, 0.0))
                        f_stick += ww * coulomb_rate_factor(alpha, s, vC2, lo_i, hi_i)
        # channel speeds: equal-flux quantiles above the threshold, as impact speeds
        Ua = alpha * np.sqrt(np.maximum(self.v_shat ** 2 + vC2m, 0.0))
        lc = log_flux_above(Ua, s)
        ks = (np.arange(self.n_speed) + 0.5) / self.n_speed
        y = -(lc[None] + np.log1p(-ks)[:, None, None])
        v_q = flux_quantile(np.broadcast_to(s, y.shape), y) / alpha
        v_imp = np.sqrt(np.maximum(v_q ** 2 - vC2m, self.v_shat ** 2))
        K_shat = sig * v_mean * f_shat
        K_stick = sig * v_mean * f_stick if self.coagulation else None
        return K_shat, v_imp, K_stick

    def _fields(self, a, m):
        """``_pair_fields``, or its interpolation from a pair table on a
        log-radius grid, linear on the triangles of each cell split along its
        diagonal: the turbulent relative velocity has a cusp at a1 = a2
        (Ormel & Cuzzi's class I term ~ |St1 - St2|), which then lies on
        triangle edges and is never interpolated across."""
        if not self.table_ppd:
            return self._pair_fields(a, m)
        lo, hi = a.min(), a.max()
        t = self._table
        key = self._env_key()
        if t is None or lo < t["a"][0] or hi > t["a"][-1] or t.get("key") != key:
            n = max(int(np.ceil(np.log10(4.0 * hi / lo) * self.table_ppd)) + 1, 4)
            at = np.geomspace(lo / 2.0, hi * 2.0, n)
            K, v, Kc = self._pair_fields(at, 4.0 / 3.0 * np.pi * self.material.rho * at ** 3)
            t = self._table = {"a": at, "lK": np.log(np.maximum(K, 1e-300)), "v": v, "key": key,
                               "lKc": None if Kc is None else np.log(np.maximum(Kc, 1e-300))}
        la = np.log(t["a"])
        f = np.clip((np.log(a) - la[0]) / (la[1] - la[0]), 0.0, la.size - 1 - 1e-9)
        x, y = f[:, None] + 0 * f[None, :], f[None, :] + 0 * f[:, None]
        i, j = x.astype(int), y.astype(int)
        p, q = x - i, y - j
        low = p >= q

        def tri(T):
            T00, T11 = T[..., i, j], T[..., i + 1, j + 1]
            T10, T01 = T[..., i + 1, j], T[..., i, j + 1]
            return np.where(low, T00 + p * (T10 - T00) + q * (T11 - T10),
                            T00 + q * (T01 - T00) + p * (T11 - T01))

        def pos(lT):
            v_ = np.exp(tri(lT))
            return np.where(v_ < 1e-299, 0.0, v_)

        return pos(t["lK"]), tri(t["v"]), None if t["lKc"] is None else pos(t["lKc"])

    def pair_terms(self, grid, m_nodes, w, wid, a, m):
        """(F, L, H) of the collision operator from the fused, threaded pair
        sum (``_shatter_rows``), with a pair table; None otherwise (also with a pair rule)."""
        if self.pair_rule is not None or not (self.table_ppd and isinstance(self.velocity, RelativeVelocity)):
            return None
        t = self._ensure_table(a, m)
        la = np.log(t["a"])
        f = np.clip((np.log(a) - la[0]) / (la[1] - la[0]), 0.0, la.size - 1 - 1e-9)
        mat = self.material
        lKc = t["lKc"] if t["lKc"] is not None else np.zeros((1, 1))
        args = (2 * grid.n_bins, m_nodes, w, wid, np.ascontiguousarray(a), f, t["lK"],
                np.ascontiguousarray(t["v"]), lKc, 0 if self.law == "KT10" else 1, mat.Q_D,
                self._jth_A(), mat.c0, mat.s, self.f_M, self.a_frag_min, bool(self.coagulation),
                grid.m_edges, grid.a_edges, float(grid.rho), float(self.alpha_f),
                self.collector == "smallest")
        if self.prune > 0.0:
            tN, tM = _shatter_totals(2 * grid.n_bins, m_nodes, w, f, t["lK"], lKc,
                                     bool(self.coagulation))
            args = args + (self.prune * tN, self.prune * tM)
        else:
            args = args + (0.0, 0.0)
        n_ch = self.n_speed + (1 if self.coagulation else 0)
        n_threads = self.threads if self.threads is not None else threads_for(
            n_ch * a.size * (a.size + 1) // 2)
        return run_rows(_shatter_rows, args, grid.n_bins, grid.a_edges, float(grid.rho),
                        float(self.alpha_f), n_threads)

    def _jth_A(self):
        mat = self.material
        phi1 = mat.P1 / (mat.rho * mat.c0 ** 2)
        M1 = 2.0 * phi1 / (1.0 + math.sqrt(1.0 + 4.0 * mat.s * phi1))
        return 3.0 / (2.0 * 2.0 ** (9.0 / 16.0)) * (1.0 / (_sigma(M1, mat.s) * M1 ** 2)) ** (8.0 / 9.0)

    def _env_key(self):
        """State the pair table depends on: the gas, turbulence and drift and
        charge providers of the velocity model (a changed provider object, or
        changed numbers, rebuild the table; a provider mutated in place needs
        ``refresh()``)."""
        v = self.velocity
        return (v.T, v.n_H, v.mu, v.rho_gas, v.mu_particle, v.x_ion, v.v_turb, v.L,
                v.sigma_neutral, v.y_star, v.brownian, v.B, v.V_AD, v.mhd_gyro,
                id(v.drift), id(v.charges), self.v_shat, self.n_speed, self.coagulation,
                self.F_stick, self.material)

    def _ensure_table(self, a, m):
        t = self._table
        if (t is None or a.min() < t["a"][0] or a.max() > t["a"][-1]
                or t.get("key") != self._env_key()):
            self._table = None
            self._fields(a, m)
            t = self._table
        return t

    def stacked_channels(self, a, m):
        """Channel arrays (K, rem, frag, a_hi, a_lo) for the collision kernel
        directly, compiled, from the pair table (``table_ppd`` set); None
        otherwise (``collisions`` then stacks ``channels``), and with a pair rule."""
        if self.pair_rule is not None or not (self.table_ppd and isinstance(self.velocity, RelativeVelocity)):
            return None
        self._fields(a[:2], m[:2]) if self._table is None else None
        t = self._table
        if a.min() < t["a"][0] or a.max() > t["a"][-1]:
            self._table = None
            self._fields(a, m)
            t = self._table
        la = np.log(t["a"])
        mat = self.material
        phi1 = mat.P1 / (mat.rho * mat.c0 ** 2)
        M1 = 2.0 * phi1 / (1.0 + math.sqrt(1.0 + 4.0 * mat.s * phi1))
        sig1 = _sigma(M1, mat.s)
        jth_A = 3.0 / (2.0 * 2.0 ** (9.0 / 16.0)) * (1.0 / (sig1 * M1 ** 2)) ** (8.0 / 9.0)
        lKc = t["lKc"] if t["lKc"] is not None else np.zeros((1, 1))
        return _channels_from_table(np.ascontiguousarray(a, float), np.ascontiguousarray(m, float),
                                    float(la[0]), float(la[1] - la[0]), la.size, t["lK"],
                                    np.ascontiguousarray(t["v"]), lKc,
                                    0 if self.law == "KT10" else 1, mat.Q_D, jth_A, mat.c0, mat.s,
                                    self.f_M, self.a_frag_min, bool(self.coagulation))

    def _distributed_channels(self, a, m):
        """Channels from the speed distribution of every pair."""
        A1, A2 = a[:, None], a[None, :]
        M1, M2 = m[:, None], m[None, :]
        K_shat, v_imp, K_stick = self._fields(a, m)
        lo = np.full(K_shat.shape, self.a_frag_min)
        out = []
        K = K_shat / self.n_speed
        if np.any(K > 0):
            for v in v_imp:
                r1, e1, h1 = self._shatter_products(A1, M1, M2, v)
                r2, e2, h2 = self._shatter_products(A2, M2, M1, v)
                out.append(Channel(K, rem1=r1, frag1=e1, a_hi1=h1, a_lo1=lo,
                                   rem2=r2, frag2=e2, a_hi2=h2, a_lo2=lo))
        if self.coagulation:
            out.append(Channel(K_stick, rem1=M1 + M2))
        if not out:
            out.append(Channel(np.zeros(K_shat.shape)))
        if self.pair_rule is not None:
            out = self.pair_rule.apply(out, a, m, self.velocity, self.material.rho, self.a_frag_min)
        return out


def flux_above_(u, s):
    return np.exp(log_flux_above(u, s))


@njit(cache=True)
def _ejecta(m1, m2, v, law, Q_D, jth_A, c0, s_, f_M):
    """Mass ejected from m1 hit by m2 at v (law 0: KT10, 1: JTH96)."""
    if law == 0:
        phi = 0.5 * m2 / (m1 + m2) * v * v / Q_D
        return phi / (1.0 + phi) * m1
    Mr = max(v, 1e-30) / c0
    x = s_ + 2.0 / Mr                       # sigma(M_r / (1 + R)), R = 1
    sig_r = 0.30 * (x - 0.11) ** 1.3 / (x - 1.0)
    M = m2 * jth_A * sig_r ** (-1.0 / 9.0) * (Mr * Mr) ** (8.0 / 9.0)
    if M > 0.5 * m1:
        return m1
    return min(f_M * M, m1)


@njit(cache=True)
def _channels_from_table(a, m, la0, dla, n_tab, lK, V, lKc, law, Q_D, jth_A, c0, s_, f_M,
                         a_frag_min, coag):
    """Channel arrays (upper triangle q >= p) from the pair table, linear on
    the triangles of each cell split along its diagonal."""
    P = a.size
    nq = V.shape[0]
    C = nq + (1 if coag else 0)
    K = np.zeros((C, P, P))
    rem = np.zeros((2, C, P, P))
    frag = np.zeros((2, C, P, P))
    ahi = np.ones((2, C, P, P))
    alo = np.ones((2, C, P, P))
    f = np.empty(P)
    for p in range(P):
        f[p] = min(max((math.log(a[p]) - la0) / dla, 0.0), n_tab - 1 - 1e-9)
    for p in range(P):
        for q in range(p, P):
            x, y = f[p], f[q]
            i, j = int(x), int(y)
            u, w = x - i, y - j
            if u >= w:
                c00, c10, c11 = 1.0 - u, u - w, w      # (i,j), (i+1,j), (i+1,j+1)
                i1, j1, i2, j2 = i + 1, j, i + 1, j + 1
            else:
                c00, c10, c11 = 1.0 - w, w - u, u      # (i,j), (i,j+1), (i+1,j+1)
                i1, j1, i2, j2 = i, j + 1, i + 1, j + 1
            lk = c00 * lK[i, j] + c10 * lK[i1, j1] + c11 * lK[i2, j2]
            kk = math.exp(lk)
            if kk < 1e-299:
                kk = 0.0
            m1, m2 = m[p], m[q]
            for k in range(nq):
                K[k, p, q] = kk / nq
                if kk == 0.0:
                    continue
                v = c00 * V[k, i, j] + c10 * V[k, i1, j1] + c11 * V[k, i2, j2]
                e1 = _ejecta(m1, m2, v, law, Q_D, jth_A, c0, s_, f_M)
                e2 = _ejecta(m2, m1, v, law, Q_D, jth_A, c0, s_, f_M)
                rem[0, k, p, q] = m1 - e1
                rem[1, k, p, q] = m2 - e2
                frag[0, k, p, q] = e1
                frag[1, k, p, q] = e2
                ahi[0, k, p, q] = (0.0204 * min(max(e1 / m1, 0.0), 1.0)) ** (1.0 / 3.0) * a[p]
                ahi[1, k, p, q] = (0.0204 * min(max(e2 / m2, 0.0), 1.0)) ** (1.0 / 3.0) * a[q]
                alo[0, k, p, q] = a_frag_min
                alo[1, k, p, q] = a_frag_min
            if coag:
                lc = c00 * lKc[i, j] + c10 * lKc[i1, j1] + c11 * lKc[i2, j2]
                kc = math.exp(lc)
                K[nq, p, q] = kc if kc >= 1e-299 else 0.0
                rem[0, nq, p, q] = m1 + m2
    return K, rem, frag, ahi, alo


@njit(cache=True, nogil=True)
def _shatter_rows(t, T, P, m, w, wid, a, f, lK, V, lKc, law, Q_D, jth_A, c0, s_, f_M,
                  a_frag_min, coag, m_edges, a_edges, rho, alpha, keep_small, thr_N, thr_M,
                  F, L, H, D):
    """Fused pair sum of ``GrainCollisions`` with a pair table: rows p = t,
    t + T, ... of the node pairs, with rates and impact speeds interpolated
    on the table's triangles and the ejecta computed on the fly (the same
    deposits as ``collisions._pair_rows`` on ``_channels_from_table``).
    Pairs whose number and mass rates are both below thr_N and thr_M are
    skipped."""
    mfac = 4.0 / 3.0 * math.pi * rho
    eM = 4.0 - alpha
    eN = 1.0 - alpha
    nb = m.shape[0]
    GM = np.empty(nb + 1)
    GN = np.empty(nb + 1)
    for k in range(nb + 1):
        GM[k] = a_edges[k] ** eM
        GN[k] = a_edges[k] ** eN
    geo_m = np.array([math.log(m_edges[0]), 1.0 / math.log(m_edges[1] / m_edges[0])])
    geo_a = np.array([math.log(a_edges[0]), 1.0 / math.log(a_edges[1] / a_edges[0])])
    nq = V.shape[0]
    Lf = math.log(a_frag_min)
    lo_pre = (Lf, math.exp(eM * Lf), math.exp(eN * Lf))
    for p in range(t, P, T):
        i, ia = p // 2, p % 2
        wp = w[i, ia]
        if wp <= 0.0:
            continue
        mp, ap, wdp = m[i, ia], a[p], wid[i, ia]
        lop = _node_lo(m_edges, wid, i, ia)
        for q in range(p, P):
            j, jb = q // 2, q % 2
            wq = w[j, jb]
            if wq <= 0.0:
                continue
            mq, aq, wdq = m[j, jb], a[q], wid[j, jb]
            loq = _node_lo(m_edges, wid, j, jb)
            x, y = f[p], f[q]
            ii, jj = int(x), int(y)
            u, v_ = x - ii, y - jj
            if u >= v_:
                c00, c10, c11 = 1.0 - u, u - v_, v_
                i1, j1 = ii + 1, jj
            else:
                c00, c10, c11 = 1.0 - v_, v_ - u, u
                i1, j1 = ii, jj + 1
            pair = (0.5 if q == p else 1.0) * wp * wq
            fp = mp / (mp + mq)
            fq = 1.0 - fp
            kk = math.exp(c00 * lK[ii, jj] + c10 * lK[i1, j1] + c11 * lK[ii + 1, jj + 1])
            if thr_N > 0.0:
                ksum = kk
                if coag:
                    ksum += math.exp(c00 * lKc[ii, jj] + c10 * lKc[i1, j1]
                                     + c11 * lKc[ii + 1, jj + 1])
                rN = pair * ksum
                if rN < thr_N and rN * (mp + mq) < thr_M:
                    continue
            if kk >= 1e-299:
                r = pair * kk / nq
                for k in range(nq):
                    vv = c00 * V[k, ii, jj] + c10 * V[k, i1, j1] + c11 * V[k, ii + 1, jj + 1]
                    e1 = _ejecta(mp, mq, vv, law, Q_D, jth_A, c0, s_, f_M)
                    e2 = _ejecta(mq, mp, vv, law, Q_D, jth_A, c0, s_, f_M)
                    L[i] += r
                    L[j] += r
                    r1, r2 = mp - e1, mq - e2
                    if r1 > 0.0:
                        s1 = min(r1 / mp, 1.0)
                        hw = _bounded_hw(0.5 * wdp * s1, r1, lop * s1, (lop + wdp) * s1)
                        _deposit_segment(F, H, i, j, fp, fq, r, r1, hw, m_edges, keep_small, geo_m)
                    if r2 > 0.0:
                        s2 = min(r2 / mq, 1.0)
                        hw = _bounded_hw(0.5 * wdq * s2, r2, loq * s2, (loq + wdq) * s2)
                        _deposit_segment(F, H, i, j, fp, fq, r, r2, hw, m_edges, keep_small, geo_m)
                    if e1 > 0.0:
                        h1 = (0.0204 * min(e1 / mp, 1.0)) ** (1.0 / 3.0) * ap
                        _fragments(F, H, D, i, j, fp, fq, r, e1, a_frag_min, h1, m_edges, a_edges,
                                   GM, GN, eM, eN, mfac, keep_small, geo_a, lo_pre)
                    if e2 > 0.0:
                        h2 = (0.0204 * min(e2 / mq, 1.0)) ** (1.0 / 3.0) * aq
                        _fragments(F, H, D, i, j, fp, fq, r, e2, a_frag_min, h2, m_edges, a_edges,
                                   GM, GN, eM, eN, mfac, keep_small, geo_a, lo_pre)
            if coag:
                kc = math.exp(c00 * lKc[ii, jj] + c10 * lKc[i1, j1] + c11 * lKc[ii + 1, jj + 1])
                if kc >= 1e-299:
                    r = pair * kc
                    L[i] += r
                    L[j] += r
                    mr = mp + mq
                    hw = _bounded_hw(0.5 * (wdp + wdq), mr, lop + loq, lop + wdp + loq + wdq)
                    _deposit_segment(F, H, i, j, fp, fq, r, mr, hw, m_edges, keep_small, geo_m)


@njit(cache=True, nogil=True)
def _shatter_totals(P, m, w, f, lK, lKc, coag):
    """Total collision number and mass rates over all node pairs (q >= p),
    for the negligible-pair threshold of ``_shatter_rows``."""
    tN = 0.0
    tM = 0.0
    for p in range(P):
        i, ia = p // 2, p % 2
        wp = w[i, ia]
        if wp <= 0.0:
            continue
        for q in range(p, P):
            j, jb = q // 2, q % 2
            wq = w[j, jb]
            if wq <= 0.0:
                continue
            x, y = f[p], f[q]
            ii, jj = int(x), int(y)
            u, v_ = x - ii, y - jj
            if u >= v_:
                c00, c10, c11 = 1.0 - u, u - v_, v_
                i1, j1 = ii + 1, jj
            else:
                c00, c10, c11 = 1.0 - v_, v_ - u, u
                i1, j1 = ii, jj + 1
            k = math.exp(c00 * lK[ii, jj] + c10 * lK[i1, j1] + c11 * lK[ii + 1, jj + 1])
            if coag:
                k += math.exp(c00 * lKc[ii, jj] + c10 * lKc[i1, j1] + c11 * lKc[ii + 1, jj + 1])
            r = (0.5 if q == p else 1.0) * wp * wq * k
            tN += r
            tM += r * (m[i, ia] + m[j, jb])
    return tN, tM



class CrossShattering:
    """Directed cross-chain shattering operator (CODE D19): projectile chain ``proj_material`` shatters target chain
    ``target_material`` (shattering only, no unlike-material coagulation; target products return strictly to the
    target chain, conserving each chain's mass to machine precision).

    The pair table rescales the projectile radius axis by ``rho_p / rho_t`` so that the Ormel & Cuzzi turbulent
    velocity cusp (``rho_t a_t = rho_p a_p``) sits on the diagonal of the triangular interpolation."""

    def __init__(self, target_material, proj_material, velocity: RelativeVelocity,
                 charges_target=None, charges_proj=None, law="KT10", alpha_f=3.3, f_M=0.4,
                 a_frag_min=3e-8, collector="remove", v_shat: Optional[float] = None,
                 n_speed=4, table_ppd: Optional[float] = 24, molecular_bins: int = 0,
                 proj_molecular_bins: int = 0):
        self.target_material = MATERIALS[target_material] if isinstance(target_material, str) else target_material
        self.proj_material = MATERIALS[proj_material] if isinstance(proj_material, str) else proj_material
        self.velocity = velocity
        self.charges_target = charges_target
        self.charges_proj = charges_proj
        self.law = law
        self.alpha_f = float(alpha_f)
        self.f_M = float(f_M)
        self.a_frag_min = float(a_frag_min)
        self.collector = collector
        self.v_shat = self.target_material.v_shat if v_shat is None else float(v_shat)
        self.n_speed = int(n_speed)
        self.table_ppd = table_ppd
        self.molecular_bins = int(molecular_bins)
        self.proj_molecular_bins = int(proj_molecular_bins)
        self._table = None

    def _pair_fields_cross(self, a_t, m_t, a_p, m_p):
        vel = self.velocity
        A1, A2 = a_t[:, None], a_p[None, :]
        M1, M2 = m_t[:, None], m_p[None, :]
        sig = np.pi * (A1 + A2) ** 2
        dV, mu = vel.pair_statistics_cross(a_t, m_t, self.target_material.rho,
                                           a_p, m_p, self.proj_material.rho,
                                           charges1=self.charges_target, charges2=self.charges_proj)
        alpha = np.sqrt(1.5) / np.maximum(dV, DV_MIN)
        s = alpha * mu
        v_mean = vel.collision_speeds(dV, mu, 0.0, 1)[0]
        m_red = M1 * M2 / (M1 + M2)
        if self.charges_target is None or self.charges_proj is None:
            vC2m = np.zeros_like(sig)
            f_shat = flux_above_(alpha * self.v_shat, s)
        else:
            Z1, w1 = self.charges_target(a_t)
            Z2, w2 = self.charges_proj(a_p)
            Z1, w1 = np.asarray(Z1, float), np.asarray(w1, float)
            Z2, w2 = np.asarray(Z2, float), np.asarray(w2, float)
            W1 = np.broadcast_to(w1[None, :], Z1.shape) if w1.ndim == 1 else w1
            W2 = np.broadcast_to(w2[None, :], Z2.shape) if w2.ndim == 1 else w2
            Zm1 = np.sum(Z1 * W1, axis=-1)
            Zm2 = np.sum(Z2 * W2, axis=-1)
            vC2m = 2.0 * _E2 * Zm1[:, None] * Zm2[None, :] / ((A1 + A2) * m_red)
            f_shat = np.zeros_like(sig)
            for i in range(Z1.shape[1]):
                wi = W1[:, i][:, None]
                if not np.any(wi > 0.0):
                    continue
                zi = Z1[:, i][:, None]
                for j in range(Z2.shape[1]):
                    wj = W2[:, j][None, :]
                    ww = wi * wj
                    if not np.any(ww > 0.0):
                        continue
                    vC2 = 2.0 * _E2 * zi * Z2[:, j][None, :] / ((A1 + A2) * m_red)
                    f_shat += ww * coulomb_rate_factor(alpha, s, vC2, self.v_shat)
        Ua = alpha * np.sqrt(np.maximum(self.v_shat ** 2 + vC2m, 0.0))
        lc = log_flux_above(Ua, s)
        ks = (np.arange(self.n_speed) + 0.5) / self.n_speed
        y = -(lc[None] + np.log1p(-ks)[:, None, None])
        v_q = flux_quantile(np.broadcast_to(s, y.shape), y) / alpha
        v_imp = np.sqrt(np.maximum(v_q ** 2 - vC2m, self.v_shat ** 2))
        return sig * v_mean * f_shat, v_imp

    def _fields(self, a_t, m_t, a_p, m_p, rho_t_grid=None, rho_p_grid=None):
        if not self.table_ppd:
            return self._pair_fields_cross(a_t, m_t, a_p, m_p)
        rho_tm = self.target_material.rho if rho_t_grid is None else float(rho_t_grid)
        rho_pm = self.proj_material.rho if rho_p_grid is None else float(rho_p_grid)
        ratio = self.proj_material.rho / self.target_material.rho
        a_p_eff = a_p * ratio
        lo = min(float(a_t.min()), float(a_p_eff.min()))
        hi = max(float(a_t.max()), float(a_p_eff.max()))
        t = self._table
        if t is None or lo < t["a"][0] or hi > t["a"][-1] or t.get("rhos") != (rho_tm, rho_pm):
            n = max(int(np.ceil(np.log10(4.0 * hi / lo) * self.table_ppd)) + 1, 4)
            at = np.geomspace(lo / 2.0, hi * 2.0, n)
            ap = at / ratio
            mt = 4.0 / 3.0 * np.pi * rho_tm * at ** 3
            mp = 4.0 / 3.0 * np.pi * rho_pm * ap ** 3
            K, v = self._pair_fields_cross(at, mt, ap, mp)
            t = self._table = {"a": at, "lK": np.log(np.maximum(K, 1e-300)), "v": v, "rhos": (rho_tm, rho_pm)}
        la = np.log(t["a"])
        fx = np.clip((np.log(a_t) - la[0]) / (la[1] - la[0]), 0.0, la.size - 1 - 1e-9)
        fy = np.clip((np.log(a_p_eff) - la[0]) / (la[1] - la[0]), 0.0, la.size - 1 - 1e-9)
        x, y = fx[:, None] + 0.0 * fy[None, :], fy[None, :] + 0.0 * fx[:, None]
        i, j = x.astype(int), y.astype(int)
        p, q = x - i, y - j
        low = p >= q

        def tri(T):
            T00, T11 = T[..., i, j], T[..., i + 1, j + 1]
            T10, T01 = T[..., i + 1, j], T[..., i, j + 1]
            return np.where(low, T00 + p * (T10 - T00) + q * (T11 - T10),
                            T00 + q * (T01 - T00) + p * (T11 - T01))

        K_out = np.exp(tri(t["lK"]))
        K_out = np.where(K_out < 1e-299, 0.0, K_out)
        return K_out, tri(t["v"])

    def cross_terms(self, grid_t, N_t, M_t, grid_p, N_p, M_p, method_t=None, method_p=None):
        """Target-only ``(F, L, H)`` on ``grid_t`` due to projectile population ``(grid_p, N_p, M_p)``."""
        from .closures import resolve
        from .collisions import _finish, bin_nodes

        mt_res = resolve(method_t)
        mp_res = resolve(method_p)
        if mt_res.kernel_average > 1 or mp_res.kernel_average > 1:
            raise ValueError("cross_shattering does not yet support kernel_average > 1")
        m_t, w_t, wid_t = bin_nodes(grid_t, N_t, M_t, widths=True, method=mt_res)
        m_p, w_p = bin_nodes(grid_p, N_p, M_p, widths=False, method=mp_res)
        mf_t, mf_p = m_t.reshape(-1), m_p.reshape(-1)
        a_t, a_p = grid_t.radius(mf_t), grid_p.radius(mf_p)
        K_shat, v_imp = self._fields(a_t, mf_t, a_p, mf_p, grid_t.rho, grid_p.rho)
        nb = grid_t.n_bins
        F = np.zeros((nb + 2, nb + 2))
        L = np.zeros(nb)
        H = np.zeros((nb + 1, nb))
        D = np.zeros((nb + 1, nb))
        if not np.any(K_shat > 0.0):
            return F, L, H
        K_ch = K_shat / self.n_speed
        m_edges = np.asarray(grid_t.m_edges, float)
        a_edges = np.asarray(grid_t.a_edges, float)
        rho_t = float(grid_t.rho)
        alpha = float(self.alpha_f)
        mfac = 4.0 / 3.0 * math.pi * rho_t
        eM, eN = 4.0 - alpha, 1.0 - alpha
        GM, GN = a_edges ** eM, a_edges ** eN
        keep_small = self.collector == "smallest"
        geo_m = np.array([math.log(m_edges[0]), 1.0 / math.log(m_edges[1] / m_edges[0])])
        geo_a = np.array([math.log(a_edges[0]), 1.0 / math.log(a_edges[1] / a_edges[0])])
        P_t, P_p = mf_t.size, mf_p.size
        mb = self.molecular_bins
        mb_p = self.proj_molecular_bins
        for c_idx in range(self.n_speed):
            vc = v_imp[c_idx]
            R_mat = shock_impedance_ratio(self.target_material, self.proj_material, vc) if self.law == "JTH96" else 1.0
            mej = ejected_mass(self.target_material, mf_t[:, None], mf_p[None, :], vc, self.law, self.f_M, R=R_mat)
            f_ej = np.clip(mej / mf_t[:, None], 0.0, 1.0)
            a_hi = (0.0204 * f_ej) ** (1.0 / 3.0) * a_t[:, None]
            m_rem = mf_t[:, None] - mej
            _cross_accumulate(
                P_t, P_p, mb, mb_p, m_t, w_t, wid_t, w_p, K_ch, m_rem, mej, a_hi, self.a_frag_min,
                m_edges, a_edges, GM, GN, eM, eN, mfac, keep_small, geo_m, geo_a, F, L, H, D,
            )
        _finish(F, H, D, GM, GN, eM, eN, mfac)
        return F, L, H


@njit(cache=True)
def _cross_accumulate(P_t, P_p, mb, mb_p, m_t, w_t, wid_t, w_p, K, m_rem, m_frag, a_hi, a_lo,
                      m_edges, a_edges, GM, GN, eM, eN, mfac, keep_small, geo_m, geo_a, F, L, H, D):
    """Target-only accumulation over full P_t x P_p rectangle (fp=1, fq=0, j=i, L_t only)."""
    for p in range(P_t):
        i, ia = p // 2, p % 2
        if i < mb:
            continue
        wp = w_t[i, ia]
        if wp <= 0.0:
            continue
        mp = m_t[i, ia]
        lop = _node_lo(m_edges, wid_t, i, ia)
        for q in range(P_p):
            j, jb = q // 2, q % 2
            if j < mb_p:
                continue
            wq = w_p[j, jb]
            if wq <= 0.0:
                continue
            r = K[p, q] * wp * wq
            if r <= 0.0:
                continue
            L[i] += r
            mr = m_rem[p, q]
            if mr > 0.0:
                s_own = min(mr / mp, 1.0)
                hw = _bounded_hw(0.5 * wid_t[i, ia] * s_own, mr, lop * s_own, (lop + wid_t[i, ia]) * s_own)
                _deposit_segment(F, H, i, i, 1.0, 0.0, r, mr, hw, m_edges, keep_small, geo_m)
            mf = m_frag[p, q]
            if mf > 0.0:
                _fragments(F, H, D, i, i, 1.0, 0.0, r, mf, a_lo, a_hi[p, q],
                           m_edges, a_edges, GM, GN, eM, eN, mfac, keep_small, geo_a)
