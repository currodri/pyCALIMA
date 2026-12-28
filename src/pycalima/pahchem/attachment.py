"""Statistical electron sticking on a neutral PAH: e- + PAH -> PAH-.

A captured electron leaves the anion vibrationally hot, at internal energy
E = EA + E_n + eps above the anion ground state (E_n the neutral's vibrational
energy, eps the electron's kinetic energy). The anion then either re-emits
the electron (autodetachment) or radiates IR photons until E < EA, where it is
bound. The sticking coefficient is the probability of the second outcome,
averaged over the capture flux.

- **Autodetachment** by detailed balance with the capture cross section
  sigma_c (Weisskopf/Klots; the thermionic-emission form):

      k_d(E) = (2 m_e g_n / (g_a pi^2 hbar^3)) int sigma_c(eps) eps rho_n(E - EA - eps) deps / rho_a(E)

  g_n and g_a are the electronic degeneracies of the neutral and the anion,
  and the 2 is the electron spin.
- **Capture.** The default sigma_c is the one behind
  ``chemistry.electron_capture`` for Z = 0: 0.82 pi a^2 [1 + sqrt(2 e^2 / (a eps))],
  a = 0.9 sqrt(N_C) A, whose flux average is the DS87 J~ = 1 + sqrt(pi / 2 tau).
  The sticking coefficient therefore multiplies that capture rate consistently.
  The 0.82 is Verstraete+90's attractive limit (the geometric disc's is 0.5):
  pahchem's one convention on every charge, which f and its anchors are stated
  in. Since k_d scales with f sigma_c and s_e is a ratio over the flux shape,
  the attachment rate depends on f x 0.82 only.
- **Capture fraction** f (``capture_fraction``): the share of those classical
  captures that form the anion (the rest scatter). sigma_c -> f sigma_c, so by
  detailed balance k_d -> f k_d too; the attachment coefficient is then
  f x capture x s_e(f). The anchors, in this convention: anthracene, ~0.002
  (Canosa+94, Moustefaoui+98: flow tubes, collisionally saturated); coronene,
  f s_e ~0.005 within x10 (Denifl+05's parent-anion cross section near 0 eV;
  the population's size logistic gives 1.2e-3 at 300 K); Carelli+13's
  coronene ~0.003 is an upper bound from theory, disputed by Flower & Pineau des
  Forets 2026; C60, 0.72 and 0.47 at 400 and 625 K (Viggiano+10 Table I), x3 on
  the absolute scale, and >= 1 with the cage radius 3.54 A. Nothing is measured
  for N_C 24-60 (Tielens 2021, Sect. 8.7.2). 1 is the classical limit.
- **Stabilisation.** Harmonic IR down-jumps (``cooling.mode_emission_rates``)
  of the anion modes. P_stab(E) = 1 below EA, and above it::

      P_stab(E) = sum_i k_i(E) P_stab(E - h nu_i) / (sum_i k_i(E) + k_d(E)),

  exact for a cascade of down-jumps alone (no photon absorbed in between).

Energies are in cm^-1 on a Beyer-Swinehart grid, as in ``dos``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gamma, gammaincc

from pycalima.pahchem import cooling, dos

try:  # optional accelerator (the ``accel`` extra); the NumPy path gives the same numbers
    from numba import njit
    HAVE_NUMBA = True
except ModuleNotFoundError:  # pragma: no cover - exercised only without numba
    HAVE_NUMBA = False

ME_G = 9.1093837e-28
HBAR_CGS = 1.054571817e-27
E2_CGS = 4.80320471e-10 ** 2          # e^2 [erg cm]
ERG_PER_CM = 1.98644586e-16           # h c [erg cm]


def capture_cross_section(eps_cm, radius_cm, disc_factor=0.82):
    """sigma_c(eps) [cm^2] of a neutral conducting disc, eps in cm^-1."""
    eps = np.asarray(eps_cm, dtype=float) * ERG_PER_CM
    return disc_factor * np.pi * radius_cm**2 * (1.0 + np.sqrt(2.0 * E2_CGS / (radius_cm * eps)))


def grid_excess_cm(temperature_k, base_cm=8000.0, top_cm=128000.0):
    """``e_excess_cm`` for sticking at ``temperature_k``: 15 kT (the capture flux beyond it is < 1e-5), from
    ``base_cm`` doubling (a few grids per molecule), at most ``top_cm`` (~16 eV, above which the flux is kept
    in the normalisation with the top bin's P_stab)."""
    e = base_cm
    while e < 15.0 * dos.KB_CM * temperature_k and e < top_cm:
        e *= 2.0
    return e


def capture_flux_tail(x_cm, kt_cm, radius_cm, disc_factor=0.82):
    """int_x^inf sigma_c(eps) eps exp(-eps/kT) deps [cm^2 cm^-2]: the capture flux above x (incomplete gammas)."""
    b = 2.0 * E2_CGS / (radius_cm * ERG_PER_CM)                                  # sigma_c ~ 1 + sqrt(b / eps)
    u = x_cm / kt_cm
    return disc_factor * np.pi * radius_cm**2 * (kt_cm**2 * gammaincc(2.0, u)
                                                 + np.sqrt(b) * kt_cm**1.5 * gamma(1.5) * gammaincc(1.5, u))


def _stabilisation_numpy(k_modes, k_tot, steps, i_ea):
    n = k_modes.shape[1]
    P = np.ones(n)
    for i in range(i_ea + 1, n):
        # a window with no anion states carries its neighbour's value (sparse mode sets only)
        P[i] = (k_modes[:, i] @ P[np.maximum(i - steps, 0)]) / k_tot[i] if k_tot[i] > 0 else P[i - 1]
    return P


if HAVE_NUMBA:
    @njit(cache=True)
    def _stabilisation(k_modes, k_tot, steps, i_ea):
        n = k_modes.shape[1]
        P = np.ones(n)
        for i in range(i_ea + 1, n):
            if k_tot[i] > 0:
                s = 0.0
                for m in range(steps.size):
                    s += k_modes[m, i] * P[max(i - steps[m], 0)]
                P[i] = s / k_tot[i]
            else:
                P[i] = P[i - 1]
        return P
else:  # pragma: no cover
    _stabilisation = _stabilisation_numpy


def _cascade_yield_numpy(k_modes, k_tot, steps, i_ea, source):
    """X(E) = [source(E) + sum_i k_i(E) X(E - h nu_i)] / k_tot(E) above EA, X = 0 at and below it."""
    n = k_modes.shape[1]
    X = np.zeros(n)
    for i in range(i_ea + 1, n):
        X[i] = (source[i] + k_modes[:, i] @ X[np.maximum(i - steps, 0)]) / k_tot[i] if k_tot[i] > 0 else X[i - 1]
    return X


if HAVE_NUMBA:
    @njit(cache=True)
    def _cascade_yield(k_modes, k_tot, steps, i_ea, source):
        n = k_modes.shape[1]
        X = np.zeros(n)
        for i in range(i_ea + 1, n):
            if k_tot[i] > 0:
                s = source[i]
                for m in range(steps.size):
                    s += k_modes[m, i] * X[max(i - steps[m], 0)]
                X[i] = s / k_tot[i]
            else:
                X[i] = X[i - 1]
        return X
else:  # pragma: no cover
    _cascade_yield = _cascade_yield_numpy


class Attachment:
    """Electron sticking on one neutral PAH, from its and its anion's modes.

    Parameters
    ----------
    neutral, anion : PAHSpecies
        The anion must carry Einstein A coefficients.
    ea_ev : float
        Adiabatic electron affinity [eV].
    radius_cm : float
        Radius in ``capture_cross_section`` (``chemistry.disc_radius_cm``).
    e_excess_cm : float
        How far above EA the grid extends.
    g_neutral, g_anion : int
        Electronic degeneracies (closed-shell neutral 1, doublet anion 2).
    capture_fraction : float
        f in (0, 1]: the share of classical captures that form the anion; scales sigma_c and so k_d.
    """

    def __init__(self, neutral, anion, ea_ev, radius_cm, e_excess_cm=15000.0, grain_cm=2.0,
                 g_neutral=1, g_anion=2, window_cm=20.0, capture_fraction=1.0, anion_einstein_a=None):
        if not 0.0 < capture_fraction <= 1.0:
            raise ValueError(f"capture_fraction must be in (0, 1], not {capture_fraction}")
        self.capture_fraction = float(capture_fraction)
        self.ea_cm = ea_ev * dos.CM_PER_EV
        self.grain = float(grain_cm)
        self.radius_cm = radius_cm
        e_top = self.ea_cm + e_excess_cm
        self.energy_cm, counts_a = dos.beyer_swinehart(anion.freqs_cm, e_top, grain_cm)
        _, counts_n = dos.beyer_swinehart(neutral.freqs_cm, e_excess_cm, grain_cm)
        self._counts_n = counts_n
        self.i_ea = int(round(self.ea_cm / grain_cm))
        n = self.energy_cm.size
        # int sigma_c eps rho_n(x - eps) deps on the excess grid x = j grain (rho deps = counts)
        eps = np.arange(1, counts_n.size) * grain_cm
        g = capture_cross_section(eps, radius_cm) * eps * ERG_PER_CM            # [erg cm^2]
        conv = np.zeros(counts_n.size)
        conv[1:] = np.convolve(g, counts_n)[:counts_n.size - 1]                  # x = eps + E_n
        pre = self.capture_fraction * 2.0 * ME_G * g_neutral / (g_anion * np.pi**2 * HBAR_CGS**3)
        # numerator and rho_a averaged over the same window, as the IR rates are (cooling)
        half = max(int(round(0.5 * window_cm / grain_cm)), 1)
        # the neutral's grid is rounded on its own, so it can be one bin shorter than the anion's range above EA
        m = min(n - self.i_ea - 1, conv.size - 1)
        num = np.zeros(n)
        num[self.i_ea + 1:self.i_ea + 1 + m] = conv[1:m + 1]
        num_w = dos.tilted_window_sum(num, half)
        rho_a_erg = dos.tilted_window_sum(counts_a, half) / (grain_cm * ERG_PER_CM)   # [erg^-1] x window bins
        self.k_detach = np.zeros(n)
        hi = slice(self.i_ea + 1, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.k_detach[hi] = np.where(rho_a_erg[hi] > 0, pre * num_w[hi] / rho_a_erg[hi], 0.0)
        a_anion = anion.einstein_a if anion_einstein_a is None else anion_einstein_a   # the callers' scaled A
        k_modes = cooling.mode_emission_rates(self.energy_cm, counts_a, anion.freqs_cm, a_anion, window_cm=window_cm)
        self.k_ir = k_modes.sum(axis=0)
        steps = np.maximum(np.rint(np.asarray(anion.freqs_cm) / grain_cm).astype(np.int64), 1)
        self.p_stab = _stabilisation(np.ascontiguousarray(k_modes), self.k_ir + self.k_detach, steps, self.i_ea)
        # mean kinetic energy of an electron autodetached at E: the same integral weighted by eps (detailed
        # balance, sigma_c(eps) eps rho_n(E - EA - eps)), over the same window
        conv_e = np.zeros(counts_n.size)
        conv_e[1:] = np.convolve(g * eps, counts_n)[:counts_n.size - 1]
        num_e = np.zeros(n)
        num_e[self.i_ea + 1:self.i_ea + 1 + m] = conv_e[1:m + 1]
        num_e_w = dos.tilted_window_sum(num_e, half)
        self.eps_detach = np.zeros(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.eps_detach[hi] = np.where(num_w[hi] > 0, num_e_w[hi] / num_w[hi], 0.0)
        # expected electron energy carried off by delayed detachment over the cascade from E [cm^-1]
        self.w_detach = _cascade_yield(np.ascontiguousarray(k_modes), self.k_ir + self.k_detach, steps, self.i_ea,
                                       self.k_detach * self.eps_detach)

    def delayed_detachment(self, energy_cm):
        """(P_det, mean electron energy [cm^-1]) of an anion with internal energy ``energy_cm`` (from its ground state).

        P_det = 1 - P_stab: the anion autodetaches before IR emission takes it below EA. The electron energy is
        the detailed-balance autodetachment spectrum averaged over where along the cascade it leaves. These
        are the thermionic electrons of internally converted UV absorptions (thermionic emission after internal
        conversion, the mechanism: Bull, West & Verlet 2015, PCCP 17, 32464, tetracenyl C18H11-, from the abstract;
        Iida+21 for pentacene-); direct detachment is separate. Energies above the grid raise.

        Both are held to energy conservation, which the grid alone does not keep within a few grains of the EA (it
        rounds the EA to a grain, the window averages in the next bins, and P_det and its energy are interpolated
        apart): P_det = 0 at and below the EA, and the electron takes at most E - EA. These bounds change the result
        only there (by up to ~1.5 grains in the energy), where the excess is shorter than the neutral's lowest mode
        and the electron takes all of it.
        """
        e = np.asarray(energy_cm, dtype=float)
        if (e > self.energy_cm[-1]).any():
            raise ValueError("energy above the attachment grid; raise e_excess_cm")
        excess = e - self.ea_cm
        p = np.where(excess > 0.0, 1.0 - np.interp(e, self.energy_cm, self.p_stab), 0.0)
        w = np.interp(e, self.energy_cm, self.w_detach)
        eps = np.divide(w, p, out=np.zeros_like(p), where=p > 1e-300)
        return p, np.minimum(eps, np.maximum(excess, 0.0))

    def sticking(self, temperature_k, neutral_energy_cm=None, neutral_weights=None, t_vib_k=None):
        """s_e = <P_stab(EA + E_n + eps)> over the capture flux and the neutral's E_n (per anion formed: the
        attachment coefficient is ``capture_fraction`` x capture x s_e).

        The electrons are Maxwellian at ``temperature_k``, weighted by
        sigma_c(eps) eps exp(-eps/kT). The neutral's vibrational energy is
        canonical at ``t_vib_k`` (default ``temperature_k``, as in a thermal
        laboratory cell) or the distribution ``neutral_weights`` on
        ``neutral_energy_cm`` (e.g. an ``energy_me.SteadyState`` P(E)).

        Weight that lands above the grid is given the P_stab of the top bin, an
        upper bound (P_stab falls with E). From the neutral (the hot tail of an
        irradiated P(E)) more than 1e-3 of it raises. The electrons' Maxwellian
        tail above the grid (``capture_flux_tail``) is kept in the flux
        normalisation, so a hot gas lowers s_e; its P_stab bound is exact where
        P_stab ~ 0 at the top (small PAHs) or ~1 (large ones), loose in between.
        """
        if not temperature_k > 0:
            raise ValueError(f"temperature_k must be positive, not {temperature_k}")
        kt = dos.KB_CM * temperature_k
        n_excess = self.energy_cm.size - self.i_ea
        x = np.arange(n_excess) * self.grain
        eps = x[1:]
        w_e = np.zeros(n_excess)
        w_e[1:] = capture_cross_section(eps, self.radius_cm) * eps * np.exp(-eps / kt)
        w_n = np.zeros(n_excess)
        if neutral_weights is None:
            c = self._counts_n[:n_excess]
            w_n[:c.size] = c * np.exp(-x[:c.size] / (dos.KB_CM * (t_vib_k or temperature_k)))
            if w_n[c.size - 1] > 1e-8 * w_n.max():
                raise ValueError("canonical neutral distribution is cut by the grid; raise e_excess_cm")
            total = w_n.sum()
        else:
            p = np.asarray(neutral_weights, dtype=float)
            idx = np.rint(np.asarray(neutral_energy_cm) / self.grain).astype(int)
            ok = idx < n_excess
            np.add.at(w_n, idx[ok], p[ok])
            total = p.sum()
        nz = np.flatnonzero(w_n)
        if nz.size <= 16:                         # a few neutral energies (the ground state): shift and add, O(n) not O(n^2)
            w = np.zeros(n_excess)
            for k in nz:
                w[k:] += w_n[k] * w_e[:n_excess - k]
        else:
            w = np.convolve(w_n, w_e)[:n_excess]
        overflow = total * w_e.sum() - w.sum()
        if overflow > 1e-3 * total * w_e.sum():
            raise ValueError("thermal weights extend above the grid; raise e_excess_cm")
        # electrons above the grid, in the grid's units (a sum over bins of width grain)
        overflow += total * capture_flux_tail((n_excess - 0.5) * self.grain, kt, self.radius_cm) / self.grain
        return float((w @ self.p_stab[self.i_ea:] + overflow * self.p_stab[-1]) / (w.sum() + overflow))
