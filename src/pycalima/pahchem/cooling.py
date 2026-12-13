"""Infrared cooling of a vibrationally hot PAH.

For a harmonic molecule at total vibrational energy E, the rate of emitting a
photon in mode i (fundamental A_i, the v -> v-1 rate being v A_i) is exactly

    k_i(E) = A_i sum_{v>=1} rho(E - v h nu_i) / rho(E),

because the probability that mode i holds v quanta is rho_{-i}(E - v h nu_i)/rho(E)
and sum_v v rho_{-i}(E - v h nu) = sum_{v>=1} rho(E - v h nu). Each emission
lowers E by h nu_i: this is the discrete IR cascade.

The thermal approximation (Andrews et al. 2016, eq. 3; the legacy
``pah_mol_data.compute_thermal_ir_rate``) is
k_IR(E) = 4 pi sum_i sigma_IR,i B(nu_i, T(E)) / E, with T(E) from the heat
capacity (Bakes+01). By Kirchhoff, 4 pi sigma_int B = A h nu n(T), so per mode
the photon rate is A_i n_i(T), ``thermal_mode_rates``: the large-molecule limit
of the expression above. At T = T_can(E) it gives 1.06 of the exact IR power at
0.5 eV, falling to 1.01 at 10 eV, but the C-H stretch +23 % at 2 eV (C24H12);
Draine & Li (2001) note that it overestimates the 3.3 um band.

Energies and frequencies are in cm^-1, on a ``dos.beyer_swinehart`` grid.
"""

from __future__ import annotations

import numpy as np

from pycalima.pahchem import dos

try:  # optional accelerator (the ``accel`` extra); the NumPy path gives the same numbers
    from numba import njit, prange
    HAVE_NUMBA = True
except ModuleNotFoundError:  # pragma: no cover - exercised only without numba
    HAVE_NUMBA = False

if HAVE_NUMBA:
    @njit(parallel=True, cache=True)
    def _mode_rates_numba(counts, freq_bins, einstein_a, half, pick, rho_w):
        """``mode_emission_rates``'s loop, one mode per thread: the same recurrence and running sums."""
        n = counts.size
        out = np.zeros((freq_bins.size, pick.size))
        for m in prange(freq_bins.size):
            f = freq_bins[m]
            S = np.zeros(n)
            for i in range(f, n):
                S[i] = counts[i - f] + S[i - f]
            total = np.zeros(n + 1)
            for i in range(n):
                total[i + 1] = total[i] + S[i]
            for k in range(pick.size):
                i = pick[k]
                lo = min(max(i - half, 0), n)
                hi = min(max(i + half + 1, 0), n)
                if rho_w[k] > 0:
                    out[m, k] = einstein_a[m] * (total[hi] - total[lo]) / rho_w[k]
        return out

    @njit(parallel=True, cache=True)
    def _mode_rates_numba_tilted(counts, freq_bins, einstein_a, half, pick, rho_w, beta_grain):
        """``_mode_rates_numba`` on tilted counts (``dos.beyer_swinehart`` with beta): S[i] = (c[i - f] + S[i - f]) q^f
        and the window sums weighted by exp(beta_grain d) (``dos.tilted_window_sum``)."""
        n = counts.size
        out = np.zeros((freq_bins.size, pick.size))
        w = np.exp(beta_grain * np.arange(-half, half + 1))
        for m in prange(freq_bins.size):
            f = freq_bins[m]
            qf = np.exp(-beta_grain * f)
            S = np.zeros(n)
            for i in range(f, n):
                S[i] = (counts[i - f] + S[i - f]) * qf
            for k in range(pick.size):
                i = pick[k]
                acc = 0.0
                for d in range(-half, half + 1):
                    if 0 <= i + d < n:
                        acc += S[i + d] * w[d + half]
                if rho_w[k] > 0:
                    out[m, k] = einstein_a[m] * acc / rho_w[k]
        return out


def mode_emission_rates(energy_cm, counts, freqs_cm, einstein_a, window_cm=100.0, at_cm=None, beta=0.0):
    """Microcanonical photon-emission rate of each mode, k_i(E) [s^-1].

    Both sums are averaged over ``window_cm``, as for rho in ``dos``. With
    ``at_cm``, rates are returned only at those energies (nearest grid point),
    which keeps memory at n_modes x len(at_cm) for a fine grid. ``beta``: the
    counts' tilt (``dos.beyer_swinehart``), which cancels in the ratio.

    The window smears the threshold: k > 0 within w/2 below nu (k/A 0.33 at
    nu - 40 cm^-1 for w = 100), where a photon of nu cannot be emitted;
    ``energy_me.CascadeModel`` zeroes those rates.

    Returns
    -------
    ndarray, shape (n_modes, n_grid) or (n_modes, len(at_cm))
    """
    grain = energy_cm[1] - energy_cm[0]
    half = max(int(round(0.5 * window_cm / grain)), 1)
    n = counts.size
    pick = (np.arange(n) if at_cm is None
            else np.clip(np.rint(np.asarray(at_cm) / grain).astype(int), 0, n - 1))
    bg = beta * grain
    rho_w = dos.tilted_window_sum(counts, half, bg)[pick]
    if HAVE_NUMBA:
        bins = np.array([max(int(round(nu / grain)), 1) for nu in freqs_cm], dtype=np.int64)
        args = (np.ascontiguousarray(counts, dtype=float), bins, np.ascontiguousarray(einstein_a, dtype=float), half,
                np.ascontiguousarray(pick, dtype=np.int64), np.ascontiguousarray(rho_w, dtype=float))
        return _mode_rates_numba_tilted(*args, bg) if bg else _mode_rates_numba(*args)
    out = np.zeros((len(freqs_cm), pick.size))
    for m, (nu, A) in enumerate(zip(freqs_cm, einstein_a)):
        f = max(int(round(nu / grain)), 1)
        qf = np.exp(-bg * f)
        # S(E) = sum_{v>=1} c(E - v nu) obeys S(E) = c(E - nu) + S(E - nu) (each step times q^f when tilted)
        S = np.zeros(n)
        for start in range(f, n, f):
            stop = min(start + f, n)
            S[start:stop] = counts[start - f:stop - f] + S[start - f:stop - f]
            if bg:
                S[start:stop] *= qf
        with np.errstate(divide="ignore", invalid="ignore"):
            out[m] = np.where(rho_w > 0, A * dos.tilted_window_sum(S, half, bg)[pick] / rho_w, 0.0)
    return out


#: 8 pi^2 e^2 / (m_e c) [cm^2 s^-1]: A_n0 = this x nu_n^2 [cm^-2] x f_0n x g_0 / g_n
RF_A_PER_F = 8.0 * np.pi**2 * 4.80320471e-10**2 / (9.1093837e-28 * 2.99792458e10)


def recurrent_fluorescence_rates(energy_cm, counts, levels_cm, oscillator_strengths, window_cm=100.0, at_cm=None,
                                 beta=0.0):
    """Recurrent-fluorescence rate of each electronic level, k_n(E) [s^-1].

    A molecule at vibrational energy E (in the ground electronic state's
    reckoning) is thermally in level n, E_n above, with probability
    (g_n/g_0) rho(E - E_n)/rho(E), taking the excited state's vibrational
    density as the ground state's (as Leger+88, Martin+13, Bernard+23). The
    level emits at A_n0 = RF_A_PER_F nu_n^2 f_0n g_0/g_n, so the degeneracies
    cancel:

        k_n(E) = RF_A_PER_F nu_n^2 f_0n rho(E - E_n) / rho(E),

    with f_0n the absorption oscillator strength. Each emission lowers E by
    E_n. Densities are averaged over ``window_cm`` as in
    ``mode_emission_rates``; ``beta`` is the counts' tilt, as there.
    """
    grain = energy_cm[1] - energy_cm[0]
    half = max(int(round(0.5 * window_cm / grain)), 1)
    n = counts.size
    pick = (np.arange(n) if at_cm is None
            else np.clip(np.rint(np.asarray(at_cm) / grain).astype(int), 0, n - 1))
    rho_w = dos.tilted_window_sum(counts, half, beta * grain)
    out = np.zeros((len(levels_cm), pick.size))
    for m, (e_n, f) in enumerate(zip(levels_cm, oscillator_strengths)):
        s = max(int(round(e_n / grain)), 1)
        if s >= n:                                                       # the level lies above the grid: no RF here
            continue
        shifted = np.zeros(n)
        shifted[s:] = rho_w[:n - s] * np.exp(-beta * grain * s)        # tilted rho(E - E_n), back on E's tilt
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(rho_w > 0, shifted / rho_w, 0.0)
        out[m] = RF_A_PER_F * e_n**2 * f * ratio[pick]
    return out


def thermal_mode_rates(freqs_cm, einstein_a, temperature_k):
    """Thermal approximation k_i = A_i / (exp(h nu_i / kT) - 1) [s^-1]."""
    x = np.asarray(freqs_cm, dtype=float) / (dos.KB_CM * temperature_k)
    return np.asarray(einstein_a) / np.expm1(np.minimum(x, 700.0))


def cooling_rate(freqs_cm, mode_rates):
    """Radiated power dE/dt = sum_i h nu_i k_i [cm^-1 s^-1]."""
    return np.asarray(freqs_cm) @ np.asarray(mode_rates)
