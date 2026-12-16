"""Grain-grain collisions of one population: coagulation, cratering and
shattering as two-moment pair transfers, MPRK22 in time.

Each bin's profile (the closure of the ``method``, ``closures``) is
represented by two nodes, by default the lower and upper halves of its
number split at the median, each carrying N/2 at the mean mass of its half,
or the 2-point Gauss rule in radius; the two nodes reproduce the bin's N
and M exactly (``bin_nodes``). With ``method.kernel_average`` = n > 1 the
rates and products of each node pair are averaged over n x n sub-slices of
the two nodes. A collision model gives, for every node pair
(p, q) and every outcome channel c (a ``Channel``), a rate coefficient
K_c(p, q) [cm^3 s^-1] and the products of one collision, for each of the
two grains:

* a remnant of mass m_rem (the merged grain for coagulation, the cratered
  target for shattering; 0 if none), deposited as one grain spread
  uniformly in mass over the width of its parent nodes' intervals (mean
  m_rem exactly). A point deposit would switch bins discontinuously as a
  node's mass crosses an edge: small cratering losses then pile grains at
  the lower edges and the step control chatters;
* fragments of total mass m_frag with dN/da ~ a^-alpha_f on
  [a_lo, a_hi], integrated exactly over the bins (number and mass).

Channels must be symmetric in the pair (the target is whichever grain is
larger), so only one ordering of each pair is evaluated.

Pairs collide at r = K w_p w_q / 2 (ordered pairs, so each collision is
counted once), removing one grain from each node. Products are attributed
to the two donors in proportion to their masses. Fragment spectra that
cover whole bins are deposited with difference arrays (their in-bin
integrals are the same for every pair up to a factor), so a pair costs O(1)
plus its two partial end bins (the self-similar O(N^2) idea of Rafikov,
Silsbee & Booth 2020).

Fragments below the grid go to the ``collector``: ``"smallest"`` keeps
them as grains at the smallest edge (Hirashita & Yan 2009), ``"remove"``
takes their mass out of the population (Hirashita & Kobayashi 2013; it is
returned as ``sink_M`` for the caller to put back in the gas, or not).
Products above the grid go to the overflow.

Mass moves between bins (plus overflow and sink) as a conservative
production-destruction system integrated with MPRK22 (Kopecz & Meister
2018): flows out of a bin are weighted by its new-to-old ratio, so mass is
conserved to round-off and stays positive for any step. Number losses are
Patankar-implicit in each bin (positive), number gains follow the delivered
mass. Grains that stay in their bin (sweep-up of small grains, cratering)
are left out of both, as mass staying in its bin is: they cancel in the ODE,
and kept in they dominate the gross rates (1e3-1e9 times the net rate) and
cut the scheme to first order. The first/second-order stage difference,
together with how far the number must be moved to keep each bin's mean mass
inside it, sizes the sub-steps.

The pair sums run in compiled code without the GIL on Python threads
(``run_rows``): ``default_threads()`` = the performance cores (or
``PYCALIMA_GSD_THREADS``), each marked user-interactive so that macOS keeps
them off the efficiency cores. numba's own threading layers are not used.

Collisions are within one population: different materials do not collide
with each other here.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from pycalima.gsd._jit import njit

from .pl2m import BinProfile, int_pow
from .remap import realisable

COLLECTORS = ("smallest", "remove")


def bin_nodes(grid, N, M, widths=False, method=None, rule=None):
    """Two nodes per bin: masses m[nb, 2] and weights w[nb, 2] reproducing N
    and M of every bin. Empty bins get zero weight. With ``widths``, also the
    nodes' mass intervals (``node_widths``) from the same profile.

    ``method`` (``closures.GSDMethod`` or a name; default
    ``closures.DEFAULT_METHOD``) gives the in-bin closure and, unless ``rule``
    is given, the node rule: 'median' (N/2 each at the mean masses of the
    number halves) or 'gauss' (the 2-point Gauss rule in radius)."""
    from .closures import nodes as _closure_nodes
    from .closures import resolve

    meth = resolve(method)
    rule = meth.nodes if rule is None else rule
    if meth.closure != "pl2m" or rule != "median":
        m, w, wid, _ = _closure_nodes(grid, N, M, meth, rule, 1)
        return (m, w, wid) if widths else (m, w)
    N = np.asarray(N, float)
    M = np.asarray(M, float)
    prof = BinProfile(grid, N, M)
    nb = grid.n_bins
    mL = grid.m_edges[:-1]
    m = np.tile(grid.m_centres[:, None], (1, 2)).astype(float)
    w = np.zeros((nb, 2))
    filled = N > 0
    w[filled] = 0.5 * N[filled, None]
    uR = prof.uR
    p = prof.lam + 1.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        u_med = np.where(np.abs(p) < 1e-12, np.sqrt(uR), (0.5 * (1.0 + uR ** p)) ** (1.0 / p))
    pl = filled & ~prof.delta
    lo = int_pow(prof.lam[pl] + 3.0, 1.0, u_med[pl]) / int_pow(prof.lam[pl], 1.0, u_med[pl])
    m[pl, 0] = mL[pl] * lo
    # the upper node takes the rest of the mass exactly
    m[pl, 1] = 2.0 * M[pl] / N[pl] - m[pl, 0]
    sp = filled & prof.delta
    m[sp, :] = (mL[sp] * prof.u_delta[sp] ** 3)[:, None]
    if widths:
        m_med = mL * u_med ** 3
        wid = np.stack([m_med - mL, grid.m_edges[1:] - m_med], axis=1)
        wid[~filled | prof.delta] = 0.0
        return m, w, wid
    return m, w


def node_widths(grid, N, M):
    """Mass widths of the two node intervals of every bin, [m_L, m_med] and
    [m_med, m_R] (0 for spikes and empty bins)."""
    prof = BinProfile(grid, np.asarray(N, float), np.asarray(M, float))
    mL, mR = grid.m_edges[:-1], grid.m_edges[1:]
    p = prof.lam + 1.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        u_med = np.where(np.abs(p) < 1e-12, np.sqrt(prof.uR),
                         (0.5 * (1.0 + prof.uR ** p)) ** (1.0 / p))
    m_med = mL * u_med ** 3
    wid = np.stack([m_med - mL, mR - m_med], axis=1)
    wid[(np.asarray(N) <= 0) | prof.delta] = 0.0
    return wid


@njit(cache=True, nogil=True)
def _bin_log(edges, lx, geo, x=-1.0):
    """_bin for ln x on a geometric grid: geo = (ln edges[0], 1 / ln ratio);
    O(1), corrected against the edges for round-off (pass x if known)."""
    nb = edges.size - 1
    k = int(math.floor((lx - geo[0]) * geo[1]))
    if k < 0:
        k = -1 if lx < geo[0] else 0
    if k > nb:
        k = nb
    if x < 0.0:
        x = math.exp(lx)
    while k > 0 and k <= nb and x < edges[k]:
        k -= 1
    while 0 <= k < nb and x >= edges[k + 1]:
        k += 1
    if k == 0 and x < edges[0]:
        k = -1
    return k


@njit(cache=True)
def _bin(edges, x):
    nb = edges.size - 1
    if x < edges[0]:
        return -1
    if x >= edges[nb]:
        return nb
    lo, hi = 0, nb
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if edges[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _node_lo(m_edges, wid, i, ia):
    """Lower mass edge of node ia's interval in bin i ([m_L, m_med] or [m_med, m_R])."""
    return m_edges[i] if ia == 0 else m_edges[i + 1] - wid[i, 1]


@njit(cache=True, nogil=True)
def _bounded_hw(hw, mr, lo, hi):
    """Half-width of a product's deposit, kept inside [lo, hi], the image of
    its parents' node intervals (in wide bins a node is far from the centre
    of its interval, and a symmetric segment would leak out of the bin)."""
    return max(0.0, min(hw, mr - lo, hi - mr))


@njit(cache=True, nogil=True)
def _deposit_segment(F, H, i, j, fp, fq, r, mr, hw, m_edges, keep_small, geo_m):
    """One grain per collision (rate r) with mass spread uniformly over
    [mr - hw, mr + hw]: number and mass split across the bins it overlaps
    (mean exactly mr), so the deposit is continuous in the node masses.
    Callers bound hw with ``_bounded_hw``."""
    nb = m_edges.size - 1
    lo = mr - hw
    hi = mr + hw
    k = _bin_log(m_edges, math.log(mr), geo_m, mr)
    if hw <= 0.0 or (0 <= k < nb and lo >= m_edges[k] and hi < m_edges[k + 1]):
        if k >= 0:
            F[k, i] += r * mr * fp
            F[k, j] += r * mr * fq
            H[k, i] += r * fp
            H[k, j] += r * fq
            return
        lo = mr                          # all below the grid
        hi = mr
    if lo < m_edges[0]:
        # the part below the grid goes to the collector, like fragments
        x2 = min(hi, m_edges[0])
        frac = 1.0 if hi <= lo else (x2 - lo) / (2.0 * hw)
        dm = r * frac * (0.5 * (lo + x2) if hi > lo else mr)
        k = 0 if keep_small else nb + 1
        F[k, i] += dm * fp
        F[k, j] += dm * fq
        if keep_small:
            # as grains at the smallest edge: mass kept, number follows
            H[0, i] += dm / m_edges[0] * fp
            H[0, j] += dm / m_edges[0] * fq
        if hi <= m_edges[0]:
            return
        lo = m_edges[0]
    k0 = _bin_log(m_edges, math.log(lo), geo_m, lo)
    k1 = _bin_log(m_edges, math.log(hi), geo_m, hi)
    for k in range(k0, k1 + 1):
        x1 = max(lo, m_edges[k])
        x2 = min(hi, m_edges[k + 1]) if k < nb else hi
        if x2 <= x1:
            continue
        dn = r * (x2 - x1) / (2.0 * hw)
        dm = dn * 0.5 * (x1 + x2)
        F[k, i] += dm * fp
        F[k, j] += dm * fq
        H[k, i] += dn * fp
        H[k, j] += dn * fq


@njit(cache=True, nogil=True)
def _fragments(F, H, D, i, j, fp, fq, r, mf, lo, hi, m_edges, a_edges, GM, GN, eM, eN,
               mfac, keep_small, geo_a, lo_pre=None):
    """Deposit r * mf of fragments with dN/da ~ a^-alpha on [lo, hi].
    ``lo_pre`` = (ln lo, lo^eM, lo^eN) if precomputed (a fixed lower edge)."""
    nb = m_edges.size - 1
    a0, aT = a_edges[0], a_edges[nb]
    if hi <= lo or hi <= a0:
        # no fragment reaches the grid: all of it to the collector
        dm = r * mf
        if keep_small:
            F[0, i] += dm * fp
            F[0, j] += dm * fq
            H[0, i] += dm / m_edges[0] * fp
            H[0, j] += dm / m_edges[0] * fq
        else:
            F[nb + 1, i] += dm * fp
            F[nb + 1, j] += dm * fq
        return
    if lo_pre is None:
        Llo = math.log(lo)
        PloM, PloN = math.exp(eM * Llo), math.exp(eN * Llo)
    else:
        Llo, PloM, PloN = lo_pre
    Lhi = math.log(hi)
    PhiM, PhiN = math.exp(eM * Lhi), math.exp(eN * Lhi)
    cM = r * mf * eM / (PhiM - PloM)      # mass = cM (y2^eM - y1^eM) / eM
    cN = cM / mfac
    # below the grid: collector
    if lo < a0:
        dm = cM * (GM[0] - PloM) / eM
        if keep_small:
            F[0, i] += dm * fp
            F[0, j] += dm * fq
            H[0, i] += dm / m_edges[0] * fp
            H[0, j] += dm / m_edges[0] * fq
        else:
            F[nb + 1, i] += dm * fp
            F[nb + 1, j] += dm * fq
    # above the grid: overflow
    if hi > aT:
        up = lo > aT
        dm = cM * (PhiM - (PloM if up else GM[nb])) / eM
        dn = cN * (PhiN - (PloN if up else GN[nb])) / eN
        F[nb, i] += dm * fp
        F[nb, j] += dm * fq
        H[nb, i] += dn * fp
        H[nb, j] += dn * fq
    if lo >= aT:
        return
    inside_lo = lo > a0
    inside_hi = hi < aT
    j0 = _bin_log(a_edges, Llo, geo_a, lo) if inside_lo else 0
    j1 = _bin_log(a_edges, Lhi, geo_a, hi) if inside_hi else nb - 1
    if j1 > nb - 1:
        j1 = nb - 1
    # partial end bins exactly, the bins between by difference array
    for jj in (j0, j1):
        l_in = inside_lo and lo > a_edges[jj]
        h_in = inside_hi and hi < a_edges[jj + 1]
        y1M = PloM if l_in else GM[jj]
        y2M = PhiM if h_in else GM[jj + 1]
        y1N = PloN if l_in else GN[jj]
        y2N = PhiN if h_in else GN[jj + 1]
        dm = cM * (y2M - y1M) / eM
        dn = cN * (y2N - y1N) / eN
        F[jj, i] += dm * fp
        F[jj, j] += dm * fq
        H[jj, i] += dn * fp
        H[jj, j] += dn * fq
        if j1 == j0:
            break
    if j1 - j0 >= 2:
        D[j0 + 1, i] += cM * fp
        D[j0 + 1, j] += cM * fq
        D[j1, i] -= cM * fp
        D[j1, j] -= cM * fq


@njit(cache=True, nogil=True)
def _finish(F, H, D, GM, GN, eM, eN, mfac):
    """Full-bin deposits from the difference array; zero the diagonal. Each donor's running sum stops at its last
    entry, where the exact sum returns to zero, and only positive sums deposit (the exact sum is never negative): the
    round-off residual of the sum would otherwise flow, with either sign, into every bin past the fragments' range."""
    nb = D.shape[1]
    for i in range(nb):
        jl = -1
        for jj in range(nb - 1, -1, -1):
            if D[jj, i] != 0.0:
                jl = jj
                break
        acc = 0.0
        for jj in range(jl):
            acc += D[jj, i]
            if acc > 0.0:
                F[jj, i] += acc * (GM[jj + 1] - GM[jj]) / eM
                H[jj, i] += acc / mfac * (GN[jj + 1] - GN[jj]) / eN
    for k in range(F.shape[0]):
        F[k, k] = 0.0                    # mass staying in its bin does not move


@njit(cache=True, nogil=True)
def _finish_blocks(F, H, D, a_edges, rho, alpha):
    mfac = 4.0 / 3.0 * math.pi * rho
    eM = 4.0 - alpha
    eN = 1.0 - alpha
    _finish(F, H, D, a_edges ** eM, a_edges ** eN, eM, eN, mfac)


def run_rows(rows, args, nb, a_edges, rho, alpha, n_threads, n_chunks=None):
    """Sum a nogil rows kernel ``rows(t, T, *args, F, L, H, D)`` (rows t,
    t + T, ... of the pair sum) over T = n_chunks interleaved chunks, on
    ``n_threads`` Python threads that each pull chunks from a shared counter
    into their own accumulators (fast cores take more; Apple chips mix
    performance and efficiency cores). Returns (F, L, H) after ``_finish``."""
    import threading

    nz = nb + 2
    T = n_chunks or 4 * n_threads
    lock = threading.Lock()
    nxt = [0]

    def work():
        _prefer_performance_cores()
        F = np.zeros((nz, nz))
        L = np.zeros(nb)
        H = np.zeros((nb + 1, nb))
        D = np.zeros((nb + 1, nb))
        while True:
            with lock:
                t = nxt[0]
                nxt[0] += 1
            if t >= T:
                return F, L, H, D
            rows(t, T, *args, F, L, H, D)

    _LAST_THREADS[0] = max(1, n_threads)
    if n_threads <= 1:
        F, L, H, D = work()
    else:
        parts = [f.result() for f in [_pool(n_threads).submit(work) for _ in range(n_threads)]]
        F, L, H, D = (sum(p_[k] for p_ in parts) for k in range(4))
    _finish_blocks(F, H, D, a_edges, rho, alpha)
    return F, L, H


def performance_cores():
    """Number of performance cores (Apple silicon: hw.perflevel0; else all
    CPUs)."""
    import os
    import sys

    if sys.platform == "darwin":
        try:
            import ctypes

            n = ctypes.c_int(0)
            size = ctypes.c_size_t(ctypes.sizeof(n))
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            if lib.sysctlbyname(b"hw.perflevel0.physicalcpu", ctypes.byref(n),
                                ctypes.byref(size), None, 0) == 0 and n.value > 0:
                return int(n.value)
        except Exception:  # pragma: no cover
            pass
    return os.cpu_count() or 1


_QOS_SET = set()


def _prefer_performance_cores():
    """Mark the calling thread user-interactive (macOS QoS), which the
    scheduler runs on performance cores; a no-op elsewhere."""
    import sys
    import threading

    tid = threading.get_ident()
    if sys.platform != "darwin" or tid in _QOS_SET:
        return
    try:
        import ctypes

        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        lib.pthread_set_qos_class_self_np(ctypes.c_uint(0x21), ctypes.c_int(0))
    except Exception:  # pragma: no cover
        pass
    _QOS_SET.add(tid)


_LAST_THREADS = [1]


def default_threads():
    """Threads for the pair sums: ``PYCALIMA_GSD_THREADS`` if set, else the
    performance cores (efficiency cores, ~3x slower, would set the pace)
    that are free: their number less the 1-minute load average not due to
    our own last pair sum. Oversubscribing a busy machine makes a pair sum
    slower than serial."""
    import os

    env = os.environ.get("PYCALIMA_GSD_THREADS")
    if env:
        return max(1, int(env))
    n_p = performance_cores()
    try:
        load = os.getloadavg()[0] - _LAST_THREADS[0]
    except OSError:  # pragma: no cover
        load = 0.0
    free = (os.cpu_count() or n_p) - max(load, 0.0)
    return int(max(1, min(n_p, math.floor(free))))


_POOL = None


def _pool(n):
    global _POOL
    if _POOL is None or _POOL._max_workers < n:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=n)
    return _POOL


PAIRS_PER_THREAD = 15_000   # channel x pair evaluations per thread that pay for it


def threads_for(work):
    """Threads for a pair sum of ``work`` channel x pair evaluations: one per
    PAIRS_PER_THREAD, at most ``default_threads()`` (measured on an M-series
    chip: shattering, 145k evaluations, 5.5x on 10 threads; coagulation, 45k,
    best on 3-4)."""
    return int(max(1, min(default_threads(), work // PAIRS_PER_THREAD)))


def _pair_terms(m, w, wid, K, rem, frag, a_hi, a_lo, m_edges, a_edges, rho, alpha,
                keep_small, threads=None):
    """Mass flows F[k, i] (donor bin i to node k; k = nb overflow, nb + 1
    sink), number losses L[i] and number gains H[k, i] per unit donor
    weight (k <= nb).

    K[c, p, q] is the rate coefficient of channel c; rem, frag, a_hi and
    a_lo have an extra leading axis of two product sets (s = 0: products of
    grain p, s = 1: of grain q; a merger puts everything in set 0). Channels
    must be symmetric under p <-> q with the sets swapped, so only q >= p is
    visited. Threads: ``threads_for(work)``."""
    P = K.shape[1]
    work = K.shape[0] * P * (P + 1) // 2
    if threads is None:
        threads = threads_for(work)
    nb = m.shape[0]
    mfac = 4.0 / 3.0 * math.pi * rho
    eM, eN = 4.0 - alpha, 1.0 - alpha
    GM, GN = a_edges ** eM, a_edges ** eN
    args = (P, m, w, wid, K, rem, frag, a_hi, a_lo, m_edges, a_edges, GM, GN, eM, eN, mfac,
            keep_small)
    return run_rows(_pair_rows, args, nb, a_edges, rho, alpha, threads)


@njit(cache=True, nogil=True)
def _pair_rows(t, T, P, m, w, wid, K, rem, frag, a_hi, a_lo, m_edges, a_edges, GM, GN,
               eM, eN, mfac, keep_small, F, L, H, D):
    """Rows p = t, t + T, ... of the pair sum into one thread's arrays."""
    geo_m = np.array([math.log(m_edges[0]), 1.0 / math.log(m_edges[1] / m_edges[0])])
    geo_a = np.array([math.log(a_edges[0]), 1.0 / math.log(a_edges[1] / a_edges[0])])
    for c in range(K.shape[0]):
        for p in range(t, P, T):
            i, ia = p // 2, p % 2
            wp = w[i, ia]
            if wp <= 0.0:
                continue
            mp = m[i, ia]
            for q in range(p, P):
                j, jb = q // 2, q % 2
                wq = w[j, jb]
                if wq <= 0.0:
                    continue
                # all collisions between nodes p and q (half that for p = q)
                r = (0.5 if q == p else 1.0) * K[c, p, q] * wp * wq
                if r <= 0.0:
                    continue
                mq = m[j, jb]
                fp = mp / (mp + mq)
                fq = 1.0 - fp
                L[i] += r
                L[j] += r
                for st in range(2):
                    mr = rem[st, c, p, q]
                    if mr > 0.0:
                        # spread like the parent node(s): a cratered remnant of
                        # p keeps p's width scaled by mr/mp, a merger both widths
                        lop, loq = _node_lo(m_edges, wid, i, ia), _node_lo(m_edges, wid, j, jb)
                        m_own, w_own, l_own, m_oth, w_oth, l_oth = (
                            (mp, wid[i, ia], lop, mq, wid[j, jb], loq) if st == 0
                            else (mq, wid[j, jb], loq, mp, wid[i, ia], lop))
                        s_own = min(mr / m_own, 1.0)
                        s_oth = max(0.0, min((mr - m_own) / m_oth, 1.0))
                        hw = _bounded_hw(0.5 * (w_own * s_own + w_oth * s_oth), mr,
                                         l_own * s_own + l_oth * s_oth,
                                         (l_own + w_own) * s_own + (l_oth + w_oth) * s_oth)
                        _deposit_segment(F, H, i, j, fp, fq, r, mr, hw, m_edges, keep_small,
                                         geo_m)
                    mf = frag[st, c, p, q]
                    if mf > 0.0:
                        _fragments(F, H, D, i, j, fp, fq, r, mf, a_lo[st, c, p, q],
                                   a_hi[st, c, p, q], m_edges, a_edges, GM, GN, eM, eN,
                                   mfac, keep_small, geo_a)


class CoagulationModel:
    """Perfect sticking: every collision merges the two grains. ``kernel``
    is K(m1, m2) [cm^3 s^-1], vectorised in grain masses."""

    alpha_f = 3.3
    collector = "smallest"

    def __init__(self, kernel):
        self.kernel = kernel

    def channels(self, a, m):
        K = np.asarray(self.kernel(m[:, None], m[None, :]), float)
        K = np.broadcast_to(K, (m.size, m.size))
        return [Channel(K, m[:, None] + m[None, :])]

    def stacked_channels(self, a, m):
        """Channel arrays for the kernel directly (one merger channel)."""
        P = m.size
        K = np.ascontiguousarray(np.broadcast_to(
            np.asarray(self.kernel(m[:, None], m[None, :]), float), (P, P)))[None]
        rem = np.zeros((2, 1, P, P))
        rem[0, 0] = m[:, None] + m[None, :]
        z = np.zeros((2, 1, P, P))
        o = np.ones((2, 1, P, P))
        return K, rem, z, o, o


class Channel:
    """One collision outcome for all node pairs (arrays [P, P]): rate
    coefficient K and the products of grain 1 (rows) and grain 2 (columns):
    remnant masses and fragment masses with their radius ranges. Unset
    products are empty; a merger puts the merged mass in ``rem1``."""

    def __init__(self, K, rem1=None, frag1=None, a_hi1=None, a_lo1=None,
                 rem2=None, frag2=None, a_hi2=None, a_lo2=None):
        z = np.zeros(np.shape(K))
        o = z + 1.0
        self.K = K
        self.sets = ((z if rem1 is None else rem1, z if frag1 is None else frag1,
                      o if a_hi1 is None else a_hi1, o if a_lo1 is None else a_lo1),
                     (z if rem2 is None else rem2, z if frag2 is None else frag2,
                      o if a_hi2 is None else a_hi2, o if a_lo2 is None else a_lo2))


def _terms(grid, N, M, model, method=None):
    from .closures import resolve

    meth = resolve(method)
    if meth.kernel_average > 1:
        return _kernel_averaged_terms(grid, N, M, model, meth)
    m, w, wid = bin_nodes(grid, N, M, widths=True, method=meth)
    mf = m.reshape(-1)
    a = grid.radius(mf)
    fused = getattr(model, "pair_terms", None)
    if fused is not None:
        out = fused(grid, m, w, wid, a, mf)
        if out is not None:
            return out
    fast = getattr(model, "stacked_channels", None)
    stack = fast(a, mf) if fast is not None else None
    if stack is None:
        chans = model.channels(a, mf)
        K = np.ascontiguousarray(np.array([ch.K for ch in chans], float))
        stack = [np.ascontiguousarray(np.array([[ch.sets[st][k] for ch in chans] for st in (0, 1)],
                                               float)) for k in range(4)]
        stack = [K] + stack
    if model.collector not in COLLECTORS:
        raise ValueError(f"collector must be one of {COLLECTORS}")
    if abs(model.alpha_f - 4.0) < 1e-9 or abs(model.alpha_f - 1.0) < 1e-9:
        raise ValueError("alpha_f = 1 or 4 is not supported (log integrals)")
    return _pair_terms(m, w, wid, *stack, grid.m_edges, grid.a_edges, float(grid.rho),
                       float(model.alpha_f), model.collector == "smallest")


@njit(cache=True, nogil=True)
def _pair_rows_eff(t, T, P, m, w, wid, K, rem, frag, a_hi, a_lo, mpe, mqe, m_edges, a_edges, GM, GN, eM, eN, mfac,
                   keep_small, F, L, H, D):
    """``_pair_rows`` with the donor split of each pair's products taken from per-pair effective masses (mpe,
    mqe: the rate-weighted mean masses of the colliding sub-populations of nodes p and q) instead of the node
    masses (kernel averaging)."""
    geo_m = np.array([math.log(m_edges[0]), 1.0 / math.log(m_edges[1] / m_edges[0])])
    geo_a = np.array([math.log(a_edges[0]), 1.0 / math.log(a_edges[1] / a_edges[0])])
    for c in range(K.shape[0]):
        for p in range(t, P, T):
            i, ia = p // 2, p % 2
            wp = w[i, ia]
            if wp <= 0.0:
                continue
            for q in range(p, P):
                j, jb = q // 2, q % 2
                wq = w[j, jb]
                if wq <= 0.0:
                    continue
                r = (0.5 if q == p else 1.0) * K[c, p, q] * wp * wq
                if r <= 0.0:
                    continue
                mp = mpe[c, p, q]
                mq = mqe[c, p, q]
                fp = mp / (mp + mq)
                fq = 1.0 - fp
                L[i] += r
                L[j] += r
                for st in range(2):
                    mr = rem[st, c, p, q]
                    if mr > 0.0:
                        lop, loq = _node_lo(m_edges, wid, i, ia), _node_lo(m_edges, wid, j, jb)
                        if st == 0:
                            m_own, w_own, l_own, m_oth, w_oth, l_oth = mp, wid[i, ia], lop, mq, wid[j, jb], loq
                        else:
                            m_own, w_own, l_own, m_oth, w_oth, l_oth = mq, wid[j, jb], loq, mp, wid[i, ia], lop
                        s_own = min(mr / m_own, 1.0)
                        s_oth = max(0.0, min((mr - m_own) / m_oth, 1.0))
                        hw = _bounded_hw(0.5 * (w_own * s_own + w_oth * s_oth), mr,
                                         l_own * s_own + l_oth * s_oth,
                                         (l_own + w_own) * s_own + (l_oth + w_oth) * s_oth)
                        _deposit_segment(F, H, i, j, fp, fq, r, mr, hw, m_edges, keep_small, geo_m)
                    mf = frag[st, c, p, q]
                    if mf > 0.0:
                        _fragments(F, H, D, i, j, fp, fq, r, mf, a_lo[st, c, p, q], a_hi[st, c, p, q], m_edges,
                                   a_edges, GM, GN, eM, eN, mfac, keep_small, geo_a)


def _kernel_averaged_terms(grid, N, M, model, method):
    """(F, L, H) with each node pair's rate coefficients averaged over the n x n equal-number sub-slices of its two
    nodes (n = method.kernel_average), and its products and donor split the rate-weighted means over the same
    sub-pairs, so the colliding sub-population's own masses move. Needs the model's ``channels``; the fused pair
    sums of ``GrainCollisions`` are bypassed."""
    from .closures import nodes as _closure_nodes

    n_sub = int(method.kernel_average)
    m, w, wid, ms = _closure_nodes(grid, N, M, method, method.nodes, n_sub)
    mf = m.reshape(-1)
    msub = ms.reshape(-1)                       # node p's slices at p * n_sub + k
    chans = model.channels(grid.radius(mf), mf)
    sub = model.channels(grid.radius(msub), msub)
    P = mf.size
    Ks, mpe, mqe = [], [], []
    sets = [[[], [], [], []], [[], [], [], []]]
    mp_s = msub.reshape(P, n_sub)
    for ch, cs in zip(chans, sub):
        Kf = np.broadcast_to(np.asarray(cs.K, float), (P * n_sub, P * n_sub)).reshape(P, n_sub, P, n_sub)
        Kb = Kf.mean(axis=(1, 3))
        Ks.append(Kb)
        pos = Kb > 0
        den = np.where(pos, Kb, 1.0)
        for st in (0, 1):
            for k in range(4):
                x = np.broadcast_to(np.asarray(cs.sets[st][k], float), (P * n_sub, P * n_sub))
                x = x.reshape(P, n_sub, P, n_sub)
                node = np.broadcast_to(np.asarray(ch.sets[st][k], float), (P, P))
                sets[st][k].append(np.where(pos, (Kf * x).mean(axis=(1, 3)) / den, node))
        Ksum = Kf.sum(axis=(1, 3))
        dens = np.where(Ksum > 0, Ksum, 1.0)
        mpe.append(np.where(Ksum > 0, np.einsum("ikjl,ik->ij", Kf, mp_s) / dens, mf[:, None] + 0 * mf[None, :]))
        mqe.append(np.where(Ksum > 0, np.einsum("ikjl,jl->ij", Kf, mp_s) / dens, mf[None, :] + 0 * mf[:, None]))
    Kst = np.ascontiguousarray(np.array(Ks, float))
    stack = [np.ascontiguousarray(np.array([sets[st][k] for st in (0, 1)], float)) for k in range(4)]
    if model.collector not in COLLECTORS:
        raise ValueError(f"collector must be one of {COLLECTORS}")
    alpha = float(model.alpha_f)
    eM, eN = 4.0 - alpha, 1.0 - alpha
    ae = grid.a_edges
    args = (P, m, w, wid, Kst, *stack, np.ascontiguousarray(np.array(mpe, float)),
            np.ascontiguousarray(np.array(mqe, float)), grid.m_edges, ae, ae ** eM, ae ** eN, eM, eN,
            4.0 / 3.0 * math.pi * float(grid.rho), model.collector == "smallest")
    work = Kst.shape[0] * P * (P + 1) // 2
    return run_rows(_pair_rows_eff, args, grid.n_bins, ae, float(grid.rho), alpha, threads_for(work))


def _patankar(z_old, z_den, F, h):
    """Solve z = z_old + h [F z/z_den - diag(colsum F) z/z_den] (columns of
    the system matrix sum to one: conservative and positive)."""
    n = z_old.size
    # nodes below 1e-30 of the total do not donate (and 1/z would overflow)
    tiny = 1e-30 * max(z_den.sum(), 1e-300)
    inv = np.zeros(n)
    big = z_den > tiny
    inv[big] = 1.0 / z_den[big]
    A = -h * F * inv[None, :]
    A[np.diag_indices(n)] = 1.0 + h * F.sum(axis=0) * inv
    return np.maximum(np.linalg.solve(A, z_old), 0.0)


def _number(N_old, N_den, theta, L, H, h, nb):
    """Number after a Patankar step: losses implicit in N, gains carried by
    the delivered mass (donor ratios theta). Returns (N[nb], N_overflow).

    A grain that stays in its bin (a large grain sweeping up a small one) is
    counted both as a loss of that bin and as a gain from it. Those two terms
    are equal in the ODE but weighted differently here (N_new/N_den against
    theta), and they can be 1e3-1e4 times the net rate (Marchand+21 Fig. 1).
    Left in, they cut the step's accuracy to first order until h is below
    their time scale. They are netted out first, as the mass flows' diagonal
    is (``_finish``)."""
    idx = np.arange(nb)
    same = np.minimum(L, H[idx, idx])
    H = H.copy()
    H[idx, idx] -= same
    L = L - same
    gain = H @ theta[:nb]
    with np.errstate(divide="ignore", invalid="ignore"):
        loss = np.where(N_den > 0, L / N_den, 0.0)
    N = (N_old + h * gain[:nb]) / (1.0 + h * loss)
    return N, h * gain[nb]


def _hold_mean_mass(grid, N, M, tiny):
    """The realisable state nearest (N, M) with the mass kept: mass is exact
    in ``collide`` (conservative MPRK) and the number is the less accurate
    moment, so N is moved to hold each bin's mean mass inside the bin. Bins
    with N <= tiny or M <= 0 are emptied, as ``remap`` does (a drained bin
    would otherwise underflow to N > 0, M = 0: a node of zero mass)."""
    keep = (N > tiny) & (M > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        Nh = np.clip(N, M / grid.m_edges[1:], M / grid.m_edges[:-1])
    return np.where(keep, Nh, 0.0), np.where(keep, M, 0.0)


def collide(grid, N, M, model, dt, errmax=1e-3, atol=1e-8, h0=None, max_steps=100000,
            source=None, norm="max", method=None):
    """Advance (N, M) over dt under the collision ``model``. The local error
    of every bin, relative to its value or to ``atol`` times the total
    (number or mass), is held below ``errmax``. ``source`` = (S_N, S_M),
    constant production rates per bin [cm^-3 s^-1, g cm^-3 s^-1], is added
    inside the step (an external supply, e.g. grains fed into a cascade).
    ``method`` (``closures.GSDMethod`` or a name; default
    ``closures.DEFAULT_METHOD``) selects the in-bin closure, the node rule and
    the kernel averaging. Returns a dict with N, M, overflow_N, overflow_M,
    sink_M (fragments removed below the grid), n_steps and n_forced (steps
    taken at the smallest step, 1e-12 dt, with the error above errmax: dt is
    far longer than the collision time; a RuntimeWarning is issued if one of
    them was above 10 errmax). Raises RuntimeError if ``max_steps`` steps do
    not reach dt.

    Each step's error includes how far its number had to be moved to hold the
    mean masses inside their bins (``_hold_mean_mass``): in a step much longer
    than the collision time the two moments' Patankar weights drift apart, and
    such a step is rejected rather than clipped."""
    from .closures import resolve

    method = resolve(method)
    nb = grid.n_bins
    S_N = np.zeros(nb) if source is None else np.asarray(source[0], float)
    S_M = np.zeros(nb + 2)
    if source is not None:
        S_M[:nb] = source[1]
    N = np.asarray(N, float).copy()
    M = np.asarray(M, float)
    N, M = _hold_mean_mass(grid, N, M, 1e-30 * max(N.sum(), 1e-300))
    z = np.concatenate([M, [0.0, 0.0]])   # bins, overflow, sink
    oN = 0.0
    t = 0.0
    h = dt if h0 is None else min(h0, dt)
    steps = forced = 0
    worst = 0.0
    while t < dt * (1.0 - 1e-12):
        if steps >= max_steps:
            raise RuntimeError(f"collide: max_steps = {max_steps} steps reached at t = {t:.4g} of dt = {dt:.4g} "
                               f"(errmax = {errmax:g}); raise max_steps or errmax")
        h = min(h, dt - t)
        tiny = 1e-30 * max(N.sum(), 1e-300)
        F0, L0, H0 = _terms(grid, N, z[:nb], model, method)
        if not F0.any() and not L0.any() and source is None:
            break
        # stage 1 (first order): rates at the old state
        z1 = _patankar(z + h * S_M, z, F0, h)
        with np.errstate(divide="ignore", invalid="ignore"):
            th1 = np.where(z > 0, z1 / z, 0.0)
        N1, _ = _number(N + h * S_N, N, th1, L0, H0, h, nb)
        N1, M1 = _hold_mean_mass(grid, N1, z1[:nb], tiny)
        # stage 2: mean of the rates, denominators at stage 1
        F1, L1, H1 = _terms(grid, N1, M1, model, method)
        z1[:nb] = M1
        Fm, Lm, Hm = 0.5 * (F0 + F1), 0.5 * (L0 + L1), 0.5 * (H0 + H1)
        z2 = _patankar(z + h * S_M, z1, Fm, h)
        with np.errstate(divide="ignore", invalid="ignore"):
            th2 = np.where(z1 > 0, z2 / z1, 0.0)
        N2, oN2 = _number(N + h * S_N, N1, th2, Lm, Hm, h, nb)
        N2h, M2h = _hold_mean_mass(grid, N2, z2[:nb], tiny)
        scale_z = np.maximum(np.maximum(z, z2), atol * max(z.sum(), 1e-300))
        scale_N = np.maximum(np.maximum(N, N2), atol * max(N.sum(), 1e-300))
        ez = np.abs(z2 - z1) / scale_z
        eN = np.abs(N2 - N1) / scale_N
        eR = np.where(M2h > 0.0, np.abs(N2h - N2), 0.0) / scale_N
        if norm == "rms":
            err = max(math.sqrt(np.mean(ez ** 2)), math.sqrt(np.mean(eN ** 2)), math.sqrt(np.mean(eR ** 2)))
        else:
            err = max(ez.max(), eN.max(), eR.max())
        if err <= errmax or h <= 1e-12 * dt:
            if err > errmax:
                forced += 1
                worst = max(worst, err)
            t += h
            steps += 1
            N = N2h
            z = np.concatenate([M2h, z2[nb:]])
            oN += oN2
        fac = 0.9 * math.sqrt(errmax / max(err, 1e-300))
        h *= min(5.0, max(0.2, fac))
    if worst > 10.0 * errmax:
        warnings.warn(f"collide: {forced} step(s) taken at the smallest step (1e-12 dt) with the error above "
                      f"errmax = {errmax:g}, up to {worst:.3g}: dt is far longer than the collision time",
                      RuntimeWarning, stacklevel=2)
    return {"N": N, "M": z[:nb], "overflow_N": oN, "overflow_M": z[nb],
            "sink_M": z[nb + 1], "n_steps": steps, "n_forced": int(forced)}



def collide_multi(grids, Ns, Ms, self_models, cross_models, dt, errmax=1e-3, atol=1e-8,
                  h0=None, max_steps=100000, norm="max", methods=None):
    """Coupled lockstep MPRK22 collision integration across arbitrary ``N_chains`` (CODE D19).

    ``cross_models``: dict mapping ``(target_idx, proj_idx)`` -> ``CrossShattering`` operator.
    All chains advance together with one shared step ``h``, summing each chain's self-collision ``(F, L, H)`` with
    all incoming cross-chain shattering ``(F, L, H)``. Because cross-chain shattering never transfers mass between
    chains, the joint Patankar matrix is block-diagonal: each chain solves its own ``_patankar`` system, preserving
    positivity, exact per-chain mass conservation, and chain-order independence."""
    from .closures import resolve

    nc = len(grids)
    meths = [resolve(None) for _ in range(nc)] if methods is None else [resolve(m) for m in methods]
    N_cur, z_cur, oN_cur = [], [], []
    for k in range(nc):
        Nk = np.asarray(Ns[k], float).copy()
        Mk = np.asarray(Ms[k], float)
        Nk, Mk = _hold_mean_mass(grids[k], Nk, Mk, 1e-30 * max(Nk.sum(), 1e-300))
        N_cur.append(Nk)
        z_cur.append(np.concatenate([Mk, [0.0, 0.0]]))
        oN_cur.append(0.0)

    def _eval_all(N_list, M_list):
        Fs, Ls, Hs = [], [], []
        for k in range(nc):
            Fk, Lk, Hk = _terms(grids[k], N_list[k], M_list[k], self_models[k], meths[k])
            for j in range(nc):
                if j == k:
                    continue
                cm = cross_models.get((k, j))
                if cm is not None:
                    Fc, Lc, Hc = cm.cross_terms(grids[k], N_list[k], M_list[k],
                                                grids[j], N_list[j], M_list[j],
                                                method_t=meths[k], method_p=meths[j])
                    Fk = Fk + Fc
                    Lk = Lk + Lc
                    Hk = Hk + Hc
            Fs.append(Fk)
            Ls.append(Lk)
            Hs.append(Hk)
        return Fs, Ls, Hs

    t = 0.0
    h = dt if h0 is None else min(h0, dt)
    steps = forced = 0
    worst = 0.0
    while t < dt * (1.0 - 1e-12):
        if steps >= max_steps:
            raise RuntimeError(f"collide_multi: max_steps = {max_steps} reached at t = {t:.4g} of dt = {dt:.4g}")
        h = min(h, dt - t)
        M_old = [z_cur[k][:grids[k].n_bins] for k in range(nc)]
        F0, L0, H0 = _eval_all(N_cur, M_old)
        if not any(F.any() or L.any() for F, L in zip(F0, L0)):
            break
        # Stage 1
        z1_list, N1_list, M1_list, tinies = [], [], [], []
        for k in range(nc):
            nb = grids[k].n_bins
            tiny = 1e-30 * max(N_cur[k].sum(), 1e-300)
            tinies.append(tiny)
            z1 = _patankar(z_cur[k], z_cur[k], F0[k], h)
            with np.errstate(divide="ignore", invalid="ignore"):
                th1 = np.where(z_cur[k] > 0.0, z1 / z_cur[k], 0.0)
            N1, _ = _number(N_cur[k], N_cur[k], th1, L0[k], H0[k], h, nb)
            N1, M1 = _hold_mean_mass(grids[k], N1, z1[:nb], tiny)
            z1[:nb] = M1
            z1_list.append(z1)
            N1_list.append(N1)
            M1_list.append(M1)
        # Stage 2
        F1, L1, H1 = _eval_all(N1_list, M1_list)
        err = 0.0
        z2_list, N2h_list, M2h_list, oN2_list = [], [], [], []
        for k in range(nc):
            nb = grids[k].n_bins
            Fm, Lm, Hm = 0.5 * (F0[k] + F1[k]), 0.5 * (L0[k] + L1[k]), 0.5 * (H0[k] + H1[k])
            z2 = _patankar(z_cur[k], z1_list[k], Fm, h)
            with np.errstate(divide="ignore", invalid="ignore"):
                th2 = np.where(z1_list[k] > 0.0, z2 / z1_list[k], 0.0)
            N2, oN2 = _number(N_cur[k], N1_list[k], th2, Lm, Hm, h, nb)
            N2h, M2h = _hold_mean_mass(grids[k], N2, z2[:nb], tinies[k])
            scale_z = np.maximum(np.maximum(z_cur[k], z2), atol * max(z_cur[k].sum(), 1e-300))
            scale_N = np.maximum(np.maximum(N_cur[k], N2), atol * max(N_cur[k].sum(), 1e-300))
            ez = np.abs(z2 - z1_list[k]) / scale_z
            eN = np.abs(N2 - N1_list[k]) / scale_N
            eR = np.where(M2h > 0.0, np.abs(N2h - N2), 0.0) / scale_N
            if norm == "rms":
                ek = max(math.sqrt(np.mean(ez ** 2)), math.sqrt(np.mean(eN ** 2)), math.sqrt(np.mean(eR ** 2)))
            else:
                ek = max(float(ez.max()), float(eN.max()), float(eR.max()))
            err = max(err, ek)
            z2_list.append(z2)
            N2h_list.append(N2h)
            M2h_list.append(M2h)
            oN2_list.append(oN2)
        if err <= errmax or h <= 1e-12 * dt:
            if err > errmax:
                forced += 1
                worst = max(worst, err)
            t += h
            steps += 1
            for k in range(nc):
                nb = grids[k].n_bins
                N_cur[k] = N2h_list[k]
                z_cur[k] = np.concatenate([M2h_list[k], z2_list[k][nb:]])
                oN_cur[k] += oN2_list[k]
        fac = 0.9 * math.sqrt(errmax / max(err, 1e-300))
        h *= min(5.0, max(0.2, fac))
    if worst > 10.0 * errmax:
        warnings.warn(f"collide_multi: {forced} forced step(s) with error up to {worst:.3g}",
                      RuntimeWarning, stacklevel=2)
    return [{"N": N_cur[k], "M": z_cur[k][:grids[k].n_bins], "overflow_N": oN_cur[k],
             "overflow_M": z_cur[k][grids[k].n_bins], "sink_M": z_cur[k][grids[k].n_bins + 1],
             "n_steps": steps, "n_forced": int(forced)} for k in range(nc)]
