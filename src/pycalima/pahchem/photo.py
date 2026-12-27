"""Photon absorption by PAHs: cross sections, ionisation yields, heating.

An absorbed photon of energy E either ionises the PAH, with probability
Y_ion(E), or heats it. The rates are

  r_abs = int sigma F dE,   k_ion = int sigma Y F dE,
  heating spectrum h(E) = sigma (1 - Y) F   [s^-1 eV^-1],

where h is what the internal-energy master equation (``energy_me``) receives.
An ionising photon is taken to leave no internal energy, as in Montillaud et
al. (2013). Andrews et al. (2016) do not say; this is the one place where the
energy given to the electron would enter.

Cross sections [cm^2] on an energy grid in eV:

- ``sigma_li_draine``: Li & Draine (2001), neutral tables for Z <= 0 and
  ionised tables for Z > 0, at the LD01 radius a = 10 A (N_C/468)^(1/3). The
  legacy PAH_photophysics code used the disc radius 0.9 sqrt(N_C) A, which
  overestimates sigma by 1.7-3.3x for C24-C96. The anion takes the neutral
  table here, while LD01 (section 2.3) take the anion to resemble the cation
  and their phi_ion is the probability of any non-zero charge, and
  ``sigma_amespahdb`` treats every Z != 0 as an ion (open, clean-up topic 2).
- ``sigma_malloci_coronene``: Malloci et al. (2007) TD-DFT for C24H12 at
  Z = 0, +1, from the fetched ``malloci2007-spectra`` (the served anion file is a C54H18- spectrum,
  ``malloci2007.INCONSISTENT``).
- ``sigma_malloci_average``: Berne+22's strategy, pahchem's default from 2026-10-26 to 2026-10-31 (``Params.uv_cross_section``):

  - sigma / N_C is averaged per charge over the Malloci+07 spectra of nine compact PAHs, N_C 32-66
    (``MALLOCI_AVERAGE_MOLECULES``), times N_C.
  - Berne+22 use it at 5-13.6 eV, where their field is. Here it covers 5-30 eV, Malloci's range; Li & Draine is used
    below 5 eV and above 30 eV.
  - Below 5 eV, Malloci's spectra carry a floor from their exponential damping window, 60-300x Li & Draine at
    1-1.5 eV. In the old-star light of the ISRF it would triple the absorption below 5 eV
    (results/pahchem/uv_sigma_2026-10-26).
  - At 5-13.6 eV the average absorbs 0.69-0.87x Li & Draine's photons; at 17 eV it is 0.66x.
  - Z = +3, which Malloci did not compute, takes the dication average.
  - The hard switches at 5 and 30 eV (+37-54 % at 5 eV, -31 % at 30 eV for C54) are part of the strategy as extended
    here: a legacy option (clean-up topic 2, F6).

- ``octopus_library``: our own Octopus TD-DFT library, 0.02 eV to 10 keV (``uvlib``, from its bundled anchor file),
  pahchem's default since 2026-11-01 (``octopus_library@<hash>`` in cache keys, ``uv_model_key``).
- ``sigma_uv``: the cross section of a ``Params.uv_cross_section`` name.
- ``sigma_malloci_molecule``: one Malloci+07 molecule, optionally scaled to another N_C, for the reproductions of
  papers that used it (Andrews+16, Montillaud+13).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


HC_EV_UM = 1.23984193

# no anion: the served coronene anion file is a C54H18- spectrum (malloci2007.INCONSISTENT)
_MALLOCI_CHARGES = (0, 1)


def li_draine_radius_um(nc: int) -> float:
    """Li & Draine (2001) PAH radius: 10 A (N_C/468)^(1/3), in micron."""
    return 1e-3 * (nc / 468.0) ** (1.0 / 3.0)


@lru_cache(maxsize=None)
def _li_draine_table(kind):
    """The parsed Li & Draine (2001) efficiency table (parsing it takes ~0.3 s)."""
    import os

    from pycalima.models.PAH_radiation.pah_oppacity import PATH_OPTICS, pah_efficiencies

    name = "PAHion_30" if kind == "iPAH" else "PAHneu_30"
    return pah_efficiencies(os.path.join(PATH_OPTICS, "li_draine_2001", name))


_SIGMA_CACHE: dict = {}


def ld01_radius_and_volume_factor(radius_um, kind="nPAH"):
    """(radius at which to read the Li & Draine table, factor on C_abs).

    The table starts at a = 3.548 A (N_C = 20.9). The 2-D interpolation holds
    Q_abs at that radius below it while C_abs = Q pi a^2 still scales as a^2,
    so sigma per C rose as (20.9 / N_C)^(1/3): 1.28 for C10, 1.14 for C14
    (pahchem-audit, C4). Below the table, C_abs is taken at a_min and scaled
    by volume, (a / a_min)^3, i.e. Q proportional to a, as LD01's per-C cross
    section implies.
    """
    a_min = min(float(r) for r in _li_draine_table(kind)[1])
    if radius_um >= a_min:
        return float(radius_um), 1.0
    return a_min, (float(radius_um) / a_min) ** 3


def sigma_li_draine(nc, charge, energy_ev) -> np.ndarray:
    """Li & Draine (2001) absorption cross section [cm^2].

    Memoised on (N_C, neutral/ionised, energy grid): the 2-D interpolation
    costs ~0.2 s and callers ask for the same grid for every state. Below the
    table's smallest radius (N_C < 21) it scales with N_C
    (``ld01_radius_and_volume_factor``).
    """
    from pycalima.models.PAH_radiation.pah_oppacity import interpolate_pah_cross_sections_2d

    E = np.asarray(energy_ev, dtype=float)
    kind = "iPAH" if charge > 0 else "nPAH"
    key = (float(nc), kind, E.shape, E.tobytes())
    if key not in _SIGMA_CACHE:
        if len(_SIGMA_CACHE) > 256:
            _SIGMA_CACHE.clear()
        radius, factor = ld01_radius_and_volume_factor(li_draine_radius_um(nc), kind)
        _, _, _, c_abs, _ = interpolate_pah_cross_sections_2d(
            kind, radius, target_wavelengths=HC_EV_UM / E, data_table=_li_draine_table(kind))
        _SIGMA_CACHE[key] = factor * np.asarray(c_abs, dtype=float)
    return _SIGMA_CACHE[key].copy()


#: f per unit integrated cross section, m_e c / (pi e^2) per (cm^2 eV) [1 / (cm^2 eV)]
F_PER_CM2_EV = 9.1093837e-28 * 2.99792458e10 / (np.pi * 4.80320471e-10**2) / 4.135667696e-15
#: ``rf_levels_from_cross_section``: a minimum splits two bands only if it lies this far (relative) below the lower of
#: their peaks, so that noise and ripples on a band do not cut it into pieces
RF_MIN_DEPTH = 3e-3
#: a band with no minimum after it ends where sigma has fallen to this fraction of its peak
RF_TAIL = 1e-3
#: how far above ``e_max_ev`` the minima (and band ends) are looked for [eV]
RF_LOOK_AHEAD_EV = 1.0


def _significant_minima(s, depth=RF_MIN_DEPTH):
    """Indices of the local minima of ``s`` that split it into bands: interior minima whose value lies at least ``depth``
    (relative) below the lower of the two peaks they separate; the shallowest is removed first, until all remain."""
    m = [i for i in range(1, s.size - 1) if s[i] <= s[i - 1] and s[i] < s[i + 1]]
    while m:
        edges = [0] + m + [s.size - 1]
        peaks = [float(np.max(s[edges[k]:edges[k + 1] + 1])) for k in range(len(edges) - 1)]
        rel = [1.0 - s[i] / min(peaks[k], peaks[k + 1]) if min(peaks[k], peaks[k + 1]) > 0 else 1.0
               for k, i in enumerate(m)]
        k = int(np.argmin(rel))
        if rel[k] >= depth:
            break
        del m[k]
    return m


#: ``rf_levels_from_cross_section(shoulders=True)``: the curvature is smoothed over this width [eV] before its lobes are
#: looked for, and a concave lobe counts if its depth is at least RF_SHOULDER_MIN of the band's deepest
RF_CURVATURE_SMOOTH_EV, RF_SHOULDER_MIN = 0.04, 0.02
#: levels (bands, and shoulders in ``_shoulder_split``) closer than this [eV] are merged into one, the library's line
#: width s0 (1 % noise can cut one band's top in two at a minimum or a lobe); a host with shoulders on both sides is a Gaussian fitted to ln sigma
#: above RF_HOST_TOP of its peak
RF_SHOULDER_MIN_SEP_EV, RF_HOST_TOP = 0.15, 0.8


def _shoulder_split(E, s, a, b):
    """[(E_i, int sigma_i dE)]: the band s[a:b+1] split into its components. Each concave lobe of sigma (a local minimum
    of the smoothed d2 sigma / dE2 below zero, at least RF_SHOULDER_MIN as deep as the band's deepest) is one component;
    consecutive components are separated at the most convex point between them, where the curvature must turn positive
    (a shoulder, not a flat top).

    - A component with sigma's maximum inside it is a peak: E_i is that maximum, its strength its segment's integral.
    - A shoulder (sigma rising into the next component) is the excess of sigma, on its side of that component's peak,
      over the component mirrored about its peak (parabola-refined): E_i the excess's centroid, its strength the
      excess's integral; the component it leans on keeps the rest of the two segments. With shoulders on both sides of
      one component, each side's mirror would hold the other shoulder: there the host is the Gaussian fitted to
      ln sigma over its top (above RF_HOST_TOP of its peak) instead.
    - Components closer than RF_SHOULDER_MIN_SEP_EV are merged (at the stronger one's position).
    The strengths sum to the band's integral."""
    e, y = E[a:b + 1], s[a:b + 1]
    whole = [(float(e[np.argmax(y)]), float(np.trapezoid(y, e)))]
    if y.size < 7:
        return whole
    d2 = np.gradient(np.gradient(y, e), e)
    w = RF_CURVATURE_SMOOTH_EV / float(np.median(np.diff(e)))
    if w > 0.5:
        k = np.arange(-int(np.ceil(3 * w)), int(np.ceil(3 * w)) + 1)
        g = np.exp(-0.5 * (k / w) ** 2)
        d2 = np.convolve(np.pad(d2, k[-1], mode="edge"), g / g.sum(), mode="valid")
    lobes = [i for i in range(1, y.size - 1) if d2[i] < d2[i - 1] and d2[i] <= d2[i + 1] and d2[i] < 0.0]
    deepest = -min((d2[i] for i in lobes), default=0.0)
    lobes = [i for i in lobes if -d2[i] >= RF_SHOULDER_MIN * deepest]
    keep, cuts = lobes[:1], []
    for i in lobes[1:]:
        j = keep[-1] + int(np.argmax(d2[keep[-1]:i + 1]))
        if d2[j] > 0.0:
            keep.append(i)
            cuts.append(j)
        elif d2[i] < d2[keep[-1]]:                    # the same component: keep its deeper centre
            keep[-1] = i
    if len(keep) <= 1:
        return whole
    edges = [0] + cuts + [y.size - 1]
    segs = list(zip(edges[:-1], edges[1:]))
    peak = [lo + int(np.argmax(y[lo:hi + 1])) for lo, hi in segs]
    inside = [lo < m < hi for (lo, hi), m in zip(segs, peak)]
    strength = [float(np.trapezoid(y[lo:hi + 1], e[lo:hi + 1])) for lo, hi in segs]
    centre = [float(e[m]) for m in peak]
    leaning = {}                                         # host component -> the shoulders leaning on it (one per side)
    for k_, ((lo, hi), m) in enumerate(zip(segs, peak)):
        if inside[k_]:
            continue
        host = k_ + 1 if m == hi else k_ - 1             # the component sigma rises into
        if not 0 <= host < len(segs) or not inside[host]:
            centre[k_] = float(e[keep[k_]])
            continue
        leaning.setdefault(host, []).append(k_)
    for host, ks in leaning.items():
        ph = peak[host]
        if len(ks) == 1:
            # the host mirrored about its peak, refined by a parabola through 3 nodes (on the node: off by up to dE/2)
            y0, y1, y2 = y[ph - 1], y[ph], y[ph + 1]
            curv = y0 - 2.0 * y1 + y2
            ep = e[ph] + 0.25 * (e[ph + 1] - e[ph - 1]) * (y0 - y2) / curv if curv < 0.0 else e[ph]
            profile = lambda x, ep=ep: np.interp(2.0 * ep - x, e, y, left=0.0, right=0.0)
        else:
            # shoulders on both sides: each side's mirror holds the other shoulder, so the two excesses would cancel.
            # The host is the Gaussian of ln sigma's parabola over its top (sigma >= RF_HOST_TOP of its peak)
            lo, hi = ph, ph
            while lo > 0 and y[lo - 1] >= RF_HOST_TOP * y[ph]:
                lo -= 1
            while hi < y.size - 1 and y[hi + 1] >= RF_HOST_TOP * y[ph]:
                hi += 1
            c2, c1, c0 = np.polyfit(e[lo:hi + 1] - e[ph], np.log(y[lo:hi + 1]), 2) if hi - lo >= 2 else (0.0, 0.0, 0.0)
            if c2 >= 0.0:
                for k_ in ks:
                    centre[k_] = float(e[keep[k_]])
                continue
            x0 = -c1 / (2.0 * c2)
            profile = lambda x, a=c0 - c1 ** 2 / (4.0 * c2), x0=e[ph] + x0, c2=c2: np.exp(a + c2 * (x - x0) ** 2)
        for k_ in ks:
            side = slice(segs[k_][0], ph + 1) if host > k_ else slice(ph, segs[k_][1] + 1)
            es = e[side]
            excess = np.clip(y[side] - profile(es), 0.0, None)
            tot = min(float(np.trapezoid(excess, es)), strength[k_] + strength[host])
            if tot <= 0.0:
                centre[k_] = float(e[keep[k_]])
                continue
            centre[k_] = float(np.trapezoid(excess * es, es) / np.trapezoid(excess, es))
            strength[host] += strength[k_] - tot
            strength[k_] = tot
    return _merge_close(zip(centre, strength))


def _merge_close(parts):
    """[(E, strength)] sorted, with parts closer than RF_SHOULDER_MIN_SEP_EV merged at the stronger one's E."""
    merged = []
    for c, f in sorted(parts):
        if merged and c - merged[-1][0] < RF_SHOULDER_MIN_SEP_EV:
            if f > merged[-1][1]:
                merged[-1][0] = c
            merged[-1][1] += f
        else:
            merged.append([c, f])
    return [(c, f) for c, f in merged]


def rf_levels_from_cross_section(energy_ev, sigma_cm2, e_max_ev=3.1, e_min_ev=0.5, f_min=1e-4, shoulders=False):
    """Recurrent-fluorescence levels [(E_peak [eV], f)] read off an absorption cross section.

    Each band of sigma becomes one level, at its peak, with f = (m_e c / pi e^2) int sigma dnu. Bands run between
    successive minima of sigma, looked for up to ``e_max_ev`` + RF_LOOK_AHEAD_EV; a minimum counts only if it lies
    RF_MIN_DEPTH below the lower of the two peaks it separates (noise and ripples do not split a band). A band with no
    minimum after it ends where sigma has fallen below RF_TAIL of its peak (and is dropped if it does not within the
    range). Bands whose peak lies outside [``e_min_ev``, ``e_max_ev``] are dropped, and so are those with f < ``f_min``.
    Below 0.5 eV (4000 cm^-1) an electronic state sits among the fundamental vibrations, where a broadened TD-DFT
    spectrum is not reliable. Taking one level per band keeps the line broadening from moving strength to low E_n,
    where rho(E - E_n)/rho(E) makes RF most sensitive. A weak low-lying band still matters: in coronene+ the 0.6 eV band
    (f = 5e-4) carries most of the RF power at low internal energy.

    Until clean-up topic 2 (2026-12-13, F1) the minima were looked for below ``e_max_ev`` only and the last band was
    always dropped as "cut", even when it had decayed: a single clean band gave no level, the same band with 1e-3 noise
    gave one, and levels came and went with N_C (compact C24+ lost its 2.86 eV band, f = 0.047, whose minimum lies at
    3.12 eV). Malloci's C24H12+ and C54H18+ levels (BaselineModel) are unchanged by the fix.

    ``shoulders`` (clean-up topic 2, C1b): split each band further into its components, one per concave lobe of sigma
    (``_shoulder_split``), so that a shoulder on a stronger band is its own level (the measured coronene+ D1, 1.31 eV,
    sits as a shoulder on the 1.7 eV band in Malloci's spectrum and in the library's); splitting at minima alone books
    its strength at the stronger band's peak.
    """
    E = np.asarray(energy_ev, dtype=float)
    s = np.clip(np.asarray(sigma_cm2, dtype=float), 0.0, None)
    keep = E <= e_max_ev + RF_LOOK_AHEAD_EV
    E, s = E[keep], s[keep]
    minima = [0] + _significant_minima(s)
    bands = list(zip(minima[:-1], minima[1:]))
    last = minima[-1]
    if last < E.size - 1:                              # the band after the last minimum: to where it has decayed
        pk = last + int(np.argmax(s[last:]))
        tail = np.nonzero(s[pk:] < RF_TAIL * s[pk])[0]
        if tail.size:
            bands.append((last, pk + int(tail[0])))
    if shoulders:
        parts = [c for a, b in bands for c in _shoulder_split(E, s, a, b)]
    else:
        parts = [(float(E[a:b + 1][np.argmax(s[a:b + 1])]), np.trapezoid(s[a:b + 1], E[a:b + 1])) for a, b in bands]
    parts = _merge_close(parts)                        # noise can cut one band's top in two (clean-up topic 2, R3)
    levels = []
    for peak, integral in parts:
        f = F_PER_CM2_EV * integral
        if f >= f_min and e_min_ev <= peak <= e_max_ev:
            levels.append((peak, float(f)))
    return levels


def malloci_rf_levels(name, charge, **kwargs):
    """``rf_levels_from_cross_section`` of a Malloci+07 spectrum (``malloci2007.sigma_of``, e.g. "coronene", 1)."""
    from pycalima.pahchem import malloci2007

    return rf_levels_from_cross_section(*malloci2007.sigma_of(name, charge), **kwargs)


#: ``Params.rf_levels``: where the recurrent-fluorescence levels come from (``rf_levels``)
RF_LEVEL_SOURCES = ("malloci07", "uvlib", "none")
_CM_PER_EV = 8065.543937      # dos.CM_PER_EV


@lru_cache(maxsize=None)
def rf_levels(nc, charge, source="malloci07", name=None, structure="mixed"):
    """Recurrent-fluorescence levels ((E_n [cm^-1], f), ...) of a state with ``nc`` carbon atoms and charge ``charge``.

    - "malloci07": the Malloci+07 spectrum ``name`` (``malloci_rf_levels``; ``baseline.RF_SPECTRA`` names them for
      BaselineModel's parents), none without a name: no population molecule has one;
    - "uvlib": the levels of the Octopus TD-DFT library's molecules of that size (``uvlib.rf_levels``; ``structure``
      "mixed" or "compact", as ``Params.uv_cross_section``), cations only (Z >= +1; Z >= +3 takes the dication's). Until
      clean-up topic 2 (C2) they were read off the per-carbon anchor spectrum ``uvlib.per_carbon``. It is opt-in: the
      gate for making it the default (G-RF, 2026-12-13, results/pahchem/cleanup_2026-12/02-fields-absorption) failed.
      On the PAHdb v4.00 modes at 4-10 eV, compact C54H18+ k_RF is x0.95-1.05 Malloci's, but compact C24H12+ is
      x0.008-0.76 (no level near Malloci's 0.6 eV band; x2.2-32 with the levels >= 1 eV only). The lowest levels sit
      where coronene+ and ovalene+ are measured (1.30, 1.26 eV), and tetracene+ / anthracene+ ("mixed") are x0.50-0.93
      and x0.15-0.25 the measured rates. But k_RF steps by up to x7 between neighbouring N_C where RF is >= 1 % of the
      IR rate: a size's weakest-bound level, below 1 eV in some isomers, dominates while its weight is small;
    - "none": no levels.

    "malloci07" takes one level per band of the spectrum at 0.5-3.1 eV (``rf_levels_from_cross_section``); the
    library's molecules also split the shoulders of their broadened bands into levels (``shoulders=True``).
    """
    if source not in RF_LEVEL_SOURCES:
        raise ValueError(f"rf_levels must be one of {RF_LEVEL_SOURCES}, not {source!r}")
    if source == "none" or (source == "malloci07" and name is None) or (source == "uvlib" and int(charge) < 1):
        return ()
    if source == "malloci07":
        levels = malloci_rf_levels(name, int(charge))
    else:
        from pycalima.pahchem import uvlib

        levels = uvlib.rf_levels(nc, int(charge), structure)
    return tuple((float(e) * _CM_PER_EV, float(f)) for e, f in levels)


def rf_structure(uv_cross_section):
    """The ``uvlib`` structure ("compact" or "mixed") that ``Params.uv_cross_section`` takes, for ``rf_levels``."""
    return "compact" if str(uv_cross_section).split("@")[0].endswith("compact") else "mixed"


def sigma_amespahdb(nc, charge, energy_ev) -> np.ndarray:
    """Absorption cross section of the AmesPAHdb suites' ISRF/stellar convolution [cm^2].

    ``Transitions.absorption_cross_section`` of the AmesPAHdb Python suite,
    transcribed: the two UV Drude terms and exponential of Draine & Li (2007),
    times the visible/near-IR cutoff of Mattioda et al. (2005, eq. 4; Salama et
    al. 1996), plus, for any Z != 0, the ion near-IR continuum and Gaussian
    bands of Mattioda et al. (2005). It is the cross section Maragkoudakis+20
    state ("Draine & Li 2007 and Mattioda 2005"). As in the suite, it is not
    multiplied by N_C: N_C enters only through the cutoff.

    - The ion continuum is Mattioda+05 eq. 6, 1.5e-19 10^-lambda (stated for
      0.78-2.4 um), times Draine & Li (2007)'s exp(-0.1 x^2) taper, which is not
      in Mattioda.
    - The ions' sigma goes below zero at 0.642-0.651 eV (-8e-23 cm^2, the
      negative 1.90 um Gaussian), as in the suite and in Maragkoudakis+20;
      not clipped, being a reproduction (clean-up topic 2, F10).
    """
    wave = HC_EV_UM / np.asarray(energy_ev, dtype=float)               # um
    A = np.array([7.97e-17, 1.23e-17, 20e-21, 14e-21, 80e-24, 84e-24, 46e-24, -322e-24])
    W = np.array([0.195, 0.217, 0.0805, 0.20, 0.0370, 0.0450, 0.0150, 0.135])
    C = np.array([0.0722, 0.2175, 1.05, 1.23, 1.66, 1.745, 1.885, 1.90])
    y = 1.0 / (0.889 + 2.282 / np.sqrt(0.4 * nc)) / wave
    w = wave[None, :]
    drude = np.sum((W[:2] * C[:2] * A[:2])[:, None]
                   / ((w / C[:2, None] - C[:2, None] / w) ** 2 + W[:2, None] ** 2), axis=0)
    sigma = (np.arctan(1e3 * (y - 1.0) ** 3 / y) / np.pi + 0.5) * (3458e-20 * 10.0 ** (-3.431 * wave)
                                                                    + 2.0 / np.pi * drude)
    if charge != 0:
        sigma = sigma + np.exp(-0.1 / wave**2) * 1.5e-19 * 10.0 ** (-wave) + np.sqrt(2.0 / np.pi) * np.sum(
            (A[2:] / W[2:])[:, None] * np.exp(-2.0 * (w - C[2:, None]) ** 2 / W[2:, None] ** 2), axis=0)
    return sigma


def sigma_malloci_coronene(charge, energy_ev) -> np.ndarray:
    """Malloci et al. (2007) C24H12 cross section [cm^2] (fetched ``malloci2007-spectra``); zero outside 0-30 eV."""
    from pycalima.pahchem import malloci2007

    if charge not in _MALLOCI_CHARGES:
        raise ValueError(f"Malloci coronene sigma exists for Z = 0, 1, not {charge}")
    E, s = malloci2007.sigma_of("coronene", charge)
    return np.interp(energy_ev, E, s, left=0.0, right=0.0)


#: Berne+22's molecules for Z = 0, +1, +2 (their anion set adds coronene, whose served anion file is C54H18-'s and
#: is left out: ``malloci2007.INCONSISTENT``), N_C 32-66
MALLOCI_AVERAGE_MOLECULES = ("ovalene", "tetrabenzocoronene", "circumbiphenyl", "circumanthracene", "circumpyrene",
                             "hexabenzocoronene", "dicoronylene", "circumcoronene", "circumovalene")
#: where the Malloci average is used [eV]; Li & Draine outside (module docstring)
MALLOCI_AVERAGE_RANGE_EV = (5.0, 30.0)
#: ``octopus_library`` is ``pycalima.pahchem.uvlib``'s rule (docs/physics/pah-photophysics/absorption.md) with the neutrals' 0.4 eV shift
#: (calibrated to measured band positions: mean -0.03 eV, RMS 0.18 eV on 7 bands in pyrene, ovalene and HBC; TD-LDA -0.43 / 0.46 eV) and
#: the mean over isomers; the suffixes ``_tdlda`` (TD-LDA's positions) and ``_compact`` (the circumcoronene family alone) select the others
UV_CROSS_SECTIONS = ("malloci_average", "li_draine", "octopus_library", "octopus_library_tdlda", "octopus_library_compact",
                     "octopus_library_tdlda_compact")


@lru_cache(maxsize=None)
def _malloci_per_carbon(charge):
    """(E [eV], <sigma / N_C> [cm^2]) over ``MALLOCI_AVERAGE_MOLECULES`` on Malloci's 0-30 eV grid."""
    from pycalima.pahchem import malloci2007

    z = min(int(charge), 2)
    spec = malloci2007.spectra()
    E = None
    rows = []
    for name in MALLOCI_AVERAGE_MOLECULES:
        e, sig = spec[name]["sigma"][z]
        if E is None:
            E = e
        rows.append(np.interp(E, e, sig / spec[name]["nc"]))
    return E, np.mean(rows, axis=0)


def sigma_malloci_average(nc, charge, energy_ev) -> np.ndarray:
    """Berne+22's cross section [cm^2]: N_C x the Malloci+07 average per C of ``MALLOCI_AVERAGE_MOLECULES`` at the
    state's charge (Z >= +2: the dication) within ``MALLOCI_AVERAGE_RANGE_EV``, Li & Draine outside."""
    E = np.asarray(energy_ev, dtype=float)
    lo, hi = MALLOCI_AVERAGE_RANGE_EV
    inside = (E >= lo) & (E <= hi)
    out = sigma_li_draine(nc, charge, E)
    if inside.any():
        em, per_c = _malloci_per_carbon(max(-1, min(int(charge), 2)))
        out[inside] = nc * np.interp(E[inside], em, per_c)
    return out


def sigma_malloci_molecule(name, charge, energy_ev, nc=None) -> np.ndarray:
    """Malloci+07 cross section [cm^2] of molecule ``name`` at ``charge``, times nc / N_C(name) if ``nc`` is given; zero
    outside 0-30 eV. A charge Malloci did not compute (or whose served file is ``malloci2007.INCONSISTENT``) takes the
    nearest computed charge of the same molecule."""
    from pycalima.pahchem import malloci2007

    spec = malloci2007.spectra()[name]
    z = min(spec["sigma"], key=lambda q: (abs(q - int(charge)), -q))
    e, s = spec["sigma"][z]
    scale = 1.0 if nc is None else nc / spec["nc"]
    return scale * np.interp(np.asarray(energy_ev, dtype=float), e, s, left=0.0, right=0.0)


#: ``Params.nir_ions``: the ions' absorption below 1.8 eV (clean-up topic 8, J1; the user's D6, final 2026-12-22). "octopus":
#: the UV model's own (the default); "dl07": DL07's Mattioda-based near-IR law below NIR_DL07_EV (``sigma_nir_dl07``);
#: "cut_1p1": none below NIR_CUT_EV, where no ion of N_C <= 24 is measured (Mattioda+05's Ar-matrix range starts at
#: 0.7-2.5 um, its tables at 1.12 eV). Neutrals keep the model's under every choice. The two opt-ins are brackets.
#: What the lab says over 1.12-1.80 eV (topic 8 literature check, f per ion): coronene+ f ~ 1e-2 (range 6e-3 to 3e-2; Ne
#: and Ar matrices agree at 5-6e-3, Ehrenfreund+92 Table 3 and Mattioda+05, and a gas-phase cross section at 457 nm,
#: Useli-Bacchitta+10, is within 1.5x of the Ne one), so "octopus" (6.1e-2) is 2-10x high there and "dl07" (1.2e-2)
#: inside; pyrene+ ~8e-3 (4e-3 to 1.5e-2), "octopus" 1.4e-2 at the top, "dl07" 8.2e-3 inside. C40-C50 ions are measured
#: over 0.50-1.80 eV only: 0.03-0.26 (Mattioda+05, lower limits: their ion counts are upper limits), with "octopus"
#: (C42+ 0.23) inside and "dl07" (C42+ 0.026) 1.1-2.5x below the C40-C44 values (0.028-0.063). Over 1.12-1.80 eV C42+
#: has 0.17 ("octopus") and 0.022 ("dl07"). Neither law fits every size
NIR_IONS = ("octopus", "dl07", "cut_1p1")
NIR_DL07_EV, NIR_CUT_EV = 1.8, 1.12
#: DL07 Table 1 (p. 6), the Drude terms of their eq. 1 (p. 7, summed over j = 1-25 at every wavelength) that reach below
#: 1.8 eV for ions: (lambda_j [um], gamma_j, sigma_int,j [cm per C]): the sigma-sigma* and pi-pi* bands' wings (j = 1, 2;
#: topic 8 review L7: ~2e-20 cm^2 per C at 1 um, as large as the eq. 2 continuum) and the cations' near-IR bands (j = 3,
#: 4). The negative j = 5 term at 1.905 um is dropped, as DL07 allow (p. 7: "negligible" except for T_eff <~ 1500 K stars
#: or T >~ 1500 K PAHs)
NIR_DL07_DRUDE = ((0.0722, 0.195, 7.97e7 * 1e-20), (0.2175, 0.217, 1.23e7 * 1e-20),
                  (1.050, 0.055, 2.0e4 * 1e-20), (1.260, 0.11, 0.078 * 1e-20))


def sigma_nir_dl07(nc, energy_ev) -> np.ndarray:
    """DL07's near-IR absorption of PAH ions [cm^2]: N_C x (their eq. 2 continuum, 3.5e-19 x 10^(-1.45/x) exp(-0.1 x^2),
    x = 1/(lambda/um), plus the Drude terms of NIR_DL07_DRUDE in their eq. 1), from Mattioda+05a. Not included: the
    Li & Draine 01 visible continuum with its ion cutoff (LD01 eqs. 5-11), which DL07 keep under these terms; here the UV
    model's own bands stand for it above NIR_DL07_EV only."""
    lam = 1.239841984 / np.maximum(np.asarray(energy_ev, dtype=float), 1e-6)          # um
    x = 1.0 / lam
    out = 3.5e-19 * 10.0 ** (-1.45 / x) * np.exp(-0.1 * x**2)
    for lj, g, s_int in NIR_DL07_DRUDE:
        out = out + (2.0 / np.pi) * g * lj * 1e-4 * s_int / ((lam / lj - lj / lam) ** 2 + g**2)
    return nc * out


def sigma_uv(nc, charge, energy_ev, model="octopus_library") -> np.ndarray:
    """The UV absorption cross section [cm^2] of ``model`` (``UV_CROSS_SECTIONS``; ``Params.uv_cross_section``). A name that carries
    its anchor file's fingerprint (``uv_model_key``: ``octopus_library@<hash>``, as the basis workers receive it) is accepted,
    and a "+nir_<choice>" suffix (``uv_model_key``'s ``nir_ions``) replaces the ions' absorption below 1.8 eV (NIR_IONS)."""
    model, _, nir = str(model).partition("+nir_")
    model = model.split("@")[0]
    if model == "malloci_average":
        sigma = sigma_malloci_average(nc, charge, energy_ev)
    elif model == "li_draine":
        sigma = sigma_li_draine(nc, charge, energy_ev)
    elif model in UV_CROSS_SECTIONS:
        from pycalima.pahchem import uvlib
        sigma = uvlib.sigma_library(nc, charge, energy_ev, positions="tdlda" if "tdlda" in model else "shifted",
                                    structure="compact" if "compact" in model else "mixed")
    else:
        raise ValueError(f"uv_cross_section must be one of {UV_CROSS_SECTIONS}, not {model!r}")
    if not nir or nir == "octopus" or charge == 0:
        return sigma
    E = np.asarray(energy_ev, dtype=float)
    if nir == "dl07":
        return np.where(E < NIR_DL07_EV, sigma_nir_dl07(nc, E), sigma)
    if nir == "cut_1p1":
        return np.where(E < NIR_CUT_EV, 0.0, sigma)
    raise ValueError(f"nir_ions must be one of {NIR_IONS}, not {nir!r}")


def uv_model_key(model, nir_ions="octopus") -> str:
    """``model`` as it enters cache keys: the name, for ``octopus_library*`` the anchor file's fingerprint too, and
    "+nir_<nir_ions>" unless ``nir_ions`` is "octopus" (``sigma_uv``; clean-up topic 8, J1)."""
    if nir_ions not in NIR_IONS:
        raise ValueError(f"nir_ions must be one of {NIR_IONS}, not {nir_ions!r}")
    if str(model).startswith("octopus_library"):
        from pycalima.pahchem import uvlib
        model = f"{model}@{uvlib.fingerprint()}"
    return model if nir_ions == "octopus" else f"{model}+nir_{nir_ions}"


def yield_jochims1996(energy_ev, ip_ev) -> np.ndarray:
    """Linear rise from IP to unity at IP + 9.2 eV (Jochims et al. 1996, eqs. 4-5, p. 1007): measured on six neutrals of
    C6-C18 (benzene to benz[a]anthracene, 5-25 eV); its extension to >= 50 C is the authors' conjecture (p. 1009), and
    pahchem applies it to cations, anions and every charge beyond."""
    return np.clip((np.asarray(energy_ev, dtype=float) - ip_ev) / 9.2, 0.0, 1.0)


def yield_wenzel2020(energy_ev, ip_ev, nc, alpha=0.3) -> np.ndarray:
    """Cation -> dication yield of Wenzel et al. (2020), eqs. 4-5.

    Zero below IP2, a linear rise to the plateau alpha = 0.3 at 11.3 eV, flat
    to 12.9 eV, a linear rise to beta(N_C) at 15 eV, then flat; beta =
    0.59 + 8.1e-3 N_C (32 <= N_C < 50), 1 above. Fitted to their SOLEIL
    yields of C30H14+ to C48H20+ and stated for N_C >= 32 (extendable to ~100,
    their conclusions); undefined for IP2 >= 11.3 eV. Both raise. The paper applies it at
    the measured appearance energy AE2+ (``ip_ev`` here: the molecule's IP(+1 -> +2)).
    """
    if nc < 32:
        raise ValueError(f"Wenzel+20 eq. 5 is stated for N_C >= 32, not {nc}")
    if ip_ev >= 11.3:
        raise ValueError(f"Wenzel+20 eq. 4 needs IP2 < 11.3 eV, not {ip_ev}")
    E = np.asarray(energy_ev, dtype=float)
    beta = 1.0 if nc >= 50 else 0.59 + 8.1e-3 * nc
    return np.select([E < ip_ev, E < 11.3, E < 12.9, E < 15.0],
                     [0.0, alpha * (E - ip_ev) / (11.3 - ip_ev), alpha,
                      alpha + (beta - alpha) * (E - 12.9) / 2.1], beta)


#: u_c of ``yield_coulomb_window``: the fractional depth at which a Coulomb-bound photoelectron autoionises as often as
#: the ion relaxes. The window yield reproduces the lowest measured cation yield, C30H14+ 0.83 at 15 eV (Wenzel+20,
#: AE2+ 10.2 eV, B from population.LADDER_STEP_FIT), less its 21 % calibration error, 0.66: every shortfall at Z = +1
#: (fragmentation too) taken as the window's, so the largest u_c the cation data allow, and the bound. One calibration
#: point; the window has no published validation (opt-in, a bound). 0.357 since clean-up topic 3 (B1, LADDER_STEP_FIT
#: refitted on DFT steps: 3.510 eV at N_C 30 instead of 3.551); 0.354 before. It applies under every
#: ``Params.threshold_calibration``, "measured_v1" included, so "measured_v1" with ``coulomb_escape="window"`` is not
#: bitwise to before topic 3 (its thresholds are; R5)
ESCAPE_DEPTH = 0.357


def _window_moments(u_c, n=64):
    """(I1, I2) = int_0^1 (1 - u) p(u) du and int_0^1 u (1 - u) p(u) du, p(u) = 1 / (1 + (u_c / u)^1.5)."""
    if not u_c >= 0.0:
        raise ValueError(f"u_c must be >= 0 (inf: WD01's y2), not {u_c}")
    if np.isinf(u_c):
        return 0.0, 0.0
    x, w = np.polynomial.legendre.leggauss(n)
    u = 0.5 * (x + 1.0)
    p = 1.0 / (1.0 + (u_c / u) ** 1.5)
    return 0.5 * float(np.sum(w * (1.0 - u) * p)), 0.5 * float(np.sum(w * u * (1.0 - u) * p))


def yield_coulomb_window(energy_ev, ip_ev, depth_ev, u_c=ESCAPE_DEPTH) -> np.ndarray:
    """Escape fraction of the photoelectrons of a positive ion whose Coulomb field binds the slow ones.

    WD01's parabolic distribution of the electron's energy at infinity, 6 (E' + D)(E_h - E') / (E_h + D)^3 on
    [-D, E_h] (their eq. 10 with E_low = -(Z+1) e^2/a), E_h = E - IP and D = ``depth_ev``, (Z+1) times the ion's IP
    step per charge (e^2/C, its capacitance). Electrons above 0 escape: WD01's y2 = E_h^2 (E_h + 3D) / (E_h + D)^3. Those
    below sit in Coulomb-bound (superexcited) states at fractional depth u = -E'/D, whose orbits reach a/u and return to
    the molecule at a rate ~ u^1.5 that does not fall with Z at fixed u; each autoionises with p(u) = 1 / (1 + (u_c/u)^1.5)
    against its relaxation into vibrations, adding (6 D^2 / (E_h + D)^3)(E_h I1 + D I2) (``_window_moments``). u_c = inf
    is WD01's y2 (no bound electron escapes), u_c = 0 unit yield. The yield is a function of E_h / D alone: 6 I2(u_c) at
    threshold (0.57 at ``ESCAPE_DEPTH``, every electron bound), a dip of the parabola to 0.55 at E_h = 0.14 D, 0.73 at
    E_h = D, 1 far above. Zero below IP. docs/physics/pah-photophysics/photoionisation.md.
    """
    E = np.asarray(energy_ev, dtype=float)
    eh = np.maximum(E - ip_ev, 0.0)
    d3 = (eh + depth_ev) ** 3
    i1, i2 = _window_moments(u_c)
    y = (eh**2 * (eh + 3.0 * depth_ev) + 6.0 * depth_ev**2 * (eh * i1 + depth_ev * i2)) / d3
    # in [0, 1] by construction (I1 <= 1/2, I2 <= 1/6, the u_c = 0 sum is (E_h + D)^3); round-off strays by <= 4.4e-16
    if not np.all(np.isfinite(y)) or np.any(y > 1.0 + 1e-12) or np.any(y < -1e-12):
        raise ValueError(f"Coulomb-window yield outside [0, 1] beyond round-off: {y.min():.17g} .. {y.max():.17g}")
    return np.where(E > ip_ev, np.clip(y, 0.0, 1.0), 0.0)


#: ``double_fraction``: P2 = DOUBLE_MAX x^2 / (x^2 + DOUBLE_HALF_EV^2), x = E - IP(Z) - IP(Z+1) [eV], the knock-out rise
#: near threshold (exponent ~2, Hartman+13 Table I). The measured shares (DOUBLE_SHARE_POINTS) disagree with each other
#: (clean-up topic 3, F-1): Hartman+13's coronene and pentacene parent-ion ratios, lower limits (their dications fragment
#: before detection), lie above Baral+16's C60+ and below Kafle+08's C60 from x ~ 26 eV. The curve meets the coronene
#: limits (within 0.01 at x = 5-30 eV), is 1.04-1.6x Baral's at x = 35-110 eV, and below pentacene's limits (2.3x at
#: x = 10 eV) and Kafle's above x ~ 26 eV (0.5x at 60-100 eV). A fit to Baral alone, (0.255, 37 eV), within 13 % of
#: it, falls 0.03-0.05 below the coronene limits at x = 10-30 eV, so it was not adopted (decision D5). Nothing is
#: measured above +1, and the same curve is taken at every charge. docs/physics/pah-photophysics/photoionisation.md
DOUBLE_MAX, DOUBLE_HALF_EV = 0.25, 22.0
#: (source, x [eV], double / (single + double), kind): the measured shares behind DOUBLE_MAX and DOUBLE_HALF_EV.
#: "lower" are lower limits (parent ions only). Read off the figures at 300-400 dpi (+-0.005 for Hartman, +-3 Mb on
#: Kafle's cross sections); Baral's from the tables, +-24 %. x: Hartman above their E2+ (Table I: coronene 18.8,
#: pentacene 18.62 eV); Kafle above IP(C60) + IP(C60+) = 7.58 + 11.35 eV; Baral above their 30.2 eV threshold (Fig. 5).
DOUBLE_SHARE_POINTS = (
    # Hartman+13 PRA 87 063403, Fig. 8 (p. 063403-4): coronene, doubly to all charged parent ions R_t
    *(("hartman13 coronene Fig. 8", x, v, "lower") for x, v in ((5.0, 0.012), (10.0, 0.045), (15.0, 0.076),
                                                                (20.0, 0.108), (25.0, 0.134), (30.0, 0.155))),
    # Hartman+13 Fig. 9 curve (4) (p. 063403-5): pentacene R_s, as R_s / (1 + R_s)
    *(("hartman13 pentacene Fig. 9", x, rs / (1.0 + rs), "lower") for x, rs in ((10.0, 0.11), (20.0, 0.19), (30.0, 0.24),
                                                                               (50.0, 0.31), (100.0, 0.315), (150.0, 0.34),
                                                                               (200.0, 0.39))),
    # Kafle+08 JPSJ 77 014302, Fig. 2 (p. 014302-3): C60, sigma(2+) / (sigma(+) + sigma(2+)), every charge-2 product;
    # sigma(2+) 24.8 Mb at 50 eV from the text (p. 014302-3)
    *(("kafle08 C60 Fig. 2", e - 18.93, s2 / (s1 + s2), "all") for e, s1, s2 in (
        (30.0, 215.0, 9.0), (35.0, 168.0, 13.0), (40.0, 129.0, 17.0), (45.0, 108.0, 21.0), (50.0, 86.0, 24.8),
        (60.0, 42.0, 21.0), (80.0, 20.0, 13.5), (100.0, 11.0, 9.5), (120.0, 8.0, 8.0))),
    # Baral+16 ("Photoionization and photofragmentation of the C60+ molecular ion"), Appendix Tables I-III: C60+, double (C60 3+ and its C2-loss products)
    # over single (C60 2+ of Table I plus Table II) and double
    *(("baral16 C60+ Tables I-III", e - 30.2, d / (s + d), "all") for e, s, d in (
        (35.0, 301.21, 2.63), (65.0, 101.6, 12.9), (75.0, 75.4, 13.28), (90.0, 46.69, 11.12), (105.0, 36.34, 10.35),
        (120.0, 27.9, 7.71), (140.0, 21.25, 5.41))),
)


def double_fraction(energy_ev, dip_ev, p_max=DOUBLE_MAX, x_half_ev=DOUBLE_HALF_EV) -> np.ndarray:
    """Share of the photoionisations at ``energy_ev`` that remove two electrons, above the double-ionisation threshold
    ``dip_ev`` (IP(Z) + IP(Z+1)); zero below it."""
    x = np.clip(np.asarray(energy_ev, dtype=float) - dip_ev, 0.0, None)
    return p_max * x**2 / (x**2 + x_half_ev**2)


#: hc [eV um]: Le Page+01 eq. 14 takes every energy in um^-1
EV_UM = 1.239842


def yield_lepage2001(energy_ev, ip_ev, ip_coronene_ev=7.02, form="montillaud13") -> np.ndarray:
    """Y = 0.8 exp{-b [c (E - d)]^4}, c = (d - IP_cor)/(d - IP); zero below IP.

    ``form="montillaud13"``: Montillaud et al. (2013) eq. 1, E in eV with
    d = 14.89 eV and b = 0.00128. ``form="lepage01"``: Le Page et al. (2001)
    eq. 14 as printed, with every energy in um^-1 (d = 12 um^-1 = 14.88 eV,
    b = 0.00128 um^4). Montillaud's transcription kept b while converting d
    to eV, which lowers Y by ~9x at 7.5 eV and ~1.5x at 10 eV (method card
    lepage01.toml, yield_unit_discrepancy).

    Fitted below 13.6 eV only. The quartic is symmetric about d, so above d
    the expression falls back to zero; ``population._yield`` replaces it
    there by a ramp to unity. Both models take the eV form (``Params.yield_model="lepage"``; clean-up topic 3, C2);
    the printed form serves the Le Page+01 reproduction (``lepage01``).

    Coronene (IP 7.29 eV) against Verstraete+90's yields (as Jochims+96 quote them): 0.1, 0.625, 0.78 at 8.9, 11
    and 13.6 eV; with coronene as its own reference (c = 1) the printed form gives 0.40, 0.71, 0.80, Montillaud's eV form
    0.15, 0.60, 0.80 (the eV form fits). With ``ip_coronene_ev`` 7.02 (Le Page's) and IP 7.29, c = 1.036: 0.36, 0.70,
    0.80 and 0.12, 0.57, 0.80. At its threshold the law starts at 0.8 exp[-b (d - IP_cor)^4]: 0.0059 in the eV form,
    0.101 printed.
    """
    E = np.asarray(energy_ev, dtype=float)
    if form == "montillaud13":
        x, ip, ip_cor, d = E, ip_ev, ip_coronene_ev, 14.89
    elif form == "lepage01":
        x, ip, ip_cor, d = E / EV_UM, ip_ev / EV_UM, ip_coronene_ev / EV_UM, 12.0
    else:
        raise ValueError(f"form must be 'montillaud13' or 'lepage01', not {form!r}")
    c = (d - ip_cor) / (d - ip)
    return np.where(E >= ip_ev, 0.8 * np.exp(-0.00128 * (c * (x - d)) ** 4), 0.0)


def ionisation_rate(field, sigma_cm2, yield_, energy_ev) -> float:
    """k_ion = int sigma Y F dE [s^-1]."""
    return field.photon_rate(np.asarray(sigma_cm2) * np.asarray(yield_), energy_ev)


#: mean share of E - IP carried by the photoelectron for Z >= 0: Berné+22 (App. C.4), 0.46 +- 0.06, the unweighted
#: average over 7.3 (the IP) to 10.5 eV of the coronene photoelectron spectra of Bréchignac+14 (their Fig. 2, every
#: electron below 4.7 eV collected); 0.5 is the classical value (V90, BT94). Coronene is the only measurement in the
#: library's size range; the nine C13-C20 molecules of Hrodmarsson+25 give 0.58-0.76 over the same excess window
#: (docs/physics/pah-photophysics/open-questions.md)
PHOTOELECTRON_PARTITION = 0.46


#: (hv [eV], <E_k>/(hv - IP)) above 13.6 eV: the shares of 8 PAHs (C13-C20) in the Hrodmarsson+25 (A&A 698, A202)
#: photoelectron matrices (Zenodo 10.5281/zenodo.15271348, deposited by Verstraete et al.; their 7-22 eV SOLEIL
#: data; ``pahchem.hrodmarsson2025``), Phenanthrene left out (``DEPLETED``), as the paper leaves it out of its mean eKER
#: (Fig. A.1 caption). Per molecule the median over hv +- 0.25 eV, as tests/test_pahchem_hrodmarsson2025.py reduces them
#: (re-measured at clean-up topic 10): 0.45-0.52 at 13.6, 0.47-0.52 at 15, 0.54-0.60 at 18, 0.56-0.61 at 20,
#: 0.55-0.60 at 21.9 eV. The median over the eight (0.487, 0.503, 0.565, 0.577, 0.574) matches the nodes above 13.6 eV
#: to <= 0.013 (the test holds 0.02); the 13.6 eV node is set to 0.46 to join PHOTOELECTRON_PARTITION (the data give
#: 0.49). The nodes follow the measured matrices, not the paper's linear fit <KE> = 0.55 (hv - 7.74 eV): that is a
#: least-squares fit over all their photon energies (Fig. 5) with "significant dispersion" (their Sect. 3.4, Figs.
#: A.3-A.4), and gives ~0.55 at 13.6 eV against the matrices' 0.45-0.52
PARTITION_NODES = ((13.6, 0.46), (15.0, 0.49), (18.0, 0.56), (20.0, 0.58), (21.9, 0.58))

#: (excess hv - IE [eV], <E_k>/(hv - IE)) below 13.6 eV for the opt-in partition "hrodmarsson25"
#: (``Params.photoelectron_partition``): the mean over the nine C13-C20 molecules of Hrodmarsson+25,
#: ``hrodmarsson2025.share_by_excess`` (bins of +-0.12 eV about each node, to 3 decimals; the test checks the table
#: against the reduction). Held at its end values outside 0.5-6 eV. No size trend at fixed excess over C13-C20; coronene's
#: 0.46 (PHOTOELECTRON_PARTITION) lies 0.12 below all nine over 7.3-10.5 eV, and is the only measurement in the library's
#: size range (clean-up topic 3, decision D3: the constant stays the default)
PARTITION_EXCESS = ((0.5, 0.86), (1.0, 0.777), (1.5, 0.737), (2.0, 0.678), (3.0, 0.65), (4.0, 0.565), (5.0, 0.53),
                    (6.0, 0.483))


def photoelectron_energy(energy_ev, threshold_ev, partition=PHOTOELECTRON_PARTITION, reference_ev=None):
    """(<E_k>, E_int) [eV] of the photoelectron and of the ion after an ionisation at ``energy_ev``.

    - E <= 13.6 eV: <E_k> = ``partition`` (E - threshold); with ``partition = "hrodmarsson25"`` (opt-in) the share at
      that excess, ``PARTITION_EXCESS``.
    - 13.6-21.9 eV: the measured share (``PARTITION_NODES``, scaled by s / 0.46 so that the two join, s the share just
      below 13.6 eV: ``partition``, or ``PARTITION_EXCESS`` at the excess 13.6 - reference).
    - Above 21.9 eV: the ion keeps the internal energy it has at 21.9 eV (the hole energy, ~6 eV for these
      PAHs), and the electron takes the rest, E - threshold - E_int. No photoelectron spectra of PAHs exist
      above 22 eV; this is the molecular limit (KE = hv - binding energy), not the solid-state WDB06 parabola.

    Zero below the threshold. A share above 1 is capped (the electron cannot take more than the excess).

    The shares were measured on neutrals, at photon energies. ``reference_ev`` (the molecule's neutral IP) reads them
    for a state of another threshold at E - (threshold - reference): every occupied level of a PAH moves alike with its
    charge (Octopus LDA ladders of C24-C216, -1 to +2: one shift to +-0.05 eV from the HOMO to > 16 eV below it), so its
    holes at a given excess are its neutral's, the hole above included. None (this function's default): at E itself,
    the photon reference; ``population`` passes the neutral IP (``Params.photoelectron_reference`` "neutral", its
    default).
    """
    E = np.asarray(energy_ev, dtype=float)
    excess = np.clip(E - threshold_ev, 0.0, None)
    ref = threshold_ev if reference_ev is None else reference_ev
    E = E - (threshold_ev - ref)                       # the photon energy at which the neutral sees this excess
    e_n, f_n = np.array(PARTITION_NODES).T
    if isinstance(partition, str):
        if partition != "hrodmarsson25":
            raise ValueError(f"partition must be a float or 'hrodmarsson25', not {partition!r}")
        x_n, s_n = np.array(PARTITION_EXCESS).T
        below = np.interp(excess, x_n, s_n)
        scale = float(np.interp(max(e_n[0] - ref, 0.0), x_n, s_n)) / PHOTOELECTRON_PARTITION
    else:
        below, scale = partition, partition / PHOTOELECTRON_PARTITION
    share = np.minimum(np.where(E <= e_n[0], below, scale * np.interp(E, e_n, f_n)), 1.0)
    e_int_top = (1.0 - min(scale * f_n[-1], 1.0)) * max(e_n[-1] - ref, 0.0)
    e_int = np.where(E <= e_n[-1], (1.0 - share) * excess, np.minimum(e_int_top, excess))
    return excess - e_int, e_int


def photoelectron_power(field, sigma_cm2, yield_, energy_ev, threshold_ev, partition=PHOTOELECTRON_PARTITION,
                        electron_energy_ev=None) -> float:
    """Kinetic energy given to the gas by photoelectrons, int sigma Y F <E_k> dE [eV s^-1].

    The same sigma, yield and threshold as ``ionisation_rate``, so the heating and the charge balance share
    one rate. <E_k> is ``photoelectron_energy``'s at ``partition`` (the share of the excess below 13.6 eV, 1 if the
    electron takes all of it; the measured nodes above, and the hole energy held above 21.9 eV), at the photon
    reference, unless ``electron_energy_ev`` gives the mean energy per event on ``energy_ev`` directly (e.g.
    ``population.electron_energy``). Until clean-up topic 3 (A5) the default was ``partition`` (E - threshold) at every
    energy, without the nodes or the hole cap; below 13.6 eV the two agree.
    """
    E = np.asarray(energy_ev, dtype=float)
    if electron_energy_ev is None:
        ek = photoelectron_energy(E, threshold_ev, partition)[0]
    else:
        ek = np.asarray(electron_energy_ev, dtype=float)
    return field.photon_rate(np.asarray(sigma_cm2) * np.asarray(yield_) * ek, E)


def heating_spectrum(field, sigma_cm2, yield_, energy_ev) -> np.ndarray:
    """h(E) = sigma (1 - Y) F [s^-1 eV^-1]: absorptions that heat, per photon energy."""
    return np.asarray(sigma_cm2) * (1.0 - np.asarray(yield_)) * field.flux_on(energy_ev)
