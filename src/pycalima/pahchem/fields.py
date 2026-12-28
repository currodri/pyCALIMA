"""Radiation fields for pahchem, with one G0 convention.

A ``RadiationField`` is the 4 pi-integrated photon flux per unit photon
energy, F(E) = 4 pi J_E / E [photons cm^-2 s^-1 eV^-1], on an energy grid in
eV. Every rate in pahchem is an integral of sigma(E) F(E).

G0 is always the Habing normalisation: G0 = int_6^13.6 E F(E) dE / 1.6e-3 erg
cm^-2 s^-1. With it, the Draine (1978) field has G0 = 1.67 and the Mathis et
al. (1983) field 1.13.

- Habing's (1968) band was 912-2400 A (5.17-13.6 eV); 6-13.6 eV is the later
  convention used here. The Draine field's G0 depends on the band: 1.675 on
  6-13.6 eV, 1.62 on 6.2-13.6, 1.89 on 5.17-13.6 (the "1.69-1.71" in
  circulation matches none of them).
- G0 does not count 5-6 eV, which holds 15-39 % of the absorptions above 5 eV
  depending on the shape, so the absorption at fixed G0 varies by up to ~1.4x
  with the shape (clean-up topic 2, check c01). (pyCALIMA's other modules use at least five G0
definitions; see docs/physics/radiation.md. This module does not.) A field with
no flux in that band (X-rays only) is scaled by its whole energy flux in the same
unit instead (``RadiationField.intensity``).

Below 5 eV the interstellar field is old-star light, which G0 does not measure
and which does not scale with it: Draine's (1978) fit is a far-UV fit, and
Meudon PDR adds a separate, unscaled stellar component to its FUV field (as
Cloudy's ``table Draine`` stops at 5 eV). ``old_stars`` is that component, the
three diluted blackbodies of Mathis, Mezger & Panagia (1983) below their
5.04 eV break; ``draine1978(old_stars=...)`` and ``mathis1983(fixed_optical=True)``
add it unscaled to a G0-scaled far UV.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pycalima import _paths

HABING_FLUX = 1.6e-3            # erg cm^-2 s^-1 between 6 and 13.6 eV (Habing 1968: 912-2400 A; c u = 1.59e-3)
EV_ERG = 1.602176634e-12
HC_EV_NM = 1239.84193
LYMAN_EV = 13.6
#: lowest energy of Draine's (1978) far-UV fit as used here [eV]; below it the fit does not apply
DRAINE_E_MIN_EV = 5.0
#: Mathis, Mezger & Panagia (1983): power laws above this energy, diluted blackbodies (old stars) below [eV]
MMP83_BREAK_EV = 5.04
#: the old-star light of Mathis, Mezger & Panagia (1983, A&A 128, 212; p. 213, section 2.1): ((T [K], W), ...), the
#: dilution factors W of their three blackbodies, I_nu = sum W B_nu(T). MMP83's final set adds the 3000 K component to
#: that of their Paper I and lowers the 4000 K one from W = 1.65e-13 to 1.00e-13. pahchem took the shared
#: ``models.tools.radiation_fields.Mathis83_radiation_field`` until clean-up topic 2 (2026-12-13), which keeps Paper I's
#: 1.65e-13 with MMP83's 3000 K term (a mix matching no source; it is left as it is there, other modules use it):
#: 0.61x its 4000 K term, 13-19 % less flux at 0.5-2.5 eV, nothing above 5.04 eV changes
MMP83_OLD_STARS = ((7500.0, 1.0e-14), (4000.0, 1.00e-13), (3000.0, 4.0e-13))


@dataclass(frozen=True, eq=False)
class RadiationField:
    """Photon flux F(E) [photons cm^-2 s^-1 eV^-1] on ``energy_ev``.

    ``parts``: ((RadiationField, w), ...) when the field is the sum of w x each of them (``population._unit_field``,
    "sum"). Its ``flux_on``, and so every rate in it, is then the sum of the parts' (``flux_on``).

    ``lines``: True for a line spectrum (``cr_uv.field``), whose zeros between its outermost photons are its own values,
    not band edges (``flux_on``; clean-up topic 7, J3)."""

    energy_ev: np.ndarray = field(repr=False)
    photon_flux: np.ndarray = field(repr=False)
    name: str = ""
    parts: tuple = field(default=(), repr=False)
    lines: bool = field(default=False, repr=False)

    def __post_init__(self):
        E = np.asarray(self.energy_ev, dtype=float)
        if E.ndim != 1 or E.size < 2 or np.any(np.diff(E) <= 0):
            raise ValueError("energy_ev must be a strictly increasing 1-D grid")
        if np.shape(self.photon_flux) != E.shape or np.any(np.asarray(self.photon_flux) < 0):
            raise ValueError("photon_flux must be non-negative, one value per energy")

    def g0(self) -> float:
        """Habing G0 of this field."""
        m = (self.energy_ev > 6.0) & (self.energy_ev < LYMAN_EV)
        E = np.concatenate([[6.0], self.energy_ev[m], [LYMAN_EV]])      # whole band, also on a coarse grid
        return float(np.trapezoid(E * self.flux_on(E), E) * EV_ERG / HABING_FLUX)

    def intensity(self) -> float:
        """The scale ``scaled`` sets: the Habing G0, or for a field with no flux at 6-13.6 eV (X-rays only, the far and
        extreme UV absorbed on the way) its whole energy flux in the same unit, int E F dE / 1.6e-3 erg cm^-2 s^-1."""
        g = self.g0()
        if g > 0.0:
            return g
        return float(np.trapezoid(self.energy_ev * self.photon_flux, self.energy_ev) * EV_ERG / HABING_FLUX)

    def scaled(self, g0: float) -> "RadiationField":
        """The same spectral shape with Habing G0 = ``g0`` (``intensity`` = g0 for a field with no far UV)."""
        k = g0 / self.intensity()
        return RadiationField(self.energy_ev, self.photon_flux * k, f"{self.name} (G0={g0:g})",
                              tuple((f, w * k) for f, w in self.parts), self.lines)

    def flux_at(self, energy_ev) -> np.ndarray:
        """F at arbitrary energies: log-linear interpolation, zero outside."""
        E = np.asarray(energy_ev, dtype=float)
        with np.errstate(divide="ignore"):
            logF = np.log(self.photon_flux)
        out = np.exp(np.interp(E, self.energy_ev, logF, left=-np.inf, right=-np.inf))
        return np.where(np.isfinite(out), out, 0.0)

    def flux_on(self, energy_ev) -> np.ndarray:
        """F on the grid ``energy_ev`` for the trapezoid rule there: ``flux_at``, except at a node next to a cut of the
        field, a cell with the field at one end and none at the other. There the value is scaled so that the trapezoid
        takes the cut integrand: the cell holds the field only up to its edge, by the trapezoid on that part.

        - A band edge on the node itself contributes nothing from the cell beyond, so the node keeps only its half-cell
          inside the band.
        - An edge inside the cell is taken with the node's sigma.

        Before 2026-11-29 the trapezoid took the field to fall linearly to zero across the cell beyond. That counted
        half a cell too many photons at each band edge: +0.06-1.2 % of an RT group's photons in the far UV, +4-6 % at
        15.2-24.59 eV, whose 15.2 eV node has a 0.32 eV cell below it. Exact for a flat field; a field's interior is
        unchanged.

        A summed field (``parts``) takes the sum of its parts' w x ``flux_on``: two parts that abut each keep their own
        half cell at the node they share, so its rates (linear in F) are the sums of its parts'. From PR #41 to the
        summed-field fix (both 2026-11-29) it took the rule above on its own spectrum, which holds the mean of the two
        sides there, under the whole node's weight: wrong where the two cells differ, -1.8 % of the photons of two
        nu^-1 groups that meet at 15.2 eV (cells of 0.32 and 0.02 eV), +1.6 % for nu^-12 ones.

        In a line spectrum (``lines``) only the field's outer edges are cuts. A zero inside it (between the lines of
        ``cr_uv.field``) is the field's own value, which its trapezoid takes as it is; until clean-up topic 7 (J3) the
        nodes next to each such zero kept half their cell, and the CR-induced field lost 8.6 % of its photons on E_PH (2034 against 2225
        photons cm^-2 s^-1 at zeta(H2) = 1e-17), 16 % on a 0.01 eV grid."""
        if self.parts:
            return sum(w * f.flux_on(energy_ev) for f, w in self.parts)
        E = np.asarray(energy_ev, dtype=float)
        F = self.flux_at(E)
        if E.ndim != 1 or E.size < 2:
            return F
        pos = F > 0.0
        cuts = np.nonzero(pos[:-1] != pos[1:])[0]
        if not cuts.size:
            return F
        h = np.diff(E)
        w = np.zeros(E.size)
        w[:-1] += 0.5 * h
        w[1:] += 0.5 * h
        new = w.copy()
        fe, ff = self.energy_ev, self.photon_flux
        lit = fe[ff > 0.0] if self.lines else fe[:0]
        for c in cuts:
            k, m = (c, c + 1) if pos[c] else (c + 1, c)              # the node inside the field, the node beyond
            lo, hi = min(E[k], E[m]), max(E[k], E[m])
            if lit.size and lo >= lit[0] and hi <= lit[-1]:
                continue                                            # a gap inside the spectrum, not a band edge
            inside = np.nonzero((fe >= lo) & (fe <= hi) & (ff > 0.0))[0]
            if not inside.size:
                continue
            j = inside[-1] if m > k else inside[0]                  # the field's own edge, between the two nodes
            d = abs(fe[j] - E[k])
            new[k] += 0.5 * d * (1.0 + ff[j] / F[k]) - 0.5 * h[c]
        return np.where(w > 0.0, F * np.maximum(new, 0.0) / np.where(w > 0.0, w, 1.0), F)

    def photon_rate(self, sigma_cm2, energy_ev=None) -> float:
        """int sigma(E) F(E) dE [s^-1], for sigma given on ``energy_ev``
        (default: this field's grid)."""
        E = self.energy_ev if energy_ev is None else np.asarray(energy_ev, dtype=float)
        return float(np.trapezoid(np.asarray(sigma_cm2) * self.flux_on(E), E))


#: flat-F_nu equivalent of Habing G0 = 1, 1.6e-3 erg cm^-2 s^-1 over 6-13.6 eV [erg cm^-2 s^-1 Hz^-1] (Peeters+24 App. A)
HABING_FNU = 8.7e-19
H_EV_S = 4.135667696e-15


def fnu_g0_ratio(field, lam_angstrom=(1027.0, 1040.0), smooth_ev=0.15):
    """F_nu at ``lam_angstrom`` (mean over the lines) of ``field`` per unit Habing G0, over ``HABING_FNU``.

    A G0 defined as F_nu(lambda) / 8.7e-19, as Peeters+24 measure it from the
    O I 1.129 / 1.317 um fluorescence pumped at 1027 / 1040 A, equals this
    ratio times the Habing G0 of the same field. F_nu is the median within
    +-``smooth_ev`` of each line, to smooth over model-atmosphere line structure.
    """
    out = []
    for lam in lam_angstrom:
        E = HC_EV_NM * 10.0 / lam
        win = (field.energy_ev > E - smooth_ev) & (field.energy_ev < E + smooth_ev)
        fnu = E * EV_ERG * np.median(field.photon_flux[win]) * H_EV_S
        out.append(fnu / HABING_FNU)
    return float(np.mean(out) / field.g0())


def _grid(e_min, e_max, n):
    return np.linspace(e_min, e_max, n)


def draine1978(g0=None, e_min=5.0, e_max=LYMAN_EV, n=861, old_stars=0.0) -> RadiationField:
    """Draine (1978) ISRF; G0 = 1.67 unless rescaled.

    The fit is stated for 91.2-200 nm (6.2-13.6 eV; Heays+17 reproduce its 2.6e-6 W m^-2 there) and is evaluated here
    from 5 eV, an extension below its range.

    The fit is evaluated from ``DRAINE_E_MIN_EV`` (5 eV) only; below it the field is zero, plus ``old_stars``
    times the solar-circle old-star light (``old_stars_flux``), which is not scaled by ``g0``. Its 5 eV edge is
    sharp (a node 1e-6 eV below it).
    """
    from pycalima.models.tools.radiation_fields import Draine_1978_isrf

    if e_min < DRAINE_E_MIN_EV:
        n_lo = max(round(float(DRAINE_E_MIN_EV - e_min) / 0.01), 2)
        E = np.concatenate([np.linspace(e_min, DRAINE_E_MIN_EV - 1e-6, n_lo), _grid(DRAINE_E_MIN_EV, e_max, n)])
    else:
        E = _grid(e_min, e_max, n)
    F = np.where(E >= DRAINE_E_MIN_EV, Draine_1978_isrf(HC_EV_NM / E) * HC_EV_NM / E**2, 0.0)  # per nm -> per eV
    f = RadiationField(E, np.clip(F, 0.0, None), "Draine 1978")
    if g0 is not None:
        f = f.scaled(g0)
    if old_stars > 0.0:
        add = np.where(E < DRAINE_E_MIN_EV, old_stars * old_stars_flux(E), 0.0)
        f = RadiationField(E, f.photon_flux + add, f"{f.name} + {old_stars:g} x old stars")
    return f


def _mmp83_u(E, old_stars=MMP83_OLD_STARS) -> float:
    """u_E [erg cm^-3 eV^-1] at one energy E [eV]: MMP83's far-UV power laws above ``MMP83_BREAK_EV`` (as the shared
    ``Mathis83_radiation_field``, operation for operation), their blackbodies ``old_stars`` below; zero outside
    0-13.6 eV."""
    from pycalima.models.tools.radiation_fields import _planck_nu_cgs

    E = float(E)
    if E <= 0.0 or E > 13.6:
        return 0.0
    nu = E * 1.602176634e-19 / 6.62607015e-34
    dnu_dE = 1.602176634e-19 / 6.62607015e-34
    if 11.2 < E <= 13.6:
        return float(3.328e-9 * E**(-4.4172) / nu * dnu_dE)
    if 9.26 < E <= 11.2:
        return float(8.463e-13 / E / nu * dnu_dE)
    if MMP83_BREAK_EV < E <= 9.26:
        return float(2.055e-14 * E**0.6678 / nu * dnu_dE)
    i_nu = 0.0
    for t, w in old_stars:
        i_nu = i_nu + w * _planck_nu_cgs(t, nu)
    return float((4.0 * np.pi * i_nu) / 2.99792458e10 * dnu_dE)


def mmp83_energy_density(energy_ev, old_stars=MMP83_OLD_STARS) -> np.ndarray:
    """u_E [erg cm^-3 eV^-1] of the Mathis, Mezger & Panagia (1983) ISRF at the solar circle on ``energy_ev``, zero
    outside 0-13.6 eV, with the old stars ``old_stars`` (``MMP83_OLD_STARS``): what ``old_stars_flux``, ``mathis1983``
    and ``group_tables`` take, so that pahchem has one MMP83 field."""
    return np.array([_mmp83_u(e, old_stars) for e in np.atleast_1d(np.asarray(energy_ev, dtype=float))])


def old_stars_flux(energy_ev) -> np.ndarray:
    """Photon flux [cm^-2 s^-1 eV^-1] of the old-star light at the solar circle: the three diluted blackbodies
    of Mathis, Mezger & Panagia (1983; ``MMP83_OLD_STARS``), below their ``MMP83_BREAK_EV`` break, zero above."""
    E = np.atleast_1d(np.asarray(energy_ev, dtype=float))
    c = 2.99792458e10
    u = np.where((E > 0.0) & (E <= MMP83_BREAK_EV), mmp83_energy_density(E), 0.0)
    return c * u / (E * EV_ERG)


def mathis1983(g0=None, e_min=0.5, e_max=LYMAN_EV, n=1311, fixed_optical=False,
               old_stars=MMP83_OLD_STARS) -> RadiationField:
    """Mathis, Mezger & Panagia (1983) ISRF at the solar circle; G0 = 1.13.

    ``g0`` scales the whole spectrum (as the papers reproduced in pahchem do), unless ``fixed_optical``: then
    only the far UV above ``MMP83_BREAK_EV`` is scaled and the old-star light below it stays at its solar-circle
    value. ``old_stars``: the old stars' (T, W) (``mmp83_energy_density``), for a reproduction whose paper took
    other dilution factors (``maragkoudakis2020``).
    """
    E = _grid(e_min, e_max, n)
    c = 2.99792458e10
    u = mmp83_energy_density(E, old_stars)                        # erg cm^-3 eV^-1
    f = RadiationField(E, c * u / (E * EV_ERG), "Mathis 1983")
    if g0 is None:
        return f
    if not fixed_optical:
        return f.scaled(g0)
    uv = E > MMP83_BREAK_EV
    return RadiationField(E, np.where(uv, f.photon_flux * (g0 / f.g0()), f.photon_flux),
                          f"Mathis 1983 (G0={g0:g}, old stars fixed)")


def blackbody(temperature_k, g0, e_min=0.5, e_max=LYMAN_EV, n=1311) -> RadiationField:
    """A blackbody spectrum cut at ``e_max``, scaled to Habing ``g0``."""
    E = _grid(e_min, e_max, n)
    x = E / (8.617333262e-5 * temperature_k)
    shape = E**2 / np.expm1(np.minimum(x, 700.0))                 # photon flux, arbitrary units
    return RadiationField(E, shape, f"blackbody {temperature_k:g} K").scaled(g0)


def powerlaw(alpha, g0, e_min=1.0, e_max=1e4, n=2001) -> RadiationField:
    """F_nu ~ nu^-alpha (photon flux per eV ~ E^-(alpha+1)) from ``e_min`` to ``e_max`` [eV], log-spaced, scaled to ``g0``:
    an X-ray-bright source (AGN-like for alpha ~ 1-1.5). With ``e_min`` above 13.6 eV it is X-rays only, a crude stand-in for
    a shielded field (a sharp cut, not a column's attenuation), and ``g0`` is its energy flux in Habing units (``intensity``)."""
    E = np.unique(np.concatenate([np.geomspace(e_min, e_max, n), [6.0, LYMAN_EV]]))
    E = E[(E >= e_min) & (E <= e_max)]
    return RadiationField(E, E ** -(alpha + 1.0), f"power law alpha = {alpha:g}").scaled(g0)


def kurucz(teff, g0, e_max=LYMAN_EV, e_min=None) -> RadiationField:
    """Kurucz atmosphere ``kp00_<teff>`` (bundled), cut at ``e_max`` (and below ``e_min``), scaled to ``g0``.

    The ``kp00_*`` files carry no source or log g in their header; "kp00" is the STScI/CDBS name of the Kurucz (1993)
    grid at solar metallicity (to be confirmed; Castelli & Kurucz is "ckp00").

    Each cut adds a node there with the log-interpolated flux, so integrals inside the cuts are those of the uncut
    spectrum. The ``e_max`` cut has done so since 2026-11-29; before, the field stopped at the last tabulated energy
    below it (13.55 eV for 13.6 eV), up to 0.13 % of a hot star's photons fewer.
    """
    data = np.loadtxt(_paths.get_external_data_path(f"kp00_{int(teff)}"), skiprows=3)
    E = HC_EV_NM / data[:, 0]
    F = data[:, 1] * HC_EV_NM / E**2 / (E * EV_ERG)               # 4 pi dropped: shape only
    order = np.argsort(E)
    E, F = E[order], F[order]
    pos = F > 0
    E, F = E[pos], F[pos]
    E, idx = np.unique(E, return_index=True)
    F = F[idx]
    if E[0] < e_max < E[-1] and not np.any(E == e_max):
        E, F = np.append(E, e_max), np.append(F, np.exp(np.interp(e_max, E, np.log(F))))
        order = np.argsort(E)
        E, F = E[order], F[order]
    keep = E <= e_max
    E, F = E[keep], F[keep]
    if e_min is not None and e_min > E[0]:
        f_min = np.exp(np.interp(e_min, E, np.log(F)))
        above = E > e_min
        E, F = np.concatenate([[e_min], E[above]]), np.concatenate([[f_min], F[above]])
    return RadiationField(E, F, f"Kurucz {int(teff)} K").scaled(g0)
