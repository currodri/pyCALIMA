"""The ultraviolet field cosmic rays induce in molecular gas, as pahchem's PAHs absorb it.

Cosmic rays and their secondary electrons excite H2. Its Lyman-Werner decays and H's Lyman alpha then emit
R(lambda) = zeta(H2) x(H2) P(lambda) photons per H nucleus (Heays, Bosman & van Dishoeck 2017, A&A 602, A105, eq. 16),
with x(H2) = n(H2) / n_H. P(lambda) is per *total* H2 ionisation, primaries and their secondaries: Gredel+89 (ApJ 347,
289, p. 290, eqs. 4-5), on whose weights it rests, divide a 30 eV electron's excitations by R_I = 1.55 (the primary
plus 0.55 secondary ionisations) and call zeta in their rate formula the total rate; Padovani+24 (App. A) agree.
pahchem's zeta is the *primary* rate, zeta(H2) = 2 zeta_H with zeta_H RTZ's primary rate per H
(``Environment.zeta_cr``), so every source returns photons per primary H2 ionisation: the per-total emission times
ZETA_TOT_OVER_PRIM = 1.75, CRISpy's zeta_tot / zeta_prim (the user's choice of 2026-12-22, ahead of CRISpy's move into
pyCALIMA). RAMSES-RTZ's scaling of the Heays+17 rates by the total 2 zeta_H (1 + phi_s(x_e)) / 1e-16 is the same
convention (1 + phi_s = 1.67 in neutral gas). Until FIELD_VERSION 3 "heays17" was taken per primary, 1.75x too few
photons (pahchem audit A1, the user's choice of 2026-11-05, reversed by the Gredel+89 check).

The photons are absorbed close to where they are made, mostly by dust, so a molecule sees the 4 pi photon flux
F = R / sigma_abs, sigma_abs being the absorption cross section per H nucleus (their eqs. 17-18 with the dust alone).

The generation spectrum comes from a *source*: ``SOURCES`` maps a name to a function that returns (wavelength [nm],
cumulative photons per primary H2 ionisation below it). Another model is one more entry, which ``field`` then takes by
name: "crispy", CRISpy's escaping Lyman-Werner lines (opt-in; clean-up topic 7, J4).

- "heays17" (the default, the user's choice of 2026-11-04): Heays+17's P(lambda), Gredel+89's spectrum for para-H2 and
  1 km/s lines, 0.36 photons per total ionisation in all (0.63 per primary). Digitised from their Fig. 32
  (``diagnostics/pahchem/digitise_heays17_fig32.py``), since RAMSES-RTZ's CR-induced photorates of metals are Heays+17's
  (rtz/cosmic_ray_ionization_module.f90, at zeta(H2) = 1e-16 and scaled linearly).

The dust is the one Heays+17 used, as CRISpy does: Draine's (2003) Milky Way R_V = 3.1 grains (WD01 renormalised;
``draine2003_mw_rv3.1_uv.csv``, from CRISpy's copy of the Princeton table), absorbing C_ext (1 - albedo) per H. Hensley
& Draine (2023) astrodust + PAH absorb 1.2-1.4x less at 100-150 nm, which raised the atoms' rates 1.4-1.6x above
Heays+17's (``check_cr_uv.py``).

Not followed:
- H2's absorption of its own lines to v'' = 0 (those photons re-pump H2 and mostly re-emerge redder);
- H2's absorption of the continuum below 110 nm (Heays+17 find factors of 0.5-5 for species absorbing there);
- photons above 13.6 eV;
- the dust-to-gas ratio (F scales as 1 / sigma_abs: a metallicity input once the dust is one).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from pycalima import _paths
from pycalima.pahchem import fields

HC_EV_NM = 1239.841984
#: the zeta(H2) [s^-1] at which Heays+17 give their rates (and RTZ takes them); here the primary rate
ZETA_REF = 1.0e-16
#: zeta_tot / zeta_prim, the total H2 ionisations (primaries and secondaries) per primary one: CRISpy's (Padovani+18 L
#: cosmic rays, Spencer-Fano secondaries) through N(H2) = 1e21 cm^-2 (1.7484 there; 1.75-1.94 at 1e20-1e22, Gredel+89's
#: own R_I 1.55, RTZ's 1 + phi_s 1.67 in neutral gas). ``heays17`` multiplies its per-total spectrum by it; ``crispy``'s
#: table already carries it (``extract_crispy_cr_uv.py``), so it is not applied again there
ZETA_TOT_OVER_PRIM = 1.75
#: x(H2) = n(H2) / n_H of Heays+17's dark cloud (x(H) = 1e-4), the default
X_H2_REF = 0.5
#: bump when this module's construction of the field changes (``signature`` also hashes the data it reads); 2: J3's outer
#: half-cells and ``fields.RadiationField.lines`` (+9.4 % of the photons on the population's E_PH; clean-up topic 7,
#: review finding 2: the bump was missed then); 3: "heays17" per primary ionisation, times ZETA_TOT_OVER_PRIM (topic 7
#: follow-up F1)
FIELD_VERSION = 3


@lru_cache(maxsize=None)
def heays17_per_total():
    """(wavelength [nm], cumulative photons per total H2 ionisation) of Heays+17 Fig. 32, digitised (Lyman alpha a
    step; 0.36 in all)."""
    path = _paths.get_external_data_path("pahchem", "heays17_cr_uv_cumulative.csv")
    with open(path) as f:
        rows = [line for line in f if not line.startswith("#")][1:]
    d = np.array([[float(x) for x in r.split(",")] for r in rows])
    return d[:, 0], d[:, 1]


@lru_cache(maxsize=None)
def heays17():
    """(wavelength [nm], cumulative photons per primary H2 ionisation): ``heays17_per_total`` times ZETA_TOT_OVER_PRIM
    (0.63 in all)."""
    lam, cum = heays17_per_total()
    return lam, cum * ZETA_TOT_OVER_PRIM


@lru_cache(maxsize=None)
def crispy():
    """(wavelength [nm], cumulative photons per primary H2 ionisation) escaping the H2 lines in CRISpy
    (``crispy_cr_uv_cumulative.csv``, ``diagnostics/pahchem/extract_crispy_cr_uv.py``; clean-up topic 7, J4): its
    Padovani+18 L cosmic rays through 1e21 cm^-2 and Spencer-Fano secondaries exciting cold para-H2, the lines to
    v'' = 0, J'' <= 1 opaque, its per-total emission times zeta_tot / zeta_prim = 1.7484 at that column (the table
    carries it: ZETA_TOT_OVER_PRIM is not applied again here). 1.22 photons per primary ionisation above the Lyman
    limit, 1.9x Heays+17's 0.63 (no Lyman alpha); CRISpy's own Padovani+24 comparison puts
    its dust-limited flux 7.4x their eq. 26 (their transfer also absorbs in the H2 line forest and by H, CO, N2).
    Opt-in."""
    path = _paths.get_external_data_path("pahchem", "crispy_cr_uv_cumulative.csv")
    with open(path) as f:
        rows = [line for line in f if not line.startswith("#")][1:]
    d = np.array([[float(x) for x in r.split(",")] for r in rows])
    return d[:, 0], d[:, 1]


#: generation spectra by name: () -> (wavelength [nm], cumulative photons per primary H2 ionisation below it)
SOURCES = {"heays17": heays17, "crispy": crispy}


def scale(zeta_h):
    """The primary zeta(H2) / ZETA_REF = 2 zeta_H / 1e-16: the g0 of an Environment with the "cr_uv" field shape."""
    return 2.0 * float(zeta_h) / ZETA_REF


@lru_cache(maxsize=None)
def _dust_table():
    path = _paths.get_external_data_path("pahchem", "draine2003_mw_rv3.1_uv.csv")
    with open(path) as f:
        rows = [line for line in f if not line.startswith("#")][1:]
    d = np.array([[float(x) for x in r.split(",")] for r in rows])
    return d[:, 0] * 1e3, d[:, 3] * (1.0 - d[:, 1])                       # lam [nm], C_abs = C_ext (1 - albedo) per H


def dust_absorption_per_h(energy_ev) -> np.ndarray:
    """sigma_abs [cm^2 per H] of Draine's (2003) R_V = 3.1 grains at ``energy_ev`` (log-log interpolation; the table
    holds 91.2 nm-1 um, so 1.24-13.6 eV)."""
    lam, s = _dust_table()
    x = HC_EV_NM / np.asarray(energy_ev, dtype=float)
    return np.exp(np.interp(np.log(x), np.log(lam), np.log(s)))


@lru_cache(maxsize=None)
def signature(source: str = "heays17") -> str:
    """A key of everything ``field`` reads for ``source``: FIELD_VERSION, the source's spectrum and the dust table, so
    that the population's cached bases of the "cr_uv" shape change with them. Hashed as every pahchem key is
    (``population._feed``), the same on every machine."""
    import hashlib

    from pycalima.pahchem.population import _feed

    h = hashlib.sha1(f"cr_uv{FIELD_VERSION}:{source}".encode())
    for a in (*SOURCES[source](), *_dust_table()):
        _feed(h, np.asarray(a, dtype=float))
    return h.hexdigest()[:16]


def photons_per_cell(edges_ev, source: str = "heays17") -> np.ndarray:
    """Photons generated per H2 ionisation in each energy cell between ascending ``edges_ev``: differences of the
    source's cumulative, none beyond its wavelength range."""
    lam, cum = SOURCES[source]()
    c = np.interp(HC_EV_NM / np.asarray(edges_ev, dtype=float), lam, cum, left=0.0, right=float(cum[-1]))
    return c[:-1] - c[1:]


def field(zeta_h2_s: float, x_h2: float = X_H2_REF, source: str = "heays17", energy_ev=None,
          e_max: float = fields.LYMAN_EV) -> fields.RadiationField:
    """The induced 4 pi photon flux [photons cm^-2 s^-1 eV^-1] at zeta(H2) = ``zeta_h2_s`` [s^-1] on ``energy_ev``
    (default 1 eV to ``e_max`` in 0.025 eV steps).

    Each node gets the photons generated in its trapezoid cell (half-way to its neighbours, cut at ``e_max``), so the
    trapezoid integral of sigma F on that grid counts every photon once, Lyman alpha included:
    F = zeta(H2) x(H2) dN / (w sigma_abs), w the node's cell, and at the outermost nodes with photons (13.6 eV on E_PH)
    the half cell inside the field, as ``fields.RadiationField.flux_on`` (what every rate takes) counts a band edge on a
    node. Until clean-up topic 7 (J3) w was the whole cell there, and with flux_on's halving of the nodes next to the
    zeros between lines (``flux_on``, fixed with it) the rates saw 7.1 % fewer photons than generated on E_PH (the
    c09 Phi of 1876 photons cm^-2 s^-1 at zeta(H2) = 1e-17, on a 0.01 eV grid, against 2225 on E_PH now)."""
    E = np.arange(1.0, e_max + 1e-9, 0.025) if energy_ev is None else np.asarray(energy_ev, dtype=float)
    edges = np.minimum(np.concatenate([[E[0]], 0.5 * (E[1:] + E[:-1]), [E[-1]]]), e_max)
    w = np.diff(np.concatenate([[E[0]], 0.5 * (E[1:] + E[:-1]), [E[-1]]]))
    dn = photons_per_cell(edges, source)
    lit = np.flatnonzero(dn > 0.0)
    for i, j in ((lit[:1], 1), (lit[-1:], -1)):          # the outermost nodes with photons, if inside the grid
        if i.size and 0 < i[0] < E.size - 1:
            w[i[0]] = 0.5 * abs(E[i[0] + j] - E[i[0]])   # flux_on's trapezoid takes their half cell inside (J3)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = np.where(w > 0.0, float(zeta_h2_s) * float(x_h2) * dn / (w * dust_absorption_per_h(E)), 0.0)
    return fields.RadiationField(E, np.maximum(F, 0.0), f"cr_uv:{source}", lines=True)


def group_fluxes(L0, L1, valid=None, zeta_h: float = 0.0, x_h2: float = X_H2_REF,
                 source: str = "heays17", e_max: float = fields.LYMAN_EV) -> tuple[np.ndarray, np.ndarray]:
    """(F_cr[G] [photons cm^-2 s^-1], egy_cr[G] [eV]): exact cumulative-table CR-induced UV group fluxes and
    flux-weighted mean photon energies on arbitrary RT groups ``[L0, L1]``.

    ``zeta_h`` [s^-1 per H] is the primary cosmic-ray ionisation rate (RAMSES-RTZ convention; ``zeta(H2) = 2 * zeta_h``),
    and ``x_h2 = n(H2) / n_H`` (0 in atomic gas, 0.5 in fully molecular gas). Assumes Milky Way R_V = 3.1 dust
    absorption per H (Draine 2003; labelled: dust-abundance scaling is a future extension).
    Splitting the source's cumulative spectrum directly at exact group edges guarantees ``sum(F_cr)`` is independent
    of the group layout."""
    L0 = np.asarray(L0, float)
    L1 = np.asarray(L1, float)
    if valid is None:
        valid = np.ones(L0.size, dtype=bool)
    else:
        valid = np.asarray(valid, dtype=bool)
    F_out = np.zeros(L0.size, dtype=float)
    egy_out = np.sqrt(np.maximum(L0, 1e-30) * np.maximum(L1, 1e-30))
    if source not in SOURCES:
        raise ValueError(f"unknown CR-UV source {source!r}; expected one of {tuple(SOURCES)}")
    zh = float(zeta_h)
    xh2 = float(x_h2)
    if zh <= 0.0 or xh2 <= 0.0:
        return F_out, egy_out
    lam_tab, _ = SOURCES[source]()
    e_tab = np.sort(HC_EV_NM / lam_tab)
    e_lo_tab = float(e_tab[0])
    e_hi_tab = min(float(e_tab[-1]), float(e_max))
    zeta_h2 = 2.0 * zh
    for g in range(L0.size):
        if not valid[g]:
            continue
        lo = max(float(L0[g]), e_lo_tab)
        hi = min(float(L1[g]), e_hi_tab)
        if hi <= lo:
            continue
        inner = e_tab[(e_tab > lo) & (e_tab < hi)]
        edges = np.unique(np.concatenate([[lo], inner, [hi]]))
        dn = photons_per_cell(edges, source)
        if not np.any(dn > 0.0):
            continue
        emid = 0.5 * (edges[:-1] + edges[1:])
        df = zeta_h2 * xh2 * dn / dust_absorption_per_h(emid)
        fg = float(np.sum(df))
        if fg > 0.0:
            F_out[g] = fg
            egy_out[g] = float(np.sum(df * emid)) / fg
    return F_out, egy_out


def habing_g0(zeta_h: float, x_h2: float = X_H2_REF, source: str = "heays17") -> float:
    """Integrated 6.0-13.6 eV Habing G0 (in units of 1.6e-3 erg cm^-2 s^-1) of the CR-induced UV field at primary
    ``zeta_h`` [s^-1 per H] and ``x_h2 = n(H2) / n_H``."""
    F_g, egy_g = group_fluxes([6.0], [fields.LYMAN_EV], [True], zeta_h=zeta_h, x_h2=x_h2, source=source)
    return float(F_g[0] * egy_g[0] * fields.EV_ERG / 1.6e-3)


def environment(name, zeta_h, n_h, n_e, temperature_k, x_h2=X_H2_REF, source="heays17", **kw):
    """A ``baseline.Environment`` lit only by the cosmic-ray-induced field of ``source`` at the primary rate ``zeta_h``
    [s^-1 per H]: g0 = ``scale(zeta_h)``, field shape "cr_uv". ``n_h`` is the atomic H density (re-hydrogenation), as
    everywhere in ``baseline.Environment``. The direct passages need ``zeta_cr`` (and ``Params.cosmic_rays``) besides,
    through ``kw``."""
    from pycalima.pahchem.baseline import Environment

    return Environment(name, scale(zeta_h), n_h, n_e, temperature_k, None, optical_isrf=0.0, field_cr_uv=source,
                       cr_uv_x_h2=x_h2, **kw)
