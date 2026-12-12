"""Thermal sputtering on the GSD: grains shrink along da/dt(a) < 0.

Ions of a thermal gas erode a grain of radius a at

    da/dt = -(m_d / 2 rho) n_H sum_i x_i <Y_i v>_T,

with m_d the mean atomic mass of the grain material, x_i the abundance of
ion i per H and <Y_i v>_T the yield of ``dust_sputtering.sputtering_yield``
(Nozawa et al. 2006 form) averaged over the ion's Maxwellian. This is the
rate of ``dust_sputtering.total_erosion_rate`` (the CALIMA tables), here as a
function of a: with ``size_correction`` the Bocchio et al. (2016) factor for
ions that cross small grains makes it size-dependent, so it is tabulated on
radii and interpolated in ln a. Grains are neutral.

``sputter`` moves (N, M) along the characteristics with ``remap.remap``;
grains that shrink below the grid are removed, and all mass lost from the
grains is returned for the caller to put back into the gas.
"""

from __future__ import annotations

import numpy as np

from ..models.dust_gas_collisions import dust_sputtering as ds
from .remap import advance, remap, spike_jump, velocity_table

_AMU = 1.66053906660e-24

# (atomic mass, atomic number, abundance per H) of a fully ionised solar gas
# (Asplund et al. 2009; C and O undepleted)
SOLAR_IONS = ((1.008, 1, 1.0), (4.0026, 2, 0.0851), (12.011, 6, 2.69e-4), (15.999, 8, 4.90e-4))

#: (atomic number, atomic mass [u]) of the ten RTZ elements by symbol (IUPAC standard weights), the projectiles of
#: RAMSES's gsd_sputtering_Chain_NN.dat (one erosion speed per unit density of each; CALIMA_GSD_dev
#: studies/ramses_p3_20261128 export_p3_tables.py), whose set_sputtering_law sums them over the cell's elements
ELEMENTS = {"H": (1, 1.008), "He": (2, 4.0026), "C": (6, 12.011), "N": (7, 14.007), "O": (8, 15.999),
            "Ne": (10, 20.180), "Mg": (12, 24.305), "Si": (14, 28.085), "S": (16, 32.06), "Fe": (26, 55.845)}


def cell_ions(elements, n_H):
    """``erosion_rate``'s ions (atomic mass, atomic number, abundance per H) of a cell's gas: ``elements`` the
    densities [cm^-3] of its elements by symbol (all stages, as RAMSES's set_sputtering_law takes each element's
    total), those > 0, in the order of ``ELEMENTS``; an element outside ``ELEMENTS`` raises (merged audit CODE C5)."""
    unknown = sorted(set(elements) - set(ELEMENTS))
    if unknown:
        raise ValueError(f"no sputtering projectile data for {unknown}; known: {list(ELEMENTS)}")
    return tuple((ELEMENTS[e][1], ELEMENTS[e][0], float(elements[e]) / float(n_H))
                 for e in ELEMENTS if e in elements and elements[e] > 0.0)


def erosion_rate(material, T, n_H, rho=None, ions=SOLAR_IONS, size_correction=True,
                 a_lo=1e-8, a_hi=1e-3, n_a=33, nbins_v=150):
    """da/dt(a) [cm s^-1], a vectorised callable (negative), for grains of
    ``material`` (any key in ``dust_sputtering.SPUTTERING_MATERIALS``, e.g.
    'graphite', 'a-c', 'graphite_t94', 'silicate', 'olivine', 'forsterite',
    'enstatite', 'iron', or a custom parameter dict) in gas at T [K] and
    n_H [cm^-3].

    ``rho`` is the bulk density [g cm^-3] used both to compute the ion
    penetration depth (when ``size_correction=True``) and to turn eroded atoms
    into a radius loss (default: the material's default density); pass the
    grid's density so that the mass returned to the gas matches the mass the
    grains lose. Without ``size_correction`` the rate does not depend on a.
    ``nbins_v`` is the number of velocity nodes per Maxwellian average: the
    default keeps each ion's <Y v>_T within 1e-3 of the converged value
    (worst 7e-4) for 1e4-1e9 K and 0.1 nm-10 um; 100 nodes reach 1.4e-3.
    """
    radii = np.geomspace(a_lo, a_hi, n_a) if size_correction else np.array([1e-5])
    rates = np.empty(radii.size)
    for k, a in enumerate(radii):
        s = ds._get_composition_sputtering_setup(material, a * 1e4)
        fit = s["bocchio_fitparams"]
        if size_correction and fit is None:
            raise ValueError(f"size_correction=True is not available for material {material!r} "
                             "(no Bocchio size-correction fit); pass size_correction=False or a custom dict.")
        E_exec = fit.get("E_exec", 0.0) if fit is not None else 0.0
        rho_eff = float(rho) if rho is not None else float(s["rho_dust"])
        elems = s.get("elements")
        cm = s.get("charge_model")
        yv = sum(x * ds.average_yields_T((a, s["surface_energy"], s["Kparam"], rho_eff,
                                          s["am_dust"], A, s["an_dust"], Z, Z,
                                          fit, E_exec, float(T), nbins_v,
                                          size_correction, False, elems, cm))
                 for A, Z, x in ions)
        rates[k] = -s["am_dust"] * _AMU / (2.0 * rho_eff) * n_H * yv
    if not size_correction:
        return lambda a: np.full(np.shape(a), rates[0])
    la = np.log(radii)
    return lambda a: np.interp(np.log(np.maximum(a, 1e-30)), la, rates)


def sputter(grid, N, M, adot, dt, table_points=2000, method=None, walk=False, with_jump=False, jump_skip=0):
    """Shrink (N, M) over dt along da/dt = adot(a) <= 0, with the in-bin closure
    of ``method`` (``closures``; default ``closures.DEFAULT_METHOD``). ``walk``:
    the characteristics cell by cell (``remap.advance``), for a velocity that
    spans many decades (the field emission's, ``cell``).

    Returns (N, M, dM_gas): the new bins and the mass the grains lost,
    including grains eroded below the grid, which goes back to the gas; with
    ``with_jump`` also the start mass of the spikes eroded below the grid
    (``remap.spike_jump``, part of dM_gas; those of the lowest ``jump_skip`` bins
    not counted).
    """
    table = velocity_table(adot, grid.a_edges[0] * 0.3, grid.a_edges[-1] * 3.0, table_points)
    image = lambda a: advance(table, a, dt, walk=walk)  # noqa: E731
    N1, M1, _lost, _oN, _oM = remap(grid, N, M, image, method=method)
    if with_jump:
        return N1, M1, float(np.sum(M) - M1.sum()), spike_jump(grid, N, M, image, method=method, skip=jump_skip)
    return N1, M1, float(np.sum(M) - M1.sum())
