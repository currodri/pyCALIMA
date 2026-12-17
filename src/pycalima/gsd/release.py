"""Photo-release of molecules stuck to nano-grains: the sticking efficiency S_eff of the carbon pair rule.

Decided 2026-11-23 (status report, "How carbon moves"). A molecule that sticks to a nano-grain (1-20 nm) stays only
if it is buried before a photon releases it:

    S_eff = 1 / (1 + R_abs (P_th + Y_pd) t_bury),

with R_abs the adsorbed molecule's photon absorption rate, P_th the single-photon thermal release probability,
Y_pd the non-thermal photodesorption yield (unmeasured: an input labelled 'calibrated', default 0, calibrated in A5
on molecular-cloud parity and dense-core depletion; expected 1e-7 to 1e-6) and t_bury the host's burial time.
S_eff applies on every host, nano-grains and grains alike: photodesorption acts on the whole population (user,
2026-11-24); P_th is negligible above ~3 nm, where Y_pd alone releases.

P_th (``p_thermal``) follows the literature review of 2026-11-23 (overview/lit/carbon_transfer_release.md), each
step labelled:
- binding energy E_b = 0.052 N_C eV (PAHs on graphite, Zacharia et al. 2004; the host's curvature is ignored);
- the photon's energy E is shared over the molecule and its host, which reach the peak temperature T_m with
  int_0^T_m C dT = E, the harmonic sp2 heat capacity of every carbon atom (``carbon_heat_capacity``; H ignored);
- desorption at the Arrhenius rate k = nu exp(-E_b / k T_e) with nu = 2.5e17 s^-1 and the microcanonical correction
  T_e = T_m (1 - 0.2 E_b / E) (Lange et al. 2023);
- the aggregate cools by its IR emission (THEMIS-like a-C optics; hosts up to 20 nm are far below the IR wavelengths,
  so the power per atom does not depend on size, the Rayleigh limit, and is tabulated once); since k is steep in T,
  P_th = k(T_e) tau_e with tau_e the time over which k falls by e, (k T_e^2 / E_b) / |dT/dt|, capped at 1.
Release is thus a single-photon effect of small molecules on ~1 nm hosts: a 3 nm host's peak temperature (~100-140 K
for a UV photon) gives P_th ~ 0.

t_bury (``burial_time``) is the time for the host to grow by one graphitic layer (0.34 nm, labelled) at its rate
of growth da/dt; without growth it is infinite and any release keeps the molecule off the host.

In a cell the absorbed photons span the RT groups, and P_th is steep in the photon energy: ``release_rate`` sums
R_abs (P_th + Y_pd) over the groups' mean energies, and S_eff = 1 / (1 + release_rate t_bury) (``s_eff`` with
p_th = 1, y_pd = 0).
"""
from __future__ import annotations

import numpy as np

from .carbon import CARRIERS, M_C

K_B = 1.380649e-16
EV = 1.602176634e-12
H_P = 6.62607015e-27
C_L = 2.99792458e10
E_BIND_PER_C = 0.052        # eV per C atom (Zacharia et al. 2004)
NU_DES = 2.5e17             # s^-1 (Lange et al. 2023)
T_E_FACTOR = 0.2            # T_e = T_m (1 - 0.2 E_b / E) (Lange et al. 2023)
BURIAL_DEPTH = 0.34e-7      # cm: one graphitic layer (labelled)
Y_PD_DEFAULT = 0.0          # 'calibrated' (A5)
_T = np.geomspace(3.0, 1e4, 400)
_LAM_IR = np.geomspace(1.0, 3000.0, 200)        # um


def binding_energy(nc):
    """E_b [eV] of a PAH of nc carbon atoms on a carbon surface."""
    return E_BIND_PER_C * np.asarray(nc, float)


def _enthalpy_per_c():
    """int_0^T C dT per carbon atom [erg] on the temperature grid ``_T`` (harmonic sp2 heat capacity)."""
    from pycalima.models.dust_radiation.carbon_heat_capacity import per_sp2_carbon

    c = np.array([float(np.squeeze(per_sp2_carbon(t))) for t in _T]) * K_B
    h = np.concatenate([[0.5 * c[0] * _T[0]], 0.5 * (c[1:] + c[:-1]) * np.diff(_T)])
    return np.cumsum(h), c


_H, _C, _P1 = None, None, None


def peak_temperature(energy_ev, n_atoms):
    """T_m [K] of n_atoms carbon atoms after absorbing energy_ev [eV] from 0 K (the thermal approximation)."""
    global _H, _C
    if _H is None:
        _H, _C = _enthalpy_per_c()
    e = np.asarray(energy_ev, float) * EV / np.asarray(n_atoms, float)
    return np.interp(e, _H, _T)


def _ir_per_atom():
    """4 pi int C_abs B_lambda dlambda per carbon atom [erg/s] on ``_T``, from a 1 nm a-C grain (Rayleigh limit)."""
    from pycalima._datasets import DatasetUnavailable

    n_ref = 4.0 / 3.0 * np.pi * 1.6 * (1e-7) ** 3 / M_C
    try:
        c_abs = CARRIERS["aromatic"].cross_sections(np.array([n_ref * M_C]), _LAM_IR)["C_abs"][:, 0] / n_ref
    except DatasetUnavailable:
        # Analytic Rayleigh-limit IR opacity fallback for aromatic a-C/graphite when DustEM CM20 is absent
        # (kappa_abs(100 um) = 30 cm^2/g, beta = 2, capped at geometric pi a^2 / n_ref at short IR wavelengths).
        kappa = 30.0 * (100.0 / _LAM_IR) ** 2
        c_abs = np.minimum(kappa * M_C, np.pi * (1e-7) ** 2 / n_ref)
    lam = _LAM_IR * 1e-4
    out = np.empty(_T.size)
    for k, t in enumerate(_T):
        x = np.minimum(H_P * C_L / (lam * K_B * t), 700.0)
        out[k] = 4.0 * np.pi * np.trapezoid(c_abs * 2.0 * H_P * C_L ** 2 / lam ** 5 / np.expm1(x), lam)
    return out


def ir_power(n_atoms, T):
    """IR power [erg/s] of an a-C grain of n_atoms carbon atoms at temperature T (Rayleigh limit)."""
    global _P1
    if _P1 is None:
        _P1 = _ir_per_atom()
    return np.asarray(n_atoms, float) * np.exp(np.interp(np.log(T), np.log(_T), np.log(np.maximum(_P1, 1e-300))))


def p_thermal(nc_mol, a_host, energy_ev, rho=1.6):
    """Single-photon thermal release probability of a molecule of nc_mol C atoms on a host of radius a_host [cm]
    after one photon of energy_ev [eV] (module doc)."""
    n_host = 4.0 / 3.0 * np.pi * rho * a_host ** 3 / M_C
    n_tot = nc_mol + n_host
    e_b = float(binding_energy(nc_mol))
    if e_b >= energy_ev / T_E_FACTOR:
        return 0.0
    t_m = float(peak_temperature(energy_ev, n_tot))
    t_e = t_m * (1.0 - T_E_FACTOR * e_b / energy_ev)
    if t_e <= 0.0:
        return 0.0
    k = NU_DES * np.exp(-e_b * EV / (K_B * t_e))
    if k <= 0.0:
        return 0.0
    c_tot = n_tot * float(np.interp(t_m, _T, _C))
    dtdt = float(ir_power(n_tot, t_m)) / c_tot
    tau = (K_B * t_e ** 2 / (e_b * EV)) / max(dtdt, 1e-300)
    return float(min(1.0, k * tau))


def release_rate(nc_mol, a_host, absorbed, energy_ev, rho=1.6, y_pd=Y_PD_DEFAULT):
    """Releases per second [s^-1] of a molecule of nc_mol C atoms on a host of radius a_host [cm]: R_abs (P_th + Y_pd)
    summed over the photon energies, sum_k absorbed_k (P_th(E_k) + Y_pd), with ``absorbed`` [s^-1] the molecule's
    absorptions at energies ``energy_ev`` [eV] (``molecular.MolecularState.absorbed`` and ``energy``)."""
    absorbed = np.asarray(absorbed, float)
    p = np.array([p_thermal(nc_mol, a_host, e, rho) if r > 0.0 else 0.0
                  for r, e in zip(absorbed, np.asarray(energy_ev, float), strict=True)])
    return float(absorbed @ (p + y_pd))


def burial_time(a_dot):
    """t_bury [s]: one graphitic layer of growth at the host's da/dt [cm/s] (infinite without growth)."""
    a_dot = np.asarray(a_dot, float)
    return np.where(a_dot > 0.0, BURIAL_DEPTH / np.maximum(a_dot, 1e-300), np.inf)


def s_eff(r_abs, p_th, t_bury, y_pd=Y_PD_DEFAULT):
    """S_eff = 1 / (1 + R_abs (P_th + Y_pd) t_bury): 1 with no release, 0 with release and no burial."""
    rate = np.asarray(r_abs, float) * (np.asarray(p_th, float) + y_pd)          # releases per second
    t = np.asarray(t_bury, float)
    with np.errstate(invalid="ignore", over="ignore"):
        x = np.where(rate > 0.0, rate * t, 0.0)
    return 1.0 / (1.0 + x)



def cell_release_fn(a_mol_edges, a_host_edges, photons, G0_bg=0.0, c_red=C_L, da_dt=0.0,
                    y_pd=Y_PD_DEFAULT, rho=1.6, n_mol=6, n_host=12):
    """Build a fast, vectorized ``S_eff(a_molecule, a_host)`` callable for ``PairRule.release``.

    Tabulates single-photon thermal release ``p_thermal`` on a ``(n_mol, n_host)`` log-radius grid over the
    molecule and host size ranges and interpolates bilinearly in ``(ln a_mol, ln a_host)``, avoiding scalar Python
    loops inside ``PairRule.apply``. ``da_dt`` [cm/s] is the host's growth rate (0 -> ``t_bury = inf``)."""
    from pycalima.models.tools.radiation_fields import Mathis83_radiation_field

    a_m_grid = np.geomspace(float(a_mol_edges[0]), float(a_mol_edges[1]), max(int(n_mol), 2))
    a_h_grid = np.geomspace(float(a_host_edges[0]), float(a_host_edges[1]), max(int(n_host), 2))
    nc_grid = 4.0 / 3.0 * np.pi * rho * a_m_grid ** 3 / M_C
    # Group fluxes F_g [photons cm^-2 s^-1] and mean energies E_g [eV]
    energies = []
    fluxes = []
    if photons is not None:
        N = np.asarray(photons.N, float)
        egy = np.asarray(photons.egy, float)
        for ng, eg in zip(N, egy):
            if ng > 0.0 and eg >= 5.6:
                energies.append(float(eg))
                fluxes.append(float(c_red) * float(ng))
    if G0_bg > 0.0:
        E_hab = np.geomspace(6.0, 13.6, 64)
        u_E = np.array([Mathis83_radiation_field(float(x)) for x in E_hab], float)
        u_hab = float(np.trapezoid(u_E, E_hab))
        n_E = u_E * (float(G0_bg) * 5.29e-14 / max(u_hab, 1e-300)) / (E_hab * EV)
        n_tot = float(np.trapezoid(n_E, E_hab))
        f_bg = C_L * n_tot
        e_bg = float(np.trapezoid(n_E * E_hab, E_hab) / max(n_tot, 1e-300))
        if f_bg > 0.0:
            energies.append(e_bg)
            fluxes.append(f_bg)

    if not fluxes:
        return lambda a_mol, a_host: np.ones(np.broadcast(np.asarray(a_mol, float), np.asarray(a_host, float)).shape)

    # Approximate FUV absorption cross-section per C atom (6e-18 cm^2/C, Li & Draine 2001 FUV plateau)
    sigma_c_uv = 6.0e-18
    R_tab = np.zeros((a_m_grid.size, a_h_grid.size))
    for i, nc in enumerate(nc_grid):
        for j, ah in enumerate(a_h_grid):
            rate = 0.0
            for eg, fg in zip(energies, fluxes):
                r_abs = nc * sigma_c_uv * fg
                rate += r_abs * (p_thermal(float(nc), float(ah), eg, rho=rho) + float(y_pd))
            R_tab[i, j] = rate

    t_b = float(burial_time(da_dt)) if np.ndim(da_dt) == 0 else None
    la_m = np.log(a_m_grid)
    la_h = np.log(a_h_grid)

    def _seff(a_mol, a_host):
        am, ah = np.broadcast_arrays(np.asarray(a_mol, float), np.asarray(a_host, float))
        fm = np.clip((np.log(np.maximum(am, 1e-30)) - la_m[0]) / max(la_m[-1] - la_m[0], 1e-30) * (la_m.size - 1),
                     0.0, la_m.size - 1 - 1e-9)
        fh = np.clip((np.log(np.maximum(ah, 1e-30)) - la_h[0]) / max(la_h[-1] - la_h[0], 1e-30) * (la_h.size - 1),
                     0.0, la_h.size - 1 - 1e-9)
        im, ih = fm.astype(int), fh.astype(int)
        wm, wh = fm - im, fh - ih
        R = ((1.0 - wm) * ((1.0 - wh) * R_tab[im, ih] + wh * R_tab[im, ih + 1])
             + wm * ((1.0 - wh) * R_tab[im + 1, ih] + wh * R_tab[im + 1, ih + 1]))
        tb = t_b if t_b is not None else burial_time(np.asarray(da_dt, float))
        with np.errstate(over="ignore", invalid="ignore"):
            x = R * tb
            return np.where(R <= 0.0, 1.0, np.where(np.isinf(x), 0.0, 1.0 / (1.0 + x)))

    return _seff
