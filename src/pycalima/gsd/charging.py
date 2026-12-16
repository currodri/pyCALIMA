"""Grain charge distributions per size for the GSD solver.

Each radius of a grid gets the charge solve of RAMSES-CALIMA
(``models.dust_charge.rt_group_charging``): photoemission from photon groups
with WDB06 yields (band, inner-shell and Auger electrons, so X-rays are
included if the groups reach them), ion and electron capture with DS87
focusing and WD01 sticking, secondary electrons from hot gas. Detailed
balance gives P(Z): exact over the integers when sigma < 3, Gaussian
otherwise. The per-radius tables (photon kernels in the grain potential) take
~1 s each to build and are cached on disk; a solve then takes ~1 ms per
radius and is warm-started from the previous one.

``PhotonGroups`` turns any spectrum (photon density per eV, or F_lambda)
into group densities and mean energies. ``AGN_GROUPS`` extends the eight
CALIMA groups (0.1 eV - 0.5 keV) to 10 keV for AGN illumination;
``xray_power_law`` adds a coronal power law, which the SKIRTOR disk SED
(cut at 1 nm) lacks.

``ChargeState`` holds the solution on the radius grid and gives, as smooth
functions of radius:

* the mean and width of P(Z) and three Gauss-Hermite charge points (for the
  Coulomb factors of grain-grain collisions, ``velocities``);
* the Coulomb factor of ion accretion, <J~(Z)> over the exact P(Z) (DS87),
  for growth by ionised key species (``exchange``);
* the Coulomb explosion rate of grains whose charge reaches the
  electrostatic disruption limit (``coulomb_explosion_rate``).

WDB06 yields exist for graphite and silicate, and for amorphous carbon
(``wdb06_yields``): THEMIS carbon ('themis_ac') is charged as 'ac', pyCALIMA's
a-C, and 'cm20' as DustEM charges it (the benchmark); other carbonaceous
materials as graphite and all others as silicate (``charging_material``),
which should be revisited for metallic iron or SiC.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from pycalima import _paths
from pycalima.models.dust_charge import rt_group_charging as rg
from pycalima.models.dust_charge.shared_physics import DS87_J_function_vec, E_STATC

H_CGS = 6.62607015e-27
C_CGS = 2.99792458e10
EV_ERG = 1.602176634e-12
M_H = 1.67262192e-24

# the eight CALIMA groups, then the soft X-rays up to 10 keV [eV]
AGN_GROUP_L0 = (0.1, 1.0, 5.6, 11.2, 13.6, 15.2, 24.59, 54.42, 100.0, 300.0, 1000.0, 3000.0)
AGN_GROUP_L1 = (1.0, 5.6, 11.2, 13.6, 15.2, 24.59, 54.42, 100.0, 300.0, 1000.0, 3000.0, 1e4)
AGN_GROUPS = (AGN_GROUP_L0, AGN_GROUP_L1)
#: the band-gap nodes of the covalent bins' charging tables [eV] (decided 2026-10-30: 5 nodes, ``acx<E_g>``)
ACX_GAP_NODES = (0.1, 0.7, 1.3, 1.9, 2.5)

_CARBON = ("graphite", "amorphous_carbon", "carbon", "diamond", "PAH", "SiC")


def charging_material(material: str) -> str:
    """WDB06 material used to charge ``material``: cm20, graphite or silicate."""
    if material in ("themis_ac", "ac"):
        return "ac"
    if material == "cm20":                     # the DustEM benchmark
        return "cm20"
    return "graphite" if any(material.startswith(c) for c in _CARBON[:5]) else "silicate"


# ---------------------------------------------------------------------------
# photon groups
# ---------------------------------------------------------------------------

@dataclass
class PhotonGroups:
    """Photon densities N [cm^-3] and mean energies egy [eV] in groups
    [L0, L1] [eV]."""

    L0: np.ndarray
    L1: np.ndarray
    N: np.ndarray
    egy: np.ndarray

    @classmethod
    def from_photon_density(cls, E_eV, n_E, L0=AGN_GROUP_L0, L1=AGN_GROUP_L1):
        """From n_E [photons cm^-3 eV^-1] on an ascending grid E_eV."""
        E = np.asarray(E_eV, float)
        n = np.asarray(n_E, float)
        L0, L1 = np.asarray(L0, float), np.asarray(L1, float)
        N = np.zeros(L0.size)
        egy = np.sqrt(L0 * L1)
        for g in range(L0.size):
            x = np.geomspace(L0[g], L1[g], 256)
            y = np.interp(np.log(x), np.log(E), n, left=0.0, right=0.0)
            N[g] = np.trapezoid(y, x)
            if N[g] > 0:
                egy[g] = np.trapezoid(y * x, x) / N[g]
        return cls(L0, L1, N, egy)

    @classmethod
    def from_flux_lambda(cls, lam_cm, F_lambda, L0=AGN_GROUP_L0, L1=AGN_GROUP_L1):
        """From F_lambda [erg s^-1 cm^-2 cm^-1] of a directed beam: n_E = F_E / (c E)."""
        lam = np.asarray(lam_cm, float)
        F = np.asarray(F_lambda, float)
        E = H_CGS * C_CGS / lam / EV_ERG                        # eV
        n_E = F * lam ** 2 / (H_CGS * C_CGS) / (C_CGS * E * EV_ERG) * EV_ERG
        order = np.argsort(E)
        return cls.from_photon_density(E[order], n_E[order], L0, L1)

    def __add__(self, other):
        N = self.N + other.N
        egy = np.where(N > 0, (self.N * self.egy + other.N * other.egy) / np.where(N > 0, N, 1.0),
                       self.egy)
        return PhotonGroups(self.L0, self.L1, N, egy)


def xray_power_law(r_cm, L_2_10, Gamma=1.9, E_eV=None, E_cut_eV=2e5):
    """Photon density per eV [cm^-3 eV^-1] at distance r of a corona with
    2-10 keV luminosity L_2_10 [erg/s], photon index Gamma and an exponential
    cut-off: (E_eV, n_E), for ``PhotonGroups.from_photon_density``."""
    E = np.geomspace(100.0, 1e5, 400) if E_eV is None else np.asarray(E_eV, float)
    shape = E ** (-Gamma) * np.exp(-E / E_cut_eV)
    x = np.geomspace(2e3, 1e4, 200)
    norm = L_2_10 / (4.0 * np.pi * r_cm ** 2 * C_CGS) / (
        np.trapezoid(x ** (1 - Gamma) * np.exp(-x / E_cut_eV), x) * EV_ERG)
    return E, norm * shape


# ---------------------------------------------------------------------------
# tables on a radius grid
# ---------------------------------------------------------------------------

def _cache_dir():
    d = _paths.get_dataset_cache_dir(create=True) / "gsd_charging"
    d.mkdir(parents=True, exist_ok=True)
    return d


# grain potentials of the tables [V]: AGN illumination charges grains to a
# few kV (the RAMSES tables stop at 1 kV), asinh-spaced
U_GRID = dict(n=801, u_min=-1000.0, u_max=3.0e4)
#: the potentials of RAMSES's calima_data charging tables (``rt_group_charging``'s defaults: 401 nodes, -1 to +1 kV):
#: enough for groups that stop below 1 keV (the 8 RTZ groups end at 500 eV), at half the memory of ``U_GRID``
RAMSES_U_GRID = dict(n=rg.N_U, u_min=rg.U_MIN, u_max=rg.U_MAX)


# the code and bundled data a table comes from (``rt_group_charging.build_bin_table``): their bytes enter the cache key,
# so a change to the physics or the data builds new tables instead of reusing stale ones. Until 2026-11-25 the key held
# only the groups and U_GRID, and the shared caches held tables of different physics under one name (40 of 47 names
# differed between two of them, some by orders of magnitude). Tables of older keys are never read again. Since
# 2026-12-09 (review B4) the modules are full paths and include the optics the yields take (THEMIS, Jones 2012), the
# background kernel's radiation_fields (Mathis83) and miepython's version (DL84 Q_abs), as OPTICS_MODULES does: every
# cached table was renamed then (the old files were kept; a graphite, a silicate and an isrf table rebuilt bit for bit).
# Since 2026-12-12 (merged audit CODE B10) the key also holds the dielectric-file parser the yields read DL84's files
# with (dust_oppacity.read_dielectric_file), the Henke extension and the coated Mie of the THEMIS and Jones 2012 optics,
# and the carbon composition of Jones 2012 (carbon_heat_capacity); the caches were relinked to the new names the same
# way (the old files kept).
PHYSICS_MODULES = ("pycalima.models.dust_charge.rt_group_charging", "pycalima.models.dust_charge.wdb06_yields",
                   "pycalima.models.dust_charge.wdb06_atomic", "pycalima.models.dust_charge.shared_physics",
                   "pycalima.models.dust_charge.coulomb_focusing", "pycalima.models.dust_radiation.themis_optics",
                   "pycalima.models.dust_radiation.jones2012_optics", "pycalima.models.tools.radiation_fields",
                   "pycalima.models.dust_radiation.dust_oppacity", "pycalima.models.tools.henke_extension",
                   "pycalima.models.tools.coated_mie", "pycalima.models.dust_radiation.carbon_heat_capacity")
PHYSICS_DATA = (("external_data", "wdb06"), ("optical_props", "draine_lee_1984"))


@functools.lru_cache(maxsize=1)
def physics_hash():
    """sha1 (10 hex digits) of ``PHYSICS_MODULES``' source, miepython's version and ``PHYSICS_DATA``'s files: the
    tables' physics."""
    import miepython

    h = hashlib.sha1()
    for name in PHYSICS_MODULES:
        h.update(name.encode())
        h.update(Path(importlib.import_module(name).__file__).read_bytes())
    h.update(f"miepython {miepython.__version__}".encode())
    for parts in PHYSICS_DATA:
        root = _paths.get_data_root().joinpath(*parts)
        for f in sorted(q for q in root.rglob("*") if q.is_file()):
            h.update(str(f.relative_to(root)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:10]


def _table_path(material, a, L0, L1, u_grid=None):
    u = U_GRID if u_grid is None else u_grid
    key = hashlib.sha1(np.asarray([*L0, *L1, u["n"], u["u_min"], u["u_max"]], float).tobytes()).hexdigest()[:10]
    return _cache_dir() / f"{material}_{a:.6e}_{key}_{physics_hash()}_v{rg.FORMAT_VERSION}.npz"


#: tabulated arrays safe to store in float32 (P_tr stays float64 so 1 - P_tr remains accurate at 1e9 K)
_FLOAT32_SAFE_KEYS = ("K", "H", "K_bg", "H_bg", "delta", "f_cool", "E_bar", "stick_n", "stick_e")
#: hot-gas arrays indexed by (log10_Thot, U)
_HOT_KEYS = ("delta", "P_tr", "f_cool", "E_bar", "stick_n", "stick_e")


def _compact_table(tab, dtype):
    """Return a shallow copy of ``tab`` with float32-safe arrays cast to ``dtype`` (P_tr stays float64)."""
    if dtype is None or np.dtype(dtype) == np.dtype(np.float64):
        return tab
    out = dict(tab)
    for k in _FLOAT32_SAFE_KEYS:
        if k in out:
            out[k] = np.asarray(out[k], dtype=dtype)
    return out


def bin_table(material, a, L0=AGN_GROUP_L0, L1=AGN_GROUP_L1, cache=True, u_grid=None, dtype=None):
    """rt_group_charging table of one radius, from the disk cache if present. ``u_grid``: its potentials, a dict
    (n, u_min, u_max) of ``rt_group_charging.u_grid``; default ``U_GRID`` (``RAMSES_U_GRID``: RAMSES's). ``dtype``:
    optional float dtype (e.g. ``np.float32``) for the float32-safe kernels (``P_tr`` stays ``float64``)."""
    u = U_GRID if u_grid is None else u_grid
    path = _table_path(material, a, L0, L1, u)
    if cache and path.exists():
        with np.load(path, allow_pickle=False) as z:
            tab = {k: z[k] for k in z.files}
        for k in ("version", "Zmin", "Zmax", "a", "W"):
            tab[k] = float(tab[k])
        tab["material"] = str(tab["material"])
        tab["label"] = str(tab["label"])
        return _compact_table(tab, dtype)
    tab = rg.build_bin_table(material, a, L0, L1, U=rg.u_grid(n=u["n"], u_min=u["u_min"], u_max=u["u_max"]))
    if cache:
        np.savez(path, **{k: np.asarray(v) for k, v in tab.items()})
    return _compact_table(tab, dtype)


class ChargingModel:
    """Charge solves for one material on a grid of radii [cm].

    lattice: the solver of ``rt_group_charging.GroupChargingTable.solve``. True (default): LG5 (RAMSES
    rtg_lattice), the rates at the 5 (7) integer charges around the mode of P(Z), 2-4x cheaper than the full solve
    and within the documented charging-parameter uncertainties of the exact P(Z) (95th percentile of the error in <Z>:
    0.11 charges in diffuse gas, against the full solve's 0.03). False: the full WDB06rt solve (root, width, a window grown
    to its tails), RAMSES's default without the GSD (NGSD=0; with NGSD=1 its default is LG5, as here)."""

    def __init__(self, material, a_grid, groups=AGN_GROUPS, cache=True, lattice=True, u_grid=None,
                 recomb_gate=False):
        self.material = material
        self.lattice = bool(lattice)
        self.recomb_gate = bool(recomb_gate)
        self.wdb06_material = charging_material(material)
        self.a = np.asarray(a_grid, float)
        self.L0, self.L1 = (np.asarray(g, float) for g in groups)
        self.tables = [rg.GroupChargingTable(bin_table(self.wdb06_material, float(ai),
                                                       self.L0, self.L1, cache, u_grid))
                       for ai in self.a]
        self._egy = None
        self._warm = [None] * self.a.size

    def solve(self, photons: PhotonGroups, T, n_e, ions: Sequence = None, G0_bg=0.0,
              c_red=C_CGS) -> "ChargeState":
        """Equilibrium P(Z) at every radius. ``ions``: (n [cm^-3], charge,
        mass [g]) of the ions captured by grains; default H+ with n = n_e. Each radius starts from its last
        solve, or else from the previous radius's Z* scaled by the size ratio, as RAMSES's dust_interface (the
        result does not depend on the start; it saves the search over the whole charge range)."""
        if not (np.allclose(photons.L0, self.L0) and np.allclose(photons.L1, self.L1)):
            raise ValueError("photon groups differ from the tables' groups")
        if self._egy is None or not np.allclose(self._egy, photons.egy):
            for gt in self.tables:
                gt.set_group_energies(photons.egy)
            self._egy = np.array(photons.egy, float)
        ions = [(n_e, 1.0, M_H)] if ions is None else list(ions)
        res = []
        for k, gt in enumerate(self.tables):
            zg = res[-1]["Zstar"] * self.a[k] / self.a[k - 1] if res else None
            r = gt.solve(photons.N, c_red, T, n_e, ions, G0_bg=G0_bg, recomb=None, Z_guess=zg,
                         warm=self._warm[k], lattice=self.lattice, recomb_gate=self.recomb_gate)
            self._warm[k] = r
            res.append(r)
        return ChargeState(self, res, dict(T=float(T), n_e=float(n_e), ions=ions,
                                            G0_bg=float(G0_bg), N=np.array(photons.N, float),
                                            c_red=float(c_red), recomb_gate=self.recomb_gate))


#: the tabulated arrays that are per grain (photoemission and its heating): blended per unit area
_PER_GRAIN_KEYS = ("K", "H", "K_bg", "H_bg")


def blend_table(t_lo, t_hi, a, egy=None, T=None):
    """A bin table at radius a [cm] between the tables of two radii a_lo <= a <= a_hi on the same potential grid.

    The tabulated arrays are taken linear in ln a on that grid (always upcast to float64):

    - the photoemission kernels K, H, K_bg and H_bg, per unit area (they are per grain, so they scale with a^2);
    - the hot-gas factors and the group energies, as they are.

    When ``egy`` (per-group mean photon energies [eV]) is given, only the two T_s columns bracketing each ``egy[g]``
    are blended and collapsed into 2-D ``Kg`` and ``Hg`` arrays (OPT L0), avoiding allocating full 3-D ``K`` and ``H``.
    When ``T`` [K] is given, only the two ``log10_Thot`` rows bracketing ``log10(T)`` are blended.

    The analytic parts are recomputed at a: W, Zmin, Zmax and the recombination thresholds. At a = a_lo the result
    is t_lo, up to round-off."""
    for k in ("U", "L0", "L1", "log10_Ts", "log10_Thot"):
        if not np.allclose(t_lo[k], t_hi[k]):
            raise ValueError(f"tables differ in {k!r}")
    if any((k in t_lo) != (k in t_hi) for k in rg.KEV_KEYS):
        raise ValueError("tables differ in their electron sticking (stick_n, stick_e)")
    keys = rg.TABULATED_KEYS + tuple(k for k in rg.KEV_KEYS if k in t_lo)
    a0, a1, a = float(t_lo["a"]), float(t_hi["a"]), float(a)
    w = 0.0 if a1 == a0 else math.log(a / a0) / math.log(a1 / a0)
    c0, c1 = (1.0 - w) * (a * a) / (a0 * a0), w * (a * a) / (a1 * a1)
    out = {k: v for k, v in t_lo.items() if k not in keys}
    egy_arr = (1.0 - w) * np.asarray(t_lo["egy"], dtype=np.float64) + w * np.asarray(t_hi["egy"], dtype=np.float64)
    out["egy"] = egy_arr
    if egy is not None:
        egy_in = np.asarray(egy, dtype=np.float64)
        nG = egy_arr.shape[0]
        nU = int(np.asarray(t_lo["U"]).size)
        Kg = np.empty((nG, nU), dtype=np.float64)
        Hg = np.empty((nG, nU), dtype=np.float64)
        K_lo, K_hi = t_lo["K"], t_hi["K"]
        H_lo, H_hi = t_lo["H"], t_hi["H"]
        for g in range(nG):
            e = egy_arr[g]
            eg = min(max(float(egy_in[g]), e[0]), e[-1])
            j = int(np.clip(np.searchsorted(e, eg) - 1, 0, e.size - 2))
            wj = 0.0 if e[j + 1] == e[j] else (eg - e[j]) / (e[j + 1] - e[j])
            k0 = c0 * np.asarray(K_lo[g, j], dtype=np.float64) + c1 * np.asarray(K_hi[g, j], dtype=np.float64)
            k1 = c0 * np.asarray(K_lo[g, j + 1], dtype=np.float64) + c1 * np.asarray(K_hi[g, j + 1], dtype=np.float64)
            h0 = c0 * np.asarray(H_lo[g, j], dtype=np.float64) + c1 * np.asarray(H_hi[g, j], dtype=np.float64)
            h1 = c0 * np.asarray(H_lo[g, j + 1], dtype=np.float64) + c1 * np.asarray(H_hi[g, j + 1], dtype=np.float64)
            Kg[g] = (1.0 - wj) * k0 + wj * k1
            Hg[g] = (1.0 - wj) * h0 + wj * h1
        out["Kg"] = Kg
        out["Hg"] = Hg
        out["egy_collapsed"] = egy_in.copy()
    else:
        for k in ("K", "H"):
            out[k] = c0 * np.asarray(t_lo[k], dtype=np.float64) + c1 * np.asarray(t_hi[k], dtype=np.float64)
    for k in ("K_bg", "H_bg"):
        out[k] = c0 * np.asarray(t_lo[k], dtype=np.float64) + c1 * np.asarray(t_hi[k], dtype=np.float64)
    hot_slice = None
    lt = np.asarray(t_lo["log10_Thot"], dtype=np.float64)
    if T is not None and lt.size >= 2:
        y = min(max(math.log10(float(T)), float(lt[0])), float(lt[-1]))
        kT = int(np.clip(np.searchsorted(lt, y, side="right") - 1, 0, lt.size - 2))
        hot_slice = slice(kT, kT + 2)
        out["log10_Thot"] = lt[hot_slice].copy()
    handled = {"egy", "K", "H", "K_bg", "H_bg"}
    for k in _HOT_KEYS:
        if k not in t_lo:
            continue
        handled.add(k)
        use_slice = hot_slice is not None and np.ndim(t_lo[k]) >= 1 and np.shape(t_lo[k])[0] == lt.size
        lo = np.asarray(t_lo[k][hot_slice] if use_slice else t_lo[k], dtype=np.float64)
        hi = np.asarray(t_hi[k][hot_slice] if use_slice else t_hi[k], dtype=np.float64)
        out[k] = (1.0 - w) * lo + w * hi
    for k in keys:
        if k not in handled:
            out[k] = (1.0 - w) * np.asarray(t_lo[k], dtype=np.float64) + w * np.asarray(t_hi[k], dtype=np.float64)
    material, U = t_lo["material"], np.asarray(t_lo["U"], dtype=np.float64)
    W, Zmin, Zmax = rg._charge_bounds(material, a, U, np.asarray(t_lo["L1"], dtype=np.float64))
    out.update(a=a, W=float(W), Zmin=Zmin, Zmax=Zmax,
               recomb_Zth=rg.recombination_thresholds(material, a, W, Zmin, Zmax))
    return out


#: the 3-point Gauss-Hermite rule of a Gaussian (exact for polynomials up to degree 5): offsets in sigma, weights
GH3_X = math.sqrt(3.0) * np.array([-1.0, 0.0, 1.0])
GH3_W = np.array([1.0, 4.0, 1.0]) / 6.0
#: the closures of a wide P(Z)'s heating and cooling (``AreaNodeCharging(wide=...)``)
WIDE_CLOSURES = ("gh3", "mean")

#: RAMSES's cap on the P(Z) a run keeps for the growth's Coulomb factors (dustbin_types GSD_NPZ; sigma above about
#: 69): a wider P(Z) takes staging's Gaussian WD99 factors (``ChargeState.ion_focusing(cap=...)``; review M2)
NPZ_CAP = 1024


def wide_gh3(gt, r):
    """Gamma and Lambda of a wide P(Z) (``r["discrete"]`` False) as the 3-point Gauss-Hermite average over the
    Gaussian of its <Z> and sigma: weights (1, 4, 1)/6 at <Z> + sigma 3^1/2 (-1, 0, 1). ``rt_group_charging``'s
    closure takes them at <Z>, 5-8 % low for 10-200 nm grains in cold gas (CALIMA_GSD_dev
    studies/charging_nort_20261130, F18). The central node is the closure's own value at <Z>; the outer two, clipped
    to the bin's (Zmin, Zmax), take the rates linear between the integer charges around them: P(Z) lives on the
    integers, and the kernels' continuation between them is not monotone (Lambda between Z = -1 and 0 peaks, 2.5x
    its value at either integer, for a 0.1 um graphite grain at 9e3 K: CALIMA_GSD_dev studies/ramses_p5_20261130).
    ``gt``: the ``GroupChargingTable`` of the solve ``r``, still at its cell. ``r`` is updated in place
    (Lambda_auto and the d/d ln T stay the closure's); a discrete P(Z) is left as it is. Returns r."""
    if r["discrete"]:
        return r
    zmin, zmax = float(gt.t["Zmin"]), float(gt.t["Zmax"])
    z = np.clip(r["Zmean"] + r["Zsigma"] * GH3_X[[0, 2]], zmin, zmax)
    z0 = np.minimum(np.floor(z), zmax - 1.0)
    f = z - z0
    h, c = gt._heating_cooling_arr(np.concatenate([z0, z0 + 1.0]))
    hk = (1.0 - f) * h[:2] + f * h[2:]
    ck = (1.0 - f) * c[:2] + f * c[2:]
    r["Gamma"] = float(GH3_W[0] * hk[0] + GH3_W[1] * r["Gamma"] + GH3_W[2] * hk[1])
    r["Lambda"] = float(GH3_W[0] * ck[0] + GH3_W[1] * r["Lambda"] + GH3_W[2] * ck[1])
    return r


def effective_ions(ions):
    """The charge solve's ions with every singly charged ion as one H+ of density n_eff = sum n_i (m_H/m_i)^1/2.

    The capture current of a z = 1 ion differs between species only by its thermal speed (the sticking is 1 and the
    Coulomb factor J~(Z, 1, tau) depends on T alone), so the charge balance sees the z = 1 ions only through n_eff:
    exact up to round-off (CALIMA_GSD_dev studies/charging_nort_20261130, follow-up 2). Ions of other charges are
    kept as they are. ``ions``: [(n [cm^-3], z, m [g])] (or 4-tuples with species/Zth, ignored here); returns
    [(n_eff, 1, M_H)] and the ions with z != 1, in order. The grain-assisted recombination is per ion species
    (``RECOMB_IONS``) and does not use this list."""
    parsed = [(float(item[0]), float(item[1]), float(item[2])) for item in ions]
    n_eff = 0.0
    for n, z, m in parsed:
        if z == 1.0:
            n_eff += n * math.sqrt(M_H / m)
    return [(n_eff, 1.0, M_H)] + [(n, z, m) for n, z, m in parsed if z != 1.0]


#: ionisation-potential channel grouping for CODE A3 (recomb_gate=True)
_RECOMB_SPECIES = frozenset(name for name, _, _ in rg.RECOMB_IONS)


def effective_ions_split(ions):
    """IP-aware reduction of ``ions`` for ``recomb_gate=True`` (CODE A3).

    Accepts 3-tuples ``(n, z, m)`` (treated as high-IP ungated / ``"H"``) or 4-tuples ``(n, z, m, tag)`` where
    ``tag`` is a ``rt_group_charging.RECOMB_IONS`` species name (e.g. ``"H"``, ``"He"``, ``"C"``, ``"Mg"``, ``"Si"``,
    ``"Fe"``) or a numeric threshold charge ``Z_th``. Singly charged ions sharing the same tag are summed into one
    effective H+ channel ``(n_eff, 1.0, M_H, tag)``; higher-charge ions are kept as given."""
    buckets = {}
    order = []
    rest = []
    for item in ions:
        n, z, m = float(item[0]), float(item[1]), float(item[2])
        tag = item[3] if len(item) >= 4 else None
        if z == 1.0:
            key = tag
            if key not in buckets:
                buckets[key] = 0.0
                order.append(key)
            buckets[key] += n * math.sqrt(M_H / m)
        else:
            rest.append((n, z, m) if tag is None else (n, z, m, tag))
    out = [(buckets[k], 1.0, M_H) if k is None else (buckets[k], 1.0, M_H, k) for k in order]
    return out + rest


#: the photodesorption band's lower edge [eV]: RAMSES's G0_total, the local field of the ice coverage, sums the groups
#: whose mean energy lies in (5.6, 13.6) eV (rtz_cooling_module); a bound of F22's photo-threshold (``cell.photo_active``)
PD_BAND_LO = 5.6
#: the radii per bin of ``photo_threshold``'s scan (RAMSES's GSD_PHOTO_SCAN)
N_PHOTO_SCAN = 256


def photo_threshold(material, a_lo, a_hi, n=N_PHOTO_SCAN):
    """F22's photo-threshold of a bin [a_lo, a_hi] [cm] of ``material`` (a ``wdb06_yields`` label) [eV]: the smallest
    photoemission threshold of a neutral grain, IP(Z = 0, a) (WDB06 eq. 2, with the size term the kernels use:
    ``wdb06_yields.ionisation_potential``), over n radii from a_lo to a_hi (uniform in ln a, both edges exact). A
    photon group whose upper bound exceeds the smallest of these and of ``PD_BAND_LO`` is photo-active
    (``cell.photo_active``; F22 on the UV groups, the user's choice of 2026-12-11). RAMSES computes the same
    (dust_charging's rtgroups_gsd_photo).

    Photodetachment from Z < 0 is left out (the user's decision of 2026-12-11): from the most negative charge the
    solver allows, Zmin, it needs only ~0.85 eV on silicate near 1.1 nm (Zmin = -3), which would keep the IR group
    (0.1-1 eV) active in every layout (s14, carbon7, the p5 bench). In cold and hot cells without UV its effect is
    nil: with only the IR group filled (N_1 = 1e-2 and 1e2 cm^-3) against no photons, on s14's silicate bin 0 at
    1.05-1.6 nm (RAMSES's U grid), <Z> and Gamma are identical in double precision at 15 K (n_e 1e-3 cm^-3), 80 K
    (0.024), 3e5 K, 1e6 K and 1e7 K, as P(Zmin) underflows. In warm ionised gas, where electron capture takes the
    small grains to Zmin, it is not: at a ~ 1.1 nm, |d<Z>| is 7.5e-3 (N_1 = 1) and 0.16 (N_1 = 1e2) at 8e3 K (n_e
    0.1), 1.5e-3 and 0.12 at 3e4 K, 1e-5 and 1.28 at 1e5 K (n_e 1), Gamma below 3e-19 erg/s per grain: such a cell
    with IR photons only and no UV background is F22, its IR group zeroed in the charge."""
    from pycalima.models.dust_charge import wdb06_yields as wy

    la, lb = math.log(a_lo), math.log(a_hi)
    radii = np.exp(la + np.arange(n) * ((lb - la) / (n - 1)))
    radii[0], radii[-1] = a_lo, a_hi
    W = float(wy.MATERIALS[material]["W"])
    return min(float(wy.ionisation_potential(W, 0.0, float(a), material)) for a in radii)


class AreaNodeCharging:
    """One charge solve per bin at its area node, the grain-rate method of RAMSES (decided 2026-11-18).

    Each bin's tables are built at ``radii_per_bin`` radii, spaced geometrically from the bin's lower edge to its
    upper edge and cached on disk. One count applies to every bin, or a list gives one per bin. The default is 3 (the
    user's decision of 2026-12-10; it was 5): the s14 layout (graphite and silicate on the stretched 14-bin grid) is
    exported at 2, the carbon7 layout (graphite and silicate on CarbonLayout's 7 grain bins) at 3 (``export_ramses``).

    Per cell, each bin's table at its area node a* (``closures.area_node``) is blended from the two bracketing radii
    (``blend_table``) and solved once, with LG5 by default as in ``ChargingModel``. A bin's area-like rates are its
    weight w = int a^2 dN / a*^2 times the single-grain rates at a*; this is exact for rates proportional to a^2 and
    to a^3.

    ``wide``: the heating and cooling of a wide P(Z), "gh3" (default: ``wide_gh3``, the 3-point Gauss-Hermite average)
    or "mean" (``rt_group_charging``'s, at <Z>). The solve's ions are reduced to one effective H+ (``effective_ions``),
    as RAMSES passes them with NGSD=1: give the cell's every singly charged ion (None: H+ at n_e, labelled).

    The covalent a-C(:H) bins ``gap_bins`` follow the cell's band gap (precool's hydrogen equilibrium). Their tables
    are also built for the intermediate materials ``acx<E_g>`` (``wdb06_yields``, labelled) at ``gap_nodes``; 5 nodes
    keep the heating and cooling within 1 % (decided 2026-10-30). A solve with ``gaps`` blends each such bin's table in
    radius at the two bracketing band-gap nodes, then linearly in the H/C between them
    (``rt_group_charging.interpolate_bin_tables``); the analytic parts are the acx material's at the cell's gap.

    ``u_grid``: the tables' potentials (``bin_table``; default ``U_GRID``, ``RAMSES_U_GRID`` for RAMSES's).
    ``solve(..., recomb="cell")`` also gives each bin's grain-assisted recombination at its area node
    (``ChargeState.alpha``, per grain), as RAMSES with dust_ion_recombination: the Gaussian estimate of a wide P(Z),
    refined by the fit for the wide bins that carry more than ``rt_group_charging.RECOMB_IMPORTANT`` of the cell's
    rate of some ion (``rt_group_charging.solve_cell``'s gate, the bins weighted by w)."""

    def __init__(self, material, grid, radii_per_bin=3, groups=AGN_GROUPS, cache=True, lattice=True, method=None,
                 gap_bins=(), gap_nodes=ACX_GAP_NODES, u_grid=None, wide="gh3", dtype=np.float32,
                 shared_pool=None, recomb_gate=False):
        counts = np.broadcast_to(np.asarray(radii_per_bin, int), (grid.n_bins,))
        if np.any(counts < 2):
            raise ValueError("radii_per_bin must be at least 2 (the bin's edges)")
        if wide not in WIDE_CLOSURES:
            raise ValueError(f"wide must be one of {WIDE_CLOSURES}")
        self.material, self.grid, self.method = material, grid, method
        self.wdb06_material = charging_material(material)
        self.lattice = bool(lattice)
        self.wide = wide
        self.dtype = None if dtype is None else np.dtype(dtype)
        self.recomb_gate = bool(recomb_gate)
        self.L0, self.L1 = (np.asarray(g, float) for g in groups)
        a_e = grid.a_edges
        self.node_radii = [np.geomspace(a_e[i], a_e[i + 1], int(counts[i])) for i in range(grid.n_bins)]
        self.u_grid = U_GRID if u_grid is None else dict(u_grid)
        pool = {} if shared_pool is None else shared_pool
        self._pool = pool
        u_key = (int(self.u_grid["n"]), float(self.u_grid["u_min"]), float(self.u_grid["u_max"]))
        g_key = (tuple(self.L0.tolist()), tuple(self.L1.tolist()), u_key, str(self.dtype))

        def _get_pooled(mat, r_val):
            rk = (mat, float(r_val).hex(), g_key)
            if rk not in pool:
                pool[rk] = bin_table(mat, float(r_val), self.L0, self.L1, cache, self.u_grid, dtype=self.dtype)
            return pool[rk]

        self.node_tables = [[_get_pooled(self.wdb06_material, r) for r in radii] for radii in self.node_radii]
        self.unique_radii = np.unique(np.concatenate(self.node_radii))
        from pycalima.models.dust_charge import wdb06_yields as wy

        self.gap_bins = np.asarray(gap_bins, int)
        self.gap_nodes = np.asarray(gap_nodes, float)
        self.gap_tables = {int(i): [[_get_pooled(wy.acx_label(e), r)
                                     for r in self.node_radii[i]] for e in self.gap_nodes] for i in self.gap_bins}

    def table_bytes(self) -> int:
        """Total byte size of the unique tabulated arrays held in memory by this instance."""
        seen = set()
        total = 0

        def _acc(tab):
            nonlocal total
            if id(tab) in seen:
                return
            seen.add(id(tab))
            for v in tab.values():
                if isinstance(v, np.ndarray):
                    total += v.nbytes

        for row in self.node_tables:
            for tab in row:
                _acc(tab)
        for rows in self.gap_tables.values():
            for row in rows:
                for tab in row:
                    _acc(tab)
        return total

    @functools.cached_property
    def photo_threshold(self) -> float:
        """F22's photo-threshold of these bins [eV] (``photo_threshold``, the user's choice of 2026-12-11): the smallest
        over the bins, from each bin's lowest to its highest table radius, the covalent bins' at every band-gap node
        (their ``acx<E_g>`` materials) included. Computed once, on first use."""
        from pycalima.models.dust_charge import wdb06_yields as wy

        e = [photo_threshold(self.wdb06_material, float(t[0]["a"]), float(t[-1]["a"])) for t in self.node_tables]
        e += [photo_threshold(wy.acx_label(g), float(t[0]["a"]), float(t[-1]["a"]))
              for i in self.gap_bins for g, t in zip(self.gap_nodes, self.gap_tables[int(i)], strict=True)]
        return min(e)

    def table_at(self, i, a, gap=None, egy=None, T=None):
        """Bin i's table at radius a, which must lie inside the bin; for a covalent bin with ``gap`` [eV], at that
        band gap. Optional ``egy`` and ``T`` restrict blending to the bracketing energy and temperature slices
        (OPT L0)."""
        r = self.node_radii[i]
        j = int(np.clip(np.searchsorted(r, a, side="right") - 1, 0, r.size - 2))
        if gap is None or int(i) not in self.gap_tables:
            return blend_table(self.node_tables[i][j], self.node_tables[i][j + 1], a, egy=egy, T=T)
        from pycalima.models.dust_charge import wdb06_yields as wy
        from pycalima.models.dust_radiation import jones2012_optics as jo

        g = self.gap_nodes
        e = float(np.clip(gap, g[0], g[-1]))
        k = int(np.clip(np.searchsorted(g, e, side="right") - 1, 0, g.size - 2))
        lo, hi = (blend_table(self.gap_tables[int(i)][q][j], self.gap_tables[int(i)][q][j + 1], a, egy=egy, T=T)
                  for q in (k, k + 1))
        x0, x1, x = (float(jo.h_per_carbon(a, v)) for v in (g[k], g[k + 1], e))
        w = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
        return rg.interpolate_bin_tables(lo, hi, w, wy.acx_label(e))

    def solve(self, N, M, photons: PhotonGroups, T, n_e, ions: Sequence | None = None, G0_bg=0.0, c_red=C_CGS,
              gaps=None, recomb=None):
        """The charge state at every bin's area node, and the bins' weights: (``ChargeState`` on the area nodes,
        w [cm^-3]). A bin's photoelectric heating is w_i Gamma_i, and likewise for the other area-like rates.
        ``gaps`` [eV]: the band gaps of the ``gap_bins``, in order (None: their base material). ``recomb``: None (no
        recombination), or "cell" (the class doc: ``ChargeState.alpha``).

        Each solve gets its own tables, so an earlier state keeps its own cell when the model solves another one."""
        if not (np.allclose(photons.L0, self.L0) and np.allclose(photons.L1, self.L1)):
            raise ValueError("photon groups differ from the tables' groups")
        from types import SimpleNamespace

        from .closures import area_node

        a_star, w = area_node(self.grid, N, M, self.method)
        gap_of = {} if gaps is None else dict(zip(self.gap_bins.tolist(), np.asarray(gaps, float), strict=True))
        tables = [rg.GroupChargingTable(self.table_at(i, a, gap_of.get(i), egy=photons.egy, T=T), egy=photons.egy)
                  for i, a in enumerate(a_star)]
        if recomb not in (None, "cell"):
            raise ValueError("recomb must be None or 'cell'")
        raw_ions = [(n_e, 1.0, M_H)] if ions is None else ions
        ions = effective_ions_split(raw_ions) if self.recomb_gate else effective_ions(raw_ions)
        res = [gt.solve(photons.N, c_red, T, n_e, ions, G0_bg=G0_bg, recomb=None if recomb is None else "gauss",
                        lattice=self.lattice, recomb_gate=self.recomb_gate) for gt in tables]
        if self.wide == "gh3":
            for gt, r in zip(tables, res):
                wide_gh3(gt, r)
        if recomb == "cell":
            _refine_important(tables, res, w)
        env = dict(T=float(T), n_e=float(n_e), ions=ions, G0_bg=float(G0_bg), N=np.array(photons.N, float),
                   c_red=float(c_red), recomb_gate=self.recomb_gate)
        return ChargeState(SimpleNamespace(a=a_star, tables=tables, lattice=self.lattice), res, env), w

    def solve_radii(self, i, radii, photons: PhotonGroups, T, n_e, ions: Sequence | None = None, G0_bg=0.0,
                    c_red=C_CGS, gap=None):
        """The charge state of bin i's grains at ``radii`` inside the bin (its tables blended in radius, as at the
        area node), as a ``ChargeState`` on those radii: for rates that vary too steeply across a bin for its area
        node alone (the Coulomb explosion; ``cell.precool``). Its heating and cooling are not used: they stay the
        solve's closure (no ``wide_gh3``)."""
        if not (np.allclose(photons.L0, self.L0) and np.allclose(photons.L1, self.L1)):
            raise ValueError("photon groups differ from the tables' groups")
        from types import SimpleNamespace

        radii = np.asarray(radii, float)
        tables = [rg.GroupChargingTable(self.table_at(i, float(a), gap, egy=photons.egy, T=T), egy=photons.egy)
                  for a in radii]
        raw_ions = [(n_e, 1.0, M_H)] if ions is None else ions
        ions = effective_ions_split(raw_ions) if self.recomb_gate else effective_ions(raw_ions)
        res = [gt.solve(photons.N, c_red, T, n_e, ions, G0_bg=G0_bg, recomb=None, lattice=self.lattice,
                        recomb_gate=self.recomb_gate)
               for gt in tables]
        env = dict(T=float(T), n_e=float(n_e), ions=ions, G0_bg=float(G0_bg), N=np.array(photons.N, float),
                   c_red=float(c_red), recomb_gate=self.recomb_gate)
        return ChargeState(SimpleNamespace(a=radii, tables=tables, lattice=self.lattice), res, env)


def _refine_important(tables, res, w):
    """RAMSES's importance gate (``rt_group_charging.solve_cell``) on area-node solves made with recomb="gauss": the
    wide bins that carry more than RECOMB_IMPORTANT of the cell's rate w_i alpha_i of some ion get the fit."""
    rate = np.array([wi * r["alpha_rec"] for wi, r in zip(w, res)])
    tot = rate.sum(axis=0)
    share = np.divide(rate, tot, out=np.zeros_like(rate), where=tot > 0)
    for gt, r, sh in zip(tables, res, share):
        r["refined"] = bool((not r["discrete"]) and sh.max() > rg.RECOMB_IMPORTANT)
        if r["refined"]:
            gt.refine_recombination(r, None)


def model_distribution(gt, Zstar, sigma, kw, gw, kx=(), gx=(), tail=1e-12):
    """The model P(Z) of a wide LG5 solve (``ChargeState.model_distribution``) on table ``gt``, whose cell is set:
    (charges, P). ``kw``, ``gw``: the window's charges and g there; ``kx``, ``gx``: the outer nodes."""
    t = gt.t
    klo, khi = rg._nint(t["Zmin"]), rg._nint(t["Zmax"])
    lo = int(max(t["Zmin"], np.floor(Zstar - 8 * sigma - 10)))
    hi = int(min(t["Zmax"], np.ceil(Zstar + 8 * sigma + 10)))
    # the nodes in _tail_sums' order (the first value at a charge is kept): the window, the kink charges -2 .. 1
    # within lo .. hi-1, the outer nodes, two charges between the kink and the window
    kw = [int(round(float(x))) for x in kw]
    nodes = {k: float(g) for k, g in zip(kw, gw)}
    for kq in range(-2, 2):
        if kw[0] <= kq <= kw[-1] or kq < klo or kq + 1 > khi or kq < lo or kq > hi - 1:
            continue
        nodes[kq] = float(gt._gi(kq))
    for kq, g in zip(kx, gx):
        kq = int(round(float(kq)))
        if kq < klo or kq + 1 > khi or kq in nodes:
            continue
        nodes[kq] = float(g)
    if kw[0] > 1 and lo <= 1:
        a0, b0 = 1, kw[0]
        for q in (1, 2):
            kq = rg._nint(a0 + (b0 - a0) * q / 3.0)
            if kq <= a0 or kq >= b0 or kq in nodes:
                continue
            nodes[kq] = float(gt._gi(kq))
    xn = np.array(sorted(nodes), dtype=float)
    yn = np.array([nodes[int(x)] for x in xn])
    nn = xn.size
    dk = np.zeros(nn)
    dk[0] = (yn[1] - yn[0]) / (xn[1] - xn[0])
    dk[-1] = (yn[-1] - yn[-2]) / (xn[-1] - xn[-2])
    for i in range(1, nn - 1):
        s0 = (yn[i] - yn[i - 1]) / (xn[i] - xn[i - 1])
        s1 = (yn[i + 1] - yn[i]) / (xn[i + 1] - xn[i])
        if s0 * s1 > 0.0:
            w1 = 2.0 * (xn[i + 1] - xn[i]) + (xn[i] - xn[i - 1])
            w2 = (xn[i + 1] - xn[i]) + 2.0 * (xn[i] - xn[i - 1])
            dk[i] = (w1 + w2) / (w1 / s0 + w2 / s1)

    def gmod(kz):
        xx = float(kz)
        if xx <= xn[0]:
            return yn[0] + dk[0] * (xx - xn[0])
        if xx >= xn[-1]:
            return yn[-1] + dk[-1] * (xx - xn[-1])
        i = int(np.searchsorted(xn, xx, side="right")) - 1
        hh = xn[i + 1] - xn[i]
        ww = (xx - xn[i]) / hh
        return ((2.0 * ww ** 3 - 3.0 * ww ** 2 + 1.0) * yn[i] + (ww ** 3 - 2.0 * ww ** 2 + ww) * hh * dk[i]
                + (-2.0 * ww ** 3 + 3.0 * ww ** 2) * yn[i + 1] + (ww ** 3 - ww ** 2) * hh * dk[i + 1])

    Z = np.arange(lo, hi + 1, dtype=float)
    lnf = np.zeros(Z.size)
    for j in range(1, Z.size):
        lnf[j] = lnf[j - 1] + gmod(lo + j - 1)
    lnf -= lnf.max()
    keep = lnf > np.log(tail)
    P = np.exp(lnf[keep])
    return Z[keep], P / P.sum()


class ChargeState:
    """Charge distributions on a ``ChargingModel``'s radius grid. ``alpha`` [bins, ions] (cm^3 s^-1 per grain, the
    ions of ``rt_group_charging.RECOMB_IONS``): the grain-assisted recombination, where the solve computed it
    (``AreaNodeCharging.solve(recomb="cell")``), else None."""

    def __init__(self, model, results, env):
        self.model = model
        self.results = results
        self.env = env
        self.a = model.a
        self.Zmean = np.array([r["Zmean"] for r in results])
        self.Zsigma = np.array([r["Zsigma"] for r in results])
        self.discrete = np.array([r["discrete"] for r in results])
        self.Gamma = np.array([r["Gamma"] for r in results])        # photoelectric heating [erg/s]
        self._Lambda = None                   # recombination cooling [erg/s]: ``Lambda``, from the results when read
        al = [r.get("alpha_rec") for r in results]
        self.alpha = None if not al or any(x is None for x in al) else np.array(al, float)
        self.z_top = None                     # the charge cap of ``capped`` (None: the solve's P(Z))
        self._capped = frozenset()
        self._dist_cache = {}                 # cached (Z, P) per (k, model) for repeated ion_focusing calls

    @property
    def Lambda(self):
        """The recombination cooling per grain [erg/s] at each radius: the solve's Lambda + Lambda_auto, or the capped
        one (``capped``). Read from the results on first use, so a state built from results without them (a stub
        that only charges) still works."""
        if self._Lambda is None:
            self._Lambda = np.array([r["Lambda"] + r["Lambda_auto"] for r in self.results])
        return self._Lambda

    @Lambda.setter
    def Lambda(self, value):
        self._Lambda = value

    def _interp(self, y, a):
        return np.interp(np.log(np.asarray(a, float)), np.log(self.a), y)

    def mean_charge(self, a):
        return self._interp(self.Zmean, a)

    def charge_width(self, a):
        return self._interp(self.Zsigma, a)

    def potential_volts(self, a):
        """Mean grain potential U = <Z> e / a [V]."""
        a = np.asarray(a, float)
        return self.mean_charge(a) * rg.E2_EV_CM / a

    def charge_points(self, a):
        """Three Gauss-Hermite charges and weights per radius (exact mean,
        variance and fourth moment of a Gaussian of the same <Z>, sigma):
        arrays (Z[..., 3], w[3])."""
        mu = self.mean_charge(a)
        sg = self.charge_width(a)
        off = np.sqrt(3.0) * np.array([-1.0, 0.0, 1.0])
        return mu[..., None] + sg[..., None] * off, np.array([1.0, 4.0, 1.0]) / 6.0

    def collision_charges(self, a, min_weight=1e-10):
        """CODE A2: exact discrete integer (Z, P) for narrow distributions (``self.discrete`` True, i.e. sigma < 3)
        and 3-point Gauss-Hermite for wide ones.

        Between bracketing area nodes k and k + 1, discrete PMFs are mixed linearly in ln a on the union of their
        integer charges (preserving exact integer charges, non-negativity, normalization, and linear-in-ln-a mean
        charge). Falls back to 3-point Gauss-Hermite wherever either bracketing node is wide. Returns padded 2-D
        arrays ``(Z, W)`` of shape ``(len(a), K_max)`` with zero weights in unused slots."""
        a_arr = np.asarray(a, float)
        scalar = a_arr.ndim == 0
        a_1d = np.atleast_1d(a_arr)
        la = np.log(self.a)
        la_q = np.log(a_1d)
        gh_off = np.sqrt(3.0) * np.array([-1.0, 0.0, 1.0])
        gh_w = np.array([1.0, 4.0, 1.0]) / 6.0

        def _get_exact(k):
            ckey = (int(k), False)
            dist = self._dist_cache.get(ckey)
            if dist is None:
                dist = self.exact_distribution(int(k))
                self._dist_cache[ckey] = dist
            return dist

        rows = []
        max_k = 3
        n_nodes = self.a.size
        for lq in la_q:
            if n_nodes == 1 or lq <= la[0]:
                k0 = k1 = 0
                t = 0.0
            elif lq >= la[-1]:
                k0 = k1 = n_nodes - 1
                t = 0.0
            else:
                k0 = int(np.clip(np.searchsorted(la, lq, side="right") - 1, 0, n_nodes - 2))
                k1 = k0 + 1
                t = float((lq - la[k0]) / (la[k1] - la[k0]))
            if bool(self.discrete[k0]) and bool(self.discrete[k1]):
                if k0 == k1:
                    Z0, P0 = _get_exact(k0)
                    keep = P0 >= min_weight
                    if not np.any(keep):
                        keep = np.argmax(P0)
                        zs, ps = np.array([Z0[keep]]), np.array([1.0])
                    else:
                        zs, ps = Z0[keep], P0[keep] / P0[keep].sum()
                else:
                    Z0, P0 = _get_exact(k0)
                    Z1, P1 = _get_exact(k1)
                    mix = {}
                    for z, p in zip(Z0, P0):
                        mix[int(round(float(z)))] = mix.get(int(round(float(z))), 0.0) + (1.0 - t) * float(p)
                    for z, p in zip(Z1, P1):
                        mix[int(round(float(z)))] = mix.get(int(round(float(z))), 0.0) + t * float(p)
                    items = [(float(z), p) for z, p in sorted(mix.items()) if p >= min_weight]
                    if not items:
                        z_best = max(mix, key=mix.get)
                        items = [(float(z_best), 1.0)]
                    zs = np.array([x[0] for x in items], float)
                    ps = np.array([x[1] for x in items], float)
                    ps /= ps.sum()
            else:
                mu_q = float((1.0 - t) * self.Zmean[k0] + t * self.Zmean[k1])
                sg_q = float((1.0 - t) * self.Zsigma[k0] + t * self.Zsigma[k1])
                zs = mu_q + sg_q * gh_off
                ps = gh_w.copy()
            rows.append((zs, ps))
            if zs.size > max_k:
                max_k = zs.size
        Z_out = np.zeros((a_1d.size, max_k), float)
        W_out = np.zeros((a_1d.size, max_k), float)
        for idx, (zs, ps) in enumerate(rows):
            Z_out[idx, :zs.size] = zs
            W_out[idx, :ps.size] = ps
        if scalar:
            return Z_out[0], W_out[0]
        return Z_out, W_out

    def exact_distribution(self, k):
        """Integer charges and exact P(Z) at grid radius k: the window of a discrete P(Z) from the full solve, else
        P(Z) on every integer charge within 8 sigma + 10 of Z* (LG5's tails are a model of g). Capped (``capped``):
        the exact P(Z) truncated at the cap (``_capped_distribution``)."""
        if k in self._capped:
            return self._capped_distribution(k)
        return self._solve_distribution(k)

    def _solve_distribution(self, k):
        """``exact_distribution`` without the cap."""
        r = self.results[k]
        gt = self.model.tables[k]
        if r["discrete"] and not self.model.lattice:
            return np.asarray(r["nodes"], float), np.asarray(r["weights"], float)
        self._set(k)
        return gt.exact_distribution(r["Zstar"], r["Zsigma"])

    def model_distribution(self, k):
        """Integer charges and the solve's own model of P(Z) at grid radius k (D_z option 'model',
        ``cell.Composition.focus``; RAMSES gsd_growth_focus = 'model'). The full solve's P(Z) is exact: as
        ``exact_distribution``. An LG5 one, narrow or wide, is on the charges of ``exact_distribution`` with g a model
        (``model_distribution``) through the window, the kink charges -2 .. 1 within those charges, ``_wide_moments``'
        outer nodes where used, and two charges between the kink and the window when the window is above Z = 1
        (``_tail_sums``' nodes and order); PCHIP between the nodes (its slopes), linear beyond (a narrow P(Z)'s
        tails, from the window's edge increments, where no other node lies). ln P is its cumulative sum from the
        lowest charge; trimmed below 1e-12 of its maximum and normalised, as ``exact_distribution``. Capped
        (``capped``): the capped exact P(Z), as ``exact_distribution`` (the model's g is not continued below a window
        the cap may cut away)."""
        if k in self._capped:
            return self._capped_distribution(k)
        r = self.results[k]
        if "lg_kw" not in r:          # the full solve (lattice=False, or LG5's window does not fit): exact
            return self.exact_distribution(k)
        gt = self.model.tables[k]
        self._set(k)
        return model_distribution(gt, r["Zstar"], r["Zsigma"], r["lg_kw"], r["lg_gw"], *r["lg_outer"])

    def _set(self, k):
        """Restore this state's cell in table k (a later solve overwrites it)."""
        e = self.env
        self.model.tables[k]._set_cell(e["N"], e["c_red"], e["T"], e["n_e"], e["ions"], e["G0_bg"],
                                       recomb_gate=bool(e.get("recomb_gate", False)))

    def ion_focusing(self, z_ion=1.0, model=False, cap=None):
        """Coulomb factor of ion capture, <J~(Z, z_ion)> over the exact P(Z) (``model``: the solve's own model of it,
        ``model_distribution``) (DS87, with the image potential), at every grid radius. ``cap``: a P(Z) on more than
        cap charges takes instead staging's Gaussian WD99 factor at this state's <Z>, sigma (``capped``'s where capped)
        (``coulomb_focusing.coulomb_factors``), as RAMSES does above GSD_NPZ (``NPZ_CAP``, the cell operator's)."""
        from pycalima.models.dust_charge.coulomb_focusing import coulomb_factors

        T = self.env["T"]
        out = np.empty(self.a.size)
        use_model = bool(model)
        for k in range(self.a.size):
            # OPT L11 fast skip: if the distribution is guaranteed wider than cap, jump straight to WD99 Gaussian
            if cap is not None and k not in self._capped and self.results:
                r = self.results[k]
                if not r["discrete"]:
                    t = self.model.tables[k].t
                    # Conservative lower bound on tail=1e-12 support (exp(-5^2/2) = 3.7e-6 >> 1e-12)
                    lo_est = max(float(t["Zmin"]), r["Zstar"] - 5.0 * r["Zsigma"])
                    hi_est = min(float(t["Zmax"]), r["Zstar"] + 5.0 * r["Zsigma"])
                    if hi_est - lo_est > cap:
                        j = int(round(z_ion))
                        out[k] = coulomb_factors(float(self.Zmean[k]), float(self.Zsigma[k]), float(T),
                                                 float(self.a[k]), j)[1 + j]
                        continue
            ckey = (k, use_model)
            dist = self._dist_cache.get(ckey)
            if dist is None:
                dist = self.model_distribution(k) if use_model else self.exact_distribution(k)
                self._dist_cache[ckey] = dist
            Z, P = dist
            if cap is not None and Z[-1] - Z[0] + 1 > cap:
                # this state's <Z>, sigma: the solve's, or the capped ones (``capped``), as RAMSES's Z_dust, Z_sigma
                j = int(round(z_ion))
                out[k] = coulomb_factors(float(self.Zmean[k]), float(self.Zsigma[k]), float(T), float(self.a[k]),
                                         j)[1 + j]
                continue
            out[k] = float(P @ DS87_J_function_vec(Z, z_ion + 0 * Z, self.a[k] + 0 * Z, T + 0 * Z))
        return out

    def ion_focusing_of(self, z_ion=1.0):
        """``ion_focusing`` as a function of radius (log-log interpolation)."""
        lf = np.log(np.maximum(self.ion_focusing(z_ion), 1e-300))
        la = np.log(self.a)
        return lambda a: np.exp(np.interp(np.log(np.maximum(np.asarray(a, float), 1e-30)), la, lf))

    # -- Coulomb explosion ----------------------------------------------------
    def explosion_rate(self, S_max=1e10, E_ife=3e8, max_window=20000):
        """Coulomb explosion rate per grain [s^-1] at every grid radius.

        A grain is disrupted when its electrostatic stress S = (U/a)^2 / 4 pi
        reaches the tensile strength S_max (Draine & Salpeter 1979; Waxman &
        Draine 2000 eqs. 21-22; WDB06 eq. 30; Tazaki, Ichikawa & Kokubo 2020
        eq. 5), i.e. at Z_c = a^2 (4 pi S_max)^1/2 / e = 7.4e4 (S_max/1e10)^1/2
        (a / 0.1 um)^2. The rate is the flux of the birth-death charge chain
        into Z_c: Up(Z_c - 1) P(Z_c - 1), with P the equilibrium distribution
        truncated at Z_c (the quasi-steady first-passage rate; ~ the charging
        rate if the equilibrium lies beyond Z_c, as in TIK20's threshold).
        Grains whose surface field reaches E_ife [V/cm] (ion field emission,
        WD00 sec. 4.2) first shed ions instead, so for Z_c above that limit
        the rate is 0."""
        out = np.zeros(self.a.size)
        for k, (a, r) in enumerate(zip(self.a, self.results)):
            gt = self.model.tables[k]
            Zc = math.ceil(a * a * math.sqrt(4.0 * math.pi * S_max) / E_STATC)
            Z_ife = a * a * (E_ife / 299.792458) / E_STATC
            if Zc > Z_ife or Zc - 1 > gt.t["Zmax"] or Zc - 1 < gt.t["Zmin"]:
                continue
            if Zc - 1 - r["Zstar"] > 40.0 * max(r["Zsigma"], 0.5) + 10.0:
                continue                         # P(Z_c - 1) < e^-800: no explosions
            self._set(k)
            lo = max(gt.t["Zmin"], Zc - 1 - max_window,
                     min(Zc - 1, math.floor(r["Zstar"] - 10 * r["Zsigma"] - 10)))
            Z = np.arange(float(lo), float(Zc))
            lnf = np.concatenate([[0.0], np.cumsum(gt._g_arr(Z[:-1]))]) if Z.size > 1 else np.zeros(1)
            m = lnf.max()
            lnP = lnf[-1] - (m + math.log(np.exp(lnf - m).sum()))
            if lnP < -700.0:
                continue
            up = gt._rates(float(Zc - 1))[0]
            out[k] = up * math.exp(lnP)
        return out


    # -- the disruption law (``pycalima.models.dust_charge.disruption``) -------
    def disruption_rates(self, law, rho, steps=None, window="fixed", max_window=20000):
        """The disruption law ``law`` (a ``disruption.DisruptionLaw``) on this state's radii, for grains of bulk
        density ``rho`` [g cm^-3] (N = ``disruption.atoms(a, rho, law.m_atom)``): a dict of

        - "z_top" [int] and "channel" (``law.top``): the highest charge the grain holds, and what a step past it does:
          "th" or "f" destroy it (Coulomb explosion: the sink of ``cell._explode``), "em" sheds ``law.nu_em`` atoms
          as ions and returns it to z_top (ion field emission: the erosion of ``cell``), "none" (rule 'continuum'
          above its field-emission limit, today's E_ife exit) nothing;
        - "k" [s^-1]: the flux of the charge chain into z_top + 1, Up(z_top) P(z_top) with P the equilibrium truncated
          at z_top (the quasi-steady first-passage rate of ``explosion_rate``, with Z_c = z_top + 1); 0 for "none";
        - with ``steps`` = (n_lo, n_hi) [int arrays per radius], "k_n": ``disruption_steps``, per radius (n_first, the
          k_n = Up(n - 1) P_n(n - 1) from n_first on, P_n truncated at n), the rates of the charges a bin's z_top
          runs through (``cell._disruption_samples``); k_n at n = z_top + 1 is "k" to round-off.

        ``window``: the charges below z_top summed for the normalisation. "fixed" (default):
        lo = min(z_top - ceil(10 sigma + 10), floor(Z* - 10 sigma - 10)); "legacy": ``explosion_rate``'s
        lo = min(z_top, floor(Z* - 10 sigma - 10)), which drops most of P(Z) where Z* sits just above z_top (a jump of
        x2.15 in a silicate grain's rate at 1e7 K, CALIMA_GSD_dev studies/disruption_law_20261208 sec. 4.1). With
        ``law = disruption.continuum(S_max, E_ife)`` and "legacy", "k" is ``explosion_rate(S_max, E_ife)`` bit for
        bit."""
        from pycalima.models.dust_charge import disruption

        if window not in ("fixed", "legacy"):
            raise ValueError("window must be 'fixed' or 'legacy'")
        a = np.asarray(self.a, float)
        z_top, channel = law.top(a, disruption.atoms(a, rho, law.m_atom))
        k_out = np.zeros(a.size)
        for k in range(a.size):
            if channel[k] != disruption.NONE:
                k_out[k] = self._first_passage(k, int(z_top[k]) + 1, window, max_window)
        k_n = None if steps is None else self.disruption_steps(steps[0], steps[1], window, max_window)
        return {"z_top": z_top, "channel": channel, "k": k_out, "k_n": k_n}

    def disruption_steps(self, n_lo, n_hi, window="fixed", max_window=20000):
        """Per radius, (n_first, k_n): k_n = Up(n - 1) P_n(n - 1) [s^-1] for n = n_first, n_first + 1, ... within
        n_lo ... n_hi [int arrays per radius], P_n truncated at n (``disruption_rates``' steps). Only the charges P
        can reach are kept (``_reachable``: in the table, and n - 1 at most 40 sigma + 10 above Z*); the rest are 0,
        and an empty array where none is."""
        out = []
        for k in range(np.size(self.a)):
            out.append(self._first_passage_steps(k, int(n_lo[k]), int(n_hi[k]), window, max_window))
        return out

    def _window_lo(self, k, n, window, max_window):
        """The lowest charge of the window of P(n - 1) at radius k (``disruption_rates``)."""
        r, gt = self.results[k], self.model.tables[k]
        zc1 = n - 1
        base = math.floor(r["Zstar"] - 10 * r["Zsigma"] - 10)
        if window == "legacy":
            return max(gt.t["Zmin"], zc1 - max_window, min(zc1, base))
        return max(gt.t["Zmin"], zc1 - max_window, min(zc1 - math.ceil(10 * r["Zsigma"] + 10), base))

    def _reachable(self, k, n):
        """False where P(n - 1) is out of the table or below e^-800 (``explosion_rate``'s exits)."""
        r, gt = self.results[k], self.model.tables[k]
        if n - 1 > gt.t["Zmax"] or n - 1 < gt.t["Zmin"]:
            return False
        return n - 1 - r["Zstar"] <= 40.0 * max(r["Zsigma"], 0.5) + 10.0

    def _first_passage(self, k, n, window, max_window):
        """Up(n - 1) P(n - 1) at radius k [s^-1], P the equilibrium truncated at n: ``explosion_rate``'s arithmetic,
        with Z_c = n and the window of ``window``."""
        if not self._reachable(k, n):
            return 0.0
        gt = self.model.tables[k]
        self._set(k)
        lo = self._window_lo(k, n, window, max_window)
        Z = np.arange(float(lo), float(n))
        lnf = np.concatenate([[0.0], np.cumsum(gt._g_arr(Z[:-1]))]) if Z.size > 1 else np.zeros(1)
        m = lnf.max()
        lnP = lnf[-1] - (m + math.log(np.exp(lnf - m).sum()))
        if lnP < -700.0:
            return 0.0
        return gt._rates(float(n - 1))[0] * math.exp(lnP)

    def _first_passage_steps(self, k, n_lo, n_hi, window, max_window):
        """(n_first, k_n) at radius k: k_n = Up(n - 1) P_n(n - 1) [s^-1] for the reachable n of n_lo ... n_hi
        (``disruption_steps``), from one cumulative sum of g over the window of n_first and a running log-sum-exp."""
        r, gt = self.results[k], self.model.tables[k]
        first = max(n_lo, int(gt.t["Zmin"]) + 1)
        last = min(n_hi, int(gt.t["Zmax"]) + 1, math.floor(r["Zstar"] + 40.0 * max(r["Zsigma"], 0.5) + 10.0) + 1)
        if last < first:
            return n_lo, np.zeros(0)
        self._set(k)
        lo = self._window_lo(k, first, window, max_window)
        Z = np.arange(float(lo), float(last))
        lnf = np.concatenate([[0.0], np.cumsum(gt._g_arr(Z[:-1]))]) if Z.size > 1 else np.zeros(1)
        lnP = lnf - np.logaddexp.accumulate(lnf)                 # ln P_n(n - 1) at n - 1 = Z
        zq = np.arange(first, last + 1) - 1.0
        lp = lnP[(zq - lo).astype(int)]
        up = gt._up_arr(zq, *gt._u_index_arr(zq * rg.E2_EV_CM / gt.a))
        return first, np.where(lp < -700.0, 0.0, up * np.exp(np.maximum(lp, -745.0)))

    # -- the charge cap ---------------------------------------------------------
    def capped(self, z_top):
        """This state with every P(Z) truncated at ``z_top`` [per radius] and renormalised: the charge chain past a
        disruption law's top (``disruption_rates``) either sheds an ion and returns to the top (ion field emission) or
        leaves (the grain is destroyed), so the grains present hold at most z_top (``cell.Composition.charge_cap``,
        the user's choice of 2026-12-09). Where the exact P(Z) (``exact_distribution``) holds no charge above z_top
        the radius is untouched, bit for bit. Elsewhere each of the mean and the variance (drag, the collisions' Coulomb
        factors: ``charge_points``), the heating Gamma, the cooling Lambda (with the autoionisation at Zmin) and the
        recombination alpha becomes X = X_c + (1 - p) (X_solve - X_e): its exact value over the P(Z) truncated at
        z_top (``_capped_distribution``), plus the solve's closure error X_solve - X_e (against the untruncated exact
        P(Z)) in the share 1 - p of P(Z) at or below z_top. So X is the solve's where the cap starts to bite
        (p -> 0, continuous) and the exact truncated value where it takes everything (p -> 1, where the solve's error
        of a distribution that no longer exists would otherwise remain). The distributions themselves (focusing,
        ``ion_focusing``) are the capped exact P(Z). Returns a new ``ChargeState`` sharing the solve's results; the
        disruption rates use those, uncapped."""
        out = ChargeState(self.model, self.results, self.env)
        out.z_top = np.asarray(z_top, dtype=np.int64)
        Zmean, Zsigma, Gamma, Lambda = out.Zmean.copy(), out.Zsigma.copy(), out.Gamma.copy(), out.Lambda.copy()
        alpha = None if out.alpha is None else out.alpha.copy()
        capped = set()
        for k in range(self.a.size):
            zt = float(out.z_top[k])
            r, gt = self.results[k], self.model.tables[k]
            if not r["discrete"] and np.isfinite(r["Zstar"]) and np.isfinite(r["Zsigma"]):
                hi_bound = min(float(gt.t["Zmax"]), math.ceil(r["Zstar"] + 8.0 * r["Zsigma"] + 10.0))
                if hi_bound <= zt:
                    continue
            elif r["discrete"] and not self.model.lattice:
                hi_bound = float(r["nodes"][-1]) if len(r["nodes"]) else -np.inf
                if hi_bound <= zt:
                    continue
            Ze, Pe = self._solve_distribution(k)
            if Ze.size == 0 or Ze[-1] <= zt:
                continue
            capped.add(k)
            Zc, Pc = out._capped_distribution(k)
            gt, r = self.model.tables[k], self.results[k]
            self._set(k)
            keep = 1.0 - float(Pe[Ze > zt].sum())          # the share of P(Z) at or below the top
            me, mc = float(Pe @ Ze), float(Pc @ Zc)
            ve, vc = float(Pe @ (Ze - me) ** 2), float(Pc @ (Zc - mc) ** 2)
            Zmean[k] = mc + keep * (Zmean[k] - me)
            Zsigma[k] = math.sqrt(max(vc + keep * (Zsigma[k] ** 2 - ve), 0.0))
            ge, le = gt._heating_cooling_arr(Ze)
            gc, lc = gt._heating_cooling_arr(Zc)
            Gamma[k] = float(Pc @ gc) + keep * (Gamma[k] - float(Pe @ ge))
            auto = r["Lambda_auto"]
            if auto != 0.0:
                zmin = gt.t["Zmin"]
                pe0, pc0 = float(Pe[Ze == zmin].sum()), float(Pc[Zc == zmin].sum())
                auto = auto * pc0 / pe0 if pe0 > 0.0 else auto
            Lambda[k] = float(Pc @ lc) + keep * (r["Lambda"] - float(Pe @ le)) + auto
            if alpha is not None:
                alpha[k] = gt._recombination(Zc, Pc) + keep * (alpha[k] - gt._recombination(Ze, Pe))
        out.Zmean, out.Zsigma, out.Gamma, out.Lambda, out.alpha = Zmean, Zsigma, Gamma, Lambda, alpha
        out._capped = frozenset(capped)
        return out

    def _capped_distribution(self, k, tail=1e-12):
        """Integer charges and the exact P(Z) at grid radius k truncated at ``z_top[k]`` (``capped``): g on every
        integer from max(Zmin, min(z_top - ceil(10 sigma + 10), floor(Z* - 8 sigma - 10))) to z_top (the window of
        ``exact_distribution`` cut at the top, extended below it where the top lies below that window), trimmed below
        ``tail`` of its maximum and normalised."""
        r, gt = self.results[k], self.model.tables[k]
        self._set(k)
        zt = min(float(self.z_top[k]), float(gt.t["Zmax"]))
        sg = r["Zsigma"]
        lo = max(gt.t["Zmin"], min(zt - math.ceil(10 * sg + 10), math.floor(r["Zstar"] - 8 * sg - 10)))
        if zt < lo:                                   # a top below the table's lowest charge: all at the top
            return np.array([zt]), np.ones(1)
        Z = np.arange(float(lo), zt + 1.0)
        lnf = np.concatenate([[0.0], np.cumsum(gt._g_arr(Z[:-1]))]) if Z.size > 1 else np.zeros(1)
        lnf -= lnf.max()
        keep = lnf > np.log(tail)
        P = np.exp(lnf[keep])
        return Z[keep], P / P.sum()


def destroy(grid, N, M, rate, dt, method=None):
    """Remove grains at rate(a) [s^-1] over dt, exactly per bin node
    (``collisions.bin_nodes`` with the rate nodes of ``method``,
    ``closures``; default Gauss in radius, 'pl2m' the median split): returns
    (N, M, removed mass)."""
    from .closures import resolve
    from .collisions import bin_nodes

    meth = resolve(method)
    m, w = bin_nodes(grid, N, M, method=meth, rule=meth.rate_nodes)
    lam = np.asarray(rate(grid.radius(m)), float)
    keep = np.exp(-np.maximum(lam, 0.0) * dt)
    N1 = (w * keep).sum(axis=1)
    M1 = (w * m * keep).sum(axis=1)
    return N1, M1, float(np.asarray(M, float).sum() - M1.sum())
