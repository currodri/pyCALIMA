"""Lean per-cell PAH equilibrium and evolution operator (PAH-P3, CODE D17, PAH-J1).

Consumes ``pah_kernels.AnchorKernels`` (arbitrary number of PAH bins / anchors) and couples the molecular bins
(``0 .. molecular_bins - 1``) of a carbon ``cell.Composition`` into ``cell.precool`` and ``cell.update``:

- ``PAHCellModel.solve``: solves each PAH bin's joint ``(Z, N_H)`` steady state via ``AnchorKernels.solve``
  (Tarjan SCC + banded GTH, with the frozen-H intact-row tie-break when ``n_HI == 0`` in photon-free cores),
  masking invalid photon groups (e.g. 0.1-1 eV IR), mapping ``CellInputs.ions`` to ``('H+', n_eff)``, and returning
  per-bin ``heating``, ``cooling``, ``alpha`` (on ``rt_group_charging.RECOMB_IONS``), ``carbon_erode``,
  ``carbon_cat``, ``Zmean``, ``Zsigma``, and discrete ``P(Z)``.
- ``PAHCellModel.advance``: advances PAH bin ``(N, M)`` over ``dt`` with (1) **CODE D17** analytic stiff
  fragment-source integration (``M_new = M0 exp(-k dt) + (S_M / k)(1 - exp(-k dt))`` for catastrophic
  destruction ``k = carbon_cat / N_C``, using the net fragment source deposited in Pass 1a/1b without double
  counting) and (2) sequential C erosion (``carbon_erode``) converted to ``da/dt`` and remapped via
  ``sputtering.sputter`` (exact RAMSES remap).
- ``SeamChargeState``: thin wrapper combining ``PAHCellState`` below ``a_mol`` with the grain ``ChargeState``
  above ``a_mol`` for ``charge_points`` and ``collision_charges`` in ``PairRule`` collisions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from pycalima.models.dust_charge import rt_group_charging as rg

from .carbon import M_C
from .charging import C_CGS, effective_ions
from .grid import MassGrid
from .pah_kernels import AnchorKernels

H_CGS = 6.62607015e-27
EV_ERG = 1.602176634e-12
#: minimum PAH carbon count for bare-skeleton folding into cages (matches ``pahchem.population.BARE_FOLD_MIN_NC``)
FOLD_MIN_NC = 66


@dataclass
class PAHCellState:
    """Per-cell equilibrium state of the molecular (PAH) bins."""

    a: np.ndarray                     # [n_pah] representative radii [cm]
    nc: np.ndarray                    # [n_pah] representative N_C
    Zmean: np.ndarray                 # [n_pah] mean charge <Z>
    Zsigma: np.ndarray                # [n_pah] charge width sigma
    P_Z: list                         # list of (Z_arr, P_arr) discrete marginal P(Z) per PAH bin
    heating: np.ndarray               # [n_pah] photoelectric heating [erg s^-1 per molecule]
    cooling: np.ndarray               # [n_pah] recombination + hot-gas collisional cooling [erg s^-1 per molecule]
    alpha: np.ndarray                 # [n_pah, len(RECOMB_IONS)] recombination [cm^3 s^-1 per molecule]
    carbon_erode: np.ndarray          # [n_pah] sequential C loss [C atoms s^-1 per molecule]
    carbon_cat: np.ndarray            # [n_pah] catastrophic C loss [C atoms s^-1 per molecule]
    outputs: list                     # full AnchorKernels.outputs dicts per PAH bin
    fold: np.ndarray | None = None    # [n_pah] cage-folding rate [s^-1 per molecule] (U45; N_C >= 66)

    @property
    def k_cat(self) -> np.ndarray:
        """Catastrophic destruction rate [s^-1 per molecule] = carbon_cat / N_C."""
        return np.maximum(self.carbon_cat / np.maximum(self.nc, 1.0), 0.0)

    @property
    def k_fold(self) -> np.ndarray:
        """Cage-folding rate [s^-1 per molecule] (0 where ``fold`` is None)."""
        if self.fold is None:
            return np.zeros_like(self.nc, dtype=float)
        return np.maximum(np.asarray(self.fold, float), 0.0)


def _mathis_group_fluxes(L0, L1, valid, G0_bg):
    """Per-group Mathis (1983) ISRF photon fluxes [cm^-2 s^-1] and mean energies [eV] on valid groups,
    normalised to ``G0_bg`` Habing (5.29e-14 erg cm^-3 in 6-13.6 eV)."""
    from pycalima.models.tools.radiation_fields import Mathis83_radiation_field

    L0, L1 = np.asarray(L0, float), np.asarray(L1, float)
    F = np.zeros(L0.size)
    egy = np.sqrt(L0 * L1)
    if G0_bg <= 0.0:
        return F, egy
    # Normalise Mathis83 to 1 Habing (5.29e-14 erg cm^-3 in 6-13.6 eV)
    e_hab = np.geomspace(6.0, 13.6, 128)
    u_hab = float(np.trapezoid([Mathis83_radiation_field(float(x)) for x in e_hab], e_hab))
    scale = float(G0_bg) * 5.29e-14 / max(u_hab, 1e-300)
    for g in np.flatnonzero(valid):
        e_lo, e_hi = float(L0[g]), float(L1[g])
        if e_hi <= 0.0 or e_lo >= 13.6:
            continue
        e_hi_eff = min(e_hi, 13.6)
        if e_hi_eff <= e_lo:
            continue
        E = np.geomspace(e_lo, e_hi_eff, 64)
        u_E = np.array([Mathis83_radiation_field(float(x)) for x in E], float) * scale
        n_E = u_E / (E * EV_ERG)
        n_g = float(np.trapezoid(n_E, E))
        if n_g > 0.0:
            F[g] = C_CGS * n_g
            egy[g] = float(np.trapezoid(n_E * E, E) / n_g)
    return F, egy


def _map_ions_for_anchor(anchor: AnchorKernels, n_e, ions):
    """Map ``CellInputs.ions`` (3-tuples, 4-tuples, or None) to ``[(ion_name, n)]`` supported by ``anchor``.

    For 4-tuples ``(n, z, m, tag)`` with string ``tag`` and ``z == 1`` (codebase element tags like ``"H"``, ``"He"``,
    ``"C"``, ``"O"``), maps directly to ``f"{tag}+"`` when present in ``anchor.coll_kinds - {"e", "H"}`` (never
    matching neutral ``"H"``). Untagged 3-tuples, numeric tags, and unrepresented ions are folded into ``"H+"`` via
    ``effective_ions``.
    """
    ion_kinds = set(anchor.coll_kinds) - {"e", "H"}
    if not ions:
        return [("H+", float(n_e))] if "H+" in ion_kinds else []
    # Support already-named (name, n) pairs as well as CellInputs (n, z, m[, tag]) tuples
    if len(ions) > 0 and isinstance(ions[0][0], str):
        return [(name, float(n)) for name, n in ions if name in ion_kinds and float(n) > 0.0]
    named: dict[str, float] = {}
    leftover = []
    for item in ions:
        n_i = float(item[0])
        if n_i <= 0.0:
            continue
        z_i = int(round(float(item[1])))
        tag = item[3] if len(item) >= 4 else None
        if isinstance(tag, str) and z_i >= 1:
            # Map singly-charged tags (e.g. "H", "He", "C", "O") directly to "<tag>+" in ion_kinds.
            # Multiply-charged tagged ions (e.g. He2+ in hot gas) proxy onto their singly-charged "<tag>+" column
            # rather than being dropped by effective_ions (which only combines z == 1 ions).
            cand = tag if tag.endswith("+") else f"{tag}+"
            if cand in ion_kinds:
                named[cand] = named.get(cand, 0.0) + n_i
                continue
        leftover.append(item)
    if leftover and "H+" in ion_kinds:
        m_p = rg.RECOMB_IONS[0][1]
        eff = effective_ions(leftover)
        n_eff = 0.0
        for row in eff:
            # effective_ions returns singly-charged combined first, plus any z != 1 entries separately;
            # fold all leftover entries into H+ weighted by thermal speed sqrt(m_p / m_i) so none are dropped.
            n_eff += float(row[0]) * math.sqrt(m_p / max(float(row[2]), 1e-40))
        if n_eff > 0.0:
            named["H+"] = named.get("H+", 0.0) + n_eff
    return list(named.items())


class PAHCellModel:
    """Lean per-cell PAH operator over an arbitrary number of PAH bins and ``AnchorKernels``."""

    def __init__(self, anchors: Sequence[AnchorKernels], grid: MassGrid, n_pah_bins: int | None = None):
        if not anchors:
            raise ValueError("PAHCellModel requires at least one AnchorKernels")
        self.anchors = list(anchors)
        self.grid = grid
        self.n_pah_bins = len(self.anchors) if n_pah_bins is None else int(n_pah_bins)
        if not 1 <= self.n_pah_bins <= grid.n_bins:
            raise ValueError(f"n_pah_bins ({self.n_pah_bins}) must be in [1, {grid.n_bins}]")
        # Map each PAH bin to its nearest anchor in ln N_C
        anc_nc = np.array([float(a.nc) for a in self.anchors], float)
        bin_nc = np.sqrt(grid.m_edges[:self.n_pah_bins] * grid.m_edges[1:self.n_pah_bins + 1]) / M_C
        self.bin_nc = bin_nc
        self.bin_anchor_idx = [int(np.argmin(np.abs(np.log(anc_nc / nc)))) for nc in bin_nc]
        self._bg_cache = {}

    def _bg_fluxes(self, anchor: AnchorKernels, G0_bg: float):
        key = (tuple(anchor.L0.tolist()), tuple(anchor.L1.tolist()), tuple(anchor.valid.tolist()))
        if key not in self._bg_cache:
            self._bg_cache[key] = _mathis_group_fluxes(anchor.L0, anchor.L1, anchor.valid, 1.0)
        F1, egy1 = self._bg_cache[key]
        return F1 * float(G0_bg), egy1

    def solve(self, N, M, photons, T, n_e, n_HI=None, ions=None, G0_bg=0.0, c_red=C_CGS,
              photon_free=False, zeta_cr: float = 0.0, cr_uv_source: str | None = None,
              cr_uv_x_h2: float = 0.0) -> PAHCellState:
        """Solve equilibrium ``(Z, N_H)`` for every PAH bin in one cell.

        ``zeta_cr`` [s^-1 per H] is the primary cosmic-ray ionisation rate (RAMSES-RTZ convention,
        ``zeta(H2) = 2 * zeta_cr``). Direct cosmic-ray passages stay active when ``photon_free=True`` (dark cores).
        When ``zeta_cr > 0``, ``cr_uv_source`` is set (e.g. ``"heays17"`` or ``"crispy"``), and ``cr_uv_x_h2 > 0``,
        CR-induced UV group fluxes from ``pahchem.cr_uv.group_fluxes`` are added into the group radiation field even
        when ``photon_free=True`` (matching ``pahchem.population.Population`` with ``cosmic_rays=True`` without
        double-counting, since ``cr_L``/``cr_H`` hold direct passages only; UNRESOLVED U61).
        """
        mb = self.n_pah_bins
        N_pah = np.asarray(N, float)[:mb]
        M_pah = np.asarray(M, float)[:mb]
        m_bar = np.where(N_pah > 0.0, np.clip(M_pah / np.where(N_pah > 0.0, N_pah, 1.0),
                                              self.grid.m_edges[:mb], self.grid.m_edges[1:mb + 1]),
                         np.sqrt(self.grid.m_edges[:mb] * self.grid.m_edges[1:mb + 1]))
        a_pah = self.grid.radius(m_bar)
        nc_pah = m_bar / M_C
        n_h = 0.0 if n_HI is None else float(n_HI)
        cr_uv_active = (float(zeta_cr) > 0.0 and cr_uv_source not in (None, "none") and float(cr_uv_x_h2) > 0.0)
        if cr_uv_active:
            from pycalima.pahchem import cr_uv

        # Solve each distinct anchor at most once per cell
        solved = {}
        recomb_names = [f"{name}+" for name, _, _ in rg.RECOMB_IONS]
        for idx in set(self.bin_anchor_idx):
            anc = self.anchors[idx]
            nG = anc.L0.size
            F_tot = np.zeros(nG)
            egy_tot = np.sqrt(anc.L0 * anc.L1)
            if not photon_free:
                if photons is not None:
                    Np = np.asarray(photons.N, float)
                    ep = np.asarray(photons.egy, float)
                    if Np.size != nG:
                        raise ValueError(f"photon groups ({Np.size}) do not match anchor {anc.name!r} ({nG})")
                    F_rt = np.where(anc.valid, float(c_red) * np.maximum(Np, 0.0), 0.0)
                    F_tot += F_rt
                    egy_tot = np.where(F_rt > 0.0, ep, egy_tot)
                if G0_bg > 0.0:
                    F_bg, e_bg = self._bg_fluxes(anc, G0_bg)
                    F_new = F_tot + F_bg
                    egy_tot = np.where(F_new > 0.0, (F_tot * egy_tot + F_bg * e_bg) / np.where(F_new > 0.0, F_new, 1.0),
                                       egy_tot)
                    F_tot = F_new
            if cr_uv_active:
                F_cr, e_cr = cr_uv.group_fluxes(anc.L0, anc.L1, anc.valid, zeta_h=float(zeta_cr),
                                                x_h2=float(cr_uv_x_h2), source=str(cr_uv_source))
                F_new = F_tot + F_cr
                egy_tot = np.where(F_new > 0.0, (F_tot * egy_tot + F_cr * e_cr) / np.where(F_new > 0.0, F_new, 1.0),
                                   egy_tot)
                F_tot = F_new
            ion_list = _map_ions_for_anchor(anc, n_e, ions)
            F_state, out = anc.solve(F_tot, float(T), float(n_e), n_h, ion_list, egy=egy_tot, zeta_cr=float(zeta_cr))
            fz = F_state.sum(axis=1)
            fz = np.maximum(fz, 0.0)
            s_fz = float(fz.sum())
            if s_fz > 0.0:
                fz /= s_fz
            # Map anchor recombination rates onto rt_group_charging.RECOMB_IONS order;
            # ions without an explicit kernel column inherit thermal-speed scaling from H+ (matching effective_ions)
            Ki = anc.ion_recomb_rates(float(T))
            al = np.zeros(len(rg.RECOMB_IONS))
            al_h = float((Ki["H+"] * F_state).sum()) if "H+" in Ki else 0.0
            m_h = rg.RECOMB_IONS[0][1]
            for r_idx, (rname, (_nm, m_i, _ip)) in enumerate(zip(recomb_names, rg.RECOMB_IONS)):
                if rname in Ki:
                    al[r_idx] = float((Ki[rname] * F_state).sum())
                elif al_h > 0.0:
                    al[r_idx] = al_h * math.sqrt(m_h / m_i)
            solved[idx] = (out, (np.asarray(anc.charges, float), fz), al, float(anc.nc))

        Zmean = np.empty(mb)
        Zsigma = np.empty(mb)
        P_Z = []
        heating = np.empty(mb)
        cooling = np.empty(mb)
        alpha = np.zeros((mb, len(rg.RECOMB_IONS)))
        c_erode = np.empty(mb)
        c_cat = np.empty(mb)
        fold = np.empty(mb)
        outs = []
        for k in range(mb):
            out, pz, al, anc_nc = solved[self.bin_anchor_idx[k]]
            scale = float(nc_pah[k] / anc_nc)
            Zmean[k] = out["z_mean"]
            Zsigma[k] = out["z_width"]
            P_Z.append(pz)
            # Absorption/destruction/collisional-passage rates scale with N_C; capture rates scale with area ~ N_C^(2/3)
            area_scale = scale ** (2.0 / 3.0)
            heating[k] = out["heating"] * scale
            cooling[k] = out["cooling"] * area_scale + float(out.get("coll_cooling", 0.0)) * scale
            alpha[k] = al * area_scale
            c_erode[k] = out["carbon_erode"] * scale
            c_cat[k] = out["carbon_cat"] * scale
            # Folding is an event rate [s^-1] gated on N_C >= FOLD_MIN_NC (unscaled by N_C; U45)
            fold[k] = float(out.get("fold", 0.0)) if nc_pah[k] >= FOLD_MIN_NC else 0.0
            outs.append(out)
        return PAHCellState(a_pah, nc_pah, Zmean, Zsigma, P_Z, heating, cooling, alpha, c_erode, c_cat, outs, fold)

    def advance(self, N, M, state: PAHCellState, dt: float, source_N=None, source_M=None, method=None,
                return_folded: bool = False):
        """Advance PAH bins ``(N, M)`` over ``dt`` [s] with CODE D17 analytic stiff fragment source + erosion remap.

        ``(N, M)`` are the starting PAH-bin moments *before* adding the substep's fragment source ``(source_N, source_M)``
        (rate per second, [cm^-3 s^-1, g cm^-3 s^-1]), avoiding double counting with Pass 1a/1b deposits.
        Folding (``state.k_fold``, U45) removes molecules from the PAH bin into a separate cage counter without
        returning carbon to the gas (``M_new.sum() + destroyed_M + folded_M == M.sum() + source_M.sum() * dt``).
        Returns ``(N_new, M_new, destroyed_M, jump_M)`` by default, or
        ``(N_new, M_new, destroyed_M, jump_M, folded_N, folded_M)`` when ``return_folded=True``."""
        from .sputtering import sputter

        mb = self.n_pah_bins
        N0 = np.asarray(N, float).copy()
        M0 = np.asarray(M, float).copy()
        sN = np.zeros(mb) if source_N is None else np.asarray(source_N, float)
        sM = np.zeros(mb) if source_M is None else np.asarray(source_M, float)
        k_cat = state.k_cat
        k_fold = state.k_fold
        k_tot = k_cat + k_fold
        # 1. CODE D17: exact analytic integration of dX/dt = S - (k_cat + k_fold) X (stiff k * dt >> 1 safe)
        dt_f = float(dt)
        pos_k = k_tot > 0.0
        x = np.where(pos_k, k_tot * dt_f, 0.0)
        surv = np.exp(-np.minimum(x, 745.0))
        # (1 - exp(-x)) / k_tot = dt * (1 - exp(-x)) / x, exact at x -> 0 via -expm1(-x)/x
        with np.errstate(divide="ignore", invalid="ignore"):
            fac_pos = np.where(x > 1e-8, -np.expm1(-np.minimum(x, 745.0)) / np.where(pos_k, k_tot, 1.0),
                               dt_f * (1.0 - 0.5 * x + x * x / 6.0))
        fac = np.where(pos_k, fac_pos, dt_f)
        N1 = N0 * surv + sN * fac
        M1 = M0 * surv + sM * fac
        # Enforce bin mean-mass realizability after analytic source/sink
        m_lo, m_hi = self.grid.m_edges[:mb], self.grid.m_edges[1:mb + 1]
        N1 = np.where(M1 > 0.0, np.clip(N1, M1 / m_hi, M1 / m_lo), 0.0)
        rem_M = np.maximum(M0 + sM * dt_f - M1, 0.0)
        rem_N = np.maximum(N0 + sN * dt_f - N1, 0.0)
        f_fold = np.where(pos_k, k_fold / np.where(pos_k, k_tot, 1.0), 0.0)
        folded_M = float(np.sum(rem_M * f_fold))
        folded_N = float(np.sum(rem_N * f_fold))
        destroyed_cat = float(M0.sum() + sM.sum() * dt_f - M1.sum()) - folded_M

        # 2. Sequential C erosion (carbon_erode [C/s]) via RAMSES sputtering remap on PAH sub-grid
        destroyed_erode = 0.0
        if np.any(state.carbon_erode > 0.0) and np.any(M1 > 0.0):
            pah_grid = MassGrid(self.grid.m_edges[:mb + 1], self.grid.rho)
            a_nodes = state.a
            adot_nodes = -M_C * state.carbon_erode / (4.0 * math.pi * a_nodes ** 2 * float(self.grid.rho))
            la_n = np.log(a_nodes)

            def adot(a_arr):
                a_arr = np.asarray(a_arr, float)
                return np.interp(np.log(np.maximum(a_arr, 1e-30)), la_n, adot_nodes)

            N1, M1, destroyed_erode = sputter(pah_grid, N1, M1, adot, dt_f,
                                              method=method, with_jump=False)
        if return_folded:
            return N1, M1, destroyed_cat + float(destroyed_erode), 0.0, folded_N, folded_M
        return N1, M1, destroyed_cat + float(destroyed_erode), 0.0


class SeamChargeState:
    """Thin wrapper combining ``PAHCellState`` below ``a_mol`` with the grain ``ChargeState`` above ``a_mol``
    for ``charge_points`` and ``collision_charges`` in ``PairRule`` collisions."""

    def __init__(self, grain_state, pah_state: PAHCellState, a_mol: float):
        self._grain = grain_state
        self._pah = pah_state
        self._a_mol = float(a_mol)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._grain, name)

    def charge_points(self, a):
        a_arr = np.asarray(a, float)
        Z_g, w_g = self._grain.charge_points(a_arr)
        mol = a_arr <= self._a_mol * (1.0 + 1e-9)
        if not np.any(mol):
            return Z_g, w_g
        w_gh3 = np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
        k_g = Z_g.shape[-1]
        k_out = max(k_g, 3)
        Z = np.zeros(Z_g.shape[:-1] + (k_out,), float)
        Z[..., :k_g] = Z_g
        la_p = np.log(self._pah.a)
        mu_p = np.interp(np.log(np.maximum(a_arr[mol], 1e-30)), la_p, self._pah.Zmean)
        sg_p = np.interp(np.log(np.maximum(a_arr[mol], 1e-30)), la_p, self._pah.Zsigma)
        off = np.sqrt(3.0) * np.array([-1.0, 0.0, 1.0])
        Z[mol] = 0.0
        Z[mol, :3] = mu_p[..., None] + sg_p[..., None] * off
        if np.ndim(w_g) == 1 and k_g == 3 and np.allclose(w_g, w_gh3):
            return Z, w_g
        W = np.zeros_like(Z)
        W[..., :k_g] = np.broadcast_to(w_g, Z_g.shape)
        W[mol] = 0.0
        W[mol, :3] = w_gh3
        return Z, W

    def collision_charges(self, a, min_weight=1e-10):
        a_1d = np.atleast_1d(np.asarray(a, float))
        mol = a_1d <= self._a_mol * (1.0 + 1e-9)
        if not np.any(mol):
            return self._grain.collision_charges(a, min_weight=min_weight)
        Z_g, W_g = self._grain.collision_charges(a_1d, min_weight=min_weight)
        la_p = np.log(self._pah.a)
        rows = []
        max_k = Z_g.shape[1]
        for idx, ai in enumerate(a_1d):
            if not mol[idx]:
                rows.append((Z_g[idx], W_g[idx]))
            else:
                k = int(np.argmin(np.abs(la_p - math.log(max(float(ai), 1e-30)))))
                zk, pk = self._pah.P_Z[k]
                keep = pk >= min_weight
                if np.any(keep):
                    zs, ps = zk[keep], pk[keep] / pk[keep].sum()
                else:
                    im = int(np.argmax(pk))
                    zs, ps = np.array([zk[im]]), np.array([1.0])
                rows.append((zs, ps))
                max_k = max(max_k, zs.size)
        Z_out = np.zeros((a_1d.size, max_k), float)
        W_out = np.zeros((a_1d.size, max_k), float)
        for idx, (zs, ps) in enumerate(rows):
            Z_out[idx, :zs.size] = zs
            W_out[idx, :ps.size] = ps
        if np.asarray(a).ndim == 0:
            return Z_out[0], W_out[0]
        return Z_out, W_out
