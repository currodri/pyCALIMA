"""The area-node charge without local RT photons: one compact WDB06isrf table per material (RAMSES process 5, NGSD=1).

Cells without local photons see only the UV background, the Mathis ISRF scaled to G0 Habing. There the area-node
charge (``charging.AreaNodeCharging``) is read from a table instead of solved: the user's choice of 2026-12-01, the
compact table of CALIMA_GSD_dev studies/charging_nort_20261130 (follow-up 2, "the smallest tables within 10 %").

One table per charging material, independent of the bin layout:
- 13 radii, 4 per decade from 1 nm to 1 um (``RADII``);
- the (log T, log x) grid of WDB06isrf at half its resolution, 81 x 81 (``LT``, ``LX``), x = n_e/G0;
- WDB06isrf's planes (``charging_isrf_tables.QUANTITIES``: <Z>, sigma, ln Gamma_1, lambda_1, ln D_j, and with
  ``alpha`` the ln alpha_i of the grain-assisted recombination), every node on the exact P(Z)
  (``charging_isrf_tables._node``);
- the ions as one effective H+ of density y n_e (``charging.effective_ions``: exact for any mixture of singly
  charged ions), at y = 1 everywhere and also at y = 10^-0.5 and 0.1 (``Y_NODES``) in the block where y both differs
  from 1 and matters (``BLOCK``: T <= 1e4 K, where H is neutral, and x >= 1e-2, where photoemission is weak).

A lookup at (a, T, n_e, G0, n_eff) (``AreaNodeISRF.lookup``):
1. at each of the four (T, x) corners of the radius tables bracketing a: the y = 1 value, or in the block the value
   linear in log10 y between the y nodes, clamped to [0.1, 1], with lambda_1 by its ln where both nodes are positive
   (lambda_1 is proportional to y where ions dominate);
2. bilinear in (log T, log x) on the cell, clamped to the grid;
3. between the two radii, linear in ln a: <Z>/a, sigma/a^1/2, lambda_1/a^2 and the ln planes (the study's 'pot'
   form; a outside 1 nm-1 um keeps the end radius's values in those forms, labelled).
Then Gamma = G0 exp(ln Gamma_1), Lambda = n_e T^1/2 lambda_1 (with the autoionisation), D = exp(ln D) and
alpha = exp(ln alpha), as ``charging_isrf_tables.isrf_lookup``. RAMSES's lookup (calima/dust_gsd_isrf.f90) does the
same operations in the same order.

    python -m pycalima.gsd.isrf_table OUTDIR [--materials graphite,silicate] [--no-alpha] [--workers 1]

writes gsd_isrf_<material>.dat (format ``FORMAT_VERSION``) for RAMSES's gsd_tables_dir; the tables are also cached
on disk (``charging._cache_dir``, keyed by the charging physics).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from pycalima.models.dust_charge import charging_isrf_tables as cit
from pycalima.models.dust_charge import rt_group_charging as rg

FORMAT_VERSION = 1
FORMAT_VERSION_NAMED = 2
_LEGACY_MATERIAL_CODE = {"graphite": 1, "silicate": 2}
_LEGACY_CODE_MATERIAL = {v: k for k, v in _LEGACY_MATERIAL_CODE.items()}
RADII = 1e-7 * 10.0 ** (np.arange(13) / 4.0)          # [cm]
LT = cit.LT[::2]                                       # log10 T [K]: 81 nodes, 1 to 9
LX = cit.LX[::2]                                       # log10 (n_e/G0) [cm^-3]: 81 nodes, -8 to 8
Y_NODES = 10.0 ** (-0.5 * np.arange(3))                # n_eff/n_e: 1, 0.316, 0.1
BLOCK = (4.0, -2.0)                                    # the y block: log10 T <= 4 and log10 x >= -2
N_BASE = 8                                             # the planes without alpha: <Z>, sigma, ln Gamma_1, lambda_1, ln D
_POT = ((0, 1.0), (1, 0.5), (3, 2.0))                  # the planes linear in ln a as q / a^e


def _block_index(lT=LT, lX=LX):
    """The (T, x) node ranges of the block: (T nodes 0..iT-1, x nodes jX..nX-1)."""
    iT = int(np.count_nonzero(lT <= BLOCK[0] + 1e-9))
    jX = int(np.count_nonzero(lX < BLOCK[1] - 1e-9))
    return iT, jX


def _isrf_hash(y_nodes):
    """sha1 (10 hex digits) of charging_isrf_tables' source and the y nodes' values: the cache key's part that
    ``charging.physics_hash`` does not hold (review B4, 2026-12-09; before, the key held the number of y nodes only)."""
    import hashlib

    h = hashlib.sha1(Path(cit.__file__).read_bytes())
    h.update(np.asarray(y_nodes, float).tobytes())
    return h.hexdigest()[:10]


def build_radius(material, a, alpha=True, workers=1, cache=True, lT=LT, lX=LX, y_nodes=Y_NODES):
    """One radius: the y = 1 planes on (lT, lX) and the y-node planes on the block. Returns (q, qb):
    q (nQ, nT, nX); qb (nY - 1, nQ, iT, nX - jX) at y_nodes[1:]."""
    from .charging import RAMSES_U_GRID, bin_table, charging_material

    tab = bin_table(charging_material(material), float(a), rg.DEFAULT_GROUP_L0, rg.DEFAULT_GROUP_L1, cache,
                    RAMSES_U_GRID)
    nq = len(cit.QUANTITIES) if alpha else N_BASE
    q = cit.build_isrf_table(tab, workers, lT, lX)["q"][:nq]
    iT, jX = _block_index(lT, lX)
    qb = np.stack([cit.build_isrf_table(tab, workers, lT[:iT], lX[jX:], y)["q"][:nq] for y in y_nodes[1:]])
    return q, qb


class AreaNodeISRF:
    """The compact table of one material (module doc). ``q`` (nR, nQ, nT, nX): the y = 1 planes per radius; ``qb``
    (nR, nY - 1, nQ, iT, nX - jX): the block's planes at ``y_nodes[1:]``."""

    def __init__(self, material, q, qb, radii=RADII, lT=LT, lX=LX, y_nodes=Y_NODES, dtype=np.float32):
        self.material = str(material)
        self.radii, self.lT, self.lX = (np.asarray(v, float) for v in (radii, lT, lX))
        self.y_nodes = np.asarray(y_nodes, float)
        store_dtype = float if dtype is None else np.dtype(dtype)
        self.dtype = np.dtype(store_dtype)
        self.q = np.asarray(q, dtype=store_dtype)
        self.qb = np.asarray(qb, dtype=store_dtype)
        self.iT, self.jX = _block_index(self.lT, self.lX)
        self.nq = self.q.shape[1]
        if self.qb.shape != (self.radii.size, self.y_nodes.size - 1, self.nq, self.iT, self.lX.size - self.jX):
            raise ValueError("the block planes do not match the grid")

    def table_bytes(self) -> int:
        """Total bytes held by the tabulated planes ``q`` and ``qb``."""
        return int(self.q.nbytes + self.qb.nbytes)

    @property
    def has_alpha(self):
        return self.nq == len(cit.QUANTITIES)

    @classmethod
    def build(cls, material, alpha=True, workers=1, cache=True, radii=RADII, lT=LT, lX=LX, y_nodes=Y_NODES,
              dtype=np.float32):
        """Every radius's planes (``build_radius``), from the disk cache where present."""
        from .charging import _cache_dir, physics_hash

        out = []
        for a in radii:
            key = (f"isrf_{material}_{a:.6e}_{physics_hash()}_{_isrf_hash(y_nodes)}_a{int(alpha)}_{lT.size}x{lX.size}_"
                   f"{lT[0]:g}_{lT[-1]:g}_{lX[0]:g}_{lX[-1]:g}_y{y_nodes.size}_v{FORMAT_VERSION}.npz")
            path = _cache_dir() / key
            if cache and path.exists():
                with np.load(path) as z:
                    out.append((z["q"], z["qb"]))
                continue
            q, qb = build_radius(material, a, alpha, workers, cache, lT, lX, y_nodes)
            if cache:
                np.savez(path, q=q, qb=qb)
            out.append((q, qb))
        return cls(material, np.stack([o[0] for o in out]), np.stack([o[1] for o in out]), radii, lT, lX, y_nodes,
                   dtype=dtype)

    # ------------------------------------------------------------------ the lookup
    def _corner(self, k, i, j, ly):
        """The planes of radius k at node (i, j) for log10 y = ly (step 1 of the module doc)."""
        v = np.asarray(self.q[k, :, i, j], dtype=np.float64)
        if i >= self.iT or j < self.jX:
            return v
        ys = np.log10(self.y_nodes)
        ly = min(max(ly, ys[-1]), ys[0])
        m = 0 if ly >= ys[1] else 1
        lo = v if m == 0 else np.asarray(self.qb[k, 0, :, i, j - self.jX], dtype=np.float64)
        hi = np.asarray(self.qb[k, m, :, i, j - self.jX], dtype=np.float64)
        w = (ly - ys[m]) / (ys[m + 1] - ys[m])
        out = (1.0 - w) * lo + w * hi
        if lo[3] > 0.0 and hi[3] > 0.0:
            out[3] = math.exp((1.0 - w) * math.log(lo[3]) + w * math.log(hi[3]))
        return out

    def _planes(self, k, lt, lx, ly):
        """Steps 1-2 on radius k."""
        lT, lX = self.lT, self.lX
        fi = (lt - lT[0]) / (lT[1] - lT[0])
        fj = (lx - lX[0]) / (lX[1] - lX[0])
        i = min(int(fi), lT.size - 2)
        j = min(int(fj), lX.size - 2)
        u, v = fi - i, fj - j
        return ((1.0 - u) * (1.0 - v) * self._corner(k, i, j, ly) + u * (1.0 - v) * self._corner(k, i + 1, j, ly)
                + (1.0 - u) * v * self._corner(k, i, j + 1, ly) + u * v * self._corner(k, i + 1, j + 1, ly))

    def lookup(self, a, T, n_e, G0, n_eff=None):
        """<Z>, sigma, Gamma, Lambda [erg/s per grain], D (the impactor charges ``charging_isrf_tables.D_CHARGES``) and,
        with alpha planes, alpha [cm^3/s per grain] of a grain of radius a [cm] at the background G0 [Habing], T [K],
        n_e [cm^-3] and the effective ion density n_eff [cm^-3] (None: n_e)."""
        lt = min(max(math.log10(T), self.lT[0]), self.lT[-1])
        lx = min(max(math.log10(max(n_e, 1e-300) / max(G0, 1e-300)), self.lX[0]), self.lX[-1])
        ly = 0.0 if n_eff is None else math.log10(max(n_eff, 1e-300) / max(n_e, 1e-300))
        r = self.radii
        k = int(np.clip(np.searchsorted(r, a, side="right") - 1, 0, r.size - 2))
        w = min(max(math.log(a / r[k]) / math.log(r[k + 1] / r[k]), 0.0), 1.0)
        q0, q1 = self._planes(k, lt, lx, ly), self._planes(k + 1, lt, lx, ly)
        c = (1.0 - w) * q0 + w * q1
        for p, e in _POT:
            c[p] = ((1.0 - w) * q0[p] / r[k] ** e + w * q1[p] / r[k + 1] ** e) * a ** e
        nD = len(cit.D_CHARGES)
        out = dict(Zmean=float(c[0]), Zsigma=float(c[1]), Gamma=G0 * math.exp(c[2]), Lambda=n_e * math.sqrt(T) * c[3],
                   D=np.exp(c[4:4 + nD]))
        if self.has_alpha:
            out["alpha"] = np.exp(c[4 + nD:])
        return out

    # ------------------------------------------------------------------ file
    # text: '#' header lines, then
    #   version material(1 graphite, 2 silicate) nR nT nX nY nQ iT jX
    #   radii [cm] (nR); log10 T (nT); log10 x (nX); y nodes (nY)
    #   per radius: the nQ y = 1 planes, each nT rows of nX; then per y node 2..nY the nQ block planes, each iT rows
    #   of nX - jX (x nodes jX+1..nX)
    def write(self, path, label=""):
        path = Path(path)
        mat_name = self.material.strip().lower()
        if not mat_name or any(ch.isspace() for ch in mat_name):
            raise ValueError(f"invalid ISRF table material name {self.material!r}")
        if mat_name in _LEGACY_MATERIAL_CODE:
            ver, mat_tok = FORMAT_VERSION, str(_LEGACY_MATERIAL_CODE[mat_name])
        else:
            ver, mat_tok = FORMAT_VERSION_NAMED, mat_name
        names = cit.QUANTITIES[:self.nq]
        with open(path, "w") as f:
            f.write(f"# pyCALIMA gsd.isrf_table: the area-node charge without local RT photons, format {ver}"
                    f"; {self.material}{(' ' + label) if label else ''}\n")
            f.write("# the Mathis ISRF at G0 = 1 Habing; x = n_e/G0 [cm^-3]; the ions one H+ at y n_e "
                    "(y = n_eff/n_e, gsd.charging.effective_ions); every node on the exact P(Z)\n")
            f.write("# planes: " + " ".join(names) + "; Gamma = G0 exp(lnGamma1), Lambda = n_e sqrt(T) lambda1\n")
            f.write(f"# the y block: log10 T <= {BLOCK[0]:g}, log10 x >= {BLOCK[1]:g}\n")
            f.write(f"{ver} {mat_tok} {self.radii.size} {self.lT.size} {self.lX.size} {self.y_nodes.size} "
                    f"{self.nq} {self.iT} {self.jX}\n")
            for v in (self.radii, self.lT, self.lX, self.y_nodes):
                f.write(" ".join(f"{x:.15e}" for x in v) + "\n")
            for k in range(self.radii.size):
                for p in range(self.nq):
                    for row in self.q[k, p]:
                        f.write(" ".join(f"{float(x):.15e}" for x in row) + "\n")
                for m in range(self.y_nodes.size - 1):
                    for p in range(self.nq):
                        for row in self.qb[k, m, p]:
                            f.write(" ".join(f"{float(x):.15e}" for x in row) + "\n")
        return path

    @classmethod
    def read(cls, path, dtype=np.float32):
        lines = [l for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith("#")]
        head = lines[0].split()
        ver = int(head[0])
        if ver == FORMAT_VERSION:
            mat = _LEGACY_CODE_MATERIAL[int(head[1])]
        elif ver == FORMAT_VERSION_NAMED:
            mat = str(head[1])
        else:
            raise ValueError(f"{path}: format {ver}, expected {FORMAT_VERSION} or {FORMAT_VERSION_NAMED}")
        nR, nT, nX, nY, nQ, iT, jX = (int(v) for v in head[2:9])
        radii, lT, lX, y = (np.array(lines[1 + n].split(), float) for n in range(4))
        nb = nX - jX
        q = np.zeros((nR, nQ, nT, nX))
        qb = np.zeros((nR, nY - 1, nQ, iT, nb))
        r = 5
        for k in range(nR):
            q[k] = np.array([l.split() for l in lines[r:r + nQ * nT]], float).reshape(nQ, nT, nX)
            r += nQ * nT
            for m in range(nY - 1):
                qb[k, m] = np.array([l.split() for l in lines[r:r + nQ * iT]], float).reshape(nQ, iT, nb)
                r += nQ * iT
        return cls(mat, q, qb, radii, lT, lX, y, dtype=dtype)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--materials", default="graphite,silicate")
    ap.add_argument("--no-alpha", action="store_true", help="only the 8 planes without the recombination")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    from pycalima._provenance import provenance_string

    Path(a.out).mkdir(parents=True, exist_ok=True)
    for m in a.materials.split(","):
        t = AreaNodeISRF.build(m, alpha=not a.no_alpha, workers=a.workers)
        p = t.write(Path(a.out) / f"gsd_isrf_{m}.dat", provenance_string())
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
