"""The highest charge a PAH or a grain survives, from the molecules to classical grains: one size-dependent law.

PAHs (``pahchem.impact.coulomb_limit``) and the grain bins (``gsd.charging``) share it, so the top charge has no jump
at the molecule-grain seam. The design, its sources and its checks: CALIMA_GSD_dev
``studies/disruption_law_20261208/DESIGN.md``. Units cgs; fields in V/cm, as the literature quotes them.

A particle of N atoms (N_C carbons) and radius a has three limits on its charge Z, each a continuous charge x:

- thermodynamic fragmentation, x_th = q_th N_C: a PAH above it is unstable even cold (Holm et al. 2011, J. Chem.
  Phys. 134, 044301: q = 2, 2, 2, 3, 4 at N_C 10, 12, 14, 16, 24, which pin q_th to [0.200, 0.208));
- fracture, x_f = a^2 (4 pi S(a))^1/2 / e: the electrostatic stress (U/a)^2 / 4 pi reaches the tensile strength
  (Draine & Salpeter 1979; Waxman & Draine 2000; WDB06 eq. 30; Tazaki, Ichikawa & Kokubo 2020 eq. 5), with
  S(a) = S_inf + (S_id - S_inf) / (1 + (a / a_S)^p_S): the ideal (flawless) strength at a << a_S, the bulk one at
  a >> a_S;
- emission, x_em^2 = (E_inf a_em^2 / e)^2 + c_em^2 N: an ion leaves and the particle survives one atom smaller. At
  large a, ion field emission at E_inf (WD00 sec. 4.2, DS79: 3e8 V/cm). At small a, the molecular barrier law
  Z ~ c_em N^1/2: C60's Coulomb limit q = 14 (Diaz-Tendero et al. 2005, PRL 95, 013401) gives c_em = 1.81, and the
  proton-emission barrier of Holm et al. 2011, B = 6.30 - 2.88 q / N_C^1/2 eV, gives 2.19. The E_inf term is taken
  at a_em, the radius of the N atoms at density ``rho_em``: the PAHs' convention (2.24 g cm^-3) for carbon, so that a
  PAH and a grain bin of the same N_C have the same emission limit at the seam (the user's choice, 2026-12-09).

The highest surviving charge of each is ceil(x) - 1 (floor(x_th) for the thermodynamic one), and
Z_top = min(floor(x_th), ceil(min(x_f, x_em)) - 1). Past it ("channel"):

- ``THERMODYNAMIC`` ('th') or ``FRACTURE`` ('f'): catastrophic, the particle is destroyed (a Coulomb explosion);
- ``EMISSION`` ('em'): one ion per charge past the top; the particle returns to Z_top with one atom (a proton for an
  H-bearing PAH) less.

The choice between fracture and emission is made on the continuous x (emission where x_em < x_f), so the channel
changes only where the two curves cross, where Z_top is continuous, and Z_top is non-decreasing in a wherever both
are (p_S <= 4). At the defaults they cross once (em below, f above: 5.6 nm for a-C at 1.6 g cm^-3, 2.8 nm for
silicate). At the ends of ``RANGES`` they can cross more often: a weak ideal strength gives a fracture top near
N_C ~ 100, and a bulk strength above E_inf^2 / 4 pi (7.97e10 at 3e8 V/cm) hands the largest grains back to field
emission (DS79's ordering). The thermodynamic term is compared as an integer: a top is emission-limited only strictly
below floor(q_th N_C), pahchem's convention.

Two rules reproduce what the codes did before this law, bit for bit: ``rule="continuum"`` (the grains: Z_c =
ceil(a^2 (4 pi S_inf)^1/2 / e) at every size, and no disruption where Z_c exceeds the field-emission charge at E_inf)
and ``rule="holm11"`` (the PAHs: min(floor(0.2 N_C), ceil(2.19 N_C^1/2) - 1)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

E_STATC = 4.8032047e-10            # esu (as ``rt_group_charging``)
V_PER_STATV = 299.792458           # V per statvolt
AMU = 1.66053906660e-24            # g
M_C = 12.011 * AMU                 # g: a carbon atom
#: g: the mean atom of the silicate formula unit MgFeSiO4 (172.24 amu over 7 atoms)
M_SILICATE_ATOM = 172.24 / 7.0 * AMU
#: g: mean atom masses of Mg-rich silicates and metallic iron
M_FORSTERITE_ATOM = 140.69 / 7.0 * AMU     # Mg2SiO4 (7 atoms)
M_ENSTATITE_ATOM = 100.39 / 5.0 * AMU      # MgSiO3 (5 atoms)
M_MG_SILICATE_ATOM = 542.26 / 27.0 * AMU   # Mg6Si5O16 (27 atoms)
M_IRON_ATOM = 55.845 * AMU                 # Fe
#: g cm^-3: pahchem's (WD01's) PAH radius convention, a = 10 A (N_C / 468)^1/3
RHO_PAH = 2.24
#: (a, b) [eV] of the proton-emission barrier B = a - b q / N_C^1/2, our fit to Holm et al. 2011's Fig. 7 (pahchem
#: ``impact.FISSION_BARRIER``)
HOLM11_BARRIER = (6.30, 2.88)
C_HOLM11 = HOLM11_BARRIER[0] / HOLM11_BARRIER[1]          # 2.1875: B = 0 at q = 2.19 N_C^1/2
#: erg cm^-2: kappa of the Rayleigh-like form x^2 = 16 pi kappa a^3 / e^2 that gives C60 (a at RHO_PAH) x = 14.0
KAPPA_C60 = 7.07e3

THERMODYNAMIC, FRACTURE, EMISSION, NONE = "th", "f", "em", "none"
RULES = ("seam", "continuum", "holm11")


def radius(n, rho, m_atom=M_C):
    """Radius [cm] of ``n`` atoms of mass ``m_atom`` [g] at density ``rho`` [g cm^-3]."""
    return (3.0 * np.asarray(n, dtype=float) * m_atom / (4.0 * math.pi * rho)) ** (1.0 / 3.0)


def atoms(a, rho, m_atom=M_C):
    """Number of atoms of mass ``m_atom`` [g] in a sphere of radius ``a`` [cm] at density ``rho`` [g cm^-3]."""
    return 4.0 * math.pi * rho * np.asarray(a, dtype=float) ** 3 / (3.0 * m_atom)


def c_of_kappa(kappa, rho=RHO_PAH, m_atom=M_C):
    """c_em of the Rayleigh-like term x^2 = 16 pi kappa a^3 / e^2 written as c_em^2 N at density ``rho``."""
    return math.sqrt(16.0 * math.pi * kappa * 3.0 * m_atom / (4.0 * math.pi * rho)) / E_STATC


#: c_em of C60's q = 14 (1.8095): its top is 14 with the E_inf term too (x_em = 14.98)
C_C60 = c_of_kappa(KAPPA_C60)


@dataclass(frozen=True)
class DisruptionLaw:
    """The law's parameters (run-time options; their sources and ranges: ``RANGES`` and the module docstring).

    - ``S_inf``, ``S_id`` [erg cm^-3]: the bulk (flawed) and ideal (flawless) tensile strengths; ``a_S`` [cm] the
      strengthening size and ``p_S`` the transition's steepness (<= 4 keeps x_f non-decreasing in a); a_S = 0: S_inf
      at every size;
    - ``E_inf`` [V/cm]: the macroscopic ion field-emission field; ``c_em``: the molecular emission term c_em N^1/2;
    - ``q_th``: the thermodynamic limit per carbon (0: none);
    - ``nu_em``: atoms per emitted ion (the emission erosion, ``emission_speed``);
    - ``rho_em`` [g cm^-3]: the density of the radius the E_inf term is taken at (None: the particle's own radius);
    - ``m_atom`` [g]: the mass per atom of N (carbon, or a silicate's mean atom);
    - ``rule``: "seam" (this law), "continuum" (the grains' rule before it, with S_inf and E_inf) or "holm11" (the
      PAHs' rule before it)."""
    S_inf: float = 1e10
    S_id: float = 1e12
    a_S: float = 3e-7
    p_S: float = 4.0
    E_inf: float = 3e8
    c_em: float = C_C60
    q_th: float = 0.2
    nu_em: float = 1.0
    rho_em: float | None = RHO_PAH
    m_atom: float = M_C
    rule: str = "seam"

    def __post_init__(self):
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, not {self.rule!r}")
        if self.rule == "seam":
            if not self.S_inf > 0.0 or self.S_id < self.S_inf:
                raise ValueError("the strengths need 0 < S_inf <= S_id")
            if self.a_S < 0.0 or not 0.0 < self.p_S <= 4.0:
                raise ValueError("a_S >= 0 and 0 < p_S <= 4 (above 4 the fracture charge falls with size)")
            if self.E_inf < 0.0 or self.c_em < 0.0 or self.q_th < 0.0 or self.nu_em <= 0.0:
                raise ValueError("E_inf, c_em and q_th must be >= 0 and nu_em > 0")
            if self.E_inf == 0.0 and self.c_em == 0.0:
                raise ValueError("no emission term (E_inf = c_em = 0): use a large E_inf to switch emission off")

    # -- the three limits ------------------------------------------------------------------------------------------
    def strength(self, a):
        """S(a) [erg cm^-3]."""
        a = np.asarray(a, dtype=float)
        if self.rule != "seam" or self.a_S <= 0.0:
            return np.full(a.shape, float(self.S_inf))
        return self.S_inf + (self.S_id - self.S_inf) / (1.0 + (a / self.a_S) ** self.p_S)

    def x_fracture(self, a):
        """x_f: the charge whose stress is S(a)."""
        a = np.asarray(a, dtype=float)
        return a * a * np.sqrt(4.0 * math.pi * self.strength(a)) / E_STATC

    def x_field(self, a):
        """The charge whose surface field at radius ``a`` is E_inf."""
        a = np.asarray(a, dtype=float)
        return a * a * (self.E_inf / V_PER_STATV) / E_STATC

    def x_emission(self, a, n):
        """x_em: the emission limit of N = ``n`` atoms of radius ``a`` (the E_inf term at ``rho_em``'s radius)."""
        a_em = np.asarray(a, dtype=float) if self.rho_em is None else radius(n, self.rho_em, self.m_atom)
        xe = self.x_field(a_em)
        return np.sqrt(xe * xe + self.c_em ** 2 * np.asarray(n, dtype=float))

    def x_thermo(self, n):
        """x_th = q_th N (inf without the term)."""
        n = np.asarray(n, dtype=float)
        return self.q_th * n if self.q_th > 0.0 else np.full(n.shape, np.inf)

    # -- the top and its channel -----------------------------------------------------------------------------------
    def top(self, a, n=None):
        """(Z_top, channel) of particles of radius ``a`` [cm] and ``n`` atoms (default: ``a``'s atoms at RHO_PAH, a
        PAH): int64 and str arrays of the broadcast shape. The channel is THERMODYNAMIC, FRACTURE, EMISSION, or NONE
        (``rule="continuum"`` where the field-emission charge is below Z_c: no disruption, as before the law)."""
        a = np.asarray(a, dtype=float)
        n = atoms(a, RHO_PAH, self.m_atom) if n is None else np.asarray(n, dtype=float)
        a, n = np.broadcast_arrays(a, n)
        if self.rule == "continuum":
            zc = np.ceil(a * a * np.sqrt(4.0 * math.pi * self.S_inf) / E_STATC)
            ch = np.where(zc > self.x_field(a), NONE, FRACTURE)
            return (zc - 1.0).astype(np.int64), ch
        zth = np.floor(self.q_th * n)
        if self.rule == "holm11":
            zem = np.ceil(HOLM11_BARRIER[0] / HOLM11_BARRIER[1] * np.sqrt(n)) - 1.0
            return np.minimum(zth, zem).astype(np.int64), np.where(zem < zth, EMISSION, THERMODYNAMIC)
        xf, xem = self.x_fracture(a), self.x_emission(a, n)
        zc = np.ceil(np.minimum(xf, xem)) - 1.0
        if self.q_th <= 0.0:
            zth = np.full(zc.shape, np.inf)
        z = np.minimum(zth, zc)
        ch = np.where(zth <= zc, THERMODYNAMIC, np.where(xem < xf, EMISSION, FRACTURE))
        return z.astype(np.int64), ch

    def switch_radius(self, rho, a_lo=3e-8, a_hi=1e-3):
        """Radii [cm] in [a_lo, a_hi] where the channel changes between emission and fracture for particles of density
        ``rho`` (bisection on x_em - x_f to 1e-12 relative); empty if it does not. a_lo = 0.3 nm: below it (a few
        atoms, where the thermodynamic limit binds anyway) the curves of a-C cross once more, at 0.21 nm."""
        def d(a):
            return float(self.x_emission(a, atoms(a, rho, self.m_atom)) - self.x_fracture(a))
        grid = np.geomspace(a_lo, a_hi, 2001)
        v = np.array([d(x) for x in grid])
        out = []
        for i in np.flatnonzero(np.sign(v[:-1]) != np.sign(v[1:])):
            lo, hi = grid[i], grid[i + 1]
            while hi - lo > 1e-12 * hi:
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if np.sign(d(mid)) == np.sign(v[i]) else (lo, mid)
            out.append(0.5 * (lo + hi))
        return np.array(out)

    # -- the emission erosion --------------------------------------------------------------------------------------
    def emission_speed(self, a, rate, rho):
        """da/dt [cm s^-1] (<= 0) of grains of radius ``a`` [cm] and density ``rho`` [g cm^-3] that emit ions at
        ``rate`` [s^-1]: nu_em atoms of mass m_atom each."""
        a = np.asarray(a, dtype=float)
        return -self.nu_em * self.m_atom * np.asarray(rate, dtype=float) / (4.0 * math.pi * a * a * rho)


#: carbon, PAHs and grains (graphite, the a-C family): C60's emission anchor, Holm's thermodynamic limit, today's
#: S_inf = 1e10, graphene's ideal strength order, a_S = 3 nm (DESIGN.md sec. 1, the user's choices of 2026-12-09)
CARBON = DisruptionLaw()
PAH = CARBON
#: silicate: TIK20's S_inf = 1e10, a pristine-fibre ideal strength, no molecular terms (no cluster data), the
#: particle's own radius for the field term
SILICATE = DisruptionLaw(S_id=1.3e11, c_em=0.0, q_th=0.0, rho_em=None, m_atom=M_SILICATE_ATOM)
#: metallic iron: bulk tensile strength S_inf = 1e10 erg cm^-3 (1 GPa), pristine iron-whisker ideal strength
#: S_id = 1.5e11 erg cm^-3 (15 GPa; Brenner 1956), macroscopic field-emission limit E_inf = 3e8 V/cm, m_atom = 55.845 amu
IRON = DisruptionLaw(S_inf=1e10, S_id=1.5e11, c_em=0.0, q_th=0.0, rho_em=None, m_atom=M_IRON_ATOM)
#: the PAH rule before the law (pahchem 2026-11-04 to 2026-12-09)
HOLM11 = DisruptionLaw(rule="holm11")

#: the ranges for the marginalisation (DESIGN.md sec. 1.5): {material: {parameter: (low, high)}}
RANGES = {
    "carbon": {"S_inf": (1e9, 1e11), "S_id": (5.6e11, 1.3e12), "a_S": (1e-7, 1.1e-6), "E_inf": (2e8, 6e8),
               "c_em": (C_C60, C_HOLM11), "nu_em": (1.0, 2.0)},
    "silicate": {"S_inf": (1e9, 1e11), "S_id": (8e10, 3e11), "a_S": (1e-7, 1.1e-6), "E_inf": (2e8, 6e8),
                 "c_em": (0.0, C_C60), "nu_em": (1.0, 2.0)},
    "iron": {"S_inf": (3e9, 3e10), "S_id": (1e11, 2e11), "a_S": (1e-7, 1.1e-6), "E_inf": (2e8, 6e8),
             "c_em": (0.0, 0.0), "nu_em": (1.0, 2.0)},
}

_CARBON_NAMES = frozenset({
    "carbon", "graphite", "graphite_t94", "amorphous_carbon", "themis_ac", "ac", "a-c", "cm20", "pah", "diamond",
})
_CARBON_PREFIXES = ("acx", "ach", "graphite", "carbon", "amorphous_carbon", "pah")
_SILICATE_NAMES = frozenset({
    "silicate", "astrosil", "olivine", "pyroxene", "mg_silicate", "forsterite", "enstatite",
})
_SILICATE_PREFIXES = ("silicate", "astrosil", "olivine", "pyroxene", "mg_silicate", "forsterite", "enstatite")
_IRON_NAMES = frozenset({"iron", "fe", "metallic_iron"})
_SILICATE_M_ATOM = {
    "mg_silicate": M_MG_SILICATE_ATOM,
    "forsterite": M_FORSTERITE_ATOM,
    "enstatite": M_ENSTATITE_ATOM,
}


def continuum(S_max=1e10, E_ife=3e8):
    """The grains' rule before the law: Z_c from the constant ``S_max`` [erg cm^-3], none above the ``E_ife`` [V/cm]
    field (``ChargeState.explosion_rate``)."""
    return DisruptionLaw(S_inf=float(S_max), E_inf=float(E_ife), a_S=0.0, c_em=0.0, q_th=0.0, rho_em=None,
                         rule="continuum")


def family(material):
    """'silicate', 'iron' or 'carbon' for a known grain material name; raises ``ValueError`` for unknown names."""
    key = str(material).strip().lower()
    if key in _SILICATE_NAMES or key.startswith(_SILICATE_PREFIXES):
        return "silicate"
    if key in _IRON_NAMES:
        return "iron"
    if key in _CARBON_NAMES or key.startswith(_CARBON_PREFIXES):
        return "carbon"
    raise ValueError(f"unknown disruption material {material!r}; expected a carbon, silicate, or iron material")


def for_material(material, **changes):
    """The default law of ``material`` ('graphite', 'themis_ac', 'ac', 'acx*', 'silicate', 'mg_silicate',
    'forsterite', 'enstatite', 'iron', ...), with optional ``changes``."""
    key = str(material).strip().lower()
    fam = family(key)
    if fam == "silicate":
        m_ov = next((m for pref, m in _SILICATE_M_ATOM.items() if key.startswith(pref)), None)
        base = replace(SILICATE, m_atom=m_ov) if m_ov is not None else SILICATE
    elif fam == "iron":
        base = IRON
    else:
        base = CARBON
    return replace(base, **changes) if changes else base


def range_ends(material):
    """{name: law}: the default, each parameter at the ends of ``RANGES``, and the corners that lower ('weakest') and
    raise ('strongest') every limit."""
    base, rng = for_material(material), RANGES[family(material)]
    out = {"default": base}
    for k, (lo, hi) in rng.items():
        out[f"{k}_lo"], out[f"{k}_hi"] = replace(base, **{k: lo}), replace(base, **{k: hi})
    out["weakest"] = replace(base, **{k: v[0] for k, v in rng.items() if k != "nu_em"})
    out["strongest"] = replace(base, **{k: v[1] for k, v in rng.items() if k != "nu_em"})
    return out
