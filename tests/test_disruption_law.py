"""The shared disruption law (``pycalima.models.dust_charge.disruption``): its anchors, the old rules it keeps, the seam,
monotonicity and the classical limit (CALIMA_GSD_dev studies/disruption_law_20261208, DESIGN.md sec. 7, L0)."""
import math
from dataclasses import replace

import numpy as np
import pytest

from pycalima.models.dust_charge import disruption as D


def test_the_molecular_end_gives_holm11s_thermodynamic_limits_and_c60s_coulomb_limit():
    """Holm+11's DFT limits q = 2, 2, 2, 3, 4 at N_C 10-24 and C60^12+ (the PAH's 0.2 N_C), with C60's own q = 14 the
    emission term's anchor: x_em(C60) in (14, 15], so C60's emission top is 14."""
    n = np.array([10, 12, 14, 16, 24, 60])
    z, ch = D.PAH.top(D.radius(n, D.RHO_PAH), n)
    assert z.tolist() == [2, 2, 2, 3, 4, 12] and set(ch) == {D.THERMODYNAMIC}
    x = float(D.PAH.x_emission(D.radius(60, D.RHO_PAH), 60))
    assert 14.0 < x <= 15.0
    assert D.C_C60 == pytest.approx(1.8095, abs=1e-4) and D.C_HOLM11 == 6.30 / 2.88


def test_the_old_rules_are_kept_bit_for_bit():
    """``rule="holm11"``: pahchem's min(floor(0.2 N_C), ceil(2.19 sqrt(N_C)) - 1) for N_C 1-5000; ``continuum``: the
    grains' Z_c = ceil(a^2 (4 pi S)^1/2 / e) with no disruption above the 3e8 V/cm field."""
    n = np.arange(1, 5001)
    old = np.array([int(min(np.floor(0.2 * k), np.ceil(6.30 / 2.88 * np.sqrt(k)) - 1)) for k in n])
    assert np.array_equal(D.HOLM11.top(D.radius(n, D.RHO_PAH), n)[0], old)
    a = np.geomspace(3e-8, 1e-4, 2001)
    law = D.continuum(1e10, 3e8)
    z, ch = law.top(a, D.atoms(a, 1.6))
    zc = np.array([math.ceil(x * x * math.sqrt(4.0 * math.pi * 1e10) / D.E_STATC) for x in a])
    zife = a * a * (3e8 / 299.792458) / D.E_STATC
    assert np.array_equal(z, zc - 1) and np.array_equal(ch == D.NONE, zc > zife)


def test_the_seam_has_no_jump():
    """A PAH of N_C = 400 (a at 2.24 g cm^-3) and the grain bin of the same N_C (a-C at 1.6 g cm^-3) share the emission
    limit (its E_inf term at the PAH convention's radius): the same top, 40, against 43 and 8 before the law."""
    n = 400.0
    z_pah = D.PAH.top(D.radius(n, D.RHO_PAH), n)
    z_grain = D.CARBON.top(D.radius(n, 1.6), n)
    assert int(z_pah[0]) == int(z_grain[0]) == 40 and z_pah[1] == z_grain[1] == D.EMISSION
    assert int(D.continuum().top(D.radius(n, 1.6), n)[0]) == 8


@pytest.mark.parametrize("material, rho", [("ac", 1.6), ("graphite", 2.24), ("silicate", 3.3)])
def test_the_top_never_falls_with_size(material, rho):
    """Z_top non-decreasing on 1e5 radii from 0.3 nm to 10 um, at the defaults and every one-at-a-time end and corner of
    ``RANGES``, and so is x_f (p_S <= 4). At the defaults the channel changes once, from emission to fracture. At the
    range ends it can change more often: a weak ideal strength puts a fracture top at N_C ~ 100, and a bulk strength
    above E_inf^2 / 4 pi (7.97e10 at 3e8 V/cm) hands the largest grains back to field emission (DS79's ordering)."""
    a = np.geomspace(3e-8, 1e-3, 100000)
    for name, law in D.range_ends(material).items():
        n = D.atoms(a, rho, law.m_atom)
        z, ch = law.top(a, n)
        assert np.all(np.diff(z) >= 0), name
        assert np.all(np.diff(law.x_fracture(a)) >= 0.0), name
        if name == "default":
            grain = ch != D.THERMODYNAMIC
            flips = np.flatnonzero(ch[grain][1:] != ch[grain][:-1])
            assert flips.size == 1 and ch[grain][flips[0]] == D.EMISSION and ch[grain][flips[0] + 1] == D.FRACTURE


def test_large_grains_take_the_classical_bulk_strength():
    """Beyond twice the takeover size a_10 = a_S ((S_id/S_inf - 1)/0.21 - 1)^1/4 the top is Z_c(S_inf) - 1 to 1 %, and
    it is fracture-limited."""
    for law, rho in ((D.CARBON, 1.6), (D.SILICATE, 3.3)):
        a10 = law.a_S * ((law.S_id / law.S_inf - 1.0) / 0.21 - 1.0) ** 0.25
        a = np.geomspace(2.0 * a10, 1e-4, 200)
        z, ch = law.top(a, D.atoms(a, rho, law.m_atom))
        zc = np.ceil(a * a * np.sqrt(4.0 * math.pi * law.S_inf) / D.E_STATC) - 1.0
        assert np.all(np.abs(z / zc - 1.0) <= 0.01) and set(ch) == {D.FRACTURE}


def test_the_switch_radius_and_the_defaults():
    """The em -> f switch of the defaults: 5.6 nm for a-C (1.6, its E_inf term at the PAH radius) and 2.8 nm for silicate
    (DESIGN.md sec. 1.4); the strengths at the ends of the size range."""
    sw_c = D.CARBON.switch_radius(1.6)
    sw_s = D.SILICATE.switch_radius(3.3)
    assert sw_c.size == 1 and 5e-7 < sw_c[0] < 6e-7
    assert sw_s.size == 1 and 2.5e-7 < sw_s[0] < 3.1e-7
    assert D.CARBON.strength(1e-9) == pytest.approx(1e12, rel=1e-6)
    assert D.CARBON.strength(1e-3) == pytest.approx(1e10, rel=1e-9)


def test_invalid_laws_are_refused():
    with pytest.raises(ValueError):
        D.DisruptionLaw(p_S=5.0)
    with pytest.raises(ValueError):
        D.DisruptionLaw(S_id=1e9)
    with pytest.raises(ValueError):
        D.DisruptionLaw(rule="other")
    with pytest.raises(ValueError):
        D.DisruptionLaw(E_inf=0.0, c_em=0.0)


def test_the_emission_erosion_speed():
    """da/dt = -nu m R / (4 pi a^2 rho): one carbon atom per ion from a 1 nm grain at 1.6 g cm^-3."""
    a, rate, rho = 1e-7, 2.0, 1.6
    v = D.CARBON.emission_speed(a, rate, rho)
    assert v == pytest.approx(-D.M_C * rate / (4.0 * math.pi * a * a * rho), rel=1e-15)
    assert replace(D.CARBON, nu_em=2.0).emission_speed(a, rate, rho) == pytest.approx(2.0 * v, rel=1e-15)


def test_materials_take_their_family():
    assert D.for_material("silicate") is D.SILICATE and D.for_material("ac") is D.CARBON
    assert D.for_material("graphite", S_inf=1e9).S_inf == 1e9



def test_multi_material_registry_and_unknown_raises():
    """Mg-silicates, forsterite, enstatite and iron resolve to their true family and m_atom; unknown raises."""
    assert D.family("mg_silicate") == "silicate"
    assert D.family("forsterite") == "silicate"
    assert D.family("enstatite") == "silicate"
    assert D.family("iron") == "iron"
    assert D.family("themis_ac") == "carbon"
    assert D.for_material("mg_silicate").m_atom == pytest.approx(D.M_MG_SILICATE_ATOM)
    assert D.for_material("forsterite").m_atom == pytest.approx(D.M_FORSTERITE_ATOM)
    assert D.for_material("enstatite").m_atom == pytest.approx(D.M_ENSTATITE_ATOM)
    assert D.for_material("iron") == D.IRON
    assert D.for_material("iron").m_atom == pytest.approx(D.M_IRON_ATOM)
    with pytest.raises(ValueError, match="unknown disruption material"):
        D.for_material("unobtainium")


@pytest.mark.parametrize("material,rho", [
    ("themis_ac", 1.6),
    ("graphite", 2.24),
    ("mg_silicate", 3.23),
    ("silicate", 3.3),
    ("iron", 7.87),
])
def test_d10_monotone_and_continuous_across_arbitrary_densities(material, rho):
    """CODE D10: Z_top(a) is non-decreasing and finite from 0.3 nm to 10 um for every material and density."""
    law = D.for_material(material)
    a = np.geomspace(3e-8, 1e-3, 1000)
    z, ch = law.top(a, D.atoms(a, rho, law.m_atom))
    assert np.all(np.diff(z) >= 0)
    assert np.all(z >= 0)


def test_literature_benchmarks_ds79_wdb06_tik20_holm11_c60():
    """Verify DisruptionLaw against published benchmarks:
    - DS79 / WD00 / WDB06 Eq. 30 / TIK20 Eq. 5: Z_f = a^2 (4 pi S)^1/2 / e at S = 1e10 erg cm^-3
      (7.4e4 at a = 0.1 um, 7.4e2 at a = 10 nm);
    - DS79 / WD00 Sec. 4.2 ion field emission at E_inf = 3e8 V/cm: Z_ife = 2.08e5 at a = 0.1 um;
    - Holm et al. 2011 (JCP 134, 044301) thermodynamic limits: q_max = 2, 2, 2, 3, 4 at N_C = 10, 12, 14, 16, 24;
    - Diaz-Tendero et al. 2005 (PRL 95, 013401) C60 Coulomb limit: Z_top(N_C=60) = 14."""
    # Classical fracture at a = 0.1 um (1e-5 cm): Z_f = (1e-5)^2 * sqrt(4 pi * 1e10) / 4.8032047e-10 = 73802.7
    a_01 = 1e-5
    zf_expected = a_01 ** 2 * math.sqrt(4.0 * math.pi * 1e10) / D.E_STATC
    for mat, rho in (("graphite", 2.24), ("silicate", 3.3), ("iron", 7.87)):
        law = D.for_material(mat)
        z, ch = law.top(a_01, D.atoms(a_01, rho, law.m_atom))
        assert ch == D.FRACTURE
        assert int(z) == pytest.approx(int(math.ceil(zf_expected) - 1), rel=1e-4)
    # DS79 / WD00 ion field emission at E_inf = 3e8 V/cm, a = 0.1 um
    z_ife_expected = a_01 ** 2 * (3e8 / D.V_PER_STATV) / D.E_STATC
    assert float(D.SILICATE.x_field(a_01)) == pytest.approx(z_ife_expected, rel=1e-12)
    assert z_ife_expected == pytest.approx(2.08338e5, rel=1e-4)
    # Holm+11 PAH thermodynamic limits
    for nc, q_exp in ((10, 2), (12, 2), (14, 2), (16, 3), (24, 4)):
        z, ch = D.CARBON.top(D.radius(nc, D.RHO_PAH), nc)
        assert int(z) == q_exp and ch == D.THERMODYNAMIC
    # C60 Coulomb limit (Diaz-Tendero+05: C60^14+ is highest surviving emission charge; q_th=0 for pure C60)
    z60, ch60 = D.for_material("carbon", q_th=0.0).top(D.radius(60, D.RHO_PAH), 60)
    assert int(z60) == 14 and ch60 == D.EMISSION
