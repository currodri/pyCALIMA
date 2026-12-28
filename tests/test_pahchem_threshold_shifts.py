"""The Delta-SCF threshold shifts of dehydrogenated and super-hydrogenated states (``pahchem.threshold_shifts``)."""

import pytest

from pycalima.pahchem import threshold_shifts as ts
from pycalima.pahchem.baseline import BaselineModel, Params

PARENTS = ("C24", "C54", "C96")
EA, IP0, IP1 = -1, 0, 1


def test_ladder_covers_minus4_to_plus4_and_is_zero_at_the_parent():
    for parent in PARENTS:
        assert sorted(ts.LADDER[parent]) == list(range(-4, 5))
        assert ts.LADDER[parent][0] == (0.0, 0.0, 0.0)


def test_lower_configuration_signs():
    """A missing H raises the EA (the sigma anion) and the IPs; an odd extra H (a CH2 pi radical) lowers IP0 and
    raises the EA."""
    for parent in PARENTS:
        for dnh in range(-4, 0):
            assert ts.ladder_shift(parent, dnh, EA) > 0.0
            assert ts.ladder_shift(parent, dnh, IP0) > 0.0
        assert ts.ladder_shift(parent, 1, IP0) < 0.0 < ts.ladder_shift(parent, 1, EA)


def test_shifts_shrink_with_size():
    """The sigma-anion and CH2-radical steps fall towards the large-PAH limit, where the parent's own EA and IP catch
    up with them."""
    for dnh, z in ((-1, EA), (-3, EA), (1, IP0), (1, EA), (-4, IP0), (3, IP0), (4, IP0)):
        a, b, c = (abs(ts.ladder_shift(p, dnh, z)) for p in PARENTS)
        assert a > b > c


def test_extension_beyond_the_ladder():
    for parent in PARENTS:
        for z in (EA, IP0, IP1, 2, 3):
            assert ts.ladder_shift(parent, 5, z) == ts.ladder_shift(parent, 3, z)
            assert ts.ladder_shift(parent, 6, z) == ts.ladder_shift(parent, 4, z)
        assert ts.ladder_shift(parent, -5, EA) == ts.ladder_shift(parent, -3, EA)
        assert ts.ladder_shift(parent, -6, EA) == ts.ladder_shift(parent, -4, EA)
        for z in (IP0, IP1):
            assert ts.ladder_shift(parent, -8, z) == pytest.approx(2.0 * ts.ladder_shift(parent, -4, z))
        assert ts.ladder_shift(parent, -2, 2) == ts.ladder_shift(parent, -2, IP1)


def test_baseline_thresholds_follow_params():
    for parent in PARENTS:
        nh0 = BaselineModel(parent, None).nh0
        dft = BaselineModel(parent, None)
        rule = BaselineModel(parent, None, Params(threshold_shifts="andrews16"))
        for z in dft.charges:
            base = dft.ionisation_energy(z, nh0)
            assert rule.ionisation_energy(z, nh0) == base
            for nh in dft.nh_values:
                assert dft.ionisation_energy(z, nh) == pytest.approx(base + ts.ladder_shift(parent, nh - nh0, z))
                assert rule.ionisation_energy(z, nh) == pytest.approx(base + 0.1 * (nh0 - nh))
    with pytest.raises(ValueError, match="threshold_shifts"):
        BaselineModel("C24", None, Params(threshold_shifts="nope")).ionisation_energy(0, 11)


def test_size_laws_reproduce_the_ladder():
    """``law_shift`` at the ladder parents' own DFT thresholds gives ``LADDER`` to 0.07 eV (0.06 where C96 is estimated
    or interpolated; the rest to 0.03; +3 / +4, the +1 / +2 law plus DRIFT, to 0.04)."""
    for parent, (nc, ip0, _, ea) in ts.LADDER_PARENTS.items():
        for dnh in (-4, -3, -2, -1, 1, 2, 3, 4):
            for z in (EA, IP0, IP1):
                law = ts.law_shift(nc, dnh, z, ip0, ea - ts.DIFFUSE_EA_EV)
                assert law == pytest.approx(ts.ladder_shift(parent, dnh, z), abs=0.04 if dnh > 2 else 0.07)


def test_lower_configuration_forms_depend_on_the_parent():
    """The transfer test's forms: a parent whose EA already exceeds the sigma anion's gains nothing from a missing H, and
    a parent whose IP is below the CH2 radical's loses nothing from an extra one (C28H14, UID 2226: EA 1.54, IP 5.79 at
    N_C 28; the law gives +0.19 and -0.36, DFT +0.14 to +0.41 and -0.02 to -0.40 by site)."""
    nc = 28
    assert ts.law_shift(nc, -1, EA, 6.0, 2.2) == 0.0
    assert ts.law_shift(nc, 1, IP0, 5.0, 1.0) == 0.0
    assert ts.law_shift(nc, -1, EA, 5.79, 1.54 - ts.DIFFUSE_EA_EV) == pytest.approx(0.19, abs=0.01)
    assert ts.law_shift(nc, 1, IP0, 5.79, 1.54 - ts.DIFFUSE_EA_EV) == pytest.approx(-0.36, abs=0.01)
    assert ts.law_shift(nc, 0, EA, 5.79, 1.0) == 0.0


def test_size_laws_outside_the_ladder():
    """Below N_C 24, C24's shifts; above 96 the shift forms hold their C96 value; the dN_H extensions as the ladder's."""
    for z in (EA, IP0, IP1):
        for dnh in (-6, -1, 1, 3, 4, 5):
            assert ts.law_shift(10, dnh, z, 8.1, -0.2) == ts.ladder_shift("C24", dnh, z)
    assert ts.law_shift(400, 2, IP0, 5.0, 2.5) == ts.law_shift(96, 2, IP0, 5.0, 2.5)
    assert ts.law_shift(400, -8, IP0, 5.0, 2.5) == pytest.approx(2.0 * ts.law_shift(96, -4, IP0, 5.0, 2.5))
    assert ts.law_shift(60, -7, EA, 6.0, 1.0) == ts.law_shift(60, -3, EA, 6.0, 1.0)
    assert ts.law_shift(60, 6, IP1, 6.0, 1.0) == ts.law_shift(60, 4, IP1, 6.0, 1.0)
    assert ts.law_shift(60, 5, EA, 6.0, 1.0) == ts.law_shift(60, 3, EA, 6.0, 1.0)


def test_odd_parents_take_the_ladder_one_h_later():
    """An odd-N_H0 parent (a pi radical) is the ladder's +1 state: its odd extra-H counts close the shell (IP0 up, EA
    down), its even counts are radicals again (0), and its dehydrogenated states keep the even laws. EA and IP1 are
    LADDER[+2] - LADDER[+1] (``ODD_LAWS`` give the three ladder parents' differences to 0.07 eV); IP0 is fitted to the odd
    parents' own Delta-SCF, +1 H on the radical site (C27H13, C31H15, C43H17: +0.555, +0.557, +0.366 eV), and held at
    N_C 24 below, with no step there. C31H15's EA there: -0.72 eV."""
    for parent, (nc, ip0, _, ea) in ts.LADDER_PARENTS.items():
        for z in (EA, IP1):
            d = ts.ladder_shift(parent, 2, z) - ts.ladder_shift(parent, 1, z)
            assert ts.law_shift(nc, 1, z, ip0, ea, parent_odd=True) == pytest.approx(d, abs=0.07)
    for nc, dft in ((27, 0.555), (31, 0.557), (43, 0.366)):
        assert ts.law_shift(nc, 1, IP0, 5.5, 1.5, parent_odd=True) == pytest.approx(dft, abs=0.05)
    assert ts.law_shift(23.9, 1, IP0, 5.5, 1.5, parent_odd=True) == ts.law_shift(24, 1, IP0, 5.5, 1.5, parent_odd=True)
    for nc in (10, 31, 60, 400):
        def odd(dnh, z):
            return ts.law_shift(nc, dnh, z, 5.5, 1.5, parent_odd=True)
        assert odd(1, IP0) > 0.0 and odd(1, EA) < 0.0 and odd(1, 2) == odd(1, IP1)
        for z in (EA, IP0, IP1, 2):
            assert odd(2, z) == odd(4, z) == 0.0 and odd(3, z) == odd(1, z)
            for dnh in (-6, -1):
                assert odd(dnh, z) == ts.law_shift(nc, dnh, z, 5.5, 1.5)
    assert ts.law_shift(31, 1, EA, 5.545, 1.518, parent_odd=True) == pytest.approx(-0.72, abs=0.02)


def test_super_h_lower_configuration_forms_never_cross_the_parent():
    """EA = max(EA_parent, ...) and IP0 = min(IP_parent, ...) at every odd and even extra-H count past +2 too: where the +1
    form obeys the bound, the +3 ... +8 shifts (the +1 / +2 law plus DRIFT, extended by parity) keep it, including where
    the form clips (high EA, large N_C)."""
    for nc in (24, 30, 54, 96, 150, 400):
        for ip0, ea in ((6.5, 0.5), (5.5, 1.5), (6.0, 2.5), (5.0, 3.0), (4.5, 1.0)):
            assert ts.law_shift(nc, 1, EA, ip0, ea) >= 0.0 and ts.law_shift(nc, 1, IP0, ip0, ea) <= 0.0
            for dnh in (3, 5, 7):
                assert ts.law_shift(nc, dnh, EA, ip0, ea) >= 0.0, (nc, ip0, ea, dnh)
                assert ts.law_shift(nc, dnh, IP0, ip0, ea) <= 0.0, (nc, ip0, ea, dnh)
    assert ts.law_shift(30, 3, EA, 6.0, 2.5) == 0.0          # clipped: the +1 form's 0, not below the parent
