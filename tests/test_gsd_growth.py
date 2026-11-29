"""The GSD growth law (decided 2026-11-28): the materials' growth data, the laws of ``gsd.exchange`` and their options,
the multi-element exchange with per-stage carriers, and its wiring in ``gsd.cell``. Invariants first: conservation of
every element and ion stage, detailed balance at saturation, the classic law against RAMSES's form, the sublimation
gate's tolerance, and the options' monotonicity."""
from __future__ import annotations

import math

import numpy as np
import pytest

pytestmark = pytest.mark.gsd_quick

AMU = 1.66053906660e-24
M_C = 12.011 * AMU
YR = 3.15576e7


# ---------------------------------------------------------------------------------------------------------------------
# materials: growth data
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("element, values", [
    # the literature check's evaluation of Esmerian+26 Table 2 at 10, 100, 1e3, 1e4 K (lit/REPORT.md, L2)
    ("C", (0.39, 0.25, 0.30, 0.84)),
    ("Si", (0.61, 0.67, 0.82, 0.93)),
    ("Fe", (0.61, 0.80, 0.96, 0.96)),
    ("Al", (0.65, 0.72, 0.88, 0.99)),
])
def test_esmerian26_sticking_reproduces_the_evaluated_table(element, values):
    from pycalima.gsd.materials import esmerian26_sticking

    got = esmerian26_sticking(element, np.array([10.0, 100.0, 1e3, 1e4]))
    np.testing.assert_allclose(got, values, atol=0.006)


def test_esmerian26_sticking_is_bounded_held_at_its_ends_and_mg_takes_si():
    from pycalima.gsd.materials import ESMERIAN26, esmerian26_sticking

    T = np.geomspace(1.0, 1e6, 400)
    for e in (*ESMERIAN26, "Mg"):
        s = esmerian26_sticking(e, T)
        assert np.all((s >= 0.0) & (s <= 1.0))
        assert esmerian26_sticking(e, 1.0) == esmerian26_sticking(e, 3.0)
        assert esmerian26_sticking(e, 1e6) == esmerian26_sticking(e, 1e4)
    np.testing.assert_array_equal(esmerian26_sticking("Mg", T), esmerian26_sticking("Si", T))
    with pytest.raises(KeyError):
        esmerian26_sticking("N", 100.0)


def test_growth_data_of_every_material():
    """Every record has a formula of known elements, a ramp T_lo < T_hi and a vapour dataset that exists; the carbon
    formula's atoms per gram equal the carbon grids' per_gram bit for bit, and silicate is RAMSES's O4MgSiFe."""
    from pycalima.gsd.materials import ELEMENT_AMU, MATERIALS, esmerian26_sticking

    for name, mat in MATERIALS.items():
        g = mat.growth
        assert g is not None and g.T_lo < g.T_hi
        assert set(g.elements) <= set(ELEMENT_AMU)
        for e in g.elements:
            esmerian26_sticking(e, 100.0)
        model = mat.sublimation_model(g.vapour)
        assert model.density_gcm3 == mat.rho and model.theta > 0.0
    assert MATERIALS["themis_ac"].growth.atoms_per_gram()["C"] == 1.0 / M_C
    sil = MATERIALS["silicate"].growth
    assert sil.nu == {"O": 4, "Mg": 1, "Si": 1, "Fe": 1}
    assert sil.unit_mass_amu == pytest.approx(4 * 15.9994 + 24.305 + 28.0855 + 55.845, rel=1e-15)
    apg = sil.atoms_per_gram()
    assert apg["O"] == pytest.approx(4 * apg["Si"], rel=1e-15)
