"""C 1s (K-shell) absorption (``Params.kshell``): the cross-section split and the per-absorption branching."""

import numpy as np
import pytest

from pycalima.models.dust_charge import wdb06_atomic
from pycalima.pahchem import photo, uvlib
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Params


def _library_or_skip():
    if not uvlib.default_path().exists():
        pytest.skip("external_data/pahchem/pah_uv_library.npz is not bundled")


def test_kshell_cross_section_is_the_c1s_part_of_the_library():
    """The library less its C 1s part stays >= 0 (the valence remainder); above the measured edge's blend the part is the
    atomic C 1s, ~96 % of the whole above 500 eV."""
    _library_or_skip()
    E = np.geomspace(270.0, 1e4, 3000)
    for nc, z in ((24, 0), (54, 1), (216, 2)):
        total = photo.sigma_uv(nc, z, E, "octopus_library")
        k = uvlib.sigma_k_shell(nc, E)
        assert np.all(total - k >= -1e-12 * total.max())
        far = E > uvlib.K_BLEND_END_EV
        assert np.allclose(k[far], nc * wdb06_atomic.photoionisation_cross_section("C", "1s", E[far]))
        assert np.all((k / total)[E > 500.0] > 0.95)


_CACHE = {}


def _mol():
    """C54H18 (PAHdb v4.00) on the cold-limit ladder."""
    if "mol" in _CACHE:
        return _CACHE["mol"]
    import v400_records

    recs = v400_records.records()
    _CACHE["mol"] = P.extend_ladder(next(m for m in P.library_v400(recs) if m.name == "C54H18 (37)"))
    return _CACHE["mol"]


@pytest.mark.parametrize("escape", ["none", "window", "y2"])
def test_kshell_branching_sums_to_one_and_follows_the_edge(escape):
    mol = _mol()
    p = Params(coulomb_escape=escape)
    E = np.linspace(282.0, 600.0, 2000)
    for z in (0, 3, 8):
        prob, e_k, depth = P.kshell_branching(mol, z, p, E)
        assert np.allclose(prob.sum(axis=0), 1.0) and np.all(prob >= 0.0)
        w, f = P.K_FLUORESCENCE, P.K_DOUBLE_AUGER
        above = E >= e_k
        assert np.allclose(prob[2][above], (1 - w) * (1 - f)) and np.allclose(prob[3][above], (1 - w) * f)
        resonance = E < e_k - depth                # 1s -> pi*: the electron stays, one Auger electron leaves
        assert np.allclose(prob[1][resonance], (1 - w) * (1 - f))
        assert e_k == pytest.approx(P.K_IONISATION_EV + P._ladder_ip(mol, z) - mol.ionisation_ev[0])
        window = ~above & ~resonance
        if escape == "none":
            assert np.allclose(prob[2][window], (1 - w) * (1 - f))
        elif escape == "y2":
            assert np.allclose(prob[1][window], (1 - w) * (1 - f))


def test_xray_only_field_is_scaled_by_its_energy_flux():
    """No flux at 6-13.6 eV: Habing G0 is 0, and the field takes its scale from its whole energy flux in Habing units."""
    from pycalima.pahchem import fields

    f = fields.powerlaw(1.0, 250.0, e_min=300.0, e_max=1e4)
    assert f.g0() == 0.0 and f.intensity() == pytest.approx(250.0)
    total = np.trapezoid(f.energy_ev * f.photon_flux, f.energy_ev) * fields.EV_ERG
    assert total == pytest.approx(250.0 * fields.HABING_FLUX)
    uv = fields.powerlaw(1.0, 250.0)                       # with the far UV: the Habing band sets it, as before
    assert uv.g0() == pytest.approx(250.0) and uv.intensity() == uv.g0()


def test_deposit_response_conserves_energy_and_strips_more_with_the_charge():
    """One deposit's IR plus its single-event sinks and floor is the deposit, the floor counted directly from the
    cascades' terminal bins and at most FLOOR_MAX of it (topic 8 review M4: the budget's floor is the residual, so the
    closure alone checks nothing; clean-up topic 8, B2: before, the IR alone was the deposit, to 2e-3); the loss per
    capture (H, H2, C2H2, protons) grows with the energy it deposits (IP rises with Z). Under the default products and
    "cold"."""
    from pycalima.pahchem import dos
    from test_pahchem_emission_invariants import FLOOR_MAX, deposit_floor_counted

    mol = _mol()
    for p in (Params(), Params(loss_products="cold")):
        probs = []
        for z in (1, 5, 9):
            responses = []
            for which in P.RESPONSE_SETS:                     # a capture; the Auger excitation plus each heat node
                inp = P._response_inputs(mol, z, 100.0, 45.0 * dos.CM_PER_EV, p, which)
                r = P.deposit_response(*inp)
                seq = inp[10] if len(inp) > 10 else None
                floors = np.array([deposit_floor_counted(inp, m, seq) for m in range(len(inp[0]))]).T
                responses += list(zip(inp[6], r, r.budget, floors))
            rec = responses[0][1]
            for e, members, books, floor in responses:
                for (em, *prob), b, f in zip(members, books, floor):
                    ir = em.sum() + sum(float(np.sum(v)) for v in b["products"].values())
                    e_cm = e * dos.CM_PER_EV
                    assert ir + b["rf"] + b["bound"] + b["dropped"] + f == pytest.approx(e_cm, rel=1e-9)
                    assert -1e-12 * e_cm <= b["floor"] <= FLOOR_MAX * e_cm
                    assert all(0.0 <= x <= 1.0 for x in prob) and sum(prob) <= 1.0 + 1e-9
            probs.append(sum(rec[0][1:]))                      # every loss: H, H2, C2H2, protons (the highest charges)
        assert probs[0] < probs[1] < probs[2]


def test_round_off_guard_clips_ulps_and_raises_on_real_excursions():
    """The probability and rate clips take off round-off only (1-2 ulp measured), never a real excursion."""
    assert P._round_off(1.0 + 4.4e-16, 0.0, 1.0, "p") == 1.0
    assert P._round_off(-2e-16, 0.0, 1.0, "p") == 0.0
    with pytest.raises(ValueError):
        P._round_off(1.0 + 1e-9, 0.0, 1.0, "p")
    with pytest.raises(ValueError):
        P._round_off(np.nan, 0.0, 1.0, "p")                                    # NaN fails every comparison: caught too
    with pytest.raises(ValueError):
        photo.yield_coulomb_window(np.array([15.0]), 10.0, 5.0, u_c=-1.0)      # outside the domain of p(u)


@pytest.mark.parametrize("escape", ["none", "window", "y2"])
def test_kshell_window_matches_population(escape):
    """E1 (clean-up topic 7): a collision's C 1s vacancy at W takes the photoabsorption's charge step at W: dz = +1 where
    the 1s electron stays (the 1s -> pi* resonances, one Auger electron) and +2 where it leaves, in the shares of
    ``kshell_branching`` (``_photoelectron``'s pe), on z = 0, +1 and +3 of C54H18 with every escape rule; below the
    edge's window dz = +1 only (284-291 eV for the neutral), and the collisions are conserved."""
    from pycalima.pahchem import impact as im

    mol, p = _mol(), Params(coulomb_escape=escape)
    w = np.linspace(284.3, 300.0, 158)
    tw = im._trapezoid_weights(w)
    for z in (0, 1, 3):
        coll = im.Collisions(w, np.full_like(w, 1e-18), np.zeros_like(w), np.zeros_like(w))
        dep = im.deposition(coll, P._ladder_ip(mol, z), lambda e: np.ones_like(e), e_max=50.0,
                            k_escape=P.kshell_escape(mol, z, p))
        pe, _, e_k, depth = P._photoelectron(mol, z, p, w)
        assert dep.total(1) == pytest.approx(float((1e-18 * tw * (1 - pe)).sum()), rel=1e-12)
        assert dep.total(2) == pytest.approx(float((1e-18 * tw * pe).sum()), rel=1e-12)
        assert np.all(pe[w < e_k - depth] == 0.0) and np.all(pe[w >= e_k] == 1.0)
        assert dep.total() == pytest.approx(float((1e-18 * tw).sum()), rel=1e-12)
    plain = im.deposition(coll, P._ladder_ip(mol, 0), lambda e: np.ones_like(e), e_max=50.0)
    assert plain.total(1) == 0.0                                  # None: every K vacancy dz = +2, as before


def test_kshell_electrons_collide_on_the_charge_they_leave(monkeypatch):
    """E2 (clean-up topic 7): ``kshell_rates`` takes the escape tables of z + 1 (the photoelectron, the stay branch's Auger
    electron) and z + 2 (the other Auger electrons), at most the top; before, z + 2's for every one."""
    from pycalima.pahchem import fields

    mol, p = _mol(), Params()
    asked = []
    real = P.escape_table
    monkeypatch.setattr(P, "escape_table", lambda m, z, params: (asked.append(z), real(m, z, params))[1])
    field1 = fields.powerlaw(1.0, 1.0, e_min=300.0, e_max=1e4)
    top = max(mol.charges)
    for z in (0, top - 1):
        asked.clear()
        P.kshell_rates(mol, z, p, field1)
        assert sorted(set(asked)) == sorted({min(z + 1, top), min(z + 2, top)})
    # which electron takes which table (review finding 5): marked tables, "A" no collision, "B" one charge more at
    # E* = 0 for every electron on the grid. Above the edge (every vacancy free, the photoelectrons above the grid's
    # first node) B on z + 1 adds one charge per event (the photoelectron), whatever the Augers do on A; below the
    # ionisation edge (every vacancy stays) B on z + 2 adds none, since the stay branch's Auger electrons leave z + 1
    shape = real(mol, 1, p).shape
    A, B = np.zeros(shape), np.zeros(shape)
    A[:, 0, 0] = B[:, 1, 0] = 1.0

    def dq(field, t1, t2, z=0):
        monkeypatch.setattr(P, "escape_table", lambda m, zz, params: t1 if zz == z + 1 else t2)
        k = P.kshell_rates(mol, z, p, field)[0]
        return float((np.arange(1, k.size + 1) * k).sum()), float(k.sum())

    _, _, e_k, depth = P._photoelectron(mol, 0, p, np.array([300.0]))
    above = fields.powerlaw(1.0, 1.0, e_min=e_k + 20.0, e_max=1e4)
    (q0, k0), (q1, _) = dq(above, A, A), dq(above, B, A)
    assert q1 - q0 == pytest.approx(k0, rel=1e-9) and k0 > 0.0
    w = np.linspace(282.2, e_k - depth - 0.05, 50)
    assert np.all(P._photoelectron(mol, 0, p, w)[0] == 0.0)
    below = fields.powerlaw(1.0, 1.0, e_min=282.2, e_max=e_k - depth - 0.05)
    (q0, k0), (q2, _), (q3, _) = dq(below, A, A), dq(below, A, B), dq(below, B, A)
    assert k0 > 0.0 and q2 == pytest.approx(q0, rel=1e-12) and q3 > q0 * (1.0 + 1e-3)
