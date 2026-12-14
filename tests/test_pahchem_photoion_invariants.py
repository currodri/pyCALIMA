"""Photoionisation, photodetachment and photoelectrons (clean-up topic 3): invariants of the yields, the ladders, the
energy budgets and the photoelectron shares, on PAHdb v4.00's C24H12, C54H18 and C96H24 on the cold-limit ladder.

Ported from the topic's code-scan checks (results/pahchem/cleanup_2026-12/03-photoionisation/code, c01-c06). The
known exceptions are asserted as such (xfail, strict), so that a change shows.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pycalima.pahchem import photo
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Params

NAMES = ("C24H12 (18)", "C54H18 (37)", "C96H24 (108)")
#: the fields of the closure tests: Draine, Kurucz 40 kK to 100 eV, a power law to 10 keV
SHAPES = {"draine": ("draine",), "kurucz100": ("kurucz", 40000, 100.0), "powerlaw": ("powerlaw", 1.2, 1.0e4, 0.5)}
_CACHE = {}


def _v400():
    if "lib" not in _CACHE:
        import v400_records

        _CACHE["lib"] = P.library_v400(v400_records.records())
    return _CACHE["lib"]


def _ladders(params=Params()):
    """Every v4.00 molecule calibrated (``Params.threshold_calibration``) and on its cold-limit ladder."""
    key = ("ladders", params.threshold_calibration)
    if key not in _CACHE:
        _CACHE[key] = [P.extend_ladder(m) for m in P.calibrate_thresholds(_v400(), params)]
    return _CACHE[key]


def _mols(params=Params()):
    return [m for m in _ladders(params) if m.name in NAMES]


def _stub(p):
    return SimpleNamespace(p=p, _valence_sigma=lambda mol, z, shape: P.valence_sigma(mol, z, p, shape))


# -- yields --------------------------------------------------------------------------------------------------------
VARIANTS = {"default": Params(), "lepage": Params(yield_model="lepage"), "window": Params(coulomb_escape="window"),
            "y2": Params(coulomb_escape="y2"), "jochims_cation": Params(yield_cation="jochims"),
            "statistical": Params(detachment="statistical"), "jochims_detach": Params(detachment="jochims"),
            "unity_detach": Params(detachment="unity")}
E_FINE = np.round(np.arange(0.5, 40.0, 0.001), 6)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_yields_lie_in_zero_one(variant):
    p = VARIANTS[variant]
    for m in _mols():
        for z in m.charges:
            y = P._yield(m, z, p, energy_ev=E_FINE)
            assert y.min() >= 0.0 and y.max() <= 1.0, (m.name, z)


def _steps(y, lo, hi):
    """|Y(E + 1 meV) - Y(E)| on E_FINE within [lo, hi]."""
    k = (E_FINE[1:] >= lo) & (E_FINE[:-1] <= hi)
    return np.abs(np.diff(y))[k]


@pytest.mark.parametrize("variant", ["default", "window", "jochims_cation"])
def test_yields_are_continuous_at_the_wenzel_joins_and_the_lyman_limit(variant):
    """No step above 0.02 on a 1 meV grid within 50 meV of Wenzel+20's joins (IP2, 11.3, 12.9, 15 eV) or of 13.6 eV."""
    p = VARIANTS[variant]
    for m in _mols():
        for z in (0, 1, 2):
            y = P._yield(m, z, p, energy_ev=E_FINE)
            for e in (float(P.state_threshold(m, 1)), 11.3, 12.9, 15.0, 13.6):
                if z != 1 and e == float(P.state_threshold(m, 1)):
                    continue
                assert _steps(y, e - 0.05, e + 0.05).max(initial=0.0) <= 0.02, (m.name, z, e)


def test_lepage_jumps_at_threshold():
    """Le Page+01's law starts above zero at its threshold, 0.8 exp[-b (d - IP_cor)^4] (documented exception to
    continuity): 0.0059 in Montillaud+13's eV form (Population's since clean-up topic 3 C2), 0.101 as printed."""
    m = _mols()[1]
    t = float(P.state_threshold(m, 0))
    y = P._yield(m, 0, VARIANTS["lepage"], energy_ev=np.array([t - 1e-6, t]))
    assert y[0] == 0.0 and y[1] == pytest.approx(0.8 * np.exp(-0.00128 * (14.89 - 7.02) ** 4), rel=1e-12)
    assert float(photo.yield_lepage2001(t, t, form="lepage01")) > 0.1


CONTINUED = Params(yield_euv="continued")


@pytest.mark.parametrize("variant", ["default", "window", "lepage", "jochims_cation"])
def test_yields_are_continuous_at_twenty_ev(variant):
    """Each law continued above 20 eV (``yield_euv="continued"``, clean-up topic 3 C1, opt-in)."""
    for m in _mols():
        for z in m.charges:
            y = P._yield(m, z, replace(VARIANTS[variant], yield_euv="continued"), energy_ev=E_FINE)
            assert _steps(y, 19.95, 20.05).max(initial=0.0) <= 0.02, (m.name, z)


def test_default_yield_steps_to_unity_at_twenty_ev():
    """The default (``yield_euv="unity20"``) keeps the step at 20 eV (F1): held pending the Wenzel+20 cost question."""
    m = _mols()[1]
    y = P._yield(m, 2, Params(), energy_ev=E_FINE)
    assert Params().yield_euv == "unity20" and _steps(y, 19.95, 20.05).max() > 0.02


@pytest.mark.parametrize("variant", ["default", "lepage"])
def test_yields_have_no_step_above_the_threshold(variant):
    """From its threshold (the 1 meV step across it included) no state's yield steps by more than 0.02 to 40 eV under
    ``yield_euv="continued"``, the top state included; with ``yield_model="lepage"`` the states above 13.6 eV take
    Jochims+96 from their threshold (R2: the ramp jumped at it, C54 +3/+4/+5 0.199/0.636/1.0). The anion is checked from
    0.1 eV above its EA: its statistical detachment rises from 0 to 0.15 within 1 meV of the EA and by up to 0.023 per meV
    just above (C24H12-), under either ``yield_euv``."""
    p = replace(VARIANTS[variant], yield_euv="continued")
    for m in _mols():
        for z in m.charges:
            T = float(P.state_threshold(m, z)) + (0.1 if z == -1 else 0.0)
            y = P._yield(m, z, p, energy_ev=E_FINE)
            assert _steps(y, T, 40.0).max(initial=0.0) <= 0.02, (m.name, z)


def test_yield_is_zero_at_every_threshold():
    """Y(T) = 0 at the threshold of every state of the three molecules (the top state at ``top_threshold``)."""
    for p in (CONTINUED, replace(CONTINUED, coulomb_escape="window"), replace(CONTINUED, yield_cation="jochims")):
        for m in _mols():
            for z in m.charges:
                T = float(P.state_threshold(m, z))
                assert P._yield(m, z, p, energy_ev=np.array([T]))[0] == 0.0, (m.name, z)


def test_top_state_takes_jochims_at_its_threshold():
    for m in _mols():
        z = max(m.charges)
        np.testing.assert_array_equal(P._yield(m, z, CONTINUED), photo.yield_jochims1996(P.E_PH, P.top_threshold(m)))


def _yield_unity20(m, z, p):
    """The yield of before clean-up topic 3 C1, written out: the law below max(Y_UNITY_EV, T), unity above."""
    E = P.E_PH
    if z == max(m.charges):
        return P._coulomb_escape(m, z, p, E, (E >= max(P.Y_UNITY_EV, P.top_threshold(m))).astype(float))
    T = m.ionisation_ev[z]
    if z == 1 and p.yield_cation == "wenzel" and m.nc >= 32 and T < 11.3:
        y = photo.yield_wenzel2020(E, T, m.nc)
    else:
        y = photo.yield_jochims1996(E, T)
    y = np.where(E >= max(P.Y_UNITY_EV, T), 1.0, np.where(E < T, 0.0, y))
    return np.clip(P._coulomb_escape(m, z, p, E, y), 0.0, 1.0)


@pytest.mark.parametrize("escape", ["none", "window"])
def test_unity20_reproduces_the_old_yield_bitwise(escape):
    p = Params(yield_euv="unity20", coulomb_escape=escape)
    for m in _mols():
        for z in m.charges[1:]:
            np.testing.assert_array_equal(P._yield(m, z, p), _yield_unity20(m, z, p), err_msg=f"{m.name} {z}")


def test_continued_yields_leave_fields_cut_at_the_lyman_limit_bitwise():
    """k_ion in Draine and in Kurucz 40 kK cut at 13.6 eV is the same under both rules (no photon above 20 eV)."""
    for m in _mols():
        for z in m.charges:
            s = P.state_sigma(m, z, Params())
            yc, yu = P._yield(m, z, CONTINUED), P._yield(m, z, Params(yield_euv="unity20"))
            for shape in (("draine",), ("kurucz", 40000)):
                f1 = P._unit_field(shape)
                assert photo.ionisation_rate(f1, s, yc, P.E_PH) == photo.ionisation_rate(f1, s, yu, P.E_PH), (m.name, z)


def test_unknown_yield_euv_raises():
    with pytest.raises(ValueError, match="yield_euv"):
        P._yield(_mols()[0], 0, Params(yield_euv="unity"))


def test_shifted_yield_is_zero_below_the_shifted_threshold():
    m = _mols()[1]
    for z in (0, 1, 2, 3):
        for s in (0.3, -0.4):
            thr = float(P.state_threshold(m, z)) + s
            e = np.array([thr - 1e-9, thr - 1e-3, thr - 0.5])
            assert np.all(P._shifted_yield(m, z, Params(), s, energy_ev=e) == 0.0)


def test_anion_yield_is_zero_below_the_ea():
    for m in _mols():
        ea = m.ionisation_ev[-1]
        for name in ("default", "statistical", "jochims_detach", "unity_detach"):
            y = P._yield(m, -1, VARIANTS[name])
            assert np.all(y[P.E_PH < ea] == 0.0), (m.name, name)


# -- the valence energy budget ---------------------------------------------------------------------------------------
def _closure(m, z, p, shape):
    """(A_ion - deposits - photoelectrons - work) / A_ion of charge z: the ionising absorbed power on E_PH less the
    internal energies ``ionisation_deposits`` leaves, the photoelectron power of ``Population._pe_state`` and the
    ionisation work; None where nothing ionises."""
    f1 = P._unit_field(shape)
    F, tw = f1.flux_on(P.E_PH), P._trapezoid_weights(P.E_PH)
    y = P._yield(m, z, p)
    a_ion = float(np.sum(P.valence_sigma(m, z, p, shape) * y * F * tw * P.E_PH))
    if a_ion <= 0.0:
        return None
    G, _ = P.Population._pe_state(_stub(p), m, z, shape)
    rows = P.ionisation_deposits(m, z, p, shape)
    dep = sum(k * float(np.dot(w, e)) for dz, k, e, w in rows)
    work = sum(k * (P.state_threshold(m, z) if dz == 1 else P.double_threshold(m, z)) for dz, k, *_ in rows)
    return (a_ion - dep - G - work) / a_ion


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("knockout", [False, True])
def test_valence_energy_budget_closes(shape, knockout):
    p = Params(double_ionisation="knockout" if knockout else "none")
    for m in _mols():
        for z in m.charges[:-1]:
            r = _closure(m, z, p, SHAPES[shape])
            assert r is None or abs(r) <= 1e-12, (m.name, z, r)


@pytest.mark.parametrize("partition", [0.46, 0.5, 0.55, "hrodmarsson25"])
def test_valence_energy_budget_closes_at_every_partition(partition):
    """``Params.photoelectron_partition`` reaches the deposits and the photoelectrons alike (clean-up topic 3, A3; before,
    ``photoelectric_heating``'s argument reached the electrons only, 1.3-2.7 % off at 0.5)."""
    p = Params(photoelectron_partition=partition, double_ionisation="knockout")
    for m in _mols():
        for z in m.charges[:-1]:
            r = _closure(m, z, p, SHAPES["kurucz100"])
            assert r is None or abs(r) <= 1e-12, (m.name, z, r)


# -- C 1s --------------------------------------------------------------------------------------------------------------
def test_kshell_branching_sums_to_one_and_the_valence_split_holds():
    """The branching sums to 1, the valence cross section stays >= 0, and the charge chain's valence rate k_up - over -
    k2 equals ``ionisation_deposits``' rate (no double counting of the C 1s part)."""
    shape = SHAPES["powerlaw"]
    f1 = P._unit_field(shape)
    for p in (Params(), Params(double_ionisation="knockout")):
        for m in _mols():
            for z in m.charges[:-1]:
                prob, _, _ = P.kshell_branching(m, z, p, P.K_GRID)
                assert np.allclose(prob.sum(axis=0), 1.0, rtol=0, atol=1e-12) and np.all(prob >= 0.0)
                sig, sv = P.state_sigma(m, z, p), P.valence_sigma(m, z, p, shape)
                assert np.all(sv >= 0.0)
                y = P._yield(m, z, p)
                over = photo.ionisation_rate(f1, P.sigma_kshell(m.nc, p, P.E_PH) * p.sigma_scale, y, P.E_PH)
                k2 = (photo.ionisation_rate(f1, sv, y * photo.double_fraction(P.E_PH, P.double_threshold(m, z)), P.E_PH)
                      if p.double_ionisation == "knockout" and z >= 0 else 0.0)
                single = photo.ionisation_rate(f1, sig, y, P.E_PH) - over - k2
                rows = P.ionisation_deposits(m, z, p, shape)
                k1 = sum(k for dz, k, *_ in rows if dz == 1)
                assert abs(single - k1) <= 1e-12 * k1, (m.name, z)
                k2d = sum(k for dz, k, *_ in rows if dz == 2)
                assert abs(k2 - k2d) <= 1e-12 * max(k2, 1e-300), (m.name, z)


def _k_closure(m, z, p, f1):
    """(absorbed - electrons' power - product heat - ionisation work - fluorescence photons) / absorbed of the C 1s
    absorptions of charge z (``kshell_rates``): the fluorescence photon takes the rest of its branch (free E_K - IP(z) - X,
    window E - IP(z) - X, stay E: its dz = 0 is not followed); work IP(z) ... IP(z+dz-1)."""
    E = P.K_GRID
    rate = P.sigma_kshell(m.nc, p, E) * p.sigma_scale * f1.flux_on(E) * P._trapezoid_weights(E)
    k, k_node, _, power, _ = P.kshell_rates(m, z, p, f1)
    absorbed = float(np.sum(rate * E))
    ips = [P._ladder_ip(m, z + i) for i in range(len(k) + 1)]
    heat = float(np.sum(k_node * (P.K_AUGER_EXCITATION_EV + P.HEAT_NODES_EV[None, :])))
    work = float(sum(k[j] * sum(ips[:j + 1]) for j in range(len(k))))
    pe, free, e_k, _ = P._photoelectron(m, z, p, E)
    X, w = P.K_AUGER_EXCITATION_EV, P.K_FLUORESCENCE
    fluo = float(np.sum(rate * w * (free * (e_k - ips[0] - X) + np.where(free, 0.0, pe) * (E - ips[0] - X) + (1 - pe) * E)))
    return (absorbed - power - heat - work - fluo) / absorbed


def _k_direct_power(m, z, p, f1):
    """The C 1s electrons' power [eV s^-1] summed directly over the escaping electrons' energies, no collisions: free
    photoelectrons E - E_K, then each branch's Auger electrons (D-1) at e_a1 (one) or e_a2 (two sharing it)."""
    E = P.K_GRID
    rate = P.sigma_kshell(m.nc, p, E) * p.sigma_scale * f1.flux_on(E) * P._trapezoid_weights(E)
    pe, free, e_k, _ = P._photoelectron(m, z, p, E)
    ip = [P._ladder_ip(m, z + i) for i in range(3)]
    X, w, f = P.K_AUGER_EXCITATION_EV, P.K_FLUORESCENCE, P.K_DOUBLE_AUGER
    e_a1 = e_k - ip[0] - ip[1] - X
    branches = [(rate * free, e_a1, e_a1 - ip[2]), (rate * np.where(free, 0.0, pe), e_a1 - (e_k - E), e_a1 - (e_k - E) - ip[2]),
                (rate * (1.0 - pe), E - ip[0] - X, E - ip[0] - ip[1] - X)]
    power = float(np.sum(rate * free * (E - e_k)))
    return power + sum(float(np.sum(r * (1 - w) * ((1 - f) * a1 + f * a2))) for r, a1, a2 in branches)


@pytest.mark.parametrize("escape", ["none", "window", "y2"])
def test_kshell_branches_close_the_energy_budget(escape, monkeypatch):
    """Each C 1s branch takes its own Auger energy (clean-up topic 3, D-1): without the outgoing electrons' collisions the
    electrons' power of ``kshell_rates`` is the sum of their escape energies to 1e-12 (the independent check of the branch
    budgets). With the collisions the power is computed by subtraction (R1), so the budget closes to round-off; before R1
    each collisional charge was priced at IP(z+2), a residual up to 5.7e-3 (C24 +4) and 4.9e-3 at C54 -1."""
    f1 = P._unit_field(SHAPES["powerlaw"])
    p = Params(coulomb_escape=escape)
    orig = P.escape_table

    def no_collisions(mol, z, params):
        t = np.zeros_like(orig(mol, z, params))
        t[:, 0, 0] = 1.0
        return t
    for m in _mols()[:2]:
        assert max(abs(_k_closure(m, z, p, f1)) for z in m.charges) <= 1e-12, m.name
        monkeypatch.setattr(P, "escape_table", no_collisions)
        for z in m.charges:
            direct = _k_direct_power(m, z, p, f1)
            assert abs(P.kshell_rates(m, z, p, f1)[3] - direct) <= 1e-12 * direct, (m.name, z)
            assert abs(_k_closure(m, z, p, f1)) <= 1e-12, (m.name, z)
        monkeypatch.setattr(P, "escape_table", orig)


# -- ladders -----------------------------------------------------------------------------------------------------------
def _auger_energy_2(m, z):
    """The double-Auger pair's energy after a free C 1s photoelectron: E_K(z) - IP(z) - IP(z+1) - IP(z+2) - excitation."""
    e_k = P.K_IONISATION_EV + P._ladder_ip(m, z) - float(m.ionisation_ev[0])
    return e_k - sum(P._ladder_ip(m, z + i) for i in range(3)) - P.K_AUGER_EXCITATION_EV


def test_every_v400_ladder_rises_and_its_anion_and_auger_thresholds_are_consistent():
    for m in _ladders():
        th = [float(P.state_threshold(m, z)) for z in m.charges]
        assert all(b > a for a, b in zip(th, th[1:])), m.name
        if -1 in m.ionisation_ev:
            assert P.anion_valence_threshold(m) >= m.ionisation_ev[-1], m.name
        assert all(_auger_energy_2(m, z) > 0.0 for z in m.charges if z >= 0), m.name


# -- photoelectrons ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("partition", [photo.PHOTOELECTRON_PARTITION, 0.55, "hrodmarsson25"])
@pytest.mark.parametrize("reference", [None, 6.5])
def test_photoelectron_share_is_bounded_and_continuous(reference, partition):
    E = np.round(np.arange(5.0, 60.0, 0.001), 6)
    for thr in (6.5, 9.0, 12.0, 18.0, 25.0):
        ke, ei = photo.photoelectron_energy(E, thr, partition, reference_ev=reference)
        excess = np.clip(E - thr, 0.0, None)
        assert np.all(ke <= excess + 1e-12) and np.all(ei >= -1e-12) and np.allclose(ke + ei, excess, atol=1e-12)
        ref = thr if reference is None else reference
        for e in (13.6, 21.9):                       # the joins, where the neutral sees them
            k = np.abs(E - (e + thr - ref)) <= 0.01
            assert np.abs(np.diff(ke[k])).max(initial=0.0) <= 0.01, (thr, e)


def test_statistical_detachment_energy_is_continuous_at_the_lyman_limit():
    """D-2: above 13.6 eV the yield of 13.6 eV keeps its molecule's internal energy, so <E_k> is continuous there."""
    for m in _mols():
        e = np.array([13.6 - 1e-6, 13.6, 13.6 + 1e-6])
        ek = P.statistical_detachment(m, Params(detachment="statistical"), energy_ev=e)[1]
        assert abs(ek[2] - ek[1]) <= 0.01 * max(ek[1], 1e-3), m.name


def test_statistical_detachment_energy_per_event_stays_below_the_excess():
    for m in _mols():
        for valence in (False, True):
            p = Params(detachment="valence" if valence else "statistical")
            ea = m.ionisation_ev[-1]
            y, ek = P.statistical_detachment(m, p, energy_ev=P.E_PH, valence=valence)
            on = P.E_PH > ea
            assert np.all(ek[on] <= P.E_PH[on] - ea + 1e-12), m.name


def test_v400_library_holds_no_fitted_threshold():
    """No v4.00 molecule needs a threshold from a step between levels (clean-up topic 3, A2): every one is DFT, also with
    ``min_nc=0, include_superh=True``."""
    import v400_records

    assert len(_v400()) == 1417 and all(m.ip_source == "dft" for m in _v400())
    wide = P.library_v400(v400_records.records(), min_nc=0, include_superh=True)
    assert len(wide) == 1493 and all(m.ip_source == "dft" for m in wide)


def test_photoelectron_power_default_is_photoelectron_energy():
    """``photo.photoelectron_power`` without ``electron_energy_ev`` takes ``photoelectron_energy``'s electrons (nodes above
    13.6 eV, the hole held above 21.9 eV; clean-up topic 3, A5): it closes with the hole energy it leaves."""
    shape = SHAPES["powerlaw"]
    f1 = P._unit_field(shape)
    sigma, ip = photo.sigma_uv(54, 0, P.E_PH, "li_draine"), 6.5
    y = photo.yield_jochims1996(P.E_PH, ip)
    ke, ei = photo.photoelectron_energy(P.E_PH, ip)
    g = photo.photoelectron_power(f1, sigma, y, P.E_PH, ip)
    assert g == photo.photoelectron_power(f1, sigma, y, P.E_PH, ip, electron_energy_ev=ke)
    excess = f1.photon_rate(sigma * y * np.clip(P.E_PH - ip, 0.0, None), P.E_PH)
    assert g + f1.photon_rate(sigma * y * ei, P.E_PH) == pytest.approx(excess, rel=1e-12)


def test_deposit_spectrum_needs_the_electron_energy_when_ionisations_heat():
    with pytest.raises(ValueError, match="electron_ev"):
        P.deposit_spectrum(P._unit_field(("draine",)), np.ones(P.E_PH.size) * 1e-16, np.zeros(P.E_PH.size), 6.5, True, None)


def test_hrodmarsson25_share_follows_the_excess_table_and_joins_the_nodes():
    """Opt-in partition "hrodmarsson25" (clean-up topic 3, E1): below 13.6 eV the share is ``photo.PARTITION_EXCESS`` at
    the excess; just above, the nodes scaled to join it, for any neutral IP."""
    x, s = np.array(photo.PARTITION_EXCESS).T
    assert np.all(s <= 1.0) and np.all(np.diff(s) < 0.0)            # falls with excess in every molecule
    ip = 6.9
    ke = photo.photoelectron_energy(ip + x, ip, "hrodmarsson25")[0]
    assert np.allclose(ke / x, s, rtol=0, atol=1e-12)
    for ref in (6.0, 7.0, 8.0):
        e = np.array([13.6 - 1e-9, 13.6 + 1e-9])
        ke = photo.photoelectron_energy(e, ref, "hrodmarsson25", reference_ev=ref)[0]
        assert abs(ke[1] - ke[0]) < 1e-6
    with pytest.raises(ValueError, match="hrodmarsson25"):
        photo.photoelectron_energy(np.array([10.0]), 7.0, "nope")


# -- the threshold calibration (clean-up topic 3, B1; decision D1) ----------------------------------------------------
def _old_ladder(m0):
    """The calibrated cold-limit thresholds as before clean-up topic 3, written out: shifts {0.37, 0.60, 0.64, 0.64}, the
    last calibrated step repeated (within LADDER_STEP_TOL of the old fit, else the old fit)."""
    from pycalima.pahchem import impact

    th = {z: v + {-1: 0.37, 0: 0.6, 1: 0.64, 2: 0.64}.get(z, 0.0) for z, v in m0.ionisation_ev.items()}
    top, z_top = max(m0.charges), impact.coulomb_limit(m0.nc)
    if z_top <= top:
        return th
    a, b = P.LADDER_STEP_FIT_V1
    fit = a + b / np.sqrt(m0.nc)
    own = th[top - 1] - th[top - 2] if top >= 2 else None
    step = fit if own is None or abs(own / fit - 1.0) > P.LADDER_STEP_TOL else own
    if top == 1:
        th[1] = th[0] + step
    for z in range(max(top, 2), z_top):
        th[z] = th[z - 1] + step
    return th


def test_measured_v1_reproduces_the_old_thresholds_bitwise():
    old = _ladders(Params(threshold_calibration="measured_v1"))
    for m0, m in zip(_v400(), old):
        assert m.ionisation_ev == _old_ladder(m0), m.name
        assert m.ladder_rule == "measured_v1"


def test_extension_repeats_the_dft_step_for_both_kinds_of_molecule():
    """G-IP item 6: above the highest computed charge every DFT step of the ladder is ``extension_step``, the molecule's
    own DFT step or the fit, whether it has a computed dication or not; each extended threshold carries the calibration of
    min(z, 2)."""
    kinds = {True: 0, False: 0}
    for m in _ladders():
        c = m.stand_in_from
        if c is None:
            continue
        step = P.extension_step(m)
        dft = {z: m.ionisation_ev[z] - m.threshold_offsets[z] for z in m.ionisation_ev}
        assert all(abs(dft[z] - dft[z - 1] - step) <= 1e-12 for z in range(c, max(m.charges))), m.name
        assert all(m.threshold_offsets[z] == P.CALIBRATED_SHIFTS[min(z, 2)] for z in range(c, max(m.charges)))
        kinds[c >= 2] += 1
        if c < 2:                                       # no computed dication: the fit
            assert step == pytest.approx(P.LADDER_STEP_FIT[0] + P.LADDER_STEP_FIT[1] / np.sqrt(m.nc), rel=1e-15)
    assert kinds[True] > 500 and kinds[False] > 500


def test_ladder_step_fit_is_the_dft_even_step_fit():
    """LADDER_STEP_FIT: the unweighted fit a + b / sqrt(N_C) of the DFT +1 -> +2 steps of the even-N_H0 v4.00 molecules
    with a dication (683)."""
    rows = np.array([(m.nc, m.ionisation_ev[1] - m.ionisation_ev[0]) for m in _v400() if 1 in m.ionisation_ev and m.nh % 2 == 0])
    assert len(rows) == 683
    b, a = np.polyfit(rows[:, 0] ** -0.5, rows[:, 1], 1)
    assert a == pytest.approx(P.LADDER_STEP_FIT[0], abs=1e-3) and b == pytest.approx(P.LADDER_STEP_FIT[1], abs=1e-3)


def test_calibrated_ladder_meets_the_measured_appearance_energies():
    """G-IP items 2-3 on the default calibration: coronene's IP2 within 0.1 eV of its AE2+ (10.95 eV, Zhen+16), ovalene's
    (UID 4) IP2 and IP3 against Wenzel+20's AE2+ 10.0 and AE3+ 13.9 eV."""
    by = {m.name: m for m in _ladders()}
    cor, ova = by["C24H12 (18)"], by["C32H14 (4)"]
    assert -0.1 <= cor.ionisation_ev[1] - 10.95 <= 0.1
    assert -0.1 <= ova.ionisation_ev[1] - 10.0 <= 0.1
    assert -0.4 <= ova.ionisation_ev[2] - 13.9 <= 0.1


def test_anion_valence_threshold_takes_the_dft_step():
    """IP(0) - step_DFT: unmoved by the IP2 calibration (``Molecule.ladder_rule`` "dft")."""
    for m in _mols():
        dft_step = P.ladder_step(m, (m.ionisation_ev[1] - m.threshold_offsets[1]) - (m.ionisation_ev[0] - m.threshold_offsets[0]))
        assert P.anion_valence_threshold(m) == max(m.ionisation_ev[0] - dft_step, m.ionisation_ev[-1])


def test_returned_anion_yield_is_a_copy_and_at_most_one():
    """A4: ``_yield`` of the anion returns a copy of the cached array, and no yield exceeds 1, not even by round-off."""
    for m in _mols():
        y = P._yield(m, -1, Params())
        y[:] = -1.0
        y2 = P._yield(m, -1, Params())
        assert y2.min() >= 0.0 and y2.max() == 1.0


# -- the Le Page form (clean-up topic 3, C2) --------------------------------------------------------------------------
def test_lepage_takes_the_same_form_in_both_models():
    """``yield_model="lepage"``: BaselineModel and Population give the same Y on the baseline's grid (to 13.6 eV) for
    the same threshold, Montillaud+13's eV form."""
    from pycalima.pahchem.baseline import E_PH as E_B, BaselineModel, Environment

    m = _mols()[0]
    p = Params(yield_model="lepage")
    bm = BaselineModel("C24", m.species[0], p)
    ip = bm.ionisation_energy(0, m.nh)
    cell = P.shift_thresholds([m], {0: ip - m.ionisation_ev[0]})[0]
    field = Environment("pdr", 1e3, 1e4, 1.0, 500.0, 40000).field()
    y_b, _ = bm._absorption(field, photo.sigma_uv(m.nc, 0, E_B, p.uv_cross_section), 0, m.nh)
    np.testing.assert_array_equal(P._yield(cell, 0, p, energy_ev=E_B), y_b)
    np.testing.assert_array_equal(y_b, photo.yield_lepage2001(E_B, ip, form="montillaud13"))


def test_lepage_meets_verstraete_coronene_yields():
    """Coronene as the law's own reference (c = 1: threshold = IP_cor = 7.02 eV): 0.625 and 0.78 at 11 and 13.6 eV
    (Verstraete+90 as Jochims+96 quote them), within 0.05 (0.597, 0.797). With IP 7.29 and IP_cor 7.02, 0.571 at 11 eV."""
    m = _mols()[0]
    cell = P.shift_thresholds([m], {0: 7.02 - m.ionisation_ev[0]})[0]
    y = P._yield(cell, 0, Params(yield_model="lepage"), energy_ev=np.array([11.0, 13.6]))
    np.testing.assert_allclose(y, [0.625, 0.78], atol=0.05)


# -- double ionisation (clean-up topic 3, F-1) ------------------------------------------------------------------------
def test_double_fraction_against_the_measured_shares():
    """``photo.double_fraction`` against ``DOUBLE_SHARE_POINTS``: at or above Hartman+13's coronene lower limits (within
    their 0.01 reading error) and 1.0-1.7x Baral+16's C60+ shares at x >= 30 eV. The fit to Baral alone, (0.255, 37 eV),
    falls more than 0.02 below the coronene limits at x = 10-30 eV: the conflict that kept (0.25, 22 eV) (decision D5)."""
    pts = photo.DOUBLE_SHARE_POINTS
    cor = [(x, v) for s, x, v, _ in pts if s.startswith("hartman13 coronene")]
    bar = [(x, v) for s, x, v, _ in pts if s.startswith("baral16") and x >= 30.0]
    assert len(cor) == 6 and len(bar) == 6
    for x, v in cor:
        assert float(photo.double_fraction(x, 0.0)) >= v - 0.01, x
        if 10.0 <= x <= 30.0:
            assert float(photo.double_fraction(x, 0.0, 0.255, 37.0)) < v - 0.02, x
    for x, v in bar:
        assert 1.0 <= float(photo.double_fraction(x, 0.0)) / v <= 1.7, x
