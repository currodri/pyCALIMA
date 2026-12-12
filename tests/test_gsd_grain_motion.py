"""Grain relative velocities (``gsd.grain_motion``): the pair matrices, the
solver's scalar function they must agree with (``solvers.grain_dynamics``),
and the skewed-Maxwellian collision speeds of Guillet et al. (2020).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pycalima.gsd import grain_motion as vel
from pycalima.solvers.grain_dynamics import SIGMA_NEUTRAL, grain_relative_velocity

pytestmark = pytest.mark.gsd_quick

KB, MH = 1.380649e-16, 1.6735575e-24


def test_brownian_velocity_is_the_maxwellian_mean_relative_speed():
    """<|v1 - v2|> = (8 k T / pi m_red)^1/2, for the solver and the matrices."""
    T, m = 50.0, np.array([1e-17, 4e-15])
    expect = math.sqrt(8 * KB * T / (math.pi * m[0] * m[1] / m.sum()))
    assert vel.brownian_dv(T, m)[0, 1] == pytest.approx(expect, rel=1e-12)
    v = grain_relative_velocity("Ormel2007", T, 1e-20, 1e4, 0.0, 2.3, 0.0,
                                1e-6, 3.0, m[0], 1e-5, 3.0, m[1])
    assert v == pytest.approx(expect, rel=1e-6)


@pytest.mark.parametrize("nH,T", [(1e2, 100.0), (1e6, 10.0), (1e10, 300.0)])
def test_matrices_reproduce_the_solver_velocity(nH, T):
    """Same driving: v_g = v_turb, tau_L = L / v_turb, tau_eta from the neutral
    viscosity. A 1 nm - 1 mm grid crosses at least two Ormel & Cuzzi regimes
    at every density, and all three at the lowest."""
    mu, rho_s, v_turb, L = 2.3, 3.0, 3e4, 3e17
    rho_g = mu * MH * nH
    a = np.geomspace(1e-7, 1e-1, 25)
    m = 4.0 / 3.0 * math.pi * rho_s * a ** 3
    v_th = vel.thermal_speed(T, mu)
    Re = max(3.0 * v_turb * L * nH * SIGMA_NEUTRAL / v_th, 1.0)   # neutral gas: nu = v_th / (3 n sigma)
    tau_L = L / v_turb
    t_s = vel.epstein_stopping_time(a, rho_s, T, rho_g, mu)
    regimes = {int(r) for r in np.digitize(t_s, [tau_L / math.sqrt(Re), tau_L])}
    dv = np.sqrt(vel.brownian_dv(T, m) ** 2
                 + vel.ormel_cuzzi_dv(t_s, v_turb, tau_L, tau_L / math.sqrt(Re), y_star="approx") ** 2)
    for i in range(0, 25, 3):
        for j in range(0, 25, 4):
            ref = grain_relative_velocity("Ormel2007", T, rho_g, nH, v_turb, mu, L,
                                          a[i], rho_s, m[i], a[j], rho_s, m[j])
            assert dv[i, j] == pytest.approx(ref, rel=2e-3)   # differing constants only
    assert len(regimes) >= 2 and (nH > 1e3 or regimes == {0, 1, 2})


def _oc(St1, St2, Re=1e8, y_star="exact"):
    """dV / V_g for two Stokes numbers (V_g**2 = 3/2 v_g**2, so v_g = (2/3)**1/2)."""
    return vel.ormel_cuzzi_dv(np.array([St1, St2]), math.sqrt(2.0 / 3.0), 1.0, Re ** -0.5, y_star)[0, 1]


@pytest.mark.parametrize("y_star", ["exact", "approx"])
@pytest.mark.parametrize("ratio", [0.0, 1.0 / 3.0, 1.0])
def test_turbulent_velocity_is_continuous_across_the_regimes(y_star, ratio):
    """Ormel & Cuzzi (2007) Eqs. 16-18 are continuous: halving the step halves
    the largest step in ln dV, across t_eta (St = 1e-4 here) and t_L (St = 1).
    Switching between their limit formulas instead jumps by up to x2.4. The
    steepest part is the onset of class II eddies at St1 = Re^-1/2 / y*, the
    "turning point" near t_eta of their Fig. 3."""
    steps = []
    for n in (3000, 6000):
        St = np.geomspace(2e-5 if ratio < 1 else 2e-4, 30.0, n)
        v = np.array([_oc(s, max(ratio * s, 1e-14), y_star=y_star) for s in St])
        steps.append(np.max(np.abs(np.diff(np.log(v)))))
    assert steps[1] == pytest.approx(steps[0] / 2.0, rel=0.1)
    assert steps[0] < 0.05      # at d ln St = 0.005: a kink, not a jump


def test_turbulent_velocity_limits_are_their_regime_formulas():
    Re = 1e8
    # tightly coupled, Eq. 27: dV^2 = V_g^2 (t_L / t_eta) (St1 - St2)^2
    assert _oc(1e-6, 3e-7) ** 2 == pytest.approx(Re ** 0.5 * (1e-6 - 3e-7) ** 2, rel=0.02)
    # fully intermediate, Eq. 28 with y_a = 1.6: ~3.0 St1 (t2 << t1), 2.0 St1 (t1 = t2)
    St, Re_big = 1e-4, 1e16
    assert _oc(St, 1e-14, Re_big, "approx") ** 2 / St == pytest.approx(3.0, rel=0.03)
    assert _oc(St, St, Re_big, "approx") ** 2 / St == pytest.approx(2.0, rel=0.03)
    # heavy, Eq. 29: dV^2 = V_g^2 (1/(1+St1) + 1/(1+St2))
    assert _oc(50.0, 3.0) ** 2 == pytest.approx(1 / 51 + 1 / 4, rel=1e-6)


def test_turbulent_velocity_matches_their_fig3():
    """Ormel & Cuzzi (2007) Fig. 3 (Re = 1e8): dV / V_g ~ 1e-3 at St1 = 1e-5 and
    ~1e-2 at 1e-4 (t1 >> t2); peaks of ~1.2 (t1 >> t2) and 1.0 (t1 = t2) at St1 ~ 1."""
    assert _oc(1e-5, 1e-14) == pytest.approx(1e-3, rel=0.1)
    assert _oc(1e-4, 1e-14) == pytest.approx(1.2e-2, rel=0.1)
    St = np.geomspace(0.1, 10, 201)
    assert max(_oc(s, 1e-14) for s in St) == pytest.approx(1.22, rel=0.05)
    assert max(_oc(s, s) for s in St) == pytest.approx(1.0, rel=0.05)


def test_solver_velocity_is_symmetric_in_target_and_projectile():
    args = ("Ormel2007", 30.0, 2.3 * MH * 1e5, 1e5, 2e4, 2.3, 1e17)
    g1, g2 = (3e-6, 3.0, 4 / 3 * math.pi * 3.0 * 3e-6 ** 3), (2e-4, 3.0, 4 / 3 * math.pi * 3.0 * 2e-4 ** 3)
    assert grain_relative_velocity(*args, *g1, *g2) == pytest.approx(grain_relative_velocity(*args, *g2, *g1), rel=1e-14)


def test_ambipolar_drift_separates_charged_grains_only():
    t_s, m = np.array([1e9, 1e10, 1e10]), np.array([1e-16, 1e-14, 1e-14])
    dv = vel.ambipolar_dv(t_s, m, np.array([0.0, 0.0, -3.0]), B=3e-5, V_AD=2e3)
    assert dv[0, 1] == 0.0               # neutral grains move with the neutrals
    assert dv[0, 2] > 0.0
    assert dv[0, 2] <= 2e3 * math.sqrt(2.0)


def test_coulomb_factor_limits():
    a, m = np.array([1e-6, 1e-6]), np.array([1e-17, 1e-17])
    fast = vel.coulomb_factor(a, m, np.array([-1.0, -1.0]), np.full((2, 2), 1e6))
    slow = vel.coulomb_factor(a, m, np.array([-1.0, -1.0]), np.full((2, 2), 1.0))
    attract = vel.coulomb_factor(a, m, np.array([-1.0, 1.0]), np.full((2, 2), 1e3))
    assert fast[0, 1] == pytest.approx(1.0, abs=1e-3)
    assert slow[0, 1] == 0.0
    assert attract[0, 1] > 1.0


# ---------------------------------------------------------------------------
# collision speeds with a velocity distribution (Guillet+20, Eqs. 18-19, App. C)
# ---------------------------------------------------------------------------

def _numeric_mean_speed(dV, V, mu):
    from scipy.integrate import quad
    a = math.sqrt(1.5) / dV
    if mu == 0.0:
        f = lambda v: 4.0 / math.sqrt(math.pi) * a ** 3 * v * v * math.exp(-(a * v) ** 2)
    else:
        f = lambda v: a / (math.sqrt(math.pi) * mu) * v * (math.exp(-(a * (v - mu)) ** 2)
                                                           - math.exp(-(a * (v + mu)) ** 2))
    top = V if np.isfinite(V) else mu + 20.0 * dV
    return quad(lambda v: v * f(v), 0.0, top, limit=400)[0]


@pytest.mark.parametrize("mu", [0.0, 1e-4, 0.1, 1.0, 3.0])
@pytest.mark.parametrize("V", [0.3, 1.0, 3.0, np.inf])
def test_mean_collision_speed_matches_quadrature_of_the_skewed_maxwellian(mu, V):
    ours = vel.mean_collision_speed(1.0, V, mu)[()]
    assert ours == pytest.approx(_numeric_mean_speed(1.0, V, mu), rel=1e-6, abs=1e-12)


def test_mean_collision_speed_limits():
    """No limit, no drift: the Maxwellian mean speed (8/3 pi)^1/2 dV; their Eq. 18
    with a limit; and the drift-dominated limit mu + dV^2 / (3 mu)."""
    assert vel.mean_collision_speed(2.0)[()] == pytest.approx(math.sqrt(8 / (3 * math.pi)) * 2.0, rel=1e-12)
    chi = math.sqrt(1.5) * 0.7
    eq18 = math.sqrt(8 / (3 * math.pi)) * (1 - (1 + chi ** 2) * math.exp(-chi ** 2))
    assert vel.mean_collision_speed(1.0, 0.7)[()] == pytest.approx(eq18, rel=1e-12)
    assert vel.mean_collision_speed(1.0, np.inf, 30.0)[()] == pytest.approx(30 + 1 / 90, rel=1e-6)


def test_brownian_rms_and_mean_are_consistent():
    """Combining rms in quadrature and taking the mean speed recovers the
    Brownian mean speed when there is no other motion."""
    m = np.array([1e-17, 3e-16])
    mean = vel.mean_collision_speed(vel.brownian_rms(30.0, m))
    np.testing.assert_allclose(mean, vel.brownian_dv(30.0, m), rtol=1e-12)


def _pair_case():
    a = np.geomspace(3e-8, 3e-4, 9)
    return a, 4.0 / 3.0 * math.pi * 2.2 * a ** 3


def test_relative_velocity_without_local_gas_inputs_is_unchanged_bit_for_bit():
    """rho_gas, mu_particle and x_ion left out: the stopping time, the thermal speed and the neutral viscosity of
    1.4 n_H m_H and mu, bit for bit (the same as passing those values explicitly, for the density and mu)."""
    from pycalima.gsd.velocities import RelativeVelocity

    a, m = _pair_case()
    kw = dict(T=80.0, n_H=40.0, mu=1.4, v_turb=2e5, L=3e19)
    base = RelativeVelocity(**kw)
    same = RelativeVelocity(**kw, rho_gas=40.0 * 1.4 * MH, mu_particle=1.4)
    assert base.tau_eta == same.tau_eta and base.rho_gas == same.rho_gas
    for x, y in zip(base.pair_statistics(a, m, 2.2), same.pair_statistics(a, m, 2.2)):
        assert np.array_equal(x, y)


def test_relative_velocity_takes_the_cells_local_gas_as_ramses_does():
    """With the local gas: Epstein t_s = rho_s a / (rho_gas v_th(mu_particle)), and the viscosity of RAMSES's
    relvel_ormel2007, nu = v_th / (3 n_H) [(1 - x)/sigma_n + x/(x sigma_C + (1 - x) sigma_n)]; x_ion = 0 is the
    neutral viscosity to round-off."""
    from pycalima.gsd.velocities import COULOMB_LOG, RelativeVelocity

    a, m = _pair_case()
    T, n_H, v_t, L, rho, mu_p, x = 8000.0, 0.5, 1e6, 3e20, 0.5 * 1.37 * MH, 0.62, 0.9
    rv = RelativeVelocity(T=T, n_H=n_H, v_turb=v_t, L=L, rho_gas=rho, mu_particle=mu_p, x_ion=x)
    v_th = math.sqrt(8.0 * KB * T / (math.pi * mu_p * MH))
    sig_C = math.pi * (vel.E_STATC ** 2 / (KB * T)) ** 2 * COULOMB_LOG
    nu = v_th / (3.0 * n_H) * ((1.0 - x) / 2e-15 + x / (x * sig_C + (1.0 - x) * 2e-15))
    tau_L = L / v_t
    assert rv.tau_eta == pytest.approx(tau_L / math.sqrt(max(v_t * L / nu, 1.0)), rel=1e-14)
    t_s = 2.2 * a / (rho * v_th)
    turb = vel.ormel_cuzzi_dv(t_s, v_t, tau_L, rv.tau_eta)
    dV, _ = rv.pair_statistics(a, m, 2.2)
    np.testing.assert_allclose(dV, np.sqrt(vel.brownian_rms(T, m) ** 2 + turb ** 2), rtol=1e-13)
    neutral = RelativeVelocity(T=T, n_H=n_H, v_turb=v_t, L=L, rho_gas=rho, mu_particle=mu_p)
    zero = RelativeVelocity(T=T, n_H=n_H, v_turb=v_t, L=L, rho_gas=rho, mu_particle=mu_p, x_ion=0.0)
    assert zero.tau_eta == pytest.approx(neutral.tau_eta, rel=1e-15)


def test_the_cell_passes_its_local_gas_to_the_collision_velocities():
    """CellInputs' rho_gas, mu_gas and x_ion reach the collision model's RelativeVelocity; left out, the model is
    built as before."""
    from pycalima.gsd.carbon import CarbonLayout
    from pycalima.gsd.cell import CellInputs, Composition, Options, _collisions
    from pycalima.gsd.materials import get_material

    g = CarbonLayout().grid()
    c = Composition(g, np.ones(g.n_bins), g.m_centres.copy(), "C", 1.0, get_material("themis_ac").shatter)
    inp = CellInputs(T=100.0, n_H=30.0, n_e=0.01, gas={"C": 1e-3}, v_turb=2e5, L=3e19)
    rv0 = _collisions(c, inp, Options(), None).velocity
    assert (rv0.rho_gas, rv0.mu_particle, rv0.x_ion) == (30.0 * 1.4 * MH, 1.4, None)
    inp2 = CellInputs(T=100.0, n_H=30.0, n_e=0.01, gas={"C": 1e-3}, v_turb=2e5, L=3e19, rho_gas=6.9e-23,
                      mu_gas=1.27, x_ion=0.01 / 30.0)
    rv = _collisions(c, inp2, Options(), None).velocity
    assert (rv.rho_gas, rv.mu_particle, rv.x_ion) == (6.9e-23, 1.27, 0.01 / 30.0)
