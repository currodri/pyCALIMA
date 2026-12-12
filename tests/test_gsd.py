"""The discretised grain-size-distribution solver (pycalima.gsd).

Verification follows docs/development/gsd_solver_review.md s. 7.6: exact
transport tests first (advection, sublimation, size-dependent growth,
nucleation top-hat), then gas coupling, coagulation and shattering.
"""

from __future__ import annotations

import numpy as np
import pytest

from pycalima.gsd.grid import MassGrid
from pycalima.gsd.pl2m import BinProfile, int_pow, mean_mass_ratio, solve_beta
from pycalima.gsd.remap import flow_map, inject, remap, trajectory

pytestmark = pytest.mark.gsd_quick

RHO = 2.24


def _grid(bpd=10):
    return MassGrid.from_radii(3e-8, 1e-3, bpd, RHO)


def _lognormal(grid, a0=2e-6, sig=0.4, n_tot=1.0):
    """(N, M) per bin of a log-normal in radius, integrated per bin."""
    N = np.zeros(grid.n_bins)
    M = np.zeros(grid.n_bins)
    for i in range(grid.n_bins):
        a = np.geomspace(grid.a_edges[i], grid.a_edges[i + 1], 401)
        f = n_tot / (np.sqrt(2 * np.pi) * sig * a) * np.exp(-np.log(a / a0) ** 2 / (2 * sig ** 2))
        N[i] = np.trapezoid(f, a)
        M[i] = np.trapezoid(f * grid.mass(a), a)
    keep = N > 1e-30 * n_tot
    return np.where(keep, N, 0.0), np.where(keep, M, 0.0)


def _mapped_third_moment(grid, N, M, image, n=2001):
    """Sum over grains of X(a)^3 for the PL2M profile, by fine quadrature."""
    prof = BinProfile(grid, N, M)
    tot = 0.0
    for i in np.nonzero(N > 0)[0]:
        u = np.geomspace(1.0, prof.uR_bins[i], n)
        dn = prof.A[i] * u ** prof.lam[i]
        X = image(prof.aL[i] * u)
        tot += np.trapezoid(dn * np.where(X > grid.a_edges[0], X ** 3, 0.0), u)
    return tot * 4.0 / 3.0 * np.pi * grid.rho


# ---------------------------------------------------------------------------
# two-moment power law
# ---------------------------------------------------------------------------

def test_pl2m_exponent_round_trips_and_spans_the_bin():
    eta = 10 ** 0.1
    beta = np.array([-120.0, -10.0, -2.0, -1.0, 0.0, 3.0, 50.0, 120.0])
    np.testing.assert_allclose(solve_beta(mean_mass_ratio(beta, eta), eta), beta, atol=1e-3)
    r = mean_mass_ratio(np.array([-149.0, 149.0]), eta)
    assert 1.0 < r[0] < 1.01 and eta / 1.01 < r[1] < eta     # beyond: spikes
    assert np.all(np.diff(mean_mass_ratio(np.linspace(-50, 50, 101), eta)) > 0)


def test_pl2m_reproduces_the_bin_moments():
    g = _grid()
    N, M = _lognormal(g)
    prof = BinProfile(g, N, M)
    filled = N > 0
    n = np.array([prof.number(i, 1.0, prof.uR) for i in range(g.n_bins)])
    m = np.array([prof.moment(i, 3, 1.0, prof.uR) * g.mass(prof.aL[i])
                  for i in range(g.n_bins)])
    np.testing.assert_allclose(n[filled], N[filled], rtol=1e-12)
    np.testing.assert_allclose(m[filled], M[filled], rtol=1e-6)


@pytest.mark.parametrize("n_bins", [8, 30])
def test_optics_weights_are_exact_mass_means_of_linear_quantities(n_bins):
    """kappa(s) = W(s) @ k(u_nodes) is the mass-weighted mean over the PL2M
    profile, exact for k linear in u, and a spike at a bin edge for s = 0, 1."""
    from pycalima.gsd.optics import node_u, profile_weights, state_s
    from pycalima.gsd.pl2m import beta_max

    m = 4.0 / 3.0 * np.pi * RHO * np.array([3.5e-8, 1e-4]) ** 3
    g = MassGrid(np.geomspace(m[0], m[1], n_bins + 1), RHO)
    u = node_u(g.eta, 16)
    s = np.concatenate([[0.0, 1e-6], np.linspace(0.01, 0.99, 25), [1 - 1e-6, 1.0]])
    W = profile_weights(g.eta, s, u)
    np.testing.assert_allclose(W.sum(axis=1), 1.0, rtol=1e-12)
    assert np.all(W >= -1e-14)
    k = 2.0 - 0.7 * u
    r = 1.0 + s * (g.eta - 1.0)
    lam = 3.0 * solve_beta(r, g.eta) + 2.0
    u_mean = int_pow(lam + 4.0, 1.0, u[-1]) / int_pow(lam + 3.0, 1.0, u[-1])
    # beyond the slope cap BinProfile makes a spike at u = r^(1/3)
    bm = beta_max(g.eta)
    r_lo, r_hi = mean_mass_ratio(np.array([-bm, bm]), g.eta)
    spike = (r <= r_lo) | (r >= r_hi)
    expected = np.where(spike, 2.0 - 0.7 * r ** (1.0 / 3.0), 2.0 - 0.7 * u_mean)
    np.testing.assert_allclose(W @ k, expected, rtol=1e-9)
    assert spike[0] and spike[-1] and W[0] @ k == pytest.approx(k[0])
    # and s round-trips from (N, M)
    N = np.ones(g.n_bins)
    M = g.m_edges[:-1] * (1.0 + 0.3 * (g.eta - 1.0))
    np.testing.assert_allclose(state_s(g, N, M), 0.3, rtol=1e-12)


@pytest.mark.parametrize("n_bins", [1, 2, 4])
def test_pl2m_profiles_stay_finite_in_very_wide_bins(n_bins):
    """Coarse grids (a few bins over 12 decades in mass, eta up to 1e12):
    the exponent cap shrinks with the bin width, so every realisable mean,
    up to spikes at the edges, gives a finite profile with the bin's N and M."""
    g = MassGrid(np.geomspace(1e-22, 1e-10, n_bins + 1), RHO)
    for frac in (1e-9, 1e-3, 0.3, 0.5, 0.9, 1 - 1e-6):
        r = 1.0 + frac * (g.eta - 1.0)
        N = np.ones(n_bins)
        M = r * g.m_edges[:-1]
        prof = BinProfile(g, N, M)
        assert np.all(np.isfinite(prof.A)) and np.all(np.isfinite(prof.lam))
        n = [prof.number(i, 1.0, prof.uR) for i in range(n_bins)]
        m = [prof.moment(i, 3, 1.0, prof.uR) * g.m_edges[i] for i in range(n_bins)]
        np.testing.assert_allclose(n, N, rtol=1e-9)
        np.testing.assert_allclose(m, M, rtol=1e-6)


# ---------------------------------------------------------------------------
# graded grids: a mass ratio per segment
# ---------------------------------------------------------------------------

M_C = 12.011 * 1.66053906660e-24


def _graded(rho=RHO):
    """The carbon layout: 4 bins over N_C 20-400, then 6 bins up to 1 um."""
    return MassGrid.graded([20 * M_C, 400 * M_C, 4.0 / 3.0 * np.pi * rho * 1e-12], [4, 6], rho)


def test_graded_grid_has_one_ratio_per_segment():
    g = _graded()
    assert g.n_bins == 10 and not g.uniform
    with pytest.raises(ValueError):
        _ = g.eta
    np.testing.assert_allclose(g.etas[:4], 20.0 ** 0.25, rtol=1e-12)
    np.testing.assert_allclose(g.etas[4:], (g.m_edges[-1] / (400 * M_C)) ** (1 / 6), rtol=1e-12)
    np.testing.assert_allclose(g.m_edges[[0, 4, 10]], [20 * M_C, 400 * M_C, g.m_edges[-1]], rtol=1e-15)
    u = _grid()
    assert u.uniform and np.all(u.etas == u.eta)


def test_pl2m_reproduces_the_bin_moments_on_a_graded_grid():
    """Every realisable mean, spikes at the edges included, gives each bin
    its own N and M whatever the bin's ratio."""
    g = _graded()
    N = np.random.default_rng(1).uniform(0.5, 2.0, g.n_bins)
    for frac in (1e-9, 0.05, 0.5, 0.95, 1 - 1e-9):
        M = N * g.m_edges[:-1] * (1.0 + frac * (g.etas - 1.0))
        prof = BinProfile(g, N, M)
        n = [prof.number(i, 1.0, prof.uR_bins[i]) for i in range(g.n_bins)]
        m = [prof.moment(i, 3, 1.0, prof.uR_bins[i]) * g.m_edges[i] for i in range(g.n_bins)]
        np.testing.assert_allclose(n, N, rtol=1e-9)
        np.testing.assert_allclose(m, M, rtol=1e-6)


def test_constant_growth_is_exact_across_a_change_of_bin_ratio():
    g = _graded()
    N, M = _lognormal(g, a0=6e-8, sig=0.5)
    image = lambda a: a + 2e-8
    N1, M1, lost, oN, _ = remap(g, N, M, image)
    assert lost == 0.0 and oN == 0.0
    assert N1.sum() == pytest.approx(N.sum(), rel=1e-13)
    assert M1.sum() == pytest.approx(_mapped_third_moment(g, N, M, image), rel=1e-6)
    f = N1 > 0
    assert np.all(M1[f] / N1[f] >= g.m_edges[:-1][f] * (1 - 1e-12))
    assert np.all(M1[f] / N1[f] <= g.m_edges[1:][f] * (1 + 1e-12))


def test_collisions_conserve_mass_on_a_graded_grid():
    from pycalima.gsd.collisions import collide
    from pycalima.gsd.shattering import SILICATE, GrainCollisions

    g = _graded(SILICATE.rho)
    N, M = _lognormal(g, a0=3e-6, sig=0.8)
    scale = 4e-3 * 1.4 * 1.6735e-24 / M.sum()
    N, M = N * scale, M * scale
    model = GrainCollisions("silicate", _wim_velocity(), coagulation=True, a_frag_min=g.a_edges[0])
    r = collide(g, N, M, model, 3.156e12, errmax=1e-3)
    assert r["M"].sum() + r["overflow_M"] + r["sink_M"] == pytest.approx(M.sum(), rel=1e-12)
    assert np.all(r["N"] >= 0)


def test_optics_tables_use_each_bins_own_ratio():
    """kappa_tables on a graded grid: for k linear in a, the mass-weighted
    mean radius of every bin's profile, and s round-trips per bin."""
    from pycalima.gsd.optics import kappa_tables, state_s

    g = _graded()
    s = np.array([0.1, 0.5, 0.9])
    tab = kappa_tables(g, s, 16, lambda a: 1.0 + a / 1e-7)
    for i, eta in enumerate(g.etas):
        r = 1.0 + s * (eta - 1.0)
        lam = 3.0 * solve_beta(r, eta) + 2.0
        uR = eta ** (1.0 / 3.0)
        u_mean = int_pow(lam + 4.0, 1.0, uR) / int_pow(lam + 3.0, 1.0, uR)
        np.testing.assert_allclose(tab[i], 1.0 + g.a_edges[i] * u_mean / 1e-7, rtol=1e-9)
    M = g.m_edges[:-1] * (1.0 + 0.3 * (g.etas - 1.0))
    np.testing.assert_allclose(state_s(g, np.ones(g.n_bins), M), 0.3, rtol=1e-12)


# ---------------------------------------------------------------------------
# transport along characteristics
# ---------------------------------------------------------------------------

def test_tabled_characteristics_match_the_cell_walk():
    """advance (bisection on cumulative crossing times) = advance_one (cell
    by cell) for velocity tables with roots, zeros and sign changes."""
    from pycalima.gsd import _kernels as K

    rng = np.random.default_rng(1)
    for trial in range(40):
        n = int(rng.integers(5, 2000))
        ta = np.geomspace(1e-8, 1e-3, n)
        tf = 1e-12 * np.sin(np.log(ta) * rng.uniform(0.2, 3) + rng.uniform(0, 6))
        if trial % 2:
            tf[rng.integers(0, n, 3)] = 0.0
        xs = np.geomspace(3e-9, 3e-3, 200)
        for dt in (1e2, 1e6, 1e10):
            a = K.advance(ta, tf, xs, dt)
            b = np.array([K.advance_one(ta, tf, x, dt) for x in xs])
            assert np.array_equal(a > 0, b > 0)
            assert np.allclose(a, b, rtol=1e-11, atol=0)


def test_a_node_whose_rate_is_below_round_off_is_not_reached():
    """A node whose velocity is below round-off of the cell's other node gives z = g (a1 - x) / f(x) = -1 - 2e-16,
    where log1p is NaN (merged audit CODE B5: RAMSES's gsd_advance trapped there in a debug build): the grain stays
    in the cell, at its in-cell advance, in the cell walk and in the tabled form; the next cell is not crossed."""
    from pycalima.gsd import _kernels as K

    a0, a1, f0, f1 = 3.436899152393396e-08, 3.492554352467637e-08, 1.0828103710843283e-18, 5.0925953944354605e-45
    g = (f1 - f0) / (a1 - a0)
    assert g * (a1 - a0) / f0 < -1.0
    ta, tf = np.array([a0, a1, 2 * a1]), np.array([f0, f1, f1])
    for dt in (1e8, 1e12, 1e16):
        x = a0 + f0 * dt * K._phi(g * dt)
        assert np.isfinite(x) and a0 < x <= a1
        assert K.advance_one(ta, tf, a0, dt) == x
        assert K.advance(ta, tf, np.array([a0]), dt)[0] == x


def test_constant_growth_moves_number_and_mass_exactly():
    g = _grid()
    N, M = _lognormal(g)
    shift = 3e-6
    image = lambda a: a + shift
    N1, M1, lost, oN, oM = remap(g, N, M, image)
    assert lost == 0.0 and oN == 0.0
    assert N1.sum() == pytest.approx(N.sum(), rel=1e-13)
    assert M1.sum() == pytest.approx(_mapped_third_moment(g, N, M, image), rel=1e-6)
    # every bin stays realisable: mean mass inside the bin
    f = N1 > 0
    mbar = M1[f] / N1[f]
    assert np.all(mbar >= g.m_edges[:-1][f] * (1 - 1e-12))
    assert np.all(mbar <= g.m_edges[1:][f] * (1 + 1e-12))


def test_a_growing_burst_stays_narrow():
    """Monodisperse grains grown 11-fold in radius in 200 small steps keep
    their number exactly and stay within ~4 bins (the one-moment upwind
    scheme spreads them over the whole range). Two moments cannot encode a
    spike inside a bin, so it is reconstructed as a power law of the same N
    and M; that spread costs <1% in mass over the run (<(a+da)^3> differs
    from (a+da)^3), the price of the scheme."""
    g = _grid()
    N = np.zeros(g.n_bins)
    M = np.zeros(g.n_bins)
    a0 = 1e-7
    i0 = g.bin_of_radius(a0)
    N[i0], M[i0] = 1.0, g.mass(a0)
    step = 5e-8
    for _ in range(200):
        N, M, *_ = remap(g, N, M, lambda a: a + step)
    a_end = a0 + 200 * step
    assert N.sum() == pytest.approx(1.0, rel=1e-12)
    assert (M.sum() / g.mass(a_end)) == pytest.approx(1.0, rel=1e-2)
    order = np.argsort(M)[::-1]
    assert np.cumsum(M[order])[3] > 0.99 * M.sum()        # 99% of the mass in 4 bins


def test_constant_sublimation_removes_the_smallest_grains_exactly():
    g = _grid()
    N, M = _lognormal(g)
    loss = 1.5e-6
    image = lambda a: np.maximum(a - loss, 0.0)
    N1, M1, lost, oN, oM = remap(g, N, M, image)
    prof = BinProfile(g, N, M)
    # grains below a_min + loss vanish (their mapped radius is below the grid)
    cut = g.a_edges[0] + loss
    expect_lost = 0.0
    for i in np.nonzero(N > 0)[0]:
        hi = min(cut / prof.aL[i], prof.uR)
        if hi > 1.0:
            expect_lost += prof.number(i, 1.0, hi)
    assert lost == pytest.approx(expect_lost, rel=1e-10)
    assert N1.sum() + lost == pytest.approx(N.sum(), rel=1e-13)
    assert M1.sum() == pytest.approx(_mapped_third_moment(g, N, M, image), rel=1e-6)


def test_size_dependent_growth_follows_the_exact_characteristic():
    """adot = G/a: a^2 = a0^2 + 2 G t, both for the flow map and the remap."""
    g = _grid()
    N, M = _lognormal(g)
    G, dt = 1e-12, 2e3                                   # 2 G dt = (0.63 um)^2
    exact = lambda a: np.sqrt(a ** 2 + 2 * G * dt)
    a = np.geomspace(1e-7, 1e-4, 50)
    np.testing.assert_allclose(flow_map(lambda x: G / np.maximum(x, 1e-30), a, dt),
                               exact(a), rtol=1e-6)
    N1, M1, *_ = remap(g, N, M, exact)
    assert N1.sum() == pytest.approx(N.sum(), rel=1e-12)
    assert M1.sum() == pytest.approx(_mapped_third_moment(g, N, M, exact), rel=1e-4)


def test_nucleation_at_constant_rate_and_growth_gives_the_top_hat():
    """Constant J and adot: n(a) = J / adot on [a*, a* + adot dt]."""
    g = _grid()
    J, adot, dt, a_star = 2.0, 1e-9, 3e3, 4e-8
    s, y = trajectory(lambda a: np.full_like(a, adot), a_star, dt, n_nodes=65)
    dN, dM = inject(g, J * dt, y[::-1])
    assert dN.sum() == pytest.approx(J * dt, rel=1e-13)
    a_hi = a_star + adot * dt
    for j in np.nonzero(dN)[0]:
        x1, x2 = max(a_star, g.a_edges[j]), min(a_hi, g.a_edges[j + 1])
        assert dN[j] == pytest.approx(J / adot * (x2 - x1), rel=1e-9)
    mtot = J / adot * 4 / 3 * np.pi * RHO * (a_hi ** 4 - a_star ** 4) / 4
    assert dM.sum() == pytest.approx(mtot, rel=1e-9)


def test_constant_sputtering_is_the_exact_shift_and_returns_the_mass():
    """Without the size correction the erosion rate is one da/dt for all
    radii; sputtering is then the exact shift a -> a - |adot| dt, and the
    mass the grains lose is what is returned to the gas."""
    from pycalima.gsd.sputtering import erosion_rate, sputter

    g = _grid()
    N, M = _lognormal(g)
    adot = erosion_rate("silicate", 1e7, 1.0, rho=RHO, size_correction=False)
    rate = adot(np.geomspace(1e-7, 1e-4, 5))
    assert np.all(rate < 0) and np.ptp(rate) == 0.0
    dt = 1.5e-6 / -rate[0]
    N1, M1, dM = sputter(g, N, M, adot, dt)
    N2, M2, *_ = remap(g, N, M, lambda a: np.maximum(a - 1.5e-6, 0.0))
    np.testing.assert_allclose(N1, N2, rtol=1e-9, atol=1e-12 * N.sum())
    np.testing.assert_allclose(M1, M2, rtol=1e-9, atol=1e-12 * M.sum())
    assert M1.sum() + dM == pytest.approx(M.sum(), rel=1e-13)


def test_size_corrected_sputtering_spares_the_smallest_grains():
    """Ions cross nm grains without depositing their energy (Bocchio et al.
    2016): at 1e7 K the corrected rate tends to the semi-infinite one for
    large grains and is < 8% of it at 0.5 nm (7.2% graphite, 2.5% silicate;
    2.5% and 0.8% before the ion's atomic mass replaced Z amu in its range,
    merged audit CODE A1, 2026-12-11). Mass is still conserved with the
    gas."""
    from pycalima.gsd.sputtering import erosion_rate, sputter

    for material in ("graphite", "silicate"):
        bulk = erosion_rate(material, 1e7, 1.0, size_correction=False)(1e-4)
        corr = erosion_rate(material, 1e7, 1.0, size_correction=True)
        assert corr(1e-4) == pytest.approx(bulk, rel=0.02)
        assert abs(corr(5e-8)) < 0.08 * abs(bulk)
    g = _grid()
    N, M = _lognormal(g, a0=3e-7, sig=1.0)
    adot = erosion_rate("graphite", 1e6, 1.0, rho=RHO)
    N1, M1, dM = sputter(g, N, M, adot, 5e-6 / abs(adot(1e-4)))
    assert 0.0 < dM < M.sum()
    assert M1.sum() + dM == pytest.approx(M.sum(), rel=1e-13)


def test_the_size_correction_takes_the_ions_atomic_mass(monkeypatch):
    """Merged audit CODE A1 (2026-12-11): the range R_p of the Bocchio size
    correction is computed with the ion's mass, its atomic mass in amu (it
    was the atomic number times the amu: He and C ranges 1.3-1.6x too long
    below 3 keV, the rate of 1 nm grains at 1e7 K 2.1x (graphite) and 2.4x
    (silicate) too low)."""
    from pycalima.models.dust_gas_collisions import dust_sputtering as ds

    seen = []
    real = ds.compute_penetration_depth

    def spy(E, m_ion, *a, **kw):
        seen.append(m_ion)
        return real(E, m_ion, *a, **kw)

    monkeypatch.setattr(ds, "compute_penetration_depth", spy)
    s = ds._get_composition_sputtering_setup("graphite", 1e-3)
    fit = s["bocchio_fitparams"]
    for A, Z in ((1.008, 1), (4.0026, 2), (12.011, 6), (15.999, 8)):
        seen.clear()
        y = ds.sputtering_yield(1e-7, s["surface_energy"], s["Kparam"], s["rho_dust"], s["am_dust"], A, s["an_dust"], Z,
                                Z, fit, fit["E_exec"], 3e3, do_size_correction=True)
        assert y > 0.0 and seen == [pytest.approx(A * ds.au2cgs_m, rel=1e-15)]


# NIST PSTAR/ASTAR (ICRU 49, queried 2026-12-12): projected ranges [g cm^-2] at E [keV]
_NIST_PSTAR_GRAPHITE = {1: 3.051e-6, 3: 8.966e-6, 10: 2.554e-5, 30: 6.041e-5, 100: 1.528e-4, 300: 4.717e-4, 1000: 2.725e-3}
_NIST_ASTAR_GRAPHITE = {1: 1.686e-6, 3: 4.872e-6, 10: 1.543e-5, 30: 3.987e-5, 100: 9.949e-5, 300: 2.161e-4, 1000: 5.635e-4}
_NIST_PSTAR_SIO2 = {1: 3.684e-6, 3: 1.126e-5, 10: 3.423e-5, 30: 8.371e-5, 100: 2.167e-4, 300: 6.457e-4, 1000: 3.425e-3}
_NIST_ASTAR_SIO2 = {1: 2.259e-6, 3: 6.761e-6, 10: 2.331e-5, 30: 6.556e-5, 100: 1.708e-4, 300: 3.635e-4, 1000: 8.662e-4}
_NIST_PSTAR_IRON = {1: 5.311e-6, 3: 1.575e-5, 10: 5.171e-5, 30: 1.418e-4, 100: 3.906e-4, 300: 1.085e-3, 1000: 5.172e-3}
_NIST_ASTAR_IRON = {1: 3.181e-6, 3: 8.414e-6, 10: 2.698e-5, 30: 7.793e-5, 100: 2.237e-4, 300: 5.206e-4, 1000: 1.286e-3}


def test_the_ion_range_matches_the_reference_ranges():
    """The projected range R_p of the size correction (``compute_penetration_depth``
    and Bragg's-rule ``compute_penetration_depth_bragg``) against official NIST
    PSTAR (H) and ASTAR (He) projected ranges for Graphite, SiO2 (compound), and
    Iron (stiff light-ion / heavy-target): within 25% over 1-100 keV and within
    30% up to 1 MeV (CODE A1b)."""
    from pycalima.models.dust_gas_collisions import dust_sputtering as ds

    ev = ds.eV2erg
    sio2_elems = ((14, 28.085, 1.0 / 3.0), (8, 15.999, 2.0 / 3.0))

    cases = [
        # (table, ion_A, ion_Z, rho, fn)
        (_NIST_PSTAR_GRAPHITE, 1.008, 1, 2.24, lambda E, m, Z, rho: ds.compute_penetration_depth(E, m, rho, Z, 6, 12.011 * ds.au2cgs_m)),
        (_NIST_ASTAR_GRAPHITE, 4.0026, 2, 2.24, lambda E, m, Z, rho: ds.compute_penetration_depth(E, m, rho, Z, 6, 12.011 * ds.au2cgs_m)),
        (_NIST_PSTAR_SIO2, 1.008, 1, 2.20, lambda E, m, Z, rho: ds.compute_penetration_depth_bragg(E, m, rho, Z, sio2_elems)),
        (_NIST_ASTAR_SIO2, 4.0026, 2, 2.20, lambda E, m, Z, rho: ds.compute_penetration_depth_bragg(E, m, rho, Z, sio2_elems)),
        (_NIST_PSTAR_IRON, 1.008, 1, 7.87, lambda E, m, Z, rho: ds.compute_penetration_depth(E, m, rho, Z, 26, 55.845 * ds.au2cgs_m)),
        (_NIST_ASTAR_IRON, 4.0026, 2, 7.87, lambda E, m, Z, rho: ds.compute_penetration_depth(E, m, rho, Z, 26, 55.845 * ds.au2cgs_m)),
    ]
    for table, A, Z, rho, fn in cases:
        for E_keV, rp_gcm2 in table.items():
            got = fn(E_keV * 1e3 * ev, A * ds.au2cgs_m, Z, rho)
            want = rp_gcm2 / rho
            rtol = 0.25 if E_keV <= 100 else 0.30
            assert got == pytest.approx(want, rel=rtol), f"A={A}, Z={Z}, E={E_keV} keV: got={got}, want={want}"


def test_charged_sputtering_satisfies_exact_boltzmann_identity():
    """With the classical Coulomb cross-section factor (1 + phi/E_i), changing
    variables to impact energy E_eff = E_i + phi gives the exact identity
    <Y v>(T, phi) = exp(phi / kT) <Y v>(T, 0) for every phi <= E_sp (both
    repulsive phi < 0 and attractive 0 < phi <= E_sp; CODE A7)."""
    from pycalima.models.dust_gas_collisions import dust_sputtering as ds

    s = ds._get_composition_sputtering_setup("graphite", 0.01)
    a = s["a_dust"]
    A, Z = 4.0026, 2  # He
    T = 1.0e6
    kT_eV = ds.kb * T / ds.eV2erg
    E_sp = ds.threshold_energy(s["surface_energy"], s["am_dust"], A)
    fit = s["bocchio_fitparams"]
    nbins = 250

    r0 = ds.average_yields_T((a, s["surface_energy"], s["Kparam"], s["rho_dust"],
                              s["am_dust"], A, s["an_dust"], Z, Z, fit, fit["E_exec"],
                              T, nbins, True, False))
    assert r0 > 0.0

    # Test phi = 0, repulsive phi < 0, and attractive 0 < phi <= E_sp
    phis = np.array([-2.0 * kT_eV, -0.5 * kT_eV, 0.0, 0.5 * E_sp, 0.95 * E_sp])
    batch = ds.average_yields_T_phi_batch((a, s["surface_energy"], s["Kparam"], s["rho_dust"],
                                           s["am_dust"], A, s["an_dust"], Z, fit, fit["E_exec"],
                                           T, nbins, True, phis, None, None))
    for j, phi in enumerate(phis):
        want = np.exp(phi / kT_eV) * r0
        r_phi = ds.average_yields_T_fixed_phi((a, s["surface_energy"], s["Kparam"], s["rho_dust"],
                                               s["am_dust"], A, s["an_dust"], Z, fit, fit["E_exec"],
                                               T, nbins, True, float(phi)))
        assert r_phi == pytest.approx(want, rel=2e-3), f"fixed_phi phi={phi}"
        assert batch[j] == pytest.approx(want, rel=2e-3), f"phi_batch phi={phi}"

        # Matching dust charge Zg such that -Z * Zg * e^2 / (a * eV2erg) == phi
        Zg = -phi * a * ds.eV2erg / (Z * ds.elem_charge**2)
        r_chg = ds.average_yields_T_fixed_charge((a, s["surface_energy"], s["Kparam"], s["rho_dust"],
                                                  s["am_dust"], A, s["an_dust"], Z, Z, fit, fit["E_exec"],
                                                  T, nbins, True, float(Zg)))
        assert r_chg == pytest.approx(want, rel=2e-3), f"fixed_charge phi={phi}"


def test_multimaterial_sputtering_registry_and_arbitrary_bins():
    """Sputtering supports arbitrary compositions (registry + custom dict),
    propagates explicit ``rho`` into the penetration depth, refuses
    ``size_correction=True`` where no Bocchio fit exists (e.g. iron), and
    conserves mass against an analytic constant-rate shift on arbitrary grids."""
    from pycalima.gsd.sputtering import erosion_rate, sputter
    from pycalima.models.dust_gas_collisions import dust_sputtering as ds

    T, n_H = 1.0e6, 1.0
    for mat in ("graphite", "a-c", "graphite_t94", "silicate", "olivine", "forsterite", "enstatite"):
        r = erosion_rate(mat, T, n_H, size_correction=True)
        vals = r(np.array([1e-7, 1e-6, 1e-5]))
        assert np.all(np.isfinite(vals)) and np.all(vals < 0.0), f"bad rates for {mat}: {vals}"

    # graphite_t94 (7.5 eV) erodes more slowly than graphite / a-c (4.0 eV)
    assert abs(erosion_rate("graphite_t94", T, n_H)(1e-5)) < abs(erosion_rate("graphite", T, n_H)(1e-5))

    # iron has no Bocchio fit: size_correction=True raises, False works
    with pytest.raises(ValueError, match="Bocchio"):
        erosion_rate("iron", T, n_H, size_correction=True)
    r_fe = erosion_rate("iron", T, n_H, size_correction=False)
    assert float(r_fe(1e-5)) < 0.0

    # Custom material dict works without editing dust_sputtering.py (both without and with Bocchio fit)
    sic = {"rho_dust": 3.21, "am_dust": 20.048, "an_dust": 10, "surface_energy": 6.3, "Kparam": 0.2,
           "elements": ((14, 28.085, 0.5), (6, 12.011, 0.5))}
    assert float(erosion_rate(sic, T, n_H, size_correction=False)(1e-5)) < 0.0
    sic_fit = dict(sic, bocchio_fitparams=dict(ds.size_correction_fitparams["C"]))
    assert float(erosion_rate(sic_fit, T, n_H, size_correction=True)(1e-6)) < 0.0

    # Explicit rho changes the penetration depth at 1 nm (not only the 1/rho prefactor)
    r_rho1 = erosion_rate("graphite", 1.0e7, n_H, rho=2.24, size_correction=True)(1e-7)
    r_rho2 = erosion_rate("graphite", 1.0e7, n_H, rho=1.60, size_correction=True)(1e-7)
    assert abs(r_rho2 / r_rho1 - 2.24 / 1.60) > 0.05

    # Analytic constant-rate mass conservation on arbitrary bin counts (1, 2, 4, 7, 14) + graded grid
    rho = 1.6
    da_dt = -1.0e-12  # [cm s^-1]
    dt = 1.0e5  # shrinks every grain by da = 1e-7 cm
    grid_specs = [np.geomspace(1e-7, 1e-4, nb + 1) for nb in (1, 2, 4, 7, 14)]
    grid_specs.append(np.array([1e-7, 3e-7, 2e-6, 5e-6, 4e-5, 1e-4]))  # non-uniform graded grid
    for a_edges in grid_specs:
        m_edges = (4.0 * np.pi / 3.0) * rho * a_edges**3
        g = MassGrid(m_edges, rho=rho)
        n_bins = g.n_bins
        # Single monodisperse spike well above the bottom edge (exact analytic mass loss)
        a0 = 1.0e-5
        N0 = np.zeros(n_bins)
        M0 = np.zeros(n_bins)
        idx = int(np.searchsorted(g.a_edges, a0) - 1)
        assert 0 <= idx < n_bins
        N0[idx] = 1.0e-8
        M0[idx] = N0[idx] * (4.0 * np.pi / 3.0) * rho * a0**3
        N1, M1, dM_gas = sputter(g, N0, M0, lambda a: np.full_like(a, da_dt, dtype=float), dt)
        a1 = a0 + da_dt * dt
        want_M1 = N0[idx] * (4.0 * np.pi / 3.0) * rho * a1**3
        want_dM = M0[idx] - want_M1
        assert np.sum(M1) == pytest.approx(want_M1, rel=1e-6)
        assert dM_gas == pytest.approx(want_dM, rel=1e-6)
        assert np.sum(N1) == pytest.approx(np.sum(N0), rel=1e-12)
        # Also verify lowest-bin erosion conserves total mass (M1 + dM_gas == M0)
        N_lo = np.zeros(n_bins)
        M_lo = np.zeros(n_bins)
        a_lo_mid = np.sqrt(g.a_edges[0] * g.a_edges[1])
        N_lo[0] = 1.0e-8
        M_lo[0] = N_lo[0] * (4.0 * np.pi / 3.0) * rho * a_lo_mid**3
        N1_lo, M1_lo, dM_lo = sputter(g, N_lo, M_lo, lambda a: np.full_like(a, da_dt, dtype=float), dt)
        assert np.sum(M1_lo) + dM_lo == pytest.approx(np.sum(M_lo), rel=1e-12)


@pytest.mark.gsd_quick
def test_electronic_stopping_is_smooth_and_cache_handles_float_z_and_edges():
    """Electronic stopping has no branch-cut discontinuity, range cache distinguishes
    non-integer Z, and the range table is continuous across its 1 eV and 100 MeV edges."""
    from pycalima.models.dust_gas_collisions import dust_sputtering as ds

    # 1. C^inf smoothness of electronic_stopping_cs across 1 keV .. 100 MeV
    Es = np.geomspace(1e3, 1e8, 200) * ds.eV2erg
    for Zi, Mi in ((1, 1.008), (2, 4.003), (6, 12.011), (8, 15.999), (26, 55.845)):
        mi_g = Mi * ds.au2cgs_m
        for Zt, Mt in ((6, 12.011), (8, 15.999), (14, 28.085), (26, 55.845)):
            vals = np.array([ds.electronic_stopping_cs(1.0, 1.0, Zi, Zt, Mt * ds.au2cgs_m, mi_g, E)
                             for E in Es])
            ratios = np.maximum(vals[1:] / vals[:-1], vals[:-1] / vals[1:])
            assert float(np.max(ratios)) < 1.10

    # 2. Range cache must not collide on non-integer Z (e.g. Z=6.9 vs Z=6.0)
    mi = 1.00794 * ds.au2cgs_m
    md = 12.011 * ds.au2cgs_m
    E = 1e3 * ds.eV2erg
    r_69 = ds.compute_penetration_depth(E, mi, 2.26, 1, 6.9, md)
    r_60 = ds.compute_penetration_depth(E, mi, 2.26, 1, 6.0, md)
    assert abs(r_69 - r_60) / r_60 > 0.05

    # 3. Continuity across the 1 eV and 100 MeV table boundaries
    for e_edge in (1.0, 1.0e8):
        r_lo = ds.compute_penetration_depth(0.999 * e_edge * ds.eV2erg, mi, 2.26, 1, 6.0, md)
        r_hi = ds.compute_penetration_depth(1.001 * e_edge * ds.eV2erg, mi, 2.26, 1, 6.0, md)
        assert abs(r_hi - r_lo) / r_hi < 0.01


@pytest.mark.gsd_quick
def test_charged_sputtering_tables_match_bragg_and_support_iron(tmp_path, monkeypatch):
    """All 4 charged-sputtering paths use Bragg's rule consistently for compounds,
    and export_rates_T_phi handles iron (no Bocchio fit) cleanly."""
    from pycalima.models.dust_gas_collisions import dust_sputtering as ds

    a = 1.0e-6  # 10 nm
    T = 3.0e6
    A_ion, Z_ion = 1.00794, 1
    for mat in ("silicate", "enstatite"):
        s = ds._get_composition_sputtering_setup(mat, a * 1e4)
        fit = s["bocchio_fitparams"]
        E_exec = fit.get("E_exec", 0.0)
        elems = s["elements"]

        r_ref = ds.average_yields_T((a, s["surface_energy"], s["Kparam"], s["rho_dust"],
                                     s["am_dust"], A_ion, s["an_dust"], Z_ion, Z_ion,
                                     fit, E_exec, T, 150, True, False, elems))
        r_phi = ds.average_yields_T_fixed_phi((a, s["surface_energy"], s["Kparam"], s["rho_dust"],
                                               s["am_dust"], A_ion, s["an_dust"], Z_ion,
                                               fit, E_exec, T, 150, True, 0.0, elems))
        E_sp = ds.threshold_energy(s["surface_energy"], s["am_dust"], A_ion)
        E_lu, Y_lu = ds._build_sputtering_yield_lookup(
            a, s["surface_energy"], s["Kparam"], s["rho_dust"],
            s["am_dust"], A_ion, s["an_dust"], Z_ion,
            fit, E_exec, True, E_sp, 1e7, nE_lookup=512, elements=elems)
        r_batch = ds.average_yields_T_phi_batch((a, s["surface_energy"], s["Kparam"], s["rho_dust"],
                                                 s["am_dust"], A_ion, s["an_dust"], Z_ion,
                                                 fit, E_exec, T, 150, True, np.array([0.0]),
                                                 E_lu, Y_lu, elems))[0]
        r_fc = ds.average_yields_T_fixed_charge((a, s["surface_energy"], s["Kparam"], s["rho_dust"],
                                                 s["am_dust"], A_ion, s["an_dust"], Z_ion, Z_ion,
                                                 fit, E_exec, T, 150, True, 0.0, elems))
        assert r_phi == pytest.approx(r_ref, rel=1e-6)
        assert r_fc == pytest.approx(r_ref, rel=1e-6)
        assert r_batch == pytest.approx(r_ref, rel=5e-3)

    # Iron through export_rates_T_phi: size_correction=True raises ValueError, False succeeds
    monkeypatch.setattr(ds, "_sputtering_output_dir", lambda: tmp_path)
    with pytest.raises(ValueError, match="Bocchio"):
        ds.export_rates_T_phi(
            1e5, 1e6, dust_type=None,
            ion_atomic_masses=[1.008], ion_atomic_numbers=[1],
            Zk_min=1, Zk_max=1, dustlabel="iron_test",
            composition="iron", grain_radius_micron=0.1,
            nT=3, nphi=3, nbins_v=32, do_size_correction=True,
        )
    res = ds.export_rates_T_phi(
        1e5, 1e6, dust_type=None,
        ion_atomic_masses=[1.008], ion_atomic_numbers=[1],
        Zk_min=1, Zk_max=1, dustlabel="iron_test",
        composition="iron", grain_radius_micron=0.1,
        nT=3, nphi=3, nbins_v=32, do_size_correction=False,
        phi_min=-10.0, phi_max=10.0,
    )
    assert res["rates"][0].shape == (3, 3)
    assert np.all(np.isfinite(res["rates"][0]))


def test_sputtering_rate_is_smooth_in_T_where_the_old_tail_cut_jumped():
    """<Y v>_T integrates from the threshold to 40 kT above it, limits that
    are continuous in T. The old top, halved until the Maxwellian fell below
    1e-25, made the rate jump (He at 3.7e4 K by +0.105 dex, H on 3.65 nm
    grains near 1.5e5 K by 0.006 dex). No sample may miss the cubic through
    its four neighbours by more than 1e-3."""
    from pycalima.gsd.sputtering import SOLAR_IONS
    from pycalima.models.dust_gas_collisions import dust_sputtering as ds

    a = 3.65e-7
    s = ds._get_composition_sputtering_setup("graphite", a * 1e4)
    for (A, Z, _x), T0 in ((SOLAR_IONS[1], 3.7e4), (SOLAR_IONS[0], 1.5e5)):
        y = np.log10([ds.average_yields_T((a, s["surface_energy"], s["Kparam"], s["rho_dust"],
                                            s["am_dust"], A, s["an_dust"], Z, Z,
                                            s["bocchio_fitparams"], s["bocchio_fitparams"]["E_exec"],
                                            T, 100, True, False))
                      for T in T0 * np.geomspace(0.9, 1.1, 41)])
        miss = np.abs(y[:-4] - 4 * y[1:-3] + 6 * y[2:-2] - 4 * y[3:-1] + y[4:]) / 6
        assert miss.max() < np.log10(1 + 1e-3)


def test_erosion_rate_default_velocity_sampling_is_converged():
    """The default nbins_v agrees with 4x as many nodes to 1e-3, next to the
    thresholds and far above them, from 1 nm to 10 um (the old grid, which
    spent most nodes below the threshold, was 16 % off at 100)."""
    import inspect

    from pycalima.gsd.sputtering import erosion_rate

    n = inspect.signature(erosion_rate).parameters["nbins_v"].default
    a = np.geomspace(1e-7, 1e-3, 3)
    for material in ("graphite", "silicate"):
        for T in (3e4, 1e5, 1e9):
            got = erosion_rate(material, T, 1.0, a_lo=1e-7, a_hi=1e-3, n_a=3)(a)
            ref = erosion_rate(material, T, 1.0, a_lo=1e-7, a_hi=1e-3, n_a=3, nbins_v=4 * n)(a)
            np.testing.assert_allclose(got, ref, rtol=1e-3)


# ---------------------------------------------------------------------------
# gas-grain exchange
# ---------------------------------------------------------------------------

def _carbon_box(T_d, nH=1e10, dust_frac=0.99, nucleation=False, a0=1e-5, bpd=8):
    from pycalima.gsd.exchange import Population
    from pycalima.models.dust_radiation.sublimation_kinetics import get_sublimation_model

    model = get_sublimation_model("graphite", "GD89")
    pop = Population.empty(model, 3e-8, 1e-3, bpd, T_d=T_d, nucleation=nucleation)
    n_C = 10 ** -3.44 * nH
    if dust_frac > 0:
        a = pop.grid.a_centres
        w = np.exp(-np.log(a / a0) ** 2 / (2 * 0.15 ** 2))
        pop.M = w / w.sum() * dust_frac * n_C * 12.011 * 1.66053906660e-24
        pop.N = pop.M / pop.grid.mass(a)
    return pop, {"C": (1 - dust_frac) * n_C}, n_C


def test_closed_box_relaxes_to_the_saturated_density_conserving_carbon():
    from pycalima.gsd.exchange import exchange_step
    from pycalima.models.dust_radiation import dust_sublimation as ds

    pop, gas, n_C = _carbon_box(1700.0)
    total = gas["C"] + pop.key_atoms()
    for _ in range(25):
        exchange_step([pop], gas, 1e4, 1e7)
        assert gas["C"] + pop.key_atoms() == pytest.approx(total, rel=1e-13)
    n_sat = float(ds.saturated_key_density(pop.model, 1e-5, 1700.0, 1e4))
    assert gas["C"] == pytest.approx(n_sat, rel=0.01)


def test_accretion_that_empties_the_gas_conserves_carbon_to_round_off():
    """Cold grains in a PDR-like cell take up all the gas carbon. Once the gas left at equilibrium falls below the
    implicit solve's tolerance (rtol x total), the root could land where the dust exceeds the total. The gas was then
    clamped at 0, creating up to rtol x total of carbon (4.6e-10 here). The step now takes the root's side where the
    dust stays within the total: carbon is conserved to round-off, and the gas stays >= 0 without a clamp."""
    from pycalima.gsd.carbon import CarbonLayout
    from pycalima.gsd.exchange import Population, exchange_step
    from pycalima.gsd.materials import get_material

    grid = CarbonLayout().grid()
    a = grid.a_centres
    m = np.sqrt(grid.m_edges[:-1] * grid.m_edges[1:])
    N = a ** -2.5
    N *= 0.005 * 1.4 * 1.6735575e-24 * 5e4 / np.sum(N * m)
    pop = Population(get_material("themis_ac").sublimation_model(), grid, N, N * m, np.full(grid.n_bins, 20.0),
                     nucleation=False)
    ref = Population(pop.model, grid, pop.N.copy(), pop.M.copy(), pop.T_d.copy(), nucleation=False)
    gas, gas_ref = {"C": 1e-4 * 5e4}, {"C": 1e-4 * 5e4}
    total = gas["C"] + pop.key_atoms()
    for _ in range(8):
        exchange_step([pop], gas, 600.0, 0.5e6 * 3.15576e7)
        exchange_step([ref], gas_ref, 600.0, 0.5e6 * 3.15576e7, rtol=1e-13)
        assert gas["C"] >= 0.0
        assert abs(gas["C"] + pop.key_atoms() - total) <= 1e-14 * total
        # the gas is within the tolerance of the solution, not left ~(1 + k dt) rtol total too high
        assert abs(gas["C"] - gas_ref["C"]) <= 2e-10 * total
    assert gas["C"] < 1e-9 * total                                  # the gas has been taken up


def test_above_saturation_all_dust_evaporates():
    from pycalima.gsd.exchange import exchange_step

    pop, gas, n_C = _carbon_box(2100.0)
    for _ in range(5):
        exchange_step([pop], gas, 1e4, 1e8)
    assert pop.M.sum() < 1e-10 * n_C * 12.011 * 1.66053906660e-24
    assert gas["C"] == pytest.approx(n_C, rel=1e-10)


def test_one_huge_step_is_stable_and_positive():
    """The gas is implicit: a step 1e4 times the relaxation time neither goes
    negative nor overshoots saturation."""
    from pycalima.gsd.exchange import exchange_step
    from pycalima.models.dust_radiation import dust_sublimation as ds

    pop, gas, n_C = _carbon_box(1700.0, dust_frac=0.5)
    exchange_step([pop], gas, 1e4, 1e12)
    n_sat = float(ds.saturated_key_density(pop.model, 1e-5, 1700.0, 1e4))
    assert 0.0 < gas["C"] < 2 * n_sat
    assert np.all(pop.N >= 0) and np.all(pop.M >= 0)


def test_dust_nucleates_from_pure_gas_and_grows():
    """No initial dust: at n_H = 1e10 and 1400 K clusters nucleate, grow and
    lock up the carbon down to the saturated density."""
    from pycalima.gsd.exchange import exchange_step

    pop, gas, n_C = _carbon_box(1400.0, dust_frac=0.0, nucleation=True)
    total = gas["C"]
    for _ in range(30):
        exchange_step([pop], gas, 1e4, 3e5)
    assert gas["C"] + pop.key_atoms() == pytest.approx(total, rel=1e-12)
    assert pop.key_atoms() > 0.9 * total
    assert pop.N.sum() > 0


def test_ostwald_ripening_follows_wagner():
    """Interface-limited (Wagner 1961) ripening: with the Kelvin term,
    da/dt = K (1/a* - 1/a) for a >> c, K = V J_bulk c, c = theta (3V/4pi)^1/3 / T.
    Started on the self-similar distribution P(rho) ~ rho (2-rho)^-5
    exp(-3 rho/(2-rho)), rho = a/a*, it must stay on it: a*^2 = K t / 2 and
    abar = (8/9) a*. a* is read from the gas, a* = c / ln(n / n_inf)."""
    from pycalima.gsd.exchange import Population, exchange_step
    from pycalima.models.dust_radiation import dust_sublimation as ds
    from pycalima.models.dust_radiation.sublimation_kinetics import get_sublimation_model

    T = 1800.0
    m = get_sublimation_model("graphite", "GD89")
    V = m.unit_volume_cm3
    c = m.theta * (3 * V / (4 * np.pi)) ** (1 / 3) / T
    K = V * float(m.flux(T)) * c
    pop = Population.empty(m, 3e-8, 3e-2, 20, T_d=T, nucleation=False)
    g, s0 = pop.grid, 50 * c
    N, M = np.zeros(g.n_bins), np.zeros(g.n_bins)
    for i in range(g.n_bins):
        a = np.linspace(g.a_edges[i], g.a_edges[i + 1], 801)
        r = np.clip(a / s0, 0, 2 - 1e-12)
        f = np.where(a / s0 < 2, r * (2 - r) ** -5.0 * np.exp(-3 * r / (2 - r)), 0.0)
        N[i], M[i] = np.trapezoid(f, a), np.trapezoid(f * g.mass(a), a)
    keep = N > 1e-14 * N.sum()
    scale = 0.95 * 10 ** -3.44 * 1e10 * 12.011 * 1.66053906660e-24 / M.sum()
    pop.N, pop.M = np.where(keep, N, 0.0) * scale, np.where(keep, M, 0.0) * scale
    n_inf = float(ds.saturated_key_density(m, 1.0, T, T))
    gas = {"C": n_inf * np.exp(c / s0)}

    t_r, t, dt = s0 ** 2 / K, 0.0, 1e-3 * s0 ** 2 / K
    while t < 10 * t_r:                                  # a* grows sqrt(6)-fold
        exchange_step([pop], gas, T, dt)
        t += dt
        dt = max(0.02 * t, 1e-3 * t_r)
    a_star = c / np.log(gas["C"] / n_inf)
    assert a_star == pytest.approx(np.sqrt(K * (t + 2 * t_r) / 2), rel=0.01)
    prof = BinProfile(g, pop.N, pop.M)
    a1 = sum(prof.moment(i, 1, 1.0, prof.uR) * prof.aL[i] for i in np.nonzero(pop.N)[0])
    assert a1 / pop.N.sum() / a_star == pytest.approx(8 / 9, rel=0.01)


def _nk13_carbon():
    """Nozawa et al. (2003) carbon as used by Nozawa & Kozasa (2013): the N03
    dataset with sticking s = 1 and a0 = 1.281 A per atom."""
    from dataclasses import replace

    from pycalima.models.dust_radiation.sublimation_kinetics import get_sublimation_model

    m = get_sublimation_model("graphite", "N03")
    rho = 12.011 * 1.66053906660e-24 / (4 * np.pi / 3 * 1.281e-8 ** 3)
    return replace(m, channels=(replace(m.channels[0], alpha0=1.0),), density_gcm3=rho)


@pytest.mark.parametrize("kelvin", [True, False])
def test_nucleation_in_expanding_gas_reproduces_nozawa_kozasa_2013(kelvin):
    """NK13 (ApJ 776, 24) s. 4: gas expanding homologously, c ~ t^-3 and
    T = T0 (t/t0)^-3(gamma-1), t0 = 300 d at ln S = 0. For c10 = 1e7 cm^-3,
    gamma = 1.25 (Lambda_on = 609) their eq. 64 gives a_ave = 0.00936 um, their
    steady model 0.00997 um and their non-steady cluster model f_con = 1.
    Through the solver (exchange steps + dilution), with and without the
    Kelvin term in growth, a_ave must land within 5% of the steady model."""
    from scipy.optimize import brentq

    from pycalima.gsd.exchange import Population, exchange_step

    model = _nk13_carbon()
    c10, gamma, t0 = 1e7, 1.25, 300 * 86400.0
    lnS = lambda c, T: 8.64726e4 / T - 19.0422 + np.log(c * 1.380649e-16 * T / 1e6)
    T0 = brentq(lambda T: lnS(c10, T), 300.0, 1e4)
    pop = Population.empty(model, 0.9e-8, 1e-3, 10, T_d=T0, kelvin=kelvin)
    gas, t = {"C": c10}, t0
    while t < 20 * t0:
        dt = 4e-3 * t
        d = (t / (t + dt)) ** 3
        t += dt
        pop.N, pop.M, gas["C"] = pop.N * d, pop.M * d, gas["C"] * d
        pop.overflow_N *= d
        pop.overflow_M *= d
        T = T0 * (t / t0) ** (-3 * (gamma - 1))
        pop.T_d = np.full(pop.grid.n_bins, T)
        exchange_step([pop], gas, T, dt)
    f_con = pop.key_atoms() / (c10 * (t / t0) ** -3)
    a_ave = (pop.M.sum() / pop.N.sum() / (4 / 3 * np.pi * model.density_gcm3)) ** (1 / 3)
    assert f_con == pytest.approx(1.0, abs=1e-3)
    assert a_ave * 1e4 == pytest.approx(0.00997, rel=0.05)


# ---------------------------------------------------------------------------
# coagulation (Smoluchowski analytic solutions)
# ---------------------------------------------------------------------------

def _exponential_bins(grid, N0, m0):
    """Exact bin integrals of n(m) = N0/m0 exp(-m/m0)."""
    me = grid.m_edges
    N = N0 * (np.exp(-me[:-1] / m0) - np.exp(-me[1:] / m0))
    M = N0 * ((me[:-1] + m0) * np.exp(-me[:-1] / m0) - (me[1:] + m0) * np.exp(-me[1:] / m0))
    return N, M


def test_constant_kernel_coagulation_matches_the_exact_solution():
    """K = K0, exponential start: n stays exponential, N = N0/(1+tau) and
    mean mass m0 (1+tau), tau = K0 N0 t / 2. Mass is conserved to round-off."""
    from pycalima.gsd.coagulation import coagulate

    g = MassGrid.from_radii(1e-7, 1e-3, 10, 1.0)
    m0, K0 = g.mass(3e-6), 1e-10
    N, M = _exponential_bins(g, 1.0, m0)
    tau = 10.0
    N1, M1, oN, oM, _ = coagulate(g, N, M, lambda a, b: np.full(np.broadcast(a, b).shape, K0),
                                  2 * tau / K0)
    assert M1.sum() + oM == pytest.approx(M.sum(), rel=1e-13)
    assert N1.sum() == pytest.approx(1.0 / (1 + tau), rel=1e-4)
    Ne, _ = _exponential_bins(g, 1.0 / (1 + tau), m0 * (1 + tau))
    assert np.abs(N1 - Ne).sum() / Ne.sum() < 0.01


def test_additive_and_multiplicative_kernels_follow_their_number_laws():
    """K = B (m + m'): N = N0 exp(-B M t). K = B m m' before gelation:
    N = N0 - B M^2 t / 2 (gelation at B M2 t = 1, M2 = 2 m0 M here)."""
    from pycalima.gsd.coagulation import coagulate

    g = MassGrid.from_radii(1e-7, 1e-2, 10, 1.0)
    m0 = g.mass(3e-6)
    N, M = _exponential_bins(g, 1.0, m0)
    Mt = M.sum()
    B = 1e-10 / m0
    N1, M1, *_ = coagulate(g, N, M, lambda a, b: B * (a + b), 2.0 / (B * Mt))
    assert M1.sum() == pytest.approx(Mt, rel=1e-13)
    assert N1.sum() == pytest.approx(N.sum() * np.exp(-2.0), rel=1e-4)
    B = 1e-10 / m0 ** 2
    t = 0.8 / (2 * B * m0 * Mt)
    N1, M1, *_ = coagulate(g, N, M, lambda a, b: B * a * b, t)
    assert M1.sum() == pytest.approx(Mt, rel=1e-13)
    assert N1.sum() == pytest.approx(N.sum() - 0.5 * B * Mt ** 2 * t, rel=1e-4)


class _FullShatter:
    """Every collision shatters both grains into a^-alpha fragments on
    [a_hi/30, a_hi], with a_hi fixed."""

    def __init__(self, K, a_hi, alpha=3.3, collector="smallest"):
        self.K, self.a_hi, self.alpha_f, self.collector = K, a_hi, alpha, collector

    def channels(self, a, m):
        from pycalima.gsd.collisions import Channel

        P = m.size
        K = np.full((P, P), self.K)
        hi = np.full((P, P), self.a_hi)
        return [Channel(K, frag1=m[:, None] + 0 * m[None, :], a_hi1=hi, a_lo1=hi / 30,
                        frag2=m[None, :] + 0 * m[:, None], a_hi2=hi, a_lo2=hi / 30)]


@pytest.mark.parametrize("collector", ["smallest", "remove"])
def test_fragments_are_deposited_with_the_exact_power_law(collector):
    """One bin of grains shattering into a^-3.3 fragments spanning ~15 bins
    and the bottom edge: per-bin fragment number and mass equal the
    power-law integrals; mass below the grid goes to the collector."""
    from pycalima.gsd.collisions import _terms

    g = MassGrid.from_radii(1e-7, 1e-4, 10, RHO)
    N = np.zeros(g.n_bins)
    M = np.zeros(g.n_bins)
    k = g.bin_of_radius(5e-5)
    N[k] = 2.0
    M[k] = 2.0 * g.mass(5e-5)
    a_hi, alpha = 2e-6, 3.3
    model = _FullShatter(1e-9, a_hi, alpha, collector)
    F, L, H = _terms(g, N, M, model)
    rate = 0.5 * 1e-9 * N[k] ** 2                      # collisions per cm^3 s
    mfrag = rate * 2 * g.mass(5e-5)                    # nodes sit at one mass
    lo = a_hi / 30
    ipow = lambda e, x1, x2: (x2 ** (e + 1) - x1 ** (e + 1)) / (e + 1)
    norm = ipow(3 - alpha, lo, a_hi)
    a_e = g.a_edges
    for j in range(g.n_bins):
        x1, x2 = max(lo, a_e[j]), min(a_hi, a_e[j + 1])
        if j == k or x2 <= x1:
            continue
        dm = mfrag * ipow(3 - alpha, x1, x2) / norm
        dn = mfrag * ipow(-alpha, x1, x2) / norm / (4 / 3 * np.pi * RHO)
        if j == 0 and collector == "smallest":
            below = mfrag * ipow(3 - alpha, lo, a_e[0]) / norm
            dm += below
            dn += below / g.m_edges[0]
        assert F[j, k] == pytest.approx(dm, rel=1e-10)
        assert H[j, k] == pytest.approx(dn, rel=1e-10)
    below = mfrag * ipow(3 - alpha, lo, a_e[0]) / norm
    assert F[g.n_bins + 1, k] == pytest.approx(below if collector == "remove" else 0.0, abs=1e-30)
    assert F[:, k].sum() == pytest.approx(mfrag, rel=1e-12)
    assert L[k] == pytest.approx(2 * rate, rel=1e-12)


def test_shattering_conserves_mass_into_the_collector_and_sink():
    """Integrated over many collision times: grid + sink mass is constant
    to round-off; with collector 'smallest' nothing leaves the grid."""
    from pycalima.gsd.collisions import collide

    g = MassGrid.from_radii(1e-7, 1e-4, 10, RHO)
    N, M = _lognormal(g, a0=3e-5, sig=0.2)
    for collector in ("smallest", "remove"):
        r = collide(g, N, M, _FullShatter(1.0 / N.sum(), 2e-6, 3.3, collector), 2.0)
        assert r["M"].sum() + r["sink_M"] == pytest.approx(M.sum(), rel=1e-12)
        assert np.all(r["N"] >= 0) and np.all(r["M"] >= 0)
        if collector == "smallest":
            assert r["sink_M"] == 0.0
        else:
            assert r["sink_M"] > 0.0


@pytest.mark.parametrize("entries", [{1: 0.1, 2: 0.2, 4: -0.3}, {1: 0.3, 3: -0.1, 4: -0.2}])
def test_full_bin_fragment_deposits_stop_at_the_fragments_last_bin(entries):
    """``_finish``: a donor's difference-array sum is exactly zero past its last entry, so the bins above its
    fragments receive nothing. Its round-off residual there (+5.6e-17 and -2.8e-17 for these entries) must not
    leak into them: a positive one makes ghost grains in empty bins, a negative one a negative flow."""
    from pycalima.gsd.collisions import _finish

    nb = 8
    D = np.zeros((nb + 1, nb))
    for j, v in entries.items():
        D[j, 0] = v
    assert np.cumsum(D[:, 0])[4] != 0.0          # the residual the test is about
    GM, GN = np.geomspace(1.0, 1e6, nb + 1), np.geomspace(1.0, 1e2, nb + 1)
    F, H = np.zeros((nb + 2, nb + 2)), np.zeros((nb + 1, nb))
    _finish(F, H, D, GM, GN, 2.0, 1.0, 1.0)
    assert np.all(F[4:, 0] == 0.0) and np.all(H[4:, 0] == 0.0)
    assert np.all(F[1:4, 0] > 0.0) and np.all(H[1:4, 0] > 0.0)


# ---------------------------------------------------------------------------
# shattering
# ---------------------------------------------------------------------------

class _SelfSimilarCascade:
    """Constant v and Q*_D, KT10 ejecta from the larger grain (target),
    projectile shattered, fragments a^-alpha up to (f/2)^(1/3) a_t: a
    collision outcome that depends only on the mass ratio."""

    collector = "remove"

    def __init__(self, alpha, v=1e5, Q=1e9):
        self.alpha_f, self.v, self.Q = alpha, v, Q

    def channels(self, a, m):
        from pycalima.gsd.collisions import Channel

        A1, A2 = np.meshgrid(a, a, indexing="ij")
        M1, M2 = np.meshgrid(m, m, indexing="ij")
        big = M1 >= M2
        mt, mp, at = np.where(big, M1, M2), np.where(big, M2, M1), np.where(big, A1, A2)
        K = np.pi * (A1 + A2) ** 2 * self.v
        phi = 0.5 * mt * mp / (mt + mp) * self.v ** 2 / (mt * self.Q)
        mej = phi / (1 + phi) * mt
        ahi = (0.5 * np.minimum((mej + mp) / mt, 1.0)) ** (1 / 3) * at
        # target remnant and all fragments as one product set (attribution
        # to the two donors is by mass in the operator anyway)
        return [Channel(K, rem1=mt - mej, frag1=mej + mp, a_hi1=ahi, a_lo1=ahi / 100)]


@pytest.mark.parametrize("alpha_f", [2.5, 3.5])
def test_collisional_cascade_reaches_the_dohnanyi_slope(alpha_f):
    """Mass fed at the top of a self-similar cascade (constant v, Q*_D) and
    removed below the grid: the steady state is dN/da ~ a^-3.5 whatever the
    fragment law (Dohnanyi 1969; Tanaka, Inaba & Nakazawa 1996)."""
    from pycalima.gsd.collisions import collide

    g = MassGrid.from_radii(1e-6, 1e-2, 6, 3.0)
    top = g.n_bins - 2
    sN, sM = np.zeros(g.n_bins), np.zeros(g.n_bins)
    sM[top] = 1e-25
    sN[top] = sM[top] / g.m_centres[top]
    N, M = sN * 1e5, sM * 1e5
    model = _SelfSimilarCascade(alpha_f)
    t, dt = 0.0, 1e6
    while t < 3e11:
        # the cascade is stiff (net loss ~100 per call's dt): errmax 0.1 is within
        # 3 % of a tight reference (LSODA, 2026-11) in ~1600 steps
        r = collide(g, N, M, model, dt, errmax=1e-1, source=(sN, sM))
        N, M = r["N"], r["M"]
        t += dt
        dt *= 1.1
    a = g.a_centres
    sel = (a > 1e-5) & (a < 1e-3)
    slope = np.polyfit(np.log(a[sel]), np.log(N[sel] / np.diff(g.a_edges)[sel]), 1)[0]
    assert slope == pytest.approx(-3.5, abs=0.03)


def test_kt10_ejecta_reproduce_the_hk13_worked_example():
    """HK13 s. 3: carbon, a1 = 0.3 um hit by a2 = 0.03 um at 20 km/s:
    phi = 0.22 and M_ej / m1 = 0.18."""
    from pycalima.gsd.shattering import GRAPHITE, ejected_mass

    m = lambda a: 4 / 3 * np.pi * a ** 3 * GRAPHITE.rho
    assert ejected_mass(GRAPHITE, m(3e-5), m(3e-6), 2e6) / m(3e-5) == pytest.approx(0.18, abs=0.005)


def test_small_grain_production_scales_with_P1_t():
    """Cratering mass ~ 1/P1, so runs with equal P1/t give the same small
    grains (HK13 Fig. 7). MRN silicate in the WIM, v = 20 km/s above
    0.1 um (HK13 Model H), KT10 ejecta; mass is conserved with the sink.
    HK13 find n(a) within a factor 3; away from the removal edge it is 25%."""
    from dataclasses import replace

    from pycalima.gsd.collisions import collide
    from pycalima.gsd.shattering import SILICATE, GrainCollisions, hy09_directions

    g = MassGrid.from_radii(3e-8, 3e-4, 5, SILICATE.rho)
    a_e = g.a_edges
    N, M = np.zeros(g.n_bins), np.zeros(g.n_bins)
    for i in range(g.n_bins):
        x1, x2 = max(5e-7, a_e[i]), min(2.5e-5, a_e[i + 1])
        if x2 > x1:
            N[i] = (x1 ** -2.5 - x2 ** -2.5) / 2.5
            M[i] = 4 / 3 * np.pi * SILICATE.rho * (x2 ** 0.5 - x1 ** 0.5) / 0.5
    scale = 4e-3 * 1.4 * 1.6735e-24 / M.sum()
    N, M = N * scale, M * scale
    # HK13's step, smoothed over ~10% in a: a node sitting on a discontinuous
    # velocity law makes the rates jump and the step control chatter
    vel = hy09_directions(lambda a: 1e6 * (1 + np.tanh(np.log(np.asarray(a) / 1e-5) / 0.1)))
    myr = 3.156e13
    out = []
    for P1, t in ((3e11, 10.0), (1e11, 10.0 / 3)):
        model = GrainCollisions(replace(SILICATE, P1=P1), vel, law="KT10")
        r = collide(g, N, M, model, t * myr, errmax=1e-2)
        assert r["M"].sum() + r["sink_M"] == pytest.approx(M.sum(), rel=1e-12)
        out.append(r["N"])
    small = (g.a_centres < 3e-6) & (out[0] > 0)
    ratio = out[1][small] / out[0][small]
    assert np.all((ratio > 1 / 3) & (ratio < 3.0))       # HK13: within a factor 3
    mid = (g.a_centres > 3e-7) & (g.a_centres < 3e-6)    # away from the removal edge
    assert np.all(np.abs(out[1][mid] / out[0][mid] - 1) < 0.25)
    gained = (out[0][g.a_centres < 3e-7] * g.m_centres[g.a_centres < 3e-7]).sum()
    assert gained > 0.03 * M.sum()                      # small grains are produced


# ---------------------------------------------------------------------------
# continuous relative velocities (Ormel & Cuzzi 2007 + skewed Maxwellian)
# ---------------------------------------------------------------------------

def test_collision_flux_above_a_speed_matches_quadrature():
    """C(u; s) and the mean speed of the skewed Maxwellian (Guillet+20 App.
    C), including s -> 0 and the deep tail."""
    from scipy.integrate import quad

    from pycalima.gsd.velocities import flux_above, log_flux_above, mean_speed_normalised

    def flux_density(v, s):
        if s < 1e-8:
            return 4 / np.sqrt(np.pi) * v ** 3 * np.exp(-v ** 2)
        return v ** 2 / (np.sqrt(np.pi) * s) * (np.exp(-(v - s) ** 2) - np.exp(-(v + s) ** 2))

    for s in (0.0, 1e-3, 0.7, 5.0, 50.0):
        lo, hi = max(0.0, s - 30), s + 30
        pts = [s] if s > lo else None
        tot = quad(flux_density, lo, hi, args=(s,), points=pts, limit=400, epsrel=1e-13)[0]
        assert float(mean_speed_normalised(s)) == pytest.approx(tot, rel=1e-10)
        for u in (lo, s + 0.5, s + 3.0):
            num = quad(flux_density, u, hi, args=(s,), points=[s] if u < s else None,
                       limit=400, epsabs=0, epsrel=1e-12)[0]
            assert float(flux_above(u, s)) == pytest.approx(num / tot, rel=1e-7)
    assert float(log_flux_above(20.0, 0.0)) == pytest.approx(np.log(401.0) - 400.0, rel=1e-12)


def test_flux_quantiles_invert_the_collision_flux():
    from pycalima.gsd.velocities import flux_quantile, log_flux_above

    rng = np.random.default_rng(1)
    s = np.concatenate([np.zeros(200), 10 ** rng.uniform(-4, 2.9, 2000)])
    y = np.exp(rng.uniform(np.log(1e-6), np.log(250), s.size))
    u = flux_quantile(s, y)
    lo, hi = np.zeros_like(u), s + 40.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        up = -log_flux_above(mid, s) < y
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    ref = 0.5 * (lo + hi)
    assert np.max(np.abs(u - ref) / np.maximum(ref, 1e-3)) < 2e-3


def _wim_velocity(**kw):
    from pycalima.gsd.velocities import RelativeVelocity

    return RelativeVelocity(T=8000.0, n_H=1.0, mu=1.4, v_turb=1e6, L=100 * 3.086e18, **kw)


def test_relative_velocity_reproduces_the_turbulent_coagulation_kernel():
    """Without thresholds the summed collision rate is sigma <v> with the rms
    speed of a Brownian + full OC07 kernel built from ``grain_motion`` directly
    (the turbulent coagulation kernel of the one-zone collapse model, now in its
    own project)."""
    from pycalima.gsd import grain_motion as cvel

    rv = _wim_velocity()
    a = np.geomspace(1e-7, 1e-4, 30)
    m = 4 / 3 * np.pi * a ** 3 * 3.3
    dV, mu = rv.pair_statistics(a, m, 3.3)
    t_s = cvel.epstein_stopping_time(a, 3.3, rv.T, rv.rho_gas, rv.mu)
    ref = np.sqrt(cvel.brownian_rms(rv.T, m) ** 2
                  + cvel.ormel_cuzzi_dv(t_s, rv.v_turb, rv.tau_L, rv.tau_eta) ** 2)
    np.testing.assert_allclose(dV, ref, rtol=1e-12)
    assert np.all(mu == 0)
    v_mean, c, v_q = rv.collision_speeds(dV, mu, 0.0, 4)
    np.testing.assert_allclose(v_mean, cvel.mean_collision_speed(dV, np.inf), rtol=1e-12)
    np.testing.assert_allclose(c, 1.0)


def test_shattering_rates_are_the_flux_above_threshold_and_continuous():
    """The shattering channels carry sigma <v> C(v_shat) in equal parts at
    speeds above v_shat, and the total rate varies smoothly with the gas
    state (no thresholds switching at the nodes)."""
    from pycalima.gsd.shattering import GrainCollisions, SILICATE

    a = np.geomspace(1e-7, 1e-4, 24)
    m = 4 / 3 * np.pi * a ** 3 * SILICATE.rho
    totals = []
    for T in np.linspace(7000.0, 9000.0, 41):
        rv = _wim_velocity()
        rv.T = T
        model = GrainCollisions("silicate", rv, n_speed=4, table_ppd=None)
        ch = model.channels(a, m)
        dV, mu = rv.pair_statistics(a, m, SILICATE.rho)
        v_mean, c, v_q = rv.collision_speeds(dV, mu, SILICATE.v_shat, 4)
        K = sum(c_.K for c_ in ch)
        sig = np.pi * (a[:, None] + a[None, :]) ** 2
        np.testing.assert_allclose(K, sig * v_mean * c, rtol=1e-12)
        assert np.all(v_q[:, c > 1e-12] > SILICATE.v_shat * (1 - 2e-3))
        totals.append(K.sum())
    d2 = np.diff(np.log(totals), 2)
    assert np.max(np.abs(d2)) < 1e-3          # smooth: no jumps in the second difference


def test_turbulent_shattering_and_sticking_run_smoothly_and_conserve_mass():
    """MRN silicate in the WIM with Ormel & Cuzzi velocities (v_turb = 10
    km/s, L = 100 pc): large grains are shattered into small ones in 10 Myr
    with few sub-steps, and grid + sink mass is conserved."""
    from pycalima.gsd.collisions import collide
    from pycalima.gsd.shattering import SILICATE, GrainCollisions

    g = MassGrid.from_radii(3e-8, 3e-4, 5, SILICATE.rho)
    a_e = g.a_edges
    N, M = np.zeros(g.n_bins), np.zeros(g.n_bins)
    for i in range(g.n_bins):
        x1, x2 = max(5e-7, a_e[i]), min(2.5e-5, a_e[i + 1])
        if x2 > x1:
            N[i] = (x1 ** -2.5 - x2 ** -2.5) / 2.5
            M[i] = 4 / 3 * np.pi * SILICATE.rho * (x2 ** 0.5 - x1 ** 0.5) / 0.5
    scale = 4e-3 * 1.4 * 1.6735e-24 / M.sum()
    N, M = N * scale, M * scale
    model = GrainCollisions("silicate", _wim_velocity(), coagulation=True)
    r = collide(g, N, M, model, 10 * 3.156e13, errmax=1e-2)
    assert r["M"].sum() + r["sink_M"] == pytest.approx(M.sum(), rel=1e-12)
    assert r["n_steps"] < 200
    small = g.a_centres < 5e-7
    assert (r["M"][small].sum() + r["sink_M"]) > 0.01 * M.sum()


@pytest.mark.parametrize("n_bins", [2, 4, 8])
def test_collisions_conserve_mass_on_coarse_grids(n_bins):
    """A few bins between 0.45 nm and 1 um (eta up to ~1e5), fragments down
    to the grid edge: grid + overflow + sink mass is conserved and the step
    count stays small. In wide bins a node lies far from the centre of its
    interval, and remnant segments centred on it used to reach m <= 0:
    negative deposits that the Patankar solve clipped into new mass."""
    from pycalima.gsd.collisions import collide
    from pycalima.gsd.shattering import SILICATE, GrainCollisions

    m_lo, m_hi = 4 / 3 * np.pi * SILICATE.rho * np.array([4.5e-8, 1e-4]) ** 3
    g = MassGrid(np.geomspace(m_lo, m_hi, n_bins + 1), SILICATE.rho)
    a_e = g.a_edges
    N, M = np.zeros(g.n_bins), np.zeros(g.n_bins)
    for i in range(g.n_bins):
        x1, x2 = max(5e-7, a_e[i]), min(2.5e-5, a_e[i + 1])
        if x2 > x1:
            N[i] = (x1 ** -2.5 - x2 ** -2.5) / 2.5
            M[i] = 4 / 3 * np.pi * SILICATE.rho * (x2 ** 0.5 - x1 ** 0.5) / 0.5
    scale = 4e-3 * 1.4 * 1.6735e-24 / M.sum()
    N, M = N * scale, M * scale
    model = GrainCollisions("silicate", _wim_velocity(), coagulation=True, a_frag_min=4.5e-8)
    r = collide(g, N, M, model, 3.156e12, errmax=1e-3)
    assert r["M"].sum() + r["overflow_M"] + r["sink_M"] == pytest.approx(M.sum(), rel=1e-12)
    assert np.all(r["N"] >= 0) and r["n_steps"] < 400


@pytest.mark.parametrize("n_bins", [4, 8, 32])
def test_sticking_never_moves_mass_to_smaller_bins(n_bins):
    """Merging grains only grows them: the mass in bins >= k cannot fall for
    any k. On coarse grids it did, because products were spread symmetrically
    about a node that sits far from the centre of its wide interval, so part
    of every merger with a tiny grain landed in the bin below; deposits now
    stay inside the image of the parents' node intervals."""
    from pycalima.gsd.collisions import collide
    from pycalima.gsd.shattering import GRAPHITE, GrainCollisions
    from pycalima.gsd.velocities import RelativeVelocity

    m_lo, m_hi = 4 / 3 * np.pi * GRAPHITE.rho * np.array([3.5e-8, 1e-4]) ** 3
    g = MassGrid(np.geomspace(m_lo, m_hi, n_bins + 1), GRAPHITE.rho)
    a_e = g.a_edges
    N, M = np.zeros(g.n_bins), np.zeros(g.n_bins)
    for i in range(g.n_bins):
        x1, x2 = max(3.5e-8, a_e[i]), min(2.5e-5, a_e[i + 1])
        if x2 > x1:
            N[i] = (x1 ** -2.5 - x2 ** -2.5) / 2.5
            M[i] = 4 / 3 * np.pi * GRAPHITE.rho * (x2 ** 0.5 - x1 ** 0.5) / 0.5
    scale = 1e-3 * 1.4 * 1.6735e-24 * 1e4 / M.sum()
    N, M = N * scale, M * scale
    rv = RelativeVelocity(T=10.0, n_H=1e4, mu=1.4, v_turb=1.5e5, L=3.086e18)
    model = GrainCollisions("graphite", rv, coagulation=True, v_shat=1e30, a_frag_min=3.5e-8)
    r = collide(g, N, M, model, 3.156e12, errmax=1e-3)
    above0 = np.cumsum(M[::-1])[::-1]
    above1 = np.cumsum(r["M"][::-1])[::-1] + r["overflow_M"]
    assert np.all(above1 >= above0 * (1 - 1e-12))
    assert np.any(above1[1:] > above0[1:] * (1 + 1e-6))  # and mass did move up


# ---------------------------------------------------------------------------
# charging
# ---------------------------------------------------------------------------

PC_CM = 3.086e18


def _agn_photons(L_bol, r_pc, xray=True):
    from pycalima.gsd.charging import PhotonGroups, xray_power_law
    from pycalima.models.dust_radiation.agn_hot_dust import AGNIllumination

    agn = AGNIllumination(L_bol, law="isotropic")
    ph = PhotonGroups.from_flux_lambda(agn.lam_cm, agn.flux(r_pc * PC_CM))
    if xray:
        E, nE = xray_power_law(r_pc * PC_CM, L_bol / 30.0)
        ph = ph + PhotonGroups.from_photon_density(E, nE)
    return ph


def test_charging_table_cache_key_follows_the_physics(isolated_env, monkeypatch):
    """A cached table's name carries ``physics_hash``, the bytes of the charge modules and of their bundled data, so a
    change to the physics builds a new table rather than reading a stale one (until 2026-11-25 the key held only the
    groups and U_GRID, and shared caches held tables of different physics under one name)."""
    from pycalima.gsd import charging as C

    h = C.physics_hash()
    p = C._table_path("silicate", 1e-6, C.AGN_GROUP_L0, C.AGN_GROUP_L1)
    assert len(h) == 10 and f"_{h}_" in p.name
    try:
        monkeypatch.setattr(C, "PHYSICS_MODULES", C.PHYSICS_MODULES[:-1])          # other code: another key
        C.physics_hash.cache_clear()
        q = C._table_path("silicate", 1e-6, C.AGN_GROUP_L0, C.AGN_GROUP_L1)
        assert C.physics_hash() != h and q != p and q.parent == p.parent
    finally:
        monkeypatch.undo()
        C.physics_hash.cache_clear()
    assert C.physics_hash() == h


@pytest.fixture(scope="module")
def silicate_charging():
    from pycalima.gsd.charging import ChargingModel

    return ChargingModel("silicate", np.geomspace(3e-8, 1e-4, 7))


def test_agn_ionising_photon_density_matches_published_seds():
    """n(>13.6 eV) = 2.0e6 (WDB06 eq. 34) - 2.6e6 (TIK20 eq. 2) L45 (r/pc)^-2."""
    ph = _agn_photons(1e45, 1.0, xray=False)
    n_ion = ph.N[ph.L0 >= 13.6].sum()
    assert 1.8e6 < n_ion < 3.0e6


def test_charge_state_reproduces_the_group_solver(silicate_charging):
    """Per radius the state is RAMSES-CALIMA's solve (LG5 by default); the charge points keep
    <Z> and sigma, and the ion factor is <J~> over the exact P(Z)."""
    from pycalima.models.dust_charge.shared_physics import DS87_J_function_vec

    ph = _agn_photons(1e46, 3.0)
    st = silicate_charging.solve(ph, T=1e4, n_e=1e2)
    for k, gt in enumerate(silicate_charging.tables):
        r = gt.solve(ph.N, 2.99792458e10, 1e4, 1e2, [(1e2, 1.0, 1.67262192e-24)], recomb=None,
                     lattice=silicate_charging.lattice)
        assert st.Zmean[k] == pytest.approx(r["Zmean"], rel=1e-6, abs=1e-6)
    Z, w = st.charge_points(st.a)
    np.testing.assert_allclose(Z @ w, st.Zmean, rtol=1e-12)
    np.testing.assert_allclose(np.sqrt(((Z - st.Zmean[:, None]) ** 2) @ w), st.Zsigma, rtol=1e-12)
    J = st.ion_focusing()
    k = 3
    Zk, Pk = st.exact_distribution(k)
    ref = P_ref = Pk @ DS87_J_function_vec(Zk, 1.0 + 0 * Zk, st.a[k] + 0 * Zk, 1e4 + 0 * Zk)
    assert J[k] == pytest.approx(ref, rel=1e-12)
    assert np.all(J[st.Zmean > 5] < 1e-3)       # positive grains repel ions


def test_the_full_solver_is_an_option_and_lg5_stays_close_to_it(silicate_charging):
    """ChargingModel(lattice=False) runs the full WDB06rt solve; LG5 (the default) agrees with it within the
    documented charging uncertainties (<Z> to 0.2 charges, sigma and Gamma to 5 %) in an AGN-lit cell."""
    from pycalima.gsd.charging import ChargingModel

    full = ChargingModel("silicate", silicate_charging.a, lattice=False)
    assert silicate_charging.lattice and not full.lattice
    ph = _agn_photons(1e46, 3.0)
    lg, fs = silicate_charging.solve(ph, T=1e4, n_e=1e2), full.solve(ph, T=1e4, n_e=1e2)
    np.testing.assert_allclose(lg.Zmean, fs.Zmean, atol=0.2)
    np.testing.assert_allclose(lg.Zsigma, fs.Zsigma, rtol=0.05)
    np.testing.assert_allclose(lg.Gamma, fs.Gamma, rtol=0.05)


def test_coulomb_explosion_follows_tazaki_ichikawa_kokubo_2020(silicate_charging):
    """TIK20 (L45 = 10, T = 1e4 K, n_H = 1e2, S_max = 1e10): grains below
    a_CE ~ 0.01-0.1 um explode; a_CE falls much more slowly than the
    sublimation radius (r^-2) with distance."""
    a_ce = []
    for r_pc in (0.3, 3.0, 30.0):
        st = silicate_charging.solve(_agn_photons(1e46, r_pc), T=1e4, n_e=1e2)
        rate = st.explosion_rate(1e10)
        a_ce.append(st.a[rate > 0].max())
        assert np.all(rate[st.a > a_ce[-1]] == 0)
        assert np.all(st.explosion_rate(1e11) <= rate + 1e-300)
    assert 1e-6 < a_ce[1] < 1e-5
    assert a_ce[0] >= a_ce[1] >= a_ce[2]
    assert a_ce[0] / a_ce[2] < 100.0                 # vs 1e4 for an r^-2 law


def test_destroy_removes_grains_exponentially():
    from pycalima.gsd.charging import destroy

    g = _grid()
    N, M = _lognormal(g)
    N1, M1, lost = destroy(g, N, M, lambda a: np.full_like(a, 2.0), 0.5)
    np.testing.assert_allclose(N1, N * np.exp(-1.0), rtol=1e-12)
    assert M1.sum() + lost == pytest.approx(M.sum(), rel=1e-12)


def test_coulomb_rate_factor_matches_quadrature():
    from scipy.integrate import quad

    from pycalima.gsd.velocities import coulomb_rate_factor, mean_speed_normalised

    def pdf(v, s):
        if s < 1e-8:
            return 4 / np.sqrt(np.pi) * v ** 2 * np.exp(-v ** 2)
        return v / (np.sqrt(np.pi) * s) * (np.exp(-(v - s) ** 2) - np.exp(-(v + s) ** 2))

    for s in (0.0, 0.5, 3.0):
        mb = float(mean_speed_normalised(s))
        for vC2 in (-4.0, 0.0, 0.5, 9.0):
            for lo, hi in ((0.0, np.inf), (1.0, np.inf), (0.0, 2.0)):
                def f(v):
                    vi2 = v * v - vC2
                    if v <= 0 or vi2 < lo * lo or vi2 > hi * hi:
                        return 0.0
                    return v * pdf(v, s) * (1 - vC2 / v ** 2)
                pts = [np.sqrt(max(lo * lo + vC2, 0.0)), s]
                if np.isfinite(hi):
                    pts.append(np.sqrt(hi * hi + vC2))
                ref = quad(f, 0, s + 30, points=pts, limit=500, epsrel=1e-11)[0] / mb
                assert float(coulomb_rate_factor(1.0, s, vC2, lo, hi)) == pytest.approx(ref, rel=1e-9, abs=1e-14)


def test_grain_charges_suppress_or_focus_sticking():
    """Like charges cut the sticking rate of small grains, opposite charges
    raise it; the pair table reproduces the direct evaluation."""
    from pycalima.gsd.shattering import GrainCollisions
    from pycalima.gsd.velocities import RelativeVelocity

    a = np.geomspace(3e-8, 1e-5, 20)
    m = 4 / 3 * np.pi * a ** 3 * 3.3
    base = dict(T=100.0, n_H=1e4, mu=2.3, v_turb=3e4, L=3e17)
    def stick(Zfun, ppd=None):  # ppd None: direct evaluation
        rv = RelativeVelocity(**base, charges=Zfun)
        model = GrainCollisions("silicate", rv, coagulation=True, table_ppd=ppd)
        return model._fields(a, m)[2]
    one = lambda q: (lambda x: (np.full(np.shape(x) + (3,), q), np.array([1, 4, 1]) / 6.0))
    neutral, plus = stick(one(0.0)), stick(one(1.0))
    assert np.all(plus[:5, :5] < 0.5 * neutral[:5, :5])
    mixed = lambda x: (np.stack([np.full(np.shape(x), -1.0), np.zeros(np.shape(x)),
                                 np.ones(np.shape(x))], -1), np.array([0.5, 0.0, 0.5]))
    focused = stick(mixed)
    assert focused[0, 0] > neutral[0, 0]
    # the pair table: sticking rates through the square-root onset of the
    # Ormel & Cuzzi relative velocity of similar grains (t* = t_eta) converge
    # in the median only; shattering rates and impact speeds to ~1%
    tab = stick(one(1.0), ppd=24)
    big = plus > 1e-3 * plus.max()
    assert np.median(np.abs(tab[big] / plus[big] - 1)) < 0.01
    rv = _wim_velocity(charges=one(1.0))
    direct = GrainCollisions("silicate", rv, table_ppd=None)._fields(a, m)
    table = GrainCollisions("silicate", rv, table_ppd=24)._fields(a, m)
    big = direct[0] > 1e-3 * direct[0].max()
    np.testing.assert_allclose(table[0][big], direct[0][big], rtol=0.02)
    np.testing.assert_allclose(table[1][:, big], direct[1][:, big], rtol=0.005)


def test_ion_accretion_is_slowed_by_positive_grains():
    """An ionised key species accretes onto positive grains at x_n + x_i <J~>."""
    pop, gas, n_C = _carbon_box(1500.0, dust_frac=0.5)
    a = pop.grid.a_centres
    neutral = pop.adot(gas["C"], 1500.0)(a)
    pop.neutral_fraction = 0.25
    pop.ion_focusing = lambda x: np.full_like(np.asarray(x, float), 1e-3)
    ionised = pop.adot(gas["C"], 1500.0)(a)
    m = pop.model
    grow_n = m.condensation_alpha(1500.0) * m.unit_volume_cm3 * gas["C"] * np.sqrt(
        8 * 1.380649e-16 * 1500.0 / (np.pi * m.key_mass_amu * 1.66053906660e-24)) / (4 * m.key_per_unit)
    np.testing.assert_allclose(ionised - neutral, (0.25 + 0.75e-3 - 1.0) * grow_n, rtol=1e-10)


def test_terminal_drift_velocity_limits():
    """Subsonic: v = F / A (Epstein); supersonic: v -> (F / (pi a^2 rho))^1/2."""
    from pycalima.gsd import grain_motion as cvel
    from pycalima.gsd.velocities import terminal_drift_velocity

    a, T, rho, mu = 1e-5, 1e4, 1e-14, 1.4
    m = mu * cvel.MH_CGS
    v_th = np.sqrt(8 * cvel.KB_CGS * T / (np.pi * m))
    A = 4 * np.pi / 3 * a ** 2 * rho * v_th
    F_small = 1e-6 * A * v_th
    assert float(terminal_drift_velocity(F_small, a, T, rho, mu)) == pytest.approx(F_small / A, rel=1e-6)
    F_big = 1e8 * A * v_th
    v = float(terminal_drift_velocity(F_big, a, T, rho, mu))
    assert v == pytest.approx(np.sqrt(F_big / (np.pi * a ** 2 * rho)), rel=1e-3)


def test_hot_grain_from_optical_constants():
    """Mie absorption from Kitzmann & Heng (2018) constants: an absorbing Fe
    grain has Q_abs ~ 1 in the UV, a transparent MgO one far less; both give
    finite equilibrium temperatures in the AGN field at their rim distances."""
    from pycalima.models.dust_radiation.agn_hot_dust import PC_CM, AGNIllumination, HotGrain

    agn = AGNIllumination(1e46, law="isotropic")
    fe = HotGrain.from_optical_constants("iron", 0.1, "Fe.dat")
    mgo = HotGrain.from_optical_constants("periclase", 0.1, "MgO.dat")
    q = lambda g, lam_um: float(g.cross_section(lam_um * 1e-4)) / (np.pi * (1e-5) ** 2)
    assert 0.5 < q(fe, 0.3) < 3.0
    assert q(mgo, 0.3) < 1e-3 * q(fe, 0.3)
    # MgO barely radiates below ~8 um, so its rim lies at ~6.5 pc for L = 1e46
    for g, r_pc in ((fe, 1.0), (mgo, 10.0)):
        T = float(agn.temperature(g, r_pc * PC_CM))
        assert np.isfinite(T) and 300 < T < 5000


# ---------------------------------------------------------------------------
# material records
# ---------------------------------------------------------------------------

def test_material_records_agree_on_density_and_refuse_unknown_names():
    from pycalima.gsd.materials import MATERIALS, get_material

    for name, mat in MATERIALS.items():
        assert get_material(name) is mat
        assert mat.shatter.rho == mat.rho and mat.shatter.name == name
        assert mat.sublimation_model().density_gcm3 == mat.rho
        assert set(mat.proxies) <= {"shatter", "sputtering", "sublimation", "charging", "optics"}
    ac = get_material("themis_ac")
    assert ac.rho == 1.6 and ac.charging == "ac" and "shatter" in ac.proxies
    with pytest.raises(KeyError, match="known"):
        get_material("amorphous_carbon")


def test_carbon_layout_puts_the_pah_range_on_its_own_bins():
    from pycalima.gsd.carbon import M_C, CarbonLayout

    lay = CarbonLayout()
    g = lay.grid()
    assert g.n_bins == 11 and g.rho == 1.6
    np.testing.assert_allclose(g.m_edges[[0, 4]] / M_C, [20.0, 400.0], rtol=1e-12)
    np.testing.assert_allclose(g.a_edges[-1], 1e-4, rtol=1e-12)
    assert lay.pah_bins(g).sum() == 4 and np.array_equal(lay.aliphatic_bins(g), lay.pah_bins(g))
    nc_e = g.m_edges / M_C
    wide = CarbonLayout(nc_ali_max=float(nc_e[6]))
    assert wide.aliphatic_bins().sum() == 6 and wide.pah_bins().sum() == 4
    with pytest.raises(ValueError, match="bin edge"):
        CarbonLayout(nc_ali_max=1000.0).grid()
    with pytest.raises(KeyError):
        CarbonLayout(material="carbon").grid()


def test_carbon_carriers_carry_their_hydrogen_at_their_own_density():
    from pycalima.gsd.carbon import CARRIERS, M_C, M_H

    ali, aro = CARRIERS["aliphatic"], CARRIERS["aromatic"]
    x = 2.5 / 4.3
    assert ali.h_per_carbon_mass == pytest.approx(x * M_H / ((1 - x) * M_C))
    m = np.array([20.0, 400.0]) * M_C
    ratio = ali.radius_cm(m) / aro.radius_cm(m)
    expect = ((1 + ali.h_per_carbon_mass) / (1 + aro.h_per_carbon_mass) * aro.rho / ali.rho) ** (1 / 3)
    np.testing.assert_allclose(ratio, expect)
    assert 1.09 < ratio[0] < 1.12
    np.testing.assert_allclose(4 / 3 * np.pi * ali.rho * ali.radius_cm(m) ** 3, m * (1 + ali.h_per_carbon_mass))


def test_carrier_opacity_is_per_gram_of_carbon(themis_cm20):
    from pycalima._datasets import get_dataset
    from pycalima.gsd.carbon import CARRIERS, M_C

    if get_dataset("optical-jones-2012-size").locate() is None:
        pytest.skip("Jones (2012) tables not fetched")
    m = np.array([30.0, 300.0]) * M_C
    lam = np.array([0.2175, 3.4, 100.0])
    for carrier in CARRIERS.values():
        k = carrier.per_gram_carbon(m, lam)
        c = carrier.cross_sections(m, lam)
        np.testing.assert_allclose(k[..., 0] * m[:, None], c["C_abs"].T, rtol=1e-12)
    ka = {n: c.per_gram_carbon(m, lam)[..., 0] for n, c in CARRIERS.items()}
    assert np.all(ka["aliphatic"][:, 1] > ka["aromatic"][:, 1])      # the 3.4 um band
    assert np.all(ka["aliphatic"][:, 0] < ka["aromatic"][:, 0])      # no 2175 A bump


# -- tracked hydrogen (rung M1): the H/C axis of the covalent bins --

def _need_jones():
    from pycalima._datasets import get_dataset

    if get_dataset("optical-jones-2012-size").locate() is None:
        pytest.skip("Jones (2012) tables not fetched")


def test_hydrogenated_state_conserves_carbon_and_returns_the_tracked_h():
    """No dataset: the state uses only the composition and density laws."""
    from pycalima.gsd.carbon import HydrogenatedCarbon, M_C
    from pycalima.models.dust_radiation import jones2012_optics as jo

    hc = HydrogenatedCarbon()
    for nc in (400.0, 1e4, 3e6):
        m = nc * M_C
        lo, hi = hc.h_range(m, m)
        for x in np.linspace(lo, hi, 5):
            a, e = hc.state(m, x)
            np.testing.assert_allclose(jo.h_per_carbon(a, e), x, rtol=2e-3)
            x_h = e / 4.3
            m_c = 4 / 3 * np.pi * a ** 3 * jo.density(e) * 12 * (1 - x_h) / (12 - 11 * x_h)
            np.testing.assert_allclose(m_c, m, rtol=1e-10)
    a0, _ = hc.state(1e4 * M_C, lo := hc.h_range(1e4 * M_C, 1e4 * M_C)[0])
    a1, _ = hc.state(1e4 * M_C, 2 * lo)
    assert a1 > a0                                       # more H: lower density, larger grain


def test_hydrogenated_optics_are_the_jones_tables_at_the_end_members():
    _need_jones()
    from pycalima.gsd.carbon import HydrogenatedCarbon, M_C
    from pycalima.models.dust_radiation import jones2012_optics as jo

    hc = HydrogenatedCarbon()
    m = np.array([1e4, 1e6]) * M_C
    lam = np.array([0.1, 0.2175, 3.4, 100.0])
    for x_end, e_end in ((0.0, 0.1), (10.0, 2.5)):             # below the floor, above saturation
        a, e = hc.state(m, x_end)
        np.testing.assert_allclose(e, e_end)
        k = hc.per_gram_carbon(m, lam, x_end)
        for j in range(m.size):
            c = jo.cross_sections(a[j] * 1e4, lam, float(e[j]))["C_abs"][:, 0]
            np.testing.assert_allclose(k[j, :, 0] * m[j], c, rtol=1e-12)


def test_h_axis_tables_meet_their_tolerance_between_nodes():
    _need_jones()
    from pycalima.gsd.carbon import HydrogenatedCarbon, M_C
    from pycalima.gsd.grid import MassGrid
    from pycalima.gsd.optics import adaptive_kappa_tables_x, lookup_x, node_u, profile_weights

    hc = HydrogenatedCarbon()
    grid = MassGrid(np.array([7.5e3, 1.4e5]) * M_C, 1.6)
    lam = np.array([0.2175, 3.4, 100.0])
    per_gram = hc.per_gram_on(grid, lam, "e_gap")
    xr = hc.e_range
    tol = 2e-2
    (s, x, tab), = adaptive_kappa_tables_x(grid, 12, per_gram, lambda i: xr, tol)
    assert tab.shape == (s.size, x.size, lam.size, 3) and s[0] == 0 and s[-1] == 1
    u = node_u(grid.etas[0], 12)
    for s0, x0 in ((0.37, 0.5 * (x[1] + x[2])), (0.81, 0.5 * (x[-2] + x[-1]))):
        direct = np.tensordot(profile_weights(grid.etas[0], np.array([s0]), u),
                              per_gram(grid.a_edges[0] * u, x0), axes=(1, 0))[0]
        np.testing.assert_allclose(lookup_x(s, x, tab, s0, x0), direct, rtol=3 * tol)


def test_bin_h_per_c_spans_the_bin_limits_and_rises_with_the_band_gap():
    """No dataset: a bin's H/C at a shared band gap runs from its a-C floor (0.1 eV) to its
    a-C:H saturation (2.5 eV) and rises in between, so it can be inverted for E_g."""
    from pycalima.gsd.carbon import HydrogenatedCarbon, M_C, bin_h_limits, bin_h_per_c
    from pycalima.gsd.grid import MassGrid

    hc = HydrogenatedCarbon()
    grid = MassGrid(np.array([7.53e3, 1.42e5]) * M_C, 1.6)
    s = np.array([0.0, 0.4, 1.0])
    lo, hi = bin_h_limits(hc, grid, 0, s, n_nodes=12)
    assert np.all(hi > lo) and np.all(np.diff(lo) < 0)       # larger grains: less surface H
    np.testing.assert_allclose(bin_h_per_c(hc, grid, 0, s, 0.1, n_nodes=12), lo, rtol=2e-3)
    np.testing.assert_allclose(bin_h_per_c(hc, grid, 0, s, 2.5, n_nodes=12), hi, rtol=2e-3)
    e = [0.1, 0.5, 1.0, 1.5, 1.75, 2.0, 2.5]
    x = np.array([bin_h_per_c(hc, grid, 0, s, ee, n_nodes=12) for ee in e])
    assert np.all(np.diff(x, axis=0) > 0)


# -- grain hydrogen under the laboratory laws (gsd.hydrogen) --

def test_h_addition_follows_mennella():
    from pycalima.gsd.hydrogen import SIGMA_F, k_h, sigma_f

    assert sigma_f(300.0) == pytest.approx(SIGMA_F)
    assert 3e-4 < sigma_f(10.0) / SIGMA_F < 3e-3                 # Godard+11: ~1e3 lower at 10 K
    v = np.sqrt(8 * 1.380649e-16 * 300.0 / (np.pi * 1.6735575e-24))
    assert k_h(10.0, 300.0) == pytest.approx(SIGMA_F * 10.0 * v / 4)


@pytest.fixture(scope="module")
def bin_hydrogen():
    _need_jones()
    from pycalima.gsd.carbon import CarbonLayout
    from pycalima.gsd.hydrogen import BinHydrogen

    return BinHydrogen(CarbonLayout().grid(), 5, n_nodes=8, n_e=13)


def test_hydrogen_equilibrium_is_bounded_and_stationary(bin_hydrogen):
    from pycalima.gsd.hydrogen import Conditions

    bh = bin_hydrogen
    for c in (Conditions(1.0, 50.0, 80.0), Conditions(1e4, 1e5, 500.0), Conditions(1e-3, 1.0, 15.0)):
        x = bh.equilibrium(c)
        assert bh.x_min < x < bh.x_max
        assert abs(bh.rhs(x, c)) * bh.relaxation_time(x, c) < 1e-6 * x


def test_hydrogen_step_is_exact_for_frozen_rates_and_relaxes_to_equilibrium(bin_hydrogen):
    from pycalima.gsd.hydrogen import YR, Conditions

    bh = bin_hydrogen
    c = Conditions(1.0, 50.0, 80.0)
    x0 = bh.x_max
    assert bh.step(x0, c, 0.0) == pytest.approx(x0)
    x_long = x0
    for _ in range(30):                     # long steps, rates re-frozen each time: a fixed-point iteration
        x_long = bh.step(x_long, c, 1e8 * YR)
    assert x_long == pytest.approx(bh.equilibrium(c), rel=1e-6)
    # many short steps follow the true (x-dependent) law; one long frozen step deviates from it
    x = x0
    for _ in range(2000):
        x = bh.step(x, c, 5.0 * YR)
    assert bh.step(x0, c, 1e4 * YR) == pytest.approx(x, rel=0.05)


def test_equal_radii_at_rest_give_finite_collision_shares():
    """Without turbulence or Brownian motion, equal radii have dV = 0. The speed-dispersion floor DV_MIN keeps the flux
    share above a cut speed and its quantile speeds finite. With a 1e-300 floor, (alpha v)^2 overflowed into NaN."""
    from pycalima.gsd.velocities import RelativeVelocity

    rv = RelativeVelocity(T=100.0, n_H=30.0, v_turb=0.0, brownian=False)
    a = np.array([1e-6, 1e-6])
    dV, mu = rv.pair_statistics(a, 4.0 / 3.0 * np.pi * 1.6 * a ** 3, 1.6)
    v_mean, share, v_q = rv.collision_speeds(dV, mu, 1e5, 2)
    assert np.all(np.isfinite(v_mean)) and np.all(np.isfinite(share)) and np.all(np.isfinite(v_q))
    assert np.all(share == 0.0)


def test_the_undrifted_coulomb_factor_closed_form_equals_the_general_path():
    """coulomb_rate_factor at s = 0 takes the closed form P(U_a) - P(U_b), P(U) = (1 + U^2 - alpha^2 vC2) e^-U^2.
    It equals the general path, flux_above - alpha^2 vC2 inverse_moment_above at s = 0, for attraction, repulsion and
    neutral pairs, full and windowed (stick below v_hi; destroy above v_lo)."""
    from pycalima.gsd.velocities import coulomb_rate_factor, flux_above, inverse_moment_above

    rng = np.random.default_rng(7)
    alpha = 10 ** rng.uniform(-6.5, -4.0, 400)
    vC2 = rng.choice([-1.0, 0.0, 1.0], 400) * 10 ** rng.uniform(6.0, 12.0, 400)
    for v_lo, v_hi in ((0.0, np.inf), (0.0, 4e5), (7e5, np.inf), (1e5, 2e5)):
        got = coulomb_rate_factor(alpha, 0.0, vC2, v_lo, v_hi)
        uC2 = alpha ** 2 * vC2

        def part(v):
            if not np.isfinite(v):
                return 0.0
            U = alpha * np.sqrt(np.maximum(v ** 2 + vC2, 0.0))
            return flux_above(U, 0.0) - uC2 * inverse_moment_above(U, 0.0)

        want = np.maximum(part(v_lo) - part(v_hi), 0.0)
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-300)     # 7.5e-12 at shares ~1e-88 (tails)


@pytest.mark.parametrize("name", ["silicate", "graphite"])
def test_the_sticking_threshold_takes_the_hertzian_reduced_modulus(name):
    """HY09 eq. 8 with CTH93's 1/E = 2 (1 - nu^2) / E_Y. For equal grains of radius r it is
    v = 2.14 (1/2) 2^(7/6) F [gamma^5 (1 - nu^2)^2 / (r^5 rho^3 E_Y^2)]^(1/6). It is ((1 + nu)/(1 - nu))^(1/3) above HY09's
    printed (1 - nu)^2, the form pyCALIMA used until 2026-11-26."""
    from pycalima.gsd.shattering import MATERIALS, coagulation_threshold

    m = MATERIALS[name]
    r = np.array([3e-7, 1e-5, 1e-4])
    v = coagulation_threshold(m, r, r, F_stick=10.0)
    want = 2.14 * 0.5 * 2 ** (7 / 6) * 10.0 * (m.gamma ** 5 * (1 - m.nu ** 2) ** 2
                                               / (r ** 5 * m.rho ** 3 * m.E_young ** 2)) ** (1 / 6)
    np.testing.assert_allclose(v, want, rtol=1e-12)
    old = want * ((1 - m.nu) ** 2 / (1 - m.nu ** 2)) ** (1 / 3)
    np.testing.assert_allclose(v / old, ((1 + m.nu) / (1 - m.nu)) ** (1 / 3), rtol=1e-12)


def test_the_kelvin_term_is_held_at_one_unit_below_a_monomer():
    """Below the radius of one unit the Kelvin factor exp(theta N^-1/3 / T_d) is that of N = 1 (as poptrans): the
    sublimation rate no longer diverges as a -> 0. Above it nothing changes."""
    from pycalima.gsd.exchange import Population
    from pycalima.gsd.materials import get_material

    model = get_material("themis_ac").sublimation_model()
    pop = Population.empty(model, 3e-8, 1e-6, 4, T_d=1500.0, nucleation=False)
    r1 = (3.0 * model.unit_volume_cm3 / (4.0 * np.pi)) ** (1.0 / 3.0)
    rate = pop.adot(0.0, 1500.0)
    below = rate(np.array([0.2 * r1, 0.5 * r1, r1]))
    assert np.all(np.isfinite(below)) and below[0] == pytest.approx(below[2], rel=1e-12)
    assert below[1] == pytest.approx(below[2], rel=1e-12)
    above = rate(np.array([2 * r1, 5 * r1]))
    assert np.all(np.abs(above) < np.abs(below[2]))           # larger clusters sublimate more slowly
