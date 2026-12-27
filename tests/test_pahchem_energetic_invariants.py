"""Invariants of cosmic-ray and hot-gas passages (clean-up topic 7, A1): conservation of crossings and collisions
(G-cons), the quadrature (n_t), the L/H blend of the standard spectrum (G-blend), energy conservation per thermal
collision and the vanishing of the hot rates as T -> 0 (G-thermal), and the frozen destruction keys with cosmic rays and
hot gas on (G-keys); on C24H12 and C54H18.

Ported from the topic's code-scan checks (results/pahchem/cleanup_2026-12/07-energetic-particles/code, c05, c05d, c06,
c10).
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pycalima.pahchem import cosmic_rays as cr
from pycalima.pahchem import impact as im
from pycalima.pahchem import photo
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

_CACHE = {}


def _cache_dir():
    """The session's shared table cache (``v400_records.cache_dir``, clean-up topic 9, A1)."""
    import v400_records

    return v400_records.cache_dir()


def _ladder(ip0, n=6, step=3.0):
    """[(IP, yield)] of a ladder rising by ``step`` per charge (Jochims+96 yields)."""
    return [(ip0 + step * k, lambda E, i=ip0 + step * k: photo.yield_jochims1996(E, i)) for k in range(n)]


def _none_collision(nc, sigma):
    th = (np.arange(24) + 0.5) * (0.5 * np.pi / 24)
    r, d = im.disc_radius_cm(nc), im.DISC_THICKNESS_CM
    sg = np.pi * r * r * np.cos(th) + 2 * r * d * np.sin(th)
    return float((4 * np.pi * sg * np.sin(th) * (0.5 * np.pi / 24) * np.exp(-sigma / sg)).sum())


def _mol(name):
    if name not in _CACHE:
        import v400_records

        by = {m.name: m for m in P.library_v400(v400_records.records())}
        _CACHE[name] = P.Population([by[name]], {"all": (1.0, 1e4)}, params=Params()).library[0]
    return _CACHE[name]


# -- G-cons ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("nc,nh,ip", [(24, 12, 7.2), (54, 18, 6.14)])
@pytest.mark.parametrize("proj,tu", [(im.PROTON, 1e7), (im.nucleus("Fe-Ni", 26, 56.0), 3e8), (im.ELECTRON, 1e5)])
def test_chain_passages_conserve_crossings_and_collisions(nc, nh, ip, proj, tu):
    """G-cons: with the charge ladder (``passage_outcomes``' chain) every crossing ends in the grid, beyond it, or without
    a collision (to 1e-12), and the collisions are the first state's 4 pi sigma_tot."""
    w = im.w_grid()
    t = tu * (1.0 if proj.is_electron else proj.nucleons)
    lad = _ladder(ip)
    chain = [(im.collisions(proj, t, im.oscillator_strength(nc, nh, k, w, "octopus_library"), w,
                            correction=im.low_speed_correction(proj, t), ip_ev=a), a, f)
             for k, (a, f) in enumerate(lad)]
    ps = im.passage_outcomes(chain[0][0], nc, *lad[0], chain=chain, e_max=320.0, dz_max=15)
    none = _none_collision(nc, chain[0][0].total)
    assert ps.P.sum() * ps.de + ps.beyond + none == pytest.approx(ps.passages, rel=1e-12)
    assert ps.collisions == pytest.approx(4 * np.pi * chain[0][0].total, rel=1e-12)
    assert np.all(ps.P >= 0.0)


def test_passage_spectrum_converges_in_n_t():
    """The CR quadrature: ``passage_spectrum`` at n_t = 48 against 96 energies per projectile (L protons and primary
    electrons through the standard column, C24H12): ionisations and heat agree to 1e-4."""
    nc, nh, ip = 24, 12, 7.2
    lad = _ladder(ip)
    sp = cr.projectile_spectra("L", cr.STANDARD_COLUMN, heavy=False)
    out = {}
    for n_t in (48, 96):
        ps = im.passage_spectrum(nc, nh, 0, lad[0][0], sp, lad[0][1], n_t=n_t, de=1.0, e_max=320.0, dz_max=15, ladder=lad,
                                 uv_model="octopus_library")
        P_ = sum(v.P for v in ps.values()) * 1.0
        out[n_t] = (P_[1:].sum(), (P_.sum(axis=0) * ps["H"].e).sum())
    for a, b in zip(out[48], out[96]):
        assert a / b == pytest.approx(1.0, abs=1e-4)


# -- G-blend ---------------------------------------------------------------------------------------------------------
def test_blend_is_continuous_at_the_end_members():
    """G-blend: the weights (a_L, a_H) are continuous where the blend meets the scaled end members (zeta(L)/2, zeta(H)/2
    per H), to 1e-9, and the blended spectrum reproduces the requested zeta to 1e-12."""
    zl, zh = (cr.shape_zeta(s, cr.STANDARD_COLUMN) / cr.H2_PER_H for s in ("L", "H"))
    for z0 in (zl, zh):
        lo, hi = np.array(cr.blend_weights(z0 * (1 - 1e-12))), np.array(cr.blend_weights(z0 * (1 + 1e-12)))
        np.testing.assert_allclose(lo, hi, rtol=0.0, atol=1e-9)
    for zeta in (0.5 * zl, zl, np.sqrt(zl * zh), zh, 3.0 * zh):
        assert cr.primary_ionisation_rate(cr.standard_spectra(zeta)) / (cr.H2_PER_H * zeta) == pytest.approx(1.0, abs=1e-12)


# -- G-thermal -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("z", [-1, 0, 2])
@pytest.mark.parametrize("t_inf", [5.0, 20.0, 150.0])
def test_a_thermal_electron_collision_leaves_at_most_its_impact_energy(z, t_inf):
    """G-thermal (v): one collision of an electron arriving with T at infinity on charge z leaves E* <= T - U (its energy
    at the surface, ``coulomb_focus``), to one bin: a distant loss is below T and a close one below T/2."""
    nc, nh, ip = 24, 12, 7.2 + 3.0 * z
    _, t_hit = im.coulomb_focus(im.ELECTRON, z, nc, np.array([t_inf]))
    t_hit = float(t_hit[0])
    assert t_hit > 0.0
    w = im.w_grid()
    c = im.collisions(im.ELECTRON, t_hit, im.oscillator_strength(nc, nh, z, w, "octopus_library"), w, ip_ev=ip)
    de = 0.25
    dep = im.deposition(c, ip, lambda E: photo.yield_jochims1996(E, ip), e_max=2.0 * t_hit + 10.0, de=de)
    for dz, r in dep.rates.items():
        assert dep.overflow[dz] == 0.0
        assert not np.any((r > 0.0) & (dep.e > t_hit + de)), dz


def test_hot_electron_rates_vanish_as_t_goes_to_zero():
    """G-thermal (vi): the thermal electrons' charge steps, deposits, passages beyond and heat at 100 K are below 1e-30
    of those at 1e5 K (C24H12, z 0 and +1)."""
    mol, p = _mol("C24H12 (18)"), Params(hot_gas=True)
    for z in (0, 1):
        k_hot, b_hot, h_hot = P.hot_passages(mol, z, p, 1e5)[:3]
        k_cold, b_cold, h_cold = P.hot_passages(mol, z, p, 100.0)[:3]
        assert k_cold.sum() <= 1e-30 * k_hot.sum() and h_cold <= 1e-30 * h_hot
        assert b_cold <= 1e-30 * max(b_hot, 1e-300) or b_cold == 0.0


def test_hot_ion_knock_outs_and_beyond_vanish_as_t_goes_to_zero():
    """G-thermal (vi), ions: the knock-outs and the passages beyond at 100 K are below 1e-30 of those at 1e5 K; the
    friction heat falls with T (it is not exponentially cut)."""
    for el in ("H", "He"):
        ps_h, ko_h = im.thermal_ion_passages(54, el, 1e5, nh=18)
        ps_c, ko_c = im.thermal_ion_passages(54, el, 100.0, nh=18)
        for x in ko_h:
            assert ko_c[x] <= 1e-30 * ko_h[x]
        assert ps_c.beyond <= 1e-30 * max(ps_h.beyond, 1e-300) or ps_c.beyond == 0.0
        assert (ps_c.P[0] * ps_c.e).sum() < (ps_h.P[0] * ps_h.e).sum()


# -- G-keys ----------------------------------------------------------------------------------------------------------
@pytest.mark.slow
def test_destruction_keys_frozen_with_cosmic_rays_and_hot_gas():
    """G-keys: with cosmic rays and hot gas on, ``destruction_rates`` keeps the frozen keys (``gsd.pah_kernels`` raises on
    any other) and the bare skeleton's channels; the passages' leaves are non-negative and the books close.
    ``gsd.pah_kernels.carbon_split`` books N_C per beyond passage, so it closes under "grid_top" (the default) only;
    under the opt-in "fragmentation_chain" the D3 book (H3) gives the routed products min(N_C, C_FC) carbon, so the joint carbon less the split's
    erosion and explosions lies between 0 and N_C (cr_beyond + hot_beyond). The GSD kernels have no passages (zeta_cr
    = 0, hot gas off; ``gsd.pah_kernels.KERNEL_PARAMS``)."""
    import v400_records

    from pycalima.gsd import pah_kernels

    by = {m.name: m for m in P.library_v400(v400_records.records())}
    pop = P.Population([by["C24H12 (18)"]], {"all": (1.0, 1e4)}, params=Params(cosmic_rays=True, hot_gas=True), cache_dir=_cache_dir())
    env = Environment("warm", 1.0, 0.1, 0.1, 3e4, None, ions=(("H+", 0.1),), zeta_cr=1e-16)
    d = pop.destruction_rates(env)
    frozen = {"C2H2", "explosions", "Cp", "Cp_atoms", "cr_beyond", "hot_beyond", "knockout", "events", "carbon"}
    channels = {name for name, *_ in P.bare_channels(pop.library[0], pop.p)}
    assert set(d) <= frozen | channels and frozen <= set(d)
    for k, v in d.items():
        assert np.all(np.asarray(v) >= 0.0), k
    assert d["cr_beyond"][0] > 0.0 and d["hot_beyond"][0] >= 0.0
    for routing in ("fragmentation_chain", "grid_top"):
        jt = P.Population([by["C24H12 (18)"]], {"all": (1.0, 1e4)},
                          params=replace(pop.p, hydrogen_chain="joint", superh_levels=0, passage_multifragmentation=routing), cache_dir=_cache_dir())
        assert set(jt.destruction_rates(env)) == set(d)
        for W, mol in zip(jt.joint_state_observables(env), jt.library):
            assert set(W) - frozen - channels <= {"h2", "heating", "cooling", "absorbed", "Hp"}
            ch = {name: n for name, n, *_ in P.bare_channels(mol, jt.p)}
            if routing == "grid_top":
                pah_kernels.carbon_split(W, float(mol.nc), ch)
                continue
            erode = sum(n * W[c] for c, n in ch.items()) + 2.0 * W["C2H2"] + W["knockout"] + W["Cp_atoms"]
            c_b = W["carbon"] - erode - mol.nc * W["explosions"]
            tol = 1e-12 * float(np.max(W["carbon"]))
            assert np.all(c_b >= -tol) and np.all(c_b <= mol.nc * (W["cr_beyond"] + W["hot_beyond"]) + tol)
            assert c_b.sum() < mol.nc * (W["cr_beyond"] + W["hot_beyond"]).sum()


# -- C1, G-keys2 -----------------------------------------------------------------------------------------------------
def test_collision_partition_takes_the_population_s_share():
    """C1: ``deposition`` with the share 0.46 (``Params.photoelectron_partition``'s default) is "measured" bitwise; a
    larger share (0.55) or Hrodmarsson+25's law leaves a smaller distant hole, and the collisions are conserved."""
    nc, nh, ip = 24, 12, 7.2
    coll = im.impact_collisions(im.PROTON, 1e7, nc, nh, 0, ip_ev=ip, uv_model="octopus_library")
    y = lambda E: photo.yield_jochims1996(E, ip)                                   # noqa: E731
    meas = im.deposition(coll, ip, y, partition="measured", e_max=400.0)
    same = im.deposition(coll, ip, y, partition=photo.PHOTOELECTRON_PARTITION, e_max=400.0)
    for dz in meas.rates:
        assert np.array_equal(meas.rates[dz], same.rates[dz]) and meas.overflow[dz] == same.overflow[dz]
    for share in (0.55, "hrodmarsson25"):
        other = im.deposition(coll, ip, y, partition=share, e_max=400.0)
        assert other.power() < meas.power()
        assert other.total() / meas.total() == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        im.deposition(coll, ip, y, partition="x")


def _keys(mol, p):
    return (P._cr_key(mol, 0, p, "L"), P._hot_key(mol, 0, p, 1e5, None), P._hot_key(mol, 0, p, 1e5, "H+"),
            P._escape_key(mol, 0, p))


@pytest.mark.parametrize("module,name,value,reads", [
    (im, "K_RESONANCE_EV", 290.0, "cr e esc"), (im, "K_AUGER_EXCITATION_EV", 14.0, "cr e esc"),
    (im, "U_OVER_B_VALENCE", 1.5, "cr e esc"), (cr, "PROTONS_L", cr.Padovani(2.5e15, 650e6, 0.1, 2.8), "cr"),
    (im, "JELLIUM", (0.16, 2.7), "ion"), (im, "FRICTION_FILE", "henke1993_carbon_f2.csv", "ion"),
    (im, "KNOCKOUT_T0_MODELS", {"stockett15": {"C": 7.5, "H": 9.0}, "micelotta10": {"C": 7.5, "H": 7.5}}, "ion"), (P, "HEAT_NODES_EV", np.geomspace(1.0, 320.0, 20), "all"),
    (P, "CR_DZ_MAX", 14, "cr e ion"), (P, "CR_E_MAX_EV", 512.0, "cr e ion")])
def test_cache_keys_hash_every_constant_they_read(monkeypatch, module, name, value, reads):
    """G-keys2: each constant a collision table reads, changed alone, changes ``_cr_key``, ``_hot_key`` (electrons, ions)
    and ``_escape_key`` where it is read, and only there; so does ``Params.photoelectron_partition``."""
    mol, p = _mol("C24H12 (18)"), Params()
    before = _keys(mol, p)
    monkeypatch.setattr(module, name, value)
    after = _keys(mol, p)
    where = ("cr", "e", "ion", "esc")
    for w, a, b in zip(where, before, after):
        assert (a != b) == (reads == "all" or w in reads.split()), (name, w)
    monkeypatch.undo()
    other = _keys(mol, replace(p, photoelectron_partition=0.55))
    assert [a != b for a, b in zip(before, other)] == [True, True, False, True]


# -- F-1, F-2, J1 ----------------------------------------------------------------------------------------------------
def test_cr_grid_to_the_top_heat_node_changes_nothing(monkeypatch):
    """G-emax (F-1): ``cr_passages`` with the E* grid to 320 eV (the top of HEAT_NODES_EV) against 512 eV: k_node, beyond
    and heat agree to 1e-12 (relative); so do the thermal ions' (``impact.thermal_ion_passages``)."""
    mol, p = _mol("C24H12 (18)"), Params(cosmic_rays=True)
    out = {}
    for e_max in (320.0, 512.0):
        monkeypatch.setattr(P, "CR_E_MAX_EV", e_max)
        out[e_max] = P.cr_passages(mol, 0, p, "L")
    (k3, b3, h3), (k5, b5, h5) = out[320.0][:3], out[512.0][:3]
    np.testing.assert_allclose(k3, k5, rtol=1e-12, atol=1e-12 * k5.max())
    assert b3 / b5 == pytest.approx(1.0, abs=1e-12) and h3 / h5 == pytest.approx(1.0, abs=1e-12)
    for el in ("He", "Fe"):            # the thermal ions at 1e7 K, whose deposits reach the top cell (review finding 4)
        (k3, b3, h3), (k5, b5, h5) = (
            P._passage_nodes({el: im.thermal_ion_passages(54, el, 1e7, nh=18, e_max=e, de=1.0, dz_max=15)[0]}, 54)[:3]
            for e in (320.0, 512.0))
        np.testing.assert_allclose(k3, k5, rtol=1e-12, atol=1e-12 * k5.max())
        assert b5 > 0.0 and abs(b3 / b5 - 1.0) < 1e-12 and abs(h3 / h5 - 1.0) < 1e-12


def _pop1(params, name="C24H12 (18)"):
    import v400_records

    by = {m.name: m for m in P.library_v400(v400_records.records())}
    return P.Population([by[name]], {"all": (1.0, 1e4)}, params=params, cache_dir=v400_records.cache_dir())


def test_cosmic_rays_at_zero_zeta_are_bitwise_the_population_without_them():
    """F-2: with ``Params.cosmic_rays`` and zeta = 0 the cell has no passages, keeps its plain shape and live set, and
    every result is bitwise the population's without the flag, for either chain; with zeta > 0 every charge is live.
    The flag is the default since L1 (the user's D8), so the defaults at zeta = 0 are unchanged by it."""
    assert Params().cosmic_rays
    for chain in ("charge_averaged", "joint"):
        a, b = _pop1(Params(cosmic_rays=False, hydrogen_chain=chain)), _pop1(Params(cosmic_rays=True, hydrogen_chain=chain))
        for env in (Environment("dark", 1e-3, 1.0, 1e-4, 10.0, None), Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None)):
            assert np.array_equal(a.charge_matrix(env), b.charge_matrix(env))
            da, db = a.destruction_rates(env), b.destruction_rates(env)
            assert set(da) == set(db) and all(np.array_equal(da[k], db[k]) for k in da)
            assert np.array_equal(a.photoelectric_heating(env)[0], b.photoelectric_heating(env)[0])
            assert b._shape(env) == P.field_shape(env) and not isinstance(b._shape(env), P._PassageShape)
    lit = replace(env, zeta_cr=1e-16)
    assert isinstance(b._shape(lit), P._PassageShape) and np.array_equal(b._live(b._shape(lit)), b.present)


def test_all_charges_live_adds_states_and_no_rate():
    """``Params.all_charges_live`` (gsd.pah_kernels; clean-up topic 7, the user's option (b)): every charge is live in a
    cell without passages, for either chain; the states it adds hold no molecules and the others' fractions are
    unchanged to 1e-12."""
    env = Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None)
    for chain in ("charge_averaged", "joint"):
        a = _pop1(Params(hydrogen_chain=chain))
        b = _pop1(Params(hydrogen_chain=chain, all_charges_live=True))
        assert np.array_equal(b._live(b._shape(env)), b.present)
        added = b.present & ~a._live(a._shape(env))
        assert added.any()
        fa, fb = a.charge_matrix(env), b.charge_matrix(env)
        assert np.all(fb[added] == 0.0) and np.abs(fa - fb).max() < 1e-12


def test_cosmic_rays_bring_their_uv_field():
    """G-CRUV (ii) (J1, the user's D5a(b)): with cosmic rays on and zeta > 0 the cell's field gains the CR-UV part at
    ``cr_uv.scale(zeta)`` (a "sum" with the star at weight 1; at G0 = 0 the CR-UV field alone), unless it holds one;
    idempotent; zeta = 0 leaves the cell as it is. The population's field is the star's plus scale(zeta) x the unit
    CR-UV field."""
    from pycalima.pahchem import cr_uv

    pop = _pop1(Params(cosmic_rays=True))
    diffuse = Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None, zeta_cr=1e-16)
    cell = pop._cell_env(diffuse)
    shape = P.field_shape(cell)
    assert shape[0] == "sum" and P.has_cr_uv(shape) and pop._cell_env(cell) == cell
    (star, w_star), (cr, w_cr) = shape[1]
    assert star == P.field_shape(replace(diffuse, zeta_cr=0.0)) and w_star == 1.0
    assert cr[:3] == ("cr_uv", "heays17", 0.5) and w_cr * diffuse.g0 == pytest.approx(cr_uv.scale(1e-16), rel=1e-12)
    want = diffuse.g0 * P._unit_field(star).flux_on(P.E_PH) + cr_uv.scale(1e-16) * P._unit_field(cr).flux_on(P.E_PH)
    np.testing.assert_allclose(P.env_field(cell).flux_on(P.E_PH), want, rtol=1e-12, atol=0.0)
    dark = pop._cell_env(Environment("dark", 0.0, 1.0, 1e-4, 10.0, None, zeta_cr=1e-16))
    assert dark.field_cr_uv == "heays17" and dark.g0 == pytest.approx(cr_uv.scale(1e-16))
    lit = cr_uv.environment("dark", 1e-16, 1.0, 1e-4, 10.0, zeta_cr=1e-16)
    assert pop._cell_env(lit) == lit and pop._cell_env(replace(diffuse, zeta_cr=0.0)) == replace(diffuse, zeta_cr=0.0)
    assert P.has_cr_uv(("sum", ((("draine",), 1.0), (("cr_uv", "heays17", 0.5, "x"), 0.1)))) and not P.has_cr_uv(("draine",))


# -- M1 ---------------------------------------------------------------------------------------------------------------
def test_knockout_threshold_variant_is_keyed_and_raises_the_knock_outs():
    """M1 (the user's D11): ``Params.knockout_t0 = "micelotta10"`` (7.5 eV for C and H) changes the ions' hot key and
    nothing else, and knocks out more C than Stockett+15's 23.3 eV (orders of magnitude at 3e4 K); an unknown name
    raises."""
    mol, p = _mol("C24H12 (18)"), Params()
    q = replace(p, knockout_t0="micelotta10")
    assert [a != b for a, b in zip(_keys(mol, p), _keys(mol, q))] == [False, False, True, False]
    ko = [P.hot_ion_passages(mol, 0, 3e4, "H+", x)[-1]["C"] for x in (p, q)]
    assert ko[1] > 100.0 * ko[0] > 0.0
    with pytest.raises(ValueError):
        P.hot_ion_passages(mol, 0, 3e4, "H+", replace(p, knockout_t0="x"))


def test_population_hot_ion_cache_keys_on_params():
    """Review finding 3: two Populations sharing one molecule (charge_ladder "library", no calibration), one per
    ``Params.knockout_t0``, each get their own knock-outs through the Population cache (``prepare_hot``,
    ``_hot_rates``), equal to ``hot_ion_passages``' to 1e-12."""
    import v400_records

    mol = {m.name: m for m in P.library_v400(v400_records.records())}["C24H12 (18)"]
    pa = Params(hot_gas=True, charge_ladder="library", threshold_calibration="none")
    pb = replace(pa, knockout_t0="micelotta10")
    pops = [P.Population([mol], {"all": (1.0, 1e4)}, params=x) for x in (pa, pb)]
    assert pops[0].library[0] is pops[1].library[0]
    env = Environment("warm", 1.0, 0.1, 0.1, 3e4, None, ions=(("H+", 1.0),))
    ko = []
    for pop, x in zip(pops, (pa, pb)):
        got = pop._hot_rates(env)["knockout_c"][0, -pop.zmin]
        want = P.hot_ion_passages(pop.library[0], 0, 3e4, "H+", x)[-1]["C"]
        assert abs(got / want - 1.0) < 1e-12
        ko.append(got)
    assert ko[1] > 100.0 * ko[0]


def test_cr_uv_signature_follows_its_field_version(monkeypatch):
    """Review finding 2: ``cr_uv.signature`` changes with FIELD_VERSION, and a "sum" given a part with a stale signature
    is keyed on the current one (``field_shape``), since its field is built anew."""
    from pycalima.pahchem import cr_uv

    now = cr_uv.signature("heays17")
    stale = (("cr_uv", "heays17", 0.5, "0000000000000000"), 1.0)
    env = Environment("dark", 1e-3, 1.0, 1e-4, 10.0, None, field_sum=((("draine",), 1.0), stale))
    assert P.field_shape(env)[1][1][0] == ("cr_uv", "heays17", 0.5, now)
    monkeypatch.setattr(cr_uv, "FIELD_VERSION", cr_uv.FIELD_VERSION + 1)
    cr_uv.signature.cache_clear()
    try:
        assert cr_uv.signature("heays17") != now
    finally:
        monkeypatch.undo()
        cr_uv.signature.cache_clear()
    assert cr_uv.signature("heays17") == now


def test_cosmic_rays_keep_the_old_star_nodes():
    """Review finding 1: a G0 0.01 cell with optical_isrf 1 has the same multiphoton nodes (``g0_nodes``) with cosmic
    rays (its shape a "sum" with the CR-UV) as without, and they bracket its G0."""
    pop = _pop1(Params())
    env = Environment("dense", 0.01, 1e3, 1e-3, 20.0, None, optical_isrf=1.0)
    plain, lit = pop.cell_shape(env), pop.cell_shape(replace(env, zeta_cr=1e-16))
    assert plain[0] == "draine" and lit[0] == "sum"
    nodes = P.g0_nodes(lit)
    assert np.array_equal(nodes, P.g0_nodes(plain)) and nodes[0] < env.g0 < nodes[-1]


# -- K2 ---------------------------------------------------------------------------------------------------------------
def test_beb_hf_ionisation_moves_ionisations_to_excitations_and_is_keyed():
    """K2 (the user's D6(b)): ``Params.electron_ionisation = "beb_hf"`` keeps every collision (the passages' total), keeps
    sigma_BEB / sigma_model (<= 1) of the valence ionisations and leaves the rest at dz = 0; it changes the electron keys
    (CR, hot electrons, escape) and not the ions'. The shares lie in (0, 1], 1 at the lowest T."""
    mol, p = _mol("C24H12 (18)"), Params()
    q = replace(p, electron_ionisation="beb_hf")
    f = P.beb_ion_share(mol, q)
    shares = np.array([f(t) for t in P.BEB_T_GRID])
    assert P.beb_ion_share(mol, p) is None and np.all((shares > 0.0) & (shares <= 1.0)) and shares[0] == 1.0
    assert [a != b for a, b in zip(_keys(mol, p), _keys(mol, q))] == [True, True, False, True]
    a, b = P.hot_passages(mol, 0, p, 1e5), P.hot_passages(mol, 0, q, 1e5)
    assert b[0].sum() + b[1] == pytest.approx(a[0].sum() + a[1], rel=1e-9)
    assert b[0][1:].sum() < 0.95 * a[0][1:].sum()
    with pytest.raises(ValueError):
        P.beb_ion_share(mol, replace(p, electron_ionisation="x"))


def test_passage_routing_moves_products_to_beyond_and_conserves_the_passages():
    """H2 (the user's D2b): ``Params.passage_multifragmentation`` moves products inside the E* grid to "beyond" and loses
    none (k + beyond the same to 1e-12 under every routing). "fragmentation_chain" moves only products with E* >= 30 eV,
    with min(1, C_FC); "chabot20" none of a neutral C24H12's dz = 0, 1 products (Q / N_C below 3/60); both raise the
    beyond rate over "grid_top" and lower the heat; the routing is in the passage keys; an unknown one raises. The
    beyond carbon (D3 book): N_C per passage under "grid_top" and "chabot20", between the beyond passages past the
    grid (N_C each) and N_C per passage under "fragmentation_chain"; its per-product carbon is min(N_C, C_FC)."""
    mol = _mol("C24H12 (18)")
    out = {}
    for r in P.PASSAGE_ROUTINGS:
        p = Params(passage_multifragmentation=r)
        out[r] = P.cr_passages(mol, 0, p, "L")
        assert len({P._cr_key(mol, 0, Params(passage_multifragmentation=q), "L") for q in (r, "grid_top")}) == (1 if r == "grid_top" else 2)
    k0, b0, h0, c0 = out["grid_top"][:4]
    assert abs(c0 / (mol.nc * b0) - 1.0) < 1e-12
    for r in ("fragmentation_chain", "chabot20", "hybrid"):
        k, b, h, c = out[r][:4]
        assert abs((k.sum() + b) / (k0.sum() + b0) - 1.0) < 1e-12
        assert b > b0 and h < h0 and np.all(k <= k0 * (1 + 1e-12))
    assert abs(out["chabot20"][3] / (mol.nc * out["chabot20"][1]) - 1.0) < 1e-12
    cf, bf = out["fragmentation_chain"][3], out["fragmentation_chain"][1]
    assert mol.nc * b0 < cf <= mol.nc * bf * (1 + 1e-12)
    kf = out["fragmentation_chain"][0]
    nxt = np.append(P.HEAT_NODES_EV[1:], np.inf)
    low = nxt < P.PASSAGE_FC_MIN_EV                    # nodes whose split cells end below 30 eV
    np.testing.assert_allclose(kf[:, low], k0[:, low], rtol=1e-12, atol=0.0)
    pc = P.passage_destruction(mol, 0, Params(passage_multifragmentation="chabot20"), np.arange(0.0, 320.0), 3)
    assert not pc[0][:2].any() and pc[0][2].any() and np.array_equal(pc[1], mol.nc * pc[0])
    e = np.arange(0.0, 320.0)
    fc = Params(passage_multifragmentation="fragmentation_chain")
    pf, cf = (x[0] for x in P.passage_destruction(mol, 0, fc, e, 1))
    assert np.all((pf >= 0.0) & (pf <= 1.0)) and not pf[:30].any() and np.all(np.diff(pf[30:]) >= -1e-12)
    c_fc = P.passage_fc_carbon(mol, 0, fc, e[30:])
    assert np.array_equal(cf[30:], np.minimum(mol.nc, c_fc)) and np.array_equal(pf[30:], np.minimum(1.0, c_fc))
    with pytest.raises(ValueError, match="passage_multifragmentation"):
        P.cr_passages(mol, 0, Params(passage_multifragmentation="x"), "L")


def test_default_routing_is_grid_top_and_the_passages_of_d74443d():
    """The user's decision of 2026-12-18 (holding position D2b(i), UNRESOLVED U49): the default routing is "grid_top",
    the passages of d74443d, before H2 (review 7-H, finding 5: stored there by its tree, so the test can fail), for
    C24H12 at z 0 and +2: ``cr_passages`` (L, H), ``hot_passages`` (1e5 K) and ``hot_ion_passages`` (H+, 3e4 K). Bitwise
    on the machine that wrote them (macOS arm64); across platforms k_node and heat to 1e-13 of their largest entry
    (Linux x86-64: <= 8e-15) and beyond to 1e-3 (the thermal electrons' is ~1e-12 of their passages, a round-off
    remainder: 1.3e-4 on Linux), where "fragmentation_chain" moves k_node by >= 1.7e-3 and beyond by > 20x. The beyond
    carbon N_C per beyond passage, and no gas-side book (nothing routed, no charge-beyond product: C24H12 is not
    emission-limited)."""
    mol, p = _mol("C24H12 (18)"), Params(hot_gas=True)
    assert Params().passage_multifragmentation == "grid_top"
    ref = np.load(Path(__file__).parent / "data" / "pahchem_passages_d74443d.npz")
    calls = {"crL": lambda z: P.cr_passages(mol, z, p, "L"), "crH": lambda z: P.cr_passages(mol, z, p, "H"),
             "e1e5": lambda z: P.hot_passages(mol, z, p, 1e5), "Hp3e4": lambda z: P.hot_ion_passages(mol, z, 3e4, "H+", p)}
    for z in (0, 2):
        for k, f in calls.items():
            a = f(z)
            for i, nm in enumerate(("k_node", "beyond", "heat")):
                x, y = np.asarray(a[i], dtype=float), ref[f"{z}/{k}/{nm}"]
                if nm == "beyond":
                    np.testing.assert_allclose(x, y, rtol=1e-3, atol=0.0, err_msg=f"{z} {k}")
                else:
                    np.testing.assert_allclose(x, y, rtol=0.0, atol=1e-13 * np.abs(y).max(), err_msg=f"{z} {k} {nm}")
            assert a[3] == mol.nc * a[1] and a[4] == 0.0 and a[5] == 0.0 and not a[6].any()


@pytest.mark.slow
def test_anderson_takes_few_map_evaluations_in_the_dark_cell(monkeypatch):
    """Clean-up topic 9, E2: the charge and proton fixed point of C24H12 in the dark cell at zeta 1e-16 (n_e 1e-3,
    15 K, no photons) takes at most 25 evaluations of the map (18 for C24H12 + C54H18 in the topic 9 scan), every row
    summing to 1."""
    calls, run = [0], P._anderson

    def counted(g, *a, **k):
        def g_(x):
            calls[0] += 1
            return g(x)
        return run(g_, *a, **k)

    monkeypatch.setattr(P, "_anderson", counted)
    f = _pop1(Params()).charge_matrix(Environment("dark", 0.0, 1e4, 1e-3, 15.0, 40000, zeta_cr=1e-16))
    assert 0 < calls[0] <= 25, calls[0]
    assert np.allclose(f.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)


@pytest.mark.slow
def test_proton_fixed_point_converges_where_the_extrapolation_overshot(monkeypatch):
    """``_anderson``'s safeguard (ANDERSON_LN_MAX): C54H18 in the dark cell (G0 1e-3 Draine, zeta 1e-16) with a
    negligible CR-UV part, under "fragmentation_chain" (pinned: under the default "grid_top" the guard does not fire
    here, review 7-H finding 2). The mixed rows put the molecules on a top charge holding ~1e-15 (226 iterations, and
    none converged in 400 in the cell the fix was made on); the guard rejects them (3 times) and the fixed point takes
    37. It converges, each row summing to 1 and within 1e-6 of the cell with the CR-UV part at 1e-29."""
    from pycalima.pahchem import cr_uv

    calls, rejects, run = [0], [0], P._anderson

    def counted(g, *a, **k):
        def g_(x):
            calls[0] += 1
            return g(x)
        return run(g_, *a, **k)

    monkeypatch.setattr(P, "_anderson", counted)
    monkeypatch.setattr(P, "_anderson_rejected", lambda what, r: rejects.__setitem__(0, rejects[0] + 1))
    pop = _pop1(Params(passage_multifragmentation="fragmentation_chain"), "C54H18 (37)")
    sig = cr_uv.signature("heays17")
    env = Environment("dark", 1e-3, 1.0, 1e-4, 10.0, None, zeta_cr=1e-16)
    f = []
    for w in (1e-30, 1e-29):
        f.append(pop.charge_matrix(replace(env, field_sum=((("draine",), 1.0), (("cr_uv", "heays17", 0.5, sig), w)))))
        if w == 1e-30:
            assert rejects[0] >= 1 and calls[0] < 100, (rejects[0], calls[0])
    assert abs(f[0].sum() - 1.0) < 1e-12
    np.testing.assert_allclose(f[0], f[1], rtol=0.0, atol=1e-6)


# -- review 7-H: the gas's books of the beyond passages, D3's Cp_atoms clause ------------------------------------------
def test_gas_books_of_the_passages_do_not_depend_on_the_routing():
    """Review 7-H, finding 1: a routing moves products to beyond (the molecule's fate), not what the gas spends. Per state
    (C24H12 z 0 and +2; cosmic rays L and thermal electrons at 1e5 K), the passages with known E* and dz, followed or
    not, are the same under every routing: by dz, k_node[dz].sum() + gas_k[dz], and their E*, heat + gas_heat, to 1e-12
    (relative); "grid_top" books nothing on the gas's side."""
    mol = _mol("C24H12 (18)")
    for z in (0, 2):
        for call in (lambda q: P.cr_passages(mol, z, q, "L"), lambda q: P.hot_passages(mol, z, q, 1e5)):
            out = {r: call(Params(hot_gas=True, passage_multifragmentation=r)) for r in P.PASSAGE_ROUTINGS}
            g = out["grid_top"]
            assert g.gas_heat == 0.0 and not g.gas_k.any()
            by_dz = g.k_node.sum(axis=1)
            for r in ("fragmentation_chain", "chabot20", "hybrid"):
                a = out[r]
                assert a.gas_heat > 0.0 and a.gas_k.any() and a.beyond > g.beyond
                np.testing.assert_allclose(a.k_node.sum(axis=1) + a.gas_k[:by_dz.size], by_dz, rtol=1e-12, atol=0.0)
                assert not a.gas_k[by_dz.size:].any()
                assert abs((a.heat + a.gas_heat) / g.heat - 1.0) < 1e-12


def test_gas_rates_take_the_routed_passages():
    """Review 7-H, finding 1, in ``gas_rates``: at the same charge fractions (C24H12 at 1e5 K with cosmic rays, f pinned
    to grid_top's), "lambda_coll" and "electron_source" + "electron_overflow" are the same under every routing to 1e-12
    (relative), and "electron_source" alone to 1e-12 of the electrons the passages free (C24H12 is not
    emission-limited: no step lands past the top in the chain and outside it differently)."""
    import v400_records

    by = {m.name: m for m in P.library_v400(v400_records.records())}
    env = Environment("hot", 1.0, 1.0, 1.0, 1e5, 40000, zeta_cr=1e-16)
    out, f0 = {}, None
    for r in P.PASSAGE_ROUTINGS:
        pop = P.Population([by["C24H12 (18)"]], {"all": (1.0, 1e4)},
                           params=Params(hot_gas=True, passage_multifragmentation=r), cache_dir=_cache_dir())
        if f0 is None:
            f0, fd0, p0 = pop.charge_matrix(env), pop._charge_deh(env), pop.intact_fractions(env)
        pop.charge_matrix, pop._charge_deh, pop.intact_fractions = (lambda e: f0), (lambda e: fd0), (lambda e: p0)
        out[r] = pop.gas_rates(env, [1e-7])
        ps = pop._passages(env)
        out[r]["freed"] = 1e-7 * float((f0 * (np.arange(1, ps["k"].shape[0] + 1)[:, None, None] * ps["k"]).sum(axis=0)).sum())
    g = out["grid_top"]
    assert g["lambda_coll"] > 0.0 and g["freed"] > 0.0
    for r in ("fragmentation_chain", "chabot20", "hybrid"):
        a = out[r]
        assert abs(a["lambda_coll"] / g["lambda_coll"] - 1.0) < 1e-12
        tot = lambda d: d["electron_source"] + d["electron_overflow"]                     # noqa: E731
        assert abs(tot(a) - tot(g)) <= 1e-12 * g["freed"]
        assert abs(a["electron_source"] - g["electron_source"]) <= 1e-12 * g["freed"]
        assert a["freed"] < g["freed"]                                     # the routed ones left the chain's steps


def test_charge_beyond_passages_of_an_emission_limited_top_book_their_c_plus():
    """Review 7-H, finding 3 (D3's Cp_atoms clause) on a synthetic passage spectrum with products past CR_DZ_MAX:
    without ``top_dz`` (a molecule whose step past the top explodes) the charge-beyond products inside the E* grid lose
    N_C each; with it (an emission-limited top) they book ``past`` = sum n max(dz - top_dz, 0) charges past the top
    instead and no carbon. The rest (k_node, beyond, heat, the gas's books) is the same; the products past the E* grid
    keep N_C, and the gas books every charge-beyond product inside it."""
    from types import SimpleNamespace

    rng = np.random.default_rng(7)
    e = np.arange(0.0, 400.0)                                       # past HEAT_NODES_EV's top (320 eV)
    d = P.CR_DZ_MAX + 6
    R = rng.random((d + 1, e.size)) * 1e-20
    ps = {"e": SimpleNamespace(e=e, de=1.0, P=R, beyond=3e-19)}
    nc, top_dz = 100, P.CR_DZ_MAX + 2
    a, b = P._passage_nodes(ps, nc), P._passage_nodes(ps, nc, top_dz=top_dz)
    inside = e <= P.HEAT_NODES_EV[-1]
    n = R[P.CR_DZ_MAX + 1:, inside].sum(axis=1)
    dz = np.arange(P.CR_DZ_MAX + 1, d + 1)
    assert np.array_equal(a.k_node, b.k_node) and a.beyond == b.beyond and a.heat == b.heat
    assert a.gas_heat == b.gas_heat and np.array_equal(a.gas_k, b.gas_k)
    np.testing.assert_allclose(a.gas_k[P.CR_DZ_MAX + 1:], n, rtol=1e-12, atol=0.0)
    assert a.past == 0.0 and abs(a.beyond_c / (nc * a.beyond) - 1.0) < 1e-12
    assert abs(b.past / float(n @ np.maximum(dz - top_dz, 0)) - 1.0) < 1e-12
    assert abs((a.beyond_c - b.beyond_c) / (nc * n.sum()) - 1.0) < 1e-12


# -- topic 7-R, phase 2: the "hybrid" routing ---------------------------------------------------------------------------
HYBRID = Params(hot_gas=True, passage_multifragmentation="hybrid")
#: the C2H2 settings of phase 3: topic 6's, routing phase 1's high-A fit, and a 5 eV bound
PERI = {"topic6": (7.86, 7.05, 53.6), "fit_b": (7.86, 7.05, 135.0), "bound5": (5.0, 5.0, 53.6)}


def test_member_chain_on_one_ladder_is_fragmentation_chain():
    """``impact.MemberChain`` with ``FragmentationChain``'s graph (one charge, the H ladder: dest = min(h + x_H, N_H),
    unit degeneracy scale, its survival per member and kT) gives its carbon and hydrogen to 1e-12 (C24H12 z +1,
    Micelotta's channels); its P_C lies in [0, min(1, C)] (at least one C per carbon-losing chain)."""
    mol = _mol("C24H12 (18)")
    from types import SimpleNamespace

    sp = mol.species[1]
    spec = SimpleNamespace(freqs_cm=sp.freqs_cm, einstein_a=P._einstein_a(sp, Params()), nh=mol.nh)
    fc = im.FragmentationChain(spec, P.passage_fc_channels(mol.nh), e_max_ev=120.0, de_ev=0.5, nh=mol.nh)
    m = mol.nh + 1
    hc = np.array([c.hydrogen for c in fc.channels])
    dest = np.minimum(np.arange(m)[None, :] + hc[:, None], m - 1)
    mc = im.MemberChain(fc.e, fc.channels, fc._k, np.ones(dest.shape), fc._enabled, dest, fc._p_diss_h,
                        np.broadcast_to(fc.kt_ev, (m, fc.e.size)))
    np.testing.assert_allclose(mc.carbon, fc.carbon, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(mc.hydrogen, fc.hydrogen, rtol=1e-12, atol=0.0)
    assert np.all(mc.p_destroyed >= 0.0) and np.all(mc.p_destroyed <= np.minimum(1.0, mc.carbon) * (1 + 1e-12))
    with pytest.raises(ValueError):
        im.MemberChain(fc.e, fc.channels, fc._k, np.ones(dest.shape), fc._enabled, dest + m, fc._p_diss_h,
                       np.broadcast_to(fc.kt_ev, (m, fc.e.size)))


def _h_first(mol, q, params):
    """E* grid, E' (the E* left once the chain's H are lost, running maximum) and E1 of the hybrid's switch."""
    ch = P.passage_hybrid_chain(mol, q, params)
    ep = np.maximum.accumulate(np.maximum(ch.e - ch.hydrogen * (params.h_even[0] + P.PASSAGE_MF_H_KE_EV), 0.0))
    return ch.e, ep, P.PASSAGE_MF_EV_PER_C * mol.nc


@pytest.mark.parametrize("peri", list(PERI))
def test_hybrid_probability_is_bounded_monotone_and_one_above_the_switch(peri):
    """"hybrid" (``passage_hybrid``), C24H12 z 0, +1, +2, each C2H2 setting, and C66H18 z 0 (folds, H-rich): P in
    [0, 1], non-decreasing in E* (to 1e-9: grid round-off), C in [0, N_C]. The "H first" switch is smooth: no step
    where it opens (E' = E1 = PASSAGE_MF_EV_PER_C N_C: P step < 0.02, C step < 0.5 per 0.5 eV) and no P step above
    0.15 anywhere (the 1.3 (N_C + N_H) step was 0.65 for C24H12); from E' = PASSAGE_MF_WINDOW E1, P = 1 and C >= 1
    (no product destroyed with less than one carbon, review P2 R2). ``passage_destruction``'s P in [0, 1], C in
    [0, N_C P], no product past the top routed."""
    p = replace(HYBRID, c2h2_peri=PERI[peri])
    for name, qs in (("C24H12 (18)", (0, 1, 2)), ("C66H18 (713)", (0,))):
        mol = _mol(name)
        for q in qs:
            e, ep, e1 = _h_first(mol, q, p)
            pc, c, p1, _ = P.passage_hybrid(mol, q, p, e)
            assert np.all((pc >= 0.0) & (pc <= 1.0)) and np.all(np.diff(pc) >= -1e-9), (name, q)
            assert np.all((c >= 0.0) & (c <= mol.nc)) and np.all((p1 >= 0.0) & (p1 <= pc + 1e-12))
            assert np.max(np.diff(pc)) < 0.15, (name, q, e[np.argmax(np.diff(pc))])
            i = int(np.argmax(ep > e1))
            assert i > 0 and pc[i] - pc[i - 1] < 0.02 and abs(c[i] - c[i - 1]) < 0.5, (name, q, e[i])
            full = ep >= P.PASSAGE_MF_WINDOW * e1
            assert np.all(pc[full] == 1.0) and np.all(c[full] >= 1.0), (name, q)
            if name.startswith("C24"):
                assert full.any()
        for z in qs[::2]:
            Pr, Cr = P.passage_destruction(mol, z, p, np.arange(0.0, 320.5, 0.5), P.CR_DZ_MAX + 1)
            assert np.all((Pr >= 0.0) & (Pr <= 1.0)) and np.all((Cr >= 0.0) & (Cr <= mol.nc * Pr * (1 + 1e-12)))
            assert not Pr[max(mol.charges) - z + 1:].any() and not Cr[max(mol.charges) - z + 1:].any()


def test_hybrid_switch_of_large_h_rich_pahs_comes_after_the_h_shell():
    """"H first" (U50): for an H-rich large PAH the switch opens near 1.3 N_C + 5.4 N_H (C96H24: 254 eV, against
    156 eV under the 1.3 (N_C + N_H) switch), within 3 %; below it P is the chain's own (folds included) and the
    switch adds nothing; above, the weight is linear in ln E' (on the carbon, C_chain + w (C_12 - C_chain): E' from E1 to
    the grid's top, 1.5 E1)."""
    mol = _mol("C96H24 (108)")
    e, ep, e1 = _h_first(mol, 0, HYBRID)
    i = int(np.argmax(ep > e1))
    target = P.PASSAGE_MF_EV_PER_C * mol.nc + 5.4 * mol.nh
    assert abs(e[i] / target - 1.0) < 0.03, (e[i], target)
    ch = P.passage_hybrid_chain(mol, 0, HYBRID)
    pc, c, _, _ = P.passage_hybrid(mol, 0, HYBRID, e)
    assert np.array_equal(pc[:i], ch.p_destroyed[:i]) and np.array_equal(c[:i], np.minimum(mol.nc, ch.carbon[:i]))
    m = mol
    nf = ep / P.PASSAGE_MF_BOND_EV * (5.0 / 6.0)                     # eq. 12 at q = 0, then eq. 15
    c12 = np.where(nf <= 2.0, nf, m.nc - 2.0 * (m.nc - nf) / np.maximum(nf, 2.0))
    k = (ep > 1.01 * e1) & (ep < 2.99 * e1) & (c12 > ch.carbon + 0.1) & (c < m.nc)
    assert k.sum() > 20
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (c - ch.carbon) / (c12 - ch.carbon)
    np.testing.assert_allclose(w[k], np.log(ep[k] / e1) / np.log(P.PASSAGE_MF_WINDOW), rtol=1e-9, atol=0.0)


def test_hybrid_takes_c2h2_through_params_alone():
    """The pericondensed C2H2 of the hybrid is ``Params.c2h2_peri``: the chain's C2H2 channels carry its E0 (z +1, and
    +2 with +1 below it) and dS; another value (phase 1's fit B, the 5 eV bound) changes the cations' P_C, their passages and keys, and not
    the neutral's chain (no C2H2 for q <= 0) nor any "grid_top" passage."""
    mol = _mol("C24H12 (18)")
    e = np.arange(0.0, 320.5, 0.5)
    for q in (1, 2):
        for v in PERI.values():
            ch = P.passage_hybrid_chain(mol, q, replace(HYBRID, c2h2_peri=v))
            c2 = [c for c in ch.channels if c.name == "C2H2"]     # a dication's chain reaches z +1 by proton emission
            assert {c.e0_ev for c in c2} == ({v[0], v[1]} if q == 2 else {v[0]})
            assert all(c.ds_j_mol_k == v[2] and c.carbon == 2 for c in c2)
    base = P.passage_hybrid(mol, 1, HYBRID, e)[0]
    for v in ("fit_b", "bound5"):
        p = replace(HYBRID, c2h2_peri=PERI[v])
        assert np.all(P.passage_hybrid(mol, 1, p, e)[0] >= base - 1e-12) and np.any(P.passage_hybrid(mol, 1, p, e)[0] > 2 * base + 1e-6)
        assert np.array_equal(P.passage_hybrid(mol, 0, p, e)[0], P.passage_hybrid(mol, 0, HYBRID, e)[0])
        assert P._cr_key(mol, 1, p, "L") != P._cr_key(mol, 1, HYBRID, "L")
        assert P.cr_passages(mol, 1, p, "L").beyond > P.cr_passages(mol, 1, HYBRID, "L").beyond
        g = replace(p, passage_multifragmentation="grid_top")
        assert np.array_equal(P.cr_passages(mol, 1, g, "L").k_node, P.cr_passages(mol, 1, Params(hot_gas=True), "L").k_node)


def test_hybrid_charge_separation_is_an_opt_in_on_dications():
    """``Params.passage_charge_separation`` (off by default): off, no C2H2+ channel and the hybrid's keys and passages
    (on a fresh cache); on, it adds C2H2+ at
    q >= 2 only (charge_separation_barrier: coronene's 7.0 / 3.8 eV at q 2 / 3, 0 or more), so the chains of q <= 1
    are bitwise unchanged and the dication's P_C rises; the keys differ. The products past the top stay with the
    population's Coulomb routing under both."""
    mol = _mol("C24H12 (18)")
    assert Params().passage_charge_separation is False
    # the larger of Huo's dissociation-energy law and Holm+11's barrier law (U51): coronene 7.0 / 4.54 / 3.95 eV at
    # q 2 / 3 / 4; it vanishes only past q = 2.19 sqrt(N_C) (C216: q 33, above its top 29), where the first law alone
    # reached 0 at q 13
    assert P.charge_separation_barrier(24, 2) == pytest.approx(7.0, rel=1e-12)
    assert P.charge_separation_barrier(24, 3) == pytest.approx(6.30 - 2.88 * 3 / np.sqrt(24), rel=1e-12)
    assert abs(P.charge_separation_barrier(24, 3) - 4.536) < 1e-3 and abs(P.charge_separation_barrier(24, 4) - 3.948) < 1e-3
    assert P.charge_separation_barrier(216, 13) > 3.0 and P.charge_separation_barrier(216, 29) > 0.5
    assert P.charge_separation_barrier(216, 33) == 0.0
    on, e = replace(HYBRID, passage_charge_separation=True), np.arange(0.0, 320.5, 0.5)
    # off (the default): no C2H2+ channel in any chain, built afresh (a cache-free copy, so nothing is shared with
    # the chains below), and the hybrid's keys and passages
    off = Params(hot_gas=True, passage_multifragmentation="hybrid", passage_charge_separation=False)
    fresh = replace(mol, _cache={})
    for q in (2, 3):
        assert not any(c.name == "C2H2+" for c in P.passage_hybrid_chain(fresh, q, off).channels)
        assert any(c.name == "C2H2+" for c in P.passage_hybrid_chain(fresh, q, on).channels)
    for z in (0, 2):
        assert P._cr_key(fresh, z, off, "L") == P._cr_key(mol, z, HYBRID, "L")
        a, b = P.cr_passages(mol, z, HYBRID, "L"), P.cr_passages(fresh, z, off, "L")
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    for q in (0, 1):
        assert all(np.array_equal(x, y) for x, y in zip(P.passage_hybrid(mol, q, on, e), P.passage_hybrid(mol, q, HYBRID, e)))
    assert any(c.name == "C2H2+" for c in P.passage_hybrid_chain(mol, 2, on).channels)
    pc_on, pc_off = P.passage_hybrid(mol, 2, on, e)[0], P.passage_hybrid(mol, 2, HYBRID, e)[0]
    assert np.all(pc_on >= pc_off - 1e-12) and np.any(pc_on > 1.5 * pc_off + 1e-12)
    assert P._cr_key(mol, 2, on, "L") != P._cr_key(mol, 2, HYBRID, "L")


def test_hybrid_chains_travel_to_the_workers():
    """``_hybrid_warm`` builds a state's product chains in the parent and ``_light`` sends them, alone and small, with
    the molecule to the worker processes (else each job rebuilds them: C216H36 ~30 per state, ion and T); none for
    another routing."""
    import pickle

    mol = _mol("C24H12 (18)")
    P._hybrid_warm([(mol, 0)], HYBRID)
    lt = P._light(mol, HYBRID)
    keys = set(lt._cache)
    assert keys == {("passage_hybrid", q, HYBRID) for q in range(0, max(mol.charges) + 1)}
    assert len(pickle.dumps(dict(lt._cache))) < 1e6
    assert not P._light(mol, Params(hot_gas=True))._cache


def test_member_chain_on_a_hand_solvable_graph():
    """``impact.MemberChain`` on three members (0: q 1, 1: q 1 one H lost, 2: q 0), unit rates and survival, kT 0, a 1 eV
    grid (no interpolation): H (degeneracy 2, 0 -> 1), Hp (0 -> 2, a cross-charge destination), C (1 C, 0 -> 0), C2
    (2 C, 1 -> 1) and a terminal fold (2, 0 C). Carbon, hydrogen and P_dest equal a brute-force recursion to 1e-12, a
    fold counts as destroyed with no carbon, and p_first / c_first are member 0's booked first loss (C and C2 booked:
    1/4 and 1/4 C)."""
    from functools import lru_cache

    e = np.arange(0.0, 11.0)
    ch = [im.Channel("H", 1.0, 0.0, 1.0, 3050.0, 0, 1), im.Channel("Hp", 2.0, 0.0, 1.0, 3050.0, 0, 1),
          im.Channel("C", 5.0, 0.0, 1.0, 1600.0, 1, 0), im.Channel("C2", 3.0, 0.0, 1.0, 1600.0, 2, 0),
          im.Channel("fold", 1.0, 0.0, 1.0, 1600.0, 0, 0)]
    scale = np.array([[2, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    dest = np.array([[1, 1, 2], [2, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]])
    term, first = [False] * 4 + [True], [False, False, True, True, False]
    mc = im.MemberChain(e, ch, np.ones((5, e.size)), scale, scale > 0, dest, np.ones((3, e.size)),
                        np.zeros((3, e.size)), terminal=term, first=first)

    @lru_cache(maxsize=None)
    def X(m, E):                                         # (carbon, hydrogen, destroyed)
        b = scale[:, m] / scale[:, m].sum()
        out = np.zeros(3)
        for c in np.flatnonzero(b):
            gone = ch[c].carbon > 0 or term[c]
            rest = E - ch[c].e0_ev
            later = X(int(dest[c, m]), rest) if rest >= 0 and not term[c] else np.zeros(3)
            out += b[c] * (np.array([ch[c].carbon, ch[c].hydrogen, float(gone)])
                           + later * np.array([1.0, 1.0, 0.0 if gone else 1.0]))
        return out

    ref = np.array([X(0, E) for E in e])
    for i, got in enumerate((mc.carbon, mc.hydrogen, mc.p_destroyed)):
        np.testing.assert_allclose(got, ref[:, i], rtol=1e-12, atol=1e-12)
    # by hand (member 0's branching: H 1/2, Hp 1/4, C 1/4; C counts with no later step even below its barrier):
    # 0 eV, C alone: P_dest 1/4, carbon 1/4; 1 eV, H reaches member 1 (its C2 at 0 eV: 2 C, destroyed): 3/4, 5/4;
    # 2 eV, Hp reaches member 2, whose fold destroys it with no carbon: P_dest 1, carbon still 5/4
    np.testing.assert_allclose(mc.p_destroyed[:3], [0.25, 0.75, 1.0], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(mc.carbon[:3], [0.25, 1.25, 1.25], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(mc.p_first, 0.25, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(mc.c_first, 0.25, rtol=1e-12, atol=0.0)


def test_hybrid_routing_closes_on_the_chain():
    """``passage_destruction``'s routed (P, C) plus the products the population keeps give back the chain's totals:
    P + (1 - P) p_1 = P_dest and C + c_1 (1 - P) = C_chain (C24H12 z 0-2 with and without charge separation; C66H18,
    which folds), wherever p_1 < 1 and the clip to [0, N_C P] is inactive."""
    e = np.arange(0.0, 320.5, 0.5)
    for name, params in (("C24H12 (18)", HYBRID), ("C24H12 (18)", replace(HYBRID, passage_charge_separation=True)),
                         ("C66H18 (713)", HYBRID)):
        mol = _mol(name)
        Pr, Cr = P.passage_destruction(mol, 0, params, e, P.CR_DZ_MAX + 1)
        for dz in range(min(3, max(mol.charges) + 1)):
            pd, c, p1, c1 = P.passage_hybrid(mol, dz, params, e)
            ok = (p1 < 1.0) & (c - c1 * (1.0 - Pr[dz]) >= 0.0) & (c - c1 * (1.0 - Pr[dz]) <= mol.nc * Pr[dz])
            ok &= pd >= p1
            assert ok.mean() > 0.9, (name, dz)
            assert np.max(np.abs(Pr[dz] + (1.0 - Pr[dz]) * p1 - pd)[ok]) < 1e-12, (name, dz)
            assert np.max(np.abs(Cr[dz] + c1 * (1.0 - Pr[dz]) - c)[ok]) < 1e-12 * mol.nc, (name, dz)


def test_hybrid_counts_a_fold_as_destroyed():
    """C66H18 (N_C >= BARE_FOLD_MIN_NC): its bare skeleton folds (terminal, 0 C). The hybrid counts that as destroyed:
    below the switch P_dest exceeds 1/2 where the chain has lost < 0.01 C (a fold, not carbon loss); P_dest in [0, 1]
    and non-decreasing (1e-9), C in [0, N_C]; the routed P in [0, 1] and C in [0, N_C P]."""
    mol = _mol("C66H18 (713)")
    e = np.arange(0.0, 320.5, 0.5)
    ch = P.passage_hybrid_chain(mol, 0, HYBRID)
    assert any(c.name == "fold" for c in ch.channels)
    pd, c, p1, c1 = P.passage_hybrid(mol, 0, HYBRID, e)
    assert np.all((pd >= 0.0) & (pd <= 1.0)) and np.all(np.diff(pd) >= -1e-9)
    assert np.all((c >= 0.0) & (c <= mol.nc))
    below = _h_first(mol, 0, HYBRID)[1] <= P.PASSAGE_MF_EV_PER_C * mol.nc
    assert np.any(below & (pd > 0.5) & (c < 0.01))
    Pr, Cr = P.passage_destruction(mol, 0, HYBRID, e, P.CR_DZ_MAX + 1)
    assert np.all((Pr >= 0.0) & (Pr <= 1.0)) and np.all((Cr >= 0.0) & (Cr <= mol.nc * Pr * (1 + 1e-12)))
    assert np.any(Pr[0][below] > 0.5)
