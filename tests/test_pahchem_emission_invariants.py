"""Invariants of the IR emission (clean-up topic 8, A1 and the gates of its fixes): the energy books per state, per
deposit and per cell, the band profiles of every convention, the agreement of the line builders, and the fit layer's
grid and window sums; on PAHdb v4.00's C24H12 and C54H18 in the cells of ``test_pahchem_hydrogen_invariants``.

Ported from the topic's code-scan checks (results/pahchem/cleanup_2026-12/08-emission/code, c01-c07, c09).
"""
import inspect

import numpy as np
import pytest

from pycalima.pahchem import band_conventions as bc
from pycalima.pahchem import dos, emission, energy_me, family_emission, spectral_fit
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

NAMES = ("C24H12 (18)", "C54H18 (37)")
WINDOWS = {"all": (1.0, 1e4)}
CELLS = {
    "V14 diffuse": Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None, ions=(("C+", 7e-3), ("H+", 1e-3))),
    "NGC7023 PDR": Environment("NGC7023 PDR", 2600.0, 2e4, 3.2, 500.0, None, ions=(("C+", 2.8),)),
    "translucent": Environment("t", 0.1, 500.0, 0.07, 50.0, None, ions=(("C+", 0.07), ("Mg+", 1e-3))),
    "C54 transition": Environment("x", 2e3, 100.0, 0.1 * np.sqrt(2e3), 100.0, None, optical_isrf=0.0),
}
#: the cascade floor (``Population.energy_budget``'s "floor"): C24H12 z 0 and +2 keep up to 0.3 % of a deposit in bins
#: whose modes are IR-inactive (87.8 cm^-1)
FLOOR_MAX = 3.2e-3
_CACHE = {}


def _cache_dir():
    """The session's shared table cache (``v400_records.cache_dir``, clean-up topic 9, A1)."""
    import v400_records

    return v400_records.cache_dir()


def _lib():
    if "lib" not in _CACHE:
        import v400_records

        _CACHE["lib"] = [m for m in P.library_v400(v400_records.records()) if m.name in NAMES]
    return _CACHE["lib"]


def _pop(params=Params(), **kw):
    key = (params, tuple(sorted(kw.items())))
    if key not in _CACHE:
        _CACHE[key] = P.Population(_lib(), WINDOWS, params=params, cache_dir=_cache_dir(), **kw)
    return _CACHE[key]


# -- the energy books ---------------------------------------------------------------------------------------------------
SEQUENTIAL = Params(loss_products="sequential")


def _basis_floor_counted(pop, mol, z, shape, k):
    """The floor of member k of the basis of state z, counted directly (review M4): the molecules its emission cascade
    (sink-free under "cold", ``_sink_emission`` under "sequential") leaves in bins that can neither emit nor be lost,
    times their energy, from the basis's own start at G0 = 1."""
    inp = P._basis_inputs(mol, z, shape, pop.de_cm, pop.e_max_cm, pop.p)
    *_, cm, start, _ = P._cascade_start(inp["freqs"], inp["einstein_a"], inp["nc"], z, inp["yield_"], shape, pop.de_cm,
                                        pop.e_max_cm, inp["sigma_scale"], inp["recomb_ev"], inp["threshold_ev"],
                                        inp["ionising_heat"], inp.get("electron_ev"), inp["uv_cross_section"],
                                        inp.get("detach_ea"), inp.get("rf_levels", ()))
    levels, top = inp.get("rf_levels", ()), (cm.n - 1) * cm.de_cm
    if "sinks" in inp:
        return float(P._sink_emission(inp["ladder"], inp["extras"], pop.de_cm, top, start, k, inp["h_even"], inp["h_odd"],
                                      inp["h2"], inp.get("parent_odd", False), levels, tuple(inp["sinks"][1:]))["stuck"][0])
    f_, a_ = inp["ladder"][k][:2]
    cm_k = cm if k == 0 else energy_me.CascadeModel(f_, a_, top, pop.de_cm, electronic=levels)
    _, _, S = energy_me.cascade_with_sinks(cm_k, start, np.zeros((1, cm_k.n)), stuck=True)
    return float(S[0] @ cm_k.energy_cm)


def deposit_floor_counted(inp, m, seq=None):
    """[row]: the floor of member m of ``deposit_response(*inp, seq=seq)``, counted directly (review M4): its cascades'
    molecules left in bins that can neither emit nor be lost, times their energy (``_sink_emission``'s "stuck")."""
    ladder, de_cm, h_even, h_odd, h2, extras, energies = inp[:7]
    weights = inp[7] if len(inp) > 7 else None
    parent_odd = bool(inp[8]) if len(inp) > 8 else False
    levels = inp[9] if len(inp) > 9 else ()
    energies = np.asarray(energies, dtype=float)
    top_cm = (energies.max() + 0.5) * dos.CM_PER_EV
    cm = energy_me.CascadeModel(np.asarray(ladder[m][0], dtype=float), ladder[m][1], top_cm, de_cm, electronic=levels)
    x = energies * dos.CM_PER_EV / cm.de_cm
    i0 = np.floor(x).astype(int)
    starts = np.zeros((energies.size, cm.n))
    starts[np.arange(energies.size), i0] = 1.0 - (x - i0)
    starts[np.arange(energies.size), i0 + 1] += x - i0
    if weights is not None:
        starts = np.asarray(weights, dtype=float) @ starts
    return P._sink_emission(ladder, extras, de_cm, top_cm, starts, m, h_even, h_odd, h2, parent_odd, levels, seq)["stuck"]


@pytest.mark.parametrize("params", [Params(loss_products="cold"), SEQUENTIAL], ids=["cold", "sequential"])
@pytest.mark.parametrize("cell", ["V14 diffuse", "NGC7023 PDR"])
def test_bases_radiate_their_input_less_the_floor(cell, params):
    """Per state and member at G0 = 1: IR + RF + sinks + floor = photon + recombination heating, the floor >= 0, at
    most FLOOR_MAX of the input and the floor counted directly from the cascade's terminal bins (review M4: the book's
    floor is the residual, so only this makes the closure an energy check; ``Population._basis_book``); under
    "sequential" (E1) the sinks and the products' IR are in the books, under "cold" the bases are sink-free."""
    pop = _pop(params)
    shape = pop._shape(CELLS[cell])
    for mol in pop.library:
        for z in pop._live_charges(mol, shape):
            b = pop.basis(mol, z, shape)
            for k in range(P.N_EMITTING):
                book = pop._basis_book(b, k)
                if book["input"] <= 0.0 or (k > 0 and k - 1 >= len(b.ladder_emitted)):
                    continue
                counted = _basis_floor_counted(pop, mol, z, shape, k)
                parts = book["ir"] + book["rf"] + book["bound"] + book["dropped"] + counted
                assert parts == pytest.approx(book["input"], rel=1e-9), (mol.name, z, k)
                assert -1e-12 * book["input"] <= book["floor"] <= FLOOR_MAX * book["input"]
                if params.loss_products == "cold":
                    assert book["bound"] == book["dropped"] == 0.0


@pytest.mark.parametrize("seq", [None, (0, "klots")])
@pytest.mark.parametrize("z", [0, 1])
def test_deposits_close_with_their_sinks(z, seq):
    """G-E1 per deposit: IR (the products' included) + RF + bound + dropped + floor = the deposit, the floor counted
    directly from the cascades' terminal bins (review M4), and within [0, FLOOR_MAX]; the losses' energy (``sink``) at
    most the deposit; with sequential products the products re-emit part of what "cold" drops."""
    for mol in _lib():
        inp = P._response_inputs(mol, z, 100.0, 21.5 * dos.CM_PER_EV, Params(loss_products="cold"), "rec")
        sq = (mol.edges.get("solo", 0), "klots") if seq else None
        r = P.deposit_response(*inp, seq=sq)
        E = np.asarray(inp[6]) * dos.CM_PER_EV
        counted = [deposit_floor_counted(inp, m, sq) for m in range(len(inp[0]))]
        for i in range(len(r)):
            for m in range(len(inp[0])):
                b = r.budget[i][m]
                ir = float(np.sum(r[i][m][0])) + sum(float(np.sum(v)) for v in b["products"].values())
                assert ir + b["rf"] + b["bound"] + b["dropped"] + counted[m][i] == pytest.approx(E[i], rel=1e-9)
                assert -1e-12 * E[i] <= b["floor"] <= FLOOR_MAX * E[i]
                assert 0.0 <= b["sink"] <= E[i] * (1 + 1e-12)
                if seq is None:
                    assert not b["products"]
                    assert b["bound"] + b["dropped"] == pytest.approx(b["sink"], rel=1e-9, abs=1e-12 * E[i])


def test_sink_free_cascade_is_the_sink_kernel_with_zero_sinks():
    """``energy_me.cascade_with_sinks`` with zero sinks gives ``emission.emission_by_energy``'s photons (RF rows
    included), NumPy and numba agree with sinks, and photons + sinks + the molecules left (``stuck``) hold the start's
    energy."""
    mol = _lib()[0]
    sp = mol.species[1]
    cm = energy_me.CascadeModel(sp.freqs_cm, P._einstein_a(sp, Params()), 9.0 * dos.CM_PER_EV, 100.0,
                                electronic=((1.7 * dos.CM_PER_EV, 0.068),))
    start = np.zeros(cm.n)
    start[-3] = 1.0
    ref = emission.emission_by_energy(cm, start, with_rf=True)
    X, R = energy_me.cascade_with_sinks(cm, start, np.zeros((2, cm.n)), rows=cm.freqs_cm.size, per_bin=True)
    np.testing.assert_allclose(X[0], ref, rtol=1e-12, atol=1e-15 * ref.max())
    assert not R.any()
    K = np.vstack([np.where(cm.energy_cm > 5e4, 1e3, 0.0), np.where(cm.energy_cm > 6e4, 1e2, 0.0)])
    Xn, Rn, Sn = energy_me.cascade_with_sinks(cm, start, K, rows=cm.freqs_cm.size, stuck=True)
    if energy_me.HAVE_NUMBA:
        try:
            energy_me.HAVE_NUMBA = False
            Xp, Rp, Sp = energy_me.cascade_with_sinks(cm, start, K, rows=cm.freqs_cm.size, stuck=True)
        finally:
            energy_me.HAVE_NUMBA = True
        np.testing.assert_allclose(Xn, Xp, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(Rn, Rp, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(Sn, Sp, rtol=1e-12, atol=1e-15)
    assert (Xn[0] @ cm.freqs_cm + Rn[0].sum(axis=0) @ cm.energy_cm
            + Sn[0] @ cm.energy_cm) == pytest.approx(cm.energy_cm[-3], rel=1e-12)


@pytest.mark.parametrize("params", [Params(loss_products="cold"), SEQUENTIAL], ids=["cold", "sequential"])
@pytest.mark.parametrize("cell", list(CELLS))
def test_cell_energy_budget_closes(cell, params):
    """G-E2: absorbed + capture KE + heat in = IR + RF + PE + sinks + floor + non-emitting + ionisation stored, per
    molecule, to 3e-4 of the absorbed power (``Population.energy_budget``), with "cold" and "sequential" products."""
    pop = _pop(params)
    B = pop.energy_budget(CELLS[cell])
    assert np.all(np.abs(B["closure"]) <= 3e-4 * B["absorbed"])
    assert np.all(B["floor"] >= -1e-12 * B["absorbed"])
    assert np.all((B["nonemitting_share"] >= 0.0) & (B["nonemitting_share"] <= 1.0 + 1e-12))


@pytest.mark.parametrize("cell", ["V14 diffuse", "C54 transition"])
def test_deep_states_emit_what_the_ladder_leaves_when_asked(cell):
    """F1 (opt-in ``deep_emission``): the states below the ladder emit their input less the floor, the cell closes, and
    only the deposits landing below the ladder stay non-emitting; off (the default), they add nothing."""
    env = CELLS[cell]
    off, on = _pop().energy_budget(env), _pop(deep_emission=True).energy_budget(env)
    assert np.all(off["ir_deep"] == 0.0) and np.all(off["rf_deep"] == 0.0)
    assert np.all(np.abs(on["closure"]) <= 3e-4 * on["absorbed"])
    assert np.all(on["nonemitting"] <= off["nonemitting"] + 1e-12 * off["absorbed"])
    gained = off["nonemitting"] - on["nonemitting"]
    assert on["ir_deep"] + on["rf_deep"] == pytest.approx(gained - (on["floor"] - off["floor"]), rel=1e-9, abs=1e-12)
    assert np.all(on["floor"] - off["floor"] <= FLOOR_MAX * gained + 1e-12 * on["absorbed"])
    assert np.any(on["ir_deep"] > 0.5 * on["absorbed"])          # coronene below its ladder in both cells


def test_superh_modes_split_the_ch_stretch():
    """G-superH (I1): per-bond aliphatic / aromatic C-H stretch intensity (A / nu^2) = SUPERH_ALIPHATIC_RATIO to 1e-12;
    coronene +4's aromatic stretches hold 8/12 of the parent's A; the other modes are the parent's."""
    from pycalima.pahchem.molecule import CH_STRETCH_CM

    mol = _lib()[0]
    for z, r in ((0, P.SUPERH_ALIPHATIC_RATIO["neutral"]), (1, P.SUPERH_ALIPHATIC_RATIO["cation"])):
        sp = mol.species[z]
        f0, a0 = np.asarray(sp.freqs_cm), np.asarray(P._einstein_a(sp, Params()))
        f, a = P.superh_modes(f0, a0, mol.nh, 4, z)
        n = f0.size
        st = (f0 >= CH_STRETCH_CM[0]) & (f0 < CH_STRETCH_CM[1])
        assert f.size == n + 8 and np.array_equal(f[:n], f0) and np.array_equal(a[:n][~st], a0[~st])
        assert a[:n][st].sum() == pytest.approx(a0[st].sum() * 8 / 12, rel=1e-12)
        per_aro = np.sum(a0[st] / f0[st] ** 2) / mol.nh
        assert a[n:] / f[n:] ** 2 == pytest.approx(np.full(8, r * per_aro), rel=1e-12)


def test_superh_states_emit_their_own_modes_under_ch_split():
    """I1: with "ch_split" the super-hydrogenated shares leave ``emission_weights``' N_H0 for ``deep_weights`` (the
    total unchanged: under "parent" those at a shifted threshold are in ``_superh_states``, M2), and the cell still
    closes (G-E1; G-E2 joint, 1e-3: the deposits are the joint chain's, K1)."""
    env = CELLS["NGC7023 PDR"]
    joint = Params(hydrogen_chain="joint")
    a, b = _pop(joint), _pop(Params(hydrogen_chain="joint", superh_emission="ch_split"))
    Wa, Wb, Db = a.emission_weights(env), b.emission_weights(env), b.deep_weights(env)
    for s in range(len(a.library)):
        sh = sum(w for s_, _, _, w in a._superh_states(env) if s_ == s)
        assert Wa[s].sum() + sh == pytest.approx(Wb[s].sum() + Db[s].sum(), rel=1e-12)
    B = b.energy_budget(env)
    assert np.all(np.abs(B["closure"]) <= 1e-3 * B["absorbed"])
    with pytest.raises(ValueError):
        P.Population(_lib(), WINDOWS, params=Params(superh_emission="ch_split"), cache_dir=_cache_dir())


def test_population_rf_is_zero_without_levels_and_booked_with_them():
    """B7: at the default ``rf_levels`` no state has levels and RF is 0 in the books."""
    B = _pop().energy_budget(CELLS["NGC7023 PDR"])
    assert not B["rf_bases"].any() and not B["rf_deposits"].any()


def test_lowest_photon_node_is_counted_once():
    """G-H3 (B1): the deposit spectrum's non-ionising rate is the photon grid's, trapezoid(sigma (1 - Y) F, E_PH), to
    1e-9, for coronene- (whose detachment-raised absorption sits at 0.5-0.55 eV) and C54H18+ in V14's field."""
    pop = _pop()
    env = CELLS["V14 diffuse"]
    shape = pop._shape(env)
    field = P._unit_field(shape)
    for name, z in (("C24H12 (18)", -1), ("C54H18 (37)", 1), ("C24H12 (18)", 0)):
        mol = next(m for m in pop.library if m.name == name)
        inp = P._basis_inputs(mol, z, shape, pop.de_cm, pop.e_max_cm, pop.p)
        sigma = P.absorption_sigma(mol.nc, z, P.E_PH, inp["uv_cross_section"], inp["sigma_scale"], inp.get("detach_ea"))
        y = np.asarray(inp["yield_"], dtype=float)
        e_dep = P.deposit_grid(field, sigma, y)
        h = P.deposit_spectrum(field, sigma, y, inp["threshold_ev"], False, None, e_dep)
        ref = np.trapezoid(sigma * (1.0 - y) * field.flux_on(P.E_PH), P.E_PH)
        assert np.trapezoid(h, e_dep) == pytest.approx(ref, rel=1e-9)


# -- profiles -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(bc.CONVENTIONS))
def test_window_rows_sum_to_one(name):
    """G-prof: each mode's window fractions over (-inf, inf) sum to 1 to 1e-12, and over (0, inf) to >= 0.996 (the
    Lorentzian wing below 0 cm^-1, B9; >= 0.995 under legacy, whose lines sit 15 cm^-1 lower; modes >= 500 cm^-1)."""
    conv = bc.get(name)
    mol = _lib()[0]
    f = mol.species[0].freqs_cm
    if conv.kind == "legacy":
        sh, fw, et = np.full(f.size, -15.0), np.full(f.size, 15.0), np.ones(f.size)
    elif conv.kind == "tdep":
        sh, fw, et = conv.lines_at(f, mol.nc, 0, 700.0, conv.t_classical(f, 700.0))
    else:
        sh, fw, et = conv.constant_lines(f, mol.nc, 0)
    edges = {"hi": (1e-300, 10.0), "lo": (10.0, -1e-300)}           # [um]: nu from +inf to 1000 and 1000 to -inf
    M = bc.window_matrix(f, edges, (), sh, fw, et)
    np.testing.assert_allclose(M.sum(axis=1), 1.0, atol=1e-12)
    M0 = bc.window_matrix(f, {"all": (1e-6, 1e12)}, (), sh, fw, et)
    assert np.all(M0[f >= 500.0, 0] >= (0.995 if conv.kind == "legacy" else 0.996))


def test_cdf_is_the_integral_of_the_pdf():
    x = np.linspace(-60.0, 60.0, 120001)
    for fw, et in ((15.0, 1.0), (10.0, 0.562), (20.0, 0.0)):
        c = bc._cdf(x, fw, et)
        d = np.gradient(c, x)
        assert np.max(np.abs(d - bc._pdf(x, fw, et))[1:-1]) <= 1e-9


def test_line_spectrum_is_chunk_invariant_and_tdep_at_one_temperature_is_lines_at():
    mol = _lib()[1]
    f, e = mol.species[0].freqs_cm, np.linspace(1.0, 2.0, mol.species[0].freqs_cm.size)
    grid = np.arange(500.0, 3300.0, 1.0)
    conv = bc.SOURCED_TDEP
    sh, fw, et = conv.lines_at(f, mol.nc, 0, bc.T_MID[30], conv.t_classical(f, bc.T_MID[30]))
    a = bc.line_spectrum(f, e, grid, sh, fw, et)
    np.testing.assert_allclose(bc.line_spectrum(f, e, grid, sh, fw, et, chunk=7), a, rtol=1e-12, atol=1e-15 * a.max())
    shares = np.zeros((bc.N_CLASSES, bc.T_MID.size))
    shares[:, 30] = 1.0
    np.testing.assert_allclose(bc.tdep_spectrum(conv, f, e, mol.nc, 0, grid, shares), a, rtol=1e-12,
                               atol=1e-14 * a.max())


def test_tdep_class_without_shares_takes_the_sourced_lines():
    """B5: a class row of zeros under tdep gives the constant convention's window fractions, not 0."""
    mol = _lib()[1]
    f = mol.species[0].freqs_cm
    win = {"11.2": (11.1, 11.8)}
    shares = np.zeros((bc.N_CLASSES, bc.T_MID.size))
    M = bc.tdep_window_matrix(bc.SOURCED_TDEP, f, mol.nc, 0, win, (), shares)
    sh, fw, et = bc.SOURCED_TDEP.constant_lines(f, mol.nc, 0)
    np.testing.assert_allclose(M, bc.window_matrix(f, win, (), sh, fw, et), rtol=1e-12, atol=1e-15)
    grid = np.arange(-2000.0, 6000.0, 0.25)
    on = (f > 600.0).astype(float)
    s = bc.tdep_spectrum(bc.SOURCED_TDEP, f, on, mol.nc, 0, grid, shares)
    assert np.trapezoid(s, grid) == pytest.approx(on.sum(), rel=1e-3)


def test_ch_factor_one_scales_the_ch_shift_and_keeps_the_33_window():
    """G3 (D3b): the CH slope at x1.0 is the x0.75 bracket's / 0.75 on every CH mode, the other classes unchanged, and
    the 3.3 window flux of coronene's modes moves by less than 1e-3."""
    from dataclasses import replace

    sp = _lib()[0].species[0]
    f, a = np.asarray(sp.freqs_cm), np.asarray(sp.einstein_a)
    old = replace(bc.SOURCED, ch_factor=bc.CH_MAI_FACTOR)
    s1, w1, e1 = bc.SOURCED.constant_lines(f, 24, 0)
    s0, w0, e0 = old.constant_lines(f, 24, 0)
    ch = bc.mode_classes(f) == 0
    assert np.any(ch) and bc.SOURCED.ch_factor == 1.0
    assert s1[ch] == pytest.approx(s0[ch] / bc.CH_MAI_FACTOR, rel=1e-12)
    assert np.array_equal(s1[~ch], s0[~ch]) and np.array_equal(w1, w0) and np.array_equal(e1, e0)
    win = {"3.3": (3.20, 3.36)}
    p = a * f
    m1, m0 = (bc.window_matrix(f, win, (), sh, w1, e1)[:, 0] for sh in (s1, s0))
    assert p @ m1 == pytest.approx(p @ m0, rel=1e-3)


def test_pahdb400_is_the_gaussian_bandshape_without_shift():
    """G1: PAHDB400 lines are unshifted Gaussians of 20/15/10 cm^-1; at 10-15 um equal to BandShape(gaussian, 0, 15)."""
    f = np.array([700.0, 800.0, 900.0, 990.0])
    grid = np.arange(600.0, 1100.0, 0.25)
    sh, fw, et = bc.PAHDB400.constant_lines(f, 54, 0)
    assert not sh.any() and np.all(fw == 15.0) and not et.any()
    a = bc.line_spectrum(f, np.ones(4), grid, sh, fw, et)
    b = spectral_fit.shaped_spectrum(f, np.ones(4), grid, spectral_fit.BandShape(0.0, 0.0, 0.0, 15.0, 15.0, "gaussian"))
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)
    assert tuple(bc.pahdb_lines(np.array([3050.0, 1600.0, 600.0]))[1]) == (20.0, 20.0, 10.0)


def test_builders_agree_under_legacy():
    """G-builders: under legacy, emission.spectrum, band_conventions.line_spectrum, spectral_fit.shaped_spectrum and
    ModeTable agree to 1e-14 of the peak; ``_band_matrix`` is ``window_matrix``'s fixed-line case."""
    mol = _lib()[1]
    f, e = mol.species[1].freqs_cm, np.linspace(1.0, 2.0, mol.species[1].freqs_cm.size)
    grid = np.arange(400.0, 3400.0, 2.5)
    a = emission.spectrum(f, e, grid, 15.0, -15.0)
    b = bc.line_spectrum(f, e, grid, np.full(f.size, -15.0), np.full(f.size, 15.0), np.ones(f.size))
    c = spectral_fit.shaped_spectrum(f, e, grid)
    d = spectral_fit.ModeTable([[(f, e)]], grid).spectra()[0]
    for v in (b, c, d):
        np.testing.assert_allclose(v, a, rtol=0, atol=1e-14 * a.max())
    win = {"6.2": (6.0, 6.6), "11.2": (11.1, 11.8)}
    np.testing.assert_allclose(P._band_matrix(f, win), bc.window_matrix(f, win, (), -15.0, 15.0, 1.0), rtol=1e-12)


def test_shares_key_follows_classes_edges_and_temperature_defaults(tmp_path, monkeypatch):
    """B6 (G-keys): the classes, the temperature edges and ``bin_temperatures``' defaults each change the shares file."""
    pop = P.Population(_lib(), WINDOWS, cache_dir=tmp_path)
    inp = P._basis_inputs(_lib()[0], 0, ("draine",), pop.de_cm, pop.e_max_cm, pop.p)
    ref = pop._shares_file(inp)
    with monkeypatch.context() as m:
        m.setattr(bc, "CLASSES", bc.CLASSES[:-1])
        assert pop._shares_file(inp) != ref
    with monkeypatch.context() as m:
        m.setattr(bc, "T_EDGES", bc.T_EDGES + 1.0)
        assert pop._shares_file(inp) != ref

    def other(freqs_cm, energy_cm, grain_cm=3.0, window_cm=200.0):
        return None
    with monkeypatch.context() as m:
        m.setattr(bc, "bin_temperatures", other)
        assert pop._shares_file(inp) != ref
    assert pop._shares_file(inp) == ref
    assert "grain_cm" in inspect.signature(bc.bin_temperatures).parameters


# -- the fit layer ------------------------------------------------------------------------------------------------------
def test_unmasked_grid_and_window_fluxes():
    """C2: ``Grid.build(masked_um=())`` is 1-D; C1 (G-mask): the masked grid loses window flux, the unmasked one equals
    the analytic band to 1e-3 (the trapezoid with fractional edges, review L4; 1e-2 with the inclusive rectangle)."""
    g = spectral_fit.Grid.build(masked_um=())
    gm = spectral_fit.Grid.build()
    assert g.nu.ndim == 1 and g.nu.size > gm.nu.size
    f, e = np.array([1e4 / 12.814]), np.array([1.0])           # a band under the [Ne II] mask
    win = {"12.7": (12.3, 13.1)}
    full = spectral_fit.window_fluxes(g, emission.spectrum(f, e, g.nu, 15.0, 0.0), win)["12.7"]
    masked = spectral_fit.window_fluxes(gm, emission.spectrum(f, e, gm.nu, 15.0, 0.0), win)["12.7"]
    exact = float(bc.window_matrix(f, win, (), 0.0, 15.0, 1.0)[0, 0])
    assert full == pytest.approx(exact, rel=1e-3)
    assert masked < 0.95 * full


def test_family_window_flux_is_the_analytic_band():
    """C9: one Lorentzian's window flux on a 2.5 cm^-1 grid is the CDF difference to 1e-3 (the trapezoid's edge
    term, up to 4e-4; the inclusive rectangle before was off by up to 1e-2)."""
    grid = np.arange(400.0, 3500.0, 2.5)
    for nu0 in (893.3, 1612.1, 3040.7):
        s = emission.spectrum(np.array([nu0]), np.array([1.0]), grid, 15.0, -15.0)
        got = family_emission.band_fluxes(grid, s)
        for b, (lo, hi) in family_emission.BANDS_UM.items():
            ref = float(P._band_matrix(np.array([nu0]), {b: (lo, hi)})[0, 0])
            assert got[b] == pytest.approx(ref, abs=1e-3)


def test_fit_abundances_raises_without_reference_flux():
    """C6: no species with reference flux is an error, not NaN weights."""
    with pytest.raises(ValueError, match="reference band"):
        P.fit_abundances(np.array([[1.0, 0.0], [2.0, 0.0]]), {"6.2": 1.0, "11.2": 1.0}, "11.2")


def test_spectra_take_a_band_shape():
    """C5: ``Population.spectra(env, nu, band_shape=...)`` is the bases' shaped spectra plus the deposits'."""
    pop = _pop()
    env = CELLS["NGC7023 PDR"]
    nu = np.arange(600.0, 1800.0, 2.5)
    shape = spectral_fit.BandShape()
    got = pop.spectra(env, nu, band_shape=shape)
    S = pop.hydrogenation_state_spectra(pop._shape(env), nu, band_shape=shape)
    ref = env.g0 * S.combine(pop.emission_weights(env)) + pop.deposit_spectra(env, nu, band_shape=shape)
    np.testing.assert_allclose(got, ref, rtol=1e-12)


@pytest.mark.parametrize("nir", ["dl07", "cut_1p1"])
def test_nir_ions_change_the_ions_below_their_edge_only(nir):
    """J1 (D6): the ions' cross section >= 0 and the default's above 1.8 eV ("dl07") or 1.12 eV ("cut_1p1"), zero below
    1.12 eV under "cut_1p1"; neutrals unchanged; the choice enters the cache key."""
    from pycalima.pahchem import photo

    E = np.linspace(0.3, 13.6, 4000)
    edge = photo.NIR_DL07_EV if nir == "dl07" else photo.NIR_CUT_EV
    key0, key1 = photo.uv_model_key("octopus_library"), photo.uv_model_key("octopus_library", nir)
    assert key0 != key1
    for nc in (24, 54):
        assert np.array_equal(photo.sigma_uv(nc, 0, E, key1), photo.sigma_uv(nc, 0, E, key0))
        for z in (-1, 1, 2):
            s0, s1 = photo.sigma_uv(nc, z, E, key0), photo.sigma_uv(nc, z, E, key1)
            assert np.all(s1 >= 0.0) and np.array_equal(s1[E >= edge], s0[E >= edge])
            if nir == "cut_1p1":
                assert np.all(s1[E < edge] == 0.0)
    with pytest.raises(ValueError):
        photo.uv_model_key("octopus_library", "none")


@pytest.mark.parametrize("cell", list(CELLS))
def test_joint_cells_book_the_joint_deposits(cell):
    """K1 (D8) and review M2/M3: with the joint chain, band_fluxes and energy_budget take the joint deposits (every term
    from ``joint_deposit_powers``' flows): their band power over all wavelengths is their IR (legacy windows keep
    >= 0.995 of a line); the cell closes to 1e-3 of the absorbed power (G-E2 joint), "joint_threshold_mismatch" zeros
    since every state takes its own threshold (M2; ``test_pahchem_joint_invariants`` holds the 1e-8 closure), also with
    unshifted thresholds; and there (review L6, independent of
    the tensor's contraction) the joint deposit tensor on the product of the joint marginals is ``deposit_powers``."""
    pop = _pop(Params(hydrogen_chain="joint"))
    env = CELLS[cell]
    B = pop.energy_budget(env)
    assert np.all(np.abs(B["closure"]) <= 1e-3 * B["absorbed"])
    flat = _pop(Params(hydrogen_chain="joint", threshold_shifts="none"))
    Bf = flat.energy_budget(env)
    assert np.all(np.abs(Bf["closure"]) <= 1e-3 * Bf["absorbed"])
    assert np.all(np.abs(Bf["joint_threshold_mismatch"]) <= 1e-12 * Bf["absorbed"])
    dE = flat.deposit_powers(env)
    for s, (D, (charges, F)) in enumerate(zip(flat.joint_deposit_powers(env), flat.joint_fractions(env))):
        lo = charges[0] - flat.zmin
        product = np.outer(F.sum(axis=1), F.sum(axis=0))
        got = np.array([(D[j] * product).sum() for j in range(len(charges))])
        np.testing.assert_allclose(got, dE[s, lo:lo + len(charges)], rtol=1e-10, atol=1e-12 * np.abs(dE[s]).max() + 1e-300)
    dF = pop.joint_deposit_bands(env)[:, 0]
    total = B["ir_deposits"]
    assert np.all((dF >= 0.995 * total - 1e-30) & (dF <= total * (1 + 1e-12) + 1e-30))
