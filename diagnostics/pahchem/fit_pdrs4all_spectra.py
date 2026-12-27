#!/usr/bin/env python3
"""PDRs4All Orion Bar templates fitted as spectra: a PAH population plus a smooth continuum (step 1 of the review).

This replaces the band-ratio fits of fit_pdrs4all_population.py, which compared
observed bands over the Chown+24 spline with raw model windows (review
finding C1). Here the observed spectrum and every model are treated alike:
``spectral_fit.fit_spectrum`` fits
I_nu = sum_s w_s P_s(conditions) + continuum (cubic B-splines in lambda, knots
``--knots`` um apart, per segment), with w, c >= 0.
- Observed: the Van De Putte+25 combined templates, gas lines removed with
  running medians (0.012 um at 3.3 um, 0.025 um in the MRS), binned at
  2.5 cm^-1 over 3.1-3.65 and 5-15 um, Chown+24 artefacts and the strong gas
  lines masked (spectral_fit.MASKED_UM).
- Model: ``Population`` with the stated inputs of fit_pdrs4all_population
  (library, IP shifts, capture, stretch scale), charges at each cell of the
  conditions grid (n(H) for the H chemistry, total n_H for n_e = x_e n_H:
  ``conditions.atomic_h``). With ``--hydrogenation emit`` (the default) each
  molecule emits from N_H0 ... N_H0-3 in the proportions of the dehydrogenation
  chain (``Population.emission_weights``) and is kept where those states hold
  ``--intact-min`` of it; the deeper share is not modelled and is reported
  (``deep_share``). ``--hydrogenation intact``: the intact molecule alone, kept
  where its intact fraction is ``--intact-min`` (as before 2026-10-25).
- Per cell: sse, rms (residual / mean intensity), the population (N_C by number
  and by carbon; charge shares of the emitted power, dications counted with
  the cations, the deposits on the state that emits them, and the deposits'
  share, ``e_deposits`` (``_charge_shares``); the share emitted by
  dehydrogenated states, ``e_dehydro``, and
  the unmodelled one, ``deep_share``: what the deeper states would emit as the
  intact molecule does, over the total), the derived band ratios of the PAH
  component, and the continuum share of the 5-15 um power.
- "Allowed" cells: Delta chi^2 < 9 with chi^2 = sse / s^2, s^2 = sse_min / (n - p),
  p the number of non-zero coefficients. This is an approximate scale; the
  statistics are step 3.

With ``--fit-shape`` the band profile is fitted as well: shifts for the CH
stretch, CC and CH oop modes, and FWHMs for the CH stretch and the rest, shared
by all molecules (``spectral_fit.fit_band_shape``), Lorentzian and Gaussian
each. Per template the shape is fitted at the middle cell, the conditions are
scanned with that shape, and the shape is refitted at the best cell and the
scan repeated. Band ratios are then measured on the fitted PAH spectrum, evaluated on an unmasked grid (clean-up
topic 8, C1: on the masked grid the windows with masked gas lines or artefacts lost 2-30 %).

With ``--band-convention X`` (no ``--fit-shape``) the molecule columns are the population's spectra under the band
convention X (``Population.spectra``, ``band_conventions.CONVENTIONS``): fixed shapes, no shape fit (clean-up topic 8,
C8, the refit of the conventions); ``--fit-shape`` stays the free reference. Each cell then also stores the 11.2 um
peak of the fitted PAH spectrum (``peak_um``, a parabola through the three bins about its maximum in 10.9-11.6 um).

    fit_pdrs4all_spectra.py --templates .../orionbar.dat --library v400 --ip-shift=-1:0.37,0:0.6,1:0.33,2:0.64 --stretch-scale lab
"""
import argparse
import dataclasses
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np

import compare_pdrs4all as C
import fit_pdrs4all_population as FP
from pycalima import _paths
from pycalima.pahchem import band_conventions, conditions, photo, population, spectral_fit
from pycalima.pahchem.baseline import Environment, Params

KNOTS = (1.0, 1.5, 2.5)
#: the 3.4 um complex (3.40, 3.46, 3.51, 3.56 um; Peeters+24), measured against the 3.3 um window
ALIPHATIC_UM = (3.36, 3.62)
#: second start of the band-shape fit: the broad-CH-stretch branch found in DF2 (the default start can end
#: in a narrow-band, cation-dominated branch with ~2x the residual; spec, step 1)
BROAD_START = spectral_fit.BandShape(shift_ch=-28.0, shift_cc=16.0, shift_oop=-3.0, fwhm_ch=40.0, fwhm_rest=8.0)


#: bump when the fit code changes what it stores; part of every result-cache key with the code versions below
#: (8: no associative detachment of the parent anions, the Wenzel yield on the cation only; 2026-10-26.
#: 9: the UV cross section, with the library's fingerprint, is part of the key; the library default of 2026-11-01.
#: 10: the charge shares count the deposits, on the state that emits them, and e_deposits is stored; 2026-11-26.
#: The key also holds population.CALIBRATED_SHIFTS and the yield rule above 20 eV (Params.yield_euv), which it lacked
#: until clean-up topic 3 (B1, C1). 11: the lab_cold cation sticking fitted to the photo-ion (FlAPI) points only, clean-up
#: topic 4 C1; 2026-12-14. 12: associative detachment of the dehydrogenated anions in the charge-averaged chain, its
#: charge fractions below N_H0 their own, clean-up topic 5a D1; 2026-12-14. 13: the key holds ``repr(Params(...))`` of the
#: run, so a changed Params default recomputes (clean-up topic 8, C7), the band ratios of --fit-shape come from the
#: unmasked grid (C1), and --band-convention (C8))
#: 14 (topic 8 review L4, L5): the window fluxes by the trapezoid with fractional edges, and the band convention's
#: parameters in the key (G3 changed "sourced" under the same name)
RESULT_VERSION = 14
#: the window of the 11.2 um peak search [um] (``peak_um``)
PEAK_112_UM = (10.9, 11.6)


def peak_um(grid, spectrum, window=PEAK_112_UM):
    """Wavelength [um] of the maximum of ``spectrum`` (F_nu on ``grid``) in ``window``: the vertex of the parabola in
    nu through the bin of the maximum and its two neighbours of the same segment (NaN without a maximum inside)."""
    lam = grid.lam_um
    sel = np.flatnonzero((lam >= window[0]) & (lam <= window[1]) & np.isfinite(spectrum))
    if sel.size < 3:
        return np.nan
    sel = sel[np.argsort(grid.nu[sel])]
    j = int(np.argmax(spectrum[sel]))
    if j == 0 or j == sel.size - 1:
        return np.nan
    x, y = grid.nu[sel[j - 1:j + 2]], spectrum[sel[j - 1:j + 2]]
    a, b, _ = np.polyfit(x - x[1], y, 2)
    return float(1e4 / (x[1] - b / (2.0 * a))) if a < 0 else float(1e4 / x[1])


def _params(args):
    """The run's ``Params`` (the stated inputs of ``args`` over the defaults)."""
    return Params(capture_scale=args.capture_scale, capture_model=args.capture_model,
                  capture_t_power=args.capture_t_power, attachment_fraction=args.attachment_fraction,
                  attachment_model=args.attachment_model, attachment_ea_half=args.attachment_ea_half,
                  attachment_nc_half=args.attachment_nc_half,
                  stretch_scale=population.stretch_scale_value(args.stretch_scale))


def _charge_shares(pop, env, w, W, emitted, zs):
    """{e_anion, e_cation, e_dication, e_deposits}: shares of the PAH emitted power of weights ``w``. The bases' (photon and
    recombination heating per G0, ``emitted`` [s, slot, k] times the emission weights ``W``) and the deposits'
    (``Population.deposit_powers``: product-state ionisation heat, captures at their actual rate, C 1s), each on the charge
    state that emits it. From 2026-11-03 (the deposits in the fits) to 2026-11-26 the shares left the deposits out."""
    by_z = env.g0 * np.einsum("s,szk,szk->z", w, W, emitted)
    dep = w @ pop.deposit_powers(env)
    e = by_z + dep
    tot = e.sum()
    return {"e_anion": float(e[zs < 0].sum() / tot), "e_cation": float(e[zs > 0].sum() / tot),
            "e_dication": float(e[zs >= 2].sum() / tot), "e_deposits": float(dep.sum() / tot)}


def _result_key(args):
    """Cache key of a run: every argument, the versions of the code that produce the result and the conditions card.

    An argument at the value every run had before the argument existed is left out, so those runs keep their keys
    (since 2026-11-02 the capture and attachment defaults are not those values; see Params)."""
    stamp = {k: str(v) for k, v in sorted(vars(args).items()) if k not in ("plot", "workers")
             and not (k == "shape_from" and v is None) and not (k == "attachment_fraction" and v == 1.0)
             and not (k == "attachment_model" and v == "constant") and not (k == "attachment_ea_half" and v == 2.0)
             and not (k == "attachment_nc_half" and v == 50.0) and not (k == "band_convention" and v is None)}
    stamp.update(result=RESULT_VERSION, params=repr(_params(args)), basis=population.BASIS_VERSION, uv=photo.uv_model_key(Params().uv_cross_section),
                 shifts=repr(sorted(population.CALIBRATED_SHIFTS.items())), yield_euv=Params().yield_euv,
                 masks=repr(spectral_fit.MASKED_UM),
                 broad=repr(BROAD_START), card=json.dumps(conditions.load("orion_bar"), sort_keys=True),
                 convention=repr(band_conventions.get(getattr(args, "band_convention", None)
                                                      or band_conventions.DEFAULT)))
    return hashlib.sha1(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:12]

def observed_on_grid(lam, fnu, grid):
    s1 = (lam > 2.95) & (lam < 3.8)
    l1, f1 = C._clean(lam[s1], fnu[s1], 0.012)
    s2 = (lam > 4.9) & (lam < 15.5)
    l2, f2 = C._clean(lam[s2], fnu[s2], 0.025)
    return spectral_fit.bin_spectrum(np.concatenate([l1, l2]), np.concatenate([f1, f2]), grid)


def run(args):
    key = _result_key(args)
    cache = _paths.get_results_dir() / f"pahchem_spectral_fit_{key}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    lib = FP.library(args.library)
    shifts = {int(k): float(v) for k, v in (kv.split(":") for kv in args.ip_shift.split(",") if kv)}
    # --ip-shift replaces the default calibration (population.calibrate_thresholds): empty, the DFT thresholds
    lib = population.shift_thresholds(lib, shifts)
    conv = getattr(args, "band_convention", None) or band_conventions.DEFAULT
    pop = population.Population(lib, FP.WINDOWS, cache_dir=FP.BASIS_CACHE, params=_params(args),
                                dehydrogenated_emission=getattr(args, "hydrogenation", "emit") == "emit",
                                band_convention=conv)
    grid = spectral_fit.Grid.build()
    lam, tmpl = C.load_templates(args.templates)
    nc = np.array([m.nc for m in lib], dtype=float)
    zs = np.array(pop.zs)
    shape = ("kurucz", 40000)
    pop.prepare(shape)
    emitted = pop.state_powers(shape)                        # (s, slot, hydrogenation)
    card = conditions.load("orion_bar")
    teff = int(card["region"]["field_teff_k"]["value"])
    out_peak = {t: peak_um(grid, observed_on_grid(lam, tmpl[t], grid)) for t in C.TEMPLATES}
    bases = {k: spectral_fit.continuum_basis(grid, k) for k in KNOTS}
    i112 = list(FP.WINDOWS).index("11.2")
    out = {"library": [(m.name, m.nc, m.nh, m.edges) for m in lib], "grid": grid, "args": vars(args),
           "band_convention": conv, "observed_peak_um": out_peak}
    for t in C.TEMPLATES:
        y = observed_on_grid(lam, tmpl[t], grid)
        e = card[t]
        temp = conditions.bounds(e["t_gas"])[0]
        cells = []
        for g0 in FP._grid(*(v / conditions.g0_conversion(e["g0"], teff) for v in conditions.bounds(e["g0"])), 4):
            for n_tot in FP._grid(*conditions.bounds(e["n_h"]), 3):
                el = e["n_e"] if "n_e" in e else e["x_e"]
                n_h = conditions.atomic_h(e, n_tot)
                for v in FP._grid(*conditions.bounds(el), 4):
                    ne = v if "n_e" in e else v * n_tot
                    env = Environment(f"{t}", g0, n_h, ne, temp, teff)
                    keep = pop.emitting_fractions(env) >= args.intact_min         # hydrogenation chain, per cell
                    P = pop.spectra(env, grid.nu)[keep].T
                    F, _ = pop.band_fluxes(env)
                    W = pop.emission_weights(env)
                    cell = {"g0": g0, "n_h": n_h, "n_h_total": n_tot, "n_e": ne, "gamma": g0 * np.sqrt(temp) / ne}
                    for k in KNOTS:
                        fit = spectral_fit.fit_spectrum(y, P, bases[k])
                        w = np.zeros(len(lib))
                        w[keep] = fit.weights
                        band = w @ F
                        ok = np.isfinite(y)
                        cell[k] = {"sse": fit.sse, "rms": fit.rms, "n": int(ok.sum()),
                                   "p": int((fit.weights > 0).sum() + (fit.continuum > 0).sum()),
                                   "weights": w,
                                   "mean_nc": float(w @ nc / w.sum()) if w.sum() > 0 else np.nan,
                                   "mean_nc_carbon": float((w * nc) @ nc / (w @ nc)) if w.sum() > 0 else np.nan,
                                   **_charge_shares(pop, env, w, W, emitted, zs),
                                   "ratios": {b: float(band[j] / band[i112]) for j, b in enumerate(FP.WINDOWS)},
                                   "peak_um": peak_um(grid, fit.pah),
                                   "cont_share": float(fit.cont[grid.segment == 1].sum()
                                                       / (fit.cont[grid.segment == 1].sum() + fit.pah[grid.segment == 1].sum())),
                                   "pah": fit.pah, "cont": fit.cont}
                    cells.append(cell)
        out[t] = {"observed": y, "cells": cells}
        print(f"{t} done", flush=True)
    with open(cache, "wb") as fh:
        pickle.dump(out, fh)
    return out


def _cells(card, t):
    e = card[t]
    temp = conditions.bounds(e["t_gas"])[0]
    out = []
    teff = int(card["region"]["field_teff_k"]["value"])
    for g0 in FP._grid(*(v / conditions.g0_conversion(e["g0"], teff) for v in conditions.bounds(e["g0"])), 4):
        for n_tot in FP._grid(*conditions.bounds(e["n_h"]), 3):
            el = e["n_e"] if "n_e" in e else e["x_e"]
            for v in FP._grid(*conditions.bounds(el), 4):
                # (G0, n(H), n_e, T, n_H): atomic H for the chemistry, the total for n_e
                out.append((g0, conditions.atomic_h(e, n_tot), v if "n_e" in e else v * n_tot, temp, n_tot))
    return out


def _library_and_population(args):
    """The library and ``Population`` of the band-shape runs for ``args`` (shared by the per-process context and the warm-up)."""
    if args.aliphatic == "none":
        lib = FP.library(args.library)
    elif args.library == "v400":
        lib = population.library_v400(include_superh=True, cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")
    else:
        raise SystemExit("--aliphatic needs --library v400")
    shifts = {int(k): float(v) for k, v in (kv.split(":") for kv in args.ip_shift.split(",") if kv)}
    # --ip-shift replaces the default calibration (population.calibrate_thresholds): empty, the DFT thresholds
    lib = population.shift_thresholds(lib, shifts)
    pop = population.Population(lib, FP.WINDOWS, cache_dir=FP.BASIS_CACHE, params=_params(args),
                                dehydrogenated_emission=getattr(args, "hydrogenation", "emit") == "emit")
    return lib, pop


#: per-process context of run_shape (library, population, grid...), built once per argument set
_SHAPE_CONTEXT: dict = {}


def _shape_context(arg_items, knot):
    """The read-only inputs of the band-shape runs, built once per process (and per argument set)."""
    key = (arg_items, knot)
    if key in _SHAPE_CONTEXT:
        return _SHAPE_CONTEXT[key]
    args = argparse.Namespace(**dict(arg_items))
    lib, pop = _library_and_population(args)
    grid = spectral_fit.Grid.build()
    card = conditions.load("orion_bar")
    teff = int(card["region"]["field_teff_k"]["value"])
    fshape = ("kurucz", teff)
    pop.prepare(fshape, workers=1)
    zs = np.array(pop.zs)
    emitted = pop.state_powers(fshape)                       # (s, slot, hydrogenation)
    lam, tmpl = C.load_templates(args.templates)
    n_ali = np.array([m.edges.get("aliphatic", 0) for m in lib], dtype=float)       # H off the aromatic edges
    ctx = {"args": args, "lib": lib, "pop": pop, "grid": grid, "card": card, "teff": teff, "fshape": fshape,
           "C_": spectral_fit.continuum_basis(grid, knot), "zs": zs, "emitted": emitted, "lam": lam, "tmpl": tmpl,
           "n_ali": n_ali, "nh": np.array([m.nh for m in lib], dtype=float), "aliphatic": n_ali > 0,
           "nc": np.array([m.nc for m in lib], dtype=float),
           "w34": (grid.lam_um >= ALIPHATIC_UM[0]) & (grid.lam_um < ALIPHATIC_UM[1]),
           "w33": (grid.lam_um >= C.WINDOWS["3.3"][0]) & (grid.lam_um < C.WINDOWS["3.3"][1]),
           "state_table": spectral_fit.state_table(pop, fshape, grid.nu), "templates": {},
           # the band ratios of the fitted PAH component on the unmasked grid (C1)
           "grid_all": spectral_fit.Grid.build(masked_um=()),
           "state_table_all": spectral_fit.state_table(pop, fshape, spectral_fit.Grid.build(masked_um=()).nu)}
    _SHAPE_CONTEXT[key] = ctx
    return ctx


def _template_inputs(ctx, t):
    """Observed spectrum, condition cells and intact masks of template t (cached in the context)."""
    if t not in ctx["templates"]:
        args, pop, teff = ctx["args"], ctx["pop"], ctx["teff"]
        y = observed_on_grid(ctx["lam"], ctx["tmpl"][t], ctx["grid"])
        cells = _cells(ctx["card"], t)
        keeps = [pop.emitting_fractions(Environment(t, *c[:3], c[3], teff)) >= args.intact_min for c in cells]
        if args.aliphatic == "free":
            # the chain knows only aromatic H loss; the aliphatic species are let in at every cell, so their
            # weights are what the spectrum asks for, not what the conditions allow
            keeps = [k | ctx["aliphatic"] for k in keeps]
        ctx["templates"][t] = (y, cells, keeps)
    return ctx["templates"][t]


def _scan(ctx, t, shape):
    """Every condition cell of template t fitted with band shape ``shape``."""
    pop, grid, lib, teff = ctx["pop"], ctx["grid"], ctx["lib"], ctx["teff"]
    y, cells, keeps = _template_inputs(ctx, t)
    zs, aliphatic, w34, w33 = ctx["zs"], ctx["aliphatic"], ctx["w34"], ctx["w33"]
    ok = np.isfinite(y)
    S = spectral_fit.shaped_state_spectra(pop, ctx["fshape"], grid.nu, shape, table=ctx["state_table"])
    grid_all = ctx["grid_all"]
    S_all = spectral_fit.shaped_state_spectra(pop, ctx["fshape"], grid_all.nu, shape, table=ctx["state_table_all"])
    rows = []
    for (g0, n_h, ne, temp, n_tot), keep in zip(cells, keeps):
        env = Environment(t, g0, n_h, ne, temp, teff)
        W = pop.emission_weights(env)
        # the deposits the bases do not hold (the product-state ionisation heat, captures at their actual rate, the C 1s
        # Auger excitation) in the same shape
        dep_spectra = pop.joint_deposit_spectra if pop._joint_on() else pop.deposit_spectra   # K1
        P = (g0 * S.combine(W) + dep_spectra(env, grid.nu, band_shape=shape)
             + pop.deep_spectra(env, grid.nu, band_shape=shape))[keep].T
        fit = spectral_fit.fit_spectrum(y, P, ctx["C_"])
        w = np.zeros(len(lib))
        w[keep] = fit.weights
        power = w[:, None, None] * W * ctx["emitted"]   # emitted power by state (photon + recombination heating)
        tot = power.sum()
        # the deeper states, were they to emit as the intact molecule: the share the model leaves out
        deep = (w * pop.hydrogenation_fractions(env)[1]) @ np.einsum("sz,sz->s", pop.charge_matrix(env),
                                                                       ctx["emitted"][:, :, 0]) \
            if pop.dehydrogenated_emission else 0.0
        # the fitted PAH component on the unmasked grid (clean-up topic 8, C1)
        pah_all = w @ (g0 * S_all.combine(W) + dep_spectra(env, grid_all.nu, band_shape=shape)
                       + pop.deep_spectra(env, grid_all.nu, band_shape=shape))
        wf = spectral_fit.window_fluxes(grid_all, pah_all, FP.WINDOWS)
        pah_ali = P[:, aliphatic[keep]] @ fit.weights[aliphatic[keep]]
        band = y - fit.cont
        with np.errstate(invalid="ignore", divide="ignore"):
            r34 = lambda v: float(v[w34 & ok].sum() / v[w33 & ok].sum())  # noqa: E731
            rows.append({"ali_h": float(w @ ctx["n_ali"] / (w @ ctx["nh"])) if w.sum() > 0 else np.nan,
                         "r34_obs": r34(band), "r34_pah": r34(fit.pah), "r34_ali": r34(pah_ali),
                         "rms34": float(np.sqrt(np.mean((band - fit.pah)[w34 & ok] ** 2)) / y[w34 & ok].mean()),
                         "pah_ali": pah_ali,
                         "g0": g0, "n_h": n_h, "n_h_total": n_tot, "n_e": ne, "gamma": g0 * np.sqrt(temp) / ne,
                         "sse": fit.sse,
                         "e_dehydro": float(power[:, :, 1:].sum() / tot), "deep_share": float(deep / (tot + deep)),
                         "rms": fit.rms, "n": int(np.isfinite(y).sum()),
                         "p": int((fit.weights > 0).sum() + (fit.continuum > 0).sum()), "weights": w,
                         "mean_nc_carbon": float((w * ctx["nc"]) @ ctx["nc"] / (w @ ctx["nc"])) if w.sum() > 0 else np.nan,
                         **_charge_shares(pop, env, w, W, ctx["emitted"], zs),
                         "ratios": {b: v / wf["11.2"] for b, v in wf.items()},
                         "cont_share": float(fit.cont[grid.segment == 1].sum() / max(
                             fit.cont[grid.segment == 1].sum() + fit.pah[grid.segment == 1].sum(), 1e-300)),
                         "pah": fit.pah, "cont": fit.cont})
    return rows


def _shape_run(arg_items, knot, iterations, t, start):
    """One alternation of template t from ``start``: the first shape fit at the best cell of a scan with the
    start shape itself, then ``iterations`` x (shape fit at the best cell, scan). A picklable task."""
    ctx = _shape_context(arg_items, knot)
    y, cells, keeps = _template_inputs(ctx, t)
    # each start goes through the whole alternation: shape and gamma are coupled, and a start compared only
    # at one cell can pick the wrong branch (two exist; spec, step 1). Fitted at a fixed (high-gamma) cell,
    # every start fell into the narrow branch, hence the scan with the start shape first.
    ref, shape, history = int(np.argmin([r["sse"] for r in _scan(ctx, t, start)])), start, []
    rows = None
    for it in range(iterations):
        g0, n_h, ne, temp, _ = cells[ref]
        shape, _, _ = spectral_fit.fit_band_shape(y, ctx["grid"], ctx["pop"],
                                                  Environment(t, g0, n_h, ne, temp, ctx["teff"]),
                                                  keeps[ref], ctx["C_"], start=shape)
        rows = _scan(ctx, t, shape)
        ref = int(np.argmin([r["sse"] for r in rows]))
        history.append((shape, rows[ref]["gamma"], rows[ref]["rms"]))
    return {"shape": shape, "history": history, "cells": rows, "start": start, "best_sse": rows[ref]["sse"]}


def _template_runs(arg_items, knot, iterations, t, starts, threads=None):
    """The runs of template t, one per start, in one process: they share its intact masks (~10 s to build)
    and the context. ``threads``: numba threads of this process. A picklable task."""
    if threads is not None:
        try:
            import numba
        except ModuleNotFoundError:
            pass
        else:
            numba.set_num_threads(threads)
    return [_shape_run(arg_items, knot, iterations, t, start) for start in starts]


def _fixed_shape_runs(arg_items, knot, t, shapes, threads=None):
    """``--shape-from``: template t scanned over the condition cells with each given band shape, no shape fit. A picklable task."""
    if threads is not None:
        try:
            import numba
        except ModuleNotFoundError:
            pass
        else:
            numba.set_num_threads(threads)
    ctx = _shape_context(arg_items, knot)
    out = []
    for shape in shapes:
        rows = _scan(ctx, t, shape)
        ref = int(np.argmin([r["sse"] for r in rows]))
        out.append({"shape": shape, "history": [(shape, rows[ref]["gamma"], rows[ref]["rms"])], "cells": rows, "start": shape,
                    "best_sse": rows[ref]["sse"]})
    return out


def _warm_bases(args, workers):
    """Build the population bases once with ``workers`` processes, so that the per-template workers load them from the cache
    instead of each building every missing basis serially (a new ``--attachment-fraction``, for one, changes the anions')."""
    _, pop = _library_and_population(args)
    teff = int(conditions.load("orion_bar")["region"]["field_teff_k"]["value"])
    pop.prepare(("kurucz", teff), workers=workers)
    pop.prepare_responses(("kurucz", teff), workers=workers)     # the captures' H loss (dissociative recombination)


def run_shape(args, knot=1.5, iterations=2, executor=None):
    """Band shape fitted per template and profile, then the conditions scan with that shape (see --fit-shape).

    The 20 runs (5 templates x 2 profiles x 2 starts) are independent; they go by template (one job of 4
    runs each) to ``executor``: any ``concurrent.futures.Executor`` (a
    ``dask.distributed.Client(...).get_executor()`` works too), else a process pool of ``args.workers``
    (1: in this process) sharing ``population.default_workers()`` cores ($CALIMA_WORKERS, else up to 8) out as numba
    threads. Each worker builds the context once.
    """
    key = _result_key(args)
    cache = _paths.get_results_dir() / f"pahchem_spectral_shape_{key}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    arg_items = tuple(sorted((k, v) for k, v in vars(args).items() if k not in ("plot", "workers")))
    base = None
    if getattr(args, "shape_from", None):
        with open(args.shape_from, "rb") as fh:
            base = pickle.load(fh)
        tasks = [(t, profile, 0, base[t][profile]["shape"]) for t in C.TEMPLATES for profile in ("lorentzian", "gaussian")]
        task_fn, extra = _fixed_shape_runs, ()
    else:
        tasks = [(t, profile, i, start) for t in C.TEMPLATES for profile in ("lorentzian", "gaussian")
                 for i, start in enumerate((spectral_fit.BandShape(profile=profile),
                                            dataclasses.replace(BROAD_START, profile=profile)))]
        task_fn, extra = _template_runs, (iterations,)
    jobs = [(t, [start for tt, _, _, start in tasks if tt == t]) for t in C.TEMPLATES]
    workers = getattr(args, "workers", 1)
    if executor is None and workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        # the pools' size, not os.cpu_count(): on a shared 256-core node that started 256 processes (2026-11-26)
        cores = population.default_workers()
        _warm_bases(args, max(workers, cores))
        threads = max(1, cores // min(workers, len(jobs)))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(task_fn, arg_items, knot, *extra, t, starts, threads) for t, starts in jobs]
            results = [r for fu in futures for r in fu.result()]
    elif executor is not None:
        futures = [executor.submit(task_fn, arg_items, knot, *extra, t, starts) for t, starts in jobs]
        results = [r for fu in futures for r in fu.result()]
    else:
        results = [r for t, starts in jobs for r in task_fn(arg_items, knot, *extra, t, starts)]
    ctx_lib = FP.library(args.library) if args.aliphatic == "none" else None
    out = {"knot": knot, "args": vars(args), "grid": spectral_fit.Grid.build()}
    lam, tmpl = C.load_templates(args.templates)
    for t in C.TEMPLATES:
        out[t] = {"observed": observed_on_grid(lam, tmpl[t], out["grid"])}
        for profile in ("lorentzian", "gaussian"):
            runs = [r for (tt, pp, _, _), r in zip(tasks, results) if tt == t and pp == profile]
            best = min(runs, key=lambda r: r["best_sse"])
            out[t][profile] = best | {"alternatives": [{k: r[k] for k in ("shape", "history", "best_sse", "start")}
                                                       for r in runs]}
            for r in runs:
                tag = "*" if r is best else " "
                print(f"{t} {profile} {tag} start {r['start'].shift_ch:+.0f}/{r['start'].fwhm_ch:.0f}: "
                      + " -> ".join(f"[rms {h[2]:.3f}, gamma {h[1]:.2g}]" for h in r["history"])
                      + f"; shape CH {r['shape'].shift_ch:+.0f}/{r['shape'].fwhm_ch:.0f}, CC {r['shape'].shift_cc:+.0f}, "
                      f"oop {r['shape'].shift_oop:+.0f}, rest FWHM {r['shape'].fwhm_rest:.0f}", flush=True)
    lib = ctx_lib if ctx_lib is not None else population.library_v400(
        include_superh=True, cache_dir=_paths.get_model_data_dir() / "pahchem_pahdb_index")
    out["library"] = [(m.name, m.nc, m.nh, m.edges) for m in lib]
    with open(cache, "wb") as fh:
        pickle.dump(out, fh)
    return out


def summarise_shape(res):
    for t in C.TEMPLATES:
        for profile in ("lorentzian", "gaussian"):
            r = res[t][profile]
            cells = r["cells"]
            g = np.array([c["gamma"] for c in cells])
            sse = np.array([c["sse"] for c in cells])
            i = int(sse.argmin())
            b = cells[i]
            s2 = sse.min() / max(b["n"] - b["p"], 1)
            ok = (sse - sse.min()) / s2 < 9.0
            edge = "low edge" if g[i] <= g.min() * 1.0001 else ("high edge" if g[i] >= g.max() * 0.9999 else "interior")
            sh = r["shape"]
            q = b["ratios"]
            print(f"{t:6s} {profile:10s} rms {b['rms']:.3f}; shifts CH/CC/oop {sh.shift_ch:+.0f}/{sh.shift_cc:+.0f}/{sh.shift_oop:+.0f}, "
                  f"FWHM CH/rest {sh.fwhm_ch:.0f}/{sh.fwhm_rest:.0f}; best gamma {g[i]:.2g} ({edge}), allowed "
                  f"{g[ok].min():.2g}-{g[ok].max():.2g}; <N_C>_C {b['mean_nc_carbon']:.0f}; emission f-/f+ "
                  f"{b['e_anion']:.2f}/{b['e_cation']:.2f} (Z>=2 {b['e_dication']:.2f}); cont {b['cont_share']:.2f}; "
                  f"PAH 3.3/11.2 {q['3.3']:.2f} 6.2 {q['6.2']:.2f} 7.7 {q['7.7']:.2f} 12.7 {q['12.7']:.2f}; "
                  f"3.4/3.3 obs {b['r34_obs']:.3f} PAH {b['r34_pah']:.3f} (aliphatic species {b['r34_ali']:.3f}), "
                  f"rms 3.36-3.62 {b['rms34']:.3f}, H off-edge {b['ali_h']:.3f}")


def plot_shape(res, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = res["grid"]
    fig, axes = plt.subplots(len(C.TEMPLATES), 2, figsize=(16, 3.2 * len(C.TEMPLATES)),
                             gridspec_kw={"width_ratios": [1, 3]})
    for row, t in zip(axes, C.TEMPLATES):
        y = res[t]["observed"]
        prof = min(("lorentzian", "gaussian"), key=lambda p: min(c["sse"] for c in res[t][p]["cells"]))
        b = min(res[t][prof]["cells"], key=lambda c: c["sse"])
        sh = res[t][prof]["shape"]
        for ax, seg in zip(row, (0, 1)):
            m = grid.segment == seg
            lam = grid.lam_um[m]
            o = np.argsort(lam)
            ax.plot(lam[o], y[m][o], "k", lw=0.8, label="observed")
            ax.plot(lam[o], (b["pah"] + b["cont"])[m][o], "C3", lw=0.8, label="PAH + continuum")
            ax.plot(lam[o], b["cont"][m][o], "C0", lw=0.8, label="continuum")
            ax.plot(lam[o], b["pah"][m][o], "C2", lw=0.6, alpha=0.8, label="PAH population")
            if b["pah_ali"].any():
                ax.plot(lam[o], (b["pah_ali"] + b["cont"])[m][o], "C1", lw=0.6, label="aliphatic species + continuum")
            ax.plot(lam[o], (y - b["pah"] - b["cont"])[m][o], "0.5", lw=0.5, label="residual")
        row[1].set_title(f"{t} ({prof}): rms {b['rms']:.3f}, gamma {b['gamma']:.2g}, <N_C>_C {b['mean_nc_carbon']:.0f}; "
                         f"shifts {sh.shift_ch:+.0f}/{sh.shift_cc:+.0f}/{sh.shift_oop:+.0f}, FWHM {sh.fwhm_ch:.0f}/{sh.fwhm_rest:.0f}",
                         fontsize=9)
        row[1].legend(fontsize=7, ncol=5)
    fig.tight_layout()
    tag = "" if res["args"].get("aliphatic", "none") == "none" else f"_aliphatic_{res['args']['aliphatic']}"
    path = Path(out_dir) / f"population_spectral_fit_shape{tag}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def summarise(res):
    for t in C.TEMPLATES:
        cells = res[t]["cells"]
        g = np.array([c["gamma"] for c in cells])
        for k in KNOTS:
            sse = np.array([c[k]["sse"] for c in cells])
            i = int(sse.argmin())
            b = cells[i][k]
            s2 = sse.min() / max(b["n"] - b["p"], 1)
            ok = (sse - sse.min()) / s2 < 9.0
            edge = "low edge" if g[i] <= g.min() * 1.0001 else ("high edge" if g[i] >= g.max() * 0.9999 else "interior")
            r = b["ratios"]
            print(f"{t:6s} knots {k:3.1f}: rms {b['rms']:.3f}; best gamma {g[i]:.2g} ({edge}), allowed {g[ok].min():.2g}-{g[ok].max():.2g} "
                  f"of {g.min():.2g}-{g.max():.2g}; <N_C> {b['mean_nc']:.0f} (C-wt {b['mean_nc_carbon']:.0f}); "
                  f"emission f-/f+ {b['e_anion']:.2f}/{b['e_cation']:.2f} (Z>=2 {b['e_dication']:.2f}); cont {b['cont_share']:.2f}; "
                  f"PAH 3.3/11.2 {r['3.3']:.2f} 6.2 {r['6.2']:.2f} 7.7 {r['7.7']:.2f} 12.7 {r['12.7']:.2f}")


def plot(res, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = res["grid"]
    fig, axes = plt.subplots(len(C.TEMPLATES), 2, figsize=(16, 3.2 * len(C.TEMPLATES)),
                             gridspec_kw={"width_ratios": [1, 3]})
    for row, t in zip(axes, C.TEMPLATES):
        cells, y = res[t]["cells"], res[t]["observed"]
        b = min(cells, key=lambda c: c[1.5]["sse"])[1.5]
        for ax, seg in zip(row, (0, 1)):
            m = grid.segment == seg
            lam = grid.lam_um[m]
            o = np.argsort(lam)
            ax.plot(lam[o], y[m][o], "k", lw=0.8, label="observed")
            ax.plot(lam[o], (b["pah"] + b["cont"])[m][o], "C3", lw=0.8, label="PAH + continuum")
            ax.plot(lam[o], b["cont"][m][o], "C0", lw=0.8, label="continuum")
            ax.plot(lam[o], b["pah"][m][o], "C2", lw=0.6, alpha=0.8, label="PAH population")
            ax.plot(lam[o], (y - b["pah"] - b["cont"])[m][o], "0.5", lw=0.5, label="residual")
            ax.set_title(f"{t}: rms {b['rms']:.3f}, <N_C>_C {b['mean_nc_carbon']:.0f}", fontsize=9)
        row[1].legend(fontsize=7, ncol=5)
    axes[-1][0].set_xlabel("wavelength [um]")
    axes[-1][1].set_xlabel("wavelength [um]")
    fig.tight_layout()
    path = Path(out_dir) / "population_spectral_fit.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--templates", type=Path, required=True)
    ap.add_argument("--library", choices=("m20", "v400"), default="v400")
    ap.add_argument("--ip-shift", default="")
    ap.add_argument("--capture-scale", type=float, default=1.0)
    ap.add_argument("--capture-model", choices=population.CAPTURE_MODELS, default=Params().capture_model, help="Params.capture_model")
    ap.add_argument("--capture-t-power", type=float, default=0.0, help="Params.capture_t_power (cation capture x (T/300 K)^-x)")
    ap.add_argument("--attachment-fraction", type=float, default=1.0,
                    help="Params.attachment_fraction (f, neutral attachment), with --attachment-model constant")
    ap.add_argument("--attachment-model", choices=("constant", "ea", "size"), default=Params().attachment_model, help="Params.attachment_model")
    ap.add_argument("--attachment-ea-half", type=float, default=2.0, help="Params.attachment_ea_half [eV], with --attachment-model ea")
    ap.add_argument("--attachment-nc-half", type=float, default=50.0, help="Params.attachment_nc_half, with --attachment-model size")
    ap.add_argument("--shape-from", default=None,
                    help="with --fit-shape: a pahchem_spectral_shape_<key>.pkl whose band shape per template and profile is kept "
                         "fixed (no shape fit; the conditions are rescanned): fast sensitivity runs of the charge inputs")
    ap.add_argument("--stretch-scale", default="1", help="CH-stretch Einstein A factor, or 'matrix' (alias 'lab') or 'gas'")
    ap.add_argument("--intact-min", type=float, default=0.5,
                    help="keep a molecule where this share of it emits (see --hydrogenation)")
    ap.add_argument("--hydrogenation", choices=("emit", "intact"), default="emit",
                    help="emit: N_H0 ... N_H0-3 emit in their chain proportions; intact: the intact molecule only")
    ap.add_argument("--aliphatic", choices=("none", "free"), default="none",
                    help="with --fit-shape: add the v4.00 species with H off the aromatic edges; 'free' lets them in "
                         "at every cell (no hydrogenation constraint)")
    ap.add_argument("--band-convention", default=None, choices=sorted(band_conventions.CONVENTIONS),
                    help="the molecule columns under this band convention (Population.spectra), no shape fit; not with "
                         "--fit-shape (the free reference). Default: band_conventions.DEFAULT (sourced_tdep since "
                         "clean-up topic 8, G2; legacy before)")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--workers", type=int, default=min(len(C.TEMPLATES), os.cpu_count() or 1),
                    help="processes for the band-shape runs of --fit-shape, one template each (1: serial); "
                         "not part of the result")
    ap.add_argument("--fit-shape", action="store_true",
                    help="fit the global band shape (shifts per mode class, two widths, Lorentzian or Gaussian) per template")
    args = ap.parse_args()
    if args.fit_shape and args.band_convention is not None:
        raise SystemExit("--band-convention fixes the shapes: not with --fit-shape")
    # macOS keeps freed large blocks dirty for reuse (libmalloc's large cache): the anions' Attachment builds left
    # ~2.4 GB of them in each process, against ~0.4 GB live (2026-11-02). The workers, started after this, go without.
    os.environ.setdefault("MallocLargeCache", "0")
    if args.fit_shape:
        res = run_shape(args)
        summarise_shape(res)
        if args.plot:
            plot_shape(res, _paths.get_plots_dir("pahchem"))
        return
    res = run(args)
    summarise(res)
    if args.plot:
        plot(res, _paths.get_plots_dir("pahchem"))


if __name__ == "__main__":
    main()
