#!/usr/bin/env python3
"""Figures of docs/physics/pah-photophysics/energetic-particles.md (cosmic rays, the CR-induced UV field and hot gas),
into docs/_static/pah_photophysics/07-energetic-particles/.

1. stopping.png: the stopping per electron of C24H12 for protons and alphas (per nucleon) and of C54H18 for electrons,
   on the octopus df/dW (solid) and Li & Draine's (dashed), against NIST's polystyrene; inset: the TRK sum over 6 N_C + N_H.
2. beb.png: the electron-impact ionisation (dz >= 1) of anthracene, pyrene, coronene and circumcoronene against BEB(HF)
   (Kim & Rudd on our Hartree-Fock orbitals), the dipole model (the default) and its BEB-scaled form
   (``Params.electron_ionisation = "beb_hf"``), with the published BEB peaks.
3. estar.png: the E* distribution per passage of cosmic-ray protons, electrons, C-O and Fe-Ni nuclei (Padovani's L
   spectrum) on C24H12 and C54H18, with the routings' thresholds: the 320 eV grid top (the default routing's only
   destruction threshold), where the hybrid's multifragmentation ramp opens (E' = 1.3 N_C, opt-in) and Chabot's line at
   q = 1, 2 (opt-in).
4. cr_vs_zeta.png: per neutral molecule against zeta_H, the direct passages' ionisation and deposited E*, the CR-UV
   field's and the starlight's ionisation and absorbed photon power (which includes what photoelectrons carry away, so
   it is an upper bound on their internal energy, not like for like with the passages' E*) in the dark (G0 1e-3) and
   diffuse (G0 1.7) cells; destruction events in the dark cell with and without the CR-UV field.
5. cr_uv.png: the CR-UV spectrum of the sources (heays17, crispy), the ionisation of C24H12 / C54H18 in it against zeta,
   and the photon flux Phi against the literature.
6. hot_gas.png: hot gas (n_H = n_e = 1, Micelotta's ions, G0 1) at 3e4-1e8 K: <Z>, the carbon-loss lifetime N_C / carbon
   and 1 / events against Micelotta+10b's Table 2 fits (electrons + ions), and pahchem / Micelotta (check_hot_gas_micelotta's
   cell; ``--hot`` picks the molecules), at the default routing.
7. routing.png: the probability that a passage's product is destroyed and the carbon it loses, against E*, for C24H12
   and C96H24 at charge +2, under the default routing (grid_top: the population's own first event only) and the opt-in
   routings (fragmentation_chain, chabot20, hybrid, hybrid with the C2H2+ charge-separation channel).

Fields are cut at 13.6 eV; figures 1-5 and 7 run on the laptop (C24H12, C54H18; about 10 minutes,
``CALIMA_WORKERS=2``).

    python diagnostics/pahchem/docs_figures/07_energetic_particles.py [--outdir DIR] [--only N ...]
        [--save NPZ] [--data-only] [--hot 50 100 200] [--workers N]
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.pahchem import cosmic_rays as cr
from pycalima.pahchem import cr_uv, impact, photo
from pycalima.pahchem import population as P
from pycalima.pahchem.baseline import Environment, Params

OUTDIR = Path(__file__).resolve().parents[3] / "docs/_static/pah_photophysics/07-energetic-particles"
COL = ["#1f4e79", "#c0392b", "#e69f00", "#2e8b57", "#7f7f7f", "#8e44ad", "k"]
NAMES = ("C24H12 (18)", "C54H18 (37)")
LABELS = (r"C$_{24}$H$_{12}$", r"C$_{54}$H$_{18}$")
STATES = ("C24H12", "C54H18")
UV = "octopus_library"
LI_DRAINE = r"Li \& Draine"
ZETAS = np.array([1e-17, 3e-17, 1e-16, 3e-16, 1e-15])


def style():
    import matplotlib
    matplotlib.use("Agg")
    from pycalima.plotting_style import use_calima_style

    use_calima_style()


def ticks(ax):
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", bottom=True, top=True, left=True, right=True)
    ax.tick_params(which="major", length=5)
    ax.tick_params(which="minor", length=2.6)
    ax.grid(False)


def save(fig, path):
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def molecules(params):
    """The population's own (calibrated) C24H12 and C54H18."""
    f = _paths.get_model_data_dir() / "pahchem_pahdb_index"
    by = {m.name: m for m in P.library_v400(cache_dir=f)}
    return P.Population([by[n] for n in NAMES], {"all": (1.0, 1e4)}, params=params, cache_dir=None)


# -- figure 1 ------------------------------------------------------------------------------------------------------
def data_stopping():
    w = impact.w_grid()
    out = {}
    for uv in ("octopus_library", "li_draine"):
        for name, proj, nc, nh, t in (("p", impact.PROTON, 24, 12, np.geomspace(1e5, 1e9, 41)),
                                      ("alpha", impact.ALPHA, 24, 12, np.geomspace(1e5, 1e9, 41) * 4),
                                      ("e", impact.ELECTRON, 54, 18, np.geomspace(1e3, 1e9, 49))):
            f = impact.oscillator_strength(nc, nh, 0, w, uv)
            s = [impact.collisions(proj, ti, f, w, correction=impact.low_speed_correction(proj, ti)).stopping
                 for ti in t] if not proj.is_electron else [impact.collisions(proj, ti, f, w).stopping for ti in t]
            out[f"stop/{uv}/{name}"] = np.array([t, np.array(s) / (6 * nc + nh)])
        out[f"trk/{uv}"] = np.array([np.trapezoid(impact.oscillator_strength(nc, nh, 0, w, uv), w) / (6 * nc + nh)
                                     for nc, nh in ((24, 12), (54, 18), (96, 24))])
    return out


def fig_stopping(d, outdir):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, names, xl in ((axes[0], ("p", "alpha"), r"$T/A$ [eV u$^{-1}$]"), (axes[1], ("e",), r"$T$ [eV]")):
        for i, name in enumerate(names):
            prog = {"p": "pstar", "alpha": "astar", "e": "estar"}[name]
            lab = {"p": "p", "alpha": r"$\alpha$", "e": r"e$^-$"}[name]
            per_u = 4.0 if name == "alpha" else 1.0
            for uv, ls in (("octopus_library", "-"), ("li_draine", "--")):
                t, s = d[f"stop/{uv}/{name}"]
                s = np.where(s > 0.0, s, np.nan)                        # below the low-speed correction's floor
                ax.plot(t / per_u, s, ls, color=COL[i], lw=1.6,
                        label=f"{lab}, {'octopus' if uv == UV else LI_DRAINE}")
            t, _ = d[f"stop/{UV}/{name}"]
            ref = []
            for ti in t:
                try:
                    ref.append(float(impact.polystyrene_stopping_per_electron(prog, ti)))
                except ValueError:
                    ref.append(np.nan)
            ax.plot(t / per_u, ref, "o", ms=3, color=COL[i], mfc="none", label=f"{lab}, NIST polystyrene")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel(r"stopping per electron [eV cm$^2$]")
        ticks(ax)
        ax.legend(frameon=False, fontsize=8, loc="upper right" if ax is axes[0] else "lower left")
    ins = axes[1].inset_axes([0.6, 0.55, 0.36, 0.33])
    for uv, m in (("octopus_library", "o"), ("li_draine", "s")):
        ins.plot([24, 54, 96], d[f"trk/{uv}"], m + "-", color="k", ms=3, lw=0.8, mfc="none" if m == "s" else "k")
    ins.axhline(1.0, color=COL[4], lw=0.6)
    ins.set_title("TRK: filled octopus, open Li \\& Draine", fontsize=7)
    ins.set_xlabel(r"$N_{\rm C}$", fontsize=8)
    ins.set_ylabel(r"$\int f\,dW/(6N_{\rm C}+N_{\rm H})$", fontsize=7)
    ins.tick_params(labelsize=7)
    ticks(ins)
    save(fig, outdir / "stopping.png")


# -- figure 2 ------------------------------------------------------------------------------------------------------
BEB = {"anthracene": (14, 10, 7.41, "anthracene_cc-pvdz", r"C$_{14}$H$_{10}$"),
       "pyrene": (16, 10, 7.43, "pyrene_cc-pvdz", r"C$_{16}$H$_{10}$"),
       "coronene": (24, 12, 7.29, "coronene_cc-pvdz", r"C$_{24}$H$_{12}$"),
       "circumcoronene": (54, 18, 6.2, "circumcoronene_6-31g", r"C$_{54}$H$_{18}$")}
#: published BEB peaks [A^2]: Krishnadas+24 Table 4 (HF), Appl. Sci. 15, 9562 Table 2 (OVGF)
PUBLISHED = {"anthracene": (("Krishnadas+24", 28.144), ("Appl. Sci. 2025", 32.3)), "pyrene": (("Krishnadas+24", 30.991),)}


def data_beb():
    out = {}
    t = np.geomspace(12.0, 5000.0, 40)
    for name, (nc, nh, ip, _, _) in BEB.items():
        y = lambda e, ip=ip: photo.yield_jochims1996(e, ip)                       # noqa: E731
        s = []
        for ti in t:
            d = impact.deposition(impact.impact_collisions(impact.ELECTRON, ti, nc, nh, 0, ip_ev=ip, uv_model=UV), ip, y,
                                  e_max=max(2.0 * ti, 100.0))
            s.append((d.total(1) + d.total(2)) / 1e-16)
        out[f"beb/{name}"] = np.array([t, s, impact.beb_hf_sigma(nc, nh, t)])
    return out


def fig_beb(d, outdir):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, (name, (nc, nh, ip, f, lab)) in zip(axes, BEB.items()):
        t, model, fit = d[f"beb/{name}"]
        tb, sb = np.loadtxt(_paths.get_external_data_path("pahchem", f"beb_hf_{f}_sigma.csv"), delimiter=",",
                            unpack=True, comments="#")
        ax.plot(tb, sb, "-", color="k", lw=1.6, label="BEB(HF), this work")
        ax.plot(t, model, "-", color=COL[0], lw=1.6, label="dipole model (default)")
        ax.plot(t, np.minimum(model, fit), "--", color=COL[1], lw=1.6, label=r"BEB-scaled (beb\_hf, opt-in)")
        for i, (ref, v) in enumerate(PUBLISHED.get(name, ())):
            ax.plot(tb[np.argmax(sb)], v, "o^"[i], color=COL[2 + i], ms=6, label=f"{ref} peak")
        ax.set_xscale("log")
        ax.set_xlim(10, 5000)
        ax.set_xlabel(r"$T$ [eV]")
        ax.set_title(lab)
        ax.set_ylim(-5, 195)
        ticks(ax)
        ax.legend(frameon=False, fontsize=7.5)
    axes[0].set_ylabel(r"$\sigma_{\rm ion}$ [$10^{-16}$ cm$^2$]")
    save(fig, outdir / "beb.png")


# -- figure 3 ------------------------------------------------------------------------------------------------------
FIG3_PROJ = (("H", "p"), ("e", r"e$^-$"), ("C-O", "C-O"), ("Fe-Ni", "Fe-Ni"))


def hybrid_ramp_opening(mol, q, params):
    """E* [eV] where the hybrid's multifragmentation ramp opens (E' = E* minus the chain's H shell reaches 1.3 N_C) and
    where it is full (3 times that), for the product of charge q."""
    ch = P.passage_hybrid_chain(mol, q, params)
    ep = np.maximum.accumulate(np.maximum(ch.e - ch.hydrogen * (params.h_even[0] + P.PASSAGE_MF_H_KE_EV), 0.0))
    e1 = P.PASSAGE_MF_EV_PER_C * mol.nc
    return tuple(float(ch.e[np.argmax(ep > f * e1)]) if ep[-1] > f * e1 else np.inf for f in (1.0, P.PASSAGE_MF_WINDOW))


def data_estar(pop):
    out = {}
    p = pop.p
    spectra = dict((pr.name, (pr, j)) for pr, j in cr.projectile_spectra("L", cr.STANDARD_COLUMN))
    for s, mol in enumerate(pop.library):
        ip = P._ladder_ip(mol, 0)
        y = lambda w, mol=mol: P._yield(mol, 0, p, energy_ev=w)                    # noqa: E731
        sel = [spectra[k] for k, _ in FIG3_PROJ]
        ps = impact.passage_spectrum(mol.nc, mol.nh, 0, ip, sel, y, de=1.0, e_max=1000.0, dz_max=15,
                                     partition=p.photoelectron_partition, uv_model=p.uv_cross_section,
                                     ladder=P.impact_ladder(mol, 0, p, 15), reference_ev=P.photoelectron_reference(mol, p))
        for k, _ in FIG3_PROJ:
            v = ps[k]
            out[f"estar/{mol.nc}/{k}"] = np.array([v.e, v.P.sum(axis=0) / v.passages])
        out[f"ramp/{mol.nc}"] = np.array(hybrid_ramp_opening(mol, 0, replace(p, passage_multifragmentation="hybrid")))
    return out


def fig_estar(d, outdir):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, nc, lab in ((axes[0], 24, LABELS[0]), (axes[1], 54, LABELS[1])):
        for i, (k, name) in enumerate(FIG3_PROJ):
            e, p = d[f"estar/{nc}/{k}"]
            ax.plot(e[1:], p[1:], "-", color=COL[i], lw=1.4, label=name)
        for q, ls in ((1, "-."), (2, "--")):
            em = float(impact.multifragmentation_energy(nc, q))
            if np.isfinite(em):                                         # none below Q/N_C = 3/60
                ax.axvline(em, color=COL[5], ls=ls, lw=0.9, label=f"Chabot line, $Z = {q}$ (opt-in)")
        e_open, e_full = d[f"ramp/{nc}"]
        ax.axvspan(e_open, min(e_full, 1e4), color=COL[3], alpha=0.15, lw=0, label="hybrid ramp (opt-in)")
        ax.axvline(P.CR_E_MAX_EV, color="k", ls="-", lw=0.7, label="grid top (320 eV)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, 1000)
        ax.set_ylim(1e-9, 1)
        ax.set_xlabel(r"$E^*$ [eV]")
        ax.set_title(f"{lab}, L spectrum")
        ticks(ax)
    axes[0].set_ylabel(r"$dP/dE^*$ per passage [eV$^{-1}$]")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left", ncol=2)
    save(fig, outdir / "estar.png")


# -- figure 4 ------------------------------------------------------------------------------------------------------
def dark(zeta):
    return Environment("dark", 1e-3, 1.0, 1e-4, 10.0, None, zeta_cr=zeta)


def diffuse(zeta=0.0):
    return Environment("diffuse", 1.7, 50.0, 8e-3, 80.0, None, zeta_cr=zeta)


def without_cr_uv(env):
    """``env`` holding a negligible CR-UV part, so the population (J1) does not add its own."""
    sig = cr_uv.signature("heays17")
    return replace(env, field_sum=((("draine",), 1.0), (("cr_uv", "heays17", float(env.cr_uv_x_h2), sig), 1e-30)))


def data_cr_vs_zeta(pop):
    out = {}
    p = pop.p
    E = P.E_PH
    for s, mol in enumerate(pop.library):
        sig = photo.sigma_uv(mol.nc, 0, E, p.uv_cross_section)
        y = P._yield(mol, 0, p)
        st = {sh: P.cr_passages(mol, 0, p, sh) for sh in ("L", "H")}
        ion, heat, uv_ion, uv_heat = [], [], [], []
        for z in ZETAS:
            a = dict(zip(("L", "H"), cr.blend_weights(z)))
            ion.append(sum(a[sh] * st[sh][0][1:].sum() for sh in a))
            heat.append(sum(a[sh] * st[sh][2] for sh in a))
            f = cr_uv.field(2.0 * z, energy_ev=E)
            uv_ion.append(photo.ionisation_rate(f, sig, y, E))
            uv_heat.append(f.photon_rate(sig * E, E))
        star = []
        for env in (dark(0.0), diffuse()):
            f = P.env_field(env)
            star += [photo.ionisation_rate(f, sig, y, E), f.photon_rate(sig * E, E)]
        out[f"zeta/{mol.nc}"] = np.array([ion, heat, uv_ion, uv_heat])
        out[f"zeta_star/{mol.nc}"] = np.array(star)
    hacked = hasattr(P.Population, "cell_shape")                       # J1: the population adds the CR-UV field
    ev, ev0 = [], []
    for z in ZETAS:
        ev.append(pop.destruction_rates(dark(z))["events"])
        if hacked:
            try:
                ev0.append(pop.destruction_rates(without_cr_uv(dark(z)))["events"])
            except ValueError as ex:          # a cell that does not converge leaves a gap (C54H18 at 1e-16 did until 3ed681b)
                print(f"zeta {z:g} without CR-UV: {ex}", flush=True)
                ev0.append(np.full(len(pop.library), np.nan))
    out["events"] = np.array(ev)
    if hacked:
        out["events_no_cr_uv"] = np.array(ev0)
    else:
        out["events_no_cr_uv"] = np.array(ev)
    out["events_no_cr"] = pop.destruction_rates(dark(0.0))["events"]
    return out


def fig_cr_vs_zeta(d, outdir):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.3), gridspec_kw={"wspace": 0.30})
    for s, (nc, lab) in enumerate(((24, LABELS[0]), (54, LABELS[1]))):
        ion, heat, uv_ion, uv_heat = d[f"zeta/{nc}"]
        star = d[f"zeta_star/{nc}"]
        ls = "-" if s == 0 else "--"
        for ax, direct, uv, sd, sf in ((axes[0], ion, uv_ion, star[0], star[2]), (axes[1], heat, uv_heat, star[1], star[3])):
            ax.plot(ZETAS, direct, ls, color=COL[0], lw=1.6, label=f"direct passages, {lab}")
            ax.plot(ZETAS, uv, ls, color=COL[1], lw=1.6, label=f"CR-UV field, {lab}")
            ax.axhline(sd, color=COL[4], ls=ls, lw=0.9, label=f"starlight, dark cell, {lab}")
            ax.axhline(sf, color=COL[2], ls=ls, lw=0.9, label=f"starlight, diffuse cell, {lab}")
        ax = axes[2]
        ax.plot(ZETAS, d["events"][:, s], ls, color=COL[1], lw=1.6, label=f"with CR-UV, {lab}")
        ax.plot(ZETAS, d["events_no_cr_uv"][:, s], ls, color=COL[0], lw=1.6, label=f"without CR-UV, {lab}")
        ax.axhline(d["events_no_cr"][s], color=COL[4], ls=ls, lw=0.9, label=rf"$\zeta_{{\rm CR}} = 0$, {lab}")
    for ax, yl in zip(axes, (r"ionisations per neutral [s$^{-1}$]", r"$E^*$ (passages) / absorbed power (photons) [eV s$^{-1}$]",
                             r"destruction events, dark cell [s$^{-1}$]")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\zeta_{\rm CR}$ [s$^{-1}$]")
        ax.set_ylabel(yl)
        ticks(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.16), ncol=4)
    axes[2].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.16), ncol=2)
    axes[2].set_ylim(1e-20, 1e-13)
    save(fig, outdir / "cr_vs_zeta.png")


# -- figure 5 ------------------------------------------------------------------------------------------------------
#: Phi [photons cm^-2 s^-1] in the literature (plan c09): Prasad & Tarafdar 83, Cecchi-Pestellini & Aiello 92,
#: Padovani+24 eq. 26 (per total zeta, R_V 3.1), all at zeta(H2) = 1e-17
PHI_LIT = (("PT83", 794.0), ("CPA92", 1760.0), ("Padovani+24", 457.0))


def data_cr_uv(pop):
    out = {}
    E = np.arange(6.0, 13.6 + 1e-9, 0.005)
    for src in cr_uv.SOURCES:
        f = cr_uv.field(1e-17, source=src, energy_ev=E)
        out[f"spec/{src}"] = np.array([E, f.flux_on(E)])
        fe = cr_uv.field(1e-17, source=src, energy_ev=P.E_PH)
        out[f"phi/{src}"] = np.array([np.trapezoid(fe.flux_on(P.E_PH), P.E_PH)])
        for s, mol in enumerate(pop.library):
            sig = photo.sigma_uv(mol.nc, 0, P.E_PH, pop.p.uv_cross_section)
            y = P._yield(mol, 0, pop.p)
            out[f"ion/{src}/{mol.nc}"] = np.array([photo.ionisation_rate(cr_uv.field(2 * z, source=src, energy_ev=P.E_PH),
                                                                         sig, y, P.E_PH) for z in ZETAS])
    return out


def fig_cr_uv(d, outdir):
    import matplotlib.pyplot as plt

    srcs = [k.split("/")[1] for k in d if k.startswith("spec/")]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.2), gridspec_kw={"wspace": 0.30})
    for i, src in enumerate(srcs):
        E, F = d[f"spec/{src}"]
        axes[0].plot(E, np.where(F > 0, F, np.nan), "-", color=COL[i], lw=0.6, label=src)
        for s, (nc, lab) in enumerate(((24, LABELS[0]), (54, LABELS[1]))):
            axes[1].plot(ZETAS, d[f"ion/{src}/{nc}"], "-" if s == 0 else "--", color=COL[i], lw=1.6, label=f"{src}, {lab}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"$E$ [eV]")
    axes[0].set_ylabel(r"$F$ [photons cm$^{-2}$ s$^{-1}$ eV$^{-1}$], $\zeta({\rm H_2}) = 10^{-17}$")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel(r"$\zeta_{\rm CR}$ [s$^{-1}$]")
    axes[1].set_ylabel(r"photoionisations per neutral [s$^{-1}$]")
    bars = [(src, float(d[f"phi/{src}"][0])) for src in srcs] + list(PHI_LIT)
    x = np.arange(len(bars))
    axes[2].bar(x, [b[1] for b in bars], color=COL[:len(srcs)] + [COL[5]] * len(PHI_LIT))
    axes[2].set_xticks(x, [b[0] for b in bars], rotation=35, ha="right", fontsize=9)
    axes[2].set_ylabel(r"$\Phi$ [photons cm$^{-2}$ s$^{-1}$], $\zeta({\rm H_2}) = 10^{-17}$")
    for xi, (_, v) in zip(x, bars):
        axes[2].annotate(f"{v:.0f}", (xi, v), ha="center", va="bottom", fontsize=8)
    for ax in axes[:2]:
        ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ticks(ax)
    axes[2].tick_params(axis="x", which="minor", bottom=False, top=False)
    save(fig, outdir / "cr_uv.png")


# -- figure 6 ------------------------------------------------------------------------------------------------------
def _micelotta():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import check_hot_gas_micelotta as M

    return M


def data_hot(ncs, workers):
    M = _micelotta()
    names = dict(M.PAIRS)
    f = _paths.get_model_data_dir() / "pahchem_pahdb_index"
    by = {m.name: m for m in P.library_v400(cache_dir=f)}
    pop = P.Population([by[names[nc]] for nc in ncs], {"all": (1.0, 1e4)}, params=Params(hot_gas=True), cache_dir=None)
    zs = np.array(pop.zs, float)
    out = {f"hot/{nc}": np.zeros((3, M.TEMPS.size)) for nc in ncs}       # <Z>, carbon, events
    for i, t in enumerate(M.TEMPS):
        e = Environment("hot", 1.0, 1e-4, 1.0, float(t), None, optical_isrf=0.0, ions=M.IONS)
        pop.prepare_hot(float(t), workers=workers, ions=tuple(dict(M.IONS)))
        d, fz = pop.destruction_rates(e), pop.charge_matrix(e)
        for s, nc in enumerate(ncs):
            out[f"hot/{nc}"][:, i] = (fz[s] @ zs, d["carbon"][s], d["events"][s])
        print(f"hot T {t:.1e} done", flush=True)
    out["hot_T"] = M.TEMPS
    return out


def fig_hot(d, outdir):
    import matplotlib.pyplot as plt

    M = _micelotta()
    T = d["hot_T"]
    ncs = [int(k.split("/")[1]) for k in d if k.startswith("hot/")]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.2), gridspec_kw={"wspace": 0.30})
    for i, nc in enumerate(ncs):
        z, carbon, events = d[f"hot/{nc}"]
        mic = M.micelotta_j(nc, T) + M.micelotta_j(nc, T, "ions")
        c = COL[i]
        lab = rf"$N_{{\rm C}} \approx {nc}$"
        axes[0].plot(T, z, "o-", color=c, ms=3, lw=1.6, label=lab)
        axes[1].plot(T, nc / carbon / M.YR, "o-", color=c, ms=3, lw=1.6, label=f"{lab}: $N_{{\\rm C}}$/carbon")
        axes[1].plot(T, 1.0 / events / M.YR, "s--", color=c, ms=3, lw=1.2, label=f"{lab}: 1/events")
        axes[1].plot(T, nc / mic / M.YR, ":", color=c, lw=1.6, label=f"{lab}: Micelotta+10b (e + ions)")
        axes[2].plot(T, carbon / mic, "o-", color=c, ms=3, lw=1.6, label=lab)
    axes[2].axhline(1.0, color=COL[4], lw=0.8)
    for ax, yl in zip(axes, (r"$\langle Z \rangle$", r"lifetime at $n_{\rm H} = n_e = 1$ cm$^{-3}$ [yr]",
                             r"carbon loss, CALIMA / Micelotta+10b")):
        ax.set_xscale("log")
        ax.set_xlabel(r"$T$ [K]")
        ax.set_ylabel(yl)
        ticks(ax)
    axes[1].set_yscale("log")
    axes[2].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, outdir / "hot_gas.png")


# -- figure 7 ------------------------------------------------------------------------------------------------------
ROUTE_MOLS = (("C24H12 (18)", r"C$_{24}$H$_{12}$"), ("C96H24 (108)", r"C$_{96}$H$_{24}$"))
ROUTE_Q = 2
ROUTE_E = np.arange(0.0, 320.5, 0.5)
ROUTINGS = (("grid_top", "grid_top (default)"), ("fragmentation_chain", "fragmentation_chain"), ("chabot20", "chabot20"),
            ("hybrid", "hybrid"), ("hybrid_cs", r"hybrid + C$_2$H$_2^+$ separation"))


def data_routing():
    """P_dest(E*) and the carbon lost of a product of charge +2, per routing (the routed P, C of ``passage_destruction``
    for the opt-ins; for grid_top the population's own first event, the hybrid chain's p_first, 2 C each)."""
    f = _paths.get_model_data_dir() / "pahchem_pahdb_index"
    by = {m.name: m for m in P.library_v400(cache_dir=f)}
    out = {"route/e": ROUTE_E}
    for name, _ in ROUTE_MOLS:
        mol = by[name]
        for key, _ in ROUTINGS:
            p = replace(Params(), passage_multifragmentation="hybrid" if key.startswith("hybrid") else key,
                        passage_charge_separation=key == "hybrid_cs")
            if key == "grid_top":
                ch = P.passage_hybrid_chain(mol, ROUTE_Q, replace(p, passage_multifragmentation="hybrid"))
                pc = np.interp(ROUTE_E, ch.e, ch.p_first)
                c = 2.0 * pc
            elif key.startswith("hybrid"):
                pc, c, _, _ = P.passage_hybrid(mol, ROUTE_Q, p, ROUTE_E)
            else:
                pr, cr_ = P.passage_destruction(mol, ROUTE_Q, p, ROUTE_E, 1)
                pc, c = pr[0], cr_[0]
            out[f"route/{mol.nc}/{key}"] = np.array([pc, c])
        ch = P.passage_hybrid_chain(mol, ROUTE_Q, replace(Params(), passage_multifragmentation="hybrid"))
        out[f"route/{mol.nc}/ramp"] = np.array(hybrid_ramp_opening(mol, ROUTE_Q, replace(Params(), passage_multifragmentation="hybrid")))
        print("routing", name, flush=True)
    return out


def fig_routing(d, outdir):
    import matplotlib.pyplot as plt

    e = d["route/e"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    cols = dict(zip((k for k, _ in ROUTINGS), (COL[4], COL[2], COL[5], COL[0], COL[1])))
    for j, (name, lab) in enumerate(ROUTE_MOLS):
        nc = int(name[1:3] if name[1:3].isdigit() else name[1:2])
        for key, klab in ROUTINGS:
            pc, c = d[f"route/{nc}/{key}"]
            ls = "-" if key in ("grid_top", "hybrid") else "--"
            axes[0, j].plot(e, pc, ls, color=cols[key], lw=1.6, label=klab)
            axes[1, j].plot(e, c, ls, color=cols[key], lw=1.6)
        e_open, e_full = d[f"route/{nc}/ramp"]
        for ax in axes[:, j]:
            ax.axvspan(e_open, min(e_full, 1e4), color=COL[0], alpha=0.1, lw=0)
            ax.axvline(P.CR_E_MAX_EV, color="k", lw=0.7)
            ax.set_xlim(0, 330)
            ticks(ax)
        axes[0, j].set_title(rf"{lab}$^{{2+}}$")
        axes[1, j].set_xlabel(r"$E^*$ [eV]")
        axes[1, j].set_ylim(0, nc)
        axes[0, j].set_ylim(-0.03, 1.05)
    axes[0, 0].set_ylabel("probability of destruction")
    axes[1, 0].set_ylabel("carbon atoms lost")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.45))
    save(fig, outdir / "routing.png")


# -- main ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--only", nargs="*", type=int, default=[1, 2, 3, 4, 5, 7])
    ap.add_argument("--save", help="write the computed arrays to this npz")
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--hot", nargs="*", type=int, default=[50, 100], help="figure 6's N_C (50, 100)")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    d = {}
    pop = molecules(Params(cosmic_rays=True)) if {3, 4, 5} & set(a.only) else None
    if 1 in a.only:
        d.update(data_stopping())
    if 2 in a.only:
        d.update(data_beb())
    if 3 in a.only:
        d.update(data_estar(pop))
    if 4 in a.only:
        d.update(data_cr_vs_zeta(pop))
    if 5 in a.only:
        d.update(data_cr_uv(pop))
    if 6 in a.only:
        d.update(data_hot(a.hot, a.workers))
    if 7 in a.only:
        d.update(data_routing())
    if a.save:
        np.savez(a.save, **d)
    if a.data_only:
        return
    style()
    if 1 in a.only:
        fig_stopping(d, outdir)
    if 2 in a.only:
        fig_beb(d, outdir)
    if 3 in a.only:
        fig_estar(d, outdir)
    if 4 in a.only:
        fig_cr_vs_zeta(d, outdir)
    if 5 in a.only:
        fig_cr_uv(d, outdir)
    if 6 in a.only:
        fig_hot(d, outdir)
    if 7 in a.only:
        fig_routing(d, outdir)


if __name__ == "__main__":
    main()
