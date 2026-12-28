#!/usr/bin/env python3
"""PAHdb v4.00 data QC (``population.qc_reason``): which records ``library_v400`` drops, and what they did.

1. Over the records ``library_v400`` groups (default selection, then ``include_superh``), the records failing the QC,
   printed as ``population.V400_QC_DROPPED`` and checked against it.
2. The cascade of each dropped state after a 10 eV deposit (``emission.emission_by_energy``), with its outlier mode
   and with that mode's Einstein A set to zero: the share of the emitted energy the mode carries, and k_IR(5 eV).
3. Figures:
   - B-fig1: C98H28 (565) +1 and +2, their 10 eV cascade spectra with and without the outlier mode, and the library
     sum (every state of every molecule, one 10 eV deposit each, QC off and on) at 2-3 um;
   - B-fig2: C84H24 (6512)+ and C94H26 (563)+, and the library sum at 5.5-6 um.

The library sums are a census, not a population model: every state weighs one, so they show where the dropped
states' bands stood out, not their weight in an environment.

    python diagnostics/pahchem/check_pahdb_qc.py [--outdir DIR] [--no-sum]
"""
import argparse
from pathlib import Path

import numpy as np

from pycalima import _paths
from pycalima.pahchem import ames_suite, dos, emission, energy_me, population

E_START_EV, DE_CM = 10.0, 100.0
GRID = np.arange(400.0, 4600.0, 1.0)


def _records():
    return ames_suite.xml_index(ames_suite.xml_path("pahdb-theoretical-v4-00"),
                                _paths.get_model_data_dir() / "pahchem_pahdb_index")


def dropped(records, include_superh):
    """{uid: reason} of the records library_v400 would group and the QC fails."""
    lib = population.library_v400(records, include_superh=include_superh, qc="off")
    by_uid = {r["uid"]: r for r in records}
    out = {}
    for m in lib:
        for z, u in m.uids.items():
            why = population.qc_reason(by_uid[u])
            if why:
                out[u] = (m.name, z, why)
    # a failed record removes its molecule, so a group's records past the ladder of the QC-off library are not seen:
    # check every record of every grouped graph too
    return out


def cascade_power(freqs, a_ein, e_ev=E_START_EV):
    """IR power per mode [cm^-1 per deposit] of one deposit e_ev, cascading down without sinks; and k_IR(5 eV)."""
    cm = energy_me.CascadeModel(freqs, a_ein, (e_ev + 0.5) * dos.CM_PER_EV, DE_CM)
    start = np.zeros(cm.n)
    x = e_ev * dos.CM_PER_EV / cm.de_cm
    i = int(np.floor(x))
    start[i], start[i + 1] = 1.0 - (x - i), x - i
    p = np.asarray(freqs) * emission.emission_by_energy(cm, start).sum(axis=1)
    j5 = int(round(5.0 * dos.CM_PER_EV / cm.de_cm))
    return p, float(cm.k_ir[j5])


def state_report(name, sp):
    f, a = np.asarray(sp.freqs_cm), np.asarray(sp.einstein_a)
    intensity = a / (1.2512e-7 * f**2)
    k = int(np.argmax(f)) if f.max() >= population.QC_MAX_FREQ_CM else int(np.argmax(intensity))
    p, k5 = cascade_power(f, a)
    a0 = a.copy()
    a0[k] = 0.0
    p0, k50 = cascade_power(f, a0)
    print(f"  {name:22s} mode {f[k]:7.1f} cm^-1, {intensity[k]:9.0f} km/mol, A {a[k]:.2e} s^-1: carries "
          f"{p[k] / p.sum():.2f} of the 10 eV cascade's energy; k_IR(5 eV) {k5:.3g} against {k50:.3g} s^-1 without it")
    return f, p, p0


def library_sum(records, qc):
    """Sum over every library state of its 10 eV cascade spectrum [cm^-1 per cm^-1], and the number of states."""
    lib = population.library_v400(records, qc=qc)
    s = np.zeros(GRID.size)
    n = 0
    for m in lib:
        for sp in m.species.values():
            p, _ = cascade_power(sp.freqs_cm, sp.einstein_a)
            s += emission.spectrum(sp.freqs_cm, p, GRID)
            n += 1
    return s, n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outdir", type=Path, default=_paths.get_plots_dir() / "pahchem")
    ap.add_argument("--no-sum", action="store_true", help="skip the library sums (a few minutes)")
    args = ap.parse_args()
    records = _records()
    seen = {}
    for sup in (False, True):
        d = dropped(records, sup)
        print(f"include_superh={sup}: {len(d)} records fail the QC")
        seen |= d
    print("\nV400_QC_DROPPED = {")
    for u, (name, z, why) in sorted(seen.items()):
        tag = {-1: "-", 1: "+", 2: "++", 3: "+++"}.get(z, "")
        print(f'    {u}: "{name}{tag}: {why}",')
    print("}")
    same = set(seen) == set(population.V400_QC_DROPPED)
    print(f"\nmatches population.V400_QC_DROPPED: {same}")

    print("\nEach dropped state's outlier mode in a 10 eV cascade:")
    by = {m.name: m for m in population.library_v400(records, include_superh=True, qc="off")}
    spectra = {}
    for u, (name, z, _) in sorted(seen.items()):
        spectra[(name, z)] = state_report(f"{name} Z={z:+d}", by[name].species[z])

    sums = None
    if not args.no_sum:
        sums = {qc: library_sum(records, qc) for qc in ("off", "drop")}
        for qc, (s, n) in sums.items():
            print(f"library sum, qc={qc}: {n} states")
        for lo, hi in ((2.0, 3.0), (2.25, 2.54), (5.5, 6.0), (3.2, 3.6), (6.0, 6.6), (11.0, 11.8)):
            m = (GRID >= 1e4 / hi) & (GRID <= 1e4 / lo)
            print(f"  {lo}-{hi} um: qc on / off = {sums['drop'][0][m].sum() / sums['off'][0][m].sum():.4f}")
    figures(spectra, sums, args.outdir)


def figures(spectra, sums, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pycalima.plotting_style import use_calima_style

    use_calima_style()

    def ticks(ax):
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", bottom=True, left=True, top=True, right=True)
        ax.tick_params(which="major", length=5)
        ax.tick_params(which="minor", length=2.6)

    outdir.mkdir(parents=True, exist_ok=True)
    panels = {"B-fig1_qc_c98h28_565.png": ([("C98H28 (565)", 1), ("C98H28 (565)", 2)], (2.0, 3.0)),
              "B-fig2_qc_giant_modes.png": ([("C84H24 (6512)", 1), ("C94H26 (563)", 1)], (5.5, 6.0))}
    um = 1e4 / GRID
    for fname, (states, (lo, hi)) in panels.items():
        n = len(states) + (sums is not None)
        fig, axes = plt.subplots(n, 1, figsize=(6.4, 2.4 * n))
        for ax, key in zip(axes, states):
            f, p, p0 = spectra[key]
            for pw, lab, c in ((p, "PAHdb modes", "C3"), (p0, "outlier mode removed", "k")):
                ax.plot(um, emission.spectrum(f, pw, GRID) / pw.sum(), color=c, lw=0.9, label=lab)
            ax.set_xscale("log")
            ax.set_xlim(2.0, 20.0)
            ax.set_ylabel(r"$P_\nu / P$ [cm]", fontsize=12)
            tag = {1: "+", 2: "{++}"}[key[1]]
            ax.text(0.98, 0.85, f"{key[0]}$^{tag}$, 10 eV cascade", transform=ax.transAxes, ha="right", fontsize=10)
            ax.legend(frameon=False, fontsize=8, loc="center right")
            ticks(ax)
        if sums is not None:
            ax = axes[-1]
            m = (um >= lo) & (um <= hi)
            for qc, lab, c in (("off", "QC off", "C3"), ("drop", "QC on", "k")):
                s, nst = sums[qc]
                ax.plot(um[m], s[m], color=c, lw=0.9, label=f"{lab} ({nst} states)")
            ax.set_xlim(lo, hi)
            ax.set_ylabel(r"library sum [cm]", fontsize=12)
            ax.legend(frameon=False, fontsize=8)
            ticks(ax)
        axes[-1].set_xlabel(r"$\lambda$ [$\mu$m]", fontsize=13)
        fig.tight_layout()
        fig.savefig(outdir / fname, dpi=200)
        plt.close(fig)
        print("saved", outdir / fname)


if __name__ == "__main__":
    main()
