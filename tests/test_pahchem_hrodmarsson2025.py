"""photo.PARTITION_NODES follow from the Hrodmarsson+25 photoelectron matrices.

Skip without ``calima-fetch-data fetch hrodmarsson2025-pes``.
"""
import numpy as np
import pytest
from _gates import record_gate

from pycalima.pahchem import hrodmarsson2025 as H
from pycalima.pahchem import photo


def _fetched(read):
    from pycalima._datasets import DatasetUnavailable

    try:
        return read()
    except DatasetUnavailable:
        pytest.skip("Hrodmarsson+25 data not fetched (calima-fetch-data fetch hrodmarsson2025-pes)")


def _shares():
    return _fetched(lambda: {n: H.mean_share(n) for n in H.IE if n not in H.DEPLETED})


def test_partition_nodes_are_the_measured_mean_shares():
    shares = _shares()
    for hv, node in photo.PARTITION_NODES[1:]:          # 13.6 eV is the join with the share below it
        med = np.median([np.median(s[np.abs(e - hv) <= 0.25]) for e, s in shares.values()])
        assert med == pytest.approx(node, abs=0.02), hv


#: photon energy [eV] -> the shape tolerance of the total ion yield (relative), on the mean of the eight molecules. The
#: paper states no uncertainty. The single molecules spread about their mean (this test's reduction: +-0.25 eV mean,
#: normalised at 17 eV) 0.76-1.26 at 9 eV, 0.80-1.16 at 10, 0.82-1.19 at 11, 0.83-1.36 at 12 (fluoranthene), 0.87-1.09
#: at 13.6 and 0.89-1.12 at 15 eV, so +-15 % at 11-12 eV is tighter than one molecule's spread; on the mean of eight it
#: is 3-5 standard errors (2.9-5.6 % of the mean at 11-15 eV, 4.9-6.8 % at 9-10 eV, where the ~0.1 eV step of their IEs
#: also moves the threshold). The 15 eV miss is 0.165 against 0.15: a small change of the default sigma_uv shape (an
#: octopus-library rebuild) can flip it to XPASS, which is then a real change of the model to read, not noise.
TIY_SHAPE_TOL = {9.0: 0.25, 10.0: 0.25, 11.0: 0.15, 12.0: 0.15, 13.6: 0.15, 15.0: 0.15}
TIY_SHAPE_MISS = (9.0, 10.0, 11.0, 12.0, 13.6, 15.0)


def _default_ionisation_sigma(nc, ie, energy_ev):
    """pahchem's default for a neutral: sigma_uv (``Params().uv_cross_section``) x the Jochims+96 yield from the IE."""
    from pycalima.pahchem.population import Params

    p = Params()
    assert (p.yield_model, p.sigma_scale) == ("jochims", 1.0)
    return photo.sigma_uv(nc, 0, energy_ev, p.uv_cross_section) * photo.yield_jochims1996(energy_ev, ie)


def _tiy_at(name, energy_ev, half_width=0.25):
    m = H.molecule(name)
    return np.array([np.mean(m["tiy"][np.abs(m["hv"] - e) <= half_width]) for e in np.atleast_1d(energy_ev)])


def _tiy_shapes():
    names = [n for n in H.IE if n not in H.DEPLETED]
    E = np.array(sorted(TIY_SHAPE_TOL))
    data = _fetched(lambda: np.array([_tiy_at(n, E) / _tiy_at(n, 17.0) for n in names]))
    model = np.array([_default_ionisation_sigma(H.IE[n][1], H.IE[n][0], E)
                      / _default_ionisation_sigma(H.IE[n][1], H.IE[n][0], np.array([17.0])) for n in names])
    return E, data, model


@pytest.mark.parametrize("hv", [pytest.param(e, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "the default sigma_uv x Jochims+96 rises more steeply than the measured total ion yield: 0.43-0.84 of it at "
    "9-15 eV, normalised at 17 eV (clean-up topic 10, UNRESOLVED U67)"))) if e in TIY_SHAPE_MISS else e
    for e in sorted(TIY_SHAPE_TOL)])
def test_default_ionisation_has_the_measured_energy_shape(hv):
    """The energy shape of pahchem's default ionisation cross section of a neutral C13-C20 PAH (sigma_uv x Y_ion) against
    the Hrodmarsson+25 total ion yields (Zenodo deposit), both normalised at 17 eV, averaged over the eight molecules
    (Phenanthrene depleted). The yields are proportional to the ionisation cross section (their Sect. 3.3) and carry no
    absolute scale, so only the shape is tested; tolerance ``TIY_SHAPE_TOL``."""
    E, data, model = _tiy_shapes()
    i = int(np.flatnonzero(E == hv)[0])
    d, m = data[:, i].mean(), model[:, i].mean()
    record_gate(f"hrodmarsson2025_tiy_shape_{hv:g}eV", {"model": m, "data": d, "data_range": [data[:, i].min(), data[:, i].max()]},
                kind="default", paper="Hrodmarsson+25", target="total ion yield at hv / at 17 eV, mean of 8 C13-C20 neutrals",
                quantity="sigma_ion(hv) / sigma_ion(17 eV)", tolerance=f"rel {TIY_SHAPE_TOL[hv]}",
                paper_uncertainty="none stated; molecule-to-molecule spread", topic="10 B4")
    assert m == pytest.approx(d, rel=TIY_SHAPE_TOL[hv])


def test_default_ionisation_at_17ev_is_near_the_papers_22_mb_per_carbon():
    """The absolute scale, against the 22 Mb per C on the 17 eV peak that the paper imposes (Fig. 4 caption, Sect. 4,
    after Malloci+11's TD-DFT; DL07 give 33 Mb/C). A consistency check against the paper's chosen scale, a model value,
    not a measurement, hence +-50 %. Needs no deposit (it runs on CI)."""
    per_c = [_default_ionisation_sigma(nc, ie, np.array([17.0]))[0] / nc / 1e-18
             for n, (ie, nc) in H.IE.items() if n not in H.DEPLETED]
    record_gate("hrodmarsson2025_sigma_ion_17eV", {"model_mb_per_c": [min(per_c), max(per_c)], "paper": 22.0},
                kind="model", paper="Hrodmarsson+25", target="22 Mb/C at 17 eV (their normalisation, after Malloci+11)",
                quantity="sigma_ion(17 eV) / N_C [Mb]", tolerance="rel 0.5", paper_uncertainty="a choice (22 vs DL07 33)",
                topic="10 B4")
    assert all(c == pytest.approx(22.0, rel=0.5) for c in per_c)


def test_ionisation_energies_are_the_papers_table_2():
    """The molecules and IEs of ``IE`` are Table 1 / Table 2 ("IEad", first-band maxima) of Hrodmarsson+25."""
    assert H.IE == {"Fluorene": (7.91, 13), "Phenanthrene": (7.90, 14), "3-Methylphenanthrene": (7.80, 15),
                    "4-Methylphenanthrene": (7.72, 15), "Fluoranthene": (7.90, 16), "Benzophenanthrene": (7.60, 18),
                    "Triphenylene": (7.85, 18), "Corannulene": (7.90, 20), "Perylene": (7.00, 20)}


def test_partition_excess_is_the_reduction_by_excess():
    """photo.PARTITION_EXCESS (the opt-in partition "hrodmarsson25") reproduces ``share_by_excess`` to 1e-3."""
    x, s = _fetched(H.share_by_excess)
    table = np.array(photo.PARTITION_EXCESS)
    assert np.array_equal(table[:, 0], x)
    assert np.allclose(table[:, 1], s, rtol=0, atol=1e-3)
