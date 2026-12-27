"""Cache keys of pahchem's stored tables: the version of each product, the float hashing every disk key goes
through (``_feed``), and ``physics_salt``, the versions of the shared machinery and the digests of the data files that
every ``population._*_key`` takes (clean-up topic 9, B1; until then each key salted its own version by hand, and the
bare, super-H and response keys none of the machinery they share with the bases, nor any data file).

The key functions themselves stay in ``population`` (they read its grids); ``population`` re-exports everything here.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import numpy as np

#: bump when ``escape_table`` or the electron collisions of ``impact`` change, so stored tables are rebuilt (2,
#: 2026-11-30: the portable keys of ``_feed``; the tables are unchanged; 3, clean-up topic 7 G-1: a close ionisation
#: keeps the distant hole)
ESCAPE_VERSION = 3

#: bump when ``cr_passages`` changes, so stored passages are rebuilt (4: an anion's collisions leave its photodetachment
#: hole, pahchem audit m7; 5, 2026-11-30: the portable keys of ``_feed``, the passages unchanged; 6, clean-up topic 7
#: C1-C2: Params.photoelectron_partition and the module constants read, ``_collision_constants``, in the key; 7, G-1:
#: a close ionisation keeps the distant hole; 8, M2: the nuclei at 0.51 of the protons' ionisation; 9, H2: the products
#: destroyed by Params.passage_multifragmentation go to beyond; 10, D3 fix: the beyond passages' carbon; 11, review 7-H:
#: the gas's books of the beyond passages and D3's Cp_atoms clause, PassageNodes; 12, topic 7-R phase 2: the "hybrid"
#: routing and Params.passage_charge_separation, in ``_routing_key``; 13, review P2 R1: a fold counts as destroyed; 14,
#: U50: the hybrid's "H first" smoothed multifragmentation switch; 15, U51: the charge-separation barrier takes Holm+11's
#: barrier law as a floor)
CR_VERSION = 15

#: bump when ``hot_passages``, ``hot_ion_passages`` or the collisions of ``impact`` they take change, so stored passages
#: are rebuilt (2, 2026-11-30: the portable keys of ``_feed``; the passages are unchanged; 3, clean-up topic 7 C1-C2:
#: Params.photoelectron_partition and the module constants read in the key, ``_collision_constants``, ``_ion_constants``;
#: 4, G-1: a close ionisation keeps the distant hole; 5, I1: DS87 focusing; 6, H2: Params.passage_multifragmentation; 7, the
#: beyond passages' carbon; 8, the ions' deposits in [CR_E_MAX_EV, + de) keep their top-node share, review finding 4; 9,
#: review 7-H: the gas's books of the beyond passages and D3's Cp_atoms clause, PassageNodes; 10, topic 7-R phase 2: the
#: "hybrid" routing, ``_routing_key``; 11, review P2 R1: a fold counts as destroyed; 12, U50: the hybrid's "H first"
#: smoothed multifragmentation switch; 13, U51: the charge-separation barrier takes Holm+11's barrier law as a floor)
HOT_VERSION = 13

#: bump when build_state_basis changes, so stored bases are rebuilt (with the grids, part of every key).
#: The result caches of the diagnostics key on it too: 6 is the photon grid from 1 eV; 7 the Kurucz fields
#: normalised over the whole 6-13.6 eV band (``fields.RadiationField.g0``, +0.15 %); 8 the emission of the
#: dehydrogenated states N_H0-1 ... N_H0-3; 9 (2026-11-02) the loss ceiling of 45 eV at every size (tilted counts,
#: ``dos.count_tilt``), each state's deposit grid and ceilings up to its hardest non-ionising deposit, and yields
#: unity only above the threshold; 10 (2026-11-04) the loss channels of ``loss_extras`` (C2H2 loss, proton emission);
#: 11 (2026-11-29) band-cut fields counted once at their edges (``fields.RadiationField.flux_on``) and Kurucz fields to
#: their e_max cut; 12 (2026-11-30) the portable keys of ``_feed``, which changed every key (the bases are unchanged);
#: 13 (2026-12-13) recurrent-fluorescence levels in every cascade (``rf_levels``) and ``StateBasis.rf_power`` (no
#: change without levels, and the default has none); 14 (2026-12-13, clean-up topic 2 E2) the photon grid from 0.5 eV
#: (E_PH_MIN_EV; E_PH feeds the basis, bare and super-H keys too, so all of them change; fields that start at or above
#: 1 eV keep their rates); 15 (clean-up topic 8, B1) E_DEP's node 1e-6 eV below E_PH_MIN_EV (fields from 0.5 eV:
#: coronene- absorbed x0.60; fields from >= 1 eV unchanged); 16 (clean-up topic 8, E1) under loss_products "sequential" the
#: bases book their single-event sinks (H, H2, C2H2, H+) and the products' re-emission (sink_bound, sink_dropped,
#: product_emitted); "cold" bases are unchanged; 17 (topic 8 review M1) they also store each member's whole single-event
#: sink (``StateBasis.sink_total``); 18 (clean-up topic 9, C1) ``StateBasis.k_h`` is no longer stored (nor its 13-node
#: solve built: only the top node's, for the ceiling's convergence); every other field bitwise; 19 (topic 9 review R3) the
#: EUV bases' sinks back on LOSS_DE_CM (F2 had given those with ceilings above 45 eV RESPONSE_DE_CM).
BASIS_VERSION = 19

#: bump when emission_temperature_shares changes, so stored shares are rebuilt (keyed with the basis key, the classes,
#: the temperature edges and ``bin_temperatures``' defaults: ``Population._shares_file``). 2: clean-up topic 8 (B1, B6)
TSHARES_VERSION = 2

#: bump when the line spectra change (``population._line_spectrum_of``, ``band_conventions``' line shapes beyond its
#: module constants, which the key holds), so stored spectra rows are rebuilt (cache_dir/spectra,
#: ``Population._spectra_file``; clean-up topic 9, D1)
SPECTRA_VERSION = 1

#: bump when the summed fields (``_unit_field`` "sum") change, so that their stored bases, shares and bare and super-H
#: tables are rebuilt and no other shape's (``_shape_salt``; ``cr_uv.FIELD_VERSION`` does the same for "cr_uv"). 2
#: (2026-11-29): each part counts its own edges (``fields.RadiationField.parts``); from PR #41 two abutting parts held
#: the mean of the two sides at their shared node, -2.8 ... +1.6 % of a pair of groups' photons at 15.2 eV
SUM_FIELD_VERSION = 2

#: bump when the old-star light (``fields.old_stars_flux``) changes, so that the bases and tables of the Draine shapes
#: that carry it, ("draine", r[, e_min]) with r > 0, are rebuilt and no other shape's (``_shape_salt``). 1 (clean-up
#: topic 2, 2026-12-13): MMP83's own dilution factors (``fields.MMP83_OLD_STARS``, W(4000 K) 1.00e-13, was 1.65e-13)
OLD_STARS_VERSION = 1

#: bump when ``bare_loss_table`` changes, so stored tables are rebuilt. 2 (2026-11-29): band-cut fields counted once at
#: their edges (``fields.RadiationField.flux_on``), as the bases (BASIS_VERSION 11); 3 (2026-11-30): the portable keys of
#: ``_feed`` (the tables are unchanged)
BARE_VERSION = 3

#: salts the bare tables' and yields' keys when ``Params.bare_rf`` is on (only then: the default keys are unchanged)
BARE_RF_VERSION = 1

#: bump when ``deep_c2h2_table`` changes, so stored tables are rebuilt (own cache, ``cache_dir``/deep_c2h2; the bases'
#: BASIS_VERSION is not involved)
DEEP_C2H2_VERSION = 1

#: bump when ``superh_loss_table`` or its stored format changes, so stored tables are rebuilt. 2: the {"H", "C2H2"}
#: outcome tables (stored as h, c) replaced the one-H k; older code sharing a cache_dir keeps reading its own v1 files.
#: 3 (2026-11-29): band-cut fields counted once at their edges (``fields.RadiationField.flux_on``), as the bases; 4
#: (2026-11-30): the portable keys of ``_feed`` (the tables are unchanged); 5 (2026-12-13): the RF levels of the state in
#: its cascades (``rf_levels``; unchanged without them)
SUPERH_VERSION = 5

#: bump when ``deep_state_emission`` changes, so that its stored cascades are rebuilt (keyed with the basis key)
DEEP_EMIT_VERSION = 1

#: bump when ``build_seq_tables`` or ``SeqCascade`` change, so stored sequential tables are rebuilt (cache_dir/seq). 2
#: (clean-up topic 8, B3/E1): ``SeqTables.sink_power`` holds the C2H2 loss and proton emission too; 3 (topic 8 review,
#: suite failure 1): their part stored apart, ``SeqTables.sink_extras``
SEQ_VERSION = 3

#: bump when deposit_response changes, so stored responses are rebuilt (4: the channels of ``loss_extras``; 6,
#: 2026-11-30: the portable keys of ``_feed``; the shifted states' "ion" sets also hold the deposits of their exact
#: shifted yield, ``_shifted_yield``; 7, 2026-12-13: the RF levels of the state in its cascades, ``rf_levels``,
#: unchanged without them; 8, clean-up topic 8 B2/B7: the single-event loss channels as sinks of the emission cascade and
#: the ``DepositResponse.budget``); 9, clean-up topic 9 review R3: only the "heat" sets take RESPONSE_DE_CM (the
#: z >= +1 captures had taken it since F2)
RESPONSE_VERSION = 9


#: the resolution of the floats the cache keys hash (``_feed``): each to 2^-KEY_BITS of itself (~2e-10, ~10 significant
#: digits), and an array's to 2^-KEY_FLOOR_BITS of its largest magnitude (~1e-12), so that the near-zero values a
#: difference leaves (an anion's internal energy E - EA - <E_k> ~ 1e-9 eV, known to the ulps of E) do not decide it. Far
#: below any change of a grid or an input that matters, far above the last bits libm leaves different between machines
KEY_BITS, KEY_FLOOR_BITS = 32, 40


def _key_floats(v):
    """``v`` (floats) rounded to KEY_BITS bits of each value and KEY_FLOOR_BITS of the largest, as little-endian float64:
    exact on every IEEE machine (frexp, rint and ldexp by powers of two do not round); subnormals and -0.0 as 0.0."""
    x = np.asarray(v, dtype=float)
    x = np.where(np.abs(x) < np.finfo(float).tiny, 0.0, x)
    top = int(np.frexp(np.max(np.abs(x), initial=0.0))[1])
    step = np.maximum(np.frexp(x)[1] - KEY_BITS, top - KEY_FLOOR_BITS)
    return np.ascontiguousarray(np.ldexp(np.rint(np.ldexp(x, -step)), step) + 0.0, dtype="<f8")


def _feed(h, v):
    """Feed ``v`` to the hash ``h`` of a cache key, the same on every machine: floats (Python's, NumPy's, in arrays and
    in tuples) rounded by ``_key_floats``; other arrays by their values and shape; tuples and lists element by element;
    the rest by repr (NumPy scalars as Python's). Every disk key of pahchem goes through it.

    Until 2026-11-30 arrays went in by their bytes and floats by repr, to the last bit, and the grids that np.geomspace
    builds differ there between machines (5 of E_PH's 675 nodes and 65 of ``impact.w_grid``'s 1200 by 1 ulp between the
    laptop and megatron), so a cache built on one machine was never found on the other."""
    if isinstance(v, (float, np.floating)) or (isinstance(v, np.ndarray) and v.dtype.kind == "f"):
        h.update(b"f" + repr(np.shape(v)).encode() + _key_floats(v).tobytes())
    elif isinstance(v, np.ndarray) and v.dtype.kind in "biu":
        h.update(b"a" + repr(v.shape).encode() + np.ascontiguousarray(v, dtype="<i8").tobytes())
    elif isinstance(v, (tuple, list)):
        h.update(b"(")
        for u in v:
            _feed(h, u)
            h.update(b",")
        h.update(b")")
    else:
        h.update(repr(v.item() if isinstance(v, np.generic) else v).encode())


@functools.lru_cache(maxsize=None)
def _file_digest(name):
    """sha1 of the bundled data file ``pahchem/<name>``'s bytes (a table read into a cache key by its content)."""
    from pycalima import _paths

    with open(_paths.get_external_data_path("pahchem", name), "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


#: bump when the machinery every table runs on changes (``population._loss_grid`` / ``_loss_model``,
#: ``energy_me.CascadeModel``, ``dos.count_tilt``, ``rates.rrkm``): every stored product is rebuilt (``physics_salt``)
LOSS_MACHINERY_VERSION = 1

#: the bundled data files the tables read, by their content (``physics_salt``): the Kurucz atlas, the Octopus UV anchor,
#: its recurrent-fluorescence levels and the pyrene K edge
DATA_FILES = (("kp00_*",), ("pahchem", "pah_uv_library.npz"), ("pahchem", "pah_uv_rf_levels.npz"),
              ("pahchem", "gordon03_pyrene_kedge.dat"))


@functools.lru_cache(maxsize=None)
def _digest_files(paths):
    h = hashlib.sha1()
    for f in paths:
        h.update(Path(f).name.encode())
        h.update(Path(f).read_bytes())
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def data_digest():
    """sha1 of the bytes of ``DATA_FILES``, once per process. The Malloci+07 spectra are not in it (clean-up topic 9,
    review R2: their presence changed every key, so runs with and without $CALIMA_DATASETS had disjoint caches): only
    the products whose cross section reads them salt on them (``malloci_digest``, ``physics_salt(uv)``)."""
    from pycalima import _paths

    files = []
    for parts in DATA_FILES:
        if "*" in parts[-1]:
            root = Path(_paths.get_external_data_path("pahchem")).parent
            files += sorted(str(f) for f in root.glob(parts[-1]))
        else:
            files.append(str(_paths.get_external_data_path(*parts)))
    return _digest_files(tuple(files))


@functools.lru_cache(maxsize=1)
def malloci_digest():
    """sha1 of the Malloci+07 spectra (the dataset ``malloci2007-spectra``; "absent" where it is not fetched, never
    fetched here), once per process."""
    from pycalima._datasets import get_dataset

    root = get_dataset("malloci2007-spectra").locate()
    return ("absent" if root is None
            else _digest_files(tuple(sorted(str(f) for f in Path(root).rglob("*") if f.is_file()))))


def physics_salt(uv=None):
    """bytes every ``population._*_key`` hashes: the versions of the machinery the products share (BASIS, RESPONSE,
    SEQ, LOSS_MACHINERY), ``data_digest``, the calibrated threshold shifts and the ladder step fits the thresholds
    extend on (``population.CALIBRATED_SHIFTS``, ``CALIBRATED_SHIFTS_V1``, ``LADDER_STEP_FIT``, ``LADDER_STEP_FIT_V1``),
    and the old-star light (``fields.MMP83_OLD_STARS``, ``MMP83_BREAK_EV``). Read at each call, so that a change of
    any of them (or a monkeypatch) changes every key. ``uv``: the key's UV cross-section model (``photo.uv_model_key``);
    one that reads the Malloci+07 spectra ("malloci_*") adds their digest (``malloci_digest``), no other does (review
    R2). The salt is one for every product family (review R7): a BASIS/RESPONSE/SEQ bump rebuilds the hot, CR and escape
    tables too and makes every stamped table warn, accepted as the price of one rule."""
    from pycalima.pahchem import fields
    from pycalima.pahchem import population as pop

    h = hashlib.sha1()
    for v in (BASIS_VERSION, RESPONSE_VERSION, SEQ_VERSION, LOSS_MACHINERY_VERSION, data_digest(),
              sorted(pop.CALIBRATED_SHIFTS.items()), sorted(pop.CALIBRATED_SHIFTS_V1.items()), pop.LADDER_STEP_FIT,
              pop.LADDER_STEP_FIT_V1, fields.MMP83_OLD_STARS, fields.MMP83_BREAK_EV):
        _feed(h, v)
    if uv is not None and str(uv).startswith("malloci"):
        _feed(h, malloci_digest())
    return b"salt" + h.hexdigest()[:16].encode()


def code_version():
    """The git commit of the source tree (12 digits; "+dirty" never added), else the installed pycalima version."""
    import subprocess

    import pycalima

    try:
        return subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=Path(pycalima.__file__).parent,
                              capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return pycalima.__version__


def params_hash(params):
    """sha1 (16 hex digits) of every field of ``params`` (its repr): a changed default changes it."""
    return hashlib.sha1(repr(params).encode()).hexdigest()[:16]


def table_stamp(params):
    """"stamp=physics:<salt>,params:<hash>,code:<commit>": what a written table (``group_tables``, the RAMSES
    ``export_pah_tables``) was built with (clean-up topic 9, B2, C14). ``stale_stamp`` reads it back."""
    return (f"stamp=physics:{physics_salt(getattr(params, 'uv_cross_section', None)).decode()[4:]},params:{params_hash(params)},code:{code_version()}")


def stale_stamp(text, params=None):
    """Messages for a ``table_stamp`` in ``text`` that differs from the current code: its physics salt, and its
    Params hash against ``params`` when given. Empty when they agree or the text carries no stamp (older tables)."""
    import re

    m = re.search(r"stamp=physics:([0-9a-f]+),params:([0-9a-f]+),code:(\S+)", text)
    if not m:
        return []
    out = []
    now = physics_salt(getattr(params, "uv_cross_section", None)).decode()[4:]
    if m.group(1) != now:
        out.append(f"its physics salt {m.group(1)} (code {m.group(3)}) differs from the current {now}")
    if params is not None and m.group(2) != params_hash(params):
        out.append(f"its Params hash {m.group(2)} differs from that of the given Params, {params_hash(params)}")
    return out
