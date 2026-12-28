"""Method cards against the reproduction modules (clean-up topic 10 A3).

The reproductions hard-code their papers' inputs and the cards transcribe them again, so the two copies can drift
apart. Two checks:
- every numeric value of a card appears as a literal in its module's source (or in its test or check script, for a
  test-side condition), unless the entry says ``used = false`` or is checked by name below;
- the inputs that are computed rather than written out (derived values, pinned constants) are checked by name.
"""

import re
from pathlib import Path

import pytest

from pycalima.pahchem import cards

ROOT = Path(__file__).resolve().parents[1]
PAHCHEM = ROOT / "src" / "pycalima" / "pahchem"

#: card -> the modules that implement it
MODULES = {
    "andrews16": ["andrews16"],
    "murga2020": ["murga2020", "shiva"],
    "murga2022": ["murga2022", "shiva", "murga_charge"],
    "rigopoulou2021": ["rigopoulou2021"],
    "maragkoudakis2020": ["maragkoudakis2020"],
    "maragkoudakis2026": ["maragkoudakis2026"],
    "demyk2026": ["demyk2026"],
    "borja2026": ["borja2026"],
}
#: cards not in MODULES, and why: montillaud13, micelotta2011 and allain96 load their cards in the module (the card is the
#: code's input). lepage01 is out: its module does not read the card, and the card also transcribes the papers' context
#: and targets (LP03 Table 1, Fig. 4, LP09 Table 2, the O/N abundances, the C+ insertion and O addition rates) that no
#: code reads, 39 values at topic 10 (review R8); each needs ``used = false`` or a gate first, a card pass of its own.

#: entries not written out as literals, checked by name in test_derived_inputs_match_their_card
BY_NAME = {
    ("andrews16", "hydrogen.eley_rideal_abstraction.value"),
    ("murga2022", "dissociation.c2h2_loss_at_2XH0.value"),
    ("maragkoudakis2020", "emission.isrf_range_eV.value"),
}


def _numbers(x, path="", used=True):
    if isinstance(x, dict):
        used = used and x.get("used", True)
        for k, v in x.items():
            yield from _numbers(v, f"{path}.{k}" if path else k, used)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _numbers(v, f"{path}[{i}]", used)
    elif isinstance(x, (int, float)) and not isinstance(x, bool) and used:
        yield path, float(x)


def _literals(text):
    out = set()
    for m in re.finditer(r"(?<![\w.])[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", text):
        out.add(round(abs(float(m.group())), 12))
    return out


def _sources(card):
    paths = [PAHCHEM / f"{m}.py" for m in MODULES[card]]
    paths += [ROOT / "tests" / f"test_pahchem_{card}.py", ROOT / "diagnostics" / "pahchem" / f"check_{card}.py"]
    return "".join(p.read_text() for p in paths if p.exists())


@pytest.mark.parametrize("card", sorted(MODULES))
def test_card_values_appear_in_their_module(card):
    lit = _literals(_sources(card))
    missing = []
    for path, v in _numbers(cards.load_card(card)):
        base = re.sub(r"\[\d+\]$", "", path)
        if path.endswith((".grade", ".year")) or v in (0.0, 1.0) or (card, base) in BY_NAME:
            continue
        if round(abs(v), 12) not in lit:
            missing.append(f"{path} = {v:g}")
    assert not missing, f"{card}: card values not in the code (mark them used = false if context only): {missing}"


def test_derived_inputs_match_their_card():
    from pycalima.pahchem import chemistry, fields, maragkoudakis2020, murga2022

    a16 = cards.load_card("andrews16")["hydrogen"]["eley_rideal_abstraction"]["value"]
    # andrews16 builds it from Mennella's sigma = 0.06 A^2 (their eq. 10); the card prints the rounded rate
    assert chemistry.cross_section_rate(100.0, 0.06) == pytest.approx(a16, rel=0.01)

    e2 = cards.load_card("murga2022")["dissociation"]["c2h2_loss_at_2XH0"]["value"]          # anion, neutral, cation
    assert [a * 2.0 + b for a, b in (murga2022.SUPERH_C2H2[z] for z in (-1, 0, 1))] == pytest.approx(e2, abs=1e-12)

    lo, hi = cards.load_card("maragkoudakis2020")["emission"]["isrf_range_eV"]["value"]
    assert (maragkoudakis2020.ISRF_E_MIN_EV, fields.LYMAN_EV) == (lo, hi)


@pytest.mark.parametrize("card, module", [("montillaud13", "montillaud13"), ("lepage01", "lepage01"),
                                          ("murga2020", "shiva"), ("murga2022", "shiva"),
                                          ("maragkoudakis2020", "maragkoudakis2020")])
def test_pinned_old_stars_match_their_card(card, module):
    """Each reproduction that runs the Mathis ISRF pins its old stars (topic 10 A2), and its card records them."""
    import importlib

    entry = cards.load_card(card)
    entry = next(v["old_stars"] for v in entry.values() if isinstance(v, dict) and "old_stars" in v)
    mod = importlib.import_module(f"pycalima.pahchem.{module}")
    assert [list(p) for p in mod.OLD_STARS] == entry["value"]
    assert entry["pinned_in"] == f"{module}.OLD_STARS"
