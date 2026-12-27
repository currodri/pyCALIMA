#!/usr/bin/env python3
"""The benchmark table, generated from a suite's gate log (clean-up topic 10 E1; it replaced briefing_benchmarks.csv).

Run the suite with the gates recording, then build the table:

    CALIMA_GATE_LOG=gates.jsonl pytest --junitxml=junit.xml ...
    python diagnostics/pahchem/build_gate_table.py gates.jsonl --junit junit.xml --sha $(git rev-parse --short HEAD)

writes ``gates_<sha>.csv`` with one row per recorded gate: id, topic, paper, target, quantity, tolerance,
paper_uncertainty, test, kind, measured, measured_at, status. ``status`` comes from the junit XML (pass, fail,
xfail, skip); without it the column is empty. The source of truth is the tests (``tests/_gates.py``).

A bucketed suite (one gate log and one junit per bucket) passes them all at once:

    python diagnostics/pahchem/build_gate_table.py gates_*.jsonl --junit junit_*.xml --sha <sha>

The logs are appended to, so a rerun repeats records: the last record per (id, test) is kept.
"""
import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

COLUMNS = ["id", "topic", "paper", "target", "quantity", "tolerance", "paper_uncertainty", "test", "kind",
           "measured", "measured_at", "status"]


def junit_status(path):
    """{node id: status} from a pytest junit XML."""
    out = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        mod = case.get("classname", "").replace(".", "/")
        node = f"{mod}.py::{case.get('name')}"
        status = "pass"
        for child in case:
            if child.tag in ("failure", "error"):
                status = "fail"
            elif child.tag == "skipped":
                status = "xfail" if child.get("type") == "pytest.xfail" else "skip"
        out[node] = status
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", type=Path, nargs="+")
    ap.add_argument("--junit", type=Path, nargs="*", default=[])
    ap.add_argument("--sha", required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    a = ap.parse_args()
    status = {}
    for path in a.junit:
        status.update(junit_status(path))
    last = {}
    for log in a.log:
        for line in log.read_text().splitlines():
            r = json.loads(line)
            last[(r["id"], r.get("test", ""))] = r              # a rerun's record replaces the earlier one
    rows = [{**{k: r.get(k) for k in COLUMNS if k in r}, "measured": json.dumps(r["value"]),
             "measured_at": a.sha, "status": status.get(r.get("test", ""), "")} for r in last.values()]
    rows.sort(key=lambda r: (r["kind"] or "", r["id"]))
    out = a.out_dir / f"gates_{a.sha}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} gates -> {out}")


if __name__ == "__main__":
    main()
