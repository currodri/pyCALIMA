"""The gate log (tests/_gates.py) and its table builder (diagnostics/pahchem/build_gate_table.py)."""

import csv
import json
import subprocess
import sys
from pathlib import Path

from _gates import record_gate

ROOT = Path(__file__).resolve().parents[1]
KW = dict(target="T", tolerance="0.1", paper_uncertainty="none", kind="lab")


def test_record_gate_is_a_no_op_without_the_log(isolated_env, monkeypatch):
    monkeypatch.delenv("CALIMA_GATE_LOG", raising=False)
    record_gate("g", 1.0, **KW)
    assert not any(isolated_env.parent.rglob("*.jsonl"))


def test_log_round_trips_into_the_gate_table(isolated_env, monkeypatch, tmp_path):
    import numpy as np

    log = tmp_path / "gates.jsonl"
    monkeypatch.setenv("CALIMA_GATE_LOG", str(log))
    record_gate("a", np.float64(0.5), **KW)
    record_gate("b", {"x": np.float32(2.0), "y": [1, 2]}, **KW)
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["id"] for r in recs] == ["a", "b"] and recs[1]["value"] == {"x": 2.0, "y": [1.0, 2.0]}
    assert recs[0]["test"].endswith("test_log_round_trips_into_the_gate_table")
    junit = tmp_path / "junit.xml"
    junit.write_text('<testsuites><testsuite><testcase classname="tests.test_pahchem_gates" '
                     'name="test_log_round_trips_into_the_gate_table"/></testsuite></testsuites>')
    subprocess.run([sys.executable, str(ROOT / "diagnostics" / "pahchem" / "build_gate_table.py"), str(log),
                    "--junit", str(junit), "--sha", "abc", "--out-dir", str(tmp_path)], check=True)
    rows = list(csv.DictReader(open(tmp_path / "gates_abc.csv")))
    assert [r["id"] for r in rows] == ["a", "b"] and {r["status"] for r in rows} == {"pass"}
    assert json.loads(rows[0]["measured"]) == 0.5 and rows[0]["measured_at"] == "abc"
