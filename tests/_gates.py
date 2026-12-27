"""The gate log: each validation gate records what it measured (clean-up topic 10 E1).

``record_gate`` appends one JSON line per call to ``$CALIMA_GATE_LOG`` and does nothing when it is unset, so the
suite runs as before. ``diagnostics/pahchem/build_gate_table.py`` turns a suite's log (with the run's junit XML for
the pass/fail/xfail status) into ``gates_<sha>.csv``: the benchmark table, generated from the tests.

Call it before the assertion, so a failing or strict-xfail gate still records its value.
"""

from __future__ import annotations

import json
import os
import time


def record_gate(gate_id, value, *, target, tolerance, paper_uncertainty, kind, paper=None, quantity=None,
                topic=None):
    """Append one gate record to ``$CALIMA_GATE_LOG`` (no-op when unset).

    gate_id: a stable name (one row of the table); value: a number, or a dict/list of numbers;
    target: the published figure or table; tolerance: as asserted, in words; paper_uncertainty: the source's own;
    kind: "lab", "reproduction", "regression" or "default" (the default model); paper, quantity, topic: optional.
    """
    path = os.environ.get("CALIMA_GATE_LOG")
    if not path:
        return
    rec = {"id": gate_id, "value": _plain(value), "target": target, "tolerance": tolerance,
           "paper_uncertainty": paper_uncertainty, "kind": kind, "paper": paper, "quantity": quantity,
           "topic": topic, "test": os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0],
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "tolist") and getattr(v, "ndim", 0) > 0:     # a numpy array
        return _plain(v.tolist())
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)
