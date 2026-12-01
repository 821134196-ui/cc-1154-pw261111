"""Benchmark: immediate rewrite vs accumulated deltas, vs uncompressed.

Measures, for identical logical workloads, three amplification axes:

* **read amplification** — codes/values decoded per point-read and per scan,
  and segment bodies opened for reads;
* **space amplification** — encoded bytes resident in base bodies (dictionary +
  codes) and in unmerged deltas;
* **write amplification** — bytes written to segments and WAL, plus group
  rewrites.

Two regimes are run because the interesting trade-off only appears when deltas
outgrow the budget:

``sparse``  a few updates per group — deltas stay in budget, so ``AUTO`` should
            behave like ``ACCUMULATE`` (no rewrites).
``dense``   many updates per group with novel values — deltas exceed the
            budget and ``AUTO`` must fold, while ``ACCUMULATE`` keeps growing.

Every store is reopened after the run and the full column is compared against
the expected logical values, which is the "read transaction sees the same data
after recovery" check.

Run::

    python3 bench/benchmark.py             # table
    python3 bench/benchmark.py --json      # machine readable
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from dictstore import ACCUMULATE, AUTO, IMMEDIATE, Store   # noqa: E402
from dictstore.codec import encoded_size                    # noqa: E402

ROWS = 8192
GROUPS = 8
GROUP_SIZE = ROWS // GROUPS
KEY_CARDINALITY = 40
BUDGET = 512               # deliberately tight: dense regime overflows


def make_workload(kind, seed=1234):
    """Return (base_values, update_batches).  All values are ``k<id>``/``novel``."""
    rng = random.Random(seed)
    base = ["k%d" % rng.randrange(KEY_CARDINALITY) for _ in range(ROWS)]
    batches = []
    if kind == "sparse":
        n_updates = 240            # 30 per group: fits in BUDGET
        novel_ratio = 0.10
    else:
        n_updates = 1600           # 200 per group: exceeds BUDGET for sure
        novel_ratio = 0.45
    for i in range(n_updates):
        row = rng.randrange(ROWS)
        if rng.random() < novel_ratio:
            value = "novel-%d-%d" % (i // 50, i)
        else:
            value = "k%d" % rng.randrange(KEY_CARDINALITY)
        batches.append((row, value))
    return base, batches


def resident_space(store):
    """Serialised bytes currently resident: base bodies + unmerged deltas."""
    total = 0
    for cols in store._tables.values():
        for col in cols.values():
            for group in col.groups:
                version = group.latest()
                total += encoded_size(version.body)
                total += version.delta_size()
    return total


def run(kind, compressed, policy, budget=BUDGET):
    base, batches = make_workload(kind)
    path = tempfile.mkdtemp(prefix="dictstore-bench-")
    try:
        s = Store(path, fsync=False, compressed=compressed, policy=policy,
                  group_size=GROUP_SIZE, delta_budget_chars=budget)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, base)

        expected = list(base)
        for i in range(0, len(batches), 10):
            chunk = batches[i:i + 10]
            for row, value in chunk:
                expected[row] = value
            s.update_many("t", "a", chunk)

        info = s.table_info("t")["a"]
        resident = resident_space(s)
        body_total = 0
        dict_total = 0
        for group in s._tables["t"]["a"].groups:
            body = group.latest().body
            body_total += encoded_size(body)
            if body["kind"] == "dict":
                dict_total += sum(len(str(v)) for v in body["dictionary"])
        codes_before = s.stats["codes_read"]

        # read amplification: one point read per row, then narrow 64-row
        # range reads covering the whole column
        for row in range(ROWS):
            s.read("t", "a", row)
        for start in range(0, ROWS, 64):
            s.read_range("t", "a", start, start + 64)
        codes_for_reads = s.stats["codes_read"] - codes_before
        totals = dict(s.stats)
        s.close()

        # recovery check: reopen, read every value, compare to expectation
        s2 = Store(path, fsync=False, compressed=compressed, policy=policy,
                   group_size=GROUP_SIZE, delta_budget_chars=budget)
        recovered = s2.read_range("t", "a", 0, ROWS)
        reopen_codes = s2.stats["codes_read"]
        s2.close()

        return {
            "regime": kind,
            "encoding": "dict" if compressed else "plain",
            "policy": policy,
            "correct_after_recovery": recovered == expected,
            "resident_bytes": resident,
            "base_bytes": body_total,
            "dictionary_bytes": dict_total,
            "delta_chars": info["delta_chars"],
            "delta_entries": info["delta_entries"],
            "groups_rewritten": totals["groups_rewritten"],
            "segment_bytes_written": totals["segment_bytes_written"],
            "wal_bytes": totals["wal_bytes"],
            "codes_read_for_sweep": codes_for_reads,
            "codes_read_on_reopen": reopen_codes,
        }
    finally:
        import shutil
        shutil.rmtree(path, ignore_errors=True)


def fmt(n):
    if n >= 1_000_000:
        return "%.2fM" % (n / 1_000_000)
    if n >= 1_000:
        return "%.1fK" % (n / 1_000)
    return str(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    results = []
    for kind in ("sparse", "dense"):
        for compressed in (True, False):
            for policy in (IMMEDIATE, AUTO, ACCUMULATE):
                results.append(run(kind, compressed, policy))

    if args.json:
        print(json.dumps(results, indent=2))
        return 0

    print("%-8s %-6s %-11s %6s %8s %8s %8s %9s %8s %7s %8s %s"
          % ("regime", "enc", "policy", "rewr", "resident", "of-which",
             "deltaB", "segWrite", "wal", "deltaN", "readCodes", "recovered"))
    print("%-8s %-6s %-11s %6s %8s %8s %8s %9s %8s %7s %8s %s"
          % ("", "", "", "", "bytes", "dictB", "bytes", "bytes", "bytes",
             "", "codes", ""))
    print("-" * 114)
    for r in results:
        print("%-8s %-6s %-11s %6d %8s %8s %8s %9s %8s %7d %8d %s" % (
            r["regime"], r["encoding"], r["policy"],
            r["groups_rewritten"], fmt(r["resident_bytes"]),
            fmt(r["dictionary_bytes"]), fmt(r["delta_chars"]),
            fmt(r["segment_bytes_written"]), fmt(r["wal_bytes"]),
            r["delta_entries"], r["codes_read_for_sweep"],
            "yes" if r["correct_after_recovery"] else "NO",
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
