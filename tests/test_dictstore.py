"""Test suite for dictstore.  Run with: python3 -m unittest discover -s tests -v"""

from __future__ import annotations

import os
import random
import shutil
import tempfile
import threading
import unittest

from dictstore import (
    ACCUMULATE,
    AUTO,
    IMMEDIATE,
    CapacityError,
    NotFoundError,
    RecoveryError,
    Store,
    decode,
    decode_range,
    decode_slot,
    encode_dict,
    encode_plain,
    encoded_size,
)

from dictstore.codec import DictionaryState
from dictstore.persist import WAL


def expected_after(base, updates):
    out = list(base)
    for row, value in updates:
        out[row] = value
    return out


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="dictstore-test-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def open(self, **kw):
        kw.setdefault("fsync", False)
        return Store(self.dir, **kw)


# -----------------------------------------------------------------------------
# encoding primitives


class CodecTests(unittest.TestCase):
    def test_dictionary_shared_across_positions(self):
        values = ["red", "green", "red", "blue", "green", "red"]
        body = encode_dict(values)
        self.assertEqual(body["dictionary"], ["red", "green", "blue"])
        self.assertEqual(len(body["dictionary"]), 3)
        self.assertEqual(decode(body), values)
        # width is ceil(log2(3)) == 2
        self.assertEqual(body["bit_width"], 2)
        self.assertEqual(encoded_size(body) < encoded_size(encode_plain(values)), True)

    def test_every_position_decodes_alone(self):
        values = ["a", "b", "a", "c", "b", "a", "d", "a"] * 8
        body = encode_dict(values)
        self.assertEqual(sum(decode_slot(body, i) == values[i]
                             for i in range(len(values))), len(values))
        # point reads after arbitrary accesses still give original values
        random.seed(1)
        for i in random.sample(range(len(values)), 25):
            self.assertEqual(decode_slot(body, i), values[i])

    def test_bool_is_not_int(self):
        body = encode_dict([True, 1, False, 0])
        self.assertEqual(len(body["dictionary"]), 4)
        self.assertEqual(decode(body), [True, 1, False, 0])
        self.assertEqual(decode_slot(body, 0), True)
        self.assertEqual(decode_slot(body, 1), 1)

    def test_none_and_bytes_roundtrip(self):
        values = [None, b"\x00\xff", "x", None, b"\x00\xff"]
        body = encode_dict(values)
        self.assertEqual(decode(body), values)

    def test_dictionary_state_keeps_numbering(self):
        state = DictionaryState(["a", "b"])
        body1 = encode_dict(["a", "b", "a"], state=state)
        body2 = encode_dict(["a", "c"], state=state)
        self.assertEqual(body2["dictionary"], ["a", "b", "c"])
        self.assertEqual(decode_slot(body1, 0), "a")
        self.assertEqual(decode_slot(body2, 1), "c")

    def test_decode_range_matches_full_decode(self):
        import itertools
        for n in (1, 2, 3, 7, 8, 9, 17, 40):
            values = ["v%d" % (i * 7 % 11) for i in range(n)]
            body = encode_dict(values)
            full = decode(body)
            for lo in range(n + 1):
                for hi in range(lo, n + 1):
                    self.assertEqual(decode_range(body, lo, hi), full[lo:hi],
                                     "n=%d range %d..%d" % (n, lo, hi))
        plain = encode_plain(values)
        for lo in range(len(values) + 1):
            self.assertEqual(decode_range(plain, lo, len(values)), values[lo:])

    def test_admission_heuristic(self):
        state = DictionaryState(["a"])
        self.assertTrue(state.admit("new"))            # small dict: cheap
        big = DictionaryState(["v%d" % i for i in range(100)])
        self.assertFalse(big.admit("one-off"))         # mature dict: park
        self.assertFalse(big.admit("one-off", group_size=64))  # 101 > 16
        self.assertTrue(big.admit("v3"))               # existing value

    def test_width_grows_at_threshold(self):
        # 2 entries -> 1 bit; 3 entries -> 2 bits; 5 -> 3 bits; 9 -> 4 bits
        for n, width in [(2, 1), (3, 2), (4, 2), (5, 3), (8, 3), (9, 4)]:
            body = encode_dict(list(range(n)))
            self.assertEqual(body["bit_width"], width, n)


# -----------------------------------------------------------------------------
# store basics


class StoreBasics(TempDirCase):
    def test_insert_and_point_read(self):
        s = self.open(group_size=8)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["x", "y", "x", "z", "y", "x", "x", "y"])
        self.assertEqual([s.read("t", "a", i) for i in range(8)],
                         ["x", "y", "x", "z", "y", "x", "x", "y"])
        info = s.table_info("t")["a"]
        self.assertEqual(info["rows"], 8)
        self.assertEqual(info["delta_entries"], 0)
        s.close()

    def test_point_read_reports_at_most_one_code(self):
        s = self.open(group_size=8)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["a", "b"] * 4)
        before_codes = s.stats["codes_read"]
        for i in range(8):
            self.assertEqual(s.read("t", "a", i), "ab"[i % 2])
        self.assertEqual(s.stats["codes_read"] - before_codes, 8)
        s.close()

    def test_not_found_and_capacity(self):
        s = self.open(max_rows=4)
        s.create_table("t", ["a"])
        with self.assertRaises(NotFoundError):
            s.read("t", "nope", 0)
        with self.assertRaises(CapacityError):
            s.insert("t", "a", 0, [1] * 5)
        s.close()

    def test_non_append_insert_rejected(self):
        s = self.open()
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["x", "y"])
        with self.assertRaises(ValueError):
            s.insert("t", "a", 0, ["z"])
        s.close()

    def test_insert_fills_tail_group_across_calls(self):
        s = self.open(group_size=4)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["a", "b"])
        s.insert("t", "a", 2, ["c", "d", "e"])
        self.assertEqual(s.scan("t", "a"), ["a", "b", "c", "d", "e"])
        self.assertEqual(s.table_info("t")["a"]["groups"], 2)
        s.close()


# -----------------------------------------------------------------------------
# incremental values: admit vs park


class AdmissionPolicy(TempDirCase):
    def test_mature_dictionary_parks_one_off_extends_repeat(self):
        s = self.open(group_size=64, delta_budget_chars=100000)
        s.create_table("t", ["a"])
        # 64 distinct values make the dictionary "mature"
        s.insert("t", "a", 0, ["v%02d" % i for i in range(64)])
        version = s._tables["t"]["a"].groups[0].latest()
        self.assertEqual(len(version.body["dictionary"]), 64)

        # one-off new value: parked, not admitted into a shared dictionary
        s.update("t", "a", 3, "once-only")
        self.assertEqual(version.deltas[-1].kind, "parked")
        parked = version.deltas[-1]
        self.assertEqual(parked.values, ["once-only"])
        self.assertEqual(len(parked.dict_extra), 0)

        # new value repeated in one batch: admitted (extend)
        s.update_many("t", "a", [(10, "twice"), (11, "twice")])
        new = version.deltas[-1]
        self.assertEqual(new.kind, "extend")
        self.assertEqual(new.dict_extra, ["twice"])
        # codes are stored once per distinct value and shared by both slots
        self.assertEqual(len(new.updates), 2)
        self.assertEqual(len(new.dict_extra), 1)
        self.assertEqual(s.read("t", "a", 10), "twice")
        self.assertEqual(s.read("t", "a", 11), "twice")
        s.close()

    def test_repeated_in_later_delta_is_extended(self):
        s = self.open(group_size=64, delta_budget_chars=100000)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["v%02d" % i for i in range(64)])
        s.update("t", "a", 0, "repeat-me")     # parked (one-off, mature dict)
        s.update("t", "a", 1, "repeat-me")     # now repeats -> extend
        version = s._tables["t"]["a"].groups[0].latest()
        self.assertEqual(version.deltas[-2].kind, "parked")
        self.assertEqual(version.deltas[-1].kind, "extend")
        self.assertEqual(s.read("t", "a", 0), "repeat-me")
        self.assertEqual(s.read("t", "a", 1), "repeat-me")
        s.close()

    def test_mixed_batch_splits_shared_and_parked_in_one_commit(self):
        s = self.open(group_size=64, delta_budget_chars=100000)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["v%02d" % i for i in range(64)])
        seq_before = s._seq
        # row 5 gets a known value (shared code), row 6 a one-off (parked)
        s.update_many("t", "a", [(5, "v33"), (6, "brand-new")])
        info = s.table_info("t")["a"]
        self.assertEqual(s._seq, seq_before + 1)             # one commit
        self.assertEqual(info["delta_entries"], 2)           # shared + parked
        version = s._tables["t"]["a"].groups[0].latest()
        kinds = sorted(d.kind for d in version.deltas)
        self.assertEqual(kinds, ["parked", "shared"])
        self.assertEqual(s.read("t", "a", 5), "v33")
        self.assertEqual(s.read("t", "a", 6), "brand-new")
        s.close()

    def test_shared_code_reads_base_dictionary(self):
        s = self.open(group_size=8, delta_budget_chars=100000)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["r0", "r1", "r2", "r0", "r1", "r2", "r0", "r1"])
        s.update("t", "a", 1, "r2")
        delta = s._tables["t"]["a"].groups[0].latest().deltas[-1]
        self.assertEqual(delta.kind, "shared")
        self.assertEqual(delta.dict_extra, [])
        self.assertEqual(delta.updates, {1: 0})
        self.assertEqual(s.read("t", "a", 1), "r2")
        s.close()


# -----------------------------------------------------------------------------
# repeated updates of one column / row


class RepeatedUpdates(TempDirCase):
    def test_many_single_row_updates_make_one_delta_each_but_no_rewrite(self):
        s = self.open(group_size=8, delta_budget_chars=100000)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["base"] * 8)
        for i in range(25):
            s.update("t", "a", 2, "v%d" % i)
        info = s.table_info("t")["a"]
        self.assertEqual(s.stats["groups_rewritten"], 0)  # never rewrote
        self.assertEqual(info["delta_entries"], 25)       # one delta per commit
        self.assertEqual(s.read("t", "a", 2), "v24")   # last write wins
        s.close()

    def test_update_many_folds_duplicate_rows_into_one_delta(self):
        s = self.open(group_size=8, delta_budget_chars=100000)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["base"] * 8)
        s.update_many("t", "a", [(3, "a"), (3, "b"), (3, "c")])
        info = s.table_info("t")["a"]
        self.assertEqual(info["delta_entries"], 1)
        self.assertEqual(s.read("t", "a", 3), "c")
        s.close()

    def test_update_many_across_groups_is_one_commit(self):
        s = self.open(group_size=4)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["b"] * 12)
        seq = s._seq
        s.update_many("t", "a", [(0, "x"), (5, "y"), (9, "z")])
        self.assertEqual(s._seq, seq + 1)  # single WAL record/commit
        self.assertEqual([s.read("t", "a", i) for i in (0, 5, 9)], ["x", "y", "z"])
        s.close()


# -----------------------------------------------------------------------------
# budget / write policy


class Budget(TempDirCase):
    def test_auto_never_retains_over_budget_merge(self):
        s = self.open(group_size=8, delta_budget_chars=24, policy=AUTO)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["k"] * 8)
        for i in range(40):
            s.update("t", "a", i % 8, "value-that-takes-space-%02d" % i)
            info = s.table_info("t")["a"]
            self.assertLessEqual(info["delta_chars"], 24,
                                 "delta merge exceeded the budget at step %d" % i)
        self.assertGreater(s.stats["groups_rewritten"], 0)   # budget forced rewrites
        self.assertEqual(s.read_range("t", "a", 0, 8),
                         ["value-that-takes-space-%02d" % i for i in range(32, 40)])
        s.close()

    def test_immediate_rewrites_every_update(self):
        s = self.open(group_size=8, policy=IMMEDIATE)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["k"] * 8)
        s.update("t", "a", 0, "a")
        s.update("t", "a", 1, "b")
        info = s.table_info("t")["a"]
        self.assertEqual(info["delta_entries"], 0)
        self.assertEqual(s.stats["groups_rewritten"], 2)
        self.assertEqual(s.read("t", "a", 0), "a")
        s.close()

    def test_accumulate_keeps_deltas_unbounded(self):
        s = self.open(group_size=8, policy=ACCUMULATE)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["k"] * 8)
        for i in range(20):
            s.update("t", "a", i % 8, "n%d" % i)
        info = s.table_info("t")["a"]
        self.assertEqual(info["delta_entries"], 20)
        self.assertEqual(s.stats["groups_rewritten"], 0)
        s.close()

    def test_write_amplification_ordering(self):
        """IMMEDIATE writes the most, AUTO less, ACCUMULATE only deltas."""
        results = {}
        for policy in (IMMEDIATE, AUTO, ACCUMULATE):
            d = os.path.join(self.dir, policy)
            s = Store(d, fsync=False, policy=policy, group_size=8,
                      delta_budget_chars=32)
            s.create_table("t", ["a"])
            s.insert("t", "a", 0, ["k"] * 8)
            for i in range(12):
                s.update("t", "a", i % 8, "unique-%02d" % i)
            results[policy] = {
                "seg": s.stats["segment_bytes_written"],
                "groups_rewritten": s.stats["groups_rewritten"],
                "delta_chars": s.table_info("t")["a"]["delta_chars"],
            }
            s.close()
        self.assertEqual(results[IMMEDIATE]["groups_rewritten"], 12)
        self.assertLess(results[AUTO]["groups_rewritten"],
                        results[IMMEDIATE]["groups_rewritten"])
        self.assertLessEqual(results[AUTO]["delta_chars"], 32)
        self.assertGreater(results[ACCUMULATE]["delta_chars"],
                           results[AUTO]["delta_chars"])


# -----------------------------------------------------------------------------
# snapshots / MVCC


class Snapshots(TempDirCase):
    def test_old_snapshot_survives_rewrite(self):
        s = self.open(group_size=8, delta_budget_chars=1000)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["r%d" % (i % 3) for i in range(8)])
        s.update("t", "a", 1, "r2")      # shared delta referencing base dictionary
        s.update("t", "a", 2, "newly-admitted")  # extend

        old = s.begin()
        old_view = old.read_range("t", "a", 0, 8)

        s.policy = IMMEDIATE
        s.update("t", "a", 5, "post-snapshot")   # rewrites; dictionary renumbered
        self.assertEqual(old.read_range("t", "a", 0, 8), old_view)
        self.assertEqual(s.read_range("t", "a", 0, 8)[5], "post-snapshot")
        old.close()

        # segments for the old base were retained while the txn was open and
        # only pruned after close; data still intact.
        self.assertEqual(s.read_range("t", "a", 0, 8),
                         old_view[:5] + ["post-snapshot"] + old_view[6:])
        s.close()

    def test_snapshot_does_not_see_later_inserts(self):
        s = self.open(group_size=8)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["x"])
        txn = s.begin()
        s.insert("t", "a", 1, ["y", "z"])
        self.assertEqual(txn.read_range("t", "a", 0, None), ["x"])
        with self.assertRaises(NotFoundError):
            txn.read("t", "a", 2)
        self.assertEqual(s.scan("t", "a"), ["x", "y", "z"])
        txn.close()
        s.close()

    def test_superseded_base_is_released_after_snapshot_closes(self):
        s = self.open(group_size=8, delta_budget_chars=10, policy=AUTO)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["k"] * 8)
        old_seg = s._tables["t"]["a"].groups[0].latest().seg_id
        txn = s.begin()
        s.update("t", "a", 0, "long-value-forcing-a-rewrite")
        self.assertGreater(len(s._tables["t"]["a"].groups[0].versions), 1)
        self.assertIn(old_seg, s._cache)
        txn.close()   # prune now releases the superseded base from memory
        self.assertNotIn(old_seg, s._cache)
        # the file stays until a checkpoint: un-checkpointed WAL replay needs it
        self.assertTrue(os.path.exists(
            os.path.join(self.dir, "segments", old_seg + ".json")))
        s.checkpoint()
        self.assertFalse(os.path.exists(
            os.path.join(self.dir, "segments", old_seg + ".json")))
        self.assertEqual(s.read("t", "a", 0), "long-value-forcing-a-rewrite")
        s.close()

    def test_nan_and_negative_zero_are_distinct_dictionary_values(self):
        s = self.open(group_size=8)
        s.create_table("t", ["a"])
        nan = float("nan")
        values = [nan, 0.0, -0.0, nan, 0.0, -0.0, nan, 0.0]
        s.insert("t", "a", 0, values)
        got = s.read_range("t", "a", 0, 8)
        self.assertEqual(repr(got[1]), "0.0")      # 0.0 and -0.0 stay distinct
        self.assertEqual(repr(got[2]), "-0.0")
        self.assertNotEqual(got[0], got[0])        # NaN survives
        self.assertEqual(len(s._tables["t"]["a"].groups[0].latest().body["dictionary"]), 3)
        s.close()

    def test_snapshot_ignores_later_deltas(self):
        s = self.open(group_size=8, delta_budget_chars=100000)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["x"] * 8)
        snap = s.begin()
        s.update("t", "a", 4, "later")
        self.assertEqual(snap.read("t", "a", 4), "x")
        self.assertEqual(s.read("t", "a", 4), "later")
        snap.close()
        s.close()


# -----------------------------------------------------------------------------
# recovery


class Recovery(TempDirCase):
    def test_recovery_after_rewrite_keeps_code_references(self):
        s = self.open(group_size=32, delta_budget_chars=1000)
        s.create_table("t", ["a"])
        base = ["r%d" % (i % 3) for i in range(32)]
        s.insert("t", "a", 0, base)
        s.update("t", "a", 1, "r2")        # shared code vs base dict
        s.update("t", "a", 2, "fresh")     # extend (32//4 > 3+1)
        # capture the encoding references *before* the rewrite
        delta_ops = []
        wal = WAL(os.path.join(self.dir, "wal.log"), fsync=False)
        records, _ = wal.read_records()
        wal.close()
        for rec in records:
            for op in rec["ops"]:
                if op["op"] == "delta":
                    delta_ops.append(op)
        self.assertTrue(delta_ops)
        shared_ops = [op for op in delta_ops if op["kind"] == "shared"]
        self.assertTrue(shared_ops)
        self.assertGreater(shared_ops[0]["base_len"], 0)
        self.assertTrue(any(op["kind"] == "extend" for op in delta_ops))

        s.policy = IMMEDIATE
        s.update("t", "a", 6, "rewritten")   # forces a rewrite
        s._checkpoint()                      # simulate clean shutdown snapshot
        s.close()

        s2 = self.open(group_size=32, delta_budget_chars=1000)
        self.assertEqual(s2.read_range("t", "a", 0, 32),
                         expected_after(base, [(1, "r2"), (2, "fresh"),
                                               (6, "rewritten")]))
        s2.close()

    def test_crash_without_checkpoint_replays_wal(self):
        s = self.open(group_size=32, delta_budget_chars=1000)
        s.create_table("t", ["a"])
        base = ["r%d" % (i % 3) for i in range(32)]
        s.insert("t", "a", 0, base)
        s.update("t", "a", 1, "r2")
        s.policy = IMMEDIATE
        s.update("t", "a", 6, "rewritten")
        # no close(), no checkpoint: drop the object like a crash
        del s
        # reopen replays everything from the WAL
        s2 = self.open(group_size=32, delta_budget_chars=1000)
        self.assertEqual(s2.read_range("t", "a", 0, 32),
                         expected_after(base, [(1, "r2"), (6, "rewritten")]))
        s2.close()

    def test_surviving_reader_does_not_see_checkpoint(self):
        s = self.open(group_size=8)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["x"] * 8)
        s.update("t", "a", 4, "before")
        txn = s.begin()                       # pins this state
        del s                                 # __del__ must not checkpoint
        s2 = self.open(group_size=8)          # picks up the WAL
        s2.update("t", "a", 4, "after")
        self.assertEqual(txn.read_range("t", "a", 0, 8)[4], "before")
        self.assertEqual(s2.read("t", "a", 4), "after")
        txn.close()
        s2.close()

    def test_wal_records_already_in_snapshot_are_not_reapplied(self):
        s = self.open(group_size=8)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["a", "b", "c", "d", "e", "f", "g", "h"])
        s.update("t", "a", 2, "z")
        wal_path = os.path.join(self.dir, "wal.log")
        with open(wal_path, "rb") as f:
            wal_before = f.read()      # records the snapshot will cover
        s.checkpoint()                 # snapshot written + WAL truncated
        s.close()
        # simulate a crash after the snapshot fsync but before the truncation
        with open(wal_path, "wb") as f:
            f.write(wal_before)
        s2 = self.open(group_size=8)
        # replays nothing: duplicate group indices would otherwise raise
        self.assertEqual(s2.read_range("t", "a", 0, 8),
                         ["a", "b", "z", "d", "e", "f", "g", "h"])
        s2.update("t", "a", 0, "after")
        self.assertEqual(s2.read("t", "a", 0), "after")
        s2.close()

    def test_torn_wal_tail_is_discarded(self):
        s = self.open(group_size=8)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["x", "y"])
        s.update("t", "a", 0, "z")
        s.close()

        with open(os.path.join(self.dir, "wal.log"), "ab") as f:
            f.write(b'{"seq":99,"ops":[{"op":"delta"')  # torn line

        s2 = self.open(group_size=8)
        self.assertEqual(s2.read_range("t", "a", 0, 2), ["z", "y"])
        s2.update("t", "a", 1, "w")  # appending after recovery stays clean
        self.assertEqual(s2.read_range("t", "a", 0, 2), ["z", "w"])
        s2.close()

    def test_deltas_after_rewrite_recover_against_new_base(self):
        """A rewrite renumbers the dictionary; later deltas reference the new
        base.  Crash without a checkpoint, replay, and check the codes resolve."""
        s = self.open(group_size=64, delta_budget_chars=20, policy=AUTO)
        s.create_table("t", ["a"])
        base = ["k%d" % (i % 5) for i in range(64)]
        s.insert("t", "a", 0, base)
        for i in range(30):                       # tight budget forces rewrites
            s.update("t", "a", (i * 11) % 64, "k%d" % (i % 5))
        # add a couple of shared-code deltas on top of the final base
        s.update("t", "a", 7, "k2")
        s.update("t", "a", 8, "k4")
        expected = s.read_range("t", "a", 0, 64)
        version = s._tables["t"]["a"].groups[0].latest()
        self.assertTrue(any(d.base_len > 0 for d in version.deltas))
        for delta in version.deltas:
            if delta.base_len:
                self.assertEqual(delta.base_seg, version.seg_id)

        del s                                     # crash: WAL replay only
        s2 = self.open(group_size=64, delta_budget_chars=20, policy=AUTO)
        self.assertEqual(s2.read_range("t", "a", 0, 64), expected)
        # the recovered chain still has code-referencing deltas on the newest base
        rec_version = s2._tables["t"]["a"].groups[0].latest()
        self.assertEqual(rec_version.seg_id, version.seg_id)
        self.assertTrue(any(d.base_len > 0 for d in rec_version.deltas))
        s2.close()

    def test_snapshot_with_bad_code_reference_is_rejected(self):
        """Recovery validates that delta codes resolve against recovered bases."""
        s = self.open(group_size=16)
        s.create_table("t", ["a"])
        base = ["k%d" % (i % 4) for i in range(16)]
        s.insert("t", "a", 0, base)
        s.update("t", "a", 3, "k1")               # shared delta, base_len == 4
        s.close()                                  # checkpoint to snapshot.bin

        import json as _json
        from dictstore.persist import decode_snapshot, encode_snapshot
        snap_path = os.path.join(self.dir, "snapshot.bin")
        with open(snap_path, "rb") as f:
            doc = decode_snapshot(f.read())
        groups = doc["tables"]["t"]["a"]["groups"]
        delta = groups[0]["deltas"][0]
        self.assertEqual(delta["kind"], "shared")
        # claim a base_len larger than the recovered dictionary: the code
        # references cannot resolve, so recovery must refuse the snapshot
        delta["base_len"] = len(groups[0]["body"]["dictionary"]) + 1
        with open(snap_path, "wb") as f:
            f.write(encode_snapshot(doc))
        with self.assertRaises(RecoveryError):
            self.open(group_size=16)

    def test_snapshot_with_truncated_codes_is_rejected(self):
        s = self.open(group_size=16)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["k%d" % (i % 4) for i in range(16)])
        s.update("t", "a", 3, "k1")
        s.close()

        from dictstore.persist import decode_snapshot, encode_snapshot
        snap_path = os.path.join(self.dir, "snapshot.bin")
        with open(snap_path, "rb") as f:
            doc = decode_snapshot(f.read())
        doc["tables"]["t"]["a"]["groups"][0]["deltas"][0]["width"] = 1  # too small
        with open(snap_path, "wb") as f:
            f.write(encode_snapshot(doc))
        with self.assertRaises(RecoveryError):
            self.open(group_size=16)

    def test_corrupt_segment_is_detected(self):
        s = self.open(group_size=8)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["x", "y"])
        seg = s._tables["t"]["a"].groups[0].latest().seg_id
        path = os.path.join(self.dir, "segments", seg + ".json")
        with open(path, "w") as f:
            f.write("{not json")
        del s
        with self.assertRaises(RecoveryError):
            self.open(group_size=8)

    def test_snapshot_then_wal_replay(self):
        s = self.open(group_size=8, delta_budget_chars=1000)
        s.create_table("t", ["a"])
        s.insert("t", "a", 0, ["a", "b", "a", "b", "a", "b", "a", "b"])
        s.checkpoint()
        s.update("t", "a", 3, "c")
        self.assertEqual(s.read("t", "a", 3), "c")
        s._checkpoint()  # checkpoint, then more WAL, then crash
        s.update("t", "a", 1, "d")
        del s
        s2 = self.open(group_size=8, delta_budget_chars=1000)
        self.assertEqual(s2.read("t", "a", 1), "d")
        self.assertEqual(s2.read("t", "a", 3), "c")
        s2.close()


# -----------------------------------------------------------------------------
# compressed vs uncompressed reference


class ReferenceComparison(TempDirCase):
    def test_randomized_ops_match_uncompressed(self):
        random.seed(7)
        values_pool = ["v%d" % i for i in range(12)] + [None, "rare-1", "rare-2"]
        initial = [random.choice(values_pool) for _ in range(64)]
        updates = []
        for _ in range(60):
            updates.append((random.randrange(64), random.choice(values_pool)))
        boundary = 0
        # group_size 16 -> multiple groups, several rewrites
        stores = {}
        for name, compressed in (("dict", True), ("plain", False)):
            path = os.path.join(self.dir, name)
            s = Store(path, fsync=False, compressed=compressed,
                      policy=AUTO, group_size=16, delta_budget_chars=200)
            s.create_table("t", ["a"])
            s.insert("t", "a", 0, initial)
            stores[name] = s

        expected = list(initial)
        # apply updates in chunks of 5 as update_many
        for i in range(0, len(updates), 5):
            chunk = updates[i:i + 5]
            for row, v in chunk:
                expected[row] = v
            for name in stores:
                stores[name].update_many("t", "a", chunk)
            for name in stores:
                self.assertEqual(stores[name].read_range("t", "a", 0, 64), expected,
                                 "compressed=%s diverged at chunk %d" % (name, i))

        # transactions snapshotted *before* further writes agree across encodings
        for name in stores:
            txn = stores[name].begin()
            snap_view = txn.read_range("t", "a", 0, 64)
            stores[name].update("t", "a", 0, "post")
            self.assertEqual(txn.read_range("t", "a", 0, 64), snap_view)
            txn.close()
            expected[0] = "post"
            self.assertEqual(stores[name].read_range("t", "a", 0, 64), expected)

        dict_written = stores["dict"].stats["segment_bytes_written"]
        plain_written = stores["plain"].stats["segment_bytes_written"]
        self.assertLess(dict_written, plain_written)
        for name in stores:
            stores[name].close()

        # after recovery the two encodings still return identical data
        recovered = {}
        for name in stores:
            s = Store(os.path.join(self.dir, name), fsync=False,
                      compressed=(name == "dict"), group_size=16,
                      delta_budget_chars=200)
            recovered[name] = s.read_range("t", "a", 0, 64)
            s.close()
        self.assertEqual(recovered["dict"], recovered["plain"])
        self.assertEqual(recovered["dict"], expected)


# -----------------------------------------------------------------------------
# concurrency


class Concurrency(TempDirCase):
    def test_concurrent_point_reads_during_rewrites(self):
        s = self.open(group_size=32, delta_budget_chars=200, policy=AUTO)
        s.create_table("t", ["a"])
        n = 640
        s.insert("t", "a", 0, ["base"] * n)

        stop = threading.Event()
        errors = []
        seen = {}

        def reader(stop_evt):
            try:
                while not stop_evt.is_set():
                    txn = s.begin()
                    view = txn.read_range("t", "a", 0, n)
                    txn.close()
                    # every value is either the original or a written update;
                    # never a torn/None value
                    for i, v in enumerate(view):
                        if v not in ("base",) and not (isinstance(v, str) and v.startswith("u")):
                            errors.append("bad value at %d: %r" % (i, v))
                    seen["reads"] = seen.get("reads", 0) + 1
            except Exception as exc:  # pragma: no cover - reported via errors
                errors.append(repr(exc))

        threads = [threading.Thread(target=reader, args=(stop,)) for _ in range(3)]
        for t in threads:
            t.start()
        final = {}
        try:
            for i in range(120):
                row = (i * 37) % n
                value = "u%04d" % i
                final[row] = value
                s.update("t", "a", row, value)
        finally:
            stop.set()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])
        self.assertGreater(seen.get("reads", 0), 0)
        view = s.read_range("t", "a", 0, n)
        for row, value in final.items():
            self.assertEqual(view[row], value)
        s.close()


# -----------------------------------------------------------------------------
# persistence of exact types


class Types(TempDirCase):
    def test_all_scalar_types_survive_recovery(self):
        s = self.open(group_size=8)
        s.create_table("t", ["a"])
        values = [1, 1.5, "s", b"\x00\x01", True, False, None, 2]
        s.insert("t", "a", 0, values)
        s.update("t", "a", 2, b"\xff\x00")
        s.close()
        s2 = self.open(group_size=8)
        self.assertEqual(s2.read_range("t", "a", 0, 8),
                         [1, 1.5, b"\xff\x00", b"\x00\x01", True, False, None, 2])
        self.assertIs(type(s2.read("t", "a", 0)), int)
        self.assertIs(type(s2.read("t", "a", 4)), bool)
        s2.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
