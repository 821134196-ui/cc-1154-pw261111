"""The table store: row groups, dictionary compression, incremental updates.

Layout
======
A ``(table, column)`` is partitioned into immutable **base row groups** of
``group_size`` rows; group ``i`` covers ``[i*g, (i+1)*g)``.  Each group holds a
chain of **versions**.  Version 0 is the group's first base body; a rewrite
appends a new version.  Point updates append small **delta entries** to the
newest version.  A rewrite folds base + deltas into a fresh base body.

A base body is ``plain`` (verbatim values) or ``dict`` (a group-shared
dictionary plus bit-packed codes, see :mod:`dictstore.codec`).  A delta entry
stores only the updated slots and is one of:

``parked``
    plain values — new values the dictionary would not pay for, set aside in an
    independent delta instead of polluting the shared dictionary.

``shared``
    codes only, indexing the base dictionary (values the group already knows).

``extend``
    codes indexing ``base dictionary ++ extras`` for new values that *were*
    admitted because they are cheap or repeat.

Every delta remembers ``base_seg`` and ``base_len``: the identity and
dictionary length of the base body whose dictionary its codes reference.  A
delta written before a rewrite keeps resolving because the old version is
retained for readers and recovery; after recovery the encodings are validated
against the recovered base body (``Store._verify_encodings``).

Write policies
==============
``IMMEDIATE``   every point-update commit rewrites the group.
``ACCUMULATE``  every commit appends a delta; delta space is unbounded.
``AUTO``        append deltas, but rewrite *in the same commit* as soon as the
                group's delta bytes plus the incoming delta would exceed
                ``delta_budget_chars``.  An over-budget merge therefore never
                survives a commit, not even silently in cache; ``AUTO`` asserts
                this after every commit.

Readers & concurrency
=====================
:meth:`Store.begin` pins a commit sequence.  Reads at an older snapshot pick
the newest version with ``version.seq <= snapshot`` and replay only deltas with
``delta.seq <= snapshot``.  A rewrite by a newer commit does not disturb an
older reader.  Segment bodies are immutable and cached; the store lock guards
only chain manipulation.
"""

from __future__ import annotations

import os
import threading

from . import codec
from .errors import CapacityError, NotFoundError, RecoveryError
from .persist import (
    WAL,
    SegmentStore,
    atomic_write,
    decode_snapshot,
    encode_snapshot,
    pack_body,
    pack_value,
    unpack_body,
    unpack_value,
)
from .values import approx_encoded_len, normalize, value_key

GROUP_SIZE = 1024
DELTA_BUDGET_CHARS = 4096
MAX_ROWS = 65536

AUTO = "auto"
IMMEDIATE = "immediate"
ACCUMULATE = "accumulate"
POLICIES = (AUTO, IMMEDIATE, ACCUMULATE)

_NOT_FOUND = object()


# -----------------------------------------------------------------------------
# decoding helpers


def _code_at(packed, width, off):
    bit = off * width
    byte = bit >> 3
    shift = bit & 7
    need = (shift + width + 7) >> 3
    chunk = packed[byte:byte + need]
    if len(chunk) < need:  # pragma: no cover - defended by validation
        raise RecoveryError("truncated delta codes")
    acc = 0
    for i, b in enumerate(chunk):
        acc |= b << (8 * i)
    return (acc >> shift) & ((1 << width) - 1)


def _decode_delta_slot(delta, off, base_dictionary):
    if delta.kind == "parked":
        return delta.values[off]
    code = _code_at(delta.codes, delta.width, off)
    if code < delta.base_len:
        if base_dictionary is None:  # pragma: no cover - write path guards this
            raise RecoveryError("shared delta code without base dictionary")
        if code >= len(base_dictionary):  # pragma: no cover
            raise RecoveryError("delta code %d beyond base dictionary (%d)"
                                % (code, len(base_dictionary)))
        return base_dictionary[code]
    return delta.dict_extra[code - delta.base_len]


def _body_dict(body):
    return body["dictionary"] if body["kind"] == "dict" else None


def _body_bytes(body):
    """Serialised size of a base body (dictionary + packed codes)."""
    return codec.encoded_size(body)


def _materialize(version):
    values = codec.decode(version.body)
    base_dict = _body_dict(version.body)
    for delta in version.deltas:
        for slot, off in delta.updates.items():
            values[slot] = _decode_delta_slot(delta, off, base_dict)
    return values


# -----------------------------------------------------------------------------
# in-memory model


class _Delta:
    __slots__ = ("gen", "seq", "kind", "base_seg", "base_len",
                 "dict_extra", "codes", "width", "values", "updates")

    def __init__(self, gen, kind, base_seg, base_len, dict_extra,
                 codes, width, values, updates, seq=0):
        self.gen = gen
        self.seq = seq
        self.kind = kind
        self.base_seg = base_seg
        self.base_len = base_len
        self.dict_extra = dict_extra
        self.codes = codes
        self.width = width
        self.values = values
        self.updates = updates

    def size(self):
        if self.kind == "parked":
            return sum(approx_encoded_len(v) for v in self.values)
        return len(self.codes) + sum(approx_encoded_len(v) for v in self.dict_extra)

    def to_op(self, table, column, group_index):
        return {
            "op": "delta",
            "table": table,
            "column": column,
            "index": group_index,
            "gen": self.gen,
            "kind": self.kind,
            "base_seg": self.base_seg,
            "base_len": self.base_len,
            "updates": [[s, o] for s, o in sorted(self.updates.items())],
            "codes": list(self.codes),
            "width": self.width,
            "dict_extra": [pack_value(v) for v in self.dict_extra],
            "values": [pack_value(v) for v in self.values],
        }

    @classmethod
    def from_op(cls, op, seq=0):
        return cls(
            op.get("gen", 0), op["kind"], op.get("base_seg"),
            op.get("base_len", 0),
            [unpack_value(v) for v in op.get("dict_extra", [])],
            list(op.get("codes", [])), op.get("width", 1),
            [unpack_value(v) for v in op.get("values", [])],
            {s: o for s, o in op["updates"]}, seq=seq,
        )


class _Version:
    __slots__ = ("seq", "body", "seg_id", "deltas")

    def __init__(self, seq, body, seg_id):
        self.seq = seq
        self.body = body
        self.seg_id = seg_id
        self.deltas = []

    @property
    def n(self):
        return self.body["n"]

    def delta_size(self):
        return sum(d.size() for d in self.deltas)


class _Group:
    __slots__ = ("index", "start", "versions")

    def __init__(self, index, start, version):
        self.index = index
        self.start = start
        self.versions = [version]

    def latest(self):
        return self.versions[-1]

    def version_for(self, seq):
        chosen = self.versions[0]
        for version in self.versions:
            if version.seq <= seq:
                chosen = version
            else:
                break
        return chosen


class _Column:
    __slots__ = ("name", "compressed", "groups", "rows")

    def __init__(self, name, compressed):
        self.name = name
        self.compressed = compressed
        self.groups = []
        self.rows = 0


class Transaction:
    """A read snapshot pinned at ``seq``.  Use as a context manager."""

    __slots__ = ("store", "seq", "closed")

    def __init__(self, store, seq):
        self.store = store
        self.seq = seq
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            self.store._release_snapshot(self.seq)

    def read(self, table, column, row):
        return self.store._read_at(self.seq, table, column, row)

    def read_range(self, table, column, start, end):
        return self.store._read_range_at(self.seq, table, column, start, end)

    def scan(self, table, column):
        return self.store._read_range_at(self.seq, table, column, 0, None)


# -----------------------------------------------------------------------------
# the store


class Store:
    def __init__(self, path, *, compressed=True, fsync=True, policy=AUTO,
                 delta_budget_chars=DELTA_BUDGET_CHARS, group_size=GROUP_SIZE,
                 max_rows=MAX_ROWS):
        if policy not in POLICIES:
            raise ValueError("unknown policy %r (expected one of %s)"
                             % (policy, ", ".join(POLICIES)))
        self.path = path
        self.compressed = compressed
        self.fsync = fsync
        self.policy = policy
        self.delta_budget_chars = delta_budget_chars
        self.group_size = group_size
        self.max_rows = max_rows
        os.makedirs(path, exist_ok=True)
        self._segments = SegmentStore(os.path.join(path, "segments"), fsync=fsync)
        self._wal = WAL(os.path.join(path, "wal.log"), fsync=fsync)
        self._snapshot_path = os.path.join(path, "snapshot.bin")
        self._lock = threading.RLock()
        self._tables = {}
        self._seq = 0
        self._seg_serial = 0
        self._live_snapshots = {}
        self._cache = {}
        self._seg_created = {}     # seg_id -> commit seq that wrote it
        self._wal_floor = 0        # last checkpointed seq: WAL <= this is skipped
        self.stats = {
            "commits": 0,
            "wal_bytes": 0,
            "segment_bytes_written": 0,
            "segment_bytes_read": 0,
            "groups_rewritten": 0,
            "rewrites_immediate": 0,
            "rewrites_budget": 0,
            "deltas_appended": 0,
            "deltas_folded": 0,
            "slots_read": 0,
            "codes_read": 0,
        }
        self._recover()
        self._closed = False

    # -------------------------------------------------------------- lifecycle
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            if getattr(self, "_closed", False):
                return
            self._closed = True
            self._checkpoint()
            self._wal.close()

    def __del__(self):
        # Never checkpoint from the GC: surviving transactions must not see the
        # on-disk state move under them, and WAL replay covers an unclean exit.
        try:
            if getattr(self, "_closed", False):
                return
            self._closed = True
            self._wal.close()
        except Exception:  # pragma: no cover - interpreter shutdown
            pass

    def checkpoint(self):
        with self._lock:
            self._checkpoint()

    # ----------------------------------------------------------------- catalog
    def create_table(self, name, columns, *, compressed=None):
        if compressed is None:
            compressed = self.compressed
        with self._lock:
            if name in self._tables:
                raise ValueError("table %r already exists" % (name,))
            self._commit([{"op": "create", "table": name,
                           "columns": list(columns), "compressed": bool(compressed)}])

    def _table(self, name):
        try:
            return self._tables[name]
        except KeyError as exc:
            raise NotFoundError("no such table %r" % (name,)) from exc

    def _column(self, table, column):
        cols = self._table(table)
        try:
            return cols[column]
        except KeyError as exc:
            raise NotFoundError("no such column %r" % (column,)) from exc

    def table_info(self, name):
        with self._lock:
            out = {}
            for cname, col in self._table(name).items():
                out[cname] = {
                    "rows": col.rows,
                    "groups": len(col.groups),
                    "compressed": col.compressed,
                    "versions": sum(len(g.versions) for g in col.groups),
                    "delta_entries": sum(len(g.latest().deltas) for g in col.groups),
                    "delta_chars": sum(g.latest().delta_size() for g in col.groups),
                    "base_bytes": sum(_body_bytes(g.latest().body) for g in col.groups),
                }
            return out

    # -------------------------------------------------------------- write API
    def insert(self, table, column, start, values):
        """Append ``values`` as rows ``[start, start+len)`` of one column."""
        if not values:
            return
        norm = [normalize(v) for v in values]
        with self._lock:
            col = self._column(table, column)
            if start != col.rows:
                raise ValueError("only appending inserts are supported "
                                 "(rows=%d, start=%d)" % (col.rows, start))
            if start + len(norm) > self.max_rows:
                raise CapacityError("insert exceeds max_rows=%d" % self.max_rows)
            ops = []
            i = 0
            if col.groups:
                last = col.groups[-1]
                version = last.latest()
                room = self.group_size - version.n
                if room > 0:
                    chunk = norm[:room]
                    values_all = _materialize(version) + chunk
                    body = self._encode_body(col, values_all)
                    seg_id = self._allocate_seg()
                    self._write_segment(seg_id, body)
                    ops.append({"op": "rewrite", "table": table, "column": column,
                                "index": last.index, "seg": seg_id,
                                "seg_source": version.seg_id,
                                "supersedes_deltas": len(version.deltas)})
                    i = len(chunk)
            next_index = len(col.groups)
            while i < len(norm):
                chunk = norm[i:i + self.group_size]
                gstart = start + i
                body = self._encode_body(col, chunk)
                seg_id = self._allocate_seg()
                self._write_segment(seg_id, body)
                ops.append({"op": "group", "table": table, "column": column,
                            "index": next_index, "start": gstart, "seg": seg_id})
                next_index += 1
                i += len(chunk)
            self._commit(ops)

    def _encode_body(self, col, values):
        if col.compressed:
            return codec.encode_dict(values)
        return codec.encode_plain(values)

    def update(self, table, column, row, value):
        """Update a single cell."""
        self.update_many(table, column, [(row, value)])

    def update_many(self, table, column, pairs):
        """Atomically update several cells of one column.

        Repeated rows in one call are folded last-write-wins into **one** delta
        entry (or one rewrite), so a burst of updates on one row never produces
        a burst of delta generations or rewrites.
        """
        if not pairs:
            return
        norm = [(int(row), normalize(value)) for row, value in pairs]
        with self._lock:
            col = self._column(table, column)
            for row, _ in norm:
                if row < 0 or row >= col.rows:
                    raise NotFoundError("row %d out of range [0,%d)" % (row, col.rows))
            by_group = {}
            for row, value in norm:
                by_group.setdefault(row // self.group_size, []).append((row, value))
            ops = []
            for gidx in sorted(by_group):
                ops.extend(self._plan_group_update(table, column, col, gidx,
                                                   by_group[gidx]))
            self._commit(ops)
            if self.policy == AUTO:
                self._assert_budget()

    # -------------------------------------------------------- update planning
    def _plan_group_update(self, table, column, col, gidx, rows):
        group = col.groups[gidx]
        version = group.latest()
        folded = {}
        for row, value in rows:
            slot = row - group.start
            if not 0 <= slot < version.n:  # pragma: no cover - API guards this
                raise NotFoundError("row %d outside group %d" % (row, gidx))
            folded[slot] = value

        if self.policy == IMMEDIATE:
            self.stats["rewrites_immediate"] += 1
            return [self._rewrite_op(table, column, col, group, version, folded)]

        deltas = self._make_deltas(version, folded)
        if self.policy == AUTO:
            predicted = version.delta_size() + sum(d.size() for d in deltas)
            if predicted > self.delta_budget_chars:
                # fold now, in this very commit; never retain an over-budget
                # delta merge in memory or on disk
                self.stats["rewrites_budget"] += 1
                return [self._rewrite_op(table, column, col, group, version, folded)]

        ops = []
        gen_base = 1 + (version.deltas[-1].gen if version.deltas else 0)
        for k, delta in enumerate(deltas):
            delta.gen = gen_base + k
            ops.append(delta.to_op(table, column, gidx))
        return ops

    def _make_deltas(self, version, folded):
        """Classify updated values into shared / extend / parked entries."""
        slots = sorted(folded)
        base_dict = _body_dict(version.body)
        if base_dict is None:
            values = [folded[s] for s in slots]
            return [_Delta(0, "parked", version.seg_id, 0, [], b"", 1,
                           values, {s: i for i, s in enumerate(slots)})]

        base_index = {}
        for i, value in enumerate(base_dict):
            base_index.setdefault(value_key(value), i)

        occurrences = {}
        for value in folded.values():
            key = value_key(value)
            occurrences[key] = occurrences.get(key, 0) + 1

        extra = []
        extra_index = {}
        admitted = []          # (slot, code)
        parked = []            # (slot, value)
        for slot in slots:
            value = folded[slot]
            key = value_key(value)
            if key in base_index:
                admitted.append((slot, base_index[key]))
                continue
            code = extra_index.get(key)
            if code is None:
                # values repeated *within* this batch pay for a dictionary entry
                if occurrences[key] > 1 or self._should_extend(version, value,
                                                               base_dict):
                    code = len(base_dict) + len(extra)
                    extra_index[key] = code
                    extra.append(value)
                else:
                    parked.append((slot, value))
                    continue
            admitted.append((slot, code))

        deltas = []
        if admitted:
            width = codec.expected_width(len(base_dict) + len(extra))
            packed = codec._pack_codes([c for _, c in admitted], width)
            kind = "extend" if extra else "shared"
            deltas.append(_Delta(
                0, kind, version.seg_id, len(base_dict), extra, packed, width,
                [], {s: i for i, (s, _) in enumerate(admitted)}))
        if parked:
            pslots = [s for s, _ in parked]
            pvalues = [v for _, v in parked]
            deltas.append(_Delta(
                0, "parked", version.seg_id, 0, [], b"", 1, pvalues,
                {s: i for i, s in enumerate(pslots)}))
        return deltas

    def _should_extend(self, version, value, base_dict):
        """Admission policy for a *new* incremental value.

        Admit when the value already appeared in an earlier delta of this
        version (so it will repeat again), or when the reduced dictionary still
        has room to pay for one more entry: ``entries + 1 <= n / 4``.  Otherwise
        park it: a one-off value in a mature dictionary belongs in an
        independent delta rather than silently growing the shared dictionary.
        """
        key = value_key(value)
        for delta in version.deltas:
            if delta.kind == "parked":
                if any(value_key(v) == key for v in delta.values):
                    return True
            elif any(value_key(v) == key for v in delta.dict_extra):
                return True
        grown = len(base_dict) + sum(len(d.dict_extra) for d in version.deltas)
        return grown + 1 <= version.n // 4

    def _rewrite_op(self, table, column, col, group, version, folded):
        values = _materialize(version)
        for slot, value in folded.items():
            values[slot] = value
        body = self._encode_body(col, values)  # dictionary is renumbered
        seg_id = self._allocate_seg()
        self._write_segment(seg_id, body)
        return {"op": "rewrite", "table": table, "column": column,
                "index": group.index, "seg": seg_id,
                "seg_source": version.seg_id,
                "supersedes_deltas": len(version.deltas)}

    # ------------------------------------------------------------- committing
    def _commit(self, ops):
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._wal.append({"seq": seq, "ops": ops})
            self.stats["commits"] += 1
            self.stats["wal_bytes"] = self._wal.bytes_written
            for op in ops:
                self._apply_op(op, seq)
            self._prune_versions()

    def _apply_op(self, op, seq):
        kind = op["op"]
        if kind == "create":
            self._tables[op["table"]] = {
                c: _Column(c, op["compressed"]) for c in op["columns"]
            }
            return
        col = self._column(op["table"], op["column"])
        if kind == "group":
            self._seg_created.setdefault(op["seg"], seq)
            body = self._get_body(op["seg"])
            gidx = op["index"]
            if gidx != len(col.groups):
                raise RecoveryError("group index %d out of order (have %d)"
                                    % (gidx, len(col.groups)))
            group = _Group(gidx, op["start"], _Version(seq, body, op["seg"]))
            col.groups.append(group)
            col.rows = max(col.rows, group.start + body["n"])
            return
        if kind == "rewrite":
            group = col.groups[op["index"]]
            self._seg_created.setdefault(op["seg"], seq)
            body = self._get_body(op["seg"])
            group.versions.append(_Version(seq, body, op["seg"]))
            self.stats["groups_rewritten"] += 1
            self.stats["deltas_folded"] += op.get("supersedes_deltas", 0)
            col.rows = max(col.rows, group.start + body["n"])
            return
        if kind == "delta":
            group = col.groups[op["index"]]
            group.latest().deltas.append(_Delta.from_op(op, seq=seq))
            self.stats["deltas_appended"] += 1
            return
        raise RecoveryError("unknown WAL op %r" % (kind,))  # pragma: no cover

    def _assert_budget(self):
        for cols in self._tables.values():
            for col in cols.values():
                for group in col.groups:
                    size = group.latest().delta_size()
                    if size > self.delta_budget_chars:
                        raise AssertionError(
                            "AUTO policy retained an over-budget delta merge: "
                            "group %d holds %d > %d chars"
                            % (group.index, size, self.delta_budget_chars))

    # --------------------------------------------------------------- reading
    def begin(self):
        """Open a read transaction at the current commit sequence."""
        with self._lock:
            txn = Transaction(self, self._seq)
            self._live_snapshots[txn.seq] = self._live_snapshots.get(txn.seq, 0) + 1
            return txn

    def read(self, table, column, row):
        """Point read at the latest committed state."""
        with self.begin() as txn:
            return txn.read(table, column, row)

    def read_range(self, table, column, start, end):
        with self.begin() as txn:
            return txn.read_range(table, column, start, end)

    def scan(self, table, column):
        with self.begin() as txn:
            return txn.scan(table, column)

    def _release_snapshot(self, seq):
        with self._lock:
            n = self._live_snapshots.get(seq, 0) - 1
            if n <= 0:
                self._live_snapshots.pop(seq, None)
            else:
                self._live_snapshots[seq] = n
            self._prune_versions()

    def _read_at(self, seq, table, column, row):
        with self._lock:
            col = self._column(table, column)
            value = self._lookup_point(seq, col, row)
            self.stats["slots_read"] += 1
            if value is _NOT_FOUND:
                raise NotFoundError("row %d not visible at snapshotted state" % row)
            return value

    def _lookup_point(self, seq, col, row):
        """Return the value at ``row`` for ``seq`` or ``_NOT_FOUND``."""
        if row < 0 or row >= col.rows:
            return _NOT_FOUND
        group = col.groups[row // self.group_size]
        slot = row - group.start
        if group.versions[0].seq > seq or not 0 <= slot:
            return _NOT_FOUND
        version = group.version_for(seq)
        if slot >= version.n:
            return _NOT_FOUND
        base_dict = _body_dict(version.body)
        # newest delta first: later commits win
        for delta in reversed(version.deltas):
            if delta.seq > seq:
                continue
            off = delta.updates.get(slot)
            if off is not None:
                if delta.kind != "parked":
                    self.stats["codes_read"] += 1
                return _decode_delta_slot(delta, off, base_dict)
        if version.body["kind"] == "dict":
            self.stats["codes_read"] += 1
        return codec.decode_slot(version.body, slot)

    def _visible_rows(self, seq, col):
        """Highest row index + 1 visible at snapshot ``seq``."""
        end = 0
        for group in col.groups:
            if group.versions[0].seq > seq:
                continue
            version = group.version_for(seq)
            end = max(end, group.start + version.n)
        return end

    def _read_range_at(self, seq, table, column, start, end):
        with self._lock:
            col = self._column(table, column)
            visible = self._visible_rows(seq, col)
            if end is None or end > visible:
                end = visible
            start = max(0, start)
            end = min(end, col.rows, visible)
            if start >= end:
                return []
            out = []
            gsize = self.group_size
            for gidx in range(start // gsize, (end - 1) // gsize + 1):
                if gidx >= len(col.groups):
                    break
                group = col.groups[gidx]
                if group.versions[0].seq > seq:
                    continue            # group created after this snapshot
                version = group.version_for(seq)
                base_dict = _body_dict(version.body)
                lo = max(start, group.start) - group.start
                hi = min(end, group.start + version.n) - group.start
                if hi <= lo:
                    continue
                chunk = codec.decode_range(version.body, lo, hi)
                if version.body["kind"] == "dict":
                    self.stats["codes_read"] += hi - lo
                for delta in version.deltas:
                    if delta.seq > seq:
                        continue
                    for slot, off in delta.updates.items():
                        if lo <= slot < hi:
                            chunk[slot - lo] = _decode_delta_slot(
                                delta, off, base_dict)
                out.extend(chunk)
            self.stats["slots_read"] += len(out)
            return out

    # ------------------------------------------------------------- compaction
    def _prune_versions(self):
        """Drop version-chain prefixes no live snapshot can still need.

        The newest version at or before the oldest live snapshot is the one
        every reader would choose; anything older is unreachable and is
        discarded together with its cached body and segment file.  This is the
        memory half of the "do not quietly retain over-limit state" rule: a
        superseded base body is not left pinned in the cache forever.
        """
        live = list(self._live_snapshots)
        horizon = min(live) if live else self._seq
        for cols in self._tables.values():
            for col in cols.values():
                for group in col.groups:
                    idx = 0
                    for i, version in enumerate(group.versions):
                        if version.seq <= horizon:
                            idx = i
                    if idx > 0:
                        retired = group.versions[:idx]
                        group.versions = group.versions[idx:]
                        for version in retired:
                            self._retire_version(version)

    def _retire_version(self, version):
        """Evict a superseded base body; delete its file only once no
        un-checkpointed WAL record can still reference it."""
        seg_id = version.seg_id
        if not seg_id:
            return
        still_used = any(
            v.seg_id == seg_id
            for cols in self._tables.values()
            for col in cols.values()
            for group in col.groups
            for v in group.versions)
        if still_used:
            return
        self._cache.pop(seg_id, None)
        if self._seg_created.get(seg_id, 0) <= self._wal_floor:
            self._seg_created.pop(seg_id, None)
            try:
                os.unlink(self._segments._path(seg_id))
            except OSError:
                pass

    # -------------------------------------------------------------- segments
    def _allocate_seg(self):
        self._seg_serial += 1
        return "sg%05d-%05d" % (self._seq, self._seg_serial)

    def _write_segment(self, seg_id, body):
        n = self._segments.write(seg_id, body)
        self.stats["segment_bytes_written"] += n
        self._cache[seg_id] = body
        self._seg_created[seg_id] = self._seq + 1  # seq of the commit using it
        return n

    def _get_body(self, seg_id):
        body = self._cache.get(seg_id)
        if body is None:
            body = self._segments.read(seg_id)
            self.stats["segment_bytes_read"] += 1
            self._cache[seg_id] = body
        return body

    # ------------------------------------------------------------- persistence
    def _checkpoint(self):
        doc = {"seq": self._seq, "tables": {}}
        for tname, cols in self._tables.items():
            doc["tables"][tname] = {}
            for cname, col in cols.items():
                groups_doc = []
                for group in col.groups:
                    version = group.latest()
                    groups_doc.append({
                        "index": group.index,
                        "start": group.start,
                        "seq": version.seq,
                        "body": pack_body(version.body),
                        "deltas": [d.to_op(tname, cname, group.index)
                                   for d in version.deltas],
                    })
                doc["tables"][tname][cname] = {
                    "compressed": col.compressed,
                    "rows": col.rows,
                    "groups": groups_doc,
                }
        atomic_write(self._snapshot_path, encode_snapshot(doc))
        self._wal.truncate()
        self._wal_floor = self._seq
        self.stats["wal_bytes"] = 0
        # bodies are inline in the snapshot, so segment files are redundant
        self._segments.delete_all()
        self._cache.clear()
        self._seg_created.clear()

    def _recover(self):
        snapshot = None
        if os.path.exists(self._snapshot_path):
            with open(self._snapshot_path, "rb") as f:
                snapshot = decode_snapshot(f.read())
        if snapshot:
            self._seq = snapshot["seq"]
            self._load_snapshot(snapshot)
            replay_seq = snapshot["seq"]
        else:
            replay_seq = 0
        self._wal_floor = replay_seq
        path = self._wal.path
        size = os.path.getsize(path) if os.path.exists(path) else 0
        records, consumed = self._wal.read_records()
        if consumed != size:
            # a torn tail was discarded; make sure future appends are clean
            self._rewrite_wal_prefix(consumed)
        for record in records:
            if record["seq"] <= replay_seq:
                continue
            for op in record["ops"]:
                self._apply_op(op, record["seq"])
            self._seq = max(self._seq, record["seq"])
        self._verify_encodings()

    def _load_snapshot(self, snapshot):
        for tname, cols in snapshot["tables"].items():
            self._tables[tname] = {}
            for cname, cdoc in cols.items():
                col = _Column(cname, cdoc["compressed"])
                col.rows = cdoc["rows"]
                for gdoc in cdoc["groups"]:
                    body = unpack_body(gdoc["body"])
                    version = _Version(gdoc["seq"], body, None)
                    for op in gdoc["deltas"]:
                        version.deltas.append(_Delta.from_op(op, seq=gdoc["seq"]))
                    col.groups.append(_Group(gdoc["index"], gdoc["start"], version))
                self._tables[tname][cname] = col

    def _rewrite_wal_prefix(self, consumed):
        path = self._wal.path
        if not os.path.exists(path):
            return
        with open(path, "rb") as f:
            data = f.read()
        valid = data[:consumed]
        self._wal.close()
        tmp = path + ".clean"
        with open(tmp, "wb") as f:
            f.write(valid)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        self._wal = WAL(path, fsync=self.fsync)

    def _verify_encodings(self):
        """Check every delta's code references resolve against its base body.

        Codes are stored bit-packed at ``delta.width`` bits; a code that does
        not fit that width has been truncated (its high bits were lost) and
        cannot be trusted even though the masked value looks in range.  The
        check therefore rejects both "does not fit the width" and "fits but
        points outside base + extras".
        """
        for cols in self._tables.values():
            for col in cols.values():
                for group in col.groups:
                    for version in group.versions:
                        base_dict = _body_dict(version.body)
                        for delta in version.deltas:
                            if delta.kind == "parked":
                                if len(delta.values) != len(delta.updates):
                                    raise RecoveryError(
                                        "parked delta length mismatch in group %d"
                                        % group.index)
                                continue
                            if base_dict is None:
                                raise RecoveryError(
                                    "delta references a dictionary but base group "
                                    "%d is plain" % group.index)
                            total = delta.base_len + len(delta.dict_extra)
                            if delta.base_len > len(base_dict):
                                raise RecoveryError(
                                    "delta base_len %d exceeds recovered dictionary "
                                    "%d (group %d)" % (delta.base_len,
                                                       len(base_dict), group.index))
                            width = delta.width
                            if width < codec.expected_width(total):
                                raise RecoveryError(
                                    "delta width %d cannot hold a code for %d "
                                    "dictionary entries (group %d)"
                                    % (width, total, group.index))
                            if not delta.updates:
                                continue
                            for off in delta.updates.values():
                                code = _code_at(delta.codes, width, off)
                                if code >= total:
                                    raise RecoveryError(
                                        "delta code %d out of range [0,%d) in "
                                        "group %d" % (code, total, group.index))
