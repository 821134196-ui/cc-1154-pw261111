"""Durable primitives: value packing, append-only WAL, segment files, snapshots.

Durability protocol
===================

A *commit* is a WAL record.  Write operations append one WAL record and fsync
it before returning.  Group rewrites additionally write an immutable segment
file *before* the WAL record that references it, so replay never sees a
rewrite record pointing at bytes that were not durable.

WAL records carry:
    seq       monotonically increasing commit number
    op        operation name
    ...       operation payload (values are type-tagged, see ``pack_value``)
    crc       CRC32 of the canonical JSON of every other field

A torn final line (crash during append) is tolerated and discarded; a corrupt
non-final line raises :class:`RecoveryError`.

Checkpointing writes a full snapshot (including base segment bodies inline),
fsyncs it, then truncates the WAL.  Recovery loads the snapshot and replays only
records whose ``seq`` is greater than the snapshot's, so a crash between
"snapshot written" and "WAL truncated" is harmless.
"""

from __future__ import annotations

import json
import os
import struct
import zlib

from .errors import RecoveryError


# ---------------------------------------------------------------------------
# value packing (JSON has no bytes/bool distinction we can trust)


def pack_value(value):
    if value is None:
        return ["n"]
    if isinstance(value, bool):
        return ["b", value]
    if isinstance(value, int):
        return ["i", value]
    if isinstance(value, float):
        # repr round-trips finite and special floats exactly in Python 3.
        return ["f", repr(value)]
    if isinstance(value, str):
        return ["s", value]
    if isinstance(value, bytes):
        return ["y", value.hex()]
    raise TypeError("cannot pack value of type %r" % (type(value).__name__,))


def unpack_value(tag):
    if not isinstance(tag, list) or not tag:
        raise RecoveryError("bad packed value %r" % (tag,))
    kind = tag[0]
    if kind == "n":
        return None
    if kind == "b":
        return bool(tag[1])
    if kind == "i":
        return int(tag[1])
    if kind == "f":
        return float(tag[1])
    if kind == "s":
        return str(tag[1])
    if kind == "y":
        return bytes.fromhex(tag[1])
    raise RecoveryError("unknown packed value tag %r" % (kind,))


def pack_body(body):
    """Convert an in-memory group body to a JSON-safe structure."""
    out = {"kind": body["kind"], "n": body["n"]}
    if body["kind"] == "plain":
        out["values"] = [pack_value(v) for v in body["values"]]
    elif body["kind"] == "dict":
        out["dictionary"] = [pack_value(v) for v in body["dictionary"]]
        out["bit_width"] = body["bit_width"]
        out["codes"] = body["codes"].hex()
    else:  # pragma: no cover
        raise ValueError("unknown body kind")
    return out


def unpack_body(data):
    body = {"kind": data["kind"], "n": data["n"]}
    if body["kind"] == "plain":
        body["values"] = [unpack_value(v) for v in data["values"]]
    elif body["kind"] == "dict":
        body["dictionary"] = [unpack_value(v) for v in data["dictionary"]]
        body["bit_width"] = data["bit_width"]
        body["codes"] = bytes.fromhex(data["codes"])
    else:  # pragma: no cover
        raise RecoveryError("unknown body kind %r" % (data["kind"],))
    return body


# ---------------------------------------------------------------------------
# WAL


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _crc_of(record):
    payload = {k: v for k, v in record.items() if k != "crc"}
    return zlib.crc32(_canonical(payload).encode("utf-8")) & 0xFFFFFFFF


class WAL:
    """Append-only checksummed log.  One JSON object per line."""

    def __init__(self, path, fsync=True):
        self.path = path
        self.fsync = fsync
        self._f = open(path, "ab", buffering=0) if os.path.exists(path) else open(path, "wb", buffering=0)
        self.bytes_written = 0

    def append(self, record):
        record = dict(record)
        record["crc"] = _crc_of(record)
        line = (_canonical(record) + "\n").encode("utf-8")
        self._f.write(line)
        if self.fsync:
            os.fsync(self._f.fileno())
        self.bytes_written += len(line)
        return len(line)

    def read_records(self):
        """Return (records, consumed_bytes).  Discard only a torn trailing line."""
        records = []
        if not os.path.exists(self.path):
            return records, 0
        with open(self.path, "rb") as f:
            data = f.read()
        consumed = 0
        lines = data.split(b"\n")
        # A trailing empty element means the file ended with a newline.
        trailing_incomplete = bool(lines and lines[-1] == b"")
        if trailing_incomplete:
            lines = lines[:-1]
        for idx, raw in enumerate(lines):
            is_last = idx == len(lines) - 1
            if not raw:
                continue
            try:
                rec = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                if is_last:
                    break  # torn write
                raise RecoveryError("corrupt WAL line %d in %s" % (idx, self.path))
            if rec.get("crc") is None or _crc_of(rec) != rec["crc"]:
                if is_last and not trailing_incomplete:
                    break  # torn write without newline
                raise RecoveryError("WAL checksum mismatch at line %d in %s" % (idx, self.path))
            records.append(rec)
            consumed += len(raw) + 1
        return records, consumed

    def truncate(self):
        self._f.close()
        self._f = open(self.path, "wb", buffering=0)
        self._f.write(b"")
        if self.fsync:
            os.fsync(self._f.fileno())
        self.bytes_written = 0

    def close(self):
        try:
            self._f.close()
        except Exception:  # pragma: no cover - best effort
            pass


# ---------------------------------------------------------------------------
# segment files (immutable encoded group bodies)


class SegmentStore:
    def __init__(self, directory, fsync=True):
        self.directory = directory
        os.makedirs(directory, exist_ok=True)
        self.fsync = fsync
        self.bytes_written = 0
        self.bytes_read = 0

    def _path(self, seg_id):
        if "/" in seg_id or "\\" in seg_id or seg_id.startswith("."):
            raise ValueError("unsafe segment id %r" % (seg_id,))
        return os.path.join(self.directory, seg_id + ".json")

    def write(self, seg_id, body):
        data = _canonical(pack_body(body)).encode("utf-8")
        path = self._path(seg_id)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
            if self.fsync:
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, path)
        if self.fsync:
            _fsync_dir(self.directory)
        self.bytes_written += len(data)
        return len(data)

    def read(self, seg_id):
        path = self._path(seg_id)
        try:
            with open(path, "rb") as f:
                data = f.read()
        except FileNotFoundError as exc:
            raise RecoveryError("missing segment %s" % seg_id) from exc
        self.bytes_read += len(data)
        try:
            return unpack_body(json.loads(data.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError) as exc:
            raise RecoveryError("corrupt segment %s" % seg_id) from exc

    def delete_all(self):
        for name in os.listdir(self.directory):
            if name.endswith(".json") or name.endswith(".tmp"):
                try:
                    os.unlink(os.path.join(self.directory, name))
                except FileNotFoundError:  # pragma: no cover
                    pass

    def size(self):
        total = 0
        for name in os.listdir(self.directory):
            if name.endswith(".json"):
                total += os.path.getsize(os.path.join(self.directory, name))
        return total


def _fsync_dir(directory):
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:  # pragma: no cover - platform dependent
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(os.path.dirname(path) or ".")


def file_size(path):
    try:
        return os.path.getsize(path)
    except FileNotFoundError:
        return 0


# magic + version for snapshots so a corrupted/older file is rejected loudly
SNAPSHOT_MAGIC = b"DSTO\x01"


def encode_snapshot(doc):
    raw = _canonical(doc).encode("utf-8")
    return SNAPSHOT_MAGIC + struct.pack("<I", len(raw)) + raw


def decode_snapshot(data):
    if len(data) < len(SNAPSHOT_MAGIC) + 4 or not data.startswith(SNAPSHOT_MAGIC):
        raise RecoveryError("snapshot magic/version mismatch")
    n = struct.unpack("<I", data[len(SNAPSHOT_MAGIC):len(SNAPSHOT_MAGIC) + 4])[0]
    raw = data[len(SNAPSHOT_MAGIC) + 4:]
    if len(raw) != n:
        raise RecoveryError("snapshot length mismatch")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecoveryError("snapshot JSON corrupt") from exc
