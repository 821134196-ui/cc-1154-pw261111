"""Row-group value codecs: plain and dictionary-compressed.

Encoding contract
=================

A *group body* is the serialisable payload of one ``(table, column, row-group)``
segment.  Two kinds exist:

``plain``
    ``{"kind": "plain", "n": n, "values": [v0 .. v(n-1)]}``

    Every value is stored verbatim.  Reading a single position indexes one
    list entry; reading a range slices the list.

``dict``
    ``{"kind": "dict", "n": n, "dictionary": [d0 .. d(k-1)],
        "bit_width": w, "codes": packed_bytes}``

    The dictionary is shared by every position of the group.  Positions are
    encoded as ``w = max(1, ceil(log2(k)))``-bit little-endian codes densely
    packed into ``codes``.  A point read costs a bit-unpack of one code plus
    one list lookup; it never touches the other positions' values.

Deterministic dictionary numbering
    New values are appended in first-occurrence order, so the same sequence of
    values always produces the same dictionary and the same codes.  This makes
    segment digests stable and lets tests assert on encoded size.

Incremental values
    Values that arrive after a group was first encoded do not choose their own
    fate: the *writer* decides, per value, whether to admit it to the group's
    dictionary or to park it in an independent delta entry (see
    :mod:`dictstore.store`).  This module provides the primitives
    :func:`encode_dict`, :func:`encode_plain`, :func:`decode`,
    :func:`decode_slot`, :func:`decode_range`, and :class:`DictionaryState`.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

from .errors import CorruptSegmentError
from .values import approx_encoded_len, value_key


def _bit_width(n_codes):
    """Bits per code for a dictionary of ``n_codes`` entries."""
    if n_codes <= 2:
        return 1
    return max(1, (n_codes - 1).bit_length())


def _pack_codes(codes, width):
    """Little-endian bit-pack a sequence of non-negative ints."""
    out = bytearray()
    acc = 0
    nbits = 0
    mask = (1 << width) - 1
    for code in codes:
        if code < 0 or code > mask:
            raise ValueError("code %d does not fit in %d bits" % (code, width))
        acc |= code << nbits
        nbits += width
        while nbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nbits -= 8
    if nbits:
        out.append(acc & 0xFF)
    return bytes(out)


def _unpack_codes(packed, width, n):
    mask = (1 << width) - 1
    codes = []
    acc = 0
    nbits = 0
    idx = 0
    for _ in range(n):
        while nbits < width:
            if idx >= len(packed):
                raise CorruptSegmentError("truncated code stream")
            acc |= packed[idx] << nbits
            idx += 1
            nbits += 8
        codes.append(acc & mask)
        acc >>= width
        nbits -= width
    return codes


@dataclass
class DictionaryState:
    """A growing value dictionary with O(1) membership tests.

    ``admit`` is the policy hook used by the writer: it returns whether a value
    should join the *shared* dictionary of the group or be parked in an
    independent delta.  The state itself holds no policy.
    """

    entries: list = field(default_factory=list)
    _index: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self._index and not self.entries:
            self.entries = [v for (_, v) in self._index.values()]  # pragma: no cover
        for value in self.entries:
            self._index.setdefault(value_key(value), len(self._index))

    def __len__(self):
        return len(self.entries)

    def code_of(self, value):
        """Existing code for ``value`` or ``None``."""
        return self._index.get(value_key(value))

    def add(self, value):
        """Append a value.  Returns its code (existing code if already present)."""
        key = value_key(value)
        code = self._index.get(key)
        if code is not None:
            return code
        code = len(self.entries)
        self.entries.append(value)
        self._index[key] = code
        return code

    def admit(self, value, group_size=None):
        """Default admission heuristic used by the writer.

        A *new* value joins the shared dictionary when the dictionary is still
        small (``< 64`` entries) — early values almost always repeat — or when
        the current group is large enough that one more dictionary entry still
        pays for itself (``len(entries) + 1 <= group_size / 4``).  Otherwise the
        value is a plausible one-off and belongs in an independent delta.

        Values already in the dictionary are always admitted.
        """
        if self.code_of(value) is not None:
            return True
        n = len(self.entries)
        if n < 64:
            return True
        if group_size is not None:
            return n + 1 <= group_size // 4
        return False


def encode_plain(values):
    """Encode a group body without compression."""
    return {"kind": "plain", "n": len(values), "values": list(values)}


def encode_dict(values, state=None):
    """Encode a group body with a group-shared dictionary.

    If ``state`` is supplied its existing numbering is preserved and only new
    values are appended; codes already issued never change.
    """
    if state is None:
        state = DictionaryState()
    codes = []
    for value in values:
        codes.append(state.add(value))
    width = _bit_width(max(1, len(state.entries)))
    packed = _pack_codes(codes, width)
    return {
        "kind": "dict",
        "n": len(values),
        "dictionary": list(state.entries),
        "bit_width": width,
        "codes": packed,
    }


def decode(body):
    """Decode a group body into a list of values."""
    kind = body.get("kind")
    if kind == "plain":
        return list(body["values"])
    if kind == "dict":
        codes = _unpack_codes(body["codes"], body["bit_width"], body["n"])
        dictionary = body["dictionary"]
        try:
            return [dictionary[c] for c in codes]
        except IndexError as exc:  # pragma: no cover - guarded by pack step
            raise CorruptSegmentError("code out of dictionary range") from exc
    raise CorruptSegmentError("unknown group kind %r" % (kind,))


def decode_slot(body, slot):
    """Decode a *single* position from a group body.

    This is the point-read fast path: a dictionary group unpacks exactly one
    code, a plain group indexes one entry.
    """
    return decode_range(body, slot, slot + 1)[0]


def decode_range(body, lo, hi):
    """Decode positions ``[lo, hi)`` only.

    A dictionary range unpacks exactly ``hi - lo`` codes; a plain range slices
    the value list.  This keeps a narrow range read proportional to its width
    rather than to the row group.
    """
    if not 0 <= lo <= hi <= body["n"]:
        raise IndexError((lo, hi))
    kind = body.get("kind")
    count = hi - lo
    if kind == "plain":
        return body["values"][lo:hi]
    if kind == "dict":
        width = body["bit_width"]
        bit_pos = lo * width
        byte_pos = bit_pos >> 3
        shift = bit_pos & 7
        need = (shift + count * width + 7) >> 3
        chunk = body["codes"][byte_pos:byte_pos + need]
        if len(chunk) < need:
            raise CorruptSegmentError("truncated code stream at %d..%d" % (lo, hi))
        acc = 0
        for i, byte in enumerate(chunk):
            acc |= byte << (8 * i)
        acc >>= shift
        dictionary = body["dictionary"]
        codes = []
        mask = (1 << width) - 1
        for _ in range(count):
            code = acc & mask
            if code >= len(dictionary):
                raise CorruptSegmentError("code %d out of dictionary range" % code)
            codes.append(dictionary[code])
            acc >>= width
        return codes
    raise CorruptSegmentError("unknown group kind %r" % (kind,))


def encoded_size(body):
    """Serialised byte size of a group body (approximate but deterministic).

    Sizes are computed from logical content rather than Python object overhead
    so the comparison against an uncompressed encoding is meaningful.
    """
    size = 0
    kind = body.get("kind")
    if kind == "plain":
        size += 8  # header
        for value in body["values"]:
            size += approx_encoded_len(value)
    elif kind == "dict":
        size += 8  # header
        for value in body["dictionary"]:
            size += approx_encoded_len(value)
        size += len(body["codes"])
        size += 2  # width + n
    else:  # pragma: no cover
        raise CorruptSegmentError("unknown group kind %r" % (kind,))
    return size


def body_digest(body):
    """Stable digest of an encoded body; used for idempotence in recovery."""
    h = hashlib.sha256()
    if body.get("kind") == "plain":
        h.update(b"plain\0")
        h.update(repr(body["values"]).encode())
    else:
        h.update(b"dict\0")
        h.update(repr(body["dictionary"]).encode())
        h.update(body["codes"])
        h.update(str(body["bit_width"]).encode())
    return h.hexdigest()


def expected_width(n_entries):
    """Expose the width rule for tests/inspection."""
    return _bit_width(max(1, n_entries))


def ceil_log2(n):  # pragma: no cover - debugging helper
    return int(math.ceil(math.log2(n))) if n > 1 else 1
