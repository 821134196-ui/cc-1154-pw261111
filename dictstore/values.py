"""Column value helpers: normalise Python values into storable/decodable form.

Values are stored as Python scalars.  ``int`` / ``float`` / ``str`` / ``bytes``
/ ``bool`` / ``None`` round-trip unchanged.  To keep dictionary grouping sane
we never conflate ``True`` with ``1`` (Python's ``==`` would), so encoding
identity is ``(type-name, value)``.
"""

from __future__ import annotations

import json

_SCALAR_TYPES = (int, float, str, bytes, bool)


def normalize(value):
    """Validate and normalise a column value for storage.

    ``None`` is the NULL marker.  ``bytes`` are kept for binary columns,
    ``bool`` is kept distinct from integers.  Arbitrary objects are rejected
    early so the store never relies on ``repr`` round-tripping.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return bytes(value)
    raise TypeError(
        "unsupported column value type %r; expected str/int/float/bytes/bool/None"
        % (type(value).__name__,)
    )


def value_key(value):
    """Stable identity of a normalised value, used as dictionary key.

    Python treats ``1 == 1.0 == True`` as equal; dictionary compression must
    not, because readers must get back exactly what was written.
    """
    if value is None:
        return ("none", 0)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        # ``repr`` keeps NaN self-identical for dictionary membership and
        # keeps ``-0.0`` distinct from ``0.0`` (they have different bits).
        return ("float", repr(value))
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, bytes):
        return ("bytes", value)
    raise TypeError("unsupported value %r" % (value,))


def approx_encoded_len(value):
    """Rough serialised size of a value, used only for capacity accounting."""
    if value is None:
        return 1
    if isinstance(value, bool):
        return 2
    if isinstance(value, (int, float)):
        return 9
    if isinstance(value, bytes):
        return len(value) + 5
    if isinstance(value, str):
        return len(value.encode("utf-8")) + 5
    return 16


def canonical_json(value):
    """Deterministic JSON form used by the reference (uncompressed) codec."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))

# end of file
