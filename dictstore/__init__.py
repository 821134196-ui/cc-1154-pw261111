"""dictstore — a local, dictionary-compressed columnar table store.

Quick start::

    from dictstore import Store

    with Store("/tmp/ds") as store:
        store.create_table("t", ["a"])
        store.insert("t", "a", 0, ["x", "y", "x"])
        store.update("t", "a", 1, "z")
        assert store.read("t", "a", 1) == "z"

See :mod:`dictstore.store` for the layout, write policies, and recovery
protocol.
"""

from .codec import (
    DictionaryState,
    body_digest,
    decode,
    decode_range,
    decode_slot,
    encode_dict,
    encode_plain,
    encoded_size,
)
from .errors import (
    CapacityError,
    ConflictError,
    CorruptSegmentError,
    DictStoreError,
    NotFoundError,
    RecoveryError,
)
from .store import ACCUMULATE, AUTO, IMMEDIATE, POLICIES, Store, Transaction

__all__ = [
    "ACCUMULATE",
    "AUTO",
    "IMMEDIATE",
    "POLICIES",
    "CapacityError",
    "ConflictError",
    "CorruptSegmentError",
    "DictionaryState",
    "DictStoreError",
    "NotFoundError",
    "RecoveryError",
    "Store",
    "Transaction",
    "body_digest",
    "decode",
    "decode_range",
    "decode_slot",
    "encode_dict",
    "encode_plain",
    "encoded_size",
]
