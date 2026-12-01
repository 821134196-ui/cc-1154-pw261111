"""Exception types used by the local table store."""


class DictStoreError(Exception):
    """Base class for all store errors."""


class NotFoundError(DictStoreError):
    """Requested table / column / row / segment does not exist."""


class ConflictError(DictStoreError):
    """Concurrent modification detected (optimistic write conflict)."""


class RecoveryError(DictStoreError):
    """A durable record could not be recovered."""


class CorruptSegmentError(DictStoreError):
    """A persisted segment body failed to decode."""


class CapacityError(DictStoreError):
    """A bounded resource (e.g. open segment budget) cannot grow further."""
