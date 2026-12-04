"""
Digests of data - to tell whether two results are the same without keeping or comparing them.

:meth:`Digest.of_frame` hashes a frame's content: its rows, independent of their order and of how a file holds
them (row groups, compression). :meth:`Digest.of_data` hashes plain values, e.g. a description of what
determined a result.

Example:

    .. highlight:: python
    .. code-block:: python

        a = Digest.of_frame(pl.scan_parquet("features.parquet"))
        b = Digest.of_frame(pl.scan_parquet("rerun/features.parquet"))
        assert a == b
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, ClassVar

import polars as pl

from .engine import default_engine

__all__ = [
    "Digest",
]


class Digest:
    """Content digests of frames and of plain values."""

    #: Seed of the row hashes - fixed, so that a digest is reproducible
    ROW_HASH_SEED: ClassVar[int] = 0

    @classmethod
    def of_frame(cls, lazyframe: pl.LazyFrame) -> dict[str, Any]:
        """
        The digest of a frame's content, in one streaming pass.

        Each row is hashed; the hashes are combined by a wrapping sum and an xor, so that the digest does not
        depend on the order of the rows - but a repeated row counts. The columns are taken in sorted order. Row
        hashes are polars' - stable for a polars version, not necessarily across versions.

        :param lazyframe: The frame
        :return: ``rows``, ``schema`` (per column its type, sorted by column) and ``hash`` (hex)
        """
        schema = lazyframe.collect_schema()
        columns = sorted(schema.names())

        if columns:
            row_hash = pl.struct(columns).hash(seed=cls.ROW_HASH_SEED)
            combined = (
                lazyframe
                .select(row_hash.alias("hash"))
                .select(pl.len().alias("rows"),
                        pl.col("hash").sum().alias("sum"),
                        pl.col("hash").bitwise_xor().alias("xor"))
                .collect(engine=default_engine())
            )
            rows, total, xor = combined.row(0)
        else:
            rows = lazyframe.select(pl.len()).collect(engine=default_engine()).item()
            total, xor = 0, 0

        return {
            "rows": rows,
            "schema": {column: str(schema[column]) for column in columns},
            "hash": f"{total or 0:016x}{xor or 0:016x}",
        }

    @classmethod
    def of_data(cls, data: Any) -> str:
        """
        The SHA-256 of plain values - e.g. a description - independent of the order of mapping keys.

        :param data: Values JSON can represent; others are taken by their ``str``
        :return: The SHA-256, as hex digits
        """
        canonical = json.dumps(data, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
