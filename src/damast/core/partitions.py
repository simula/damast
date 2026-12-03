"""
Parts of a dataset split by a group column, to run a pipeline on one part after another.

A pipeline whose steps combine only rows of the same group (see
:meth:`damast.core.dataprocessing.DataProcessingPipeline.check_partitionable`) gives the same result on the
parts as on the whole data - while it holds only one part at a time.

Example:

    .. highlight:: python
    .. code-block:: python

        partitions = GroupPartitions.balanced(adf.lazyframe, column="mmsi", count=4)
        for index in range(len(partitions)):
            part = adf.lazyframe.filter(partitions.expr(index))
"""
from __future__ import annotations

from typing import Any

import polars as pl

from .engine import default_engine

__all__ = [
    "GroupPartitions",
]


class GroupPartitions:
    """
    Contiguous ranges of a group column's values, each with about the same number of rows.

    Ranges, not hashes: a range filter on a file sorted by the group skips the row groups of the other
    parts, and the parts in order are the data in the order of the group - as a pipeline sorting by the group
    gives it in one run. A group is never split; rows without a group are in the first part.

    :param column: The group column
    :param bounds: Per part the first and the last group in it
    :param rows: Per part its rows
    """

    column: str
    bounds: list[tuple[Any, Any]]
    rows: list[int]

    def __init__(self, column: str, bounds: list[tuple[Any, Any]], rows: list[int]):
        self.column = column
        self.bounds = [tuple(bound) for bound in bounds]
        self.rows = list(rows)

    @classmethod
    def balanced(cls, lazyframe: pl.LazyFrame, column: str, count: int) -> GroupPartitions:
        """
        At most `count` parts of about the same number of rows - fewer if there are fewer groups.

        Reads only the group column, once.

        :param lazyframe: The data
        :param column: The group column
        :param count: The number of parts
        :return: The parts
        :raise ValueError: If count is less than 1
        """
        if count < 1:
            raise ValueError(f"{cls.__name__}.balanced: count must be at least 1, got {count}")

        sizes = (
            lazyframe
            .group_by(column)
            .agg(pl.len().alias("rows"))
            .sort(column, nulls_last=False)
            .collect(engine=default_engine())
        )
        total = sizes["rows"].sum()
        if total == 0:
            return cls(column, bounds=[], rows=[])

        # each group goes to the part its first row falls into, were the rows cut into equal parts
        before = sizes["rows"].cum_sum() - sizes["rows"]
        parts = (
            sizes
            .with_columns((before * count // total).alias("part"))
            .group_by("part", maintain_order=True)
            .agg(pl.col(column).drop_nulls().first().alias("first"),
                 pl.col(column).drop_nulls().last().alias("last"),
                 pl.col("rows").sum())
        )
        return cls(column,
                   bounds=list(zip(parts["first"].to_list(), parts["last"].to_list())),
                   rows=parts["rows"].to_list())

    def __len__(self) -> int:
        return len(self.bounds)

    def expr(self, index: int) -> pl.Expr:
        """
        The filter of a part.

        :param index: The part, from 0
        :return: True for the rows of the part
        """
        first, last = self.bounds[index]
        if first is None:
            # only rows without a group
            return pl.col(self.column).is_null()

        within = pl.col(self.column).is_between(first, last)
        return within | pl.col(self.column).is_null() if index == 0 else within

    def describe(self) -> dict[str, Any]:
        """The parts, e.g. for a report: the column, and per part its first and last group and its rows."""
        return {
            "column": self.column,
            "parts": [{"first": first, "last": last, "rows": rows}
                      for (first, last), rows in zip(self.bounds, self.rows, strict=True)],
        }
