"""
Parts of a dataset split by a group column, to run a pipeline on one part after another.

A pipeline whose steps combine only rows of the same group (see
:meth:`damast.core.dataprocessing.DataProcessingPipeline.check_partitionable`) gives the same result on the
parts as on the whole data - while it holds only one part at a time. How many parts is a number, or a rule
deciding it from the data's rows - :class:`PartitionCount`, e.g. :class:`RowsPerPartition`.

Example:

    .. highlight:: python
    .. code-block:: python

        partitions = GroupPartitions.balanced(adf.lazyframe, column="mmsi", count=RowsPerPartition(5_000_000))
        for index in range(len(partitions)):
            part = adf.lazyframe.filter(partitions.expr(index))
"""
from __future__ import annotations

import importlib
import math
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import polars as pl

from .engine import default_engine

__all__ = [
    "GroupPartitions",
    "PartitionCount",
    "RowsPerPartition",
]


class PartitionCount(ABC):
    """
    A rule deciding how many parts to split data into, from the rows of its groups.

    A rule is recorded by its description (:meth:`describe`), so that a run splitting by it can be repeated -
    on the same data, it gives the same count.
    """

    #: Key of the class, by module path, in a description
    CLASS_KEY: ClassVar[str] = "class"

    @abstractmethod
    def count(self, sizes: pl.DataFrame) -> int:
        """
        The number of parts.

        :param sizes: One row per group, with its number of rows in ``rows``
        :return: At least 1
        """

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """The arguments that recreate this rule, as plain (YAML-serialisable) values."""

    def describe(self) -> dict[str, Any]:
        """This rule as a dictionary: its class by module path and :meth:`to_dict`."""
        return {self.CLASS_KEY: f"{self.__class__.__module__}.{self.__class__.__qualname__}", **self.to_dict()}

    @classmethod
    def create(cls, data: int | dict[str, Any] | PartitionCount) -> int | PartitionCount:
        """
        A number of parts, or a rule from its description.

        :param data: A number, a rule, or a description as :meth:`describe` gives it
        :return: The number or the rule
        :raise ValueError: If a number is less than 1
        :raise TypeError: If the described class is not a :class:`PartitionCount`
        """
        if isinstance(data, PartitionCount):
            return data

        if isinstance(data, int):
            if data < 1:
                raise ValueError(f"{cls.__name__}.create: a number of parts must be at least 1, got {data}")
            return data

        arguments = dict(data)
        module_name, _, class_name = arguments.pop(cls.CLASS_KEY).rpartition(".")
        klass = getattr(importlib.import_module(module_name), class_name)
        if not (isinstance(klass, type) and issubclass(klass, PartitionCount)):
            raise TypeError(f"{cls.__name__}.create: {module_name}.{class_name} is not a {cls.__name__}")

        return klass(**arguments)

    @classmethod
    def describe_count(cls, count: int | PartitionCount) -> int | dict[str, Any]:
        """A number of parts as it is, a rule as its description - e.g. for a report."""
        return count.describe() if isinstance(count, PartitionCount) else count


class RowsPerPartition(PartitionCount):
    """
    As many parts as it takes for each to hold at most about `max_rows` rows - so that the memory a part
    needs stays the same however much data there is.

    A part holds whole groups, so it may exceed `max_rows` by part of a group - or by a group larger than
    `max_rows`.

    :param max_rows: The most rows a part should hold
    :raise ValueError: If max_rows is less than 1
    """

    max_rows: int

    def __init__(self, max_rows: int = 5_000_000):
        if max_rows < 1:
            raise ValueError(f"{self.__class__.__name__}.__init__: max_rows must be at least 1, got {max_rows}")

        self.max_rows = max_rows

    def count(self, sizes: pl.DataFrame) -> int:
        return max(1, math.ceil(sizes["rows"].sum() / self.max_rows))

    def to_dict(self) -> dict[str, Any]:
        return {"max_rows": self.max_rows}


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
    def balanced(cls, lazyframe: pl.LazyFrame, column: str, count: int | PartitionCount) -> GroupPartitions:
        """
        At most `count` parts of about the same number of rows - fewer if there are fewer groups.

        Reads only the group column, once - a rule decides the count from the rows it counts.

        :param lazyframe: The data
        :param column: The group column
        :param count: The number of parts, or the rule deciding it
        :return: The parts
        :raise ValueError: If count is less than 1
        """
        if not isinstance(count, PartitionCount) and count < 1:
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

        if isinstance(count, PartitionCount):
            count = count.count(sizes)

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
