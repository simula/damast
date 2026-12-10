"""Time helpers: naive UTC datetimes, in Python and in polars frames."""
from __future__ import annotations

import datetime as dt
import re
from typing import ClassVar

import polars as pl

__all__ = [
    "Duration",
    "Time",
]


class Time:
    """Conversions to naive UTC datetimes, for Python values and polars columns."""

    @staticmethod
    def naive_utc(value: dt.datetime) -> dt.datetime:
        """The datetime in UTC without a time zone; a naive one is taken as UTC already."""
        if value.tzinfo is not None:
            return value.astimezone(dt.timezone.utc).replace(tzinfo=None)
        return value

    @classmethod
    def utc_day(cls, value: dt.datetime | dt.date | None) -> dt.date | None:
        """The UTC day of a datetime (see :meth:`naive_utc`); a date as it is."""
        if isinstance(value, dt.datetime):
            return cls.naive_utc(value).date()
        return value

    @staticmethod
    def parse_datetime(column: str, dtype: pl.DataType, format: str | None = None) -> pl.Expr:
        """The column as a datetime (microseconds): strings parsed with the
        strftime-like format (inferred, naive ones read as UTC, if None;
        unparsable ones null), dates at midnight, numbers as epoch seconds."""
        col = pl.col(column)
        if dtype == pl.String:
            if format is None:
                # Inferred: read as UTC, so strings with an offset parse too.
                return col.str.to_datetime(time_unit="us", time_zone="UTC", strict=False)
            return col.str.to_datetime(format=format, time_unit="us", strict=False)
        if isinstance(dtype, pl.Datetime):
            return col
        if dtype == pl.Date:
            return col.cast(pl.Datetime("us"))
        return pl.from_epoch(col.cast(pl.Int64), time_unit="s").alias(column)

    @classmethod
    def with_naive_utc(cls, lf: pl.LazyFrame, column: str, format: str | None = None) -> pl.LazyFrame:
        """The frame with the column as a naive UTC datetime in microseconds
        (parsed by :meth:`parse_datetime`; time zone aware ones converted to UTC)."""
        lf = lf.with_columns(cls.parse_datetime(column, lf.collect_schema()[column], format))
        dtype = lf.collect_schema()[column]
        if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
            lf = lf.with_columns(pl.col(column).dt.convert_time_zone("UTC").dt.replace_time_zone(None))
        return lf.with_columns(pl.col(column).dt.cast_time_unit("us"))


class Duration:
    """Polars-style duration strings, e.g. ``"30m"`` or ``"1h30m"``, as Python timedeltas."""

    #: Per unit of a duration string its timedelta
    UNITS: ClassVar[dict[str, dt.timedelta]] = {
        "us": dt.timedelta(microseconds=1),
        "ms": dt.timedelta(milliseconds=1),
        "s": dt.timedelta(seconds=1),
        "m": dt.timedelta(minutes=1),
        "h": dt.timedelta(hours=1),
        "d": dt.timedelta(days=1),
        "w": dt.timedelta(weeks=1),
    }

    #: One token of a duration string: a number and its unit - the longer units first, so that ``ms`` is
    #: not read as ``m``
    PATTERN: ClassVar[re.Pattern] = re.compile(r"(\d+)(" + "|".join(sorted(UNITS, key=len, reverse=True)) + ")")

    @classmethod
    def from_string(cls, value: str) -> dt.timedelta:
        """
        Parse a polars-style duration string, e.g. ``"30m"`` or ``"1h30m"``.

        Supported units are ``us``, ``ms``, ``s``, ``m``, ``h``, ``d`` and ``w``.

        :param value: The duration string
        :return: The duration
        :raise ValueError: If the string is not a duration
        """
        tokens = cls.PATTERN.findall(value)
        if not tokens or "".join(number + unit for number, unit in tokens) != value:
            raise ValueError(f"Invalid duration '{value}': expected, e.g., '30m' or '1h30m',"
                             f" with units {list(cls.UNITS)}")

        return sum((int(number) * cls.UNITS[unit] for number, unit in tokens), dt.timedelta())

    @classmethod
    def in_seconds(cls, value: str | dt.timedelta | float) -> float:
        """
        A duration string or timedelta in seconds - a number is taken as it is, e.g. in the unit of a
        numeric timestamp column.

        :param value: The duration
        :return: The duration in seconds, or the number itself
        """
        if isinstance(value, str):
            value = cls.from_string(value)

        if isinstance(value, dt.timedelta):
            return value.total_seconds()

        return float(value)
