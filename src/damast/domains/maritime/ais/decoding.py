"""
Decoding of raw AIS values, as sources report them, to AIS codes, and the validity rules of
positions and courses.

Sources report coded fields as numbers or as text ('Tanker', 'Under way using engine'), fill
in placeholders ('unknown', 'n/a') for missing text, and use reserved values for "not
available" (heading 511, course over ground 360, ship type 0, navigational status 15).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import polars as pl

from damast.domains.maritime.ais.labels import normalise_label
from damast.domains.maritime.ais.navigational_status import AISNavigationalStatus
from damast.domains.maritime.ais.vessel_types import ShipType

__all__ = [
    "AISDecoder",
]


class AISDecoder:
    """
    Raw AIS values, as sources report them, decoded to AIS codes, and the validity rules of
    positions and courses.
    """

    #: The ship type code for "not available"
    SHIP_TYPE_NOT_AVAILABLE = 0

    #: The navigational status code for "not defined"
    NAV_STATUS_NOT_AVAILABLE = AISNavigationalStatus.Undefined.value

    #: Text standing in for a missing value, lower case
    PLACEHOLDERS = frozenset(
        {
            "unknown",
            "undefined",
            "n/a",
            "na",
            "none",
            "null",
            "-",
        }
    )

    _NAV_STATUS_CODES: dict[str, int] = AISNavigationalStatus.get_mapping()

    #: Per coded column the codes of its labels and its largest code, see :meth:`with_codes`
    CODED_COLUMNS: dict[str, tuple[dict[str, int], int]] = {
        "nav_status": (_NAV_STATUS_CODES, 15),
        "ship_type": (ShipType.get_mapping(), 99),
    }

    @staticmethod
    def valid_position(latitude: str = "latitude", longitude: str = "longitude") -> pl.Expr:
        """
        Whether a row's position is valid: within range and not (0, 0), the position some
        transponders report without a fix.

        :param latitude: Name of the latitude column, in degrees
        :param longitude: Name of the longitude column, in degrees
        :return: A boolean expression, False (not null) where either coordinate is missing
        """
        lat = pl.col(latitude)
        lon = pl.col(longitude)
        valid = lat.is_between(-90, 90) & lon.is_between(-180, 180) & ~((lat == 0) & (lon == 0))
        return valid.fill_null(False)

    @staticmethod
    def course_degrees(*columns: str) -> pl.Expr:
        """
        A row's course in degrees [0, 360): the first of the columns with a valid value, so the
        most trusted first, e.g. ``course_degrees("heading", "cog")``. Heading 511 and course over
        ground 360, both "not available", are out of range and so skipped.

        :param columns: Names of the course columns, in degrees, most trusted first
        :return: A float expression, null where no column has a valid value
        """
        if not columns:
            return pl.lit(None, dtype=pl.Float64)

        courses = []
        for column in columns:
            value = pl.col(column).cast(pl.Float64, strict=False)
            courses.append(pl.when((value >= 0) & (value < 360)).then(value))
        return pl.coalesce(courses)

    @staticmethod
    def _code(value: Any, maximum: int) -> int | None:
        """A whole number in [0, maximum], as a number or digits, else None."""
        if isinstance(value, bool) or value is None:
            return None

        if isinstance(value, (int, float)):
            return int(value) if 0 <= value <= maximum else None

        text = str(value).strip()
        if text.isdigit():
            return int(text) if int(text) <= maximum else None

        return None

    @classmethod
    def ship_type(cls, value: Any) -> int | None:
        """
        The ship type code of a raw value: a code 0 to 99, or a name `ShipType` knows.

        :param value: The value as the source reports it
        :return: The code, None if the value is not a ship type
        """
        code = cls._code(value, 99)
        if code is not None or not isinstance(value, str):
            return code

        try:
            return ShipType.to_code(value)
        except KeyError:
            return None

    @classmethod
    def nav_status(cls, value: Any) -> int | None:
        """
        The navigational status code of a raw value: a code 0 to 15, or a name
        `AISNavigationalStatus` knows.

        :param value: The value as the source reports it
        :return: The code, None if the value is not a navigational status
        """
        code = cls._code(value, 15)
        if code is not None or not isinstance(value, str):
            return code

        return cls._NAV_STATUS_CODES.get(normalise_label(value))

    @classmethod
    def with_codes(cls, frame: pl.LazyFrame) -> pl.LazyFrame:
        """
        A frame with its coded columns (:attr:`CODED_COLUMNS`) as Int64 codes, where a source reports them as
        text - as :meth:`nav_status` and :meth:`ship_type` decode a value, but in one vectorised pass. Numeric
        columns are kept as they are.

        :param frame: Columns in the canonical schema, e.g. of `AISDataLake.scan_source`
        :return: The frame, its text coded columns decoded - a label or number the column does not know as null
        """
        schema = frame.collect_schema()
        decoded = [cls.text_codes(column, labels, maximum).alias(column)
                   for column, (labels, maximum) in cls.CODED_COLUMNS.items()
                   if schema.get(column) == pl.String]

        return frame.with_columns(decoded) if decoded else frame

    @classmethod
    def text_codes(cls, column: str, labels: dict[str, int], maximum: int) -> pl.Expr:
        """
        The codes of a text column: digits as the number, if it is at most ``maximum``; otherwise the label's
        code, compared as `normalise_label` does - camel case split, lower case, each run of other characters
        an underscore.

        :param column: Name of the column
        :param labels: Per normalised label its code
        :param maximum: The largest code
        :return: An Int64 expression, null where the value is neither
        """
        text = pl.col(column).str.strip_chars()
        number = text.cast(pl.Int64, strict=False)
        label = (
            text
            .str.replace_all(r"([a-z0-9])([A-Z])", "${1}_${2}")
            .str.replace_all(r"([A-Z])([A-Z][a-z])", "${1}_${2}")
            .str.to_lowercase()
            .str.replace_all(r"[^0-9a-z]+", "_")
            .str.strip_chars("_")
        )

        return (
            pl.when(text.str.contains(r"^[0-9]+$"))
            .then(pl.when(number <= maximum).then(number))
            .otherwise(label.replace_strict(labels, default=None, return_dtype=pl.Int64))
        )

    @staticmethod
    def imo(value: Any) -> int | None:
        """
        The IMO number of a raw value: a number, or the digits in a text such as ``"IMO 9074729"``.

        :param value: The value as the source reports it
        :return: The number, None if there is none or it is 0
        """
        if isinstance(value, bool) or value is None:
            return None

        if isinstance(value, (int, float)):
            return int(value) or None

        digits = re.search(r"[0-9]+", str(value))
        return (int(digits.group()) or None) if digits else None

    @classmethod
    def clean_text(cls, value: Any) -> str | None:
        """
        A text value stripped, None if it is empty or a placeholder (see :attr:`PLACEHOLDERS`).

        :param value: The value as the source reports it
        :return: The text, or None
        """
        if value is None:
            return None

        text = str(value).strip()
        return text if text and text.lower() not in cls.PLACEHOLDERS else None

    @staticmethod
    def most_common(
        counts: pl.DataFrame,
        by: str,
        column: str,
        decode: Callable[[Any], Any],
        unavailable: Any = None,
        return_dtype: pl.DataType = pl.Int64,
    ) -> pl.DataFrame:
        """
        The most common decoded value of a column per group, from counts of its raw values. The
        "not available" value wins only where a group has no other; ties go to the smallest value.

        :param counts: Columns ``by``, ``column`` (raw values) and ``len`` (their count), e.g. from
            ``frame.group_by(by, column).len()``
        :param by: Name of the group column, e.g. ``"mmsi"``
        :param column: Name of the column of raw values
        :param decode: Decoder of a raw value, returning None for a value it does not recognise,
            e.g. `AISDecoder.ship_type`
        :param unavailable: The decoded value that means "not available", if any
        :param return_dtype: Type of the decoded values
        :return: Columns ``by`` and ``column``: one row per group with at least one decoded value
        """
        decoded = counts.with_columns(
            pl.col(column).map_elements(decode, return_dtype=return_dtype, skip_nulls=True)
        ).drop_nulls(column)

        totals = decoded.group_by(by, column).agg(pl.col("len").sum())
        is_unavailable = (pl.col(column) == unavailable) if unavailable is not None else pl.lit(False)
        return (
            totals.with_columns(_unavailable=is_unavailable)
            .sort(
                ["_unavailable", "len", column],
                descending=[False, True, False],
            )
            .group_by(by, maintain_order=True)
            .first()
            .select(by, column)
        )
