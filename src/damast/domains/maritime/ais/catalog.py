"""An AIS data lake: daily Parquet files of several sources in a hive layout,

    <base>/source=<name>/date=YYYY-MM-DD/*.parquet
    <base>/source=<name>/year=YYYY/date=YYYY-MM-DD/*.parquet
    <base>/source-mapping.yaml

where a source's days may be grouped in year directories - each holding the days of its year - or not, or
both: a file's day is that of its ``date=`` directory.

with each source's columns mapped to :data:`CANONICAL_AIS_SCHEMA` by the
mapping file::

    <source>:
      timestamp_format: "%d/%m/%Y %H:%M:%S"  # optional: of a string timestamp column
      scale:                                 # optional: factor per canonical column
        draught: 0.1
      columns:                               # canonical column -> source column
        mmsi: MMSI
        timestamp: '# Timestamp'
        ...
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import yaml
from pydantic import BaseModel, Field, field_validator

from damast.core.constants import DAMAST_METADATA_KEY
from damast.core.data_input import Checksums, FileChecksum
from damast.utils.time import Time

logger = logging.getLogger(__name__)

__all__ = [
    "CANONICAL_AIS_SCHEMA",
    "AISDataLake",
    "LakeFileChecksum",
    "SourceMapping",
    "TimeInterval",
    "VesselCoverage",
]

CANONICAL_AIS_SCHEMA: list[str] = [
    "mmsi",
    "timestamp",
    "latitude",
    "longitude",
    "sog",
    "cog",
    "heading",
    "nav_status",
    "ship_type",
    "imo",
    "call_sign",
    "name",
    "length",
    "width",
    "draught",
    "report_class",
]

TRACK_COLUMNS = ["mmsi", "timestamp", "latitude", "longitude"]

#: The row order `AISDataLake.ensure_sorted` establishes in each file: by vessel, then time
SORT_COLUMNS = ["mmsi", "timestamp"]

#: Key of a file's Parquet metadata naming the canonical columns its rows are sorted by, comma-separated - written
#: by `AISDataLake.ensure_sorted`, so that `AISDataLake.is_sorted` need not read the rows again
SORTED_BY_KEY = "damast:sorted_by"

#: Rows per row group of a file `AISDataLake.ensure_sorted` writes: a filter on the MMSI of a file sorted by it skips
#: the other row groups, so smaller groups read less for a few vessels
SORTED_ROW_GROUP_SIZE = 131_072

#: Seconds between two progress messages of `AISDataLake.ensure_sorted`
PROGRESS_SECONDS = 30.0

class TimeInterval(BaseModel):
    """The first and last day a source has data for."""

    from_date: dt.date
    to_date: dt.date


class LakeFileChecksum(FileChecksum):
    """A file of a lake as it was read: its source and day, its path relative to the lake, size and SHA-256."""

    source: str
    day: dt.date


class VesselCoverage(BaseModel):
    """The days, and their files, a vessel appears in for one source."""

    source: str
    dates: list[dt.date] = Field(default_factory=list)
    files: list[Path] = Field(default_factory=list)


class SourceMapping(BaseModel):
    """How one source's columns map to the canonical AIS schema."""

    columns: dict[str, str]
    timestamp_format: str | None = None
    # In case a rescaling of values is necessary
    scale: dict[str, float] = Field(default_factory=dict)

    @field_validator("columns", "scale")
    @classmethod
    def _canonical_keys(cls, value: dict) -> dict:
        unknown = sorted(set(value) - set(CANONICAL_AIS_SCHEMA))
        if unknown:
            raise ValueError(f"SourceMapping._canonical_keys: not in the canonical AIS schema: {unknown}")
        return value

    @property
    def missing(self) -> list[str]:
        """The canonical columns this source doesn't map."""
        return [c for c in CANONICAL_AIS_SCHEMA if c not in self.columns]

    @property
    def renames(self) -> dict[str, str]:
        """Compute the mapping from source column to canonical column, for use in `rename`."""
        return {raw: canonical for canonical, raw in self.columns.items()}


class AISDataLake:
    """The files and column mappings of an AIS data lake (see the module docstring).

    Directory listings and the mapping file are read on first use and by
    :meth:`refresh`.
    """

    SOURCE_MAPPING_FILENAME = "source-mapping.yaml"

    SOURCE_DIR_REGEX: re.Pattern = re.compile(r"^source=(?P<source>.+)$")
    DATE_DIR_REGEX: re.Pattern = re.compile(r"^date=(?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2})$")
    YEAR_DIR_REGEX: re.Pattern = re.compile(r"^year=(?P<year>[0-9]{4})$")

    def __init__(self, base_dir: Path | str):
        base_dir = Path(base_dir)
        if not base_dir.is_dir():
            raise FileNotFoundError(f"AISDataLake: no such directory {base_dir}")

        self.base_dir = base_dir

        self._sources: set[str] | None = None
        self._time_intervals: dict[str, TimeInterval] = {}
        self._mappings: dict[str, SourceMapping] = {}

    def refresh(self) -> None:
        """Read the sources, their days and the mapping file again.

        :raises ValueError: if the mapping file is malformed
        """
        self._sources = self.discover_sources()
        self._time_intervals = self.available_timeintervals()
        self._mappings = self._read_mappings()

    def _ensure_loaded(self) -> None:
        if self._sources is None:
            self.refresh()

    def _read_mappings(self) -> dict[str, SourceMapping]:
        mapfile = self.base_dir / self.SOURCE_MAPPING_FILENAME
        if not mapfile.exists():
            logger.warning(f"AISDataLake: no mapping file {mapfile}")
            return {}

        with open(mapfile) as f:
            data = yaml.safe_load(f) or {}

        if not isinstance(data, dict):
            raise ValueError(f"AISDataLake: {mapfile} must map source names to their mappings")

        mappings = {}
        for source, entry in data.items():
            try:
                mapping = SourceMapping.model_validate(entry)
            except ValueError as e:
                raise ValueError(f"AISDataLake: {mapfile}: source {source!r}: {e}") from e

            if mapping.missing:
                logger.warning(f"AISDataLake: {mapfile}: source {source!r} doesn't map {mapping.missing}")
            mappings[str(source)] = mapping
        return mappings

    @property
    def sources(self) -> set[str]:
        self._ensure_loaded()

        assert self._sources is not None
        return self._sources

    @property
    def time_intervals(self) -> dict[str, TimeInterval]:
        """The first and last day of each source with at least one day."""
        self._ensure_loaded()
        return self._time_intervals

    def source_mapping(self, source: str) -> SourceMapping | None:
        """The source's column mapping, None if the mapping file has none."""
        self._ensure_loaded()
        return self._mappings.get(source)

    def get_source_mapping(self, source: str) -> dict[str, str]:
        """Source column -> canonical column.

        :raises ValueError: if the mapping file has no entry for the source
        """
        mapping = self.source_mapping(source)
        if mapping is None:
            raise ValueError(f"AISDataLake.get_source_mapping: could not find {source=} in mapping file")
        return mapping.renames

    def discover_sources(self) -> set[str]:
        sources = set()
        for source_dir in self.base_dir.iterdir():
            m = self.SOURCE_DIR_REGEX.match(source_dir.name)
            if m and source_dir.is_dir():
                sources.add(m.group("source"))
        return sources

    def source_dir(self, source: str) -> Path:
        return self.base_dir / f"source={source}"

    @classmethod
    def is_source_dir(cls, path: Path | str) -> bool:
        """Whether path is one source's directory of a lake: ``source=<name>``."""
        path = Path(path)
        return bool(cls.SOURCE_DIR_REGEX.match(path.name)) and path.is_dir()

    @classmethod
    def is_lake(cls, path: Path | str) -> bool:
        """Whether path is a lake: a directory, not itself a source directory, with at least one source directory."""
        path = Path(path)
        if not path.is_dir() or cls.is_source_dir(path):
            return False

        return any(cls.is_source_dir(child) for child in path.iterdir())

    @classmethod
    def from_folder(cls, path: Path | str) -> tuple[AISDataLake, list[str]]:
        """The lake holding a folder, and the sources of it the folder covers.

        :param path: a lake (any other directory is a lake without sources), or one ``source=<name>``
            directory of a lake, whose parent's mapping file applies
        :return: the lake, and all its sources (sorted) or the source directory's own
        :raises FileNotFoundError: if path is not a directory
        """
        path = Path(path)
        if cls.is_source_dir(path):
            m = cls.SOURCE_DIR_REGEX.match(path.name)
            return cls(path.parent), [m.group("source")]

        lake = cls(path)
        return lake, sorted(lake.sources)

    def misplaced_files(self, source: str) -> list[Path]:
        """Parquet files of a source that :meth:`matching_files` ignores: in the source directory or a year
        directory itself, or in their subdirectories other than days - a day of another year included."""
        _, others = self._day_dirs(source)

        found = []
        for folder in others:
            found.extend(f for f in folder.iterdir() if f.is_file() and f.suffix == ".parquet")
        return sorted(found)

    def _day_dirs(self, source: str) -> tuple[list[tuple[dt.date, Path]], list[Path]]:
        """
        The directories of a source: its days - directly in it or in the year directory of their year - and
        the others, which may hold files but no days.

        :param source: The source
        :return: The days (unsorted), and the other directories: the source's own, its year directories, and
            their subdirectories that are not days
        """
        source_dir = self.source_dir(source)
        if not source_dir.is_dir():
            return [], []

        days = []
        others = [source_dir]
        for entry in source_dir.iterdir():
            if not entry.is_dir():
                continue

            year_match = self.YEAR_DIR_REGEX.match(entry.name)
            if year_match is None:
                self._add_day_dir(entry, year=None, days=days, others=others)
                continue

            others.append(entry)
            for date_dir in entry.iterdir():
                if date_dir.is_dir():
                    self._add_day_dir(date_dir, year=int(year_match.group("year")), days=days, others=others)

        return days, others

    def _add_day_dir(self, folder: Path, year: int | None, days: list[tuple[dt.date, Path]], others: list[Path]):
        """Add folder to days if it is a day (of year, if given), to others otherwise."""
        day = self._day_of(folder)
        if day is None:
            others.append(folder)
        elif year is not None and day.year != year:
            logger.warning(f"AISDataLake: a day not of its year directory: {folder}")
            others.append(folder)
        else:
            days.append((day, folder))

    def _day_of(self, folder: Path) -> dt.date | None:
        """The day of a ``date=<day>`` directory, None for any other directory."""
        m = self.DATE_DIR_REGEX.match(folder.name)
        if m is None:
            return None

        try:
            return dt.date.fromisoformat(m.group("date"))
        except ValueError:
            logger.warning(f"AISDataLake: not a valid day: {folder}")
            return None

    @property
    def mapping_digest(self) -> str:
        """SHA-1 of the mapping file, "" without one: lets a cache of data read
        under one mapping notice that it changed."""
        mapfile = self.base_dir / self.SOURCE_MAPPING_FILENAME
        return hashlib.sha1(mapfile.read_bytes()).hexdigest() if mapfile.is_file() else ""

    def checksums(self, files: Iterable[Path | str], cache_file: Path | str | None = None) -> list[LakeFileChecksum]:
        """The checksums of files of this lake - to record which data a run read.

        :param files: Files of the lake, in ``source=<name>/[year=<year>/]date=<day>`` directories
        :param cache_file: A Parquet file of the files hashed before, e.g. next to an `AISVesselIndex` - an
            unchanged file (same size and modification time) is not hashed again
        :return: Per file its source, day, path relative to the lake, size and SHA-256
        :raises ValueError: if a file is not in a day directory of a source of this lake
        """
        files = [Path(f) for f in files]
        located = [self._locate(file) for file in files]
        checksums = Checksums(base_dir=self.base_dir, cache_file=cache_file).compute(files)

        return [LakeFileChecksum(source=source, day=day, **checksum.model_dump())
                for (source, day), checksum in zip(located, checksums, strict=True)]

    def verify(self, checksums: Iterable[FileChecksum], cache_file: Path | str | None = None) -> list[str]:
        """The files of this lake that are no longer as recorded.

        :param checksums: The recorded checksums, e.g. of :meth:`checksums`
        :param cache_file: A cache of the checksums, as :meth:`checksums` keeps it - an unchanged file (same size
            and modification time) with the recorded SHA-256 is not read again
        :return: A message per file that is missing, or whose size or content changed - empty if all match
        """
        return Checksums(base_dir=self.base_dir, cache_file=cache_file).verify(checksums)

    def _locate(self, file: Path) -> tuple[str, dt.date]:
        """The source and day of a file of this lake, from its ``source=<name>/[year=<year>/]date=<day>``
        directories."""
        day = self._day_of(file.parent)

        source_dir = file.parent.parent
        year_match = self.YEAR_DIR_REGEX.match(source_dir.name)
        if year_match is not None:
            source_dir = source_dir.parent

        source_match = self.SOURCE_DIR_REGEX.match(source_dir.name)
        in_lake = source_dir.parent.resolve() == self.base_dir.resolve()
        of_year = year_match is None or (day is not None and day.year == int(year_match.group("year")))
        if day is None or source_match is None or not in_lake or not of_year:
            raise ValueError(f"AISDataLake: {file} is not in a day directory of a source of {self.base_dir}")

        return source_match.group("source"), day

    @staticmethod
    def file_annotations(file: Path | str) -> dict[str, str] | None:
        """The dataset annotations (e.g. provider, license) a file's damast metadata carries.

        :param file: a Parquet file
        :return: the non-empty annotations as strings, None if the file has no (readable) damast metadata
        """
        raw = (pq.read_metadata(file).metadata or {}).get(DAMAST_METADATA_KEY.encode("utf-8"))
        if raw is None:
            return None

        try:
            metadata = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

        if not isinstance(metadata, dict):
            return None

        annotations = metadata.get("annotations") or {}
        return {str(k): str(v) for k, v in annotations.items() if v not in (None, "")}

    def days(self, source: str) -> list[tuple[dt.date, Path]]:
        """The source's day directories - directly in it or in a year directory - sorted by day.

        A day in both places is listed twice: once per directory.
        """
        days, _ = self._day_dirs(source)
        return sorted(days)

    def available_timeintervals(self) -> dict[str, TimeInterval]:
        """The first and last day of each source; sources without days are left out."""
        intervals = {}
        for source in self.sources:
            days = self.days(source)
            if days:
                intervals[source] = TimeInterval(from_date=days[0][0], to_date=days[-1][0])
        return intervals

    def matching_files(
        self,
        from_time: dt.datetime | dt.date | None = None,
        to_time: dt.datetime | dt.date | None = None,
        sources: Iterable[str] | None = None,
    ) -> Iterator[tuple[str, dt.date, Path]]:
        """(source, day, file) of every Parquet file of the given sources
        (all if None) on the days from from_time to to_time, both included
        (unbounded if None), sorted by source, day and file name."""

        from_day = Time.utc_day(from_time)
        to_day = Time.utc_day(to_time)

        selected = self.sources if sources is None else set(sources) & self.sources
        for source in sorted(selected):
            for day, date_dir in self.days(source):
                if (from_day is not None and day < from_day) or (to_day is not None and day > to_day):
                    continue

                for file in sorted(date_dir.glob("*.parquet")):
                    if file.is_file():
                        yield source, day, file

    def scan_source(self,
                    source: str,
                    files: list[Path],
                    columns: list[str] | None = None,
                    include_file_paths: str | None = None) -> pl.LazyFrame:
        """The files of one source in the canonical schema: renamed, the
        timestamp parsed to a naive UTC datetime and scale applied - as one
        scan of all files, which must share their schema. columns: the
        canonical columns to keep (all mapped ones if None).
        include_file_paths: if given, a column of this name holds each row's
        file, as given.

        :raises ValueError: if the mapping file has no entry for the source
        """
        mapping = self.source_mapping(source)
        if mapping is None:
            raise ValueError(f"AISDataLake: could not find source={source!r} in mapping file")

        wanted = [c for c in (columns or CANONICAL_AIS_SCHEMA) if c in mapping.columns]
        selected = [pl.col(mapping.columns[c]).alias(c) for c in wanted]
        if include_file_paths is not None:
            selected.append(pl.col(include_file_paths))

        lf = pl.scan_parquet(files, include_file_paths=include_file_paths).select(selected)

        if "timestamp" in wanted:
            lf = Time.with_naive_utc(lf, "timestamp", mapping.timestamp_format)

        scaled = [(pl.col(c) * f).alias(c) for c, f in mapping.scale.items() if c in wanted]
        return lf.with_columns(scaled) if scaled else lf

    def _sort_keys(self, source: str, file: Path, by: list[str]) -> list[pl.Expr]:
        """Expressions on a file's raw columns giving the canonical columns' order: the MMSI as
        a number, the timestamp parsed (so formatted strings and UTC offsets order by time)."""
        mapping = self.source_mapping(source)
        if mapping is None:
            raise ValueError(f"AISDataLake: could not find source={source!r} in mapping file")

        missing = [c for c in by if c not in mapping.columns]
        if missing:
            raise ValueError(f"AISDataLake: source={source!r} maps no {missing} to sort by")

        schema = pl.read_parquet_schema(file)
        keys = []
        for i, column in enumerate(by):
            raw = mapping.columns[column]
            if column == "timestamp":
                key = Time.parse_datetime(raw, schema[raw], mapping.timestamp_format)
            elif column == "mmsi":
                key = pl.col(raw).cast(pl.Int64, strict=False)
            else:
                key = pl.col(raw)
            keys.append(key.alias(f"_sort_key_{i}"))
        return keys

    def is_sorted(self, source: str, file: Path, by: list[str] | None = None) -> bool:
        """Whether a file's rows are in order of the canonical columns (nulls last).

        A file `ensure_sorted` wrote says so in its metadata (:data:`SORTED_BY_KEY`) - only the others are read.

        :param source: the file's source, whose mapping gives the columns
        :param file: a Parquet file of the source
        :param by: the canonical columns, default :data:`SORT_COLUMNS`
        :raises ValueError: if the source has no mapping, or it maps not all of by
        """
        by = list(by or SORT_COLUMNS)
        keys = self._sort_keys(source, file, by)
        if self.sorted_by(file) == by:
            return True

        names = [key.meta.output_name() for key in keys]
        frame = pl.scan_parquet(file).select(keys).with_row_index("_row").collect()
        order = frame.sort(names, nulls_last=True, maintain_order=True)["_row"]
        return order.equals(frame["_row"])

    @staticmethod
    def sorted_by(file: Path) -> list[str] | None:
        """The canonical columns a file's metadata says its rows are sorted by (:data:`SORTED_BY_KEY`), if any."""
        value = (pq.read_metadata(file).metadata or {}).get(SORTED_BY_KEY.encode())
        return None if value is None else value.decode().split(",")

    def _sort_file(self, source: str, file: Path, by: list[str]) -> None:
        """Rewrite a file with its rows sorted, in a streaming pass - keeping its columns and key/value metadata
        (e.g. damast's), adding :data:`SORTED_BY_KEY`; replaced only once the sorted file is written."""
        # Polars writes its own arrow schema
        metadata = {
            key.decode(): value.decode()
            for key, value in (pq.read_metadata(file).metadata or {}).items()
            if not key.startswith(b"ARROW:")
        }
        metadata[SORTED_BY_KEY] = ",".join(by)

        # Not *.parquet, so matching_files never picks it up
        staged = file.with_name(f".{file.name}.staged")
        try:
            (
                pl.scan_parquet(file)
                .sort(self._sort_keys(source, file, by), nulls_last=True, maintain_order=True)
                .sink_parquet(staged, metadata=metadata, row_group_size=SORTED_ROW_GROUP_SIZE, engine="streaming")
            )
            os.replace(staged, file)
        finally:
            staged.unlink(missing_ok=True)

    def ensure_sorted(
        self,
        sources: Iterable[str] | None = None,
        from_time: dt.datetime | dt.date | None = None,
        to_time: dt.datetime | dt.date | None = None,
        by: list[str] | None = None,
        dry_run: bool = False,
    ) -> list[Path]:
        """Check each file's row order (see :meth:`is_sorted`) and sort, in place, the files
        out of order. Sources without a mapping are left out with a warning.

        :param sources: the sources to check, all if None
        :param from_time: the first day to check, unbounded if None
        :param to_time: the last day to check, unbounded if None
        :param by: the canonical columns to sort by, default :data:`SORT_COLUMNS`
        :param dry_run: only check, rewrite nothing
        :return: the files that were sorted (with dry_run: that are out of order)
        """
        by = list(by or SORT_COLUMNS)
        selected = self.sources if sources is None else set(sources) & self.sources

        mapped = set()
        for source in sorted(selected):
            if self.source_mapping(source) is None:
                logger.warning(f"AISDataLake.ensure_sorted: no mapping for source={source!r}, left out")
                continue

            mapped.add(source)

        files = list(self.matching_files(from_time=from_time, to_time=to_time, sources=mapped))
        unsorted = []
        started = last_progress = time.perf_counter()
        for number, (source, _, file) in enumerate(files, start=1):
            if not self.is_sorted(source, file, by):
                if not dry_run:
                    self._sort_file(source, file, by)
                    logger.info(f"AISDataLake.ensure_sorted: sorted {file} by {by}")
                unsorted.append(file)

            now = time.perf_counter()
            if now - last_progress >= PROGRESS_SECONDS and number < len(files):
                left = (len(files) - number) * (now - started) / number
                logger.info(f"AISDataLake.ensure_sorted: {number} of {len(files)} files checked, {len(unsorted)}"
                            f" {'out of order' if dry_run else 'sorted'} - about {left / 60:.0f} min left")
                last_progress = now

        return unsorted

    def by_mmsi_quickview(
        self,
        sources: Iterable[str] | None = None,
        from_time: dt.datetime | dt.date | None = None,
        to_time: dt.datetime | dt.date | None = None,
    ) -> dict[int, dict[str, VesselCoverage]]:
        """mmsi -> source -> the days and files the vessel appears in. Scans
        every file on each call; `AISVesselIndex` keeps such an index cached."""
        coverage: dict[int, dict[str, VesselCoverage]] = {}
        for source, day, file in self.matching_files(from_time=from_time, to_time=to_time, sources=sources):
            mmsis = self.scan_source(source, [file], columns=["mmsi"]).unique().collect()["mmsi"]
            for mmsi in mmsis:
                if mmsi is None:
                    continue

                entry = coverage.setdefault(mmsi, {}).setdefault(source, VesselCoverage(source=source))
                if not entry.dates or entry.dates[-1] != day:
                    entry.dates.append(day)
                entry.files.append(file)
        return coverage

    def get_track(
        self,
        mmsi: int,
        from_time: dt.datetime | None = None,
        to_time: dt.datetime | None = None,
        sources: Iterable[str] | None = None,
        columns: list[str] | None = None,
    ) -> pl.DataFrame:
        """The vessel's reports from all (or the given) sources between
        from_time and to_time (both included; aware times are converted to
        UTC), sorted by time, with a `source` column. columns: the canonical
        columns (default: mmsi, timestamp, latitude, longitude)."""
        columns = list(columns or TRACK_COLUMNS)
        for required in ("mmsi", "timestamp"):
            if required not in columns:
                columns.append(required)

        files: dict[str, list[Path]] = {}
        for source, _, file in self.matching_files(from_time=from_time, to_time=to_time, sources=sources):
            files.setdefault(source, []).append(file)

        frames = []
        for source, source_files in files.items():
            lf = self.scan_source(source, source_files, columns).filter(pl.col("mmsi") == mmsi)
            if from_time is not None:
                lf = lf.filter(pl.col("timestamp") >= Time.naive_utc(from_time))
            if to_time is not None:
                lf = lf.filter(pl.col("timestamp") <= Time.naive_utc(to_time))
            frames.append(lf.with_columns(pl.lit(source).alias("source")))

        if not frames:
            return pl.DataFrame(schema={"mmsi": pl.Int64, "timestamp": pl.Datetime("us"), "source": pl.String})
        return pl.concat(frames, how="diagonal_relaxed").sort("timestamp").collect(engine="streaming")

