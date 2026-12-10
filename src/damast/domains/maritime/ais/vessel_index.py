"""An index of an `AISDataLake`: one row per source, MMSI and day, summarising the vessel's
reports in that day's file, kept as Parquet in a cache directory and refreshed incrementally.

Per vessel-day (`VesselDay.SCHEMA`): its row count, the bounding box of its valid
positions and the HEALPix cells they fall in (see `HealpixCoverage`),
with their counts, its first report (position and course, from the first row in file order with a
valid position and course, else the first with a valid position), the file row of that report
as a sample, and its most common name, ship type, navigational status, call sign and IMO number,
decoded to AIS codes (see `AISDecoder`).

A refresh reads only new files and those whose size or modification time changed; all of them
when the lake's mapping file or the index layout (`AISVesselIndex.VERSION`) changed.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from damast.domains.maritime.ais.catalog import AISDataLake
from damast.domains.maritime.ais.decoding import AISDecoder
from damast.domains.maritime.ais.healpix_cover import HealpixCoverage

logger = logging.getLogger(__name__)

__all__ = [
    "AISVesselIndex",
    "IndexEstimate",
    "RefreshStats",
    "SourceSummary",
    "VesselDay",
    "VesselSelection",
]


class VesselDay:
    """The rows of the index, one per source, MMSI and day (see the module docstring): their
    schema, how a day's file becomes rows, and the area queries on a frame of them.
    """

    #: The columns of a vessel-day
    SCHEMA = pl.Schema(
        {
            "source": pl.String,
            "day": pl.Date,
            # The day's file, its size and modification time
            "file": pl.String,
            "size": pl.Int64,
            "mtime_ns": pl.Int64,
            "mmsi": pl.Int64,
            "n_rows": pl.Int64,
            "min_lat": pl.Float64,
            "max_lat": pl.Float64,
            "min_lon": pl.Float64,
            "max_lon": pl.Float64,
            "first_lat": pl.Float64,
            "first_lon": pl.Float64,
            "first_course": pl.Float64,
            # The file row (0-based) of the first report, else of the vessel's first row
            "sample_row": pl.Int64,
            "name": pl.String,
            "ship_type": pl.Int32,
            "nav_status": pl.Int32,
            "call_sign": pl.String,
            "imo": pl.Int64,
            # HEALPix cells (HealpixCoverage.CELL_DEPTH) of the day's valid positions, sorted,
            # and the positions in each
            "cells": pl.List(pl.UInt64),
            "cell_rows": pl.List(pl.UInt32),
        }
    )

    #: The static columns: decoder, "not available" value and type
    STATIC_COLUMNS = {
        "name": (AISDecoder.clean_text, None, pl.String),
        "ship_type": (AISDecoder.ship_type, AISDecoder.SHIP_TYPE_NOT_AVAILABLE, pl.Int32),
        "nav_status": (AISDecoder.nav_status, AISDecoder.NAV_STATUS_NOT_AVAILABLE, pl.Int32),
        "call_sign": (AISDecoder.clean_text, None, pl.String),
        "imo": (AISDecoder.imo, None, pl.Int64),
    }

    #: The course columns, most trusted first: the bow's heading, then the course over ground
    COURSE_COLUMNS = ("heading", "cog")

    REQUIRED_COLUMNS = ("mmsi", "latitude", "longitude")

    #: A vessel's ship type: its most common known one over its days, None if there is none
    SHIP_TYPE = (
        pl.col("ship_type")
        .filter(pl.col("ship_type").is_not_null() & (pl.col("ship_type") != AISDecoder.SHIP_TYPE_NOT_AVAILABLE))
        .mode()
        .min()
    )

    @classmethod
    def from_file(cls, lake: AISDataLake, source: str, day: dt.date, file: Path) -> pl.DataFrame:
        """One day's file of a source as vessel-days (:attr:`SCHEMA`), one per MMSI.

        :param lake: the lake holding the file
        :param source: the file's source, whose mapping gives its columns
        :param day: the file's day
        :param file: the Parquet file
        :return: the vessel-days, sorted by MMSI
        :raises ValueError: if the source has no mapping, or it maps no MMSI or position column
        """
        mapping = lake.source_mapping(source)
        if mapping is None:
            raise ValueError(f"VesselDay.from_file: could not find source={source!r} in mapping file")

        missing = [c for c in cls.REQUIRED_COLUMNS if c not in mapping.columns]
        if missing:
            raise ValueError(f"VesselDay.from_file: source={source!r} maps no {missing}")

        courses = [c for c in cls.COURSE_COLUMNS if c in mapping.columns]
        statics = [c for c in cls.STATIC_COLUMNS if c in mapping.columns]
        columns = [*cls.REQUIRED_COLUMNS, *courses, *statics]

        reports = (
            lake.scan_source(source, [file], columns=columns)
            .with_row_index("row")
            .with_columns(
                pl.col("mmsi").cast(pl.Int64, strict=False),
                pl.col("latitude").cast(pl.Float64, strict=False),
                pl.col("longitude").cast(pl.Float64, strict=False),
            )
            .with_columns(
                valid=AISDecoder.valid_position(),
                course=AISDecoder.course_degrees(*courses),
            )
            .filter(pl.col("mmsi").is_not_null())
            .collect()
        )

        valid_rows = reports.filter(pl.col("valid"))
        cell_ids = HealpixCoverage.cell_ids(valid_rows["latitude"].to_numpy(), valid_rows["longitude"].to_numpy())
        cells = (
            valid_rows.select(
                "mmsi",
                pl.Series("cell", cell_ids),
            )
            .group_by("mmsi", "cell")
            .len()
            .sort("mmsi", "cell")
            .group_by("mmsi", maintain_order=True)
            .agg(
                cells=pl.col("cell"),
                cell_rows=pl.col("len").cast(pl.UInt32),
            )
        )

        valid = pl.col("valid")
        with_course = valid & pl.col("course").is_not_null()
        vessels = reports.group_by("mmsi").agg(
            n_rows=pl.len(),
            min_lat=pl.col("latitude").filter(valid).min(),
            max_lat=pl.col("latitude").filter(valid).max(),
            min_lon=pl.col("longitude").filter(valid).min(),
            max_lon=pl.col("longitude").filter(valid).max(),
            first_lat=pl.coalesce(
                pl.col("latitude").filter(with_course).first(),
                pl.col("latitude").filter(valid).first(),
            ),
            first_lon=pl.coalesce(
                pl.col("longitude").filter(with_course).first(),
                pl.col("longitude").filter(valid).first(),
            ),
            first_course=pl.col("course").filter(with_course).first(),
            sample_row=pl.coalesce(
                pl.col("row").filter(with_course).first(),
                pl.col("row").filter(valid).first(),
                pl.col("row").first(),
            ),
        )

        vessels = vessels.join(cells, on="mmsi", how="left")
        for column in statics:
            decode, unavailable, dtype = cls.STATIC_COLUMNS[column]
            counts = reports.group_by("mmsi", column).len()
            vessels = vessels.join(
                AISDecoder.most_common(counts, "mmsi", column, decode, unavailable, dtype),
                on="mmsi",
                how="left",
            )

        stat = file.stat()
        vessels = vessels.with_columns(
            source=pl.lit(source),
            day=pl.lit(day, dtype=pl.Date),
            file=pl.lit(str(file)),
            size=pl.lit(stat.st_size),
            mtime_ns=pl.lit(stat.st_mtime_ns),
        )
        return cls.conform(vessels).sort("mmsi")

    @classmethod
    def conform(cls, frame: pl.DataFrame) -> pl.DataFrame:
        """The frame in :attr:`SCHEMA`: columns it lacks as nulls, in order and type."""
        return frame.select(
            (pl.col(name) if name in frame.columns else pl.lit(None)).cast(dtype).alias(name)
            for name, dtype in cls.SCHEMA.items()
        )

    @staticmethod
    def overlaps(bbox: tuple[float, float, float, float]) -> pl.Expr:
        """Whether a vessel-day's bounding box overlaps a box, which may cross the antimeridian."""
        min_lon, min_lat, max_lon, max_lat = bbox
        lat = (pl.col("max_lat") >= min_lat) & (pl.col("min_lat") <= max_lat)
        if min_lon > max_lon:
            return lat & ((pl.col("max_lon") >= min_lon) | (pl.col("min_lon") <= max_lon))

        return lat & (pl.col("max_lon") >= min_lon) & (pl.col("min_lon") <= max_lon)

    @staticmethod
    def area_rows(frame: pl.DataFrame, bbox: tuple[float, float, float, float]) -> pl.Series:
        """Each vessel-day's positions in the HEALPix cells touching a box (see
        `HealpixCoverage.area_ranges`): an upper bound of its positions in the box, off by the
        cells on its edge.

        :param frame: vessel-days (:attr:`SCHEMA`)
        :param bbox: (min_lon, min_lat, max_lon, max_lat); ``min_lon > max_lon`` crosses the antimeridian
        :return: one count per row, null for rows without cells (no valid position)
        """
        lo, hi = HealpixCoverage.area_ranges(bbox)
        exploded = (
            frame.select(pl.int_range(pl.len()).alias("_row"), "cells", "cell_rows")
            .explode("cells", "cell_rows")
            .drop_nulls("cells")
        )
        inside = exploded.filter(pl.Series(HealpixCoverage.in_ranges(exploded["cells"].to_numpy(), lo, hi)))
        counts = inside.group_by("_row").agg(pl.col("cell_rows").cast(pl.Int64).sum())

        rows = pl.DataFrame({"_row": np.arange(frame.height), "_has_cells": frame["cells"].is_not_null()})
        rows = rows.with_columns(pl.col("_row").cast(counts.schema["_row"])).join(counts, on="_row", how="left")
        return rows.select(
            pl.when(pl.col("_has_cells")).then(pl.col("cell_rows").fill_null(0)).alias("area_rows")
        ).to_series()


class RefreshStats(BaseModel):
    """What a refresh did: daily files found, read, removed since the last refresh, and the
    misplaced Parquet files (see `AISDataLake.misplaced_files`) left out."""

    files: int
    read: int
    removed: int
    skipped: int
    seconds: float


class SourceSummary(BaseModel):
    """One source of the index."""

    name: str
    n_files: int
    n_mmsis: int
    n_rows: int
    first_day: dt.date
    last_day: dt.date
    # The dataset annotations of its first file, see `AISDataLake.file_annotations`
    annotations: dict[str, str] = Field(default_factory=dict)


class IndexEstimate(BaseModel):
    """What a selection loads: files, rows and MMSIs, and (files, rows) per source."""

    n_files: int
    n_rows: int
    n_mmsis: int
    per_source: dict[str, tuple[int, int]] = Field(default_factory=dict)


class VesselSelection(BaseModel):
    """Which vessel-days of the index to select; None means no restriction.

    The area (bbox: min_lon, min_lat, max_lon, max_lat; min_lon > max_lon crosses the
    antimeridian) selects the vessel-days with a position in a HEALPix cell touching it (see
    `VesselDay.area_rows`), and those without valid positions, which can't be ruled out. Ship types
    select whole vessels (by `VesselDay.SHIP_TYPE`, -1 for unknown), navigational statuses single
    days (-1 for none).
    """

    model_config = ConfigDict(frozen=True)

    sources: tuple[str, ...] | None = None
    mmsis: tuple[int, ...] | None = None
    date_from: dt.date | None = None
    date_to: dt.date | None = None
    bbox: tuple[float, float, float, float] | None = None
    # Vessel name or MMSI substring, ignoring case
    search: str | None = None
    ship_types: tuple[int, ...] | None = None
    nav_statuses: tuple[int, ...] | None = None
    # Only MMSIs present in at least this many sources, within the other conditions
    min_sources: int = 1

    def apply(self, frame: pl.DataFrame) -> pl.DataFrame:
        """The index rows of frame that match the selection."""
        lf = frame.lazy()
        if self.sources is not None:
            lf = lf.filter(pl.col("source").is_in(self.sources))

        if self.mmsis is not None:
            lf = lf.filter(pl.col("mmsi").is_in(self.mmsis))

        if self.date_from is not None:
            lf = lf.filter(pl.col("day") >= self.date_from)

        if self.date_to is not None:
            lf = lf.filter(pl.col("day") <= self.date_to)

        if self.bbox is not None:
            # The bounding box first (cheap), then the cells of the rows left
            candidates = lf.filter(pl.col("min_lat").is_null() | VesselDay.overlaps(self.bbox)).collect()
            in_area = VesselDay.area_rows(candidates, self.bbox)
            lf = candidates.filter(in_area.is_null() | (in_area > 0)).lazy()

        if self.search:
            needle = self.search.lower()
            found = (
                frame.lazy()
                .filter(
                    pl.col("mmsi").cast(pl.String).str.contains(needle, literal=True)
                    | pl.col("name").str.to_lowercase().str.contains(needle, literal=True)
                )
                .select("mmsi")
                .unique()
            )
            lf = lf.join(found, on="mmsi", how="semi")

        if self.ship_types is not None:
            vessels = (
                frame.lazy()
                .group_by("mmsi")
                .agg(ship_type=VesselDay.SHIP_TYPE.fill_null(-1))
                .filter(pl.col("ship_type").is_in(self.ship_types))
                .select("mmsi")
            )
            lf = lf.join(vessels, on="mmsi", how="semi")

        if self.nav_statuses is not None:
            lf = lf.filter(pl.col("nav_status").fill_null(-1).is_in(self.nav_statuses))

        if self.min_sources > 1:
            # Counted within the other conditions: "in both sources" means both have data in
            # the selected days and area
            selected = lf.collect()
            enough = (
                selected.group_by("mmsi")
                .agg(pl.col("source").n_unique())
                .filter(pl.col("source") >= self.min_sources)
                .select("mmsi")
            )
            return selected.join(enough, on="mmsi", how="semi")

        return lf.collect()


class AISVesselIndex:
    """The vessel-day index of an `AISDataLake` (see the module docstring).

    Empty until the first :meth:`refresh`.
    """

    #: Bumped when `VesselDay.SCHEMA` or how it is computed changes, so an old cache is rebuilt
    VERSION = 2

    INDEX_FILENAME = "vessel-index.parquet"

    #: Seconds between two progress messages of :meth:`refresh`
    PROGRESS_SECONDS = 30.0

    META_FILENAME = "vessel-index.json"

    def __init__(self, lake: AISDataLake, cache_dir: Path | str, sources: Iterable[str] | None = None):
        """
        :param lake: the lake to index
        :param cache_dir: directory to keep the index in, one per lake (and sources)
        :param sources: the sources to index, all if None (see `AISDataLake.from_folder`)
        """
        self.lake = lake
        self.cache_dir = Path(cache_dir)
        self.selected_sources: tuple[str, ...] | None = None if sources is None else tuple(sorted(sources))
        self.last_refresh: RefreshStats | None = None
        self._frame = pl.DataFrame(schema=VesselDay.SCHEMA)

    @property
    def index_path(self) -> Path:
        return self.cache_dir / self.INDEX_FILENAME

    @property
    def frame(self) -> pl.DataFrame:
        """All index rows (`VesselDay.SCHEMA`), sorted by source, MMSI and day."""
        return self._frame

    # --- building -----------------------------------------------------------

    def refresh(self, checkpoint_seconds: float | None = None) -> RefreshStats:
        """Rescan the lake, read new or changed files and save the index.

        Logs its progress every :attr:`PROGRESS_SECONDS` while it reads files.

        :param checkpoint_seconds: If given, the index is also saved at most this often while files are read - so
            that a refresh that is stopped, e.g. at a job's time limit, continues from there: the next refresh
            reads only the files not saved yet
        :raises ValueError: if the lake's mapping file is malformed
        """
        started = time.perf_counter()
        self.lake.refresh()

        sources = self._indexable_sources()
        found = []
        for source, day, file in self.lake.matching_files(sources=sources):
            stat = file.stat()
            found.append((source, day, file, stat.st_size, stat.st_mtime_ns))

        cached = self._load_cached()
        known = {
            file: (size, mtime_ns)
            for file, size, mtime_ns in cached.select("file", "size", "mtime_ns").unique().iter_rows()
        }

        unchanged = [str(f[2]) for f in found if known.get(str(f[2])) == (f[3], f[4])]
        to_read = [f for f in found if known.get(str(f[2])) != (f[3], f[4])]

        if to_read:
            logger.info(f"AISVesselIndex: {self.lake.base_dir}: {len(to_read)} of {len(found)} files to read")

        frames = [cached.filter(pl.col("file").is_in(unchanged))]
        reading = time.perf_counter()
        last_progress = last_checkpoint = reading
        for number, (source, day, file, _, _) in enumerate(to_read, start=1):
            try:
                frames.append(VesselDay.from_file(self.lake, source, day, file))
            except Exception as e:  # A corrupt or half-written file must not stop the index
                logger.warning(f"AISVesselIndex: skipping {file}: {e}")

            now = time.perf_counter()
            if now - last_progress >= self.PROGRESS_SECONDS and number < len(to_read):
                left = (len(to_read) - number) * (now - reading) / number
                logger.info(f"AISVesselIndex: {number} of {len(to_read)} files read, up to {source} {day}"
                            f" - about {left / 60:.0f} min left")
                last_progress = now

            if checkpoint_seconds is not None and now - last_checkpoint >= checkpoint_seconds:
                frames = [pl.concat(frames)]
                self._frame = frames[0].sort("source", "mmsi", "day")
                self._save()
                last_checkpoint = time.perf_counter()

        self._frame = pl.concat(frames).sort("source", "mmsi", "day")

        removed = len(known.keys() - {str(f[2]) for f in found})
        if to_read or removed or not self.index_path.is_file():
            self._save()

        skipped = sum(len(self.lake.misplaced_files(source)) for source in sources)
        stats = RefreshStats(
            files=len(found),
            read=len(to_read),
            removed=removed,
            skipped=skipped,
            seconds=time.perf_counter() - started,
        )
        self.last_refresh = stats
        logger.info(
            f"AISVesselIndex: {self.lake.base_dir}: {stats.files} files"
            f" ({stats.read} read, {stats.removed} removed, {stats.skipped} misplaced) in {stats.seconds:.1f} s"
        )
        return stats

    def _indexable_sources(self) -> list[str]:
        """The selected sources with a mapping; the others are left out with a warning."""
        selected = self.lake.sources if self.selected_sources is None else set(self.selected_sources)
        sources = []
        for source in sorted(selected & self.lake.sources):
            if self.lake.source_mapping(source) is None:
                logger.warning(f"AISVesselIndex: no mapping for source={source!r}, its files are left out")
                continue

            sources.append(source)
        return sources

    def _meta(self) -> dict:
        return {
            "version": self.VERSION,
            "base_dir": str(self.lake.base_dir.resolve()),
            "sources": self.selected_sources,
            "mapping": self.lake.mapping_digest,
        }

    def _load_cached(self) -> pl.DataFrame:
        """The saved index; empty if there is none, or it was built under another
        version, lake, source selection or mapping file."""
        empty = pl.DataFrame(schema=VesselDay.SCHEMA)
        try:
            meta = json.loads((self.cache_dir / self.META_FILENAME).read_text())
            if meta != json.loads(json.dumps(self._meta())):
                return empty

            cached = pl.read_parquet(self.index_path)
        except (OSError, ValueError, pl.exceptions.PolarsError):
            return empty

        return cached if cached.schema == VesselDay.SCHEMA else empty

    def _save(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        staged = self.index_path.with_suffix(".staged")
        self._frame.write_parquet(staged)
        os.replace(staged, self.index_path)
        (self.cache_dir / self.META_FILENAME).write_text(json.dumps(self._meta()))

    # --- queries ------------------------------------------------------------

    def sources(self) -> list[SourceSummary]:
        """A summary of each indexed source, sorted by name."""
        rows = (
            self._frame.group_by("source")
            .agg(
                n_files=pl.col("file").n_unique(),
                n_mmsis=pl.col("mmsi").n_unique(),
                n_rows=pl.col("n_rows").sum(),
                first_day=pl.col("day").min(),
                last_day=pl.col("day").max(),
                first_file=pl.col("file").min(),
            )
            .sort("source")
        )
        return [
            SourceSummary(
                name=row["source"],
                n_files=row["n_files"],
                n_mmsis=row["n_mmsis"],
                n_rows=row["n_rows"],
                first_day=row["first_day"],
                last_day=row["last_day"],
                annotations=AISDataLake.file_annotations(row["first_file"]) or {},
            )
            for row in rows.iter_rows(named=True)
        ]

    def summary(self) -> dict[str, object]:
        """Files, MMSIs and rows of the whole index, its first and last day, and its bounding
        box (min_lon, min_lat, max_lon, max_lat; None without valid positions)."""
        row = self._frame.select(
            n_files=pl.col("file").n_unique(),
            n_mmsis=pl.col("mmsi").n_unique(),
            n_rows=pl.col("n_rows").sum(),
            first_day=pl.col("day").min(),
            last_day=pl.col("day").max(),
            min_lon=pl.col("min_lon").min(),
            min_lat=pl.col("min_lat").min(),
            max_lon=pl.col("max_lon").max(),
            max_lat=pl.col("max_lat").max(),
        ).row(0, named=True)

        bbox = None if row["min_lon"] is None else (row["min_lon"], row["min_lat"], row["max_lon"], row["max_lat"])
        return {
            "n_files": row["n_files"],
            "n_mmsis": row["n_mmsis"],
            "n_rows": row["n_rows"],
            "first_day": row["first_day"],
            "last_day": row["last_day"],
            "bbox": bbox,
        }

    def vessels(self, selection: VesselSelection | None = None) -> pl.DataFrame:
        """One row per MMSI matching the selection, the most reports first: its name, ship
        type (`VesselDay.SHIP_TYPE`), navigational status on its last day with one, call sign,
        IMO, sources, numbers of sources, days and rows, first and last day and bounding box."""
        selected = (selection or VesselSelection()).apply(self._frame).sort("day")
        return (
            selected.group_by("mmsi")
            .agg(
                name=pl.col("name").drop_nulls().first(),
                ship_type=VesselDay.SHIP_TYPE,
                nav_status=pl.col("nav_status").drop_nulls().last(),
                call_sign=pl.col("call_sign").drop_nulls().first(),
                imo=pl.col("imo").drop_nulls().first(),
                sources=pl.col("source").unique().sort(),
                n_sources=pl.col("source").n_unique(),
                n_days=pl.col("day").n_unique(),
                n_rows=pl.col("n_rows").sum(),
                first_day=pl.col("day").min(),
                last_day=pl.col("day").max(),
                min_lon=pl.col("min_lon").min(),
                min_lat=pl.col("min_lat").min(),
                max_lon=pl.col("max_lon").max(),
                max_lat=pl.col("max_lat").max(),
            )
            .sort(["n_rows", "mmsi"], descending=[True, False])
        )

    def coverage(self, selection: VesselSelection | None = None) -> pl.DataFrame:
        """Rows and MMSIs per day and source of the selection, ignoring its dates, so it shows
        what can be selected: columns day, source, n_rows, n_mmsis."""
        undated = (selection or VesselSelection()).model_copy(update={"date_from": None, "date_to": None})
        return (
            undated.apply(self._frame)
            .group_by("day", "source")
            .agg(
                n_rows=pl.col("n_rows").sum(),
                n_mmsis=pl.col("mmsi").n_unique(),
            )
            .sort("day", "source")
        )

    def estimate(self, selection: VesselSelection | None = None) -> IndexEstimate:
        """Files, rows and MMSIs the selection loads. With an area, rows count only the positions in
        the cells touching it (see `VesselDay.area_rows`): an upper bound, off by the cells on its edge; whole
        vessel-days for those without cells."""
        selection = selection or VesselSelection()
        selected = selection.apply(self._frame)
        if selection.bbox is not None:
            selected = selected.with_columns(VesselDay.area_rows(selected, selection.bbox)).with_columns(
                n_rows=pl.coalesce("area_rows", "n_rows")
            )

        per_source = {
            source: (n_files, n_rows)
            for source, n_files, n_rows in selected.group_by("source")
            .agg(pl.col("file").n_unique(), pl.col("n_rows").sum())
            .iter_rows()
        }
        return IndexEstimate(
            n_files=sum(n_files for n_files, _ in per_source.values()),
            n_rows=sum(n_rows for _, n_rows in per_source.values()),
            n_mmsis=selected["mmsi"].n_unique(),
            per_source=per_source,
        )

    def resolve(self, selection: VesselSelection | None = None) -> dict[str, list[tuple[Path, int]]]:
        """What to read for the selection, per source (sorted): each vessel-day's file and
        MMSI, sorted by MMSI and day."""
        selected = (selection or VesselSelection()).apply(self._frame).sort("source", "mmsi", "day")
        parts: dict[str, list[tuple[Path, int]]] = {}
        for source, file, mmsi in selected.select("source", "file", "mmsi").iter_rows():
            parts.setdefault(source, []).append((Path(file), mmsi))
        return parts
