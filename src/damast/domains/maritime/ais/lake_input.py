"""
A selection of an `AISDataLake` as the data of an experiment - referenced, not copied.

`AISLakeInput.from_lake` takes the files of sources and days directly from the lake's directories - optionally
only some vessels, and only the rows a filter keeps. It needs no index: the filters are applied lazily, and
polars skips the row groups they rule out (for vessels: in files sorted by MMSI, see
`AISDataLake.ensure_sorted`, of sources whose ``timestamp_format`` is mapped). The files are read one scan
each, or up to `AISLakeInput.FILES_PER_SCAN` of a source in one - see DESIGN.md, "Reading a lake input". `AISLakeInput.from_selection` resolves a `VesselSelection` with an
`AISVesselIndex` instead - for selections by an attribute of a vessel, e.g. its ship type or an area.

Either records each file's checksum, the lake's mapping digest and each source's dataset annotations (e.g.
provider and licence). An experiment stores that description in its report; reading it again first checks that
the mapping and the files are unchanged.

``from_lake(..., resolve=False)`` gives the selection only - the lake, sources, days and filter - which takes its
files when it is first read (:meth:`AISLakeInput.resolve`): what an experiment's specification states, while its
report records the files the run read.

Example::

    lake = AISDataLake("/data/ais")
    data = AISLakeInput.from_lake(lake, sources=["aisdk"], date_from=dt.date(2024, 1, 1),
                                  date_to=dt.date(2024, 1, 31), where="sog > 0.5")
    experiment = Experiment(learning_task=task, input_data=data)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, ClassVar

import datetime as dt
from collections.abc import Iterable

import polars as pl

from damast.core.data_input import DataInput, FileInput
from damast.core.dataframe import AnnotatedDataFrame
from damast.core.metadata import DataSpecification, MetaData
from damast.domains.maritime.ais.catalog import SORT_COLUMNS, AISDataLake, LakeFileChecksum
from damast.domains.maritime.ais.decoding import AISDecoder
from damast.domains.maritime.ais.vessel_index import AISVesselIndex, VesselSelection

logger = logging.getLogger(__name__)

__all__ = [
    "AISLakeInput",
]


class AISLakeInput(DataInput):
    """
    The vessels a selection picks from an `AISDataLake`, in the canonical schema with a ``source`` column,
    sorted by MMSI and time - coded columns reported as text decoded to their codes (`AISDecoder.with_codes`).

    Built by :meth:`from_lake` or :meth:`from_selection`; the arguments are those a report recorded - or, without
    ``files``, those of a selection to resolve (:meth:`resolve`).

    :param lake: Base directory of the lake
    :param selection: The selection, as the `VesselSelection` or its fields
    :param files: The files to read, with their checksums - None to take them from the lake when first read, see
        :meth:`resolve`
    :param mmsis: Per file (its path relative to the lake) the vessels to read from it - a file not listed
        is read in full
    :param columns: The canonical columns to read, all mapped ones if None
    :param where: A filter of the rows, as a polars SQL expression over the canonical columns and ``source``,
        e.g. ``"sog > 0.5 AND nav_status <> 1"``
    :param mapping_digest: The lake's `AISDataLake.mapping_digest` when the files were recorded
    :param annotations: Per source the dataset annotations of its files, e.g. provider and licence
    :param verify: Whether a changed file or mapping is an error; if not, it is logged and listed in
        :attr:`mismatches`
    :param mismatches: The mismatches a report recorded - replaced by those of the next :meth:`load`
    :param cache_file: The cache of the checksums, local to a machine - :meth:`load` reads only the files it
        does not cover, or that changed since, to verify them; None to read every file
    """

    #: Fields of a selection only an index can resolve - see :meth:`from_selection`
    INDEX_FIELDS: ClassVar[tuple[str, ...]] = (
        "bbox",
        "search",
        "ship_types",
        "nav_statuses",
        "min_sources",
    )

    #: Name of the checksum cache :meth:`from_selection` keeps next to the index
    CHECKSUM_CACHE_FILENAME: ClassVar[str] = "checksums.parquet"

    #: Column of the file a row was read from, while a scan of several files filters each by its own vessels
    FILE_COLUMN: ClassVar[str] = "__file"

    #: Most files one scan reads - more give fewer scans in a plan, e.g. should polars run out of threads for one
    #: per file, but take memory: about 0.5 GB per further file of a scan of the test lake (see DESIGN.md)
    FILES_PER_SCAN: ClassVar[int] = 1

    #: Units of the canonical columns, which the metadata of :meth:`load` declares
    UNITS: ClassVar[dict[str, str]] = {
        "latitude": "deg",
        "longitude": "deg",
        "cog": "deg",
        "heading": "deg",
    }

    lake: Path
    selection: VesselSelection
    checksums: list[LakeFileChecksum] | None
    mmsis: dict[str, list[int]]
    columns: list[str] | None
    where: str | None
    mapping_digest: str
    annotations: dict[str, dict[str, str]]
    verify: bool
    mismatches: list[str]
    cache_file: Path | None

    def __init__(self,
                 lake: str | Path,
                 selection: VesselSelection | dict[str, Any],
                 files: list[LakeFileChecksum | dict[str, Any]] | None = None,
                 mmsis: dict[str, list[int]] | None = None,
                 columns: list[str] | None = None,
                 where: str | None = None,
                 mapping_digest: str = "",
                 annotations: dict[str, dict[str, str]] | None = None,
                 verify: bool = True,
                 mismatches: list[str] | None = None,
                 cache_file: str | Path | None = None):
        self.lake = Path(lake)
        self.selection = VesselSelection.model_validate(selection)
        self.checksums = None if files is None else [LakeFileChecksum.model_validate(f) for f in files]
        self.mmsis = {path: list(values) for path, values in (mmsis or {}).items()}
        self.columns = None if columns is None else list(columns)
        self.where = where
        if where is not None:
            # a syntax error shows now, not when the data is read
            pl.sql_expr(where)
        self.mapping_digest = mapping_digest
        self.annotations = dict(annotations or {})
        self.verify = verify
        self.mismatches = list(mismatches or [])
        self.cache_file = None if cache_file is None else Path(cache_file)

    @classmethod
    def from_lake(cls,
                  lake: AISDataLake,
                  sources: Iterable[str] | None = None,
                  date_from: dt.date | None = None,
                  date_to: dt.date | None = None,
                  mmsis: Iterable[int] | None = None,
                  where: str | None = None,
                  columns: list[str] | None = None,
                  cache_file: Path | str | None = None,
                  verify: bool = True,
                  resolve: bool = True) -> AISLakeInput:
        """
        The input of sources and days of a lake - without an index: the files come from the lake's directories,
        the vessels and the filter are applied when the data is read.

        :param lake: The lake
        :param sources: The sources, all if None
        :param date_from: The first day, unbounded if None
        :param date_to: The last day, unbounded if None
        :param mmsis: The vessels to read, all if None
        :param where: See :class:`AISLakeInput`
        :param columns: The canonical columns to read, all mapped ones if None
        :param cache_file: Cache of the checksums - to record them and later to verify them; none if None
        :param verify: See :class:`AISLakeInput`
        :param resolve: Whether to take the files and their checksums now - otherwise when first read, see
            :meth:`resolve`
        :return: The input
        :raise ValueError: If no file is in the sources and days
        """
        selection = VesselSelection(sources=None if sources is None else tuple(sorted(sources)),
                                    mmsis=None if mmsis is None else tuple(sorted(mmsis)),
                                    date_from=date_from,
                                    date_to=date_to)
        data_input = cls(lake=lake.base_dir,
                         selection=selection,
                         columns=columns,
                         where=where,
                         verify=verify,
                         cache_file=cache_file)

        return data_input.resolve() if resolve else data_input

    @property
    def resolved(self) -> bool:
        """Whether the files to read are known - otherwise :meth:`resolve` takes them from the lake."""
        return self.checksums is not None

    def resolve(self) -> AISLakeInput:
        """
        Take the files of the selection's sources and days from the lake, with their checksums, the lake's mapping
        digest and the sources' annotations - unless they are known.

        :return: This input
        :raise ValueError: If the selection needs an index (:attr:`INDEX_FIELDS`), or no file is in its sources
            and days
        """
        if self.resolved:
            return self

        needs_index = [name for name in self.INDEX_FIELDS
                       if getattr(self.selection, name) != VesselSelection.model_fields[name].default]
        if needs_index:
            raise ValueError(f"{self.__class__.__name__}.resolve: the selection's {needs_index} need an index - see"
                             f" AISLakeInput.from_selection")

        lake = AISDataLake(self.lake)
        selection = self.selection
        logger.info(f"{self.__class__.__name__}.resolve: {self.lake} sources={selection.sources}"
                    f" date_from={selection.date_from} date_to={selection.date_to}")

        files = [file for _, _, file in lake.matching_files(selection.date_from, selection.date_to,
                                                            sources=selection.sources)]
        if not files:
            raise ValueError(f"{self.__class__.__name__}.resolve: no file of {list(selection.sources or lake.sources)}"
                             f" from {selection.date_from} to {selection.date_to} in {lake.base_dir}")

        logger.info(f"{self.__class__.__name__}.resolve: {len(files)} matching files")

        self.checksums = lake.checksums(files, cache_file=self.cache_file)
        self.annotations = self.source_annotations(lake, files, self.checksums)
        self.mapping_digest = lake.mapping_digest

        return self

    @classmethod
    def source_annotations(cls,
                           lake: AISDataLake,
                           files: list[Path],
                           checksums: list[LakeFileChecksum]) -> dict[str, dict[str, str]]:
        """Per source the dataset annotations of its first file, e.g. provider and licence."""
        first_file = {}
        for file, checksum in zip(files, checksums, strict=True):
            first_file.setdefault(checksum.source, file)

        return {source: lake.file_annotations(file) or {} for source, file in sorted(first_file.items())}

    @classmethod
    def from_selection(cls,
                       index: AISVesselIndex,
                       selection: VesselSelection | None = None,
                       columns: list[str] | None = None,
                       cache_file: Path | str | None = None,
                       verify: bool = True) -> AISLakeInput:
        """
        The input of a selection: its files with their checksums, and the vessels to read from each.

        :param index: The index of the lake, refreshed
        :param selection: The vessel-days to read, all if None
        :param columns: The canonical columns to read, all mapped ones if None
        :param cache_file: Cache of the checksums, by default ``checksums.parquet`` in the index' directory
        :param verify: See :class:`AISLakeInput`
        :return: The input
        :raise ValueError: If the selection picks no file
        """
        selection = selection or VesselSelection()
        lake = index.lake

        selected = selection.apply(index.frame)
        if selected.is_empty():
            raise ValueError(f"{cls.__name__}.from_selection: the selection picks no vessel - {selection}")

        files = sorted(selected["file"].unique().to_list())
        cache_file = cache_file if cache_file is not None else index.cache_dir / cls.CHECKSUM_CACHE_FILENAME
        checksums = lake.checksums(files, cache_file=cache_file)

        # a file with all its vessels selected is read in full - so a large selection stays a short record
        vessels_in_file = index.frame.group_by("file").agg(pl.col("mmsi").n_unique().alias("all"))
        partial = (
            selected
            .group_by("file")
            .agg(pl.col("mmsi").unique().sort())
            .join(vessels_in_file, on="file")
            .filter(pl.col("mmsi").list.len() < pl.col("all"))
        )
        relative = {file: checksum.path for file, checksum in zip(files, checksums, strict=True)}
        mmsis = {relative[file]: values for file, values in partial.select("file", "mmsi").iter_rows()}

        return cls(lake=lake.base_dir,
                   selection=selection,
                   files=checksums,
                   mmsis=mmsis,
                   columns=columns,
                   mapping_digest=lake.mapping_digest,
                   annotations=cls.source_annotations(lake, files, checksums),
                   verify=verify,
                   cache_file=cache_file)

    @property
    def files(self) -> list[Path]:
        """
        The files to read.

        :raise RuntimeError: If they are not resolved yet, see :meth:`resolve`
        """
        if not self.resolved:
            raise RuntimeError(f"{self.__class__.__name__}.files: not resolved yet - see resolve()")

        return [self.lake / c.path for c in self.checksums]

    def load(self) -> AnnotatedDataFrame:
        """
        The selected vessels, and of them the rows :attr:`where` keeps - after checking that the mapping and the
        files are unchanged, or taking the files from the lake if they are not known yet (:meth:`resolve`).

        :return: The data, with metadata of its columns' types and :attr:`UNITS` only - computing value
            ranges would read the whole selection once more
        :raise ValueError: If the mapping or a file changed, unless :attr:`verify` is unset
        """
        lake = AISDataLake(self.lake)

        if not self.resolved:
            # the checksums are taken now - there is nothing recorded to check them against
            self.resolve()
            self.mismatches = []
        else:
            mapping_changed = lake.mapping_digest != self.mapping_digest
            if mapping_changed and self.verify:
                raise ValueError(f"{self.__class__.__name__}: the mapping file of {self.lake} changed since the"
                                 f" files were recorded - pass verify=False to read them anyway")

            self.mismatches = FileInput.check(self.checksums,
                                              verify=self.verify,
                                              owner=self,
                                              base_dir=self.lake,
                                              cache_file=self.cache_file)
            if mapping_changed:
                self.mismatches.insert(0, f"{AISDataLake.SOURCE_MAPPING_FILENAME}: changed")

        frames = [self._scan(lake, checksums[0].source, checksums) for checksums in self._scan_groups()]
        logger.debug(f"{self.__class__.__name__}.load: {len(self.checksums)} files in {len(frames)} scans")

        lazyframe = pl.concat(frames, how="diagonal_relaxed").sort(SORT_COLUMNS)
        schema = lazyframe.collect_schema()
        metadata = MetaData(columns=[DataSpecification(name=name, representation_type=dtype, unit=self.UNITS.get(name))
                                     for name, dtype in schema.items()])

        return AnnotatedDataFrame(lazyframe, metadata=metadata)

    def _vessels(self, checksum: LakeFileChecksum) -> tuple[int, ...] | None:
        """The vessels to read from a file: those an index found in it, otherwise those selected - all if None."""
        vessels = self.mmsis.get(checksum.path, self.selection.mmsis)
        return None if vessels is None else tuple(vessels)

    def _scan_groups(self) -> list[list[LakeFileChecksum]]:
        """
        The recorded files, grouped into what one scan can read: per source - each has its own mapping - and
        schema - a scan of several files needs one - the files with a vessel list apart from those read whole, at
        most :attr:`FILES_PER_SCAN` in a group.

        :return: The groups, each in the recorded order
        """
        groups = {}
        for checksum in self.checksums:
            schema = pl.read_parquet_schema(self.lake / checksum.path)
            key = (checksum.source,
                   tuple((name, str(dtype)) for name, dtype in schema.items()),
                   self._vessels(checksum) is not None)
            groups.setdefault(key, []).append(checksum)

        size = self.FILES_PER_SCAN
        return [files[start:start + size] for files in groups.values() for start in range(0, len(files), size)]

    def _scan(self, lake: AISDataLake, source: str, checksums: list[LakeFileChecksum]) -> pl.LazyFrame:
        """
        Files of one source and schema as one scan - with their vessels, the rows :attr:`where` keeps, and the
        ``source`` column.

        Files with different vessel lists - those an index found in each - are filtered by all their vessels
        first, which the scan uses to skip row groups, and then each by its own, by a semi-join on the file.

        :param lake: The lake
        :param source: The files' source
        :param checksums: The files, of one group of :meth:`_scan_groups`
        :return: The rows
        """
        files = [self.lake / checksum.path for checksum in checksums]
        vessels = [self._vessels(checksum) for checksum in checksums]
        per_file = len(set(vessels)) > 1

        frame = lake.scan_source(source,
                                 files,
                                 columns=self.columns,
                                 include_file_paths=self.FILE_COLUMN if per_file else None)

        # e.g. aisdk reports the navigational status and ship type as text
        frame = AISDecoder.with_codes(frame)

        mmsi = pl.col("mmsi").cast(pl.Int64, strict=False)
        if vessels[0] is not None:
            union = sorted({vessel for file_vessels in vessels for vessel in file_vessels})
            frame = frame.filter(mmsi.is_in(union))

        if per_file:
            # the scan reports paths with '/', also on Windows
            paths = pl.Enum([file.as_posix() for file in files])
            pairs = pl.LazyFrame({self.FILE_COLUMN: [file.as_posix()
                                                     for file, file_vessels in zip(files, vessels, strict=True)
                                                     for _ in file_vessels],
                                  "mmsi": [vessel for file_vessels in vessels for vessel in file_vessels]},
                                 schema={self.FILE_COLUMN: paths, "mmsi": pl.Int64})
            scanned = pl.col(self.FILE_COLUMN).str.replace_all("\\", "/", literal=True)
            frame = (frame.with_columns(scanned.cast(paths))
                     .join(pairs, left_on=[pl.col(self.FILE_COLUMN), mmsi], right_on=[self.FILE_COLUMN, "mmsi"],
                           how="semi")
                     .drop(self.FILE_COLUMN))

        frame = frame.with_columns(pl.lit(source).alias("source"))
        if self.where is not None:
            frame = frame.filter(pl.sql_expr(self.where))

        return frame

    def to_dict(self) -> dict[str, Any]:
        """
        The arguments of this input: those of the selection only, if it is not resolved - otherwise also the files
        with their checksums, and what else a report records.
        """
        if not self.resolved:
            return {
                "lake": str(self.lake),
                "selection": self.selection.model_dump(mode="json", exclude_defaults=True),
                "columns": self.columns,
                "where": self.where,
                "verify": self.verify,
                "cache_file": None if self.cache_file is None else str(self.cache_file),
            }

        data = {
            "lake": str(self.lake),
            "selection": self.selection.model_dump(mode="json"),
            "files": [c.model_dump(mode="json") for c in self.checksums],
            "mmsis": self.mmsis,
            "columns": self.columns,
            "where": self.where,
            "mapping_digest": self.mapping_digest,
            "annotations": self.annotations,
            "verify": self.verify,
            "cache_file": None if self.cache_file is None else str(self.cache_file),
        }
        if self.mismatches:
            data["mismatches"] = list(self.mismatches)

        return data
