"""
A selection of an `AISDataLake` as the data of an experiment - referenced, not copied.

`AISLakeInput.from_selection` resolves a `VesselSelection` with an `AISVesselIndex` into the files and
vessels to read, and records each file's checksum, the lake's mapping digest and each source's dataset
annotations (e.g. provider and licence). An experiment stores that description in its report; reading it
again first checks that the mapping and the files are unchanged.

Example::

    lake = AISDataLake("/data/ais")
    index = AISVesselIndex(lake, cache_dir="/data/ais-index")
    index.refresh()

    selection = VesselSelection(sources=("aisdk",), date_from=dt.date(2024, 1, 1), date_to=dt.date(2024, 1, 31))
    experiment = Experiment(learning_task=task, input_data=AISLakeInput.from_selection(index, selection))
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import polars as pl

from damast.core.data_input import DataInput, FileInput
from damast.core.dataframe import AnnotatedDataFrame
from damast.core.metadata import DataSpecification, MetaData
from damast.domains.maritime.ais.catalog import SORT_COLUMNS, AISDataLake, LakeFileChecksum
from damast.domains.maritime.ais.vessel_index import AISVesselIndex, VesselSelection

__all__ = [
    "AISLakeInput",
]


class AISLakeInput(DataInput):
    """
    The vessels a selection picks from an `AISDataLake`, in the canonical schema with a ``source`` column,
    sorted by MMSI and time.

    Built by :meth:`from_selection`; the arguments are those a report recorded.

    :param lake: Base directory of the lake
    :param selection: The selection, as the `VesselSelection` or its fields
    :param files: The files to read, with their checksums
    :param mmsis: Per file (its path relative to the lake) the vessels to read from it - a file not listed
        is read in full
    :param columns: The canonical columns to read, all mapped ones if None
    :param mapping_digest: The lake's `AISDataLake.mapping_digest` when the files were recorded
    :param annotations: Per source the dataset annotations of its files, e.g. provider and licence
    :param verify: Whether a changed file or mapping is an error; if not, it is logged and listed in
        :attr:`mismatches`
    :param mismatches: The mismatches a report recorded - replaced by those of the next :meth:`load`
    """

    #: Name of the checksum cache :meth:`from_selection` keeps next to the index
    CHECKSUM_CACHE_FILENAME: ClassVar[str] = "checksums.parquet"

    #: Units of the canonical columns, which the metadata of :meth:`load` declares
    UNITS: ClassVar[dict[str, str]] = {
        "latitude": "deg",
        "longitude": "deg",
        "cog": "deg",
        "heading": "deg",
    }

    lake: Path
    selection: VesselSelection
    checksums: list[LakeFileChecksum]
    mmsis: dict[str, list[int]]
    columns: list[str] | None
    mapping_digest: str
    annotations: dict[str, dict[str, str]]
    verify: bool
    mismatches: list[str]

    def __init__(self,
                 lake: str | Path,
                 selection: VesselSelection | dict[str, Any],
                 files: list[LakeFileChecksum | dict[str, Any]],
                 mmsis: dict[str, list[int]] | None = None,
                 columns: list[str] | None = None,
                 mapping_digest: str = "",
                 annotations: dict[str, dict[str, str]] | None = None,
                 verify: bool = True,
                 mismatches: list[str] | None = None):
        self.lake = Path(lake)
        self.selection = VesselSelection.model_validate(selection)
        self.checksums = [LakeFileChecksum.model_validate(f) for f in files]
        self.mmsis = {path: list(values) for path, values in (mmsis or {}).items()}
        self.columns = None if columns is None else list(columns)
        self.mapping_digest = mapping_digest
        self.annotations = dict(annotations or {})
        self.verify = verify
        self.mismatches = list(mismatches or [])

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

        annotations = {}
        for source in sorted({c.source for c in checksums}):
            first = next(file for file, c in zip(files, checksums, strict=True) if c.source == source)
            annotations[source] = lake.file_annotations(first) or {}

        return cls(lake=lake.base_dir,
                   selection=selection,
                   files=checksums,
                   mmsis=mmsis,
                   columns=columns,
                   mapping_digest=lake.mapping_digest,
                   annotations=annotations,
                   verify=verify)

    @property
    def files(self) -> list[Path]:
        return [self.lake / c.path for c in self.checksums]

    def load(self) -> AnnotatedDataFrame:
        """
        The selected vessels - after checking that the mapping and the files are unchanged.

        :return: The data, with metadata of its columns' types and :attr:`UNITS` only - computing value
            ranges would read the whole selection once more
        :raise ValueError: If the mapping or a file changed, unless :attr:`verify` is unset
        """
        lake = AISDataLake(self.lake)

        mapping_changed = lake.mapping_digest != self.mapping_digest
        if mapping_changed and self.verify:
            raise ValueError(f"{self.__class__.__name__}: the mapping file of {self.lake} changed since the files"
                             f" were recorded - pass verify=False to read them anyway")

        self.mismatches = FileInput.check(self.checksums, verify=self.verify, owner=self, base_dir=self.lake)
        if mapping_changed:
            self.mismatches.insert(0, f"{AISDataLake.SOURCE_MAPPING_FILENAME}: changed")

        frames = []
        for checksum in self.checksums:
            frame = lake.scan_source(checksum.source, [self.lake / checksum.path], columns=self.columns)

            vessels = self.mmsis.get(checksum.path)
            if vessels is not None:
                frame = frame.filter(pl.col("mmsi").cast(pl.Int64, strict=False).is_in(vessels))

            frames.append(frame.with_columns(pl.lit(checksum.source).alias("source")))

        lazyframe = pl.concat(frames, how="diagonal_relaxed").sort(SORT_COLUMNS)
        schema = lazyframe.collect_schema()
        metadata = MetaData(columns=[DataSpecification(name=name, representation_type=dtype, unit=self.UNITS.get(name))
                                     for name, dtype in schema.items()])

        return AnnotatedDataFrame(lazyframe, metadata=metadata)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "lake": str(self.lake),
            "selection": self.selection.model_dump(mode="json"),
            "files": [c.model_dump(mode="json") for c in self.checksums],
            "mmsis": self.mmsis,
            "columns": self.columns,
            "mapping_digest": self.mapping_digest,
            "annotations": self.annotations,
            "verify": self.verify,
        }
        if self.mismatches:
            data["mismatches"] = list(self.mismatches)

        return data
