"""
'damast-maritime datalake-prepare': check an AIS data lake and prepare it for reading by lazy scans.

A selection of sources and days needs no preparation - `AISLakeInput.from_lake` takes the files from the lake's
directories and filters lazily. What pays off once per file:

- ``--sort``: rows sorted by (mmsi, timestamp), see `AISDataLake.ensure_sorted` - a filter on vessels, and each part
  of an experiment's features (`GroupPartitions`, ranges of MMSIs), then reads only the row groups it needs instead
  of every file in full
- ``--checksums``: the SHA-256 of every file, as an experiment's input records them - into a cache, so that a run
  does not read the files once more for them
- ``--vessel-index``: the vessel index (`AISVesselIndex`) - only for selections by an attribute of a vessel, e.g. its
  ship type or an area, and for exploring a lake

Without these options, the command only reports per source its files, days, misplaced files and - with
``--check-sorted`` - the files out of order.

Example - check, then sort a year of two sources and record their checksums::

    damast-maritime datalake-prepare --lake /data/ais-lake --source aisdk marine-cadastre --check-sorted
    damast-maritime datalake-prepare --lake /data/ais-lake --source aisdk marine-cadastre \\
        --date-from 2024-01-01 --date-to 2024-12-31 --sort --checksums --index-dir results/lake-index

The options can split the work, e.g. by year into jobs; each saves as it goes, so a stopped run continues where it
stopped when run again.

.. note::
    Sorting rewrites files in place - their checksums change, so a report recorded before no longer verifies them.
    Sort a lake before experiments are run on it.
"""
from __future__ import annotations

import datetime as dt
import logging
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import yaml

from damast.cli.base import BaseParser
from damast.domains.maritime.ais import AISDataLake, AISLakeInput, AISVesselIndex

logger = logging.getLogger(__name__)


class DatalakePrepareParser(BaseParser):
    """
    Argparser of 'damast-maritime datalake-prepare' - check an AIS data lake, sort its files, record their checksums
    and build its vessel index

    :param parser: The base parser
    """

    #: Files hashed between two saves of the checksums, see `prepare_checksums`
    CHECKSUM_BATCH: int = 20

    def __init__(self, parser: ArgumentParser):
        super().__init__(parser=parser)

        parser.description = ("damast-maritime datalake-prepare - check an AIS data lake; sort its files by vessel and"
                              " time, record their checksums, build its vessel index")
        parser.add_argument("-l", "--lake",
                            type=Path,
                            required=True,
                            help="The lake (source=<name>/[year=<year>/]date=<day>/*.parquet and"
                                 " source-mapping.yaml), or one source=<name> directory of it")
        parser.add_argument("--source",
                            nargs="+",
                            default=None,
                            help="The sources (default: all sources of the lake with a mapping)")
        parser.add_argument("--date-from",
                            type=dt.date.fromisoformat,
                            default=None,
                            help="First day, YYYY-MM-DD, to check, sort and hash (default: the first)")
        parser.add_argument("--date-to",
                            type=dt.date.fromisoformat,
                            default=None,
                            help="Last day, YYYY-MM-DD, to check, sort and hash (default: the last)")
        parser.add_argument("--check-sorted",
                            action="store_true",
                            help="Report the files not sorted by (mmsi, timestamp) - reads those not marked sorted")
        parser.add_argument("--sort",
                            action="store_true",
                            help="Sort the files not sorted by (mmsi, timestamp), in place - about 25 times a file's"
                                 " size in memory")
        parser.add_argument("--checksums",
                            action="store_true",
                            help="Compute the SHA-256 of the files into <index-dir>/<source>/checksums.parquet")
        parser.add_argument("--vessel-index",
                            action="store_true",
                            help="Build the vessel index of each source (all its days) in <index-dir>/<source>")
        parser.add_argument("-o", "--index-dir",
                            type=Path,
                            default=None,
                            help="Directory of the checksums and vessel indices: <index-dir>/<source> per source"
                                 " - needed by --checksums and --vessel-index")
        parser.add_argument("--checkpoint-minutes",
                            type=float,
                            default=10.0,
                            help="--vessel-index: save the index at most this often while files are read"
                                 " (default: %(default)s)")

    def execute(self, args):
        super().execute(args)

        if (args.checksums or args.vessel_index) and args.index_dir is None:
            raise ValueError("datalake-prepare: --checksums and --vessel-index need --index-dir")

        lake, covered = AISDataLake.from_folder(args.lake)
        sources = self.sources(lake, covered, args.source)

        report = {}
        for source in sources:
            files = [file for _, _, file in lake.matching_files(args.date_from, args.date_to, sources=[source])]
            days = sorted({day for _, day, _ in lake.matching_files(args.date_from, args.date_to, sources=[source])})

            entry: dict[str, Any] = {
                "files": len(files),
                "first_day": days[0].isoformat() if days else None,
                "last_day": days[-1].isoformat() if days else None,
                "misplaced": [str(file) for file in lake.misplaced_files(source)],
            }
            if args.check_sorted or args.sort:
                entry["sorting"] = self.prepare_sorting(lake, source, args)

            if args.checksums:
                entry["checksums"] = self.prepare_checksums(lake, source, files, args.index_dir / source)

            if args.vessel_index:
                entry["vessel_index"] = self.prepare_vessel_index(lake, source, args.index_dir / source,
                                                                  args.checkpoint_minutes)

            report[source] = entry

        print(yaml.dump(report, sort_keys=False))

    @classmethod
    def sources(cls, lake: AISDataLake, covered: list[str], requested: list[str] | None) -> list[str]:
        """
        The sources to prepare: the requested ones, or all the folder covers that have a mapping.

        :param lake: The lake
        :param covered: The sources of the folder given, see `AISDataLake.from_folder`
        :param requested: The sources asked for, None for all
        :return: The sources, sorted
        :raise ValueError: If a requested source is not in the folder or has no mapping, or there is no source
        """
        if requested is None:
            sources = [source for source in covered if lake.source_mapping(source) is not None]
            if not sources:
                raise ValueError(f"datalake-prepare: {lake.base_dir} has no source with a mapping in"
                                 f" {AISDataLake.SOURCE_MAPPING_FILENAME}")
            return sources

        unknown = sorted(set(requested) - set(covered))
        if unknown:
            raise ValueError(f"datalake-prepare: no source {unknown} in {lake.base_dir} - it has {covered}")

        unmapped = sorted(source for source in requested if lake.source_mapping(source) is None)
        if unmapped:
            raise ValueError(f"datalake-prepare: no mapping for {unmapped} in"
                             f" {lake.base_dir / AISDataLake.SOURCE_MAPPING_FILENAME}")

        return sorted(set(requested))

    @classmethod
    def prepare_sorting(cls, lake: AISDataLake, source: str, args) -> dict[str, Any]:
        """
        Check - and with ``--sort`` sort - the files of a source in the days asked for.

        :return: The files out of order (``--check-sorted``) or sorted (``--sort``), and the seconds it took
        """
        started = time.perf_counter()
        files = lake.ensure_sorted(sources=[source], from_time=args.date_from, to_time=args.date_to,
                                   dry_run=not args.sort)
        key = "sorted" if args.sort else "out_of_order"
        return {key: [str(file) for file in files], "seconds": round(time.perf_counter() - started, 1)}

    @classmethod
    def prepare_checksums(cls, lake: AISDataLake, source: str, files: list[Path], directory: Path) -> dict[str, Any]:
        """
        Compute the checksums of files into the cache an experiment's input reads them from - in batches, each
        saved, so that an interrupted run continues where it stopped.

        :param lake: The lake
        :param source: The files' source
        :param files: The files
        :param directory: The directory of the cache
        :return: The cache file, how many files it covers and the seconds it took
        """
        cache_file = directory / AISLakeInput.CHECKSUM_CACHE_FILENAME

        started = last_progress = time.perf_counter()
        for begin in range(0, len(files), cls.CHECKSUM_BATCH):
            lake.checksums(files[begin:begin + cls.CHECKSUM_BATCH], cache_file=cache_file)

            done = min(begin + cls.CHECKSUM_BATCH, len(files))
            now = time.perf_counter()
            if now - last_progress >= AISVesselIndex.PROGRESS_SECONDS and done < len(files):
                left = (len(files) - done) * (now - started) / done
                logger.info(f"datalake-prepare: checksums of {done} of {len(files)} {source} files"
                            f" - about {left / 60:.0f} min left")
                last_progress = now

        return {"file": str(cache_file), "files": len(files), "seconds": round(time.perf_counter() - started, 1)}

    @classmethod
    def prepare_vessel_index(cls,
                             lake: AISDataLake,
                             source: str,
                             directory: Path,
                             checkpoint_minutes: float) -> dict[str, Any]:
        """
        Build the vessel index of a source - all its days - saving it regularly, so that a stopped run continues.

        :return: Where the index is, what the refresh read and what the index holds
        """
        index = AISVesselIndex(lake, directory, sources=[source])
        stats = index.refresh(checkpoint_seconds=checkpoint_minutes * 60)

        entry: dict[str, Any] = {
            "file": str(index.index_path),
            "files": stats.files,
            "read": stats.read,
            "removed": stats.removed,
            "seconds": round(stats.seconds, 1),
        }
        summaries = index.sources()
        if summaries:
            entry.update({"vessels": summaries[0].n_mmsis, "rows": summaries[0].n_rows})

        return entry
