"""
The data an experiment reads, described so that a run can record it and read it again.

A :class:`DataInput` loads an :class:`~damast.core.dataframe.AnnotatedDataFrame` and describes itself as a
dictionary - its class by module path and the files it read with their checksums. A run stores that
description; :meth:`DataInput.create` turns it back into an input, which checks that the files are still
the same before it reads them.

- :class:`FileInput`: a list of files, read with :meth:`~damast.core.dataframe.AnnotatedDataFrame.from_files`
- :class:`damast.domains.maritime.ais.lake_input.AISLakeInput`: a selection of an AIS data lake

Datasets may be huge: an input references its files rather than copying them, and :class:`Checksums`
keeps a cache so that an unchanged file is hashed only once.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import Any, ClassVar
from tqdm import tqdm

import polars as pl
from pydantic import BaseModel

from damast.core.dataframe import AnnotatedDataFrame

__all__ = [
    "Checksums",
    "DataInput",
    "FileChecksum",
    "FileInput",
]

logger = logging.getLogger(__name__)


class FileChecksum(BaseModel):
    """A file as it was read: its path, size and SHA-256."""

    #: Path of the file - relative to the base directory of its input, if it has one
    path: str

    #: Size in bytes
    size: int

    #: SHA-256 of the content, as hex digits - the same as ``sha256sum`` prints
    sha256: str


class Checksums:
    """SHA-256 checksums of files, with an optional cache of the files already hashed."""

    #: Bytes read at a time while hashing
    CHUNK_SIZE: ClassVar[int] = 16 * 1024 * 1024

    #: Columns of a cache file: a file is hashed again once its size or modification time changed
    CACHE_SCHEMA: ClassVar[dict[str, pl.DataType]] = {
        "path": pl.String,
        "size": pl.Int64,
        "mtime_ns": pl.Int64,
        "sha256": pl.String,
    }

    @classmethod
    def sha256(cls, path: Path | str) -> str:
        """
        The SHA-256 of a file.

        :param path: The file
        :return: Its SHA-256, as hex digits
        """
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(cls.CHUNK_SIZE):
                digest.update(chunk)

        return digest.hexdigest()

    @classmethod
    def compute(cls,
                files: Iterable[Path | str],
                base_dir: Path | str | None = None,
                cache_file: Path | str | None = None) -> list[FileChecksum]:
        """
        The checksums of files, in the order given.

        :param files: The files
        :param base_dir: If given, the paths are recorded relative to it
        :param cache_file: A Parquet file of the files hashed before; created or extended - a file is only
            hashed again if its size or modification time changed
        :return: Per file its path, size and SHA-256
        """
        cache = cls._read_cache(cache_file)

        checksums = []
        new_rows = []

        with tqdm(total=len(files), disable=logger.getEffectiveLevel() > logging.INFO) as pbar:
            for file in files:
                pbar.set_description(f"Compute checksum: {file}")
                pbar.update(1)

                file = Path(file)
                stat = file.stat()

                sha256 = cls._cached_sha256(file, stat, cache, new_rows)

                key = str(file.resolve())
                cached = cache.get(key)
                if cached is not None and cached[:2] == (stat.st_size, stat.st_mtime_ns):
                    sha256 = cached[2]
                else:
                    sha256 = cls.sha256(file)
                    new_rows.append((key, stat.st_size, stat.st_mtime_ns, sha256))

                path = file if base_dir is None else file.resolve().relative_to(Path(base_dir).resolve())
                checksums.append(FileChecksum(path=str(path), size=stat.st_size, sha256=sha256))

        cls._write_cache(cache_file, cache, new_rows)
        return checksums

    @classmethod
    def verify(cls,
               checksums: Iterable[FileChecksum],
               base_dir: Path | str | None = None,
               cache_file: Path | str | None = None) -> list[str]:
        """
        The files that are no longer as recorded.

        With a cache, a file whose size and modification time are those of its cache entry, and whose cached
        SHA-256 is the recorded one, is not read - only the files the cache does not cover, or that changed
        since, are hashed, and added to the cache.

        :param checksums: The recorded checksums
        :param base_dir: The directory the recorded paths are relative to, if they are
        :param cache_file: A Parquet file of the files hashed before, as :meth:`compute` keeps it; created or
            extended
        :return: A message per file that is missing, or whose size or content changed - empty if all match
        """
        cache = cls._read_cache(cache_file)

        new_rows = []
        mismatches = []
        with tqdm(total=len(checksums), disable=logger.getEffectiveLevel() > logging.INFO) as pbar:
            for checksum in checksums:
                file = Path(checksum.path) if base_dir is None else Path(base_dir) / checksum.path
                pbar.set_description(f"Verifying checksum: {file}")
                pbar.update(1)

                if not file.is_file():
                    mismatches.append(f"{checksum.path}: missing")
                    continue

                stat = file.stat()
                if stat.st_size != checksum.size:
                    mismatches.append(f"{checksum.path}: size {stat.st_size} instead of {checksum.size}")
                    continue

                if cls._cached_sha256(file, stat, cache, new_rows) != checksum.sha256:
                    mismatches.append(f"{checksum.path}: content changed")

        cls._write_cache(cache_file, cache, new_rows)
        return mismatches

    @classmethod
    def _cached_sha256(cls,
                       file: Path,
                       stat: os.stat_result,
                       cache: dict[str, tuple[int, int, str]],
                       new_rows: list[tuple[str, int, int, str]]) -> str:
        """
        The SHA-256 of a file - from the cache if its size and modification time are unchanged, otherwise
        hashed and appended to ``new_rows``.
        """
        key = str(file.resolve())
        cached = cache.get(key)
        if cached is not None and cached[:2] == (stat.st_size, stat.st_mtime_ns):
            return cached[2]

        sha256 = cls.sha256(file)
        new_rows.append((key, stat.st_size, stat.st_mtime_ns, sha256))
        return sha256

    @classmethod
    def _read_cache(cls, cache_file: Path | str | None) -> dict[str, tuple[int, int, str]]:
        """The cached checksums: per resolved path its size, modification time and SHA-256."""
        if cache_file is None or not Path(cache_file).is_file():
            return {}

        frame = pl.read_parquet(cache_file)
        return {path: (size, mtime_ns, sha256) for path, size, mtime_ns, sha256 in frame.iter_rows()}

    @classmethod
    def _write_cache(cls,
                     cache_file: Path | str | None,
                     cache: dict[str, tuple[int, int, str]],
                     new_rows: list[tuple[str, int, int, str]]) -> None:
        """
        Write the cache with the newly hashed files, which replace older entries of the same path - nothing
        without a cache or new rows. A cache that cannot be written, e.g. read-only, is only logged: it saves
        time, the checksums do not depend on it.
        """
        if cache_file is None or not new_rows:
            return

        rows = {path: (path, *values) for path, values in cache.items()}
        rows.update({row[0]: row for row in new_rows})

        cache_file = Path(cache_file)
        staged = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.unfinished")
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(list(rows.values()), schema=cls.CACHE_SCHEMA, orient="row").write_parquet(staged)
            staged.replace(cache_file)
        except OSError as e:
            with contextlib.suppress(OSError):
                staged.unlink(missing_ok=True)

            logger.warning(f"{cls.__name__}._write_cache: cannot write the checksum cache {cache_file} - {e}")


class DataInput(ABC):
    """
    The data of an experiment: what to read, and the files it was read from.

    A subclass loads the data (:meth:`load`) and describes itself (:meth:`to_dict`), so that
    :meth:`describe` and :meth:`create` round-trip it through a report.
    """

    #: Key of the class in a description
    CLASS_KEY: ClassVar[str] = "class"

    @abstractmethod
    def load(self) -> AnnotatedDataFrame:
        """
        The data - after checking that the recorded files did not change.

        :return: The data
        :raise ValueError: If a recorded file changed, unless the input was told not to verify
        """

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """The arguments that recreate this input, as plain (YAML-serialisable) values."""

    @property
    def files(self) -> list[Path]:
        """The files this input reads, for messages."""
        return []

    def describe(self) -> dict[str, Any]:
        """This input as a dictionary: its class by module path and :meth:`to_dict`."""
        return {self.CLASS_KEY: f"{self.__class__.__module__}.{self.__class__.__qualname__}", **self.to_dict()}

    @classmethod
    def create(cls, data: DataInput | dict[str, Any] | str | Path | list[str | Path]) -> DataInput:
        """
        An input from its description, or from file paths.

        :param data: An input; a description as :meth:`describe` gives it; or a file path or a list of
            them, for a :class:`FileInput`
        :return: The input
        :raise TypeError: If the described class is not a :class:`DataInput`
        """
        if isinstance(data, DataInput):
            return data

        if isinstance(data, (str, Path)):
            return FileInput(files=[data])

        if isinstance(data, list):
            return FileInput(files=data)

        arguments = dict(data)
        module_name, _, class_name = arguments.pop(cls.CLASS_KEY).rpartition(".")
        klass = getattr(importlib.import_module(module_name), class_name)
        if not (isinstance(klass, type) and issubclass(klass, DataInput)):
            raise TypeError(f"{cls.__name__}.create: {module_name}.{class_name} is not a {cls.__name__}")

        return klass(**arguments)


class FileInput(DataInput):
    """
    Files read with :meth:`~damast.core.dataframe.AnnotatedDataFrame.from_files` - their checksums
    computed when they are first read, and verified when they are read again.

    :param files: The files
    :param checksums: The checksums of an earlier read, to verify the files against; None to compute them
    :param verify: Whether a file that changed since ``checksums`` is an error; if not, it is logged and
        listed in :attr:`mismatches`
    :param mismatches: The mismatches a report recorded - replaced by those of the next :meth:`load`
    """

    checksums: list[FileChecksum] | None

    verify: bool

    #: The files that changed since ``checksums``, if :attr:`verify` is not set
    mismatches: list[str]

    def __init__(self,
                 files: list[str | Path],
                 checksums: list[FileChecksum | dict[str, Any]] | None = None,
                 verify: bool = True,
                 mismatches: list[str] | None = None):
        self._files = [Path(f) for f in files]
        self.checksums = None if checksums is None else [FileChecksum.model_validate(c) for c in checksums]
        self.verify = verify
        self.mismatches = list(mismatches or [])

    @property
    def files(self) -> list[Path]:
        return list(self._files)

    def load(self) -> AnnotatedDataFrame:
        if self.checksums is None:
            self.checksums = Checksums.compute(self._files)
        else:
            self.mismatches = self.check(self.checksums, verify=self.verify, owner=self)

        return AnnotatedDataFrame.from_files(self._files)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "files": [str(f) for f in self._files],
            "checksums": None if self.checksums is None else [c.model_dump() for c in self.checksums],
            "verify": self.verify,
        }
        if self.mismatches:
            data["mismatches"] = list(self.mismatches)

        return data

    @classmethod
    def check(cls,
              checksums: list[FileChecksum],
              verify: bool,
              owner: DataInput,
              base_dir: Path | str | None = None,
              cache_file: Path | str | None = None) -> list[str]:
        """
        Verify recorded checksums: raise on a mismatch, or log it.

        :param checksums: The recorded checksums
        :param verify: Whether a mismatch is an error
        :param owner: The input, for messages
        :param base_dir: The directory the recorded paths are relative to, if they are
        :param cache_file: A cache of the checksums, see :meth:`Checksums.verify`
        :return: The mismatches, if not an error
        :raise ValueError: On a mismatch, if ``verify``
        """
        mismatches = Checksums.verify(checksums, base_dir=base_dir, cache_file=cache_file)
        if not mismatches:
            return []

        message = (f"{owner.__class__.__name__}: {len(mismatches)} file(s) changed since they were recorded:"
                   f" {'; '.join(mismatches[:10])}{' ...' if len(mismatches) > 10 else ''}")
        if verify:
            raise ValueError(f"{message} - pass verify=False to read them anyway")

        logger.warning(message)
        return mismatches
