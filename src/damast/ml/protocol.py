"""
The protocol of an experiment's run: per stage what determined it and what it produced.

A stage - e.g. the input, the features, the split - is recorded as a :class:`StageRecord`: its ``key``, the
digest of what determined it (``determined_by``), and the ``digest`` of its result. One record serves two
purposes:

- **reuse**: a :class:`StageStore` keeps a stage's result under its key - a later run whose stage has the same
  key takes the stored result instead of computing it, if the result still has the recorded digest
- **verification**: a full rerun - reusing nothing - is compared with the recorded protocol stage by stage
  (:meth:`Protocol.compare`); the first stage that differs locates the cause

Example:

    .. highlight:: python
    .. code-block:: python

        comparisons = Experiment.verify("results/run/experiment-report.yaml")
        for comparison in comparisons:
            print(comparison.stage, comparison.status, comparison.detail)
"""
from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterable
from logging import Logger, getLogger
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

import yaml
from pydantic import BaseModel

from damast.core.digest import Digest

__all__ = [
    "Protocol",
    "StageComparison",
    "StageRecord",
    "StageStore",
]

_log: Logger = getLogger(__name__)


class StageRecord(BaseModel):
    """
    One stage of a run.

    :param stage: The stage, e.g. ``features``
    :param key: The digest of ``determined_by`` - equal keys promise equal results
    :param determined_by: What determined the stage's result, e.g. its input's key and its parameters
    :param digest: The digest of the result, e.g. :meth:`damast.core.digest.Digest.of_frame`
    :param reused: Whether the result was taken from a :class:`StageStore` rather than computed
    :param reusable: Whether the result may be stored and reused - not if part of what determined it could not be
        captured, e.g. code with uncommitted changes
    :param seconds: How long the stage took
    """

    stage: str
    key: str
    determined_by: dict[str, Any]
    digest: dict[str, Any]
    reused: bool = False
    reusable: bool = True
    seconds: float | None = None

    @classmethod
    def create(cls, stage: str, determined_by: dict[str, Any], **kwargs: Any) -> StageRecord:
        """
        A record keyed by what determined it.

        :param stage: The stage
        :param determined_by: What determined it - plain values
        :param kwargs: The other fields
        :return: The record, with its key
        """
        return cls(stage=stage, key=Digest.of_data(determined_by), determined_by=determined_by, **kwargs)


class StageComparison(NamedTuple):
    """
    A stage of a rerun compared with the record of an earlier run.

    :param stage: The stage
    :param status: ``same``, ``differs`` - its result, ``changed`` - what determined it, so its result is not
        comparable - or ``missing`` from the rerun
    :param detail: What differs
    """

    stage: str
    status: str
    detail: str = ""


class Protocol:
    """The records of a run's stages, in the order they ran."""

    SAME: ClassVar[str] = "same"
    DIFFERS: ClassVar[str] = "differs"
    CHANGED: ClassVar[str] = "changed"
    MISSING: ClassVar[str] = "missing"

    records: list[StageRecord]

    def __init__(self, records: Iterable[StageRecord | dict[str, Any]] = ()):
        self.records = [StageRecord.model_validate(record) for record in records]

    @classmethod
    def create(cls, data: Protocol | Iterable[StageRecord | dict[str, Any]] | None) -> Protocol:
        """A protocol, from its records as a report holds them - empty for None."""
        if isinstance(data, Protocol):
            return data

        return cls(data or ())

    def record(self, record: StageRecord) -> StageRecord:
        """
        Add a stage's record - replacing an earlier one of the stage.

        :param record: The record
        :return: The record
        """
        self.records = [r for r in self.records if r.stage != record.stage]
        self.records.append(record)
        return record

    def get(self, stage: str) -> StageRecord | None:
        """The record of a stage, None if there is none."""
        return next((record for record in self.records if record.stage == stage), None)

    def to_list(self) -> list[dict[str, Any]]:
        """The records as plain values, e.g. for a report."""
        return [record.model_dump(mode="json") for record in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def compare(self, rerun: Protocol) -> list[StageComparison]:
        """
        A rerun compared with this protocol, stage by stage.

        :param rerun: The protocol of the rerun
        :return: Per stage of this protocol its comparison
        """
        comparisons = []
        for recorded in self.records:
            again = rerun.get(recorded.stage)
            if again is None:
                comparisons.append(StageComparison(recorded.stage, self.MISSING))
            elif again.key != recorded.key:
                parts = self.differences(recorded.determined_by, again.determined_by)
                comparisons.append(StageComparison(recorded.stage, self.CHANGED, f"determined by other {parts}"))
            elif again.digest != recorded.digest:
                parts = self.differences(recorded.digest, again.digest)
                comparisons.append(StageComparison(recorded.stage, self.DIFFERS, f"other {parts}"))
            else:
                comparisons.append(StageComparison(recorded.stage, self.SAME))

        return comparisons

    @classmethod
    def differences(cls, recorded: dict[str, Any], again: dict[str, Any]) -> list[str]:
        """The keys whose values differ between two mappings, in sorted order."""
        return sorted(key for key in set(recorded) | set(again) if recorded.get(key) != again.get(key))


class StageStore:
    """
    Results of stages, by stage and key: ``<directory>/<stage>/<key>/``, holding the result's files and the
    stage's record (:attr:`RECORD_FILENAME`).

    Deleting the directory, or any entry, is always safe - the stage is computed again.

    :param directory: The directory of the store
    """

    RECORD_FILENAME: ClassVar[str] = "stage.yaml"

    directory: Path

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def entry(self, stage: str, key: str) -> Path:
        """The directory of a stage's result."""
        return self.directory / stage / key

    def lookup(self, stage: str, key: str, digest_of: Callable[[Path], dict[str, Any]]) -> StageRecord | None:
        """
        The record of a stored result - if it is still as recorded.

        :param stage: The stage
        :param key: Its key
        :param digest_of: The digest of the result in an entry's directory, to check it against the record
        :return: The record, None if there is no such result or it changed
        """
        entry = self.entry(stage, key)
        record_file = entry / self.RECORD_FILENAME
        if not record_file.is_file():
            return None

        record = StageRecord.model_validate(yaml.safe_load(record_file.read_text()))
        try:
            digest = digest_of(entry)
        except (OSError, ValueError) as e:
            _log.warning(f"{self.__class__.__name__}.lookup: the stored {stage} {key} cannot be read - {e}")
            return None

        if record.key != key or digest != record.digest:
            _log.warning(f"{self.__class__.__name__}.lookup: the stored {stage} {key} changed - not reused")
            return None

        return record

    def store(self, record: StageRecord, files: Iterable[Path], copies: Iterable[Path] = ()) -> Path:
        """
        Store a stage's result.

        An entry stored meanwhile, e.g. by a parallel run, is kept.

        :param record: The stage's record
        :param files: The files of the result that are not written again - linked, not copied, where the file
            system allows it
        :param copies: Files that are rewritten in place, e.g. by the next run - copied
        :return: The entry's directory
        """
        entry = self.entry(record.stage, record.key)
        if (entry / self.RECORD_FILENAME).is_file():
            return entry

        unfinished = entry.with_name(f".{entry.name}.{os.getpid()}.unfinished")
        shutil.rmtree(unfinished, ignore_errors=True)
        unfinished.mkdir(parents=True)
        try:
            for file in files:
                self.link(file, unfinished / file.name)

            for file in copies:
                shutil.copyfile(file, unfinished / file.name)

            stored = record.model_copy(update={"reused": False})
            (unfinished / self.RECORD_FILENAME).write_text(yaml.dump(stored.model_dump(mode="json")))
            unfinished.rename(entry)
        except OSError:
            # stored meanwhile by another run
            if not (entry / self.RECORD_FILENAME).is_file():
                raise
        finally:
            shutil.rmtree(unfinished, ignore_errors=True)

        return entry

    @classmethod
    def link(cls, source: Path, target: Path) -> None:
        """
        A hard link of a file - a copy where the file system has none, e.g. across devices.

        :param source: The file
        :param target: The link to create, replacing a file there
        """
        target.unlink(missing_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
