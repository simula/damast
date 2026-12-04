from pathlib import Path

import polars as pl

from damast.core.digest import Digest
from damast.ml.protocol import Protocol, StageRecord, StageStore


def _record(stage: str = "features", value: int = 1, **kwargs) -> StageRecord:
    return StageRecord.create(stage, determined_by={"input": "abc", "value": value}, digest={"hash": "h"}, **kwargs)


def _digest_of(entry: Path) -> dict:
    return Digest.of_frame(pl.scan_parquet(entry / "features.parquet"))


def test_a_protocol_round_trips_through_its_records():
    protocol = Protocol([_record("input"), _record("features")])

    again = Protocol.create(protocol.to_list())

    assert again.to_list() == protocol.to_list()
    assert again.get("features").key == _record().key
    assert again.get("split") is None


def test_a_record_replaces_that_of_its_stage():
    protocol = Protocol([_record(value=1)])

    protocol.record(_record(value=2))

    assert len(protocol) == 1
    assert protocol.get("features").determined_by["value"] == 2


def test_a_rerun_is_compared_stage_by_stage():
    recorded = Protocol([_record("input"), _record("features"), _record("split")])
    rerun = Protocol([
        _record("input"),
        StageRecord.create("features", determined_by={"input": "abc", "value": 1}, digest={"hash": "other"}),
    ])

    comparisons = recorded.compare(rerun)

    assert [(c.stage, c.status) for c in comparisons] == [
        ("input", Protocol.SAME),
        ("features", Protocol.DIFFERS),
        ("split", Protocol.MISSING),
    ]
    assert comparisons[1].detail == "other ['hash']"

    changed = recorded.compare(Protocol([_record("input", value=2)]))
    assert changed[0].status == Protocol.CHANGED
    assert changed[0].detail == "determined by other ['value']"


def test_a_stored_result_is_found_by_its_key(tmp_path):
    run_file = tmp_path / "run" / "features.parquet"
    run_file.parent.mkdir()
    pl.DataFrame({"a": [1, 2]}).write_parquet(run_file)
    record = StageRecord.create("features", determined_by={"input": "abc"}, digest=_digest_of(run_file.parent))
    store = StageStore(tmp_path / "stages")

    entry = store.store(record, files=[run_file])

    assert entry == tmp_path / "stages" / "features" / record.key
    # linked, not copied
    assert (entry / "features.parquet").stat().st_ino == run_file.stat().st_ino
    assert store.lookup("features", record.key, digest_of=_digest_of) == record
    assert store.lookup("features", "other-key", digest_of=_digest_of) is None
    # stored again, e.g. by a parallel run: the entry is kept
    assert store.store(record, files=[run_file]) == entry


def test_a_stored_result_that_changed_is_not_found(tmp_path):
    run_file = tmp_path / "features.parquet"
    pl.DataFrame({"a": [1, 2]}).write_parquet(run_file)
    record = StageRecord.create("features", determined_by={"input": "abc"}, digest=_digest_of(tmp_path))
    store = StageStore(tmp_path / "stages")
    entry = store.store(record, files=[run_file])

    stored = entry / "features.parquet"
    stored.unlink()
    pl.DataFrame({"a": [1, 3]}).write_parquet(stored)
    assert store.lookup("features", record.key, digest_of=_digest_of) is None

    stored.unlink()
    assert store.lookup("features", record.key, digest_of=_digest_of) is None
