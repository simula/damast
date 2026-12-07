import hashlib

import polars as pl
import pytest

from damast.core.data_input import Checksums, DataInput, FileChecksum, FileInput
from damast.core.dataframe import AnnotatedDataFrame


def _write(path, frame: pl.DataFrame):
    """A Parquet file with damast metadata, as AnnotatedDataFrame.from_files requires."""
    AnnotatedDataFrame(frame, AnnotatedDataFrame.infer_annotation(frame.lazy())).save(filename=path)


@pytest.fixture
def files(tmp_path):
    paths = []
    for i in range(2):
        path = tmp_path / f"part-{i}.parquet"
        _write(path, pl.DataFrame({"mmsi": [i, i], "value": [1.0, 2.0]}))
        paths.append(path)

    return paths


def test_checksums_are_the_sha256_of_the_files(files, tmp_path):
    checksums = Checksums(base_dir=tmp_path).compute(files)

    assert [c.path for c in checksums] == ["part-0.parquet", "part-1.parquet"]
    assert checksums[0].sha256 == hashlib.sha256(files[0].read_bytes()).hexdigest()
    assert checksums[0].size == files[0].stat().st_size


def test_a_cached_file_is_not_hashed_again_until_it_changes(files, tmp_path, monkeypatch):
    cache = tmp_path / "cache" / "checksums.parquet"
    first = Checksums(cache_file=cache).compute(files)

    hashed = []
    original = Checksums.sha256.__func__
    monkeypatch.setattr(Checksums, "sha256", classmethod(lambda cls, path: hashed.append(path) or original(cls, path)))

    assert Checksums(cache_file=cache).compute(files) == first
    assert hashed == []

    pl.DataFrame({"mmsi": [9]}).write_parquet(files[1])
    changed = Checksums(cache_file=cache).compute(files)

    assert hashed == [files[1]]
    assert changed[0] == first[0]
    assert changed[1].sha256 != first[1].sha256


def test_verify_names_the_changed_and_the_missing_files(files, tmp_path):
    checksums = Checksums(base_dir=tmp_path).compute(files)
    assert Checksums(base_dir=tmp_path).verify(checksums) == []

    pl.DataFrame({"mmsi": [9]}).write_parquet(files[0])
    files[1].unlink()

    mismatches = Checksums(base_dir=tmp_path).verify(checksums)

    assert len(mismatches) == 2
    assert mismatches[0].startswith("part-0.parquet:")
    assert mismatches[1] == "part-1.parquet: missing"


def _count_hashing(monkeypatch) -> list:
    """The files Checksums.sha256 reads from now on."""
    hashed = []
    original = Checksums.sha256.__func__
    monkeypatch.setattr(Checksums, "sha256", classmethod(lambda cls, path: hashed.append(path) or original(cls, path)))
    return hashed


def test_verify_reads_only_the_files_the_cache_does_not_cover(files, tmp_path, monkeypatch):
    cache = tmp_path / "cache" / "checksums.parquet"
    checksums = Checksums(base_dir=tmp_path, cache_file=cache).compute(files)
    hashed = _count_hashing(monkeypatch)

    assert Checksums(base_dir=tmp_path, cache_file=cache).verify(checksums) == []
    assert hashed == []

    # without the cache, every file is read
    assert Checksums(base_dir=tmp_path).verify(checksums) == []
    assert hashed == files


def test_verify_hashes_a_changed_file_and_adds_it_to_the_cache(files, tmp_path, monkeypatch):
    cache = tmp_path / "checksums.parquet"
    checksums = Checksums(base_dir=tmp_path).compute(files)
    hashed = _count_hashing(monkeypatch)

    # the first verification fills the cache, the second reads nothing
    assert Checksums(base_dir=tmp_path, cache_file=cache).verify(checksums) == []
    assert Checksums(base_dir=tmp_path, cache_file=cache).verify(checksums) == []
    assert hashed == files

    hashed.clear()
    original = files[0].read_bytes()
    files[0].write_bytes(original[:-1] + bytes([original[-1] ^ 1]))

    mismatches = Checksums(base_dir=tmp_path, cache_file=cache).verify(checksums)

    assert mismatches == ["part-0.parquet: content changed"]
    assert hashed == [files[0]]


def test_verify_logs_a_cache_it_cannot_write(files, tmp_path, caplog):
    checksums = Checksums(base_dir=tmp_path).compute(files)
    blocked = tmp_path / "blocked"
    blocked.write_text("a file, not a directory")

    assert Checksums(base_dir=tmp_path, cache_file=blocked / "checksums.parquet").verify(checksums) == []
    assert "cannot write the checksum cache" in caplog.text


def test_a_file_input_records_its_checksums_and_round_trips(files):
    data_input = FileInput(files=files)
    adf = data_input.load()

    assert adf.collect().height == 4
    assert data_input.checksums == Checksums().compute(files)

    description = data_input.describe()
    assert description["class"] == "damast.core.data_input.FileInput"

    again = DataInput.create(description)
    assert isinstance(again, FileInput)
    assert again.describe() == description
    assert again.load().collect().height == 4


def test_a_changed_file_stops_a_reload_unless_told_otherwise(files):
    data_input = FileInput(files=files)
    data_input.load()
    description = data_input.describe()

    _write(files[0], pl.DataFrame({"mmsi": [9], "value": [0.0]}))

    with pytest.raises(ValueError, match="changed since they were recorded"):
        DataInput.create(description).load()

    lenient = DataInput.create({**description, "verify": False})
    lenient.load()

    assert len(lenient.mismatches) == 1
    assert lenient.describe()["mismatches"] == lenient.mismatches


def test_paths_become_a_file_input(files):
    assert DataInput.create(files[0]).files == [files[0]]
    assert DataInput.create([str(f) for f in files]).files == files


def test_only_a_data_input_class_is_created():
    with pytest.raises(TypeError, match="is not a DataInput"):
        DataInput.create({"class": "pathlib.Path"})


def test_a_file_checksum_validates_from_a_dictionary():
    checksum = FileChecksum.model_validate({"path": "a", "size": 1, "sha256": "00"})
    assert checksum.model_dump() == {"path": "a", "size": 1, "sha256": "00"}
