import datetime as dt
import logging
from pathlib import Path

import polars as pl
import pytest

from damast.domains.maritime.ais import AISDataLake

MAPPING = """
aisdk:
  timestamp_format: "%d/%m/%Y %H:%M:%S"
  columns:
    mmsi: MMSI
    timestamp: '# Timestamp'
    latitude: Latitude
    longitude: Longitude
barentswatch:
  scale:
    draught: 0.1
  columns:
    mmsi: mmsi
    timestamp: msgtime
    latitude: latitude
    longitude: longitude
    draught: draught
"""


def _write(base: Path, source: str, day: dt.date, frame: pl.DataFrame) -> Path:
    folder = base / f"source={source}" / f"date={day.isoformat()}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{source}-{day.isoformat()}.parquet"
    frame.write_parquet(path)
    return path


@pytest.fixture
def lake_dir(tmp_path) -> Path:
    base = tmp_path / "lake"
    for d in (1, 2, 3):
        _write(
            base,
            "aisdk",
            dt.date(2026, 6, d),
            pl.DataFrame(
                {
                    "MMSI": [111, 111, 222],
                    "# Timestamp": [f"0{d}/06/2026 10:00:00", f"0{d}/06/2026 12:00:00", f"0{d}/06/2026 11:00:00"],
                    "Latitude": [55.0, 55.1, 40.0],
                    "Longitude": [10.0, 10.1, -70.0],
                }
            ),
        )
    for d in (2, 3):
        _write(
            base,
            "barentswatch",
            dt.date(2026, 6, d),
            pl.DataFrame(
                {
                    "mmsi": [111],
                    "msgtime": [f"2026-06-0{d}T13:00:00.000+02:00"],
                    "latitude": [56.0],
                    "longitude": [11.0],
                    "draught": [75],
                }
            ),
        )
    (base / "source=barentswatch" / "notes.txt").write_text("not a day")
    (base / "source-mapping.yaml").write_text(MAPPING)
    return base


def test_sources_and_time_intervals(lake_dir):
    lake = AISDataLake(lake_dir)
    assert lake.sources == {"aisdk", "barentswatch"}
    assert lake.time_intervals["aisdk"].from_date == dt.date(2026, 6, 1)
    assert lake.time_intervals["aisdk"].to_date == dt.date(2026, 6, 3)
    assert lake.time_intervals["barentswatch"].from_date == dt.date(2026, 6, 2)


def test_matching_files_by_source_and_days(lake_dir):
    lake = AISDataLake(lake_dir)
    found = list(lake.matching_files(dt.datetime(2026, 6, 2), dt.datetime(2026, 6, 3), sources=["barentswatch"]))
    assert [(s, d) for s, d, _ in found] == [
        ("barentswatch", dt.date(2026, 6, 2)),
        ("barentswatch", dt.date(2026, 6, 3)),
    ]
    assert len(list(lake.matching_files())) == 5
    assert list(lake.matching_files(sources=["unknown"])) == []
    assert [d for _, d, _ in lake.matching_files(to_time=dt.date(2026, 6, 1))] == [dt.date(2026, 6, 1)]


def test_an_empty_lake_has_no_sources(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        lake = AISDataLake(tmp_path)
        assert lake.sources == set()
    assert list(lake.matching_files()) == []
    assert lake.get_track(111).is_empty()
    assert "no mapping file" in caplog.text


def test_a_source_without_days_has_no_interval(lake_dir):
    (lake_dir / "source=empty").mkdir()
    lake = AISDataLake(lake_dir)
    assert "empty" in lake.sources
    assert "empty" not in lake.time_intervals


def test_missing_directory():
    with pytest.raises(FileNotFoundError, match="no such directory"):
        AISDataLake("/does/not/exist")


def test_mapping_rejects_unknown_canonical_columns(lake_dir):
    (lake_dir / "source-mapping.yaml").write_text("aisdk:\n  columns:\n    mmsi: MMSI\n    speed: SOG\n")
    with pytest.raises(ValueError, match="(?s)aisdk.*speed"):
        AISDataLake(lake_dir).refresh()


def test_source_mapping(lake_dir):
    lake = AISDataLake(lake_dir)
    assert lake.source_mapping("aisdk").columns["timestamp"] == "# Timestamp"
    assert lake.get_source_mapping("aisdk")["MMSI"] == "mmsi"
    assert "sog" in lake.source_mapping("aisdk").missing
    assert lake.source_mapping("unknown") is None
    with pytest.raises(ValueError):
        lake.get_source_mapping("unknown")


def test_get_track_parses_timestamps_scales_and_sorts(lake_dir):
    lake = AISDataLake(lake_dir)
    track = lake.get_track(111, columns=["mmsi", "timestamp", "latitude", "longitude", "draught"])
    assert track.schema["timestamp"] == pl.Datetime("us")
    assert track["timestamp"].is_sorted()
    assert track.height == 6 + 2
    bw = track.filter(pl.col("source") == "barentswatch")
    # 13:00 +02:00 is 11:00 UTC.
    assert bw["timestamp"].to_list()[0] == dt.datetime(2026, 6, 2, 11, 0)
    assert bw["draught"].to_list() == pytest.approx([7.5, 7.5])
    # aisdk has no draught column.
    assert track.filter(pl.col("source") == "aisdk")["draught"].null_count() == 6


def test_get_track_within_a_time_window(lake_dir):
    lake = AISDataLake(lake_dir)
    track = lake.get_track(111, dt.datetime(2026, 6, 2, 11), dt.datetime(2026, 6, 3, 10))
    assert track["timestamp"].to_list() == [
        dt.datetime(2026, 6, 2, 11),
        dt.datetime(2026, 6, 2, 12),
        dt.datetime(2026, 6, 3, 10),
    ]
    assert track["source"].to_list() == ["barentswatch", "aisdk", "aisdk"]


def test_by_mmsi_quickview(lake_dir):
    coverage = AISDataLake(lake_dir).by_mmsi_quickview()
    assert set(coverage) == {111, 222}
    assert coverage[111]["aisdk"].dates == [dt.date(2026, 6, d) for d in (1, 2, 3)]
    assert len(coverage[111]["aisdk"].files) == 3
    assert coverage[111]["barentswatch"].dates == [dt.date(2026, 6, 2), dt.date(2026, 6, 3)]
    assert set(coverage[222]) == {"aisdk"}


def test_folder_recognition(lake_dir, tmp_path):
    assert AISDataLake.is_lake(lake_dir)
    assert AISDataLake.is_source_dir(lake_dir / "source=aisdk")
    assert not AISDataLake.is_lake(lake_dir / "source=aisdk")
    assert not AISDataLake.is_source_dir(lake_dir)
    assert not AISDataLake.is_source_dir(lake_dir / "source-mapping.yaml")

    empty = tmp_path / "empty"
    empty.mkdir()
    assert not AISDataLake.is_lake(empty)


def test_from_folder(lake_dir, tmp_path):
    lake, sources = AISDataLake.from_folder(lake_dir)
    assert sources == ["aisdk", "barentswatch"]

    lake, sources = AISDataLake.from_folder(lake_dir / "source=barentswatch")
    assert lake.base_dir == lake_dir
    assert sources == ["barentswatch"]
    # The parent's mapping file applies
    assert lake.source_mapping("barentswatch").scale == {"draught": 0.1}

    # Any other directory is a lake without sources
    (tmp_path / "empty").mkdir()
    assert AISDataLake.from_folder(tmp_path / "empty")[1] == []

    with pytest.raises(FileNotFoundError):
        AISDataLake.from_folder(tmp_path / "nothing")


def test_misplaced_files(lake_dir):
    frame = pl.DataFrame({"MMSI": [1]})
    source_dir = lake_dir / "source=aisdk"
    frame.write_parquet(source_dir / "loose.parquet")
    (source_dir / "misc").mkdir()
    frame.write_parquet(source_dir / "misc" / "other.parquet")

    lake = AISDataLake(lake_dir)
    assert lake.misplaced_files("aisdk") == [source_dir / "loose.parquet", source_dir / "misc" / "other.parquet"]
    assert lake.misplaced_files("barentswatch") == []
    assert lake.misplaced_files("unknown") == []


def _move_into_year(lake_dir: Path, source: str, day: str, year: str | None = None) -> Path:
    """Move a day of a source into a year directory - that of its year unless given."""
    year_dir = lake_dir / f"source={source}" / f"year={year or day[:4]}"
    year_dir.mkdir(exist_ok=True)
    return (lake_dir / f"source={source}" / f"date={day}").rename(year_dir / f"date={day}")


def test_days_may_be_in_year_directories(lake_dir):
    flat = sorted(AISDataLake(lake_dir).matching_files())
    _move_into_year(lake_dir, "aisdk", "2026-06-01")
    _move_into_year(lake_dir, "aisdk", "2026-06-02")

    lake = AISDataLake(lake_dir)

    # in a year directory or not, a source has the same days and files
    assert [day for day, _ in lake.days("aisdk")] == [dt.date(2026, 6, d) for d in (1, 2, 3)]
    assert lake.time_intervals["aisdk"].from_date == dt.date(2026, 6, 1)
    found = list(lake.matching_files(sources=["aisdk"], to_time=dt.date(2026, 6, 2)))
    assert [(day, file.relative_to(lake_dir).as_posix()) for _, day, file in found] == [
        (dt.date(2026, 6, 1), "source=aisdk/year=2026/date=2026-06-01/aisdk-2026-06-01.parquet"),
        (dt.date(2026, 6, 2), "source=aisdk/year=2026/date=2026-06-02/aisdk-2026-06-02.parquet"),
    ]
    assert [(s, d) for s, d, _ in sorted(lake.matching_files())] == [(s, d) for s, d, _ in flat]
    assert lake.misplaced_files("aisdk") == []

    track = lake.get_track(111, sources=["aisdk"])
    assert track.height == 6


def test_a_day_outside_its_year_is_misplaced(lake_dir, caplog):
    source_dir = lake_dir / "source=aisdk"
    wrong = _move_into_year(lake_dir, "aisdk", "2026-06-01", year="2025")
    pl.DataFrame({"MMSI": [1]}).write_parquet(source_dir / "year=2025" / "loose.parquet")

    lake = AISDataLake(lake_dir)

    with caplog.at_level(logging.WARNING):
        assert [day for day, _ in lake.days("aisdk")] == [dt.date(2026, 6, 2), dt.date(2026, 6, 3)]
    assert "not of its year directory" in caplog.text
    assert lake.misplaced_files("aisdk") == [wrong / "aisdk-2026-06-01.parquet",
                                             source_dir / "year=2025" / "loose.parquet"]


def test_mapping_digest(lake_dir, tmp_path):
    lake = AISDataLake(lake_dir)
    digest = lake.mapping_digest
    assert len(digest) == 40
    assert lake.mapping_digest == digest

    (lake_dir / "source-mapping.yaml").write_text(MAPPING + "\n# edited\n")
    assert lake.mapping_digest != digest

    assert AISDataLake(tmp_path).mapping_digest == ""


def test_file_annotations(tmp_path):
    from damast.core.dataframe import AnnotatedDataFrame
    from damast.core.metadata import Annotation, DataSpecification, MetaData

    annotated = tmp_path / "annotated.parquet"
    metadata = MetaData(
        columns=[DataSpecification(name="mmsi")],
        annotations=[
            Annotation(name="provider", value="DMA"),
            Annotation(name="license", value="CC-BY"),
        ],
    )
    AnnotatedDataFrame(pl.DataFrame({"mmsi": [1]}), metadata).export(annotated)
    assert AISDataLake.file_annotations(annotated) == {"provider": "DMA", "license": "CC-BY"}

    plain = tmp_path / "plain.parquet"
    pl.DataFrame({"mmsi": [1]}).write_parquet(plain)
    assert AISDataLake.file_annotations(plain) is None


def _unsorted_barentswatch(lake_dir: Path) -> Path:
    # Ordered by time as text, not as time: 01:00+02:00 is 23:00 UTC of the day before
    return _write(
        lake_dir,
        "barentswatch",
        dt.date(2026, 6, 4),
        pl.DataFrame(
            {
                "mmsi": [222, 111, 111],
                "msgtime": ["2026-06-04T05:00:00Z", "2026-06-04T00:30:00Z", "2026-06-04T01:00:00+02:00"],
                "latitude": [1.0, 2.0, 3.0],
                "longitude": [1.0, 2.0, 3.0],
                "draught": [1, 2, 3],
            }
        ),
    )


def test_is_sorted(lake_dir):
    lake = AISDataLake(lake_dir)
    for source, _, file in lake.matching_files():
        assert lake.is_sorted(source, file)

    unsorted = _unsorted_barentswatch(lake_dir)
    assert not lake.is_sorted("barentswatch", unsorted)
    assert lake.is_sorted("barentswatch", unsorted, by=["latitude"])

    with pytest.raises(ValueError, match="maps no"):
        lake.is_sorted("barentswatch", unsorted, by=["sog"])


def test_ensure_sorted(lake_dir):
    unsorted = _unsorted_barentswatch(lake_dir)
    lake = AISDataLake(lake_dir)
    untouched = {file: file.stat().st_mtime_ns for _, _, file in lake.matching_files() if file != unsorted}

    assert lake.ensure_sorted(dry_run=True) == [unsorted]
    assert not lake.is_sorted("barentswatch", unsorted)

    assert lake.ensure_sorted() == [unsorted]
    frame = pl.read_parquet(unsorted)
    assert frame.columns == ["mmsi", "msgtime", "latitude", "longitude", "draught"]
    assert frame["latitude"].to_list() == [3.0, 2.0, 1.0]
    assert {file: file.stat().st_mtime_ns for file in untouched} == untouched
    assert lake.ensure_sorted() == []
    assert not list(unsorted.parent.glob(".*"))


def test_ensure_sorted_keeps_damast_metadata_and_skips_unmapped_sources(lake_dir, caplog):
    from damast.core.dataframe import AnnotatedDataFrame
    from damast.core.metadata import Annotation, DataSpecification, MetaData

    unsorted = _unsorted_barentswatch(lake_dir)
    metadata = MetaData(
        columns=[DataSpecification(name=c) for c in pl.read_parquet(unsorted).columns],
        annotations=[Annotation(name="provider", value="BarentsWatch")],
    )
    AnnotatedDataFrame(pl.read_parquet(unsorted), metadata).export(unsorted)
    _write(lake_dir, "unmapped", dt.date(2026, 6, 1), pl.DataFrame({"x": [2, 1]}))

    with caplog.at_level(logging.WARNING):
        assert AISDataLake(lake_dir).ensure_sorted() == [unsorted]

    assert "no mapping for source='unmapped'" in caplog.text
    assert AISDataLake.file_annotations(unsorted) == {"provider": "BarentsWatch"}
