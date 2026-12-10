import datetime as dt
import logging
import os
from pathlib import Path

import polars as pl
import pytest

from damast.domains.maritime.ais import AISDataLake, AISVesselIndex, VesselSelection
from damast.domains.maritime.ais.vessel_index import VesselDay

MAPPING = """
aisdk:
  columns:
    mmsi: MMSI
    timestamp: '# Timestamp'
    latitude: Latitude
    longitude: Longitude
    heading: Heading
    cog: COG
    nav_status: Navigational status
    ship_type: Ship type
    name: Name
    call_sign: Callsign
    imo: IMO
barentswatch:
  columns:
    mmsi: mmsi
    timestamp: msgtime
    latitude: latitude
    longitude: longitude
"""


def _write(base: Path, source: str, day: dt.date, frame: pl.DataFrame) -> Path:
    folder = base / f"source={source}" / f"date={day.isoformat()}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{source}-{day.isoformat()}.parquet"
    frame.write_parquet(path)
    return path


def _aisdk_day(d: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "MMSI": [111, 111, 111, 222, 333],
            "# Timestamp": [f"0{d}/06/2026 10:00:00"] * 5,
            # 111: first row without a position, second without a course
            "Latitude": [0.0, 55.0, 55.2, 40.0, 60.0],
            "Longitude": [0.0, 10.0, 10.2, -70.0, 5.0],
            "Heading": [511, 511, 511, 90, 511],
            "COG": [360.0, 360.0, 33.0, 80.0, 360.0],
            "Navigational status": ["Moored", "Moored", "Under way using engine", "Undefined", "At anchor"],
            "Ship type": ["Undefined", "Tanker", "Tanker", "Cargo", "Fishing"],
            "Name": ["Unknown", "NORD STAR", "NORD STAR", "ATLANTIC", None],
            "Callsign": ["OXAB2", "OXAB2", "OXAB2", None, None],
            "IMO": ["IMO 9074729", None, None, None, None],
        }
    )


@pytest.fixture
def lake_dir(tmp_path) -> Path:
    base = tmp_path / "lake"
    for d in (1, 2):
        _write(base, "aisdk", dt.date(2026, 6, d), _aisdk_day(d))

    _write(
        base,
        "barentswatch",
        dt.date(2026, 6, 2),
        pl.DataFrame(
            {
                "mmsi": [111, 444],
                "msgtime": ["2026-06-02T13:00:00Z"] * 2,
                "latitude": [56.0, 70.0],
                "longitude": [11.0, 20.0],
            }
        ),
    )
    (base / "source-mapping.yaml").write_text(MAPPING)
    return base


@pytest.fixture
def index(lake_dir, tmp_path) -> AISVesselIndex:
    index = AISVesselIndex(AISDataLake(lake_dir), tmp_path / "cache")
    index.refresh()
    return index


def test_vessel_day_from_file(lake_dir):
    lake = AISDataLake(lake_dir)
    file = next(lake.matching_files(sources=["aisdk"]))[2]
    rows = VesselDay.from_file(lake, "aisdk", dt.date(2026, 6, 1), file)

    assert rows.schema == VesselDay.SCHEMA
    assert rows["mmsi"].to_list() == [111, 222, 333]

    vessel = rows.row(0, named=True)
    assert vessel["n_rows"] == 3
    # (0, 0) is not a valid position
    assert (vessel["min_lat"], vessel["max_lat"]) == (55.0, 55.2)
    # The first report with a valid position and course
    assert (vessel["first_lat"], vessel["first_lon"], vessel["first_course"]) == (55.2, 10.2, 33.0)
    assert vessel["sample_row"] == 2
    assert vessel["name"] == "NORD STAR"
    assert vessel["ship_type"] == 80
    assert vessel["nav_status"] == 5
    assert vessel["call_sign"] == "OXAB2"
    assert vessel["imo"] == 9074729

    # Without a course anywhere: the first valid position, no course
    vessel = rows.row(2, named=True)
    assert (vessel["first_lat"], vessel["first_course"], vessel["sample_row"]) == (60.0, None, 4)
    assert vessel["ship_type"] == 30

    # A source mapping no static columns
    file = next(lake.matching_files(sources=["barentswatch"]))[2]
    rows = VesselDay.from_file(lake, "barentswatch", dt.date(2026, 6, 2), file)
    assert rows["name"].null_count() == 2


def test_refresh_is_incremental(lake_dir, tmp_path):
    cache = tmp_path / "cache"
    first = AISVesselIndex(AISDataLake(lake_dir), cache).refresh()
    assert (first.files, first.read, first.removed) == (3, 3, 0)

    # A new instance reads the saved index
    index = AISVesselIndex(AISDataLake(lake_dir), cache)
    assert index.refresh().read == 0
    assert index.frame.height == 3 + 3 + 2

    # A changed file is read again
    changed = next(AISDataLake(lake_dir).matching_files(sources=["barentswatch"]))[2]
    pl.DataFrame({"mmsi": [555], "msgtime": ["x"], "latitude": [1.0], "longitude": [1.0]}).write_parquet(changed)
    os.utime(changed, ns=(0, 0))
    assert index.refresh().read == 1
    assert 555 in index.frame["mmsi"].to_list()

    # A removed file
    changed.unlink()
    stats = index.refresh()
    assert (stats.read, stats.removed) == (0, 1)

    # A changed mapping reads all files again
    (lake_dir / "source-mapping.yaml").write_text(MAPPING + "\n# edited\n")
    assert index.refresh().read == 2


def test_an_interrupted_refresh_continues_from_its_checkpoint(lake_dir, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    read = []
    original = VesselDay.from_file.__func__

    def stopped_at_the_third_file(cls, lake, source, day, file):
        if len(read) == 2:
            raise KeyboardInterrupt
        read.append(file)
        return original(cls, lake, source, day, file)

    monkeypatch.setattr(VesselDay, "from_file", classmethod(stopped_at_the_third_file))
    with pytest.raises(KeyboardInterrupt):
        AISVesselIndex(AISDataLake(lake_dir), cache).refresh(checkpoint_seconds=0)
    monkeypatch.undo()

    # the files read before the interruption were saved, so only the rest is read
    resumed = AISVesselIndex(AISDataLake(lake_dir), cache)
    stats = resumed.refresh()
    assert (stats.files, stats.read) == (3, 1)
    assert resumed.frame.equals(AISVesselIndex(AISDataLake(lake_dir), tmp_path / "whole").refresh() and
                                AISVesselIndex(AISDataLake(lake_dir), tmp_path / "whole")._load_cached())


def test_refresh_skips_unmapped_sources_corrupt_and_misplaced_files(lake_dir, tmp_path, caplog):
    _write(lake_dir, "unmapped", dt.date(2026, 6, 1), pl.DataFrame({"x": [1]}))
    corrupt = lake_dir / "source=aisdk" / "date=2026-06-03" / "corrupt.parquet"
    corrupt.parent.mkdir()
    corrupt.write_bytes(b"not parquet")
    (lake_dir / "source=aisdk" / "loose.parquet").write_bytes(b"")

    with caplog.at_level(logging.WARNING):
        stats = AISVesselIndex(AISDataLake(lake_dir), tmp_path / "cache").refresh()

    assert "no mapping for source='unmapped'" in caplog.text
    assert "skipping" in caplog.text
    assert (stats.files, stats.skipped) == (4, 1)


def test_index_of_selected_sources(lake_dir, tmp_path):
    lake, sources = AISDataLake.from_folder(lake_dir / "source=barentswatch")
    index = AISVesselIndex(lake, tmp_path / "cache", sources=sources)
    index.refresh()
    assert index.frame["source"].unique().to_list() == ["barentswatch"]


def test_sources_and_summary(index):
    sources = index.sources()
    assert [s.name for s in sources] == ["aisdk", "barentswatch"]
    aisdk = sources[0]
    assert (aisdk.n_files, aisdk.n_mmsis, aisdk.n_rows) == (2, 3, 10)
    assert (aisdk.first_day, aisdk.last_day) == (dt.date(2026, 6, 1), dt.date(2026, 6, 2))
    assert aisdk.annotations == {}

    summary = index.summary()
    assert (summary["n_files"], summary["n_mmsis"], summary["n_rows"]) == (3, 4, 12)
    assert summary["bbox"] == (-70.0, 40.0, 20.0, 70.0)


def test_vessels(index):
    vessels = index.vessels()
    assert vessels["mmsi"].to_list() == [111, 222, 333, 444]

    vessel = vessels.row(0, named=True)
    assert vessel["sources"] == ["aisdk", "barentswatch"]
    assert (vessel["n_sources"], vessel["n_days"], vessel["n_rows"]) == (2, 2, 7)
    assert (vessel["name"], vessel["ship_type"], vessel["imo"]) == ("NORD STAR", 80, 9074729)


@pytest.mark.parametrize(
    "selection, mmsis",
    [
        (VesselSelection(sources=("barentswatch",)), [111, 444]),
        (VesselSelection(mmsis=(222,)), [222]),
        (VesselSelection(date_from=dt.date(2026, 6, 2), sources=("aisdk",)), [111, 222, 333]),
        (VesselSelection(bbox=(0.0, 50.0, 15.0, 65.0)), [111, 333]),
        (VesselSelection(search="nord"), [111]),
        (VesselSelection(search="44"), [444]),
        (VesselSelection(ship_types=(70,)), [222]),
        (VesselSelection(ship_types=(-1,)), [444]),
        (VesselSelection(nav_statuses=(1,)), [333]),
        (VesselSelection(nav_statuses=(-1,)), [111, 444]),
        (VesselSelection(min_sources=2), [111]),
    ],
)
def test_selection(index, selection, mmsis):
    assert index.vessels(selection)["mmsi"].sort().to_list() == mmsis


def test_coverage_estimate_and_resolve(index):
    selection = VesselSelection(mmsis=(111,), date_from=dt.date(2026, 6, 2))

    coverage = index.coverage(selection)
    # Ignores the selection's dates
    assert coverage.select("day", "source", "n_rows").rows() == [
        (dt.date(2026, 6, 1), "aisdk", 3),
        (dt.date(2026, 6, 2), "aisdk", 3),
        (dt.date(2026, 6, 2), "barentswatch", 1),
    ]

    estimate = index.estimate(selection)
    assert (estimate.n_files, estimate.n_rows, estimate.n_mmsis) == (2, 4, 1)
    assert estimate.per_source == {"aisdk": (1, 3), "barentswatch": (1, 1)}

    parts = index.resolve(selection)
    assert list(parts) == ["aisdk", "barentswatch"]
    assert [(p.parent.name, mmsi) for p, mmsi in parts["aisdk"]] == [("date=2026-06-02", 111)]


def test_an_unrefreshed_index_is_empty(lake_dir, tmp_path):
    index = AISVesselIndex(AISDataLake(lake_dir), tmp_path / "cache")
    assert index.frame.is_empty()
    assert index.vessels().is_empty()
    assert index.sources() == []


def test_cells_count_the_valid_positions(index):
    for row in index.frame.iter_rows(named=True):
        if row["min_lat"] is None:
            assert row["cells"] is None
            continue

        assert row["cells"] == sorted(row["cells"])
        assert len(row["cells"]) == len(row["cell_rows"])

    # 111 on an aisdk day: 3 rows, (0, 0) is not a valid position
    vessel = index.frame.filter((pl.col("mmsi") == 111) & (pl.col("source") == "aisdk")).row(0, named=True)
    assert sum(vessel["cell_rows"]) == 2


@pytest.fixture
def travelling_index(tmp_path) -> AISVesselIndex:
    """A vessel at both ends of a long box on one day, and one on each side of the antimeridian."""
    base = tmp_path / "lake"
    _write(
        base,
        "barentswatch",
        dt.date(2026, 6, 1),
        pl.DataFrame(
            {
                "mmsi": [111, 111, 111, 222, 333],
                "msgtime": ["2026-06-01T00:00:00Z"] * 5,
                "latitude": [55.0, 55.0, 60.0, -10.0, 10.0],
                "longitude": [5.0, 5.0, 15.0, 179.9, -179.9],
            }
        ),
    )
    (base / "source-mapping.yaml").write_text(MAPPING)
    index = AISVesselIndex(AISDataLake(base), tmp_path / "cache")
    index.refresh()
    return index


def test_area_selects_by_cells_not_by_bounding_box(travelling_index):
    # Inside 111's bounding box, but none of its positions
    assert travelling_index.vessels(VesselSelection(bbox=(9.0, 57.0, 11.0, 58.0))).is_empty()

    # Around one of its positions
    selection = VesselSelection(bbox=(4.9, 54.9, 5.1, 55.1))
    assert travelling_index.vessels(selection)["mmsi"].to_list() == [111]
    # Only the positions in the area's cells count
    assert travelling_index.estimate(selection).n_rows == 2


def test_area_across_the_antimeridian(travelling_index):
    selection = VesselSelection(bbox=(179.0, -20.0, -179.0, 20.0))
    assert travelling_index.vessels(selection)["mmsi"].sort().to_list() == [222, 333]
    assert travelling_index.vessels(VesselSelection(bbox=(-180.0, -90.0, 180.0, 90.0))).height == 3


def test_an_old_index_version_is_rebuilt(lake_dir, tmp_path):
    cache = tmp_path / "cache"
    AISVesselIndex(AISDataLake(lake_dir), cache).refresh()

    meta = cache / "vessel-index.json"
    meta.write_text(meta.read_text().replace('"version": 2', '"version": 1'))
    assert AISVesselIndex(AISDataLake(lake_dir), cache).refresh().read == 3
