import datetime as dt
from pathlib import Path

import polars as pl
import pytest
import yaml

from damast.core.dataprocessing import DAMAST_STATS_SUFFIX
from damast.core.data_input import DataInput
from damast.core.dataframe import AnnotatedDataFrame
from damast.core.partitions import RowsPerPartition
from damast.domains.maritime.ais import AISDataLake, AISLakeInput, AISVesselIndex, VesselSelection

MAPPING = """
aisdk:
  columns:
    mmsi: MMSI
    timestamp: '# Timestamp'
    latitude: Latitude
    longitude: Longitude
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


def _aisdk_day(day: int) -> pl.DataFrame:
    return pl.DataFrame({
        "MMSI": [111, 111, 222, 333],
        "# Timestamp": [f"0{day}/06/2026 10:0{minute}:00" for minute in (0, 1, 0, 0)],
        "Latitude": [55.0, 55.1, 40.0, 60.0],
        "Longitude": [10.0, 10.1, -70.0, 5.0],
    })


@pytest.fixture
def lake_dir(tmp_path) -> Path:
    base = tmp_path / "lake"
    for day in (1, 2):
        _write(base, "aisdk", dt.date(2026, 6, day), _aisdk_day(day))

    _write(base, "barentswatch", dt.date(2026, 6, 2), pl.DataFrame({
        "mmsi": [111, 444],
        "msgtime": ["2026-06-02T13:00:00Z"] * 2,
        "latitude": [56.0, 70.0],
        "longitude": [11.0, 20.0],
    }))

    (base / "source-mapping.yaml").write_text(MAPPING)
    return base


@pytest.fixture
def index(lake_dir, tmp_path) -> AISVesselIndex:
    index = AISVesselIndex(AISDataLake(lake_dir), tmp_path / "cache")
    index.refresh()
    return index


def test_lake_checksums_know_source_and_day(lake_dir):
    lake = AISDataLake(lake_dir)
    files = [file for _, _, file in lake.matching_files()]

    checksums = lake.checksums(files)

    assert [(c.source, c.day) for c in checksums] == [
        ("aisdk", dt.date(2026, 6, 1)),
        ("aisdk", dt.date(2026, 6, 2)),
        ("barentswatch", dt.date(2026, 6, 2)),
    ]
    assert checksums[0].path == "source=aisdk/date=2026-06-01/aisdk-2026-06-01.parquet"
    assert lake.verify(checksums) == []


def test_lake_checksums_reject_a_file_outside_the_lake(lake_dir, tmp_path):
    outside = tmp_path / "other.parquet"
    pl.DataFrame({"a": [1]}).write_parquet(outside)

    with pytest.raises(ValueError, match="not in a day directory"):
        AISDataLake(lake_dir).checksums([outside])


def test_lake_checksums_and_selections_in_year_directories(lake_dir, tmp_path):
    year_dir = lake_dir / "source=aisdk" / "year=2026"
    year_dir.mkdir()
    for day in ("2026-06-01", "2026-06-02"):
        (lake_dir / "source=aisdk" / f"date={day}").rename(year_dir / f"date={day}")
    lake = AISDataLake(lake_dir)

    checksums = lake.checksums(file for _, _, file in lake.matching_files(sources=["aisdk"]))

    assert [(c.source, c.day) for c in checksums] == [("aisdk", dt.date(2026, 6, 1)), ("aisdk", dt.date(2026, 6, 2))]
    assert checksums[0].path == "source=aisdk/year=2026/date=2026-06-01/aisdk-2026-06-01.parquet"
    assert lake.verify(checksums) == []

    # a day in the year directory of another year is not one of the lake's
    wrong = lake_dir / "source=aisdk" / "year=2025" / "date=2026-06-03"
    wrong.mkdir(parents=True)
    _aisdk_day(3).write_parquet(wrong / "aisdk-2026-06-03.parquet")
    with pytest.raises(ValueError, match="not in a day directory"):
        lake.checksums([wrong / "aisdk-2026-06-03.parquet"])

    index = AISVesselIndex(lake, tmp_path / "cache")
    index.refresh()
    data_input = AISLakeInput.from_selection(index, VesselSelection(sources=("aisdk",), mmsis=(111,)))
    assert data_input.load().collect().height == 4


def test_a_selection_reads_only_its_vessels(index):
    selection = VesselSelection(sources=("aisdk",), mmsis=(111, 222))
    data_input = AISLakeInput.from_selection(index, selection)

    frame = data_input.load().collect()

    assert sorted(frame["mmsi"].unique().to_list()) == [111, 222]
    assert set(frame["source"].unique().to_list()) == {"aisdk"}
    assert frame.height == 6
    assert frame.select("mmsi", "timestamp").equals(frame.select("mmsi", "timestamp").sort("mmsi", "timestamp"))
    assert len(data_input.checksums) == 2
    # vessel 333 is left out, so each file records the vessels read from it
    assert list(data_input.mmsis.values()) == [[111, 222], [111, 222]]


def test_a_file_whose_vessels_are_all_selected_is_read_in_full(index):
    data_input = AISLakeInput.from_selection(index, VesselSelection(sources=("barentswatch",)))

    assert data_input.mmsis == {}
    assert data_input.load().collect().height == 2


def test_the_checksum_cache_is_kept_next_to_the_index(index):
    AISLakeInput.from_selection(index)

    assert (index.cache_dir / AISLakeInput.CHECKSUM_CACHE_FILENAME).is_file()


def test_a_lake_input_round_trips_through_its_description(index):
    data_input = AISLakeInput.from_selection(index, VesselSelection(date_from=dt.date(2026, 6, 2)))
    description = data_input.describe()

    assert description["class"] == "damast.domains.maritime.ais.lake_input.AISLakeInput"

    again = DataInput.create(description)
    assert again.describe() == description
    assert again.load().collect().equals(data_input.load().collect())


def test_a_changed_lake_file_or_mapping_stops_a_reload(index, lake_dir):
    description = AISLakeInput.from_selection(index, VesselSelection(sources=("aisdk",))).describe()

    _write(lake_dir, "aisdk", dt.date(2026, 6, 1), _aisdk_day(1).head(2))
    with pytest.raises(ValueError, match="changed since they were recorded"):
        DataInput.create(description).load()

    lenient = DataInput.create({**description, "verify": False})
    lenient.load()
    assert lenient.mismatches[0].startswith("source=aisdk/date=2026-06-01/")

    (lake_dir / "source-mapping.yaml").write_text(MAPPING + "\n# edited\n")
    with pytest.raises(ValueError, match="mapping file"):
        DataInput.create(description).load()


def _moving_vessels_lake(base: Path, vessels: int = 8) -> Path:
    """A lake of one source whose vessels each sail a straight line for 40 minutes, reporting every 30 s."""
    start = dt.datetime(2026, 6, 1, 10, 0)
    rows = []
    for mmsi in range(100, 100 + vessels):
        for k in range(80):
            rows.append({
                "mmsi": mmsi,
                "timestamp": start + dt.timedelta(seconds=30 * k),
                "latitude": 55.0 + 0.0005 * k * (mmsi % 3 + 1),
                "longitude": 10.0 + 0.0008 * k,
            })

    _write(base, "sim", dt.date(2026, 6, 1), pl.DataFrame(rows))
    (base / "source-mapping.yaml").write_text("\n".join([
        "sim:",
        "  columns:",
        "    mmsi: mmsi",
        "    timestamp: timestamp",
        "    latitude: latitude",
        "    longitude: longitude",
    ]) + "\n")
    return base


def test_an_experiment_trains_on_a_lake_selection_and_reruns_from_its_report(tmp_path):
    from damast.core.dataprocessing import DataProcessingPipeline
    from damast.domains.maritime.transformers import TrackCoordinates
    from damast.ml.experiments import Experiment, TemporalForecastTask, TrainingParameters
    from damast.ml.models.base import ModelInstanceDescription
    from damast.ml.models.baselines import ConstantVelocity

    lake = AISDataLake(_moving_vessels_lake(tmp_path / "lake"))
    index = AISVesselIndex(lake, tmp_path / "cache")
    index.refresh()

    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path).add(
        "track", TrackCoordinates(),
        name_mappings={"group": "mmsi", "sort": "timestamp", "lat": "latitude", "lon": "longitude"})
    targets = ["track_east_km", "track_north_km"]
    task = TemporalForecastTask(
        label="lake", pipeline=pipeline, features=targets, targets=targets,
        models=[ModelInstanceDescription(ConstantVelocity, {
            "position_features": targets, "window": "10m", "forecast_horizon": "4m", "forecast_length": 2})],
        group_column="mmsi", timestamp_column="timestamp",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
        max_gap="5m", target_reference="last_input",
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1))

    data_input = AISLakeInput.from_selection(index, VesselSelection(sources=("sim",)))
    experiment = Experiment(learning_task=task, input_data=data_input, output_directory=tmp_path / "runs",
                            batch_size=4, evaluation_steps=None, seed=7)
    report = experiment.run()

    rerun = Experiment.from_file(report)
    assert isinstance(rerun.input_data, AISLakeInput)
    assert rerun.input_data.describe() == data_input.describe()
    assert rerun.environment["damast"]["version"]
    assert "polars" in rerun.environment["packages"]

    metrics = experiment._evaluation_report["ConstantVelocity-lake"]["metrics"]
    # straight lines at constant speed: dead reckoning is exact - but for float32 and the curvature, within 1 m
    assert metrics["windows"] > 0
    assert metrics["ade"] == pytest.approx(0.0, abs=1e-3)

    rerun_report = rerun.run()
    assert Experiment.from_file(rerun_report)._evaluation_report == experiment._evaluation_report

    _write(lake.base_dir, "sim", dt.date(2026, 6, 1), pl.DataFrame({
        "mmsi": [100], "timestamp": [dt.datetime(2026, 6, 1)], "latitude": [0.0], "longitude": [0.0]}))
    with pytest.raises(ValueError, match="changed since they were recorded"):
        Experiment.from_file(report).run()


def test_features_computed_in_parts_are_those_of_one_run(tmp_path):
    from damast.domains.maritime.transformers import KinematicsPipeline, TrackCoordinates
    from damast.ml.experiments import Experiment, TemporalForecastTask, TrainingParameters
    from damast.ml.models.base import ModelInstanceDescription
    from damast.ml.models.baselines import ConstantVelocity

    lake = AISDataLake(_moving_vessels_lake(tmp_path / "lake", vessels=7))
    index = AISVesselIndex(lake, tmp_path / "cache")
    index.refresh()

    def run(partitions: int | RowsPerPartition) -> tuple[pl.DataFrame, dict, dict, dict]:
        base_dir = tmp_path / ("partitions-rows" if isinstance(partitions, RowsPerPartition) else "partitions-1")
        pipeline = KinematicsPipeline.kinematics("kinematics", base_dir).add(
            "track", TrackCoordinates(),
            name_mappings={"group": "mmsi", "sort": "timestamp", "lat": "latitude", "lon": "longitude"})
        targets = ["track_east_km", "track_north_km"]
        task = TemporalForecastTask(
            label="lake", pipeline=pipeline, features=["speed", *targets], targets=targets,
            models=[ModelInstanceDescription(ConstantVelocity, {
                "position_features": targets, "window": "10m", "forecast_horizon": "4m", "forecast_length": 2})],
            group_column="mmsi", timestamp_column="timestamp",
            window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
            max_gap="5m", target_reference="last_input",
            training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1))

        experiment = Experiment(learning_task=task,
                                input_data=AISLakeInput.from_selection(index, VesselSelection(sources=("sim",))),
                                output_directory=base_dir, batch_size=4, evaluation_steps=None, seed=7,
                                partitions=partitions)
        report = Path(experiment.run())

        features = AnnotatedDataFrame.from_file(report.parent / Experiment.FEATURES_FILENAME)
        stats = yaml.safe_load((base_dir / f"kinematics{DAMAST_STATS_SUFFIX}").read_text())["steps"]
        return features.collect(), dict(features.metadata), stats, experiment._evaluation_report

    frame, metadata, stats, evaluation = run(partitions=1)
    # 7 vessels of 77 rows each: at most 200 rows per part makes 3 parts
    frame_in_parts, metadata_in_parts, stats_in_parts, evaluation_in_parts = run(
        partitions=RowsPerPartition(max_rows=200))

    assert frame.height > 0
    assert frame_in_parts.equals(frame)
    # statistics summed over several files differ only in the last digits
    assert metadata_in_parts == _approx(metadata)
    for step, statistics in stats.items():
        for name in ("input_dataframe_length", "output_dataframe_length", "rows_removed"):
            assert stats_in_parts[step][name] == statistics[name], (step, name)
    assert evaluation_in_parts == evaluation
    report = next((tmp_path / "partitions-rows").rglob("experiment-report.yaml"))
    recorded = yaml.safe_load(report.read_text())
    assert recorded["partitions"] == {"class": "damast.core.partitions.RowsPerPartition", "max_rows": 200}
    assert recorded["partitioned"]["column"] == "mmsi"
    assert len(recorded["partitioned"]["parts"]) == 3

    rerun = Experiment.from_file(report)
    assert isinstance(rerun.partitions, RowsPerPartition)
    assert rerun.partitions.max_rows == 200


def _approx(value):
    if isinstance(value, dict):
        return {key: _approx(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_approx(item) for item in value]
    if isinstance(value, float):
        return pytest.approx(value, rel=1e-9)
    return value


def test_an_experiment_refuses_parts_its_pipeline_cannot_run_in(index, tmp_path):
    from damast.core.dataprocessing import DataProcessingPipeline
    from damast.data_handling.transformers.augmenters import Lag
    from damast.ml.experiments import Experiment, TemporalForecastTask
    from damast.ml.models.base import ModelInstanceDescription
    from damast.ml.models.baselines import ConstantVelocity

    # grouped by time, not by vessel
    pipeline = DataProcessingPipeline(name="across", base_dir=tmp_path).add(
        "previous", Lag(1), name_mappings={"group": "timestamp", "sort": "mmsi", "x": "latitude", "out": "lag"})
    task = TemporalForecastTask(
        label="lake", pipeline=pipeline, features=["latitude"], targets=["latitude"],
        models=[ModelInstanceDescription(ConstantVelocity, {
            "position_features": ["latitude"], "window": "10m", "forecast_horizon": "4m", "forecast_length": 2})],
        group_column="mmsi", timestamp_column="timestamp",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2, max_gap="5m")

    experiment = Experiment(learning_task=task, input_data=AISLakeInput.from_selection(index),
                            output_directory=tmp_path / "runs", partitions=2)
    with pytest.raises(ValueError, match=r"the steps \['previous'\] may combine rows with different 'mmsi'"):
        experiment.run()

    with pytest.raises(ValueError, match="a number of parts must be at least 1"):
        Experiment(learning_task=task, input_data=AISLakeInput.from_selection(index), partitions=0)
