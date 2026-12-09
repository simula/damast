import datetime as dt
from pathlib import Path

import polars as pl
import pytest
import yaml

from damast.core.dataprocessing import DAMAST_STATS_SUFFIX, DataProcessingPipeline
from damast.core.data_input import Checksums, DataInput
from damast.core.dataframe import AnnotatedDataFrame
from damast.core.partitions import RowsPerPartition
from damast.data_handling.transformers.augmenters import OneHot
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


def test_an_input_from_the_lake_needs_no_index(index, lake_dir, tmp_path):
    lake = AISDataLake(lake_dir)
    from_index = AISLakeInput.from_selection(index, VesselSelection(sources=("aisdk",)))

    direct = AISLakeInput.from_lake(lake, sources=["aisdk"], cache_file=tmp_path / "checksums.parquet")

    assert direct.load().collect().equals(from_index.load().collect())
    assert [c.path for c in direct.checksums] == [c.path for c in from_index.checksums]
    assert (tmp_path / "checksums.parquet").is_file()

    one_day = AISLakeInput.from_lake(lake, sources=["aisdk"], date_from=dt.date(2026, 6, 2))
    assert [c.day for c in one_day.checksums] == [dt.date(2026, 6, 2)]

    with pytest.raises(ValueError, match="no file of"):
        AISLakeInput.from_lake(lake, sources=["aisdk"], date_from=dt.date(2027, 1, 1))


def test_an_input_from_the_lake_verifies_its_files_by_the_cache(lake_dir, tmp_path, monkeypatch):
    lake = AISDataLake(lake_dir)
    cache = tmp_path / "checksums.parquet"
    data_input = AISLakeInput.from_lake(lake, sources=["aisdk"], cache_file=cache)

    reloaded = DataInput.create(data_input.describe())
    assert reloaded.cache_file == cache

    hashed = []
    original = Checksums.sha256.__func__
    monkeypatch.setattr(Checksums, "sha256", classmethod(lambda cls, path: hashed.append(path) or original(cls, path)))

    reloaded.load()
    assert hashed == []

    # a verification by the cache still notices a changed file - same size, other content
    changed = lake_dir / data_input.checksums[0].path
    content = bytearray(changed.read_bytes())
    content[len(content) // 2] ^= 1
    changed.write_bytes(bytes(content))
    with pytest.raises(ValueError, match="changed since they were recorded"):
        reloaded.load()

    assert hashed == [changed]


def test_an_input_from_the_lake_decodes_a_status_reported_as_text(tmp_path):
    base = tmp_path / "lake"
    _write(base, "aisdk", dt.date(2026, 6, 1), _aisdk_day(1).with_columns(
        pl.Series("Navigational status", ["Under way using engine", "Moored", "Unknown value", None])))
    _write(base, "barentswatch", dt.date(2026, 6, 1), pl.DataFrame({
        "mmsi": [444],
        "msgtime": ["2026-06-01T13:00:00Z"],
        "latitude": [70.0],
        "longitude": [20.0],
        "navigationalStatus": [7],
    }))
    mapping = yaml.safe_load(MAPPING)
    mapping["aisdk"]["columns"]["nav_status"] = "Navigational status"
    mapping["barentswatch"]["columns"]["nav_status"] = "navigationalStatus"
    (base / "source-mapping.yaml").write_text(yaml.dump(mapping))

    adf = AISLakeInput.from_lake(AISDataLake(base)).load()
    frame = adf.collect()

    assert frame.schema["nav_status"] == pl.Int64
    assert dict(zip(frame["latitude"], frame["nav_status"], strict=True)) == {
        55.0: 0,
        55.1: 5,
        40.0: 15,
        60.0: None,
        70.0: 7,
    }

    status = {str(code): [code] for code in range(9)} | {"other": list(range(9, 15))}
    pipeline = DataProcessingPipeline(name="status", base_dir=tmp_path).add("status", OneHot(status, unmatched=True),
                                                                           name_mappings={"x": "nav_status"})
    one_hot = pipeline.transform(df=adf).collect()
    assert one_hot["nav_status_5"].to_list() == [float(code == 5) for code in frame["nav_status"]]


def test_an_input_from_the_lake_filters_vessels_and_rows(lake_dir):
    lake = AISDataLake(lake_dir)

    data_input = AISLakeInput.from_lake(lake, mmsis=[111, 444], where="latitude > 55.05 OR source = 'barentswatch'")
    frame = data_input.load().collect()

    assert sorted(frame.select("mmsi", "source").unique().rows()) == [(111, "aisdk"), (111, "barentswatch"),
                                                                       (444, "barentswatch")]
    assert frame.filter(pl.col("source") == "aisdk")["latitude"].to_list() == [55.1, 55.1]

    # the filter is part of the description, so a report reproduces it
    again = DataInput.create(data_input.describe())
    assert again.where == data_input.where
    assert again.selection.mmsis == (111, 444)
    assert again.load().collect().equals(frame)

    with pytest.raises(Exception):
        AISLakeInput.from_lake(lake, where="latitude >")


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


@pytest.fixture
def committed_damast(monkeypatch):
    """damast as if run from a checkout without uncommitted changes - so that features are stored and reused."""
    from damast.utils.environment import Environment

    monkeypatch.setattr(Environment, "git_state", classmethod(lambda cls, directory: {"commit": "c0ffee",
                                                                                      "dirty": False}))


def _stage_experiment(tmp_path: Path, index: AISVesselIndex, features: tuple[str, ...] = ("speed",), **kwargs):
    from damast.domains.maritime.transformers import KinematicsPipeline, TrackCoordinates
    from damast.ml.experiments import Experiment, TemporalForecastTask, TrainingParameters
    from damast.ml.models.base import ModelInstanceDescription
    from damast.ml.models.baselines import ConstantVelocity

    base_dir = tmp_path / "runs"
    pipeline = KinematicsPipeline.kinematics("kinematics", base_dir).add(
        "track", TrackCoordinates(),
        name_mappings={"group": "mmsi", "sort": "timestamp", "lat": "latitude", "lon": "longitude"})
    targets = ["track_east_km", "track_north_km"]
    task = TemporalForecastTask(
        label="lake", pipeline=pipeline, features=[*features, *targets], targets=targets,
        models=[ModelInstanceDescription(ConstantVelocity, {
            "position_features": targets, "window": "10m", "forecast_horizon": "4m", "forecast_length": 2})],
        group_column="mmsi", timestamp_column="timestamp",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
        max_gap="5m", target_reference="last_input",
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1))

    return Experiment(learning_task=task,
                      input_data=AISLakeInput.from_selection(index, VesselSelection(sources=("sim",))),
                      output_directory=base_dir, batch_size=4, evaluation_steps=None, seed=7, **kwargs)


@pytest.fixture
def sim_index(tmp_path) -> AISVesselIndex:
    index = AISVesselIndex(AISDataLake(_moving_vessels_lake(tmp_path / "lake", vessels=7)), tmp_path / "cache")
    index.refresh()
    return index


def _features_of(report) -> pl.DataFrame:
    from damast.ml.experiments import Experiment

    return pl.read_parquet(Path(report).parent / Experiment.FEATURES_FILENAME)


def test_a_rerun_reuses_the_features_of_a_run(tmp_path, sim_index, committed_damast, monkeypatch):
    from damast.ml.experiments import Experiment

    first = _stage_experiment(tmp_path, sim_index)
    report = first.run()
    recorded = first.protocol

    assert [record.stage for record in recorded.records] == ["input", "features", "split"]
    assert not recorded.get("features").reused
    assert (tmp_path / "runs" / Experiment.STAGES_DIRNAME / "features" / recorded.get("features").key).is_dir()

    def no_computation(*args, **kwargs):
        raise AssertionError("the features were computed again")

    monkeypatch.setattr(Experiment, "compute_features", no_computation)
    second = _stage_experiment(tmp_path, sim_index)
    second_report = second.run()

    assert second.protocol.get("features").reused
    assert second.protocol.get("features").digest == recorded.get("features").digest
    assert second.protocol.get("split").digest == recorded.get("split").digest
    assert _features_of(second_report).equals(_features_of(report))
    assert second._evaluation_report == first._evaluation_report
    # the reused run's report records the stage as reused
    assert Experiment.from_file(second_report).protocol.get("features").reused


def test_what_determines_the_features_changes_their_key(tmp_path, sim_index, committed_damast, monkeypatch):
    from damast.core.dataprocessing import DataProcessingPipeline

    first = _stage_experiment(tmp_path, sim_index)
    first.run()
    key = first.protocol.get("features").key

    def key_of(experiment) -> str:
        experiment.run()
        return experiment.protocol.get("features").key

    # the parts do not change the features
    assert key_of(_stage_experiment(tmp_path, sim_index, partitions=RowsPerPartition(max_rows=200))) == key

    other_columns = _stage_experiment(tmp_path, sim_index, features=())
    assert key_of(other_columns) != key
    assert not other_columns.protocol.get("features").reused

    original = DataProcessingPipeline.source_digest.__func__
    monkeypatch.setattr(DataProcessingPipeline, "source_digest",
                        classmethod(lambda cls, klass: "changed" if klass.__name__ == "TrackCoordinates"
                                    else original(cls, klass)))
    changed_code = _stage_experiment(tmp_path, sim_index)
    assert key_of(changed_code) != key
    changed = [part for part, value in changed_code.protocol.get("features").determined_by.items()
               if value != first.protocol.get("features").determined_by.get(part)]
    assert len(changed) == 1
    assert changed[0].endswith(".track")
    monkeypatch.undo()


def test_changed_input_files_change_the_key(tmp_path, sim_index, committed_damast):
    first = _stage_experiment(tmp_path, sim_index)
    first.run()

    file = next((tmp_path / "lake").rglob("*.parquet"))
    pl.read_parquet(file).with_columns(pl.col("latitude") + 0.001).write_parquet(file)
    sim_index.refresh()
    second = _stage_experiment(tmp_path, sim_index)
    second.run()

    assert second.protocol.get("input").key != first.protocol.get("input").key
    assert second.protocol.get("features").key != first.protocol.get("features").key
    assert not second.protocol.get("features").reused


def test_features_of_uncommitted_code_are_not_stored(tmp_path, sim_index, monkeypatch):
    from damast.ml.experiments import Experiment
    from damast.utils.environment import Environment

    monkeypatch.setattr(Environment, "git_state", classmethod(lambda cls, directory: {"commit": "c0ffee",
                                                                                      "dirty": True}))
    experiment = _stage_experiment(tmp_path, sim_index)
    experiment.run()

    assert not experiment.protocol.get("features").reusable
    assert not (tmp_path / "runs" / Experiment.STAGES_DIRNAME).exists()


def test_a_run_is_verified_by_a_full_rerun(tmp_path, sim_index, committed_damast):
    from damast.ml.experiments import Experiment
    from damast.ml.protocol import Protocol

    report = Path(_stage_experiment(tmp_path, sim_index).run())

    comparisons = Experiment.verify(report, output_directory=tmp_path / "verify")

    assert [(c.stage, c.status) for c in comparisons] == [
        ("input", Protocol.SAME),
        ("features", Protocol.SAME),
        ("split", Protocol.SAME),
    ]
    # the rerun reused nothing
    rerun_report = next((tmp_path / "verify").rglob("experiment-report.yaml"))
    assert not Experiment.from_file(rerun_report).protocol.get("features").reused
    assert not (tmp_path / "verify" / Experiment.STAGES_DIRNAME).exists()

    recorded = yaml.safe_load(report.read_text())
    recorded["protocol"][1]["digest"]["hash"] = "0" * 32
    report.write_text(yaml.dump(recorded))
    statuses = {c.stage: c.status for c in Experiment.verify(report, output_directory=tmp_path / "verify")}
    assert statuses == {"input": Protocol.SAME, "features": Protocol.DIFFERS, "split": Protocol.SAME}


def test_a_lake_selection_takes_its_files_when_first_read(lake_dir, tmp_path):
    lake = AISDataLake(lake_dir)
    resolved = AISLakeInput.from_lake(lake, sources=["aisdk"], date_from=dt.date(2026, 6, 2), where="mmsi <> 222")

    selection = AISLakeInput.from_lake(lake, sources=["aisdk"], date_from=dt.date(2026, 6, 2), where="mmsi <> 222",
                                       resolve=False)

    assert not selection.resolved
    # the selection only, as stated
    description = selection.describe()
    assert "files" not in description
    assert description["selection"] == {"sources": ["aisdk"], "date_from": "2026-06-02"}
    assert DataInput.create(description).to_dict() == selection.to_dict()
    with pytest.raises(RuntimeError, match="not resolved yet"):
        selection.files

    assert selection.load().collect().equals(resolved.load().collect())
    assert selection.resolved
    assert selection.describe() == resolved.describe()


def test_a_lake_selection_by_an_attribute_of_a_vessel_needs_an_index(lake_dir):
    selection = AISLakeInput(lake=lake_dir, selection=VesselSelection(ship_types=(70,)))

    with pytest.raises(ValueError, match=r"\['ship_types'\] need an index"):
        selection.load()


def test_an_experiments_specification_states_the_selection_its_report_the_files(tmp_path):
    from damast.core.constants import DAMAST_EXPERIMENT_SPEC
    from damast.domains.maritime.transformers import TrackCoordinates
    from damast.ml.experiments import Experiment, TemporalForecastTask, TrainingParameters
    from damast.ml.models.base import ModelInstanceDescription
    from damast.ml.models.baselines import ConstantPosition

    lake = AISDataLake(_moving_vessels_lake(tmp_path / "lake"))
    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path).add(
        "track", TrackCoordinates(),
        name_mappings={"group": "mmsi", "sort": "timestamp", "lat": "latitude", "lon": "longitude"})
    targets = ["track_east_km", "track_north_km"]
    task = TemporalForecastTask(
        label="lake", pipeline=pipeline, features=targets, targets=targets,
        models=[ModelInstanceDescription(ConstantPosition, {"forecast_length": 2})],
        group_column="mmsi", timestamp_column="timestamp",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
        max_gap="5m", target_reference="last_input",
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1))
    experiment = Experiment(learning_task=task, input_data=AISLakeInput.from_lake(lake, sources=["sim"], resolve=False),
                            output_directory=tmp_path / "runs", batch_size=4, evaluation_steps=None, seed=7)

    report = Path(experiment.run())

    spec = Experiment.from_file(report.parent / DAMAST_EXPERIMENT_SPEC)
    assert not spec.input_data.resolved
    recorded = Experiment.from_file(report).input_data
    assert [c.path for c in recorded.checksums] == ["source=sim/date=2026-06-01/sim-2026-06-01.parquet"]

    # the specification runs again, taking the files anew
    assert Path(spec.run()).parent != report.parent


# --- reading: scans of up to FILES_PER_SCAN files of a source and schema

MAPPING_WITH_FORMAT = """
aisdk:
  timestamp_format: "%d/%m/%Y %H:%M:%S"
  columns:
    mmsi: MMSI
    timestamp: '# Timestamp'
    latitude: Latitude
    longitude: Longitude
barentswatch:
  timestamp_format: "%Y-%m-%dT%H:%M:%S%.f%:z"
  columns:
    mmsi: mmsi
    timestamp: msgtime
    latitude: latitude
    longitude: longitude
"""


@pytest.fixture
def days_lake(tmp_path) -> Path:
    """Three days of aisdk and two of barentswatch, with the timestamps' formats mapped."""
    base = tmp_path / "days-lake"
    for day in (1, 2, 3):
        _write(base, "aisdk", dt.date(2026, 6, day), _aisdk_day(day))

    for day in (2, 3):
        _write(base, "barentswatch", dt.date(2026, 6, day), pl.DataFrame({
            "mmsi": [111, 444],
            "msgtime": [f"2026-06-0{day}T13:00:00Z"] * 2,
            "latitude": [56.0, 70.0],
            "longitude": [11.0, 20.0],
        }))

    (base / "source-mapping.yaml").write_text(MAPPING_WITH_FORMAT)
    return base


def _count_scans(monkeypatch) -> list:
    """The files of each AISDataLake.scan_source from now on."""
    scans = []
    original = AISDataLake.scan_source

    def scan_source(self, source, files, *args, **kwargs):
        scans.append((source, list(files)))
        return original(self, source, files, *args, **kwargs)

    monkeypatch.setattr(AISDataLake, "scan_source", scan_source)
    return scans


@pytest.mark.parametrize("files_per_scan, scanned", [
    (1, [("aisdk", 1), ("aisdk", 1), ("aisdk", 1), ("barentswatch", 1), ("barentswatch", 1)]),
    (2, [("aisdk", 2), ("aisdk", 1), ("barentswatch", 2)]),
    (8, [("aisdk", 3), ("barentswatch", 2)]),
])
def test_an_input_reads_the_files_of_a_source_in_scans_of_at_most_files_per_scan(days_lake, monkeypatch,
                                                                                  files_per_scan, scanned):
    monkeypatch.setattr(AISLakeInput, "FILES_PER_SCAN", files_per_scan)
    lake = AISDataLake(days_lake)
    data_input = AISLakeInput.from_lake(lake)
    scans = _count_scans(monkeypatch)

    frame = data_input.load().collect()

    assert [(source, len(files)) for source, files in scans] == scanned
    # the rows of each day read on its own
    days = [AISLakeInput.from_lake(lake, sources=[source], date_from=day, date_to=day).load().collect()
            for source, day in [("aisdk", dt.date(2026, 6, d)) for d in (1, 2, 3)]
            + [("barentswatch", dt.date(2026, 6, d)) for d in (2, 3)]]
    expected = pl.concat(days, how="diagonal_relaxed")
    columns = frame.columns
    assert frame.sort(columns).equals(expected.select(columns).sort(columns))


@pytest.mark.parametrize("files_per_scan", [1, 8])
def test_files_of_a_source_with_their_own_vessels_keep_them(days_lake, monkeypatch, files_per_scan):
    monkeypatch.setattr(AISLakeInput, "FILES_PER_SCAN", files_per_scan)
    lake = AISDataLake(days_lake)
    description = AISLakeInput.from_lake(lake, sources=["aisdk"]).describe()
    paths = [file["path"] for file in description["files"]]
    # e.g. as an index found them: per file the vessels in an area on that day
    description["mmsis"] = {paths[0]: [111], paths[1]: [222], paths[2]: [111, 333]}
    data_input = DataInput.create(description)

    frame = data_input.load().collect()

    assert frame.select("mmsi", pl.col("timestamp").dt.day()).rows() == [
        (111, 1),
        (111, 1),
        (111, 3),
        (111, 3),
        (222, 2),
        (333, 3),
    ]
    assert "__file" not in frame.columns


def test_files_of_a_source_with_different_schemas_are_scanned_apart(days_lake, monkeypatch):
    # a day whose latitude was written as 32-bit floats
    _write(days_lake, "aisdk", dt.date(2026, 6, 4),
           _aisdk_day(4).with_columns(pl.col("Latitude").cast(pl.Float32)))
    monkeypatch.setattr(AISLakeInput, "FILES_PER_SCAN", 8)
    data_input = AISLakeInput.from_lake(AISDataLake(days_lake), sources=["aisdk"])
    scans = _count_scans(monkeypatch)

    frame = data_input.load().collect()

    assert [len(files) for _, files in scans] == [3, 1]
    assert frame.height == 16
    assert frame.schema["latitude"] == pl.Float64


@pytest.mark.parametrize("per_file", [False, True])
def test_a_vessel_filter_reaches_the_scan_of_each_source(days_lake, monkeypatch, per_file):
    """So that the row groups of other vessels are skipped in files sorted by MMSI."""
    monkeypatch.setattr(AISLakeInput, "FILES_PER_SCAN", 8)
    lake = AISDataLake(days_lake)
    description = AISLakeInput.from_lake(lake, mmsis=[111, 222]).describe()
    if per_file:
        aisdk = [file["path"] for file in description["files"] if file["source"] == "aisdk"]
        description["mmsis"] = {aisdk[0]: [111], aisdk[1]: [222]}

    lazyframe = DataInput.create(description).load().lazyframe
    plan = lazyframe.filter(pl.col("mmsi") == 111).explain()

    scans = plan.count("Parquet SCAN")
    assert scans == 2
    assert plan.count("SELECTION:") == scans
