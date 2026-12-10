import copy
import datetime
import math
import os
from collections import OrderedDict
from pathlib import Path

import yaml

import numpy as np
import polars as pl
import pytest

import damast
from damast.core.dataframe import AnnotatedDataFrame
from damast.core.dataprocessing import DataProcessingPipeline, PipelineElement
from damast.core.datarange import MinMax
from damast.core.metadata import MetaData
from damast.core.transformations import MultiCycleTransformer
from damast.core.units import units
from damast.domains.maritime.ais.data_generator import AISTestData, AISTestDataSpec
from damast.ml import keras
from damast.ml.experiments import (
    Experiment,
    ForecastTask,
    LearningTask,
    ModelInstanceDescription,
    TemporalForecastTask,
    TrainingParameters,
)
from damast.data_handling.accessors import GroupWindowAccessor
from damast.ml.models.base import HISTORY_FILENAME, BaseModel

os.environ["COLUMNS"] = '120'


class TransformerA(PipelineElement):
    @damast.input({"x": {}})
    @damast.output({"x": {}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        return df

class LatLonTransformer(PipelineElement):
    @damast.core.describe("Lat/Lon cyclic transformation")
    @damast.core.input({
        "lat": {"unit": units.deg},
        "lon": {"unit": units.deg}
    })
    @damast.core.output({
        "lat_x": {"value_range": MinMax(-1.0, 1.0)},
        "lat_y": {"value_range": MinMax(-1.0, 1.0)},
        "lon_x": {"value_range": MinMax(-1.0, 1.0)},
        "lon_y": {"value_range": MinMax(-1.0, 1.0)}
    })
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        lat_cyclic_transformer = MultiCycleTransformer(features=["lat"], n=180.0)
        lon_cyclic_transformer = MultiCycleTransformer(features=["lon"], n=360.0)

        _df = lat_cyclic_transformer.fit_transform(df=df)
        _df = lon_cyclic_transformer.fit_transform(df=_df)
        return _df


class SimpleModel(BaseModel):
    input_specs = OrderedDict({
        "a": {"length": 1},
        "b": {"length": 1},
        "c": {"length": 1},
        "d": {"length": 1}
    })

    output_specs = OrderedDict({
        "a": {"length": 1},
        "b": {"length": 1},
        "c": {"length": 1},
        "d": {"length": 1}
    })

    def __init__(self, output_dir: str | Path):
        super().__init__(features=["a", "b", "c", "d"],
                         targets=["a", "b", "c", "d"],
                         output_dir=output_dir)

    def _init_model(self):
        inputs = keras.Input(shape=(4,),
                             name="input",
                             dtype=float)
        outputs = keras.layers.Dense(4)(inputs)

        self.model = keras.Model(inputs=inputs,
                                 outputs=outputs,
                                 name=self.__class__.__name__)


class ModelA(SimpleModel):
    pass


class ModelB(SimpleModel):
    pass


class Baseline(BaseModel):
    input_specs = OrderedDict({
        "lat_x": {"length": 1},
        "lat_y": {"length": 1},
        "lon_x": {"length": 1},
        "lon_y": {"length": 1}
    })

    output_specs = OrderedDict({
        "lat_x": {"length": 1},
        "lat_y": {"length": 1},
        "lon_x": {"length": 1},
        "lon_y": {"length": 1}
    })

    def __init__(self,
                 features: list[str],
                 timeline_length: int,
                 output_dir: Path,
                 name: str = "Baseline",
                 targets: list[str] | None = None):
        self.timeline_length = timeline_length

        super().__init__(name=name,
                         output_dir=output_dir,
                         features=features,
                         targets=targets)

    def _init_model(self):
        features_width = len(self.features)
        targets_width = len(self.targets)

        self.model = keras.models.Sequential([
            keras.layers.Flatten(input_shape=[self.timeline_length, features_width]),
            keras.layers.Dense(targets_width)
        ])


class BaselineA(Baseline):
    pass


class BaselineB(Baseline):
    pass


@pytest.fixture()
def experiment_dir(tmp_path):
    Experiment.touch_marker(tmp_path)

    model_a = ModelA(output_dir=tmp_path)
    model_a.save()

    model_b = ModelB(output_dir=tmp_path)
    model_b.save()

    return tmp_path


def test_learning_task_init():
    with pytest.raises(TypeError, match="could not instantiate"):
        LearningTask(label="test",
                     pipeline=10,
                     features=["a"],
                     targets=["b"],
                     models=[],
                     )

    # ModelInstanceDescription is incorrect
    with pytest.raises(TypeError, match="could not instantiate"):
        LearningTask(label="test",
                     pipeline=DataProcessingPipeline(name="test-pipeline"),
                     features=["a"],
                     targets=["b"],
                     models=[10],
                     )

    with pytest.raises(TypeError, match="training_parameters"):
        LearningTask(label="test",
                     pipeline=DataProcessingPipeline(name="test-pipeline"),
                     features=["a"],
                     targets=["b"],
                     models=[ModelInstanceDescription(BaseModel, {})],
                     training_parameters=10
                     )


def test_learning_task_io():
    with pytest.raises(KeyError, match="missing 'module_name'"):
        LearningTask.from_dict(data={})

    with pytest.raises(KeyError, match="missing 'class_name'"):
        LearningTask.from_dict(data={'module_name': 'damast.ml.experiments'})

    with pytest.raises(ValueError, match="could not find"):
        LearningTask.from_dict({'module_name': 'damast.ml.experiments',
                                'class_name': 'NotAnExistingClass'})


def test_validate_experiment_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        Experiment.validate_experiment_dir(dir="UNKNOWN_DIR")

    with pytest.raises(NotADirectoryError):
        filename = tmp_path / "dummy-file"
        with open(filename, "w"):
            pass

        Experiment.validate_experiment_dir(dir=filename)

    with pytest.raises(NotADirectoryError, match="is not an experiment"):
        Experiment.validate_experiment_dir(dir=tmp_path)

    # Validate touch
    with pytest.raises(FileNotFoundError):
        Experiment.touch_marker(dir=f"{tmp_path}-does-not-exist")
    with pytest.raises(NotADirectoryError):
        file_in_dir = tmp_path / "test_file"
        with open(file_in_dir, "a"):
            pass
        Experiment.touch_marker(dir=file_in_dir)

    Experiment.touch_marker(dir=tmp_path)
    Experiment.validate_experiment_dir(dir=tmp_path)


def test_validate_from_directory(experiment_dir):
    models = Experiment.from_directory(experiment_dir)

    assert "ModelA" in models
    assert "ModelB" in models


def test_learning_task(tmp_path):
    pipeline = DataProcessingPipeline(name="abc", base_dir=tmp_path) \
        .add("transform-a", TransformerA())

    models = [
        ModelInstanceDescription(model=ModelA,
                                 parameters={})
    ]

    lt = LearningTask(
        label="test learning task",
        pipeline=pipeline,
        features=["a", "b", "c", "d"],
        models=models)

    data_dict = dict(lt)
    loaded_t = LearningTask.from_dict(data=data_dict)
    assert loaded_t == lt

    loaded_t.pipeline.name = "new-pipeline-name"
    assert loaded_t != lt

    assert loaded_t != 10


def test_forecast_task(tmp_path):
    pipeline = DataProcessingPipeline(name="abc", base_dir=tmp_path) \
        .add("transform-a", TransformerA())

    models = [
        ModelInstanceDescription(model=ModelA,
                                 parameters={})
    ]

    lt = ForecastTask(
        label="test forecast task",
        pipeline=pipeline,
        features=["a", "b", "c", "d"],
        models=models,
        sequence_length=20,
        forecast_length=1,
        group_column="key-column"
    )

    data_dict = dict(lt)
    loaded_t = LearningTask.from_dict(data=data_dict)
    assert isinstance(loaded_t, ForecastTask)

    assert loaded_t == lt

    loaded_t.pipeline.name = "new-pipeline-name"
    assert loaded_t != lt

    assert loaded_t != 10


def test_to_and_from_file(tmp_path):
    pipeline = DataProcessingPipeline(name="abc", base_dir=tmp_path) \
        .add("transform-a", TransformerA())

    models = [
        ModelInstanceDescription(model=ModelA,
                                 parameters={})
    ]

    task = ForecastTask(
        label="forecast-abcd",
        pipeline=pipeline,
        features=["a", "b", "c", "d"],
        models=models,
        group_column="a",
        sequence_length=50,
        forecast_length=1
    )

    with pytest.raises(TypeError, match="learning_task"):
        Experiment(learning_task="This is not a learning task",
                   batch_size=10,
                   input_data=Path(__file__).parent.parent / "data" / "test_dataframe.hdf5")

    experiment = Experiment(learning_task=task,
                            batch_size=10,
                            input_data=Path(__file__).parent.parent / "data" / "test_dataframe.hdf5")
    # The report records the default split as given - it should read as (train, test, validate) fractions
    assert dict(experiment)["split_data_ratios"] == [0.8, 0.1, 0.1]

    filename = tmp_path / "test-experiment.yaml"
    experiment.save(filename=filename)

    with pytest.raises(FileNotFoundError):
        Experiment.from_file("this-is-not-the-right-file")

    loaded_e = Experiment.from_file(filename)
    assert loaded_e == experiment

def test_experiment_run(tmp_path):
    print(f"Keras running with backend: {keras.backend.backend()}")

    pipeline = DataProcessingPipeline(name="ais_preparation",
                                      base_dir=tmp_path) \
        .add("cyclic", LatLonTransformer())
    features = ["lat_x", "lat_y", "lon_x", "lon_y"]

    data = AISTestData(1000)
    adf = AnnotatedDataFrame(dataframe=data.dataframe,
                             metadata=MetaData.from_dict(data=AISTestDataSpec.copy()))
    dataset_filename = tmp_path / "test.hdf5"
    adf.save(filename=dataset_filename)

    forecast_task = ForecastTask(
        label="forecast-ais-short-sequence",
        pipeline=pipeline, features=features,
        models=[ModelInstanceDescription(BaselineA, {}),
                ModelInstanceDescription(BaselineB, {}),
                ],
        group_column="mmsi",
        sequence_length=5,
        forecast_length=1,
        training_parameters=TrainingParameters(epochs=1,
                                               validation_steps=1)
    )

    experiment = Experiment(learning_task=forecast_task,
                            input_data=dataset_filename,
                            output_directory=tmp_path)
    report = experiment.run()
    print(report)

    # Wrong key column
    forecast_task = ForecastTask(
        label="forecast-ais-short-sequence",
        pipeline=pipeline, features=features,
        models=[ModelInstanceDescription(BaselineA, {}),
                ModelInstanceDescription(BaselineB, {}),
                ],
        group_column="no-valid-key-column",
        sequence_length=5,
        forecast_length=1,
        training_parameters=TrainingParameters(epochs=1,
                                               validation_steps=1)
    )

    experiment = Experiment(learning_task=forecast_task,
                            input_data=dataset_filename,
                            output_directory=tmp_path)
    with pytest.raises(RuntimeError, match="no column 'no-valid-key-column'"):
        experiment.run()

    # Wrong Task
    learning_task = LearningTask(
        label="a learning task",
        pipeline=pipeline, features=features,
        models=[ModelInstanceDescription(BaselineA, {}),
                ModelInstanceDescription(BaselineB, {}),
                ],
        training_parameters=TrainingParameters(epochs=1,
                                               validation_steps=1)
    )

    experiment = Experiment(learning_task=learning_task,
                            input_data=dataset_filename,
                            output_directory=tmp_path)
    with pytest.raises(NotImplementedError):
        experiment.run()


@pytest.mark.parametrize("number_of_groups, ratios", [(5, [0.5, 0.5]), (10, [1, 1, 1, 1]), (3, [0.8, 0.1, 0.1])])
def test_compute_train_test_validate_groups_rounding(number_of_groups, ratios):
    """Partition sizes add up to the number of groups, even if rounding each ratio does not."""
    df = pl.DataFrame({"id": list(range(number_of_groups))})
    adf = AnnotatedDataFrame(df, metadata=AnnotatedDataFrame.infer_annotation(df.lazy()))
    partitions = Experiment.compute_train_test_validate_groups(adf, group="id", ratios=ratios)

    assert sorted(pl.concat(partitions)["id"].to_list()) == list(range(number_of_groups))
    exact_sizes = [number_of_groups * r / sum(ratios) for r in ratios]
    assert all(abs(len(p) - size) < 1 for p, size in zip(partitions, exact_sizes))


def _temporal_task(pipeline, **kwargs) -> TemporalForecastTask:
    arguments = dict(label="forecast-ais-temporal",
                     pipeline=pipeline, features=["lat_x", "lat_y", "lon_x", "lon_y"],
                     models=[ModelInstanceDescription(BaselineA, {}),
                             ModelInstanceDescription(BaselineB, {})],
                     group_column="mmsi",
                     timestamp_column="date_time_utc",
                     window="10m", sequence_length=5,
                     forecast_horizon="2m", forecast_length=1,
                     max_gap="5m",
                     training_parameters=TrainingParameters(epochs=1, validation_steps=1))
    arguments.update(kwargs)
    return TemporalForecastTask(**arguments)


def test_temporal_forecast_task_io(tmp_path):
    pipeline = DataProcessingPipeline(name="ais_preparation", base_dir=tmp_path) \
        .add("cyclic", LatLonTransformer())
    task = _temporal_task(pipeline)

    loaded_task = LearningTask.from_dict(data=dict(task))
    assert isinstance(loaded_task, TemporalForecastTask)
    assert loaded_task == task
    assert loaded_task != _temporal_task(pipeline, window="20m")

    experiment = Experiment(learning_task=task, batch_size=10, input_data=tmp_path / "unused.parquet")
    filename = tmp_path / "temporal-experiment.yaml"
    experiment.save(filename=filename)
    assert Experiment.from_file(filename) == experiment

    with pytest.raises(TypeError, match="window must be a duration string or number"):
        _temporal_task(pipeline, window=datetime.timedelta(minutes=10))


def test_temporal_experiment_run(tmp_path):
    pipeline = DataProcessingPipeline(name="ais_preparation", base_dir=tmp_path) \
        .add("cyclic", LatLonTransformer())

    spec = copy.deepcopy(AISTestDataSpec)
    for column in spec["columns"]:
        if column["name"] == "date_time_utc":
            column["representation_type"] = "datetime"
    data = AISTestData(200)
    adf = AnnotatedDataFrame(dataframe=data.dataframe.with_columns(pl.col("date_time_utc").str.to_datetime()),
                             metadata=MetaData.from_dict(data=spec))
    dataset_filename = tmp_path / "test.parquet"
    adf.export(filename=dataset_filename)

    experiment = Experiment(learning_task=_temporal_task(pipeline),
                            input_data=dataset_filename,
                            output_directory=tmp_path)
    report = experiment.run()
    assert Path(report).exists()
    assert set(experiment._evaluation_report) == {"BaselineA-forecast-ais-temporal",
                                                  "BaselineB-forecast-ais-temporal"}


# --- classification, fixed-window evaluation, evaluation on other data

CLASSES = ["even", "odd"]


class ClassifierBaseline(Baseline):
    """One probability per class."""

    def _init_model(self):
        self.model = keras.models.Sequential([
            keras.layers.Flatten(input_shape=[self.timeline_length, len(self.features)]),
            keras.layers.Dense(len(self.targets), activation="softmax")
        ])


class StepBaseline(Baseline):
    """A forecast of ``forecast_length`` steps of all targets."""

    def __init__(self, forecast_length: int, **kwargs):
        self.forecast_length = forecast_length
        super().__init__(**kwargs)

    def _init_model(self):
        self.model = keras.models.Sequential([
            keras.layers.Flatten(input_shape=[self.timeline_length, len(self.features)]),
            keras.layers.Dense(self.forecast_length * len(self.targets)),
            keras.layers.Reshape((self.forecast_length, len(self.targets)))
        ])


def _temporal_dataset(path: Path, size: int = 200) -> Path:
    """AIS test data with a datetime column, and a label per vessel: the parity of its mmsi."""
    spec = copy.deepcopy(AISTestDataSpec)
    for column in spec["columns"]:
        if column["name"] == "date_time_utc":
            column["representation_type"] = "datetime"
    spec["columns"].append({"name": "parity", "is_optional": False, "representation_type": "str"})
    data = AISTestData(size).dataframe.with_columns(
        pl.col("date_time_utc").str.to_datetime(),
        parity=pl.when(pl.col("mmsi") % 2 == 0).then(pl.lit("even")).otherwise(pl.lit("odd")))
    adf = AnnotatedDataFrame(dataframe=data, metadata=MetaData.from_dict(data=spec))
    adf.export(filename=path)
    return path


def _classification_task(pipeline, **kwargs):
    from damast.ml.experiments import ClassificationTask

    arguments = dict(label="classify-parity", pipeline=pipeline,
                     features=["lat_x", "lat_y", "lon_x", "lon_y"],
                     models=[ModelInstanceDescription(ClassifierBaseline, {})],
                     label_column="parity", classes=CLASSES,
                     group_column="mmsi", timestamp_column="date_time_utc",
                     window="10m", sequence_length=5, max_gap="5m",
                     training_parameters=TrainingParameters(epochs=1, validation_steps=1, optimizer="adam",
                                                            learning_rate=0.01))
    arguments.update(kwargs)
    return ClassificationTask(**arguments)


def _pipeline(tmp_path):
    return DataProcessingPipeline(name="ais_preparation", base_dir=tmp_path).add("cyclic", LatLonTransformer())


def test_classification_task_io(tmp_path):
    from damast.ml.experiments import ClassificationTask

    task = _classification_task(_pipeline(tmp_path))

    assert task.targets == CLASSES
    assert task.default_loss == "categorical_crossentropy"
    loaded = LearningTask.from_dict(data=dict(task))
    assert isinstance(loaded, ClassificationTask) and loaded == task
    assert loaded != _classification_task(_pipeline(tmp_path), classes=["odd", "even"])

    experiment = Experiment(learning_task=task, input_data=tmp_path / "unused.parquet", seed=3,
                            max_evaluation_windows=10, evaluation_steps=None)
    experiment.save(filename=tmp_path / "experiment.yaml")
    assert Experiment.from_file(tmp_path / "experiment.yaml") == experiment

    with pytest.raises(ValueError, match="differ from the classes"):
        _classification_task(_pipeline(tmp_path), targets=["odd", "even"])


def test_training_parameters_of_an_older_file_still_load():
    parameters = TrainingParameters(**{"epochs": 1, "steps_per_epoch": 2, "validation_steps": 3,
                                       "learning_rate": 0.5, "loss_function": "mse"})

    assert (parameters.loss_function, parameters.optimizer, parameters.metrics) == ("mse", "sgd", None)
    # without a loss, the task's default applies
    assert TrainingParameters().loss_function is None and LearningTask.default_loss == "mse"


def test_split_repeats_with_the_seed_and_keeps_each_stratum_in_proportion():
    from damast.utils import set_random_seed

    df = pl.DataFrame({"id": list(range(100))})
    adf = AnnotatedDataFrame(df, metadata=AnnotatedDataFrame.infer_annotation(df.lazy()))
    strata = {i: "rare" if i < 20 else "common" for i in range(100)}

    def split():
        set_random_seed(5)
        return Experiment.compute_train_test_validate_groups(adf, group="id", ratios=[0.6, 0.2, 0.2],
                                                             strata=strata)

    first, second = split(), split()
    assert all(a.equals(b) for a, b in zip(first, second))
    rare_per_partition = [sum(strata[i] == "rare" for i in p["id"].to_list()) for p in first]
    assert rare_per_partition == [12, 4, 4]
    assert sorted(pl.concat(first)["id"].to_list()) == list(range(100))


def test_classification_experiment_run(tmp_path):
    dataset = _temporal_dataset(tmp_path / "test.parquet")

    def run(output):
        experiment = Experiment(learning_task=_classification_task(_pipeline(tmp_path)), input_data=dataset,
                                output_directory=output, batch_size=16, evaluation_steps=None, seed=11,
                                max_evaluation_windows=200)
        return Path(experiment.run()), experiment

    report, experiment = run(tmp_path / "first")
    run_dir = report.parent

    result = experiment._evaluation_report["ClassifierBaseline-classify-parity"]
    metrics = result["metrics"]
    assert metrics["classes"] == CLASSES
    assert sum(map(sum, metrics["confusion_matrix"])) == result["windows"] == metrics["windows"] > 0
    predictions = pl.read_parquet(run_dir / "ClassifierBaseline-classify-parity" / "predictions-test.parquet")
    assert predictions.height == result["windows"]
    assert {"mmsi", "window_start", "true_class", "predicted_class", "probability_even", "last_lat_x"} \
        <= set(predictions.columns)
    # every window of the test vessels, labelled with its vessel's parity
    groups = pl.read_parquet(run_dir / "groups.parquet")
    test_vessels = groups.filter(pl.col("partition") == "test")["mmsi"]
    assert predictions["mmsi"].is_in(test_vessels.implode()).all()
    expected = ["even" if mmsi % 2 == 0 else "odd" for mmsi in predictions["mmsi"].to_list()]
    assert predictions["true_class"].to_list() == expected
    assert (run_dir / "ais_preparation.damast.ppl").exists() or list(run_dir.glob("*.damast.ppl"))

    # the same seed, the same split
    second_report, _ = run(tmp_path / "second")
    assert pl.read_parquet(second_report.parent / "groups.parquet").equals(groups)


def test_temporal_forecast_evaluated_on_fixed_windows(tmp_path):
    dataset = _temporal_dataset(tmp_path / "test.parquet")
    task = _temporal_task(_pipeline(tmp_path), targets=["lat", "lon"], forecast_length=2,
                          target_reference="last_input", step_features=["lat_x", "lat_y", "lon_x", "lon_y"],
                          models=[ModelInstanceDescription(StepBaseline, {"forecast_length": 2})])
    experiment = Experiment(learning_task=task, input_data=dataset, output_directory=tmp_path,
                            batch_size=16, evaluation_steps=None, seed=2)

    run_dir = Path(experiment.run()).parent

    metrics = experiment._evaluation_report["StepBaseline-forecast-ais-temporal"]["metrics"]
    assert [step["step"] for step in metrics["steps"]] == [1, 2]
    predictions = pl.read_parquet(run_dir / "StepBaseline-forecast-ais-temporal" / "predictions-test.parquet")
    assert {"true_lat_1", "predicted_lat_1", "true_lon_2", "predicted_lon_2"} <= set(predictions.columns)


def test_fixed_windows_need_a_window_task(tmp_path):
    task = ForecastTask(label="rows", pipeline=_pipeline(tmp_path), features=["lat_x", "lat_y", "lon_x", "lon_y"],
                        models=[ModelInstanceDescription(BaselineA, {})], group_column="mmsi",
                        sequence_length=5, forecast_length=1)
    experiment = Experiment(learning_task=task, input_data=_temporal_dataset(tmp_path / "test.parquet"),
                            output_directory=tmp_path, evaluation_steps=None)

    with pytest.raises(ValueError, match="requires a window task"):
        experiment.run()


def test_evaluate_experiment_on_other_data(tmp_path):
    dataset = _temporal_dataset(tmp_path / "train.parquet")
    experiment = Experiment(learning_task=_classification_task(_pipeline(tmp_path)), input_data=dataset,
                            output_directory=tmp_path / "out", batch_size=16, evaluation_steps=None, seed=4)
    run_dir = Path(experiment.run()).parent
    trained = pl.read_parquet(run_dir / "groups.parquet").filter(pl.col("partition") != "test")["mmsi"]

    # other data: the same vessels again (a source reporting them too) and some new ones
    other = _temporal_dataset(tmp_path / "other.parquet", size=50)
    filename = Experiment.evaluate_experiment(run_dir, input_data=[other, dataset], dataset_label="other",
                                              exclude_seen=True, seed=1)

    import yaml
    report = yaml.safe_load(Path(filename).read_text())
    assert filename == run_dir / "evaluations" / "other" / "evaluation.yaml"
    assert report["dataset"] == "other" and report["excluded_groups"] == trained.len()
    result = report["evaluation"]["ClassifierBaseline-classify-parity"]
    assert result["windows"] == report["windows"] > 0
    assert sum(map(sum, result["metrics"]["confusion_matrix"])) == report["windows"]
    predictions = pl.read_parquet(Path(filename).parent / "ClassifierBaseline-classify-parity" / "predictions-other.parquet")
    # no window of a vessel the models were trained or validated on
    assert not predictions["mmsi"].is_in(trained.implode()).any()


def test_evaluation_csv_collects_every_evaluation(tmp_path):
    dataset = _temporal_dataset(tmp_path / "test.parquet")
    experiment = Experiment(learning_task=_temporal_task(_pipeline(tmp_path), models=[ModelInstanceDescription(BaselineA, {})]),
                            input_data=dataset, output_directory=tmp_path)
    experiment.run()
    model = experiment._trained_models[0]
    assert len(model.get_evaluations()) == 1

    features = experiment.learning_task.pipeline.transform(AnnotatedDataFrame.from_file(dataset)).execute()
    generator = experiment.create_generator(features, group="mmsi", group_ids=None)
    model.evaluate(label="again", evaluation_data=generator, steps=1)

    evaluations = model.get_evaluations()
    assert len(evaluations) == 2 and list(evaluations["dataset"]) == [model.name, "again"]


# --- reference forecasts on track coordinates

def test_baselines_forecast_track_coordinates(tmp_path):
    from damast.domains.maritime.transformers import TrackCoordinates
    from damast.ml.models.baselines import ConstantPosition, ConstantVelocity

    dataset = _temporal_dataset(tmp_path / "test.parquet")
    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path) \
        .add("track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"})
    targets = ["track_east_km", "track_north_km"]
    window, horizon, forecast_length = "10m", "4m", 2
    task = TemporalForecastTask(
        label="reference", pipeline=pipeline, features=targets, targets=targets,
        models=[ModelInstanceDescription(ConstantPosition, {"forecast_length": forecast_length}),
                ModelInstanceDescription(ConstantVelocity, {
                    "position_features": targets, "window": window, "forecast_horizon": horizon,
                    "forecast_length": forecast_length})],
        group_column="mmsi", timestamp_column="date_time_utc",
        window=window, sequence_length=5, forecast_horizon=horizon, forecast_length=forecast_length,
        max_gap="5m", target_reference="last_input",
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1))
    assert LearningTask.from_dict(data=dict(task)) == task

    experiment = Experiment(learning_task=task, input_data=dataset, output_directory=tmp_path,
                            batch_size=16, evaluation_steps=None, seed=7, max_evaluation_windows=100,
                            reference_model="ConstantPosition")
    report = experiment.run()
    assert Experiment.from_file(report).reference_model == "ConstantPosition"

    for model in ["ConstantPosition-reference", "ConstantVelocity-reference"]:
        result = experiment._evaluation_report[model]
        metrics = result["metrics"]
        assert metrics["windows"] > 0
        assert metrics["fde"] >= 0 and metrics["ade"] >= 0
        assert [step["time"] for step in metrics["steps"]] == [120.0, 240.0]
        assert set(result["skill"]) == {"ade", "fde", "steps"}
    assert experiment._evaluation_report["ConstantPosition-reference"]["skill"]["ade"] == 0.0

    with pytest.raises(ValueError, match="reference_model 'Unknown' is not one of the task's models"):
        Experiment(learning_task=task, input_data=dataset, reference_model="Unknown")


def test_the_evaluation_on_fixed_windows_is_broken_down_by_a_one_hot_group(tmp_path):
    from damast.data_handling.transformers import OneHot
    from damast.domains.maritime.transformers import TrackCoordinates
    from damast.ml.models.baselines import ConstantPosition, ConstantVelocity

    dataset = _temporal_dataset(tmp_path / "test.parquet")
    pipeline = (
        DataProcessingPipeline(name="tracks", base_dir=tmp_path)
        .add("track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"})
        .add("parity", OneHot({"even": ["even"], "odd": ["odd"]}), name_mappings={"x": "parity"})
    )
    groups = ["parity_even", "parity_odd"]
    targets = ["track_east_km", "track_north_km"]
    window, horizon, forecast_length = "10m", "4m", 2
    task = TemporalForecastTask(
        label="reference", pipeline=pipeline, features=[*targets, *groups], targets=targets,
        models=[ModelInstanceDescription(ConstantPosition, {"forecast_length": forecast_length}),
                ModelInstanceDescription(ConstantVelocity, {
                    "position_features": targets, "window": window, "forecast_horizon": horizon,
                    "forecast_length": forecast_length})],
        group_column="mmsi", timestamp_column="date_time_utc",
        window=window, sequence_length=5, forecast_horizon=horizon, forecast_length=forecast_length,
        max_gap="5m", target_reference="last_input", step_features=groups,
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1))

    experiment = Experiment(learning_task=task, input_data=dataset, output_directory=tmp_path,
                            batch_size=16, evaluation_steps=None, seed=7, max_evaluation_windows=100,
                            split_data_ratios=[0.4, 0.5, 0.1], reference_model="ConstantPosition",
                            evaluation_groups=groups)
    report = experiment.run()
    assert Experiment.from_file(report).evaluation_groups == groups

    for model in ["ConstantPosition-reference", "ConstantVelocity-reference"]:
        result = experiment._evaluation_report[model]
        by_group = result["groups"]
        assert set(by_group) == set(groups)

        # every window is in one group, and the groups' errors make up the overall one
        windows = [by_group[g]["windows"] for g in groups]
        assert sum(windows) == result["windows"]
        ade = sum(by_group[g]["metrics"]["ade"] * n for g, n in zip(groups, windows)) / sum(windows)
        assert ade == pytest.approx(result["metrics"]["ade"])

    for g in groups:
        assert experiment._evaluation_report["ConstantPosition-reference"]["groups"][g]["skill"]["ade"] == 0.0

    # a group without windows - e.g. in a small sample - is left out, also for the skill
    rng = np.random.default_rng(0)
    y_true = rng.random((6, forecast_length, len(targets)))
    last_inputs = np.zeros((6, len(task.features)))
    last_inputs[:, task.features.index("parity_even")] = 1.0
    evaluated = {name: (y_true, y_true + 0.1, None, last_inputs)
                 for name in ["ConstantPosition-reference", "ConstantVelocity-reference"]}
    by_group = experiment.group_results(evaluated, is_forecast=True)
    assert {name: list(result) for name, result in by_group.items()} == {
        "ConstantPosition-reference": ["parity_even"],
        "ConstantVelocity-reference": ["parity_even"],
    }

    with pytest.raises(ValueError, match="evaluation groups \\['unknown'\\] are not features"):
        Experiment(learning_task=task, input_data=dataset, evaluation_groups=["unknown"])


def test_training_parameters_clip_the_gradient_norm(tmp_path):
    parameters = TrainingParameters(clipnorm=1.0)
    assert TrainingParameters(**parameters._asdict()).clipnorm == 1.0
    assert TrainingParameters().clipnorm is None


def test_training_parameters_stop_early_and_keep_the_learning_rate_by_default():
    parameters = TrainingParameters()

    assert (parameters.patience, parameters.min_delta, parameters.reduce_lr_patience) == (10, 0.0, None)
    assert TrainingParameters(**{**parameters._asdict(), "reduce_lr_patience": 2}).reduce_lr_patience == 2


class GaussianStepBaseline(Baseline):
    """A forecast of a mean and log-variance for each of ``forecast_length`` steps of all targets."""

    def __init__(self, forecast_length: int, **kwargs):
        self.forecast_length = forecast_length
        super().__init__(**kwargs)

    def _init_model(self):
        self.model = keras.models.Sequential([
            keras.layers.Flatten(input_shape=[self.timeline_length, len(self.features)]),
            keras.layers.Dense(self.forecast_length * 2 * len(self.targets)),
            keras.layers.Reshape((self.forecast_length, 2 * len(self.targets)))
        ])


def test_a_forecast_of_a_normal_distribution_is_evaluated_with_its_uncertainty(tmp_path):
    from damast.domains.maritime.transformers import TrackCoordinates

    dataset = _temporal_dataset(tmp_path / "test.parquet")
    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path) \
        .add("track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"})
    targets = ["track_east_km", "track_north_km"]
    task = TemporalForecastTask(
        label="gaussian", pipeline=pipeline, features=targets, targets=targets,
        models=[ModelInstanceDescription(GaussianStepBaseline, {"forecast_length": 2})],
        group_column="mmsi", timestamp_column="date_time_utc",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
        max_gap="5m", target_reference="last_input",
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=2, validation_steps=1, optimizer="adam",
                                               learning_rate=0.01, loss_function="damast>GaussianNLL"))

    experiment = Experiment(learning_task=task, input_data=dataset, output_directory=tmp_path,
                            batch_size=16, evaluation_steps=None, seed=7, max_evaluation_windows=50)
    run_dir = Path(experiment.run()).parent

    metrics = experiment._evaluation_report["GaussianStepBaseline-gaussian"]["metrics"]
    assert metrics["windows"] > 0 and len(metrics["steps"]) == 2
    assert set(metrics["probabilistic"]) == {"nll", "coverage_50", "coverage_90", "crps", "std"}
    assert set(metrics["probabilistic"]["crps"]) == set(targets)
    predictions = pl.read_parquet(run_dir / "GaussianStepBaseline-gaussian" / "predictions-test.parquet")
    assert {"predicted_track_east_km_1", "predicted_std_track_north_km_2"} <= set(predictions.columns)
    assert (predictions["predicted_std_track_east_km_1"] > 0).all()


class OwnGaussianStepBaseline(GaussianStepBaseline):
    """`GaussianStepBaseline` that names its loss itself, rather than relying on the experiment's."""

    loss_function = "damast>GaussianNLL"


def test_a_model_trains_with_its_own_loss_next_to_point_forecasts(tmp_path):
    from damast.data_handling.transformers import OneHot
    from damast.domains.maritime.transformers import TrackCoordinates
    from damast.ml.models.baselines import ConstantPosition

    dataset = _temporal_dataset(tmp_path / "test.parquet")
    pipeline = (
        DataProcessingPipeline(name="tracks", base_dir=tmp_path)
        .add("track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"})
        .add("parity", OneHot({"even": ["even"], "odd": ["odd"]}), name_mappings={"x": "parity"})
    )
    groups = ["parity_even", "parity_odd"]
    targets = ["track_east_km", "track_north_km"]
    task = TemporalForecastTask(
        label="mixed", pipeline=pipeline, features=[*targets, *groups], targets=targets, step_features=groups,
        models=[ModelInstanceDescription(ConstantPosition, {"forecast_length": 2}),
                ModelInstanceDescription(OwnGaussianStepBaseline, {"forecast_length": 2})],
        group_column="mmsi", timestamp_column="date_time_utc",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
        max_gap="5m", target_reference="last_input",
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=2, validation_steps=1, optimizer="adam",
                                               learning_rate=0.01))

    experiment = Experiment(learning_task=task, input_data=dataset, output_directory=tmp_path,
                            batch_size=16, evaluation_steps=None, seed=7, max_evaluation_windows=50,
                            reference_model="ConstantPosition", evaluation_groups=groups)
    run_dir = Path(experiment.run()).parent

    point = experiment._evaluation_report["ConstantPosition-mixed"]
    gaussian = experiment._evaluation_report["OwnGaussianStepBaseline-mixed"]
    assert "probabilistic" not in point["metrics"]
    assert set(gaussian["metrics"]["probabilistic"]) == {"nll", "coverage_50", "coverage_90", "crps", "std"}
    assert "skill" in gaussian
    # per group as well, the distribution's metrics
    for g in groups:
        assert set(gaussian["groups"][g]["metrics"]["probabilistic"]) == {"nll", "coverage_50", "coverage_90",
                                                                          "crps", "std"}
        assert "probabilistic" not in point["groups"][g]["metrics"]
    point_predictions = pl.read_parquet(run_dir / "ConstantPosition-mixed" / "predictions-test.parquet")
    assert not any(c.startswith("predicted_std_") for c in point_predictions.columns)


class OverconfidentGaussianStepBaseline(OwnGaussianStepBaseline):
    """`OwnGaussianStepBaseline` whose log-variances lie far beyond the bounds of the loss."""

    def _init_model(self):
        self.model = keras.models.Sequential([
            keras.layers.Flatten(input_shape=[self.timeline_length, len(self.features)]),
            keras.layers.Dense(self.forecast_length * 2 * len(self.targets), kernel_initializer="zeros",
                               bias_initializer=keras.initializers.Constant(50.0), trainable=False),
            keras.layers.Reshape((self.forecast_length, 2 * len(self.targets)))
        ])


def test_the_evaluated_variance_is_bounded_as_the_loss_bounds_it(tmp_path):
    from damast.domains.maritime.transformers import TrackCoordinates
    from damast.ml.losses import GaussianNLL

    dataset = _temporal_dataset(tmp_path / "test.parquet")
    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path) \
        .add("track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"})
    targets = ["track_east_km", "track_north_km"]
    task = TemporalForecastTask(
        label="bounded", pipeline=pipeline, features=targets, targets=targets,
        models=[ModelInstanceDescription(OverconfidentGaussianStepBaseline, {"forecast_length": 2})],
        group_column="mmsi", timestamp_column="date_time_utc",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
        max_gap="5m", target_reference="last_input",
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1))

    experiment = Experiment(learning_task=task, input_data=dataset, output_directory=tmp_path,
                            batch_size=16, evaluation_steps=None, seed=7, max_evaluation_windows=20)
    run_dir = Path(experiment.run()).parent

    predictions = pl.read_parquet(run_dir / "OverconfidentGaussianStepBaseline-bounded" / "predictions-test.parquet")
    largest = math.exp(GaussianNLL().max_log_variance / 2)
    assert predictions["predicted_std_track_east_km_1"].to_list() == pytest.approx([largest] * predictions.height)


# --- a model as ONNX

def _onnx_exporter():
    """Skip unless keras can export to ONNX with the current backend: torch through onnxscript, the others
    through tf2onnx - and onnxruntime is there to predict."""
    import keras

    pytest.importorskip("onnxruntime")
    if keras.backend.backend() == "torch":
        pytest.importorskip("onnx")
        pytest.importorskip("onnxscript")
    else:
        pytest.importorskip("tf2onnx")


def test_an_exported_model_predicts_as_trained_without_its_class(tmp_path):
    _onnx_exporter()

    import numpy as np
    import yaml

    from damast.domains.maritime.transformers import TrackCoordinates
    from damast.ml.models.baselines import ConstantPosition
    from damast.onnx import DESCRIPTION_FILENAME, OnnxModel

    dataset = _temporal_dataset(tmp_path / "test.parquet")
    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path) \
        .add("track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"})
    targets = ["track_east_km", "track_north_km"]
    task = TemporalForecastTask(
        label="mixed", pipeline=pipeline, features=targets, targets=targets,
        models=[ModelInstanceDescription(ConstantPosition, {"forecast_length": 2}),
                ModelInstanceDescription(OwnGaussianStepBaseline, {"forecast_length": 2})],
        group_column="mmsi", timestamp_column="date_time_utc",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
        max_gap="5m", target_reference="last_input",
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=2, validation_steps=1, optimizer="adam",
                                               learning_rate=0.01))
    experiment = Experiment(learning_task=task, input_data=dataset, output_directory=tmp_path,
                            batch_size=16, evaluation_steps=None, seed=7, max_evaluation_windows=50)
    run_dir = Path(experiment.run()).parent
    windows = np.random.default_rng(0).random((3, 5, 2)).astype(np.float32)

    for trained in experiment._trained_models:
        exported = OnnxModel(OnnxModel.export(run_dir, trained.name, tmp_path / "onnx" / trained.name))

        trained.load_best_weights()
        expected = trained.model.predict(windows, verbose=0)
        np.testing.assert_allclose(exported.predict(windows), expected, atol=1e-5)
        # any batch size, not just the traced one
        np.testing.assert_allclose(exported.predict(windows[:1]), expected[:1], atol=1e-5)
        probabilistic = isinstance(trained, OwnGaussianStepBaseline)
        assert (exported.name, exported.source_run, exported.probabilistic) == (trained.name,
                                                                                 run_dir.name,
                                                                                 probabilistic)
        assert exported.log_variance_bounds == ((-10.0, 10.0) if probabilistic else None)
        assert (exported.task.window, exported.task.forecast_length, exported.task.targets) == ("10m", 2, targets)
        # the model is the ONNX graph - the description names no model class
        description = yaml.safe_load((tmp_path / "onnx" / trained.name / DESCRIPTION_FILENAME).read_text())
        assert description["learning_task"]["models"] == []

    rows = exported.task.pipeline.transform(df=AnnotatedDataFrame.from_file(dataset)).collect()
    assert set(targets) <= set(rows.columns)
    with pytest.raises(ValueError, match="has no model 'Missing-mixed'"):
        OnnxModel.export(run_dir, "Missing-mixed", tmp_path / "missing")


def test_materialize_writes_the_task_columns_once_with_the_run_statistics(tmp_path):
    from damast.domains.maritime.transformers import TrackCoordinates

    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path).add(
        "track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"})
    adf = AnnotatedDataFrame.from_files([_temporal_dataset(tmp_path / "test.parquet")])
    columns = ["mmsi", "date_time_utc", "track_east_km"]
    filename = tmp_path / "run" / Experiment.FEATURES_FILENAME

    transformed = pipeline.transform(adf)
    materialized = Experiment.materialize(transformed, columns=columns, filename=filename)

    assert materialized.column_names == columns
    assert [spec.name for spec in materialized.metadata.columns] == sorted(columns)
    # read from the file, not from the pipeline's input
    assert filename.as_posix() in materialized.lazyframe.explain()
    assert not list(filename.parent.glob(".*unfinished"))
    # the run's statistics were computed in the same pass
    assert transformed.pending.done
    assert pipeline.processing_stats["track"]

    # the file carries the metadata of its columns
    again = AnnotatedDataFrame.from_files([filename])
    assert set(again.column_names) == set(columns)
    assert again.collect().select(columns).equals(materialized.collect())

    with pytest.raises(ValueError, match="has no \\['unknown'\\]"):
        Experiment.materialize(pipeline.transform(adf), columns=["unknown"], filename=filename)


def test_a_run_keeps_its_specification_which_runs_it_again(tmp_path):
    from damast.core.constants import DAMAST_EXPERIMENT_SPEC
    from damast.domains.maritime.transformers import TrackCoordinates
    from damast.ml.models.baselines import ConstantPosition

    dataset = _temporal_dataset(tmp_path / "test.parquet")
    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path) \
        .add("track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"})
    targets = ["track_east_km", "track_north_km"]
    task = TemporalForecastTask(
        label="spec", pipeline=pipeline, features=targets, targets=targets,
        models=[ModelInstanceDescription(ConstantPosition, {"forecast_length": 2})],
        group_column="mmsi", timestamp_column="date_time_utc",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
        max_gap="5m", target_reference="last_input",
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1))
    experiment = Experiment(learning_task=task, input_data=dataset, output_directory=tmp_path / "runs",
                            batch_size=16, evaluation_steps=None, seed=7, max_evaluation_windows=100)

    report = Path(experiment.run())

    spec_file = report.parent / DAMAST_EXPERIMENT_SPEC
    spec = yaml.safe_load(spec_file.read_text())
    assert not set(Experiment.RECORD_KEYS) & set(spec)
    assert Experiment.from_file(spec_file).spec() == spec
    # the report holds the specification, and what the run recorded - e.g. the checksums of the input
    recorded = Experiment.from_file(report).spec()
    assert {key: value for key, value in recorded.items() if key != "input_data"} == \
        {key: value for key, value in spec.items() if key != "input_data"}
    assert spec["input_data"]["checksums"] is None
    assert recorded["input_data"]["checksums"]

    rerun = Path(Experiment.from_file(spec_file).run())

    assert rerun.parent != report.parent
    assert yaml.safe_load((rerun.parent / DAMAST_EXPERIMENT_SPEC).read_text()) == spec
    evaluation = yaml.safe_load(rerun.read_text())["evaluation"]
    assert evaluation["ConstantPosition-spec"]["windows"] == experiment._evaluation_report["ConstantPosition-spec"]["windows"]


def test_a_run_evaluates_its_models_on_other_data_after_the_test(tmp_path):
    from damast.core.constants import DAMAST_EXPERIMENT_SPEC
    from damast.domains.maritime.transformers import TrackCoordinates
    from damast.ml.experiments import DatasetEvaluation
    from damast.ml.models.baselines import ConstantPosition

    dataset = _temporal_dataset(tmp_path / "test.parquet")
    other = _temporal_dataset(tmp_path / "other.parquet")
    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path) \
        .add("track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"})
    targets = ["track_east_km", "track_north_km"]
    task = TemporalForecastTask(
        label="other", pipeline=pipeline, features=targets, targets=targets,
        models=[ModelInstanceDescription(ConstantPosition, {"forecast_length": 2})],
        group_column="mmsi", timestamp_column="date_time_utc",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
        max_gap="5m", target_reference="last_input",
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1))
    experiment = Experiment(learning_task=task, input_data=dataset, output_directory=tmp_path / "runs",
                            batch_size=16, evaluation_steps=None, seed=7, max_evaluation_windows=50,
                            evaluations=[{"label": "other", "input_data": [str(other)], "exclude_seen": False}])

    report = Path(experiment.run())

    recorded = Experiment.from_file(report)
    assert recorded.evaluated == {"other": "evaluations/other/evaluation.yaml"}
    evaluation = yaml.safe_load((report.parent / recorded.evaluated["other"]).read_text())
    assert evaluation["evaluation"]["ConstantPosition-other"]["windows"] == 50
    # the specification states the evaluation, not its result
    spec = yaml.safe_load((report.parent / DAMAST_EXPERIMENT_SPEC).read_text())
    assert [e["label"] for e in spec["evaluations"]] == ["other"]
    assert "evaluated" not in spec

    with pytest.raises(ValueError, match="are not unique"):
        Experiment(learning_task=task, input_data=dataset,
                   evaluations=[DatasetEvaluation(label="a", input_data=[str(other)])] * 2)
    with pytest.raises(ValueError, match="must name a directory"):
        DatasetEvaluation(label="a/b", input_data=[str(other)])


def _jump_dataset(path: Path) -> Path:
    """The temporal test data with a boolean column marking every 40th row of each vessel as a position jump."""
    spec = copy.deepcopy(AISTestDataSpec)
    for column in spec["columns"]:
        if column["name"] == "date_time_utc":
            column["representation_type"] = "datetime"
    spec["columns"].append({"name": "jump", "is_optional": False, "representation_type": "bool"})
    data = (AISTestData(200).dataframe
            .with_columns(pl.col("date_time_utc").str.to_datetime())
            .sort("mmsi", "date_time_utc")
            .with_columns(jump=(pl.int_range(pl.len()).over("mmsi") % 40 == 20)))
    adf = AnnotatedDataFrame(dataframe=data, metadata=MetaData.from_dict(data=spec))
    adf.export(filename=path)
    return path


def _window_forecast(tmp_path, models, training_parameters, **kwargs):
    from damast.domains.maritime.transformers import TrackCoordinates

    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path) \
        .add("track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"})
    targets = ["track_east_km", "track_north_km"]
    return TemporalForecastTask(
        label="forecast", pipeline=pipeline, features=targets, targets=targets, models=models,
        group_column="mmsi", timestamp_column="date_time_utc",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
        max_gap="5m", target_reference="last_input", training_parameters=training_parameters, **kwargs)


def test_each_epoch_is_validated_on_the_same_windows(tmp_path):
    """A model that does not change - learning rate 0 - has the same validation loss in every epoch."""
    from damast.ml.models.sequence import Baseline as SequenceBaseline

    task = _window_forecast(tmp_path,
                            models=[ModelInstanceDescription(SequenceBaseline, {"forecast_length": 2})],
                            training_parameters=TrainingParameters(epochs=3, steps_per_epoch=2, validation_steps=2,
                                                                   learning_rate=0.0, patience=10))
    experiment = Experiment(learning_task=task, input_data=_temporal_dataset(tmp_path / "data.parquet"),
                            output_directory=tmp_path / "runs", batch_size=8, evaluation_steps=None, seed=7)

    report = Path(experiment.run())

    history = pl.read_csv(report.parent / "Baseline-forecast" / HISTORY_FILENAME)
    assert history.height == 3
    assert history["val_loss"].n_unique() == 1

    # drawn by the seed: the same windows again
    features = AnnotatedDataFrame.from_file(report.parent / Experiment.FEATURES_FILENAME)
    validate = pl.read_parquet(report.parent / Experiment.GROUPS_FILENAME).filter(pl.col("partition") == "validate")
    X, y = experiment.validation_data(features, "mmsi", validate["mmsi"].to_list())
    again, _ = experiment.validation_data(features, "mmsi", validate["mmsi"].to_list())
    assert X.shape[0] == 2 * 8 and np.array_equal(X, again)


def test_segment_breaks_stay_out_of_training_and_are_reported_apart_in_the_test(tmp_path):
    from damast.ml.models.baselines import ConstantPosition

    task = _window_forecast(tmp_path,
                            models=[ModelInstanceDescription(ConstantPosition, {"forecast_length": 2})],
                            training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1),
                            segment_breaks="jump")
    assert "jump" in task.columns
    experiment = Experiment(learning_task=task, input_data=_jump_dataset(tmp_path / "data.parquet"),
                            output_directory=tmp_path / "runs", batch_size=8, evaluation_steps=None, seed=7,
                            reference_model="ConstantPosition", max_evaluation_windows=200)

    report = Path(experiment.run())

    result = yaml.safe_load(report.read_text())["evaluation"]["ConstantPosition-forecast"]
    predictions = pl.read_parquet(report.parent / "ConstantPosition-forecast" / "predictions-test.parquet")
    spanning = int(predictions["spans_break"].sum())
    assert 0 < spanning < result["windows"]
    assert result["without_breaks"]["windows"] == result["windows"] - spanning
    assert result["without_breaks"]["skill"]["ade"] == 0.0
    # the task states its breaks, so a rerun from the report keeps them
    assert Experiment.from_file(report).learning_task.segment_breaks == "jump"

    # the windows a training draws from leave the breaks out
    features = AnnotatedDataFrame.from_file(report.parent / Experiment.FEATURES_FILENAME)
    validate = pl.read_parquet(report.parent / Experiment.GROUPS_FILENAME)["mmsi"].to_list()
    windows = experiment.evaluation_windows(features, "mmsi", validate, segment_breaks=True)
    gwa = GroupWindowAccessor(features, group_column="mmsi", timestamp_column="date_time_utc")
    assert not gwa.spans_break(windows, "jump", window="10m", forecast_horizon="4m").any()


class CourseSinCos(PipelineElement):
    @damast.core.describe("The course as sine and cosine")
    @damast.core.input({"cog": {}})
    @damast.core.output({"cog_sin": {}, "cog_cos": {}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        radians = pl.col(self.get_name("cog")).radians()
        df.lazyframe = df.lazyframe.with_columns(radians.sin().alias(self.get_name("cog_sin")),
                                                 radians.cos().alias(self.get_name("cog_cos")))
        return df


def test_a_forecast_is_evaluated_per_turn_and_at_most_so_many_windows_per_vessel(tmp_path):
    from damast.domains.maritime.transformers import TrackCoordinates
    from damast.ml.models.baselines import ConstantPosition

    data = _temporal_dataset(tmp_path / "data.parquet")
    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path) \
        .add("track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"}) \
        .add("course", CourseSinCos())
    targets = ["track_east_km", "track_north_km"]
    course = ["cog_sin", "cog_cos"]
    task = TemporalForecastTask(
        label="turns", pipeline=pipeline, features=[*targets, *course], targets=targets,
        models=[ModelInstanceDescription(ConstantPosition, {"forecast_length": 2})],
        group_column="mmsi", timestamp_column="date_time_utc",
        window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
        max_gap="5m", target_reference="last_input",
        training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1))
    experiment = Experiment(learning_task=task, input_data=data, output_directory=tmp_path / "runs",
                            batch_size=8, evaluation_steps=None, seed=7, reference_model="ConstantPosition",
                            max_windows_per_group=4, course_features=course)

    report = Path(experiment.run())

    result = yaml.safe_load(report.read_text())["evaluation"]["ConstantPosition-turns"]
    predictions = pl.read_parquet(report.parent / "ConstantPosition-turns" / "predictions-test.parquet")
    assert predictions.group_by("mmsi").len()["len"].max() <= 4
    assert predictions["turn_deg"].is_between(0, 180).all()

    counts = {stratum: predictions["turn_deg"].is_between(low, high, closed="left").sum()
              for stratum, (low, high) in Experiment.TURN_STRATA.items()}
    assert {stratum: r["windows"] for stratum, r in result["turns"].items()} == \
        {stratum: count for stratum, count in counts.items() if count}
    assert all(r["skill"]["ade"] == 0.0 for r in result["turns"].values())

    recorded = Experiment.from_file(report)
    assert (recorded.max_windows_per_group, recorded.course_features) == (4, course)
    with pytest.raises(ValueError, match="course_features must be"):
        Experiment(learning_task=task, input_data=data, course_features=["cog_sin"])


def test_a_forecast_reports_the_importance_of_input_groups_and_carries_columns(tmp_path):
    """Dead reckoning relies on the track, not on the course: only shuffling the track makes it worse."""
    from damast.domains.maritime.transformers import TrackCoordinates
    from damast.ml.models.baselines import ConstantVelocity

    data = _temporal_dataset(tmp_path / "data.parquet")
    pipeline = DataProcessingPipeline(name="tracks", base_dir=tmp_path) \
        .add("track", TrackCoordinates(), name_mappings={"group": "mmsi", "sort": "date_time_utc"}) \
        .add("course", CourseSinCos())
    targets = ["track_east_km", "track_north_km"]
    course = ["cog_sin", "cog_cos"]
    reckoning = {"forecast_length": 2, "position_features": targets, "window": "10m", "forecast_horizon": "4m"}

    def experiment(features, training_seed=None, **kwargs):
        task = TemporalForecastTask(
            label="importance", pipeline=pipeline, features=features, targets=targets,
            models=[ModelInstanceDescription(ConstantVelocity, reckoning)],
            group_column="mmsi", timestamp_column="date_time_utc",
            window="10m", sequence_length=5, forecast_horizon="4m", forecast_length=2,
            max_gap="5m", target_reference="last_input", carried_columns=[*course, "sog"],
            training_parameters=TrainingParameters(epochs=1, steps_per_epoch=1, validation_steps=1))
        return Experiment(learning_task=task, input_data=data, output_directory=tmp_path / "runs",
                          batch_size=8, evaluation_steps=None, seed=7, max_evaluation_windows=60,
                          training_seed=training_seed, **kwargs)

    with_course = experiment([*targets, *course], training_seed=3, course_features=course,
                             importance_groups={"track": targets, "course": course})
    report = Path(with_course.run())

    # no trainable weights, nothing learned to rely on: no importance in the evaluation
    assert "importance" not in yaml.safe_load(report.read_text())["evaluation"]["ConstantVelocity-importance"]

    # its reliance on the track all the same, as the evaluation measures it
    features = AnnotatedDataFrame.from_file(report.parent / Experiment.FEATURES_FILENAME)
    test = pl.read_parquet(report.parent / Experiment.GROUPS_FILENAME).filter(pl.col("partition") == "test")
    windows = with_course.evaluation_windows(features, "mmsi", test["mmsi"].to_list(), max_windows=60, seed=7)
    model = with_course._trained_models[0]
    y_true, _, last_inputs = model.predict_batches(with_course.create_generator(
        features, "mmsi", windows["mmsi"].unique().to_list(), infinite=False, windows=windows))
    importance = with_course.permutation_importance(model, features, "mmsi", windows, y_true, last_inputs)
    assert importance["track"]["increase"] > 0.0
    assert (importance["course"]["increase"], importance["course"]["std"]) == (0.0, 0.0)
    assert all(value == 0.0 for value in importance["course"]["turns"].values())

    predictions = pl.read_parquet(report.parent / "ConstantVelocity-importance" / "predictions-test.parquet")
    # carried, not an input: its value at the end of the input
    assert predictions["last_sog"].null_count() == 0

    recorded = Experiment.from_file(report)
    assert (recorded.training_seed, recorded.importance_groups) == (3, {"track": targets, "course": course})
    assert recorded.learning_task.carried_columns == [*course, "sog"]

    # without the course as input, the same columns kept: the same features - and another training seed keeps the
    # split and the windows
    without_course = experiment(targets, training_seed=4)
    assert without_course.features_determined_by("input")[0]["columns"] == \
        with_course.features_determined_by("input")[0]["columns"]
    again = Path(without_course.run())
    assert pl.read_parquet(again.parent / Experiment.GROUPS_FILENAME).equals(
        pl.read_parquet(report.parent / Experiment.GROUPS_FILENAME))
    others = pl.read_parquet(again.parent / "ConstantVelocity-importance" / "predictions-test.parquet")
    assert others.select("mmsi", "window_start").equals(predictions.select("mmsi", "window_start"))
    assert others["last_cog_cos"].null_count() == 0

    with pytest.raises(ValueError, match="importance groups"):
        experiment(targets, importance_groups={"x": ["unknown"]})
