"""
Module containing functionality to setup up an Machine-Learning Experiment
"""
from __future__ import annotations

import datetime
import importlib
import copy
import os
import shutil
import tempfile
import time
from collections.abc import Iterable, Sequence
import logging
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

import numpy as np
import polars as pl
import pydantic
import yaml

from damast.core.constants import DAMAST_EXPERIMENT_REPORT, DAMAST_EXPERIMENT_SPEC
from damast.core.data_input import DataInput
from damast.core.dataframe import AnnotatedDataFrame
from damast.core.dataprocessing import DAMAST_STATS_SUFFIX, VAEX_STATE_SUFFIX, DataProcessingPipeline
from damast.core.digest import Digest
from damast.core.metadata import MetaData, ValidationMode
from damast.core.partitions import GroupPartitions, PartitionCount
from damast.core.types import DataFrame
from damast.data_handling.accessors import (
    GroupSequenceAccessor,
    GroupWindowAccessor,
    partition_sizes,
)
from damast.ml import keras
from damast.ml import losses  # registers damast's losses, so that a training can name them
from damast.ml.evaluation import (
    ClassificationMetrics,
    ForecastMetrics,
    GaussianMetrics,
)
from damast.ml.models.base import BaseModel, ModelInstanceDescription
from damast.ml.protocol import Protocol, StageComparison, StageRecord, StageStore
from damast.utils import set_random_seed
from damast.utils.environment import Environment
from damast.utils.time import Duration

logger: logging.Logger = logging.getLogger(__name__)

__all__ = [
    "ClassificationTask",
    "DatasetEvaluation",
    "Experiment",
    "ForecastTask",
    "LearningTask",
    "ModelInstanceDescription",
    "TemporalForecastTask",
    "TrainingParameters"
]

class TrainingParameters(NamedTuple):
    epochs: int = 10
    steps_per_epoch: int = 10
    validation_steps: int = 12
    learning_rate: float = 0.1
    #: Name of a keras loss, None for the learning task's :attr:`LearningTask.default_loss`
    loss_function: str | None = None
    #: Name of a keras optimizer, e.g. ``"sgd"`` or ``"adam"``
    optimizer: str = "sgd"
    #: Names of keras metrics, None for the learning task's :attr:`LearningTask.default_metrics`
    metrics: list[str] | None = None
    #: Largest norm of each gradient, which the optimizer clips it to - None for no clipping
    clipnorm: float | None = None
    #: Epochs without an improvement of the validation loss, after which the training stops
    patience: int = 10
    #: Smallest change of the validation loss that counts as an improvement
    min_delta: float = 0.0
    #: Epochs without an improvement, after which the learning rate is reduced - None to keep it
    reduce_lr_patience: int | None = None
    #: Factor the learning rate is reduced by
    reduce_lr_factor: float = 0.5


class LearningTask:
    """
    Description of a trainable Learning Task.

    This class can associate a processing pipeline with a set of model to train and evaluation.

    :param label: Label of this learning task (e.g. to uniquely mark the combination of task and learning parameters)
           This label will be used to suffix the model-specific subfolder
    :param pipeline: The processing / feature extraction pipeline
    :param features: The features that this machine-learning model requires as input
    :param targets: The output features aka targets that this machine-learning model provides
    :param models: The actual model instances, i.e. model + parameters, that this learning
           task shall comprise
    """
    label: str
    pipeline: DataProcessingPipeline
    features: list[str]
    targets: list[str]

    models: list[ModelInstanceDescription]
    training_parameters: TrainingParameters = TrainingParameters()

    #: Attributes of a subclass, which it stores and compares in addition to those of a learning task
    FIELDS: ClassVar[tuple[str, ...]] = ()

    #: Loss and metrics of a training whose parameters name none
    default_loss: ClassVar[str] = "mse"
    default_metrics: ClassVar[list[str]] = ["mse"]

    def __init__(self, *,
                 label: str,
                 pipeline: dict[str, Any] | DataProcessingPipeline,
                 features: list[str],
                 models: list[dict[str, Any] | ModelInstanceDescription],
                 targets: list[str] | None = None,
                 training_parameters: dict[str, Any] | TrainingParameters = TrainingParameters(),
                 ):

        self.label = label

        if isinstance(pipeline, DataProcessingPipeline):
            self.pipeline = pipeline
        elif isinstance(pipeline, dict):
            self.pipeline = DataProcessingPipeline(**pipeline)
        else:
            raise TypeError(f"{self.__class__.__name__}.__init__: could not instantiate DataProcessingPipeline"
                             f" from {type(pipeline)}")

        self.features = features
        if targets is None:
            self.targets = self.features
        else:
            self.targets = targets

        self.models = []
        for m in models:
            if isinstance(m, ModelInstanceDescription):
                self.models.append(m)
            elif isinstance(m, dict):
                self.models.append(ModelInstanceDescription.from_dict(data=m))
            else:
                raise TypeError(f"{self.__class__.__name__}.__init__: could not instantiate ModelInstanceDescription"
                                 f" from {type(m)}")

        if isinstance(training_parameters, TrainingParameters):
            self.training_parameters = training_parameters
        elif isinstance(training_parameters, dict):
            self.training_parameters = TrainingParameters(**training_parameters)
        else:
            raise TypeError(f"{self.__class__.__name__}.__init__: training_parameters must be either "
                             f"dict or TrainingParameters object")

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        if "module_name" not in data:
            raise KeyError(f"{cls.__name__}.create: missing 'module_name'")

        if "class_name" not in data:
            raise KeyError(f"{cls.__name__}.create: missing 'class_name'")

        module_name = data["module_name"]
        class_name = data["class_name"]

        m_module = importlib.import_module(module_name)
        if hasattr(m_module, class_name):
            del data["module_name"]
            del data["class_name"]

            klass = getattr(m_module, class_name)
            return klass(**data)

        raise ValueError(f"{cls.__name__}.from_dict: could not find '{class_name}' in '{module_name}'")

    def __iter__(self):
        yield "module_name", self.__class__.__module__
        yield "class_name", self.__class__.__qualname__

        yield "label", self.label
        yield "pipeline", dict(self.pipeline)
        yield "features", self.features
        yield "targets", self.targets
        yield "models", [dict(x) for x in self.models]

        yield "training_parameters", self.training_parameters._asdict() # type: ignore

        for name in self.FIELDS:
            yield name, getattr(self, name)

    @property
    def columns(self) -> list[str]:
        """The columns of the pipeline's result the task reads: its features and targets."""
        return list(dict.fromkeys([*self.features, *self.targets]))

    def __eq__(self, other) -> bool:
        if type(self) is not type(other):
            return False

        return all(getattr(self, name) == getattr(other, name)
                   for name in ["pipeline", "features", "targets", "models", "training_parameters", *self.FIELDS])


class ForecastTask(LearningTask):
    sequence_length: int
    forecast_length: int
    group_column: str

    FIELDS: ClassVar[tuple[str, ...]] = (
        "group_column",
        "sequence_length",
        "forecast_length",
    )

    def __init__(self, *,
                 label: str,
                 pipeline: dict[str, Any] | DataProcessingPipeline,
                 group_column: str,
                 features: list[str],
                 sequence_length: int,
                 forecast_length: int,
                 models: list[dict[str, Any] | ModelInstanceDescription],
                 targets: list[str] | None = None,
                 training_parameters: dict[str, Any] | TrainingParameters = TrainingParameters(),
                 ):
        super().__init__(label=label,
                         pipeline=pipeline,
                         features=features,
                         models=models,
                         targets=targets,
                         training_parameters=training_parameters)

        self.group_column = group_column
        self.sequence_length = sequence_length
        self.forecast_length = forecast_length

    @property
    def columns(self) -> list[str]:
        """The columns of the pipeline's result the task reads: its group, features and targets."""
        return list(dict.fromkeys([self.group_column, *super().columns]))


class TemporalForecastTask(ForecastTask):
    """
    Forecast task whose input window and forecast horizon are defined in time rather than by a number of rows.

    Sequences are generated by :class:`damast.data_handling.accessors.GroupWindowAccessor`: each input window
    of duration ``window`` (:math:`H^{-}`) is resampled to ``sequence_length`` (:math:`L^{-}`) equidistant
    points, and the ``forecast_horizon`` (:math:`H^{+}`) following it to ``forecast_length`` (:math:`L^{+}`)
    points. Windows are only drawn inside stretches in which no two consecutive rows lie further apart than
    ``max_gap``, so an interpolation never bridges a larger gap.

    Durations are given as duration string (e.g. ``"30m"``) if ``timestamp_column`` is a datetime, otherwise as a
    number in the unit of ``timestamp_column`` - :class:`datetime.timedelta` is not supported, since it cannot be
    stored in the experiment file.

    :param timestamp_column: Name of the time column
    :param window: Duration of the input window
    :param forecast_horizon: Duration between the end of the input window and the last forecast point
    :param max_gap: Maximum time between two consecutive rows that may be interpolated
    :param step_features: Features that hold the last row's value instead of being interpolated, e.g.
        so that no input looks ahead of its grid point
    :param target_reference: ``"absolute"`` for the targets as they are, ``"last_input"`` for their change
        since the end of the input window - e.g. a displacement from cumulative track coordinates
    :param segment_breaks: A boolean column of the pipeline's result marking rows no training or validation
        window may contain, e.g. a position jump - the test reports the windows without them apart
    :param carried_columns: Columns of the pipeline's result the features keep besides the inputs, e.g. to tell
        windows apart in an evaluation: the predictions hold their value at the end of each window's input
        (``last_<column>``) - unless it is an input. Runs whose inputs differ but whose columns are the same share
        their features
    """
    timestamp_column: str
    window: str | float
    forecast_horizon: str | float
    max_gap: str | float
    step_features: list[str] | None
    target_reference: str
    segment_breaks: str | None
    carried_columns: list[str] | None

    FIELDS: ClassVar[tuple[str, ...]] = (
        *ForecastTask.FIELDS,
        "timestamp_column",
        "window",
        "forecast_horizon",
        "max_gap",
        "step_features",
        "target_reference",
        "segment_breaks",
        "carried_columns",
    )

    def __init__(self, *,
                 timestamp_column: str,
                 window: str | float,
                 forecast_horizon: str | float,
                 max_gap: str | float,
                 step_features: list[str] | None = None,
                 target_reference: str = "absolute",
                 segment_breaks: str | None = None,
                 carried_columns: list[str] | None = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.step_features = step_features
        self.target_reference = target_reference
        self.segment_breaks = segment_breaks
        self.carried_columns = None if carried_columns is None else list(carried_columns)

        for name, value in [("window", window), ("forecast_horizon", forecast_horizon), ("max_gap", max_gap)]:
            if isinstance(value, datetime.timedelta):
                raise TypeError(f"{self.__class__.__name__}.__init__: {name} must be a duration string or number,"
                                f" got a timedelta")

        self.timestamp_column = timestamp_column
        self.window = window
        self.forecast_horizon = forecast_horizon
        self.max_gap = max_gap

    @property
    def columns(self) -> list[str]:
        """
        The columns of the pipeline's result the task reads: its group, time, features, targets, breaks and carried
        columns.
        """
        breaks = [] if self.segment_breaks is None else [self.segment_breaks]
        return list(dict.fromkeys([self.group_column, self.timestamp_column, *self.features, *self.targets,
                                   *breaks, *(self.carried_columns or [])]))


class ClassificationTask(LearningTask):
    """
    Classification of time windows of a group by a label that is constant per group, e.g. the type of a
    vessel from a window of its movement.

    Windows are generated as for :class:`TemporalForecastTask`, by
    :class:`damast.data_handling.accessors.GroupWindowAccessor`: each input window of duration ``window`` is
    resampled to ``sequence_length`` equidistant points, inside stretches without a gap larger than
    ``max_gap``. The target of a window is the one-hot encoded ``label_column`` of its group over
    ``classes``; the model has one output per class, in this order (:attr:`targets`). Groups whose label is
    missing or not one of the classes are left out; a group with more than one label is an error.

    The groups are split into the partitions stratified by their label, so that a rare class is present
    in all of them.

    :param label_column: Column of the label
    :param classes: The labels to learn, in the order of the model's outputs
    :param group_column: Column identifying a group
    :param timestamp_column: Name of the time column
    :param window: Duration of the input window
    :param sequence_length: Number of equidistant points the input window is resampled to
    :param max_gap: Maximum time between two consecutive rows that may be interpolated
    :param step_features: Features that hold the last row's value instead of being interpolated, e.g. a
        one-hot encoded status
    :param balance_classes: If True, training and validation draw the groups so that each class is
        equally likely; the evaluation keeps the data's own distribution
    """
    label_column: str
    classes: list[str]
    group_column: str
    timestamp_column: str
    window: str | float
    sequence_length: int
    max_gap: str | float
    step_features: list[str] | None
    balance_classes: bool

    FIELDS: ClassVar[tuple[str, ...]] = (
        "label_column",
        "classes",
        "group_column",
        "timestamp_column",
        "window",
        "sequence_length",
        "max_gap",
        "step_features",
        "balance_classes",
    )

    default_loss: ClassVar[str] = "categorical_crossentropy"
    default_metrics: ClassVar[list[str]] = ["categorical_accuracy"]

    def __init__(self, *,
                 label: str,
                 pipeline: dict[str, Any] | DataProcessingPipeline,
                 features: list[str],
                 models: list[dict[str, Any] | ModelInstanceDescription],
                 label_column: str,
                 classes: list[str],
                 group_column: str,
                 timestamp_column: str,
                 window: str | float,
                 sequence_length: int,
                 max_gap: str | float,
                 step_features: list[str] | None = None,
                 balance_classes: bool = True,
                 targets: list[str] | None = None,
                 training_parameters: dict[str, Any] | TrainingParameters = TrainingParameters()):
        classes = [str(c) for c in classes]
        # 'targets' only comes back from a saved task, as a copy of the classes
        if targets is not None and list(targets) != classes:
            raise ValueError(f"{self.__class__.__name__}.__init__: targets {targets} differ from the"
                             f" classes {classes}")
        super().__init__(label=label, pipeline=pipeline, features=features, models=models,
                         targets=classes, training_parameters=training_parameters)

        self.label_column = label_column
        self.classes = classes
        self.group_column = group_column
        self.timestamp_column = timestamp_column
        self.window = window
        self.sequence_length = sequence_length
        self.max_gap = max_gap
        self.step_features = step_features
        self.balance_classes = balance_classes

    @property
    def columns(self) -> list[str]:
        """The columns of the pipeline's result the task reads: its group, time, label and features - its
        targets are the classes, not columns."""
        return list(dict.fromkeys([self.group_column, self.timestamp_column, self.label_column, *self.features]))


#: Learning tasks whose sequences are windows in time rather than a number of rows
_WINDOW_TASKS = (TemporalForecastTask, ClassificationTask)


class DatasetEvaluation(pydantic.BaseModel):
    """
    An evaluation of an experiment's trained models on other data than its test groups - e.g. later days, or another
    source - which its run does after the test, see :meth:`Experiment.evaluate_experiment`.

    :param label: Name of the data, and of its directory ``evaluations/<label>`` in the run's directory
    :param input_data: The data, as an input or its description, see :meth:`damast.core.data_input.DataInput.create`
    :param exclude_seen: Whether to leave out the groups the run trained and validated on
    :param max_windows: At most this many windows, drawn at random - None for the experiment's
        ``max_evaluation_windows``
    """

    model_config = pydantic.ConfigDict(frozen=True)

    label: str
    input_data: dict[str, Any]
    exclude_seen: bool = True
    max_windows: int | None = None

    @pydantic.field_validator("input_data", mode="before")
    @classmethod
    def described(cls, value: Any) -> dict[str, Any]:
        """An input as its description, e.g. a lake selection as the selection - resolved when evaluated."""
        return DataInput.create(value).describe()

    @pydantic.field_validator("label")
    @classmethod
    def a_directory_name(cls, value: str) -> str:
        if not value or Path(value).name != value:
            raise ValueError(f"DatasetEvaluation.label: must name a directory, was '{value}'")

        return value


class Experiment:
    MARKER_FILE: str = ".damast_experiment"

    #: The features a run trains and evaluates on, in its directory - see :meth:`materialize`
    FEATURES_FILENAME: str = "features.parquet"
    TIMESTAMP_FORMAT: str = "%Y%m%d-%H%M%S"

    #: The directory of the :class:`damast.ml.protocol.StageStore` in the output directory
    STAGES_DIRNAME: str = "stages"

    #: The split of a run's groups into train, test and validate, in its directory
    GROUPS_FILENAME: str = "groups.parquet"

    #: Entries of a report which a run records - what happened and came out - rather than what to run
    RECORD_KEYS: ClassVar[tuple[str, ...]] = (
        "timestamp",
        "evaluation",
        "environment",
        "partitioned",
        "protocol",
        "evaluated",
    )

    #: The directory of the evaluations of a run on other data, in its directory - see :class:`DatasetEvaluation`
    EVALUATIONS_DIRNAME: str = "evaluations"

    #: Keys of an input's description that do not change the data it reads
    INPUT_VOLATILE_KEYS: ClassVar[tuple[str, ...]] = (
        "verify",
        "mismatches",
        "cache_file",
    )

    learning_task: LearningTask

    #: The data, see :class:`damast.core.data_input.DataInput`
    input_data: DataInput

    #: The software of the last run, see :class:`damast.utils.environment.Environment`
    environment: dict[str, Any] | None

    #: The stages of the last run, see :class:`damast.ml.protocol.Protocol`
    protocol: Protocol

    #: Whether a run reuses and stores the results of its stages, see :class:`damast.ml.protocol.StageStore`
    stage_store: bool

    #: Features forming a one-hot group, by which the evaluation on fixed windows is broken down
    evaluation_groups: list[str] | None

    #: The sine and cosine of the course among the features, by which a forecast's evaluation is broken down
    #: into the strata of :attr:`TURN_STRATA`
    course_features: list[str] | None

    #: Strata of the turn of a window's forecast, in degrees: [from, to)
    TURN_STRATA: ClassVar[dict[str, tuple[float, float]]] = {
        "straight": (0.0, 10.0),
        "moderate": (10.0, 45.0),
        "turning": (45.0, 181.0),
    }

    output_directory: Path
    label: str

    _batch_size: int
    _split_data_ratios: list[float]

    _timestamp: datetime.datetime
    _evaluation_steps: int
    _evaluation_report: dict[str, dict[str, Any]]

    _trained_models: list[BaseModel]

    def __init__(self,
                 learning_task: dict[str, Any] | LearningTask,
                 input_data: str | Path | list[str | Path] | dict[str, Any] | DataInput,
                 output_directory: str | Path = tempfile.gettempdir(),
                 batch_size: int = 2,
                 evaluation_steps=1,
                 split_data_ratios: list[float] = [0.8, 0.1, 0.1],
                 label: str = "damast-ml-experiment",
                 timestamp: str | datetime.datetime = datetime.datetime.now(datetime.timezone.utc),
                 evaluation={},
                 seed: int | None = None,
                 max_evaluation_windows: int | None = None,
                 max_windows_per_group: int | None = None,
                 reference_model: str | None = None,
                 environment: dict[str, Any] | None = None,
                 partitions: int | PartitionCount | dict[str, Any] = 1,
                 partitioned: dict[str, Any] | None = None,
                 stage_store: bool = True,
                 protocol: Protocol | list[dict[str, Any]] | None = None,
                 evaluation_groups: list[str] | None = None,
                 course_features: list[str] | None = None,
                 evaluations: list[DatasetEvaluation | dict[str, Any]] | None = None,
                 evaluated: dict[str, str] | None = None,
                 training_seed: int | None = None,
                 importance_groups: dict[str, list[str]] | None = None,
                 importance_repeats: int = 3,
                 ):
        """
        :param learning_task:  A description of the machine-learning model setup
        :param input_data: The data: a file or files, an input such as
            :class:`damast.domains.maritime.ais.AISLakeInput`, or its description from a report - see
            :meth:`damast.core.data_input.DataInput.create`. A run records the files it read with their
            checksums, and a run from the report checks them before it reads them.
        :param evaluation_steps: Number of batches the trained models are evaluated on; None for one
            pass over fixed, non-overlapping windows of the test groups (window tasks only, see
            :func:`evaluate_on_windows`)
        :param split_data_ratios: Relative sizes of the (train, test, validate) partitions of the
            input groups; normalized, so that they sum to 1
        :param label:
        :param timestamp:
        :param evaluation:
        :param batch_size: The batch-size
        :param output_directory: Path to direct output to
        :param seed: If given, the seed of all random draws - the split of the groups, the windows and
            the initial weights - see :func:`damast.utils.set_random_seed`
        :param max_evaluation_windows: If given, the evaluation on fixed windows uses at most this many,
            drawn at random
        :param max_windows_per_group: If given, fixed windows - of the test, the evaluations and the
            validation - hold at most this many of each group, drawn at random before
            ``max_evaluation_windows``
        :param reference_model: Class name of one of the task's models, e.g. ``"ConstantVelocity"`` - the
            evaluation on fixed windows of a forecast then gives each model's skill relative to it, see
            :meth:`damast.ml.evaluation.ForecastMetrics.skill_scores`
        :param environment: The software of an earlier run, as its report recorded it - replaced by
            :meth:`run`
        :param partitions: Compute the features on the input split by the task's group into this many parts,
            one after another - so that only one part is held at a time; the result is the same, see
            :meth:`compute_features`. Instead of a number, a rule deciding it from the input's rows, e.g.
            :class:`damast.core.partitions.RowsPerPartition` - or its description from a report
        :param partitioned: The parts of an earlier run, as its report recorded them - replaced by :meth:`run`
        :param stage_store: Whether a run takes the features from the store in the output directory (see
            :attr:`STAGES_DIRNAME`) when an earlier run computed them from the same input, pipeline and code - and
            stores those it computes; False to compute and store nothing, e.g. to verify a run
        :param protocol: The stages of an earlier run, as its report recorded them - replaced by :meth:`run`, see
            :meth:`verify`
        :param evaluation_groups: Features of the task forming a one-hot group, e.g. a vessel's type - the
            evaluation on fixed windows then also gives each group's metrics (and skill), by the group of a
            window's last input step, see :meth:`evaluate_on_windows`
        :param course_features: The sine and cosine of the course among the features of a forecast of an east and
            north displacement - the evaluation on fixed windows then also gives the metrics (and skill) per
            stratum of the forecast's turn (:attr:`TURN_STRATA`, :meth:`turn_degrees`)
        :param evaluations: Evaluations of the trained models on other data, done by a run after the test - see
            :class:`DatasetEvaluation`; a window task only
        :param evaluated: Per evaluation of an earlier run the path of its ``evaluation.yaml``, relative to the run's
            directory, as its report recorded it - replaced by :meth:`run`
        :param training_seed: If given, the seed of the training alone - its initial weights and the windows it
            draws - while ``seed`` keeps the split and the windows of the validation and the test: runs that differ
            only in it tell what difference is the noise of a training
        :param importance_groups: Per name a group of the task's features - the evaluation on fixed windows of a
            forecast then also gives each model's permutation importance of each group, see
            :meth:`permutation_importance`
        :param importance_repeats: Permutations per group of the importance
        :raise ValueError: If partitions is a number less than 1, an evaluation group or a feature of an importance
            group is not a feature, two evaluations have the same label, or there are evaluations of a task that is
            not a window task
        """
        if isinstance(learning_task, LearningTask):
            self.learning_task = learning_task
        elif isinstance(learning_task, dict):
            self.learning_task = LearningTask.from_dict(data=learning_task)
        else:
            raise TypeError(f"{self.__class__.__name__}.__init__: learning_task must be either "
                             f"dict or LearningTask object, was {type(learning_task)}")

        self.input_data = DataInput.create(input_data)
        self.environment = environment

        self.output_directory = Path(output_directory)
        self.label = label

        self._batch_size = batch_size
        self._evaluation_steps = evaluation_steps
        self._split_data_ratios = split_data_ratios
        if isinstance(timestamp, str):
            timestamp = datetime.datetime.strptime(timestamp, Experiment.TIMESTAMP_FORMAT).replace(
                tzinfo=datetime.timezone.utc)

        self._timestamp = timestamp
        self._evaluation_report = evaluation
        self._trained_models = []
        self.seed = seed
        self.max_evaluation_windows = max_evaluation_windows
        self.max_windows_per_group = max_windows_per_group

        model_classes = [m.model.__name__ for m in self.learning_task.models]
        if reference_model is not None and reference_model not in model_classes:
            raise ValueError(f"{self.__class__.__name__}.__init__: reference_model '{reference_model}' is not"
                             f" one of the task's models {model_classes}")

        self.reference_model = reference_model

        self.evaluation_groups = None if evaluation_groups is None else list(evaluation_groups)
        unknown = sorted(set(self.evaluation_groups or []) - set(self.learning_task.features))
        if unknown:
            raise ValueError(f"{self.__class__.__name__}.__init__: the evaluation groups {unknown} are not"
                             f" features of the task")

        self.training_seed = training_seed
        self.importance_groups = None if importance_groups is None else {name: list(features) for name, features
                                                                         in importance_groups.items()}
        self.importance_repeats = importance_repeats
        unknown = sorted({f for features in (self.importance_groups or {}).values() for f in features}
                         - set(self.learning_task.features))
        if unknown:
            raise ValueError(f"{self.__class__.__name__}.__init__: the importance groups' {unknown} are not"
                             f" features of the task")

        self.course_features = None if course_features is None else list(course_features)
        if self.course_features is not None:
            task = self.learning_task
            if (len(self.course_features) != 2 or not set(self.course_features) <= set(task.features)
                    or getattr(task, "target_reference", None) != "last_input" or len(task.targets) != 2):
                raise ValueError(f"{self.__class__.__name__}.__init__: course_features must be the sine and cosine"
                                 f" of the course among the features of a forecast of an east and north"
                                 f" displacement (target_reference='last_input'), got {self.course_features}")

        self.partitions = PartitionCount.create(partitions)
        self.partitioned = partitioned

        self.stage_store = stage_store
        self.protocol = Protocol.create(protocol)

        self.evaluations = [DatasetEvaluation.model_validate(e) if isinstance(e, dict) else e
                            for e in evaluations or []]
        labels = [e.label for e in self.evaluations]
        if len(set(labels)) != len(labels):
            raise ValueError(f"{self.__class__.__name__}.__init__: the labels of the evaluations {labels} are not"
                             f" unique")

        if self.evaluations and not isinstance(self.learning_task, _WINDOW_TASKS):
            raise ValueError(f"{self.__class__.__name__}.__init__: evaluations on other data need a window task, not"
                             f" {self.learning_task.__class__.__name__}")

        self.evaluated = dict(evaluated or {})

    @classmethod
    def from_file(cls,
                  filename: str | Path) -> Experiment:
        if not Path(filename).exists():
            raise FileNotFoundError(f"{cls.__name__}.from_file: the given experiment description file"
                                    f" does not exist: '{filename}'")

        with open(filename, "r") as f:
            data = yaml.load(f, Loader=yaml.SafeLoader)
            return cls(**data)

    def spec(self) -> dict[str, Any]:
        """
        The specification of the experiment: what to run, without what a run recorded (:attr:`RECORD_KEYS`).

        :meth:`from_file` reads it as it reads a report, so that ``Experiment.from_file(spec).run()`` runs it.

        :return: The experiment's description, without the entries of a run
        """
        return {key: value for key, value in dict(self).items() if key not in self.RECORD_KEYS}

    def save(self,
             filename: str | Path,
             spec_only: bool = False):
        """
        Save the experiment as yaml.

        :param filename: Name of the file
        :param spec_only: Whether to save only the specification (:meth:`spec`) - otherwise the report, which
            also holds what a run recorded
        """
        with open(filename, "w") as f:
            yaml.dump(self.spec() if spec_only else dict(self), f)

    @classmethod
    def create_experiment_directory(cls,
                                    base_dir: str | Path,
                                    label: str) -> Path:
        """Create an experiment directory inside the output directory.

        The created directory is prefixed with a time-stamp indicating when it was created - and numbered if a
        directory of the same second exists, e.g. of a run whose stages were all reused.

        """
        prefix = datetime.datetime.now(datetime.timezone.utc).strftime(cls.TIMESTAMP_FORMAT)
        Path(base_dir).mkdir(parents=True, exist_ok=True)
        experiment_dir = Path(base_dir) / f"{prefix}-{label}"
        number = 1
        while True:
            try:
                experiment_dir.mkdir()
                break
            except FileExistsError:
                number += 1
                experiment_dir = Path(base_dir) / f"{prefix}-{number}-{label}"

        Experiment.touch_marker(experiment_dir)

        return experiment_dir

    @classmethod
    def validate_experiment_dir(cls, dir: str | Path) -> Path:
        """
        Validate that a particular directory is an "experiment" directory.

        Experiment directories will have a hidden marker file

        :param dir: Path or name of the directorry
        :return: Directory Path
        """
        experiment_dir = Path(dir)
        if not experiment_dir.exists():
            raise FileNotFoundError(f"{cls.__name__}.from_directory: {dir} does not exist")

        if not experiment_dir.is_dir():
            raise NotADirectoryError(f"{cls.__name__}.from_directory: {dir}")

        if not (experiment_dir / cls.MARKER_FILE).exists():
            raise NotADirectoryError(f"{cls.__name__}.from_directory: {dir} is not an experiment result directory")

        return experiment_dir

    @classmethod
    def from_directory(cls, dir: str | Path) -> dict[str, keras.Model]:
        """
        Create an experiment object by loading a directory with experiment artifacts.

        Note that currently keras models will be loaded, when available.

        :param dir: Directory with experiment artifacts
        :return: Dictionary of loaed
        """
        experiment_dir = cls.validate_experiment_dir(dir=dir)

        models = {}

        import keras.models

        from damast.ml.models.base import MODEL_TF_KERAS

        # Load available models
        for dirname in os.listdir(str(experiment_dir)):
            model_keras = experiment_dir / dirname / MODEL_TF_KERAS
            if model_keras.exists():
                models[Path(dirname).stem] = keras.models.load_model(model_keras)

        return models

    @classmethod
    def touch_marker(cls, dir: str | Path):
        """
        Create a marker file in a given directory.

        :param dir: Directory where to create the marker file
        """
        path = Path(dir)
        if not path.exists():
            raise FileNotFoundError(f"{cls.__name__}.touch_marker: {path} does not exist")
        elif not path.is_dir():
            raise NotADirectoryError(f"{cls.__name__}.touch_marker: {path} is not a directory")

        with open(path / cls.MARKER_FILE, "a"):
            pass

    @classmethod
    def compute_train_test_validate_groups(cls,
                                           adf: AnnotatedDataFrame,
                                           group: str,
                                           ratios: list[float],
                                           strata: dict[Any, Any] | None = None) -> list[pl.DataFrame]:
        """
        Given a :class:`damast.AnnotatedDataFrame` and a column name, split the dataframe into groups
        based on the column name. The size of each group is determined by the ratio.

        The groups are sorted before they are shuffled, so that the split only depends on the random
        seed (see :func:`damast.utils.set_random_seed`), not on the order the groups were found in.

        ..note::
            This function does not modify anything in the incoming dataframe.

        :param adf: The available data in the input data frame
        :param group: In case this deals with timeseries / sequence data, the group will relate to multiple rows
        :param ratios: Ratio between the train, test and validate dataset
        :param strata: If given, the stratum of each group, e.g. its label: each stratum is split by the
            ratios on its own, so that every partition holds each stratum in proportion. Groups without
            a stratum are left out.
        """
        groups = adf[group].unique().sort(group).collect()
        if strata is None:
            return cls._split(groups.select(pl.col(group).shuffle()), ratios)

        groups = groups.filter(pl.col(group).is_in(list(strata)))
        stratum = pl.Series([strata[g] for g in groups[group].to_list()])
        partitions = [cls._split(groups.filter(stratum == value).select(pl.col(group).shuffle()), ratios)
                      for value in sorted(set(stratum.to_list()), key=str)]
        return [pl.concat([p[i] for p in partitions]) for i in range(len(ratios))]

    @staticmethod
    def _split(groups: pl.DataFrame, ratios: list[float]) -> list[pl.DataFrame]:
        """Cut groups into consecutive partitions of the relative sizes ``ratios``."""
        from_idx = 0
        partitions = []
        for ps in partition_sizes(len(groups), ratios):
            to_idx = min(from_idx + ps, len(groups))
            partitions.append(groups[from_idx:to_idx])
            from_idx = to_idx
        return partitions

    def input_stage(self) -> StageRecord:
        """
        The record of the input: its description - with the checksums of its files - as it was loaded.

        :return: The record; ``determined_by`` holds per part of the description its digest
        """
        description = {key: value for key, value in self.input_data.describe().items()
                       if key not in self.INPUT_VOLATILE_KEYS}

        return StageRecord.create("input",
                                  determined_by={key: Digest.of_data(value) for key, value in description.items()},
                                  digest={},
                                  reusable=False)

    def features_determined_by(self, input_key: str) -> tuple[dict[str, Any], bool]:
        """
        What determines the features: the input, each step of the pipeline with the source of its class, the
        columns the task reads, the filter of the groups, and the versions of damast and polars.

        Not the partitions - the features are those of one run, see :meth:`compute_features`.

        :param input_key: The key of the input's record
        :return: The parts, each a plain value or digest - and whether they capture all that determines the
            features: not if a step's source is not available, or damast has uncommitted changes, which may lie
            outside the steps
        """
        task = self.learning_task
        fingerprint = task.pipeline.fingerprint()

        determined_by = {
            "input": input_key,
            "pipeline": Digest.of_data({"name": fingerprint["name"], "edges": fingerprint["edges"]}),
        }
        for index, step in enumerate(fingerprint["steps"]):
            determined_by[f"step.{index:02d}.{step['name']}"] = Digest.of_data(step)

        determined_by.update({
            # as a set: runs whose inputs differ, but not the columns kept, share their features
            "columns": sorted(task.columns),
            "group_column": task.group_column,
            "sequence_length": None if isinstance(task, _WINDOW_TASKS) else task.sequence_length,
            "damast": {key: value for key, value in (self.environment or {}).get("damast", {}).items()
                       if key != "dirty"},
            "polars": pl.__version__,
        })

        dirty = bool((self.environment or {}).get("damast", {}).get("dirty"))
        complete = all(step["source"] is not None for step in fingerprint["steps"])
        return determined_by, complete and not dirty

    def features_stage(self,
                       adf: AnnotatedDataFrame,
                       run_dir: Path,
                       input_key: str) -> AnnotatedDataFrame:
        """
        The features of a run - from the stage store if an earlier run computed them from what determines them
        now (:meth:`features_determined_by`), otherwise computed (:meth:`compute_features`) and stored.

        Recorded in :attr:`protocol`, with the digest of the features' content.

        :param adf: The input dataframe
        :param run_dir: Directory of the run
        :param input_key: The key of the input's record
        :return: The task's columns of the features, read from the run's :attr:`FEATURES_FILENAME`
        """
        start = time.monotonic()
        determined_by, reusable = self.features_determined_by(input_key)
        key = Digest.of_data(determined_by)

        store = None
        if self.stage_store and reusable:
            store = StageStore(self.output_directory / self.STAGES_DIRNAME)
        elif self.stage_store:
            logger.info(f"{self.__class__.__name__}: the features are not stored - damast has uncommitted changes"
                      f" or a step's source is not available")

        if store is not None:
            stored = store.lookup("features", key, digest_of=self.features_digest)
            if stored is not None:
                entry = store.entry("features", key)
                features = self.reuse_features(entry, run_dir)
                self.protocol.record(stored.model_copy(update={"reused": True,
                                                               "seconds": time.monotonic() - start}))
                logger.info(f"{self.__class__.__name__}: features reused from {entry}")
                return features

        features = self.compute_features(adf, run_dir=run_dir)
        record = self.protocol.record(StageRecord.create("features",
                                                         determined_by=determined_by,
                                                         digest=Digest.of_frame(features.lazyframe),
                                                         reusable=reusable,
                                                         seconds=time.monotonic() - start))
        if store is not None:
            # the pipeline's files are written again by the next run, in place
            store.store(record,
                        files=[run_dir / self.FEATURES_FILENAME],
                        copies=[file for file in self.pipeline_files() if file.is_file()])

        return features

    @classmethod
    def features_digest(cls, directory: Path) -> dict[str, Any]:
        """The digest of the features in a directory - of their content, see :meth:`Digest.of_frame`."""
        return Digest.of_frame(pl.scan_parquet(directory / cls.FEATURES_FILENAME))

    def pipeline_files(self) -> list[Path]:
        """The files a run of the pipeline leaves besides its result: its state and its statistics."""
        pipeline = self.learning_task.pipeline
        return [
            self.output_directory / f"{pipeline.name}{VAEX_STATE_SUFFIX}",
            Path(pipeline.base_dir) / f"{pipeline.name}{DAMAST_STATS_SUFFIX}",
        ]

    def reuse_features(self, entry: Path, run_dir: Path) -> AnnotatedDataFrame:
        """
        Take the features of a run from a stage store's entry - as :meth:`compute_features` leaves them: in the
        run's directory, with the pipeline, its state and its statistics.

        :param entry: The entry's directory
        :param run_dir: Directory of the run
        :return: The task's columns of the features, read from the run's :attr:`FEATURES_FILENAME`
        """
        pipeline = self.learning_task.pipeline
        pipeline.save(dir=self.output_directory)
        self.partitioned = None

        filename = run_dir / self.FEATURES_FILENAME
        StageStore.link(entry / self.FEATURES_FILENAME, filename)

        for file in self.pipeline_files():
            stored = entry / file.name
            if stored.is_file():
                file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(stored, file)

        stats_file = self.pipeline_files()[1]
        if stats_file.is_file():
            pipeline.load_stats(stats_file)

        return AnnotatedDataFrame.from_file(filename)

    def split_stage(self, groups_file: Path, strata: bool) -> StageRecord:
        """
        The record of the split of the groups - determined by the features' content, the seed and the ratios.

        :param groups_file: The split, as the run wrote it
        :param strata: Whether the groups were split per stratum
        :return: The record
        """
        features = self.protocol.get("features")
        return StageRecord.create("split",
                                  determined_by={
                                      "features": Digest.of_data(features.digest if features else None),
                                      "seed": self.seed,
                                      "ratios": list(self._split_data_ratios),
                                      "strata": strata,
                                  },
                                  digest=Digest.of_frame(pl.scan_parquet(groups_file)),
                                  reusable=False)

    @classmethod
    def verify(cls,
               report_file: str | Path,
               output_directory: str | Path | None = None) -> list[StageComparison]:
        """
        Rerun an experiment from its report, reusing nothing, and compare each stage with the report's protocol.

        :param report_file: The report of the run, see :meth:`run`
        :param output_directory: Where the rerun goes - by default where the run went, in a new run directory
        :return: Per stage of the report's protocol its comparison, see :meth:`damast.ml.protocol.Protocol.compare`
        :raise ValueError: If the report has no protocol
        """
        experiment = cls.from_file(report_file)
        recorded = experiment.protocol
        if not len(recorded):
            raise ValueError(f"{cls.__name__}.verify: the report {report_file} has no protocol")

        experiment.stage_store = False
        if output_directory is not None:
            experiment.output_directory = Path(output_directory)

        experiment.run()
        return recorded.compare(experiment.protocol)

    def compute_features(self,
                         adf: AnnotatedDataFrame,
                         run_dir: Path) -> AnnotatedDataFrame:
        """
        Compute features for an experiment by running the designated pipeline on input dataframe.

        With :attr:`partitions`, the pipeline runs on the input split by the task's group into parts of
        about the same rows (:class:`damast.core.partitions.GroupPartitions`), one after another - the
        pipeline's steps must stay within a group, see
        :meth:`damast.core.dataprocessing.DataProcessingPipeline.check_partitionable`. Its statistics are
        merged, and the result's metadata is computed over all parts - so the result is that of one run. The
        parts are recorded in :attr:`partitioned`.

        .. note::
            Stores the pipeline and its state in the output directory, the features the task reads in the
            run's directory - see :meth:`materialize`.

        :param adf: The input dataframe
        :param run_dir: Directory of the run
        :return: The task's columns of the result, read from the run's :attr:`FEATURES_FILENAME`
        :raise ValueError: If the pipeline cannot run in parts
        """
        pipeline = self.learning_task.pipeline
        filename = run_dir / self.FEATURES_FILENAME

        pipeline.save(dir=self.output_directory)
        self.partitioned = None
        if self.partitions == 1:
            transformed = pipeline.transform(adf)
            # the plan, before it is computed: the state of a frame in memory would be a copy of all its data
            pipeline.save_state(df=transformed, dir=self.output_directory)
            return self.materialize(transformed, columns=self.learning_task.columns, filename=filename)

        group = self.learning_task.group_column
        pipeline.check_partitionable(group)

        partitions = GroupPartitions.balanced(adf.lazyframe, column=group, count=self.partitions)
        self.partitioned = partitions.describe()
        logger.info(f"Features in {len(partitions)} parts by '{group}': {self.partitioned['parts']}")

        runs = []

        def results() -> Iterable[AnnotatedDataFrame]:
            for index in range(len(partitions)):
                part = AnnotatedDataFrame(adf.lazyframe.filter(partitions.expr(index)),
                                          metadata=copy.deepcopy(adf.metadata))
                transformed = pipeline.transform(part)
                if index == 0:
                    pipeline.save_state(df=transformed, dir=self.output_directory)

                yield transformed
                # written, so the run's statistics are complete
                runs.append(copy.deepcopy(pipeline.processing_stats))

        features = self.materialize_parts(results(), columns=self.learning_task.columns, filename=filename)

        pipeline.merge_processing_stats(runs)
        pipeline.save_stats()
        return features

    @classmethod
    def materialize(cls, adf: AnnotatedDataFrame, columns: list[str], filename: Path) -> AnnotatedDataFrame:
        """
        A pipeline's result written once, with only the given columns - in the same streaming pass as the
        run's checks and statistics - and read from the file from then on.

        Training and evaluation read the frame many times - its timestamps, then the rows of each batch's
        windows. Left a pipeline result, each read would execute the whole pipeline again, from the input
        files; held in memory, a large dataset would not fit. The file is sorted as the pipeline left it,
        e.g. by group and time, so that a read of a batch's groups skips the other row groups.

        :param adf: The result of :meth:`damast.core.dataprocessing.DataProcessingPipeline.transform`
        :param columns: The columns to keep
        :param filename: The Parquet file to write - with the metadata of the columns, as the run updated it
        :return: The columns, scanned from the file
        :raise ValueError: If a column is not in the result
        """
        filename = Path(filename)
        unfinished = filename.with_name(f".{filename.name}.{os.getpid()}.unfinished")
        try:
            metadata = cls._sink(adf, columns=columns, filename=unfinished)
            AnnotatedDataFrame(pl.scan_parquet(unfinished), metadata=metadata).export(filename)
        finally:
            unfinished.unlink(missing_ok=True)

        return AnnotatedDataFrame(pl.scan_parquet(filename), metadata=metadata)

    @classmethod
    def _sink(cls, adf: AnnotatedDataFrame, columns: list[str], filename: Path) -> MetaData:
        """
        Write the columns of a pipeline's result, without metadata - in the pass of the run's checks and
        statistics.

        :return: The metadata of the columns, as the run updated it
        :raise ValueError: If a column is not in the result
        """
        missing = [c for c in columns if c not in adf.column_names]
        if missing:
            raise ValueError(f"{cls.__name__}.materialize: the pipeline's result has no {missing}"
                             f" - it has {adf.column_names}")

        filename.parent.mkdir(parents=True, exist_ok=True)
        selected = adf.lazyframe.select(columns)
        if adf.pending is not None and not adf.pending.done:
            adf.pending.run(selected.sink_parquet(filename, compression="zstd", compression_level=1, lazy=True))
        else:
            selected.sink_parquet(filename, compression="zstd", compression_level=1)

        # the run's checks update the metadata - so it is taken once they ran
        return MetaData(columns=[spec for spec in adf.metadata.columns if spec.name in columns],
                        annotations=list(adf.metadata.annotations.values()))

    @classmethod
    def materialize_parts(cls,
                          results: Iterable[AnnotatedDataFrame],
                          columns: list[str],
                          filename: Path) -> AnnotatedDataFrame:
        """
        The results of a pipeline on parts of the data written as one file, as :meth:`materialize` writes the
        result of one run - with the metadata computed over all parts.

        Each result is written as soon as it is taken - in the pass of its run's checks and statistics - so
        only one part is computed at a time.

        :param results: The pipeline's results, in the order of the file
        :param columns: The columns to keep
        :param filename: The Parquet file to write
        :return: The columns, scanned from the file
        :raise ValueError: If a column is not in a result, or there is no result
        """
        filename = Path(filename)
        parts_dir = filename.with_name(f".{filename.name}.{os.getpid()}.parts")
        try:
            metadata = None
            for index, adf in enumerate(results):
                metadata = cls._sink(adf, columns=columns, filename=parts_dir / f"part-{index:05d}.parquet")

            if metadata is None:
                raise ValueError(f"{cls.__name__}.materialize_parts: there is no result to write")

            # the parts' statistics are each of one part - these are of all of them, as one run computes them
            combined = AnnotatedDataFrame(pl.scan_parquet(parts_dir / "part-*.parquet"), metadata=metadata,
                                          validation_mode=ValidationMode.UPDATE_METADATA)
            combined.export(filename)
        finally:
            shutil.rmtree(parts_dir, ignore_errors=True)

        return AnnotatedDataFrame(pl.scan_parquet(filename), metadata=combined.metadata)

    def create_generator(self,
                         adf: AnnotatedDataFrame,
                         group: str,
                         group_ids: list[Any],
                         infinite: bool = True,
                         windows: pl.DataFrame | None = None) -> Sequence:
        """
        Create a generator applicable for :py:mod:`keras` from the input data.

        ..note::
            This function is called whenever you want to train your models, i.e
            :func:`Experiment.train`

        :param adf: The input dataframe
        :param group: Group to extract sequences from
        :param group_ids: Groups used in the generator
        :param infinite: If True, draw random sequences endlessly, as for training
        :param windows: For a window task, one pass over exactly these windows (see
            :func:`evaluation_windows`)
        :returns: The generator of the features and targets of the groups
        """
        task = self.learning_task
        if isinstance(task, ClassificationTask):
            gwa = GroupWindowAccessor(df=adf, group_column=group, timestamp_column=task.timestamp_column)
            return gwa.to_keras_generator(features=task.features,
                                          label=task.label_column,
                                          classes=task.classes,
                                          groups=group_ids,
                                          window=task.window,
                                          sequence_length=task.sequence_length,
                                          max_gap=task.max_gap,
                                          step_columns=task.step_features,
                                          balance_by_label=task.balance_classes and infinite and windows is None,
                                          batch_size=self._batch_size,
                                          infinite=infinite,
                                          windows=windows)
        elif isinstance(task, TemporalForecastTask):
            gwa = GroupWindowAccessor(df=adf,
                                      group_column=group,
                                      timestamp_column=task.timestamp_column)
            return gwa.to_keras_generator(features=task.features,
                                          target=task.targets,
                                          groups=group_ids,
                                          window=task.window,
                                          sequence_length=task.sequence_length,
                                          forecast_horizon=task.forecast_horizon,
                                          forecast_length=task.forecast_length,
                                          max_gap=task.max_gap,
                                          step_columns=task.step_features,
                                          target_reference=task.target_reference,
                                          segment_breaks=task.segment_breaks,
                                          batch_size=self._batch_size,
                                          infinite=infinite,
                                          windows=windows)
        elif isinstance(self.learning_task, ForecastTask):
            sta = GroupSequenceAccessor(df=adf,
                                        group_column=group)
            return sta.to_keras_generator(features=self.learning_task.features,
                                          target=self.learning_task.targets,
                                          sequence_length=self.learning_task.sequence_length,
                                          sequence_forecast=self.learning_task.forecast_length,
                                          groups=group_ids,
                                          batch_size=self._batch_size,
                                          infinite=infinite)
        else:
            raise NotImplementedError(
                f"{self.__class__.__name__}.create_generator: Sorry, but there is currently no support "
                f"implemented for {self.learning_task.__class__.__name__}")

    def validation_data(self,
                        adf: AnnotatedDataFrame,
                        group: str,
                        group_ids: list[Any]) -> Sequence | tuple[np.ndarray, np.ndarray]:
        """
        The data each epoch of a training is validated on: for a window task the same windows in every epoch and
        for every model - drawn once by the experiment's seed, without the task's segment breaks - so that a
        change of the validation loss is one of the model, not of the windows drawn. Otherwise drawn batches.

        :param adf: The dataframe with the features
        :param group: Column identifying a group
        :param group_ids: The validation groups
        :return: The windows' inputs and targets - as many as ``validation_steps`` batches, all if None - or a
            generator of batches
        """
        if not isinstance(self.learning_task, _WINDOW_TASKS):
            return self.create_generator(adf, group, group_ids)

        steps = self.learning_task.training_parameters.validation_steps
        windows = self.evaluation_windows(adf, group, group_ids,
                                          max_windows=None if steps is None else steps * self._batch_size,
                                          seed=self.seed,
                                          segment_breaks=True)
        batches = list(self.create_generator(adf, group=group, group_ids=group_ids, infinite=False, windows=windows))
        logger.info(f"{self.__class__.__name__}.validation_data: {windows.height} windows of"
                    f" {windows[group].n_unique()} groups")
        return np.concatenate([X for X, _ in batches]), np.concatenate([y for _, y in batches])

    def evaluation_windows(self,
                           adf: AnnotatedDataFrame,
                           group: str,
                           group_ids: list[Any] | None,
                           max_windows: int | None = None,
                           seed: int | None = None,
                           segment_breaks: bool = False) -> pl.DataFrame:
        """
        The fixed, non-overlapping windows an evaluation of a window task passes over.

        :param adf: The dataframe with the features
        :param group: Column identifying a group
        :param group_ids: The groups to evaluate on, all if None
        :param max_windows: If given, at most this many windows, drawn at random
        :param seed: If given, the seed of that draw alone - the same windows whatever was drawn before
        :param segment_breaks: Whether the windows leave out the task's segment breaks, as the training does -
            otherwise all windows of the data
        :return: The windows, see :func:`damast.data_handling.accessors.GroupWindowAccessor.tile_windows`
        """
        task = self.learning_task
        if not isinstance(task, _WINDOW_TASKS):
            raise NotImplementedError(f"{self.__class__.__name__}.evaluation_windows: only for a window task,"
                                      f" not for {task.__class__.__name__}")

        gwa = GroupWindowAccessor(df=adf, group_column=group, timestamp_column=task.timestamp_column)
        horizon = None
        if isinstance(task, ClassificationTask):
            # only the groups that have a label among the classes can be evaluated
            labelled = gwa.group_labels(label=task.label_column, classes=task.classes,
                                        groups=None if group_ids is None else gwa._group_values(group_ids))
            group_ids = list(labelled)
        else:
            horizon = task.forecast_horizon
        return gwa.tile_windows(groups=group_ids, window=task.window, forecast_horizon=horizon,
                                max_gap=task.max_gap, max_windows=max_windows, seed=seed,
                                segment_breaks=getattr(task, "segment_breaks", None) if segment_breaks else None,
                                max_windows_per_group=self.max_windows_per_group)

    def instantiate_model(self,
                          model_instance_description: ModelInstanceDescription,
                          output_dir: Path,
                          suffix: str = "") -> BaseModel:
        """
        Create a model of the learning task, named as :func:`train` names it - so that a model created for
        the output directory of a training finds its checkpoints.

        :param model_instance_description: The model and its parameters
        :param output_dir: The directory of the model's own directory
        :param suffix: Suffix of the model's name
        :return: The model, not yet compiled
        """
        if not isinstance(self.learning_task, ForecastTask | ClassificationTask):
            raise NotImplementedError(
                f"{self.__class__.__name__}.instantiate_model: Sorry, but there is currently no support "
                f"implemented for {self.learning_task.__class__.__name__}")

        return model_instance_description.model(
            name=f"{model_instance_description.model.__name__}{suffix}",
            output_dir=output_dir,
            features=self.learning_task.features,
            targets=self.learning_task.targets,
            timeline_length=self.learning_task.sequence_length,
            **model_instance_description.parameters
        )

    def train(self,
              model_instance_description: ModelInstanceDescription,
              train_generator: Sequence,
              validate_generator: Sequence | tuple[np.ndarray, np.ndarray],
              output_dir: Path,
              suffix: str = "",
              parameters: TrainingParameters | None = None) -> BaseModel:
        """
        Train a set of machine-learning models on given input data.
        :param suffix: allow to add a training specific suffix to the output folder (otherwise) only the model class name will be used, so only the last training would be kept
        :param model_instance_description: The model instance description for the model that should be trained
        :param train_generator: Generator providing data from training set
        :param validate_generator: Generator providing data from validation set - or its inputs and targets,
            as :meth:`validation_data` gives them, validated on in full every epoch
        :param output_dir: Directory where the model training log, etc. should go
        :param parameters: The parameters of the training, the defaults of :class:`TrainingParameters` if None

        :return: model instance
        """
        # NOTE: This should probably be an individual step, as we could re-use an existing model to continue training
        model = self.instantiate_model(model_instance_description, output_dir=output_dir, suffix=suffix)

        parameters = parameters or TrainingParameters()
        loss_function = self._loss(model, parameters.loss_function)
        metrics = parameters.metrics
        if metrics is None:
            # a forecast of a distribution has more outputs than targets, which point metrics cannot compare -
            # its evaluation on fixed windows gives the metrics of the distribution
            metrics = [] if isinstance(loss_function, losses.GaussianNLL) else self.learning_task.default_metrics

        config = {"learning_rate": parameters.learning_rate}
        if parameters.clipnorm is not None:
            config["clipnorm"] = parameters.clipnorm

        model.build(loss_function=loss_function,
                    metrics=metrics,
                    optimizer=keras.optimizers.get({"class_name": parameters.optimizer, "config": config}))

        # fixed validation windows are validated on in full, in batches of the training's size
        fixed = isinstance(validate_generator, tuple)
        validation = {"validation_batch_size": self._batch_size} if fixed else {}

        # Train model
        model.train(training_data=train_generator,
                    validation_data=validate_generator,
                    epochs=parameters.epochs,
                    steps_per_epoch=parameters.steps_per_epoch,
                    validation_steps=None if fixed else parameters.validation_steps,
                    **validation,
                    patience=parameters.patience,
                    min_delta=parameters.min_delta,
                    reduce_lr_patience=parameters.reduce_lr_patience,
                    reduce_lr_factor=parameters.reduce_lr_factor)
        model.save()
        return model

    def evaluate(self,
                 test_generator: Sequence,
                 steps: int = 1) -> dict[str, dict[str, Any]]:

        return Experiment.evaluate_models(models=self._trained_models,
                                          test_generator=test_generator,
                                          steps=steps)

    @classmethod
    def evaluate_models(cls,
                        models: list[BaseModel],
                        test_generator: Sequence,
                        steps: int = 1) -> dict[str, dict[str, Any]]:
        """
        Evaluate a list of trained models.

        :param models: List of trained models
        :param test_generator:  The generator providing access to the test data
        :param steps: number of steps that should be used to test the models

        :return: a dictionary mapping the model name to the results, e.g.
                { "Baseline": { "mse": 0.1, "loss": 0.2 } }
        """
        assert models is not None and len(models) > 0

        evaluations_results = {}
        for model in models:
            evaluation_result = model.evaluate(label=model.name,
                                               evaluation_data=test_generator,
                                               steps=steps)
            evaluations_results[model.name] = evaluation_result
        return evaluations_results

    def evaluate_on_windows(self,
                            models: list[BaseModel],
                            adf: AnnotatedDataFrame,
                            group: str,
                            windows: pl.DataFrame,
                            output_dir: Path,
                            dataset_label: str) -> dict[str, dict[str, Any]]:
        """
        Evaluate models in one pass over fixed windows, with the metrics of the learning task.

        Unlike :func:`evaluate_models`, every window counts once and the result is the same in every run.
        The predictions are kept per model, next to the window they were made for, as
        ``<output_dir>/<model>/predictions-<dataset_label>.parquet`` - with the true and predicted values,
        and the last input step of each feature (``last_<feature>``).

        A forecast model trained with :class:`damast.ml.losses.GaussianNLL` - its own loss or the
        experiment's - forecasts a normal distribution: its metrics are those of the means, plus
        ``metrics["probabilistic"]`` (:meth:`damast.ml.evaluation.GaussianMetrics.compute`), and its
        predictions have the standard deviations as ``predicted_std_<target>_<step>``. With a
        :attr:`reference_model` each forecast model also gets its ``skill`` relative to it. With
        :attr:`evaluation_groups`, each model's ``groups`` hold the same per group - its windows, metrics and
        skill - for the windows whose last input step is in the group. With the task's ``segment_breaks``, the
        predictions mark the windows that contain one (``spans_break``), and each model's ``without_breaks``
        holds its windows, metrics and skill on the others - the windows a training draws from. With
        :attr:`course_features`, the predictions hold the turn of each window (``turn_deg``, see
        :meth:`turn_degrees`), and each model's ``turns`` the same per stratum of :attr:`TURN_STRATA` with windows.
        The task's ``carried_columns`` are in the predictions as their value at the end of each window's input
        (``last_<column>``). With :attr:`importance_groups`, each forecast model with trainable weights has the
        permutation importance of each group as ``importance``, see :meth:`permutation_importance`.

        :param models: The trained models
        :param adf: The dataframe with the features
        :param group: Column identifying a group
        :param windows: The windows, see :func:`evaluation_windows`
        :param output_dir: Directory of the predictions
        :param dataset_label: Name of the evaluated data, e.g. ``"test"``
        :return: Per model the number of windows and the metrics, see :mod:`damast.ml.evaluation`
        """
        group_ids = windows[group].unique().to_list()
        is_forecast = not isinstance(self.learning_task, ClassificationTask)
        spans_break = self._spans_break(adf, group, windows)
        carried = self._carried(adf, group, windows)
        results = {}
        evaluated = {}
        for model in models:
            batches = self.create_generator(adf, group=group, group_ids=group_ids, infinite=False, windows=windows)
            y_true, y_pred, last_inputs = model.predict_batches(batches)

            log_variance = None
            loss = self._loss(model, self.learning_task.training_parameters.loss_function)
            if is_forecast and isinstance(loss, losses.GaussianNLL):
                # the distribution the model was trained for, as its loss bounds it
                targets = y_true.shape[2]
                y_pred, log_variance = loss.split(y_pred.reshape(*y_true.shape[:2], 2 * targets), targets)
            else:
                y_pred = y_pred.reshape(y_true.shape)

            directory = Path(output_dir) / model.name
            directory.mkdir(parents=True, exist_ok=True)

            std = None if log_variance is None else np.exp(log_variance / 2)
            predictions = self._predictions_frame(windows, y_true, y_pred, last_inputs, std)
            if spans_break is not None:
                predictions = predictions.with_columns(spans_break)
            if carried is not None:
                predictions = predictions.with_columns(carried)
            turns = self.turn_degrees(y_true, last_inputs)
            if turns is not None:
                predictions = predictions.with_columns(pl.Series("turn_deg", turns))
            predictions.write_parquet(directory / f"predictions-{dataset_label}.parquet")

            results[model.name] = self._window_results(y_true, y_pred, log_variance)
            evaluated[model.name] = (y_true, y_pred, log_variance, last_inputs)

        self._add_skill(results, is_forecast)

        if spans_break is not None:
            for name, result in self._subset_results(evaluated, ~spans_break.to_numpy(), is_forecast).items():
                results[name]["without_breaks"] = result

        if self.course_features is not None and evaluated:
            y_true, _, _, last_inputs = next(iter(evaluated.values()))
            turns = self.turn_degrees(y_true, last_inputs)
            for stratum, (low, high) in self.TURN_STRATA.items():
                in_stratum = (turns >= low) & (turns < high)
                if not in_stratum.any():
                    continue

                for name, result in self._subset_results(evaluated, in_stratum, is_forecast).items():
                    results[name].setdefault("turns", {})[stratum] = result

        if self.evaluation_groups:
            for name, groups in self.group_results(evaluated, is_forecast).items():
                results[name]["groups"] = groups

        if self.importance_groups and is_forecast:
            # a model without trainable weights learned nothing to rely on, e.g. a fixed dead reckoning
            for model in [m for m in models if m.model.trainable_weights]:
                y_true, _, _, last_inputs = evaluated[model.name]
                results[model.name]["importance"] = self.permutation_importance(model, adf, group, windows,
                                                                                y_true, last_inputs)

        return results

    def permutation_importance(self,
                               model: BaseModel,
                               adf: AnnotatedDataFrame,
                               group: str,
                               windows: pl.DataFrame,
                               y_true: np.ndarray,
                               last_inputs: np.ndarray) -> dict[str, dict[str, Any]]:
        """
        How much a trained model relies on each of :attr:`importance_groups`: the group's inputs of every window are
        replaced by those of another window - the whole sequence, a random permutation of the windows - and the
        relative increase of the error (``ade``) is the importance, 0 for an input the model does not use.

        Each batch is predicted as it is and permuted, so that both errors are of the same inputs but the group's.
        It is reliance, not improvement: a group the model uses may forecast no better than a model without it, and
        groups that carry the same information share their importance.

        :param model: The trained model
        :param adf: The dataframe with the features
        :param group: Column identifying a group
        :param windows: The windows, see :func:`evaluation_windows`
        :param y_true: The windows' true values, for their strata of :attr:`TURN_STRATA`
        :param last_inputs: The last input step of each window, for the same
        :return: Per group the mean ``increase`` of the error over :attr:`importance_repeats` permutations, its
            ``std``, and with :attr:`course_features` the mean increase per stratum of :attr:`TURN_STRATA` (``turns``)
        """
        features = self.learning_task.features
        turns = self.turn_degrees(y_true, last_inputs)
        strata = {} if turns is None else {stratum: (turns >= low) & (turns < high)
                                          for stratum, (low, high) in self.TURN_STRATA.items()}
        strata = {stratum: mask for stratum, mask in strata.items() if mask.any()}

        model.load_best_weights()
        importance = {}
        for name, group_features in (self.importance_groups or {}).items():
            columns = [features.index(f) for f in group_features]
            increases = {"all": [], **{stratum: [] for stratum in strata}}
            for repeat in range(self.importance_repeats):
                rng = np.random.default_rng([self.seed or 0, repeat])
                donors = windows[rng.permutation(windows.height)]
                batches = zip(self.create_generator(adf, group=group, group_ids=windows[group].unique().to_list(),
                                                    infinite=False, windows=windows),
                              self.create_generator(adf, group=group, group_ids=donors[group].unique().to_list(),
                                                    infinite=False, windows=donors))
                errors, permuted_errors = self._permuted_errors(model, batches, columns)

                increases["all"].append(permuted_errors.mean() / errors.mean() - 1)
                for stratum, mask in strata.items():
                    increases[stratum].append(permuted_errors[mask].mean() / errors[mask].mean() - 1)

            importance[name] = {"increase": float(np.mean(increases["all"])),
                                "std": float(np.std(increases["all"]))}
            if strata:
                importance[name]["turns"] = {stratum: float(np.mean(increases[stratum])) for stratum in strata}
            logger.info(f"{self.__class__.__name__}.permutation_importance: {model.name} '{name}'"
                        f" {importance[name]['increase']:+.3f}")
        return importance

    def _permuted_errors(self,
                         model: BaseModel,
                         batches: Iterable[tuple[tuple, tuple]],
                         columns: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """
        The error (``ade``) of each window as it is, and with its inputs ``columns`` those of its donor - the
        windows of the second batch of each pair.
        """
        loss = self._loss(model, self.learning_task.training_parameters.loss_function)

        def window_errors(X: np.ndarray, y: np.ndarray) -> np.ndarray:
            y_pred = keras.ops.convert_to_numpy(model.model.predict_on_batch(X))
            if isinstance(loss, losses.GaussianNLL):
                y_pred, _ = loss.split(y_pred.reshape(*y.shape[:2], 2 * y.shape[2]), y.shape[2])
            return np.sqrt(((y_pred.reshape(y.shape) - y) ** 2).sum(axis=2)).mean(axis=1)

        errors, permuted_errors = [], []
        for (X, y), (donor, _) in batches:
            X, y = np.asarray(X), np.asarray(y)
            permuted = X.copy()
            permuted[:, :, columns] = np.asarray(donor)[:, :, columns]
            errors.append(window_errors(X, y))
            permuted_errors.append(window_errors(permuted, y))
        return np.concatenate(errors), np.concatenate(permuted_errors)

    def _carried(self, adf: AnnotatedDataFrame, group: str, windows: pl.DataFrame) -> list[pl.Series] | None:
        """The task's carried columns at the end of each window's input, as ``last_<column>`` - None without."""
        task = self.learning_task
        # an input is in the predictions already, as the model saw it
        carried = [c for c in getattr(task, "carried_columns", None) or [] if c not in task.features]
        if not carried:
            return None

        gwa = GroupWindowAccessor(df=adf, group_column=group, timestamp_column=task.timestamp_column)
        values = gwa.at_input_end(windows, carried, window=task.window)
        return [values[column].alias(f"last_{column}") for column in carried]

    def turn_degrees(self, y_true: np.ndarray, last_inputs: np.ndarray) -> np.ndarray | None:
        """
        The turn of each window's forecast: the angle between the course of its last input step and the true
        displacement at its last forecast step, in degrees from 0 to 180 - 0 for no displacement. Computed from
        the truth, it says how hard a window is to forecast, not anything a model may use.

        :param y_true: The true east and north displacements, per window and step
        :param last_inputs: The last input step of each window's features
        :return: The turn per window - None without :attr:`course_features`
        """
        if self.course_features is None:
            return None

        features = self.learning_task.features
        sin, cos = (last_inputs[:, features.index(f)] for f in self.course_features)
        east, north = y_true[:, -1, 0], y_true[:, -1, 1]
        turn = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(east, north) - np.arctan2(sin, cos))))))
        return np.where(np.hypot(east, north) > 0, turn, 0.0)

    def _subset_results(self,
                        evaluated: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]],
                        keep: np.ndarray,
                        is_forecast: bool) -> dict[str, dict[str, Any]]:
        """Per model its windows, metrics and skill on the windows ``keep`` selects."""
        results = {name: self._window_results(y_true[keep], y_pred[keep],
                                              None if log_variance is None else log_variance[keep])
                   for name, (y_true, y_pred, log_variance, _) in evaluated.items()}
        self._add_skill(results, is_forecast)
        return results

    def _spans_break(self, adf: AnnotatedDataFrame, group: str, windows: pl.DataFrame) -> pl.Series | None:
        """Per window whether it contains one of the task's segment breaks - None without them."""
        task = self.learning_task
        breaks = getattr(task, "segment_breaks", None)
        if breaks is None:
            return None

        gwa = GroupWindowAccessor(df=adf, group_column=group, timestamp_column=task.timestamp_column)
        spans = gwa.spans_break(windows, breaks, window=task.window, forecast_horizon=task.forecast_horizon)
        logger.info(f"{self.__class__.__name__}.evaluate_on_windows: {int(spans.sum())} of {len(spans)} windows"
                    f" contain a segment break ({breaks})")
        return spans

    def _add_skill(self, results: dict[str, dict[str, Any]], is_forecast: bool) -> None:
        """Add each forecast model's skill relative to :attr:`reference_model` to its results, if there is one."""
        if self.reference_model is None or not is_forecast:
            return

        reference = self.model_name(self.reference_model)
        for name, skill in ForecastMetrics.skill_scores(results, reference=reference).items():
            results[name]["skill"] = skill

    def model_name(self, model_class: str) -> str:
        """The name of a trained model of a class, as the experiment's training gives it."""
        return f"{model_class}{self.model_suffix}"

    @property
    def model_suffix(self) -> str:
        """The suffix of the names of the experiment's trained models: its learning task's label."""
        return f"-{self.learning_task.label}"

    def _window_results(self,
                        y_true: np.ndarray,
                        y_pred: np.ndarray,
                        log_variance: np.ndarray | None) -> dict[str, Any]:
        """The number of windows and their metrics - with a forecast distribution also ``probabilistic``."""
        metrics = self._metrics(y_true, y_pred)
        if log_variance is not None:
            metrics["probabilistic"] = GaussianMetrics.compute(y_true, y_pred, log_variance,
                                                               targets=self.learning_task.targets)

        return {"windows": len(y_true), "metrics": metrics}

    def group_results(self,
                      evaluated: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]],
                      is_forecast: bool) -> dict[str, dict[str, dict[str, Any]]]:
        """
        The results of each model per evaluation group: the windows whose last input step has the group's
        feature set (above 0.5), their metrics and skill.

        :param evaluated: Per model its true and predicted values, the log-variances of a forecast distribution
            (else None) and the last input step of each window
        :param is_forecast: Whether the task is a forecast, which has a skill
        :return: Per model, per group with windows its results - a group without a window is left out
        """
        features = self.learning_task.features
        grouped: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in evaluated}
        for feature in self.evaluation_groups or []:
            in_group = {}
            for name, (y_true, y_pred, log_variance, last_inputs) in evaluated.items():
                mask = last_inputs[:, features.index(feature)] > 0.5
                if mask.any():
                    in_group[name] = self._window_results(y_true[mask],
                                                          y_pred[mask],
                                                          None if log_variance is None else log_variance[mask])

            if not in_group:
                continue

            self._add_skill(in_group, is_forecast)
            for name, result in in_group.items():
                grouped[name][feature] = result

        return grouped

    def _loss(self, model: BaseModel, loss_function: str | None = None) -> str | keras.losses.Loss:
        """
        The loss a model trains with: its own, else the given one, else the learning task's default.

        :param model: The model
        :param loss_function: Name of the experiment's loss, None for the learning task's default
        :return: The name of a keras loss, or an instance of a loss registered with keras (e.g.
            ``"damast>GaussianNLL"``), which keras does not find by its name otherwise
        """
        loss_function = model.loss_function or loss_function or self.learning_task.default_loss

        registered_loss = keras.saving.get_registered_object(loss_function)
        return registered_loss() if registered_loss is not None else loss_function

    def _metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
        """The metrics of the learning task, see :mod:`damast.ml.evaluation`."""
        if isinstance(self.learning_task, ClassificationTask):
            return ClassificationMetrics.compute(y_true.argmax(axis=1), y_pred.argmax(axis=1),
                                                 classes=self.learning_task.classes)

        step_duration = None
        if isinstance(self.learning_task, TemporalForecastTask):
            # in seconds for a duration string, otherwise in the unit of the timestamp column
            horizon = Duration.in_seconds(self.learning_task.forecast_horizon)
            step_duration = horizon / self.learning_task.forecast_length

        return ForecastMetrics.compute(y_true, y_pred, targets=self.learning_task.targets,
                                       step_duration=step_duration)

    def _predictions_frame(self, windows: pl.DataFrame, y_true: np.ndarray, y_pred: np.ndarray,
                           last_inputs: np.ndarray, std: np.ndarray | None = None) -> pl.DataFrame:
        """
        The windows with their true and predicted values (and standard deviations), and their last input step.
        """
        task = self.learning_task
        if isinstance(task, ClassificationTask):
            values = [pl.Series("true_class", [task.classes[i] for i in y_true.argmax(axis=1)]),
                      pl.Series("predicted_class", [task.classes[i] for i in y_pred.argmax(axis=1)]),
                      *[pl.Series(f"probability_{c}", y_pred[:, i]) for i, c in enumerate(task.classes)]]
        else:
            values = [pl.Series(f"{kind}_{t}_{k + 1}", array[:, k, j])
                      for k in range(y_true.shape[1]) for j, t in enumerate(task.targets)
                      for kind, array in (("true", y_true), ("predicted", y_pred))]
            if std is not None:
                values += [pl.Series(f"predicted_std_{t}_{k + 1}", std[:, k, j])
                           for k in range(std.shape[1]) for j, t in enumerate(task.targets)]
        last = [pl.Series(f"last_{f}", last_inputs[:, j]) for j, f in enumerate(task.features)]
        return windows.with_columns(values + last)

    @classmethod
    def evaluate_experiment(cls,
                            run_dir: str | Path,
                            input_data: str | Path | list[str | Path] | dict[str, Any] | DataInput,
                            dataset_label: str,
                            *,
                            groups: list[Any] | None = None,
                            exclude_groups: list[Any] | None = None,
                            exclude_seen: bool = False,
                            max_windows: int | None = None,
                            seed: int | None = None,
                            output_dir: str | Path | None = None) -> Path:
        """
        Evaluate the models of a finished run on other data - e.g. another source - exactly as the run
        evaluated them on its test groups: with its pipeline, its windows and its metrics.

        The pipeline is run on the data with the evaluation directory as base directory, so that the
        statistics it writes do not overwrite those of the training.

        :param run_dir: Directory of the run, holding ``experiment-report.yaml`` and the models
        :param input_data: The data, in the form the run was trained on - files, or an input, see
            :meth:`damast.core.data_input.DataInput.create`
        :param dataset_label: Name of the data, e.g. ``"aisdk"``
        :param groups: If given, only these groups
        :param exclude_groups: Groups to leave out
        :param exclude_seen: If True, also leave out the groups the run trained and validated on (its
            :attr:`GROUPS_FILENAME`)
        :param max_windows: If given, at most this many windows, drawn at random
        :param seed: If given, the seed of the random draws, see :func:`damast.utils.set_random_seed`
        :param output_dir: Directory of the results, default ``<run_dir>/evaluations/<dataset_label>``
        :return: Path of ``evaluation.yaml``, holding the number of groups and windows and the metrics
            per model; the predictions are next to it, per model
        """
        run_dir = cls.validate_experiment_dir(run_dir)
        experiment = cls.from_file(Path(run_dir) / DAMAST_EXPERIMENT_REPORT)
        task = experiment.learning_task
        if not isinstance(task, _WINDOW_TASKS):
            raise NotImplementedError(f"{cls.__name__}.evaluate_experiment: only for a window task,"
                                      f" not for {task.__class__.__name__}")
        cls.seed_everything(seed)

        output_dir = Path(output_dir) if output_dir is not None else Path(run_dir) / cls.EVALUATIONS_DIRNAME / dataset_label
        output_dir.mkdir(parents=True, exist_ok=True)
        task.pipeline.base_dir = output_dir

        data_input = DataInput.create(input_data)
        adf = data_input.load()
        features = cls.materialize(task.pipeline.transform(adf), columns=task.columns,
                                   filename=output_dir / cls.FEATURES_FILENAME)

        group = task.group_column
        available = features.lazyframe.select(pl.col(group).unique()).collect()[group].sort()
        selected = available if groups is None else available.filter(available.is_in(list(groups)))
        exclude_groups = list(exclude_groups or [])
        if exclude_seen:
            split = pl.read_parquet(Path(run_dir) / cls.GROUPS_FILENAME)
            exclude_groups += split.filter(pl.col("partition") != "test")[group].to_list()

        excluded = 0
        if exclude_groups:
            leave_out = selected.is_in(exclude_groups)
            excluded = int(leave_out.sum())
            selected = selected.filter(~leave_out)

        windows = experiment.evaluation_windows(features, group, selected.to_list(), max_windows=max_windows,
                                                seed=seed)
        models = [experiment.instantiate_model(mid, output_dir=Path(run_dir), suffix=experiment.model_suffix)
                  for mid in task.models]
        results = experiment.evaluate_on_windows(models, features, group, windows,
                                                 output_dir=output_dir, dataset_label=dataset_label)

        report = {
            "run": str(run_dir),
            "dataset": dataset_label,
            "input_data": data_input.describe(),
            "environment": Environment.describe(),
            "groups": windows[group].n_unique(),
            "excluded_groups": excluded,
            "windows": windows.height,
            "evaluation": results,
        }
        filename = output_dir / "evaluation.yaml"
        with open(filename, "w") as f:
            yaml.dump(report, f, sort_keys=False)
        return filename

    def run(self,
            logging_level: int = logging.INFO,
            report_filename: str | Path | None = None) -> DataFrame:
        """
        Run the experiment and return evaluation data.

        The run's directory holds the specification it ran (:data:`damast.core.constants.DAMAST_EXPERIMENT_SPEC`,
        see :meth:`spec`) - written first - and the report, which adds what the run recorded and its evaluation,
        unless specified otherwise.

        :param logging_level: The logging level that should be applied when running this experiment
        :param report_filename: The report will be written into the experiment folder as experiment dictionary including
            and an additional "evaluation" key

        :return: the evaluation data
        """
        logger.setLevel(logging_level)
        self.seed_everything(self.seed)

        # as given: loading the input may resolve it, e.g. a lake selection to its files - which the report records
        spec = self.spec()

        # Load data and validate it by loading it into the annotated dataframe
        # We remove values that are outside the Min/Max value defined in the specification
        adf = self.input_data.load()
        self.environment = Environment.describe()
        self.protocol = Protocol()
        input_stage = self.protocol.record(self.input_stage())

        if not isinstance(self.learning_task, ForecastTask | ClassificationTask):
            raise NotImplementedError(
                f"{self.__class__.__name__}.run: Sorry, but there is currently only support "
                f"implemented for ForecastTask and ClassificationTask")
        if self._evaluation_steps is None and not isinstance(self.learning_task, _WINDOW_TASKS):
            raise ValueError(f"{self.__class__.__name__}.run: evaluation_steps=None (an evaluation on fixed"
                             f" windows) requires a window task, not {self.learning_task.__class__.__name__}")

        group_column = self.learning_task.group_column
        if group_column not in adf.column_names:
            raise RuntimeError(f"{self.__class__.__name__}.run: no column '{group_column}' in the given dataset"
                               f" {[str(f) for f in self.input_data.files]}"
                               f" -- found only '{','.join(adf.column_names)}'")

        # If a learning task is used, that requires a sequence length, then filter the data, so that
        # only relevant data (with a minimum length of the given sequence length) will be accounted
        # for this learning task.
        # A temporal task resamples, so its sequence length is not a row count - its accessor skips
        # groups without a sufficiently long gap-free window itself.
        if not isinstance(self.learning_task, _WINDOW_TASKS):
            groups_with_sequence_length = adf.dataframe.group_by(group_column).agg(sequence_length=pl.len())

            filtered_groups = groups_with_sequence_length.filter(pl.col("sequence_length") > self.learning_task.sequence_length)
            permitted_values = filtered_groups.select(group_column).unique().collect()[:,0]
            adf.lazyframe = adf.filter(pl.col(group_column).is_in(permitted_values.implode()))

        experiment_dir = self.create_experiment_directory(base_dir=self.output_directory,
                                                          label=self.label)
        # what the run runs, before it runs - also of a run that fails
        with open(experiment_dir / DAMAST_EXPERIMENT_SPEC, "w") as f:
            yaml.dump(spec, f)

        features = self.features_stage(adf, run_dir=experiment_dir, input_key=input_stage.key)
        train_group, test_group, validate_group = self._split_groups(features, experiment_dir)

        validation = self.validation_data(features, group_column, validate_group)
        if self.training_seed is not None:
            # from here on the training's own draws: the split and the windows above keep the seed
            self.seed_everything(self.training_seed)
        self._trained_models = [self.train(model_instance_description=description,
                                           train_generator=self.create_generator(features, group_column, train_group),
                                           validate_generator=validation,
                                           output_dir=experiment_dir,
                                           suffix=self.model_suffix,
                                           parameters=self.learning_task.training_parameters)
                                for description in self.learning_task.models]

        self._evaluation_report = self._evaluate_test(features, test_group, experiment_dir)
        self._timestamp = datetime.datetime.now(datetime.timezone.utc)

        if report_filename is None:
            filename = experiment_dir / DAMAST_EXPERIMENT_REPORT
        else:
            filename = report_filename

        self.evaluated = {}
        self.save(filename=filename)

        # from the report, which the evaluations read
        if self.evaluations:
            self.evaluated = self._evaluate_datasets(experiment_dir)
            self.save(filename=filename)

        return filename

    def _evaluate_datasets(self, experiment_dir: Path) -> dict[str, str]:
        """
        Evaluate the run's models on the data of each of :attr:`evaluations`.

        :return: Per evaluation the path of its ``evaluation.yaml``, relative to the run's directory
        """
        evaluated = {}
        for evaluation in self.evaluations:
            logger.info(f"{self.__class__.__name__}.run: evaluation '{evaluation.label}'")
            path = self.evaluate_experiment(experiment_dir,
                                            evaluation.input_data,
                                            dataset_label=evaluation.label,
                                            exclude_seen=evaluation.exclude_seen,
                                            max_windows=evaluation.max_windows or self.max_evaluation_windows,
                                            seed=self.seed,
                                            output_dir=experiment_dir / self.EVALUATIONS_DIRNAME / evaluation.label)
            evaluated[evaluation.label] = Path(path).relative_to(experiment_dir).as_posix()

        return evaluated

    @classmethod
    def seed_everything(cls, seed: int | None) -> None:
        """Seed damast's and keras' random draws, unless the seed is None."""
        if seed is not None:
            set_random_seed(seed)
            keras.utils.set_random_seed(seed)

    def _split_groups(self, features: AnnotatedDataFrame, experiment_dir: Path) -> tuple[Any, Any, Any]:
        """
        Split the groups into train, test and validate - for a classification stratified by label - and keep the
        split and the pipeline in the run's directory, so that the run can be evaluated later.

        :return: The groups of train, test and validate
        """
        group_column = self.learning_task.group_column
        strata = None
        if isinstance(self.learning_task, ClassificationTask):
            strata = GroupWindowAccessor(df=features, group_column=group_column,
                                         timestamp_column=self.learning_task.timestamp_column
                                         ).group_labels(label=self.learning_task.label_column,
                                                        classes=self.learning_task.classes)
        train_group, test_group, validate_group = \
            self.compute_train_test_validate_groups(features,
                                                    group=group_column,
                                                    ratios=self._split_data_ratios,
                                                    strata=strata)

        self.learning_task.pipeline.save(dir=experiment_dir)
        groups_file = experiment_dir / self.GROUPS_FILENAME
        pl.concat([partition.with_columns(pl.lit(name).alias("partition"))
                   for name, partition in zip(["train", "test", "validate"],
                                              [train_group, test_group, validate_group])]
                  ).write_parquet(groups_file)
        self.protocol.record(self.split_stage(groups_file, strata=strata is not None))

        return train_group, test_group, validate_group

    def _evaluate_test(self, features: AnnotatedDataFrame, test_group: Any, experiment_dir: Path) -> dict[str, Any]:
        """The evaluation of the trained models on the test groups - on fixed windows, or on drawn batches."""
        group_column = self.learning_task.group_column
        if self._evaluation_steps is None:
            # drawn by the seed alone: the same test windows however long the models before trained
            windows = self.evaluation_windows(features, group=group_column, group_ids=test_group,
                                              max_windows=self.max_evaluation_windows, seed=self.seed)
            return self.evaluate_on_windows(self._trained_models, features, group=group_column, windows=windows,
                                            output_dir=experiment_dir, dataset_label="test")

        return self.evaluate(test_generator=self.create_generator(features, group_column, test_group),
                             steps=self._evaluation_steps)

    def __eq__(self, other):
        return dict(self) == dict(other)

    def __iter__(self):
        yield "label", self.label
        yield "input_data", self.input_data.describe()
        yield "output_directory", str(self.output_directory)
        yield "learning_task", dict(self.learning_task)
        yield "batch_size", self._batch_size
        yield "evaluation_steps", self._evaluation_steps
        yield "split_data_ratios", self._split_data_ratios
        yield "timestamp", self._timestamp.strftime(self.TIMESTAMP_FORMAT)
        yield "evaluation", self._evaluation_report
        yield "seed", self.seed
        yield "max_evaluation_windows", self.max_evaluation_windows
        yield "max_windows_per_group", self.max_windows_per_group
        yield "reference_model", self.reference_model
        yield "environment", self.environment
        yield "partitions", PartitionCount.describe_count(self.partitions)
        yield "partitioned", self.partitioned
        yield "stage_store", self.stage_store
        yield "protocol", self.protocol.to_list()
        yield "evaluation_groups", self.evaluation_groups
        yield "course_features", self.course_features
        yield "evaluations", [e.model_dump(mode="json") for e in self.evaluations]
        yield "evaluated", self.evaluated
        yield "training_seed", self.training_seed
        yield "importance_groups", self.importance_groups
        yield "importance_repeats", self.importance_repeats
