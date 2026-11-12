"""
Reference forecasts without anything to learn, which a trained model has to beat.

They forecast a displacement since the end of the input window, i.e. the targets of a
:class:`damast.ml.experiments.TemporalForecastTask` with ``target_reference="last_input"``. As keras
models without trainable weights, they are trained, saved and evaluated like any other model.
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import timedelta
from pathlib import Path
from tempfile import gettempdir

from damast.data_handling.accessors import _parse_duration
from damast.ml import keras
from damast.ml.models.base import BaseModel

__all__ = ["ConstantPosition", "ConstantVelocity"]


def _in_seconds(duration: str | timedelta | float) -> float:
    """A duration string or timedelta in seconds - a number is taken as it is."""
    if isinstance(duration, str):
        duration = _parse_duration(duration)
    if isinstance(duration, timedelta):
        return duration.total_seconds()
    return float(duration)


@keras.saving.register_keras_serializable(package="damast")
class ConstantPositionLayer(keras.layers.Layer):
    """A displacement of zero at every forecast step."""

    def __init__(self, forecast_length: int, targets: int, **kwargs):
        super().__init__(**kwargs)
        self.forecast_length = forecast_length
        self.targets = targets

    def call(self, inputs):
        return keras.ops.zeros((keras.ops.shape(inputs)[0], self.forecast_length, self.targets), dtype=inputs.dtype)

    def get_config(self):
        return {**super().get_config(), "forecast_length": self.forecast_length, "targets": self.targets}


@keras.saving.register_keras_serializable(package="damast")
class ConstantVelocityLayer(keras.layers.Layer):
    """The step between the last two input points of the positions, scaled to each forecast step."""

    def __init__(self, position_indices: list[int], step_ratios: list[float], **kwargs):
        super().__init__(**kwargs)
        self.position_indices = list(position_indices)
        self.step_ratios = list(step_ratios)

    def call(self, inputs):
        last_step = (keras.ops.take(inputs[:, -1, :], self.position_indices, axis=-1)
                     - keras.ops.take(inputs[:, -2, :], self.position_indices, axis=-1))
        ratios = keras.ops.convert_to_tensor(self.step_ratios, dtype=inputs.dtype)
        return last_step[:, None, :] * ratios[None, :, None]

    def get_config(self):
        return {**super().get_config(), "position_indices": self.position_indices, "step_ratios": self.step_ratios}


class ConstantPosition(BaseModel):
    """
    The forecast that the object stays where it is: a displacement of zero.

    :param features: Names of the input features
    :param targets: Names of the targets, displacements since the end of the input window
    :param timeline_length: Number of input points
    :param forecast_length: Number of forecast points
    :param name: Name of the model
    :param output_dir: Directory of the model's own directory
    """
    input_specs = OrderedDict()
    output_specs = OrderedDict()

    def __init__(self, features: list[str], targets: list[str], timeline_length: int, forecast_length: int,
                 name: str | None = None, output_dir: Path = Path(gettempdir())):
        self.timeline_length = timeline_length
        self.forecast_length = forecast_length
        super().__init__(features=features, targets=targets, name=name, output_dir=output_dir)

    def _init_model(self):
        inputs = keras.Input(shape=(self.timeline_length, len(self.features)), name="window")
        outputs = ConstantPositionLayer(self.forecast_length, len(self.targets))(inputs)
        self.model = keras.Model(inputs=inputs, outputs=outputs, name=self.__class__.__name__)


class ConstantVelocity(BaseModel):
    """
    The forecast that the object keeps its last velocity - dead reckoning.

    The velocity is the step between the last two input points of ``position_features``, e.g. cumulative
    track coordinates in km (:class:`damast.domains.maritime.transformers.TrackCoordinates`). The input
    points lie ``window / (timeline_length - 1)`` apart, forecast point ``k`` at
    ``k * forecast_horizon / forecast_length`` after the last one.

    :param features: Names of the input features
    :param targets: Names of the targets, displacements since the end of the input window, in the order of
        ``position_features``
    :param timeline_length: Number of input points
    :param position_features: The features holding the position, one per target
    :param window: Duration of the input window
    :param forecast_horizon: Duration between the end of the input window and the last forecast point
    :param forecast_length: Number of forecast points
    :param name: Name of the model
    :param output_dir: Directory of the model's own directory
    """
    input_specs = OrderedDict()
    output_specs = OrderedDict()

    def __init__(self, features: list[str], targets: list[str], timeline_length: int,
                 position_features: list[str], window: str | float, forecast_horizon: str | float,
                 forecast_length: int, name: str | None = None, output_dir: Path = Path(gettempdir())):
        missing = set(position_features) - set(features)
        if missing:
            raise ValueError(f"{self.__class__.__name__}: {sorted(missing)} are not among the features")
        if len(position_features) != len(targets):
            raise ValueError(f"{self.__class__.__name__}: needs one position feature per target,"
                             f" got {position_features} for {targets}")
        if timeline_length < 2:
            raise ValueError(f"{self.__class__.__name__}: needs at least two input points, got {timeline_length}")

        self.timeline_length = timeline_length
        self.position_features = position_features
        self.forecast_length = forecast_length
        input_step = _in_seconds(window) / (timeline_length - 1)
        forecast_step = _in_seconds(forecast_horizon) / forecast_length
        self.step_ratios = [k * forecast_step / input_step for k in range(1, forecast_length + 1)]
        super().__init__(features=features, targets=targets, name=name, output_dir=output_dir)

    def _init_model(self):
        inputs = keras.Input(shape=(self.timeline_length, len(self.features)), name="window")
        outputs = ConstantVelocityLayer([self.features.index(f) for f in self.position_features],
                                        self.step_ratios)(inputs)
        self.model = keras.Model(inputs=inputs, outputs=outputs, name=self.__class__.__name__)
