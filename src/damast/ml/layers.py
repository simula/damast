"""
Keras layers for building forecast models.
"""
from __future__ import annotations

from damast.ml import keras

__all__ = [
    "HeadingFrame",
]


@keras.saving.register_keras_serializable(package="damast")
class HeadingFrame(keras.layers.Layer):
    r"""
    Turn a forecast made along and across the heading at the end of the input window into east and north.

    A model that forecasts a displacement (east, north) can make its forecast in the frame of the direction of
    travel instead - along and across it (positive to the right) - so that, e.g., keeping speed and course is
    the same output for every heading. This layer turns that forecast back:
    :math:`e = a \sin h + c \cos h`, :math:`n = a \cos h - c \sin h`. As the rotation keeps lengths, the
    loss on (east, north) is the same as on (along, across).

    The heading :math:`h` is the direction of a vector (east, north) at the end of the input window, taken from
    two input features:

    - with ``from_step``, the last step of two position features, e.g. cumulative track coordinates
      (:class:`damast.domains.maritime.transformers.TrackCoordinates`) - known without looking ahead
    - otherwise the features themselves, e.g. the sine and cosine of the course over ground
      (``ml_cog_sin``, ``ml_cog_cos`` of :class:`damast.domains.maritime.transformers.KinematicFeatures`)

    A vector shorter than ``min_length`` - e.g. the jitter of a position at rest, or a course that is not
    available (0, 0) - has no reliable direction: the forecast is then taken as (north, east).

    Example:

        .. code-block:: python

            window = keras.Input(shape=(sequence_length, len(features)))
            along_across = keras.layers.Reshape((forecast_length, 2))(
                keras.layers.Dense(forecast_length * 2)(keras.layers.Flatten()(window)))
            east_north = HeadingFrame(direction_indices=(features.index("track_east_km"),
                                                         features.index("track_north_km")),
                                      from_step=True, min_length=0.01)([window, along_across])

    :param direction_indices: Indices of the two input features (east, north) that give the direction
    :param from_step: Whether the direction is the step between the last two input points of the features,
        rather than their last value
    :param min_length: Shortest vector whose direction is taken, in the unit of the features
    """

    def __init__(self, direction_indices: tuple[int, int], from_step: bool, min_length: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.direction_indices = tuple(direction_indices)
        self.from_step = from_step
        self.min_length = min_length

    def heading(self, window):
        """
        The direction at the end of the input window, as its sine and cosine - (0, 1), north, for a vector
        shorter than ``min_length``.

        :param window: The input, of shape :code:`(batch, sequence_length, features)`
        :return: Sine and cosine of the heading, each of shape :code:`(batch,)`
        """
        direction = keras.ops.take(window[:, -1, :], self.direction_indices, axis=-1)
        if self.from_step:
            direction = direction - keras.ops.take(window[:, -2, :], self.direction_indices, axis=-1)

        east, north = direction[:, 0], direction[:, 1]
        length = keras.ops.sqrt(east ** 2 + north ** 2)
        known = length >= keras.ops.maximum(self.min_length, 1e-12)
        safe_length = keras.ops.where(known, length, keras.ops.ones_like(length))
        sin = keras.ops.where(known, east / safe_length, keras.ops.zeros_like(east))
        cos = keras.ops.where(known, north / safe_length, keras.ops.ones_like(north))
        return sin, cos

    def call(self, inputs):
        window, forecast = inputs
        sin, cos = self.heading(window)
        sin, cos = sin[:, None], cos[:, None]

        along, across = forecast[..., 0], forecast[..., 1]
        return keras.ops.stack([along * sin + across * cos, along * cos - across * sin], axis=-1)

    def get_config(self):
        return {
            **super().get_config(),
            "direction_indices": list(self.direction_indices),
            "from_step": self.from_step,
            "min_length": self.min_length,
        }
