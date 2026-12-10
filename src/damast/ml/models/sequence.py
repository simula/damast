"""
Models of a window of inputs, for classification or forecasting - optionally of a normal distribution per
forecast step.

Every model maps a window of ``timeline_length`` steps of the input features either to one probability per class
(classification), or to ``forecast_length`` steps of the targets (forecasting, when ``forecast_length`` is given).
A probabilistic forecaster gives per step and target a mean and a log-variance, trained with
:class:`damast.ml.losses.GaussianNLL`.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import ClassVar

import numpy as np

from damast.ml import keras
from damast.ml.models.base import BaseModel

__all__ = [
    "GAUSSIAN_LOSS",
    "Baseline",
    "GroupHeadSelection",
    "LSTMModel",
    "NonDecreasingSteps",
    "PositionEmbedding",
    "SequenceModel",
    "TransformerModel",
]

#: The loss of a probabilistic forecaster, by its name registered with keras
GAUSSIAN_LOSS: str = "damast>GaussianNLL"


@keras.saving.register_keras_serializable(package="damast")
class NonDecreasingSteps(keras.layers.Layer):
    """
    Makes values non-decreasing over the forecast steps (axis 1) - e.g. an uncertainty that cannot shrink further
    ahead.

    The first step is kept as it is, each later one is the previous plus the softplus of its own value.
    """

    def call(self, inputs):
        increments = keras.ops.concatenate([inputs[:, :1], keras.ops.softplus(inputs[:, 1:])], axis=1)
        return keras.ops.cumsum(increments, axis=1)


@keras.saving.register_keras_serializable(package="damast")
class GroupHeadSelection(keras.layers.Layer):
    """
    The output of each window's own head: of per-group outputs ``(batch, groups, ...)``, the one of the group the
    window's last step has - by its one-hot group features at ``group_indices``.

    A weighted sum by the one-hot, so that it equals separate heads, picked per window.

    :param group_indices: Indices of the one-hot group features among the window's features
    """

    def __init__(self, group_indices: list[int], **kwargs):
        super().__init__(**kwargs)
        self.group_indices = list(group_indices)

    def call(self, inputs):
        window, heads = inputs
        one_hot = keras.ops.take(window[:, -1, :], self.group_indices, axis=1)
        return keras.ops.einsum("bg,bgst->bst", one_hot, heads)

    def get_config(self):
        return {**super().get_config(), "group_indices": self.group_indices}


@keras.saving.register_keras_serializable(package="damast")
class PositionEmbedding(keras.layers.Layer):
    """
    Adds a learned embedding of each step's position in the window.

    :param sequence_length: Number of steps of the window
    :param width: Width of the embedding, that of the steps
    """

    def __init__(self, sequence_length: int, width: int, **kwargs):
        super().__init__(**kwargs)
        self.sequence_length = sequence_length
        self.width = width
        self.embedding = keras.layers.Embedding(input_dim=sequence_length, output_dim=width)

    def call(self, inputs):
        return inputs + self.embedding(keras.ops.arange(self.sequence_length))

    def get_config(self):
        return {**super().get_config(), "sequence_length": self.sequence_length, "width": self.width}


class SequenceModel(BaseModel):
    """
    A model of a window of inputs: a body from the window to a vector, and a head for classification or
    forecasting.

    :param features: The input features
    :param timeline_length: Number of steps of a window
    :param output_dir: Directory of the model's own directory
    :param name: Name of the model
    :param targets: The classes, or the forecast targets
    :param forecast_length: Number of forecast steps, None for a classification
    :param units: Width of the hidden layers
    :param probabilistic: Whether a forecast is a normal distribution per step and target: the output has the
        means, then the log-variances (non-decreasing over the steps), and the model trains with
        :data:`GAUSSIAN_LOSS`
    :raise ValueError: If ``probabilistic`` is given for a classification
    """

    #: The bodies :meth:`body_layers` builds, by name
    BODIES: ClassVar[tuple[str, ...]] = (
        "baseline",
        "lstm",
        "transformer",
    )

    #: Number of attention heads and blocks of a ``"transformer"`` body
    heads: int = 4
    blocks: int = 2

    # BaseModel requires them; the features and targets are given per task instead
    input_specs: ClassVar[OrderedDict] = OrderedDict()
    output_specs: ClassVar[OrderedDict] = OrderedDict()

    def __init__(self,
                 features: list[str],
                 timeline_length: int,
                 output_dir: Path,
                 name: str | None = None,
                 targets: list[str] | None = None,
                 forecast_length: int | None = None,
                 units: int = 64,
                 probabilistic: bool = False):
        if probabilistic and forecast_length is None:
            raise ValueError(f"{self.__class__.__name__}.__init__: only a forecast can be probabilistic")

        self.timeline_length = timeline_length
        self.forecast_length = forecast_length
        self.units = units
        self.probabilistic = probabilistic
        if probabilistic:
            self.loss_function = GAUSSIAN_LOSS

        super().__init__(features=features, targets=targets, name=name, output_dir=output_dir)

    def _init_model(self):
        inputs = self._window()
        self.model = keras.Model(inputs=inputs, outputs=self._head(self._body(inputs)), name=self.__class__.__name__)

    def _window(self):
        """The input: a window of the features."""
        return keras.Input(shape=(self.timeline_length, len(self.features)), name="window")

    def _body(self, inputs):
        """The layers from the window to a vector."""
        raise NotImplementedError

    def body_layers(self, body: str, inputs):
        """
        The layers of a body from the window to a vector.

        :param body: ``"baseline"`` for the steps flattened into one dense layer, ``"lstm"`` for a recurrent layer,
            ``"transformer"`` for :attr:`blocks` blocks of self-attention over the steps
        :param inputs: The window
        :return: The vector
        """
        if body == "baseline":
            return keras.layers.Dense(self.units, activation="relu")(keras.layers.Flatten()(inputs))

        if body == "lstm":
            return keras.layers.LSTM(self.units)(inputs)

        if body == "transformer":
            x = keras.layers.Dense(self.units)(inputs)
            x = PositionEmbedding(self.timeline_length, self.units)(x)
            for _ in range(self.blocks):
                attention = keras.layers.MultiHeadAttention(num_heads=self.heads,
                                                            key_dim=self.units // self.heads)(x, x)
                x = keras.layers.LayerNormalization()(x + attention)
                feed_forward = keras.layers.Dense(self.units, activation="relu")(x)
                x = keras.layers.LayerNormalization()(x + keras.layers.Dense(self.units)(feed_forward))

            return keras.layers.GlobalAveragePooling1D()(x)

        raise ValueError(f"{self.__class__.__name__}.body_layers: body must be one of {self.BODIES}, got {body!r}")

    def _head(self, x):
        """A probability per class, or the forecast steps of the targets."""
        if self.forecast_length is None:
            return keras.layers.Dense(len(self.targets), activation="softmax", name="classes")(x)

        return self._with_log_variance(self._steps(x, name="forecast"), x)

    def _steps(self, x, name: str, zeros: bool = False, groups: int | None = None):
        """
        A dense layer from ``x`` to a value per forecast step and target - reshaped to ``(steps, targets)``, or to
        ``(groups, steps, targets)`` for one head per group.

        :param zeros: Whether its weights start at zero, e.g. for a correction that starts at none
        """
        shape = (self.forecast_length, len(self.targets)) if groups is None \
            else (groups, self.forecast_length, len(self.targets))
        initializer = "zeros" if zeros else "glorot_uniform"

        values = keras.layers.Dense(int(np.prod(shape)), kernel_initializer=initializer, name=name)(x)
        return keras.layers.Reshape(shape)(values)

    def _with_log_variance(self, mean, x):
        """
        The forecast means - followed by their log-variances from the vector ``x``, if probabilistic.

        The log-variances start the same for every window, whatever the scale of its inputs - within the bounds of
        the loss, beyond which it has no gradient.
        """
        if not self.probabilistic:
            return mean

        log_variance = self._steps(x, name="log_variance", zeros=True)
        return keras.layers.Concatenate(axis=-1)([mean, NonDecreasingSteps()(log_variance)])


class Baseline(SequenceModel):
    """All steps of the window flattened into one dense layer."""

    def _body(self, inputs):
        return self.body_layers("baseline", inputs)


class LSTMModel(SequenceModel):
    """A recurrent layer over the steps of the window."""

    def _body(self, inputs):
        return self.body_layers("lstm", inputs)


class TransformerModel(SequenceModel):
    """
    Self-attention over the steps of the window.

    :param heads: Number of attention heads
    :param blocks: Number of attention blocks
    :param kwargs: See :class:`SequenceModel`
    """

    def __init__(self, heads: int = 4, blocks: int = 2, **kwargs):
        self.heads = heads
        self.blocks = blocks
        super().__init__(**kwargs)

    def _body(self, inputs):
        return self.body_layers("transformer", inputs)
