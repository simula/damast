"""
Forecasts of a vessel's displacement east and north by dead reckoning - keeping its last reported speed and course -
and learned corrections of it.

The models take the inputs of :meth:`damast.domains.maritime.transformers.features.KinematicsPipeline.features`
(``ml_sog``, ``ml_cog_sin``, ``ml_cog_cos``) and forecast the targets of a
:class:`damast.ml.experiments.TemporalForecastTask` with ``target_reference="last_input"``, e.g. the displacement
in the track coordinates of :class:`damast.domains.maritime.transformers.features.TrackCoordinates`.

Example::

    models = [
        ModelInstanceDescription(DeadReckoning, {"forecast_length": 3, "horizon_s": 900, "fixed_gain": True}),
        ModelInstanceDescription(DeadReckoningGroupHeads, {"forecast_length": 3, "horizon_s": 900,
                                                           "groups": VESSEL_GROUP_FEATURES}),
    ]
"""
from __future__ import annotations

from typing import ClassVar

from damast.domains.maritime.transformers.features import SOG_SCALE_KN
from damast.ml import keras
from damast.ml.models.sequence import GroupHeadSelection, SequenceModel

__all__ = [
    "CourseFrame",
    "DeadReckoning",
    "DeadReckoningCorrected",
    "DeadReckoningGroupHeads",
    "DeadReckoningLayer",
]

#: Kilometres per nautical mile
KM_PER_NM: float = 1.852


@keras.saving.register_keras_serializable(package="damast")
class DeadReckoningLayer(keras.layers.Layer):
    """
    The displacement east and north from the last step's speed and course, kept for each forecast step.

    With ``ml_sog`` in units of :data:`SOG_SCALE_KN` knots and the course as sine and cosine, the displacement after
    ``t`` hours is ``gain * SOG_SCALE_KN * 1.852 * ml_sog * t * (sin, cos)`` km - ``gain`` being 1 at start, and
    learned unless ``trainable_gain`` is unset.

    :param sog_index: Index of ``ml_sog`` among the features
    :param sin_index: Index of the course's sine
    :param cos_index: Index of the course's cosine
    :param step_hours: The time of each forecast step since the window's end, in hours
    :param trainable_gain: Whether training may scale the speed
    """

    def __init__(self,
                 sog_index: int,
                 sin_index: int,
                 cos_index: int,
                 step_hours: list[float],
                 trainable_gain: bool = True,
                 **kwargs):
        super().__init__(**kwargs)
        self.sog_index = sog_index
        self.sin_index = sin_index
        self.cos_index = cos_index
        self.step_hours = list(step_hours)
        self.trainable_gain = trainable_gain
        self.gain = self.add_weight(name="gain", shape=(), initializer="ones", trainable=trainable_gain)

    def call(self, inputs):
        last = inputs[:, -1, :]
        speed_kmh = last[:, self.sog_index] * SOG_SCALE_KN * KM_PER_NM * self.gain
        hours = keras.ops.convert_to_tensor(self.step_hours, dtype=inputs.dtype)
        distance = speed_kmh[:, None] * hours[None, :]

        return keras.ops.stack([distance * last[:, None, self.sin_index],
                                distance * last[:, None, self.cos_index]], axis=-1)

    def get_config(self):
        return {
            **super().get_config(),
            "sog_index": self.sog_index,
            "sin_index": self.sin_index,
            "cos_index": self.cos_index,
            "step_hours": self.step_hours,
            "trainable_gain": self.trainable_gain,
        }


@keras.saving.register_keras_serializable(package="damast")
class CourseFrame(keras.layers.Layer):
    """
    A displacement along and across the last step's course (to starboard), turned into one east and north - so that
    a learned correction is the same for a vessel whatever its heading.

    With the course as sine and cosine: ``east = along * sin + across * cos``, ``north = along * cos - across * sin``.
    A window without a course (sine and cosine 0) gets no correction.

    :param sin_index: Index of the course's sine among the features
    :param cos_index: Index of the course's cosine
    """

    def __init__(self, sin_index: int, cos_index: int, **kwargs):
        super().__init__(**kwargs)
        self.sin_index = sin_index
        self.cos_index = cos_index

    def call(self, inputs):
        window, displacement = inputs
        sin = window[:, -1, self.sin_index][:, None]
        cos = window[:, -1, self.cos_index][:, None]
        along, across = displacement[..., 0], displacement[..., 1]

        return keras.ops.stack([along * sin + across * cos,
                                along * cos - across * sin], axis=-1)

    def get_config(self):
        return {
            **super().get_config(),
            "sin_index": self.sin_index,
            "cos_index": self.cos_index,
        }


class DeadReckoning(SequenceModel):
    """
    The reference forecast: the vessel keeps its last reported speed and course.

    It forecasts exactly two targets, east then north, and needs ``ml_sog``, ``ml_cog_sin`` and ``ml_cog_cos`` among
    the features. If probabilistic, the means stay those of dead reckoning, and the log-variances are learned from
    the window (by a ``"baseline"`` body) - how uncertain keeping speed and course is.

    A subclass corrects the forecast (:meth:`_correction`) from a body over the window, which then also gives the
    log-variances.

    :param horizon_s: The forecast horizon, in seconds - the steps are equally spaced up to it
    :param fixed_gain: Whether the speed is taken as reported (gain 1) rather than scaled by a learned gain - for a
        reference that training cannot move
    :param kwargs: See :class:`damast.ml.models.sequence.SequenceModel` - ``forecast_length`` is required
    """

    #: The features dead reckoning needs
    KINEMATICS: ClassVar[tuple[str, ...]] = (
        "ml_sog",
        "ml_cog_sin",
        "ml_cog_cos",
    )

    #: Whether the forecast is corrected, by :meth:`_correction`
    CORRECTED: ClassVar[bool] = False

    #: The body of the log-variances of an uncorrected forecast
    body: str = "baseline"

    def __init__(self, horizon_s: float, fixed_gain: bool = False, **kwargs):
        self.horizon_s = horizon_s
        self.fixed_gain = fixed_gain
        super().__init__(**kwargs)

    def _init_model(self):
        inputs = self._window()
        reckoned = self._reckoning(inputs)

        x = self.body_layers(self.body, inputs) if self.CORRECTED or self.probabilistic else None
        mean = keras.layers.Add()([reckoned, self._correction(inputs, x)]) if self.CORRECTED else reckoned

        self.model = keras.Model(inputs=inputs, outputs=self._with_log_variance(mean, x), name=self.__class__.__name__)

    def _correction(self, inputs, x):
        """The correction of dead reckoning from the window and the body's vector ``x``, none here."""
        return None

    def _reckoning(self, inputs):
        """The dead-reckoning forecast of the window."""
        if self.forecast_length is None or len(self.targets) != 2:
            raise ValueError(f"{self.__class__.__name__}._reckoning: forecasts two targets (east, north), got"
                             f" {self.targets} and forecast_length={self.forecast_length}")

        missing = sorted(set(self.KINEMATICS) - set(self.features))
        if missing:
            raise ValueError(f"{self.__class__.__name__}._reckoning: needs the features {missing}")

        step_hours = [self.horizon_s / 3600 * k / self.forecast_length for k in range(1, self.forecast_length + 1)]
        sog, sin, cos = (self.features.index(name) for name in self.KINEMATICS)

        return DeadReckoningLayer(sog_index=sog,
                                  sin_index=sin,
                                  cos_index=cos,
                                  step_hours=step_hours,
                                  trainable_gain=not self.fixed_gain)(inputs)


class DeadReckoningCorrected(DeadReckoning):
    """
    Dead reckoning plus a learned correction: where the vessel deviates from keeping speed and course.

    The correction is a body over the whole window and a dense layer, whose weights start at zero - so the untrained
    model is exactly :class:`DeadReckoning`, and training only has to learn the deviations: turns, slowing down,
    speeding up. If probabilistic, the log-variances come from the same body.

    In the ``"course"`` frame the dense layer gives the correction along and across the last course
    (:class:`CourseFrame`), as forecasts in a frame turned by the heading do (e.g. Ma et al., EnvShip, arXiv
    2606.15240) - a turn to starboard is then the same correction on every heading. ``"east_north"`` gives it east
    and north, as models trained before the frame existed did - their weights only fit that frame.

    :param horizon_s: The forecast horizon, in seconds
    :param body: The correction's body, one of :attr:`BODIES`
    :param heads: Number of attention heads of a ``"transformer"`` body
    :param blocks: Number of attention blocks of a ``"transformer"`` body
    :param correction_frame: The frame of the correction, one of :attr:`CORRECTION_FRAMES`
    :param kwargs: See :class:`DeadReckoning`
    """

    CORRECTED: ClassVar[bool] = True

    #: The frames a correction can be learned in
    CORRECTION_FRAMES: ClassVar[tuple[str, ...]] = (
        "east_north",
        "course",
    )

    def __init__(self,
                 horizon_s: float,
                 body: str = "lstm",
                 heads: int = 4,
                 blocks: int = 2,
                 correction_frame: str = "east_north",
                 **kwargs):
        if body not in self.BODIES:
            raise ValueError(f"{self.__class__.__name__}.__init__: body must be one of {self.BODIES}, got {body!r}")
        if correction_frame not in self.CORRECTION_FRAMES:
            raise ValueError(f"{self.__class__.__name__}.__init__: correction_frame must be one of"
                             f" {self.CORRECTION_FRAMES}, got {correction_frame!r}")

        self.body = body
        self.heads = heads
        self.blocks = blocks
        self.correction_frame = correction_frame
        super().__init__(horizon_s=horizon_s, **kwargs)

    def _correction(self, inputs, x):
        return self._in_frame(inputs, self._steps(x, name="correction", zeros=True))

    def _in_frame(self, inputs, correction):
        """The correction east and north, from the frame it was learned in."""
        if self.correction_frame == "east_north":
            return correction

        _, sin, cos = (self.features.index(name) for name in self.KINEMATICS)
        return CourseFrame(sin_index=sin, cos_index=cos)([inputs, correction])


class DeadReckoningGroupHeads(DeadReckoningCorrected):
    """
    Dead reckoning plus a learned correction from a body shared by all vessels, and one head per group of vessels -
    e.g. their type (:meth:`damast.domains.maritime.transformers.features.KinematicsPipeline.vessel_groups`).

    The body learns the movement all vessels share; each group's head how its vessels deviate from keeping speed and
    course. A window's group is that of its last step, by one-hot group features (each window in one group). The
    heads start at zero, so the untrained model is exactly :class:`DeadReckoning`. If probabilistic, the
    log-variances come from the shared body.

    :param groups: The one-hot group features, among the features, one head each
    :param kwargs: See :class:`DeadReckoningCorrected`
    :raise ValueError: If a group is not a feature, or there is none
    """

    def __init__(self, groups: list[str], **kwargs):
        self.groups = list(groups)
        missing = sorted(set(self.groups) - set(kwargs.get("features", [])))
        if not self.groups or missing:
            raise ValueError(f"{self.__class__.__name__}.__init__: needs groups among the features - got"
                             f" {self.groups}, not features: {missing}")

        super().__init__(**kwargs)

    def _correction(self, inputs, x):
        heads = self._steps(x, name="group_heads", zeros=True, groups=len(self.groups))
        correction = GroupHeadSelection([self.features.index(group) for group in self.groups])([inputs, heads])
        return self._in_frame(inputs, correction)
