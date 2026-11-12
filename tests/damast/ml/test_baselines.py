import numpy as np
import pytest

from damast.ml import keras
from damast.ml.models.baselines import ConstantPosition, ConstantVelocity

FEATURES = ["east", "north", "heading"]


def straight_track(heading: np.ndarray, speed: float, timeline_length: int, input_step: float) -> np.ndarray:
    """Windows of objects moving straight on their heading: positions at the input points, and the heading."""
    t = np.arange(timeline_length) * input_step
    east = speed * t[None, :] * np.sin(heading)[:, None]
    north = speed * t[None, :] * np.cos(heading)[:, None]
    return np.stack([east, north, np.broadcast_to(heading[:, None], east.shape)], axis=-1).astype(np.float32)


def test_constant_velocity_keeps_the_last_step(tmp_path):
    # 5 points over 4 min (one per minute), 3 forecast points over 6 min (one per 2 min)
    model = ConstantVelocity(features=FEATURES, targets=["east", "north"], timeline_length=5,
                             position_features=["east", "north"], window="4m", forecast_horizon="6m",
                             forecast_length=3, output_dir=tmp_path)
    heading = np.array([0.0, np.pi / 2, 2.0])
    X = straight_track(heading, speed=0.5, timeline_length=5, input_step=60)

    y = keras.ops.convert_to_numpy(model.model(X))

    distance = 0.5 * np.array([120, 240, 360])
    np.testing.assert_allclose(y[..., 0], distance[None, :] * np.sin(heading)[:, None], atol=1e-3)
    np.testing.assert_allclose(y[..., 1], distance[None, :] * np.cos(heading)[:, None], atol=1e-3)


def test_constant_position_forecasts_no_displacement(tmp_path):
    model = ConstantPosition(features=FEATURES, targets=["east", "north"], timeline_length=5, forecast_length=3,
                             output_dir=tmp_path)

    y = keras.ops.convert_to_numpy(model.model(straight_track(np.array([1.0]), 1.0, 5, 60)))

    assert y.shape == (1, 3, 2) and not y.any()


def test_a_saved_baseline_reloads(tmp_path):
    model = ConstantVelocity(features=FEATURES, targets=["east", "north"], timeline_length=5,
                             position_features=["east", "north"], window="4m", forecast_horizon="2m",
                             forecast_length=2, output_dir=tmp_path)
    X = straight_track(np.array([0.3]), speed=2.0, timeline_length=5, input_step=60)

    reloaded = keras.models.load_model(model.save())

    np.testing.assert_allclose(keras.ops.convert_to_numpy(reloaded(X)), keras.ops.convert_to_numpy(model.model(X)))


@pytest.mark.parametrize("kwargs, match", [
    ({"position_features": ["east", "speed"]}, "not among the features"),
    ({"position_features": ["east"]}, "one position feature per target"),
    ({"timeline_length": 1}, "at least two input points"),
])
def test_constant_velocity_rejects_inconsistent_parameters(tmp_path, kwargs, match):
    arguments = dict(features=FEATURES, targets=["east", "north"], timeline_length=5,
                     position_features=["east", "north"], window="4m", forecast_horizon="2m", forecast_length=2,
                     output_dir=tmp_path)

    with pytest.raises(ValueError, match=match):
        ConstantVelocity(**{**arguments, **kwargs})
