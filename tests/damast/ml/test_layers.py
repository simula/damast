import numpy as np
import pytest

from damast.ml import keras
from damast.ml.layers import HeadingFrame

FEATURES = ["east", "north", "cog_sin", "cog_cos"]


def _windows(heading: np.ndarray, step: float = 1.0, length: int = 4) -> np.ndarray:
    """Windows of objects moving straight on their heading: positions, and the course as sine and cosine."""
    t = np.arange(length) * step
    sin, cos = np.sin(heading)[:, None], np.cos(heading)[:, None]
    return np.stack([t * sin, t * cos, np.broadcast_to(sin, (len(heading), length)),
                     np.broadcast_to(cos, (len(heading), length))], axis=-1).astype(np.float32)


def _east_north(layer: HeadingFrame, window: np.ndarray, along_across: np.ndarray) -> np.ndarray:
    return keras.ops.convert_to_numpy(layer([window, along_across.astype(np.float32)]))


@pytest.mark.parametrize("layer", [HeadingFrame((0, 1), from_step=True), HeadingFrame((2, 3), from_step=False)])
def test_along_and_across_are_turned_into_east_and_north(layer):
    heading = np.array([0.0, np.pi / 2, 2.5])
    # 3 along, 1 across (to the right) at each of two forecast steps
    along_across = np.broadcast_to([3.0, 1.0], (3, 2, 2))

    east_north = _east_north(layer, _windows(heading), along_across)

    sin, cos = np.sin(heading)[:, None], np.cos(heading)[:, None]
    np.testing.assert_allclose(east_north[..., 0], np.broadcast_to(3 * sin + cos, (3, 2)), atol=1e-5)
    np.testing.assert_allclose(east_north[..., 1], np.broadcast_to(3 * cos - sin, (3, 2)), atol=1e-5)


@pytest.mark.parametrize("layer, window", [
    # a step shorter than the minimum - at rest
    (HeadingFrame((0, 1), from_step=True, min_length=0.5), _windows(np.array([1.0]), step=0.1)),
    # a course that is not available
    (HeadingFrame((2, 3), from_step=False), np.zeros((1, 4, 4), dtype=np.float32)),
])
def test_without_a_reliable_direction_along_is_north(layer, window):
    east_north = _east_north(layer, window, np.array([[[3.0, 1.0]]]))

    np.testing.assert_allclose(east_north, [[[1.0, 3.0]]], atol=1e-6)


def _model(layer: HeadingFrame) -> keras.Model:
    window = keras.Input(shape=(4, len(FEATURES)))
    along_across = keras.layers.Reshape((2, 2))(keras.layers.Dense(4)(keras.layers.Flatten()(window)))
    return keras.Model(window, layer([window, along_across]))


def test_a_model_with_the_frame_trains_and_reloads(tmp_path):
    model = _model(HeadingFrame((0, 1), from_step=True, min_length=0.01))
    model.compile(optimizer="adam", loss="mse")
    X = _windows(np.random.default_rng(0).uniform(-np.pi, np.pi, 32))
    y = np.random.default_rng(1).normal(size=(32, 2, 2)).astype(np.float32)

    history = model.fit(X, y, epochs=2, verbose=0)
    model.save(tmp_path / "model.keras")
    reloaded = keras.models.load_model(tmp_path / "model.keras")

    assert np.isfinite(history.history["loss"]).all()
    np.testing.assert_allclose(keras.ops.convert_to_numpy(reloaded(X)), keras.ops.convert_to_numpy(model(X)),
                               rtol=1e-5)
