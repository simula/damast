import math

import numpy as np
import pytest

from damast.domains.maritime.ml import DeadReckoning, DeadReckoningCorrected, DeadReckoningGroupHeads
from damast.ml import keras

FEATURES = [
    "ml_sog",
    "ml_cog_sin",
    "ml_cog_cos",
    "ml_turn",
]

TARGETS = ["track_east_km", "track_north_km"]

GROUPS = [
    "ml_vessel_group_cargo",
    "ml_vessel_group_fishing",
    "ml_vessel_group_other",
]


def _arguments(tmp_path, features=FEATURES, **kwargs) -> dict:
    return {"features": features, "targets": TARGETS, "timeline_length": 6, "output_dir": tmp_path,
            "forecast_length": 3, "horizon_s": 900.0, **kwargs}


def _grouped_windows(features: list[str], rng: np.random.Generator) -> np.ndarray:
    """Random windows, one per group, each with its group's one-hot feature set in every step."""
    window = rng.random((len(GROUPS), 6, len(features))).astype("float32")
    window[:, :, [features.index(group) for group in GROUPS]] = np.eye(len(GROUPS), dtype="float32")[:, None, :]

    return window


def test_dead_reckoning_keeps_speed_and_course(tmp_path):
    window = np.zeros((1, 6, len(FEATURES)), dtype="float32")
    window[0, -1, FEATURES.index("ml_sog")] = 12 / 30  # 12 knots
    window[0, -1, FEATURES.index("ml_cog_sin")] = math.sin(math.radians(30))
    window[0, -1, FEATURES.index("ml_cog_cos")] = math.cos(math.radians(30))

    forecast = DeadReckoning(name="dr", **_arguments(tmp_path)).model.predict(window, verbose=0)[0]

    distances = 12 * 1.852 * np.array([5, 10, 15]) / 60
    np.testing.assert_allclose(forecast[:, 0], distances * math.sin(math.radians(30)), rtol=1e-5)
    np.testing.assert_allclose(forecast[:, 1], distances * math.cos(math.radians(30)), rtol=1e-5)


def test_dead_reckoning_needs_speed_and_course(tmp_path):
    with pytest.raises(ValueError, match="needs the features"):
        DeadReckoning(**_arguments(tmp_path, features=["ml_speed"]))


def test_dead_reckoning_with_a_fixed_gain_has_nothing_to_train(tmp_path):
    assert DeadReckoning(name="dr", fixed_gain=True, **_arguments(tmp_path)).model.trainable_weights == []
    assert len(DeadReckoning(name="dr-gain", **_arguments(tmp_path)).model.trainable_weights) == 1


def test_a_probabilistic_dead_reckoning_keeps_its_means(tmp_path):
    window = np.random.default_rng(3).random((2, 6, len(FEATURES))).astype("float32")

    point = DeadReckoning(name="dr", **_arguments(tmp_path))
    probabilistic = DeadReckoning(name="pdr", probabilistic=True, **_arguments(tmp_path))

    assert point.loss_function is None
    np.testing.assert_allclose(probabilistic.model.predict(window, verbose=0)[..., :2],
                               point.model.predict(window, verbose=0), rtol=1e-5)


@pytest.mark.parametrize("body", ["lstm", "baseline", "transformer"])
def test_dead_reckoning_corrected_starts_as_dead_reckoning(tmp_path, body):
    window = np.random.default_rng(1).random((3, 6, len(FEATURES))).astype("float32")
    reckoning = DeadReckoning(name="dr", **_arguments(tmp_path)).model.predict(window, verbose=0)

    corrected = DeadReckoningCorrected(name=f"drc-{body}", body=body, units=8, **_arguments(tmp_path))

    np.testing.assert_allclose(corrected.model.predict(window, verbose=0), reckoning, rtol=1e-5, atol=1e-6)
    # the correction is trainable, dead reckoning's gain as well
    assert len(corrected.model.trainable_weights) > 1


def test_dead_reckoning_corrected_rejects_an_unknown_body(tmp_path):
    with pytest.raises(ValueError, match="body must be one of"):
        DeadReckoningCorrected(body="gru", **_arguments(tmp_path))


def test_dead_reckoning_group_heads_start_as_dead_reckoning(tmp_path):
    features = [*FEATURES, *GROUPS]
    window = _grouped_windows(features, np.random.default_rng(1))
    arguments = _arguments(tmp_path, features=features, fixed_gain=True)
    reckoning = DeadReckoning(name="dr", **arguments).model.predict(window, verbose=0)

    model = DeadReckoningGroupHeads(name="drg", groups=GROUPS, units=8, **arguments)

    np.testing.assert_allclose(model.model.predict(window, verbose=0), reckoning, rtol=1e-5, atol=1e-6)


def test_a_window_is_corrected_by_its_own_group_head_only(tmp_path):
    features = [*FEATURES, *GROUPS]
    window = _grouped_windows(features, np.random.default_rng(2))
    model = DeadReckoningGroupHeads(name="drg", groups=GROUPS, units=8,
                                    **_arguments(tmp_path, features=features, fixed_gain=True))
    heads = model.model.get_layer("group_heads")
    kernel, bias = heads.get_weights()

    # a bias of the fishing head only: (groups, steps, targets) flattened
    shifted = np.zeros((len(GROUPS), 3, 2), dtype="float32")
    shifted[1] = 1.0
    before = model.model.predict(window, verbose=0)
    heads.set_weights([kernel, bias + shifted.reshape(-1)])
    after = model.model.predict(window, verbose=0)

    np.testing.assert_allclose(after - before, shifted, atol=1e-5)


def test_dead_reckoning_group_heads_round_trip(tmp_path):
    features = [*FEATURES, *GROUPS]
    window = _grouped_windows(features, np.random.default_rng(3))
    model = DeadReckoningGroupHeads(name="drg", groups=GROUPS, units=8, probabilistic=True,
                                    **_arguments(tmp_path, features=features))
    heads = model.model.get_layer("group_heads")
    heads.set_weights([w + 0.01 for w in heads.get_weights()])

    path = tmp_path / "drg.keras"
    model.model.save(path)
    loaded = keras.models.load_model(path)

    np.testing.assert_allclose(loaded.predict(window, verbose=0), model.model.predict(window, verbose=0), rtol=1e-5)


def test_dead_reckoning_group_heads_need_their_groups_among_the_features(tmp_path):
    with pytest.raises(ValueError, match="needs groups among the features"):
        DeadReckoningGroupHeads(groups=["ml_vessel_group_cargo"], **_arguments(tmp_path))


def _on_course(degrees: float, rng: np.random.Generator) -> np.ndarray:
    """A random window whose last step is on the given course."""
    window = rng.random((1, 6, len(FEATURES))).astype("float32")
    window[0, -1, FEATURES.index("ml_cog_sin")] = math.sin(math.radians(degrees))
    window[0, -1, FEATURES.index("ml_cog_cos")] = math.cos(math.radians(degrees))
    return window


@pytest.mark.parametrize("degrees", [0.0, 90.0, 225.0])
def test_a_correction_in_the_course_frame_is_along_and_across_the_course(tmp_path, degrees):
    model = DeadReckoningCorrected(name="drc", body="baseline", units=8, correction_frame="course",
                                   **_arguments(tmp_path, fixed_gain=True))
    window = _on_course(degrees, np.random.default_rng(4))
    before = model.model.predict(window, verbose=0)

    # 1 km ahead and 0.5 km to starboard at every step
    correction = model.model.get_layer("correction")
    kernel, bias = correction.get_weights()
    correction.set_weights([kernel, bias + np.tile([1.0, 0.5], 3).astype("float32")])
    shift = model.model.predict(window, verbose=0) - before

    course, starboard = math.radians(degrees), math.radians(degrees + 90)
    expected = [math.sin(course) + 0.5 * math.sin(starboard), math.cos(course) + 0.5 * math.cos(starboard)]
    np.testing.assert_allclose(shift[0], np.tile(expected, (3, 1)), atol=1e-5)


def test_the_course_frame_starts_as_dead_reckoning_and_round_trips(tmp_path):
    features = [*FEATURES, *GROUPS]
    window = _grouped_windows(features, np.random.default_rng(5))
    arguments = _arguments(tmp_path, features=features, fixed_gain=True)
    reckoning = DeadReckoning(name="dr", **arguments).model.predict(window, verbose=0)
    model = DeadReckoningGroupHeads(name="drg", groups=GROUPS, units=8, correction_frame="course", **arguments)

    np.testing.assert_allclose(model.model.predict(window, verbose=0), reckoning, rtol=1e-5, atol=1e-6)

    heads = model.model.get_layer("group_heads")
    heads.set_weights([w + 0.01 for w in heads.get_weights()])
    path = tmp_path / "drg.keras"
    model.model.save(path)
    loaded = keras.models.load_model(path)
    np.testing.assert_allclose(loaded.predict(window, verbose=0), model.model.predict(window, verbose=0), rtol=1e-5)

    with pytest.raises(ValueError, match="correction_frame must be one of"):
        DeadReckoningCorrected(correction_frame="north_up", **_arguments(tmp_path))
