import math

import numpy as np
import pytest

from damast.ml.models.sequence import Baseline, LSTMModel, TransformerModel

FEATURES = ["a", "b", "c"]
TARGETS = ["east", "north"]


@pytest.mark.parametrize("model_class", [Baseline, LSTMModel, TransformerModel])
def test_a_sequence_model_classifies_or_forecasts(tmp_path, model_class):
    window = np.random.default_rng(0).random((2, 6, len(FEATURES))).astype("float32")

    classifier = model_class(features=FEATURES, targets=["x", "y", "z"], timeline_length=6, output_dir=tmp_path,
                             name="c", units=8)
    forecaster = model_class(features=FEATURES, targets=TARGETS, timeline_length=6, output_dir=tmp_path, name="f",
                             forecast_length=3, units=8)

    probabilities = classifier.model.predict(window, verbose=0)
    assert probabilities.shape == (2, 3)
    assert probabilities.sum(axis=1) == pytest.approx([1.0, 1.0], abs=1e-5)
    assert forecaster.model.predict(window, verbose=0).shape == (2, 3, 2)


@pytest.mark.parametrize("model_class", [Baseline, LSTMModel, TransformerModel])
def test_a_probabilistic_forecast_has_a_non_decreasing_log_variance_per_step(tmp_path, model_class):
    window = np.random.default_rng(2).random((4, 6, len(FEATURES))).astype("float32")

    model = model_class(features=FEATURES, targets=TARGETS, timeline_length=6, output_dir=tmp_path, name="p",
                        forecast_length=3, units=8, probabilistic=True)

    forecast = model.model.predict(window, verbose=0)
    assert forecast.shape == (4, 3, 2 * len(TARGETS))

    # untrained, the same for every window: log-variance 0, growing by softplus(0) per step
    expected = np.cumsum([0.0, math.log(2), math.log(2)])[None, :, None]
    np.testing.assert_allclose(forecast[..., len(TARGETS):], np.broadcast_to(expected, (4, 3, len(TARGETS))),
                               atol=1e-5)
    assert model.loss_function == "damast>GaussianNLL"


def test_only_a_forecast_can_be_probabilistic(tmp_path):
    with pytest.raises(ValueError, match="only a forecast can be probabilistic"):
        Baseline(features=FEATURES, targets=["x", "y"], timeline_length=4, output_dir=tmp_path, probabilistic=True)
