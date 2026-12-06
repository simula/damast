import numpy as np
import pytest

from damast.ml import keras
from damast.ml.losses import GaussianNLL


def test_the_loss_is_the_negative_log_likelihood_of_a_normal_distribution():
    y_true = np.array([[[1.0, -1.0]]], dtype=np.float32)
    # means (0, 0), log-variances (0, log 4)
    y_pred = np.array([[[0.0, 0.0, 0.0, np.log(4.0)]]], dtype=np.float32)

    loss = float(keras.ops.convert_to_numpy(GaussianNLL()(y_true, y_pred)))

    expected = np.mean([0.5 * (np.log(2 * np.pi) + 0 + 1.0), 0.5 * (np.log(2 * np.pi) + np.log(4.0) + 1 / 4)])
    assert loss == pytest.approx(expected, rel=1e-5)


def test_the_log_variance_is_bounded():
    y = np.zeros((1, 1, 1), dtype=np.float32)

    loss = GaussianNLL(min_log_variance=-2.0)(y, np.array([[[0.0, -100.0]]], dtype=np.float32))

    assert float(keras.ops.convert_to_numpy(loss)) == pytest.approx(0.5 * (np.log(2 * np.pi) - 2.0), rel=1e-5)


def test_an_output_splits_into_means_and_bounded_log_variances():
    y_pred = np.array([[[1.0, 2.0, -100.0, 0.5]]])

    mean, log_variance = GaussianNLL(min_log_variance=-2.0).split(y_pred, targets=2)

    assert isinstance(log_variance, np.ndarray)
    assert mean.tolist() == [[[1.0, 2.0]]]
    assert log_variance.tolist() == [[[-2.0, 0.5]]]


def test_a_model_learns_the_spread_of_its_targets():
    rng = np.random.default_rng(0)
    X = np.ones((512, 1), dtype=np.float32)
    y = rng.normal(loc=3.0, scale=2.0, size=(512, 1)).astype(np.float32)
    model = keras.Sequential([keras.Input((1,)), keras.layers.Dense(2)])
    model.compile(optimizer=keras.optimizers.Adam(0.05), loss=GaussianNLL())

    model.fit(X, y, epochs=300, batch_size=512, verbose=0)

    mean, log_variance = keras.ops.convert_to_numpy(model(X[:1]))[0]
    assert mean == pytest.approx(3.0, abs=0.3)
    assert np.exp(log_variance / 2) == pytest.approx(2.0, abs=0.3)


def test_the_loss_is_found_by_its_registered_name():
    assert keras.saving.get_registered_object("damast>GaussianNLL") is GaussianNLL
