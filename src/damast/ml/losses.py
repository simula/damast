"""
Keras losses for training forecast models.
"""
from __future__ import annotations

import math

import numpy as np

from damast.ml import keras

__all__ = [
    "GaussianNLL",
]


@keras.saving.register_keras_serializable(package="damast")
class GaussianNLL(keras.losses.Loss):
    r"""
    Negative log-likelihood of a normal distribution per target - a forecast with its uncertainty.

    A model trained with it forecasts, for every target, a mean :math:`\mu` and the logarithm of a variance
    :math:`\log \sigma^2`: its output has twice the targets per forecast step, the means first, then the
    log-variances in the same order. The loss per value is

    .. math::

        \frac{1}{2} \left( \log 2\pi + \log \sigma^2 + \frac{(y - \mu)^2}{\sigma^2} \right)

    so that a model is penalised both for a wrong mean and for an uncertainty that does not match its
    errors. The targets are taken as independent. A training gives it by its registered name,
    ``loss_function="damast>GaussianNLL"``; an evaluation on fixed windows then also reports
    :meth:`damast.ml.evaluation.GaussianMetrics.compute`.

    :param min_log_variance: Lower bound of the log-variance, so that a near-zero variance cannot make the
        loss explode
    :param max_log_variance: Upper bound of the log-variance
    """

    def __init__(self, min_log_variance: float = -10.0, max_log_variance: float = 10.0,
                 name: str = "gaussian_nll", **kwargs):
        super().__init__(name=name, **kwargs)
        self.min_log_variance = min_log_variance
        self.max_log_variance = max_log_variance

    def split(self, y_pred, targets: int):
        """
        The means and the log-variances of a model's output - the log-variances bounded as in the loss.

        :param y_pred: The output, the means and then the log-variances along the last axis
        :param targets: The number of targets
        :return: The means and the log-variances, as tensors or arrays as given
        """
        mean, log_variance = y_pred[..., :targets], y_pred[..., targets:]
        clip = np.clip if isinstance(y_pred, np.ndarray) else keras.ops.clip

        return mean, clip(log_variance, self.min_log_variance, self.max_log_variance)

    def call(self, y_true, y_pred):
        mean, log_variance = self.split(y_pred, keras.ops.shape(y_true)[-1])

        return 0.5 * keras.ops.mean(math.log(2 * math.pi) + log_variance
                                    + (y_true - mean) ** 2 / keras.ops.exp(log_variance), axis=-1)

    def get_config(self):
        return {
            **super().get_config(),
            "min_log_variance": self.min_log_variance,
            "max_log_variance": self.max_log_variance,
        }
