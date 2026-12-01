"""
Metrics for evaluating the predictions of a trained model on a fixed set of windows.

They are computed from the predictions rather than by keras, so that a single deterministic pass yields
the same numbers in every evaluation - on the test groups of an experiment as on another dataset - and
so that they cover what keras' metrics do not, e.g. a confusion matrix or the error per forecast step.
"""
from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import polars as pl
from scipy.special import ndtr

__all__ = [
    "ClassificationMetrics",
    "ForecastMetrics",
    "GaussianMetrics",
    "classification_metrics",
    "forecast_metrics",
]


class ClassificationMetrics:
    """Metrics of a classification, see :meth:`compute`."""

    @classmethod
    def compute(cls, y_true: np.ndarray, y_pred: np.ndarray, classes: list[Any]) -> dict[str, Any]:
        """
        Metrics of a classification, with each window counted once.

        :param y_true: True class index per window
        :param y_pred: Predicted class index per window
        :param classes: The classes, in the order of their index
        :return: ``accuracy``, ``balanced_accuracy`` (mean recall over the classes present), ``macro_f1``
            (mean F1 over all classes), ``per_class`` precision/recall/F1/support, and the
            ``confusion_matrix`` with a row per true and a column per predicted class
        """
        y_true = np.asarray(y_true, dtype=int)
        y_pred = np.asarray(y_pred, dtype=int)
        n = len(classes)
        confusion = np.zeros((n, n), dtype=int)
        np.add.at(confusion, (y_true, y_pred), 1)

        support = confusion.sum(axis=1)
        predicted = confusion.sum(axis=0)
        correct = np.diag(confusion)
        # a class never predicted has no precision, one never present no recall - both count as 0 in F1
        precision = np.divide(correct, predicted, out=np.zeros(n), where=predicted > 0)
        recall = np.divide(correct, support, out=np.zeros(n), where=support > 0)
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(n), where=(precision + recall) > 0)

        total = int(confusion.sum())
        return {
            "classes": [str(c) for c in classes],
            "windows": total,
            "accuracy": float(correct.sum() / total) if total else None,
            "balanced_accuracy": float(recall[support > 0].mean()) if (support > 0).any() else None,
            "macro_f1": float(f1.mean()),
            "per_class": {str(c): {"precision": float(precision[i]), "recall": float(recall[i]),
                                   "f1": float(f1[i]), "support": int(support[i])}
                          for i, c in enumerate(classes)},
            "confusion_matrix": confusion.tolist(),
        }


class ForecastMetrics:
    """
    Metrics of a point forecast: overall and per forecast step (:meth:`compute`), per group of windows
    (:meth:`grouped`), and relative to a reference model (:meth:`skill_scores`).
    """

    @classmethod
    def compute(cls,
                y_true: np.ndarray,
                y_pred: np.ndarray,
                targets: list[str],
                step_duration: float | None = None) -> dict[str, Any]:
        """
        Metrics of a forecast, overall and per forecast step.

        The Euclidean error combines all targets of a step into one distance - meaningful when the targets
        are components of one vector in one unit, e.g. a displacement east and north in km. Its mean over
        all steps is the average displacement error (``ade``), its mean at the last step the final
        displacement error (``fde``).

        :param y_true: True values, of shape :code:`(windows, forecast_length, targets)`
        :param y_pred: Predicted values, of the same shape
        :param targets: Names of the targets
        :param step_duration: If given, the time between two forecast steps - each step then states its
            ``time`` after the end of the input window, in this unit
        :return: ``ade`` and ``fde``, and per step: ``mae`` and ``rmse`` per target, and the ``euclidean``
            error's mean, median, p90 and max
        :raise ValueError: If the arrays are not of the same shape ``(windows, steps, targets)``
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        if y_true.shape != y_pred.shape or y_true.ndim != 3:
            raise ValueError(f"{cls.__name__}.compute: expected two arrays of shape (windows, steps, targets),"
                             f" got {y_true.shape} and {y_pred.shape}")

        if y_true.shape[0] == 0:
            return {"windows": 0, "targets": list(targets), "ade": None, "fde": None, "steps": []}

        error = y_pred - y_true
        euclidean = np.sqrt((error ** 2).sum(axis=2))

        steps = []
        for k in range(y_true.shape[1]):
            step = {"step": k + 1}
            if step_duration is not None:
                step["time"] = float(step_duration * (k + 1))

            step["mae"] = {t: float(np.abs(error[:, k, j]).mean()) for j, t in enumerate(targets)}
            step["rmse"] = {t: float(np.sqrt((error[:, k, j] ** 2).mean())) for j, t in enumerate(targets)}
            step["euclidean"] = {
                "mean": float(euclidean[:, k].mean()),
                "median": float(np.median(euclidean[:, k])),
                "p90": float(np.quantile(euclidean[:, k], 0.9)),
                "max": float(euclidean[:, k].max()),
            }
            steps.append(step)

        return {
            "windows": int(y_true.shape[0]),
            "targets": list(targets),
            "ade": float(euclidean.mean()),
            "fde": float(euclidean[:, -1].mean()),
            "steps": steps,
        }

    @classmethod
    def skill(cls, error: float | None, reference_error: float | None) -> float | None:
        """
        The skill of an error relative to a reference error: ``1 - error / reference_error``.

        :param error: The error of a model
        :param reference_error: The error of the reference
        :return: The skill - None without an error or where the reference has no error
        """
        if error is None or not reference_error:
            return None

        return float(1 - error / reference_error)

    @classmethod
    def skill_scores(cls, results: dict[str, dict[str, Any]], reference: str) -> dict[str, dict[str, Any]]:
        """
        The skill of each model's forecast relative to a reference, e.g. a constant velocity:
        ``1 - error / reference error`` - 1 for a perfect forecast, 0 for one as good as the reference,
        negative for a worse one.

        :param results: Per model ``{"metrics": ForecastMetrics.compute(...)}``, as
            :func:`damast.ml.experiments.Experiment.evaluate_on_windows` returns them
        :param reference: Name of the reference model among ``results``
        :return: Per model the skill of ``ade``, of ``fde`` and of the mean Euclidean error per step - None
            where the reference has no error
        :raise KeyError: If the reference is not among the results
        """
        if reference not in results:
            raise KeyError(f"{cls.__name__}.skill_scores: no reference model '{reference}' among {sorted(results)}")

        ref = results[reference]["metrics"]

        scores = {}
        for name, result in results.items():
            metrics = result["metrics"]
            scores[name] = {
                "ade": cls.skill(metrics["ade"], ref["ade"]),
                "fde": cls.skill(metrics["fde"], ref["fde"]),
                "steps": [cls.skill(step["euclidean"]["mean"], ref_step["euclidean"]["mean"])
                          for step, ref_step in zip(metrics["steps"], ref["steps"])],
            }
        return scores

    @classmethod
    def grouped(cls,
                predictions: pl.DataFrame,
                targets: list[str],
                by: str | pl.Expr,
                step_duration: float | None = None) -> dict[str, dict[str, Any]]:
        """
        The metrics of a forecast per group of windows, e.g. per speed or vessel type - to see where a model
        is good or bad.

        :param predictions: The predictions of an evaluation, with the columns ``true_<target>_<step>`` and
            ``predicted_<target>_<step>`` - see :func:`damast.ml.experiments.Experiment.evaluate_on_windows`.
            Its ``last_<feature>`` columns tell the windows apart, other columns can be joined to it.
        :param targets: Names of the targets
        :param by: Column or expression that gives the group of a window, e.g.
            ``pl.col("last_speed").cut([5, 15])`` - windows without a group (null) are left out
        :param step_duration: If given, the time between two forecast steps, see :meth:`compute`
        :return: Per group, as text, the metrics of :meth:`compute`
        """
        forecast_length = sum(1 for c in predictions.columns if c.startswith(f"true_{targets[0]}_"))

        group = by if isinstance(by, pl.Expr) else pl.col(by)
        frame = (
            predictions
            .with_columns(group.cast(pl.String).alias("__group"))
            .filter(pl.col("__group").is_not_null())
            .sort("__group")
        )

        metrics = {}
        for part in frame.partition_by("__group", maintain_order=True):
            y_true = cls._values(part, "true", targets, forecast_length)
            y_pred = cls._values(part, "predicted", targets, forecast_length)
            metrics[part["__group"][0]] = cls.compute(y_true, y_pred, targets, step_duration=step_duration)
        return metrics

    @classmethod
    def _values(cls, predictions: pl.DataFrame, kind: str, targets: list[str], forecast_length: int) -> np.ndarray:
        """
        The columns ``<kind>_<target>_<step>`` of predictions as an array.

        :param predictions: The predictions, see :meth:`grouped`
        :param kind: ``"true"`` or ``"predicted"``
        :param targets: Names of the targets
        :param forecast_length: Number of forecast steps
        :return: The values, of shape :code:`(windows, forecast_length, targets)`
        """
        return np.stack([predictions.select([f"{kind}_{t}_{k}" for t in targets]).to_numpy()
                         for k in range(1, forecast_length + 1)], axis=1)


class GaussianMetrics:
    """Metrics of a forecast of a normal distribution, see :meth:`compute`."""

    #: Standard normal quantile of the central 50 % interval
    Z_50: ClassVar[float] = 0.6744897501960817

    #: Standard normal quantile of the central 90 % interval
    Z_90: ClassVar[float] = 1.6448536269514722

    @classmethod
    def compute(cls,
                y_true: np.ndarray,
                mean: np.ndarray,
                log_variance: np.ndarray,
                targets: list[str]) -> dict[str, Any]:
        """
        Metrics of a forecast of a normal distribution per target - see :class:`damast.ml.losses.GaussianNLL`.

        :param y_true: True values, of shape :code:`(windows, forecast_length, targets)`
        :param mean: Forecast means, of the same shape
        :param log_variance: Forecast logarithms of the variances, of the same shape
        :param targets: Names of the targets
        :return: Per target: the mean negative log-likelihood (``nll``), the fraction of true values inside
            the central 50 % and 90 % intervals (``coverage_50``, ``coverage_90`` - as close to 0.5 and 0.9 as
            possible for a calibrated forecast), the continuous ranked probability score (``crps``, in the
            unit of the target - lower is better) and the mean standard deviation (``std``)
        """
        y_true, mean, log_variance = (np.asarray(a, dtype=float) for a in (y_true, mean, log_variance))

        std = np.exp(log_variance / 2)
        z = (y_true - mean) / std
        nll = 0.5 * (np.log(2 * np.pi) + log_variance + z ** 2)

        pdf = np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi)
        crps = std * (z * (2 * ndtr(z) - 1) + 2 * pdf - 1 / np.sqrt(np.pi))

        def per_target(values: np.ndarray) -> dict[str, float]:
            return {t: float(values[..., j].mean()) for j, t in enumerate(targets)}

        return {
            "nll": per_target(nll),
            "coverage_50": per_target(np.abs(z) <= cls.Z_50),
            "coverage_90": per_target(np.abs(z) <= cls.Z_90),
            "crps": per_target(crps),
            "std": per_target(std),
        }


#: Kept for existing users, see :meth:`ClassificationMetrics.compute`
classification_metrics = ClassificationMetrics.compute

#: Kept for existing users, see :meth:`ForecastMetrics.compute`
forecast_metrics = ForecastMetrics.compute
