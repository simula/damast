import numpy as np
import polars as pl
import pytest

from damast.ml.evaluation import (
    ClassificationMetrics,
    ForecastMetrics,
    GaussianMetrics,
    PairedComparison,
)


def test_classification_metrics_from_a_hand_counted_confusion_matrix():
    classes = ["cargo", "fishing", "tanker"]
    # true:      cargo x3,      fishing x2, tanker x1
    y_true = [0, 0, 0, 1, 1, 2]
    y_pred = [0, 0, 1, 1, 0, 1]

    metrics = ClassificationMetrics.compute(y_true, y_pred, classes)

    assert metrics["confusion_matrix"] == [[2, 1, 0], [1, 1, 0], [0, 1, 0]]
    assert metrics["windows"] == 6
    assert metrics["accuracy"] == pytest.approx(3 / 6)
    cargo, fishing, tanker = (metrics["per_class"][c] for c in classes)
    assert (cargo["precision"], cargo["recall"], cargo["support"]) == (pytest.approx(2 / 3), pytest.approx(2 / 3), 3)
    assert (fishing["precision"], fishing["recall"]) == (pytest.approx(1 / 3), pytest.approx(1 / 2))
    # never predicted: no precision, and so no F1 - it still counts in the macro average
    assert tanker == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1}
    assert metrics["balanced_accuracy"] == pytest.approx((2 / 3 + 1 / 2 + 0) / 3)
    fishing_f1 = 2 * (1 / 3) * (1 / 2) / (1 / 3 + 1 / 2)
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + fishing_f1 + 0) / 3)


def test_balanced_accuracy_leaves_out_classes_not_present():
    metrics = ClassificationMetrics.compute([0, 0, 1], [0, 0, 1], ["a", "b", "c"])

    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["per_class"]["c"]["support"] == 0


def test_forecast_metrics_per_step():
    # two windows, two steps, east/north in km: errors of (3, 4) -> 5 km and (0, 0) -> 0 km at step 1
    y_true = np.zeros((2, 2, 2))
    y_pred = np.array([[[3.0, 4.0], [1.0, 0.0]],
                       [[0.0, 0.0], [0.0, 1.0]]])

    metrics = ForecastMetrics.compute(y_true, y_pred, targets=["east", "north"])

    first, second = metrics["steps"]
    assert first["euclidean"] == {"mean": 2.5, "median": 2.5, "p90": pytest.approx(4.5), "max": 5.0}
    assert first["mae"] == {"east": 1.5, "north": 2.0}
    assert first["rmse"]["east"] == pytest.approx(np.sqrt(4.5))
    assert second["euclidean"]["mean"] == 1.0
    assert metrics["windows"] == 2


def test_forecast_metrics_reject_mismatching_shapes():
    with pytest.raises(ValueError, match="expected two arrays"):
        ForecastMetrics.compute(np.zeros((2, 1, 2)), np.zeros((2, 2)), targets=["a", "b"])


def test_forecast_metrics_of_no_window():
    assert ForecastMetrics.compute(np.zeros((0, 2, 2)), np.zeros((0, 2, 2)), ["a", "b"])["steps"] == []


def test_forecast_metrics_average_and_final_displacement_error():
    y_true = np.zeros((2, 2, 2))
    y_pred = np.array([[[3.0, 4.0], [1.0, 0.0]],
                       [[0.0, 0.0], [0.0, 1.0]]])

    metrics = ForecastMetrics.compute(y_true, y_pred, targets=["east", "north"], step_duration=30.0)

    assert metrics["ade"] == pytest.approx((5 + 1 + 0 + 1) / 4)
    assert metrics["fde"] == pytest.approx(1.0)
    assert [step["time"] for step in metrics["steps"]] == [30.0, 60.0]
    assert "time" not in ForecastMetrics.compute(y_true, y_pred, targets=["east", "north"])["steps"][0]


def _results(*ades_and_steps):
    """Results of models with an ade, fde and a mean error per step."""
    return {name: {"metrics": {"ade": ade, "fde": fde, "steps": [{"euclidean": {"mean": m}} for m in steps]}}
            for name, ade, fde, steps in ades_and_steps}


def test_skill_is_relative_to_the_reference():
    results = _results(("reference", 2.0, 4.0, [1.0, 4.0]), ("model", 1.0, 5.0, [1.0, 2.0]),
                       ("perfect", 0.0, 0.0, [0.0, 0.0]))

    skill = ForecastMetrics.skill_scores(results, reference="reference")

    assert skill["model"] == {"ade": 0.5, "fde": -0.25, "steps": [0.0, 0.5]}
    assert skill["perfect"] == {"ade": 1.0, "fde": 1.0, "steps": [1.0, 1.0]}
    assert skill["reference"]["ade"] == 0.0


def test_skill_without_a_reference_error_is_undefined():
    results = _results(("reference", 0.0, 0.0, [0.0]), ("model", 1.0, 1.0, [1.0]))
    skill = ForecastMetrics.skill_scores(results, "reference")

    assert skill["model"] == {"ade": None, "fde": None, "steps": [None]}
    with pytest.raises(KeyError, match="no reference model 'other'"):
        ForecastMetrics.skill_scores(_results(("model", 1.0, 1.0, [1.0])), "other")


def test_forecast_metrics_per_group_of_windows():
    # two steps of (east, north); slow windows are forecast exactly, fast ones 1 km off at each step
    predictions = pl.DataFrame({
        "last_speed": [1.0, 2.0, 20.0, None],
        **{f"true_{t}_{k}": [0.0] * 4 for t in ("east", "north") for k in (1, 2)},
        **{f"predicted_{t}_{k}": [0.0, 0.0, 1.0 if t == "east" else 0.0, 5.0]
           for t in ("east", "north") for k in (1, 2)},
    })

    metrics = ForecastMetrics.grouped(predictions, ["east", "north"],
                                       by=pl.when(pl.col("last_speed") < 10).then(pl.lit("slow"))
                                       .when(pl.col("last_speed") >= 10).then(pl.lit("fast")),
                                       step_duration=60.0)

    assert list(metrics) == ["fast", "slow"]
    assert (metrics["slow"]["windows"], metrics["slow"]["ade"]) == (2, 0.0)
    assert (metrics["fast"]["windows"], metrics["fast"]["fde"]) == (1, 1.0)
    assert metrics["fast"]["steps"][1]["time"] == 120.0


def test_gaussian_metrics_of_an_exact_forecast():
    y = np.zeros((2, 1, 1))

    metrics = GaussianMetrics.compute(y, y, np.zeros_like(y), targets=["x"])

    assert metrics["nll"]["x"] == pytest.approx(0.5 * np.log(2 * np.pi))
    assert metrics["coverage_50"]["x"] == metrics["coverage_90"]["x"] == 1.0
    assert metrics["crps"]["x"] == pytest.approx((np.sqrt(2) - 1) / np.sqrt(np.pi))
    assert metrics["std"]["x"] == 1.0


def test_gaussian_metrics_of_a_calibrated_forecast():
    rng = np.random.default_rng(0)
    std = 2.0
    mean = rng.normal(size=(20_000, 1, 2))
    y_true = mean + rng.normal(scale=std, size=mean.shape)

    metrics = GaussianMetrics.compute(y_true, mean, np.full(mean.shape, np.log(std ** 2)), targets=["a", "b"])

    assert metrics["coverage_50"]["a"] == pytest.approx(0.5, abs=0.02)
    assert metrics["coverage_90"]["b"] == pytest.approx(0.9, abs=0.02)
    # the CRPS of a calibrated normal forecast is std / sqrt(pi)
    assert metrics["crps"]["a"] == pytest.approx(std / np.sqrt(np.pi), rel=0.03)


def _predictions(errors_east: list[float], order: list[int] | None = None) -> pl.DataFrame:
    """Predictions of one step, east and north, off by ``errors_east`` km to the east - in ``order``."""
    frame = pl.DataFrame({
        "mmsi": list(range(len(errors_east))),
        "window_start": [0] * len(errors_east),
        "true_east_1": [0.0] * len(errors_east),
        "true_north_1": [0.0] * len(errors_east),
        "predicted_east_1": errors_east,
        "predicted_north_1": [0.0] * len(errors_east),
        "turn_deg": [5.0, 60.0] * (len(errors_east) // 2),
    })
    return frame if order is None else frame[order]


def test_a_paired_comparison_gives_the_gain_per_stratum_with_its_interval():
    reference = _predictions([2.0, 4.0] * 50)
    # the other halves the error of the turning windows only - and holds the windows in another order
    other = _predictions([2.0, 2.0] * 50, order=list(reversed(range(100))))
    key = ["mmsi", "window_start"]

    result = PairedComparison(reference, other, targets=["east", "north"], key=key).compare(
        strata={"turning": pl.col("turn_deg") >= 45, "none": pl.col("turn_deg") > 90})

    assert list(result) == ["all", "turning"]
    assert result["turning"]["windows"] == 50
    assert result["turning"]["gain"] == pytest.approx(0.5)
    assert result["turning"]["gain_interval"] == pytest.approx([0.5, 0.5])
    assert result["all"]["gain"] == pytest.approx(1 - 2.0 / 3.0)
    assert result["all"]["better"] == pytest.approx(0.5)

    same = PairedComparison(reference, reference, targets=["east", "north"], key=key).compare()
    assert same["all"]["gain"] == 0.0 and same["all"]["gain_interval"] == [0.0, 0.0]

    with pytest.raises(ValueError, match="the windows differ"):
        PairedComparison(reference, other.with_columns(pl.col("mmsi") + 1), targets=["east", "north"], key=key)


def test_a_paired_comparison_interval_covers_a_noisy_gain():
    rng = np.random.default_rng(1)
    reference = rng.exponential(1.0, 2000)
    other = reference * 0.9 + rng.normal(0, 0.05, 2000).clip(-0.05, 0.05)

    result = PairedComparison.stratum(reference, other, resamples=500, seed=0)

    low, high = result["gain_interval"]
    assert low < result["gain"] < high
    assert low > 0.05 and high < 0.15
