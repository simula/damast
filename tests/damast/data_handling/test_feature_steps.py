import math

import numpy as np
import polars as pl
import pytest

from damast.core.dataframe import AnnotatedDataFrame
from damast.core.dataprocessing import DataProcessingPipeline
from damast.data_handling.transformers import AngleComponents, GroupMode, Indicator, Lag, OneHot, Ratio, Rescale


def _run(tmp_path, frame: pl.DataFrame, step, **name_mappings) -> pl.DataFrame:
    adf = AnnotatedDataFrame(frame, AnnotatedDataFrame.infer_annotation(frame.lazy()))
    pipeline = DataProcessingPipeline(name="step", base_dir=tmp_path).add("step", step, name_mappings=name_mappings)
    return pipeline.transform(df=adf).collect()


def test_rescale_clips_and_divides_into_a_new_column(tmp_path):
    out = _run(tmp_path, pl.DataFrame({"x": [-5.0, 50.0, 150.0, None]}), Rescale(0, 100, 50), x="x", out="y")

    assert out["y"].to_list() == [0.0, 1.0, 2.0, None]
    assert out["x"].to_list() == [-5.0, 50.0, 150.0, None]


def test_rescale_without_bounds_only_divides(tmp_path):
    out = _run(tmp_path, pl.DataFrame({"x": [1, 4]}), Rescale(divisor=4), x="x", out="y")

    assert out.schema["y"] == pl.Float64
    assert out["y"].to_list() == [0.25, 1.0]


def test_rescale_rejects_a_divisor_of_zero():
    with pytest.raises(ValueError, match="must not be 0"):
        Rescale(divisor=0)


def test_lag_looks_back_within_a_group_only(tmp_path):
    frame = pl.DataFrame({"g": [2, 1, 1, 2, 1], "t": [1, 3, 1, 0, 2], "x": [20.0, 13.0, 11.0, 10.0, 12.0]})

    out = _run(tmp_path, frame, Lag(1), group="g", sort="t", x="x", out="previous")

    assert out.select("g", "x", "previous").rows() == [
        (1, 11.0, None), (1, 12.0, 11.0), (1, 13.0, 12.0), (2, 10.0, None), (2, 20.0, 10.0)]


def test_ratio_divides_two_columns(tmp_path):
    out = _run(tmp_path, pl.DataFrame({"a": [1.0, 1.0, 0.0], "b": [4.0, 0.0, 0.0]}), Ratio(), x="a", y="b", out="r")

    assert out["r"][0] == 0.25 and math.isinf(out["r"][1]) and math.isnan(out["r"][2])


@pytest.mark.parametrize("operator, value, missing, expected", [
    ("==", 5, 0.0, [1.0, 0.0, 0.0, 0.0]),
    ("in", [9, 10, 11], 0.0, [0.0, 1.0, 0.0, 0.0]),
    ("not in", list(range(15)), 1.0, [0.0, 0.0, 1.0, 1.0]),
])
def test_indicator_marks_a_comparison(tmp_path, operator, value, missing, expected):
    frame = pl.DataFrame({"s": [5, 10, 20, None]}, schema={"s": pl.Int64})

    out = _run(tmp_path, frame, Indicator(operator, value, missing=missing), x="s", out="mark")

    assert out["mark"].to_list() == expected
    assert len(out) == 4


def test_indicator_rejects_an_unknown_operator():
    with pytest.raises(ValueError, match="unknown operator"):
        Indicator("~", 1)


def test_angle_components_are_zero_outside_the_valid_range(tmp_path):
    frame = pl.DataFrame({"cog": [90.0, 0.0, 360.0, -1.0, None]})

    out = _run(tmp_path, frame, AngleComponents(unit="deg", lower=0, upper=360), x="cog", sin="s", cos="c")

    np.testing.assert_allclose(out["s"].to_numpy(), [1.0, 0.0, 0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(out["c"].to_numpy(), [0.0, 1.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_angle_components_take_radians(tmp_path):
    out = _run(tmp_path, pl.DataFrame({"a": [math.pi / 2]}), AngleComponents(), x="a", sin="s", cos="c")

    assert out["s"][0] == pytest.approx(1.0)
    assert out["c"][0] == pytest.approx(0.0, abs=1e-12)


def test_one_hot_encodes_a_column_in_one_step(tmp_path):
    frame = pl.DataFrame({"s": [0, 1, 9, 14, 15, None]}, schema={"s": pl.Int64})
    step = OneHot({"0": [0], "1": [1], "other": list(range(9, 15))}, unmatched=True)

    out = _run(tmp_path, frame, step, x="s")

    assert out.columns == ["s", "s_0", "s_1", "s_other", "s_unmatched"]
    assert out.select(pl.exclude("s")).rows() == [(1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0),
                                                   (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)]
    assert set(out.select(pl.exclude("s")).schema.values()) == {pl.Float64}


def test_one_hot_without_unmatched_leaves_other_values_all_zero(tmp_path):
    out = _run(tmp_path, pl.DataFrame({"s": ["a", "c", None]}), OneHot({"a": ["a"], "b": ["b"]}), x="s")

    assert out.columns == ["s", "s_a", "s_b"]
    assert out.select("s_a", "s_b").rows() == [(1.0, 0.0), (0.0, 0.0), (0.0, 0.0)]


def test_one_hot_columns_follow_the_mapped_input_and_are_renamed_by_their_pattern(tmp_path):
    frame = pl.DataFrame({"s": [0, 7]}, schema={"s": pl.Int64})
    mappings = {"x": "s", "{{x}}_unmatched": "s_undefined"}

    out = _run(tmp_path, frame, OneHot({"zero": [0]}, unmatched=True), **mappings)

    assert out.columns == ["s", "s_zero", "s_undefined"]
    assert out.select("s_zero", "s_undefined").rows() == [(1.0, 0.0), (0.0, 1.0)]


def test_a_one_hot_pipeline_saves_and_loads_with_its_columns(tmp_path):
    frame = pl.DataFrame({"s": [0, 3, None]}, schema={"s": pl.Int64})
    adf = AnnotatedDataFrame(frame, AnnotatedDataFrame.infer_annotation(frame.lazy()))
    pipeline = DataProcessingPipeline(name="one_hot", base_dir=tmp_path) \
        .add("status", OneHot({"0": [0]}, unmatched=True), name_mappings={"x": "s", "{{x}}_0": "status_0"})
    pipeline.save(tmp_path)

    loaded = DataProcessingPipeline.load(tmp_path / "one_hot.damast.ppl")

    assert loaded.transform(df=adf).collect().equals(pipeline.transform(df=adf).collect())


@pytest.mark.parametrize("categories, unmatched, error", [
    ({"a": [1, 2], "b": [2]}, False, "a value belongs to two categories"),
    ({"unmatched": [1]}, True, "a category is named 'unmatched'"),
])
def test_one_hot_rejects_ambiguous_categories(categories, unmatched, error):
    with pytest.raises(ValueError, match=error):
        OneHot(categories, unmatched=unmatched)


def test_group_mode_is_the_most_common_value_of_each_group(tmp_path):
    frame = pl.DataFrame({
        "g": [1, 1, 1, 1, 2, 2, 3, 3, 4],
        "x": [70, 70, 30, None, 0, 0, 60, 80, None],
    })

    out = _run(tmp_path, frame, GroupMode(), group="g", x="x", out="mode")

    # nulls do not count, a tie goes to the smallest value, a group of nulls has none
    assert out["mode"].to_list() == [70, 70, 70, 70, 0, 0, 60, 60, None]
    assert out["x"].to_list() == frame["x"].to_list()


def test_group_mode_takes_the_unavailable_value_only_without_another(tmp_path):
    frame = pl.DataFrame({"g": [1, 1, 1, 2, 2], "x": [0, 0, 70, 0, 0]})

    out = _run(tmp_path, frame, GroupMode(unavailable=0), group="g", x="x", out="mode")

    assert out["mode"].to_list() == [70, 70, 70, 0, 0]
