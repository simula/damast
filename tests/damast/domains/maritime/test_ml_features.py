import datetime
import math

import numpy as np
import polars as pl
import pytest
from astropy import units

from damast.core.dataframe import AnnotatedDataFrame
from damast.core.dataprocessing import DataProcessingPipeline
from damast.domains.maritime.math.spatial import EARTH_RADIUS_IN_KM, haversine_distance, offset_position
from damast.domains.maritime.transformers.features import (
    MOTION_FEATURES,
    NAV_STATUS_FEATURES,
    KinematicFeatures,
    TrackCoordinates,
)

START = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
KM_PER_DEGREE = math.pi / 180 * EARTH_RADIUS_IN_KM


def _adf(df: pl.DataFrame) -> AnnotatedDataFrame:
    metadata = AnnotatedDataFrame.infer_annotation(df.lazy())
    for column in ("latitude", "longitude"):
        if column in df.columns:
            metadata[column].unit = units.deg
    return AnnotatedDataFrame(df, metadata)


def _kinematics(tmp_path, **columns) -> pl.DataFrame:
    n = len(columns["sog"])
    defaults = {"mmsi": [1] * n, "timestamp": [START + datetime.timedelta(seconds=60 * i) for i in range(n)],
                "cog": [90.0] * n, "nav_status": [0] * n, "delta_time": [60.0] * n,
                "delta_distance": [0.3] * n, "speed": [18.0] * n, "delta_heading": [0.0] * n}
    frame = pl.DataFrame({**defaults, **columns},
                         schema_overrides={"sog": pl.Float64, "cog": pl.Float64, "nav_status": pl.Int64})
    pipeline = DataProcessingPipeline(name="features", base_dir=tmp_path).add(
        "kinematic", KinematicFeatures(max_gap_s=300.0), name_mappings={"group": "mmsi", "sort": "timestamp"})
    return pipeline.transform(df=_adf(frame)).collect()


def test_kinematic_features_are_floats_without_gaps(tmp_path):
    out = _kinematics(tmp_path, sog=[10.0, 10.0, 10.0])

    for name in MOTION_FEATURES + NAV_STATUS_FEATURES:
        assert out.schema[name] == pl.Float64
        assert out[name].null_count() == 0
    assert out["ml_sog"].to_list() == pytest.approx([1 / 3] * 3)
    assert out["ml_speed"].to_list() == pytest.approx([18 / 50] * 3)


def test_the_change_of_bearing_only_depends_on_earlier_positions(tmp_path):
    # Heading's bearing of a row points to the next position, so its change is taken one row later
    out = _kinematics(tmp_path, sog=[10.0] * 4, delta_heading=[0.1, 0.2, 0.3, 0.4])

    assert out["ml_delta_heading"].to_list() == pytest.approx([0.0, 0.1 / math.pi, 0.2 / math.pi, 0.3 / math.pi])


def test_a_turn_across_south_is_wrapped(tmp_path):
    out = _kinematics(tmp_path, sog=[10.0] * 3, delta_heading=[0.0, math.radians(358), 0.0])

    assert out["ml_delta_heading"][2] == pytest.approx(math.radians(-2) / math.pi)


@pytest.mark.parametrize("cog, expected", [(90.0, (1.0, 0.0)), (0.0, (0.0, 1.0)), (360.0, (0.0, 0.0)),
                                           (None, (0.0, 0.0))])
def test_the_course_is_a_sine_and_cosine_or_nothing(tmp_path, cog, expected):
    out = _kinematics(tmp_path, sog=[10.0], cog=[cog])

    assert (out["ml_cog_sin"][0], out["ml_cog_cos"][0]) == pytest.approx(expected, abs=1e-12)


def test_the_status_is_one_hot(tmp_path):
    out = _kinematics(tmp_path, sog=[1.0] * 5, nav_status=[0, 7, 12, 15, None])

    hot = out.select(NAV_STATUS_FEATURES).to_numpy()
    np.testing.assert_array_equal(hot.sum(axis=1), 1.0)
    assert out["ml_nav_status_0"][0] == out["ml_nav_status_7"][1] == 1.0
    assert out["ml_nav_status_other"][2] == 1.0
    assert out["ml_nav_status_undefined"][3] == out["ml_nav_status_undefined"][4] == 1.0


def test_rows_without_a_reported_speed_are_dropped(tmp_path):
    out = _kinematics(tmp_path, sog=[10.0, 102.3, None, 5.0])

    assert out["ml_sog"].to_list() == pytest.approx([1 / 3, 1 / 6])


def test_a_long_gap_is_capped_and_keeps_the_speed(tmp_path):
    out = _kinematics(tmp_path, sog=[10.0, 10.0], delta_time=[60.0, 3000.0], delta_distance=[0.3, 15.0])

    assert out["ml_delta_time"].to_list() == pytest.approx([0.2, 1.0])
    # 15 km in 3000 s, counted over 300 s: 1.5 km, at the same speed
    assert out["ml_delta_distance"].to_list() == pytest.approx([0.3 / 5, 1.5 / 5])


def _track(tmp_path, lat: list[float], lon: list[float]) -> pl.DataFrame:
    frame = pl.DataFrame({"mmsi": [1] * len(lat),
                          "timestamp": [START + datetime.timedelta(minutes=i) for i in range(len(lat))],
                          "latitude": lat, "longitude": lon})
    pipeline = DataProcessingPipeline(name="track", base_dir=tmp_path).add(
        "track", TrackCoordinates(),
        name_mappings={"group": "mmsi", "sort": "timestamp", "lat": "latitude", "lon": "longitude"})
    return pipeline.transform(df=_adf(frame)).collect()


def test_track_coordinates_follow_the_distance_travelled(tmp_path):
    lat = [60.0 + 0.01 * i for i in range(5)]
    lon = [5.0 + 0.02 * i for i in range(5)]

    out = _track(tmp_path, lat, lon)

    travelled = math.hypot(out["track_east_km"][-1], out["track_north_km"][-1])
    assert travelled == pytest.approx(haversine_distance(lat[0], lon[0], lat[-1], lon[-1]), rel=0.005)
    assert out["track_north_km"][-1] == pytest.approx(0.04 * KM_PER_DEGREE)
    assert out["track_east_km"][0] == out["track_north_km"][0] == 0.0


def test_track_coordinates_cross_the_antimeridian_the_short_way(tmp_path):
    out = _track(tmp_path, [0.0, 0.0], [179.99, -179.99])

    assert out["track_east_km"][1] == pytest.approx(0.02 * KM_PER_DEGREE)


def test_offset_position_undoes_a_step_of_the_track(tmp_path):
    lat, lon = [60.0, 60.3], [179.8, -179.6]
    out = _track(tmp_path, lat, lon)

    new_lat, new_lon = offset_position(lat[0], lon[0], out["track_east_km"][1], out["track_north_km"][1])

    assert (new_lat, new_lon) == pytest.approx((lat[1], lon[1]))
