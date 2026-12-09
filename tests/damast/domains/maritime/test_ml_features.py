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
    VESSEL_GROUP_FEATURES,
    VESSEL_GROUPS,
    KinematicFeatures,
    KinematicsPipeline,
    PositionJump,
    TrackCoordinates,
    VesselPositionJump,
)

START = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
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


def _ais_tracks(seed: int = 7) -> pl.DataFrame:
    """Three vessels with the cases KinematicFeatures handles: missing or unavailable speed and course,
    unknown statuses, long gaps, repeated positions."""
    rng = np.random.default_rng(seed)
    rows = []
    for mmsi in (1, 2, 3):
        t, lat, lon = START, 60.0 + mmsi, 179.9 if mmsi == 3 else 5.0
        for i in range(60):
            t += datetime.timedelta(seconds=float(rng.choice([10, 60, 120, 900])))
            if i % 13 != 5:  # now and then the position repeats
                lat += rng.normal(0.002, 0.001)
                lon = (lon + rng.normal(0.003, 0.002) + 180) % 360 - 180
            rows.append({
                "mmsi": mmsi, "timestamp": t, "latitude": lat, "longitude": lon,
                "sog": rng.choice([float(rng.uniform(0, 70)), None, 102.3, float("nan")], p=[0.85, 0.05, 0.05, 0.05]),
                "cog": rng.choice([float(rng.uniform(0, 360)), None, 360.0, -1.0], p=[0.85, 0.05, 0.05, 0.05]),
                "nav_status": rng.choice([0, 1, 5, 7, 8, 9, 12, 14, 15, 20, None]),
            })
    return pl.DataFrame(rows, schema_overrides={"sog": pl.Float64, "cog": pl.Float64, "nav_status": pl.Int64})


def test_the_composed_pipeline_gives_the_inputs_of_kinematic_features(tmp_path):
    kinematics = KinematicsPipeline.kinematics("kinematics", tmp_path).transform(df=_adf(_ais_tracks())).collect()

    reference = DataProcessingPipeline(name="reference", base_dir=tmp_path).add(
        "kinematic", KinematicFeatures(max_gap_s=300.0), name_mappings={"group": "mmsi", "sort": "timestamp"}
    ).transform(df=_adf(kinematics)).collect()
    composed = KinematicsPipeline.features("composed", tmp_path, max_gap_s=300.0).transform(
        df=_adf(kinematics)).collect()

    assert len(composed) == len(reference) > 100
    assert composed.select("mmsi", "timestamp").equals(reference.select("mmsi", "timestamp"))
    for name in MOTION_FEATURES + NAV_STATUS_FEATURES:
        assert composed.schema[name] == pl.Float64, name
        np.testing.assert_array_equal(composed[name].to_numpy(), reference[name].to_numpy(), err_msg=name)


def test_kinematics_and_features_run_as_one_pipeline(tmp_path):
    """The features validate against the kinematics' declared outputs, without a pass in between."""
    pipeline = KinematicsPipeline.kinematics("kinematics", tmp_path).extend(
        KinematicsPipeline.features("features", tmp_path, max_gap_s=300.0))

    in_one = pipeline.transform(df=_adf(_ais_tracks())).collect()

    kinematics = KinematicsPipeline.kinematics("kinematics", tmp_path).transform(df=_adf(_ais_tracks())).collect()
    in_two = KinematicsPipeline.features("features", tmp_path, max_gap_s=300.0).transform(
        df=_adf(kinematics)).collect()

    features = MOTION_FEATURES + NAV_STATUS_FEATURES
    assert in_one.select(features).equals(in_two.select(features))


def test_kinematics_do_not_depend_on_the_order_of_duplicated_positions(tmp_path):
    """A vessel reporting two positions for the same time gives the same kinematics in any input order."""
    tracks = _ais_tracks()
    conflicting = tracks.filter(pl.int_range(pl.len()) % 7 == 3).with_columns(pl.col("latitude") + 0.01)
    with_duplicates = pl.concat([tracks, conflicting, tracks.head(20)])

    results = []
    for seed in range(3):
        shuffled = with_duplicates.sample(fraction=1.0, shuffle=True, seed=seed)
        pipeline = KinematicsPipeline.kinematics(f"kinematics-{seed}", tmp_path)
        results.append(pipeline.transform(df=_adf(shuffled)).collect().sort("mmsi", "timestamp"))

    assert results[0].height > 100
    assert results[0]["delta_time"].min() > 0
    for result in results[1:]:
        assert result.equals(results[0])


def test_the_vessel_groups_take_each_code_once():
    codes = [code for group in VESSEL_GROUPS.values() for code in group]

    assert len(codes) == len(set(codes))
    assert set(range(70, 90)) <= set(VESSEL_GROUPS["cargo"])


def test_each_vessel_is_in_one_group_by_its_most_common_ship_type(tmp_path):
    frame = pl.DataFrame({
        "mmsi": [1, 1, 1, 2, 2, 3, 4],
        "ship_type": [80, 80, 30, 0, 36, None, 0],
    })

    out = KinematicsPipeline.vessel_groups("groups", tmp_path).transform(df=_adf(frame)).collect()
    group = {mmsi: next(f.removeprefix("ml_vessel_group_") for f in VESSEL_GROUP_FEATURES if row[f] == 1.0)
             for mmsi, row in zip(out["mmsi"], out.iter_rows(named=True), strict=True)}

    # a tanker is cargo; 36 (sailing) is no group of its own; no or an unavailable type is 'other'
    assert group == {1: "cargo", 2: "other", 3: "other", 4: "other"}
    assert out.select(VESSEL_GROUP_FEATURES).sum_horizontal().to_list() == [1.0] * frame.height


def test_a_position_jump_needs_an_implausible_speed_over_a_real_distance(tmp_path):
    frame = pl.DataFrame({
        # km/h: 30 kn ~ 56, 50 kn ~ 93
        "speed": [20.0, 400.0, 400.0, 90.0, None],
        "delta_distance": [0.3, 3.0, 0.1, 5.0, None],
    })
    pipeline = DataProcessingPipeline(name="jumps", base_dir=tmp_path).add(
        "jump", PositionJump(max_speed_kn=50.0, min_distance_km=0.5))

    adf = _adf(frame)
    adf.metadata["speed"].unit = units.km / units.h
    adf.metadata["delta_distance"].unit = units.km

    jumps = pipeline.transform(df=adf).collect()["position_jump"].to_list()

    # fast over a real distance; not noise of positions seconds apart, a plausible speed or the first row
    assert jumps == [False, True, False, False, False]


def test_a_position_jump_by_the_speed_of_the_vessel_group(tmp_path):
    # 40 kn ~ 74 km/h: too fast for cargo (35) and fishing (25), not for passenger (45) or others (55)
    frame = pl.DataFrame({
        "speed": [74.0, 74.0, 74.0, 74.0, 120.0],
        "delta_distance": [3.0] * 5,
        "vessel_ship_type": [70, 30, 60, 0, 0],
    })
    adf = _adf(frame)
    adf.metadata["speed"].unit = units.km / units.h
    adf.metadata["delta_distance"].unit = units.km
    pipeline = DataProcessingPipeline(name="jumps", base_dir=tmp_path).add("jump", VesselPositionJump())

    jumps = pipeline.transform(df=adf).collect()["position_jump"].to_list()

    assert jumps == [True, True, False, False, True]
    with pytest.raises(ValueError, match="unknown vessel groups"):
        VesselPositionJump(group_max_speed_kn={"tanker": 30.0})
