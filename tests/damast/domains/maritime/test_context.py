import math

import numpy as np
import polars as pl
import pytest
from astropy import units

from damast.core.data_input import Checksums
from damast.core.dataframe import AnnotatedDataFrame
from damast.domains.maritime.geography import LandMask
from damast.domains.maritime.math.spatial import EARTH_RADIUS_IN_KM
from damast.domains.maritime.transformers import CONTEXT_FEATURES, KinematicsPipeline
from damast.domains.maritime.transformers.context import AnchorageAttraction, CoastLookAhead

BBOX = (54.5, 9.5, 55.5, 12.5)

#: Land north of 55.1 degrees
NORTH_COAST = [[[(9.0, 55.1), (13.0, 55.1), (13.0, 56.0), (9.0, 56.0), (9.0, 55.1)]]]

#: Land north-east of the vessel only
NORTH_EAST_COAST = [[[(11.03, 55.05), (13.0, 55.05), (13.0, 56.0), (11.03, 56.0), (11.03, 55.05)]]]

KM_PER_DEGREE = math.pi / 180 * EARTH_RADIUS_IN_KM

#: 20 kn for 30 minutes
REACH_KM = 20 * 1.852 / 2


def _mask(tmp_path, polygons, name="mask.npz"):
    return LandMask.from_polygons(polygons, bbox=BBOX, resolution_deg=0.005).save(tmp_path / name)


def _vessel(cog, sog=20.0, n=1):
    return [np.full(n, 55.0), np.full(n, 11.0), np.full(n, sog), np.full(n, float(cog))]


def test_a_land_mask_gives_the_distance_to_land(tmp_path):
    mask = LandMask.load(_mask(tmp_path, NORTH_COAST))

    distance = mask.distance_km(np.array([55.0, 55.2, 54.0]), np.array([11.0, 11.0, 11.0]))

    assert distance[0] == pytest.approx(0.1 * KM_PER_DEGREE, abs=0.6)
    assert distance[1] == 0.0
    assert distance[2] == np.inf  # outside the box: no land known


def test_the_coast_ahead_is_reached_in_the_time_it_takes(tmp_path):
    coast = CoastLookAhead(land_masks=[_mask(tmp_path, NORTH_COAST)])

    north = coast.look_ahead(*_vessel(cog=0))
    south = coast.look_ahead(*_vessel(cog=180))
    slow = coast.look_ahead(*_vessel(cog=0, sog=0.0))

    distance, ttc, side, push = (value[0] for value in north)
    assert distance == pytest.approx(0.1 * KM_PER_DEGREE, abs=0.8)
    assert ttc == pytest.approx(distance / REACH_KM)
    assert side == pytest.approx(0.0, abs=0.05)
    assert np.isnan(south[0][0]) and south[1][0] == 1.0
    assert slow[1][0] == 1.0  # no speed, no reach


def test_a_coast_to_starboard_pushes_to_port(tmp_path):
    coast = CoastLookAhead(land_masks=[_mask(tmp_path, NORTH_EAST_COAST)])

    _, ttc, side, push = (value[0] for value in coast.look_ahead(*_vessel(cog=0)))

    assert ttc < 1.0
    assert side < 0  # more room to port
    assert push < 0  # turn to port


def test_an_anchorage_ahead_pulls_and_one_abeam_does_not(tmp_path):
    anchorages = tmp_path / "anchorages.csv"
    pl.DataFrame({"latitude": [55.08, 54.0], "longitude": [11.0, 11.0]}).write_csv(anchorages)
    attraction = AnchorageAttraction(anchorages=anchorages)

    distance, pull, across = (value[0] for value in attraction.pull(*_vessel(cog=0)))
    assert distance == pytest.approx(0.08 * KM_PER_DEGREE, rel=0.01)
    assert pull == pytest.approx(1 - distance / REACH_KM, rel=1e-6)
    assert across == pytest.approx(0.0, abs=1e-6)

    # heading east, the anchorage is abeam to port - outside the cone
    _, pull, across = (value[0] for value in attraction.pull(*_vessel(cog=90)))
    assert pull == 0.0 and across == 0.0


def test_the_context_pipeline_gives_its_features_and_records_its_data(tmp_path):
    mask = _mask(tmp_path, NORTH_COAST)
    anchorages = tmp_path / "anchorages.csv"
    pl.DataFrame({"latitude": [55.08], "longitude": [11.0]}).write_csv(anchorages)
    frame = pl.DataFrame({"latitude": [55.0, 55.0, 55.0], "longitude": [10.0, 11.0, 12.0],
                          "sog": [20.0, 20.0, None], "cog": [0.0, 0.0, 0.0]})
    metadata = AnnotatedDataFrame.infer_annotation(frame.lazy())
    metadata["latitude"].unit = units.deg
    metadata["longitude"].unit = units.deg
    pipeline = KinematicsPipeline.context("context", tmp_path, land_masks=[mask], anchorages=anchorages)

    result = pipeline.transform(df=AnnotatedDataFrame(frame, metadata)).collect()

    assert set(CONTEXT_FEATURES) <= set(result.columns)
    # heading for the coast a turn is likely - less so heading for the anchorage ahead
    probability = result["ml_steer_probability"].to_list()
    assert probability[0] > probability[1] > 0
    assert result["ml_anchorage_pull"].to_list()[0] == 0.0
    assert result["ml_steer_probability"][2] == 0.0  # no speed

    # the data by reference: its checksums are parameters, a changed file is refused
    nodes = dict(pipeline.processing_graph)["nodes"]
    coast = next(node for node in nodes if node["name"] == "coast_ahead")
    assert coast["transformer"]["parameters"]["land_masks_sha256"] == [Checksums.sha256(mask)]
    with pytest.raises(ValueError, match="changed"):
        CoastLookAhead(land_masks=[mask], land_masks_sha256=["0" * 64])


def test_a_land_mask_from_geojson_counts_a_lake_as_water(tmp_path):
    import json

    island = [[(10.0, 55.0), (11.0, 55.0), (11.0, 55.4), (10.0, 55.4), (10.0, 55.0)],
              [(10.4, 55.1), (10.6, 55.1), (10.6, 55.3), (10.4, 55.3), (10.4, 55.1)]]
    path = tmp_path / "land.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "MultiPolygon", "coordinates": [island]}},
    ]}))

    mask = LandMask.from_geojson([path], bbox=BBOX, resolution_deg=0.005)

    land, lake, sea = mask.distance_km(np.array([55.05, 55.2, 54.8]), np.array([10.2, 10.5, 10.5]))
    assert land == 0.0
    assert lake > 0  # the hole is water
    assert sea == pytest.approx(0.2 * KM_PER_DEGREE, abs=0.6)
