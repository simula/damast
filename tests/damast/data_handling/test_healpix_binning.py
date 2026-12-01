import healpix
import numpy as np
import polars as pl
import pytest
from astropy import units

from damast.core.dataframe import AnnotatedDataFrame
from damast.core.dataprocessing import DataProcessingPipeline
from damast.data_handling.transformers import Healpix

NSIDE = 1024
NAN = float("nan")

# latitude and longitude of a position, and whether it is on the globe
POSITIONS = {
    "valid": (60.0, 5.0, True),
    "not available": (91.0, 181.0, False),
    "latitude out of range": (91.0, 5.0, False),
    "below the south pole": (-90.5, 5.0, False),
    "longitude out of range": (60.0, 181.0, False),
    "latitude missing": (NAN, 5.0, False),
    "longitude missing": (60.0, NAN, False),
    "at the pole": (90.0, 0.0, True),
    "at the antimeridian": (60.0, -180.0, True),
}


@pytest.mark.parametrize("name", POSITIONS)
def test_a_position_has_a_pixel_only_on_the_globe(name):
    latitude, longitude, valid = POSITIONS[name]

    (pixel,) = Healpix.pixel_ids(np.array([latitude]), np.array([longitude]), NSIDE).to_list()

    if valid:
        assert pixel == healpix.ang2pix(NSIDE, longitude, latitude, nest=True, lonlat=True)
    else:
        assert pixel is None


def test_the_pixels_of_a_batch_with_bad_positions_keep_their_place():
    latitude = np.array([60.0, 91.0, 61.0, NAN, 62.0])
    longitude = np.array([5.0, 181.0, 6.0, 5.0, 7.0])

    pixels = Healpix.pixel_ids(latitude, longitude, NSIDE).to_list()

    expected = healpix.ang2pix(NSIDE, longitude[[0, 2, 4]], latitude[[0, 2, 4]], nest=True, lonlat=True)
    assert [pixels[i] for i in (0, 2, 4)] == list(expected)
    assert pixels[1] is None and pixels[3] is None


def test_the_nested_parent_is_the_pixel_at_half_the_resolution():
    rng = np.random.default_rng(0)
    latitude, longitude = rng.uniform(-89, 89, 100), rng.uniform(-180, 180, 100)

    fine = Healpix.pixel_ids(latitude, longitude, NSIDE).to_numpy()
    coarse = Healpix.pixel_ids(latitude, longitude, NSIDE // 2).to_numpy()

    np.testing.assert_array_equal(fine >> 2, coarse)


def test_the_transformer_adds_the_pixel_id(tmp_path):
    df = pl.DataFrame({"latitude": [60.0, 91.0], "longitude": [5.0, 181.0]})
    metadata = AnnotatedDataFrame.infer_annotation(df.lazy())
    for column in ("latitude", "longitude"):
        metadata[column].unit = units.deg
    pipeline = DataProcessingPipeline(name="healpix", base_dir=tmp_path).add(
        "healpix", Healpix(nside=NSIDE), name_mappings={"lat": "latitude", "lon": "longitude"})

    result = pipeline.transform(df=AnnotatedDataFrame(df, metadata)).collect()

    assert result["healpix_id"].to_list() == [healpix.ang2pix(NSIDE, 5.0, 60.0, nest=True, lonlat=True), None]


@pytest.mark.parametrize("nside", [0, 3, 1000])
def test_the_resolution_must_be_a_power_of_two(nside):
    with pytest.raises(ValueError, match="power of 2"):
        Healpix(nside=nside)
