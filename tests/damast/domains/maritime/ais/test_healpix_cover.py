import numpy as np
import pytest

from damast.domains.maritime.ais.healpix_cover import HealpixCoverage


def _points(bbox, n=200):
    """A dense random sample of points in a box, its corners and edges included."""
    rng = np.random.default_rng(42)
    min_lon, min_lat, max_lon, max_lat = bbox
    if min_lon > max_lon:
        max_lon += 360
    lon = np.concatenate([rng.uniform(min_lon, max_lon, n * n), [min_lon, max_lon, min_lon, max_lon]])
    lat = np.concatenate([rng.uniform(min_lat, max_lat, n * n), [min_lat, min_lat, max_lat, max_lat]])
    return lat, lon


@pytest.mark.parametrize(
    "bbox",
    [
        (10.0, 55.0, 10.05, 55.05),  # a harbour
        (5.0, 50.0, 15.0, 60.0),  # a sea
        (-80.0, -60.0, 20.0, 70.0),  # an ocean
        (-180.0, 80.0, 180.0, 90.0),  # around the pole
        (170.0, -20.0, -170.0, 20.0),  # across the antimeridian
        (10.0, 55.0, 10.0, 55.0),  # a point
    ],
)
def test_cover_holds_every_point_in_the_box(bbox):
    lo, hi = HealpixCoverage.area_ranges(bbox)
    lat, lon = _points(bbox)
    assert HealpixCoverage.in_ranges(HealpixCoverage.cell_ids(lat, lon), lo, hi).all()

    # Sorted and merged
    assert (lo < hi).all()
    assert (lo[1:] > hi[:-1]).all()


def test_cover_touches_neighbour_cells_only():
    bbox = (10.0, 55.0, 10.5, 55.5)
    lo, hi = HealpixCoverage.area_ranges(bbox)
    size = HealpixCoverage.cell_size(HealpixCoverage.CELL_DEPTH)

    # One cell outside the box is still covered, far away is not
    near = HealpixCoverage.cell_ids(np.array([55.25, 55.5 + size / 2]), np.array([10.5 + size / 2, 10.25]))
    far = HealpixCoverage.cell_ids(np.array([55.25, 0.0]), np.array([12.0, 10.25]))
    assert HealpixCoverage.in_ranges(near, lo, hi).all()
    assert not HealpixCoverage.in_ranges(far, lo, hi).any()


def test_whole_globe():
    lo, hi = HealpixCoverage.area_ranges((-180.0, -90.0, 180.0, 90.0))
    assert (lo.tolist(), hi.tolist()) == ([0], [12 * 4**HealpixCoverage.CELL_DEPTH])


def test_in_ranges_without_ranges():
    empty = np.array([], dtype=np.uint64)
    assert not HealpixCoverage.in_ranges(np.array([1, 2], dtype=np.uint64), empty, empty).any()
