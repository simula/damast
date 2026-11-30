"""
HEALPix cells (nested scheme) as a spatial index of positions, and the cells covering a lon/lat box.

In the nested scheme a cell ``p`` at depth ``d`` holds the cells ``[p << 2(D - d), (p + 1) << 2(D - d))``
at a finer depth ``D``, so a box becomes a short list of id ranges at :attr:`HealpixCoverage.CELL_DEPTH`, and "has
positions in the box" is a range test on stored cells.

The cover is conservative, a superset: the `healpix` library has no area search, so it is the cells of a
dense sample of the box, grown by one cell, at a depth coarse enough to keep the sample small. Rows are
meant to be clipped exactly to the box when loaded.
"""

from __future__ import annotations

import math

import healpix
import numpy as np

__all__ = [
    "HealpixCoverage",
]


class HealpixCoverage:
    """
    HEALPix cells (nested scheme) of positions, and the cell id ranges covering a lon/lat box.
    """

    #: The depth of stored cells: nside 1024, cells of about 6.4 km (0.057 degrees)
    CELL_DEPTH = 10

    #: The most sample points of a box's cover
    MAX_SAMPLE_POINTS = 1_000_000

    @staticmethod
    def cell_size(depth: int) -> float:
        """
        The mean angular size of a cell at a depth.

        :param depth: The depth, nside = 2**depth
        :return: The size in degrees: the square root of a cell's area
        """
        return math.degrees(math.sqrt(math.pi / 3)) / 2**depth

    @classmethod
    def cell_ids(cls, latitude: np.ndarray, longitude: np.ndarray, depth: int | None = None) -> np.ndarray:
        """
        The nested cell id of each position.

        :param latitude: Latitudes in degrees, within [-90, 90]
        :param longitude: Longitudes in degrees, any range
        :param depth: The depth, nside = 2**depth; :attr:`CELL_DEPTH` if not given
        :return: The cell ids as uint64
        """
        depth = cls.CELL_DEPTH if depth is None else depth
        ids = healpix.ang2pix(2**depth, np.asarray(longitude, float), np.asarray(latitude, float),
                              nest=True, lonlat=True)
        return np.asarray(ids).astype(np.uint64)

    @classmethod
    def _sample_cells(cls, min_lon: float, min_lat: float, max_lon: float, max_lat: float,
                      depth: int) -> np.ndarray:
        """The unique cells at depth of a grid over the box grown by one cell, spaced a quarter cell."""
        size = cls.cell_size(depth)
        spacing = size / 4

        min_lat = max(-90.0, min_lat - size)
        max_lat = min(90.0, max_lat + size)
        min_lon = min_lon - size
        max_lon = max_lon + size
        if max_lon - min_lon >= 360:
            min_lon, max_lon = -180.0, 180.0

        lons = np.linspace(min_lon, max_lon, math.ceil((max_lon - min_lon) / spacing) + 1)
        lats = np.linspace(min_lat, max_lat, math.ceil((max_lat - min_lat) / spacing) + 1)
        lon, lat = np.meshgrid(lons, lats)
        return np.unique(cls.cell_ids(lat.ravel(), lon.ravel(), depth))

    @classmethod
    def _query_depth(cls, width: float, height: float) -> int:
        """The finest depth, at most :attr:`CELL_DEPTH`, whose sample of the box stays within MAX_SAMPLE_POINTS."""
        for depth in range(cls.CELL_DEPTH, -1, -1):
            size = cls.cell_size(depth)
            spacing = size / 4
            points = (min(width + 2 * size, 360) / spacing + 1) * ((height + 2 * size) / spacing + 1)
            if points <= cls.MAX_SAMPLE_POINTS:
                return depth

        return 0

    @classmethod
    def area_ranges(cls, bbox: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
        """
        The id ranges at :attr:`CELL_DEPTH` of the cells touching a lon/lat box, a superset.

        :param bbox: (min_lon, min_lat, max_lon, max_lat) in degrees; ``min_lon > max_lon`` crosses the antimeridian
        :return: Sorted, merged ranges ``[lo, hi)`` as two uint64 arrays
        """
        min_lon, min_lat, max_lon, max_lat = bbox
        min_lat = max(-90.0, min_lat)
        max_lat = min(90.0, max_lat)
        if min_lon > max_lon:
            boxes = [(min_lon, min_lat, 180.0, max_lat), (-180.0, min_lat, max_lon, max_lat)]
        else:
            boxes = [(min_lon, min_lat, max_lon, max_lat)]

        ranges = []
        for box in boxes:
            depth = cls._query_depth(box[2] - box[0], box[3] - box[1])
            cells = cls._sample_cells(*box, depth)
            shift = np.uint64(2 * (cls.CELL_DEPTH - depth))
            ranges.append(np.stack([cells << shift, (cells + np.uint64(1)) << shift], axis=1))

        merged = np.concatenate(ranges)
        merged = merged[np.argsort(merged[:, 0], kind="stable")]
        lo, hi = merged[:, 0], merged[:, 1]

        # A range starts a merged one unless the ranges so far reach it
        reach = np.maximum.accumulate(hi)
        starts = np.ones(len(lo), dtype=bool)
        starts[1:] = lo[1:] > reach[:-1]
        group = np.cumsum(starts) - 1
        merged_hi = np.zeros(starts.sum(), dtype=np.uint64)
        np.maximum.at(merged_hi, group, hi)
        return lo[starts], merged_hi

    @staticmethod
    def in_ranges(cells: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """
        Whether each cell lies in one of the ranges.

        :param cells: Cell ids at :attr:`CELL_DEPTH`
        :param lo: Sorted, merged range starts, see :meth:`area_ranges`
        :param hi: Range ends (exclusive)
        :return: A boolean array
        """
        cells = np.asarray(cells, dtype=np.uint64)
        if len(lo) == 0:
            return np.zeros(len(cells), dtype=bool)

        index = np.searchsorted(lo, cells, side="right") - 1
        found = index >= 0
        return found & (cells < hi[np.maximum(index, 0)])
