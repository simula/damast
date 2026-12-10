"""
Where land is: a raster of the distance to the nearest land over a bounding box, from land polygons.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from damast.domains.maritime.math.spatial import EARTH_RADIUS_IN_KM

__all__ = [
    "LandMask",
]

logger = logging.getLogger(__name__)


class LandMask:
    """
    The distance to the nearest land, in km, on a grid of ``resolution_deg`` over a bounding box - 0 on land.

    Made once per region from land polygons (:meth:`from_geojson`, e.g. Natural Earth's land polygons) and saved
    (:meth:`save`), it answers "how far to land" for any position by a lookup (:meth:`distance_km`) - e.g. to march
    a ray towards the coast in steps as long as the way is free.

    It is approximate: a cell is land if a polygon covers its centre, and the east-west scale of the distance is
    that of the box's mid latitude - about 10 % off across 20 degrees of latitude.

    :param distance_km: The distance to land per cell, the first row the northernmost
    :param south: Southern edge of the box, in degrees
    :param west: Western edge of the box, in degrees
    :param resolution_deg: Size of a cell, in degrees of latitude and longitude
    """

    distance: npt.NDArray[np.float16]
    south: float
    west: float
    resolution_deg: float

    def __init__(self, distance_km: npt.NDArray[Any], south: float, west: float, resolution_deg: float):
        self.distance = np.asarray(distance_km, dtype=np.float16)
        self.south = float(south)
        self.west = float(west)
        self.resolution_deg = float(resolution_deg)

    @property
    def north(self) -> float:
        """Northern edge of the box, in degrees."""
        return self.south + self.distance.shape[0] * self.resolution_deg

    @property
    def east(self) -> float:
        """Eastern edge of the box, in degrees."""
        return self.west + self.distance.shape[1] * self.resolution_deg

    @classmethod
    def from_geojson(cls,
                     paths: str | Path | list[str | Path],
                     bbox: tuple[float, float, float, float],
                     resolution_deg: float = 0.005) -> LandMask:
        """
        The land mask of the polygons of GeoJSON files, e.g. Natural Earth's ``ne_10m_land.geojson`` and
        ``ne_10m_minor_islands.geojson``.

        :param paths: The GeoJSON files of (Multi)Polygons in longitude and latitude
        :param bbox: The box as (south, west, north, east), in degrees
        :param resolution_deg: Size of a cell, in degrees
        :return: The land mask
        """
        polygons = []
        for path in [paths] if isinstance(paths, str | Path) else paths:
            with open(path) as f:
                geojson = json.load(f)

            features = geojson["features"] if geojson.get("type") == "FeatureCollection" else [geojson]
            for feature in features:
                geometry = feature.get("geometry", feature)
                if geometry["type"] == "Polygon":
                    polygons.append(geometry["coordinates"])
                elif geometry["type"] == "MultiPolygon":
                    polygons.extend(geometry["coordinates"])

        return cls.from_polygons(polygons, bbox=bbox, resolution_deg=resolution_deg)

    @classmethod
    def from_polygons(cls,
                      polygons: list[list[list[tuple[float, float]]]],
                      bbox: tuple[float, float, float, float],
                      resolution_deg: float = 0.005) -> LandMask:
        """
        The land mask of polygons, each its rings of (longitude, latitude) points: the exterior first, then its
        holes - e.g. lakes, which count as water.

        :param polygons: The polygons
        :param bbox: The box as (south, west, north, east), in degrees
        :param resolution_deg: Size of a cell, in degrees
        :return: The land mask
        """
        south, west, north, east = bbox
        if not (south < north and west < east):
            raise ValueError(f"{cls.__name__}.from_polygons: bbox must be (south, west, north, east), got {bbox}")

        rows = math.ceil((north - south) / resolution_deg)
        columns = math.ceil((east - west) / resolution_deg)
        image = Image.new("1", (columns, rows), 0)
        draw = ImageDraw.Draw(image)

        def pixels(ring):
            points = np.asarray(ring, dtype=np.float64)[:, :2]
            return list(zip((points[:, 0] - west) / resolution_deg, (north - points[:, 1]) / resolution_deg))

        drawn = 0
        for rings in polygons:
            exterior = np.asarray(rings[0], dtype=np.float64)
            if (exterior[:, 0].max() < west or exterior[:, 0].min() > east
                    or exterior[:, 1].max() < south or exterior[:, 1].min() > north):
                continue

            draw.polygon(pixels(rings[0]), fill=1)
            for hole in rings[1:]:
                draw.polygon(pixels(hole), fill=0)
            drawn += 1

        land = np.array(image, dtype=bool)
        logger.info(f"{cls.__name__}.from_polygons: {drawn} polygons, {land.mean():.1%} of {rows} x {columns}"
                    f" cells land")

        km_per_degree = math.pi / 180 * EARTH_RADIUS_IN_KM
        cell_north_km = resolution_deg * km_per_degree
        cell_east_km = cell_north_km * math.cos(math.radians((south + north) / 2))
        if land.any():
            distance = distance_transform_edt(~land, sampling=(cell_north_km, cell_east_km))
        else:
            distance = np.full(land.shape, np.inf)

        return cls(distance, south=south, west=west, resolution_deg=resolution_deg)

    def save(self, path: str | Path) -> Path:
        """Save the mask as ``.npz``."""
        path = Path(path)
        np.savez_compressed(path, distance=self.distance, south=self.south, west=self.west,
                            resolution_deg=self.resolution_deg)
        return path

    @classmethod
    def load(cls, path: str | Path) -> LandMask:
        """Load a mask :meth:`save` wrote."""
        with np.load(path) as data:
            return cls(data["distance"], south=float(data["south"]), west=float(data["west"]),
                       resolution_deg=float(data["resolution_deg"]))

    def covers(self, lat: npt.NDArray[np.float64], lon: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        """Whether the positions are inside the box."""
        return (lat >= self.south) & (lat < self.north) & (lon >= self.west) & (lon < self.east)

    def distance_km(self, lat: npt.NDArray[np.float64], lon: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        The distance to the nearest land of each position, in km - that of its cell, 0 on land, infinite outside
        the box (no land known).

        :param lat: Latitudes, in degrees
        :param lon: Longitudes, in degrees
        :return: The distances
        """
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        inside = self.covers(lat, lon)

        distance = np.full(lat.shape, np.inf)
        row = ((self.north - lat[inside]) / self.resolution_deg).astype(np.int64)
        column = ((lon[inside] - self.west) / self.resolution_deg).astype(np.int64)
        rows, columns = self.distance.shape
        distance[inside] = self.distance[np.clip(row, 0, rows - 1), np.clip(column, 0, columns - 1)]
        return distance
