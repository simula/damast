"""
What lies ahead of a vessel: the coast in a cone along its course, and the pull of an anchorage - inputs from which a
model can tell that a vessel has to turn, or is heading for an anchorage, before it does.

All of it comes from a row's own position, speed and course - nothing of the future - and from reference data read by
path and recorded with its SHA-256, as the files of an experiment's input are.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar

import numpy as np
import numpy.typing as npt
import polars as pl

import damast.core
from damast.core.data_input import Checksums
from damast.core.dataframe import AnnotatedDataFrame
from damast.core.dataprocessing import PipelineElement
from damast.data_handling.transformers.augmenters import SphericalKDTreeAugmenter
from damast.domains.maritime.geography import LandMask
from damast.domains.maritime.math.spatial import EARTH_RADIUS_IN_KM, offset_position

__all__ = [
    "AnchorageAttraction",
    "ANCHORAGE_FEATURES",
    "COAST_FEATURES",
    "CONTEXT_DISTANCES",
    "CONTEXT_FEATURES",
    "CoastLookAhead",
    "STEERING_FEATURES",
    "SteeringForce",
]

logger = logging.getLogger(__name__)

#: Kilometres per nautical mile
KM_PER_NM: float = 1.852

#: The model inputs of the coast ahead, see :class:`CoastLookAhead`
COAST_FEATURES: list[str] = [
    "ml_coast_ttc",
    "ml_coast_side",
    "ml_coast_push",
]

#: The model inputs of an anchorage ahead, see :class:`AnchorageAttraction`
ANCHORAGE_FEATURES: list[str] = [
    "ml_anchorage_pull",
    "ml_anchorage_across",
]

#: The model inputs of the steering both make likely, see :class:`SteeringForce`
STEERING_FEATURES: list[str] = [
    "ml_steer_across",
    "ml_steer_probability",
]

#: The model inputs of what lies ahead, see :meth:`damast.domains.maritime.transformers.KinematicsPipeline.context`
CONTEXT_FEATURES: list[str] = [
    *COAST_FEATURES,
    *ANCHORAGE_FEATURES,
    *STEERING_FEATURES,
]

#: The distances ahead the context computes besides its inputs, in km - null for none in reach
CONTEXT_DISTANCES: list[str] = [
    "coast_distance_km",
    "anchorage_distance_km",
]

class LookAhead(PipelineElement):
    """
    The cone ahead of a vessel: ``opening_angle_deg`` wide around its course, as far as it gets in ``look_ahead_s``
    at its speed over ground - at most ``max_distance_km``.

    :param opening_angle_deg: Width of the cone, in degrees
    :param look_ahead_s: Time ahead, in seconds
    :param max_distance_km: Longest reach, in km
    """

    LOCALITY: ClassVar[str | None] = PipelineElement.ROW_WISE

    #: Rows the arrays of one computation hold at most - bounds the memory of a batch
    CHUNK_ROWS: ClassVar[int] = 250_000

    opening_angle_deg: float
    look_ahead_s: float
    max_distance_km: float

    def __init__(self, opening_angle_deg: float = 45.0, look_ahead_s: float = 1800.0, max_distance_km: float = 20.0):
        if not 0 < opening_angle_deg < 180:
            raise ValueError(f"{self.__class__.__name__}.__init__: opening_angle_deg must be in (0, 180),"
                             f" got {opening_angle_deg}")

        self.opening_angle_deg = opening_angle_deg
        self.look_ahead_s = look_ahead_s
        self.max_distance_km = max_distance_km

    def reach_km(self, sog_kn: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """How far the cone reaches at a speed: 0 without one."""
        reach = np.nan_to_num(sog_kn, nan=0.0) * KM_PER_NM * self.look_ahead_s / 3600
        return np.clip(reach, 0.0, self.max_distance_km)

    @classmethod
    def checked_sha256(cls, path: str | Path, sha256: str | None) -> str:
        """
        The SHA-256 of a file of reference data - checked against the one recorded, if given.

        :raise ValueError: If the file is not the one recorded
        """
        actual = Checksums.sha256(path)
        if sha256 is not None and actual != sha256:
            raise ValueError(f"{cls.__name__}.checked_sha256: {path} changed - its SHA-256 is {actual},"
                             f" recorded {sha256}")
        return actual

    @classmethod
    def in_chunks(cls, function, *columns: npt.NDArray[np.float64]) -> list[npt.NDArray[np.float64]]:
        """``function`` over the columns in chunks of :attr:`CHUNK_ROWS` rows, its outputs joined."""
        if len(columns[0]) == 0:
            return list(function(*columns))

        parts = [function(*(column[start:start + cls.CHUNK_ROWS] for column in columns))
                 for start in range(0, len(columns[0]), cls.CHUNK_ROWS)]
        return [np.concatenate(outputs) for outputs in zip(*parts)]


class CoastLookAhead(LookAhead):
    """
    How soon a vessel reaches the coast if it keeps its course: ``rays`` rays across the cone ahead
    (:class:`LookAhead`), each marched over a :class:`damast.domains.maritime.geography.LandMask` in steps as long as
    the way is free, up to the reach.

    - ``coast_distance_km``: the nearest land a ray hits, null if none
    - ``ml_coast_ttc``: that distance relative to the reach, 1 if no ray hits land - the time to the coast in units of
      the look-ahead time, for a vessel keeping its speed
    - ``ml_coast_side``: the free reach of the starboard rays less that of the port rays, relative to all - which side
      has more room, -1 (port) to 1 (starboard)
    - ``ml_coast_push``: the way the coast pushes the vessel across its course, -1 (to port) to 1 (to starboard): each
      hit pushes away from its side the more the nearer it is, a hit dead ahead towards the side with more room

    A vessel whose own position is land in the mask - e.g. in a port the raster does not resolve - gets no coast ahead.

    :param land_masks: The masks (``.npz`` of :meth:`LandMask.save`), each of a region - a position takes the first
        that covers it
    :param land_masks_sha256: Their SHA-256, as a run recorded them - checked; None to take the files as they are
    :param rays: Number of rays across the cone, at least 2
    :param min_step_km: Distance to land at which a ray hits it, and its shortest step
    :param max_steps: Most steps of a ray - one still free then counts as free
    """

    land_masks: list[str]
    land_masks_sha256: list[str]
    rays: int
    min_step_km: float
    max_steps: int

    def __init__(self,
                 land_masks: list[str | Path],
                 land_masks_sha256: list[str] | None = None,
                 opening_angle_deg: float = 45.0,
                 look_ahead_s: float = 1800.0,
                 max_distance_km: float = 20.0,
                 rays: int = 5,
                 min_step_km: float = 0.25,
                 max_steps: int = 100):
        super().__init__(opening_angle_deg=opening_angle_deg, look_ahead_s=look_ahead_s,
                         max_distance_km=max_distance_km)
        if rays < 2:
            raise ValueError(f"{self.__class__.__name__}.__init__: needs at least 2 rays, got {rays}")

        self.land_masks = [str(path) for path in land_masks]
        recorded = land_masks_sha256 or [None] * len(self.land_masks)
        self.land_masks_sha256 = [self.checked_sha256(path, sha256) for path, sha256 in zip(self.land_masks, recorded)]
        self.rays = rays
        self.min_step_km = min_step_km
        self.max_steps = max_steps
        self._masks: list[LandMask] | None = None

    @property
    def masks(self) -> list[LandMask]:
        """The land masks, loaded once."""
        if self._masks is None:
            self._masks = [LandMask.load(path) for path in self.land_masks]
        return self._masks

    @property
    def offsets_deg(self) -> npt.NDArray[np.float64]:
        """The rays' angles to the course, port negative."""
        return np.linspace(-self.opening_angle_deg / 2, self.opening_angle_deg / 2, self.rays)

    @damast.core.describe("The coast in a cone ahead of the vessel")
    @damast.core.input({"lat": {"unit": "deg"}, "lon": {"unit": "deg"}, "sog": {}, "cog": {}})
    @damast.core.output({
        "coast_distance_km": {"representation_type": float, "unit": "km"},
        "ml_coast_ttc": {"representation_type": float},
        "ml_coast_side": {"representation_type": float},
        "ml_coast_push": {"representation_type": float},
    })
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        names = {name: self.get_name(name) for name in ("lat", "lon", "sog", "cog")}
        outputs = ["coast_distance_km", "ml_coast_ttc", "ml_coast_side", "ml_coast_push"]

        def compute(batch: pl.Series) -> pl.Series:
            columns = [batch.struct.field(names[n]).cast(pl.Float64).to_numpy() for n in ("lat", "lon", "sog", "cog")]
            values = self.in_chunks(self.look_ahead, *columns)
            return pl.DataFrame(dict(zip(outputs, values))).with_columns(
                pl.col("coast_distance_km").fill_nan(None)).to_struct()

        struct = (pl.struct([pl.col(name) for name in names.values()])
                  .map_batches(compute,
                               return_dtype=pl.Struct({name: pl.Float64 for name in outputs}),
                               is_elementwise=True)
                  .alias("__coast"))
        df.lazyframe = (df.lazyframe.with_columns(struct)
                        .with_columns(pl.col("__coast").struct.field(name).alias(self.get_name(name))
                                      for name in outputs)
                        .drop("__coast"))
        return df

    def look_ahead(self,
                   lat: npt.NDArray[np.float64],
                   lon: npt.NDArray[np.float64],
                   sog_kn: npt.NDArray[np.float64],
                   cog_deg: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], ...]:
        """
        The outputs of :meth:`transform` for positions, speeds and courses.

        :return: ``coast_distance_km`` (NaN for none), ``ml_coast_ttc``, ``ml_coast_side``, ``ml_coast_push``
        """
        reach = self.reach_km(sog_kn)
        offsets = self.offsets_deg
        hits = self.march(lat, lon, cog_deg, reach, offsets)

        # a vessel on land in the mask is where the raster does not resolve the coast
        on_land = self.free_km(lat, lon) < self.min_step_km
        hits[on_land] = np.inf

        with np.errstate(divide="ignore", invalid="ignore"):
            free = np.minimum(hits, reach[:, None])
            nearest = hits.min(axis=1)
            ttc = np.where(reach > 0, np.minimum(1.0, nearest / reach), 1.0)

            starboard, port = offsets > 0, offsets < 0
            side = np.where(reach > 0,
                            (free[:, starboard].sum(axis=1) - free[:, port].sum(axis=1))
                            / (starboard.sum() * reach),
                            0.0)

            weight = np.where(reach[:, None] > 0, 1.0 - free / reach[:, None], 0.0)
            sines = np.sin(np.radians(offsets))
            ahead = offsets == 0
            push = -(weight * sines).sum(axis=1) + weight[:, ahead].sum(axis=1) * np.sign(side)
            push = push / (np.abs(sines).sum() + ahead.sum())

        return np.where(np.isfinite(nearest), nearest, np.nan), ttc, side, np.clip(push, -1.0, 1.0)

    def free_km(self, lat: npt.NDArray[np.float64], lon: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The distance to land of positions in the first mask that covers each - infinite where none does."""
        free = np.full(np.shape(lat), np.inf)
        open_ = np.ones(np.shape(lat), dtype=bool)
        for mask in self.masks:
            covered = open_ & mask.covers(lat, lon)
            free[covered] = mask.distance_km(lat[covered], lon[covered])
            open_ &= ~covered
        return free

    def march(self,
              lat: npt.NDArray[np.float64],
              lon: npt.NDArray[np.float64],
              cog_deg: npt.NDArray[np.float64],
              reach_km: npt.NDArray[np.float64],
              offsets_deg: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        March each ray from its position at its angle to the course, each step as long as the distance to land there
        (at least :attr:`min_step_km`), until it hits land or passes the reach.

        :return: Per position and ray the distance at which it hits land, infinite if it does not
        """
        shape = (len(lat), len(offsets_deg))
        bearing = np.radians(cog_deg[:, None] + offsets_deg[None, :]).ravel()
        start_lat = np.repeat(lat, shape[1])
        start_lon = np.repeat(lon, shape[1])
        reach = np.repeat(reach_km, shape[1])

        travelled = np.zeros(bearing.shape)
        hit = np.full(bearing.shape, np.inf)
        active = np.flatnonzero(np.isfinite(bearing) & np.isfinite(start_lat) & np.isfinite(start_lon) & (reach > 0))
        for _ in range(self.max_steps):
            if len(active) == 0:
                break

            d, b = travelled[active], bearing[active]
            point_lat, point_lon = offset_position(start_lat[active], start_lon[active], d * np.sin(b), d * np.cos(b))
            free = self.free_km(point_lat, point_lon)

            is_hit = free < self.min_step_km
            hit[active[is_hit]] = d[is_hit]
            travelled[active] = d + np.maximum(free, self.min_step_km)
            active = active[~is_hit & (travelled[active] <= reach[active])]

        return hit.reshape(shape)


class AnchorageAttraction(LookAhead):
    """
    The pull of the nearest known anchorage on a vessel heading for it: an anchorage in the cone ahead
    (:class:`LookAhead`) and within its reach draws the vessel - near a coast it may then keep its course into port
    rather than turn away.

    - ``anchorage_distance_km``: the distance to the nearest anchorage
    - ``ml_anchorage_pull``: 1 - distance / reach for an anchorage in the cone and within reach, else 0
    - ``ml_anchorage_across``: where that anchorage lies across the course, -1 (abeam to port) to 1 (to starboard) -
      the sine of its bearing to the course, 0 without a pull

    :param anchorages: The anchorages, a CSV with ``latitude`` and ``longitude`` in degrees - e.g. Global Fishing
        Watch's anchorages
    :param anchorages_sha256: Its SHA-256, as a run recorded it - checked; None to take the file as it is
    """

    anchorages: str
    anchorages_sha256: str

    def __init__(self,
                 anchorages: str | Path,
                 anchorages_sha256: str | None = None,
                 opening_angle_deg: float = 45.0,
                 look_ahead_s: float = 1800.0,
                 max_distance_km: float = 20.0):
        super().__init__(opening_angle_deg=opening_angle_deg, look_ahead_s=look_ahead_s,
                         max_distance_km=max_distance_km)
        self.anchorages = str(anchorages)
        self.anchorages_sha256 = self.checked_sha256(self.anchorages, anchorages_sha256)
        self._points: npt.NDArray[np.float64] | None = None
        self._tree: SphericalKDTreeAugmenter | None = None

    @property
    def tree(self) -> SphericalKDTreeAugmenter:
        """The anchorages' search tree, built once."""
        if self._tree is None:
            points = pl.read_csv(self.anchorages, columns=["latitude", "longitude"]).drop_nulls()
            self._points = points.to_numpy().astype(np.float64)
            self._tree = SphericalKDTreeAugmenter(np.radians(self._points))
        return self._tree

    @damast.core.describe("The pull of the nearest anchorage ahead")
    @damast.core.input({"lat": {"unit": "deg"}, "lon": {"unit": "deg"}, "sog": {}, "cog": {}})
    @damast.core.output({
        "anchorage_distance_km": {"representation_type": float, "unit": "km"},
        "ml_anchorage_pull": {"representation_type": float},
        "ml_anchorage_across": {"representation_type": float},
    })
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        names = {name: self.get_name(name) for name in ("lat", "lon", "sog", "cog")}
        outputs = ["anchorage_distance_km", "ml_anchorage_pull", "ml_anchorage_across"]

        def compute(batch: pl.Series) -> pl.Series:
            columns = [batch.struct.field(names[n]).cast(pl.Float64).to_numpy() for n in ("lat", "lon", "sog", "cog")]
            values = self.in_chunks(self.pull, *columns)
            return pl.DataFrame(dict(zip(outputs, values))).to_struct()

        struct = (pl.struct([pl.col(name) for name in names.values()])
                  .map_batches(compute,
                               return_dtype=pl.Struct({name: pl.Float64 for name in outputs}),
                               is_elementwise=True)
                  .alias("__anchorage"))
        df.lazyframe = (df.lazyframe.with_columns(struct)
                        .with_columns(pl.col("__anchorage").struct.field(name).alias(self.get_name(name))
                                      for name in outputs)
                        .drop("__anchorage"))
        return df

    def pull(self,
             lat: npt.NDArray[np.float64],
             lon: npt.NDArray[np.float64],
             sog_kn: npt.NDArray[np.float64],
             cog_deg: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], ...]:
        """
        The outputs of :meth:`transform` for positions, speeds and courses.

        :return: ``anchorage_distance_km``, ``ml_anchorage_pull``, ``ml_anchorage_across``
        """
        known = np.isfinite(lat) & np.isfinite(lon)
        distance = np.full(lat.shape, np.nan)
        east = np.zeros(lat.shape)
        north = np.zeros(lat.shape)

        angle, index = self.tree.nearest(np.radians(lat[known]), np.radians(lon[known]))
        distance[known] = angle * EARTH_RADIUS_IN_KM
        nearest = self._points[index]
        km_per_degree = np.pi / 180 * EARTH_RADIUS_IN_KM
        delta_lon = (nearest[:, 1] - lon[known] + 180) % 360 - 180
        east[known] = delta_lon * km_per_degree * np.cos(np.radians(lat[known]))
        north[known] = (nearest[:, 0] - lat[known]) * km_per_degree

        course = np.radians(np.nan_to_num(cog_deg, nan=0.0))
        along = east * np.sin(course) + north * np.cos(course)
        across = east * np.cos(course) - north * np.sin(course)

        reach = self.reach_km(sog_kn)
        with np.errstate(divide="ignore", invalid="ignore"):
            in_cone = (along > 0) & (np.degrees(np.abs(np.arctan2(across, along))) <= self.opening_angle_deg / 2)
            pulled = known & np.isfinite(cog_deg) & in_cone & (reach > 0) & (distance <= reach)
            pull = np.where(pulled, 1.0 - distance / reach, 0.0)
            side = np.where(pulled & (distance > 0), across / distance, 0.0)

        return distance, pull, side


class SteeringForce(PipelineElement):
    """
    The force field ahead of a vessel, from :class:`CoastLookAhead` and :class:`AnchorageAttraction`: the coast
    pushes it away, an anchorage ahead draws it in.

    - ``ml_steer_across``: the push across the course, -1 (to port) to 1 (to starboard) - that of the coast, and as
      far as an anchorage pulls, towards the anchorage instead
    - ``ml_steer_probability``: a heuristic probability of a steering manoeuvre within the look-ahead time - the
      nearer the coast ahead the likelier, unless an anchorage straight ahead pulls; an anchorage off the course
      makes a turn towards it likely
    """

    LOCALITY: ClassVar[str | None] = PipelineElement.ROW_WISE

    @damast.core.describe("The steering a vessel faces ahead")
    @damast.core.input({
        "ml_coast_ttc": {"representation_type": float},
        "ml_coast_push": {"representation_type": float},
        "ml_anchorage_pull": {"representation_type": float},
        "ml_anchorage_across": {"representation_type": float},
    })
    @damast.core.output({
        "ml_steer_across": {"representation_type": float},
        "ml_steer_probability": {"representation_type": float},
    })
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        ttc, push, pull, across = (pl.col(self.get_name(name)) for name in
                                   ("ml_coast_ttc", "ml_coast_push", "ml_anchorage_pull", "ml_anchorage_across"))

        steer = ((1 - pull) * push + pull * across).clip(-1.0, 1.0)
        probability = ((1 - ttc) * (1 - pull) + pull * across.abs()).clip(0.0, 1.0)

        df.lazyframe = df.lazyframe.with_columns(steer.alias(self.get_name("ml_steer_across")),
                                                 probability.alias(self.get_name("ml_steer_probability")))
        return df
