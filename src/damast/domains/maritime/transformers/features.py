import math
from pathlib import Path
from typing import ClassVar

import polars as pl
import polars_h3

import damast.core
from damast.core import AnnotatedDataFrame
from damast.core.dataprocessing import DataProcessingPipeline, PipelineElement
from damast.data_handling.transformers.augmenters import (
    AddDeltaTime,
    AddUndefinedValue,
    AngleComponents,
    GroupMode,
    Lag,
    OneHot,
    Ratio,
    Rescale,
)
from damast.data_handling.transformers.filters import DropDuplicates, Filter
from damast.domains.maritime.math.spatial import EARTH_RADIUS_IN_KM
from damast.domains.maritime.transformers.context import AnchorageAttraction, CoastLookAhead, SteeringForce

__all__ = [
    "AngularVelocity",
    "CappedGap",
    "DeltaDistance",
    "Heading",
    "KinematicFeatures",
    "KinematicsPipeline",
    "MOTION_FEATURES",
    "NAV_STATUS_FEATURES",
    "PositionJump",
    "VesselPositionJump",
    "VESSEL_GROUPS",
    "VESSEL_GROUP_FEATURES",
    "Speed",
    "TrackCoordinates",
    "wrapped_angle",
]

#: Speed over ground AIS reserves for 'not available', in knots
SOG_NOT_AVAILABLE: float = 102.3

#: Navigational status codes with a column of their own (0 under way using engine ... 8 under way
#: sailing); 9-14 are reserved or for special craft, 15 is 'not defined'
NAV_STATUS_CODES: tuple[int, ...] = tuple(range(9))

#: The columns of the one-hot navigational status
NAV_STATUS_FEATURES: list[str] = [
    *[f"ml_nav_status_{code}" for code in NAV_STATUS_CODES],
    "ml_nav_status_other",
    "ml_nav_status_undefined",
]

#: The movement inputs of :class:`KinematicFeatures`, without the navigational status
MOTION_FEATURES: list[str] = [
    "ml_speed",
    "ml_delta_time",
    "ml_delta_distance",
    "ml_delta_heading",
    "ml_angular_velocity",
    "ml_sog",
    "ml_cog_sin",
    "ml_cog_cos",
]

#: Groups of vessels that move alike, by their AIS ship type codes - a vessel of any other or no type is 'other'
VESSEL_GROUPS: dict[str, list[int]] = {
    "cargo": list(range(70, 90)),
    "passenger": list(range(60, 70)),
    "fishing": [30],
    "tug_service": [31, 32, *range(50, 60)],
    "high_speed": list(range(40, 50)),
}

#: The columns of the one-hot vessel group, see :meth:`KinematicsPipeline.vessel_groups`
VESSEL_GROUP_FEATURES: list[str] = [
    *[f"ml_vessel_group_{name}" for name in VESSEL_GROUPS],
    "ml_vessel_group_other",
]

# Scales of the kinematic features: a typical upper value of each, so that the inputs are of order 1

#: Upper clip of the derived speed, in km/h
_SPEED_MAX_KMH: float = 100.0

#: Scale of the derived speed: ml_speed is the speed in units of this many km/h
_SPEED_SCALE_KMH: float = 50.0

#: Upper clip of the speed over ground, in knots
_SOG_MAX_KN: float = 60.0

#: Scale of the speed over ground: ml_sog is the speed in units of this many knots
SOG_SCALE_KN: float = 30.0

#: Scale of the distance between rows: ml_delta_distance is the distance in units of this many km
_DISTANCE_SCALE_KM: float = 5.0

#: Clip and scale of the rate of turn, in rad/s - about 11 degrees per second
_TURN_RATE_MAX: float = 0.2


def wrapped_angle(angle: pl.Expr) -> pl.Expr:
    """
    An angle in radians wrapped into [-pi, pi).

    A change of heading taken as a plain difference is off by a full turn whenever it crosses
    the direction where the angle jumps - a turn from 179 to -179 degrees is 2 degrees, not -358.

    :param angle: The angle, in radians
    :return: The same angle in [-pi, pi)
    """
    return (angle + math.pi) % (2 * math.pi) - math.pi


class DeltaDistance(PipelineElement):
    """
    Given a dataframe with `(latitude, longitude)` data, group messages by given column,
    and sort them by another column. Then compute the distance between two messages, using
    the :func:`damast.domains.maritime.math.great_circle_distance`.

    :param x_shift: True if one should compute the difference in latitude
    :param y_shift: True if one should compute the difference in longitude

    .. note::
        If both :code:`x_shift` and :code:`y_shift` is :code:`True`, one computes the distance between two coordinates.
    """

    LOCALITY: ClassVar[str | None] = "group"

    _x_shift: bool
    _y_shift: bool

    def __init__(self, x_shift: bool, y_shift: bool):
        self._x_shift = x_shift
        self._y_shift = y_shift

    @property
    def x_shift(self):
        return self._x_shift

    @property
    def y_shift(self):
        return self._y_shift

    @damast.core.describe("Compute the distance between lat/lon given positions")
    @damast.core.input({"group": {"representation_type": int},
                        "sort": {},
                        "x": {"unit": "deg" },
                        "y": {"unit": "deg" }})
    @damast.core.output({"out": {"description": "distance to previous coordinate", "representation_type": float,
                                 "unit": "km"}})
    def transform(self,
                  df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        """
        Compute distance between adjacent messages
        """
        dataframe = df.lazyframe

        group = self.get_name("group")
        in_x = self.get_name("x")
        in_y = self.get_name("y")
        shift_x = f"{in_x}_shifted"
        shift_y = f"{in_y}_shifted"

        tmp_column = f"{self.__class__.__name__}_tmp"
        assert tmp_column != self.get_name("out")
        if tmp_column in dataframe.compat.column_names:
            raise RuntimeError(f"{self.__class__.__name__}.transform: Dataframe contains {tmp_column}")

        use_columns = []
        target_shift_x = in_x
        target_shift_y = in_y

        if self.x_shift:
            use_columns.append(pl.col(in_x).shift(1).over(group).alias(shift_x))
            target_shift_x = shift_x

        if self.y_shift:
            use_columns.append(pl.col(in_y).shift(1).over(group).alias(shift_y))
            target_shift_y = shift_y

        # https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.Expr.shift.html
        # shift
        # Group data and sort it. Only shift data within the same group
        dataframe = dataframe.sort(
                        self.get_name("group"), self.get_name('sort')
                    ).with_columns(
                     *use_columns
                    )

        dataframe = dataframe.drop_nulls(
                          [shift_x, shift_y]
                      ).with_columns(
                        polars_h3.great_circle_distance(in_x, in_y, target_shift_x, target_shift_y, unit="km").alias(self.get_name('out'))
                      )

        # Drop/Hide unused columns
        df.lazyframe = dataframe.drop([shift_x, shift_y])
        return df


class Speed(PipelineElement):
    """
    Given a dataframe with delta time and delta distance compute the speed
    """

    LOCALITY: ClassVar[str | None] = PipelineElement.ROW_WISE

    @damast.core.describe("Compute the speed")
    @damast.core.input({
        "delta_distance": {"unit": "km"},
        "delta_time": {"unit": "s"}}
    )
    @damast.core.output({"speed": {"representation_type": float, "description": "speed of object", "unit": "km / h"}})
    def transform(self,
                  df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        """
        Compute distance between adjacent messages
        """
        dataframe = df.lazyframe

        delta_distance = self.get_name("delta_distance")
        delta_time = self.get_name("delta_time")

        df.lazyframe = dataframe.filter(pl.col(delta_time) != 0).with_columns(
                (pl.col(delta_distance) / (pl.col(delta_time)/3600.0)).alias(self.get_name("speed"))
        )
        return df


class Heading(PipelineElement):
    """
    Given a dataframe which computes the heading from known lat lon deltas
    """

    LOCALITY: ClassVar[str | None] = "group"

    @damast.core.describe("Compute the heading between lat/lon given positions")
    @damast.core.input({"group": {"representation_type": int},
                        "sort": {},
                        "lat": {"unit": "deg" },
                        "lon": {"unit": "deg" }})
    @damast.core.output({
        "heading": {"description": "heading between two locations", "representation_type": float, "unit": "rad"},
        "delta_heading": {"description": "delta_heading between two locations", "representation_type": float, "unit": "rad"},
        "angular_velocity": { "description": "angular velocity", "representation_type": float, "unit": "rad / s"}
    })
    def transform(self,
                  df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        """
        Compute distance between adjacent messages
        """
        dataframe = df.lazyframe

        group = self.get_name("group")
        sort_column = self.get_name("sort")

        in_lat = self.get_name("lat")
        in_lon = self.get_name("lon")

        # output
        heading = self.get_name("heading")
        delta_heading = self.get_name("delta_heading")
        angular_velocity = self.get_name("angular_velocity")

        delta_lon = "delta_lon"
        next_lat = "next_lat"
        next_time = "_next_time"

        # The initial bearing from each position to the same object's next one - so an object's
        # last position, having no next one, has no heading and is dropped
        dataframe = dataframe.sort(group, sort_column).with_columns(
                    (pl.col(in_lon).shift(-1).over(group) - pl.col(in_lon)).alias(delta_lon),
                    pl.col(in_lat).shift(-1).over(group).alias(next_lat),
                    pl.col(sort_column).shift(-1).over(group).alias(next_time)
                ).filter(
                    pl.col(next_lat).is_not_null()
                )

        # A step of zero length (the position repeated) has no bearing - arctan2(0, 0) would read
        # as due north. Such a step keeps the object's last course, or its next one before it
        # first moves; an object that never moves has no heading.
        moved = (pl.col(delta_lon) != 0) | (pl.col(next_lat) != pl.col(in_lat))
        dataframe = dataframe.with_columns(
            pl.when(moved).then(pl.arctan2(
                # X component
                pl.col(delta_lon).radians().sin() * pl.col(next_lat).radians().cos(),
                # Y component
                pl.col(in_lat).radians().cos() * pl.col(next_lat).radians().sin() -
                pl.col(in_lat).radians().sin() * pl.col(next_lat).radians().cos() * pl.col(delta_lon).radians().cos()
            )).forward_fill().backward_fill().over(group).alias(heading)
        ).drop(delta_lon, next_lat)

        # per object: the first heading of an object has nothing to change from, so it is dropped
        # below rather than compared with the previous object's last one; without a heading there
        # is no change of it.
        # A step's bearing is the course at its middle, so the change between two steps takes from
        # the middle of the one to the middle of the other: half the time from the previous
        # position to the next one - not the incoming step's time, which differs when the
        # positions come at irregular intervals.
        dataframe = dataframe.sort(group, sort_column).with_columns(
                    wrapped_angle(pl.col(heading).diff()).over(group).fill_null(0.0).alias(delta_heading),
                    ((pl.col(next_time) - pl.col(sort_column).shift(1).over(group))
                      .dt.total_seconds(fractional=True) / 2).alias("_delta_time")
                )

        dataframe = dataframe.with_columns(
                        (pl.col(delta_heading) / pl.col("_delta_time")).alias(angular_velocity)
                    )

        df.lazyframe = dataframe.filter(
                    pl.col("_delta_time").is_not_null()
                ).drop("_delta_time", next_time)

        return df

class AngularVelocity(PipelineElement):
    """
    Given heading compute the angular velocity
    """

    LOCALITY: ClassVar[str | None] = "group"

    def __init__(self):
        pass

    @damast.core.describe("Compute the angular velocity in radians/s")
    @damast.core.input({"group": {"representation_type": int},
                        "heading": { "representation_type": float, "unit": "rad" },
                        "time": { } # "representation_type": pl.Datetime }
    })
    @damast.core.output({"angular_velocity": {"description": "angular velocity", "representation_type": float,
                                              "unit": "rad / s"}})
    def transform(self,
                  df: AnnotatedDataFrame) -> AnnotatedDataFrame:

        group = self.get_name("group")
        heading = self.get_name("heading")
        time = self.get_name("time")

        dataframe = df.with_columns(
            wrapped_angle(pl.col(heading).diff()).over(group).alias("_delta_heading"),
            pl.col(time).diff().dt.total_seconds().over(group).alias("_delta_time")
        )

        df.lazyframe = dataframe.with_columns(
            (pl.col("_delta_heading") / pl.col("_delta_time")).alias("angular_velocity")
        ).drop("_delta_heading").drop("_delta_time")

        return df



class KinematicFeatures(PipelineElement):
    """
    The movement of a vessel as model inputs without its position, ``ml_*`` columns of type Float64.

    - ``ml_speed``, ``ml_sog``: the speed derived from the positions and the reported speed over ground,
      clipped and scaled; a row without a reported speed (or with 102.3, 'not available') is dropped
    - ``ml_cog_sin``, ``ml_cog_cos``: the reported course; 0 for both when it is not available (360) or missing
    - ``ml_delta_time``, ``ml_delta_distance``: the gap to the previous row and the distance covered in it,
      capped at ``max_gap_s`` - the distance in proportion, so that the speed stays - so that the first row
      after a long gap does not stand out by orders of magnitude
    - ``ml_delta_heading``, ``ml_angular_velocity``: the change of the bearing between positions and its rate,
      the rate clipped at 0.2 rad/s
    - ``ml_nav_status_0`` ... ``ml_nav_status_8``, ``ml_nav_status_other``, ``ml_nav_status_undefined``: the
      reported navigational status, one-hot

    The scales are fixed physical ones rather than statistics fitted to a dataset, so that every dataset is
    transformed alike - a model trained on one source can be evaluated on another.

    The bearing of :class:`Heading` points from a row to the next position. With ``causal`` (default), the
    change of bearing and its rate are therefore taken one row later - so that an input never depends on a
    position after it, which a forecast would otherwise see ahead of time.

    Missing values become 0, as a model input cannot be missing.

    .. deprecated::
        Superseded by :meth:`KinematicsPipeline.features`, which composes the same inputs of generic
        steps. Kept so that pipelines saved with this step keep loading.

    :param max_gap_s: Longest gap between two rows that counts in full, in seconds
    :param causal: Whether to shift the change of bearing so that it only depends on earlier positions
    """

    LOCALITY: ClassVar[str | None] = "group"

    max_gap_s: float
    causal: bool

    def __init__(self, max_gap_s: float = 300.0, causal: bool = True):
        self.max_gap_s = max_gap_s
        self.causal = causal

    @damast.core.describe("Movement inputs without position")
    @damast.core.input({
        "group": {"representation_type": int},
        "sort": {},
        "sog": {"representation_type": float},
        "cog": {"representation_type": float},
        "nav_status": {"representation_type": int},
        "delta_time": {"representation_type": float},
        "delta_distance": {"representation_type": float},
        "speed": {"representation_type": float},
        "delta_heading": {"representation_type": float},
    })
    @damast.core.output({name: {"representation_type": float} for name in MOTION_FEATURES + NAV_STATUS_FEATURES})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        group, sort = self.get_name("group"), self.get_name("sort")
        sog, cog, nav_status = self.get_name("sog"), self.get_name("cog"), self.get_name("nav_status")
        delta_time, delta_distance = self.get_name("delta_time"), self.get_name("delta_distance")
        speed, delta_heading = self.get_name("speed"), self.get_name("delta_heading")

        turn = wrapped_angle(pl.col(delta_heading))
        if self.causal:
            turn = turn.shift(1).over(group)

        # within the gap that counts in full, the distance in proportion - so the speed is kept
        counted = pl.min_horizontal(pl.col(delta_time), pl.lit(self.max_gap_s))
        course = pl.col(cog).radians()
        course_known = pl.col(cog).is_not_null() & (pl.col(cog) >= 0) & (pl.col(cog) < 360)

        df.lazyframe = (
            df.lazyframe
            .filter(pl.col(sog).is_not_null() & (pl.col(sog) != SOG_NOT_AVAILABLE))
            .sort(group, sort)
            .with_columns(
                (pl.col(speed).clip(0, _SPEED_MAX_KMH) / _SPEED_SCALE_KMH).alias("ml_speed"),
                (pl.col(sog).clip(0, _SOG_MAX_KN) / SOG_SCALE_KN).alias("ml_sog"),
                pl.when(course_known).then(course.sin()).otherwise(0.0).alias("ml_cog_sin"),
                pl.when(course_known).then(course.cos()).otherwise(0.0).alias("ml_cog_cos"),
                (counted / self.max_gap_s).alias("ml_delta_time"),
                (pl.col(delta_distance) * counted / pl.col(delta_time) / _DISTANCE_SCALE_KM).alias("ml_delta_distance"),
                (turn / math.pi).alias("ml_delta_heading"),
                ((turn / pl.col(delta_time)).clip(-_TURN_RATE_MAX, _TURN_RATE_MAX) / _TURN_RATE_MAX)
                .alias("ml_angular_velocity"),
                *[(pl.col(nav_status) == code).fill_null(False).cast(pl.Float64).alias(f"ml_nav_status_{code}")
                  for code in NAV_STATUS_CODES],
                pl.col(nav_status).is_between(9, 14).fill_null(False).cast(pl.Float64).alias("ml_nav_status_other"),
                (pl.col(nav_status).is_null() | ~pl.col(nav_status).is_between(0, 14))
                .cast(pl.Float64).alias("ml_nav_status_undefined"),
            )
            # a missing input - e.g. the first row's gap - and a division by a gap of 0 become 0
            .with_columns([pl.col(name).cast(pl.Float64).fill_nan(None).fill_null(0.0) for name in MOTION_FEATURES])
        )
        return df


class TrackCoordinates(PipelineElement):
    """
    The track of each vessel in local km: ``track_east_km`` and ``track_north_km``, cumulated from the
    steps between its positions.

    A step is taken on a sphere locally flat around it - east scaled by the cosine of its mean latitude,
    and across the antimeridian the short way round. The change of these coordinates over a horizon is the
    displacement east and north, e.g. as forecast target with ``target_reference="last_input"`` of
    :class:`damast.data_handling.accessors.GroupWindowAccessor`. They are continuous along a track, so a
    linear interpolation of them is a linear interpolation between positions.

    .. note::
        Their value tells where a vessel is - as model input, it ties a model to the region it was
        trained on.
    """

    LOCALITY: ClassVar[str | None] = "group"

    @damast.core.describe("Track of each vessel in local east/north km")
    @damast.core.input({
        "group": {},
        "sort": {},
        "lat": {"unit": "deg"},
        "lon": {"unit": "deg"},
    })
    @damast.core.output({"track_east_km": {"representation_type": float, "unit": "km"},
                         "track_north_km": {"representation_type": float, "unit": "km"}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        group, sort = self.get_name("group"), self.get_name("sort")
        lat, lon = self.get_name("lat"), self.get_name("lon")

        step_lon = (pl.col(lon).diff() + 180) % 360 - 180
        mean_lat = (pl.col(lat) + pl.col(lat).shift(1)) / 2
        km_per_degree = math.pi / 180 * EARTH_RADIUS_IN_KM

        df.lazyframe = (
            df.lazyframe
            .sort(group, sort)
            .with_columns(
                (step_lon * km_per_degree * mean_lat.radians().cos()).fill_null(0.0).cum_sum().over(group)
                .alias(self.get_name("track_east_km")),
                (pl.col(lat).diff() * km_per_degree).fill_null(0.0).cum_sum().over(group)
                .alias(self.get_name("track_north_km")),
            )
        )
        return df


class CappedGap(PipelineElement):
    """
    The gap between two rows capped at ``max_gap_s``, and the distance covered in it in proportion -
    so that the speed stays: ``capped_delta_time = min(delta_time, max_gap_s)`` and
    ``capped_delta_distance = delta_distance * capped_delta_time / delta_time``.

    The first row after a long gap - e.g. a vessel out of reach of a receiver - then does not stand out
    by orders of magnitude.

    :param max_gap_s: Longest gap that counts in full, in seconds
    """

    LOCALITY: ClassVar[str | None] = PipelineElement.ROW_WISE

    max_gap_s: float

    def __init__(self, max_gap_s: float = 300.0):
        self.max_gap_s = max_gap_s

    @damast.core.describe("Gap and distance between rows, capped at a longest gap")
    @damast.core.input({"delta_time": {"representation_type": float}, "delta_distance": {"representation_type": float}})
    @damast.core.output({"capped_delta_time": {"representation_type": float, "unit": "s"},
                         "capped_delta_distance": {"representation_type": float, "unit": "km"}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        delta_time, delta_distance = self.get_name("delta_time"), self.get_name("delta_distance")
        counted = pl.min_horizontal(pl.col(delta_time), pl.lit(self.max_gap_s))

        df.lazyframe = df.lazyframe.with_columns(
            counted.alias(self.get_name("capped_delta_time")),
            (pl.col(delta_distance) * counted / pl.col(delta_time)).alias(self.get_name("capped_delta_distance")),
        )
        return df


class PositionJump(PipelineElement):
    """
    Whether a row's position jumped from the previous one: farther than a vessel can go in the time between them
    - an implied speed above ``max_speed_kn`` - over at least ``min_distance_km``, so that the noise of positions
    reported seconds apart does not count. A wrong position, or another vessel under the same MMSI, then marks
    the rows around it, e.g. as a task's segment breaks, which no window spans.

    :param max_speed_kn: Highest plausible speed, in knots
    :param min_distance_km: Shortest distance that counts as a jump, in km
    """

    LOCALITY: ClassVar[str | None] = PipelineElement.ROW_WISE

    #: Kilometres per hour of one knot
    KMH_PER_KN: ClassVar[float] = 1.852

    max_speed_kn: float
    min_distance_km: float

    def __init__(self, max_speed_kn: float = 50.0, min_distance_km: float = 0.5):
        self.max_speed_kn = max_speed_kn
        self.min_distance_km = min_distance_km

    @damast.core.describe("Whether a position jumped from the previous one")
    @damast.core.input({"speed": {"unit": "km / h"}, "delta_distance": {"unit": "km"}})
    @damast.core.output({"position_jump": {"representation_type": bool}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        df.lazyframe = df.lazyframe.with_columns(self._jump(pl.lit(self.max_speed_kn)))
        return df

    def _jump(self, max_speed_kn: pl.Expr) -> pl.Expr:
        """Whether a row's position jumped, with the highest plausible speed of its row in knots."""
        speed, delta_distance = self.get_name("speed"), self.get_name("delta_distance")
        jump = ((pl.col(speed) > max_speed_kn * self.KMH_PER_KN)
                & (pl.col(delta_distance) > self.min_distance_km)).fill_null(False)
        return jump.alias(self.get_name("position_jump"))


class VesselPositionJump(PositionJump):
    """
    A :class:`PositionJump` with the highest plausible speed of the vessel's group (:data:`VESSEL_GROUPS`, by its
    ``vessel_ship_type`` - see :meth:`KinematicsPipeline.vessel_groups`), ``max_speed_kn`` for any other vessel.

    The default limits are the speed screening of the EnvShip benchmark (Ma et al., arXiv 2606.15240): 35 kn for
    cargo and tankers, 45 for passenger vessels, 25 for fishing and 20 for tugs and service vessels, 55 otherwise.

    :param max_speed_kn: Highest plausible speed of a vessel of no group in ``group_max_speed_kn``, in knots
    :param min_distance_km: Shortest distance that counts as a jump, in km
    :param group_max_speed_kn: Highest plausible speed per vessel group, in knots
    """

    #: Highest plausible speed per vessel group, in knots
    GROUP_MAX_SPEED_KN: ClassVar[dict[str, float]] = {
        "cargo": 35.0,
        "passenger": 45.0,
        "fishing": 25.0,
        "tug_service": 20.0,
    }

    group_max_speed_kn: dict[str, float]

    def __init__(self,
                 max_speed_kn: float = 55.0,
                 min_distance_km: float = 0.5,
                 group_max_speed_kn: dict[str, float] | None = None):
        super().__init__(max_speed_kn=max_speed_kn, min_distance_km=min_distance_km)
        self.group_max_speed_kn = dict(self.GROUP_MAX_SPEED_KN if group_max_speed_kn is None else group_max_speed_kn)
        unknown = sorted(set(self.group_max_speed_kn) - set(VESSEL_GROUPS))
        if unknown:
            raise ValueError(f"{self.__class__.__name__}.__init__: unknown vessel groups {unknown},"
                             f" not in {list(VESSEL_GROUPS)}")

    @damast.core.describe("Whether a position jumped from the previous one, by the speed of the vessel's group")
    @damast.core.input({"speed": {"unit": "km / h"}, "delta_distance": {"unit": "km"}, "vessel_ship_type": {}})
    @damast.core.output({"position_jump": {"representation_type": bool}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        limits = {code: speed_kn
                  for group, speed_kn in self.group_max_speed_kn.items()
                  for code in VESSEL_GROUPS[group]}
        max_speed_kn = (pl.col(self.get_name("vessel_ship_type"))
                        .replace_strict(limits, default=self.max_speed_kn, return_dtype=pl.Float64))

        df.lazyframe = df.lazyframe.with_columns(self._jump(max_speed_kn))
        return df


class KinematicsPipeline:
    """
    Pipelines of a vessel's movement: the kinematics between consecutive positions (:meth:`kinematics`), and
    from them the model inputs without position (:meth:`features`).

    Example:

        .. highlight:: python
        .. code-block:: python

            pipeline = KinematicsPipeline.kinematics("kinematics", base_dir)
            pipeline.extend(KinematicsPipeline.features("features", base_dir))
    """

    @classmethod
    def kinematics(cls,
                   name: str,
                   base_dir: str | Path,
                   *,
                   group: str = "mmsi",
                   time: str = "timestamp",
                   lat: str = "latitude",
                   lon: str = "longitude") -> DataProcessingPipeline:
        """
        The kinematics between consecutive positions of each vessel: ``delta_time`` (s), ``delta_distance``
        (km), ``speed`` (km/h), the bearing to the next position ``course_heading`` (rad) - mapped away from
        ``heading``, which AIS reports as the true heading - with its change ``delta_heading`` and
        ``angular_velocity``.

        A vessel's first position has no distance and its last no bearing - both are dropped. Of several
        positions a vessel reports for the same time, only the first in the order of all columns is kept
        (``unique_positions``): with them, the kinematics would depend on the order of the duplicates, and
        a time difference of zero would divide the distance.

        :param name: Name of the pipeline
        :param base_dir: Base directory of the pipeline
        :param group: Column of the vessel
        :param time: Column of the time
        :param lat: Column of the latitude, in degrees
        :param lon: Column of the longitude, in degrees
        :return: The pipeline, e.g. to extend another one with
        """
        return (
            DataProcessingPipeline(name=name, base_dir=base_dir)
            .add("unique_positions", DropDuplicates([group, time]))
            .add("delta_time", AddDeltaTime(),
                 name_mappings={"group": group, "time_column": time})
            .add("delta_distance", DeltaDistance(x_shift=True, y_shift=True),
                 name_mappings={"group": group, "sort": time, "x": lat, "y": lon, "out": "delta_distance"})
            .add("speed", Speed(),
                 name_mappings={"delta_distance": "delta_distance", "delta_time": "delta_time"})
            .add("course_heading", Heading(),
                 name_mappings={"group": group, "sort": time, "lat": lat, "lon": lon, "heading": "course_heading"})
        )

    @classmethod
    def features(cls,
                 name: str,
                 base_dir: str | Path,
                 max_gap_s: float = 300.0,
                 *,
                 group: str = "mmsi",
                 time: str = "timestamp") -> DataProcessingPipeline:
        """
        The movement of a vessel as model inputs without its position - :data:`MOTION_FEATURES` and the
        one-hot navigational status :data:`NAV_STATUS_FEATURES` - from the columns of :meth:`kinematics`
        and the reported ``sog``, ``cog`` and ``nav_status``.

        The same inputs as :class:`KinematicFeatures`, composed of generic steps:

        - rows without a reported speed over ground (null or 102.3, 'not available') are dropped
        - ``ml_speed``, ``ml_sog``: the derived and the reported speed, clipped and scaled (:class:`Rescale`)
        - ``ml_delta_time``, ``ml_delta_distance``: the gap and the distance covered, capped at ``max_gap_s``
          (:class:`CappedGap`)
        - ``ml_delta_heading``, ``ml_angular_velocity``: the change of the bearing and its rate - taken one
          row later (:class:`Lag`), as :class:`Heading`'s bearing points to the next position, so that an
          input never depends on a later position
        - ``ml_cog_sin``, ``ml_cog_cos``: the reported course, 0 for both if not available
          (:class:`AngleComponents`)
        - ``ml_nav_status_*``: the reported navigational status, one-hot (:class:`OneHot`)
        - a missing motion input becomes 0 (:class:`AddUndefinedValue`)

        The scales are fixed physical ones rather than statistics fitted to a dataset, so that every dataset
        is transformed alike - a model trained on one source can be evaluated on another.

        :param name: Name of the pipeline
        :param base_dir: Base directory of the pipeline
        :param max_gap_s: Longest gap between two rows that counts in full, in seconds
        :param group: Column of the vessel
        :param time: Column of the time
        :return: The pipeline, e.g. to extend another one with
        """
        pipeline = (
            DataProcessingPipeline(name=name, base_dir=base_dir)
            .add("sog_available", Filter("!=", SOG_NOT_AVAILABLE),
                 name_mappings={"x": "sog"})
            .add("causal_delta_heading", Lag(1),
                 name_mappings={"group": group, "sort": time, "x": "delta_heading", "out": "causal_delta_heading"})
            .add("capped_gap", CappedGap(max_gap_s=max_gap_s))
            .add("causal_turn_rate", Ratio(),
                 name_mappings={"x": "causal_delta_heading", "y": "delta_time", "out": "causal_turn_rate"})
        )

        rescaled = {
            "ml_speed": ("speed", Rescale(0, _SPEED_MAX_KMH, _SPEED_SCALE_KMH)),
            "ml_sog": ("sog", Rescale(0, _SOG_MAX_KN, SOG_SCALE_KN)),
            "ml_delta_time": ("capped_delta_time", Rescale(divisor=max_gap_s)),
            "ml_delta_distance": ("capped_delta_distance", Rescale(divisor=_DISTANCE_SCALE_KM)),
            "ml_delta_heading": ("causal_delta_heading", Rescale(divisor=math.pi)),
            "ml_angular_velocity": ("causal_turn_rate", Rescale(-_TURN_RATE_MAX, _TURN_RATE_MAX, _TURN_RATE_MAX)),
        }
        for feature, (column, step) in rescaled.items():
            pipeline.add(feature, step, name_mappings={"x": column, "out": feature})

        pipeline.add("ml_cog", AngleComponents(unit="deg", lower=0, upper=360),
                     name_mappings={"x": "cog", "sin": "ml_cog_sin", "cos": "ml_cog_cos"})

        # 0...8 each, 9...14 (reserved) as 'other', anything else - 15 among them - as 'undefined'
        status = {str(code): [code] for code in NAV_STATUS_CODES} | {"other": list(range(9, 15))}
        columns = {f"{{{{x}}}}_{name}": f"ml_nav_status_{name}" for name in status}
        columns["{{x}}_unmatched"] = "ml_nav_status_undefined"
        pipeline.add("ml_nav_status", OneHot(status, unmatched=True),
                     name_mappings={"x": "nav_status", **columns})

        for feature in MOTION_FEATURES:
            pipeline.add(f"{feature}_defined", AddUndefinedValue(0.0), name_mappings={"x": feature})

        return pipeline

    @classmethod
    def vessel_groups(cls,
                      name: str,
                      base_dir: str | Path,
                      *,
                      group: str = "mmsi",
                      ship_type: str = "ship_type") -> DataProcessingPipeline:
        """
        The group of each vessel (:data:`VESSEL_GROUPS`) as one-hot model inputs :data:`VESSEL_GROUP_FEATURES` -
        from its most common reported ship type (``vessel_ship_type``), 'not available' (0) only if it reports
        no other.

        :param name: Name of the pipeline
        :param base_dir: Base directory of the pipeline
        :param group: Column of the vessel
        :param ship_type: Column of the ship type codes, e.g. as `AISLakeInput` decodes them
        :return: The pipeline, e.g. to extend another one with
        """
        columns = {f"{{{{x}}}}_{group_name}": f"ml_vessel_group_{group_name}" for group_name in VESSEL_GROUPS}
        columns["{{x}}_unmatched"] = "ml_vessel_group_other"

        return (
            DataProcessingPipeline(name=name, base_dir=base_dir)
            .add("vessel_ship_type", GroupMode(unavailable=0),
                 name_mappings={"group": group, "x": ship_type, "out": "vessel_ship_type"})
            .add("ml_vessel_group", OneHot(VESSEL_GROUPS, unmatched=True),
                 name_mappings={"x": "vessel_ship_type", **columns})
        )

    @classmethod
    def context(cls,
                name: str,
                base_dir: str | Path,
                land_masks: list[str | Path],
                anchorages: str | Path,
                *,
                opening_angle_deg: float = 45.0,
                look_ahead_s: float = 1800.0,
                max_distance_km: float = 20.0,
                rays: int = 5,
                land_masks_sha256: list[str] | None = None,
                anchorages_sha256: str | None = None,
                lat: str = "latitude",
                lon: str = "longitude",
                sog: str = "sog",
                cog: str = "cog") -> DataProcessingPipeline:
        """
        What lies ahead of a vessel as model inputs
        :data:`damast.domains.maritime.transformers.context.CONTEXT_FEATURES`: the coast in a cone of
        ``opening_angle_deg`` along its course (:class:`CoastLookAhead`), the pull of an anchorage ahead (:class:`AnchorageAttraction`), and the steering both make likely (:class:`SteeringForce`).

        :param name: Name of the pipeline
        :param base_dir: Base directory of the pipeline
        :param land_masks: The land masks of the regions, see :class:`damast.domains.maritime.geography.LandMask`
        :param anchorages: The anchorages, a CSV with ``latitude`` and ``longitude``
        :param opening_angle_deg: Width of the cone ahead, in degrees
        :param look_ahead_s: Time ahead, in seconds - the cone reaches as far as the vessel gets in it
        :param max_distance_km: Longest reach of the cone, in km
        :param rays: Number of rays across the cone
        :param land_masks_sha256: The land masks' SHA-256 as recorded, checked - None to take them as they are
        :param anchorages_sha256: The anchorages' SHA-256 as recorded, checked - None to take it as it is
        :return: The pipeline, e.g. to extend another one with
        """
        cone = {
            "opening_angle_deg": opening_angle_deg,
            "look_ahead_s": look_ahead_s,
            "max_distance_km": max_distance_km,
        }
        positions = {"lat": lat, "lon": lon, "sog": sog, "cog": cog}
        return (
            DataProcessingPipeline(name=name, base_dir=base_dir)
            .add("coast_ahead", CoastLookAhead(land_masks=land_masks, land_masks_sha256=land_masks_sha256, rays=rays,
                                               **cone),
                 name_mappings=positions)
            .add("anchorage_ahead", AnchorageAttraction(anchorages=anchorages, anchorages_sha256=anchorages_sha256,
                                                        **cone),
                 name_mappings=positions)
            .add("steering", SteeringForce())
        )
