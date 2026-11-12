import math

import polars as pl
import polars_h3

import damast.core
from damast.core import AnnotatedDataFrame
from damast.core.dataprocessing import PipelineElement
from damast.domains.maritime.math.spatial import EARTH_RADIUS_IN_KM

__all__ = [
    "AngularVelocity",
    "DeltaDistance",
    "Heading",
    "KinematicFeatures",
    "MOTION_FEATURES",
    "NAV_STATUS_FEATURES",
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
NAV_STATUS_FEATURES: list[str] = ([f"ml_nav_status_{code}" for code in NAV_STATUS_CODES]
                                  + ["ml_nav_status_other", "ml_nav_status_undefined"])

#: The movement inputs of `KinematicFeatures`, without the navigational status
MOTION_FEATURES: list[str] = ["ml_speed", "ml_delta_time", "ml_delta_distance", "ml_delta_heading",
                              "ml_angular_velocity", "ml_sog", "ml_cog_sin", "ml_cog_cos"]

# Scales of KinematicFeatures: a typical upper value of each, so that the inputs are of order 1
_SPEED_MAX_KMH = 100.0
_SPEED_SCALE_KMH = 50.0
_SOG_MAX_KN = 60.0
#: Scale of the speed over ground: ml_sog is the speed in units of this many knots
SOG_SCALE_KN: float = 30.0
_DISTANCE_SCALE_KM = 5.0
_TURN_RATE_MAX = 0.2  # rad/s, about 11 degrees per second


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
    @damast.core.output({"out": {"description": "distance to previous coordinate", "unit": "km"}})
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
                (pl.col(delta_distance) / (pl.col(delta_time)/3600.0)).alias("speed")
        )
        return df


class Heading(PipelineElement):
    """
    Given a dataframe which computes the heading from known lat lon deltas
    """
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
    def __init__(self):
        pass

    @damast.core.describe("Compute the angular velocity in radians/s")
    @damast.core.input({"group": {"representation_type": int},
                        "heading": { "representation_type": float, "unit": "rad" },
                        "time": { } # "representation_type": pl.Datetime }
    })
    @damast.core.output({"angular_velocity": {"description": "angular velocity", "unit": "rad / s"}})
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

    :param max_gap_s: Longest gap between two rows that counts in full, in seconds
    :param causal: Whether to shift the change of bearing so that it only depends on earlier positions
    """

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
