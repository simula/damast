"""
Module which collects transformers that add / augment the existing data
"""
import datetime
import logging
from enum import Enum
from logging import Logger, getLogger
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.spatial import cKDTree
from sklearn.neighbors import BallTree

import damast.core
from damast.core import AnnotatedDataFrame
from damast.core.dataprocessing import PipelineElement
from damast.core.types import DataFrame, XDataFrame
from damast.utils import fromisoformat
from damast.utils.time import Time

__all__ = [
    "AddDeltaTime",
    "AddLocalIndex",
    "AddTimestamp",
    "AddUndefinedValue",
    "BallTreeAugmenter",
    "JoinDataFrameByColumn",
    "MultiplyValue",
    "ParseTimestamp",
    "SphericalKDTreeAugmenter"
]

_log: Logger = getLogger(__name__)


class JoinDataFrameByColumn(PipelineElement):
    """
    Add a column to an input dataframe by merging it with another dataset.

    :param dataset: Path to `.csv/.hdf5`-file or a `polars.dataframe.LazyFrame`.
    :param right_on: Column from `dataset` to use for joining data
    :param dataset_column: Name of column in `dataset` to add
    :param col_name: Name of augmented column
    :param sep: Separator in CSV file

    .. note::
        :code:`right_on` will not be added as a new column in the transformed dataset
    """

    class JoinHowType(str, Enum):
        INNER = 'inner'
        LEFT = 'left'
        RIGHT = 'right'
        FULL = 'full'
        SEMI = 'semi'
        ANTI = 'anti'
        CROSS = 'cross'

    right_on: str
    dataset_column: str
    join_how: JoinHowType

    dataset: DataFrame | Path

    def __init__(self,
                 dataset: str | Path | XDataFrame,
                 right_on: str,
                 dataset_column: str,
                 how: JoinHowType = JoinHowType.LEFT,
                 sep: str = ";"):
        self.right_on: str = right_on
        self.dataset_column = dataset_column
        self.join_how = how

        # Load vessel type map
        if type(dataset) in [str, Path]:
            dataset = self.load_data(filename=dataset, sep=sep)

        # Check that the columns exist in dataset
        for col_name in [self.right_on, self.dataset_column]:
            if col_name not in dataset.columns:
                raise KeyError(f"Missing column: '{col_name}' in vessel type information: '{dataset.head()}'"
                               " - available are {','.join(vessel_type_data.columns)}")

        column_dtype = XDataFrame(dataset).dtype(self.dataset_column)
        if int not in [column_dtype, column_dtype.to_python()]:
            raise ValueError(f"{self.__class__.__name__}.__init__:"
                             f" column '{self.dataset_column}' must be of type int, "
                             f", but was: {column_dtype}")

        self.dataset = dataset

    @classmethod
    def load_data(cls,
                  filename: str | Path, sep: str) -> DataFrame:
        """
        Load dataset from file

        :param filename: The input file (or path)
        :param sep: Separator in csv
        :return: A `DataFrame` with the data
        """
        try:
            return XDataFrame.open(path=filename, sep=sep)
        except FileNotFoundError as e:
            raise RuntimeError(f"{cls}: Vessel type information not accessible -- {e}")

    @damast.core.input({"x": {}})
    @damast.core.output({"out": {}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        """
        Join datasets by column "x".
        Adds column "out".

        :returns: DataFrame with added column
        """
        other_df = self.dataset.select(
                pl.col(self.right_on),
                pl.col(self.dataset_column)
        ).lazy()

        dataframe = df.lazyframe.join(
                other=other_df,
                left_on=self.get_name("x"),
                right_on=self.right_on,
                #validate='1:1',
                #https://docs.pola.rs/api/python/stable/reference/dataframe/api/polars.DataFrame.join.html
                how=self.join_how.value
            )

        df.lazyframe = dataframe.rename({self.dataset_column: self.get_name("out")})
        return df


class BallTreeAugmenter:
    """
    A class for distance computation using BallTree.

    Uses the `sklearn.neighbours.BallTree` to compute the distance for any n-dimensional
    feature. The BallTree is created prior to being passed in as the lambda function of a
    `DataFrame.add_virtual_column`. The object can later be depickled from the state,
    and one can retrieve any meta-data added to the class after construction.

    :param x: The points to use in the BallTree
    :param metric: The metric to use in the BallTree, for available metrics see:
        https://docs.scipy.org/doc/scipy/reference/spatial.distance.html
    """

    _tree: BallTree
    _metric: str
    _modified: datetime.datetime

    def __init__(self, x: npt.NDArray[np.float64], metric: str):
        self._tree = BallTree(x, metric=metric)
        self._metric = metric
        self.__name__ = f"Balltree_{self._metric}"
        self._modified = datetime.datetime.now()

    def update_balltree(self, x: npt.NDArray[np.float64]):
        """
        Replace points in the Balltree

        :param x: (npt.NDArray[np.float64]): The new points
        """
        logger = logging.getLogger("damast")
        if not np.allclose(self._tree.get_arrays()[0], x):
            logger.debug("Recreating balltree with new inputs")
            self._tree = BallTree(x, metric=self._metric)
            self._modified = datetime.datetime.now()
        else:
            logger.debug("No points to update in balltree")

    def __call__(self, x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        Compute distances between the Balltree and each entry in `x`"""
        # polars may pass empty batches, which BallTree.query rejects
        if len(x) == 0:
            return np.empty(0, dtype=np.float64)
        return self._tree.query(np.vstack([x, y]).T, return_distance=True)[
            0].reshape(-1)

    @property
    def modified(self) -> datetime.datetime:
        """
        Last time the underlying BallTree was modified
        """
        return self._modified


class SphericalKDTreeAugmenter:
    """
    distance computation using k-D-tree on 3-D unit vectors.

    :param x: reference points (for example anchorages), (n, 2)-shaped array of (latitude, longitude) in radians
    :param workers: number of threads for query. -1 uses all available
    """

    def __init__(self, x: npt.NDArray[np.float64], workers: int = 1):
        # Fail if no data:
        if len(x) == 0:
            raise ValueError(f"Found array with 0 sample(s) (shape={x.shape}) while a minimum of 1 is required.")
        self._tree = cKDTree(self.unit_vectors(x[:, 0], x[:, 1]))
        self._workers = workers

    @staticmethod
    def unit_vectors(latitude: npt.NDArray[np.float64], longitude: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        cos_latitude = np.cos(latitude)
        return np.column_stack([cos_latitude * np.cos(longitude), cos_latitude * np.sin(longitude), np.sin(latitude)])

    def __call__(self, x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        Calculate angle in radians, between each position (for example ship coordinates) and the
        nearest reference point (for example anchorages).

        :param x: Latitudes of the positions (e.g. vessels), in radians
        :param y: Longitudes of the positions, in radians
        :return: angle in radians (unit sphere, so for distance, must multiply angle with Earth's radius)
        """
        if len(x) == 0:
            return np.empty(0, dtype=np.float64)
        chord = self._tree.query(self.unit_vectors(x, y), workers=self._workers)[0]
        return 2.0 * np.arcsin(np.minimum(chord / 2.0, 1.0))


class AddUndefinedValue(PipelineElement):
    """
    Replace missing and Not Available (NA) entries in a column with a given value.

    :param fill_value: The value replacing NA
    """
    _fill_value: Any

    def __init__(self, fill_value: Any):
        """Constructor"""
        self._fill_value = fill_value

    @property
    def fill_value(self):
        return self._fill_value

    @damast.core.describe("Fill undefined values")
    @damast.core.input({"x": {}})
    @damast.core.output({"x": {}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        """
        Fill in values for NA and missing entries
        """
        mapped_name = self.get_name("x")
        df.lazyframe = df.lazyframe.with_columns(
                pl.col(mapped_name).fill_null(self.fill_value).alias(mapped_name),
            ).with_columns(
                pl.col(mapped_name).fill_nan(self.fill_value).alias(mapped_name)
            )
        return df


class AddLocalIndex(PipelineElement):
    """
    Compute the local index of an entry in a given group (sorted by a given column).

    Also compute the reverse index, i.e. how many entries in the group are after this message
    """

    @damast.core.describe("Compute the local index for a timeseries (group)")
    @damast.core.input({"group": {"representation_type": int},
                        "sort": {}})
    @damast.core.output({"local_index": {"representation_type": int},
                         "reverse_{{local_index}}": {"representation_type": int}})
    def transform(self, df: damast.core.AnnotatedDataFrame) -> damast.core.AnnotatedDataFrame:
        dataframe = df.lazyframe

        group_column = self.get_name("group")
        sort_column = self.get_name("sort")

        df.lazyframe = dataframe\
                .sort(group_column, sort_column)\
                .with_columns(
                    pl.int_range(pl.len()).over(group_column).alias(self.get_name("local_index")),
                    pl.int_range(start=pl.len()-1, end=-1, step=-1).over(group_column).alias(self.get_name("reverse_{{local_index}}"))
                )

        return df


class AddDeltaTime(PipelineElement):
    """
    Compute the delta time between two subsequent timestamps
    """

    @damast.core.describe("Compute the delta time in s between two subsequent timestamps")
    @damast.core.input({"group": {"representation_type": int},
                        "time_column": {}})
    @damast.core.output({"delta_time": {"representation_type": float, "unit": "s"}})
    def transform(self, df: damast.core.AnnotatedDataFrame) -> damast.core.AnnotatedDataFrame:
        dataframe = df.lazyframe

        group_column = self.get_name("group")
        time_column = self.get_name("time_column")

        if isinstance(dataframe.compat.dtype(time_column), pl.Float64) or isinstance(dataframe.compat.dtype(time_column), pl.Int64):
            dataframe = dataframe\
                 .sort(group_column, time_column)\
                 .with_columns(
                     pl.from_epoch(pl.col(time_column), time_unit="s").diff().dt.total_seconds(fractional=True).over(group_column).alias('delta_time')
                 )
        else:
            dataframe = dataframe\
                 .sort(group_column, time_column)\
                 .with_columns(
                     pl.col(time_column).diff().dt.total_seconds(fractional=True).over(group_column).alias('delta_time')
                 )

        dataframe = dataframe\
             .sort(group_column, time_column)\
             .with_columns(
                pl.col('delta_time').fill_null(0).alias('delta_time')
             )

        df.lazyframe = dataframe
        return df


def convert_to_datetime(date_string: str) -> float:
    """
    Convert date-time to timestamp (float)

    :param date_string: String representation of date, expected format is of iso8601 format
    :return: Time-stamp as float. Returns `nan`
    """
    try:
        return datetime.datetime.timestamp(
            fromisoformat(date_string)
        )
    except TypeError:
        return float(np.nan)


class AddTimestamp(PipelineElement):
    """
    Add the timestamp from date Time UTC in s

    If timestamp is not supplied for a row add ``NaN``
    """

    @damast.core.describe("Add Timestamp")
    @damast.core.input({"from": {"representation_type": str}})
    @damast.core.output({"to": {"representation_type": float, 'unit': 's'}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        """
        Add timestamp from datetime (UTC)
        """
        from_mapped_name = self.get_name("from")
        to_mapped_name = self.get_name("to")

        df.lazyframe = df.lazyframe.with_columns(
                (pl.col(from_mapped_name).str.to_datetime().dt.timestamp("ms")/1000.0).alias(to_mapped_name)
        )
        return df


class ParseTimestamp(PipelineElement):
    """
    Turn a column into a datetime: text is parsed, dates are taken at midnight, numbers as epoch
    seconds - see `Time.parse_datetime`. A datetime column is left as it is.

    Args:
        format: strftime-like format of text timestamps, inferred if None - text without an offset is
            then read as UTC
    """

    def __init__(self, format: str | None = None):
        self.format = format

    @damast.core.describe("Parse the timestamp into a datetime")
    @damast.core.input({"timestamp": {}})
    @damast.core.output({"timestamp": {}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        column = self.get_name("timestamp")
        dtype = df.lazyframe.collect_schema()[column]

        df.lazyframe = df.lazyframe.with_columns(Time.parse_datetime(column, dtype, self.format))
        df.metadata[column].representation_type = df.lazyframe.collect_schema()[column]
        return df


class MultiplyValue(PipelineElement):
    """
    Multiply a column by a value.

    :param multiply_value: The value to use to multiply
    """
    _mul_value: Any

    def __init__(self, mul_value: Any):
        """Constructor"""
        self._mul_value = mul_value

    @property
    def mul_value(self):
        return self._mul_value

    @damast.core.describe("Multiply a column by a given values")
    @damast.core.input({"x": {}})
    @damast.core.output({"x": {}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        """
        Multiply a column by a given value
        """
        mapped_name = self.get_name("x")
        df.lazyframe = df.lazyframe.with_columns(
            (pl.col(mapped_name)*self.mul_value).alias(mapped_name)
        )
        return df


class ChangeTypeColumn(PipelineElement):
    """
    Create a new column with the new type of a given column.

    The new column name can be defined by providing a name_mapping for a column 'y'.
    If no name_mapping is provided the column's new name will be 'y'

    :param new_type: The new type of the column
    """
    new_type: Any

    def __init__(self, new_type: Any):
        """Constructor"""
        if isinstance(new_type, pl.datatypes.classes.DataTypeClass):
            self.new_type = new_type
        elif type(new_type) is str:
            polar_type = new_type.capitalize()
            if not hasattr(pl.datatypes.classes, polar_type):
                raise TypeError(f"Type {new_type} has not correspondence in 'polars'")

            self.new_type = getattr(pl.datatypes.classes, polar_type)

    @damast.core.describe("Create a new column from an existing column but with a new type")
    @damast.core.input({"x": {}})
    @damast.core.output({"y": {}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        """
        Change the default type of a column
        """
        input_mapped_name = self.get_name("x")
        output_mapped_name = self.get_name("y")

        df.lazyframe = df.lazyframe.with_columns(
            pl.col(input_mapped_name).cast(self.new_type).alias(output_mapped_name)
        )
        return df
