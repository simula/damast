"""
Module for creating generators for accessing sequences of data from a DataFrame
"""

import logging
import numbers
import random
import sys
import time
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from damast.core.types import DataFrame, XDataFrame
from damast.ml import keras
from damast.utils.time import Duration

__all__ = [
    "GroupSequenceAccessor",
    "GroupWindowAccessor",
    "SequenceIterator",
    "partition_sizes"
]
logger = logging.getLogger("damast")


if sys.platform == "darwin":
    # Handle "Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead"
    def _mps_precision(data):
        if data.dtype == np.float64:
            return data.astype(np.float32)
        return data
else:
    def _mps_precision(data):
        return data


def _check_single_dtype(df: DataFrame, columns: list[str], kind: str, owner: str):
    """
    Ensure that all columns share one datatype, so that they can be stacked into a single array.

    :param df: The dataframe holding the columns
    :param columns: Names of the columns to check
    :param kind: Label of the columns for the error message, e.g. "Features"
    :param owner: Name of the calling class for the error message
    """
    datatypes = [XDataFrame(df).dtype(c) for c in columns]
    for dtype in datatypes:
        if dtype != datatypes[0]:
            raise ValueError(f"{owner}:"
                             f" {kind} {columns} do not have a consistent (single) datatype,"
                             f" got {datatypes}")


def _log_steps_per_epoch(steps_per_epoch: int):
    """Log the recommended steps per epoch, independent of the current log level."""
    current_level = logger.getEffectiveLevel()
    logger.setLevel(logging.INFO)
    logger.info(f'Recommended {steps_per_epoch=}')
    logger.setLevel(current_level)


def partition_sizes(number_of_items: int, ratios: list[float]) -> np.ndarray:
    """
    Split a number of items into partitions of the given relative sizes.

    Uses largest remainder rounding, so that the sizes always add up to ``number_of_items`` - plain
    rounding may not, e.g. 5 items at ``[0.5, 0.5]`` would yield 2 + 2.

    :param number_of_items: Total number of items to distribute
    :param ratios: Relative partition sizes (will be normalized, so that all elements sum to 1)
    :return: Size per partition, each within 1 of its exact share
    """
    exact_sizes = number_of_items * np.asarray(ratios, dtype=float) / sum(ratios)
    sizes = np.floor(exact_sizes).astype(int)
    remainder = number_of_items - sizes.sum()
    # 'remainder' items are still unassigned: give one each to the partitions
    # that lost the largest fraction when flooring
    sizes[np.argsort(sizes - exact_sizes, kind="stable")[:remainder]] += 1
    return sizes


class _GroupAccessorBase:
    """
    Common base of the accessors that sample from groups of a dataframe.

    :param df: The dataframe from which the data (train, test, ...) shall be extracted
    :param group_column: the name of the column that identifies the group
    :param groups: Dataframe listing the available groups in ``group_column``
    """

    def __init__(self, df: DataFrame, group_column: str, groups: pl.DataFrame):
        self.df = df
        self.group_column = group_column
        self.groups = groups

    def _group_values(self, groups: Any) -> list[Any]:
        """
        Get the plain group ids from any of the accepted forms of ``groups``: a list or array of ids
        (as returned by :func:`split_random`), a :class:`polars.Series`, or a dataframe holding ``group_column``.

        :param groups: The groups
        :return: List of group ids
        """
        if isinstance(groups, (pl.DataFrame, pl.LazyFrame)):
            groups = groups.lazy().select(self.group_column).collect()[self.group_column]
        return pl.Series(groups).to_list()

    def split_random(self, ratios: list[float]) -> list[list[Any]]:
        """
        Create ``N=len(ratios)`` groups of the dataframe, with given ratios, return the corresponding groups.

        The groups are based on :attr:`group_column`.

        :param ratios: List of relative partition sizes (will be normalized, so that all elements sum to 1
        :return: Following the ratios, returns lists of randomly sampled values from the id/group column
        """
        groups = self.groups[self.group_column].to_numpy().copy()

        random.shuffle(groups)
        number_of_groups = len(groups)

        from_idx = 0
        partitions = []
        for ps in partition_sizes(number_of_groups, ratios):
            to_idx = min(from_idx + ps, number_of_groups)
            partitions.append(groups[from_idx:to_idx])
            from_idx = to_idx

        return partitions


# https://www.tensorflow.org/tutorials/structured_data/time_series
class GroupSequenceAccessor(_GroupAccessorBase):
    """
    A generator that allows access to a length-limited sequence of a particular group.

    The resulting dataset (X) will have a shape of:
    :code:`(<batch_size>, <sequence_length>, <number-of-features>)`.

    The resulting targets (y) if requires will lead to a label dataset of shape
    :code:`(<batch_size>, <sequence_length>, <number-of-targets>)`.

    Per default the dataset is assumed to be sorted, e.g., typically in time-based order.
    One can name however use ``sort_columns``, to require sorting so that a sequence becomes a valid timeline.
    From the overall group-based sequence a random subsequence of given length is sampled.

    :param df: The dataframe from which the data (train, test, ...) shall be extracted.

        .. note::
            This can be the combined dataframe for train, test, validate since the generator allows to limit the group
            ids from which will be selected

    :param group_column: the name of the column that identifies the group
    :param sort_columns: Names of the columns that shall be used for sorting - if not set, no sorting will be done
    :param timeout_in_s: Searching for a sequence of a given length might fail, since the dataset might not contain data
        of the given length.
    """
    DEFAULT_TIMEOUT_IN_S: float = 30.0

    def __init__(self,
                 df: DataFrame,
                 group_column: str,
                 sort_columns: list[str] | None = None,
                 timeout_in_s: float = DEFAULT_TIMEOUT_IN_S):
        super().__init__(df=df, group_column=group_column, groups=df.unique(group_column))

        if sort_columns is not None:
            self.sort_columns = sort_columns if type(sort_columns) is list else [sort_columns]
        else:
            self.sort_columns = sort_columns

        self.timeout_in_s = timeout_in_s

    def to_keras_generator(self, features: list[str],
                           target: list[str] | None = None,
                           groups: list[str] | None = None,
                           sequence_length: int = 50,
                           sequence_forecast: int = 0,
                           batch_size: int = 1024,
                           shuffle: bool = False,
                           infinite: bool = False,
                           verbose: bool = True) -> keras.utils.Sequence:
        """
        Create a batch generator suitable as a Keras datasource.

        By default, the generator is infinite, i.e. it loops continuously over the data.
        Thus, you need to specify the :code:`"steps_per_epoch"` arg when fitting a Keras model,
        the :code:`"validation_steps"` when using it for validation, and :code:`"steps"` when
        calling the :code:`"predict"` method of a keras model.

        :param features: A list of features.
        :param target: The dependent or target column or a list of columns, if any.
        :param groups: A list of group ids for which sequence generation will be done - this must be a subset
            of the existing group value in the dataframe, see :func:`split_random`
        :param sequence_length: Required length of the to-be-generated sequence
        :param sequence_forecast: If target is given, this is the length of a forecasted sequence -
            for a sequence-to-sequence generator
        :param batch_size: Number of samples per chunk of data. This can be thought of as the batch size.
        :param shuffle: If True, shuffle a sequence - if sort_columns is given, the setting will have no effect
        :param infinite: If True, the generator is infinite, i.e. it loops continuously over the data.
            If False, the generator does only one pass over the data.
        :param verbose: If True, show an info on the recommended :code:`"steps_per_epoch"`
            based on the total number of samples and :code:`"batch_size"`.

        Example:

            .. highlight:: python
            .. code-block:: python

                from damast.data_handling.accessors import GroupSequenceAccessor
                import tensorflow.keras as K

                df = ...
                features = ['lat', 'lon']
                target = ['nav_status']

                gsa = GroupSequenceAccessor(df=df, group_column="mmsi", sort_columns=["timestamp"])
                train_ids, validate_ids, test_ids = gsa.split_random(ratios=[0.8, 0.1, 0.1])

                # Create a training generator
                train_generator = gsa.to_keras_generator(features=features, target=target,
                                                        sequence_length=50, sequence_forecast=1, batch_size=10)

                # Build a recurrent neural network model to deal with the sequence, e.g.,
                # to forecast the next sequence element
                nn_model = K.Sequential()
                nn_model.add(K.layers.SimpleRNN(2, return_sequences=True, input_shape=[50, 2])
                nn_model.add(K.layers.SimpleRNN(2, return_sequences=True))
                nn_model.add(K.layers.SimpleRNN(2))
                nn_model.compile(optimizer='sgd', loss='mse')

                nn_model.fit(x=train_generator, epochs=3, steps_per_epoch=645)
        """
        if verbose:
            _log_steps_per_epoch(np.ceil(len(self.df) / batch_size))

        # Sanity checks before creating generator
        # Check that all features have the same data-type
        _check_single_dtype(self.df, features, "Features", self.__class__.__name__)

        use_target = target is not None
        if use_target:
            _check_single_dtype(self.df, target, "Targets", self.__class__.__name__)

        if use_target:
            target = target if type(target) is list else [target]

            if sequence_forecast < 0:
                raise ValueError(f"{self.__class__.__name__}: Sequence forecast cannot be negative")
            if sequence_forecast == 0:
                raise ValueError(f"{self.__class__.__name__}: Cannot do extract targets with no sequence forecast")
        else:
            if sequence_forecast > 0:
                raise ValueError(f"{self.__class__.__name__}: Cannot do sequence forecast with no targets")

        if self.sort_columns is not None and shuffle:
            raise RuntimeError(f"{self.__class__.__name__}: Cannot sort and shuffle sequence at the same time")

        def _generator(features: list[str], target: list[str] | None,
                       groups: list[Any],
                       sequence_length: int, sequence_forecast: int,
                       chunk_size: int, shuffle: bool, infinite: bool,
                       ):
            """
            A generator function to yield the next sequence.

            If `targets` is not supplied, the generator has unlabeled data.
            Otherwise, the generator will provide labels for forecasting, i.e.
            taking samples from the group (after sequence length).

            :param features: List of feature name
            :param target: List of targets
            :param groups: List of groups from which sequences can be generated
            :param sequence_length: Required length of a sequence
            :param sequence_forecast: Length of the target sequence
            :param chunk_size: Number of sequences in a chunk (aka batch)
            :param shuffle: Whether the data (rows) in a sequence should be shuffled
            :param infinite: Run the generator infinitely, i.e. requires functions that use this generator to define
                a stopping criteria, e.g., steps_in_epoch
            """
            # Gather all columns in one list
            all_columns = features.copy()
            if self.sort_columns is not None:
                all_columns += self.sort_columns
            use_target = target is not None
            if use_target:
                target = target if type(target) is list else target
                all_columns += target
            else:
                # If no target, we are not forecasting
                sequence_forecast = 0
            all_columns = list(set(all_columns))

            groups = self._group_values(self.groups if groups is None else groups)

            while True:
                chunk = []
                target_chunk = []
                for i in range(chunk_size):
                    sequence: DataFrame = None
                    start_time = time.perf_counter()
                    sample_count = 0
                    sample_length = 0

                    # Find a valid subsequence, i.e. one with the given length
                    while not (time.perf_counter() - start_time) > self.timeout_in_s:
                        group = random.choice(groups)
                        # Since we will need the timeline later - we further deal with pandas DataFrame
                        # directly - thus, we do not use a copy of the DataFrame (only used columns)
                        sequence = self.df\
                                    .filter(pl.col(self.group_column) == group)\
                                    .select(all_columns)

                        # If sort columns are set, then ensure that the sorting is done
                        if self.sort_columns is not None:
                            sequence = sequence.sort(by=self.sort_columns)
                        elif shuffle:
                            sequence = sequence.sample(fraction=1)

                        if isinstance(sequence, DataFrame):
                            sequence = sequence.collect()

                        len_sequence = sequence.shape[0]
                        if len_sequence >= (sequence_length + sequence_forecast):
                            break

                        sample_count += 1
                        sample_length += len_sequence
                    if sequence is None or len_sequence < (sequence_length + sequence_forecast):
                        raise RuntimeError(f"{self.__class__.__name__}: could not identify a sufficiently long sequence"
                                           f" within given timeout of {self.timeout_in_s}:"
                                           f" mean length was {sample_length / sample_count}")

                    max_start_idx = len(sequence) - (sequence_length + sequence_forecast)
                    if max_start_idx == 0:
                        start_idx = 0
                    else:
                        start_idx = random.randint(0, max_start_idx)

                    sequence_window = sequence[start_idx:start_idx + sequence_length]
                    chunk.append(sequence_window[features].to_numpy())
                    # Target is a list of output "labels" in the ML sense
                    if use_target:
                        # Target is taken from the message "after" those in the window.
                        target_start_idx = start_idx + sequence_length
                        target_end_idx = target_start_idx + sequence_forecast

                        target_window = sequence[target_start_idx:target_end_idx][target]
                        if sequence_forecast == 1:
                            target_window = target_window[0]

                        # target it the last step in the timeline, so the last
                        target_chunk.append(target_window.to_numpy())

                X = _mps_precision(np.array(chunk))
                if use_target:
                    if np.lib.NumpyVersion(np.__version__) >= '2.0.0':
                        y = _mps_precision(np.array(target_chunk))
                    else:
                        y = _mps_precision(np.array(target_chunk, copy=False))
                    yield (X, y)
                else:
                    yield (X,)
                if not infinite:
                    break

        return _generator(features=features, target=target,
                          groups=groups, sequence_length=sequence_length, sequence_forecast=sequence_forecast,
                          chunk_size=batch_size, shuffle=shuffle, infinite=infinite)


class GroupWindowAccessor(_GroupAccessorBase):
    r"""
    A generator of fixed-duration windows of a group, resampled onto a regular time grid.

    While :class:`GroupSequenceAccessor` takes a fixed *number of samples* (aka rows in a timeseries),
    this accessor account for a fixed *time window* for inputs and output for a ``forecast_horizon``.
    This is independent of how many sample a group hold for this time window: each windows samples are interpolated onto equidistant
    time points.
    The resulting dataset (X) has a shape of
    :code:`(<batch_size>, <sequence_length>, <number-of-features>)`, and the targets (y) a shape of
    :code:`(<batch_size>, <forecast_length>, <number-of-targets>)`.

    Usage of a window is constrained: a window is only used if all consecutive rows of the group (including the forecast
    horizon) lie no further apart than ``max_gap``. Hence, an interpolation never bridges more than ``max_gap``.
    Window starts are drawn uniformly in time, not per row, so that periods of a high reporting rate are
    not favoured.

    Formally, let :math:`t_1 < \dots < t_n` be the observation times of a group, and

    * :math:`\Delta` = maximum admissible gap (``max_gap``)
    * :math:`H^{-}` = input window duration (``window``)
    * :math:`H^{+}` = forecast horizon (``forecast_horizon``)
    * :math:`L^{-}` = input sequence length (``sequence_length``)
    * :math:`L^{+}` = forecast sequence length (``forecast_length``)
    * :math:`H = H^{-} + H^{+}` = total horizon spanned by one window

    The group is split into maximal *segments* :math:`[a, b]` whose consecutive observations satisfy
    :math:`t_i - t_{i-1} \le \Delta`, and only those with :math:`b - a \ge H` are used.
    A window is a start :math:`t_0 \in [a, b - H]`, sampled on the grid

    .. math::
        \tau_l = \frac{l-1}{L^{-} - 1} H^{-}, \quad l = 1 \dots L^{-},
        \qquad
        \sigma_k = H^{-} + \frac{k}{L^{+}} H^{+}, \quad k = 1 \dots L^{+}

    so that the input spans the closed interval :math:`[t_0, t_0 + H^{-}]` and the targets lie in
    :math:`(t_0 + H^{-}, t_0 + H]`. Each value is the linear interpolation of the two observations
    bracketing its grid point; since :math:`[t_0, t_0 + H] \subseteq [a, b]`, those are never more
    than :math:`\Delta` apart, which bounds the resampling error by :math:`M \Delta^2 / 8` for a signal
    with :math:`|v''| \le M`.

    With ``infinite=True`` the group is drawn uniformly and :math:`t_0` uniformly over the union of its
    valid start intervals, i.e. uniformly in time rather than per row. With ``infinite=False`` each
    segment is tiled by its :math:`\lfloor (b - a) / H \rfloor` non-overlapping windows
    :math:`t_0 = a + jH`, so that every observation contributes to at most one target.

    .. warning::
        All features and targets are interpolated linearly, unless listed in ``step_columns``. Angular
        values such as course or heading wrap around at 360° and must be transformed beforehand, e.g.
        into their sine and cosine.

    Three variations of the above are opt-in:

    * ``step_columns`` are not interpolated but hold the value of the last row at or before each grid
      point - for indicator columns, e.g. a one-hot encoded status that must not be mixed, and for
      inputs that must not look ahead of their grid point.
    * ``target_reference="last_input"`` gives the targets relative to their value at the last input grid
      point :math:`t_0 + H^{-}` - e.g. the displacement from cumulative track coordinates.
    * With a ``label`` there is no forecast: y is the one-hot encoded ``label`` of the window's group,
      which must be the same in all rows of a group - groups with more than one label are left out. ``balance_by_label`` draws groups so that every
      class is equally likely.

    For an evaluation that is repeatable and covers each window once, :func:`tile_windows` lists the
    windows, which :func:`to_keras_generator` then takes as ``windows``.

    .. note::
        Only the timestamps are scanned upfront; each batch then fetches just the rows of its windows.
        With a file-backed :class:`polars.LazyFrame` this means reading the files once per batch - pass
        ``df.collect().lazy()`` if the data fits into memory.

    :param df: The dataframe from which the data (train, test, ...) shall be extracted
    :param group_column: the name of the column that identifies the group
    :param timestamp_column: the name of the time column, either of type :class:`polars.Datetime` or numeric
    """

    def __init__(self,
                 df: DataFrame | pl.DataFrame | XDataFrame,
                 group_column: str,
                 timestamp_column: str):
        if isinstance(df, XDataFrame):
            df = df.lazyframe
        df = df.lazy()
        super().__init__(df=df, group_column=group_column,
                         groups=df.select(group_column).unique().collect())
        self.timestamp_column = timestamp_column

    def to_keras_generator(self, features: list[str],
                           target: list[str] | None = None,
                           groups: list[Any] | None = None,
                           window: str | timedelta | float = "30m",
                           sequence_length: int = 50,
                           forecast_horizon: str | timedelta | float | None = None,
                           forecast_length: int = 1,
                           max_gap: str | timedelta | float = "5m",
                           batch_size: int = 1024,
                           shuffle: bool = False,
                           infinite: bool = False,
                           verbose: bool = True,
                           step_columns: list[str] | None = None,
                           target_reference: str = "absolute",
                           label: str | None = None,
                           classes: list[Any] | None = None,
                           balance_by_label: bool = False,
                           windows: pl.DataFrame | None = None,
                           segment_breaks: str | None = None):
        """
        Create a batch generator suitable as a Keras datasource.

        The input grid consists of ``sequence_length`` points spanning the closed interval
        :code:`[t0, t0 + window]`; the target grid of ``forecast_length`` points at
        :code:`t0 + window + k * forecast_horizon / forecast_length` for :code:`k = 1..forecast_length`.

        Durations are given as :class:`datetime.timedelta` or a duration string such as ``"1h30m"``
        if the timestamp column is a :class:`polars.Datetime`, otherwise as a number in the unit of the
        timestamp column.

        :param features: A list of (numeric) features.
        :param target: A list of (numeric) targets, if any - requires ``forecast_horizon``
        :param groups: A list of group ids for which windows will be generated - this must be a subset
            of the existing group values in the dataframe, see :func:`split_random`
        :param window: Duration of the input window
        :param sequence_length: Number of equidistant points the input window is resampled to (at least 2)
        :param forecast_horizon: Duration between the end of the input window and the last target point
        :param forecast_length: Number of equidistant target points within the forecast horizon
        :param max_gap: Maximum time between two consecutive rows that may be interpolated
        :param batch_size: Number of windows per batch
        :param shuffle: If True, randomise the order of windows in a single pass (``infinite=False``)
        :param infinite: If True, draw random windows endlessly, so the caller needs to define a stopping
            criterion, e.g., :code:`"steps_per_epoch"`.
            If False, do one pass over all non-overlapping windows of the data, e.g., for evaluation.
        :param verbose: If True, show an info on the recommended :code:`"steps_per_epoch"` based on the
            number of non-overlapping windows and :code:`"batch_size"`.
        :param step_columns: Features or targets that hold the value of the last row at or before a grid
            point instead of being interpolated
        :param target_reference: ``"absolute"`` for the targets as they are, ``"last_input"`` for their
            change since the last input grid point
        :param label: Column of a label per group; y is then its one-hot encoding over ``classes``,
            instead of a forecast. Groups whose label is not one of ``classes`` are left out.
        :param classes: The labels, in the order of the one-hot encoding - required with ``label``
        :param balance_by_label: If True, draw groups so that each class is equally likely
            (``infinite=True`` only)
        :param windows: The windows of one pass, as :func:`tile_windows` lists them, instead of tiling
            the groups - implies ``infinite=False``
        :param segment_breaks: A boolean column marking rows no window may contain, e.g. a position jump -
            they split a group's rows like a gap longer than ``max_gap``

        Example:

            .. highlight:: python
            .. code-block:: python

                from damast.data_handling.accessors import GroupWindowAccessor

                df = ...
                features = ['lat_x', 'lat_y', 'lon_x', 'lon_y', 'cog_x', 'cog_y']

                gwa = GroupWindowAccessor(df=df, group_column="mmsi", timestamp_column="timestamp")
                train_ids, validate_ids, test_ids = gwa.split_random(ratios=[0.8, 0.1, 0.1])

                # 30 minutes resampled to 60 steps (every ~30 s); predict the position 15 minutes ahead
                train_generator = gwa.to_keras_generator(features=features, target=['lat_x', 'lat_y', 'lon_x', 'lon_y'],
                                                         groups=train_ids,
                                                         window="30m", sequence_length=60,
                                                         forecast_horizon="15m", max_gap="5m",
                                                         batch_size=32, infinite=True)
        """
        owner = self.__class__.__name__

        _check_single_dtype(self.df, features, "Features", owner)
        use_target = target is not None
        use_label = label is not None
        if use_target:
            _check_single_dtype(self.df, target, "Targets", owner)
        for column in features + (target if use_target else []):
            if not XDataFrame(self.df).is_numeric(column):
                raise ValueError(f"{owner}: Column '{column}' must be numeric to be interpolated")

        if use_label and (use_target or forecast_horizon is not None):
            raise ValueError(f"{owner}: a label cannot be combined with targets or a forecast_horizon")
        if use_label and not classes:
            raise ValueError(f"{owner}: a label requires the classes")
        if balance_by_label and not use_label:
            raise ValueError(f"{owner}: balance_by_label requires a label")
        if target_reference not in ("absolute", "last_input"):
            raise ValueError(f"{owner}: target_reference must be 'absolute' or 'last_input',"
                             f" got {target_reference!r}")
        if target_reference == "last_input" and not use_target:
            raise ValueError(f"{owner}: target_reference='last_input' requires targets")

        if use_target and forecast_horizon is None:
            raise ValueError(f"{owner}: Targets require a forecast_horizon")
        if not use_target and forecast_horizon is not None:
            raise ValueError(f"{owner}: Cannot do a forecast_horizon with no targets")
        if sequence_length < 2:
            raise ValueError(f"{owner}: sequence_length must be at least 2, got {sequence_length}")
        if forecast_length < 1:
            raise ValueError(f"{owner}: forecast_length must be at least 1, got {forecast_length}")

        window_units = self._to_time_units("window", window)
        max_gap_units = self._to_time_units("max_gap", max_gap)
        horizon_units = self._to_time_units("forecast_horizon", forecast_horizon) if use_target else 0
        span = window_units + horizon_units

        if groups is not None:
            groups = self._group_values(groups)
        labels: dict[Any, int] = {}
        if use_label:
            labels = self.group_labels(label=label, classes=classes, groups=groups)
            groups = list(labels)
        segments = self._segments(groups=groups, max_gap=max_gap_units, breaks=segment_breaks)
        valid_segments = segments.filter((pl.col("end") - pl.col("start")) >= span)
        if valid_segments.is_empty():
            longest = (segments["end"] - segments["start"]).max() if not segments.is_empty() else None
            raise RuntimeError(f"{owner}: could not identify a window of {window} plus a forecast horizon of"
                               f" {forecast_horizon} without gaps larger than {max_gap}"
                               f" in {segments[self.group_column].n_unique()} groups:"
                               f" longest gap-free span is {longest} (in units of '{self.timestamp_column}')")
        segments = valid_segments

        columns = list(dict.fromkeys(features + (target if use_target else [])))
        feature_idx = [columns.index(f) for f in features]
        target_idx = [columns.index(t) for t in target] if use_target else []
        unknown_steps = set(step_columns or []) - set(columns)
        if unknown_steps:
            raise ValueError(f"{owner}: step_columns {sorted(unknown_steps)} are neither features nor targets")
        step_idx = [columns.index(c) for c in step_columns or []]

        grid = np.linspace(0, window_units, sequence_length)
        if use_target:
            grid = np.concatenate([grid,
                                   window_units + horizon_units * np.arange(1, forecast_length + 1) / forecast_length])

        starts = segments["start"].to_numpy()
        lengths = segments["end"].to_numpy() - starts
        tile_counts = (lengths // span).astype(np.int64)
        if verbose:
            _log_steps_per_epoch(np.ceil(tile_counts.sum() / batch_size))

        def _batch(window_groups: pl.Series, t0: np.ndarray):
            values = self._resample(columns=columns, groups=window_groups,
                                    t0=t0, grid=grid, max_gap=max_gap_units, step_idx=step_idx)
            X = _mps_precision(values[:, :sequence_length, feature_idx])
            if use_target:
                y = values[:, sequence_length:, target_idx]
                if target_reference == "last_input":
                    y = y - values[:, sequence_length - 1:sequence_length, target_idx]
                return X, _mps_precision(y)
            if use_label:
                y = np.zeros((len(t0), len(classes)), dtype=np.float32)
                y[np.arange(len(t0)), [labels[g] for g in window_groups.to_list()]] = 1.0
                return X, y
            return (X,)

        group_weights = self._label_weights(segments, labels) if balance_by_label else None

        def _random_generator():
            while True:
                segment_idx, t0 = self._draw_starts(segments=segments, span=span, size=batch_size,
                                                    group_weights=group_weights)
                yield _batch(segments[self.group_column].gather(segment_idx), t0)

        def _single_pass_generator():
            if windows is not None:
                window_groups = windows[self.group_column]
                t0 = windows["window_start"].to_physical().to_numpy()
                if use_label:
                    unknown = set(window_groups.unique().to_list()) - set(labels)
                    if unknown:
                        raise ValueError(f"{owner}: windows of {len(unknown)} group(s) without a label"
                                         f" among the classes, e.g. {sorted(unknown, key=str)[:3]}")
            else:
                segment_idx, t0 = self._tile(segments=segments, span=span)
                window_groups = segments[self.group_column].gather(segment_idx)

            order = np.random.permutation(len(t0)) if shuffle else np.arange(len(t0))
            for from_idx in range(0, len(order), batch_size):
                selected = order[from_idx:from_idx + batch_size]
                yield _batch(window_groups.gather(selected), t0[selected])

        return _random_generator() if infinite and windows is None else _single_pass_generator()

    def tile_windows(self,
                     groups: list[Any] | None = None,
                     window: str | timedelta | float = "30m",
                     forecast_horizon: str | timedelta | float | None = None,
                     max_gap: str | timedelta | float = "5m",
                     max_windows: int | None = None,
                     seed: int | None = None,
                     segment_breaks: str | None = None,
                     max_windows_per_group: int | None = None) -> pl.DataFrame:
        """
        List the non-overlapping windows of the groups, as a pass with ``infinite=False`` uses them.

        Passed back to :func:`to_keras_generator` as ``windows``, with the same window, horizon and
        gap, a pass goes over exactly these windows in this order - so that an evaluation is
        repeatable and its predictions can be matched with the windows they were made for.

        :param groups: The groups to tile, all if None
        :param window: Duration of the input window
        :param forecast_horizon: Duration of the forecast horizon, if any
        :param max_gap: Maximum time between two consecutive rows that may be interpolated
        :param max_windows: If given, at most this many windows, drawn at random and kept in order
        :param seed: If given, the windows are drawn by a generator of their own with this seed - the same windows
            whatever was drawn before, e.g. by a training; otherwise by numpy's global generator
        :param segment_breaks: A boolean column marking rows no window may contain, see
            :func:`to_keras_generator`
        :param max_windows_per_group: If given, at most this many windows of each group, drawn at random before
            ``max_windows`` - so that a few long tracks do not make up most of the windows
        :return: Dataframe with the group column and ``window_start``, in the type of the timestamp column
        """
        span = self._to_time_units("window", window)
        if forecast_horizon is not None:
            span += self._to_time_units("forecast_horizon", forecast_horizon)
        max_gap_units = self._to_time_units("max_gap", max_gap)

        if groups is not None:
            groups = self._group_values(groups)
        segments = self._segments(groups=groups, max_gap=max_gap_units, breaks=segment_breaks)
        segments = segments.filter((pl.col("end") - pl.col("start")) >= span)
        segment_idx, t0 = self._tile(segments=segments, span=span)
        rng = np.random if seed is None else np.random.default_rng(seed)

        if max_windows_per_group is not None:
            draws = pl.DataFrame({"__group": segments[self.group_column].gather(segment_idx),
                                  "__draw": rng.random(len(t0))})
            selected = np.flatnonzero(draws.select(pl.col("__draw").rank("ordinal").over("__group")
                                                   <= max_windows_per_group).to_series().to_numpy())
            segment_idx, t0 = segment_idx[selected], t0[selected]

        if max_windows is not None and len(t0) > max_windows:
            selected = np.sort(rng.choice(len(t0), size=max_windows, replace=False))
            segment_idx, t0 = segment_idx[selected], t0[selected]

        dtype = XDataFrame(self.df).dtype(self.timestamp_column)
        return pl.DataFrame([segments[self.group_column].gather(segment_idx),
                             pl.Series("window_start", t0).cast(dtype)])

    def group_labels(self, label: str, classes: list[Any], groups: list[Any] | None = None) -> dict[Any, int]:
        """
        The label of each group, as its index in ``classes``.

        :param label: Column of the label - the same in all rows of a group
        :param classes: The labels to keep, in the order of their index
        :param groups: The groups to consider, all if None
        :return: Group id to label index, for the groups whose single label is one of ``classes`` -
            groups with more than one label are left out
        """
        rows = self.df.select(self.group_column, label)
        if groups is not None:
            rows = rows.filter(pl.col(self.group_column).is_in(groups))
        per_group = (rows.group_by(self.group_column)
                     .agg(pl.col(label).drop_nulls().unique().alias("__labels"))
                     .collect())

        ambiguous = per_group.filter(pl.col("__labels").list.len() > 1)
        if not ambiguous.is_empty():
            logger.warning(f"{self.__class__.__name__}: leaving out {ambiguous.height} group(s) with more than one"
                           f" '{label}', e.g. {ambiguous.head(3).rows()}")
            per_group = per_group.filter(pl.col("__labels").list.len() <= 1)

        per_group = per_group.with_columns(pl.col("__labels").list.first().alias("__label"))
        known = per_group.filter(pl.col("__label").is_in(classes))
        if known.height < per_group.height:
            logger.warning(f"{self.__class__.__name__}: leaving out {per_group.height - known.height} of"
                           f" {per_group.height} group(s) whose '{label}' is missing or not one of {classes}")

        index = {value: i for i, value in enumerate(classes)}
        return {group: index[value] for group, value in known.select(self.group_column, "__label").iter_rows()}

    def _label_weights(self, segments: pl.DataFrame, labels: dict[Any, int]) -> np.ndarray:
        """
        Draw probabilities of the groups of the segments, so that each class is equally likely.

        :param segments: Segments, sorted by group
        :param labels: Label index per group
        :return: Probability per group, in the order of the groups in ``segments``
        """
        group_labels = np.array([labels[g] for g in
                                 segments[self.group_column].unique(maintain_order=True).to_list()])
        classes, counts = np.unique(group_labels, return_counts=True)
        per_class = dict(zip(classes, counts))
        weights = np.array([1.0 / per_class[c] for c in group_labels]) / len(classes)
        return weights / weights.sum()

    @staticmethod
    def _tile(segments: pl.DataFrame, span: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Tile each segment with non-overlapping windows, so that each target is seen once.

        :param segments: Segments that can hold at least one window
        :param span: Duration of a window including the forecast horizon
        :return: Tuple of the segment index and start time per window
        """
        starts = segments["start"].to_numpy()
        tile_counts = ((segments["end"].to_numpy() - starts) // span).astype(np.int64)
        segment_idx = np.repeat(np.arange(len(starts)), tile_counts)
        tile_idx = np.arange(len(segment_idx)) - np.repeat(np.cumsum(tile_counts) - tile_counts, tile_counts)
        t0 = starts[segment_idx] + tile_idx * span
        if np.issubdtype(starts.dtype, np.integer):
            t0 = t0.astype(starts.dtype)
        return segment_idx, t0

    def _to_time_units(self, name: str, value: str | timedelta | float) -> float:
        """
        Convert a duration into the physical unit of the timestamp column.

        :param name: Name of the parameter, for the error message
        :param value: The duration
        :return: The duration as a number in the unit of the timestamp column
        """
        owner = self.__class__.__name__
        dtype = XDataFrame(self.df).dtype(self.timestamp_column)
        if isinstance(dtype, pl.Datetime):
            if isinstance(value, str):
                value = Duration.from_string(value)
            if not isinstance(value, timedelta):
                raise ValueError(f"{owner}: {name} must be a timedelta or duration string (e.g. '30m'),"
                                 f" since '{self.timestamp_column}' is {dtype} - got {value!r}")
            microseconds = value // timedelta(microseconds=1)
            converted = {"ns": microseconds * 1000, "us": microseconds, "ms": microseconds // 1000}[dtype.time_unit]
        elif dtype.is_numeric():
            if not isinstance(value, numbers.Real):
                raise ValueError(f"{owner}: {name} must be a number in the unit of '{self.timestamp_column}',"
                                 f" since it is {dtype} - got {value!r}")
            converted = value
        else:
            raise ValueError(f"{owner}: timestamp column '{self.timestamp_column}' must be a Datetime or numeric,"
                             f" got {dtype}")

        if converted <= 0:
            raise ValueError(f"{owner}: {name} must be positive, got {value!r}")
        return converted

    def _segments(self, groups: list[Any] | None, max_gap: float, breaks: str | None = None) -> pl.DataFrame:
        """
        Compute the gap-free segments of all groups, i.e. the maximal runs of rows without a
        gap larger than ``max_gap`` between consecutive rows - and without a row marked in ``breaks``: the
        group's rows at its time belong to no segment.

        :param groups: The groups to consider, or None for all
        :param max_gap: Maximum gap in the physical unit of the timestamp column
        :param breaks: A boolean column marking rows that split a segment, if any
        :return: Dataframe with the columns ``group_column``, ``start`` and ``end``, sorted by group and start
        """
        is_break = pl.lit(False) if breaks is None else pl.col(breaks).fill_null(False)
        timestamps = self.df.select(pl.col(self.group_column),
                                    pl.col(self.timestamp_column).to_physical().alias("__t"),
                                    is_break.alias("__break")).drop_nulls([self.group_column, "__t"])
        if groups is not None:
            timestamps = timestamps.filter(pl.col(self.group_column).is_in(groups))

        split = (pl.col("__t").diff() > max_gap).fill_null(False) | pl.col("__break")
        return (timestamps
                # a break is one of its time - other rows of the group at that time belong to no segment either
                .with_columns(pl.col("__break").any().over(self.group_column, "__t"))
                .sort(self.group_column, "__t")
                .with_columns(__segment=split.cum_sum().over(self.group_column))
                .filter(~pl.col("__break"))
                .group_by(self.group_column, "__segment")
                .agg(start=pl.col("__t").min(), end=pl.col("__t").max())
                .drop("__segment")
                .sort(self.group_column, "start")
                .collect())

    def spans_break(self,
                    windows: pl.DataFrame,
                    segment_breaks: str,
                    window: str | timedelta | float,
                    forecast_horizon: str | timedelta | float | None = None) -> pl.Series:
        """
        Whether each window contains a row marked in ``segment_breaks`` - e.g. to report the windows of a
        tiling without breaks apart from those with.

        :param windows: The windows, as :func:`tile_windows` lists them
        :param segment_breaks: The boolean column marking the rows
        :param window: Duration of the input window
        :param forecast_horizon: Duration of the forecast horizon, if any
        :return: Per window, in their order, whether it contains such a row
        """
        span = self._to_time_units("window", window)
        if forecast_horizon is not None:
            span += self._to_time_units("forecast_horizon", forecast_horizon)

        group_ids = windows[self.group_column].unique().to_list()
        marked = (self.df
                  .filter(pl.col(segment_breaks).fill_null(False) & pl.col(self.group_column).is_in(group_ids))
                  .select(pl.col(self.group_column), pl.col(self.timestamp_column).to_physical().alias("__t"))
                  .sort("__t")
                  .collect())
        starts = (windows
                  .select(pl.col(self.group_column), pl.col("window_start").to_physical().alias("__start"))
                  .with_row_index("__window")
                  .with_columns(__end=pl.col("__start") + span))
        # the last marked row up to a window's end - inside it if not before its start
        # both sides are sorted by their key, which polars cannot check per group
        last_marked = (starts.sort("__end")
                       .join_asof(marked, left_on="__end", right_on="__t", by=self.group_column, strategy="backward",
                                  check_sortedness=False)
                       .sort("__window"))
        return (last_marked["__t"] >= last_marked["__start"]).fill_null(False).alias("spans_break")

    def at_input_end(self,
                     windows: pl.DataFrame,
                     columns: list[str],
                     window: str | timedelta | float) -> pl.DataFrame:
        """
        The values of columns at the end of each window's input: those of the group's last row up to it - as a held
        step input sees them.

        :param windows: The windows, as :func:`tile_windows` lists them
        :param columns: The columns
        :param window: Duration of the input window
        :return: Per window, in their order, the columns' values - null where the group has no row up to its end
        """
        span = self._to_time_units("window", window)
        group_ids = windows[self.group_column].unique().to_list()
        rows = (self.df
                .filter(pl.col(self.group_column).is_in(group_ids))
                .select(pl.col(self.group_column), pl.col(self.timestamp_column).to_physical().alias("__t"), *columns)
                .sort("__t")
                .collect())
        ends = (windows
                .select(pl.col(self.group_column), (pl.col("window_start").to_physical() + span).alias("__end"))
                .with_row_index("__window"))
        # both sides are sorted by their key, which polars cannot check per group
        last = (ends.sort("__end")
                .join_asof(rows, left_on="__end", right_on="__t", by=self.group_column, strategy="backward",
                           check_sortedness=False)
                .sort("__window"))
        return last.select(columns)

    def _draw_starts(self, segments: pl.DataFrame, span: float, size: int,
                     group_weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Draw random window starts: a group uniformly (or by ``group_weights``), then a start uniformly
        in time within the valid part of its segments.

        :param segments: Segments that can hold at least one window, sorted by group
        :param span: Duration of a window including the forecast horizon
        :param size: Number of starts to draw
        :param group_weights: Probability per group, in the order of the groups in ``segments``
        :return: Tuple of the segment index and start time per window
        """
        starts = segments["start"].to_numpy()
        valid_lengths = segments["end"].to_numpy() - starts - span

        # Segments of a group are contiguous; the cumulative valid length maps a uniform draw
        # within a group onto a segment and an offset in one step
        group_ids = segments.select(pl.col(self.group_column).rle_id())[:, 0].to_numpy()
        number_of_groups = group_ids[-1] + 1
        group_bounds = np.searchsorted(group_ids, np.arange(number_of_groups + 1))
        cumulative = np.concatenate([[0.0], np.cumsum(valid_lengths, dtype=np.float64)])

        if group_weights is None:
            group = np.random.randint(number_of_groups, size=size)
        else:
            group = np.random.choice(number_of_groups, size=size, p=group_weights)
        lower, upper = group_bounds[group], group_bounds[group + 1]
        position = cumulative[lower] + np.random.random(size) * (cumulative[upper] - cumulative[lower])
        segment_idx = np.clip(np.searchsorted(cumulative, position, side="right") - 1, lower, upper - 1)
        offset = np.clip(position - cumulative[segment_idx], 0, valid_lengths[segment_idx])

        if np.issubdtype(starts.dtype, np.integer):
            offset = np.floor(offset).astype(starts.dtype)
        return segment_idx, starts[segment_idx] + offset

    def _resample(self, columns: list[str], groups: pl.Series, t0: np.ndarray,
                  grid: np.ndarray, max_gap: float, step_idx: list[int] | None = None) -> np.ndarray:
        """
        Fetch the rows of the given windows and interpolate them onto the grid.

        Rows are fetched in the range :code:`[t0 - max_gap, t0 + grid[-1] + max_gap]`, which ensures a
        row at or beyond both ends of the grid. To avoid joining each window with all rows of its group,
        time is split into buckets as wide as this range, so that a window touches at most two buckets.

        :param columns: The columns to interpolate
        :param groups: Group per window
        :param t0: Start time per window
        :param grid: Time points relative to ``t0``
        :param max_gap: Maximum gap in the physical unit of the timestamp column
        :param step_idx: Indices of the columns that hold the last row's value instead of being interpolated
        :return: Array of shape :code:`(len(t0), len(grid), len(columns))`
        """
        step_idx = set(step_idx or [])
        width = grid[-1] + 2 * max_gap
        lower = t0 - max_gap
        requests = (pl.DataFrame([pl.Series("__window", np.arange(len(t0))),
                                  groups.alias(self.group_column),
                                  pl.Series("__lower", lower),
                                  pl.Series("__upper", lower + width)])
                    .with_columns(__bucket=(pl.col("__lower") // width).cast(pl.Int64)))
        requests = pl.concat([requests, requests.with_columns(pl.col("__bucket") + 1)])

        value_columns = [f"__value_{i}" for i in range(len(columns))]
        # only the windows' groups and time span: a join is not pushed into a file scan, these filters are -
        # so a file sorted by group is read only in the row groups of the batch
        in_batch = (pl.col(self.group_column).is_in(groups.unique().implode())
                    & pl.col(self.timestamp_column).to_physical().is_between(lower.min(), (lower + width).max()))
        rows = (self.df
                .filter(in_batch)
                .select(pl.col(self.group_column),
                        pl.col(self.timestamp_column).to_physical().alias("__t"),
                        *[pl.col(c).cast(pl.Float64).alias(v) for c, v in zip(columns, value_columns)])
                .with_columns(__bucket=(pl.col("__t") // width).cast(pl.Int64))
                .join(requests.lazy(), on=[self.group_column, "__bucket"])
                .filter(pl.col("__t").is_between(pl.col("__lower"), pl.col("__upper")))
                .sort("__window", "__t")
                .collect())

        window_bounds = np.searchsorted(rows["__window"].to_numpy(), np.arange(len(t0) + 1))
        timestamps = rows["__t"].to_numpy()
        values = rows.select(value_columns).to_numpy()

        resampled = np.empty((len(t0), len(grid), len(columns)))
        for i in range(len(t0)):
            rows_in_window = slice(window_bounds[i], window_bounds[i + 1])
            relative_time = (timestamps[rows_in_window] - t0[i]).astype(np.float64)
            # rows are fetched from t0 - max_gap on, so one lies at or before every grid point
            last_row = np.clip(np.searchsorted(relative_time, grid, side="right") - 1, 0, None)
            for j in range(len(columns)):
                if j in step_idx:
                    resampled[i, :, j] = values[rows_in_window, j][last_row]
                else:
                    resampled[i, :, j] = np.interp(grid, relative_time, values[rows_in_window, j])
        return resampled


class SequenceIterator:
    """
    A generator that allows iterate over the windows of a length-limited sequence.

    The resulting dataset (X) will have a shape of:
        (<sequence_length>, <number-of-features>).

    The resulting targets (y) if requires will lead to a label dataset of shape
        (<sequence_length>, <number-of-targets>)

    Per default the dataset is assumed to be sorted, e.g., typically in time-based order.
    One can name however use :attr:`"sort_columns"`, to require sorting so that a sequence becomes a valid timeline.

    :param df: The dataframe from which the data (train, test, ...) shall be extracted.
    :param sort_columns: Names of the columns that shall be used for sorting - if None, no sorting will be done
    """

    df: DataFrame | pd.DataFrame

    def __init__(self,
                 df: DataFrame | pd.DataFrame,
                 sort_columns: list[str] = None):
        if sort_columns is not None:
            if isinstance(df, DataFrame):
                df = df.collect()

            if isinstance(df, pl.dataframe.DataFrame):
                self.df = df.sort(by=sort_columns)
            elif isinstance(df, pd.DataFrame):
                self.df = df.sort_values(by=sort_columns)
            else:
                raise RuntimeError(f"{self.__class__.__name__}.__init__: df was {type(df)}, but must be "
                                   f"either polars.dataframe.DataFrame or pandas.DataFrame")
        else:
            self.df = df

    def to_keras_generator(self, features,
                           target=None,
                           sequence_length: int = 50,
                           sequence_forecast: int = 1) -> keras.utils.Sequence:
        """
        Create a batch generator suitable as a Keras datasource.

        By default, the generator is infinite, i.e. it loops continuously over the data.
        Thus, you need to specify the :attr:`"steps_per_epoch"` arg when fitting a Keras model,
        the :attr:`"validation_steps"` when using it for validation, and :attr:`"steps"` when
        calling the :attr:`"predict"` method of a keras model.

        :param features: A list of features.
        :param target: The dependent or target column or a list of columns, if any.
        :param sequence_length: Length of input sequence
        :param sequence_forecast: If target is given, this is the length of a forecasted sequence -
            for a sequence-to-sequence generator

        Example:

            .. highlight:: python
            .. code-block:: python

                from damast.data_handling.accessors import GroupSequenceAccessor
                import tensorflow.keras as K

                df = ...
                features = ['lat', 'lon']
                target = ['nav_status']

                it = SequenceIterator(df=df, sort_columns=["timestamp"])
                # Create a training generator
                it = it.to_keras_generator(features=features, target=target, sequence_length=50, sequence_forecast=1)

                # Build a recurrent neural network model to deal with the sequence, e.g.,
                # to forecast the next sequence element
                nn_model = K.Sequential()
                nn_model.add(K.layers.SimpleRNN(2, return_sequences=True, input_shape=[50, 2])
                nn_model.add(K.layers.SimpleRNN(2, return_sequences=True))
                nn_model.add(K.layers.SimpleRNN(2))
                nn_model.compile(optimizer='sgd', loss='mse')

                nn_model.fit(x=train_generator, epochs=3, steps_per_epoch=645)
        """

        # Sanity checks before creating generator
        # Check that all features have the same data-type
        _check_single_dtype(self.df, features, "Features", self.__class__.__name__)

        use_target = target is not None
        if use_target:
            _check_single_dtype(self.df, target, "Targets", self.__class__.__name__)

        if sequence_forecast < 0:
            raise ValueError(f"{self.__class__.__name__}: Sequence forecast cannot be negative")

        if use_target:
            target = target if type(target) is list else target
            if sequence_forecast == 0:
                raise ValueError(f"{self.__class__.__name__}: Cannot do extract targets with no sequence forecast")
        else:
            if sequence_forecast > 0:
                raise ValueError(f"{self.__class__.__name__}: Cannot do sequence forecast with no targets")

        sequence = self.df

        # Since we will need the timeline later - we further deal with
        # the actual data
        if not isinstance(sequence, pl.dataframe.DataFrame):
            sequence = sequence.collect()

        len_sequence = len(sequence)  # Equivalent to sequence.shape[0]
        if len_sequence < (sequence_length + sequence_forecast):
            raise RuntimeError(f"{self.__class__.__name__}:"
                               f" 'Sequence length' plus 'forecast length' ({sequence_length + sequence_forecast})"
                               f" larger than dataframe of size ({len_sequence})")

        def _generator(sequence: pl.dataframe.DataFrame,
                       features: list[str],
                       target: list[str] | None,
                       sequence_length: int,
                       sequence_forecast: int):
            """
            A generator function to yield the next sequence.

            If ``sequence_forecast>=1`` then this generator returns a tuple ``(X, y)`` where
            `X` is a dataframe of shape `(sequence_length, len(features)`,
            `y` is a dataframe of shape `(sequence_forecast, len(target)`
            selected randomly from

            :param sequence: The time-series
            :param features: List of feature name
            :param target: List of targets (labels)
            :param sequence_length: Required length of a sequence
            :param sequence_forecast: Length of the target sequence
            :param chunk_size: Number of sequences in a chunk (aka batch)
            :param shuffle: Whether the data (rows) in a sequence should be shuffled
            :param infinite: Run the generator infinitely, i.e. requires functions that use this generator to define
                             a stopping criteria, e.g., steps_in_epoch

            """
            max_start_idx = len_sequence - (sequence_length + sequence_forecast) + 1
            use_target = target is not None

            # (Num_batches=1, Length of Sequences, Number of features)
            X = np.empty((sequence_length, len(features)), dtype=XDataFrame(sequence).dtype(features[0]).to_python())
            if target is not None:
                y = np.empty((sequence_forecast, len(target)), dtype=XDataFrame(sequence).dtype(target[0]).to_python())

            # Iterate through the windowed sequences until the index is exhausted
            for start_idx in range(max_start_idx):

                # Extract features
                X[:, :] = sequence[start_idx:start_idx + sequence_length][features].to_numpy()

                if use_target:
                    target_start_idx = start_idx + sequence_length
                    target_end_idx = target_start_idx + sequence_forecast
                    # Extract targets
                    y[:, :] = sequence[target_start_idx:target_end_idx][target].to_numpy()

                if use_target:
                    yield (X, y)
                else:
                    yield (X,)

        return _generator(sequence=sequence, features=features, target=target,
                          sequence_length=sequence_length, sequence_forecast=sequence_forecast,
                          )
