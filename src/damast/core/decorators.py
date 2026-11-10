import functools
import inspect
from collections import OrderedDict
from typing import Any

from damast.core.dataframe import AnnotatedDataFrame

from .constants import (
    DAMAST_DEFAULT_DATASOURCE,
    DECORATED_ARTIFACT_SPECS,
    DECORATED_DESCRIPTION,
    DECORATED_INPUT_SPECS,
    DECORATED_OUTPUT_EXCLUSIVE,
    DECORATED_OUTPUT_SPECS,
)
from .metadata import ArtifactSpecification, DataSpecification
from .transformations import PipelineElement


def _require_annotated_dataframe_return(func, *, decorator_name: str) -> None:
    """
    Ensure a decorated function is annotated as returning an :class:`AnnotatedDataFrame`.

    The annotation is accepted both as the class itself and as the string ``'AnnotatedDataFrame'``,
    since a module using ``from __future__ import annotations`` (PEP 563) only ever hands over
    strings - the transformer is perfectly valid in that case.

    :param func: the function being decorated
    :param decorator_name: name of the calling decorator, for the error message
    :raise RuntimeError: if the function is not annotated as returning an ``AnnotatedDataFrame``
    """
    return_type = inspect.signature(func).return_annotation
    if return_type not in (AnnotatedDataFrame, "AnnotatedDataFrame"):
        raise RuntimeError(
            f"{decorator_name}: decorator requires 'AnnotatedDataFrame' to be returned by"
            f" function - but was '{return_type}'"
        )


def _get_dataframe(*args, **kwargs) -> AnnotatedDataFrame:
    """
    Extract the dataframe from positional or keyword arguments
    :param datasource: the expected name of the datasource
    :param args: positional arguments
    :param kwargs: keyword arguments
    :return: The annotated data frame
    :raise KeyError: if a positional argument does not exist and keyword :code:`df` is missing
    :raise TypeError: if the kwargs 'df' is not an AnnotatedDataFrame
    """
    _df: AnnotatedDataFrame

    arguments = kwargs.copy()
    if 'datasource_argname' in arguments:
        argname = arguments['datasource_argname']
    else:
        argname = DAMAST_DEFAULT_DATASOURCE

    arg_index = 0
    for parameter in inspect.signature(args[0].transform).parameters:
        if parameter not in kwargs:
            arg_index += 1
            arguments[parameter] = args[arg_index]

    datasource = arguments[argname]
    if not isinstance(datasource, AnnotatedDataFrame):
        raise TypeError(f"Argument {argname} is not an AnnotatedDataFrame")

    return datasource

def _get_dataframes(*args, **kwargs) -> AnnotatedDataFrame:
    """
    Extract all dataframes from positional or keyword arguments
    :param datasource: the expected name of the datasource
    :param args: positional arguments
    :param kwargs: keyword arguments
    :return: The annotated data frame
    :raise KeyError: if a positional argument does not exist and keyword :code:`df` is missing
    :raise TypeError: if the kwargs 'df' is not an AnnotatedDataFrame
    """
    arguments = kwargs.copy()
    arg_index = 0
    for parameter in inspect.signature(args[0].transform).parameters:
        if parameter not in kwargs:
            arg_index += 1
            arguments[parameter] = args[arg_index]

    return {x: y for x,y in arguments.items() if isinstance(y, AnnotatedDataFrame)}

def describe(description: str):
    """
    Specify the description for the transformation for the decorated function.

    The decorated function must return :class:`damast.core.AnnotatedDataFrame`.

    :param description: description of the action
    """

    def decorator(func):
        setattr(func, DECORATED_DESCRIPTION, description)
        return func

    return decorator


def input(requirements: dict[str, Any], label: str | None = None):
    """
    Specify the input for the decorated function.

    The decorated function must return :class:`damast.core.AnnotatedDataFrame`.

    :param requirements: List of input requirements
    """

    if label is None:
        label = DAMAST_DEFAULT_DATASOURCE

    required_input_specs = DataSpecification.from_requirements(
        requirements=requirements
    )

    def decorator(func):
        if not hasattr(func, DECORATED_INPUT_SPECS):
            setattr(func, DECORATED_INPUT_SPECS, OrderedDict())

        input_specs = getattr(func, DECORATED_INPUT_SPECS)
        if label in input_specs:
            raise KeyError(f"input for '{label}' has already been specified")

        parameters = list(inspect.signature(func).parameters.keys())
        if label not in parameters:
            for x,_ in parameters:
                if x == label:
                    break

                if x not in input_specs:
                    raise KeyError(f"input for '{x}' unknown, but needs to be before '{label}' - please validate decorator order")

        input_specs[label] = required_input_specs

        @functools.wraps(func)
        def check(*args, **kwargs):
            _df: AnnotatedDataFrame = _get_dataframe(*args, datasource_argname=label, **kwargs)
            # Ensure that name mapping are applied correctly
            assert isinstance(args[0], PipelineElement)

            pipeline_element = args[0]
            fulfillment = _df.get_fulfillment(expected_specs=pipeline_element.input_specs[label])
            if fulfillment.is_met():
                # Auto-convert columns whose unit is dimensionally equivalent to, but
                # not identical to, the expected one (e.g. m -> km) instead of just
                # having failed above - see DataSpecification.get_fulfillment().
                for column_name, column_fulfillment in fulfillment.column_fulfillments.items():
                    unit_status = column_fulfillment.status.get(DataSpecification.Key.unit, {})
                    if "convert_from" in unit_status:
                        factor = unit_status["convert_from"].to(unit_status["convert_to"], 1)
                        _df.rescale(column_name, factor)
                        _df.metadata[column_name].unit = unit_status["convert_to"]

                if hasattr(pipeline_element, "parent_pipeline"):
                    # if this is the last datasource parameter, this is also the last input decorators
                    # so the transform can start
                    if label == parameters[-1]:
                        dataframes = _get_dataframes(*args, **kwargs)
                        pipeline_element.parent_pipeline.on_transform_start(pipeline_element, dataframes=dataframes)
                return func(*args, **kwargs)

            raise RuntimeError(
                "Input requirements are not fulfilled:" f" -- {fulfillment}"
            )

        return check

    return decorator


def output(requirements: dict[str, Any], exclusive: bool = False):
    """
    Specify the output for the decorated function.

    The decorated function must return :class:`damast.core.AnnotatedDataFrame`.
    By default it may only add columns, i.e. every input column must still be present.

    :param requirements: List of output requirements
    :param exclusive: If true, the result consists of exactly the declared output columns (in
        declared order) - all other columns are dropped
    """
    required_output_specs = DataSpecification.from_requirements(
        requirements=requirements
    )

    def decorator(func):
        _require_annotated_dataframe_return(func, decorator_name="output")

        setattr(func, DECORATED_OUTPUT_SPECS, required_output_specs)
        setattr(func, DECORATED_OUTPUT_EXCLUSIVE, exclusive)

        @functools.wraps(func)
        def check(*args, **kwargs) -> AnnotatedDataFrame:
            setattr(func, DECORATED_OUTPUT_SPECS, required_output_specs)
            setattr(func, DECORATED_OUTPUT_EXCLUSIVE, exclusive)

            _df: AnnotatedDataFrame = _get_dataframe(*args, **kwargs)
            input_columns = list(_df.column_names)

            adf: AnnotatedDataFrame = func(*args, **kwargs)
            if adf is None:
                raise RuntimeError(
                    f"output: decorated function {func} must return 'AnnotatedDataFrame',"
                    f" but was 'None'"
                )

            if not isinstance(adf, AnnotatedDataFrame):
                raise RuntimeError(
                    f"output: decorated function {func} must return 'AnnotatedDataFrame', but was '"
                    f"{type(adf)}"
                )

            if not exclusive:
                dropped = args[0].dropped_columns() if isinstance(args[0], PipelineElement) else []
                for c in input_columns:
                    if c not in adf.column_names and c not in dropped:
                        raise RuntimeError(
                            f"output: column '{c}' was removed by decorated function."
                            f" Only adding of columns is permitted, unless listed in dropped_columns()."
                        )

            # Ensure that name mapping are applied correctly
            assert isinstance(args[0], PipelineElement)
            pipeline_element = args[0]

            parent_pipeline = None
            if hasattr(pipeline_element, "parent_pipeline"):
                parent_pipeline = pipeline_element.parent_pipeline

            output_columns = [spec.name for spec in pipeline_element.output_specs]
            if exclusive:
                adf = adf.drop([c for c in adf.column_names if c not in output_columns])

            try:
                # Ensure that metadata is up to date with the dataframe
                adf.update(expectations=pipeline_element.output_specs)
                adf.validate_metadata()
                if exclusive:
                    adf.lazyframe = adf.lazyframe.select(output_columns)
            except RuntimeError as e:
                txt = f"Failed to update metadata in pipeline element: {pipeline_element}"
                if parent_pipeline:
                    txt += f" in pipeline '{parent_pipeline.name}' ({type(parent_pipeline)})"
                txt += f" -- {e}"

                raise RuntimeError(txt) from e

            if parent_pipeline:
                parent_pipeline.on_transform_end(pipeline_element, adf=adf)

            return adf

        return check

    return decorator


def artifacts(requirements: dict[str, Any]):
    """
    Specify the (file) artifact(s) the decorated function is expected to produce as a side
    effect - e.g. an exported file or a plot - in addition to (or instead of) any dataframe
    columns declared via :func:`output`.

    The decorated function must return :class:`damast.core.AnnotatedDataFrame`. After it runs,
    every artifact in ``requirements`` is checked to exist - relative to the transformer's
    parent pipeline's ``base_dir`` for a relative pattern - or a :class:`RuntimeError` is
    raised.

    :param requirements: Dictionary mapping a descriptor to the expected artifact - either an
        absolute path, or a path/glob pattern resolved relative to the pipeline's ``base_dir``
    :raise RuntimeError: If the decorated function does not return an ``AnnotatedDataFrame``,
        or if no file matches one of the declared artifacts after it runs
    """
    required_artifact_specs = ArtifactSpecification(requirements=requirements)

    def decorator(func):
        _require_annotated_dataframe_return(func, decorator_name="artifacts")

        setattr(func, DECORATED_ARTIFACT_SPECS, required_artifact_specs)

        # When a pipeline does generate artifacts, then it might not provide any output, but serves only as
        # passthrough element. Hence, per default set an empty output spec if there is none.
        if not hasattr(func, DECORATED_OUTPUT_SPECS):
            setattr(
                func,
                DECORATED_OUTPUT_SPECS,
                DataSpecification.from_requirements(requirements={}),
            )

        @functools.wraps(func)
        def check(*args, **kwargs) -> AnnotatedDataFrame:
            result = func(*args, **kwargs)

            if not isinstance(args[0], PipelineElement):
                raise RuntimeError(
                    f"{args[0].__class__.__name__} must inherit from PipelineElement"
                )

            # Validate the spec with respect to the existing parent pipeline
            instance = args[0]
            try:
                required_artifact_specs.validate(
                    base_dir=instance.parent_pipeline.base_dir
                )
            except RuntimeError as e:
                raise RuntimeError(
                    f"artifacts: {func} is expected to generate an artifact: {e}"
                    f" Pipeline element ran as part of pipeline: '{instance.parent_pipeline.name}'"
                ) from e

            return result

        return check

    return decorator

