import copy

import re

import polars
import pydantic
import pytest
from astropy import units

import damast
from damast.core.data_description import CyclicMinMax, MinMax
from damast.core.dataframe import AnnotatedDataFrame
from damast.core.dataprocessing import DataProcessingPipeline, PipelineElement
from damast.core.tracking import KeyTracker, RowCountTracker, TimingTracker
from damast.core.decorators import (
    DAMAST_DEFAULT_DATASOURCE,
    DECORATED_INPUT_SPECS,
    DECORATED_OUTPUT_SPECS,
    artifacts,
)
from damast.core.metadata import DataCategory, DataSpecification, MetaData
from damast.core.transformations import MultiCycleTransformer
from damast.core.types import XDataFrame
from damast.data_handling.transformers.cycle_transformer import CycleTransformer
from damast.domains.maritime.math.spatial import great_circle_distance
from damast.utils import fromisoformat


class DataProcessorA(PipelineElement):
    # Consider:
    # - mapping of input names
    # - use regex to match columns
    #
    @damast.core.input({
        "longitude": {"unit": units.deg, "value_range": CyclicMinMax(-180.0, 180.0)},
        "latitude": {"unit": units.deg, "value_range": CyclicMinMax(-90.0, 90.0)},
    })
    @damast.core.output({
        "longitude_x": {"unit": None, "value_range": MinMax(0.0, 1.0)},
        "latitude_x": {"unit": None, "value_range": MinMax(0.0, 1.0)},
        "longitude_y": {"unit": None, "value_range": MinMax(0.0, 1.0)},
        "latitude_y": {"unit": None, "value_range": MinMax(0.0, 1.0)}
    })
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        lat_cyclic_transformer = MultiCycleTransformer(features=[self.get_name("latitude")], n=180.0)
        lon_cyclic_transformer = MultiCycleTransformer(features=[self.get_name("longitude")], n=360.0)

        df = lat_cyclic_transformer.fit_transform(df=df)
        df = lon_cyclic_transformer.fit_transform(df=df)
        return df


class DataProcessorAFail(PipelineElement):
    @damast.core.input({
        "longitude": {"unit": units.deg, "value_range": CyclicMinMax(-180.0, 180.0)},
        "latitude": {"unit": units.deg, "value_range": CyclicMinMax(-90.0, 90.0)}
    })
    @damast.core.output({
        "longitude_x": {"unit": None, "value_range": MinMax(0.0, 1.0)},
        "latitude_x": {"unit": None, "value_range": MinMax(0.0, 1.0)},
        "longitude_y": {"unit": None, "value_range": MinMax(0.0, 1.0)},
        "latitude_xy": {"unit": None, "value_range": MinMax(0.0, 1.0)}
    })
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        transformer = MultiCycleTransformer(features=["latitude", "longitude"], n=360)
        return transformer.fit_transform(df)


class DataProcessorARemoveCol(PipelineElement):
    @damast.core.input({
        "longitude": {"unit": units.deg, "value_range": CyclicMinMax(-180.0, 180.0)},
        "latitude": {"unit": units.deg, "value_range": CyclicMinMax(-90.0, 90.0)}
    })
    @damast.core.output({
        "longitude": {"unit": units.deg}
    })
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        return df.drop(columns=["latitude"])


class TransformerA(PipelineElement):
    @damast.core.describe("latitude x/y generation")
    @damast.core.input({
        "longitude": {"unit": units.deg, "value_range": CyclicMinMax(-180.0, 180.0)},
        "latitude": {"unit": units.deg, "value_range": CyclicMinMax(-90.0, 90.0)}
    })
    @damast.core.output({
        "latitude_x": {"unit": units.deg},
        "latitude_y": {"unit": units.deg},
        "longitude_x": {"unit": units.deg},
        "longitude_y": {"unit": units.deg}
    })
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        lat_cyclic_transformer = MultiCycleTransformer(features=["latitude"], n=180.0)
        lon_cyclic_transformer = MultiCycleTransformer(features=["longitude"], n=360.0)

        df = lat_cyclic_transformer.fit_transform(df=df)
        df = lon_cyclic_transformer.fit_transform(df=df)
        return df


class TransformerB(PipelineElement):
    @damast.core.describe("delta computation")
    @damast.core.input({
        "latitude_x": {"unit": units.deg},
        "latitude_y": {"unit": units.deg},
        "longitude_x": {"unit": units.deg},
        "longitude_y": {"unit": units.deg}
    })
    @damast.core.output({
        "delta_longitude": {"unit": units.deg},
        "delta_latitude": {"unit": units.deg}
    })
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        # This operation is does not really make sense, but acts as a placeholder to generate
        # the desired output columns
        df.lazyframe = df.with_columns(
                (polars.col("longitude_x") - polars.col("longitude_y")).alias("delta_longitude")
            )
        df.lazyframe = df.with_columns(
                (polars.col("latitude_x") - polars.col("latitude_y")).alias("delta_latitude")
            )
        return df


class TransformerC(PipelineElement):
    @damast.core.describe("label generation")
    @damast.core.input({
        "longitude": {"unit": units.deg, "value_range": CyclicMinMax(-180.0, 180.0)},
        "latitude": {"unit": units.deg, "value_range": CyclicMinMax(-90.0, 90.0)},
        "delta_longitude": {"unit": units.deg},
        "delta_latitude": {"unit": units.deg}
    })
    @damast.core.output({
        "label": {}
    })
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        df.lazyframe = df.lazyframe.with_columns(
                polars.lit("data-label").alias("label")
        )
        return df

class JoinByTimestamp(PipelineElement):
    def __init__(self):
        pass

    @damast.core.describe("JoinByTimestamp")
    @damast.core.input({
                           "timestamp": {},
                           "lon": {},
                           "lat": {},
                       })
    @damast.core.input({
                            "timestamp": {},
                            "lat": {},
                            "lon": {}
                        }, label='other'
    )
    @damast.core.output({"{{other:event_type}}": { 'description': 'hozint event type', 'representation_type': str},
                         "{{other:lat}}": {},
                         "{{other:lon}}": {},
                         })
    def transform(self, df: AnnotatedDataFrame, other: AnnotatedDataFrame) -> AnnotatedDataFrame:
        other_timestamp = self.get_name('timestamp', datasource='other')
        df_timestamp = self.get_name('timestamp')

        df.lazyframe = df.join(other.lazyframe, left_on=df_timestamp, right_on=other_timestamp)

        df._metadata = df._metadata.merge(other._metadata).drop(other_timestamp)
        return df

class JoinSpatioTemporal(PipelineElement):
    distance_in_km: float
    before_time_in_s: float
    after_time_in_s: float

    def __init__(self,
                 distance_in_km: float,
                 before_time_in_s: float,
                 after_time_in_s: float):
        self.distance_in_km = distance_in_km
        self.before_time_in_s = before_time_in_s
        self.after_time_in_s = after_time_in_s

    @damast.core.describe("JoinSpatioTemporal")
    @damast.core.input({
                           "mmsi": {},
                           "timestamp": { 'unit': 's'},
                           "lon": { 'unit': 'deg'},
                           "lat": { 'unit': 'deg' },
                       })
    @damast.core.input({
                            "timestamp": { 'unit': 's'},
                            "lat": { 'unit': 'deg' },
                            "lon": { 'unit': 'deg' }
                        }, label='other'
    )
    @damast.core.output({
        'event_timestamp': { 'unit': 's' },
        'event_type': {},
        'event_delta_distance': { 'description': "Distance between vessel and event", 'unit': 'km'},
        'event_delta_time': { 'description': "Timedelta between event and vessel message", 'unit': 's'},
        'latitude': {'description': 'event latitude', 'unit': 'deg' },
        'longitude': {'description': 'event longitude', 'unit': 'deg' },
    })
    def transform(self, df: AnnotatedDataFrame, other: AnnotatedDataFrame) -> AnnotatedDataFrame:
        import polars as pl
        import polars.selectors as cs

        other_timestamp = self.get_name('timestamp', datasource='other')
        df_timestamp = self.get_name('timestamp')

        filtered_df = df.join_where(other.lazyframe, \
                                      (pl.col(df_timestamp) - self.before_time_in_s) <= pl.col(other_timestamp), \
                                      (pl.col(df_timestamp) + self.after_time_in_s) >= pl.col(other_timestamp), \
                                      great_circle_distance(pl.col(self.get_name('lat')),
                                                            pl.col(self.get_name('lon')),
                                                            pl.col(self.get_name('lat', datasource='other')),
                                                            pl.col(self.get_name('lon', datasource='other'))) <= self.distance_in_km
                    )
        df.lazyframe = df.join(filtered_df,
                    how="left",
                    left_on=[self.get_name('mmsi'), df_timestamp],
                    right_on=[self.get_name('mmsi'), df_timestamp],
                    suffix="_redundant",
                    ).drop(cs.ends_with("_redundant"))

        df.lazyframe = df.with_columns(
                  event_delta_distance = great_circle_distance(pl.col(self.get_name('lat')),
                                        pl.col(self.get_name('lon')),
                                        pl.col(self.get_name('lat', datasource='other')),
                                        pl.col(self.get_name('lon', datasource='other'))
                  ),
                  event_delta_time = pl.col(other_timestamp) - pl.col(df_timestamp)
                  )

        df._metadata = df._metadata.merge(other._metadata).drop(other_timestamp)
        return df


class ArtifactAwareDoubler(PipelineElement):
    """
    A minimal transformer using @artifacts (with no required artifacts), defined at module
    level so it can be reconstructed by 'module_name:class_name' via a save/load roundtrip -
    see test_loaded_pipeline_sets_parent_pipeline_on_transformers below.
    """
    @damast.core.describe("doubles x")
    @damast.core.input({"x": {}})
    @artifacts({})
    @damast.core.output({"x_doubled": {}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        feature = self.get_name("x")
        df.lazyframe = df.lazyframe.with_columns(
            (polars.col(feature) * 2).alias(f"{feature}_doubled")
        )
        return df


def test_loaded_pipeline_sets_parent_pipeline_on_transformers(tmp_path):
    """
    A transformer's 'parent_pipeline' must be set regardless of how the pipeline was built -
    including after a save/load roundtrip (the path 'damast process' uses), not just via the
    fluent .add()/.join() builder methods. @artifacts reads 'parent_pipeline.base_dir' directly
    (no hasattr guard), so a missing parent_pipeline used to crash with an AttributeError as
    soon as a loaded pipeline with an @artifacts step was run.
    """
    df = polars.DataFrame({"x": [1.0, 2.0, 3.0]})
    adf = AnnotatedDataFrame(df, AnnotatedDataFrame.infer_annotation(df))

    pipeline = DataProcessingPipeline(name="artifact-aware", base_dir=tmp_path) \
        .add("double", ArtifactAwareDoubler(), name_mappings={"x": "x"})
    saved_path = pipeline.save(tmp_path)

    loaded = DataProcessingPipeline.load(saved_path)
    for node in loaded.processing_graph.nodes():
        assert hasattr(node.transformer, "parent_pipeline")
        assert node.transformer.parent_pipeline is loaded

    prepared = loaded.prepare(df=adf)
    result = prepared.transform(df=adf).collect()
    assert result["x_doubled"].to_list() == [2.0, 4.0, 6.0]


@pytest.fixture()
def height_metadata():
    column_spec = DataSpecification(name="height",
                                    category=DataCategory.STATIC,
                                    unit=units.m)

    metadata = MetaData(columns=[column_spec])
    return metadata

@pytest.fixture()
def height_dataframe():
    data = [
        [0],
        [1],
        [2]
    ]
    columns = [
        "height"
    ]
    return polars.LazyFrame(data, columns, orient="row")

@pytest.fixture()
def height_letter_dataframe():
    data = [
        [0, "a"],
        [1, "b"],
        [2, "c"]
    ]
    columns = [
        "height", "letter"
    ]
    return polars.LazyFrame(data, columns, orient="row")


@pytest.fixture()
def lat_lon_metadata():
    lat_column_spec = DataSpecification(name="latitude",
                                        category=DataCategory.DYNAMIC,
                                        unit=units.deg,
                                        value_range=CyclicMinMax(-90.0, 90.0))
    lon_column_spec = DataSpecification(name="longitude",
                                        category=DataCategory.DYNAMIC,
                                        unit=units.deg,
                                        value_range=CyclicMinMax(-180.0, 180.0))

    metadata = MetaData(columns=[lat_column_spec, lon_column_spec])
    return metadata


@pytest.fixture()
def lat_lon_dataframe():
    data = [
        [-90.0, -180.0],
        [0.0, 0.0],
        [90.0, 180.0]
    ]
    columns = [
        "latitude", "longitude"
    ]
    return polars.LazyFrame(data, columns, orient="row")


@pytest.fixture()
def lat_lon_annotated_dataframe(lat_lon_dataframe, lat_lon_metadata):
    return AnnotatedDataFrame(dataframe=lat_lon_dataframe,
                              metadata=lat_lon_metadata)


def test_data_processor_input(height_dataframe, height_metadata):
    height_adf = AnnotatedDataFrame(dataframe=height_dataframe,
                                    metadata=height_metadata)

    class ApplyLatLonProcessor(PipelineElement):
        # Consider:
        # - mapping of input names
        # - use regex to match columns
        #
        @damast.core.input({
            "longitude": {"unit": units.deg, "value_range": CyclicMinMax(-180.0, 180.0)},
            "latitude": {"unit": units.deg, "value_range": CyclicMinMax(-90.0, 90.0)}
        })
        @damast.core.output({
            "longitude_x": {"unit": None, "value_range": MinMax(0.0, 1.0)},
            "latitude_x": {"unit": None, "value_range": MinMax(0.0, 1.0)},
            "longitude_y": {"unit": None, "value_range": MinMax(0.0, 1.0)},
            "latitude_y": {"unit": None, "value_range": MinMax(0.0, 1.0)}
        })
        def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
            return df

    class ApplyHeight(PipelineElement):
        @damast.core.input({"height": {"unit": units.m}})
        @damast.core.output({"height": {"unit": units.km}})
        def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
            return df

    lat_lon_processor = ApplyLatLonProcessor()
    with pytest.raises(RuntimeError, match="Input requirements are not fulfilled"):
        lat_lon_processor.transform(df=height_adf)

    height_processor = ApplyHeight()
    height_processor.transform(df=height_adf)


def test_data_processor_input_unit_conversion():
    """
    A column whose declared unit is dimensionally equivalent to, but not identical
    to, the one required by @input() is auto-converted rather than rejected.
    """
    data = polars.DataFrame({"dist": [1000.0, 2000.0]}).lazy()
    column_spec = DataSpecification(name="dist", category=DataCategory.STATIC, unit=units.m)
    adf = AnnotatedDataFrame(dataframe=data, metadata=MetaData(columns=[column_spec]))

    class ApplyDistance(PipelineElement):
        @damast.core.input({"dist": {"unit": units.km}})
        @damast.core.output({"dist": {"unit": units.km}})
        def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
            return df

    result = ApplyDistance().transform(df=adf)

    assert result.lazyframe.collect()["dist"].to_list() == [1.0, 2.0]
    assert result.metadata["dist"].unit == units.km


def test_data_processor_input_incompatible_unit_still_fails():
    data = polars.DataFrame({"dist": [1000.0, 2000.0]}).lazy()
    column_spec = DataSpecification(name="dist", category=DataCategory.STATIC, unit=units.K)
    adf = AnnotatedDataFrame(dataframe=data, metadata=MetaData(columns=[column_spec]))

    class ApplyDistance(PipelineElement):
        @damast.core.input({"dist": {"unit": units.km}})
        def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
            return df

    with pytest.raises(RuntimeError, match="Input requirements are not fulfilled"):
        ApplyDistance().transform(df=adf)


def test_data_processor_output(lat_lon_dataframe, lat_lon_metadata):
    adf = AnnotatedDataFrame(dataframe=lat_lon_dataframe,
                             metadata=lat_lon_metadata)

    cdp = DataProcessorA()
    adf = cdp.transform(df=adf)
    assert "latitude_x" in adf.column_names


def test_data_processor_output_fail(lat_lon_dataframe, lat_lon_metadata):
    adf = AnnotatedDataFrame(dataframe=lat_lon_dataframe,
                             metadata=lat_lon_metadata)

    a_fail = DataProcessorAFail()
    with pytest.raises(RuntimeError, match="Failed to update metadata"):
        a_fail.transform(df=adf)

    a_remove_col = DataProcessorARemoveCol()
    with pytest.raises(RuntimeError, match="was removed by"):
        a_remove_col.transform(df=adf)


def test_access_decorator_info():
    input_specs = {
        "longitude": {"unit": units.deg, "value_range": CyclicMinMax(-180.0, 180.0)},
        "latitude": {"unit": units.deg, "value_range": CyclicMinMax(-90.0, 90.0)}
    }
    output_specs = {"longitude": {"unit": units.deg}}

    class CustomDataProcessor:
        @damast.core.input(input_specs)
        @damast.core.output(output_specs)
        def apply_lat_lon_remove_col(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
            return df

    assert getattr(CustomDataProcessor.apply_lat_lon_remove_col, damast.core.DECORATED_INPUT_SPECS) == \
            { DAMAST_DEFAULT_DATASOURCE: DataSpecification.from_requirements(requirements=input_specs) }

    assert getattr(CustomDataProcessor.apply_lat_lon_remove_col, damast.core.DECORATED_OUTPUT_SPECS) == \
        DataSpecification.from_requirements(requirements=output_specs)


def test_data_processing_valid_pipeline(lat_lon_dataframe, lat_lon_metadata, height_metadata, tmp_path):
    pipeline = DataProcessingPipeline(name="abc", base_dir=tmp_path) \
        .add("transform-a", TransformerA()) \
        .add("transform-b", TransformerB()) \
        .add("transform-c", TransformerC())

    with pytest.raises(RuntimeError, match="set the correct output specs"):
        pipeline.output_specs

    with pytest.raises(RuntimeError, match="ensure consistency"):
        invalid_adf = AnnotatedDataFrame(dataframe=lat_lon_dataframe,
                                         metadata=lat_lon_metadata)
        invalid_adf._metadata = height_metadata
        pipeline.prepare(df=invalid_adf)

    adf = AnnotatedDataFrame(dataframe=lat_lon_dataframe,
                             metadata=lat_lon_metadata)

    prepared_pipeline_a = pipeline.prepare(df=adf)
    prepared_pipeline_b = pipeline.prepare(df=adf)

    assert prepared_pipeline_a.processing_graph != prepared_pipeline_b.processing_graph

    with pytest.raises(RuntimeError, match="is not yet ready"):
        assert pipeline.output_specs is None

    assert prepared_pipeline_a.output_specs is not None
    output_columns = [x.name for x in prepared_pipeline_a.output_specs]
    for column in ["longitude", "latitude",
                   "latitude_x", "latitude_y",
                   "delta_longitude", "delta_latitude",
                   "label"]:
        assert column in output_columns

    representation = prepared_pipeline_a.to_str(indent_level=0)
    print("\n")
    print(representation)
    assert representation != ""

    pipeline.transform(df=adf)


def test_data_processing_invalid_pipeline(lat_lon_annotated_dataframe, tmp_path):
    pipeline = DataProcessingPipeline(name="acb", base_dir=tmp_path) \
        .add("transform-a", TransformerA()) \
        .add("transform-c", TransformerC()) \
        .add("transform-b", TransformerB())
    with pytest.raises(RuntimeError, match="Input requirements are not fulfilled"):
        pipeline.prepare(df=lat_lon_annotated_dataframe)


def test_single_element_pipeline(tmp_path):
    data = [["10000000", 0]]
    column_names = ["mmsi", "status"]

    column_specs = [
        DataSpecification(name="mmsi"),
        DataSpecification(name="status", unit=units.deg)
    ]

    df = polars.LazyFrame(data, column_names, orient="row")
    adf = AnnotatedDataFrame(df, MetaData(columns=column_specs))

    class TransformX(PipelineElement):

        @damast.core.describe("Generic transform of x")
        @damast.core.input({"x": {"unit": units.deg}})
        @damast.core.output({"{{x}}_suffix": {"unit": units.deg}})
        def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
            df.lazyframe = df.lazyframe.with_columns(polars.col(self.get_name('x')).alias(f"{self.get_name('x')}_suffix"))
            return df

    pipeline = DataProcessingPipeline(name="TransformStatus",
                                      base_dir=tmp_path)
    pipeline.add("Transform status",
                 TransformX(),
                 name_mappings={"x": "status"})

    adf = pipeline.transform(df=adf)

    assert "status_suffix" in adf.column_names, "Expect 'status_suffix' to be a new column"

    assert adf.metadata['status_suffix'], "Expect metadata to be available for 'status_suffix'"
    assert adf.metadata['status_suffix'].representation_type == polars.Int64, f"Expect representation_type Int64 for 'status_suffix', but got {adf.metadata['status_suffix']}"


class ParseDigits(PipelineElement):
    """Redefines an existing column with a different type"""
    @damast.core.describe("Keep only the digits of x")
    @damast.core.input({"x": {"representation_type": str}})
    @damast.core.output({"x": {"representation_type": int}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        x = self.get_name("x")
        df.lazyframe = df.lazyframe.with_columns(polars.col(x).str.extract(r"(\d+)").cast(polars.Int64))
        return df


def test_output_redefines_column_type(tmp_path):
    df = polars.LazyFrame({"imo": ["IMO9212424", "IMO0001103"]})
    adf = AnnotatedDataFrame(df, AnnotatedDataFrame.infer_annotation(df))

    pipeline = DataProcessingPipeline(name="redefine", base_dir=tmp_path) \
        .add("parse_imo", ParseDigits(), name_mappings={"x": "imo"})
    adf = pipeline.transform(df=adf)

    assert adf.metadata["imo"].representation_type is int
    assert adf.collect()["imo"].to_list() == [9212424, 1103]


def test_pipeline_step_failure_reports_full_traceback(tmp_path):
    """
    Regression test: DataProcessingPipeline._run's exception handler used to truncate the
    original traceback to its last two formatted lines (`tc.format_exception(e)[-2:]`) and
    build the per-input preview via plain (non-f-)strings ("{slot=} " / "{df.head(1).collect)}"
    - literal template text, never interpolated, and with a stray closing paren that would be a
    SyntaxError if it were an f-string). Together this discarded exactly the frames showing
    where in the failing pipeline element the error originated, replacing them with literal
    "{slot=} {df.head(1).collect)}" - which is what actually surfaced to users.
    """
    data = [["10000000", 0]]
    column_names = ["mmsi", "status"]
    column_specs = [
        DataSpecification(name="mmsi"),
        DataSpecification(name="status", unit=units.deg),
    ]
    df = polars.LazyFrame(data, column_names, orient="row")
    adf = AnnotatedDataFrame(df, MetaData(columns=column_specs))

    class TransformXFail(PipelineElement):
        @damast.core.describe("Deliberately failing transform")
        @damast.core.input({"x": {"unit": units.deg}})
        @damast.core.output({"{{x}}_suffix": {"unit": units.deg}})
        def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
            raise ValueError("deliberate-failure-marker")

    pipeline = DataProcessingPipeline(name="TransformStatusFail", base_dir=tmp_path)
    pipeline.add("Transform status", TransformXFail(), name_mappings={"x": "status"})

    with pytest.raises(RuntimeError, match="deliberate-failure-marker") as exc_info:
        pipeline.transform(df=adf)

    # The original ValueError's own traceback frame (pointing at TransformXFail.transform, not
    # just the damast-internal frame that caught it) must survive.
    assert "in transform" in str(exc_info.value)
    assert "ValueError: deliberate-failure-marker" in str(exc_info.value)
    # The per-input preview must be properly interpolated, not the dead "{slot=}" template.
    assert "{slot=}" not in str(exc_info.value)
    assert "input 'df':" in str(exc_info.value)


@pytest.mark.parametrize("varname",["x","xyz"])
def test_decorator_renaming(varname, tmp_path):
    data = [["10000000", 0]]
    column_names = ["mmsi", "status"]

    column_specs = [
        DataSpecification(name="mmsi"),
        DataSpecification(name="status", unit=units.deg)
    ]

    df = polars.LazyFrame(data, column_names, orient="row")
    adf = AnnotatedDataFrame(df, MetaData(columns=column_specs))

    class TransformX(PipelineElement):

        @damast.core.describe("Generic transform of x")
        @damast.core.input({f"{varname}": {"unit": units.deg}})
        @damast.core.output({"{{" + varname + "}}_suffix": {"unit": units.deg}})
        def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
            df[f"{self.get_name(varname)}_suffix"] = df[self.get_name(varname)]
            return df

    assert getattr(TransformX.transform, DECORATED_INPUT_SPECS)[DAMAST_DEFAULT_DATASOURCE][0].name == varname
    assert getattr(TransformX.transform, DECORATED_OUTPUT_SPECS)[0].name == "{{" + varname + "}}_suffix"

    with pytest.raises(RuntimeError, match="Input requirements are not fulfilled"):
        pipeline = DataProcessingPipeline(name="TransformStatus",
                                          base_dir=tmp_path)
        pipeline.add("Transform status",
                     TransformX(),
                     name_mappings={varname: "extra_status"})
        pipeline.transform(df=adf)

    pipeline = DataProcessingPipeline(name="TransformStatus",
                                      base_dir=tmp_path)
    pipeline.add("Transform status",
                 TransformX(),
                 name_mappings={varname: "status"})

    assert getattr(TransformX.transform, DECORATED_INPUT_SPECS)[DAMAST_DEFAULT_DATASOURCE][0].name == varname
    assert getattr(TransformX.transform, DECORATED_OUTPUT_SPECS)[0].name == "{{" + varname + "}}_suffix"

    for node in pipeline.processing_graph.nodes():
        assert node.name
        transformer = node.transformer

    assert transformer.input_specs[DAMAST_DEFAULT_DATASOURCE][0].name == "status"
    assert transformer.output_specs[0].name == "status_suffix"

    repr_before = pipeline.to_str()
    pipeline.transform(df=adf)
    repr_after = pipeline.to_str()
    assert repr_before == repr_after

    assert getattr(TransformX.transform, DECORATED_INPUT_SPECS)[DAMAST_DEFAULT_DATASOURCE][0].name == varname
    assert getattr(TransformX.transform, DECORATED_OUTPUT_SPECS)[0].name == "{{" + varname + "}}_suffix"


class TransformPattern(PipelineElement):
    """A transformer whose output name is derived from a renameable input."""

    @damast.core.describe("Generic transform of x")
    @damast.core.input({"x": {"unit": units.deg}})
    @damast.core.output({"reverse_{{x}}": {"unit": units.deg}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        df[self.get_name("reverse_{{x}}")] = df[self.get_name("x")]
        return df


def test_name_mappings_map_from_the_declared_pattern(tmp_path):
    """A '{{...}}' output is mapped from the pattern itself, not from its resolved form."""
    assert TransformPattern().declared_names == {"x", "reverse_{{x}}"}

    element = TransformPattern()
    DataProcessingPipeline(name="pattern", base_dir=tmp_path).add(
        "transform", element, name_mappings={"x": "status", "reverse_{{x}}": "status_reversed"})

    # the mapping took effect - without it the name would resolve to 'reverse_status'
    assert element.output_specs[0].name == "status_reversed"


def test_name_mappings_reject_an_unknown_name(tmp_path):
    """The resolved form of a pattern is not a key one can map from, so it is still a typo."""
    with pytest.raises(ValueError, match=re.escape("cannot map from: reverse_x")) as exc_info:
        DataProcessingPipeline(name="pattern-typo", base_dir=tmp_path).add(
            "transform", TransformPattern(),
            name_mappings={"x": "status", "reverse_x": "status_reversed"})

    assert "did you mean to map from one of: reverse_{{x}}?" in str(exc_info.value)


def test_toplevel_decorators(tmp_path):
    data = [["10000000", 0]]
    column_names = ["mmsi", "status"]

    column_specs = [
        DataSpecification(name="mmsi"),
        DataSpecification(name="status", unit=units.deg)
    ]

    df = polars.LazyFrame(data, column_names, orient="row")
    adf = AnnotatedDataFrame(df, MetaData(columns=column_specs))

    class TransformX(PipelineElement):

        @damast.describe("Generic transform of x")
        @damast.input({"x": {"unit": units.deg}})
        @damast.output({"{{x}}_suffix": {"unit": units.deg}})
        @damast.artifacts({"file": "test.damast"})
        def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
            df[f"{self.get_name('x')}_suffix"] = df[self.get_name('x')]

            filename = self.parent_pipeline.base_dir / "test.damast"
            with open(filename, "w") as f:
                f.write("test")
            return df

    p = DataProcessingPipeline(name="toplevel-test",
                               base_dir=tmp_path) \
        .add(name="status-transform",
             transformer=TransformX(),
             name_mappings={"x": "status"})
    p.transform(df=adf)


def test_decorators_accept_string_return_annotation(tmp_path):
    """
    A module using 'from __future__ import annotations' (PEP 563) hands the decorators the
    return annotation as a string - the transformer is valid all the same.
    """
    df = polars.LazyFrame([["10000000", 0]], ["mmsi", "status"], orient="row")
    adf = AnnotatedDataFrame(df, MetaData(columns=[DataSpecification(name="mmsi"),
                                                   DataSpecification(name="status", unit=units.deg)]))

    class TransformX(PipelineElement):

        @damast.describe("Generic transform of x")
        @damast.input({"x": {"unit": units.deg}})
        @damast.output({})
        @damast.artifacts({"file": "string-annotation.damast"})
        def transform(self, df: AnnotatedDataFrame) -> "AnnotatedDataFrame":
            (self.parent_pipeline.base_dir / "string-annotation.damast").write_text("test")
            return df

    pipeline = DataProcessingPipeline(name="string-annotation-test", base_dir=tmp_path) \
        .add(name="status-transform", transformer=TransformX(), name_mappings={"x": "status"})
    pipeline.transform(df=adf)

    assert (tmp_path / "string-annotation.damast").exists()


@pytest.mark.parametrize("decorator", [damast.output({}), damast.artifacts({"file": "test.damast"})])
def test_decorators_reject_other_return_annotation(decorator):
    """Any other return annotation - string or not - remains an error."""
    with pytest.raises(RuntimeError, match="AnnotatedDataFrame"):
        @decorator
        def transform(self, df: AnnotatedDataFrame) -> polars.LazyFrame:
            return df

    with pytest.raises(RuntimeError, match="AnnotatedDataFrame"):
        @decorator
        def transform_by_name(self, df: AnnotatedDataFrame) -> "polars.LazyFrame":
            return df


def test_save(tmp_path):
    pipeline = DataProcessingPipeline(name="abc",
                                      base_dir=tmp_path) \
        .add("transform-a", TransformerA()) \
        .add("transform-b", TransformerB()) \
        .add("transform-c", TransformerC())

    pipeline_file = pipeline.save(tmp_path)
    loaded_pipeline = DataProcessingPipeline.load(pipeline_file)
    print(loaded_pipeline)


def test_save_load_state(lat_lon_annotated_dataframe, lat_lon_metadata, tmp_path):
    """
    Test the load/save_state functionality of the pipeline
    """
    pipeline = DataProcessingPipeline(name="a",
                                      base_dir=tmp_path) \
        .add("transform-a", DataProcessorA())

    df_transformed = pipeline.transform(df=lat_lon_annotated_dataframe)
    pipeline.save_state(df=df_transformed, dir=tmp_path)

    loaded_adf = pipeline.load_state(df=lat_lon_annotated_dataframe, dir=tmp_path)

    #for i in range(len(df_transformed)):
        #assert np.array_equiv(df_transformed[i], loaded_adf[i])
    assert XDataFrame(df_transformed).equals(XDataFrame(loaded_adf))

def test_join_operation(data_path, tmp_path):
    pipeline = DataProcessingPipeline(name="ais_preparation",
                                      base_dir=tmp_path) \
        .join("osint", JoinByTimestamp(),
                  name_mappings = {
                      'df': {
                          "timestamp": "date_time_utc",
                      },
                      'other': {
                          "timestamp": "timestamp",
                          "lat": "latitude",
                          "lon": "longitude",
                      }
                  },
        )

    ais_csv = data_path / "test_ais.csv"
    ais_df = AnnotatedDataFrame.from_file(ais_csv)

    osint_csv = data_path / "osint.csv"
    osint_df = AnnotatedDataFrame.from_file(osint_csv, metadata_required=False)

    with pytest.raises(TypeError, match="expected an annotated dataframe"):
        pipeline.transform(ais_csv, osint=osint_df)

    joined_df = pipeline.transform(ais_df, osint=osint_df)

    assert len(osint_df) != len(ais_df)
    assert len(joined_df) == 1
    for column in ["event_type", "lat", "latitude"]:
        assert column in joined_df.columns


def test_join_pipeline(data_path, tmp_path):
    event_pipeline = DataProcessingPipeline(name="event_preparation",
                                      base_dir=tmp_path) \
                .add("lat_cycle_transform", CycleTransformer(n=180), name_mappings={'x': 'latitude'}) \
                .add("lon_cycle_transform", CycleTransformer(n=90), name_mappings={'x': 'longitude'})

    pipeline = DataProcessingPipeline(name="ais_preparation",
                                      base_dir=tmp_path) \
        .join("osint", JoinByTimestamp(), data_source=event_pipeline,
                  name_mappings = {
                      'df': {
                          "timestamp": "date_time_utc",
                      },
                      'other': {
                          "timestamp": "timestamp",
                          "lat": "latitude",
                          "lon": "longitude",
                      }
                  },
        )

    ais_csv = data_path / "test_ais.csv"
    ais_df = AnnotatedDataFrame.from_file(ais_csv)

    osint_csv = data_path / "osint.csv"
    osint_df = AnnotatedDataFrame.from_file(osint_csv, metadata_required=False)

    with pytest.raises(TypeError, match="expected an annotated dataframe"):
        pipeline.transform(ais_csv, osint=osint_df)

    joined_df = pipeline.transform(ais_df, osint=osint_df)

    assert len(osint_df) != len(ais_df)
    assert len(joined_df) == 1
    for column in ["event_type", "lat", "latitude"]:
        assert column in joined_df.columns

def test_join_spatio_temporal_pipeline(data_path, tmp_path):

    from damast.data_handling.transformers import AddTimestamp


    distance_in_km=50
    after_time_in_s=3600*24*7
    before_time_in_s=3600*24

    event_pipeline = DataProcessingPipeline(name="event_preparation",
                                      base_dir=tmp_path
        ).add("event_timestamp",
                 AddTimestamp(),
                 name_mappings={
                     "from": "timestamp",
                     "to": "event_timestamp"
                 }
        )

    pipeline = DataProcessingPipeline(name="ais_preparation",
                                      base_dir=tmp_path
        ).add("message_timestamp",
                 AddTimestamp(),
                 name_mappings={
                     "from": "date_time_utc",
                     "to": "message_timestamp"
                 }
        ).join("osint", JoinSpatioTemporal(
                distance_in_km=distance_in_km,
                after_time_in_s=after_time_in_s,
                before_time_in_s=before_time_in_s,
            ), data_source=event_pipeline,
                  name_mappings = {
                      'df': {
                          "timestamp": "message_timestamp",
                      },
                      'other': {
                          "timestamp": "event_timestamp",
                          "lat": "latitude",
                          "lon": "longitude",
                      }
                  },
        )

    ais_csv = data_path / "test_ais.csv"
    ais_df = AnnotatedDataFrame.from_file(ais_csv)
    ais_df.metadata['lon'].unit = 'deg'
    ais_df.metadata['lat'].unit = 'deg'

    osint_csv = data_path / "osint.csv"
    osint_df = AnnotatedDataFrame.from_file(osint_csv, metadata_required=False)
    osint_df.metadata['longitude'].unit = 'deg'
    osint_df.metadata['latitude'].unit = 'deg'

    event_type_messages = {}
    for e in osint_df.collected().rows(named=True):
        event_type = e['event_type']
        event_longitude = e['longitude']
        event_latitude = e['latitude']
        event_timestamp = e['timestamp']

        matches = []
        for msg in ais_df.collected().rows(named=True):
            msg_latitude = msg['lat']
            msg_longitude = msg['lon']
            msg_timestamp = msg['date_time_utc']

            time_delta = (fromisoformat(msg_timestamp) - fromisoformat(event_timestamp)).total_seconds()
            if time_delta > -before_time_in_s and time_delta < after_time_in_s:
                delta_distance_in_km = great_circle_distance(msg_latitude, msg_longitude,
                                      event_latitude, event_longitude)
                if delta_distance_in_km <= distance_in_km:
                    matches.append(msg)

        event_type_messages[event_type] = matches


    joined_df = pipeline.transform(ais_df, osint=osint_df)
    for column in ["event_type", "lat", "latitude"]:
        assert column in joined_df.columns

    for column in joined_df.columns:
        assert not column.endswith("_redundant")

    assert len(joined_df) == len(ais_df)
    messages_with_events = joined_df.filter(polars.col("event_type").is_not_null())
    for e in messages_with_events.collect().rows(named=True):
        event_type = e['event_type']
        assert len([x for x in event_type_messages[event_type] if x['lat'] == e['lat'] and x['lon'] == e['lon'] and x['date_time_utc'] == e['date_time_utc']]) == 1


# --- input_metadata/output_metadata/validate_record --------------------------------------

class _StepOne(PipelineElement):
    """First step of a chained pipeline: requires only 'alpha'."""
    @damast.core.input({"alpha": {"representation_type": int}})
    @damast.core.output({"alpha_doubled": {"representation_type": int}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        return df


class _StepTwo(PipelineElement):
    """
    Second step: consumes step one's output ('alpha_doubled'), but also requires 'beta' -
    a column step one never asked for, so it must come straight from the datasource.
    """
    @damast.core.input({
        "alpha_doubled": {"representation_type": int},
        "beta": {"representation_type": int},
    })
    @damast.core.output({"gamma": {"representation_type": int}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        return df


def _chained_pipeline(tmp_path):
    return DataProcessingPipeline(name="chained", base_dir=tmp_path) \
        .add("step-one", _StepOne()) \
        .add("step-two", _StepTwo())


def test_input_metadata_accumulates_requirements_across_chained_steps(tmp_path):
    metadata = _chained_pipeline(tmp_path).input_metadata()
    assert {c.name for c in metadata.columns} == {"alpha", "beta"}


def test_input_metadata_unknown_datasource_raises(tmp_path):
    pipeline = DataProcessingPipeline(name="single", base_dir=tmp_path).add("step-one", _StepOne())
    with pytest.raises(ValueError, match="unknown datasource"):
        pipeline.input_metadata(datasource="does-not-exist")


def test_output_metadata_reflects_full_chain_without_prepare(tmp_path):
    # 'alpha' itself is still guaranteed too: @output only ever adds columns, so once a column
    # is known present it stays present downstream, even though only 'alpha_doubled' is
    # declared as newly added output.
    metadata = _chained_pipeline(tmp_path).output_metadata()
    assert {c.name for c in metadata.columns} == {"alpha", "alpha_doubled", "beta", "gamma"}


def test_describe_reports_columns_required_by_later_steps_too(tmp_path):
    interface_section = _chained_pipeline(tmp_path).describe().split("Interface:")[1].split("Steps:")[0]
    assert re.search(r"\balpha\b", interface_section)
    assert re.search(r"\bbeta\b", interface_section)


def test_validate_record_accepts_conformant_record(tmp_path):
    record = _chained_pipeline(tmp_path).validate_record({"alpha": 1, "beta": 2})
    assert record.alpha == 1
    assert record.beta == 2


def test_validate_record_rejects_missing_required_field(tmp_path):
    with pytest.raises(pydantic.ValidationError):
        _chained_pipeline(tmp_path).validate_record({"alpha": 1})


def test_validate_record_rejects_wrong_type(tmp_path):
    with pytest.raises(pydantic.ValidationError):
        _chained_pipeline(tmp_path).validate_record({"alpha": "not-an-int", "beta": 2})


class _JoinStep(PipelineElement):
    @damast.core.input({"key": {"representation_type": int}})
    @damast.core.input({"key": {"representation_type": int}}, label="other")
    @damast.core.output({"joined": {"representation_type": int}})
    def transform(self, df: AnnotatedDataFrame, other: AnnotatedDataFrame) -> AnnotatedDataFrame:
        return df


class _PostJoinStep(PipelineElement):
    """Requires a column neither branch of the preceding join declares - can't be statically
    attributed to either side's datasource."""
    @damast.core.input({"extra": {"representation_type": int}})
    @damast.core.output({"result": {"representation_type": int}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        return df


def test_input_metadata_raises_for_ambiguous_post_join_requirement(tmp_path):
    pipeline = DataProcessingPipeline(name="joined", base_dir=tmp_path) \
        .join("other", _JoinStep(), name_mappings={"df": {}, "other": {}}) \
        .add("post-join", _PostJoinStep())

    with pytest.raises(RuntimeError, match="cannot be statically attributed"):
        pipeline.input_metadata()


# --- @output(..., exclusive=True) ----------------------------------------------------------

def _annotated(**columns) -> AnnotatedDataFrame:
    df = polars.LazyFrame(columns)
    return AnnotatedDataFrame(df, AnnotatedDataFrame.infer_annotation(df))


class _SelectAlpha(PipelineElement):
    """Keeps only (the renameable) 'alpha' and a derived 'alpha_doubled' - drops all other columns."""
    @damast.core.input({"alpha": {"representation_type": int}})
    @damast.core.output({
        "alpha_doubled": {"representation_type": int},
        "alpha": {"representation_type": int},
    }, exclusive=True)
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        df.lazyframe = df.lazyframe.with_columns((polars.col(self.get_name("alpha")) * 2).alias("alpha_doubled"))
        return df


class _ExclusiveJoin(PipelineElement):
    @damast.core.input({"key": {"representation_type": int}})
    @damast.core.input({"key": {"representation_type": int}}, label="other")
    @damast.core.output({"key": {"representation_type": int}}, exclusive=True)
    def transform(self, df: AnnotatedDataFrame, other: AnnotatedDataFrame) -> AnnotatedDataFrame:
        return df


def test_exclusive_output_keeps_only_declared_columns_in_declared_order(tmp_path):
    pipeline = DataProcessingPipeline(name="exclusive", base_dir=tmp_path) \
        .add("select", _SelectAlpha(), name_mappings={"alpha": "a"})
    adf = pipeline.transform(df=_annotated(a=[1, 2], beta=[3, 4], zeta=["x", "y"]))

    assert adf.column_names == ["alpha_doubled", "a"]
    assert {c.name for c in adf.metadata.columns} == {"alpha_doubled", "a"}
    assert adf.collect()["alpha_doubled"].to_list() == [2, 4]


def test_exclusive_output_dropped_column_fails_validation(tmp_path):
    pipeline = DataProcessingPipeline(name="exclusive", base_dir=tmp_path) \
        .add("select", _SelectAlpha()) \
        .add("step-two", _StepTwo())

    with pytest.raises(RuntimeError, match="Input requirements are not fulfilled"):
        pipeline.transform(df=_annotated(alpha=[1], beta=[2]))


def test_exclusive_output_static_interface(tmp_path):
    pipeline = DataProcessingPipeline(name="exclusive", base_dir=tmp_path).add("select", _SelectAlpha())
    assert {c.name for c in pipeline.input_metadata().columns} == {"alpha"}
    assert {c.name for c in pipeline.output_metadata().columns} == {"alpha", "alpha_doubled"}

    pipeline.add("step-two", _StepTwo())
    with pytest.raises(RuntimeError, match="dropped by an upstream step with exclusive output"):
        pipeline.input_metadata()


class _DropBeta(PipelineElement):
    """Removes 'beta' - allowed only as it is listed in dropped_columns()."""
    def __init__(self, declare: bool = True):
        self.declare = declare

    def dropped_columns(self) -> list[str]:
        return ["beta"] if self.declare else []

    @damast.core.input({})
    @damast.core.output({})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        return df.drop(["beta"])


def test_dropped_columns_may_be_removed(tmp_path):
    pipeline = DataProcessingPipeline(name="drop", base_dir=tmp_path).add("drop", _DropBeta())

    adf = pipeline.transform(df=_annotated(alpha=[1], beta=[2]))

    assert adf.column_names == ["alpha"]
    assert "beta" not in {c.name for c in pipeline.output_metadata().columns}


def test_undeclared_removal_still_fails(tmp_path):
    pipeline = DataProcessingPipeline(name="drop", base_dir=tmp_path).add("drop", _DropBeta(declare=False))

    with pytest.raises(RuntimeError, match="column 'beta' was removed"):
        pipeline.transform(df=_annotated(alpha=[1], beta=[2]))


def test_exclusive_output_join(tmp_path):
    pipeline = DataProcessingPipeline(name="exclusive-join", base_dir=tmp_path) \
        .join("other", _ExclusiveJoin(), name_mappings={"df": {}, "other": {}})
    assert {c.name for c in pipeline.output_metadata().columns} == {"key"}

    adf = pipeline.transform(df=_annotated(key=[1], x=[2]), other=_annotated(key=[3], y=[4]))
    assert adf.column_names == ["key"]


# --- checks and statistics deferred to one pass -----------------------------------------------

class _Double(PipelineElement):
    """Declares its output to stay within 0..10 - true for inputs up to 5."""
    @damast.core.input({"x": {"representation_type": int}})
    @damast.core.output({"x2": {"representation_type": int, "value_range": MinMax(0, 10)}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        df.lazyframe = df.lazyframe.with_columns((polars.col("x") * 2).alias("x2"))
        return df


class _CountRows(PipelineElement):
    """Counts the rows that flow through it, i.e. how often the pipeline up to here executes."""
    rows: list[int] = []

    @damast.core.input({"x": {"representation_type": int}})
    @damast.core.output({"y": {"representation_type": int}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        def count(batch: polars.Series) -> polars.Series:
            type(self).rows.append(len(batch))
            return batch

        df.lazyframe = df.lazyframe.with_columns(
            polars.col("x").map_batches(count, return_dtype=polars.Int64).alias("y"))
        return df


@pytest.mark.parametrize("execute", ["export", "collect", "execute"])
def test_a_violated_output_range_raises_when_the_run_executes_naming_the_step(tmp_path, execute):
    pipeline = DataProcessingPipeline(name="deferred", base_dir=tmp_path).add("double", _Double())
    adf = pipeline.transform(df=_annotated(x=[1, 8]))  # x2 = 16 > 10, not checked yet

    with pytest.raises(RuntimeError, match=r"step 'double'.*maximum value '16'"):
        if execute == "export":
            adf.export(tmp_path / "out.parquet")
        else:
            getattr(adf, execute)()
    # nothing written, not even the unfinished file
    assert not list(tmp_path.glob("*out.parquet*"))


def test_export_runs_the_pipeline_once_for_result_checks_and_statistics(tmp_path):
    _CountRows.rows = []
    pipeline = DataProcessingPipeline(name="deferred", base_dir=tmp_path) \
        .add("count", _CountRows()).add("double", _Double())
    adf = pipeline.transform(df=_annotated(x=[1, 2, 3, 4, 5]))
    assert _CountRows.rows == []

    adf.export(tmp_path / "out.parquet")
    # range checks of both steps, the row counts and the statistics, all in the export's pass
    assert sum(_CountRows.rows) == 5
    assert pipeline.processing_stats["double"]["output_dataframe_length"] == 5


def test_export_writes_the_statistics_computed_in_its_pass(tmp_path):
    pipeline = DataProcessingPipeline(name="deferred", base_dir=tmp_path).add("double", _Double())
    pipeline.transform(df=_annotated(x=[1, 2, 3])).export(tmp_path / "out.parquet")

    spec = AnnotatedDataFrame.from_file(tmp_path / "out.parquet").metadata["x2"]
    assert (spec.value_range.min, spec.value_range.max) == (2, 6)
    assert spec.value_stats.total_count == 3
    assert spec.value_stats.mean == 4.0
    assert spec.value_stats.median == 4.0
    # three rows are too few for a sample, so the quantiles are exact
    assert spec.value_stats.quantile_sample_fraction is None


def test_large_results_take_quantiles_from_a_sample(tmp_path):
    rows = 2_000_000
    pipeline = DataProcessingPipeline(name="deferred", base_dir=tmp_path).add("double", _Double())
    adf = pipeline.transform(df=_annotated(x=[i % 6 for i in range(rows)])).execute()

    stats = adf.metadata["x2"].value_stats
    assert stats.quantile_sample_fraction == 0.01
    assert stats.total_count == rows  # counts and means are exact, from all rows
    assert stats.mean == pytest.approx(5.0)
    # x2 takes the values 0, 2, ..., 10 equally often
    assert 4.0 <= stats.median <= 6.0
    assert stats.lower_quantile == pytest.approx(2.0, abs=0.5)
    assert stats.upper_quantile == pytest.approx(8.0, abs=0.5)
# --- per-step effect statistics -------------------------------------------------------------

def _keyed_adf(mmsis: list[int]) -> AnnotatedDataFrame:
    return AnnotatedDataFrame(
        polars.LazyFrame({"mmsi": mmsis}),
        metadata=MetaData([DataSpecification(name="mmsi")]),
        validation_mode=damast.core.ValidationMode.IGNORE,
    )


def _keep_valid_mmsi(tmp_path, **kwargs) -> DataProcessingPipeline:
    from damast.data_handling.transformers.filters import Filter

    return DataProcessingPipeline(name="prepare", base_dir=tmp_path, **kwargs).add(
        "valid_mmsi", Filter(operator=">=", value=999999), name_mappings={"x": "mmsi"})


def test_default_trackers_report_timing_and_rows(tmp_path):
    """The out-of-the-box tracker set covers what a pipeline reported before trackers existed."""
    pipeline = _keep_valid_mmsi(tmp_path)
    pipeline.transform(df=_keyed_adf([0, 1, 2, 3, 999999, 1000000, 1000000, 227991212]))

    stats = pipeline.processing_stats["valid_mmsi"]
    assert set(stats) == {"start_time", "end_time", "processing_time_in_s",
                          "input_dataframe_length", "output_dataframe_length", "rows_removed"}
    assert stats["input_dataframe_length"] == {"df": 8}
    assert stats["output_dataframe_length"] == 4
    assert stats["rows_removed"] == 4


def _scans_of_one_pass(tmp_path, steps: int, **kwargs) -> tuple[int, str]:
    """The Parquet scans in the plan of a pipeline run's single pass, and the result's own plan."""
    from damast.data_handling.transformers.filters import Filter

    source = tmp_path / "mmsi.parquet"
    polars.DataFrame({"mmsi": [0, 1, 2, 3, 999999, 1000000, 1000000, 227991212]}).write_parquet(source)
    adf = AnnotatedDataFrame(polars.scan_parquet(source),
                             metadata=MetaData([DataSpecification(name="mmsi")]),
                             validation_mode=damast.core.ValidationMode.IGNORE)

    pipeline = DataProcessingPipeline(name="prepare", base_dir=tmp_path / f"steps-{steps}", **kwargs)
    for step in range(steps):
        pipeline.add(f"valid_mmsi_{step}", Filter(operator=">=", value=step), name_mappings={"x": "mmsi"})

    result = pipeline.transform(df=adf)
    queries = [query for deferred, _, _ in result.pending._entries for query in deferred.queries]
    plan = polars.explain_all([*queries, result.lazyframe])
    return plan.count("Parquet SCAN"), result.lazyframe.explain()


def test_row_counts_share_the_steps_of_the_single_pass(tmp_path):
    """Each step's row count reuses the step's output instead of rescanning the input and redoing the steps."""
    one_step, _ = _scans_of_one_pass(tmp_path, steps=1)
    five_steps, _ = _scans_of_one_pass(tmp_path, steps=5)

    assert five_steps == one_step

    _, untracked = _scans_of_one_pass(tmp_path, steps=5, trackers=[TimingTracker()])
    assert "CACHE" not in untracked


class _CountPerValue(PipelineElement):
    """Joins its input with an aggregate of itself - its plan reads the step's input twice."""
    @damast.core.input({"x": {"representation_type": int}})
    @damast.core.output({"n": {}})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        counts = df.lazyframe.group_by("x").agg(polars.len().alias("n"))
        df.lazyframe = df.lazyframe.join(counts, on="x", how="left")
        return df


class _CollectInput(PipelineElement):
    """Computes its input right away - as a step that needs the data in memory does."""
    @damast.core.input({"n": {}})
    @damast.core.output({})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        df.lazyframe = df.lazyframe.collect().lazy()
        return df


def test_a_step_joining_its_input_with_itself_runs_with_trackers(tmp_path):
    """A step may collect the output of a self-join, though the trackers put a cache point on it."""
    from damast.data_handling.transformers.filters import Filter

    pipeline = (DataProcessingPipeline(name="self_join", base_dir=tmp_path)
                .add("double", _Double())
                .add("count", _CountPerValue())
                .add("collect", _CollectInput())
                .add("at_least_2", Filter(operator=">=", value=2), name_mappings={"x": "x"}))

    result = pipeline.transform(df=_annotated(x=[1, 2, 2, 3]))

    assert result.collect().sort("x")["n"].to_list() == [2, 2, 1]
    assert pipeline.processing_stats["count"]["output_dataframe_length"] == 4
    assert pipeline.processing_stats["at_least_2"]["rows_removed"] == 1


def test_trackers_can_be_replaced(tmp_path):
    """A given list replaces the defaults rather than adding to them."""
    pipeline = _keep_valid_mmsi(tmp_path, trackers=[RowCountTracker()])
    pipeline.transform(df=_keyed_adf([0, 999999]))

    stats = pipeline.processing_stats["valid_mmsi"]
    assert "rows_removed" in stats
    assert "processing_time_in_s" not in stats


def test_without_trackers_nothing_is_collected(tmp_path):
    pipeline = _keep_valid_mmsi(tmp_path, trackers=[])
    pipeline.transform(df=_keyed_adf([0, 999999]))

    assert pipeline.processing_stats["valid_mmsi"] == {}


def test_key_tracker_reports_removed_entities_through_the_pipeline(tmp_path):
    pipeline = _keep_valid_mmsi(
        tmp_path, trackers=[RowCountTracker(), KeyTracker(["mmsi"], max_removed_keys=3)])
    pipeline.transform(df=_keyed_adf([0, 1, 2, 3, 999999, 1000000, 1000000, 227991212]))

    keys = pipeline.processing_stats["valid_mmsi"]["keys"]["mmsi"]
    assert keys["unique_in"] == 7
    assert keys["unique_out"] == 3
    assert keys["unique_removed"] == 4
    assert keys["removed_sample"] == [0, 1, 2]
    assert keys["removed_truncated"] is True


def test_the_callers_own_tracker_instance_is_the_one_that_runs(tmp_path):
    """
    'prepare' deep-copies the pipeline, so a copied tracker would silently collect instead -
    leaving the instance the caller holds empty.
    """
    tracker = KeyTracker(["mmsi"])
    pipeline = _keep_valid_mmsi(tmp_path, trackers=[tracker])
    pipeline.transform(df=_keyed_adf([0, 999999]))

    assert pipeline.trackers[0] is tracker


def test_trackers_can_be_set_on_a_loaded_pipeline(tmp_path):
    """A pipeline from load() is built from the file alone, so its trackers are the defaults."""
    _keep_valid_mmsi(tmp_path).save(tmp_path)

    pipeline = DataProcessingPipeline.load(tmp_path / "prepare.damast.ppl")
    pipeline.base_dir = tmp_path
    pipeline.trackers = [KeyTracker(["mmsi"])]
    pipeline.transform(df=_keyed_adf([0, 1, 999999]))

    assert pipeline.processing_stats["valid_mmsi"]["keys"]["mmsi"]["unique_removed"] == 2


def test_processing_stats_are_reset_per_run(tmp_path):
    """The stats describe the last run, as the property documents."""
    pipeline = _keep_valid_mmsi(tmp_path, trackers=[RowCountTracker(), KeyTracker(["mmsi"])])

    pipeline.transform(df=_keyed_adf([0, 1, 999999]))
    assert pipeline.processing_stats["valid_mmsi"]["rows_removed"] == 2

    pipeline.transform(df=_keyed_adf([999999, 1000000]))
    assert pipeline.processing_stats["valid_mmsi"]["rows_removed"] == 0
    # reported even when nothing was removed, so the counts are a series across runs
    assert pipeline.processing_stats["valid_mmsi"]["keys"]["mmsi"]["unique_removed"] == 0


def test_transform_writes_a_statistics_report(tmp_path):
    """A run leaves an audit trail on disk, without needing an experiment tracker."""
    import yaml

    pipeline = _keep_valid_mmsi(tmp_path, trackers=[RowCountTracker(), KeyTracker(["mmsi"])])
    adf = pipeline.transform(df=_keyed_adf([0, 1, 999999]))

    # the statistics need the data, so the report is written once the run is executed
    report_file = tmp_path / "prepare.stats.yaml"
    assert not report_file.exists()
    adf.execute()
    assert report_file.exists()

    report = yaml.safe_load(report_file.read_text())
    assert report["name"] == "prepare"
    assert report["steps"]["valid_mmsi"]["rows_removed"] == 2
    assert report["steps"]["valid_mmsi"]["keys"]["mmsi"]["removed_sample"] == [0, 1]


def _two_step_pipeline(tmp_path, name: str) -> DataProcessingPipeline:
    """A pipeline whose steps are named so that alphabetical order is not execution order."""
    from damast.data_handling.transformers.filters import Filter

    pipeline = DataProcessingPipeline(name=name, base_dir=tmp_path)
    pipeline.add("zzz_first", Filter(operator=">=", value=1), name_mappings={"x": "mmsi"})
    pipeline.add("aaa_second", Filter(operator=">=", value=999999), name_mappings={"x": "mmsi"})
    return pipeline


def test_statistics_report_keeps_the_steps_in_execution_order(tmp_path):
    """
    The steps are a sequence of events, and 'yaml.dump' alphabetises keys unless told not to.
    Sorted, anything read back cumulatively - a running duration, say - adds up in an order the
    pipeline never ran in.
    """
    import yaml

    pipeline = _two_step_pipeline(tmp_path, name="ordered")
    pipeline.transform(df=_keyed_adf([0, 1, 999999])).execute()

    report = yaml.safe_load((tmp_path / "ordered.stats.yaml").read_text())

    assert list(report["steps"]) == ["df", "zzz_first", "aaa_second"]
    assert list(report["steps"]) == list(pipeline.processing_stats)
    # guards the test itself: these names have to discriminate, or it would pass either way
    assert list(report["steps"]) != sorted(report["steps"])


def test_save_stats_writes_to_a_given_directory(tmp_path):
    """Without an argument the report lands in base_dir, which transform relies on."""
    import yaml

    pipeline = _two_step_pipeline(tmp_path, name="elsewhere")
    pipeline.transform(df=_keyed_adf([0, 1, 999999]))

    target = tmp_path / "reports" / "nested"
    written = pipeline.save_stats(target)

    assert written == target / "elsewhere.stats.yaml"
    assert list(yaml.safe_load(written.read_text())["steps"]) == list(pipeline.processing_stats)


def test_a_pipeline_on_another_runs_result_computes_both_runs_in_one_pass(tmp_path):
    """The first run's checks and statistics are not lost when its result is processed further."""
    from damast.data_handling.transformers.filters import Filter

    first = _keep_valid_mmsi(tmp_path)
    second = DataProcessingPipeline(name="second", base_dir=tmp_path).add(
        "large_mmsi", Filter(operator=">=", value=1000000), name_mappings={"x": "mmsi"})

    adf = second.transform(df=first.transform(df=_keyed_adf([0, 1, 999999, 1000000])))
    assert adf.collect()["mmsi"].to_list() == [1000000]

    # both reports are written by the one collect - nothing of the first run is left to compute
    assert (tmp_path / "prepare.stats.yaml").exists()
    assert (tmp_path / "second.stats.yaml").exists()
    assert first.processing_stats["valid_mmsi"]["rows_removed"] == 2
    assert second.processing_stats["large_mmsi"]["rows_removed"] == 1


# --- DataProcessingPipeline.extend --------------------------------------------------------------

def test_extend_appends_copies_of_the_steps(tmp_path):
    from damast.data_handling.transformers.filters import DropMissingOrNan

    adf = AnnotatedDataFrame(polars.DataFrame({"x": [1, None, 3], "y": [1.0, 2.0, None]}),
                             MetaData(columns=[DataSpecification("x"), DataSpecification("y")]))
    tail = DataProcessingPipeline(name="tail", base_dir=tmp_path).add("drop y", DropMissingOrNan(),
                                                                      name_mappings={"x": "y"})
    pipeline = DataProcessingPipeline(name="head", base_dir=tmp_path) \
        .add("drop x", DropMissingOrNan(), name_mappings={"x": "x"}) \
        .extend(tail)

    assert [node.name for node in pipeline.processing_graph.nodes()] == ["df", "drop x", "drop y"]
    assert pipeline.transform(df=adf).lazyframe.collect()["x"].to_list() == [1]
    # the appended steps are copies - the original pipeline still runs on its own
    assert tail.transform(df=adf).lazyframe.collect()["x"].to_list() == [1, None]
    tail_uuids = {node.uuid for node in tail.processing_graph.nodes()}
    assert not tail_uuids & {node.uuid for node in pipeline.processing_graph.nodes()}


def test_extend_rejects_a_pipeline_with_several_datasources(tmp_path):
    class JoinStep(PipelineElement):
        @damast.core.input({"key": {}})
        @damast.core.input({"key": {}}, label="other")
        @damast.core.output({"key": {}})
        def transform(self, df: AnnotatedDataFrame, other: AnnotatedDataFrame) -> AnnotatedDataFrame:
            return df

    joined = DataProcessingPipeline(name="joined", base_dir=tmp_path) \
        .join("other", JoinStep(), name_mappings={"df": {}, "other": {}})

    with pytest.raises(ValueError, match="several datasources"):
        DataProcessingPipeline(name="head", base_dir=tmp_path).extend(joined)


# --- running in parts ------------------------------------------------------------------------

def test_a_pipeline_runs_in_parts_only_if_its_steps_stay_within_the_column(tmp_path):
    from damast.data_handling.transformers.augmenters import Lag
    from damast.data_handling.transformers.filters import Filter

    pipeline = (DataProcessingPipeline(name="parts", base_dir=tmp_path)
                .add("valid", Filter(operator=">=", value=0), name_mappings={"x": "x"})
                .add("previous", Lag(1), name_mappings={"group": "mmsi", "sort": "x", "x": "x", "out": "x_lag"}))

    pipeline.check_partitionable("mmsi")
    assert pipeline.stays_within("mmsi")
    assert pipeline.steps_across("x") == ["previous"]

    with pytest.raises(ValueError, match=r"the steps \['previous'\] may combine rows"):
        pipeline.check_partitionable("x")

    pipeline.add("double", _Double())
    with pytest.raises(ValueError, match=r"\['double'\]"):
        pipeline.check_partitionable("mmsi")


def test_a_pipeline_runs_in_parts_only_if_its_trackers_merge(tmp_path):
    from damast.core.tracking import PipelineElementTracker
    from damast.data_handling.transformers.filters import Filter

    class Unmerged(PipelineElementTracker):
        def on_step_end(self, step, dataframes):
            return {}

    pipeline = DataProcessingPipeline(name="parts", base_dir=tmp_path, trackers=[TimingTracker(), Unmerged()]).add(
        "valid", Filter(operator=">=", value=0), name_mappings={"x": "mmsi"})

    with pytest.raises(ValueError, match=r"the trackers \['Unmerged'\] cannot merge"):
        pipeline.check_partitionable("mmsi")


def test_the_statistics_of_parts_merge_into_those_of_one_run(tmp_path):
    from damast.data_handling.transformers.filters import Filter

    def pipeline() -> DataProcessingPipeline:
        return _keep_valid_mmsi(tmp_path, trackers=[TimingTracker(), RowCountTracker(),
                                                    KeyTracker(["mmsi"], max_removed_keys=3)]).add(
            "below_max", Filter(operator="<", value=300000000), name_mappings={"x": "mmsi"})

    mmsis = [0, 1, 2, 3, 999999, 1000000, 1000000, 227991212, 400000000]
    whole = pipeline()
    whole.transform(df=_keyed_adf(mmsis))

    in_parts = pipeline()
    runs = []
    for part in ([0, 1, 999999], [2, 3, 1000000, 1000000], [227991212, 400000000]):
        in_parts.transform(df=_keyed_adf(part))
        runs.append(copy.deepcopy(in_parts.processing_stats))

    merged = in_parts.merge_processing_stats(runs)

    assert merged is in_parts.processing_stats
    for step in ("valid_mmsi", "below_max"):
        for name in ("input_dataframe_length", "output_dataframe_length", "rows_removed", "keys"):
            assert merged[step][name] == whole.processing_stats[step][name], (step, name)

        assert merged[step]["processing_time_in_s"] == pytest.approx(
            sum(run[step]["processing_time_in_s"] for run in runs))
        assert merged[step]["start_time"] == runs[0][step]["start_time"]
        assert merged[step]["end_time"] == runs[-1][step]["end_time"]
