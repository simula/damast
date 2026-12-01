import polars
import pytest
import yaml

from damast.core.dataframe import AnnotatedDataFrame
from damast.core.dataprocessing import DataProcessingPipeline
from damast.domains.maritime.anonymization import AISColumns, PrivacyPipeline


@pytest.fixture
def adf(crowd_file) -> AnnotatedDataFrame:
    return AnnotatedDataFrame.from_file(crowd_file)


def run(pipeline: DataProcessingPipeline, adf: AnnotatedDataFrame, tmp_path) -> polars.DataFrame:
    """Run the pipeline as saved and loaded again."""
    loaded = DataProcessingPipeline.load(pipeline.save(tmp_path))
    return loaded.transform(df=adf).lazyframe.collect()


@pytest.mark.parametrize("mode", PrivacyPipeline.MODES)
def test_every_mode_runs_as_saved_and_reports(mode, adf, tmp_path, monkeypatch):
    monkeypatch.setenv("AIS_TEST_KEY", "ab" * 32)
    pipeline = PrivacyPipeline.build(mode, input_columns=adf.column_names, name="release", base_dir=tmp_path,
                                     key_env="AIS_TEST_KEY", time_bucket="1h")

    result = run(pipeline, adf, tmp_path)

    assert len(result) > 0
    assert (tmp_path / "release.input.privacy.yaml").exists()
    assert (tmp_path / "release.output.privacy.yaml").exists() == (mode != "report")


def test_report_leaves_data_unchanged(adf, tmp_path):
    original = adf.lazyframe.collect()
    pipeline = PrivacyPipeline.build("report", input_columns=adf.column_names, name="r", base_dir=tmp_path)

    assert run(pipeline, adf, tmp_path).equals(original)
    assert yaml.safe_load((tmp_path / "r.input.privacy.yaml").read_text())["dataset"]["rows"] == 360


def test_minimize_parses_timestamp_and_drops_identifiers_but_mmsi(adf, tmp_path):
    assert adf.lazyframe.collect_schema()["msgtime"] == polars.String
    pipeline = PrivacyPipeline.build("minimize", input_columns=adf.column_names, base_dir=tmp_path)

    result = run(pipeline, adf, tmp_path)

    assert isinstance(result.schema["msgtime"], polars.Datetime)
    assert "mmsi" in result.columns
    assert not {"imoNumber", "callSign", "name"} & set(result.columns)


def test_key_env_is_saved_but_not_the_key(adf, tmp_path, monkeypatch):
    monkeypatch.setenv("AIS_TEST_KEY", "ab" * 32)
    pipeline = PrivacyPipeline.build("k-anonymity", input_columns=adf.column_names, key_env="AIS_TEST_KEY")

    saved = pipeline.save(tmp_path).read_text()

    assert "AIS_TEST_KEY" in saved
    assert "ab" * 32 not in saved


def test_columns_are_mapped(tmp_path):
    df = polars.DataFrame({"MMSI": [257000000], "time": ["2026-07-01T00:00:00+00:00"], "Latitude": [60.0],
                           "longitude": [5.0]})
    adf = AnnotatedDataFrame(df, AnnotatedDataFrame.infer_annotation(df))
    pipeline = PrivacyPipeline.build("report", input_columns=adf.column_names, name="r", base_dir=tmp_path,
                                     columns=AISColumns(mmsi="MMSI", timestamp="time", lat="Latitude"))

    run(pipeline, adf, tmp_path)

    report = yaml.safe_load((tmp_path / "r.input.privacy.yaml").read_text())
    assert report["direct_identifiers"]["columns"] == {"MMSI": 1}


def test_unknown_mode():
    with pytest.raises(ValueError, match="unknown mode"):
        PrivacyPipeline.build("off", input_columns=[])
