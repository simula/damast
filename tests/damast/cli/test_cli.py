
import re
import sys
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile

import polars
import pytest
import yaml

import damast.cli.main as cli_main
from damast.cli.data_annotate import DataAnnotateParser
from damast.cli.data_converter import DataConvertParser
from damast.cli.data_inspect import DataInspectParser
from damast.cli.data_processing import DataProcessingParser
from damast.cli.data_watch import DataWatchParser
from damast.cli.experiment import ExperimentParser
from damast.cli.plugins import PluginsParser
from damast.core.dataframe import DAMAST_SPEC_SUFFIX, AnnotatedDataFrame
from damast.core.metadata import MetaData
from damast.core.transformations import PluginManager
from damast.domains.maritime.ais.data_generator import AISTestData


@pytest.fixture
def subparsers():
    return [
        "annotate",
        "convert",
        "experiment",
        "inspect",
        "process",
        "plugins",
        "watch",
    ]

def test_help(subparsers, capsys, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['damast'])
    cli_main.run()
    captured = capsys.readouterr()

    for subparser in subparsers:
        assert re.search(subparser, captured.out)


@pytest.mark.parametrize("name, klass", [
    [ "annotate", DataAnnotateParser ],
    [ "convert", DataConvertParser ],
    [ "inspect", DataInspectParser ],
    [ "experiment", ExperimentParser ],
    [ "process", DataProcessingParser ],
    [ "plugins", PluginsParser ],
    [ "watch", DataWatchParser ],
])
def test_subparser(name, klass, script_runner):
    result = script_runner.run(['damast', name, "--help"])
    assert result.returncode == 0

    test_parser = ArgumentParser()
    klass(parser=test_parser)

    for a in test_parser._actions:
        if a.help == "==SUPPRESS==":
            continue

        for option in a.option_strings:
            assert re.search(option, result.stdout) is not None, f"Should have {option=}"

@pytest.mark.parametrize("filename, incomplete_metadata", [
    ["data.hdf5", True],
    ["test_ais.parquet", False],
    ["test_ais.csv", False],
    ["test_dataframe.csv", False],
    ["test_dataframe.hdf5", True],
])
def test_inspect(data_path, filename, incomplete_metadata, script_runner):
    result = script_runner.run(['damast', 'inspect', '-f', str(data_path / filename)])

    if incomplete_metadata:
        assert result.returncode != 0
        result = script_runner.run(['damast', 'inspect', '-f', str(data_path / filename), '--validation-mode', 'ignore'])

    assert re.search(r"Loading dataframe \(1 files\)", result.stdout) is not None, "Process dataframe"
    assert re.search("shape:", result.stdout) is not None, "Show dataframe"

@pytest.mark.parametrize("filename", [
    "test_ais.parquet",
])
def test_inspect_regex(data_path, filename, script_runner):
    result = script_runner.run(['damast', 'inspect', '-f', str(data_path / filename), "--filter", "date_time_utc =~ 2022-09-01 11:??:??"])
    assert re.search(r"shape:\s+\(2,\s+[0-9]+\)", result.stdout) is not None, "Show dataframe with only 2 rows"


@pytest.mark.parametrize("filename", [
    "test_ais.parquet",
])
def test_inspect_save_as_plain_path(data_path, filename, tmp_path, script_runner):
    output_file = tmp_path / "filtered.parquet"
    result = script_runner.run([
        'damast', 'inspect', '-f', str(data_path / filename),
        '--filter', 'date_time_utc =~ 2022-09-01 11:??:??',
        '--save-as', str(output_file),
    ])

    assert result.returncode == 0
    assert output_file.exists()
    loaded = AnnotatedDataFrame.from_files([str(output_file)])
    assert loaded.dataframe.collected().height == 2


@pytest.mark.parametrize("filename", [
    "test_ais.parquet",
])
def test_inspect_save_as_partitioned_by_column(data_path, filename, tmp_path, script_runner):
    result = script_runner.run([
        'damast', 'inspect', '-f', str(data_path / filename),
        '--filter', 'cog > 0',
        '--save-as', f"column:mmsi:{tmp_path}/vessel_{{mmsi}}",
    ])

    assert result.returncode == 0
    written = sorted(tmp_path.glob("vessel_*.parquet"))
    assert len(written) == 5

    loaded = AnnotatedDataFrame.from_files([str(p) for p in written])
    assert loaded.dataframe.collected().height == 13


@pytest.mark.parametrize("filename", [
    "test_ais.parquet",
])
def test_inspect_export_metadata(data_path, filename, tmp_path, script_runner):
    output_file = tmp_path / "exported.spec.yaml"
    result = script_runner.run([
        'damast', 'inspect', '-f', str(data_path / filename),
        '--export-metadata', str(output_file),
    ])

    assert result.returncode == 0
    assert output_file.exists()

    metadata = MetaData.load_yaml(output_file)
    original = AnnotatedDataFrame.from_files([str(data_path / filename)]).metadata
    assert [c.name for c in metadata.columns] == [c.name for c in original.columns]


@pytest.mark.parametrize("filename", [
    "test_ais.parquet",
])
def test_inspect_export_metadata_creates_parent_dirs(data_path, filename, tmp_path, script_runner):
    output_file = tmp_path / "nested" / "dir" / "exported.spec.yaml"
    result = script_runner.run([
        'damast', 'inspect', '-f', str(data_path / filename),
        '-e', str(output_file),
    ])

    assert result.returncode == 0
    assert output_file.exists()


@pytest.mark.parametrize("filename", [
    "test_ais.parquet",
])
def test_inspect_export_metadata_reflects_filter(data_path, filename, tmp_path, script_runner):
    output_file = tmp_path / "filtered.spec.yaml"
    result = script_runner.run([
        'damast', 'inspect', '-f', str(data_path / filename),
        '--filter', 'date_time_utc =~ 2022-09-01 11:??:??',
        '--export-metadata', str(output_file),
    ])

    assert result.returncode == 0
    assert output_file.exists()

    metadata = MetaData.load_yaml(output_file)
    mmsi_range = next(c for c in metadata.columns if c.name == "mmsi").value_range
    assert mmsi_range is not None, "value_range should have been recomputed for the filtered rows"


@pytest.mark.parametrize("filename, spec_filename", [
    ["test_ais.csv", f"test_ais{DAMAST_SPEC_SUFFIX}"]
])
def test_annotate(data_path, filename, spec_filename, tmp_path, script_runner):
    result = script_runner.run(['damast', 'annotate', '-f', str(data_path / filename), '-o', tmp_path])

    assert result.returncode == 0

    with open(tmp_path / spec_filename, "r") as f:
        written_spec = yaml.load(f, Loader=yaml.SafeLoader)

    with open(data_path / spec_filename, "r") as f:
        expected_spec = yaml.load(f, Loader=yaml.SafeLoader)
        expected_spec["annotations"]["source"] = [str(data_path / filename)]

    assert written_spec['annotations'] == expected_spec['annotations']

    written_columns = written_spec['columns']
    expected_columns = expected_spec['columns']

    for idx, column in enumerate(written_columns):
        for field in column:
            if type(field) is float:
                column.assert_approx(expected_columns[idx][field])
            elif type(field) is dict:
                for subfield in field:
                    expected_subfield_value = expected_columns[idx][field][subfield]
                    written_subfield_value = field[subfield]
                    expected_subfield_value.assert_approx(written_subfield_value)
            else:
                column == expected_columns[idx][field]


@pytest.mark.parametrize("filename", [
    "test_ais.csv"
])
def test_annotate_non_existing_column(data_path, filename, tmp_path, script_runner):
    result = script_runner.run(['damast', 'annotate', '-f', str(data_path / filename), '-o', tmp_path, '--set-unit', 'no-column:deg'])

    assert result.returncode == 1
    assert re.search(r"'no-column' does not exist", result.stdout) is not None, "Error on missing column presented"


@pytest.mark.parametrize("filename, spec_filename", [
    ["test_ais.barentswatch.csv", f"barentswatch{DAMAST_SPEC_SUFFIX}"]
])
def test_annotate_with_metadata_file(data_path, filename, spec_filename, tmp_path, script_runner):
    output_file = tmp_path / "ais.barentswatch.parquet"

    # First export to parquet
    result = script_runner.run(['damast', 'convert', '-f', str(data_path / filename), "--output-file", output_file])
    assert result.returncode == 0

    adf = AnnotatedDataFrame.from_file(filename=output_file)
    assert adf.dtype('courseOverGround') == polars.String
    assert adf.metadata['courseOverGround'].unit is None, "courseOverGround should be without unit"
    assert adf.metadata['latitude'].unit is None, "latitude should be without unit 'deg'"

    # Then check
    result = script_runner.run(['damast', 'annotate', '-f', output_file, '-m', str(data_path / spec_filename), '--apply', '--inplace', '--set-unit', 'latitude:rad'])
    assert result.returncode == 0, result.stdout + result.stderr
    adf = AnnotatedDataFrame.from_file(filename=output_file)

    assert adf.dtype('courseOverGround') == polars.Float64
    assert adf.metadata['courseOverGround'].unit == 'deg', "course over ground has been set with the correct unit"
    assert adf.metadata['longitude'].unit == 'deg', "longitude should be unit 'deg'"

    assert adf.metadata['latitude'].unit == 'rad', "latitude should be unit 'rad', resulting from override via --set-unit"



@pytest.mark.parametrize("filename, spec_filename", [
    ["test_ais.csv", f"test_ais{DAMAST_SPEC_SUFFIX}"]
])
def test_convert(data_path, filename, spec_filename, tmp_path, script_runner):

    output_file = Path(tmp_path) / (Path(filename).stem + ".parquet")

    result = script_runner.run(['damast', 'convert', '-f', str(data_path / filename), '--output-dir', tmp_path])
    assert result.returncode == 0
    assert output_file

    result = script_runner.run(['damast', 'convert', '-f', spec_filename, '--output-dir', tmp_path])
    assert result.returncode != 0


@pytest.mark.parametrize("filename, spec_filename", [
    ["test_ais.csv", f"test_ais{DAMAST_SPEC_SUFFIX}"]
])
def test_convert_save_as_plain_path(data_path, filename, spec_filename, tmp_path, script_runner):
    output_file = tmp_path / "combined.parquet"
    result = script_runner.run(['damast', 'convert', '-f', str(data_path / filename), '--save-as', str(output_file)])

    assert result.returncode == 0
    assert output_file.exists()
    loaded = AnnotatedDataFrame.from_files([str(output_file)])
    assert loaded.dataframe.collected().height == 13


@pytest.mark.parametrize("filename, spec_filename", [
    ["test_ais.csv", f"test_ais{DAMAST_SPEC_SUFFIX}"]
])
def test_convert_save_as_partitioned_by_column(data_path, filename, spec_filename, tmp_path, script_runner):
    result = script_runner.run([
        'damast', 'convert', '-f', str(data_path / filename),
        '--save-as', f"column:mmsi:{tmp_path}/vessel_{{mmsi}}",
    ])

    assert result.returncode == 0
    written = sorted(tmp_path.glob("vessel_*.parquet"))
    assert len(written) == 5
    loaded = AnnotatedDataFrame.from_files([str(p) for p in written])
    assert loaded.dataframe.collected().height == 13


@pytest.mark.parametrize("filename, spec_filename", [
    ["test_ais.csv", f"test_ais{DAMAST_SPEC_SUFFIX}"]
])
def test_convert_save_as_conflicts_with_output_file(data_path, filename, spec_filename, tmp_path, script_runner):
    result = script_runner.run([
        'damast', 'convert', '-f', str(data_path / filename),
        '--save-as', str(tmp_path / "a.parquet"),
        '--output-file', str(tmp_path / "b.parquet"),
    ])

    assert result.returncode != 0
    assert re.search("cannot be used together", result.stdout)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="ratarmount does not (easily) run on windows")
@pytest.mark.parametrize("filename, spec_filename", [
    ["test_ais.csv", f"test_ais{DAMAST_SPEC_SUFFIX}"]
])
def test_convert_zip(data_path, filename, spec_filename, tmp_path, script_runner):
    output_zip = tmp_path / f"{Path(filename)}.zip"
    with ZipFile(output_zip, 'w') as f:
        f.write(str(data_path / filename), arcname=filename)
        f.write(str(data_path / spec_filename), arcname=spec_filename)


    assert Path(output_zip).exists()

    output_file = Path(tmp_path) / (Path(filename).stem + ".parquet")

    result = script_runner.run(['damast', 'convert', '-f', output_zip, '--output-dir', tmp_path])
    assert result.returncode == 0
    assert output_file.exists()

#@pytest.mark.parametrize("filename, spec_filename", [
#    ["test_ais.csv", f"test_ais{DAMAST_SPEC_SUFFIX}"]
#])
#def test_fail_convert_zip(data_path, filename, spec_filename, tmp_path, script_runner, monkeypatch):
#    import damast
#    monkeypatch.setattr(damast.utils.io, "DAMAST_ARCHIVE_SUPPORT_AVAILABLE", False)
#
#    output_zip = tmp_path / f"{Path(filename)}.zip"
#    with ZipFile(output_zip, 'w') as f:
#        f.write(str(data_path / filename), arcname=filename)
#        f.write(str(data_path / spec_filename), arcname=spec_filename)
#
#    assert Path(output_zip).exists()
#    output_file = Path(tmp_path) / (Path(filename).stem + ".parquet")
#
#    result = script_runner.run(['damast', 'convert', '-f', output_zip, '--output-dir', tmp_path])
#    assert result.returncode == 1
#    assert not output_file.exists()


@pytest.mark.skipif(sys.platform.startswith("win"), reason="ratarmount does not (easily) run on windows")
@pytest.mark.parametrize("filename, spec_filename", [
    ["test_ais.csv", f"test_ais{DAMAST_SPEC_SUFFIX}"]
])
def test_convert_zip_zip(data_path, filename, spec_filename, tmp_path, script_runner):

    output_zip = Path("/tmp") / f"{Path(filename)}.zip"
    with ZipFile(output_zip, 'w') as f:
        f.write(str(data_path / filename), arcname=filename)
        f.write(str(data_path / spec_filename), arcname=spec_filename)

    assert Path(output_zip).exists()

    output_zip_zip = tmp_path / f"{Path(filename)}.zip.zip"
    with ZipFile(output_zip_zip, 'w') as f:
        f.write(output_zip, arcname=output_zip_zip.name)

    assert Path(output_zip_zip).exists()

    output_file = Path(tmp_path) / (Path(filename).stem + ".parquet")

    result = script_runner.run(['damast', 'convert', '-f', output_zip_zip, '--output-dir', tmp_path])
    assert result.returncode == 0
    assert output_file.exists()

def test_convert_n_to_1(tmp_path, script_runner):
    input_files = []
    output_file = Path(tmp_path) / "test-convert-n-to-1.parquet"

    number_of_trajectories = 10
    max_range = 3
    for i in range(max_range):
        input_file = Path(tmp_path) / f"{i}.csv"
        input_files.append(input_file.resolve())

        ais_test_data = AISTestData(number_of_trajectories=number_of_trajectories)
        ais_test_data.dataframe.write_csv(str(input_file))

    run_cmd = ['damast', 'convert', '-f']
    run_cmd += input_files
    run_cmd += ['--output-file', str(output_file)]

    result = script_runner.run(run_cmd)
    assert result.returncode == 0
    assert output_file

    df = AnnotatedDataFrame.from_file(output_file, metadata_required=False)
    number_of_mmsis = len(set(df.mmsi.collect().to_series()))
    assert number_of_mmsis <= number_of_trajectories*max_range
    assert number_of_mmsis >= number_of_trajectories*(max_range-1)

def test_convert_n_to_n(tmp_path, script_runner):
    input_files = []

    number_of_trajectories = 10
    max_range = 3
    for i in range(max_range):
        input_file = Path(tmp_path) / f"{i}.csv"
        input_files.append(input_file.resolve())

        ais_test_data = AISTestData(number_of_trajectories=number_of_trajectories)
        ais_test_data.dataframe.write_csv(str(input_file))

    run_cmd = ['damast', 'convert', '-f']
    run_cmd += input_files
    run_cmd += ['--output-dir', str(tmp_path)]

    result = script_runner.run(run_cmd)
    assert result.returncode == 0
    for f in input_files:
        output_file = tmp_path / f"{f.stem}.parquet"
        assert output_file

        df = AnnotatedDataFrame.from_file(output_file, metadata_required=False)
        number_of_mmsis = len(set(df.mmsi.collect().to_series()))
        assert number_of_mmsis == number_of_trajectories


def test_annotate_representation_type(tmp_path, script_runner):
    """
    Use case:
        a column is automatically inferred to be of a numeric type, but should be actually of string type
        the user corrects the type using damast annotate --set-representation_type column_name:String -f <filename>
        user checks the result via damast inspect -f <filename>

    While polar keeps autoinferring the type to int, the embedded schema will be used to
    cast the data to the spec/expected type
    """
    df = polars.DataFrame({
            "a": [1,2,3,4],
            "b": ["A", "B", "C", "D"]
        })

    data_file = tmp_path / "test.parquet"
    df.write_parquet(data_file)

    result = script_runner.run(['damast', "annotate", "-f", data_file, "--set-representation_type", "a:String"])
    expected_data_file = Path(tmp_path / "test-annotated.parquet")
    expected_spec_file = Path(tmp_path / "test-annotated.spec.yaml")

    assert expected_data_file.exists()
    assert expected_spec_file.exists()

    result = script_runner.run(['damast', "inspect", "-f", expected_data_file])

    # The new representation type should now be str
    assert re.search(r"a:\n\s+is_optional: False\n\s+representation_type: str",result.stdout)
    assert result.returncode == 0


def test_plugins_none_registered(isolate_plugins, script_runner):
    result = script_runner.run(['damast', 'plugins'])
    assert result.returncode == 0
    assert re.search("No transformer plugins registered", result.stdout) is not None


def test_plugins_lists_registered_entry_point(capsys, monkeypatch):
    import importlib.metadata as importlib_metadata

    class FakeEntryPoint:
        name = "AcmeTransformer"
        value = "acme_pkg.transformers:AcmeTransformer"

    def fake_entry_points(*, group):
        assert group == PluginManager.ENTRY_POINT_GROUP
        return [FakeEntryPoint()]

    monkeypatch.setattr(importlib_metadata, "entry_points", fake_entry_points)

    from damast.cli.plugins import PluginsParser
    parser = PluginsParser(parser=ArgumentParser())
    parser.execute(args=None)

    captured = capsys.readouterr()
    assert captured.out == "acme_pkg\n    AcmeTransformer  .transformers\n"


def test_plugins_lists_transformers_per_package(isolate_plugins, tmp_path, monkeypatch, capsys):
    source = """
from damast.core.transformations import PipelineElement


class {}(PipelineElement):
    pass
"""
    (tmp_path / "doublers.py").write_text(source.format("Doubler"))
    (tmp_path / "long_named_triplers.py").write_text(source.format("LongNamedTripler"))
    monkeypatch.setenv(PluginManager.PLUGIN_PATH_ENV, f"acme_cli={tmp_path}")

    from damast.cli.plugins import PluginsParser
    PluginsParser(parser=ArgumentParser()).execute(args=None)

    assert capsys.readouterr().out == (
        f"acme_cli (local: {tmp_path})\n"
        "    Doubler           .doublers\n"
        "    LongNamedTripler  .long_named_triplers\n"
    )





def _unsorted_file(path: Path) -> Path:
    polars.DataFrame({
        "mmsi": [3, 1, None, 2, 1, 3],
        "time": [5, 9, 1, 4, 2, 1],
        "value": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    }).write_parquet(path)
    return path


@pytest.mark.parametrize("output", ["--save-as", "--output-dir"])
def test_convert_sorts_by_columns(tmp_path, output, script_runner):
    source = _unsorted_file(tmp_path / "input.parquet")
    target = tmp_path / "sorted.parquet" if output == "--save-as" else tmp_path / "out"

    result = script_runner.run(['damast', 'convert', '-f', str(source), output, str(target),
                                '--sort-by', 'mmsi', 'time'])

    assert result.returncode == 0, result.stdout + result.stderr
    written = target if output == "--save-as" else target / "input.parquet"
    frame = AnnotatedDataFrame.from_file(written).collect()
    assert frame.select("mmsi", "time").rows() == [(1, 2), (1, 9), (2, 4), (3, 1), (3, 5), (None, 1)]
    assert frame["value"].to_list() == [0.5, 0.2, 0.4, 0.6, 0.1, 0.3]


def test_convert_refuses_to_sort_by_an_unknown_column(tmp_path, script_runner):
    source = _unsorted_file(tmp_path / "input.parquet")

    result = script_runner.run(['damast', 'convert', '-f', str(source),
                                '--save-as', str(tmp_path / "out.parquet"), '--sort-by', 'MMSI'])

    assert result.returncode != 0
    assert "--sort-by: no column ['MMSI']" in result.stdout
