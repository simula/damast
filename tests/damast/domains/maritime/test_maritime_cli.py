import datetime as dt
from pathlib import Path

import polars
import pytest
import yaml
from polars.testing import assert_frame_equal



def test_privacy_writes_report(tmp_path, script_runner):
    data = tmp_path / "ais.parquet"
    polars.DataFrame({
        "MMSI": [257000000, 257000000, 257000001],
        "time": [dt.datetime(2026, 7, 1, 0, m) for m in range(3)],
        "latitude": [60.0, 60.001, 60.002],
        "longitude": [5.0, 5.0, 5.0],
    }).write_parquet(data)
    report = tmp_path / "ais.privacy.yaml"

    result = script_runner.run(["damast-maritime", "privacy", "-f", str(data), "-o", str(report),
                                "--column", "mmsi=MMSI", "timestamp=time", "-k", "3"])

    assert result.returncode == 0, result.stderr
    content = yaml.safe_load(report.read_text())
    assert content["settings"]["k"] == 3
    assert content["direct_identifiers"]["columns"] == {"MMSI": 2}
    assert content["k_anonymity"]["below_k"] == {"vessels": 2, "vessels_percent": 100.0, "vessels_total": 2, "rows": 3,
                                                 "rows_percent": 100.0}


def test_convert_privacy_minimize(crowd_file, tmp_path, script_runner):
    data = crowd_file
    output = tmp_path / "out" / "ais.min.parquet"

    result = script_runner.run(["damast-maritime", "convert", "-f", str(data), "-o", str(output),
                                "--privacy", "minimize"])

    assert result.returncode == 0, result.stderr
    converted = polars.read_parquet(output)
    assert "mmsi" in converted.columns
    assert not {"imoNumber", "callSign", "name"} & set(converted.columns)
    report = yaml.safe_load((tmp_path / "out" / "ais.min.output.privacy.yaml").read_text())
    assert report["direct_identifiers"]["columns"] == {"mmsi": 6}
    assert report["precision"]["latitude_decimals"] <= 4
    assert (tmp_path / "out" / "ais.min.input.privacy.yaml").exists()
    pipeline = (tmp_path / "out" / "ais.min.damast.ppl").read_text()
    assert "DropColumns" in pipeline and "callSign" in pipeline


def test_convert_privacy_k_anonymity(crowd_file, tmp_path, script_runner, monkeypatch):
    monkeypatch.setenv("AIS_TEST_KEY", "ab" * 32)
    data = crowd_file
    output = tmp_path / "ais.anon.parquet"
    privacy_dir = tmp_path / "privacy"

    result = script_runner.run(["damast-maritime", "convert", "-f", str(data), "-o", str(output),
                                "--privacy", "k-anonymity", "--privacy-key-env", "AIS_TEST_KEY",
                                "--privacy-dir", str(privacy_dir), "--time-bucket", "1h"])

    assert result.returncode == 0, result.stderr
    assert "mmsi" not in polars.read_parquet(output).columns
    report = yaml.safe_load((privacy_dir / "ais.anon.output.privacy.yaml").read_text())
    assert report["direct_identifiers"]["columns"] == {}
    assert report["k_anonymity"]["below_k"]["vessels"] == 0
    assert (privacy_dir / "ais.anon.damast.ppl").exists()
    assert (privacy_dir / "ais.anon.stats.yaml").exists()
    assert "AIS_TEST_KEY" in (privacy_dir / "ais.anon.damast.ppl").read_text()
    assert "ab" * 32 not in (privacy_dir / "ais.anon.damast.ppl").read_text()


@pytest.mark.parametrize("mode", ["minimize", "k-anonymity", "relocation"])
def test_convert_privacy_is_reproduced_by_process(mode, crowd_file, tmp_path, script_runner, monkeypatch):
    monkeypatch.setenv("AIS_TEST_KEY", "ab" * 32)
    data = crowd_file
    output = tmp_path / "ais.anon.parquet"
    rerun = tmp_path / "rerun"

    converted = script_runner.run(["damast-maritime", "convert", "-f", str(data), "-o", str(output),
                                   "--privacy", mode, "--privacy-key-env", "AIS_TEST_KEY",
                                   "--time-bucket", "1h"])
    processed = script_runner.run(["damast", "process", "--pipeline", str(tmp_path / "ais.anon.damast.ppl"),
                                   "--base-dir", str(rerun), "--input-data", str(data),
                                   "--output-file", str(rerun / "ais.anon.parquet")])

    assert converted.returncode == 0, converted.stderr
    assert processed.returncode == 0, processed.stderr
    assert_frame_equal(polars.read_parquet(rerun / "ais.anon.parquet"), polars.read_parquet(output))
    for label in ("input", "output"):
        report = f"ais.anon.{label}.privacy.yaml"
        assert yaml.safe_load((rerun / report).read_text()) == yaml.safe_load((tmp_path / report).read_text())


def test_convert_privacy_report_keeps_data(crowd_file, tmp_path, script_runner):
    data = crowd_file
    output = tmp_path / "copy.parquet"

    result = script_runner.run(["damast-maritime", "convert", "-f", str(data), "-o", str(output),
                                "--privacy", "report"])

    assert result.returncode == 0, result.stderr
    original = polars.read_parquet(data)
    assert polars.read_parquet(output).select(original.columns).equals(original)
    report = yaml.safe_load((tmp_path / "copy.input.privacy.yaml").read_text())
    assert report["dataset"]["rows"] == 360
    assert not (tmp_path / "copy.output.privacy.yaml").exists()


def test_convert_privacy_needs_one_output(crowd_file, tmp_path, script_runner):
    data = crowd_file

    per_file = script_runner.run(["damast-maritime", "convert", "-f", str(data), "--output-dir", str(tmp_path / "out"),
                                  "--privacy", "report"])
    partitioned = script_runner.run(["damast-maritime", "convert", "-f", str(data), "--privacy", "report",
                                     "--save-as", f"column:mmsi:{tmp_path}/by-mmsi/{{mmsi}}"])

    assert per_file.returncode == 1
    assert "--save-as or --output-file" in per_file.stdout
    assert partitioned.returncode == 1
    assert "--privacy-dir" in partitioned.stdout


@pytest.mark.parametrize("subcommand", ["convert", "privacy"])
def test_subcommands(subcommand, script_runner):
    result = script_runner.run(["damast-maritime", subcommand, "--help"])

    assert result.returncode == 0
    assert "--privacy" in result.stdout if subcommand == "convert" else "--column" in result.stdout


def test_core_convert_has_no_privacy_mode(script_runner):
    result = script_runner.run(["damast", "convert", "--help"])

    assert result.returncode == 0
    assert "--privacy" not in result.stdout



def _two_source_lake(base):
    for source, mmsi_column in (("aisdk", "MMSI"), ("noaa", "mmsi")):
        for day in (1, 2):
            folder = base / f"source={source}" / "year=2026" / f"date=2026-06-0{day}"
            folder.mkdir(parents=True)
            polars.DataFrame({
                mmsi_column: [222, 111],
                "time": [dt.datetime(2026, 6, day, 10), dt.datetime(2026, 6, day, 11)],
                "lat": [55.0, 56.0],
                "lon": [10.0, 11.0],
            }).write_parquet(folder / "part.parquet")

    (base / "source-mapping.yaml").write_text(
        "aisdk:\n  columns: {mmsi: MMSI, timestamp: time, latitude: lat, longitude: lon}\n"
        "noaa:\n  columns: {mmsi: mmsi, timestamp: time, latitude: lat, longitude: lon}\n")
    return base


def _report(result) -> dict:
    assert result.returncode == 0, result.stdout + result.stderr
    # the CLI names the subcommand's parser first
    return yaml.safe_load(result.stdout.split("Subparser: DatalakePrepareParser\n", 1)[1])


def test_datalake_prepare_reports_sorts_and_hashes(tmp_path, script_runner):
    from damast.domains.maritime.ais import AISDataLake, AISLakeInput

    lake = _two_source_lake(tmp_path / "lake")
    index_dir = tmp_path / "index"

    checked = _report(script_runner.run(["damast-maritime", "datalake-prepare", "--lake", str(lake), "--check-sorted"]))
    assert list(checked) == ["aisdk", "noaa"]
    assert {key: checked["noaa"][key] for key in ("files", "first_day", "last_day", "misplaced")} == {
        "files": 2, "first_day": "2026-06-01", "last_day": "2026-06-02", "misplaced": []}
    assert len(checked["noaa"]["sorting"]["out_of_order"]) == 2

    sorted_ = _report(script_runner.run(["damast-maritime", "datalake-prepare", "--lake", str(lake),
                                         "--source", "noaa", "--date-from", "2026-06-02", "--sort",
                                         "--checksums", "--index-dir", str(index_dir)]))
    assert list(sorted_) == ["noaa"]
    assert sorted_["noaa"]["files"] == 1
    assert len(sorted_["noaa"]["sorting"]["sorted"]) == 1
    assert sorted_["noaa"]["checksums"]["files"] == 1
    assert (index_dir / "noaa" / AISLakeInput.CHECKSUM_CACHE_FILENAME).is_file()

    sorted_file = next((lake / "source=noaa").rglob("date=2026-06-02/*.parquet"))
    assert AISDataLake(lake).sorted_by(sorted_file) == ["mmsi", "timestamp"]
    assert polars.read_parquet(sorted_file)["mmsi"].to_list() == [111, 222]

    again = _report(script_runner.run(["damast-maritime", "datalake-prepare", "--lake", str(lake / "source=noaa"),
                                       "--check-sorted"]))
    assert [Path(file).parent.name for file in again["noaa"]["sorting"]["out_of_order"]] == ["date=2026-06-01"]


def test_datalake_prepare_builds_the_vessel_index_on_request(tmp_path, script_runner):
    lake = _two_source_lake(tmp_path / "lake")

    report = _report(script_runner.run(["damast-maritime", "datalake-prepare", "--lake", str(lake),
                                        "--vessel-index", "-o", str(tmp_path / "index")]))

    assert {key: report["aisdk"]["vessel_index"][key] for key in ("files", "read", "vessels")} == {
        "files": 2, "read": 2, "vessels": 2}
    assert (tmp_path / "index" / "aisdk" / "vessel-index.parquet").is_file()


def test_datalake_prepare_refuses_an_unknown_source_and_a_missing_index_dir(tmp_path, script_runner):
    lake = _two_source_lake(tmp_path / "lake")

    unknown = script_runner.run(["damast-maritime", "datalake-prepare", "--lake", str(lake),
                                 "--source", "marine-cadastre"])
    assert unknown.returncode != 0
    assert "no source ['marine-cadastre']" in unknown.stdout

    without = script_runner.run(["damast-maritime", "datalake-prepare", "--lake", str(lake), "--checksums"])
    assert without.returncode != 0
    assert "need --index-dir" in without.stdout
