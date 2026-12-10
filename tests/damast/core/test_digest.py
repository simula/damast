import polars as pl

from damast.core.digest import Digest


def _frame() -> pl.DataFrame:
    return pl.DataFrame({
        "mmsi": [1, 1, 2, None],
        "speed": [0.5, None, 2.0, 1.0],
        "name": ["a", "a", None, "c"],
    })


def test_a_frame_digest_ignores_the_order_of_rows_and_columns():
    frame = _frame()

    digest = Digest.of_frame(frame.lazy())

    assert digest == Digest.of_frame(frame.sample(fraction=1.0, shuffle=True, seed=3).lazy())
    assert digest == Digest.of_frame(frame.select("name", "speed", "mmsi").lazy())
    assert digest["rows"] == 4
    assert digest["schema"] == {"mmsi": "Int64", "name": "String", "speed": "Float64"}


def test_a_frame_digest_ignores_how_a_file_holds_the_rows(tmp_path):
    frame = pl.concat([_frame()] * 50)
    frame.write_parquet(tmp_path / "a.parquet", compression="zstd")
    frame.reverse().write_parquet(tmp_path / "b.parquet", compression="snappy", row_group_size=7)

    assert Digest.of_frame(pl.scan_parquet(tmp_path / "a.parquet")) == Digest.of_frame(
        pl.scan_parquet(tmp_path / "b.parquet"))


def test_a_frame_digest_changes_with_the_content():
    frame = _frame()
    digest = Digest.of_frame(frame.lazy())

    changed_value = frame.with_columns(pl.when(pl.col("mmsi") == 2).then(2.5).otherwise(pl.col("speed")).alias("speed"))
    assert Digest.of_frame(changed_value.lazy())["hash"] != digest["hash"]

    assert Digest.of_frame(frame.rename({"speed": "sog"}).lazy())["schema"] != digest["schema"]
    assert Digest.of_frame(frame.head(3).lazy())["hash"] != digest["hash"]
    # a repeated row counts
    assert Digest.of_frame(pl.concat([frame, frame.head(1)]).lazy())["hash"] != digest["hash"]


def test_an_empty_frame_has_a_digest():
    assert Digest.of_frame(_frame().head(0).lazy())["rows"] == 0


def test_a_data_digest_ignores_the_order_of_keys():
    assert Digest.of_data({"a": 1, "b": [1, 2]}) == Digest.of_data({"b": [1, 2], "a": 1})
    assert Digest.of_data({"a": 1}) != Digest.of_data({"a": 2})
