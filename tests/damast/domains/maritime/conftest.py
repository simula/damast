import datetime as dt

import polars
import pytest

from damast.core.dataframe import AnnotatedDataFrame


@pytest.fixture
def crowd_file(tmp_path):
    """6 cargo ships sailing north together for an hour, with BarentsWatch's text timestamps."""
    rows = [(257000000 + v, m) for v in range(6) for m in range(60)]
    df = polars.DataFrame({
        "mmsi": [r[0] for r in rows],
        "msgtime": [(dt.datetime(2026, 7, 1) + dt.timedelta(minutes=r[1])).strftime("%Y-%m-%dT%H:%M:%S+00:00")
                    for r in rows],
        "latitude": [60.0 + 0.001 * r[1] for r in rows],
        "longitude": [5.0] * len(rows),
        "speedOverGround": [10.0] * len(rows),
        "courseOverGround": [0.0] * len(rows),
        "navigationalStatus": [0] * len(rows),
        "shipType": [71] * len(rows),
        "imoNumber": polars.Series([None] * len(rows), dtype=polars.Int64),
        "callSign": ["LA1234"] * len(rows),
        "name": ["SECRET"] * len(rows),
    })
    adf = AnnotatedDataFrame(df, AnnotatedDataFrame.infer_annotation(df))
    for column in ("latitude", "longitude", "courseOverGround"):
        adf.metadata[column].unit = "deg"
    path = tmp_path / "ais.parquet"
    adf.export(path)
    return path
