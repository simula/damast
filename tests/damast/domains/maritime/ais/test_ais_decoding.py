import polars as pl
import pytest

from damast.domains.maritime.ais.decoding import AISDecoder
from damast.domains.maritime.ais.navigational_status import AISNavigationalStatus
from damast.domains.maritime.ais.vessel_types import ShipType


def test_valid_position():
    frame = pl.DataFrame(
        {
            "latitude": [55.0, 0.0, 91.0, 10.0, None],
            "longitude": [10.0, 0.0, 10.0, -181.0, 10.0],
        }
    )
    assert frame.select(AISDecoder.valid_position())["latitude"].to_list() == [True, False, False, False, False]


def test_course_degrees_prefers_a_valid_heading():
    frame = pl.DataFrame(
        {
            "heading": [90, 511, 511, None],
            "cog": [80.0, 45.0, 360.0, 10.0],
        }
    )
    assert frame.select(AISDecoder.course_degrees("heading", "cog"))["heading"].to_list() == [90.0, 45.0, None, 10.0]
    assert frame.select(AISDecoder.course_degrees()).to_series().to_list() == [None]


@pytest.mark.parametrize(
    "value, code",
    [
        (80, 80),
        (52.0, 52),
        ("70", 70),
        ("Tanker", 80),
        ("SAR", 51),
        ("Dredging/underwater ops", 33),
        ("Noncombatant (RR Res. 18)", 59),
        (100, None),
        ("no such type", None),
        (True, None),
        (None, None),
    ],
)
def test_decode_ship_type(value, code):
    assert AISDecoder.ship_type(value) == code


@pytest.mark.parametrize(
    "value, code",
    [
        (0, 0),
        ("5", 5),
        ("Under way using engine", 0),
        ("Moored", 5),
        ("undefined", 15),
        ("Restricted manoeuvrability", 3),
        ("Constrained by draught", 4),
        ("Reserved (WIG)", 10),
        ("Pushing ahead / towing alongside", 12),
        ("AIS-SART / MOB / EPIRB", 14),
        ("Unknown", 15),
        (16, None),
        ("no such status", None),
    ],
)
def test_decode_nav_status(value, code):
    assert AISDecoder.nav_status(value) == code


def test_decode_imo_and_clean_text():
    assert AISDecoder.imo("IMO 9074729") == 9074729
    assert AISDecoder.imo(9074729.0) == 9074729
    assert AISDecoder.imo(0) is None
    assert AISDecoder.imo("none") is None

    assert AISDecoder.clean_text("  NORD STAR ") == "NORD STAR"
    assert AISDecoder.clean_text("Unknown") is None
    assert AISDecoder.clean_text("") is None
    assert AISDecoder.clean_text(None) is None


def test_most_common_prefers_available_values():
    counts = pl.DataFrame(
        {
            "mmsi": [1, 1, 1, 2, 3, 3],
            "ship_type": ["0", "Tanker", "Cargo", "0", 70, 80],
            "len": [10, 2, 2, 3, 1, 1],
        },
        strict=False,
    )
    result = AISDecoder.most_common(counts, "mmsi", "ship_type", AISDecoder.ship_type,
                                    unavailable=0, return_dtype=pl.Int32)
    by_mmsi = dict(result.sort("mmsi").iter_rows())
    # "not available" loses to real types; ties go to the smallest code
    assert by_mmsi == {1: 70, 2: 0, 3: 70}


@pytest.mark.parametrize("column, decode, names", [
    ("nav_status", AISDecoder.nav_status, [status.name for status in AISNavigationalStatus]),
    ("ship_type", AISDecoder.ship_type, list(ShipType.get_mapping())),
])
def test_with_codes_decodes_text_as_each_value_is_decoded(column, decode, names):
    labels = AISDecoder.CODED_COLUMNS[column][0]
    values = [
        *names,
        *labels,
        "Under way using engine",
        "  Moored ",
        "Unknown value",
        "unknown",
        "Tanker",
        "Spare 1",
        "5",
        "15",
        "99",
        "100",
        "",
        None,
    ]
    frame = pl.LazyFrame({column: pl.Series(values, dtype=pl.String)})

    decoded = AISDecoder.with_codes(frame).collect()

    assert decoded.schema[column] == pl.Int64
    assert decoded[column].to_list() == [None if value is None else decode(value) for value in values]


def test_with_codes_keeps_numeric_columns():
    frame = pl.LazyFrame({"nav_status": pl.Series([0, 15], dtype=pl.UInt8), "sog": ["1.5", "2"]})

    assert AISDecoder.with_codes(frame).collect().equals(frame.collect())
