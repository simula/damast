import polars as pl
import pytest

from damast.core.partitions import GroupPartitions, PartitionCount, RowsPerPartition


def _rows_per_group(sizes: dict[int | None, int]) -> pl.LazyFrame:
    return pl.LazyFrame({"group": [group for group, size in sizes.items() for _ in range(size)]},
                        schema={"group": pl.Int64})


def _parts(lazyframe: pl.LazyFrame, partitions: GroupPartitions) -> list[list[int | None]]:
    return [sorted(lazyframe.filter(partitions.expr(i)).collect()["group"].unique().to_list(),
                   key=lambda g: (g is not None, g))
            for i in range(len(partitions))]


def test_parts_are_contiguous_ranges_of_about_the_same_rows():
    lazyframe = _rows_per_group({1: 30, 2: 10, 3: 10, 4: 10, 5: 30, 6: 10})

    partitions = GroupPartitions.balanced(lazyframe, column="group", count=3)

    assert partitions.bounds == [(1, 2), (3, 5), (6, 6)]
    assert partitions.rows == [40, 50, 10]
    assert _parts(lazyframe, partitions) == [[1, 2], [3, 4, 5], [6]]


def test_every_row_is_in_exactly_one_part():
    lazyframe = _rows_per_group({None: 3, 7: 5, 2: 1, 9: 4, 4: 2})

    partitions = GroupPartitions.balanced(lazyframe, column="group", count=2)

    heights = [lazyframe.filter(partitions.expr(i)).collect().height for i in range(len(partitions))]
    assert heights == partitions.rows
    assert sum(heights) == 15
    # rows without a group are in the first part
    assert _parts(lazyframe, partitions)[0][0] is None


def test_there_are_no_more_parts_than_groups():
    lazyframe = _rows_per_group({1: 100, 2: 1})

    partitions = GroupPartitions.balanced(lazyframe, column="group", count=8)

    assert len(partitions) == 2
    assert GroupPartitions.balanced(lazyframe.head(0), column="group", count=3).bounds == []


def test_a_part_without_groups_holds_the_rows_without_a_group():
    lazyframe = _rows_per_group({None: 10, 1: 1})

    partitions = GroupPartitions.balanced(lazyframe, column="group", count=2)

    assert _parts(lazyframe, partitions) == [[None], [1]]


def test_the_description_lists_each_part():
    partitions = GroupPartitions.balanced(_rows_per_group({1: 2, 2: 2}), column="group", count=2)

    assert partitions.describe() == {
        "column": "group",
        "parts": [
            {"first": 1, "last": 1, "rows": 2},
            {"first": 2, "last": 2, "rows": 2},
        ],
    }


def test_at_least_one_part():
    with pytest.raises(ValueError, match="at least 1"):
        GroupPartitions.balanced(_rows_per_group({1: 1}), column="group", count=0)


def test_rows_per_partition_decides_the_count_from_the_rows():
    lazyframe = _rows_per_group({group: 10 for group in range(1, 11)})

    partitions = GroupPartitions.balanced(lazyframe, column="group", count=RowsPerPartition(max_rows=30))

    # 100 rows in parts of at most 30: 4 parts of about 25, of whole groups of 10
    assert len(partitions) == 4
    assert partitions.rows == [30, 20, 30, 20]
    assert RowsPerPartition(max_rows=1000).count(lazyframe.group_by("group").len("rows").collect()) == 1


def test_a_rule_round_trips_through_its_description():
    rule = RowsPerPartition(max_rows=123)
    description = rule.describe()

    assert description == {"class": "damast.core.partitions.RowsPerPartition", "max_rows": 123}
    again = PartitionCount.create(description)
    assert isinstance(again, RowsPerPartition)
    assert again.max_rows == 123

    assert PartitionCount.create(4) == 4
    assert PartitionCount.describe_count(4) == 4
    assert PartitionCount.describe_count(rule) == description


def test_a_count_or_rule_must_be_sensible():
    with pytest.raises(ValueError, match="at least 1"):
        PartitionCount.create(0)

    with pytest.raises(ValueError, match="max_rows must be at least 1"):
        RowsPerPartition(max_rows=0)

    with pytest.raises(TypeError, match="is not a PartitionCount"):
        PartitionCount.create({"class": "damast.core.partitions.GroupPartitions"})
