"""
Pipeline step `AssessPrivacy`: write the `PrivacyReport` of the data passing through.
"""
from pathlib import Path
from typing import Any, ClassVar

from damast.core.dataframe import AnnotatedDataFrame
from damast.core.decorators import artifacts, describe, input, output
from damast.core.transformations import PipelineElement
from damast.domains.maritime.anonymization.privacy_report import PrivacyReport
from damast.domains.maritime.anonymization.strategy import AISColumns

__all__ = [
    "AssessPrivacy",
]


class AssessPrivacy(PipelineElement):
    """
    Write the `PrivacyReport` of the data to `<base_dir>/<pipeline name>.<label>.privacy.yaml`, and pass the
    data on unchanged.

    The data is collected once for the report, and the collected data is passed on - so the steps
    before it do not run again when the result is collected.

    Example:

    ```python
    pipeline.add("assess input", AssessPrivacy(label="input", columns={"mmsi": "MMSI"}))
    ```

    Args:
        label: Label of the report, part of its filename, e.g. "input" or "output"
        columns: Names of the AIS columns as 'field: column', see `AISColumns` - the defaults where not given
        k: Minimum number of vessels per (cell, time bucket), see `PrivacyReport.assess`
        h3_resolution: H3 resolution of the cells, see `PrivacyReport.assess`
        time_bucket: Interval time is truncated to, see `PrivacyReport.assess`
        rest_speed: Speed, in knots, below which a fix counts as at rest, see `PrivacyReport.assess`
    """

    #: Suffix of the report files
    REPORT_SUFFIX: ClassVar[str] = ".privacy.yaml"

    def __init__(self, label: str, *, columns: dict[str, str | None] | None = None, k: int | None = None,
                 h3_resolution: int | None = None, time_bucket: str | None = None,
                 rest_speed: float | None = None):
        self.label = label
        self.columns = dict(columns) if columns is not None else {}
        self.k = k
        self.h3_resolution = h3_resolution
        self.time_bucket = time_bucket
        self.rest_speed = rest_speed

    def report_path(self) -> Path:
        """
        The path of the report, in the base directory of the parent pipeline.
        """
        pipeline = self.parent_pipeline
        return Path(pipeline.base_dir) / f"{pipeline.name}.{self.label}{self.REPORT_SUFFIX}"

    def settings(self) -> dict[str, Any]:
        """
        The settings given to `PrivacyReport.assess` - those left None take its defaults.
        """
        settings = {
            "k": self.k,
            "h3_resolution": self.h3_resolution,
            "time_bucket": self.time_bucket,
            "rest_speed": self.rest_speed,
        }
        return {key: value for key, value in settings.items() if value is not None}

    @describe("Write the privacy report of the data")
    @input({})
    @output({})
    @artifacts({"report": f"*{REPORT_SUFFIX}"})
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        df.lazyframe = df.lazyframe.collect().lazy()

        columns = AISColumns(**self.columns).available(df.column_names)
        report = PrivacyReport.assess(df, columns=columns, **self.settings())

        path = self.report_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        report.save_yaml(path)
        return df
