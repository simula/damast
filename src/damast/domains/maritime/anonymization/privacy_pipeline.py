"""
`PrivacyPipeline`: the one pipeline of a privacy mode - everything applied to the data, so a saved
pipeline reproduces the result with 'damast process'.
"""
from dataclasses import asdict
from pathlib import Path
from typing import Any, ClassVar

from damast.core.dataprocessing import DataProcessingPipeline
from damast.data_handling.transformers.augmenters import ParseTimestamp
from damast.data_handling.transformers.filters import DropColumns
from damast.domains.maritime.anonymization.assess_privacy import AssessPrivacy
from damast.domains.maritime.anonymization.minimization import DataMinimization
from damast.domains.maritime.anonymization.privacy_report import PrivacyReport
from damast.domains.maritime.anonymization.strategy import AISColumns, AnonymizationStrategy
from damast.domains.maritime.anonymization.voyage_k_anonymity import VoyageKAnonymity
from damast.domains.maritime.anonymization.voyage_relocation import VoyageRelocation

__all__ = [
    "PrivacyPipeline",
]


class PrivacyPipeline:
    """
    Builds the pipeline of a privacy mode:

    - "report": only `AssessPrivacy` of the data, which is left unchanged
    - "minimize": `DataMinimization`, then the identifiers but the MMSI are dropped - not anonymous
    - "k-anonymity", "relocation": `VoyageKAnonymity`, `VoyageRelocation`

    Every mode but "report" parses the timestamp first (`ParseTimestamp`), and writes the
    `PrivacyReport` of its input and output (`AssessPrivacy`, labels "input" and "output").

    The secret key of the pseudonyms and relocations is never part of the pipeline, only the name of
    the environment variable holding it, see `SecretKeyMixin`.

    Example:

    ```python
    pipeline = PrivacyPipeline.build("k-anonymity", input_columns=adf.column_names,
                                     key_env="AIS_PSEUDONYM_KEY", base_dir="release")
    released = pipeline.transform(df=adf)
    pipeline.save("release")
    ```
    """

    MODES: ClassVar[list[str]] = [
        "report",
        "minimize",
        "k-anonymity",
        "relocation",
    ]

    @classmethod
    def build(cls, mode: str, *, input_columns: list[str], columns: AISColumns | None = None,
              name: str | None = None, base_dir: str | Path | None = None, key_env: str | None = None,
              k: int | None = None, h3_resolution: int | None = None, time_bucket: str | None = None,
              rest_speed: float | None = None, decimals: int | None = None,
              time_resolution: str | None = None) -> DataProcessingPipeline:
        """
        The pipeline of a privacy mode - settings left None take the defaults of the steps.

        Args:
            mode: One of `MODES`
            input_columns: Names of the columns of the data the pipeline is built for
            columns: Names of the AIS columns in the data, the default `AISColumns` if None
            name: Name of the pipeline, "privacy-<mode>" if None
            base_dir: Directory of the reports, the current directory if None
            key_env: Environment variable holding the hex key, see `SecretKeyMixin`
            k: Minimum number of vessels per (cell, time bucket), see `KAnonymityFilter`
            h3_resolution: H3 resolution of the cells, see `GeneralizeSpaceTime`
            time_bucket: Interval time is truncated to, see `GeneralizeSpaceTime`
            rest_speed: Speed, in knots, below which a fix counts as at rest, see `SegmentVoyages`
            decimals: "minimize": decimals positions are rounded to, see `CoarsenPositionTime`
            time_resolution: "minimize": interval time is truncated to, see `CoarsenPositionTime`

        Returns:
            The pipeline

        Raises:
            ValueError: If `mode` is not one of `MODES`
        """
        if mode not in cls.MODES:
            raise ValueError(f"{cls.__name__}.build: unknown mode '{mode}' - use one of: {', '.join(cls.MODES)}")
        if columns is None:
            columns = AISColumns()
        if name is None:
            name = f"privacy-{mode}"
        if base_dir is None:
            base_dir = "."

        columns = columns.available(input_columns)
        assessment = {
            "columns": asdict(columns),
            "k": k,
            "h3_resolution": h3_resolution,
            "time_bucket": time_bucket,
            "rest_speed": rest_speed,
        }
        pipeline = DataProcessingPipeline(name=name, description=f"Privacy mode '{mode}'", base_dir=base_dir)

        if mode == "report":
            return pipeline.add("assess privacy", AssessPrivacy(label="input", **assessment))

        pipeline.add("parse timestamp", ParseTimestamp(), name_mappings={"timestamp": columns.timestamp})
        pipeline.add("assess input privacy", AssessPrivacy(label="input", **assessment))
        pipeline.extend(cls.strategy(mode, columns, key_env=key_env, k=k, h3_resolution=h3_resolution,
                                     time_bucket=time_bucket, rest_speed=rest_speed, decimals=decimals,
                                     time_resolution=time_resolution))

        if mode == "minimize":
            identifiers = PrivacyReport.identifier_columns(input_columns, columns)
            pipeline.add("drop identifiers", DropColumns([c for c in identifiers if c != columns.mmsi]))

        return pipeline.add("assess output privacy", AssessPrivacy(label="output", **assessment))

    @staticmethod
    def strategy(mode: str, columns: AISColumns, **settings: Any) -> AnonymizationStrategy:
        """
        The strategy of a mode but "report" - settings that are None are left out, so the strategy's
        defaults apply.

        Args:
            mode: "minimize", "k-anonymity" or "relocation"
            columns: Names of the AIS columns in the data
            settings: Settings of the strategies, see `build` - those a strategy does not take are ignored

        Returns:
            The strategy
        """
        given = {key: value for key, value in settings.items() if value is not None}

        if mode == "minimize":
            keys = ["rest_speed", "decimals", "time_resolution"]
            return DataMinimization(columns=columns, **{key: given[key] for key in keys if key in given})
        if mode == "k-anonymity":
            keys = ["key_env", "rest_speed", "k", "h3_resolution", "time_bucket"]
            return VoyageKAnonymity(columns=columns, **{key: given[key] for key in keys if key in given})

        keys = ["key_env", "rest_speed"]
        return VoyageRelocation(columns=columns, **{key: given[key] for key in keys if key in given})
