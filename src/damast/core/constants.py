from typing import Any

__all__ = [
    "DECORATED_ARTIFACT_SPECS",
    "DECORATED_DESCRIPTION",
    "DECORATED_INPUT_SPECS",
    "DECORATED_OUTPUT_EXCLUSIVE",
    "DECORATED_OUTPUT_SPECS",
]
DAMAST_DEFAULT_DATASOURCE = "df"

#: The Parquet key/value metadata key under which `AnnotatedDataFrame` saves its metadata
DAMAST_METADATA_KEY = "annotated_dataframe"

#: Name of the report an experiment writes into its run directory
DAMAST_EXPERIMENT_REPORT: str = "experiment-report.yaml"

#: Name of the experiment's specification - what to run - which an experiment writes into its run directory
DAMAST_EXPERIMENT_SPEC: str = "experiment.yaml"

DECORATED_DESCRIPTION = "_damast_description"
"""Attribute description for :func:`describe`"""

DECORATED_ARTIFACT_SPECS = "_damast_artifact_specs"
"""Attribute description for :func:`artifacts`"""

DECORATED_INPUT_SPECS = "_damast_input_specs"
"""Attribute description for :func:`input`"""

DECORATED_OUTPUT_SPECS = "_damast_output_specs"
"""Attribute description for :func:`output`"""

DECORATED_OUTPUT_EXCLUSIVE = "_damast_output_exclusive"
"""Attribute description for :func:`output`'s ``exclusive`` flag"""

DAMAST_HDF5_ROOT: str = "/dataframe"
DAMAST_HDF5_COLUMNS: str = "/dataframe/columns"

DAMAST_SPEC_SUFFIX: str = ".spec.yaml"
DAMAST_SUPPORTED_FILE_FORMATS: dict[str, list[str]] = {
    "parquet": [".parquet", ".pq"],
    "netcdf": [".nc", ".netcdf", ".nc4", ".netcdf4"],
    "hdf": [".h5", ".hdf", ".hdf5"],
    "csv": [".csv"],
}

DAMAST_MOUNT_PREFIX: str = "damast-mount"

DAMAST_CSV_DEFAULT_ARGS: dict[str, Any] = {
    'null_values': ["None", "none", "Null", "null"],
    'infer_schema_length': None
}
