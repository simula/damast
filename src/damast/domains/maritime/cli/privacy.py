"""
'damast-maritime privacy': the privacy report of AIS data, see `PrivacyReport`.
"""
from argparse import ArgumentParser
from pathlib import Path

from damast.cli.base import BaseParser
from damast.core.dataframe import AnnotatedDataFrame
from damast.domains.maritime.anonymization import AISColumns, PrivacyReport
from damast.utils.io import Archive


class PrivacyParser(BaseParser):
    """
    Argparser for the privacy report of AIS data, see `PrivacyReport`

    :param parser: The base parser
    """

    def __init__(self, parser: ArgumentParser):
        super().__init__(parser=parser)

        parser.description = "damast-maritime privacy - report what in AIS data can identify a vessel or person"
        parser.add_argument("-f", "--files",
                            help="Files or patterns of the (annotated) data file to assess",
                            nargs="+",
                            type=str,
                            required=True)
        parser.add_argument("-o", "--output-file",
                            help="Save the report as YAML to this file",
                            default=None)
        self.add_assessment_arguments(parser)

    def execute(self, args):
        super().execute(args)
        columns = AISColumns.from_mappings(args.column)

        with Archive(filenames=args.files) as input_files:
            files = [x for x in input_files if AnnotatedDataFrame.get_supported_format(Path(x).suffix)]
            if not files:
                raise RuntimeError(f"Privacy report is not supported for input files: {input_files=}")

            adf = AnnotatedDataFrame.from_files(files=files, metadata_required=False)
            report = self.assess(adf, columns, args)

        print(report)
        if args.output_file:
            print(f"Written: {report.save_yaml(args.output_file)}")

    @staticmethod
    def add_assessment_arguments(parser: ArgumentParser):
        """
        Add the arguments of a `PrivacyReport`: the AIS columns and the settings of the assessment.

        Args:
            parser: The parser to add the arguments to
        """
        parser.add_argument("--column",
                            help="Name of an AIS column in the data as 'field=column', e.g. 'mmsi=MMSI'"
                                 " - fields as damast.domains.maritime.anonymization.AISColumns",
                            nargs="+",
                            default=None)
        parser.add_argument("-k", type=int, default=5,
                            help="Minimum number of vessels per (cell, time bucket) (default: %(default)s)")
        parser.add_argument("--h3-resolution", type=int, default=6,
                            help="H3 resolution of the cells (default: %(default)s)")
        parser.add_argument("--time-bucket", default="10m",
                            help="Interval time is truncated to, as polars duration (default: %(default)s)")
        parser.add_argument("--rest-speed", type=float, default=0.5,
                            help="Speed in knots below which a fix is at rest (default: %(default)s)")

    @staticmethod
    def assess(adf: AnnotatedDataFrame, columns: AISColumns, args) -> PrivacyReport:
        """
        `PrivacyReport` of the data, with the settings of `add_assessment_arguments`.

        Args:
            adf: The data to assess
            columns: Names of the AIS columns in the data
            args: The parsed arguments

        Returns:
            The report
        """
        return PrivacyReport.assess(adf, columns=columns, k=args.k, h3_resolution=args.h3_resolution,
                                    time_bucket=args.time_bucket, rest_speed=args.rest_speed)
