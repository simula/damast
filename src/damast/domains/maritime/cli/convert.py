"""
'damast-maritime convert': 'damast convert' with a privacy mode for AIS data.
"""
import logging
import shlex
from argparse import ArgumentParser
from pathlib import Path

from damast.cli.data_converter import DataConvertParser
from damast.core.dataframe import AnnotatedDataFrame
from damast.core.dataprocessing import DAMAST_STATS_SUFFIX, DataProcessingPipeline
from damast.core.partitioning import SaveAs
from damast.domains.maritime.anonymization import AISColumns, PrivacyPipeline

from .privacy import PrivacyParser

logger = logging.getLogger(__name__)

#: Values of --privacy: no privacy handling, or the mode of a `PrivacyPipeline`
PRIVACY_MODES: list[str] = ["off"] + PrivacyPipeline.MODES


class MaritimeConvertParser(DataConvertParser):
    """
    Argparser of 'damast convert' with the --privacy options, see `prepare_export`

    :param parser: The base parser
    """

    def __init__(self, parser: ArgumentParser):
        super().__init__(parser=parser)

        parser.description = "damast-maritime convert - data conversion with a privacy mode for AIS data"
        privacy = parser.add_argument_group(
            "privacy", "Assess, minimize or anonymize AIS data while converting it - see 'damast-maritime privacy'."
                       " Every mode but 'off' runs a saved pipeline, which writes the privacy report of its input"
                       " (and output) - 'damast process' with that pipeline reproduces the conversion.")
        privacy.add_argument("--privacy",
                             default="off",
                             choices=PRIVACY_MODES,
                             help="'report': only write the report; 'minimize': drop high owner risk vessels,"
                                  " fixes at rest and identifiers but the MMSI, coarsen position and time - not"
                                  " anonymous; 'k-anonymity', 'relocation': anonymize with VoyageKAnonymity or"
                                  " VoyageRelocation (default: %(default)s)")
        privacy.add_argument("--privacy-dir",
                             default=None,
                             help="Directory of the pipeline (<name>.damast.ppl), its privacy reports"
                                  " (<name>.input.privacy.yaml, <name>.output.privacy.yaml) and statistics -"
                                  " <name> is the stem of the output file (default: the output file's directory)")
        privacy.add_argument("--privacy-key-env",
                             default=None,
                             help="Environment variable holding the hex key of the pseudonyms and relocations"
                                  " - without it, a random key is drawn and the output is not reproducible")
        privacy.add_argument("--decimals", type=int, default=4,
                             help="'minimize': decimals positions are rounded to (default: %(default)s)")
        privacy.add_argument("--time-resolution", default="1m",
                             help="'minimize': interval time is truncated to (default: %(default)s)")
        PrivacyParser.add_assessment_arguments(privacy)

    @staticmethod
    def privacy_location(args, save_as: SaveAs | None) -> tuple[Path, str]:
        """
        Directory and name of the privacy pipeline: --privacy-dir, or the output file's directory, and
        the stem of the output.

        Raises:
            ValueError: If the output is not one combined file, or partitioned without --privacy-dir
        """
        if save_as is None:
            raise ValueError("--privacy needs all input combined into one output: use --save-as or --output-file"
                             " - a vessel's track can span input files")
        if save_as.strategy is not None and not args.privacy_dir:
            raise ValueError("--privacy with a partitioned --save-as needs --privacy-dir")

        directory = Path(args.privacy_dir) if args.privacy_dir else save_as.path.parent
        return directory, save_as.path.name.removesuffix(save_as.path.suffix)

    def privacy_pipeline(self, adf: AnnotatedDataFrame, args, directory: Path, name: str) -> Path:
        """
        Build the `PrivacyPipeline` of the --privacy mode from the arguments, and save it.

        Args:
            adf: The data to convert
            args: The parsed arguments
            directory: Directory of the pipeline and its reports
            name: Name of the pipeline

        Returns:
            Path of the saved pipeline
        """
        pipeline = PrivacyPipeline.build(args.privacy,
                                         input_columns=adf.column_names,
                                         columns=AISColumns.from_mappings(args.column),
                                         name=name,
                                         base_dir=directory,
                                         key_env=args.privacy_key_env,
                                         k=args.k,
                                         h3_resolution=args.h3_resolution,
                                         time_bucket=args.time_bucket,
                                         rest_speed=args.rest_speed,
                                         decimals=args.decimals,
                                         time_resolution=args.time_resolution)
        return pipeline.save(directory)

    def apply_privacy(self, adf: AnnotatedDataFrame, args, directory: Path, name: str) -> AnnotatedDataFrame:
        """
        Run the pipeline of the --privacy mode - as loaded from the saved file, so the file is what
        ran, and 'damast process' with it reproduces the result. The key itself is never saved, only
        --privacy-key-env.

        Args:
            adf: The data to convert
            args: The parsed arguments
            directory: Directory of the pipeline and its reports
            name: Name of the pipeline

        Returns:
            The data to export
        """
        if args.privacy in ("k-anonymity", "relocation") and not args.privacy_key_env:
            logger.warning("--privacy-key-env not given: a random key is drawn, so the output cannot be reproduced")

        pipeline_path = self.privacy_pipeline(adf, args, directory, name)
        pipeline = DataProcessingPipeline.load(pipeline_path)
        data = pipeline.transform(df=adf)

        # collected once: a partitioned export must not run the pipeline - and draw a random key - per partition;
        # collecting runs the pending statistics too, which writes <name>.stats.yaml
        result = AnnotatedDataFrame(data.collect(), data.metadata)

        print(f"Privacy pipeline: {pipeline_path}")
        for report in sorted(directory.glob(f"{name}.*.privacy.yaml")):
            print(f"Privacy report: {report}")
        print(f"Processing statistics: {directory / (name + DAMAST_STATS_SUFFIX)}")
        print("Reproduce with: " + shlex.join(["damast", "process", "--pipeline", str(pipeline_path),
                                               "--base-dir", str(directory), "--input-data", *args.files,
                                               "--output-file", "<output>.parquet"]))
        return result

    def prepare_export(self, adf: AnnotatedDataFrame, args, save_as: SaveAs) -> AnnotatedDataFrame:
        if args.privacy == "off":
            return adf
        return self.apply_privacy(adf, args, *self.privacy_location(args, save_as))

    def execute(self, args):
        if args.privacy != "off":
            # fail before loading: the per-file conversion has no combined output to protect
            save_as = SaveAs.parse(args.save_as) if args.save_as else (
                SaveAs(Path(args.output_file)) if args.output_file else None)
            self.privacy_location(args, save_as)
        super().execute(args)
