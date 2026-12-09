"""
Entry point of 'damast-maritime'.
"""
from damast.cli.main import MainParser
from damast.domains.maritime.cli.convert import MaritimeConvertParser
from damast.domains.maritime.cli.datalake_prepare import DatalakePrepareParser
from damast.domains.maritime.cli.land_mask import LandMaskParser
from damast.domains.maritime.cli.privacy import PrivacyParser


def run():
    """
    Run the command line interface of the maritime domain
    """
    main_parser = MainParser(description="damast-maritime - data processing of AIS data")
    main_parser.attach_subcommand_parser(subcommand="convert",
                                         help="Convert a dataset, with a privacy mode for AIS data",
                                         parser_klass=MaritimeConvertParser)
    main_parser.attach_subcommand_parser(subcommand="privacy",
                                         help="Report what in an AIS dataset can identify a vessel or person",
                                         parser_klass=PrivacyParser)
    main_parser.attach_subcommand_parser(subcommand="datalake-prepare",
                                         help="Check an AIS data lake; sort its files, record their checksums,"
                                              " build its vessel index",
                                         parser_klass=DatalakePrepareParser)
    main_parser.attach_subcommand_parser(subcommand="land-mask",
                                         help="The distance to land over a box, from land polygons - for the"
                                              " look-ahead to the coast",
                                         parser_klass=LandMaskParser)
    main_parser.run()


if __name__ == "__main__":
    run()
