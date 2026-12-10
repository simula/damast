"""
'damast-maritime land-mask': the land mask of a region - the distance to land on a grid - from land polygons, once per
region, for the look-ahead of a vessel to the coast (`CoastLookAhead`).

Example - the Nordic seas from Natural Earth's 10 m land and minor islands (public domain, from
https://github.com/nvkelso/natural-earth-vector/tree/master/geojson)::

    damast-maritime land-mask --polygons ne_10m_land.geojson ne_10m_minor_islands.geojson \\
        --bbox 53.5 -1 81 32 --resolution 0.005 --output nordic.npz
"""
from __future__ import annotations

import logging
from argparse import ArgumentParser
from pathlib import Path

from damast.cli.base import BaseParser
from damast.core.data_input import Checksums
from damast.domains.maritime.geography import LandMask

logger = logging.getLogger(__name__)


class LandMaskParser(BaseParser):
    """
    Argparser of 'damast-maritime land-mask' - rasterise land polygons to the distance to land over a box

    :param parser: The base parser
    """

    def __init__(self, parser: ArgumentParser):
        super().__init__(parser=parser)

        parser.description = "damast-maritime land-mask - the distance to land over a box, from land polygons"
        parser.add_argument("--polygons",
                            type=Path,
                            nargs="+",
                            required=True,
                            help="GeoJSON files of land (Multi)Polygons in longitude and latitude")
        parser.add_argument("--bbox",
                            type=float,
                            nargs=4,
                            required=True,
                            metavar=("SOUTH", "WEST", "NORTH", "EAST"),
                            help="The box, in degrees")
        parser.add_argument("--resolution",
                            type=float,
                            default=0.005,
                            help="Size of a cell, in degrees (default: %(default)s, about 500 m)")
        parser.add_argument("-o", "--output",
                            type=Path,
                            required=True,
                            help="The mask, .npz")

    def execute(self, args):
        super().execute(args)

        mask = LandMask.from_geojson(args.polygons, bbox=tuple(args.bbox), resolution_deg=args.resolution)
        path = mask.save(args.output)
        rows, columns = mask.distance.shape
        print(f"{path}: {rows} x {columns} cells, SHA-256 {Checksums.sha256(path)}")
