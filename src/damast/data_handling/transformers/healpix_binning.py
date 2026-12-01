"""
Bin positions on the sphere into HEALPix pixels.
"""
import healpix
import numpy as np
import polars as pl

import damast.core
from damast.core.dataframe import AnnotatedDataFrame
from damast.core.dataprocessing import PipelineElement

__all__ = [
    "Healpix",
]


class Healpix(PipelineElement):
    """
    Add the HEALPix pixel id of each position, in the NESTED scheme.

    HEALPix pixels have equal areas at all latitudes. In the NESTED scheme the pixel at half the
    resolution (``nside // 2``) is ``healpix_id >> 2``, so one column serves all coarser resolutions.
    A position that is not on the globe has no pixel (null).

    :param nside: The resolution, a power of 2 - the pixels are about :math:`58.6° / nside` wide,
        e.g. 6.4 km at 1024 and 1.6 km at 4096
    :raise ValueError: If ``nside`` is not a power of 2
    """

    nside: int

    def __init__(self, nside: int = 1024):
        if nside < 1 or nside & (nside - 1):
            raise ValueError(f"{self.__class__.__name__}: nside must be a power of 2, got {nside}")

        self.nside = nside

    @classmethod
    def pixel_ids(cls, latitude: np.ndarray, longitude: np.ndarray, nside: int) -> pl.Series:
        """
        The NESTED HEALPix pixel of each position - null for a position that is not on the globe.

        A missing (NaN) coordinate or one out of range, e.g. AIS' 'not available' latitude 91 and
        longitude 181, gets no pixel, rather than failing the whole batch.

        :param latitude: Latitudes in degrees
        :param longitude: Longitudes in degrees
        :param nside: The HEALPix resolution, a power of 2
        :return: The pixel ids, as many as positions
        """
        latitude = np.asarray(latitude, dtype=np.float64)
        longitude = np.asarray(longitude, dtype=np.float64)

        valid = (np.isfinite(latitude)
                 & np.isfinite(longitude)
                 & (np.abs(latitude) <= 90)
                 & (np.abs(longitude) <= 180))

        ids = np.zeros(len(latitude), dtype=np.int64)
        # with lonlat=True, theta is the longitude and phi the latitude
        ids[valid] = healpix.ang2pix(nside, longitude[valid], latitude[valid], nest=True, lonlat=True)
        return pl.Series(ids, dtype=pl.Int64).set(pl.Series(~valid), None)

    @damast.core.describe("Add the HEALPix pixel id (NESTED) of each position")
    @damast.core.input({
        "lat": {"unit": "deg"},
        "lon": {"unit": "deg"},
    })
    @damast.core.output({
        "healpix_id": {"representation_type": int, "description": "HEALPix pixel id, NESTED scheme"},
    })
    def transform(self, df: AnnotatedDataFrame) -> AnnotatedDataFrame:
        lat = self.get_name("lat")
        lon = self.get_name("lon")

        df.lazyframe = df.lazyframe.with_columns(
            pl.struct(lat, lon).map_batches(
                lambda s: self.pixel_ids(s.struct.field(lat).to_numpy(), s.struct.field(lon).to_numpy(), self.nside),
                return_dtype=pl.Int64,
            ).alias(self.get_name("healpix_id"))
        )
        return df
