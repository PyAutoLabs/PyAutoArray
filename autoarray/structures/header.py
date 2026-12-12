import logging
from typing import Dict, Tuple, Optional

from autoarray.dataset import preprocess


logging.basicConfig()
logger = logging.getLogger(__name__)


class Header:
    # Class-level defaults, so a Header pickled before these attributes existed (e.g. in stored results) unpickles
    # with the documented values: rows as stored, sky frame unknown.
    rows_flipped = False
    sky_frame = "unknown"

    def __init__(
        self,
        header_sci_obj: Dict = None,
        header_hdu_obj: Dict = None,
        original_roe_corner: Tuple[int, int] = None,
        readout_offsets: Optional[Tuple] = None,
        rows_flipped: bool = False,
        sky_frame: str = "unknown",
    ):
        """
        The .fits header information of an array loaded from a .fits file, plus how its rows were mapped on load.

        Parameters
        ----------
        header_sci_obj
            The header of the primary (hdu=0) extension of the .fits file.
        header_hdu_obj
            The header of the extension the array was loaded from.
        original_roe_corner
            The read-out-electronics corner of the array as stored on disk (used by CTI layouts).
        readout_offsets
            The read-out offsets of the array (used by CTI layouts).
        rows_flipped
            Whether the rows of the array were reversed on load (see
            `autoarray.structures.arrays.orientation`). If `True`, memory row 0 is the last row on disk.
        sky_frame
            The sky frame of the loaded array: `"north_up"` (+y north, +x west) when it was resolved on load,
            otherwise `"unknown"`.
        """
        self.header_sci_obj = header_sci_obj
        self.header_hdu_obj = header_hdu_obj
        self.original_roe_corner = original_roe_corner
        self.readout_offsets = readout_offsets
        self.rows_flipped = rows_flipped
        self.sky_frame = sky_frame

    @property
    def date_of_observation(self) -> str:
        return self.header_sci_obj["DATE-OBS"]

    @property
    def time_of_observation(self) -> str:
        return self.header_sci_obj["TIME-OBS"]

    @property
    def exposure_time(self) -> str:
        return self.header_sci_obj["EXPTIME"]

    @property
    def modified_julian_date(self) -> Optional[str]:
        from astropy import time

        if (
            self.date_of_observation is not None
            and self.time_of_observation is not None
        ):
            t = time.Time(self.date_of_observation + "T" + self.time_of_observation)
            return t.mjd
        return None

    def array_eps_to_counts(self, array_eps):
        raise NotImplementedError()

    def array_counts_to_counts_per_second(self, array_counts):
        return preprocess.array_counts_to_counts_per_second(
            array_counts=array_counts, exposure_time=self.exposure_time
        )
