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
    disk_pixel_origin = None
    stale_geometry = False
    _rows_native = None

    def __init__(
        self,
        header_sci_obj: Dict = None,
        header_hdu_obj: Dict = None,
        original_roe_corner: Tuple[int, int] = None,
        readout_offsets: Optional[Tuple] = None,
        rows_flipped: bool = False,
        sky_frame: str = "unknown",
        disk_pixel_origin: Optional[Tuple[int, int]] = None,
        rows_native: Optional[bool] = None,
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
        disk_pixel_origin
            The (row, column) on disk, in the source file's pixel grid, of memory pixel (0, 0) of the array, once it
            has been cropped or padded after loading (`resized_from`). `None` means the array has the shape it was
            loaded with, so memory pixel (0, 0) is disk pixel (0, 0), or the last disk row when `rows_flipped`. A
            step down the memory rows is a step up the disk rows when `rows_flipped`, and down them otherwise.
        rows_native
            Overrides the `rows_native` this header would compute (see the property), e.g. for a WCS-less companion
            that followed data written by PyAutoArray. `None` computes it.
        """
        self.header_sci_obj = header_sci_obj
        self.header_hdu_obj = header_hdu_obj
        self.original_roe_corner = original_roe_corner
        self.readout_offsets = readout_offsets
        self.rows_flipped = rows_flipped
        self.sky_frame = sky_frame
        self.disk_pixel_origin = (
            None if disk_pixel_origin is None else tuple(int(v) for v in disk_pixel_origin)
        )
        self._rows_native = None if rows_native is None else bool(rows_native)

    @property
    def rows_native(self) -> bool:
        """
        Whether the array this header belongs to is in PyAutoArray's native row order (row 0 is the +y edge), so a
        writer may stamp its FITS with ``PYROWS = 'NATIVE'`` (see ``autonerves.fitsable``).

        It is computed from state the header already carries, so it adds nothing to a pickle and a ``Header``
        pickled before it existed answers it too:

        - ``True`` if the orientation was resolved on load (``sky_frame != "unknown"``), whether or not the rows
          were flipped (a WCS can be north-up as stored).
        - ``True`` if there is no source header (``header_hdu_obj is None``): the array was built by the library
          (e.g. simulated), so its rows are native by construction.
        - ``True`` if the source header carries ``PYROWS = 'NATIVE'``: PyAutoArray wrote the file.
        - ``False`` otherwise: a ``"native"`` load of a file with no card (another tool's file, or a legacy one),
          whose row order the library never resolved.

        A value given on construction (``rows_native=``) overrides all of the above.
        """
        if self._rows_native is not None:
            return self._rows_native

        if self.sky_frame != "unknown":
            return True

        if self.header_hdu_obj is None:
            return True

        from autoarray.structures.arrays.orientation import rows_are_native_from

        return bool(rows_are_native_from(self.header_hdu_obj))

    def row_provenance_only(self) -> "Header":
        """
        A copy of this header that keeps only what decides ``rows_native`` (the row-order card, ``rows_flipped``
        and ``sky_frame``), and none of the source file's other cards.

        For arrays rebuilt from this one (masking, noise scaling, the small-datasets centre crop): the row
        provenance carries over, but not the source file's cards. A cropped or rescaled array's source WCS no longer
        describes its pixels, and the plain ``dict`` used for the card (not an astropy header) keeps the rebuilt
        array serialisable with ``to_dict`` / ``from_dict``.
        """
        from autoarray.structures.arrays.orientation import (
            NATIVE_ROWS_HEADER_KEY,
            NATIVE_ROWS_HEADER_VALUE,
            rows_are_native_from,
        )

        header_hdu_obj = None

        if self.header_hdu_obj is not None:
            header_hdu_obj = {}
            if rows_are_native_from(self.header_hdu_obj):
                header_hdu_obj[NATIVE_ROWS_HEADER_KEY] = NATIVE_ROWS_HEADER_VALUE

        return Header(
            header_hdu_obj=header_hdu_obj,
            rows_flipped=self.rows_flipped,
            sky_frame=self.sky_frame,
            rows_native=self._rows_native,
        )

    def cropped_from(
        self, shape_native: Tuple[int, int], memory_offset: Tuple[int, int]
    ) -> "Header":
        """
        A copy of this header for an array cut (or padded) from this header's array of shape ``shape_native``, whose
        memory pixel (0, 0) is memory pixel ``memory_offset`` (row, column; negative when padded) of the old array
        (``Array2D.resized_from``, ``Array2D.trimmed_after_convolution_from``).

        The source file's cards are kept, and ``disk_pixel_origin`` records where the new array's memory pixel
        (0, 0) sits on disk, so a companion's WCS can still be checked against the right pixels
        (``orientation.check_companion_registered``). When the old origin cannot be established (the array's
        shape no longer matches its source file and no origin was recorded) the copy is marked stale, and a later
        registration check refuses it.
        """
        import copy

        from autoarray import exc
        from autoarray.structures.arrays import orientation as orientation_util

        header = copy.copy(self)

        try:
            origin = orientation_util.disk_pixel_origin_of(header=self, shape_native=shape_native)
        except exc.OrientationException:
            header.disk_pixel_origin = None
            header.stale_geometry = True
            return header

        header.disk_pixel_origin = orientation_util.disk_pixel_origin_shifted_from(
            disk_pixel_origin=origin,
            rows_flipped=bool(self.rows_flipped),
            memory_offset=memory_offset,
        )
        return header

    @staticmethod
    def from_row_card(
        hdu_header, header_sci_obj: Dict = None, restore_sky_frame: bool = False
    ) -> "Header":
        """
        A header recording only the row provenance of an array read from a FITS HDU whose header is ``hdu_header``:
        native if it carries ``PYROWS = 'NATIVE'``, not native otherwise (see ``rows_native``).

        For loaders that read an HDU themselves rather than through ``Array2D.from_fits`` (e.g. the PyAutoGalaxy
        aggregator rebuilding a dataset from its ``dataset.fits``). The card is kept in a plain ``dict``, so the
        array stays serialisable with ``to_dict`` / ``from_dict``.

        With ``restore_sky_frame=True`` (only the PyAutoGalaxy aggregator, rebuilding the files a fit wrote), the sky
        frame recorded in the HDU's ``PYFRAME`` card (written for a known frame by the fit's writers, see
        ``orientation.stamp_sky_frames``) is restored as ``sky_frame``; without the card it is ``"unknown"``. A
        card with an unrecognised or undefined value, or one without ``PYROWS = 'NATIVE'``, raises an
        ``OrientationException``. By default (every other loader, e.g. twins) the card is ignored and the frame is
        ``"unknown"``: a general load takes its frame from its ``orientation``.
        """
        from autoarray.structures.arrays.orientation import (
            NATIVE_ROWS_HEADER_KEY,
            NATIVE_ROWS_HEADER_VALUE,
            rows_are_native_from,
            sky_frame_of_header,
        )

        sky_frame = "unknown"
        if restore_sky_frame:
            sky_frame = sky_frame_of_header(hdu_header)

        header_hdu_obj = {}
        if rows_are_native_from(hdu_header):
            header_hdu_obj[NATIVE_ROWS_HEADER_KEY] = NATIVE_ROWS_HEADER_VALUE

        return Header(
            header_sci_obj=header_sci_obj,
            header_hdu_obj=header_hdu_obj,
            sky_frame=sky_frame,
        )

    @staticmethod
    def row_provenance_only_from(header) -> Optional["Header"]:
        """
        ``header.row_provenance_only()`` for a ``Header``, ``None`` for anything else (no header: the array is
        library-built and native).
        """
        if isinstance(header, Header):
            return header.row_provenance_only()
        return None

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
