"""
Resolve the row order of a 2D array loaded from a .fits file.

PyAutoArray holds a 2D array in memory with row 0 at the +y (top) edge. That frame does not change here. What this
module decides is how the rows of a file on disk map to the rows in memory when the file is loaded.

With no ``orientation`` argument a load uses the configured default (``resolve_orientation``): ``"wcs"``, unless
the config line ``fits: {default_orientation: native}`` (in the workspace's ``config/general.yaml``) sets
``"native"``. So by default a standard north-up FITS image loads with +y north and +x west.

- ``"wcs"`` (the default): the file decides, in this order.

  1. A file written by PyAutoArray (card ``PYROWS = 'NATIVE'``, see ``autonerves.fitsable``) is already in memory
     order, so it loads as stored, whatever WCS it carries.
  2. Otherwise its own WCS decides. It must be a 2D equatorial WCS with RA on FITS axis 1 and Dec on FITS axis 2
     (``CTYPE1 = 'RA---...'``, ``CTYPE2 = 'DEC--...'``). Its pixel-to-world matrix is read through astropy, so
     ``CDi_j``, ``PCi_j`` with ``CDELTi`` (``CDELTi`` defaulting to 1) and ``CROTA2`` are all honoured. That matrix
     must be unrotated (off-diagonal terms zero to a relative tolerance) with east to the left (RA decreasing
     along the columns, so +x is west). Then Dec increasing up the rows on disk flips the rows and Dec decreasing
     does not; either way +y is north (``sky_frame="north_up"``). A non-equatorial or swapped axis pair, a rotated
     WCS or east-positive columns raise an `OrientationException` rather than being guessed. Distortion
     (``PV``/``SIP``) terms are ignored.
  3. Otherwise, for a companion loaded with ``data=`` (a mask, PSF or noise-map with no WCS of its own), it follows
     the row order and sky frame of the data it belongs to.
  4. Otherwise (no card, no WCS: e.g. a dataset simulated by an older version) the load is refused with an
     `OrientationException` that names ``orientation="native"`` and the config line.

- ``"native"``: disk row 0 becomes memory row 0, exactly as PyAutoArray loaded every file before the default
  became north-up. The sky orientation of the result is not known (``sky_frame="unknown"``).

- ``"north_up"``: the caller declares the file is a standard FITS image with north up, so disk row 0 is the
  south (bottom) edge. The rows are flipped, so memory row 0 is north and +y points north
  (``sky_frame="north_up"``). Asking for it on a file carrying ``PYROWS = 'NATIVE'`` raises, because flipping it
  would mirror it. It cannot be the configured default.

The typed writers (``aa.output_to_fits``, ``fits_imaging`` and the plotting writers built on them) stamp the card
per array from ``rows_native_from``: an array whose orientation was resolved on load, built by the library, or read
from a stamped file gets the card; an array loaded with ``"native"`` from a file without the card (another tool's
file) is written without it, so the copy resolves exactly like the original.
"""

import warnings
from typing import Optional, Tuple

import numpy as np

from autoarray import exc

# The card ``autonerves.fitsable.stamp_native_rows`` writes on every array PyAutoArray outputs. Duplicated as a
# literal on purpose, for the reason recorded against ``SMALL_DATASETS_HEADER_KEY`` in
# ``autoarray/util/dataset_util.py``: an autonerves too old to write the card is too old to export its name, so an
# import would turn "card absent" (handled: it reads as unknown, like any legacy file) into an ``ImportError``
# that breaks even the default load. Keep in sync with ``NATIVE_ROWS_HEADER_KEY`` in autonerves.
NATIVE_ROWS_HEADER_KEY = "PYROWS"
NATIVE_ROWS_HEADER_VALUE = "NATIVE"


def rows_are_native_from(header) -> Optional[bool]:
    """
    ``True`` if ``header`` carries ``PYROWS = 'NATIVE'`` (written by PyAutoArray, row 0 is the +y edge), otherwise
    ``None`` (unknown: a legacy file or another tool's file). Mirrors ``autonerves.fitsable.rows_are_native_from``.
    """
    if header is None:
        return None

    value = header.get(NATIVE_ROWS_HEADER_KEY)

    if isinstance(value, str) and value.strip().upper() == NATIVE_ROWS_HEADER_VALUE:
        return True

    return None


def rows_native_from(obj) -> bool:
    """
    Whether ``obj`` is in PyAutoArray's native row order (row 0 is the +y edge), so a FITS writer may stamp it
    ``PYROWS = 'NATIVE'``.

    - An ``Array2D`` (or any structure with a ``header``) answers from its header's provenance
      (``Header.rows_native``); with no header it was built by the library and is native.
    - A ``Mask2D`` answers from the provenance ``Mask2D.from_fits`` recorded; any other mask is native.
    - Anything else (a plain ``ndarray``, ``None``) is ``True``: the generic default of
      ``autonerves.fitsable.output_to_fits``.

    Read it before converting to ``.native`` or a NumPy array: a plain array has lost the provenance.
    """
    if obj is None:
        return True

    rows_native = getattr(obj, "rows_native", None)

    if isinstance(rows_native, (bool, np.bool_)):
        return bool(rows_native)

    header = getattr(obj, "header", None)

    if header is None:
        return True

    # Only a 2D image has a row order; a 1D array's card is meaningless and harmless, so it keeps the default.
    shape_native = getattr(obj, "shape_native", None)

    if shape_native is not None and len(shape_native) != 2:
        return True

    rows_native = getattr(header, "rows_native", None)

    if rows_native is None:
        return True

    return bool(rows_native)


def output_to_fits(
    values,
    file_path,
    overwrite: bool = False,
    header_dict: Optional[dict] = None,
    ext_name: Optional[str] = None,
    rows_native: Optional[bool] = None,
):
    """
    Write an array to a .fits file, declaring its row order from its own provenance. Exported as
    ``aa.output_to_fits``.

    This wraps ``autonerves.fitsable.output_to_fits``. When ``rows_native`` is not given it is read from ``values``
    with ``rows_native_from`` before anything converts it to a plain array: an ``Array2D`` loaded with
    ``orientation="native"`` from another tool's file (no ``PYROWS`` card) is written without the card, so a later
    ``orientation="north_up"`` or ``"wcs"`` load of the copy resolves it like the original. Every array the library
    built, resolved on load, or read from a file it wrote is stamped ``PYROWS = 'NATIVE'``, as is a plain
    ``ndarray`` (the generic default).

    Parameters
    ----------
    values
        The array written to the file (an ``Array2D``, ``Mask2D`` or ``ndarray``).
    file_path
        The full path of the file that is output, including the file name and ``.fits`` extension.
    overwrite
        If ``True`` an existing file is replaced; if ``False`` an error is raised.
    header_dict
        A dictionary of values that are written to the header (``PYROWS`` is reserved and dropped).
    ext_name
        The name of the extension in the fits file.
    rows_native
        Override the row order read from ``values``.
    """
    from autonerves import fitsable

    if rows_native is None:
        rows_native = rows_native_from(values)

    # FITS has no boolean image type, so a mask is written as floats (1.0 masked, 0.0 unmasked), the layout
    # ``Mask2D.from_fits`` reads.
    if getattr(values, "dtype", None) == bool:
        values = np.asarray(values).astype("float")

    fitsable.output_to_fits(
        values=values,
        file_path=file_path,
        overwrite=overwrite,
        header_dict=header_dict,
        ext_name=ext_name,
        rows_native=rows_native,
    )


ORIENTATION_NATIVE = "native"
ORIENTATION_NORTH_UP = "north_up"
ORIENTATION_WCS = "wcs"

ORIENTATIONS = (ORIENTATION_NATIVE, ORIENTATION_NORTH_UP, ORIENTATION_WCS)

# The config line, as valid YAML that can be pasted into a workspace's ``config/general.yaml``, that restores the
# layout of earlier versions for every load.
CONFIG_NATIVE_SNIPPET = "fits: {default_orientation: native}"

# Appended to the refusals a default (``"wcs"``) load can raise, naming the config line that restores the layout of
# earlier versions for every load.
CONFIG_NATIVE_HINT = (
    f" To keep the rows as stored for every load, add the line `{CONFIG_NATIVE_SNIPPET}` to your "
    "workspace's config/general.yaml."
)

SKY_FRAME_UNKNOWN = "unknown"
SKY_FRAME_NORTH_UP = "north_up"

SKY_FRAMES = (SKY_FRAME_UNKNOWN, SKY_FRAME_NORTH_UP)

# The per-HDU card recording a known sky frame in the files a fit writes (``dataset.fits``, the adapt images), so the
# PyAutoGalaxy aggregator can restore the frame of the dataset it rebuilds (``Header.from_row_card``). Written only for
# a known frame, always beside ``PYROWS = 'NATIVE'``; a file without it reads as frame ``"unknown"``. General loads
# (``Array2D.from_fits`` and friends) do not read it: the frame of a general load comes from its ``orientation``.
SKY_FRAME_HEADER_KEY = "PYFRAME"
SKY_FRAME_HEADER_VALUES = {SKY_FRAME_NORTH_UP: "NORTH_UP"}


def sky_frame_from(obj) -> str:
    """
    The sky frame of ``obj``: ``"north_up"`` (+y north, +x west) when it was resolved on load, otherwise
    ``"unknown"``.

    - A ``Mask2D`` answers from its own ``sky_frame``.
    - An array whose header records rows that were never resolved (``Header.rows_native`` is ``False``: a
      ``"native"`` load of another tool's file) is ``"unknown"``, whatever its mask says.
    - An array whose header records a known frame answers with it (an array resolved on load, or rebuilt from one
      with ``Header.row_provenance_only``).
    - An array whose header records a source file (``Header.header_hdu_obj`` is set: a load, or a rebuild of one)
      but no frame is ``"unknown"``, whatever its mask says: a mask cannot resolve the orientation of data loaded
      without one (``check_mask_frame_for``).
    - Otherwise the frame of the array's mask (an array computed by the library on a dataset's mask, e.g. a model
      image or an adapt image).
    - Anything else (``None``, a plain ``ndarray``) is ``"unknown"``.
    """
    if obj is None:
        return SKY_FRAME_UNKNOWN

    from autoarray.mask.mask_2d import Mask2D

    if isinstance(obj, Mask2D):
        return obj.sky_frame

    header = getattr(obj, "header", None)

    if header is not None:
        if getattr(header, "rows_native", True) is False:
            return SKY_FRAME_UNKNOWN

        sky_frame = getattr(header, "sky_frame", SKY_FRAME_UNKNOWN)

        if sky_frame != SKY_FRAME_UNKNOWN:
            return sky_frame

        if getattr(header, "header_hdu_obj", None) is not None:
            return SKY_FRAME_UNKNOWN

    mask = getattr(obj, "mask", None)

    if isinstance(mask, Mask2D):
        return mask.sky_frame

    return SKY_FRAME_UNKNOWN


def check_mask_frame_for(array, mask) -> None:
    """
    Raise an ``OrientationException`` when ``mask`` is in a known sky frame that ``array``'s own provenance does not
    establish: ``array`` was loaded from (or rebuilt from) a file, and its header records another frame or none
    (e.g. a ``"native"`` load, even of a file carrying ``PYROWS = 'NATIVE'``). Applying the mask would otherwise
    label pixels north-up whose orientation was never resolved, the case ``Imaging.apply_mask`` refuses.

    An array without a source header (computed by the library) may take the mask's frame, and a mask of unknown
    frame applies to any array, as before.
    """
    mask_frame = getattr(mask, "sky_frame", SKY_FRAME_UNKNOWN)

    if mask_frame == SKY_FRAME_UNKNOWN:
        return

    header = getattr(array, "header", None)
    header_frame = getattr(header, "sky_frame", SKY_FRAME_UNKNOWN)
    loaded = getattr(header, "header_hdu_obj", None) is not None

    if header_frame == mask_frame or (header_frame == SKY_FRAME_UNKNOWN and not loaded):
        return

    raise exc.OrientationException(
        f"The mask is in sky frame {mask_frame!r} but the array it is applied to is in frame "
        f"{sky_frame_from(array)!r} (its orientation was never resolved on load). Load the array with the same "
        f"orientation as the mask (e.g. orientation='north_up')."
    )


def sky_frame_header_value_from(sky_frame: str) -> Optional[str]:
    """
    The ``PYFRAME`` card value of ``sky_frame``, or ``None`` for ``"unknown"`` (no card is written).
    """
    if sky_frame == SKY_FRAME_UNKNOWN:
        return None
    if sky_frame not in SKY_FRAME_HEADER_VALUES:
        raise exc.OrientationException(
            f"sky_frame={sky_frame!r} is not recognised; use one of {SKY_FRAMES}."
        )
    return SKY_FRAME_HEADER_VALUES[sky_frame]


def sky_frame_of_header(header) -> str:
    """
    The sky frame a FITS HDU header records in its ``PYFRAME`` card: ``"unknown"`` without the card.

    Raises
    ------
    OrientationException
        If the card's value is not one this library writes, or the HDU records a frame without
        ``PYROWS = 'NATIVE'`` (a frame is only meaningful for rows already in memory order).
    """
    if header is None or SKY_FRAME_HEADER_KEY not in header:
        return SKY_FRAME_UNKNOWN

    # A card that is present but undefined (``PYFRAME =`` with no value, read as ``None``) or empty is invalid, not
    # absent: it is refused below like any other value this library never writes.
    value = header.get(SKY_FRAME_HEADER_KEY)

    value = "" if value is None else str(value).strip().upper()

    frames = {card: frame for frame, card in SKY_FRAME_HEADER_VALUES.items()}

    if value not in frames:
        raise exc.OrientationException(
            f"This HDU records {SKY_FRAME_HEADER_KEY} = {value!r}, which is not a sky frame this library writes "
            f"({sorted(frames)}). It cannot be loaded with its frame restored."
        )

    if not rows_are_native_from(header):
        raise exc.OrientationException(
            f"This HDU records {SKY_FRAME_HEADER_KEY} = {value!r} but not {NATIVE_ROWS_HEADER_KEY} = "
            f"'{NATIVE_ROWS_HEADER_VALUE}': a sky frame is only recorded for rows in memory order, so the file was "
            f"edited or written by another tool and its frame cannot be trusted."
        )

    return frames[value]


def stamp_sky_frames(hdu_list, sky_frame_list):
    """
    Write the ``PYFRAME`` card on every HDU of ``hdu_list`` whose entry in ``sky_frame_list`` is a known frame (one
    entry per HDU, ``"unknown"`` writing nothing), after the HDUs are built. Per HDU, not in the primary header,
    because the aggregator copies extension headers into new files under an empty primary.

    A frame is only stamped on an HDU that carries ``PYROWS = 'NATIVE'``: an HDU without it holds rows whose order
    was never resolved, which cannot be in a known frame.
    """
    for hdu, sky_frame in zip(hdu_list, sky_frame_list):
        value = sky_frame_header_value_from(sky_frame)

        if value is None:
            continue

        if not rows_are_native_from(hdu.header):
            raise exc.OrientationException(
                f"Cannot record sky frame {sky_frame!r} on an HDU without {NATIVE_ROWS_HEADER_KEY} = "
                f"'{NATIVE_ROWS_HEADER_VALUE}': its rows were never resolved."
            )

        hdu.header[SKY_FRAME_HEADER_KEY] = value

    return hdu_list


# Relative tolerance on the off-axis motion of a one-pixel step: a column step may move north by at most tol times its
# east-west motion, and a row step east by at most tol times its north-south motion.
WCS_ROTATION_TOLERANCE = 1.0e-6


def celestial_wcs_from(header):
    """
    Returns the 2D celestial astropy ``WCS`` of a FITS header, or ``None`` if the header has no WCS at all (no
    ``CTYPE1``/``CTYPE2``, ``CDi_j``, ``PCi_j``, ``CDELTi`` or ``CROTA2`` cards).

    Raises
    ------
    OrientationException
        If the header has WCS cards but they do not describe a 2D equatorial WCS with RA on axis 1 and Dec on
        axis 2 (for example ``LINEAR`` axes, Galactic coordinates, swapped ``DEC``/``RA`` axes, a WCS astropy
        cannot parse, or a file with more than two axes).
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    if header is None:
        return None

    if not isinstance(header, fits.Header):
        header = fits.Header(list(dict(header).items()))

    wcs_keys = ("CTYPE1", "CTYPE2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2", "PC1_1", "PC1_2",
                "PC2_1", "PC2_2", "CROTA2")

    if not any(key in header for key in wcs_keys):
        return None

    ctype1 = str(header.get("CTYPE1", "")).strip().upper()
    ctype2 = str(header.get("CTYPE2", "")).strip().upper()

    if not (ctype1.startswith("RA--") and ctype2.startswith("DEC-")):
        raise exc.OrientationException(
            f"orientation='wcs' needs a celestial WCS with RA on FITS axis 1 and Dec on axis 2 "
            f"(CTYPE1='RA---...', CTYPE2='DEC--...'), but this file has CTYPE1={ctype1!r}, CTYPE2={ctype2!r}. "
            f"Load it with orientation='north_up' if you know the image is a standard FITS with north up, or "
            f"orientation='native' to keep the rows as stored."
            + CONFIG_NATIVE_HINT
        )

    naxis = header.get("NAXIS", header.get("WCSAXES", 2))

    if naxis is not None and int(naxis) != 2:
        raise exc.OrientationException(
            f"orientation='wcs' reads a 2D image WCS, but this HDU has NAXIS = {naxis}."
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs = WCS(header, naxis=2)
            lng, lat = wcs.wcs.lng, wcs.wcs.lat
    except Exception as e:
        raise exc.OrientationException(
            f"orientation='wcs' could not read the file's WCS ({e}). Load it with orientation='north_up' or "
            f"orientation='native' instead."
            + CONFIG_NATIVE_HINT
        ) from e

    if (lng, lat) != (0, 1):
        raise exc.OrientationException(
            f"orientation='wcs' needs RA on FITS axis 1 and Dec on axis 2, but astropy places longitude on axis "
            f"{lng + 1} and latitude on axis {lat + 1}."
        )

    return wcs


def celestial_matrix_from(header) -> Optional[np.ndarray]:
    """
    Returns the 2x2 pixel-to-world matrix (degrees per pixel) of the celestial WCS of a 2D FITS header, as
    ``[[dRA/dx, dRA/dy], [dDec/dx, dDec/dy]]`` with x the FITS column axis (axis 1) and y the FITS row axis
    (axis 2), or ``None`` if the header has no WCS at all (no ``CTYPE1``/``CTYPE2``, ``CDi_j``, ``PCi_j``,
    ``CDELTi`` or ``CROTA2`` cards).

    The matrix is the local sky direction of a one-pixel step along each pixel axis at the reference pixel
    (``CRPIXi``), measured through astropy's full celestial transform with central differences: ``dRA`` is the RA
    change times cos(Dec), i.e. the eastward offset, and ``dDec`` the northward offset. So every way a WCS can
    encode a rotation (``CDi_j``, ``PCi_j`` times ``CDELTi``, ``CROTA2``, ``LONPOLE``/``LATPOLE``) is honoured,
    with astropy's defaults for absent cards. Distortion (``SIP``/``PV``) terms are not applied.

    Parameters
    ----------
    header
        The FITS header of the HDU (an ``astropy.io.fits.Header`` or a mapping of card names to values).

    Raises
    ------
    OrientationException
        If the header has WCS cards but they do not describe a 2D equatorial WCS with RA on axis 1 and Dec on
        axis 2 (for example ``LINEAR`` axes, Galactic coordinates, swapped ``DEC``/``RA`` axes, a WCS astropy
        cannot parse, or a file with more than two axes).
    """
    wcs = celestial_wcs_from(header)

    if wcs is None:
        return None

    return _local_sky_steps_from(wcs=wcs)


def _local_sky_steps_from(wcs, pixel: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """
    The ``[[dRA cos(Dec)/dx, dRA cos(Dec)/dy], [dDec/dx, dDec/dy]]`` matrix (degrees per pixel) of a 2D celestial
    astropy ``WCS`` at the 0-based pixel ``(x, y)`` (default: its reference pixel), by central differences of half a
    pixel either side (which cancels the projection's second-order curvature, so large pixels are not mistaken for
    a rotation). The core WCS is used; distortion terms are not applied.
    """
    if pixel is None:
        x0, y0 = np.asarray(wcs.wcs.crpix, dtype=float) - 1.0  # 0-based reference pixel
    else:
        x0, y0 = float(pixel[0]), float(pixel[1])

    pixels = np.array(
        [[x0 - 0.5, y0], [x0 + 0.5, y0], [x0, y0 - 0.5], [x0, y0 + 0.5]], dtype=float
    )
    world = np.asarray(wcs.wcs_pix2world(pixels, 0), dtype=float)

    ra, dec = world[:, 0], world[:, 1]
    cos_dec = np.cos(np.deg2rad(np.mean(dec)))

    def east(ra_a, ra_b):
        return (((ra_b - ra_a) + 180.0) % 360.0 - 180.0) * cos_dec

    return np.array(
        [
            [east(ra[0], ra[1]), east(ra[2], ra[3])],
            [dec[1] - dec[0], dec[3] - dec[2]],
        ],
        dtype=float,
    )


def rows_flipped_from_cd_matrix(cd: np.ndarray) -> bool:
    """
    Returns whether the rows of a file with celestial pixel-to-world matrix ``cd`` must be flipped so that memory
    row 0 is north.

    Parameters
    ----------
    cd
        The 2x2 matrix ``[[east/dx, east/dy], [north/dx, north/dy]]`` (degrees per pixel, as from
        ``celestial_matrix_from``; for a plain unrotated CD-matrix header this is ``[[CD1_1, 0], [0, CD2_2]]``).

    Raises
    ------
    OrientationException
        If the WCS is degenerate or rotated (a step along the columns or rows is not purely east-west or
        north-south), or its columns run east-positive (+x would be east).
    """
    cd = np.asarray(cd, dtype=float)

    scale = np.max(np.abs(cd))

    if scale == 0.0 or not np.all(np.isfinite(cd)):
        raise exc.OrientationException(
            f"The WCS pixel-to-sky matrix {cd.tolist()} is degenerate, so the row order cannot be resolved from "
            f"it. Load with orientation='north_up' if you know the image is north up, or orientation='native' to "
            f"keep the rows as stored."
            + CONFIG_NATIVE_HINT
        )

    # Each step is judged on its own scale, so unequal pixel scales on the two axes cannot hide a rotation.
    if (
        cd[0, 0] == 0.0
        or cd[1, 1] == 0.0
        or abs(cd[1, 0]) > WCS_ROTATION_TOLERANCE * abs(cd[0, 0])
        or abs(cd[0, 1]) > WCS_ROTATION_TOLERANCE * abs(cd[1, 1])
    ):
        raise exc.OrientationException(
            f"The WCS is rotated: a one-pixel step along the columns and rows moves "
            f"(east, north) = {cd[:, 0].tolist()} and {cd[:, 1].tolist()} degrees, not purely east-west and "
            f"north-south. It cannot be loaded north-up by flipping rows. Resample the image onto a north-up, "
            f"east-left grid first (e.g. with reproject), or load it with orientation='native' and account for the "
            f"rotation yourself."
            + CONFIG_NATIVE_HINT
        )

    if cd[0, 0] > 0.0:
        raise exc.OrientationException(
            f"The WCS has east-positive columns (a step along +x moves {cd[0, 0]} degrees east), so +x would be "
            f"east, not west. Flip the columns of the image (and its WCS) before loading, or load it with "
            f"orientation='native'."
            + CONFIG_NATIVE_HINT
        )

    return bool(cd[1, 1] > 0.0)


def _require_native_rows_writer(orientation: str):
    """
    Refuse an orientation-resolving load when the installed autonerves cannot write the ``PYROWS`` card.

    The card is what stops a file PyAutoArray saves from a north-up load being flipped a second time when it is
    reloaded with ``"north_up"`` or ``"wcs"``. An autonerves that predates it writes files without it, so the round
    trip would silently mirror them. A ``"native"`` load needs no card and is never refused.
    """
    try:
        from autonerves.fitsable import stamp_native_rows  # noqa: F401
    except ImportError as e:
        raise exc.OrientationException(
            f"orientation='{orientation}' needs an autonerves release that writes the {NATIVE_ROWS_HEADER_KEY} "
            f"card (so files saved after a flipped load are never flipped again on reload), but the installed "
            f"autonerves does not. Upgrade autonerves, or load with orientation='native'."
        ) from e


# The config entry (``general.yaml``) that sets the orientation of a load given no ``orientation`` argument.
DEFAULT_ORIENTATION_CONFIG_SECTION = "fits"
DEFAULT_ORIENTATION_CONFIG_KEY = "default_orientation"
DEFAULT_ORIENTATIONS = (ORIENTATION_WCS, ORIENTATION_NATIVE)

# The escape hatches every refusal of the north-up default names.
NATIVE_ESCAPE_HATCH_MESSAGE = (
    "Load it with orientation=\"native\" to keep the rows as stored (the layout of earlier versions), or make that "
    f"the default for every load by adding the line `{CONFIG_NATIVE_SNIPPET}` to your workspace's "
    "config/general.yaml. If this is a dataset simulated by an older version: delete its folder to re-simulate "
    "(newly written files carry the card that loads them as stored)."
)


def default_orientation_from() -> str:
    """
    The orientation of a load given no ``orientation`` argument: the config value ``fits: default_orientation`` in
    ``general.yaml``, read at call time, ``"wcs"`` when absent.

    Raises
    ------
    OrientationException
        If the configured value is not ``"wcs"`` or ``"native"``. ``"north_up"`` is refused as a default: it flips
        every file without looking at it, so a mistake would mirror data silently.
    """
    from autonerves import conf

    try:
        value = conf.instance["general"][DEFAULT_ORIENTATION_CONFIG_SECTION][
            DEFAULT_ORIENTATION_CONFIG_KEY
        ]
    except KeyError:
        return ORIENTATION_WCS

    if value is None:
        return ORIENTATION_WCS

    value = str(value).strip().lower()

    if value not in DEFAULT_ORIENTATIONS:
        raise exc.OrientationException(
            f"The config value `{DEFAULT_ORIENTATION_CONFIG_SECTION}: {{{DEFAULT_ORIENTATION_CONFIG_KEY}: {value}}}` "
            f"(general.yaml) is not allowed; use one of {DEFAULT_ORIENTATIONS}. 'north_up' cannot be the default, "
            f"because it flips every file without checking it: pass orientation='north_up' on the loads that need "
            f"it."
        )

    return value


def resolve_orientation(orientation: Optional[str] = None) -> str:
    """
    The orientation a load uses: ``orientation`` itself when given, otherwise the configured default
    (``default_orientation_from``: ``"wcs"`` unless the config sets ``"native"``).
    """
    if orientation is None:
        return default_orientation_from()

    return orientation


def _data_header_from(data):
    """
    The ``Header`` of the ``data=`` a companion follows (an ``Array2D`` loaded from a .fits file).
    """
    header = getattr(data, "header", None)

    if header is None:
        raise exc.OrientationException(
            "data= must be the Array2D the companion belongs to (e.g. the loaded data, or dataset.data), so the "
            "companion can follow its row order; the object passed has no header."
        )

    return header


def rows_flipped_and_sky_frame_from(
    orientation: Optional[str] = None,
    header=None,
    data=None,
) -> Tuple[bool, str]:
    """
    Resolve how the rows of a 2D .fits array map to memory rows, given the requested ``orientation`` and the
    header of the HDU being loaded.

    See the module docstring for the meaning of each ``orientation``.

    Parameters
    ----------
    orientation
        ``None`` (default: the configured default, ``"wcs"`` unless the config sets ``"native"``), ``"wcs"`` (the
        file decides), ``"native"`` (rows as stored) or ``"north_up"`` (the file is a standard-order FITS with
        north up).
    header
        The FITS header of the HDU being loaded. It is checked for the PyAutoArray native-row card and, for
        ``"wcs"``, read for the WCS.
    data
        For a companion file (mask, PSF, noise-map): the ``Array2D`` it belongs to. Under ``"wcs"`` a companion
        with neither the card nor a WCS follows the data's row order and sky frame; a companion with its own WCS
        is refused when the data carries the card (their row orders cannot be related). Ignored for the other
        orientations.

    Returns
    -------
    ``(rows_flipped, sky_frame)``: whether the rows are reversed on load, and the sky frame of the loaded array
    (``"north_up"`` meaning +y north and +x west, or ``"unknown"``).

    Raises
    ------
    OrientationException
        For an unknown ``orientation``, for ``"north_up"`` on a file PyAutoArray wrote, for ``"wcs"`` on a file
        with neither the card, a WCS nor ``data=``, and for ``"wcs"`` on a file whose WCS is rotated or
        east-positive.
    """
    orientation = resolve_orientation(orientation)

    if orientation not in ORIENTATIONS:
        raise exc.OrientationException(
            f"orientation='{orientation}' is not recognised; use one of {ORIENTATIONS}."
        )

    if orientation == ORIENTATION_NATIVE:
        return False, SKY_FRAME_UNKNOWN

    _require_native_rows_writer(orientation=orientation)

    if orientation == ORIENTATION_NORTH_UP:
        if rows_are_native_from(header):
            raise exc.OrientationException(
                f"orientation='{orientation}' was requested, but this file carries "
                f"{NATIVE_ROWS_HEADER_KEY} = 'NATIVE': it was written by PyAutoArray with row 0 at the +y edge, "
                f"so flipping it would mirror it. Load it with orientation='wcs' (the default) or 'native', which "
                f"both load it as stored."
            )
        return True, SKY_FRAME_NORTH_UP

    # "wcs": a file PyAutoArray wrote is already in memory order, whatever WCS it carries.
    if rows_are_native_from(header):
        return False, SKY_FRAME_UNKNOWN

    wcs = celestial_wcs_from(header)

    if wcs is None:
        if data is not None:
            data_header = _data_header_from(data)
            return bool(data_header.rows_flipped), data_header.sky_frame

        raise exc.OrientationException(
            "This file has neither a WCS (no CTYPEi, CDi_j, PCi_j or CDELTi cards) nor the "
            f"{NATIVE_ROWS_HEADER_KEY} = 'NATIVE' card PyAutoArray writes, so its row order cannot be resolved to "
            "north-up (+y north, +x west), the default orientation of every load. "
            + NATIVE_ESCAPE_HATCH_MESSAGE
            + " A mask, PSF or noise-map with no WCS can instead follow its data: pass data=<the loaded data>. If "
            "you know the image is a standard FITS with north up, load it with orientation='north_up'."
        )

    if data is not None and rows_are_native_from(
        getattr(_data_header_from(data), "header_hdu_obj", None)
    ):
        raise exc.OrientationException(
            "This companion file carries its own WCS but not the "
            f"{NATIVE_ROWS_HEADER_KEY} = 'NATIVE' card, while the data it belongs to was written by PyAutoArray "
            "(it carries the card and loads as stored), so their row orders cannot be related. "
            + NATIVE_ESCAPE_HATCH_MESSAGE
        )

    if data is not None and getattr(_data_header_from(data), "rows_native", True) is False:
        raise exc.OrientationException(
            "This companion file carries its own WCS, but the orientation of the data it belongs to was never "
            "resolved (it was loaded with orientation='native' from a file without the "
            f"{NATIVE_ROWS_HEADER_KEY} = 'NATIVE' card, so its sky frame is unknown). Resolving the companion from "
            "its WCS could flip it while the data stays as stored, mirroring one against the other. Load both with "
            "orientation='native' (rows as stored), or both with the default so each is resolved."
        )

    cd = _local_sky_steps_from(wcs=wcs)

    rows_flipped = rows_flipped_from_cd_matrix(cd=cd)

    _check_footprint_orientation(wcs=wcs, header=header, cd=cd)

    return rows_flipped, SKY_FRAME_NORTH_UP


def resolved_by_own_wcs(orientation: Optional[str], header) -> bool:
    """
    Whether a load with ``orientation`` resolves the file from its own WCS: ``"wcs"`` (given or the default), no
    ``PYROWS = 'NATIVE'`` card, and a WCS present. A companion resolved this way must also be registered with its
    data (``check_companion_follows_data``).
    """
    return (
        resolve_orientation(orientation) == ORIENTATION_WCS
        and not rows_are_native_from(header)
        and celestial_wcs_from(header) is not None
    )


def resized_memory_offset_from(
    shape_native: Tuple[int, int], new_shape: Tuple[int, int]
) -> Tuple[int, int]:
    """
    The memory (row, column) of the old array at which memory pixel (0, 0) of an array resized about its centre
    from ``shape_native`` to ``new_shape`` sits (negative when padded): the window of
    ``array_2d_util.resized_array_2d_from`` with its default origin.
    """
    return (
        shape_native[0] // 2 - new_shape[0] // 2,
        shape_native[1] // 2 - new_shape[1] // 2,
    )


def disk_pixel_origin_shifted_from(
    disk_pixel_origin: Tuple[int, int], rows_flipped: bool, memory_offset: Tuple[int, int]
) -> Tuple[int, int]:
    """
    The disk (row, column) of memory pixel (0, 0) of an array cut (or padded) from one whose memory pixel (0, 0)
    is at ``disk_pixel_origin``, starting at its memory pixel ``memory_offset``. A memory row step is a disk row
    step down when the rows were flipped on load.
    """
    step = -1 if rows_flipped else 1
    return (
        int(disk_pixel_origin[0]) + step * int(memory_offset[0]),
        int(disk_pixel_origin[1]) + int(memory_offset[1]),
    )


def disk_pixel_origin_from(
    header_hdu_obj,
    rows_flipped: bool,
    shape_native: Tuple[int, int],
    disk_pixel_origin: Optional[Tuple[int, int]] = None,
    stale: bool = False,
    name: str = "data",
) -> Tuple[int, int]:
    """
    The (row, column) on disk of memory pixel (0, 0) of an array of shape ``shape_native`` loaded from a file
    whose header is ``header_hdu_obj``.

    ``disk_pixel_origin`` is returned when recorded (the array was cropped or padded after loading). Otherwise the
    array must still have the shape of the image its header describes (``NAXIS2``, ``NAXIS1``): memory pixel
    (0, 0) is then disk pixel (0, 0), or the last disk row when the rows were flipped on load.

    Raises
    ------
    OrientationException
        If the geometry is stale: the array's shape differs from its source image and where it was cut from was
        not recorded, so its source WCS no longer describes its pixels.
    """
    if disk_pixel_origin is not None:
        return int(disk_pixel_origin[0]), int(disk_pixel_origin[1])

    naxis = None
    if header_hdu_obj is not None and not stale:
        ny_disk, nx_disk = header_hdu_obj.get("NAXIS2"), header_hdu_obj.get("NAXIS1")
        if ny_disk is not None and nx_disk is not None:
            naxis = (int(ny_disk), int(nx_disk))

    if stale or (naxis is not None and naxis != tuple(shape_native)):
        raise exc.OrientationException(
            f"The {name} has shape {tuple(shape_native)}, but it was cut or padded from its source image "
            f"({'shape ' + str(naxis) if naxis is not None else 'another shape'}) in a way that was not recorded, "
            f"so its source WCS no longer describes its pixels and a companion cannot be checked against them. "
            f"Check the companion against the {name} as loaded, or resized with resized_from, which records where "
            f"it was cut."
        )

    return (int(shape_native[0]) - 1 if rows_flipped else 0), 0


def disk_pixel_origin_of(header, shape_native: Tuple[int, int], name: str = "data") -> Tuple[int, int]:
    """
    The (row, column) on disk of memory pixel (0, 0) of an array of shape ``shape_native`` whose ``Header`` is
    ``header`` (see ``disk_pixel_origin_from``), following any crop or pad recorded since it was loaded.
    """
    return disk_pixel_origin_from(
        header_hdu_obj=getattr(header, "header_hdu_obj", None),
        rows_flipped=bool(getattr(header, "rows_flipped", False)),
        shape_native=shape_native,
        disk_pixel_origin=getattr(header, "disk_pixel_origin", None),
        stale=bool(getattr(header, "stale_geometry", False)),
        name=name,
    )


def check_companion_follows_data(
    data,
    companion_header,
    companion_rows_flipped: bool,
    companion_shape_native: Tuple[int, int],
    name: str,
    companion_disk_pixel_origin: Optional[Tuple[int, int]] = None,
):
    """
    For a companion loaded with ``data=`` and resolved from its own WCS: check it is registered with the data,
    pixel by pixel (``check_companion_registered``), against the data's source header.

    Both arrays are compared as they are now. When the data was resized after loading (``resized_from``) its
    recorded crop or pad offsets place its pixels on its source grid; ``companion_disk_pixel_origin`` does the same
    for a companion resized on load (e.g. ``Mask2D.from_fits(resized_mask_shape=...)``).
    """
    data_header = _data_header_from(data)

    check_companion_registered(
        data_header=data_header.header_hdu_obj,
        data_rows_flipped=bool(data_header.rows_flipped),
        data_shape_native=data.shape_native,
        companion_header=companion_header,
        companion_rows_flipped=companion_rows_flipped,
        companion_shape_native=companion_shape_native,
        name=name,
        data_disk_pixel_origin=disk_pixel_origin_of(
            header=data_header, shape_native=data.shape_native, name="data"
        ),
        companion_disk_pixel_origin=companion_disk_pixel_origin,
    )


def _check_footprint_orientation(wcs, header, cd: np.ndarray):
    """
    Check that the image's sky directions at its centre and four corners agree with those at the reference pixel.

    ``rows_flipped_from_cd_matrix`` judges the WCS at ``CRPIX``, which may lie outside the image. Far from it the
    local directions can differ, and across a celestial pole they reverse, so a row flip chosen at ``CRPIX`` would
    leave the image itself south-up. At each point a column step must still move mainly west and a row step mainly
    in the same north/south sense as at ``CRPIX``. (Only the sense and the dominant direction are checked here,
    not the strict rotation tolerance: meridians converge away from ``CRPIX``, which is not a rotation of the
    grid.)
    """
    nx = header.get("NAXIS1")
    ny = header.get("NAXIS2")

    if nx is None or ny is None:
        return

    nx, ny = int(nx), int(ny)

    points = [
        ((nx - 1) / 2.0, (ny - 1) / 2.0),
        (0.0, 0.0),
        (nx - 1.0, 0.0),
        (0.0, ny - 1.0),
        (nx - 1.0, ny - 1.0),
    ]

    for x, y in points:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = _local_sky_steps_from(wcs=wcs, pixel=(x, y))

        consistent = (
            np.all(np.isfinite(m))
            and np.sign(m[0, 0]) == np.sign(cd[0, 0])
            and abs(m[0, 0]) > abs(m[1, 0])
            and np.sign(m[1, 1]) == np.sign(cd[1, 1])
            and abs(m[1, 1]) > abs(m[0, 1])
        )

        if not consistent:
            raise exc.OrientationException(
                f"The WCS's sky directions change across the image: at pixel (x, y) = ({x:g}, {y:g}) a column and "
                f"row step move (east, north) = {m[:, 0].tolist()} and {m[:, 1].tolist()} degrees, unlike at the "
                f"reference pixel (e.g. the image spans a celestial pole, or the projection is undefined there). "
                f"It cannot be loaded north-up by flipping rows. Load it with orientation='native'."
                + CONFIG_NATIVE_HINT
            )


def check_companion_registered(
    data_header,
    data_rows_flipped: bool,
    data_shape_native: Tuple[int, int],
    companion_header,
    companion_rows_flipped: bool,
    companion_shape_native: Tuple[int, int],
    name: str = "noise-map",
    data_disk_pixel_origin: Optional[Tuple[int, int]] = None,
    companion_disk_pixel_origin: Optional[Tuple[int, int]] = None,
):
    """
    Check that a companion image (e.g. a noise-map) resolved from its own WCS puts every pixel on the same sky
    position as the data it is paired with, once both are loaded.

    Resolving each file's own WCS only fixes the direction of its rows. Two files can both be north-up yet be
    offset by whole pixels (a different cut-out, or a shifted ``CRPIXi``), in different celestial frames, or with
    different distortion; pairing them pixel by pixel would then silently pair different sky positions, which no
    row flip can correct.

    A 9x9 grid of pixels spanning the image (corners, edge midpoints, interior) is taken through the companion's
    full WCS (astropy ``pixel_to_world``: distortion applied, celestial frame recorded) and back into the data's
    pixel grid (``world_to_pixel``: converted to the data's frame, distortion applied). Each must land within a
    thousandth of a data pixel, on each axis, of the data's own pixel.

    The guarantee holds at the sampled pixels only. Whole-pixel offsets, frame differences and smooth distortion
    differences show up at the samples, but a distortion difference smaller than about a thousandth of a pixel at
    every sample can still exceed that tolerance between them.

    Each array is placed on its own file's pixel grid from its disk origin (``*_disk_pixel_origin``: the disk
    (row, column) of its memory pixel (0, 0), recorded when it was cropped or padded after loading). Without one,
    the array must have the shape its header describes, or the check refuses it as stale.

    Raises
    ------
    OrientationException
        If the shapes differ, a position is undefined, or any pixel lands elsewhere in the data's grid.
    """
    if tuple(companion_shape_native) != tuple(data_shape_native):
        raise exc.OrientationException(
            f"The {name} has shape {tuple(companion_shape_native)}, but the data has shape "
            f"{tuple(data_shape_native)}, so they cannot be paired pixel by pixel."
        )

    ny, nx = data_shape_native
    # A 9x9 grid of samples spanning the image: corners, edge midpoints and interior.
    sample_rows, sample_cols = np.meshgrid(
        np.linspace(0.0, ny - 1.0, 9), np.linspace(0.0, nx - 1.0, 9), indexing="ij"
    )
    memory_rows = sample_rows.ravel()
    memory_cols = sample_cols.ravel()

    data_origin = disk_pixel_origin_from(
        header_hdu_obj=data_header,
        rows_flipped=data_rows_flipped,
        shape_native=data_shape_native,
        disk_pixel_origin=data_disk_pixel_origin,
        name="data",
    )
    companion_origin = disk_pixel_origin_from(
        header_hdu_obj=companion_header,
        rows_flipped=companion_rows_flipped,
        shape_native=companion_shape_native,
        disk_pixel_origin=companion_disk_pixel_origin,
        name=name,
    )

    def disk_pixels(origin, rows_flipped):
        step = -1.0 if rows_flipped else 1.0
        return origin[1] + memory_cols, origin[0] + step * memory_rows

    data_wcs = celestial_wcs_from(data_header)
    companion_wcs = celestial_wcs_from(companion_header)

    if data_wcs is None:
        raise exc.OrientationException(
            f"The {name} carries its own WCS but the data no longer carries the WCS of its source file (it was "
            f"rebuilt, e.g. by the small-datasets cap), so the two cannot be checked to be registered. Load the "
            f"{name} against the data as loaded, or load both with orientation='native' or 'north_up'."
        )

    companion_x, companion_y = disk_pixels(companion_origin, companion_rows_flipped)
    data_x, data_y = disk_pixels(data_origin, data_rows_flipped)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sky = companion_wcs.pixel_to_world(companion_x, companion_y)
            x, y = data_wcs.world_to_pixel(sky)
    except Exception as e:
        raise exc.OrientationException(
            f"The {name}'s pixels could not be placed on the data's pixel grid through their WCSs ({e})."
        ) from e

    dx = np.asarray(x, dtype=float) - data_x
    dy = np.asarray(y, dtype=float) - data_y

    if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(dy))):
        raise exc.OrientationException(
            f"Some of the {name}'s sampled pixels have no defined sky position in its WCS or the data's, "
            f"so the two cannot be checked to be registered. Load them with orientation='north_up' or 'native' if "
            f"you know they are."
        )

    if np.max(np.abs(dx)) > 1.0e-3 or np.max(np.abs(dy)) > 1.0e-3:
        raise exc.OrientationException(
            f"The {name}'s own WCS puts its pixels up to {np.max(np.abs(dx)):.3g} columns and "
            f"{np.max(np.abs(dy)):.3g} rows away from the data's pixels on the sky, so pairing them pixel by pixel "
            f"would pair different sky positions. Cut both from the same grid, or load them with "
            f"orientation='north_up' or 'native' if you know they are registered."
        )


def array_2d_rows_flipped_from(array: np.ndarray) -> np.ndarray:
    """
    Returns a copy of a 2D (or higher-dimensional) array with the order of its first axis (its rows) reversed.
    """
    return np.ascontiguousarray(np.asarray(array)[::-1])


def disk_to_native_indexes_from(shape_native: Tuple[int, int]) -> np.ndarray:
    """
    Returns, for every pixel of a row-flipped 2D array in memory (row-major, flattened), the row-major flat index
    of the same pixel in the file on disk.

    Memory pixel ``(r, c)`` is disk pixel ``(ny - 1 - r, c)``. The mapping is its own inverse.

    Parameters
    ----------
    shape_native
        The ``(ny, nx)`` shape of the full 2D image.
    """
    ny, nx = shape_native
    return np.arange(ny * nx).reshape(ny, nx)[::-1].ravel()


def noise_covariance_matrix_rows_flipped_from(
    noise_covariance_matrix: np.ndarray, shape_native: Tuple[int, int]
) -> np.ndarray:
    """
    Permute a noise covariance matrix on both axes so it follows the data when the data's rows are flipped.

    The input matrix is indexed in the data file's pixel order: row-major over the full image as stored on disk,
    so entry ``[i, j]`` is the covariance of disk pixels ``i = row * nx + col`` and ``j``. The output is indexed
    row-major over the row-flipped image in memory. Because the mapping is its own inverse, calling this twice
    returns the original matrix.

    Parameters
    ----------
    noise_covariance_matrix
        The ``(ny * nx, ny * nx)`` covariance matrix in disk order.
    shape_native
        The ``(ny, nx)`` shape of the full 2D image.
    """
    noise_covariance_matrix = np.asarray(noise_covariance_matrix)

    total_pixels = shape_native[0] * shape_native[1]

    if noise_covariance_matrix.shape != (total_pixels, total_pixels):
        raise exc.OrientationException(
            f"The noise covariance matrix has shape {noise_covariance_matrix.shape}, but the image has shape "
            f"{tuple(shape_native)} ({total_pixels} pixels), so it cannot be permuted with the flipped rows. "
            f"The matrix must cover the full image, indexed row-major in the data file's pixel order."
        )

    indexes = disk_to_native_indexes_from(shape_native=shape_native)

    return noise_covariance_matrix[np.ix_(indexes, indexes)]
