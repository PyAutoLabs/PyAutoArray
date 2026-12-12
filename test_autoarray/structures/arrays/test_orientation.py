"""
Orientation-resolving FITS import (PyAutoArray#738).

In memory row 0 of a 2D array is its +y edge. A standard FITS image with north up stores row 0 at the south edge,
so loading it with `orientation="north_up"` or `"wcs"` must flip its rows to give +y north and +x west. The
known-answer test below builds such a file by hand from sky truth (via astropy's WCS) and asserts where the
source lands, rather than round-tripping the library.
"""

import numpy as np
import pytest
from astropy.io import fits

import autoarray as aa
from autoarray.dataset.plot.imaging_plots import fits_imaging
from autoarray.structures.arrays import orientation as orientation_util

PIXEL_SCALE = 0.1  # arcsec / pixel
SHAPE = (9, 11)  # (ny, nx), non-square so the axes cannot be confused

# Sky truth: a bright source 0.2" north and 0.3" east of the image centre.
BLOB_NORTH = 0.2
BLOB_EAST = 0.3


def _north_up_header(cd1_1=None, cd1_2=0.0, cd2_1=0.0, cd2_2=None):
    """A standard north-up, east-left TAN WCS centred on the image."""
    deg = PIXEL_SCALE / 3600.0
    ny, nx = SHAPE

    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRVAL1"] = 150.0
    header["CRVAL2"] = 2.0
    header["CRPIX1"] = (nx + 1) / 2.0
    header["CRPIX2"] = (ny + 1) / 2.0
    header["CD1_1"] = -deg if cd1_1 is None else cd1_1
    header["CD1_2"] = cd1_2
    header["CD2_1"] = cd2_1
    header["CD2_2"] = deg if cd2_2 is None else cd2_2
    return header


def _disk_pixel_of_sky_offset(header, north, east):
    """0-based (row, col) on disk of a sky offset (arcsec) from the image centre, via astropy."""
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    import astropy.units as u

    wcs = WCS(header)
    dec = header["CRVAL2"] + north / 3600.0
    ra = header["CRVAL1"] + east / 3600.0 / np.cos(np.deg2rad(dec))
    px, py = wcs.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
    return int(np.round(py)), int(np.round(px))


def _write(path, values, header):
    fits.PrimaryHDU(values, header=header).writeto(path, overwrite=True)


@pytest.fixture(name="north_up_files")
def make_north_up_files(tmp_path):
    """
    Data, noise map, PSF and mask of a north-up FITS dataset, all in standard disk order (row 0 = south).

    The data has a bright pixel at the blob, a fainter neighbour to its north, and a gradient so nothing is
    symmetric. The PSF has a wing one pixel north of its peak (and carries no WCS, as PSF files often don't).
    The mask unmasks a small box around the blob.
    """
    header = _north_up_header()

    row, col = _disk_pixel_of_sky_offset(header, BLOB_NORTH, BLOB_EAST)

    ny, nx = SHAPE
    data = 0.01 * np.arange(ny * nx, dtype=float).reshape(SHAPE)
    data[row, col] = 100.0
    data[row + 1, col] = 50.0  # one pixel further north on disk (CD2_2 > 0)
    noise_map = 1.0 + 0.1 * np.arange(ny * nx, dtype=float).reshape(SHAPE)

    psf = np.full((5, 5), 0.01)
    psf[2, 2] = 1.0
    psf[3, 2] = 0.5  # north of the peak on disk

    mask = np.ones(SHAPE)
    mask[row - 1 : row + 2, col - 1 : col + 1] = 0.0  # asymmetric box: the blob and the column to its east

    _write(tmp_path / "data.fits", data, header)
    _write(tmp_path / "noise_map.fits", noise_map, header)
    _write(tmp_path / "mask.fits", mask, header)
    _write(tmp_path / "psf.fits", psf, fits.Header())

    return tmp_path, data, noise_map, psf, mask


def _peak_coordinate(array):
    native = np.asarray(array.native.array)
    iy, ix = np.unravel_index(np.argmax(native), native.shape)
    grid = aa.Grid2D.uniform(shape_native=native.shape, pixel_scales=PIXEL_SCALE)
    return tuple(np.asarray(grid.native.array)[iy, ix]), (iy, ix)


@pytest.mark.parametrize("orientation", ["wcs", "north_up"])
def test__known_answer__north_up_file__source_lands_north_and_east(
    north_up_files, orientation
):
    path, _, _, _, _ = north_up_files

    array = aa.Array2D.from_fits(
        file_path=path / "data.fits",
        pixel_scales=PIXEL_SCALE,
        orientation=orientation,
    )

    (y, x), (iy, ix) = _peak_coordinate(array)

    # +y is north and +x is west, so east is -x.
    assert y == pytest.approx(BLOB_NORTH, abs=1.0e-9)
    assert x == pytest.approx(-BLOB_EAST, abs=1.0e-9)

    # The fainter neighbour that is further north on the sky sits at larger +y in memory.
    assert array.native[iy - 1, ix] == 50.0

    assert array.header.rows_flipped is True
    assert array.header.sky_frame == "north_up"


def test__known_answer__native__keeps_todays_mirrored_frame(north_up_files):
    path, _, _, _, _ = north_up_files

    array = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE)

    (y, x), _ = _peak_coordinate(array)

    assert y == pytest.approx(-BLOB_NORTH, abs=1.0e-9)
    assert x == pytest.approx(-BLOB_EAST, abs=1.0e-9)
    assert array.header.rows_flipped is False
    assert array.header.sky_frame == "unknown"


@pytest.mark.parametrize("orientation", ["wcs", "north_up"])
def test__known_answer__imaging_psf_and_mask_stay_registered(
    north_up_files, orientation
):
    path, data, noise_map, psf, _ = north_up_files

    dataset = aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=PIXEL_SCALE,
        orientation=orientation,
    )

    (y, x), (iy, ix) = _peak_coordinate(dataset.data)
    assert (y, x) == pytest.approx((BLOB_NORTH, -BLOB_EAST), abs=1.0e-9)

    # Noise map flipped identically to the data.
    assert np.asarray(dataset.noise_map.native.array) == pytest.approx(noise_map[::-1])

    # The PSF wing that is north of its peak on the sky is above it (+y) in memory.
    kernel = np.asarray(dataset.psf.kernel.native.array)
    assert np.argmax(kernel) == np.ravel_multi_index((2, 2), (5, 5))
    assert kernel[1, 2] > kernel[3, 2]

    assert dataset.noise_map.header.sky_frame == "north_up"
    assert dataset.psf.kernel.header.sky_frame == "north_up"

    mask = aa.Mask2D.from_fits(
        file_path=path / "mask.fits",
        pixel_scales=PIXEL_SCALE,
        orientation=orientation,
    )

    # The unmasked box covers the blob and the column to its east (-x), as on the sky.
    assert not mask[iy, ix]
    assert not mask[iy, ix - 1]
    assert mask[iy, ix + 1]

    masked = dataset.apply_mask(mask=mask)
    assert np.max(masked.data) == 100.0


def test__mask_from_fits__flip_is_applied_before_resizing(north_up_files):
    path, _, _, _, mask_disk = north_up_files

    mask = aa.Mask2D.from_fits(
        file_path=path / "mask.fits",
        pixel_scales=PIXEL_SCALE,
        orientation="north_up",
        resized_mask_shape=(13, 15),
    )

    expected = aa.Mask2D(
        mask=mask_disk[::-1].astype(bool), pixel_scales=PIXEL_SCALE
    ).resized_from(new_shape=(13, 15))

    assert (np.asarray(mask) == np.asarray(expected)).all()


def test__wcs__cd2_2_negative__no_flip_but_north_up(tmp_path):
    deg = PIXEL_SCALE / 3600.0
    values = np.arange(4.0).reshape(2, 2)
    _write(tmp_path / "a.fits", values, _north_up_header(cd2_2=-deg))

    array = aa.Array2D.from_fits(
        file_path=tmp_path / "a.fits", pixel_scales=PIXEL_SCALE, orientation="wcs"
    )

    assert (array.native == values).all()
    assert array.header.rows_flipped is False
    assert array.header.sky_frame == "north_up"


def test__wcs__pc_and_cdelt_accepted_when_no_cd_matrix():
    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CDELT1"] = -1.0e-5
    header["CDELT2"] = 1.0e-5

    assert orientation_util.rows_flipped_and_sky_frame_from(
        orientation="wcs", header=header
    ) == (True, "north_up")

    header["PC1_2"] = 0.3

    with pytest.raises(aa.exc.OrientationException):
        orientation_util.rows_flipped_and_sky_frame_from(
            orientation="wcs", header=header
        )


@pytest.mark.parametrize(
    "header",
    [
        _north_up_header(cd1_2=1.0e-6, cd2_1=1.0e-6),  # rotated
        _north_up_header(cd1_1=PIXEL_SCALE / 3600.0),  # east-positive columns
        fits.Header(),  # no WCS
    ],
    ids=["rotated", "east_positive", "no_wcs"],
)
def test__wcs__refusals(tmp_path, header):
    _write(tmp_path / "a.fits", np.ones((3, 3)), header)

    with pytest.raises(aa.exc.OrientationException):
        aa.Array2D.from_fits(
            file_path=tmp_path / "a.fits", pixel_scales=PIXEL_SCALE, orientation="wcs"
        )

    # The default is never refused.
    aa.Array2D.from_fits(file_path=tmp_path / "a.fits", pixel_scales=PIXEL_SCALE)


def test__unknown_orientation__raises(tmp_path):
    _write(tmp_path / "a.fits", np.ones((3, 3)), fits.Header())

    with pytest.raises(aa.exc.OrientationException):
        aa.Array2D.from_fits(
            file_path=tmp_path / "a.fits", pixel_scales=PIXEL_SCALE, orientation="up"
        )


def test__round_trip__library_written_file_reloads_unflipped_and_refuses_flip(
    north_up_files, tmp_path
):
    path, _, _, _, _ = north_up_files

    dataset = aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=PIXEL_SCALE,
        orientation="wcs",
    )
    mask = aa.Mask2D.from_fits(
        file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="wcs"
    )

    out = tmp_path / "out"
    fits_imaging(
        dataset=dataset,
        data_path=out / "data.fits",
        noise_map_path=out / "noise_map.fits",
        psf_path=out / "psf.fits",
    )
    aa.output_to_fits(
        values=np.asarray(mask).astype("float"), file_path=out / "mask.fits"
    )

    reloaded = aa.Imaging.from_fits(
        data_path=out / "data.fits",
        noise_map_path=out / "noise_map.fits",
        psf_path=out / "psf.fits",
        pixel_scales=PIXEL_SCALE,
    )
    reloaded_mask = aa.Mask2D.from_fits(
        file_path=out / "mask.fits", pixel_scales=PIXEL_SCALE
    )

    assert (reloaded.data.native == dataset.data.native).all()
    assert (reloaded.noise_map.native == dataset.noise_map.native).all()
    assert reloaded.psf.kernel.native == pytest.approx(
        np.asarray(dataset.psf.kernel.native.array)
    )
    assert (np.asarray(reloaded_mask) == np.asarray(mask)).all()

    for orientation in ("north_up", "wcs"):
        with pytest.raises(aa.exc.OrientationException):
            aa.Array2D.from_fits(
                file_path=out / "data.fits",
                pixel_scales=PIXEL_SCALE,
                orientation=orientation,
            )
        with pytest.raises(aa.exc.OrientationException):
            aa.Mask2D.from_fits(
                file_path=out / "mask.fits",
                pixel_scales=PIXEL_SCALE,
                orientation=orientation,
            )

    # The multi-HDU writer stamps every extension too.
    fits_imaging(dataset=dataset, file_path=out / "imaging.fits")
    with pytest.raises(aa.exc.OrientationException):
        aa.Array2D.from_fits(
            file_path=out / "imaging.fits",
            hdu=1,
            pixel_scales=PIXEL_SCALE,
            orientation="north_up",
        )


def test__legacy_file_without_card__default_load_is_unchanged(north_up_files):
    path, data, noise_map, psf, mask = north_up_files

    array = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE)
    assert np.array_equal(np.asarray(array.native.array), data)
    assert np.asarray(array.native.array).tobytes() == data.astype(float).tobytes()

    loaded_mask = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE)
    assert np.array_equal(np.asarray(loaded_mask), mask.astype(bool))

    kernel = aa.Convolver.from_fits(
        file_path=path / "psf.fits", hdu=0, pixel_scales=PIXEL_SCALE
    )
    assert np.array_equal(np.asarray(kernel.kernel.native.array), psf)


def test__convolver_from_fits__north_up_flips_kernel(north_up_files):
    path, _, _, psf, _ = north_up_files

    convolver = aa.Convolver.from_fits(
        file_path=path / "psf.fits",
        hdu=0,
        pixel_scales=PIXEL_SCALE,
        orientation="north_up",
    )

    assert np.array_equal(np.asarray(convolver.kernel.native.array), psf[::-1])


def _disk_covariance(shape):
    """A positive-definite covariance with unequal variances and nearest-neighbour correlations, in disk order."""
    ny, nx = shape
    n = ny * nx
    variances = 1.0 + np.arange(n, dtype=float) ** 1.3
    cov = np.diag(variances)
    for i in range(n):
        if (i + 1) % nx != 0:
            c = 0.3 * np.sqrt(variances[i] * variances[i + 1])
            cov[i, i + 1] = cov[i + 1, i] = c
        if i + nx < n:
            c = 0.2 * np.sqrt(variances[i] * variances[i + nx])
            cov[i, i + nx] = cov[i + nx, i] = c
    return cov


def test__noise_covariance_matrix_rows_flipped_from__chi_squared_preserved():
    shape = (3, 4)
    cov_disk = _disk_covariance(shape)

    rng = np.random.default_rng(1)
    residual_disk = rng.normal(size=shape)

    chi_squared_disk = residual_disk.ravel() @ np.linalg.solve(
        cov_disk, residual_disk.ravel()
    )

    residual_native = residual_disk[::-1].ravel()
    cov_native = aa.noise_covariance_matrix_rows_flipped_from(
        noise_covariance_matrix=cov_disk, shape_native=shape
    )

    chi_squared_native = residual_native @ np.linalg.solve(cov_native, residual_native)

    assert chi_squared_native == pytest.approx(chi_squared_disk, rel=1.0e-12)

    # Control: the unpermuted matrix pairs the wrong pixels and gives a different chi-squared.
    chi_squared_wrong = residual_native @ np.linalg.solve(cov_disk, residual_native)
    assert chi_squared_wrong != pytest.approx(chi_squared_disk, rel=1.0e-3)

    # The permutation is its own inverse.
    assert np.array_equal(
        aa.noise_covariance_matrix_rows_flipped_from(
            noise_covariance_matrix=cov_native, shape_native=shape
        ),
        cov_disk,
    )


def test__noise_covariance_matrix_rows_flipped_from__wrong_shape_raises():
    with pytest.raises(aa.exc.OrientationException):
        aa.noise_covariance_matrix_rows_flipped_from(
            noise_covariance_matrix=np.eye(5), shape_native=(2, 3)
        )


@pytest.mark.parametrize("orientation", ["native", "wcs"])
def test__imaging_from_fits__covariance_follows_the_data(tmp_path, orientation):
    shape = (3, 4)
    cov_disk = _disk_covariance(shape)
    noise_map_disk = np.sqrt(np.diag(cov_disk)).reshape(shape)

    header = _north_up_header()
    _write(tmp_path / "data.fits", np.arange(12.0).reshape(shape), header)
    _write(tmp_path / "noise_map.fits", noise_map_disk, header)

    dataset = aa.Imaging.from_fits(
        data_path=tmp_path / "data.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        pixel_scales=PIXEL_SCALE,
        noise_covariance_matrix=cov_disk,
        orientation=orientation,
    )

    # The diagonal of the covariance stays registered with the noise map, pixel by pixel.
    assert np.sqrt(np.diag(dataset.noise_covariance_matrix)) == pytest.approx(
        np.asarray(dataset.noise_map.native.array).ravel()
    )

    if orientation == "native":
        assert np.array_equal(dataset.noise_covariance_matrix, cov_disk)


def test__grid_2d_from_fits__has_no_orientation_and_loads_as_stored(tmp_path):
    # Review finding 7: reversing a grid's rows cannot establish the frame of its stored (y,x) values (sign of y,
    # origin), so Grid2D.from_fits does not offer a flip at all.
    grid = aa.Grid2D.uniform(
        shape_native=(3, 4), pixel_scales=PIXEL_SCALE, origin=(0.5, 0.3)
    )
    stored = np.asarray(grid.native.array)
    _write(tmp_path / "grid.fits", stored, fits.Header())

    native = aa.Grid2D.from_fits(file_path=tmp_path / "grid.fits", pixel_scales=PIXEL_SCALE)
    assert np.array_equal(np.asarray(native.native.array), stored)

    with pytest.raises(TypeError):
        aa.Grid2D.from_fits(
            file_path=tmp_path / "grid.fits",
            pixel_scales=PIXEL_SCALE,
            orientation="north_up",
        )


def test__pixel_coordinates_wcs_2d_from__rows_flipped_matches_astropy(north_up_files):
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    import astropy.units as u

    path, _, _, _, _ = north_up_files
    header = fits.getheader(path / "data.fits")
    wcs = WCS(header)

    array = aa.Array2D.from_fits(
        file_path=path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="wcs"
    )

    for north, east in [(BLOB_NORTH, BLOB_EAST), (-0.3, 0.1), (0.0, -0.4)]:
        dec = header["CRVAL2"] + north / 3600.0
        ra = header["CRVAL1"] + east / 3600.0 / np.cos(np.deg2rad(dec))
        px, py = wcs.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
        expected = (float(py) + 1.0, float(px) + 1.0)  # 1-based

        # +y north, +x west.
        y_wcs, x_wcs = aa.util.geometry.pixel_coordinates_wcs_2d_from(
            scaled_coordinates_2d=(north, -east),
            shape_native=SHAPE,
            pixel_scales=(PIXEL_SCALE, PIXEL_SCALE),
            rows_flipped=True,
        )
        assert (y_wcs, x_wcs) == pytest.approx(expected, abs=1.0e-6)

        assert array.geometry.pixel_coordinates_wcs_2d_from(
            scaled_coordinates_2d=(north, -east), rows_flipped=True
        ) == pytest.approx(expected, abs=1.0e-6)

        # rows_flipped is recorded on the header at load, for the caller to pass in.
        assert array.header.rows_flipped is True
        assert array.geometry.pixel_coordinates_wcs_2d_from(
            scaled_coordinates_2d=(north, -east), rows_flipped=array.header.rows_flipped
        ) == pytest.approx(expected, abs=1.0e-6)

        # Today's (unflipped) mapping on a native load, where +y is south.
        native = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE)
        assert native.geometry.pixel_coordinates_wcs_2d_from(
            scaled_coordinates_2d=(-north, -east)
        ) == pytest.approx(expected, abs=1.0e-6)


# ---------------------------------------------------------------------------------------------------------------
# Regression tests for the independent review of 2026-12-12 (Science/scratch/north_up_import_review_2026-12-12).
# ---------------------------------------------------------------------------------------------------------------


def test__review_1__loads_work_without_the_autonerves_card_helpers(north_up_files, monkeypatch):
    # An autonerves release older than the PYROWS card (still allowed by the floor) has no card helpers. The
    # default load must be untouched: the card is read from a literal, never imported.
    import autonerves.fitsable as fitsable

    for name in ("NATIVE_ROWS_HEADER_KEY", "rows_are_native_from", "stamp_native_rows"):
        monkeypatch.delattr(fitsable, name, raising=False)

    path, data, noise_map, psf, mask = north_up_files

    native = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE)
    assert np.array_equal(np.asarray(native.native.array), data)

    aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE)
    aa.Convolver.from_fits(file_path=path / "psf.fits", hdu=0, pixel_scales=PIXEL_SCALE)
    aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=PIXEL_SCALE,
    )

    # Round 2, finding 5: such an autonerves would save files without the card, so a reload could flip them a
    # second time. The opt-in loads are refused instead.
    for orientation in ("north_up", "wcs"):
        with pytest.raises(aa.exc.OrientationException):
            aa.Array2D.from_fits(
                file_path=path / "data.fits",
                pixel_scales=PIXEL_SCALE,
                orientation=orientation,
            )


def test__review_1__card_literal_matches_autonerves():
    from autonerves import fitsable

    if not hasattr(fitsable, "NATIVE_ROWS_HEADER_KEY"):
        pytest.skip("autonerves predates the PYROWS card")

    assert orientation_util.NATIVE_ROWS_HEADER_KEY == fitsable.NATIVE_ROWS_HEADER_KEY
    assert orientation_util.NATIVE_ROWS_HEADER_VALUE == fitsable.NATIVE_ROWS_HEADER_VALUE


def test__review_2__imaging_wcs__companion_with_own_wcs_in_other_row_order_stays_registered(
    north_up_files,
):
    path, data, noise_map, psf, mask = north_up_files
    deg = PIXEL_SCALE / 3600.0

    # The same noise map stored north-DOWN (rows reversed), with a WCS that says so (CD2_2 < 0, CRPIX2 mirrored).
    header_down = _north_up_header(cd2_2=-deg)
    _write(path / "noise_map_down.fits", noise_map[::-1], header_down)

    # A PSF stored north-down too, with its own north-down WCS.
    psf_header = _north_up_header(cd2_2=-deg)
    psf_header["CRPIX1"], psf_header["CRPIX2"] = 3.0, 3.0
    _write(path / "psf_down.fits", psf[::-1], psf_header)

    reference = aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=PIXEL_SCALE,
        orientation="north_up",
    )

    dataset = aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map_down.fits",
        psf_path=path / "psf_down.fits",
        pixel_scales=PIXEL_SCALE,
        orientation="wcs",
    )

    assert np.array_equal(
        np.asarray(dataset.noise_map.native.array),
        np.asarray(reference.noise_map.native.array),
    )
    assert np.array_equal(
        np.asarray(dataset.psf.kernel.native.array),
        np.asarray(reference.psf.kernel.native.array),
    )
    assert dataset.noise_map.header.rows_flipped is False  # resolved from its own WCS
    assert dataset.data.header.rows_flipped is True


def test__review_2__imaging_wcs__companion_with_unusable_wcs_raises(north_up_files):
    path, data, noise_map, psf, mask = north_up_files

    _write(path / "noise_map_rot.fits", noise_map, _north_up_header(cd1_2=1.0e-6, cd2_1=1.0e-6))

    with pytest.raises(aa.exc.OrientationException):
        aa.Imaging.from_fits(
            data_path=path / "data.fits",
            noise_map_path=path / "noise_map_rot.fits",
            pixel_scales=PIXEL_SCALE,
            orientation="wcs",
        )


def _celestial_header(**cards):
    header = fits.Header()
    header["NAXIS"] = 2
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRVAL1"] = 150.0
    header["CRVAL2"] = 2.0
    header["CRPIX1"] = 5.0
    header["CRPIX2"] = 5.0
    for key, value in cards.items():
        if value is None:
            del header[key]
        else:
            header[key] = value
    return header


@pytest.mark.parametrize(
    "header",
    [
        _celestial_header(CDELT1=-1.0e-5, CDELT2=1.0e-5, CROTA2=45.0),
        _celestial_header(CD1_2=1.0e-5, CD2_1=1.0e-5, CDELT1=-1.0e-5, CDELT2=1.0e-5),
        _celestial_header(CTYPE1="DEC--TAN", CTYPE2="RA---TAN", CD1_1=-1.0e-5, CD2_2=1.0e-5),
        _celestial_header(CTYPE1="LINEAR", CTYPE2="LINEAR", CD1_1=-1.0e-5, CD2_2=1.0e-5),
        _celestial_header(CTYPE1="GLON-TAN", CTYPE2="GLAT-TAN", CD1_1=-1.0e-5, CD2_2=1.0e-5),
        _celestial_header(CTYPE1=None, CTYPE2=None, CD1_1=-1.0e-5, CD2_2=1.0e-5),
    ],
    ids=["crota2_45", "offdiag_cd_only", "swapped_axes", "linear", "galactic", "no_ctype"],
)
def test__review_3__wcs_resolver_refuses_rotated_and_non_celestial(header):
    with pytest.raises(aa.exc.OrientationException):
        orientation_util.rows_flipped_and_sky_frame_from(orientation="wcs", header=header)


def test__review_3__wcs_resolver_accepts_pc_without_cdelt_and_tiny_crota():
    # PC with CDELT omitted (astropy default 1) is a valid celestial WCS.
    header = _celestial_header(PC1_1=-1.0e-5, PC2_2=1.0e-5)
    assert orientation_util.rows_flipped_and_sky_frame_from(
        orientation="wcs", header=header
    ) == (True, "north_up")

    header = _celestial_header(CDELT1=-1.0e-5, CDELT2=-1.0e-5, CROTA2=0.0)
    assert orientation_util.rows_flipped_and_sky_frame_from(
        orientation="wcs", header=header
    ) == (False, "north_up")


def test__review_4__small_datasets_cap_crops_the_covariance_with_the_data(tmp_path, monkeypatch):
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    shape = (18, 18)
    ids = np.arange(shape[0] * shape[1], dtype=float)
    cov_disk = np.diag(1.0 + ids)  # variance of disk pixel i is 1 + i
    noise_map_disk = np.sqrt(1.0 + ids).reshape(shape)

    header = _north_up_header()
    header["CRPIX1"], header["CRPIX2"] = 9.5, 9.5
    _write(tmp_path / "data.fits", ids.reshape(shape), header)
    _write(tmp_path / "noise_map.fits", noise_map_disk, header)

    # Round 4, finding 1: the default load keeps today's behaviour exactly, so its covariance is not cropped.
    native = aa.Imaging.from_fits(
        data_path=tmp_path / "data.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        pixel_scales=PIXEL_SCALE,
        noise_covariance_matrix=cov_disk,
    )
    assert np.array_equal(native.noise_covariance_matrix, cov_disk)

    for orientation in ("north_up",):
        dataset = aa.Imaging.from_fits(
            data_path=tmp_path / "data.fits",
            noise_map_path=tmp_path / "noise_map.fits",
            pixel_scales=PIXEL_SCALE,
            noise_covariance_matrix=cov_disk,
            orientation=orientation,
        )

        n = dataset.data.shape_native[0] * dataset.data.shape_native[1]
        assert dataset.noise_covariance_matrix.shape == (n, n)

        # Each retained pixel keeps its own variance: diag(cov) == 1 + (the disk id stored as the data value).
        assert np.diag(dataset.noise_covariance_matrix) == pytest.approx(
            1.0 + np.asarray(dataset.data.native.array).ravel()
        )

    # Round 2, finding 3: a covariance the caller already built for the capped 16x16 pixels is used as given.
    capped_ids = ids.reshape(shape)[1:17, 1:17].ravel()
    dataset = aa.Imaging.from_fits(
        data_path=tmp_path / "data.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        pixel_scales=PIXEL_SCALE,
        noise_covariance_matrix=np.diag(1.0 + capped_ids),
    )
    assert np.diag(dataset.noise_covariance_matrix) == pytest.approx(
        1.0 + np.asarray(dataset.data.native.array).ravel()
    )


def test__review_5__default_load_masked_and_capped_arrays_still_serialise(north_up_files, monkeypatch):
    # Round 2, finding 2: carrying the astropy-backed header through apply_mask / the cap broke to_dict/from_dict
    # for default loads. The header is no longer carried; the file-pixel lookup that needed it was removed.
    from autonerves.dictable import from_dict, to_dict

    path, data, noise_map, psf, mask = north_up_files

    dataset = aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        pixel_scales=PIXEL_SCALE,
    )

    corner = np.full(SHAPE, False)
    corner[0, 0] = True
    masked = dataset.apply_mask(mask=aa.Mask2D(mask=corner, pixel_scales=PIXEL_SCALE))

    restored = from_dict(to_dict(masked.data))
    assert np.array_equal(np.asarray(restored.native.array), np.asarray(masked.data.native.array))

    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")
    capped = aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        pixel_scales=PIXEL_SCALE,
    )
    from_dict(to_dict(capped.data))

    assert not hasattr(aa.Array2D, "pixel_coordinates_wcs_2d_from")


def test__review_6__array_over_sampling_refused_when_rows_flip(north_up_files):
    path, data, noise_map, psf, mask = north_up_files

    over_sample_size = aa.Array2D.full(fill_value=2, shape_native=SHAPE, pixel_scales=PIXEL_SCALE)

    with pytest.raises(aa.exc.OrientationException):
        aa.Imaging.from_fits(
            data_path=path / "data.fits",
            noise_map_path=path / "noise_map.fits",
            pixel_scales=PIXEL_SCALE,
            over_sample_size_lp=over_sample_size,
            orientation="north_up",
        )

    # Unchanged for the default load and for integer over-sampling.
    aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        pixel_scales=PIXEL_SCALE,
        over_sample_size_lp=over_sample_size,
    )
    aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        pixel_scales=PIXEL_SCALE,
        over_sample_size_lp=2,
        orientation="north_up",
    )


def test__review_10__header_pickled_before_the_new_attributes_reads_defaults():
    import pickle

    header = aa.Header(header_sci_obj={}, header_hdu_obj={})
    del header.__dict__["rows_flipped"]
    del header.__dict__["sky_frame"]

    restored = pickle.loads(pickle.dumps(header))

    assert restored.rows_flipped is False
    assert restored.sky_frame == "unknown"


# ---------------------------------------------------------------------------------------------------------------
# Round 2 of the independent review (Science/scratch/north_up_import_review_2026-12-12/round2).
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("lonpole", [90.0, 0.0, 45.0])
def test__round2_1__lonpole_rotation_is_refused(lonpole):
    # A diagonal CD matrix with LONPOLE != 180 rotates the sky: a step along the rows is not north-south.
    header = _celestial_header(CD1_1=-1.0 / 3600.0, CD2_2=1.0 / 3600.0, LONPOLE=lonpole)

    with pytest.raises(aa.exc.OrientationException):
        orientation_util.rows_flipped_and_sky_frame_from(orientation="wcs", header=header)


def test__round2_1__large_pixels_and_high_dec_are_not_mistaken_for_rotation():
    for cards in (
        dict(CDELT1=-1.0, CDELT2=1.0),  # 1 degree pixels
        dict(CD1_1=-1.0e-5, CD2_2=1.0e-5, CRVAL2=89.9),  # near the pole
        dict(CD1_1=-1.0e-5, CD2_2=1.0e-5, CRVAL1=359.99999),  # RA wrap
    ):
        assert orientation_util.rows_flipped_and_sky_frame_from(
            orientation="wcs", header=_celestial_header(**cards)
        ) == (True, "north_up")


def test__round2_4__mask_from_fits_default_reads_a_one_shot_stream(north_up_files):
    import io

    path, data, noise_map, psf, mask = north_up_files

    stream = io.BytesIO((path / "mask.fits").read_bytes())

    loaded = aa.Mask2D.from_fits(file_path=stream, pixel_scales=PIXEL_SCALE)

    assert np.array_equal(np.asarray(loaded).astype(float), mask)


def test__round2_9__noise_map_offset_on_the_sky_is_refused(north_up_files):
    path, data, noise_map, psf, mask = north_up_files

    # The same sky pattern shifted one column, with CRPIX1 moved to match: north-up and east-left, but its pixels
    # sit one column away from the data's.
    header = _north_up_header()
    header["CRPIX1"] += 1.0
    _write(path / "noise_map_shift.fits", np.roll(noise_map, 1, axis=1), header)

    with pytest.raises(aa.exc.OrientationException):
        aa.Imaging.from_fits(
            data_path=path / "data.fits",
            noise_map_path=path / "noise_map_shift.fits",
            pixel_scales=PIXEL_SCALE,
            orientation="wcs",
        )


# ---------------------------------------------------------------------------------------------------------------
# Round 3 of the independent review (Science/scratch/north_up_import_review_2026-12-12/round3).
# ---------------------------------------------------------------------------------------------------------------


def _imaging_wcs_with_noise_header(path, noise_map, noise_header, data_header=None):
    _write(path / "data_r3.fits", np.ones(SHAPE), data_header or _north_up_header())
    _write(path / "noise_r3.fits", noise_map, noise_header)
    return aa.Imaging.from_fits(
        data_path=path / "data_r3.fits",
        noise_map_path=path / "noise_r3.fits",
        pixel_scales=PIXEL_SCALE,
        orientation="wcs",
    )


@pytest.mark.parametrize(
    "noise_frame",
    [dict(RADESYS="FK5", EQUINOX=2000.0), dict(RADESYS="FK4", EQUINOX=1950.0)],
    ids=["fk5", "fk4"],
)
def test__round3_1__noise_map_in_another_celestial_frame_is_refused(tmp_path, noise_frame):
    data_header = _north_up_header()
    data_header["RADESYS"] = "ICRS"
    noise_header = _north_up_header()
    for key, value in noise_frame.items():
        noise_header[key] = value

    with pytest.raises(aa.exc.OrientationException):
        _imaging_wcs_with_noise_header(tmp_path, np.ones(SHAPE), noise_header, data_header)


def _sip(header, a_2_0, b_0_2):
    header = header.copy()
    header["CTYPE1"] = "RA---TAN-SIP"
    header["CTYPE2"] = "DEC--TAN-SIP"
    header["A_ORDER"] = 2
    header["B_ORDER"] = 2
    header["A_2_0"] = a_2_0
    header["B_0_2"] = b_0_2
    return header


def test__round3_2__noise_map_with_different_sip_distortion_is_refused(tmp_path):
    with pytest.raises(aa.exc.OrientationException):
        _imaging_wcs_with_noise_header(
            tmp_path, np.ones(SHAPE), _sip(_north_up_header(), 0.01, 0.005)
        )


def test__round3_no_false_refusal__matching_sip_frame_and_explicit_lonpole(tmp_path):
    # An HST/Euclid-style header: TAN-SIP, RADESYS, EQUINOX, explicit LONPOLE=180, on data and noise alike.
    header = _sip(_north_up_header(), 1.0e-5, -2.0e-5)
    header["RADESYS"] = "FK5"
    header["EQUINOX"] = 2000.0
    header["LONPOLE"] = 180.0

    dataset = _imaging_wcs_with_noise_header(
        tmp_path, np.ones(SHAPE), header.copy(), data_header=header.copy()
    )

    assert dataset.data.header.rows_flipped is True
    assert dataset.data.header.sky_frame == "north_up"


def _big_header(**cards):
    header = _celestial_header(**cards)
    header["NAXIS1"] = 101
    header["NAXIS2"] = 101
    return header


def test__round3_3__cutout_across_the_pole_from_crpix_is_refused():
    deg = 0.05 / 3600.0
    header = _big_header(CD1_1=-deg, CD2_2=deg, CRVAL2=89.99, CRPIX1=51.0, CRPIX2=-1400.0, LONPOLE=180.0)

    with pytest.raises(aa.exc.OrientationException):
        orientation_util.rows_flipped_and_sky_frame_from(orientation="wcs", header=header)

    # An ordinary reference pixel outside the image is fine.
    header = _big_header(CD1_1=-deg, CD2_2=deg, CRVAL2=2.0, CRPIX1=51.0, CRPIX2=-1400.0)
    assert orientation_util.rows_flipped_and_sky_frame_from(
        orientation="wcs", header=header
    ) == (True, "north_up")


def test__round3_4__projection_undefined_at_the_corners_is_refused():
    header = _big_header(CTYPE1="RA---SIN", CTYPE2="DEC--SIN", CDELT1=-1.0, CDELT2=1.0, CRPIX1=51.0, CRPIX2=51.0)

    with pytest.raises(aa.exc.OrientationException):
        orientation_util.rows_flipped_and_sky_frame_from(orientation="wcs", header=header)


def test__round3_5__rotation_tolerance_is_per_axis():
    # The row step moves further east (9e-7 deg) than north (5e-7 deg): rotated, whatever the column scale.
    header = _celestial_header(CD1_1=-1.0, CD1_2=9.0e-7, CD2_1=0.0, CD2_2=5.0e-7)

    with pytest.raises(aa.exc.OrientationException):
        orientation_util.rows_flipped_and_sky_frame_from(orientation="wcs", header=header)


def test__round3_5__registration_is_measured_per_axis_in_data_pixels(tmp_path):
    # 0.05" columns and 0.5" rows: a 0.009-column shift is small on the sky compared with a row, but is 9x the
    # 1e-3 pixel tolerance on the column axis.
    data_header = _north_up_header(cd1_1=-0.05 / 3600.0, cd2_2=0.5 / 3600.0)
    noise_header = data_header.copy()
    noise_header["CRPIX1"] += 0.009

    with pytest.raises(aa.exc.OrientationException):
        _imaging_wcs_with_noise_header(tmp_path, np.ones(SHAPE), noise_header, data_header)



# ---------------------------------------------------------------------------------------------------------------
# Round 4 of the independent review (Science/scratch/north_up_import_review_2026-12-12/round4).
# ---------------------------------------------------------------------------------------------------------------


def test__round4_3__sip_mismatch_cancelling_at_corners_and_centre_is_refused(tmp_path):
    # A_2_0 = -A_0_2 cancels at the four corners and the centre of a square image, but moves the edge midpoints.
    shape = (101, 101)
    data_header = _north_up_header()
    data_header["CRPIX1"], data_header["CRPIX2"] = 51.0, 51.0
    noise_header = data_header.copy()
    noise_header["CTYPE1"] = "RA---TAN-SIP"
    noise_header["CTYPE2"] = "DEC--TAN-SIP"
    noise_header["A_ORDER"] = 2
    noise_header["B_ORDER"] = 2
    noise_header["A_2_0"] = 4.0e-4
    noise_header["A_0_2"] = -4.0e-4

    _write(tmp_path / "data.fits", np.ones(shape), data_header)
    _write(tmp_path / "noise.fits", np.ones(shape), noise_header)

    with pytest.raises(aa.exc.OrientationException):
        aa.Imaging.from_fits(
            data_path=tmp_path / "data.fits",
            noise_map_path=tmp_path / "noise.fits",
            pixel_scales=PIXEL_SCALE,
            orientation="wcs",
        )


def test__round4_2__check_companion_registered_catches_an_offset_mask(tmp_path):
    # Mask2D.from_fits cannot see the data, so registration is checked explicitly, as its docstring says.
    data_header = _north_up_header()
    mask_header = data_header.copy()
    mask_header["CRPIX1"] += 2.0

    with pytest.raises(aa.exc.OrientationException):
        orientation_util.check_companion_registered(
            data_header=data_header,
            data_rows_flipped=True,
            data_shape_native=SHAPE,
            companion_header=mask_header,
            companion_rows_flipped=True,
            companion_shape_native=SHAPE,
            name="mask",
        )

    orientation_util.check_companion_registered(
        data_header=data_header,
        data_rows_flipped=True,
        data_shape_native=SHAPE,
        companion_header=data_header.copy(),
        companion_rows_flipped=True,
        companion_shape_native=SHAPE,
        name="mask",
    )
