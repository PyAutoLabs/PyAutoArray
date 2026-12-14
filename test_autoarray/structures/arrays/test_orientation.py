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

    array = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="native")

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

    # The default is "wcs", so it is refused too; "native" never is.
    with pytest.raises(aa.exc.OrientationException):
        aa.Array2D.from_fits(file_path=tmp_path / "a.fits", pixel_scales=PIXEL_SCALE)

    aa.Array2D.from_fits(
        file_path=tmp_path / "a.fits", pixel_scales=PIXEL_SCALE, orientation="native"
    )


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

    # "north_up" would mirror a library-written file, so it is refused; "wcs" (the default) and "native" load it
    # as stored.
    with pytest.raises(aa.exc.OrientationException):
        aa.Array2D.from_fits(
            file_path=out / "data.fits",
            pixel_scales=PIXEL_SCALE,
            orientation="north_up",
        )
    with pytest.raises(aa.exc.OrientationException):
        aa.Mask2D.from_fits(
            file_path=out / "mask.fits",
            pixel_scales=PIXEL_SCALE,
            orientation="north_up",
        )

    for orientation in ("wcs", "native"):
        array = aa.Array2D.from_fits(
            file_path=out / "data.fits",
            pixel_scales=PIXEL_SCALE,
            orientation=orientation,
        )
        assert (array.native == dataset.data.native).all()
        assert array.header.rows_flipped is False
        reloaded_mask = aa.Mask2D.from_fits(
            file_path=out / "mask.fits",
            pixel_scales=PIXEL_SCALE,
            orientation=orientation,
        )
        assert (np.asarray(reloaded_mask) == np.asarray(mask)).all()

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

    array = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="native")
    assert np.array_equal(np.asarray(array.native.array), data)
    assert np.asarray(array.native.array).tobytes() == data.astype(float).tobytes()

    loaded_mask = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="native")
    assert np.array_equal(np.asarray(loaded_mask), mask.astype(bool))

    kernel = aa.Convolver.from_fits(
        file_path=path / "psf.fits", hdu=0, pixel_scales=PIXEL_SCALE,
        orientation="native",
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

    native = aa.Array2D.from_fits(
        file_path=path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="native"
    )
    assert np.array_equal(np.asarray(native.native.array), data)

    aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="native")
    aa.Convolver.from_fits(
        file_path=path / "psf.fits", hdu=0, pixel_scales=PIXEL_SCALE, orientation="native"
    )
    aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=PIXEL_SCALE,
        orientation="native",
    )

    # Round 2, finding 5: such an autonerves would save files without the card, so a reload could flip them a
    # second time. The resolving loads, the default included, are refused instead.
    for orientation in ("north_up", "wcs", None):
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

    # PyAutoArray#739: the default load crops a full-image covariance with the data as well.
    for orientation in ("native", "north_up"):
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
        orientation="native",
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
        orientation="native",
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

    loaded = aa.Mask2D.from_fits(file_path=stream, pixel_scales=PIXEL_SCALE, orientation="native")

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


# ---------------------------------------------------------------------------------------------------------------------
# Typed writers (PyAutoArray#742): every image and mask writer declares its row order, so ``PYROWS = 'NATIVE'`` is
# written exactly where the library knows the rows are in its own order.
# ---------------------------------------------------------------------------------------------------------------------

ROWS_KEY = orientation_util.NATIVE_ROWS_HEADER_KEY


def _has_card(file_path, hdu=0):
    with fits.open(file_path) as hdu_list:
        return ROWS_KEY in hdu_list[hdu].header


def _load_imaging(path, orientation="native", **kwargs):
    return aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=PIXEL_SCALE,
        orientation=orientation,
        **kwargs,
    )


def test__typed_writers__header_rows_native():
    # Library-built: no source header.
    assert aa.Header().rows_native is True
    # Resolved on load, flipped or not.
    assert aa.Header(header_hdu_obj=fits.Header(), sky_frame="north_up").rows_native is True
    assert (
        aa.Header(header_hdu_obj=fits.Header(), rows_flipped=True, sky_frame="north_up").rows_native
        is True
    )
    # Read from a file the library wrote.
    assert aa.Header(header_hdu_obj={ROWS_KEY: "NATIVE"}).rows_native is True
    # A "native" load of another tool's file.
    assert aa.Header(header_hdu_obj=fits.Header()).rows_native is False
    assert aa.Header(header_hdu_obj={}).rows_native is False


def test__typed_writers__rows_native_from():
    assert orientation_util.rows_native_from(np.ones((2, 2))) is True
    assert orientation_util.rows_native_from(None) is True
    assert (
        orientation_util.rows_native_from(
            aa.Array2D.no_mask(values=np.ones((2, 2)), pixel_scales=1.0)
        )
        is True
    )
    assert (
        orientation_util.rows_native_from(
            aa.Array2D.no_mask(
                values=np.ones((2, 2)), pixel_scales=1.0, header=aa.Header(header_hdu_obj={})
            )
        )
        is False
    )
    assert orientation_util.rows_native_from(aa.Mask2D.all_false(shape_native=(2, 2), pixel_scales=1.0)) is True


@pytest.mark.parametrize("single_file", [False, True])
def test__typed_writers__witness__native_load_of_external_file_writes_no_card(
    north_up_files, tmp_path, single_file
):
    """
    The witness: a north-up file from another tool loaded with ``orientation="native"`` and written back out
    carries no card, so a ``"north_up"`` load of the copy resolves it like the original (the known answer), with
    data, noise-map, PSF and an off-centre asymmetric mask still registered.
    """
    path, _, _, _, _ = north_up_files

    dataset = _load_imaging(path)
    mask = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="native")

    assert dataset.data.header.rows_native is False
    assert mask.rows_native is False

    masked = dataset.apply_mask(mask=mask)

    out = tmp_path / "out"

    if single_file:
        fits_imaging(dataset=masked, file_path=out / "dataset.fits")
        for hdu in range(4):
            assert not _has_card(out / "dataset.fits", hdu=hdu)

        reloaded = aa.Imaging.from_fits(
            data_path=out / "dataset.fits",
            data_hdu=1,
            psf_path=out / "dataset.fits",
            psf_hdu=2,
            noise_map_path=out / "dataset.fits",
            noise_map_hdu=3,
            pixel_scales=PIXEL_SCALE,
            orientation="north_up",
            check_noise_map=False,
        )
        reloaded_mask = aa.Mask2D.from_fits(
            file_path=out / "dataset.fits", hdu=0, pixel_scales=PIXEL_SCALE, orientation="north_up"
        )
    else:
        fits_imaging(
            dataset=masked,
            data_path=out / "data.fits",
            noise_map_path=out / "noise_map.fits",
            psf_path=out / "psf.fits",
        )
        aa.output_to_fits(values=mask, file_path=out / "mask.fits")

        for name in ("data", "noise_map", "psf", "mask"):
            assert not _has_card(out / f"{name}.fits")

        reloaded = _load_imaging(out, orientation="north_up", check_noise_map=False)
        reloaded_mask = aa.Mask2D.from_fits(
            file_path=out / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="north_up"
        )

    expected = _load_imaging(path, orientation="north_up")
    expected_mask = aa.Mask2D.from_fits(
        file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="north_up"
    )

    # The mask round trips registered with the data it was written with.
    assert (np.asarray(reloaded_mask) == np.asarray(expected_mask)).all()

    reloaded = reloaded.apply_mask(mask=reloaded_mask)
    expected = expected.apply_mask(mask=expected_mask)

    assert np.asarray(reloaded.data.native.array) == pytest.approx(
        np.asarray(expected.data.native.array)
    )
    assert np.asarray(reloaded.noise_map.native.array) == pytest.approx(
        np.asarray(expected.noise_map.native.array)
    )
    assert np.asarray(reloaded.psf.kernel.native.array) == pytest.approx(
        np.asarray(expected.psf.kernel.native.array)
    )

    # The known answer: the source lands north and east.
    (y, x), _ = _peak_coordinate(reloaded.data)
    assert (y, x) == pytest.approx((BLOB_NORTH, -BLOB_EAST), abs=1.0e-9)


def test__typed_writers__witness__aa_output_to_fits_reads_array_provenance(
    north_up_files, tmp_path
):
    path, _, _, _, _ = north_up_files

    external = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="native")

    aa.output_to_fits(values=external.native, file_path=tmp_path / "out" / "copy.fits")
    aa.output_to_fits(values=external.native, file_path=tmp_path / "out" / "copy_native.fits", overwrite=True)

    for name in ("copy", "copy_native"):
        assert not _has_card(tmp_path / "out" / f"{name}.fits")

        reloaded = aa.Array2D.from_fits(
            file_path=tmp_path / "out" / f"{name}.fits", pixel_scales=PIXEL_SCALE, orientation="north_up"
        )
        (y, x), _ = _peak_coordinate(reloaded)
        assert (y, x) == pytest.approx((BLOB_NORTH, -BLOB_EAST), abs=1.0e-9)

    # A plain ndarray keeps the generic default (stamped), as documented; an explicit flag overrides.
    aa.output_to_fits(values=np.asarray(external.native.array), file_path=tmp_path / "plain.fits")
    assert _has_card(tmp_path / "plain.fits")

    aa.output_to_fits(
        values=np.asarray(external.native.array),
        file_path=tmp_path / "plain_false.fits",
        rows_native=False,
    )
    assert not _has_card(tmp_path / "plain_false.fits")


def test__typed_writers__library_written_copy_of_external_file_is_reloaded_native(
    north_up_files, tmp_path
):
    # A file the library wrote with the card, reloaded "native", is native: writing it again keeps the card.
    path, _, _, _, _ = north_up_files

    resolved = aa.Array2D.from_fits(
        file_path=path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="north_up"
    )
    aa.output_to_fits(values=resolved.native, file_path=tmp_path / "first.fits")
    assert _has_card(tmp_path / "first.fits")

    reloaded = aa.Array2D.from_fits(file_path=tmp_path / "first.fits", pixel_scales=PIXEL_SCALE)
    assert reloaded.header.rows_native is True

    aa.output_to_fits(values=reloaded.native, file_path=tmp_path / "second.fits")
    assert _has_card(tmp_path / "second.fits")


def test__typed_writers__negative_cd2_2_wcs_load_keeps_the_card(tmp_path):
    """
    Review finding 1: a WCS with negative CD2_2 resolves north-up with no flip. Its rows are native, so a copy
    must carry the card and refuse a second flip, while every other reload leaves its pixels unchanged.
    """
    deg = PIXEL_SCALE / 3600.0
    header = _north_up_header(cd2_2=-deg)
    ny, nx = SHAPE
    values = np.arange(ny * nx, dtype=float).reshape(SHAPE) + 1.0
    _write(tmp_path / "data.fits", values, header)
    _write(tmp_path / "noise_map.fits", np.ones(SHAPE), header)
    _write(tmp_path / "psf.fits", np.ones((3, 3)), fits.Header())

    array = aa.Array2D.from_fits(
        file_path=tmp_path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="wcs"
    )
    assert array.header.rows_flipped is False
    assert array.header.rows_native is True

    out = tmp_path / "out"
    aa.output_to_fits(values=array.native, file_path=out / "array.fits")

    dataset = _load_imaging(tmp_path, orientation="wcs")
    fits_imaging(
        dataset=dataset,
        data_path=out / "data.fits",
        noise_map_path=out / "noise_map.fits",
        psf_path=out / "psf.fits",
    )

    for name in ("array", "data", "noise_map", "psf"):
        assert _has_card(out / f"{name}.fits")

    for name in ("array", "data"):
        with pytest.raises(aa.exc.OrientationException):
            aa.Array2D.from_fits(
                file_path=out / f"{name}.fits",
                pixel_scales=PIXEL_SCALE,
                orientation="north_up",
            )

        # The card beats the (copied) WCS: "wcs", the default and "native" all load the copy as stored.
        for orientation in ("wcs", None, "native"):
            reloaded = aa.Array2D.from_fits(
                file_path=out / f"{name}.fits", pixel_scales=PIXEL_SCALE, orientation=orientation
            )
            assert (np.asarray(reloaded.native.array) == values).all()


def test__typed_writers__mixed_bundles__each_component_declares_its_own_order(
    north_up_files, tmp_path
):
    """
    Review finding 2: one flag for a whole dataset would strip a companion's card (or stamp external pixels).
    Each component is written with its own provenance.
    """
    path, _, _, _, _ = north_up_files

    external_data = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="native")
    external_noise = aa.Array2D.from_fits(
        file_path=path / "noise_map.fits", pixel_scales=PIXEL_SCALE,
        orientation="native",
    )
    external_psf = aa.Array2D.from_fits(file_path=path / "psf.fits", pixel_scales=PIXEL_SCALE, orientation="native")

    library_data = aa.Array2D.no_mask(
        values=np.asarray(external_data.native.array), pixel_scales=PIXEL_SCALE
    )
    library_noise = aa.Array2D.no_mask(
        values=np.asarray(external_noise.native.array), pixel_scales=PIXEL_SCALE
    )
    library_psf = aa.Array2D.no_mask(
        values=np.asarray(external_psf.native.array), pixel_scales=PIXEL_SCALE
    )

    # External data with a library PSF, and the reverse.
    bundles = {
        "external_data": (external_data, external_noise, library_psf, (False, False, True)),
        "external_psf": (library_data, library_noise, external_psf, (True, True, False)),
    }

    for name, (data, noise_map, kernel, (data_card, noise_card, psf_card)) in bundles.items():
        dataset = aa.Imaging(
            data=data, noise_map=noise_map, psf=aa.Convolver(kernel=kernel)
        )

        out = tmp_path / name
        fits_imaging(
            dataset=dataset,
            data_path=out / "data.fits",
            noise_map_path=out / "noise_map.fits",
            psf_path=out / "psf.fits",
        )

        assert _has_card(out / "data.fits") is data_card
        assert _has_card(out / "noise_map.fits") is noise_card
        assert _has_card(out / "psf.fits") is psf_card

        fits_imaging(dataset=dataset, file_path=out / "dataset.fits")

        # HDUs: mask (library-built, all unmasked), data, psf, noise_map.
        assert _has_card(out / "dataset.fits", hdu=0) is True
        assert _has_card(out / "dataset.fits", hdu=1) is data_card
        assert _has_card(out / "dataset.fits", hdu=2) is psf_card
        assert _has_card(out / "dataset.fits", hdu=3) is noise_card


def test__typed_writers__simulated_arrays_keep_the_card(tmp_path):
    data = aa.Array2D.no_mask(values=np.random.normal(size=SHAPE), pixel_scales=PIXEL_SCALE)
    noise_map = aa.Array2D.full(fill_value=1.0, shape_native=SHAPE, pixel_scales=PIXEL_SCALE)
    kernel = aa.Array2D.no_mask(values=np.ones((3, 3)), pixel_scales=PIXEL_SCALE)
    mask = aa.Mask2D.circular(shape_native=SHAPE, pixel_scales=PIXEL_SCALE, radius=0.3)

    dataset = aa.Imaging(data=data, noise_map=noise_map, psf=aa.Convolver(kernel=kernel))
    dataset = dataset.apply_mask(mask=mask)

    fits_imaging(
        dataset=dataset,
        data_path=tmp_path / "data.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        psf_path=tmp_path / "psf.fits",
    )
    fits_imaging(dataset=dataset, file_path=tmp_path / "dataset.fits")
    aa.output_to_fits(values=data.native, file_path=tmp_path / "array.fits")
    aa.output_to_fits(values=mask, file_path=tmp_path / "mask.fits")

    for name in ("data", "noise_map", "psf", "array", "mask"):
        assert _has_card(tmp_path / f"{name}.fits")
    for hdu in range(4):
        assert _has_card(tmp_path / "dataset.fits", hdu=hdu)


@pytest.mark.parametrize("orientation, rows_native", [("native", False), ("north_up", True)])
def test__typed_writers__provenance_survives_apply_mask_and_noise_scaling(
    north_up_files, orientation, rows_native
):
    path, _, _, _, _ = north_up_files

    dataset = _load_imaging(path, orientation=orientation)

    mask = aa.Mask2D.circular(shape_native=SHAPE, pixel_scales=PIXEL_SCALE, radius=0.3)

    masked = dataset.apply_mask(mask=mask)
    scaled = dataset.apply_noise_scaling(mask=mask)
    over_sampled = masked.apply_over_sampling(over_sample_size_lp=2)

    for ds in (dataset, masked, scaled, over_sampled):
        assert orientation_util.rows_native_from(ds.data) is rows_native
        assert orientation_util.rows_native_from(ds.noise_map) is rows_native
        assert orientation_util.rows_native_from(ds.psf.kernel) is rows_native

    # The rebuilt arrays carry provenance only, not the source file's cards (no WCS claimed for them).
    assert "CTYPE1" not in masked.data.header.header_hdu_obj


@pytest.mark.parametrize("orientation, rows_native", [("native", False), ("north_up", True)])
@pytest.mark.parametrize("shape", [SHAPE, (20, 22)], ids=["below_cap", "above_cap"])
def test__typed_writers__provenance_survives_the_small_datasets_cap(
    tmp_path, monkeypatch, orientation, rows_native, shape
):
    """Review finding 4: both branches of the cap rebuild the arrays, without dropping their row provenance."""
    header = _north_up_header()
    header["CRPIX1"] = (shape[1] + 1) / 2.0
    header["CRPIX2"] = (shape[0] + 1) / 2.0
    _write(tmp_path / "data.fits", 1.0 + np.arange(np.prod(shape), dtype=float).reshape(shape), header)
    _write(tmp_path / "noise_map.fits", np.ones(shape), header)
    _write(tmp_path / "psf.fits", np.ones((3, 3)), fits.Header())

    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    dataset = _load_imaging(tmp_path, orientation=orientation)

    assert dataset.data.shape_native == (min(shape[0], 16), min(shape[1], 16))

    for array in (dataset.data, dataset.noise_map):
        assert orientation_util.rows_native_from(array) is rows_native
        # The source WCS does not describe the rebuilt grid, so it is not carried.
        assert "CTYPE1" not in (array.header.header_hdu_obj or {})

    out = tmp_path / "out"
    fits_imaging(
        dataset=dataset,
        data_path=out / "data.fits",
        noise_map_path=out / "noise_map.fits",
        psf_path=out / "psf.fits",
    )

    assert _has_card(out / "data.fits") is rows_native
    assert _has_card(out / "noise_map.fits") is rows_native


def test__typed_writers__mask_from_fits_records_provenance(north_up_files, tmp_path):
    path, _, _, _, _ = north_up_files

    assert aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="native").rows_native is False

    for orientation in ("north_up", "wcs"):
        assert (
            aa.Mask2D.from_fits(
                file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation=orientation
            ).rows_native
            is True
        )

    resolved = aa.Mask2D.from_fits(
        file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="north_up"
    )
    aa.output_to_fits(values=resolved, file_path=tmp_path / "out" / "mask.fits")
    assert _has_card(tmp_path / "out" / "mask.fits")

    # A file the library wrote reloads as native.
    assert (
        aa.Mask2D.from_fits(file_path=tmp_path / "out" / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="native").rows_native
        is True
    )


def test__typed_writers__mask_rows_native_survives_dict_round_trip(north_up_files, tmp_path):
    from autonerves.dictable import from_dict, to_dict

    path, _, _, _, _ = north_up_files

    external = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="native")
    assert external.rows_native is False

    reloaded = from_dict(to_dict(external))

    assert reloaded.rows_native is False
    assert np.array_equal(np.asarray(reloaded), np.asarray(external))

    aa.output_to_fits(values=reloaded, file_path=tmp_path / "out" / "mask.fits")
    assert not _has_card(tmp_path / "out" / "mask.fits")

    # A dictionary written before the argument existed has no entry and loads as native.
    old_dict = to_dict(aa.Mask2D.all_false(shape_native=(2, 2), pixel_scales=1.0))
    old_dict["arguments"].pop("rows_native")
    assert from_dict(old_dict).rows_native is True


def test__typed_writers__mask_rows_native_survives_pytree_flatten(north_up_files, tmp_path):
    # NumPy-only (no JAX in unit tests): exercise the classmethods the registered JAX pytree delegates to.
    path, _, _, _, _ = north_up_files

    external = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="native")

    leaves, aux_data = aa.Mask2D.instance_flatten(external)

    # Static, hashable auxiliary data, not a leaf (a leaf would become a tracer under ``jax.jit``).
    hash(aux_data)
    keys, *_ = aux_data
    assert "_rows_native" not in keys

    unflattened = aa.Mask2D.instance_unflatten(aux_data, leaves)

    assert unflattened.rows_native is False
    assert np.array_equal(np.asarray(unflattened), np.asarray(external))

    aa.output_to_fits(values=unflattened, file_path=tmp_path / "out" / "mask.fits")
    assert not _has_card(tmp_path / "out" / "mask.fits")

    library = aa.Mask2D.all_false(shape_native=(2, 2), pixel_scales=1.0)
    assert aa.Mask2D.instance_unflatten(*reversed(aa.Mask2D.instance_flatten(library))).rows_native is True


# --- North-up B: the default load is north-up (orientation="wcs") ----------------------------------------------


def _push_default_orientation(monkeypatch, tmp_path, value):
    """
    Push a config whose `general.yaml` sets `fits: default_orientation: <value>`, restoring the config stack when
    the test ends (`conf.instance.push` keeps earlier configs as fall-backs, so it must not leak).
    """
    from autonerves import conf

    config_path = tmp_path / f"config_{value}"
    config_path.mkdir()
    (config_path / "general.yaml").write_text(f"fits:\n  default_orientation: {value}\n")

    monkeypatch.setattr(conf.instance, "configs", list(conf.instance.configs))
    conf.instance.push(new_path=str(config_path))


def _bare_files(path):
    """The north-up dataset with every header stripped: a dataset simulated by an older version."""
    path.mkdir()
    for name in ("data", "noise_map", "psf", "mask"):
        values = fits.getdata(path.parent / f"{name}.fits")
        _write(path / f"{name}.fits", values, fits.Header())
    return path


ESCAPE_HATCH_PHRASES = (
    'orientation="native"',
    "fits: {default_orientation: native}",
    "config/general.yaml",
    "a dataset simulated by an older version: delete its folder to re-simulate",
)


def test__default__no_argument_loads_north_up_file_with_plus_y_north_plus_x_west(north_up_files):
    path, _, _, psf, mask = north_up_files

    array = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE)

    (y, x), (iy, ix) = _peak_coordinate(array)

    # +y is north and +x is west, so east is -x.
    assert y == pytest.approx(BLOB_NORTH, abs=1.0e-9)
    assert x == pytest.approx(-BLOB_EAST, abs=1.0e-9)
    assert array.native[iy - 1, ix] == 50.0
    assert array.header.rows_flipped is True
    assert array.header.sky_frame == "north_up"

    # The imaging loader too: the WCS-less PSF follows the data, so its north wing is above the peak in memory.
    dataset = aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=PIXEL_SCALE,
    )
    assert dataset.sky_frame == "north_up"
    kernel = np.asarray(dataset.psf.kernel.native.array)
    assert kernel / kernel.sum() == pytest.approx(psf[::-1] / psf.sum())

    loaded_mask = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE)
    assert np.array_equal(np.asarray(loaded_mask), mask[::-1].astype(bool))
    assert loaded_mask.sky_frame == "north_up"


def test__default__library_written_file_with_north_up_wcs_loads_as_stored(tmp_path):
    header = _north_up_header()
    header["PYROWS"] = "NATIVE"
    values = np.arange(SHAPE[0] * SHAPE[1], dtype=float).reshape(SHAPE) + 1.0
    _write(tmp_path / "data.fits", values, header)

    for orientation in (None, "wcs", "native"):
        array = aa.Array2D.from_fits(
            file_path=tmp_path / "data.fits", pixel_scales=PIXEL_SCALE, orientation=orientation
        )
        assert np.asarray(array.native.array).tobytes() == values.tobytes()
        assert array.header.rows_flipped is False
        assert array.header.rows_native is True

        mask = aa.Mask2D.from_fits(
            file_path=tmp_path / "data.fits", pixel_scales=PIXEL_SCALE, orientation=orientation
        )
        assert mask.rows_native is True

    with pytest.raises(aa.exc.OrientationException):
        aa.Array2D.from_fits(
            file_path=tmp_path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="north_up"
        )


def test__default__bare_file_is_refused_with_the_escape_hatches(north_up_files):
    path = _bare_files(north_up_files[0] / "bare")

    loads = (
        lambda: aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE),
        lambda: aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE),
        lambda: aa.Convolver.from_fits(file_path=path / "psf.fits", hdu=0, pixel_scales=PIXEL_SCALE),
        lambda: aa.Imaging.from_fits(
            data_path=path / "data.fits",
            noise_map_path=path / "noise_map.fits",
            psf_path=path / "psf.fits",
            pixel_scales=PIXEL_SCALE,
        ),
    )

    for load in loads:
        with pytest.raises(aa.exc.OrientationException) as e:
            load()
        for phrase in ESCAPE_HATCH_PHRASES:
            assert phrase in str(e.value)


def test__native__and_the_native_config_option_are_byte_identical_to_the_file(
    north_up_files, tmp_path, monkeypatch
):
    path, data, noise_map, psf, mask = north_up_files
    bare = _bare_files(path / "bare")

    def loads(directory, orientation):
        dataset = aa.Imaging.from_fits(
            data_path=directory / "data.fits",
            noise_map_path=directory / "noise_map.fits",
            psf_path=directory / "psf.fits",
            pixel_scales=PIXEL_SCALE,
            orientation=orientation,
        )
        return [
            np.asarray(
                aa.Array2D.from_fits(
                    file_path=directory / "data.fits", pixel_scales=PIXEL_SCALE, orientation=orientation
                ).native.array
            ).tobytes(),
            np.asarray(
                aa.Mask2D.from_fits(
                    file_path=directory / "mask.fits", pixel_scales=PIXEL_SCALE, orientation=orientation
                )
            ).tobytes(),
            np.asarray(
                aa.Convolver.from_fits(
                    file_path=directory / "psf.fits", hdu=0, pixel_scales=PIXEL_SCALE, orientation=orientation
                ).kernel.native.array
            ).tobytes(),
            np.asarray(dataset.data.native.array).tobytes(),
            np.asarray(dataset.noise_map.native.array).tobytes(),
            np.asarray(dataset.psf.kernel.native.array).tobytes(),
        ]

    # The rows exactly as stored on disk (the imaging PSF is normalised, so it is compared with the native load).
    expected = [
        data.astype(float).tobytes(),
        mask.astype(bool).tobytes(),
        psf.astype(float).tobytes(),
        data.astype(float).tobytes(),
        noise_map.astype(float).tobytes(),
    ]

    native = {directory: loads(directory, "native") for directory in (path, bare)}

    for directory in (path, bare):
        assert native[directory][:5] == expected

    _push_default_orientation(monkeypatch, tmp_path, "native")

    for directory in (path, bare):
        assert loads(directory, None) == native[directory]


def test__config__north_up_cannot_be_the_default(north_up_files, tmp_path, monkeypatch):
    path = north_up_files[0]

    _push_default_orientation(monkeypatch, tmp_path, "north_up")

    with pytest.raises(aa.exc.OrientationException, match="north_up"):
        aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE)

    # An explicit argument does not read the default.
    aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="native")


def test__explicit_wcs_equals_the_default(north_up_files, tmp_path):
    path = north_up_files[0]

    stamped = tmp_path / "stamped.fits"
    header = _north_up_header()
    header["PYROWS"] = "NATIVE"
    _write(stamped, fits.getdata(path / "data.fits"), header)

    for file_path in (path / "data.fits", path / "mask.fits", stamped):
        default = aa.Array2D.from_fits(file_path=file_path, pixel_scales=PIXEL_SCALE)
        wcs = aa.Array2D.from_fits(file_path=file_path, pixel_scales=PIXEL_SCALE, orientation="wcs")
        assert np.asarray(default.native.array).tobytes() == np.asarray(wcs.native.array).tobytes()
        assert default.header.rows_flipped == wcs.header.rows_flipped
        assert default.header.sky_frame == wcs.header.sky_frame

    default = aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=PIXEL_SCALE,
    )
    wcs = _load_imaging(path, orientation="wcs")
    for name in ("data", "noise_map"):
        assert np.array_equal(
            np.asarray(getattr(default, name).native.array), np.asarray(getattr(wcs, name).native.array)
        )
    assert np.array_equal(
        np.asarray(default.psf.kernel.native.array), np.asarray(wcs.psf.kernel.native.array)
    )


def test__data_keyword__wcs_less_q1_style_mask_follows_its_data(north_up_files, tmp_path):
    """
    A Euclid Q1-style mask: a bare array with no header, drawn on the data's grid in the file's row order. Alone it
    is refused; with `data=` it follows the data's row order and frame, and masks the same sky pixels.
    """
    path, _, _, psf, mask = north_up_files
    _write(tmp_path / "q1_mask.fits", mask, fits.Header())
    _write(tmp_path / "q1_psf.fits", psf, fits.Header())

    dataset = aa.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        pixel_scales=PIXEL_SCALE,
    )

    with pytest.raises(aa.exc.OrientationException):
        aa.Mask2D.from_fits(file_path=tmp_path / "q1_mask.fits", pixel_scales=PIXEL_SCALE)

    q1_mask = aa.Mask2D.from_fits(
        file_path=tmp_path / "q1_mask.fits", pixel_scales=PIXEL_SCALE, data=dataset.data
    )
    wcs_mask = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE)

    assert np.array_equal(np.asarray(q1_mask), np.asarray(wcs_mask))
    assert q1_mask.sky_frame == "north_up"
    assert q1_mask.rows_native is True

    masked = dataset.apply_mask(mask=q1_mask)
    (y, x), _ = _peak_coordinate(masked.data)
    assert y == pytest.approx(BLOB_NORTH, abs=1.0e-9)
    assert x == pytest.approx(-BLOB_EAST, abs=1.0e-9)

    # A standalone PSF or array follows its data the same way.
    kernel = aa.Convolver.from_fits(
        file_path=tmp_path / "q1_psf.fits", hdu=0, pixel_scales=PIXEL_SCALE, data=dataset.data
    )
    assert np.array_equal(np.asarray(kernel.kernel.native.array), psf[::-1])

    array = aa.Array2D.from_fits(
        file_path=tmp_path / "q1_mask.fits", pixel_scales=PIXEL_SCALE, data=dataset.data
    )
    assert array.header.rows_flipped is True
    assert array.header.sky_frame == "north_up"

    # Following library-written data (loaded as stored) keeps the mask's rows as stored.
    stamped = tmp_path / "stamped.fits"
    stamped_header = fits.Header()
    stamped_header["PYROWS"] = "NATIVE"
    _write(stamped, fits.getdata(path / "data.fits"), stamped_header)
    stamped_data = aa.Array2D.from_fits(file_path=stamped, pixel_scales=PIXEL_SCALE)

    follows_stamped = aa.Mask2D.from_fits(
        file_path=tmp_path / "q1_mask.fits", pixel_scales=PIXEL_SCALE, data=stamped_data
    )
    assert np.array_equal(np.asarray(follows_stamped), mask.astype(bool))


def test__data_keyword__companion_with_its_own_wcs_is_checked_against_the_data(north_up_files, tmp_path):
    path, _, _, _, mask = north_up_files

    data = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE)

    # Offset by one pixel on the sky: refused.
    offset = _north_up_header()
    offset["CRPIX1"] += 1.0
    _write(tmp_path / "offset_mask.fits", mask, offset)

    with pytest.raises(aa.exc.OrientationException, match="away from the data"):
        aa.Mask2D.from_fits(file_path=tmp_path / "offset_mask.fits", pixel_scales=PIXEL_SCALE, data=data)

    # Card-less with its own WCS, while the data carries the card: refused.
    stamped_header = _north_up_header()
    stamped_header["PYROWS"] = "NATIVE"
    _write(tmp_path / "stamped.fits", fits.getdata(path / "data.fits"), stamped_header)
    stamped_data = aa.Array2D.from_fits(file_path=tmp_path / "stamped.fits", pixel_scales=PIXEL_SCALE)

    with pytest.raises(aa.exc.OrientationException, match="cannot be related"):
        aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, data=stamped_data)


def test__interferometer__primary_beam_follows_the_default_and_native_is_unchanged(
    tmp_path, mask_2d_7x7
):
    from autoarray.dataset.interferometer.primary_beam import primary_beam_gaussian_from

    beam = np.asarray(
        primary_beam_gaussian_from(
            mask=mask_2d_7x7, frequency_hz=1.0e11, dish_diameter_m=12.0, centre=(1.0, 0.5)
        ).native.array
    )

    rng = np.random.default_rng(1)
    visibilities = rng.normal(size=(7, 2))
    uv = rng.normal(size=(7, 2)) * 1.0e4

    _write(tmp_path / "data.fits", visibilities, fits.Header())
    _write(tmp_path / "noise_map.fits", np.ones((7, 2)), fits.Header())
    _write(tmp_path / "uv_wavelengths.fits", uv, fits.Header())

    header = _north_up_header()
    header["CRPIX1"], header["CRPIX2"] = 4.0, 4.0
    _write(tmp_path / "beam_wcs.fits", beam, header)
    _write(tmp_path / "beam_bare.fits", beam, fits.Header())

    def load(beam_name, orientation=None):
        return aa.Interferometer.from_fits(
            data_path=tmp_path / "data.fits",
            noise_map_path=tmp_path / "noise_map.fits",
            uv_wavelengths_path=tmp_path / "uv_wavelengths.fits",
            real_space_mask=mask_2d_7x7,
            primary_beam_path=tmp_path / beam_name,
            transformer_class=aa.TransformerDFT,
            orientation=orientation,
        )

    # North-up WCS: flipped by default; the visibility tables are untouched.
    dataset = load("beam_wcs.fits")
    assert np.array_equal(np.asarray(dataset.primary_beam), beam[::-1])
    assert np.array_equal(np.asarray(dataset.uv_wavelengths), uv)

    with pytest.raises(aa.exc.OrientationException):
        load("beam_bare.fits")

    for name in ("beam_wcs.fits", "beam_bare.fits"):
        native = load(name, orientation="native")
        assert np.asarray(native.primary_beam).tobytes() == beam.tobytes()


# --- North-up B review: registration on resized data, unresolved data, streams, YAML snippet --------------------


def _tan_header(shape, crpix, cd2_2_sign=1.0):
    """An unrotated, east-left TAN WCS for an image of ``shape`` (ny, nx) with the given (CRPIX1, CRPIX2)."""
    deg = PIXEL_SCALE / 3600.0
    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRVAL1"] = 150.0
    header["CRVAL2"] = 2.0
    header["CRPIX1"] = float(crpix[0])
    header["CRPIX2"] = float(crpix[1])
    header["CD1_1"] = -deg
    header["CD1_2"] = 0.0
    header["CD2_1"] = 0.0
    header["CD2_2"] = cd2_2_sign * deg
    return header


def _disk_block_start(ny, nx, new_shape, rows_flipped):
    """
    The disk (row, column) of the first stored pixel of the block a centre resize to ``new_shape`` keeps, worked
    out from the window on the memory rows (flipped on load when ``rows_flipped``) independently of the library.
    """
    y0 = ny // 2 - new_shape[0] // 2
    x0 = nx // 2 - new_shape[1] // 2
    row = ny - y0 - new_shape[0] if rows_flipped else y0
    return row, x0


@pytest.mark.parametrize("cd2_2_sign", [1.0, -1.0])
@pytest.mark.parametrize(
    "shape, new_shape",
    [((9, 9), (5, 5)), ((10, 10), (6, 6)), ((10, 9), (5, 4)), ((9, 9), (11, 12))],
)
def test__review_b1__mask_on_resized_data_is_registered_against_the_kept_pixels(
    tmp_path, shape, new_shape, cd2_2_sign
):
    ny, nx = shape
    crpix = ((nx + 1) / 2.0, (ny + 1) / 2.0)
    rows_flipped = cd2_2_sign > 0

    _write(tmp_path / "data.fits", np.arange(ny * nx, dtype=float).reshape(shape), _tan_header(shape, crpix, cd2_2_sign))
    data = aa.Array2D.from_fits(file_path=tmp_path / "data.fits", pixel_scales=PIXEL_SCALE)
    assert data.header.rows_flipped is rows_flipped
    resized = data.resized_from(new_shape=new_shape)

    row, col = _disk_block_start(ny, nx, new_shape, rows_flipped)
    mask_values = np.zeros(new_shape)

    # A mask cut from the same grid as the kept pixels: accepted.
    _write(tmp_path / "cut.fits", mask_values, _tan_header(new_shape, (crpix[0] - col, crpix[1] - row), cd2_2_sign))
    aa.Mask2D.from_fits(file_path=tmp_path / "cut.fits", pixel_scales=PIXEL_SCALE, data=resized)

    # The same mask with the source's CRPIX unchanged (displaced unless nothing was cut): refused.
    if (row, col) != (0, 0):
        _write(tmp_path / "stale.fits", mask_values, _tan_header(new_shape, crpix, cd2_2_sign))
        with pytest.raises(aa.exc.OrientationException, match="away from the data"):
            aa.Mask2D.from_fits(file_path=tmp_path / "stale.fits", pixel_scales=PIXEL_SCALE, data=resized)

    # A full-size mask matching the data, resized on load to the data's new shape: accepted.
    _write(tmp_path / "full.fits", np.zeros(shape), _tan_header(shape, crpix, cd2_2_sign))
    aa.Mask2D.from_fits(
        file_path=tmp_path / "full.fits",
        pixel_scales=PIXEL_SCALE,
        data=resized,
        resized_mask_shape=new_shape,
    )

    # A full-size mask one pixel off, resized on load: refused.
    _write(tmp_path / "full_off.fits", np.zeros(shape), _tan_header(shape, (crpix[0] + 1.0, crpix[1]), cd2_2_sign))
    with pytest.raises(aa.exc.OrientationException, match="away from the data"):
        aa.Mask2D.from_fits(
            file_path=tmp_path / "full_off.fits",
            pixel_scales=PIXEL_SCALE,
            data=resized,
            resized_mask_shape=new_shape,
        )


def test__review_b1__review_case__9x9_cropped_to_5x5(tmp_path):
    """The reviewer's case: a north-up 9x9 TAN image at CRPIX (5, 5), centre-cropped to 5x5."""
    _write(tmp_path / "data.fits", np.ones((9, 9)), _tan_header((9, 9), (5, 5)))
    data = aa.Array2D.from_fits(file_path=tmp_path / "data.fits", pixel_scales=PIXEL_SCALE)
    resized = data.resized_from(new_shape=(5, 5))

    _write(tmp_path / "displaced.fits", np.zeros((5, 5)), _tan_header((5, 5), (5, 5)))
    with pytest.raises(aa.exc.OrientationException, match="away from the data"):
        aa.Mask2D.from_fits(file_path=tmp_path / "displaced.fits", pixel_scales=PIXEL_SCALE, data=resized)

    _write(tmp_path / "centred.fits", np.zeros((5, 5)), _tan_header((5, 5), (3, 3)))
    aa.Mask2D.from_fits(file_path=tmp_path / "centred.fits", pixel_scales=PIXEL_SCALE, data=resized)

    # A companion array is checked the same way.
    with pytest.raises(aa.exc.OrientationException, match="away from the data"):
        aa.Array2D.from_fits(file_path=tmp_path / "displaced.fits", pixel_scales=PIXEL_SCALE, data=resized)
    aa.Array2D.from_fits(file_path=tmp_path / "centred.fits", pixel_scales=PIXEL_SCALE, data=resized)


def test__review_b1__unrecorded_crop_is_refused_as_stale(tmp_path):
    _write(tmp_path / "data.fits", np.ones((9, 9)), _tan_header((9, 9), (5, 5)))
    data = aa.Array2D.from_fits(file_path=tmp_path / "data.fits", pixel_scales=PIXEL_SCALE)

    # Rebuilt at another shape with the source header, but no record of where it was cut.
    stale = aa.Array2D.no_mask(
        values=np.asarray(data.native.array)[2:7, 2:7], pixel_scales=PIXEL_SCALE, header=data.header
    )

    _write(tmp_path / "centred.fits", np.zeros((5, 5)), _tan_header((5, 5), (3, 3)))
    with pytest.raises(aa.exc.OrientationException, match="was not recorded"):
        aa.Mask2D.from_fits(file_path=tmp_path / "centred.fits", pixel_scales=PIXEL_SCALE, data=stale)


def _psf_with_off_centre_wing():
    psf = np.full((5, 5), 0.01)
    psf[2, 2] = 1.0
    psf[3, 1] = 0.5  # one row above and one column left of the peak on disk: not symmetric under a row flip
    return psf


def test__review_b2__own_wcs_psf_with_native_data_is_refused(north_up_files, tmp_path):
    path, _, _, _, _ = north_up_files
    psf = _psf_with_off_centre_wing()
    _write(tmp_path / "psf_wcs.fits", psf, _tan_header((5, 5), (3, 3)))

    data = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="native")
    assert data.header.sky_frame == "unknown"

    with pytest.raises(aa.exc.OrientationException, match="never resolved"):
        aa.Convolver.from_fits(file_path=tmp_path / "psf_wcs.fits", hdu=0, pixel_scales=PIXEL_SCALE, data=data)

    with pytest.raises(aa.exc.OrientationException, match="never resolved"):
        aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, data=data)

    # The guidance works: native for both keeps the wing where it is stored, as the data is.
    kernel = aa.Convolver.from_fits(
        file_path=tmp_path / "psf_wcs.fits", hdu=0, pixel_scales=PIXEL_SCALE, orientation="native"
    )
    assert np.array_equal(np.asarray(kernel.kernel.native.array), psf)


def test__review_b2__imaging_refuses_native_data_with_a_flipped_psf(north_up_files, tmp_path):
    path, _, _, _, _ = north_up_files
    psf = _psf_with_off_centre_wing()
    _write(tmp_path / "psf_wcs.fits", psf, _tan_header((5, 5), (3, 3)))

    data = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE, orientation="native")
    noise_map = aa.Array2D.from_fits(
        file_path=path / "noise_map.fits", pixel_scales=PIXEL_SCALE, orientation="native"
    )

    flipped_psf = aa.Convolver.from_fits(file_path=tmp_path / "psf_wcs.fits", hdu=0, pixel_scales=PIXEL_SCALE)
    assert np.array_equal(np.asarray(flipped_psf.kernel.native.array), psf[::-1])

    with pytest.raises(aa.exc.OrientationException, match="mirrored"):
        aa.Imaging(data=data, noise_map=noise_map, psf=flipped_psf)

    native_psf = aa.Convolver.from_fits(
        file_path=tmp_path / "psf_wcs.fits", hdu=0, pixel_scales=PIXEL_SCALE, orientation="native"
    )
    dataset = aa.Imaging(data=data, noise_map=noise_map, psf=native_psf)
    kernel = np.asarray(dataset.psf.kernel.native.array)
    assert kernel / kernel.sum() == pytest.approx(psf / psf.sum())


def test__review_b4__primary_beam_reads_from_a_one_shot_stream(tmp_path, mask_2d_7x7):
    import io

    beam = np.arange(49, dtype=float).reshape(7, 7) + 1.0
    _write(tmp_path / "data.fits", np.ones((7, 2)), fits.Header())
    _write(tmp_path / "noise_map.fits", np.ones((7, 2)), fits.Header())
    _write(tmp_path / "uv_wavelengths.fits", np.ones((7, 2)) * 1.0e4, fits.Header())

    header = _tan_header((7, 7), (4, 4))

    def stream(values, hdr):
        buffer = io.BytesIO()
        fits.PrimaryHDU(values, header=hdr).writeto(buffer)
        buffer.seek(0)
        return buffer

    def load(beam_stream, orientation=None):
        return aa.Interferometer.from_fits(
            data_path=tmp_path / "data.fits",
            noise_map_path=tmp_path / "noise_map.fits",
            uv_wavelengths_path=tmp_path / "uv_wavelengths.fits",
            real_space_mask=mask_2d_7x7,
            primary_beam_path=beam_stream,
            transformer_class=aa.TransformerDFT,
            orientation=orientation,
        )

    default = load(stream(beam, header))
    assert np.array_equal(np.asarray(default.primary_beam), beam[::-1])

    native = load(stream(beam, header), orientation="native")
    assert np.asarray(native.primary_beam).tobytes() == beam.tobytes()


def test__review_b5__suggested_config_line_is_valid_yaml(north_up_files, tmp_path, monkeypatch):
    import re

    import yaml

    path = _bare_files(north_up_files[0] / "bare")

    with pytest.raises(aa.exc.OrientationException) as e:
        aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE)

    snippets = re.findall(r"`(fits:[^`]*)`", str(e.value))
    assert snippets

    for snippet in snippets:
        assert yaml.safe_load(snippet) == {"fits": {"default_orientation": "native"}}

    # Pasted into a workspace's general.yaml, it makes every load native.
    from autonerves import conf

    config_path = tmp_path / "config_snippet"
    config_path.mkdir()
    (config_path / "general.yaml").write_text(snippets[0] + "\n")
    monkeypatch.setattr(conf.instance, "configs", list(conf.instance.configs))
    conf.instance.push(new_path=str(config_path))

    array = aa.Array2D.from_fits(file_path=path / "data.fits", pixel_scales=PIXEL_SCALE)
    assert np.array_equal(np.asarray(array.native.array), fits.getdata(path / "data.fits"))


def test__review_b_extra__wcs_less_array_following_stamped_data_keeps_the_card(north_up_files, tmp_path):
    path, _, _, _, mask = north_up_files

    stamped_header = fits.Header()
    stamped_header["PYROWS"] = "NATIVE"
    _write(tmp_path / "stamped.fits", fits.getdata(path / "data.fits"), stamped_header)
    _write(tmp_path / "bare.fits", mask, fits.Header())

    stamped_data = aa.Array2D.from_fits(file_path=tmp_path / "stamped.fits", pixel_scales=PIXEL_SCALE)
    follower = aa.Array2D.from_fits(file_path=tmp_path / "bare.fits", pixel_scales=PIXEL_SCALE, data=stamped_data)

    assert follower.header.rows_native is True
    assert orientation_util.rows_native_from(follower) is True

    aa.output_to_fits(values=follower.native, file_path=tmp_path / "copy.fits")
    assert _has_card(tmp_path / "copy.fits")

    reloaded = aa.Array2D.from_fits(file_path=tmp_path / "copy.fits", pixel_scales=PIXEL_SCALE)
    assert np.array_equal(np.asarray(reloaded.native.array), mask)
