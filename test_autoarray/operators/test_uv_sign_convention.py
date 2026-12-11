"""
Known-answer tests of the interferometer sky orientation (PyAutoArray #735).

`uv_wavelengths` follow the MeasurementSet convention, for which the visibilities of a point of
unit flux at sky offset `(dRA, dDec)` (east and north positive) are

    V(u, v) = exp(+2 pi i (u dRA + v dDec)).

PyAutoArray draws images north-up and east-left, so the point must land at `x = -dRA`,
`y = +dDec` in every path that turns baselines into a phase. Each test below writes the
visibilities of a point south-east of the phase centre (dRA = +2", dDec = -1.4") by hand from the
formula above, never through the library's own forward transform, and checks that the image or
reconstruction peaks at `(y, x) = (-1.4", -2.0")`. A round trip through the library would pass with
either sign of `v`; these tests do not.

The test design and the convention follow `tests/test_sky_orientation.py` of HRSAstro's pyuvimage
(`uvdata.V_SIGN`), where Hannah settled the sign against CASA `tclean` on real ALMA data.
"""

import numpy as np
import pytest

import autoarray as aa
from autoarray.operators import transformer_util
from autoarray.inversion.inversion.interferometer import (
    inversion_interferometer_util,
)

ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)

D_RA = 2.0  # arcsec, east positive
D_DEC = -1.4  # arcsec, north positive

EXPECTED_Y = D_DEC
EXPECTED_X = -D_RA


def _uv_disc_from(n_visibilities=600, radius=2.0e5, seed=1):
    """
    A filled disc of baselines (in wavelengths) of radius `radius`, giving a dirty beam of
    ~0.5" FWHM.
    """
    rng = np.random.default_rng(seed=seed)

    r = radius * np.sqrt(rng.uniform(size=n_visibilities))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_visibilities)

    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)


def _ms_visibilities_from(uv_wavelengths):
    """
    The MeasurementSet-convention visibilities of a unit point at `(D_RA, D_DEC)`, by hand.
    """
    phase = (
        2.0
        * np.pi
        * (
            uv_wavelengths[:, 0] * D_RA * ARCSEC_TO_RAD
            + uv_wavelengths[:, 1] * D_DEC * ARCSEC_TO_RAD
        )
    )

    return np.exp(1j * phase)


def _mask_from():
    return aa.Mask2D.circular(shape_native=(30, 30), pixel_scales=0.25, radius=3.2)


def _assert_peak_at_expected(values_slim, grid_slim, tolerance=0.2):
    peak = int(np.argmax(np.asarray(values_slim)))
    y, x = np.asarray(grid_slim)[peak]

    assert y == pytest.approx(EXPECTED_Y, abs=tolerance), (y, x)
    assert x == pytest.approx(EXPECTED_X, abs=tolerance), (y, x)


def _dataset_from(transformer_class=aa.TransformerDFT):
    uv_wavelengths = _uv_disc_from()
    visibilities = _ms_visibilities_from(uv_wavelengths)

    return aa.Interferometer(
        data=aa.Visibilities(visibilities=visibilities),
        noise_map=aa.VisibilitiesNoiseMap(
            visibilities=np.full(visibilities.shape[0], 1.0 + 1.0j)
        ),
        uv_wavelengths=uv_wavelengths,
        real_space_mask=_mask_from(),
        transformer_class=transformer_class,
    )


def test__uv_wavelengths_sky_frame_from__negates_v_only():
    uv_wavelengths = np.array([[1.0, 2.0], [-3.0, -4.0]])

    uv_sky = transformer_util.uv_wavelengths_sky_frame_from(uv_wavelengths)

    assert uv_sky == pytest.approx(np.array([[1.0, -2.0], [-3.0, 4.0]]))
    assert uv_wavelengths == pytest.approx(np.array([[1.0, 2.0], [-3.0, -4.0]]))


@pytest.mark.parametrize("transformer_class", [aa.TransformerDFT, aa.TransformerNUFFT])
def test__dirty_image__point_south_east_lands_south_east(transformer_class):
    mask = _mask_from()
    uv_wavelengths = _uv_disc_from()

    transformer = transformer_class(uv_wavelengths=uv_wavelengths, real_space_mask=mask)

    dirty_image = transformer.image_from(
        visibilities=aa.Visibilities(visibilities=_ms_visibilities_from(uv_wavelengths))
    )

    _assert_peak_at_expected(dirty_image.slim, dirty_image.mask.derive_grid.unmasked)


@pytest.mark.parametrize("transformer_class", [aa.TransformerDFT, aa.TransformerNUFFT])
def test__forward_transform__matches_ms_convention(transformer_class):
    """
    A unit point placed on the pixel at `(y, x) = (-1.5", -2.0")` (the pixel grid nearest the
    test point) must give the hand-written MeasurementSet visibilities of a point at
    `(dRA, dDec) = (+2.0", -1.5")`.
    """
    mask = aa.Mask2D.all_false(shape_native=(16, 16), pixel_scales=0.25)
    uv_wavelengths = _uv_disc_from(n_visibilities=50)

    grid = np.asarray(mask.derive_grid.unmasked)
    image_slim = np.zeros(grid.shape[0])
    index = int(np.argmin((grid[:, 0] + 1.5) ** 2 + (grid[:, 1] + 2.0) ** 2))
    image_slim[index] = 1.0
    y_pix, x_pix = grid[index]

    transformer = transformer_class(uv_wavelengths=uv_wavelengths, real_space_mask=mask)

    visibilities = transformer.visibilities_from(
        image=aa.Array2D(values=image_slim, mask=mask)
    )

    d_ra = -x_pix * ARCSEC_TO_RAD
    d_dec = y_pix * ARCSEC_TO_RAD
    expected = np.exp(
        2j * np.pi * (uv_wavelengths[:, 0] * d_ra + uv_wavelengths[:, 1] * d_dec)
    )

    assert np.asarray(visibilities) == pytest.approx(expected, abs=1.0e-6)


def test__chunked_dft__adjoint_of_transformed_mapping_matrix_peaks_south_east():
    mask = _mask_from()
    uv_wavelengths = _uv_disc_from()
    grid_radians = np.asarray(mask.derive_grid.unmasked) * ARCSEC_TO_RAD

    transformed = transformer_util.transformed_mapping_matrix_from(
        mapping_matrix=np.eye(grid_radians.shape[0]),
        grid_radians=grid_radians,
        uv_wavelengths=uv_wavelengths,
        chunk_size=128,
    )

    dirty_image = np.real(
        np.conj(transformed).T @ _ms_visibilities_from(uv_wavelengths)
    )

    _assert_peak_at_expected(dirty_image, mask.derive_grid.unmasked)


@pytest.mark.parametrize("method", ["nufft", "numpy"])
def test__sparse_operator__dirty_image_peaks_south_east(method):
    """
    The w-tilde / sparse path's cached dirty image `D = Re(F^H W d)` peaks at the point.
    """
    dataset = _dataset_from()

    dataset_sparse = dataset.apply_sparse_operator(use_jax=False, method=method)

    _assert_peak_at_expected(
        dataset_sparse.sparse_operator.dirty_image,
        dataset.real_space_mask.derive_grid.unmasked,
    )


def _w_tilde_by_hand(uv_wavelengths, dy, dx):
    """
    `W~(dy, dx) = sum_k cos(2 pi (u_k dx - v_k dy))` for unit weights, written by hand from the
    MeasurementSet baselines: the image grid's frame is `(u, -v)`.
    """
    return np.sum(
        np.cos(2.0 * np.pi * (uv_wavelengths[:, 0] * dx - uv_wavelengths[:, 1] * dy))
    )


@pytest.mark.parametrize("method", ["nufft", "numpy", "jax"])
def test__precision_operator__matches_ms_frame_by_hand(method):
    """
    The precision operator `W~` pairs with the transforms only if it is built in the same frame.
    Its entry for a lag of one row and two columns (`dy = -pixel`, `dx = +2 pixel`) is not
    symmetric under `v -> -v`, so this pins the frame.
    """
    if method == "jax":
        pytest.importorskip("jax")

    mask = _mask_from()
    uv_wavelengths = _uv_disc_from(n_visibilities=200)

    kernel = inversion_interferometer_util.nufft_precision_operator_from(
        noise_map_real=np.ones(uv_wavelengths.shape[0]),
        uv_wavelengths=uv_wavelengths,
        shape_masked_pixels_2d=mask.shape_native_masked_pixels,
        grid_radians_2d=mask.derive_grid.all_false.in_radians.native.array,
        method=method,
    )

    pixel = 0.25 * ARCSEC_TO_RAD

    expected = _w_tilde_by_hand(uv_wavelengths, dy=-pixel, dx=2.0 * pixel)
    old_frame = _w_tilde_by_hand(uv_wavelengths, dy=pixel, dx=2.0 * pixel)

    assert abs(expected - old_frame) > 1.0e-2 * abs(expected)
    assert np.asarray(kernel)[1, 2] == pytest.approx(expected, rel=1.0e-6)


def _chunks_from(uv_wavelengths):
    visibilities = _ms_visibilities_from(uv_wavelengths)

    return [
        (
            uv_wavelengths,
            visibilities,
            np.full(visibilities.shape[0], 1.0 + 1.0j),
        )
    ]


def test__sparse_terms_from_chunks__phase_centre_on_the_point_moves_it_to_the_origin():
    """
    With `phase_centre` on the point's image position, the shifted visibilities' dirty image
    peaks at the origin: the shift is applied in the same frame as the transforms.
    """
    mask = _mask_from()
    uv_wavelengths = _uv_disc_from()

    terms = inversion_interferometer_util.sparse_terms_from_chunks(
        _chunks_from(uv_wavelengths),
        real_space_mask=mask,
        transformer_class=aa.TransformerNUFFT,
        phase_centre=(EXPECTED_Y, EXPECTED_X),
    )

    dirty_image = aa.Array2D(values=terms.dirty_image_native, mask=mask).slim

    peak = int(np.argmax(np.asarray(dirty_image)))
    y, x = np.asarray(mask.derive_grid.unmasked)[peak]

    assert y == pytest.approx(0.0, abs=0.2)
    assert x == pytest.approx(0.0, abs=0.2)


def test__sparse_terms_from_chunks__fine_dirty_image_peaks_south_east():
    """
    The oversampled fine dirty image (`oversample=q`, centred, native orientation) peaks at the
    point.
    """
    mask = _mask_from()
    uv_wavelengths = _uv_disc_from()
    q = 2

    terms = inversion_interferometer_util.sparse_terms_from_chunks(
        _chunks_from(uv_wavelengths),
        real_space_mask=mask,
        transformer_class=aa.TransformerNUFFT,
        oversample=q,
    )

    n_y, n_x = mask.shape_native
    fine_pixel = 0.25 / q

    row, col = np.unravel_index(
        int(np.argmax(terms.dirty_image_fine)), terms.dirty_image_fine.shape
    )

    y = -(row - n_y * q) * fine_pixel
    x = (col - n_x * q) * fine_pixel

    assert y == pytest.approx(EXPECTED_Y, abs=0.15)
    assert x == pytest.approx(EXPECTED_X, abs=0.15)


def test__dft__jax_dirty_image_peaks_south_east():
    jnp = pytest.importorskip("jax.numpy")

    mask = _mask_from()
    uv_wavelengths = _uv_disc_from()
    grid_radians = np.asarray(mask.derive_grid.unmasked) * ARCSEC_TO_RAD
    visibilities = _ms_visibilities_from(uv_wavelengths)

    dirty_image = transformer_util.image_direct_from(
        visibilities=jnp.asarray(
            np.stack([visibilities.real, visibilities.imag], axis=1)
        ),
        grid_radians=jnp.asarray(grid_radians),
        uv_wavelengths=jnp.asarray(uv_wavelengths),
        xp=jnp,
    )

    _assert_peak_at_expected(np.asarray(dirty_image), mask.derive_grid.unmasked)


def _reconstruction_peak_from(dataset, route):
    mask = dataset.real_space_mask

    grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=1)
    shape = (16, 16)

    mesh = aa.mesh.RectangularUniform(shape=shape)

    from autoarray.inversion.mesh.mesh.rectangular_rtu_adapt_density import (
        overlay_grid_from,
    )

    interpolator = mesh.interpolator_from(
        source_plane_data_grid=grid,
        source_plane_mesh_grid=aa.Grid2DIrregular(
            overlay_grid_from(shape_native=shape, grid=grid.over_sampled)
        ),
        adapt_data=aa.Array2D.ones(shape, pixel_scales=0.1),
    )

    mapper = aa.Mapper(
        interpolator=interpolator,
        regularization=aa.reg.MaternSparse(coefficient=1.0e-3, scale=0.5),
    )

    inversion = aa.Inversion(
        dataset=dataset,
        linear_obj_list=[mapper],
        settings=aa.Settings(
            interferometer_route=route,
            use_positive_only_solver=False,
            use_edge_zeroed_pixels=False,
        ),
    )

    reconstruction = np.asarray(inversion.reconstruction)

    # The reconstruction drawn back onto the image pixels (`M s`): the source plane is the image
    # plane here, so its peak is the point's sky position.
    image = np.asarray(mapper.mapping_matrix) @ reconstruction

    return image, mask.derive_grid.unmasked


@pytest.mark.parametrize(
    "transformer_class, sparse, route",
    [
        (aa.TransformerDFT, False, None),
        (aa.TransformerNUFFT, False, None),
        (aa.TransformerDFT, True, "fft"),
        (aa.TransformerNUFFT, True, "fft"),
        (aa.TransformerDFT, True, "numba"),
        (aa.TransformerDFT, True, "matrix_free"),
    ],
)
def test__inversion__reconstructed_point_lands_south_east(
    transformer_class, sparse, route
):
    dataset = _dataset_from(transformer_class=transformer_class)

    if sparse:
        dataset = dataset.apply_sparse_operator(use_jax=False)

    image, grid = _reconstruction_peak_from(dataset=dataset, route=route)

    _assert_peak_at_expected(image, grid, tolerance=0.45)


@pytest.mark.parametrize("transformer_class", [aa.TransformerDFT, aa.TransformerNUFFT])
def test__dirty_image__jax__point_south_east_lands_south_east(transformer_class):
    jnp = pytest.importorskip("jax.numpy")

    if transformer_class is aa.TransformerNUFFT:
        pytest.importorskip("nufftax")

    mask = _mask_from()
    uv_wavelengths = _uv_disc_from()

    transformer = transformer_class(uv_wavelengths=uv_wavelengths, real_space_mask=mask)

    dirty_image = transformer.image_from(
        visibilities=aa.Visibilities(
            visibilities=_ms_visibilities_from(uv_wavelengths)
        ),
        xp=jnp,
    )

    _assert_peak_at_expected(
        np.asarray(dirty_image.slim.array), mask.derive_grid.unmasked
    )
