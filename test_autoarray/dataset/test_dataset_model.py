import numpy as np
import pytest

import autoarray as aa

# A skewed, anisotropic linear map with a small rotation, far from symmetric so its transpose is a different map.
SKEWED_MAP = ((1.08, 0.21), (-0.04, 0.93))


def _grids_of(dataset):
    return {
        "lp": dataset.grids.lp,
        "pixelization": dataset.grids.pixelization,
        "blurring": dataset.grids.blurring,
    }


@pytest.mark.parametrize("name", ["lp", "pixelization", "blurring"])
def test__transformed_grid_from__no_linear_map__bit_identical_to_subtracted_and_rotated_from(
    masked_imaging_7x7, name
):
    grid = _grids_of(masked_imaging_7x7)[name]

    dataset_model = aa.DatasetModel(grid_offset=(0.37, -0.81), grid_rotation_angle=23.5)

    transformed = dataset_model.transformed_grid_from(grid=grid)
    expected = grid.subtracted_and_rotated_from(offset=(0.37, -0.81), angle=23.5)

    assert np.array_equal(transformed.array, expected.array)
    assert np.array_equal(transformed.over_sampled.array, expected.over_sampled.array)
    assert transformed.mask.origin == expected.mask.origin


def test__transformed_grid_from__none_grid__returns_none():
    assert aa.DatasetModel().transformed_grid_from(grid=None) is None


def test__fit_dataset_grids__no_linear_map__bit_identical_to_subtracted_and_rotated_from(
    masked_imaging_7x7, model_image_7x7
):
    fit = aa.m.MockFitImaging(
        dataset=masked_imaging_7x7,
        model_data=model_image_7x7,
        dataset_model=aa.DatasetModel(grid_offset=(1.0, 2.0), grid_rotation_angle=30.0),
    )

    for name, grid in _grids_of(masked_imaging_7x7).items():
        expected = grid.subtracted_and_rotated_from(offset=(1.0, 2.0), angle=30.0)
        assert np.array_equal(getattr(fit.grids, name).array, expected.array)
        assert np.array_equal(
            getattr(fit.grids, name).over_sampled.array, expected.over_sampled.array
        )


def test__transformed_grid_from__linear_map__applied_after_offset_and_before_rotation(
    masked_imaging_7x7,
):
    grid = masked_imaging_7x7.grids.lp

    offset = (0.2, -0.3)
    angle = 17.0

    dataset_model = aa.DatasetModel(
        grid_offset=offset, grid_rotation_angle=angle, grid_linear_map=SKEWED_MAP
    )

    theta = np.deg2rad(angle)
    rotation = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    full_map = rotation @ np.array(SKEWED_MAP)

    def expected_from(points):
        return (points - np.array(offset)) @ full_map.T

    transformed = dataset_model.transformed_grid_from(grid=grid)

    assert transformed.array == pytest.approx(expected_from(grid.array), abs=1.0e-12)
    assert transformed.over_sampled.array == pytest.approx(
        expected_from(grid.over_sampled.array), abs=1.0e-12
    )

    irregular = aa.Grid2DIrregular(values=[(1.0, 2.0), (-0.5, 0.25)])
    transformed_irregular = dataset_model.transformed_grid_from(grid=irregular)

    assert transformed_irregular.array == pytest.approx(
        expected_from(irregular.array), abs=1.0e-12
    )


def test__transformed_grid_from__identity_linear_map__matches_no_linear_map(
    masked_imaging_7x7,
):
    grid = masked_imaging_7x7.grids.lp

    with_identity = aa.DatasetModel(
        grid_offset=(0.1, 0.2),
        grid_rotation_angle=10.0,
        grid_linear_map=np.eye(2),
    ).transformed_grid_from(grid=grid)

    without = aa.DatasetModel(
        grid_offset=(0.1, 0.2), grid_rotation_angle=10.0
    ).transformed_grid_from(grid=grid)

    assert with_identity.array == pytest.approx(without.array, abs=1.0e-14)


def test__transformed_grid_from__flip__det_negative_mirrors_y(masked_imaging_7x7):
    grid = masked_imaging_7x7.grids.lp

    flip = ((-1.0, 0.0), (0.0, 1.0))

    assert np.linalg.det(np.array(flip)) < 0.0

    transformed = aa.DatasetModel(
        grid_offset=(0.5, 0.25), grid_linear_map=flip
    ).transformed_grid_from(grid=grid)

    assert transformed.array[:, 0] == pytest.approx(-(grid.array[:, 0] - 0.5), abs=1.0e-14)
    assert transformed.array[:, 1] == pytest.approx(grid.array[:, 1] - 0.25, abs=1.0e-14)


def test__transformed_grid_from__jax_matches_numpy(masked_imaging_7x7):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    grid = masked_imaging_7x7.grids.lp

    dataset_model = aa.DatasetModel(
        grid_offset=(0.2, -0.3), grid_rotation_angle=17.0, grid_linear_map=SKEWED_MAP
    )

    numpy_grid = dataset_model.transformed_grid_from(grid=grid, xp=np)
    jax_grid = dataset_model.transformed_grid_from(grid=grid, xp=jnp)

    assert np.asarray(jax_grid.array) == pytest.approx(numpy_grid.array, abs=1.0e-12)
    assert np.asarray(jax_grid.over_sampled.array) == pytest.approx(
        numpy_grid.over_sampled.array, abs=1.0e-12
    )

    # A fixed map is a trace-time constant: under jit the grid comes out concrete.
    def concrete_grid(_):
        transformed = dataset_model.transformed_grid_from(grid=grid, xp=jnp)
        assert not isinstance(transformed.array, jax.core.Tracer)
        return transformed.array

    jit_grid = jax.jit(concrete_grid)(0.0)
    assert np.asarray(jit_grid) == pytest.approx(numpy_grid.array, abs=1.0e-12)

    # A traced map still gives the same numbers on the staged path.
    def traced_grid(linear_map):
        return aa.DatasetModel(
            grid_offset=(0.2, -0.3), grid_rotation_angle=17.0, grid_linear_map=linear_map
        ).transformed_grid_from(grid=grid, xp=jnp).array

    traced = jax.jit(traced_grid)(jnp.array(SKEWED_MAP))
    assert np.asarray(traced) == pytest.approx(numpy_grid.array, abs=1.0e-12)


def test__pytree_registration__round_trips_new_fields():
    jax = pytest.importorskip("jax")
    from autoarray.abstract_ndarray import register_instance_pytree

    register_instance_pytree(aa.DatasetModel)

    dataset_model = aa.DatasetModel(
        background_sky_level=0.5,
        grid_offset=(0.1, -0.2),
        grid_rotation_angle=3.0,
        grid_linear_map=SKEWED_MAP,
        flux_scale=1.3,
    )

    leaves, treedef = jax.tree_util.tree_flatten(dataset_model)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert isinstance(rebuilt, aa.DatasetModel)
    assert rebuilt.grid_linear_map == SKEWED_MAP
    assert rebuilt.flux_scale == 1.3
    assert rebuilt.grid_offset == (0.1, -0.2)
    assert rebuilt.grid_rotation_angle == 3.0
    assert rebuilt.background_sky_level == 0.5

    default = aa.DatasetModel()
    leaves, treedef = jax.tree_util.tree_flatten(default)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert rebuilt.grid_linear_map is None
    assert rebuilt.flux_scale == 1.0


def test__defaults():
    dataset_model = aa.DatasetModel()

    assert dataset_model.grid_linear_map is None
    assert dataset_model.flux_scale == 1.0


# __from_wcs vs astropy__


def _cd_matrix_arcsec(roll_deg, scale_x, scale_y, skew, flip):
    """
    A pixel-to-(east, north) matrix [[east/dx, east/dy], [north/dx, north/dy]] in arcsec per pixel: east-left
    columns of `scale_x`, rows of `scale_y` sheared by `skew`, rotated by `roll_deg`, and the rows mirrored when
    `flip`.
    """
    unrotated = np.array([[-scale_x, skew * scale_y], [0.0, scale_y]])

    if flip:
        unrotated[:, 1] *= -1.0

    roll = np.deg2rad(roll_deg)
    rotation = np.array([[np.cos(roll), -np.sin(roll)], [np.sin(roll), np.cos(roll)]])

    return rotation @ unrotated


def _tangent_plane_arcsec(ra, dec, ra_0, dec_0):
    """Gnomonic (east, north) offsets of (ra, dec) about (ra_0, dec_0), all in degrees, in arcsec."""
    ra, dec, ra_0, dec_0 = map(np.deg2rad, (ra, dec, ra_0, dec_0))

    cos_c = np.sin(dec_0) * np.sin(dec) + np.cos(dec_0) * np.cos(dec) * np.cos(ra - ra_0)
    east = np.cos(dec) * np.sin(ra - ra_0) / cos_c
    north = (
        np.cos(dec_0) * np.sin(dec) - np.sin(dec_0) * np.cos(dec) * np.cos(ra - ra_0)
    ) / cos_c

    return np.rad2deg(east) * 3600.0, np.rad2deg(north) * 3600.0


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("rows_flipped", [False, True])
@pytest.mark.parametrize("pixel_scales", [(0.1, 0.1), (0.1, 0.12)])
def test__from_wcs__matches_astropy_wcs_on_cutout_corners(flip, rows_flipped, pixel_scales):
    wcs_module = pytest.importorskip("astropy.wcs")

    shape_native = (101, 100)
    target_pixel = (52.3, 47.8)

    jacobian = _cd_matrix_arcsec(
        roll_deg=37.0, scale_x=0.1, scale_y=0.103, skew=0.02, flip=flip
    )

    assert (np.linalg.det(jacobian) > 0.0) == flip

    wcs = wcs_module.WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.1, 2.2]
    wcs.wcs.crpix = [target_pixel[0] + 1.0, target_pixel[1] + 1.0]
    wcs.wcs.cd = jacobian / 3600.0
    wcs.pixel_shape = (shape_native[1], shape_native[0])

    dataset_model = aa.DatasetModel.from_wcs(
        jacobian_arcsec_per_px=jacobian,
        target_pixel=target_pixel,
        shape_native=shape_native,
        pixel_scales=pixel_scales,
        rows_flipped=rows_flipped,
    )

    grid = aa.Grid2D.uniform(
        shape_native=shape_native, pixel_scales=pixel_scales, over_sample_size=1
    )

    transformed = dataset_model.transformed_grid_from(grid=grid).native

    ra_0, dec_0 = wcs.wcs_pix2world([target_pixel], 0)[0]

    for row in (0, shape_native[0] - 1):
        for column in (0, shape_native[1] - 1):
            fits_y = shape_native[0] - 1 - row if rows_flipped else row
            ra, dec = wcs.wcs_pix2world([[column, fits_y]], 0)[0]
            east, north = _tangent_plane_arcsec(ra, dec, ra_0, dec_0)

            assert np.asarray(transformed[row, column]) == pytest.approx(
                (north, -east), abs=1.0e-6
            )


def test__from_wcs__offset_is_target_in_native_grid():
    dataset_model = aa.DatasetModel.from_wcs(
        jacobian_arcsec_per_px=((-0.1, 0.0), (0.0, 0.1)),
        target_pixel=(4.0, 1.0),
        shape_native=(5, 7),
        pixel_scales=0.1,
    )

    grid = aa.Grid2D.uniform(shape_native=(5, 7), pixel_scales=0.1, over_sample_size=1)

    # target_pixel (x, y) = (4, 1) is native row 1, column 4.
    assert dataset_model.grid_offset == pytest.approx(tuple(grid.native[1, 4]), abs=1.0e-12)
    # An unrotated, east-left, north-up frame with square pixels on a native-order load (FITS row 0 at the top,
    # so +y is south) needs only the y-flip back to north up.
    assert np.array(dataset_model.grid_linear_map) == pytest.approx(
        np.array([[-1.0, 0.0], [0.0, 1.0]]), abs=1.0e-12
    )


# __True model through FitImaging__


class _GaussianFitImaging(aa.FitImaging):
    """A `FitImaging` whose model image is an elliptical Gaussian in the reference frame, on the fit's grids."""

    def __init__(self, dataset, dataset_model, light):
        super().__init__(dataset=dataset, dataset_model=dataset_model)
        self._light = light

    @property
    def model_data(self):
        return aa.Array2D(values=self._light(self.grids.lp.array), mask=self.dataset.mask)


def _elliptical_gaussian(points):
    y, x = points[:, 0], points[:, 1]
    yr = 0.8 * y + 0.6 * x
    xr = -0.6 * y + 0.8 * x
    return 10.0 * np.exp(-0.5 * ((yr / 0.25) ** 2 + ((xr - 0.15) / 0.6) ** 2))


def test__fit_imaging__true_skewed_anisotropic_map_fits__transposed_map_does_not():
    shape_native = (41, 41)
    pixel_scales = (0.05, 0.05)

    linear_map = np.array(((1.3, 0.35), (-0.1, 0.8)))
    offset = (0.07, -0.04)
    sigma = 0.1

    true_model = aa.DatasetModel(grid_offset=offset, grid_linear_map=linear_map)

    grid = aa.Grid2D.uniform(
        shape_native=shape_native, pixel_scales=pixel_scales, over_sample_size=1
    )
    image = _elliptical_gaussian(true_model.transformed_grid_from(grid=grid).array)

    noise = np.random.default_rng(seed=1).normal(scale=sigma, size=image.shape)

    mask = aa.Mask2D.all_false(shape_native=shape_native, pixel_scales=pixel_scales)

    dataset = aa.Imaging(
        data=aa.Array2D(values=image + noise, mask=mask),
        noise_map=aa.Array2D(values=np.full(image.shape, sigma), mask=mask),
        over_sample_size_lp=1,
        over_sample_size_pixelization=1,
    )

    total_pixels = image.shape[0]

    fit_true = _GaussianFitImaging(
        dataset=dataset, dataset_model=true_model, light=_elliptical_gaussian
    )
    fit_transposed = _GaussianFitImaging(
        dataset=dataset,
        dataset_model=aa.DatasetModel(grid_offset=offset, grid_linear_map=linear_map.T),
        light=_elliptical_gaussian,
    )

    assert 0.9 <= fit_true.chi_squared / total_pixels <= 1.1
    assert fit_transposed.chi_squared / total_pixels > 1.5


@pytest.mark.parametrize(
    "grid_linear_map", [None, ((-1.0, 0.0), (0.0, 1.0)), ((1.3, 0.35), (-0.1, 0.8))]
)
def test__coordinates_in_dataset_frame_from__inverse_of_transformed_grid(grid_linear_map):
    dataset_model = aa.DatasetModel(
        grid_offset=(0.5, -0.3), grid_rotation_angle=25.0, grid_linear_map=grid_linear_map
    )
    coordinates = np.random.default_rng(1).normal(size=(4, 3, 2))
    transformed = dataset_model.transformed_grid_from(
        aa.Grid2DIrregular(coordinates.reshape(-1, 2))
    )

    # The offset is where the origin of the reference frame is in the dataset.
    assert dataset_model.coordinates_in_dataset_frame_from([[0.0, 0.0]])[
        0
    ] == pytest.approx((0.5, -0.3))
    assert dataset_model.coordinates_in_dataset_frame_from(
        transformed.array.reshape(4, 3, 2)
    ) == pytest.approx(coordinates)
    assert dataset_model.coordinates_in_dataset_frame_from(transformed) == pytest.approx(
        coordinates.reshape(-1, 2)
    )


def test__coordinates_in_dataset_frame_from__no_transform__values_unchanged():
    coordinates = np.random.default_rng(1).normal(size=(5, 2))

    for grid_linear_map in (None, np.eye(2)):
        dataset_model = aa.DatasetModel(grid_linear_map=grid_linear_map)
        assert dataset_model.coordinates_in_dataset_frame_from(coordinates) is coordinates
