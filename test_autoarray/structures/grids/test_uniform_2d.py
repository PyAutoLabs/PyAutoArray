import contextlib
from pathlib import Path
import numpy as np
import pytest

from autonerves import conf
import autoarray as aa
from autoarray import exc

test_grid_dir = Path(__file__).resolve().parent / "files"


def test__constructor__2x2_all_false_mask__native_slim_and_pixel_scales_correct():
    mask = aa.Mask2D.all_false(shape_native=(2, 2), pixel_scales=1.0)
    grid_2d = aa.Grid2D(
        values=[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], mask=mask
    )

    assert type(grid_2d) == aa.Grid2D
    assert (
        grid_2d.native == np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    ).all()
    assert (
        grid_2d.slim == np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    ).all()
    assert grid_2d.pixel_scales == (1.0, 1.0)
    assert grid_2d.origin == (0.0, 0.0)


def test__constructor__exception_raised_if_input_grid_is_2d_and_not_shape_of_mask():
    with pytest.raises(exc.GridException):
        mask = aa.Mask2D.all_false(shape_native=(2, 2), pixel_scales=1.0)
        aa.Grid2D(values=[[[1.0, 1.0], [3.0, 3.0]]], mask=mask)


def test__constructor__1d_values_too_many_for_masked_pixels__raises_grid_exception():
    with pytest.raises(exc.GridException):
        mask = aa.Mask2D(mask=[[False, False], [True, False]], pixel_scales=1.0)
        aa.Grid2D(values=[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], mask=mask)


def test__constructor__1d_values_too_few_for_masked_pixels__raises_grid_exception():
    with pytest.raises(exc.GridException):
        mask = aa.Mask2D(mask=[[False, False], [True, False]], pixel_scales=1.0)
        aa.Grid2D(values=[[1.0, 1.0], [2.0, 2.0]], mask=mask)


def test__no_mask__2x2_native_values__native_slim_pixel_scales_and_origin_correct():
    grid_2d = aa.Grid2D.no_mask(
        values=[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
        pixel_scales=1.0,
    )

    assert type(grid_2d) == aa.Grid2D
    assert (grid_2d == np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])).all()
    assert (
        grid_2d.native == np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    ).all()
    assert (
        grid_2d.slim == np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    ).all()

    assert grid_2d.pixel_scales == (1.0, 1.0)
    assert grid_2d.origin == (0.0, 0.0)


def test__no_mask__with_origin__origin_stored_and_accessible():
    grid_2d = aa.Grid2D.no_mask(
        values=[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
        shape_native=(4, 2),
        pixel_scales=1.0,
        origin=(0.0, 1.0),
    )

    assert type(grid_2d) == aa.Grid2D
    assert (grid_2d == np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])).all()
    assert (
        grid_2d.native == np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    ).all()
    assert (
        grid_2d.slim == np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    ).all()
    assert grid_2d.pixel_scales == (1.0, 1.0)
    assert grid_2d.origin == (0.0, 1.0)


def test__from_yx_2d__2x1_grid__correct_native_slim_and_pixel_scales():
    grid_2d = aa.Grid2D.from_yx_2d(
        y=[[1.0], [3.0]], x=[[2.0], [4.0]], pixel_scales=(2.0, 3.0)
    )

    assert type(grid_2d) == aa.Grid2D
    assert (grid_2d == np.array([[1.0, 2.0], [3.0, 4.0]])).all()
    assert (grid_2d.native == np.array([[[1.0, 2.0]], [[3.0, 4.0]]])).all()
    assert (grid_2d.slim == np.array([[1.0, 2.0], [3.0, 4.0]])).all()
    assert grid_2d.pixel_scales == (2.0, 3.0)
    assert grid_2d.origin == (0.0, 0.0)

    grid_2d = aa.Grid2D.from_yx_1d(
        y=[1.0, 3.0, 5.0, 7.0],
        x=[2.0, 4.0, 6.0, 8.0],
        shape_native=(2, 2),
        pixel_scales=1.0,
        origin=(0.0, 1.0),
    )

    assert type(grid_2d) == aa.Grid2D
    assert (grid_2d == np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])).all()
    assert (
        grid_2d.native == np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    ).all()
    assert (
        grid_2d.slim == np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    ).all()
    assert grid_2d.pixel_scales == (1.0, 1.0)
    assert grid_2d.origin == (0.0, 1.0)


def test__from_extent():
    grid_2d = aa.Grid2D.from_extent(
        extent=(-1.0, 1.0, 2.0, 3.0),
        shape_native=(2, 3),
    )

    assert type(grid_2d) == aa.Grid2D
    assert (
        grid_2d
        == np.array(
            [
                [3.0, -1.0],
                [3.0, 0.0],
                [3.0, 1.0],
                [2.0, -1.0],
                [2.0, 0.0],
                [2.0, 1.0],
            ]
        )
    ).all()
    assert (
        grid_2d.native
        == np.array(
            [
                [[3.0, -1.0], [3.0, 0.0], [3.0, 1.0]],
                [[2.0, -1.0], [2.0, 0.0], [2.0, 1.0]],
            ]
        )
    ).all()
    assert (
        grid_2d.slim
        == np.array(
            [
                [3.0, -1.0],
                [3.0, 0.0],
                [3.0, 1.0],
                [2.0, -1.0],
                [2.0, 0.0],
                [2.0, 1.0],
            ]
        )
    ).all()
    assert grid_2d.pixel_scales == (1.0, 1.0)
    assert grid_2d.origin == (2.5, 0.0)


def test__from_extent__origin_and_over_sampled_grid_are_at_the_extent():
    grid_2d = aa.Grid2D.from_extent(
        extent=(-3.0, 1.0, 1.0, 5.0), shape_native=(5, 5), over_sample_size=2
    )

    assert grid_2d.origin == (3.0, -1.0)

    # Light profiles are evaluated on the over-sampled grid, which is computed from the mask and its origin.
    assert grid_2d.over_sampled.array.reshape((25, 4, 2)).mean(axis=1) == pytest.approx(
        grid_2d.array
    )


def test__uniform__2x2_pixel_scale_2__native_coordinates_correct():
    grid_2d = aa.Grid2D.uniform(shape_native=(2, 2), pixel_scales=2.0)

    assert type(grid_2d) == aa.Grid2D
    assert (
        grid_2d.native
        == np.array([[[1.0, -1.0], [1.0, 1.0]], [[-1.0, -1.0], [-1.0, 1.0]]])
    ).all()
    assert (
        grid_2d.slim == np.array([[1.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [-1.0, 1.0]])
    ).all()
    assert grid_2d.pixel_scales == (2.0, 2.0)
    assert grid_2d.origin == (0.0, 0.0)


def test__uniform__small_datasets_env__respect_flag_false__shape_unchanged(monkeypatch):
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    grid_2d = aa.Grid2D.uniform(
        shape_native=(200, 200),
        pixel_scales=0.5,
        respect_small_datasets=False,
    )

    assert grid_2d.shape_native == (200, 200)
    assert grid_2d.pixel_scales == (0.5, 0.5)


def test__uniform__2x2_with_origin__coordinates_offset_by_origin():
    grid_2d = aa.Grid2D.uniform(
        shape_native=(2, 2), pixel_scales=2.0, origin=(1.0, 1.0)
    )

    assert type(grid_2d) == aa.Grid2D
    assert (grid_2d == np.array([[2.0, 0.0], [2.0, 2.0], [0.0, 0.0], [0.0, 2.0]])).all()
    assert (
        grid_2d.native == np.array([[[2.0, 0.0], [2.0, 2.0]], [[0.0, 0.0], [0.0, 2.0]]])
    ).all()
    assert (
        grid_2d.slim == np.array([[2.0, 0.0], [2.0, 2.0], [0.0, 0.0], [0.0, 2.0]])
    ).all()
    assert grid_2d.pixel_scales == (2.0, 2.0)
    assert grid_2d.origin == (1.0, 1.0)


def test__uniform__4x2_non_square__all_native_coordinates_correct():
    grid_2d = aa.Grid2D.uniform(shape_native=(4, 2), pixel_scales=0.5)

    assert type(grid_2d) == aa.Grid2D
    assert (
        grid_2d.native
        == np.array(
            [
                [[0.75, -0.25], [0.75, 0.25]],
                [[0.25, -0.25], [0.25, 0.25]],
                [[-0.25, -0.25], [-0.25, 0.25]],
                [[-0.75, -0.25], [-0.75, 0.25]],
            ]
        )
    ).all()
    assert (
        grid_2d.slim
        == np.array(
            [
                [0.75, -0.25],
                [0.75, 0.25],
                [0.25, -0.25],
                [0.25, 0.25],
                [-0.25, -0.25],
                [-0.25, 0.25],
                [-0.75, -0.25],
                [-0.75, 0.25],
            ]
        )
    ).all()
    assert grid_2d.pixel_scales == (0.5, 0.5)
    assert grid_2d.origin == (0.0, 0.0)


def test__bounding_box__square_bounding_box_3x3__slim_coordinates_and_pixel_scales_correct():
    grid_2d = aa.Grid2D.bounding_box(
        bounding_box=[-2.0, 2.0, -2.0, 2.0],
        shape_native=(3, 3),
        buffer_around_corners=False,
    )

    assert grid_2d.slim == pytest.approx(
        np.array(
            [
                [1.3333, -1.3333],
                [1.3333, 0.0],
                [1.3333, 1.3333],
                [0.0, -1.3333],
                [0.0, 0.0],
                [0.0, 1.3333],
                [-1.3333, -1.3333],
                [-1.3333, 0.0],
                [-1.3333, 1.3333],
            ]
        ),
        1.0e-4,
    )

    assert grid_2d.pixel_scales == pytest.approx((1.33333, 1.3333), 1.0e-4)
    assert grid_2d.origin == (0.0, 0.0)


def test__bounding_box__rectangular_bounding_box_2x3__slim_coordinates_and_pixel_scales_correct():
    grid_2d = aa.Grid2D.bounding_box(
        bounding_box=[-2.0, 2.0, -2.0, 2.0],
        shape_native=(2, 3),
        buffer_around_corners=False,
    )

    assert grid_2d.slim == pytest.approx(
        np.array(
            [
                [1.0, -1.3333],
                [1.0, 0.0],
                [1.0, 1.3333],
                [-1.0, -1.3333],
                [-1.0, 0.0],
                [-1.0, 1.3333],
            ]
        ),
        1.0e-4,
    )
    assert grid_2d.pixel_scales == pytest.approx((2.0, 1.33333), 1.0e4)
    assert grid_2d.origin == (0.0, 0.0)


def test__bounding_box__buffer_around_corners_2x3__coordinates_at_exact_corners():
    grid_2d = aa.Grid2D.bounding_box(
        bounding_box=[-2.0, 2.0, -2.0, 2.0],
        shape_native=(2, 3),
        buffer_around_corners=True,
    )

    assert (
        grid_2d.slim
        == np.array(
            [
                [2.0, -2.0],
                [2.0, 0.0],
                [2.0, 2.0],
                [-2.0, -2.0],
                [-2.0, 0.0],
                [-2.0, 2.0],
            ]
        )
    ).all()
    assert grid_2d.pixel_scales == (4.0, 2.0)
    assert grid_2d.origin == (0.0, 0.0)


def test__bounding_box__buffer_around_corners_3x3_offset_box__coordinates_and_origin_correct():
    grid_2d = aa.Grid2D.bounding_box(
        bounding_box=[8.0, 10.0, -2.0, 3.0],
        shape_native=(3, 3),
        buffer_around_corners=True,
    )

    assert grid_2d == pytest.approx(
        np.array(
            [
                [10.0, -2.0],
                [10.0, 0.5],
                [10.0, 3.0],
                [9.0, -2.0],
                [9.0, 0.5],
                [9.0, 3.0],
                [8.0, -2.0],
                [8.0, 0.5],
                [8.0, 3.0],
            ]
        ),
        1.0e-4,
    )
    assert grid_2d.slim == pytest.approx(
        np.array(
            [
                [10.0, -2.0],
                [10.0, 0.5],
                [10.0, 3.0],
                [9.0, -2.0],
                [9.0, 0.5],
                [9.0, 3.0],
                [8.0, -2.0],
                [8.0, 0.5],
                [8.0, 3.0],
            ]
        ),
        1.0e-4,
    )
    assert grid_2d.pixel_scales == (1.0, 2.5)
    assert grid_2d.origin == (9.0, 0.5)


def test__grid_2d_via_deflection_grid_from__grid_deflected_by_itself__all_zero_coordinates():
    grid_2d = aa.Grid2D.uniform(shape_native=(2, 2), pixel_scales=2.0)

    grid_deflected = grid_2d.grid_2d_via_deflection_grid_from(deflection_grid=grid_2d)

    assert type(grid_deflected) == aa.Grid2D
    assert (
        grid_deflected == np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    ).all()
    assert (
        grid_deflected.native
        == np.array([[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]])
    ).all()
    assert (
        grid_deflected.slim
        == np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    ).all()
    assert (grid_deflected.mask == grid_2d.mask).all()
    assert grid_deflected.pixel_scales == (2.0, 2.0)
    assert grid_deflected.origin == (0.0, 0.0)


def test__blurring_grid_from():
    mask = np.array(
        [
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, False, True, True, True, False, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, False, True, True, True, False, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
        ]
    )

    mask = aa.Mask2D(mask=mask, pixel_scales=(2.0, 2.0))

    blurring_mask_util = aa.util.mask_2d.blurring_mask_2d_from(
        mask_2d=np.array(mask), kernel_shape_native=(3, 5)
    )

    blurring_grid_util = aa.util.grid_2d.grid_2d_slim_via_mask_from(
        mask_2d=blurring_mask_util,
        pixel_scales=(2.0, 2.0),
    )

    mask = aa.Mask2D(mask=np.array(mask), pixel_scales=(2.0, 2.0))

    blurring_grid = aa.Grid2D.blurring_grid_from(mask=mask, kernel_shape_native=(3, 5))

    assert isinstance(blurring_grid, aa.Grid2D)
    assert len(blurring_grid.shape) == 2
    assert blurring_grid == pytest.approx(blurring_grid_util, 1e-4)
    assert blurring_grid.pixel_scales == (2.0, 2.0)


def test__blurring_grid_via_kernel_shape_from():
    mask = np.array(
        [
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, False, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
        ]
    )

    mask = aa.Mask2D(mask=mask, pixel_scales=(2.0, 2.0))

    blurring_mask_util = aa.util.mask_2d.blurring_mask_2d_from(
        mask_2d=np.array(mask), kernel_shape_native=(3, 5)
    )

    blurring_grid_util = aa.util.grid_2d.grid_2d_slim_via_mask_from(
        mask_2d=blurring_mask_util,
        pixel_scales=(2.0, 2.0),
    )

    grid_2d = aa.Grid2D.from_mask(mask=mask)

    blurring_grid = grid_2d.blurring_grid_via_kernel_shape_from(
        kernel_shape_native=(3, 5)
    )

    assert isinstance(blurring_grid, aa.Grid2D)
    assert len(blurring_grid.shape) == 2
    assert blurring_grid == pytest.approx(blurring_grid_util, 1e-4)
    assert blurring_grid.pixel_scales == (2.0, 2.0)


def test__from_mask():
    mask = np.array(
        [
            [True, True, False, False],
            [True, False, True, True],
            [True, True, False, False],
        ]
    )
    mask = aa.Mask2D(mask=mask, pixel_scales=(2.0, 2.0))

    grid_via_util = aa.util.grid_2d.grid_2d_slim_via_mask_from(
        mask_2d=mask, pixel_scales=(2.0, 2.0)
    )

    grid_2d = aa.Grid2D.from_mask(mask=mask)

    assert type(grid_2d) == aa.Grid2D
    assert grid_2d == pytest.approx(grid_via_util, 1e-4)
    assert grid_2d.pixel_scales == (2.0, 2.0)

    grid_2d_native = aa.util.grid_2d.grid_2d_native_from(
        grid_2d_slim=grid_2d.array,
        mask_2d=mask,
    )

    assert (grid_2d_native == grid_2d.native).all()


def test__to_and_from_fits_methods():
    grid_2d = aa.Grid2D.uniform(shape_native=(2, 2), pixel_scales=2.0)

    file_path = test_grid_dir / "grid_2d.fits"

    from autonerves.fitsable import output_to_fits
    output_to_fits(values=grid_2d.native.array.astype("float"), file_path=file_path, overwrite=True, header_dict=grid_2d.mask.header_dict)

    grid_from_fits = aa.Grid2D.from_fits(file_path=file_path, pixel_scales=2.0)

    assert type(grid_2d) == aa.Grid2D
    assert (
        grid_from_fits.native
        == np.array([[[1.0, -1.0], [1.0, 1.0]], [[-1.0, -1.0], [-1.0, 1.0]]])
    ).all()
    assert (
        grid_from_fits.slim
        == np.array([[1.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [-1.0, 1.0]])
    ).all()
    assert grid_from_fits.pixel_scales == (2.0, 2.0)
    assert grid_from_fits.origin == (0.0, 0.0)


def test__shape_native_scaled():
    mask = aa.Mask2D.circular(shape_native=(3, 3), radius=1.1, pixel_scales=(1.0, 1.0))

    grid_2d = aa.Grid2D.from_mask(mask=mask)

    assert grid_2d.shape_native_scaled_interior == (2.0, 2.0)

    mask = aa.Mask2D.elliptical(
        shape_native=(11, 11),
        major_axis_radius=3.0,
        axis_ratio=0.5,
        angle=30.0,
        pixel_scales=(1.0, 1.0),
    )

    grid_2d = aa.Grid2D.from_mask(mask=mask)
    assert grid_2d.shape_native_scaled_interior == (2.0, 4.0)


def test__flipped():
    grid_2d = aa.Grid2D.no_mask(
        values=[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], pixel_scales=1.0
    )

    assert (
        grid_2d.flipped.slim
        == np.array([[2.0, 1.0], [4.0, 3.0], [6.0, 5.0], [8.0, 7.0]])
    ).all()
    assert (
        grid_2d.flipped.native
        == np.array([[[2.0, 1.0], [4.0, 3.0]], [[6.0, 5.0], [8.0, 7.0]]])
    ).all()

    grid_2d = aa.Grid2D.no_mask(
        values=[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], pixel_scales=1.0
    )

    assert (
        grid_2d.flipped.slim == np.array([[2.0, 1.0], [4.0, 3.0], [6.0, 5.0]])
    ).all()
    assert (
        grid_2d.flipped.native == np.array([[[2.0, 1.0], [4.0, 3.0], [6.0, 5.0]]])
    ).all()


def test__pixel_area():
    grid_2d = aa.Grid2D.uniform(shape_native=(2, 2), pixel_scales=2.0)

    assert grid_2d.pixel_area == 4.0

    grid_2d = aa.Grid2D.uniform(shape_native=(4, 3), pixel_scales=3.0)

    assert grid_2d.pixel_area == 9.0


def test__total_area():
    grid_2d = aa.Grid2D.uniform(shape_native=(2, 2), pixel_scales=2.0)

    assert grid_2d.total_area == 16.0

    grid_2d = aa.Grid2D.uniform(shape_native=(4, 3), pixel_scales=3.0)

    assert grid_2d.total_area == 108


def test__grid_2d_radial_projected_shape_slim_from():
    grid_2d = aa.Grid2D.uniform(shape_native=(3, 3), pixel_scales=(1.0, 2.0))

    grid_radii = grid_2d.grid_2d_radial_projected_from(centre=(0.0, 0.0))
    grid_radial_shape_slim = grid_2d.grid_2d_radial_projected_shape_slim_from(
        centre=(0.0, 0.0)
    )

    grid_radii_util = aa.util.grid_2d.grid_scaled_2d_slim_radial_projected_from(
        extent=grid_2d.geometry.extent,
        centre=(0.0, 0.0),
        pixel_scales=grid_2d.pixel_scales,
    )

    assert grid_radii == pytest.approx(grid_radii_util, 1.0e-4)
    assert grid_radial_shape_slim == grid_radii_util.shape[0]

    grid_2d = aa.Grid2D.uniform(shape_native=(3, 4), pixel_scales=(3.0, 2.0))

    grid_radii = grid_2d.grid_2d_radial_projected_from(centre=(0.3, 0.1))
    grid_radial_shape_slim = grid_2d.grid_2d_radial_projected_shape_slim_from(
        centre=(0.3, 0.1)
    )

    grid_radii_util = aa.util.grid_2d.grid_scaled_2d_slim_radial_projected_from(
        extent=grid_2d.geometry.extent,
        centre=(0.3, 0.1),
        pixel_scales=grid_2d.pixel_scales,
    )

    assert grid_radii == pytest.approx(grid_radii_util, 1.0e-4)
    assert grid_radial_shape_slim == grid_radii_util.shape[0]

    grid_radii = grid_2d.grid_2d_radial_projected_from(centre=(0.3, 0.1), angle=60.0)
    grid_radial_shape_slim = grid_2d.grid_2d_radial_projected_shape_slim_from(
        centre=(0.3, 0.1)
    )

    grid_radii_util_angle = aa.util.geometry.transform_grid_2d_to_reference_frame(
        grid_2d=grid_radii_util, centre=(0.3, 0.1), angle=60.0
    )

    grid_radii_util_angle = aa.util.geometry.transform_grid_2d_from_reference_frame(
        grid_2d=grid_radii_util_angle, centre=(0.3, 0.1), angle=0.0
    )

    assert (grid_radii == grid_radii_util_angle).all()
    assert grid_radial_shape_slim == grid_radii_util.shape[0]

    grid_radii = grid_2d.grid_2d_radial_projected_from(
        centre=(0.0, 0.0), remove_projected_centre=True
    )
    grid_radial_shape_slim = grid_2d.grid_2d_radial_projected_shape_slim_from(
        centre=(0.0, 0.0),
    )

    grid_radii_util = aa.util.grid_2d.grid_scaled_2d_slim_radial_projected_from(
        extent=grid_2d.geometry.extent,
        centre=(0.0, 0.0),
        pixel_scales=grid_2d.pixel_scales,
    )

    assert (grid_radii == grid_radii_util[1:, :]).all()
    assert grid_radial_shape_slim == grid_radii_util.shape[0]


def test__in_radians():
    mask = np.array(
        [
            [True, True, False, False],
            [True, False, True, True],
            [True, True, False, False],
        ]
    )
    mask = aa.Mask2D(mask=mask, pixel_scales=(2.0, 2.0))

    grid_2d = aa.Grid2D.from_mask(mask=mask)

    assert grid_2d.in_radians[0, 0] == pytest.approx(0.00000969627362, 1.0e-8)
    assert grid_2d.in_radians[0, 1] == pytest.approx(0.00000484813681, 1.0e-8)

    assert grid_2d.in_radians[0, 0] == pytest.approx(2.0 * np.pi / (180 * 3600), 1.0e-8)
    assert grid_2d.in_radians[0, 1] == pytest.approx(1.0 * np.pi / (180 * 3600), 1.0e-8)


def test__padded_grid_from():
    grid_2d = aa.Grid2D.uniform(shape_native=(4, 4), pixel_scales=3.0)

    padded_grid = grid_2d.padded_grid_from(kernel_shape_native=(3, 3))

    padded_grid_util = aa.util.grid_2d.grid_2d_slim_via_mask_from(
        mask_2d=np.full((6, 6), False), pixel_scales=(3.0, 3.0)
    )

    assert isinstance(padded_grid, aa.Grid2D)
    assert padded_grid.shape == (36, 2)
    assert (padded_grid.mask == np.full(fill_value=False, shape=(6, 6))).all()
    assert (padded_grid == padded_grid_util).all()

    grid_2d = aa.Grid2D.uniform(shape_native=(4, 5), pixel_scales=2.0)

    padded_grid = grid_2d.padded_grid_from(kernel_shape_native=(3, 3))

    padded_grid_util = aa.util.grid_2d.grid_2d_slim_via_mask_from(
        mask_2d=np.full((6, 7), False), pixel_scales=(2.0, 2.0)
    )

    assert padded_grid.shape == (42, 2)
    assert (padded_grid == padded_grid_util).all()

    grid_2d = aa.Grid2D.uniform(shape_native=(5, 4), pixel_scales=1.0)

    padded_grid = grid_2d.padded_grid_from(kernel_shape_native=(3, 3))

    padded_grid_util = aa.util.grid_2d.grid_2d_slim_via_mask_from(
        mask_2d=np.full((7, 6), False), pixel_scales=(1.0, 1.0)
    )

    assert padded_grid.shape == (42, 2)
    assert (padded_grid == padded_grid_util).all()


PADDING_TRANSFORMS = {
    "shift": aa.DatasetModel(grid_offset=(0.3, -0.2)),
    "rotation": aa.DatasetModel(grid_rotation_angle=20.0),
    "linear_map": aa.DatasetModel(grid_linear_map=((1.0, 0.1), (-0.05, -0.9))),
    "all": aa.DatasetModel(
        grid_offset=(0.3, -0.2),
        grid_rotation_angle=20.0,
        grid_linear_map=((1.0, 0.1), (-0.05, -0.9)),
    ),
}


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("name", PADDING_TRANSFORMS)
def test__padded_grid_from__transformed_grid__same_as_transforming_the_padded_grid(
    name, masked
):
    transform = PADDING_TRANSFORMS[name].transformed_grid_from

    if masked:
        mask = aa.Mask2D.circular(shape_native=(7, 6), pixel_scales=0.5, radius=1.2)
    else:
        mask = aa.Mask2D.all_false(shape_native=(7, 6), pixel_scales=0.5)

    grid_2d = aa.Grid2D.from_mask(mask=mask, over_sample_size=2)

    padded_grid = transform(grid_2d).padded_grid_from(kernel_shape_native=(3, 5))
    expected = transform(grid_2d.padded_grid_from(kernel_shape_native=(3, 5)))

    assert padded_grid.shape_native == (9, 10)
    assert padded_grid.array == pytest.approx(expected.array, abs=1.0e-12)
    assert padded_grid.over_sampled.array == pytest.approx(
        expected.over_sampled.array, abs=1.0e-12
    )


def test__padded_grid_from__grid_minus_offset__offset_kept():
    grid_2d = aa.Grid2D.uniform(shape_native=(4, 5), pixel_scales=1.0)

    padded_grid = (grid_2d - 0.3).padded_grid_from(kernel_shape_native=(3, 3))
    expected = grid_2d.padded_grid_from(kernel_shape_native=(3, 3))

    assert padded_grid.array == pytest.approx(expected.array - 0.3, abs=1.0e-12)


def test__padded_grid_from__coordinates_which_cannot_be_extended__raises():
    grid_2d = aa.Grid2D.uniform(shape_native=(5, 5), pixel_scales=1.0)

    ray_traced_like = aa.Grid2D(
        values=np.asarray(grid_2d.array) ** 3, mask=grid_2d.mask, over_sample_size=1
    )

    with pytest.raises(aa.exc.GridException, match="can only be padded"):
        ray_traced_like.padded_grid_from(kernel_shape_native=(3, 3))


def test__padded_grid_from__over_sample_size_pad():
    grid_2d = aa.Grid2D.uniform(
        shape_native=(3, 4), pixel_scales=1.0, over_sample_size=4
    )

    padded_grid = grid_2d.padded_grid_from(
        kernel_shape_native=(3, 5), over_sample_size_pad=2
    )

    over_sample_size = np.full((5, 8), 2)
    over_sample_size[1:4, 2:6] = 4

    assert (padded_grid.over_sample_size.native.array == over_sample_size).all()


def test__squared_distances_to_coordinate_from():
    mask = aa.Mask2D(
        [[True, False], [False, False]], pixel_scales=1.0, origin=(0.0, 1.0)
    )
    grid_2d = aa.Grid2D(values=[[1.0, 1.0], [2.0, 3.0], [1.0, 2.0]], mask=mask)

    square_distances = grid_2d.squared_distances_to_coordinate_from(
        coordinate=(0.0, 0.0)
    )

    assert isinstance(square_distances, aa.Array2D)
    assert (square_distances.slim == np.array([2.0, 13.0, 5.0])).all()
    assert (square_distances.mask == mask).all()

    square_distances = grid_2d.squared_distances_to_coordinate_from(
        coordinate=(0.0, 1.0)
    )

    assert isinstance(square_distances, aa.Array2D)
    assert (square_distances.slim == np.array([1.0, 8.0, 2.0])).all()
    assert (square_distances.mask == mask).all()


def test__distance_from_coordinate_array():
    mask = aa.Mask2D(
        [[True, False], [False, False]], pixel_scales=1.0, origin=(0.0, 1.0)
    )
    grid_2d = aa.Grid2D(values=[[1.0, 1.0], [2.0, 3.0], [1.0, 2.0]], mask=mask)

    square_distances = grid_2d.distances_to_coordinate_from(coordinate=(0.0, 0.0))

    assert (
        square_distances.slim == np.array([np.sqrt(2.0), np.sqrt(13.0), np.sqrt(5.0)])
    ).all()
    assert (square_distances.mask == mask).all()

    square_distances = grid_2d.distances_to_coordinate_from(coordinate=(0.0, 1.0))

    assert (square_distances.slim == np.array([1.0, np.sqrt(8.0), np.sqrt(2.0)])).all()
    assert (square_distances.mask == mask).all()


def test__grid_with_coordinates_within_distance_removed_from():
    grid_2d = aa.Grid2D.uniform(shape_native=(3, 3), pixel_scales=1.0)

    grid_2d = grid_2d.grid_with_coordinates_within_distance_removed_from(
        coordinates=(0.0, 0.0), distance=0.05
    )

    assert (
        grid_2d
        == np.array(
            [
                [1.0, -1.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, -1.0],
                [0.0, 1.0],
                [-1.0, -1.0],
                [-1.0, 0.0],
                [-1.0, 1.0],
            ]
        )
    ).all()

    grid_2d = aa.Grid2D.uniform(
        shape_native=(3, 3), pixel_scales=1.0, origin=(1.0, 1.0)
    )

    grid_2d = grid_2d.grid_with_coordinates_within_distance_removed_from(
        coordinates=(0.0, 0.0), distance=0.05
    )

    assert (
        grid_2d
        == np.array(
            [
                [2.0, 0.0],
                [2.0, 1.0],
                [2.0, 2.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [1.0, 2.0],
                [0.0, 1.0],
                [0.0, 2.0],
            ]
        )
    ).all()

    grid_2d = aa.Grid2D.uniform(
        shape_native=(3, 3), pixel_scales=1.0, origin=(1.0, 1.0)
    )

    grid_2d = grid_2d.grid_with_coordinates_within_distance_removed_from(
        coordinates=[(0.0, 0.0), (1.0, -1.0), (-1.0, -1.0), (2.0, 2.0)],
        distance=0.05,
    )

    assert (
        grid_2d
        == np.array(
            [
                [2.0, 0.0],
                [2.0, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [1.0, 2.0],
                [0.0, 1.0],
                [0.0, 2.0],
            ]
        )
    ).all()


def test__recursive_shape_storage():
    grid_2d = aa.Grid2D.no_mask(
        values=[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
        pixel_scales=1.0,
    )

    assert type(grid_2d) == aa.Grid2D
    assert (
        grid_2d.native.slim.native
        == np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    ).all()
    assert (
        grid_2d.slim.native.slim
        == np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    ).all()


def test__is_uniform():
    grid_2d = aa.Grid2D.uniform(shape_native=(3, 3), pixel_scales=1.0)

    assert grid_2d.is_uniform == True

    grid_2d = aa.Grid2D.no_mask(
        values=[[[10.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
        pixel_scales=1.0,
    )

    assert grid_2d.is_uniform == False


def test__apply_over_sampling():
    grid = aa.Grid2D.uniform(shape_native=(2, 2), pixel_scales=1.0, over_sample_size=1)

    grid = grid.apply_over_sampling(over_sample_size=2)

    assert grid.over_sampled.shape[0] == 16


def test__subtracted_and_rotated_from__zero_angle_is_pure_shift():
    grid = aa.Grid2D.uniform(shape_native=(3, 3), pixel_scales=1.0, over_sample_size=1)

    shifted = grid.subtracted_and_rotated_from(offset=(0.5, -0.5), angle=0.0)

    expected = grid.array - np.array([0.5, -0.5])
    assert shifted.array == pytest.approx(expected, 1.0e-4)


def test__subtracted_and_rotated_from__90_degrees_about_origin():
    grid = aa.Grid2D.uniform(shape_native=(3, 3), pixel_scales=1.0, over_sample_size=1)

    rotated = grid.subtracted_and_rotated_from(offset=(0.0, 0.0), angle=90.0)

    # 90 deg CCW in (y, x) order maps (y, x) -> (x, -y).
    expected = np.stack((grid.array[:, 1], -grid.array[:, 0]), axis=-1)
    assert rotated.array == pytest.approx(expected, 1.0e-4)


def test__subtracted_and_rotated_from__180_degrees_inverts_coordinates():
    grid = aa.Grid2D.uniform(shape_native=(3, 3), pixel_scales=1.0, over_sample_size=1)

    rotated = grid.subtracted_and_rotated_from(offset=(0.0, 0.0), angle=180.0)

    assert rotated.array == pytest.approx(-grid.array, 1.0e-4)


def test__subtracted_and_rotated_from__shift_first_then_rotate():
    grid = aa.Grid2D.uniform(shape_native=(3, 3), pixel_scales=1.0, over_sample_size=1)

    shifted = grid.array - np.array([1.0, 2.0])
    expected = np.stack((shifted[:, 1], -shifted[:, 0]), axis=-1)

    rotated = grid.subtracted_and_rotated_from(offset=(1.0, 2.0), angle=90.0)
    assert rotated.array == pytest.approx(expected, 1.0e-4)


def test__shift_and_rotate_is_constant__concrete_offset_and_angle_only():
    from autoarray.structures.grids import uniform_2d

    assert uniform_2d._shift_and_rotate_is_constant(offset=(0.5, -0.5), angle=0.0)
    assert uniform_2d._shift_and_rotate_is_constant(
        offset=np.array([0.5, -0.5]), angle=np.float64(30.0)
    )

    # A value that is not a concrete number -- a JAX tracer reaches this the same way
    # a string does, by failing `validate.is_concrete_scalar` -- is not a constant.
    assert not uniform_2d._shift_and_rotate_is_constant(offset=(0.5, "x"), angle=0.0)
    assert not uniform_2d._shift_and_rotate_is_constant(offset=(0.5, -0.5), angle=None)
    assert not uniform_2d._shift_and_rotate_is_constant(offset=(0.5,), angle=0.0)
    assert not uniform_2d._shift_and_rotate_is_constant(offset=0.5, angle=0.0)


def test__subtracted_and_rotated_from__numpy_is_unchanged_by_the_constant_gate():
    """
    The compile-time-eval context is a JAX-only concern: on numpy the method is the
    plain shift-and-rotate it has always been, for a concrete *and* a non-concrete
    offset, and it never enters a context that would import jax.
    """
    from autoarray.structures.grids import uniform_2d

    grid = aa.Grid2D.uniform(shape_native=(3, 3), pixel_scales=1.0, over_sample_size=2)

    rotated = grid.subtracted_and_rotated_from(offset=(1.0, 2.0), angle=90.0)

    shifted = grid.array - np.array([1.0, 2.0])
    expected = np.stack((shifted[:, 1], -shifted[:, 0]), axis=-1)

    assert rotated.array == pytest.approx(expected, 1.0e-8)
    assert isinstance(rotated.array, np.ndarray)

    over_shifted = grid.over_sampled.array - np.array([1.0, 2.0])
    over_expected = np.stack((over_shifted[:, 1], -over_shifted[:, 0]), axis=-1)

    assert rotated.over_sampled.array == pytest.approx(over_expected, 1.0e-8)

    # The numpy backend takes the null context whatever the offset is.
    context = uniform_2d._compile_time_eval_context(
        offset=(1.0, 2.0), angle=90.0, xp=np
    )
    assert isinstance(context, contextlib.nullcontext)

    context = uniform_2d._compile_time_eval_context(
        offset=(1.0, None), angle=90.0, xp=np
    )
    assert isinstance(context, contextlib.nullcontext)


def test__over_sampled__sub_size_1_is_the_slim_grid():
    mask = aa.Mask2D(
        mask=[
            [True, True, True, True, True],
            [True, False, False, False, True],
            [True, False, True, False, True],
            [True, False, False, False, True],
            [True, True, True, True, True],
        ],
        pixel_scales=(1.5, 1.5),
    )

    grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=1)

    over_sampled = grid.over_sampled

    assert isinstance(over_sampled, aa.Grid2DIrregular)
    assert np.array_equal(np.array(over_sampled), np.array(grid.array))

    # The cached value is not a view onto the grid itself.
    assert not np.shares_memory(np.array(over_sampled.array), np.array(grid.array))

    # The property caches, so a second read is the same object.
    assert grid.over_sampled is over_sampled


def test__over_sampled__sub_size_2_over_samples_every_pixel():
    mask = aa.Mask2D(
        mask=[
            [True, True, True, True, True],
            [True, False, False, False, True],
            [True, False, True, False, True],
            [True, False, False, False, True],
            [True, True, True, True, True],
        ],
        pixel_scales=(1.5, 1.5),
    )

    grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=2)

    over_sampled = grid.over_sampled

    assert np.array(over_sampled).shape[0] == 4 * grid.array.shape[0]
    assert not np.array_equal(
        np.array(over_sampled)[: grid.array.shape[0]], np.array(grid.array)
    )
