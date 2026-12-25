import numpy as np
import pytest

import autoarray as aa


def circle_contour_list_from(grid, centre, radius):
    """
    The zero contours of the distance from `centre` minus `radius`, which are a circle on the scaled coordinates
    of the grid.
    """
    y, x = np.array(grid.array).T

    contour_array = aa.Array2D(
        values=np.hypot(y - centre[0], x - centre[1]) - radius, mask=grid.mask
    )

    return aa.Grid2DContour(
        grid=grid,
        pixel_scales=grid.pixel_scales,
        shape_native=grid.shape_native,
        contour_array=contour_array.native,
    ).contour_list


@pytest.mark.parametrize("origin", [(0.0, 0.0), (1.0, -0.4), (-0.05, 0.05)])
@pytest.mark.parametrize("shape_native", [(40, 40), (41, 44)])
def test__contour_list__is_in_the_scaled_coordinates_of_the_grid(shape_native, origin):
    grid = aa.Grid2D.uniform(
        shape_native=shape_native, pixel_scales=0.1, origin=origin
    )
    centre = (origin[0] + 0.2, origin[1] - 0.1)

    contour_list = circle_contour_list_from(grid=grid, centre=centre, radius=1.0)

    assert len(contour_list) == 1

    y, x = np.array(contour_list[0].array).T

    assert np.hypot(y - centre[0], x - centre[1]) == pytest.approx(1.0, abs=2.0e-3)


def test__contour_list__origin_of_zero_gives_same_values_as_grid_without_origin():
    grid = aa.Grid2D.uniform(shape_native=(20, 21), pixel_scales=(0.1, 0.2))
    contour_array = np.hypot(*np.array(grid.native.array).T).T - 0.7

    contour_list, contour_list_ndarray = [
        aa.Grid2DContour(
            grid=grid_input,
            pixel_scales=grid.pixel_scales,
            shape_native=grid.shape_native,
            contour_array=contour_array,
        ).contour_list
        for grid_input in (grid, np.array(grid.array))
    ]

    assert len(contour_list) == len(contour_list_ndarray) == 1
    assert np.array_equal(contour_list[0].array, contour_list_ndarray[0].array)


def test__contour_array__pixels_containing_points_use_origin_of_grid():
    mask = aa.Mask2D(
        mask=[
            [True, True, True, True],
            [True, False, True, True],
            [True, True, False, True],
            [True, True, True, True],
        ],
        pixel_scales=1.0,
        origin=(5.0, -3.0),
    )
    grid = aa.Grid2D.from_mask(mask=mask)

    contour = aa.Grid2DContour(
        grid=grid, pixel_scales=grid.pixel_scales, shape_native=grid.shape_native
    )

    assert (contour.contour_array == np.invert(np.array(mask))).all()


@pytest.mark.parametrize("as_ndarray", [False, True])
def test__hull(as_ndarray):
    values = np.array([(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 2.0), (0.5, 0.5)])

    contour = aa.Grid2DContour(
        grid=values if as_ndarray else aa.Grid2DIrregular(values=values),
        pixel_scales=(1.0, 1.0),
        shape_native=(3, 3),
    )

    hull = contour.hull

    # (0.5, 0.5) is inside the hull, on the line between (0.0, 1.0) and (1.0, 0.0).
    assert {tuple(point) for point in hull} == {
        (0.0, 0.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (1.0, 2.0),
    }
