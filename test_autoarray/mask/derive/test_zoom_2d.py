import numpy as np
import pytest

import autoarray as aa


def test__quantities():
    mask = aa.Mask2D.all_false(shape_native=(4, 6), pixel_scales=(1.0, 1.0))
    zoom = aa.Zoom2D(mask=mask)

    assert zoom.centre == (1.5, 2.5)
    assert zoom.offset_pixels == (0, 0)
    assert zoom.shape_native == (6, 6)

    mask = aa.Mask2D.all_false(shape_native=(6, 4), pixel_scales=(1.0, 1.0))
    zoom = aa.Zoom2D(mask=mask)

    assert zoom.centre == (2.5, 1.5)
    assert zoom.offset_pixels == (0, 0)
    assert zoom.shape_native == (6, 6)

    mask = aa.Mask2D(
        mask=np.array([[True, True, True], [True, True, False], [True, True, True]]),
        pixel_scales=(1.0, 1.0),
    )
    zoom = aa.Zoom2D(mask=mask)

    assert zoom.centre == (1, 2)
    assert zoom.offset_pixels == (0, 1)
    assert zoom.shape_native == (1, 1)

    mask = aa.Mask2D(
        mask=np.array([[True, True, True], [True, True, True], [True, False, True]]),
        pixel_scales=(1.0, 1.0),
    )
    zoom = aa.Zoom2D(mask=mask)

    assert zoom.centre == (2, 1)
    assert zoom.offset_pixels == (1, 0)
    assert zoom.shape_native == (1, 1)

    mask = aa.Mask2D(
        mask=np.array([[False, True, False], [True, True, True], [True, True, True]]),
        pixel_scales=(1.0, 1.0),
    )
    zoom = aa.Zoom2D(mask=mask)

    assert zoom.centre == (0, 1)
    assert zoom.offset_pixels == (-1, 0)
    assert zoom.shape_native == (3, 3)

    mask = aa.Mask2D(
        mask=np.array([[False, False, True], [True, True, True], [True, True, True]]),
        pixel_scales=(1.0, 1.0),
    )
    zoom = aa.Zoom2D(mask=mask)

    assert zoom.centre == (0, 0.5)
    assert zoom.offset_pixels == (-1, -0.5)
    assert zoom.shape_native == (1, 2)

    mask = aa.Mask2D(
        mask=np.array(
            [
                [True, True, True, True, True, True, True],
                [True, True, True, True, True, True, True],
                [True, True, True, True, True, True, False],
            ]
        ),
        pixel_scales=(1.0, 1.0),
    )
    zoom = aa.Zoom2D(mask=mask)

    assert zoom.centre == (2, 6)
    assert zoom.offset_pixels == (1, 3)

    mask = aa.Mask2D(
        mask=np.array(
            [
                [True, True, True],
                [True, True, True],
                [True, True, True],
                [True, True, True],
                [True, True, False],
            ]
        ),
        pixel_scales=(1.0, 1.0),
    )
    zoom = aa.Zoom2D(mask=mask)

    assert zoom.centre == (4, 2)
    assert zoom.offset_pixels == (2, 1)

    mask = aa.Mask2D(
        mask=np.array(
            [
                [True, True, True],
                [True, True, True],
                [True, True, True],
                [True, True, True],
                [True, True, True],
                [True, True, True],
                [True, True, False],
            ]
        ),
        pixel_scales=(1.0, 1.0),
    )
    zoom = aa.Zoom2D(mask=mask)

    assert zoom.centre == (6, 2)
    assert zoom.offset_pixels == (3, 1)


def test__array_2d_from():
    array_2d = [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
    ]

    mask = aa.Mask2D(
        mask=[
            [True, True, True, True],
            [True, False, False, True],
            [True, False, False, True],
            [True, True, True, True],
        ],
        pixel_scales=(1.0, 1.0),
    )

    arr = aa.Array2D(values=array_2d, mask=mask)
    zoom = aa.Zoom2D(mask=mask)
    arr_zoomed = zoom.array_2d_from(array=arr, buffer=0)

    assert (arr_zoomed.native == np.array([[6.0, 7.0], [10.0, 11.0]])).all()

    mask = aa.Mask2D(
        mask=np.array(
            [
                [True, True, True, True],
                [True, False, False, True],
                [False, False, False, True],
                [True, True, True, True],
            ]
        ),
        pixel_scales=(1.0, 1.0),
    )

    arr = aa.Array2D(values=array_2d, mask=mask)
    zoom = aa.Zoom2D(mask=mask)
    arr_zoomed = zoom.array_2d_from(array=arr, buffer=0)

    assert (arr_zoomed.native == np.array([[0.0, 6.0, 7.0], [9.0, 10.0, 11.0]])).all()

    mask = aa.Mask2D(
        mask=np.array(
            [
                [True, False, True, True],
                [True, False, False, True],
                [True, False, False, True],
                [True, True, True, True],
            ]
        ),
        pixel_scales=(1.0, 1.0),
    )

    arr = aa.Array2D(values=array_2d, mask=mask)
    zoom = aa.Zoom2D(mask=mask)
    arr_zoomed = zoom.array_2d_from(array=arr, buffer=0)

    assert (arr_zoomed.native == np.array([[2.0, 0.0], [6.0, 7.0], [10.0, 11.0]])).all()

    array_2d = np.ones(shape=(4, 4))

    mask = aa.Mask2D(
        mask=np.array(
            [
                [True, True, True, True],
                [True, False, False, True],
                [True, False, False, True],
                [True, True, True, True],
            ]
        ),
        pixel_scales=(1.0, 1.0),
    )

    arr = aa.Array2D(values=array_2d, mask=mask)
    zoom = aa.Zoom2D(mask=mask)
    arr_zoomed = zoom.array_2d_from(array=arr, buffer=0)

    assert arr_zoomed.mask.origin == (0.0, 0.0)

    array_2d = np.ones(shape=(6, 6))

    mask = aa.Mask2D(
        mask=np.array(
            [
                [True, True, True, True, True, True],
                [True, True, True, True, True, True],
                [True, True, True, False, False, True],
                [True, True, True, False, False, True],
                [True, True, True, True, True, True],
                [True, True, True, True, True, True],
            ]
        ),
        pixel_scales=(1.0, 1.0),
    )

    arr = aa.Array2D(values=array_2d, mask=mask)
    zoom = aa.Zoom2D(mask=mask)
    arr_zoomed = zoom.array_2d_from(array=arr, buffer=0)

    assert arr_zoomed.mask.origin == (0.0, 1.0)


@pytest.mark.parametrize("origin", [(0.0, 0.0), (0.5, 0.3)])
@pytest.mark.parametrize("centre", [(0.0, 0.0), (2.0, -1.0)])
def test__zoomed_regions_are_centred_on_the_unmasked_pixels(centre, origin):
    mask = aa.Mask2D.circular(
        shape_native=(100, 100),
        pixel_scales=0.1,
        radius=2.0,
        centre=centre,
        origin=origin,
    )
    zoom = aa.Zoom2D(mask=mask)

    y, x = mask.mask_centre

    # Buffers of 0 and 1 pixels around the 40 x 40 pixels of the circle.
    assert zoom.extent_from(buffer=0) == pytest.approx((x - 2.0, x + 2.0, y - 2.0, y + 2.0))
    assert zoom.extent_from(buffer=1) == pytest.approx((x - 2.1, x + 2.1, y - 2.1, y + 2.1))

    mask_zoom = zoom.mask_2d_from(buffer=1)

    assert mask_zoom.shape_native == (42, 42)
    assert mask_zoom.geometry.extent == pytest.approx(zoom.extent_from(buffer=1))

    # Every unmasked pixel keeps the coordinates it has in the full mask.
    assert aa.Grid2D.from_mask(mask=mask_zoom).array == pytest.approx(
        aa.Grid2D.from_mask(mask=mask).array
    )

    array = aa.Array2D(values=np.ones((100, 100)), mask=mask)

    assert zoom.array_2d_from(array=array, buffer=1).mask.origin == mask_zoom.origin


def test__mask_2d_from__keeps_sky_frame_and_row_order():
    mask = aa.Mask2D.circular(shape_native=(10, 10), pixel_scales=1.0, radius=3.0)

    assert aa.Zoom2D(mask=mask).mask_2d_from().sky_frame == "unknown"

    mask.rows_native = False
    assert aa.Zoom2D(mask=mask).mask_2d_from().rows_native is False

    mask.sky_frame = "north_up"
    assert aa.Zoom2D(mask=mask).mask_2d_from().sky_frame == "north_up"
