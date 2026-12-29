import numpy as np
import pytest

import autoarray as aa


def test__image_plane_mesh_grid_from():
    mask = aa.Mask2D.circular(
        shape_native=(4, 4),
        radius=2.0,
        pixel_scales=1.0,
    )

    adapt_data = aa.Array2D.ones(
        shape_native=mask.shape_native,
        pixel_scales=1.0,
    )

    kmeans = aa.image_mesh.Hilbert(pixels=8)
    image_mesh = kmeans.image_plane_mesh_grid_from(mask=mask, adapt_data=adapt_data)

    assert image_mesh[0, :] == pytest.approx(
        [-1.02590674, -1.70984456],
        1.0e-4,
    )


def test__image_plane_mesh_grid_from__offset_centre__points_inside_mask_circle():
    centre = (0.5, 0.3)
    radius = 0.5

    mask = aa.Mask2D.circular(
        shape_native=(40, 40),
        radius=radius,
        pixel_scales=0.1,
        centre=centre,
    )

    adapt_data = aa.Array2D.ones(
        shape_native=mask.shape_native,
        pixel_scales=0.1,
    )

    kmeans = aa.image_mesh.Hilbert(pixels=16)
    image_mesh = kmeans.image_plane_mesh_grid_from(mask=mask, adapt_data=adapt_data)

    points = np.asarray(image_mesh)
    distances = np.sqrt(
        (points[:, 0] - centre[0]) ** 2 + (points[:, 1] - centre[1]) ** 2
    )

    assert np.all(distances <= radius + 1e-6)


@pytest.mark.parametrize("frame_independent", [False, True])
def test__image_plane_mesh_grid_from__mask_origin_moves_the_points_with_the_mask(
    frame_independent,
):
    def mesh_grid_from(origin):
        mask = aa.Mask2D.circular(
            shape_native=(40, 40), pixel_scales=0.1, radius=1.5, origin=origin
        )

        # The values depend on y only, so they do not depend on how `griddata` splits each square of pixels.
        y = aa.Grid2D.uniform(shape_native=(40, 40), pixel_scales=0.1).native[:, :, 0]
        adapt_data = aa.Array2D.no_mask(
            values=np.exp(-((np.array(y) - 0.5) ** 2)), pixel_scales=0.1, origin=origin
        )

        image_mesh = aa.image_mesh.Hilbert(
            pixels=50,
            weight_floor=0.01,
            weight_power=2.0,
            frame_independent=frame_independent,
        )
        return np.array(
            image_mesh.image_plane_mesh_grid_from(mask=mask, adapt_data=adapt_data)
        )

    centred = mesh_grid_from(origin=(0.0, 0.0))
    moved = mesh_grid_from(origin=(1.0, -2.0))

    assert moved == pytest.approx(centred + np.array([1.0, -2.0]), abs=1.0e-6)


@pytest.mark.parametrize("frame_independent", [False, True])
@pytest.mark.parametrize("shape, pixel_scales", [(80, 0.05), (20, 0.2)])
def test__image_plane_mesh_grid_from__adapt_image_with_other_pixel_scales_than_the_mask(
    shape, pixel_scales, frame_independent
):
    mask = aa.Mask2D.circular(shape_native=(40, 40), pixel_scales=0.1, radius=1.5)

    def mesh_grid_from(shape, pixel_scales):
        grid = np.array(
            aa.Grid2D.uniform(
                shape_native=(shape, shape), pixel_scales=pixel_scales
            ).native
        )
        radii_squared = (grid[:, :, 0] - 0.6) ** 2 + (grid[:, :, 1] + 0.4) ** 2

        image_mesh = aa.image_mesh.Hilbert(
            pixels=200, weight_power=1.0, frame_independent=frame_independent
        )
        return np.array(
            image_mesh.image_plane_mesh_grid_from(
                mask=mask,
                adapt_data=aa.Array2D.no_mask(
                    values=np.exp(-radii_squared / 0.05), pixel_scales=pixel_scales
                ),
            )
        )

    mesh_grid = mesh_grid_from(shape=shape, pixel_scales=pixel_scales)

    # The points are where the image is bright, and spread as those of an image with the pixel scale of the mask.
    assert np.mean(mesh_grid, axis=0) == pytest.approx(np.array([0.6, -0.4]), abs=0.03)
    assert np.std(mesh_grid, axis=0) == pytest.approx(
        np.std(mesh_grid_from(shape=40, pixel_scales=0.1), axis=0), abs=0.03
    )
