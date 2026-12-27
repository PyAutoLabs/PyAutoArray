from typing import Optional, Sequence, Tuple, Union

import numpy as np


class DatasetModel:

    # As an `af.Model`, `flux_scale` is fixed at its default when the prior config has no entry for it (a free
    # per-dataset flux scale is not supported yet), and the `Optional` annotation of `grid_linear_map` makes it a
    # fixed `None` unless the model sets it.
    __default_fields__ = ("flux_scale",)

    def __init__(
        self,
        background_sky_level: float = 0.0,
        grid_offset: Tuple[float, float] = (0.0, 0.0),
        grid_rotation_angle: float = 0.0,
        grid_linear_map: Optional[
            Tuple[Tuple[float, float], Tuple[float, float]]
        ] = None,
        flux_scale: float = 1.0,
    ):
        """
        Attributes which allow for parts of a dataset to be treated as a model, meaning they can be fitted
        for in the `fit` module.

        The following aspects of a dataset can be treated as a model:

         - `background_sky_level`: The data may have a constant signal in the background which is estimated
           and subtracted from the data beforehand with a degree of uncertainty. By including it in the model it can be
           marginalized over. Units are dimensionless and derived from the data.

        - `grid_offset`: Two datasets may be offset from one another, for example if they are taken with different
          pointing positions. This offset can be included in the model and marginalized over. Units are arc seconds.

        - `grid_rotation_angle`: Two datasets may also be rotated relative to one another (e.g. a different
          telescope roll angle). This rotation can be included in the model and marginalized over. Units are degrees,
          with positive angles applying a counter-clockwise rotation about the offset point.

        - `grid_linear_map`: A fixed 2x2 matrix `L` mapping this dataset's native (y, x) arc-second offsets to the
          reference frame. It carries what a rotation cannot: anisotropic pixel scales, skew between the pixel axes
          and an up-down flip (`det L < 0`). Native detector pixels are neither square nor orthogonal, so a rigid
          offset plus rotation leaves pixel-level residuals between exposures that an affine map removes.

        - `flux_scale`: A fixed per-dataset calibration scale `f`, read by a joint inversion of several datasets,
          which combines them as `f^2 F` and `f D` (equivalent to dividing this dataset's data and noise-map by `f`).

        __Coordinate transform__

        A (y, x) coordinate `p` of this dataset's native arc-second grid maps to the reference frame as:

            p_ref = R(theta) L (p - o)

        where `o` is `grid_offset`, `L` is `grid_linear_map` (the identity when `None`) and `R(theta)` is the
        counter-clockwise rotation by `theta = grid_rotation_angle`, in (y, x) order
        `R = [[cos theta, sin theta], [-sin theta, cos theta]]`. When `L` is given it already holds the full
        rotation between the frames, so `theta` is only a small residual roll (fixed to 0 by default).

        `transformed_grid_from` is the one code path that applies this transform; the fit (`FitDataset.grids`)
        calls it, and so should a simulator, so that fitting and simulation cannot disagree.

        Parameters
        ----------
        background_sky_level
            Overall normalisation of the sky which is added or subtracted from the data. Units are dimensionless and
            derived from the data, which is expected to be electrons per second in Astronomy analyses.
        grid_offset
            Offset between two datasets, in arc seconds. This is used to align datasets which are taken at different
            pointing positions.
        grid_rotation_angle
            Rotation between two datasets, in degrees. Applied counter-clockwise about the offset point after the
            offset is subtracted (and after `grid_linear_map`, if given). Used to align datasets which share a
            pointing centre but differ in roll angle.
        grid_linear_map
            Optional 2x2 matrix in (y, x) order, applied to the offset-subtracted coordinates before the rotation.
            `None` (the default) is the identity and leaves the grids exactly as without it. Build it from a WCS
            with `DatasetModel.from_wcs`.
        flux_scale
            Fixed calibration scale of this dataset relative to the reference dataset in a joint inversion. Defaults
            to 1.0 (no rescaling).
        """
        self.background_sky_level = background_sky_level
        self.grid_offset = grid_offset
        self.grid_rotation_angle = grid_rotation_angle
        self.grid_linear_map = grid_linear_map
        self.flux_scale = flux_scale

    def transformed_grid_from(self, grid, xp=np):
        """
        Returns `grid` mapped into the reference frame, `p_ref = R(theta) L (p - o)` (see the class docstring),
        applied to the grid's (y, x) coordinates and, for a `Grid2D`, its over-sampled grid.

        With `grid_linear_map=None` this is exactly `grid.subtracted_and_rotated_from(offset, angle)`. When the
        offset, angle and linear map are fixed numbers the result is a trace-time constant under JAX (see
        `Grid2D.subtracted_and_rotated_from`).

        Parameters
        ----------
        grid
            A `Grid2D` or `Grid2DIrregular` of (y, x) coordinates in this dataset's native arc-second frame, or
            `None` (returned unchanged).
        xp
            The array module, `numpy` or `jax.numpy`.
        """
        if grid is None:
            return None

        return grid.subtracted_and_rotated_from(
            offset=self.grid_offset,
            angle=self.grid_rotation_angle,
            xp=xp,
            linear_map=self.grid_linear_map,
        )

    def coordinates_in_dataset_frame_from(self, coordinates) -> np.ndarray:
        """
        Returns (y, x) `coordinates` of the reference frame in this dataset's native arc-second frame: the inverse of
        `transformed_grid_from`, `p = o + L^-1 R(-theta) p_ref`.

        The model is defined in the reference frame, so this is where one of its points (e.g. a multiple image, or a
        mesh point in the image plane) is on the image of the dataset.

        If the `grid_offset`, `grid_rotation_angle` and `grid_linear_map` transform nothing, the coordinates are
        returned with the values they have.

        Parameters
        ----------
        coordinates
            The (y, x) coordinates in the reference frame, with shape [..., 2].
        """
        from autoarray.structures.grids.irregular_2d import Grid2DIrregular

        coordinates = np.asarray(
            coordinates.array if hasattr(coordinates, "array") else coordinates
        )

        # The transform is affine, so three points define it: p_ref = p @ matrix + mapped[0], for p in rows.
        basis = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        mapped = np.asarray(self.transformed_grid_from(Grid2DIrregular(basis)).array)

        if np.array_equal(mapped, basis):
            return coordinates

        return (coordinates - mapped[0]) @ np.linalg.inv(mapped[1:] - mapped[0])

    @classmethod
    def from_wcs(
        cls,
        jacobian_arcsec_per_px,
        target_pixel: Sequence[float],
        shape_native: Tuple[int, int],
        pixel_scales: Union[float, Tuple[float, float]],
        rows_flipped: bool = False,
        background_sky_level: float = 0.0,
        flux_scale: float = 1.0,
    ) -> "DatasetModel":
        """
        Returns the `DatasetModel` whose `grid_offset` and `grid_linear_map` map this dataset's native arc-second
        grid to a north-up, east-left reference frame centred on the target, from the local WCS Jacobian at the
        target.

        The linear map is `L = T J S^-1`:

        - `S` maps a native pixel step `(dx, dy)` (along the FITS columns and rows) to the native (y, x) arc-second
          grid as `Array2D.from_fits` lays it out: `x = dx * pixel_scale_x`, and `y = -dy * pixel_scale_y` when
          disk row 0 is memory row 0 (an `orientation="native"` load, the only way a rotated frame loads) or
          `y = +dy * pixel_scale_y` when the rows were flipped on load (`rows_flipped=True`).
        - `J` is `jacobian_arcsec_per_px`, the WCS Jacobian at the target in arc seconds per pixel through the full
          distortion model, `[[east/dx, east/dy], [north/dx, north/dy]]` (the layout of the PyAutoReduce frames
          manifest's `registration.jacobian_arcsec_per_px`).
        - `T` maps (east, north) tangent-plane offsets to reference (y, x) = (north, -east).

        `grid_offset` is the target in the native arc-second grid, `o = S (t - c)`, with `t` the target pixel and
        `c` the central pixel of the cutout. Together, `L (p - o)` is the linearised WCS about the target:
        tangent-plane (north, -east) offsets from the target in arc seconds. The grid's origin is assumed to be
        (0.0, 0.0), the default.

        Parameters
        ----------
        jacobian_arcsec_per_px
            The 2x2 WCS Jacobian `[[east/dx, east/dy], [north/dx, north/dy]]` at `target_pixel`, in arc seconds per
            pixel.
        target_pixel
            The target (lens) position as a 0-based `(x, y)` FITS-array pixel coordinate (column, row), as
            `astropy.wcs.WCS.world_to_pixel` returns it and the PyAutoReduce frames manifest records it.
        shape_native
            The (rows, columns) shape of the cutout.
        pixel_scales
            The (y, x) arc-second pixel scales of the native grid the data is loaded on (or one float for both).
        rows_flipped
            Whether the rows were flipped on load (memory row 0 is the last FITS row). `False` (default) for an
            `orientation="native"` load.
        background_sky_level
            Passed to the returned `DatasetModel`.
        flux_scale
            Passed to the returned `DatasetModel`.
        """
        jacobian = np.asarray(jacobian_arcsec_per_px, dtype=float)

        if jacobian.shape != (2, 2):
            raise ValueError(
                f"jacobian_arcsec_per_px must be a 2x2 matrix, got shape {jacobian.shape}."
            )

        if isinstance(pixel_scales, (int, float)):
            pixel_scales = (float(pixel_scales), float(pixel_scales))

        pixel_scale_y, pixel_scale_x = float(pixel_scales[0]), float(pixel_scales[1])

        row_sign = 1.0 if rows_flipped else -1.0

        # (dx, dy) native pixel step -> native (y, x) arc seconds.
        pixel_to_native = np.array(
            [[0.0, row_sign * pixel_scale_y], [pixel_scale_x, 0.0]]
        )

        # (east, north) -> reference (y, x) = (north, -east).
        sky_to_reference = np.array([[0.0, 1.0], [-1.0, 0.0]])

        linear_map = sky_to_reference @ jacobian @ np.linalg.inv(pixel_to_native)

        central_pixel = np.array(
            [(shape_native[1] - 1) / 2.0, (shape_native[0] - 1) / 2.0]
        )

        offset = pixel_to_native @ (
            np.asarray(target_pixel, dtype=float) - central_pixel
        )

        return cls(
            background_sky_level=background_sky_level,
            grid_offset=(float(offset[0]), float(offset[1])),
            grid_rotation_angle=0.0,
            grid_linear_map=tuple(
                tuple(float(value) for value in row) for row in linear_map
            ),
            flux_scale=flux_scale,
        )
