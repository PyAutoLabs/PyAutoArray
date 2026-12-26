from __future__ import annotations
import contextlib
import os
import numpy as np
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

from autonerves import conf
from autonerves.fitsable import ndarray_via_fits_from

from autoarray.mask.mask_2d import Mask2D
from autoarray.structures.abstract_structure import Structure
from autoarray.structures.arrays.uniform_2d import Array2D
from autoarray.structures.grids.irregular_2d import Grid2DIrregular

from autoarray.structures.grids import grid_2d_util
from autoarray.geometry import geometry_util
from autoarray.operators.over_sampling import over_sample_util

from autoarray import exc
from autoarray import type as ty
from autoarray import validate


def _shift_and_rotate_is_constant(offset: Any, angle: Any, linear_map: Any = None) -> bool:
    """
    Whether a shift-and-rotate of a grid by ``offset`` / ``angle`` (and the optional 2x2
    ``linear_map``) is a constant -- that is, whether all are concrete numbers rather than
    traced model parameters.

    ``grid_offset`` and ``grid_rotation_angle`` come from a ``DatasetModel``, so they
    are Python floats in the overwhelmingly common case (no dataset model, or a fixed
    one) and JAX tracers only when a fit leaves them free. The positive test is
    :func:`autoarray.validate.is_concrete_scalar`, the same gate the constructor
    guards use; a tracer is not an ``int`` / ``float`` / ``np.number`` and so fails it.
    """
    if not validate.is_concrete_scalar(angle):
        return False

    if not isinstance(offset, (tuple, list, np.ndarray)) or len(offset) != 2:
        return False

    if not all(validate.is_concrete_scalar(value) for value in offset):
        return False

    return linear_map is None or _linear_map_is_constant(linear_map)


def _linear_map_is_constant(linear_map: Any) -> bool:
    """
    Whether a 2x2 ``linear_map`` is concrete: a numpy array, or a nested tuple / list whose
    four entries are concrete scalars. Anything else (a JAX array or tracer) is treated as
    possibly traced, so the transform falls back to the ordinary staged path.
    """
    if isinstance(linear_map, np.ndarray):
        return linear_map.shape == (2, 2) and np.issubdtype(linear_map.dtype, np.number)

    if not isinstance(linear_map, (tuple, list)) or len(linear_map) != 2:
        return False

    return all(
        isinstance(row, (tuple, list, np.ndarray))
        and len(row) == 2
        and all(validate.is_concrete_scalar(value) for value in row)
        for row in linear_map
    )


def _compile_time_eval_context(offset: Any, angle: Any, xp, linear_map: Any = None):
    """
    The context a constant shift-and-rotate is evaluated in.

    Under ``jax.jit`` **every** ``jax.numpy`` call is staged into the jaxpr, even one
    whose operands are all concrete: ``jnp.asarray(numpy_grid) - jnp.array((0.0, 0.0))``
    inside a trace returns a ``DynamicJaxprTracer``, not an array. The shifted and
    rotated grid of a fit with no free ``grid_offset`` is therefore a compile-time
    constant that JAX nevertheless recomputes on every likelihood evaluation -- and
    this stack disables XLA's constant folding (``--xla_disable_hlo_passes=constant_folding``,
    set by ``autonerves/jax_wrapper.py`` for compile-time reasons), so XLA does not
    fold it away either.

    ``jax.ensure_compile_time_eval()`` restores eager evaluation for the operations
    inside it, so the grid comes out as a concrete ``jax.Array``. The arithmetic is
    identical -- it is the same operations on the same values, executed now rather
    than staged -- and every downstream consumer that only reads the coordinates is
    handed a constant it can act on, which is what lets
    ``autogalaxy.profiles.mass.abstract.deflections_memo`` fold a fixed-geometry
    deflection field out of the trace entirely.

    Numpy is unaffected (numpy has no trace to stage into), and a traced ``offset`` or
    ``angle`` falls back to the ordinary staged path, where it belongs.
    """
    if xp is np or not _shift_and_rotate_is_constant(offset, angle, linear_map):
        return contextlib.nullcontext()

    import jax

    return jax.ensure_compile_time_eval()


class Grid2D(Structure):
    def __init__(
        self,
        values: Union[np.ndarray, List],
        mask: Mask2D,
        store_native: bool = False,
        over_sample_size: Union[int, Array2D] = 4,
        over_sampled: Optional[Grid2D] = None,
        over_sampler=None,
        xp=np,
        *args,
        **kwargs,
    ):
        r"""
        A grid of 2D (y,x) coordinates, which are paired to a uniform 2D mask of pixels. Each entry
        on the grid corresponds to the (y,x) coordinates at the centre of a pixel of an unmasked pixel.

        A `Grid2D` is ordered such that pixels begin from the top-row (e.g. index [0, 0]) of the corresponding mask
        and go right and down. The positive y-axis is upwards and positive x-axis to the right.

        The grid can be stored in two formats:

        - slimmed: all masked entries are removed so the ndarray is shape [total_unmasked_coordinates**2, 2]
        - native: it retains the original shape of the grid so the ndarray is
          shape [total_y_coordinates, total_x_coordinates, 2].


        __Slim__

        The Grid2D is an ndarray of shape [total_unmasked_coordinates, 2], therefore when `slim` the shape of
        the grid is 2, not 1.

        The first element of the ndarray corresponds to the pixel index and second element the y or x coordinate value.

        For example:

        - grid[3,0] = the 4th unmasked pixel's y-coordinate.
        - grid[6,1] = the 7th unmasked pixel's x-coordinate.

        Below is a visual illustration of a grid, where a total of 10 pixels are unmasked and are included in \
        the grid.

        .. code-block:: bash

             x x x x x x x x x x
             x x x x x x x x x x     This is an example mask.Mask2D, where:
             x x x x x x x x x x
             x x x x O O x x x x     x = `True` (Pixel is masked and excluded from the grid)
             x x x O O O O x x x     O = `False` (Pixel is not masked and included in the grid)
             x x x O O O O x x x
             x x x x x x x x x x
             x x x x x x x x x x
             x x x x x x x x x x
             x x x x x x x x x x

        The mask pixel index's will come out like this (and the direction of scaled coordinates is highlighted
        around the mask.

        .. code-block:: bash

            pixel_scales = 1.0"

            <--- -ve  x  +ve -->
                                                            y      x
             x x x x x x x x x x  ^   grid[0] = [ 1.5, -0.5]
             x x x x x x x x x x  I   grid[1] = [ 1.5,  0.5]
             x x x x x x x x x x  I   grid[2] = [ 0.5, -1.5]
             x x x x 0 1 x x x x +ve  grid[3] = [ 0.5, -0.5]
             x x x 2 3 4 5 x x x  y   grid[4] = [ 0.5,  0.5]
             x x x 6 7 8 9 x x x -ve  grid[5] = [ 0.5,  1.5]
             x x x x x x x x x x  I   grid[6] = [-0.5, -1.5]
             x x x x x x x x x x  I   grid[7] = [-0.5, -0.5]
             x x x x x x x x x x \/   grid[8] = [-0.5,  0.5]
             x x x x x x x x x x      grid[9] = [-0.5,  1.5]

        __native__

        The Grid2D has the same properties as Case 1, but is stored as an an ndarray of shape
        [total_y_coordinates, total_x_coordinates, 2]. Therefore when `native` the shape of the
        grid is 3, not 2.

        All masked entries on the grid has (y,x) values of (0.0, 0.0).

        For the following example mask:

        .. code-block:: bash

             x x x x x x x x x x
             x x x x x x x x x x     This is an example mask.Mask2D, where:
             x x x x x x x x x x
             x x x x O O x x x x     x = `True` (Pixel is masked and excluded from the grid)
             x x x O O O O x x x     O = `False` (Pixel is not masked and included in the grid)
             x x x O O O O x x x
             x x x x x x x x x x
             x x x x x x x x x x
             x x x x x x x x x x
             x x x x x x x x x x

        In the above grid:

            - grid[0,0,0] = 0.0 (it is masked, thus zero)
            - grid[0,0,1] = 0.0 (it is masked, thus zero)
            - grid[3,3,0] = 0.0 (it is masked, thus zero)
            - grid[3,3,1] = 0.0 (it is masked, thus zero)
            - grid[3,4,0] = 1.5
            - grid[3,4,1] = -0.5

        **Grid2D Mapping:**

        Every set of (y,x) coordinates in a pixel of the grid maps to an unmasked pixel in the mask. For a uniform
        grid, every (y,x) coordinate directly corresponds to the location of its paired unmasked pixel.

        It is not a requirement that grid is uniform and that their coordinates align with the mask. The input grid
        could be an irregular set of (y,x) coordinates where the indexing signifies that the (y,x) coordinate
        *originates* or *is paired with* the mask's pixels but has had its value change by some aspect of the
        calculation.

        This is important for the child project *PyAutoLens*, where grids in the image-plane are ray-traced and
        deflected to perform lensing calculations. The grid indexing is used to map pixels between the image-plane and
        source-plane.

        Parameters
        ----------
        values
            The (y,x) coordinates of the grid.
        mask
            The 2D mask associated with the grid, defining the pixels each grid coordinate is paired with and
            originates from.
        store_native
            If True, the ndarray is stored in its native format [total_y_pixels, total_x_pixels, 2]. This avoids
            mapping large data arrays to and from the slim / native formats, which can be a computational bottleneck.
        over_sample_size
            The over sampling scheme size, which divides the grid into a sub grid of smaller pixels when computing
            values (e.g. images) from the grid to approximate the 2D line integral of the amount of light that falls
            into each pixel.
        over_sampled
            The over sampled grid of (y,x) coordinates, which can be passed in manually because if the grid is
            not uniform (e.g. due to gravitational lensing) is cannot be computed internally in this function. If the
            over sampled grid is not passed in it is computed assuming uniformity.
        """

        values = grid_2d_util.convert_grid_2d(
            grid_2d=values, mask_2d=mask, store_native=store_native, xp=xp
        )

        super().__init__(values, xp=xp)

        self.mask = mask

        grid_2d_util.check_grid_2d(grid_2d=values)

        if os.environ.get("PYAUTO_SMALL_DATASETS") == "1":
            over_sample_size = 2

        self._over_sample_size = over_sample_size

        self._over_sampler = over_sampler
        self._over_sampled = over_sampled

    @property
    def over_sample_size(self):

        if isinstance(self._over_sample_size, Array2D):
            return self._over_sample_size

        self._over_sample_size = (
            over_sample_util.over_sample_size_convert_to_array_2d_from(
                over_sample_size=self._over_sample_size, mask=self.mask
            )
        )

        return self._over_sample_size

    @property
    def over_sampler(self):

        if self._over_sampler is not None:
            return self._over_sampler

        from autoarray.operators.over_sampling.over_sampler import OverSampler

        self._over_sampler = OverSampler(
            sub_size=self.over_sample_size.array.astype("int"), mask=self.mask
        )

        return self._over_sampler

    @property
    def over_sampled(self):

        if self._over_sampled is not None:
            return self._over_sampled

        if np.all(np.asarray(self.over_sample_size.array) == 1):
            # At a uniform sub size of 1 every sub pixel is the pixel itself, so the
            # over sampled grid is the slim grid in the same order. Short circuiting
            # here skips the per-pixel Python loop below, which dominates the runtime
            # of grid calculations that never touch the over sampled grid. The values
            # are copied so that in-place edits of `over_sampled` do not write through
            # to the grid itself, matching the behaviour of the loop below.
            grid_slim = grid_2d_util.convert_grid_2d_to_slim(
                grid_2d=self.array, mask_2d=self.mask, xp=self._xp
            )

            self._over_sampled = Grid2DIrregular(
                values=self._xp.array(grid_slim), xp=self._xp
            )

            return self._over_sampled

        over_sampled = over_sample_util.grid_2d_slim_over_sampled_via_mask_from(
            mask_2d=np.array(self.mask),
            pixel_scales=self.mask.pixel_scales,
            sub_size=self.over_sample_size.array.astype("int"),
            origin=self.mask.origin,
        )

        self._over_sampled = Grid2DIrregular(values=over_sampled)

        return self._over_sampled

    @classmethod
    def no_mask(
        cls,
        values: Union[np.ndarray, List],
        pixel_scales: ty.PixelScales,
        shape_native: Tuple[int, int] = None,
        origin: Tuple[float, float] = (0.0, 0.0),
        over_sample_size: Union[int, Array2D] = 4,
    ) -> "Grid2D":
        """
        Create a Grid2D (see *Grid2D.__new__*) by inputting the grid coordinates in 1D or 2D, automatically
        determining whether to use the 'manual_slim' or 'manual_native' methods.

        From 1D input the method cannot determine the 2D shape of the grid and its mask, thus the shape_native must be
        input into this method. The mask is setup as a unmasked `Mask2D` of shape_native.

        The 2D shape of the grid and its mask are determined from the input grid and the mask is setup as an
        unmasked `Mask2D` of shape_native.

        Parameters
        ----------
        values
            The (y,x) coordinates of the grid input as an ndarray of shape [total_unmasked_pixels, 2]
            or a list of lists.
        shape_native
            The 2D shape of the mask the grid is paired with.
        pixel_scales
            The (y,x) arcsecond-to-pixel units conversion factor of every pixel. If this is input as a `float`,
            it is converted to a (float, float).
        origin
            The origin of the grid's mask.
        """

        pixel_scales = geometry_util.convert_pixel_scales_2d(pixel_scales=pixel_scales)

        values = grid_2d_util.convert_grid(grid=values)

        if len(values.shape) == 2:
            grid_2d_util.check_grid_slim(grid=values, shape_native=shape_native)
        else:
            shape_native = (
                int(values.shape[0]),
                int(values.shape[1]),
            )

        mask = Mask2D.all_false(
            shape_native=shape_native,
            pixel_scales=pixel_scales,
            origin=origin,
        )

        return Grid2D(
            values=np.array(values),
            mask=mask,
            over_sample_size=over_sample_size,
        )

    @classmethod
    def from_yx_1d(
        cls,
        y: Union[np.ndarray, List],
        x: np.ndarray,
        shape_native: Tuple[int, int],
        pixel_scales: ty.PixelScales,
        origin: Tuple[float, float] = (0.0, 0.0),
        over_sample_size: Union[int, Array2D] = 4,
    ) -> "Grid2D":
        """
        Create a Grid2D (see *Grid2D.__new__*) by inputting the grid coordinates as 1D y and x values.

        From 1D input the method cannot determine the 2D shape of the grid and its mask, thus the shape_native must be
        input into this method. The mask is setup as a unmasked `Mask2D` of shape_native.

        Parameters
        ----------
        y or list
            The y coordinates of the grid input as an ndarray of shape [total_coordinates] or list.
        x or list
            The x coordinates of the grid input as an ndarray of shape [total_coordinates] or list.
        shape_native
            The 2D shape of the mask the grid is paired with.
        pixel_scales
            The (y,x) arcsecond-to-pixel units conversion factor of every pixel. If this is input as a `float`,
            it is converted to a (float, float).
        origin
            The origin of the grid's mask.

        Examples
        --------

        .. code-block:: python

            import autoarray as aa

            # Make Grid2D from input np.ndarray.

            grid_2d = aa.Grid2D.from_yx_1d(
                y=np.array([1.0, 3.0, 5.0, 7.0]),
                x=np.array([2.0, 4.0, 6.0, 8.0]),
                shape_native=(2, 2),
                pixel_scales=1.0,
            )

            # Make Grid2D from input list.

           grid_2d = aa.Grid2D.from_yx_1d(
                y=[1.0, 3.0, 5.0, 7.0],
                x=[2.0, 4.0, 6.0, 8.0],
                shape_native=(2, 2),
                pixel_scales=1.0,
            )

            # Print grid's slim (masked 1D data representation) and
            # native (masked 2D data representation)

            print(grid_2d.slim)
            print(grid_2d.native)
        """
        if type(y) is list:
            y = np.asarray(y)

        if type(x) is list:
            x = np.asarray(x)

        return cls.no_mask(
            values=np.stack((y, x), axis=-1),
            shape_native=shape_native,
            pixel_scales=pixel_scales,
            origin=origin,
            over_sample_size=over_sample_size,
        )

    @classmethod
    def from_yx_2d(
        cls,
        y: Union[np.ndarray, List],
        x: Union[np.ndarray, List],
        pixel_scales: ty.PixelScales,
        origin: Tuple[float, float] = (0.0, 0.0),
        over_sample_size: Union[int, Array2D] = 4,
    ) -> "Grid2D":
        """
        Create a Grid2D (see *Grid2D.__new__*) by inputting the grid coordinates as 2D y and x values.

        The 2D shape of the grid and its mask are determined from the input grid and the mask is setup as an
        unmasked `Mask2D` of shape_native.

        Parameters
        ----------
        y or list
            The y coordinates of the grid input as an ndarray of shape [total_coordinates] or list.
        x or list
            The x coordinates of the grid input as an ndarray of shape [total_coordinates] or list.
        pixel_scales
            The (y,x) arcsecond-to-pixel units conversion factor of every pixel. If this is input as a `float`,
            it is converted to a (float, float).
        origin
            The origin of the grid's mask.

        Examples
        --------

        .. code-block:: python

            import autoarray as aa

            # Make Grid2D from input list(s).

            grid_2d = aa.Grid2D.from_yx_2d(
                y=[[1.0], [3.0]],
                x=[[2.0], [4.0]],
                pixel_scales=1.0
            )
        """
        if type(y) is list:
            y = np.asarray(y)

        if type(x) is list:
            x = np.asarray(x)

        return cls.no_mask(
            values=np.stack((y, x), axis=-1),
            pixel_scales=pixel_scales,
            origin=origin,
            over_sample_size=over_sample_size,
        )

    @classmethod
    def from_extent(
        cls,
        extent: Tuple[float, float, float, float],
        shape_native: Tuple[int, int],
        over_sample_size: Union[int, Array2D] = 4,
    ) -> "Grid2D":
        """
        Create a Grid2D (see *Grid2D.__new__*) by inputting the extent of the (y,x) grid coordinates as an input
        (x0, x1, y0, y1) tuple.

        The (y,x) `shape_native` in pixels is also input which determines the resolution of the `Grid2D`. The origin of
        the grid's mask is the centre of the extent.

        (The **PyAutoArray** API typically uses a (y,x) notation, however extent variables begin with x currently.
        This will be updated in a future release):

        extent = (x0, x1, y0, y1) = (2.0, 4.0, -2.0, 6.0)
        shape_native = (y,x) = (10, 20)

        Parameters
        ----------
        extent
            The (x0, x1, y0, y1) extent of the grid in scaled coordinates over which the grid is created.
        shape_native
            The 2D shape of the grid that is created within this extent.
        pixel_scales
            The (y,x) arcsecond-to-pixel units conversion factor of every pixel. If this is input as a `float`,
            it is converted to a (float, float).
        origin
            The origin of the grid's mask.
        """

        x0, x1, y0, y1 = extent

        ys = np.linspace(y1, y0, shape_native[0])
        xs = np.linspace(x0, x1, shape_native[1])

        xs_grid, ys_grid = np.meshgrid(xs, ys)

        xs_grid_1d = xs_grid.ravel()
        ys_grid_1d = ys_grid.ravel()

        grid_2d = np.vstack((ys_grid_1d, xs_grid_1d)).T

        grid_2d = grid_2d.reshape((shape_native[0], shape_native[1], 2))

        pixel_scales = (
            abs(grid_2d[0, 0, 0] - grid_2d[1, 0, 0]),
            abs(grid_2d[0, 0, 1] - grid_2d[0, 1, 1]),
        )

        return Grid2D.no_mask(
            values=grid_2d,
            pixel_scales=pixel_scales,
            origin=((y0 + y1) / 2.0, (x0 + x1) / 2.0),
            over_sample_size=over_sample_size,
        )

    @classmethod
    def uniform(
        cls,
        shape_native: Tuple[int, int],
        pixel_scales: ty.PixelScales,
        origin: Tuple[float, float] = (0.0, 0.0),
        over_sample_size: Union[int, Array2D] = 4,
        respect_small_datasets: bool = True,
    ) -> "Grid2D":
        """
        Create a `Grid2D` (see *Grid2D.__new__*) as a uniform grid of (y,x) values given an input `shape_native` and
        `pixel_scales` of the grid:

        Parameters
        ----------
        shape_native
            The 2D shape of the uniform grid and the mask that it is paired with.
        pixel_scales
            The (y,x) scaled units to pixel units conversion factors of every pixel. If this is input as a `float`,
            it is converted to a (float, float) tuple.
        origin
            The origin of the grid's mask.
        respect_small_datasets
            When ``PYAUTO_SMALL_DATASETS=1`` is set, grids larger than 16x16 are silently shrunk to
            ``(16, 16)`` at ``pixel_scales=0.6`` to keep smoke runs fast. Pass ``False`` to opt out
            of that shrink for grids whose spatial extent is load-bearing for the script (e.g. a
            visualization asserting cluster-scale critical curves at ~30-50").
        """
        if respect_small_datasets and os.environ.get("PYAUTO_SMALL_DATASETS") == "1":
            if shape_native[0] > 16 or shape_native[1] > 16:
                shape_native = (16, 16)
                pixel_scales = 0.6

        pixel_scales = geometry_util.convert_pixel_scales_2d(pixel_scales=pixel_scales)

        grid_slim = grid_2d_util.grid_2d_slim_via_shape_native_from(
            shape_native=shape_native,
            pixel_scales=pixel_scales,
            origin=origin,
        )

        return cls.no_mask(
            values=grid_slim,
            shape_native=shape_native,
            pixel_scales=pixel_scales,
            origin=origin,
            over_sample_size=over_sample_size,
        )

    @classmethod
    def bounding_box(
        cls,
        bounding_box: np.ndarray,
        shape_native: Tuple[int, int],
        buffer_around_corners: bool = False,
        over_sample_size: Union[int, Array2D] = 4,
    ) -> "Grid2D":
        """
        Create a Grid2D (see *Grid2D.__new__*) from an input bounding box with coordinates [y_min, y_max, x_min, x_max],
        where the shape_native is used to compute the (y,x) grid values within this bounding box.

        If buffer_around_corners=True, the grid's (y,x) values fully align with the input bounding box values. This
        means the mask's edge pixels extend beyond the bounding box by pixel_scale/2.0. If buffer_around_corners=False,
        the grid (y,x) coordinates are defined within the bounding box such that the mask's edge pixels align with
        the bouning box.

        Parameters
        ----------
        shape_native
            The 2D shape of the uniform grid and the mask that it is paired with.
        pixel_scales
            The (y,x) arcsecond-to-pixel units conversion factor of every pixel. If this is input as a `float`,
            it is converted to a (float, float).
        origin
            The origin of the grid's mask.
        buffer_around_corners
            Whether the grid is buffered such that the (y,x) values in the centre of its masks' edge pixels align
            with the input bounding box values.
        """
        y_min, y_max, x_min, x_max = bounding_box

        if not buffer_around_corners:
            pixel_scales = (
                (y_max - y_min) / (shape_native[0]),
                (x_max - x_min) / (shape_native[1]),
            )

        else:
            pixel_scales = (
                (y_max - y_min) / (shape_native[0] - 1),
                (x_max - x_min) / (shape_native[1] - 1),
            )
        origin = ((y_max + y_min) / 2.0, (x_max + x_min) / 2.0)

        return cls.uniform(
            shape_native=shape_native,
            pixel_scales=pixel_scales,
            origin=origin,
            over_sample_size=over_sample_size,
        )

    @classmethod
    def from_mask(
        cls,
        mask: Mask2D,
        over_sample_size: Union[int, Array2D] = 4,
        xp=np,
    ) -> "Grid2D":
        """
        Create a Grid2D (see *Grid2D.__new__*) from a mask, where only unmasked pixels are included in the grid (if the
        grid is represented in its native 2D masked values are (0.0, 0.0)).

        The mask's pixel_scales and origin properties are used to compute the grid (y,x) coordinates.

        Parameters
        ----------
        mask
            The mask whose masked pixels are used to setup the grid.
        """

        grid_2d = grid_2d_util.grid_2d_slim_via_mask_from(
            mask_2d=mask.array,
            pixel_scales=mask.pixel_scales,
            origin=mask.origin,
            xp=xp,
        )

        return Grid2D(
            values=grid_2d, mask=mask, over_sample_size=over_sample_size, xp=xp
        )

    @classmethod
    def from_fits(
        cls,
        file_path: Union[Path, str],
        pixel_scales: ty.PixelScales,
        origin: Tuple[float, float] = (0.0, 0.0),
        over_sample_size: Union[int, Array2D] = 4,
    ) -> "Grid2D":
        """
        Load a ``Grid2D`` from a .fits file (hdu 0) storing its native ``(total_y_pixels, total_x_pixels, 2)``
        array of (y,x) coordinates.

        The rows are loaded as stored. Unlike ``Array2D.from_fits`` there is no ``orientation`` input: the stored
        values are (y,x) coordinates in some frame, and reversing the rows cannot tell what that frame is (the
        sign of y, the origin), so a grid is never re-oriented on load. Grids written by PyAutoArray are already
        in its native order; for a north-up image, load the image with ``orientation`` and build the grid from it.

        Parameters
        ----------
        file_path
            The path of the .fits file, including the `.fits` extension.
        pixel_scales
            The (y,x) scaled units to pixel units conversion factors of every pixel.
        origin
            The (y,x) scaled units origin of the grid's coordinate system.
        over_sample_size
            The over sampling scheme size of the grid.
        """
        grid_2d = ndarray_via_fits_from(file_path=file_path, hdu=0)

        return Grid2D.no_mask(
            values=grid_2d,
            pixel_scales=pixel_scales,
            origin=origin,
            over_sample_size=over_sample_size,
        )

    @classmethod
    def blurring_grid_from(
        cls,
        mask: Mask2D,
        kernel_shape_native: Tuple[int, int],
        over_sample_size: Union[int, Array2D] = 4,
    ) -> "Grid2D":
        """
        Setup a blurring-grid from a mask, where a blurring grid consists of all pixels that are masked (and
        therefore have their values set to (0.0, 0.0)), but are close enough to the unmasked pixels that their values
        will be convolved into the unmasked those pixels. This when computing images from
        light profile objects.

        The mask's pixel_scales and origin properties are used to compute the blurring grid's (y,x)
        coordinates.

        For example, if our mask is as follows:

        .. code-block:: bash

             x x x x x x x x x xI
             x x x x x x x x x xI     This is an imaging.Mask2D, where
             x x x x x x x x x xI
             x x x x x x x x x xI     x = `True` (Pixel is masked and excluded from lens)
             x x x O O O x x x xI     O = `False` (Pixel is not masked and included in lens)
             x x x O O O x x x xI
             x x x O O O x x x xI
             x x x x x x x x x xI
             x x x x x x x x x xI
             x x x x x x x x x xI

        For a PSF of shape (3,3), the following blurring mask is computed (noting that only pixels that are direct
        neighbors of the unmasked pixels above will blur light into an unmasked pixel)

        .. code-block:: bash

             x x x x x x x x xI     This is an example grid.Mask2D, where
             x x x x x x x x xI
             x x O O O O O x xI     x = `True` (Pixel is masked and excluded from lens)
             x x O x x x O x xI     O = `False` (Pixel is not masked and included in lens)
             x x O x x x O x xI
             x x O x x x O x xI
             x x O O O O O x xI
             x x x x x x x x xI
             x x x x x x x x xI

        Thus, the blurring grid coordinates and indexes will be as follows

        .. code-block:: bash

            pixel_scales = 1.0"

            positive    negative
                                                                y     x                          y     x
             x x x  x  x  x  x  x xI  I   blurring_grid[0] = [2.0, -2.0]  blurring_grid[9] =  [-1.0, -2.0]
             x x x  x  x  x  x  x xI  I   blurring_grid[1] = [2.0, -1.0]  blurring_grid[10] = [-1.0,  2.0]
             x xI0 I1 I2 I3 I4  x xI pos  blurring_grid[2] = [2.0,  0.0]  blurring_grid[11] = [-2.0, -2.0]
             x xI5  x  x  x I6  x xI  y   blurring_grid[3] = [2.0,  1.0]  blurring_grid[12] = [-2.0, -1.0]
             x xI7  x  x  x I8  x xI  I   blurring_grid[4] = [2.0,  2.0]  blurring_grid[13] = [-2.0,  0.0]
             x xI9  x  x  x I10 x xI neg  blurring_grid[5] = [1.0, -2.0]  blurring_grid[14] = [-2.0,  1.0]
             x xI11I12I13I14I15 x xI  I   blurring_grid[6] = [1.0,  2.0]  blurring_grid[15] = [-2.0,  2.0]
             x x x  x  x  x  x  x xI  I   blurring_grid[7] = [0.0, -2.0]
             x x x  x  x  x  x  x xI  I   blurring_grid[8] = [0.0,  2.0]

        For a PSF of shape (5,5), the following blurring mask is computed (noting that pixels are 2 pixels from a
        direct unmasked pixels now blur light into an unmasked pixel)

        .. code-block:: bash

             x x x x x x x x xI     This is an example grid.Mask2D, where
             xIoIoIoIoIoIoIo xI
             xIoIoIoIoIoIoIo xI     x = `True` (Pixel is masked and excluded from lens)
             xIoIo x x xIoIo xI     O = `False` (Pixel is not masked and included in lens)
             xIoIo x x xIoIo xI
             xIoIo x x xIoIo xI
             xIoIoIoIoIoIoIo xI
             xIoIoIoIoIoIoIo xI
             x x x x x x x x xI

        Parameters
        ----------
        mask
            The mask whose masked pixels are used to setup the blurring grid.
        kernel_shape_native
            The 2D shape of the kernel which convolves signal from masked pixels to unmasked pixels.
        """

        blurring_mask = mask.derive_mask.blurring_from(
            kernel_shape_native=kernel_shape_native, allow_padding=True
        )

        return cls.from_mask(
            mask=blurring_mask,
            over_sample_size=over_sample_size,
        )

    def subtracted_from(
        self, offset: Tuple[(float, float), np.ndarray], xp=np
    ) -> "Grid2D":

        mask = Mask2D(
            mask=self.mask,
            pixel_scales=self.pixel_scales,
            origin=(self.origin[0] - offset[0], self.origin[1] - offset[1]),
        )

        return Grid2D(
            values=self - xp.array(offset),
            mask=mask,
            over_sample_size=self.over_sample_size,
            over_sampled=self.over_sampled - xp.array(offset),
            over_sampler=self.over_sampler,
        )

    def subtracted_and_rotated_from(
        self, offset: Tuple[float, float], angle: float, xp=np, linear_map=None
    ) -> "Grid2D":
        """
        Return a new Grid2D where the (y, x) coordinates of this grid have an offset subtracted
        and are then rotated counter-clockwise by ``angle`` (in degrees) about the offset point.

        Order: shift first, then rotate. With ``offset = (oy, ox)`` and ``angle = theta`` (degrees):

          (y', x') = (y - oy, x - ox)
          y'' = y' cos(theta) + x' sin(theta)
          x'' = x' cos(theta) - y' sin(theta)

        If a 2x2 ``linear_map`` ``L`` (in ``(y, x)`` order) is given, it is applied to the shifted
        coordinates before the rotation, ``p'' = R(theta) L (p - offset)``. ``linear_map=None`` is
        the identity and leaves the arithmetic exactly as above.

        __Trace-time constant__

        When ``offset`` and ``angle`` are concrete numbers -- which they are unless a
        fit leaves ``grid_offset`` / ``grid_rotation_angle`` free -- the whole
        calculation is a constant, and on the JAX backend it is evaluated eagerly
        inside ``jax.ensure_compile_time_eval()`` rather than staged into the jaxpr
        (see :func:`_compile_time_eval_context`). The returned grid is then a concrete
        ``jax.Array``, which is what allows the fixed-geometry deflection memo
        downstream to fold its field out of the trace. The arithmetic is unchanged.

        Parameters
        ----------
        offset
            The (y, x) offset subtracted from every grid coordinate before rotation.
        angle
            The rotation angle in degrees. Positive values rotate counter-clockwise.
        linear_map
            An optional 2x2 matrix in ``(y, x)`` order applied after the shift and before the rotation.
        """
        with _compile_time_eval_context(
            offset=offset, angle=angle, xp=xp, linear_map=linear_map
        ):
            offset_array = xp.array(offset)
            angle_rad = xp.deg2rad(angle)
            cos_a = xp.cos(angle_rad)
            sin_a = xp.sin(angle_rad)

            if linear_map is not None:
                linear_map_transpose = xp.asarray(linear_map).T

            def _shift_and_rotate(grid_array):
                shifted = grid_array - offset_array
                if linear_map is not None:
                    shifted = shifted @ linear_map_transpose
                sy = shifted[:, 0]
                sx = shifted[:, 1]
                ry = sx * sin_a + sy * cos_a
                rx = sx * cos_a - sy * sin_a
                return xp.stack((ry, rx), axis=-1)

            grid_rotated = _shift_and_rotate(self.array)
            over_sampled_rotated = _shift_and_rotate(self.over_sampled.array)

        # The same pixels on a shifted origin: the sky frame of the mask is kept, so images the fit computes on
        # this grid (model data, model images) are in the dataset's frame.
        mask = Mask2D(
            mask=self.mask,
            pixel_scales=self.pixel_scales,
            origin=(self.origin[0] - offset[0], self.origin[1] - offset[1]),
            sky_frame=getattr(self.mask, "sky_frame", "unknown"),
        )

        return Grid2D(
            values=grid_rotated,
            mask=mask,
            over_sample_size=self.over_sample_size,
            over_sampled=Grid2DIrregular(over_sampled_rotated),
            over_sampler=self.over_sampler,
        )

    @property
    def slim(self) -> "Grid2D":
        """
        Return a `Grid2D` where the data is stored its `slim` representation, which is an ndarray of shape
        [total_unmasked_pixels, 2].

        If it is already stored in its `slim` representation  it is returned as it is. If not, it is  mapped from
        `native` to `slim` and returned as a new `Grid2D`.
        """
        return Grid2D(
            values=self,
            mask=self.mask,
            over_sample_size=self.over_sample_size,
        )

    @property
    def native(self) -> "Grid2D":
        """
        Return a `Grid2D` where the data is stored in its `native` representation, which has shape
        [total_y_pixels, total_x_pixels, 2].

        If it is already stored in its `native` representation it is return as it is. If not, it is mapped from
        `slim` to `native` and returned as a new `Grid2D`.

        This method is used in the child `Grid2D` classes to create their `native` properties.
        """
        return Grid2D(
            values=self,
            mask=self.mask,
            over_sample_size=self.over_sample_size,
            store_native=True,
        )

    @property
    def flipped(self) -> "Grid2D":
        """
        Return the grid as an ndarray of shape [total_unmasked_pixels, 2] with flipped values such that coordinates
        are given as (x,y) values.

        This is used to interface with Python libraries that require the grid in (x,y) format.
        """
        return self.with_new_array(np.fliplr(self.array))

    @property
    def in_radians(self) -> "Grid2D":
        """
        Return the grid as an ndarray where all (y,x) values are converted to Radians.

        This grid is used by the interferometer module.
        """
        return (self * np.pi) / 648000.0

    def grid_2d_via_deflection_grid_from(self, deflection_grid: "Grid2D") -> "Grid2D":
        """
        Returns a new Grid2D from this grid, where the (y,x) coordinates of this grid have a grid of (y,x) values,
        termed the deflection grid, subtracted from them to determine the new grid of (y,x) values.

        This is used by PyAutoLens to perform grid ray-tracing.

        Parameters
        ----------
        deflection_grid
            The grid of (y,x) coordinates which is subtracted from this grid.
        """
        return Grid2D(
            values=self - deflection_grid,
            mask=self.mask,
            over_sample_size=self.over_sample_size,
        )

    def blurring_grid_via_kernel_shape_from(
        self, kernel_shape_native: Tuple[int, int]
    ) -> "Grid2D":
        """
        Returns the blurring grid from a grid, via an input 2D kernel shape.

        For a full description of blurring grids, checkout *blurring_grid_from*.

        Parameters
        ----------
        kernel_shape_native
            The 2D shape of the kernel which convolves signal from masked pixels to unmasked pixels.
        """

        return Grid2D.blurring_grid_from(
            mask=self.mask,
            kernel_shape_native=kernel_shape_native,
            over_sample_size=1,
        )

    def grid_with_coordinates_within_distance_removed_from(
        self, coordinates: Union[np.ndarray, List], distance: float
    ) -> "Grid2D":
        """Remove all coordinates from this Grid2D which are within a certain distance of an input list of coordinates.

        For example, if the grid has the coordinate (0.0, 0.0) and coordinates=[(0.0, 0.0)], distance=0.1 is input into
        this function, a new Grid2D will be created which removes the coordinate (0.0, 0.0).

        Parameters
        ----------
        coordinates : [(float, float)]
            The list of coordinates which are removed from the grid if they are within the distance threshold.
        distance
            The distance threshold that coordinates are removed if they are within that of the input coordinates.
        """

        if not isinstance(coordinates, list):
            coordinates = [coordinates]

        distance_mask = np.full(fill_value=False, shape=self.shape_native)

        for coordinate in coordinates:
            distances = self.distances_to_coordinate_from(coordinate=coordinate)

            distance_mask += distances.native < distance

        mask = Mask2D(
            mask=np.array(distance_mask),
            pixel_scales=self.pixel_scales,
            origin=self.origin,
        )

        return Grid2D.from_mask(
            mask=mask,
            over_sample_size=self.over_sample_size.apply_mask(mask=mask),
        )

    def squared_distances_to_coordinate_from(
        self, coordinate: Tuple[float, float] = (0.0, 0.0)
    ) -> Array2D:
        """
        Returns the squared distance of every coordinate on the grid from an input coordinate.

        Parameters
        ----------
        coordinate
            The (y,x) coordinate from which the squared distance of every grid (y,x) coordinate is computed.
        """
        squared_distances = self._xp.square(
            self.array[:, 0] - coordinate[0]
        ) + self._xp.square(self.array[:, 1] - coordinate[1])

        return Array2D(values=squared_distances, mask=self.mask)

    def distances_to_coordinate_from(
        self, coordinate: Tuple[float, float] = (0.0, 0.0)
    ) -> Array2D:
        """
        Returns the distance of every coordinate on the grid from an input (y,x) coordinate.

        Parameters
        ----------
        coordinate
            The (y,x) coordinate from which the distance of every grid (y,x) coordinate is computed.
        """
        squared_distance = self.squared_distances_to_coordinate_from(
            coordinate=coordinate
        )
        distances = self._xp.sqrt(squared_distance.array)
        return Array2D(values=distances, mask=self.mask)

    def grid_2d_radial_projected_shape_slim_from(
        self, centre: Tuple[float, float] = (0.0, 0.0)
    ) -> int:
        """
        The function `grid_scaled_2d_slim_radial_projected_from()` determines a projected radial grid of points from a
        2D region of coordinates defined by an extent [xmin, xmax, ymin, ymax] and with a (y,x) centre.

        To do this, the function first performs these 3 steps:

        1) Given the region defined by the extent [xmin, xmax, ymin, ymax], the algorithm finds the longest 1D distance
           of the 4 paths from the (y,x) centre to the edge of the region (e.g. following the positive / negative y and
           x axes).

        2) Use the pixel-scale corresponding to the direction chosen (e.g. if the positive x-axis was the longest, the
           pixel_scale in the x dimension is used).

        3) Determine the number of pixels between the centre and the edge of the region using the longest path between
           the two chosen above.

        A schematic is shown below:

        .. code-block:: bash

            -------------------
            |                 |
            |<- - -  - ->x    | x = centre
            |                 | <-> = longest radial path from centre to extent edge
            |                 |
            -------------------

        Using the centre x above, this function finds the longest radial path to the edge of the extent window.

        This function returns the integer number of pixels given by this radial grid, which is then used to create
        the radial grid.

        Parameters
        ----------
        extent
            The extent of the grid the radii grid is computed using, with format [xmin, xmax, ymin, ymax]
        centre : (float, flloat)
            The (y,x) central coordinate which the radial grid is traced outwards from.
        pixel_scales
            The (y,x) scaled units to pixel units conversion factor of the 2D mask array.

        Returns
        -------
        int
            The 1D integer shape of a radial set of points sampling the longest distance from the centre to the edge of the
            extent in along the positive x-axis.
        """

        return grid_2d_util._radial_projected_shape_slim_from(
            extent=self.geometry.extent,
            centre=centre,
            pixel_scales=self.mask.pixel_scales,
        )

    def grid_2d_radial_projected_from(
        self,
        centre: Tuple[float, float] = (0.0, 0.0),
        angle: float = 0.0,
        shape_slim: Optional[int] = 0,
        remove_projected_centre: bool = False,
    ) -> Grid2DIrregular:
        """
        Determine a projected radial grid of points from a 2D region of coordinates defined by an
        extent [xmin, xmax, ymin, ymax] and with a (y,x) centre.

        This functions operates as follows:

        1) Given the region defined by the extent [xmin, xmax, ymin, ymax], the algorithm finds the longest 1D distance
           of the 4 paths from the (y,x) centre to the edge of the region e.g. following the positive / negative y and
           x axes.

        2) Use the pixel-scale corresponding to the direction chosen e.g. if the positive x-axis was the longest, the
           pixel_scale in the x dimension is used.

        3) Determine the number of pixels between the centre and the edge of the region using the longest path between
           the two chosen above.

        4) Create a (y,x) grid of radial points where all points are at the centre's y value = 0.0 and the x values
           iterate from the centre in increasing steps of the pixel-scale.

        5) Rotate these radial coordinates by the input `angle` clockwise.

        A schematic is shown below:

        .. code-block:: bash

            -------------------
            |                 |
            |<- - -  - ->x    | x = centre
            |                 | <-> = longest radial path from centre to extent edge
            |                 |
            -------------------

        Parameters
        ----------
        centre
            The (y,x) central coordinate which the radial grid is traced outwards from.
        angle
            The angle with which the radial coordinates are rotated clockwise.

        Returns
        -------
        Grid2DIrregular
            A radial set of points sampling the longest distance from the centre to the edge of the extent in along the
            positive x-axis.
        """

        grid_radial_projected_2d = (
            grid_2d_util.grid_scaled_2d_slim_radial_projected_from(
                extent=self.geometry.extent,
                centre=centre,
                pixel_scales=self.mask.pixel_scales,
                shape_slim=shape_slim,
            )
        )

        grid_radial_projected_2d = geometry_util.transform_grid_2d_to_reference_frame(
            grid_2d=grid_radial_projected_2d, centre=centre, angle=angle
        )

        grid_radial_projected_2d = geometry_util.transform_grid_2d_from_reference_frame(
            grid_2d=grid_radial_projected_2d, centre=centre, angle=0.0
        )

        if remove_projected_centre:
            grid_radial_projected_2d = grid_radial_projected_2d[1:, :]

        return Grid2DIrregular(values=grid_radial_projected_2d)

    @property
    def shape_native_scaled_interior(self) -> Tuple[float, float]:
        """
        The (y,x) interior 2D shape of the grid in scaled units, computed from the minimum and maximum y and x
        values of the grid.

        This differs from the `shape_native_scaled` because the edges of the shape are at the maxima and minima
        of the grid's (y,x) values, whereas the `shape_native_scaled` uses the uniform geometry of the grid and its
        ``pixel_scales``, which means it has a buffer at each edge of half a ``pixel_scale``.
        """
        return (
            np.amax(self[:, 0]) - np.amin(self[:, 0]),
            np.amax(self[:, 1]) - np.amin(self[:, 1]),
        )

    @property
    def scaled_minima(self) -> Tuple:
        """
        The (y,x) minimum values of the grid in scaled units, buffed such that their extent is further than the grid's
        extent.
        """
        return (
            np.amin(self[:, 0]).astype("float"),
            np.amin(self[:, 1]).astype("float"),
        )

    @property
    def scaled_maxima(self) -> Tuple:
        """
        The (y,x) maximum values of the grid in scaled units, buffed such that their extent is further than the grid's
        extent.
        """
        return (
            np.amax(self[:, 0]).astype("float"),
            np.amax(self[:, 1]).astype("float"),
        )

    def extent_with_buffer_from(self, buffer: float = 1.0e-8) -> List[float]:
        """
        The extent of the grid in scaled units returned as a list [x_min, x_max, y_min, y_max], where all values are
        buffed such that their extent is further than the grid's extent..

        This follows the format of the extent input parameter in the matplotlib method imshow (and other methods) and
        is used for visualization in the plot module.
        """
        return [
            self.scaled_minima[1] - buffer,
            self.scaled_maxima[1] + buffer,
            self.scaled_minima[0] - buffer,
            self.scaled_maxima[0] + buffer,
        ]

    def padded_grid_from(
        self, kernel_shape_native: Tuple[int, int], over_sample_size_pad: int = 1
    ) -> "Grid2D":
        """
        When the edge pixels of a mask are unmasked and a convolution is to occur, the signal of edge pixels will
        be 'missing' if the grid is used to evaluate the signal via an analytic function.

        To ensure this signal is included the padded grid is used, which is 'buffed' such that it includes all pixels
        whose signal will be convolved into the unmasked pixels given the 2D kernel shape.

        If the grid was shifted, rotated or linearly mapped (e.g. `subtracted_and_rotated_from`, or `grid - offset`)
        the padded grid is transformed in the same way, so it extends this grid's own coordinates. Any other change
        of the coordinates (e.g. ray-tracing) cannot be extended beyond the edge and raises a `GridException`.

        Parameters
        ----------
        kernel_shape_native
            The 2D shape of the kernel which convolves signal from masked pixels to unmasked pixels.
        over_sample_size_pad
            The over sample size of the pixels which are added, and of masked pixels. An over-sampled PSF
            convolution requires its own over sample size here, because it needs one everywhere in the grid.
        """
        if kernel_shape_native[0] % 2 == 0 or kernel_shape_native[1] % 2 == 0:
            raise exc.KernelException("Convolver Convolver must be odd")

        shape = self.mask.shape

        padded_shape = (
            shape[0] + kernel_shape_native[0] - 1,
            shape[1] + kernel_shape_native[1] - 1,
        )

        padded_mask = Mask2D.all_false(
            shape_native=padded_shape,
            pixel_scales=self.mask.pixel_scales,
            origin=self.origin,
        )

        pad_width = tuple(
            ((padded - original) // 2,) * 2
            for padded, original in zip(padded_shape, shape)
        )

        over_sample_size = np.pad(
            np.asarray(self.over_sample_size.native.array),
            pad_width,
            mode="constant",
            constant_values=over_sample_size_pad,
        )

        over_sample_size[over_sample_size == 0] = over_sample_size_pad

        padded_grid = Grid2D.from_mask(
            mask=padded_mask, over_sample_size=over_sample_size
        )

        # The grid of the mask, which this grid equals unless its coordinates were transformed.
        uniform = np.asarray(Grid2D.from_mask(mask=self.mask, over_sample_size=1).array)
        values = np.asarray(self.array)

        if np.allclose(values, uniform, rtol=0.0, atol=1.0e-8):
            return padded_grid

        design = np.column_stack((uniform, np.ones(len(uniform))))
        affine, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)

        if rank < 3 or not np.allclose(design @ affine, values, rtol=0.0, atol=1.0e-8):
            raise exc.GridException(
                "A grid can only be padded if its (y,x) coordinates are those of a uniform grid, or a uniform grid "
                "which has been shifted, rotated or linearly mapped (e.g. by a `DatasetModel`), because these are the "
                "only coordinates which can be extended beyond its edge. Pad the uniform grid before transforming it "
                "in any other way (e.g. ray-tracing)."
            )

        def transformed_from(array):
            return np.asarray(array) @ affine[:2] + affine[2]

        return Grid2D(
            values=transformed_from(padded_grid.array),
            mask=padded_mask,
            over_sample_size=over_sample_size,
            over_sampled=Grid2DIrregular(
                transformed_from(padded_grid.over_sampled.array)
            ),
            over_sampler=padded_grid.over_sampler,
        )

    @property
    def is_uniform(self) -> bool:
        """
        Returns if the grid is uniform, where a uniform grid is defined as a grid where all pixels are separated by
        the same pixel-scale in both the y and x directions.

        The method does not check if the x coordinates are uniformly spaced, only the y coordinates, under the
        assumption that no calculation will be performed on a grid where the y coordinates are uniformly spaced but the
        x coordinates are not. If such a case arises, the method should be updated to check both the y and x coordinates.

        Returns
        -------
        Whether the grid is uniform.
        """

        y_diff = self[:, 0][:-1] - self[:, 0][1:]
        y_diff = y_diff[y_diff != 0]

        if any(abs(y_diff - self.pixel_scales[0]) > 1.0e-8):
            return False

        return True

    def apply_over_sampling(
        self, over_sample_size: Union[int, np.ndarray]
    ) -> "AbstractDataset":
        """
        Apply new over sampling to the grid.

        This method is used to change the over sampling of the grid, for example when the user wishes to perform
        over sampling with a higher sub grid size.

        Parameters
        ----------
        over_sample_size
            The over sampling scheme size, which divides the grid into a sub grid of smaller pixels when computing
            values (e.g. images) from the grid to approximate the 2D line integral of the amount of light that falls
            into each pixel.
        """
        if not self.is_uniform:
            raise exc.GridException(
                """
                Cannot apply over sampling to a Grid2D which is not uniform.
                """
            )

        return Grid2D(
            values=self,
            mask=self.mask,
            over_sample_size=over_sample_size,
        )
