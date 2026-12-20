from autoarray.inversion.mesh.mesh.rectangular_rtu_adapt_density import (
    RectangularRTUAdaptDensity,
)


class RectangularUniform(RectangularRTUAdaptDensity):
    """
    A uniform rectangular mesh of pixels used to reconstruct a source on a
    regular grid, with no adaptive weighting.

    The mesh geometry is fixed and defined by a 2D shape
    `(total_y_pixels, total_x_pixels)`. Pixels are indexed in row-major order:

        - Index 0 corresponds to the top-left pixel.
        - Indices increase left-to-right across rows and top-to-bottom
          between rows.

    Each source-plane coordinate is interpolated bilinearly between the four
    surrounding pixel centres of the uniform overlay grid (extrapolating
    linearly beyond the outermost centres), so it contributes to up to four
    pixels.

    Uniform behaviour
    -----------------
    Unlike the adaptive rectangular meshes (`RectangularBilinearAdapt*`, `RectangularRTUAdapt*`), this mesh
    applies no adaptive weighting based on data density or an adapt image.
    All pixels are treated equally in the reconstruction, and the effective
    resolution is determined solely by the fixed mesh geometry and the
    observational constraints.

    This provides a simple and stable baseline reconstruction method,
    particularly useful for controlled experiments or when adaptive
    refinement is not required.

    Edge handling
    -------------
    Boundary (edge) pixels are automatically identified via the mesh
    neighbour structure and may be internally excluded (zeroed) during
    inversion to improve numerical stability and reduce edge artefacts.
    """

    @property
    def zeroed_pixels(self):
        """
        Return the **positive** 1D pixel indices of the symmetric one-pixel edge ring
        of the uniform mesh (row-major, 0 = top-left).

        The uniform mapper has no guard ring (every node, edge nodes included, is
        reached by the data), so the zeroed ring here is a boundary condition on live
        pixels rather than the adaptive meshes' unmapped guard cells.
        """
        import numpy as np

        from autoarray.inversion.mesh.mesh_geometry.rectangular import (
            rectangular_edge_pixel_list_from,
        )

        return np.array(
            rectangular_edge_pixel_list_from(shape_native=self.shape), dtype=int
        )

    @property
    def interpolator_cls(self):
        from autoarray.inversion.mesh.interpolator.rectangular_uniform import (
            InterpolatorRectangularUniform,
        )

        return InterpolatorRectangularUniform

    @property
    def interpolator_kwargs(self) -> dict:
        # The uniform interpolator performs no kernel-CDF adaption and its
        # constructor takes no bandwidth / n_knots arguments.
        return {}
