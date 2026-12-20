import numpy as np
from typing import List, Tuple

from autoarray.geometry.geometry_2d import Geometry2D
from autoarray.inversion.linear_obj.neighbors import Neighbors
from autoarray.inversion.mesh.mesh_geometry.abstract import AbstractMeshGeometry


def rectangular_neighbors_from(
    shape_native: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the 4 (or less) adjacent neighbors of every pixel on a rectangular pixelization as an ndarray of shape
    [total_pixels, 4], called `neighbors`. This uses the uniformity of the rectangular grid's geometry to speed
    up the computation.

    Entries with values of `-1` signify edge pixels which do not have neighbors. This function therefore also returns
    an ndarray with the number of neighbors of every pixel, `neighbors_sizes`, which is iterated over when using
    the `neighbors` ndarray.

    Indexing is defined from the top-left corner rightwards and downwards, whereby the top-left pixel on the 2D array
    corresponds to index 0, the pixel to its right pixel 1, and so on.

    For example, on a 3x3 grid:

    - Pixel 0 is at the top-left and has two neighbors, the pixel to its right  (with index 1) and the pixel below
      it (with index 3). Therefore, the neighbors[0,:] = [1, 3, -1, -1] and neighbors_sizes[0] = 2.

    - Pixel 1 is at the top-middle and has three neighbors, to its left (index 0, right (index 2) and below it
      (index 4). Therefore, neighbors[1,:] = [0, 2, 4, -1] and neighbors_sizes[1] = 3.

    - For pixel 4, the central pixel, neighbors[4,:] = [1, 3, 5, 7] and neighbors_sizes[4] = 4.

    Parameters
    ----------
    shape_native
        The shape of the rectangular 2D pixelization which pixels are defined on.

    Returns
    -------
    The ndarrays containing the 1D index of every pixel's neighbors and the number of neighbors that each pixel has.
    """

    pixels = int(shape_native[0] * shape_native[1])

    neighbors = -1 * np.ones(shape=(pixels, 4))
    neighbors_sizes = np.zeros(pixels)

    neighbors, neighbors_sizes = rectangular_corner_neighbors(
        neighbors=neighbors, neighbors_sizes=neighbors_sizes, shape_native=shape_native
    )
    neighbors, neighbors_sizes = rectangular_top_edge_neighbors(
        neighbors=neighbors, neighbors_sizes=neighbors_sizes, shape_native=shape_native
    )
    neighbors, neighbors_sizes = rectangular_left_edge_neighbors(
        neighbors=neighbors, neighbors_sizes=neighbors_sizes, shape_native=shape_native
    )
    neighbors, neighbors_sizes = rectangular_right_edge_neighbors(
        neighbors=neighbors, neighbors_sizes=neighbors_sizes, shape_native=shape_native
    )
    neighbors, neighbors_sizes = rectangular_bottom_edge_neighbors(
        neighbors=neighbors, neighbors_sizes=neighbors_sizes, shape_native=shape_native
    )
    neighbors, neighbors_sizes = rectangular_central_neighbors(
        neighbors=neighbors, neighbors_sizes=neighbors_sizes, shape_native=shape_native
    )

    return neighbors, neighbors_sizes


def rectangular_corner_neighbors(
    neighbors: np.ndarray, neighbors_sizes: np.ndarray, shape_native: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Updates the `neighbors` and `neighbors_sizes` arrays described in the function
    `rectangular_neighbors_from()` for pixels on the rectangular pixelization that are on the corners.

    Parameters
    ----------
    neighbors
        An array of dimensions [total_pixels, 4] which provides the index of all neighbors of every pixel in
        the rectangular pixelization (entries of -1 correspond to no neighbor).
    neighbors_sizes
        An array of dimensions [total_pixels] which gives the number of neighbors of every pixel in the rectangular
        pixelization.
    shape_native
        The shape of the rectangular 2D pixelization which pixels are defined on.

    Returns
    -------
    The arrays containing the 1D index of every pixel's neighbors and the number of neighbors that each pixel has.
    """

    pixels = int(shape_native[0] * shape_native[1])

    neighbors[0, 0:2] = np.array([1, shape_native[1]])
    neighbors_sizes[0] = 2

    neighbors[shape_native[1] - 1, 0:2] = np.array(
        [shape_native[1] - 2, shape_native[1] + shape_native[1] - 1]
    )
    neighbors_sizes[shape_native[1] - 1] = 2

    neighbors[pixels - shape_native[1], 0:2] = np.array(
        [pixels - shape_native[1] * 2, pixels - shape_native[1] + 1]
    )
    neighbors_sizes[pixels - shape_native[1]] = 2

    neighbors[pixels - 1, 0:2] = np.array([pixels - shape_native[1] - 1, pixels - 2])
    neighbors_sizes[pixels - 1] = 2

    return neighbors, neighbors_sizes


def rectangular_top_edge_neighbors(
    neighbors: np.ndarray, neighbors_sizes: np.ndarray, shape_native: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Updates the `neighbors` and `neighbors_sizes` arrays described in the function
    `rectangular_neighbors_from()` for pixels on the rectangular pixelization that are on the top edge.

    Parameters
    ----------
    neighbors
        An array of dimensions [total_pixels, 4] which provides the index of all neighbors of every pixel in
        the rectangular pixelization (entries of -1 correspond to no neighbor).
    neighbors_sizes
        An array of dimensions [total_pixels] which gives the number of neighbors of every pixel in the rectangular
        pixelization.
    shape_native
        The shape of the rectangular 2D pixelization which pixels are defined on.

    Returns
    -------
    The arrays containing the 1D index of every pixel's neighbors and the number of neighbors that each pixel has.
    """
    """
    Vectorized version of the top edge neighbor update using NumPy arithmetic.
    """
    # Pixels along the top edge, excluding corners
    top_edge_pixels = np.arange(1, shape_native[1] - 1)

    neighbors[top_edge_pixels, 0] = top_edge_pixels - 1
    neighbors[top_edge_pixels, 1] = top_edge_pixels + 1
    neighbors[top_edge_pixels, 2] = top_edge_pixels + shape_native[1]
    neighbors_sizes[top_edge_pixels] = 3

    return neighbors, neighbors_sizes


def rectangular_left_edge_neighbors(
    neighbors: np.ndarray, neighbors_sizes: np.ndarray, shape_native: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Updates the `neighbors` and `neighbors_sizes` arrays described in the function
    `rectangular_neighbors_from()` for pixels on the rectangular pixelization that are on the left edge.

    Parameters
    ----------
    neighbors
        An array of dimensions [total_pixels, 4] which provides the index of all neighbors of every pixel in
        the rectangular pixelization (entries of -1 correspond to no neighbor).
    neighbors_sizes
        An array of dimensions [total_pixels] which gives the number of neighbors of every pixel in the rectangular
        pixelization.
    shape_native
        The shape of the rectangular 2D pixelization which pixels are defined on.

    Returns
    -------
    The arrays containing the 1D index of every pixel's neighbors and the number of neighbors that each pixel has.
    """
    # Row indices (excluding top and bottom corners)
    rows = np.arange(1, shape_native[0] - 1)

    # Convert to flat pixel indices for the left edge (first column)
    pixel_indices = rows * shape_native[1]

    neighbors[pixel_indices, 0] = pixel_indices - shape_native[1]
    neighbors[pixel_indices, 1] = pixel_indices + 1
    neighbors[pixel_indices, 2] = pixel_indices + shape_native[1]
    neighbors_sizes[pixel_indices] = 3

    return neighbors, neighbors_sizes


def rectangular_right_edge_neighbors(
    neighbors: np.ndarray, neighbors_sizes: np.ndarray, shape_native: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Updates the `neighbors` and `neighbors_sizes` arrays described in the function
    `rectangular_neighbors_from()` for pixels on the rectangular pixelization that are on the right edge.

    Parameters
    ----------
    neighbors
        An array of dimensions [total_pixels, 4] which provides the index of all neighbors of every pixel in
        the rectangular pixelization (entries of -1 correspond to no neighbor).
    neighbors_sizes
        An array of dimensions [total_pixels] which gives the number of neighbors of every pixel in the rectangular
        pixelization.
    shape_native
        The shape of the rectangular 2D pixelization which pixels are defined on.

    Returns
    -------
    The arrays containing the 1D index of every pixel's neighbors and the number of neighbors that each pixel has.
    """
    # Rows excluding the top and bottom corners
    rows = np.arange(1, shape_native[0] - 1)

    # Flat indices for the right edge pixels
    pixel_indices = rows * shape_native[1] + shape_native[1] - 1

    neighbors[pixel_indices, 0] = pixel_indices - shape_native[1]
    neighbors[pixel_indices, 1] = pixel_indices - 1
    neighbors[pixel_indices, 2] = pixel_indices + shape_native[1]
    neighbors_sizes[pixel_indices] = 3

    return neighbors, neighbors_sizes


def rectangular_bottom_edge_neighbors(
    neighbors: np.ndarray, neighbors_sizes: np.ndarray, shape_native: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Updates the `neighbors` and `neighbors_sizes` arrays described in the function
    `rectangular_neighbors_from()` for pixels on the rectangular pixelization that are on the bottom edge.

    Parameters
    ----------
    neighbors
        An array of dimensions [total_pixels, 4] which provides the index of all neighbors of every pixel in
        the rectangular pixelization (entries of -1 correspond to no neighbor).
    neighbors_sizes
        An array of dimensions [total_pixels] which gives the number of neighbors of every pixel in the rectangular
        pixelization.
    shape_native
        The shape of the rectangular 2D pixelization which pixels are defined on.

    Returns
    -------
    The arrays containing the 1D index of every pixel's neighbors and the number of neighbors that each pixel has.
    """
    n_rows, n_cols = shape_native
    pixels = n_rows * n_cols

    # Horizontal pixel positions along bottom row, excluding corners
    cols = np.arange(1, n_cols - 1)
    pixel_indices = pixels - cols - 1  # Reverse order from right to left

    neighbors[pixel_indices, 0] = pixel_indices - n_cols
    neighbors[pixel_indices, 1] = pixel_indices - 1
    neighbors[pixel_indices, 2] = pixel_indices + 1
    neighbors_sizes[pixel_indices] = 3

    return neighbors, neighbors_sizes


def rectangular_central_neighbors(
    neighbors: np.ndarray, neighbors_sizes: np.ndarray, shape_native: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Updates the `neighbors` and `neighbors_sizes` arrays described in the function
    `rectangular_neighbors_from()` for pixels on the rectangular pixelization that are in the centre and thus have 4
    adjacent neighbors.

    Parameters
    ----------
    neighbors
        An array of dimensions [total_pixels, 4] which provides the index of all neighbors of every pixel in
        the rectangular pixelization (entries of -1 correspond to no neighbor).
    neighbors_sizes
        An array of dimensions [total_pixels] which gives the number of neighbors of every pixel in the rectangular
        pixelization.
    shape_native
        The shape of the rectangular 2D pixelization which pixels are defined on.

    Returns
    -------
    The arrays containing the 1D index of every pixel's neighbors and the number of neighbors that each pixel has.
    """
    n_rows, n_cols = shape_native

    # Grid coordinates excluding edges
    xs = np.arange(1, n_rows - 1)
    ys = np.arange(1, n_cols - 1)

    # 2D grid of central pixel indices
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    pixel_indices = grid_x * n_cols + grid_y
    pixel_indices = pixel_indices.ravel()

    # Compute neighbor indices
    neighbors[pixel_indices, 0] = pixel_indices - n_cols  # Up
    neighbors[pixel_indices, 1] = pixel_indices - 1  # Left
    neighbors[pixel_indices, 2] = pixel_indices + 1  # Right
    neighbors[pixel_indices, 3] = pixel_indices + n_cols  # Down

    neighbors_sizes[pixel_indices] = 4

    return neighbors, neighbors_sizes


def rectangular_edges_from(shape_native, pixel_scales, xp=np):
    """
    Returns all pixel edges for a rectangular grid as a JAX array of shape (N, 4, 2, 2),
    where N = Ny * Nx. Edge order per pixel matches the user's convention:

      0: (x1, y0) -> (x1, y1)
      1: (x1, y1) -> (x0, y1)
      2: (x0, y1) -> (x0, y0)
      3: (x0, y0) -> (x1, y0)

    Notes
    -----
    - x is flipped so that the leftmost column has the largest +x (e.g. centres start at x=+1.0).
    - y increases upward (top row has the most negative y when dy>0).
    """
    Ny, Nx = shape_native
    dy, dx = pixel_scales

    # Grid edge coordinates. Flip x so leftmost column has largest +x, matching your convention.
    x_edges = ((xp.arange(Nx + 1) - Nx / 2) * dx)[::-1]
    y_edges = (xp.arange(Ny + 1) - Ny / 2) * dy

    edges_list = []

    # Pixel order: row-major (y outer, x inner). If you want column-major, swap the loop nesting.
    for j in range(Ny):
        for i in range(Nx):
            y0, y1 = y_edges[i], y_edges[i + 1]
            xa, xb = (
                x_edges[j],
                x_edges[j + 1],
            )  # xa is the "right" boundary in your convention

            # Edge order to match your pytest: [(xa,y0)->(xa,y1), (xa,y1)->(xb,y1), (xb,y1)->(xb,y0), (xb,y0)->(xa,y0)]
            e0 = xp.array([[xa, y0], [xa, y1]])  # "top" in your test (vertical at x=xa)
            e1 = xp.array(
                [[xa, y1], [xb, y1]]
            )  # "right" in your test (horizontal at y=y1)
            e2 = xp.array(
                [[xb, y1], [xb, y0]]
            )  # "bottom" in your test (vertical at x=xb)
            e3 = xp.array(
                [[xb, y0], [xa, y0]]
            )  # "left" in your test (horizontal at y=y0)

            edges_list.append(xp.stack([e0, e1, e2, e3], axis=0))

    return xp.stack(edges_list, axis=0)


def rectangular_edge_pixel_list_from(
    shape_native: Tuple[int, int],
) -> List[int]:
    """
    Returns a list of the 1D indices of all pixels on the edge of a rectangular pixelization,
    based on its 2D shape.

    Parameters
    ----------
    shape_native
        The (rows, cols) shape of the rectangular 2D pixel grid.

    Returns
    -------
    A list of the 1D indices of all edge pixels.
    """
    rows, cols = shape_native

    # Top row
    top = np.arange(0, cols)

    # Bottom row
    bottom = np.arange((rows - 1) * cols, rows * cols)

    # Left column (excluding corners)
    left = np.arange(1, rows - 1) * cols

    # Right column (excluding corners)
    right = (np.arange(1, rows - 1) + 1) * cols - 1

    edge_pixel_indices = np.concatenate([top, left, right, bottom])

    return np.sort(edge_pixel_indices).tolist()


def rectangular_adaptive_guard_pixel_list_from(
    shape_native: Tuple[int, int],
) -> List[int]:
    """
    Returns a list of the 1D indices of the guard pixels of an adaptive rectangular
    mesh (`RectangularBilinearAdapt*`, `RectangularRTUAdapt*`).

    The adaptive mapper is node-based: node ``(row r, col c)`` sits at
    ``U_y = (n_y - r - 1)/(n_y - 3)``, ``U_x = (c - 1)/(n_x - 3)`` in unit CDF space
    (see `MeshGeometryRectangular.edges_transformed`). The data only spans
    ``U in [0, 1]``, so the nodes it never reaches are rows 0 and 1 (``U_y > 1``) and
    columns 0 and ``n_x - 1`` (``U_x < 0`` and ``U_x > 1``). The bottom row
    (``U_y = 0``) is live. The guard ring is therefore lopsided in y and is not the
    symmetric one-pixel edge ring of `rectangular_edge_pixel_list_from`, although it
    has the same number of pixels.

    Parameters
    ----------
    shape_native
        The (rows, cols) shape of the rectangular 2D pixel grid.

    Returns
    -------
    A sorted list of the 1D indices of all guard pixels.
    """
    rows, cols = shape_native

    guard = np.zeros((rows, cols), dtype=bool)
    guard[:2, :] = True
    guard[:, 0] = True
    guard[:, -1] = True

    return np.flatnonzero(guard).tolist()


class MeshGeometryRectangular(AbstractMeshGeometry):

    @property
    def shape(self):
        """
        The 2D dimensions of the rectangular pixelization with shape (y_pixels, x_pixel).
        """
        return self.mesh.shape

    @property
    def shape_native(self):
        """
        The 2D dimensions of the rectangular pixelization with shape (y_pixels, x_pixel).
        """
        return self.shape

    @property
    def geometry(self):

        xmin = np.min(self.mesh_grid[:, 1])
        xmax = np.max(self.mesh_grid[:, 1])
        ymin = np.min(self.mesh_grid[:, 0])
        ymax = np.max(self.mesh_grid[:, 0])

        pixel_scales = (ymax - ymin) / (self.shape[0] - 1), (xmax - xmin) / (
            self.shape[1] - 1
        )

        origin = ((ymax + ymin) / 2.0, (xmax + xmin) / 2.0)

        return Geometry2D(
            shape_native=self.shape_native,
            pixel_scales=pixel_scales,
            origin=origin,
        )

    @property
    def pixel_scales(self) -> Tuple[float, float]:
        return self.geometry.pixel_scales

    @property
    def origin(self) -> Tuple[float, float]:
        return self.geometry.origin

    @property
    def areas_transformed(self):
        """
        The source-plane area of every pixel in the rectangular pixelization:
        the outer product of the cell spacings of ``edges_transformed``.

        For the adaptive meshes the cells are transformed through the CDF the
        mapper adapts with (rank or kernel) and their boundaries are the
        mapper's node-midpoint edges, including clamped guard cells. For
        ``RectangularUniform`` (``transform="uniform"``) they are the uniform
        cells centred on the overlay nodes (see ``edges_transformed``). Reusing ``edges_transformed`` also keeps the
        slim data grid aligned with its adapt-image weights.
        """
        edges = self.edges_transformed
        heights = self._xp.abs(self._xp.diff(edges[:, 0]))
        widths = self._xp.abs(self._xp.diff(edges[:, 1]))
        return self._xp.outer(heights, widths).ravel()

    @property
    def areas_for_magnification(self):
        """
        The quadrature weight of every pixel in the rectangular pixelization:
        ``sum(reconstruction * areas_for_magnification)`` is the integral of
        the reconstructed source.

        For the adaptive meshes this is the exact integral of each node's
        bilinear basis function through the mapper's forward CDF (see
        ``adaptive_rectangular_hat_areas_from``), not the node-midpoint cell
        area of ``areas_transformed``, which was biased by up to ~20% per node
        wherever the CDF bends across a cell (PyAutoArray#659). For
        ``RectangularUniform`` it is the uniform cell area.

        Returns
        -------
        ndarray
            The quadrature weight of every pixel in the rectangular pixelization.
        """
        if self.transform == "uniform":
            return self.areas_transformed

        from autoarray.inversion.mesh.interpolator.rectangular import (
            KERNEL_CDF_DEFAULT_BANDWIDTH,
            KERNEL_CDF_DEFAULT_KNOTS,
            adaptive_rectangular_hat_areas_from,
        )

        return adaptive_rectangular_hat_areas_from(
            source_grid_size=self.shape_native[0],
            data_grid=self.data_grid.array,
            data_grid_over_sampled=self.data_grid.over_sampled.array,
            mesh_weight_map=self.mesh_weight_map,
            bandwidth=(
                self.kernel_bandwidth
                if self.kernel_bandwidth is not None
                else KERNEL_CDF_DEFAULT_BANDWIDTH
            ),
            n_knots=(
                self.kernel_knots
                if self.kernel_knots is not None
                else KERNEL_CDF_DEFAULT_KNOTS
            ),
            transform=self.transform,
            xp=self._xp,
        )

    @property
    def node_centres(self):
        """
        The source-plane (y,x) centre of every pixel, in the order of the
        reconstruction: the position at which the mapper's interpolant takes
        each pixel's value.

        For the adaptive meshes these are the nodes of the regular lattice in
        CDF space mapped back through the mapper's inverse CDF (see
        ``adaptive_rectangular_node_centres_from``), so they bunch up where the
        mesh adapts. The uniform overlay ``mesh_grid`` is the lattice before
        that mapping and is not where the values live. For
        ``RectangularUniform`` the two are the same.
        """
        if self.transform == "uniform":
            return self.mesh_grid.array

        from autoarray.inversion.mesh.interpolator.rectangular import (
            KERNEL_CDF_DEFAULT_BANDWIDTH,
            KERNEL_CDF_DEFAULT_KNOTS,
            adaptive_rectangular_node_centres_from,
        )

        return adaptive_rectangular_node_centres_from(
            source_grid_shape=self.shape_native,
            data_grid=self.data_grid.array,
            mesh_weight_map=self.mesh_weight_map,
            bandwidth=(
                self.kernel_bandwidth
                if self.kernel_bandwidth is not None
                else KERNEL_CDF_DEFAULT_BANDWIDTH
            ),
            n_knots=(
                self.kernel_knots
                if self.kernel_knots is not None
                else KERNEL_CDF_DEFAULT_KNOTS
            ),
            transform=self.transform,
            xp=self._xp,
        )

    @property
    def edges_transformed(self):
        """
        The source-plane cell edges of every mesh pixel — transformed through
        the adaptive CDF for the adaptive meshes, uniform for
        ``RectangularUniform`` — one more edge than pixels per axis, shape
        ``(n + 1, 2)`` packing (y_edges, x_edges).

        The interpolation mapper is node-based: reconstruction value
        ``(row r, col c)`` lives at node ``U_y = (n_y - r - 1)/(n_y - 3)``,
        ``U_x = (c - 1)/(n_x - 3)`` in unit CDF space (a guard ring occupies
        the border; rows are flipped by the mapper's ``row = n - i``). The
        cell edges are therefore the node midpoints — a uniform ``[0, 1]``
        partition drew every cell up to ~1.5 mesh pixels away from where the
        mapper scatters its flux (issue #372). Guard-node edges fall outside
        the CDF domain and clamp to the data span in the inverse interp,
        squashing the border guard cells to the region they actually cover.

        ``RectangularUniform`` (``transform="uniform"``) is the exception: its
        mapper interpolates bilinearly between the overlay grid's pixel
        centres with no CDF and no guard ring, so its edges are the uniform
        cell boundaries half a node spacing either side of every node (the
        same cells its ``imshow`` plot draws). These cells tile the overlay
        box exactly, so the area sum is exact; per node they approximate the
        quadrature of the clipped + extrapolated bilinear interpolant only
        near the boundary ring, which is negligible for a source away from the
        mesh edge. Routing it through the kernel
        CDF and guard-ring convention instead biased its
        ``areas_for_magnification`` by -77% to +259% across the audited
        configurations (PyAutoArray#659).
        """
        if self.transform == "uniform":
            return self._edges_uniform

        # Node-midpoint edges in unit CDF space (see docstring); the guard
        # denominator keeps the degenerate n <= 3 meshes finite (their
        # interpolator maps every point to the single interior node anyway).
        n_y, n_x = self.shape_native
        rows = self._xp.arange(n_y + 1)
        cols = self._xp.arange(n_x + 1)
        edges_y = (n_y - rows - 0.5) / max(n_y - 3, 1)
        edges_x = (cols - 1.5) / max(n_x - 3, 1)

        edges_reshaped = self._xp.stack([edges_y, edges_x]).T

        from autoarray.inversion.mesh.interpolator.rectangular import (
            KERNEL_CDF_DEFAULT_BANDWIDTH,
            KERNEL_CDF_DEFAULT_KNOTS,
            adaptive_rectangular_transformed_grid_from,
        )

        bandwidth = (
            self.kernel_bandwidth
            if self.kernel_bandwidth is not None
            else KERNEL_CDF_DEFAULT_BANDWIDTH
        )
        n_knots = (
            self.kernel_knots
            if self.kernel_knots is not None
            else KERNEL_CDF_DEFAULT_KNOTS
        )

        return adaptive_rectangular_transformed_grid_from(
            data_grid=self.data_grid.array,
            grid=edges_reshaped,
            mesh_pixels=self.shape_native[0],
            mesh_weight_map=self.mesh_weight_map,
            bandwidth=bandwidth,
            n_knots=n_knots,
            transform=self.transform,
            xp=self._xp,
        )

    @property
    def _edges_uniform(self):
        """
        The cell edges of the uniform rectangular mesh, shape ``(n + 1, 2)``
        packing (y_edges descending, x_edges ascending): every overlay-grid
        node sits at the centre of its cell, so the cells tile the overlay's
        bounding box with one node spacing per cell.
        """
        xp = self._xp
        grid = self.mesh_grid.array
        n_y, n_x = self.shape_native
        y_max = xp.max(grid[:, 0])
        x_min = xp.min(grid[:, 1])
        dy = (y_max - xp.min(grid[:, 0])) / (n_y - 1)
        dx = (xp.max(grid[:, 1]) - x_min) / (n_x - 1)
        edges_y = y_max + 0.5 * dy - xp.arange(n_y + 1) * dy
        edges_x = x_min - 0.5 * dx + xp.arange(n_x + 1) * dx
        return xp.stack([edges_y, edges_x]).T

    @property
    def neighbors(self) -> Neighbors:
        """
        A class packing the ndarrays describing the neighbors of every pixel in the rectangular pixelization (see
        `Neighbors` for a complete description of the neighboring scheme).

        The neighbors of a rectangular pixelization are computed by exploiting the uniform and symmetric nature of the
        rectangular grid, as described in the method `rectangular_neighbors_from`.
        """
        neighbors, sizes = rectangular_neighbors_from(shape_native=self.shape)

        return Neighbors(arr=neighbors.astype("int"), sizes=sizes.astype("int"))
