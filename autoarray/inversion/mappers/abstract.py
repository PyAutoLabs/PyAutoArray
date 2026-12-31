import itertools
import numpy as np
from typing import List, Optional, Tuple

from autonerves import conf
from autonerves import cached_property

from autoarray import exc
from autoarray.inversion.linear_obj.linear_obj import LinearObj
from autoarray.inversion.linear_obj.func_list import UniqueMappings
from autoarray.inversion.linear_obj.neighbors import Neighbors
from autoarray.inversion.regularization.abstract import AbstractRegularization
from autoarray.settings import Settings
from autoarray.structures.arrays.uniform_2d import Array2D

from autoarray.inversion.mappers import mapper_util
from autoarray.inversion.mappers import mapper_numba_util


class Mapper(LinearObj):
    def __init__(
        self,
        interpolator,
        regularization: Optional[AbstractRegularization] = None,
        settings: Settings = None,
        image_plane_mesh_grid=None,
        xp=np,
    ):
        """
        To understand a `Mapper` one must be familiar `Mesh` objects and the `mesh` and `pixelization` packages, where
        the four grids are explained (`image_plane_data_grid`, `source_plane_data_grid`,
        `image_plane_mesh_grid`,`source_plane_mesh_grid`)

        If you are unfamiliar with the above objects, read through the docstrings of the `pixelization`, `mesh` and
        `image_mesh` packages.

        A `Mapper` determines the mappings between the masked data grid's pixels (`image_plane_data_grid` and
        `source_plane_data_grid`) and the pixelization's pixels (`image_plane_mesh_grid` and `source_plane_mesh_grid`).

        The 1D Indexing of each grid is identical in the `data` and `source` frames (e.g. the transformation does not
        change the indexing, such that `source_plane_data_grid[0]` corresponds to the transformed value
        of `image_plane_data_grid[0]` and so on).

        A mapper therefore only needs to determine the index mappings between the `grid_slim` and `mesh_grid`,
        noting that associations are made by pairing `source_plane_mesh_grid` with `source_plane_data_grid`.

        Mappings are represented in the 2D ndarray `pix_indexes_for_sub_slim_index`, whereby the index of
        a pixel on the `mesh_grid` maps to the index of a pixel on the `grid_slim` as follows:

        - pix_indexes_for_sub_slim_index[0, 0] = 0: the data's 1st sub-pixel (index 0) maps to the
          pixelization's 1st pixel (index 0).
        - pix_indexes_for_sub_slim_index[1, 0] = 3: the data's 2nd sub-pixel (index 1) maps to the
          pixelization's 4th pixel (index 3).
        - pix_indexes_for_sub_slim_index[2, 0] = 1: the data's 3rd sub-pixel (index 2) maps to the
          pixelization's 2nd pixel (index 1).

        The second dimension of this array (where all three examples above are 0) is used for cases where a
        single pixel on the `grid_slim` maps to multiple pixels on the `mesh_grid`. For example, using a
        `Delaunay` pixelization, where every `grid_slim` pixel maps to three Delaunay pixels (the corners of the
        triangles):

        - pix_indexes_for_sub_slim_index[0, 0] = 0: the data's 1st sub-pixel (index 0) maps to the
        pixelization's 1st pixel (index 0).
        - pix_indexes_for_sub_slim_index[0, 1] = 3: the data's 1st sub-pixel (index 0) also maps to the
        pixelization's 2nd pixel (index 3).
        - pix_indexes_for_sub_slim_index[0, 2] = 5: the data's 1st sub-pixel (index 0) also maps to the
        pixelization's 6th pixel (index 5).

        The mapper allows us to create a mapping matrix, which is a matrix representing the mapping between every
        unmasked data pixel and the pixels of a pixelization. This matrix is the basis of performing an `Inversion`,
        which reconstructs the data using the `source_plane_mesh_grid`.

        Parameters
        ----------
        interpolator
            The interpolator which computes the mappings between image-plane data pixels and source-plane mesh pixels,
            including the `source_plane_data_grid`, `source_plane_mesh_grid`, interpolation weights, and
            `adapt_data`.
        regularization
            The regularization scheme which may be applied to this linear object in order to smooth its solution,
            which for a mapper smooths neighboring pixels on the mesh.
        settings
            Settings controlling how an inversion is fitted, for example which linear algebra formalism is used.
        image_plane_mesh_grid
            The sparse set of (y,x) coordinates computed from the unmasked data in the image frame. This is
            transformed to create the `source_plane_mesh_grid` accessed via `self.source_plane_mesh_grid`.
        xp
            The array module to use (`numpy` by default; pass `jax.numpy` for JAX support).
        """

        super().__init__(regularization=regularization, xp=xp)

        self.interpolator = interpolator

        self.image_plane_mesh_grid = image_plane_mesh_grid

        self.settings = settings or Settings()

    @property
    def params(self) -> int:
        return self.source_plane_mesh_grid.shape[0]

    @property
    def pixels(self) -> int:
        return self.params

    @property
    def zeroed_pixels(self) -> np.ndarray:
        """
        The **positive, mesh-local** indices of this mapper's parameters that the
        inversion holds at zero (the edge pixels), resolved against the mapper's real
        parameter count `params` rather than anything the mesh was constructed with.

        This is the only way the inversion should read a mesh's zeroed pixels: for a
        `Delaunay` mesh the zeroed ring is the last `mesh.zeroed_pixels` points of the
        source-plane mesh grid, which is well defined even when `mesh.pixels` does not
        match that grid's length.
        """
        return self.mesh.zeroed_pixels_from(pixels=self.params)

    @property
    def mask(self):
        return self.source_plane_data_grid.mask

    @property
    def mesh(self):
        return self.interpolator.mesh

    @property
    def mesh_geometry(self):
        return self.interpolator.mesh_geometry

    @property
    def over_sampler(self):
        return self.source_plane_data_grid.over_sampler

    @property
    def source_plane_data_grid(self):
        return self.interpolator.data_grid

    @property
    def source_plane_mesh_grid(self):
        return self.interpolator.source_plane_mesh_grid

    @property
    def regularization_mesh_grid(self):
        return self.interpolator.regularization_mesh_grid

    @property
    def adapt_data(self):
        return self.interpolator.adapt_data

    @property
    def neighbors(self) -> Neighbors:
        return self.mesh_geometry.neighbors

    @property
    def pix_indexes_for_sub_slim_index(self) -> np.ndarray:
        """
        The mapping of every data pixel (given its `sub_slim_index`) to pixelization pixels (given their `pix_indexes`).

        The `sub_slim_index` refers to the masked data sub-pixels and `pix_indexes` the pixelization pixel indexes,
        for example:

        - `pix_indexes_for_sub_slim_index[0, 0] = 2`: The data's first (index 0) sub-pixel maps to the pixelization's
        third (index 2) pixel.

        - `pix_indexes_for_sub_slim_index[2, 0] = 4`: The data's third (index 2) sub-pixel maps to the pixelization's
        fifth (index 4) pixel.
        """
        return self.interpolator.mappings

    @property
    def pix_sizes_for_sub_slim_index(self) -> np.ndarray:
        """
        The number of mappings of every data pixel to pixelization pixels.

        The `sub_slim_index` refers to the masked data sub-pixels and `pix_indexes` the pixelization pixel indexes,
        for example:

        - `pix_sizes_for_sub_slim_index[0] = 2`: The data's first (index 0) sub-pixel maps to 2 pixels in the
        pixelization.

        - `pix_sizes_for_sub_slim_index[2] = 4`: The data's third (index 2) sub-pixel maps to 4 pixels in the
        pixelization.
        """
        return self.interpolator.sizes

    @property
    def pix_weights_for_sub_slim_index(self) -> np.ndarray:
        """
        The interoplation weights of the mapping of every data pixel (given its `sub_slim_index`) to pixelization
        pixels (given their `pix_indexes`).

        The `sub_slim_index` refers to the masked data sub-pixels and `pix_indexes` the pixelization pixel indexes,
        for example:

        - `pix_weights_for_sub_slim_index[0, 0] = 0.1`: The data's first (index 0) sub-pixel mapping to the
        pixelization's third (index 2) pixel has an interpolation weight of 0.1.

        - `pix_weights_for_sub_slim_index[2, 0] = 0.2`: The data's third (index 2) sub-pixel mapping to the
        pixelization's fifth (index 4) pixel has an interpolation weight of 0.2.
        """
        return self.interpolator.weights

    @property
    def slim_index_for_sub_slim_index(self) -> np.ndarray:
        """
        The mappings between every sub-pixel data point on the sub-gridded data and each data point for a grid which
        does not use sub gridding (e.g. `sub_size=1`).
        """
        return self.over_sampler.slim_for_sub_slim

    @property
    def sub_slim_indexes_for_pix_index(self) -> List[List]:
        """
        Returns the index mappings between each of the pixelization's pixels and the masked data's sub-pixels.

        Given that even pixelization pixel maps to multiple data sub-pixels, index mappings are returned as a list of
        lists where the first entries are the pixelization index and second entries store the data sub-pixel indexes.

        For example, if `sub_slim_indexes_for_pix_index[2][4] = 10`, the pixelization pixel with index 2
        (e.g. `mesh_grid[2,:]`) has a mapping to a data sub-pixel with index 10 (e.g. `grid_slim[10, :]).

        This is effectively a reversal of the array `pix_indexes_for_sub_slim_index`.

        Only the first `pix_sizes_for_sub_slim_index[i]` entries of each row are read: rows are padded (e.g. with
        -1 for Delaunay out-of-hull fallbacks and DelaunayNN), and Python's negative indexing would otherwise add
        those sub-pixels to the last pixel's list.
        """
        sub_slim_indexes_for_pix_index = [[] for _ in range(self.pixels)]

        pix_indexes_for_sub_slim_index = np.asarray(self.pix_indexes_for_sub_slim_index)
        pix_sizes_for_sub_slim_index = np.asarray(self.pix_sizes_for_sub_slim_index)

        for slim_index, (pix_indexes, pix_size) in enumerate(
            zip(pix_indexes_for_sub_slim_index, pix_sizes_for_sub_slim_index)
        ):
            for pix_index in pix_indexes[: int(pix_size)]:
                sub_slim_indexes_for_pix_index[int(pix_index)].append(slim_index)

        return sub_slim_indexes_for_pix_index

    @cached_property
    def unique_mappings(self) -> UniqueMappings:
        """
        Returns the unique mappings of every unmasked data pixel's (e.g. `grid_slim`) sub-pixels (e.g. `grid_sub_slim`)
        to their corresponding pixelization pixels (e.g. `mesh_grid`).

        To perform an `Inversion` efficiently the linear algebra can bypass the calculation of a `mapping_matrix` and
        instead use the w-tilde formalism, which requires these unique mappings for efficient computation. For
        convenience, these mappings and associated metadata are packaged into the class `UniqueMappings`.

        A full description of these mappings is given in the
        function `mapper_util.data_slim_to_pixelization_unique_from()`.
        """
        (
            data_to_pix_unique,
            data_weights,
            pix_lengths,
        ) = mapper_numba_util.data_slim_to_pixelization_unique_from(
            data_pixels=self.over_sampler.mask.pixels_in_mask,
            # `np.asarray`, not `np.array`: the kernel only reads these tables, so a NumPy table is passed
            # without copying it (DelaunayNN tables are 32 columns wide, PyAutoArray#629).
            pix_indexes_for_sub_slim_index=np.asarray(
                self.pix_indexes_for_sub_slim_index
            ),
            pix_sizes_for_sub_slim_index=np.asarray(self.pix_sizes_for_sub_slim_index),
            pix_weights_for_sub_slim_index=np.asarray(
                self.pix_weights_for_sub_slim_index
            ),
            pix_pixels=self.params,
            sub_size=np.array(self.over_sampler.sub_size).astype("int"),
        )

        return UniqueMappings(
            data_to_pix_unique=data_to_pix_unique,
            data_weights=data_weights,
            pix_lengths=pix_lengths,
        )

    @cached_property
    def mapping_matrix(self) -> np.ndarray:
        """
        The `mapping_matrix` of a linear object describes the mappings between the observed data's data-points / pixels
        and the linear object parameters. It is used to construct the simultaneous linear equations which reconstruct
        the data.

        The matrix has shape [total_data_points, data_linear_object_parameters], whereby all non-zero entries
        indicate that a data point maps to a linear object parameter.

        It is described in the following paper as matrix `f` https://arxiv.org/pdf/astro-ph/0302587.pdf and in more
        detail in the function  `mapper_util.mapping_matrix_from()`.
        """

        return mapper_util.mapping_matrix_from(
            pix_indexes_for_sub_slim_index=self.pix_indexes_for_sub_slim_index,
            pix_size_for_sub_slim_index=self.pix_sizes_for_sub_slim_index,
            pix_weights_for_sub_slim_index=self.pix_weights_for_sub_slim_index,
            pixels=self.pixels,
            total_mask_pixels=self.over_sampler.mask.pixels_in_mask,
            slim_index_for_sub_slim_index=self.slim_index_for_sub_slim_index,
            sub_fraction=self.over_sampler.sub_fraction.array,
            use_mixed_precision=self.settings.use_mixed_precision,
            xp=self._xp,
        )

    @cached_property
    def mapping_matrix_over_sampled(self) -> np.ndarray:
        """
        The `mapping_matrix` at the over-sampled (sub-pixel) resolution: one row per
        data sub-pixel in per-pixel sub-block order, with no `sub_fraction` fold.

        The regular `mapping_matrix` sums each pixel's sub-pixel contributions
        (weighted by `sub_fraction = 1/sub_size^2`) down to image resolution before
        any PSF operation. Oversampled PSF convolution
        (`Convolver.convolve_over_sample_size > 1`) must convolve *before* that fold,
        so it consumes this matrix instead; binning its rows by the mean of each
        sub-block reproduces `mapping_matrix` exactly.

        The matrix has shape [total_sub_pixels, source_pixels], including for an
        adaptive (non-uniform) over sampling, where pixels contribute different
        numbers of rows. For a uniform over sampling it is the input format of
        `Convolver.convolved_mapping_matrix_from` when oversampled; an adaptive one
        must use `mapping_matrix_over_sampled_for`, which bins to a uniform size.
        """
        sub_total = self.over_sampler.sub_total

        return mapper_util.mapping_matrix_from(
            pix_indexes_for_sub_slim_index=self.pix_indexes_for_sub_slim_index,
            pix_size_for_sub_slim_index=self.pix_sizes_for_sub_slim_index,
            pix_weights_for_sub_slim_index=self.pix_weights_for_sub_slim_index,
            pixels=self.pixels,
            total_mask_pixels=sub_total,
            slim_index_for_sub_slim_index=np.arange(sub_total),
            sub_fraction=np.ones(sub_total),
            use_mixed_precision=self.settings.use_mixed_precision,
            xp=self._xp,
        )

    def mapping_matrix_over_sampled_for(
        self, convolve_over_sample_size: int
    ) -> np.ndarray:
        """
        The mapping matrix at the uniform convolution resolution ``s`` under the
        k x s coupling: each data pixel's (possibly adaptive) k_i * s sub-samples
        scatter directly into that pixel's s x s fine cells with fraction 1/k_i^2 —
        the exact linear map from source pixels to the partially-binned fine image,
        built without materialising the k_i * s resolution intermediate (linearity
        makes scatter-then-nothing equal bin-after-build).

        With every evaluation size equal to s (k_i = 1) the parents are the identity
        and the fractions unity, reproducing `mapping_matrix_over_sampled` exactly.
        """
        from autoarray.operators.over_sampling.over_sample_util import (
            convolve_bin_segment_ids_from,
        )

        s = int(convolve_over_sample_size)
        sub_size = np.array(self.over_sampler.sub_size).astype("int")

        parents = convolve_bin_segment_ids_from(
            sub_size=sub_size, convolve_over_sample_size=s
        )

        n_fine = self.over_sampler.mask.pixels_in_mask * s**2
        k = sub_size // s
        fraction = np.repeat(1.0 / k.astype("float") ** 2, s**2)

        return mapper_util.mapping_matrix_from(
            pix_indexes_for_sub_slim_index=self.pix_indexes_for_sub_slim_index,
            pix_size_for_sub_slim_index=self.pix_sizes_for_sub_slim_index,
            pix_weights_for_sub_slim_index=self.pix_weights_for_sub_slim_index,
            pixels=self.pixels,
            total_mask_pixels=n_fine,
            slim_index_for_sub_slim_index=parents,
            sub_fraction=fraction,
            use_mixed_precision=self.settings.use_mixed_precision,
            xp=self._xp,
        )

    @cached_property
    def sparse_triplets_data(self):
        """
        Sparse triplet representation of the (unblurred) mapping operator on the *slim data grid*.

        This property returns the mapping between image-plane subpixels and source pixels in
        sparse COO triplet form:

            (rows, cols, vals)

        where each triplet encodes one non-zero entry of the mapping matrix:

            A[row, col] += val

        The returned indices correspond to:

        - `rows`: slim masked image pixel indices (one per subpixel contribution)
        - `cols`: source pixel indices in the pixelization
        - `vals`: interpolation weights, including oversampling normalization

        This representation is used for efficient computation of quantities such as the
        data vector:

            D = Aᵀ d

        without ever forming the dense mapping matrix explicitly.

        Notes
        -----
        - This version keeps `rows` in *slim masked pixel coordinates*, which is the natural
          indexing convention for data-vector calculations using `psf_operated_data`.
        - The triplets contain only non-zero contributions, making them significantly faster
          than dense matrix operations.

        Returns
        -------
        rows : ndarray of shape (nnz,)
            Slim masked image pixel index for each non-zero mapping entry.

        cols : ndarray of shape (nnz,)
            Source pixel index for each mapping entry.

        vals : ndarray of shape (nnz,)
            Mapping weight for each entry, including subpixel normalization.
        """

        rows, cols, vals = mapper_util.sparse_triplets_from(
            pix_indexes_for_sub=self.pix_indexes_for_sub_slim_index,
            pix_weights_for_sub=self.pix_weights_for_sub_slim_index,
            slim_index_for_sub=self.slim_index_for_sub_slim_index,
            fft_index_for_masked_pixel=self.mask.fft_index_for_masked_pixel,
            sub_fraction_slim=self.over_sampler.sub_fraction.array,
            pix_sizes_for_sub=self.pix_sizes_for_sub_slim_index,
            xp=self._xp,
        )

        return rows, cols, vals

    @cached_property
    def sparse_triplets_curvature(self):
        """
        Sparse triplet representation of the mapping operator on the *rectangular FFT grid*.

        This property returns the same sparse mapping triplets as `sparse_triplets_data`,
        but with the row indices converted from slim masked pixel coordinates into the
        rectangular FFT indexing system used in the w-tilde curvature formalism.

        This is required because curvature matrix calculations involve applying the
        PSF precision operator:

            W = Hᵀ N⁻¹ H

        via FFT-based convolution on a rectangular grid. Therefore the mapping operator
        must be expressed in terms of rectangular pixel indices.

        Specifically:

        - `rows` are converted from slim masked pixel indices into FFT-grid indices via:

              rows_rect = fft_index_for_masked_pixel[rows_slim]

        The resulting triplets are used in curvature matrix assembly:

            F = Aᵀ W A

        Notes
        -----
        - Use `sparse_triplets_data` for data-vector calculations.
        - Use `sparse_triplets_curvature` for curvature matrix calculations with FFT-based
          PSF operators.

        Returns
        -------
        rows : ndarray of shape (nnz,)
            Rectangular FFT-grid pixel index for each mapping entry.

        cols : ndarray of shape (nnz,)
            Source pixel index for each mapping entry.

        vals : ndarray of shape (nnz,)
            Mapping weight for each entry.
        """

        rows, cols, vals = mapper_util.sparse_triplets_from(
            pix_indexes_for_sub=self.pix_indexes_for_sub_slim_index,
            pix_weights_for_sub=self.pix_weights_for_sub_slim_index,
            slim_index_for_sub=self.slim_index_for_sub_slim_index,
            fft_index_for_masked_pixel=self.mask.fft_index_for_masked_pixel,
            sub_fraction_slim=self.over_sampler.sub_fraction.array,
            pix_sizes_for_sub=self.pix_sizes_for_sub_slim_index,
            xp=self._xp,
            return_rows_slim=False,
        )

        return rows, cols, vals

    def pixel_signals_from(
        self, signal_scale: float, xp=np, smooth_counts: bool = False
    ) -> np.ndarray:
        """
        Returns the signal in each pixelization pixel, where this signal is an estimate of the expected signal
        each pixelization pixel contains given the data pixels it maps too.

        A full description of this is given in the function `mapper_util.adaptive_pixel_signals_from().

        If the mesh has the option `pixel_signals="image"` (see `DelaunayNN`), the signal is instead the adapt data at
        the position of each pixel in the image plane, which does not depend on the mappings (see
        `mapper_util.image_plane_pixel_signals_from`), and `smooth_counts` is not used.

        Parameters
        ----------
        signal_scale
            A factor which controls how rapidly the smoothness of regularization varies from high signal regions to
            low signal regions.
        smooth_counts
            Whether the signals are divided by the summed interpolation weights instead of the number of mapped data
            points (see `mapper_util.adaptive_pixel_signals_from()`).

        Raises
        ------
        exc.InversionException
            If the `adapt_data` is not defined on the same mask as the data being fitted, which would otherwise
            surface as a bare `IndexError` from the slim-index lookup inside `adaptive_pixel_signals_from`. Also if the
            mesh has `pixel_signals="image"` and there is no image-plane position for every one of its pixels.
        """
        adapt_data = self.adapt_data.array

        data_pixels = self.over_sampler.mask.pixels_in_mask

        if adapt_data.shape[0] != data_pixels:
            raise exc.InversionException(
                f"The adapt image passed to the mapper has {adapt_data.shape[0]} pixels, but the data being "
                f"fitted has {data_pixels} pixels, so the adapt image cannot be indexed by the data's pixels.\n\n"
                "The adapt image is therefore defined on a different mask to the dataset. The usual cause is a "
                "stale adapt-image cache: the per-galaxy adapt images written to a previous search's "
                "`files/galaxy_images_*.fits` are keyed by the search identifier, which encodes the model and "
                "the search but not the dataset. Re-running with a changed mask, image resolution or "
                "`PYAUTO_SMALL_DATASETS` setting, but an unchanged model, reuses that search's output "
                "directory and its now-stale cache.\n\n"
                "Delete the affected search's output directory (or the `galaxy_images_*.fits` files within it) "
                "and re-run so the adapt images are recomputed on the current mask."
            )

        if getattr(self.mesh, "pixel_signals_used", "rays") == "image":
            mesh_grid = self.image_plane_mesh_grid

            if mesh_grid is None or mesh_grid.shape[0] != self.pixels:
                raise exc.InversionException(
                    'A mesh with `pixel_signals="image"` needs the position of each of its '
                    f"{self.pixels} pixels in the image plane, but the mapper was given "
                    f"{'none' if mesh_grid is None else mesh_grid.shape[0]}.\n\n"
                    "Use an image mesh (e.g. `HilbertSNR`) and pass its grid to the fit via the "
                    '`AdaptImages`, or use `pixel_signals="rays"`.'
                )

            return mapper_util.image_plane_pixel_signals_from(
                image_plane_mesh_grid=mesh_grid.array,
                image_plane_data_grid=self.mask.derive_grid.unmasked.array,
                adapt_data=adapt_data,
                zeroed_pixels=self.zeroed_pixels,
                signal_scale=signal_scale,
                xp=xp,
            )

        return mapper_util.adaptive_pixel_signals_from(
            pixels=self.pixels,
            signal_scale=signal_scale,
            pixel_weights=self.pix_weights_for_sub_slim_index,
            pix_indexes_for_sub_slim_index=self.pix_indexes_for_sub_slim_index,
            pix_size_for_sub_slim_index=self.pix_sizes_for_sub_slim_index,
            slim_index_for_sub_slim_index=self.over_sampler.slim_for_sub_slim,
            adapt_data=adapt_data,
            exclude_zero_weight_mappings=self.interpolator.exclude_zero_weight_mappings,
            zero_weight_tolerance=self.interpolator.zero_weight_tolerance,
            smooth_counts=smooth_counts,
            xp=xp,
        )

    def slim_indexes_for_pix_indexes(self, pix_indexes: List) -> List[List]:
        """
        Returns the index mappings between every masked data-point (not subgridded) on the data and the mapper
        pixels / parameters that it maps too.

        The `slim_index` refers to the masked data pixels (without subgridding) and `pix_indexes` the pixelization
        pixel indexes, for example:

        - `slim_indexes_for_pix_indexes[0] = [2, 3]`: The data's first (index 0) pixel maps to the
        pixelization's third (index 2) and fourth (index 3) pixels.

        Parameters
        ----------
        pix_indexes
            A list of all pixelization indexes for which the data-points that map to these pixelization pixels are
            computed.
        """
        image_for_source = self.sub_slim_indexes_for_pix_index

        if not any(isinstance(i, list) for i in pix_indexes):
            return list(
                itertools.chain.from_iterable(
                    [image_for_source[index] for index in pix_indexes]
                )
            )
        else:
            indexes = []
            for source_pixel_index_list in pix_indexes:
                indexes.append(
                    list(
                        itertools.chain.from_iterable(
                            [
                                image_for_source[index]
                                for index in source_pixel_index_list
                            ]
                        )
                    )
                )
            return indexes

    def data_weight_total_for_pix_from(self) -> np.ndarray:
        """
        Returns the total weight of every pixelization pixel, which is the sum of the weights of all data-points that
        map to that pixel.
        """

        return mapper_util.data_weight_total_for_pix_from(
            pix_indexes_for_sub_slim_index=np.array(
                self.pix_indexes_for_sub_slim_index
            ),
            pix_weights_for_sub_slim_index=np.array(
                self.pix_weights_for_sub_slim_index
            ),
            pixels=self.pixels,
        )

    def data_pixel_area_for_pix_from(self) -> np.ndarray:
        """
        Returns the image-plane area, in arc-seconds squared, that maps to every pixelization pixel.

        Each column of the `mapping_matrix` gives the fraction of every image pixel that maps to that pixelization
        pixel (over-sampled sub-pixels contribute their sub-fraction, spread over the pixels they interpolate to), so
        its column sum is the number of image pixels mapping to it. Multiplying by the area of one image pixel gives
        the image-plane area.

        Summed over every pixelization pixel this is the total area of the mask.
        """
        pixel_area = self.mask.pixel_scales[0] * self.mask.pixel_scales[1]

        return np.asarray(self.mapping_matrix).sum(axis=0) * pixel_area

    @property
    def mesh_magnification(self) -> np.ndarray:
        """
        The magnification of every pixelization pixel: the image-plane area that maps to it divided by its
        source-plane area.

        For a lensed source this is how much the lens magnifies the region of the source plane each mesh pixel
        covers, summed over all the images of that region. The source-plane areas are the mesh's
        `areas_for_magnification` (exact cell areas for a rectangular mesh, barycentric dual areas for a Delaunay mesh,
        integrated basis weights for a k-nearest-neighbour mesh), so the image area attributed to each pixel follows
        the same interpolation as the reconstruction and `sum(mesh_magnification * areas_for_magnification)` is the
        total area of the mask.

        Pixels with zero source-plane area, or with no image area mapping to them, have a magnification of zero.
        """
        image_areas = self.data_pixel_area_for_pix_from()
        source_areas = np.asarray(self.mesh_geometry.areas_for_magnification)

        return np.divide(
            image_areas,
            source_areas,
            out=np.zeros_like(image_areas),
            where=source_areas > 0.0,
        )

    def mapped_to_source_from(self, array: Array2D) -> np.ndarray:
        """
        Map a masked 2d image in the image domain to the source domain and sum up all mappings on the source-pixels.

        For example, suppose we have an image and a mapper. We can map every image-pixel to its corresponding mapper's
        source pixel and sum the values based on these mappings.

        This will produce something similar to a `reconstruction`, by passing the linear algebra / inversion.

        Parameters
        ----------
        array_slim
            The masked 2D array of values in its slim representation (e.g. the image data) which are mapped to the
            source domain in order to compute their average values.
        """
        return mapper_util.mapped_to_source_via_mapping_matrix_from(
            mapping_matrix=np.array(self.mapping_matrix),
            array_slim=array.slim.array,
        )

    def extent_from(
        self,
        values: np.ndarray = None,
        zoom_to_brightest: bool = True,
        zoom_percent: Optional[float] = None,
        zoom_extent_scale: float = 1.0,
    ) -> Tuple[float, float, float, float]:
        """
        The square ``(x_min, x_max, y_min, y_max)`` extent of the source plane shown in a figure.

        If one source pixel alone is bright its extent has no size, so the extent reaches 1.5 times the
        distance to its nearest neighbour instead, which shows the pixel and those around it.

        Parameters
        ----------
        values
            The value of every source pixel, which the brightest pixels are found from.
        zoom_to_brightest
            If `True` (and ``values`` are input) the extent is that of the brightest pixels, else it is
            that of the whole mesh.
        zoom_percent
            The pixels brighter than this fraction of the maximum value are the brightest pixels. The
            default is ``inversion_percent`` of the ``visualize/general.yaml`` config.
        zoom_extent_scale
            Multiplies the size of the extent of the brightest pixels; values above 1 zoom out.
        """

        from autoarray.geometry import geometry_util

        if zoom_to_brightest and values is not None:
            if zoom_percent is None:
                zoom_percent = conf.instance["visualize"]["general"]["zoom"][
                    "inversion_percent"
                ]

            fractional_value = np.max(values) * zoom_percent
            fractional_bool = values > fractional_value
            true_indices = np.argwhere(fractional_bool)
            true_grid = self.source_plane_mesh_grid[true_indices]

            try:
                extent = geometry_util.extent_symmetric_from(
                    extent=(
                        np.min(true_grid[:, 0, 1]),
                        np.max(true_grid[:, 0, 1]),
                        np.min(true_grid[:, 0, 0]),
                        np.max(true_grid[:, 0, 0]),
                    )
                )
            except ValueError:
                extent = geometry_util.extent_symmetric_from(
                    extent=self.source_plane_mesh_grid.geometry.extent
                )

            if extent[0] == extent[1]:
                return self._extent_around_pixel_from(
                    centre=(extent[2], extent[0]), zoom_extent_scale=zoom_extent_scale
                )

            if zoom_extent_scale != 1.0:
                x_min, x_max, y_min, y_max = extent
                x_centre = 0.5 * (x_min + x_max)
                y_centre = 0.5 * (y_min + y_max)
                target_half = (
                    0.5 * max(x_max - x_min, y_max - y_min) * zoom_extent_scale
                )

                bound = geometry_util.extent_symmetric_from(
                    extent=self.source_plane_mesh_grid.geometry.extent
                )
                max_allowable_half = min(
                    x_centre - bound[0],
                    bound[1] - x_centre,
                    y_centre - bound[2],
                    bound[3] - y_centre,
                )
                bound_cap_half = (
                    0.7 * 0.5 * min(bound[1] - bound[0], bound[3] - bound[2])
                )
                final_half = min(target_half, max_allowable_half, bound_cap_half)

                extent = (
                    x_centre - final_half,
                    x_centre + final_half,
                    y_centre - final_half,
                    y_centre + final_half,
                )

            return extent

        return geometry_util.extent_symmetric_from(
            extent=self.source_plane_mesh_grid.geometry.extent
        )

    def _extent_around_pixel_from(
        self, centre: Tuple[float, float], zoom_extent_scale: float = 1.0
    ) -> Tuple[float, float, float, float]:
        """
        A square extent centred on the (y,x) ``centre`` of a source pixel, which reaches 1.5 times the
        distance to its nearest neighbour multiplied by ``zoom_extent_scale``.

        It is never larger than the extent of the whole mesh, which is also used if there is no neighbour.
        """
        from autoarray.geometry import geometry_util

        x_min, x_max, y_min, y_max = geometry_util.extent_symmetric_from(
            extent=self.source_plane_mesh_grid.geometry.extent
        )

        distances = np.linalg.norm(
            np.asarray(self.source_plane_mesh_grid.array) - np.asarray(centre), axis=1
        )
        # Pixels at the same position up to rounding error are not neighbours.
        distances = distances[distances > 1.0e-8 * (x_max - x_min)]

        if len(distances) == 0:
            return (x_min, x_max, y_min, y_max)

        half = min(1.5 * np.min(distances) * zoom_extent_scale, 0.5 * (x_max - x_min))
        y, x = centre

        return (x - half, x + half, y - half, y + half)

    @property
    def image_plane_data_grid(self):
        return self.mask.derive_grid.unmasked

    @property
    def mesh_pixels_per_image_pixels(self):
        return self.mesh_pixels_per_image_pixels_from()

    def mesh_pixels_per_image_pixels_from(self, mask=None, dataset_model=None):
        """
        The number of image-plane mesh points in every image pixel.

        The mesh points are in the frame of the mapper's grid. If a fit's `dataset_model` transformed this grid, its
        pixels are not a regular grid in that frame, so the points must be counted in the frame of the dataset.

        Parameters
        ----------
        mask
            The mask of the dataset. `None` uses the mask of the mapper's grid.
        dataset_model
            The `DatasetModel` which transformed the mapper's grid, or `None` if it was not transformed.
        """
        from autoarray.structures.grids import grid_2d_util

        mask = self.mask if mask is None else mask
        grid = np.array(self.image_plane_mesh_grid)

        if dataset_model is not None:
            transformed = dataset_model.coordinates_in_dataset_frame_from(grid)
            if transformed is not grid:
                # A mesh point can be on the edge of a pixel: rounding error must not choose its pixel.
                grid = np.round(transformed, 8)

        mesh_pixels_per_image_pixels = grid_2d_util.grid_pixels_in_mask_pixels_from(
            grid=grid,
            shape_native=mask.shape_native,
            pixel_scales=mask.pixel_scales,
            origin=mask.origin,
        )

        return Array2D(
            values=mesh_pixels_per_image_pixels,
            mask=mask,
        )

    def mappings_from(
        self,
        pix_indexes,
        weight_threshold: float = 0.0,
        min_pixels: int = 1,
    ) -> List["Mapping"]:
        """
        Returns the `Mapping` of one or more groups of mesh pixels, pairing each source-plane group
        with the image-plane regions (the multiple images) it maps to.

        This is the bare-`Mapper` route into the mapping objects, used when there is no inversion to
        find clumps in and the mesh pixels of interest are chosen by hand (e.g. in a tutorial). Each
        returned `Mapping` therefore has a `peak_value` of `None`.

        Parameters
        ----------
        pix_indexes
            The mesh pixel indexes, either a flat sequence (one group) or a nested sequence (one
            group per entry).
        weight_threshold
            A data pixel is in an image-plane region if its summed mapping weight to the group
            exceeds this value.
        min_pixels
            Connected image-plane regions with fewer than this many pixels are discarded.

        Returns
        -------
        One `Mapping` per group of mesh pixels.
        """
        from autoarray.inversion.mappings import mapping as mapping_module

        return mapping_module.mappings_from(
            mapper=self,
            pix_indexes=pix_indexes,
            weight_threshold=weight_threshold,
            min_pixels=min_pixels,
        )
