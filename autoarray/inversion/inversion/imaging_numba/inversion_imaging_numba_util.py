from typing import List, Optional, Tuple

from autoarray import numba_util

import numpy as np

from autonerves import cached_property


@numba_util.jit()
def psf_weighted_data_from(
    image_native: np.ndarray,
    noise_map_native: np.ndarray,
    kernel_native: np.ndarray,
    native_index_for_slim_index,
) -> np.ndarray:
    """
    The sparse linear algebra uses a matrix of dimensions [image_pixels, image_pixels] that encodes the PSF convolution of
    every pair of image pixels given the noise map. This can be used to efficiently compute the curvature matrix via
    the mappings between image and source pixels, in a way that omits having to perform the PSF convolution on every
    individual source pixel. This provides a significant speed up for inversions of imaging datasets.

    When this is used to perform an inversion, the mapping matrices are not computed, meaning that they cannot be
    used to compute the data vector. This method creates the vector `psf_weighted_data` which allows for the data
    vector to be computed efficiently without the mapping matrix.

    The matrix psf_weighted_data is dimensions [image_pixels] and encodes the PSF convolution with the `weight_map`,
    where the weights are the image-pixel values divided by the noise-map values squared:

    weight = image / noise**2.0

    Parameters
    ----------
    image_native
        The two dimensional masked image of values which `psf_weighted_data` is computed from.
    noise_map_native
        The two dimensional masked noise-map of values which `psf_weighted_data` is computed from.
    kernel_native
        The two dimensional PSF kernel that `psf_weighted_data` encodes the convolution of.
    native_index_for_slim_index
        An array of shape [total_x_pixels*sub_size] that maps pixels from the slimmed array to the native array.

    Returns
    -------
    ndarray
        A matrix that encodes the PSF convolution values between the imaging divided by the noise map**2 that enables
        efficient calculation of the data vector.
    """

    # `kernel_native` is indexed [y, x], so the y half-width comes from
    # shape[0] and the x half-width from shape[1]. Deriving them from the
    # opposite axes is invisible for a square kernel but mis-centres the
    # gather along both axes for a non-square one -- and kernels are only
    # validated as odd per axis, never as square.
    kernel_shift_y = -(kernel_native.shape[0] // 2)
    kernel_shift_x = -(kernel_native.shape[1] // 2)

    image_pixels = len(native_index_for_slim_index)

    psf_weighted_data = np.zeros((image_pixels,))

    weight_map_native = image_native / noise_map_native**2.0

    for ip0 in range(image_pixels):
        ip0_y, ip0_x = native_index_for_slim_index[ip0]

        value = 0.0

        for k0_y in range(kernel_native.shape[0]):
            for k0_x in range(kernel_native.shape[1]):
                iy = ip0_y + k0_y + kernel_shift_y
                ix = ip0_x + k0_x + kernel_shift_x

                # numba @jit() does not bounds-check array reads. Without this
                # guard, a kernel position that lands off the weight-map array
                # (e.g. a mask pixel within `kernel_shift` of the array edge)
                # silently reads uninitialized memory, producing astronomical
                # or non-finite contributions that poison `psf_weighted_data`
                # and the data vector computed from it. A negative index is
                # just as unsafe: it wraps to the opposite edge and quietly
                # convolves in unrelated pixels. Positions off the array
                # contribute zero, matching the zero-padded reference in
                # `inversion_imaging_util.psf_weighted_data_from`.
                if (
                    iy < 0
                    or iy >= weight_map_native.shape[0]
                    or ix < 0
                    or ix >= weight_map_native.shape[1]
                ):
                    continue

                weight_value = weight_map_native[iy, ix]

                if not np.isnan(weight_value):
                    value += kernel_native[k0_y, k0_x] * weight_value

        psf_weighted_data[ip0] = value

    return psf_weighted_data


@numba_util.jit()
def psf_precision_operator_from(
    noise_map_native: np.ndarray, kernel_native: np.ndarray, native_index_for_slim_index
) -> np.ndarray:
    """
    The `psf_precision_operator` matrix is a matrix of dimensions [image_pixels, image_pixels] that encodes the PSF
    convolution of every pair of image pixels given the noise map. This can be used to efficiently compute the
    curvature matrix via the mappings between image and source pixels, in a way that omits having to perform the
    PSF convolution on every individual source pixel. This provides a significant speed up for inversions of imaging
    datasets.

    The limitation of this matrix is that the dimensions of [image_pixels, image_pixels] can exceed many 10s of GB's,
    making it impossible to store in memory and its use in linear algebra calculations extremely. The method
    `psf_precision_operator_sparse_from` describes a compressed representation that overcomes this hurdles. It is
    advised `psf_precision_operator` and this method are only used for testing.

    Parameters
    ----------
    noise_map_native
        The two dimensional masked noise-map of values which psf_precision_operator is computed from.
    kernel_native
        The two dimensional PSF kernel that psf_precision_operator encodes the convolution of.
    native_index_for_slim_index
        An array of shape [total_x_pixels*sub_size] that maps pixels from the slimmed array to the native array.

    Returns
    -------
    ndarray
        A matrix that encodes the PSF convolution values between the noise map that enables efficient calculation of
        the curvature matrix.
    """
    image_pixels = len(native_index_for_slim_index)

    psf_precision_operator = np.zeros((image_pixels, image_pixels))

    for ip0 in range(psf_precision_operator.shape[0]):
        ip0_y, ip0_x = native_index_for_slim_index[ip0]

        for ip1 in range(ip0, psf_precision_operator.shape[1]):
            ip1_y, ip1_x = native_index_for_slim_index[ip1]

            psf_precision_operator[ip0, ip1] += psf_precision_value_from(
                value_native=noise_map_native,
                kernel_native=kernel_native,
                ip0_y=ip0_y,
                ip0_x=ip0_x,
                ip1_y=ip1_y,
                ip1_x=ip1_x,
            )

    for ip0 in range(psf_precision_operator.shape[0]):
        for ip1 in range(ip0, psf_precision_operator.shape[1]):
            psf_precision_operator[ip1, ip0] = psf_precision_operator[ip0, ip1]

    return psf_precision_operator


@numba_util.jit()
def psf_precision_operator_sparse_from(
    noise_map_native: np.ndarray, kernel_native: np.ndarray, native_index_for_slim_index
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The matrix `psf_precision_operator` is a matrix of dimensions [image_pixels, image_pixels] that encodes the PSF
    convolution of every pair of image pixels on the noise map. This can be used to efficiently compute the
    curvature matrix via the mappings between image and source pixels, in a way that omits having to repeat the PSF
    convolution on every individual source pixel. This provides a significant speed up for inversions of imaging
    datasets.

    The limitation of this matrix is that the dimensions of [image_pixels, image_pixels] can exceed many 10s of GB's,
    making it impossible to store in memory and its use in linear algebra calculations slow. This methods creates
    a sparse matrix that can compute the matrix `psf_precision_operator` efficiently, albeit the linear algebra calculations
    in PyAutoArray bypass this matrix entirely to go straight to the curvature matrix.

    for imaging data, psf_precision_operator is a sparse matrix, whereby non-zero entries are only contained for pairs of image pixels
    where the two pixels overlap due to the kernel size. For example, if the kernel size is (11, 11) and two image
    pixels are separated by more than 20 pixels, the kernel will never convolve flux between the two pixels. Two image
    pixels will only share a convolution if they are within `kernel_overlap_size = 2 * kernel_shape - 1` pixels within
    one another.

    Thus, a `psf_precision_operator_preload` matrix of dimensions [image_pixels, kernel_overlap_size ** 2] can be computed
    which significantly reduces the memory consumption by removing the sparsity. Because the dimensions of the second
    axes is no longer `image_pixels`, a second matrix `psf_precision_indexes` must also be computed containing the slim image
    pixel indexes of every entry of `psf_precision_operator`.

    In order for the preload to store half the number of values, owing to the symmetry of the `psf_precision_operator`
    matrix, the image pixel pairs corresponding to the same image pixel are divided by two. This ensures that when the
    curvature matrix is computed these pixels are not double-counted.

    The values stored in `psf_precision_operator_preload` represent the convolution of overlapping noise-maps given the
    PSF kernel. It is common for many values to be neglibly small. Removing these values can speed up the inversion
    and reduce memory at the expense of a numerically irrelevent change of solution.

    This matrix can then be used to compute the `curvature_matrix` in a memory efficient way that exploits the sparsity
    of the linear algebra.

    Parameters
    ----------
    noise_map_native
        The two dimensional masked noise-map of values which `psf_precision_operator` is computed from.
    signal_to_noise_map_native
        The two dimensional masked signal-to-noise-map from which the threshold discarding low S/N image pixel
        pairs is used.
    kernel_native
        The two dimensional PSF kernel that `psf_precision_operator` encodes the convolution of.
    native_index_for_slim_index
        An array of shape [total_x_pixels*sub_size] that maps pixels from the slimmed array to the native array.

    Returns
    -------
    ndarray
        A matrix that encodes the PSF convolution values between the noise map that enables efficient calculation of
        the curvature matrix, where the dimensions are reduced to save memory.
    """

    image_pixels = len(native_index_for_slim_index)

    kernel_overlap_size = (2 * kernel_native.shape[0] - 1) * (
        2 * kernel_native.shape[1] - 1
    )

    psf_precision_operator_tmp = np.zeros((image_pixels, kernel_overlap_size))
    psf_precision_indexes_tmp = np.zeros((image_pixels, kernel_overlap_size))
    psf_precision_lengths = np.zeros(image_pixels)

    for ip0 in range(image_pixels):
        ip0_y, ip0_x = native_index_for_slim_index[ip0]

        kernel_index = 0

        for ip1 in range(ip0, psf_precision_operator_tmp.shape[0]):
            ip1_y, ip1_x = native_index_for_slim_index[ip1]

            noise_value = psf_precision_value_from(
                value_native=noise_map_native,
                kernel_native=kernel_native,
                ip0_y=ip0_y,
                ip0_x=ip0_x,
                ip1_y=ip1_y,
                ip1_x=ip1_x,
            )

            if ip0 == ip1:
                noise_value /= 2.0

            if noise_value > 0.0:
                psf_precision_operator_tmp[ip0, kernel_index] = noise_value
                psf_precision_indexes_tmp[ip0, kernel_index] = ip1
                kernel_index += 1

        psf_precision_lengths[ip0] = kernel_index

    psf_precision_total_pairs = int(np.sum(psf_precision_lengths))

    psf_precision_operator = np.zeros((psf_precision_total_pairs))
    psf_precision_indexes = np.zeros((psf_precision_total_pairs))

    index = 0

    for i in range(image_pixels):
        for data_index in range(int(psf_precision_lengths[i])):
            psf_precision_operator[index] = psf_precision_operator_tmp[i, data_index]
            psf_precision_indexes[index] = psf_precision_indexes_tmp[i, data_index]

            index += 1

    return (psf_precision_operator, psf_precision_indexes, psf_precision_lengths)


@numba_util.jit()
def psf_precision_value_from(
    value_native: np.ndarray,
    kernel_native: np.ndarray,
    ip0_y,
    ip0_x,
    ip1_y,
    ip1_x,
    renormalize=False,
) -> float:
    """
    Compute the value of an entry of the `psf_precision_operator` matrix, where this entry encodes the PSF convolution of
    the noise-map between two image pixels.

    The calculation is performed by over-laying the PSF kernel over two noise-map pixels in 2D. For all pixels where
    the two overlaid PSF kernels overlap, the following calculation is performed for every noise map value:

    `value = kernel_value_0 * kernel_value_1 * (1.0 / noise_value) ** 2.0`

    This calculation infers the fraction of flux that every PSF convolution will move between each pair of noise-map
    pixels and can therefore be used to efficiently calculate the curvature_matrix that is used in the linear algebra
    calculation of an inversion.

    The sum of all values where kernel pixels overlap is returned to give the `psf_precision_operator` value.

    Parameters
    ----------
    value_native
        A two dimensional masked array of values (e.g. a noise-map, signal to noise map) which the psf_precision_operator curvature
        values are computed from.
    kernel_native
        The two dimensional PSF kernel that psf_precision_operator encodes the convolution of.
    ip0_y
        The y index of the first image pixel in the image pixel pair.
    ip0_x
        The x index of the first image pixel in the image pixel pair.
    ip1_y
        The y index of the second image pixel in the image pixel pair.
    ip1_x
        The x index of the second image pixel in the image pixel pair.

    Returns
    -------
    float
        The psf_precision_operator value that encodes the value of PSF convolution between a pair of image pixels.

    """

    curvature_value = 0.0

    # `kernel_native` is indexed [y, x], so the y half-width comes from
    # shape[0] and the x half-width from shape[1]. Deriving them from the
    # opposite axes is invisible for a square kernel but mis-centres the
    # gather along both axes for a non-square one -- and kernels are only
    # validated as odd per axis, never as square.
    kernel_shift_y = -(kernel_native.shape[0] // 2)
    kernel_shift_x = -(kernel_native.shape[1] // 2)

    ip_y_offset = ip0_y - ip1_y
    ip_x_offset = ip0_x - ip1_x

    if (
        ip_y_offset < 2 * kernel_shift_y
        or ip_y_offset > -2 * kernel_shift_y
        or ip_x_offset < 2 * kernel_shift_x
        or ip_x_offset > -2 * kernel_shift_x
    ):
        return curvature_value

    kernel_pixels = kernel_native.shape[0] * kernel_native.shape[1]
    kernel_count = 0

    for k0_y in range(kernel_native.shape[0]):
        for k0_x in range(kernel_native.shape[1]):
            iy = ip0_y + k0_y + kernel_shift_y
            ix = ip0_x + k0_x + kernel_shift_x

            # numba @jit() does not bounds-check array reads. Without this
            # guard, a kernel position that lands off the noise-map array
            # (e.g. a mask pixel within `kernel_shift` of the array edge)
            # silently reads uninitialized memory, producing astronomical
            # or non-finite contributions that poison the entire
            # psf_precision_operator and downstream curvature matrix.
            if (
                iy < 0
                or iy >= value_native.shape[0]
                or ix < 0
                or ix >= value_native.shape[1]
            ):
                continue

            value = value_native[iy, ix]

            if value > 0.0:
                k1_y = k0_y + ip_y_offset
                k1_x = k0_x + ip_x_offset

                if (
                    k1_y >= 0
                    and k1_x >= 0
                    and k1_y < kernel_native.shape[0]
                    and k1_x < kernel_native.shape[1]
                ):
                    kernel_count += 1

                    kernel_value_0 = kernel_native[k0_y, k0_x]
                    kernel_value_1 = kernel_native[k1_y, k1_x]

                    curvature_value += (
                        kernel_value_0 * kernel_value_1 * (1.0 / value) ** 2.0
                    )

    if renormalize:
        if kernel_count > 0:
            curvature_value *= kernel_pixels / kernel_count

    return curvature_value


@numba_util.jit()
def data_vector_via_blurred_mapping_matrix_from(
    blurred_mapping_matrix: np.ndarray, image: np.ndarray, noise_map: np.ndarray
) -> np.ndarray:
    r"""
    Returns the data vector `D` from a blurred mapping matrix `f` and the 1D image `d` and 1D noise-map $\sigma$`
    (see Warren & Dye 2003).

    Parameters
    ----------
    blurred_mapping_matrix
        The matrix representing the blurred mappings between sub-grid pixels and pixelization pixels.
    image
        Flattened 1D array of the observed image the inversion is fitting.
    noise_map
        Flattened 1D array of the noise-map used by the inversion during the fit.
    """

    data_shape = blurred_mapping_matrix.shape

    data_vector = np.zeros(data_shape[1])

    for data_index in range(data_shape[0]):
        for pix_index in range(data_shape[1]):
            data_vector[pix_index] += (
                image[data_index]
                * blurred_mapping_matrix[data_index, pix_index]
                / (noise_map[data_index] ** 2.0)
            )

    return data_vector


@numba_util.jit()
def data_vector_via_psf_weighted_data_from(
    psf_weighted_data: np.ndarray,
    data_to_pix_unique: np.ndarray,
    data_weights: np.ndarray,
    pix_lengths: np.ndarray,
    pix_pixels: int,
) -> np.ndarray:
    r"""
    Returns the data vector `D` from the `psf_weighted_data` matrix (see `psf_weighted_data_from`), which encodes the
    the 1D image `d` and 1D noise-map values `\sigma` (see Warren & Dye 2003).

    This uses the array `data_to_pix_unique`, which describes the unique mappings of every set of image sub-pixels to
    pixelization pixels and `data_weights`, which describes how many sub-pixels uniquely map to each pixelization
    pixels (see `data_slim_to_pixelization_unique_from`).

    Parameters
    ----------
    psf_weighted_data
        A matrix that encodes the PSF convolution values between the imaging divided by the noise map**2 that enables
        efficient calculation of the data vector.
    data_to_pix_unique
        An array that maps every data pixel index (e.g. the masked image pixel indexes in 1D) to its unique set of
        pixelization pixel indexes (see `data_slim_to_pixelization_unique_from`).
    data_weights
        For every unique mapping between a set of data sub-pixels and a pixelization pixel, the weight of these mapping
        based on the number of sub-pixels that map to pixelization pixel.
    pix_lengths
        A 1D array describing how many unique pixels each data pixel maps too, which is used to iterate over
        `data_to_pix_unique` and `data_weights`.
    pix_pixels
        The total number of pixels in the pixelization that reconstructs the data.
    """

    data_pixels = psf_weighted_data.shape[0]

    data_vector = np.zeros(pix_pixels)

    for data_0 in range(data_pixels):
        for pix_0_index in range(pix_lengths[data_0]):
            data_0_weight = data_weights[data_0, pix_0_index]
            pix_0 = data_to_pix_unique[data_0, pix_0_index]

            data_vector[pix_0] += data_0_weight * psf_weighted_data[data_0]

    return data_vector


@numba_util.jit()
def curvature_matrix_with_added_to_diag_from(
    curvature_matrix: np.ndarray,
    value: float,
    no_regularization_index_list: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    It is common for the `curvature_matrix` computed to not be positive-definite, leading for the inversion
    via `np.linalg.solve` to fail and raise a `LinAlgError`.

    In many circumstances, adding a small numerical value of `1.0e-8` to the diagonal of the `curvature_matrix`
    makes it positive definite, such that the inversion is performed without raising an error.

    This function adds this numerical value to the diagonal of the curvature matrix.

    Parameters
    ----------
    curvature_matrix
        The curvature matrix which is being constructed in order to solve a linear system of equations.
    """

    for i in no_regularization_index_list:
        curvature_matrix[i, i] += value

    return curvature_matrix


# ---------------------------------------------------------------------------
# Two-stage mapper x mapper threshold (PyAutoArray#507 step 2)
# ---------------------------------------------------------------------------
#
# `curvature_matrix_via_sparse_operator_from` has two implementations with
# identical contracts (see their docstrings): the direct quadruple loop, whose
# cost is `sum_pairs u0 * u1` irregular read-modify-writes and does not depend
# on `pix_pixels`; and the two-stage source-space accumulator, whose cost grows
# linearly in `pix_pixels` but is dominated by contiguous, vectorisable AXPYs.
# The two-stage form therefore must lose eventually, and this is the measured
# point at which it is switched off.
#
# Measured by sweeping `pix_pixels` on the two production HST geometries -- the
# real 15361-pixel sparse operator and real mapper mappings, with only the
# source-space extent varied (autolens_profiling, OMP_NUM_THREADS=1). Speed-up
# of two-stage over direct:
#
#   pix_pixels          128    784   1250   2048   4096   6144   8192
#   rectangular u0=4.0  3.10   2.93   2.47   2.10   1.36   1.12   1.04
#   delaunay    u0=1.55 1.79   1.72   1.53   1.33   1.04   1.01   0.98
#
# So the crossover is geometry-dependent -- the narrow-mapping Delaunay
# geometry reaches parity near 8192 source pixels while the wide-mapping
# bilinear one is still ahead there -- and there is *no* crossover anywhere
# inside the range any PyAuto pixelization is run at. The threshold below is
# deliberately the conservative end of the measured envelope rather than a
# fitted crossover: at 4096 both geometries still favour the two-stage kernel,
# and above it the two forms are within a few per cent of each other anyway, so
# picking the direct one costs nothing. It is *not* a silent heuristic: it is a
# single explicit constant, and it can be overridden per call through the
# `two_stage_max_pix_pixels` argument (which is how both branches are tested).
#
# For scale: a 4096-pixel source makes `F` a 134 MB dense matrix whose Cholesky
# factorisation alone is ~2e10 flops, so the inversion is long past being
# dominated by this kernel by the time the threshold is in play.
CURVATURE_TWO_STAGE_MAX_PIX_PIXELS = 4096


@numba_util.jit()
def curvature_matrix_via_sparse_operator_from(
    psf_precision_operator: np.ndarray,
    psf_precision_indexes: np.ndarray,
    psf_precision_lengths: np.ndarray,
    data_to_pix_unique: np.ndarray,
    data_weights: np.ndarray,
    pix_lengths: np.ndarray,
    pix_pixels: int,
    two_stage_max_pix_pixels: int = CURVATURE_TWO_STAGE_MAX_PIX_PIXELS,
) -> np.ndarray:
    """
    Returns the mapper x mapper block of the curvature matrix `F` (see Warren & Dye
    2003) from the sparse PSF precision operator.

    This is the entry point the inversion calls. It selects between two
    implementations with identical inputs, outputs and contracts:

    - `curvature_matrix_via_sparse_operator_two_stage_from`, which accumulates a
      dense source-space vector per data pixel and then writes whole rows of `F`
      with contiguous AXPYs. Faster for every source-space size any PyAuto
      pixelization uses (2.9x at the HST rectangular fiducial), because it
      replaces `sum_pairs u0 * u1` irregular read-modify-writes into a multi-MB
      matrix with `sum_pairs u1` L1-resident scatters plus vectorisable dense
      adds.
    - `curvature_matrix_via_sparse_operator_direct_from`, the quadruple loop,
      whose cost does not grow with `pix_pixels` and which therefore takes over
      above `two_stage_max_pix_pixels`.

    The two agree to floating-point reassociation, not bit-identically: the
    two-stage form sums the same products in a different order. The measured
    maximum relative difference on the production HST geometries is ~4e-13,
    three orders inside the `rtol=1e-6` the likelihood is pinned at.

    Parameters
    ----------
    psf_precision_operator
        A matrix that precomputes the values for fast computation of the curvature matrix in a memory efficient way.
    psf_precision_indexes
        The image-pixel indexes of the values stored in the w tilde preload matrix, which are used to compute
        the weights of the data values when computing the curvature matrix.
    psf_precision_lengths
        The number of image pixels in every row of `psf_precision_operator`, which is iterated over when computing the
        curvature matrix.
    data_to_pix_unique
        An array that maps every data pixel index (e.g. the masked image pixel indexes in 1D) to its unique set of
        pixelization pixel indexes (see `data_slim_to_pixelization_unique_from`).
    data_weights
        For every unique mapping between a set of data sub-pixels and a pixelization pixel, the weight of these mapping
        based on the number of sub-pixels that map to pixelization pixel.
    pix_lengths
        A 1D array describing how many unique pixels each data pixel maps too, which is used to iterate over
        `data_to_pix_unique` and `data_weights`.
    pix_pixels
        The total number of pixels in the pixelization that reconstructs the data.
    two_stage_max_pix_pixels
        The largest `pix_pixels` for which the two-stage implementation is used;
        above it the direct loop is. Defaults to the measured
        `CURVATURE_TWO_STAGE_MAX_PIX_PIXELS`; exposed so that both branches can
        be exercised without building a source space of that size.

    Returns
    -------
    ndarray
        The curvature matrix `F` (see Warren & Dye 2003).
    """

    if pix_pixels <= two_stage_max_pix_pixels:
        return curvature_matrix_via_sparse_operator_two_stage_from(
            psf_precision_operator=psf_precision_operator,
            psf_precision_indexes=psf_precision_indexes,
            psf_precision_lengths=psf_precision_lengths,
            data_to_pix_unique=data_to_pix_unique,
            data_weights=data_weights,
            pix_lengths=pix_lengths,
            pix_pixels=pix_pixels,
        )

    return curvature_matrix_via_sparse_operator_direct_from(
        psf_precision_operator=psf_precision_operator,
        psf_precision_indexes=psf_precision_indexes,
        psf_precision_lengths=psf_precision_lengths,
        data_to_pix_unique=data_to_pix_unique,
        data_weights=data_weights,
        pix_lengths=pix_lengths,
        pix_pixels=pix_pixels,
    )


@numba_util.jit()
def curvature_matrix_via_sparse_operator_direct_from(
    psf_precision_operator: np.ndarray,
    psf_precision_indexes: np.ndarray,
    psf_precision_lengths: np.ndarray,
    data_to_pix_unique: np.ndarray,
    data_weights: np.ndarray,
    pix_lengths: np.ndarray,
    pix_pixels: int,
) -> np.ndarray:
    """
    Returns the curvature matrix `F` (see Warren & Dye 2003) by computing it using `psf_precision_operator`
    (see `psf_precision_operator_from`) for an imaging inversion.

    To compute the curvature matrix via psf_precision_operator the following matrix multiplication is normally performed:

    curvature_matrix = mapping_matrix.T * psf_precision_operator * mapping matrix

    This function speeds this calculation up in two ways:

    1) Instead of using `psf_precision_operator` (dimensions [image_pixels, image_pixels] it uses a compressed
     `psf_precision_operator` (dimensions [image_pixels, kernel_overlap]). The massive reduction in the size of this matrix in memory allows for much fast
    computation.

    2) It omits the `mapping_matrix` and instead uses directly the 1D vector that maps every image pixel to a source
    pixel `native_index_for_slim_index`. This exploits the sparsity in the `mapping_matrix` to directly
    compute the `curvature_matrix` (e.g. it condenses the triple matrix multiplication into a double for loop!).

    Parameters
    ----------
    psf_precision_operator
        A matrix that precomputes the values for fast computation of the curvature matrix in a memory efficient way.
    psf_precision_indexes
        The image-pixel indexes of the values stored in the w tilde preload matrix, which are used to compute
        the weights of the data values when computing the curvature matrix.
    psf_precision_lengths
        The number of image pixels in every row of `psf_precision_operator`, which is iterated over when computing the
        curvature matrix.
    data_to_pix_unique
        An array that maps every data pixel index (e.g. the masked image pixel indexes in 1D) to its unique set of
        pixelization pixel indexes (see `data_slim_to_pixelization_unique_from`).
    data_weights
        For every unique mapping between a set of data sub-pixels and a pixelization pixel, the weight of these mapping
        based on the number of sub-pixels that map to pixelization pixel.
    pix_lengths
        A 1D array describing how many unique pixels each data pixel maps too, which is used to iterate over
        `data_to_pix_unique` and `data_weights`.
    pix_pixels
        The total number of pixels in the pixelization that reconstructs the data.

    Returns
    -------
    ndarray
        The curvature matrix `F` (see Warren & Dye 2003).
    """

    data_pixels = psf_precision_lengths.shape[0]

    curvature_matrix = np.zeros((pix_pixels, pix_pixels))

    curvature_index = 0

    for data_0 in range(data_pixels):

        # Hoisted once per data pixel and once per stored pair (PyAutoArray#507
        # step 1). The unhoisted form re-read `data_weights[data_1, pix_1_index]`
        # and `data_to_pix_unique[data_1, pix_1_index]` inside the innermost
        # loop, so every one of `data_1`'s u1 mappings was gathered u0 times from
        # a wide-stride 2-D array; and `curvature_matrix[pix_0, pix_1]` re-did the
        # row offset multiply on every accumulation. Taking 1-D row views and the
        # `curvature_matrix[pix_0]` row view leaves the arithmetic untouched --
        # the accumulated expression below is operand-for-operand the one it
        # replaces, so the result is bit-identical, which
        # `curvature_matrix_via_sparse_operator_reference_from` and its test
        # assert directly.
        pix_lengths_0 = pix_lengths[data_0]
        pix_row_0 = data_to_pix_unique[data_0]
        weight_row_0 = data_weights[data_0]

        for data_1_index in range(psf_precision_lengths[data_0]):
            data_1 = psf_precision_indexes[curvature_index]
            psf_precision_value = psf_precision_operator[curvature_index]

            curvature_index += 1

            pix_lengths_1 = pix_lengths[data_1]
            pix_row_1 = data_to_pix_unique[data_1]
            weight_row_1 = data_weights[data_1]

            for pix_0_index in range(pix_lengths_0):
                data_0_weight = weight_row_0[pix_0_index]
                curvature_row = curvature_matrix[pix_row_0[pix_0_index]]

                for pix_1_index in range(pix_lengths_1):
                    curvature_row[pix_row_1[pix_1_index]] += (
                        data_0_weight
                        * weight_row_1[pix_1_index]
                        * psf_precision_value
                    )

    for i in range(pix_pixels):
        for j in range(i, pix_pixels):
            curvature_matrix[i, j] += curvature_matrix[j, i]

    for i in range(pix_pixels):
        for j in range(i, pix_pixels):
            curvature_matrix[j, i] = curvature_matrix[i, j]

    return curvature_matrix


@numba_util.jit()
def curvature_matrix_via_sparse_operator_two_stage_from(
    psf_precision_operator: np.ndarray,
    psf_precision_indexes: np.ndarray,
    psf_precision_lengths: np.ndarray,
    data_to_pix_unique: np.ndarray,
    data_weights: np.ndarray,
    pix_lengths: np.ndarray,
    pix_pixels: int,
) -> np.ndarray:
    """
    The mapper x mapper block of `F`, computed in two stages via a dense
    source-space accumulator (PyAutoArray#507 step 2). Same inputs, same outputs
    and same halved-diagonal / `A + A.T` contract as
    `curvature_matrix_via_sparse_operator_direct_from`; only the order of the
    summation differs, so the two agree to floating-point reassociation
    (`rtol=1e-6` is the pinned tolerance; the observed difference is far smaller)
    rather than bit-identically.

    The direct kernel's innermost work is

        for each stored pair (data_0, data_1):
            for each of data_0's u0 mappings (pix_0, w0):
                for each of data_1's u1 mappings (pix_1, w1):
                    F[pix_0, pix_1] += w0 * w1 * W(data_0, data_1)

    -- `u0 * u1` irregular read-modify-writes per stored pair, scattered across a
    `pix_pixels ** 2` matrix that at HST resolution is 4.9 MB, far outside L2.
    Measured at the HST rectangular fiducial that is 1.77e8 accumulations at
    ~1.4 ns each.

    The same sum factorises, because `w0` does not depend on `data_1`:

        a[p] = sum over data_0's stored pairs of W(data_0, data_1) * w1(data_1, p)
        F[pix_0, :] += w0 * a[:]     for each of data_0's u0 mappings

    Stage 1 accumulates `a` -- one scatter per (stored pair, mapping of data_1),
    i.e. `u1` rather than `u0 * u1` -- into an L1-resident `pix_pixels` vector.
    Stage 2 is `u0` contiguous, vectorisable AXPYs of length `pix_pixels` into
    whole rows of `F`.

    The trade is `sum_pairs u0 * u1` scattered RMWs for
    `sum_pairs u1` L1 scatters plus `(sum_data u0 + data_pixels) * pix_pixels`
    dense ops. It is therefore *not* unconditionally faster: it wins when the
    source space is small enough for the accumulator and a row of `F` to stay
    cache-resident and the mappings are wide (bilinear, u0 = 4: 2.9x at the HST
    rectangular fiducial), and it was expected to lose for narrow barycentric
    mappings on a large source space (Delaunay, u0 ~ 1.55). Measured, it does
    not lose there either: on the HST Delaunay N=1500 fixed-light cell (u0 =
    1.60, one thread, autolens_profiling#274, RAL job 343394) the two-stage
    kernel is 1.20x faster than the direct loop at the site (85.0 vs 102.1 ms)
    and the direct loop costs 6.4 % more on the whole likelihood call; a
    touched-index variant of stage 2, which scatters over and re-zeroes only the
    indices stage 1 touched, is slower than the plain two-stage form as well
    (97.0 ms), because a 1500-long fp64 AXPY is 12 KB and L1-resident while the
    index bookkeeping is not free. `curvature_matrix_via_sparse_operator_from`
    therefore selects on the source pixel count alone -- two-stage at or below
    `CURVATURE_TWO_STAGE_MAX_PIX_PIXELS` (4096), the direct loop above it.

    Parameters and return value are exactly those of
    `curvature_matrix_via_sparse_operator_direct_from`.
    """

    data_pixels = psf_precision_lengths.shape[0]

    curvature_matrix = np.zeros((pix_pixels, pix_pixels))

    # The per-data-pixel source-space accumulator, allocated once and zeroed
    # after every data pixel (it is left clean by the loop below, so the
    # allocation's own zeros are correct for the first data pixel).
    source_accumulator = np.zeros(pix_pixels)

    curvature_index = 0

    for data_0 in range(data_pixels):

        pair_length_0 = psf_precision_lengths[data_0]
        pix_lengths_0 = pix_lengths[data_0]

        if pix_lengths_0 == 0:
            # No mappings for this data pixel: it contributes nothing, but its
            # stored pairs must still be stepped over.
            curvature_index += pair_length_0
            continue

        # -- stage 1: accumulate the dense source-space vector ---------------
        for data_1_index in range(pair_length_0):
            data_1 = psf_precision_indexes[curvature_index]
            psf_precision_value = psf_precision_operator[curvature_index]

            curvature_index += 1

            pix_row_1 = data_to_pix_unique[data_1]
            weight_row_1 = data_weights[data_1]

            for pix_1_index in range(pix_lengths[data_1]):
                source_accumulator[pix_row_1[pix_1_index]] += (
                    weight_row_1[pix_1_index] * psf_precision_value
                )

        # -- stage 2: one contiguous AXPY per mapping of data_0 --------------
        pix_row_0 = data_to_pix_unique[data_0]
        weight_row_0 = data_weights[data_0]

        for pix_0_index in range(pix_lengths_0):
            data_0_weight = weight_row_0[pix_0_index]
            curvature_row = curvature_matrix[pix_row_0[pix_0_index]]

            for pix_1 in range(pix_pixels):
                curvature_row[pix_1] += data_0_weight * source_accumulator[pix_1]

        for pix_1 in range(pix_pixels):
            source_accumulator[pix_1] = 0.0

    for i in range(pix_pixels):
        for j in range(i, pix_pixels):
            curvature_matrix[i, j] += curvature_matrix[j, i]

    for i in range(pix_pixels):
        for j in range(i, pix_pixels):
            curvature_matrix[j, i] = curvature_matrix[i, j]

    return curvature_matrix


# The shape (rows, columns) in image pixels of the tiles `CurvatureTiles` cuts the masked
# image into. Smaller tiles see fewer source pixels each, larger ones give BLAS more to do per
# call. 8 x 8, 8 x 16 and 16 x 16 are within ~15% of each other on HST and JWST data.
CURVATURE_TILE_SHAPE = (8, 16)

# `CurvatureTiles` is used when the squared source pixels its tiles see come to at most this
# share of the operations of `curvature_matrix_via_sparse_operator_from`. On one AVX-512 thread
# it was faster at every share up to 0.19 (HST, JWST) and 1.7x slower at 0.34 (Euclid, whose
# coarse pixels make each tile see over half of the source).
CURVATURE_TILES_MAX_WORK_SHARE = 0.2


@numba_util.jit()
def curvature_tile_sources_from(
    corner_y,
    corner_x,
    tile_shape,
    kernel_shape,
    slim_index_native,
    data_to_pix_unique,
    pix_lengths,
    source_to_local,
    local_to_source,
):
    """
    Lists the source pixels whose PSF-blurred images overlap one tile, in increasing order.

    `local_to_source[:total]` is filled with them, and `source_to_local` with each one's position
    in that list. Every other entry of `source_to_local` must be -1 on entry and is left alone,
    so the caller resets only the entries that were set.

    Returns
    -------
    int
        The number of source pixels (`total`).
    """
    y_min = max(0, corner_y + kernel_shape[0] // 2 - kernel_shape[0] + 1)
    y_max = min(
        slim_index_native.shape[0], corner_y + tile_shape[0] + kernel_shape[0] // 2
    )
    x_min = max(0, corner_x + kernel_shape[1] // 2 - kernel_shape[1] + 1)
    x_max = min(
        slim_index_native.shape[1], corner_x + tile_shape[1] + kernel_shape[1] // 2
    )

    for y in range(y_min, y_max):
        for x in range(x_min, x_max):
            data = slim_index_native[y, x]
            if data >= 0:
                for pix_index in range(pix_lengths[data]):
                    source_to_local[data_to_pix_unique[data, pix_index]] = 0

    total = 0
    for pix in range(source_to_local.shape[0]):
        if source_to_local[pix] == 0:
            source_to_local[pix] = total
            local_to_source[total] = pix
            total += 1

    return total


@numba_util.jit()
def curvature_tile_blurred_mapping_matrix_from(
    corner_y,
    corner_x,
    tile_shape,
    kernel_shape,
    kernel_padded,
    slim_index_native,
    inverse_noise,
    data_to_pix_unique,
    data_weights,
    pix_lengths,
    source_to_local,
    total,
    blurred_mapping_matrix,
):
    """
    Fills `blurred_mapping_matrix[:total]` with one tile's part of the PSF-blurred mapping matrix
    divided by the noise, one row per source pixel of `curvature_tile_sources_from`.

    Each image pixel's PSF footprint on the tile is formed once and then added to the row of every
    source pixel it maps to. `inverse_noise` is zero for the tile's masked pixels.
    """
    tile_y, tile_x = tile_shape
    tile_pixels = tile_y * tile_x

    y_min = max(0, corner_y + kernel_shape[0] // 2 - kernel_shape[0] + 1)
    y_max = min(slim_index_native.shape[0], corner_y + tile_y + kernel_shape[0] // 2)
    x_min = max(0, corner_x + kernel_shape[1] // 2 - kernel_shape[1] + 1)
    x_max = min(slim_index_native.shape[1], corner_x + tile_x + kernel_shape[1] // 2)

    footprint = np.zeros(tile_pixels)
    blurred_mapping_matrix[:total] = 0.0

    for y in range(y_min, y_max):
        kernel_y = corner_y - y + kernel_shape[0] // 2 + tile_y - 1
        for x in range(x_min, x_max):
            data = slim_index_native[y, x]
            if data < 0:
                continue

            kernel_x = corner_x - x + kernel_shape[1] // 2 + tile_x - 1

            for row in range(tile_y):
                for column in range(tile_x):
                    footprint[row * tile_x + column] = (
                        kernel_padded[kernel_y + row, kernel_x + column]
                        * inverse_noise[row * tile_x + column]
                    )

            for pix_index in range(pix_lengths[data]):
                local = source_to_local[data_to_pix_unique[data, pix_index]]
                weight = data_weights[data, pix_index]
                for i in range(tile_pixels):
                    blurred_mapping_matrix[local, i] += weight * footprint[i]


@numba_util.jit()
def curvature_tile_linear_functions_from(
    slim_index, inverse_noise, operated_mapping_matrix, total, blurred_mapping_matrix
):
    """
    Fills the rows of `blurred_mapping_matrix` after the first `total` with one tile's part of the
    linear functions' operated mapping matrix divided by the noise, one row per function.
    """
    for i in range(slim_index.shape[0]):
        data = slim_index[i]
        for function in range(operated_mapping_matrix.shape[1]):
            blurred_mapping_matrix[total + function, i] = (
                operated_mapping_matrix[data, function] * inverse_noise[i]
                if data >= 0
                else 0.0
            )


@numba_util.jit()
def curvature_tile_added_from(
    curvature_matrix, off_diag, tile_curvature, local_to_source, total
):
    """
    Adds the upper triangle of one tile's curvature matrix to that of `curvature_matrix`, and its
    columns after the first `total`, those of the linear functions, to `off_diag`.
    """
    for i in range(total):
        curvature_row = curvature_matrix[local_to_source[i]]
        for j in range(i, total):
            curvature_row[local_to_source[j]] += tile_curvature[i, j]

        off_diag_row = off_diag[local_to_source[i]]
        for function in range(off_diag.shape[1]):
            off_diag_row[function] += tile_curvature[i, total + function]


@numba_util.jit()
def curvature_tiles_work_from(
    corners,
    tile_shape,
    kernel_shape,
    slim_index_native,
    data_to_pix_unique,
    pix_lengths,
    pix_pixels,
):
    """
    The sum over tiles of the squared number of source pixels each one sees, which sets the cost of
    `CurvatureTiles.curvature_matrix_from`. Counting it costs about 1% of what it predicts.
    """
    source_to_local = np.full(pix_pixels, -1, np.int64)
    local_to_source = np.zeros(pix_pixels, np.int64)

    work = 0
    for tile in range(corners.shape[0]):
        total = curvature_tile_sources_from(
            corners[tile, 0],
            corners[tile, 1],
            tile_shape,
            kernel_shape,
            slim_index_native,
            data_to_pix_unique,
            pix_lengths,
            source_to_local,
            local_to_source,
        )
        work += total * total
        for i in range(total):
            source_to_local[local_to_source[i]] = -1

    return work


@numba_util.jit()
def symmetric_from_upper_triangle(matrix):
    """Copies the upper triangle of a square matrix to its lower one, in place."""
    size = matrix.shape[0]
    block = 64
    for i_0 in range(0, size, block):
        for j_0 in range(i_0, size, block):
            for i in range(i_0, min(i_0 + block, size)):
                for j in range(max(j_0, i + 1), min(j_0 + block, size)):
                    matrix[j, i] = matrix[i, j]


class CurvatureTiles:
    def __init__(
        self,
        noise_map_native: np.ndarray,
        kernel_native: np.ndarray,
        native_index_for_slim_index: np.ndarray,
        tile_shape=CURVATURE_TILE_SHAPE,
    ):
        """
        Computes the mapper x mapper block of the curvature matrix `F` tile by tile with BLAS.

        With `B` the PSF-blurred mapping matrix divided by the noise, `F = B^T B`. `B` is far too
        large and too empty to form whole, but the pixels of a small tile of the image see only the
        few hundred source pixels within the PSF's reach. This class forms `B` for one tile at a time
        as a small dense matrix, squares it with one BLAS `dsyrk` call, and adds the result to `F`.

        It gives the same matrix as `curvature_matrix_via_sparse_operator_from` to floating-point
        reassociation (about 1e-15), and unlike it never reads the stored PSF precision operator. It
        is faster when a tile sees a small part of the source, which `is_faster` decides.

        Everything stored here depends on the dataset only, and is about as large as the noise map.

        Parameters
        ----------
        noise_map_native
            The two dimensional masked noise-map, whose masked values are not read.
        kernel_native
            The two dimensional PSF kernel.
        native_index_for_slim_index
            An array of shape [image_pixels, 2] that maps slim image pixels to native ones.
        tile_shape
            The (rows, columns) of a tile, in image pixels.
        """
        tile_y, tile_x = tile_shape
        native = np.asarray(native_index_for_slim_index).astype("int64")
        native_y, native_x = (native - native.min(axis=0)).T

        tiles_y = native_y.max() // tile_y + 1
        tiles_x = native_x.max() // tile_x + 1

        slim_index_native = np.full((tiles_y * tile_y, tiles_x * tile_x), -1, np.int64)
        slim_index_native[native_y, native_x] = np.arange(len(native))

        inverse_noise = np.zeros(slim_index_native.shape)
        inverse_noise[native_y, native_x] = (
            1.0 / np.asarray(noise_map_native)[native[:, 0], native[:, 1]]
        )

        def tiled(array):
            return (
                array.reshape(tiles_y, tile_y, tiles_x, tile_x)
                .transpose(0, 2, 1, 3)
                .reshape(tiles_y * tiles_x, tile_y * tile_x)
            )

        occupied = np.any(tiled(slim_index_native) >= 0, axis=1)
        corners = np.array(
            [(y * tile_y, x * tile_x) for y in range(tiles_y) for x in range(tiles_x)]
        )

        self.tile_shape = (int(tile_y), int(tile_x))
        self.kernel_shape = tuple(int(size) for size in kernel_native.shape)
        self.kernel_padded = np.pad(
            np.asarray(kernel_native, dtype="float64"),
            ((tile_y - 1, tile_y - 1), (tile_x - 1, tile_x - 1)),
        )
        self.slim_index_native = slim_index_native
        self.inverse_noise = np.ascontiguousarray(tiled(inverse_noise)[occupied])
        self.slim_index = np.ascontiguousarray(tiled(slim_index_native)[occupied])
        self.corners = np.ascontiguousarray(corners[occupied])

    def is_faster(
        self,
        data_to_pix_unique: np.ndarray,
        pix_lengths: np.ndarray,
        pix_pixels: int,
        psf_precision_pairs: int,
    ) -> bool:
        """
        Whether this is the faster way to compute a mapper's curvature matrix, by comparing the
        operations it needs to those of `curvature_matrix_via_sparse_operator_from`
        (see `CURVATURE_TILES_MAX_WORK_SHARE`).

        Always False for a PSF with negative values: the stored precision operator leaves out pairs
        whose value is not positive, so the two would not agree.

        Parameters
        ----------
        psf_precision_pairs
            The number of image-pixel pairs the PSF precision operator stores.
        """
        if self.kernel_padded.min() < 0.0:
            return False

        mappings = float(np.sum(pix_lengths))
        mappings_per_pixel = mappings / len(pix_lengths)

        pair_work = psf_precision_pairs * mappings_per_pixel

        if pix_pixels <= CURVATURE_TWO_STAGE_MAX_PIX_PIXELS:
            row_work = mappings * pix_pixels
        else:
            row_work = pair_work * mappings_per_pixel

        tiles_work = curvature_tiles_work_from(
            self.corners,
            self.tile_shape,
            self.kernel_shape,
            self.slim_index_native,
            data_to_pix_unique,
            pix_lengths,
            pix_pixels,
        )

        return tiles_work <= CURVATURE_TILES_MAX_WORK_SHARE * (pair_work + row_work)

    def curvature_matrix_from(
        self,
        data_to_pix_unique: np.ndarray,
        data_weights: np.ndarray,
        pix_lengths: np.ndarray,
        pix_pixels: int,
        operated_mapping_matrix_list: Optional[List[np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        The curvature matrix `F` of one mapper and, if `operated_mapping_matrix_list` is given, its block
        with linear functions such as the Gaussians of the lens light.

        That block is `B^T L`, where `L` is the linear functions' operated mapping matrix divided by the
        noise. `L` is added to each tile's matrix as more rows, so the one BLAS call gives both blocks and
        no linear function has to be convolved again.

        Parameters
        ----------
        data_to_pix_unique, data_weights, pix_lengths, pix_pixels
            As in `curvature_matrix_via_sparse_operator_from`.
        operated_mapping_matrix_list
            The PSF-convolved images of the linear functions, each of shape [image_pixels, functions].

        Returns
        -------
        The [pix_pixels, pix_pixels] matrix, and the [pix_pixels, functions] one or None.
        """
        from scipy.linalg.blas import dsyrk

        if operated_mapping_matrix_list is None:
            operated_mapping_matrix = np.zeros((len(pix_lengths), 0))
        else:
            operated_mapping_matrix = np.hstack(
                [np.asarray(matrix) for matrix in operated_mapping_matrix_list]
            )

        functions = operated_mapping_matrix.shape[1]
        rows_max = pix_pixels + functions

        curvature_matrix = np.zeros((pix_pixels, pix_pixels))
        off_diag = np.zeros((pix_pixels, functions))

        source_to_local = np.full(pix_pixels, -1, np.int64)
        local_to_source = np.zeros(pix_pixels, np.int64)
        blurred_mapping_matrix = np.empty(
            (rows_max, self.tile_shape[0] * self.tile_shape[1])
        )
        # One buffer for every tile's result: a new one each time is given back to the system and
        # paged in again.
        tile_curvature_buffer = np.empty(rows_max**2)

        for tile, (corner_y, corner_x) in enumerate(self.corners):
            total = curvature_tile_sources_from(
                corner_y,
                corner_x,
                self.tile_shape,
                self.kernel_shape,
                self.slim_index_native,
                data_to_pix_unique,
                pix_lengths,
                source_to_local,
                local_to_source,
            )

            if total == 0:
                continue

            curvature_tile_blurred_mapping_matrix_from(
                corner_y,
                corner_x,
                self.tile_shape,
                self.kernel_shape,
                self.kernel_padded,
                self.slim_index_native,
                self.inverse_noise[tile],
                data_to_pix_unique,
                data_weights,
                pix_lengths,
                source_to_local,
                total,
                blurred_mapping_matrix,
            )

            curvature_tile_linear_functions_from(
                self.slim_index[tile],
                self.inverse_noise[tile],
                operated_mapping_matrix,
                total,
                blurred_mapping_matrix,
            )

            # The transposes make both arrays Fortran ordered, so neither is copied. The lower
            # triangle of the Fortran-ordered result is the upper one of its transpose.
            rows = total + functions
            tile_curvature = dsyrk(
                1.0,
                blurred_mapping_matrix[:rows].T,
                c=tile_curvature_buffer[: rows**2].reshape((rows, rows), order="F"),
                trans=1,
                lower=1,
                overwrite_c=1,
            ).T

            curvature_tile_added_from(
                curvature_matrix, off_diag, tile_curvature, local_to_source, total
            )

            source_to_local[local_to_source[:total]] = -1

        symmetric_from_upper_triangle(curvature_matrix)

        return curvature_matrix, (
            None if operated_mapping_matrix_list is None else off_diag
        )


@numba_util.jit()
def curvature_matrix_via_sparse_operator_reference_from(
    psf_precision_operator: np.ndarray,
    psf_precision_indexes: np.ndarray,
    psf_precision_lengths: np.ndarray,
    data_to_pix_unique: np.ndarray,
    data_weights: np.ndarray,
    pix_lengths: np.ndarray,
    pix_pixels: int,
) -> np.ndarray:
    """
    The straightforward quadruple loop that `curvature_matrix_via_sparse_operator_from`
    is an optimisation of, retained verbatim as the reference the optimised kernel is
    tested against.

    It is not called by the inversion. It exists so that the restructurings applied to
    the production kernel -- the hoisted row views of PyAutoArray#507 step 1, and the
    two-stage source-space accumulator of step 2 -- have a fixed, unrestructured
    definition to be asserted against, rather than only the dense `M.T W M` oracle
    (which is a far smaller problem than the kernel is ever run on, since it
    materializes the [image_pixels, image_pixels] precision operator).

    Parameters and return value are exactly those of
    `curvature_matrix_via_sparse_operator_from`.
    """

    data_pixels = psf_precision_lengths.shape[0]

    curvature_matrix = np.zeros((pix_pixels, pix_pixels))

    curvature_index = 0

    for data_0 in range(data_pixels):
        for data_1_index in range(psf_precision_lengths[data_0]):
            data_1 = psf_precision_indexes[curvature_index]
            psf_precision_value = psf_precision_operator[curvature_index]

            for pix_0_index in range(pix_lengths[data_0]):
                data_0_weight = data_weights[data_0, pix_0_index]
                pix_0 = data_to_pix_unique[data_0, pix_0_index]

                for pix_1_index in range(pix_lengths[data_1]):
                    data_1_weight = data_weights[data_1, pix_1_index]
                    pix_1 = data_to_pix_unique[data_1, pix_1_index]

                    curvature_matrix[pix_0, pix_1] += (
                        data_0_weight * data_1_weight * psf_precision_value
                    )

            curvature_index += 1

    for i in range(pix_pixels):
        for j in range(i, pix_pixels):
            curvature_matrix[i, j] += curvature_matrix[j, i]

    for i in range(pix_pixels):
        for j in range(i, pix_pixels):
            curvature_matrix[j, i] = curvature_matrix[i, j]

    return curvature_matrix


@numba_util.jit()
def curvature_matrix_off_diags_via_sparse_operator_from(
    psf_precision_operator: np.ndarray,
    psf_precision_indexes: np.ndarray,
    psf_precision_lengths: np.ndarray,
    data_to_pix_unique_0: np.ndarray,
    data_weights_0: np.ndarray,
    pix_lengths_0: np.ndarray,
    pix_pixels_0: int,
    data_to_pix_unique_1: np.ndarray,
    data_weights_1: np.ndarray,
    pix_lengths_1: np.ndarray,
    pix_pixels_1: int,
) -> np.ndarray:
    """
    Returns the off diagonal terms in the curvature matrix `F` (see Warren & Dye 2003) by computing them
    using `psf_precision_operator` (see `psf_precision_operator_from`) for an imaging inversion.

    When there is more than one mapper in the inversion, its `mapping_matrix` is extended to have dimensions
    [data_pixels, sum(source_pixels_in_each_mapper)]. The curvature matrix therefore will have dimensions
    [sum(source_pixels_in_each_mapper), sum(source_pixels_in_each_mapper)].

    To compute the curvature matrix via the psf precision operator following matrix multiplication is normally performed:

    curvature_matrix = mapping_matrix.T * psf_precision_operator * mapping matrix

    When the `mapping_matrix` consists of multiple mappers from different planes, this means that shared data mappings
    between source-pixels in different mappers must be accounted for when computing the `curvature_matrix`. These
    appear as off-diagonal terms in the overall curvature matrix.

    This function evaluates these off-diagonal terms, by using the w-tilde curvature preloads and the unique
    data-to-pixelization mappings of each mapper. It behaves analogous to the
    function `curvature_matrix_via_sparse_operator_from`.

    Parameters
    ----------
    psf_precision_operator
        A matrix that precomputes the values for fast computation of the curvature matrix in a memory efficient way.
    psf_precision_indexes
        The image-pixel indexes of the values stored in the w tilde preload matrix, which are used to compute
        the weights of the data values when computing the curvature matrix.
    psf_precision_lengths
        The number of image pixels in every row of `psf_precision_operator`, which is iterated over when computing the
        curvature matrix.
    data_to_pix_unique
        An array that maps every data pixel index (e.g. the masked image pixel indexes in 1D) to its unique set of
        pixelization pixel indexes (see `data_slim_to_pixelization_unique_from`).
    data_weights
        For every unique mapping between a set of data sub-pixels and a pixelization pixel, the weight of these mapping
        based on the number of sub-pixels that map to pixelization pixel.
    pix_lengths
        A 1D array describing how many unique pixels each data pixel maps too, which is used to iterate over
        `data_to_pix_unique` and `data_weights`.
    pix_pixels
        The total number of pixels in the pixelization that reconstructs the data.

    Returns
    -------
    ndarray
        The curvature matrix `F` (see Warren & Dye 2003).
    """

    data_pixels = psf_precision_lengths.shape[0]

    curvature_matrix = np.zeros((pix_pixels_0, pix_pixels_1))

    curvature_index = 0

    for data_0 in range(data_pixels):
        for data_1_index in range(psf_precision_lengths[data_0]):
            data_1 = psf_precision_indexes[curvature_index]
            psf_precision_value = psf_precision_operator[curvature_index]

            for pix_0_index in range(pix_lengths_0[data_0]):
                data_0_weight = data_weights_0[data_0, pix_0_index]
                pix_0 = data_to_pix_unique_0[data_0, pix_0_index]

                for pix_1_index in range(pix_lengths_1[data_1]):
                    data_1_weight = data_weights_1[data_1, pix_1_index]
                    pix_1 = data_to_pix_unique_1[data_1, pix_1_index]

                    curvature_matrix[pix_0, pix_1] += (
                        data_0_weight * data_1_weight * psf_precision_value
                    )

            curvature_index += 1

    return curvature_matrix


@numba_util.jit()
def curvature_matrix_off_diags_via_mapper_and_blurred_curvature_weights_from(
    data_to_pix_unique: np.ndarray,
    data_weights: np.ndarray,
    pix_lengths: np.ndarray,
    pix_pixels: int,
    blurred_curvature_weights: np.ndarray,  # shape (n_unmasked, n_funcs)
) -> np.ndarray:
    """
    Returns the off-diagonal terms in the curvature matrix `F` (see Warren & Dye 2003)
    between a mapper object and a linear func object, from curvature weights that have
    already been correlated with the PSF.

    This is the scatter half of
    `curvature_matrix_off_diags_via_mapper_and_linear_func_curvature_vector_from`: that
    function expands the curvature weights onto the native grid, performs a dense
    sliding-window correlation with the PSF and then runs this loop. Splitting the two lets
    the correlation be done once per linear func by the batched FFT convolver (which is over
    an order of magnitude faster at HST resolution) while this loop, which is genuinely
    sparse and irregular, stays in numba and runs once per (mapper, linear func) pair.

    For each unique mapping between a data pixel and a pixelization pixel, the PSF-correlated
    curvature weights at that data pixel are multiplied by the mapping weight and accumulated
    into the off-diagonal block of the curvature matrix. This accounts for sub-pixel mappings
    between data pixels and pixelization pixels.

    Parameters
    ----------
    data_to_pix_unique
        An array that maps every data pixel index (e.g. the masked image pixel indexes in 1D)
        to its unique set of pixelization pixel indexes (see `data_slim_to_pixelization_unique_from`).
    data_weights
        For every unique mapping between a set of data sub-pixels and a pixelization pixel,
        the weight of this mapping based on the number of sub-pixels that map to the pixelization pixel.
    pix_lengths
        A 1D array describing how many unique pixels each data pixel maps to. Used to iterate over
        `data_to_pix_unique` and `data_weights`.
    pix_pixels
        The total number of pixels in the pixelization that reconstructs the data.
    blurred_curvature_weights
        The operated values of the linear function divided by the noise-map squared and
        correlated with the PSF, with shape [n_unmasked_data_pixels, n_linear_func_pixels].

    Returns
    -------
    ndarray
        The off-diagonal block of the curvature matrix `F` (see Warren & Dye 2003),
        with shape [pix_pixels, n_linear_func_pixels].
    """
    data_pixels = data_weights.shape[0]
    n_funcs = blurred_curvature_weights.shape[1]

    off_diag = np.zeros((pix_pixels, n_funcs))

    for data_0 in range(data_pixels):
        for pix_0_index in range(pix_lengths[data_0]):
            data_0_weight = data_weights[data_0, pix_0_index]
            pix_0 = data_to_pix_unique[data_0, pix_0_index]
            for f in range(n_funcs):
                off_diag[pix_0, f] += (
                    data_0_weight * blurred_curvature_weights[data_0, f]
                )

    return off_diag


@numba_util.jit()
def curvature_matrix_off_diags_via_mapper_and_linear_func_curvature_vector_from(
    data_to_pix_unique: np.ndarray,
    data_weights: np.ndarray,
    pix_lengths: np.ndarray,
    pix_pixels: int,
    curvature_weights: np.ndarray,  # shape (n_unmasked, n_funcs)
    mask: np.ndarray,  # shape (ny, nx), bool
    psf_kernel: np.ndarray,  # shape (ky, kx)
) -> np.ndarray:
    """
    Returns the off-diagonal terms in the curvature matrix `F` (see Warren & Dye 2003)
    between a mapper object and a linear func object, using the unique mappings between
    data pixels and pixelization pixels.

    This version applies the PSF directly as a 2D convolution kernel. The curvature
    weights of the linear function object (values of the linear function divided by the
    noise-map squared) are expanded into the native 2D image grid, convolved with the PSF
    kernel, and then remapped back to the 1D slim representation.

    The inversion itself no longer calls this function: the correlation is performed by the
    batched FFT convolver (`Convolver.reversed_kernel`) and only the scatter/accumulate loop
    below runs in numba, via
    `curvature_matrix_off_diags_via_mapper_and_blurred_curvature_weights_from`. This dense
    sliding-window implementation is retained as the reference the FFT path is asserted
    against in the unit tests.

    For each unique mapping between a data pixel and a pixelization pixel, the convolved
    curvature weights at that data pixel are multiplied by the mapping weights and
    accumulated into the off-diagonal block of the curvature matrix. This accounts for
    sub-pixel mappings between data pixels and pixelization pixels.

    Parameters
    ----------
    data_to_pix_unique
        An array that maps every data pixel index (e.g. the masked image pixel indexes in 1D)
        to its unique set of pixelization pixel indexes (see `data_slim_to_pixelization_unique_from`).
    data_weights
        For every unique mapping between a set of data sub-pixels and a pixelization pixel,
        the weight of this mapping based on the number of sub-pixels that map to the pixelization pixel.
    pix_lengths
        A 1D array describing how many unique pixels each data pixel maps to. Used to iterate over
        `data_to_pix_unique` and `data_weights`.
    pix_pixels
        The total number of pixels in the pixelization that reconstructs the data.
    curvature_weights
        The operated values of the linear function divided by the noise-map squared, with shape
        [n_unmasked_data_pixels, n_linear_func_pixels].
    mask
        A 2D boolean mask of shape (ny, nx) indicating which pixels are in the data region.
    psf_kernel
        The PSF kernel in its native 2D form, centered (odd dimensions recommended).

    Returns
    -------
    ndarray
        The off-diagonal block of the curvature matrix `F` (see Warren & Dye 2003),
        with shape [pix_pixels, n_linear_func_pixels].
    """
    data_pixels = data_weights.shape[0]
    n_funcs = curvature_weights.shape[1]
    ny, nx = mask.shape

    # Expand curvature weights into native grid
    curvature_native = np.zeros((ny, nx, n_funcs))
    unmasked_coords = np.argwhere(~mask)
    for i, (y, x) in enumerate(unmasked_coords):
        for f in range(n_funcs):
            curvature_native[y, x, f] = curvature_weights[i, f]

    # Convolve in native space
    blurred_native = convolve_with_kernel_native(curvature_native, psf_kernel)

    # Map back to slim representation
    blurred_slim = np.zeros((data_pixels, n_funcs))
    for i, (y, x) in enumerate(unmasked_coords):
        for f in range(n_funcs):
            blurred_slim[i, f] = blurred_native[y, x, f]

    # Accumulate into off_diag
    off_diag = np.zeros((pix_pixels, n_funcs))
    for data_0 in range(data_pixels):
        for pix_0_index in range(pix_lengths[data_0]):
            data_0_weight = data_weights[data_0, pix_0_index]
            pix_0 = data_to_pix_unique[data_0, pix_0_index]
            for f in range(n_funcs):
                off_diag[pix_0, f] += data_0_weight * blurred_slim[data_0, f]

    return off_diag


@numba_util.jit()
def convolve_with_kernel_native(curvature_native, psf_kernel):
    """
    Convolve each function slice of curvature_native with psf_kernel using direct sliding window.

    Parameters
    ----------
    curvature_native : ndarray (ny, nx, n_funcs)
        Curvature weights expanded to the native grid, 0 in masked regions.
    psf_kernel : ndarray (ky, kx)
        The PSF kernel.

    Returns
    -------
    blurred_native : ndarray (ny, nx, n_funcs)
        The curvature weights convolved with the PSF.
    """
    ny, nx, n_funcs = curvature_native.shape
    ky, kx = psf_kernel.shape
    cy, cx = ky // 2, kx // 2  # kernel center

    blurred_native = np.zeros_like(curvature_native)

    for f in range(n_funcs):  # parallelize over functions
        for y in range(ny):
            for x in range(nx):
                acc = 0.0
                for dy in range(ky):
                    for dx in range(kx):
                        yy = y + dy - cy
                        xx = x + dx - cx
                        if 0 <= yy < ny and 0 <= xx < nx:
                            acc += psf_kernel[dy, dx] * curvature_native[yy, xx, f]
                blurred_native[y, x, f] = acc
    return blurred_native


@numba_util.jit()
def mapped_reconstructed_data_via_image_to_pix_unique_from(
    data_to_pix_unique: np.ndarray,
    data_weights: np.ndarray,
    pix_lengths: np.ndarray,
    reconstruction: np.ndarray,
) -> np.ndarray:
    """
    Returns the reconstructed data vector from the blurred mapping matrix `f` and solution vector *S*.

    Parameters
    ----------
    mapping_matrix
        The matrix representing the blurred mappings between sub-grid pixels and pixelization pixels.

    """

    data_pixels = data_to_pix_unique.shape[0]

    mapped_reconstructed_operated_data = np.zeros(data_pixels)

    for data_0 in range(data_pixels):
        for pix_0 in range(pix_lengths[data_0]):
            pix_for_data = data_to_pix_unique[data_0, pix_0]

            mapped_reconstructed_operated_data[data_0] += (
                data_weights[data_0, pix_0] * reconstruction[pix_for_data]
            )

    return mapped_reconstructed_operated_data


INDEX_INT32_MAX = np.iinfo(np.int32).max


def index_array_int32_from(array: np.ndarray, name: str) -> np.ndarray:
    """
    Returns an index array of the sparse operator as a contiguous int32 array, after checking every value fits.

    The index arrays of `SparseLinAlgImagingNumba` (`indexes`, `lengths`) hold slim image-pixel indexes and per-pixel
    pair counts, which are far below 2**31 for any dataset that fits in memory. Storing them as int32 rather than
    int64 halves the `indexes` array, which is as large as the precision operator itself (~89 MB each at HST
    resolution with a 3.5" mask), reducing per-process memory and the size of a pickled dataset. The numba kernels
    that consume these arrays only index with them, so results are unchanged.

    Parameters
    ----------
    array
        The index array, of any integer or integer-valued float dtype.
    name
        The attribute name, used in the error message.

    Raises
    ------
    InversionException
        If a value is negative or exceeds the int32 maximum, so the array cannot be stored as int32 losslessly.
    """
    array = np.asarray(array)

    if array.size > 0 and (array.min() < 0 or array.max() > INDEX_INT32_MAX):
        from autoarray import exc

        raise exc.InversionException(
            f"The sparse operator index array `{name}` has values in the range "
            f"[{array.min()}, {array.max()}], which do not fit in int32 (maximum "
            f"{INDEX_INT32_MAX}). This dataset is too large for the int32 index "
            f"storage of `SparseLinAlgImagingNumba`."
        )

    return np.ascontiguousarray(array, dtype=np.int32)


class SparseLinAlgImagingNumba:
    def __init__(
        self,
        psf_precision_operator_sparse: np.ndarray,
        indexes: np.ndim,
        lengths: np.ndarray,
        noise_map: np.ndarray,
        psf: np.ndarray,
        mask: np.ndarray,
    ):
        """
        Packages together all derived data quantities necessary to fit `Imaging` data using an ` Inversion` via the
        sparse linear algebra formalism.

        The sparse linear algebra formalism performs linear algebra formalism in a way that speeds up the construction of the
        simultaneous linear equations by bypassing the construction of a `mapping_matrix` and precomputing the
        blurring operations performed using the imaging's PSF.

        Parameters
        ----------
        psf_precision_operator
            A matrix which uses the imaging's noise-map and PSF to preload as much of the computation of the
            curvature matrix as possible.
        indexes
            The image-pixel indexes of the curvature preload matrix, which are used to compute the curvature matrix
            efficiently when performing an inversion. Stored as int32 (see `index_array_int32_from`).
        lengths
            The lengths of how many indexes each curvature preload contains, again used to compute the curvature
            matrix efficienctly. Stored as int32 (see `index_array_int32_from`).
        """

        self.psf_precision_operator_sparse = psf_precision_operator_sparse
        self.indexes = index_array_int32_from(indexes, name="indexes")
        self.lengths = index_array_int32_from(lengths, name="lengths")
        self.noise_map = noise_map
        self.psf = psf
        self.mask = mask

    @cached_property
    def curvature_tiles(self) -> CurvatureTiles:
        """The dataset's tiles, built on first use (a few milliseconds)."""
        return CurvatureTiles(
            noise_map_native=np.array(self.noise_map.native.array),
            kernel_native=np.array(self.psf.kernel.native.array),
            native_index_for_slim_index=np.array(
                self.mask.derive_indexes.native_for_slim
            ),
        )

    def curvature_matrix_mapper_diag_from(
        self,
        data_to_pix_unique: np.ndarray,
        data_weights: np.ndarray,
        pix_lengths: np.ndarray,
        pix_pixels: int,
        operated_mapping_matrix_list: Optional[List[np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        The mapper x mapper block of the curvature matrix `F`, by whichever of `CurvatureTiles` and
        `curvature_matrix_via_sparse_operator_from` needs less work. They agree to about 1e-15.

        The tiles also give the mapper's block with the linear functions of `operated_mapping_matrix_list`
        at little extra cost. It is the second value returned, or None if the tiles were not used and
        the caller has to compute it.

        The parameters are those of `CurvatureTiles.curvature_matrix_from`.
        """
        if self.curvature_tiles.is_faster(
            data_to_pix_unique=data_to_pix_unique,
            pix_lengths=pix_lengths,
            pix_pixels=pix_pixels,
            psf_precision_pairs=len(self.indexes),
        ):
            return self.curvature_tiles.curvature_matrix_from(
                data_to_pix_unique=data_to_pix_unique,
                data_weights=data_weights,
                pix_lengths=pix_lengths,
                pix_pixels=pix_pixels,
                operated_mapping_matrix_list=operated_mapping_matrix_list,
            )

        return (
            curvature_matrix_via_sparse_operator_from(
                psf_precision_operator=self.psf_precision_operator_sparse,
                psf_precision_indexes=self.indexes,
                psf_precision_lengths=self.lengths,
                data_to_pix_unique=data_to_pix_unique,
                data_weights=data_weights,
                pix_lengths=pix_lengths,
                pix_pixels=pix_pixels,
            ),
            None,
        )

    @property
    def psf_precision_operator(self):
        """
        The matrix `psf_precision_operator` is a matrix of dimensions [image_pixels, image_pixels] that encodes the PSF
        convolution of every pair of image pixels given the noise map. This can be used to efficiently compute the
        curvature matrix via the mappings between image and source pixels, in a way that omits having to perform the
        PSF convolution on every individual source pixel. This provides a significant speed up for inversions of imaging
        datasets.

        The limitation of this matrix is that the dimensions of [image_pixels, image_pixels] can exceed many 10s of GB's,
        making it impossible to store in memory and its use in linear algebra calculations extremely. The method
        `psf_precision_operator_sparse_from` describes a compressed representation that overcomes this hurdles. It is
        advised `psf_precision_operator` and this method are only used for testing.

        Parameters
        ----------
        noise_map_native
            The two dimensional masked noise-map of values which psf_precision_operator is computed from.
        kernel_native
            The two dimensional PSF kernel that psf_precision_operator encodes the convolution of.
        native_index_for_slim_index
            An array of shape [total_x_pixels*sub_size] that maps pixels from the slimmed array to the native array.

        Returns
        -------
        ndarray
            A matrix that encodes the PSF convolution values between the noise map that enables efficient calculation of
            the curvature matrix.
        """

        return psf_precision_operator_from(
            noise_map_native=self.noise_map.native.array,
            kernel_native=self.psf.kernel.native.array,
            native_index_for_slim_index=np.array(
                self.mask.derive_indexes.native_for_slim
            ).astype("int"),
        )
