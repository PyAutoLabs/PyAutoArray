import numpy as np


def uv_wavelengths_sky_frame_from(uv_wavelengths: np.ndarray, xp=np) -> np.ndarray:
    """
    Convert `uv_wavelengths` from the MeasurementSet convention to the frame of PyAutoArray's
    image grid, by negating `v`: returns `(u, -v)`.

    `uv_wavelengths` are stored, loaded and written exactly as a radio MeasurementSet holds them
    (CASA `UVW`), for which a point of unit flux at sky offset `(dRA, dDec)` (east and north
    positive) has visibilities

        V(u, v) = exp(+2 pi i (u dRA + v dDec)).

    PyAutoArray draws images north-up and east-left, so the image grid's `x` (columns, drawn to the
    right) is `-dRA` and its `y` (rows, drawn up) is `+dDec`, and its transforms are written as

        V = sum I exp(-2 pi i (u' x + v' y)).

    Matching the two needs `u' = u`, `v' = -v`. Every kernel that turns baselines into a phase
    (DFT and its adjoint, the chunked DFT, the NUFFT, the w-tilde precision operator and the
    sparse operator's phase-centre shift and fine grids) passes its baselines through this
    function exactly once, so all paths agree and images come out north-up, east-left. The
    uv-coverage plot shows the stored `(u, v)` unchanged.

    The convention was settled by Hannah (HRSAstro) against CASA `tclean` on ALMA data in
    pyuvimage (`uvdata.V_SIGN = -1`), reported in PyAutoLabs Discussion #47 (PyAutoArray #735).

    Parameters
    ----------
    uv_wavelengths
        `[K, 2]` `(u, v)` baselines in wavelengths, MeasurementSet convention.
    xp
        The array module (`numpy` or `jax.numpy`).

    Returns
    -------
    `[K, 2]` `(u, -v)` baselines in the image grid's frame; the input is not modified.
    """
    return xp.stack([uv_wavelengths[:, 0], -uv_wavelengths[:, 1]], axis=1)


def visibilities_from(
    image_1d: np.ndarray, grid_radians: np.ndarray, uv_wavelengths: np.ndarray, xp=np
) -> np.ndarray:
    """
    Compute complex visibilities from an input sky image using the Fourier transform,
    simulating the response of an astronomical radio interferometer.

    This function converts an image defined on a sky coordinate grid into its
    visibility-space representation, given a set of (u,v) spatial frequency
    coordinates (in wavelengths), as sampled by a radio interferometer.

    Parameters
    ----------
    image_1d
        The 1D flattened sky brightness values corresponding to each pixel in the grid.
    grid_radians
        The angular (y, x) positions of each image pixel in radians, matching image_1d.
    uv_wavelengths
        The (u, v) spatial frequencies in units of wavelengths, for each baseline
        of the interferometer, in the MeasurementSet convention (`v` is negated
        internally by `uv_wavelengths_sky_frame_from`).

    Returns
    -------
    visibilities
        The complex visibilities (Fourier components) corresponding to each
        (u, v) coordinate, representing the interferometer’s measurement.
    """

    uv_wavelengths = uv_wavelengths_sky_frame_from(uv_wavelengths, xp=xp)

    # Compute the dot product for each pixel-uv pair
    phase = (
        -2.0
        * xp.pi
        * (
            xp.outer(grid_radians[:, 1], uv_wavelengths[:, 0])
            + xp.outer(grid_radians[:, 0], uv_wavelengths[:, 1])
        )
    )  # shape (n_pixels, n_vis)

    # Multiply image values with phase terms
    vis_real = image_1d[:, None] * xp.cos(phase)
    vis_imag = image_1d[:, None] * xp.sin(phase)

    # Sum over all pixels for each visibility
    visibilities = xp.sum(vis_real + 1j * vis_imag, axis=0)

    return visibilities


def image_direct_from(
    visibilities: np.ndarray,
    grid_radians: np.ndarray,
    uv_wavelengths: np.ndarray,
    xp=np,
) -> np.ndarray:
    """
    Reconstruct a real-valued sky image from complex interferometric visibilities
    using an inverse Fourier transform approximation.

    This function simulates the synthesis imaging equation of a radio interferometer
    by summing sinusoidal components across all (u, v) spatial frequencies.

    Parameters
    ----------
    visibilities
        The real and imaginary parts of the complex visibilities for each (u, v) point.

    grid_radians
        The angular (y, x) coordinates of each pixel in radians.

    uv_wavelengths
        The (u, v) spatial frequencies in units of wavelengths for each baseline, in the
        MeasurementSet convention (`v` is negated internally by `uv_wavelengths_sky_frame_from`).
    xp
        The array module (`numpy` or `jax.numpy`) the transform is computed with.

    Returns
    -------
    image_1d
        The reconstructed real-valued image in sky coordinates.
    """
    uv_wavelengths = uv_wavelengths_sky_frame_from(uv_wavelengths, xp=xp)

    # Compute the phase term for each (pixel, visibility) pair
    phase = (
        2.0
        * xp.pi
        * (
            xp.outer(grid_radians[:, 1], uv_wavelengths[:, 0])
            + xp.outer(grid_radians[:, 0], uv_wavelengths[:, 1])
        )
    )

    real_part = xp.dot(xp.cos(phase), visibilities[:, 0])
    imag_part = xp.dot(xp.sin(phase), visibilities[:, 1])

    image_1d = real_part - imag_part

    return image_1d


def transformed_mapping_matrix_from(
    mapping_matrix,
    grid_radians,
    uv_wavelengths,
    xp=np,
    chunk_size: int = 256,
):
    """
    Computes the Fourier-transformed mapping matrix in chunks to avoid
    materialising large (n_image_pixels x n_visibilities) arrays.

    Parameters
    ----------
    mapping_matrix : (n_image_pixels, n_source_pixels)
    grid_radians : (n_image_pixels, 2)
    uv_wavelengths : (n_visibilities, 2)
        MeasurementSet convention; `v` is negated internally by `uv_wavelengths_sky_frame_from`.
    xp : np or jax.numpy
    chunk_size : int
        Number of visibilities per chunk.

    Returns
    -------
    transformed_matrix : (n_visibilities, n_source_pixels), complex
    """
    uv_wavelengths = uv_wavelengths_sky_frame_from(uv_wavelengths, xp=xp)

    n_vis = uv_wavelengths.shape[0]
    n_src = mapping_matrix.shape[1]

    # Preallocate output (this is small enough to be safe)
    transformed = xp.zeros((n_vis, n_src), dtype=xp.complex128)

    y = grid_radians[:, 1]  # (n_image_pixels,)
    x = grid_radians[:, 0]

    for i0 in range(0, n_vis, chunk_size):
        i1 = min(i0 + chunk_size, n_vis)

        uv_chunk = uv_wavelengths[i0:i1]  # (chunk, 2)

        # phase: (n_image_pixels, chunk)
        phase = (
            -2.0 * xp.pi * (xp.outer(y, uv_chunk[:, 0]) + xp.outer(x, uv_chunk[:, 1]))
        )

        # Compute Fourier response for this chunk
        fourier = xp.cos(phase) + 1j * xp.sin(phase)  # (n_img, chunk)

        # Accumulate: (chunk, n_src)
        vis_chunk = fourier.T @ mapping_matrix

        # Write back
        if xp.__name__.startswith("jax"):
            transformed = transformed.at[i0:i1, :].set(vis_chunk)
        else:
            transformed[i0:i1, :] = vis_chunk

    return transformed
