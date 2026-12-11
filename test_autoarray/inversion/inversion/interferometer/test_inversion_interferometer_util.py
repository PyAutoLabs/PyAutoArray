import dataclasses
import logging
import os

import autoarray as aa
import numpy as np
import pytest


def test__data_vector_via_transformed_mapping_matrix_from():
    mapping_matrix = np.array(
        [
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )

    data_real = np.array([4.0, 1.0, 1.0, 16.0, 1.0, 1.0])
    noise_map_real = np.array([2.0, 1.0, 1.0, 4.0, 1.0, 1.0])

    data_vector_real_via_blurred = (
        aa.util.inversion_imaging.data_vector_via_blurred_mapping_matrix_from(
            blurred_mapping_matrix=mapping_matrix,
            image=data_real,
            noise_map=noise_map_real,
        )
    )

    data_imag = np.array([4.0, 1.0, 1.0, 16.0, 1.0, 1.0])
    noise_map_imag = np.array([2.0, 1.0, 1.0, 4.0, 1.0, 1.0])

    data_vector_imag_via_blurred = (
        aa.util.inversion_imaging.data_vector_via_blurred_mapping_matrix_from(
            blurred_mapping_matrix=mapping_matrix,
            image=data_imag,
            noise_map=noise_map_imag,
        )
    )

    data_vector_complex_via_blurred = (
        data_vector_real_via_blurred + data_vector_imag_via_blurred
    )

    transformed_mapping_matrix = np.array(
        [
            [1.0 + 1.0j, 1.0 + 1.0j, 0.0 + 0.0j],
            [1.0 + 1.0j, 0.0 + 0.0j, 0.0 + 0.0j],
            [0.0 + 0.0j, 1.0 + 1.0j, 0.0 + 0.0j],
            [0.0 + 0.0j, 1.0 + 1.0j, 1.0 + 1.0j],
            [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
            [0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
        ]
    )

    data = np.array(
        [4.0 + 4.0j, 1.0 + 1.0j, 1.0 + 1.0j, 16.0 + 16.0j, 1.0 + 1.0j, 1.0 + 1.0j]
    )
    noise_map = np.array(
        [2.0 + 2.0j, 1.0 + 1.0j, 1.0 + 1.0j, 4.0 + 4.0j, 1.0 + 1.0j, 1.0 + 1.0j]
    )

    data_vector_via_transformed = aa.util.inversion_interferometer.data_vector_via_transformed_mapping_matrix_from(
        transformed_mapping_matrix=transformed_mapping_matrix,
        visibilities=data,
        noise_map=noise_map,
    )

    assert (data_vector_complex_via_blurred == data_vector_via_transformed).all()


def _dataset_from(mask, n_visibilities, seed, uv_scale=1.0, vary_noise=False):
    """
    Returns a small `TransformerDFT` interferometer dataset on the input mask, with `n_visibilities`
    seeded random visibilities, alongside the random generator used to build it.

    `uv_scale` multiplies the `(u, v)` baselines. At the default `1.0` the seeded normal baselines
    are of order a wavelength, so `2 pi u delta_rad` is ~1e-4 and every phase in the precision
    operator is near zero — fine for a shape or plumbing test, useless as a numerical pin. A scale
    near `0.5 / delta_rad` (~1e5 for arcsecond pixels) puts the phases in `[-pi, pi]`, which is
    where the operator's entries actually vary and where a wrong sign convention is visible.

    `vary_noise` gives each visibility its own sigma, so the weights `w = 1 / sigma^2` are not all
    equal and a builder that dropped them would be caught.
    """
    rng = np.random.default_rng(seed=seed)

    if vary_noise:
        sigma = rng.uniform(0.5, 1.5, size=n_visibilities).astype(np.float64)
        noise_map = np.stack([sigma, sigma], axis=1)
    else:
        noise_map = np.ones((n_visibilities, 2), dtype=np.float64)

    dataset = aa.Interferometer(
        data=aa.Visibilities(
            visibilities=rng.normal(size=(n_visibilities, 2)).astype(np.float64)
        ),
        noise_map=aa.VisibilitiesNoiseMap(visibilities=noise_map),
        uv_wavelengths=(
            uv_scale * rng.uniform(-1.0, 1.0, size=(n_visibilities, 2))
            if uv_scale != 1.0
            else rng.normal(size=(n_visibilities, 2))
        ).astype(np.float64),
        real_space_mask=mask,
        transformer_class=aa.TransformerDFT,
    )

    return dataset, rng


def _mask_7x7():
    return aa.Mask2D(
        mask=[
            [True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True],
            [True, True, True, False, True, True, True],
            [True, True, False, False, False, True, True],
            [True, True, True, False, True, True, True],
            [True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True],
        ],
        pixel_scales=2.0,
    )


def _sparse_operator_and_mask():
    """
    Returns a real `InterferometerSparseOperator` (and the mask it is defined on) built from a
    small 7x7 `TransformerDFT` interferometer dataset.
    """
    mask = _mask_7x7()

    dataset, rng = _dataset_from(mask=mask, n_visibilities=5, seed=3)

    return dataset.apply_sparse_operator(use_jax=False).sparse_operator, mask, rng


def _operator_dense(operator):
    """
    Returns the dense [M, M] matrix of the `W~` operator, computed by applying it to the identity
    on the extent grid one one-hot column at a time.
    """
    return np.array(operator.apply_operator(np.eye(operator.M)))


def _dense_from_triplets(rows, cols, vals, M, S):
    matrix = np.zeros((M, S))

    for row, col, val in zip(rows, cols, vals):
        matrix[row, col] += val

    return matrix


def test__interferometer_sparse_operator__curvature_matrix_off_diag_from():
    pytest.importorskip("jax")

    operator, mask, rng = _sparse_operator_and_mask()

    M = operator.M

    rows_0 = np.array([0, 1, 4, 4])
    cols_0 = np.array([0, 1, 0, 1])
    vals_0 = np.array([1.0, 2.0, 0.5, 0.25])

    rows_1 = np.array([1, 3, 4, 7])
    cols_1 = np.array([0, 1, 2, 2])
    vals_1 = np.array([0.75, 1.5, 3.0, 0.125])

    off_diag = np.array(
        operator.curvature_matrix_off_diag_from(
            rows0=rows_0,
            cols0=cols_0,
            vals0=vals_0,
            rows1=rows_1,
            cols1=cols_1,
            vals1=vals_1,
            S0=2,
            S1=3,
        )
    )

    matrix_0 = _dense_from_triplets(rows_0, cols_0, vals_0, M=M, S=2)
    matrix_1 = _dense_from_triplets(rows_1, cols_1, vals_1, M=M, S=3)

    off_diag_dense = matrix_0.T @ _operator_dense(operator) @ matrix_1

    assert off_diag.shape == (2, 3)
    assert off_diag == pytest.approx(off_diag_dense, 1.0e-8)


def test__interferometer_sparse_operator__curvature_matrix_off_diag_func_list_from():
    pytest.importorskip("jax")

    operator, mask, rng = _sparse_operator_and_mask()

    M = operator.M
    extent_index_for_masked_pixel = np.array(mask.extent_index_for_masked_pixel)

    rows = np.array([0, 1, 4, 4, 7])
    cols = np.array([0, 1, 0, 1, 1])
    vals = np.array([1.0, 2.0, 0.5, 0.25, 3.0])

    curvature_weights = rng.normal(size=(mask.pixels_in_mask, 3))

    off_diag = np.array(
        operator.curvature_matrix_off_diag_func_list_from(
            curvature_weights=curvature_weights,
            extent_index_for_masked_pixel=extent_index_for_masked_pixel,
            rows=rows,
            cols=cols,
            vals=vals,
            S=2,
        )
    )

    mapping_matrix = _dense_from_triplets(rows, cols, vals, M=M, S=2)

    # The linear function columns are scattered from the slim masked grid onto the extent grid,
    # with no noise weighting applied (the inverse variance lives inside `W~`).
    func_matrix = np.zeros((M, 3))
    func_matrix[extent_index_for_masked_pixel, :] = curvature_weights

    off_diag_dense = mapping_matrix.T @ _operator_dense(operator) @ func_matrix

    assert off_diag.shape == (2, 3)
    assert off_diag == pytest.approx(off_diag_dense, 1.0e-8)


def test__interferometer_sparse_operator__curvature_matrix_func_list_from():
    pytest.importorskip("jax")

    operator, mask, rng = _sparse_operator_and_mask()

    M = operator.M
    extent_index_for_masked_pixel = np.array(mask.extent_index_for_masked_pixel)

    curvature_weights_0 = rng.normal(size=(mask.pixels_in_mask, 2))
    curvature_weights_1 = rng.normal(size=(mask.pixels_in_mask, 3))

    curvature_matrix = np.array(
        operator.curvature_matrix_func_list_from(
            curvature_weights_0=curvature_weights_0,
            curvature_weights_1=curvature_weights_1,
            extent_index_for_masked_pixel=extent_index_for_masked_pixel,
        )
    )

    func_matrix_0 = np.zeros((M, 2))
    func_matrix_0[extent_index_for_masked_pixel, :] = curvature_weights_0

    func_matrix_1 = np.zeros((M, 3))
    func_matrix_1[extent_index_for_masked_pixel, :] = curvature_weights_1

    curvature_matrix_dense = func_matrix_0.T @ _operator_dense(operator) @ func_matrix_1

    assert curvature_matrix.shape == (2, 3)
    assert curvature_matrix == pytest.approx(curvature_matrix_dense, 1.0e-8)


def test__interferometer_sparse_operator__operated_matrix_slim_from():
    pytest.importorskip("jax")

    operator, mask, rng = _sparse_operator_and_mask()

    M = operator.M
    extent_index_for_masked_pixel = np.array(mask.extent_index_for_masked_pixel)

    matrix_slim = rng.normal(size=(mask.pixels_in_mask, 2))

    operated = np.array(
        operator.operated_matrix_slim_from(
            matrix_slim=matrix_slim,
            extent_index_for_masked_pixel=extent_index_for_masked_pixel,
        )
    )

    matrix_extent = np.zeros((M, 2))
    matrix_extent[extent_index_for_masked_pixel, :] = matrix_slim

    operated_dense = (_operator_dense(operator) @ matrix_extent)[
        extent_index_for_masked_pixel, :
    ]

    assert operated.shape == (mask.pixels_in_mask, 2)
    assert operated == pytest.approx(operated_dense, 1.0e-8)


def _apply_operator_via_complex_fft2(preload, operator):
    """
    Returns `W~ @ I` computed with the complex `fft2` / `ifft2` pair, written out in NumPy so that
    it is an independent reference for the `rfft2` / `irfft2` implementation in
    `InterferometerSparseOperator.apply_operator`.
    """
    y_shape, x_shape = operator.y_shape, operator.x_shape
    M = operator.M

    Fbatch_flat = np.eye(M)
    B = Fbatch_flat.shape[1]

    F_img = Fbatch_flat.T.reshape((B, y_shape, x_shape))
    F_pad = np.pad(F_img, ((0, 0), (0, y_shape), (0, x_shape)))

    Khat = np.fft.fft2(preload)
    Ghat = np.fft.fft2(F_pad) * Khat[None, :, :]
    G_pad = np.fft.ifft2(Ghat)
    G = np.real(G_pad[:, :y_shape, :x_shape])

    return G.reshape((B, M)).T


def test__interferometer_sparse_operator__apply_operator__rfft2_matches_complex_fft2_reference():
    pytest.importorskip("jax")

    cases = [
        (_mask_7x7(), 5, 3),
        (
            aa.Mask2D.circular(shape_native=(12, 12), pixel_scales=1.0, radius=4.0),
            64,
            11,
        ),
    ]

    for mask, n_visibilities, seed in cases:
        dataset, _ = _dataset_from(mask=mask, n_visibilities=n_visibilities, seed=seed)

        preload = dataset.psf_precision_operator_from(use_jax=False)
        operator = dataset.apply_sparse_operator(
            nufft_precision_operator=preload
        ).sparse_operator

        # The preload and the batch are both real, so `rfft2` stores only the non-redundant half
        # of the spectrum: (2y, x + 1) rather than (2y, 2x).
        assert operator.Khat.shape == (2 * operator.y_shape, operator.x_shape + 1)

        operated = np.array(operator.apply_operator(np.eye(operator.M)))
        operated_via_complex_fft2 = _apply_operator_via_complex_fft2(
            preload=preload, operator=operator
        )

        # The real transform pair is exact for a real preload and a real batch, so this pin is at
        # round-off, not at an algorithmic tolerance.
        np.testing.assert_allclose(
            operated,
            operated_via_complex_fft2,
            rtol=1.0e-10,
            atol=1.0e-10 * np.abs(operated_via_complex_fft2).max(),
        )


def _preload_inputs_from(dataset):
    """
    Returns the four arguments `Interferometer.psf_precision_operator_from` passes to every NUFFT
    precision operator builder, read off a dataset.

    The pins below compare builders, so they must be handed exactly the arrays the library hands
    them; deriving any of the four differently here would let a convention drift in between the
    implementations the pins exist to hold together.
    """
    mask = dataset.transformer.grid.mask

    return {
        "noise_map_real": np.asarray(dataset.noise_map.array.real, dtype=np.float64),
        "uv_wavelengths": np.asarray(dataset.uv_wavelengths, dtype=np.float64),
        "shape_masked_pixels_2d": mask.shape_native_masked_pixels,
        "grid_radians_2d": np.asarray(
            mask.derive_grid.all_false.in_radians.native.array, dtype=np.float64
        ),
    }


def _nufft_pin_inputs_7x7():
    """
    The shared 7x7 / K=5 fixture the rest of this module's operator tests are built from.
    """
    dataset, _ = _dataset_from(mask=_mask_7x7(), n_visibilities=5, seed=3)

    return _preload_inputs_from(dataset)


def _nufft_pin_inputs_16x16():
    """
    A seeded 16x16 circular mask with K=300, varying noise sigmas and baselines scaled so the
    phases span `[-pi, pi]`.

    The 7x7 fixture alone is a weak pin: its five normal baselines give phases of order 1e-4, so
    every entry of the operator sits within 1e-8 of the peak and a wrong sign convention would be
    almost invisible. On this fixture the entries vary over the full range and the wrong-sign
    control below is off by 18% of the peak.
    """
    dataset, _ = _dataset_from(
        mask=aa.Mask2D.circular(shape_native=(16, 16), pixel_scales=1.0, radius=6.0),
        n_visibilities=300,
        seed=7,
        uv_scale=1.0e5,
        vary_noise=True,
    )

    return _preload_inputs_from(dataset)


def _assert_matches_brute_force(operator, operator_via_np):
    """
    Asserts that a NUFFT-built precision operator matches the NumPy brute-force builder.

    The tolerance is deliberately **mixed**. A type-1 NUFFT bounds its error against `sum_k |c_k|`,
    i.e. peak-scaled, not elementwise-relative: the near-zero entries of the operator sit orders
    below its peak and carry no relative accuracy guarantee at all, so a pure `rtol` pin on them
    would be measuring fp64 round-off rather than the builder. `atol = 1e-10 * P[0, 0]` puts a
    floor under exactly those entries while every entry carrying signal stays under a full
    relative test. Never `rtol` with `atol = 0`.
    """
    np.testing.assert_allclose(
        operator,
        operator_via_np,
        rtol=1.0e-10,
        atol=1.0e-10 * np.abs(operator_via_np[0, 0]),
    )


def test__nufft_precision_operator_via_nufft__matches_the_numpy_brute_force():
    pytest.importorskip("nufftax")

    for inputs in (_nufft_pin_inputs_7x7(), _nufft_pin_inputs_16x16()):
        operator_via_np = np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_via_np_from(
                **inputs
            )
        )
        operator_via_nufft = np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
                **inputs
            )
        )

        assert operator_via_nufft.shape == operator_via_np.shape
        assert operator_via_nufft.dtype == np.float64

        _assert_matches_brute_force(operator_via_nufft, operator_via_np)


def test__nufft_precision_operator_via_nufft__nyquist_row_and_column_are_zero():
    pytest.importorskip("nufftax")

    for inputs in (_nufft_pin_inputs_7x7(), _nufft_pin_inputs_16x16()):
        y_shape, x_shape = (int(s) for s in inputs["shape_masked_pixels_2d"])

        operator = np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
                **inputs
            )
        )

        # After `ifftshift`, index `y_shape` / `x_shape` carries the Nyquist mode, which the brute
        # force never evaluates (its quadrants span offsets -(N-1) ... N-1). The NUFFT does return
        # a value there, so the builder must zero it explicitly -- exactly, not approximately.
        assert (operator[y_shape, :] == 0.0).all()
        assert (operator[:, x_shape] == 0.0).all()

        # The neighbours are not zero, so the assertion above is testing the padding and not an
        # operator that came back empty.
        assert np.abs(operator[y_shape - 1, :]).max() > 0.0
        assert np.abs(operator[y_shape + 1, :]).max() > 0.0
        assert np.abs(operator[:, x_shape - 1]).max() > 0.0
        assert np.abs(operator[:, x_shape + 1]).max() > 0.0


def test__nufft_precision_operator_via_nufft__is_even_under_negated_offsets():
    pytest.importorskip("nufftax")

    for inputs in (_nufft_pin_inputs_7x7(), _nufft_pin_inputs_16x16()):
        y_shape, x_shape = (int(s) for s in inputs["shape_masked_pixels_2d"])

        operator = np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
                **inputs
            )
        )

        # `P[i, j] = sum_k w_k cos(...)` is even in the offset, so `P[i, j] == P[-i, -j]`. The
        # wraparound ordering means the negated offset is a plain negative index.
        for i in range(-(y_shape - 1), y_shape):
            for j in range(-(x_shape - 1), x_shape):
                assert operator[i, j] == pytest.approx(operator[-i, -j], rel=1.0e-12)


def test__nufft_precision_operator_via_nufft__chunked_matches_one_shot():
    pytest.importorskip("nufftax")

    inputs = _nufft_pin_inputs_16x16()

    operator_via_np = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_via_np_from(**inputs)
    )
    one_shot = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
            **inputs
        )
    )
    # K = 300, so a chunk size of 64 spreads five chunks and sums their transforms. Chunking is a
    # memory ceiling, not an approximation -- the transform is linear in the weights -- so the two
    # agree to summation order, well inside the pin the builder is held to.
    chunked = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
            **inputs, chunk_size=64
        )
    )

    _assert_matches_brute_force(chunked, operator_via_np)

    np.testing.assert_allclose(
        chunked,
        one_shot,
        rtol=1.0e-10,
        atol=1.0e-10 * np.abs(operator_via_np[0, 0]),
    )


def test__nufft_precision_operator_via_nufft__negated_u_fails_the_pin():
    pytest.importorskip("nufftax")

    inputs = _nufft_pin_inputs_16x16()

    operator_via_np = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_via_np_from(**inputs)
    )

    inputs_wrong_sign = dict(inputs)
    inputs_wrong_sign["uv_wavelengths"] = inputs["uv_wavelengths"].copy()
    inputs_wrong_sign["uv_wavelengths"][:, 0] *= -1.0

    operator_wrong_sign = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
            **inputs_wrong_sign
        )
    )

    # The control: of the eight candidate mappings (axis swap x sign of x x sign of y) only two
    # agree with the brute force, and they are the same construction. Negating `u` selects one of
    # the six wrong ones, which must fail the pin loudly -- if it passed, the pin would be
    # measuring nothing about the sign convention.
    with pytest.raises(AssertionError):
        _assert_matches_brute_force(operator_wrong_sign, operator_via_np)


def test__nufft_precision_operator_from__method_routes_to_each_builder():
    pytest.importorskip("nufftax")

    inputs = _nufft_pin_inputs_16x16()

    operator_via_np = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_via_np_from(**inputs)
    )
    operator_via_jax = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_via_jax_from(**inputs)
    )
    operator_via_nufft = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
            **inputs
        )
    )
    operator_via_nufft_jax = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
            **inputs, use_jax=True
        )
    )

    # `"numpy"` and `"jax"` are pure routing, so they return the brute-force arrays unchanged.
    np.testing.assert_array_equal(
        np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_from(
                method="numpy", **inputs
            )
        ),
        operator_via_np,
    )
    np.testing.assert_array_equal(
        np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_from(
                method="jax", **inputs
            )
        ),
        operator_via_jax,
    )

    # `use_jax=True` upgrades `method="numpy"` to the JAX brute force.
    np.testing.assert_array_equal(
        np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_from(
                method="numpy", use_jax=True, **inputs
            )
        ),
        operator_via_jax,
    )

    # Under the default `method="nufft"` it selects the nufftax NUFFT -- still a fast path, so
    # every existing `use_jax=True` caller (the workspace `apply_sparse_operator(use_jax=True)`
    # calls) keeps seconds rather than being demoted to the O(N_pix * K) brute force.
    operator_use_jax = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_from(
            use_jax=True, **inputs
        )
    )

    np.testing.assert_array_equal(operator_use_jax, operator_via_nufft_jax)
    _assert_matches_brute_force(operator_use_jax, operator_via_np)

    # The control: the NUFFT array is not the JAX brute-force array, so the assertion above is
    # testing the routing and not two builders that happen to agree bitwise.
    assert not np.array_equal(operator_use_jax, operator_via_jax)

    # The default is the NUFFT builder on finufft, and it agrees with the brute force.
    operator_default = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_from(**inputs)
    )

    np.testing.assert_array_equal(operator_default, operator_via_nufft)
    _assert_matches_brute_force(operator_default, operator_via_np)


def test__nufft_precision_operator_from__unknown_method_raises():
    inputs = _nufft_pin_inputs_7x7()

    with pytest.raises(ValueError):
        aa.util.inversion_interferometer.nufft_precision_operator_from(
            method="type-1", **inputs
        )


def test__nufft_precision_operator_from__disable_jax_falls_back_to_the_numpy_builder(
    monkeypatch, caplog
):
    inputs = _nufft_pin_inputs_7x7()

    operator_via_np = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_via_np_from(**inputs)
    )

    # `PYAUTO_DISABLE_JAX=1` is the harness-level kill switch. Every route that runs on JAX --
    # the `"jax"` brute force and the nufftax NUFFT (`use_jax=True`) -- must fall back, and
    # loudly, because the NumPy brute force is O(N_pix * K) where the NUFFT is
    # O(K * nspread^2 + M log M).
    monkeypatch.setenv("PYAUTO_DISABLE_JAX", "1")

    for kwargs in (
        {"method": "jax"},
        {"use_jax": True},
        {"method": "numpy", "use_jax": True},
    ):
        caplog.clear()

        with caplog.at_level("WARNING"):
            operator = np.asarray(
                aa.util.inversion_interferometer.nufft_precision_operator_from(
                    **kwargs, **inputs
                )
            )

        np.testing.assert_array_equal(operator, operator_via_np)
        assert "PYAUTO_DISABLE_JAX" in caplog.text

    # The default NUFFT builder runs on finufft, which is not JAX, so the switch leaves it alone.
    # Only when finufft is missing (and the NumPy NUFFT would fall back to nufftax) is it demoted.
    if aa.util.inversion_interferometer.nufft_cpu._load_finufft() is not None:
        caplog.clear()

        with caplog.at_level("WARNING"):
            operator = np.asarray(
                aa.util.inversion_interferometer.nufft_precision_operator_from(**inputs)
            )

        np.testing.assert_array_equal(
            operator,
            np.asarray(
                aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
                    **inputs
                )
            ),
        )
        assert "PYAUTO_DISABLE_JAX" not in caplog.text

    monkeypatch.setattr(
        aa.util.inversion_interferometer.nufft_cpu, "_load_finufft", lambda: None
    )
    caplog.clear()

    with caplog.at_level("WARNING"):
        operator = np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_from(**inputs)
        )

    np.testing.assert_array_equal(operator, operator_via_np)
    assert "PYAUTO_DISABLE_JAX" in caplog.text

    monkeypatch.undo()

    # Without the variable the default is the NUFFT builder again, so the fallback is the switch's
    # doing and not a permanent demotion.
    pytest.importorskip("finufft")

    np.testing.assert_array_equal(
        np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_from(**inputs)
        ),
        np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
                **inputs
            )
        ),
    )


def test__nufft_precision_operator_from__nufftax_absent_falls_back_to_the_numpy_builder(
    monkeypatch, caplog
):
    inputs = _nufft_pin_inputs_7x7()

    operator_via_np = np.asarray(
        aa.util.inversion_interferometer.nufft_precision_operator_via_np_from(**inputs)
    )

    # `nufftax` is an optional dependency, so the `use_jax=True` NUFFT route has to survive its
    # absence -- loudly, naming the O(N_pix * K) cost the caller now pays, rather than silently.
    monkeypatch.setattr(aa.util.inversion_interferometer, "_load_nufftax", lambda: None)

    with caplog.at_level("WARNING"):
        operator = np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_from(
                use_jax=True, **inputs
            )
        )

    np.testing.assert_array_equal(operator, operator_via_np)
    assert "nufftax" in caplog.text

    # The builder itself raises rather than falling back: only the dispatcher chooses.
    with pytest.raises(ModuleNotFoundError):
        aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
            **inputs, use_jax=True
        )

    # The default route runs on finufft and does not need nufftax at all.
    if aa.util.inversion_interferometer.nufft_cpu._load_finufft() is not None:
        np.testing.assert_array_equal(
            np.asarray(
                aa.util.inversion_interferometer.nufft_precision_operator_from(**inputs)
            ),
            np.asarray(
                aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
                    **inputs
                )
            ),
        )

    # With no NUFFT backend at all the default route falls back to the brute force too.
    monkeypatch.setattr(
        aa.util.inversion_interferometer.nufft_cpu, "backend_available", lambda: False
    )
    caplog.clear()

    with caplog.at_level("WARNING"):
        operator = np.asarray(
            aa.util.inversion_interferometer.nufft_precision_operator_from(**inputs)
        )

    np.testing.assert_array_equal(operator, operator_via_np)
    assert "finufft" in caplog.text


def _numpy_backend_fixtures():
    """
    The two `InterferometerSparseOperator` fixtures the NumPy/JAX parity tests below run on,
    each built with `batch_size=4`.

    The 7x7 / K=5 case is the module's shared shape fixture. The 12x12 / K=64 case is the
    seeded one the `rfft2` pin uses: its source-pixel count exceeds `batch_size`, so the
    block sweep runs more than one block and finishes on a partial one -- the branch the JAX
    path needs `dynamic_update_slice` and a column mask for, and the NumPy path a plain
    Python loop.
    """
    fixtures = []

    for mask, n_visibilities, seed in (
        (_mask_7x7(), 5, 3),
        (
            aa.Mask2D.circular(shape_native=(12, 12), pixel_scales=1.0, radius=4.0),
            64,
            11,
        ),
    ):
        dataset, rng = _dataset_from(
            mask=mask, n_visibilities=n_visibilities, seed=seed
        )

        operator = dataset.apply_sparse_operator(
            nufft_precision_operator=dataset.psf_precision_operator_from(
                method="numpy"
            ),
            batch_size=4,
        ).sparse_operator

        fixtures.append((operator, mask, rng))

    return fixtures


def _assert_numpy_matches_jax(result, result_via_jax):
    """
    Asserts a NumPy-branch result matches the JAX branch at the module's exact pin.

    Both branches evaluate the same real-FFT convolution and the same sparse triple product
    in float64, so they agree to floating-point round-off and nothing looser is warranted.
    `atol` is peak-scaled so that entries orders below the peak -- which carry no relative
    accuracy of their own -- do not turn round-off into a failure.
    """
    result_via_jax = np.asarray(result_via_jax)

    np.testing.assert_allclose(
        np.asarray(result),
        result_via_jax,
        rtol=1.0e-10,
        atol=1.0e-10 * np.abs(result_via_jax).max(),
    )


def _triplets_with_duplicates(rng, M, S, nnz):
    """
    Returns COO triplets whose row/column index ranges are small enough that
    `(row, col)` pairs repeat, so the assembly has to *sum* duplicate entries. The JAX
    branch does this with `.at[].add`, the NumPy branch with `scipy.sparse`'s COO
    duplicate summation; a NumPy branch that overwrote instead would fail the pin.
    """
    rows = rng.integers(0, min(M, 6), size=nnz)
    cols = rng.integers(0, S, size=nnz)
    vals = rng.normal(size=nnz)

    return rows, cols, vals


def test__interferometer_sparse_operator__numpy_branch_matches_jax_branch():
    """
    Every public method of `InterferometerSparseOperator` takes an `xp` and must return the
    same matrix on either backend: a CPU fit passing `xp=np` runs the NumPy/scipy bodies
    instead of the JAX ones, and that must be a change of backend only.
    """
    pytest.importorskip("jax")

    import jax.numpy as jnp

    for operator, mask, rng in _numpy_backend_fixtures():
        M = operator.M
        S = 11
        S1 = 9

        assert S > operator.batch_size

        extent_index_for_masked_pixel = np.array(mask.extent_index_for_masked_pixel)

        # apply_operator
        Fbatch = rng.normal(size=(M, 7))

        _assert_numpy_matches_jax(
            operator.apply_operator(Fbatch, xp=np),
            operator.apply_operator(jnp.asarray(Fbatch), xp=jnp),
        )

        # curvature_matrix_diag_from
        rows, cols, vals = _triplets_with_duplicates(rng, M=M, S=S, nnz=40)

        _assert_numpy_matches_jax(
            operator.curvature_matrix_diag_from(
                rows=rows, cols=cols, vals=vals, S=S, xp=np
            ),
            operator.curvature_matrix_diag_from(
                rows=rows, cols=cols, vals=vals, S=S, xp=jnp
            ),
        )

        # curvature_matrix_off_diag_from
        rows_1, cols_1, vals_1 = _triplets_with_duplicates(rng, M=M, S=S1, nnz=30)

        _assert_numpy_matches_jax(
            operator.curvature_matrix_off_diag_from(
                rows0=rows,
                cols0=cols,
                vals0=vals,
                rows1=rows_1,
                cols1=cols_1,
                vals1=vals_1,
                S0=S,
                S1=S1,
                xp=np,
            ),
            operator.curvature_matrix_off_diag_from(
                rows0=rows,
                cols0=cols,
                vals0=vals,
                rows1=rows_1,
                cols1=cols_1,
                vals1=vals_1,
                S0=S,
                S1=S1,
                xp=jnp,
            ),
        )

        # operated_matrix_slim_from
        matrix_slim = rng.normal(size=(mask.pixels_in_mask, 3))

        _assert_numpy_matches_jax(
            operator.operated_matrix_slim_from(
                matrix_slim=matrix_slim,
                extent_index_for_masked_pixel=extent_index_for_masked_pixel,
                xp=np,
            ),
            operator.operated_matrix_slim_from(
                matrix_slim=matrix_slim,
                extent_index_for_masked_pixel=extent_index_for_masked_pixel,
                xp=jnp,
            ),
        )

        # curvature_matrix_off_diag_func_list_from
        curvature_weights = rng.normal(size=(mask.pixels_in_mask, 3))

        _assert_numpy_matches_jax(
            operator.curvature_matrix_off_diag_func_list_from(
                curvature_weights=curvature_weights,
                extent_index_for_masked_pixel=extent_index_for_masked_pixel,
                rows=rows,
                cols=cols,
                vals=vals,
                S=S,
                xp=np,
            ),
            operator.curvature_matrix_off_diag_func_list_from(
                curvature_weights=curvature_weights,
                extent_index_for_masked_pixel=extent_index_for_masked_pixel,
                rows=rows,
                cols=cols,
                vals=vals,
                S=S,
                xp=jnp,
            ),
        )

        # curvature_matrix_func_list_from
        curvature_weights_0 = rng.normal(size=(mask.pixels_in_mask, 2))

        _assert_numpy_matches_jax(
            operator.curvature_matrix_func_list_from(
                curvature_weights_0=curvature_weights_0,
                curvature_weights_1=curvature_weights,
                extent_index_for_masked_pixel=extent_index_for_masked_pixel,
                xp=np,
            ),
            operator.curvature_matrix_func_list_from(
                curvature_weights_0=curvature_weights_0,
                curvature_weights_1=curvature_weights,
                extent_index_for_masked_pixel=extent_index_for_masked_pixel,
                xp=jnp,
            ),
        )


def _delaunay_triplets_from(mask, over_sample_size):
    """
    Returns the COO triplets of a real Delaunay mapper on `mask`, alongside its parameter
    count, exactly as `InversionInterferometerSparse._sparse_triplets_curvature_from`
    builds them.

    These are the triplets the production path actually hands the operator, and they carry
    two properties hand-written triplets do not: `mapper_util.sparse_triplets_from` pads
    each sub-pixel's interpolation stencil to the longest, emitting `col = -1` with weight
    `0.0` for the unused slots, and at `over_sample_size > 1` several sub-pixels of the same
    image pixel hit the same source pixel, so `(row, col)` pairs repeat.
    """
    grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=over_sample_size)

    image_mesh_grid = aa.image_mesh.Overlay(shape=(4, 4)).image_plane_mesh_grid_from(
        mask=mask, adapt_data=None
    )
    interpolator = aa.mesh.Delaunay(pixels=16).interpolator_from(
        source_plane_data_grid=grid,
        source_plane_mesh_grid=image_mesh_grid,
    )
    mapper = aa.Mapper(interpolator=interpolator)

    rows, cols, vals = aa.util.mapper.sparse_triplets_from(
        pix_indexes_for_sub=mapper.pix_indexes_for_sub_slim_index,
        pix_weights_for_sub=mapper.pix_weights_for_sub_slim_index,
        slim_index_for_sub=mapper.slim_index_for_sub_slim_index,
        fft_index_for_masked_pixel=mask.extent_index_for_masked_pixel,
        sub_fraction_slim=mapper.over_sampler.sub_fraction.array,
        return_rows_slim=False,
        xp=np,
    )

    return np.asarray(rows), np.asarray(cols), np.asarray(vals), mapper.params


def test__interferometer_sparse_operator__numpy_branch_matches_jax_branch__delaunay_triplets():
    """
    The same parity, on the triplets a real over-sampled Delaunay mapper produces: padded
    `col = -1` entries and repeated `(row, col)` pairs, both of which the JAX branch handles
    implicitly (an out-of-range column is dropped, a repeat is accumulated by `.at[].add`)
    and the NumPy branch must handle explicitly.
    """
    pytest.importorskip("jax")

    import jax.numpy as jnp

    mask = aa.Mask2D.circular(shape_native=(12, 12), pixel_scales=1.0, radius=4.0)

    dataset, _ = _dataset_from(mask=mask, n_visibilities=64, seed=11)

    operator = dataset.apply_sparse_operator(
        nufft_precision_operator=dataset.psf_precision_operator_from(method="numpy"),
        batch_size=4,
    ).sparse_operator

    rows, cols, vals, S = _delaunay_triplets_from(mask=mask, over_sample_size=2)

    # The fixture only tests what it contains: a mapper whose stencils happened not to be
    # padded, or whose sub-pixels happened not to collide, would leave both behaviours
    # untested and the test would still pass.
    assert (cols < 0).any()

    pairs, counts = np.unique(
        np.stack([rows[cols >= 0], cols[cols >= 0]], axis=1), axis=0, return_counts=True
    )
    assert (counts > 1).any()

    assert S > operator.batch_size

    _assert_numpy_matches_jax(
        operator.curvature_matrix_diag_from(
            rows=rows, cols=cols, vals=vals, S=S, xp=np
        ),
        operator.curvature_matrix_diag_from(
            rows=rows, cols=cols, vals=vals, S=S, xp=jnp
        ),
    )


def test__interferometer_sparse_operator__numpy_branch_runs_with_jax_unimportable():
    """
    The point of the `xp` branch: a CPU user must be able to build the operator and run every
    NumPy body in an environment where JAX is not installed at all.

    Deliberately carries no `importorskip("jax")`, so the `unittest-nojax` CI leg runs it.
    """
    import sys

    monkeypatch = pytest.MonkeyPatch()

    mask = _mask_7x7()

    dataset, rng = _dataset_from(mask=mask, n_visibilities=5, seed=3)

    try:
        # `None` in `sys.modules` is the documented way to make an import fail: `import jax`
        # then raises `ImportError` rather than finding the installed package.
        monkeypatch.setitem(sys.modules, "jax", None)
        monkeypatch.setitem(sys.modules, "jax.numpy", None)

        # The brute-force NumPy builder, because the default `"nufft"` builder runs on JAX.
        operator = dataset.apply_sparse_operator(
            nufft_precision_operator=dataset.psf_precision_operator_from(
                method="numpy"
            ),
            batch_size=4,
        ).sparse_operator

        M = operator.M
        S = 11

        extent_index_for_masked_pixel = np.array(mask.extent_index_for_masked_pixel)

        rows, cols, vals = _triplets_with_duplicates(rng, M=M, S=S, nnz=40)
        rows_1, cols_1, vals_1 = _triplets_with_duplicates(rng, M=M, S=5, nnz=20)

        curvature_weights = rng.normal(size=(mask.pixels_in_mask, 3))

        assert operator.apply_operator(rng.normal(size=(M, 3)), xp=np).shape == (M, 3)
        assert operator.curvature_matrix_diag_from(
            rows=rows, cols=cols, vals=vals, S=S, xp=np
        ).shape == (S, S)
        assert operator.curvature_matrix_off_diag_from(
            rows0=rows,
            cols0=cols,
            vals0=vals,
            rows1=rows_1,
            cols1=cols_1,
            vals1=vals_1,
            S0=S,
            S1=5,
            xp=np,
        ).shape == (S, 5)
        assert operator.operated_matrix_slim_from(
            matrix_slim=curvature_weights,
            extent_index_for_masked_pixel=extent_index_for_masked_pixel,
            xp=np,
        ).shape == (mask.pixels_in_mask, 3)
        assert operator.curvature_matrix_off_diag_func_list_from(
            curvature_weights=curvature_weights,
            extent_index_for_masked_pixel=extent_index_for_masked_pixel,
            rows=rows,
            cols=cols,
            vals=vals,
            S=S,
            xp=np,
        ).shape == (S, 3)
        assert operator.curvature_matrix_func_list_from(
            curvature_weights_0=curvature_weights,
            curvature_weights_1=curvature_weights,
            extent_index_for_masked_pixel=extent_index_for_masked_pixel,
            xp=np,
        ).shape == (3, 3)

        # Without this the test would also pass in an environment where JAX imports fine,
        # and would therefore stop testing anything the day the block above broke.
        with pytest.raises(ImportError):
            operator.Khat
    finally:
        monkeypatch.undo()


def test__interferometer_sparse_operator__numpy_branch_imports_no_jax():
    """
    Stronger than the guard above, and the actual complaint the `xp` branch answers: JAX must
    not merely be unnecessary, it must never be *imported*. Importing it costs seconds and
    allocates a backend, and the operator's JAX state (`Khat`, `col_offsets`) is lazy purely
    so that a NumPy fit never pays for it.

    Run in a subprocess because `jax` is in `sys.modules` for the rest of this session as
    soon as any other test imports it.
    """
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import os
        import sys

        import numpy as np

        import autoarray as aa

        mask = aa.Mask2D.circular(shape_native=(8, 8), pixel_scales=1.0, radius=3.0)

        rng = np.random.default_rng(seed=1)

        dataset = aa.Interferometer(
            data=aa.Visibilities(visibilities=rng.normal(size=(5, 2))),
            noise_map=aa.VisibilitiesNoiseMap(visibilities=np.ones((5, 2))),
            uv_wavelengths=rng.normal(size=(5, 2)),
            real_space_mask=mask,
            transformer_class=aa.TransformerDFT,
        )

        operator = dataset.apply_sparse_operator(
            method="numpy", batch_size=4
        ).sparse_operator

        M = operator.M

        operator.apply_operator(rng.normal(size=(M, 3)), xp=np)
        operator.curvature_matrix_diag_from(
            rows=rng.integers(0, M, 20),
            cols=rng.integers(0, 6, 20),
            vals=rng.normal(size=20),
            S=6,
            xp=np,
        )

        assert "jax" not in sys.modules, sorted(
            name for name in sys.modules if name.startswith("jax")
        )
        """
    )

    environment = dict(os.environ)
    environment["PYAUTO_DISABLE_JAX"] = "1"

    subprocess.run(
        [sys.executable, "-c", script], check=True, env=environment, timeout=600
    )


def _streaming_inputs(n_visibilities=60, seed=3):
    """
    A circular-masked NUFFT dataset with random data and non-uniform (but equal real and
    imaginary) noise, so every per-visibility weight is distinct.
    """
    mask = aa.Mask2D.circular(shape_native=(10, 10), pixel_scales=0.5, radius=2.0)

    rng = np.random.default_rng(seed=seed)
    uv_wavelengths = rng.normal(size=(n_visibilities, 2)) * 1.0e5
    data = rng.normal(size=n_visibilities) + 1j * rng.normal(size=n_visibilities)
    sigma = rng.uniform(0.5, 2.0, size=n_visibilities)
    noise_map = sigma + 1j * sigma

    dataset = aa.Interferometer(
        data=aa.Visibilities(visibilities=data),
        noise_map=aa.VisibilitiesNoiseMap(visibilities=noise_map),
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask,
        transformer_class=aa.TransformerNUFFT,
    )

    return mask, uv_wavelengths, data, noise_map, dataset


def _chunks_from(uv_wavelengths, data, noise_map, edges):
    return [
        (uv_wavelengths[k0:k1], data[k0:k1], noise_map[k0:k1])
        for k0, k1 in zip(edges[:-1], edges[1:])
    ]


def test__sparse_terms_from_chunks__matches_one_shot_for_one_two_three_and_uneven_chunks():
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, noise_map, dataset = _streaming_inputs()

    operator_one_shot = np.asarray(dataset.psf_precision_operator_from())
    dirty_image_one_shot = dataset.apply_sparse_operator().sparse_operator.dirty_image

    data_term = np.sum(data.real**2 / noise_map.real**2) + np.sum(
        data.imag**2 / noise_map.imag**2
    )
    noise_normalization = aa.util.fit.noise_normalization_complex_from(
        noise_map=noise_map
    )

    for edges in ([0, 60], [0, 30, 60], [0, 20, 40, 60], [0, 1, 17, 59, 60]):
        terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
            _chunks_from(uv_wavelengths, data, noise_map, edges),
            real_space_mask=mask,
        )

        np.testing.assert_allclose(
            terms.nufft_precision_operator,
            operator_one_shot,
            rtol=1.0e-12,
            atol=1.0e-12 * np.abs(operator_one_shot).max(),
        )

        dirty_image = aa.Array2D(values=terms.dirty_image_native, mask=mask).slim.array

        np.testing.assert_allclose(
            dirty_image,
            dirty_image_one_shot,
            rtol=1.0e-12,
            atol=1.0e-12 * np.abs(dirty_image_one_shot).max(),
        )

        assert terms.n_vis == 60
        assert terms.data_term == pytest.approx(data_term, rel=1.0e-12)
        assert terms.noise_normalization == pytest.approx(
            noise_normalization, rel=1.0e-12
        )
        assert terms.sum_weights == pytest.approx(
            np.sum(noise_map.real**-2.0), rel=1.0e-12
        )

        # The dirty beam is the adjoint of the weights, whose peak (at the image centre for
        # a centred mask) is bounded by sum(w).
        assert terms.dirty_beam_native.shape == mask.shape_native
        assert np.max(np.abs(terms.dirty_beam_native)) <= terms.sum_weights * (
            1.0 + 1.0e-12
        )


def test__sparse_terms_from_chunks__accepts_visibilities_and_real_two_column_arrays():
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, noise_map, _ = _streaming_inputs(n_visibilities=20)

    terms_complex = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        [(uv_wavelengths, data, noise_map)], real_space_mask=mask
    )
    terms_structures = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        [
            (
                uv_wavelengths,
                aa.Visibilities(visibilities=data),
                aa.VisibilitiesNoiseMap(visibilities=noise_map),
            )
        ],
        real_space_mask=mask,
    )
    terms_columns = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        [
            (
                uv_wavelengths,
                np.stack([data.real, data.imag], axis=-1),
                np.stack([noise_map.real, noise_map.imag], axis=-1),
            )
        ],
        real_space_mask=mask,
    )

    for terms in (terms_structures, terms_columns):
        np.testing.assert_array_equal(
            terms.nufft_precision_operator, terms_complex.nufft_precision_operator
        )
        np.testing.assert_array_equal(
            terms.dirty_image_native, terms_complex.dirty_image_native
        )
        assert terms.data_term == terms_complex.data_term
        assert terms.noise_normalization == terms_complex.noise_normalization


def test__check_noise_map_real_imag_equal__tiny_sigmas_use_a_relative_tolerance():
    check = aa.util.inversion_interferometer.check_noise_map_real_imag_equal

    # 1e-9 vs 2e-9 differ by a factor of two; the default `atol=1e-8` would wave it through.
    with pytest.raises(aa.exc.DatasetException):
        check(np.array([1.0e-9 + 2.0e-9j]))

    check(np.array([1.0e-9 + 1.0e-9j]))


def test__sparse_terms_from_chunks__unequal_real_imag_noise_in_a_later_chunk__raises():
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, noise_map, _ = _streaming_inputs()

    noise_map = noise_map.copy()
    noise_map[45] = noise_map[45].real + 2.0j * noise_map[45].real

    with pytest.raises(aa.exc.DatasetException):
        aa.util.inversion_interferometer.sparse_terms_from_chunks(
            _chunks_from(uv_wavelengths, data, noise_map, [0, 20, 40, 60]),
            real_space_mask=mask,
        )


def test__check_noise_map_real_imag_equal__error_names_pooling():
    with pytest.raises(aa.exc.DatasetException, match="pool_noise_map=True"):
        aa.util.inversion_interferometer.check_noise_map_real_imag_equal(
            np.array([1.0 + 1.02j])
        )


def _asymmetric_noise_map(n_visibilities, fraction, seed=11):
    """
    A noise-map whose imaginary sigma is the real sigma times `1 - fraction` or
    `1 / (1 - fraction)` (random choice), so every visibility has a fractional real/imag
    asymmetry `|re - im| / max(re, im)` of exactly `fraction`, of either sign.
    """
    rng = np.random.default_rng(seed=seed)
    sigma = rng.uniform(0.5, 2.0, size=n_visibilities)
    sign = rng.choice([-1.0, 1.0], size=n_visibilities)

    return sigma + 1j * sigma * np.where(
        sign > 0, 1.0 / (1.0 - fraction), 1.0 - fraction
    )


def test__noise_map_pooled_from__preserves_total_variance_with_equal_parts():
    noise_map = _asymmetric_noise_map(n_visibilities=30, fraction=0.02)
    noise_map[4] = 1.3 + 1.3j

    pooled = aa.util.inversion_interferometer.noise_map_pooled_from(noise_map)

    assert pooled.dtype == np.complex128
    np.testing.assert_array_equal(pooled.real, pooled.imag)
    np.testing.assert_allclose(
        pooled.real**2 + pooled.imag**2,
        noise_map.real**2 + noise_map.imag**2,
        rtol=1.0e-14,
    )

    # Exactly equal sigmas are returned bit for bit, so pooling is idempotent.
    assert pooled[4] == 1.3 + 1.3j
    np.testing.assert_array_equal(
        aa.util.inversion_interferometer.noise_map_pooled_from(pooled), pooled
    )

    # The same forms `sparse_terms_from_chunks` accepts.
    np.testing.assert_array_equal(
        aa.util.inversion_interferometer.noise_map_pooled_from(
            aa.VisibilitiesNoiseMap(visibilities=noise_map)
        ),
        pooled,
    )
    np.testing.assert_array_equal(
        aa.util.inversion_interferometer.noise_map_pooled_from(
            np.stack([noise_map.real, noise_map.imag], axis=-1)
        ),
        pooled,
    )


def test__noise_map_real_imag_asymmetry_from__two_percent_map():
    sigma = np.array([1.0, 2.0, 0.5, 1.5])
    noise_map = sigma + 1j * sigma * np.array([1.0, 0.98, 1.0, 1.0 / 0.98])

    median, maximum = (
        aa.util.inversion_interferometer.noise_map_real_imag_asymmetry_from(noise_map)
    )

    # Fractions 0, 2 %, 0, 2 % (the difference over the larger of the two sigmas).
    assert median == pytest.approx(0.01, rel=1.0e-12)
    assert maximum == pytest.approx(0.02, rel=1.0e-12)

    assert aa.util.inversion_interferometer.noise_map_real_imag_asymmetry_from(
        sigma + 1j * sigma
    ) == (0.0, 0.0)


def test__sparse_terms_from_chunks__pool_noise_map__matches_pre_pooled_chunks_bit_identically():
    """
    The witness of the pooling option: pooling inside the accumulator is the same as pooling
    each chunk beforehand with `noise_map_pooled_from` and calling the default (checking)
    accumulator, field by field and bit for bit; the default call on the unpooled chunks
    still raises.
    """
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, _, _ = _streaming_inputs()

    noise_map = _asymmetric_noise_map(n_visibilities=60, fraction=0.02)

    edges = [0, 20, 40, 60]

    terms_pooled = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_from(uv_wavelengths, data, noise_map, edges),
        real_space_mask=mask,
        pool_noise_map=True,
    )

    terms_pre_pooled = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_from(
            uv_wavelengths,
            data,
            aa.util.inversion_interferometer.noise_map_pooled_from(noise_map),
            edges,
        ),
        real_space_mask=mask,
    )

    for field in dataclasses.fields(terms_pooled):
        value_pooled = getattr(terms_pooled, field.name)
        value_pre_pooled = getattr(terms_pre_pooled, field.name)

        if isinstance(value_pooled, np.ndarray):
            np.testing.assert_array_equal(value_pooled, value_pre_pooled, field.name)
        else:
            assert value_pooled == value_pre_pooled, field.name

    with pytest.raises(aa.exc.DatasetException):
        aa.util.inversion_interferometer.sparse_terms_from_chunks(
            _chunks_from(uv_wavelengths, data, noise_map, edges),
            real_space_mask=mask,
        )


_IIU_LOGGER = (
    "autoarray.inversion.inversion.interferometer.inversion_interferometer_util"
)


def _pooled_terms_log(caplog, noise_map):
    """
    Run `sparse_terms_from_chunks(pool_noise_map=True)` with the DFT transformer and the
    brute-force builder over three chunks and return the pooling log records. The inputs come
    from `_streaming_inputs`, which builds a `TransformerNUFFT`, so callers need `nufftax`.
    """
    mask, uv_wavelengths, data, _, _ = _streaming_inputs()

    caplog.clear()

    with caplog.at_level(logging.INFO, logger=_IIU_LOGGER):
        aa.util.inversion_interferometer.sparse_terms_from_chunks(
            _chunks_from(uv_wavelengths, data, noise_map, [0, 20, 40, 60]),
            real_space_mask=mask,
            transformer_class=aa.TransformerDFT,
            method="numpy",
            pool_noise_map=True,
        )

    return [record for record in caplog.records if "pooled" in record.getMessage()]


def test__sparse_terms_from_chunks__pool_noise_map__logs_once_per_call(caplog):
    pytest.importorskip("nufftax")

    # 2 % estimator scatter: one info line for the whole stream, not one per chunk.
    records = _pooled_terms_log(
        caplog, _asymmetric_noise_map(n_visibilities=60, fraction=0.02)
    )

    assert len(records) == 1
    assert records[0].levelno == logging.INFO
    assert "median difference 2.00 %" in records[0].getMessage()

    # 30 %: the difference may be real, so a warning naming the exact dense path.
    records = _pooled_terms_log(
        caplog, _asymmetric_noise_map(n_visibilities=60, fraction=0.3)
    )

    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert "median difference 30.00 %" in records[0].getMessage()
    assert "InversionInterferometerMapping" in records[0].getMessage()

    # Already equal: pooling is a no-op and nothing is logged.
    sigma = np.random.default_rng(seed=2).uniform(0.5, 2.0, size=60)

    assert _pooled_terms_log(caplog, sigma + 1j * sigma) == []


def test__sparse_terms_from_chunks__no_visibilities__raises():
    mask = aa.Mask2D.circular(shape_native=(10, 10), pixel_scales=0.5, radius=2.0)

    with pytest.raises(ValueError):
        aa.util.inversion_interferometer.sparse_terms_from_chunks(
            [], real_space_mask=mask
        )


def test__sparse_terms__add__is_field_wise_sum():
    def terms(value, n_vis):
        return aa.SparseTerms(
            nufft_precision_operator=np.full((4, 4), value),
            dirty_image_native=np.full((2, 2), 2.0 * value),
            dirty_beam_native=np.full((2, 2), 3.0 * value),
            sum_weights=4.0 * value,
            data_term=5.0 * value,
            noise_normalization=6.0 * value,
            n_vis=n_vis,
        )

    total = terms(1.0, 3) + terms(10.0, 4)

    np.testing.assert_array_equal(total.nufft_precision_operator, np.full((4, 4), 11.0))
    np.testing.assert_array_equal(total.dirty_image_native, np.full((2, 2), 22.0))
    np.testing.assert_array_equal(total.dirty_beam_native, np.full((2, 2), 33.0))
    assert total.sum_weights == 44.0
    assert total.data_term == 55.0
    assert total.noise_normalization == 66.0
    assert total.n_vis == 7

    mismatched = aa.SparseTerms(
        nufft_precision_operator=np.zeros((6, 6)),
        dirty_image_native=np.zeros((3, 3)),
        dirty_beam_native=np.zeros((3, 3)),
        sum_weights=0.0,
        data_term=0.0,
        noise_normalization=0.0,
        n_vis=0,
    )

    with pytest.raises(ValueError):
        terms(1.0, 1) + mismatched


def test__interferometer_sparse_operator__scalars_default_to_none_and_thread_through():
    operator = aa.InterferometerSparseOperator.from_nufft_precision_operator(
        nufft_precision_operator=np.ones((4, 4)), dirty_image=np.ones(3)
    )

    assert operator.data_term is None
    assert operator.noise_normalization is None

    operator = aa.InterferometerSparseOperator.from_nufft_precision_operator(
        nufft_precision_operator=np.ones((4, 4)),
        dirty_image=np.ones(3),
        data_term=np.float64(2.5),
        noise_normalization=3.5,
    )

    assert operator.data_term == 2.5
    assert type(operator.data_term) is float
    assert operator.noise_normalization == 3.5


def _terms_with_provenance(value=1.0, n_vis=1, **provenance):
    return aa.SparseTerms(
        nufft_precision_operator=np.full((4, 4), value),
        dirty_image_native=np.full((2, 2), value),
        dirty_beam_native=np.full((2, 2), value),
        sum_weights=value,
        data_term=value,
        noise_normalization=value,
        n_vis=n_vis,
        **provenance,
    )


def test__sparse_terms__add__provenance_matching_sums_and_is_carried():
    provenance = dict(
        shape_native=(2, 2),
        pixel_scales=(0.5, 0.5),
        origin=(0.0, 0.0),
        eps=1.0e-12,
        transformer_class_name="TransformerNUFFT",
    )

    total = _terms_with_provenance(1.0, 3, **provenance) + _terms_with_provenance(
        10.0, 4, **provenance
    )

    assert total.data_term == 11.0
    assert total.n_vis == 7
    for name, value in provenance.items():
        assert getattr(total, name) == value

    # `None` on either side skips that check (the recorded value is carried).
    total = _terms_with_provenance(1.0, 1, **provenance) + _terms_with_provenance(
        1.0, 1
    )

    assert total.eps == 1.0e-12
    assert total.n_vis == 2


def test__sparse_terms__add__provenance_mismatch_raises():
    base = dict(shape_native=(2, 2), pixel_scales=(0.5, 0.5), eps=1.0e-12)

    for name, other_value in (
        ("shape_native", (3, 3)),
        ("pixel_scales", (0.25, 0.25)),
        ("eps", 1.0e-6),
    ):
        other = dict(base, **{name: other_value})

        with pytest.raises(aa.exc.InversionException, match=name):
            _terms_with_provenance(**base) + _terms_with_provenance(**other)


def test__sparse_terms__add__origin_mismatch_raises():
    with pytest.raises(aa.exc.InversionException, match="origin"):
        _terms_with_provenance(origin=(0.0, 0.0)) + _terms_with_provenance(
            origin=(0.5, 0.0)
        )


def test__sparse_terms__add__unrecorded_left_operand_keeps_right_provenance():
    unknown = _terms_with_provenance()
    a = _terms_with_provenance(pixel_scales=(0.5, 0.5), origin=(0.1, 0.2), eps=1.0e-9)
    b = _terms_with_provenance(pixel_scales=(1.0, 1.0))

    merged = unknown + a

    assert merged.pixel_scales == (0.5, 0.5)
    assert merged.origin == (0.1, 0.2)
    assert merged.eps == 1.0e-9

    with pytest.raises(aa.exc.InversionException, match="pixel_scales"):
        (unknown + a) + b

    with pytest.raises(aa.exc.InversionException, match="pixel_scales"):
        (a + unknown) + b


def test__sparse_terms__add__unrecorded_plus_unrecorded_stays_unrecorded():
    total = _terms_with_provenance() + _terms_with_provenance()

    for name in (
        "shape_native",
        "pixel_scales",
        "origin",
        "eps",
        "transformer_class_name",
        "phase_centre",
    ):
        assert getattr(total, name) is None


def test__sparse_terms_from_chunks__records_provenance():
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, noise_map, _ = _streaming_inputs(n_visibilities=20)

    terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_from(uv_wavelengths, data, noise_map, [0, 10, 20]),
        real_space_mask=mask,
        eps=1.0e-10,
    )

    assert terms.shape_native == (10, 10)
    assert terms.pixel_scales == (0.5, 0.5)
    assert terms.origin == (0.0, 0.0)
    assert terms.eps == 1.0e-10
    assert terms.transformer_class_name == "TransformerNUFFT"
    assert terms.phase_centre == (0.0, 0.0)

    terms_dft = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_from(uv_wavelengths, data, noise_map, [0, 20]),
        real_space_mask=mask,
        transformer_class=aa.TransformerDFT,
    )

    assert terms_dft.transformer_class_name == "TransformerDFT"
    assert terms_dft.eps == 1.0e-12

    # Terms accumulated at different NUFFT accuracies cannot be summed.
    with pytest.raises(aa.exc.InversionException):
        terms + terms_dft


def _assert_terms_match_operator(terms, operator, mask, n_vis, sum_weights, rel):
    np.testing.assert_allclose(
        terms.nufft_precision_operator,
        operator.nufft_precision_operator,
        rtol=rel,
        atol=rel * np.abs(operator.nufft_precision_operator).max(),
    )

    dirty_image = aa.Array2D(values=terms.dirty_image_native, mask=mask).slim.array

    np.testing.assert_allclose(
        dirty_image,
        operator.dirty_image,
        rtol=rel,
        atol=rel * np.abs(operator.dirty_image).max(),
    )

    assert terms.data_term == pytest.approx(operator.data_term, rel=rel)
    assert terms.noise_normalization == pytest.approx(
        operator.noise_normalization, rel=rel
    )
    assert terms.sum_weights == pytest.approx(sum_weights, rel=rel)
    assert terms.n_vis == n_vis


@pytest.mark.parametrize(
    "method, use_jax", [("nufft", False), ("numpy", False), ("numpy", True)]
)
def test__sparse_terms__sum_of_channels_equals_mfs(method, use_jax, monkeypatch):
    """
    `use_jax` only reaches the accumulator through `nufft_precision_operator_from`, which
    ignores it under the default `method="nufft"` (already JAX). The JAX leg therefore uses
    `method="numpy"`, which `use_jax=True` upgrades to the JAX brute force; a spy asserts that
    builder actually runs.
    """
    pytest.importorskip("nufftax")

    util = aa.util.inversion_interferometer

    jax_builder_calls = []

    if use_jax:
        pytest.importorskip("jax")

        if util.disable_jax():
            pytest.skip("PYAUTO_DISABLE_JAX demotes the JAX brute force to NumPy.")

        jax_builder = util.nufft_precision_operator_via_jax_from

        def spy(**kwargs):
            jax_builder_calls.append(1)
            return jax_builder(**kwargs)

        monkeypatch.setattr(util, "nufft_precision_operator_via_jax_from", spy)

    channels = [
        _streaming_inputs(n_visibilities=n_visibilities, seed=seed)
        for n_visibilities, seed in ((40, 11), (25, 12), (57, 13))
    ]

    mask = channels[0][0]

    per_channel_terms = [
        aa.util.inversion_interferometer.sparse_terms_from_chunks(
            _chunks_from(
                uv_wavelengths,
                data,
                noise_map,
                [0, uv_wavelengths.shape[0] // 2, uv_wavelengths.shape[0]],
            ),
            real_space_mask=mask,
            method=method,
            use_jax=use_jax,
        )
        for _, uv_wavelengths, data, noise_map, _ in channels
    ]

    # `sum` starts from `0`, exercising `SparseTerms.__radd__`.
    mfs_terms = sum(per_channel_terms)

    assert isinstance(mfs_terms, aa.SparseTerms)

    uv_wavelengths = np.concatenate([channel[1] for channel in channels])
    data = np.concatenate([channel[2] for channel in channels])
    noise_map = np.concatenate([channel[3] for channel in channels])
    n_vis = uv_wavelengths.shape[0]

    one_accumulation = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        [
            chunk
            for _, uv_c, data_c, noise_c, _ in channels
            for chunk in _chunks_from(uv_c, data_c, noise_c, [0, uv_c.shape[0]])
        ],
        real_space_mask=mask,
        method=method,
        use_jax=use_jax,
    )

    dataset_mfs = aa.Interferometer(
        data=aa.Visibilities(visibilities=data),
        noise_map=aa.VisibilitiesNoiseMap(visibilities=noise_map),
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask,
        transformer_class=aa.TransformerNUFFT,
    )
    operator_mfs = dataset_mfs.apply_sparse_operator(
        method=method, use_jax=use_jax
    ).sparse_operator

    # 3 channels x 2 chunks, 3 chunks of the one accumulation, 1 in-memory build.
    assert len(jax_builder_calls) == (10 if use_jax else 0)

    sum_weights = np.sum(noise_map.real**-2.0)

    for terms in (mfs_terms, one_accumulation):
        _assert_terms_match_operator(
            terms, operator_mfs, mask, n_vis, sum_weights, rel=1.0e-12
        )

    np.testing.assert_allclose(
        mfs_terms.dirty_beam_native,
        one_accumulation.dirty_beam_native,
        rtol=1.0e-12,
        atol=1.0e-12 * np.abs(one_accumulation.dirty_beam_native).max(),
    )


def test__sparse_terms__radd__supports_zero_only():
    terms = _terms_with_provenance(1.0, 3)

    assert (0 + terms) is terms
    assert sum([terms]) is terms

    with pytest.raises(TypeError):
        1 + terms

    with pytest.raises(TypeError):
        "a" + terms


def _phase_shifted(uv_wavelengths, data, phase_centre):
    m0, l0 = np.deg2rad(np.asarray(phase_centre) / 3600.0)

    # The shift is in the image frame, where the MeasurementSet `v` is negated (#735).
    return data * np.exp(
        2j * np.pi * (uv_wavelengths[:, 0] * l0 - uv_wavelengths[:, 1] * m0)
    )


@pytest.mark.parametrize("transformer_class", [aa.TransformerNUFFT, aa.TransformerDFT])
def test__sparse_terms_from_chunks__phase_centre__matches_in_memory_on_shifted_data(
    transformer_class,
):
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, noise_map, _ = _streaming_inputs()

    phase_centre = (0.7, -1.3)

    chunks = _chunks_from(uv_wavelengths, data, noise_map, [0, 17, 60])

    terms_shifted = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        chunks,
        real_space_mask=mask,
        transformer_class=transformer_class,
        phase_centre=phase_centre,
    )
    terms_unshifted = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        chunks,
        real_space_mask=mask,
        transformer_class=transformer_class,
    )

    assert terms_shifted.phase_centre == phase_centre
    assert terms_unshifted.phase_centre == (0.0, 0.0)

    # Shifted and unshifted terms describe different sky origins and cannot be summed.
    with pytest.raises(aa.exc.InversionException, match="phase_centre"):
        terms_shifted + terms_unshifted

    dataset_shifted = aa.Interferometer(
        data=aa.Visibilities(
            visibilities=_phase_shifted(uv_wavelengths, data, phase_centre)
        ),
        noise_map=aa.VisibilitiesNoiseMap(visibilities=noise_map),
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask,
        transformer_class=transformer_class,
    )
    operator_shifted = dataset_shifted.apply_sparse_operator().sparse_operator

    _assert_terms_match_operator(
        terms_shifted,
        operator_shifted,
        mask,
        60,
        np.sum(noise_map.real**-2.0),
        rel=1.0e-12,
    )

    # The shift is a real change to the dirty image ...
    assert not np.allclose(
        terms_shifted.dirty_image_native, terms_unshifted.dirty_image_native
    )

    # ... leaves every (uv, sigma)-only term bit-identical to the unshifted accumulation ...
    np.testing.assert_array_equal(
        terms_shifted.nufft_precision_operator, terms_unshifted.nufft_precision_operator
    )
    np.testing.assert_array_equal(
        terms_shifted.dirty_beam_native, terms_unshifted.dirty_beam_native
    )
    for name in ("sum_weights", "noise_normalization", "n_vis"):
        assert getattr(terms_shifted, name) == getattr(terms_unshifted, name)

    # ... and `data_term`, formed from the shifted data, is phase-invariant (to rounding)
    # because these sigmas are exactly equal in real and imaginary parts.
    assert terms_shifted.data_term == pytest.approx(
        terms_unshifted.data_term, rel=1.0e-12
    )


def test__sparse_terms_from_chunks__phase_centre__point_source_recentres():
    # An odd-shaped mask, so the image origin (0, 0) is the centre pixel (5, 5).
    mask = aa.Mask2D.all_false(shape_native=(11, 11), pixel_scales=0.5)

    # A point source at (y, x) = (1.0, -1.5) arcsec: native pixel (3, 2).
    phase_centre = (1.0, -1.5)
    image_native = np.zeros((11, 11))
    image_native[3, 2] = 1.0

    np.testing.assert_array_equal(
        mask.derive_grid.all_false.native.array[3, 2], phase_centre
    )

    rng = np.random.default_rng(seed=1)
    uv_wavelengths = rng.normal(size=(400, 2)) * 3.0e5

    data = np.asarray(
        aa.TransformerDFT(uv_wavelengths=uv_wavelengths, real_space_mask=mask)
        .visibilities_from(image=aa.Array2D(values=image_native, mask=mask))
        .array
    )
    noise_map = np.ones(400) + 1j * np.ones(400)

    def peak_pixel(phase_centre):
        terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
            _chunks_from(uv_wavelengths, data, noise_map, [0, 150, 400]),
            real_space_mask=mask,
            transformer_class=aa.TransformerDFT,
            phase_centre=phase_centre,
        )
        return np.unravel_index(np.argmax(terms.dirty_image_native), mask.shape_native)

    assert peak_pixel(None) == (3, 2)
    assert peak_pixel(phase_centre) == (5, 5)

    # (x, y) order instead of (y, x) moves the source elsewhere, not to the centre.
    assert peak_pixel((phase_centre[1], phase_centre[0])) != (5, 5)


def test__sparse_terms__add__phase_centre_mismatch_raises():
    with pytest.raises(aa.exc.InversionException, match="phase_centre"):
        _terms_with_provenance(phase_centre=(0.0, 0.0)) + _terms_with_provenance(
            phase_centre=(0.5, 0.0)
        )

    total = _terms_with_provenance(phase_centre=(0.5, 0.0)) + _terms_with_provenance(
        phase_centre=(0.5, 0.0)
    )

    assert total.phase_centre == (0.5, 0.0)


def test__sparse_terms__add__unrecorded_left_operand_keeps_right_phase_centre():
    unknown = _terms_with_provenance()
    a = _terms_with_provenance(phase_centre=(0.1, 0.2))
    b = _terms_with_provenance(phase_centre=(0.3, 0.2))

    assert (unknown + a).phase_centre == (0.1, 0.2)
    assert (a + unknown).phase_centre == (0.1, 0.2)
    assert (unknown + unknown).phase_centre is None

    with pytest.raises(aa.exc.InversionException, match="phase_centre"):
        (unknown + a) + b


def test__sparse_terms_from_chunks__phase_centre__data_term_uses_shifted_data():
    """
    `check_noise_map_real_imag_equal` accepts real and imaginary sigmas equal to a relative
    tolerance, so `data_term` is not phase-invariant for slightly unequal sigmas. It must then
    be formed from the shifted data, like the dirty image: a quarter-turn baseline moves
    `d = 10000` wholly into the imaginary part, whose sigma is 1.000009.
    """
    from astropy import units

    arcsec_to_rad = units.arcsec.to(units.rad)

    mask = aa.Mask2D.all_false(shape_native=(3, 3), pixel_scales=1.0)
    uv_wavelengths = np.array([[1.0 / (4.0 * arcsec_to_rad), 0.0]])
    data = np.array([10000.0 + 0.0j])
    noise_map = np.array([1.0 + 1.000009j])

    terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        [(uv_wavelengths, data, noise_map)],
        real_space_mask=mask,
        transformer_class=aa.TransformerDFT,
        phase_centre=(0.0, 1.0),
    )

    data_shifted = _phase_shifted(uv_wavelengths, data, (0.0, 1.0))

    data_term_shifted = float(
        np.sum(data_shifted.real**2.0 / noise_map.real**2.0)
        + np.sum(data_shifted.imag**2.0 / noise_map.imag**2.0)
    )

    assert data_term_shifted == pytest.approx(99998200.0243, rel=1.0e-10)
    assert terms.data_term == pytest.approx(data_term_shifted, rel=1.0e-12)

    # The dirty image is formed from the same shifted data.
    dataset_shifted = aa.Interferometer(
        data=aa.Visibilities(visibilities=data_shifted),
        noise_map=aa.VisibilitiesNoiseMap(visibilities=noise_map),
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask,
        transformer_class=aa.TransformerDFT,
    )
    operator_shifted = dataset_shifted.apply_sparse_operator(
        method="numpy"
    ).sparse_operator

    assert terms.data_term == pytest.approx(operator_shifted.data_term, rel=1.0e-12)
    np.testing.assert_allclose(
        aa.Array2D(values=terms.dirty_image_native, mask=mask).slim.array,
        operator_shifted.dirty_image,
        rtol=1.0e-12,
        atol=1.0e-12 * np.abs(operator_shifted.dirty_image).max(),
    )


def test__sparse_terms__add__transformer_class_name_mismatch_raises():
    with pytest.raises(aa.exc.InversionException, match="transformer_class_name"):
        _terms_with_provenance(
            transformer_class_name="TransformerNUFFT"
        ) + _terms_with_provenance(transformer_class_name="TransformerDFT")

    total = _terms_with_provenance(
        transformer_class_name="TransformerDFT"
    ) + _terms_with_provenance(transformer_class_name="TransformerDFT")

    assert total.transformer_class_name == "TransformerDFT"

    # Unrecorded on either side skips the check and carries the recorded value.
    unknown = _terms_with_provenance()

    assert (
        unknown + _terms_with_provenance(transformer_class_name="TransformerDFT")
    ).transformer_class_name == "TransformerDFT"
    assert (
        _terms_with_provenance(transformer_class_name="TransformerDFT") + unknown
    ).transformer_class_name == "TransformerDFT"


# ---------------------------------------------------------------------------------------------
# `oversample=q`: the fine precision-operator and dirty-image grids (Discussion #13, item 1).
# ---------------------------------------------------------------------------------------------


def _nufft_precision_operator_via_nufft_reference_from(
    noise_map_real, uv_wavelengths, shape_masked_pixels_2d, grid_radians_2d, chunk_size
):
    """
    The type-1 loop `nufft_precision_operator_via_nufft_from` ran inline before it was lifted
    into `_type1_real_grid_from`, copied verbatim, so the refactor can be pinned bit for bit.
    """
    import jax.numpy as jnp
    import nufftax

    y_shape, x_shape = (int(s) for s in shape_masked_pixels_2d)

    pixel_scale_radians = aa.util.inversion_interferometer._pixel_scale_radians_from(
        np.asarray(grid_radians_2d, dtype=np.float64)
    )

    # The MeasurementSet `v` is negated in the image frame (#735).
    x = 2.0 * np.pi * uv_wavelengths[:, 0] * pixel_scale_radians
    y = -2.0 * np.pi * uv_wavelengths[:, 1] * pixel_scale_radians

    w = 1.0 / (noise_map_real**2)

    n_modes = (2 * x_shape, 2 * y_shape)
    total_visibilities = int(x.shape[0])

    if chunk_size is None or chunk_size >= total_visibilities:
        chunk_size = total_visibilities

    real_modes = np.zeros((2 * y_shape, 2 * x_shape), dtype=np.float64)

    for k0 in range(0, total_visibilities, chunk_size):
        k1 = min(total_visibilities, k0 + chunk_size)

        f = nufftax.nufft2d1(
            jnp.asarray(-x[k0:k1]),
            jnp.asarray(y[k0:k1]),
            jnp.asarray(w[k0:k1], dtype=jnp.complex128),
            n_modes,
            1.0e-12,
            1,
        )

        real_modes += np.asarray(np.real(f), dtype=np.float64)

    operator = np.ascontiguousarray(np.fft.ifftshift(real_modes))

    operator[y_shape, :] = 0.0
    operator[:, x_shape] = 0.0

    return operator


def test__nufft_precision_operator_via_nufft__type1_core_refactor_is_bit_for_bit():
    pytest.importorskip("nufftax")

    for inputs in (_nufft_pin_inputs_7x7(), _nufft_pin_inputs_16x16()):
        for chunk_size in (None, 64):
            # The reference is the nufftax loop, so it pins the `use_jax=True` route.
            np.testing.assert_array_equal(
                aa.util.inversion_interferometer.nufft_precision_operator_via_nufft_from(
                    **inputs, chunk_size=chunk_size, use_jax=True
                ),
                _nufft_precision_operator_via_nufft_reference_from(
                    **inputs, chunk_size=chunk_size
                ),
            )


_OVERSAMPLE = 4


def _fine_terms_from(edges=(0, 60), oversample=_OVERSAMPLE, **kwargs):
    mask, uv_wavelengths, data, noise_map, _ = _streaming_inputs()

    terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_from(uv_wavelengths, data, noise_map, list(edges)),
        real_space_mask=mask,
        oversample=oversample,
        **kwargs,
    )

    return terms, mask, uv_wavelengths, data, noise_map


def _signed(index, length):
    """The signed lag of a wraparound-ordered index."""
    return index - length if index >= length // 2 else index


def test__sparse_terms_from_chunks__oversample__fine_operator_at_native_lags_is_the_operator():
    """
    Witness (i): the fine precision operator sampled every `q` fine pixels is the native
    operator `W~` within the masked extent, at the builder's own mixed tolerance.
    """
    pytest.importorskip("nufftax")

    terms, mask, *_ = _fine_terms_from()

    q = _OVERSAMPLE
    n_y, n_x = mask.shape_native
    pad = int(np.ceil(0.25 * max(n_y, n_x)))
    y_ext, x_ext = (int(s) for s in mask.shape_native_masked_pixels)

    assert terms.oversample == q
    assert terms.oversample_pad == 0.25
    assert terms.precision_operator_fine.shape == (
        2 * (n_y + pad) * q,
        2 * (n_x + pad) * q,
    )
    assert terms.precision_operator_fine.dtype == np.float64

    operator = terms.nufft_precision_operator

    for i in range(-(y_ext - 1), y_ext):
        for j in range(-(x_ext - 1), x_ext):
            assert terms.precision_operator_fine[i * q, j * q] == pytest.approx(
                operator[i, j], rel=1.0e-10, abs=1.0e-10 * abs(operator[0, 0])
            ), (i, j)


def test__sparse_terms_from_chunks__oversample__fine_operator_matches_brute_force_everywhere():
    """
    Every entry of the fine operator -- the 25 % lag pad and the Nyquist row and column, which
    are **not** zeroed (a spline reads across them) -- is `sum_k w_k cos(2 pi u_k . lag)`.
    """
    pytest.importorskip("nufftax")

    terms, mask, uv_wavelengths, _, noise_map = _fine_terms_from()

    fine = terms.precision_operator_fine
    n_rows, n_cols = fine.shape

    delta = mask.pixel_scales[0] * np.pi / 180.0 / 3600.0 / _OVERSAMPLE
    # The MeasurementSet `v` is negated in the image frame (#735).
    x = 2.0 * np.pi * uv_wavelengths[:, 0] * delta
    y = -2.0 * np.pi * uv_wavelengths[:, 1] * delta
    w = noise_map.real**-2.0

    rows = np.array([_signed(a, n_rows) for a in range(n_rows)])
    cols = np.array([_signed(b, n_cols) for b in range(n_cols)])

    brute = np.einsum(
        "k,abk->ab",
        w,
        np.cos(
            -cols[None, :, None] * x[None, None, :]
            + rows[:, None, None] * y[None, None, :]
        ),
    )

    np.testing.assert_allclose(fine, brute, rtol=1.0e-10, atol=1.0e-10 * brute[0, 0])

    assert np.abs(fine[n_rows // 2, :]).max() > 0.0
    assert np.abs(fine[:, n_cols // 2]).max() > 0.0


def _fine_index_of_native_centres(shape_native, q):
    """
    The fine-grid (row, column) indices of the native pixel centres: `dirty_image_fine` is
    centred with the origin at `[Ny q, Nx q]`, `y` decreasing down the rows.
    """
    n_y, n_x = shape_native

    rows = n_y * q - (n_y - 1) * q // 2 + q * np.arange(n_y)
    cols = n_x * q - (n_x - 1) * q // 2 + q * np.arange(n_x)

    return rows, cols


def test__sparse_terms_from_chunks__oversample__fine_dirty_image_at_native_centres_is_the_dirty_image():
    """
    Witness (ii): the fine dirty image sampled at the native pixel centres (grid points
    because `q` is even) is `dirty_image_native` on every unmasked pixel.
    """
    pytest.importorskip("nufftax")

    terms, mask, *_ = _fine_terms_from()

    q = _OVERSAMPLE
    n_y, n_x = mask.shape_native

    assert terms.dirty_image_fine.shape == (2 * n_y * q, 2 * n_x * q)
    assert terms.dirty_image_fine.dtype == np.float64

    rows, cols = _fine_index_of_native_centres(mask.shape_native, q)

    sampled = terms.dirty_image_fine[np.ix_(rows, cols)]
    unmasked = ~np.asarray(mask)

    np.testing.assert_allclose(
        sampled[unmasked],
        terms.dirty_image_native[unmasked],
        rtol=1.0e-10,
        atol=1.0e-10 * np.abs(terms.dirty_image_native).max(),
    )


def test__sparse_terms_from_chunks__oversample__fine_dirty_image_matches_brute_force_everywhere():
    pytest.importorskip("nufftax")

    terms, mask, uv_wavelengths, data, noise_map = _fine_terms_from()

    fine = terms.dirty_image_fine
    n_rows, n_cols = fine.shape

    delta = mask.pixel_scales[0] * np.pi / 180.0 / 3600.0 / _OVERSAMPLE

    y_pos = (n_rows // 2 - np.arange(n_rows)) * delta
    x_pos = (np.arange(n_cols) - n_cols // 2) * delta

    c = data.real * noise_map.real**-2.0 + 1j * data.imag * noise_map.imag**-2.0

    brute = np.real(
        np.einsum(
            "k,abk->ab",
            c,
            np.exp(
                2j
                * np.pi
                * (
                    uv_wavelengths[None, None, :, 0] * x_pos[None, :, None]
                    # The MeasurementSet `v` is negated in the image frame (#735).
                    - uv_wavelengths[None, None, :, 1] * y_pos[:, None, None]
                )
            ),
        )
    )

    np.testing.assert_allclose(
        fine, brute, rtol=1.0e-10, atol=1.0e-10 * np.abs(brute).max()
    )


def test__sparse_terms_from_chunks__oversample__chunked_matches_one_shot():
    pytest.importorskip("nufftax")

    one_shot, *_ = _fine_terms_from(edges=(0, 60))

    for edges in ((0, 30, 60), (0, 1, 17, 59, 60)):
        chunked, *_ = _fine_terms_from(edges=edges)

        for name in ("precision_operator_fine", "dirty_image_fine"):
            expected = getattr(one_shot, name)

            np.testing.assert_allclose(
                getattr(chunked, name),
                expected,
                rtol=1.0e-12,
                atol=1.0e-12 * np.abs(expected).max(),
                err_msg=name,
            )

        assert chunked.n_vis == 60


def test__sparse_terms_from_chunks__oversample__phase_centre_shifts_dirty_image_not_operator():
    """
    Witness (iv): a phase-centre shift moves the fine dirty image by exactly the shift and
    leaves the fine operator (baselines and weights only) bit-identical.
    """
    pytest.importorskip("nufftax")

    unshifted, mask, *_ = _fine_terms_from(edges=(0, 17, 60))

    # (y0, x0) = (+1, -2) native pixels of 0.5", i.e. (+4, -8) fine pixels at q = 4.
    shifted, *_ = _fine_terms_from(edges=(0, 17, 60), phase_centre=(0.5, -1.0))

    np.testing.assert_array_equal(
        shifted.precision_operator_fine, unshifted.precision_operator_fine
    )

    # D'(x) = D(x + x0): D'[a, b] = D[a - 4, b - 8] (y decreases down the rows).
    d_shift = shifted.dirty_image_fine
    d = unshifted.dirty_image_fine

    np.testing.assert_allclose(
        d_shift[4:, 8:],
        d[:-4, :-8],
        rtol=1.0e-10,
        atol=1.0e-10 * np.abs(d).max(),
    )

    assert not np.allclose(d_shift, d)


def test__sparse_terms_from_chunks__oversample__pool_noise_map_matches_pre_pooled_chunks():
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, _, _ = _streaming_inputs()

    noise_map = _asymmetric_noise_map(n_visibilities=60, fraction=0.02)

    edges = [0, 20, 40, 60]

    pooled = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_from(uv_wavelengths, data, noise_map, edges),
        real_space_mask=mask,
        pool_noise_map=True,
        oversample=2,
    )

    pre_pooled = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_from(
            uv_wavelengths,
            data,
            aa.util.inversion_interferometer.noise_map_pooled_from(noise_map),
            edges,
        ),
        real_space_mask=mask,
        oversample=2,
    )

    np.testing.assert_array_equal(
        pooled.precision_operator_fine, pre_pooled.precision_operator_fine
    )
    np.testing.assert_array_equal(pooled.dirty_image_fine, pre_pooled.dirty_image_fine)

    # Unequal sigmas still raise when not pooling, fine grids or not.
    with pytest.raises(aa.exc.DatasetException):
        aa.util.inversion_interferometer.sparse_terms_from_chunks(
            _chunks_from(uv_wavelengths, data, noise_map, edges),
            real_space_mask=mask,
            oversample=2,
        )


def test__sparse_terms_from_chunks__oversample__default_none_carries_no_fine_grids():
    pytest.importorskip("nufftax")

    terms, *_ = _fine_terms_from(oversample=None)

    assert terms.precision_operator_fine is None
    assert terms.dirty_image_fine is None
    assert terms.oversample is None
    assert terms.oversample_pad is None


@pytest.mark.parametrize("oversample", [3, 1, 0, -2, 2.0, True])
def test__sparse_terms_from_chunks__oversample__not_a_positive_even_integer__raises(
    oversample,
):
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, noise_map, _ = _streaming_inputs()

    with pytest.raises(ValueError, match="oversample"):
        aa.util.inversion_interferometer.sparse_terms_from_chunks(
            _chunks_from(uv_wavelengths, data, noise_map, [0, 60]),
            real_space_mask=mask,
            oversample=oversample,
        )


def test__sparse_terms_from_chunks__oversample__negative_pad__raises():
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, noise_map, _ = _streaming_inputs()

    with pytest.raises(ValueError, match="oversample_pad"):
        aa.util.inversion_interferometer.sparse_terms_from_chunks(
            _chunks_from(uv_wavelengths, data, noise_map, [0, 60]),
            real_space_mask=mask,
            oversample=2,
            oversample_pad=-0.1,
        )


def test__sparse_terms_from_chunks__oversample__dft_transformer__raises():
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, noise_map, _ = _streaming_inputs()

    with pytest.raises(aa.exc.InversionException, match="TransformerNUFFT"):
        aa.util.inversion_interferometer.sparse_terms_from_chunks(
            _chunks_from(uv_wavelengths, data, noise_map, [0, 60]),
            real_space_mask=mask,
            transformer_class=aa.TransformerDFT,
            oversample=2,
        )


def test__sparse_terms_from_chunks__oversample__logs_a_memory_estimate(caplog):
    pytest.importorskip("nufftax")

    with caplog.at_level(logging.INFO, logger=_IIU_LOGGER):
        _fine_terms_from(oversample=2)

    records = [r for r in caplog.records if "oversample" in r.getMessage()]

    assert len(records) == 1
    assert "MB" in records[0].getMessage()


def _fine_terms(value=1.0, oversample=2, oversample_pad=0.25, fine=True, **provenance):
    terms = _terms_with_provenance(value, **provenance)

    if not fine:
        return terms

    return dataclasses.replace(
        terms,
        precision_operator_fine=np.full((8, 8), value),
        dirty_image_fine=np.full((6, 6), value),
        oversample=oversample,
        oversample_pad=oversample_pad,
    )


def test__sparse_terms__add__sums_fine_grids_and_carries_oversample():
    total = _fine_terms(1.0) + _fine_terms(10.0)

    np.testing.assert_array_equal(total.precision_operator_fine, np.full((8, 8), 11.0))
    np.testing.assert_array_equal(total.dirty_image_fine, np.full((6, 6), 11.0))
    assert total.oversample == 2
    assert total.oversample_pad == 0.25

    assert sum([_fine_terms(1.0), _fine_terms(2.0)]).dirty_image_fine[0, 0] == 3.0


def test__sparse_terms__add__mismatched_oversample__raises():
    with pytest.raises(aa.exc.InversionException, match="oversample"):
        _fine_terms(oversample=2) + _fine_terms(oversample=4)

    with pytest.raises(aa.exc.InversionException, match="oversample_pad"):
        _fine_terms(oversample_pad=0.25) + _fine_terms(oversample_pad=0.5)


def test__sparse_terms__add__fine_grids_on_one_side_only__raises():
    with pytest.raises(aa.exc.InversionException, match="fine grids"):
        _fine_terms() + _fine_terms(fine=False)

    with pytest.raises(aa.exc.InversionException, match="fine grids"):
        _fine_terms(fine=False) + _fine_terms()

    # Neither side: unchanged behaviour.
    total = _fine_terms(fine=False) + _fine_terms(fine=False)

    assert total.precision_operator_fine is None
    assert total.oversample is None


def test__sparse_terms__add__fine_grid_shape_mismatch__raises():
    other = dataclasses.replace(
        _fine_terms(), precision_operator_fine=np.full((10, 10), 1.0)
    )

    with pytest.raises(ValueError, match="fine"):
        _fine_terms() + other


def test__interferometer__from_stream_and_apply_sparse_operator_from_chunks__pass_oversample_through():
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, noise_map, dataset = _streaming_inputs()

    chunks = _chunks_from(uv_wavelengths, data, noise_map, [0, 25, 60])

    reference, *_ = _fine_terms_from(edges=(0, 25, 60), oversample=2)

    streamed = aa.Interferometer.from_stream(chunks, real_space_mask=mask, oversample=2)

    from_chunks = dataset.apply_sparse_operator_from_chunks(chunks, oversample=2)

    for built in (streamed, from_chunks):
        assert built.sparse_terms.oversample == 2
        np.testing.assert_allclose(
            built.sparse_terms.precision_operator_fine,
            reference.precision_operator_fine,
            rtol=1.0e-12,
            atol=1.0e-12 * np.abs(reference.precision_operator_fine).max(),
        )
        np.testing.assert_allclose(
            built.sparse_terms.dirty_image_fine,
            reference.dirty_image_fine,
            rtol=1.0e-12,
            atol=1.0e-12 * np.abs(reference.dirty_image_fine).max(),
        )


def test__sparse_triplets_from__slim_weights_scale_vals_by_their_slim_row():
    """
    `slim_weights` (the interferometer primary beam) multiplies each triplet's value by the weight of its
    slim image pixel, giving the triplets of `diag(w) A`; `None` and ones leave the triplets bit-for-bit
    unchanged. Checked on both the NumPy and (when available) JAX branches.
    """
    mask = aa.Mask2D.circular(shape_native=(10, 10), pixel_scales=1.0, radius=3.5)

    grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=2)

    image_mesh_grid = aa.image_mesh.Overlay(shape=(4, 4)).image_plane_mesh_grid_from(
        mask=mask, adapt_data=None
    )
    interpolator = aa.mesh.Delaunay(pixels=16).interpolator_from(
        source_plane_data_grid=grid,
        source_plane_mesh_grid=image_mesh_grid,
    )
    mapper = aa.Mapper(interpolator=interpolator)

    weights = np.random.default_rng(seed=3).uniform(0.2, 1.0, size=mask.pixels_in_mask)

    xps = [np]

    try:
        import jax.numpy as jnp

        xps.append(jnp)
    except ModuleNotFoundError:
        pass

    for xp in xps:

        def triplets_from(slim_weights, return_rows_slim):
            return [
                np.asarray(array)
                for array in aa.util.mapper.sparse_triplets_from(
                    pix_indexes_for_sub=mapper.pix_indexes_for_sub_slim_index,
                    pix_weights_for_sub=mapper.pix_weights_for_sub_slim_index,
                    slim_index_for_sub=mapper.slim_index_for_sub_slim_index,
                    fft_index_for_masked_pixel=mask.extent_index_for_masked_pixel,
                    sub_fraction_slim=mapper.over_sampler.sub_fraction.array,
                    return_rows_slim=return_rows_slim,
                    slim_weights=slim_weights,
                    xp=xp,
                )
            ]

        rows_slim, cols, vals = triplets_from(None, return_rows_slim=True)

        _, cols_weighted, vals_weighted = triplets_from(weights, return_rows_slim=True)

        assert np.array_equal(cols_weighted, cols)
        np.testing.assert_allclose(
            vals_weighted, vals * weights[rows_slim], rtol=1.0e-15, atol=0.0
        )

        for return_rows_slim in (True, False):
            reference = triplets_from(None, return_rows_slim=return_rows_slim)
            ones = triplets_from(
                np.ones(mask.pixels_in_mask), return_rows_slim=return_rows_slim
            )

            for array, array_reference in zip(ones, reference):
                assert np.array_equal(array, array_reference)


def _offset_origin_point_source_chunks():
    """
    A unit point source at (y, x) = (1.0, -1.5) arcsec observed with unit noise, chunked, and
    the all-false (11, 11) mask of pixel scale 0.5" and origin (0.5, -0.5) it is imaged on.
    """
    mask = aa.Mask2D.all_false(
        shape_native=(11, 11), pixel_scales=0.5, origin=(0.5, -0.5)
    )

    rng = np.random.default_rng(seed=1)
    uv_wavelengths = rng.uniform(-3.0e4, 3.0e4, size=(400, 2))

    arcsec_to_rad = np.pi / 180.0 / 3600.0
    # MeasurementSet convention: V = exp(+2 pi i (u dRA + v dDec)), dRA = -x, dDec = y (#735).
    data = np.exp(
        -2.0j
        * np.pi
        * (
            uv_wavelengths[:, 0] * -1.5 * arcsec_to_rad
            - uv_wavelengths[:, 1] * 1.0 * arcsec_to_rad
        )
    )
    noise_map = np.ones(400) + 1j * np.ones(400)

    return mask, _chunks_from(uv_wavelengths, data, noise_map, [0, 150, 400])


def test__sparse_terms_from_chunks__offset_origin_mask__nufft_dirty_image_matches_dft():
    """
    PyAutoArray#707: re-centring on the source (`phase_centre=(1.0, -1.5)`) puts it at the sky
    position (0, 0), native pixel (6, 6) of the offset-origin mask, for the NUFFT as for the
    DFT; without the re-centring both peak at the source's own pixel (4, 3).
    """
    pytest.importorskip("nufftax")

    mask, chunks = _offset_origin_point_source_chunks()

    for phase_centre, peak in ((None, (4, 3)), ((1.0, -1.5), (6, 6))):
        dirty_images = {}

        for transformer_class in (aa.TransformerDFT, aa.TransformerNUFFT):
            terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
                chunks,
                real_space_mask=mask,
                transformer_class=transformer_class,
                phase_centre=phase_centre,
            )
            dirty_images[transformer_class.__name__] = terms.dirty_image_native

            assert (
                np.unravel_index(
                    np.argmax(terms.dirty_image_native), terms.dirty_image_native.shape
                )
                == peak
            )

        np.testing.assert_allclose(
            dirty_images["TransformerNUFFT"],
            dirty_images["TransformerDFT"],
            rtol=0.0,
            atol=1.0e-8,
        )


def test__sparse_terms_from_chunks__offset_origin_mask__fine_dirty_image_on_sky_grid():
    """
    `dirty_image_fine` is centred on the sky position (0, 0), so on a mask with origin
    `(y0, x0)` native pixel `(r, c)` sits `(-y0 q / pixel_scale, +x0 q / pixel_scale)` fine
    pixels further along than on a zero-origin mask, where it equals `dirty_image_native`.
    """
    pytest.importorskip("nufftax")

    mask, chunks = _offset_origin_point_source_chunks()
    q = 2

    terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        chunks, real_space_mask=mask, oversample=q
    )

    n_y, n_x = mask.shape_native
    shift_y = int(round(-mask.origin[0] * q / mask.pixel_scales[0]))
    shift_x = int(round(mask.origin[1] * q / mask.pixel_scales[1]))

    rows = n_y * q - (n_y - 1) * q // 2 + np.arange(n_y) * q + shift_y
    cols = n_x * q - (n_x - 1) * q // 2 + np.arange(n_x) * q + shift_x

    np.testing.assert_allclose(
        terms.dirty_image_fine[np.ix_(rows, cols)],
        terms.dirty_image_native,
        rtol=0.0,
        atol=1.0e-8 * np.abs(terms.dirty_image_native).max(),
    )


def test__mask_fingerprint_from__tells_apart_masked_pixels_not_geometry():
    fingerprint_from = aa.util.inversion_interferometer.mask_fingerprint_from

    mask = aa.Mask2D.all_false(shape_native=(5, 5), pixel_scales=0.5)
    mask_moved = aa.Mask2D.all_false(
        shape_native=(5, 5), pixel_scales=1.0, origin=(0.5, 0.5)
    )

    centre_masked = np.zeros((5, 5), dtype=bool)
    centre_masked[2, 2] = True
    mask_centre = aa.Mask2D(mask=centre_masked, pixel_scales=0.5)

    assert len(fingerprint_from(mask)) == 16
    assert fingerprint_from(mask) == fingerprint_from(mask_moved)
    assert fingerprint_from(mask) != fingerprint_from(mask_centre)
    assert fingerprint_from(mask) != fingerprint_from(
        aa.Mask2D.all_false(shape_native=(25, 1), pixel_scales=0.5)
    )


def test__sparse_terms__add__mask_fingerprint_mismatch_raises():
    with pytest.raises(aa.exc.InversionException, match="mask_fingerprint"):
        _terms_with_provenance(mask_fingerprint="0" * 16) + _terms_with_provenance(
            mask_fingerprint="1" * 16
        )

    total = _terms_with_provenance() + _terms_with_provenance(mask_fingerprint="a" * 16)

    assert total.mask_fingerprint == "a" * 16


def test__sparse_terms_from_chunks__masks_differing_in_masked_pixels__cannot_be_summed():
    """
    Two channels imaged on masks of the same `shape_native`, `pixel_scales` and `origin` but
    with the centre pixel masked in one record different mask fingerprints, so their terms
    cannot be summed (PyAutoArray#707).
    """
    pytest.importorskip("nufftax")

    mask, uv_wavelengths, data, noise_map, _ = _streaming_inputs(n_visibilities=20)

    mask_values = np.asarray(mask).copy()
    mask_values[5, 5] = True
    mask_centre = aa.Mask2D(
        mask=mask_values, pixel_scales=mask.pixel_scales, origin=mask.origin
    )

    terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_from(uv_wavelengths, data, noise_map, [0, 20]),
        real_space_mask=mask,
    )
    terms_centre = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_from(uv_wavelengths, data, noise_map, [0, 20]),
        real_space_mask=mask_centre,
    )

    assert terms.mask_fingerprint == (
        aa.util.inversion_interferometer.mask_fingerprint_from(mask)
    )
    assert terms.shape_native == terms_centre.shape_native
    assert terms.origin == terms_centre.origin

    with pytest.raises(aa.exc.InversionException, match="mask_fingerprint"):
        terms + terms_centre
