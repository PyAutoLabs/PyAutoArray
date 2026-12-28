import importlib.util
import os
import subprocess
import sys
import textwrap

import autoarray as aa

from autoarray.inversion.inversion.imaging.inversion_imaging_util import (
    ImagingSparseOperator,
)
from autoarray.inversion.inversion.imaging.sparse import (
    InversionImagingSparse,
)

from autoarray import exc

import numpy as np
import pytest
from pathlib import Path

directory = Path(__file__).resolve().parent


def test__operated_mapping_matrix_property(psf_3x3, rectangular_mapper_7x7_3x3):

    inversion = aa.m.MockInversionImaging(
        mask=rectangular_mapper_7x7_3x3.mask,
        psf=psf_3x3,
        linear_obj_list=[rectangular_mapper_7x7_3x3],
    )

    assert inversion.operated_mapping_matrix_list[0][0, 0] == pytest.approx(
        1.61999997, 1e-4
    )
    assert inversion.operated_mapping_matrix[0, 0] == pytest.approx(1.61999997408, 1e-4)

    mask = aa.Mask2D(
        [
            [True, True, True, True],
            [True, False, False, True],
            [True, True, True, True],
        ],
        pixel_scales=1.0,
    )
    psf = aa.m.MockPSF(operated_mapping_matrix=np.ones((2, 2)))

    inversion = aa.m.MockInversionImaging(
        mask=mask,
        psf=psf,
        linear_obj_list=[rectangular_mapper_7x7_3x3, rectangular_mapper_7x7_3x3],
    )

    operated_mapping_matrix_0 = np.array([[1.0, 1.0], [1.0, 1.0]])
    operated_mapping_matrix_1 = np.array([[1.0, 1.0], [1.0, 1.0]])
    operated_mapping_matrix = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])

    assert inversion.operated_mapping_matrix_list[0] == pytest.approx(
        operated_mapping_matrix_0, 1.0e-4
    )
    assert inversion.operated_mapping_matrix_list[1] == pytest.approx(
        operated_mapping_matrix_1, 1.0e-4
    )
    assert inversion.operated_mapping_matrix == pytest.approx(
        operated_mapping_matrix, 1.0e-4
    )


def test__operated_mapping_matrix_property__with_operated_mapping_matrix_override(
    psf_3x3, rectangular_mapper_7x7_3x3
):
    psf = aa.m.MockPSF(operated_mapping_matrix=np.ones((2, 2)))

    operated_mapping_matrix_override = np.array([[1.0, 2.0], [3.0, 4.0]])

    linear_obj = aa.m.MockLinearObjFuncList(
        mapping_matrix=None,
        operated_mapping_matrix_override=operated_mapping_matrix_override,
    )

    inversion = aa.m.MockInversionImaging(
        mask=rectangular_mapper_7x7_3x3.mask,
        psf=psf,
        linear_obj_list=[rectangular_mapper_7x7_3x3, linear_obj],
    )

    operated_mapping_matrix_0 = np.array([[1.0, 1.0], [1.0, 1.0]])
    operated_mapping_matrix = np.array([[1.0, 1.0, 1.0, 2.0], [1.0, 1.0, 3.0, 4.0]])

    assert inversion.operated_mapping_matrix_list[0] == pytest.approx(
        operated_mapping_matrix_0, 1.0e-4
    )
    assert inversion.operated_mapping_matrix_list[1] == pytest.approx(
        operated_mapping_matrix_override, 1.0e-4
    )
    assert inversion.operated_mapping_matrix == pytest.approx(
        operated_mapping_matrix, 1.0e-4
    )


def test__curvature_matrix(rectangular_mapper_7x7_3x3):
    noise_map = np.ones(2)
    psf = aa.m.MockPSF(operated_mapping_matrix=np.ones((2, 10)))

    operated_mapping_matrix_override = np.array([[1.0, 2.0], [3.0, 4.0]])

    linear_obj = aa.m.MockLinearObjFuncList(
        parameters=1,
        mapping_matrix=None,
        operated_mapping_matrix_override=operated_mapping_matrix_override,
        regularization=None,
    )

    dataset = aa.DatasetInterface(
        data=aa.Array2D.ones(shape_native=(2, 10), pixel_scales=1.0),
        noise_map=noise_map,
        psf=psf,
    )

    inversion = aa.InversionImagingMapping(
        dataset=dataset,
        linear_obj_list=[linear_obj, rectangular_mapper_7x7_3x3],
        settings=aa.Settings(no_regularization_add_to_curvature_diag_value=False),
    )

    assert inversion.curvature_matrix[0:2, 0:2] == pytest.approx(
        np.array([[10.0, 14.0], [14.0, 20.0]]), 1.0e-4
    )

    assert inversion.curvature_matrix[0, 0] - 10.0 < 1.0e-12
    assert inversion.curvature_matrix[3, 3] - 2.0 < 1.0e-12

    inversion = aa.InversionImagingMapping(
        dataset=dataset,
        linear_obj_list=[linear_obj, rectangular_mapper_7x7_3x3],
        settings=aa.Settings(no_regularization_add_to_curvature_diag_value=True),
    )

    assert inversion.curvature_matrix[0, 0] - 10.0 > 0.0
    assert inversion.curvature_matrix[3, 3] - 2.0 < 1.0e-12


def test__mapping_matrix_over_sampled__delta_kernel_bins_to_mapping_matrix(
    rectangular_mapper_7x7_3x3,
):
    # Binning the sub-resolution mapping matrix rows by the mean of each sub-block
    # must reproduce the regular (sub_fraction folded) mapping matrix exactly.
    mapper = rectangular_mapper_7x7_3x3
    s = 2

    mapping_matrix = np.array(mapper.mapping_matrix)
    mapping_matrix_sub = np.array(mapper.mapping_matrix_over_sampled)

    assert mapping_matrix_sub.shape == (
        mapper.mask.pixels_in_mask * s**2,
        mapping_matrix.shape[1],
    )

    binned = mapping_matrix_sub.reshape(
        mapper.mask.pixels_in_mask, s**2, mapping_matrix.shape[1]
    ).mean(axis=1)

    assert binned == pytest.approx(mapping_matrix, abs=1.0e-14)


@pytest.mark.parametrize("sub_size_first, sub_size_rest", [(2, 4), (4, 2)])
def test__mapping_matrix_over_sampled__adaptive_sub_size__one_row_per_sub_pixel(
    mask_2d_7x7, sub_size_first, sub_size_rest
):
    # The first pixel's sub-size is not the sub-size of every pixel: an adaptive over
    # sampling gives one row per sub-pixel, and the mean of each pixel's (ragged) rows
    # is the regular mapping matrix.
    sub_size = np.full(mask_2d_7x7.pixels_in_mask, sub_size_rest)
    sub_size[0] = sub_size_first

    grid = aa.Grid2D.from_mask(
        mask=mask_2d_7x7,
        over_sample_size=aa.Array2D(values=sub_size, mask=mask_2d_7x7),
    )

    interpolator = aa.mesh.RectangularUniform(shape=(3, 3)).interpolator_from(
        source_plane_data_grid=grid,
        source_plane_mesh_grid=None,
    )
    mapper = aa.Mapper(interpolator=interpolator)

    mapping_matrix_sub = np.array(mapper.mapping_matrix_over_sampled)

    assert mapping_matrix_sub.shape == (np.sum(sub_size**2), 9)

    binned = np.array(
        [
            rows.mean(axis=0)
            for rows in np.split(mapping_matrix_sub, np.cumsum(sub_size**2)[:-1])
        ]
    )

    assert binned == pytest.approx(np.array(mapper.mapping_matrix), abs=1.0e-14)


def _oversampled_psf_for(mask, s, kernel_n=5, sigma_frac=0.4):
    ps = mask.pixel_scales[0]
    c = (np.arange(kernel_n) - (kernel_n - 1) / 2.0) * (ps / s)
    yy, xx = np.meshgrid(-c, c, indexing="ij")
    kernel = np.exp(-0.5 * (yy**2 + xx**2) / (sigma_frac * ps) ** 2)
    kernel = kernel / kernel.sum()
    kernel = aa.Array2D.no_mask(values=kernel, pixel_scales=ps / s)
    return aa.Convolver(kernel=kernel, convolve_over_sample_size=s)


def test__operated_mapping_matrix__oversampled_psf__matches_brute_force(
    rectangular_mapper_7x7_3x3,
):
    # End-to-end mapping-formalism check: the oversampled operated mapping matrix
    # equals an independent brute-force fine-raster convolution + mean bin-down of
    # the sub-resolution mapping matrix (implemented with plain loops, not the
    # Convolver's own indexing).
    from scipy.signal import convolve as scipy_convolve

    mapper = rectangular_mapper_7x7_3x3
    mask = mapper.mask
    s = 2

    psf = _oversampled_psf_for(mask=mask, s=s)

    inversion = aa.m.MockInversionImaging(
        mask=mask, psf=psf, linear_obj_list=[mapper]
    )

    operated = np.array(inversion.operated_mapping_matrix_list[0])

    mapping_matrix_sub = np.array(mapper.mapping_matrix_over_sampled)
    n_src = mapping_matrix_sub.shape[1]

    mask_arr = np.array(mask)
    ny, nx = mask_arr.shape
    ys, xs = np.where(~mask_arr)

    native = np.zeros((ny * s, nx * s, n_src))
    k = 0
    for yi, xi in zip(ys, xs):
        for iy in range(s):
            for ix in range(s):
                native[yi * s + iy, xi * s + ix, :] = mapping_matrix_sub[k]
                k += 1

    kernel_fine = np.array(psf.kernel.native)
    convolved = np.zeros_like(native)
    for j in range(n_src):
        convolved[:, :, j] = scipy_convolve(
            native[:, :, j], kernel_fine, mode="same"
        )

    brute = convolved.reshape(ny, s, nx, s, n_src).mean(axis=(1, 3))[~mask_arr]

    assert operated == pytest.approx(brute, abs=1.0e-12)


def test__oversampled_psf__linear_func_and_preload_guards(
    rectangular_mapper_7x7_3x3,
):
    mapper = rectangular_mapper_7x7_3x3
    mask = mapper.mask

    psf = _oversampled_psf_for(mask=mask, s=2)

    linear_obj = aa.m.MockLinearObjFuncList(
        parameters=1, grid=None, mapping_matrix=np.ones((9, 1))
    )

    inversion = aa.m.MockInversionImaging(
        mask=mask, psf=psf, linear_obj_list=[linear_obj]
    )

    # Linear function objects are image-resolution; the oversampled path raises.
    with pytest.raises(exc.InversionException):
        inversion.operated_mapping_matrix_list

    inversion = aa.m.MockInversionImaging(
        mask=mask, psf=psf, linear_obj_list=[mapper]
    )

    # The kernel-native preload fast path raises too.
    with pytest.raises(exc.InversionException):
        inversion.data_linear_func_matrix_dict


def test__mapping_matrix_over_sampled_for__kxs__full_bin_reproduces_mapping_matrix(
    rectangular_mapper_7x7_3x3,
):
    # By linearity, the k x s matrix mean-binned s^2 -> 1 must equal the regular
    # (sub_fraction folded) mapping matrix exactly: the fold of the folds is the
    # full fold. The fixture's over sampler is uniform size 2, so s=1 puts k=2
    # (adaptive-free k x s) and s=2 puts k=1 (the 2b identity).
    mapper = rectangular_mapper_7x7_3x3
    mapping_matrix = np.array(mapper.mapping_matrix)
    n_pix = mapper.mask.pixels_in_mask

    # k=1 (s equals the evaluation size): identical to the 2b property.
    m_s2 = np.array(mapper.mapping_matrix_over_sampled_for(convolve_over_sample_size=2))
    assert m_s2 == pytest.approx(np.array(mapper.mapping_matrix_over_sampled), abs=0)

    # k=2 (s=1): one row per image pixel — must equal mapping_matrix exactly.
    m_s1 = np.array(mapper.mapping_matrix_over_sampled_for(convolve_over_sample_size=1))
    assert m_s1.shape == mapping_matrix.shape
    assert m_s1 == pytest.approx(mapping_matrix, abs=1.0e-14)

    # s=2 rows mean-binned to image resolution also reproduce mapping_matrix.
    binned = m_s2.reshape(n_pix, 4, mapping_matrix.shape[1]).mean(axis=1)
    assert binned == pytest.approx(mapping_matrix, abs=1.0e-14)


def test__operated_mapping_matrix_list__psf_convolution_performed_once_per_linear_obj(
    masked_imaging_7x7, delaunay_mapper_9_3x3, monkeypatch
):
    # The dense (mapping) route reaches `operated_mapping_matrix_list` from the
    # curvature matrix / data vector (via `operated_mapping_matrix`) and again from
    # `mapped_reconstructed_data_dict`. It must be cached so the PSF convolution of
    # each linear object's mapping matrix happens once per inversion.
    calls = []

    convolved_mapping_matrix_from = aa.Convolver.convolved_mapping_matrix_from

    def counted(self, *args, **kwargs):
        calls.append(1)
        return convolved_mapping_matrix_from(self, *args, **kwargs)

    monkeypatch.setattr(aa.Convolver, "convolved_mapping_matrix_from", counted)

    inversion = aa.Inversion(
        dataset=masked_imaging_7x7,
        linear_obj_list=[delaunay_mapper_9_3x3],
    )

    assert isinstance(inversion, aa.InversionImagingMapping)

    inversion.log_det_curvature_reg_matrix_term
    inversion.reconstruction
    inversion.mapped_reconstructed_operated_data
    inversion.mapped_reconstructed_data

    assert len(calls) == 1


requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="the imaging sparse operator is built with jax",
)


def _profile_subtracted_data_from(masked_imaging):
    """
    The data of `masked_imaging` with a PSF-blurred smooth "regular light profile" subtracted, as a fit with
    an ordinary lens light profile and a pixelized source hands to its inversion.
    """
    grid = masked_imaging.grids.lp.array
    profile = aa.Array2D(
        values=5.0 * np.exp(-(grid[:, 0] ** 2 + grid[:, 1] ** 2) / 0.5),
        mask=masked_imaging.mask,
    )
    with pytest.warns(UserWarning, match="No blurring_image provided"):
        blurred = masked_imaging.psf.convolved_image_from(
            image=profile, blurring_image=None
        )
    return masked_imaging.data - blurred


def _sparse_vs_dense_terms_from(inversion, data, noise_map, mapper):
    """
    The data vector D, chi-squared and log evidence of `inversion`, the quantities the sparse and dense
    inversions must agree on.
    """
    from autoarray.fit import fit_util

    model = np.asarray(inversion.mapped_reconstructed_operated_data_dict[mapper].array)
    chi_squared = float(np.sum(((np.asarray(data) - model) / noise_map) ** 2))
    noise_normalization = float(np.sum(np.log(2.0 * np.pi * noise_map**2)))
    log_evidence = fit_util.log_evidence_from(
        chi_squared=chi_squared,
        regularization_term=float(inversion.regularization_term),
        log_curvature_regularization_term=float(
            inversion.log_det_curvature_reg_matrix_term
        ),
        log_regularization_term=float(inversion.log_det_regularization_matrix_term),
        noise_normalization=noise_normalization,
    )
    return np.asarray(inversion.data_vector), chi_squared, log_evidence


def test__psf_weighted_data_via_slim__matches_native_weight_map_path(
    masked_imaging_7x7,
):
    """
    The gather-only `psf_weighted_data_via_slim_from` equals `psf_weighted_data_from` applied to the native
    weight map `data / noise**2` with zeros at masked pixels.
    """
    from autoarray.inversion.inversion.imaging import inversion_imaging_util

    mask = masked_imaging_7x7.mask
    native_for_slim = mask.derive_indexes.native_for_slim
    kernel = np.asarray(masked_imaging_7x7.psf.kernel.native.array)

    data = np.asarray(_profile_subtracted_data_from(masked_imaging_7x7).array)
    noise_map = np.asarray(masked_imaging_7x7.noise_map.array)

    weight_map_native = np.zeros(mask.shape_native)
    weight_map_native[native_for_slim[:, 0], native_for_slim[:, 1]] = (
        data / noise_map**2
    )

    expected = inversion_imaging_util.psf_weighted_data_from(
        weight_map_native=weight_map_native,
        kernel_native=kernel,
        native_index_for_slim_index=native_for_slim,
    )

    neighbour_indexes = (
        inversion_imaging_util.psf_weighted_data_neighbour_indexes_from(
            native_index_for_slim_index=native_for_slim,
            shape_native=mask.shape_native,
            kernel_shape_native=kernel.shape,
        )
    )

    assert inversion_imaging_util.psf_weighted_data_via_slim_from(
        data=data,
        noise_map=noise_map,
        kernel_native=kernel,
        neighbour_indexes=neighbour_indexes,
    ) == pytest.approx(expected, rel=1.0e-14, abs=1.0e-14)


@requires_jax
@pytest.mark.parametrize("subtract_profile", [True, False])
def test__sparse__profile_subtracted_data__matches_mapping_inversion(
    masked_imaging_7x7, delaunay_mapper_9_3x3, subtract_profile
):
    """
    PyAutoArray#680: the sparse operator is built once from the ORIGINAL image, but a fit with a regular
    light profile hands the inversion the profile-subtracted data. The sparse data vector must be formed
    from that subtracted data, so the sparse and dense inversions agree on D, chi-squared and log evidence.
    The `subtract_profile=False` leg is the all-linear control, which agreed before the fix too.
    """
    mapper = delaunay_mapper_9_3x3
    settings = aa.Settings(use_positive_only_solver=False)

    data = (
        _profile_subtracted_data_from(masked_imaging_7x7)
        if subtract_profile
        else masked_imaging_7x7.data
    )
    noise_map = np.asarray(masked_imaging_7x7.noise_map.array)

    sparse_operator = masked_imaging_7x7.apply_sparse_operator().sparse_operator

    inversion_sparse = aa.Inversion(
        dataset=aa.DatasetInterface(
            data=data,
            noise_map=masked_imaging_7x7.noise_map,
            grids=masked_imaging_7x7.grids,
            psf=masked_imaging_7x7.psf,
            sparse_operator=sparse_operator,
        ),
        linear_obj_list=[mapper],
        settings=settings,
    )
    inversion_mapping = aa.Inversion(
        dataset=aa.DatasetInterface(
            data=data,
            noise_map=masked_imaging_7x7.noise_map,
            grids=masked_imaging_7x7.grids,
            psf=masked_imaging_7x7.psf,
        ),
        linear_obj_list=[mapper],
        settings=settings,
    )

    assert isinstance(inversion_sparse, InversionImagingSparse)
    assert isinstance(inversion_mapping, aa.InversionImagingMapping)

    d_sparse, chi_squared_sparse, log_evidence_sparse = _sparse_vs_dense_terms_from(
        inversion_sparse, data.array, noise_map, mapper
    )
    d_mapping, chi_squared_mapping, log_evidence_mapping = _sparse_vs_dense_terms_from(
        inversion_mapping, data.array, noise_map, mapper
    )

    assert np.max(np.abs(d_sparse - d_mapping)) <= 1.0e-10 * np.max(np.abs(d_mapping))
    assert chi_squared_sparse == pytest.approx(chi_squared_mapping, rel=1.0e-10)
    assert log_evidence_sparse == pytest.approx(log_evidence_mapping, rel=1.0e-10)


@requires_jax
def test__sparse__profile_subtracted_data__matches_mapping_inversion__jax_jit(
    masked_imaging_7x7, delaunay_mapper_9_3x3
):
    """
    The JAX path of PyAutoArray#680, eager and under `jax.jit` with the subtracted data traced, as a
    production fit computes it.
    """
    import jax

    jax.config.update("jax_enable_x64", True)

    import jax.numpy as jnp

    mapper = delaunay_mapper_9_3x3
    mapper_jax = type(mapper)(
        interpolator=mapper.interpolator,
        regularization=mapper.regularization,
        image_plane_mesh_grid=mapper.image_plane_mesh_grid,
        xp=jnp,
    )
    settings = aa.Settings(use_positive_only_solver=False)

    data = _profile_subtracted_data_from(masked_imaging_7x7)
    mask = masked_imaging_7x7.mask
    sparse_operator = masked_imaging_7x7.apply_sparse_operator().sparse_operator

    def data_vector_from(data_values):
        inversion = aa.Inversion(
            dataset=aa.DatasetInterface(
                data=aa.Array2D(values=data_values, mask=mask),
                noise_map=masked_imaging_7x7.noise_map,
                grids=masked_imaging_7x7.grids,
                psf=masked_imaging_7x7.psf,
                sparse_operator=sparse_operator,
            ),
            linear_obj_list=[mapper_jax],
            settings=settings,
            xp=jnp,
        )
        return inversion.data_vector

    inversion_mapping = aa.Inversion(
        dataset=aa.DatasetInterface(
            data=data,
            noise_map=masked_imaging_7x7.noise_map,
            grids=masked_imaging_7x7.grids,
            psf=masked_imaging_7x7.psf,
        ),
        linear_obj_list=[mapper],
        settings=settings,
    )
    d_mapping = np.asarray(inversion_mapping.data_vector)

    data_values = jnp.asarray(data.array)

    for d_sparse in (
        np.asarray(data_vector_from(data_values)),
        np.asarray(jax.jit(data_vector_from)(data_values)),
    ):
        assert np.max(np.abs(d_sparse - d_mapping)) <= 1.0e-10 * np.max(
            np.abs(d_mapping)
        )


@requires_jax
@pytest.mark.parametrize("total_mappers", [1, 2])
@pytest.mark.parametrize("with_linear_func", [False, True])
def test__sparse__several_mappers__matches_mapping_inversion__jax(
    masked_imaging_7x7,
    delaunay_mapper_9_3x3,
    rectangular_mapper_7x7_3x3,
    total_mappers,
    with_linear_func,
):
    """
    One and two mappers, with and without a linear function list, give the terms of the dense inversion with JAX,
    eagerly and under `jax.jit`.
    """
    import jax

    jax.config.update("jax_enable_x64", True)

    import jax.numpy as jnp

    settings = aa.Settings(use_positive_only_solver=False)
    mask = masked_imaging_7x7.mask
    sparse_operator = masked_imaging_7x7.apply_sparse_operator().sparse_operator

    matrix = np.random.default_rng(seed=1).normal(size=(mask.pixels_in_mask, 2))

    def terms_from(data_values, xp, sparse_operator):
        linear_obj_list = [
            type(mapper)(
                interpolator=mapper.interpolator,
                regularization=aa.reg.Constant(coefficient=coefficient),
                image_plane_mesh_grid=mapper.image_plane_mesh_grid,
                xp=xp,
            )
            for mapper, coefficient in (
                (delaunay_mapper_9_3x3, 1.0),
                (rectangular_mapper_7x7_3x3, 2.0),
            )[:total_mappers]
        ]
        if with_linear_func:
            linear_obj_list.append(
                aa.m.MockLinearObjFuncList(
                    parameters=2,
                    mapping_matrix=matrix,
                    operated_mapping_matrix_override=matrix,
                )
            )
        inversion = aa.Inversion(
            dataset=aa.DatasetInterface(
                data=aa.Array2D(values=data_values, mask=mask),
                noise_map=masked_imaging_7x7.noise_map,
                grids=masked_imaging_7x7.grids,
                psf=masked_imaging_7x7.psf,
                sparse_operator=sparse_operator,
            ),
            linear_obj_list=linear_obj_list,
            settings=settings,
            xp=xp,
        )
        if sparse_operator is not None:
            assert isinstance(inversion, InversionImagingSparse)

        model_data = sum(
            model_data.array
            for model_data in inversion.mapped_reconstructed_operated_data_dict.values()
        )
        chi_squared = (
            ((data_values - model_data) / masked_imaging_7x7.noise_map.array) ** 2
        ).sum()

        return (
            inversion.curvature_matrix,
            inversion.data_vector,
            chi_squared,
            inversion.regularization_term
            + inversion.log_det_curvature_reg_matrix_term
            - inversion.log_det_regularization_matrix_term,
        )

    data_values = np.array(masked_imaging_7x7.data.array)
    data_values += np.linspace(0.0, 1.0, data_values.size)

    expected = terms_from(data_values, xp=np, sparse_operator=None)

    def sparse_terms_from(data_values):
        return terms_from(data_values, xp=jnp, sparse_operator=sparse_operator)

    for terms in (
        sparse_terms_from(jnp.asarray(data_values)),
        jax.jit(sparse_terms_from)(jnp.asarray(data_values)),
    ):
        for value, reference in zip(terms, expected):
            reference = np.asarray(reference)
            np.testing.assert_allclose(
                np.asarray(value),
                reference,
                rtol=1.0e-6,
                atol=1.0e-10 * np.abs(reference).max(),
            )


def _mapper_with_invalid_slots_from(mapper):
    """
    Returns a copy of `mapper` whose stencil table carries every kind of entry
    `mapping_matrix_from` drops, all with non-zero weights:

    - an unused slot (slot >= pix_sizes) padded with index -1 (odd sub-pixels of a Delaunay row);
    - a negative index inside a used slot (even sub-pixels, whose pix_size is bumped over a -1 slot);
    - an extra unused slot holding a real source pixel index (every sub-pixel).

    The dense mapping matrix is unchanged by these entries, so a correct sparse path must be too.
    """
    pix_indexes = np.asarray(mapper.pix_indexes_for_sub_slim_index)
    pix_weights = np.asarray(mapper.pix_weights_for_sub_slim_index, dtype=float)
    pix_sizes = np.asarray(mapper.pix_sizes_for_sub_slim_index).copy()

    M_sub, P = pix_indexes.shape

    unused = np.arange(P)[None, :] >= pix_sizes[:, None]

    assert unused.any()
    assert (pix_indexes[unused] == -1).all()

    pix_weights = np.where(unused, 0.7, pix_weights)

    bump = (np.arange(M_sub) % 2 == 0) & (pix_sizes < P)
    pix_sizes[bump] += 1

    pix_indexes = np.concatenate(
        [pix_indexes, (np.arange(M_sub) % mapper.params)[:, None]], axis=1
    )
    pix_weights = np.concatenate([pix_weights, np.full((M_sub, 1), 0.9)], axis=1)

    class MapperWithInvalidSlots(type(mapper)):
        @property
        def pix_indexes_for_sub_slim_index(self):
            return pix_indexes

        @property
        def pix_weights_for_sub_slim_index(self):
            return pix_weights

        @property
        def pix_sizes_for_sub_slim_index(self):
            return pix_sizes

    corrupted = MapperWithInvalidSlots(
        interpolator=mapper.interpolator,
        regularization=mapper.regularization,
        image_plane_mesh_grid=mapper.image_plane_mesh_grid,
    )

    assert (corrupted.pix_indexes_for_sub_slim_index < 0).any()
    assert np.allclose(corrupted.mapping_matrix, mapper.mapping_matrix)

    return corrupted


@requires_jax
@pytest.mark.filterwarnings("error:No blurring_image provided")
def test__sparse__mapper_with_invalid_stencil_slots__matches_mapping_inversion(
    masked_imaging_7x7, delaunay_mapper_9_3x3
):
    mapper = _mapper_with_invalid_slots_from(delaunay_mapper_9_3x3)

    settings = aa.Settings(use_positive_only_solver=False)

    inversion_sparse = aa.Inversion(
        dataset=masked_imaging_7x7.apply_sparse_operator(),
        linear_obj_list=[mapper],
        settings=settings,
    )
    inversion_mapping = aa.Inversion(
        dataset=masked_imaging_7x7,
        linear_obj_list=[mapper],
        settings=settings,
    )

    assert isinstance(inversion_sparse, InversionImagingSparse)

    assert np.asarray(inversion_sparse.data_vector) == pytest.approx(
        np.asarray(inversion_mapping.data_vector), 1.0e-6
    )
    assert np.asarray(inversion_sparse.curvature_matrix) == pytest.approx(
        np.asarray(inversion_mapping.curvature_matrix), 1.0e-6
    )

    reconstruction = np.asarray(inversion_sparse.reconstruction)

    assert reconstruction == pytest.approx(
        np.asarray(inversion_mapping.reconstruction), 1.0e-4
    )

    mapped = np.asarray(inversion_sparse.mapped_reconstructed_data_dict[mapper].array)

    assert mapped == pytest.approx(
        np.asarray(mapper.mapping_matrix) @ reconstruction, 1.0e-8
    )
    assert mapped == pytest.approx(
        np.asarray(inversion_mapping.mapped_reconstructed_data_dict[mapper].array),
        1.0e-4,
    )
    assert np.asarray(
        inversion_sparse.mapped_reconstructed_operated_data_dict[mapper].array
    ) == pytest.approx(
        np.asarray(
            inversion_mapping.mapped_reconstructed_operated_data_dict[mapper].array
        ),
        1.0e-4,
    )


@requires_jax
def test__sparse__mapper_with_invalid_stencil_slots__matches_mapping_inversion__jax(
    masked_imaging_7x7, delaunay_mapper_9_3x3
):
    import jax

    jax.config.update("jax_enable_x64", True)

    import jax.numpy as jnp

    mapper = _mapper_with_invalid_slots_from(delaunay_mapper_9_3x3)
    mapper_jax = type(mapper)(
        interpolator=mapper.interpolator,
        regularization=mapper.regularization,
        image_plane_mesh_grid=mapper.image_plane_mesh_grid,
        xp=jnp,
    )

    settings = aa.Settings(use_positive_only_solver=False)

    inversion_sparse = aa.Inversion(
        dataset=masked_imaging_7x7.apply_sparse_operator(),
        linear_obj_list=[mapper_jax],
        settings=settings,
        xp=jnp,
    )
    inversion_mapping = aa.Inversion(
        dataset=masked_imaging_7x7,
        linear_obj_list=[mapper],
        settings=settings,
    )

    assert isinstance(inversion_sparse, InversionImagingSparse)

    assert np.asarray(inversion_sparse.data_vector) == pytest.approx(
        np.asarray(inversion_mapping.data_vector), 1.0e-6
    )
    assert np.asarray(inversion_sparse.curvature_matrix) == pytest.approx(
        np.asarray(inversion_mapping.curvature_matrix), 1.0e-6
    )

    reconstruction = np.asarray(inversion_sparse.reconstruction)

    assert np.asarray(
        inversion_sparse.mapped_reconstructed_data_dict[mapper_jax].array
    ) == pytest.approx(np.asarray(mapper.mapping_matrix) @ reconstruction, 1.0e-8)


def test__sparse_helpers__import_and_run_with_jax_blocked():
    """
    The mapper triplets and the two imaging scatter-add helpers (`data_vector_via_psf_weighted_data_from`,
    `mapped_reconstructed_operated_data_via_sparse_operator_from`) must work in the `unittest-nojax`
    leg. JAX is in `sys.modules` for the rest of a normal test session, so a subprocess hides `jax`,
    `jaxlib` and `nufftax` from the import system and checks them against the dense mapping matrix
    on a Delaunay mapper, whose unused stencil slots carry `-1` indices.

    The `ImagingSparseOperator` itself (FFT precompute and curvature blocks) is JAX-only, so the full
    `InversionImagingSparse` is not run here.
    """
    script = textwrap.dedent(
        """
        import importlib.machinery
        import sys

        _find_spec = importlib.machinery.PathFinder.find_spec.__func__


        def _find_spec_blocking_jax(cls, name, path=None, target=None):
            if name.split(".")[0] in ("jax", "jaxlib", "nufftax"):
                return None
            return _find_spec(cls, name, path, target)


        importlib.machinery.PathFinder.find_spec = classmethod(_find_spec_blocking_jax)

        # Guard the guard: if the block stopped working this test would pass vacuously.
        try:
            import jax
        except ModuleNotFoundError:
            pass
        else:
            raise AssertionError("jax was not blocked")

        import numpy as np

        import autoarray as aa
        from autoarray import fixtures
        from autoarray.inversion.inversion.imaging import inversion_imaging_util

        mapper = fixtures.make_delaunay_mapper_9_3x3()
        mask = fixtures.make_mask_2d_7x7()

        assert (np.asarray(mapper.pix_indexes_for_sub_slim_index) < 0).any()

        mapping_matrix = np.asarray(mapper.mapping_matrix)

        rows, cols, vals = mapper.sparse_triplets_data

        rng = np.random.default_rng(seed=1)
        psf_weighted_data = rng.normal(size=mapping_matrix.shape[0])

        data_vector = inversion_imaging_util.data_vector_via_psf_weighted_data_from(
            psf_weighted_data=psf_weighted_data,
            rows=rows,
            cols=cols,
            vals=vals,
            S=mapper.params,
            xp=np,
        )

        assert np.allclose(data_vector, mapping_matrix.T @ psf_weighted_data)

        rows, cols, vals = mapper.sparse_triplets_curvature

        reconstruction = rng.normal(size=mapper.params)

        mapped = inversion_imaging_util.mapped_reconstructed_operated_data_via_sparse_operator_from(
            reconstruction=reconstruction,
            rows=rows,
            cols=cols,
            vals=vals,
            fft_index_for_masked_pixel=mask.fft_index_for_masked_pixel,
            data_shape=mask.shape_native,
            xp=np,
        )

        assert np.allclose(mapped, mapping_matrix @ reconstruction)

        assert not any(
            name.split(".")[0] in ("jax", "jaxlib", "nufftax") for name in sys.modules
        )
        """
    )

    environment = dict(os.environ)
    environment["PYAUTO_DISABLE_JAX"] = "1"

    subprocess.run(
        [sys.executable, "-c", script], check=True, env=environment, timeout=600
    )
