import copy
import logging

import numpy as np
import pytest

import autoarray as aa

from autoarray import exc
from autoarray.inversion.inversion.imaging_numba.sparse import (
    InversionImagingSparseNumba,
)
from pathlib import Path

test_data_path = Path(Path(__file__).resolve().parent) / "files"


def test__grid__uses_mask_and_settings__lp_grid_matches_grid_2d_7x7(
    image_7x7,
    noise_map_7x7,
    mask_2d_7x7,
    grid_2d_7x7,
):
    masked_image_7x7 = aa.Array2D(
        values=image_7x7.native,
        mask=mask_2d_7x7,
    )

    masked_noise_map_7x7 = aa.Array2D(values=noise_map_7x7.native, mask=mask_2d_7x7)

    masked_imaging_7x7 = aa.Imaging(
        data=masked_image_7x7,
        noise_map=masked_noise_map_7x7,
        over_sample_size_lp=2,
    )

    assert isinstance(masked_imaging_7x7.grids.lp, aa.Grid2D)
    assert (masked_imaging_7x7.grids.lp == grid_2d_7x7).all()
    assert (masked_imaging_7x7.grids.lp.slim == grid_2d_7x7).all()


def test__grids_pixelization__uses_mask_and_settings__default_over_sample__matches_grid_2d_7x7(
    image_7x7,
    noise_map_7x7,
    mask_2d_7x7,
    grid_2d_7x7,
):
    masked_image_7x7 = aa.Array2D(values=image_7x7.native, mask=mask_2d_7x7)

    masked_noise_map_7x7 = aa.Array2D(values=noise_map_7x7.native, mask=mask_2d_7x7)

    masked_imaging_7x7 = aa.Imaging(
        data=masked_image_7x7,
        noise_map=masked_noise_map_7x7,
    )

    assert (masked_imaging_7x7.grids.pixelization == grid_2d_7x7).all()
    assert (masked_imaging_7x7.grids.pixelization.slim == grid_2d_7x7).all()


def test__grids_pixelization__uses_mask_and_settings__custom_over_sample__returns_grid2d_with_correct_size(
    image_7x7,
    noise_map_7x7,
    mask_2d_7x7,
    grid_2d_7x7,
):
    masked_image_7x7 = aa.Array2D(values=image_7x7.native, mask=mask_2d_7x7)

    masked_noise_map_7x7 = aa.Array2D(values=noise_map_7x7.native, mask=mask_2d_7x7)

    masked_imaging_7x7 = aa.Imaging(
        data=masked_image_7x7,
        noise_map=masked_noise_map_7x7,
        over_sample_size_lp=2,
        over_sample_size_pixelization=4,
    )

    assert isinstance(masked_imaging_7x7.grids.pixelization, aa.Grid2D)
    assert masked_imaging_7x7.grids.over_sample_size_pixelization[0] == 4


def test__grid_settings__sub_size__returns_correct_over_sample_sizes(
    image_7x7, noise_map_7x7
):
    dataset_7x7 = aa.Imaging(
        data=image_7x7,
        noise_map=noise_map_7x7,
        over_sample_size_lp=2,
        over_sample_size_pixelization=4,
    )

    assert dataset_7x7.grids.over_sample_size_lp[0] == 2
    assert dataset_7x7.grids.over_sample_size_pixelization[0] == 4


def test__noise_covariance_input__noise_map_uses_diag():
    image = aa.Array2D.ones(shape_native=(3, 3), pixel_scales=1.0)
    noise_covariance_matrix = np.ones(shape=(9, 9))

    dataset = aa.Imaging(data=image, noise_covariance_matrix=noise_covariance_matrix)

    noise_map = aa.Array2D.ones(shape_native=(3, 3), pixel_scales=1.0)

    assert (dataset.noise_map.native == noise_map.native).all()


def test__no_noise_map__raises_exception():
    image = aa.Array2D.ones(shape_native=(3, 3), pixel_scales=1.0)

    with pytest.raises(aa.exc.DatasetException):
        aa.Imaging(data=image)


def test__from_fits__separate_fits_files__loads_data_psf_noise_map_correctly():
    dataset = aa.Imaging.from_fits(
        pixel_scales=0.1,
        data_path=Path(test_data_path) / "3x3_ones.fits",
        psf_path=Path(test_data_path) / "3x3_twos.fits",
        noise_map_path=Path(test_data_path) / "3x3_threes.fits",
        orientation="native",
    )

    assert (dataset.data.native == np.ones((3, 3))).all()
    assert dataset.psf.kernel.native == pytest.approx(
        (1.0 / 9.0) * np.ones((3, 3)), 1.0e-4
    )
    assert (dataset.noise_map.native == 3.0 * np.ones((3, 3))).all()

    assert dataset.pixel_scales == (0.1, 0.1)
    assert dataset.psf.kernel.mask.pixel_scales == (0.1, 0.1)
    assert dataset.noise_map.mask.pixel_scales == (0.1, 0.1)


def test__from_fits__all_data_in_one_fits_file_multiple_hdus__loads_data_psf_noise_map_correctly():
    dataset = aa.Imaging.from_fits(
        pixel_scales=0.1,
        data_path=Path(test_data_path) / "3x3_multiple_hdu.fits",
        data_hdu=0,
        psf_path=Path(test_data_path) / "3x3_multiple_hdu.fits",
        psf_hdu=1,
        noise_map_path=Path(test_data_path) / "3x3_multiple_hdu.fits",
        noise_map_hdu=2,
        orientation="native",
    )

    assert (dataset.data.native == np.ones((3, 3))).all()
    assert dataset.psf.kernel.native == pytest.approx(
        (1.0 / 9.0) * np.ones((3, 3)), 1.0e-4
    )
    assert (dataset.noise_map.native == 3.0 * np.ones((3, 3))).all()

    assert dataset.pixel_scales == (0.1, 0.1)
    assert dataset.psf.kernel.mask.pixel_scales == (0.1, 0.1)
    assert dataset.noise_map.mask.pixel_scales == (0.1, 0.1)


def test__from_fits__small_datasets_env_caps_data_and_noise_map(tmp_path, monkeypatch):
    """When PYAUTO_SMALL_DATASETS=1, Imaging.from_fits center-crops data and
    noise_map to (15, 15) at pixel_scales=0.6 so they stay shape-consistent
    with masks built via Mask2D.circular under the same env var. PSF is left
    alone."""
    from astropy.io import fits

    fits.writeto(
        tmp_path / "data_30x30.fits",
        data=np.ones((30, 30), dtype=np.float64),
        overwrite=True,
    )
    fits.writeto(
        tmp_path / "noise_map_30x30.fits",
        data=2.0 * np.ones((30, 30), dtype=np.float64),
        overwrite=True,
    )
    fits.writeto(
        tmp_path / "psf_5x5.fits",
        data=(1.0 / 25.0) * np.ones((5, 5), dtype=np.float64),
        overwrite=True,
    )

    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    dataset = aa.Imaging.from_fits(
        pixel_scales=0.08,
        data_path=tmp_path / "data_30x30.fits",
        psf_path=tmp_path / "psf_5x5.fits",
        noise_map_path=tmp_path / "noise_map_30x30.fits",
        orientation="native",
    )

    assert dataset.data.shape_native == (16, 16)
    assert dataset.noise_map.shape_native == (16, 16)
    assert dataset.pixel_scales == (0.6, 0.6)
    assert dataset.psf.kernel.shape_native == (5, 5)


def test__from_fits__small_datasets_env_unset__shape_unchanged(tmp_path, monkeypatch):
    """Sanity: with the env var unset, from_fits returns the on-disk shape
    unchanged, even for files larger than the cap."""
    from astropy.io import fits

    fits.writeto(
        tmp_path / "data_30x30.fits",
        data=np.ones((30, 30), dtype=np.float64),
        overwrite=True,
    )
    fits.writeto(
        tmp_path / "noise_map_30x30.fits",
        data=2.0 * np.ones((30, 30), dtype=np.float64),
        overwrite=True,
    )

    monkeypatch.delenv("PYAUTO_SMALL_DATASETS", raising=False)

    dataset = aa.Imaging.from_fits(
        pixel_scales=0.08,
        data_path=tmp_path / "data_30x30.fits",
        noise_map_path=tmp_path / "noise_map_30x30.fits",
        orientation="native",
    )

    assert dataset.data.shape_native == (30, 30)
    assert dataset.noise_map.shape_native == (30, 30)
    assert dataset.pixel_scales == (0.08, 0.08)


def test__output_to_fits__round_trips_data_psf_noise_map_correctly(imaging_7x7, tmp_path):

    from autoarray.dataset.plot.imaging_plots import fits_imaging

    fits_imaging(
        dataset=imaging_7x7,
        data_path=tmp_path / "data.fits",
        psf_path=tmp_path / "psf.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        overwrite=True,
    )

    dataset = aa.Imaging.from_fits(
        pixel_scales=0.1,
        data_path=tmp_path / "data.fits",
        psf_path=tmp_path / "psf.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        orientation="native",
    )

    assert (dataset.data.native == np.ones((7, 7))).all()
    assert dataset.psf.kernel.native[1, 1] == pytest.approx(0.33333, 1.0e-4)
    assert (dataset.noise_map.native == 2.0 * np.ones((7, 7))).all()
    assert dataset.pixel_scales == (0.1, 0.1)


def test__apply_mask__data_noise_map_psf_correctly_masked(
    imaging_7x7, mask_2d_7x7, psf_3x3
):
    masked_imaging_7x7 = imaging_7x7.apply_mask(mask=mask_2d_7x7)

    assert (masked_imaging_7x7.data.slim == np.ones(9)).all()

    assert (
        masked_imaging_7x7.data.native == np.ones((7, 7)) * np.invert(mask_2d_7x7)
    ).all()

    assert (masked_imaging_7x7.noise_map.slim == 2.0 * np.ones(9)).all()
    assert (
        masked_imaging_7x7.noise_map.native
        == 2.0 * np.ones((7, 7)) * np.invert(mask_2d_7x7)
    ).all()

    assert masked_imaging_7x7.psf.kernel.slim == pytest.approx(
        (1.0 / 3.0) * psf_3x3.kernel.slim.array, 1.0e-4
    )

    assert type(masked_imaging_7x7.psf) == aa.Convolver


def test__apply_noise_scaling__masked_pixel_data_zeroed_and_noise_set_to_noise_value(
    imaging_7x7, mask_2d_7x7
):
    masked_imaging_7x7 = imaging_7x7.apply_noise_scaling(
        mask=mask_2d_7x7, noise_value=1e5
    )

    assert masked_imaging_7x7.data.native[4, 4] == 0.0
    assert masked_imaging_7x7.noise_map.native[4, 4] == 1e5


def test__apply_noise_scaling__use_signal_to_noise_value__noise_map_scaled_to_match_snr(
    image_7x7, psf_3x3, noise_map_7x7, mask_2d_7x7
):

    image_7x7 = np.array(image_7x7.native.array)
    image_7x7[3, 3] = 2.0

    image_7x7 = aa.Array2D(values=image_7x7, mask=mask_2d_7x7)

    imaging_7x7 = aa.Imaging(
        data=image_7x7,
        psf=psf_3x3,
        noise_map=noise_map_7x7,
        over_sample_size_lp=1,
    )

    masked_imaging_7x7 = imaging_7x7.apply_noise_scaling(
        mask=mask_2d_7x7, signal_to_noise_value=0.1, should_zero_data=False
    )

    assert masked_imaging_7x7.data.native[3, 4] == 1.0
    assert masked_imaging_7x7.noise_map.native[3, 4] == 10.0
    assert masked_imaging_7x7.data.native[3, 3] == 2.0
    assert masked_imaging_7x7.noise_map.native[3, 3] == 10.0


def test__apply_mask__noise_covariance_matrix__submatrix_extracted_for_unmasked_pixels():
    image = aa.Array2D.ones(shape_native=(2, 2), pixel_scales=(1.0, 1.0))

    noise_covariance_matrix = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0, 3.0],
            [4.0, 4.0, 4.0, 4.0],
        ]
    )

    mask = np.array(
        [
            [False, True],
            [True, False],
        ]
    )

    mask_2d = aa.Mask2D(mask=mask, pixel_scales=(1.0, 1.0))

    dataset = aa.Imaging(data=image, noise_covariance_matrix=noise_covariance_matrix)

    masked_dataset = dataset.apply_mask(mask=mask_2d)

    assert masked_dataset.noise_covariance_matrix == pytest.approx(
        np.array([[1.0, 1.0], [4.0, 4.0]]), 1.0e-4
    )


def test__different_imaging_without_mock_objects__customize_constructor_inputs__single_unmasked_pixel_correct():

    kernel = aa.Array2D.ones(shape_native=(7, 7), pixel_scales=3.0)
    psf = aa.Convolver(kernel=kernel)

    dataset = aa.Imaging(
        data=aa.Array2D.ones(shape_native=(19, 19), pixel_scales=3.0),
        psf=psf,
        noise_map=aa.Array2D.full(
            fill_value=2.0, shape_native=(19, 19), pixel_scales=3.0
        ),
    )
    mask = aa.Mask2D.all_false(
        shape_native=(19, 19),
        pixel_scales=1.0,
        invert=True,
    )
    mask[9, 9] = False

    masked_dataset = dataset.apply_mask(mask=mask)

    assert masked_dataset.psf.kernel.native == pytest.approx(
        (1.0 / 49.0) * np.ones((7, 7)), 1.0e-4
    )
    assert (masked_dataset.data == np.array([1.0])).all()
    assert (masked_dataset.noise_map == np.array([2.0])).all()


def test__noise_map_unmasked_has_zeros__raises_exception():
    array = aa.Array2D.no_mask([[1.0, 2.0]], pixel_scales=1.0)

    noise_map = aa.Array2D.no_mask([[0.0, 3.0]], pixel_scales=1.0)

    with pytest.raises(aa.exc.DatasetException):
        aa.Imaging(data=array, noise_map=noise_map)


def test__noise_map_unmasked_has_negative_values__raises_exception():
    array = aa.Array2D.no_mask([[1.0, 2.0]], pixel_scales=1.0)

    noise_map = aa.Array2D.no_mask([[-1.0, 3.0]], pixel_scales=1.0)

    with pytest.raises(aa.exc.DatasetException):
        aa.Imaging(data=array, noise_map=noise_map)


def test__psf_not_odd_x_odd_kernel__raises_error():

    with pytest.raises(exc.KernelException):
        image = aa.Array2D.ones(shape_native=(3, 3), pixel_scales=1.0)
        noise_map = aa.Array2D.ones(shape_native=(3, 3), pixel_scales=1.0)
        kernel = aa.Array2D.no_mask(values=[[0.0, 1.0], [1.0, 2.0]], pixel_scales=1.0)
        psf = aa.Convolver(kernel=kernel)

        dataset = aa.Imaging(
            data=image,
            noise_map=noise_map,
            psf=psf,
        )


def test__convolve_over_sample_size__validation_and_plumbing():
    data = aa.Array2D.no_mask(values=np.ones((11, 11)), pixel_scales=1.0)
    noise_map = aa.Array2D.no_mask(values=np.ones((11, 11)), pixel_scales=1.0)
    kernel_fine = aa.Array2D.no_mask(values=np.ones((9, 9)), pixel_scales=0.5)
    psf = aa.Convolver(kernel=kernel_fine)

    # convolve size must be a plain int.
    with pytest.raises(TypeError):
        aa.Imaging(
            data=data,
            noise_map=noise_map,
            psf=psf,
            over_sample_size_lp=2,
            convolve_over_sample_size_lp=2.0,
        )

    # k x s coupling: every over_sample_size entry must be divisible by the
    # convolve size — a non-divisible int raises, divisible ints and adaptive
    # arrays are legal.
    with pytest.raises(aa.exc.DatasetException):
        aa.Imaging(
            data=data,
            noise_map=noise_map,
            psf=psf,
            over_sample_size_lp=3,
            convolve_over_sample_size_lp=2,
        )

    sub_size_adaptive = np.full(fill_value=2, shape=data.shape_slim)
    sub_size_adaptive[0] = 4

    dataset_adaptive = aa.Imaging(
        data=data,
        noise_map=noise_map,
        psf=psf,
        over_sample_size_lp=aa.Array2D(values=sub_size_adaptive, mask=data.mask),
        convolve_over_sample_size_lp=2,
    )
    assert dataset_adaptive.convolve_over_sample_size_lp == 2

    sub_size_bad = np.full(fill_value=2, shape=data.shape_slim)
    sub_size_bad[0] = 3

    with pytest.raises(aa.exc.DatasetException):
        aa.Imaging(
            data=data,
            noise_map=noise_map,
            psf=psf,
            over_sample_size_lp=aa.Array2D(values=sub_size_bad, mask=data.mask),
            convolve_over_sample_size_lp=2,
        )

    # Differing lp / pixelization convolve sizes are not supported (single PSF kernel).
    with pytest.raises(aa.exc.DatasetException):
        aa.Imaging(
            data=data,
            noise_map=noise_map,
            psf=psf,
            over_sample_size_lp=2,
            over_sample_size_pixelization=4,
            convolve_over_sample_size_lp=2,
            convolve_over_sample_size_pixelization=4,
        )

    # Valid dataset: the psf carries the convolve size and apply_mask preserves it,
    # precomputing the fine state and building the blurring grid at the fine resolution.
    dataset = aa.Imaging(
        data=data,
        noise_map=noise_map,
        psf=psf,
        over_sample_size_lp=2,
        convolve_over_sample_size_lp=2,
    )

    assert dataset.convolve_over_sample_size_lp == 2
    assert dataset.psf.convolve_over_sample_size == 2

    mask = aa.Mask2D.circular(shape_native=(11, 11), pixel_scales=1.0, radius=3.5)
    masked = dataset.apply_mask(mask=mask)

    assert masked.convolve_over_sample_size_lp == 2
    assert masked.psf.convolve_over_sample_size == 2
    assert masked.psf._state is not None
    assert masked.psf._state.sub_slim_to_fine_slim is not None

    # The blurring grid footprint uses the kernel's image-resolution shape (5x5 for a
    # 9x9 fine kernel at s=2) and is evaluated at the fine resolution.
    blurring_mask = mask.derive_mask.blurring_from(
        kernel_shape_native=(5, 5), allow_padding=True
    )
    assert np.array(masked.grids.blurring.over_sampled).shape == (
        blurring_mask.pixels_in_mask * 4,
        2,
    )


def test__convolve_over_sample_size__sparse_operator_guard():
    data = aa.Array2D.no_mask(values=np.ones((11, 11)), pixel_scales=1.0)
    noise_map = aa.Array2D.no_mask(values=np.ones((11, 11)), pixel_scales=1.0)
    kernel_fine = aa.Array2D.no_mask(values=np.ones((9, 9)), pixel_scales=0.5)
    psf = aa.Convolver(kernel=kernel_fine)

    dataset = aa.Imaging(
        data=data,
        noise_map=noise_map,
        psf=psf,
        over_sample_size_pixelization=2,
        convolve_over_sample_size_pixelization=2,
    )

    with pytest.raises(aa.exc.DatasetException):
        dataset.apply_sparse_operator()


def test__apply_over_sampling__keeps_sparse_operator_and_noise_covariance(
    masked_imaging_7x7, masked_imaging_covariance_7x7, delaunay_mapper_9_3x3
):
    # The sparse operator depends only on the noise-map, PSF kernel and mask, so it
    # stays valid when only the over sampling changes and must not be dropped.
    dataset_operator_first = (
        masked_imaging_7x7.apply_sparse_operator_cpu().apply_over_sampling(
            over_sample_size_lp=2
        )
    )

    assert dataset_operator_first.sparse_operator is not None

    dataset_operator_last = masked_imaging_7x7.apply_over_sampling(
        over_sample_size_lp=2
    ).apply_sparse_operator_cpu()

    inversion_operator_first = aa.Inversion(
        dataset=dataset_operator_first,
        linear_obj_list=[delaunay_mapper_9_3x3],
    )
    inversion_operator_last = aa.Inversion(
        dataset=dataset_operator_last,
        linear_obj_list=[delaunay_mapper_9_3x3],
    )

    assert isinstance(inversion_operator_first, InversionImagingSparseNumba)
    assert inversion_operator_first.reconstruction == pytest.approx(
        inversion_operator_last.reconstruction, 1.0e-8
    )
    assert inversion_operator_first.log_det_curvature_reg_matrix_term == pytest.approx(
        inversion_operator_last.log_det_curvature_reg_matrix_term, 1.0e-8
    )

    # The noise covariance matrix is independent of over sampling and is also kept.
    dataset_covariance = masked_imaging_covariance_7x7.apply_over_sampling(
        over_sample_size_lp=2
    )

    assert dataset_covariance.noise_covariance_matrix == pytest.approx(
        masked_imaging_covariance_7x7.noise_covariance_matrix, 1.0e-8
    )


def test__apply_mask_and_noise_scaling__warn_when_sparse_operator_discarded(
    masked_imaging_7x7, caplog
):
    dataset = masked_imaging_7x7.apply_sparse_operator_cpu()

    with caplog.at_level(logging.WARNING, logger="autoarray.dataset.imaging.dataset"):
        masked = dataset.apply_mask(mask=masked_imaging_7x7.mask)

    assert masked.sparse_operator is None
    assert "sparse operator" in caplog.text
    assert "apply_mask" in caplog.text

    caplog.clear()

    with caplog.at_level(logging.WARNING, logger="autoarray.dataset.imaging.dataset"):
        scaled = dataset.apply_noise_scaling(mask=masked_imaging_7x7.mask)

    assert scaled.sparse_operator is None
    assert "sparse operator" in caplog.text
    assert "apply_noise_scaling" in caplog.text

    # No warning when there is no operator to discard.
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger="autoarray.dataset.imaging.dataset"):
        masked_imaging_7x7.apply_mask(mask=masked_imaging_7x7.mask)

    assert "sparse operator" not in caplog.text


def test__convolve_over_sample_size__sparse_operator_cpu_guard():
    data = aa.Array2D.no_mask(values=np.ones((11, 11)), pixel_scales=1.0)
    noise_map = aa.Array2D.no_mask(values=np.ones((11, 11)), pixel_scales=1.0)
    kernel_fine = aa.Array2D.no_mask(values=np.ones((9, 9)), pixel_scales=0.5)
    psf = aa.Convolver(kernel=kernel_fine)

    dataset = aa.Imaging(
        data=data,
        noise_map=noise_map,
        psf=psf,
        over_sample_size_pixelization=2,
        convolve_over_sample_size_pixelization=2,
    )

    with pytest.raises(aa.exc.DatasetException):
        dataset.apply_sparse_operator_cpu()


def test__apply_setup__sparse_numba_and_jax_attach_their_operator(masked_imaging_7x7):
    from autoarray.inversion.inversion.imaging_numba.inversion_imaging_numba_util import (
        SparseLinAlgImagingNumba,
    )

    dataset = masked_imaging_7x7.apply_setup(setup="numba_cpu_sparse_fp64")

    assert isinstance(dataset.sparse_operator, SparseLinAlgImagingNumba)
    assert dataset.setup == aa.Setup.from_setup_id("numba_cpu_sparse_fp64")

    pytest.importorskip("jax")  # the JAX ImagingSparseOperator needs jax

    dataset = masked_imaging_7x7.apply_setup(
        setup=aa.Setup.from_setup_id("jax_cpu_sparse_fp64")
    )

    assert isinstance(dataset.sparse_operator, aa.ImagingSparseOperator)
    assert dataset.setup.setup_id == "jax_cpu_sparse_fp64"


def test__apply_setup__dense_attaches_no_operator_and_drops_one(masked_imaging_7x7):
    dataset = masked_imaging_7x7.apply_sparse_operator_cpu().apply_setup(
        setup="jax_gpu_dense_fp64"
    )

    assert dataset.sparse_operator is None
    assert dataset.setup.setup_id == "jax_gpu_dense_fp64"

    dataset = masked_imaging_7x7.apply_setup(setup="jax_cpu_na_fp64")

    assert dataset.sparse_operator is None


def test__apply_setup__idempotent(masked_imaging_7x7):
    dataset = masked_imaging_7x7.apply_setup(setup="numba_cpu_sparse_fp64")

    assert dataset.apply_setup(setup="numba_cpu_sparse_fp64") is dataset

    # A setup of the same tuple but other provenance reuses the operator.
    setup_auto = aa.Setup.from_setup_id(
        "numba_cpu_sparse_fp64", rule_id="pulse-decision"
    )
    dataset_auto = dataset.apply_setup(setup=setup_auto)

    assert dataset_auto is not dataset
    assert dataset_auto.setup == setup_auto
    assert dataset_auto.sparse_operator is dataset.sparse_operator

    # An operator already attached by hand is reused.
    dataset_cpu = masked_imaging_7x7.apply_sparse_operator_cpu()

    assert (
        dataset_cpu.apply_setup(setup="numba_cpu_sparse_fp64").sparse_operator
        is dataset_cpu.sparse_operator
    )

    dataset_dense = masked_imaging_7x7.apply_setup(setup="jax_gpu_dense_fp64")

    assert dataset_dense.apply_setup(setup="jax_gpu_dense_fp64") is dataset_dense


def test__apply_setup__survives_apply_mask_noise_scaling_and_over_sampling(
    imaging_7x7, mask_2d_7x7, caplog
):
    from autoarray.inversion.inversion.imaging_numba.inversion_imaging_numba_util import (
        SparseLinAlgImagingNumba,
    )

    dataset = imaging_7x7.apply_setup(setup="numba_cpu_sparse_fp64")

    with caplog.at_level(logging.WARNING, logger="autoarray.dataset.imaging.dataset"):
        masked = dataset.apply_mask(mask=mask_2d_7x7)

    # The operator is rebuilt for the new mask, silently.
    assert "sparse operator" not in caplog.text
    assert masked.setup == dataset.setup
    assert isinstance(masked.sparse_operator, SparseLinAlgImagingNumba)
    assert masked.sparse_operator is not dataset.sparse_operator
    assert masked.sparse_operator.psf_precision_operator_sparse == pytest.approx(
        masked.apply_sparse_operator_cpu().sparse_operator.psf_precision_operator_sparse,
        1.0e-8,
    )

    with caplog.at_level(logging.WARNING, logger="autoarray.dataset.imaging.dataset"):
        scaled = masked.apply_noise_scaling(mask=mask_2d_7x7, noise_value=10.0)

    assert "sparse operator" not in caplog.text
    assert scaled.setup == dataset.setup
    assert isinstance(scaled.sparse_operator, SparseLinAlgImagingNumba)
    assert scaled.sparse_operator is not masked.sparse_operator

    over_sampled = masked.apply_over_sampling(over_sample_size_lp=2)

    assert over_sampled.setup == dataset.setup
    assert over_sampled.sparse_operator is masked.sparse_operator

    # A dense setup is carried and still attaches nothing.
    dense = imaging_7x7.apply_setup(setup="jax_gpu_dense_fp64").apply_mask(
        mask=mask_2d_7x7
    )

    assert dense.setup.setup_id == "jax_gpu_dense_fp64"
    assert dense.sparse_operator is None


def test__apply_setup__sparse_operator_builders_carry_setup(masked_imaging_7x7):
    pytest.importorskip("jax")  # the JAX ImagingSparseOperator needs jax

    dataset = masked_imaging_7x7.apply_setup(setup="jax_gpu_dense_fp64")

    assert dataset.apply_sparse_operator_cpu().setup == dataset.setup
    assert dataset.apply_sparse_operator().setup == dataset.setup


def test__apply_setup__invalid_inputs_raise(masked_imaging_7x7):
    with pytest.raises(exc.DatasetException):
        masked_imaging_7x7.apply_setup(setup="numpy_cpu_sparse_fp64")

    dataset_no_psf = aa.Imaging(
        data=masked_imaging_7x7.data,
        noise_map=masked_imaging_7x7.noise_map,
    )

    with pytest.raises(exc.DatasetException):
        dataset_no_psf.apply_setup(setup="numba_cpu_sparse_fp64")

    with pytest.raises(ValueError):
        masked_imaging_7x7.apply_setup(setup="cpu")


def test__setup__constructor_input_is_stored(masked_imaging_7x7):
    dataset = aa.Imaging(
        data=masked_imaging_7x7.data,
        noise_map=masked_imaging_7x7.noise_map,
        psf=masked_imaging_7x7.psf,
        setup="jax_gpu_dense_fp64",
    )

    assert dataset.setup == aa.Setup.from_setup_id("jax_gpu_dense_fp64")
    assert masked_imaging_7x7.setup is None


def _write_pixel_id_imaging(tmp_path, shape):
    """Data whose value at each pixel is its row-major id, and a noise map whose variance is 1 + that id."""
    from astropy.io import fits

    ids = np.arange(shape[0] * shape[1], dtype=np.float64)
    fits.writeto(tmp_path / "data.fits", data=ids.reshape(shape), overwrite=True)
    fits.writeto(
        tmp_path / "noise_map.fits", data=np.sqrt(1.0 + ids).reshape(shape), overwrite=True
    )
    return ids


def test__from_fits__small_datasets_env__full_covariance_cropped_with_the_data(
    tmp_path, monkeypatch
):
    # PyAutoArray#739: the data was cropped to 16x16 but a full-image covariance was passed through uncropped.
    ids = _write_pixel_id_imaging(tmp_path, (18, 18))
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    dataset = aa.Imaging.from_fits(
        pixel_scales=0.08,
        data_path=tmp_path / "data.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        noise_covariance_matrix=np.diag(1.0 + ids),
        orientation="native",
    )

    assert dataset.data.shape_native == (16, 16)
    assert dataset.noise_covariance_matrix.shape == (256, 256)
    # Each retained pixel keeps its own variance: diag == 1 + the pixel's id, which is its data value.
    assert np.diag(dataset.noise_covariance_matrix) == pytest.approx(
        1.0 + np.asarray(dataset.data.native.array).ravel()
    )


def test__from_fits__small_datasets_env__precapped_covariance_used_as_given(
    tmp_path, monkeypatch
):
    ids = _write_pixel_id_imaging(tmp_path, (18, 18))
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    precapped = np.diag(1.0 + ids.reshape(18, 18)[1:17, 1:17].ravel())

    dataset = aa.Imaging.from_fits(
        pixel_scales=0.08,
        data_path=tmp_path / "data.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        noise_covariance_matrix=precapped,
        orientation="native",
    )

    assert np.array_equal(dataset.noise_covariance_matrix, precapped)


def test__from_fits__small_datasets_env_unset__covariance_unchanged(tmp_path, monkeypatch):
    ids = _write_pixel_id_imaging(tmp_path, (18, 18))
    monkeypatch.delenv("PYAUTO_SMALL_DATASETS", raising=False)

    covariance = np.diag(1.0 + ids)

    dataset = aa.Imaging.from_fits(
        pixel_scales=0.08,
        data_path=tmp_path / "data.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        noise_covariance_matrix=covariance,
        orientation="native",
    )

    assert dataset.data.shape_native == (18, 18)
    assert np.array_equal(dataset.noise_covariance_matrix, covariance)


def test__from_fits__small_datasets_env__narrow_image_cropped_per_axis(tmp_path, monkeypatch):
    # An 18x10 image: only the 18-pixel axis exceeds the cap, so it is centre-cropped to 16 and all 10 columns are
    # kept (previously a negative column slice kept an off-centre 16x3).
    ids = _write_pixel_id_imaging(tmp_path, (18, 10))
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    dataset = aa.Imaging.from_fits(
        pixel_scales=0.08,
        data_path=tmp_path / "data.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        noise_covariance_matrix=np.diag(1.0 + ids),
        orientation="native",
    )

    assert dataset.data.shape_native == (16, 10)
    assert np.array_equal(
        np.asarray(dataset.data.native.array), ids.reshape(18, 10)[1:17, :]
    )
    assert dataset.noise_covariance_matrix.shape == (160, 160)
    assert np.diag(dataset.noise_covariance_matrix) == pytest.approx(
        1.0 + np.asarray(dataset.data.native.array).ravel()
    )
