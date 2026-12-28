import dataclasses
import numpy as np

import autoarray as aa
import pytest

from autoarray.operators import transformer
from pathlib import Path

test_data_path = Path(Path(__file__).resolve().parent) / "files"


def test__dirty_image__shape_native_matches_real_space_mask(
    visibilities_7,
    visibilities_noise_map_7,
    uv_wavelengths_7x2,
    mask_2d_7x7,
):
    dataset = aa.Interferometer(
        data=visibilities_7,
        noise_map=visibilities_noise_map_7,
        uv_wavelengths=uv_wavelengths_7x2,
        real_space_mask=mask_2d_7x7,
    )

    assert dataset.dirty_image.shape_native == (7, 7)
    assert (dataset.transformer.image_from(visibilities=dataset.data)).all()


def test__dirty_noise_map__shape_native_matches_real_space_mask(
    visibilities_7,
    visibilities_noise_map_7,
    uv_wavelengths_7x2,
    mask_2d_7x7,
):
    dataset = aa.Interferometer(
        data=visibilities_7,
        noise_map=visibilities_noise_map_7,
        uv_wavelengths=uv_wavelengths_7x2,
        real_space_mask=mask_2d_7x7,
    )

    assert dataset.dirty_noise_map.shape_native == (7, 7)
    assert dataset.dirty_noise_map.array == pytest.approx(
        np.full(dataset.dirty_noise_map.shape_slim, dataset.dirty_noise_level)
    )


def test__dirty_signal_to_noise_map__shape_native_matches_real_space_mask(
    visibilities_7,
    visibilities_noise_map_7,
    uv_wavelengths_7x2,
    mask_2d_7x7,
):
    dataset = aa.Interferometer(
        data=visibilities_7,
        noise_map=visibilities_noise_map_7,
        uv_wavelengths=uv_wavelengths_7x2,
        real_space_mask=mask_2d_7x7,
    )

    assert dataset.dirty_signal_to_noise_map.shape_native == (7, 7)
    assert dataset.dirty_signal_to_noise_map.array == pytest.approx(
        dataset.dirty_image_natural.array / dataset.dirty_noise_level
    )


def test__dirty_noise_level__natural_weighting_analytic(mask_2d_7x7):
    sigma = np.array([1.0, 2.0, 4.0])

    dataset = aa.Interferometer(
        data=aa.Visibilities(visibilities=np.ones(3) + 1j * np.ones(3)),
        noise_map=aa.VisibilitiesNoiseMap(visibilities=sigma + 1j * sigma),
        uv_wavelengths=np.ones(shape=(3, 2)),
        real_space_mask=mask_2d_7x7,
    )

    assert dataset.dirty_noise_level == pytest.approx(
        1.0 / np.sqrt(np.sum(1.0 / sigma**2.0)), rel=1.0e-12
    )


def test__from_fits__raise_error_dft_visibilities_limit__threads_kwarg(
    tmp_path, mask_2d_7x7
):
    """``from_fits`` must forward ``raise_error_dft_visibilities_limit`` to the
    ``Interferometer`` constructor so callers loading large DFT-based datasets can opt out
    of the >10,000-visibility safety check (e.g. for profiling the JAX-traceable DFT path).
    """
    from astropy.io import fits

    n_visibilities = 10_001
    visibilities = np.ones((n_visibilities, 2), dtype=np.float64)
    noise_map = np.ones((n_visibilities, 2), dtype=np.float64)
    uv_wavelengths = np.zeros((n_visibilities, 2), dtype=np.float64)

    data_path = tmp_path / "data.fits"
    noise_map_path = tmp_path / "noise_map.fits"
    uv_path = tmp_path / "uv_wavelengths.fits"

    for arr, path in (
        (visibilities, data_path),
        (noise_map, noise_map_path),
        (uv_wavelengths, uv_path),
    ):
        fits.PrimaryHDU(data=arr).writeto(path, overwrite=True)

    with pytest.raises(aa.exc.DatasetException):
        aa.Interferometer.from_fits(
            data_path=data_path,
            noise_map_path=noise_map_path,
            uv_wavelengths_path=uv_path,
            real_space_mask=mask_2d_7x7,
            transformer_class=transformer.TransformerDFT,
        )

    dataset = aa.Interferometer.from_fits(
        data_path=data_path,
        noise_map_path=noise_map_path,
        uv_wavelengths_path=uv_path,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerDFT,
        raise_error_dft_visibilities_limit=False,
    )

    assert dataset.uv_wavelengths.shape[0] == n_visibilities
    assert type(dataset.transformer) == transformer.TransformerDFT


def test__from_fits__all_files_in_one_fits__load_using_different_hdus(mask_2d_7x7):
    dataset = aa.Interferometer.from_fits(
        real_space_mask=mask_2d_7x7,
        data_path=Path(test_data_path) / "3x2_multiple_hdu.fits",
        visibilities_hdu=0,
        noise_map_path=Path(test_data_path) / "3x2_multiple_hdu.fits",
        noise_map_hdu=1,
        uv_wavelengths_path=Path(test_data_path) / "3x2_multiple_hdu.fits",
        uv_wavelengths_hdu=2,
    )

    assert (dataset.data == np.array([1.0 + 1.0j, 1.0 + 1.0j, 1.0 + 1.0j])).all()
    assert (dataset.noise_map == np.array([2.0 + 2.0j, 2.0 + 2.0j, 2.0 + 2.0j])).all()
    assert (dataset.uv_wavelengths[:, 0] == 3.0 * np.ones(3)).all()
    assert (dataset.uv_wavelengths[:, 1] == 3.0 * np.ones(3)).all()


def test__output_all_arrays(mask_2d_7x7, tmp_path):
    test_data_path = Path(Path(__file__).resolve().parent) / "files"

    dataset = aa.Interferometer.from_fits(
        real_space_mask=mask_2d_7x7,
        data_path=Path(test_data_path) / "3x2_ones_twos.fits",
        noise_map_path=Path(test_data_path) / "3x2_threes_fours.fits",
        uv_wavelengths_path=Path(test_data_path) / "3x2_fives_sixes.fits",
    )

    from autoarray.dataset.plot.interferometer_plots import fits_interferometer

    fits_interferometer(
        dataset=dataset,
        data_path=tmp_path / "data.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        uv_wavelengths_path=tmp_path / "uv_wavelengths.fits",
        overwrite=True,
    )

    dataset = aa.Interferometer.from_fits(
        real_space_mask=mask_2d_7x7,
        data_path=tmp_path / "data.fits",
        noise_map_path=tmp_path / "noise_map.fits",
        uv_wavelengths_path=tmp_path / "uv_wavelengths.fits",
    )

    assert (dataset.data == np.array([1.0 + 2.0j, 1.0 + 2.0j, 1.0 + 2.0j])).all()
    assert (dataset.noise_map == np.array([3.0 + 4.0j, 3.0 + 4.0j, 3.0 + 4.0j])).all()
    assert (dataset.uv_wavelengths[:, 0] == 5.0 * np.ones(3)).all()
    assert (dataset.uv_wavelengths[:, 1] == 6.0 * np.ones(3)).all()


def test__transformer__dft_class__returns_transformer_dft_instance(
    visibilities_7,
    visibilities_noise_map_7,
    uv_wavelengths_7x2,
    mask_2d_7x7,
):
    interferometer_7 = aa.Interferometer(
        data=visibilities_7,
        noise_map=visibilities_noise_map_7,
        uv_wavelengths=uv_wavelengths_7x2,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerDFT,
    )

    assert type(interferometer_7.transformer) == transformer.TransformerDFT


def test__transformer__nufft_class__returns_transformer_nufft_instance(
    visibilities_7,
    visibilities_noise_map_7,
    uv_wavelengths_7x2,
    mask_2d_7x7,
):
    interferometer_7 = aa.Interferometer(
        data=visibilities_7,
        noise_map=visibilities_noise_map_7,
        uv_wavelengths=uv_wavelengths_7x2,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerNUFFT,
    )

    assert type(interferometer_7.transformer) == transformer.TransformerNUFFT


def test__apply_sparse_operator__dft_and_nufft_dirty_image_match(mask_2d_7x7):
    n_visibilities = 5
    rng = np.random.default_rng(seed=0)
    data = aa.Visibilities(
        visibilities=rng.normal(size=(n_visibilities, 2)).astype(np.float64)
    )
    noise_map = aa.VisibilitiesNoiseMap(
        visibilities=np.ones((n_visibilities, 2), dtype=np.float64)
    )
    uv_wavelengths = rng.normal(size=(n_visibilities, 2)).astype(np.float64)

    dataset_dft = aa.Interferometer(
        data=data,
        noise_map=noise_map,
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerDFT,
    ).apply_sparse_operator(use_jax=False)

    dataset_nufft = aa.Interferometer(
        data=data,
        noise_map=noise_map,
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerNUFFT,
    ).apply_sparse_operator(use_jax=False)

    assert dataset_nufft.sparse_operator.dirty_image == pytest.approx(
        dataset_dft.sparse_operator.dirty_image, 1.0e-4
    )


def test__apply_sparse_operator__unequal_real_imag_noise__raises_exception(mask_2d_7x7):
    n_visibilities = 5
    rng = np.random.default_rng(seed=0)
    data = aa.Visibilities(
        visibilities=rng.normal(size=(n_visibilities, 2)).astype(np.float64)
    )

    noise_map_array = np.ones((n_visibilities, 2), dtype=np.float64)
    noise_map_array[2, 1] = 2.0

    noise_map = aa.VisibilitiesNoiseMap(visibilities=noise_map_array)
    uv_wavelengths = rng.normal(size=(n_visibilities, 2)).astype(np.float64)

    dataset = aa.Interferometer(
        data=data,
        noise_map=noise_map,
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerDFT,
    )

    with pytest.raises(aa.exc.DatasetException):
        dataset.apply_sparse_operator(use_jax=False)


def test__apply_sparse_operator__non_uniform_but_equal_real_imag_noise__is_applied(
    mask_2d_7x7,
):
    n_visibilities = 5
    rng = np.random.default_rng(seed=0)
    data = aa.Visibilities(
        visibilities=rng.normal(size=(n_visibilities, 2)).astype(np.float64)
    )

    sigma = np.array([1.0, 2.0, 0.5, 3.0, 1.5], dtype=np.float64)
    noise_map = aa.VisibilitiesNoiseMap(visibilities=np.stack((sigma, sigma), axis=-1))
    uv_wavelengths = rng.normal(size=(n_visibilities, 2)).astype(np.float64)

    dataset = aa.Interferometer(
        data=data,
        noise_map=noise_map,
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerDFT,
    ).apply_sparse_operator(use_jax=False)

    assert dataset.sparse_operator is not None


def test__different_interferometer_without_mock_objects__customize_constructor_inputs(
    mask_2d_7x7,
):
    dataset = aa.Interferometer(
        data=aa.Visibilities.ones(shape_slim=(19,)),
        noise_map=2.0 * aa.Visibilities.ones(shape_slim=(19,)),
        uv_wavelengths=3.0 * np.ones((19, 2)),
        real_space_mask=mask_2d_7x7,
    )

    real_space_mask = aa.Mask2D.all_false(
        shape_native=(19, 19),
        pixel_scales=1.0,
        invert=True,
    )
    real_space_mask[9, 9] = False

    assert (dataset.data == 1.0 + 1.0j * np.ones((19,))).all()
    assert (dataset.noise_map == 2.0 + 2.0j * np.ones((19,))).all()
    assert (dataset.uv_wavelengths == 3.0 * np.ones((19, 2))).all()


def test__apply_sparse_operator__disable_jax_overrides_an_explicit_use_jax(
    monkeypatch, mask_2d_7x7, caplog
):
    # `PYAUTO_DISABLE_JAX=1` is a harness-level override, not a preference: it is
    # the documented way to force the NumPy path and the smoke profiles set it so
    # a fast run does not pay a JIT compile (2.3-3.2 s per interferometer script).
    # A script demonstrating the production path says `use_jax=True`, and that
    # must not defeat the harness.
    n_visibilities = 5
    rng = np.random.default_rng(seed=0)
    data = aa.Visibilities(
        visibilities=rng.normal(size=(n_visibilities, 2)).astype(np.float64)
    )
    noise_map = aa.VisibilitiesNoiseMap(
        visibilities=np.ones((n_visibilities, 2), dtype=np.float64)
    )
    uv_wavelengths = rng.normal(size=(n_visibilities, 2)).astype(np.float64)

    recorded = []
    original = aa.Interferometer.psf_precision_operator_from

    def spy(self, *args, use_jax=False, **kwargs):
        recorded.append(use_jax)
        # Always compute on the NumPy path, so the assertion is about the flag
        # that arrives here and never about whether JAX is installed.
        return original(self, *args, use_jax=False, **kwargs)

    monkeypatch.setattr(aa.Interferometer, "psf_precision_operator_from", spy)

    def dataset():
        return aa.Interferometer(
            data=data,
            noise_map=noise_map,
            uv_wavelengths=uv_wavelengths,
            real_space_mask=mask_2d_7x7,
            transformer_class=transformer.TransformerDFT,
        )

    monkeypatch.setenv("PYAUTO_DISABLE_JAX", "1")
    dataset().apply_sparse_operator(use_jax=True)

    assert recorded == [False]

    # Every other value of the variable, and its absence, leave the caller's
    # choice alone -- the predicate compares against the exact string "1".
    for value in ["0", "true", "True"]:
        monkeypatch.setenv("PYAUTO_DISABLE_JAX", value)
        dataset().apply_sparse_operator(use_jax=True)

    monkeypatch.delenv("PYAUTO_DISABLE_JAX", raising=False)
    dataset().apply_sparse_operator(use_jax=True)

    assert recorded == [False, True, True, True, True]

    # Under `use_jax=True` the type-1 NUFFT builder runs on nufftax (JAX), so the same kill switch
    # has to demote it to the NumPy brute force rather than to the JAX one. The default
    # `use_jax=False` builder runs on finufft, which is not JAX, so the switch leaves it alone.
    monkeypatch.setattr(aa.Interferometer, "psf_precision_operator_from", original)

    monkeypatch.setenv("PYAUTO_DISABLE_JAX", "1")
    caplog.clear()
    operator_under_kill_switch = np.asarray(
        dataset().psf_precision_operator_from(use_jax=True)
    )
    assert "`PYAUTO_DISABLE_JAX=1` is set" in caplog.text
    operator_default_under_kill_switch = np.asarray(
        dataset().psf_precision_operator_from()
    )

    monkeypatch.delenv("PYAUTO_DISABLE_JAX", raising=False)
    operator_via_numpy = np.asarray(
        dataset().psf_precision_operator_from(method="numpy")
    )

    np.testing.assert_array_equal(operator_under_kill_switch, operator_via_numpy)

    pytest.importorskip("finufft")

    np.testing.assert_array_equal(
        operator_default_under_kill_switch,
        np.asarray(dataset().psf_precision_operator_from()),
    )


def _interferometer_for_precision_operator(mask_2d_7x7, transformer_class):
    n_visibilities = 5
    rng = np.random.default_rng(seed=0)

    return aa.Interferometer(
        data=aa.Visibilities(
            visibilities=rng.normal(size=(n_visibilities, 2)).astype(np.float64)
        ),
        noise_map=aa.VisibilitiesNoiseMap(
            visibilities=np.ones((n_visibilities, 2), dtype=np.float64)
        ),
        uv_wavelengths=rng.normal(size=(n_visibilities, 2)).astype(np.float64),
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer_class,
    )


def test__psf_precision_operator_from__nufft_default_matches_the_numpy_brute_force(
    mask_2d_7x7,
):
    dataset = _interferometer_for_precision_operator(
        mask_2d_7x7, transformer.TransformerDFT
    )

    operator_via_numpy = np.asarray(dataset.psf_precision_operator_from(method="numpy"))
    operator_default = np.asarray(dataset.psf_precision_operator_from())

    # Mixed tolerance: a type-1 NUFFT bounds its error against the sum of the weights, so the
    # near-zero entries carry no relative accuracy guarantee and need the absolute floor.
    np.testing.assert_allclose(
        operator_default,
        operator_via_numpy,
        rtol=1.0e-10,
        atol=1.0e-10 * np.abs(operator_via_numpy[0, 0]),
    )

    # `nufft_chunk_size` is a memory ceiling, not an approximation.
    np.testing.assert_allclose(
        np.asarray(dataset.psf_precision_operator_from(nufft_chunk_size=2)),
        operator_default,
        rtol=1.0e-10,
        atol=1.0e-10 * np.abs(operator_via_numpy[0, 0]),
    )


def test__psf_precision_operator_from__eps_and_chunk_size_default_to_the_transformers(
    mask_2d_7x7, monkeypatch
):
    recorded = []

    original = aa.util.inversion_interferometer.nufft_precision_operator_from

    def spy(*args, eps, chunk_size, **kwargs):
        recorded.append((eps, chunk_size))
        return original(*args, eps=eps, chunk_size=chunk_size, **kwargs)

    monkeypatch.setattr(
        aa.util.inversion_interferometer, "nufft_precision_operator_from", spy
    )

    # A `TransformerNUFFT` has already chosen an accuracy and a memory ceiling; the precision
    # operator spreads the same visibilities with the same library, so it inherits them.
    dataset_nufft = _interferometer_for_precision_operator(
        mask_2d_7x7, transformer.TransformerNUFFT
    )
    dataset_nufft.transformer.eps = 1.0e-9
    dataset_nufft.transformer.chunk_size = 3

    dataset_nufft.psf_precision_operator_from()

    assert recorded[-1] == (1.0e-9, 3)

    # A `TransformerDFT` has neither, so the builder's own defaults are used.
    _interferometer_for_precision_operator(
        mask_2d_7x7, transformer.TransformerDFT
    ).psf_precision_operator_from()

    assert recorded[-1] == (1.0e-12, None)

    # An explicit value always wins over both.
    dataset_nufft.psf_precision_operator_from(eps=1.0e-11, nufft_chunk_size=4)

    assert recorded[-1] == (1.0e-11, 4)


def test__apply_sparse_operator__method_and_nufft_kwargs_reach_the_builder(mask_2d_7x7):
    dataset = _interferometer_for_precision_operator(
        mask_2d_7x7, transformer.TransformerDFT
    )

    operator_via_numpy = np.asarray(dataset.psf_precision_operator_from(method="numpy"))

    dataset_via_numpy = dataset.apply_sparse_operator(method="numpy")
    dataset_default = dataset.apply_sparse_operator()
    dataset_chunked = dataset.apply_sparse_operator(nufft_chunk_size=2, eps=1.0e-12)

    # The operator only keeps `Khat`, so the plumbing is checked through it: routing to the brute
    # force and to the NUFFT must give the same operator to the pin's tolerance.
    np.testing.assert_allclose(
        np.asarray(dataset_default.sparse_operator.khat_np),
        np.asarray(dataset_via_numpy.sparse_operator.khat_np),
        rtol=1.0e-10,
        atol=1.0e-10 * np.abs(operator_via_numpy[0, 0]),
    )
    np.testing.assert_allclose(
        np.asarray(dataset_chunked.sparse_operator.khat_np),
        np.asarray(dataset_default.sparse_operator.khat_np),
        rtol=1.0e-10,
        atol=1.0e-10 * np.abs(operator_via_numpy[0, 0]),
    )


def _random_interferometer(mask, transformer_class, n_visibilities=40, seed=5):
    rng = np.random.default_rng(seed=seed)
    data = rng.normal(size=n_visibilities) + 1j * rng.normal(size=n_visibilities)
    sigma = rng.uniform(0.5, 2.0, size=n_visibilities)

    return aa.Interferometer(
        data=aa.Visibilities(visibilities=data),
        noise_map=aa.VisibilitiesNoiseMap(visibilities=sigma + 1j * sigma),
        uv_wavelengths=rng.normal(size=(n_visibilities, 2)) * 5.0e4,
        real_space_mask=mask,
        transformer_class=transformer_class,
    )


def test__apply_sparse_operator__populates_data_term_and_noise_normalization(
    mask_2d_7x7,
):
    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerDFT)

    sparse_operator = dataset.apply_sparse_operator(use_jax=False).sparse_operator

    data = dataset.data.array
    noise_map = dataset.noise_map.array

    assert sparse_operator.data_term == np.sum(
        data.real**2.0 / noise_map.real**2.0
    ) + np.sum(data.imag**2.0 / noise_map.imag**2.0)
    assert (
        sparse_operator.noise_normalization
        == aa.util.fit.noise_normalization_complex_from(noise_map=noise_map)
    )


def test__apply_sparse_operator__complex64_data__data_term_is_reduced_in_complex128(
    mask_2d_7x7,
):
    n_visibilities = 7
    rng = np.random.default_rng(seed=1)
    uv_wavelengths = rng.normal(size=(n_visibilities, 2)) * 5.0e4

    values = np.full(n_visibilities, 10001.0 + 0.0j)
    sigma = np.full(n_visibilities, 1.0 + 1.0j)

    def dataset_from(dtype):
        return aa.Interferometer(
            data=aa.Visibilities(visibilities=np.asarray(values, dtype=dtype)),
            noise_map=aa.VisibilitiesNoiseMap(
                visibilities=np.asarray(sigma, dtype=dtype)
            ),
            uv_wavelengths=uv_wavelengths,
            real_space_mask=mask_2d_7x7,
            transformer_class=transformer.TransformerDFT,
        )

    dataset_c64 = dataset_from(np.complex64)
    assert dataset_c64.data.array.dtype == np.complex64

    data_term_c64 = dataset_c64.apply_sparse_operator(
        use_jax=False
    ).sparse_operator.data_term
    data_term_c128 = dataset_from(np.complex128).apply_sparse_operator(
        use_jax=False
    ).sparse_operator.data_term

    assert data_term_c128 == 700140007.0
    assert data_term_c64 == data_term_c128

    # The dataset itself is not promoted.
    assert dataset_c64.data.array.dtype == np.complex64

    pytest.importorskip("nufftax")

    terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        [(uv_wavelengths, dataset_c64.data.array, dataset_c64.noise_map.array)],
        real_space_mask=mask_2d_7x7,
    )

    assert terms.data_term == pytest.approx(data_term_c64, rel=1.0e-12)


def test__apply_sparse_operator_from_chunks__matches_apply_sparse_operator(
    interferometer_7_lop, mask_2d_7x7
):
    pytest.importorskip("nufftax")

    for dataset in (
        interferometer_7_lop,
        _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT),
        _random_interferometer(mask_2d_7x7, transformer.TransformerDFT),
    ):
        uv_wavelengths = dataset.uv_wavelengths
        data = dataset.data.array
        noise_map = dataset.noise_map.array
        n = uv_wavelengths.shape[0]

        edges = [0, 1, n // 2, n]
        chunks = [
            (uv_wavelengths[k0:k1], data[k0:k1], noise_map[k0:k1])
            for k0, k1 in zip(edges[:-1], edges[1:])
        ]

        dataset_one_shot = dataset.apply_sparse_operator()
        dataset_chunked = dataset.apply_sparse_operator_from_chunks(chunks)

        one_shot = dataset_one_shot.sparse_operator
        chunked = dataset_chunked.sparse_operator

        np.testing.assert_allclose(
            chunked.nufft_precision_operator,
            one_shot.nufft_precision_operator,
            rtol=1.0e-12,
            atol=1.0e-12 * np.abs(one_shot.nufft_precision_operator).max(),
        )
        np.testing.assert_allclose(
            chunked.dirty_image,
            one_shot.dirty_image,
            rtol=1.0e-12,
            atol=1.0e-12 * np.abs(one_shot.dirty_image).max(),
        )
        assert chunked.dirty_image.shape == one_shot.dirty_image.shape
        assert chunked.data_term == pytest.approx(one_shot.data_term, rel=1.0e-12)
        assert chunked.noise_normalization == pytest.approx(
            one_shot.noise_normalization, rel=1.0e-12
        )
        assert chunked.batch_size == one_shot.batch_size

        assert dataset_chunked.data is dataset.data
        assert dataset_chunked.transformer is dataset.transformer


def test__apply_sparse_operator_from_chunks__inversion_is_sparse_and_matches(
    mask_2d_7x7,
):
    pytest.importorskip("nufftax")

    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT)

    chunks = [
        (dataset.uv_wavelengths[k0:k1], dataset.data[k0:k1], dataset.noise_map[k0:k1])
        for k0, k1 in ((0, 13), (13, 40))
    ]

    grid = aa.Grid2D.from_mask(mask=mask_2d_7x7, over_sample_size=1)
    mesh = aa.mesh.Delaunay(pixels=9)
    image_mesh_grid = aa.image_mesh.Overlay(shape=(3, 3)).image_plane_mesh_grid_from(
        mask=mask_2d_7x7, adapt_data=None
    )
    mapper = aa.Mapper(
        interpolator=mesh.interpolator_from(
            source_plane_data_grid=grid, source_plane_mesh_grid=image_mesh_grid
        ),
        regularization=aa.reg.Constant(coefficient=1.0),
    )

    inversion_one_shot = aa.Inversion(
        dataset=dataset.apply_sparse_operator(), linear_obj_list=[mapper]
    )
    inversion_chunked = aa.Inversion(
        dataset=dataset.apply_sparse_operator_from_chunks(chunks),
        linear_obj_list=[mapper],
    )

    assert isinstance(inversion_chunked, aa.InversionInterferometerSparse)

    assert inversion_chunked.fast_chi_squared == pytest.approx(
        inversion_one_shot.fast_chi_squared, rel=1.0e-10
    )
    assert inversion_chunked.log_det_curvature_reg_matrix_term == pytest.approx(
        inversion_one_shot.log_det_curvature_reg_matrix_term, rel=1.0e-10
    )


def test__apply_sparse_operator_from_chunks__unequal_real_imag_noise__raises(
    mask_2d_7x7,
):
    pytest.importorskip("nufftax")

    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT)

    noise_map = dataset.noise_map.array.copy()
    noise_map[30] = noise_map[30].real + 1.5j * noise_map[30].real

    chunks = [
        (dataset.uv_wavelengths[k0:k1], dataset.data.array[k0:k1], noise_map[k0:k1])
        for k0, k1 in ((0, 20), (20, 40))
    ]

    with pytest.raises(aa.exc.DatasetException):
        dataset.apply_sparse_operator_from_chunks(chunks)


def test__apply_sparse_operator_from_chunks__phase_centre__raises(mask_2d_7x7):
    """
    A `phase_centre` would shift the operator's terms but not the retained `data`. Codex's
    example: a quarter-turn baseline with `d = -1j` makes the shifted sparse chi-squared of a
    unit point at the origin 0 while the residual against the retained data is 2.
    """
    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerDFT)

    chunks = [
        (dataset.uv_wavelengths, dataset.data.array, dataset.noise_map.array),
    ]

    with pytest.raises(aa.exc.DatasetException, match="from_stream"):
        dataset.apply_sparse_operator_from_chunks(chunks, phase_centre=(0.0, 1.0))

    # An explicit `phase_centre=None` (no shift) is accepted.
    dataset_sparse = dataset.apply_sparse_operator_from_chunks(
        chunks, phase_centre=None, method="numpy"
    )

    assert dataset_sparse.sparse_terms.phase_centre == (0.0, 0.0)


def _chunks_of(dataset, edges):
    return [
        (
            dataset.uv_wavelengths[k0:k1],
            dataset.data.array[k0:k1],
            dataset.noise_map.array[k0:k1],
        )
        for k0, k1 in zip(edges[:-1], edges[1:])
    ]


def test__from_stream__array_free_dataset_carries_terms_and_operator(mask_2d_7x7):
    pytest.importorskip("nufftax")

    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT)
    chunks = _chunks_of(dataset, [0, 13, 40])

    dataset_stream = aa.Interferometer.from_stream(chunks, mask_2d_7x7)

    assert dataset_stream.data is None
    assert dataset_stream.noise_map is None
    assert dataset_stream.uv_wavelengths is None
    assert dataset_stream.transformer is None
    assert dataset_stream.is_array_free
    assert dataset_stream.real_space_mask is mask_2d_7x7
    assert dataset_stream.mask is mask_2d_7x7
    assert dataset_stream.shape_slim is None

    terms = dataset_stream.sparse_terms

    assert terms.n_vis == 40
    assert terms.shape_native == mask_2d_7x7.shape_native
    assert terms.pixel_scales == mask_2d_7x7.pixel_scales
    assert terms.origin == mask_2d_7x7.origin
    assert terms.eps == 1.0e-12
    assert terms.transformer_class_name == "TransformerNUFFT"
    assert terms.mask_fingerprint == (
        aa.util.inversion_interferometer.mask_fingerprint_from(mask_2d_7x7)
    )

    one_shot = dataset.apply_sparse_operator().sparse_operator

    assert dataset_stream.sparse_operator.data_term == pytest.approx(
        one_shot.data_term, rel=1.0e-12
    )
    assert dataset_stream.sparse_operator.noise_normalization == pytest.approx(
        one_shot.noise_normalization, rel=1.0e-12
    )

    dataset_terms = aa.Interferometer.from_sparse_terms(terms, mask_2d_7x7)

    assert dataset_terms.transformer is None
    assert dataset_terms.data is None
    assert dataset_terms.sparse_terms is terms
    assert dataset_terms.sparse_operator.data_term == terms.data_term


def test__from_sparse_terms__mask_shape_mismatch__raises(mask_2d_7x7):
    pytest.importorskip("nufftax")

    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT)
    terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_of(dataset, [0, 40]), real_space_mask=mask_2d_7x7
    )

    other_mask = aa.Mask2D.circular(shape_native=(10, 10), pixel_scales=1.0, radius=3.0)

    with pytest.raises(aa.exc.DatasetException):
        aa.Interferometer.from_sparse_terms(terms, other_mask)


def test__from_sparse_terms__mask_pixel_scales_and_origin_mismatch__raises(mask_2d_7x7):
    pytest.importorskip("nufftax")

    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT)
    terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_of(dataset, [0, 40]), real_space_mask=mask_2d_7x7
    )

    # Same shape_native, different pixel_scales / origin.
    for name, kwargs in (
        ("pixel_scales", dict(pixel_scales=2.0 * mask_2d_7x7.pixel_scales[0])),
        (
            "origin",
            dict(pixel_scales=mask_2d_7x7.pixel_scales, origin=(0.5, -0.5)),
        ),
    ):
        other_mask = aa.Mask2D(mask=np.asarray(mask_2d_7x7), **kwargs)

        with pytest.raises(aa.exc.DatasetException, match=name):
            aa.Interferometer.from_sparse_terms(terms, other_mask)

    # Unrecorded provenance skips the check.
    terms_unrecorded = dataclasses.replace(terms, pixel_scales=None, origin=None)
    aa.Interferometer.from_sparse_terms(
        terms_unrecorded,
        aa.Mask2D(mask=np.asarray(mask_2d_7x7), pixel_scales=5.0, origin=(1.0, 1.0)),
    )


def test__from_sparse_terms__mask_with_different_masked_pixels__raises(mask_2d_7x7):
    """
    A mask with the same `shape_native`, `pixel_scales` and `origin` as the one the terms were
    accumulated on, but one pixel flipped, is refused through the mask fingerprint
    (PyAutoArray#707).
    """
    pytest.importorskip("nufftax")

    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT)
    terms = aa.util.inversion_interferometer.sparse_terms_from_chunks(
        _chunks_of(dataset, [0, 40]), real_space_mask=mask_2d_7x7
    )

    mask_values = np.asarray(mask_2d_7x7).copy()
    mask_values[3, 3] = not mask_values[3, 3]
    other_mask = aa.Mask2D(
        mask=mask_values,
        pixel_scales=mask_2d_7x7.pixel_scales,
        origin=mask_2d_7x7.origin,
    )

    with pytest.raises(aa.exc.DatasetException, match="fingerprint"):
        aa.Interferometer.from_sparse_terms(terms, other_mask)

    # An unrecorded fingerprint skips the check.
    aa.Interferometer.from_sparse_terms(
        dataclasses.replace(terms, mask_fingerprint=None), other_mask
    )


def test__array_free__array_properties_raise_typed_exception(mask_2d_7x7):
    pytest.importorskip("nufftax")

    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT)
    dataset_stream = aa.Interferometer.from_stream(
        _chunks_of(dataset, [0, 40]), mask_2d_7x7
    )

    for name in (
        "amplitudes",
        "phases",
        "uv_distances",
        "dirty_image",
        "signal_to_noise_map",
    ):
        with pytest.raises(aa.exc.DatasetException, match="array-free"):
            getattr(dataset_stream, name)

    # The natural-weighted dirty noise level, noise map and S/N map need only the sparse terms.
    assert dataset_stream.dirty_noise_level == pytest.approx(
        dataset.dirty_noise_level, rel=1.0e-10
    )
    assert dataset_stream.dirty_noise_map.shape_native == (7, 7)
    assert dataset_stream.dirty_signal_to_noise_map.shape_native == (7, 7)

    with pytest.raises(aa.exc.DatasetException, match="array-free"):
        dataset_stream.psf_precision_operator_from()

    with pytest.raises(aa.exc.DatasetException, match="array-free"):
        dataset_stream.apply_sparse_operator()

    with pytest.raises(aa.exc.DatasetException, match="array-free"):
        dataset_stream.apply_sparse_operator_from_chunks(_chunks_of(dataset, [0, 40]))


def test__dirty_image_natural_and_dirty_beam__stream_and_in_memory_agree(
    mask_2d_7x7,
):
    pytest.importorskip("nufftax")

    for transformer_class in (transformer.TransformerNUFFT, transformer.TransformerDFT):
        dataset = _random_interferometer(mask_2d_7x7, transformer_class)

        dataset_stream = aa.Interferometer.from_stream(
            _chunks_of(dataset, [0, 7, 40]),
            mask_2d_7x7,
            transformer_class=transformer_class,
        )

        weights = dataset.noise_map.array.real**-2.0

        # The in-memory path computes the images from its arrays (no `sparse_terms`).
        assert getattr(dataset, "sparse_terms", None) is None

        for name in ("dirty_image_natural", "dirty_beam"):
            in_memory = getattr(dataset, name)
            streamed = getattr(dataset_stream, name)

            assert streamed.shape_native == (7, 7)
            np.testing.assert_allclose(
                streamed.array,
                in_memory.array,
                rtol=1.0e-12,
                atol=1.0e-12 * np.abs(in_memory.array).max(),
                err_msg=name,
            )

        # The natural dirty image is the weighted adjoint normalised by sum(w), not the
        # unweighted `dirty_image`, which is unchanged.
        np.testing.assert_allclose(
            dataset.dirty_image_natural.array * np.sum(weights),
            dataset.apply_sparse_operator().sparse_operator.dirty_image,
            rtol=1.0e-10,
            atol=1.0e-10 * np.abs(dataset.dirty_image_natural.array).max() * np.sum(weights),
        )
        np.testing.assert_array_equal(
            dataset.dirty_image.array,
            dataset.transformer.image_from(visibilities=dataset.data).array,
        )


def test__apply_sparse_operator_from_chunks__result_carries_sparse_terms(mask_2d_7x7):
    pytest.importorskip("nufftax")

    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT)

    dataset_chunked = dataset.apply_sparse_operator_from_chunks(
        _chunks_of(dataset, [0, 20, 40])
    )

    terms = dataset_chunked.sparse_terms

    assert isinstance(terms, aa.SparseTerms)
    assert terms.n_vis == 40
    assert terms.transformer_class_name == "TransformerNUFFT"
    assert terms.data_term == dataset_chunked.sparse_operator.data_term

    # The in-memory `apply_sparse_operator` path records no terms.
    assert dataset.apply_sparse_operator().sparse_terms is None


def _delaunay_mapper(mask):
    grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=1)
    mesh = aa.mesh.Delaunay(pixels=9)
    image_mesh_grid = aa.image_mesh.Overlay(shape=(3, 3)).image_plane_mesh_grid_from(
        mask=mask, adapt_data=None
    )
    return aa.Mapper(
        interpolator=mesh.interpolator_from(
            source_plane_data_grid=grid, source_plane_mesh_grid=image_mesh_grid
        ),
        regularization=aa.reg.Constant(coefficient=1.0),
    )


def _assert_sparse_fits_match(dataset_a, dataset_b, mapper, rel):
    inversion_a = aa.Inversion(dataset=dataset_a, linear_obj_list=[mapper])
    inversion_b = aa.Inversion(dataset=dataset_b, linear_obj_list=[mapper])

    assert isinstance(inversion_a, aa.InversionInterferometerSparse)
    assert isinstance(inversion_b, aa.InversionInterferometerSparse)

    for name in (
        "fast_chi_squared",
        "regularization_term",
        "log_det_curvature_reg_matrix_term",
        "log_det_regularization_matrix_term",
    ):
        assert float(getattr(inversion_a, name)) == pytest.approx(
            float(getattr(inversion_b, name)), rel=rel
        ), name

    log_evidence_a = aa.m.MockFitInterferometer(
        dataset=dataset_a, inversion=inversion_a
    ).log_evidence
    log_evidence_b = aa.m.MockFitInterferometer(
        dataset=dataset_b, inversion=inversion_b
    ).log_evidence

    assert float(log_evidence_a) == pytest.approx(float(log_evidence_b), rel=rel)


def test__from_stream__phase_centre__matches_pre_shifted_in_memory_dataset(
    mask_2d_7x7,
):
    pytest.importorskip("nufftax")

    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT)

    phase_centre = (0.4, -0.9)

    dataset_stream = aa.Interferometer.from_stream(
        _chunks_of(dataset, [0, 13, 40]), mask_2d_7x7, phase_centre=phase_centre
    )

    assert dataset_stream.is_array_free
    assert dataset_stream.sparse_terms.phase_centre == phase_centre

    uv_wavelengths = dataset.uv_wavelengths
    m0, l0 = np.deg2rad(np.asarray(phase_centre) / 3600.0)
    # The shift is in the image frame, where the MeasurementSet `v` is negated (#735).
    data_shifted = dataset.data.array * np.exp(
        2j * np.pi * (uv_wavelengths[:, 0] * l0 - uv_wavelengths[:, 1] * m0)
    )

    dataset_shifted = aa.Interferometer(
        data=aa.Visibilities(visibilities=data_shifted),
        noise_map=dataset.noise_map,
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerNUFFT,
    ).apply_sparse_operator()

    stream = dataset_stream.sparse_operator
    shifted = dataset_shifted.sparse_operator

    np.testing.assert_allclose(
        stream.dirty_image,
        shifted.dirty_image,
        rtol=1.0e-12,
        atol=1.0e-12 * np.abs(shifted.dirty_image).max(),
    )
    assert stream.data_term == pytest.approx(shifted.data_term, rel=1.0e-12)
    assert stream.noise_normalization == pytest.approx(
        shifted.noise_normalization, rel=1.0e-12
    )

    _assert_sparse_fits_match(
        dataset_stream, dataset_shifted, _delaunay_mapper(mask_2d_7x7), rel=1.0e-10
    )

    # The unshifted stream records a zero phase centre, so the two cannot be summed.
    dataset_unshifted = aa.Interferometer.from_stream(
        _chunks_of(dataset, [0, 40]), mask_2d_7x7
    )

    assert dataset_unshifted.sparse_terms.phase_centre == (0.0, 0.0)

    with pytest.raises(aa.exc.InversionException, match="phase_centre"):
        dataset_stream.sparse_terms + dataset_unshifted.sparse_terms


def test__from_sparse_terms__sum_of_per_channel_terms_matches_in_memory_mfs(
    mask_2d_7x7,
):
    pytest.importorskip("nufftax")

    channels = [
        _random_interferometer(
            mask_2d_7x7,
            transformer.TransformerNUFFT,
            n_visibilities=n_visibilities,
            seed=seed,
        )
        for n_visibilities, seed in ((40, 21), (23, 22), (31, 23))
    ]

    per_channel_terms = [
        aa.Interferometer.from_stream(
            _chunks_of(channel, [0, 10, channel.uv_wavelengths.shape[0]]),
            mask_2d_7x7,
        ).sparse_terms
        for channel in channels
    ]

    dataset_mfs_stream = aa.Interferometer.from_sparse_terms(
        sum(per_channel_terms), real_space_mask=mask_2d_7x7
    )

    assert dataset_mfs_stream.is_array_free
    assert dataset_mfs_stream.sparse_terms.n_vis == 94

    dataset_mfs_memory = aa.Interferometer(
        data=aa.Visibilities(
            visibilities=np.concatenate([channel.data.array for channel in channels])
        ),
        noise_map=aa.VisibilitiesNoiseMap(
            visibilities=np.concatenate(
                [channel.noise_map.array for channel in channels]
            )
        ),
        uv_wavelengths=np.concatenate([channel.uv_wavelengths for channel in channels]),
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerNUFFT,
    ).apply_sparse_operator()

    stream = dataset_mfs_stream.sparse_operator
    memory = dataset_mfs_memory.sparse_operator

    np.testing.assert_allclose(
        stream.nufft_precision_operator,
        memory.nufft_precision_operator,
        rtol=1.0e-12,
        atol=1.0e-12 * np.abs(memory.nufft_precision_operator).max(),
    )
    np.testing.assert_allclose(
        stream.dirty_image,
        memory.dirty_image,
        rtol=1.0e-12,
        atol=1.0e-12 * np.abs(memory.dirty_image).max(),
    )
    assert stream.data_term == pytest.approx(memory.data_term, rel=1.0e-12)
    assert stream.noise_normalization == pytest.approx(
        memory.noise_normalization, rel=1.0e-12
    )

    _assert_sparse_fits_match(
        dataset_mfs_stream,
        dataset_mfs_memory,
        _delaunay_mapper(mask_2d_7x7),
        rel=1.0e-10,
    )


def _asymmetric_interferometer(mask, transformer_class, fraction, n_visibilities=40):
    """
    `_random_interferometer` with the imaginary sigma of every visibility set to the real
    sigma times `1 - fraction` or `1 / (1 - fraction)` (random choice), so every visibility has
    a fractional real/imag asymmetry of exactly `fraction` -- noise-estimator scatter at 2 %.
    """
    dataset = _random_interferometer(
        mask, transformer_class, n_visibilities=n_visibilities
    )

    sigma = dataset.noise_map.array.real
    sign = np.random.default_rng(seed=7).choice([-1.0, 1.0], size=n_visibilities)
    factor = np.where(sign > 0, 1.0 / (1.0 - fraction), 1.0 - fraction)

    return aa.Interferometer(
        data=dataset.data,
        noise_map=aa.VisibilitiesNoiseMap(visibilities=sigma + 1j * sigma * factor),
        uv_wavelengths=dataset.uv_wavelengths,
        real_space_mask=mask,
        transformer_class=transformer_class,
    )


def _log_evidence_of(dataset, mapper):
    inversion = aa.Inversion(dataset=dataset, linear_obj_list=[mapper])

    return inversion, float(
        aa.m.MockFitInterferometer(dataset=dataset, inversion=inversion).log_evidence
    )


def test__apply_sparse_operator__pool_noise_map__returns_pooled_dataset_matching_mapping(
    mask_2d_7x7,
):
    dataset = _asymmetric_interferometer(
        mask_2d_7x7, transformer.TransformerDFT, fraction=0.02
    )

    # The default still refuses unequal sigmas.
    with pytest.raises(aa.exc.DatasetException, match="pool_noise_map=True"):
        dataset.apply_sparse_operator(use_jax=False)

    dataset_sparse = dataset.apply_sparse_operator(use_jax=False, pool_noise_map=True)

    noise_map_pooled = aa.util.inversion_interferometer.noise_map_pooled_from(
        dataset.noise_map
    )

    # The returned dataset carries the pooled noise-map, so its dense statistics describe the
    # same noise model as the cached sparse scalars.
    np.testing.assert_array_equal(dataset_sparse.noise_map.array, noise_map_pooled)
    assert dataset_sparse.sparse_operator.noise_normalization == (
        aa.util.fit.noise_normalization_complex_from(noise_map=noise_map_pooled)
    )

    dataset_pooled = aa.Interferometer(
        data=dataset.data,
        noise_map=aa.VisibilitiesNoiseMap(visibilities=noise_map_pooled),
        uv_wavelengths=dataset.uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerDFT,
    )

    mapper = _delaunay_mapper(mask_2d_7x7)

    inversion_sparse, log_evidence_sparse = _log_evidence_of(dataset_sparse, mapper)
    inversion_mapping, log_evidence_mapping = _log_evidence_of(dataset_pooled, mapper)

    assert isinstance(inversion_sparse, aa.InversionInterferometerSparse)
    assert isinstance(inversion_mapping, aa.InversionInterferometerMapping)

    assert log_evidence_sparse == pytest.approx(log_evidence_mapping, rel=1.0e-8)


def test__apply_sparse_operator__pool_noise_map__approximation_size_at_two_percent(
    mask_2d_7x7,
):
    """
    Documentation pin of what pooling costs when the sigmas really are unequal: the pooled
    sparse fit against the exact dense `InversionInterferometerMapping` fit of the unpooled
    data, at a 2 % real/imag asymmetry on 40 visibilities.

    Measured (2026-10-07, test config): the pooled log-evidence is 9.9e-3 nats (7.7e-5
    relative) above the unpooled one. Redrawing which visibilities have the larger imaginary
    sigma (sign seeds 0-7) spreads it over 0.010-0.096 nats in magnitude (at most 7.4e-4
    relative), because most of it is chi-squared and image-dependent: each visibility's real
    and imaginary residuals are weighted by the pooled rather than their own sigma, an error
    first order in the asymmetry and random in sign. The pooled `noise_normalization` adds a
    fixed second-order shift (8.2e-3 nats here). This is why the log-evidences of a pooled and
    an unpooled fit of the same data must not be compared; the bounds below only pin the order
    of magnitude.
    """
    dataset = _asymmetric_interferometer(
        mask_2d_7x7, transformer.TransformerDFT, fraction=0.02
    )

    mapper = _delaunay_mapper(mask_2d_7x7)

    _, log_evidence_unpooled_mapping = _log_evidence_of(dataset, mapper)
    _, log_evidence_pooled_sparse = _log_evidence_of(
        dataset.apply_sparse_operator(use_jax=False, pool_noise_map=True), mapper
    )

    difference = abs(log_evidence_pooled_sparse - log_evidence_unpooled_mapping)

    assert 1.0e-3 < difference < 1.0e-1


def test__apply_sparse_operator__pool_noise_map__equal_sigmas_unchanged_and_silent(
    mask_2d_7x7, caplog
):
    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerDFT)

    with caplog.at_level("INFO"):
        dataset_pooled = dataset.apply_sparse_operator(
            use_jax=False, pool_noise_map=True
        )

    assert not any("pooled" in record.getMessage() for record in caplog.records)

    dataset_default = dataset.apply_sparse_operator(use_jax=False)

    np.testing.assert_array_equal(
        dataset_pooled.noise_map.array, dataset.noise_map.array
    )
    np.testing.assert_array_equal(
        dataset_pooled.sparse_operator.dirty_image,
        dataset_default.sparse_operator.dirty_image,
    )
    assert (
        dataset_pooled.sparse_operator.data_term
        == dataset_default.sparse_operator.data_term
    )
    assert (
        dataset_pooled.sparse_operator.noise_normalization
        == dataset_default.sparse_operator.noise_normalization
    )


def test__from_stream__pool_noise_map__matches_pre_pooled_stream(mask_2d_7x7):
    dataset = _asymmetric_interferometer(
        mask_2d_7x7, transformer.TransformerDFT, fraction=0.02
    )

    kwargs = dict(transformer_class=transformer.TransformerDFT, method="numpy")

    with pytest.raises(aa.exc.DatasetException):
        aa.Interferometer.from_stream(
            _chunks_of(dataset, [0, 13, 40]), mask_2d_7x7, **kwargs
        )

    dataset_stream = aa.Interferometer.from_stream(
        _chunks_of(dataset, [0, 13, 40]), mask_2d_7x7, pool_noise_map=True, **kwargs
    )

    noise_map_pooled = aa.util.inversion_interferometer.noise_map_pooled_from(
        dataset.noise_map
    )

    chunks_pre_pooled = [
        (uv_wavelengths, data, noise_map_pooled[k0:k1])
        for (uv_wavelengths, data, _), (k0, k1) in zip(
            _chunks_of(dataset, [0, 13, 40]), ((0, 13), (13, 40))
        )
    ]

    dataset_pre_pooled = aa.Interferometer.from_stream(
        chunks_pre_pooled, mask_2d_7x7, **kwargs
    )

    np.testing.assert_array_equal(
        dataset_stream.sparse_terms.nufft_precision_operator,
        dataset_pre_pooled.sparse_terms.nufft_precision_operator,
    )
    np.testing.assert_array_equal(
        dataset_stream.sparse_terms.dirty_image_native,
        dataset_pre_pooled.sparse_terms.dirty_image_native,
    )
    assert dataset_stream.sparse_terms.data_term == (
        dataset_pre_pooled.sparse_terms.data_term
    )
    assert dataset_stream.sparse_terms.noise_normalization == (
        dataset_pre_pooled.sparse_terms.noise_normalization
    )


def test__apply_sparse_operator_from_chunks__pool_noise_map__raises(mask_2d_7x7):
    dataset = _asymmetric_interferometer(
        mask_2d_7x7, transformer.TransformerDFT, fraction=0.02
    )

    with pytest.raises(aa.exc.DatasetException, match="noise_map_pooled_from"):
        dataset.apply_sparse_operator_from_chunks(
            _chunks_of(dataset, [0, 40]), pool_noise_map=True, method="numpy"
        )


def _primary_beam_from(mask, seed=8):
    """A non-trivial primary beam on the unmasked pixels of `mask`, with values in (0.2, 1]."""
    return aa.Array2D(
        values=np.random.default_rng(seed=seed).uniform(
            0.2, 1.0, size=mask.pixels_in_mask
        ),
        mask=mask,
    )


def _assert_carries_primary_beam(dataset, primary_beam_slim):
    assert np.array_equal(dataset.primary_beam_slim, primary_beam_slim)
    assert np.array_equal(dataset.sparse_operator.primary_beam_slim, primary_beam_slim)

    if dataset.transformer is not None:
        assert np.array_equal(dataset.transformer.primary_beam_slim, primary_beam_slim)


def test__primary_beam__native_and_slim_accepted_and_applied_to_the_transformer(
    mask_2d_7x7,
):
    primary_beam = _primary_beam_from(mask_2d_7x7)

    for value in (
        primary_beam,
        primary_beam.native,
        primary_beam.array,
        primary_beam.native.array,
    ):
        dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerDFT)
        dataset = aa.Interferometer(
            data=dataset.data,
            noise_map=dataset.noise_map,
            uv_wavelengths=dataset.uv_wavelengths,
            real_space_mask=mask_2d_7x7,
            transformer_class=transformer.TransformerDFT,
            primary_beam=value,
        )

        assert dataset.primary_beam_slim.shape == (mask_2d_7x7.pixels_in_mask,)
        assert np.array_equal(dataset.primary_beam_slim, primary_beam.array)
        assert np.array_equal(
            dataset.transformer.primary_beam_slim, primary_beam.array
        )

    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerDFT)

    assert dataset.primary_beam is None
    assert dataset.primary_beam_slim is None
    assert dataset.transformer.primary_beam_slim is None


def test__primary_beam__shape_mismatch__raises(mask_2d_7x7):
    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerDFT)

    for value in (np.ones((5, 5)), np.ones(mask_2d_7x7.pixels_in_mask + 1)):
        with pytest.raises(aa.exc.DatasetException):
            aa.Interferometer(
                data=dataset.data,
                noise_map=dataset.noise_map,
                uv_wavelengths=dataset.uv_wavelengths,
                real_space_mask=mask_2d_7x7,
                transformer_class=transformer.TransformerDFT,
                primary_beam=value,
            )


def test__primary_beam__zero_unmasked_value__warns(mask_2d_7x7):
    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerDFT)

    primary_beam = _primary_beam_from(mask_2d_7x7).array.copy()
    primary_beam[0] = 0.0

    with pytest.warns(UserWarning, match="primary beam"):
        dataset_beamed = aa.Interferometer(
            data=dataset.data,
            noise_map=dataset.noise_map,
            uv_wavelengths=dataset.uv_wavelengths,
            real_space_mask=mask_2d_7x7,
            transformer_class=transformer.TransformerDFT,
            primary_beam=primary_beam,
        )

    # No floor is applied.
    assert dataset_beamed.primary_beam_slim[0] == 0.0

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        aa.Interferometer(
            data=dataset.data,
            noise_map=dataset.noise_map,
            uv_wavelengths=dataset.uv_wavelengths,
            real_space_mask=mask_2d_7x7,
            transformer_class=transformer.TransformerDFT,
            primary_beam=_primary_beam_from(mask_2d_7x7),
        )


def test__primary_beam__dirty_image_and_dirty_beam_unchanged(mask_2d_7x7):
    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerDFT)

    dataset_beamed = aa.Interferometer(
        data=dataset.data,
        noise_map=dataset.noise_map,
        uv_wavelengths=dataset.uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerDFT,
        primary_beam=_primary_beam_from(mask_2d_7x7),
    )

    for name in ("dirty_image", "dirty_image_natural", "dirty_beam"):
        assert np.array_equal(
            getattr(dataset_beamed, name).array, getattr(dataset, name).array
        ), name

    sparse = dataset.apply_sparse_operator(use_jax=False).sparse_operator
    sparse_beamed = dataset_beamed.apply_sparse_operator(use_jax=False).sparse_operator

    assert np.array_equal(sparse_beamed.dirty_image, sparse.dirty_image)
    assert np.array_equal(
        sparse_beamed.nufft_precision_operator, sparse.nufft_precision_operator
    )
    assert sparse_beamed.data_term == sparse.data_term
    assert sparse.primary_beam_slim is None


def test__primary_beam__propagates_through_every_reconstruction_site(
    mask_2d_7x7, tmp_path
):
    pytest.importorskip("nufftax")

    primary_beam = _primary_beam_from(mask_2d_7x7)

    dataset = _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT)
    dataset = aa.Interferometer(
        data=dataset.data,
        noise_map=dataset.noise_map,
        uv_wavelengths=dataset.uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerNUFFT,
        primary_beam=primary_beam,
    )

    # apply_sparse_operator.
    _assert_carries_primary_beam(
        dataset.apply_sparse_operator(use_jax=False), primary_beam.array
    )

    # The pooled-noise branch.
    _assert_carries_primary_beam(
        dataset.apply_sparse_operator(use_jax=False, pool_noise_map=True),
        primary_beam.array,
    )

    # apply_sparse_operator_from_chunks.
    chunks = _chunks_of(dataset, [0, 13, 40])

    _assert_carries_primary_beam(
        dataset.apply_sparse_operator_from_chunks(chunks), primary_beam.array
    )

    # from_stream and from_sparse_terms (array-free).
    dataset_stream = aa.Interferometer.from_stream(
        _chunks_of(dataset, [0, 13, 40]), mask_2d_7x7, primary_beam=primary_beam
    )

    _assert_carries_primary_beam(dataset_stream, primary_beam.array)

    dataset_terms = aa.Interferometer.from_sparse_terms(
        dataset_stream.sparse_terms, mask_2d_7x7, primary_beam=primary_beam.native
    )

    _assert_carries_primary_beam(dataset_terms, primary_beam.array)

    # from_fits with a primary_beam_path.
    from astropy.io import fits

    paths = {}

    for name, values in (
        ("data", np.stack([dataset.data.array.real, dataset.data.array.imag], 1)),
        (
            "noise_map",
            np.stack([dataset.noise_map.array.real, dataset.noise_map.array.imag], 1),
        ),
        ("uv_wavelengths", dataset.uv_wavelengths),
        ("primary_beam", primary_beam.native.array),
    ):
        paths[name] = tmp_path / f"{name}.fits"
        fits.PrimaryHDU(data=values).writeto(paths[name], overwrite=True)

    dataset_fits = aa.Interferometer.from_fits(
        data_path=paths["data"],
        noise_map_path=paths["noise_map"],
        uv_wavelengths_path=paths["uv_wavelengths"],
        real_space_mask=mask_2d_7x7,
        primary_beam_path=paths["primary_beam"],
        orientation="native",
    )

    assert np.array_equal(dataset_fits.primary_beam_slim, primary_beam.array)
    assert np.array_equal(
        dataset_fits.transformer.primary_beam_slim, primary_beam.array
    )

    # A precomputed operator without a primary beam picks up the dataset's.
    operator = (
        _random_interferometer(mask_2d_7x7, transformer.TransformerNUFFT)
        .apply_sparse_operator(use_jax=False)
        .sparse_operator
    )

    dataset_cached = aa.Interferometer(
        data=dataset.data,
        noise_map=dataset.noise_map,
        uv_wavelengths=dataset.uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerNUFFT,
        sparse_operator=operator,
        primary_beam=primary_beam,
    )

    _assert_carries_primary_beam(dataset_cached, primary_beam.array)
    assert operator.primary_beam_slim is None


def _large_interferometer_inputs(n_visibilities=10_001):
    data = aa.Visibilities(visibilities=np.ones(n_visibilities) + 1j)
    noise_map = aa.VisibilitiesNoiseMap(
        visibilities=np.ones(n_visibilities) + 1j * np.ones(n_visibilities)
    )
    uv_wavelengths = (
        np.random.default_rng(seed=1).normal(size=(n_visibilities, 2)) * 1000.0
    )
    return data, noise_map, uv_wavelengths


def test__apply_setup__sparse_wtilde_attaches_operator_and_keeps_transformer(
    interferometer_7,
):
    for setup_id in ("numba_cpu_sparse_fp64_wtilde", "jax_gpu_sparse_fp64_wtilde"):
        dataset = interferometer_7.apply_setup(setup=setup_id)

        assert isinstance(dataset.sparse_operator, aa.InterferometerSparseOperator)
        assert type(dataset.transformer) is transformer.TransformerDFT
        assert dataset.setup.setup_id == setup_id

    # The operator equals the one apply_sparse_operator builds.
    dataset = interferometer_7.apply_setup(setup="numba_cpu_sparse_fp64_wtilde")
    reference = interferometer_7.apply_sparse_operator()

    assert dataset.sparse_operator.dirty_image == pytest.approx(
        reference.sparse_operator.dirty_image, 1.0e-8
    )


def test__apply_setup__nufft_uses_nufft_transformer_and_drops_operator(
    interferometer_7,
):
    dataset = interferometer_7.apply_sparse_operator().apply_setup(
        setup="jax_cpu_dense_fp64_nufft"
    )

    assert type(dataset.transformer) is transformer.TransformerNUFFT
    assert dataset.sparse_operator is None
    assert dataset.setup.setup_id == "jax_cpu_dense_fp64_nufft"


def test__apply_setup__idempotent(interferometer_7):
    dataset = interferometer_7.apply_setup(setup="numba_cpu_sparse_fp64_wtilde")

    assert dataset.apply_setup(setup="numba_cpu_sparse_fp64_wtilde") is dataset

    setup_auto = aa.Setup.from_setup_id(
        "numba_cpu_sparse_fp64_wtilde", rule_id="pulse-decision"
    )
    dataset_auto = dataset.apply_setup(setup=setup_auto)

    assert dataset_auto.setup == setup_auto
    assert dataset_auto.sparse_operator is dataset.sparse_operator

    dataset_nufft = interferometer_7.apply_setup(setup="jax_cpu_dense_fp64_nufft")

    assert dataset_nufft.apply_setup(setup="jax_cpu_dense_fp64_nufft") is dataset_nufft


def test__apply_setup__carried_by_apply_sparse_operator(interferometer_7):
    dataset = interferometer_7.apply_setup(setup="jax_cpu_dense_fp64_nufft")

    assert dataset.apply_sparse_operator().setup == dataset.setup
    assert (
        dataset.apply_sparse_operator(pool_noise_map=True).setup == dataset.setup
    )


def test__setup__supersedes_dft_visibilities_limit(mask_2d_7x7):
    data, noise_map, uv_wavelengths = _large_interferometer_inputs()

    # Without a setup the guard is unchanged.
    with pytest.raises(aa.exc.DatasetException):
        aa.Interferometer(
            data=data,
            noise_map=noise_map,
            uv_wavelengths=uv_wavelengths,
            real_space_mask=mask_2d_7x7,
            transformer_class=transformer.TransformerDFT,
        )

    # A nufft setup decides the transformer: NUFFT, not the DFT.
    dataset = aa.Interferometer(
        data=data,
        noise_map=noise_map,
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerDFT,
        setup="jax_cpu_dense_fp64_nufft",
    )

    assert type(dataset.transformer) is transformer.TransformerNUFFT

    # Any setup supersedes the guard; a wtilde setup keeps the transformer it is given.
    dataset = aa.Interferometer(
        data=data,
        noise_map=noise_map,
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerDFT,
        setup=aa.Setup.from_setup_id("numba_cpu_sparse_fp64_wtilde"),
    )

    assert type(dataset.transformer) is transformer.TransformerDFT
    assert dataset.setup.setup_id == "numba_cpu_sparse_fp64_wtilde"

    # apply_setup on a large DFT dataset (built with the guard off) never raises it.
    dataset = aa.Interferometer(
        data=data,
        noise_map=noise_map,
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerDFT,
        raise_error_dft_visibilities_limit=False,
    ).apply_setup(setup="jax_cpu_dense_fp64_nufft")

    assert type(dataset.transformer) is transformer.TransformerNUFFT


def test__from_fits__setup_supersedes_dft_visibilities_limit(tmp_path, mask_2d_7x7):
    from astropy.io import fits

    n_visibilities = 10_001
    paths = []
    for name in ("data", "noise_map", "uv_wavelengths"):
        path = tmp_path / f"{name}.fits"
        fits.PrimaryHDU(data=np.ones((n_visibilities, 2))).writeto(path)
        paths.append(path)

    dataset = aa.Interferometer.from_fits(
        data_path=paths[0],
        noise_map_path=paths[1],
        uv_wavelengths_path=paths[2],
        real_space_mask=mask_2d_7x7,
        transformer_class=transformer.TransformerDFT,
        setup="jax_cpu_dense_fp64_nufft",
    )

    assert type(dataset.transformer) is transformer.TransformerNUFFT
    assert dataset.setup.setup_id == "jax_cpu_dense_fp64_nufft"


def test__apply_setup__array_free_dataset(mask_2d_7x7, interferometer_7):
    chunks = [
        (
            interferometer_7.uv_wavelengths,
            interferometer_7.data.array,
            interferometer_7.noise_map.array,
        )
    ]
    dataset = aa.Interferometer.from_stream(chunks, real_space_mask=mask_2d_7x7)

    # The operator it carries already matches a sparse setup.
    dataset_sparse = dataset.apply_setup(setup="numba_cpu_sparse_fp64_wtilde")

    assert dataset_sparse.sparse_operator is dataset.sparse_operator

    # A dense setup needs the visibilities it does not have.
    with pytest.raises(aa.exc.DatasetException):
        dataset.apply_setup(setup="jax_cpu_dense_fp64_nufft")
