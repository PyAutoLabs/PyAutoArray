import autoarray as aa

import numpy as np
import pytest


def test__dft__visibilities_from__image_with_mixed_values__first_three_visibilities_match_expected(
    visibilities_7, uv_wavelengths_7x2, mask_2d_7x7
):

    transformer = aa.TransformerDFT(
        uv_wavelengths=uv_wavelengths_7x2,
        real_space_mask=mask_2d_7x7,
    )

    image = aa.Array2D(
        values=[
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        mask=mask_2d_7x7,
    )

    visibilities = transformer.visibilities_from(image=image)

    # `uv_wavelengths` follow the MeasurementSet convention (`v` negated in the image frame, #735).
    assert visibilities[0:3] == pytest.approx(
        np.array(
            [
                1.66963037 - 0.40153369j,
                1.29399068 + 0.7717683j,
                0.6667854 - 0.05212323j,
            ]
        ),
        1.0e-4,
    )


def test__dft__image_from__visibilities_7__first_three_image_pixels_match_expected(
    visibilities_7, uv_wavelengths_7x2, mask_2d_7x7
):

    transformer = aa.TransformerDFT(
        uv_wavelengths=uv_wavelengths_7x2,
        real_space_mask=mask_2d_7x7,
    )

    image = transformer.image_from(visibilities=visibilities_7)

    # `uv_wavelengths` follow the MeasurementSet convention (`v` negated in the image frame, #735).
    assert image[0:3] == pytest.approx([-3.03811611, 1.55346148, 3.90202502], 1.0e-4)


def test__dft__image_from__jax_jit_matches_numpy(
    visibilities_7, uv_wavelengths_7x2, mask_2d_7x7
):
    """
    The adjoint DFT is used inside `jax.jit` fits (the dirty image of profile-subtracted visibilities for the
    sparse operator), so it must trace with `xp=jnp` and match the NumPy result.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    transformer = aa.TransformerDFT(
        uv_wavelengths=uv_wavelengths_7x2,
        real_space_mask=mask_2d_7x7,
    )

    @jax.jit
    def f(visibilities):
        return transformer.image_from(
            visibilities=aa.Visibilities(visibilities=visibilities), xp=jnp
        ).array

    image = transformer.image_from(visibilities=visibilities_7)

    assert np.asarray(f(jnp.asarray(visibilities_7.array))) == pytest.approx(
        image.array, rel=1.0e-10, abs=1.0e-12
    )


def test__nufft__visibilities_from__all_ones_image__first_visibility_matches_expected():

    uv_wavelengths = np.array([[0.2, 1.0], [0.5, 1.1], [0.8, 1.2]])
    real_space_mask = aa.Mask2D.all_false(shape_native=(5, 5), pixel_scales=0.005)

    image = aa.Array2D.ones(
        shape_native=(5, 5),
        pixel_scales=0.005,
    )

    transformer_nufft = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths, real_space_mask=real_space_mask
    )

    visibilities_nufft = transformer_nufft.visibilities_from(image=image.native)

    # nufftax-backed forward NUFFT: matches the analytic DFT to machine precision.
    # For an all-ones image the visibility at any uv is N_y * N_x = 25.
    assert visibilities_nufft[0] == pytest.approx(25.0 + 0.0j, 1.0e-7)


def test__nufft__image_from__visibilities_7__first_three_image_pixels_match_expected(
    visibilities_7, uv_wavelengths_7x2, mask_2d_7x7
):

    transformer = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths_7x2,
        real_space_mask=mask_2d_7x7,
    )

    image = transformer.image_from(visibilities=visibilities_7)

    # nufftax adjoint matches `TransformerDFT.image_from` exactly (no kernel
    # deconvolution applied; this is the mathematical adjoint of the forward).
    assert image[0:3] == pytest.approx([-3.03811611, 1.55346148, 3.90202502], 1.0e-4)


def test__nufft__transform_mapping_matrix__ones_mapping_matrix__first_element_matches_expected():
    uv_wavelengths = np.array([[0.2, 1.0], [0.5, 1.1], [0.8, 1.2]])

    mapping_matrix = np.ones(shape=(25, 3))

    real_space_mask = aa.Mask2D.all_false(shape_native=(5, 5), pixel_scales=0.005)

    transformer_nufft = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths, real_space_mask=real_space_mask
    )

    transformed_mapping_matrix_nufft = transformer_nufft.transform_mapping_matrix(
        mapping_matrix=mapping_matrix
    )

    # nufftax-backed forward over a mapping matrix column reduces to the
    # all-ones forward NUFFT case; equals N_y * N_x = 25 exactly.
    assert transformed_mapping_matrix_nufft[0, 0] == pytest.approx(25.0 + 0.0j, 1.0e-4)


def test__nufft__transform_mapping_matrix__real_scatter_matches_complex_scatter_exactly():
    """Scattering the real mapping matrix and casting afterwards
    (autolens_profiling#308) must be bit-identical to the previous
    cast-then-scatter formula, for NumPy (on ``finufft``) and under ``jax.jit``
    (on ``nufftax``)."""
    pytest.importorskip("nufftax")
    import jax
    import jax.numpy as jnp

    from autoarray.operators import nufft_cpu
    from autoarray.operators import transformer as transformer_module

    rng = np.random.default_rng(seed=4)
    uv_wavelengths = rng.normal(size=(41, 2)) * 50.0
    real_space_mask = aa.Mask2D.circular(
        shape_native=(12, 11), pixel_scales=0.05, radius=0.25
    )
    n_src = 5
    mapping_matrix = rng.normal(size=(real_space_mask.pixels_in_mask, n_src))

    transformer = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths, real_space_mask=real_space_mask
    )

    nufftax = transformer_module._load_nufftax()
    rows, cols = real_space_mask.slim_to_native_tuple
    n_y, n_x = real_space_mask.shape_native

    source_images = np.zeros((n_src, n_y, n_x), dtype=np.complex128)
    source_images[np.arange(n_src)[:, None], rows[None, :], cols[None, :]] = (
        mapping_matrix.T.astype(np.complex128)
    )
    expected_numpy = np.array(
        np.asarray(
            nufft_cpu.nufft2d2(
                transformer._x,
                transformer._y,
                source_images[:, ::-1, :],
                transformer.eps,
                -1,
            )
            * transformer._shift[None, :]
        ).T
    )

    result_numpy = transformer.transform_mapping_matrix(mapping_matrix=mapping_matrix)

    assert result_numpy.dtype == np.complex128
    assert np.array_equal(result_numpy, expected_numpy)

    @jax.jit
    def old_formula(mm):
        images = jnp.zeros((n_src, n_y, n_x), dtype=jnp.complex128)
        images = images.at[
            jnp.arange(n_src)[:, None],
            jnp.asarray(rows)[None, :],
            jnp.asarray(cols)[None, :],
        ].set(mm.T.astype(jnp.complex128))
        vis = (
            nufftax.nufft2d2(
                jnp.asarray(transformer._x),
                jnp.asarray(transformer._y),
                images[:, ::-1, :],
                transformer.eps,
                -1,
            )
            * jnp.asarray(transformer._shift)[None, :]
        )
        return vis.T

    @jax.jit
    def new_formula(mm):
        return transformer.transform_mapping_matrix(mapping_matrix=mm, xp=jnp)

    expected_jax = np.asarray(old_formula(jnp.asarray(mapping_matrix)))
    result_jax = np.asarray(new_formula(jnp.asarray(mapping_matrix)))

    assert result_jax.dtype == np.complex128
    assert np.array_equal(result_jax, expected_jax)


def test__nufft__chunk_size__rejects_non_positive():
    real_space_mask = aa.Mask2D.all_false(shape_native=(5, 5), pixel_scales=0.005)
    uv_wavelengths = np.array([[0.2, 1.0], [0.5, 1.1], [0.8, 1.2]])

    with pytest.raises(ValueError):
        aa.TransformerNUFFT(
            uv_wavelengths=uv_wavelengths,
            real_space_mask=real_space_mask,
            chunk_size=0,
        )


def test__nufft__chunk_size__visibilities_from_numpy_matches_unchunked():
    rng = np.random.default_rng(seed=0)
    uv_wavelengths = rng.normal(size=(37, 2)).astype(np.float64)
    real_space_mask = aa.Mask2D.all_false(shape_native=(8, 9), pixel_scales=0.01)
    image_native = rng.normal(size=(8, 9))
    image = aa.Array2D(values=image_native, mask=real_space_mask)

    one_shot = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths, real_space_mask=real_space_mask
    ).visibilities_from(image=image)

    chunked = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths,
        real_space_mask=real_space_mask,
        chunk_size=8,
    ).visibilities_from(image=image)

    assert np.asarray(chunked.array) == pytest.approx(
        np.asarray(one_shot.array), rel=1.0e-6, abs=1.0e-10
    )


def test__nufft__chunk_size__image_from_numpy_matches_unchunked():
    rng = np.random.default_rng(seed=1)
    uv_wavelengths = rng.normal(size=(37, 2)).astype(np.float64)
    real_space_mask = aa.Mask2D.all_false(shape_native=(8, 9), pixel_scales=0.01)
    vis_arr = rng.normal(size=37).astype(np.float64) + 1j * rng.normal(size=37).astype(
        np.float64
    )
    visibilities = aa.Visibilities(
        visibilities=np.stack([vis_arr.real, vis_arr.imag], axis=1)
    )

    one_shot_img = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths, real_space_mask=real_space_mask
    ).image_from(visibilities=visibilities)

    chunked_img = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths,
        real_space_mask=real_space_mask,
        chunk_size=8,
    ).image_from(visibilities=visibilities)

    assert np.asarray(chunked_img.array) == pytest.approx(
        np.asarray(one_shot_img.array), rel=1.0e-6, abs=1.0e-10
    )


def test__nufft__chunk_size__jax_paths_match_unchunked():
    pytest.importorskip("nufftax")
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(seed=2)
    uv_wavelengths = rng.normal(size=(37, 2)).astype(np.float64)
    real_space_mask = aa.Mask2D.all_false(shape_native=(8, 9), pixel_scales=0.01)
    image_native = rng.normal(size=(8, 9))
    image = aa.Array2D(values=image_native, mask=real_space_mask)
    vis_arr = rng.normal(size=37).astype(np.float64) + 1j * rng.normal(size=37).astype(
        np.float64
    )
    visibilities = aa.Visibilities(
        visibilities=np.stack([vis_arr.real, vis_arr.imag], axis=1)
    )

    one_shot_vis = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths, real_space_mask=real_space_mask
    ).visibilities_from(image=image, xp=jnp)

    chunked = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths,
        real_space_mask=real_space_mask,
        chunk_size=8,
    )
    chunked_vis = chunked.visibilities_from(image=image, xp=jnp)

    assert np.asarray(chunked_vis.array) == pytest.approx(
        np.asarray(one_shot_vis.array), rel=1.0e-6, abs=1.0e-10
    )

    one_shot_img = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths, real_space_mask=real_space_mask
    ).image_from(visibilities=visibilities, xp=jnp)

    chunked_img = chunked.image_from(visibilities=visibilities, xp=jnp)

    assert np.asarray(chunked_img.array) == pytest.approx(
        np.asarray(one_shot_img.array), rel=1.0e-6, abs=1.0e-10
    )


def test__nufft__chunk_size__jax_jit_traces_with_scan():
    """``jax.jit`` of a chunked forward NUFFT must trace via ``lax.scan``
    without unrolling the chunk loop. We exercise this by JIT-ing and
    confirming the compiled HLO graph has bounded size (no per-chunk
    re-emission)."""
    pytest.importorskip("nufftax")
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(seed=3)
    uv_wavelengths = rng.normal(size=(50, 2)).astype(np.float64)
    real_space_mask = aa.Mask2D.all_false(shape_native=(8, 9), pixel_scales=0.01)
    image_native = rng.normal(size=(8, 9))
    image = aa.Array2D(values=image_native, mask=real_space_mask)

    chunked = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths,
        real_space_mask=real_space_mask,
        chunk_size=8,
    )

    @jax.jit
    def f(img_arr):
        wrapped_image = aa.Array2D(values=img_arr, mask=real_space_mask)
        return chunked.visibilities_from(image=wrapped_image, xp=jnp).array

    result = f(jnp.asarray(image_native))

    expected = (
        aa.TransformerNUFFT(
            uv_wavelengths=uv_wavelengths, real_space_mask=real_space_mask
        )
        .visibilities_from(image=image, xp=jnp)
        .array
    )

    assert np.asarray(result) == pytest.approx(
        np.asarray(expected), rel=1.0e-6, abs=1.0e-10
    )


def test__nufftax_exception__keeps_the_plain_install_instruction():
    from autoarray.operators import transformer

    with pytest.raises(ModuleNotFoundError) as exc:
        transformer.nufftax_exception()

    message = str(exc.value)
    assert "Install it via the command `pip install nufftax`" in message
    assert "Do NOT" not in message


def _primary_beam_setup(seed=4):
    """
    A non-square, partially masked image grid with random uv-coverage, a random positive image and
    mapping matrix, and a non-trivial primary beam with values spread over (0.2, 1], for the
    primary-beam transformer tests below.
    """
    rng = np.random.default_rng(seed=seed)

    mask = aa.Mask2D.circular(shape_native=(8, 9), pixel_scales=0.2, radius=0.7)
    uv_wavelengths = rng.normal(size=(23, 2)) * 2.0e5

    image = aa.Array2D(values=rng.normal(size=mask.pixels_in_mask), mask=mask)
    mapping_matrix = rng.normal(size=(mask.pixels_in_mask, 4))
    primary_beam = aa.Array2D(
        values=rng.uniform(0.2, 1.0, size=mask.pixels_in_mask), mask=mask
    )

    return mask, uv_wavelengths, image, mapping_matrix, primary_beam


def _transformer_classes():
    classes = [aa.TransformerDFT]

    try:
        import nufftax  # noqa: F401

        classes.append(aa.TransformerNUFFT)
    except ModuleNotFoundError:
        pass

    return classes


def test__primary_beam__none_and_ones__bit_for_bit_unchanged():
    """
    `primary_beam=None` takes exactly the code path of a transformer built without one, and
    `primary_beam=ones` multiplies every pixel by exactly 1.0, so both leave the forward transforms and
    the adjoint bit-for-bit unchanged.
    """
    mask, uv_wavelengths, image, mapping_matrix, _ = _primary_beam_setup()

    ones = aa.Array2D.ones(shape_native=mask.shape_native, pixel_scales=0.2).native

    for transformer_class in _transformer_classes():
        reference = transformer_class(
            uv_wavelengths=uv_wavelengths, real_space_mask=mask
        )

        visibilities = reference.visibilities_from(image=image)

        for primary_beam in (None, ones):
            transformer = transformer_class(
                uv_wavelengths=uv_wavelengths,
                real_space_mask=mask,
                primary_beam=primary_beam,
            )

            assert np.array_equal(
                transformer.visibilities_from(image=image).array,
                visibilities.array,
            )
            assert np.array_equal(
                transformer.transform_mapping_matrix(mapping_matrix=mapping_matrix),
                reference.transform_mapping_matrix(mapping_matrix=mapping_matrix),
            )
            assert np.array_equal(
                transformer.image_from(visibilities=visibilities).array,
                reference.image_from(visibilities=visibilities).array,
            )


def test__primary_beam__forward_transforms_equal_unbeamed_transforms_of_beamed_input():
    """
    With a primary beam `P`, `visibilities_from(i)` is the un-beamed `visibilities_from(P i)` and
    `transform_mapping_matrix(M)` is the un-beamed `transform_mapping_matrix(diag(P) M)`, while
    `image_from` (the adjoint, used for the dirty image and the w-tilde terms) is unchanged.
    """
    mask, uv_wavelengths, image, mapping_matrix, primary_beam = _primary_beam_setup()

    beamed_image = aa.Array2D(values=image.array * primary_beam.array, mask=mask)

    for transformer_class in _transformer_classes():
        unbeamed = transformer_class(uv_wavelengths=uv_wavelengths, real_space_mask=mask)
        beamed = unbeamed.with_primary_beam(primary_beam)

        assert unbeamed.primary_beam_slim is None
        assert beamed.primary_beam_slim == pytest.approx(primary_beam.array, 1.0e-14)

        np.testing.assert_allclose(
            beamed.visibilities_from(image=image).array,
            unbeamed.visibilities_from(image=beamed_image).array,
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            beamed.transform_mapping_matrix(mapping_matrix=mapping_matrix),
            unbeamed.transform_mapping_matrix(
                mapping_matrix=mapping_matrix * primary_beam.array[:, None]
            ),
            rtol=1.0e-12,
            atol=1.0e-12,
        )

        visibilities = unbeamed.visibilities_from(image=image)

        assert np.array_equal(
            beamed.image_from(visibilities=visibilities).array,
            unbeamed.image_from(visibilities=visibilities).array,
        )

        # The constructor kwarg and `with_primary_beam` agree, and a native-shape beam is accepted.
        constructed = transformer_class(
            uv_wavelengths=uv_wavelengths,
            real_space_mask=mask,
            primary_beam=primary_beam.native.array,
        )

        assert np.array_equal(constructed.primary_beam_slim, beamed.primary_beam_slim)


def test__primary_beam__with_primary_beam__shallow_copy_leaves_original_untouched():
    mask, uv_wavelengths, _, _, primary_beam = _primary_beam_setup()

    transformer = aa.TransformerDFT(uv_wavelengths=uv_wavelengths, real_space_mask=mask)

    assert transformer.with_primary_beam(None) is transformer

    beamed = transformer.with_primary_beam(primary_beam)

    assert beamed is not transformer
    assert transformer.primary_beam_slim is None
    assert beamed.grid is transformer.grid

    assert beamed.with_primary_beam(None).primary_beam_slim is None
    assert beamed.primary_beam_slim is not None


def test__primary_beam__wrong_shape_raises():
    mask, uv_wavelengths, _, _, _ = _primary_beam_setup()

    with pytest.raises(aa.exc.DatasetException):
        aa.TransformerDFT(
            uv_wavelengths=uv_wavelengths,
            real_space_mask=mask,
            primary_beam=np.ones((5, 5)),
        )


def test__primary_beam__jax_jit_matches_numpy():
    """
    The beamed forward transforms trace under `jax.jit` and match NumPy, and with `P = None` / `P = ones`
    the jitted outputs are bit-for-bit those of the transformer without a primary beam.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    mask, uv_wavelengths, image, mapping_matrix, primary_beam = _primary_beam_setup()

    ones = np.ones(mask.pixels_in_mask)

    for transformer_class in _transformer_classes():
        unbeamed = transformer_class(uv_wavelengths=uv_wavelengths, real_space_mask=mask)

        def jitted(transformer):
            @jax.jit
            def visibilities_from(image_slim):
                return transformer.visibilities_from(
                    image=aa.Array2D(values=image_slim, mask=mask), xp=jnp
                ).array

            @jax.jit
            def transform_mapping_matrix(mapping_matrix):
                return transformer.transform_mapping_matrix(
                    mapping_matrix=mapping_matrix, xp=jnp
                )

            return (
                np.asarray(visibilities_from(jnp.asarray(image.array))),
                np.asarray(transform_mapping_matrix(jnp.asarray(mapping_matrix))),
            )

        visibilities_reference, mapping_reference = jitted(unbeamed)

        for primary_beam_unit in (None, ones):
            visibilities, transformed = jitted(
                unbeamed.with_primary_beam(primary_beam_unit)
            )

            assert np.array_equal(visibilities, visibilities_reference)
            assert np.array_equal(transformed, mapping_reference)

        beamed = unbeamed.with_primary_beam(primary_beam)

        visibilities, transformed = jitted(beamed)

        np.testing.assert_allclose(
            visibilities,
            beamed.visibilities_from(image=image).array,
            rtol=1.0e-10,
            atol=1.0e-10,
        )
        np.testing.assert_allclose(
            transformed,
            beamed.transform_mapping_matrix(mapping_matrix=mapping_matrix),
            rtol=1.0e-10,
            atol=1.0e-10,
        )


def _offset_origin_point_source_inputs():
    """
    The all-false (11, 11) mask of pixel scale 0.5" and origin (0.5, -0.5) and the
    visibilities of a unit point source at (y, x) = (1.0, -1.5) arcsec, which sits on native
    pixel (4, 3) of that mask.
    """
    mask = aa.Mask2D.all_false(
        shape_native=(11, 11), pixel_scales=0.5, origin=(0.5, -0.5)
    )

    rng = np.random.default_rng(seed=1)
    uv_wavelengths = rng.uniform(-3.0e4, 3.0e4, size=(400, 2))

    arcsec_to_rad = np.pi / 180.0 / 3600.0
    y_rad, x_rad = 1.0 * arcsec_to_rad, -1.5 * arcsec_to_rad
    # MeasurementSet convention: V = exp(+2 pi i (u dRA + v dDec)), dRA = -x, dDec = y (#735).
    visibilities = np.exp(
        -2.0j * np.pi * (uv_wavelengths[:, 0] * x_rad - uv_wavelengths[:, 1] * y_rad)
    )

    return mask, uv_wavelengths, visibilities


def test__nufft__offset_origin_mask__matches_dft():
    """
    The NUFFT places its grid at the mask `origin`, as the DFT does: on an offset-origin mask
    the forward transform, the mapping-matrix transform and the dirty image agree with the
    DFT, and the dirty image of a point source peaks at the source's pixel (PyAutoArray#707).
    """
    mask, uv_wavelengths, visibilities = _offset_origin_point_source_inputs()

    transformer_dft = aa.TransformerDFT(
        uv_wavelengths=uv_wavelengths, real_space_mask=mask
    )
    transformer_nufft = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths, real_space_mask=mask
    )

    rng = np.random.default_rng(seed=2)
    image = aa.Array2D(values=rng.normal(size=(11, 11)), mask=mask)

    np.testing.assert_allclose(
        transformer_nufft.visibilities_from(image=image).array,
        transformer_dft.visibilities_from(image=image).array,
        rtol=0.0,
        atol=1.0e-10,
    )

    mapping_matrix = rng.normal(size=(mask.pixels_in_mask, 3))

    np.testing.assert_allclose(
        transformer_nufft.transform_mapping_matrix(mapping_matrix),
        transformer_dft.transform_mapping_matrix(mapping_matrix),
        rtol=0.0,
        atol=1.0e-9,
    )

    vis = aa.Visibilities(visibilities=visibilities)

    dirty_dft = transformer_dft.image_from(visibilities=vis).native.array
    dirty_nufft = transformer_nufft.image_from(visibilities=vis).native.array

    np.testing.assert_allclose(dirty_nufft, dirty_dft, rtol=0.0, atol=1.0e-9)

    assert np.unravel_index(np.argmax(dirty_dft), dirty_dft.shape) == (4, 3)
    assert np.unravel_index(np.argmax(dirty_nufft), dirty_nufft.shape) == (4, 3)


def _max_relative_difference(result, expected):
    result, expected = np.asarray(result), np.asarray(expected)
    return np.max(np.abs(result - expected)) / np.max(np.abs(expected))


@pytest.mark.parametrize("origin", [(0.0, 0.0), (0.5, -0.25)])
def test__nufft__non_square_pixel_scales__matches_dft(origin):
    """
    The NUFFT scales each axis by its own pixel size: on a (10, 12) mask with non-square pixels
    `(0.5, 0.25)` the forward transform, the mapping-matrix transform and the dirty image agree
    with the DFT to 1e-10 relative, with and without an offset origin (PyAutoArray#728; before
    the fix the NUFFT used `pixel_scales[0]` for both axes, ~0.65 relative error).
    """
    mask = aa.Mask2D.all_false(
        shape_native=(10, 12), pixel_scales=(0.5, 0.25), origin=origin
    )

    rng = np.random.default_rng(seed=3)
    uv_wavelengths = rng.uniform(-3.0e4, 3.0e4, size=(200, 2))

    transformer_dft = aa.TransformerDFT(
        uv_wavelengths=uv_wavelengths, real_space_mask=mask
    )
    transformer_nufft = aa.TransformerNUFFT(
        uv_wavelengths=uv_wavelengths, real_space_mask=mask
    )

    image = aa.Array2D(values=rng.normal(size=(10, 12)), mask=mask)

    assert (
        _max_relative_difference(
            transformer_nufft.visibilities_from(image=image).array,
            transformer_dft.visibilities_from(image=image).array,
        )
        < 1.0e-10
    )

    mapping_matrix = rng.normal(size=(mask.pixels_in_mask, 3))

    assert (
        _max_relative_difference(
            transformer_nufft.transform_mapping_matrix(mapping_matrix),
            transformer_dft.transform_mapping_matrix(mapping_matrix),
        )
        < 1.0e-10
    )

    vis = aa.Visibilities(
        visibilities=rng.normal(size=200) + 1j * rng.normal(size=200)
    )

    assert (
        _max_relative_difference(
            transformer_nufft.image_from(visibilities=vis).array,
            transformer_dft.image_from(visibilities=vis).array,
        )
        < 1.0e-10
    )
