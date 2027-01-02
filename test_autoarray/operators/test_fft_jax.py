import math
import re

import numpy as np
import pytest

import autoarray as aa
from autoarray.operators import fft_jax

jax = pytest.importorskip("jax")
jnp = jax.numpy


@pytest.fixture(name="on_gpu")
def make_on_gpu(monkeypatch):
    """Take the GPU path, which runs on any backend."""
    monkeypatch.setattr(fft_jax, "_is_gpu", lambda: True)


def values_of_inverse_ffts(lowered):
    """The number of values in the output of every inverse FFT of a lowered function."""
    shapes = re.findall(
        r"stablehlo\.fft.*?type\s*=\s*IRFFT.*?->\s*tensor<([\dx]+)xf\d+>",
        lowered.as_text(),
    )
    return [math.prod(int(n) for n in shape.split("x")) for shape in shapes]


def convolution_of(rfft2, irfft2, shape):
    """A non-linear function of three parameters which convolves a cube whose last axis is not transformed."""
    kernel = jnp.asarray(np.fft.rfft2(np.arange(1.0, 10.0).reshape(3, 3), s=shape))

    def func(params):
        x = jnp.arange(math.prod(shape) * 7.0).reshape(shape + (7,))
        cube = params[1] * jnp.sin(params[0] * x) + params[2]
        spectrum = kernel[:, :, None] * rfft2(cube, s=shape, axes=(0, 1))
        return jnp.sum(irfft2(spectrum, s=shape, axes=(0, 1)) ** 3)

    return func


@pytest.mark.parametrize("shape", [(6, 5), (5, 8)])
@pytest.mark.parametrize("ffts_per_piece", [1, 3, 1000])
def test__batched_values_and_gradients__same_as_jax_numpy(
    on_gpu, monkeypatch, shape, ffts_per_piece
):
    monkeypatch.setattr(fft_jax, "MAX_FFT_VALUES", ffts_per_piece * math.prod(shape))

    func = convolution_of(fft_jax.rfft2, fft_jax.irfft2, shape)
    expected = convolution_of(jnp.fft.rfft2, jnp.fft.irfft2, shape)

    params = jnp.asarray(np.random.default_rng(1).uniform(0.1, 1.0, (4, 3)))

    for transform in (lambda f: f, jax.grad, jax.jacfwd):
        np.testing.assert_allclose(
            jax.jit(jax.vmap(transform(func)))(params),
            jax.jit(jax.vmap(transform(expected)))(params),
            rtol=1.0e-10,
        )


@pytest.mark.parametrize("transform", [lambda f: f, jax.grad])
def test__hst_batch_of_50__no_inverse_fft_over_the_limit(on_gpu, transform):
    """Lowering allocates no arrays, so the size which failed on a GPU can be used."""

    def func(cube):
        spectrum = fft_jax.rfft2(cube, s=(180, 180), axes=(0, 1))
        return jnp.sum(fft_jax.irfft2(spectrum, s=(180, 180), axes=(0, 1)) ** 2)

    def values_from(batch_size):
        cubes = jax.ShapeDtypeStruct((batch_size, 180, 180, 1500), jnp.float64)
        return values_of_inverse_ffts(jax.jit(jax.vmap(transform(func))).lower(cubes))

    # 44 is the largest batch under the limit, and is not split.
    assert set(values_from(batch_size=44)) == {44 * 1500 * 180 * 180}

    values = values_from(batch_size=50)
    assert values
    assert max(values) < 2**31


def test__convolved_mapping_matrix__same_when_split(on_gpu, monkeypatch):
    mask = aa.Mask2D.circular(shape_native=(12, 12), pixel_scales=1.0, radius=3.0)
    convolver = aa.Convolver.from_gaussian(
        shape_native=(3, 3), pixel_scales=1.0, sigma=1.0, normalize=True
    )
    convolver = aa.Convolver(kernel=convolver.kernel, use_fft=True)
    mapping_matrices = np.random.default_rng(1).uniform(
        size=(3, mask.pixels_in_mask, 5)
    )

    def convolved_from(mapping_matrix):
        return convolver.convolved_mapping_matrix_from(
            mapping_matrix=mapping_matrix, mask=mask, xp=jnp
        )

    expected = [
        convolver.convolved_mapping_matrix_from(mapping_matrix=m, mask=mask)
        for m in mapping_matrices
    ]

    values_per_fft = math.prod(convolver.state_from(mask=mask).fft_shape)
    monkeypatch.setattr(fft_jax, "MAX_FFT_VALUES", 4 * values_per_fft)

    batched = jax.jit(jax.vmap(convolved_from))
    values = values_of_inverse_ffts(batched.lower(jnp.asarray(mapping_matrices)))

    assert values
    assert max(values) <= 4 * values_per_fft
    np.testing.assert_allclose(
        batched(jnp.asarray(mapping_matrices)), expected, atol=1.0e-10
    )


def test__rfft2__array_not_padded_to_shape__raises():
    with pytest.raises(ValueError):
        fft_jax.rfft2(jnp.zeros((4, 4)), s=(5, 5))
