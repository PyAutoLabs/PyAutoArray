"""
Real 2D FFTs for the JAX paths, which stay correct on a GPU however many values a batch holds.

XLA applies the 1/N scaling of an inverse FFT on a GPU through a call whose length is a 32-bit integer. When the
output holds more than 2**31 - 1 values the length overflows, part of the scaling is skipped and no error is raised
(https://github.com/openxla/xla/issues/45009). Convolving the mapping matrix with the PSF gets there under `jax.vmap`:
45 models of an HST dataset with 1500 source pixels returned log likelihoods wrong by thousands.

`rfft2` and `irfft2` split such a transform into pieces which each stay under the limit. They are JAX primitives
because the size to test includes every batch axis, which is only known when `jax.vmap` has been applied. `rfft2` needs
this as well as `irfft2` because its reverse-mode gradient is an inverse FFT.

Below the limit, and on a CPU, the transforms are those of `jax.numpy.fft`. The module can be deleted once the oldest
supported jaxlib includes the fix (https://github.com/openxla/xla/pull/55357). The newest without it is 0.12.2.
"""

import math
from functools import lru_cache
from typing import Tuple

# The most values the output of one inverse FFT may hold on a GPU.
MAX_FFT_VALUES = 2**31 - 1


def _is_gpu() -> bool:
    import jax

    return jax.default_backend() == "gpu"


def _split_from(func, x, values_per_fft: int):
    """
    Apply `func`, which transforms the last two axes of `x`, in as many pieces as keep each piece under the limit.
    """
    import jax

    batch_shape = x.shape[:-2]
    ffts_per_piece = max(MAX_FFT_VALUES // values_per_fft, 1)

    if math.prod(batch_shape) <= ffts_per_piece:
        return func(x)

    out = jax.lax.map(func, x.reshape((-1,) + x.shape[-2:]), batch_size=ffts_per_piece)
    return out.reshape(batch_shape + out.shape[-2:])


@lru_cache(maxsize=None)
def _primitives():
    """
    The (rfft2, irfft2) primitives, which transform the last two axes and are made when they are first used so that
    importing autoarray does not import JAX.
    """
    import jax
    import jax.numpy as jnp
    from jax.extend.core import Primitive
    from jax.interpreters import ad, batching, mlir

    def primitive_from(name, func, transpose):
        primitive = Primitive(name)

        def impl(x, *, shape):
            return _split_from(
                func=lambda x: func(x, s=shape), x=x, values_per_fft=math.prod(shape)
            )

        def abstract_eval(x, *, shape):
            out = jax.eval_shape(
                lambda x: func(x, s=shape), jax.ShapeDtypeStruct(x.shape, x.dtype)
            )
            return jax.core.ShapedArray(out.shape, out.dtype)

        def batch(args, axes, *, shape):
            x = jnp.moveaxis(args[0], axes[0], 0)
            return primitive.bind(x, shape=shape), 0

        primitive.def_impl(impl)
        primitive.def_abstract_eval(abstract_eval)
        ad.deflinear(primitive, lambda ct, *_, shape: [transpose(ct, shape)])
        batching.primitive_batchers[primitive] = batch
        mlir.register_lowering(primitive, mlir.lower_fun(impl, multiple_results=False))

        return primitive

    def irfft2_transpose(ct, shape):
        # A forward FFT, which XLA does not scale, so it needs no splitting.
        x = jax.ShapeDtypeStruct(
            ct.shape[:-1] + (shape[1] // 2 + 1,), jnp.result_type(ct, jnp.complex64)
        )
        return jax.linear_transpose(lambda x: jnp.fft.irfft2(x, s=shape), x)(ct)[0]

    irfft2_primitive = primitive_from(
        "autoarray_irfft2", jnp.fft.irfft2, irfft2_transpose
    )

    def rfft2_transpose(ct, shape):
        # `irfft2` counts every column twice bar the first and, for an even length, the last.
        weights = jnp.full(ct.shape[-1], 2.0, dtype=ct.real.dtype).at[0].set(1.0)
        if shape[1] % 2 == 0:
            weights = weights.at[-1].set(1.0)

        return math.prod(shape) * irfft2_primitive.bind(
            jnp.conj(ct) / weights, shape=shape
        )

    rfft2_primitive = primitive_from("autoarray_rfft2", jnp.fft.rfft2, rfft2_transpose)

    return rfft2_primitive, irfft2_primitive


def _transform(primitive, x, shape, axes):
    import jax.numpy as jnp

    out = primitive.bind(
        jnp.moveaxis(x, axes, (-2, -1)), shape=tuple(int(n) for n in shape)
    )
    return jnp.moveaxis(out, (-2, -1), axes)


def rfft2(x, s: Tuple[int, int], axes: Tuple[int, int] = (-2, -1)):
    """
    `jax.numpy.fft.rfft2` of an array already padded to `s`, whose gradient is correct on a GPU at any batch size.

    Parameters
    ----------
    x
        The real array which is transformed.
    s
        The shape of `x` along `axes`.
    axes
        The two axes which are transformed.
    """
    import jax.numpy as jnp

    if tuple(x.shape[axis] for axis in axes) != tuple(s):
        raise ValueError(
            f"The array has shape {x.shape}, not {tuple(s)} along axes {axes}."
        )

    if not _is_gpu():
        return jnp.fft.rfft2(x, s=s, axes=axes)

    return _transform(primitive=_primitives()[0], x=x, shape=s, axes=axes)


def irfft2(x, s: Tuple[int, int], axes: Tuple[int, int] = (-2, -1)):
    """
    `jax.numpy.fft.irfft2`, which is correct on a GPU at any batch size.

    Parameters
    ----------
    x
        The half-spectrum which is transformed.
    s
        The shape of the real output along `axes`.
    axes
        The two axes which are transformed.
    """
    import jax.numpy as jnp

    if not _is_gpu():
        return jnp.fft.irfft2(x, s=s, axes=axes)

    return _transform(primitive=_primitives()[1], x=x, shape=s, axes=axes)
