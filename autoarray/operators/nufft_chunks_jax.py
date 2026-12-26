"""
The loops over chunks of visibilities which `TransformerNUFFT` runs on the JAX path.

They are in their own module, imported when they are first run, because `lazy_jit` is in `autoarray.util`, which itself
imports `autoarray.operators.transformer`.
"""

from typing import Tuple

from autoarray.operators.transformer import _require_nufftax
from autoarray.util.lazy_jit import lazy_jit


@lazy_jit(static_argnames=("chunk_size", "eps"))
def forward_chunks_from(x, y, shift, image, chunk_size: int, eps: float):
    """
    The type-2 NUFFT of `TransformerNUFFT._forward_native` on the JAX path, in chunks of `chunk_size` visibilities.

    A module-level function whose arrays are all arguments, so that an eager call (`Analysis.fit_for_visualization`)
    reuses its compiled loop (see `autoarray.util.lazy_jit.lazy_jit`).
    """
    import jax
    import jax.numpy as jnp

    nufftax = _require_nufftax()

    K = x.shape[0]
    n_chunks = (K + chunk_size - 1) // chunk_size
    K_pad = n_chunks * chunk_size
    x_pad = jnp.pad(x, (0, K_pad - K))
    y_pad = jnp.pad(y, (0, K_pad - K))
    shift_pad = jnp.pad(shift, (0, K_pad - K))

    def body(carry, i):
        k0 = i * chunk_size
        x_s = jax.lax.dynamic_slice(x_pad, (k0,), (chunk_size,))
        y_s = jax.lax.dynamic_slice(y_pad, (k0,), (chunk_size,))
        shift_s = jax.lax.dynamic_slice(shift_pad, (k0,), (chunk_size,))
        vis = nufftax.nufft2d2(x_s, y_s, image, eps, -1) * shift_s
        return carry, vis

    _, vis_chunks = jax.lax.scan(body, None, jnp.arange(n_chunks))
    return vis_chunks.reshape(K_pad)[:K]


@lazy_jit(static_argnames=("n_modes", "chunk_size", "eps"))
def adjoint_chunks_from(x, y, c, n_modes: Tuple[int, int], chunk_size: int, eps: float):
    """
    The type-1 NUFFT of `TransformerNUFFT.image_from` on the JAX path, summed over chunks of `chunk_size` visibilities.

    `n_modes` is `(n_x, n_y)`. See `forward_chunks_from` for why this is a module-level function.
    """
    import jax
    import jax.numpy as jnp

    nufftax = _require_nufftax()

    K = x.shape[0]
    n_chunks = (K + chunk_size - 1) // chunk_size
    K_pad = n_chunks * chunk_size
    x_pad = jnp.pad(x, (0, K_pad - K))
    y_pad = jnp.pad(y, (0, K_pad - K))
    c_pad = jnp.pad(c, (0, K_pad - K))
    idx = jnp.arange(chunk_size)

    def body(f_accum, i):
        k0 = i * chunk_size
        x_s = jax.lax.dynamic_slice(x_pad, (k0,), (chunk_size,))
        y_s = jax.lax.dynamic_slice(y_pad, (k0,), (chunk_size,))
        c_s = jax.lax.dynamic_slice(c_pad, (k0,), (chunk_size,))
        valid = (idx + k0) < K
        c_s = jnp.where(valid, c_s, jnp.complex128(0))
        f_chunk = nufftax.nufft2d1(x_s, y_s, c_s, n_modes, eps, +1)
        return f_accum + f_chunk, None

    f_init = jnp.zeros(n_modes[::-1], dtype=jnp.complex128)
    f_total, _ = jax.lax.scan(body, f_init, jnp.arange(n_chunks))
    return f_total
