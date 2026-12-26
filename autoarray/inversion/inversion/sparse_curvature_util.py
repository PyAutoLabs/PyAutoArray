"""
The block loop which `ImagingSparseOperator` and `InterferometerSparseOperator` share to compute curvature matrices on
the JAX path. The two differ only in the operator `W` they apply to each block.
"""

from typing import Callable, Optional, Tuple

from autoarray.util.lazy_jit import lazy_jit


@lazy_jit(
    static_argnames=("apply_operator", "operator_static", "M", "batch_size", "S0", "S1")
)
def curvature_blocks_from(
    apply_operator: Callable,
    operator_arrays: Tuple,
    operator_static: Tuple,
    triplets0: Tuple,
    triplets1: Optional[Tuple],
    col_offsets,
    M: int,
    batch_size: int,
    S0: int,
    S1: int,
):
    """
    Returns `F01 = A0ᵀ W A1` for two sparse mapping operators given as COO triplets, in JAX.

    The loop runs over blocks of `batch_size` columns of `A1`: it assembles the block on the rectangular grid, applies
    `W` to it and projects it back with `A0ᵀ`.

    A module-level function whose arrays are all arguments, so that an eager call (`Analysis.fit_for_visualization`)
    reuses its compiled loop (see `autoarray.util.lazy_jit.lazy_jit`).

    Parameters
    ----------
    apply_operator
        A module-level function `apply_operator(Fbatch_flat, operator_arrays, operator_static)` which applies `W` to an
        array of shape (M, batch_size). It is part of the key of the compiled program, so it must not be a closure or
        a bound method.
    operator_arrays
        The arrays which define `W`.
    operator_static
        The shapes which define `W`, as hashable values.
    triplets0
        The `(rows, cols, vals)` triplets of `A0`, of shape (M, S0). The rows are flat indices of the rectangular grid.
    triplets1
        The triplets of `A1`, of shape (M, S1), or `None` if `A1` is `A0`.
    col_offsets
        The integers from 0 to `batch_size - 1`, which mask the columns of the last block that are not in `A1`.
    M
        The number of pixels of the rectangular grid.
    batch_size
        The number of columns of `A1` in every block.
    S0
        The number of columns of `A0`.
    S1
        The number of columns of `A1`.
    """
    import jax.numpy as jnp
    from jax import lax
    from jax.ops import segment_sum

    rows0, cols0, vals0 = triplets0
    rows1, cols1, vals1 = triplets0 if triplets1 is None else triplets1

    B = batch_size

    n_blocks = (S1 + B - 1) // B
    S1_pad = n_blocks * B

    F01_0 = jnp.zeros((S0, S1_pad), dtype=jnp.float64)

    def body(block_i, F01):
        start = block_i * B

        in_block = (cols1 >= start) & (cols1 < (start + B))
        bc = jnp.where(in_block, cols1 - start, 0).astype(jnp.int32)
        v = jnp.where(in_block, vals1, 0.0)

        F = jnp.zeros((M, B), dtype=jnp.float64)
        F = F.at[rows1, bc].add(v)

        G = apply_operator(F, operator_arrays, operator_static)  # (M, B)

        contrib = vals0[:, None] * G[rows0, :]
        block = segment_sum(contrib, cols0, num_segments=S0)  # (S0, B)

        width = jnp.minimum(B, jnp.maximum(0, S1 - start))
        block = block * (col_offsets < width)[None, :]

        return lax.dynamic_update_slice(F01, block, (0, start))

    F01_pad = lax.fori_loop(0, n_blocks, body, F01_0)
    return F01_pad[:, :S1]
