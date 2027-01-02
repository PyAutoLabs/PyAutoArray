"""
Separation of the constant mode of `F + H` (PyAutoArray#766, PyAutoArray#769).

A smoothness regularization matrix `H` penalizes only differences between the pixels of a mesh, so in exact arithmetic
it has no effect on a reconstruction in which every pixel has the same value: that mode is constrained by the data (`F`)
alone. In floating point it is not so. The entries of `H` grow with the regularization coefficient, and once their
rounding error (`eps * |H|`) is comparable to the constraint of the data on the constant mode (`1^T F 1`), the
computed `F + H` has an arbitrary value there. Its Cholesky factorization then fails, or succeeds and gives a wrong
solution, a wrong `log det(F + H)` and a wrong, even negative, `s^T H s`: a falsely high Bayesian evidence.

The functions below remove the problem with a change of variables. In every regularized block of parameters one pixel
`l` is replaced by the level of the whole block, and every other pixel by its difference from it:

    s = T u,    s_l = u_l,    s_j = u_j + u_l

`T` is unit triangular with `l` ordered first, so `det(T) = 1` and (for one block)

    log det(F + H) = log det(T^T (F + H) T),    s^T H s = u^T (T^T H T) u

hold exactly. Row and column `l` of `T^T H T` are the row sums of `H`, which every scheme knows analytically
(`AbstractRegularization.regularization_row_sums_from`), so they are inserted rather than summed from the large,
rounded entries of `H`. All other entries of `T^T H T` are those of `H`. The large numbers therefore never meet the
constant mode, at any coefficient.

Which pixel carries the level matters. If `H` is negligible next to `F`, as it is at tiny coefficients, all that holds a
pixel's own value may be the data. A pixel without data must not carry the level then: what little constrains it would
be the small difference of entries as large as `1^T F 1`. The level is carried by the pixel the data constrain most.

Otherwise the strength of `H` decides. The adaptive schemes may smooth one region of the source many orders of magnitude
more strongly than another, and a strongly smoothed region is itself a nearly free constant mode: if `l` is outside it,
its level is held by a small difference of large, rounded numbers again. The level is therefore carried by the pixel with
the largest diagonal entry of `H` (`data_level_index_from`).

With several blocks (e.g. two mappers) there is a second nearly free mode. A uniform source gives the same image whichever
mapper reconstructs it, so the data hardly constrain one block rising while another falls. Were each level a variable of
its own, that constraint would be the small difference of entries as large as `1^T F 1`. The variables are therefore the
level of all blocks together, `m`, and for every block `k` other than a reference block the amount `d_k` which it falls
and the reference rises by:

    level_reference = m + sum_k d_k,    level_k = -d_k

The reference is the block whose level `H` penalizes least. A block with some pixels held at zero has its level penalized
by the links to them, which are large numbers, and as the reference it would bring them into every `d_k`.

The change of variables still has determinant one (in absolute value), and the entries of `F` for `d_k` are formed from
differences which are taken before they are summed.

If neither `F` nor `H` constrains `d_k`, accurate variables are not enough: `F + H` is singular. This is the normal case
for two sources with no zeroth-order regularization, because every mapper maps a uniform source to a uniform image. A
weak constraint on the differences between the levels is therefore added to `F` (`level_contrast_matrix_from`).

A block is described by `(offset, params)`: the index of its first parameter and its number of parameters. Blocks and
their sizes are Python integers and the levels are only used as indexes, so all functions may be called inside `jax.jit`.
"""

from typing import List, NamedTuple, Tuple

import numpy as np

from autoarray.util.lazy_jit import lazy_jit

Blocks = Tuple[Tuple[int, int], ...]

LEVEL_REGULARIZATION_FRACTION_MIN = 1.0e-7
"""
The largest diagonal entry of `H` in a block, relative to the constraint of the data on its constant mode (`1^T F 1`), below
which the level of the block is carried by the pixel which the data constrain most instead of the one `H` constrains most.

The most regularized pixel leaves an error in `log det(F + H)` of about `eps` divided by this fraction, so just above the
threshold it is about 2e-9. It is larger if pixels without data are joined to the others by links much weaker than their
own: 4e-6 for a chain of 60 such pixels with links 1000 times weaker. Below the threshold the rounding error of `H`,
which is the reason to choose the most regularized pixel, is at most about 2e-23 of the constraint.
"""


LEVEL_CONTRAST_FRACTION = 1.0e-10
"""
The strength of the constraint on the difference between the levels of two blocks, relative to the constraint of the data
on what they have in common (`level_contrast_matrix_from`).

The rounding error of `F` is about 1e-16 of the same quantity, so it changes the evidence by about 1e-6. The constraint
itself lowers the log evidence by half this fraction of the squared signal-to-noise of a uniform source as bright as the
difference between the mean values of the two sources: 0.005 for a signal-to-noise of 1e4.
"""


class Levels(NamedTuple):
    """
    The parameter which carries the level of every block, and the position in the blocks of the reference block.
    """

    indexes: Tuple
    reference: int


def _set(array: np.ndarray, index, values, xp=np) -> np.ndarray:
    """
    Returns `array` with `values` at `index`. The NumPy path writes in place, so callers pass an array they own.
    """
    if xp is np:
        array[index] = values
        return array

    return array.at[index].set(values)


def _zero_or_nan_from(values: np.ndarray, xp=np) -> np.ndarray:
    """
    Returns zero for every finite value and NaN for every other, so that adding the result to a matrix keeps an entry
    which is not finite visible. `0.0 * values` gives the same numbers, but NumPy warns when it makes a NaN from `inf`.
    """
    return xp.where(xp.isfinite(values), 0.0, xp.nan)


def level_indexes_from(
    regularization_matrix: np.ndarray, blocks: Blocks, xp=np
) -> Tuple[int, ...]:
    """
    Returns, for every block, the index of the parameter which carries its level in the terms of `H` alone: the most
    strongly regularized one. For `F + H` see `data_level_index_from`.
    """
    diagonal = xp.diagonal(regularization_matrix)

    return tuple(
        offset + xp.argmax(diagonal[offset : offset + params])
        for offset, params in blocks
    )


def data_level_index_from(
    curvature_matrix: np.ndarray, regularization_diagonal: np.ndarray, xp=np
) -> int:
    """
    Returns the index, within a block, of the parameter which carries its level in `F + H`, given the `F` of the block
    and the diagonal of its `H`.

    It is the most strongly regularized parameter, unless `H` is so small that this parameter may be almost
    unconstrained (`LEVEL_REGULARIZATION_FRACTION_MIN`). It is then the one with the largest diagonal entry of `F`.

    An `H` which is not finite always selects the entry which is not.
    """
    negligible = xp.max(
        regularization_diagonal
    ) < LEVEL_REGULARIZATION_FRACTION_MIN * xp.sum(curvature_matrix)

    return xp.argmax(
        xp.where(negligible, xp.diagonal(curvature_matrix), regularization_diagonal)
    )


def data_level_indexes_from(
    curvature_matrix: np.ndarray,
    regularization_matrix: np.ndarray,
    blocks: Blocks,
    xp=np,
) -> Tuple[int, ...]:
    """
    Returns, for every block, the index of the parameter which carries its level in `F + H` (`data_level_index_from`).
    """
    diagonal = xp.diagonal(regularization_matrix)

    return tuple(
        offset
        + data_level_index_from(
            curvature_matrix=curvature_matrix[
                offset : offset + params, offset : offset + params
            ],
            regularization_diagonal=diagonal[offset : offset + params],
            xp=xp,
        )
        for offset, params in blocks
    )


def _modes_from(block_values: np.ndarray, reference: int, xp=np) -> np.ndarray:
    """
    Returns the values for the variables `m` (at the position of the reference block) and `d_k`, given those for the
    level of every block, along the last axis.

    `d_k` raises the level of the reference block and lowers that of block `k`. `m` raises that of the reference only.
    """
    value = xp.take(block_values, reference, axis=-1)[..., None]
    is_reference = xp.arange(block_values.shape[-1]) == reference

    return xp.where(is_reference, value, value - block_values)


def _block_sums_from(
    values: np.ndarray, blocks: Blocks, reference: int, xp=np
) -> np.ndarray:
    """
    Returns the values for `m` and `d_k` of the sums of `values` over the first axis of every block.
    """
    sums = xp.stack(
        [xp.sum(values[offset : offset + params], axis=0) for offset, params in blocks],
        axis=-1,
    )

    return _modes_from(sums, reference=reference, xp=xp)


def _block_levels_from(variables: np.ndarray, levels: Levels, xp=np) -> np.ndarray:
    """
    Returns the level of every block, along the first axis, given the variables `u`.
    """
    values = xp.stack([variables[index] for index in levels.indexes])
    is_reference = xp.arange(values.shape[0]) == levels.reference
    is_reference = is_reference.reshape((-1,) + (1,) * (values.ndim - 1))

    return xp.where(is_reference, xp.sum(values, axis=0), -values)


def levels_from(
    curvature_matrix: np.ndarray,
    regularization_matrix: np.ndarray,
    row_sums: np.ndarray,
    blocks: Blocks,
    xp=np,
) -> Levels:
    """
    Returns the `Levels` of `F + H`: the parameter which carries the level of every block (`data_level_index_from`), and
    the block whose level is penalized least (the smallest sum of the row sums of `H`).
    """
    return Levels(
        indexes=data_level_indexes_from(
            curvature_matrix=curvature_matrix,
            regularization_matrix=regularization_matrix,
            blocks=blocks,
            xp=xp,
        ),
        reference=xp.argmin(
            xp.stack([xp.sum(row_sums[o : o + params]) for o, params in blocks])
        ),
    )


def has_level_contrast(curvature_matrix: np.ndarray, blocks: Blocks) -> bool:
    """
    NumPy only: whether `level_contrast_matrix_from` is not zero, i.e. any two blocks are mapped to the same data.
    """
    slices = [slice(offset, offset + params) for offset, params in blocks]

    return any(
        np.any(curvature_matrix[rows, columns])
        for k, rows in enumerate(slices)
        for columns in slices[k + 1 :]
    )


def level_contrast_matrix_from(
    curvature_matrix: np.ndarray, blocks: Blocks, xp=np
) -> np.ndarray:
    """
    Returns the matrix `K` of a weak constraint on the differences between the mean values `c_k` of the blocks,

        s^T K s = sum_(j < k) w_jk (c_j - c_k)^2,    w_jk = LEVEL_CONTRAST_FRACTION * max(1_j^T F 1_k, 0)

    which is added to `F` when two or more blocks have a regularization with a constant null mode (e.g. the two sources of
    a double source plane lens). Uniform sources give the same image whichever block reconstructs them, so if one rises
    while the other falls neither `F` nor `H` changes, and `F + H` is singular without `K`.

    The strength comes from `F`, so it does not depend on the units of the data or on the regularization coefficients.
    `1_j^T F 1_k` is the overlap of the images of the two uniform sources, weighted by the noise. If both cover all of the
    data it depends on the mask, noise and PSF alone, so `K` changes the evidence by the same amount for every lens model.
    If they do not overlap (e.g. they are in different wavebands of a joint inversion), the data constrain both levels and
    `K` is zero.

    The overall level of the blocks and the shape of each are not constrained, and neither is `log det H` changed.

    The mean values are weighted by how strongly the data constrain every pixel, `u_k = F_kk 1_k / (1_k^T F_kk 1_k)`. A
    pixel without data then has no weight. In an unweighted mean it would take up the difference between the levels, which
    would be held only by the links of that pixel in `H`: less than the rounding error of `F` at small coefficients.

    The weights change with the lens model, but do not enter the evidence. As `(F + H) v = 0` for every `v` which raises
    some levels and lowers others, `det(F + H + K)` is the product of the non-zero eigenvalues of `F + H` and of `v^T K v`
    for these `v` alone. Their means are the changes of the levels whatever the weights, because each `u_k` sums to one. In
    the solution `K` only makes the means equal, by adding such a `v`, which changes neither the image nor `s^T H s`.
    """
    inside = np.zeros((curvature_matrix.shape[0], len(blocks)))

    for k, (offset, params) in enumerate(blocks):
        inside[offset : offset + params, k] = 1.0

    images = xp.matmul(curvature_matrix, inside)
    overlaps = xp.matmul(inside.T, images)
    weights = (
        LEVEL_CONTRAST_FRACTION
        * xp.maximum(overlaps, 0.0)
        * (1.0 - np.eye(len(blocks)))
    )
    contrasts = xp.diag(xp.sum(weights, axis=1)) - weights

    # A PSF with negative values can make an entry negative. A block without data has zero overlap with the others.
    means = xp.maximum(inside * images, 0.0)
    totals = xp.sum(means, axis=0)
    means = means / xp.where(totals > 0.0, totals, 1.0)

    return xp.matmul(means, xp.matmul(contrasts, means.T))


def null_vector_from(row_sums: np.ndarray, xp=np) -> np.ndarray:
    """
    Returns the null vector of the `H` of a block, given the row sums of a scheme which has one: `1.0` for every pixel in it
    and `0.0` for the others.

    Every pixel has the same row sum, normally zero, except for a pixel with no neighbors: it is penalized on its own, so
    its row sum is larger and it is not in the null vector.
    """
    return xp.where(row_sums == xp.min(row_sums), 1.0, 0.0)


def separated_matrix_from(
    curvature_matrix: np.ndarray,
    regularization_matrix: np.ndarray,
    row_sums: np.ndarray,
    blocks: Blocks,
    levels: Levels,
    xp=np,
) -> np.ndarray:
    """
    Returns `T^T (F + H) T`.

    `row_sums` holds the sum of every row of `H`, which is then block diagonal. If `H` also has entries between blocks
    it is a matrix, whose column `k` holds the sums over block `k`.

    At the level indexes its rows and columns are the block sums of `F`, combined as described above, plus the analytic
    row sums of `H`. All other entries are those of `F + H`.
    """
    total = curvature_matrix.shape[0]
    indexes = xp.stack([xp.asarray(index) for index in levels.indexes])
    kwargs = {"reference": levels.reference, "xp": xp}

    columns_f = _block_sums_from(curvature_matrix.T, blocks, **kwargs)

    inside = np.stack(
        [
            (np.arange(total) >= offset) & (np.arange(total) < offset + params)
            for offset, params in blocks
        ],
        axis=-1,
    )
    columns_h = _modes_from(
        row_sums if row_sums.ndim == 2 else row_sums[:, None] * inside, **kwargs
    )

    corner = _block_sums_from(columns_f, blocks, **kwargs) + _block_sums_from(
        columns_h, blocks, **kwargs
    )

    # Zero, unless an entry which is overwritten is not finite. `argmax` selects such an entry, and hiding it would give a
    # finite evidence for a matrix which is not.
    not_finite = _zero_or_nan_from(xp.diagonal(regularization_matrix)[indexes], xp=xp)
    corner = corner + xp.diag(not_finite)

    columns = columns_f + columns_h

    matrix = xp.array(curvature_matrix + regularization_matrix)
    matrix = _set(matrix, (slice(None), indexes), columns, xp=xp)
    matrix = _set(matrix, (indexes, slice(None)), columns.T, xp=xp)

    return _set(matrix, (indexes[:, None], indexes[None, :]), corner, xp=xp)


def regularization_matrix_from(
    regularization_matrix: np.ndarray,
    row_sums: np.ndarray,
    blocks: Blocks,
    level_indexes,
    xp=np,
) -> np.ndarray:
    """
    Returns `H` with the level of every block as a variable of its own: its rows and columns at the level indexes are the
    analytic row sums. It is used for `log det H`. `H` is block diagonal, so the blocks need not be combined, and outside
    the block these rows and columns are zero already.
    """
    matrix = xp.array(regularization_matrix)

    for (offset, params), level in zip(blocks, level_indexes):
        block = slice(offset, offset + params)
        # Zero, unless the entry which is overwritten is not finite. `argmax` selects such an entry, and hiding it would
        # give a finite evidence for a matrix which is not.
        not_finite = _zero_or_nan_from(regularization_matrix[level, level], xp=xp)

        matrix = _set(matrix, (block, level), row_sums[block], xp=xp)
        matrix = _set(matrix, (level, block), row_sums[block], xp=xp)
        matrix = _set(
            matrix, (level, level), xp.sum(row_sums[block]) + not_finite, xp=xp
        )

    return matrix


def grounded_matrix_from(matrix: np.ndarray, indexes, xp=np) -> np.ndarray:
    """
    Returns `matrix` with the row and column of every one of `indexes` replaced by those of the identity matrix, whose
    determinant is that of `matrix` with these rows and columns deleted.
    """
    matrix = xp.array(matrix)

    for index in indexes:
        # `1.0`, unless the entry which is overwritten is not finite.
        diagonal = 1.0 + _zero_or_nan_from(matrix[index, index], xp=xp)

        matrix = _set(matrix, (index, slice(None)), 0.0, xp=xp)
        matrix = _set(matrix, (slice(None), index), 0.0, xp=xp)
        matrix = _set(matrix, (index, index), diagonal, xp=xp)

    return matrix


def data_vector_from(
    data_vector: np.ndarray, blocks: Blocks, levels: Levels, xp=np
) -> np.ndarray:
    """
    Returns `T^T D`. A matrix is treated as a set of columns.
    """
    vector = xp.array(data_vector)
    sums = _block_sums_from(data_vector, blocks, reference=levels.reference, xp=xp)

    for i, level in enumerate(levels.indexes):
        vector = _set(vector, level, sums[..., i], xp=xp)

    return vector


def reconstruction_from(
    variables: np.ndarray, blocks: Blocks, levels: Levels, xp=np
) -> np.ndarray:
    """
    Returns `s = T u`. A matrix is treated as a set of columns.
    """
    reconstruction = xp.array(variables)
    values = _block_levels_from(variables, levels, xp=xp)

    for (offset, params), level, value in zip(blocks, levels.indexes, values):
        block = slice(offset, offset + params)
        reconstruction = _set(reconstruction, block, variables[block] + value, xp=xp)
        reconstruction = _set(reconstruction, level, value, xp=xp)

    return reconstruction


def non_negative_from(
    reconstruction: np.ndarray, blocks: Blocks, xp=np
) -> Tuple[np.ndarray, bool]:
    """
    Returns the reconstruction with negative values of the size of its rounding error set to zero, and whether no
    value is more negative than that.

    A pixel's value is the sum of the level of its block and a difference, so a pixel the data say nothing about, whose
    solution is zero, comes out as zero plus or minus the rounding error of the level.
    """
    return (
        xp.where(reconstruction < 0.0, 0.0, reconstruction),
        xp.all(
            reconstruction >= -_tolerance_from(reconstruction, blocks=blocks, xp=xp)
        ),
    )


def _tolerance_from(reconstruction: np.ndarray, blocks: Blocks, xp=np) -> np.ndarray:
    """
    The rounding error of every value of the reconstruction: that of the largest value of its block, and zero for the
    parameters outside every block, which are not formed from a level and a difference.
    """
    tolerance = xp.zeros(reconstruction.shape[0])

    for offset, params in blocks:
        block = slice(offset, offset + params)
        value = 16.0 * np.finfo(np.float64).eps * xp.max(xp.abs(reconstruction[block]))
        tolerance = _set(tolerance, block, value, xp=xp)

    return tolerance


def regularization_term_from(
    reconstruction: np.ndarray,
    regularization_matrix: np.ndarray,
    row_sums: np.ndarray,
    blocks: Blocks,
    level_indexes,
    xp=np,
) -> float:
    """
    Returns `s^T H s` as `t^T H t + 2 a (r . t) + a^2 sum(r)` for every block, where `a` is the block's level, `t` the
    differences from it and `r` the row sums of `H`.

    The level's own entry of `t` is zero, so `H` is contracted with small differences only. Parameters outside every
    block (e.g. those of a kernel scheme) keep their own values in `t`, which is the ordinary `s^T H s`.
    """
    differences = xp.array(reconstruction)

    for (offset, params), level_index in zip(blocks, level_indexes):
        block = slice(offset, offset + params)
        differences = _set(
            differences,
            block,
            reconstruction[block] - reconstruction[level_index],
            xp=xp,
        )

    term = xp.matmul(differences, xp.matmul(regularization_matrix, differences))

    for (offset, params), level_index in zip(blocks, level_indexes):
        block = slice(offset, offset + params)
        level = reconstruction[level_index]
        term = (
            term
            + 2.0 * level * xp.dot(row_sums[block], differences[block])
            + level**2.0 * xp.sum(row_sums[block])
        )

    return term


def rounding_fractions_from(
    regularization_matrix: np.ndarray, constraints: np.ndarray, blocks: Blocks, xp=np
) -> np.ndarray:
    """
    Returns, for every block, the rounding error of `H` relative to the constraint of the data on the constant mode,
    `eps * max(diag(H)) * params / constraint`.

    Values far below one mean that `F + H` can be used as it is. A constraint which is not positive gives infinity.
    """
    diagonal = xp.diagonal(regularization_matrix)

    rounding = (
        np.finfo(np.float64).eps
        * xp.stack([xp.max(diagonal[o : o + params]) for o, params in blocks])
        * np.asarray([params for _, params in blocks], dtype=float)
    )
    constrained = constraints > 0.0

    return xp.where(
        constrained, rounding / xp.where(constrained, constraints, 1.0), xp.inf
    )


def _solution_scaled_from(matrix: np.ndarray, vector: np.ndarray, xp=np) -> np.ndarray:
    """
    The solution of a positive-definite system, which is factorized with a unit diagonal.
    """
    scale = 1.0 / xp.sqrt(xp.diagonal(matrix))
    matrix = matrix * scale[:, None] * scale[None, :]

    if xp is np:
        from scipy.linalg import cho_factor, cho_solve

        return scale * cho_solve(
            cho_factor(matrix, lower=True, check_finite=False),
            vector * scale,
            check_finite=False,
        )

    from jax.scipy.linalg import cho_factor, cho_solve

    return scale * cho_solve(cho_factor(matrix, lower=True), vector * scale)


def _free_variables_from(
    curvature_matrix: np.ndarray,
    regularization_matrix: np.ndarray,
    data_vector: np.ndarray,
    row_sums_free: np.ndarray,
    blocks: Blocks,
    fixed: np.ndarray,
    xp=np,
) -> Tuple[np.ndarray, List[int], np.ndarray]:
    """
    The solve of `solution_with_fixed_from`: the variables `u`, and the parameter which carries the level of every block
    and the value of that level.

    `row_sums_free` holds the row sums of the `H` of the free parameters alone.
    """
    free = xp.where(fixed, 0.0, 1.0)

    curvature_matrix_free = curvature_matrix * free[:, None] * free[None, :]

    # `H` is positive for every free parameter, and the largest entry of `F` is chosen only if the data constrain the
    # block, so a fixed parameter is never chosen while there is a free one.
    diagonal = free * xp.diagonal(regularization_matrix)

    block_slices = [slice(offset, offset + params) for offset, params in blocks]

    level_index_list = [
        offset
        + data_level_index_from(
            curvature_matrix=curvature_matrix_free[block, block],
            regularization_diagonal=diagonal[block],
            xp=xp,
        )
        for (offset, _), block in zip(blocks, block_slices)
    ]

    # A block which is fixed as a whole cannot be the reference.
    penalties = xp.stack(
        [
            xp.where(xp.any(~fixed[block]), xp.sum(row_sums_free[block]), xp.inf)
            for block in block_slices
        ]
    )
    level_variables = Levels(
        indexes=tuple(level_index_list), reference=xp.argmin(penalties)
    )

    matrix = separated_matrix_from(
        curvature_matrix=curvature_matrix_free,
        regularization_matrix=regularization_matrix * free[:, None] * free[None, :],
        row_sums=row_sums_free,
        blocks=blocks,
        levels=level_variables,
        xp=xp,
    )
    vector = data_vector_from(
        data_vector * free, blocks=blocks, levels=level_variables, xp=xp
    )

    # The level index of a block which is fixed as a whole is a fixed parameter, and `d_k` would then only repeat `m`.
    matrix = matrix * free[:, None] * free[None, :] + xp.diag(1.0 - free)
    vector = vector * free

    variables = _solution_scaled_from(matrix, vector, xp=xp)

    return (
        variables,
        level_index_list,
        _block_levels_from(variables, level_variables, xp=xp),
    )


def _free_variables_reduced_from(
    curvature_matrix: np.ndarray,
    regularization_matrix: np.ndarray,
    data_vector: np.ndarray,
    row_sums_free: np.ndarray,
    blocks: Blocks,
    fixed: np.ndarray,
) -> Tuple[np.ndarray, List[int], np.ndarray]:
    """
    `_free_variables_from` on the NumPy path, where shapes may depend on values: the fixed parameters are removed from the
    matrices first. In a positive-only solution they are often most of them, so this is several times faster.
    """
    ids = np.flatnonzero(~fixed)

    variables = np.zeros(fixed.shape[0])
    level_index_list = [offset for offset, _ in blocks]
    level_list = np.zeros(len(blocks))

    # The place of every block among the free parameters. A block which is fixed as a whole has none.
    blocks_free = {}

    for i, (offset, params) in enumerate(blocks):
        start, end = np.searchsorted(ids, (offset, offset + params))

        if end > start:
            blocks_free[i] = (int(start), int(end - start))

    if ids.size == 0:
        return variables, level_index_list, level_list

    rows_columns = np.ix_(ids, ids)

    if len(blocks_free) == 0:
        # Only parameters without a constant mode are free.
        matrix = curvature_matrix[rows_columns] + regularization_matrix[rows_columns]
        variables[ids] = _solution_scaled_from(matrix, data_vector[ids])

        return variables, level_index_list, level_list

    variables[ids], index_list, values = _free_variables_from(
        curvature_matrix=curvature_matrix[rows_columns],
        regularization_matrix=regularization_matrix[rows_columns],
        data_vector=data_vector[ids],
        row_sums_free=row_sums_free[ids],
        blocks=tuple(blocks_free.values()),
        fixed=np.zeros(ids.size, dtype=bool),
    )

    for i, index, value in zip(blocks_free, index_list, values):
        level_index_list[i] = ids[index]
        level_list[i] = value

    return variables, level_index_list, level_list


def solution_with_fixed_from(
    curvature_matrix: np.ndarray,
    regularization_matrix: np.ndarray,
    data_vector: np.ndarray,
    row_sums: np.ndarray,
    blocks: Blocks,
    fixed: np.ndarray,
    xp=np,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solves `(F + H) s = D` with the parameters of the boolean mask `fixed` held at zero, with the constant mode of every
    block separated, and returns the solution, the gradient `D - (F + H) s` and the tolerance below which the gradient
    counts as zero.

    Fixed parameters keep their rows, replaced by those of the identity, so the shapes are static under `jax.jit`. The
    NumPy path removes them instead, which gives the same solution faster (`_free_variables_reduced_from`). The level
    of a block is carried by the parameter `data_level_index_from` chooses of those which are not fixed. Links to
    fixed pixels do penalize the level, so the row sums of the remaining pixels are the analytic ones minus the
    entries of `H` in the fixed columns.

    The gradient of a fixed parameter is positive if the solution would improve by making that parameter positive. Its
    tolerance is relative to the terms which were summed. It must not be relative to the diagonal of `H`: the gradient
    of a pixel in a block which is wrongly fixed as a whole contains the data only, and is negligible next to `H`.
    """
    free = xp.where(fixed, 0.0, 1.0)

    row_sums_free = (row_sums - xp.matmul(regularization_matrix, 1.0 - free)) * free

    kwargs = {
        "curvature_matrix": curvature_matrix,
        "regularization_matrix": regularization_matrix,
        "data_vector": data_vector,
        "row_sums_free": row_sums_free,
        "blocks": blocks,
        "fixed": fixed,
    }

    if xp is np and np.any(fixed):
        variables, level_index_list, level_list = _free_variables_reduced_from(**kwargs)
    else:
        variables, level_index_list, level_list = _free_variables_from(**kwargs, xp=xp)

    # `H` acts on the differences from the level, in which a fixed pixel is minus the level, and on the level itself
    # through the row sums. The solution is only formed from the two for the terms of the data.
    differences = xp.array(variables)
    levels = xp.zeros(variables.shape[0])

    for (offset, params), level_index, level in zip(
        blocks, level_index_list, level_list
    ):
        block = slice(offset, offset + params)
        level = xp.where(xp.any(~fixed[block]), level, 0.0)

        values = xp.where(fixed[block], -level, variables[block])
        differences = _set(differences, block, values, xp=xp)
        differences = _set(differences, level_index, 0.0, xp=xp)
        levels = _set(levels, block, level, xp=xp)

    solution = (differences + levels) * free

    gradient = (
        data_vector
        - xp.matmul(curvature_matrix, solution)
        - xp.matmul(regularization_matrix, differences)
        - row_sums * levels
    )

    tolerance = 1.0e-9 * (
        xp.abs(data_vector) + xp.matmul(xp.abs(curvature_matrix), xp.abs(solution))
    ) + 1.0e-12 * (
        xp.matmul(xp.abs(regularization_matrix), xp.abs(differences))
        + xp.abs(row_sums * levels)
    )

    return solution, gradient, tolerance


ACTIVE_SET_PASSES_MAX = 100
"""
The largest number of exact solves `positive_only_refined_from` makes to correct its starting set of zeros.
"""


def _fixed_update_from(
    inputs: Tuple, blocks: Blocks, fixed: np.ndarray, xp=np
) -> Tuple[np.ndarray, bool, np.ndarray]:
    """
    One pass of `positive_only_refined_from`: the updated mask of the parameters held at zero, whether it changed, and the
    solution for the mask before the update.
    """
    solution, gradient, tolerance = solution_with_fixed_from(
        *inputs, blocks=blocks, fixed=fixed, xp=xp
    )

    negative = ~fixed & (solution < -_tolerance_from(solution, blocks=blocks, xp=xp))
    release = fixed & (gradient > tolerance) & ~xp.any(negative)

    return (fixed | negative) & ~release, xp.any(negative | release), solution


@lazy_jit(static_argnames=("blocks", "passes_max"))
def _fixed_from_while_loop(inputs: Tuple, blocks: Blocks, fixed, passes_max: int):
    """
    The passes of `positive_only_refined_from` on the JAX path, which return the final mask.

    A module-level function whose arrays are all arguments, so that an eager solve (`Analysis.fit_for_visualization`)
    reuses its compiled loop (see `autoarray.util.lazy_jit.lazy_jit`).
    """
    import jax
    import jax.numpy as jnp

    def body(carry):
        fixed, _, passes = carry
        fixed, changed, _ = _fixed_update_from(
            inputs=inputs, blocks=blocks, fixed=fixed, xp=jnp
        )
        return fixed, changed, passes + 1

    fixed, _, _ = jax.lax.while_loop(
        lambda carry: carry[1] & (carry[2] < passes_max),
        body,
        (fixed, jnp.asarray(True), 0),
    )
    return fixed


def positive_only_refined_from(
    curvature_matrix: np.ndarray,
    regularization_matrix: np.ndarray,
    data_vector: np.ndarray,
    row_sums: np.ndarray,
    blocks: Blocks,
    fixed: np.ndarray,
    xp=np,
) -> np.ndarray:
    """
    Returns the positive-only solution of `(F + H) s = D`, given an estimate `fixed` of which parameters are zero in it.

    Every pass solves exactly for the parameters which are not fixed. Those which are negative are then fixed. Once none
    is negative, the fixed parameters whose release would improve the solution are released. The solution is found when
    neither occurs. Doing both in the same pass can alternate between two sets forever. The estimate comes from a solve
    with a smaller `H` (see `AbstractInversion._reconstruction_positive_only_from`) and is normally right already.

    If `ACTIVE_SET_PASSES_MAX` is reached the last solution is returned with its negative values set to zero. It is then
    not the minimum of the objective, so the evidence is too low, never too high.
    """
    inputs = (curvature_matrix, regularization_matrix, data_vector, row_sums)

    if xp is np:
        for _ in range(ACTIVE_SET_PASSES_MAX):
            fixed_new, changed, solution = _fixed_update_from(
                inputs=inputs, blocks=blocks, fixed=fixed
            )

            if not changed:
                # The solve below would repeat this one.
                return np.where(solution < 0.0, 0.0, solution)

            fixed = fixed_new
    else:
        import jax

        # The set is found without a gradient. The solve below, on the final set, has the exact one.
        fixed = _fixed_from_while_loop(
            inputs=jax.lax.stop_gradient(inputs),
            blocks=blocks,
            fixed=jax.lax.stop_gradient(fixed),
            passes_max=ACTIVE_SET_PASSES_MAX,
        )

    solution, _, _ = solution_with_fixed_from(
        *inputs, blocks=blocks, fixed=fixed, xp=xp
    )

    return xp.where(solution < 0.0, 0.0, solution)
