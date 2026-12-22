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

`T` is unit triangular with `l` ordered first, so `det(T) = 1` and

    log det(F + H) = log det(T^T (F + H) T),    s^T H s = u^T (T^T H T) u

hold exactly. Row and column `l` of `T^T H T` are the row sums of `H`, which every scheme knows analytically
(`AbstractRegularization.regularization_row_sums_from`), so they are inserted rather than summed from the large,
rounded entries of `H`. All other entries of `T^T H T` are those of `H`. The large numbers therefore never meet the
constant mode, at any coefficient.

Which pixel carries the level matters. The adaptive schemes may smooth one region of the source many orders of magnitude
more strongly than another, and a strongly smoothed region is itself a nearly free constant mode: if `l` is outside it,
its level is held by a small difference of large, rounded numbers again. The level is therefore carried by the pixel with
the largest diagonal entry of `H` (`level_indexes_from`).

A block is described by `(offset, params)`: the index of its first parameter and its number of parameters. Blocks and
their sizes are Python integers and the levels are only used as indexes, so all functions may be called inside `jax.jit`.
"""

from typing import Tuple

import numpy as np

Blocks = Tuple[Tuple[int, int], ...]


def _set(array: np.ndarray, index, values, xp=np) -> np.ndarray:
    """
    Returns `array` with `values` at `index`. The NumPy path writes in place, so callers pass an array they own.
    """
    if xp is np:
        array[index] = values
        return array

    return array.at[index].set(values)


def level_indexes_from(
    regularization_matrix: np.ndarray, blocks: Blocks, xp=np
) -> Tuple[int, ...]:
    """
    Returns, for every block, the index of the parameter which carries its level: the most strongly regularized one.
    """
    diagonal = xp.diagonal(regularization_matrix)

    return tuple(
        offset + xp.argmax(diagonal[offset : offset + params])
        for offset, params in blocks
    )


def curvature_matrix_from(
    curvature_matrix: np.ndarray, blocks: Blocks, level_indexes, xp=np
) -> np.ndarray:
    """
    Returns `T^T F T`, whose rows and columns at the level of every block are the sums over that block.
    """
    matrix = xp.array(curvature_matrix)

    for (offset, params), level in zip(blocks, level_indexes):
        block = slice(offset, offset + params)
        matrix = _set(
            matrix, (slice(None), level), xp.sum(matrix[:, block], axis=1), xp=xp
        )
        matrix = _set(
            matrix, (level, slice(None)), xp.sum(matrix[block, :], axis=0), xp=xp
        )

    return matrix


def regularization_matrix_from(
    regularization_matrix: np.ndarray,
    row_sums: np.ndarray,
    blocks: Blocks,
    level_indexes,
    xp=np,
) -> np.ndarray:
    """
    Returns `T^T H T`, whose rows and columns at the level of every block are the analytic row sums of `H`.

    `H` is block diagonal, so outside the block these rows and columns are zero already.
    """
    matrix = xp.array(regularization_matrix)

    for (offset, params), level in zip(blocks, level_indexes):
        block = slice(offset, offset + params)
        # Zero, unless the entry which is overwritten is not finite. `argmax` selects such an entry, and hiding it would
        # give a finite evidence for a matrix which is not.
        not_finite = 0.0 * regularization_matrix[level, level]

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
        diagonal = 1.0 + 0.0 * matrix[index, index]

        matrix = _set(matrix, (index, slice(None)), 0.0, xp=xp)
        matrix = _set(matrix, (slice(None), index), 0.0, xp=xp)
        matrix = _set(matrix, (index, index), diagonal, xp=xp)

    return matrix


def data_vector_from(
    data_vector: np.ndarray, blocks: Blocks, level_indexes, xp=np
) -> np.ndarray:
    """
    Returns `T^T D`, whose value at the level of every block is the sum over that block.
    """
    vector = xp.array(data_vector)

    for (offset, params), level in zip(blocks, level_indexes):
        vector = _set(
            vector, level, xp.sum(data_vector[offset : offset + params]), xp=xp
        )

    return vector


def variables_from(
    reconstruction: np.ndarray, blocks: Blocks, level_indexes, xp=np
) -> np.ndarray:
    """
    Returns `u = T^-1 s`: the level of every block at its level index and the differences from it elsewhere.
    """
    variables = xp.array(reconstruction)

    for (offset, params), level in zip(blocks, level_indexes):
        block = slice(offset, offset + params)
        value = reconstruction[level]
        variables = _set(variables, block, reconstruction[block] - value, xp=xp)
        variables = _set(variables, level, value, xp=xp)

    return variables


def reconstruction_from(
    variables: np.ndarray, blocks: Blocks, level_indexes, xp=np
) -> np.ndarray:
    """
    Returns `s = T u`, the inverse of `variables_from`.
    """
    reconstruction = xp.array(variables)

    for (offset, params), level in zip(blocks, level_indexes):
        block = slice(offset, offset + params)
        value = variables[level]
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
    variables: np.ndarray,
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
    differences = xp.array(variables)

    for level_index in level_indexes:
        differences = _set(differences, level_index, 0.0, xp=xp)

    term = xp.matmul(differences, xp.matmul(regularization_matrix, differences))

    for (offset, params), level_index in zip(blocks, level_indexes):
        block = slice(offset, offset + params)
        level = variables[level_index]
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
    level of a block is carried by its most strongly regularized parameter which is not fixed. Links to fixed pixels do
    penalize the level, so the row sums of the remaining pixels are the analytic ones minus the entries of `H` in the
    fixed columns.

    The gradient of a fixed parameter is positive if the solution would improve by making that parameter positive. Its
    tolerance is relative to the terms which were summed. It must not be relative to the diagonal of `H`: the gradient
    of a pixel in a block which is wrongly fixed as a whole contains the data only, and is negligible next to `H`.
    """
    free = xp.where(fixed, 0.0, 1.0)

    row_sums_free = (row_sums - xp.matmul(regularization_matrix, 1.0 - free)) * free

    matrix_f = curvature_matrix * free[:, None] * free[None, :]
    matrix_h = regularization_matrix * free[:, None] * free[None, :]
    vector = data_vector * free

    # Positive for every free parameter, so that a fixed one is never chosen while there is a free one.
    diagonal = xp.diagonal(regularization_matrix)

    level_index_list = []

    for offset, params in blocks:
        block = slice(offset, offset + params)
        level_index = offset + xp.argmax(free[block] * diagonal[block])
        level_index_list.append(level_index)

        # If the whole block is fixed all of these are zero.
        sums = xp.sum(matrix_f[:, block], axis=1)
        matrix_f = _set(matrix_f, (slice(None), level_index), sums, xp=xp)
        sums = xp.sum(matrix_f[block, :], axis=0)
        matrix_f = _set(matrix_f, (level_index, slice(None)), sums, xp=xp)

        sums = row_sums_free[block]
        matrix_h = _set(matrix_h, (block, level_index), sums, xp=xp)
        matrix_h = _set(matrix_h, (level_index, block), sums, xp=xp)
        matrix_h = _set(matrix_h, (level_index, level_index), xp.sum(sums), xp=xp)

        vector = _set(vector, level_index, xp.sum(vector[block]), xp=xp)

    matrix = matrix_f + matrix_h + xp.diag(1.0 - free)

    scale = 1.0 / xp.sqrt(xp.diagonal(matrix))
    matrix = matrix * scale[:, None] * scale[None, :]

    if xp is np:
        from scipy.linalg import cho_factor, cho_solve

        variables = scale * cho_solve(
            cho_factor(matrix, lower=True, check_finite=False),
            vector * scale,
            check_finite=False,
        )
    else:
        from jax.scipy.linalg import cho_factor, cho_solve

        variables = scale * cho_solve(cho_factor(matrix, lower=True), vector * scale)

    # `H` acts on the differences from the level, in which a fixed pixel is minus the level, and on the level itself
    # through the row sums. The solution is only formed from the two for the terms of the data.
    differences = xp.array(variables)
    levels = xp.zeros(variables.shape[0])

    for (offset, params), level_index in zip(blocks, level_index_list):
        block = slice(offset, offset + params)
        level = xp.where(xp.any(~fixed[block]), variables[level_index], 0.0)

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


ACTIVE_SET_PASSES_MAX = 30
"""
The largest number of exact solves `positive_only_refined_from` makes to correct its starting set of zeros.
"""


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

    def update_from(fixed, inputs):
        solution, gradient, tolerance = solution_with_fixed_from(
            *inputs, blocks=blocks, fixed=fixed, xp=xp
        )

        negative = ~fixed & (
            solution < -_tolerance_from(solution, blocks=blocks, xp=xp)
        )
        release = fixed & (gradient > tolerance) & ~xp.any(negative)

        return (fixed | negative) & ~release, xp.any(negative | release)

    if xp is np:
        for _ in range(ACTIVE_SET_PASSES_MAX):
            fixed_new, changed = update_from(fixed=fixed, inputs=inputs)

            if not changed:
                break

            fixed = fixed_new
    else:
        import jax

        # The set is found without a gradient. The solve below, on the final set, has the exact one.
        inputs_static = jax.lax.stop_gradient(inputs)

        def body(carry):
            fixed, _, passes = carry
            fixed, changed = update_from(fixed=fixed, inputs=inputs_static)
            return fixed, changed, passes + 1

        fixed, _, _ = jax.lax.while_loop(
            lambda carry: carry[1] & (carry[2] < ACTIVE_SET_PASSES_MAX),
            body,
            (jax.lax.stop_gradient(fixed), xp.asarray(True), 0),
        )

    solution, _, _ = solution_with_fixed_from(
        *inputs, blocks=blocks, fixed=fixed, xp=xp
    )

    return xp.where(solution < 0.0, 0.0, solution)
