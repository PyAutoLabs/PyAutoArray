"""
The linear algebra of an inversion whose regularization is given by a kernel covariance matrix `C` (e.g. `MaternKernel`),
without the inverse `H = C^-1`.

`C` is singular to rounding error if its pixels are highly correlated (a large `scale` with a smooth kernel), so that `H`
can only be formed after a small "jitter" is added to its diagonal. The jitter is not a harmless numerical detail: it is a
prior in which every source pixel has a small independent variance. Where the kernel itself is too smooth for the data this
is what fits them, and the evidence then depends on the size of the jitter, by hundreds or more.

Nothing here needs `H`. The source is written `s = C y`, where `y = H s`, and a parameter without regularization (e.g. a
linear light profile) is its own variable. For `v` the vector of all variables, `x = T v` the parameters, where `T` is the
identity for the parameters without regularization and `C` for the others, and `R` the projection onto the others:

 - `(F + H) x = D` is `(F T + R) v = D`.
 - `s^T H s = y^T s`.
 - `log det(F + H) - log det(H) = log det(I + F C)`, over the regularized parameters.

A parameter which is held at zero (the positive-only solution, or a zeroed pixel at the edge of a mesh) replaces its row of
the first equation by `(T v)_i = 0`. All arrays therefore have the same shape whichever parameters these are.

Which parameters are zero in the positive-only solution is found by the solvers used for every other inversion, from a
Cholesky factor of `C` to which a tiny jitter is added. NumPy solves the dual problem (`dual_from`), in which its active-set
solver is exact. JAX solves for the parameters themselves with the matrix `F + H` of this factor (`primal_from`): with many
linear light profiles its interior-point solver does not converge for the dual. The factor decides only which parameters are
zero: the solution and the evidence are then computed from `C` itself, and the solution is checked against the conditions it
must satisfy (`positive_only_from`).
"""

from typing import NamedTuple, Optional, Tuple

import numpy as np

from autoarray.util.lazy_jit import lazy_jit

Blocks = Tuple[Tuple[int, int], ...]

# The largest jitter, relative to the variances, with which a factor of `C` is used to find the parameters which are zero.
JITTER_MAX = 1.0e-6

# The violation of the optimality conditions (see `violation_from`), relative to the parameter with the most signal to noise,
# above which the parameters which are zero are corrected, and the number of corrections. If `C` is singular to
# rounding error a few of them are wrong, although the solver converged.
VIOLATION_TOLERANCE = 1.0e-7
VIOLATION_STEPS = 30

# The violation above which there is no solution. It is in units of the noise and not relative to anything: relative to the
# signal to noise of the parameters, a bright light profile would make any source acceptable.
VIOLATION_SIGMA_MAX = 0.1


class System(NamedTuple):
    """
    Attributes
    ----------
    curvature_matrix
        The matrix `F` of all parameters.
    curvature_transform
        The matrix `F T`.
    covariance_list
        The covariance matrix `C` of every block.
    blocks
        The `(offset, params)` of every block of regularized parameters.
    """

    curvature_matrix: np.ndarray
    curvature_transform: np.ndarray
    covariance_list: Tuple[np.ndarray, ...]
    blocks: Blocks


def regularized_ids_from(blocks: Blocks) -> np.ndarray:
    """
    The indexes of the parameters which are in a block.
    """
    return np.concatenate(
        [np.arange(offset, offset + params) for offset, params in blocks]
    )


def _set(array: np.ndarray, index, values, xp=np) -> np.ndarray:
    if xp is np:
        array[index] = values
        return array

    return array.at[index].set(values)


def system_from(
    curvature_matrix: np.ndarray,
    covariance_list: Tuple[np.ndarray, ...],
    blocks: Blocks,
    xp=np,
) -> System:
    """
    The `System` of an inversion. Its matrix product `F T` is used by the solution and the log determinant.
    """
    curvature_transform = xp.array(curvature_matrix)

    for (offset, params), covariance in zip(blocks, covariance_list):
        block = slice(offset, offset + params)
        curvature_transform = _set(
            curvature_transform,
            (slice(None), block),
            xp.matmul(curvature_matrix[:, block], covariance),
            xp=xp,
        )

    return System(
        curvature_matrix=curvature_matrix,
        curvature_transform=curvature_transform,
        covariance_list=tuple(covariance_list),
        blocks=blocks,
    )


def _transform_from(system: System, matrix_list, xp=np) -> np.ndarray:
    """
    The matrix which is the identity outside the blocks and the entries of `matrix_list` within them.
    """
    transform = xp.eye(system.curvature_matrix.shape[0])

    for (offset, params), matrix in zip(system.blocks, matrix_list):
        block = slice(offset, offset + params)
        transform = _set(transform, (block, block), matrix, xp=xp)

    return transform


@lazy_jit(static_argnames=("jitter", "jitter_max"))
def _cholesky_jax_from(covariance, jitter: float, jitter_max: float):
    """
    The Cholesky factor of `covariance`, whose jitter is raised until there is one, as in `cholesky_factors_from`. It is NaN
    if there is none for a jitter below `jitter_max`. No gradient passes through it.

    A module-level function whose arrays are all arguments, so that an eager call (`Analysis.fit_for_visualization`)
    reuses its compiled loop (see `autoarray.util.lazy_jit.lazy_jit`).
    """
    import jax
    import jax.numpy as jnp

    covariance = jax.lax.stop_gradient(covariance)
    variances = jnp.diagonal(covariance)

    def factor_from(value):
        return jnp.linalg.cholesky(covariance + jnp.diag(value * variances))

    return jax.lax.while_loop(
        lambda state: ~jnp.all(jnp.isfinite(state[1])) & (10.0 * state[0] < jitter_max),
        lambda state: (10.0 * state[0], factor_from(10.0 * state[0])),
        (jnp.asarray(jitter), factor_from(jitter)),
    )[1]


def cholesky_factors_from(system: System, xp=np) -> Tuple[np.ndarray, ...]:
    """
    A Cholesky factor of every covariance matrix, with the smallest jitter on its diagonal which rounding error allows.

    These are not used for the evidence, other than for the value which is common to its two log determinants.
    """
    factor_list = []

    for covariance in system.covariance_list:
        jitter = 10.0 * covariance.shape[0] * np.finfo(np.float64).eps

        if xp is not np:
            factor_list.append(
                _cholesky_jax_from(
                    covariance=covariance, jitter=jitter, jitter_max=JITTER_MAX
                )
            )
            continue

        variances = np.diagonal(covariance)

        while True:
            try:
                factor_list.append(
                    np.linalg.cholesky(covariance + np.diag(jitter * variances))
                )
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0

                if not jitter < JITTER_MAX:
                    raise

    return tuple(factor_list)


def solution_from(
    system: System,
    data_vector: np.ndarray,
    fixed: Optional[np.ndarray] = None,
    xp=np,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The parameters `x` which solve `(F + H) x = D`, with those in the mask `fixed` held at zero, and `H x`, which is zero
    for the parameters without regularization.
    """
    total = system.curvature_matrix.shape[0]
    regularized = np.zeros(total)
    regularized[regularized_ids_from(blocks=system.blocks)] = 1.0

    transform = _transform_from(
        system=system, matrix_list=system.covariance_list, xp=xp
    )
    matrix = system.curvature_transform + np.diag(regularized)
    vector = data_vector

    if fixed is not None:
        matrix = xp.where(fixed[:, None], transform, matrix)
        vector = xp.where(fixed, 0.0, vector)

    # The rows and columns have units which differ by many orders of magnitude, so every one is scaled to order one.
    rows = 1.0 / xp.max(xp.abs(matrix), axis=1)
    columns = 1.0 / xp.max(xp.abs(matrix * rows[:, None]), axis=0)

    if xp is not np:
        from jax.lax import stop_gradient

        rows, columns = stop_gradient(rows), stop_gradient(columns)

    variables = columns * xp.linalg.solve(
        matrix * rows[:, None] * columns[None, :], vector * rows
    )
    solution = xp.matmul(transform, variables)

    if fixed is not None:
        solution = xp.where(fixed, 0.0, solution)

    return solution, variables * regularized


def dual_from(
    system: System,
    data_vector: np.ndarray,
    factor_list: Tuple[np.ndarray, ...],
    ids_to_keep: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The matrix `P = (F + H)^-1` and the vector `P D` of the dual problem, for the parameters `ids_to_keep` (`None` for all of
    them) with every other parameter held at zero. Both are scaled such that the diagonal of `P` is one.

    The dual problem is to minimize `l^T P l / 2 + l^T P D` for `l >= 0`, whose solution is nonzero only for the parameters
    which are zero. It is used by NumPy only.
    """
    from scipy.linalg import solve_triangular
    from scipy.linalg.blas import dtrmm

    total = system.curvature_matrix.shape[0]
    regularized = np.zeros(total)
    regularized[regularized_ids_from(blocks=system.blocks)] = 1.0

    transform = _transform_from(system=system, matrix_list=factor_list)

    # The factors are lower triangular, which halves the cost of the two largest products.
    matrix = dtrmm(1.0, transform, system.curvature_matrix, side=1, lower=1)
    matrix = dtrmm(1.0, transform, matrix, side=0, lower=1, trans_a=1)
    matrix = matrix + np.diag(regularized)

    # `P = K^T K`.
    factor = np.linalg.cholesky(0.5 * (matrix + matrix.T))
    root = solve_triangular(factor, transform.T, lower=True)
    vector = np.matmul(root, data_vector)

    if ids_to_keep is not None and len(ids_to_keep) < total:
        removed = np.setdiff1d(np.arange(total), ids_to_keep)
        edge = root[:, removed]
        edge = edge / np.sqrt(np.sum(edge**2, axis=0))
        gram = np.matmul(edge.T, edge) + 1.0e-12 * np.eye(len(removed))
        edge = solve_triangular(np.linalg.cholesky(gram), edge.T, lower=True)

        vector = vector - np.matmul(edge.T, np.matmul(edge, vector))
        root = root[:, ids_to_keep]
        root = root - np.matmul(edge.T, np.matmul(edge, root))

    root = root / np.sqrt(np.sum(root**2, axis=0))

    return np.matmul(root.T, root), np.matmul(root.T, vector)


def primal_from(
    system: System,
    data_vector: np.ndarray,
    factor_list: Tuple[np.ndarray, ...],
    ids_to_keep: Optional[np.ndarray] = None,
):
    """
    The matrix `F + H` and the vector `D` of the parameters `ids_to_keep` (`None` for all of them), where `H` is the inverse
    of the matrices whose Cholesky factors are `factor_list`. Both are scaled such that the diagonal of the matrix is one.

    It is used by JAX only.
    """
    import jax.numpy as jnp
    from jax.scipy.linalg import solve_triangular

    matrix = system.curvature_matrix

    for (offset, params), factor in zip(system.blocks, factor_list):
        block = slice(offset, offset + params)
        root = solve_triangular(factor, jnp.eye(params), lower=True)
        matrix = matrix.at[block, block].add(jnp.matmul(root.T, root))

    if ids_to_keep is not None:
        matrix = matrix[ids_to_keep][:, ids_to_keep]
        data_vector = data_vector[ids_to_keep]

    scale = 1.0 / jnp.sqrt(jnp.diagonal(matrix))

    return matrix * scale[:, None] * scale[None, :], data_vector * scale


def fixed_from(
    system: System,
    data_vector: np.ndarray,
    factor_list: Tuple[np.ndarray, ...],
    ids_to_keep: Optional[np.ndarray] = None,
    solver_tol: Optional[float] = None,
    max_iter: Optional[int] = None,
    xp=np,
) -> np.ndarray:
    """
    The mask of the parameters which are zero in the positive-only solution, including those not in `ids_to_keep`.
    """
    total = system.curvature_matrix.shape[0]
    ids = np.arange(total) if ids_to_keep is None else ids_to_keep

    if xp is np:
        from autoarray.util.fnnls import fnnls_cholesky

        matrix, vector = dual_from(
            system=system,
            data_vector=data_vector,
            factor_list=factor_list,
            ids_to_keep=ids_to_keep,
        )

        if np.all(vector >= 0.0):
            multipliers = np.zeros(vector.shape)
        else:
            try:
                multipliers = fnnls_cholesky(matrix, -vector, P_initial=vector < 0.0)
            except (RuntimeError, np.linalg.LinAlgError, ValueError):
                multipliers = fnnls_cholesky(
                    matrix, -vector, P_initial=np.zeros(vector.shape, dtype=bool)
                )

        fixed = np.ones(total, dtype=bool)
        fixed[ids] = multipliers > 0.0

        return fixed

    import jax

    from autoarray.util.jax_nnls import solve_nnls_primal_with_status

    # Which parameters are zero is not differentiable, and nor is it used as if it were.
    data_vector, factor_list = jax.lax.stop_gradient((data_vector, factor_list))
    system = system._replace(
        curvature_matrix=jax.lax.stop_gradient(system.curvature_matrix)
    )

    matrix, vector = primal_from(
        system=system,
        data_vector=data_vector,
        factor_list=factor_list,
        ids_to_keep=ids_to_keep,
    )
    values, _, _ = solve_nnls_primal_with_status(
        matrix,
        vector,
        target_kappa=1.0e-11,
        solver_tol=solver_tol,
        max_iter=50 if max_iter is None else max_iter,
    )

    # An interior-point solution has no exact zeros: of every parameter and its multiplier the smaller is the zero.
    multipliers = xp.matmul(matrix, values) - vector

    return xp.ones(total, dtype=bool).at[ids].set(multipliers > values)


def violation_from(
    system: System,
    data_vector: np.ndarray,
    solution: np.ndarray,
    regularized_solution: np.ndarray,
    fixed: np.ndarray,
    free: np.ndarray,
    xp=np,
) -> Tuple[np.ndarray, float]:
    """
    How much every parameter violates the conditions of the positive-only solution, as a value which is negative if it does,
    and the size of violation which rounding error may cause.

    A parameter must not be negative, and one held at zero must not have a gradient by which the fit improves if it
    increases. Both are in units of the noise: a value times the square root of the diagonal of `F`, for which every pixel of
    a block uses the largest of that block, as a pixel may have no data, and a gradient divided by it.

    Parameters
    ----------
    solution
        The parameters `x` of `solution_from`.
    regularized_solution
        The vector `H x` of `solution_from`.
    fixed
        The mask of the parameters held at zero.
    free
        The mask of the parameters which may be nonzero, which are those that are not removed from the solve.
    """
    units = xp.sqrt(xp.abs(xp.diagonal(system.curvature_matrix)))

    if xp is np:
        units = units.copy()

    for offset, params in system.blocks:
        block = slice(offset, offset + params)
        units = _set(units, block, xp.max(units[block]), xp=xp)

    units = xp.where(units > 0.0, units, 1.0)

    gradient = (
        xp.matmul(system.curvature_matrix, solution)
        + regularized_solution
        - data_vector
    )
    values = xp.where(fixed, gradient / units, solution * units)
    tolerance = VIOLATION_TOLERANCE * xp.max(xp.abs(data_vector) / units)

    return (
        xp.where(free, values, 0.0),
        xp.minimum(tolerance, 0.1 * VIOLATION_SIGMA_MAX),
    )


@lazy_jit(static_argnames=("blocks", "violation_steps"))
def _corrected_fixed_jax_from(
    system: System, blocks: Blocks, data_vector, fixed, free, violation_steps: int
):
    """
    The loop of `positive_only_from` on the JAX path which corrects the mask of the parameters that are zero. It returns the
    mask with the smallest violation, and that violation. The `blocks` of `system` are given separately, as they are static.

    A module-level function whose arrays are all arguments, so that an eager call (`Analysis.fit_for_visualization`)
    reuses its compiled loop (see `autoarray.util.lazy_jit.lazy_jit`).
    """
    import jax
    import jax.numpy as jnp

    # The set of parameters which are zero is not differentiable. The solution for the final set is, and is computed by
    # `positive_only_from`.
    constants = jax.lax.stop_gradient((system, data_vector))
    constant_system = constants[0]._replace(blocks=blocks)

    def violation_and_index_from(mask):
        solution = solution_from(constant_system, constants[1], mask, xp=jnp)
        violations, tolerance = violation_from(
            constant_system, constants[1], *solution, mask, free, xp=jnp
        )
        index = jnp.argmin(violations)

        return violations[index], index, tolerance

    def corrected_from(state):
        step, mask, _, index, best, best_violation = state
        mask = mask.at[index].set(~mask[index])
        violation, index, _ = violation_and_index_from(mask)
        better = violation > best_violation

        return (
            step + 1,
            mask,
            violation,
            index,
            jnp.where(better, mask, best),
            jnp.where(better, violation, best_violation),
        )

    violation, index, tolerance = violation_and_index_from(fixed)

    *_, fixed, violation = jax.lax.while_loop(
        lambda state: (state[0] < violation_steps) & (state[2] < -tolerance),
        corrected_from,
        (0, fixed, violation, index, fixed, violation),
    )
    return fixed, violation


def positive_only_from(
    system: System,
    data_vector: np.ndarray,
    factor_list: Tuple[np.ndarray, ...],
    ids_to_keep: Optional[np.ndarray] = None,
    solver_tol: Optional[float] = None,
    max_iter: Optional[int] = None,
    xp=np,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The positive-only solution, as the `x` and `H x` of `solution_from`.

    The parameters which are zero come from `fixed_from`. If `C` is singular to rounding error, or a solver did not converge,
    a few of them may be wrong, so the conditions of the solution are checked and the parameter which violates them the most
    is freed or fixed, for up to `VIOLATION_STEPS` times. The set with the smallest violation is used.

    If that violation is above `VIOLATION_SIGMA_MAX`, or the factor of `C` is not finite, there is no solution: a `RuntimeError` is raised by NumPy, and the solution is
    NaN on JAX, which a non-linear search handles as it does any other failure.
    """
    total = system.curvature_matrix.shape[0]
    free = xp.ones(total, dtype=bool)

    if ids_to_keep is not None:
        free = _set(xp.zeros(total, dtype=bool), ids_to_keep, True, xp=xp)

    fixed = fixed_from(
        system=system,
        data_vector=data_vector,
        factor_list=factor_list,
        ids_to_keep=ids_to_keep,
        solver_tol=solver_tol,
        max_iter=max_iter,
        xp=xp,
    )

    if xp is np:
        best, best_violation = None, -np.inf

        for step in range(VIOLATION_STEPS + 1):
            solution = solution_from(system, data_vector, fixed)
            violations, tolerance = violation_from(
                system, data_vector, *solution, fixed, free
            )
            index = np.argmin(violations)

            if violations[index] > best_violation:
                best, best_violation = solution, violations[index]

            if not violations[index] < -tolerance:
                break

            fixed = fixed.copy()
            fixed[index] = ~fixed[index]

        if not best_violation > -VIOLATION_SIGMA_MAX:
            raise RuntimeError("The positive-only solution was not found.")

        return best

    fixed, violation = _corrected_fixed_jax_from(
        system=system._replace(blocks=()),
        blocks=system.blocks,
        data_vector=data_vector,
        fixed=fixed,
        free=free,
        violation_steps=VIOLATION_STEPS,
    )

    # The comparison is `False` for NaN.
    valid = violation > -VIOLATION_SIGMA_MAX

    for factor in factor_list:
        valid = valid & xp.all(xp.isfinite(factor))

    solution, regularized_solution = solution_from(system, data_vector, fixed, xp=xp)

    return (
        xp.where(valid, solution, xp.nan),
        xp.where(valid, regularized_solution, xp.nan),
    )


def log_det_difference_from(system: System, xp=np) -> float:
    """
    `log det(F + H) - log det(H)` over the regularized parameters, which is `log det(I + F C)`.
    """
    ids = regularized_ids_from(blocks=system.blocks)
    matrix = system.curvature_transform[ids][:, ids] + np.eye(len(ids))

    return xp.linalg.slogdet(matrix)[1]


def log_det_regularization_from(factor_list: Tuple[np.ndarray, ...], xp=np) -> float:
    """
    `log det(H)` from the Cholesky factors of the covariance matrices.

    It cancels in the evidence, and is known only roughly if `C` is singular to rounding error. No gradient passes through it.
    """
    value = -2.0 * sum(xp.sum(xp.log(xp.diagonal(factor))) for factor in factor_list)

    if xp is np:
        return value

    from jax.lax import stop_gradient

    return stop_gradient(xp.where(xp.isfinite(value), value, 0.0))
