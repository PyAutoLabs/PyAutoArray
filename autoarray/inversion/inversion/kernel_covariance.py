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

Which parameters are zero in the positive-only solution is found from the dual problem by the solvers used for every other
inversion. For `P` the inverse of `F + H` this is to minimize `l^T P l / 2 + l^T P D` for `l >= 0`, whose solution is
nonzero only for the parameters which are zero. `P` is computed from a Cholesky factor of `C`, to which a tiny jitter is added.
It decides only which parameters are zero: the solution and the evidence are then computed from `C` itself.
"""

from typing import NamedTuple, Optional, Tuple

import numpy as np

Blocks = Tuple[Tuple[int, int], ...]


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


def cholesky_factors_from(system: System, xp=np) -> Tuple[np.ndarray, ...]:
    """
    A Cholesky factor of every covariance matrix, with the smallest jitter on its diagonal which rounding error allows.

    These are not used for the evidence, other than for the value which is common to its two log determinants.
    """
    factor_list = []

    for covariance in system.covariance_list:
        jitter = 10.0 * covariance.shape[0] * np.finfo(np.float64).eps
        variances = xp.diagonal(covariance)

        if xp is not np:
            factor_list.append(
                xp.linalg.cholesky(covariance + xp.diag(jitter * variances))
            )
            continue

        while True:
            try:
                factor_list.append(
                    np.linalg.cholesky(covariance + np.diag(jitter * variances))
                )
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0

                if not jitter < 1.0e-6:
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
    xp=np,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The matrix `P = (F + H)^-1` and the vector `P D` of the dual problem, for the parameters `ids_to_keep` (`None` for all of
    them) with every other parameter held at zero. Both are scaled such that the diagonal of `P` is one.
    """
    if xp is np:
        from scipy.linalg import solve_triangular
    else:
        from jax.scipy.linalg import solve_triangular

    total = system.curvature_matrix.shape[0]
    regularized = np.zeros(total)
    regularized[regularized_ids_from(blocks=system.blocks)] = 1.0

    transform = _transform_from(system=system, matrix_list=factor_list, xp=xp)

    if xp is np:
        from scipy.linalg.blas import dtrmm

        # The factors are lower triangular, which halves the cost of the two largest products.
        matrix = dtrmm(1.0, transform, system.curvature_matrix, side=1, lower=1)
        matrix = dtrmm(1.0, transform, matrix, side=0, lower=1, trans_a=1)
    else:
        matrix = xp.matmul(transform.T, xp.matmul(system.curvature_matrix, transform))

    matrix = matrix + np.diag(regularized)

    # `P = K^T K`.
    factor = xp.linalg.cholesky(0.5 * (matrix + matrix.T))
    root = solve_triangular(factor, transform.T, lower=True)
    vector = xp.matmul(root, data_vector)

    if ids_to_keep is not None and len(ids_to_keep) < total:
        removed = np.setdiff1d(np.arange(total), np.asarray(ids_to_keep))
        edge = root[:, removed]
        edge = edge / xp.sqrt(xp.sum(edge**2, axis=0))
        gram = xp.matmul(edge.T, edge) + 1.0e-12 * np.eye(len(removed))
        edge = solve_triangular(xp.linalg.cholesky(gram), edge.T, lower=True)

        vector = vector - xp.matmul(edge.T, xp.matmul(edge, vector))
        root = root[:, ids_to_keep]
        root = root - xp.matmul(edge.T, xp.matmul(edge, root))

    root = root / xp.sqrt(xp.sum(root**2, axis=0))

    return xp.matmul(root.T, root), xp.matmul(root.T, vector)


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

    matrix, vector = dual_from(
        system=system,
        data_vector=data_vector,
        factor_list=factor_list,
        ids_to_keep=ids_to_keep,
        xp=xp,
    )
    multipliers, _, _ = solve_nnls_primal_with_status(
        matrix,
        -vector,
        target_kappa=1.0e-11,
        solver_tol=solver_tol,
        max_iter=50 if max_iter is None else max_iter,
    )

    # An interior-point solution has no exact zeros: of every parameter and its multiplier the smaller is the zero.
    values = xp.matmul(matrix, multipliers) + vector

    return xp.ones(total, dtype=bool).at[ids].set(multipliers > values)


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
