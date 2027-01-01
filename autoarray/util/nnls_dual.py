"""
The positive-only solution of a linear system from one Cholesky factor of the whole system.

The positive-only solution minimizes `s^T M s / 2 - D^T s` with `s >= 0`. An active-set solver such as
`autoarray.util.fnnls` solves for the parameters which are not zero, corrects which these are, and factorizes the matrix
of the new set again (or updates its factor). For a pixelization that is five to ten factorizations, most of a likelihood
evaluation.

The same problem can be solved for the parameters which *are* zero. With `x0 = M^-1 D`, the solution which allows negative
values, and `l >= 0` the force which holds every parameter `z` of a set `Z` at or above zero

    s = x0 + (M^-1)_(:, Z) l,        minimize    l^T G l / 2 + x0_Z^T l    with    l >= 0,    G = (M^-1)_ZZ

which is a positive-only problem again, with one value for every parameter of `Z`. `M` is factorized once, `G` is formed from
triangular solves with that factor, and everything after that has the size of `Z`. `Z` starts empty, and those parameters
which are negative in the current solution are added to it until none is. A parameter in `Z` need not be zero in the solution,
so adding one too many costs time but does not change the result.

This is fast if a minority of the parameters are zero, which is normal for a pixelization. The function returns `None` if
they are not, or if its solution is not accurate, and the caller then uses its active-set solver.

`M` may be factorized in other variables `u`, with `s = T u`, if these are more accurate (see
`autoarray.inversion.inversion.constant_mode`). Its inverse is then `T (T^T M T)^-1 T^T`.
"""

from typing import Callable, NamedTuple, Optional, Sequence

import numpy as np

from autoarray.util.fnnls import fnnls_cholesky, initial_passive_set_from

DUAL_PARAMS_MIN = 300
"""
The number of parameters below which `positive_only_from_matrix` leaves the solve to the active-set solver, which then takes
a few milliseconds or less.
"""

DUAL_BATCH = 100
"""
The most parameters added to `Z` at once. Holding the most negative ones at zero raises others which were negative, so adding
all of them at once makes `Z` up to four times larger than it need be.
"""

DUAL_FRACTION_MAX = 0.5
"""
The size of `Z`, as a fraction of all parameters, above which `positive_only_from_matrix` stops. The active-set solver, whose
matrices are then small, is as fast.
"""

DUAL_ZEROS_MAX = 0.4
"""
The fraction of parameters which are zero in the previous solution above which `reconstruction_positive_only_from` uses the
active-set solver, seeded with that solution, without trying this one.
"""

DUAL_RESIDUAL_MAX = 1.0e-7
"""
The largest residual of the solution which is accepted, relative to the largest value of the data vector. It is tested as it
is, and with both in units of the square root of the matrix's diagonal, so that a parameter in small units is not missed.
"""

ROUNDS_MAX = 60


class DualSolution(NamedTuple):
    """
    The positive-only solution, the boolean mask of the parameters which are zero in it, and that of those which are not
    positive in the solution which allows negative values.
    """

    solution: np.ndarray
    fixed: np.ndarray
    fixed_start: np.ndarray


def _identity(values: np.ndarray) -> np.ndarray:
    return values


def positive_only_from_factor(
    lower: np.ndarray,
    data_vector: np.ndarray,
    diagonal: np.ndarray,
    residual_from: Callable,
    held: Optional[np.ndarray] = None,
    to_variables: Callable = _identity,
    from_variables: Callable = _identity,
    fraction_max: float = DUAL_FRACTION_MAX,
) -> Optional[DualSolution]:
    """
    Returns the positive-only solution of `M s = D` given the Cholesky factor of `M`, or `None` if it was not found (see
    `positive_only_from_solves`).

    Parameters
    ----------
    lower
        The lower Cholesky factor of `T^T M T`, in Fortran order. Only its lower triangle is read.
    held
        The indexes of parameters which are zero whatever their gradient, e.g. the edge pixels of a mesh.
    to_variables
        A function which returns `T^T v` for a vector `v`, or for a matrix as a set of columns. The default is no
        transformation.
    from_variables
        A function which returns `T u` for a vector `u`.

    The other parameters are those of `positive_only_from_solves`.
    """
    from scipy.linalg import blas

    total = data_vector.shape[0]

    def forward_from(vector):
        return blas.dtrsv(lower, to_variables(vector), lower=1)

    def solution_from(variables):
        return from_variables(blas.dtrsv(lower, variables, lower=1, trans=1))

    def columns_from(ids):
        columns = np.zeros((total, len(ids)), order="F")
        columns[ids, np.arange(len(ids))] = 1.0
        return blas.dtrsm(
            1.0,
            lower,
            np.asfortranarray(to_variables(columns)),
            lower=1,
            overwrite_b=1,
        )

    if held is not None and len(held) > 0:
        basis = np.linalg.qr(columns_from(held))[0]

        def without_held_from(values):
            return values - basis @ (basis.T @ values)

    else:
        without_held_from = _identity

    return positive_only_from_solves(
        forward_from=lambda vector: without_held_from(forward_from(vector)),
        solution_from=solution_from,
        columns_from=lambda ids: without_held_from(columns_from(ids)),
        data_vector=data_vector,
        diagonal=diagonal,
        residual_from=residual_from,
        held=held,
        fraction_max=fraction_max,
    )


def _products_from(columns_0, columns_1, ids_0, ids_1) -> np.ndarray:
    return columns_0.T @ columns_1


def positive_only_from_solves(
    forward_from: Callable,
    solution_from: Callable,
    columns_from: Callable,
    data_vector: np.ndarray,
    diagonal: np.ndarray,
    residual_from: Callable,
    held: Optional[np.ndarray] = None,
    fraction_max: float = DUAL_FRACTION_MAX,
    products_from: Callable = _products_from,
    solves_without: Optional[Callable] = None,
) -> Optional[DualSolution]:
    """
    Returns the positive-only solution of `M s = D` given functions which solve with a factorization `L L^T` of `T^T M T`, or
    `None` if it was not found.

    The solution on the final set of zeros has one step of iterative refinement. It is returned only if its residual,
    computed from `M` itself by `residual_from`, satisfies the conditions of the solution: zero for the parameters which are
    not zero, and not positive for those which are.

    Parameters
    ----------
    forward_from
        A function which returns `L^-1 T^T v` for a vector `v`.
    solution_from
        A function which returns `T L^-T y` for a vector `y`.
    columns_from
        A function which returns `L^-1 T^T e_j` for the parameters `j` of an array of indexes, as columns.
    data_vector
        The vector `D`.
    diagonal
        The diagonal of `M`, which sets the natural size of every parameter.
    residual_from
        A function which returns `D - M s` for a solution `s`.
    held
        The indexes of parameters which are zero whatever their gradient, e.g. the edge pixels of a mesh. The functions above
        solve the system without them.
    fraction_max
        The size of `Z`, as a fraction of all parameters, above which `None` is returned.
    products_from
        A function which returns the products `A^T B` of two sets of columns, given these and the parameters they belong to. A
        factorization whose columns are mostly zero can skip those values.
    solves_without
        A function which is given the parameters which are zero and returns an object whose methods `forward_from`,
        `solution_from`, `columns_from` and `products_from` are those of the system without them, or without some of them,
        which are its `removed_ids`. It is used if the first solution is not accurate, which happens if parameters are
        degenerate, e.g. light profiles of the same shape. With all but one of them removed the system is not.
    """
    from scipy.linalg import lapack

    total = data_vector.shape[0]
    capacity = int(fraction_max * total)

    if held is None:
        held = np.zeros(0, dtype=int)

    vector = forward_from(data_vector)
    solution = solution_from(vector)

    if not np.all(np.isfinite(solution)):
        return None

    scale = np.sqrt(diagonal)
    fixed_start = ~(solution > 0.0)

    # `candidate` is the mask of the parameters which are held or in `Z`, whose indexes are `ids` in the order of `columns`.
    candidate = np.zeros(total, dtype=bool)
    candidate[held] = True

    ids = np.zeros(0, dtype=int)
    columns = np.empty((vector.shape[0], capacity), order="F")
    gram = np.empty((capacity, capacity))
    forces = np.zeros(0)
    size = 0

    for i in range(ROUNDS_MAX):
        natural = solution * scale
        rounding = 1.0e-13 * np.max(np.abs(natural))
        negative = np.flatnonzero((natural < -rounding) & ~candidate)

        if negative.size == 0:
            break

        # The first two batches have an effect on most of the other negative values. Of those left, most will be in `Z`.
        if i >= 2 and size + negative.size > capacity:
            return None

        if negative.size > DUAL_BATCH:
            order = np.argpartition(natural[negative], DUAL_BATCH)
            negative = negative[order[:DUAL_BATCH]]

        size_new = size + negative.size

        if size_new > capacity:
            return None

        candidate[negative] = True
        ids = np.concatenate([ids, negative])

        columns[:, size:size_new] = columns_from(negative)
        products = products_from(
            columns[:, :size_new], columns[:, size:size_new], ids, negative
        )
        gram[:size_new, size:size_new] = products
        gram[size:size_new, :size] = products[:size].T
        size = size_new

        matrix = gram[:size, :size]
        target = -(columns[:, :size].T @ vector)

        start = initial_passive_set_from(
            matrix,
            target,
            guess=np.concatenate([forces > 0.0, np.ones(negative.size, dtype=bool)]),
        )
        forces = fnnls_cholesky(
            matrix,
            target,
            P_initial=start.passive_set,
            P_initial_factor=start.factor,
        )

        solution = solution_from(vector + columns[:, :size] @ forces)
    else:
        return None

    active = np.flatnonzero(forces > 0.0)

    fixed = np.zeros(total, dtype=bool)
    fixed[held] = True
    fixed[ids[active]] = True

    refine_kwargs = {
        "data_vector": data_vector,
        "fixed": fixed,
        "held": held,
        "diagonal": diagonal,
        "residual_from": residual_from,
    }

    solution = _refined_from(
        solution=solution,
        forward_from=forward_from,
        solution_from=solution_from,
        columns=columns[:, active],
        gram=gram[np.ix_(active, active)],
        **refine_kwargs,
    )

    if solution is None and solves_without is not None and active.size > 0:
        solves = solves_without(ids[active])
        ids_left = np.setdiff1d(ids[active], solves.removed_ids)

        if len(ids_left) < active.size:
            columns = solves.columns_from(ids_left)

            solution = _refined_from(
                solution=np.zeros(total),
                forward_from=solves.forward_from,
                solution_from=solves.solution_from,
                columns=columns,
                gram=solves.products_from(columns, columns, ids_left, ids_left),
                **refine_kwargs,
            )

    if solution is None:
        return None

    return DualSolution(solution=solution, fixed=fixed, fixed_start=fixed_start)


def _refined_from(
    solution: np.ndarray,
    forward_from: Callable,
    solution_from: Callable,
    columns: np.ndarray,
    gram: np.ndarray,
    data_vector: np.ndarray,
    fixed: np.ndarray,
    held: np.ndarray,
    diagonal: np.ndarray,
    residual_from: Callable,
) -> Optional[np.ndarray]:
    """
    Returns the solution with the parameters `fixed` at zero after one step of iterative refinement, or `None` if it does not
    satisfy the conditions of the positive-only solution.

    Parameters
    ----------
    solution
        The solution to start from.
    columns
        `L^-1 T^T e_j` of the parameters `j` which are fixed by a force, i.e. are not already absent from `L`.
    gram
        The products of these columns with each other.

    The other parameters are those of `positive_only_from_solves`.
    """
    from scipy.linalg import lapack

    scale = np.sqrt(diagonal)
    solution = np.where(fixed, 0.0, solution)

    if columns.shape[1] > 0:
        factor, info = lapack.dpotrf(gram, lower=1)

        if info != 0:
            return None

    correction = forward_from(residual_from(solution))

    if columns.shape[1] > 0:
        correction -= (
            columns @ (lapack.dpotrs(factor, columns.T @ correction, lower=1)[0])
        )

    solution = solution + np.where(fixed, 0.0, solution_from(correction))

    natural = solution * scale
    largest = np.max(np.abs(natural))

    if not np.isfinite(largest) or np.min(natural) < -1.0e-9 * largest:
        return None

    solution = np.where(solution < 0.0, 0.0, solution)

    residual = residual_from(solution)
    residual[held] = 0.0
    residual = np.where(fixed, np.maximum(residual, 0.0), np.abs(residual))

    for units in (1.0, scale):
        largest = np.max(np.abs(data_vector / units))

        if not np.max(residual / units) <= DUAL_RESIDUAL_MAX * largest:
            return None

    return solution


def positive_only_from_matrix(
    matrix: np.ndarray,
    data_vector: np.ndarray,
    factor: Optional[dict] = None,
    last: Sequence[int] = (),
) -> Optional[DualSolution]:
    """
    Returns the positive-only solution of `matrix` and `data_vector` from one factorization of `matrix`, or `None` if it was
    not found or the matrix is small, where the caller's active-set solver should be used.

    Parameters
    ----------
    matrix
        The symmetric positive-definite matrix `M`, for an inversion the curvature plus regularization matrix.
    data_vector
        The vector `D`.
    factor
        If a dict is passed it is filled with the factor of `matrix`, as `fnnls_cholesky` does with that of its passive
        set (here that of every parameter), for the log determinant of the evidence.
    last
        The indexes of parameters which are factorized last, those without regularization. The determinant of the others is
        then that of the factor's leading block.
    """
    from scipy.linalg import lapack

    matrix = np.asarray(matrix, dtype=float)
    data_vector = np.asarray(data_vector, dtype=float)
    total = data_vector.shape[0]

    if total < DUAL_PARAMS_MIN:
        return None

    order = np.arange(total)

    if len(last) > 0:
        order = np.concatenate([np.setdiff1d(order, last), np.asarray(last, dtype=int)])
        matrix_ordered = matrix.take(order, axis=0).take(order, axis=1)
    else:
        matrix_ordered = matrix

    # Transposed, a symmetric matrix in C order is in the order LAPACK works in.
    lower, info = lapack.dpotrf(
        matrix_ordered.T, lower=1, clean=1, overwrite_a=int(len(last) > 0)
    )

    if info != 0:
        return None

    def from_variables(variables):
        solution = np.empty_like(variables)
        solution[order] = variables
        return solution

    try:
        result = positive_only_from_factor(
            lower=lower,
            data_vector=data_vector,
            diagonal=np.diagonal(matrix),
            residual_from=lambda solution: data_vector - matrix @ solution,
            to_variables=lambda vector: vector[order],
            from_variables=from_variables,
        )
    except (RuntimeError, np.linalg.LinAlgError, ValueError):
        return None

    if result is None:
        return None

    if factor is not None:
        factor["U_buffer"] = lower.T
        factor["k_active"] = total
        factor["passive_set"] = order
        factor["matrix_shape"] = (total, total)

    return result
