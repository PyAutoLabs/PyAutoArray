"""
Tests of the positive-only solution from one factorization, `autoarray.util.nnls_dual`.

The reference is `fnnls_cholesky`, the solver it is used in place of, and the conditions a solution must satisfy.
"""

import numpy as np
import pytest

from autoarray import Settings
from autoarray.inversion.inversion import inversion_util, nnls_memo
from autoarray.util import nnls_dual
from autoarray.util.fnnls import fnnls_cholesky


def _system(total=400, seed=0, level=1.0, spread=0.0):
    """
    A system like that of a pixelization: a smoothing matrix plus the information of blurred data. `level` offsets the
    solution, so that a larger one has fewer zeros, and `spread` is the decades over which the parameters' units vary.
    """
    rng = np.random.default_rng(seed)

    mapping = rng.uniform(size=(2 * total, total)) * (
        rng.uniform(size=(2 * total, total)) < 0.02
    )
    difference = np.eye(total) - np.eye(total, k=1)
    matrix = mapping.T @ mapping + 0.1 * difference.T @ difference
    truth = level + rng.normal(size=total)
    data_vector = mapping.T @ (mapping @ truth + 0.3 * rng.normal(size=2 * total))

    units = 10.0 ** (spread * rng.uniform(-1.0, 1.0, size=total))

    return matrix * units[:, None] * units[None, :], data_vector * units


def _assert_optimal(matrix, data_vector, solution, held=()):
    gradient = data_vector - matrix @ solution
    size = np.abs(matrix) @ solution + np.abs(data_vector)
    free = np.ones(solution.shape[0], dtype=bool)
    free[list(held)] = False

    assert np.all(solution >= 0.0)
    assert np.all(solution[~free] == 0.0)
    assert np.all(
        np.abs(gradient[free & (solution > 0.0)] / size[free & (solution > 0.0)])
        < 1.0e-10
    )
    assert np.all(gradient[free] / size[free] < 1.0e-10)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("level, spread", [(1.0, 0.0), (2.0, 0.0), (1.0, 3.0)])
def test__positive_only_from_matrix__is_the_active_set_solution(seed, level, spread):
    matrix, data_vector = _system(seed=seed, level=level, spread=spread)

    result = nnls_dual.positive_only_from_matrix(matrix, data_vector)
    expected = fnnls_cholesky(matrix, data_vector)

    assert 0 < np.count_nonzero(result.fixed) < 200
    assert np.array_equal(result.fixed, expected == 0.0)
    assert result.solution == pytest.approx(expected, rel=1.0e-8)
    _assert_optimal(matrix, data_vector, result.solution)


def test__positive_only_from_matrix__no_zeros_is_the_linear_solution():
    matrix, _ = _system()
    data_vector = matrix @ np.linspace(1.0, 2.0, 400)

    result = nnls_dual.positive_only_from_matrix(matrix, data_vector)

    assert not np.any(result.fixed)
    assert result.solution == pytest.approx(np.linspace(1.0, 2.0, 400), rel=1.0e-10)


def test__positive_only_from_matrix__factor_is_that_of_the_whole_matrix():
    matrix, data_vector = _system()
    factor = {}

    nnls_dual.positive_only_from_matrix(matrix, data_vector, factor=factor)

    upper = factor["U_buffer"]

    assert factor["k_active"] == 400
    assert upper.T @ upper == pytest.approx(matrix, abs=1.0e-10)
    assert inversion_util.log_det_from_passive_cholesky_from(
        matrix=matrix,
        U_buffer=upper,
        k_active=factor["k_active"],
        passive_set=factor["passive_set"],
    ) == pytest.approx(np.linalg.slogdet(matrix)[1], rel=1.0e-12)


def test__positive_only_from_matrix__declines():
    # Too small, too many zeros, and not positive-definite. The factor of a declined solve is not published.
    factor = {}

    for matrix, data_vector in [
        _system(total=100),
        _system(level=-3.0),
        (-np.eye(400), np.ones(400)),
    ]:
        assert (
            nnls_dual.positive_only_from_matrix(matrix, data_vector, factor=factor)
            is None
        )
        assert factor == {}


@pytest.mark.parametrize("held", [None, np.arange(0, 400, 9)])
def test__positive_only_from_factor__held_parameters_and_other_variables(held):
    matrix, data_vector = _system(seed=3)

    # Variables `s = T u`, for any invertible `T`.
    transform = np.eye(400) + np.tril(
        np.random.default_rng(0).normal(size=(400, 400)), -1
    ) * (0.1 / np.sqrt(400))

    result = nnls_dual.positive_only_from_factor(
        lower=np.asfortranarray(np.linalg.cholesky(transform.T @ matrix @ transform)),
        data_vector=data_vector,
        diagonal=np.diagonal(matrix),
        residual_from=lambda solution: data_vector - matrix @ solution,
        held=held,
        to_variables=lambda vector: transform.T @ vector,
        from_variables=lambda variables: transform @ variables,
    )

    held = [] if held is None else held
    keep = np.setdiff1d(np.arange(400), held)

    expected = np.zeros(400)
    expected[keep] = fnnls_cholesky(matrix[np.ix_(keep, keep)], data_vector[keep])

    assert np.array_equal(result.fixed, expected == 0.0)
    assert result.solution == pytest.approx(expected, rel=1.0e-8)
    _assert_optimal(matrix, data_vector, result.solution, held=held)


def test__reconstruction_positive_only_from__same_solution_whichever_solver_runs(
    monkeypatch,
):
    matrix, data_vector = _system(seed=4)

    def solve(**kwargs):
        return inversion_util.reconstruction_positive_only_from(
            data_vector=data_vector, curvature_reg_matrix=matrix, **kwargs
        )

    dual = solve()

    calls = []
    monkeypatch.setattr(
        nnls_dual,
        "positive_only_from_matrix",
        lambda **kwargs: calls.append(kwargs),
    )
    active_set = solve()

    assert len(calls) == 1
    assert dual == pytest.approx(active_set, rel=1.0e-8)


def test__reconstruction_positive_only_from__previous_solution_with_many_zeros_skips_the_dual(
    monkeypatch,
):
    calls = []
    original = nnls_dual.positive_only_from_matrix

    def counted(**kwargs):
        calls.append(1)
        return original(**kwargs)

    monkeypatch.setattr(nnls_dual, "positive_only_from_matrix", counted)

    def solve(level):
        matrix, data_vector = _system(seed=4, level=level)

        return inversion_util.reconstruction_positive_only_from(
            data_vector=data_vector,
            curvature_reg_matrix=matrix,
            settings=Settings(nnls_warm_start_memo=True),
            fingerprint=("test",),
        )

    nnls_memo.memo_clear()

    # Few zeros, so the dual runs whether or not there is a previous solution.
    solve(level=1.0)
    solve(level=1.0)
    assert len(calls) == 2

    # Most are zero: it is tried and declines, until the memo holds a solution like this one.
    first = solve(level=0.0)
    assert np.mean(first == 0.0) > nnls_dual.DUAL_ZEROS_MAX
    solve(level=0.0)
    calls.clear()
    assert solve(level=0.0) == pytest.approx(first, rel=1.0e-8)
    assert len(calls) == 0

    # Few again: the next solve does not try it either, and those after it do.
    solve(level=1.0)
    assert len(calls) == 0
    solve(level=1.0)
    assert len(calls) == 1

    nnls_memo.memo_clear()


@pytest.mark.parametrize("decades", [6, 9, 11, 13])
def test__positive_only_from_matrix__a_parameter_in_much_smaller_units(decades):
    """
    The solution is accurate in the units of every parameter, or none is returned.
    """
    matrix, data_vector = _system()
    expected = fnnls_cholesky(matrix, data_vector)
    small, large = np.flatnonzero(expected > 0.5)[[3, 40]]

    units = np.ones(400)
    units[small] = 10.0**-decades
    units[large] = 1.0e5

    result = nnls_dual.positive_only_from_matrix(
        matrix * units[:, None] * units[None, :], data_vector * units
    )

    if decades <= 6:
        assert result is not None

    if result is not None:
        assert result.solution * units == pytest.approx(expected, abs=1.0e-7)


def test__positive_only_from_matrix__log_det_without_light_profiles():
    """
    Gaussians of similar widths make the matrix nearly singular. The determinant of the other parameters is as accurate
    as if there were none, because they are last in the factor.
    """
    pixels, functions = 400, 30
    rng = np.random.default_rng(0)

    mapping = rng.uniform(size=(1200, pixels)) * (
        rng.uniform(size=(1200, pixels)) < 0.02
    )
    radii = np.hypot(*rng.uniform(-1.0, 1.0, size=(2, 1200)))
    gaussians = np.exp(
        -0.5 * (radii[:, None] / np.logspace(-2.0, 0.3, functions)) ** 2.0
    )
    operated = np.hstack([gaussians, mapping])
    difference = np.eye(pixels) - np.eye(pixels, k=1)

    matrix = operated.T @ operated
    matrix[functions:, functions:] += 0.1 * difference.T @ difference
    matrix[range(functions), range(functions)] += 1.0e-9 * np.max(np.diag(matrix))

    data = mapping @ (1.0 + rng.normal(size=pixels)) + 3.0 * np.exp(-3.0 * radii)
    data_vector = operated.T @ (data + 0.3 * rng.normal(size=1200))

    factor = {}
    result = nnls_dual.positive_only_from_matrix(
        matrix, data_vector, factor=factor, last=range(functions)
    )

    assert result.solution == pytest.approx(
        fnnls_cholesky(matrix, data_vector), abs=1.0e-6
    )

    log_det = inversion_util.log_det_subset_from_passive_cholesky_from(
        matrix=matrix,
        U_buffer=factor["U_buffer"],
        k_active=factor["k_active"],
        passive_set=factor["passive_set"],
        ids=np.arange(functions, functions + pixels),
    )

    assert log_det == pytest.approx(
        np.linalg.slogdet(matrix[functions:, functions:])[1], abs=1.0e-10
    )


def test__reconstruction_positive_only_from__mostly_zeros_are_remembered(monkeypatch):
    """
    After a solution most of whose values are zero this solver is not tried again, even if the seed is dropped.
    """
    monkeypatch.setenv("AUTOARRAY_NNLS_WARM_START", "1")
    nnls_memo.memo_clear()

    calls = []
    solver = nnls_dual.positive_only_from_matrix
    monkeypatch.setattr(
        nnls_dual,
        "positive_only_from_matrix",
        lambda **kwargs: calls.append(1) or solver(**kwargs),
    )

    settings = Settings(nnls_warm_start_memo=True)
    key = nnls_memo.memo_key(n=400, fingerprint="zeros")

    for seed in range(3):
        matrix, data_vector = _system(seed=seed, level=-0.3)
        solution = inversion_util.reconstruction_positive_only_from(
            data_vector=data_vector,
            curvature_reg_matrix=matrix,
            settings=settings,
            fingerprint="zeros",
        )
        assert np.mean(solution == 0.0) > nnls_dual.DUAL_ZEROS_MAX
        nnls_memo.memo_drop(key=key)

    assert len(calls) == 1
    nnls_memo.memo_clear()


@pytest.mark.parametrize("error, accepted", [(1.0e-5, True), (1.0e-2, False)])
def test__factor_of_another_matrix__is_refined_once_or_rejected(error, accepted):
    """
    The factor of a matrix which differs by `error` gives a solution of this error, and a refined one of its square.
    """
    matrix, data_vector = _system()

    result = nnls_dual.positive_only_from_factor(
        lower=np.linalg.cholesky(matrix * (1.0 + error)),
        data_vector=data_vector,
        diagonal=np.diagonal(matrix),
        residual_from=lambda solution: data_vector - matrix @ solution,
    )

    assert (result is not None) == accepted

    if accepted:
        assert result.solution == pytest.approx(
            fnnls_cholesky(matrix, data_vector), rel=1.0e-8, abs=1.0e-9
        )


def test__data_vector_of_zeros__has_the_solution_zero():
    matrix, data_vector = _system()

    result = nnls_dual.positive_only_from_matrix(matrix, 0.0 * data_vector)

    assert np.all(result.solution == 0.0)
