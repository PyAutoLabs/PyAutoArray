"""
The constant mode of `F + H` at large regularization coefficients (PyAutoArray#766, PyAutoArray#769).

As the coefficient of a smoothness scheme grows the source becomes constant, and every evidence term has an analytic
limit which contains only `F`, `D` and the analytic row sums `r` of `H`. With `f = 1^T F 1 + sum(r)`:

    s -> (1^T D / f) 1,    s^T H s -> (1^T D / f)^2 sum(r),
    log det(F + H) - log det(H) -> log(f / n)          (a null mode, whose `log det H` is the pseudo-determinant)
    log det(F + H) - log det(H) -> log(f / sum(r))     (a zeroth-order term)

Before the constant mode was separated these terms were dominated by the rounding error of `H`, or their Cholesky
factorization failed.
"""

from fractions import Fraction

import numpy as np
import pytest

import autoarray as aa

from autoarray import fixtures
from autoarray.inversion.inversion import constant_mode
from autoarray.inversion.inversion.dataset_interface import DatasetInterface

PIXELS = 25


def _regularization_from(name, coefficient):
    if name in ("Constant", "ConstantSplit"):
        return getattr(aa.reg, name)(coefficient)

    if name == "ConstantZeroth":
        return aa.reg.ConstantZeroth(coefficient, 0.7)

    if "Zeroth" in name:
        return getattr(aa.reg, name)(0.7, 0.3, coefficient, 0.5 * coefficient, 0.4)

    return getattr(aa.reg, name)(coefficient, 0.5 * coefficient, 0.4)


# The `*Power` schemes grow as the coefficient squared rather than to the fourth power.
SCHEMES = {
    "Constant": 1.0e10,
    "ConstantSplit": 1.0e10,
    "ConstantZeroth": 1.0e10,
    "Adapt": 1.0e5,
    "AdaptPower": 1.0e10,
    "AdaptSplit": 1.0e5,
    "AdaptSplitPower": 1.0e10,
    "AdaptSplitZeroth": 1.0e5,
    "AdaptSplitZerothPower": 1.0e10,
}


def _dataset(offset=1.0):
    dataset = fixtures.make_masked_imaging_7x7()

    return DatasetInterface(
        data=aa.Array2D(
            values=offset + np.random.default_rng(1).normal(0.0, 0.3, size=9),
            mask=dataset.mask,
        ),
        noise_map=dataset.noise_map,
        grids=dataset.grids,
        psf=dataset.psf,
    )


def _mapper(regularization, zeroed_pixels=0, xp=np):
    axis = np.linspace(-1.6, 1.6, 5)
    lattice = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    lattice += np.random.default_rng(2).normal(0.0, 0.05, lattice.shape)

    interpolator = aa.mesh.Delaunay(
        pixels=PIXELS, zeroed_pixels=zeroed_pixels
    ).interpolator_from(
        source_plane_data_grid=fixtures.make_grid_2d_sub_2_7x7(),
        source_plane_mesh_grid=aa.Grid2DIrregular(values=xp.asarray(lattice)),
        adapt_data=aa.Array2D(
            values=np.linspace(0.1, 1.0, 9),
            mask=fixtures.make_masked_imaging_7x7().mask,
        ),
        xp=xp,
    )

    return aa.Mapper(interpolator=interpolator, regularization=regularization, xp=xp)


def _inversion(
    regularization, positive=False, xp=np, offset=1.0, zeroed_pixels=0, func_list=None
):
    return aa.Inversion(
        dataset=_dataset(offset=offset),
        linear_obj_list=(func_list or [])
        + [_mapper(regularization, zeroed_pixels=zeroed_pixels, xp=xp)],
        settings=aa.Settings(
            use_positive_only_solver=positive, use_edge_zeroed_pixels=zeroed_pixels > 0
        ),
        xp=xp,
    )


def _terms(inversion):
    return np.array(
        [
            float(inversion.regularization_term),
            float(inversion.log_det_curvature_reg_matrix_term)
            - float(inversion.log_det_regularization_matrix_term),
        ]
    )


def _func_list():
    grid = fixtures.make_grid_2d_sub_2_7x7()

    return aa.m.MockLinearObjFuncList(
        parameters=2,
        grid=grid,
        mapping_matrix=np.random.default_rng(3).uniform(0.1, 1.0, size=(9, 2)),
        regularization=None,
    )


# ===================================================================
# The change of variables
# ===================================================================


def _exact_log_det_and_solution(matrix, vector):
    """`log det` and solution of a rational system, in exact arithmetic."""
    n = len(vector)
    a = [list(matrix[i]) + [vector[i]] for i in range(n)]
    log_det = 0.0

    for k in range(n):
        log_det += float(np.log(float(a[k][k])))
        for i in range(k + 1, n):
            factor = a[i][k] / a[k][k]
            a[i] = [x - factor * y for x, y in zip(a[i], a[k])]

    solution = [Fraction(0)] * n
    for i in reversed(range(n)):
        rest = sum((a[i][j] * solution[j] for j in range(i + 1, n)), Fraction(0))
        solution[i] = (a[i][n] - rest) / a[i][i]

    return log_det, solution


@pytest.mark.parametrize("scale", [1.0, 1.0e10, 1.0e20])
@pytest.mark.parametrize("fixed_list", [(), (2, 3, 7)])
def test__solution_with_fixed_from__matches_exact_arithmetic(scale, fixed_list):
    """
    Two blocks and one parameter outside them, against a solution in rational arithmetic. `F + H` in float64 has lost
    `F` completely at the largest scale.
    """
    rng = np.random.default_rng(4)
    n, blocks = 9, ((1, 4), (5, 4))

    mapping = rng.integers(0, 5, size=(12, n)).astype(float)
    curvature_matrix = mapping.T @ mapping
    data_vector = rng.integers(-9, 9, size=n).astype(float)

    row_sums = np.zeros(n)
    regularization_matrix = np.zeros((n, n))
    exact_h = [[Fraction(0)] * n for _ in range(n)]

    for offset, params in blocks:
        row_sums[offset : offset + params] = 0.5
        for i in range(offset, offset + params):
            exact_h[i][i] += Fraction(1, 2)
            for j in range(i + 1, offset + params):
                weight = Fraction(int(rng.integers(1, 5))) * Fraction(scale) / 3
                exact_h[i][i] += weight
                exact_h[j][j] += weight
                exact_h[i][j] -= weight
                exact_h[j][i] -= weight

    regularization_matrix[:] = [[float(x) for x in row] for row in exact_h]

    free = [i for i in range(n) if i not in fixed_list]
    fixed = ~np.isin(np.arange(n), free)

    exact_matrix = [
        [Fraction(curvature_matrix[i, j]) + exact_h[i][j] for j in free] for i in free
    ]
    log_det, exact = _exact_log_det_and_solution(
        exact_matrix, [Fraction(data_vector[i]) for i in free]
    )

    solution, gradient, _ = constant_mode.solution_with_fixed_from(
        curvature_matrix=curvature_matrix,
        regularization_matrix=regularization_matrix,
        data_vector=data_vector,
        row_sums=row_sums,
        blocks=blocks,
        fixed=fixed,
    )

    assert solution[free] == pytest.approx([float(x) for x in exact], rel=1.0e-9)
    assert (solution[fixed] == 0.0).all()

    exact_gradient = [
        Fraction(data_vector[i])
        - sum(
            (Fraction(curvature_matrix[i, j]) + exact_h[i][j]) * x
            for j, x in zip(free, exact)
        )
        for i in fixed_list
    ]
    assert gradient[list(fixed_list)] == pytest.approx(
        [float(x) for x in exact_gradient], rel=1.0e-9
    )

    if not fixed_list:
        matrix = constant_mode.curvature_matrix_from(
            curvature_matrix, blocks
        ) + constant_mode.regularization_matrix_from(
            regularization_matrix, row_sums, blocks
        )
        assert 2.0 * np.sum(
            np.log(np.diag(np.linalg.cholesky(matrix)))
        ) == pytest.approx(log_det, abs=1.0e-9)


# ===================================================================
# Inversions
# ===================================================================


@pytest.mark.parametrize("name", SCHEMES)
def test__regularization_row_sums_from__are_those_of_the_matrix(name):
    regularization = _regularization_from(name, 1.0)
    mapper = _mapper(regularization)

    row_sums = regularization.regularization_row_sums_from(linear_obj=mapper)

    assert regularization.has_exact_row_sums
    assert row_sums == pytest.approx(
        regularization.regularization_matrix_from(linear_obj=mapper).sum(axis=1),
        abs=1.0e-12,
    )


def test__regularization_row_sums_from__every_scheme_is_covered_or_a_kernel():
    """A scheme which declares row sums without being tested above would be trusted unchecked."""
    kernel = aa.reg.MaternKernel(coefficient=1.0, scale=1.0, nu=1.5)

    assert not kernel.has_exact_row_sums
    assert kernel.regularization_row_sums_from(linear_obj=None) is None


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("name", SCHEMES)
def test__large_coefficient__terms_are_their_analytic_limit(name, positive, backend):
    if backend == "jax" and name in ("Constant", "ConstantZeroth", "ConstantSplit"):
        pytest.skip("The JAX path is the same for every scheme; three are enough.")

    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")

    regularization = _regularization_from(name, SCHEMES[name])
    inversion = _inversion(regularization, positive=positive, xp=xp)

    row_sum = float(np.sum(np.asarray(inversion.regularization_row_sums)))
    constraint = float(np.sum(np.asarray(inversion.curvature_matrix))) + row_sum
    level = float(np.sum(np.asarray(inversion.data_vector))) / constraint
    norm = PIXELS if regularization.has_constant_null_mode else row_sum

    assert inversion.constant_mode_separated
    assert np.asarray(inversion.reconstruction) == pytest.approx(level, rel=1.0e-6)
    assert _terms(inversion) == pytest.approx(
        [level**2.0 * row_sum, np.log(constraint / norm)], rel=1.0e-5, abs=1.0e-6
    )


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("name", ["Constant", "AdaptSplit", "AdaptSplitZerothPower"])
def test__ordinary_coefficient__terms_are_those_of_the_matrices(name, positive):
    """The separation changes how the terms are computed, not what they are. On NumPy it is not used at all here."""
    inversion = _inversion(_regularization_from(name, 1.0), positive=positive)
    inversion_jax = _inversion(
        _regularization_from(name, 1.0),
        positive=positive,
        xp=pytest.importorskip("jax.numpy"),
    )

    s, h = inversion.reconstruction, inversion.regularization_matrix

    assert not inversion.constant_mode_separated
    assert inversion.regularization_term == pytest.approx(s @ h @ s, rel=1.0e-10)
    assert inversion.log_det_curvature_reg_matrix_term == pytest.approx(
        np.linalg.slogdet(inversion.curvature_reg_matrix)[1], abs=1.0e-9
    )
    assert _terms(inversion_jax) == pytest.approx(_terms(inversion), rel=1.0e-6)


def test__threshold__terms_are_continuous_across_it(monkeypatch):
    """The two NumPy routes agree at the coefficient where one takes over from the other."""
    from autoarray.inversion.inversion import abstract

    inversion = _inversion(aa.reg.AdaptSplit(300.0, 150.0, 0.4))
    fraction = inversion._constant_mode_rounding_fraction

    terms_list = []

    for factor in (0.5, 2.0):
        monkeypatch.setattr(
            abstract, "CONSTANT_MODE_ROUNDING_FRACTION_MAX", factor * fraction
        )
        inversion = _inversion(aa.reg.AdaptSplit(300.0, 150.0, 0.4))
        terms_list.append(_terms(inversion))

        assert inversion.constant_mode_separated is (factor < 1.0)

    assert terms_list[0] == pytest.approx(terms_list[1], rel=1.0e-6)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("zeroed_pixels", [0, 4])
@pytest.mark.parametrize("with_func_list", [False, True])
def test__positive_only__large_coefficient__satisfies_the_optimality_conditions(
    with_func_list, zeroed_pixels, backend
):
    """
    With light profiles some parameters are zero in the positive-only solution, so it is not the unconstrained one. It
    must still be optimal for the exact `F + H`: no negative values, and no zero which would rather be positive.
    """
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")

    inversion = _inversion(
        aa.reg.AdaptSplit(1.0e5, 0.5e5, 0.4),
        positive=True,
        xp=xp,
        zeroed_pixels=zeroed_pixels,
        func_list=[_func_list()] if with_func_list else None,
    )

    solution = np.asarray(inversion.reconstruction)
    kept = np.ones(solution.shape[0], dtype=bool)

    if zeroed_pixels:
        kept[-zeroed_pixels:] = False
        assert (solution[~kept] == 0.0).all()

    _, gradient, tolerance = constant_mode.solution_with_fixed_from(
        curvature_matrix=np.asarray(inversion.curvature_matrix),
        regularization_matrix=np.asarray(inversion.regularization_matrix),
        data_vector=np.asarray(inversion.data_vector),
        row_sums=np.asarray(inversion.regularization_row_sums),
        blocks=inversion.constant_mode_blocks,
        fixed=solution == 0.0,
    )

    assert (solution >= 0.0).all()
    assert (solution > 0.0).any()
    assert (gradient[kept] <= 1.0e2 * tolerance[kept]).all()
    assert np.isfinite(_terms(inversion)).all()


def test__positive_only_refined_from__corrects_a_wrong_starting_set():
    """Every parameter starts fixed at zero, which is what the solver returned for a source at a large coefficient."""
    inversion = _inversion(
        aa.reg.AdaptSplit(1.0e5, 0.5e5, 0.4), positive=True, func_list=[_func_list()]
    )
    solution = constant_mode.positive_only_refined_from(
        curvature_matrix=inversion.curvature_matrix,
        regularization_matrix=inversion.regularization_matrix,
        data_vector=inversion.data_vector,
        row_sums=inversion.regularization_row_sums,
        blocks=inversion.constant_mode_blocks,
        fixed=np.ones(PIXELS + 2, dtype=bool),
    )

    assert solution == pytest.approx(inversion.reconstruction, rel=1.0e-9, abs=1.0e-12)


def test__reconstruction_covariance_matrix__large_coefficient():
    """All pixels move together, so every entry is the variance of the level, `1 / 1^T F 1`."""
    inversion = _inversion(aa.reg.AdaptSplit(1.0e5, 0.5e5, 0.4))

    assert inversion.reconstruction_covariance_matrix == pytest.approx(
        1.0 / np.sum(inversion.curvature_matrix), rel=1.0e-6
    )


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("with_func_list", [False, True])
def test__jax__gradient_and_vmap__finite_and_match_numpy(with_func_list, positive):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    def figure_of_merit(coefficient, xp=jnp):
        inversion = _inversion(
            aa.reg.AdaptSplit(coefficient, 0.5 * coefficient, 0.4),
            positive=positive,
            xp=xp,
            func_list=[_func_list()] if with_func_list else None,
        )
        return (
            inversion.regularization_term
            + inversion.log_det_curvature_reg_matrix_term
            - inversion.log_det_regularization_matrix_term
        )

    coefficients = np.array([3.0, 3.0e2, 1.0e5])

    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(figure_of_merit)))(
        jnp.asarray(coefficients)
    )

    expected = [figure_of_merit(x, xp=np) for x in coefficients]
    step = 1.0e-4 * coefficients
    finite_difference = [
        (figure_of_merit(x + h, xp=np) - figure_of_merit(x - h, xp=np)) / (2.0 * h)
        for x, h in zip(coefficients, step)
    ]

    assert np.asarray(values) == pytest.approx(expected, rel=1.0e-6)
    assert np.asarray(gradients) * coefficients == pytest.approx(
        finite_difference * coefficients, rel=1.0e-4, abs=1.0e-6
    )
