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

from decimal import Decimal, localcontext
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


def _separated_matrix(curvature_matrix, regularization_matrix, row_sums, blocks):
    levels = constant_mode.levels_from(
        curvature_matrix, regularization_matrix, row_sums, blocks
    )

    return constant_mode.separated_matrix_from(
        curvature_matrix, regularization_matrix, row_sums, blocks, levels
    )


def test__strongly_and_weakly_regularized_regions__match_exact_arithmetic():
    """
    One region is smoothed 1e14 times more strongly than the other, which holds the first pixel. A level carried by a
    pixel of the weak region is lost in the rounding error of the strong one.
    """
    rng = np.random.default_rng(5)
    n, blocks = 10, ((0, 10),)

    mapping = rng.integers(0, 5, size=(12, n)).astype(float)
    curvature_matrix = mapping.T @ mapping
    data_vector = rng.integers(-9, 9, size=n).astype(float)
    row_sums = np.full(n, 0.5)

    exact_h = [[Fraction(int(i == j), 2) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            strength = Fraction(10) ** 14 if i >= 5 else Fraction(1)
            weight = Fraction(int(rng.integers(1, 5))) * strength / 3
            exact_h[i][i] += weight
            exact_h[j][j] += weight
            exact_h[i][j] -= weight
            exact_h[j][i] -= weight

    regularization_matrix = np.array([[float(x) for x in row] for row in exact_h])

    log_det, exact = _exact_log_det_and_solution(
        [
            [Fraction(curvature_matrix[i, j]) + exact_h[i][j] for j in range(n)]
            for i in range(n)
        ],
        [Fraction(x) for x in data_vector],
    )
    matrix = _separated_matrix(
        curvature_matrix, regularization_matrix, row_sums, blocks
    )
    solution, _, _ = constant_mode.solution_with_fixed_from(
        curvature_matrix=curvature_matrix,
        regularization_matrix=regularization_matrix,
        data_vector=data_vector,
        row_sums=row_sums,
        blocks=blocks,
        fixed=np.zeros(n, dtype=bool),
    )

    assert constant_mode.level_indexes_from(regularization_matrix, blocks)[0] >= 5
    assert np.linalg.slogdet(matrix)[1] == pytest.approx(log_det, abs=1.0e-9)
    assert solution == pytest.approx([float(x) for x in exact], rel=1.0e-9)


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
        matrix = _separated_matrix(
            curvature_matrix, regularization_matrix, row_sums, blocks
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

    inversion = _inversion(aa.reg.AdaptSplit(150.0, 75.0, 0.4))
    fraction = constant_mode.rounding_fractions_from(
        regularization_matrix=inversion.regularization_matrix,
        constraints=np.array([np.sum(inversion.curvature_matrix)]),
        blocks=inversion.constant_mode_blocks,
    )[0]

    terms_list = []

    for factor in (0.5, 2.0):
        monkeypatch.setattr(
            abstract, "CONSTANT_MODE_ROUNDING_FRACTION_MAX", factor * fraction
        )
        inversion = _inversion(aa.reg.AdaptSplit(150.0, 75.0, 0.4))
        terms_list.append(_terms(inversion))

        assert inversion.constant_mode_separated is (factor < 1.0)

    # Absolute, because `s^T H s` is ~1e-7 here and the unseparated route has rounding error at the threshold.
    assert terms_list[0] == pytest.approx(terms_list[1], rel=1.0e-6, abs=1.0e-9)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("strength", [1.0e-9, 1.0e-6, 1.0e-3, 1.0e2])
def test__weak_regularization__pixels_without_data__match_exact_arithmetic(
    strength, backend
):
    """
    The most regularized pixel has no data, and `H` is negligible next to `F`. If that pixel carries the level, the
    constraint on it is lost to the rounding error of `1^T F 1`, and the factorization is wrong or fails.
    """
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")

    rng = np.random.default_rng(4)
    n, n_data = 9, 6

    mapping = np.zeros((20, n))
    mapping[:, :n_data] = rng.uniform(0.1, 1.0, (20, n_data)) * 1.0e4
    curvature_matrix = mapping.T @ mapping
    data_vector = mapping.T @ rng.uniform(0.0, 1.0e4, 20)

    exact_h = [[Fraction(1.0e-8) * int(i == j) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i):
            # The links between the pixels without data are the strongest.
            weight = Fraction(strength) * int(rng.integers(1, 5)) * (3 if j > 5 else 1)
            exact_h[i][j] -= weight
            exact_h[j][i] -= weight
            exact_h[i][i] += weight
            exact_h[j][j] += weight

    log_det, exact = _exact_log_det_and_solution(
        [
            [Fraction(curvature_matrix[i, j]) + exact_h[i][j] for j in range(n)]
            for i in range(n)
        ],
        [Fraction(x) for x in data_vector],
    )

    blocks = ((0, n),)
    regularization_matrix = np.array([[float(x) for x in row] for row in exact_h])
    arrays = [
        xp.asarray(curvature_matrix),
        xp.asarray(regularization_matrix),
        xp.full(n, 1.0e-8),
    ]
    levels = constant_mode.levels_from(*arrays, blocks, xp=xp)
    matrix = constant_mode.separated_matrix_from(*arrays, blocks, levels, xp=xp)

    assert np.argmax(np.diag(regularization_matrix)) >= n_data
    assert 2.0 * np.sum(
        np.log(np.diag(np.linalg.cholesky(np.asarray(matrix))))
    ) == pytest.approx(log_det, abs=1.0e-6)

    solution, _, _ = constant_mode.solution_with_fixed_from(
        curvature_matrix=arrays[0],
        regularization_matrix=arrays[1],
        data_vector=xp.asarray(data_vector),
        row_sums=arrays[2],
        blocks=blocks,
        fixed=xp.zeros(n, dtype=bool),
        xp=xp,
    )

    assert np.asarray(solution) == pytest.approx(
        np.array([float(x) for x in exact]), rel=1.0e-6
    )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("zeroed_pixels", [0, 4])
@pytest.mark.parametrize("with_func_list", [False, True])
def test__positive_only__large_coefficient__satisfies_the_optimality_conditions(
    with_func_list, zeroed_pixels, backend
):
    """
    With light profiles some parameters are zero in the positive-only solution, so it is not the unconstrained one. It
    must still be optimal for the exact `F + H`: its objective is that of a solution with no negative values and no zero
    which would rather be positive. (With edge pixels zeroed the source itself is of order 1e-20, for which the solver
    may return exact zeros.)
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

    # The optimum, found from scratch on the kept parameters and checked against the optimality conditions.
    curvature_matrix, regularization_matrix, row_sums, blocks, levels = (
        inversion._constant_mode_kept_from(ids_to_keep=np.flatnonzero(kept))
    )
    data_vector = np.asarray(inversion.data_vector)[kept]
    matrices = {
        "curvature_matrix": np.asarray(curvature_matrix),
        "regularization_matrix": np.asarray(regularization_matrix),
        "data_vector": data_vector,
        "row_sums": np.asarray(row_sums),
        "blocks": blocks,
    }
    optimum = constant_mode.positive_only_refined_from(
        **matrices, fixed=np.zeros(data_vector.shape[0], dtype=bool)
    )
    _, gradient, tolerance = constant_mode.solution_with_fixed_from(
        **matrices, fixed=optimum == 0.0
    )

    def objective_from(values):
        return (
            values @ matrices["curvature_matrix"] @ values
            - 2.0 * data_vector @ values
            + constant_mode.regularization_term_from(
                values,
                matrices["regularization_matrix"],
                matrices["row_sums"],
                blocks,
                levels.indexes,
            )
        )

    assert (solution >= 0.0).all()
    assert (solution > 0.0).any()
    assert (gradient <= 1.0e2 * tolerance).all()
    assert objective_from(solution[kept]) == pytest.approx(
        objective_from(optimum), abs=1.0e-9
    )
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


@pytest.mark.parametrize("coefficient, other", [(1.0e2, 1.0), (1.0e6, 1.0e-2)])
@pytest.mark.parametrize("offset", [0.0, 1.0])
def test__two_mappers__numpy_and_jax_agree(offset, coefficient, other):
    """
    One source may rise while the other falls, which the data hardly constrain, so the rounding error of `H` matters at
    ordinary coefficients. A weakly regularized second source must not make the positive-only solver fail.
    """
    jnp = pytest.importorskip("jax.numpy")

    terms_list = []

    for xp in (np, jnp):
        inversion = aa.Inversion(
            dataset=_dataset(offset=offset),
            linear_obj_list=[
                _mapper(aa.reg.AdaptSplit(coefficient, 0.5 * coefficient, 0.4), xp=xp),
                _mapper(aa.reg.Constant(other), xp=xp),
            ],
            settings=aa.Settings(use_positive_only_solver=True),
            xp=xp,
        )
        solution = np.asarray(inversion.reconstruction)

        assert (solution >= 0.0).all()
        terms_list.append(_terms(inversion))

    assert terms_list[0] == pytest.approx(terms_list[1], rel=1.0e-6, abs=1.0e-6)


@pytest.mark.parametrize("offset", [0.0, 0.3])
def test__two_mappers__positive_only_solution_is_refined_with_one_solve(
    offset, monkeypatch
):
    """
    The refinement starts from the right zeros, so the first solve confirms them. A start from an `H` which is made too
    small, or a last solve which repeats the one before it, needs more.
    """
    solves = []
    solution_with_fixed_from = constant_mode.solution_with_fixed_from

    def counted(*args, **kwargs):
        solves.append(1)
        return solution_with_fixed_from(*args, **kwargs)

    monkeypatch.setattr(constant_mode, "solution_with_fixed_from", counted)

    inversion = aa.Inversion(
        dataset=_dataset(offset=offset),
        linear_obj_list=[
            _mapper(aa.reg.AdaptSplit(coefficient, 0.5 * coefficient, 0.4))
            for coefficient in (1.0, 0.5)
        ],
        settings=aa.Settings(
            use_positive_only_solver=True, use_edge_zeroed_pixels=False
        ),
    )

    assert (inversion.reconstruction == 0.0).any()
    assert len(solves) == 1


@pytest.mark.parametrize(
    "fixed_ids",
    [[], [0, 3, 8, 21], list(range(2, 27)), list(range(2, 52)), list(range(52))],
)
def test__solution_with_fixed_from__fixed_parameters_removed(fixed_ids):
    """
    The NumPy path removes the fixed parameters from the matrix, the JAX path keeps their rows. The cases include a block,
    all blocks and every parameter fixed.
    """
    jnp = pytest.importorskip("jax.numpy")

    inversion = aa.Inversion(
        dataset=_dataset(),
        linear_obj_list=[
            _func_list(),
            _mapper(aa.reg.Constant(2.0)),
            _mapper(aa.reg.ConstantZeroth(3.0, 0.7)),
        ],
        settings=aa.Settings(use_positive_only_solver=False),
    )
    fixed = np.zeros(52, dtype=bool)
    fixed[fixed_ids] = True

    arrays = (
        inversion.curvature_matrix_levels_held,
        inversion.regularization_matrix,
        inversion.data_vector,
        inversion.regularization_row_sums,
    )

    result, expected = (
        constant_mode.solution_with_fixed_from(
            *(xp.asarray(array) for array in arrays),
            blocks=inversion.constant_mode_blocks,
            fixed=xp.asarray(fixed),
            xp=xp,
        )
        for xp in (np, jnp)
    )

    assert (result[0][fixed] == 0.0).all()
    assert result[0] == pytest.approx(np.asarray(expected[0]), rel=1.0e-8, abs=1.0e-9)
    assert result[1] == pytest.approx(np.asarray(expected[1]), abs=1.0e-8)
    assert result[2] == pytest.approx(np.asarray(expected[2]), rel=1.0e-8)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("coefficient", [1.0, 1.0e4])
@pytest.mark.parametrize("pinned", [False, True])
def test__two_blocks_with_the_same_uniform_image__match_exact_arithmetic(
    pinned, coefficient, backend
):
    """
    The data constrain the sum of the two levels to ~1e10 and their difference not at all: only the jitter does, by
    ~1e-7. If each level were a variable of its own that constraint would be lost in the rounding error of the data's.

    With a parameter of the strongly regularized block fixed at zero, the level of that block is held by links of ~1e16.
    """
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")

    rng = np.random.default_rng(6)
    n, blocks = 10, ((0, 5), (5, 5))

    # Multiples of 1 / 64 whose rows sum to one, so that `F` is exact in float64.
    mapping = np.hstack(
        [rng.multinomial(64, np.full(5, 0.2), size=20) / 64.0 for _ in range(2)]
    )
    curvature_matrix = 2.0**30 * mapping.T @ mapping
    data_vector = 2.0**15 * mapping.T @ rng.integers(-9, 9, size=20).astype(float)
    row_sums = np.full(n, 1.0e-8)

    exact_h = [[Fraction(1.0e-8) * int(i == j) for j in range(n)] for i in range(n)]
    for (offset, params), strength in zip(blocks, (coefficient**4.0, 1.0)):
        for i in range(offset, offset + params - 1):
            weight = Fraction(strength) * int(rng.integers(1, 5))
            exact_h[i][i] += weight
            exact_h[i + 1][i + 1] += weight
            exact_h[i][i + 1] -= weight
            exact_h[i + 1][i] -= weight

    regularization_matrix = np.array([[float(x) for x in row] for row in exact_h])

    fixed = np.arange(n) == (1 if pinned else -1)
    free = np.flatnonzero(~fixed)

    log_det, exact = _exact_log_det_and_solution(
        [
            [Fraction(curvature_matrix[i, j]) + exact_h[i][j] for j in free]
            for i in free
        ],
        [Fraction(data_vector[i]) for i in free],
    )
    arrays = [
        xp.asarray(x) for x in (curvature_matrix, regularization_matrix, row_sums)
    ]
    solution, _, _ = constant_mode.solution_with_fixed_from(
        curvature_matrix=arrays[0],
        regularization_matrix=arrays[1],
        data_vector=xp.asarray(data_vector),
        row_sums=arrays[2],
        blocks=blocks,
        fixed=xp.asarray(fixed),
        xp=xp,
    )
    exact = np.array([float(x) for x in exact])

    # The difference of the levels is nearly free, so the solution is compared through the image and `H`.
    assert mapping[:, free] @ np.asarray(solution)[free] == pytest.approx(
        mapping[:, free] @ exact, abs=1.0e-9
    )

    if not pinned:
        levels = constant_mode.levels_from(
            arrays[0], arrays[1], arrays[2], blocks, xp=xp
        )
        matrix = constant_mode.separated_matrix_from(*arrays, blocks, levels, xp=xp)
        factor = np.linalg.cholesky(np.asarray(matrix))

        assert 2.0 * np.sum(np.log(np.diag(factor))) == pytest.approx(
            log_det, abs=1.0e-2
        )


# ===================================================================
# The levels of several sources, of which the data constrain only the sum
# ===================================================================


def _sources_inversion(regularization_list, positive=False, xp=np, scale=1.0, **kwargs):
    dataset = _dataset()

    return aa.Inversion(
        dataset=DatasetInterface(
            data=scale * dataset.data,
            noise_map=scale * dataset.noise_map,
            grids=dataset.grids,
            psf=dataset.psf,
        ),
        linear_obj_list=[_mapper(reg, xp=xp) for reg in regularization_list],
        settings=aa.Settings(use_positive_only_solver=positive, **kwargs),
        xp=xp,
    )


def _high_precision_terms(inversion):
    """
    The terms of `_terms` and the reconstruction in 60-digit arithmetic, for mappers whose regularization has a null mode.

    `F` is formed from the mapping matrix without rounding error, the diagonal of `H` is minus the sum of the rest of its
    row, and `log det H` is the pseudo-determinant. The differences between the mean values of the sources, weighted by the
    data, are held as documented.
    """
    decimals = np.vectorize(lambda value: Decimal(float(value)), otypes=[object])

    def log_det_and_solution(matrix, vector):
        a = np.concatenate([matrix, vector[:, None]], axis=1)
        n, log_det = len(vector), Decimal(0)

        for k in range(n):
            assert a[k, k] > 0
            log_det += a[k, k].ln()
            a[k + 1 :, k:] -= np.outer(a[k + 1 :, k] / a[k, k], a[k, k:])

        solution = decimals(np.zeros(n))
        for k in reversed(range(n)):
            rest = a[k, k + 1 : n].dot(solution[k + 1 :]) if k + 1 < n else Decimal(0)
            solution[k] = (a[k, n] - rest) / a[k, k]

        return log_det, solution

    with localcontext() as context:
        context.prec = 60

        mapping = decimals(np.asarray(inversion.operated_mapping_matrix))
        weights = 1 / decimals(inversion.noise_map.array) ** 2
        curvature = mapping.T.dot(mapping * weights[:, None])
        vector = mapping.T.dot(decimals(inversion.data.array) * weights)

        regularization = decimals(np.asarray(inversion.regularization_matrix))
        np.fill_diagonal(regularization, Decimal(0))
        np.fill_diagonal(regularization, -np.sum(regularization, axis=1))

        blocks = [
            np.arange(offset, offset + params)
            for offset, params in inversion.constant_mode_blocks
        ]
        held = np.array(curvature)

        for i in range(len(blocks)):
            for j in range(i):
                contrast = decimals(np.zeros(len(vector)))

                for ids, sign in ((blocks[i], 1), (blocks[j], -1)):
                    image = np.sum(curvature[np.ix_(ids, ids)], axis=1)
                    contrast[ids] = sign * image / np.sum(image)

                overlap = np.sum(curvature[np.ix_(blocks[i], blocks[j])])
                strength = Decimal(constant_mode.LEVEL_CONTRAST_FRACTION) * overlap
                held += strength * np.outer(contrast, contrast)

        log_det, solution = log_det_and_solution(held + regularization, vector)

        for ids in blocks:
            matrix = regularization[np.ix_(ids[1:], ids[1:])]
            log_det -= log_det_and_solution(matrix, vector[ids[1:]])[0]
            log_det -= Decimal(len(ids)).ln()

        return (
            np.array(
                [
                    float(solution.dot(regularization.dot(solution))),
                    float(log_det),
                ]
            ),
            solution.astype(float),
        )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    "name, coefficients",
    [
        ("Adapt", (1.0e-2, 1.0e-2)),
        ("Adapt", (1.0, 1.0)),
        ("Adapt", (1.0e3, 1.0)),
        ("AdaptPower", (1.0, 1.0)),
        ("AdaptSplit", (1.0e-2, 1.0e-2)),
        ("AdaptSplit", (1.0, 1.0)),
        ("AdaptSplit", (1.0, 1.0, 1.0)),
        ("AdaptSplit", (1.0e3, 1.0e3)),
        ("AdaptSplitPower", (1.0, 1.0)),
    ],
)
def test__several_sources__match_high_precision(name, coefficients, backend):
    """
    Uniform sources give the same image whichever of them reconstructs it, and these schemes add nothing to the diagonal
    of `H`, so `F + H` is singular unless the difference between the levels is held.
    """
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")

    inversion = _sources_inversion(
        [_regularization_from(name, coefficient) for coefficient in coefficients], xp=xp
    )
    terms, solution = _high_precision_terms(inversion)

    assert _terms(inversion) == pytest.approx(terms, rel=1.0e-6, abs=1.0e-5)
    assert np.asarray(inversion.reconstruction) == pytest.approx(
        solution, abs=1.0e-5 * np.max(np.abs(solution))
    )


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("log_det_method", ["cholesky", "slogdet"])
def test__several_sources__do_not_depend_on_the_units_of_the_data(
    log_det_method, positive
):
    """
    Data 1e4 times brighter, with `H` smaller by the square of that, give a source 1e4 times brighter. `log det(F + H)`
    has one more eigenvalue per source than the pseudo-determinant of `H`, so it differs by `2 log(1e-4)` for each.
    """
    terms_list, solution_list = [], []

    for scale in (1.0, 1.0e4):
        regularization = _regularization_from("AdaptSplit", scale**-0.5)
        inversion = _sources_inversion(
            [regularization] * 2,
            positive=positive,
            scale=scale,
            log_det_method=log_det_method,
        )
        terms_list.append(_terms(inversion))
        solution_list.append(inversion.reconstruction / scale)

    assert solution_list[1] == pytest.approx(solution_list[0], rel=1.0e-4, abs=1.0e-6)
    assert terms_list[1] == pytest.approx(
        terms_list[0] + [0.0, 4.0 * np.log(1.0e-4)], abs=1.0e-5
    )


def test__level_contrast_matrix_from():
    rng = np.random.default_rng(4)
    blocks = ((1, 3), (4, 2), (6, 4))

    # The first two blocks have the same uniform image. That of the third does not overlap it.
    mapping = np.zeros((12, 10))
    mapping[:8, 1:4] = rng.dirichlet(np.ones(3), size=8)
    mapping[:8, 4:6] = rng.dirichlet(np.ones(2), size=8)
    mapping[8:, 6:] = rng.dirichlet(np.ones(4), size=4)

    matrix = constant_mode.level_contrast_matrix_from(
        curvature_matrix=100.0 * mapping.T @ mapping, blocks=blocks
    )

    # The mean value of a block is that of its image.
    s = np.array([9.0, 1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 7.0, 6.0, 8.0])
    difference = np.mean(mapping[:8, 1:4] @ s[1:4] - mapping[:8, 4:6] @ s[4:6])

    assert s @ matrix @ s == pytest.approx(
        constant_mode.LEVEL_CONTRAST_FRACTION * 800.0 * difference**2
    )
    assert matrix[1:6, 1:6] @ np.ones(5) == pytest.approx(np.zeros(5), abs=1.0e-22)
    assert np.all(matrix[0] == 0.0) and np.all(matrix[6:] == 0.0)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__level_contrast_matrix_from__pixels_and_blocks_without_data(backend):
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")

    # The third pixel of the first block has no data. All of the data of the second block are in one pixel, and the last
    # block has none.
    mapping = np.zeros((8, 7))
    mapping[:, :2] = np.random.default_rng(4).dirichlet(np.ones(2), size=8)
    mapping[:, 4] = 1.0

    matrix = constant_mode.level_contrast_matrix_from(
        curvature_matrix=xp.asarray(mapping.T @ mapping),
        blocks=((0, 3), (3, 2), (5, 2)),
        xp=xp,
    )
    means = np.array([*np.mean(mapping[:, :2], axis=0), 0.0, 0.0, -1.0, 0.0, 0.0])

    assert np.asarray(matrix) == pytest.approx(
        constant_mode.LEVEL_CONTRAST_FRACTION * 8.0 * np.outer(means, means),
        abs=1.0e-24,
    )


def test__curvature_matrix_levels_held__only_where_two_levels_are_free():
    adapt = _regularization_from("AdaptSplit", 1.0)
    zeroth = _regularization_from("ConstantZeroth", 1.0)

    for regularization_list in ([adapt], [adapt, zeroth]):
        inversion = _sources_inversion(regularization_list)
        assert inversion.curvature_matrix_levels_held is inversion.curvature_matrix

    inversion = _sources_inversion([adapt, zeroth, adapt])
    difference = inversion.curvature_matrix_levels_held - inversion.curvature_matrix
    changed = np.abs(difference) > 1.0e-14 * np.max(inversion.curvature_matrix)

    assert changed[:PIXELS, 2 * PIXELS :].all()
    assert not changed[PIXELS : 2 * PIXELS].any()


def _lens_sources_inversion(
    name,
    coefficient,
    einstein_radius=0.5,
    scale=1.0,
    mesh="rectangular",
    outside=0,
    positive=False,
    xp=np,
    **kwargs,
):
    """
    Two sources behind an isothermal lens, which deflects the light of the second twice as much as that of the first.

    The pixels on the edge of the rectangular mesh have no data. Nor have the `outside` vertexes added around the Delaunay
    mesh.
    """
    shape_native = (19, 19)
    mask = aa.Mask2D.circular(shape_native=shape_native, pixel_scales=0.2, radius=1.9)
    grid = np.asarray(aa.Grid2D.from_mask(mask=mask).array)
    radii = np.sqrt(np.sum(grid**2, axis=1) + 1.0e-4)[:, None]

    kernel = np.exp(-0.5 * np.sum((np.indices((3, 3)) - 1.0) ** 2, axis=0))
    noise = np.random.default_rng(1).normal(0.0, 0.1, shape_native)

    dataset = aa.Imaging(
        data=aa.Array2D(values=scale * (1.0 + noise), mask=mask),
        noise_map=aa.Array2D.full(
            fill_value=scale * 0.1, shape_native=shape_native, pixel_scales=0.2
        ).apply_mask(mask=mask),
        psf=aa.Convolver(
            kernel=aa.Array2D.no_mask(values=kernel / np.sum(kernel), pixel_scales=0.2)
        ),
        over_sample_size_pixelization=1,
    )
    mapper_list = []

    for deflection in (einstein_radius, 2.0 * einstein_radius):
        source_grid = xp.asarray(grid) * (1.0 - deflection / xp.asarray(radii))

        if mesh == "rectangular":
            mesh_grid, mesh_object = None, aa.mesh.RectangularRTUAdaptDensity(
                shape=(6, 6)
            )
        else:
            axis = np.linspace(-1.2, 1.2, 5)
            vertexes = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
            vertexes += np.random.default_rng(2).normal(0.0, 0.05, vertexes.shape)
            angles = 2.0 * np.pi * (np.arange(outside) + 0.3) / max(outside, 1)
            circle = 4.0 * np.stack([np.cos(angles), np.sin(angles)], axis=-1)

            mesh_grid = aa.Grid2DIrregular(
                values=xp.asarray(np.concatenate([1.5 * vertexes, circle]))
            )
            mesh_object = aa.mesh.Delaunay(pixels=len(vertexes) + outside)

        interpolator = mesh_object.interpolator_from(
            source_plane_data_grid=aa.Grid2D(
                values=source_grid, mask=mask, over_sample_size=1
            ),
            source_plane_mesh_grid=mesh_grid,
            adapt_data=aa.Array2D(values=np.linspace(0.1, 1.0, len(grid)), mask=mask),
            xp=xp,
        )
        mapper_list.append(
            aa.Mapper(
                interpolator=interpolator,
                regularization=_regularization_from(name, coefficient),
                xp=xp,
            )
        )

    kwargs.setdefault("use_edge_zeroed_pixels", False)

    return aa.Inversion(
        dataset=dataset,
        linear_obj_list=mapper_list,
        settings=aa.Settings(use_positive_only_solver=positive, **kwargs),
        xp=xp,
    )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    "name, coefficient, scale, mesh, outside",
    [
        ("Adapt", 1.0e-4, 1.0, "rectangular", 0),
        ("Adapt", 1.0e-4, 1.0, "delaunay", 2),
        ("AdaptPower", 1.0e-2, 1.0e-7, "delaunay", 8),
        ("Constant", 1.0e-2, 1.0e-7, "rectangular", 0),
        ("ConstantSplit", 1.0e-2, 1.0e-7, "delaunay", 8),
        ("ConstantSplit", 1.0, 1.0, "delaunay", 8),
    ],
)
def test__several_sources__pixels_without_data__match_high_precision(
    name, coefficient, scale, mesh, outside, backend
):
    """
    A pixel without data is held only by its links in `H`, so it must not take up the difference between the levels.
    """
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")

    inversion = _lens_sources_inversion(
        name, coefficient, scale=scale, mesh=mesh, outside=outside, xp=xp
    )
    assert np.sum(np.diag(np.asarray(inversion.curvature_matrix)) == 0.0) >= 20

    terms, _ = _high_precision_terms(inversion)

    assert _terms(inversion) == pytest.approx(terms, rel=1.0e-5, abs=1.0e-5)


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("name", ["AdaptPower", "ConstantSplit"])
def test__several_sources__offset_is_the_same_for_every_lens_model(name, positive):
    """
    The weights of the mean values change with the lens model, but the constraint on their difference changes the evidence
    by `log(LEVEL_CONTRAST_FRACTION)` and a constant which depends on the noise alone. Ten times the constraint must
    therefore change it by `log(10)`.
    """
    differences = []

    for einstein_radius in (0.3, 0.5, 0.7):
        terms = []

        for factor in (1.0, 10.0):
            with pytest.MonkeyPatch.context() as monkeypatch:
                monkeypatch.setattr(
                    constant_mode,
                    "LEVEL_CONTRAST_FRACTION",
                    factor * constant_mode.LEVEL_CONTRAST_FRACTION,
                )
                terms.append(
                    _terms(
                        _lens_sources_inversion(
                            name,
                            1.0e-5,
                            einstein_radius=einstein_radius,
                            mesh="delaunay",
                            outside=8,
                            positive=positive,
                        )
                    )
                )
        differences.append(terms[1] - terms[0])

    for difference in differences:
        assert difference == pytest.approx([0.0, np.log(10.0)], abs=1.0e-5)


@pytest.mark.parametrize("positive", [False, True])
def test__several_sources__jax_gradient_of_the_lens_model(positive):
    """
    The weights of the mean values depend on the lens model through `F`. The mesh has pixels without data.
    """
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    def value_from(einstein_radius):
        inversion = _lens_sources_inversion(
            "Constant",
            1.0e-1,
            einstein_radius=einstein_radius,
            positive=positive,
            xp=jnp,
        )
        image = sum(
            jnp.matmul(matrix, values)
            for matrix, values in zip(
                inversion.operated_mapping_matrix_list,
                jnp.split(inversion.reconstruction, 2),
            )
        )
        return (
            jnp.sum(((inversion.data.array - image) / inversion.noise_map.array) ** 2)
            + inversion.regularization_term
            + inversion.log_det_curvature_reg_matrix_term
            - inversion.log_det_regularization_matrix_term
        )

    points = jnp.array([0.45, 0.6])
    step = 1.0e-4

    # One compiled function, as compiling the value on its own too takes most of the time.
    function = jax.jit(jax.vmap(jax.value_and_grad(value_from)))
    values, gradients = function(jnp.concatenate([points, points + step, points - step]))
    _, upper, lower = jnp.split(values, 3)

    assert np.asarray(gradients[:2]) == pytest.approx(
        np.asarray(upper - lower) / (2.0 * step), rel=1.0e-3
    )


@pytest.mark.parametrize("positive", [False, True])
def test__several_sources__jax_gradient(positive):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    def value_from(log_coefficients):
        inversion = _sources_inversion(
            [_regularization_from("AdaptSplit", jnp.exp(c)) for c in log_coefficients],
            positive=positive,
            xp=jnp,
        )
        return (
            inversion.regularization_term
            + inversion.log_det_curvature_reg_matrix_term
            - inversion.log_det_regularization_matrix_term
        )

    point = jnp.array([0.3, -0.5])
    # One compiled function, as compiling the value on its own too takes most of the time.
    function = jax.jit(jax.value_and_grad(value_from))
    gradient = np.asarray(function(point)[1])

    for index in range(2):
        step = 1.0e-3 * np.eye(2)[index]
        expected = (function(point + step)[0] - function(point - step)[0]) / 2.0e-3
        assert gradient[index] == pytest.approx(float(expected), rel=1.0e-3, abs=1.0e-3)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__reconstruction_covariance_matrix__large_coefficient(backend):
    """All pixels move together, so every entry is the variance of the level, `1 / 1^T F 1`."""
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")

    inversion = _inversion(aa.reg.AdaptSplit(1.0e5, 0.5e5, 0.4), xp=xp)

    assert inversion.reconstruction_covariance_matrix == pytest.approx(
        1.0 / float(np.sum(inversion.curvature_matrix)), rel=1.0e-6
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


@pytest.mark.parametrize(
    "inner, outer", [(1.0e4, 1.0e4), (1.0e5, 0.5e5), (1.0e6, 1.0e-2)]
)
def test__positive_only__warm_start_from_other_datasets__does_not_change_the_solution(
    inner, outer
):
    """
    With light profiles and zeroed edge pixels the solver is given an `F + H` with entries up to ~1e24, for which a warm
    start from the previous dataset may leave it at a set of zeros which is not the optimal one.
    """
    rng = np.random.default_rng(0)

    for _ in range(12):
        dataset = _dataset()
        data = aa.Array2D(
            values=rng.choice([0.0, 1.0]) + rng.normal(0.0, 0.3, size=9),
            mask=dataset.data.mask,
        )

        objective_list = []

        for memo in (True, False):
            inversion = aa.Inversion(
                dataset=DatasetInterface(
                    data=data,
                    noise_map=dataset.noise_map / 100.0,
                    grids=dataset.grids,
                    psf=dataset.psf,
                ),
                linear_obj_list=[
                    _func_list(),
                    _mapper(aa.reg.AdaptSplit(inner, outer, 0.4), zeroed_pixels=4),
                ],
                settings=aa.Settings(
                    use_positive_only_solver=True,
                    use_edge_zeroed_pixels=True,
                    nnls_warm_start_memo=memo,
                ),
            )
            solution = inversion.reconstruction
            objective_list.append(
                solution @ inversion.curvature_matrix @ solution
                - 2.0 * inversion.data_vector @ solution
                + inversion.regularization_term
            )

        assert objective_list[0] == pytest.approx(
            objective_list[1], rel=1.0e-9, abs=1.0e-9
        )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test__regularization_matrix_not_finite__is_not_hidden(value, backend):
    """The non-finite entry is the one selected to carry the level, whose row and column are overwritten."""
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")

    matrix = xp.asarray(np.diag([1.0, value, 2.0]))
    levels = constant_mode.level_indexes_from(matrix, ((0, 3),), xp=xp)

    separated = constant_mode.regularization_matrix_from(
        matrix, xp.ones(3), ((0, 3),), levels, xp=xp
    )
    grounded = constant_mode.grounded_matrix_from(matrix, levels, xp=xp)

    assert int(levels[0]) == 1
    assert np.isnan(np.asarray(separated)).any()
    assert np.isnan(np.asarray(grounded)).any()


def test__zeroed_ids_to_keep__mapper_before_a_light_profile():
    inversion = aa.Inversion(
        dataset=_dataset(),
        linear_obj_list=[
            _mapper(aa.reg.Constant(1.0), zeroed_pixels=4),
            _func_list(),
        ],
        settings=aa.Settings(
            use_positive_only_solver=True, use_edge_zeroed_pixels=True
        ),
    )

    assert list(inversion.zeroed_ids_to_keep) == list(range(21)) + [25, 26]
