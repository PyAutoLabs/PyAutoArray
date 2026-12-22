"""
Inversions whose regularization is a kernel covariance matrix `C`, solved without its inverse or a jitter
(`autoarray.inversion.inversion.kernel_covariance`).

The reference is exact rational arithmetic on the same `F`, `D` and `C`. `H = C^-1` is only compared to where `C` is well
conditioned.
"""

from fractions import Fraction

import numpy as np
import pytest

import autoarray as aa

from autoarray import exc, fixtures
from autoarray.inversion.inversion.dataset_interface import DatasetInterface

PIXELS = 25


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


def _mapper(regularization, zeroed_pixels=0, seed=2, xp=np):
    axis = np.linspace(-1.6, 1.6, 5)
    lattice = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    lattice += np.random.default_rng(seed).normal(0.0, 0.05, lattice.shape)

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


def _func_list():
    return aa.m.MockLinearObjFuncList(
        parameters=2,
        grid=fixtures.make_grid_2d_sub_2_7x7(),
        mapping_matrix=np.random.default_rng(3).uniform(0.1, 1.0, size=(9, 2)),
        regularization=None,
    )


def _inversion(
    regularization_list,
    positive=False,
    offset=1.0,
    zeroed_pixels=0,
    with_func_list=False,
    xp=np,
):
    return aa.Inversion(
        dataset=_dataset(offset=offset),
        linear_obj_list=([_func_list()] if with_func_list else [])
        + [
            _mapper(regularization, zeroed_pixels=zeroed_pixels, seed=2 + i, xp=xp)
            for i, regularization in enumerate(regularization_list)
        ],
        settings=aa.Settings(
            use_positive_only_solver=positive, use_edge_zeroed_pixels=zeroed_pixels > 0
        ),
        xp=xp,
    )


def _regularization(name, scale, nu, coefficient=1.0, **kwargs):
    if name == "MaternKernel":
        return aa.reg.MaternKernel(coefficient, scale, nu, **kwargs)

    return getattr(aa.reg, name)(
        scale=scale,
        nu=nu,
        inner_coefficient=coefficient,
        outer_coefficient=0.5 * coefficient,
        signal_scale=0.4,
        **kwargs,
    )


def _log_det_difference(inversion):
    return float(inversion.log_det_curvature_reg_matrix_term) - float(
        inversion.log_det_regularization_matrix_term
    )


def _covariance(inversion):
    """`C` of all parameters, which is zero for those without regularization."""
    total = inversion.curvature_matrix.shape[0]
    covariance = np.zeros((total, total))
    offset = 0

    for linear_obj in inversion.linear_obj_list:
        block = slice(offset, offset + linear_obj.params)
        if linear_obj.regularization is not None:
            covariance[block, block] = linear_obj.regularization.covariance_matrix_from(
                linear_obj=linear_obj
            )
        offset += linear_obj.params

    return covariance


def _exact_from(inversion):
    """`log det(I + F C)` and the solution `s = C (I + F C)^-1 D`, in exact arithmetic."""
    n = inversion.curvature_matrix.shape[0]
    f = [
        [Fraction(float(x)) for x in row]
        for row in np.array(inversion.curvature_matrix)
    ]
    c = [[Fraction(float(x)) for x in row] for row in _covariance(inversion)]
    a = [
        [
            sum(f[i][k] * c[k][j] for k in range(n)) + Fraction(int(i == j))
            for j in range(n)
        ]
        + [Fraction(float(inversion.data_vector[i]))]
        for i in range(n)
    ]
    log_det = 0.0

    for k in range(n):
        log_det += float(np.log(float(a[k][k])))
        for i in range(k + 1, n):
            factor = a[i][k] / a[k][k]
            a[i] = [x - factor * y for x, y in zip(a[i], a[k])]

    y = [Fraction(0)] * n
    for i in reversed(range(n)):
        rest = sum((a[i][j] * y[j] for j in range(i + 1, n)), Fraction(0))
        y[i] = (a[i][n] - rest) / a[i][i]

    solution = [sum(c[i][k] * y[k] for k in range(n)) for i in range(n)]
    term = float(sum(s * v for s, v in zip(solution, y)))

    return log_det, term, np.array([float(s) for s in solution])


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    "nu, scale", [(0.5, 1.0), (1.5, 10.0), (1.5, 1.0e4), (2.5, 100.0)]
)
def test__terms__match_exact_arithmetic(nu, scale, backend):
    xp = np if backend == "numpy" else pytest.importorskip("jax").numpy
    regularization = _regularization("MaternAdaptKernel", scale=scale, nu=nu)

    inversion = _inversion([regularization], xp=xp)
    log_det, term, solution = _exact_from(_inversion([regularization]))

    assert inversion.kernel_covariance_used
    assert _log_det_difference(inversion) == pytest.approx(log_det, abs=1.0e-6)
    assert float(inversion.regularization_term) == pytest.approx(term, rel=1.0e-5)
    assert np.asarray(inversion.reconstruction) == pytest.approx(
        solution, abs=1.0e-6 * np.max(np.abs(solution))
    )


def test__two_mappers__match_exact_arithmetic():
    inversion = _inversion(
        [
            _regularization("MaternAdaptKernel", scale=100.0, nu=2.5),
            _regularization("MaternKernel", scale=0.5, nu=0.5),
        ]
    )
    log_det, term, solution = _exact_from(inversion)

    assert _log_det_difference(inversion) == pytest.approx(log_det, abs=1.0e-6)
    assert inversion.regularization_term == pytest.approx(term, rel=1.0e-5)
    assert inversion.reconstruction == pytest.approx(
        solution, abs=1.0e-6 * np.max(np.abs(solution))
    )


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize(
    "name", ["MaternKernel", "MaternAdaptKernel", "MaternAdaptPowerKernel"]
)
def test__well_conditioned_kernel__terms_are_those_of_the_regularization_matrix(
    name, positive
):
    """The matrix `H` is formed with a jitter, whose effect is of order 1e-8 for this kernel."""
    inversion = _inversion(
        [_regularization(name, scale=0.5, nu=0.5, coefficient=3.0)],
        positive=positive,
        offset=0.1,
        with_func_list=True,
    )
    ids = inversion.mapper_indices
    s = inversion.reconstruction
    h = inversion.regularization_matrix
    f_plus_h = inversion.curvature_reg_matrix

    assert inversion.regularization_term == pytest.approx(s @ h @ s, rel=1.0e-5)
    assert inversion.log_det_regularization_matrix_term == pytest.approx(
        np.linalg.slogdet(h[np.ix_(ids, ids)])[1], abs=1.0e-5
    )
    assert inversion.log_det_curvature_reg_matrix_term == pytest.approx(
        np.linalg.slogdet(f_plus_h[np.ix_(ids, ids)])[1], abs=1.0e-5
    )

    if not positive:
        assert s == pytest.approx(
            np.linalg.solve(f_plus_h, inversion.data_vector), rel=1.0e-4, abs=1.0e-5
        )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("zeroed_pixels", [0, 4])
@pytest.mark.parametrize("nu, scale", [(0.5, 1.0), (1.5, 10.0), (2.5, 3.0)])
def test__positive_only__satisfies_the_optimality_conditions(
    nu, scale, zeroed_pixels, backend
):
    xp = np if backend == "numpy" else pytest.importorskip("jax").numpy
    inversion = _inversion(
        [_regularization("MaternAdaptKernel", scale=scale, nu=nu, coefficient=0.3)],
        positive=True,
        offset=0.0,
        zeroed_pixels=zeroed_pixels,
        with_func_list=True,
        xp=xp,
    )

    s = np.asarray(inversion.reconstruction)
    h_s = np.asarray(inversion._kernel_covariance_solution[1])
    gradient = np.asarray(inversion.curvature_matrix) @ s + h_s
    gradient = gradient - np.asarray(inversion.data_vector)

    kept = np.asarray(
        np.arange(s.size)
        if inversion.solve_ids_to_keep is None
        else inversion.solve_ids_to_keep
    )
    removed = np.setdiff1d(np.arange(s.size), kept)

    assert len(removed) == zeroed_pixels
    assert np.all(s[removed] == 0.0)

    # The data are noise about zero, so some of the parameters are zero and others are not.
    zero = s[kept] == 0.0
    size = np.max(np.abs(np.asarray(inversion.data_vector)))

    assert 0 < np.sum(zero) < len(kept)
    assert np.all(s[kept] >= 0.0)
    assert np.all(gradient[kept][zero] > -1.0e-8 * size)
    assert gradient[kept][~zero] == pytest.approx(0.0, abs=1.0e-8 * size)

    # `H s` is that of the kernel.
    assert _covariance(inversion) @ h_s == pytest.approx(
        np.where(np.isin(np.arange(s.size), inversion.mapper_indices), s, 0.0),
        abs=1.0e-8 * np.max(s),
    )


def test__jitter__does_not_change_the_evidence():
    """With the jitter, the evidence of this kernel changes by more than one for each of these values."""

    def terms(jitter):
        inversion = _inversion(
            [
                _regularization(
                    "MaternAdaptKernel",
                    scale=100.0,
                    nu=2.5,
                    coefficient=0.1,
                    jitter=jitter,
                )
            ],
            positive=True,
        )

        return inversion.regularization_term + _log_det_difference(inversion)

    assert terms(1.0e-6) == terms(1.0e-8)


def test__kernel_covariance_used__only_if_every_regularization_has_a_covariance():
    matern = _regularization("MaternKernel", scale=1.0, nu=0.5)

    assert _inversion([matern], with_func_list=True).kernel_covariance_used
    assert _inversion([matern, matern]).kernel_covariance_used
    assert not _inversion([aa.reg.Constant(1.0)]).kernel_covariance_used

    inversion = _inversion([matern, aa.reg.Constant(1.0)])

    assert not inversion.kernel_covariance_used
    assert np.isfinite(inversion.regularization_term + _log_det_difference(inversion))


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("with_func_list", [False, True])
def test__jax__gradient_and_vmap__finite_and_match_numpy(with_func_list, positive):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    def figure_of_merit(parameters, xp=jnp):
        coefficient, scale = parameters
        inversion = _inversion(
            [_regularization("MaternAdaptKernel", scale, 1.5, coefficient)],
            positive=positive,
            offset=0.1,
            xp=xp,
            with_func_list=with_func_list,
        )
        residuals = (
            inversion.reconstruction
            @ inversion.curvature_matrix
            @ inversion.reconstruction
            - 2.0 * inversion.reconstruction @ inversion.data_vector
        )

        return (
            residuals
            + inversion.regularization_term
            + inversion.log_det_curvature_reg_matrix_term
            - inversion.log_det_regularization_matrix_term
        )

    points = np.array([[0.7, 0.8], [3.0, 5.0], [0.5, 200.0]])

    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(figure_of_merit)))(
        jnp.asarray(points)
    )

    assert np.asarray(values) == pytest.approx(
        [figure_of_merit(point, xp=np) for point in points], rel=1.0e-6
    )

    for point, gradient in zip(points, np.asarray(gradients)):
        for i in range(2):
            step = np.zeros(2)
            step[i] = 1.0e-4 * point[i]
            expected = figure_of_merit(point + step, xp=np)
            expected -= figure_of_merit(point - step, xp=np)

            assert gradient[i] * point[i] == pytest.approx(
                expected / 2.0e-4, rel=1.0e-3, abs=1.0e-4
            )


def test__curvature_matrix_not_finite__raises():
    inversion = _inversion(
        [_regularization("MaternKernel", scale=1.0, nu=0.5)], positive=True
    )
    inversion.curvature_matrix = np.full(inversion.curvature_matrix.shape, np.nan)

    with pytest.raises((exc.InversionException, np.linalg.LinAlgError)):
        inversion.reconstruction
