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
from autoarray.inversion.inversion import kernel_covariance
from autoarray.inversion.inversion.dataset_interface import DatasetInterface
from autoarray.inversion.regularization.matern_kernel import matern_cov_matrix_from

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


def _integers(values):
    """The integers `values * scale` and their `scale`, a power of two: every float is an integer divided by one."""
    fractions = np.vectorize(lambda x: Fraction(float(x)), otypes=[object])(values)
    scale = max(fraction.denominator for fraction in fractions.ravel())

    return np.vectorize(int, otypes=[object])(fractions * scale), scale


def _exact_from(inversion):
    """
    `log det(I + F C)` and the solution `s = C (I + F C)^-1 D`, in exact arithmetic.

    The elimination is the fraction-free one of Bareiss, whose divisions of integers have no remainder. It has the pivots
    of the elimination with fractions, without the common divisors which are most of the time of that one.
    """
    f, f_scale = _integers(inversion.curvature_matrix)
    c, c_scale = _integers(_covariance(inversion))
    d, d_scale = _integers(inversion.data_vector)

    n = len(d)
    scale = f_scale * c_scale
    a = np.concatenate(
        [f.dot(c) + scale * np.eye(n, dtype=int).astype(object), d[:, None]], axis=1
    )

    log_det, previous = 0.0, 1

    for k in range(n):
        log_det += float(np.log(a[k, k] / (previous * scale)))
        a[k + 1 :, k + 1 :] = (
            a[k + 1 :, k + 1 :] * a[k, k] - np.outer(a[k + 1 :, k], a[k, k + 1 :])
        ) // previous
        previous = a[k, k]

    # The solution `y` of `(F C + I) y = D` times the determinant, which are integers too.
    y = np.zeros(n, dtype=object)
    for i in reversed(range(n)):
        rest = a[i, i + 1 : n].dot(y[i + 1 :]) if i + 1 < n else 0
        y[i] = (a[i, n] * previous - rest) // a[i, i]

    # The solution is therefore `y * scale / y_scale`, and `s = C y`.
    y_scale = previous * d_scale
    solution = c.dot(y) * scale
    term = int(solution.dot(y)) * scale / (c_scale * y_scale**2)

    return (
        log_det,
        term,
        np.array([value / (c_scale * y_scale) for value in solution]),
    )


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


@pytest.mark.parametrize("with_func_list", [False, True])
def test__jax__jit__positive_only_with_zeroed_pixels(with_func_list):
    """Under `jax.jit` the indexes of the pixels which are kept are traced."""
    jax = pytest.importorskip("jax")

    def terms(coefficient, xp=jax.numpy):
        inversion = _inversion(
            [_regularization("MaternAdaptKernel", 1.0, 0.5, coefficient)],
            positive=True,
            offset=0.0,
            zeroed_pixels=4,
            with_func_list=with_func_list,
            xp=xp,
        )
        return (
            inversion.regularization_term
            + inversion.log_det_curvature_reg_matrix_term
            - inversion.log_det_regularization_matrix_term
        )

    assert float(jax.jit(terms)(0.3)) == pytest.approx(terms(0.3, xp=np), rel=1.0e-8)


def _random_system(nu, scale, coefficient, spacing=None, light=None, xp=np):
    """
    A source of 60 pixels, of which 10 are the given `spacing` from another, after a light profile of brightness `light`.
    """
    rng = np.random.default_rng(0)
    points = rng.uniform(-1.0, 1.0, (60, 2))

    if spacing is not None:
        points[:10] = points[0] + spacing * rng.normal(size=(10, 2))

    mapping_matrix = rng.uniform(size=(200, 60)) ** 8
    data = np.exp(-((np.arange(200) - 50.0) ** 2) / 200.0) + rng.normal(0.0, 0.1, 200)
    offset = 0

    if light is not None:
        image = np.linspace(1.0, 0.1, 200)
        data = data + light * image
        mapping_matrix = np.hstack([image[:, None], mapping_matrix])
        offset = 1

    curvature_matrix = mapping_matrix.T @ mapping_matrix / 0.1**2
    covariance = matern_cov_matrix_from(
        scale=scale, nu=nu, pixel_points=xp.asarray(points), jitter=0.0, xp=xp
    )
    system = kernel_covariance.system_from(
        xp.asarray(curvature_matrix),
        (covariance / coefficient,),
        ((offset, 60),),
        xp=xp,
    )

    return system, xp.asarray(mapping_matrix.T @ data / 0.1**2)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__positive_only_from__pixels_almost_at_the_same_position(backend):
    """The factor of `C` needs more jitter than the smallest, without which JAX returns NaN for it."""
    xp = np if backend == "numpy" else pytest.importorskip("jax").numpy
    system, data_vector = _random_system(0.5, 0.3, 1.0, spacing=1.0e-8, xp=xp)

    factor_list = kernel_covariance.cholesky_factors_from(system, xp=xp)
    solution, h_solution = kernel_covariance.positive_only_from(
        system, data_vector, factor_list, xp=xp
    )

    expected_system, expected_data_vector = _random_system(0.5, 0.3, 1.0, 1.0e-8)
    expected, _ = kernel_covariance.positive_only_from(
        expected_system,
        expected_data_vector,
        kernel_covariance.cholesky_factors_from(expected_system),
    )

    assert np.all(np.isfinite(factor_list[0]))
    assert np.sum(np.asarray(solution) == 0.0) > 0
    # `VIOLATION_TOLERANCE` is relative to the parameter with the most signal to noise, not to the brightest.
    assert np.min(solution) > -1.0e-5 * np.max(solution)
    assert np.asarray(solution) == pytest.approx(expected, abs=1.0e-5)


@pytest.mark.parametrize("light", [None, 1.0e3])
@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__positive_only_from__wrong_zero_parameters__corrected_or_no_solution(
    backend, light, monkeypatch
):
    """However bright the light profile is, a source which is wrong is not a solution."""
    xp = np if backend == "numpy" else pytest.importorskip("jax").numpy
    system, data_vector = _random_system(0.5, 0.3, 1.0, light=light, xp=xp)
    factor_list = kernel_covariance.cholesky_factors_from(system, xp=xp)
    expected, _ = kernel_covariance.positive_only_from(
        system, data_vector, factor_list, xp=xp
    )
    right = np.array(
        kernel_covariance.fixed_from(system, data_vector, factor_list, xp=xp)
    )

    def with_wrong(number):
        wrong = right.copy()
        wrong[np.flatnonzero(right)[:number]] = False
        monkeypatch.setattr(
            kernel_covariance, "fixed_from", lambda **kwargs: xp.asarray(wrong)
        )
        return kernel_covariance.positive_only_from(
            system, data_vector, factor_list, xp=xp
        )[0]

    assert np.sum(right) > 15

    for number in (2, 15):
        assert np.asarray(with_wrong(number)) == pytest.approx(
            np.asarray(expected), rel=1.0e-8, abs=1.0e-7
        )

    monkeypatch.setattr(kernel_covariance, "VIOLATION_STEPS", 0)

    if backend == "jax":
        assert np.all(np.isnan(with_wrong(np.sum(right))))
    else:
        with pytest.raises(RuntimeError):
            with_wrong(np.sum(right))


def test__fixed_from__many_light_profiles__numpy_and_jax_agree():
    """
    At a high signal to noise the solver of JAX does not converge for the dual problem of so many light profiles, whose
    solution has more than 40 of these parameters wrong.
    """
    jnp = pytest.importorskip("jax").numpy
    rng = np.random.default_rng(0)
    grid = np.linspace(-1.0, 1.0, 30)
    y, x = [a.ravel() for a in np.meshgrid(grid, grid, indexing="ij")]
    points = rng.uniform(-1.0, 1.0, (100, 2))
    distances = (y[:, None] - points[:, 0]) ** 2 + (x[:, None] - points[:, 1]) ** 2
    nearest = np.argsort(distances, axis=1)

    pixels = np.zeros((900, 100))
    for i, weight in enumerate([0.5, 0.3, 0.2]):
        pixels[np.arange(900), nearest[:, i]] += weight

    r_squared = y**2 + x**2
    sigmas = np.logspace(-1.7, 0.3, 60)
    gaussians = np.exp(-r_squared[:, None] / (2.0 * sigmas**2))
    mapping_matrix = np.hstack([gaussians, pixels]) / 1.0e-3
    data = np.exp(-((y - 0.2) ** 2 + x**2) / 0.02) + np.exp(-r_squared / 0.1)
    data = data / 1.0e-3 + rng.normal(size=900)

    curvature_matrix = mapping_matrix.T @ mapping_matrix
    curvature_matrix[np.arange(60), np.arange(60)] += 1.0e-3
    data_vector = mapping_matrix.T @ data

    def fixed(xp):
        covariance = matern_cov_matrix_from(
            scale=1.0, nu=1.5, pixel_points=xp.asarray(points), jitter=0.0, xp=xp
        )
        system = kernel_covariance.system_from(
            xp.asarray(curvature_matrix), (covariance,), ((60, 100),), xp=xp
        )
        return np.asarray(
            kernel_covariance.fixed_from(
                system,
                xp.asarray(data_vector),
                kernel_covariance.cholesky_factors_from(system, xp=xp),
                xp=xp,
            )
        )

    assert np.sum(fixed(np) != fixed(jnp)) <= 2


def test__jax__factor_not_finite__no_solution():
    jnp = pytest.importorskip("jax").numpy
    system, data_vector = _random_system(0.5, 0.3, 1.0, light=1.0e3, xp=jnp)

    solution, _ = kernel_covariance.positive_only_from(
        system, data_vector, (jnp.full((60, 60), jnp.nan),), xp=jnp
    )

    assert np.all(np.isnan(solution))


def test__curvature_matrix_not_finite__raises():
    inversion = _inversion(
        [_regularization("MaternKernel", scale=1.0, nu=0.5)], positive=True
    )
    inversion.curvature_matrix = np.full(inversion.curvature_matrix.shape, np.nan)

    with pytest.raises((exc.InversionException, np.linalg.LinAlgError)):
        inversion.reconstruction
