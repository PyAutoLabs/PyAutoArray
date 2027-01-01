"""
Cross regularization of a joint inversion: the `coupled_dense` route (PyAutoArray#773).

The coupled system is compared to 60-digit arithmetic at coefficients where neither `F + H + C` nor the separation of
the constant mode of every band is accurate.
"""

from decimal import Decimal, localcontext

import numpy as np
import pytest

import autoarray as aa
from autoarray import exc
from autoarray.inversion.inversion.joint.coupled import (
    CoupledSystem,
    Coupling,
    InversionJointGroupCoupled,
)

from test_autoarray.inversion.inversion.joint.test_joint import (
    POSITIVE_NEGATIVE,
    POSITIVE_ONLY,
    TERMS,
    _func_list,
    _imaging,
    _jnp,
    _joint_evidence,
    _mapper,
    _mesh_grid,
)

FLUX_SCALES = (1.0, 1.7, 0.4)
KEYS = [["g"], ["r"], ["i"]]

CERTIFIED = aa.Settings(
    use_positive_only_solver=True,
    use_edge_zeroed_pixels=True,
    positive_only_solver="certified",
)

# `Constant` leaves the level of the source free, `ConstantZeroth` does not and the row sums of a kernel are not known.
SCHEMES = {
    "null_mode": lambda coefficient: aa.reg.Constant(coefficient),
    "null_mode_split": lambda coefficient: aa.reg.ConstantSplit(coefficient),
    "zeroth": lambda coefficient: aa.reg.ConstantZeroth(coefficient, 0.05),
    "kernel": lambda coefficient: aa.reg.MaternKernel(coefficient, 0.5, 1.5),
}


def _plan(key_list_list=None, coupling_list=None, edge_list=None):
    key_list_list = key_list_list or KEYS
    representative_index_dict = {}

    for index, key_list in enumerate(key_list_list):
        for key in key_list:
            representative_index_dict.setdefault(key, index)

    if coupling_list is None:
        coupling_list = [aa.JointCoupling(["g", "r", "i"], edge_list=edge_list)]

    return aa.JointSolvePlan(
        key_list_list=key_list_list,
        representative_index_dict=representative_index_dict,
        coupling_list=coupling_list,
    )


def _inversions(
    regularization_list, settings, xp=np, with_func_list=False, negative=False
):
    """
    Three bands of one source, whose mappers share one mesh.
    """
    mesh_grid = _mesh_grid(xp=xp)
    dataset_list, inversion_list = [], []

    for index, regularization in enumerate(regularization_list):
        dataset = _imaging(seed=index)
        flux = FLUX_SCALES[index]

        dataset = aa.DatasetInterface(
            data=dataset.data * flux - (0.3 * flux if negative else 0.0),
            noise_map=dataset.noise_map,
            grids=dataset.grids,
            psf=dataset.psf,
        )
        linear_obj_list = [_mapper(dataset, mesh_grid, regularization, xp=xp)]

        if with_func_list:
            linear_obj_list = [_func_list(dataset)] + linear_obj_list

        dataset_list.append(dataset)
        inversion_list.append(
            aa.Inversion(
                dataset=dataset,
                linear_obj_list=linear_obj_list,
                settings=settings,
                xp=xp,
            )
        )

    return dataset_list, inversion_list


def _joint(
    scheme="null_mode",
    smoothing=1.0,
    colour=1.0,
    settings=POSITIVE_NEGATIVE,
    xp=np,
    edge_list=None,
    flux_scales=FLUX_SCALES,
    factor_list=(1.0, 0.7, 1.4),
    **kwargs,
):
    """
    `smoothing` and `colour` are the sizes of the entries of `H` and `C`: `Constant` squares its coefficient.
    """
    _, inversion_list = _inversions(
        [SCHEMES[scheme](factor * xp.sqrt(smoothing)) for factor in factor_list],
        settings,
        xp=xp,
        **kwargs,
    )

    return aa.JointInversion(
        inversion_list,
        _plan(edge_list=edge_list),
        cross_regularization_list=[aa.reg.ColourDifference(colour, flux_scales)],
        xp=xp,
    )


# ===================================================================
# 60-digit arithmetic
# ===================================================================


def _decimals(array):
    array = np.asarray(array, dtype=float)
    return np.array(
        [Decimal(float(value)) for value in array.ravel()], dtype=object
    ).reshape(array.shape)


def _log_det_and_solution(matrix, vector=None):
    """
    `log det` and the solution of a symmetric positive-definite system of `Decimal` entries.
    """
    n = matrix.shape[0]
    vector = np.array([Decimal(0)] * n, dtype=object) if vector is None else vector
    a = np.concatenate([matrix, vector[:, None]], axis=1)
    log_det = Decimal(0)

    for k in range(n):
        assert a[k, k] > 0
        log_det += a[k, k].ln()
        factors = a[k + 1 :, k] / a[k, k]
        a[k + 1 :, k:] = a[k + 1 :, k:] - factors[:, None] * a[k, k:][None, :]

    solution = np.array([Decimal(0)] * n, dtype=object)

    for k in reversed(range(n)):
        solution[k] = (a[k, n] - a[k, k + 1 : n].dot(solution[k + 1 :])) / a[k, k]

    return log_det, solution


def _exact_matrices(group):
    """
    `F`, `H` and `C`. The diagonal of `H` is set by its analytic row sums, so its constant mode is exact. `F` is the one
    which is solved with, in which the difference between the levels of two sources is held.
    """
    curvature_matrix = _decimals(group.curvature_matrix_levels_held)
    curvature_matrix = (curvature_matrix + curvature_matrix.T) / 2

    regularization_matrix = _decimals(group._regularization_matrix)
    regularization_matrix = (regularization_matrix + regularization_matrix.T) / 2

    if group.regularization_row_sums is not None:
        row_sums = _decimals(group.regularization_row_sums)

        for offset, params in group.constant_mode_blocks:
            for index in range(offset, offset + params):
                rest = (
                    sum(regularization_matrix[index])
                    - regularization_matrix[index, index]
                )
                regularization_matrix[index, index] = row_sums[index] - rest

    coupling = group.coupling_list[0]
    total = curvature_matrix.shape[0]
    ids_list = [group._system._ids_from(index) for index in coupling.index_list]
    coupling_matrix = np.array([[Decimal(0)] * total] * total, dtype=object)
    scales = _decimals(coupling.flux_scales)
    coefficient = Decimal(float(coupling.coefficient))

    for b, c in coupling.edge_list:
        for j, k in zip(ids_list[b], ids_list[c]):
            coupling_matrix[j, j] += coefficient / scales[b] ** 2
            coupling_matrix[k, k] += coefficient / scales[c] ** 2
            coupling_matrix[j, k] -= coefficient / (scales[b] * scales[c])
            coupling_matrix[k, j] -= coefficient / (scales[b] * scales[c])

    return curvature_matrix, regularization_matrix, coupling_matrix


def _exact_terms(group, scheme, fixed=None):
    """
    The evidence terms and reconstruction, with the parameters `fixed` held at zero in the latter.
    """
    f, h, c = _exact_matrices(group)
    d = _decimals(group.data_vector)

    log_det_curvature_reg, solution = _log_det_and_solution(f + h + c, d)

    if fixed is not None and np.any(fixed):
        free = np.nonzero(~fixed)[0]
        partial = _log_det_and_solution((f + h + c)[np.ix_(free, free)], d[free])[1]
        solution = np.array([Decimal(0)] * len(fixed), dtype=object)
        solution[free] = partial

    if scheme.startswith("null_mode"):
        # The pseudo-determinant: the level of the common variable `z_0` is deleted.
        coupling = group.coupling_list[0]
        params = len(d) // coupling.total
        basis = np.kron(
            np.diag(coupling.flux_scales) @ coupling.cumulative, np.eye(params)
        )
        level = int(group._system.level_indexes[0])
        basis[:params, level] = coupling.flux_scales[0]
        for b in range(coupling.total):
            basis[b * params : (b + 1) * params, level] = coupling.flux_scales[b]
        basis = _decimals(basis)
        keep = [index for index in range(len(d)) if index != level]
        matrix = basis.T.dot((h + c).dot(basis))[np.ix_(keep, keep)]
        scales = _decimals(coupling.flux_scales)
        log_det_regularization = (
            _log_det_and_solution(matrix)[0]
            + (params * sum(scales**2)).ln()
            - 2 * params * sum(scale.ln() for scale in scales)
        )
    else:
        log_det_regularization = _log_det_and_solution(h + c)[0]

    gradient = d - (f + h + c).dot(solution)

    return (
        {
            "regularization_term": solution.dot((h + c).dot(solution)),
            "log_det_curvature_reg_matrix_term": log_det_curvature_reg,
            "log_det_regularization_matrix_term": log_det_regularization,
        },
        solution,
        gradient,
    )


def _assert_exact(group, scheme, fixed=None, abs_tol=1.0e-9):
    with localcontext() as context:
        context.prec = 60
        terms, solution, gradient = _exact_terms(group, scheme, fixed=fixed)

        for name, value in terms.items():
            value = float(value)
            assert float(getattr(group, name)) == pytest.approx(
                value, rel=1.0e-9, abs=abs_tol
            ), name

        solution = solution.astype(float)
        assert np.asarray(group.reconstruction) == pytest.approx(
            solution, abs=1.0e-9 * np.max(np.abs(solution))
        )

        return solution, gradient.astype(float)


COEFFICIENTS = [
    (1.0e-4, 1.0e-6),
    (1.0e-4, 1.0e12),
    (1.0, 1.0),
    (1.0e6, 1.0e6),
    (1.0e12, 1.0e-6),
    (1.0e12, 1.0e12),
]


@pytest.mark.parametrize("smoothing, colour", COEFFICIENTS)
@pytest.mark.parametrize("scheme", ["null_mode", "zeroth"])
def test__terms_and_reconstruction__equal_high_precision(scheme, smoothing, colour):
    joint = _joint(scheme, smoothing, colour)

    assert [route.name for route in joint.plan.route_list] == ["coupled_dense"]

    (group,) = joint.group_inversion_list

    _assert_exact(group, scheme)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("settings", [POSITIVE_NEGATIVE, POSITIVE_ONLY])
@pytest.mark.parametrize(
    "factor_list",
    [
        (1.0, 1.0e5, 1.0e9),
        (1.0e9, 1.0, 1.0e5),
        (1.0e5, 1.0e9, 1.0),
        # The order of these is not its own inverse.
        (1.0, 1.0e9, 1.0e5),
        (1.0e5, 1.0, 1.0e9),
    ],
)
def test__bands_of_very_different_strength__equal_high_precision(
    factor_list, settings, backend
):
    """
    The largest entries of `H` of the bands differ by a factor of 1e18, and the strongest band is first, second or last.
    """
    (group,) = _joint(
        smoothing=1.0e-2,
        colour=1.0e-2,
        factor_list=factor_list,
        settings=settings,
        xp=np if backend == "numpy" else _jnp(),
    ).group_inversion_list

    fixed = None

    if settings is POSITIVE_ONLY:
        fixed = np.asarray(group.reconstruction) == 0.0

    _assert_exact(group, "null_mode", fixed=fixed, abs_tol=1.0e-7)


def test__band_order__strongest_first_at_the_worst_pixel():
    """
    The order is that of the pixel which would lose the most, not of the strongest band in most pixels.
    """
    pixels = 4
    coupling = Coupling(
        index_list=(0, 1),
        edge_list=((0, 1),),
        coefficient=None,
        flux_scales=None,
    )

    def order_from(strong_0, strong_1, coefficient=1.0e-3, flux_scales=(1.0, 1.0)):
        diagonal = np.concatenate([strong_0, strong_1])
        system = CoupledSystem(
            curvature_matrix=np.eye(2 * pixels),
            regularization_matrix=np.diag(diagonal),
            row_sums=None,
            params_list=[pixels, pixels],
            exact_list=[False, False],
            coupling_list=[
                coupling._replace(
                    coefficient=coefficient, flux_scales=np.array(flux_scales)
                )
            ],
        )
        return list(system.band_order_list[0])

    weak, strong = np.full(pixels, 1.0), np.full(pixels, 1.0e3)
    one_pixel = np.array([1.0e9, 1.0, 1.0, 1.0])

    assert order_from(strong, weak) == [0, 1]
    assert order_from(weak, strong) == [1, 0]
    assert order_from(one_pixel, strong) == [0, 1]
    assert order_from(strong, one_pixel) == [1, 0]

    # The strength includes the flux scale.
    assert order_from(strong, weak, flux_scales=(1.0, 1.0e3)) == [1, 0]

    # Infinite ratios do not repeat a band.
    zero = np.zeros(pixels)
    zero[0] = 9.0
    assert sorted(order_from(zero, zero[::-1], coefficient=0.0)) == [0, 1]


def test__jax__vmap_of_different_band_orders():
    jax = pytest.importorskip("jax")

    def terms_from(factors, xp):
        joint = _joint(
            "null_mode_split",
            smoothing=1.0e-2,
            colour=1.0e-2,
            factor_list=[factors[index] for index in range(3)],
            xp=xp,
        )
        return xp.stack([xp.asarray(getattr(joint, term)) for term in TERMS])

    factors = np.array([[1.0, 1.0e6, 1.0e3], [1.0e3, 1.0, 1.0e6], [1.0, 1.0, 1.0]])
    batch = jax.jit(jax.vmap(lambda values: terms_from(values, _jnp())))(factors)

    for values, terms in zip(factors, np.asarray(batch)):
        assert terms == pytest.approx(terms_from(values, np), rel=1.0e-8)


def test__jax__equals_numpy():
    jax = pytest.importorskip("jax")

    def terms_from(smoothing, colour, xp):
        joint = _joint("null_mode_split", smoothing, colour, xp=xp)
        return [joint.reconstruction] + [getattr(joint, term) for term in TERMS]

    # One function, so it is compiled once for every pair of coefficients.
    function = jax.jit(lambda smoothing, colour: terms_from(smoothing, colour, _jnp()))

    for smoothing, colour in COEFFICIENTS:
        reconstruction, *terms = terms_from(smoothing, colour, np)
        reconstruction_jax, *terms_jax = function(smoothing, colour)

        assert np.asarray(reconstruction_jax) == pytest.approx(
            reconstruction, abs=1.0e-8 * np.max(np.abs(reconstruction))
        )

        for name, term, term_jax in zip(TERMS, terms, terms_jax):
            assert float(term_jax) == pytest.approx(term, rel=1.0e-8, abs=1.0e-8), name


@pytest.mark.parametrize("settings", [POSITIVE_NEGATIVE, POSITIVE_ONLY])
def test__jax__covariance_equals_numpy(settings):
    """
    The noise map of a reconstruction is plotted after a fit which used JAX.
    """
    pytest.importorskip("jax")

    covariance, covariance_jax = (
        _joint(settings=settings, xp=xp)
        .group_inversion_list[0]
        .reconstruction_covariance_matrix
        for xp in (np, _jnp())
    )

    assert isinstance(covariance_jax, np.ndarray)
    assert covariance_jax == pytest.approx(covariance, rel=1.0e-8, nan_ok=True)


# ===================================================================
# The coupling
# ===================================================================


@pytest.mark.parametrize("scheme", ["null_mode", "zeroth", "kernel"])
@pytest.mark.parametrize(
    "edge_list", [None, [(0, 1), (0, 2), (1, 2)], [(0, 2), (1, 2)]]
)
def test__terms__equal_the_matrices_they_describe(scheme, edge_list):
    """
    The formulae, against `F + H + C` and its eigenvalues at ordinary coefficients.
    """
    (group,) = _joint(scheme, 5.0, 3.0, edge_list=edge_list).group_inversion_list

    s = group.reconstruction
    matrix = group.curvature_matrix + group.regularization_matrix

    assert s == pytest.approx(np.linalg.solve(matrix, group.data_vector), rel=1.0e-8)
    assert group.regularization_term == pytest.approx(
        s @ group.regularization_matrix @ s, rel=1.0e-7
    )
    assert group.log_det_curvature_reg_matrix_term == pytest.approx(
        np.linalg.slogdet(matrix)[1], abs=1.0e-9
    )

    eigenvalues = np.linalg.eigvalsh(group.regularization_matrix)

    if scheme.startswith("null_mode"):
        assert eigenvalues[0] < 1.0e-6 and eigenvalues[1] > 1.0e-3
        eigenvalues = eigenvalues[1:]

    assert group.log_det_regularization_matrix_term == pytest.approx(
        np.sum(np.log(eigenvalues)), abs=1.0e-5
    )
    assert group.reconstruction_covariance_matrix == pytest.approx(
        np.linalg.inv(matrix), rel=1.0e-6, abs=1.0e-10
    )


def test__regularization_matrix__is_the_scaled_difference():
    (group,) = _joint(colour=3.0).group_inversion_list

    s = np.random.default_rng(0).normal(size=75)
    g, r, i = [band / a for band, a in zip(np.split(s, 3), FLUX_SCALES)]

    assert s @ group.coupling_matrix @ s == pytest.approx(
        3.0 * (np.sum((g - r) ** 2) + np.sum((r - i) ** 2))
    )


@pytest.mark.parametrize("settings", [POSITIVE_ONLY, POSITIVE_NEGATIVE])
@pytest.mark.parametrize("scheme", ["zeroth", "kernel"])
def test__no_coupling__equals_the_independent_route(scheme, settings):
    dataset_list, inversion_list = _inversions(
        [SCHEMES[scheme](coefficient) for coefficient in (1.0, 2.0, 3.0)], settings
    )

    coupled = aa.JointInversion(
        inversion_list,
        _plan(),
        cross_regularization_list=[aa.reg.ColourDifference(0.0, FLUX_SCALES)],
    )
    independent = aa.JointInversion(inversion_list, _plan(coupling_list=[]))

    assert coupled.reconstruction == pytest.approx(
        independent.reconstruction, abs=1.0e-10
    )
    assert _joint_evidence(coupled, dataset_list) == pytest.approx(
        _joint_evidence(independent, dataset_list), rel=1.0e-10
    )


def test__large_coefficient__every_band_has_the_same_source():
    joint = _joint(colour=1.0e10)

    g, r, i = joint.reconstruction_list

    assert r / 1.7 == pytest.approx(g, abs=1.0e-8)
    assert i / 0.4 == pytest.approx(g, abs=1.0e-8)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("settings", [POSITIVE_ONLY, POSITIVE_NEGATIVE])
def test__light_profiles_and_an_uncoupled_dataset(backend, settings):
    """
    Light profiles are solved with the coupled mappers and not coupled. A band outside the coupling is its own group.
    """
    xp = np if backend == "numpy" else _jnp()

    dataset_list, inversion_list = _inversions(
        [aa.reg.Constant(coefficient) for coefficient in (1.0, 2.0, 3.0)],
        settings,
        with_func_list=True,
        xp=xp,
    )
    key_list_list = [["light_g", "g"], ["light_r", "r"], ["light_i", "i"]]

    joint = aa.JointInversion(
        inversion_list,
        _plan(key_list_list, coupling_list=[aa.JointCoupling(["g", "r"])]),
        cross_regularization_list=[aa.reg.ColourDifference(2.0, (1.0, 1.7))],
        xp=xp,
    )

    assert [route.name for route in joint.plan.route_list] == [
        "coupled_dense",
        "independent",
    ]

    group, other = joint.group_inversion_list

    assert joint.reconstruction[54:] == pytest.approx(
        np.asarray(inversion_list[2].reconstruction), abs=1.0e-9
    )
    assert np.all(np.asarray(group.coupling_matrix)[[0, 1, 27, 28]] == 0.0)

    ids = np.concatenate([np.arange(2, 27), np.arange(29, 54)])
    matrix = np.asarray(group.curvature_matrix + group.regularization_matrix)

    assert float(group.log_det_curvature_reg_matrix_term) == pytest.approx(
        np.linalg.slogdet(matrix[np.ix_(ids, ids)])[1], abs=1.0e-8
    )

    if settings is POSITIVE_NEGATIVE:
        assert np.asarray(group.reconstruction) == pytest.approx(
            np.linalg.solve(matrix, np.asarray(group.data_vector)), rel=1.0e-6
        )


@pytest.mark.parametrize("scheme", ["null_mode", "zeroth"])
@pytest.mark.parametrize("log_det_method", ["cholesky", "slogdet"])
def test__second_source_which_is_not_coupled(scheme, log_det_method):
    """
    Two sources in every band, of which one is coupled. All are one system, because the light of both overlaps.
    """
    settings = aa.Settings(
        use_positive_only_solver=False, log_det_method=log_det_method
    )

    dataset_list = [_imaging(seed=index) for index in range(3)]
    mesh_grid = _mesh_grid()

    inversion_list = [
        aa.Inversion(
            dataset=dataset,
            linear_obj_list=[
                _mapper(dataset, _mesh_grid(seed=5 + index), SCHEMES[scheme](1.5)),
                _mapper(dataset, mesh_grid, SCHEMES[scheme](2.0), offset=(0.1, 0.0)),
            ],
            settings=settings,
        )
        for index, dataset in enumerate(dataset_list)
    ]

    (group,) = aa.JointInversion(
        inversion_list,
        _plan([["other_g", "g"], ["other_r", "r"], ["other_i", "i"]]),
        cross_regularization_list=[aa.reg.ColourDifference(3.0, FLUX_SCALES)],
    ).group_inversion_list

    matrix = group.curvature_reg_matrix
    s = group.reconstruction

    with localcontext() as context:
        context.prec = 60
        solution = _log_det_and_solution(
            sum(_exact_matrices(group)), _decimals(group.data_vector)
        )[1].astype(float)

    # Without a zeroth-order term a constant can move from one source of a band to the other with no change to the
    # model image, so only their sum is constrained to better than the rounding error of `F`.
    error = (s - solution).reshape(3, 2, 25)
    levels = np.mean(error, axis=2)

    assert np.max(np.abs(error - levels[:, :, None])) < 1.0e-9
    assert np.max(np.abs(np.sum(levels, axis=1))) < 1.0e-9
    assert np.max(np.abs(levels)) < (1.0e-9 if scheme == "zeroth" else 1.0e-4)
    assert group.regularization_term == pytest.approx(
        s @ group.regularization_matrix @ s, rel=1.0e-7
    )

    # The same freedom gives the matrix a condition number of 1e11, so rounding errors of about 3e-5 in its log
    # determinant are expected, which depend on the processor.
    assert group.log_det_curvature_reg_matrix_term == pytest.approx(
        np.linalg.slogdet(matrix)[1], abs=1.0e-8 if scheme == "zeroth" else 1.0e-4
    )

    # The three other sources each have a null mode and the coupled ones have one between them.
    eigenvalues = np.linalg.eigvalsh(group.regularization_matrix)
    eigenvalues = eigenvalues[4 if scheme == "null_mode" else 0 :]

    assert group.log_det_regularization_matrix_term == pytest.approx(
        np.sum(np.log(eigenvalues)), abs=1.0e-5
    )


def test__pixels_without_neighbors__do_not_change_the_evidence(monkeypatch):
    """
    A triangulation leaves out all but one of the vertexes at the same position. No data maps to those of this mesh.
    """
    monkeypatch.setitem(SCHEMES, "adapt", lambda c: aa.reg.AdaptPower(c, 0.5 * c, 0.4))

    def terms_from():
        (group,) = _joint("adapt", smoothing=0.1, colour=10.0).group_inversion_list
        without_neighbors = group.linear_obj_list[0].neighbors.sizes == 0

        return np.sum(without_neighbors), [
            group.log_det_curvature_reg_matrix_term
            - group.log_det_regularization_matrix_term,
            group.regularization_term,
        ]

    total, expected = terms_from()
    assert total == 0

    points = _mesh_grid().array
    mesh_grid = aa.Grid2DIrregular(np.concatenate([points, points[[3, 12]]]))
    monkeypatch.setitem(_inversions.__globals__, "_mesh_grid", lambda xp: mesh_grid)

    total, terms = terms_from()
    assert total == 2
    assert terms == pytest.approx(expected, rel=1.0e-9)


# ===================================================================
# Positive-only solutions
# ===================================================================


@pytest.mark.parametrize("backend", ["numpy", "jax", "jax_certified"])
@pytest.mark.parametrize(
    "smoothing, colour",
    [(1.0e-2, 1.0e-2), (1.0e-2, 1.0e3), (1.0, 1.0e6), (1.0e-2, 1.0e12)],
)
def test__positive_only__is_the_optimum(backend, smoothing, colour):
    xp = np if backend == "numpy" else _jnp()

    joint = _joint(
        "null_mode",
        smoothing,
        colour,
        settings=CERTIFIED if backend == "jax_certified" else POSITIVE_ONLY,
        xp=xp,
        negative=True,
    )
    (group,) = joint.group_inversion_list

    zeroed = np.ones(75, dtype=bool)
    zeroed[group.zeroed_ids_to_keep] = False

    fixed = np.asarray(group.reconstruction) == 0.0
    assert np.sum(fixed & ~zeroed) > 0

    solution, gradient = _assert_exact(group, "null_mode", fixed=fixed)

    assert np.all(solution >= 0.0)

    # Releasing a pixel held at zero must not improve the solution.
    curvature = np.diag(np.asarray(group.curvature_reg_matrix))
    improvement = np.maximum(gradient, 0.0) ** 2 / curvature
    assert np.all(improvement[fixed & ~zeroed] < 1.0e-6)


@pytest.mark.parametrize("colour", [1.0e3, 1.0e16, 1.0e20])
def test__jax__certified__without_zeros_is_exact_at_any_coefficient(colour):
    # The source is so smooth that every value which is not held at zero is positive.
    expected, solution = (
        np.asarray(
            _joint("null_mode", 1.0e4, colour, settings=settings, xp=xp)
            .group_inversion_list[0]
            .reconstruction
        )
        for settings, xp in ((POSITIVE_ONLY, np), (CERTIFIED, _jnp()))
    )

    kept = _joint("null_mode").group_inversion_list[0].zeroed_ids_to_keep
    assert np.all(expected[kept] > 0.0)

    assert solution == pytest.approx(expected, rel=1.0e-9)


def test__positive_only__matrix_which_is_not_positive_definite_raises():
    """
    The error a non-linear search resamples on, as for a single dataset.
    """
    (group,) = _joint(settings=POSITIVE_ONLY).group_inversion_list

    group = InversionJointGroupCoupled(
        curvature_matrix=group.curvature_matrix - 1.0e6 * np.eye(75),
        data_vector=group.data_vector,
        regularization_matrix=group._regularization_matrix,
        linear_obj_list=group.linear_obj_list,
        coupling_list=group.coupling_list,
        settings=POSITIVE_ONLY,
    )

    with pytest.raises(exc.InversionException):
        group.reconstruction


def test__positive_only__covariance_excludes_the_zeroed_pixels():
    (group,) = _joint(settings=POSITIVE_ONLY).group_inversion_list

    ids = group.zeroed_ids_to_keep
    matrix = group.curvature_reg_matrix[np.ix_(ids, ids)]
    covariance = group.reconstruction_covariance_matrix

    assert covariance[np.ix_(ids, ids)] == pytest.approx(
        np.linalg.inv(matrix), rel=1.0e-6
    )
    assert np.sum(np.isnan(np.diag(covariance))) == 75 - len(ids)


# ===================================================================
# JAX
# ===================================================================


@pytest.mark.parametrize("budget, fallback", [(16, "pdip"), (16, "none"), (1, "pdip")])
def test__jax__certified__with_light_profiles_equals_numpy(budget, fallback):
    """
    Whether the search certifies or falls back, compiled and as a batch.
    """
    jax = pytest.importorskip("jax")
    jnp = _jnp()

    group_list = []

    for scale in (1.0, 0.8):
        _, inversion_list = _inversions(
            [SCHEMES["null_mode"](0.1)] * 3,
            settings=POSITIVE_ONLY,
            with_func_list=True,
            negative=True,
        )
        (group,) = aa.JointInversion(
            inversion_list=inversion_list,
            plan=_plan(key_list_list=[["a", "g"], ["b", "r"], ["c", "i"]]),
            flux_scale_list=[1.0, scale, 0.4],
            cross_regularization_list=[aa.reg.ColourDifference(0.3)],
            settings=POSITIVE_ONLY,
        ).group_inversion_list
        group_list.append(group)

    expected = np.stack([group.reconstruction for group in group_list])
    kept = group_list[0].solve_ids_to_keep

    assert np.any(expected[:, kept] == 0.0)

    settings = aa.Settings(
        use_positive_only_solver=True,
        use_edge_zeroed_pixels=True,
        positive_only_solver="certified",
        certified_pass_budget=budget,
        certified_fallback=fallback,
    )

    def reconstruction_from(curvature_matrix, data_vector):
        group = InversionJointGroupCoupled(
            curvature_matrix=curvature_matrix,
            data_vector=data_vector,
            regularization_matrix=jnp.asarray(group_list[0]._regularization_matrix),
            linear_obj_list=group_list[0].linear_obj_list,
            coupling_list=group_list[0].coupling_list,
            settings=settings,
            xp=jnp,
        )
        assert group.positive_only_solver_used == "certified"
        assert len(group.positive_only_nested_from(zeroed=False)) > 0

        return group.reconstruction

    inputs = [
        jnp.asarray(np.stack([group.curvature_matrix for group in group_list])),
        jnp.asarray(np.stack([group.data_vector for group in group_list])),
    ]

    batch = jax.jit(jax.vmap(reconstruction_from))(*inputs)
    single = jax.jit(reconstruction_from)(*[values[0] for values in inputs])

    assert np.asarray(batch) == pytest.approx(expected, rel=1.0e-6, abs=1.0e-8)
    assert np.asarray(single) == pytest.approx(expected[0], rel=1.0e-6, abs=1.0e-8)


@pytest.mark.parametrize("settings", [POSITIVE_ONLY, POSITIVE_NEGATIVE, CERTIFIED])
def test__jax__gradient_and_no_retrace(settings):
    """
    The coefficients and flux scales are traced, so their values never change the route or recompile it.
    """
    jax = pytest.importorskip("jax")
    jnp = _jnp()
    traces = []

    def term_from(parameters, xp=jnp):
        traces.append(1)
        joint = _joint(
            "null_mode_split",
            10.0 ** parameters[0],
            10.0 ** parameters[1],
            settings=settings,
            flux_scales=(1.0, parameters[2], parameters[3]),
            negative=True,
            xp=xp,
        )
        return (
            joint.log_det_regularization_matrix_term
            - joint.log_det_curvature_reg_matrix_term
            - joint.regularization_term
            + xp.sum(joint.reconstruction[:5])
        )

    function = jax.jit(jax.value_and_grad(term_from))
    result_list = []

    for parameters in np.array([[-2.0, 1.0, 1.6, 0.5], [8.0, 8.0, 1.6, 0.5]]):
        result_list.append((parameters, *function(jnp.asarray(parameters))))

    # Values far from a good fit.
    for parameters in np.array([[12.0, -6.0, 5.0, 0.1], [-4.0, 12.0, 0.2, 3.0]]):
        assert np.all(np.isfinite(function(jnp.asarray(parameters))[1]))

    step = 1.0e-4

    for parameters, _, gradient in result_list:
        # The compiled values, which are compared to NumPy below: a NumPy inversion takes far longer.
        differences = [
            (
                function(jnp.asarray(parameters + step * unit))[0]
                - function(jnp.asarray(parameters - step * unit))[0]
            )
            / (2.0 * step)
            for unit in np.eye(4)
        ]

        assert np.asarray(gradient) == pytest.approx(
            np.asarray(differences), rel=1.0e-4, abs=1.0e-4
        )

    assert len(traces) == 1

    for parameters, value, _ in result_list:
        assert float(value) == pytest.approx(term_from(parameters, xp=np), rel=1.0e-7)


# ===================================================================
# Errors
# ===================================================================


@pytest.mark.parametrize(
    "key_list, edge_list, match",
    [
        (["g"], None, "at least two"),
        (["g", "g"], None, "at least two"),
        (["g", "r", "i"], [(0, 1)], "connect all"),
        (["g", "r"], [(0, 1), (1, 1)], "connect all"),
    ],
)
def test__coupling__raises(key_list, edge_list, match):
    with pytest.raises(exc.InversionException, match=match):
        aa.JointCoupling(key_list, edge_list=edge_list)


def test__plan__raises_for_a_key_in_two_couplings():
    with pytest.raises(exc.InversionException, match="more than one coupling"):
        _plan(
            coupling_list=[aa.JointCoupling(["g", "r"]), aa.JointCoupling(["r", "i"])]
        )


def test__joint_inversion__needs_a_cross_regularization_for_every_coupling():
    _, inversion_list = _inversions([aa.reg.Constant(1.0)] * 3, POSITIVE_ONLY)

    with pytest.raises(exc.InversionException, match="1 couplings was given 0"):
        aa.JointInversion(inversion_list, _plan())


def test__validate__coupled_mappers_must_share_a_mesh():
    dataset_list, inversion_list = _inversions(
        [aa.reg.Constant(1.0)] * 3, POSITIVE_ONLY
    )
    inversion_list[1] = aa.Inversion(
        dataset=dataset_list[1],
        linear_obj_list=[_mapper(dataset_list[1], _mesh_grid())],
        settings=POSITIVE_ONLY,
    )

    with pytest.raises(exc.InversionException, match="'r'.*cannot be coupled.*mesh"):
        aa.JointInversion(
            inversion_list,
            _plan(),
            cross_regularization_list=[aa.reg.ColourDifference()],
        )


def test__validate__only_regularized_mappers_can_be_coupled():
    dataset_list = [_imaging(seed=index) for index in range(3)]
    inversion_list = [
        aa.Inversion(
            dataset=dataset,
            linear_obj_list=[_func_list(dataset)],
            settings=POSITIVE_ONLY,
        )
        for dataset in dataset_list
    ]

    with pytest.raises(exc.InversionException, match="not a mapper"):
        aa.JointInversion(
            inversion_list,
            _plan(),
            cross_regularization_list=[aa.reg.ColourDifference()],
        )


@pytest.mark.parametrize("flux_scales", [(1.0, 2.0), (1.0, 0.0, 1.0)])
def test__flux_scales__raise(flux_scales):
    with pytest.raises(exc.InversionException, match="flux scales"):
        _joint(flux_scales=flux_scales).group_inversion_list


def test__colour_difference__negative_coefficient_raises():
    with pytest.raises(Exception, match="coefficient"):
        aa.reg.ColourDifference(coefficient=-1.0)
