"""
The chain route of a coupled joint inversion, which is solved one band at a time (`autoarray.inversion.inversion.joint.chain`).

It is compared to 60-digit arithmetic, and to the dense system it replaces.
"""

from decimal import Decimal, localcontext

import numpy as np
import pytest

import autoarray as aa
from autoarray.inversion.inversion import constant_mode
from autoarray.inversion.inversion import inversion_util
from autoarray.inversion.inversion.joint import coupled
from autoarray.inversion.inversion.joint.chain import (
    ChainSystem,
    log_det_regularization_from,
)
from autoarray.util import nnls_dual

from test_autoarray.inversion.inversion.joint import test_coupled
from test_autoarray.inversion.inversion.joint.test_coupled import (
    SCHEMES,
    _assert_exact,
    _inversions,
    _joint,
    _log_det_and_solution,
    _plan,
)
from test_autoarray.inversion.inversion.joint.test_joint import (
    POSITIVE_NEGATIVE,
    POSITIVE_ONLY,
    TERMS,
    _imaging,
    _mapper,
    _mesh_grid,
)


@pytest.fixture(autouse=True)
def small_systems(monkeypatch):
    monkeypatch.setattr(coupled, "CHAIN_PARAMS_MIN", 0)
    # The mesh of the tests is small, so its `H` has more values per row than that of a large one.
    monkeypatch.setattr(inversion_util, "SPARSE_LOG_DET_MAX_NNZ_PER_ROW", 100)


def _light_profile_joint(
    key_list_list, smoothing=0.1, colour=0.3, settings=POSITIVE_ONLY
):
    _, inversion_list = _inversions(
        [SCHEMES["null_mode"](smoothing)] * 3,
        settings=settings,
        with_func_list=True,
        negative=True,
    )
    return aa.JointInversion(
        inversion_list=inversion_list,
        plan=_plan(key_list_list=key_list_list),
        flux_scale_list=[1.0, 0.8, 0.4],
        cross_regularization_list=[aa.reg.ColourDifference(colour)],
        settings=settings,
    )


@pytest.mark.parametrize(
    "smoothing, colour, used",
    [
        (1.0e-4, 1.0e-6, True),
        (1.0e-4, 1.0e4, True),
        (1.0, 1.0, True),
        (1.0e3, 1.0e-6, True),
        (1.0e6, 1.0e6, True),
        (1.0e9, 1.0e9, True),
        # The levels of the bands are lost next to this `H` if they are not variables of the system.
        (1.0e13, 1.0e-6, True),
        # The data of a pixel are lost next to this coupling in double precision, so the dense system is used.
        (1.0e-2, 3.0e10, False),
    ],
)
@pytest.mark.parametrize("scheme", ["null_mode", "null_mode_split", "zeroth"])
def test__terms_and_reconstruction__equal_high_precision(
    scheme, smoothing, colour, used
):
    (group,) = _joint(
        scheme, smoothing, colour, settings=POSITIVE_ONLY
    ).group_inversion_list

    fixed = np.asarray(group.reconstruction) == 0.0

    assert (group._chain is not None) == used
    _assert_exact(group, scheme, fixed=fixed, abs_tol=1.0e-7)


@pytest.mark.parametrize("colour", [1.0e-4, 1.0, 1.0e4])
@pytest.mark.parametrize(
    "factor_list",
    [
        (1.0, 1.0e3, 1.0e2),
        (1.0e3, 1.0, 1.0e2),
        (1.0e2, 1.0e3, 1.0),
        (1.0, 1.0e5, 1.0e9),
        (1.0e9, 1.0, 1.0e5),
        (1.0e5, 1.0e9, 1.0),
    ],
)
def test__bands_of_very_different_strength__equal_high_precision(factor_list, colour):
    (group,) = _joint(
        smoothing=1.0e-2,
        colour=colour,
        factor_list=factor_list,
        settings=POSITIVE_ONLY,
    ).group_inversion_list

    fixed = np.asarray(group.reconstruction) == 0.0

    assert group._chain is not None
    _assert_exact(group, "null_mode", fixed=fixed, abs_tol=1.0e-7)


@pytest.mark.parametrize(
    "key_list_list",
    [
        [["a", "g"], ["b", "r"], ["c", "i"]],
        # A light profile which all bands share.
        [["a", "g"], ["a", "r"], ["a", "i"]],
    ],
)
def test__light_profiles__equal_the_dense_system(key_list_list, monkeypatch):
    joint = _light_profile_joint(key_list_list)
    (group,) = joint.group_inversion_list

    assert group._chain is not None
    assert group._reconstruction_chain is not None

    monkeypatch.setattr(coupled, "CHAIN_PARAMS_MIN", 10**9)
    joint_dense = _light_profile_joint(key_list_list)

    assert joint_dense.group_inversion_list[0]._chain is None
    assert np.any(joint.reconstruction == 0.0)
    assert joint.reconstruction == pytest.approx(
        joint_dense.reconstruction,
        abs=1.0e-9 * np.max(np.abs(joint_dense.reconstruction)),
    )

    for term in TERMS:
        assert getattr(joint, term) == pytest.approx(
            getattr(joint_dense, term), rel=1.0e-9, abs=1.0e-8
        ), term


@pytest.mark.parametrize("smoothing", [1.0e2, 1.0e8])
@pytest.mark.parametrize(
    "schemes", [("kernel", "null_mode", "null_mode"), ("null_mode", "zeroth", "kernel")]
)
def test__bands_of_different_schemes__equal_high_precision(schemes, smoothing):
    """
    The row sums of `H` are known for some of the bands only, and are zero in `regularization_row_sums` for the others.
    """
    _, inversion_list = _inversions(
        [SCHEMES[scheme](np.sqrt(smoothing)) for scheme in schemes], POSITIVE_ONLY
    )
    (group,) = aa.JointInversion(
        inversion_list,
        _plan(),
        cross_regularization_list=[aa.reg.ColourDifference(1.0)],
    ).group_inversion_list

    fixed = np.asarray(group.reconstruction) == 0.0

    assert group._chain is not None
    _assert_exact(group, "different", fixed=fixed, abs_tol=1.0e-7)


@pytest.mark.parametrize(
    "smoothing, colour, factor_list, flux_scales",
    [
        (1.0, 1.0e4, (1.0e6, 100.0, 100.0), (1.0, 1.0, 1.0)),
        (1.0, 1.0e6, (3.0e4, 3.0e4, 3.0e4), (1.0, 0.03, 0.01)),
        (1.0, 4.5e8, (183.0, 8.0e5, 3.7e4), (0.011, 22.7, 0.045)),
        (1.0, 1.0, (3162.0, 3162.0, 3162.0), (1.0, 1.0, 1.0)),
    ],
)
def test__weak_zeroth_order_term__equals_high_precision(
    smoothing, colour, factor_list, flux_scales
):
    """
    The zeroth-order term of a band constrains its level, and is lost in the stored diagonal of a large `H`.
    """
    (group,) = _joint(
        "zeroth",
        smoothing,
        colour,
        settings=POSITIVE_ONLY,
        factor_list=factor_list,
        flux_scales=flux_scales,
    ).group_inversion_list

    fixed = np.asarray(group.reconstruction) == 0.0

    assert group._chain is not None
    _assert_exact(group, "zeroth", fixed=fixed, abs_tol=1.0e-7)


@pytest.mark.parametrize(
    "smoothing, colour, factor_list, flux_scales",
    [
        (1.0, 1.0, (1.0, 0.7, 1.4), (1.0, 1.7, 0.4)),
        (2.1e12, 1.4e10, (0.2, 0.1, 1931.0), (0.5, 1.4, 0.18)),
        (1.0e10, 1.0e9, (1.0, 1.0, 1.0e3), (1.0, 1.7, 0.4)),
    ],
)
def test__no_pixel_held_at_zero__equals_high_precision(
    smoothing, colour, factor_list, flux_scales, monkeypatch
):
    """
    Without a held pixel no variable is the level of a band, so the chain is not accurate for a large `H`.
    """
    mapper = test_coupled._mapper
    monkeypatch.setattr(
        test_coupled,
        "_mapper",
        lambda *args, **kwargs: mapper(*args, **{**kwargs, "zeroed_pixels": 0}),
    )

    (group,) = _joint(
        "null_mode",
        smoothing,
        colour,
        settings=POSITIVE_ONLY,
        factor_list=factor_list,
        flux_scales=flux_scales,
    ).group_inversion_list

    fixed = np.asarray(group.reconstruction) == 0.0

    assert (group._chain is not None) == (smoothing == 1.0)
    _assert_exact(group, "null_mode", fixed=fixed, abs_tol=1.0e-7)


def test__another_source__uses_the_dense_system():
    dataset_list = [_imaging(seed=index) for index in range(3)]
    regularization = aa.reg.Constant(coefficient=1.0)
    mesh_grid = _mesh_grid()

    def group_from(extra_regularization):
        inversion_list = []

        for index, dataset in enumerate(dataset_list):
            linear_obj_list = [_mapper(dataset, mesh_grid, regularization)]
            if index == 0:
                mapper = _mapper(dataset, _mesh_grid(seed=7), offset=(0.3, 0.1))
                linear_obj_list.append(
                    aa.Mapper(
                        interpolator=mapper.interpolator,
                        regularization=extra_regularization,
                    )
                )
            inversion_list.append(
                aa.Inversion(
                    dataset=dataset,
                    linear_obj_list=linear_obj_list,
                    settings=POSITIVE_ONLY,
                )
            )

        return aa.JointInversion(
            inversion_list,
            _plan([["g", "other"], ["r"], ["i"]]),
            cross_regularization_list=[aa.reg.ColourDifference(1.0)],
        ).group_inversion_list[0]

    group = group_from(aa.reg.Constant(coefficient=3.0))

    assert not group._is_chain
    assert group._chain is None

    # Without regularization it is like a light profile, except that its edge pixels are held at zero.
    group = group_from(None)

    assert group._is_chain
    assert group._chain is None


def test__pixels_held_at_zero_which_differ_between_bands__uses_the_dense_system(
    monkeypatch,
):
    (group,) = _joint(settings=POSITIVE_ONLY).group_inversion_list
    ids = np.asarray(group.solve_ids_to_keep)

    assert group._chain is not None

    group.__dict__.pop("_chain")
    # Another pixel of every band, of the same number.
    ids = np.setdiff1d(ids, [ids[0], 25 + ids[1], 50 + ids[2]])
    monkeypatch.setattr(type(group), "solve_ids_to_keep", ids)

    assert group._chain is None


@pytest.mark.parametrize("coefficient", [1.0, 1.0e6, 1.0e10])
def test__pixels_with_little_data__keep_their_digits(coefficient):
    """
    They are lost next to a large coupling if these pixels are eliminated as the others are.
    """
    system, matrix, _ = _random_chain(coefficient=coefficient, held=0)
    diagonal = np.diagonal(matrix - _coupling_from(system))

    assert np.min(diagonal) < 1.0e-3 * coefficient
    assert system.rounding < 1.0e-9


@pytest.mark.parametrize(
    "scheme, smoothing, colour, factor_list",
    [
        ("null_mode", 1.0e-4, 1.0e9, (1.0, 1.0, 1.0)),
        ("null_mode", 1.0e6, 1.0e-2, (1.0, 1.0e-3, 1.0)),
        ("zeroth", 1.0, 1.0e4, (1.0e6, 100.0, 100.0)),
        ("zeroth", 1.0, 1.0e9, (1.0, 1.0, 1.0)),
    ],
)
def test__log_det_regularization__needs_no_dense_system(
    scheme, smoothing, colour, factor_list
):
    (group,) = _joint(
        scheme, smoothing, colour, settings=POSITIVE_ONLY, factor_list=factor_list
    ).group_inversion_list

    assert group._log_det_regularization_chain is not None


def test__uses_no_dense_coupled_system(monkeypatch):
    """
    Otherwise it would be right and no faster.
    """

    def raises(*args, **kwargs):
        raise AssertionError

    monkeypatch.setattr(coupled, "CoupledSystem", raises)

    joint = _light_profile_joint([["a", "g"], ["b", "r"], ["c", "i"]])

    for term in TERMS:
        assert np.isfinite(getattr(joint, term))

    with pytest.raises(AssertionError):
        _joint().log_det_curvature_reg_matrix_term


def test__which_groups_are_a_chain():
    def is_chain(joint):
        return joint.group_inversion_list[0]._is_chain

    assert is_chain(_joint(settings=POSITIVE_ONLY))
    # The order of a pair has no meaning.
    assert is_chain(_joint(settings=POSITIVE_ONLY, edge_list=[(2, 1), (0, 1)]))

    assert not is_chain(_joint(settings=POSITIVE_ONLY, edge_list=[(0, 1), (0, 2)]))
    assert not is_chain(
        _joint(settings=POSITIVE_ONLY, edge_list=[(0, 1), (1, 2), (0, 2)])
    )
    assert not is_chain(_joint(settings=POSITIVE_ONLY, colour=0.0))
    assert not is_chain(_joint(settings=POSITIVE_NEGATIVE))

    # Two coupled bands in one dataset, whose block of `F` is not zero.
    (group,) = _joint(settings=POSITIVE_ONLY).group_inversion_list
    group.__dict__.pop("_is_chain", None)
    group.dataset_index_list = [(0, 1), (2,)]
    assert not group._is_chain


@pytest.mark.parametrize("scheme", ["null_mode", "zeroth", "kernel"])
def test__rounding_too_large__uses_the_dense_system(scheme, monkeypatch):
    expected = _joint(scheme, settings=POSITIVE_ONLY)
    expected = [expected.reconstruction] + [getattr(expected, term) for term in TERMS]

    monkeypatch.setattr(coupled, "ROUNDING_MAX", 0.0)

    joint = _joint(scheme, settings=POSITIVE_ONLY)

    assert joint.group_inversion_list[0]._is_chain
    assert joint.group_inversion_list[0]._chain is None
    assert joint.reconstruction == pytest.approx(expected[0], rel=1e-7, abs=1e-9)

    for term, value in zip(TERMS, expected[1:]):
        assert getattr(joint, term) == pytest.approx(value, rel=1e-8, abs=1e-8)


def _coupling_from(system):
    """
    The matrix `C` of a `ChainSystem` whose held parameters are in the order of its bands.
    """
    total = system.total
    bands = len(system.ids_list)
    matrix = np.zeros((total, total))

    for ids_list in (system.ids_list, np.split(system.held_ids, bands)):
        for b in range(bands - 1):
            for j, k in zip(ids_list[b], ids_list[b + 1]):
                vector = np.zeros(total)
                vector[j] = 1.0 / system.flux_scales[b]
                vector[k] = -1.0 / system.flux_scales[b + 1]
                matrix += system.coefficient * np.outer(vector, vector)

    return matrix


def _random_chain(bands=5, pixels=12, free=3, held=2, coefficient=2.0, seed=1):
    """
    A chain of random bands, and its matrix without and with the held parameters.
    """
    rng = np.random.default_rng(seed)
    params = bands * (pixels + held) + free

    f = np.zeros((params, params))
    c = np.zeros((params, params))
    ids_list = [
        free + b * (pixels + held) + np.arange(pixels + held) for b in range(bands)
    ]
    free_ids = np.arange(free)

    for b, ids in enumerate(ids_list):
        # Some pixels have little data, so that both branches of the elimination are used.
        design = rng.normal(size=(40, len(ids) + free)) * np.append(
            np.ones(free), 10.0 ** rng.uniform(-4, 1, len(ids))
        )
        index = np.append(free_ids, ids)
        f[np.ix_(index, index)] += design.T @ design

    scales = rng.uniform(0.3, 3.0, bands)

    for b in range(bands - 1):
        for j, k in zip(ids_list[b], ids_list[b + 1]):
            vector = np.zeros(params)
            vector[j], vector[k] = 1.0 / scales[b], -1.0 / scales[b + 1]
            c += coefficient * np.outer(vector, vector)

    h = np.zeros((params, params))
    held_list = [ids[[1, 5]][:held] for ids in ids_list]

    system = ChainSystem(
        curvature_matrix=f,
        regularization_matrix=h,
        ids_list=[np.setdiff1d(ids, x) for ids, x in zip(ids_list, held_list)],
        free_ids=free_ids,
        held_ids_list=held_list,
        flux_scales=scales,
        coefficient=coefficient,
    )

    return system, f + h + c, rng


def test__degenerate_light_profiles__are_removed_from_the_system(monkeypatch):
    """
    Two light profiles with almost the same image, both of which are zero, make the products of the zeros singular.
    """
    rng = np.random.default_rng(3)
    system, matrix, _ = _random_chain(bands=3, free=4, held=2)
    total = len(matrix)

    f = matrix.copy()
    f[1] = f[0]
    f[:, 1] = f[:, 0]
    f[1, 1] *= 1.0 + 1.0e-13
    diagonal = np.diagonal(f).copy()

    chain = ChainSystem(
        curvature_matrix=f - _coupling_from(system),
        regularization_matrix=np.zeros_like(f),
        ids_list=system.ids_list,
        free_ids=system.free_ids,
        held_ids_list=np.split(system.held_ids, 3),
        flux_scales=system.flux_scales,
        coefficient=system.coefficient,
    )

    expected = np.abs(rng.normal(size=total))
    expected[[0, 1, 2, *system.held_ids, *system.ids_list[1][:4]]] = 0.0
    force = np.zeros(total)
    force[[0, 1, 2]] = diagonal[:3]
    force[system.ids_list[1][:4]] = diagonal[system.ids_list[1][:4]]
    data_vector = f @ expected - force

    solves = []

    def without(ids):
        solves.append(ids)
        return chain.without(ids)

    def solve(**kwargs):
        return nnls_dual.positive_only_from_solves(
            forward_from=chain.forward_from,
            solution_from=chain.solution_from,
            columns_from=chain.columns_from,
            products_from=chain.products_from,
            data_vector=data_vector,
            diagonal=diagonal,
            residual_from=lambda s: data_vector - f @ s,
            held=system.held_ids,
            fraction_max=1.0,
            **kwargs,
        )

    monkeypatch.setattr(nnls_dual, "DUAL_RESIDUAL_MAX", 1.0e-13)

    result = solve(solves_without=without)

    assert len(solves) == 1
    assert result.solution == pytest.approx(expected, abs=1.0e-7)
    assert solve() is None


@pytest.mark.parametrize("coefficient", [1.0e-3, 2.0, 1.0e3])
@pytest.mark.parametrize("held", [0, 2])
@pytest.mark.parametrize("free", [0, 3])
@pytest.mark.parametrize("bands", [2, 3, 6])
def test__chain_system__solves_and_products(bands, free, held, coefficient):
    system, matrix, rng = _random_chain(
        bands=bands, free=free, held=held, coefficient=coefficient
    )
    total = len(matrix)
    keep = np.setdiff1d(np.arange(total), system.held_ids)
    reduced = matrix[np.ix_(keep, keep)]

    vector = rng.normal(size=total)
    solution = np.zeros(total)
    solution[keep] = np.linalg.solve(reduced, vector[keep])

    assert system.solution_from(system.forward_from(vector)) == pytest.approx(
        solution, abs=1.0e-7 * np.max(np.abs(solution))
    )

    regularized = np.arange(free, total)
    assert system.log_det == pytest.approx(
        np.linalg.slogdet(matrix[np.ix_(regularized, regularized)])[1], abs=1.0e-7
    )

    ids_0, ids_1 = rng.permutation(keep)[:15], rng.permutation(keep)[:9]
    columns_0, columns_1 = system.columns_from(ids_0), system.columns_from(ids_1)

    identity = np.zeros((total, len(ids_0)))
    identity[ids_0, np.arange(len(ids_0))] = 1.0
    assert columns_0 == pytest.approx(system.forward_from(identity), abs=1.0e-10)

    inverse = np.zeros((total, total))
    inverse[np.ix_(keep, keep)] = np.linalg.inv(reduced)
    products = system.products_from(columns_0, columns_1, ids_0, ids_1)

    assert products == pytest.approx(columns_0.T @ columns_1, abs=1.0e-10)
    assert products == pytest.approx(
        inverse[np.ix_(ids_0, ids_1)], rel=1.0e-6, abs=1.0e-8
    )


def test__chain_system__matrix_which_is_not_positive_definite_raises():
    _, matrix, _ = _random_chain(bands=3, free=0, held=0)

    for value in (1.0e6, np.nan):
        with pytest.raises(np.linalg.LinAlgError):
            ChainSystem(
                curvature_matrix=-value * np.eye(36),
                regularization_matrix=np.zeros((36, 36)),
                ids_list=[12 * b + np.arange(12) for b in range(3)],
                free_ids=np.zeros(0, dtype=int),
                held_ids_list=[np.zeros(0, dtype=int)] * 3,
                flux_scales=np.ones(3),
                coefficient=1.0,
            )


def test__log_det_regularization__not_sparse_or_not_positive_definite(monkeypatch):
    kwargs = {
        "ids_list": [np.arange(6), 6 + np.arange(6)],
        "flux_scales": np.ones(2),
        "coefficient": 1.0,
    }

    with pytest.raises(np.linalg.LinAlgError):
        log_det_regularization_from(-10.0 * np.eye(12), **kwargs)

    monkeypatch.setattr(inversion_util, "SPARSE_LOG_DET_MAX_NNZ_PER_ROW", 3)

    assert log_det_regularization_from(np.ones((12, 12)), **kwargs) is None


def test__sum_over_datasets__does_not_change_the_matrices_of_the_inversions():
    key_list_list = [["a", "g"], ["a", "r"], ["a", "i"]]
    joint = _light_profile_joint(key_list_list)
    before = [np.array(i.curvature_matrix) for i in joint.inversion_list]
    (group,) = joint.group_inversion_list

    expected = np.zeros_like(group.curvature_matrix)

    for index, scale, matrix in zip(joint.param_index_list, [1.0, 0.8, 0.4], before):
        expected[np.ix_(index, index)] += scale**2.0 * matrix

    assert group.curvature_matrix == pytest.approx(expected, rel=1.0e-14)

    for inversion, matrix in zip(joint.inversion_list, before):
        assert np.array_equal(inversion.curvature_matrix, matrix)


def test__has_level_contrast():
    blocks = [(0, 2), (3, 2)]
    matrix = np.eye(5)
    matrix[0, 2] = matrix[2, 0] = 1.0

    assert not constant_mode.has_level_contrast(matrix, blocks)

    matrix[1, 4] = matrix[4, 1] = 1.0e-9

    assert constant_mode.has_level_contrast(matrix, blocks)


def test__log_det_spd_via_scipy():
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(20, 20))
    matrix = matrix @ matrix.T + np.eye(20)

    assert inversion_util.log_det_spd_via_scipy_from(matrix) == pytest.approx(
        np.linalg.slogdet(matrix)[1], rel=1.0e-12
    )

    for bad in (matrix - 1.0e3 * np.eye(20), np.nan * matrix):
        with pytest.raises(np.linalg.LinAlgError):
            inversion_util.log_det_spd_via_scipy_from(bad)


def _laplacian_from(strengths):
    """
    `H` of a mesh which is a line of pixels, whose links have the strengths given, as floats and exactly.
    """
    pixels = len(strengths) + 1
    exact = np.array([[Decimal(0)] * pixels] * pixels, dtype=object)

    for j, strength in enumerate(strengths):
        strength = Decimal(float(strength))
        exact[j, j] += strength
        exact[j + 1, j + 1] += strength
        exact[j, j + 1] -= strength
        exact[j + 1, j] -= strength

    return exact.astype(float), exact


@pytest.mark.parametrize("coefficient", [1.0e-6, 1.0e-2, 1.0e6])
def test__log_det_regularization__strengths_which_differ_between_bands(coefficient):
    """
    The pixel which is strongest in one band has almost no links in the other, so it does not determine the other's level.
    """
    strong = np.full(7, 1.0e4)
    strengths_list = [strong.copy(), strong.copy()]
    strengths_list[0][2:4] = 1.0e-15
    strengths_list[1][2:4] = 1.0e15
    pixels, scales = 8, [1.0, 1.7]

    with localcontext() as context:
        context.prec = 60

        values, exact = zip(*[_laplacian_from(s) for s in strengths_list])
        h = np.zeros((16, 16))
        matrix = np.array([[Decimal(0)] * 16] * 16, dtype=object)

        for b in range(2):
            ids = slice(b * pixels, (b + 1) * pixels)
            h[ids, ids] = values[b]
            matrix[ids, ids] += exact[b] * Decimal(scales[b]) ** 2

        for j in range(pixels):
            for k, l, sign in ((0, 0, 1), (8, 8, 1), (0, 8, -1), (8, 0, -1)):
                matrix[j + k, j + l] += sign * Decimal(coefficient)

        # The last pixel, whose links are strong in both bands, is removed.
        expected = float(
            _log_det_and_solution(matrix[:15, :15])[0]
        ) - 2 * pixels * np.sum(np.log(scales))

    log_det, rounding = log_det_regularization_from(
        regularization_matrix=h,
        ids_list=[np.arange(8), 8 + np.arange(8)],
        flux_scales=np.array(scales),
        coefficient=coefficient,
        row_sums=np.zeros(16),
        null_vector=np.ones(8),
    )

    assert abs(log_det - expected) < 10.0 * max(rounding, 1.0e-13)
    assert abs(log_det - expected) < 1.0e-6


@pytest.mark.parametrize("strength", [1.0e3, 1.0e9, 1.0e13])
def test__rounding__is_the_size_of_the_error(strength):
    """
    Half of the pixels of every band are linked to each other by `strength`, and to the rest of it weakly.
    """
    pixels, bands, coefficient = 10, 3, 1.0e-2
    strengths = np.array([1.0, 1.0, 1.0, 1.0e-3] + [strength] * 5)
    total = pixels * bands

    f = np.diag(np.tile([1.0e-2, 2.0, 1.0, 3.0, 0.5] * 2, bands))

    with localcontext() as context:
        context.prec = 60
        values, exact = _laplacian_from(strengths)
        h = np.kron(np.eye(bands), values)
        matrix = np.array([[Decimal(0)] * total] * total, dtype=object)

        for b in range(bands):
            ids = slice(b * pixels, (b + 1) * pixels)
            matrix[ids, ids] += exact

        for j in range(total):
            matrix[j, j] += Decimal(f[j, j])

        for j in range(total - pixels):
            k = j + pixels
            for row, column, sign in ((j, j, 1), (k, k, 1), (j, k, -1), (k, j, -1)):
                matrix[row, column] += sign * Decimal(coefficient)

        expected = float(_log_det_and_solution(matrix)[0])

    chain = ChainSystem(
        curvature_matrix=f,
        regularization_matrix=h,
        ids_list=[b * pixels + np.arange(pixels) for b in range(bands)],
        free_ids=np.zeros(0, dtype=int),
        held_ids_list=[np.zeros(0, dtype=int)] * bands,
        flux_scales=np.ones(bands),
        coefficient=coefficient,
    )
    error = abs(chain.log_det - expected)

    assert error < 10.0 * chain.rounding
    assert chain.rounding < 1.0e-14 * total * strength


@pytest.mark.parametrize("level_pixel", [3, 25, 40])
@pytest.mark.parametrize("coefficient", [1.0, 1.0e8 / 3.0, 3.3e9])
def test__log_det_regularization__common_level_of_two_bands(level_pixel, coefficient):
    """
    Only a weak zeroth-order term constrains the common level of two strongly coupled bands. The estimated error must see it,
    whichever pixel is replaced by the level: with 8 random signs per variable pixel 25 had an estimate of zero.
    """
    pixels, zeroth = 49, 1.1e-6
    strengths = np.linspace(1.0e4, 1.7e4, pixels - 1)
    strengths[level_pixel - 1 : level_pixel + 1] = 2.3e4

    with localcontext() as context:
        context.prec = 60

        values, exact = _laplacian_from(strengths)
        h = np.kron(np.eye(2), values + zeroth * np.eye(pixels))
        matrix = np.array([[Decimal(0)] * 2 * pixels] * 2 * pixels, dtype=object)
        matrix[:pixels, :pixels] = exact
        matrix[pixels:, pixels:] = exact

        for j in range(pixels):
            k = j + pixels
            matrix[j, j] += Decimal(zeroth) + Decimal(coefficient)
            matrix[k, k] += Decimal(zeroth) + Decimal(coefficient)
            matrix[j, k] -= Decimal(coefficient)
            matrix[k, j] -= Decimal(coefficient)

        expected = float(_log_det_and_solution(matrix)[0])

    log_det, rounding = log_det_regularization_from(
        regularization_matrix=h,
        ids_list=[np.arange(pixels), pixels + np.arange(pixels)],
        flux_scales=np.ones(2),
        coefficient=coefficient,
        row_sums=np.full(2 * pixels, zeroth),
    )

    assert abs(log_det - expected) < max(10.0 * rounding, 1.0e-9)
    assert abs(log_det - expected) < 1.0e-5
