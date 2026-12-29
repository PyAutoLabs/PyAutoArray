"""
The evidence terms of an inversion where a set of linear light profiles (e.g. an MGE) has a regularization and another
linear light profile has none, with and without a pixelization.

The terms are compared to a calculation from the mapping matrix and the reconstruction alone.
"""

import numpy as np
import pytest

import autoarray as aa

from test_autoarray.inversion.inversion.joint.test_joint import (
    POSITIVE_NEGATIVE,
    POSITIVE_ONLY,
    _func_list,
    _imaging,
    _jnp,
    _mapper,
    _mesh_grid,
)

COEFFICIENT = 1.5
ZEROTH = 0.7
WIDTHS = (0.2, 0.4, 0.8, 1.6)

MGE_REGULARIZATIONS = {
    "null_mode": lambda: aa.reg.Constant(coefficient=COEFFICIENT),
    "zeroth": lambda: aa.reg.ConstantZeroth(COEFFICIENT, ZEROTH),
}
PIXEL_REGULARIZATIONS = {
    "null_mode": lambda: aa.reg.Constant(coefficient=2.0),
    "kernel": lambda: aa.reg.MaternKernel(coefficient=2.0, scale=0.5, nu=0.5),
}


def _mge(dataset, scheme):
    mge = _func_list(dataset, widths=WIDTHS)
    mge.regularization = MGE_REGULARIZATIONS[scheme]()

    return mge


def _mge_regularization_matrix(scheme):
    """Every Gaussian is compared to the next one, plus the zeroth-order term."""
    matrix = np.zeros((len(WIDTHS), len(WIDTHS)))

    for i in range(len(WIDTHS) - 1):
        difference = np.zeros(len(WIDTHS))
        difference[i], difference[i + 1] = 1.0, -1.0
        matrix += COEFFICIENT**2.0 * np.outer(difference, difference)

    if scheme == "zeroth":
        matrix += ZEROTH**2.0 * np.eye(len(WIDTHS))

    return matrix


def _log_det(matrix):
    """The product of the eigenvalues, without that of a constant null mode."""
    eigenvalues = np.linalg.eigvalsh(matrix)

    return np.sum(np.log(eigenvalues[eigenvalues > 1.0e-7]))


def _linear_obj_list(
    dataset, order, mge_scheme, pixel_scheme=None, mesh_grid=None, xp=np
):
    linear_obj_dict = {
        "mge": lambda: _mge(dataset, mge_scheme),
        "light": lambda: _func_list(dataset, widths=(0.3,)),
        "pixels": lambda: _mapper(
            dataset,
            _mesh_grid(xp=xp) if mesh_grid is None else mesh_grid,
            PIXEL_REGULARIZATIONS[pixel_scheme](),
            xp=xp,
        ),
    }

    return [linear_obj_dict[name]() for name in order]


def _assert_terms(inversion, order, mge_scheme):
    s = np.asarray(inversion.reconstruction)

    assert np.all(np.isfinite(s))

    f_plus_h = np.array(inversion.curvature_matrix)
    term, log_det_h, ids, offset = 0.0, 0.0, [], 0

    for name, linear_obj in zip(order, inversion.linear_obj_list):
        block = slice(offset, offset + linear_obj.params)

        if name != "light":
            h = (
                _mge_regularization_matrix(mge_scheme)
                if name == "mge"
                else np.asarray(linear_obj.regularization_matrix)
            )
            f_plus_h[block, block] += h
            term += s[block] @ h @ s[block]
            log_det_h += _log_det(h)
            ids += range(offset, offset + linear_obj.params)

        offset += linear_obj.params

    assert float(inversion.regularization_term) == pytest.approx(term, rel=1.0e-6)
    assert float(inversion.log_det_regularization_matrix_term) == pytest.approx(
        log_det_h, abs=1.0e-5
    )
    assert float(inversion.log_det_curvature_reg_matrix_term) == pytest.approx(
        np.linalg.slogdet(f_plus_h[np.ix_(ids, ids)])[1], abs=1.0e-5
    )
    assert list(inversion.regularized_indices) == ids


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("settings", [POSITIVE_ONLY, POSITIVE_NEGATIVE])
@pytest.mark.parametrize("mge_scheme", list(MGE_REGULARIZATIONS))
@pytest.mark.parametrize(
    "order, pixel_scheme",
    [
        (("mge", "light"), None),
        (("light", "mge"), None),
        (("mge", "light", "pixels"), "null_mode"),
        (("light", "pixels", "mge"), "null_mode"),
        (("mge", "light", "pixels"), "kernel"),
    ],
)
def test__regularized_and_unregularized_light__evidence_terms(
    order, pixel_scheme, mge_scheme, settings, backend
):
    xp = np if backend == "numpy" else _jnp()
    dataset = _imaging(seed=1)

    inversion = aa.Inversion(
        dataset=dataset,
        linear_obj_list=_linear_obj_list(
            dataset, order, mge_scheme, pixel_scheme, xp=xp
        ),
        settings=settings,
        xp=xp,
    )

    _assert_terms(inversion, order=order, mge_scheme=mge_scheme)


@pytest.mark.parametrize("mge_scheme", list(MGE_REGULARIZATIONS))
def test__regularized_and_unregularized_light__coupled_joint_inversion(mge_scheme):
    """The coupling only changes the terms of the pixelizations, here not at all: its coefficient is negligible."""
    order = ("mge", "light", "pixels")
    mesh_grid = _mesh_grid()

    inversion_list = [
        aa.Inversion(
            dataset=dataset,
            linear_obj_list=_linear_obj_list(
                dataset, order, mge_scheme, "kernel", mesh_grid=mesh_grid
            ),
            settings=POSITIVE_NEGATIVE,
        )
        for dataset in (_imaging(seed=1), _imaging(seed=2))
    ]
    joint = aa.JointInversion(
        inversion_list,
        aa.JointSolvePlan(
            key_list_list=[["m0", "l0", "p0"], ["m1", "l1", "p1"]],
            representative_index_dict={
                f"{key}{index}": index for index in (0, 1) for key in "mlp"
            },
            coupling_list=[aa.JointCoupling(["p0", "p1"])],
        ),
        cross_regularization_list=[aa.reg.ColourDifference(1.0e-10, (1.0, 1.0))],
    )

    for term in (
        "regularization_term",
        "log_det_curvature_reg_matrix_term",
        "log_det_regularization_matrix_term",
    ):
        assert getattr(joint, term) == pytest.approx(
            sum(getattr(inversion, term) for inversion in inversion_list), abs=1.0e-4
        )
