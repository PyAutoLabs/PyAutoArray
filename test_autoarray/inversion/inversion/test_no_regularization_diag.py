"""
The small value added to the diagonal of the curvature matrix for linear objects without regularization, for example the
Gaussians of a multi-Gaussian expansion. It is a fraction of the matrix, so a fit does not depend on the units of the
data (electrons per second, counts, ...).
"""

import numpy as np
import pytest

import autoarray as aa
from autoarray.inversion.inversion import inversion_util

PIXEL_SCALE = 0.2
FRACTION = 1.0e-11
SCALE_LIST = [1.0e-7, 1.0e-4, 1.0e4]

FORMALISMS = [
    "mapping",
    "sparse",
    "sparse_numba",
    "interferometer_mapping",
    "interferometer_sparse",
]


def _xp(backend):
    return np if backend == "numpy" else pytest.importorskip("jax.numpy")


def _gaussians(grid, widths):
    r2 = np.sum(np.asarray(grid.array) ** 2, axis=1)
    return np.stack([np.exp(-0.5 * r2 / width**2) for width in widths], axis=1)


def _mask():
    return aa.Mask2D.circular(
        shape_native=(17, 17), radius=1.2, pixel_scales=PIXEL_SCALE
    )


def _dataset(formalism, scale):
    """
    A dataset whose data and noise are both multiplied by `scale`, as if it were in other units.
    """
    rng = np.random.default_rng(0)

    if formalism.startswith("interferometer"):
        mask = _mask()
        uv_wavelengths = rng.normal(0.0, 1.0e5, size=(60, 2))
        image = aa.Array2D(
            values=_gaussians(aa.Grid2D.from_mask(mask), [0.3, 0.6])
            @ np.array([2.0, 3.0]),
            mask=mask,
        )
        visibilities = aa.TransformerDFT(
            uv_wavelengths=uv_wavelengths, real_space_mask=mask
        ).visibilities_from(image=image)
        noise = rng.normal(0.0, 0.1, size=(60, 2)) @ np.array([1.0, 1.0j])

        dataset = aa.Interferometer(
            data=aa.Visibilities(scale * (np.asarray(visibilities.array) + noise)),
            noise_map=aa.VisibilitiesNoiseMap(np.full(60, scale * (0.1 + 0.1j))),
            uv_wavelengths=uv_wavelengths,
            real_space_mask=mask,
            transformer_class=aa.TransformerDFT,
        )

        if formalism == "interferometer_sparse":
            dataset = dataset.apply_sparse_operator()

        return dataset

    grid = aa.Grid2D.uniform(shape_native=(17, 17), pixel_scales=PIXEL_SCALE)
    noise_map = 0.1 * rng.uniform(0.8, 1.2, size=17 * 17)
    data = _gaussians(grid, [0.3, 0.6]) @ np.array([2.0, 3.0])

    dataset = aa.Imaging(
        data=aa.Array2D.no_mask(
            values=scale * (data + rng.normal(0.0, noise_map)),
            shape_native=(17, 17),
            pixel_scales=PIXEL_SCALE,
        ),
        noise_map=aa.Array2D.no_mask(
            values=scale * noise_map, shape_native=(17, 17), pixel_scales=PIXEL_SCALE
        ),
        psf=aa.Convolver.from_gaussian(
            shape_native=(3, 3), pixel_scales=PIXEL_SCALE, sigma=0.15, normalize=True
        ),
    ).apply_mask(mask=_mask())

    if formalism == "sparse":
        pytest.importorskip("jax")
        return dataset.apply_sparse_operator()

    if formalism == "sparse_numba":
        pytest.importorskip("numba")
        return dataset.apply_sparse_operator_cpu()

    return dataset


def _func_list(dataset, widths):
    grid = aa.Grid2D.from_mask(mask=dataset.grids.lp.mask)
    mapping_matrix = _gaussians(grid, widths)

    return aa.m.MockLinearObjFuncList(
        parameters=len(widths),
        grid=grid,
        mapping_matrix=mapping_matrix,
        operated_mapping_matrix_override=(
            mapping_matrix if isinstance(dataset, aa.Imaging) else None
        ),
    )


def _mapper(dataset, scale):
    axis = np.linspace(-1.1, 1.1, 5)
    lattice = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    lattice += np.random.default_rng(1).normal(0.0, 0.05, lattice.shape)

    interpolator = aa.mesh.Delaunay(pixels=25, zeroed_pixels=0).interpolator_from(
        source_plane_data_grid=aa.Grid2D.from_mask(
            mask=dataset.grids.lp.mask, over_sample_size=2
        ),
        source_plane_mesh_grid=aa.Grid2DIrregular(values=lattice),
        adapt_data=None,
        relocate_mesh_grid=False,
    )

    # The curvature matrix goes as one over the scale squared, and so must the regularization matrix.
    return aa.Mapper(
        interpolator=interpolator,
        regularization=aa.reg.Constant(coefficient=2.0 / scale),
    )


# The same Gaussian twice, so that the curvature matrix is singular without the value.
WIDTHS = (0.05, 0.1, 0.3, 0.3, 0.6, 0.9)


def _inversion(
    formalism, scale, positive_only=False, with_mapper=False, xp=np, **settings
):
    dataset = _dataset(formalism, scale)

    linear_obj_list = [_func_list(dataset, WIDTHS)]

    if with_mapper:
        linear_obj_list.append(_mapper(dataset, scale))

    return aa.Inversion(
        dataset=dataset,
        linear_obj_list=linear_obj_list,
        settings=aa.Settings(
            use_positive_only_solver=positive_only,
            use_edge_zeroed_pixels=False,
            **settings,
        ),
        xp=xp,
    )


def _model(inversion):
    return np.asarray(inversion.mapped_reconstructed_operated_data.array)


def _assert_same_in_other_units(formalism, scale, **kwargs):
    expected = _inversion(formalism, 1.0, **kwargs)
    inversion = _inversion(formalism, scale, **kwargs)

    assert np.asarray(inversion.curvature_matrix) * scale**2.0 == pytest.approx(
        np.asarray(expected.curvature_matrix), rel=1.0e-10
    )

    model = _model(expected)

    assert np.max(np.abs(_model(inversion) / scale - model)) < 1.0e-5 * np.max(
        np.abs(model)
    )


@pytest.mark.parametrize("scale", SCALE_LIST)
@pytest.mark.parametrize("positive_only", [True, False])
@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__fit_does_not_depend_on_the_units_of_the_data(backend, positive_only, scale):
    _assert_same_in_other_units(
        "mapping", scale, positive_only=positive_only, xp=_xp(backend)
    )


@pytest.mark.parametrize("scale", SCALE_LIST)
@pytest.mark.parametrize("formalism", FORMALISMS)
def test__fit_does_not_depend_on_the_units_of_the_data__every_formalism(
    formalism, scale
):
    _assert_same_in_other_units(formalism, scale, with_mapper=True)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__value_is_a_fraction_of_the_largest_entry_without_regularization(backend):
    xp = _xp(backend)
    settings = aa.Settings(no_regularization_add_to_curvature_diag_fraction=0.1)

    # The 100 is of a regularized parameter, so it does not matter.
    curvature_matrix = xp.asarray(np.diag([2.0, 0.0, 100.0]))

    value = inversion_util.no_regularization_diag_value_from(
        curvature_matrix=curvature_matrix,
        no_regularization_index_list=[0, 1],
        settings=settings,
        xp=xp,
    )

    assert float(value) == pytest.approx(0.2, rel=1.0e-12)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__value_is_positive_if_the_data_have_no_information(backend):
    xp = _xp(backend)

    value = inversion_util.no_regularization_diag_value_from(
        curvature_matrix=xp.zeros((3, 3)),
        no_regularization_index_list=[0, 1],
        settings=aa.Settings(),
        xp=xp,
    )

    assert float(value) > 0.0


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__solution_is_zero_if_the_data_have_no_information(backend):
    xp = _xp(backend)

    def solution_from(data_vector):
        return inversion_util.reconstruction_positive_only_from(
            data_vector=data_vector,
            curvature_reg_matrix=xp.eye(3)
            * inversion_util.NO_REGULARIZATION_DIAG_VALUE_WITHOUT_DATA,
            preconditioning="raw",
            xp=xp,
        )

    assert np.all(np.asarray(solution_from(xp.zeros(3))) == 0.0)

    if backend == "jax":
        import jax

        gradient = jax.grad(lambda q: xp.sum(solution_from(q)))(xp.zeros(3))
        assert np.all(np.isfinite(gradient))

        # A failed fit is not hidden.
        assert not np.any(np.isfinite(solution_from(xp.full(3, np.nan))))


def test__only_parameters_without_regularization_are_changed():
    inversion = _inversion("mapping", 1.0, with_mapper=True)

    operated = np.asarray(inversion.operated_mapping_matrix)
    weighted = operated / np.asarray(inversion.noise_map.array)[:, None]
    curvature_matrix = weighted.T @ weighted

    n = len(WIDTHS)
    difference = np.asarray(inversion.curvature_matrix) - curvature_matrix
    value = FRACTION * np.max(np.diag(curvature_matrix)[:n])

    assert np.diag(difference)[:n] == pytest.approx(value, rel=1.0e-3)
    assert np.max(np.abs(np.diag(difference)[n:])) < 1.0e-3 * value


@pytest.mark.parametrize("formalism", FORMALISMS)
def test__a_fixed_value_can_still_be_given(formalism):
    kwargs = dict(formalism=formalism, scale=1.0, with_mapper=True)

    difference = np.asarray(
        _inversion(
            **kwargs, no_regularization_add_to_curvature_diag_value=0.5
        ).curvature_matrix
    ) - np.asarray(
        _inversion(
            **kwargs, no_regularization_add_to_curvature_diag_value=0.0
        ).curvature_matrix
    )

    expected = np.zeros(len(difference))
    expected[: len(WIDTHS)] = 0.5

    assert difference == pytest.approx(np.diag(expected), abs=1.0e-8)


def _joint(scale_list, xp=np, joint_settings=None, **settings):
    """
    A joint fit of datasets which have the same Gaussians. Their units are given by `scale_list`.
    """
    inversion_list = []

    for scale in scale_list:
        dataset = _dataset("mapping", scale)
        inversion_list.append(
            aa.Inversion(
                dataset=dataset,
                linear_obj_list=[_func_list(dataset, [width]) for width in WIDTHS],
                settings=aa.Settings(use_positive_only_solver=False, **settings),
                xp=xp,
            )
        )

    key_list = [f"{index}" for index in range(len(WIDTHS))]

    return aa.JointInversion(
        inversion_list,
        aa.JointSolvePlan(
            key_list_list=[key_list] * len(scale_list),
            representative_index_dict=dict.fromkeys(key_list, 0),
        ),
        settings=joint_settings,
        xp=xp,
    )


@pytest.mark.parametrize("scale", SCALE_LIST)
@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__joint__fit_does_not_depend_on_the_units_of_the_data(backend, scale):
    xp = _xp(backend)

    expected, joint = (
        _joint([value, value], xp=xp).group_inversion_list[0] for value in (1.0, scale)
    )

    assert np.asarray(joint.curvature_matrix) * scale**2.0 == pytest.approx(
        np.asarray(expected.curvature_matrix), rel=1.0e-10
    )

    # A single inversion of both datasets, whose noise is that of the one divided by the square root of two.
    single = _inversion("mapping", 1.0)

    assert np.asarray(expected.curvature_matrix) == pytest.approx(
        2.0 * np.asarray(single.curvature_matrix), rel=1.0e-12
    )


@pytest.mark.parametrize("joint_settings", [None, aa.Settings()])
def test__joint__a_fixed_value_is_added_once(joint_settings):
    with_value, without = (
        _joint(
            [1.0, 1.0],
            joint_settings=joint_settings,
            no_regularization_add_to_curvature_diag_value=value,
        ).group_inversion_list[0]
        for value in (0.5, 0.0)
    )

    assert with_value.curvature_matrix - without.curvature_matrix == pytest.approx(
        0.5 * np.eye(len(WIDTHS)), abs=1.0e-8
    )


def _joint_of_bright_and_faint(amplitude, **settings):
    dataset = _dataset("mapping", 1.0)
    grid = aa.Grid2D.from_mask(mask=dataset.grids.lp.mask)

    mapping_matrix = _gaussians(grid, [0.6, 0.3]) * np.array([1.0, amplitude])

    inversion = aa.Inversion(
        dataset=dataset,
        linear_obj_list=[
            aa.m.MockLinearObjFuncList(
                parameters=1,
                grid=grid,
                mapping_matrix=mapping_matrix[:, [index]],
                operated_mapping_matrix_override=mapping_matrix[:, [index]],
            )
            for index in range(2)
        ],
        settings=aa.Settings(use_positive_only_solver=False, **settings),
    )

    return aa.JointInversion(
        [inversion],
        aa.JointSolvePlan(
            key_list_list=[["bright", "faint"]],
            representative_index_dict={"bright": 0, "faint": 0},
        ),
    )


@pytest.mark.parametrize(
    "settings",
    [
        {},
        dict(no_regularization_add_to_curvature_diag_fraction=0.0),
        dict(no_regularization_add_to_curvature_diag_value=0.0),
        dict(no_regularization_add_to_curvature_diag_value=1.0e-3),
    ],
)
def test__joint__key_without_signal_raises_but_not_a_faint_one(settings):
    """
    The value on the diagonal of a parameter which the data do not constrain is told apart from a faint signal.
    """
    amplitude = 1.0e-10 if len(settings) == 0 else 1.0e-3

    assert (
        len(_joint_of_bright_and_faint(amplitude, **settings).group_inversion_list) == 1
    )

    with pytest.raises(aa.exc.InversionException, match="'faint'.*not constrained"):
        _joint_of_bright_and_faint(0.0, **settings).group_inversion_list


def test__settings__pickled_before_the_fraction_was_added():
    settings = aa.Settings(no_regularization_add_to_curvature_diag_value=0.5)
    del settings.__dict__["_no_regularization_add_to_curvature_diag_fraction"]

    assert settings.no_regularization_add_to_curvature_diag_value == 0.5
    assert settings.no_regularization_add_to_curvature_diag_fraction == FRACTION


def test__settings__fraction_defaults_to_the_packaged_value():
    import yaml
    from pathlib import Path

    # The test config does not have the key, like the configuration of a workspace made before it was added.
    assert aa.Settings().no_regularization_add_to_curvature_diag_fraction == FRACTION
    assert aa.Settings().no_regularization_add_to_curvature_diag_value is None

    packaged = Path(aa.__file__).parent / "config" / "general.yaml"
    inversion = yaml.safe_load(packaged.read_text())["inversion"]

    assert (
        float(inversion["no_regularization_add_to_curvature_diag_fraction"]) == FRACTION
    )
