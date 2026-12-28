import itertools

import numpy as np
import pytest

import autoarray as aa
from autoarray import exc
from autoarray.fit import fit_util
from autoarray.inversion.inversion.imaging.mapping import InversionImagingMapping
from autoarray.inversion.inversion.imaging.sparse import InversionImagingSparse
from autoarray.inversion.inversion.imaging_numba.sparse import (
    InversionImagingSparseNumba,
)
from autoarray.inversion.inversion.interferometer.matrix_free import (
    InversionInterferometerMatrixFree,
)
from autoarray.inversion.inversion.interferometer_numba.sparse import (
    InversionInterferometerSparseNumba,
)
from autoarray.inversion.inversion.joint import group as joint_group
from autoarray.inversion.inversion.joint import plan as joint_plan

PIXEL_SCALE = 0.2

POSITIVE_ONLY = aa.Settings(use_positive_only_solver=True, use_edge_zeroed_pixels=True)
POSITIVE_NEGATIVE = aa.Settings(use_positive_only_solver=False)

TERMS = (
    "regularization_term",
    "log_det_curvature_reg_matrix_term",
    "log_det_regularization_matrix_term",
)


# ===================================================================
# Datasets and linear objects
# ===================================================================


def _jnp():
    return pytest.importorskip("jax.numpy")


def _mask(radius=1.2):
    return aa.Mask2D.circular(
        shape_native=(17, 17), radius=radius, pixel_scales=PIXEL_SCALE
    )


def _source(grid):
    y, x = np.asarray(grid.array).T
    return 3.0 * np.exp(-0.5 * ((y - 0.2) ** 2 + (x + 0.1) ** 2) / 0.4**2)


def _imaging(seed=0, radius=1.2, noise=0.1, sigma=0.15):
    """
    An imaging dataset whose data, noise map, PSF and mask differ from one `seed` / input to the next.
    """
    rng = np.random.default_rng(seed)

    grid = aa.Grid2D.uniform(shape_native=(17, 17), pixel_scales=PIXEL_SCALE)

    psf = aa.Convolver.from_gaussian(
        shape_native=(3, 3), pixel_scales=PIXEL_SCALE, sigma=sigma, normalize=True
    )

    noise_map = noise * rng.uniform(0.8, 1.2, size=17 * 17)

    dataset = aa.Imaging(
        data=aa.Array2D.no_mask(
            values=_source(grid) + rng.normal(0.0, noise_map),
            shape_native=(17, 17),
            pixel_scales=PIXEL_SCALE,
        ),
        noise_map=aa.Array2D.no_mask(
            values=noise_map, shape_native=(17, 17), pixel_scales=PIXEL_SCALE
        ),
        psf=psf,
    )

    return dataset.apply_mask(mask=_mask(radius=radius))


def _interferometer(seed=0, transformer_class=aa.TransformerDFT):
    rng = np.random.default_rng(seed)

    mask = _mask()
    uv_wavelengths = rng.normal(0.0, 1.0e5, size=(60, 2))
    noise = np.full(60, 0.5)

    visibilities = transformer_class(
        uv_wavelengths=uv_wavelengths, real_space_mask=mask
    ).visibilities_from(
        image=aa.Array2D(values=_source(aa.Grid2D.from_mask(mask)), mask=mask)
    )

    return aa.Interferometer(
        data=aa.Visibilities(
            np.asarray(visibilities.array)
            + rng.normal(0.0, noise)
            + 1j * rng.normal(0.0, noise)
        ),
        noise_map=aa.VisibilitiesNoiseMap(noise + 1j * noise),
        uv_wavelengths=uv_wavelengths,
        real_space_mask=mask,
        transformer_class=transformer_class,
    )


def _mesh_grid(seed=1, xp=np):
    """
    A jittered lattice of 25 vertices covering the mask. Inside `jax.jit` a Delaunay mesh must be a JAX array.
    """
    rng = np.random.default_rng(seed)
    axis = np.linspace(-1.1, 1.1, 5)
    lattice = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)

    return aa.Grid2DIrregular(
        values=xp.asarray(lattice + rng.normal(0.0, 0.05, lattice.shape))
    )


def _mapper(
    dataset,
    mesh_grid,
    regularization=None,
    offset=(0.0, 0.0),
    zeroed_pixels=3,
    xp=np,
):
    grid = aa.Grid2D.from_mask(mask=dataset.grids.lp.mask, over_sample_size=2)

    if offset != (0.0, 0.0):
        grid = grid.subtracted_from(offset=offset)

    interpolator = aa.mesh.Delaunay(
        pixels=25, zeroed_pixels=zeroed_pixels
    ).interpolator_from(
        source_plane_data_grid=grid,
        source_plane_mesh_grid=mesh_grid,
        adapt_data=aa.Array2D(
            values=_source(aa.Grid2D.from_mask(dataset.grids.lp.mask)),
            mask=dataset.grids.lp.mask,
        ),
        xp=xp,
        relocate_mesh_grid=False,
    )

    return aa.Mapper(
        interpolator=interpolator,
        regularization=regularization or aa.reg.Constant(coefficient=2.0),
        xp=xp,
    )


def _func_list(dataset, widths=(0.3, 0.8), amplitude=1.0):
    """
    Linear Gaussians. Imaging takes an operated mapping matrix in place of convolving them, as for linear light
    profiles; an interferometer inversion transforms the images itself.
    """
    grid = aa.Grid2D.from_mask(mask=dataset.grids.lp.mask)
    r2 = np.sum(np.asarray(grid.array) ** 2, axis=1)

    mapping_matrix = amplitude * np.stack(
        [np.exp(-0.5 * r2 / width**2) for width in widths], axis=1
    )

    return aa.m.MockLinearObjFuncList(
        parameters=len(widths),
        grid=grid,
        mapping_matrix=mapping_matrix,
        operated_mapping_matrix_override=(
            mapping_matrix if isinstance(dataset, aa.Imaging) else None
        ),
    )


def _plan(key_list_list):
    representative_index_dict = {}

    for index, key_list in enumerate(key_list_list):
        for key in key_list:
            representative_index_dict.setdefault(key, index)

    return aa.JointSolvePlan(
        key_list_list=key_list_list,
        representative_index_dict=representative_index_dict,
    )


# ===================================================================
# Comparisons
# ===================================================================


def _chi_squared(dataset, model):
    residual = np.asarray(dataset.data.array) - np.asarray(model.array)
    noise = np.asarray(dataset.noise_map.array)

    if np.iscomplexobj(residual):
        return np.sum((residual.real / noise.real) ** 2) + np.sum(
            (residual.imag / noise.imag) ** 2
        )

    return np.sum((residual / noise) ** 2)


def _noise_normalization(dataset):
    noise = np.asarray(dataset.noise_map.array)

    if np.iscomplexobj(noise):
        noise = np.concatenate([noise.real, noise.imag])

    return np.sum(np.log(2.0 * np.pi * noise**2))


def _log_evidence(inversion, dataset_list, model_list):
    return fit_util.log_evidence_from(
        chi_squared=sum(map(_chi_squared, dataset_list, model_list)),
        regularization_term=inversion.regularization_term,
        log_curvature_regularization_term=inversion.log_det_curvature_reg_matrix_term,
        log_regularization_term=inversion.log_det_regularization_matrix_term,
        noise_normalization=sum(map(_noise_normalization, dataset_list)),
    )


def _single_evidence(inversion, dataset):
    return _log_evidence(
        inversion, [dataset], [inversion.mapped_reconstructed_operated_data]
    )


def _joint_evidence(joint, dataset_list):
    return _log_evidence(
        joint, dataset_list, joint.mapped_reconstructed_operated_data_list
    )


def _assert_close(value, expected, rel):
    """
    Agreement relative to the largest expected value, so entries near zero are held to the scale of the array.
    """
    value, expected = np.asarray(value), np.asarray(expected)

    assert value.shape == expected.shape
    assert np.max(np.abs(value - expected)) <= rel * np.max(np.abs(expected))


def _assert_parity(joint, inversion, dataset, rel):
    _assert_close(joint.reconstruction, inversion.reconstruction, rel)

    for term in TERMS:
        _assert_close(getattr(joint, term), getattr(inversion, term), rel)

    view = joint.inversion_view_list[0]

    _assert_close(
        view.mapped_reconstructed_operated_data.array,
        inversion.mapped_reconstructed_operated_data.array,
        rel,
    )
    _assert_close(
        view.mapped_reconstructed_data.array,
        inversion.mapped_reconstructed_data.array,
        rel,
    )
    _assert_close(
        _joint_evidence(joint, [dataset]), _single_evidence(inversion, dataset), rel
    )


# ===================================================================
# 1. One dataset
# ===================================================================


def _child(formalism, regularization, settings, with_func_list=False, xp=np):
    """
    The inversion of one dataset by a given formalism, and that dataset.
    """
    if formalism.startswith("interferometer"):
        dataset = _interferometer()
        cls = None

        if formalism == "interferometer_sparse":
            dataset = dataset.apply_sparse_operator()
        elif formalism == "interferometer_mapping":
            pass
    else:
        dataset = _imaging()
        cls = InversionImagingMapping

        if formalism == "sparse":
            pytest.importorskip("jax")
            dataset = dataset.apply_sparse_operator()
            cls = InversionImagingSparse
        elif formalism == "sparse_numba":
            pytest.importorskip("numba")
            dataset = dataset.apply_sparse_operator_cpu()
            cls = InversionImagingSparseNumba

    linear_obj_list = [_mapper(dataset, _mesh_grid(), regularization, xp=xp)]

    if with_func_list:
        linear_obj_list = [_func_list(dataset)] + linear_obj_list

    inversion = aa.Inversion(
        dataset=dataset, linear_obj_list=linear_obj_list, settings=settings, xp=xp
    )

    if cls is not None:
        assert type(inversion) is cls

    return inversion, dataset


FORMALISMS = (
    "mapping",
    "sparse",
    "sparse_numba",
    "interferometer_mapping",
    "interferometer_sparse",
)

REGULARIZATIONS = {
    "constant": aa.reg.Constant(coefficient=2.0),
    "adapt_split": aa.reg.AdaptSplit(
        inner_coefficient=0.5, outer_coefficient=5.0, signal_scale=0.7
    ),
}


@pytest.mark.parametrize("with_func_list", [False, True])
@pytest.mark.parametrize("settings", [POSITIVE_ONLY, POSITIVE_NEGATIVE])
@pytest.mark.parametrize("regularization", REGULARIZATIONS)
@pytest.mark.parametrize("formalism", FORMALISMS)
def test__one_dataset__equals_its_inversion(
    formalism, regularization, settings, with_func_list
):
    inversion, dataset = _child(
        formalism, REGULARIZATIONS[regularization], settings, with_func_list
    )
    keys = ["light", "source"] if with_func_list else ["source"]

    joint = aa.JointInversion(inversion_list=[inversion], plan=_plan([keys]))

    _assert_parity(joint, inversion, dataset, rel=1.0e-10)


@pytest.mark.parametrize("with_func_list", [False, True])
@pytest.mark.parametrize("settings", [POSITIVE_ONLY, POSITIVE_NEGATIVE])
@pytest.mark.parametrize("formalism", ["mapping", "sparse", "interferometer_sparse"])
def test__one_dataset__jax__equals_its_inversion(formalism, settings, with_func_list):
    jnp = _jnp()

    inversion, dataset = _child(
        formalism, REGULARIZATIONS["constant"], settings, with_func_list, xp=jnp
    )
    keys = ["light", "source"] if with_func_list else ["source"]

    joint = aa.JointInversion(inversion_list=[inversion], plan=_plan([keys]), xp=jnp)

    _assert_parity(joint, inversion, dataset, rel=1.0e-8)


def test__one_dataset__fast_factor_path_is_used(monkeypatch):
    """
    The log determinant of a positive-only group is read off the solver's own factor, as for a single inversion.
    """
    from autoarray.inversion.inversion import inversion_util

    calls = []
    original = inversion_util.log_det_from_passive_cholesky_from

    monkeypatch.setattr(
        inversion_util,
        "log_det_from_passive_cholesky_from",
        lambda **kwargs: calls.append(1) or original(**kwargs),
    )

    dataset = _imaging()
    inversion = aa.Inversion(
        dataset=dataset,
        linear_obj_list=[_mapper(dataset, _mesh_grid(), zeroed_pixels=0)],
        settings=POSITIVE_ONLY,
    )

    joint = aa.JointInversion(inversion_list=[inversion], plan=_plan([["source"]]))
    joint.log_det_curvature_reg_matrix_term

    assert len(calls) == 1


# ===================================================================
# 2. Summed datasets
# ===================================================================


class _Stacked(InversionImagingMapping):
    """
    One mapping inversion of the data of many: their operated mapping matrices stacked row-wise.
    """

    def __init__(
        self, inversion_list, linear_obj_list, settings, matrix_list=None, xp=np
    ):
        def stacked(name):
            values = np.concatenate(
                [np.asarray(getattr(inv, name).array) for inv in inversion_list]
            )
            return aa.Array2D.no_mask(
                values=values, shape_native=(len(values), 1), pixel_scales=1.0
            )

        super().__init__(
            dataset=aa.DatasetInterface(
                data=stacked("data"), noise_map=stacked("noise_map")
            ),
            linear_obj_list=linear_obj_list,
            settings=settings,
            xp=xp,
        )

        self._operated_mapping_matrix_list = matrix_list or [
            np.vstack(matrices)
            for matrices in zip(
                *[inv.operated_mapping_matrix_list for inv in inversion_list]
            )
        ]

    @property
    def operated_mapping_matrix_list(self):
        return self._operated_mapping_matrix_list


OFFSETS = [(0.0, 0.0), (0.03, -0.05), (-0.07, 0.02)]


def _summed(settings, with_func_list=False, xp=np, regularization_list=None):
    """
    Three exposures with their own data, noise, PSF, mask and pixel offset, on one mesh.
    """
    mesh_grid = _mesh_grid(xp=xp)

    dataset_list = [
        _imaging(seed=0, radius=1.2, noise=0.1, sigma=0.10),
        _imaging(seed=1, radius=1.0, noise=0.2, sigma=0.15),
        _imaging(seed=2, radius=1.3, noise=0.15, sigma=0.25),
    ]

    inversion_list = []

    for index, (dataset, offset) in enumerate(zip(dataset_list, OFFSETS)):
        linear_obj_list = [
            _mapper(
                dataset,
                mesh_grid,
                regularization_list[index] if regularization_list else None,
                offset=offset,
                xp=xp,
            )
        ]

        if with_func_list:
            linear_obj_list = [_func_list(dataset)] + linear_obj_list

        inversion_list.append(
            aa.Inversion(
                dataset=dataset,
                linear_obj_list=linear_obj_list,
                settings=settings,
                xp=xp,
            )
        )

    return dataset_list, inversion_list


@pytest.mark.parametrize("with_func_list", [False, True])
@pytest.mark.parametrize("settings", [POSITIVE_ONLY, POSITIVE_NEGATIVE])
@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__summed__equals_one_inversion_of_the_stacked_data(
    backend, settings, with_func_list
):
    xp, rel = (np, 1.0e-10) if backend == "numpy" else (_jnp(), 1.0e-8)

    dataset_list, inversion_list = _summed(settings, with_func_list, xp=xp)
    _, numpy_list = _summed(settings, with_func_list)

    stacked = _Stacked(
        inversion_list=numpy_list,
        linear_obj_list=numpy_list[0].linear_obj_list,
        settings=settings,
    )

    keys = ["light", "source"] if with_func_list else ["source"]
    plan = _plan([keys] * 3)

    assert [route.name for route in plan.route_list] == ["summed"]

    joint = aa.JointInversion(inversion_list=inversion_list, plan=plan, xp=xp)

    _assert_close(joint.reconstruction, stacked.reconstruction, rel)

    for term in TERMS:
        _assert_close(getattr(joint, term), getattr(stacked, term), rel)

    model = np.concatenate(
        [
            np.asarray(model.array)
            for model in joint.mapped_reconstructed_operated_data_list
        ]
    )
    _assert_close(model, stacked.operated_mapping_matrix @ stacked.reconstruction, rel)

    evidence = _log_evidence(
        stacked,
        [stacked.dataset],
        [
            aa.Array2D.no_mask(
                values=stacked.operated_mapping_matrix @ stacked.reconstruction,
                shape_native=(len(model), 1),
                pixel_scales=1.0,
            )
        ],
    )
    _assert_close(_joint_evidence(joint, dataset_list), evidence, rel)


def test__summed__regularization_is_the_representative_not_the_sum():
    regularization_list = [
        aa.reg.Constant(coefficient=coefficient) for coefficient in (1.0, 2.0, 3.0)
    ]
    _, inversion_list = _summed(
        POSITIVE_NEGATIVE, regularization_list=regularization_list
    )

    joint = aa.JointInversion(
        inversion_list=inversion_list,
        plan=aa.JointSolvePlan(
            key_list_list=[["source"]] * 3, representative_index_dict={"source": 1}
        ),
    )

    assert joint.group_inversion_list[0].regularization_matrix == pytest.approx(
        inversion_list[1].regularization_matrix, rel=0.0, abs=0.0
    )


def test__summed__inputs_are_not_modified():
    _, inversion_list = _summed(POSITIVE_ONLY, with_func_list=True)
    before = [np.array(inversion.curvature_matrix) for inversion in inversion_list]

    joint = aa.JointInversion(
        inversion_list=inversion_list, plan=_plan([["light", "source"]] * 3)
    )
    joint.reconstruction

    for inversion, curvature_matrix in zip(inversion_list, before):
        assert (inversion.curvature_matrix == curvature_matrix).all()


def test__one_dataset__joint_floor_does_not_modify_its_inversion():
    """
    With one dataset the combined matrix is the inversion's own cached array until the floor is changed.
    """
    settings = aa.Settings(
        use_positive_only_solver=False,
        no_regularization_add_to_curvature_diag_value=0.1,
    )
    inversion, _ = _child(
        "mapping", REGULARIZATIONS["constant"], settings, with_func_list=True
    )
    before = np.array(inversion.curvature_matrix)

    joint = aa.JointInversion(
        [inversion],
        _plan([["light", "source"]]),
        settings=aa.Settings(
            use_positive_only_solver=False,
            no_regularization_add_to_curvature_diag_value=0.5,
        ),
    )

    difference = np.diag(joint.group_inversion_list[0].curvature_matrix - before)

    assert difference[:2] == pytest.approx(0.4)
    assert (difference[2:] == 0.0).all()
    assert (inversion.curvature_matrix == before).all()


# ===================================================================
# 3. Independent datasets
# ===================================================================


BANDS = [["g"], ["r"], ["i"]]


@pytest.mark.parametrize("settings", [POSITIVE_ONLY, POSITIVE_NEGATIVE])
@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__independent__equals_the_sum_of_single_inversions(backend, settings):
    xp, rel = (np, 1.0e-10) if backend == "numpy" else (_jnp(), 1.0e-8)

    dataset_list, inversion_list = _summed(settings, xp=xp)

    plan = _plan(BANDS)

    assert [route.name for route in plan.route_list] == ["independent"] * 3

    joint = aa.JointInversion(inversion_list=inversion_list, plan=plan, xp=xp)

    for term in TERMS:
        _assert_close(
            getattr(joint, term),
            sum(getattr(inversion, term) for inversion in inversion_list),
            rel,
        )

    for reconstruction, inversion in zip(joint.reconstruction_list, inversion_list):
        _assert_close(reconstruction, inversion.reconstruction, rel)

    _assert_close(
        _joint_evidence(joint, dataset_list),
        sum(map(_single_evidence, inversion_list, dataset_list)),
        rel,
    )


@pytest.mark.parametrize(
    "regularization_list",
    [
        [aa.reg.Constant(coefficient=value) for value in (1.0, 5.0, 20.0)],
        # Zeroth-order terms, so the row sums of the bands' matrices differ too, at a coefficient where they matter.
        [
            aa.reg.ConstantZeroth(coefficient_neighbor=1.0e9, coefficient_zeroth=value)
            for value in (0.5, 5.0, 20.0)
        ],
    ],
)
@pytest.mark.parametrize("settings", [POSITIVE_ONLY, POSITIVE_NEGATIVE])
def test__independent__jax__batch_equals_the_loop(
    settings, regularization_list, monkeypatch
):
    """
    Bands with coefficients of their own, so a batch that reused one band's matrices would be caught.
    """
    jnp = _jnp()

    _, inversion_list = _summed(
        settings, xp=jnp, regularization_list=regularization_list
    )

    batch = aa.JointInversion(inversion_list=inversion_list, plan=_plan(BANDS), xp=jnp)
    assert all(
        isinstance(group, joint_group.InversionJointGroupBatched)
        for group in batch.group_inversion_list
    )

    monkeypatch.setattr(
        joint_plan, "group_batched_list_from", lambda group_list: group_list
    )
    loop = aa.JointInversion(inversion_list=inversion_list, plan=_plan(BANDS), xp=jnp)
    assert not any(
        isinstance(group, joint_group.InversionJointGroupBatched)
        for group in loop.group_inversion_list
    )

    _assert_close(batch.reconstruction, loop.reconstruction, 1.0e-8)

    for term in TERMS:
        _assert_close(getattr(batch, term), getattr(loop, term), 1.0e-8)


def test__independent__jax__only_groups_of_equal_structure_are_batched():
    """
    The middle band has linear light of its own, so it is solved alone between the two which are batched.
    """
    jnp = _jnp()

    _, plain = _summed(POSITIVE_NEGATIVE, xp=jnp)
    _, with_light = _summed(POSITIVE_NEGATIVE, with_func_list=True, xp=jnp)

    inversion_list = [plain[0], with_light[1], plain[2]]

    joint = aa.JointInversion(
        inversion_list=inversion_list,
        plan=_plan([["g"], ["light", "r"], ["i"]]),
        xp=jnp,
    )

    assert [
        isinstance(group, joint_group.InversionJointGroupBatched)
        for group in joint.group_inversion_list
    ] == [True, False, True]

    for reconstruction, inversion in zip(joint.reconstruction_list, inversion_list):
        _assert_close(reconstruction, inversion.reconstruction, 1.0e-8)


@pytest.mark.parametrize(
    "kwargs",
    [{"log_det_method": "slogdet"}, {"regularization_term_method": "cho_solve"}],
)
def test__independent__jax__settings_which_read_the_regularization_are_not_batched(
    kwargs,
):
    """
    A kernel regularization supplies its own evidence terms under these settings, so each band's must be used.
    """
    jnp = _jnp()

    settings = aa.Settings(use_positive_only_solver=False, **kwargs)

    regularization_list = [
        aa.reg.GaussianKernel(coefficient=coefficient, scale=0.3)
        for coefficient in (1.0, 5.0, 20.0)
    ]
    _, inversion_list = _summed(
        settings, xp=jnp, regularization_list=regularization_list
    )

    joint = aa.JointInversion(inversion_list=inversion_list, plan=_plan(BANDS), xp=jnp)

    for term in TERMS:
        _assert_close(
            getattr(joint, term),
            sum(getattr(inversion, term) for inversion in inversion_list),
            1.0e-8,
        )


@pytest.mark.parametrize(
    "regularization, zeroed_pixels",
    [
        (aa.reg.GaussianKernel(coefficient=2.0, scale=0.3), 10),
        (aa.reg.Constant(coefficient=2.0), 0),
    ],
)
def test__independent__jax__bands_which_are_solved_differently_are_not_batched(
    regularization, zeroed_pixels
):
    """
    The second band has either a regularization with no null mode or different zeroed pixels, so a batch would solve
    it as the first band and return the wrong evidence.
    """
    jnp = _jnp()
    dataset = _imaging()

    if isinstance(regularization, aa.reg.GaussianKernel):
        assert not regularization.has_constant_null_mode

    inversion_list = [
        aa.Inversion(
            dataset=dataset,
            linear_obj_list=[
                _mapper(
                    dataset,
                    _mesh_grid(),
                    reg,
                    zeroed_pixels=zeroed_pixels_of_band,
                    xp=jnp,
                )
            ],
            settings=POSITIVE_ONLY,
            xp=jnp,
        )
        for reg, zeroed_pixels_of_band in (
            (aa.reg.Constant(coefficient=2.0), 10),
            (regularization, zeroed_pixels),
        )
    ]

    joint = aa.JointInversion(inversion_list, _plan([["g"], ["r"]]), xp=jnp)

    for reconstruction, inversion in zip(joint.reconstruction_list, inversion_list):
        _assert_close(reconstruction, inversion.reconstruction, 1.0e-8)

    for term in TERMS:
        _assert_close(
            getattr(joint, term),
            sum(getattr(inversion, term) for inversion in inversion_list),
            1.0e-8,
        )


# ===================================================================
# Keys in only some datasets
# ===================================================================


@pytest.mark.parametrize("settings", [POSITIVE_ONLY, POSITIVE_NEGATIVE])
@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__key_in_one_dataset__gets_its_own_block(backend, settings):
    """
    The second dataset has an extra linear galaxy, whose key comes after the shared mapper. This also checks that the
    zeroed pixels are the mapper's when a mapper is not last.
    """
    xp, rel = (np, 1.0e-10) if backend == "numpy" else (_jnp(), 1.0e-8)

    mesh_grid = _mesh_grid()
    dataset_list = [_imaging(seed=0), _imaging(seed=1, noise=0.2)]

    def inversion_list_from(xp):
        return [
            aa.Inversion(
                dataset=dataset_list[0],
                linear_obj_list=[_mapper(dataset_list[0], mesh_grid, xp=xp)],
                settings=settings,
                xp=xp,
            ),
            aa.Inversion(
                dataset=dataset_list[1],
                linear_obj_list=[
                    _func_list(dataset_list[1]),
                    _mapper(dataset_list[1], mesh_grid, xp=xp),
                ],
                settings=settings,
                xp=xp,
            ),
        ]

    inversion_list = inversion_list_from(xp)

    joint = aa.JointInversion(
        inversion_list=inversion_list,
        plan=_plan([["source"], ["extra", "source"]]),
        xp=xp,
    )

    assert joint.param_index_list == [
        tuple(range(25)),
        (25, 26) + tuple(range(25)),
    ]

    # The same system as one stacked inversion, whose extra galaxy has no flux in the first dataset. It uses the same
    # backend, because the JAX and NumPy positive-only solvers differ by ~1e-7 in a pixel at the zero boundary.
    first, second = inversion_list_from(np)
    first_matrix = first.operated_mapping_matrix
    matrix = np.vstack(
        [
            np.hstack([np.zeros((first_matrix.shape[0], 2)), first_matrix]),
            second.operated_mapping_matrix,
        ]
    )

    stacked = _Stacked(
        inversion_list=[first, second],
        linear_obj_list=inversion_list[1].linear_obj_list,
        settings=settings,
        matrix_list=[xp.asarray(matrix[:, :2]), xp.asarray(matrix[:, 2:])],
        xp=xp,
    )

    _assert_close(joint.reconstruction_list[1], stacked.reconstruction, rel)
    _assert_close(joint.reconstruction_list[0], stacked.reconstruction[2:], rel)

    for term in TERMS:
        _assert_close(getattr(joint, term), getattr(stacked, term), rel)

    if settings.use_positive_only_solver:
        assert (np.asarray(joint.reconstruction_list[0])[-3:] == 0.0).all()


# ===================================================================
# 4. Errors
# ===================================================================


def _joint_of_two(linear_obj_list_0, linear_obj_list_1, key_list_list, dataset_list):
    return aa.JointInversion(
        inversion_list=[
            aa.Inversion(
                dataset=dataset, linear_obj_list=objs, settings=POSITIVE_NEGATIVE
            )
            for dataset, objs in zip(
                dataset_list, (linear_obj_list_0, linear_obj_list_1)
            )
        ],
        plan=_plan(key_list_list),
    )


def test__validate__meshes_must_be_the_same_array():
    dataset = _imaging()

    with pytest.raises(
        exc.InversionException, match="'source'.*same source-plane mesh"
    ):
        _joint_of_two(
            [_mapper(dataset, _mesh_grid())],
            [_mapper(dataset, _mesh_grid())],
            [["source"], ["source"]],
            [dataset, dataset],
        )


def test__validate__structure_must_match():
    dataset = _imaging()
    mesh_grid = _mesh_grid()

    with pytest.raises(exc.InversionException, match="'light'.*numbers of parameters"):
        _joint_of_two(
            [_func_list(dataset), _mapper(dataset, mesh_grid)],
            [_func_list(dataset, widths=(0.5,)), _mapper(dataset, mesh_grid)],
            [["light", "source"], ["light", "source"]],
            [dataset, dataset],
        )

    with pytest.raises(exc.InversionException, match="'a'.*one is a mapper"):
        _joint_of_two(
            [_func_list(dataset), _mapper(dataset, mesh_grid)],
            [_func_list(dataset), _mapper(dataset, mesh_grid)],
            [["a", "b"], ["b", "a"]],
            [dataset, dataset],
        )


def test__validate__regularization_and_zeroed_pixels_must_match():
    dataset = _imaging()
    mesh_grid = _mesh_grid()

    unregularized = _mapper(dataset, mesh_grid)
    unregularized.regularization = None

    for other, match in (
        (unregularized, "'source'.*one has a regularization"),
        (_mapper(dataset, mesh_grid, zeroed_pixels=0), "'source'.*pixels at zero"),
    ):
        with pytest.raises(exc.InversionException, match=match):
            _joint_of_two(
                [_mapper(dataset, mesh_grid)],
                [other],
                [["source"], ["source"]],
                [dataset, dataset],
            )


def test__numpy_inversion_in_a_jax_joint_inversion():
    jnp = _jnp()

    inversion, dataset = _child(
        "mapping", REGULARIZATIONS["constant"], POSITIVE_NEGATIVE, with_func_list=True
    )

    joint = aa.JointInversion(
        [inversion], _plan([["light", "source"]]), flux_scale_list=[1.0], xp=jnp
    )

    _assert_parity(joint, inversion, dataset, rel=1.0e-8)


def test__validate__counts_must_match_the_plan():
    dataset = _imaging()
    inversion = aa.Inversion(
        dataset=dataset, linear_obj_list=[_mapper(dataset, _mesh_grid())]
    )

    with pytest.raises(exc.InversionException, match="1 inversions"):
        aa.JointInversion([inversion], plan=_plan([["a"], ["b"]]))

    with pytest.raises(exc.InversionException, match="1 linear objects"):
        aa.JointInversion([inversion], plan=_plan([["a", "b"]]))

    with pytest.raises(exc.InversionException, match="2 flux scales"):
        aa.JointInversion([inversion], plan=_plan([["a"]]), flux_scale_list=[1.0, 1.0])


def test__unconstrained_key_raises():
    dataset = _imaging()
    mesh_grid = _mesh_grid()

    joint = _joint_of_two(
        [_func_list(dataset, amplitude=0.0), _mapper(dataset, mesh_grid)],
        [_mapper(dataset, mesh_grid)],
        [["light", "source"], ["source"]],
        [dataset, dataset],
    )

    with pytest.raises(exc.InversionException, match="'light'.*not constrained"):
        joint.reconstruction


def test__key_unconstrained_in_only_one_dataset_is_allowed():
    dataset = _imaging()
    mesh_grid = _mesh_grid()

    joint = _joint_of_two(
        [_func_list(dataset, amplitude=0.0), _mapper(dataset, mesh_grid)],
        [_func_list(dataset), _mapper(dataset, mesh_grid)],
        [["light", "source"], ["light", "source"]],
        [dataset, dataset],
    )

    assert np.isfinite(joint.reconstruction).all()


def test__numpy_joint_of_jax_inversions_raises():
    jnp = _jnp()
    dataset = _imaging()

    inversion = aa.Inversion(
        dataset=dataset,
        linear_obj_list=[_mapper(dataset, _mesh_grid(), xp=jnp)],
        xp=jnp,
    )

    with pytest.raises(exc.InversionException, match="xp"):
        aa.JointInversion([inversion], plan=_plan([["source"]]))


# ===================================================================
# 5. Flux scale
# ===================================================================


@pytest.mark.parametrize("with_func_list", [False, True])
@pytest.mark.parametrize("settings", [POSITIVE_ONLY, POSITIVE_NEGATIVE])
def test__flux_scale__equals_rescaled_data_and_noise(settings, with_func_list):
    flux_scale_list = [1.0, 1.7, 0.4]

    dataset_list, inversion_list = _summed(settings, with_func_list)

    rescaled_list = [
        aa.Inversion(
            dataset=aa.DatasetInterface(
                data=dataset.data / flux_scale,
                noise_map=dataset.noise_map / flux_scale,
                grids=dataset.grids,
                psf=dataset.psf,
            ),
            linear_obj_list=inversion.linear_obj_list,
            settings=settings,
        )
        for dataset, inversion, flux_scale in zip(
            dataset_list, inversion_list, flux_scale_list
        )
    ]

    plan = _plan([["light", "source"] if with_func_list else ["source"]] * 3)

    joint = aa.JointInversion(inversion_list, plan, flux_scale_list=flux_scale_list)
    rescaled = aa.JointInversion(rescaled_list, plan)

    _assert_close(joint.reconstruction, rescaled.reconstruction, 1.0e-10)

    for term in TERMS:
        _assert_close(getattr(joint, term), getattr(rescaled, term), 1.0e-10)

    # The model data is in each dataset's own units, so it is fitted to the original data.
    for model, model_rescaled, flux_scale in zip(
        joint.mapped_reconstructed_operated_data_list,
        rescaled.mapped_reconstructed_operated_data_list,
        flux_scale_list,
    ):
        _assert_close(model.array, flux_scale * model_rescaled.array, 1.0e-10)


# ===================================================================
# 6. Static plan
# ===================================================================


@pytest.mark.parametrize("key_list_list", [[["source"]] * 3, BANDS])
def test__jax__likelihood_does_not_retrace_as_the_coefficient_varies(key_list_list):
    jax = pytest.importorskip("jax")
    jnp = _jnp()

    plan = _plan(key_list_list)
    traces = []

    def log_evidence(coefficient, xp):
        dataset_list, inversion_list = _summed(
            POSITIVE_ONLY,
            xp=xp,
            regularization_list=[aa.reg.ConstantSplit(coefficient=coefficient)] * 3,
        )
        joint = aa.JointInversion(inversion_list, plan, xp=xp)

        chi_squared = sum(
            xp.sum(((dataset.data.array - model.array) / dataset.noise_map.array) ** 2)
            for dataset, model in zip(
                dataset_list, joint.mapped_reconstructed_operated_data_list
            )
        )

        return fit_util.log_evidence_from(
            chi_squared=chi_squared,
            regularization_term=joint.regularization_term,
            log_curvature_regularization_term=joint.log_det_curvature_reg_matrix_term,
            log_regularization_term=joint.log_det_regularization_matrix_term,
            noise_normalization=sum(map(_noise_normalization, dataset_list)),
        )

    @jax.jit
    def jitted(coefficient):
        traces.append(1)
        return log_evidence(coefficient, xp=jnp)

    value_list = [float(jitted(coefficient)) for coefficient in (0.5, 3.0, 40.0)]

    assert len(traces) == 1
    assert value_list == pytest.approx(
        [log_evidence(coefficient, xp=np) for coefficient in (0.5, 3.0, 40.0)],
        rel=1.0e-8,
    )


def test__plan__holds_no_arrays():
    plan = _plan([["light", "source"], ["source"], ["other"]])

    def leaves(value):
        if hasattr(value, "__dict__") and not isinstance(value, joint_plan.JointRoute):
            value = vars(value)
        if isinstance(value, dict):
            return itertools.chain.from_iterable(
                leaves(item) for pair in value.items() for item in pair
            )
        if isinstance(value, (list, tuple)):
            return itertools.chain.from_iterable(map(leaves, value))
        return [value]

    assert {type(leaf) for leaf in leaves(plan)} == {
        int,
        str,
        joint_plan.JointRouteIndependent,
    }


# ===================================================================
# 8. Mapping a given reconstruction
# ===================================================================


@pytest.mark.parametrize("formalism", FORMALISMS + ("interferometer_numba",))
@pytest.mark.parametrize("with_func_list", [False, True])
def test__mapped_reconstructed_dict_from__equals_properties(formalism, with_func_list):
    if formalism == "interferometer_numba":
        if with_func_list:
            pytest.skip("The numba interferometer inversion takes one mapper only.")

        pytest.importorskip("numba")

        dataset = _interferometer().apply_sparse_operator()
        mesh = aa.mesh.RectangularUniform(shape=(5, 5))
        inversion = InversionInterferometerSparseNumba(
            dataset=dataset,
            linear_obj_list=[
                aa.Mapper(
                    interpolator=mesh.interpolator_from(
                        source_plane_data_grid=aa.Grid2D.from_mask(
                            mask=dataset.real_space_mask, over_sample_size=1
                        ),
                        source_plane_mesh_grid=None,
                    ),
                    regularization=aa.reg.Constant(coefficient=1.0),
                )
            ],
            settings=POSITIVE_NEGATIVE,
        )
    else:
        inversion, _ = _child(
            formalism, REGULARIZATIONS["constant"], POSITIVE_NEGATIVE, with_func_list
        )

    _assert_dict_from_equals_properties(inversion)


def _assert_dict_from_equals_properties(inversion):
    for name in (
        "mapped_reconstructed_data_dict",
        "mapped_reconstructed_operated_data_dict",
    ):
        expected = getattr(inversion, name)
        from_reconstruction = getattr(inversion, f"{name}_from")

        value = from_reconstruction(reconstruction=inversion.reconstruction)
        doubled = from_reconstruction(reconstruction=2.0 * inversion.reconstruction)

        assert list(value) == list(expected) == inversion.linear_obj_list

        for linear_obj in inversion.linear_obj_list:
            assert (
                np.asarray(value[linear_obj].array)
                == np.asarray(expected[linear_obj].array)
            ).all()
            _assert_close(
                doubled[linear_obj].array, 2.0 * expected[linear_obj].array, 1.0e-12
            )


def test__mapped_reconstructed_dict_from__matrix_free():
    dataset = _interferometer().apply_sparse_operator()
    mesh = aa.mesh.RectangularUniform(shape=(6, 6))

    inversion = InversionInterferometerMatrixFree(
        dataset=dataset,
        linear_obj_list=[
            aa.Mapper(
                interpolator=mesh.interpolator_from(
                    source_plane_data_grid=aa.Grid2D.from_mask(
                        mask=dataset.real_space_mask, over_sample_size=1
                    ),
                    source_plane_mesh_grid=None,
                ),
                regularization=aa.reg.MaternSparse(coefficient=1.0, scale=0.5),
            )
        ],
        settings=POSITIVE_NEGATIVE,
    )

    _assert_dict_from_equals_properties(inversion)


# ===================================================================
# Views
# ===================================================================


def test__view__gives_the_joint_solution_without_solving_the_dataset():
    dataset_list, inversion_list = _summed(POSITIVE_NEGATIVE, with_func_list=True)
    inversion_list[1].linear_obj_galaxy_dict = {"some": "galaxy"}

    joint = aa.JointInversion(inversion_list, _plan([["light", "source"]] * 3))
    view = joint.inversion_view_list[1]
    light, mapper = inversion_list[1].linear_obj_list

    assert view.reconstruction == pytest.approx(joint.reconstruction, rel=0.0, abs=0.0)
    assert view.reconstruction_dict[light].shape == (2,)
    assert view.linear_obj_galaxy_dict == {"some": "galaxy"}

    _assert_close(
        view.data_subtracted_dict[light].array,
        dataset_list[1].data.array
        - view.mapped_reconstructed_operated_data_dict[mapper].array,
        1.0e-12,
    )

    assert all(
        "reconstruction" not in inversion.__dict__ for inversion in inversion_list
    )


@pytest.mark.parametrize(
    "name",
    TERMS + ("curvature_reg_matrix", "reconstruction_noise_map"),
)
def test__view__joint_only_quantities_raise(name):
    _, inversion_list = _summed(POSITIVE_NEGATIVE)

    joint = aa.JointInversion(inversion_list, _plan([["source"]] * 3))

    with pytest.raises(exc.InversionException, match="depends on every dataset"):
        getattr(joint.inversion_view_list[0], name)
