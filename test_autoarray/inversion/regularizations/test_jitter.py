"""
The `jitter` of the `Constant` and `Adapt` schemes, which add nothing to the diagonal of the regularization matrix `H` by
default.

Earlier versions always added `1e-8`, which exceeds the links between pixels at small coefficients. `log det H`, and with it
the Bayesian evidence, was then set by the jitter: wrong by up to thousands at the lower limit of the default priors.
"""

import pickle
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import autoarray as aa

from autoarray import fixtures
from autoarray.inversion.inversion.dataset_interface import DatasetInterface

PIXELS = 25

NAMES = [
    "Constant",
    "ConstantSplit",
    "ConstantZeroth",
    "Adapt",
    "AdaptPower",
    "AdaptSplit",
    "AdaptSplitPower",
    "AdaptSplitZeroth",
    "AdaptSplitZerothPower",
]


# The schemes whose matrix is built from the neighbors of the mesh.
NEIGHBOR_NAMES = ["Constant", "Adapt", "AdaptPower"]


def _xp_from(backend):
    return np if backend == "numpy" else pytest.importorskip("jax.numpy")


def _regularization_from(name, coefficient, zeroth_coefficient=1.0e-6, **kwargs):
    if name == "ConstantZeroth":
        return aa.reg.ConstantZeroth(
            coefficient_neighbor=coefficient,
            coefficient_zeroth=zeroth_coefficient,
            **kwargs,
        )

    if name.startswith("Constant"):
        return getattr(aa.reg, name)(coefficient=coefficient, **kwargs)

    if "Zeroth" in name:
        kwargs.update(zeroth_coefficient=zeroth_coefficient, zeroth_signal_scale=0.3)

    return getattr(aa.reg, name)(
        inner_coefficient=0.3 * coefficient,
        outer_coefficient=coefficient,
        signal_scale=0.4,
        **kwargs,
    )


def _lattice():
    axis = np.linspace(-1.6, 1.6, 5)
    lattice = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)

    return lattice + np.random.default_rng(2).normal(0.0, 0.05, lattice.shape)


def _inversion(
    regularization,
    xp=np,
    positive=False,
    coincident=(),
    sources=1,
    scale=1.0,
    lattice=None,
):
    """
    `sources` mappers with the same mesh, and a data and noise map multiplied by `scale`.

    The vertexes `coincident` are repeated at the end of the mesh. A triangulation leaves out all but one of the vertexes
    at the same position, which then have no neighbors.
    """
    lattice = _lattice() if lattice is None else lattice
    lattice = np.concatenate([lattice, lattice[list(coincident)]])
    dataset = fixtures.make_masked_imaging_7x7()

    interpolator = aa.mesh.Delaunay(pixels=len(lattice)).interpolator_from(
        source_plane_data_grid=fixtures.make_grid_2d_sub_2_7x7(),
        source_plane_mesh_grid=aa.Grid2DIrregular(values=xp.asarray(lattice)),
        adapt_data=aa.Array2D(values=np.linspace(0.1, 1.0, 9), mask=dataset.mask),
        xp=xp,
    )

    return aa.Inversion(
        dataset=DatasetInterface(
            data=scale * dataset.data,
            noise_map=scale * dataset.noise_map,
            grids=dataset.grids,
            psf=dataset.psf,
        ),
        linear_obj_list=[
            aa.Mapper(interpolator=interpolator, regularization=regularization, xp=xp)
            for _ in range(sources)
        ],
        settings=aa.Settings(
            use_positive_only_solver=positive, use_edge_zeroed_pixels=False
        ),
        xp=xp,
    )


def _exact_log_det(regularization_matrix, row_sums, null_mode):
    """
    The `log det H` in exact arithmetic of the matrix with these off-diagonal entries and row sums. For a null mode it is the
    pseudo-determinant.
    """
    n = regularization_matrix.shape[0]
    a = [[Fraction(float(x)) for x in row] for row in regularization_matrix]

    for i in range(n):
        a[i][i] = Fraction(float(row_sums[i])) - sum(a[i][:i] + a[i][i + 1 :])

    if null_mode:
        a = [row[1:] for row in a[1:]]

    log_det = float(np.log(n)) if null_mode else 0.0

    for k in range(len(a)):
        log_det += float(np.log(float(a[k][k])))
        for i in range(k + 1, len(a)):
            factor = a[i][k] / a[k][k]
            a[i] = [x - factor * y for x, y in zip(a[i], a[k])]

    return log_det


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("coefficient", [1.0e-6, 1.0e-2, 1.0])
@pytest.mark.parametrize("name", NAMES)
def test__log_det_regularization_matrix__is_that_without_jitter(
    name, coefficient, backend
):
    regularization = _regularization_from(name, coefficient)
    inversion = _inversion(regularization, xp=_xp_from(backend))

    row_sums = np.zeros(PIXELS)

    if name == "ConstantZeroth":
        row_sums += 1.0e-6**2.0
    elif "Zeroth" in name:
        row_sums = (
            np.asarray(
                aa.reg.BrightnessZeroth(
                    coefficient=1.0e-6, signal_scale=0.3
                ).regularization_weights_from(
                    linear_obj=inversion.linear_obj_list[0], xp=_xp_from(backend)
                )
            )
            ** 2.0
        )

    exact = _exact_log_det(
        np.asarray(inversion.regularization_matrix),
        row_sums,
        null_mode=regularization.has_constant_null_mode,
    )

    assert float(inversion.log_det_regularization_matrix_term) == pytest.approx(
        exact, abs=1.0e-2
    )


@pytest.mark.parametrize("name", NAMES)
def test__jitter__is_added_to_the_diagonal_and_the_row_sums(name):
    inversion = _inversion(_regularization_from(name, 1.0))
    inversion_jitter = _inversion(_regularization_from(name, 1.0, jitter=1.0e-3))

    assert inversion_jitter.regularization_matrix == pytest.approx(
        inversion.regularization_matrix + 1.0e-3 * np.eye(PIXELS), abs=1.0e-12
    )
    assert inversion_jitter.regularization_row_sums == pytest.approx(
        inversion.regularization_row_sums + 1.0e-3, abs=1.0e-15
    )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    "name, coefficient, zeroth_coefficient",
    [(name, 0.0, 1.0) for name in NAMES if name != "ConstantZeroth"]
    + [(name, 1.0, 0.0) for name in NAMES if "Zeroth" in name],
)
def test__zero_coefficient__keeps_the_jitter_of_earlier_versions(
    name, coefficient, zeroth_coefficient, backend
):
    """
    The regularization matrix is singular without a jitter if a coefficient is zero, except for `ConstantZeroth`, where only
    that of the zeroth-order term has to be positive.
    """
    xp = _xp_from(backend)

    inversion, inversion_jitter = (
        _inversion(
            _regularization_from(name, coefficient, zeroth_coefficient, jitter=jitter),
            xp=xp,
        )
        for jitter in (None, 1.0e-8)
    )

    log_det = float(inversion.log_det_regularization_matrix_term)

    assert np.isfinite(log_det)
    assert log_det == float(inversion_jitter.log_det_regularization_matrix_term)


@pytest.mark.parametrize("name", NAMES)
def test__pickled_by_an_earlier_version__keeps_its_jitter(name):
    regularization = _regularization_from(name, 1.0e-2)
    del regularization.jitter

    regularization = pickle.loads(pickle.dumps(regularization))

    assert (
        _inversion(regularization).regularization_matrix
        == _inversion(
            _regularization_from(name, 1.0e-2, jitter=1.0e-8)
        ).regularization_matrix
    ).all()


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("coefficient", [1.0e-2, 1.0, 1.0e6])
@pytest.mark.parametrize("name", NEIGHBOR_NAMES)
def test__pixels_without_neighbors__do_not_change_the_evidence(
    name, coefficient, positive, backend
):
    """
    No data maps to these vertexes, which the triangulation leaves out, so every term is that of the mesh without them.
    """
    xp = _xp_from(backend)
    regularization = _regularization_from(name, coefficient)

    expected = _inversion(regularization, xp=xp, positive=positive)
    inversion = _inversion(
        regularization, xp=xp, positive=positive, coincident=[3, 12, 12]
    )

    without_neighbors = inversion.linear_obj_list[0].neighbors.sizes == 0
    assert np.sum(without_neighbors) == 3

    matrix = np.asarray(inversion.regularization_matrix)
    row_sums = np.asarray(inversion.regularization_row_sums)

    assert np.count_nonzero(matrix[without_neighbors]) == 3
    assert np.diag(matrix)[without_neighbors] == pytest.approx(
        row_sums[without_neighbors]
    )
    assert np.all(row_sums[~without_neighbors] == 0.0)

    for term in ("log_det_curvature_reg_matrix_term", "regularization_term"):
        assert np.isfinite(float(getattr(inversion, term)))

    assert float(inversion.log_det_curvature_reg_matrix_term) - float(
        inversion.log_det_regularization_matrix_term
    ) == pytest.approx(
        float(expected.log_det_curvature_reg_matrix_term)
        - float(expected.log_det_regularization_matrix_term),
        abs=1.0e-7,
    )
    assert float(inversion.regularization_term) == pytest.approx(
        float(expected.regularization_term), rel=1.0e-6, abs=1.0e-9
    )

    # The interior-point solver of the JAX path leaves a small value where nearly nothing constrains one.
    if not (positive and backend == "jax"):
        assert np.asarray(inversion.reconstruction)[without_neighbors] == pytest.approx(
            np.zeros(3), abs=1.0e-9
        )


def _evidence_terms(inversion):
    return (
        inversion.regularization_term
        + inversion.log_det_curvature_reg_matrix_term
        - inversion.log_det_regularization_matrix_term
    )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("name", NAMES)
def test__pixels_without_neighbors__data_outside_of_the_mesh(name, backend):
    """
    Data outside of the mesh map to the nearest vertex on its edge. If two vertexes coincide there, rounding error decides
    which of them the triangulation leaves out. The data must map to the other one, whichever it is, because nothing links
    the one left out to the rest of the source.
    """
    xp = _xp_from(backend)
    regularization = _regularization_from(name, 1.0, zeroth_coefficient=0.1)
    # The nine data points are around the mesh, whose corners are the vertexes 0, 4, 20 and 24.
    lattice = 0.4 * _lattice()
    corners = [0, 4, 20, 24]

    def terms_from(coincident, ulps=0):
        # A vertex moved by the smallest amount is the one which is left out, or is not.
        moved = lattice.copy()
        moved[coincident] += ulps * np.spacing(np.abs(moved[coincident]))
        mesh_grid = np.concatenate([moved, lattice[coincident]])

        inversion = _inversion(regularization, xp=xp, positive=True, lattice=mesh_grid)
        mapping_matrix = np.asarray(inversion.linear_obj_list[0].mapping_matrix)

        return (
            float(_evidence_terms(inversion)),
            np.asarray(inversion.mapped_reconstructed_data),
            [
                mapping_matrix[:, vertex] + mapping_matrix[:, 25 + i]
                for i, vertex in enumerate(coincident)
            ],
        )

    terms, model_data, mapped = terms_from(coincident=corners)
    assert all(np.max(values) > 0.1 for values in mapped)

    for ulps in (-1, 1):
        terms_moved, model_data_moved, _ = terms_from(coincident=corners, ulps=ulps)

        assert terms_moved == pytest.approx(terms, abs=1.0e-6)
        assert model_data_moved == pytest.approx(model_data, abs=1.0e-6)

    # The split schemes also give a vertex which is left out a cross of points around it, so only the others give the terms
    # of a mesh without these vertexes.
    if name in NEIGHBOR_NAMES:
        expected, expected_model_data, _ = terms_from(coincident=[])

        assert terms == pytest.approx(expected, abs=1.0e-6)
        assert model_data == pytest.approx(expected_model_data, abs=1.0e-6)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("scale", [1.0, 1.0e-7])
@pytest.mark.parametrize("sources", [2, 3])
@pytest.mark.parametrize("name", NEIGHBOR_NAMES)
def test__pixels_without_neighbors__several_sources(name, sources, scale, backend):
    """
    They have no part in the difference between the levels of the sources, which is held because neither the data nor the
    regularization constrain it.
    """
    xp = _xp_from(backend)
    regularization = _regularization_from(name, 1.0 / scale**0.5)
    kwargs = {"xp": xp, "sources": sources, "scale": scale}

    expected = _inversion(regularization, **kwargs)
    inversion = _inversion(regularization, coincident=[3, 12, 12], **kwargs)

    assert float(_evidence_terms(inversion)) == pytest.approx(
        float(_evidence_terms(expected)), abs=1.0e-4
    )


@pytest.mark.parametrize("name", NEIGHBOR_NAMES)
def test__pixels_without_neighbors__several_sources__jax_transformations(name):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def terms_function_from(coincident):
        # The neighbors of a triangulation are computed with SciPy, so the mappers are made outside of the traced function.
        inversion = _inversion(
            _regularization_from(name, 1.0), xp=jnp, sources=2, coincident=coincident
        )
        _evidence_terms(inversion)

        def terms_from(log_coefficient):
            regularization = _regularization_from(name, jnp.exp(log_coefficient))

            return _evidence_terms(
                aa.Inversion(
                    dataset=inversion.dataset,
                    linear_obj_list=[
                        aa.Mapper(
                            interpolator=mapper.interpolator,
                            regularization=regularization,
                            xp=jnp,
                        )
                        for mapper in inversion.linear_obj_list
                    ],
                    settings=inversion.settings,
                    xp=jnp,
                )
            )

        return jax.jit(jax.vmap(jax.value_and_grad(terms_from)))

    points = jnp.array([-0.5, 0.3])

    expected, values = (
        np.asarray(terms_function_from(coincident)(points))
        for coincident in ((), (3, 12, 12))
    )

    # The values and their gradients.
    assert values == pytest.approx(expected, abs=1.0e-4)
    assert np.all(np.abs(values) > 1.0e-3)


@pytest.mark.parametrize("name", NEIGHBOR_NAMES)
def test__pixels_without_neighbors__small_coefficient(name):
    """
    The value of these pixels must stay below the entries of the others, which a fixed `1e-8` does not.
    """
    regularization = _regularization_from(name, 1.0e-6)

    expected = _inversion(regularization)
    inversion = _inversion(regularization, coincident=[3, 12, 12])

    value = np.max(inversion.regularization_row_sums)

    assert 0.0 < value < np.min(np.diag(expected.regularization_matrix))
    assert inversion.log_det_regularization_matrix_term == pytest.approx(
        expected.log_det_regularization_matrix_term + 3.0 * np.log(value), abs=1.0e-9
    )


def _cut_triangulation(monkeypatch, groups):
    """
    Leave out every edge of a triangulation between vertexes which are not in the same group.
    """
    import scipy.spatial

    groups = np.asarray(groups)

    class DelaunayCut(scipy.spatial.Delaunay):
        @property
        def vertex_neighbor_vertices(self):
            indptr, indices = super().vertex_neighbor_vertices
            vertexes = np.repeat(np.arange(len(groups)), np.diff(indptr))
            kept = groups[vertexes] == groups[indices]
            sizes = np.bincount(vertexes[kept], minlength=len(groups))

            return np.concatenate([[0], np.cumsum(sizes)]), indices[kept]

    monkeypatch.setattr(scipy.spatial, "Delaunay", DelaunayCut)


def _exact_evidence_terms(inversion, null_mode=True):
    """
    `_evidence_terms` with 60 digits, from `F`, `D`, the entries of `H` outside of its diagonal and its row sums. For a null
    mode `log det H` is the pseudo-determinant.
    """
    row_sums = np.asarray(inversion.regularization_row_sums)
    size = len(row_sums)

    def eliminated(a):
        for k in range(len(a)):
            for i in range(k + 1, len(a)):
                if a[i][k] != 0:
                    factor = a[i][k] / a[k][k]
                    a[i] = [x - factor * y for x, y in zip(a[i], a[k])]
        return a, sum(a[k][k].ln() for k in range(len(a)))

    with localcontext() as context:
        context.prec = 60

        f, h = (
            [[Decimal(float(x)) for x in row] for row in np.asarray(matrix)]
            for matrix in (inversion.curvature_matrix, inversion.regularization_matrix)
        )
        d = [Decimal(float(x)) for x in np.asarray(inversion.data_vector)]

        for i in range(size):
            h[i][i] = Decimal(float(row_sums[i])) - sum(h[i][:i] + h[i][i + 1 :])

        a, log_det_curvature_reg = eliminated(
            [[x + y for x, y in zip(f[i], h[i])] + [d[i]] for i in range(size)]
        )

        s = [Decimal(0)] * size
        for i in reversed(range(size)):
            known = sum(a[i][j] * s[j] for j in range(i + 1, size))
            s[i] = (a[i][size] - known) / a[i][i]

        regularization_term = sum(
            s[i] * h[i][j] * s[j] for i in range(size) for j in range(size)
        )

        kept = list(range(size))

        if null_mode:
            null_vector = np.flatnonzero(row_sums == np.min(row_sums))
            kept.remove(null_vector[0])

        _, log_det_regularization = eliminated([[h[i][j] for j in kept] for i in kept])

        if null_mode:
            log_det_regularization += Decimal(len(null_vector)).ln()

        return float(
            regularization_term + log_det_curvature_reg - log_det_regularization
        )


GROUPS_OF_VERTEXES = [
    # Two and three regions, and a region next to pixels with no neighbors.
    np.repeat([0, 0, 0, 1, 1], 5),
    np.tile([0, 0, 1, 2, 2], 5),
    np.concatenate([np.zeros(10), np.arange(1, 6), np.full(10, 6)]),
]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("coefficient", [1.0e-2, 1.0, 1.0e6])
@pytest.mark.parametrize("groups", GROUPS_OF_VERTEXES)
@pytest.mark.parametrize("name", NEIGHBOR_NAMES)
def test__separate_regions__evidence_is_that_of_exact_arithmetic(
    name, groups, coefficient, backend, monkeypatch
):
    """
    Rounding error can split the triangulation of a source plane which is collapsed to a line. Each region then had a level
    which `H` does not constrain, for which `log det H` is minus infinity.
    """
    _cut_triangulation(monkeypatch, groups)

    inversion = _inversion(
        _regularization_from(name, coefficient), xp=_xp_from(backend)
    )

    assert float(_evidence_terms(inversion)) == pytest.approx(
        _exact_evidence_terms(inversion), abs=1.0e-5
    )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("sources", [1, 2])
@pytest.mark.parametrize("coefficient_zeroth", [1.0e-6, 1.0e-4, 1.0e-2])
@pytest.mark.parametrize("coefficient", [1.0, 1.0e6])
def test__constant_zeroth__evidence_is_that_of_exact_arithmetic(
    coefficient, coefficient_zeroth, sources, backend
):
    """
    With the `1e-8` of earlier versions the row sums, and with them these terms, were those of another zeroth-order term.
    """
    inversion = _inversion(
        aa.reg.ConstantZeroth(coefficient, coefficient_zeroth),
        xp=_xp_from(backend),
        sources=sources,
    )

    assert np.asarray(inversion.regularization_row_sums) == pytest.approx(
        coefficient_zeroth**2.0, rel=1.0e-12
    )
    assert float(_evidence_terms(inversion)) == pytest.approx(
        _exact_evidence_terms(inversion, null_mode=False), abs=1.0e-6
    )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("mapper", [False, True])
@pytest.mark.parametrize("coefficient_zeroth", [0.0, 1.0e-4, 1.0e-2])
def test__constant_zeroth__gaussians_do_not_need_the_jitter(
    coefficient_zeroth, mapper, positive, backend
):
    """
    A multi-Gaussian expansion has intensities which the data hardly constrain. They are the same without the `1e-8` of
    earlier versions, which a fit with bad intensities might not show in its evidence.
    """
    xp = _xp_from(backend)
    source = _inversion(aa.reg.Constant(coefficient=1.0), xp=xp)

    radii_squared = np.sum(np.array(source.dataset.grids.lp) ** 2.0, axis=1)
    mapping_matrix = np.exp(
        -0.5 * radii_squared[:, None] / np.geomspace(0.3, 3.0, 8) ** 2.0
    )
    dataset = DatasetInterface(
        data=aa.Array2D(
            values=mapping_matrix @ np.linspace(3.0, 1.0, 8), mask=source.dataset.mask
        ),
        noise_map=0.1 * source.dataset.noise_map,
        grids=source.dataset.grids,
        psf=source.dataset.psf,
    )

    def inversion_from(jitter):
        gaussians = aa.m.MockLinearObjFuncList(
            parameters=8,
            grid=dataset.grids.lp,
            mapping_matrix=mapping_matrix,
            regularization=aa.reg.ConstantZeroth(
                1.0, coefficient_zeroth, jitter=jitter
            ),
        )
        return aa.Inversion(
            dataset=dataset,
            linear_obj_list=[gaussians] + (source.linear_obj_list if mapper else []),
            settings=aa.Settings(
                use_positive_only_solver=positive, use_edge_zeroed_pixels=False
            ),
            xp=xp,
        )

    inversion, inversion_jitter = (inversion_from(jitter) for jitter in (None, 1.0e-8))

    intensities = np.asarray(inversion.reconstruction)[:8]

    assert np.max(np.abs(intensities)) > 0.1
    assert intensities == pytest.approx(
        np.asarray(inversion_jitter.reconstruction)[:8], rel=1.0e-6, abs=1.0e-7
    )
    assert np.asarray(inversion.mapped_reconstructed_data) == pytest.approx(
        np.asarray(inversion_jitter.mapped_reconstructed_data), rel=1.0e-6
    )
    assert np.isfinite(float(_evidence_terms(inversion)))


@pytest.mark.parametrize("name", NEIGHBOR_NAMES)
def test__separate_regions__jax_jit(name, monkeypatch):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    _cut_triangulation(monkeypatch, GROUPS_OF_VERTEXES[0])

    # The neighbors are computed with SciPy, so this is done outside of the traced function.
    inversion = _inversion(_regularization_from(name, 1.0), xp=jnp)
    exact = _exact_evidence_terms(inversion)

    def terms_from(coefficient):
        mapper = aa.Mapper(
            interpolator=inversion.linear_obj_list[0].interpolator,
            regularization=_regularization_from(name, coefficient),
            xp=jnp,
        )
        return _evidence_terms(
            aa.Inversion(
                dataset=inversion.dataset,
                linear_obj_list=[mapper],
                settings=inversion.settings,
                xp=jnp,
            )
        )

    assert float(jax.jit(terms_from)(1.0)) == pytest.approx(exact, abs=1.0e-5)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("coefficient", [1.0, 1.0e3])
@pytest.mark.parametrize("seed", [131, 377])
def test__separate_regions__source_plane_collapsed_to_a_line(
    seed, coefficient, backend
):
    x = np.linspace(-1.0, 1.0, 30)
    y = 0.3 * x + np.random.default_rng(seed).normal(0.0, 4.0e-15, 30)

    inversion = _inversion(
        aa.reg.Constant(coefficient=coefficient),
        xp=_xp_from(backend),
        lattice=np.stack([y, x], axis=-1),
    )

    without_neighbors = inversion.linear_obj_list[0].neighbors.sizes == 0

    # Another version of Qhull may round differently.
    if not without_neighbors.any():
        pytest.skip("The triangulation has no missing vertexes on this platform.")

    assert float(_evidence_terms(inversion)) == pytest.approx(
        _exact_evidence_terms(inversion), abs=1.0e-5
    )


@pytest.mark.parametrize("name", NEIGHBOR_NAMES)
def test__constant_mode_separated__if_regions_were_joined(name, monkeypatch):
    regularization = _regularization_from(name, 1.0)

    assert not _inversion(regularization).constant_mode_separated

    _cut_triangulation(monkeypatch, GROUPS_OF_VERTEXES[0])

    assert _inversion(regularization).constant_mode_separated


@pytest.mark.parametrize("func_list", [False, True])
@pytest.mark.parametrize("coincident, jitter", [((), 1.0e-8), ((3, 7), None)])
@pytest.mark.parametrize("name", [name for name in NAMES if "Zeroth" not in name])
def test__constant_mode_separated__not_for_other_meshes(
    name, coincident, jitter, func_list
):
    """
    A jitter of `1e-8` is also the value which holds a pixel with no neighbors, and the row sums of a linear light profile
    are zero. Neither these nor vertexes at the same position are a mesh in separate regions, so these fits keep the
    ordinary calculation and its speed.
    """
    kwargs = {} if jitter is None else {"jitter": jitter}

    inversion = _inversion(
        _regularization_from(name, 1.0, **kwargs), coincident=coincident
    )

    if func_list:
        profile = aa.m.MockLinearObjFuncList(
            parameters=2,
            grid=inversion.dataset.grids.lp,
            mapping_matrix=np.random.default_rng(1).uniform(0.1, 1.0, (9, 2)),
        )
        inversion = aa.Inversion(
            dataset=inversion.dataset,
            linear_obj_list=[profile] + inversion.linear_obj_list,
            settings=inversion.settings,
        )

    assert not inversion.constant_mode_separated


@pytest.mark.parametrize("name", NAMES)
def test__jax_gradient_of_log_det__matches_finite_difference(name):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def log_det_from(log_coefficient):
        return _inversion(
            _regularization_from(name, jnp.exp(log_coefficient)), xp=jnp
        ).log_det_regularization_matrix_term

    x = float(np.log(1.0e-3))
    step = 1.0e-3

    gradient = float(jax.grad(log_det_from)(x))
    difference = float(log_det_from(x + step) - log_det_from(x - step)) / (2.0 * step)

    assert gradient == pytest.approx(difference, rel=1.0e-4)
