import importlib.util

import numpy as np
import pytest

import autoarray as aa
from autoarray import exc

KNN_FAMILY = ["KNearestNeighbor", "KNNBarycentric"]

DELAUNAY_FAMILY = ["Delaunay", "DelaunayNN", *KNN_FAMILY]

# The KNN interpolators compute their mappings and weights with jax, absent on the NumPy-only matrix env.
_requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="KNN mappings need jax"
)

DELAUNAY_FAMILY_MAPPINGS = [
    "Delaunay",
    "DelaunayNN",
    *(pytest.param(name, marks=_requires_jax) for name in KNN_FAMILY),
]

RECTANGULAR_FAMILY = [
    "RectangularUniform",
    "RectangularRTUAdaptDensity",
    "RectangularRTUAdaptImage",
    "RectangularBilinearAdaptDensity",
    "RectangularBilinearAdaptImage",
]


def _grid_and_relocator(radius):
    mask = aa.Mask2D.circular(shape_native=(15, 15), radius=radius, pixel_scales=0.2)

    return (
        aa.Grid2D.from_mask(mask=mask, over_sample_size=2),
        aa.BorderRelocator(mask=mask, sub_size=2),
    )


def _mesh_grid():
    """
    Vertices inside and well outside both masks' borders, so each border relocates some of them.
    """
    values = np.random.default_rng(3).uniform(-2.0, 2.0, size=(30, 2))

    return aa.Grid2DIrregular(values=values)


def _interpolator(name, radius, mesh_grid, **kwargs):
    grid, border_relocator = _grid_and_relocator(radius=radius)

    return getattr(aa.mesh, name)(pixels=30).interpolator_from(
        source_plane_data_grid=grid,
        source_plane_mesh_grid=mesh_grid,
        border_relocator=border_relocator,
        **kwargs,
    )


def _vertices(interpolator):
    return np.asarray(interpolator.source_plane_mesh_grid.array)


@pytest.mark.parametrize("name", DELAUNAY_FAMILY_MAPPINGS)
def test__relocated_mesh_given__mapper_is_bit_identical(name):
    grid, border_relocator = _grid_and_relocator(radius=1.2)

    relocated = aa.mesh.Delaunay(pixels=30).relocated_mesh_grid_from(
        border_relocator=border_relocator,
        source_plane_data_grid=grid,
        source_plane_mesh_grid=_mesh_grid(),
    )

    default = _interpolator(name, 1.2, _mesh_grid())
    given = _interpolator(name, 1.2, relocated, relocate_mesh_grid=False)

    assert (_vertices(default) != _mesh_grid().array).any()
    assert (_vertices(given) == _vertices(default)).all()
    assert (given.mappings == default.mappings).all()
    assert (given.weights == default.weights).all()


@pytest.mark.parametrize("name", DELAUNAY_FAMILY)
def test__relocated_mesh_given__vertices_are_identical_between_datasets(name):
    """
    A dataset with a smaller mask relocates the mesh differently, unless it is given the reference's.
    """
    reference = _interpolator(name, 1.2, _mesh_grid())

    own_border = _interpolator(name, 0.9, _mesh_grid())
    assert (_vertices(own_border) != _vertices(reference)).any()

    shared = _interpolator(
        name, 0.9, reference.source_plane_mesh_grid, relocate_mesh_grid=False
    )
    assert np.sum(_vertices(shared) != _vertices(reference)) == 0
    assert shared.source_plane_mesh_grid is reference.source_plane_mesh_grid

    # The data grid is still relocated against its own border.
    assert (
        np.asarray(shared.data_grid.over_sampled.array)
        == np.asarray(own_border.data_grid.over_sampled.array)
    ).all()


def _rectangular_grid(offset=(0.0, 0.0), radius=1.2):
    grid, border_relocator = _grid_and_relocator(radius=radius)

    return grid.subtracted_from(offset=offset), border_relocator


def _adapt_data(grid, centre=(0.3, -0.2)):
    return aa.Array2D(
        values=np.exp(-np.sum((grid.array - np.array(centre)) ** 2.0, axis=1) / 0.2),
        mask=grid.mask,
    )


def _rectangular_shared_mesh(name, xp=np):
    grid, border_relocator = _rectangular_grid()

    return getattr(aa.mesh, name)(shape=(7, 7)).shared_mesh_grid_from(
        border_relocator=border_relocator,
        source_plane_data_grid=grid,
        source_plane_mesh_grid=None,
        adapt_data=_adapt_data(grid),
        xp=xp,
    )


def _rectangular_interpolator(name, offset=(0.0, 0.0), shared=None, xp=np):
    """
    The interpolator of a dataset whose adapt image, like its grid, moves with its offset.
    """
    grid, border_relocator = _rectangular_grid(offset=offset)

    return getattr(aa.mesh, name)(shape=(7, 7)).interpolator_from(
        source_plane_data_grid=grid,
        source_plane_mesh_grid=shared,
        border_relocator=border_relocator,
        adapt_data=_adapt_data(grid),
        relocate_mesh_grid=shared is None,
        xp=xp,
    )


OFFSET = (0.13, -0.09)


@pytest.mark.parametrize("name", RECTANGULAR_FAMILY)
def test__rectangular__reference_dataset_on_shared_mesh__is_bit_identical(name):
    default = _rectangular_interpolator(name)
    given = _rectangular_interpolator(name, shared=_rectangular_shared_mesh(name))

    assert (given.mappings == default.mappings).all()
    assert (given.weights == default.weights).all()
    assert (_vertices(given) == _vertices(default)).all()
    assert (
        given.mesh_geometry.areas_for_magnification
        == default.mesh_geometry.areas_for_magnification
    ).all()


@pytest.mark.parametrize("name", RECTANGULAR_FAMILY)
def test__rectangular__shared_mesh__pixels_are_identical_between_datasets(name):
    shared_mesh = _rectangular_shared_mesh(name)

    reference = _rectangular_interpolator(name, shared=shared_mesh)
    own = _rectangular_interpolator(name, offset=OFFSET)
    shared = _rectangular_interpolator(name, offset=OFFSET, shared=shared_mesh)

    edges = reference.mesh_geometry.edges_transformed

    assert (own.mesh_geometry.edges_transformed != edges).any()
    assert np.sum(shared.mesh_geometry.edges_transformed != edges) == 0

    # The joint inversion checks that mappers share a mesh by the identity of this array.
    assert shared.source_plane_mesh_grid.array is reference.source_plane_mesh_grid.array
    assert shared.regularization_mesh_grid is reference.regularization_mesh_grid

    # The dataset's own grid is mapped, relocated against its own border.
    assert (
        shared.data_grid.over_sampled.array == own.data_grid.over_sampled.array
    ).all()


@pytest.mark.parametrize("name", RECTANGULAR_FAMILY)
def test__rectangular__shared_mesh__a_coordinate_maps_to_the_same_pixels_in_every_dataset(
    name,
):
    """
    A function of source-plane position held by the mesh pixels has the same value at a coordinate whichever dataset
    maps it. The mapping of the coordinates is computed independently of the interpolator under test.
    """
    from autoarray.inversion.mesh.interpolator.rectangular import (
        adaptive_rectangular_mappings_weights_via_interpolation_from,
    )
    from autoarray.inversion.mesh.interpolator.rectangular_uniform import (
        rectangular_mappings_weights_via_interpolation_from,
    )

    values = np.random.default_rng(1).uniform(size=49)

    reference = _rectangular_interpolator(name)
    shared = _rectangular_interpolator(
        name, offset=OFFSET, shared=_rectangular_shared_mesh(name)
    )

    coordinates = shared.data_grid.over_sampled.array

    if name == "RectangularUniform":
        lower = reference.data_grid.over_sampled.array.min(axis=0) - 1.0e-8
        upper = reference.data_grid.over_sampled.array.max(axis=0) + 1.0e-8

        mappings, weights = rectangular_mappings_weights_via_interpolation_from(
            shape_native=(7, 7),
            mesh_grid=reference.mesh_grid.array,
            data_grid=np.clip(coordinates, lower, upper),
        )
    else:
        mappings, weights = (
            adaptive_rectangular_mappings_weights_via_interpolation_from(
                source_grid_size=7,
                data_grid=reference.data_grid.array,
                data_grid_over_sampled=coordinates,
                mesh_weight_map=reference.mesh_weight_map,
                transform=reference.transform,
            )
        )

    assert np.sum(shared.weights * values[shared.mappings], axis=1) == pytest.approx(
        np.sum(weights * values[mappings], axis=1), abs=1.0e-8
    )


@pytest.mark.parametrize("name", RECTANGULAR_FAMILY)
def test__rectangular__shared_mesh__coordinates_outside_it_move_to_its_edge(name):
    far = _rectangular_interpolator(
        name, offset=(5.0, 5.0), shared=_rectangular_shared_mesh(name)
    )

    # The uniform mesh extends half a pixel beyond its outermost centres, where the bilinear weights extrapolate.
    lower, upper = (-0.75, 2.25) if name == "RectangularUniform" else (0.0, 1.0)

    assert far.weights.sum(axis=1) == pytest.approx(1.0, abs=1.0e-8)
    assert far.weights.min() >= lower - 1.0e-6
    assert far.weights.max() <= upper + 1.0e-6
    assert far.mappings.min() >= 0
    assert far.mappings.max() < 49

    # Every coordinate is beyond the same corner, so all have one mapping.
    assert np.ptp(far.weights, axis=0) == pytest.approx(0.0, abs=1.0e-12)


@pytest.mark.parametrize("name", RECTANGULAR_FAMILY)
@_requires_jax
def test__rectangular__shared_mesh__jax_matches_numpy(name):
    import jax.numpy as jnp

    numpy = _rectangular_interpolator(
        name, offset=OFFSET, shared=_rectangular_shared_mesh(name)
    )
    jax = _rectangular_interpolator(
        name, offset=OFFSET, shared=_rectangular_shared_mesh(name, xp=jnp), xp=jnp
    )

    values = np.random.default_rng(1).uniform(size=49)

    assert np.sum(
        np.asarray(jax.weights) * values[np.asarray(jax.mappings)], axis=1
    ) == pytest.approx(
        np.sum(numpy.weights * values[numpy.mappings], axis=1), abs=1.0e-8
    )


@pytest.mark.parametrize("name", RECTANGULAR_FAMILY)
@pytest.mark.parametrize("mesh_grid", [None, _mesh_grid()])
def test__rectangular__relocated_mesh_which_is_not_shared__raises(name, mesh_grid):
    grid, border_relocator = _grid_and_relocator(radius=1.2)

    with pytest.raises(exc.InversionException, match="shared_mesh_grid_from"):
        getattr(aa.mesh, name)(shape=(5, 5)).interpolator_from(
            source_plane_data_grid=grid,
            source_plane_mesh_grid=mesh_grid,
            border_relocator=border_relocator,
            relocate_mesh_grid=False,
        )


def test__shared_mesh_grid_from__delaunay_is_the_relocated_mesh_grid():
    grid, border_relocator = _grid_and_relocator(radius=1.2)
    mesh = aa.mesh.Delaunay(pixels=30)

    kwargs = dict(
        border_relocator=border_relocator,
        source_plane_data_grid=grid,
        source_plane_mesh_grid=_mesh_grid(),
    )

    assert (
        mesh.shared_mesh_grid_from(**kwargs).array
        == mesh.relocated_mesh_grid_from(**kwargs).array
    ).all()

    with pytest.raises(exc.MeshException, match="adapt_images"):
        mesh.shared_mesh_grid_from(**{**kwargs, "source_plane_mesh_grid": None})


def test__preloads__carry_the_flag():
    assert aa.PreloadsImaging().source_plane_mesh_grid_relocated is False
    assert aa.PreloadsInterferometer().source_plane_mesh_grid_relocated is False
    assert (
        aa.PreloadsImaging(
            source_plane_mesh_grid_relocated=True
        ).source_plane_mesh_grid_relocated
        is True
    )
