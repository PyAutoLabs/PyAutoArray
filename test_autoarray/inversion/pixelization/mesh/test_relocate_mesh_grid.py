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


@pytest.mark.parametrize("name", RECTANGULAR_FAMILY)
def test__rectangular_meshes_raise(name):
    grid, border_relocator = _grid_and_relocator(radius=1.2)

    with pytest.raises(exc.InversionException, match=name):
        getattr(aa.mesh, name)(shape=(5, 5)).interpolator_from(
            source_plane_data_grid=grid,
            source_plane_mesh_grid=None,
            border_relocator=border_relocator,
            relocate_mesh_grid=False,
        )


def test__preloads__carry_the_flag():
    assert aa.PreloadsImaging().source_plane_mesh_grid_relocated is False
    assert aa.PreloadsInterferometer().source_plane_mesh_grid_relocated is False
    assert (
        aa.PreloadsImaging(
            source_plane_mesh_grid_relocated=True
        ).source_plane_mesh_grid_relocated
        is True
    )
