"""
The options of `DelaunayNN` which remove the jumps of its likelihood: `split_areas`, the area which sets the size of the
cross of split points, and `outside_hull`, the interpolation of points outside the hull of the mesh.
"""

import importlib.util
import inspect
import pickle

import numpy as np
import pytest
from scipy.spatial import ConvexHull, Delaunay, Voronoi

import autoarray as aa
from autoarray.inversion.mesh.interpolator import sibson
from autoarray.inversion.mesh.interpolator.delaunay import walk_tables_from

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="jax not installed"
)

ON = [
    dict(split_areas="voronoi"),
    dict(split_areas="distance"),
    dict(outside_hull="edge"),
    dict(split_areas="voronoi", outside_hull="edge"),
    dict(split_areas="distance", outside_hull="edge"),
]


def _points(total=60, seed=0):
    return np.random.default_rng(seed).normal(size=(total, 2))


def _areas(points, split_areas):
    """The areas from the split points, which are at `areas_factor * sqrt(area)` from their pixel."""
    outputs = sibson.scipy_delaunay_nn(
        points, points[:1], areas_factor=0.5, split_areas=split_areas
    )
    return (2.0 * (outputs[5].reshape(-1, 4, 2)[:, 0, 0] - points[:, 0])) ** 2


def _dense(mappings, sizes, weights, pixels):
    matrix = np.zeros((len(mappings), pixels))
    for i, size in enumerate(np.asarray(sizes)):
        np.add.at(
            matrix[i], np.asarray(mappings)[i, :size], np.asarray(weights)[i, :size]
        )
    return matrix


def test__voronoi_areas__match_an_independent_calculation_inside_the_hull():
    points = _points()
    areas = _areas(points, "voronoi")
    voronoi = Voronoi(points)
    hull = set(ConvexHull(points).vertices)

    for i in range(len(points)):
        if i not in hull:
            cell = voronoi.vertices[voronoi.regions[voronoi.point_region[i]]]
            assert areas[i] == pytest.approx(ConvexHull(cell).volume, rel=1.0e-6)

    np.testing.assert_allclose(
        areas[list(hull)], _areas(points, "triangles")[list(hull)], rtol=1.0e-10
    )


def test__distance_areas__are_the_cell_area_on_a_square_lattice():
    y, x = np.meshgrid(np.arange(41.0), np.arange(41.0), indexing="ij")
    points = 0.3 * np.stack([y.ravel(), x.ravel()], axis=1)
    areas = sibson.distance_areas_from(points)
    assert areas[20 * 41 + 20] == pytest.approx(0.09, rel=2.0e-3)

    # A point which coincides with another is left out instead of making its area zero.
    assert (sibson.distance_areas_from(np.vstack([points, points[:1]])) > 0.0).all()


def test__areas__only_those_of_the_triangles_jump_when_two_triangles_swap_their_edge():
    def points_from(shift):
        # The first four points are on a circle if `shift` is zero, which swaps the edge between them.
        angles = np.array([0.1, 1.3, 3.0, 4.9])
        centre = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        centre[0] *= 1.0 + shift
        ring = 2.0 * np.pi * np.arange(9) / 9.0
        return np.vstack([centre, 3.0 * np.stack([np.cos(ring), np.sin(ring)], axis=1)])

    before, after = points_from(-1.0e-8), points_from(1.0e-8)
    triangles = [
        {tuple(sorted(simplex)) for simplex in Delaunay(points).simplices}
        for points in (before, after)
    ]
    assert len(triangles[0] - triangles[1]) == 2

    jump = {
        name: np.abs(_areas(before, name) - _areas(after, name)).max()
        for name in sibson.SPLIT_AREAS
    }
    assert jump["triangles"] > 0.01
    assert jump["voronoi"] < 1.0e-6
    assert jump["distance"] < 1.0e-6


def test__outside_hull__the_weights_only_jump_with_the_nearest_vertex():
    points = _points()
    hull = ConvexHull(points)
    middles = points[hull.simplices].mean(axis=1)
    normals = hull.equations[:, :2]

    def weights_from(query, outside_hull):
        outputs = sibson.scipy_delaunay_nn(points, query, outside_hull=outside_hull)
        return _dense(*outputs[2:5], len(points))

    def jump_from(outside_hull):
        inside = weights_from(middles - 1.0e-9 * normals, outside_hull)
        outside = weights_from(middles + 1.0e-9 * normals, outside_hull)
        return np.abs(inside - outside).max()

    assert jump_from("vertex") > 0.1
    assert jump_from("edge") < 1.0e-6

    # A query far outside has the two vertices of an edge, or one of them, and its weights sum to one.
    far = weights_from(10.0 * normals, "edge")
    np.testing.assert_allclose(far.sum(axis=1), 1.0, atol=1.0e-12)
    assert (far >= 0.0).all()
    assert (np.count_nonzero(far, axis=1) <= 2).all()

    # Queries inside the hull are not changed.
    query = 0.2 * points
    np.testing.assert_array_equal(
        weights_from(query, "edge"), weights_from(query, "vertex")
    )


@requires_jax
@pytest.mark.parametrize("options", ON)
def test__jax_matches_numpy(options):
    import jax
    import jax.numpy as jnp

    points = _points()
    query = 2.0 * _points(total=300, seed=1)

    expected = sibson.scipy_delaunay_nn(points, query, **options)
    result = jax.jit(lambda p, q: sibson.jax_delaunay_nn(p, q, **options))(
        jnp.asarray(points), jnp.asarray(query)
    )

    np.testing.assert_allclose(result[5], expected[5], atol=1.0e-10)
    for first in (2, 6):
        np.testing.assert_allclose(
            _dense(*result[first : first + 3], len(points)),
            _dense(*expected[first : first + 3], len(points)),
            atol=1.0e-9,
        )


@requires_jax
@pytest.mark.parametrize("options", ON)
def test__jax_gradient_matches_finite_differences(options):
    import jax
    import jax.numpy as jnp

    points = _points()
    query = jnp.asarray(2.0 * _points(total=100, seed=1))
    values = jnp.asarray(np.random.default_rng(2).normal(size=len(points)))
    direction = jnp.asarray(np.random.default_rng(3).normal(size=points.shape))

    def total_from(step):
        outputs = sibson.jax_delaunay_nn(
            jnp.asarray(points) + step * direction, query, **options
        )
        used = outputs[2] >= 0
        interpolated = jnp.where(used, outputs[4] * values[outputs[2]], 0.0).sum(axis=1)
        return (interpolated**2).sum() + (outputs[5] ** 2).sum()

    # One compiled function gives the values and the gradient. Outside `jax.jit` every operation is
    # compiled on its own, which took most of the time of this test.
    value_and_grad = jax.jit(jax.value_and_grad(total_from))

    step = 1.0e-6
    upper, lower = value_and_grad(step)[0], value_and_grad(-step)[0]
    difference = (upper - lower) / (2.0 * step)
    assert value_and_grad(0.0)[1] == pytest.approx(float(difference), rel=1.0e-5)


def test__mesh__the_options_reach_the_regularization(grid_2d_sub_1_7x7):
    def matrix_from(**options):
        mesh = aa.mesh.DelaunayNN(pixels=30, **options)
        interpolator = mesh.interpolator_from(
            source_plane_data_grid=grid_2d_sub_1_7x7,
            source_plane_mesh_grid=aa.Grid2DIrregular(values=0.5 * _points(total=30)),
        )
        mapper = aa.Mapper(
            interpolator=interpolator, regularization=aa.reg.ConstantSplit()
        )
        return mapper.regularization_matrix

    default = matrix_from()
    np.testing.assert_array_equal(
        default, matrix_from(split_areas="triangles", outside_hull="vertex")
    )
    for options in ON:
        matrix = matrix_from(**options)
        assert np.abs(matrix - default).max() > 1.0e-3
        assert np.linalg.eigvalsh(matrix).min() > -1.0e-8


def test__mesh__an_option_is_in_the_identifier_of_a_search_only_if_it_is_used():
    """PyAutoFit leaves out keyword-only arguments, and uses `__identifier_fields__` if an instance has it."""
    mesh_cls = aa.mesh.DelaunayNN
    arguments = inspect.getfullargspec(mesh_cls)
    assert arguments.args[1:] == ["pixels", "zeroed_pixels", "areas_factor"]
    assert arguments.kwonlyargs == ["split_areas", "outside_hull"]

    off = mesh_cls(pixels=10)
    assert not hasattr(off, "__identifier_fields__")
    assert not hasattr(off, "split_areas")
    assert not hasattr(off, "outside_hull")

    on = pickle.loads(pickle.dumps(mesh_cls(pixels=10, split_areas="voronoi")))
    assert on.__identifier_fields__[-1] == "split_areas"
    assert all(hasattr(on, name) for name in on.__identifier_fields__)
    assert (on.split_areas_used, on.outside_hull_used) == ("voronoi", "vertex")


def test__mesh__an_option_can_be_set_after_the_constructor_and_is_checked():
    """`af.Model(al.mesh.DelaunayNN, split_areas="voronoi")` sets it on the instance afterwards."""
    mesh = aa.mesh.DelaunayNN(pixels=10)
    mesh.split_areas = "voronoi"
    assert mesh.split_areas_used == "voronoi"

    with pytest.raises(ValueError):
        aa.mesh.DelaunayNN(pixels=10, split_areas="voronoy")
    with pytest.raises(ValueError):
        aa.mesh.DelaunayNN(pixels=10, outside_hull="none")
