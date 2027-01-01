"""
The options of `DelaunayNN` which remove the jumps of its likelihood: `split_areas`, the area which sets the size of the
cross of split points, `outside_hull`, the interpolation of points outside the hull of the mesh, and `pixel_signals`,
where the signals which an adaptive regularization uses come from.
"""

import importlib.util
import inspect
import pickle

import numpy as np
import pytest
from scipy.spatial import ConvexHull, Delaunay, Voronoi

import autoarray as aa
from autoarray import exc
from autoarray.inversion.mappers import mapper_util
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
    assert arguments.kwonlyargs == ["split_areas", "outside_hull", "pixel_signals"]

    off = mesh_cls(pixels=10)
    assert not hasattr(off, "__identifier_fields__")
    assert not hasattr(off, "split_areas")
    assert not hasattr(off, "outside_hull")
    assert not hasattr(off, "pixel_signals")

    on = pickle.loads(pickle.dumps(mesh_cls(pixels=10, split_areas="voronoi")))
    assert on.__identifier_fields__[-1] == "split_areas"
    assert all(hasattr(on, name) for name in on.__identifier_fields__)
    assert (on.split_areas_used, on.outside_hull_used) == ("voronoi", "vertex")
    assert on.pixel_signals_used == "rays"

    on = mesh_cls(pixels=10, outside_hull="edge", pixel_signals="image")
    assert on.__identifier_fields__[-2:] == ("outside_hull", "pixel_signals")


def test__mesh__an_option_can_be_set_after_the_constructor_and_is_checked():
    """`af.Model(al.mesh.DelaunayNN, split_areas="voronoi")` sets it on the instance afterwards."""
    mesh = aa.mesh.DelaunayNN(pixels=10)
    mesh.split_areas = "voronoi"
    assert mesh.split_areas_used == "voronoi"

    with pytest.raises(ValueError):
        aa.mesh.DelaunayNN(pixels=10, split_areas="voronoy")
    with pytest.raises(ValueError):
        aa.mesh.DelaunayNN(pixels=10, outside_hull="none")
    with pytest.raises(ValueError):
        aa.mesh.DelaunayNN(pixels=10, pixel_signals="images")


def _mapper(shift=0.0, image_mesh_grid=None, total=30, zeroed_pixels=4, **options):
    """A mapper whose source-plane mesh moves with `shift`, as it does when the lens model changes."""
    mask = aa.Mask2D.circular(shape_native=(11, 11), pixel_scales=0.2, radius=0.9)
    data_grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=1)
    adapt_data = aa.Array2D(
        values=np.exp(-8.0 * ((np.asarray(data_grid.array) - 0.1) ** 2).sum(axis=1)),
        mask=mask,
    )
    points = 0.4 * _points(total=total)
    mesh = aa.mesh.DelaunayNN(
        pixels=total - zeroed_pixels, zeroed_pixels=zeroed_pixels, **options
    )
    interpolator = mesh.interpolator_from(
        source_plane_data_grid=data_grid,
        source_plane_mesh_grid=aa.Grid2DIrregular(
            values=points + shift * _points(total=total, seed=5)
        ),
        adapt_data=adapt_data,
    )
    if image_mesh_grid is None:
        image_mesh_grid = aa.Grid2DIrregular(values=points)
    return aa.Mapper(
        interpolator=interpolator,
        image_plane_mesh_grid=image_mesh_grid,
        regularization=aa.reg.AdaptSplit(
            inner_coefficient=0.5, outer_coefficient=2.0, signal_scale=0.3
        ),
    )


def test__image_signals__are_the_adapt_data_at_the_nearest_data_pixel():
    mapper = _mapper(pixel_signals="image")
    signals = mapper.pixel_signals_from(signal_scale=0.3)

    data_grid = np.asarray(mapper.mask.derive_grid.unmasked.array)
    points = np.asarray(mapper.image_plane_mesh_grid.array)
    expected = np.array(
        [
            mapper.adapt_data.array[((data_grid - point) ** 2).sum(axis=1).argmin()]
            for point in points
        ]
    )
    expected[-4:] = 0.0
    np.testing.assert_allclose(
        signals, (expected / expected.max()) ** 0.3, rtol=1.0e-12
    )
    assert (signals[-4:] == 0.0).all()


def test__image_signals__do_not_change_when_the_source_plane_mesh_moves():
    def signals_from(shift, pixel_signals):
        mapper = _mapper(shift=shift, pixel_signals=pixel_signals)
        return mapper.pixel_signals_from(signal_scale=0.3, smooth_counts=True)

    np.testing.assert_array_equal(
        signals_from(0.0, "image"), signals_from(0.1, "image")
    )
    assert np.abs(signals_from(0.0, "rays") - signals_from(0.1, "rays")).max() > 0.1


def test__image_signals__reach_the_regularization_only_if_the_option_is_used():
    default = _mapper().regularization_matrix
    np.testing.assert_array_equal(
        default, _mapper(pixel_signals="rays").regularization_matrix
    )

    matrix = _mapper(pixel_signals="image").regularization_matrix
    assert np.abs(matrix - default).max() > 1.0e-3
    assert np.linalg.eigvalsh(matrix).min() > -1.0e-8


@pytest.mark.parametrize("adapt_value", [0.0, -1.0])
def test__image_signals__are_zero_without_a_positive_adapt_image(adapt_value):
    signals = mapper_util.image_plane_pixel_signals_from(
        image_plane_mesh_grid=_points(total=5),
        image_plane_data_grid=_points(total=9, seed=1),
        adapt_data=np.full(9, adapt_value),
        zeroed_pixels=np.array([], dtype=int),
        signal_scale=0.3,
    )
    np.testing.assert_array_equal(signals, 0.0)


@requires_jax
def test__image_signals__jax_matches_numpy_and_has_a_finite_gradient():
    import jax
    import jax.numpy as jnp

    mapper = _mapper(pixel_signals="image")

    def signals_from(signal_scale):
        return mapper.pixel_signals_from(signal_scale=signal_scale, xp=jnp)

    expected = mapper.pixel_signals_from(signal_scale=0.3)
    np.testing.assert_allclose(jax.jit(signals_from)(0.3), expected, rtol=1.0e-12)

    gradient = jax.jit(jax.jacfwd(signals_from))(0.3)
    step = 1.0e-6
    difference = (
        mapper.pixel_signals_from(signal_scale=0.3 + step)
        - mapper.pixel_signals_from(signal_scale=0.3 - step)
    ) / (2.0 * step)
    np.testing.assert_allclose(gradient, difference, atol=1.0e-7)


def test__image_signals__need_the_position_of_every_mesh_pixel_in_the_image_plane():
    mapper = _mapper(
        pixel_signals="image",
        image_mesh_grid=aa.Grid2DIrregular(values=_points(total=12)),
    )
    with pytest.raises(exc.InversionException, match="was given 12"):
        mapper.pixel_signals_from(signal_scale=0.3)

    mapper.image_plane_mesh_grid = None
    with pytest.raises(exc.InversionException, match="was given none"):
        mapper.pixel_signals_from(signal_scale=0.3)
