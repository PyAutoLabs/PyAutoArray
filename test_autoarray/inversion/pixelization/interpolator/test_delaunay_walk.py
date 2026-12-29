import numpy as np
import pytest
from scipy.spatial import Delaunay, cKDTree

from autoarray.inversion.mesh.interpolator.delaunay import (
    _nearest_vertex_seed_from,
    _walk_from_seed,
    hull_slivers_from,
    jax_delaunay,
    pixel_weights_delaunay_from,
    pix_indexes_delaunay_walk_from,
    pix_indexes_for_sub_slim_index_delaunay_from,
    scipy_delaunay,
    scipy_delaunay_matern,
    scipy_delaunay_tri_only,
    walk_tables_from,
)


def _blob_ring_mesh(n, rng):
    """Adaptive-density mesh (compact blob + annulus) mimicking a lensed
    source's Hilbert mesh, so triangle sizes span a large dynamic range."""
    n_blob = n // 2
    blob = rng.normal(size=(n_blob, 2)) * 0.15
    ang = rng.uniform(0, 2 * np.pi, size=n - n_blob)
    rad = 1.0 + rng.normal(size=n - n_blob) * 0.12
    ring = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)
    return np.concatenate([blob, ring])


def _locate(query, points):
    simplices_padded, simplex_neighbors, vertex_simplex = scipy_delaunay_tri_only(
        points
    )
    return pix_indexes_delaunay_walk_from(
        query_points=query,
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=simplex_neighbors,
        vertex_simplex=vertex_simplex,
        xp=np,
    )


def test__tri_only_callback__tables_match_triangulation():
    rng = np.random.default_rng(1)
    points = rng.uniform(size=(60, 2))

    simplices_padded, simplex_neighbors, vertex_simplex = scipy_delaunay_tri_only(
        points
    )
    tri = Delaunay(points)
    T = tri.simplices.shape[0]

    assert (simplices_padded[:T] == tri.simplices).all()
    assert (simplices_padded[T:] == -1).all()
    assert (simplex_neighbors[:T] == tri.neighbors).all()
    assert (simplex_neighbors[T:] == -1).all()

    # vertex_simplex: any simplex containing the vertex
    for v in range(points.shape[0]):
        assert v in tri.simplices[vertex_simplex[v]]


def test__tri_only_callback__non_finite_points_return_sentinel_tables(monkeypatch):
    def qhull_must_not_run(_):
        raise AssertionError("Delaunay called for non-finite points")

    monkeypatch.setattr("scipy.spatial.Delaunay", qhull_must_not_run)

    rng = np.random.default_rng(5)
    finite_points = rng.uniform(size=(40, 2))
    poisoned_points = []

    for poison_index in (7, 39):
        points = finite_points.copy()
        points[poison_index, 0] = np.nan
        poisoned_points.append(points)

    poisoned_points.append(np.full_like(finite_points, np.nan))

    for points in poisoned_points:
        simplices, neighbors, vertex_simplex = scipy_delaunay_tri_only(points)

        assert simplices.shape == (80, 3)
        assert neighbors.shape == (80, 3)
        assert vertex_simplex.shape == (40,)
        assert simplices.dtype == np.int32
        assert neighbors.dtype == np.int32
        assert vertex_simplex.dtype == np.int32
        assert (simplices == -1).all()
        assert (neighbors == -1).all()
        assert (vertex_simplex == -1).all()


def test__walk_locator__sentinel_tables_keep_nearest_vertex_fallback_live():
    rng = np.random.default_rng(6)
    finite_points = rng.uniform(size=(40, 2))
    query = rng.uniform(size=(8, 2))

    poisoned_points = []
    for poison_index in (7, 39):
        points = finite_points.copy()
        points[poison_index, 0] = np.nan
        poisoned_points.append(points)
    poisoned_points.append(np.full_like(finite_points, np.nan))

    simplices = -np.ones((80, 3), dtype=np.int32)
    neighbors = -np.ones((80, 3), dtype=np.int32)
    vertex_simplex = -np.ones(40, dtype=np.int32)

    for points in poisoned_points:
        mappings = pix_indexes_delaunay_walk_from(
            query_points=query,
            points=points,
            simplices_padded=simplices,
            simplex_neighbors=neighbors,
            vertex_simplex=vertex_simplex,
            xp=np,
        )

        assert (mappings[:, 0] >= 0).all()
        assert (mappings[:, 0] < points.shape[0]).all()
        assert (mappings[:, 1:] == -1).all()


def _assert_matches_find_simplex(points, query):
    """The walk must reproduce find_simplex + KDTree-fallback semantics: rows
    identical, except at most fp edge ties where the returned simplex still
    genuinely contains the query (interpolation-identical)."""
    mappings = _locate(query, points)

    tri = Delaunay(points)
    simplex_idx = tri.find_simplex(query)
    inside = simplex_idx >= 0
    _, nearest = cKDTree(points).query(query, k=1)

    expected = np.full_like(mappings, -1)
    expected[inside] = tri.simplices[simplex_idx[inside]]
    expected[~inside, 0] = nearest[~inside]

    same = (np.sort(mappings, axis=1) == np.sort(expected, axis=1)).all(axis=1)

    # outside-hull rows must agree with the KDTree assignment exactly
    assert (mappings[~inside, 0] == nearest[~inside]).all()
    assert (mappings[~inside, 1:] == -1).all()

    # inside-hull rows: identical, or (fp tie on a shared edge) a different
    # simplex that also contains the query to fp precision
    ties = np.where(~same & inside)[0]
    if len(ties):
        v = mappings[ties]
        assert (v[:, 1:] >= 0).all()  # a real simplex, not a fallback
        a, b, c = points[v[:, 0]], points[v[:, 1]], points[v[:, 2]]
        q = query[ties]

        def cr(u, w):
            return u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]

        den = cr(b - a, c - a)
        w = (
            np.stack([cr(b - q, c - q), cr(c - q, a - q), cr(a - q, b - q)], 1)
            / den[:, None]
        )
        assert (w.min(axis=1) >= -1e-9).all()

    assert same.mean() >= 0.999


def test__walk_locator__uniform_mesh():
    rng = np.random.default_rng(2)
    points = rng.uniform(-1, 1, size=(400, 2))
    query = rng.uniform(-1.2, 1.2, size=(3000, 2))  # some outside hull
    _assert_matches_find_simplex(points, query)


def test__walk_locator__adaptive_blob_ring_mesh():
    rng = np.random.default_rng(4)
    points = _blob_ring_mesh(400, rng)
    query = np.concatenate(
        [_blob_ring_mesh(2800, rng), rng.normal(size=(200, 2)) * 1.6]
    )
    _assert_matches_find_simplex(points, query)


def test__walk_locator__points_on_vertices_and_edges():
    rng = np.random.default_rng(3)
    points = rng.uniform(size=(100, 2))
    tri = Delaunay(points)

    # querying the mesh vertices themselves: every returned row must contain
    # the vertex (weight concentrates there downstream)
    mappings = _locate(points, points)
    assert (mappings == np.arange(100)[:, None]).any(axis=1).all()

    # edge midpoints: contained in one of the (at most two) simplices sharing
    # the edge, so both vertices of that edge must appear in the row
    e0, e1 = tri.simplices[:, 0], tri.simplices[:, 1]
    mid = 0.5 * (points[e0] + points[e1])
    mappings = _locate(mid, points)
    has_e0 = (mappings == e0[:, None]).any(axis=1)
    has_e1 = (mappings == e1[:, None]).any(axis=1)
    assert (has_e0 & has_e1).all()


def test__nearest_vertex_seed__matches_kdtree_query():
    """The seed of the walk is the nearest mesh vertex — the same vertex
    ``cKDTree.query`` returns, which is what ``scipy_delaunay``'s outside-hull
    fallback assigns. Exact distance ties are excluded: argmin and the KD-tree
    are both free to pick either vertex there."""
    rng = np.random.default_rng(11)
    points = _blob_ring_mesh(400, rng)
    query = np.concatenate(
        [_blob_ring_mesh(2800, rng), rng.normal(size=(200, 2)) * 1.6]
    )

    seed = _nearest_vertex_seed_from(query, points, xp=np)

    assert seed.shape == (query.shape[0],)
    assert seed.dtype == np.int32

    d, nearest = cKDTree(points).query(query, k=2)
    ties = np.isclose(d[:, 0], d[:, 1], rtol=0.0, atol=1e-12)

    assert (seed[~ties] == nearest[~ties, 0]).all()


def test__queries_outside_hull__do_not_map_to_a_vertex_left_out_of_the_triangulation():
    """Of two vertices at the same position qhull keeps one, by rounding error.
    A query outside the hull which is nearest to both maps to the one it kept."""
    rng = np.random.default_rng(13)
    points = _blob_ring_mesh(60, rng)
    hull = np.unique(Delaunay(points).convex_hull)
    points = np.concatenate([points[hull], points])
    points[: len(hull) // 2] = np.nextafter(points[: len(hull) // 2], np.inf)

    query = 3.0 * points[: len(hull)]

    left_out = np.setdiff1d(np.arange(len(points)), Delaunay(points).simplices)
    assert len(left_out) == len(hull)

    mappings = _locate(query, points)

    assert (mappings[:, 1] == -1).all()
    assert not np.isin(mappings[:, 0], left_out).any()
    assert (
        mappings
        == pix_indexes_for_sub_slim_index_delaunay_from(
            data_grid=query,
            simplex_index_for_sub_slim_index=np.full(len(query), -1),
            pix_indexes_for_simplex_index=Delaunay(points).simplices,
            delaunay_points=points,
        )
    ).all()


def test__walk_from_seed__reaches_find_simplex_answer_from_a_far_seed():
    """The walk converges from ANY start simplex, not just the nearest-vertex
    one — the property the JAX path relies on when the seed argmin and the walk
    are split apart. Seeding every query at vertex 0 (far from most of them)
    must still reproduce ``find_simplex`` within the step cap."""
    rng = np.random.default_rng(12)
    points = _blob_ring_mesh(400, rng)
    query = _blob_ring_mesh(1500, rng)

    simplices_padded, simplex_neighbors, vertex_simplex = scipy_delaunay_tri_only(
        points
    )

    far_seed = np.zeros(query.shape[0], dtype=np.int32)

    cur, done, outside = _walk_from_seed(
        query_points=query,
        seed=far_seed,
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=simplex_neighbors,
        vertex_simplex=vertex_simplex,
        xp=np,
    )

    # every query resolved within the cap
    assert (done | outside).all()

    tri = Delaunay(points)
    simplex_idx = tri.find_simplex(query)
    inside = simplex_idx >= 0

    assert (done == inside).all()

    verts = np.sort(simplices_padded[cur[inside]], axis=1)
    expected = np.sort(tri.simplices[simplex_idx[inside]], axis=1)
    same = (verts == expected).all(axis=1)

    # fp edge ties may land on the neighbouring simplex; it must still contain
    # the query point
    if not same.all():
        v = simplices_padded[cur[inside]][~same]
        q = query[inside][~same]
        a, b, c = points[v[:, 0]], points[v[:, 1]], points[v[:, 2]]

        def cr(u, w):
            return u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]

        den = cr(b - a, c - a)
        w = (
            np.stack([cr(b - q, c - q), cr(c - q, a - q), cr(a - q, b - q)], 1)
            / den[:, None]
        )
        assert (w.min(axis=1) >= -1e-9).all()

    assert same.mean() >= 0.999


def test__walk_locator__shapes_and_dtypes_on_an_odd_query_count():
    """The wrapper's public contract: (Q, 3) int32 mappings and (Q,) int32
    simplex indexes for a query count that is not a round multiple of
    ``DELAUNAY_LOCATE_CHUNK``."""
    rng = np.random.default_rng(13)
    points = _blob_ring_mesh(300, rng)
    query = np.concatenate([_blob_ring_mesh(1500, rng), rng.normal(size=(37, 2)) * 1.7])
    assert query.shape[0] == 1537

    simplices_padded, simplex_neighbors, vertex_simplex = scipy_delaunay_tri_only(
        points
    )

    mappings, simplex_indexes = pix_indexes_delaunay_walk_from(
        query_points=query,
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=simplex_neighbors,
        vertex_simplex=vertex_simplex,
        xp=np,
        return_simplex_indexes=True,
    )

    assert mappings.shape == (1537, 3)
    assert mappings.dtype == np.int32
    assert simplex_indexes.shape == (1537,)
    assert simplex_indexes.dtype == np.int32

    # inside-hull rows carry a real simplex; outside-hull rows are the
    # nearest-vertex fallback with simplex index -1
    inside = simplex_indexes >= 0
    assert (mappings[inside] >= 0).all()
    assert (mappings[~inside, 1:] == -1).all()
    assert (mappings[~inside, 0] >= 0).all()

    # the simplex index and the mapping row must describe the same triangle
    assert (
        np.sort(simplices_padded[simplex_indexes[inside]], axis=1)
        == np.sort(mappings[inside], axis=1)
    ).all()


def _rotated_lattice(pixels, half_width, angle):
    axis = np.linspace(-half_width, half_width, pixels)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([y.ravel(), x.ravel()], axis=1) @ np.array([[c, -s], [s, c]])


def _assert_numpy_mappings_match_walk(points, query):
    """The mappings of the NumPy path have the same hull membership and nearest
    vertices as the walk which the JAX path uses."""
    mappings = scipy_delaunay_matern(points, query)[2]
    walk = _locate(query, points)
    outside = walk[:, 1] < 0

    assert outside.any()
    assert ((mappings[:, 1] < 0) == outside).all()
    assert (mappings[outside] == walk[outside]).all()


@pytest.mark.parametrize("angle", [0.0, 0.3, 0.7])
def test__outside_hull__equally_near_vertices__lowest_index(angle):
    points = _rotated_lattice(pixels=5, half_width=1.0, angle=angle)

    # Points beyond one side of the lattice, midway between two of its vertices.
    side = _rotated_lattice(pixels=5, half_width=1.0, angle=0.0)
    query = 0.5 * (side[20:24] + side[21:25]) + np.array([0.5, 0.0])
    c, s = np.cos(angle), np.sin(angle)
    query = query @ np.array([[c, -s], [s, c]])

    mappings = scipy_delaunay_matern(points, query)[2]

    assert (mappings[:, 0] == np.arange(20, 24)).all()
    assert (mappings[:, 1:] == -1).all()

    # A larger set of points, most of which are ties.
    _assert_numpy_mappings_match_walk(
        points, _rotated_lattice(pixels=41, half_width=2.0, angle=angle)
    )


def test__points_on_edge_of_hull__numpy_mappings_match_walk():
    offset = np.array([1.0, 0.7])
    points = _rotated_lattice(pixels=20, half_width=1.0, angle=0.3) + offset
    query = _rotated_lattice(pixels=77, half_width=1.0, angle=0.3) + offset

    query = np.concatenate([query, 2.0 * (points - offset) + offset])

    _assert_numpy_mappings_match_walk(points, query)


def _mapping_matrix(query, points, mappings, xp=np):
    weights = np.asarray(pixel_weights_delaunay_from(query, points, mappings, xp=xp))
    mappings = np.asarray(mappings)

    matrix = np.zeros((mappings.shape[0], points.shape[0]))
    rows, slots = np.where(mappings >= 0)
    np.add.at(matrix, (rows, mappings[rows, slots]), weights[rows, slots])
    return matrix


def _lattice_with_hull_slivers(pixels=20):
    """A regular lattice whose sides are not straight to rounding, so qhull adds slivers along them."""
    offset = np.array([1.0, 0.7])
    points = _rotated_lattice(pixels=pixels, half_width=0.1, angle=0.3) + offset
    return points, _rotated_lattice(pixels=39, half_width=0.1, angle=0.3) + offset


def test__hull_slivers__points_on_edge_of_hull__same_mapping_matrix_on_both_backends():
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    points, query = _lattice_with_hull_slivers()

    _, _, mappings, split_points, splitted_mappings, _ = scipy_delaunay(
        points, query, areas_factor=0.5
    )
    jax_output = jax_delaunay(jnp.asarray(points), jnp.asarray(query), areas_factor=0.5)

    # Every query is on or inside the edge of the hull.
    assert (mappings[:, 1] >= 0).all()
    assert (np.asarray(jax_output[2])[:, 1] >= 0).all()

    for coordinates, numpy_mappings, jax_mappings in (
        (query, mappings, jax_output[2]),
        (split_points, splitted_mappings, jax_output[4]),
    ):
        matrix = _mapping_matrix(coordinates, points, numpy_mappings)
        matrix_jax = _mapping_matrix(
            jnp.asarray(coordinates), jnp.asarray(points), jax_mappings, xp=jnp
        )

        # The weights of every point sum to one: none are in a triangle of zero area.
        assert matrix.sum(axis=1) == pytest.approx(1.0, abs=1.0e-8)
        assert matrix_jax == pytest.approx(matrix, abs=1.0e-8)


def test__hull_slivers__sibson_weights_match_on_both_backends():
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp

    from autoarray.inversion.mesh.interpolator.sibson import (
        jax_sibson,
        sibson_mappings_weights_from,
    )

    jax.config.update("jax_enable_x64", True)

    points, query = _lattice_with_hull_slivers(pixels=12)

    mappings, _, weights = sibson_mappings_weights_from(points, query)
    jax_output = jax_sibson(jnp.asarray(points), jnp.asarray(query), query_chunk=512)

    def interpolated(mappings, weights):
        values = np.where(mappings >= 0, weights, 0.0)
        return np.einsum("ij,ijk->ik", values, points[np.maximum(mappings, 0)])

    # The interpolation is exact for a linear function, such as the coordinates themselves.
    assert interpolated(mappings, weights) == pytest.approx(query, abs=1.0e-8)
    assert interpolated(
        np.asarray(jax_output[2]), np.asarray(jax_output[4])
    ) == pytest.approx(query, abs=1.0e-8)


def test__hull_slivers__left_out_of_walk_tables():
    points, _ = _lattice_with_hull_slivers()
    tri = Delaunay(points)

    slivers = hull_slivers_from(tri.points, tri.simplices, tri.neighbors)
    simplex_neighbors, vertex_simplex = walk_tables_from(tri)

    # The simplices which are left are the two triangles of each of the 19 x 19 squares.
    assert slivers.any()
    assert (~slivers).sum() == 2 * 19 * 19

    assert not slivers[simplex_neighbors[simplex_neighbors >= 0]].any()
    assert not slivers[vertex_simplex].any()
    assert (tri.simplices[vertex_simplex] == np.arange(400)[:, None]).any(axis=1).all()


def test__hull_slivers__sliver_inside_the_mesh_is_kept():
    # Triangle 1 has no height, but a walk from triangle 0 to 2 must cross it.
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [0.5, 0.0], [0.5, -1.0]])
    simplices = np.array([[0, 1, 2], [0, 1, 3], [0, 3, 4]])

    inside = np.array([[-1, -1, 1], [2, 2, 0], [-1, -1, 1]])
    assert not hull_slivers_from(points, simplices, inside).any()

    on_hull = np.array([[-1, -1, 1], [-1, -1, 0], [-1, -1, -1]])
    assert (hull_slivers_from(points, simplices, on_hull) == [False, True, False]).all()


def test__no_hull_slivers__walk_tables_are_those_of_qhull():
    tri = Delaunay(_blob_ring_mesh(300, np.random.default_rng(3)))
    simplex_neighbors, vertex_simplex = walk_tables_from(tri)

    expected = np.zeros(300, dtype=np.int32)
    for k in range(3):
        expected[tri.simplices[:, k]] = np.arange(tri.simplices.shape[0])

    assert (simplex_neighbors == tri.neighbors).all()
    assert (vertex_simplex == expected).all()
