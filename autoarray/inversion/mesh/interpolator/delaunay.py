import numpy as np

from autonerves import cached_property

from autoarray.inversion.mesh.interpolator.abstract import AbstractInterpolator
from autoarray.inversion.regularization.regularization_util import (
    split_points_from,
)
from autoarray.util.lazy_jit import lazy_jit


def scipy_delaunay(points_np, query_points_np, areas_factor):
    """Compute the Delaunay simplices (``simplices_padded``), the query-point
    mappings, the split-cross points and the barycentric dual areas in one call.

    The dual areas are returned as the sixth element: they weight the split
    points here, and they are also the exact quadrature weights of the
    barycentric interpolant, which
    :meth:`~autoarray.inversion.mesh.mesh_geometry.delaunay.MeshGeometryDelaunay.areas_for_magnification`
    consumes (PyAutoArray#524).
    """
    from scipy.spatial import Delaunay

    max_simplices = 2 * points_np.shape[0]

    # --- Delaunay mesh using source plane data grid ---
    tri = Delaunay(points_np)

    points = tri.points.astype(points_np.dtype)
    simplices = tri.simplices.astype(np.int32)

    # Pad simplices to max_simplices
    simplices_padded = -np.ones((max_simplices, 3), dtype=np.int32)
    simplices_padded[: simplices.shape[0]] = simplices

    # ---------- find_simplex for source plane data grid ----------
    simplex_idx = simplex_indexes_from(tri, query_points_np)  # (Q,)

    mappings = pix_indexes_for_sub_slim_index_delaunay_from(
        data_grid=query_points_np,
        simplex_index_for_sub_slim_index=simplex_idx,
        pix_indexes_for_simplex_index=simplices,
        delaunay_points=points_np,
    )

    # ---------- Barycentric Areas used to weight split points ----------

    areas = barycentric_dual_area_from(
        points,
        simplices,
        xp=np,
    )

    split_point_areas = areas_factor * np.sqrt(areas)

    # ---------- Compute split cross points for Split regularization ----------
    split_points = split_points_from(
        points=points_np,
        area_weights=split_point_areas,
    )

    # ---------- find_simplex for split cross points ----------
    split_points_idx = simplex_indexes_from(tri, split_points)

    splitted_mappings = pix_indexes_for_sub_slim_index_delaunay_from(
        data_grid=split_points,
        simplex_index_for_sub_slim_index=split_points_idx,
        pix_indexes_for_simplex_index=simplices,
        delaunay_points=points_np,
    )

    return points, simplices_padded, mappings, split_points, splitted_mappings, areas


# Memory guard for the nearest-vertex seed only (``_nearest_vertex_seed_from``):
# the (chunk, N) squared-distance intermediate stays bounded on GPU when the
# likelihood is vmapped over many live points. The walk itself is NOT chunked —
# it runs once over every query, so its (latency-bound) steps are not
# serialised across ~Q/chunk sequential map iterations.
DELAUNAY_LOCATE_CHUNK = 1024

# Safety cap on the visibility walk's ``while_loop`` (``_walk_from_seed``), not
# a trip count: from a nearest-vertex start production Hilbert/Delaunay meshes
# typically resolve every query in fewer than 10 steps and the loop exits then.
# A query still unresolved at the cap (a would-be fp cycle on degenerate
# slivers) falls back to its nearest-vertex mapping, the outside-hull
# convention.
DELAUNAY_WALK_STEPS = 128

# Mesh vertices whose squared distances to a point agree to this relative
# tolerance are equally near to it, and the one with the lowest index is used.
# On symmetric grids the distances of a tie differ by rounding (~1e-14), which is
# not the same on NumPy, on JAX and inside `jax.jit`, so comparing them exactly
# does not give the same vertex. Points which are not tied are unaffected.
DELAUNAY_TIE_TOLERANCE = 1.0e-12

# A triangle on the edge of the hull is a sliver if its height is below this many
# times the rounding error of the largest mesh coordinate (``hull_slivers_from``).
# On 60 regular lattices with random rotations and offsets the slivers were below
# 1 and every other triangle above 1e6.
DELAUNAY_SLIVER_TOLERANCE = 16.0


def hull_slivers_from(points, simplices, neighbors):
    """Which simplices of a triangulation are slivers on the edge of its hull,
    as a ``(T,)`` bool array.

    When mesh points lie on a straight line along the hull (a regular grid
    which is rotated or shifted), rounding puts some of them slightly inside
    the line. Qhull then adds triangles between them and the line, no higher
    than the rounding error of the coordinates. Every point in such a triangle
    is on the edge of the triangle behind it, to rounding.

    A walk cannot use them: the barycentric weights of a point are rounding
    noise, so it can leave the hull though the point is in a triangle, or stop
    in a triangle of zero area, where the interpolation weights are all zero.

    A sliver which is not connected to the hull through other slivers is kept,
    because a walk may have to cross it.
    """
    vertices = points[simplices]
    edge_0 = vertices[:, 1] - vertices[:, 0]
    edge_1 = vertices[:, 2] - vertices[:, 0]
    edge_2 = vertices[:, 2] - vertices[:, 1]

    double_area = np.abs(edge_0[:, 0] * edge_1[:, 1] - edge_0[:, 1] * edge_1[:, 0])
    longest_edge = np.sqrt(
        np.max([(edge**2).sum(axis=1) for edge in (edge_0, edge_1, edge_2)], axis=0)
    )
    rounding = DELAUNAY_SLIVER_TOLERANCE * np.finfo(points.dtype).eps
    sliver = double_area <= rounding * np.abs(points).max() * longest_edge

    removed = np.zeros(sliver.shape[0], dtype=bool)
    if not sliver.any():
        return removed

    while True:
        on_hull = ((neighbors < 0) | removed[neighbors]).any(axis=1)
        updated = sliver & on_hull
        if (updated == removed).all():
            return removed
        removed = updated


def walk_tables_from(tri):
    """The ``(simplex_neighbors, vertex_simplex)`` tables which the visibility
    walk reads, for a ``scipy.spatial.Delaunay``.

    simplex_neighbors : (T, 3) int32 -- qhull's ``tri.neighbors``: entry k of a
        row is the simplex opposite that row's vertex k, with -1 at the convex
        hull.
    vertex_simplex : (N,) int32 -- one simplex incident to each vertex; -1 for
        the rare vertex qhull excluded as coplanar/duplicate.

    The slivers of :func:`hull_slivers_from` are left out: the edge behind them
    is the hull, and they are the simplex of a vertex only if it has no other.
    Without slivers the tables are exactly those of qhull.
    """
    simplices = tri.simplices.astype(np.int32)
    simplex_neighbors = tri.neighbors.astype(np.int32)
    vertex_simplex = -np.ones(tri.points.shape[0], dtype=np.int32)
    simplex_ids = np.arange(simplices.shape[0], dtype=np.int32)

    slivers = hull_slivers_from(tri.points, simplices, simplex_neighbors)

    if slivers.any():
        simplex_neighbors[(simplex_neighbors >= 0) & slivers[simplex_neighbors]] = -1
        for k in range(3):
            vertex_simplex[simplices[slivers, k]] = simplex_ids[slivers]

    for k in range(3):
        vertex_simplex[simplices[~slivers, k]] = simplex_ids[~slivers]

    return simplex_neighbors, vertex_simplex


def scipy_delaunay_tri_only(points_np):
    """Minimal host-side Delaunay callback: the qhull triangulation plus the
    adjacency arrays the JAX-side visibility-walk point locator needs.

    Unlike ``scipy_delaunay`` this does NOT run ``find_simplex`` or assemble
    mappings — that work is fixed-shape array math once the simplices are
    known, and runs inside the JIT program (on GPU, batched across vmap
    lanes) instead of serializing per lane on the host.

    Returns
    -------
    simplices_padded : (2N, 3) int32, -1 padded (same convention as
        ``scipy_delaunay``).
    simplex_neighbors : (2N, 3) int32, -1 padded — see :func:`walk_tables_from`.
    vertex_simplex : (N,) int32 — the walk's start simplex for each vertex, see
        :func:`walk_tables_from`; where it is -1 the walk starts from simplex 0
        instead, which is equally valid — the walk converges from any start.
    """
    N = points_np.shape[0]
    simplices_padded = -np.ones((2 * N, 3), dtype=np.int32)
    simplex_neighbors = -np.ones((2 * N, 3), dtype=np.int32)
    vertex_simplex = -np.ones(N, dtype=np.int32)

    # This function is the body of a sequentially-vmapped host callback.  A
    # qhull exception in one lane aborts the entire batch, so keep non-finite
    # input lane-local and encode it with the callback's existing padding
    # convention.  The JAX-side walk and weights preserve the lane as NaN.
    if not np.isfinite(points_np).all():
        return simplices_padded, simplex_neighbors, vertex_simplex

    from scipy.spatial import Delaunay

    tri = Delaunay(points_np)
    simplices = tri.simplices.astype(np.int32)  # (T, 3)
    T = simplices.shape[0]

    simplices_padded[:T] = simplices
    simplex_neighbors[:T], vertex_simplex = walk_tables_from(tri)

    return simplices_padded, simplex_neighbors, vertex_simplex


def _scipy_delaunay_tri_only_callback(points):
    """The host callback of :func:`_jax_delaunay_tables`.

    A module-level function because JAX finds the compiled program of an eager
    ``pure_callback`` through the callback's identity: a lambda would be
    compiled again on every call outside ``jax.jit``.
    """
    return scipy_delaunay_tri_only(np.asarray(points))


def _jax_delaunay_tables(points):
    """Run the qhull-only callback with fixed output shapes.

    The callback input is wrapped in ``stop_gradient`` so ``jax.grad`` /
    ``jax.value_and_grad`` flow through the Delaunay likelihood
    (``pure_callback`` has no JVP rule and would otherwise raise). This is
    NOT an approximation: the callback returns only int32 connectivity
    tables, which are piecewise-constant in the vertex positions — their
    true derivative is exactly zero everywhere except the measure-zero
    re-wiring (triangle-flip) events. The barycentric interpolant is
    discontinuous there; the Sibson interpolant in ``DelaunayNN`` instead has
    matching limits across an ordinary flip. Every quantity
    with a non-zero derivative (point location via the visibility walk,
    barycentric weights, dual areas, split points) is computed in-graph
    from the traced ``points``, so the frozen-tables gradient is the exact
    almost-everywhere derivative. FD-certified 2026-07-26
    (autolens_workspace_test ``scripts/imaging/jax_grad/delaunay.py``).
    """
    import jax
    import jax.numpy as jnp

    N = points.shape[0]
    return jax.pure_callback(
        _scipy_delaunay_tri_only_callback,
        (
            jax.ShapeDtypeStruct((2 * N, 3), jnp.int32),
            jax.ShapeDtypeStruct((2 * N, 3), jnp.int32),
            jax.ShapeDtypeStruct((N,), jnp.int32),
        ),
        jax.lax.stop_gradient(points),
        vmap_method="sequential",
    )


def _nearest_vertex_seed_from(
    query_points, points, vertex_simplex=None, xp=np, chunk=DELAUNAY_LOCATE_CHUNK
):
    """Nearest mesh vertex of every query point — the visibility walk's start.

    Returns a ``(Q,)`` int32 array of vertex indices (a brute-force distance
    search). Of the vertices which are equally near, to a relative tolerance of
    ``DELAUNAY_TIE_TOLERANCE``, the one with the lowest index is returned. This
    is the tie-breaking rule of both backends: ``nearest_vertex_kdtree_from``
    uses this function for its ties.

    A vertex which is not in the triangulation, because it coincides with
    another, is never returned if ``vertex_simplex`` (:func:`walk_tables_from`)
    is given. Rounding error decides which of the two qhull leaves out, so it
    is not the same on both backends. A query outside the hull maps to the
    vertex returned here, and one which was left out has no neighbors to
    regularize it, so that choice would change the evidence.

    The ``(Q, N)`` squared-distance intermediate is the only large temporary
    in point location, so on the JAX path the queries are processed in
    ``chunk``-sized chunks through ``jax.lax.map`` and only
    the per-chunk ``argmin`` is kept. That bounds the live intermediate at
    ``(chunk, N)`` even when the likelihood is vmapped over many live points.
    ``Q`` is padded up to a multiple of the chunk with rows at 1e9 (far
    outside any mesh); their seeds are sliced away.
    """

    if vertex_simplex is not None:
        # Moved to infinity here, which has no cost in the loop over the queries.
        points = xp.where((vertex_simplex >= 0)[:, None], points, xp.inf)

    def argmin_chunk(q_chunk):
        d2 = ((q_chunk[:, None, :] - points[None, :, :]) ** 2).sum(-1)
        nearest = d2.min(axis=1, keepdims=True) * (1.0 + DELAUNAY_TIE_TOLERANCE)
        # `argmax` of booleans is the first `True`, i.e. the lowest index.
        return xp.argmax(d2 <= nearest, axis=1).astype(xp.int32)

    if xp is np:
        return argmin_chunk(query_points)

    import jax

    Q = query_points.shape[0]
    pad = (-Q) % chunk
    q_padded = xp.concatenate(
        [query_points, xp.full((pad, 2), 1.0e9, dtype=query_points.dtype)]
    )
    seed = jax.lax.map(argmin_chunk, q_padded.reshape(-1, chunk, 2))
    return seed.reshape(-1)[:Q]


def nearest_vertex_kdtree_from(query_points, points):
    """The NumPy path's equal of :func:`_nearest_vertex_seed_from`, via a KDTree.

    A KDTree returns an arbitrary one of several equally near vertices, so the
    (rare) tied points are passed to :func:`_nearest_vertex_seed_from`, which
    has the tie-breaking rule that the JAX path uses. All other points keep the
    vertex which the KDTree returns.
    """
    from scipy.spatial import cKDTree

    distances, indexes = cKDTree(points).query(query_points, k=2)
    nearest = indexes[:, 0].astype(np.int32)

    # Wider than the tolerance of the rule, so rounding here cannot miss a tie.
    tied = distances[:, 1] <= distances[:, 0] * (1.0 + 10.0 * DELAUNAY_TIE_TOLERANCE)
    if tied.any():
        nearest[tied] = _nearest_vertex_seed_from(query_points[tied], points)

    return nearest


def simplex_indexes_from(tri, query_points):
    """The simplex of a ``scipy.spatial.Delaunay`` which contains each query
    point, or -1 outside the convex hull, as a ``(Q,)`` int32 array.

    ``find_simplex`` and the walk of the JAX path have different rounding
    tolerances, so for a point on the edge of the hull one can return a simplex
    and the other -1. The points which ``find_simplex`` puts outside the hull
    but within rounding of a simplex, or in a sliver on the edge of the hull
    (:func:`hull_slivers_from`), are therefore located by the same walk, from
    the same start, as on JAX.
    """
    simplex_indexes = tri.find_simplex(query_points).astype(np.int32)

    slivers = hull_slivers_from(tri.points, tri.simplices, tri.neighbors)
    in_sliver = (simplex_indexes >= 0) & slivers[simplex_indexes]

    located = np.where((simplex_indexes < 0) | in_sliver)[0]
    if located.size == 0:
        return simplex_indexes

    # Much wider than the walk's tolerance (1e-12), so it only selects candidates.
    nearby = tri.find_simplex(query_points[located], tol=1.0e-9)
    located = located[nearby >= 0]
    if located.size == 0:
        return simplex_indexes

    simplex_neighbors, vertex_simplex = walk_tables_from(tri)

    current, inside, _ = _walk_from_seed(
        query_points=query_points[located],
        seed=_nearest_vertex_seed_from(
            query_points[located], tri.points, vertex_simplex=vertex_simplex
        ),
        points=tri.points,
        simplices_padded=tri.simplices,
        simplex_neighbors=simplex_neighbors,
        vertex_simplex=vertex_simplex,
    )
    simplex_indexes[located] = np.where(inside, current, -1)
    return simplex_indexes


def _walk_from_seed(
    query_points,
    seed,
    points,
    simplices_padded,
    simplex_neighbors,
    vertex_simplex,
    xp=np,
    walk_steps=DELAUNAY_WALK_STEPS,
):
    """Visibility walk from a per-query start simplex to its containing simplex.

    Starting at a simplex incident to each query's ``seed`` vertex, compute the
    signed barycentric weights of the query in the current simplex; if all are
    >= -1e-12 the simplex contains the point (``done``); otherwise step to the
    neighbor simplex opposite the most-negative vertex. Crossing a hull edge
    (neighbor -1) marks the query ``outside``.

    All ``Q`` queries walk in lockstep with ``done`` / ``outside`` masks, so the
    body is fixed-shape and JIT/vmap-safe. Both backends exit as soon as every
    query is resolved: NumPy with a ``break``, JAX with a ``lax.while_loop``
    whose condition is ``step < walk_steps and any(~done & ~outside)``.
    (Under ``vmap`` the loop necessarily runs to the slowest lane.)

    Returns ``(cur, done, outside)``: the current simplex index, and the two
    resolution masks, each of length ``Q``.
    """

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    def weights_of(cur):
        verts = simplices_padded[cur]  # (Q, 3)
        valid_simplex = (verts >= 0).all(axis=1)
        safe_verts = verts.clip(min=0)
        a = points[safe_verts[:, 0]]
        b = points[safe_verts[:, 1]]
        c = points[safe_verts[:, 2]]
        den = cross(b - a, c - a)
        den = xp.where(den != 0.0, den, 1.0)
        w = (
            xp.stack(
                [
                    cross(b - query_points, c - query_points),
                    cross(c - query_points, a - query_points),
                    cross(a - query_points, b - query_points),
                ],
                axis=1,
            )
            / den[:, None]
        )
        return verts, w, valid_simplex

    def walk_step(carry):
        cur, done, outside = carry
        _, w, valid_simplex = weights_of(cur)
        minw = w.min(axis=1)
        opposite = w.argmin(axis=1)
        outside = outside | (~done & ~valid_simplex)
        done = done | (~outside & (minw >= -1.0e-12))
        nxt = simplex_neighbors[cur, opposite]
        outside = outside | (~done & (nxt < 0))
        move = ~done & ~outside
        cur = xp.where(move, nxt.clip(min=0), cur)
        return cur, done, outside

    cur = vertex_simplex[seed].clip(min=0).astype(xp.int32)
    done = xp.zeros(query_points.shape[0], dtype=bool)
    outside = xp.zeros(query_points.shape[0], dtype=bool)

    if xp is np:
        for _ in range(walk_steps):
            cur, done, outside = walk_step((cur, done, outside))
            if (done | outside).all():
                break
        return cur, done, outside

    import jax

    def cond(carry):
        step, _, done, outside = carry
        return (step < walk_steps) & xp.any(~done & ~outside)

    def body(carry):
        step, cur, done, outside = carry
        cur, done, outside = walk_step((cur, done, outside))
        return step + 1, cur, done, outside

    _, cur, done, outside = jax.lax.while_loop(
        cond,
        body,
        (xp.zeros((), dtype=xp.int32), cur, done, outside),
    )
    return cur, done, outside


@lazy_jit(static_argnames=("chunk", "walk_steps"))
def _seed_and_walk_jax(
    query_points,
    points,
    simplices_padded,
    simplex_neighbors,
    vertex_simplex,
    chunk,
    walk_steps,
):
    """The two loops of :func:`pix_indexes_delaunay_walk_from` on the JAX path:
    ``(seed, cur, done)`` of :func:`_nearest_vertex_seed_from` and
    :func:`_walk_from_seed`.

    Under :func:`~autoarray.util.lazy_jit.lazy_jit` so that eager calls
    (``Analysis.fit_for_visualization``) compile the loops once, not every call.
    """
    import jax.numpy as jnp

    seed = _nearest_vertex_seed_from(
        query_points, points, vertex_simplex=vertex_simplex, xp=jnp, chunk=chunk
    )
    cur, done, _ = _walk_from_seed(
        query_points=query_points,
        seed=seed,
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=simplex_neighbors,
        vertex_simplex=vertex_simplex,
        xp=jnp,
        walk_steps=walk_steps,
    )
    return seed, cur, done


def pix_indexes_delaunay_walk_from(
    query_points,
    points,
    simplices_padded,
    simplex_neighbors,
    vertex_simplex,
    xp=np,
    return_simplex_indexes=False,
):
    """JAX/NumPy point location replacing ``scipy.spatial.Delaunay.find_simplex``
    on the JAX likelihood path, via the same visibility-walk algorithm
    ``find_simplex`` itself uses — so the result is exact, not approximate.

    Each query is seeded at its nearest mesh vertex
    (:func:`_nearest_vertex_seed_from`) and walked to its containing simplex
    (:func:`_walk_from_seed`). A query that leaves the convex hull falls back to
    the nearest-vertex mapping ``[v, -1, -1]`` — the identical convention
    ``scipy_delaunay`` applies via its KDTree. Returns a ``(Q, 3)`` int32
    mapping array with the same semantics as
    ``pix_indexes_for_sub_slim_index_delaunay_from``.

    When ``return_simplex_indexes`` is true, also return the containing
    simplex index for every query (or -1 outside the convex hull). Sibson
    interpolation uses this as the seed of its circumcircle-cavity walk, so
    point location is not repeated.

    Gradients
    ---------
    On the JAX path ``query_points`` and ``points`` are ``stop_gradient``-wrapped
    before the seed ``argmin`` and the walk. ``lax.while_loop`` has no
    reverse-mode rule, and none is wanted: this function returns only int32
    indices, which are piecewise-constant in the vertex and query positions —
    their true derivative is exactly zero away from the measure-zero
    re-wiring / triangle-crossing events, exactly the argument made for the
    frozen connectivity tables in the :func:`_jax_delaunay_tables` docstring.
    Every differentiable downstream quantity (the barycentric weights via
    ``pixel_weights_delaunay_from``, the dual areas, the split points, the
    Sibson weights) is recomputed from the *traced* arrays, so ``jax.grad``
    through the Delaunay likelihood is unaffected.
    """
    if xp is not np:
        import jax

        # See "Gradients" above: location is integer-valued, and while_loop is
        # not reverse-mode differentiable.
        query_points = jax.lax.stop_gradient(query_points)
        points = jax.lax.stop_gradient(points)

        seed, cur, done = _seed_and_walk_jax(
            query_points=query_points,
            points=points,
            simplices_padded=simplices_padded,
            simplex_neighbors=simplex_neighbors,
            vertex_simplex=vertex_simplex,
            chunk=DELAUNAY_LOCATE_CHUNK,
            walk_steps=DELAUNAY_WALK_STEPS,
        )

    else:

        seed = _nearest_vertex_seed_from(
            query_points, points, vertex_simplex=vertex_simplex, xp=xp
        )

        cur, done, _ = _walk_from_seed(
            query_points=query_points,
            seed=seed,
            points=points,
            simplices_padded=simplices_padded,
            simplex_neighbors=simplex_neighbors,
            vertex_simplex=vertex_simplex,
            xp=xp,
        )

    verts = simplices_padded[cur]
    fallback = xp.stack([seed, -xp.ones_like(seed), -xp.ones_like(seed)], axis=1)
    mappings = xp.where(done[:, None], verts, fallback).astype(xp.int32)

    if return_simplex_indexes:
        simplex_indexes = xp.where(done, cur, -1).astype(xp.int32)
        return mappings, simplex_indexes
    return mappings


def _dual_areas_padded_jnp(points, simplices_padded):
    """In-graph barycentric dual areas from the -1 padded simplex table.

    A masked scatter-add of ``triangle_area / 3`` into each of a triangle's
    three vertices, skipping the padded (-1) rows. Equivalent to
    ``barycentric_dual_area_from`` on the unpadded simplices, but written with
    ``.at[].add`` so it stays inside the JIT program and differentiable with
    respect to ``points``.
    """
    import jax.numpy as jnp

    valid = simplices_padded[:, 0] >= 0
    s = simplices_padded.clip(min=0)
    p0, p1, p2 = points[s[:, 0]], points[s[:, 1]], points[s[:, 2]]
    tri_cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (
        p1[:, 1] - p0[:, 1]
    ) * (p2[:, 0] - p0[:, 0])
    contrib = jnp.where(valid, 0.5 * jnp.abs(tri_cross) / 3.0, 0.0)
    areas = jnp.zeros(points.shape[0], dtype=points.dtype)
    for k in range(3):
        areas = areas.at[s[:, k]].add(contrib)
    return areas


def jax_delaunay(points, query_points, areas_factor=0.5):
    """JAX-path Delaunay construction. Only the qhull triangulation runs on
    the host (via ``pure_callback``); point location, dual areas and split
    points run inside the JIT program. The return contract (values, shapes,
    dtypes and -1 padding conventions) is identical to ``scipy_delaunay``.
    """
    import jax.numpy as jnp

    simplices_padded, simplex_neighbors, vertex_simplex = _jax_delaunay_tables(points)

    # dual areas via masked scatter-add over the padded simplices
    areas = _dual_areas_padded_jnp(points, simplices_padded)

    split_points = split_points_from(
        points=points,
        area_weights=areas_factor * jnp.sqrt(areas),
        xp=jnp,
    )

    # Data grid and split-cross points are located in ONE walk: the walk is
    # latency-bound, so a single while_loop over the concatenated queries costs
    # roughly one walk instead of two. Split points are still seeded at their
    # own nearest vertex (not their parent vertex): a split point can land
    # outside the hull, and the fallback must then match scipy_delaunay's
    # KDTree nearest-vertex assignment.
    n_query = query_points.shape[0]
    all_mappings = pix_indexes_delaunay_walk_from(
        query_points=jnp.concatenate([query_points, split_points]),
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=simplex_neighbors,
        vertex_simplex=vertex_simplex,
        xp=jnp,
    )
    mappings = all_mappings[:n_query]
    splitted_mappings = all_mappings[n_query:]

    return points, simplices_padded, mappings, split_points, splitted_mappings, areas


def barycentric_dual_area_from(
    mesh_grid,  # (N_pix, 2) vertex positions
    simplices,  # (N_tri, 3) triangle vertex indices
    xp=np,  # xp = np or jnp
):
    """
    Compute barycentric dual area for each vertex in a Delaunay triangulation.

    Dual area A_i = sum over triangles containing vertex i of (triangle_area / 3).

    Parameters
    ----------
    mesh_grid : (N_pix, 2)
        Coordinates of all mesh vertices.
    simplices : (N_tri, 3)
        Vertex indices for each triangle.
    xp : module
        numpy or jax.numpy

    Returns
    -------
    dual_area : (N_pix,)
        Barycentric dual area for each vertex.
    """

    # -------------------------------
    # gather triangle vertices
    # -------------------------------
    p0 = mesh_grid[simplices[:, 0]]  # (N_tri, 2)
    p1 = mesh_grid[simplices[:, 1]]
    p2 = mesh_grid[simplices[:, 2]]

    # -------------------------------
    # triangle areas
    # -------------------------------
    # parallelogram area = |(p1 - p0) × (p2 - p0)|
    cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (
        p2[:, 0] - p0[:, 0]
    )

    tri_area = 0.5 * xp.abs(cross)  # (N_tri,)

    # each triangle contributes area/3 to 3 vertices
    contrib = tri_area / 3.0

    # -------------------------------
    # scatter-add into dual area array
    # -------------------------------
    N_pix = mesh_grid.shape[0]
    dual_area = xp.zeros(N_pix)

    # xp.add.at works for np and jnp
    for k in range(3):
        xp.add.at(dual_area, simplices[:, k], contrib)

    return dual_area


def pix_indexes_for_sub_slim_index_delaunay_from(
    data_grid,  # (N_sub, 2)
    simplex_index_for_sub_slim_index,  # (N_sub,)
    pix_indexes_for_simplex_index,  # (M, 3)
    delaunay_points,  # (N_pix, 2)
):

    N_sub = data_grid.shape[0]

    inside_mask = simplex_index_for_sub_slim_index >= 0
    outside_mask = ~inside_mask

    # ---------------------------
    # Preallocate output
    # ---------------------------
    out = np.full((N_sub, 3), -1, dtype=np.int32)

    # ---------------------------
    # Case 1: Inside simplex (fast gather)
    # ---------------------------
    if inside_mask.any():
        out[inside_mask] = pix_indexes_for_simplex_index[
            simplex_index_for_sub_slim_index[inside_mask]
        ]

    # ---------------------------
    # Case 2: Outside → KDTree NN
    # ---------------------------
    if outside_mask.any():
        # Only a vertex of the triangulation, as in `_nearest_vertex_seed_from`.
        in_triangulation = np.zeros(len(delaunay_points), dtype=bool)
        in_triangulation[pix_indexes_for_simplex_index] = True
        vertexes = np.flatnonzero(in_triangulation)

        out[outside_mask, 0] = vertexes[
            nearest_vertex_kdtree_from(
                query_points=data_grid[outside_mask],
                points=np.asarray(delaunay_points)[vertexes],
            )
        ]

    out = out.astype(np.int32)

    return out


def scipy_delaunay_matern(points_np, query_points_np):
    """
    Minimal SciPy Delaunay callback for Matérn regularization.

    Returns only what’s needed for mapping, plus the dual areas:
      - points (tri.points)
      - simplices_padded
      - mappings: integer array of pixel indices for each query point,
        typically of shape (Q, 3), where each row gives the indices of the
        Delaunay mesh vertices ("pixels") associated with that query point.
      - areas: the barycentric dual area of every vertex. Matérn
        regularization does not need them (there are no split points), but the
        magnification quadrature does, so they are returned here too
        (PyAutoArray#524).
    """
    from scipy.spatial import Delaunay

    max_simplices = 2 * points_np.shape[0]

    # --- Delaunay mesh ---
    tri = Delaunay(points_np)

    points = tri.points.astype(points_np.dtype)
    simplices = tri.simplices.astype(np.int32)

    # --- Pad simplices to fixed shape for JAX ---
    simplices_padded = -np.ones((max_simplices, 3), dtype=np.int32)
    simplices_padded[: simplices.shape[0]] = simplices

    # --- find_simplex for query points ---
    simplex_idx = simplex_indexes_from(tri, query_points_np)  # (Q,)

    mappings = pix_indexes_for_sub_slim_index_delaunay_from(
        data_grid=query_points_np,
        simplex_index_for_sub_slim_index=simplex_idx,
        pix_indexes_for_simplex_index=simplices,
        delaunay_points=points_np,
    )

    areas = barycentric_dual_area_from(
        points,
        simplices,
        xp=np,
    )

    return points, simplices_padded, mappings, areas


def jax_delaunay_matern(points, query_points):
    """JAX-path Matérn variant: qhull-only callback + JAX point location,
    returning the same minimal (points, simplices_padded, mappings, areas)
    contract as ``scipy_delaunay_matern``."""
    import jax.numpy as jnp

    simplices_padded, simplex_neighbors, vertex_simplex = _jax_delaunay_tables(points)

    mappings = pix_indexes_delaunay_walk_from(
        query_points=query_points,
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=simplex_neighbors,
        vertex_simplex=vertex_simplex,
        xp=jnp,
    )

    areas = _dual_areas_padded_jnp(points, simplices_padded)

    return points, simplices_padded, mappings, areas


def triangle_area_xp(c0, c1, c2, xp):
    """
    Twice triangle area using vector cross product magnitude.
    Calling via xp ensures NumPy or JAX backend operation.
    """
    v0 = c1 - c0  # (..., 2)
    v1 = c2 - c0
    cross = v0[..., 0] * v1[..., 1] - v0[..., 1] * v1[..., 0]
    return xp.abs(cross)


def pixel_weights_delaunay_from(
    data_grid,  # (N_sub, 2)
    mesh_grid,  # (N_pix, 2)
    pix_indexes_for_sub_slim_index,  # (N_sub, 3), padded with -1
    xp=np,  # backend: np (default) or jnp
):
    """
    XP-compatible (NumPy/JAX) version of pixel_weights_delaunay_from.

    Computes barycentric weights for Delaunay triangle interpolation.
    """

    N_sub = pix_indexes_for_sub_slim_index.shape[0]

    # -----------------------------
    # CASE MASKS
    # -----------------------------
    # If pix_indexes_for_sub_slim_index[sub][1] == -1 → NOT in simplex
    has_simplex = pix_indexes_for_sub_slim_index[:, 1] != -1  # (N_sub,)

    # -----------------------------
    # GATHER TRIANGLE VERTICES
    # -----------------------------
    # Clip negatives (for padded entries) so that indexing doesn't crash
    safe_indices = pix_indexes_for_sub_slim_index.clip(min=0)

    # (N_sub, 3, 2)
    vertices = mesh_grid[safe_indices]

    p0 = vertices[:, 0]  # (N_sub, 2)
    p1 = vertices[:, 1]
    p2 = vertices[:, 2]

    # Query points
    q = data_grid  # (N_sub, 2)

    # -----------------------------
    # TRIANGLE AREAS (barycentric numerators)
    # -----------------------------
    a0 = triangle_area_xp(p1, p2, q, xp)
    a1 = triangle_area_xp(p0, p2, q, xp)
    a2 = triangle_area_xp(p0, p1, q, xp)

    area_sum = a0 + a1 + a2

    # (N_sub, 3)
    eps = xp.asarray(1e-12, dtype=area_sum.dtype)
    den = xp.where(xp.abs(area_sum) > eps, area_sum, 1.0)  # avoid 0 in denominator

    weights_bary = xp.stack([a0, a1, a2], axis=1) / den[:, None]

    # If degenerate, set weights to 0 (or something sensible)
    degenerate = xp.abs(area_sum) <= eps
    weights_bary = xp.where(degenerate[:, None], 0.0, weights_bary)

    # -----------------------------
    # NEAREST-NEIGHBOUR CASE
    # -----------------------------
    # For no-simplex: weight = [1,0,0]
    weights_nn = xp.stack(
        [
            xp.ones(N_sub),
            xp.zeros(N_sub),
            xp.zeros(N_sub),
        ],
        axis=1,
    )

    # -----------------------------
    # SELECT BETWEEN CASES
    # -----------------------------
    pixel_weights = xp.where(has_simplex[:, None], weights_bary, weights_nn)

    if xp is not np:
        mesh_is_finite = xp.isfinite(mesh_grid).all()
        pixel_weights = xp.where(mesh_is_finite, pixel_weights, xp.nan)

    return pixel_weights


class DelaunayInterface:

    def __init__(
        self,
        points,
        simplices,
        mappings,
        split_points,
        splitted_mappings,
        xp=np,
        dual_areas=None,
    ):
        """
        Parameters
        ----------
        dual_areas
            The barycentric dual area of every mesh vertex (the sum of
            ``triangle_area / 3`` over the triangles touching it), computed by
            whichever Delaunay construction built this interface -- in-graph on
            the JAX path, so it is safe to consume inside a ``jax.jit``.
            ``None`` for interfaces built without them (e.g. the
            natural-neighbour interface in ``sibson.py``), in which case the
            mesh geometry falls back to a host-side computation.
        """

        self.points = points
        self.simplices = simplices
        self.mappings = mappings
        self.split_points = split_points
        self.splitted_mappings = splitted_mappings
        self.dual_areas = dual_areas

        self.xp = xp

    @cached_property
    def sizes(self):
        return self.xp.sum(self.mappings >= 0, axis=1).astype(np.int32)

    @cached_property
    def splitted_sizes(self):
        return self.xp.sum(self.splitted_mappings >= 0, axis=1).astype(np.int32)


class InterpolatorDelaunay(AbstractInterpolator):

    # A data point on a Delaunay vertex (or edge) has zero barycentric weights whose vertices depend on which
    # surrounding triangle is chosen, and scipy and the JAX walk choose differently, so zero-weight entries must
    # not count towards adaptive pixel signals (PyAutoArray#627).
    exclude_zero_weight_mappings = True

    # Those zero weights are often rounding errors instead of exactly zero, and `jax.jit` rounds differently from
    # NumPy. On traced lens grids the rounding errors are at most 1e-12, and a genuine weight is below 1e-9 only
    # about once per 5e7 mapping entries, so this tolerance separates the two (PyAutoArray#769).
    zero_weight_tolerance = 1.0e-9

    def __init__(
        self,
        mesh,
        mesh_grid,
        data_grid,
        adapt_data: np.ndarray = None,
        xp=np,
    ):
        """
        An irregular 2D grid of (y,x) coordinates which represents both a Delaunay triangulation and Voronoi mesh.

        The input irregular `2D` grid represents both of the following quantities:

        - The corners of the Delaunay triangulles used to construct a Delaunay triangulation.
        - The centers of a Voronoi pixels used to constract a Voronoi mesh.

        These reflect the closely related geometric properties of the Delaunay and Voronoi grids, whereby the corner
        points of Delaunay triangles by definition represent the centres of the corresponding Voronoi mesh.

        Different pixelizations, mappers and regularization schemes combine the Delaunay and Voronoi
        geometries in different ways to perform an Inversion. Thus, having all geometric methods contained in the
        single class here is necessary.

        The input `grid` of source pixel centres is ordered arbitrarily, given that there is no regular pattern
        for a Delaunay triangulation and Voronoi mesh's indexing to follow.

        This class is used in conjuction with the `inversion/pixelizations` package to create Voronoi meshs
        and mappers that perform an `Inversion`.

        Parameters
        ----------
        values
            The grid of (y,x) coordinates corresponding to the Delaunay triangle corners and Voronoi pixel centres.
        """

        super().__init__(
            mesh=mesh,
            mesh_grid=mesh_grid,
            data_grid=data_grid,
            adapt_data=adapt_data,
            xp=xp,
        )

    @property
    def dual_areas(self):
        """
        The barycentric dual area of every mesh vertex, taken from the Delaunay
        construction that already ran for the mappings -- so it is free here,
        and on the JAX path it is an in-graph value safe to use inside a
        ``jax.jit``.

        Subclasses that build no Delaunay tables (the kNN interpolators)
        override this with ``None``, which makes the mesh geometry compute the
        dual areas host-side only if something actually asks for them.
        """
        return self.delaunay.dual_areas

    @cached_property
    def mesh_geometry(self):

        from autoarray.inversion.mesh.mesh_geometry.delaunay import (
            MeshGeometryDelaunay,
        )

        return MeshGeometryDelaunay(
            mesh=self.mesh,
            mesh_grid=self.mesh_grid,
            data_grid=self.data_grid,
            dual_areas=self.dual_areas,
            xp=self._xp,
        )

    @cached_property
    def mesh_grid_xy(self):
        """
        The default convention in `scipy.spatial` is to represent 2D coordinates as (x,y) pairs, whereas PyAutoArray
        represents 2D coordinates as (y,x) pairs.

        Therefore, this property simply converts the (y,x) grid of irregular coordinates into an (x,y) grid.
        """
        return self._xp.stack(
            [self.mesh_grid.array[:, 0], self.mesh_grid.array[:, 1]]
        ).T

    @cached_property
    def delaunay(self) -> "scipy.spatial.Delaunay":
        """
        Returns a `scipy.spatial.Delaunay` object from the 2D (y,x) grid of irregular coordinates, which correspond to
        the corner of every triangle of a Delaunay triangulation.

        This object contains numerous attributes describing a Delaunay triangulation. PyAutoArray uses the `ridge_points`
        attribute to determine the neighbors of every Voronoi pixel and the `vertices`, `regions` and `point_region`
        properties to determine the Voronoi pixel areas.

        There are numerous exceptions that `scipy.spatial.Voronoi` may raise when the input grid of coordinates used
        to compute the Voronoi mesh are ill posed. These exceptions are caught and combined into a single
        `MeshException`, which helps exception handling in the `inversion` package.
        """

        if not self.mesh.skip_areas:

            if self._xp.__name__.startswith("jax"):

                import jax.numpy as jnp

                points, simplices, mappings, split_points, splitted_mappings, areas = (
                    jax_delaunay(
                        points=self.mesh_grid_xy,
                        query_points=self.data_grid.over_sampled.array,
                        areas_factor=self.mesh.areas_factor,
                    )
                )

            else:

                points, simplices, mappings, split_points, splitted_mappings, areas = (
                    scipy_delaunay(
                        points_np=self.mesh_grid_xy,
                        query_points_np=self.data_grid.over_sampled.array,
                        areas_factor=self.mesh.areas_factor,
                    )
                )

        else:

            if self._xp.__name__.startswith("jax"):

                import jax.numpy as jnp

                points, simplices, mappings, areas = jax_delaunay_matern(
                    points=self.mesh_grid_xy,
                    query_points=self.data_grid.over_sampled.array,
                )

            else:

                points, simplices, mappings, areas = scipy_delaunay_matern(
                    points_np=self.mesh_grid_xy,
                    query_points_np=self.data_grid.over_sampled.array,
                )

            split_points = None
            splitted_mappings = None

        return DelaunayInterface(
            points=points,
            simplices=simplices,
            mappings=mappings,
            split_points=split_points,
            splitted_mappings=splitted_mappings,
            xp=self._xp,
            dual_areas=areas,
        )

    @property
    def split_points(self) -> np.ndarray:
        """
        For every 2d (y,x) coordinate corresponding to a Voronoi pixel centre, this property splits them into a cross
        of four coordinates in the vertical and horizontal directions. The function therefore returns a irregular
        2D grid with four times the number of (y,x) coordinates.

        The distance between each centre and the 4 cross points is given by half the square root of its Voronoi
        pixel area.

        The reason for creating this grid is that the cross points allow one to estimate the gradient of the value of
        the Voronoi mesh, once the Voronoi pixels have values associated with them (e.g. after using the Voronoi
        mesh to fit data and perform an `Inversion`).

        The grid returned by this function is used by certain regularization schemes in the `Inversion` module to apply
        gradient regularization to an `Inversion` using a Delaunay triangulation or Voronoi mesh.
        """
        return self.delaunay.split_points

    @cached_property
    def _mappings_sizes_weights(self):
        """
        Computes the following three quantities describing the mappings between of every sub-pixel in the masked data
        and pixel in the `Delaunay` pixelization.

        - `pix_indexes_for_sub_slim_index`: the mapping of every data pixel (given its `sub_slim_index`)
        to pixelization pixels (given their `pix_indexes`).

        - `pix_sizes_for_sub_slim_index`: the number of mappings of every data pixel to pixelization pixels.

        - `pix_weights_for_sub_slim_index`: the interpolation weights of every data pixel's pixelization
        pixel mapping

        These are packaged into the attributes `mappings`, `sizes` and `weights`.

        The `sub_slim_index` refers to the masked data sub-pixels and `pix_indexes` the pixelization pixel indexes,
        for example:

        - `pix_indexes_for_sub_slim_index[0, 0] = 2`: The data's first (index 0) sub-pixel maps to the RectangularRTUAdaptDensity
        pixelization's third (index 2) pixel.

        - `pix_indexes_for_sub_slim_index[2, 0] = 4`: The data's third (index 2) sub-pixel maps to the RectangularRTUAdaptDensity
        pixelization's fifth (index 4) pixel.

        The second dimension of the array `pix_indexes_for_sub_slim_index`, which is 0 in both examples above, is used
        for cases where a data pixel maps to more than one pixelization pixel.

        For a `Delaunay` pixelization each data pixel maps to 3 Delaunay triangles with interpolation, for example:

        - `pix_indexes_for_sub_slim_index[0, 0] = 2`: The data's first (index 0) sub-pixel maps to the Delaunay
        pixelization's third (index 2) pixel.

        - `pix_indexes_for_sub_slim_index[0, 1] = 5`: The data's first (index 0) sub-pixel also maps to the Delaunay
        pixelization's sixth (index 5) pixel.

        - `pix_indexes_for_sub_slim_index[0, 2] = 8`: The data's first (index 0) sub-pixel also maps to the Delaunay
        pixelization's ninth (index 8) pixel.

        The interpolation weights of these multiple mappings are stored in the array `pix_weights_for_sub_slim_index`.

        For the Delaunay pixelization these mappings are calculated using the Scipy spatial library
        (see `mapper_numba_util.pix_indexes_for_sub_slim_index_delaunay_from`).
        """
        mappings = self.delaunay.mappings.astype("int")
        sizes = self.delaunay.sizes.astype("int")

        weights = pixel_weights_delaunay_from(
            data_grid=self.data_grid.over_sampled.array,
            mesh_grid=self.mesh_grid.array,
            pix_indexes_for_sub_slim_index=mappings,
            xp=self._xp,
        )

        return mappings, sizes, weights

    @cached_property
    def _mappings_sizes_weights_split(self):
        """
        The property `_mappings_sizes_weightss` property describes the calculation of the mapping attributes, which contains
        numpy arrays describing how data-points and mapper pixels map to one another and the weights of these mappings.

        For certain regularization schemes (e.g. `ConstantSplit`, `AdaptSplit`) regularization uses
        mappings which are split in a cross configuration in order to factor in the derivative of the mapper
        reconstruction.

        This property returns a unique set of mapping values used for these regularization schemes which compute
        mappings and weights at each point on the split cross.
        """
        splitted_weights = pixel_weights_delaunay_from(
            data_grid=self.delaunay.split_points,
            mesh_grid=self.mesh_grid.array,
            pix_indexes_for_sub_slim_index=self.delaunay.splitted_mappings.astype(
                "int"
            ),
            xp=self._xp,
        )

        append_line_int = np.zeros((len(splitted_weights), 1), dtype="int") - 1
        append_line_float = np.zeros((len(splitted_weights), 1), dtype="float")

        mappings = self._xp.hstack(
            (self.delaunay.splitted_mappings.astype(self._xp.int32), append_line_int)
        )
        sizes = self.delaunay.splitted_sizes.astype(self._xp.int32)
        weights = self._xp.hstack((splitted_weights, append_line_float))

        return mappings, sizes, weights
