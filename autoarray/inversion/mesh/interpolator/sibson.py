"""NumPy and JAX implementations of Sibson natural-neighbour interpolation.

The Delaunay connectivity still comes from the small qhull callback used by
``delaunay.py``.  Everything depending continuously on the mesh and query
coordinates -- circumcircles, cavity traversal, natural-neighbour areas from the cavity boundary
(PyAutoArray#610), normalization and stencil compaction -- is array code and therefore differentiable by JAX.

``InterpolatorDelaunayNN`` exposes the implementation through the public
``mesh.DelaunayNN`` mesh.  Overflow and degeneracy diagnostics remain part of
the internal interface: a row that overflows a fixed-shape cap or has a
degenerate cavity falls back to the barycentric weights of its own seed simplex
(PyAutoArray#722) instead of using a truncated Sibson stencil; the NumPy
reference, the numba kernel and the JAX path apply the identical fallback.
"""

import os

import numpy as np
from autonerves import cached_property

from autoarray.inversion.mesh.interpolator.delaunay import (
    DELAUNAY_LOCATE_CHUNK,
    DelaunayInterface,
    InterpolatorDelaunay,
    _jax_delaunay_tables,
    barycentric_dual_area_from,
    pix_indexes_delaunay_walk_from,
    pix_indexes_for_sub_slim_index_delaunay_from,
    simplex_indexes_from,
    walk_tables_from,
)
from autoarray.inversion.regularization.regularization_util import (
    split_points_from,
)
from autoarray.util.lazy_jit import lazy_jit

# Fixed-shape production caps. The workspace mass-model audit (101 traced
# Hilbert meshes, including split points) observed maxima of 25 cavity
# triangles and 27 natural neighbours. Caps 16 and 24 overflowed; 32 was the
# smallest tested safe shape. See
# autolens_workspace_test/scripts/misc/jax_assertions/delaunay_nn_caps.py.
SIBSON_MAX_CAVITY_TRIANGLES = 32
SIBSON_MAX_NEIGHBORS = 32

# The options of ``DelaunayNN``; the first of each is the default.
SPLIT_AREAS = ("triangles", "voronoi", "distance")
OUTSIDE_HULL = ("vertex", "edge")

# Natural-neighbour areas within this fraction of the total are round-off around a true zero (e.g. a
# cocircular neighbour): they are snapped to exactly 0 before normalising, so the NumPy, JAX and numba bodies
# (which sum in different orders) select the same support. An area below minus SIBSON_NEGATIVE_AREA_TOLERANCE
# times the total cannot come from round-off and marks the row degenerate (PyAutoArray#610).
SIBSON_ZERO_AREA_TOLERANCE = 1.0e-12
SIBSON_NEGATIVE_AREA_TOLERANCE = 1.0e-10


def _positive_int_env(name, raw):
    """Parse a positive-integer environment override; ``None`` when unset."""
    if raw is None:
        return None
    message = f"{name} must be a positive integer, got {raw!r}"
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(message) from error
    if value <= 0:
        raise ValueError(message)
    return value


def _bool_env(name, raw):
    """Parse a ``"0"``/``"1"`` environment override; ``None`` when unset."""
    if raw is None:
        return None
    if raw not in ("0", "1"):
        raise ValueError(f"{name} must be '0' or '1', got {raw!r}")
    return raw == "1"


# ``jax.lax.map`` block size for the JAX Sibson query loop, bound onto the mesh
# as ``DelaunayNN.query_chunk``.  It is a MEMORY GUARD and nothing else: it
# bounds the ``(C, 3, 2)`` per-query intermediates of the cavity -- the
# new circumcentres of the cavity-boundary edges and the per-edge area terms, of
# order 15-25 kB per query per lane at cap 32 -- so the live footprint stays bounded
# when the likelihood is vmapped over many live points.
#
# It is emphatically not a speed knob to be kept small.  The walk and the two
# cavity loops inside a chunk are latency-bound, so each extra chunk serialises
# another complete set of kernel launches: halving the chunk roughly doubles
# the launch count of the pass (issue #532).  Raise it as far as device memory
# allows for the mesh and vmap batch in use.
#
# The default is the A100 sweep of issue #532 (2026-09-08, RAL
# ``euclid-ral-gpu-2``, NVIDIA A100 80GB PCIe, fp64, jobs 342321/342322 and the
# array 342323_[0-3]; autolens_profiling
# ``results/notes/delaunay_nn_launch_latency.md``).  Cell: the HST imaging
# DelaunayNN likelihood breakdown, Hilbert-1500 mesh, MGE-60 lens light,
# ConstantSplit regularization, 17,980 over-sampled data queries + 6,000 split
# points, ``--split-setup --vmap-batch 16``.  Measured params->H prefix and the
# peak ``nvidia-smi`` memory sampled through the whole run at vmap 16:
#
#   chunk | params->H unbatched | params->H per call @vmap 16 | peak VRAM
#     256 |            88.29 ms |                    23.07 ms | 41,495 MiB
#     512 |            52.21 ms |                    18.24 ms | 41,503 MiB
#    1024 |            35.32 ms |                    19.57 ms | 41,503 MiB
#    2048 |            27.22 ms |                    19.13 ms | 41,503 MiB
#    4096 |            24.66 ms |                    16.45 ms | 41,503 MiB
#
# (control, ``main`` at ``d7c96762``, chunk 256: 143.90 ms / 24.32 ms /
# 41,495 MiB.  The eager ``EXPECTED_LOG_EVIDENCE_HST = 29144.581944`` pin held
# on every row, so the chunk is bit-neutral as designed.)
#
# 4096 is fastest on both readings and the VRAM clause of the sweep's decision
# rule turned out uninformative: the ~41.5 GiB plateau is identical at every
# chunk *and* on the control, because it is the vmap-16 dense inversion block,
# not the cavity intermediates.  The guard arithmetic says why there is room --
# ``(C, 3, 2)`` fp64 intermediates at ~25 kB per query per lane over 4096
# queries x 16 lanes is ~1.6 GB, ~2 % of an 80 GB card.
#
# Set ``PYAUTO_SIBSON_QUERY_CHUNK`` (a positive integer) to override the
# default at import time.  That is both how the sweep above was run without
# editing source and the escape hatch for a smaller GPU or a much larger cell:
# lower it until the ``(C, 3, 2)`` intermediates fit, at a proportional cost in
# sequential ``lax.map`` trips.
SIBSON_QUERY_CHUNK = 4096

_QUERY_CHUNK_OVERRIDE = _positive_int_env(
    "PYAUTO_SIBSON_QUERY_CHUNK", os.environ.get("PYAUTO_SIBSON_QUERY_CHUNK")
)
if _QUERY_CHUNK_OVERRIDE is not None:
    SIBSON_QUERY_CHUNK = _QUERY_CHUNK_OVERRIDE

# Candidate-edge loop strategy inside the cavity walk
# (:func:`_cavity_triangle_indexes_jax`).  The three edges of a cavity triangle
# are either unrolled at trace time or run through a 3-trip ``fori_loop``.  The
# two are BIT-IDENTICAL -- the same ``add_candidate`` calls for edges 0, 1, 2 in
# that order, so the same cavity insertion order and therefore the same stencil
# column order and the same floating-point summation order downstream (verified
# against a frozen reference of every ``jax_delaunay_nn`` output).  They differ
# only in how the program is emitted, and which is faster is a property of the
# backend, so it is decided at trace time:
#
#   * accelerator -- the cavity walk is launch-latency bound, and unrolling the
#     inner loop removes ~28% of the kernel launches per chunk (1,244 -> 892 on
#     the A100 HST / Hilbert-1500 cell, issue #532), so unroll.
#   * CPU -- there is no launch cost to remove, and the unrolled body is three
#     times the code inside a 32-trip loop.  Measured with an interleaved
#     in-process paired A/B of ``jax_delaunay_nn`` (N=1500, Q=17,980 data +
#     6,000 split, fp64, warm median of 25-30 alternating rounds): rolled
#     566.0 / 567.8 ms vs unrolled 614.4 / 614.7 ms, i.e. the rolled loop is
#     ~8-9% faster.  The same harness reads 0.998 between two copies of
#     identical code, so that gap is real, and the standing no-CPU-slowdown
#     constraint keeps the loop rolled here.
#
# ``PYAUTO_SIBSON_UNROLL_CANDIDATES`` ("1" or "0") forces one strategy for
# benchmarking; unset means decide from ``jax.default_backend()``.
SIBSON_UNROLL_CANDIDATES = _bool_env(
    "PYAUTO_SIBSON_UNROLL_CANDIDATES",
    os.environ.get("PYAUTO_SIBSON_UNROLL_CANDIDATES"),
)


def _sibson_unroll_candidates():
    """Whether to unroll the cavity walk's three candidate edges.

    ``SIBSON_UNROLL_CANDIDATES`` (the environment override) wins when set;
    otherwise every backend but CPU unrolls.  See the comment above.
    """
    if SIBSON_UNROLL_CANDIDATES is not None:
        return SIBSON_UNROLL_CANDIDATES

    import jax

    return jax.default_backend() != "cpu"


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def circumcircles_from(a, b, c, xp=np):
    """Return circumcentres, squared radii and validity for point triples.

    The leading dimensions of ``a``, ``b`` and ``c`` are broadcast normally;
    the final dimension is the two Cartesian coordinates.
    """
    ba = b - a
    ca = c - a
    denominator = 2.0 * _cross(ba, ca)
    scale = xp.maximum(
        xp.maximum(xp.sum(ba * ba, axis=-1), xp.sum(ca * ca, axis=-1)),
        xp.asarray(1.0, dtype=a.dtype),
    )
    tolerance = 32.0 * xp.finfo(a.dtype).eps * scale
    valid = xp.abs(denominator) > tolerance
    safe_denominator = xp.where(valid, denominator, 1.0)

    ba2 = xp.sum(ba * ba, axis=-1)
    ca2 = xp.sum(ca * ca, axis=-1)
    offset = (
        xp.stack(
            [
                ba2 * ca[..., 1] - ca2 * ba[..., 1],
                ba[..., 0] * ca2 - ca[..., 0] * ba2,
            ],
            axis=-1,
        )
        / safe_denominator[..., None]
    )
    centre = a + offset
    radius_squared = xp.sum(offset * offset, axis=-1)

    centre = xp.where(valid[..., None], centre, 0.0)
    radius_squared = xp.where(valid, radius_squared, 0.0)
    return centre, radius_squared, valid


def delaunay_circumcircles_from(points, simplices_padded, xp=np):
    """Circumcircles for fixed-shape, -1-padded Delaunay simplices."""
    simplex_valid = (simplices_padded >= 0).all(axis=1)
    safe_simplices = simplices_padded.clip(min=0)
    vertices = points[safe_simplices]
    centres, radii_squared, circle_valid = circumcircles_from(
        vertices[:, 0], vertices[:, 1], vertices[:, 2], xp=xp
    )
    valid = simplex_valid & circle_valid
    centres = xp.where(valid[:, None], centres, 0.0)
    radii_squared = xp.where(valid, radii_squared, 0.0)
    return centres, radii_squared, valid


def _contains_query(
    triangle_index,
    query,
    circumcentres,
    circumradii_squared,
    circumcircle_valid,
    xp,
    elementwise=False,
):
    """Whether ``query`` lies inside (or on, to round-off) the circumcircle of ``triangle_index``.

    ``elementwise=True`` accepts an array of triangle indexes and returns one boolean per index.
    """
    safe_index = xp.maximum(triangle_index, 0)
    delta = circumcentres[safe_index] - query
    distance_squared = xp.sum(delta * delta, axis=-1) if elementwise else xp.sum(delta * delta)
    radius_squared = circumradii_squared[safe_index]
    tolerance = 64.0 * xp.finfo(query.dtype).eps * xp.maximum(radius_squared, 1.0)
    return (
        (triangle_index >= 0)
        & circumcircle_valid[safe_index]
        & (distance_squared <= radius_squared + tolerance)
    )


def _cavity_triangle_indexes_numpy(
    query,
    seed_simplex,
    simplex_neighbors,
    circumcentres,
    circumradii_squared,
    circumcircle_valid,
    max_cavity_triangles,
):
    cavity = np.full(max_cavity_triangles, -1, dtype=np.int32)
    if seed_simplex < 0:
        return cavity, np.int32(0), np.bool_(False)

    cavity[0] = seed_simplex
    count = 1
    overflow = False

    for position in range(max_cavity_triangles):
        if position >= count:
            break
        triangle_index = cavity[position]
        for candidate in simplex_neighbors[triangle_index]:
            if candidate < 0 or candidate in cavity[:count]:
                continue
            if not _contains_query(
                candidate,
                query,
                circumcentres,
                circumradii_squared,
                circumcircle_valid,
                np,
            ):
                continue
            if count == max_cavity_triangles:
                overflow = True
            else:
                cavity[count] = candidate
                count += 1

    return cavity, np.int32(count), np.bool_(overflow)


def _cavity_triangle_indexes_jax(
    query,
    seed_simplex,
    simplex_neighbors,
    circumcentres,
    circumradii_squared,
    circumcircle_valid,
    max_cavity_triangles,
    unroll_candidates,
):
    import jax
    import jax.numpy as jnp

    safe_seed = jnp.maximum(seed_simplex, 0)
    cavity = -jnp.ones((max_cavity_triangles,), dtype=jnp.int32)
    cavity = cavity.at[0].set(safe_seed)
    initial_count = jnp.where(seed_simplex >= 0, 1, 0).astype(jnp.int32)

    def process_triangle(position, carry):
        cavity, count, overflow = carry
        active = position < count
        triangle_index = cavity[position].clip(min=0)
        candidates = simplex_neighbors[triangle_index]

        def add_candidate(edge, inner_carry):
            cavity, count, overflow = inner_carry
            candidate = candidates[edge]
            unseen = ~jnp.any(cavity == candidate)
            contained = _contains_query(
                candidate,
                query,
                circumcentres,
                circumradii_squared,
                circumcircle_valid,
                jnp,
            )
            accepted = active & unseen & contained
            has_space = count < max_cavity_triangles
            add = accepted & has_space
            write_index = jnp.minimum(count, max_cavity_triangles - 1)
            old_value = cavity[write_index]
            cavity = cavity.at[write_index].set(jnp.where(add, candidate, old_value))
            count = count + add.astype(jnp.int32)
            overflow = overflow | (accepted & ~has_space)
            return cavity, count, overflow

        # Unrolled or rolled by ``unroll_candidates``; the two are
        # bit-identical by construction (same calls, edges 0, 1, 2, same
        # order), and the choice is a backend performance question only --
        # see the comment on ``SIBSON_UNROLL_CANDIDATES``.
        carry = (cavity, count, overflow)
        if unroll_candidates:
            for edge in range(3):
                carry = add_candidate(edge, carry)
            return carry
        return jax.lax.fori_loop(0, 3, add_candidate, carry)

    return jax.lax.fori_loop(
        0,
        max_cavity_triangles,
        process_triangle,
        (cavity, initial_count, jnp.asarray(False)),
    )


def _sibson_single_from_tables(
    query,
    seed_simplex,
    outside_fallback_index,
    points,
    simplices_padded,
    simplex_neighbors,
    circumcentres,
    circumradii_squared,
    circumcircle_valid,
    max_cavity_triangles,
    max_neighbors,
    xp,
    unroll_candidates=False,
):
    if xp is np:
        cavity, cavity_size, overflow = _cavity_triangle_indexes_numpy(
            query=query,
            seed_simplex=int(seed_simplex),
            simplex_neighbors=simplex_neighbors,
            circumcentres=circumcentres,
            circumradii_squared=circumradii_squared,
            circumcircle_valid=circumcircle_valid,
            max_cavity_triangles=max_cavity_triangles,
        )
    else:
        cavity, cavity_size, overflow = _cavity_triangle_indexes_jax(
            query=query,
            seed_simplex=seed_simplex,
            simplex_neighbors=simplex_neighbors,
            circumcentres=circumcentres,
            circumradii_squared=circumradii_squared,
            circumcircle_valid=circumcircle_valid,
            max_cavity_triangles=max_cavity_triangles,
            unroll_candidates=unroll_candidates,
        )

    # Sibson weights from the Bowyer-Watson cavity BOUNDARY (PyAutoArray#610).
    #
    # The weight of natural neighbour v is the area of (new Voronoi cell of the query q) intersected with
    # (old Voronoi cell of v). That convex region is bounded by segments which each separate two sites, so its
    # area is a sum of terms 0.5 * cross(P - q, P' - q), every one local to a single cavity-triangle edge:
    #
    #   * cavity-interior edge (a, b) shared by cavity triangles T and T': the old Voronoi edge c(T) -> c(T')
    #     (stored circumcentres only), credited +b / -a;
    #   * cavity-boundary edge (a, b) of T: the a|b Voronoi edge's piece c(T) -> c_new(q, a, b) inside the new
    #     cell, credited +b / -a, plus the q|b and q|a bisector pieces from c_new(q, a, b) to the bisector
    #     midpoints m_b = (q + b) / 2 and m_a = (q + a) / 2. Splitting each q|v bisector segment at m_v (which
    #     lies on it) is exact and keeps every term local to one edge.
    #
    # (a, b) is the edge opposite vertex j taken counter-clockwise; a clockwise triangle negates all its terms.
    # The only circles through q, c_new(q, a, b), are formed on cavity-BOUNDARY edges. q lies strictly inside
    # the cavity, so it can be collinear with a boundary edge only when that edge is a convex-hull edge and q
    # lies on it. Internal edges through or near q (the square-centre diagonal) are never singular. The old
    # Watson decomposition formed a circle through q for every edge of every cavity triangle, including the
    # cavity-interior ones whose huge cancelling terms broke continuity and the partition of unity near edges.
    cavity_valid = cavity >= 0
    safe_cavity = cavity.clip(min=0)
    triangle_vertices = simplices_padded[safe_cavity].clip(min=0)  # (C, 3)
    vertices = points[triangle_vertices]  # (C, 3, 2)

    orientation = _cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    orientation_sign = xp.where(orientation < 0.0, -1.0, 1.0).astype(points.dtype)

    # Edge j joins a = vertex (j+1) % 3 -> b = vertex (j+2) % 3 and is shared with simplex_neighbors[:, j].
    a_index = triangle_vertices[:, [1, 2, 0]]
    b_index = triangle_vertices[:, [2, 0, 1]]
    a_points = vertices[:, [1, 2, 0], :]
    b_points = vertices[:, [2, 0, 1], :]
    other = simplex_neighbors[safe_cavity]  # (C, 3)

    # A neighbour of a cavity triangle is in the cavity exactly when the cavity walk's own circumcircle test
    # accepts it (the walk examines every neighbour), so re-evaluate that predicate rather than searching the
    # cavity list. Only an overflowed cavity can differ, and its row is failed (barycentric fallback) either way.
    other_in_cavity = _contains_query(
        other, query, circumcentres, circumradii_squared, circumcircle_valid, xp, elementwise=True
    )
    interior = cavity_valid[:, None] & other_in_cavity
    count_interior = interior & (safe_cavity[:, None] < other)  # each interior edge once
    boundary = cavity_valid[:, None] & ~other_in_cavity

    relative_centres = circumcentres[safe_cavity] - query  # (C, 2)
    relative_other_centres = circumcentres[other.clip(min=0)] - query  # (C, 3, 2)
    interior_term = 0.5 * _cross(relative_centres[:, None, :], relative_other_centres)

    query_for_edges = xp.broadcast_to(query, a_points.shape)
    new_centres, _, new_valid = circumcircles_from(
        a_points, b_points, query_for_edges, xp=xp
    )
    relative_new = new_centres - query
    boundary_term = 0.5 * _cross(relative_centres[:, None, :], relative_new)
    closure_b = 0.5 * _cross(relative_new, 0.5 * (b_points - query))
    closure_a = 0.5 * _cross(0.5 * (a_points - query), relative_new)

    usable_boundary = boundary & new_valid
    value_b = xp.where(count_interior, interior_term, 0.0) + xp.where(
        usable_boundary, boundary_term + closure_b, 0.0
    )
    value_a = xp.where(count_interior, -interior_term, 0.0) + xp.where(
        usable_boundary, -boundary_term + closure_a, 0.0
    )
    value_b = orientation_sign[:, None] * value_b
    value_a = orientation_sign[:, None] * value_a

    # A boundary edge without a circle through q: on a hull edge, q lies on that edge (the hull-edge rule
    # below); anywhere else it cannot happen for a valid cavity and the row is marked degenerate.
    collinear_boundary = boundary & ~new_valid
    hull_collinear = collinear_boundary & (other < 0)
    interior_collinear = collinear_boundary & (other >= 0)

    # Pre-sum the edge credits per triangle vertex: vertex i is b of edge (i + 1) % 3 and a of edge (i + 2) % 3.
    vertex_values = value_b[:, [1, 2, 0]] + value_a[:, [2, 0, 1]]  # (C, 3)

    flat_vertices = triangle_vertices.reshape(-1)
    flat_contributions = vertex_values.reshape(-1)
    flat_valid = xp.broadcast_to(cavity_valid[:, None], triangle_vertices.shape).reshape(-1)
    sentinel = points.shape[0]
    sortable_vertices = xp.where(flat_valid, flat_vertices, sentinel)
    sortable_contributions = xp.where(flat_valid, flat_contributions, 0.0)

    # Compact the at-most 3*C vertex credits without allocating an N-vertex vector per query: equal vertex ids
    # become adjacent after the small fixed-size sort and are scatter-added into consecutive groups.
    order = xp.argsort(sortable_vertices)
    sorted_vertices = sortable_vertices[order]
    sorted_contributions = sortable_contributions[order]
    sorted_valid = sorted_vertices < sentinel
    group_start = sorted_valid & xp.concatenate(
        [
            xp.ones((1,), dtype=bool),
            sorted_vertices[1:] != sorted_vertices[:-1],
        ]
    )
    group = xp.cumsum(group_start.astype(xp.int32)) - 1
    unique_count = xp.sum(group_start).astype(xp.int32)

    compact_weights = xp.zeros(flat_vertices.shape[0], dtype=points.dtype)
    if xp is np:
        np.add.at(
            compact_weights,
            group,
            np.where(sorted_valid, sorted_contributions, 0.0),
        )
        start_positions = np.flatnonzero(group_start)
        compact_indexes = np.full(flat_vertices.shape[0], -1, dtype=np.int32)
        compact_indexes[: len(start_positions)] = sorted_vertices[start_positions]
    else:
        compact_weights = compact_weights.at[group].add(
            xp.where(sorted_valid, sorted_contributions, 0.0)
        )
        start_positions = xp.nonzero(
            group_start, size=flat_vertices.shape[0], fill_value=0
        )[0]
        compact_indexes = xp.where(
            xp.arange(flat_vertices.shape[0]) < unique_count,
            sorted_vertices[start_positions],
            -1,
        ).astype(xp.int32)

    inside = seed_simplex >= 0
    seed_vertices = simplices_padded[xp.maximum(seed_simplex, 0)].clip(min=0)
    seed_points = points[seed_vertices]
    seed_distances_squared = xp.sum((seed_points - query[None, :]) ** 2, axis=1)
    local_vertex = seed_vertices[xp.argmin(seed_distances_squared)]
    coordinate_scale = xp.maximum(
        xp.maximum(xp.max(xp.abs(query)), xp.max(xp.abs(points[seed_vertices]))),
        1.0,
    )
    vertex_tolerance = (64.0 * xp.finfo(points.dtype).eps * coordinate_scale) ** 2
    on_vertex = inside & (xp.min(seed_distances_squared) <= vertex_tolerance)

    on_hull_edge = inside & (~on_vertex) & xp.any(hull_collinear)

    fallback_index = xp.where(on_vertex, local_vertex, outside_fallback_index)
    use_fallback = (~inside) | on_vertex

    # Each neighbour's area is >= 0 in exact arithmetic. Snap round-off-sized values (true zeros, e.g. a
    # cocircular neighbour) to exactly 0 BEFORE normalising, so every backend selects the same support; a
    # clearly negative area is an inconsistency and marks the row degenerate.
    total = xp.sum(compact_weights)
    magnitude = xp.abs(total)
    significant_negative = xp.any(compact_weights < -SIBSON_NEGATIVE_AREA_TOLERANCE * magnitude)
    compact_weights = xp.where(
        compact_weights <= SIBSON_ZERO_AREA_TOLERANCE * magnitude, 0.0, compact_weights
    )

    weight_sum = xp.sum(compact_weights)
    degenerate = (
        inside
        & (~on_vertex)
        & (~on_hull_edge)
        & (
            xp.any(interior_collinear)
            | significant_negative
            | (~xp.isfinite(total))
            | (xp.abs(weight_sum) <= xp.finfo(points.dtype).tiny)
        )
    )
    safe_sum = xp.where(
        xp.abs(weight_sum) > xp.finfo(points.dtype).tiny, weight_sum, 1.0
    )
    compact_weights = compact_weights / safe_sum

    compact_length = flat_vertices.shape[0]
    if max_neighbors <= compact_length:
        mappings = compact_indexes[:max_neighbors]
        weights = compact_weights[:max_neighbors]
    else:
        padding = max_neighbors - compact_length
        mappings = xp.pad(compact_indexes, (0, padding), constant_values=-1)
        weights = xp.pad(compact_weights, (0, padding))

    selected_valid = (xp.arange(max_neighbors) < unique_count) & (weights > 0.0)
    mappings = xp.where(selected_valid, mappings, -1).astype(xp.int32)
    weights = xp.where(selected_valid, weights, 0.0)

    # Consumers read only the first `size` entries, so move the selected ones to the front (stably, keeping
    # the vertex order): a zero-area neighbour between two selected ones must not leave a -1 hole.
    if xp is np:
        front = np.argsort(~selected_valid, kind="stable")
    else:
        front = xp.argsort(~selected_valid, stable=True)
    mappings = mappings[front]
    weights = weights[front]

    fallback_mappings = -xp.ones((max_neighbors,), dtype=xp.int32)
    fallback_weights = xp.zeros((max_neighbors,), dtype=points.dtype)
    if xp is np:
        fallback_mappings[0] = int(fallback_index)
        fallback_weights[0] = 1.0
    else:
        fallback_mappings = fallback_mappings.at[0].set(fallback_index)
        fallback_weights = fallback_weights.at[0].set(1.0)
    mappings = xp.where(use_fallback, fallback_mappings, mappings)
    weights = xp.where(use_fallback, fallback_weights, weights)
    size = xp.where(use_fallback, 1, xp.sum(selected_valid)).astype(xp.int32)

    # Hull-edge rule. On a convex-hull edge the new Voronoi cell is unbounded and Sibson coordinates reduce to
    # linear interpolation between the edge's endpoints, which is also the limit approached from inside (the
    # deviation is O(distance)). It applies ONLY on hull edges: on an internal edge the boundary formulation
    # above is regular and keeps the off-edge natural neighbours (the square centre gets 1/4 each).
    hull_edge = xp.argmax(hull_collinear.reshape(-1))
    hull_a = a_index.reshape(-1)[hull_edge]
    hull_b = b_index.reshape(-1)[hull_edge]
    hull_a_point = points[hull_a]
    edge_vector = points[hull_b] - hull_a_point
    edge_length_squared = xp.sum(edge_vector * edge_vector)
    safe_edge_length_squared = xp.where(edge_length_squared > 0.0, edge_length_squared, 1.0)
    along = xp.clip(
        xp.sum((query - hull_a_point) * edge_vector) / safe_edge_length_squared, 0.0, 1.0
    )
    edge_mappings = -xp.ones((max_neighbors,), dtype=xp.int32)
    edge_weights = xp.zeros((max_neighbors,), dtype=points.dtype)
    if xp is np:
        edge_mappings[:2] = (hull_a, hull_b)
        edge_weights[:2] = (1.0 - along, along)
    else:
        edge_mappings = edge_mappings.at[:2].set(xp.stack([hull_a, hull_b]).astype(xp.int32))
        edge_weights = edge_weights.at[:2].set(xp.stack([1.0 - along, along]))
    mappings = xp.where(on_hull_edge, edge_mappings, mappings)
    weights = xp.where(on_hull_edge, edge_weights, weights)
    size = xp.where(on_hull_edge, 2, size).astype(xp.int32)

    neighbor_overflow = (
        inside & (~on_vertex) & (~on_hull_edge) & (unique_count > max_neighbors)
    )
    overflow = overflow | neighbor_overflow
    failed = overflow | degenerate

    # Barycentric fallback (PyAutoArray#722). A failed row -- a cavity or neighbour table overflowed its fixed
    # cap, or the cavity was inconsistent (degenerate) -- has no trustworthy Sibson stencil, so it takes the plain
    # barycentric weights of the query in its own seed simplex: the triangle-local interpolant, which like Sibson
    # is a partition of unity, exact on linear fields and interpolating at the vertices. (It replaced NaN weights,
    # PyAutoArray#629, which reached the regularization matrix and occasionally segfaulted SciPy's SuperLU.)
    #
    # Vertex i's weight is the signed area of the sub-triangle (q, v_{i+1}, v_{i+2}); the signs are fixed by the
    # sign of their sum (twice the simplex's signed area), negatives (round-off just outside) are clipped to 0,
    # and the kept weights are normalised by their own sum. The numba kernel evaluates the identical scalar
    # expressions in the same order, so the two bodies agree bit-for-bit (JAX to ~1 ulp: XLA may contract or
    # reorder the arithmetic; mappings and sizes exactly). Every division is guarded with a safe
    # denominator so neither branch of the `where` below can put a NaN into a JAX gradient.
    seed_relative = seed_points - query[None, :]  # (3, 2), vertex order of simplices_padded[seed]
    sub_areas = xp.stack(
        [
            seed_relative[1, 0] * seed_relative[2, 1] - seed_relative[1, 1] * seed_relative[2, 0],
            seed_relative[2, 0] * seed_relative[0, 1] - seed_relative[2, 1] * seed_relative[0, 0],
            seed_relative[0, 0] * seed_relative[1, 1] - seed_relative[0, 1] * seed_relative[1, 0],
        ]
    )  # (3,): twice the signed area of (q, v1, v2), (q, v2, v0), (q, v0, v1)
    sub_area_total = sub_areas[0] + sub_areas[1] + sub_areas[2]
    sub_area_sign = xp.where(sub_area_total < 0.0, -1.0, 1.0).astype(points.dtype)
    signed_sub_areas = sub_area_sign * sub_areas
    clipped_sub_areas = xp.where(signed_sub_areas > 0.0, signed_sub_areas, 0.0)
    clipped_total = clipped_sub_areas[0] + clipped_sub_areas[1] + clipped_sub_areas[2]
    barycentric_valid = clipped_total > xp.finfo(points.dtype).tiny
    safe_clipped_total = xp.where(barycentric_valid, clipped_total, 1.0)
    barycentric_weights = clipped_sub_areas / safe_clipped_total
    barycentric_keep = barycentric_valid & (barycentric_weights > 0.0)

    # Kept weights front-packed in vertex order, like the Sibson selection (no -1 holes). A zero-area seed simplex
    # (nothing kept) maps to its nearest vertex instead.
    barycentric_mappings = xp.where(barycentric_keep, seed_vertices, -1).astype(xp.int32)
    barycentric_weights = xp.where(barycentric_keep, barycentric_weights, 0.0)
    if xp is np:
        barycentric_front = np.argsort(~barycentric_keep, kind="stable")
    else:
        barycentric_front = xp.argsort(~barycentric_keep, stable=True)
    barycentric_mappings = barycentric_mappings[barycentric_front]
    barycentric_weights = barycentric_weights[barycentric_front]
    barycentric_size = xp.sum(barycentric_keep).astype(xp.int32)

    nearest_mappings = xp.stack(
        [local_vertex.astype(xp.int32), -xp.ones((), dtype=xp.int32), -xp.ones((), dtype=xp.int32)]
    )
    nearest_weights = xp.stack(
        [xp.ones((), dtype=points.dtype), xp.zeros((), dtype=points.dtype), xp.zeros((), dtype=points.dtype)]
    )
    barycentric_mappings = xp.where(barycentric_size > 0, barycentric_mappings, nearest_mappings)
    barycentric_weights = xp.where(barycentric_size > 0, barycentric_weights, nearest_weights)
    barycentric_size = xp.where(barycentric_size > 0, barycentric_size, 1).astype(xp.int32)

    if max_neighbors <= 3:
        failed_mappings = barycentric_mappings[:max_neighbors]
        failed_weights = barycentric_weights[:max_neighbors]
        barycentric_size = xp.minimum(barycentric_size, max_neighbors).astype(xp.int32)
    else:
        failed_mappings = xp.pad(barycentric_mappings, (0, max_neighbors - 3), constant_values=-1)
        failed_weights = xp.pad(barycentric_weights, (0, max_neighbors - 3))

    # Outside the hull a row cannot fail (it has no cavity), but keep its outside fallback should it ever do so.
    failed_mappings = xp.where(inside, failed_mappings, fallback_mappings)
    failed_weights = xp.where(inside, failed_weights, fallback_weights)
    barycentric_size = xp.where(inside, barycentric_size, 1).astype(xp.int32)

    mappings = xp.where(failed, failed_mappings, mappings).astype(xp.int32)
    weights = xp.where(failed, failed_weights, weights)
    size = xp.where(failed, barycentric_size, size).astype(xp.int32)

    return mappings, size, weights, cavity_size, overflow, degenerate


_SIBSON_NUMBA_CACHE: dict = {}


def _sibson_use_numba():
    """Whether the NumPy Sibson path dispatches to the numba kernel.

    True when numba is importable and ``general.yaml`` ``numba: use_numba`` is
    true (the default when the config cannot be read).  Otherwise the NumPy
    path keeps the per-query Python reference loop.
    """
    try:
        from autonerves import conf

        use_numba = conf.instance["general"]["numba"]["use_numba"]
    except Exception:
        use_numba = True

    if not use_numba:
        return False

    try:
        import numba  # noqa: F401
    except ImportError:
        # Not installed, or installed against an incompatible NumPy.
        return False

    return True


def sibson_numba_kernel(parallel: bool = True):
    """
    Compile (once) the numba kernel evaluating every Sibson query in parallel.

    The kernel is a line-by-line port of :func:`_sibson_single_from_tables`
    (NumPy branch) with ``prange`` over queries: the same cavity walk and
    containment tolerance, the same cavity-boundary area terms (PyAutoArray#610)
    in the same edge order, the same on-vertex / hull-edge / outside-mesh fallbacks,
    degeneracy and overflow diagnostics, and the same padding of unused slots.
    Each block of queries owns its scratch arrays (allocated once per block, reset
    per query, so the ``parallel=False`` build does not allocate per query) and each
    query writes only its own output row, so the parallel loop needs neither a
    reduction nor a lock.

    Two details are reproduced deliberately rather than approximated:

    * the per-vertex grouping inserts the at-most ``3 * C`` per-triangle-vertex
      credits into a small sorted list (ascending vertex id, summed in cavity
      order), which is the reference's ``argsort`` + ``np.add.at`` grouping up
      to the order equal vertex ids are summed in, so weights agree to rounding
      (parity tests: <= 1e-12), not bit-for-bit;
    * the total and normalising sums run over the live entries only, in one
      pass; round-off-sized areas are snapped to zero with the reference's
      relative tolerances, so both bodies select the same support.

    The jitted functions live at module level in ``_sibson_numba``, which is
    imported only here, so ``import numba`` stays off the library import path
    (``numba_util.jit`` cannot express ``parallel=True``) while numba's
    on-disk cache still hits across processes -- closures built inside this
    function recompiled in every new process.

    Parameters
    ----------
    parallel
        The ``parallel=True`` (``prange``) kernel, or its ``parallel=False``
        compilation of the same body (identical results), which search worker
        processes use; see :func:`autoarray.numba_util.parallel_kernel_allowed`.

    Returns
    -------
    The compiled kernel ``(query_points, seeds, fallbacks, points,
    simplices_padded, simplex_neighbors, circumcentres, circumradii_squared,
    circumcircle_valid, max_cavity_triangles, max_neighbors)`` returning the six
    arrays of :func:`sibson_mappings_weights_from_tables`.
    """
    if parallel in _SIBSON_NUMBA_CACHE:
        return _SIBSON_NUMBA_CACHE[parallel]

    from autoarray.inversion.mesh.interpolator import _sibson_numba

    kernel = (
        _sibson_numba._sibson_from_tables_parallel
        if parallel
        else _sibson_numba._sibson_from_tables_serial
    )
    _SIBSON_NUMBA_CACHE[parallel] = kernel
    return kernel


def _sibson_numba_eligible(query_points, points):
    """Float64 inputs only: the kernel hard-codes the float64 tolerances."""
    return (
        np.asarray(query_points).dtype == np.float64
        and np.asarray(points).dtype == np.float64
    )


def _sibson_mappings_weights_numba(
    query_points,
    points,
    simplices_padded,
    simplex_neighbors,
    simplex_indexes,
    outside_fallback_indexes,
    circumcircles,
    max_cavity_triangles,
    max_neighbors,
):
    """
    NumPy-path Sibson tables from the numba kernel: the parallel one, or the serial one in a
    search worker process (:func:`autoarray.numba_util.parallel_kernel_allowed`).
    """
    from autoarray import numba_util

    circumcentres, circumradii_squared, circumcircle_valid = circumcircles
    kernel = sibson_numba_kernel(parallel=numba_util.parallel_kernel_allowed())
    return kernel(
        np.ascontiguousarray(query_points, dtype=np.float64),
        np.ascontiguousarray(simplex_indexes, dtype=np.int64),
        np.ascontiguousarray(outside_fallback_indexes, dtype=np.int64),
        np.ascontiguousarray(points, dtype=np.float64),
        np.ascontiguousarray(simplices_padded, dtype=np.int64),
        np.ascontiguousarray(simplex_neighbors, dtype=np.int64),
        np.ascontiguousarray(circumcentres, dtype=np.float64),
        np.ascontiguousarray(circumradii_squared, dtype=np.float64),
        np.ascontiguousarray(circumcircle_valid, dtype=np.bool_),
        int(max_cavity_triangles),
        int(max_neighbors),
    )


def _sibson_mappings_weights_numpy_reference(
    query_points,
    points,
    simplices_padded,
    simplex_neighbors,
    simplex_indexes,
    outside_fallback_indexes,
    circumcircles,
    max_cavity_triangles,
    max_neighbors,
):
    """NumPy-path Sibson tables from the per-query Python reference loop.

    The parity oracle for :func:`sibson_numba_kernel` and the fallback when
    numba is unavailable or disabled in ``general.yaml``.
    """
    circumcentres, circumradii_squared, circumcircle_valid = circumcircles
    rows = [
        _sibson_single_from_tables(
            query=query,
            seed_simplex=seed,
            outside_fallback_index=fallback,
            points=points,
            simplices_padded=simplices_padded,
            simplex_neighbors=simplex_neighbors,
            circumcentres=circumcentres,
            circumradii_squared=circumradii_squared,
            circumcircle_valid=circumcircle_valid,
            max_cavity_triangles=max_cavity_triangles,
            max_neighbors=max_neighbors,
            xp=np,
        )
        for query, seed, fallback in zip(
            query_points, simplex_indexes, outside_fallback_indexes
        )
    ]
    return tuple(np.stack(values) for values in zip(*rows))


@lazy_jit(static_argnames=("max_cavity_triangles", "max_neighbors", "unroll_candidates"))
def _sibson_chunks_jax(
    chunk_inputs,
    points,
    simplices_padded,
    simplex_neighbors,
    circumcircles,
    max_cavity_triangles,
    max_neighbors,
    unroll_candidates,
):
    """The loops of :func:`sibson_mappings_weights_from_tables` on the JAX path.

    Under :func:`~autoarray.util.lazy_jit.lazy_jit` so that eager calls
    (``Analysis.fit_for_visualization``) compile the loops once, not every call.
    ``unroll_candidates`` is an argument, not read from the module inside the
    loop, because the compiled program would not see it change.
    """
    import jax
    import jax.numpy as jnp

    circumcentres, circumradii_squared, circumcircle_valid = circumcircles

    def single(query, seed_simplex, outside_fallback_index):
        return _sibson_single_from_tables(
            query=query,
            seed_simplex=seed_simplex,
            outside_fallback_index=outside_fallback_index,
            points=points,
            simplices_padded=simplices_padded,
            simplex_neighbors=simplex_neighbors,
            circumcentres=circumcentres,
            circumradii_squared=circumradii_squared,
            circumcircle_valid=circumcircle_valid,
            max_cavity_triangles=max_cavity_triangles,
            max_neighbors=max_neighbors,
            xp=jnp,
            unroll_candidates=unroll_candidates,
        )

    batched_single = jax.vmap(single)
    return jax.lax.map(lambda args: batched_single(*args), chunk_inputs)


def sibson_mappings_weights_from_tables(
    query_points,
    points,
    simplices_padded,
    simplex_neighbors,
    simplex_indexes,
    outside_fallback_indexes,
    max_cavity_triangles=SIBSON_MAX_CAVITY_TRIANGLES,
    max_neighbors=SIBSON_MAX_NEIGHBORS,
    query_chunk=SIBSON_QUERY_CHUNK,
    circumcircles=None,
    xp=np,
):
    """Calculate fixed-shape Sibson mappings and weights from Delaunay tables.

    Loop structure (and why the chunk exists)
    -----------------------------------------
    On the JAX path this is three nested loops: a ``jax.lax.map`` over
    ``query_chunk``-sized blocks of queries, a ``fori_loop`` of
    ``max_cavity_triangles`` trips walking the insertion cavity
    (:func:`_cavity_triangle_indexes_jax`), and the three candidate edges of
    each cavity triangle -- the last of which is unrolled.  Only the outer
    ``lax.map`` is sequential *in the queries*: every chunk re-runs the whole
    cavity walk, so the kernel-launch count of one call is roughly
    ``ceil(Q / query_chunk)`` times the launches of a single chunk.  With the
    cavity loop dominating that per-chunk count, a small chunk multiplies a
    latency-bound program rather than saving time, which is why
    ``query_chunk`` is documented as a memory guard on the ``(C, 3, 2)``
    per-cavity intermediates and nothing else (issue #532).  The NumPy path
    ignores ``query_chunk`` entirely: it runs every query through the parallel
    numba kernel (:func:`sibson_numba_kernel`) when numba is available and
    ``general.yaml`` ``numba: use_numba`` is true, and otherwise loops over
    queries in Python (:func:`_sibson_single_from_tables`, the parity
    reference).

    Parameters
    ----------
    circumcircles
        Optional precomputed ``(centres, radii_squared, valid)`` triple for
        ``simplices_padded``, as returned by
        :func:`delaunay_circumcircles_from`.  They depend only on the frozen
        simplex table, so a caller interpolating several query sets against
        one mesh (``jax_delaunay_nn``) computes them once and passes them in.
        ``None`` computes them here, which is what every other caller does.

    Returns
    -------
    mappings, sizes, weights
        Mapper-compatible arrays with at most ``max_neighbors`` unique source
        vertices per query.
    cavity_sizes, cavity_overflow, degenerate
        Diagnostics.  A row that overflows either cap or has a degenerate
        (inconsistent) cavity is flagged here and its ``mappings``/``sizes``/
        ``weights`` are the barycentric weights of the query in its own seed
        simplex (positive weights only, front-packed, ``-1``/``0`` padding),
        rather than a truncated Sibson stencil (PyAutoArray#722; NaN before).
    """
    if circumcircles is None:
        circumcircles = delaunay_circumcircles_from(points, simplices_padded, xp=xp)

    if xp is np:
        numpy_kwargs = dict(
            query_points=query_points,
            points=points,
            simplices_padded=simplices_padded,
            simplex_neighbors=simplex_neighbors,
            simplex_indexes=simplex_indexes,
            outside_fallback_indexes=outside_fallback_indexes,
            circumcircles=circumcircles,
            max_cavity_triangles=max_cavity_triangles,
            max_neighbors=max_neighbors,
        )
        if _sibson_use_numba() and _sibson_numba_eligible(query_points, points):
            return _sibson_mappings_weights_numba(**numpy_kwargs)
        return _sibson_mappings_weights_numpy_reference(**numpy_kwargs)

    query_count = query_points.shape[0]
    pad = (-query_count) % query_chunk
    padded_queries = xp.concatenate(
        [query_points, xp.zeros((pad, 2), dtype=query_points.dtype)]
    )
    padded_simplex_indexes = xp.concatenate(
        [simplex_indexes, -xp.ones((pad,), dtype=xp.int32)]
    )
    padded_fallback_indexes = xp.concatenate(
        [outside_fallback_indexes, xp.zeros((pad,), dtype=xp.int32)]
    )

    chunk_inputs = (
        padded_queries.reshape(-1, query_chunk, 2),
        padded_simplex_indexes.reshape(-1, query_chunk),
        padded_fallback_indexes.reshape(-1, query_chunk),
    )
    outputs = _sibson_chunks_jax(
        chunk_inputs=chunk_inputs,
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=simplex_neighbors,
        circumcircles=circumcircles,
        max_cavity_triangles=max_cavity_triangles,
        max_neighbors=max_neighbors,
        unroll_candidates=_sibson_unroll_candidates(),
    )
    return tuple(
        output.reshape((-1,) + output.shape[2:])[:query_count] for output in outputs
    )


def jax_sibson(
    points,
    query_points,
    max_cavity_triangles=SIBSON_MAX_CAVITY_TRIANGLES,
    max_neighbors=SIBSON_MAX_NEIGHBORS,
    query_chunk=SIBSON_QUERY_CHUNK,
):
    """Prototype end-to-end JAX Sibson interpolation-table construction.

    Qhull supplies only integer connectivity through ``pure_callback``.  The
    returned floating-point weights retain gradients with respect to both
    ``points`` and ``query_points`` everywhere the natural-neighbour geometry
    is differentiable.
    """
    import jax.numpy as jnp

    simplices_padded, simplex_neighbors, vertex_simplex = _jax_delaunay_tables(points)
    delaunay_mappings, simplex_indexes = pix_indexes_delaunay_walk_from(
        query_points=query_points,
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=simplex_neighbors,
        vertex_simplex=vertex_simplex,
        xp=jnp,
        return_simplex_indexes=True,
    )
    outputs = sibson_mappings_weights_from_tables(
        query_points=query_points,
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=simplex_neighbors,
        simplex_indexes=simplex_indexes,
        outside_fallback_indexes=delaunay_mappings[:, 0],
        max_cavity_triangles=max_cavity_triangles,
        max_neighbors=max_neighbors,
        query_chunk=query_chunk,
        xp=jnp,
    )
    return (points, simplices_padded) + outputs


def sibson_mappings_weights_from(
    points_np,
    query_points_np,
    max_cavity_triangles=SIBSON_MAX_CAVITY_TRIANGLES,
    max_neighbors=SIBSON_MAX_NEIGHBORS,
):
    """NumPy Sibson ``(mappings, sizes, weights)`` of arbitrary query points on the Delaunay mesh of ``points_np``.

    Used to integrate the Sibson basis functions for ``MeshGeometryDelaunayNN.areas_for_magnification``.
    """
    from scipy.spatial import Delaunay

    triangle = Delaunay(points_np)
    points = triangle.points.astype(points_np.dtype)
    simplex_count = triangle.simplices.shape[0]
    simplices_padded = -np.ones((2 * points.shape[0], 3), dtype=np.int32)
    neighbors_padded = -np.ones_like(simplices_padded)
    simplices_padded[:simplex_count] = triangle.simplices.astype(np.int32)
    neighbors_padded[:simplex_count] = walk_tables_from(triangle)[0]

    simplex_indexes = simplex_indexes_from(triangle, query_points_np)
    delaunay_mappings = pix_indexes_for_sub_slim_index_delaunay_from(
        data_grid=query_points_np,
        simplex_index_for_sub_slim_index=simplex_indexes,
        pix_indexes_for_simplex_index=triangle.simplices,
        delaunay_points=points,
    )
    mappings, sizes, weights, _, _, _ = sibson_mappings_weights_from_tables(
        query_points=query_points_np,
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=neighbors_padded,
        simplex_indexes=simplex_indexes,
        outside_fallback_indexes=delaunay_mappings[:, 0],
        max_cavity_triangles=max_cavity_triangles,
        max_neighbors=max_neighbors,
        xp=np,
    )
    return mappings, sizes, weights


# The sum of `d^-4` over the other points of a square lattice of unit spacing.
SQUARE_LATTICE_SUM = 6.02681203


def distance_areas_from(points, xp=np):
    """The area of every mesh pixel, from its distances `d` to all the others: `sqrt(6.0268 / sum(d^-4))`.

    On a square lattice this is the area of a cell. It does not use the triangles, so it has no jumps, but it is
    smaller than the area of a cell where points are crowded on one side, as the nearest points dominate the sum.
    """
    squared = xp.sum((points[:, None, :] - points[None, :, :]) ** 2, axis=2)
    # A point itself, and any point which coincides with it, is left out of the sum.
    apart = squared > 0.0
    inverse = xp.where(apart, 1.0 / xp.where(apart, squared, 1.0) ** 2, 0.0)
    return xp.sqrt(SQUARE_LATTICE_SUM / xp.sum(inverse, axis=1))


def voronoi_areas_from(points, simplices_padded, simplex_neighbors, xp=np):
    """The area of the Voronoi cell of every mesh pixel, from the Delaunay triangles.

    Each triangle gives a vertex the area between it, the middles of its two edges and the circumcentre, which is
    negative if the circumcentre is beyond an edge. The sum over the triangles is the area of the cell. It does not
    jump when two triangles swap their shared edge, because their circumcentres then coincide.

    The cells of pixels on the hull are not bounded, so these have a third of the area of their triangles
    instead, as with ``barycentric_dual_area_from``. The area still jumps when a pixel joins or leaves the hull.
    """

    def add(values, indexes, updates):
        if xp is np:
            np.add.at(values, indexes, updates)
            return values
        return values.at[indexes].add(updates)

    valid = simplices_padded[:, 0] >= 0
    simplices = xp.where(simplices_padded < 0, 0, simplices_padded)
    vertices = [points[simplices[:, k]] for k in range(3)]

    double_area = xp.abs(
        _cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
    )
    valid_area = valid & (double_area > 0.0)
    double_area = xp.where(valid_area, double_area, 1.0)

    cells = xp.zeros(points.shape[0], dtype=points.dtype)
    thirds = xp.zeros(points.shape[0], dtype=points.dtype)
    hull = xp.zeros(points.shape[0], dtype=points.dtype)

    for k in range(3):
        k_1, k_2 = (k + 1) % 3, (k + 2) % 3
        a, b, c = vertices[k], vertices[k_1], vertices[k_2]
        cot_b = xp.sum((a - b) * (c - b), axis=1) / double_area
        cot_c = xp.sum((a - c) * (b - c), axis=1) / double_area
        cell = (
            xp.sum((a - b) ** 2, axis=1) * cot_c + xp.sum((a - c) ** 2, axis=1) * cot_b
        ) / 8.0
        cells = add(cells, simplices[:, k], xp.where(valid_area, cell, 0.0))
        thirds = add(
            thirds, simplices[:, k], xp.where(valid_area, double_area / 6.0, 0.0)
        )
        # The simplex opposite vertex k is missing, so the edge between the other two is on the hull.
        on_hull = xp.where(valid & (simplex_neighbors[:, k] < 0), 1.0, 0.0)
        hull = add(add(hull, simplices[:, k_1], on_hull), simplices[:, k_2], on_hull)

    return xp.where((hull > 0.0) | (cells <= 0.0), thirds, cells)


def split_areas_from(points, simplices_padded, simplex_neighbors, split_areas, xp=np):
    """The areas which set the size of the cross of split points around every mesh pixel (see ``DelaunayNN``)."""
    if split_areas == "voronoi":
        return voronoi_areas_from(points, simplices_padded, simplex_neighbors, xp=xp)
    if split_areas == "distance":
        return distance_areas_from(points, xp=xp)
    raise ValueError(f"split_areas must be one of {SPLIT_AREAS}, got {split_areas!r}")


def outside_at_hull_edge_from(
    query_points,
    points,
    simplices_padded,
    simplex_neighbors,
    simplex_indexes,
    mappings,
    sizes,
    weights,
    xp=np,
    chunk=DELAUNAY_LOCATE_CHUNK,
):
    """Replace the rows of the queries outside the hull by the interpolation at the nearest point of its boundary.

    That point is on an edge between two mesh vertices, where the Sibson interpolant is linear, so a query has
    two weights and they do not jump when it crosses the hull. The JAX path goes through the queries in chunks,
    which bounds the ``(chunk, N)`` distances to the edges in the same way as ``_nearest_vertex_seed_from``.
    """
    simplices = xp.where(simplices_padded < 0, 0, simplices_padded)
    starts = xp.concatenate([simplices[:, (k + 1) % 3] for k in range(3)])
    ends = xp.concatenate([simplices[:, (k + 2) % 3] for k in range(3)])
    on_hull = xp.concatenate(
        [(simplices_padded[:, 0] >= 0) & (simplex_neighbors[:, k] < 0) for k in range(3)]
    )

    # The hull has at most as many edges as there are mesh vertices.
    if xp is np:
        edges = np.nonzero(on_hull)[0]
        used = np.ones(edges.shape[0], dtype=bool)
    else:
        edges = xp.nonzero(on_hull, size=points.shape[0], fill_value=-1)[0]
        used = edges >= 0
    starts, ends = starts[edges], ends[edges]

    origin, along = points[starts], points[ends] - points[starts]
    squared_length = xp.sum(along**2, axis=1)
    squared_length = xp.where(used & (squared_length > 0.0), squared_length, 1.0)

    def nearest_from(queries):
        offset = queries[:, None, :] - origin[None, :, :]
        fraction = xp.clip(
            xp.sum(offset * along[None, :, :], axis=2) / squared_length, 0.0, 1.0
        )
        squared = xp.sum((offset - fraction[:, :, None] * along[None, :, :]) ** 2, axis=2)
        edge = xp.argmin(xp.where(used, squared, xp.inf), axis=1)
        return edge, xp.take_along_axis(fraction, edge[:, None], axis=1)[:, 0]

    if xp is np:
        outside = np.nonzero(simplex_indexes < 0)[0]
        mappings, sizes, weights = mappings.copy(), sizes.copy(), weights.copy()
        if outside.shape[0] == 0:
            return mappings, sizes, weights
        parts = [
            nearest_from(query_points[outside[i : i + chunk]])
            for i in range(0, outside.shape[0], chunk)
        ]
        edge = np.concatenate([part[0] for part in parts])
        fraction = np.concatenate([part[1] for part in parts])
        mappings[outside], weights[outside], sizes[outside] = -1, 0.0, 2
        mappings[outside, 0], mappings[outside, 1] = starts[edge], ends[edge]
        weights[outside, 0], weights[outside, 1] = 1.0 - fraction, fraction
        return mappings, sizes, weights

    import jax

    query_count = query_points.shape[0]
    padding = (-query_count) % chunk
    padded = xp.concatenate(
        [query_points, xp.zeros((padding, 2), dtype=query_points.dtype)]
    )
    edge, fraction = jax.lax.map(nearest_from, padded.reshape(-1, chunk, 2))
    edge = edge.reshape(-1)[:query_count]
    fraction = fraction.reshape(-1)[:query_count]

    row = xp.full_like(mappings, -1).at[:, 0].set(starts[edge].astype(mappings.dtype))
    row = row.at[:, 1].set(ends[edge].astype(mappings.dtype))
    row_weights = xp.zeros_like(weights).at[:, 0].set(1.0 - fraction)
    row_weights = row_weights.at[:, 1].set(fraction)

    outside = simplex_indexes < 0
    return (
        xp.where(outside[:, None], row, mappings),
        xp.where(outside, 2, sizes).astype(sizes.dtype),
        xp.where(outside[:, None], row_weights, weights),
    )


def scipy_delaunay_nn(
    points_np,
    query_points_np,
    areas_factor=0.5,
    max_cavity_triangles=SIBSON_MAX_CAVITY_TRIANGLES,
    max_neighbors=SIBSON_MAX_NEIGHBORS,
    query_chunk=SIBSON_QUERY_CHUNK,
    split_areas="triangles",
    outside_hull="vertex",
):
    """Build all NumPy tables required by ``InterpolatorDelaunayNN``."""
    from scipy.spatial import Delaunay

    triangle = Delaunay(points_np)
    points = triangle.points.astype(points_np.dtype)
    simplex_count = triangle.simplices.shape[0]

    simplices_padded = -np.ones((2 * points.shape[0], 3), dtype=np.int32)
    neighbors_padded = -np.ones_like(simplices_padded)
    simplices_padded[:simplex_count] = triangle.simplices.astype(np.int32)
    neighbors_padded[:simplex_count] = walk_tables_from(triangle)[0]

    def mappings_weights_for(query_points):
        simplex_indexes = simplex_indexes_from(triangle, query_points)
        delaunay_mappings = pix_indexes_for_sub_slim_index_delaunay_from(
            data_grid=query_points,
            simplex_index_for_sub_slim_index=simplex_indexes,
            pix_indexes_for_simplex_index=triangle.simplices,
            delaunay_points=points,
        )
        outputs = sibson_mappings_weights_from_tables(
            query_points=query_points,
            points=points,
            simplices_padded=simplices_padded,
            simplex_neighbors=neighbors_padded,
            simplex_indexes=simplex_indexes,
            outside_fallback_indexes=delaunay_mappings[:, 0],
            max_cavity_triangles=max_cavity_triangles,
            max_neighbors=max_neighbors,
            query_chunk=query_chunk,
            xp=np,
        )
        if outside_hull == "edge":
            outputs = (
                outside_at_hull_edge_from(
                    query_points,
                    points,
                    simplices_padded,
                    neighbors_padded,
                    simplex_indexes,
                    *outputs[:3],
                )
                + outputs[3:]
            )
        return outputs

    mappings, sizes, weights, cavity_sizes, overflow, degenerate = mappings_weights_for(
        query_points_np
    )

    if split_areas == "triangles":
        areas = barycentric_dual_area_from(
            mesh_grid=points,
            simplices=triangle.simplices,
            xp=np,
        )
    else:
        areas = split_areas_from(
            points, simplices_padded, neighbors_padded, split_areas, xp=np
        )
    split_points = split_points_from(
        points=points,
        area_weights=areas_factor * np.sqrt(areas),
        xp=np,
    )
    (
        splitted_mappings,
        splitted_sizes,
        splitted_weights,
        split_cavity_sizes,
        split_overflow,
        split_degenerate,
    ) = mappings_weights_for(split_points)

    return (
        points,
        simplices_padded,
        mappings,
        sizes,
        weights,
        split_points,
        splitted_mappings,
        splitted_sizes,
        splitted_weights,
        cavity_sizes,
        overflow,
        degenerate,
        split_cavity_sizes,
        split_overflow,
        split_degenerate,
    )


def jax_delaunay_nn(
    points,
    query_points,
    areas_factor=0.5,
    max_cavity_triangles=SIBSON_MAX_CAVITY_TRIANGLES,
    max_neighbors=SIBSON_MAX_NEIGHBORS,
    query_chunk=SIBSON_QUERY_CHUNK,
    split_areas="triangles",
    outside_hull="vertex",
):
    """Build all JAX tables required by ``InterpolatorDelaunayNN``.

    Qhull returns only fixed-shape integer connectivity through a stopped
    ``pure_callback``.  Point location, circumcircles, Sibson weights, dual
    areas, and split-cross coordinates all remain in the JAX graph.

    The data grid and the ``4N`` split-cross points are located *and*
    interpolated in ONE concatenated pass, the same pattern
    :func:`jax_delaunay` uses for its walk.  Both the visibility walk and the
    Sibson cavity loops are latency-bound, so two passes pay two full sets of
    kernel launches while one concatenated pass pays roughly one (issue #532).
    The circumcircles of the frozen simplex table do not depend on the
    queries, so they are computed once here and handed to
    :func:`sibson_mappings_weights_from_tables` instead of being recomputed
    per pass.  Split points are still seeded at their own nearest vertex and
    keep their own outside-hull fallback: concatenation changes only how many
    programs run, never a per-query result.
    """
    import jax.numpy as jnp

    simplices_padded, simplex_neighbors, vertex_simplex = _jax_delaunay_tables(points)

    valid = simplices_padded[:, 0] >= 0
    simplices = simplices_padded.clip(min=0)
    p0 = points[simplices[:, 0]]
    p1 = points[simplices[:, 1]]
    p2 = points[simplices[:, 2]]
    triangle_cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (
        p1[:, 1] - p0[:, 1]
    ) * (p2[:, 0] - p0[:, 0])
    contribution = jnp.where(valid, 0.5 * jnp.abs(triangle_cross) / 3.0, 0.0)
    areas = jnp.zeros(points.shape[0], dtype=points.dtype)
    for vertex_index in range(3):
        areas = areas.at[simplices[:, vertex_index]].add(contribution)

    if split_areas != "triangles":
        areas = split_areas_from(
            points, simplices_padded, simplex_neighbors, split_areas, xp=jnp
        )

    split_points = split_points_from(
        points=points,
        area_weights=areas_factor * jnp.sqrt(areas),
        xp=jnp,
    )

    n_query = query_points.shape[0]
    all_query_points = jnp.concatenate([query_points, split_points])

    delaunay_mappings, simplex_indexes = pix_indexes_delaunay_walk_from(
        query_points=all_query_points,
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=simplex_neighbors,
        vertex_simplex=vertex_simplex,
        xp=jnp,
        return_simplex_indexes=True,
    )

    circumcircles = delaunay_circumcircles_from(points, simplices_padded, xp=jnp)

    outputs = sibson_mappings_weights_from_tables(
        query_points=all_query_points,
        points=points,
        simplices_padded=simplices_padded,
        simplex_neighbors=simplex_neighbors,
        simplex_indexes=simplex_indexes,
        outside_fallback_indexes=delaunay_mappings[:, 0],
        max_cavity_triangles=max_cavity_triangles,
        max_neighbors=max_neighbors,
        query_chunk=query_chunk,
        circumcircles=circumcircles,
        xp=jnp,
    )

    if outside_hull == "edge":
        outputs = (
            outside_at_hull_edge_from(
                all_query_points,
                points,
                simplices_padded,
                simplex_neighbors,
                simplex_indexes,
                *outputs[:3],
                xp=jnp,
            )
            + outputs[3:]
        )

    (
        mappings,
        sizes,
        weights,
        cavity_sizes,
        overflow,
        degenerate,
    ) = (output[:n_query] for output in outputs)
    (
        splitted_mappings,
        splitted_sizes,
        splitted_weights,
        split_cavity_sizes,
        split_overflow,
        split_degenerate,
    ) = (output[n_query:] for output in outputs)

    return (
        points,
        simplices_padded,
        mappings,
        sizes,
        weights,
        split_points,
        splitted_mappings,
        splitted_sizes,
        splitted_weights,
        cavity_sizes,
        overflow,
        degenerate,
        split_cavity_sizes,
        split_overflow,
        split_degenerate,
    )


class DelaunayNNInterface(DelaunayInterface):
    """Fixed-shape natural-neighbour interpolation tables and diagnostics."""

    def __init__(
        self,
        points,
        simplices,
        mappings,
        sizes,
        weights,
        split_points,
        splitted_mappings,
        splitted_sizes,
        splitted_weights,
        cavity_sizes,
        overflow,
        degenerate,
        split_cavity_sizes,
        split_overflow,
        split_degenerate,
        xp=np,
    ):
        super().__init__(
            points=points,
            simplices=simplices,
            mappings=mappings,
            split_points=split_points,
            splitted_mappings=splitted_mappings,
            xp=xp,
        )
        self._sizes = sizes
        self.weights = weights
        self._splitted_sizes = splitted_sizes
        self.splitted_weights = splitted_weights
        self.cavity_sizes = cavity_sizes
        self.overflow = overflow
        self.degenerate = degenerate
        self.split_cavity_sizes = split_cavity_sizes
        self.split_overflow = split_overflow
        self.split_degenerate = split_degenerate

    @cached_property
    def sizes(self):
        return self._sizes.astype(np.int32)

    @cached_property
    def splitted_sizes(self):
        return self._splitted_sizes.astype(np.int32)


class InterpolatorDelaunayNN(InterpolatorDelaunay):
    """Delaunay-mesh interpolator using Sibson natural-neighbour weights.

    Connectivity is obtained from the same qhull callback as
    ``InterpolatorDelaunay``.  In JAX mode all floating-point geometry is
    autodifferentiable with respect to both mesh and query coordinates while
    the piecewise-constant connectivity is frozen.  Unlike triangle-local
    barycentric interpolation, Sibson coordinates agree through a Delaunay
    diagonal flip, removing the finite sign/jump seen when the mass model
    changes the triangulation.
    """

    # Sibson weights have their rounding errors set to exactly zero already (`SIBSON_ZERO_AREA_TOLERANCE`), and
    # genuine ones do fall below the barycentric tolerance, as they reach zero smoothly.
    zero_weight_tolerance = 0.0

    @cached_property
    def delaunay(self):
        kwargs = {
            "areas_factor": self.mesh.areas_factor,
            "max_cavity_triangles": self.mesh.max_cavity_triangles,
            "max_neighbors": self.mesh.max_neighbors,
            "query_chunk": self.mesh.query_chunk,
            "split_areas": self.mesh.split_areas_used,
            "outside_hull": self.mesh.outside_hull_used,
        }
        if self._xp.__name__.startswith("jax"):
            outputs = jax_delaunay_nn(
                points=self.mesh_grid_xy,
                query_points=self.data_grid.over_sampled.array,
                **kwargs,
            )
        else:
            outputs = scipy_delaunay_nn(
                points_np=self.mesh_grid_xy,
                query_points_np=self.data_grid.over_sampled.array,
                **kwargs,
            )

        return DelaunayNNInterface(*outputs, xp=self._xp)

    @cached_property
    def mesh_geometry(self):
        """
        Delaunay vertex geometry whose `areas_for_magnification` integrates this interpolator's own Sibson
        basis functions rather than using the barycentric dual areas (see `MeshGeometryDelaunayNN`).
        """
        from autoarray.inversion.mesh.mesh_geometry.delaunay import (
            MeshGeometryDelaunayNN,
        )

        return MeshGeometryDelaunayNN(
            mesh=self.mesh,
            mesh_grid=self.mesh_grid,
            data_grid=self.data_grid,
            dual_areas=self.dual_areas,
            xp=self._xp,
        )

    @cached_property
    def _mappings_sizes_weights(self):
        return (
            self.delaunay.mappings.astype(self._xp.int32),
            self.delaunay.sizes.astype(self._xp.int32),
            self.delaunay.weights,
        )

    @cached_property
    def _mappings_sizes_weights_split(self):
        # ``reg_split_from`` may need to insert the centre pixel when it is not
        # already in a split-point stencil, so retain one spare padded column.
        row_count = self.delaunay.splitted_mappings.shape[0]
        mappings = self._xp.hstack(
            (
                self.delaunay.splitted_mappings.astype(self._xp.int32),
                -self._xp.ones((row_count, 1), dtype=self._xp.int32),
            )
        )
        weights = self._xp.hstack(
            (
                self.delaunay.splitted_weights,
                self._xp.zeros((row_count, 1), dtype=self.delaunay.weights.dtype),
            )
        )
        return mappings, self.delaunay.splitted_sizes.astype(self._xp.int32), weights
