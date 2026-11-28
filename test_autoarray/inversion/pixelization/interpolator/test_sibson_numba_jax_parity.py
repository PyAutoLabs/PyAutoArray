"""
Parity of the numba Sibson kernel against the JAX path.

The NumPy path of ``sibson_mappings_weights_from_tables`` runs the numba kernel (its ``prange`` build, or the
serial build in a search worker process), the JAX path runs ``_sibson_single_from_tables`` under
``jax.lax.map`` / ``vmap``. Both are compared against the per-query NumPy reference elsewhere; this pins the
two production paths against each other directly, on the same random meshes as the reference parity tests and
on configurations where the barycentric fallback of failed rows fires (PyAutoArray#722).

Mappings, sizes, cavity sizes and the overflow / degenerate flags must agree exactly; weights to 1e-12 (the
numba kernel sums natural-neighbour areas in insertion order and XLA may reorder or contract arithmetic, so the
weights agree to rounding: max |numba - JAX| measured 4.1e-15 over all rows, 2.2e-16 on fallback rows).
"""

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("jax")

from autoarray import numba_util
from autoarray.inversion.mesh.interpolator import sibson
from autoarray.inversion.mesh.interpolator.delaunay import (
    pix_indexes_delaunay_walk_from,
    scipy_delaunay_tri_only,
)

NAMES = ("mappings", "sizes", "weights", "cavity_sizes", "overflow", "degenerate")


@pytest.fixture(params=["prange", "serial"])
def numba_build(request, monkeypatch):
    parallel = request.param == "prange"
    monkeypatch.setattr(numba_util, "parallel_kernel_allowed", lambda: parallel)
    return request.param


def _tables(points, query, max_cavity_triangles=32, max_neighbors=32):
    simplices, neighbors, vertex_simplex = scipy_delaunay_tri_only(points)
    delaunay_mappings, simplex_indexes = pix_indexes_delaunay_walk_from(
        query_points=query,
        points=points,
        simplices_padded=simplices,
        simplex_neighbors=neighbors,
        vertex_simplex=vertex_simplex,
        xp=np,
        return_simplex_indexes=True,
    )
    return dict(
        query_points=query,
        points=points,
        simplices_padded=simplices,
        simplex_neighbors=neighbors,
        simplex_indexes=simplex_indexes,
        outside_fallback_indexes=delaunay_mappings[:, 0],
        max_cavity_triangles=max_cavity_triangles,
        max_neighbors=max_neighbors,
    )


def _numba_outputs(kwargs):
    circumcircles = sibson.delaunay_circumcircles_from(
        kwargs["points"], kwargs["simplices_padded"], xp=np
    )
    return sibson._sibson_mappings_weights_numba(**kwargs, circumcircles=circumcircles)


def _jax_outputs(kwargs, jit=True):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    caps = {
        key: kwargs[key] for key in ("max_cavity_triangles", "max_neighbors")
    }
    arrays = {key: jnp.asarray(value) for key, value in kwargs.items() if key not in caps}

    def call(arrays):
        return sibson.sibson_mappings_weights_from_tables(
            **arrays, **caps, query_chunk=512, xp=jnp
        )

    outputs = jax.jit(call)(arrays) if jit else call(arrays)
    return tuple(np.asarray(output) for output in outputs)


def _assert_numba_jax_parity(numba_outputs, jax_outputs):
    assert len(numba_outputs) == len(jax_outputs) == 6
    for name, expected, actual in zip(NAMES, numba_outputs, jax_outputs):
        assert expected.shape == actual.shape, name
        if name == "weights":
            assert np.isfinite(expected).all() and np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-12)
        else:
            assert np.array_equal(expected, actual.astype(expected.dtype)), name


def _random_mesh(seed, point_count, query_count, query_extent):
    """The random meshes of ``test_sibson_numba.test__random_meshes__match_reference``."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(-1.0, 1.0, size=(point_count, 2))
    query = rng.uniform(-query_extent, query_extent, size=(query_count, 2))
    simplices, _, _ = scipy_delaunay_tri_only(points)
    simplices = simplices[(simplices >= 0).all(axis=1)][:20]
    edge_midpoints = 0.5 * (points[simplices[:, 0]] + points[simplices[:, 1]])
    return points, np.concatenate([query, points[:20], edge_midpoints])


@pytest.mark.parametrize(
    "seed, point_count, query_count, query_extent",
    [
        (0, 20, 200, 1.0),
        (1, 300, 1500, 1.3),
        (2, 100, 600, 0.8),
        (3, 1000, 1500, 1.2),
    ],
)
def test__random_meshes__numba_matches_jax_jit(
    seed, point_count, query_count, query_extent, numba_build
):
    points, query = _random_mesh(seed, point_count, query_count, query_extent)
    kwargs = _tables(points, query)

    _assert_numba_jax_parity(_numba_outputs(kwargs), _jax_outputs(kwargs, jit=True))


def test__random_mesh__numba_matches_jax_eager(numba_build):
    points, query = _random_mesh(1, 300, 1500, 1.3)
    kwargs = _tables(points, query)

    _assert_numba_jax_parity(_numba_outputs(kwargs), _jax_outputs(kwargs, jit=False))


@pytest.mark.parametrize(
    "max_cavity_triangles, max_neighbors",
    [(1, 3), (2, 32), (32, 4), (4, 4), (3, 40)],
)
def test__failing_rows__barycentric_fallback__numba_matches_jax_jit(
    max_cavity_triangles, max_neighbors, numba_build
):
    """The overflow parametrisations of ``test_sibson_numba``: most rows fail and take the barycentric
    fallback, which the numba kernel and JAX must produce identically."""
    rng = np.random.default_rng(5)
    points = rng.uniform(-1.0, 1.0, size=(200, 2))
    query = np.concatenate([rng.uniform(-1.1, 1.1, size=(600, 2)), points[:10]])
    kwargs = _tables(points, query, max_cavity_triangles, max_neighbors)

    numba_outputs = _numba_outputs(kwargs)
    assert (numba_outputs[4] | numba_outputs[5]).any()
    _assert_numba_jax_parity(numba_outputs, _jax_outputs(kwargs, jit=True))


def test__crowded_ring_at_production_caps__numba_matches_jax_jit(numba_build):
    """48 near-cocircular vertices overflow the production 32 / 32 caps for every query inside the ring."""
    rng = np.random.default_rng(0)
    angles = 2.0 * np.pi * np.arange(48) / 48
    radii = 1.5 * (1.0 + 1.0e-3 * rng.uniform(-1.0, 1.0, 48))
    ring = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
    frame = np.array(
        [[-4, -4], [-4, 4], [4, -4], [4, 4], [0, 4.2], [0, -4.2], [4.2, 0], [-4.2, 0]],
        dtype=float,
    )
    points = np.concatenate([ring, frame])
    query = np.random.default_rng(2).uniform(-3.5, 3.5, size=(400, 2))
    kwargs = _tables(points, query)

    numba_outputs = _numba_outputs(kwargs)
    assert numba_outputs[4].sum() > 10
    _assert_numba_jax_parity(numba_outputs, _jax_outputs(kwargs, jit=True))
