"""
Failed Sibson rows take the barycentric weights of their own seed simplex (PyAutoArray#722).

A row fails when its Bowyer-Watson cavity overflows ``max_cavity_triangles``, its natural neighbours overflow
``max_neighbors``, or its cavity is degenerate (in practice a truncated cavity). Until #722 every weight of such
a row was NaN (PyAutoArray#629 / #637), which reached the ``AdaptSplit`` regularization matrix and occasionally
segfaulted SciPy's SuperLU on the NumPy path. A failed row now takes the plain barycentric weights of the query
in its seed simplex: the simplex's vertices in vertex order, positive weights only, front-packed, ``-1`` / ``0``
padding, ``size`` = number kept. The NumPy reference, the numba kernel (both its ``prange`` build and the
serial build search workers use) and JAX (eagerly and under ``jax.jit``) apply the identical fallback, for the
data grid and for the split points, and rows that do not fail are bit-for-bit unchanged.

The crowded configuration is a ring of 48 near-cocircular vertices: every triangle of its interior
triangulation has a circumcircle close to the ring, so a query inside it has a cavity of ~46 triangles and 48
natural neighbours, overflowing the production 32 / 32 caps deterministically.
"""

import hashlib
import importlib.util

import numpy as np
import pytest

import autoarray as aa
from autoarray import numba_util
from autoarray.inversion.mesh.interpolator import sibson
from autoarray.inversion.mesh.interpolator.delaunay import (
    pix_indexes_delaunay_walk_from,
    scipy_delaunay_tri_only,
)

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="jax not installed"
)
requires_numba = pytest.mark.skipif(
    importlib.util.find_spec("numba") is None, reason="numba not installed"
)


def _ring_mesh(count=48, radius=1.5, jitter=1.0e-3, seed=0):
    """A ring of ``count`` near-cocircular vertices inside an outer frame of 8 vertices."""
    rng = np.random.default_rng(seed)
    angles = 2.0 * np.pi * np.arange(count) / count
    radii = radius * (1.0 + jitter * rng.uniform(-1.0, 1.0, count))
    ring = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
    frame = np.array(
        [[-4, -4], [-4, 4], [4, -4], [4, 4], [0, 4.2], [0, -4.2], [4.2, 0], [-4.2, 0]],
        dtype=float,
    )
    return np.concatenate([ring, frame])


def _ring_queries(seed=2):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.uniform(-1.2, 1.2, size=(20, 2)), rng.uniform(-3.5, 3.5, size=(80, 2))]
    )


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
        circumcircles=sibson.delaunay_circumcircles_from(points, simplices, xp=np),
        max_cavity_triangles=max_cavity_triangles,
        max_neighbors=max_neighbors,
    )


def _cross(u, v):
    return u[0] * v[1] - u[1] * v[0]


def _expected_barycentric(kwargs, max_neighbors):
    """An independent barycentric row per query: vertex i's weight is area(q, v_i+1, v_i+2) / area(simplex)."""
    points = kwargs["points"]
    simplices = kwargs["simplices_padded"]
    rows = []
    for query, seed in zip(kwargs["query_points"], kwargs["simplex_indexes"]):
        vertices = simplices[seed]
        p = points[vertices]
        total = _cross(p[1] - p[0], p[2] - p[0])
        if total == 0.0:
            # The query has no seed simplex (it is outside the mesh), so it has no barycentric row. Its row cannot
            # fail either, and `None` makes the comparison raise if one ever does.
            rows.append(None)
            continue
        weights = np.array(
            [_cross(p[(i + 1) % 3] - query, p[(i + 2) % 3] - query) / total for i in range(3)]
        )
        keep = weights > 0.0
        mappings = np.full(max_neighbors, -1)
        row_weights = np.zeros(max_neighbors)
        mappings[: keep.sum()] = vertices[keep]
        row_weights[: keep.sum()] = weights[keep]
        rows.append((mappings, keep.sum(), row_weights))
    return rows


@pytest.fixture(params=["prange", "serial"])
def numba_build(request, monkeypatch):
    """Run the numba path on the ``prange`` kernel and on the serial one search workers use."""
    pytest.importorskip("numba")
    parallel = request.param == "prange"
    monkeypatch.setattr(numba_util, "parallel_kernel_allowed", lambda: parallel)
    return request.param


def _jax_outputs(kwargs, jit):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    caps = dict(
        max_cavity_triangles=kwargs["max_cavity_triangles"],
        max_neighbors=kwargs["max_neighbors"],
    )
    arrays = {
        key: jnp.asarray(value)
        for key, value in kwargs.items()
        if key not in caps and key != "circumcircles"
    }

    def call(arrays):
        return sibson.sibson_mappings_weights_from_tables(
            **arrays, **caps, query_chunk=64, xp=jnp
        )

    outputs = jax.jit(call)(arrays) if jit else call(arrays)
    return tuple(np.asarray(output) for output in outputs)


def _assert_failed_rows_barycentric(outputs, kwargs, max_neighbors, atol):
    mappings, sizes, weights, _, overflow, degenerate = (np.asarray(o) for o in outputs)
    failed = overflow | degenerate
    assert failed.any()
    assert np.isfinite(weights).all()
    expected = _expected_barycentric(kwargs, max_neighbors)
    for row in np.flatnonzero(failed):
        expected_mappings, expected_size, expected_weights = expected[row]
        assert sizes[row] == expected_size
        np.testing.assert_array_equal(mappings[row], expected_mappings)
        np.testing.assert_allclose(weights[row], expected_weights, rtol=0.0, atol=atol)
        assert weights[row].sum() == pytest.approx(1.0, abs=1.0e-14)


# ---------------------------------------------------------------------------------------------------------------
# The production caps: a crowded ring overflows 32 / 32.
# ---------------------------------------------------------------------------------------------------------------


def test__reference__ring_at_production_caps__failed_rows_are_barycentric():
    kwargs = _tables(_ring_mesh(), _ring_queries())
    outputs = sibson._sibson_mappings_weights_numpy_reference(**kwargs)

    overflow, degenerate = outputs[4], outputs[5]
    assert overflow.sum() > 10
    assert (outputs[3][overflow] == 32).any()  # the cavity cap itself is reached
    _assert_failed_rows_barycentric(outputs, kwargs, 32, atol=1.0e-14)


@requires_numba
def test__numba__ring_at_production_caps__failed_rows_bit_for_bit_with_reference(
    numba_build,
):
    kwargs = _tables(_ring_mesh(), _ring_queries())
    reference = sibson._sibson_mappings_weights_numpy_reference(**kwargs)
    numba_outputs = sibson._sibson_mappings_weights_numba(**kwargs)

    _assert_failed_rows_barycentric(numba_outputs, kwargs, 32, atol=1.0e-14)
    failed = reference[4] | reference[5]
    for expected, actual in zip(reference, numba_outputs):
        assert expected.dtype == actual.dtype
        assert np.array_equal(expected[failed], actual[failed])
    for expected, actual in zip(reference[3:], numba_outputs[3:]):
        assert np.array_equal(expected, actual)


@requires_jax
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test__jax__ring_at_production_caps__failed_rows_match_reference(jit):
    kwargs = _tables(_ring_mesh(), _ring_queries())
    reference = sibson._sibson_mappings_weights_numpy_reference(**kwargs)
    jax_outputs = _jax_outputs(kwargs, jit=jit)

    _assert_failed_rows_barycentric(jax_outputs, kwargs, 32, atol=1.0e-14)
    for name, expected, actual in zip(
        ("mappings", "sizes", "weights", "cavity_sizes", "overflow", "degenerate"),
        reference,
        jax_outputs,
    ):
        if name == "weights":
            # XLA may contract or reorder the scalar arithmetic: equal to ~1 ulp, not bit-for-bit.
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-14)
        else:
            assert np.array_equal(expected, actual), name


# ---------------------------------------------------------------------------------------------------------------
# Small caps force failures on an ordinary random mesh, across every cause.
# ---------------------------------------------------------------------------------------------------------------

SMALL_CAPS = [(1, 3), (2, 32), (32, 4), (4, 4), (3, 40), (8, 8)]


def _random_tables(max_cavity_triangles, max_neighbors, seed=5):
    rng = np.random.default_rng(seed)
    points = rng.uniform(-1.0, 1.0, size=(200, 2))
    query = np.concatenate([rng.uniform(-1.1, 1.1, size=(400, 2)), points[:10]])
    return _tables(points, query, max_cavity_triangles, max_neighbors)


@pytest.mark.parametrize("max_cavity_triangles, max_neighbors", SMALL_CAPS)
def test__reference__small_caps__failed_rows_are_barycentric(
    max_cavity_triangles, max_neighbors
):
    kwargs = _random_tables(max_cavity_triangles, max_neighbors)
    outputs = sibson._sibson_mappings_weights_numpy_reference(**kwargs)

    _assert_failed_rows_barycentric(outputs, kwargs, max_neighbors, atol=1.0e-14)


@requires_numba
@pytest.mark.parametrize("max_cavity_triangles, max_neighbors", SMALL_CAPS)
def test__numba__small_caps__failed_rows_bit_for_bit_with_reference(
    max_cavity_triangles, max_neighbors, numba_build
):
    kwargs = _random_tables(max_cavity_triangles, max_neighbors)
    reference = sibson._sibson_mappings_weights_numpy_reference(**kwargs)
    numba_outputs = sibson._sibson_mappings_weights_numba(**kwargs)

    failed = reference[4] | reference[5]
    assert failed.any()
    for expected, actual in zip(reference, numba_outputs):
        assert np.array_equal(expected[failed], actual[failed])


@requires_jax
@pytest.mark.parametrize("max_cavity_triangles, max_neighbors", SMALL_CAPS)
def test__jax_jit__small_caps__failed_rows_match_reference(
    max_cavity_triangles, max_neighbors
):
    kwargs = _random_tables(max_cavity_triangles, max_neighbors)
    reference = sibson._sibson_mappings_weights_numpy_reference(**kwargs)
    jax_outputs = _jax_outputs(kwargs, jit=True)

    failed = reference[4] | reference[5]
    assert failed.any()
    for index, (expected, actual) in enumerate(zip(reference, jax_outputs)):
        if index == 2:
            np.testing.assert_allclose(actual[failed], expected[failed], rtol=0.0, atol=1.0e-14)
        else:
            assert np.array_equal(expected[failed], actual[failed])


# ---------------------------------------------------------------------------------------------------------------
# Rows that do not fail are bit-for-bit what they were before #722.
# ---------------------------------------------------------------------------------------------------------------

# sha256 (first 16 hex) of the mappings, sizes, weights and cavity sizes of the NON-failed rows of the ring
# configuration, computed with PyAutoArray main 67e7ee4d (before #722) on the same inputs. The fallback only
# replaces failed rows, so these must not move. (Also verified by comparing every output of main and #722
# directly, on the reference, both numba builds and JAX under jit, over eight configurations.)
PRE_722_NON_FAILED_DIGEST_REFERENCE = "8fc37f4b86e7fab9"
PRE_722_NON_FAILED_DIGEST_NUMBA = "3f8545bb08674891"


def _non_failed_digest(outputs):
    keep = ~(np.asarray(outputs[4]) | np.asarray(outputs[5]))
    hasher = hashlib.sha256()
    for array in outputs[:4]:
        hasher.update(np.ascontiguousarray(np.asarray(array)[keep]).tobytes())
    return hasher.hexdigest()[:16]


def test__reference__non_failed_rows_bit_for_bit_unchanged():
    kwargs = _tables(_ring_mesh(), _ring_queries())
    outputs = sibson._sibson_mappings_weights_numpy_reference(**kwargs)

    assert (outputs[4] | outputs[5]).sum() == 31
    assert _non_failed_digest(outputs) == PRE_722_NON_FAILED_DIGEST_REFERENCE


@requires_numba
def test__numba__non_failed_rows_bit_for_bit_unchanged(numba_build):
    kwargs = _tables(_ring_mesh(), _ring_queries())
    outputs = sibson._sibson_mappings_weights_numba(**kwargs)

    assert _non_failed_digest(outputs) == PRE_722_NON_FAILED_DIGEST_NUMBA


# ---------------------------------------------------------------------------------------------------------------
# JAX end to end: jax_delaunay_nn (data grid AND split points), gradients.
# ---------------------------------------------------------------------------------------------------------------


@requires_jax
def test__jax_delaunay_nn__data_and_split_failed_rows_match_scipy_delaunay_nn():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    points = _ring_mesh()
    query = _ring_queries()

    numpy_outputs = sibson.scipy_delaunay_nn(points, query, query_chunk=64)
    jax_outputs = jax.jit(
        lambda p, q: sibson.jax_delaunay_nn(p, q, query_chunk=64)
    )(jnp.asarray(points), jnp.asarray(query))
    jax_outputs = [np.asarray(output) for output in jax_outputs]

    # (mappings, sizes, weights, overflow, degenerate) of the data grid, then of the split points.
    for indexes, flags in (((2, 3, 4), (10, 11)), ((6, 7, 8), (13, 14))):
        failed = numpy_outputs[flags[0]] | numpy_outputs[flags[1]]
        assert failed.any()
        assert np.array_equal(failed, jax_outputs[flags[0]] | jax_outputs[flags[1]])
        mapping_index, size_index, weight_index = indexes
        assert np.isfinite(numpy_outputs[weight_index]).all()
        assert np.isfinite(jax_outputs[weight_index]).all()
        assert np.array_equal(numpy_outputs[mapping_index][failed], jax_outputs[mapping_index][failed])
        assert np.array_equal(numpy_outputs[size_index][failed], jax_outputs[size_index][failed])
        assert (numpy_outputs[size_index][failed] <= 3).all()
        np.testing.assert_allclose(
            jax_outputs[weight_index][failed],
            numpy_outputs[weight_index][failed],
            rtol=0.0,
            atol=1.0e-13,
        )


@requires_jax
def test__jax__gradient_through_failed_rows_is_finite_and_non_zero():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    points = jnp.asarray(_ring_mesh())
    query = jnp.asarray(_ring_queries())

    values = jnp.sin(jnp.arange(points.shape[0], dtype=jnp.float64))

    def interpolated(mappings, weights, rows):
        return jnp.sum(
            jnp.where(
                (mappings >= 0) & rows[:, None],
                weights * values[mappings.clip(min=0)],
                0.0,
            )
        )

    def objective(points, factors):
        outputs = sibson.jax_delaunay_nn(points, query, query_chunk=64)
        failed = outputs[10] | outputs[11]
        split_failed = outputs[13] | outputs[14]

        failed_rows = interpolated(outputs[2], outputs[4], failed) + interpolated(
            outputs[6], outputs[8], split_failed
        )
        all_rows = jnp.sum(outputs[4]) + jnp.sum(outputs[8] ** 2)

        return factors[0] * failed_rows + factors[1] * all_rows, (failed, split_failed)

    # One compiled function for both sums, as nearly all of the time is its compile.
    gradient_from = jax.jit(jax.grad(objective, has_aux=True))

    gradient, (failed, split_failed) = gradient_from(points, jnp.array([1.0, 0.0]))
    assert failed.any() and split_failed.any()
    assert np.isfinite(gradient).all()
    assert np.abs(gradient).max() > 0.0

    gradient_all_rows, _ = gradient_from(points, jnp.array([0.0, 1.0]))
    assert np.isfinite(gradient_all_rows).all()


# ---------------------------------------------------------------------------------------------------------------
# Downstream: no NaN in the mapper, curvature or regularization matrices; finite evidence on NumPy and JAX.
# ---------------------------------------------------------------------------------------------------------------


def _ring_mapper(mask, xp=np):
    points = _ring_mesh()
    mesh = aa.mesh.DelaunayNN(pixels=points.shape[0])
    data_grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=1)
    interpolator = mesh.interpolator_from(
        source_plane_data_grid=data_grid,
        source_plane_mesh_grid=aa.Grid2DIrregular(points),
        adapt_data=aa.Array2D(values=np.linspace(1.0, 2.0, mask.pixels_in_mask), mask=mask),
        xp=xp,
    )
    return aa.Mapper(
        interpolator=interpolator,
        regularization=aa.reg.AdaptSplit(inner_coefficient=0.1, outer_coefficient=10.0),
        xp=xp,
    )


def _evidence_terms(inversion):
    return np.array(
        [
            float(inversion.regularization_term),
            float(inversion.log_det_curvature_reg_matrix_term),
            float(inversion.log_det_regularization_matrix_term),
        ]
    )


def test__numpy_inversion__failing_ring__no_nan_and_finite_evidence(masked_imaging_7x7):
    mapper = _ring_mapper(mask=masked_imaging_7x7.mask)
    delaunay = mapper.interpolator.delaunay

    assert (delaunay.overflow | delaunay.degenerate).any()
    assert (delaunay.split_overflow | delaunay.split_degenerate).any()
    assert np.isfinite(np.asarray(mapper.pix_weights_for_sub_slim_index)).all()
    assert (np.asarray(mapper.pix_indexes_for_sub_slim_index)[:, 0] >= 0).all()

    regularization_matrix = np.asarray(mapper.regularization_matrix)
    assert np.isfinite(regularization_matrix).all()

    inversion = aa.Inversion(dataset=masked_imaging_7x7, linear_obj_list=[mapper])
    assert np.isfinite(np.asarray(inversion.curvature_matrix)).all()
    assert np.isfinite(_evidence_terms(inversion)).all()


@requires_jax
def test__jax_inversion__failing_ring__goes_through_jax_delaunay_nn_and_matches_numpy(
    masked_imaging_7x7, monkeypatch
):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    calls = []
    original = sibson.jax_delaunay_nn

    def recording_jax_delaunay_nn(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(sibson, "jax_delaunay_nn", recording_jax_delaunay_nn)

    jax_mapper = _ring_mapper(mask=masked_imaging_7x7.mask, xp=jnp)
    jax_inversion = aa.Inversion(
        dataset=masked_imaging_7x7, linear_obj_list=[jax_mapper], xp=jnp
    )
    jax_terms = _evidence_terms(jax_inversion)

    assert calls, "the JAX inversion must build its Sibson tables with jax_delaunay_nn"
    delaunay = jax_mapper.interpolator.delaunay
    assert np.asarray(delaunay.overflow | delaunay.degenerate).any()
    assert np.isfinite(np.asarray(jax_mapper.regularization_matrix)).all()
    assert np.isfinite(jax_terms).all()

    numpy_inversion = aa.Inversion(
        dataset=masked_imaging_7x7,
        linear_obj_list=[_ring_mapper(mask=masked_imaging_7x7.mask)],
    )
    # The regularization term is ~1e-6 here, so compare it absolutely; the log determinants relatively.
    numpy_terms = _evidence_terms(numpy_inversion)
    assert jax_terms[0] == pytest.approx(numpy_terms[0], abs=1.0e-9)
    np.testing.assert_allclose(jax_terms[1:], numpy_terms[1:], rtol=1.0e-8)
