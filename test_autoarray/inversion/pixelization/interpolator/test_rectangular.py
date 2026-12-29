"""Unit tests for the adaptive rectangular interpolator (rank and
kernel-density CDF transforms).

Numpy by default — cross-xp / gradient certification lives in
autolens_workspace_test/scripts/jax_grad per the project's "no JAX in unit
tests" rule. The one exception is the tie-block section at the bottom of this
module: the defect it pins (PyAutoArray#552) *was* a NumPy-vs-JAX divergence,
so a NumPy-only test cannot express it. Those tests import jax inside the test
body, behind `requires_jax`, exactly as test_mapper_util.py does.
"""

import importlib.util

import numpy as np
import pytest

import autoarray as aa
from autoarray.inversion.mesh.interpolator import rectangular
from autoarray.inversion.mesh.interpolator.rectangular import (
    KERNEL_CDF_DEFAULT_KNOTS,
    KERNEL_FORWARD_BLOCK,
    InterpolatorRectangular,
    adaptive_rectangular_areas_from,
    adaptive_rectangular_mappings_weights_via_interpolation_from,
    create_transforms,
    create_transforms_rank,
)


def _seeded_inputs(M=128, K=400, seed=0):
    rng = np.random.default_rng(seed)
    data_grid = rng.standard_normal((M, 2))
    data_grid_over = rng.standard_normal((K, 2)) * 0.8
    weights = rng.uniform(0.1, 1.0, size=M)
    weights = weights / weights.sum()
    return data_grid, data_grid_over, weights


# ---------------------------------------------------------------------------
# CDF transform properties
# ---------------------------------------------------------------------------


def test__create_transforms__strictly_monotone_in_queries():
    data_grid, _, weights = _seeded_inputs(seed=1)

    fwd, _ = create_transforms(
        data_grid, mesh_pixels=16, mesh_weight_map=weights, xp=np
    )

    # Dense interior queries per axis, strictly increasing.
    q = np.linspace(data_grid.min(axis=0), data_grid.max(axis=0), 500)
    F = fwd(q)
    assert np.all(np.diff(F, axis=0) > 0.0)


def test__create_transforms__fwd_maps_data_range_to_unit_square():
    data_grid, _, weights = _seeded_inputs(seed=3)

    fwd, _ = create_transforms(
        data_grid, mesh_pixels=16, mesh_weight_map=weights, xp=np
    )

    F = fwd(data_grid)
    assert F.min() >= 0.0
    assert F.max() <= 1.0

    # The data bounding box corners map exactly onto the unit square corners.
    lo = data_grid.min(axis=0)
    hi = data_grid.max(axis=0)
    corners = fwd(np.stack([lo, hi]))
    assert corners[0] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert corners[1] == pytest.approx([1.0, 1.0], abs=1e-12)


def test__create_transforms__roundtrip_matches_identity():
    data_grid, _, weights = _seeded_inputs(seed=1)

    fwd, rev = create_transforms(
        data_grid, mesh_pixels=16, mesh_weight_map=weights, n_knots=512, xp=np
    )

    probe = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]])
    roundtrip = fwd(rev(probe))
    assert roundtrip == pytest.approx(probe, abs=1e-4)


def test__create_transforms__unweighted_roundtrip_default_knots():
    data_grid, _, _ = _seeded_inputs(seed=2)

    fwd, rev = create_transforms(data_grid, mesh_pixels=16, xp=np)

    probe = np.array([[0.25, 0.3], [0.5, 0.5], [0.7, 0.75]])
    roundtrip = fwd(rev(probe))
    assert roundtrip == pytest.approx(probe, abs=2e-3)


def test__create_transforms__duplicate_points_are_safe():
    """Coincident traced points must not produce NaN/inf or break
    monotonicity — an empirical CDF's 1/Δknot failure mode."""
    rng = np.random.default_rng(4)
    base = rng.standard_normal((32, 2))
    data_grid = np.concatenate([base, base[:8], base[:1].repeat(4, axis=0)])

    fwd, rev = create_transforms(data_grid, mesh_pixels=8, xp=np)

    q = np.linspace(data_grid.min(axis=0), data_grid.max(axis=0), 200)
    F = fwd(q)
    assert np.all(np.isfinite(F))
    assert np.all(np.diff(F, axis=0) > 0.0)

    probe = np.array([[0.2, 0.4], [0.6, 0.8]])
    assert np.all(np.isfinite(rev(probe)))


def test__create_transforms__large_bandwidth_tends_to_uniform():
    """As h → ∞ the kernel CDF linearises, so the transform approaches the
    plain affine map of the data bounding box onto the unit square."""
    data_grid, _, _ = _seeded_inputs(seed=5)

    fwd, _ = create_transforms(data_grid, mesh_pixels=16, bandwidth=1000.0, xp=np)

    lo = data_grid.min(axis=0)
    hi = data_grid.max(axis=0)
    q = np.linspace(lo, hi, 50)
    expected = (q - lo) / (hi - lo)
    assert fwd(q) == pytest.approx(expected, abs=1e-4)


def test__create_transforms__chunked_forward_is_block_size_invariant():
    """The forward transform blocks the query axis (KERNEL_FORWARD_BLOCK) to
    cap peak memory; results must be identical to evaluating queries one at a
    time — exercised across a query count spanning multiple blocks and not a
    multiple of the block size."""
    rng = np.random.default_rng(7)
    data_grid = rng.standard_normal((77, 2))

    fwd, _ = create_transforms(data_grid, mesh_pixels=8, xp=np)

    q = rng.standard_normal((KERNEL_FORWARD_BLOCK + 137, 2))
    batched = fwd(q)
    row_wise = np.vstack([fwd(q[i : i + 1]) for i in range(q.shape[0])])

    assert batched.shape == (KERNEL_FORWARD_BLOCK + 137, 2)
    assert batched == pytest.approx(row_wise, abs=0.0)


# ---------------------------------------------------------------------------
# Empirical rank-CDF transform (the Bilinear meshes)
# ---------------------------------------------------------------------------


def test__create_transforms_rank__unweighted_cdf_is_ranks_at_points():
    data_grid, _, _ = _seeded_inputs(seed=1)
    N = data_grid.shape[0]

    fwd, _ = create_transforms_rank(data_grid, xp=np)

    # At the sorted points themselves the empirical CDF is exactly the rank
    # values (i + 1) / (N + 1), per axis.
    sort_points = np.sort(data_grid, axis=0)
    expected = np.arange(1, N + 1) / (N + 1)
    F = fwd(sort_points)
    assert F[:, 0] == pytest.approx(expected, abs=1e-12)
    assert F[:, 1] == pytest.approx(expected, abs=1e-12)


def test__create_transforms_rank__weighted_cdf_is_cumsum_at_points():
    data_grid, _, weights = _seeded_inputs(seed=2)

    fwd, _ = create_transforms_rank(data_grid, mesh_weight_map=weights, xp=np)

    for d in range(2):
        order = np.argsort(data_grid[:, d])
        expected = np.cumsum(weights[order])
        F = fwd(np.sort(data_grid, axis=0))
        assert F[:, d] == pytest.approx(expected, abs=1e-12)


def test__create_transforms_rank__monotone_and_bounded():
    data_grid, _, weights = _seeded_inputs(seed=3)

    fwd, _ = create_transforms_rank(data_grid, mesh_weight_map=weights, xp=np)

    q = np.linspace(data_grid.min(axis=0) - 0.5, data_grid.max(axis=0) + 0.5, 500)
    F = fwd(q)
    assert np.all(np.diff(F, axis=0) >= 0.0)
    assert F.min() >= 0.0
    assert F.max() <= 1.0


def test__create_transforms_rank__roundtrip_matches_identity():
    data_grid, _, _ = _seeded_inputs(seed=4)
    N = data_grid.shape[0]

    fwd, rev = create_transforms_rank(data_grid, xp=np)

    # Interior unit-square probes (inside [1/(N+1), N/(N+1)] where the
    # piecewise-linear CDF is invertible) round-trip exactly.
    probe = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]])
    assert 0.1 > 1.0 / (N + 1) and 0.9 < N / (N + 1)
    roundtrip = fwd(rev(probe))
    assert roundtrip == pytest.approx(probe, abs=1e-12)


def test__rank__mappings_sizes_weights__shapes_and_weight_normalization():
    data_grid, over, weights = _seeded_inputs()

    idx, w = adaptive_rectangular_mappings_weights_via_interpolation_from(
        source_grid_size=16,
        data_grid=data_grid,
        data_grid_over_sampled=over,
        mesh_weight_map=weights,
        transform="rank",
        xp=np,
    )

    assert idx.shape == (400, 4)
    assert w.shape == (400, 4)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-10)


def test__rank__areas__positive_finite__total_is_bounding_box_area():
    data_grid, _, weights = _seeded_inputs(seed=6)

    areas = adaptive_rectangular_areas_from(
        source_grid_shape=(12, 12),
        data_grid=data_grid,
        mesh_weight_map=weights,
        transform="rank",
        xp=np,
    )

    assert areas.shape == (144,)
    assert np.all(np.isfinite(areas))
    assert np.all(areas > 0.0)
    span = data_grid.max(axis=0) - data_grid.min(axis=0)
    assert areas.sum() == pytest.approx(span[0] * span[1], rel=1e-8)


def test__rank__areas__adapt_to_point_density():
    """A dense cluster of traced points must shrink the mesh pixels covering
    it relative to a sparse region — the adaptive property the rank CDF
    exists to provide."""
    rng = np.random.default_rng(11)
    cluster = rng.normal(loc=-1.0, scale=0.05, size=(400, 2))
    sparse = rng.uniform(low=-2.0, high=2.0, size=(100, 2))
    data_grid = np.concatenate([cluster, sparse])

    areas = adaptive_rectangular_areas_from(
        source_grid_shape=(10, 10),
        data_grid=data_grid,
        transform="rank",
        xp=np,
    )

    # Strong adaptivity: the cluster holds 80% of the rank mass, so the cells
    # covering it shrink by orders of magnitude relative to the sparse
    # outskirts. A uniform lattice would have every cell equal.
    assert areas.min() < areas.max() / 100.0

    # The smallest cells cover the cluster: every cell of side <~ 4 sigma
    # contains cluster points, so its area is far below the uniform cell area.
    uniform_cell = areas.sum() / areas.size
    assert areas.min() < uniform_cell / 100.0


def test__transforms_from__invalid_transform_raises():
    data_grid, over, _ = _seeded_inputs()

    with pytest.raises(ValueError):
        adaptive_rectangular_mappings_weights_via_interpolation_from(
            source_grid_size=16,
            data_grid=data_grid,
            data_grid_over_sampled=over,
            transform="spline",
            xp=np,
        )


# ---------------------------------------------------------------------------
# Mapper output shapes
# ---------------------------------------------------------------------------


def test__mappings_sizes_weights__shapes_and_weight_normalization():
    data_grid, over, weights = _seeded_inputs()

    idx, w = adaptive_rectangular_mappings_weights_via_interpolation_from(
        source_grid_size=16,
        data_grid=data_grid,
        data_grid_over_sampled=over,
        mesh_weight_map=weights,
        xp=np,
    )

    assert idx.shape == (400, 4)
    assert w.shape == (400, 4)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-10)


def _index_space_nodes(idx, n):
    """
    Recover each mapped pixel's (row, col) position in index space.

    Inverse of the module's ``flatten(ix, iy) = (n - ix) * n + iy``.
    """
    return n - idx // n, idx % n


def test__mappings_sizes_weights__reproduces_the_query_position():
    """
    Bilinear interpolation must be exact for linear functions, which means the
    four weights have to reconstruct the query itself:

        sum_i w_i * node_i == grid_over_index

    Partition of unity alone does NOT imply this — it is satisfied by any
    consistent mis-pairing of corners to weights, which is exactly how the row
    weights came to be mirrored (`ix_up` carrying `1 - t_row` instead of
    `t_row`) and stayed that way from 2025-09-23 to 2026-08-26. The mirroring
    was smooth, so gradient checks passed; only this property catches it.
    See autolens_workspace_test#279.
    """
    n = 16
    data_grid, over, weights = _seeded_inputs(seed=11)

    idx, w = adaptive_rectangular_mappings_weights_via_interpolation_from(
        source_grid_size=n,
        data_grid=data_grid,
        data_grid_over_sampled=over,
        mesh_weight_map=weights,
        xp=np,
    )

    # Rebuild the index-space query the function discretises internally.
    mu, scale = data_grid.mean(axis=0), data_grid.std(axis=0)
    transform_func, _ = create_transforms(
        (data_grid - mu) / scale, mesh_pixels=n, mesh_weight_map=weights, xp=np
    )
    grid_over_index = (n - 3) * transform_func((over - mu) / scale) + 1

    node_row, node_col = _index_space_nodes(idx, n)

    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-10)
    assert np.allclose((w * node_row).sum(axis=1), grid_over_index[:, 0], atol=1e-10)
    assert np.allclose((w * node_col).sum(axis=1), grid_over_index[:, 1], atol=1e-10)


def test__mappings_sizes_weights__cell_assignment_is_continuous_at_integers():
    """
    ``transform()`` ends in ``clip(F_q, 0.0, 1.0)``, so saturated queries land on
    EXACTLY integer ``grid_over_index`` values — systematically, not by chance.
    Bracketing those with ``ceil`` collapsed the cell (``ix_up == ix_down``), so
    a 1-ULP move off the plateau jumped a point's weight a whole mesh row. That
    made the likelihood depend on floating-point association, which is how the
    eager and jitted evaluations came to disagree by ~1.6e-3.

    Here the property is asserted directly on the interpolated value of a linear
    ramp: approaching an integer row coordinate from either side must converge
    to the value AT that coordinate.
    """
    n = 16
    data_grid, _, weights = _seeded_inputs(seed=12)
    mu, scale = data_grid.mean(axis=0), data_grid.std(axis=0)

    transform_func, inv = create_transforms(
        (data_grid - mu) / scale, mesh_pixels=n, mesh_weight_map=weights, xp=np
    )

    def interpolated_ramp(over):
        idx, w = adaptive_rectangular_mappings_weights_via_interpolation_from(
            source_grid_size=n,
            data_grid=data_grid,
            data_grid_over_sampled=over,
            mesh_weight_map=weights,
            xp=np,
        )
        node_row, node_col = _index_space_nodes(idx, n)
        # A linear function of position; bilinear interpolation reproduces it
        # exactly, so any discontinuity here is a cell-assignment jump.
        return (w * (3.0 * node_row - 2.0 * node_col)).sum(axis=1)

    # Sweep the row coordinate densely across the whole data range. In index
    # space that spans [1, n - 2], so the sweep crosses every interior integer
    # boundary; a jump at any crossing is a cell-assignment discontinuity.
    # This is deliberately placement-free — the inverse transform is a knot
    # lookup and cannot land a query on an integer precisely enough to probe
    # one boundary directly.
    lo, hi = data_grid[:, 0].min(), data_grid[:, 0].max()
    sweep = np.stack(
        [np.linspace(lo, hi, 20001), np.full(20001, np.median(data_grid[:, 1]))],
        axis=1,
    )

    values = interpolated_ramp(sweep)
    steps = np.abs(np.diff(values))

    # The ramp must actually vary, or continuity is vacuous.
    assert values.max() - values.min() > 1.0

    # A whole-row flip moves the ramp by ~3.0 (its row coefficient); a
    # continuous scheme moves by ~the sweep resolution.
    assert steps.max() < 0.05


# ---------------------------------------------------------------------------
# Areas
# ---------------------------------------------------------------------------


def test__areas__positive_finite__total_is_bounding_box_area():
    data_grid, _, weights = _seeded_inputs(seed=6)

    areas = adaptive_rectangular_areas_from(
        source_grid_shape=(12, 12),
        data_grid=data_grid,
        mesh_weight_map=weights,
        xp=np,
    )

    assert areas.shape == (144,)
    assert np.all(np.isfinite(areas))
    assert np.all(areas > 0.0)
    # The per-axis edge differences telescope across the unit square, which
    # maps exactly onto the data bounding box — so the areas sum to its area.
    span = data_grid.max(axis=0) - data_grid.min(axis=0)
    assert areas.sum() == pytest.approx(span[0] * span[1], rel=1e-8)


# ---------------------------------------------------------------------------
# Interpolator construction — exercise the class directly without the full
# BorderRelocator / Grid2D pipeline (covered by the jax_grad certification).
# ---------------------------------------------------------------------------


def test__InterpolatorRectangular__mappings_sizes_weights_via_property():
    class _StubGrid:
        def __init__(self, arr):
            self.array = arr
            self.over_sampled = self
            self._array = arr

        def __getattr__(self, item):
            return getattr(self._array, item)

    rng = np.random.default_rng(5)
    data_grid = _StubGrid(rng.standard_normal((64, 2)))

    mesh = aa.mesh.RectangularRTUAdaptDensity(shape=(6, 6), bandwidth=0.8)
    interpolator = InterpolatorRectangular(
        mesh=mesh,
        mesh_grid=_StubGrid(rng.standard_normal((36, 2))),
        data_grid=data_grid,
        mesh_weight_map=None,
        bandwidth=0.8,
        xp=np,
    )

    mappings, sizes, weights = interpolator._mappings_sizes_weights
    assert mappings.shape == (64, 4)
    assert sizes.shape == (64,)
    assert weights.shape == (64, 4)
    assert np.all(sizes == 4)
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-10)

    geometry = interpolator.mesh_geometry
    assert geometry.kernel_bandwidth == 0.8
    assert geometry.kernel_knots == KERNEL_CDF_DEFAULT_KNOTS
    assert geometry.transform == "kernel"

    areas = geometry.areas_transformed
    assert areas.shape == (36,)
    assert np.all(np.isfinite(areas))
    assert np.all(areas >= 0.0)
    edges = geometry.edges_transformed
    # For six nodes, y midpoints start at 11/6, 3/2, 7/6;
    # x midpoints start at -1/2, -1/6 and end at 7/6, 3/2.
    # Clamping to [0, 1] collapses two top rows and the side columns.
    np.testing.assert_allclose(edges[:3, 0], np.max(data_grid.array[:, 0]))
    np.testing.assert_allclose(edges[-1, 0], np.min(data_grid.array[:, 0]))
    np.testing.assert_allclose(edges[:2, 1], np.min(data_grid.array[:, 1]))
    np.testing.assert_allclose(edges[-2:, 1], np.max(data_grid.array[:, 1]))
    areas_native = areas.reshape(6, 6)
    np.testing.assert_array_equal(areas_native[:2], 0.0)
    np.testing.assert_array_equal(areas_native[:, [0, -1]], 0.0)
    assert np.all(areas_native[2:, 1:-1] > 0.0)
    expected = np.outer(-np.diff(edges[:, 0]), np.diff(edges[:, 1])).ravel()
    np.testing.assert_allclose(areas, expected)
    assert areas.sum() == pytest.approx(np.prod(np.ptp(data_grid.array, axis=0)))


def test__InterpolatorRectangular__rank_transform_via_property():
    class _StubGrid:
        def __init__(self, arr):
            self.array = arr
            self.over_sampled = self
            self._array = arr

        def __getattr__(self, item):
            return getattr(self._array, item)

    rng = np.random.default_rng(5)
    data_grid = _StubGrid(rng.standard_normal((64, 2)))

    mesh = aa.mesh.RectangularBilinearAdaptDensity(shape=(6, 6))
    interpolator = InterpolatorRectangular(
        mesh=mesh,
        mesh_grid=_StubGrid(rng.standard_normal((36, 2))),
        data_grid=data_grid,
        mesh_weight_map=None,
        **mesh.interpolator_kwargs,
        xp=np,
    )

    assert interpolator.transform == "rank"

    mappings, sizes, weights = interpolator._mappings_sizes_weights
    assert mappings.shape == (64, 4)
    assert sizes.shape == (64,)
    assert weights.shape == (64, 4)
    assert np.all(sizes == 4)
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-10)

    # The geometry routes areas / edges through the same rank transform as
    # the mapper, so the two stay consistent.
    geometry = interpolator.mesh_geometry
    assert geometry.transform == "rank"

    areas = geometry.areas_transformed
    assert areas.shape == (36,)
    assert np.all(np.isfinite(areas))
    assert np.all(areas >= 0.0)
    edges = geometry.edges_transformed
    # For six nodes, y midpoints start at 11/6, 3/2, 7/6;
    # x midpoints start at -1/2, -1/6 and end at 7/6, 3/2.
    # Clamping to [0, 1] collapses two top rows and the side columns.
    np.testing.assert_allclose(edges[:3, 0], np.max(data_grid.array[:, 0]))
    np.testing.assert_allclose(edges[-1, 0], np.min(data_grid.array[:, 0]))
    np.testing.assert_allclose(edges[:2, 1], np.min(data_grid.array[:, 1]))
    np.testing.assert_allclose(edges[-2:, 1], np.max(data_grid.array[:, 1]))
    areas_native = areas.reshape(6, 6)
    np.testing.assert_array_equal(areas_native[:2], 0.0)
    np.testing.assert_array_equal(areas_native[:, [0, -1]], 0.0)
    assert np.all(areas_native[2:, 1:-1] > 0.0)
    expected = np.outer(-np.diff(edges[:, 0]), np.diff(edges[:, 1])).ravel()
    np.testing.assert_allclose(areas, expected)
    assert areas.sum() == pytest.approx(np.prod(np.ptp(data_grid.array, axis=0)))


# ---------------------------------------------------------------------------
# Windowed numba fast path (numpy branch)
# ---------------------------------------------------------------------------


def _dense_reference_forward(data_grid, mesh_pixels, weights, q):
    """The pre-fast-path definition: dense O(M x N) normal-CDF sum, rescaled
    so the data bounding box maps onto the unit square, clipped to [0, 1]."""
    from scipy.special import erf

    points = data_grid
    N = points.shape[0]
    w = np.full(N, 1.0 / N) if weights is None else weights / weights.sum()
    lo, hi = points.min(axis=0), points.max(axis=0)
    h = 1.0 * (hi - lo) / mesh_pixels

    def F_raw(qq):
        t = (qq[:, None, :] - points[None, :, :]) / h[None, None, :]
        return np.sum(w[None, :, None] * (0.5 * (1.0 + erf(t / np.sqrt(2.0)))), axis=1)

    F_lo = F_raw(lo[None, :])[0]
    F_hi = F_raw(hi[None, :])[0]
    return np.clip((F_raw(q) - F_lo[None, :]) / (F_hi - F_lo)[None, :], 0.0, 1.0)


@pytest.mark.parametrize("weighted", [False, True])
def test__forward_transform__windowed_numba_matches_dense_reference(weighted):
    data_grid, data_grid_over, weights = _seeded_inputs(M=300, K=500, seed=7)

    # queries beyond the data bounding box exercise the saturated tails
    q = np.concatenate(
        [
            data_grid_over,
            data_grid.min(axis=0) - 1.0 + np.zeros((1, 2)),
            data_grid.max(axis=0) + 1.0 + np.zeros((1, 2)),
        ]
    )

    fwd, _ = create_transforms(
        data_grid, mesh_pixels=16, mesh_weight_map=weights if weighted else None, xp=np
    )

    reference = _dense_reference_forward(
        data_grid, 16, weights if weighted else None, q
    )

    np.testing.assert_allclose(fwd(q), reference, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# The table which replaces the kernel sum at every query when there are many
# ---------------------------------------------------------------------------


def _table_case(name):
    """
    The (N, 2) points, weights, mesh pixels and bandwidth of a case which is hard for a table, or a typical one.
    """
    rng = np.random.default_rng(3)
    normal = rng.standard_normal((400, 2))
    uniform_weights = np.full(400, 1.0 / 400)

    if name == "typical":
        return normal, rng.uniform(0.1, 1.0, size=400), 30, 1.0
    if name == "all_weight_on_one_point":
        weights = np.full(400, 1.0e-12)
        weights[7] = 1.0
        return normal, weights, 30, 1.0
    if name == "all_weight_on_the_edge":
        weights = np.full(400, 1.0e-12)
        weights[np.argmin(normal[:, 0])] = 1.0
        return normal, weights, 30, 1.0
    if name == "caustic_and_outliers":
        points = 1.0e-9 * normal
        points[0], points[1] = [-50.0, -3.0], [2.0, 70.0]
        return points, uniform_weights, 30, 1.0
    if name == "two_clumps_with_a_gap":
        return np.sign(normal) * (1.0 + 1.0e-3 * normal**2), uniform_weights, 30, 1.0
    if name == "narrow_kernel":
        return normal, uniform_weights, 30, 0.1
    if name == "wide_kernel":
        return normal, uniform_weights, 30, 300.0
    if name == "three_points":
        return np.array([[0.0, 0.0], [1.0, 3.0], [0.2, 3.0]]), np.ones(3), 4, 1.0


TABLE_CASES = [
    "typical",
    "all_weight_on_one_point",
    "all_weight_on_the_edge",
    "caustic_and_outliers",
    "two_clumps_with_a_gap",
    "narrow_kernel",
    "wide_kernel",
    "three_points",
]


def _table_queries(points, total=40000):
    """Queries which cover the span of the points and a little beyond, sorted on both axes, and the points."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    even = np.linspace(lo - 0.01 * (hi - lo), hi + 0.01 * (hi - lo), total)

    return np.sort(np.concatenate([even, points]), axis=0)


def _transform_with_and_without_table(monkeypatch, points, w, n, bandwidth, q, xp=np):
    """The forward transform with the table, which must be the one used, and with the kernel sum at every query."""
    # NumPy uses the table only for more queries, which would make these tests slower.
    monkeypatch.setattr(
        rectangular,
        "KERNEL_TABLE_QUERIES_PER_PLACE_NUMPY",
        rectangular.KERNEL_TABLE_QUERIES_PER_PLACE,
    )
    assert (
        rectangular._kernel_table_blocks_from(
            total_queries=q.shape[0], mesh_pixels=n, bandwidth=bandwidth, xp=xp
        )
        > 0
    )

    def transform(points, w, q):
        return create_transforms(
            points, mesh_pixels=n, mesh_weight_map=w, bandwidth=bandwidth, xp=xp
        )[0](q)

    table = transform(points, w, q)
    with monkeypatch.context() as context:
        context.setattr(rectangular, "_kernel_table_blocks_from", lambda **kwargs: 0)
        exact = transform(points, w, q)

    return table, exact


@pytest.mark.parametrize("case", TABLE_CASES)
def test__kernel_table__is_the_kernel_sum_and_monotonic(case, monkeypatch):
    points, w, n, bandwidth = _table_case(case)
    q = _table_queries(points)

    table, exact = _transform_with_and_without_table(
        monkeypatch, points, w, n, bandwidth, q
    )

    # A kernel much wider than the span divides both by a small number, and so their rounding errors.
    rounding = 1.0e-13 * max(1.0, bandwidth / n)

    np.testing.assert_allclose(table, exact, rtol=0.0, atol=rounding)
    assert np.diff(table, axis=0).min() > -rounding
    assert table[0] == pytest.approx([0.0, 0.0], abs=rounding)
    assert table[-1] == pytest.approx([1.0, 1.0], abs=rounding)


def test__kernel_table__error_bound_is_reached_at_a_coarser_spacing(monkeypatch):
    """
    With all the weight on one point the error of the table is the bound the number of places is chosen by, so with
    three places per bandwidth it is at most `1.4e-6 / 3^8` and not far below it.
    """
    points, w, n, bandwidth = _table_case("all_weight_on_one_point")

    monkeypatch.setattr(rectangular, "KERNEL_TABLE_PLACES_PER_BANDWIDTH", 3)
    monkeypatch.setattr(rectangular, "KERNEL_TABLE_BLOCK", 1)
    table, exact = _transform_with_and_without_table(
        monkeypatch, points, w, n, bandwidth, _table_queries(points)
    )

    error = np.abs(table - exact).max()
    assert 0.5 * 1.374e-6 / 3**8 < error < 1.374e-6 / 3**8


def test__kernel_table__number_of_places_follows_from_the_bandwidth():
    def places_from(**kwargs):
        return (
            rectangular._kernel_table_blocks_from(**kwargs)
            * rectangular.KERNEL_TABLE_BLOCK
        )

    # At least 10 intervals per bandwidth.
    assert places_from(total_queries=10**6, mesh_pixels=30, bandwidth=1.0) == 320
    assert places_from(total_queries=10**6, mesh_pixels=32, bandwidth=1.0) == 384
    assert places_from(total_queries=10**6, mesh_pixels=30, bandwidth=0.1) == 3008
    assert places_from(total_queries=10**6, mesh_pixels=30, bandwidth=1.0e3) == 64

    # Few queries, a kernel so narrow that the table is no cheaper, and a bandwidth which is not a usable number.
    # A query costs less with NumPy, so that needs four times as many.
    jax = object()  # Every other `xp` than NumPy is JAX, which may not be installed.
    for xp, fewest in ((jax, 3000), (np, 12000)):
        kwargs = dict(mesh_pixels=30, bandwidth=1.0, xp=xp)
        assert places_from(total_queries=fewest, **kwargs) == 320
        assert places_from(total_queries=fewest - 1, **kwargs) == 0
    assert places_from(total_queries=10**6, mesh_pixels=30, bandwidth=0.001) == 0
    assert places_from(total_queries=10**6, mesh_pixels=30, bandwidth=0.0) == 0
    assert places_from(total_queries=10**6, mesh_pixels=30, bandwidth=np.nan) == 0


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test__kernel_table__points_at_the_edges_map_to_exactly_0_and_1(backend, monkeypatch):
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")
    monkeypatch.setattr(rectangular, "KERNEL_TABLE_QUERIES_PER_PLACE_NUMPY", 10)

    # Without exact edges, about half of these points would map to 1e-16 or 1 - 1e-16.
    for seed in range(10):
        points = np.random.default_rng(seed).normal(size=(2000, 2))
        transform, _ = rectangular.create_transforms(
            xp.asarray(points), mesh_pixels=16, xp=xp
        )
        unit = np.asarray(transform(xp.asarray(points)))

        assert rectangular._kernel_table_blocks_from(2000, 16, 1.0, xp=xp) > 0
        assert (unit[points.argmin(axis=0), [0, 1]] == 0.0).all()
        assert (unit[points.argmax(axis=0), [0, 1]] == 1.0).all()


def test__kernel_table__nan_and_infinite_queries(monkeypatch):
    points, w, n, bandwidth = _table_case("typical")
    q = _table_queries(points, total=5000)
    q[20, 1], q[30, 1] = np.inf, -np.inf

    table, exact = _transform_with_and_without_table(
        monkeypatch, points, w, n, bandwidth, q
    )

    np.testing.assert_allclose(table, exact, rtol=0.0, atol=1.0e-13)

    # A coordinate which is NaN stays NaN and changes no other. The sum of the NumPy path at a NaN gives 1.
    q[10, 0] = np.nan
    with_nan = create_transforms(
        points, mesh_pixels=n, mesh_weight_map=w, bandwidth=bandwidth
    )[0](q)

    assert np.isnan(with_nan[10, 0])
    with_nan[10, 0] = table[10, 0]
    np.testing.assert_array_equal(with_nan, table)


# ---------------------------------------------------------------------------
# Tied coordinates in the weighted rank-CDF transform (PyAutoArray#552)
#
# On an unlensed image grid every column and every row of the traced points is
# a tie block (316 points over 38 distinct coordinates per axis, up to 18-fold
# ties). The weighted branch used to accumulate the adapt weights in `argsort`
# order, and `np.argsort` (quicksort, unstable) and `jnp.argsort` (stable)
# order tied entries differently — moving sub-pixels between mesh cells and
# opening a 15.47-nat NumPy-vs-JAX log-likelihood gap. Giving every point of a
# tie block the block's final cumulative weight (the right-continuous
# empirical CDF) makes the transform a function of the point multiset alone.
# ---------------------------------------------------------------------------

# jax is an `[optional]` extra and is absent on the NumPy-only matrix env, so
# the JAX parity tests skip rather than fail there (same convention as
# test_mapper_util.py).
requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="requires jax (installed via the [optional] extras; absent on the NumPy-only matrix env)",
)


def _tied_lattice(n=7, seed=0):
    """
    An n x n lattice — n distinct coordinates per axis, n-fold ties on every
    one of them — with random positive weights normalised to 1, and a set of
    off-lattice queries.
    """
    rng = np.random.default_rng(seed)

    axis = np.linspace(-1.0, 1.0, n)
    points = np.array([[y, x] for y in axis for x in axis])

    weights = rng.uniform(0.1, 1.0, size=points.shape[0])
    weights = weights / weights.sum()

    queries = rng.uniform(-1.2, 1.2, size=(23, 2))

    return points, weights, queries


@requires_jax
def test__create_transforms_rank__weighted__tied_points__numpy_matches_jax():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    points, weights, queries = _tied_lattice()

    # The fixture must actually tie, or the test proves nothing.
    assert np.unique(points[:, 0]).size == 7
    assert points.shape[0] == 49

    fwd_np, rev_np = create_transforms_rank(points, mesh_weight_map=weights, xp=np)
    fwd_jax, rev_jax = create_transforms_rank(
        jnp.asarray(points), mesh_weight_map=jnp.asarray(weights), xp=jnp
    )

    forward_np = fwd_np(queries)
    forward_jax = np.asarray(fwd_jax(jnp.asarray(queries)))

    assert forward_jax == pytest.approx(forward_np, abs=1.0e-12)

    # Interior unit-square probes for the inverse.
    probes = np.random.default_rng(5).uniform(0.05, 0.95, size=(23, 2))

    inverse_np = rev_np(probes)
    inverse_jax = np.asarray(rev_jax(jnp.asarray(probes)))

    assert inverse_jax == pytest.approx(inverse_np, abs=1.0e-12)


def test__create_transforms_rank__weighted__tied_points__permutation_invariant():
    # The transform is a function of the (point, weight) multiset: permuting
    # the inputs is the same perturbation the backends' argsort tie-breaks
    # apply, without needing a second backend to express it.
    points, weights, queries = _tied_lattice(seed=1)

    fwd, rev = create_transforms_rank(points, mesh_weight_map=weights, xp=np)

    order = np.random.default_rng(7).permutation(points.shape[0])
    fwd_permuted, rev_permuted = create_transforms_rank(
        points[order], mesh_weight_map=weights[order], xp=np
    )

    probes = np.random.default_rng(9).uniform(0.05, 0.95, size=(23, 2))

    assert fwd_permuted(queries) == pytest.approx(fwd(queries), abs=1.0e-12)
    assert rev_permuted(probes) == pytest.approx(rev(probes), abs=1.0e-12)


def test__create_transforms_rank__weighted__untied_points__matches_plain_cumsum_interp():
    # Regression guard on the other side of the fix: with no ties the
    # right-continuous CDF must reduce, bit-for-bit, to the pre-fix formula
    # (interpolate cumsum(w[argsort]) at the sorted coordinates).
    points, weights, queries = _tied_lattice(seed=2)

    jitter = np.random.default_rng(11).uniform(-0.01, 0.01, size=points.shape)
    points = points + jitter

    assert np.unique(points[:, 0]).size == points.shape[0]
    assert np.unique(points[:, 1]).size == points.shape[0]

    fwd, _ = create_transforms_rank(points, mesh_weight_map=weights, xp=np)

    expected = np.empty((queries.shape[0], 2))
    for d in range(2):
        order = np.argsort(points[:, d], kind="stable")
        expected[:, d] = np.interp(
            queries[:, d],
            points[order, d],
            np.cumsum(weights[order]),
            left=0,
            right=1,
        )

    assert fwd(queries) == pytest.approx(expected, abs=0.0)


def test__create_transforms_rank__weighted__cdf_at_a_tie_is_the_whole_block():
    # Right-continuity: F(v) is the total weight of every point <= v, for
    # every tied coordinate v — not a partial sum through the block.
    points, weights, _ = _tied_lattice(seed=3)

    fwd, _ = create_transforms_rank(points, mesh_weight_map=weights, xp=np)

    for d in range(2):
        for value in np.unique(points[:, d]):
            query = np.zeros((1, 2))
            query[0, d] = value

            expected = weights[points[:, d] <= value].sum()

            assert fwd(query)[0, d] == pytest.approx(expected, abs=1.0e-12)

    # ... and the transform stays monotone non-decreasing along each axis.
    dense = np.linspace(points.min(axis=0) - 0.3, points.max(axis=0) + 0.3, 500)

    assert np.all(np.diff(fwd(dense), axis=0) >= 0.0)


def test__create_transforms_rank__unweighted__keeps_the_rank_staircase_at_ties():
    # Between two tied columns the unweighted CDF is flat up to one rank, and it steps by a whole column at each
    # tie. A CDF which is linear between the columns gives less accurate mesh magnifications on an unlensed grid.
    points, _, _ = _tied_lattice(n=7)
    N = points.shape[0]

    fwd, _ = create_transforms_rank(points, xp=np)

    columns = np.unique(points[:, 1])
    below = fwd(np.stack([columns - 1.0e-6] * 2, axis=1))[1:, 1]
    above = fwd(np.stack([columns + 1.0e-6] * 2, axis=1))[:-1, 1]

    assert above == pytest.approx(7.0 * np.arange(1, 7) / (N + 1), abs=1.0e-6)
    assert below == pytest.approx((7.0 * np.arange(1, 7) + 1.0) / (N + 1), abs=1.0e-6)


def _split_ties(points, seed):
    """
    The `points` with rounding-sized noise, which separates tied coordinates by up to ~1e-15 in a random order.
    """
    rng = np.random.default_rng(seed)
    return points + rng.uniform(-5.0e-16, 5.0e-16, size=points.shape)


@pytest.mark.parametrize("weighted", [True, False])
def test__create_transforms_rank__ties_split_by_rounding__same_as_exact_ties(weighted):
    # Border relocation separates a few tied coordinates by rounding, and not the same ones in NumPy and JAX
    # (PyAutoArray#781). Every point must still take the CDF of its whole tie block.
    points, weights, queries = _tied_lattice(seed=4)
    weights = weights if weighted else None

    split = _split_ties(points, seed=1)

    # The fixture must actually split the ties, or the test proves nothing.
    assert np.unique(points[:, 0]).size == 7
    assert np.unique(split[:, 0]).size > 20

    fwd, rev = create_transforms_rank(points, mesh_weight_map=weights, xp=np)
    fwd_split, rev_split = create_transforms_rank(split, mesh_weight_map=weights, xp=np)

    probes = np.random.default_rng(9).uniform(0.05, 0.95, size=(23, 2))

    assert fwd_split(queries) == pytest.approx(fwd(queries), abs=1.0e-12)
    assert rev_split(probes) == pytest.approx(rev(probes), abs=1.0e-12)

    # The points themselves are the queries when there is no over sampling.
    assert fwd_split(split) == pytest.approx(fwd(points), abs=1.0e-12)

    # Queries are rounded too, and may be at either side of a tie.
    for offset in (-1.0e-15, 1.0e-15):
        assert fwd_split(points + offset) == pytest.approx(fwd(points), abs=1.0e-12)


@requires_jax
@pytest.mark.parametrize("weighted", [True, False])
def test__rank__mappings__ties_split_by_rounding__numpy_matches_jax(weighted):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    points, weights, queries = _tied_lattice(seed=5)
    weights = weights if weighted else None

    def dense_mapping_from(data_grid, xp):
        # The points are among the queries, as when there is no over sampling.
        grid = np.concatenate([data_grid, queries])

        indices, mapping_weights = (
            adaptive_rectangular_mappings_weights_via_interpolation_from(
                source_grid_size=9,
                data_grid=xp.asarray(data_grid),
                data_grid_over_sampled=xp.asarray(grid),
                mesh_weight_map=None if weights is None else xp.asarray(weights),
                transform="rank",
                xp=xp,
            )
        )
        dense = np.zeros((grid.shape[0], 81))
        np.add.at(
            dense,
            (np.arange(grid.shape[0])[:, None], np.asarray(indices)),
            np.asarray(mapping_weights),
        )
        return dense

    # The backends round differently, so each is given ties which are split differently.
    assert dense_mapping_from(_split_ties(points, seed=2), jnp) == pytest.approx(
        dense_mapping_from(_split_ties(points, seed=3), np), abs=1.0e-10
    )


# ---------------------------------------------------------------------------
# The table of the kernel sum on the JAX path
# ---------------------------------------------------------------------------


@requires_jax
@pytest.mark.parametrize("case", TABLE_CASES)
def test__kernel_table__numpy_matches_jax(case):
    import jax
    import jax.numpy as jnp

    points, w, n, bandwidth = _table_case(case)
    q = _table_queries(points, total=10**4)

    def transform(points, w, q, xp):
        return create_transforms(
            points, mesh_pixels=n, mesh_weight_map=w, bandwidth=bandwidth, xp=xp
        )[0](q)

    expected = transform(points, w, q, np)
    args = [jnp.asarray(array) for array in (points, w, q)]
    atol = 1.0e-13 * max(1.0, bandwidth / n)

    for function in (transform, jax.jit(transform, static_argnames="xp")):
        np.testing.assert_allclose(
            np.asarray(function(*args, xp=jnp)), expected, rtol=0.0, atol=atol
        )


def _gradients_with_and_without_table(monkeypatch, value_from, args):
    """The gradient of ``value_from(*args)`` with the table and with the kernel sum at every query."""
    import jax

    gradient = jax.grad(value_from, argnums=tuple(range(len(args))))

    table = gradient(*args)
    with monkeypatch.context() as context:
        context.setattr(rectangular, "_kernel_table_blocks_from", lambda **kwargs: 0)
        exact = gradient(*args)

    return table, exact


@requires_jax
@pytest.mark.parametrize(
    "case",
    ["typical", "all_weight_on_one_point", "caustic_and_outliers", "narrow_kernel"],
)
def test__kernel_table__gradient_is_that_of_the_kernel_sum(case, monkeypatch):
    """
    The gradient of a smooth function of the transform, with respect to the points, the weights and the queries.

    The queries are those which map inside the unit square. At its edges the transform has a kink, and where it is
    within rounding of an edge the rounding decides on which side a query is, with and without the table.
    """
    import jax.numpy as jnp

    points, w, n, bandwidth = _table_case(case)
    monkeypatch.setattr(rectangular, "KERNEL_TABLE_QUERIES_PER_PLACE", 0)

    def transform(points, w, q, xp):
        return create_transforms(
            points, mesh_pixels=n, mesh_weight_map=w, bandwidth=bandwidth, xp=xp
        )[0](q)

    q = _table_queries(points, total=10**4)
    mapped = transform(points, w, q, np)
    inside = [
        axis[(unit > 1.0e-6) & (unit < 1.0 - 1.0e-6)]
        for axis, unit in zip(q.T, mapped.T)
    ]
    q = np.stack(
        [axis[np.linspace(0, len(axis) - 1, 1500).astype(int)] for axis in inside],
        axis=1,
    )

    phases = jnp.asarray(np.random.default_rng(0).uniform(0, 6, size=q.shape))

    table, exact = _gradients_with_and_without_table(
        monkeypatch,
        lambda *args: jnp.mean(jnp.sin(5.0 * transform(*args, xp=jnp) + phases)),
        [jnp.asarray(array) for array in (points, w, q)],
    )

    for i in range(3):
        scale = float(jnp.abs(exact[i]).max())
        assert scale > 0.0
        np.testing.assert_allclose(table[i], exact[i], rtol=0.0, atol=1.0e-9 * scale)


@requires_jax
def test__kernel_table__gradient_where_the_queries_are_the_points(monkeypatch):
    """Without over-sampling the queries are the points, so that some are exactly at the edges of the transform."""
    import jax.numpy as jnp

    points = np.random.default_rng(5).standard_normal((4000, 2))
    phases = jnp.asarray(np.random.default_rng(0).uniform(0, 6, size=points.shape))

    assert rectangular._kernel_table_blocks_from(
        total_queries=len(points), mesh_pixels=30, bandwidth=1.0, xp=jnp
    )

    def value_from(points):
        mapped = create_transforms(points, mesh_pixels=30, xp=jnp)[0](points)
        return jnp.mean(jnp.sin(5.0 * mapped + phases))

    (table,), (exact,) = _gradients_with_and_without_table(
        monkeypatch, value_from, [jnp.asarray(points)]
    )

    np.testing.assert_allclose(
        table, exact, rtol=0.0, atol=1.0e-9 * float(jnp.abs(exact).max())
    )


@requires_jax
def test__kernel_table__gradient_matches_finite_differences():
    """The queries, the points, and with them the span, all move."""
    import jax
    import jax.numpy as jnp

    points, w, n, bandwidth = _table_case("typical")
    # Inside the span of the points, because the transform has a kink at its edges.
    q = np.linspace(0.98 * points.min(axis=0), 0.98 * points.max(axis=0), 5000)
    rng = np.random.default_rng(1)
    phases = jnp.asarray(rng.uniform(0, 6, size=q.shape))
    move_points, move_q = rng.standard_normal(points.shape), rng.standard_normal(
        q.shape
    )

    def value(step):
        mapped = create_transforms(
            jnp.asarray(points + step * move_points),
            mesh_pixels=n,
            mesh_weight_map=jnp.asarray(w),
            bandwidth=bandwidth,
            xp=jnp,
        )[0](jnp.asarray(q + step * move_q))
        return jnp.mean(jnp.sin(5.0 * mapped + phases))

    step = 1.0e-5
    difference = (value(step) - value(-step)) / (2.0 * step)

    assert float(jax.grad(value)(0.0)) == pytest.approx(float(difference), rel=1.0e-6)
