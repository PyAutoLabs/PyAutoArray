"""
The adaptive rectangular interpolator, built on a per-axis CDF transform of
the traced source-plane coordinates so that the uniform mesh pixels adapt to
the density (or weight) of the traced points. Two transforms are provided,
selected by the ``transform`` argument threaded through this module:

**Empirical rank CDF** (``transform="rank"`` — the ``RectangularBilinear*``
meshes). The per-axis CDF is the empirical (weighted) rank CDF of the traced
points: a sort plus a cumulative sum, linearly interpolated between points.
O(N log N) per likelihood evaluation with no kernel hyperparameters — the
fast, conceptually simple CPU default. The trade-off is smoothness: the
transform is piecewise-linear in the queries and its dependence on the
traced-point *positions* passes through ranks, so with pixelization
over-sampling 1 (and on the interferometer sparse path, which has no
over-sampling) the likelihood is exactly piecewise-constant in mass/shear —
gradients are identically zero. Gradient (JAX sampler) users need
``over_sample_size_pixelization >= 4`` on imaging, or the kernel-CDF meshes.

**Kernel-density CDF** (``transform="kernel"`` — the ``RectangularRTU*``
meshes, the RTU formulation of Enzi et al., arXiv:2606.30620): per axis

    F(x) = sum_i w_i * Phi((x - x_i) / h)

where ``Phi`` is the standard normal CDF, ``x_i`` the traced points, ``w_i``
uniform weights (density adaption) or the normalized adapt-image weights
(image adaption), and ``h`` a bandwidth tied to the mesh resolution.

Properties of the kernel CDF, by construction:

- strictly monotone;
- C-infinity in the queries AND the traced-point positions — no ranks, no
  sorts, no ``argsort`` anywhere, so there is nothing to swap and the
  likelihood carries smooth mass/shear gradients in every configuration
  (including pixelization over-sampling 1 and the interferometer sparse
  path, where the empirical rank CDF is exactly piecewise-constant);
- duplicate-safe: coincident traced points simply stack their weights.

The kernel forward transform is rescaled so the data bounding box maps onto
the unit square exactly, clamping to [0, 1] outside the data range. With few
query points the kernel sum is taken at each of them. That is O(M_sub x N_data)
erf evaluations, which dominated the likelihood at production scale. With many
query points it is taken at evenly spaced places instead, at least ten per
bandwidth, and interpolated with a polynomial through its value and first three
derivatives at the two places around a query (``_kernel_cdf_table_from``). For
any distribution of points this is within 1.4e-14 of the sum, which is the size
of the sum's own rounding error, and it is three times continuously
differentiable in the queries.

The inverse — only needed at fixed unit-square grid values (mesh
pixel centres/edges) — is a linear-interp lookup on a small fixed table of
``n_knots`` knots spanning the data range; because the inverse queries are
constants, gradients flow smoothly through the table values.

Both transforms warp the same lattice; the 4-pixel bilinear interpolation of
``adaptive_rectangular_mappings_weights_via_interpolation_from`` is shared.
"""

import math

import numpy as np
from functools import partial
from typing import Optional

from autonerves import cached_property

from autoarray import numba_util

from autoarray.inversion.mesh.interpolator.abstract import AbstractInterpolator
from autoarray.util.lazy_jit import lazy_jit


def forward_interp(xp, yp, x):
    import jax
    import jax.numpy as jnp

    return jax.vmap(jnp.interp, in_axes=(1, 1, 1, None, None), out_axes=(1))(
        x, xp, yp, 0, 1
    )


def forward_interp_np(xp, yp, x):
    """
    xp: (N, M)
    yp: (N, M)
    x : (K, M)  ← query points per column
    """

    if yp.ndim == 1 and xp.ndim == 2:
        yp = np.broadcast_to(yp[:, None], xp.shape)

    K, M = x.shape

    out = np.empty((K, 2), dtype=xp.dtype)

    for j in range(2):
        out[:, j] = np.interp(x[:, j], xp[:, j], yp[:, j], left=0, right=1)

    return out


def reverse_interp(xp, yp, x):
    import jax
    import jax.numpy as jnp

    return jax.vmap(jnp.interp, in_axes=(1, 1, 1), out_axes=(1))(x, xp, yp)


def reverse_interp_np(xp, yp, x):
    """
    xp : (N,) or (N, M)
    yp : (N, M)
    x  : (K, M)   query points per column
    """

    # Ensure xp is 2D: (N, M)
    if xp.ndim == 1 and yp.ndim == 2:  # (N, 1)
        xp = np.broadcast_to(xp[:, None], yp.shape)

    # Shapes
    K, M = x.shape

    # Output
    out = np.empty((K, 2), dtype=yp.dtype)

    # Column-wise interpolation (cannot avoid this loop in pure NumPy)
    for j in range(2):
        out[:, j] = np.interp(x[:, j], xp[:, j], yp[:, j])

    return out


KERNEL_CDF_DEFAULT_BANDWIDTH: float = 1.0
KERNEL_CDF_DEFAULT_KNOTS: int = 64

# Queries per block of the forward-transform evaluation. The exact kernel sum
# broadcasts an (M, N, 2) array; blocking the query dimension caps the peak at
# (block, N, 2) — 512 queries × 15.4k points × 2 axes × 8 B ≈ 126 MB at
# production imaging scale (previously ~60 GB unblocked at M ≈ 246k). Values
# are identical to float precision: the sum over points is unchanged, blocks
# only tile the query axis.
KERNEL_FORWARD_BLOCK: int = 512

# The table which replaces the kernel sum at every query when there are many (see `_kernel_cdf_table_from`). The
# interpolation error is at most `max|phi^(7)| / (8! 2^8) r^8 = 1.4e-6 r^8`, where `r` is the spacing of the places
# in bandwidths, because the weights sum to 1. Ten places per bandwidth give 1.4e-14, whatever the points are.
KERNEL_TABLE_PLACES_PER_BANDWIDTH: int = 10

# Places per block of the table's evaluation, which bounds the memory as `KERNEL_FORWARD_BLOCK` does.
KERNEL_TABLE_BLOCK: int = 64

# The table is used if there are at least this many queries per place. On a CPU core a place costs as much as 3 queries
# with JAX. With NumPy it costs as much as 12 for a bandwidth of 1 and 32 for one of 0.1, because there the sum at a
# query leaves out the points which are far away.
KERNEL_TABLE_QUERIES_PER_PLACE: int = 10
KERNEL_TABLE_QUERIES_PER_PLACE_NUMPY: int = 40

_SQRT2 = np.sqrt(2.0)

# Phi(t) saturates to exactly-representable 0/1 contributions in fp64 well
# inside |t| = 9: the dropped tail terms are < 1e-19 of the weight sum, far
# below the ~1e-13 accumulation noise of the blocked numpy sum the windowed
# numba kernel replaces (measured max deviation 1e-13 on the hst fiducial).
_KERNEL_CDF_SATURATION_T = 9.0


@numba_util.jit()
def _kernel_cdf_dim_windowed(p_sorted, w_sorted, w_prefix, h_d, q, T):
    """
    Exact 1D weighted kernel CDF ``F(q) = sum_i w_i Phi((q - p_i) / h)`` for
    one dimension, evaluated with a saturation window over sorted points.

    Points below ``q - T h`` contribute exactly their weight (prefix sum);
    points above ``q + T h`` contribute zero; only the window is summed with
    ``erfc``. Replaces the O(M x N) blocked numpy broadcast on the numpy path
    — same values to ~1e-13 (see ``_KERNEL_CDF_SATURATION_T``) at ~3x the
    speed and none of the ~126 MB per-block temporaries; the blocked numpy
    implementation remains the JAX-path/differentiable reference.

    Sorting note: the module docstring's "no sorts anywhere" invariant is a
    JAX-differentiability guarantee. This kernel runs only on the ``xp is
    np`` branch, which carries no gradients — the sort is an internal
    evaluation order and the returned VALUES are those of the sort-free sum.
    """
    out = np.empty(q.shape[0])
    inv = 1.0 / (h_d * 1.4142135623730951)
    for m in range(q.shape[0]):
        qm = q[m]
        a = np.searchsorted(p_sorted, qm - T * h_d)
        b = np.searchsorted(p_sorted, qm + T * h_d)
        acc = w_prefix[a]
        for i in range(a, b):
            acc += w_sorted[i] * 0.5 * math.erfc((p_sorted[i] - qm) * inv)
        out[m] = acc
    return out


def _norm_cdf(t, xp):
    """Standard normal CDF, xp-aware (scipy erf on numpy, jax.scipy under jax)."""
    if xp is np:
        from scipy.special import erf
    else:
        from jax.scipy.special import erf

    return 0.5 * (1.0 + erf(t / _SQRT2))


# Scaled coordinates (standard deviation of order one) closer than this are tied in the rank CDF. Rounding separates
# coordinates which should be equal by up to ~1e-15, and distinct traced coordinates are very rarely this close.
_RANK_CDF_TIE_TOLERANCE: float = 1.0e-12


def _tied_coordinates_shared_from(sorted_coordinates, xp=np):
    """
    The sorted (N,) coordinates of one axis, with every point of a tie block moved
    to one shared coordinate just below the block.

    Points are tied if they are within ``_RANK_CDF_TIE_TOLERANCE`` of each other.
    The shared coordinate is that tolerance below the lowest of them, so a query
    which rounding places at either side of the block is above it. Points which
    are not tied are unchanged bit-for-bit.
    """
    first = xp.searchsorted(
        sorted_coordinates, sorted_coordinates - _RANK_CDF_TIE_TOLERANCE, side="left"
    )
    last = (
        xp.searchsorted(
            sorted_coordinates,
            sorted_coordinates + _RANK_CDF_TIE_TOLERANCE,
            side="right",
        )
        - 1
    )

    return xp.where(
        last > first,
        sorted_coordinates[first] - _RANK_CDF_TIE_TOLERANCE,
        sorted_coordinates,
    )


def create_transforms_rank(traced_points, mesh_weight_map=None, xp=np):
    """
    Build the per-axis empirical rank-CDF transform pair (the ``Bilinear``
    meshes' lattice transform).

    The CDF is the empirical (weighted) rank CDF of the traced points — a
    sort plus a cumulative sum, linearly interpolated between points — so a
    likelihood evaluation costs O(N log N) with no kernel hyperparameters.

    Tied coordinates (an unlensed image grid ties every column and every row)
    are handled in the weighted branch by giving all points of a tie block
    the block's final cumulative weight, i.e. the right-continuous empirical
    CDF, which makes the transform independent of the backend's ``argsort``
    tie-break and of the input ordering (PyAutoArray#552). The unweighted
    branch keeps its historical rank staircase (ranks are the same whichever
    tied point is picked, so it was never backend-dependent).

    Ties can be split by rounding. A lens which is symmetric about a grid axis
    ties mirrored pixels, and border relocation then separates a few of them by
    ~1e-16, not the same ones in every backend. The CDF would step by a whole
    point's weight across that gap, so coordinates within
    ``_RANK_CDF_TIE_TOLERANCE`` of each other are first put back on one shared
    coordinate (PyAutoArray#781). Coordinates which are not tied are unchanged
    bit-for-bit.

    Recovered from the pre-consolidation implementation (PR #402 deleted it
    when the kernel CDF took the plain class names); see the module
    docstring for the gradient trade-off versus the kernel CDF.

    The returned ``transform`` maps (scaled) source-plane coordinates into
    the unit square and ``inv_transform`` maps unit-square coordinates back
    to the (scaled) source plane.

    Parameters
    ----------
    traced_points
        The (N, 2) scaled source-plane coordinates the CDF adapts to.
    mesh_weight_map
        Optional (N,) weights from the adapt image (image adaption). ``None``
        gives uniform weights (density adaption).
    xp
        The array library to use (numpy or jax.numpy).
    """
    N = traced_points.shape[0]

    if mesh_weight_map is None:
        t = xp.arange(1, N + 1) / (N + 1)
        t = xp.stack([t, t], axis=1)
        sort_points = xp.sort(traced_points, axis=0)
    else:
        sdx = xp.argsort(traced_points, axis=0)
        sort_points = xp.take_along_axis(traced_points, sdx, axis=0)
        t = xp.stack([mesh_weight_map, mesh_weight_map], axis=1)
        t = xp.take_along_axis(t, sdx, axis=0)
        t = xp.cumsum(t, axis=0)

    highest = sort_points[-1:] + _RANK_CDF_TIE_TOLERANCE
    sort_points = xp.stack(
        [_tied_coordinates_shared_from(sort_points[:, d], xp=xp) for d in range(2)],
        axis=1,
    )

    if mesh_weight_map is not None:
        # Tied coordinates: every point of a tie block takes the block's final
        # cumulative weight -- the right-continuous empirical CDF -- so the
        # transform is a function of the point multiset only. Without this the
        # partial sums inside a block follow whatever order ``argsort`` gave the
        # tied entries, and ``np.argsort`` (quicksort, unstable) and
        # ``jnp.argsort`` (stable) give different ones: on an unlensed image grid
        # (up to 18 points tied per coordinate) that moved sub-pixels between
        # mesh cells and opened a 15-nat NumPy-vs-JAX log-likelihood gap
        # (PyAutoArray#552). Untied points are unchanged bit-for-bit.
        t = xp.stack(
            [
                t[
                    xp.searchsorted(sort_points[:, d], sort_points[:, d], side="right")
                    - 1,
                    d,
                ]
                for d in range(2)
            ],
            axis=1,
        )

    # The points of the uppermost tie block are above its shared coordinate, but
    # not outside the CDF, so the forward table ends at the highest traced point.
    forward_points = xp.concatenate([sort_points, highest])
    forward_t = xp.concatenate([t, t[-1:]])

    if xp.__name__.startswith("jax"):
        transform = partial(forward_interp, forward_points, forward_t)
        inv_transform = partial(reverse_interp, t, sort_points)
        return transform, inv_transform

    transform = partial(forward_interp_np, forward_points, forward_t)
    inv_transform = partial(reverse_interp_np, t, sort_points)
    return transform, inv_transform


@lazy_jit(static_argnames=("block_size",))
def _kernel_cdf_blocked(q, points, w, h, block_size):
    """
    The un-normalised kernel CDF of ``create_transforms`` at the (M, 2) coordinates ``q`` on the JAX path, evaluated
    in blocks of ``block_size`` rows to bound the memory.

    A module-level function whose arrays are all arguments, so that an eager call (``Analysis.fit_for_visualization``)
    reuses its compiled loop (see ``autoarray.util.lazy_jit.lazy_jit``).
    """
    import jax
    import jax.numpy as jnp

    def F_raw_block(q_block):
        t = (q_block[:, None, :] - points[None, :, :]) / h[None, None, :]
        return jnp.sum(w[None, :, None] * _norm_cdf(t, jnp), axis=1)

    M = q.shape[0]
    n_blocks = -(-M // block_size)
    pad = n_blocks * block_size - M
    q_padded = jnp.pad(q, ((0, pad), (0, 0)))
    blocks = q_padded.reshape(n_blocks, block_size, 2)
    out = jax.lax.map(F_raw_block, blocks)
    return out.reshape(n_blocks * block_size, 2)[:M]


def _kernel_table_blocks_from(
    total_queries: int, mesh_pixels: int, bandwidth, xp=np
) -> int:
    """
    The number of blocks of ``KERNEL_TABLE_BLOCK`` places in the table of the kernel sum, or 0 if the sum is taken at
    every query.

    The number of places per axis follows from the bandwidth, which is ``bandwidth / mesh_pixels`` of the span of the
    points. A narrow kernel needs many places, so with few queries the exact sum is cheaper and is used. The shapes of
    the table must be known when JAX traces, so the exact sum is also used if the bandwidth is not a known number.
    """
    try:
        bandwidth = float(bandwidth)
    except TypeError:  # a JAX tracer
        return 0

    # The places of a table for a bandwidth of 1.
    places = KERNEL_TABLE_PLACES_PER_BANDWIDTH * mesh_pixels

    queries_per_place = (
        KERNEL_TABLE_QUERIES_PER_PLACE_NUMPY
        if xp is np
        else KERNEL_TABLE_QUERIES_PER_PLACE
    )

    # Not written as a division, so that a bandwidth of zero or NaN gives the exact sum.
    if not total_queries * bandwidth >= queries_per_place * places:
        return 0

    # Both ends of the table are places, so a table has one more place than it has intervals.
    return math.ceil(places / bandwidth) // KERNEL_TABLE_BLOCK + 1


def _kernel_cdf_table_from(points, w, h, lo, hi, total_blocks, block_size, xp=np):
    """
    The first four Taylor coefficients of the un-normalised kernel CDF of ``create_transforms``, at
    ``total_blocks * block_size`` evenly spaced places from ``lo`` to ``hi`` on each axis.

    The coefficients are the value and the first three derivatives, each divided by its factorial, for a distance which
    is measured in spacings of the places. The derivatives of ``Phi(t)`` are ``phi``, ``-t phi`` and ``(t^2 - 1) phi``,
    so all three need only one ``exp`` more than the value.

    Returns
    -------
    The (places, 4, 2) array of the coefficients of every place, for the two axes.
    """
    total_places = total_blocks * block_size
    step = (hi - lo) / (total_places - 1)
    r = step / h

    def block_from(index):
        places = lo + index[:, None] * step
        t = (places[:, None, :] - points[None, :, :]) / h
        w_pdf = w[None, :, None] * xp.exp(-0.5 * t**2) / (_SQRT2 * np.sqrt(np.pi))

        return xp.stack(
            [
                xp.sum(w[None, :, None] * _norm_cdf(t, xp), axis=1),
                xp.sum(w_pdf, axis=1) * r,
                xp.sum(-t * w_pdf, axis=1) * r**2 / 2.0,
                xp.sum((t**2 - 1.0) * w_pdf, axis=1) * r**3 / 6.0,
            ],
            axis=1,
        )

    blocks = xp.arange(total_places).reshape(total_blocks, block_size)

    if xp is np:
        return np.concatenate([block_from(index) for index in blocks])

    import jax

    # The reverse pass computes a block again instead of storing its (block_size, N, 2) arrays.
    table = jax.lax.map(jax.checkpoint(block_from), blocks)

    return table.reshape(total_places, 4, 2)


def _kernel_cdf_via_table_from(
    q, points, w, h, lo, hi, total_blocks, block_size, xp=np
):
    """
    The un-normalised kernel CDF of ``create_transforms`` at the (M, 2) coordinates ``q``, from a table of it (see
    ``_kernel_cdf_table_from``).

    Between two places it is the polynomial of degree 7 with the value and the first three derivatives of the sum at
    both. The error is given at ``KERNEL_TABLE_PLACES_PER_BANDWIDTH``. Coordinates outside ``[lo, hi]`` are moved to
    the edge, where the transform is 0 or 1.
    """
    table = _kernel_cdf_table_from(
        points=points,
        w=w,
        h=h,
        lo=lo,
        hi=hi,
        total_blocks=total_blocks,
        block_size=block_size,
        xp=xp,
    )
    total_places = total_blocks * block_size

    x = (xp.clip(q, lo, hi) - lo) / (hi - lo) * (total_places - 1)
    # A NaN coordinate gives a NaN through `x`, whichever place it is given here.
    lower = xp.clip(xp.floor(xp.nan_to_num(x)), 0, total_places - 2).astype(int)
    x = x - lower
    y = 1.0 - x

    axes = xp.arange(2)[None, :]
    v0, a0, b0, c0 = (table[lower, i, axes] for i in range(4))
    v1, a1, b1, c1 = (table[lower + 1, i, axes] for i in range(4))

    from_lower = (
        y**4
        * x
        * (a0 * (1.0 + x * (4.0 + x * 10.0)) + x * (b0 * (1.0 + 4.0 * x) + x * c0))
    )
    from_upper = (
        x**4
        * y
        * (y * (b1 * (1.0 + 4.0 * y) - y * c1) - a1 * (1.0 + y * (4.0 + y * 10.0)))
    )
    rise = x**4 * (1.0 + y * (4.0 + y * (10.0 + y * 20.0)))

    # Written with the difference of the two values, so that a gap between the points, where they are equal, is flat.
    return v0 + (v1 - v0) * rise + from_lower + from_upper


# The same function compiled once per input shape, for an eager call on the JAX path.
_kernel_cdf_via_table_jitted_from = lazy_jit(
    static_argnames=("total_blocks", "block_size", "xp")
)(_kernel_cdf_via_table_from)


def create_transforms(
    traced_points,
    mesh_pixels: int,
    mesh_weight_map=None,
    bandwidth: float = KERNEL_CDF_DEFAULT_BANDWIDTH,
    n_knots: int = KERNEL_CDF_DEFAULT_KNOTS,
    xp=np,
):
    """
    Build the per-axis kernel-density CDF transform pair.

    The returned ``transform`` maps (scaled) source-plane coordinates into the
    unit square and ``inv_transform`` maps unit-square coordinates back to the
    (scaled) source plane.

    Parameters
    ----------
    traced_points
        The (N, 2) scaled source-plane coordinates the CDF adapts to.
    mesh_pixels
        Mesh pixels per axis; sets the default bandwidth scale
        ``h = bandwidth * data_span / mesh_pixels`` per axis.
    mesh_weight_map
        Optional (N,) weights from the adapt image (image adaption). ``None``
        gives uniform weights (density adaption).
    bandwidth
        Bandwidth in units of the mesh pixel scale (data span / mesh_pixels).
        Smaller values track the point density more sharply (approaching the
        empirical CDF and its staircase); larger values smooth the mesh
        geometry towards uniform.
    n_knots
        Size of the fixed knot table used to invert the CDF.
    xp
        The array library to use (numpy or jax.numpy).
    """
    points = traced_points
    N = points.shape[0]

    if mesh_weight_map is None:
        w = xp.full((N,), 1.0 / N)
    else:
        w = mesh_weight_map / xp.sum(mesh_weight_map)

    lo = xp.min(points, axis=0)
    hi = xp.max(points, axis=0)
    span = hi - lo
    h = bandwidth * span / mesh_pixels

    if xp.__name__.startswith("jax"):

        def F_raw(q):
            return _kernel_cdf_blocked(
                q=q, points=points, w=w, h=h, block_size=KERNEL_FORWARD_BLOCK
            )

    else:
        # numpy fast path: per-dimension sorted points + weight prefix sums,
        # evaluated by the windowed numba kernel. Same values as the blocked
        # broadcast of `_kernel_cdf_blocked` to ~1e-13; that implementation stays
        # as the JAX branch and the differentiable reference.
        _p_sorted = []
        _w_sorted = []
        _w_prefix = []
        for _d in range(2):
            _order = np.argsort(points[:, _d], kind="stable")
            _p_sorted.append(np.ascontiguousarray(np.asarray(points)[_order, _d]))
            _w_sorted.append(np.ascontiguousarray(np.asarray(w)[_order]))
            _w_prefix.append(np.concatenate([[0.0], np.cumsum(_w_sorted[_d])]))

        def F_raw(q):
            q = np.asarray(q)
            out = np.empty_like(q)
            for d in range(2):
                out[:, d] = _kernel_cdf_dim_windowed(
                    _p_sorted[d],
                    _w_sorted[d],
                    _w_prefix[d],
                    float(h[d]),
                    np.ascontiguousarray(q[:, d]),
                    _KERNEL_CDF_SATURATION_T,
                )
            return out

    # The unit square maps onto the data bounding box exactly (the kernel
    # tails outside [lo, hi] are absorbed by the rescale).
    u = xp.linspace(0.0, 1.0, n_knots)
    knots = lo[None, :] + u[:, None] * span[None, :]

    F_knots_raw = F_raw(knots)
    F_lo = F_knots_raw[0]
    F_hi = F_knots_raw[-1]
    denom = F_hi - F_lo

    F_knots = (F_knots_raw - F_lo[None, :]) / denom[None, :]

    def F_raw_at_queries(q):
        total_blocks = _kernel_table_blocks_from(
            total_queries=q.shape[0],
            mesh_pixels=mesh_pixels,
            bandwidth=bandwidth,
            xp=xp,
        )

        if total_blocks == 0:
            return F_raw(q)

        via_table_from = (
            _kernel_cdf_via_table_jitted_from
            if xp.__name__.startswith("jax")
            else _kernel_cdf_via_table_from
        )

        F_q = via_table_from(
            q=q,
            points=points,
            w=w,
            h=h,
            lo=lo,
            hi=hi,
            total_blocks=total_blocks,
            block_size=KERNEL_TABLE_BLOCK,
            xp=xp,
        )

        # The table rounds differently from the sum which gives `F_lo` and `F_hi`, so the edges are given those values.
        # A point at the edge then maps to exactly 0 or 1, and not to a neighbouring cell of the mesh.
        return xp.where(q <= lo, F_lo, xp.where(q >= hi, F_hi, F_q))

    def transform(q):
        F_q = (F_raw_at_queries(q) - F_lo[None, :]) / denom[None, :]
        return xp.clip(F_q, 0.0, 1.0)

    if xp.__name__.startswith("jax"):
        inv_transform = partial(reverse_interp, F_knots, knots)
        return transform, inv_transform

    inv_transform = partial(reverse_interp_np, F_knots, knots)
    return transform, inv_transform


def _transforms_from(
    source_grid_scaled,
    mesh_pixels: int,
    mesh_weight_map,
    bandwidth: float,
    n_knots: int,
    transform: str,
    xp,
):
    """
    Dispatch to the requested lattice-transform pair: the empirical rank CDF
    (``"rank"``, the Bilinear meshes — ``bandwidth`` / ``n_knots`` unused) or
    the kernel-density CDF (``"kernel"``, the RTU meshes).
    """
    if transform == "rank":
        return create_transforms_rank(
            source_grid_scaled, mesh_weight_map=mesh_weight_map, xp=xp
        )
    if transform != "kernel":
        raise ValueError(f"transform must be 'rank' or 'kernel', got {transform!r}.")
    return create_transforms(
        source_grid_scaled,
        mesh_pixels=mesh_pixels,
        mesh_weight_map=mesh_weight_map,
        bandwidth=bandwidth,
        n_knots=n_knots,
        xp=xp,
    )


def adaptive_rectangular_transformed_grid_from(
    data_grid,
    grid,
    mesh_pixels: int,
    mesh_weight_map=None,
    bandwidth: float = KERNEL_CDF_DEFAULT_BANDWIDTH,
    n_knots: int = KERNEL_CDF_DEFAULT_KNOTS,
    transform: str = "kernel",
    xp=np,
):
    """Map unit-square coordinates back to the source plane via the adaptive CDF."""
    mu = data_grid.mean(axis=0)
    scale = data_grid.std(axis=0).min()
    source_grid_scaled = (data_grid - mu) / scale

    _, inv_transform = _transforms_from(
        source_grid_scaled,
        mesh_pixels=mesh_pixels,
        mesh_weight_map=mesh_weight_map,
        bandwidth=bandwidth,
        n_knots=n_knots,
        transform=transform,
        xp=xp,
    )

    def inv_full(U):
        return inv_transform(U) * scale + mu

    return inv_full(grid)


def adaptive_rectangular_areas_from(
    source_grid_shape,
    data_grid,
    mesh_weight_map=None,
    bandwidth: float = KERNEL_CDF_DEFAULT_BANDWIDTH,
    n_knots: int = KERNEL_CDF_DEFAULT_KNOTS,
    transform: str = "kernel",
    xp=np,
):
    """The source-plane area of every mesh pixel under the adaptive CDF transform."""
    edges_y = xp.linspace(1, 0, source_grid_shape[0] + 1)
    edges_x = xp.linspace(0, 1, source_grid_shape[1] + 1)

    mu = data_grid.mean(axis=0)
    scale = data_grid.std(axis=0).min()
    source_grid_scaled = (data_grid - mu) / scale

    _, inv_transform = _transforms_from(
        source_grid_scaled,
        mesh_pixels=source_grid_shape[0],
        mesh_weight_map=mesh_weight_map,
        bandwidth=bandwidth,
        n_knots=n_knots,
        transform=transform,
        xp=xp,
    )

    def inv_full(U):
        return inv_transform(U) * scale + mu

    pixel_edges = inv_full(xp.stack([edges_y, edges_x]).T)
    pixel_lengths = xp.diff(pixel_edges, axis=0).squeeze()

    dy = pixel_lengths[:, 0]
    dx = pixel_lengths[:, 1]

    return xp.abs(xp.outer(dy, dx).flatten())


def adaptive_rectangular_node_centres_from(
    source_grid_shape,
    data_grid,
    mesh_weight_map=None,
    bandwidth: float = KERNEL_CDF_DEFAULT_BANDWIDTH,
    n_knots: int = KERNEL_CDF_DEFAULT_KNOTS,
    transform: str = "kernel",
    xp=np,
):
    """
    The source-plane (y,x) centre of every node of the adaptive rectangular mesh,
    in the mapper's pixel order — the position where node ``(r, c)``'s
    interpolation basis function peaks, so that reconstruction value ``k`` lives
    at centre ``k``.

    The mapper of ``adaptive_rectangular_mappings_weights_via_interpolation_from``
    places the source plane in index space via ``g = (source_grid_size - 3) * U + 1``
    with ``U`` the forward CDF transform, and its ``flatten`` puts y index-space
    node ``k`` on row ``n - k`` and x node ``k`` on column ``k``. Node ``(r, c)``
    is therefore at unit-square coordinate

        U_y = (n - r - 1) / (n - 3),    U_x = (c - 1) / (n - 3),

    mapped back through the SAME inverse CDF. The transform is separable, so each
    axis is inverted once and the centres are their outer grid (row-major from
    the top-left, like the uniform overlay this replaces).

    Guard nodes (rows 0 and 1, columns 0 and ``n - 1``) have ``U`` outside
    ``[0, 1]``; the inverse CDF clamps them to the edge of the data span, so they
    sit on the border of the region the mapper samples (they carry zero
    interpolation weight and zero area).

    The mapper indexes a square mesh; for a non-square ``source_grid_shape`` each
    axis uses its own pixel count, so there is still one centre per pixel.
    """
    n_y, n_x = source_grid_shape

    mu = data_grid.mean(axis=0)
    scale = data_grid.std(axis=0).min()
    source_grid_scaled = (data_grid - mu) / scale

    _, inv_transform = _transforms_from(
        source_grid_scaled,
        mesh_pixels=n_y,
        mesh_weight_map=mesh_weight_map,
        bandwidth=bandwidth,
        n_knots=n_knots,
        transform=transform,
        xp=xp,
    )

    # the transform is per axis, so invert each axis's node coordinates in its own
    # column (the other column is unused)
    rows = xp.arange(n_y)
    cols = xp.arange(n_x)
    unit_y = (n_y - rows - 1) / (n_y - 3)
    unit_x = (cols - 1) / (n_x - 3)

    y_nodes = inv_transform(xp.stack([unit_y, xp.zeros(n_y)], axis=1))[:, 0]
    x_nodes = inv_transform(xp.stack([xp.zeros(n_x), unit_x], axis=1))[:, 1]

    y = xp.repeat(y_nodes * scale + mu[0], n_x)
    x = xp.tile(x_nodes * scale + mu[1], n_y)

    return xp.stack([y, x], axis=1)


# Samples per axis of the 1D quadrature in `adaptive_rectangular_hat_areas_from`.
# Against 40001 samples on a 12x12 mesh (PyAutoArray#659) the per-node error is
# ~1e-6 on the smooth kernel CDF and ~6e-4 on the rank CDF's staircase over an
# unlensed (fully tied) grid, its worst case.
HAT_AREA_QUADRATURE_SAMPLES: int = 4097


def adaptive_rectangular_hat_areas_from(
    source_grid_size: int,
    data_grid,
    data_grid_over_sampled,
    mesh_weight_map=None,
    bandwidth: float = KERNEL_CDF_DEFAULT_BANDWIDTH,
    n_knots: int = KERNEL_CDF_DEFAULT_KNOTS,
    transform: str = "kernel",
    n_samples: int = HAT_AREA_QUADRATURE_SAMPLES,
    xp=np,
):
    """
    The exact source-plane integral of every node's interpolation basis
    function on the adaptive rectangular mesh — the quadrature weights for which
    ``sum(reconstruction * areas)`` is the integral of the reconstructed source.

    The mapper of ``adaptive_rectangular_mappings_weights_via_interpolation_from``
    gives node ``(r, c)`` the separable basis function

        phi_rc(y, x) = hat_r(g_y(y)) * hat_c(g_x(x)),
        g(.) = (source_grid_size - 3) * U(.) + 1,

    where ``U`` is the forward CDF transform and ``hat_k(g) = max(0, 1 - |g - k|)``
    in index space (rows flipped, ``row = n - i``). Its integral is therefore
    the outer product of two 1D integrals, ``q_y(r) * q_x(c)``, each evaluated
    here by trapezoid quadrature of ``hat_k(g(t))`` along the axis through the
    SAME forward transform the mapper uses. Pushing the node-midpoint cell edges
    through the inverse CDF instead (``areas_transformed``) is only correct where
    the CDF is linear across a cell; on a steep adapt-image CDF or the rank CDF's
    tied-coordinate staircase it was biased by up to ~20% per node.

    The domain is the bounding box of the over-sampled data grid — the region the
    mapper actually samples — so the areas sum to that box's area. Guard nodes
    (rows 0 and 1, columns 0 and n - 1) are never reached by ``g`` and get zero.
    Differentiable under JAX (no sorts on the kernel path; the rank path's sort
    is the same one the mapper already uses).
    """
    mu = data_grid.mean(axis=0)
    scale = data_grid.std(axis=0).min()
    source_grid_scaled = (data_grid - mu) / scale

    transform_func, _ = _transforms_from(
        source_grid_scaled,
        mesh_pixels=source_grid_size,
        mesh_weight_map=mesh_weight_map,
        bandwidth=bandwidth,
        n_knots=n_knots,
        transform=transform,
        xp=xp,
    )

    lo = xp.min(data_grid_over_sampled, axis=0)
    hi = xp.max(data_grid_over_sampled, axis=0)
    u = xp.linspace(0.0, 1.0, n_samples)
    samples = lo[None, :] + u[:, None] * (hi - lo)[None, :]

    g = (source_grid_size - 3) * transform_func((samples - mu) / scale) + 1

    # The mapper's `flatten` puts y index-space node k on row n - k and x node k
    # on column k, so row r holds y node n - r (row 0 is node n, never reached).
    n = source_grid_size
    nodes = xp.stack([n - xp.arange(n), xp.arange(n)], axis=0)
    hats = xp.clip(1.0 - xp.abs(g[:, :, None] - nodes[None, :, :]), 0.0, None)

    # trapezoid rule along each axis: (n_samples, 2, n) -> (2, n)
    dt = ((hi - lo) / (n_samples - 1))[:, None]
    q = dt * (xp.sum(hats, axis=0) - 0.5 * (hats[0] + hats[-1]))

    return xp.outer(q[0], q[1]).ravel()


def adaptive_rectangular_mappings_weights_via_interpolation_from(
    source_grid_size: int,
    data_grid,
    data_grid_over_sampled,
    mesh_weight_map=None,
    bandwidth: float = KERNEL_CDF_DEFAULT_BANDWIDTH,
    n_knots: int = KERNEL_CDF_DEFAULT_KNOTS,
    transform: str = "kernel",
    xp=np,
):
    """
    Compute bilinear interpolation indices and weights for mapping an oversampled
    source-plane grid onto a regular rectangular pixelization.

    This function takes a set of irregularly-sampled source-plane coordinates and
    builds an adaptive mapping onto a `source_grid_size x source_grid_size` rectangular
    pixelization using bilinear interpolation. The interpolation is expressed as:

        f(x, y) ≈ w_bl * f(ix_down, iy_down) +
                  w_br * f(ix_up,   iy_down) +
                  w_tl * f(ix_down, iy_up) +
                  w_tr * f(ix_up,   iy_up)

    where `(ix_down, ix_up, iy_down, iy_up)` are the integer grid coordinates
    surrounding the continuous position `(x, y)`.

    Steps performed:
      1. Normalize the source-plane grid by subtracting its mean and dividing by
         the minimum axis standard deviation (to balance scaling).
      2. Construct the adaptive-CDF forward/inverse transforms (rank or
         kernel, per ``transform``) which map the grid into the unit square
         [0,1]^2.
      3. Transform the oversampled source-plane grid into [0,1]^2, then scale it
         to index space `[0, source_grid_size)`.
      4. Compute floor/ceil along x and y axes to find the enclosing rectangular cell.
      5. Build the four corner indices: bottom-left (bl), bottom-right (br),
         top-left (tl), and top-right (tr).
      6. Flatten the 2D indices into 1D indices suitable for scatter operations,
         with a flipped row-major convention: row = source_grid_size - i, col = j.
      7. Compute bilinear interpolation weights (`w_bl, w_br, w_tl, w_tr`).
      8. Return arrays of flattened indices and weights of shape `(N, 4)`, where
         `N` is the number of oversampled coordinates.

    Parameters
    ----------
    source_grid_size : int
        The number of pixels along one dimension of the rectangular pixelization.
        The grid is square: (source_grid_size x source_grid_size).
    data_grid : (M, 2) ndarray
        The base source-plane coordinates, used to define normalization and transforms.
    data_grid_over_sampled : (N, 2) ndarray
        Oversampled source-plane coordinates to be interpolated onto the rectangular grid.
    mesh_weight_map
        The weight map used to weight the creation of the rectangular mesh grid, which
        adapts the size of the mesh pixels to where the source is reconstructed.
    bandwidth
        Bandwidth in units of the mesh pixel scale (see ``create_transforms``;
        kernel transform only).
    n_knots
        Size of the fixed knot table used to invert the CDF (kernel transform
        only).
    transform
        The lattice transform: ``"rank"`` (empirical rank CDF, the Bilinear
        meshes) or ``"kernel"`` (kernel-density CDF, the RTU meshes).

    Returns
    -------
    flat_indices : (N, 4) int ndarray
        The flattened indices of the four neighboring pixel corners for each oversampled point.
        Order: [bl, br, tl, tr].
    weights : (N, 4) float ndarray
        The bilinear interpolation weights for each of the four neighboring pixels.
        Order: [w_bl, w_br, w_tl, w_tr].
    """
    # --- Step 1. Normalize grid ---
    mu = data_grid.mean(axis=0)
    scale = data_grid.std(axis=0).min()
    source_grid_scaled = (data_grid - mu) / scale

    # --- Step 2. Build transforms ---
    transform_func, _ = _transforms_from(
        source_grid_scaled,
        mesh_pixels=source_grid_size,
        mesh_weight_map=mesh_weight_map,
        bandwidth=bandwidth,
        n_knots=n_knots,
        transform=transform,
        xp=xp,
    )

    # --- Step 3. Transform oversampled grid into index space ---
    grid_over_sampled_scaled = (data_grid_over_sampled - mu) / scale
    grid_over_sampled_transformed = transform_func(grid_over_sampled_scaled)
    grid_over_index = (source_grid_size - 3) * grid_over_sampled_transformed + 1

    # --- Step 4. Bracketing indices ---
    #
    # `ix_up` is ALWAYS `ix_down + 1`, never `ceil(grid_over_index)`.
    # `transform()` ends in `xp.clip(F_q, 0.0, 1.0)`, so saturated points land
    # on EXACTLY integer `grid_over_index` values. Under `ceil` the bracketing
    # cell collapses there (`ix_up == ix_down`) and the interpolation weight is
    # forced onto a single row; a 1-ULP change in the traced grid then moves
    # such a point off the plateau and jumps its weight a whole mesh row. That
    # is a discontinuity in the discretisation, and it is what made the eager
    # and jitted likelihoods disagree by ~1.6e-3 on an otherwise smooth
    # surface (autolens_workspace_test#279). Bracketing with `ix_down + 1` is
    # continuous at integer coordinates, so the cell assignment no longer
    # depends on round-off. Clamp so the `+ 1` cannot leave the mesh.
    ix_down = xp.clip(xp.floor(grid_over_index[:, 0]), 0, source_grid_size - 2)
    iy_down = xp.clip(xp.floor(grid_over_index[:, 1]), 0, source_grid_size - 2)
    ix_up = ix_down + 1
    iy_up = iy_down + 1

    # --- Step 5. Four corners ---
    idx_tl = xp.stack([ix_up, iy_down], axis=1)
    idx_tr = xp.stack([ix_up, iy_up], axis=1)
    idx_br = xp.stack([ix_down, iy_up], axis=1)
    idx_bl = xp.stack([ix_down, iy_down], axis=1)

    # --- Step 6. Flatten indices ---
    def flatten(idx, n):
        return (n - idx[:, 0]) * n + idx[:, 1]

    flat_tl = flatten(idx_tl, source_grid_size)
    flat_tr = flatten(idx_tr, source_grid_size)
    flat_bl = flatten(idx_bl, source_grid_size)
    flat_br = flatten(idx_br, source_grid_size)

    flat_indices = xp.stack([flat_tl, flat_tr, flat_bl, flat_br], axis=1).astype(
        "int64"
    )

    # --- Step 7. Bilinear interpolation weights ---
    #
    # `t_row` / `t_col` are fractional distances measured FROM the `down` node,
    # so the `up` node carries `t` and the `down` node carries `1 - t`. The row
    # weights were previously the other way round (`ix_up` carried `1 - t_row`,
    # `ix_down` carried `t_row`), mirroring the interpolation in the row
    # direction; the column weights were, and remain, correctly paired. No
    # `+ 1e-12` guard is needed now the bracket is always exactly one cell wide.
    t_row = grid_over_index[:, 0] - ix_down
    t_col = grid_over_index[:, 1] - iy_down

    w_tl = t_row * (1 - t_col)
    w_tr = t_row * t_col
    w_bl = (1 - t_row) * (1 - t_col)
    w_br = (1 - t_row) * t_col
    weights = xp.stack([w_tl, w_tr, w_bl, w_br], axis=1)

    return flat_indices, weights


class InterpolatorRectangular(AbstractInterpolator):
    """Adaptive rectangular interpolator (rank or kernel-density CDF).

    A grid of (y,x) coordinates which represent an adaptive rectangular
    pixelization, ordered such that pixels begin from the top-row and go
    rightwards and then downwards. The mesh pixels adapt to the density (or
    adapt-image weights) of the traced points through the per-axis CDF
    transform selected by ``transform``: the empirical rank CDF of
    ``create_transforms_rank`` (the Bilinear meshes) or the smooth kernel
    CDF of ``create_transforms`` (the RTU meshes).

    This class is used in conjunction with the `inversion/pixelizations`
    package to create rectangular pixelizations and mappers that perform an
    `Inversion`.
    """

    def __init__(
        self,
        mesh,
        mesh_grid,
        data_grid,
        mesh_weight_map,
        adapt_data: Optional[np.ndarray] = None,
        bandwidth: float = KERNEL_CDF_DEFAULT_BANDWIDTH,
        n_knots: int = KERNEL_CDF_DEFAULT_KNOTS,
        transform: str = "kernel",
        reference: Optional["InterpolatorRectangular"] = None,
        xp=np,
    ):
        """
        Parameters
        ----------
        reference
            The interpolator of the dataset whose mesh is used, if this dataset maps onto a mesh shared with others
            (see `RectangularSharedMesh`). The transform is then computed from the reference's `data_grid`, and only
            the coordinates which are mapped are this dataset's own. If `None`, the mesh is built from `data_grid`.
        """
        super().__init__(
            mesh=mesh,
            mesh_grid=mesh_grid,
            data_grid=data_grid,
            adapt_data=adapt_data,
            xp=xp,
        )
        self.mesh_weight_map = mesh_weight_map
        self.bandwidth = bandwidth
        self.n_knots = n_knots
        self.transform = transform
        self.reference = reference

    @cached_property
    def mesh_geometry(self):
        if self.reference is not None:
            return self.reference.mesh_geometry

        from autoarray.inversion.mesh.mesh_geometry.rectangular import (
            MeshGeometryRectangular,
        )

        return MeshGeometryRectangular(
            mesh=self.mesh,
            mesh_grid=self.mesh_grid,
            data_grid=self.data_grid,
            mesh_weight_map=self.mesh_weight_map,
            kernel_bandwidth=self.bandwidth,
            kernel_knots=self.n_knots,
            transform=self.transform,
            xp=self._xp,
        )

    @cached_property
    def source_plane_mesh_grid(self):
        """
        The source-plane (y,x) centre of every mesh pixel, where the interpolant takes each reconstruction value
        (``mesh_geometry.node_centres``). Use these to place, plot, export or interpolate the reconstruction.

        ``mesh_grid`` is the uniform lattice before the adaptive CDF is applied. It is kept for the mesh
        geometry's extent and is the ``regularization_mesh_grid``: kernel regularizations (``MaternKernel``,
        ``GaussianKernel``, ...) and ``MaternSparse`` measure distances on it, i.e. in the mesh's stretched
        coordinates, so a kernel's ``scale`` shrinks in the source plane where the mesh packs its pixels.
        Distances on the true pixel centres gave a lower Bayesian evidence on a test lens, so the lattice is the
        deliberate choice (PyAutoArray#667).
        """
        if self.reference is not None:
            return self.reference.source_plane_mesh_grid

        from autoarray.structures.grids.irregular_2d import Grid2DIrregular

        return Grid2DIrregular(values=self.mesh_geometry.node_centres)

    @cached_property
    def _mappings_sizes_weights(self):
        mesh_data_grid = (
            self.data_grid if self.reference is None else self.reference.data_grid
        )

        # Coordinates outside the range of `mesh_data_grid` are clipped to the edge of the mesh by the transform.
        mappings, weights = (
            adaptive_rectangular_mappings_weights_via_interpolation_from(
                source_grid_size=self.mesh.shape[0],
                data_grid=mesh_data_grid.array,
                data_grid_over_sampled=self.data_grid.over_sampled.array,
                mesh_weight_map=self.mesh_weight_map,
                bandwidth=self.bandwidth,
                n_knots=self.n_knots,
                transform=self.transform,
                xp=self._xp,
            )
        )

        sizes = 4 * self._xp.ones(len(mappings), dtype="int")

        return mappings, sizes, weights

    # NOTE: `_mappings_sizes_weights_split` is deliberately NOT implemented here.
    #
    # It previously returned `self._mappings_sizes_weights` unchanged, on the reasoning that
    # bilinear interpolation already factors in the 4-corner neighbourhood. That was not correct:
    # `reg_split_from` expects the split-cross structure, so the pass-through raised
    # `IndexError: index 4 is out of bounds for axis 0 with size 4` one frame later.
    #
    # Rectangular meshes do not support split regularization. The combination is now rejected at
    # `Pixelization` construction via `AbstractMesh.supports_split_regularization`, which names
    # both the mesh and the regularization instead of failing deep inside the inversion.
