"""Sibson natural-neighbour interpolation on a Delaunay mesh."""

import inspect

from autoarray.inversion.mesh.interpolator.sibson import (
    OUTSIDE_HULL,
    SIBSON_MAX_CAVITY_TRIANGLES,
    SIBSON_MAX_NEIGHBORS,
    SIBSON_QUERY_CHUNK,
    SPLIT_AREAS,
)
from autoarray.inversion.mesh.mesh.delaunay import Delaunay

# Where the signal of a mesh pixel comes from (see `pixel_signals` of `DelaunayNN`). The first is the default.
PIXEL_SIGNALS = ("rays", "image")


class DelaunayNN(Delaunay):
    """An irregular source mesh with Sibson natural-neighbour interpolation.

    This mesh has the same vertices, Delaunay connectivity, area calculation,
    and split-regularization support as :class:`Delaunay`. Its interpolation
    weights differ: every coordinate uses all natural neighbours in the local
    circumcircle cavity instead of only the three vertices of its containing
    triangle. The resulting interpolant is local and linearly precise, while
    remaining continuous when the Delaunay diagonal flips as a mass model
    moves the source-plane mesh.

    Under JAX, qhull supplies only integer connectivity via ``pure_callback``.
    The callback is stopped under differentiation because that connectivity is
    piecewise constant. Circumcircles, natural-neighbour weights, split points,
    and the inversion remain in JAX and are autodifferentiable with respect to
    the mesh and query coordinates. At an exactly degenerate topology the
    connectivity itself still has no derivative, but the Sibson interpolant
    approaches the same value through an ordinary diagonal flip.

    The fixed cavity and neighbour caps make mapper shapes static for JIT
    compilation. A row that exceeds either cap (or whose cavity is degenerate)
    takes the barycentric weights of its own Delaunay triangle instead of a
    truncated Sibson stencil, identically on NumPy, numba and JAX, so the
    likelihood and its gradient stay finite (PyAutoArray#722). The class
    constants have headroom over the observed production Hilbert meshes.

    Parameters
    ----------
    pixels
        Number of active mesh vertices used by the inversion.
    zeroed_pixels
        Number of final boundary vertices fixed to zero.
    areas_factor
        Scale applied to the area-derived split-cross offsets.
    split_areas
        The area of a mesh pixel which sets how far the split regularizations (e.g. ``AdaptSplit``) put its cross of
        four points from it. ``"triangles"`` (default) is a third of the area of the triangles which touch it, which
        jumps when two triangles swap their shared edge, and the likelihood jumps with it. ``"voronoi"`` is the area
        of its Voronoi cell, which only jumps when a pixel joins or leaves the hull of the mesh. ``"distance"`` is
        found from the distances to all other mesh pixels and never jumps, but it makes the crosses of crowded
        pixels smaller, so it is a different regularization.
    outside_hull
        How a point outside the hull of the mesh is interpolated. ``"vertex"`` (default) gives it the value of the
        nearest mesh vertex, which jumps when a point crosses the hull. ``"edge"`` gives it the value at the nearest
        point of the hull, which does not.
    pixel_signals
        Where the adaptive regularizations (e.g. ``AdaptSplit``) take the signal of a mesh pixel from. ``"rays"``
        (default) averages the adapt image over the data points which map to the pixel in the source plane, so it
        changes with the lens model, and drops to zero when the last data point leaves the pixel. ``"image"`` reads the
        adapt image where the pixel was placed in the image plane, so it is the same for every lens model. It needs an
        image mesh (e.g. ``HilbertSNR``). Use it with ``split_areas="distance", outside_hull="edge"``: in tests with
        ``AdaptSplit`` it made gradient-based sampling better with these two, and worse without them.

    These options are off by default, change the evidence of a fit and are not free parameters of a model. Turn them on
    with ``af.Model(al.mesh.DelaunayNN, split_areas="distance", outside_hull="edge", pixel_signals="image")``.
    """

    max_cavity_triangles = SIBSON_MAX_CAVITY_TRIANGLES
    max_neighbors = SIBSON_MAX_NEIGHBORS
    query_chunk = SIBSON_QUERY_CHUNK

    def __init__(
        self,
        pixels: int,
        zeroed_pixels: int | None = 0,
        areas_factor: float = 0.5,
        *,
        split_areas: str = "triangles",
        outside_hull: str = "vertex",
        pixel_signals: str = "rays",
    ):
        super().__init__(
            pixels=pixels,
            zeroed_pixels=zeroed_pixels,
            areas_factor=areas_factor,
        )

        # The options are keyword-only and set only if they are used, so that PyAutoFit leaves them out of the
        # identifier of a search which does not use them, and fits made before they existed still resume. For an
        # instance which does use one, it is added to the identifier here.
        used = {}
        if split_areas != SPLIT_AREAS[0]:
            used["split_areas"] = split_areas
        if outside_hull != OUTSIDE_HULL[0]:
            used["outside_hull"] = outside_hull
        if pixel_signals != PIXEL_SIGNALS[0]:
            used["pixel_signals"] = pixel_signals
        if used:
            for name, value in used.items():
                setattr(self, name, value)
            self.__identifier_fields__ = tuple(
                inspect.getfullargspec(type(self)).args[1:]
            ) + tuple(used)

        # Raises an error if one of them is not one of its options.
        self._option_from("split_areas", SPLIT_AREAS)
        self._option_from("outside_hull", OUTSIDE_HULL)
        self._option_from("pixel_signals", PIXEL_SIGNALS)

    def _option_from(self, name, options):
        """
        The value of an option. The attribute only exists if it is used, because `af.Model(DelaunayNN, name=value)`
        sets it on the instance after its constructor has run.
        """
        value = getattr(self, name, options[0])
        if value not in options:
            raise ValueError(f"{name} must be one of {options}, got {value!r}")
        return value

    @property
    def split_areas_used(self) -> str:
        return self._option_from("split_areas", SPLIT_AREAS)

    @property
    def outside_hull_used(self) -> str:
        return self._option_from("outside_hull", OUTSIDE_HULL)

    @property
    def pixel_signals_used(self) -> str:
        return self._option_from("pixel_signals", PIXEL_SIGNALS)

    @property
    def interpolator_cls(self):
        from autoarray.inversion.mesh.interpolator.sibson import (
            InterpolatorDelaunayNN,
        )

        return InterpolatorDelaunayNN
