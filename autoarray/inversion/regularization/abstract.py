from __future__ import annotations
import numpy as np
from typing import Optional, TYPE_CHECKING

from autoarray import validate

if TYPE_CHECKING:
    from autoarray.inversion.linear_obj.linear_obj import LinearObj


def validate_coefficient(coefficient, name: str = "coefficient"):
    """
    Raise if a regularization coefficient is a concrete scalar which is negative or
    non-finite.

    Every regularization scheme calls this from its constructor, so the message for
    this class of mistake is written once here rather than per scheme.

    Zero is permitted: it is a degenerate but meaningful request for no regularization.
    Negative is not, and is **not** inert despite appearances — see the note below.

    Coefficients are free model parameters, so under a JAX-traced fit this receives a
    tracer rather than a number. `autoarray.validate` gates on concreteness before
    comparing, so the guard costs nothing inside a trace.

    Parameters
    ----------
    coefficient
        The regularization coefficient to validate.
    name
        The parameter's name, used in the error message (schemes with more than one
        coefficient pass their own, e.g. ``inner_coefficient``).
    """
    validate.validate_non_negative_finite(
        value=coefficient,
        name=name,
        extra=(
            "A regularization coefficient sets the strength of the smoothing applied "
            "to the reconstruction, which cannot be negative. A negative value is not "
            "inert: `regularization_matrix_from` squares it, which hides the sign, but "
            "`regularization_weights_from` returns it unsquared and so leaks negative "
            "regularization weights into every consumer of that method"
        ),
    )


def regularization_mesh_grid_from(linear_obj):
    """
    The (y,x) positions a kernel regularization measures pixel-to-pixel distances on.

    Mappers expose `regularization_mesh_grid` (the regular lattice for the adaptive rectangular meshes, see
    `InterpolatorRectangular.source_plane_mesh_grid`). Other linear objects, including duck-typed ones in
    downstream libraries, only define `source_plane_mesh_grid`, which is used for them.
    """
    grid = getattr(linear_obj, "regularization_mesh_grid", None)

    if grid is None:
        return linear_obj.source_plane_mesh_grid

    return grid


class AbstractRegularization:
    is_split_regularization = False
    """
    Whether this scheme is a "split" regularization variant, which regularizes using a split-cross
    calculation of the mesh's mappings rather than the mappings themselves.

    Split schemes require the mesh's interpolator to provide `_mappings_sizes_weights_split`, which
    only the adaptive meshes (e.g. ``Delaunay``, ``DelaunayNN``,
    ``KNNBarycentric``) do. ``Pixelization`` uses this
    flag together with ``AbstractMesh.supports_split_regularization`` to reject unsupported
    combinations at construction.
    """

    has_constant_null_mode = False
    """
    Whether this scheme's regularization matrix ``H`` has the constant vector as an exact null mode by
    construction, i.e. it is the precision matrix of an *intrinsic* Gaussian prior that penalizes only differences
    between pixels and leaves the overall level of the reconstruction unconstrained.

    This holds for the smoothness schemes whose every row of ``B`` sums to zero (``Constant``, ``ConstantSplit``,
    ``Adapt``, ``AdaptPower``, ``AdaptSplit``, ``AdaptSplitPower``); their ``H`` is singular unless a diagonal
    ``jitter`` is added. It does not hold for schemes with a zeroth-order term or a kernel covariance, whose ``H`` is
    positive-definite in its own right.

    When ``True`` the Bayesian evidence normalises the prior with the **pseudo-determinant** of ``H`` (the product of
    its non-zero eigenvalues) rather than its determinant, which would be set by the arbitrary jitter and carry its
    rounding noise (PyAutoArray#682): see ``AbstractInversion.log_det_regularization_matrix_term``. A unit test pins
    this flag to the measured spectrum of every scheme, so it must only be set where the null mode is exact.
    """

    def __init__(self):
        """
        Abstract base class for a regularization-scheme, which is applied to a pixelization to enforce a \
        smooth-source solution and prevent over-fitting. This is achieved by computing a \
        'regularization term' - which is the sum of differences in reconstructed flux between every set of neighboring \
        pixels. This regularization term is added to the solution's chi-squared as a penalty term. This effects \
        a pixelization in the following ways:

        1) The regularization matrix (see below) is added to the curvature matrix used by the inversion to \
           linearly invert and fit the data. Thus, it changes the pixelization in a linear manner, ensuring that \
           the minimum chi-squared solution is achieved accounting for the penalty term.

        2) The log likelihood of the pixelization's fit to the dataset changes from L = -0.5 *(chi^2 + noise_normalization) \
           to L = -0.5 (chi^2 + coefficients * regularization_term + noise_normalization). The regularization \
           coefficient is a parameter which determines how strongly we smooth the pixelization's reconstruction.

        The value of the coefficients(s) is set using the Bayesian framework of (Suyu 2006) and this \
        is described further in the (*inversion.inversion* class).

        The regularization matrix, H, is calculated by defining a set of B matrices which describe how the \
        pixels neighbor one another. For example, lets take a 3x3 square grid:
        ______
        I0I1I2I
        I3I4I5I
        I6I7I8I
        ^^^^^^^

        We want to regularize this grid such that each pixel is regularized with the pixel to its right and below it \
        (provided there are pixels in that direction). This means that:

        - pixel 0 is regularized with pixel 1 (to the right) and pixel 3 (below).
        - pixel 1 is regularized with pixel 2 (to the right) and pixel 4 (below),
        - Pixel 2 is only regularized with pixel 5, as there is no pixel to its right.
        - and so on.

        We make two 9 x 9 B matrices, which describe regularization in each direction (i.e. rightwards and downwards). \
        We simply put a -1 and 1 in each row of a pixel index where it has a neighbor, where the value 1 goes in the \
        column of its neighbor's index. Thus, the B matrix describing neighboring pixels to their right looks like:

        B_x = [-1,  1,  0,  0,  0,  0,  0,  0,  0] # [0->1]
              [ 0, -1,  1,  0,  0,  0,  0,  0,  0] # [1->2]
              [ 0,  0, -1,  0,  0,  0,  0,  0,  0] # [] NOTE - no pixel neighbor.
              [ 0,  0,  0, -1,  1,  0,  0,  0,  0] # [3->4]
              [ 0,  0,  0,  0, -1,  1,  0,  0,  0] # [4->5]
              [ 0,  0,  0,  0,  0, -1,  0,  0,  0] # [] NOTE - no pixel neighbor.
              [ 0,  0,  0,  0,  0,  0, -1,  1,  0] # [6->7]
              [ 0,  0,  0,  0,  0,  0,  0, -1,  1] # [7->8]
              [ 0,  0,  0,  0,  0,  0,  0,  0, -1] # [] NOTE - no pixel neighbor.

        We now make another B matrix for the regularization downwards:

        B_y = [-1,  0,  0,  1,  0,  0,  0,  0,  0] # [0->3]
              [ 0, -1,  0,  0,  1,  0,  0,  0,  0] # [1->4]
              [ 0,  0, -1,  0,  0,  1,  0,  0,  0] # [2->5]
              [ 0,  0,  0, -1,  0,  0,  1,  0,  0] # [3->6]
              [ 0,  0,  0,  0, -1,  0,  0,  1,  0] # [4->7]
              [ 0,  0,  0,  0,  0, -1,  0,  0,  1] # [5->8]
              [ 0,  0,  0,  0,  0,  0, -1,  0,  0] # [] NOTE - no pixel neighbor.
              [ 0,  0,  0,  0,  0,  0,  0, -1,  0] # [] NOTE - no pixel neighbor.
              [ 0,  0,  0,  0,  0,  0,  0,  0, -1] # [] NOTE - no pixel neighbor.

        After making the B matrices that represent our pixel neighbors, we can compute the regularization matrix, H, \
        of each direction as H = B * B.T (matrix multiplication).

        E.g.

        H_x = B_x.T, * B_x
        H_y = B_y.T * B_y
        H = H_x + H_y

        Whilst the example above used a square-grid with regularization to the right and downwards, this matrix \
        formalism can be extended to describe regularization in more directions (e.g. upwards, to the left).

        It can also describe irregular meshes, e.g. a Delaunay mesh, where a B matrix is \
        computed for every shared Delaunay vertex of each Delaunay pixel. The number of B matrices is now equal to the \
        number of Delaunay vertices in the pixel with the most Delaunay vertices. However, we describe below a scheme to \
        compute this solution more efficiently.

        ### COMBINING B MATRICES ###

        The B matrices above each had the -1's going down the diagonam. This is not necessary, and it is valid to put \
        each pixel pairing anywhere. So, if we had a 4x4 B matrix, where:

        - pixel 0 regularizes with pixel 1
        - pixel 2 regularizes with pixel 3
        - pixel 3 regularizes with pixel 0

        We can still set this up as one matrix (even though the pixel 0 comes up twice):

        B = [-1, 1,  0 , 0] # [0->1]
            [ 0, 0,  0 , 0] # We can skip rows by making them all zeros.
            [ 0, 0, -1 , 1] # [2->3]
            [ 1, 0,  0 ,-1] # [3->0] This is valid!

        So, for a Delaunay pixelzation, we don't have to make the same number of B matrices as Delaunay vertices,  \
        we can combine them into fewer B matrices as above.

        # SKIPPING THE B MATRIX CALCULATION #

        Infact, going through the rigmarole of computing and multiplying B matrices like this is uncessary. It is \
        more computationally efficiently to directly compute H. This is possible, provided you know know all of the \
        neighboring pixel pairs (which, by definition, you need to know to set up the B matrices anyway). Thus, the \
       'regularization_matrix_via_neighbors_from' functions in this module directly compute H from the pixel \
        neighbors.

        # POSITIVE DEFINITE MATRIX #

        The regularization matrix must be positive-definite, as the Bayesian framework of Suyu 2006 requires that we \
        use its determinant in the calculation.

        Parameters
        ----------
        shape
            The dimensions of the rectangular grid of pixels (x_pixels, y_pixel)
        coefficients : (float,)
            The regularization_matrix coefficients used to smooth the pix reconstructed_inversion_image.

        """

    def __eq__(self, other):
        return self.__dict__ == other.__dict__ and self.__class__ is other.__class__

    def __hash__(self):
        return id(self)

    @property
    def has_exact_row_sums(self) -> bool:
        """
        Whether `regularization_row_sums_from` returns the row sums of this scheme's regularization matrix, which lets
        an inversion separate the constant mode of the reconstruction from it.
        """
        return self.has_constant_null_mode

    def regularization_row_sums_from(
        self, linear_obj: LinearObj, xp=np
    ) -> Optional[np.ndarray]:
        """
        Returns the exact sum of every row of this scheme's regularization matrix `H`, or `None` if the scheme has no
        analytic expression for them.

        The terms of `H` which penalize differences between pixels sum to zero along every row, so the sums contain only
        what acts on a pixel's own value: the diagonal jitter and any zeroth-order term. Summing the entries of
        a computed `H` instead would give the rounding error of its largest entries, which is what an inversion must
        avoid at large coefficients (see `autoarray.inversion.inversion.constant_mode`).

        A scheme whose `has_constant_null_mode` is `True` has only the jitter, which is `1e-8` unless the scheme overrides
        this method. Schemes which add a zeroth-order term override it and `has_exact_row_sums`, and for the kernel schemes,
        whose `H` is the inverse of a covariance matrix, it is `None`.

        Parameters
        ----------
        linear_obj
            The linear object (e.g. a ``Mapper``) which uses this matrix to perform regularization.
        xp
            The array module to use (`numpy` by default; pass `jax.numpy` for JAX support).
        """
        if not self.has_exact_row_sums:
            return None

        return 1e-8 * xp.ones(int(linear_obj.params))

    @staticmethod
    def _jitter_if(is_singular, xp=np) -> float:
        """
        The `1.0e-8` jitter if the regularization matrix would otherwise be singular, else zero.
        """
        if xp is np:
            return 1.0e-8 if is_singular else 0.0

        return xp.where(is_singular, 1.0e-8, 0.0)

    def _jitter_without_neighbors_from(
        self, jitter: float, linear_obj: LinearObj, xp=np
    ):
        """
        Returns `jitter`, or if any pixel has no neighbors an array with `jitter` for every other pixel and a small positive
        value for these, whose row of a matrix built from the neighbors would be zero.

        A Delaunay triangulation leaves out a vertex which coincides with another, for example. Normally no data maps to it.
        Its value is then the only entry of its row in `H` and in `F + H` alike and cancels in the evidence, whatever its
        size. Data can map to it if it is on the edge of the mesh, from points outside of the mesh, and always can with a
        mesh which does not interpolate with the triangulation (e.g. `KNNBarycentric`). The data then constrain its value.

        It is `1.0e-8`, or half the smallest squared regularization weight if that is smaller. The second is below the
        diagonal entry of every pixel with a neighbor, as it must be because an inversion takes the level of the source from
        the pixel with the largest entry (see `autoarray.inversion.inversion.constant_mode`). The first keeps it small at
        large coefficients, where it would otherwise hide the constraint of the data on that level.

        The split schemes link every pixel to others without using the neighbors, so for them `jitter` is returned.
        """
        if self.is_split_regularization:
            return jitter

        # The neighbors are a NumPy array on both backends, so this is static under `jax.jit`.
        without_neighbors = np.all(np.asarray(linear_obj.neighbors) < 0, axis=1)

        if not without_neighbors.any():
            return jitter

        weights = self.regularization_weights_from(linear_obj=linear_obj, xp=xp)
        value = xp.minimum(1.0e-8, 0.5 * xp.min(weights**2.0))

        return xp.where(without_neighbors, xp.maximum(jitter, value), jitter)

    has_covariance_matrix = False
    """
    Whether `covariance_matrix_from` returns the inverse of this scheme's regularization matrix.
    """

    def covariance_matrix_from(
        self, linear_obj: LinearObj, xp=np
    ) -> Optional[np.ndarray]:
        """
        Returns the covariance matrix `C = H^-1` of a scheme which is defined by one, with no jitter on its diagonal, or
        `None` for every other scheme.

        An inversion solves for the source and computes the evidence from it directly, without forming `H` (see
        `autoarray.inversion.inversion.kernel_covariance`).

        Parameters
        ----------
        linear_obj
            The linear object (e.g. a ``Mapper``) which uses this matrix to perform regularization.
        xp
            The array module to use (`numpy` by default; pass `jax.numpy` for JAX support).
        """
        return None

    def regularization_weights_from(self, linear_obj: LinearObj, xp=np) -> np.ndarray:
        """
        Returns the regularization weights of this regularization scheme.

        The regularization weights define the level of regularization applied to each parameter in the linear object
        (e.g. the ``pixels`` in a ``Mapper``).

        For standard regularization (e.g. ``Constant``) are weights are equal, however for adaptive schemes
        (e.g. ``Adapt``) they vary to adapt to the data being reconstructed.

        Parameters
        ----------
        linear_obj
            The linear object (e.g. a ``Mapper``) which uses these weights when performing regularization.

        Returns
        -------
        The regularization weights.
        """
        raise NotImplementedError

    def regularization_matrix_from(self, linear_obj: LinearObj, xp=np) -> np.ndarray:
        """
        Returns the regularization matrix with shape [pixels, pixels].

        Parameters
        ----------
        linear_obj
            The linear object (e.g. a ``Mapper``) which uses this matrix to perform regularization.

        Returns
        -------
        The regularization matrix.
        """
        raise NotImplementedError

    def log_det_regularization_matrix_term_from(
        self, linear_obj: LinearObj, xp=np
    ) -> Optional[float]:
        """
        Returns ``log det H`` of this scheme's regularization matrix computed from a
        factorization the scheme itself knows about, or ``None`` when no such shortcut
        exists (the default).

        The kernel regularization schemes build ``H = coefficient * C^-1`` from a dense
        covariance ``C`` and can therefore return the analytically exact
        ``pixels * log(coefficient) - log det C`` from a single Cholesky of ``C`` —
        avoiding the explicit inverse, whose round-off (amplified by ``cond(C)``, which
        reaches ~1e9 on clustered traced mesh vertices) otherwise leaks into the
        evidence. ``C``'s conditioning does not depend on the regularization
        coefficient, so this path is also finite where factorizing the formed ``H``
        fails at extreme coefficients.

        The inversion consumes this ONLY when ``Settings.log_det_method == "slogdet"``
        (the opt-in gradient-safe log-det, PyAutoArray#391) — the default
        ``"cholesky"`` evidence path never calls it, so default likelihood values are
        unchanged. See ``AbstractInversion.log_det_regularization_matrix_term``.

        Parameters
        ----------
        linear_obj
            The linear object (e.g. a ``Mapper``) whose regularization matrix the
            log-determinant is of.

        Returns
        -------
        The log determinant of the regularization matrix, or ``None`` when this scheme
        has no factorization-aware shortcut.
        """
        return None

    def regularization_term_from(
        self, linear_obj: LinearObj, reconstruction: np.ndarray, xp=np
    ) -> Optional[float]:
        """
        Returns this scheme's contribution to the regularization term ``s^T H s``
        computed from a factorization the scheme itself knows about, or ``None`` when
        no such shortcut exists (the default).

        This is the ``s^T H s`` counterpart of
        :meth:`log_det_regularization_matrix_term_from`, and exists for the same
        reason. The kernel regularization schemes build ``H = coefficient * C^-1``
        from a dense covariance ``C``, so their term is
        ``coefficient * s^T C^-1 s`` — obtainable from a single Cholesky *solve*
        against ``s`` rather than by forming ``C^-1`` and contracting it. Forming the
        explicit inverse carries round-off amplified by ``cond(C)`` (~1e9 on the
        clustered traced vertices of the kNN mesh families), which then enters the
        evidence through this term.

        Note this cannot remove the explicit inverse from the inversion altogether:
        ``curvature_reg_matrix`` is a dense ``F + H`` feeding the dense solve for the
        reconstruction, so ``H`` is still formed there. This shortcut removes the
        formed inverse from the *evidence* terms only.

        The inversion consumes this ONLY when
        ``Settings.regularization_term_method == "cho_solve"`` — the default
        ``"matmul"`` path never calls it, so default likelihood values are unchanged.
        See ``AbstractInversion.regularization_term``.

        Parameters
        ----------
        linear_obj
            The linear object (e.g. a ``Mapper``) whose regularization matrix the
            term is of.
        reconstruction
            The reconstructed values ``s`` of this linear object's parameters (the
            slice of the inversion's reconstruction belonging to ``linear_obj``).

        Returns
        -------
        The scalar ``s^T H s`` for this linear object, or ``None`` when this scheme
        has no factorization-aware shortcut.
        """
        return None
