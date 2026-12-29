from __future__ import annotations
import numpy as np
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from autoarray.inversion.linear_obj.linear_obj import LinearObj

from autoarray.inversion.regularization.abstract import AbstractRegularization
from autoarray.inversion.regularization.abstract import validate_coefficient


def constant_zeroth_regularization_matrix_from(
    coefficient: float,
    coefficient_zeroth: float,
    neighbors: np.ndarray,
    neighbors_sizes,
    xp=np,
    jitter: float = 1.0e-8,
) -> np.ndarray:
    """
    From the pixel-neighbors array, setup the regularization matrix using the instance regularization scheme.

    A complete description of regularizatin and the ``regularization_matrix`` can be found in the ``Regularization``
    class in the module ``autoarray.inversion.regularization``.

    Parameters
    ----------
    coefficients
        The regularization coefficients which controls the degree of smoothing of the inversion reconstruction.
    neighbors
        An array of length (total_pixels) which provides the index of all neighbors of every pixel in
        the Delaunay grid (entries of -1 correspond to no neighbor).
    neighbors_sizes
        An array of length (total_pixels) which gives the number of neighbors of every pixel in the
        Delaunay grid.
    jitter
        The value added to every diagonal entry of the matrix.

    Returns
    -------
    np.ndarray
        The regularization matrix computed using Regularization where the effective regularization
        coefficient of every source pixel is the same.
    """
    S, P = neighbors.shape
    # as the regularization matrix is S by S, S would be out of bound (any out of bound index would do)
    OUT_OF_BOUND_IDX = S
    regularization_coefficient = coefficient * coefficient

    # flatten it for feeding into the matrix as j indices
    neighbors = neighbors.flatten()
    # now create the corresponding i indices
    I_IDX = xp.repeat(xp.arange(S), P)
    # Entries of `-1` in `neighbors` (indicating no neighbor) are replaced with an out-of-bounds index.
    # This ensures that JAX can efficiently drop these entries during matrix updates.
    neighbors = xp.where(neighbors == -1, OUT_OF_BOUND_IDX, neighbors)
    diag_vals = jitter + regularization_coefficient * neighbors_sizes

    if xp.__name__.startswith("jax"):
        const = (
            xp.diag(diag_vals).at[I_IDX, neighbors]
            # unique indices should be guranteed by neighbors-spec
            .add(-regularization_coefficient, mode="drop", unique_indices=True)
        )
    else:
        const = xp.diag(diag_vals)
        valid_mask = (neighbors >= 0) & (neighbors < const.shape[1])
        I_valid = I_IDX[valid_mask]
        neigh_valid = neighbors[valid_mask]
        xp.add.at(const, (I_valid, neigh_valid), -regularization_coefficient)

    reg_coeff = coefficient_zeroth**2.0
    # Identity matrix scaled by reg_coeff does exactly ∑_i reg_coeff * e_i e_i^T
    zeroth = xp.eye(S) * reg_coeff

    return const + zeroth


class ConstantZeroth(AbstractRegularization):
    def __init__(
        self,
        coefficient_neighbor=1.0,
        coefficient_zeroth=1.0,
        jitter: Optional[float] = None,
    ):
        """
        Regularization which smooths each pixel with its neighbors, like ``Constant``, and also has a zeroth-order term
        which pulls every value towards zero.

        The zeroth-order term fixes the level of the solution, so the regularization matrix is positive definite. It can
        therefore also regularize linear objects whose level the data do not determine, for example a ``Basis`` of
        Gaussians, whose neighbors are the previous and the next Gaussian.

        Parameters
        ----------
        coefficient_neighbor
            The coefficient of the smoothing of each pixel with its neighbors.
        coefficient_zeroth
            The coefficient of the zeroth-order term, whose square is added to the diagonal of the regularization matrix.
        jitter
            A value added to every diagonal entry of the regularization matrix. ``None`` (default) adds nothing unless
            ``coefficient_zeroth`` is exactly zero, where the matrix would be singular without it (see ``jitter_from``).
            Earlier versions always added ``1.0e-8``, which acts as a zeroth-order term with a coefficient of
            ``1.0e-4`` and made the evidence wrong below about ``1.0e-3``; pass ``jitter=1.0e-8`` to reproduce them.
            For a ``Basis``, whose components overlap, rounding error then dominates in two corners of the default prior:
            if both coefficients are below about ``1.0e-5`` (for data of order one), or if the neighbor coefficient is
            more than about ``1.0e9`` times ``coefficient_zeroth``. Most such fits fail, so a search resamples them. The
            others can have inaccurate intensities and evidences, far below the best evidence.
        """
        super().__init__()

        validate_coefficient(
            coefficient=coefficient_neighbor, name="coefficient_neighbor"
        )
        self.coefficient_neighbor = coefficient_neighbor
        validate_coefficient(coefficient=coefficient_zeroth, name="coefficient_zeroth")
        self.coefficient_zeroth = coefficient_zeroth
        self.jitter = jitter

    def jitter_from(self, linear_obj: LinearObj, xp=np) -> float:
        """
        Returns the value added to every diagonal entry of the regularization matrix: `jitter`, or if it is `None` zero,
        unless the zeroth-order term is zero and only the `1.0e-8` makes the matrix positive definite.

        A pixel with no neighbors needs no value of its own (see `_jitter_without_neighbors_from`), because it also has
        the zeroth-order term.

        An object which was pickled by an earlier version has no `jitter`, and keeps the `1.0e-8` it was fitted with.
        """
        jitter = getattr(self, "jitter", 1.0e-8)

        if jitter is not None:
            return jitter

        return self._jitter_if(self.coefficient_zeroth**2.0 == 0.0, xp=xp)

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
        return self.coefficient_neighbor * xp.ones(linear_obj.params)

    @property
    def has_exact_row_sums(self) -> bool:
        return True

    def regularization_row_sums_from(self, linear_obj: LinearObj, xp=np) -> np.ndarray:
        """
        Returns the exact sum of every row of the regularization matrix: the jitter plus the zeroth-order term, because
        the smoothness term sums to zero (see `AbstractRegularization.regularization_row_sums_from`).
        """
        return (
            self.jitter_from(linear_obj=linear_obj, xp=xp)
            + self.coefficient_zeroth**2.0
        ) * xp.ones(int(linear_obj.params))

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
        return constant_zeroth_regularization_matrix_from(
            coefficient=self.coefficient_neighbor,
            coefficient_zeroth=self.coefficient_zeroth,
            neighbors=linear_obj.neighbors,
            neighbors_sizes=linear_obj.neighbors.sizes,
            xp=xp,
            jitter=self.jitter_from(linear_obj=linear_obj, xp=xp),
        )
