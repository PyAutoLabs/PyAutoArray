from __future__ import annotations
import numpy as np
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from autoarray.inversion.linear_obj.linear_obj import LinearObj

from autoarray.inversion.regularization.adapt import Adapt

from autoarray.inversion.regularization import regularization_util


class AdaptSplit(Adapt):
    is_split_regularization = True

    def __init__(
        self,
        inner_coefficient: float = 1.0,
        outer_coefficient: float = 1.0,
        signal_scale: float = 1.0,
        jitter: Optional[float] = None,
        smooth_counts: bool = True,
    ):
        """
        Regularization which uses the derivatives at a cross of four points around each pixel centre and values
        adapted to the data being fitted to smooth an inversion's solution.

        An adaptive regularization scheme which splits every source pixel into a cross of four regularization points
        and interpolates to these points in order to smooth an inversion's solution.

        The size of this cross is determined via the size of the source-pixel, for example if the source pixel is a
        Delaunay pixel the area of the pixel is computed and the distance of each point of the cross is given by
        the area times 0.5.

        For the weighted regularization scheme, each pixel is given an 'effective regularization weight', which is
        applied when each set of pixel neighbors are regularized with one another. The motivation of this is that
        different regions of a pixelization's mesh require different levels of regularization (e.g., high smoothing where the
        no signal is present and less smoothing where it is, see (Nightingale, Dye and Massey 2018)).

        Unlike ``Constant`` regularization, neighboring pixels must now be regularized with one another
        in both directions (e.g. if pixel 0 regularizes pixel 1, pixel 1 must also regularize pixel 0). For example:

        B = [-1, 1]  [0->1]
            [-1, -1]  1 now also regularizes 0

        For ``Constant`` regularization this would NOT produce a positive-definite matrix. However, for
        the weighted scheme, it does!

        The regularize weight_list change the B matrix as shown below - we simply multiply each pixel's effective
        regularization weight by each row of B it has a -1 in, so:

        regularization_weights = [1, 2, 3, 4]

        B = [-1, 1, 0 ,0] # [0->1]
            [0, -2, 2 ,0] # [1->2]
            [0, 0, -3 ,3] # [2->3]
            [4, 0, 0 ,-4] # [3->0]

        If our -1's werent down the diagonal this would look like:

        B = [4, 0, 0 ,-4] # [3->0]
            [0, -2, 2 ,0] # [1->2]
            [-1, 1, 0 ,0] # [0->1]
            [0, 0, -3 ,3] # [2->3] This is valid!

        A full description of regularization and this matrix can be found in the parent `AbstractRegularization` class.

        **JAX & gradient support** (2026-07 gradient sweep): as for
        ``ConstantSplit`` — differentiable and FD-certified on the Delaunay
        mesh family (e.g. the KNN meshes), structurally incompatible with the
        rectangular meshes. Note the defaults
        ``inner_coefficient == outer_coefficient == 1.0`` make the weighting
        uniform — but *not* numerically identical to ``ConstantSplit(coefficient=1.0)``;
        see the coefficient-convention note below.

        **Coefficient convention (legacy, ``lambda^4``).** The coefficients are squared twice before they
        reach the regularization matrix -- once by ``adapt_regularization_weights_from`` and once by the
        matrix builder -- so the matrix scales as the *fourth* power of the coefficient, while
        ``Constant`` scales as the second. Both carry the same ``LogUniform(1e-6, 1e6)`` prior, so this
        scheme explores a far wider effective smoothing range and reaches a numerically non
        positive-definite matrix from ``c ~ 1e4`` where ``Constant`` survives to ``c ~ 1e6``.

        The split family does **not** carry the factor-2 scatter asymmetry of ``Adapt``:
        it shares ``pixel_splitted_regularization_matrix_from`` with ``ConstantSplit``, so the
        coefficient exponent is the only difference between the two.

        This behaviour is preserved deliberately: changing it would alter the coefficient scale of every
        adaptive fit ever run. **New work should prefer ``AdaptSplitPower``**, which takes a ``power`` argument
        (default ``1.0``, giving the ``Constant``-matching ``lambda^2`` convention), so
        ``AdaptSplitPower(inner=outer=c)`` equals ``ConstantSplit(c)`` exactly and is more robust to
        gradient / NaN pathologies. The migration is ``c_new = c_old ** 2``, and
        ``AdaptSplitPower(power=2.0)`` reproduces this class's coefficient scaling exactly.

        Parameters
        ----------
        coefficients
            The regularization coefficients which controls the degree of smoothing of the inversion reconstruction in
            high and low signal regions of the reconstruction.
        signal_scale
            A factor which controls how rapidly the smoothness of regularization varies from high signal regions to
            low signal regions.
        jitter
            A value added to every diagonal entry of the regularization matrix. ``None`` (default) adds nothing
            unless a coefficient is exactly zero, where the matrix would be singular without it (see ``jitter_from``). Earlier
            versions always added ``1.0e-8``, which exceeds the smoothness terms at small coefficients and made the
            evidence too high there; pass ``jitter=1.0e-8`` to reproduce them.
        smooth_counts
            Whether the signal of a mesh pixel is averaged with a divisor which changes smoothly (see ``Adapt``). ``True``
            by default.
        """

        super().__init__(
            inner_coefficient=inner_coefficient,
            outer_coefficient=outer_coefficient,
            signal_scale=signal_scale,
            jitter=jitter,
            smooth_counts=smooth_counts,
        )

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
        regularization_weights = self.regularization_weights_from(
            linear_obj=linear_obj, xp=xp
        )

        mappings, sizes, weights = linear_obj.interpolator._mappings_sizes_weights_split

        (
            splitted_mappings,
            splitted_sizes,
            splitted_weights,
        ) = regularization_util.reg_split_from(
            splitted_mappings=mappings,
            splitted_sizes=sizes,
            splitted_weights=weights,
            xp=xp,
        )

        return regularization_util.pixel_splitted_regularization_matrix_from(
            regularization_weights=regularization_weights,
            splitted_mappings=splitted_mappings,
            splitted_sizes=splitted_sizes,
            splitted_weights=splitted_weights,
            xp=xp,
            jitter=self.jitter_from(linear_obj=linear_obj, xp=xp),
        )
