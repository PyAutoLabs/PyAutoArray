from __future__ import annotations
import numpy as np
from typing import Optional, TYPE_CHECKING

from autoarray.inversion.regularization.matern_kernel import MaternKernel

if TYPE_CHECKING:
    from autoarray.inversion.linear_obj.linear_obj import LinearObj

from autoarray.inversion.regularization.matern_kernel import matern_kernel
from autoarray.inversion.regularization.matern_kernel import matern_cov_matrix_from
from autoarray.inversion.regularization.matern_kernel import inv_via_cholesky
from autoarray.inversion.regularization.matern_kernel import (
    quadratic_form_via_cholesky,
)
from autoarray.inversion.regularization.adapt import adapt_regularization_weights_from
from autoarray.inversion.regularization.abstract import validate_coefficient
from autoarray.inversion.regularization.abstract import regularization_mesh_grid_from


class MaternAdaptKernel(MaternKernel):
    # An object which was pickled by an earlier version has no `smooth_counts` of its own, and uses this value.
    smooth_counts = False

    def __init__(
        self,
        scale: float = 1.0,
        nu: float = 0.5,
        inner_coefficient: float = 1.0,
        outer_coefficient: float = 1.0,
        signal_scale: float = 1.0,
        jitter: Optional[float] = None,
        jitter_relative: bool = True,
        smooth_counts: bool = True,
    ):
        """
        Regularization which uses a Matern smoothing kernel to regularize the solution with regularization weights
        that adapt to the brightness of the source being reconstructed.

        For this regularization scheme, every pixel is regularized with every other pixel. This contrasts many other
        schemes, where regularization is based on neighboring (e.g. do the pixels share a Delaunay edge?) or computing
        derivatives around the center of the pixel (where nearby pixels are regularization locally in similar ways).

        This makes the regularization matrix fully dense and therefore may change the run times of the solution.
        It also leads to more overall smoothing which can lead to more stable linear inversions.

        For the weighted regularization scheme, each pixel is given an 'effective regularization weight', which is
        applied when each set of pixel neighbors are regularized with one another. The motivation of this is that
        different regions of a pixelization's mesh require different levels of regularization (e.g., high smoothing where the
        no signal is present and less smoothing where it is, see (Nightingale, Dye and Massey 2018)).

        This scheme is not used by Vernardos et al. (2022): https://arxiv.org/abs/2202.09378, but it follows
        a similar approach.

        A full description of regularization and this matrix can be found in the parent `AbstractRegularization` class.

        **JAX & gradient support**: as for ``MaternKernel`` (vendored
        ``bessel_kve`` gradients; explicit-inverse conditioning caveat). Note
        the defaults ``inner_coefficient == outer_coefficient == 1.0`` make
        the weighting uniform — but *not* numerically identical to ``MaternKernel``; see the
        coefficient-convention note below.

        **Coefficient convention (legacy, ``lambda^4``).** The coefficients are squared twice before they
        reach the regularization matrix -- once by ``adapt_regularization_weights_from`` and once by the
        matrix builder -- so the matrix scales as the *fourth* power of the coefficient, while
        ``Constant`` scales as the second. Both carry the same ``LogUniform(1e-6, 1e6)`` prior, so this
        scheme explores a far wider effective smoothing range.

        The adaptive weights enter the kernel covariance as
        ``C_ij = K(d_ij) * w_i * w_j`` with ``w = 1 / regularization_weights``, so the regularization
        matrix ``H = C^-1`` scales as the fourth power of the coefficient here too (``MaternKernel``,
        by contrast, scales linearly in its ``coefficient``).

        This behaviour is preserved deliberately: changing it would alter the coefficient scale of every
        adaptive fit ever run. **New work should prefer ``MaternAdaptPowerKernel``**, which takes a ``power`` argument
        (default ``1.0``, giving the ``Constant``-matching ``lambda^2`` convention) and is more robust to
        gradient / NaN pathologies. The migration is ``c_new = c_old ** 2``, and
        ``MaternAdaptPowerKernel(power=2.0)`` reproduces this class's coefficient scaling exactly.

        Parameters
        ----------
        coefficient
            The regularization coefficient which controls the degree of smooth of the inversion reconstruction.
        scale
            The typical scale (correlation length) of the Matérn regularization kernel.
        nu
            Controls the smoothness (differentiability) of the Matérn kernel; ``nu=0.5`` corresponds to an
            exponential (Ornstein–Uhlenbeck) kernel, while a Gaussian covariance is obtained in the limit
            as ``nu`` approaches infinity.
        rho
            Controls how strongly the kernel weights adapt to pixel brightness. Larger values make bright pixels
            receive significantly higher weights (and faint pixels lower weights), while smaller values produce a
            more uniform weighting. Typical values are of order unity (e.g. 0.5–2.0).
        jitter
            The small value added to the covariance diagonal for numerical stability.
            ``None`` (default) uses the historical value 1e-8.
            It is used only where the regularization matrix ``H = C^-1`` is formed: an inversion whose regularized
            objects all have a covariance matrix reconstructs the source and computes the evidence without it (see
            ``autoarray.inversion.inversion.kernel_covariance``). A joint inversion of
            many datasets does form it, so its evidence depends on the jitter.
        jitter_relative
            If ``True`` (default) the jitter is applied *relative* to each pixel's own
            variance (``C_ii *= 1 + jitter``). ``False`` adds a fixed absolute ``jitter * I``,
            which was the default of earlier versions. The variance ``C_ii = w_i^2`` of this
            scheme scales as ``coefficient^-4``, so a fixed ``1e-8`` exceeds it at large
            coefficients, where the coefficient then has almost no effect, and is lost in
            rounding at small ones, where the Cholesky can fail. See :func:`apply_jitter`.
        smooth_counts
            Whether the signal of a mesh pixel is averaged with a divisor which changes smoothly (see ``Adapt``). ``True``
            by default.
        """
        super().__init__(
            coefficient=0.0,
            scale=scale,
            nu=nu,
            jitter=jitter,
            jitter_relative=jitter_relative,
        )
        validate_coefficient(coefficient=inner_coefficient, name="inner_coefficient")
        self.inner_coefficient = inner_coefficient
        validate_coefficient(coefficient=outer_coefficient, name="outer_coefficient")
        self.outer_coefficient = outer_coefficient
        self.signal_scale = signal_scale
        self.smooth_counts = smooth_counts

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
        pixel_signals = linear_obj.pixel_signals_from(
            signal_scale=self.signal_scale,
            xp=xp,
            smooth_counts=self.smooth_counts,
        )

        return adapt_regularization_weights_from(
            inner_coefficient=self.inner_coefficient,
            outer_coefficient=self.outer_coefficient,
            pixel_signals=pixel_signals,
        )

    def covariance_matrix_from(self, linear_obj: LinearObj, xp=np) -> np.ndarray:
        """
        Returns the weighted covariance matrix of the source pixels, with no jitter on its diagonal: see
        `AbstractRegularization.covariance_matrix_from`.
        """
        return matern_cov_matrix_from(
            scale=self.scale,
            pixel_points=regularization_mesh_grid_from(linear_obj).array,
            nu=self.nu,
            weights=1.0
            / self.regularization_weights_from(linear_obj=linear_obj, xp=xp),
            jitter=0.0,
            xp=xp,
        )

    def regularization_matrix_from(self, linear_obj: LinearObj, xp=np) -> np.ndarray:
        kernel_weights = 1.0 / self.regularization_weights_from(
            linear_obj=linear_obj, xp=xp
        )

        pixel_points = regularization_mesh_grid_from(linear_obj).array

        covariance_matrix = matern_cov_matrix_from(
            scale=self.scale,
            pixel_points=pixel_points,
            nu=self.nu,
            weights=kernel_weights,
            jitter=self.jitter_value,
            jitter_relative=self.jitter_relative,
            xp=xp,
        )

        return inv_via_cholesky(covariance_matrix, xp=xp)

    def log_det_regularization_matrix_term_from(
        self, linear_obj: LinearObj, xp=np
    ) -> float:
        """
        The analytically exact ``log det H`` from a single Cholesky of the weighted
        kernel covariance: this scheme's ``H = C_w^-1`` (no coefficient scaling — the
        adaptive weights are inside ``C_w``), so ``log det H = -log det C_w``.

        Consumed by the inversion only when ``Settings.log_det_method == "slogdet"``
        (see :meth:`AbstractRegularization.log_det_regularization_matrix_term_from`);
        the default evidence path factorizes the formed ``H`` and is unchanged.
        """
        kernel_weights = 1.0 / self.regularization_weights_from(
            linear_obj=linear_obj, xp=xp
        )

        covariance_matrix = matern_cov_matrix_from(
            scale=self.scale,
            pixel_points=regularization_mesh_grid_from(linear_obj).array,
            nu=self.nu,
            weights=kernel_weights,
            jitter=self.jitter_value,
            jitter_relative=self.jitter_relative,
            xp=xp,
        )

        return -2.0 * xp.sum(xp.log(xp.diag(xp.linalg.cholesky(covariance_matrix))))

    def regularization_term_from(
        self, linear_obj: LinearObj, reconstruction: np.ndarray, xp=np
    ) -> float:
        """
        The regularization term ``s^T H s`` from a single Cholesky solve of the
        weighted kernel covariance. This scheme's ``H = C_w^-1`` carries no
        coefficient scaling (the adaptive weights are inside ``C_w``), so the term is
        ``s^T C_w^-1 s`` — which is why this override is needed rather than the
        inherited :class:`MaternKernel` one, whose ``coefficient`` is fixed at 0.0
        here.

        Consumed by the inversion only when
        ``Settings.regularization_term_method == "cho_solve"`` (see
        :meth:`AbstractRegularization.regularization_term_from`); the default
        ``"matmul"`` path contracts the formed ``H`` and is unchanged.
        """
        kernel_weights = 1.0 / self.regularization_weights_from(
            linear_obj=linear_obj, xp=xp
        )

        covariance_matrix = matern_cov_matrix_from(
            scale=self.scale,
            pixel_points=regularization_mesh_grid_from(linear_obj).array,
            nu=self.nu,
            weights=kernel_weights,
            jitter=self.jitter_value,
            jitter_relative=self.jitter_relative,
            xp=xp,
        )

        return quadratic_form_via_cholesky(covariance_matrix, reconstruction, xp=xp)
