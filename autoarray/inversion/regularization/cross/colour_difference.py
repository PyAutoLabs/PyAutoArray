import numpy as np
from typing import Optional, Sequence

from autoarray import exc
from autoarray.inversion.regularization.abstract import validate_coefficient
from autoarray.inversion.regularization.cross.abstract import (
    AbstractCrossRegularization,
)


class ColourDifference(AbstractCrossRegularization):
    def __init__(
        self,
        coefficient: float = 1.0,
        flux_scale_list: Optional[Sequence[float]] = None,
    ):
        """
        Penalizes differences between the reconstructions of a source in different wavelength bands, after dividing
        each by the flux scale of its band.

        With `s_b` the reconstruction in band `b`, `a_b` its flux scale and `mu` the coefficient, the regularization
        term is

        mu * sum_(b, c) sum_j (s_b,j / a_b - s_c,j / a_c)^2

        where `j` runs over the pixels of the mesh, which all bands share, and `(b, c)` over the coupled pairs of bands
        (by default neighbours in the order of the bands: see `JointCoupling`).

        A source with the same colour everywhere, equal to the ratio of the flux scales, is not penalized. A colour
        gradient is, by an amount set by the coefficient. In the limit of a large coefficient every band has the same
        source, multiplied by its flux scale. For a coefficient of zero the bands are independent.

        If no band's own regularization constrains the overall level of its source (e.g. `Constant`, `AdaptSplit`), the
        evidence tends to minus infinity as the coefficient tends to zero, because the coupling is then the only prior
        on the relative levels of the bands. This is the correct behaviour of a vanishing prior.

        Parameters
        ----------
        coefficient
            The strength `mu` of the coupling.
        flux_scale_list
            The flux scale of every band, in the order of the bands. The solution depends on their ratios and the
            coefficient, so one (that of the reference band) is normally fixed to 1. By default all are 1.
        """
        validate_coefficient(coefficient)

        self.coefficient = coefficient
        self.flux_scale_list = flux_scale_list

    def flux_scales_from(self, total: int, xp=np) -> np.ndarray:
        if self.flux_scale_list is None:
            return xp.ones(total)

        flux_scale_list = list(self.flux_scale_list)

        if len(flux_scale_list) != total:
            raise exc.InversionException(
                f"A `ColourDifference` which couples {total} bands was given {len(flux_scale_list)} flux scales."
            )

        if xp is np:
            flux_scales = np.asarray(flux_scale_list, dtype=float)

            if not np.all(flux_scales > 0.0):
                raise exc.InversionException(
                    f"The flux scales of a `ColourDifference` must be positive: {flux_scale_list}."
                )

            return flux_scales

        return xp.stack([xp.asarray(value, dtype=float) for value in flux_scale_list])
