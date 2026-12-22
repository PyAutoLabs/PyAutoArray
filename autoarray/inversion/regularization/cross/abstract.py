import numpy as np


class AbstractCrossRegularization:
    """
    Couples the reconstructions of different linear objects of a joint inversion, e.g. one source at several wavelengths
    reconstructed on one mesh.

    Every other regularization scheme acts on one linear object. A cross regularization is an additional term which
    acts between them, so each keeps its own scheme.

    It holds the values of the coupling only (its coefficient and flux scales), which may be free parameters of a model.
    Which reconstructions are coupled is fixed, and is given by a `JointCoupling` of the `JointSolvePlan`.
    """

    coefficient: float = None

    def flux_scales_from(self, total: int, xp=np) -> np.ndarray:
        """
        The flux scale of each of the `total` coupled reconstructions. Those divided by them are what is compared.
        """
        raise NotImplementedError
