import numpy as np
from typing import Dict, Optional, Union

from autoarray import exc
from autoarray.inversion.inversion.abstract import AbstractInversion
from autoarray.inversion.linear_obj.linear_obj import LinearObj
from autoarray.structures.arrays.uniform_2d import Array2D
from autoarray.structures.visibilities import Visibilities


class InversionJointView(AbstractInversion):
    def __init__(
        self,
        inversion: AbstractInversion,
        reconstruction: np.ndarray,
        flux_scale: Optional[float] = None,
    ):
        """
        One dataset's inversion, seen with the solution of the joint inversion rather than its own.

        It gives the quantities a fit to that dataset needs (its reconstruction, images and model data). It never
        triggers the dataset's own solve.

        The regularization term and the log determinants belong to the joint inversion, not to any one dataset: adding
        them up over datasets would count them several times. They raise an `InversionException` here, as does the
        uncertainty of the reconstruction, which also depends on every dataset.

        Parameters
        ----------
        inversion
            The inversion of the dataset.
        reconstruction
            The joint solution for the parameters of this dataset, in the order of its `linear_obj_list`.
        flux_scale
            The flux scale `f` of this dataset, which multiplies its whole model. The mapped data are in the dataset's
            own units, so they include it; the `reconstruction` does not.
        """
        super().__init__(
            dataset=inversion.dataset,
            linear_obj_list=inversion.linear_obj_list,
            settings=inversion.settings,
            xp=inversion._xp,
        )

        self.inversion = inversion
        self.flux_scale = flux_scale
        self._reconstruction = reconstruction

    @property
    def mask(self):
        return self.inversion.mask

    @property
    def linear_obj_galaxy_dict(self) -> Dict:
        """
        The galaxy of every linear object, which PyAutoGalaxy and PyAutoLens attach to the dataset's inversion.
        """
        return self.inversion.linear_obj_galaxy_dict

    @property
    def operated_mapping_matrix_list(self):
        return self.inversion.operated_mapping_matrix_list

    @property
    def curvature_matrix(self) -> np.ndarray:
        """
        The curvature matrix of this dataset alone.
        """
        return self.inversion.curvature_matrix

    @property
    def data_vector(self) -> np.ndarray:
        """
        The data vector of this dataset alone.
        """
        return self.inversion.data_vector

    @property
    def reconstruction(self) -> np.ndarray:
        return self._reconstruction

    def _scaled_from(self, reconstruction: np.ndarray) -> np.ndarray:
        """
        The mappings are linear, so the flux scale of the model is applied to the reconstruction which is mapped.
        """
        if self.flux_scale is None:
            return reconstruction

        return self.flux_scale * reconstruction

    def mapped_reconstructed_data_dict_from(
        self, reconstruction: np.ndarray
    ) -> Dict[LinearObj, Array2D]:
        return self.inversion.mapped_reconstructed_data_dict_from(
            reconstruction=self._scaled_from(reconstruction)
        )

    def mapped_reconstructed_operated_data_dict_from(
        self, reconstruction: np.ndarray
    ) -> Dict[LinearObj, Union[Array2D, Visibilities]]:
        return self.inversion.mapped_reconstructed_operated_data_dict_from(
            reconstruction=self._scaled_from(reconstruction)
        )

    @staticmethod
    def _joint_only_exception(name: str) -> exc.InversionException:
        return exc.InversionException(
            f"`{name}` is not defined for one dataset of a joint inversion, because it depends on every dataset. Use "
            f"the `JointInversion` (or the `log_evidence` of the joint fit, `FitImagingJoint.log_evidence`) instead."
        )

    @property
    def regularization_term(self) -> float:
        raise self._joint_only_exception("regularization_term")

    @property
    def log_det_curvature_reg_matrix_term(self) -> float:
        raise self._joint_only_exception("log_det_curvature_reg_matrix_term")

    @property
    def log_det_regularization_matrix_term(self) -> float:
        raise self._joint_only_exception("log_det_regularization_matrix_term")

    @property
    def curvature_reg_matrix(self) -> np.ndarray:
        raise self._joint_only_exception("curvature_reg_matrix")

    @property
    def reconstruction_covariance_matrix(self) -> np.ndarray:
        raise self._joint_only_exception("reconstruction_covariance_matrix")
