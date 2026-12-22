import numpy as np
from typing import List, Optional, Tuple, Union

from autonerves import cached_property

from autoarray import exc
from autoarray.inversion.inversion.abstract import AbstractInversion
from autoarray.inversion.inversion.joint.group import InversionJointGroup
from autoarray.inversion.inversion.joint.group import param_index_list_from
from autoarray.inversion.inversion.joint.plan import JointSolvePlan
from autoarray.inversion.inversion.joint.view import InversionJointView
from autoarray.inversion.regularization.cross.abstract import (
    AbstractCrossRegularization,
)
from autoarray.settings import Settings
from autoarray.structures.arrays.uniform_2d import Array2D
from autoarray.structures.visibilities import Visibilities


class JointInversion:
    def __init__(
        self,
        inversion_list: List[AbstractInversion],
        plan: JointSolvePlan,
        flux_scale_list: Optional[List[float]] = None,
        settings: Settings = None,
        cross_regularization_list: Optional[List[AbstractCrossRegularization]] = None,
        xp=np,
    ):
        """
        Reconstructs many datasets at once, by combining an inversion of each.

        Every dataset's inversion is built in the usual way, with its own PSF, noise map, over sampling and linear
        algebra formalism, and is used only for its curvature matrix `F_i` and data vector `D_i`. These are combined
        following the `plan`, which says which linear objects of different datasets are the same:

        - Datasets which share linear objects are solved as one system, whose matrices are the sums of theirs. For
          exposures at one wavelength this equals a single inversion of all the data, without ever forming it.
        - Datasets which share nothing (e.g. different wavelengths) are solved separately and their evidence terms are
          added.
        - Datasets which share nothing, but whose linear objects are coupled by a cross regularization (e.g. a
          `ColourDifference` between wavelengths), are solved as one system with the coupling added to `H`.

        The evidence of the joint fit uses the regularization term and log determinants of this object once, with the
        chi-squared and noise normalization summed over datasets:

        ln(evidence) = -0.5 * [sum_i chi_i^2 + s^T H s + ln(det(F + H)) - ln(det(H)) + sum_i noise_normalization_i]

        Parameters
        ----------
        inversion_list
            The inversion of every dataset.
        plan
            Which linear objects are shared and how the datasets are solved.
        flux_scale_list
            A factor `f_i` for every dataset which multiplies its whole model, for datasets whose flux calibrations
            differ. The solution and chi-squared are those of the dataset's data and noise map divided by `f_i`. The
            noise normalization is not: it stays that of the original noise map. By default every factor is one.
        settings
            The settings the combined system is solved with. By default those of the first inversion.
        cross_regularization_list
            The cross regularization of every coupling of the `plan`, in the order of its `coupling_list`.
        xp
            The array module to use (`numpy` by default; pass `jax.numpy` for JAX support). It must be
            `jax.numpy` if any inversion uses JAX.
        """
        plan.validate(inversion_list=inversion_list)

        if flux_scale_list is not None and len(flux_scale_list) != len(inversion_list):
            raise exc.InversionException(
                f"A joint inversion of {len(inversion_list)} inversions was given {len(flux_scale_list)} flux scales."
            )

        cross_regularization_list = list(cross_regularization_list or [])

        if len(cross_regularization_list) != len(plan.coupling_list):
            raise exc.InversionException(
                f"A joint inversion whose plan has {len(plan.coupling_list)} couplings was given "
                f"{len(cross_regularization_list)} cross regularizations."
            )

        if xp is np and any(inversion.use_jax for inversion in inversion_list):
            raise exc.InversionException(
                "A joint inversion was given inversions which use JAX, but `xp` is NumPy. Pass `xp=jax.numpy`."
            )

        self.inversion_list = inversion_list
        self.plan = plan
        self.flux_scale_list = flux_scale_list
        self.cross_regularization_list = cross_regularization_list
        self.settings = settings or inversion_list[0].settings
        self._xp = xp

    @cached_property
    def group_inversion_list(self) -> List[InversionJointGroup]:
        """
        The linear system of every group of the plan, in the order of `plan.group_list`.
        """
        group_inversion_list = [None] * len(self.plan.group_list)

        # Groups with the same route are passed to it together, so a route may solve them as a batch.
        for route in dict.fromkeys(self.plan.route_list):
            index_list = [
                index
                for index, other in enumerate(self.plan.route_list)
                if other is route
            ]

            for index, group in zip(
                index_list,
                route.group_inversion_list_from(
                    group_spec_list=[
                        self.plan.group_list[index] for index in index_list
                    ],
                    inversion_list=self.inversion_list,
                    flux_scale_list=self.flux_scale_list,
                    settings=self.settings,
                    cross_regularization_list=self.cross_regularization_list,
                    xp=self._xp,
                ),
            ):
                group_inversion_list[index] = group

        return group_inversion_list

    @cached_property
    def param_index_list(self) -> List[Tuple[int, ...]]:
        """
        For every dataset, the index in the joint `reconstruction` of each of its linear parameters.
        """
        param_index_list = [None] * len(self.inversion_list)

        offset = 0

        for group in self.plan.group_list:
            for inversion_index, param_index in zip(
                group.inversion_index_list,
                param_index_list_from(
                    group_spec=group, inversion_list=self.inversion_list
                ),
            ):
                param_index_list[inversion_index] = tuple(
                    offset + index for index in param_index
                )

            offset += sum(
                int(group.linear_obj_from(key_index, self.inversion_list).params)
                for key_index in range(len(group.key_list))
            )

        return param_index_list

    @cached_property
    def reconstruction(self) -> np.ndarray:
        """
        The joint solution, which is the solution of every group one after the other.
        """
        return self._xp.concatenate(
            [group.reconstruction for group in self.group_inversion_list]
        )

    @cached_property
    def reconstruction_list(self) -> List[np.ndarray]:
        """
        For every dataset, the joint solution for its linear parameters, in the order of its inversion.
        """
        return [
            self.reconstruction[np.asarray(param_index)]
            for param_index in self.param_index_list
        ]

    @cached_property
    def inversion_view_list(self) -> List[InversionJointView]:
        """
        For every dataset, its inversion with the joint solution in place of its own.
        """
        return [
            InversionJointView(
                inversion=inversion,
                reconstruction=reconstruction,
                flux_scale=(
                    None
                    if self.flux_scale_list is None
                    else self.flux_scale_list[index]
                ),
            )
            for index, (inversion, reconstruction) in enumerate(
                zip(self.inversion_list, self.reconstruction_list)
            )
        ]

    @property
    def mapped_reconstructed_operated_data_list(
        self,
    ) -> List[Union[Array2D, Visibilities]]:
        """
        For every dataset, the model data of the joint solution (including e.g. the PSF convolution), in the dataset's
        own units.
        """
        return [
            view.mapped_reconstructed_operated_data for view in self.inversion_view_list
        ]

    @property
    def regularization_term(self) -> float:
        """
        The regularization term `s^T H s`, summed over the groups.
        """
        return sum(group.regularization_term for group in self.group_inversion_list)

    @property
    def log_det_curvature_reg_matrix_term(self) -> float:
        """
        The log determinant of `F + H`, summed over the groups.
        """
        return sum(
            group.log_det_curvature_reg_matrix_term
            for group in self.group_inversion_list
        )

    @property
    def log_det_regularization_matrix_term(self) -> float:
        """
        The log determinant of `H`, summed over the groups.
        """
        return sum(
            group.log_det_regularization_matrix_term
            for group in self.group_inversion_list
        )
