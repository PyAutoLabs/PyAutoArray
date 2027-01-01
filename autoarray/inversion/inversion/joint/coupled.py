import numpy as np
from typing import Callable, List, NamedTuple, Optional, Tuple

from autonerves import cached_property

from autoarray.inversion.inversion import constant_mode
from autoarray.inversion.inversion.joint.chain import (
    ROUNDING_MAX,
    ChainSystem,
    log_det_regularization_from,
)
from autoarray.inversion.inversion.joint.group import InversionJointGroup
from autoarray.inversion.inversion.joint.group import group_inversion_summed_from
from autoarray.inversion.linear_obj.linear_obj import LinearObj
from autoarray.inversion.mappers.abstract import Mapper
from autoarray.settings import Settings
from autoarray.util import nnls_dual


CHAIN_PARAMS_MIN = 300
"""
The number of parameters below which a coupled system is solved as one dense matrix, which then takes a few milliseconds.
"""


class Coupling(NamedTuple):
    """
    One cross regularization of a group.

    Attributes
    ----------
    index_list
        The position in the group's `linear_obj_list` of every coupled mapper.
    edge_list
        The pairs of positions in `index_list` which are compared.
    coefficient
        The coefficient `mu`.
    flux_scales
        The flux scale `a_b` of every coupled mapper.
    """

    index_list: Tuple[int, ...]
    edge_list: Tuple[Tuple[int, int], ...]
    coefficient: float
    flux_scales: np.ndarray

    @property
    def total(self) -> int:
        return len(self.index_list)

    @property
    def cumulative(self) -> np.ndarray:
        """
        The integer matrix `U` of `s_b / a_b = sum_e U_be z_e`: the first variable is common to every band and the
        others are the differences between each band and the one before it.
        """
        return np.tril(np.ones((self.total, self.total)))

    @property
    def is_chain(self) -> bool:
        """
        Whether every band is compared with the next one and no other, the default.
        """
        edges = sorted(tuple(sorted(edge)) for edge in self.edge_list)

        return edges == [(b, b + 1) for b in range(self.total - 1)]

    def matrix_from(self, basis: np.ndarray) -> np.ndarray:
        """
        The coupling between the variables `z_e` of one pixel, for a `basis` which gives `s_b / a_b` in terms of them.

        The differences are formed from integers before they are multiplied by the coefficient. In the `cumulative`
        basis the common variable therefore has a coupling of exactly zero, however large the coefficient.
        """
        differences = np.zeros((len(self.edge_list), self.total))

        for row, (index_0, index_1) in enumerate(self.edge_list):
            differences[row, index_0] = 1.0
            differences[row, index_1] = -1.0

        differences = differences @ basis

        return self.coefficient * (differences.T @ differences)


class CoupledSystem:
    def __init__(
        self,
        curvature_matrix: np.ndarray,
        regularization_matrix: np.ndarray,
        row_sums: Optional[np.ndarray],
        params_list: List[int],
        exact_list: List[bool],
        coupling_list: List[Coupling],
        xp=np,
    ):
        """
        The matrix `F + H + C` of mappers coupled by cross regularizations, in variables which keep it accurate at any
        coefficient.

        `H` is the block diagonal of the mappers' own regularization matrices and `C` is the coupling. In
        floating point `F + H + C` cannot be used directly at large coefficients. The coupling does not constrain what
        the bands have in common, and smoothness does not constrain the level of a source, but the rounding errors of
        `C` and `H` do. Two exact changes of variables `s = T_1 T_2 u` keep the large numbers away from both:

        1) Every coupled pixel's values in the bands, divided by the flux scales, are written as a common value plus the
           differences between consecutive bands: `s_b = a_b (z_0 + ... + z_b)`. The coupling then acts on the
           differences only. The determinant of `T_1` is the product of `a_b` over all bands and pixels.

           The bands are taken in the order of `_band_order_from`, not that of the coupling. Every band acts on `z_0`, so a
           strongly regularized one which is not first acts on both `z_0` and a difference, and its rounding errors
           exceed what the weakly regularized ones say about `z_0`.
        2) Every block of the variables `z` is written as a level plus differences from it, as for uncoupled mappers
           (`autoarray.inversion.inversion.constant_mode`). The determinant of `T_2` is one, up to its sign.

        Parameters
        ----------
        curvature_matrix
            The curvature matrix `F`.
        regularization_matrix
            The regularization matrix `H`, without the coupling.
        row_sums
            The analytic row sums of `H`, or `None` if no mapper has them.
        params_list
            The number of parameters of every linear object. Those of coupled mappers are equal.
        exact_list
            Whether the row sums of every linear object are known analytically.
        coupling_list
            The couplings.
        xp
            The array module to use (`numpy` by default; pass `jax.numpy` for JAX support).
        """
        self.params_list = params_list
        self.coupling_list = coupling_list
        self._xp = xp

        self.offset_list = [
            int(offset) for offset in np.cumsum([0, *params_list[:-1]], dtype=int)
        ]

        coupled = {index for coupling in coupling_list for index in coupling.index_list}

        # The level of a block of `z` involves every band it is a sum over, so all of them need analytic row sums.
        level_index_list = [
            index
            for index in range(len(params_list))
            if exact_list[index] and params_list[index] > 0 and index not in coupled
        ]
        for coupling in coupling_list:
            if all(exact_list[index] for index in coupling.index_list):
                level_index_list += coupling.index_list

        level_index_list = sorted(level_index_list)

        self.blocks = tuple(
            (self.offset_list[index], params_list[index]) for index in level_index_list
        )

        self.band_order_list = [
            self._band_order_from(
                coupling=coupling, diagonal=xp.diagonal(regularization_matrix)
            )
            for coupling in coupling_list
        ]
        # The flux scale of every position of the order.
        self.flux_scales_list = [
            coupling.flux_scales[order]
            for coupling, order in zip(coupling_list, self.band_order_list)
        ]

        self.curvature_matrix = self._both_sides_from(curvature_matrix)
        self.regularization_matrix = self._both_sides_from(regularization_matrix)

        if self.blocks:
            row_sums = row_sums[self._parameter_order]

            # Column `k` holds the row sums over block `k`.
            columns = xp.stack(
                [
                    xp.where(self._inside_from(index), row_sums, 0.0)
                    for index in level_index_list
                ],
                axis=1,
            )
            position = {index: k for k, index in enumerate(level_index_list)}

            columns = self._transpose_from(columns)
            columns = self._combined_columns_from(columns, position=position)
        else:
            position = {}
            columns = None

        for coupling, order in zip(coupling_list, self.band_order_list):
            # The rows of `basis` are the bands in the order of the coupling.
            matrix = coupling.matrix_from(
                basis=xp.asarray(coupling.cumulative)[xp.argsort(order)]
            )

            for e, index_e in enumerate(coupling.index_list):
                for f, index_f in enumerate(coupling.index_list):
                    self.regularization_matrix = self._add(
                        self.regularization_matrix,
                        (self._ids_from(index_e), self._ids_from(index_f)),
                        matrix[e, f],
                    )

                    if index_f in position:
                        columns = self._add(
                            columns,
                            (self._ids_from(index_e), position[index_f]),
                            matrix[e, f],
                        )

        self.row_sum_columns = columns

    def _band_order_from(self, coupling: Coupling, diagonal: np.ndarray) -> np.ndarray:
        """
        The order in which the bands of a coupling enter `s_b = a_b (z_0 + ... + z_b)`, as positions in its `index_list`.

        With a band `p` first, the others act on `z_0` with a strength `t`, the sum of their `a_b^2 H_b`, but once the
        differences are solved for only `t c / (t + c)` of it is left, for a coupling of strength `c`. The rest cancels, and
        its rounding error is compared to what is left, `a_p^2 H_p + t c / (t + c)`. The first band is the one for which the
        largest of these ratios over all pixels is smallest, and so on for the bands which remain.

        This is a choice of accuracy only, as every order gives the same result without rounding. It does not look at `F`,
        and what is left of `t` is exact for two bands but an approximation for more.

        Parameters
        ----------
        coupling
            The coupling.
        diagonal
            The diagonal of `H`.
        """
        xp = self._xp

        strengths = xp.stack(
            [
                flux_scale**2.0 * diagonal[self._slice_from(index)]
                for flux_scale, index in zip(coupling.flux_scales, coupling.index_list)
            ]
        )
        coefficient = coupling.coefficient

        if xp is not np:
            from jax.lax import stop_gradient

            strengths, coefficient = stop_gradient((strengths, coefficient))

        tiny = np.finfo(float).tiny
        remaining = xp.ones(coupling.total)
        order = []

        for _ in range(coupling.total):
            others = xp.matmul(
                (1.0 - np.eye(coupling.total)) * remaining[None, :], strengths
            )
            left = others * (coefficient / (others + coefficient + tiny))
            ratios = xp.max(others / (strengths + left + tiny), axis=1, initial=0.0)

            # Finite, so that a band which was already taken is never chosen again.
            ratios = xp.minimum(ratios, np.finfo(float).max)
            first = xp.argmin(xp.where(remaining > 0.0, ratios, np.inf))

            order.append(first)
            remaining = xp.where(np.arange(coupling.total) == first, 0.0, remaining)

        return xp.stack(order)

    @cached_property
    def _parameter_order(self) -> np.ndarray:
        """
        The parameter which takes the place of every parameter when the bands are in the order of `band_order_list`.
        """
        parameters = self._xp.arange(sum(self.params_list))

        for coupling, order in zip(self.coupling_list, self.band_order_list):
            ids = np.stack([self._ids_from(index) for index in coupling.index_list])

            parameters = self._set(
                parameters, ids.ravel(), self._xp.asarray(ids)[order].ravel()
            )

        return parameters

    def _ids_from(self, index: int) -> np.ndarray:
        offset = self.offset_list[index]
        return np.arange(offset, offset + self.params_list[index])

    def _slice_from(self, index: int) -> slice:
        offset = self.offset_list[index]
        return slice(offset, offset + self.params_list[index])

    def _inside_from(self, index: int) -> np.ndarray:
        inside = np.zeros(sum(self.params_list), dtype=bool)
        inside[self._ids_from(index)] = True
        return inside

    def _add(self, array: np.ndarray, index, values) -> np.ndarray:
        """
        Returns `array` with `values` added at `index`. The NumPy path writes in place, so callers pass an array they
        own.
        """
        if self._xp is np:
            array[index] += values
            return array

        return array.at[index].add(values)

    def _set(self, array: np.ndarray, index, values) -> np.ndarray:
        if self._xp is np:
            array[index] = values
            return array

        return array.at[index].set(values)

    def _transpose_from(self, array: np.ndarray) -> np.ndarray:
        """
        Returns `T_1^T` applied to the first axis of an array whose bands are in the order of `band_order_list`.
        """
        array = self._xp.array(array)

        for coupling, flux_scales in zip(self.coupling_list, self.flux_scales_list):
            total = 0.0

            for b in reversed(range(coupling.total)):
                ids = self._slice_from(coupling.index_list[b])
                total = total + flux_scales[b] * array[ids]
                array = self._set(array, ids, total)

        return array

    def _both_sides_from(self, matrix: np.ndarray) -> np.ndarray:
        """
        Returns `T_1^T A T_1` for a symmetric matrix `A`.
        """
        if self._xp is np:
            # As below, in place: a copy of the matrix takes as long as the sums.
            matrix = self._ordered_from(matrix)

            for view in (matrix, matrix.T):
                for coupling, flux_scales in zip(
                    self.coupling_list, self.flux_scales_list
                ):
                    total = None

                    for b in reversed(range(coupling.total)):
                        rows = view[self._slice_from(coupling.index_list[b])]
                        rows *= flux_scales[b]

                        if total is not None:
                            rows += total

                        total = rows

            return matrix

        # One lookup of both indexes, which is faster than one for each.
        order = self._parameter_order
        matrix = matrix[order[:, None], order[None, :]]

        return self._transpose_from(self._transpose_from(matrix).T)

    def _ordered_from(self, matrix: np.ndarray) -> np.ndarray:
        """
        NumPy only: a copy of a matrix with its parameters in the order of `_parameter_order`. Whole blocks are copied, which
        takes as long as a copy without a change of order.
        """
        source_list = [
            self._slice_from(index) for index in range(len(self.params_list))
        ]
        target_list = list(source_list)

        for coupling, order in zip(self.coupling_list, self.band_order_list):
            for index, position in zip(coupling.index_list, order):
                source_list[index] = target_list[coupling.index_list[position]]

        ordered = np.empty_like(matrix)

        for target_0, source_0 in zip(target_list, source_list):
            for target_1, source_1 in zip(target_list, source_list):
                ordered[target_0, target_1] = matrix[source_0, source_1]

        return ordered

    def _combined_columns_from(self, columns: np.ndarray, position) -> np.ndarray:
        """
        Returns the row sums over the blocks of `z` given those over the blocks of the bands: `T_1` acts on the columns
        of a matrix as it does on its rows.
        """
        for coupling, flux_scales in zip(self.coupling_list, self.flux_scales_list):
            if coupling.index_list[0] not in position:
                continue

            total = 0.0

            for b in reversed(range(coupling.total)):
                k = position[coupling.index_list[b]]
                total = total + flux_scales[b] * columns[:, k]
                columns = self._set(columns, (slice(None), k), total)

        return columns

    @property
    def log_det_shift(self) -> float:
        """
        The log of the squared determinant of `T_1`, which is subtracted from the log determinant of a matrix in these
        variables to give that of the original.
        """
        return sum(
            2.0
            * self.params_list[coupling.index_list[0]]
            * self._xp.sum(self._xp.log(coupling.flux_scales))
            for coupling in self.coupling_list
        )

    @cached_property
    def level_indexes(self) -> Tuple:
        """
        The variable which carries the level of every block in `log det (H + C)`: the most strongly regularized one.
        """
        return constant_mode.level_indexes_from(
            regularization_matrix=self.regularization_matrix,
            blocks=self.blocks,
            xp=self._xp,
        )

    @cached_property
    def levels(self) -> constant_mode.Levels:
        xp = self._xp

        return constant_mode.Levels(
            indexes=constant_mode.data_level_indexes_from(
                curvature_matrix=self.curvature_matrix,
                regularization_matrix=self.regularization_matrix,
                blocks=self.blocks,
                xp=xp,
            ),
            reference=xp.argmin(
                xp.stack(
                    [
                        xp.sum(self.row_sum_columns[offset : offset + params, k])
                        for k, (offset, params) in enumerate(self.blocks)
                    ]
                )
            ),
        )

    @cached_property
    def matrix(self) -> np.ndarray:
        """
        `F + H + C` in the variables `u`.
        """
        if not self.blocks:
            return self.curvature_matrix + self.regularization_matrix

        return constant_mode.separated_matrix_from(
            curvature_matrix=self.curvature_matrix,
            regularization_matrix=self.regularization_matrix,
            row_sums=self.row_sum_columns,
            blocks=self.blocks,
            levels=self.levels,
            xp=self._xp,
        )

    @cached_property
    def regularization_matrix_levels(self) -> np.ndarray:
        """
        `H + C` in the variables `z`, with the level of every block as a variable of its own. Used for its determinant.
        """
        xp = self._xp
        matrix = xp.array(self.regularization_matrix)

        if not self.blocks:
            return matrix

        indexes = xp.stack([xp.asarray(index) for index in self.level_indexes])
        columns = self.row_sum_columns

        corner = xp.stack(
            [
                xp.sum(columns[offset : offset + params], axis=0)
                for offset, params in self.blocks
            ]
        )
        # Zero, unless an entry which is overwritten is not finite, which must not be hidden.
        corner = corner + xp.diag(0.0 * xp.diagonal(matrix)[indexes])

        matrix = self._set(matrix, (slice(None), indexes), columns)
        matrix = self._set(matrix, (indexes, slice(None)), columns.T)

        return self._set(matrix, (indexes[:, None], indexes[None, :]), corner)

    def data_vector_from(self, data_vector: np.ndarray) -> np.ndarray:
        """
        Returns `T_2^T T_1^T D`.
        """
        vector = self._transpose_from(data_vector[self._parameter_order])

        if not self.blocks:
            return vector

        return constant_mode.data_vector_from(
            data_vector=vector, blocks=self.blocks, levels=self.levels, xp=self._xp
        )

    def reconstruction_from(self, variables: np.ndarray) -> np.ndarray:
        """
        Returns `s = T_1 T_2 u`. A matrix is treated as a set of columns.
        """
        if self.blocks:
            variables = constant_mode.reconstruction_from(
                variables=variables,
                blocks=self.blocks,
                levels=self.levels,
                xp=self._xp,
            )

        reconstruction = self._xp.array(variables)

        for coupling, flux_scales in zip(self.coupling_list, self.flux_scales_list):
            total = 0.0

            for b, index in enumerate(coupling.index_list):
                ids = self._slice_from(index)
                total = total + variables[ids]
                reconstruction = self._set(reconstruction, ids, flux_scales[b] * total)

        return self._set(
            self._xp.empty_like(reconstruction), self._parameter_order, reconstruction
        )


class InversionJointGroupCoupled(InversionJointGroup):
    def __init__(
        self,
        curvature_matrix: np.ndarray,
        data_vector: np.ndarray,
        regularization_matrix: np.ndarray,
        linear_obj_list: List[LinearObj],
        coupling_list: List[Coupling],
        settings: Settings = None,
        dataset_index_list: Optional[List[Tuple[int, ...]]] = None,
        xp=np,
    ):
        """
        The linear system of a group of datasets with mappers coupled by cross regularizations, e.g. one source at
        several wavelengths whose reconstructions are drawn towards the same colour.

        The regularization matrix is `H + C`: the block diagonal `H` of every linear object's own matrix, plus the
        coupling `C`, which has diagonal off-diagonal blocks.

        On the NumPy path, bands of which each is compared with the next are solved one at a time (`_chain`), at a cost which
        grows linearly with their number. Otherwise, and if that is not accurate enough, the system is dense in the
        coupled parameters, so its cost grows with the cube of the number of bands. The reconstruction and evidence terms are
        then computed in the variables of a `CoupledSystem`, which are exact at any coefficient.

        Parameters
        ----------
        regularization_matrix
            The block diagonal `H`, without the coupling.
        coupling_list
            The couplings of the group.
        dataset_index_list
            For every dataset, the position in `linear_obj_list` of its linear objects, which tells which bands share no data.
            The default, `None`, is that any may.

        The other parameters are those of `InversionJointGroup`.
        """
        super().__init__(
            curvature_matrix=curvature_matrix,
            data_vector=data_vector,
            regularization_matrix=regularization_matrix,
            linear_obj_list=linear_obj_list,
            settings=settings,
            xp=xp,
        )

        self.coupling_list = coupling_list
        self.dataset_index_list = dataset_index_list

    @cached_property
    def coupling_matrix(self) -> np.ndarray:
        """
        The coupling `C` between the parameters of the group.
        """
        total = int(self.total_params)
        matrix = self._xp.zeros((total, total))
        ids_list = [
            np.arange(*param_range)
            for param_range in self.param_range_list_from(cls=LinearObj)
        ]

        for coupling in self.coupling_list:
            inverse = 1.0 / coupling.flux_scales
            bands = coupling.matrix_from(basis=np.eye(coupling.total))
            bands = bands * inverse[:, None] * inverse[None, :]

            for b, index_b in enumerate(coupling.index_list):
                for c, index_c in enumerate(coupling.index_list):
                    index = (ids_list[index_b], ids_list[index_c])

                    if self._xp is np:
                        matrix[index] += bands[b, c]
                    else:
                        matrix = matrix.at[index].add(bands[b, c])

        return matrix

    @cached_property
    def regularization_matrix(self) -> np.ndarray:
        """
        The full regularization matrix `H + C`.
        """
        return self._regularization_matrix + self.coupling_matrix

    def _system_from(self, ids_to_keep=None) -> CoupledSystem:
        """
        The system of the parameters `ids_to_keep` (`None` for all of them).

        Pixels which are not kept are held at zero, so the row sums of those which are include their links to them. Coupled
        mappers share a mesh and thus the pixels held at zero, so no coupling connects a pixel which is kept to one
        which is not.
        """
        row_sums = self.regularization_row_sums
        curvature_matrix = self.curvature_matrix_levels_held
        regularization_matrix = self._regularization_matrix
        params_list = [int(linear_obj.params) for linear_obj in self.linear_obj_list]

        if ids_to_keep is not None:
            if row_sums is not None:
                removed = np.ones(int(self.total_params))
                removed[ids_to_keep] = 0.0

                row_sums = (row_sums - self._xp.matmul(regularization_matrix, removed))[
                    ids_to_keep
                ]

            curvature_matrix = curvature_matrix[ids_to_keep][:, ids_to_keep]
            regularization_matrix = regularization_matrix[ids_to_keep][:, ids_to_keep]
            params_list = [
                params
                - (
                    len(linear_obj.zeroed_pixels)
                    if isinstance(linear_obj, Mapper)
                    else 0
                )
                for params, linear_obj in zip(params_list, self.linear_obj_list)
            ]

        offset_list = [offset for offset, _ in self.constant_mode_blocks]

        return CoupledSystem(
            curvature_matrix=curvature_matrix,
            regularization_matrix=regularization_matrix,
            row_sums=row_sums,
            params_list=params_list,
            exact_list=[
                params > 0 and offset in offset_list
                for offset, params in (
                    (start, stop - start)
                    for start, stop in self.param_range_list_from(cls=LinearObj)
                )
            ],
            coupling_list=self.coupling_list,
            xp=self._xp,
        )

    @cached_property
    def _system(self) -> CoupledSystem:
        return self._system_from()

    @property
    def _ids_list(self) -> List[np.ndarray]:
        """
        The parameters of every linear object.
        """
        return [
            np.arange(*param_range)
            for param_range in self.param_range_list_from(cls=LinearObj)
        ]

    @cached_property
    def _is_chain(self) -> bool:
        """
        Whether the group is one chain of bands, which share no data, and parameters without regularization.
        """
        if (
            self._xp is not np
            or len(self.coupling_list) != 1
            or not self.coupling_list[0].is_chain
            or not self.coupling_list[0].coefficient > 0.0
            or self.settings.log_det_method != "cholesky"
            or not self.settings.use_positive_only_solver
            or self.dataset_index_list is None
            or int(self.total_params) < CHAIN_PARAMS_MIN
        ):
            return False

        index_list = self.coupling_list[0].index_list
        ids_list = self._ids_list

        coupled = np.concatenate([ids_list[index] for index in index_list])

        if not np.isin(self.regularized_indices, coupled).all():
            return False

        # No dataset has two of the bands.
        return all(
            len(set(index_list).intersection(dataset_index)) <= 1
            for dataset_index in self.dataset_index_list
        )

    @property
    def _row_sums_coupled(self) -> Optional[np.ndarray]:
        """
        The `regularization_row_sums`, or `None` if they are not known for every coupled mapper, where they are zero.
        """
        offsets = {offset for offset, _ in self.constant_mode_blocks}

        if all(
            self._ids_list[index][0] in offsets
            for index in self.coupling_list[0].index_list
        ):
            return self.regularization_row_sums

        return None

    @cached_property
    def _chain(self) -> Optional[ChainSystem]:
        """
        NumPy only: the matrix `F + H + C` factorized one band at a time (`autoarray.inversion.inversion.joint.chain`), or
        `None` if the bands are not a chain or its determinant would not be accurate.
        """
        if not self._is_chain:
            return None

        coupling = self.coupling_list[0]
        ids_list = [self._ids_list[index] for index in coupling.index_list]

        keep = np.ones(int(self.total_params), dtype=bool)

        if self.solve_ids_to_keep is not None:
            keep[:] = False
            keep[self.solve_ids_to_keep] = True

        free_ids = np.setdiff1d(
            np.arange(int(self.total_params)), np.concatenate(ids_list)
        )

        # An uncoupled mapper may also have pixels which are held at zero.
        if not np.all(keep[free_ids]):
            return None

        kept_list = [ids[keep[ids]] for ids in ids_list]
        offset_list = [ids[0] for ids in ids_list]

        # Coupled mappers share a mesh, and thus the pixels which are held at zero.
        if len(kept_list[0]) == 0 or any(
            not np.array_equal(kept - offset, kept_list[0] - offset_list[0])
            for kept, offset in zip(kept_list, offset_list)
        ):
            return None

        try:
            chain = ChainSystem(
                curvature_matrix=self.curvature_matrix_levels_held,
                regularization_matrix=self._regularization_matrix,
                ids_list=kept_list,
                free_ids=free_ids,
                held_ids_list=[ids[~keep[ids]] for ids in ids_list],
                flux_scales=coupling.flux_scales,
                coefficient=coupling.coefficient,
                row_sums=self._row_sums_coupled,
            )
        except (np.linalg.LinAlgError, ValueError):
            return None

        return chain if chain.rounding <= ROUNDING_MAX else None

    @cached_property
    def _reconstruction_chain(self) -> Optional[np.ndarray]:
        """
        NumPy only: the positive-only solution from `_chain`, or `None` if it was not found.
        """
        chain = self._chain

        if chain is None:
            return None

        return self._reconstruction_from_solves(
            solve=nnls_dual.positive_only_from_solves,
            forward_from=chain.forward_from,
            solution_from=chain.solution_from,
            columns_from=chain.columns_from,
            products_from=chain.products_from,
            solves_without=chain.without,
        )

    @cached_property
    def _cho_factor(self):
        return self._cho_factor_from(matrix=self._system.matrix)

    @cached_property
    def _ids_regularized_first(self) -> np.ndarray:
        """
        The indices of every parameter, those of the regularized linear objects first.
        """
        regularized = np.asarray(self.regularized_indices, dtype=int)

        return np.concatenate(
            [
                regularized,
                np.setdiff1d(np.arange(int(self.total_params)), regularized),
            ]
        )

    @cached_property
    def _factor_regularized_first(self) -> Optional[np.ndarray]:
        """
        NumPy only: the lower Cholesky factor of the matrix of `_system` in the order of `_ids_regularized_first`, or
        `None` if it is not positive-definite.

        Its leading block is the factor of the regularized parameters alone, whose determinant enters the evidence, and
        the whole is that of the system the reconstruction solves. One factorization therefore gives both.
        """
        from scipy.linalg import lapack

        ids = self._ids_regularized_first
        matrix = self._system.matrix

        if not np.array_equal(ids, np.arange(ids.size)):
            matrix = matrix.take(ids, axis=0).take(ids, axis=1)

            # The copy is factorized in place.
            factor, info = lapack.dpotrf(matrix.T, lower=1, clean=0, overwrite_a=1)
        else:
            factor, info = lapack.dpotrf(matrix.T, lower=1, clean=0)

        return factor if info == 0 else None

    @cached_property
    def _reconstruction_dual(self) -> Optional[np.ndarray]:
        """
        NumPy only: the positive-only solution from `_factor_regularized_first` (see `autoarray.util.nnls_dual`), or `None`
        if it was not found.

        Its residual is computed without the rounding error of the coupling and of `H`, so it is exact at any coefficient.
        """
        factor = self._factor_regularized_first

        if factor is None:
            return None

        system = self._system
        ids = self._ids_regularized_first

        def from_variables(variables):
            full = np.empty_like(variables)
            full[ids] = variables
            return system.reconstruction_from(full)

        return self._reconstruction_from_solves(
            solve=nnls_dual.positive_only_from_factor,
            lower=factor,
            to_variables=lambda vector: system.data_vector_from(vector)[ids],
            from_variables=from_variables,
        )

    def _reconstruction_from_solves(
        self, solve: Callable, **kwargs
    ) -> Optional[np.ndarray]:
        """
        NumPy only: the positive-only solution found by `solve`, a function of `autoarray.util.nnls_dual`, or `None`.
        """
        keep = self.solve_ids_to_keep

        diagonal = np.diagonal(self.curvature_matrix_levels_held) + np.diagonal(
            self._regularization_matrix
        )

        for coupling in self.coupling_list:
            bands = np.diagonal(coupling.matrix_from(basis=np.eye(coupling.total)))

            for b, index in enumerate(coupling.index_list):
                diagonal[self._ids_list[index]] += (
                    bands[b] / coupling.flux_scales[b] ** 2.0
                )

        try:
            result = solve(
                data_vector=np.asarray(self.data_vector, dtype=float),
                diagonal=diagonal,
                residual_from=self._residual_from,
                held=(
                    None
                    if keep is None
                    else np.setdiff1d(np.arange(int(self.total_params)), keep)
                ),
                fraction_max=1.0,
                **kwargs,
            )
        except (RuntimeError, np.linalg.LinAlgError, ValueError):
            return None

        return None if result is None else result.solution

    def _solution_from(self, ids_to_keep=None) -> np.ndarray:
        """
        The solution which allows negative values, for the parameters `ids_to_keep` (`None` for all of them).
        """
        if ids_to_keep is None:
            system, factor, data_vector = (
                self._system,
                self._cho_factor,
                self.data_vector,
            )
        else:
            system = self._system_from(ids_to_keep=ids_to_keep)
            factor = self._cho_factor_from(matrix=system.matrix)
            data_vector = self.data_vector[ids_to_keep]

        return system.reconstruction_from(
            self._cho_solve_from(factor, system.data_vector_from(data_vector))
        )

    @cached_property
    def _positive_only_group(self) -> InversionJointGroup:
        """
        The same linear system as a group without a coupling, whose positive-only solver is used.

        The coupling is included in its curvature matrix. `H` is then block diagonal, as that solver requires.
        """
        return InversionJointGroup(
            curvature_matrix=self.curvature_matrix + self.coupling_matrix,
            data_vector=self.data_vector,
            regularization_matrix=self._regularization_matrix,
            linear_obj_list=self.linear_obj_list,
            settings=self.settings,
            xp=self._xp,
        )

    def _coupling_product_from(self, reconstruction: np.ndarray) -> np.ndarray:
        """
        Returns `C s`, contracting the coefficient with the differences between the bands rather than with `s`.
        """
        product = self._xp.zeros(reconstruction.shape[0])
        ids_list = [
            np.arange(*param_range)
            for param_range in self.param_range_list_from(cls=LinearObj)
        ]

        for coupling in self.coupling_list:
            for b, c in coupling.edge_list:
                ids_b = ids_list[coupling.index_list[b]]
                ids_c = ids_list[coupling.index_list[c]]
                scale_b, scale_c = coupling.flux_scales[b], coupling.flux_scales[c]

                values = coupling.coefficient * (
                    reconstruction[ids_b] / scale_b - reconstruction[ids_c] / scale_c
                )

                if self._xp is np:
                    product[ids_b] += values / scale_b
                    product[ids_c] -= values / scale_c
                else:
                    product = product.at[ids_b].add(values / scale_b)
                    product = product.at[ids_c].add(-values / scale_c)

        return product

    def _regularization_product_from(self, reconstruction: np.ndarray) -> np.ndarray:
        """
        Returns `H s`, contracting `H` with the differences of every block from its level where its row sums are known.
        """
        differences = self._xp.array(reconstruction)
        levels = self._xp.zeros(reconstruction.shape[0])

        for offset, params in self.constant_mode_blocks:
            ids = np.arange(offset, offset + params)
            level = self._xp.max(reconstruction[ids])

            if self._xp is np:
                differences[ids] -= level
                levels[ids] = level
            else:
                differences = differences.at[ids].add(-level)
                levels = levels.at[ids].set(level)

        product = self._xp.matmul(self._regularization_matrix, differences)

        if self.constant_mode_blocks:
            product = product + self.regularization_row_sums * levels

        return product

    def _corrected_from(self, reconstruction: np.ndarray) -> np.ndarray:
        """
        One step of iterative refinement of a positive-only solution, with its zeros held at zero.

        The matrix of `_positive_only_group` contains the coupling, so at large coefficients its solution has an error of
        the size of the coupling's rounding error. The residual computed here has not.

        Only the values of the step depend on the solution it starts from, not their derivatives, so no gradient passes
        through the positive-only solver.
        """
        xp = self._xp

        if xp is np:
            fixed = reconstruction <= 0.0
        else:
            from jax.lax import stop_gradient

            # An interior-point solution has no exact zeros. A parameter is zero if its gradient exceeds its value, both
            # in units of the diagonal of the matrix.
            reconstruction = stop_gradient(reconstruction)
            scale = xp.sqrt(xp.diagonal(self.curvature_reg_matrix))
            gradient = -self._residual_from(reconstruction) / scale
            fixed = stop_gradient(gradient > reconstruction * scale)

            if self.solve_ids_to_keep is not None:
                removed = np.ones(int(self.total_params), dtype=bool)
                removed[self.solve_ids_to_keep] = False
                fixed = fixed | removed

        reconstruction = xp.where(fixed, 0.0, reconstruction)

        correction, _, _ = constant_mode.solution_with_fixed_from(
            curvature_matrix=self._positive_only_group.curvature_matrix_levels_held,
            regularization_matrix=self._regularization_matrix,
            data_vector=self._residual_from(reconstruction),
            row_sums=self.regularization_row_sums,
            blocks=self.constant_mode_blocks,
            fixed=fixed,
            xp=xp,
        )

        reconstruction = reconstruction + correction

        return xp.where(reconstruction < 0.0, 0.0, reconstruction)

    def _residual_from(self, reconstruction: np.ndarray) -> np.ndarray:
        """
        Returns `D - (F + H + C) s`.
        """
        return (
            self.data_vector
            - self._xp.matmul(self.curvature_matrix_levels_held, reconstruction)
            - self._regularization_product_from(reconstruction)
            - self._coupling_product_from(reconstruction)
        )

    @cached_property
    def reconstruction(self) -> np.ndarray:
        """
        The solution of `(F + H + C) s = D`, positive-only or not depending on the settings.

        If the solution which allows negative values has none, it is also the positive-only solution. Otherwise that is
        found by the solver of `_positive_only_group`.
        """
        if not self.settings.use_positive_only_solver:
            return self._solution_from()

        try:
            return self._reconstruction_positive_only
        except np.linalg.LinAlgError:
            # As for a single dataset, the solver is the authority on a matrix which is not positive-definite. JAX does
            # not raise.
            return self._positive_only_group.reconstruction

    @property
    def _reconstruction_positive_only(self) -> np.ndarray:
        if self._xp is np:
            if self._reconstruction_chain is not None:
                return self._reconstruction_chain

            if self._reconstruction_dual is not None:
                return self._reconstruction_dual

        # Without analytic row sums there is no `_corrected_from`, and the solver of `_positive_only_group` is used.
        if self.positive_only_solver_used == "certified" and self.constant_mode_blocks:
            return self._reconstruction_certified

        return self._reconstruction_interior_point

    @property
    def _reconstruction_certified(self) -> np.ndarray:
        """
        JAX only: the positive-only solution whose zeros are found by the certified active-set search
        (`autoarray.util.jax_active_set`), or `_reconstruction_interior_point` if they are not found.

        The search uses the matrix `F + H + C`, whose rounding error at large coefficients can stop it from certifying or,
        if no parameter is zero, make its solution inexact, which is then replaced by the exact one. The values are then
        solved for by `_corrected_from`, as those of the other solvers are, and only that solve passes a gradient. Without zeros
        the relative error of the gradient is 1e-11 at a colour coefficient of 1e8, up to 1e-5 at 1e12 and up to 5% at 1e16,
        where that of `"pdip"` is exact.
        """
        import copy

        import jax
        import jax.numpy as jnp

        from autoarray.util.jax_active_set import run_unless, solve_certified

        ids = self.solve_ids_to_keep
        total = int(self.total_params)

        if ids is None:
            ids = np.arange(total)

        matrix = jax.lax.stop_gradient(self.curvature_reg_matrix)[ids][:, ids]
        data_vector = jax.lax.stop_gradient(self.data_vector)[ids]
        scale = 1.0 / jnp.sqrt(jnp.diagonal(matrix))

        solution, certified, _ = solve_certified(
            Q=matrix * scale[:, None] * scale[None, :],
            q=data_vector * scale,
            pass_budget=int(self.settings.certified_pass_budget),
            tau_rel=float(self.settings.certified_tau_rel),
            nested=self.positive_only_nested_from(
                zeroed=self.solve_ids_to_keep is not None
            ),
        )
        solution = jnp.zeros(total).at[ids].set(solution * scale)

        def group_from(curvature_matrix, data_vector, regularization_matrix):
            # A new group, because nothing it caches inside of `run_unless` may be used outside of it.
            settings = copy.copy(self.settings)
            settings._positive_only_solver = "pdip"

            return InversionJointGroupCoupled(
                curvature_matrix=curvature_matrix,
                data_vector=data_vector,
                regularization_matrix=regularization_matrix,
                linear_obj_list=self.linear_obj_list,
                coupling_list=[
                    coupling._replace(
                        coefficient=jax.lax.stop_gradient(coupling.coefficient),
                        flux_scales=jax.lax.stop_gradient(coupling.flux_scales),
                    )
                    for coupling in self.coupling_list
                ],
                settings=settings,
                xp=self._xp,
            )

        def interior_point_from(*inputs):
            return group_from(*inputs)._reconstruction_interior_point

        def exact_from(*inputs):
            return group_from(*inputs)._solution_exact

        inputs = jax.lax.stop_gradient(
            (self.curvature_matrix, self.data_vector, self._regularization_matrix)
        )

        no_zeros = certified & jnp.all(solution[ids] > 0.0)

        solution, exact = run_unless(
            done=~no_zeros,
            function=exact_from,
            value=(solution, no_zeros),
            inputs=inputs,
        )

        from_search = ~exact

        if self.settings.certified_fallback == "pdip":
            from_search = from_search & certified

            # A system which is not finite has no solution, and the fallback would only slow down the rest of its batch.
            finite = jnp.all(jnp.isfinite(matrix)) & jnp.all(jnp.isfinite(data_vector))

            solution = run_unless(
                done=certified | ~finite,
                function=interior_point_from,
                value=solution,
                inputs=inputs,
            )

        solution = jax.lax.stop_gradient(solution)
        corrected = self._corrected_from(solution)

        # Only the values of the search are corrected: those of the other two are, and the matrix of `_corrected_from`
        # contains the coupling.
        change = corrected - jax.lax.stop_gradient(corrected)
        change = jnp.where(jnp.isfinite(change), change, 0.0)

        return jnp.where(from_search, corrected, solution + change)

    @property
    def _solution_all(self) -> np.ndarray:
        """
        The solution which allows negative values, with the zeroed (edge) pixels as zeros.
        """
        ids_to_keep = self.solve_ids_to_keep
        solution = self._solution_from(ids_to_keep=ids_to_keep)

        if ids_to_keep is None:
            return solution

        if self._xp is np:
            full = np.zeros(int(self.total_params))
            full[ids_to_keep] = solution
            return full

        return self._xp.zeros(int(self.total_params)).at[ids_to_keep].set(solution)

    @property
    def _solution_exact(self) -> Tuple[np.ndarray, bool]:
        """
        The solution which allows negative values with these set to zero, and whether it has none beyond rounding error. It
        is then the positive-only solution, exact at any coefficient.
        """
        return constant_mode.non_negative_from(
            self._solution_all, blocks=self.constant_mode_blocks, xp=self._xp
        )

    @property
    def _reconstruction_interior_point(self) -> np.ndarray:
        exact, positive = self._solution_exact

        if self._xp is np and positive:
            return exact

        reconstruction = self._positive_only_group.reconstruction

        if self.constant_mode_blocks:
            # A NumPy solution has the right zeros, so one step is exact. An interior-point solution may have a pixel on
            # the wrong side of zero at large coefficients: a step clips it to zero and the next holds it there.
            for _ in range(1 if self._xp is np else 3):
                reconstruction = self._corrected_from(reconstruction)

        return self._xp.where(positive, exact, reconstruction)

    @cached_property
    def regularization_term(self) -> float:
        """
        The regularization term `s^T (H + C) s`.
        """
        term = _GroupWithReconstruction(
            group=self, reconstruction=self.reconstruction
        ).regularization_term

        ids_list = [
            np.arange(*param_range)
            for param_range in self.param_range_list_from(cls=LinearObj)
        ]

        for coupling in self.coupling_list:
            scaled_list = [
                self.reconstruction[ids_list[index]] / coupling.flux_scales[b]
                for b, index in enumerate(coupling.index_list)
            ]

            for b, c in coupling.edge_list:
                term = term + coupling.coefficient * self._xp.sum(
                    (scaled_list[b] - scaled_list[c]) ** 2.0
                )

        return term

    @cached_property
    def log_det_curvature_reg_matrix_term(self) -> float:
        """
        The log determinant of `F + H + C` for the regularized parameters.
        """
        if self._chain is not None:
            return self._chain.log_det

        if (
            self._xp is np
            and self.settings.log_det_method == "cholesky"
            # Otherwise the solution uses `_cho_factor`, read below.
            and (
                self.settings.use_positive_only_solver
                or not self.all_linear_obj_have_regularization
            )
            and self._factor_regularized_first is not None
        ):
            diagonal = np.diagonal(self._factor_regularized_first)
            diagonal = diagonal[: len(self.regularized_indices)]

            return 2.0 * np.sum(np.log(diagonal)) - self._system.log_det_shift

        if self.all_linear_obj_have_regularization:
            if self.settings.log_det_method == "cholesky":
                try:
                    factor = self._cho_factor[0]
                    return (
                        2.0 * self._xp.sum(self._xp.log(self._xp.diag(factor)))
                        - self._system.log_det_shift
                    )
                except np.linalg.LinAlgError:
                    # The dense route below raises the same error, behind its test-mode guard.
                    pass

            matrix = self._system.matrix
        else:
            ids = self.regularized_indices
            matrix = self._system.matrix[ids][:, ids]

        return self._log_det_symmetric_from(matrix) - self._system.log_det_shift

    @cached_property
    def log_det_regularization_matrix_term(self) -> float:
        """
        The log determinant of `H + C`.

        If no mapper of a coupling has a regularization which constrains the level of its source, the levels of all of
        them can change together, in the ratio of the flux scales, without a penalty. `H + C` then has exactly one null
        vector `v`, equal to `a_b` for every pixel of band `b`, and its pseudo-determinant is used, as for a single
        mapper (PyAutoArray#682). For any index `k`

        pdet(H + C) = det(H + C without row and column k) * |v|^2 / v_k^2

        In the variables of the `CoupledSystem` `v` is the level of the common block alone, so this is the one deleted.
        """
        if self._is_chain:
            term = self._log_det_regularization_chain

            if term is not None:
                return term

        term = self._log_det_uncoupled

        for coupling in self.coupling_list:
            ids = np.concatenate(
                [self._system._ids_from(index) for index in coupling.index_list]
            )
            matrix = self._system.regularization_matrix_levels[ids][:, ids]
            params = self._system.params_list[coupling.index_list[0]]

            term = term - 2.0 * params * self._xp.sum(
                self._xp.log(coupling.flux_scales)
            )

            if self._has_null_vector(coupling):
                # The common block is first in `ids`.
                offset = self._system.offset_list[coupling.index_list[0]]

                level_index = self._system.level_indexes[
                    [block_offset for block_offset, _ in self._system.blocks].index(
                        offset
                    )
                ]
                matrix = constant_mode.grounded_matrix_from(
                    matrix=matrix, indexes=(level_index - offset,), xp=self._xp
                )
                term = term + self._xp.log(self._null_vector_size_from(coupling))

            term = term + self._log_det_symmetric_from(matrix, sparse=self._xp is np)

        return term

    def _has_null_vector(self, coupling: Coupling) -> bool:
        """
        Whether `H + C` has the null vector of `log_det_regularization_matrix_term`.
        """
        return all(
            getattr(
                self.linear_obj_list[index].regularization,
                "has_constant_null_mode",
                False,
            )
            for index in coupling.index_list
        )

    def _null_vector_size_from(self, coupling: Coupling) -> float:
        """
        The squared norm `|v|^2` of that null vector: the bands share a mesh, so the same pixels have no neighbors in all.
        """
        ids = self._ids_list[coupling.index_list[0]]

        size = self._xp.sum(
            constant_mode.null_vector_from(
                self.regularization_row_sums[ids], xp=self._xp
            )
        )

        return size * self._xp.sum(coupling.flux_scales**2.0)

    @property
    def _log_det_regularization_chain(self) -> Optional[float]:
        """
        NumPy only: the log determinant of `H + C` as a sparse matrix, or `None` if it is not sparse or not accurate.
        """
        coupling = self.coupling_list[0]
        grounded = self._has_null_vector(coupling)
        null_vector = None

        if grounded:
            ids = self._ids_list[coupling.index_list[0]]
            null_vector = constant_mode.null_vector_from(
                self.regularization_row_sums[ids]
            )

        try:
            result = log_det_regularization_from(
                regularization_matrix=self._regularization_matrix,
                ids_list=[self._ids_list[index] for index in coupling.index_list],
                flux_scales=coupling.flux_scales,
                coefficient=coupling.coefficient,
                row_sums=self._row_sums_coupled,
                null_vector=null_vector,
            )
        except np.linalg.LinAlgError:
            return None

        if result is None or not result[1] <= ROUNDING_MAX:
            return None

        term = result[0]

        if grounded:
            term = term + np.log(self._null_vector_size_from(coupling))

        return term

    @property
    def _log_det_uncoupled(self) -> float:
        """
        The log determinant of the regularization matrix of the linear objects which are not coupled.
        """
        coupled = {
            index for coupling in self.coupling_list for index in coupling.index_list
        }
        index_list = [
            index for index in range(len(self.linear_obj_list)) if index not in coupled
        ]

        if not index_list:
            return 0.0

        ids = np.concatenate([self._system._ids_from(index) for index in index_list])

        return InversionJointGroup(
            curvature_matrix=self.curvature_matrix[ids][:, ids],
            data_vector=self.data_vector[ids],
            regularization_matrix=self._regularization_matrix[ids][:, ids],
            linear_obj_list=[self.linear_obj_list[index] for index in index_list],
            settings=self.settings,
            xp=self._xp,
        ).log_det_regularization_matrix_term

    @property
    def _numpy_group(self) -> "InversionJointGroupCoupled":
        """
        This group with its matrices converted to NumPy, for quantities which are only computed after a fit.
        """
        return InversionJointGroupCoupled(
            curvature_matrix=np.asarray(self.curvature_matrix),
            data_vector=np.asarray(self.data_vector),
            regularization_matrix=np.asarray(self._regularization_matrix),
            linear_obj_list=self.linear_obj_list,
            coupling_list=[
                coupling._replace(
                    coefficient=float(coupling.coefficient),
                    flux_scales=np.asarray(coupling.flux_scales),
                )
                for coupling in self.coupling_list
            ],
            settings=self.settings,
        )

    @property
    def reconstruction_covariance_matrix(self) -> np.ndarray:
        """
        The covariance matrix of the reconstruction, the inverse of `F + H + C`.

        As for a single dataset, the rows and columns of pixels the solver holds at zero are NaN. See
        `AbstractInversion.reconstruction_covariance_matrix`. Also as there, it is a post-fit diagnostic computed with
        NumPy, to which the matrices of a JAX group are converted.
        """
        ids_to_keep = self.solve_ids_to_keep

        if self._xp is not np:
            return self._numpy_group.reconstruction_covariance_matrix

        system = (
            self._system
            if ids_to_keep is None
            else self._system_from(ids_to_keep=ids_to_keep)
        )

        if not np.isfinite(system.matrix).all():
            raise np.linalg.LinAlgError(
                "The curvature_reg_matrix contains non-finite entries (NaN or inf), so the reconstruction covariance "
                "is undefined."
            )

        covariance = self._cho_solve_from(
            self._cho_factor_from(matrix=system.matrix), np.eye(system.matrix.shape[0])
        )

        for _ in range(2):
            covariance = system.reconstruction_from(covariance.T)

        covariance = 0.5 * (covariance + covariance.T)

        if ids_to_keep is None:
            return covariance

        full = np.full((int(self.total_params),) * 2, np.nan)
        full[np.ix_(ids_to_keep, ids_to_keep)] = covariance

        return full


class _GroupWithReconstruction(InversionJointGroup):
    def __init__(self, group: InversionJointGroupCoupled, reconstruction: np.ndarray):
        """
        A coupled group without its coupling, given the solution, for the regularization term of `H` alone.
        """
        super().__init__(
            curvature_matrix=group.curvature_matrix,
            data_vector=group.data_vector,
            regularization_matrix=group._regularization_matrix,
            linear_obj_list=group.linear_obj_list,
            settings=group.settings,
            xp=group._xp,
        )

        self._reconstruction = reconstruction

    @property
    def reconstruction(self) -> np.ndarray:
        return self._reconstruction


def group_inversion_coupled_from(
    group_spec, cross_regularization_list: List, xp=np, **kwargs
) -> InversionJointGroupCoupled:
    """
    Combine the inversions of a group as if it had no coupling (`group_inversion_summed_from`), and add its cross
    regularizations.

    Parameters
    ----------
    group_spec
        The `JointGroupSpec` describing which keys, datasets and couplings are in the group.
    cross_regularization_list
        The cross regularization of every coupling of the joint inversion's plan.
    xp
        The array module to use (`numpy` by default; pass `jax.numpy` for JAX support).
    """
    group = group_inversion_summed_from(group_spec=group_spec, xp=xp, **kwargs)

    coupling_list = []

    for coupling, index in zip(
        group_spec.coupling_list, group_spec.coupling_index_list
    ):
        cross_regularization = cross_regularization_list[index]

        coupling_list.append(
            Coupling(
                index_list=tuple(
                    group_spec.key_list.index(key) for key in coupling.key_list
                ),
                edge_list=coupling.edge_list,
                coefficient=cross_regularization.coefficient,
                flux_scales=cross_regularization.flux_scales_from(
                    total=len(coupling.key_list), xp=xp
                ),
            )
        )

    return InversionJointGroupCoupled(
        curvature_matrix=group.curvature_matrix,
        data_vector=group.data_vector,
        regularization_matrix=group.regularization_matrix,
        linear_obj_list=group.linear_obj_list,
        coupling_list=coupling_list,
        settings=group.settings,
        dataset_index_list=list(group_spec.key_index_list_list),
        xp=xp,
    )
