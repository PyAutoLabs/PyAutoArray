import numpy as np
from typing import List, Optional, Tuple

from autonerves import cached_property

from autoarray import exc
from autoarray.inversion.inversion import inversion_util
from autoarray.inversion.inversion.abstract import AbstractInversion
from autoarray.inversion.linear_obj.func_list import AbstractLinearObjFuncList
from autoarray.inversion.linear_obj.linear_obj import LinearObj
from autoarray.inversion.mappers.abstract import Mapper
from autoarray.settings import Settings


class InversionJointGroup(AbstractInversion):
    has_kernel_covariance_route = False

    def __init__(
        self,
        curvature_matrix: np.ndarray,
        data_vector: np.ndarray,
        regularization_matrix: np.ndarray,
        linear_obj_list: List[LinearObj],
        settings: Settings = None,
        xp=np,
        regularization_row_sums: Optional[np.ndarray] = None,
    ):
        """
        The linear system of one connected group of a joint inversion: datasets which share linear parameters and are
        therefore solved together.

        The matrices are already combined over the group's datasets, so this class only supplies them. Everything
        derived from them (the reconstruction, with or without the positive-only solver and edge zeroing, the
        regularization term and both log determinants) is inherited from `AbstractInversion`, and is therefore the
        same computation as for a single dataset.

        There is no `dataset`, because the system describes several.

        Parameters
        ----------
        curvature_matrix
            The combined curvature matrix `F` of the group.
        data_vector
            The combined data vector `D` of the group.
        regularization_matrix
            The regularization matrix `H` of the group, from its representative linear objects.
        linear_obj_list
            The representative linear object of every key of the group, in the order of the group's parameters.
        settings
            The settings controlling how the system is solved.
        xp
            The array module to use (`numpy` by default; pass `jax.numpy` for JAX support).
        regularization_row_sums
            The analytic row sums of `regularization_matrix`. By default they are computed from the representative
            linear objects; a `JointGroupBatch` passes those of each of its groups.
        """
        super().__init__(
            dataset=None, linear_obj_list=linear_obj_list, settings=settings, xp=xp
        )

        self._curvature_matrix = curvature_matrix
        self._data_vector = data_vector
        self._regularization_matrix = regularization_matrix
        self._regularization_row_sums = regularization_row_sums

    @property
    def curvature_matrix(self) -> np.ndarray:
        return self._curvature_matrix

    @property
    def data_vector(self) -> np.ndarray:
        return self._data_vector

    @property
    def regularization_matrix(self) -> np.ndarray:
        return self._regularization_matrix

    @cached_property
    def regularization_row_sums(self) -> Optional[np.ndarray]:
        if self._regularization_row_sums is not None:
            return self._regularization_row_sums

        return super().regularization_row_sums

    @cached_property
    def zeroed_ids_to_keep(self) -> np.ndarray:
        """
        The indices of the parameters the positive-only solver solves for: all except the zeroed (edge) pixels of the
        representative mappers.

        The inherited version assumes every mapper comes after every other linear object. That need not hold for a
        group, whose parameters are in the order their keys first appear (e.g. a light profile present only in the
        second dataset comes after the shared mapper), so the indices are built from each mapper's actual range. For
        the usual order both give the same indices.

        The indices depend only on the meshes, so they are NumPy integers on either backend.
        """
        keep = np.ones(int(self.total_params), dtype=bool)

        for mapper, param_range in zip(
            self.cls_list_from(cls=Mapper), self.param_range_list_from(cls=Mapper)
        ):
            keep[param_range[0] + np.asarray(mapper.zeroed_pixels, dtype=int)] = False

        return np.nonzero(keep)[0]

    @property
    def batch_signature(self) -> Tuple:
        """
        The static structure which decides how this group is solved. Groups with equal signatures run exactly the same
        computation on different matrices, so they can be solved as one batch.
        """
        return tuple(
            (
                int(linear_obj.params),
                isinstance(linear_obj, Mapper),
                isinstance(linear_obj, AbstractLinearObjFuncList),
                linear_obj.regularization is not None,
                bool(
                    getattr(linear_obj.regularization, "has_constant_null_mode", False)
                ),
                bool(getattr(linear_obj.regularization, "has_exact_row_sums", False)),
                (
                    tuple(int(pixel) for pixel in linear_obj.zeroed_pixels)
                    if isinstance(linear_obj, Mapper)
                    else ()
                ),
            )
            for linear_obj in self.linear_obj_list
        )


class JointGroupBatch:
    def __init__(self, group_list: List[InversionJointGroup]):
        """
        Solves groups of identical structure in one `jax.vmap`, rather than one after the other.

        Parameters
        ----------
        group_list
            The groups, which must all have the same `batch_signature` and `settings`.
        """
        self.group_list = group_list

    @cached_property
    def solution(self) -> Tuple:
        """
        The reconstruction, regularization term, log determinant of `F + H` and log determinant of `H` of every group,
        each with the group as its first axis.
        """
        import jax
        import jax.numpy as jnp

        template = self.group_list[0]

        def solution_from(
            curvature_matrix, data_vector, regularization_matrix, row_sums
        ):
            group = InversionJointGroup(
                curvature_matrix=curvature_matrix,
                data_vector=data_vector,
                regularization_matrix=regularization_matrix,
                linear_obj_list=template.linear_obj_list,
                settings=template.settings,
                xp=jnp,
                regularization_row_sums=row_sums,
            )

            return (
                group.reconstruction,
                jnp.asarray(group.regularization_term),
                jnp.asarray(group.log_det_curvature_reg_matrix_term),
                jnp.asarray(group.log_det_regularization_matrix_term),
            )

        return jax.vmap(solution_from)(
            jnp.stack([group.curvature_matrix for group in self.group_list]),
            jnp.stack([group.data_vector for group in self.group_list]),
            jnp.stack([group.regularization_matrix for group in self.group_list]),
            # The row sums differ between groups (e.g. by their zeroth-order terms), so they are mapped over too. All
            # groups have them or none do, because they share a `batch_signature`.
            (
                None
                if template.regularization_row_sums is None
                else jnp.stack(
                    [group.regularization_row_sums for group in self.group_list]
                )
            ),
        )


class InversionJointGroupBatched(InversionJointGroup):
    def __init__(self, group: InversionJointGroup, batch: JointGroupBatch, index: int):
        """
        A group whose solution and evidence terms are read from a `JointGroupBatch`.

        Parameters
        ----------
        group
            The group, with its matrices already combined.
        batch
            The batch which solves this group together with others of the same structure.
        index
            The position of this group in the batch.
        """
        super().__init__(
            curvature_matrix=group.curvature_matrix,
            data_vector=group.data_vector,
            regularization_matrix=group.regularization_matrix,
            linear_obj_list=group.linear_obj_list,
            settings=group.settings,
            xp=group._xp,
        )

        self._batch = batch
        self._batch_index = index

    @property
    def reconstruction(self) -> np.ndarray:
        return self._batch.solution[0][self._batch_index]

    @property
    def regularization_term(self) -> float:
        return self._batch.solution[1][self._batch_index]

    @property
    def log_det_curvature_reg_matrix_term(self) -> float:
        return self._batch.solution[2][self._batch_index]

    @property
    def log_det_regularization_matrix_term(self) -> float:
        return self._batch.solution[3][self._batch_index]


def group_batched_list_from(
    group_list: List[InversionJointGroup],
) -> List[InversionJointGroup]:
    """
    Replace every set of two or more groups of identical structure with groups which are solved in one `jax.vmap`.
    Groups with no match are returned unchanged, and the order is preserved.

    The opt-in `"cho_solve"` and `"slogdet"` settings read values from each group's own regularization rather than from
    its matrices, which a batch cannot represent, so with either of them the groups are returned unchanged.

    Parameters
    ----------
    group_list
        The JAX groups of the joint inversion, which share one `settings`.
    """
    settings = group_list[0].settings

    if (
        settings.regularization_term_method == "cho_solve"
        or settings.log_det_method == "slogdet"
    ):
        return group_list

    index_list_dict = {}

    for index, group in enumerate(group_list):
        index_list_dict.setdefault(group.batch_signature, []).append(index)

    group_list = list(group_list)

    for index_list in index_list_dict.values():
        if len(index_list) < 2:
            continue

        batch = JointGroupBatch(group_list=[group_list[index] for index in index_list])

        for batch_index, index in enumerate(index_list):
            group_list[index] = InversionJointGroupBatched(
                group=group_list[index], batch=batch, index=batch_index
            )

    return group_list


def param_index_list_from(
    group_spec, inversion_list: List[AbstractInversion]
) -> List[Tuple[int, ...]]:
    """
    The index map of every dataset in a group: entry `j` is the index, in the group's parameters, of the dataset's
    linear parameter `j`.

    The maps are Python integers which depend only on the number of parameters of each linear object, never on a
    parameter's value, so they are static under `jax.jit`.

    Parameters
    ----------
    group_spec
        The `JointGroupSpec` describing which keys and datasets are in the group.
    inversion_list
        The inversion of every dataset of the joint inversion.
    """
    start_list = []
    total = 0

    for key_index in range(len(group_spec.key_list)):
        start_list.append(total)
        total += int(group_spec.linear_obj_from(key_index, inversion_list).params)

    return [
        tuple(
            start_list[key_index] + param
            for linear_obj, key_index in zip(
                inversion_list[inversion_index].linear_obj_list, key_index_list
            )
            for param in range(int(linear_obj.params))
        )
        for inversion_index, key_index_list in zip(
            group_spec.inversion_index_list, group_spec.key_index_list_list
        )
    ]


def _is_above_added_value(diag: np.ndarray, settings: Settings) -> np.ndarray:
    """
    Whether the data contribute to the diagonal entries of the parameters without regularization of a curvature matrix,
    as opposed to only the value of `inversion_util.no_regularization_diag_value_from` which was added to them all.
    """
    value = settings.no_regularization_add_to_curvature_diag_value

    if value is not None:
        return diag - value != 0.0

    # The value is a fraction of the largest entry before the addition.
    fraction = settings.no_regularization_add_to_curvature_diag_fraction

    if fraction == 0.0:
        return diag != 0.0

    value = np.max(diag) * fraction / (1.0 + fraction)

    return (np.max(diag) > inversion_util.NO_REGULARIZATION_DIAG_VALUE_WITHOUT_DATA) & (
        diag > value * (1.0 + 1.0e-12)
    )


def _check_keys_constrained(
    group_spec,
    inversion_list: List[AbstractInversion],
    param_index_list: List[Tuple[int, ...]],
    total_params: int,
):
    """
    Raise if the data of every dataset leave a key entirely unconstrained, meaning its block of the curvature matrix is
    zero. Its parameters would make `F + H` singular, or be set by the regularization alone.

    The check reads values, so it only runs on NumPy: inside `jax.jit` there are no values to read.
    """
    constrained = np.zeros(total_params, dtype=bool)

    for inversion_index, param_index in zip(
        group_spec.inversion_index_list, param_index_list
    ):
        inversion = inversion_list[inversion_index]

        diag = np.array(np.diag(inversion.curvature_matrix))
        is_constrained = diag != 0.0

        index = inversion.no_regularization_index_list

        if len(index) > 0:
            is_constrained[index] = _is_above_added_value(
                diag=diag[index], settings=inversion.settings
            )

        constrained[np.asarray(param_index)] |= is_constrained

    start = 0

    for key_index, key in enumerate(group_spec.key_list):
        params = int(group_spec.linear_obj_from(key_index, inversion_list).params)

        if not np.any(constrained[start : start + params]):
            raise exc.InversionException(
                f"The linear object with key {key!r} of a joint inversion is not constrained by any dataset: its "
                f"block of the curvature matrix is zero for every inversion that contains it (indices "
                f"{group_spec.inversion_index_list_from(key_index)}). Remove the linear object, or check that it "
                f"overlaps the mask of one of those datasets."
            )

        start += params


def group_inversion_summed_from(
    group_spec,
    inversion_list: List[AbstractInversion],
    flux_scale_list: Optional[List[float]],
    settings: Settings,
    xp=np,
) -> InversionJointGroup:
    """
    Combine the inversions of one group into a single linear system.

    With `P_i` the map from dataset `i`'s parameters to the group's and `f_i` its flux scale:

    F = sum_i f_i^2 P_i F_i P_i^T,   D = sum_i f_i P_i D_i

    Parameters with the same key are therefore added together and others sit side by side. If every dataset has the same
    keys in the same order the maps are the identity, and the matrices are simply summed. `H` is the block diagonal of
    the representative linear objects' regularization matrices. It is not summed: that would multiply the
    regularization coefficient by the number of datasets.

    Every inversion adds a small value to the diagonal of its curvature matrix for parameters without regularization
    (`inversion_util.no_regularization_diag_value_from`). It is a fraction of the diagonal of that dataset, so the
    values are summed like the matrices are, and those of a dataset with small values are not set by another in other
    units. If the settings have a fixed value instead, the combined matrix carries it once, as a single inversion of
    all the data would, rather than once per dataset.

    Parameters
    ----------
    group_spec
        The `JointGroupSpec` describing which keys and datasets are in the group.
    inversion_list
        The inversion of every dataset of the joint inversion, of which only `curvature_matrix` and `data_vector` are
        used.
    flux_scale_list
        The flux scale of every dataset, or `None` if they are all one.
    settings
        The settings the combined system is solved with.
    xp
        The array module to use (`numpy` by default; pass `jax.numpy` for JAX support).
    """
    linear_obj_list = [
        group_spec.linear_obj_from(key_index, inversion_list)
        for key_index in range(len(group_spec.key_list))
    ]

    total_params = sum(int(linear_obj.params) for linear_obj in linear_obj_list)

    param_index_list = param_index_list_from(
        group_spec=group_spec, inversion_list=inversion_list
    )

    if xp is np:
        _check_keys_constrained(
            group_spec=group_spec,
            inversion_list=inversion_list,
            param_index_list=param_index_list,
            total_params=total_params,
        )

    identity = tuple(range(total_params))

    curvature_matrix = None
    data_vector = None
    # Whether `curvature_matrix` is an array of this function, and not one cached by an inversion.
    owned = False

    # The fixed values the sum below accumulates on each parameter, in units of the parameter's diagonal entry.
    floor_dict = {}

    for inversion_index, param_index in zip(
        group_spec.inversion_index_list, param_index_list
    ):
        inversion = inversion_list[inversion_index]

        # A NumPy-only inversion (e.g. numba) may be a child of a JAX joint inversion.
        curvature_matrix_i = xp.asarray(inversion.curvature_matrix)
        data_vector_i = xp.asarray(inversion.data_vector)
        # Zero if the inversion added a fraction, which stays.
        floor = inversion.settings.no_regularization_add_to_curvature_diag_value or 0.0

        if flux_scale_list is not None:
            flux_scale = flux_scale_list[inversion_index]

            curvature_matrix_i = flux_scale**2.0 * curvature_matrix_i
            data_vector_i = flux_scale * data_vector_i
            floor = flux_scale**2.0 * floor

        for index in inversion.no_regularization_index_list:
            floor_dict.setdefault(param_index[index], []).append(floor)

        if param_index != identity:
            index = np.asarray(param_index)

            if xp is np:
                # In place, because a matrix of all parameters for every dataset would take longer than the sums.
                if not owned:
                    summed = np.zeros(
                        (total_params, total_params), dtype=curvature_matrix_i.dtype
                    )
                    if curvature_matrix is not None:
                        summed += curvature_matrix
                        data_vector = np.array(data_vector)
                    else:
                        data_vector = np.zeros(total_params, dtype=data_vector_i.dtype)
                    curvature_matrix = summed
                    owned = True

                _add_block(curvature_matrix, index=index, block=curvature_matrix_i)
                data_vector[index] += data_vector_i

                continue

            curvature_matrix_full = (
                xp.zeros((total_params, total_params), dtype=curvature_matrix_i.dtype)
                .at[np.ix_(index, index)]
                .set(curvature_matrix_i)
            )
            data_vector_full = (
                xp.zeros(total_params, dtype=data_vector_i.dtype)
                .at[index]
                .set(data_vector_i)
            )

            curvature_matrix_i = curvature_matrix_full
            data_vector_i = data_vector_full

        if curvature_matrix is None:
            curvature_matrix = curvature_matrix_i
            data_vector = data_vector_i
        else:
            curvature_matrix = xp.add(curvature_matrix, curvature_matrix_i)
            data_vector = xp.add(data_vector, data_vector_i)
            owned = True

    # By default the value is that of the datasets.
    floor = next(
        (
            value
            for value in (
                settings.no_regularization_add_to_curvature_diag_value,
                *(
                    inversion_list[index].settings.no_regularization_add_to_curvature_diag_value
                    for index in group_spec.inversion_index_list
                ),
            )
            if value is not None
        ),
        None,
    )

    # A parameter in one dataset with no flux scale already has the floor exactly once, so nothing is added.
    if (
        floor is not None
        and floor_dict
        and (
            flux_scale_list is not None
            or any(floor_list != [floor] for floor_list in floor_dict.values())
        )
    ):
        index = np.asarray(list(floor_dict))
        excess = xp.asarray([floor - sum(values) for values in floor_dict.values()])

        if xp is np:
            if not owned:
                curvature_matrix = np.array(curvature_matrix)
            curvature_matrix[index, index] += excess
        else:
            curvature_matrix = curvature_matrix.at[index, index].add(excess)

    return InversionJointGroup(
        curvature_matrix=curvature_matrix,
        data_vector=data_vector,
        regularization_matrix=_regularization_matrix_from(
            linear_obj_list=linear_obj_list, xp=xp
        ),
        linear_obj_list=linear_obj_list,
        settings=settings,
        xp=xp,
    )


def _add_block(matrix: np.ndarray, index: np.ndarray, block: np.ndarray):
    """
    NumPy only: add `block` to the rows and columns `index` of `matrix`, in place.

    The indexes are consecutive for every linear object, and slices are faster to add to than arrays of indexes.
    """
    starts = np.concatenate(
        [[0], np.flatnonzero(np.diff(index) != 1) + 1, [len(index)]]
    )
    runs = [
        (slice(start, stop), slice(int(index[start]), int(index[start]) + stop - start))
        for start, stop in zip(starts[:-1], starts[1:])
        if stop > start
    ]

    for source_0, target_0 in runs:
        for source_1, target_1 in runs:
            matrix[target_0, target_1] += block[source_0, source_1]


def _regularization_matrix_from(linear_obj_list: List[LinearObj], xp=np) -> np.ndarray:
    """
    The block diagonal of every linear object's regularization matrix.
    """
    if xp is np:
        from scipy.linalg import block_diag
    else:
        from jax.scipy.linalg import block_diag

    return block_diag(
        *[linear_obj.regularization_matrix for linear_obj in linear_obj_list]
    )
