from dataclasses import dataclass

import numpy as np
from typing import Dict, Hashable, List, Optional, Tuple

from autoarray import exc
from autoarray.inversion.inversion.abstract import AbstractInversion
from autoarray.inversion.inversion.joint.group import InversionJointGroup
from autoarray.inversion.inversion.joint.group import group_batched_list_from
from autoarray.inversion.inversion.joint.group import group_inversion_summed_from
from autoarray.inversion.linear_obj.linear_obj import LinearObj
from autoarray.inversion.mappers.abstract import Mapper
from autoarray.settings import Settings


@dataclass(frozen=True)
class JointGroupSpec:
    """
    The static description of one connected group of a joint inversion, holding only keys and integers.

    Attributes
    ----------
    key_list
        The keys of the group's linear objects, in the order of the group's parameters.
    inversion_index_list
        The index of every inversion (dataset) in the group.
    key_index_list_list
        For every inversion in the group, the position in `key_list` of each of its linear objects.
    representative_index_list
        For every key, the index of the inversion whose linear object supplies its regularization.
    total_groups
        The number of groups in the joint inversion.
    cross_regularization_list
        The cross regularizations which couple keys of this group.
    """

    key_list: Tuple[Hashable, ...]
    inversion_index_list: Tuple[int, ...]
    key_index_list_list: Tuple[Tuple[int, ...], ...]
    representative_index_list: Tuple[int, ...]
    total_groups: int
    cross_regularization_list: Tuple = ()

    def inversion_index_list_from(self, key_index: int) -> List[int]:
        """
        The index of every inversion which contains the key at position `key_index` of `key_list`.
        """
        return [
            inversion_index
            for inversion_index, key_index_list in zip(
                self.inversion_index_list, self.key_index_list_list
            )
            if key_index in key_index_list
        ]

    def linear_obj_from(
        self,
        key_index: int,
        inversion_list: List[AbstractInversion],
        inversion_index: Optional[int] = None,
    ) -> LinearObj:
        """
        The linear object of a key in one inversion, by default the key's representative.
        """
        if inversion_index is None:
            inversion_index = self.representative_index_list[key_index]

        key_index_list = self.key_index_list_list[
            self.inversion_index_list.index(inversion_index)
        ]

        return inversion_list[inversion_index].linear_obj_list[
            key_index_list.index(key_index)
        ]


class JointRoute:
    """
    One way of solving the groups of a joint inversion.

    A new route is a subclass passed to `register_joint_route`; `JointInversion` does not change. The planner gives
    each group the first registered route whose `applies_to` is `True`.
    """

    name: str = None

    @staticmethod
    def applies_to(group_spec: JointGroupSpec) -> bool:
        """
        Whether this route can solve a group, decided from the group's static structure alone.
        """
        raise NotImplementedError

    def group_inversion_from(
        self,
        group_spec: JointGroupSpec,
        inversion_list: List[AbstractInversion],
        flux_scale_list: Optional[List[float]],
        settings: Settings,
        xp=np,
    ) -> InversionJointGroup:
        """
        Combine the inversions of one group into the linear system which is solved for it.
        """
        raise NotImplementedError

    def group_inversion_list_from(
        self, group_spec_list: List[JointGroupSpec], **kwargs
    ) -> List[InversionJointGroup]:
        """
        The linear system of every group which uses this route. Routes which solve groups together override this.
        """
        return [
            self.group_inversion_from(group_spec=group_spec, **kwargs)
            for group_spec in group_spec_list
        ]


class JointRouteSummed(JointRoute):
    """
    A single group with no cross regularization: the curvature matrices and data vectors are combined key by key, and
    one system is solved with the regularization of the representative linear objects.
    """

    name = "summed"

    @staticmethod
    def applies_to(group_spec: JointGroupSpec) -> bool:
        return group_spec.total_groups == 1 and not group_spec.cross_regularization_list

    def group_inversion_from(self, **kwargs) -> InversionJointGroup:
        return group_inversion_summed_from(**kwargs)


class JointRouteIndependent(JointRouteSummed):
    """
    Several groups which are not coupled: each is combined as in the `summed` route and solved on its own, and the
    evidence terms are added. Under JAX, groups of identical structure are solved in one `jax.vmap`.
    """

    name = "independent"

    @staticmethod
    def applies_to(group_spec: JointGroupSpec) -> bool:
        return group_spec.total_groups > 1 and not group_spec.cross_regularization_list

    def group_inversion_list_from(
        self, group_spec_list: List[JointGroupSpec], xp=np, **kwargs
    ) -> List[InversionJointGroup]:
        group_list = super().group_inversion_list_from(
            group_spec_list=group_spec_list, xp=xp, **kwargs
        )

        if xp is np:
            return group_list

        return group_batched_list_from(group_list=group_list)


_JOINT_ROUTE_LIST: List[JointRoute] = []


def register_joint_route(route: JointRoute):
    """
    Add a route, which the planner tries after those already registered.
    """
    if any(route.name == other.name for other in _JOINT_ROUTE_LIST):
        raise exc.InversionException(
            f"A joint inversion route named {route.name!r} is already registered."
        )

    _JOINT_ROUTE_LIST.append(route)


def joint_route_for(group_spec: JointGroupSpec) -> JointRoute:
    """
    The first registered route which can solve a group.
    """
    for route in _JOINT_ROUTE_LIST:
        if route.applies_to(group_spec):
            return route

    raise exc.InversionException(
        f"No joint inversion route can solve the group of inversions {group_spec.inversion_index_list}, which has "
        f"{len(group_spec.cross_regularization_list)} cross regularization(s). The available routes are "
        f"{[route.name for route in _JOINT_ROUTE_LIST]}."
    )


register_joint_route(JointRouteSummed())
register_joint_route(JointRouteIndependent())


class JointSolvePlan:
    def __init__(
        self,
        key_list_list: List[List[Hashable]],
        representative_index_dict: Dict[Hashable, int],
        cross_regularization_list: Optional[List] = None,
    ):
        """
        The static plan of a joint inversion: which linear objects of different datasets are the same, which datasets
        must be solved together, and how.

        Every linear object of every dataset is given a key. Linear objects of different datasets with the same key are
        one object with one set of parameters (e.g. a source reconstructed from many exposures at one wavelength).
        Different keys are different parameters (e.g. the source at two wavelengths). A key may be present in only some
        of the datasets.

        Datasets which share a key, or whose keys are coupled by a cross regularization, must be solved together. The
        plan finds these connected groups and chooses a route for each.

        The plan is built from keys alone, before any inversion exists, and holds only keys and integers. The same plan
        is therefore used for every likelihood evaluation, and under `jax.jit` the route cannot depend on the value of
        a parameter.

        Parameters
        ----------
        key_list_list
            For every dataset, the key of each linear object in its inversion's `linear_obj_list`, in the same order. A
            key is any hashable object and is never interpreted.
        representative_index_dict
            For every key, the index of the dataset whose linear object supplies the regularization matrix, normally
            the reference dataset of its wavelength band.
        cross_regularization_list
            Objects which couple different keys, each with a `key_list`. No route supports them yet, so passing any
            raises an `InversionException`.
        """
        self.key_list_list = tuple(tuple(key_list) for key_list in key_list_list)
        self.representative_index_dict = dict(representative_index_dict)
        self.cross_regularization_list = tuple(cross_regularization_list or ())

        self._check_keys()

        self.group_list = self._group_list_from()
        self.route_list = [joint_route_for(group) for group in self.group_list]

    def _check_keys(self):
        """
        Raise if the keys do not describe a joint inversion.
        """
        if len(self.key_list_list) == 0:
            raise exc.InversionException(
                "A `JointSolvePlan` needs the keys of at least one dataset."
            )

        for index, key_list in enumerate(self.key_list_list):
            if len(key_list) == 0:
                raise exc.InversionException(
                    f"Dataset {index} of a `JointSolvePlan` has no keys."
                )

            if len(set(key_list)) != len(key_list):
                raise exc.InversionException(
                    f"Dataset {index} of a `JointSolvePlan` uses a key more than once: {key_list}. The linear objects "
                    f"of one dataset need different keys."
                )

        for key in self._all_key_list:
            index = self.representative_index_dict.get(key)

            if index is None:
                raise exc.InversionException(
                    f"The key {key!r} of a `JointSolvePlan` has no entry in `representative_index_dict`."
                )

            if (
                not 0 <= index < len(self.key_list_list)
                or key not in self.key_list_list[index]
            ):
                raise exc.InversionException(
                    f"The representative of key {key!r} in a `JointSolvePlan` is dataset {index}, which does not "
                    f"contain that key."
                )

        for cross_regularization in self.cross_regularization_list:
            for key in cross_regularization.key_list:
                if key not in self._all_key_list:
                    raise exc.InversionException(
                        f"A cross regularization of a `JointSolvePlan` couples the key {key!r}, which no dataset "
                        f"contains."
                    )

    @property
    def _all_key_list(self) -> List[Hashable]:
        """
        Every key once, in the order they first appear.
        """
        return list(
            dict.fromkeys(key for key_list in self.key_list_list for key in key_list)
        )

    def _group_list_from(self) -> List[JointGroupSpec]:
        """
        The connected components of the graph whose nodes are datasets, with an edge between two datasets which share a
        key or have keys coupled by a cross regularization. Groups are in the order of their first dataset.
        """
        # Each set of keys belongs to one group. A dataset's keys are merged into every existing set they overlap.
        key_set_list = []

        for key_list in [
            *self.key_list_list,
            *[cross.key_list for cross in self.cross_regularization_list],
        ]:
            key_set = set(key_list)

            for other in [other for other in key_set_list if other & key_set]:
                key_set |= other
                key_set_list.remove(other)

            key_set_list.append(key_set)

        key_set_list.sort(
            key=lambda key_set: min(
                index
                for index, key_list in enumerate(self.key_list_list)
                if key_set & set(key_list)
            )
        )

        group_list = []

        for key_set in key_set_list:
            group_key_list = tuple(key for key in self._all_key_list if key in key_set)

            inversion_index_list = tuple(
                index
                for index, key_list in enumerate(self.key_list_list)
                if key_list[0] in key_set
            )

            group_list.append(
                JointGroupSpec(
                    key_list=group_key_list,
                    inversion_index_list=inversion_index_list,
                    key_index_list_list=tuple(
                        tuple(
                            group_key_list.index(key)
                            for key in self.key_list_list[index]
                        )
                        for index in inversion_index_list
                    ),
                    representative_index_list=tuple(
                        self.representative_index_dict[key] for key in group_key_list
                    ),
                    total_groups=len(key_set_list),
                    cross_regularization_list=tuple(
                        cross
                        for cross in self.cross_regularization_list
                        if set(cross.key_list) & key_set
                    ),
                )
            )

        return group_list

    def validate(self, inversion_list: List[AbstractInversion]):
        """
        Raise if the inversions do not have the structure the plan describes.

        Linear objects with the same key must be the same kind of object with the same number of parameters. Mappers
        with the same key must also share one mesh: the same array in memory, not merely equal values, because meshes
        built separately differ slightly and adding their curvature matrices would be meaningless.

        Only Python structure is compared, so this also runs inside `jax.jit`.

        Parameters
        ----------
        inversion_list
            The inversion of every dataset, in the order of `key_list_list`.
        """
        if len(inversion_list) != len(self.key_list_list):
            raise exc.InversionException(
                f"A joint inversion was given {len(inversion_list)} inversions, but its plan has "
                f"{len(self.key_list_list)} datasets."
            )

        for index, (inversion, key_list) in enumerate(
            zip(inversion_list, self.key_list_list)
        ):
            if len(inversion.linear_obj_list) != len(key_list):
                raise exc.InversionException(
                    f"Inversion {index} of a joint inversion has {len(inversion.linear_obj_list)} linear objects, but "
                    f"its plan has {len(key_list)} keys for it: {key_list}."
                )

        for group in self.group_list:
            for key_index, key in enumerate(group.key_list):
                representative_index = group.representative_index_list[key_index]
                representative = group.linear_obj_from(key_index, inversion_list)

                for inversion_index in group.inversion_index_list_from(key_index):
                    if inversion_index == representative_index:
                        continue

                    mismatch = _linear_obj_mismatch_from(
                        representative,
                        group.linear_obj_from(
                            key_index, inversion_list, inversion_index
                        ),
                    )

                    if mismatch is not None:
                        raise exc.InversionException(
                            f"The linear objects with key {key!r} in inversions {representative_index} and "
                            f"{inversion_index} of a joint inversion cannot share parameters: {mismatch}."
                        )


def _linear_obj_mismatch_from(
    linear_obj_0: LinearObj, linear_obj_1: LinearObj
) -> Optional[str]:
    """
    Why two linear objects cannot share one set of parameters, or `None` if they can.
    """
    if isinstance(linear_obj_0, Mapper) != isinstance(linear_obj_1, Mapper):
        return (
            f"one is a mapper and the other is not ({type(linear_obj_0).__name__} and "
            f"{type(linear_obj_1).__name__})"
        )

    if int(linear_obj_0.params) != int(linear_obj_1.params):
        return (
            f"they have different numbers of parameters ({linear_obj_0.params} and "
            f"{linear_obj_1.params})"
        )

    if (linear_obj_0.regularization is None) != (linear_obj_1.regularization is None):
        return "one has a regularization and the other does not"

    if isinstance(linear_obj_0, Mapper) and not np.array_equal(
        linear_obj_0.zeroed_pixels, linear_obj_1.zeroed_pixels
    ):
        return "their mappers hold different (edge) pixels at zero"

    if isinstance(linear_obj_0, Mapper) and (
        _mesh_array_from(linear_obj_0) is not _mesh_array_from(linear_obj_1)
    ):
        return (
            "their mappers do not use the same source-plane mesh array. Build the mesh once, relocate it once "
            "(`AbstractMesh.relocated_mesh_grid_from`) and pass it to every dataset with `relocate_mesh_grid=False`"
        )

    return None


def _mesh_array_from(mapper: Mapper) -> np.ndarray:
    """
    The array in memory behind a mapper's source-plane mesh grid.
    """
    mesh_grid = mapper.source_plane_mesh_grid

    return getattr(mesh_grid, "array", mesh_grid)
