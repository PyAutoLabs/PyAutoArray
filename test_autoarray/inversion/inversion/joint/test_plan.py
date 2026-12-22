import pytest

import autoarray as aa
from autoarray import exc
from autoarray.inversion.inversion.joint import plan as joint_plan


def test__groups__are_the_connected_datasets():
    plan = aa.JointSolvePlan(
        key_list_list=[["a", "g"], ["r"], ["g"], ["b", "r"], ["z"]],
        representative_index_dict={"a": 0, "g": 2, "r": 1, "b": 3, "z": 4},
    )

    assert [group.inversion_index_list for group in plan.group_list] == [
        (0, 2),
        (1, 3),
        (4,),
    ]
    assert [group.key_list for group in plan.group_list] == [
        ("a", "g"),
        ("r", "b"),
        ("z",),
    ]
    assert [group.key_index_list_list for group in plan.group_list] == [
        ((0, 1), (1,)),
        ((0,), (1, 0)),
        ((0,),),
    ]
    assert [group.representative_index_list for group in plan.group_list] == [
        (0, 2),
        (1, 3),
        (4,),
    ]
    assert [route.name for route in plan.route_list] == ["independent"] * 3


def test__groups__a_dataset_can_join_earlier_groups():
    plan = aa.JointSolvePlan(
        key_list_list=[["g"], ["r"], ["g", "r"]],
        representative_index_dict={"g": 0, "r": 1},
    )

    assert [group.inversion_index_list for group in plan.group_list] == [(0, 1, 2)]
    assert [route.name for route in plan.route_list] == ["summed"]


@pytest.mark.parametrize(
    "key_list_list, representative_index_dict, match",
    [
        ([], {}, "at least one dataset"),
        ([["a"], []], {"a": 0}, "Dataset 1 .* has no keys"),
        ([["a", "a"]], {"a": 0}, "more than once"),
        ([["a"]], {}, "'a' .* no entry"),
        ([["a"], ["b"]], {"a": 1, "b": 1}, "'a' .* does not contain"),
        ([["a"]], {"a": 3}, "'a' .* does not contain"),
        ([["a"]], {"a": -1}, "'a' .* does not contain"),
    ],
)
def test__keys_which_are_not_a_plan_raise(
    key_list_list, representative_index_dict, match
):
    with pytest.raises(exc.InversionException, match=match.replace(" ", r"\s")):
        aa.JointSolvePlan(
            key_list_list=key_list_list,
            representative_index_dict=representative_index_dict,
        )


def test__coupling__groups_and_routes(monkeypatch):
    """
    Datasets whose keys are coupled are one group. A route is a class, added with no change to the plan.
    """
    monkeypatch.setattr(
        joint_plan, "_JOINT_ROUTE_LIST", list(joint_plan._JOINT_ROUTE_LIST)
    )

    kwargs = dict(
        key_list_list=[["g"], ["r"], ["i"]],
        representative_index_dict={"g": 0, "r": 1, "i": 2},
        coupling_list=[aa.JointCoupling(["g", "r"])],
    )

    plan = aa.JointSolvePlan(**kwargs)

    assert [group.inversion_index_list for group in plan.group_list] == [(0, 1), (2,)]
    assert [group.coupling_index_list for group in plan.group_list] == [(0,), ()]
    assert [route.name for route in plan.route_list] == ["coupled_dense", "independent"]

    class Coupled(joint_plan.JointRoute):
        name = "coupled"

        @staticmethod
        def applies_to(group_spec):
            return len(group_spec.coupling_list) > 0

    joint_plan._JOINT_ROUTE_LIST.pop()

    with pytest.raises(exc.InversionException, match="No joint inversion route"):
        aa.JointSolvePlan(**kwargs)

    joint_plan.register_joint_route(Coupled())

    plan = aa.JointSolvePlan(**kwargs)

    assert [route.name for route in plan.route_list] == ["coupled", "independent"]

    with pytest.raises(exc.InversionException, match="already registered"):
        joint_plan.register_joint_route(Coupled())


def test__coupling__unknown_key_raises():
    with pytest.raises(exc.InversionException, match="'z'"):
        aa.JointSolvePlan(
            key_list_list=[["g"]],
            representative_index_dict={"g": 0},
            coupling_list=[aa.JointCoupling(["g", "z"])],
        )
