import warnings

import pytest

from autoarray.structures.triangles.shape import Point, Polygon, Triangle, Square
import numpy as np


@pytest.mark.parametrize(
    "centroid, is_inside",
    [
        ((0.5, 0.5), True),
        ((0.0, 0.0), True),
        ((1.0, 0.0), True),
        ((0.0, 1.0), True),
        ((0.0, 2.0), False),
        ((2.0, 0.0), False),
        ((2.0, 2.0), False),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        Triangle(
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
        ),
        Polygon(
            [
                (0.0, 0.0),
                (1.0, 0.0),
                (0.0, 1.0),
            ]
        ),
    ],
)
def test_triangle(centroid, is_inside, shape):
    assert shape.mask(
        np.array(
            [3 * [centroid]],
        )
    ) == np.array([is_inside])


@pytest.mark.parametrize(
    "centroid, is_inside",
    [
        ((0.5, 0.5), True),
        ((0.0, 0.0), True),
        ((1.0, 0.0), True),
        ((0.0, 1.0), True),
        ((1.0, 1.0), True),
        ((0.0, 2.0), False),
        ((2.0, 0.0), False),
        ((2.0, 2.0), False),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        Polygon(
            [
                (0.0, 0.0),
                (1.0, 0.0),
                (1.0, 1.0),
                (0.0, 1.0),
            ]
        ),
        Square(
            top=0.0,
            bottom=1.0,
            left=0.0,
            right=1.0,
        ),
    ],
)
def test_square(centroid, is_inside, shape):
    assert shape.mask(
        np.array(
            [3 * [centroid]],
        )
    ) == np.array([is_inside])


def test__zero_area_triangle_contains_nothing():
    # The point is on every one of these lines, and the last is a single vertex.
    triangles = np.array(
        [
            [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
            [(1.0, -1.0), (1.0, 0.0), (1.0, 3.0)],
            [(1.0, 0.0), (1.0, 0.0), (1.0, 0.0)],
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mask = Point(1.0, 0.0).mask(triangles)

    assert not mask.any()
