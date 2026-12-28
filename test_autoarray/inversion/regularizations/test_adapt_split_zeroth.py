import copy

import numpy as np
import pytest

import autoarray as aa


@pytest.fixture(name="mapper")
def make_mapper(delaunay_mapper_9_3x3):
    """The mapper with an adapt image which is not uniform, without which every signal is 1 and the zeroth leg is 0."""
    mapper = copy.copy(delaunay_mapper_9_3x3)
    mapper.interpolator = copy.copy(mapper.interpolator)
    mapper.interpolator.adapt_data = aa.Array2D.no_mask(
        values=np.linspace(0.1, 1.0, 9), shape_native=(3, 3), pixel_scales=0.1
    )
    return mapper


def test__regularization_matrix_from(mapper):
    reg = aa.reg.AdaptSplit(
        inner_coefficient=1.0, outer_coefficient=2.0, signal_scale=1.0
    )

    regularization_matrix_adaptive = reg.regularization_matrix_from(linear_obj=mapper)

    reg = aa.reg.BrightnessZeroth(coefficient=3.0, signal_scale=2.0)

    regularization_matrix_zeroth = reg.regularization_matrix_from(linear_obj=mapper)

    regularization_matrix = (
        regularization_matrix_adaptive + regularization_matrix_zeroth
    )

    reg = aa.reg.AdaptSplitZeroth(
        inner_coefficient=1.0,
        outer_coefficient=2.0,
        signal_scale=1.0,
        zeroth_coefficient=3.0,
        zeroth_signal_scale=2.0,
    )

    regularization_matrix_both = reg.regularization_matrix_from(linear_obj=mapper)

    assert (regularization_matrix_both == regularization_matrix).all()
