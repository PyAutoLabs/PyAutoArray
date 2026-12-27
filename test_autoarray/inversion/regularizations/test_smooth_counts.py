"""
`Adapt(smooth_counts=True)`: the signal of a mesh pixel is averaged with a divisor which does not jump when a data
point crosses into another mesh pixel.
"""

import importlib.util
import inspect
import pickle

import numpy as np
import pytest

import autoarray as aa
from autoarray.inversion.mappers import mapper_util

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="jax not installed"
)

ADAPT_CLASSES = [
    aa.reg.Adapt,
    aa.reg.AdaptPower,
    aa.reg.AdaptSplit,
    aa.reg.AdaptSplitPower,
    aa.reg.AdaptSplitZeroth,
    aa.reg.AdaptSplitZerothPower,
]


def _signals(x, smooth_counts, xp=np, signal_scale=1.0):
    """Four data points on a line of three mesh pixels at 0, 1 and 2, with linear interpolation. The first is at `x`."""
    x = xp.array([x, 0.4, 1.5, 1.7])
    left = xp.clip(xp.floor(x), 0, 1).astype(int)
    return mapper_util.adaptive_pixel_signals_from(
        pixels=3,
        pixel_weights=xp.stack([1.0 - (x - left), x - left], axis=1),
        signal_scale=signal_scale,
        pix_indexes_for_sub_slim_index=xp.stack([left, left + 1], axis=1),
        pix_size_for_sub_slim_index=xp.array([2, 2, 2, 2]),
        slim_index_for_sub_slim_index=xp.array([0, 1, 2, 3]),
        adapt_data=xp.array([5.0, 1.0, 2.0, 3.0]),
        smooth_counts=smooth_counts,
        xp=xp,
    )


def _backends(monkeypatch):
    monkeypatch.setattr(mapper_util, "_use_numba", lambda: False)
    yield
    if importlib.util.find_spec("numba") is not None:
        monkeypatch.setattr(mapper_util, "_use_numba", lambda: True)
        yield


def test__signals_are_the_weighted_mean_of_the_adapt_data(monkeypatch):
    # Weights of the four points on pixels 0, 1, 2: (0.8, 0.2, 0), (0.6, 0.4, 0), (0, 0.5, 0.5), (0, 0.3, 0.7).
    mean = np.array(
        [
            (0.8 * 5.0 + 0.6 * 1.0) / 1.4,
            (0.2 * 5.0 + 0.4 * 1.0 + 0.5 * 2.0 + 0.3 * 3.0) / 1.4,
            (0.5 * 2.0 + 0.7 * 3.0) / 1.2,
        ]
    )
    for _ in _backends(monkeypatch):
        assert _signals(0.2, smooth_counts=True) == pytest.approx(
            mean / mean.max(), rel=1e-12
        )


def test__a_data_point_crossing_a_mesh_pixel_steps_only_without_smooth_counts(
    monkeypatch,
):
    for _ in _backends(monkeypatch):
        for smooth_counts, steps in [(False, True), (True, False)]:
            change = np.abs(
                _signals(1.0 + 1e-9, smooth_counts)
                - _signals(1.0 - 1e-9, smooth_counts)
            ).max()
            assert (change > 0.05) if steps else (change < 1e-7)


@requires_jax
def test__jax_matches_numpy_and_has_a_finite_gradient():
    import jax
    import jax.numpy as jnp

    for x in (0.2, 0.9, 1.3):
        numpy_signals = _signals(x, smooth_counts=True, signal_scale=0.7)
        jax_signals = jax.jit(
            lambda x: _signals(x, smooth_counts=True, signal_scale=0.7, xp=jnp)
        )(x)
        assert np.asarray(jax_signals) == pytest.approx(numpy_signals, rel=1e-6)

        gradient = jax.jacfwd(
            lambda x: _signals(x, smooth_counts=True, signal_scale=0.7, xp=jnp)
        )(x)
        assert np.isfinite(np.asarray(gradient)).all()


def test__an_untouched_mesh_pixel_has_no_signal(monkeypatch):
    for _ in _backends(monkeypatch):
        signals = mapper_util.adaptive_pixel_signals_from(
            pixels=3,
            pixel_weights=np.array([[1.0], [1.0]]),
            signal_scale=1.0,
            pix_indexes_for_sub_slim_index=np.array([[0], [1]]),
            pix_size_for_sub_slim_index=np.array([1, 1]),
            slim_index_for_sub_slim_index=np.array([0, 1]),
            adapt_data=np.array([2.0, 1.0]),
            smooth_counts=True,
        )
        assert signals == pytest.approx(np.array([1.0, 0.5, 0.0]))


@pytest.mark.parametrize("cls", ADAPT_CLASSES)
def test__the_option_reaches_the_regularization_matrix(cls, delaunay_mapper_9_3x3):
    default = cls(inner_coefficient=1.0, outer_coefficient=3.0)
    off = cls(inner_coefficient=1.0, outer_coefficient=3.0, smooth_counts=False)
    on = cls(inner_coefficient=1.0, outer_coefficient=3.0, smooth_counts=True)

    matrix = [
        reg.regularization_matrix_from(linear_obj=delaunay_mapper_9_3x3)
        for reg in (default, off, on)
    ]

    assert (matrix[0] == matrix[1]).all()
    assert np.abs(matrix[2] - matrix[0]).max() > 1e-3


def test__the_zeroth_order_term_uses_it_too(delaunay_mapper_9_3x3):
    kwargs = dict(inner_coefficient=1.0, outer_coefficient=3.0, smooth_counts=True)
    both = aa.reg.AdaptSplitZeroth(
        zeroth_coefficient=2.0, zeroth_signal_scale=0.5, **kwargs
    )
    parts = [
        aa.reg.AdaptSplit(**kwargs),
        aa.reg.BrightnessZeroth(coefficient=2.0, signal_scale=0.5, smooth_counts=True),
    ]
    assert both.regularization_matrix_from(delaunay_mapper_9_3x3) == pytest.approx(
        sum(reg.regularization_matrix_from(delaunay_mapper_9_3x3) for reg in parts)
    )


@pytest.mark.parametrize("cls", ADAPT_CLASSES)
def test__a_scheme_which_does_not_use_it_looks_the_same_to_autofit(cls):
    """PyAutoFit hashes the positional arguments of a constructor, and those attributes of an instance."""
    assert "smooth_counts" not in inspect.getfullargspec(cls).args

    off = cls()
    assert not hasattr(off, "smooth_counts")
    assert not hasattr(off, "__identifier_fields__")
    assert not off.uses_smooth_counts

    on = cls(smooth_counts=True)
    assert on.uses_smooth_counts
    assert on.__identifier_fields__[-1] == "smooth_counts"
    assert all(hasattr(on, name) for name in on.__identifier_fields__)
    assert pickle.loads(pickle.dumps(on)).uses_smooth_counts


def test__it_can_be_set_after_the_constructor():
    """`af.Model(al.reg.Adapt, smooth_counts=True)` makes the instance first and sets the attribute afterwards."""
    reg = aa.reg.Adapt()
    reg.smooth_counts = True
    assert reg.uses_smooth_counts
