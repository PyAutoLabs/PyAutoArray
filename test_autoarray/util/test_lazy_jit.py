import importlib
import importlib.util
import sys

import numpy as np
import pytest

from autoarray.util.lazy_jit import lazy_jit

requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="requires jax (installed via the [optional] extras; absent on the NumPy-only matrix env)",
)


def test__decorating_a_function_does_not_import_jax(monkeypatch):
    monkeypatch.setitem(sys.modules, "jax", None)

    module = importlib.reload(importlib.import_module("autoarray.util.lazy_jit"))

    @module.lazy_jit(static_argnames=("n",))
    def func(x, n):
        return n * x

    assert func.__name__ == "func"

    with pytest.raises(ImportError):
        func(1.0, n=2)


@requires_jax
def test__traced_once_per_shape_and_static_argument():
    traces = []

    @lazy_jit(static_argnames=("n",))
    def func(x, n):
        traces.append((x.shape, n))
        return n * x

    for value in (1.0, 2.0):
        np.testing.assert_array_equal(
            func(np.full(3, value), n=2), np.full(3, 2 * value)
        )

    assert traces == [((3,), 2)]

    func(np.ones(3), n=4)
    func(np.ones(5), n=4)

    assert traces == [((3,), 2), ((3,), 4), ((5,), 4)]


@requires_jax
def test__inside_jit__program_is_that_of_the_undecorated_function():
    """No nested call reaches XLA, so the decorator does not change the program of a jitted likelihood."""
    import jax
    import jax.numpy as jnp

    def loop(x, scale):
        return jax.lax.while_loop(
            lambda carry: jnp.any(carry < 10.0), lambda carry: carry + scale, x
        )

    def program_from(func, transform):
        def outer(x, scale):
            return transform(func)(2.0 * x, scale) + 1.0

        return jax.jit(outer).lower(jnp.arange(3.0), jnp.ones(3)).as_text()

    for transform in (lambda func: func, jax.vmap):
        program = program_from(loop, transform)

        assert "while" in program
        assert program_from(lazy_jit()(loop), transform) == program
