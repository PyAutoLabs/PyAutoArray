"""
A `jax.jit` decorator for module-level functions which does not import JAX until the function is first called.
"""

from functools import lru_cache, wraps
from typing import Callable, Tuple


def lazy_jit(static_argnames: Tuple[str, ...] = ()) -> Callable:
    """
    Decorate a module-level function which runs a `jax.lax` loop so that calling it outside `jax.jit` compiles it once
    per input shape, instead of on every call.

    JAX finds the compiled program of a `lax` loop through the identity of its body function. A body defined inside
    another function, which reads arrays from the enclosing scope, is a new object on every call, so a loop which is run
    eagerly (e.g. by `Analysis.fit_for_visualization`) is compiled again each time. Under this decorator the program is
    found through the identity of the decorated function instead, so the loop may be written with such a body.

    - Every array the loop reads must be an argument. The cache then holds one compiled program per combination of input
      shapes, dtypes and static arguments, and no array.
    - `inline=True` means that inside another `jax.jit` the operations are lowered directly into the outer program, as if
      the function were not decorated: a jitted likelihood is unchanged, and nothing is compiled for it separately.
    - `static_argnames` are the names of arguments whose values must be known when tracing. They must be hashable. A
      module constant which the function depends on belongs here too, because the cache does not see it change.
    """

    def decorator(func):
        @lru_cache(maxsize=None)
        def jitted():
            import jax

            return jax.jit(func, static_argnames=static_argnames, inline=True)

        @wraps(func)
        def wrapper(*args, **kwargs):
            return jitted()(*args, **kwargs)

        return wrapper

    return decorator
