"""
An inversion evaluated on the JAX path outside `jax.jit`, as `Analysis.fit_for_visualization` does on every quick
update, compiles its programs on the first evaluation only.

The compiles are counted rather than timed. A `jax.lax` loop whose body is defined inside another function is a new
function on every call, so JAX compiles it again on every call (see `autoarray.util.lazy_jit`).
"""

import importlib.util
import logging

import numpy as np
import pytest

import autoarray as aa

from autoarray import fixtures
from autoarray.inversion.inversion.dataset_interface import DatasetInterface

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="requires jax (installed via the [optional] extras; absent on the NumPy-only matrix env)",
)


class _CompileHandler(logging.Handler):
    """Collects the name of every program JAX compiles, from the messages of `jax_log_compiles`."""

    def __init__(self):
        super().__init__()
        self.names = []

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("Finished XLA compilation of "):
            self.names.append(message.split()[4])


@pytest.fixture(name="compiles")
def make_compiles():
    import jax

    jax.config.update("jax_enable_x64", True)

    handler = _CompileHandler()
    logger = logging.getLogger("jax")
    logger.addHandler(handler)

    with jax.log_compiles():
        yield handler.names

    logger.removeHandler(handler)


def _dataset(data):
    dataset = fixtures.make_masked_imaging_7x7()

    return DatasetInterface(
        data=aa.Array2D(values=data, mask=dataset.mask),
        noise_map=dataset.noise_map,
        grids=dataset.grids,
        psf=dataset.psf,
    )


def _reconstruction(mesh_name, solver, seed):
    """The positive-only reconstruction of data and a source-plane mesh grid which change with the seed."""
    import jax.numpy as jnp

    rng = np.random.default_rng(seed)

    data_grid = fixtures.make_grid_2d_sub_2_7x7()

    if mesh_name == "Delaunay":
        axis = np.linspace(-1.6, 1.6, 5)
        lattice = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)
        lattice = lattice.reshape(-1, 2) + rng.normal(0.0, 0.05, (25, 2))

        mesh = aa.mesh.Delaunay(pixels=25)
        mesh_grid = aa.Grid2DIrregular(values=jnp.asarray(lattice))
        regularization = aa.reg.ConstantSplit(1.0)
    else:
        mesh = getattr(aa.mesh, mesh_name)(shape=(5, 5))
        mesh_grid = None
        regularization = aa.reg.Constant(1.0)

    interpolator = mesh.interpolator_from(
        source_plane_data_grid=data_grid,
        source_plane_mesh_grid=mesh_grid,
        xp=jnp,
    )

    inversion = aa.Inversion(
        dataset=_dataset(data=rng.normal(0.0, 0.3, size=9)),
        linear_obj_list=[
            aa.Mapper(interpolator=interpolator, regularization=regularization, xp=jnp)
        ],
        settings=aa.Settings(
            use_positive_only_solver=True, positive_only_solver=solver
        ),
        xp=jnp,
    )

    return np.asarray(inversion.reconstruction)


@pytest.mark.parametrize("solver", ["pdip", "certified"])
@pytest.mark.parametrize(
    "mesh_name", ["RectangularUniform", "RectangularRTUAdaptDensity", "Delaunay"]
)
def test__eager_reconstruction__second_evaluation_compiles_nothing(
    mesh_name, solver, compiles
):
    first = _reconstruction(mesh_name=mesh_name, solver=solver, seed=1)

    compiles.clear()

    second = _reconstruction(mesh_name=mesh_name, solver=solver, seed=2)

    assert compiles == []
    assert not np.allclose(first, second)


def test__certified_fallback__second_eager_solve_compiles_nothing(compiles):
    """With no passes allowed the search never certifies, so the solution is that of the PDIP fallback."""
    import jax.numpy as jnp

    from autoarray.util.jax_active_set import solve_certified_with_fallback
    from autoarray.util.jax_nnls import solve_nnls_primal

    def solve(seed):
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(24, 8))
        Q, q = jnp.asarray(A.T @ A), jnp.asarray(A.T @ rng.normal(size=24))
        x, certified, _ = solve_certified_with_fallback(
            Q, q, pdip_fn=lambda: solve_nnls_primal(Q, q), pass_budget=0
        )
        assert not certified
        np.testing.assert_array_equal(x, solve_nnls_primal(Q, q))

    solve(seed=1)
    compiles.clear()
    solve(seed=2)

    assert compiles == []
