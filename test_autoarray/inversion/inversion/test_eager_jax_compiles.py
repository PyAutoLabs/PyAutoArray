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


def _inversion(mesh_name, solver, seed, regularization=None):
    """A positive-only inversion of data and a source-plane mesh grid which change with the seed."""
    import jax.numpy as jnp

    rng = np.random.default_rng(seed)

    data_grid = fixtures.make_grid_2d_sub_2_7x7()

    if mesh_name in ("Delaunay", "DelaunayNN"):
        axis = np.linspace(-1.6, 1.6, 5)
        lattice = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)
        lattice = lattice.reshape(-1, 2) + rng.normal(0.0, 0.05, (25, 2))

        mesh = getattr(aa.mesh, mesh_name)(pixels=25)
        mesh_grid = aa.Grid2DIrregular(values=jnp.asarray(lattice))
        regularization = regularization or aa.reg.ConstantSplit(1.0)
    else:
        mesh = getattr(aa.mesh, mesh_name)(shape=(5, 5))
        mesh_grid = None
        regularization = regularization or aa.reg.Constant(1.0)

    interpolator = mesh.interpolator_from(
        source_plane_data_grid=data_grid,
        source_plane_mesh_grid=mesh_grid,
        xp=jnp,
    )

    return aa.Inversion(
        dataset=_dataset(data=rng.normal(0.0, 0.3, size=9)),
        linear_obj_list=[
            aa.Mapper(interpolator=interpolator, regularization=regularization, xp=jnp)
        ],
        settings=aa.Settings(
            use_positive_only_solver=True, positive_only_solver=solver
        ),
        xp=jnp,
    )


def _reconstruction(**kwargs):
    return np.asarray(_inversion(**kwargs).reconstruction)


@pytest.mark.parametrize("solver", ["pdip", "certified"])
@pytest.mark.parametrize(
    "mesh_name",
    ["RectangularUniform", "RectangularRTUAdaptDensity", "Delaunay", "DelaunayNN"],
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
            Q, q, pdip_fn=lambda Q, q: solve_nnls_primal(Q, q), pass_budget=0
        )
        assert not certified
        np.testing.assert_array_equal(x, solve_nnls_primal(Q, q))

    solve(seed=1)
    compiles.clear()
    solve(seed=2)

    assert compiles == []


def test__sibson_unroll_flag__change_is_seen_by_the_compiled_loop(monkeypatch):
    """The loop is compiled once per value of the flag, and its two forms give the same numbers."""
    import jax.numpy as jnp

    from autoarray.inversion.mesh.interpolator import sibson

    rng = np.random.default_rng(1)
    points = jnp.asarray(rng.normal(size=(30, 2)))
    query = jnp.asarray(rng.normal(size=(20, 2)))

    unrolled = []
    cavity = sibson._cavity_triangle_indexes_jax

    def cavity_recorded(*args, **kwargs):
        unrolled.append(kwargs["unroll_candidates"])
        return cavity(*args, **kwargs)

    monkeypatch.setattr(sibson, "_cavity_triangle_indexes_jax", cavity_recorded)

    outputs = []
    for flag in (True, False):
        monkeypatch.setattr(sibson, "SIBSON_UNROLL_CANDIDATES", flag)
        outputs.append(sibson.jax_sibson(points, query, query_chunk=7))

    assert set(unrolled) == {True, False}
    for first, second in zip(*outputs):
        np.testing.assert_array_equal(first, second)


def test__matern_kernel__second_eager_evidence_compiles_nothing(compiles):
    def terms(seed):
        inversion = _inversion(
            mesh_name="RectangularUniform",
            solver="pdip",
            seed=seed,
            regularization=aa.reg.MaternKernel(1.0, 0.5 + 0.1 * seed, 1.3),
        )

        return [
            float(np.sum(np.asarray(inversion.reconstruction))),
            float(inversion.regularization_term),
            float(inversion.log_det_curvature_reg_matrix_term),
            float(inversion.log_det_regularization_matrix_term),
        ]

    first = terms(seed=1)
    compiles.clear()
    second = terms(seed=2)

    assert compiles == []
    assert np.isfinite(second).all()
    assert not np.allclose(first, second)


def _sparse_operator(name, seed):
    """An operator on a 5 x 4 grid, with arrays which change with the seed and shapes which do not."""
    from autoarray.inversion.inversion.imaging.inversion_imaging_util import (
        ImagingSparseOperator,
    )
    from autoarray.inversion.inversion.interferometer.inversion_interferometer_util import (
        InterferometerSparseOperator,
    )

    rng = np.random.default_rng(seed)

    if name == "interferometer":
        return InterferometerSparseOperator.from_nufft_precision_operator(
            nufft_precision_operator=rng.normal(size=(10, 8)),
            dirty_image=None,
            batch_size=4,
        )

    mask = aa.Mask2D.all_false(shape_native=(5, 4), pixel_scales=1.0)

    return ImagingSparseOperator.from_noise_map_and_psf(
        data=aa.Array2D(values=rng.normal(size=(5, 4)), mask=mask),
        noise_map=aa.Array2D(values=rng.uniform(1.0, 2.0, size=(5, 4)), mask=mask),
        psf=rng.uniform(size=(3, 3)),
        batch_size=4,
    )


@pytest.mark.parametrize("name", ["imaging", "interferometer"])
def test__sparse_operator__second_eager_curvature_matrix_compiles_nothing(
    name, compiles
):
    import jax.numpy as jnp

    kwargs = {"xp": jnp} if name == "interferometer" else {}

    def triplets(rng, columns):
        return (
            rng.integers(0, 20, 60),
            rng.integers(0, columns, 60),
            rng.uniform(size=60),
        )

    def dense(rows, cols, vals, columns):
        matrix = np.zeros((20, columns))
        np.add.at(matrix, (rows, cols), vals)
        return matrix

    def check(seed):
        operator = _sparse_operator(name=name, seed=seed)
        rng = np.random.default_rng(seed)
        triplets_0, triplets_1 = triplets(rng, columns=6), triplets(rng, columns=9)

        diag = operator.curvature_matrix_diag_from(*triplets_0, S=6, **kwargs)
        off_diag = operator.curvature_matrix_off_diag_from(
            *triplets_0, *triplets_1, S0=6, S1=9, **kwargs
        )

        W = np.asarray(operator.apply_operator(jnp.eye(20), **kwargs))
        A0, A1 = dense(*triplets_0, columns=6), dense(*triplets_1, columns=9)
        F = A0.T @ W @ A0

        np.testing.assert_allclose(diag, 0.5 * (F + F.T), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(off_diag, A0.T @ W @ A1, rtol=1e-9, atol=1e-9)

    check(seed=1)
    compiles.clear()
    check(seed=2)

    assert compiles == []


def test__transformer_nufft_in_chunks__second_eager_call_compiles_nothing(
    compiles, monkeypatch
):
    """The NUFFTs of `nufftax`, which is optional, are replaced by the direct sums they approximate."""
    import types

    import jax.numpy as jnp

    from autoarray.operators import transformer as transformer_module

    def modes(n):
        return jnp.arange(n) - n // 2

    def nufft2d2(x, y, f, eps, isign):
        phase_x = jnp.exp(1j * isign * jnp.outer(x, modes(f.shape[1])))
        phase_y = jnp.exp(1j * isign * jnp.outer(y, modes(f.shape[0])))
        return jnp.einsum("ky,yx,kx->k", phase_y, f, phase_x)

    def nufft2d1(x, y, c, n_modes, eps, isign):
        phase_x = jnp.exp(1j * isign * jnp.outer(x, modes(n_modes[0])))
        phase_y = jnp.exp(1j * isign * jnp.outer(y, modes(n_modes[1])))
        return jnp.einsum("k,ky,kx->yx", c, phase_y, phase_x)

    stub = types.SimpleNamespace(nufft2d1=nufft2d1, nufft2d2=nufft2d2)
    monkeypatch.setattr(transformer_module, "_nufftax", stub)
    monkeypatch.setattr(transformer_module, "_nufftax_loaded", True)
    monkeypatch.setattr(transformer_module.nufft_cpu, "backend_available", lambda: True)

    mask = aa.Mask2D.all_false(shape_native=(6, 5), pixel_scales=0.1)

    def check(seed):
        rng = np.random.default_rng(seed)
        kwargs = dict(
            uv_wavelengths=rng.normal(0.0, 1.0e5, (10, 2)), real_space_mask=mask
        )

        nufft = aa.TransformerNUFFT(chunk_size=4, **kwargs)
        dft = aa.TransformerDFT(**kwargs)

        image = aa.Array2D(values=jnp.asarray(rng.normal(size=30)), mask=mask)
        visibilities = nufft.visibilities_from(image=image, xp=jnp)

        np.testing.assert_allclose(
            np.asarray(visibilities.array),
            np.asarray(
                dft.visibilities_from(
                    image=aa.Array2D(np.asarray(image.array), mask)
                ).array
            ),
            rtol=1.0e-9,
        )
        np.testing.assert_allclose(
            np.asarray(nufft.image_from(visibilities=visibilities, xp=jnp).array),
            np.asarray(
                dft.image_from(
                    visibilities=aa.Visibilities(np.asarray(visibilities.array))
                ).array
            ),
            rtol=1.0e-9,
        )

    check(seed=1)
    compiles.clear()
    check(seed=2)

    assert compiles == []
