import numpy as np
import pytest

from autoarray.util import fnnls


def _system(n=40):
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(60, n))
    truth = np.maximum(rng.normal(size=n), 0.0)
    return Z.T @ Z, Z.T @ (Z @ truth + 0.5 * rng.normal(size=60))


@pytest.mark.parametrize("largest", [1.0, 1.0e8, 1.0e16])
@pytest.mark.parametrize("start", ["empty", "sign"])
def test__fnnls_cholesky__solution_does_not_depend_on_the_units_of_the_values(
    largest, start
):
    """
    Strong adaptive regularization gives some values a diagonal of 1e16 to 1e22 and a correct
    solution far below 1e-13, which used to be mistaken for zero.
    """
    ZTZ, ZTx = _system()
    expected = fnnls.fnnls_cholesky(ZTZ, ZTx)
    assert 0 < np.count_nonzero(expected) < len(ZTx)

    units = np.geomspace(1.0, largest, len(ZTx))
    ZTZ = ZTZ * units[:, None] * units
    ZTx = ZTx * units
    P_initial = np.zeros(len(ZTx), dtype=bool)
    if start == "sign":
        P_initial = np.linalg.solve(ZTZ, ZTx) > 0

    solution = fnnls.fnnls_cholesky(ZTZ, ZTx, P_initial=P_initial)

    assert solution * units == pytest.approx(expected, rel=1.0e-6, abs=1.0e-9)


def test__value_tolerance_from__follows_the_units_of_each_value():
    ZTZ = np.diag([1.0, 1.0e20, 4.0])

    tolerance = fnnls.value_tolerance_from(ZTZ)

    assert tolerance * np.sqrt(np.diag(ZTZ)) == pytest.approx(
        np.full(3, 3 * 2.2204e-16)
    )
