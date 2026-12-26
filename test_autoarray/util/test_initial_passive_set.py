import numpy as np
import pytest

from autoarray import exc
from autoarray.inversion.inversion import inversion_util, nnls_memo
from autoarray.settings import Settings
from autoarray.util import fnnls


def _system(seed, n=150, n_data=170):
    """A poorly conditioned system whose unconstrained solution has many wrong signs."""
    rng = np.random.default_rng(seed)
    smooth = np.exp(-0.5 * ((np.arange(n)[:, None] - np.arange(n)) / 1.5) ** 2)
    Z = rng.normal(size=(n_data, n)) @ smooth
    truth = np.maximum(rng.normal(size=n), 0.0)
    return Z.T @ Z + 1.0e-2 * np.eye(n), Z.T @ (
        Z @ truth + 5.0 * rng.normal(size=n_data)
    )


def _wrong_count(ZTZ, ZTx, passive):
    return np.count_nonzero(passive != (fnnls.fnnls_cholesky(ZTZ, ZTx) > 0))


@pytest.mark.parametrize("seed", range(4))
def test__fewer_values_are_wrong_than_in_the_sign_start(seed):
    ZTZ, ZTx = _system(seed)

    start = fnnls.initial_passive_set_from(ZTZ, ZTx)

    assert np.array_equal(start.guess, np.linalg.solve(ZTZ, ZTx) > 0)
    assert _wrong_count(ZTZ, ZTx, start.guess) > 20
    assert _wrong_count(ZTZ, ZTx, start.passive_set) < _wrong_count(
        ZTZ, ZTx, start.guess
    )


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("stop_at", [0, 20, None])
def test__the_solution_does_not_depend_on_the_start(seed, stop_at):
    ZTZ, ZTx = _system(seed)
    guess = np.random.default_rng(seed).random(len(ZTx)) > 0.5

    for start in (
        fnnls.initial_passive_set_from(ZTZ, ZTx, stop_at=stop_at),
        fnnls.initial_passive_set_from(ZTZ, ZTx, guess=guess, stop_at=stop_at),
        fnnls.initial_passive_set_from(ZTZ, ZTx, guess=guess, max_solves=1),
    ):
        solution = fnnls.fnnls_cholesky(
            ZTZ, ZTx, P_initial=start.passive_set, P_initial_factor=start.factor
        )
        assert solution == pytest.approx(
            fnnls.fnnls_cholesky(ZTZ, ZTx), rel=1.0e-8, abs=1.0e-9
        )


def test__factor__belongs_to_the_returned_set():
    ZTZ, ZTx = _system(0)
    solved = fnnls.fnnls_cholesky(ZTZ, ZTx) > 0

    start = fnnls.initial_passive_set_from(ZTZ, ZTx, guess=solved)

    index = np.flatnonzero(start.passive_set)
    assert start.factor.T @ start.factor == pytest.approx(
        ZTZ[np.ix_(index, index)], rel=1.0e-10, abs=1.0e-10
    )


def test__guess__good_enough_is_returned_unchanged__mask_or_indices():
    ZTZ, ZTx = _system(0)
    solved = fnnls.fnnls_cholesky(ZTZ, ZTx) > 0

    for guess in (solved, np.flatnonzero(solved)):
        start = fnnls.initial_passive_set_from(ZTZ, ZTx, guess=guess)

        assert start.passive_set.dtype == guess.dtype
        assert np.array_equal(start.passive_set, guess)
        assert np.array_equal(start.guess, solved)


def test__guess__good_enough__keeps_its_order_and_its_factor_matches():
    ZTZ, ZTx = _system(0)
    solved = np.flatnonzero(fnnls.fnnls_cholesky(ZTZ, ZTx) > 0)
    guess = np.random.default_rng(0).permutation(solved)
    ZTZ_before = ZTZ.copy()

    start = fnnls.initial_passive_set_from(ZTZ, ZTx, guess=guess)

    assert np.array_equal(start.passive_set, guess)
    assert start.factor.T @ start.factor == pytest.approx(
        ZTZ[np.ix_(guess, guess)], rel=1.0e-10, abs=1.0e-10
    )
    assert np.array_equal(ZTZ, ZTZ_before)
    assert fnnls.fnnls_cholesky(
        ZTZ, ZTx, P_initial=start.passive_set, P_initial_factor=start.factor
    ) == pytest.approx(fnnls.fnnls_cholesky(ZTZ, ZTx), rel=1.0e-8, abs=1.0e-9)


def test__guess__does_not_factorise__is_returned_in_its_order():
    ZTZ = np.array([[1.0, 2.0], [2.0, 1.0]])
    guess = np.array([1, 0])

    start = fnnls.initial_passive_set_from(ZTZ, np.array([1.0, 1.0]), guess=guess)

    assert np.array_equal(start.passive_set, guess)
    assert start.factor is None


def test__whole_matrix_is_not_overwritten():
    ZTZ, ZTx = 2.0 * np.eye(3), np.ones(3)

    start = fnnls.initial_passive_set_from(ZTZ, ZTx)

    assert np.all(start.passive_set)
    assert np.array_equal(ZTZ, 2.0 * np.eye(3))


def test__guess__empty__still_solves():
    ZTZ, ZTx = _system(0)

    start = fnnls.initial_passive_set_from(ZTZ, ZTx, guess=np.zeros(0, dtype=int))
    solution = fnnls.fnnls_cholesky(ZTZ, ZTx, P_initial=start.passive_set)

    assert solution == pytest.approx(
        fnnls.fnnls_cholesky(ZTZ, ZTx), rel=1.0e-8, abs=1.0e-9
    )


def test__not_positive_definite__falls_back_to_the_sign_start():
    ZTZ = np.array([[1.0, 2.0], [2.0, 1.0]])
    ZTx = np.array([1.0, -3.0])

    start = fnnls.initial_passive_set_from(ZTZ, ZTx)

    assert np.array_equal(start.passive_set, np.linalg.solve(ZTZ, ZTx) > 0)


def test__a_later_set_that_does_not_factorise__falls_back_to_the_guess(monkeypatch):
    ZTZ, ZTx = _system(0)
    solve_on_set, calls = fnnls._solve_on_set, []

    def fails_on_third(*args):
        calls.append(None)
        return (None, None) if len(calls) == 3 else solve_on_set(*args)

    monkeypatch.setattr(fnnls, "_solve_on_set", fails_on_third)
    start = fnnls.initial_passive_set_from(ZTZ, ZTx)

    assert len(calls) == 3
    assert np.array_equal(start.passive_set, start.guess)
    assert start.factor is None


def test__singular_system__still_raises_inversion_exception():
    with pytest.raises(exc.InversionException):
        inversion_util.reconstruction_positive_only_from(
            data_vector=np.array([1.0, 1.0]), curvature_reg_matrix=np.zeros((2, 2))
        )


def test__memo_reference_is_the_error_of_the_sign_start_not_of_the_improved_set():
    ZTZ, ZTx = _system(1)
    nnls_memo.memo_clear()

    reconstruction = inversion_util.reconstruction_positive_only_from(
        data_vector=ZTx,
        curvature_reg_matrix=ZTZ,
        settings=Settings(nnls_warm_start_memo=True),
        fingerprint="test",
    )

    entry = nnls_memo.passive_set_get(
        key=nnls_memo.memo_key(n=len(ZTx), fingerprint="test"), n=len(ZTx)
    )
    sign = np.linalg.solve(ZTZ, ZTx) > 0
    wrong = np.count_nonzero(sign != (reconstruction > 0))
    nnls_memo.memo_clear()

    assert entry.dense_error_fraction == wrong / len(ZTx)
    assert wrong > 0
