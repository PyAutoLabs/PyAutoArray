"""
The linear system of mappers coupled in a chain, solved one band at a time.

A colour regularization usually compares every band with the next one. With the unknowns of band `b` divided by its flux
scale, `v_b = s_b / a_b`, the matrix `F + H + C` of the coupled mappers is then block-tridiagonal,

    M_b = a_b^2 (F_b + H_b)  plus  `mu` on the diagonal for every neighbor,    and  -mu I  between neighbors,

because every band has its own data. Eliminating the bands from both ends of the chain towards the one in its middle costs a
few factorizations of the size of one band, so the cost grows linearly with the number of bands. That of a factorization of
the whole matrix (`autoarray.inversion.inversion.joint.coupled`) grows with its cube.

**Elimination.** A band with the matrix `M` is removed by adding to its neighbor `z` what is left of `M` once its own unknowns are
solved for, the parallel sum of `M` and `mu I`:

    M - M (M + mu I)^-1 M  =  mu I - mu^2 (M + mu I)^-1

The two are equal, but the left one loses digits for the pixels where `M` is much larger than `mu` and the right one where it is
much smaller. The right one is half the work, so it is used except for the pixels `A` whose diagonal of `M` is less than
`COUPLING_RATIO_MIN` of `mu`. This is the change of variables `v_b = w_b + z` for the pixels in `A` and `v_b = w_b` for the others.

**Border.** Every other parameter (linear light profiles, and the edge pixels of the mesh which are held at zero) is eliminated
after the bands. There are a few hundred, and they may be linked to any band. The system in which the edge pixels are zero, whose
solution is the reconstruction, and that without the light profiles, whose determinant is in the evidence, then differ only
in which rows of the border are used.

**Rounding.** The level of a band which is regularized much more strongly than its data constrain it is a variable of the
border (`_replace_by_levels`), in place of one of the edge pixels. There is no such variable if no pixels are held at zero. The
error of every determinant is estimated (`_probes_from`), and the caller uses the dense route if it is too large.
"""

import copy
import itertools
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

COUPLING_RATIO_MIN = 1.0e-3
"""
The ratio of a pixel's diagonal entry of `M` to the coupling coefficient below which it is in `A`.
"""

PROBES = 32
"""
The number of random vectors the rounding error of a determinant is estimated with. If one mode of the matrix has all of the
error, the estimate is less than a quarter of it with a probability of about 5e-6.
"""

ROUNDING_MAX = 1.0e-5
"""
The largest estimated error of a log determinant which is accepted. Most errors are smaller than the estimate. In comparisons with
arithmetic of more than 30 digits the largest was seven times it.
"""


def _cholesky_from(matrix: np.ndarray, overwrite: bool = False) -> np.ndarray:
    """
    The lower Cholesky factor of a symmetric matrix, of which only the lower triangle is read. It raises a `LinAlgError` if
    the matrix is not positive-definite. The upper triangle of the result is not zeroed.
    """
    from scipy.linalg import lapack

    factor, info = lapack.dpotrf(
        np.asfortranarray(matrix), lower=1, clean=0, overwrite_a=int(overwrite)
    )

    if info != 0:
        raise np.linalg.LinAlgError("Matrix is not positive definite")

    return factor


def _solve_from(lower: np.ndarray, values: np.ndarray, trans: int = 0) -> np.ndarray:
    """
    Returns `L^-1 x`, or `L^-T x` if `trans` is 1, for a vector or a matrix as a set of columns.
    """
    from scipy.linalg import blas

    if values.size == 0:
        return values

    if values.ndim == 1:
        return blas.dtrsv(lower, values, lower=1, trans=trans)

    return blas.dtrsm(1.0, lower, np.asfortranarray(values), lower=1, trans_a=trans)


def _log_det_from(lower: np.ndarray) -> float:
    """
    The log determinant of a matrix given its Cholesky factor.
    """
    return 2.0 * float(np.sum(np.log(np.diagonal(lower))))


def _probes_from(diagonal: np.ndarray) -> np.ndarray:
    """
    Random vectors `D^1/2 z`, where `D` is the diagonal of a matrix `M`, as columns.

    The rounding errors of a factorization are those of a matrix whose entries differ by about `eps` of its diagonal ones, so
    the error of `log det M` is about `eps tr(D M^-1)`. This trace is the mean of `|L^-1 D^1/2 z|^2` over vectors `z` of normal
    deviates. Random signs have a smaller variance, but for a mode of two variables, e.g. the levels of two bands, those of
    every `z` can cancel. The deviates are always the same, so that a likelihood is repeatable.
    """
    rng = np.random.default_rng(seed=1)
    deviates = rng.normal(size=(len(diagonal), PROBES))

    return np.asfortranarray(np.sqrt(diagonal).reshape(-1, 1) * deviates)


def _slice_or_ids_from(ids: np.ndarray):
    """
    Consecutive indexes as a slice, which is faster to look up than an array.
    """
    if len(ids) > 0 and np.array_equal(ids, np.arange(ids[0], ids[0] + len(ids))):
        return slice(int(ids[0]), int(ids[0]) + len(ids))

    return ids


def _block_from(matrix: np.ndarray, ids_0: np.ndarray, ids_1: np.ndarray):
    """
    The entries of a matrix between two sets of parameters.
    """
    index_0, index_1 = _slice_or_ids_from(ids_0), _slice_or_ids_from(ids_1)

    if isinstance(index_0, slice) or isinstance(index_1, slice):
        return matrix[index_0, index_1]

    return matrix[np.ix_(ids_0, ids_1)]


class _Band(NamedTuple):
    """
    An eliminated band: its index, that of the band it was added to, the factor of `M + mu I`, the mask of the pixels `A` and the
    columns of `M` of those pixels.
    """

    index: int
    target: int
    lower: np.ndarray
    relative: np.ndarray
    columns: np.ndarray


class ChainSystem:
    def __init__(
        self,
        curvature_matrix: np.ndarray,
        regularization_matrix: np.ndarray,
        ids_list: List[np.ndarray],
        free_ids: np.ndarray,
        held_ids_list: List[np.ndarray],
        flux_scales: np.ndarray,
        coefficient: float,
        row_sums: Optional[np.ndarray] = None,
    ):
        """
        The factorized matrix `F + H + C` of bands which are coupled in a chain. NumPy only.

        Parameters
        ----------
        curvature_matrix
            The curvature matrix `F` of all parameters. Its entries between the mappers of two bands must be zero.
        regularization_matrix
            The regularization matrix `H` of all parameters, without the coupling.
        ids_list
            The parameters of every band, in the order of the chain, without those which are held at zero. The same position
            is the same pixel in every band.
        free_ids
            The parameters which are not coupled and have no regularization, e.g. those of linear light profiles.
        held_ids_list
            The parameters of every band which the reconstruction holds at zero, the edge pixels of its mesh.
        flux_scales
            The flux scale `a_b` of every band.
        coefficient
            The coefficient `mu` of the coupling.
        row_sums
            The sum of every row of `H`, if it is known without the rounding error of its sum. It allows an accurate determinant
            for bands which are regularized much more strongly than their data constrain them.
        """
        self.ids_list = ids_list
        self.free_ids = np.asarray(free_ids, dtype=int)
        self.held_ids = np.concatenate(held_ids_list).astype(int)
        self.flux_scales = np.asarray(flux_scales, dtype=float)
        self.coefficient = float(coefficient)
        self.total = curvature_matrix.shape[0]
        self.pixels = len(ids_list[0])
        self.root = len(ids_list) // 2

        # The place of every parameter in the `variables`: all bands, then the free parameters.
        self.variable_ids = np.concatenate([*ids_list, self.free_ids])
        self.position = np.full(self.total, -1)
        self.position[self.variable_ids] = np.arange(len(self.variable_ids))

        # For every band, the bands whose unknowns are eliminated into it, and itself.
        total = len(ids_list)
        self.reach = np.array(
            [
                [
                    b == self.root or (c <= b if b < self.root else c >= b)
                    for c in range(total)
                ]
                for b in range(total)
            ]
        )

        self._factorize_bands(curvature_matrix, regularization_matrix)
        self._factorize_border(
            curvature_matrix, regularization_matrix, held_ids_list, row_sums
        )

        if not np.isfinite(self.log_det):
            raise np.linalg.LinAlgError("The matrix has non-finite entries.")

    def _slice_from(self, band: int) -> slice:
        return slice(band * self.pixels, (band + 1) * self.pixels)

    def _factorize_bands(self, curvature_matrix, regularization_matrix):
        mu = self.coefficient
        total = len(self.ids_list)

        self.log_det = -2.0 * self.pixels * float(np.sum(np.log(self.flux_scales)))
        self.band_list: List[_Band] = []

        matrix_list = []

        for ids, flux_scale in zip(self.ids_list, self.flux_scales):
            matrix = np.asfortranarray(
                _block_from(curvature_matrix, ids, ids)
                + _block_from(regularization_matrix, ids, ids)
            )
            matrix *= flux_scale**2.0
            matrix_list.append(matrix)

        gross_list = [np.diagonal(matrix).copy() for matrix in matrix_list]

        # From both ends of the chain to the band in its middle.
        for b in [*range(self.root), *range(total - 1, self.root, -1)]:
            z = b + 1 if b < self.root else b - 1

            matrix = matrix_list[b]
            diagonal = np.einsum("ii->i", matrix)

            relative = diagonal < COUPLING_RATIO_MIN * mu
            columns = np.asfortranarray(matrix[:, relative])

            diagonal += mu
            lower = _cholesky_from(matrix)
            matrix_list[b] = None

            self.log_det += _log_det_from(lower)
            self.band_list.append(_Band(b, z, lower, relative, columns))

            self._add_remainder(
                matrix_list[z], lower=lower, relative=relative, columns=columns
            )
            # The size of the terms of every pixel's diagonal entry, including those which cancel.
            gross_list[z] += np.where(relative, gross_list[b], mu)
            gross_list[b] += mu

        self.lower_root = _cholesky_from(matrix_list[self.root])
        self.log_det += _log_det_from(self.lower_root)
        self.gross_bands = np.concatenate(gross_list)

    def _add_remainder(self, matrix, lower, relative, columns):
        """
        Add the parallel sum of `M` and `mu I` to the matrix of a neighbor.
        """
        from scipy.linalg import lapack

        mu = self.coefficient

        if np.all(relative):
            whitened = _solve_from(lower, columns)
            matrix += columns
            matrix -= whitened.T @ whitened
            return

        inverse, info = lapack.dpotri(lower, lower=1)

        if info != 0:
            raise np.linalg.LinAlgError("Matrix is not positive definite")

        # Only the lower triangle is computed.
        inverse = np.tril(inverse)
        inverse += np.tril(inverse, -1).T

        if not np.any(relative):
            inverse *= -(mu**2.0)
            matrix += inverse
            np.einsum("ii->i", matrix)[:] += mu
            return

        # The rows and columns of the variables of `z`: `M` for those in `A` and `-mu I` for the others.
        other = ~relative
        solved = inverse @ columns
        ids, ids_other = np.flatnonzero(relative), np.flatnonzero(other)

        whitened = _solve_from(lower, columns)
        matrix[np.ix_(ids, ids)] += columns[relative] - whitened.T @ whitened

        cross = mu * solved[other]
        matrix[np.ix_(ids_other, ids)] += cross
        matrix[np.ix_(ids, ids_other)] += cross.T

        inverse = -(mu**2.0) * inverse[np.ix_(ids_other, ids_other)]
        np.einsum("ii->i", inverse)[:] += mu
        matrix[np.ix_(ids_other, ids_other)] += inverse

    def _factorize_border(
        self, curvature_matrix, regularization_matrix, held_ids_list, row_sums
    ):
        """
        Factorize what is left of the other parameters once the bands are removed.

        The held parameters are in units of the flux scales here, like those of the bands.
        """
        border_ids = np.concatenate([self.free_ids, self.held_ids])
        free = len(self.free_ids)
        scales = np.ones(len(border_ids))
        scales[free:] = np.repeat(self.flux_scales, [len(ids) for ids in held_ids_list])

        rows = np.concatenate(
            [
                flux_scale
                * (
                    _block_from(curvature_matrix, ids, border_ids)
                    + _block_from(regularization_matrix, ids, border_ids)
                )
                * scales
                for ids, flux_scale in zip(self.ids_list, self.flux_scales)
            ]
        )
        corner = _block_from(curvature_matrix, border_ids, border_ids)
        corner = corner + _block_from(regularization_matrix, border_ids, border_ids)
        corner = corner * scales * scales.reshape(-1, 1)

        here_list = []
        offset = free

        for b, ids in enumerate(held_ids_list):
            here = np.arange(offset, offset + len(ids))
            here_list.append(here)
            offset += len(ids)

            neighbors = (b > 0) + (b < len(held_ids_list) - 1)
            corner[here, here] += neighbors * self.coefficient

            if b < len(held_ids_list) - 1:
                corner[here, here + len(ids)] -= self.coefficient
                corner[here + len(ids), here] -= self.coefficient

        if row_sums is not None and len(self.held_ids) > 0:
            last = self._replace_by_levels(
                rows=rows,
                corner=corner,
                here_list=here_list,
                curvature_matrix=curvature_matrix,
                held_ids_list=held_ids_list,
                row_sums=row_sums,
            )
        else:
            last = np.zeros(0, dtype=int)

        others = np.setdiff1d(np.arange(len(border_ids)), last)

        border = np.empty_like(rows, order="F")
        border[:, others] = self._bands_forward_from(
            np.asfortranarray(rows[:, others]),
            band_index=self._only_band_from(rows[:, others]),
        )
        border[:, last] = self._bands_forward_from(np.asfortranarray(rows[:, last]))

        remainder = corner - border.T @ border

        self.border_free = np.asfortranarray(border[:, :free])
        self.remainder_free = remainder[:free, :free]
        self.lower_free = _cholesky_from(self.remainder_free)

        order = np.concatenate([others[free:], last])
        lower_held = _cholesky_from(remainder[np.ix_(order, order)])

        self.log_det -= 2.0 * float(np.sum(np.log(scales)))
        self.log_det += _log_det_from(lower_held)

        # The estimated error of `log_det`.
        size = len(self.gross_bands)
        probes = _probes_from(
            np.concatenate([self.gross_bands, np.diagonal(corner)[order]])
        )
        bands = self._bands_forward_from(
            np.asfortranarray(probes[:size]), transformed=True
        )
        held = _solve_from(lower_held, probes[size:] - border[:, order].T @ bands)

        self.rounding = (
            np.finfo(float).eps * (np.sum(bands**2.0) + np.sum(held**2.0)) / PROBES
        )

    def _replace_by_levels(
        self, rows, corner, here_list, curvature_matrix, held_ids_list, row_sums
    ) -> np.ndarray:
        """
        Replace one held pixel of every band by the level of the band, in place, and return the indexes of those replaced.

        `H` does not constrain the level of a band, or only by its `row_sums`, so a strong `H` has large entries for every pixel
        and none for the level. What the data say about it is then lost in the remainder of the last pixel, which is a
        small difference of two large values, but not in that of the level.

        The level of a band is moved with those of all bands which are eliminated into it. Only its coupling with its
        target is then not zero, and the level of the root is not coupled at all.

        These are changes of variables with determinant one. The pixel is the most strongly regularized one, and it is
        replaced only if the level has a smaller diagonal entry, as the remainder is the same for both.
        """
        bands = len(self.ids_list)
        pixels = self.pixels + len(held_ids_list[0])
        mu = self.coefficient

        # `M_b` times the vector of ones, for the rows of the band, the free parameters and the held ones.
        rows_list, free_list, held_list, total_list = [], [], [], []

        for b in range(bands):
            ids_all = np.concatenate([self.ids_list[b], held_ids_list[b]])
            scale = self.flux_scales[b]

            sums = np.sum(
                _block_from(curvature_matrix, np.arange(self.total), np.sort(ids_all)),
                axis=1,
            )
            level = scale**2.0 * (sums + row_sums)

            rows_list.append(level[self.ids_list[b]])
            held_list.append(level[held_ids_list[b]])
            free_list.append(scale * sums[self.free_ids])
            total_list.append(np.sum(level[ids_all]))

        target = {band.index: band.target for band in self.band_list}
        diagonal = np.diagonal(corner)
        last, column_list = [], []

        for b in range(bands):
            here = here_list[b]
            pixel = here[int(np.argmax(diagonal[here]))]
            inside = self.reach[b]
            size = np.sum(np.array(total_list)[inside])

            if b in target:
                size += mu * pixels

            if not size < diagonal[pixel]:
                continue

            column = np.zeros(len(rows))
            column_corner = np.zeros(len(corner))

            for c in np.flatnonzero(inside):
                column[self._slice_from(c)] = rows_list[c]
                column_corner[: len(self.free_ids)] += free_list[c]
                column_corner[here_list[c]] = held_list[c]

            if b in target:
                column[self._slice_from(b)] += mu
                column[self._slice_from(target[b])] -= mu
                column_corner[here] += mu
                column_corner[here_list[target[b]]] -= mu

            last.append((b, pixel, size))
            column_list.append((column, column_corner))

        for (b, pixel, size), (column, column_corner) in zip(last, column_list):
            rows[:, pixel] = column
            corner[:, pixel] = column_corner
            corner[pixel, :] = column_corner

        # Two levels have in common the bands which are eliminated into both.
        for b, pixel_b, size in last:
            for c, pixel_c, _ in last:
                both = self.reach[b] & self.reach[c]
                corner[pixel_b, pixel_c] = (
                    size if b == c else np.sum(np.array(total_list)[both])
                )

        return np.array([pixel for _, pixel, _ in last], dtype=int)

    def _only_band_from(self, values: np.ndarray) -> Optional[np.ndarray]:
        """
        For every column of a matrix the only band in which it is not zero, or `None` if any has values in several.
        """
        inside = np.array(
            [
                np.any(values[self._slice_from(b)], axis=0)
                for b in range(len(self.ids_list))
            ]
        )

        return np.argmax(inside, axis=0) if np.all(inside.sum(axis=0) <= 1) else None

    def _bands_forward_from(
        self,
        values: np.ndarray,
        band_index: Optional[np.ndarray] = None,
        transformed: bool = False,
    ) -> np.ndarray:
        """
        Returns `L^-1 T^T x`, where `L L^T = T^T (F + H + C) T` is the factorization of the matrix of all bands, in units of the
        flux scales. `x` is overwritten.

        If `x` is a matrix, `band_index` is the only band in which each of its columns is not zero. The result is zero in the
        bands the column is not eliminated into (`reach`), which are skipped.

        If `transformed`, `x` is already in the variables of the elimination and `L^-1 x` is returned.
        """
        for band in self.band_list:
            rows, rows_z = self._slice_from(band.index), self._slice_from(band.target)
            relative = band.relative

            if band_index is None:
                vectors = values[rows]
            else:
                inside = np.flatnonzero(self.reach[band.index][band_index])

                if len(inside) == 0:
                    continue

                vectors = values[rows][:, inside]

            whitened = _solve_from(band.lower, vectors)
            solved = _solve_from(band.lower, whitened, trans=1)

            added = self.coefficient * solved

            if np.any(relative):
                added[relative] = -(band.columns.T @ solved)

                if not transformed:
                    added[relative] += vectors[relative]

            if band_index is None:
                values[rows] = whitened
                values[rows_z] += added
            else:
                values[rows, inside] = whitened
                values[rows_z, inside] += added

        rows = self._slice_from(self.root)
        values[rows] = _solve_from(self.lower_root, values[rows])

        return values

    def _bands_backward_from(self, values: np.ndarray) -> np.ndarray:
        """
        Returns `T L^-T y`, in units of the flux scales. `y` is overwritten.
        """
        rows = self._slice_from(self.root)
        values[rows] = _solve_from(self.lower_root, values[rows], trans=1)

        for band in reversed(self.band_list):
            rows = self._slice_from(band.index)
            target = values[self._slice_from(band.target)]
            relative = band.relative

            product = -self.coefficient * target

            if np.any(relative):
                product[relative] = 0.0
                product += band.columns @ target[relative]

            values[rows] -= _solve_from(band.lower, product)
            values[rows] = _solve_from(band.lower, values[rows], trans=1)

            if np.any(relative):
                values[rows] += np.where(
                    relative.reshape((-1,) + (1,) * (values.ndim - 1)), target, 0.0
                )

        return values

    def _scaled_from(self, variables: np.ndarray) -> np.ndarray:
        """
        The `variables` of the bands multiplied by their flux scales, in place.
        """
        for b, flux_scale in enumerate(self.flux_scales):
            variables[self._slice_from(b)] *= flux_scale

        return variables

    def forward_from(
        self, vector: np.ndarray, band_index: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Returns `y = L^-1 T^T x` for a vector of all parameters, or a matrix as a set of columns, without the rows of the
        parameters which are held at zero. `y^T y` is then `x^T (F + H + C)^-1 x` with those parameters removed.

        For `band_index` see `_bands_forward_from`.
        """
        variables = self._scaled_from(
            np.array(vector[self.variable_ids], dtype=float, order="F")
        )
        bands = len(self.ids_list) * self.pixels

        variables[:bands] = self._bands_forward_from(
            variables[:bands], band_index=band_index
        )
        variables[bands:] = _solve_from(
            self.lower_free,
            variables[bands:] - self.border_free.T @ variables[:bands],
        )

        return variables

    def solution_from(self, variables: np.ndarray) -> np.ndarray:
        """
        Returns `s = T L^-T y` for all parameters, where those which are held are zero.
        """
        variables = np.array(variables, order="F")
        bands = len(self.ids_list) * self.pixels

        free = _solve_from(self.lower_free, variables[bands:], trans=1)
        variables[bands:] = free
        variables[:bands] = self._bands_backward_from(
            variables[:bands] - self.border_free @ free
        )
        variables = self._scaled_from(variables)

        solution = np.zeros((self.total,) + variables.shape[1:])
        solution[self.variable_ids] = variables

        return solution

    def _band_index_from(self, ids: np.ndarray) -> np.ndarray:
        """
        The band of every parameter of `ids`, and the number of bands for those which are not in one.
        """
        return np.minimum(self.position[ids] // self.pixels, len(self.ids_list))

    def columns_from(self, ids: np.ndarray) -> np.ndarray:
        """
        Returns `L^-1 T^T e_j` for every parameter `j` of `ids`, as columns.
        """
        bands = len(self.ids_list)
        band_index = self._band_index_from(ids)
        columns = np.zeros((len(self.variable_ids), len(ids)), order="F")

        for b in np.unique(band_index):
            inside = np.flatnonzero(band_index == b)
            columns[self.position[ids[inside]], inside] = (
                self.flux_scales[b] if b < bands else 1.0
            )

        coupled = np.flatnonzero(band_index < bands)
        rows = bands * self.pixels

        columns[:rows, coupled] = self._bands_forward_from(
            np.asfortranarray(columns[:rows, coupled]), band_index=band_index[coupled]
        )
        columns[rows:] = _solve_from(
            self.lower_free, columns[rows:] - self.border_free.T @ columns[:rows]
        )

        return columns

    def without(self, ids: np.ndarray) -> "ChainSystem":
        """
        The system without those of the parameters `ids` which are not in a band, its `removed_ids`.
        """
        keep = ~np.isin(self.free_ids, ids)

        system = copy.copy(self)
        system.removed_ids = self.free_ids[~keep]
        system.free_ids = self.free_ids[keep]
        system.border_free = np.asfortranarray(self.border_free[:, keep])
        system.remainder_free = self.remainder_free[np.ix_(keep, keep)]
        system.lower_free = _cholesky_from(system.remainder_free)
        system.variable_ids = np.concatenate([*self.ids_list, system.free_ids])
        system.position = np.full(self.total, -1)
        system.position[system.variable_ids] = np.arange(len(system.variable_ids))

        return system

    def products_from(
        self,
        columns_0: np.ndarray,
        columns_1: np.ndarray,
        ids_0: np.ndarray,
        ids_1: np.ndarray,
    ) -> np.ndarray:
        """
        Returns the products `A^T B` of the `columns_from` two sets of parameters, which are zero in most bands.
        """
        rows = slice(len(self.ids_list) * self.pixels, None)
        products = columns_0[rows].T @ columns_1[rows]

        index_0, index_1 = self._band_index_from(ids_0), self._band_index_from(ids_1)

        for b in range(len(self.ids_list)):
            # Light profiles, the last entry, have no values in any band.
            reach = np.append(self.reach[b], False)
            inside_0 = np.flatnonzero(reach[index_0])
            inside_1 = np.flatnonzero(reach[index_1])

            if len(inside_0) == 0 or len(inside_1) == 0:
                continue

            rows = self._slice_from(b)
            products[np.ix_(inside_0, inside_1)] += (
                columns_0[rows][:, inside_0].T @ columns_1[rows][:, inside_1]
            )

        return products


def log_det_regularization_from(
    regularization_matrix: np.ndarray,
    ids_list: List[np.ndarray],
    flux_scales: np.ndarray,
    coefficient: float,
    row_sums: Optional[np.ndarray] = None,
    null_vector: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, float]]:
    """
    Returns the log determinant of `H + C` for bands coupled in a chain and an estimate of its error, or `None` if `H` is not
    sparse.

    In units of the flux scales all entries of `H + C` are those of `H` and the coupling between the same pixel of neighboring
    bands, so it has a few values per row and is factorized as a sparse matrix. Two changes of variables, both with
    determinant one, keep the small values which the determinant depends on from being lost next to large ones:

    - The most strongly regularized pixel of every band is replaced by the level of the band, if `row_sums` are given. `H`
      constrains a level only by these, which are often exactly zero, and the coupling may be much weaker than `H`.
    - If the coupling is stronger than `H`, a band is replaced by its difference from the next. The coupling then only adds
      to the diagonal of these differences, and is absent from the last band, which `H` constrains.

    Parameters
    ----------
    regularization_matrix
        The regularization matrix `H` of all parameters, without the coupling.
    ids_list
        The parameters of every band, in the order of the chain.
    flux_scales
        The flux scale `a_b` of every band.
    coefficient
        The coefficient `mu` of the coupling.
    row_sums
        The sum of every row of `H`, if it is known without the rounding error of its sum for every band.
    null_vector
        If given, so are the `row_sums`. The vector of ones and zeros which is a null vector of the `H` of every band, if they have one. `H + C` then has one
        as well, and the value returned is the log of its determinant without the row and column of one pixel, divided by
        the `a_b^2` of that pixel. Its sum with `log |v|^2`, where `v` is that null vector, is the product of the eigenvalues
        which are not zero.
    """
    from scipy import sparse

    from autoarray.inversion.inversion.inversion_util import (
        SPARSE_LOG_DET_MAX_NNZ_PER_ROW,
    )

    flux_scales = np.asarray(flux_scales, dtype=float)
    pixels, bands = len(ids_list[0]), len(ids_list)
    coefficient = float(coefficient)

    block_list = [_block_from(regularization_matrix, ids, ids) for ids in ids_list]

    if any(
        np.count_nonzero(block) > SPARSE_LOG_DET_MAX_NNZ_PER_ROW * pixels
        for block in block_list
    ):
        return None

    log_det = -2.0 * pixels * float(np.sum(np.log(flux_scales)))

    diagonal_list = [
        flux_scale**2.0 * np.diagonal(block)
        for block, flux_scale in zip(block_list, flux_scales)
    ]
    sparse_list = []

    for block, flux_scale in zip(block_list, flux_scales):
        rows, columns = np.nonzero(block)
        sparse_list.append(
            sparse.csc_matrix(
                (flux_scale**2.0 * block[rows, columns], (rows, columns)),
                shape=(pixels, pixels),
            )
        )

    # The pixels whose values change with the level of their band, and `H` times this vector.
    inside = np.ones(pixels) if null_vector is None else null_vector
    level_rows = None

    if row_sums is not None:
        level_rows = [
            flux_scale**2.0 * row_sums[ids] * inside
            for ids, flux_scale in zip(ids_list, flux_scales)
        ]

    def basis_from(weights):
        """
        The variables `T` of a band whose level replaces the pixel of largest weight, and that pixel.
        """
        if row_sums is None:
            return sparse.identity(pixels, format="csc"), None

        level = int(np.argmax(np.where(inside > 0.0, weights, -1.0)))

        basis = sparse.identity(pixels, format="lil")
        basis[:, level] = inside.reshape(-1, 1)

        return sparse.csc_matrix(basis), level

    def transformed_from(matrix, level_row, row, column):
        """
        `T_0^T H T_1`, whose row and column of the levels are `level_row`.
        """
        if row is None:
            return matrix

        ones_row, ones_column = np.ones(pixels), np.ones(pixels)
        ones_row[row], ones_column[column] = 0.0, 0.0

        corner = np.sum(level_row)
        levels = sparse.coo_matrix(
            (
                np.concatenate(
                    [level_row * ones_row, level_row * ones_column, [corner]]
                ),
                (
                    np.concatenate([np.arange(pixels), np.full(pixels, row), [row]]),
                    np.concatenate(
                        [np.full(pixels, column), np.arange(pixels), [column]]
                    ),
                ),
            ),
            shape=(pixels, pixels),
        )
        levels.eliminate_zeros()

        return (
            sparse.diags(ones_row) @ matrix @ sparse.diags(ones_column) + levels.tocsc()
        )

    # The variables are those of every band.
    basis_list, level_list = zip(*[basis_from(diagonal) for diagonal in diagonal_list])
    rows = [[None] * bands for _ in range(bands)]

    for b in range(bands):
        neighbors = (b > 0) + (b < bands - 1)
        rows[b][b] = transformed_from(
            sparse_list[b],
            None if level_rows is None else level_rows[b],
            level_list[b],
            level_list[b],
        ) + neighbors * coefficient * (basis_list[b].T @ basis_list[b])

        if b < bands - 1:
            rows[b][b + 1] = -coefficient * (basis_list[b].T @ basis_list[b + 1])
            rows[b + 1][b] = rows[b][b + 1].T

    result = _sparse_log_det_from(
        matrix=sparse.bmat(rows), remove=None if null_vector is None else level_list[0]
    )

    if result[1] > ROUNDING_MAX / 1.0e4:
        # Band `b` is the sum of the variables `b, b + 1, ..`. Variable `c` is thus in all bands up to `c`.
        sums = np.cumsum(diagonal_list, axis=0)
        basis_list, level_list = zip(*[basis_from(diagonal) for diagonal in sums])
        sparse_sums = list(itertools.accumulate(sparse_list))
        level_sums = (
            [None] * bands if level_rows is None else np.cumsum(level_rows, axis=0)
        )

        rows = [
            [
                transformed_from(
                    sparse_sums[min(c, d)],
                    level_sums[min(c, d)],
                    level_list[c],
                    level_list[d],
                )
                for d in range(bands)
            ]
            for c in range(bands)
        ]

        for c in range(bands - 1):
            rows[c][c] = rows[c][c] + coefficient * (basis_list[c].T @ basis_list[c])

        # The level of the last variable is that of all bands.
        remove = None if null_vector is None else level_list[-1] + (bands - 1) * pixels
        result = min(
            result,
            _sparse_log_det_from(matrix=sparse.bmat(rows), remove=remove),
            key=lambda values: values[1],
        )

    if not np.isfinite(result[1]):
        raise np.linalg.LinAlgError("`H + C` is not positive definite.")

    return log_det + result[0], result[1]


def _sparse_log_det_from(matrix, remove: Optional[int]) -> Tuple[float, float]:
    """
    Returns the log determinant of a sparse symmetric matrix, without one row and column if `remove` is given, and an estimate
    of its error, which is infinite if the matrix is not positive definite.
    """
    from scipy import sparse
    from scipy.sparse.linalg import splu

    matrix = sparse.csc_matrix(matrix)

    if remove is not None:
        keep = np.delete(np.arange(matrix.shape[0]), remove)
        matrix = matrix[keep][:, keep]

    # SuperLU may crash if it is given values which are not finite (PyAutoArray#722).
    if not np.isfinite(matrix.data).all():
        return np.nan, np.inf

    try:
        factor = splu(
            matrix,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
    except RuntimeError:
        return np.nan, np.inf

    pivots = factor.U.diagonal()

    if not np.all(pivots > 0.0):
        return np.nan, np.inf

    probes = _probes_from(matrix.diagonal())
    rounding = np.finfo(float).eps * np.sum(probes * factor.solve(probes)) / PROBES

    return float(np.sum(np.log(pivots))), float(rounding)
