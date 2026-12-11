from __future__ import annotations
import numpy as np
from typing import Optional

from autoarray.mask.mask_2d import Mask2D
from autoarray.structures.arrays.uniform_2d import Array2D
from autoarray.structures.grids.irregular_2d import Grid2DIrregular
from autoarray.inversion.mesh.image_mesh.hilbert import HILBERT_LENGTH, Hilbert
from autoarray.inversion.mesh.image_mesh.snr_transform import soft_snr_from


class HilbertSNR(Hilbert):
    def __init__(
        self,
        pixels=10.0,
        background: float = 0.25,
        peak: float = 0.15,
        peak_power: float = 4.0,
        snr_noise: float = 2.0,
        snr_soft: float = 3.0,
        soft_power: float = 2.0,
        max_per_pixel: Optional[float] = 8.0,
        edge_pixels: int = 0,
        frame_independent: bool = True,
    ):
        """
        Computes an image-mesh by drawing points along a Hilbert curve, with the points shared out by the adapt
        image's absolute signal-to-noise (S/N) under a fixed point budget.

        This is the recommended default for adaptive pixelizations. It draws points exactly as `Hilbert` does (the
        same curve and deterministic inverse-transform sampling, so a region's share of the points equals its share
        of the weight) but replaces `Hilbert`'s weighting, ``(adapt / max(adapt)) ** weight_power`` floored at
        ``weight_floor``. That weighting is normalised by the brightest pixel, so the adaptation of the rest of the
        source depends on how bright that one pixel is: with a peak S/N of 250, ``weight_power=3.5`` and
        ``weight_floor=0.01``, every pixel below S/N ~67 got the floor weight, the same as empty sky. Capping the S/N
        map at 3 before the weighting avoided that, but treated all source structure above S/N 3 as equal.

        The weighting here gives each cell of the Hilbert curve, with S/N ``s``, the probability

            background / n
            + peak * (s / max(s)) ** peak_power / sum((s / max(s)) ** peak_power)
            + (1 - background - peak) * soft / sum(soft)

        where ``soft = (x / (x + snr_soft)) ** soft_power`` and ``x = max(s - snr_noise, 0)`` (`soft_snr_from`):

        - ``background`` (25%) of the points are spread evenly over the mask, so the background is always
          covered whatever the source looks like.
        - most of the points (60%) follow the soft S/N transform, which is in absolute S/N: zero at or below
          S/N ``snr_noise`` (noise), rising through S/N ``snr_noise + snr_soft`` and saturating for bright pixels.
          Faint but detected source emission always gets points; bright regions do not take them all.
        - ``peak`` (15%) of the points go in proportion to ``(s / max(s)) ** 4`` (``peak_power=4``), giving the
          brightest parts of the source (a bulge, a compact clump, the brightest stretch of an arc) extra
          resolution. A cell's peak weight is half the peak cell's at 84% of the peak S/N, 10% of it at 56% and 1%
          at 32%, so this share goes mostly to cells above roughly half the peak S/N; how much of it lands where
          depends on how many cells are that bright.
        - no image pixel gets more than ``max_per_pixel`` (8) points: a cell's probability is capped and what it
          cannot take is shared among the other cells in proportion to their weight. Without the cap a faint
          source, with only a few pixels above ``snr_noise``, gets tens of points per image pixel (up to 61 on
          the study's 20 datasets, many within 0.01 of a pixel of each other); with it the closest pair was 0.1
          of a pixel, and the median share of points on the source moved from 0.71 to 0.70.

        With no arguments other than ``pixels`` this gives the weighting chosen in the adapt-mesh-weighting study
        (PyAutoArray#714): fitted on 10 HST and 10 JWST (COWLS) lens datasets and checked offline on 19 lenses
        from a peak S/N of 5 to 1000. The peak share was then raised from ``peak=0.05, peak_power=8`` (5% of the
        points, on cells within roughly 25% of the peak S/N) to ``peak=0.15, peak_power=4`` ("more_peak",
        PyAutoArray#732), for imaging and interferometer data.

        The ``adapt_data`` should be the source's S/N map *before* the minimum-percent floor PyAutoGalaxy applies to
        adapt images: above a peak S/N of 200 that floor lifts empty sky over ``snr_noise`` and the sky is then
        weighted as source. Negative values are treated as 0 before the map is interpolated onto the curve. To have
        an adaptive regularization (e.g. `AdaptSplit`) adapt to the same signal, give it `soft_snr_map_from` of
        the same S/N map.

        Known limits, measured in that study:

        - For a very faint source (peak S/N ~5) only a few pixels exceed ``snr_noise``, so most points cluster on
          them (tens of points per image pixel) and the soft transform gives the regularization little contrast.
        - For a very bright source (peak S/N of several hundred) nearly all detected emission is past the
          saturation, so points spread evenly over it, arcs and faint wings alike.

        Parameters
        ----------
        pixels
            The total number of pixels in the image mesh and drawn from the Hilbert curve.
        background
            Fraction of the points spread evenly over every cell of the curve inside the mask.
        peak
            Fraction of the points given in proportion to ``(s / max(s)) ** peak_power``.
        peak_power
            Power of the peak term; 4 (the default) puts it mostly on cells above roughly half the peak S/N (a
            higher power, e.g. 8, restricts it to cells within roughly 25% of the peak S/N).
        snr_noise
            S/N at or below which a cell counts as noise and receives only the background (and peak) shares.
        snr_soft
            S/N above ``snr_noise`` at which the soft term reaches ``0.5 ** soft_power``.
        soft_power
            Power of the soft term.
        max_per_pixel
            The most mesh points any image pixel may receive (on average over the Hilbert cells inside it). None
            turns the cap off.
        frame_independent
            Interpolate the adapt data onto the Hilbert curve bilinearly on its own pixel grid, so the mesh does not
            depend on the size or shape of the frame around the mask (`image_and_grid_from`). On by default here;
            `Hilbert` keeps the original interpolation unless asked.
        edge_pixels
            The number of points appended on a circle half a pixel beyond the circular mask's outer edge (0, the default,
            appends none). A Delaunay pixelization zeroes them: pass ``pixels=image_mesh.pixels`` and
            ``zeroed_pixels=image_mesh.edge_pixels`` to its mesh.
        """
        if background < 0.0 or peak < 0.0 or background + peak > 1.0:
            raise ValueError(
                "HilbertSNR requires background >= 0, peak >= 0 and "
                f"background + peak <= 1 (got {background}, {peak})."
            )

        super().__init__(
            pixels=pixels,
            weight_floor=0.0,
            weight_power=0.0,
            edge_pixels=edge_pixels,
            frame_independent=frame_independent,
        )

        self.background = background
        self.peak = peak
        self.peak_power = peak_power
        self.snr_noise = snr_noise
        self.snr_soft = snr_soft
        self.soft_power = soft_power
        self.max_per_pixel = max_per_pixel

    def weight_map_from(self, adapt_data: np.ndarray) -> np.ndarray:
        """
        Returns the probability of each cell of the Hilbert curve (summing to 1), from the adapt S/N values along
        the curve. See the `__init__` docstring for the formula.

        A share whose term is zero everywhere (no cell above ``snr_noise``, or no positive S/N) is given to the
        background instead, so a blank adapt image gives an even mesh.

        Parameters
        ----------
        adapt_data
            The adapt image's S/N values on the cells of the Hilbert curve.
        """
        snr = np.clip(np.asarray(adapt_data, dtype=float), 0.0, None)
        n = snr.size

        background = np.full(n, 1.0 / n)
        weight_map = self.background * background

        peak_value = np.max(snr) if n else 0.0
        if peak_value > 0.0:
            peak_term = (snr / peak_value) ** self.peak_power
            weight_map = weight_map + self.peak * peak_term / np.sum(peak_term)
        else:
            weight_map = weight_map + self.peak * background

        soft = soft_snr_from(
            snr=snr,
            snr_noise=self.snr_noise,
            snr_soft=self.snr_soft,
            soft_power=self.soft_power,
        )
        source_share = 1.0 - self.background - self.peak
        if np.sum(soft) > 0.0:
            weight_map = weight_map + source_share * soft / np.sum(soft)
        else:
            weight_map = weight_map + source_share * background

        return weight_map

    def probabilities_from(self, adapt_data_hb: np.ndarray, mask: Mask2D) -> np.ndarray:
        """
        Returns the probability of drawing a mesh point in each cell of the Hilbert curve: the `weight_map_from`
        probabilities, with no cell allowed more than ``max_per_pixel`` points per image pixel (water-filled, see
        `capped_probabilities_from`).

        A cell's expected number of points is ``pixels * p``; one image pixel spans
        ``(pixel_scale / cell_size) ** 2`` cells, with ``cell_size = 2 * mask.circular_radius / HILBERT_LENGTH``.
        """
        probabilities = self.weight_map_from(adapt_data=adapt_data_hb)
        probabilities = probabilities / np.sum(probabilities)

        if self.max_per_pixel is None:
            return probabilities

        cell_size = 2.0 * mask.circular_radius / HILBERT_LENGTH
        cells_per_pixel = (mask.pixel_scale / cell_size) ** 2
        cap = self.max_per_pixel / (self.pixels * cells_per_pixel)

        return capped_probabilities_from(probabilities=probabilities, cap=cap)

    def image_plane_mesh_grid_from(
        self,
        mask: Mask2D,
        adapt_data: Optional[np.ndarray],
    ) -> Grid2DIrregular:
        """
        Returns the image mesh, drawn along the Hilbert curve with the `HilbertSNR` weighting.

        Negative S/N values are set to 0 on the native adapt image, before it is interpolated onto the curve, so
        noise below zero does not pull interpolated source values down; the rest is `Hilbert`'s.

        Parameters
        ----------
        mask
            The circular mask of the data the pixelization fits.
        adapt_data
            The source's S/N map (before the adapt-image minimum-percent floor), on ``mask``.
        """
        if adapt_data is not None:
            adapt_data = Array2D(
                values=np.clip(np.asarray(adapt_data.array, dtype=float), 0.0, None),
                mask=adapt_data.mask,
            )

        return super().image_plane_mesh_grid_from(mask=mask, adapt_data=adapt_data)


def capped_probabilities_from(probabilities: np.ndarray, cap: float) -> np.ndarray:
    """
    Returns ``probabilities`` with no entry above ``cap``, still summing to 1: capped entries are set to ``cap``
    and what they could not take is shared among the others in proportion to their probability, repeatedly
    (water-filling: the result is ``min(cap, scale * probabilities)`` for the ``scale`` that makes it sum to 1,
    found by bisection).

    If ``cap`` is so small that even ``cap`` everywhere sums to less than 1, the probabilities are uniform.

    Parameters
    ----------
    probabilities
        Non-negative values summing to 1.
    cap
        The largest probability any entry may have.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    n = probabilities.size

    if cap * n <= 1.0:
        return np.full(n, 1.0 / n)
    if probabilities.max() <= cap:
        return probabilities

    positive = probabilities > 0.0
    if cap * positive.sum() <= 1.0:
        capped = np.where(positive, cap, 0.0)
        capped[~positive] = (1.0 - capped.sum()) / max((~positive).sum(), 1)
        return capped

    low, high = 0.0, 1.0
    while np.minimum(cap, high * probabilities).sum() < 1.0:
        high *= 2.0
    for _ in range(100):
        mid = 0.5 * (low + high)
        if np.minimum(cap, mid * probabilities).sum() < 1.0:
            low = mid
        else:
            high = mid

    capped = np.minimum(cap, high * probabilities)
    return capped / capped.sum()
