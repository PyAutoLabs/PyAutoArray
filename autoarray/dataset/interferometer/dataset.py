import copy
import dataclasses
import logging
import time
import warnings
import numpy as np
from typing import Optional, Tuple, Union

from autonerves.fitsable import ndarray_via_fits_from
from autonerves import cached_property

try:
    from autonerves.test_mode import disable_jax
except ImportError:
    # `disable_jax()` arrives in the autonerves release that closes
    # PyAutoNerves#159. Importing it unconditionally would make an autonerves
    # older than that release an `ImportError` at module load -- and a
    # `--no-deps` install, an editable checkout or a hand-built virtualenv can
    # all put one on the path regardless of the floor in `pyproject.toml`,
    # which constrains resolution only. This is the same trade `dataset_util`
    # records against `SMALL_DATASETS_HEADER_KEY`: degrade to the predicate's
    # own one-line body rather than fail hard to avoid restating it. Delete the
    # fallback when the floor names a release carrying the predicate.
    import os

    def disable_jax():
        return os.environ.get("PYAUTO_DISABLE_JAX") == "1"


from autoarray.dataset.abstract.dataset import AbstractDataset
from autoarray.dataset.grids import GridsDataset
from autoarray.dataset.interferometer.primary_beam import primary_beam_slim_from
from autoarray.inversion.inversion.interferometer.inversion_interferometer_util import (
    InterferometerSparseOperator,
)
from autoarray.operators.transformer import TransformerDFT
from autoarray.operators.transformer import TransformerNUFFT
from autoarray.mask.mask_2d import Mask2D
from autoarray.setup.setup import Setup
from autoarray.setup.setup import setup_from
from autoarray.structures.visibilities import Visibilities
from autoarray.structures.visibilities import VisibilitiesNoiseMap

from autoarray import exc
from autoarray.fit import fit_util
from autoarray.inversion.inversion.interferometer import (
    inversion_interferometer_util,
)

logger = logging.getLogger(__name__)



def dirty_image_natural_from(visibilities, noise_map, transformer):
    """
    Returns the naturally weighted, normalised dirty image `Re(F^H (w v)) / sum(w)` of a set of
    complex `visibilities`, with `w = 1 / sigma^2` applied per real and imaginary component and
    `sum(w) = sum_k 1 / sigma_r,k^2`.

    For a unit point source at the phase centre it peaks at 1, so its units are Jy/beam. It is used
    for the data (`Interferometer.dirty_image_natural`), the model and the residual visibilities of
    an in-memory `FitInterferometer`.

    Parameters
    ----------
    visibilities
        The complex visibilities (`Visibilities` or array) whose dirty image is computed.
    noise_map
        The complex noise-map, whose real and imaginary parts are the 1 sigma noise of the real and
        imaginary parts of each visibility.
    transformer
        The transformer whose adjoint `image_from` maps visibilities to the real-space mask.
    """
    noise_map = np.asarray(getattr(noise_map, "array", noise_map))
    visibilities = np.asarray(getattr(visibilities, "array", visibilities))

    weighted = Visibilities(
        visibilities=visibilities.real * noise_map.real**-2.0
        + 1j * visibilities.imag * noise_map.imag**-2.0
    )

    return transformer.image_from(visibilities=weighted) / float(
        np.sum(noise_map.real**-2.0)
    )


def dirty_noise_level_from(noise_map) -> float:
    """
    Returns the 1 sigma noise level of the naturally weighted, normalised dirty image (see
    `dirty_image_natural_from`), `sqrt(sum_k (w_r,k + w_i,k) / 2) / sum_k w_r,k` with
    `w = 1 / sigma^2`. For equal real and imaginary noise this is `1 / sqrt(sum_k 1 / sigma_k^2)`.

    See `Interferometer.dirty_noise_level` for the derivation.
    """
    noise_map = np.asarray(getattr(noise_map, "array", noise_map))

    weights_real = noise_map.real**-2.0
    weights_imag = noise_map.imag**-2.0

    return float(
        np.sqrt(np.sum(0.5 * (weights_real + weights_imag))) / np.sum(weights_real)
    )

class Interferometer(AbstractDataset):
    def __init__(
        self,
        data: Visibilities,
        noise_map: VisibilitiesNoiseMap,
        uv_wavelengths: np.ndarray,
        real_space_mask: Mask2D,
        transformer_class=TransformerNUFFT,
        sparse_operator: Optional[InterferometerSparseOperator] = None,
        raise_error_dft_visibilities_limit: bool = True,
        sparse_terms: Optional["inversion_interferometer_util.SparseTerms"] = None,
        primary_beam=None,
        setup: Optional[Union[Setup, str]] = None,
    ):
        """
        An interferometer dataset, containing the visibilities data, noise-map, real-space msk, Fourier transformer and
        associated quantities for calculations like the grid.

        This object is the input to the `FitInterferometer` object, which fits the dataset with model visibilities
        and quantifies the goodness-of-fit via a residual map, likelihood, chi-squared and other quantities.

        The following quantities of the interferometer data are available and used for the following tasks:

        - `data`: The visibilities data, which shows the signal that is analysed and fitted with model visibilities.

        - `noise_map`: The RMS standard deviation error in every visibility, which is used to compute the chi-squared
        value and likelihood of a fit.

        - `uv_wavelengths`: The baselines of the interferometer which are used to Fourier transform a real space
        image to the uv-plane.

        `real_space_mask`: Defines in real space where the signal is present. This mask is used to transform images to
        Fourier space via the Fourier transform. The grids contained in the settings are aligned with this mask.

        The dataset also has a number of (y,x) grids of coordinates associated with it, which map to the centres
        of its image pixels. They are used for performing calculations which map directly to the data and have
        over sampling calculations built in which approximate the 2D line integral of these calculations within a
        pixel. This is explained in more detail in the `GridsDataset` class.

        Parameters
        ----------
        data
            The array of the visibilities data containing the signal that is fitted.
        noise_map
            An array describing the RMS standard deviation error in each visibility used for computing quantities like the
            chi-squared in a fit.
        uv_wavelengths
            The baselines of the interferometer which are used to Fourier transform a real space
            image to the uv-plane.
        real_space_mask
            Defines in real space where the signal is present. This mask is used to transform images to
            Fourier space via the Fourier transform. The grids contained in the settings are aligned with this mask.
        noise_covariance_matrix
            A noise-map covariance matrix representing the covariance between noise in every `data` value, which
            can be used via a bespoke fit to account for correlated noise in the data.
        transformer_class
            The class of the Fourier Transform which maps images from real space to Fourier space visibilities and
            the uv-plane.
        sparse_operator
            A precomputed `InterferometerSparseOperator` containing the NUFFT precision matrix for efficient
            pixelized source reconstruction. This is computed via `apply_sparse_operator()` and can be passed
            here directly to avoid recomputing it (e.g. when loading a cached result from disk).
        raise_error_dft_visibilities_limit
            If `True`, an exception is raised if the dataset has more than 10,000 visibilities and
            `transformer_class=TransformerDFT`. The DFT is too slow for large datasets and `TransformerNUFFT`
            should be used instead. Set to `False` to suppress this check. The check is not made when a `setup`
            is given: the setup decides the transformer.
        sparse_terms
            The `SparseTerms` record the `sparse_operator` was accumulated from, if any (set by
            `from_stream`, `from_sparse_terms` and `apply_sparse_operator_from_chunks`). It
            carries the naturally weighted dirty image and beam and the provenance of the
            accumulation.
        primary_beam
            The primary beam `P` of the antennas, an `Array2D` on `real_space_mask` (or a plain
            array of its native or slim shape; see `aa.primary_beam_gaussian_from`). The
            visibilities are then modelled as those of the apparent sky `P x I`, so every light
            profile, linear light profile and pixelization reconstructs the true sky `I`: the
            transformer applies `P` in its forward transforms and the sparse operator carries it
            (as `primary_beam_slim`) for the sparse (w-tilde) inversion. The dirty image, dirty
            beam and w-tilde precision operator do not depend on `P`. A warning is emitted if any
            unmasked value of `P` is 0 (source pixels seen only there are unconstrained by the
            data and set by the regularization); no floor is applied. `None` (default) applies no
            primary beam.
        setup
            The compute setup (an `aa.Setup` or a setup_id string) this dataset is evaluated with, stored as
            `dataset.setup` and carried by `apply_sparse_operator` and `apply_sparse_operator_from_chunks`. A
            setup with `transformer="nufft"` replaces a `transformer_class` which is not a `TransformerNUFFT`
            class with `TransformerNUFFT`, and any setup supersedes the >10,000-visibility DFT check. The sparse
            operator a setup names is attached by `apply_setup()`, not here.

        Array-free datasets
        -------------------
        `data`, `noise_map` and `uv_wavelengths` may all be `None` with `transformer_class=None`
        when a `sparse_operator` carrying its `data_term` and `noise_normalization` is given:
        this is the dataset `from_stream` / `from_sparse_terms` build, on which a sparse
        (w-tilde) pixelized inversion and its `log_evidence` need no visibility arrays. Its
        `transformer` is `None`, and every quantity that needs the visibilities raises an
        `exc.DatasetException` naming the missing input.
        """
        self.real_space_mask = real_space_mask
        self.setup = setup_from(setup)

        if (
            self.setup is not None
            and self.setup.transformer == "nufft"
            and isinstance(transformer_class, type)
            and not issubclass(transformer_class, TransformerNUFFT)
        ):
            transformer_class = TransformerNUFFT

        super().__init__(
            data=data,
            noise_map=noise_map,
            over_sample_size_lp=1,
            over_sample_size_pixelization=1,
        )

        self.uv_wavelengths = uv_wavelengths

        self.primary_beam = primary_beam
        self.primary_beam_slim = (
            None
            if primary_beam is None
            else primary_beam_slim_from(primary_beam=primary_beam, mask=real_space_mask)
        )

        if self.primary_beam_slim is not None and np.any(self.primary_beam_slim == 0.0):
            warnings.warn(
                f"The primary beam of this Interferometer is 0 at "
                f"{int(np.sum(self.primary_beam_slim == 0.0))} unmasked real-space pixel(s). The "
                f"data carry no information about the sky there, so the curvature matrix of an "
                f"inversion is rank-deficient for any source pixel seen only through those pixels "
                f"(its value is then set by the regularization). No floor is applied; consider "
                f"masking the pixels where the primary beam is 0."
            )

        if uv_wavelengths is not None and transformer_class is not None:
            self.transformer = transformer_class(
                uv_wavelengths=uv_wavelengths,
                real_space_mask=real_space_mask,
            )
            # The dataset is the source of truth for the primary beam: the transformer is
            # replaced by a (shallow) copy carrying it, so a transformer shared through a
            # `transformer_class` lambda is never modified.
            self.transformer = self.transformer.with_primary_beam(
                self.primary_beam_slim
            )
        else:
            self.transformer = None

        self.grids = GridsDataset(
            mask=self.real_space_mask,
            over_sample_size_lp=self.over_sample_size_lp,
            over_sample_size_pixelization=self.over_sample_size_pixelization,
        )

        self.sparse_operator = sparse_operator
        self.sparse_terms = sparse_terms

        # The operator `sparse_operator_for` built lazily, if any, and whether it has warned that
        # the real and imaginary noise differ; private, so they never change what an attached
        # `sparse_operator` means.
        self._lazy_sparse_operator = None
        self._lazy_sparse_operator_noise_warned = False

        if sparse_operator is not None and self.primary_beam_slim is not None:
            if getattr(sparse_operator, "primary_beam_slim", None) is None:
                self.sparse_operator = dataclasses.replace(
                    sparse_operator, primary_beam_slim=self.primary_beam_slim
                )

        if (
            raise_error_dft_visibilities_limit
            and self.setup is None
            and self.uv_wavelengths is not None
        ):
            if (
                self.uv_wavelengths.shape[0] > 10000
                and transformer_class == TransformerDFT
            ):
                raise exc.DatasetException(
                    """
                    Interferometer datasets with more than 10,000 visibilities should use the TransformerNUFFT class for 
                    efficient Fourier transforms between real and uv-space. The DFT (Discrete Fourier Transform) is too slow for 
                    large datasets.
                    
                    If you are certain you want to use the TransformerDFT class, you can disable this error by passing 
                    the input `raise_error_dft_visibilities_limit=False` when loading the Interferometer dataset.
                    """
                )

    @property
    def sky_frame(self) -> str:
        """
        Always ``"unknown"``: there is no north-up import of a real-space mask or primary beam yet (north-up
        phase 2c), so an interferometer fit is never tagged with a frame, even when its real-space mask was loaded
        north-up.
        """
        return "unknown"

    @classmethod
    def from_fits(
        cls,
        data_path,
        noise_map_path,
        uv_wavelengths_path,
        real_space_mask,
        visibilities_hdu=0,
        noise_map_hdu=0,
        uv_wavelengths_hdu=0,
        transformer_class=TransformerNUFFT,
        raise_error_dft_visibilities_limit: bool = True,
        primary_beam_path=None,
        primary_beam_hdu=0,
        setup: Optional[Union[Setup, str]] = None,
        orientation: Optional[str] = None,
    ):
        """
        Load an interferometer dataset from multiple .fits files.

        The visibilities (complex-valued Fourier-space data), noise map and uv_wavelengths (baseline
        coordinates) are each loaded from separate .fits files. A real-space mask defining the sky
        region used for Fourier transforms must be supplied separately.

        The visibilities are assumed to be stored as a 2D array of shape (total_visibilities, 2) where
        column 0 is the real component and column 1 is the imaginary component. The noise map has the
        same shape. The uv_wavelengths are a 2D array of shape (total_visibilities, 2) with columns
        corresponding to the (u, v) baseline coordinates in units of wavelengths.

        Parameters
        ----------
        data_path
            The path to the .fits file containing the visibility data
            (e.g. '/path/to/visibilities.fits').
        noise_map_path
            The path to the .fits file containing the visibility noise map
            (e.g. '/path/to/noise_map.fits').
        uv_wavelengths_path
            The path to the .fits file containing the (u, v) baseline coordinates in units of
            wavelengths (e.g. '/path/to/uv_wavelengths.fits').
        real_space_mask
            A `Mask2D` defining the real-space region of the sky that contains signal. This mask
            determines the pixel grid used by the Fourier transformer and the coordinate grids
            associated with the dataset.
        visibilities_hdu
            The HDU index in the visibilities .fits file from which data is loaded.
        noise_map_hdu
            The HDU index in the noise map .fits file from which data is loaded.
        uv_wavelengths_hdu
            The HDU index in the uv_wavelengths .fits file from which data is loaded.
        transformer_class
            The class of the Fourier Transform which maps images from real space to Fourier space
            visibilities. Defaults to `TransformerNUFFT` for efficiency with large datasets.
        raise_error_dft_visibilities_limit
            If True (default), raise a `DatasetException` when ``transformer_class`` is
            `TransformerDFT` and the dataset has more than 10,000 visibilities. Set to False to
            opt into the slow DFT path at ALMA-scale (e.g. when profiling the JAX-traceable
            DFT path before a JIT-friendly NUFFT is available).
        primary_beam_path
            The path to a .fits file containing the primary beam image, of the native shape of
            `real_space_mask` (see `Interferometer`'s `primary_beam`). `None` (default) loads no
            primary beam.
        primary_beam_hdu
            The HDU index in the primary beam .fits file from which it is loaded.
        orientation
            How the rows of the primary beam image map to memory rows, as for `Array2D.from_fits` (see
            `autoarray.structures.arrays.orientation`): `None` (default, the configured default: `"wcs"`, so a
            beam written by PyAutoArray loads as stored and one with a WCS loads north-up), `"wcs"`, `"native"` or
            `"north_up"`. The visibilities, noise-map and uv_wavelengths are tables, never reoriented.
        setup
            The compute setup recorded on the dataset (see `Interferometer`); it decides the transformer and
            supersedes the >10,000-visibility DFT check. Call `apply_setup()` to attach its sparse operator.

        Returns
        -------
        Interferometer
            The interferometer dataset loaded from the .fits files.
        """

        visibilities = Visibilities.from_fits(file_path=data_path, hdu=visibilities_hdu)

        noise_map = VisibilitiesNoiseMap.from_fits(
            file_path=noise_map_path, hdu=noise_map_hdu
        )

        uv_wavelengths = ndarray_via_fits_from(
            file_path=uv_wavelengths_path, hdu=uv_wavelengths_hdu
        )

        primary_beam = None

        if primary_beam_path is not None:
            from astropy.io import fits

            from autonerves.fitsable import ndarray_via_hdu_from
            from autoarray.structures.arrays import orientation as orientation_util

            # The file is opened once, for both the pixels and the header (it may be a one-shot stream).
            with fits.open(primary_beam_path) as hdu_list:
                primary_beam = ndarray_via_hdu_from(hdu_list[primary_beam_hdu])
                primary_beam_header = hdu_list[primary_beam_hdu].header.copy()

            rows_flipped, _ = orientation_util.rows_flipped_and_sky_frame_from(
                orientation=orientation,
                header=primary_beam_header,
            )

            if rows_flipped:
                primary_beam = orientation_util.array_2d_rows_flipped_from(
                    array=primary_beam
                )

        return Interferometer(
            real_space_mask=real_space_mask,
            data=visibilities,
            noise_map=noise_map,
            uv_wavelengths=uv_wavelengths,
            transformer_class=transformer_class,
            raise_error_dft_visibilities_limit=raise_error_dft_visibilities_limit,
            primary_beam=primary_beam,
            setup=setup,
        )

    @classmethod
    def from_sparse_terms(
        cls,
        terms: "inversion_interferometer_util.SparseTerms",
        real_space_mask: Mask2D,
        *,
        batch_size: int = 128,
        primary_beam=None,
    ) -> "Interferometer":
        """
        Build an array-free `Interferometer` from an accumulated `SparseTerms` record.

        The returned dataset carries no visibility arrays: `data`, `noise_map`,
        `uv_wavelengths` and `transformer` are all `None`. It carries the
        `InterferometerSparseOperator` built from `terms` (with its cached `data_term` and
        `noise_normalization`) and `terms` itself (as `sparse_terms`), which is everything a
        sparse (w-tilde) pixelized inversion and its `log_evidence` read, so a fit on it
        equals one on the in-memory `apply_sparse_operator()` dataset. Quantities that need
        the visibilities (`amplitudes`, `dirty_image`, residual maps of a fit, ...) raise an
        `exc.DatasetException`; the naturally weighted `dirty_image_natural` and `dirty_beam`
        are available from the terms.

        Parameters
        ----------
        terms
            The accumulated sums of every visibility the dataset represents (e.g. from
            `inversion_interferometer_util.sparse_terms_from_chunks`).
        real_space_mask
            The real-space `Mask2D` the terms were accumulated on.
        batch_size
            The number of source-pixel columns processed per batch by the sparse operator.
        primary_beam
            The primary beam on `real_space_mask` (see `Interferometer`). The `SparseTerms` do
            not depend on it, so the same terms serve any primary beam; it is carried on the
            sparse operator as `primary_beam_slim`.
        """
        shape_native = getattr(terms, "shape_native", None)

        if shape_native is not None and tuple(shape_native) != tuple(
            real_space_mask.shape_native
        ):
            raise exc.DatasetException(
                f"The SparseTerms were accumulated on a real-space mask of shape_native "
                f"{tuple(shape_native)} but `from_sparse_terms` was given a mask of shape_native "
                f"{tuple(real_space_mask.shape_native)}."
            )

        # Exact equality of the float tuples (as `SparseTerms.__add__` uses): the recorded
        # values are copied from a `Mask2D`, so the same mask reproduces them bit-for-bit.
        for name in ("pixel_scales", "origin"):
            value_terms = getattr(terms, name, None)

            if value_terms is None:
                continue

            value_terms = tuple(float(value) for value in value_terms)
            value_mask = tuple(float(value) for value in getattr(real_space_mask, name))

            if value_terms != value_mask:
                raise exc.DatasetException(
                    f"The SparseTerms were accumulated on a real-space mask of {name} "
                    f"{value_terms} but `from_sparse_terms` was given a mask of {name} "
                    f"{value_mask}."
                )

        # Same geometry is not enough: the terms of a mask with different masked pixels hold a
        # dirty image and kernel over different pixels.
        mask_fingerprint = getattr(terms, "mask_fingerprint", None)

        if mask_fingerprint is not None:
            fingerprint_mask = inversion_interferometer_util.mask_fingerprint_from(
                real_space_mask
            )

            if str(mask_fingerprint) != fingerprint_mask:
                raise exc.DatasetException(
                    f"The SparseTerms were accumulated on a real-space mask with fingerprint "
                    f"{mask_fingerprint} but `from_sparse_terms` was given a mask with "
                    f"fingerprint {fingerprint_mask}: the masks have the same shape_native, "
                    f"pixel_scales and origin but mask different pixels."
                )

        sparse_operator = InterferometerSparseOperator.from_sparse_terms(
            terms,
            real_space_mask=real_space_mask,
            batch_size=batch_size,
            primary_beam_slim=(
                None
                if primary_beam is None
                else primary_beam_slim_from(
                    primary_beam=primary_beam, mask=real_space_mask
                )
            ),
        )

        return cls(
            data=None,
            noise_map=None,
            uv_wavelengths=None,
            real_space_mask=real_space_mask,
            transformer_class=None,
            sparse_operator=sparse_operator,
            sparse_terms=terms,
            primary_beam=primary_beam,
        )

    @classmethod
    def from_stream(
        cls,
        chunks,
        real_space_mask: Mask2D,
        *,
        transformer_class=TransformerNUFFT,
        method: str = "nufft",
        eps: Optional[float] = None,
        chunk_size: Optional[int] = None,
        chunk_k: int = 2048,
        use_jax: bool = False,
        show_progress: bool = False,
        batch_size: int = 128,
        phase_centre: Optional[Tuple[float, float]] = None,
        pool_noise_map: bool = False,
        oversample: Optional[int] = None,
        oversample_pad: float = 0.25,
        primary_beam=None,
    ) -> "Interferometer":
        """
        Build an array-free `Interferometer` by accumulating a stream of visibility chunks,
        never holding the full visibility arrays.

        `chunks` is any iterable (a list, or a generator reading from disk) of
        `(uv_wavelengths, data, noise_map)` triples, with the contract of
        `apply_sparse_operator_from_chunks`. They are reduced one at a time by
        `inversion_interferometer_util.sparse_terms_from_chunks` into a `SparseTerms` record,
        which `from_sparse_terms` turns into the dataset; peak memory is set by the chunk size,
        not the dataset size.

        The sparse terms assume every visibility has equal real and imaginary noise sigma: the
        precision operator and dirty beam are built from the real-part sigma alone. By default
        a chunk with unequal sigmas raises. For thermal noise a difference usually comes from
        the noise estimator (1-2 % when estimated by differencing adjacent visibilities); pass
        `pool_noise_map=True` to pool each chunk's sigmas in quadrature,
        `sigma^2 = (sigma_real^2 + sigma_imag^2) / 2` (which preserves the total variance),
        or pool them yourself before handing the chunks over with
        `inversion_interferometer_util.noise_map_pooled_from`. Pooling is approximate when the
        sigmas genuinely differ (the sparse curvature then drops the `cos(a + b)` term of the
        unequal weights; see `sparse_terms_from_chunks`), and the pooled `noise_normalization`
        differs from the unpooled one, so do not compare log-evidences of a pooled and an
        unpooled fit.

        Parameters
        ----------
        chunks
            The `(uv_wavelengths, data, noise_map)` chunks.
        real_space_mask
            The real-space `Mask2D` the terms are accumulated on.
        transformer_class, method, eps, chunk_size, chunk_k, use_jax, show_progress
            Passed to `sparse_terms_from_chunks`.
        batch_size
            The number of source-pixel columns processed per batch by the sparse operator.
        phase_centre
            The `(y, x)` phase-centre shift in arcseconds applied to every chunk's
            visibilities, `d' = d * exp(+2 pi i (u * x0 + v * y0))` (radians), so a source at
            `(y0, x0)` lands at the image origin; recorded as `sparse_terms.phase_centre`.
            `None` applies no shift (recorded as `(0.0, 0.0)`). See
            `sparse_terms_from_chunks`.
        pool_noise_map
            If `True`, pool every chunk's real and imaginary noise sigma in quadrature before
            forming the terms instead of raising on unequal sigmas, logging the median and
            maximum difference once (a warning when the median exceeds 25 %). See
            `sparse_terms_from_chunks`.
        oversample, oversample_pad
            If `oversample=q` (a positive even integer) is set, also accumulate the fine
            precision-operator and dirty-image grids `q` times finer than the image pixel, for
            components analytic in the uv-plane (points, small Gaussians); they are carried on
            `sparse_terms` (`precision_operator_fine`, `dirty_image_fine`) and need the NUFFT
            transformer. Memory grows as `q^2` (~5-6 GB peak at 400 pixels, `q = 8`); see
            `sparse_terms_from_chunks`, "Fine grids".
        primary_beam
            The primary beam on `real_space_mask` (see `Interferometer`), passed to
            `from_sparse_terms`. The accumulated terms do not depend on it.

        Raises
        ------
        exc.DatasetException
            If any chunk has unequal real and imaginary noise sigma and `pool_noise_map` is
            `False`.
        """
        if disable_jax():
            use_jax = False

        terms = inversion_interferometer_util.sparse_terms_from_chunks(
            chunks,
            real_space_mask=real_space_mask,
            transformer_class=transformer_class,
            method=method,
            eps=eps,
            chunk_size=chunk_size,
            chunk_k=chunk_k,
            use_jax=use_jax,
            show_progress=show_progress,
            phase_centre=phase_centre,
            pool_noise_map=pool_noise_map,
            oversample=oversample,
            oversample_pad=oversample_pad,
        )

        return cls.from_sparse_terms(
            terms,
            real_space_mask=real_space_mask,
            batch_size=batch_size,
            primary_beam=primary_beam,
        )

    @property
    def is_array_free(self) -> bool:
        """
        `True` for a dataset built by `from_stream` / `from_sparse_terms`, which carries no
        visibility arrays (`data`, `noise_map`, `uv_wavelengths`) and no transformer.
        """
        return self.data is None and self.uv_wavelengths is None

    def _require(self, quantity: str, *names: str):
        """
        Raise a typed `exc.DatasetException` if any of the named inputs of this dataset is
        `None`, i.e. this is an array-free dataset and `quantity` cannot be computed.
        """
        missing = [name for name in names if getattr(self, name) is None]

        if missing:
            raise exc.DatasetException(
                f"This Interferometer is array-free (built by from_stream / from_sparse_terms) "
                f"and has no {' / '.join(missing)}; `{quantity}` is unavailable. Use the "
                f"in-memory constructor (`Interferometer(data=..., noise_map=..., "
                f"uv_wavelengths=..., ...)`) if you need it."
            )

    def apply_sparse_operator(
        self,
        nufft_precision_operator=None,
        batch_size: int = 128,
        method: str = "nufft",
        eps: Optional[float] = None,
        nufft_chunk_size: Optional[int] = None,
        chunk_k: int = 2048,
        show_progress: bool = False,
        show_memory: bool = False,
        use_jax: bool = False,
        pool_noise_map: bool = False,
    ):
        """
        Precompute the NUFFT precision operator for efficient pixelized source reconstruction.

        The sparse linear algebra formalism precomputes the Fourier Transform response matrix for all
        visibility baselines, enabling fast repeated evaluation during model fitting. This avoids
        recomputing the full NUFFT on every likelihood call.

        The resulting `InterferometerSparseOperator` is stored on the returned `Interferometer` dataset
        and is used automatically by `FitInterferometer` when performing pixelized reconstructions via
        the inversion module.

        The backend the operator is *applied* with follows the inversion's `xp` (NumPy/scipy for
        `xp=np`, JAX for `xp=jnp`); `use_jax` below only selects the backend that *builds* the
        preload, and never puts JAX on a NumPy fit's application path. With the default
        `use_jax=False` the whole call -- precision operator and dirty image, both on `finufft` --
        never imports JAX, so a NumPy fit does not start XLA before a multiprocessing search forks
        its workers.

        The default builder (`method="nufft"`) computes the precision operator as a type-1 NUFFT, so
        it costs `O(N_vis * nspread^2 + M log M)` for `M = 4 * Ny * Nx` — seconds even at a million
        visibilities. The brute-force builders (`method="numpy"` / `"jax"`) are `O(N_vis * N_pix)`
        and can take minutes to hours; they are kept as the reference the NUFFT builder is pinned
        against. Either way the result can be cached to disk and reloaded via
        `nufft_precision_operator=`.

        Parameters
        ----------
        nufft_precision_operator
            An already computed NUFFT precision matrix for this dataset (e.g. loaded from disk via
            `np.load`) to avoid an expensive recomputation. If `None` it is computed from scratch
            by calling `psf_precision_operator_from()`.
        batch_size
            The number of real-space pixels processed per batch when building the sparse operator.
            Reducing this lowers peak memory usage at the cost of speed.
        method
            Which builder computes the precision operator: `"nufft"` (default, the type-1 NUFFT),
            `"numpy"` or `"jax"` (the brute-force reference builders).
        eps
            The requested NUFFT precision of the `"nufft"` builder. `None` takes the transformer's
            own `eps` when it is a `TransformerNUFFT`, else `1e-12`.
        nufft_chunk_size
            The visibility chunk size of the `"nufft"` builder, a memory ceiling rather than an
            optimisation. `None` takes the transformer's own `chunk_size` when it is a
            `TransformerNUFFT`, else no chunking.
        chunk_k
            The number of visibilities processed per chunk by the brute-force builders when computing
            the NUFFT precision matrix inside `psf_precision_operator_from()`. Reducing this lowers
            peak memory usage.
        show_progress
            If `True`, a progress bar is displayed while computing the NUFFT precision matrix.
        show_memory
            If `True`, memory usage statistics are printed while computing the NUFFT precision matrix.
        use_jax
            Selects the backend that builds the precision operator. Under the default
            `method="nufft"`, `False` runs the type-1 NUFFT on `finufft` (CPU, no JAX) and
            `True` on `nufftax` (JAX); both are fast paths. Under `method="numpy"`, `True` runs
            the JAX brute force (equivalent to `method="jax"`). The dirty image is always formed
            on the NumPy path (`finufft`), whatever this says.

            `PYAUTO_DISABLE_JAX=1` overrides this to `False`. That variable is a
            harness-level switch, not a preference: it is the documented way to force the
            NumPy path (the workspace `start_here` guides name it beside `use_jax=False`),
            and the smoke profiles set it so a fast run does not pay a JIT compile. An
            explicit `use_jax=True` in a script -- which is the right thing for a script
            demonstrating the production path to say -- must therefore not defeat it, or
            the harness pays 2.3-3.2 s of compile for a backend it asked to disable. (The
            `"nufft"` builder then runs on `finufft`, which is not JAX; only if `finufft` is
            missing does the switch demote it to the NumPy brute force inside
            `nufft_precision_operator_from`.)
        pool_noise_map
            If `True`, pool the real and imaginary noise sigma of every visibility in
            quadrature, `sigma^2 = (sigma_real^2 + sigma_imag^2) / 2`, before building the
            operator, instead of raising on unequal sigmas (see "Precondition" below). The
            returned dataset carries the pooled `noise_map`.

        Precondition
        ------------
        Every visibility must have equal real and imaginary noise sigma
        (`noise_map.real == noise_map.imag`). The sparse operator's precision operator
        `W~ = Re(F^H W F)` is built from the real-part sigma alone (see
        `psf_precision_operator_from`, which passes `noise_map_real` to
        `nufft_precision_operator_from`), a reduction that is exact only under that
        equality. With unequal sigmas the sparse curvature matrix silently disagrees with
        the dense `InversionInterferometerMapping` path, so by default this method raises a
        `DatasetException` rather than returning a wrong operator.

        For thermal noise the real and imaginary parts of one visibility have the same
        variance, so a measured difference usually comes from the noise estimator (1-2 % when
        the noise is estimated by differencing adjacent visibilities). `pool_noise_map=True`
        pools the two in quadrature (which preserves the total variance) and logs the median
        and maximum difference once: an info line up to a 25 % median difference, a warning
        above it, where the difference may be real. The equivalent by hand is building the
        dataset with `noise_map=inversion_interferometer_util.noise_map_pooled_from(noise_map)`.

        Pooling is approximate when the sigmas genuinely differ: with per-visibility weights
        `w_r`, `w_i` the exact curvature is `sum wbar cos(a - b) + dw cos(a + b)`
        (`wbar = (w_r + w_i) / 2`, `dw = (w_r - w_i) / 2`) and `W~` holds only the
        `cos(a - b)` part, so the dense `InversionInterferometerMapping` path (no
        `apply_sparse_operator`) remains the exact one. The returned dataset carries the pooled
        `noise_map`, so the dense residual and chi-squared maps and the cached sparse
        `data_term` / `noise_normalization` describe the same noise model. The pooled
        `noise_normalization` differs from the unpooled one, so do not compare the
        log-evidences of a pooled and an unpooled fit of the same data.

        Returns
        -------
        Interferometer
            A new `Interferometer` dataset with the precomputed `InterferometerSparseOperator` attached,
            enabling efficient pixelized source reconstruction via the sparse linear algebra formalism.
            With `pool_noise_map=True` its `noise_map` is the pooled one.

        Raises
        ------
        exc.DatasetException
            If any visibility has unequal real and imaginary noise sigma and `pool_noise_map`
            is `False`.
        """

        # `use_jax` selects the builder's backend (`finufft` vs `nufftax` under `"nufft"`, the
        # NumPy vs JAX brute force under `"numpy"`), so this clears it before it can put the
        # build on JAX under the kill switch.
        if disable_jax():
            use_jax = False

        self._require(
            "apply_sparse_operator",
            "data",
            "noise_map",
            "uv_wavelengths",
            "transformer",
        )

        if pool_noise_map:
            # Every term is built from the pooled dataset, and it is the pooled dataset that is
            # returned, so the dense residual / chi-squared maps and the cached sparse
            # `data_term` / `noise_normalization` describe the same noise model.
            noise_map = np.asarray(self.noise_map.array, dtype=np.complex128)

            pooling_record = inversion_interferometer_util._NoiseMapPoolingRecord()
            pooling_record.add(noise_map)

            dataset_pooled = Interferometer(
                real_space_mask=self.real_space_mask,
                data=self.data,
                noise_map=VisibilitiesNoiseMap(
                    visibilities=inversion_interferometer_util.noise_map_pooled_from(
                        noise_map
                    )
                ),
                uv_wavelengths=self.uv_wavelengths,
                transformer_class=lambda uv_wavelengths, real_space_mask: self.transformer,
                primary_beam=self.primary_beam,
                setup=self.setup,
            )

            pooling_record.log()

            return dataset_pooled.apply_sparse_operator(
                nufft_precision_operator=nufft_precision_operator,
                batch_size=batch_size,
                method=method,
                eps=eps,
                nufft_chunk_size=nufft_chunk_size,
                chunk_k=chunk_k,
                show_progress=show_progress,
                show_memory=show_memory,
                use_jax=use_jax,
            )

        inversion_interferometer_util.check_noise_map_real_imag_equal(self.noise_map)

        if nufft_precision_operator is None:

            logger.info("INTERFEROMETER - Computing NUFFT Precision Operator.")

            n_vis = self.uv_wavelengths.shape[0]
            n_pix = self.real_space_mask.pixels_in_mask

            if method != "nufft":
                logger.info(
                    f"INTERFEROMETER - The precision operator is being built by a brute-force "
                    f"builder, which is O(N_vis x N_pix) = O({n_vis * n_pix:.1e}) and can take "
                    f"minutes to hours. The default `method='nufft'` builds the same array as a "
                    f"type-1 NUFFT in seconds."
                )

            if isinstance(self.transformer, TransformerDFT):
                # This is about the transformer, not the precision operator: the operator is
                # built by `nufft_precision_operator_from` either way and does not go through
                # the transformer at all. The DFT transformer allocates O(N_vis x N_pix) for
                # every subsequent transform, which is what becomes infeasible at scale --
                # extrapolating a measured 446 MB at N_vis=4e3 / N_pix=1e4 gives ~109 GB at a
                # million visibilities, whereas `TransformerNUFFT` allocates nothing beyond its
                # working buffers. Below `N_vis x N_pix ~ 1e7` the DFT is the faster transform
                # (0.2-0.7x the NUFFT time) and there is nothing to warn about.
                if n_vis * n_pix > 10**7:
                    logger.info(
                        f"INTERFEROMETER - This dataset uses `TransformerDFT` at "
                        f"N_vis x N_pix = {n_vis * n_pix:.1e}, above the ~1e7 crossover where "
                        f"`TransformerNUFFT` transforms faster (1.2-1.9x at 1e7-1e8); above ~1e8 "
                        f"the DFT's O(N_vis x N_pix) allocation makes it infeasible rather than "
                        f"merely slow. The two agree to ~3e-13 relative."
                    )

            nufft_precision_operator = self.psf_precision_operator_from(
                method=method,
                eps=eps,
                nufft_chunk_size=nufft_chunk_size,
                chunk_k=chunk_k,
                show_progress=show_progress,
                show_memory=show_memory,
                use_jax=use_jax,
            )

        dirty_image = self.transformer.image_from(
            visibilities=self.data.real * self.noise_map.real**-2.0
            + 1j * self.data.imag * self.noise_map.imag**-2.0,
        )

        # The two visibility-sum scalars of the likelihood, reduced once here so that neither
        # `fast_chi_squared` (term 3) nor `FitInterferometer.noise_normalization` reduces over
        # the visibility arrays on every likelihood call. The expressions are the ones those
        # two reductions use, so the cached values are bit-for-bit what they would compute.
        # Promote local copies to complex128 so the one-shot `data_term` equals
        # `sparse_terms_from_chunks`, which promotes every chunk to complex128.
        data_c128 = np.asarray(self.data.array, dtype=np.complex128)
        noise_c128 = np.asarray(self.noise_map.array, dtype=np.complex128)
        data_term = float(
            np.sum(data_c128.real**2.0 / noise_c128.real**2.0)
            + np.sum(data_c128.imag**2.0 / noise_c128.imag**2.0)
        )
        noise_normalization = float(
            fit_util.noise_normalization_complex_from(noise_map=self.noise_map.array)
        )

        sparse_operator = inversion_interferometer_util.InterferometerSparseOperator.from_nufft_precision_operator(
            nufft_precision_operator=nufft_precision_operator,
            dirty_image=dirty_image.array,
            batch_size=batch_size,
            data_term=data_term,
            noise_normalization=noise_normalization,
            primary_beam_slim=self.primary_beam_slim,
        )

        return Interferometer(
            real_space_mask=self.real_space_mask,
            data=self.data,
            noise_map=self.noise_map,
            uv_wavelengths=self.uv_wavelengths,
            transformer_class=lambda uv_wavelengths, real_space_mask: self.transformer,
            sparse_operator=sparse_operator,
            primary_beam=self.primary_beam,
            setup=self.setup,
        )

    def apply_sparse_operator_from_chunks(
        self,
        chunks,
        *,
        batch_size: int = 128,
        **accumulator_kwargs,
    ):
        """
        Build the sparse operator by accumulating the visibilities one chunk at a time, rather
        than from this dataset's resident arrays in one shot.

        This is the chunked counterpart of `apply_sparse_operator`: every quantity the sparse
        likelihood needs from the visibilities -- the NUFFT precision operator `W~`, the
        noise-weighted dirty image, `sum(d^2 / sigma^2)` and `sum(log(2 pi sigma^2))` -- is a sum
        over visibilities, so it is accumulated per chunk by
        `inversion_interferometer_util.sparse_terms_from_chunks` into a `SparseTerms` record and
        turned into an `InterferometerSparseOperator` by
        `InterferometerSparseOperator.from_sparse_terms`. The result equals
        `apply_sparse_operator()` to summation order (verified at `rtol=1e-12` by the test
        suite), and the operator carries both scalars, so a fit on it never reduces over the
        visibility arrays in its likelihood.

        Chunk contract
        --------------
        `chunks` is any iterable (a list, or a generator reading from disk) of
        `(uv_wavelengths, data, noise_map)` triples of `K` visibilities each, where `K` may
        differ per chunk: `uv_wavelengths` a real `(K, 2)` array in wavelengths, `data` and
        `noise_map` a `Visibilities`, a complex `(K,)` array or a real `(K, 2)` array of
        (real, imag) columns. Every chunk must have equal real and imaginary noise sigma
        (checked per chunk), the assumption the sparse operator rests on (see
        `apply_sparse_operator`, "Precondition"). `pool_noise_map=True` is refused here: the
        returned dataset retains this dataset's unpooled `noise_map`, which would then describe
        a different noise model from the operator. Pool the dataset itself first (build it
        with `noise_map=inversion_interferometer_util.noise_map_pooled_from(noise_map)` and
        take the chunks from it), or use `Interferometer.from_stream(..., pool_noise_map=True)`
        (array-free, no retained noise-map). The chunks must together be exactly this
        dataset's visibilities (in any order) for the returned dataset to be self-consistent
        -- this method does not check that.

        Memory
        ------
        The accumulation holds one chunk at a time, so its peak memory is set by the chunk
        size, not the dataset size. Holding the visibilities costs at least 48 B/visibility
        (`data` and `noise_map` complex128, 16 B each; `uv_wavelengths` 2 x float64, 16 B), before
        the transformer's own per-visibility state. Measured in pyuvimage on the same
        accumulation (peak RSS over baseline, 400-pixel image, 4096-visibility chunks, fresh
        process each; Discussion #13):

        ======  ======================  =========================
        N_vis   peak RSS of the stream  resident if held (48 B/vis)
        ======  ======================  =========================
        5e5     36 MB                   24 MB
        1e6     36 MB                   48 MB
        2e6     36 MB                   96 MB
        4e6     36 MB                   192 MB
        ======  ======================  =========================

        i.e. flat across 8x, while the in-memory path grows linearly (~10 GB at 2e8
        visibilities, a real ALMA MFS cube).

        This method returns a dataset of the same shape as `apply_sparse_operator` -- this
        dataset's `data`, `noise_map`, `uv_wavelengths` and transformer are retained, because
        the visualizer, `save_attributes`/aggregator and dirty-image outputs still read them.
        Dropping them (an array-free `Interferometer` built straight from a chunk stream) is a
        follow-up that needs its own dataset contract; this method is the seam it builds on.

        Parameters
        ----------
        chunks
            The `(uv_wavelengths, data, noise_map)` chunks.
        batch_size
            The number of source-pixel columns processed per batch by the sparse operator.
        accumulator_kwargs
            Passed to `sparse_terms_from_chunks` (`transformer_class`, `method`, `eps`,
            `chunk_size`, `chunk_k`, `use_jax`, `show_progress`, and `oversample` /
            `oversample_pad`, which also accumulate the fine grids onto the returned dataset's
            `sparse_terms`). `phase_centre` is rejected:
            it would shift the operator's terms but not this dataset's retained `data`, so the
            two would describe different phase centres; use `Interferometer.from_stream`
            (array-free, no retained data) to stream with a phase-centre shift.
            `pool_noise_map=True` is rejected for the same reason (see "Chunk contract").
            When not given, `transformer_class`, `eps` and `chunk_size` follow this dataset's
            transformer (the same defaults `psf_precision_operator_from` takes), so the
            accumulated terms match `apply_sparse_operator()`.

        Returns
        -------
        Interferometer
            A new `Interferometer` dataset with the accumulated `InterferometerSparseOperator`
            attached.

        Raises
        ------
        exc.DatasetException
            If any chunk has unequal real and imaginary noise sigma, or a `phase_centre` or
            `pool_noise_map=True` is passed.
        """
        if accumulator_kwargs.get("phase_centre") is not None:
            raise exc.DatasetException(
                "Interferometer.apply_sparse_operator_from_chunks does not take a "
                "`phase_centre`: it would shift the sparse operator's dirty image and "
                "`data_term` but not this dataset's retained `data`, so the two would describe "
                "different phase centres and give contradictory likelihoods. Use "
                "`Interferometer.from_stream(..., phase_centre=...)`, which builds an "
                "array-free dataset with no retained visibilities."
            )

        if accumulator_kwargs.get("pool_noise_map", False):
            raise exc.DatasetException(
                "Interferometer.apply_sparse_operator_from_chunks does not take "
                "`pool_noise_map=True`: it would build the sparse operator from the pooled "
                "noise-map but retain this dataset's unpooled `noise_map`, so the two would "
                "describe different noise models and give contradictory likelihoods. Pool the "
                "dataset first -- `Interferometer(..., noise_map="
                "inversion_interferometer_util.noise_map_pooled_from(noise_map))`, with the "
                "chunks taken from it -- or use `Interferometer.from_stream(..., "
                "pool_noise_map=True)`, which builds an array-free dataset with no retained "
                "noise-map."
            )

        if disable_jax() and accumulator_kwargs.get("use_jax", False):
            accumulator_kwargs["use_jax"] = False

        self._require("apply_sparse_operator_from_chunks", "transformer")

        transformer = self.transformer

        if isinstance(transformer, TransformerNUFFT):
            accumulator_kwargs.setdefault("eps", transformer.eps)
            accumulator_kwargs.setdefault("chunk_size", transformer.chunk_size)

            if "transformer_class" not in accumulator_kwargs:
                transformer_eps = transformer.eps
                transformer_chunk_size = transformer.chunk_size

                def transformer_class(uv_wavelengths, real_space_mask):
                    return TransformerNUFFT(
                        uv_wavelengths=uv_wavelengths,
                        real_space_mask=real_space_mask,
                        eps=transformer_eps,
                        chunk_size=transformer_chunk_size,
                    )

                accumulator_kwargs["transformer_class"] = transformer_class
        else:
            accumulator_kwargs.setdefault("transformer_class", type(transformer))

        terms = inversion_interferometer_util.sparse_terms_from_chunks(
            chunks, real_space_mask=self.real_space_mask, **accumulator_kwargs
        )

        sparse_operator = inversion_interferometer_util.InterferometerSparseOperator.from_sparse_terms(
            terms,
            real_space_mask=self.real_space_mask,
            batch_size=batch_size,
            primary_beam_slim=self.primary_beam_slim,
        )

        return Interferometer(
            real_space_mask=self.real_space_mask,
            data=self.data,
            noise_map=self.noise_map,
            uv_wavelengths=self.uv_wavelengths,
            transformer_class=lambda uv_wavelengths, real_space_mask: self.transformer,
            sparse_operator=sparse_operator,
            sparse_terms=terms,
            primary_beam=self.primary_beam,
            setup=self.setup,
        )

    def apply_setup(
        self,
        setup: Union[Setup, str],
        **sparse_operator_kwargs,
    ) -> "Interferometer":
        """
        Apply a compute setup to the dataset, attaching the transformer and operator it names.

        - A `transformer="nufft"` setup uses `TransformerNUFFT` (the dataset is rebuilt with it
          if its transformer is not already one). Other transformer tokens (`"wtilde"`) keep the
          dataset's transformer.
        - An operator `"sparse"` setup attaches the `InterferometerSparseOperator` via
          `apply_sparse_operator()`. One operator serves both backends: the inversion applies it
          with its `xp`, so a `numba` setup takes the numba `direct_conv` route under NumPy
          (where the route's cost model picks it) and a `jax` setup the JAX FFT route. The
          operator is built with `apply_sparse_operator`'s default `use_jax=False` builder
          (`finufft`, which imports no JAX), which computes the same operator for both.
        - Any other operator (`"dense"`, `"na"`) attaches no sparse operator, dropping an
          attached one.

        A setup supersedes the >10,000-visibility DFT check of the constructor: the setup
        decides the transformer, so applying one never raises it.

        The setup is stored as `dataset.setup` and carried by `apply_sparse_operator` and
        `apply_sparse_operator_from_chunks`. The inversion factory checks the operator against
        the setup and the array backend, and raises on a mismatch.

        This method is idempotent: if the transformer and operator already match the setup,
        nothing is rebuilt (the dataset is returned as is, or as a shallow copy recording the
        new setup when its provenance differs).

        Parameters
        ----------
        setup
            The `aa.Setup`, or a setup_id string such as `"numba_cpu_sparse_fp64_wtilde"`.
        sparse_operator_kwargs
            Passed to `apply_sparse_operator()` when a sparse operator is built (e.g.
            `batch_size`, `pool_noise_map=True`).

        Returns
        -------
        Interferometer
            The dataset with the setup applied.
        """
        setup = setup_from(setup)

        needs_nufft = setup.transformer == "nufft" and not (
            self.transformer is None or isinstance(self.transformer, TransformerNUFFT)
        )
        wants_sparse = setup.operator == "sparse"
        has_sparse = self.sparse_operator is not None

        if not needs_nufft and wants_sparse == has_sparse:
            if self.setup == setup:
                return self
            dataset = copy.copy(self)
            dataset.setup = setup
            dataset._lazy_sparse_operator = None
            return dataset

        self._require(
            "apply_setup",
            "data",
            "noise_map",
            "uv_wavelengths",
        )

        if needs_nufft:
            transformer_class = TransformerNUFFT
        else:
            transformer_class = (
                lambda uv_wavelengths, real_space_mask: self.transformer
            )

        dataset = Interferometer(
            real_space_mask=self.real_space_mask,
            data=self.data,
            noise_map=self.noise_map,
            uv_wavelengths=self.uv_wavelengths,
            transformer_class=transformer_class,
            sparse_operator=self.sparse_operator if wants_sparse else None,
            sparse_terms=self.sparse_terms if wants_sparse else None,
            primary_beam=self.primary_beam,
            setup=setup,
        )

        if wants_sparse and dataset.sparse_operator is None:
            return dataset.apply_sparse_operator(**sparse_operator_kwargs)

        return dataset

    def _lazy_chunks(self, chunk_visibilities: int):
        """
        This dataset's own visibilities as `(uv_wavelengths, data, noise_map)` chunks of at most
        `chunk_visibilities` visibilities, in the form `apply_sparse_operator_from_chunks`
        expects (complex `(K,)` data and noise-map). Together they are exactly this dataset's
        visibilities, so the accumulated operator is self-consistent with the retained arrays.
        """
        uv_wavelengths = np.asarray(self.uv_wavelengths)
        data = np.asarray(self.data.array, dtype=np.complex128)
        noise_map = np.asarray(self.noise_map.array, dtype=np.complex128)

        for start in range(0, uv_wavelengths.shape[0], chunk_visibilities):
            stop = start + chunk_visibilities
            yield uv_wavelengths[start:stop], data[start:stop], noise_map[start:stop]

    def sparse_operator_for(self, xp=np, needs_operator: bool = True, settings=None):
        """
        The sparse operator a fit of this dataset should use: the attached `sparse_operator` if
        there is one, otherwise (with the lazy policy on) the `InterferometerSparseOperator`
        (w-tilde) built by the NUFFT builder, once on first use and cached privately on this
        dataset.

        This lets calculations outside a model-fit -- a plain `FitInterferometer(dataset, ...)`,
        an aggregator reload, `analysis.fit_from(...)` before a search -- use the sparse operator
        modeling attaches eagerly (via `apply_setup()`), instead of the slow, memory-heavy dense
        mapping-matrix route. The policy is on by default (see
        `autoarray.dataset.lazy_operator.lazy_sparse_operator_enabled`); switched off
        (`lazy_sparse_operator: "off"`), this returns the attached operator or `None`.

        The build uses this dataset's own data and noise-map, as `apply_sparse_operator()` does
        (`method="nufft"`, `use_jax=False`, so it never imports JAX). Above the visibility budget
        (`lazy_operator.visibility_budget()`, 1e6 by default) it accumulates the same operator
        chunk by chunk via `apply_sparse_operator_from_chunks`, bounding the NUFFT spreader's
        gather buffer (~K x nspread^2 complex128: ~3 GB at 1e6 visibilities, ~15 GB at 5e6).

        Nothing is built, and `None` is returned, when `needs_operator` is False, the policy is
        off, `xp` is not NumPy or the noise-map is a JAX tracer, or the dataset has an explicit
        non-sparse (e.g. dense) setup. Inside a multiprocessing worker a cached operator is
        returned but none is built (workers inherit the parent's cache, as PyAutoFit evaluates one
        likelihood before forking). If the real and imaginary noise of any visibility differ the
        build is skipped with a one-time warning: the sparse operator assumes they are equal, and
        the noise-map is never pooled silently (use `apply_sparse_operator(pool_noise_map=True)`
        explicitly to pool it). An array-free dataset (no visibilities or transformer) is skipped.

        Parameters
        ----------
        xp
            The array module of the fit (`numpy` or `jax.numpy`).
        needs_operator
            Whether the fit has a pixelization, i.e. would use a sparse operator at all (False
            for, e.g., an MGE-only fit).
        settings
            The `Settings` of the fit, whose `lazy_sparse_operator` decides the policy; `None`
            reads the config.

        Returns
        -------
        The attached or lazily built sparse operator, or `None`.
        """
        if self.sparse_operator is not None:
            return self.sparse_operator

        from autoarray.dataset import lazy_operator

        reason = lazy_operator.lazy_build_blocked_reason(
            dataset=self, xp=xp, needs_operator=needs_operator, settings=settings
        )

        if reason is not None:
            return None

        # `getattr`: a dataset unpickled from before this attribute existed has none.
        cached = getattr(self, "_lazy_sparse_operator", None)

        if cached is not None:
            return cached

        if lazy_operator.in_worker_process():
            return None

        if (
            self.data is None
            or self.noise_map is None
            or self.uv_wavelengths is None
            or self.transformer is None
        ):
            logger.debug(
                "INVERSION - lazy sparse operator skipped: the dataset is array-free."
            )
            return None

        try:
            inversion_interferometer_util.check_noise_map_real_imag_equal(
                self.noise_map
            )
        except exc.DatasetException:
            if not getattr(self, "_lazy_sparse_operator_noise_warned", False):
                self._lazy_sparse_operator_noise_warned = True
                warnings.warn(
                    "The real and imaginary noise of this Interferometer's visibilities differ, "
                    "so no sparse operator is built lazily (it assumes they are equal) and fits "
                    "take the dense mapping route. The noise-map is never pooled silently: to use "
                    "the sparse operator, attach it explicitly with "
                    "`dataset.apply_sparse_operator(pool_noise_map=True)`."
                )
            return None

        n_vis = self.uv_wavelengths.shape[0]
        chunked = n_vis > lazy_operator.visibility_budget()

        start = time.perf_counter()

        if chunked:
            dataset = self.apply_sparse_operator_from_chunks(
                self._lazy_chunks(chunk_visibilities=lazy_operator.CHUNK_VISIBILITIES)
            )
        else:
            dataset = self.apply_sparse_operator()

        self._lazy_sparse_operator = dataset.sparse_operator

        logger.info(
            f"Automatic compute setup: built the w-tilde sparse operator for this dataset "
            f"({n_vis} visibilities{', chunked' if chunked else ''}, "
            f"{time.perf_counter() - start:.2f} s; cached; "
            f"{lazy_operator.lazy_sparse_operator_trigger(settings)})"
        )

        return self._lazy_sparse_operator

    def psf_precision_operator_from(
        self,
        chunk_k: int = 2048,
        show_progress: bool = False,
        show_memory: bool = False,
        use_jax: bool = False,
        method: str = "nufft",
        eps: Optional[float] = None,
        nufft_chunk_size: Optional[int] = None,
    ):
        """
        Compute the NUFFT precision matrix for this interferometer dataset.

        The precision matrix encodes the response of every real-space pixel to every visibility
        baseline, weighted by the noise map. It is the core precomputed quantity required for
        efficient pixelized source reconstruction via the sparse linear algebra formalism.

        The default builder (`method="nufft"`) computes this as a type-1 (adjoint) NUFFT, which is
        `O(N_vis * nspread^2 + M log M)` for `M = 4 * Ny * Nx` — seconds even at a million
        visibilities. The brute-force builders (`method="numpy"` / `"jax"`) are
        `O(N_vis * N_pix)` and can take minutes to hours on a CPU for a high-resolution mask;
        they are kept as the reference the NUFFT builder is pinned against.
        The result can still be saved to disk and reloaded rather than recomputed on each run —
        use `apply_sparse_operator(nufft_precision_operator=...)` to attach a cached result.

        Parameters
        ----------
        chunk_k
            The number of visibilities processed per chunk by the brute-force builders. Reducing
            this lowers peak memory usage during computation at the cost of speed.
        show_progress
            If `True`, a progress bar is shown during computation by the NumPy brute force.
        show_memory
            If `True`, memory usage statistics are printed during computation.
        use_jax
            Selects the backend that builds the operator. Under the default `method="nufft"`,
            `False` runs the type-1 NUFFT on `finufft` (CPU, never imports JAX) and `True` on
            `nufftax` (JAX). Under `method="numpy"`, `True` runs the JAX brute force
            (equivalent to `method="jax"`).
        method
            Which builder computes the operator: `"nufft"` (default), `"numpy"` or `"jax"`.
        eps
            The requested NUFFT precision of the `"nufft"` builder. `None` takes the transformer's
            own `eps` when it is a `TransformerNUFFT`, else `1e-12`.
        nufft_chunk_size
            The visibility chunk size of the `"nufft"` builder, a memory ceiling rather than an
            optimisation. `None` takes the transformer's own `chunk_size` when it is a
            `TransformerNUFFT`, else no chunking.

        Returns
        -------
        np.ndarray
            The NUFFT precision matrix of shape (total_pixels, total_pixels) where total_pixels
            is the number of unmasked real-space pixels.
        """
        self._require(
            "psf_precision_operator_from", "noise_map", "uv_wavelengths", "transformer"
        )

        transformer = self.transformer

        # The NUFFT builder and `TransformerNUFFT` spread the same visibilities onto a mode grid
        # with the same library, so a dataset that has already chosen an accuracy and a memory
        # ceiling for its transformer should not have to repeat them here.
        if eps is None:
            eps = (
                transformer.eps
                if isinstance(transformer, TransformerNUFFT)
                else 1.0e-12
            )

        if nufft_chunk_size is None and isinstance(transformer, TransformerNUFFT):
            nufft_chunk_size = transformer.chunk_size

        return inversion_interferometer_util.nufft_precision_operator_from(
            noise_map_real=self.noise_map.array.real,
            uv_wavelengths=self.uv_wavelengths,
            shape_masked_pixels_2d=transformer.grid.mask.shape_native_masked_pixels,
            grid_radians_2d=transformer.grid.mask.derive_grid.all_false.in_radians.native.array,
            method=method,
            eps=eps,
            chunk_size=nufft_chunk_size,
            chunk_k=chunk_k,
            show_memory=show_memory,
            show_progress=show_progress,
            use_jax=use_jax,
        )

    @property
    def mask(self):
        """
        The real-space mask of the interferometer dataset.

        For an interferometer, this is the `real_space_mask` which defines the region of sky that
        contains signal. It is used as the spatial domain for the Fourier transform, determining
        the pixel grid size and coordinate grids.
        """
        return self.real_space_mask

    @property
    def amplitudes(self):
        """
        The amplitudes of the complex visibilities, defined as the absolute value of each visibility:
        amplitude = sqrt(real^2 + imag^2).
        """
        self._require("amplitudes", "data")
        return self.data.amplitudes

    @property
    def phases(self):
        """
        The phases of the complex visibilities in radians, defined as arctan(imag / real) for
        each visibility.
        """
        self._require("phases", "data")
        return self.data.phases

    @property
    def uv_distances(self):
        """
        The radial distance of each visibility baseline from the origin of the UV-plane, in units
        of wavelengths. Computed as sqrt(u^2 + v^2) for each (u, v) baseline pair.
        """
        self._require("uv_distances", "uv_wavelengths")
        return np.sqrt(
            np.square(self.uv_wavelengths[:, 0]) + np.square(self.uv_wavelengths[:, 1])
        )

    @property
    def dirty_image(self):
        """
        The dirty image, computed as the inverse Fourier transform of the observed visibilities.

        This is the raw image obtained by back-projecting the visibilities without any deconvolution.
        It provides a quick visual representation of the data but is convolved with the synthesized
        beam (the Fourier transform of the UV-plane sampling function).
        """
        self._require("dirty_image", "data", "transformer")
        return self.transformer.image_from(visibilities=self.data)

    @property
    def dirty_image_natural(self):
        """
        The naturally weighted, normalised dirty image `Re(F^H (w d)) / sum(w)`, with
        `w = 1 / sigma^2` per visibility component.

        Unlike `dirty_image` (the unweighted adjoint of the data), this is the image whose
        peak for a unit point source at the phase centre is 1 -- the standard dirty image of
        radio astronomy. It is available on both dataset types: an array-free dataset reads it
        from its `sparse_terms` (`dirty_image_native / sum_weights`), an in-memory one computes
        it from its visibilities and transformer.
        """
        from autoarray.structures.arrays.uniform_2d import Array2D

        if getattr(self, "sparse_terms", None) is not None:
            return Array2D(
                values=np.asarray(self.sparse_terms.dirty_image_native)
                / self.sparse_terms.sum_weights,
                mask=self.real_space_mask,
            )

        self._require("dirty_image_natural", "data", "noise_map", "transformer")

        return dirty_image_natural_from(
            visibilities=self.data,
            noise_map=self.noise_map,
            transformer=self.transformer,
        )

    @property
    def dirty_beam(self):
        """
        The naturally weighted, normalised dirty beam (synthesised beam) at the image pixels,
        `Re(F^H w) / sum(w)` with `w = 1 / sigma_r^2`: the response of `dirty_image_natural`
        to a unit point source at the phase centre (peak 1 at the phase-centre pixel).

        An array-free dataset reads it from its `sparse_terms`
        (`dirty_beam_native / sum_weights`); an in-memory one computes it from its noise-map
        and transformer.
        """
        from autoarray.structures.arrays.uniform_2d import Array2D

        if getattr(self, "sparse_terms", None) is not None:
            return Array2D(
                values=np.asarray(self.sparse_terms.dirty_beam_native)
                / self.sparse_terms.sum_weights,
                mask=self.real_space_mask,
            )

        self._require("dirty_beam", "noise_map", "transformer")

        weights = self.noise_map.array.real**-2.0

        return self.transformer.image_from(
            visibilities=Visibilities(visibilities=weights.astype(np.complex128))
        ) / float(np.sum(weights))

    @property
    def dirty_noise_level(self) -> float:
        """
        The noise level (1 sigma, in Jy/beam) of every pixel of the naturally weighted,
        normalised dirty image `dirty_image_natural`.

        With natural weights `w_k = 1 / sigma_k^2` the dirty image at a pixel is
        `sum_k w_k (d_r,k cos(phi_k) - d_i,k sin(phi_k)) / sum_k w_k`. For independent
        Gaussian noise of standard deviation `sigma_k` on the real and on the imaginary part
        of every visibility, its variance is `sum_k w_k^2 sigma_k^2 / (sum_k w_k)^2`, so

            sigma_img = 1 / sqrt(sum_k 1 / sigma_k^2)

        the same at every pixel. It is the standard natural-weighting image noise of radio
        astronomy, and makes `dirty_image_natural / sigma_img` the matched-filter
        signal-to-noise per beam: a point source of flux `S` has dirty S/N
        `S * sqrt(sum_k 1 / sigma_k^2)`, its optimal (matched-filter) detection S/N.

        When the real and imaginary noise differ, the per-visibility weight in the numerator
        is the mean `(1 / sigma_r^2 + 1 / sigma_i^2) / 2` of the two (the variance averaged
        over the phases), while the normalisation stays `sum_k 1 / sigma_r,k^2` as in
        `dirty_image_natural`.

        An array-free dataset (built by `from_stream` / `from_sparse_terms`) has no noise-map
        and uses its `sparse_terms.sum_weights` (`sum_k 1 / sigma_r,k^2`), which equals the
        above when `sigma_r = sigma_i`.
        """
        if getattr(self, "sparse_terms", None) is not None:
            return float(1.0 / np.sqrt(self.sparse_terms.sum_weights))

        self._require("dirty_noise_level", "noise_map")

        return dirty_noise_level_from(noise_map=self.noise_map)

    @property
    def dirty_noise_map(self):
        """
        The noise map of the naturally weighted, normalised dirty image `dirty_image_natural`:
        the constant `dirty_noise_level` (Jy/beam) at every pixel of the real-space mask.

        The natural dirty image of uncorrelated visibility noise has the same variance at every
        pixel (it is correlated across pixels on the scale of the dirty beam), so this map is
        uniform. It is not the adjoint transform of the visibility noise-map, which is a scaled
        copy of the dirty beam and carries no noise information.
        """
        from autoarray.structures.arrays.uniform_2d import Array2D

        return Array2D(
            values=np.full(
                self.real_space_mask.pixels_in_mask, self.dirty_noise_level
            ),
            mask=self.real_space_mask,
        )

    @property
    def dirty_signal_to_noise_map(self):
        """
        The dirty signal-to-noise map, `dirty_image_natural / dirty_noise_level`.

        This is the matched-filter signal-to-noise per beam: the naturally weighted, normalised
        dirty image (Jy/beam) divided by its 1 sigma noise level (Jy/beam). Pure noise gives a
        map of unit rms and a point source of flux `S` peaks at its analytic S/N
        `S * sqrt(sum_k 1 / sigma_k^2)`. Negative values are kept: they are noise (or
        sidelobes), not unphysical.
        """
        return self.dirty_image_natural / self.dirty_noise_level

    @property
    def signal_to_noise_map(self):
        """
        The complex signal-to-noise map of the visibilities.

        Computed separately for the real and imaginary components as data / noise_map. Values
        below zero are clamped to zero, as negative signal-to-noise is not physically meaningful.

        Unlike the base class implementation (which operates on real-valued data), this override
        handles the complex nature of interferometric visibilities by treating the real and
        imaginary parts independently.
        """
        self._require("signal_to_noise_map", "data", "noise_map")
        signal_to_noise_map_real = np.divide(
            np.real(self.data.array), np.real(self.noise_map.array)
        )
        signal_to_noise_map_real[signal_to_noise_map_real < 0] = 0.0
        signal_to_noise_map_imag = np.divide(
            np.imag(self.data.array), np.imag(self.noise_map.array)
        )
        signal_to_noise_map_imag[signal_to_noise_map_imag < 0] = 0.0

        return self.data.with_new_array(
            signal_to_noise_map_real + 1j * signal_to_noise_map_imag
        )

    @property
    def psf(self):
        """
        Returns `None` for interferometer datasets.

        Interferometers do not have a Point Spread Function in the same sense as imaging datasets.
        The equivalent quantity is the synthesized beam, which is determined by the UV-plane coverage
        and is not stored explicitly. This property exists to satisfy the `AbstractDataset` interface.
        """
        return None
