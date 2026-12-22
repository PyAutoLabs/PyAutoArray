import json
import os
import shutil
from pathlib import Path


SMALL_DATASETS_SHAPE_NATIVE = (16, 16)
SMALL_DATASETS_PIXEL_SCALES = 0.6

# The FITS header card ``autonerves.fitsable.stamp_small_datasets_regime`` writes
# on every array the stack outputs. Still deliberately duplicated here rather
# than imported, though the original reason has expired: the floor in
# ``pyproject.toml`` now names a stamped release, so importing the constant
# would resolve. The reason it stays a literal is what the floor does NOT
# cover. A floor constrains dependency *resolution* only; an editable checkout,
# a ``pip install --no-deps``, or a hand-built virtualenv can still put a
# pre-stamp autonerves on the path. Under this literal such an autonerves
# yields "card absent" and the reader falls through to the shape heuristic
# below — the safe direction, and the same path every pre-stamp dataset on disk
# already takes. Under an import it would be an ``ImportError`` at module load.
# Trading a silent-safe degradation for a hard failure to delete one string is
# the wrong way round, so the duplication is kept on purpose.
# Keep in sync with PyAutoNerves#153.
SMALL_DATASETS_HEADER_KEY = "SMALLDAT"

# The cap the writing process was capping to, as ``"<rows>x<cols>"``, written by
# the same PyAutoNerves stamp (``SMALL_DATASETS_SHAPE_HEADER_KEY`` there).
#
# ``SMALLDAT`` records the wrong proposition for the question this module asks.
# ``SMALLDAT = T`` means "the env var was set in the writing process"; the
# question is "capped at *today's* cap", which is why every reader below has to
# corroborate the card against the measured shape of the data. This card answers
# the question directly, so no corroboration is needed -- which is what lets the
# families whose shape *cannot* corroborate (interferometer ``(n_visibilities,
# 2)``, multi_dataset's prefixed FITS, datacube's per-channel FITS) be reused at
# all rather than being deleted and re-simulated on every single run.
#
# Duplicated as a literal for exactly the reason recorded above against
# ``SMALL_DATASETS_HEADER_KEY``, and with more force: an autonerves too old to
# *write* this card is precisely an autonerves too old to export its name, so an
# import would turn "the card is absent" -- the case this reader already handles
# by falling back -- into an ``ImportError`` at module load.
# Keep in sync with PyAutoNerves#159; ``test_dataset_util.py`` pins the two
# together whenever a stamp-aware autonerves is importable.
SMALL_DATASETS_SHAPE_HEADER_KEY = "SMALLSHP"


def cap_array_2d_for_small_datasets(array_2d, pixel_scales):
    """
    Center-crop a 2D autoarray to the small-datasets cap when
    ``PYAUTO_SMALL_DATASETS=1`` is active, and relabel it at the capped
    pixel scale.

    Returns ``(array_2d, pixel_scales)`` unchanged only when
    ``PYAUTO_SMALL_DATASETS`` is not set to ``"1"``.

    When the env var is set, ``pixel_scales`` is always overridden to 0.6 —
    matching the convention used by ``Mask2D.circular`` and ``Grid2D.uniform``
    so the loaded dataset stays shape-consistent with masks and grids built
    under the same env var — and the shape is handled per case:

    - Input shape exceeds (16, 16): center-cropped to (16, 16).
    - Input shape is already at-or-below the cap: kept as-is, because a capped
      simulator wrote it at 0.6 already. Only the scale is corrected.

    That second case must still rebuild the ``Array2D``, not just return a
    corrected scalar: the array is constructed by the caller before this call
    and carries its own geometry, so an uncorrected array would keep the
    caller's uncapped scale no matter what scalar is returned. Leaving it
    uncorrected mislabels the frame 6x (±0.8" instead of ±4.8" for a 16x16
    field), which pushes off-centre galaxies outside the frame; their
    non-negative linear intensity solve then correctly returns exactly 0.0 and
    the failure surfaces far downstream as a collapsed prior rather than as a
    geometry error (PyAutoArray #430).

    The same env var is honoured for shape construction in
    ``Mask2D.circular`` and ``Grid2D.uniform`` (and by ``should_simulate``
    for on-disk regeneration). This helper closes the gap for FITS loaders
    that read pre-committed datasets larger than the cap, which would
    otherwise broadcast-mismatch against capped masks/grids.

    Center-cropping (rather than downsampling/resampling) is intentional:
    smoke-mode tests don't require numerical correctness, and the simpler
    op avoids interpolation artifacts and a scipy dependency at this layer.
    """
    if os.environ.get("PYAUTO_SMALL_DATASETS") != "1":
        return array_2d, pixel_scales

    from autoarray.structures.arrays.uniform_2d import Array2D

    # The rebuilt array is on a new pixel grid (new pixel scale, and possibly cropped), so the source WCS no
    # longer describes it. Only the row provenance carries over (``Header.row_provenance_only``), so a writer can
    # still tell an unresolved external load from a library-built array.
    from autoarray.structures.header import Header

    header = Header.row_provenance_only_from(getattr(array_2d, "header", None))

    h, w = array_2d.shape_native
    cap_h, cap_w = SMALL_DATASETS_SHAPE_NATIVE
    if h <= cap_h and w <= cap_w:
        return (
            Array2D.no_mask(
                values=array_2d.native.array,
                pixel_scales=SMALL_DATASETS_PIXEL_SCALES,
                header=header,
            ),
            SMALL_DATASETS_PIXEL_SCALES,
        )

    rows, cols = _small_datasets_crop_slices(shape_native=(h, w))
    cropped = array_2d.native.array[rows, cols]
    return (
        Array2D.no_mask(
            values=cropped, pixel_scales=SMALL_DATASETS_PIXEL_SCALES, header=header
        ),
        SMALL_DATASETS_PIXEL_SCALES,
    )


def _small_datasets_crop_slices(shape_native):
    """
    The ``(row, column)`` slices of the small-datasets centre crop of an image of shape ``shape_native``.

    Each axis is cropped on its own, and only where it exceeds the cap: an axis at or below the cap is kept whole.
    (Taking ``(n - cap) // 2`` on an axis shorter than the cap gives a negative start, which silently kept an
    off-centre sliver: an 18x10 image became 16x3, PyAutoArray#739.)
    """
    slices = []
    for n, cap in zip(shape_native, SMALL_DATASETS_SHAPE_NATIVE):
        start = (n - cap) // 2 if n > cap else 0
        slices.append(slice(start, start + min(n, cap)))
    return tuple(slices)


def cap_noise_covariance_matrix_for_small_datasets(
    noise_covariance_matrix, shape_native
):
    """
    Apply the centre crop of ``cap_array_2d_for_small_datasets`` to a noise covariance matrix, on both axes, so it
    stays indexed to the pixels the capped data keeps.

    Only a matrix covering the full ``shape_native`` image (``(ny * nx, ny * nx)``, row-major in memory order, i.e.
    after any row flip on load) is cropped. It is returned unchanged when ``PYAUTO_SMALL_DATASETS`` is not ``"1"``,
    when it is ``None``, when the image is already at or below the cap (which the data cap keeps as-is too), or when
    it has any other shape: a matrix the caller already built for the capped pixels is used as given.
    """
    if os.environ.get("PYAUTO_SMALL_DATASETS") != "1" or noise_covariance_matrix is None:
        return noise_covariance_matrix

    import numpy as np

    h, w = shape_native
    cap_h, cap_w = SMALL_DATASETS_SHAPE_NATIVE
    if h <= cap_h and w <= cap_w:
        return noise_covariance_matrix

    if np.shape(noise_covariance_matrix) != (h * w, h * w):
        return noise_covariance_matrix

    rows, cols = _small_datasets_crop_slices(shape_native=(h, w))
    indexes = np.arange(h * w).reshape(h, w)[rows, cols].ravel()

    return np.asarray(noise_covariance_matrix)[np.ix_(indexes, indexes)]


def cap_mesh_shape_for_small_datasets(shape, respect_small_datasets=True):
    """
    Cap a pixelization / image-mesh ``shape`` to the small-datasets cap when
    ``PYAUTO_SMALL_DATASETS=1`` is active, per axis.

    Returns ``shape`` unchanged when the env var is not set to ``"1"``, when
    ``respect_small_datasets`` is ``False``, or when the shape is already
    at-or-below the cap on both axes.

    This is the mesh-side counterpart of the cap ``Grid2D.uniform`` and
    ``Mask2D.circular`` already apply to ``shape_native``, and it exists because
    the two were out of step. A capped run reduces the *data* to a 16x16 image
    while a pixelization's ``shape=`` stayed at whatever the script asked for,
    so the smoke profile reconstructed 1600-2500 source pixels from ~80 image
    pixels -- an inversion far larger than the data it is fitting, and the
    dominant cost of the four HowTo chapter-3 scripts (43.6 s -> 17.3 s once
    capped).

    Capped per axis with ``min``, never rewritten to the cap: a mesh smaller
    than the cap on one axis is a mesh the script chose, and shrinking is the
    only direction this may move.

    ``respect_small_datasets`` is the same escape hatch ``Grid2D.uniform``
    carries, for the same reason -- a script whose mesh resolution is
    load-bearing (a visualization of a specific reconstruction, a test pinning
    a pixel count) opts out at the call site rather than by unsetting the env
    var for the whole run.
    """
    if not respect_small_datasets:
        return shape

    if os.environ.get("PYAUTO_SMALL_DATASETS") != "1":
        return shape

    return (
        min(int(shape[0]), SMALL_DATASETS_SHAPE_NATIVE[0]),
        min(int(shape[1]), SMALL_DATASETS_SHAPE_NATIVE[1]),
    )


def _on_disk_shape_native(data_path):
    """
    Returns the ``(rows, columns)`` shape of the first 2D image in the FITS file
    at ``data_path``, or ``None`` if that cannot be determined.

    Only the headers are read, never the pixel data, so this costs a single
    small read regardless of dataset size.

    ``None`` means "unknown", and every caller must treat it as "leave the
    dataset alone" — this function feeds a destructive predicate, so an
    unreadable or unconventional file must never be grounds for deleting it.
    """
    from astropy.io import fits

    try:
        with fits.open(data_path) as hdu_list:
            for hdu in hdu_list:
                header = hdu.header
                if header.get("NAXIS") == 2:
                    # NAXIS1 is the fastest-varying axis (columns), NAXIS2 the
                    # rows, so the numpy-order shape is (NAXIS2, NAXIS1).
                    return (header["NAXIS2"], header["NAXIS1"])
    except Exception:
        return None

    return None


def _small_datasets_stamp_on_disk(dataset_path):
    """
    Returns the small-datasets regime recorded in ``data.fits``'s header, as a
    tri-state: ``True`` (written by a capped run), ``False`` (written at full
    resolution), or ``None`` (no usable stamp -- unknown).

    ``None`` is returned for a missing file, an unreadable file, a file with no
    ``SMALLDAT`` card, **and** a card whose value is not a genuine FITS boolean.
    That last case is not pedantry: ``bool("F")`` is ``True`` in Python, so
    coercing a hand-edited or third-party string card would invert the regime
    and hand a ``True`` to a predicate that ends in ``shutil.rmtree``. A card
    this code did not write is not a card this code can trust.

    Callers must treat ``None`` as "leave the dataset alone" and fall back to
    :func:`_is_small_datasets_on_disk`. Unknown must never mean "full".
    """
    return _stamp_card_in_file(Path(dataset_path) / "data.fits")


def _stamp_card_in_file(data_path):
    """
    Returns the ``SMALLDAT`` regime recorded in the FITS file at ``data_path``,
    as the same tri-state :func:`_small_datasets_stamp_on_disk` documents.

    Split out from that function so the multi-file dataset families -- whose
    data does not live at ``<dataset_path>/data.fits`` -- can be read with the
    same rules rather than a second, subtly different implementation.
    """
    from astropy.io import fits

    if not Path(data_path).exists():
        return None

    try:
        with fits.open(data_path) as hdu_list:
            for hdu in hdu_list:
                value = hdu.header.get(SMALL_DATASETS_HEADER_KEY)
                if isinstance(value, bool):
                    return value
    except Exception:
        return None

    return None


def _shape_card_in_file(data_path):
    """
    Returns the cap recorded by the ``SMALLSHP`` card in the FITS file at
    ``data_path`` as a ``(rows, columns)`` tuple, or ``None`` when there is no
    usable card.

    ``None`` means "unknown cap" and never "no cap": it is returned for a
    missing or unreadable file, a file written before the card existed, a file
    written at full resolution (where there is no cap to record), and a card
    whose value is not the ``"<rows>x<cols>"`` string this stack writes. Every
    caller must treat it as "fall back to what you did before the card
    existed", which for :func:`_is_capped_at_the_current_cap` is the shape
    heuristic.

    A malformed card is deliberately read as unknown rather than coerced. The
    predicate this feeds ends in ``shutil.rmtree`` in one direction and in
    "reuse this data" in the other, and a card this code did not write is not a
    card this code can trust in either.
    """
    from astropy.io import fits

    if not Path(data_path).exists():
        return None

    try:
        with fits.open(data_path) as hdu_list:
            for hdu in hdu_list:
                value = hdu.header.get(SMALL_DATASETS_SHAPE_HEADER_KEY)

                if not isinstance(value, str):
                    continue

                rows, separator, columns = value.partition("x")

                if not separator:
                    return None

                try:
                    return (int(rows), int(columns))
                except ValueError:
                    return None
    except Exception:
        return None

    return None


def _small_datasets_shape_on_disk(dataset_path):
    """
    Returns the cap recorded in ``<dataset_path>/data.fits``'s ``SMALLSHP``
    card, or ``None`` if there is none (see :func:`_shape_card_in_file`).
    """
    return _shape_card_in_file(Path(dataset_path) / "data.fits")


def _capped_data_paths(dataset_path):
    """
    Returns the FITS files that carry ``dataset_path``'s data array(s), as the
    list :func:`_is_capped_at_the_current_cap` reads its cards from.

    Three layouts, tried in order, and the first that matches wins:

    - ``<dataset_path>/data.fits`` -- the ordinary case, roughly 228 of the 253
      ``should_simulate`` call sites in autolens_workspace. When it exists it is
      the only file consulted, so nothing about the single-file case changes.
    - ``<dataset_path>/{prefix}_data.fits`` -- multi_dataset, which prefixes
      every file with its waveband.
    - ``<dataset_path>/channel_*/data.fits`` -- interferometer datacubes, which
      nest one dataset per channel.

    The suffix is matched exactly (``_data.fits``, never ``*.fits``) and only at
    the two levels above. That narrowness is the whole safety argument: this
    list feeds a predicate whose *false* branch ends in ``shutil.rmtree``, and
    every trap recorded in autolens_workspace_test#260 was a widened match
    reaching a file it should not have -- a bare ``*.fits`` glob would sweep in
    ``psf.fits``, which is legitimately tiny at full resolution.

    Returns ``[]`` for a directory with none of those, which callers must read
    as "no verdict" -- exactly the position those datasets were in before this
    resolution existed.
    """
    path = Path(dataset_path)

    if not path.is_dir():
        return []

    data_path = path / "data.fits"

    if data_path.exists():
        return [data_path]

    prefixed = sorted(
        candidate
        for candidate in path.glob("*_data.fits")
        if candidate.is_file()
    )

    if prefixed:
        return prefixed

    return sorted(
        candidate
        for candidate in path.glob("channel_*/data.fits")
        if candidate.is_file()
    )


def _is_small_datasets_on_disk(dataset_path):
    """
    Returns True if the dataset on disk at ``dataset_path`` was written by a
    simulator running under ``PYAUTO_SMALL_DATASETS=1``.

    The regime is not recorded anywhere on disk, so it is inferred from the
    shape of ``data.fits``: the cap in ``Mask2D.circular`` / ``Grid2D.uniform``
    rewrites anything larger than ``SMALL_DATASETS_SHAPE_NATIVE`` to *exactly*
    that shape, so an on-disk ``data.fits`` at exactly (16, 16) can only have
    come from a capped run.

    Three deliberate narrownesses, all of them because this predicate ends in
    ``shutil.rmtree`` and a false positive silently deletes a user's data:

    - **Exactly** the cap shape, never "at or below" it. The cap cannot emit
      12x12, so widening the test buys no detection and only adds risk.
    - **``data.fits`` by name**, never "the first FITS in the directory". PSF
      kernels are legitimately tiny at full resolution (11x11 is common), and a
      glob would regenerate every dataset carrying one on every single run.
    - **Unknown means no.** A missing, unreadable or non-2D ``data.fits``
      returns False, preserving the existence-only behaviour for the dataset
      families this cannot speak about (see the caveat in ``should_simulate``).
    """
    data_path = Path(dataset_path) / "data.fits"

    if not data_path.exists():
        return False

    return _on_disk_shape_native(data_path) == SMALL_DATASETS_SHAPE_NATIVE


def _stamp_contradicted_by_shape(dataset_path):
    """
    Returns True when ``data.fits`` claims ``SMALLDAT = T`` but its shape says it
    cannot have been written by a capped run.

    The stamp and this predicate are not about the same thing, and that gap is
    the whole reason this guard exists. ``stamp_small_datasets_regime`` records
    *"the env var was set in the writing process"*. ``should_simulate`` acts on
    *"this data is capped, therefore stale and disposable"*. The library itself
    already makes those two diverge:

    - ``Kernel2D.from_gaussian`` passes ``respect_small_datasets=False``
      (``convolver.py``) because a kernel's shape is intrinsic to the
      convolution operator, so a PSF written under the cap is full resolution;
    - ``Interferometer.from_fits`` applies no cap at all;
    - and any user converting real telescope data in a shell that exports
      ``PYAUTO_SMALL_DATASETS=1`` -- the documented harness default -- stamps
      ``T`` on genuinely full-resolution data.

    Every capped 2D image, by contrast, is rewritten to *exactly*
    ``SMALL_DATASETS_SHAPE_NATIVE`` by ``Grid2D.uniform`` or ``Mask2D.circular``.
    So a stamp of ``T`` on an image larger than the cap in **both** axes is a
    self-contradiction, and a predicate ending in ``shutil.rmtree`` must resolve
    a contradiction toward *keep*.

    Both axes, never either: interferometer ``data.fits`` is ``(n_visibilities,
    2)`` -- 108384 x 2 for the committed sdp81 dataset -- so an "either axis"
    test would refuse to delete the one family the stamp exists to catch. Real
    imaging (151x151, 209x209, 300x300) trips both and is protected.

    Unknown shape means not contradicted: this guard only ever *blocks* a
    deletion, so failing to read the file must not silently protect a genuinely
    stale dataset the stamp correctly identified.
    """
    return _shape_contradicts_the_cap(Path(dataset_path) / "data.fits")


def _shape_contradicts_the_cap(data_path):
    """
    Returns True when the FITS file at ``data_path`` is larger than the cap on
    **both** axes, i.e. when its shape says it cannot have been written by a
    capped write however its provenance cards read.

    Split out of :func:`_stamp_contradicted_by_shape` so both branches of
    :func:`should_simulate` can apply the same guard to the same question. Both
    axes, never either, and unknown means not contradicted: the reasoning for
    both is in that function's docstring.
    """
    shape = _on_disk_shape_native(data_path)

    return (
        shape is not None
        and shape[0] > SMALL_DATASETS_SHAPE_NATIVE[0]
        and shape[1] > SMALL_DATASETS_SHAPE_NATIVE[1]
    )


def _is_capped_at_the_current_cap(dataset_path):
    """
    Returns True only when the dataset on disk was written by a capped run
    **and** was capped to the size in force right now.

    Both halves are required, and the second is the one that is easy to drop.
    ``SMALLDAT = T`` does not mean "capped at today's cap" -- it means "capped at
    whatever ``SMALL_DATASETS_SHAPE_NATIVE`` was when this file was written". If
    that constant is ever changed, every dataset already on disk goes on claiming
    ``T`` at the old size, and reusing them on the stamp alone would silently
    feed stale, wrong-sized data to a run that asked for the new cap -- the exact
    class of silent-stale-dataset bug the stamp was introduced to prevent,
    reintroduced through the opposite branch.

    This is the mirror image of :func:`_stamp_contradicted_by_shape` on the
    full-resolution branch, and it exists for the same reason: the stamp records
    the writer's *environment*, not a measured property of the data. Neither
    branch may treat it as unfalsifiable.

    The corroboration the second half needs no longer has to come from the
    data's shape. A capped writer now also records the cap it used, as
    ``SMALLSHP = '16x16'`` (:data:`SMALL_DATASETS_SHAPE_HEADER_KEY`), which is
    that proposition stated directly rather than inferred. When the card is
    present it is read and the shape is not consulted; when it is absent --
    every file written before it existed -- the shape heuristic runs exactly as
    it did before, so a pre-card dataset behaves identically.

    That matters because the shape heuristic is structurally blind to three
    families. Interferometer ``data.fits`` is ``(n_visibilities, 2)``, fixed by
    the committed uv file and unchanged by the cap; multi_dataset prefixes its
    files (``{waveband}_data.fits``); datacubes nest theirs in
    ``channel_XXX/``. None of them could ever corroborate a stamp, so all three
    were deleted and re-simulated on **every** run -- 5.2-6.5 s per script, and
    the dominant cost of several smoke entries in both workspaces. They are
    reached now: the cards are read from every file
    :func:`_capped_data_paths` resolves, and every one of them must agree.

    The card is read *with* the contradiction guard the full-resolution branch
    already applies (:func:`_shape_contradicts_the_cap`), and that pairing is
    load-bearing. Both cards record the writing **process**, not a measured
    property of the array: a 180x180 image written in a shell exporting
    ``PYAUTO_SMALL_DATASETS=1`` -- a user converting real data, or any array
    written with ``respect_small_datasets=False`` -- carries ``SMALLDAT = T``
    and ``SMALLSHP = '16x16'`` while being full resolution. Trusting the card
    alone would reuse it in a capped run, which is the shape-mismatch class the
    capped branch exists to prevent. A file over the cap on **both** axes is
    therefore refused however its cards read, which leaves interferometer
    ``(n_visibilities, 2)`` -- over on one axis only -- reachable, as intended.

    The safety property is unchanged, and is the one this predicate has always
    had to hold: relative to the shape-only rule, this can only ever move a
    dataset from *delete* to *keep*, and only when the writing process recorded
    **exactly** today's cap. A dataset stamped at a different cap has a
    mismatching card and is still deleted -- which is the whole point of the
    second half, and the property PyAutoArray#471 / PyAutoNerves#153
    established. An absent or malformed card falls back rather than being
    coerced, so "unknown" still never means "capped".

    A dataset with none of the three layouts -- JSON-only datasets, the
    FITS-less pair named in :func:`should_simulate`'s "Known gap" -- still
    returns False and is regenerated, preserving today's behaviour for the
    families this cannot speak about.
    """
    data_paths = _capped_data_paths(dataset_path)

    if not data_paths:
        return False

    for data_path in data_paths:
        if _stamp_card_in_file(data_path) is not True:
            return False

        if _shape_contradicts_the_cap(data_path):
            return False

        recorded = _shape_card_in_file(data_path)

        if recorded is not None:
            if recorded != SMALL_DATASETS_SHAPE_NATIVE:
                return False
        elif _on_disk_shape_native(data_path) != SMALL_DATASETS_SHAPE_NATIVE:
            return False

    return True


def _is_small_datasets_point_json_on_disk(dataset_path):
    """
    Returns True if ``dataset_path`` holds no FITS data and its
    ``point_dataset_*.json`` files record that a capped run wrote them.

    ``autolens.PointDataset`` writes the same ``SMALLDAT`` marker the FITS stamp
    uses as a top-level key of its JSON, because a directory of point datasets
    alone (``dataset/point_source/multiple_sources``) has no FITS header to
    carry it.

    Every file must carry a genuine boolean marker, and at least one must be
    ``True``. One unmarked or unreadable file makes the answer False, so a
    directory holding a user's own point datasets (or any written before the
    marker existed) is left alone. Accepting a mix of ``True`` and ``False`` is
    deliberate: it is what an interrupted re-simulation leaves behind.

    A directory with FITS data in any layout :func:`_capped_data_paths` knows is
    never spoken for here: the FITS stamp decides, as it did before.
    """
    if _capped_data_paths(dataset_path):
        return False

    markers = []

    for file_path in sorted(Path(dataset_path).glob("point_dataset_*.json")):
        try:
            with open(file_path) as f:
                marker = json.load(f).get(SMALL_DATASETS_HEADER_KEY)
        except Exception:
            return False

        if not isinstance(marker, bool):
            return False

        markers.append(marker)

    return any(markers)


def should_simulate(dataset_path):
    """
    Returns True if the dataset at ``dataset_path`` needs to be simulated.

    A dataset is invalid when it was simulated under a different resolution
    regime than the one in force now, because ``PYAUTO_SMALL_DATASETS=1`` caps
    masks and grids to ``SMALL_DATASETS_SHAPE_NATIVE``. Both directions are
    checked:

    - Entering the **small** regime, an existing dataset is deleted so the
      simulator re-creates it at the reduced resolution, avoiding shape
      mismatches between full-resolution FITS on disk and the capped mask/grid.
      It is **kept** only when it is already capped to the size in force now --
      stamped ``SMALLDAT = T`` *and* measuring exactly
      ``SMALL_DATASETS_SHAPE_NATIVE`` (:func:`_is_capped_at_the_current_cap`).
      Before the stamp this branch was unconditional because it had no way to
      tell a dataset produced by the same cap from one produced by a different
      run; it does now, and re-simulating an already-correct dataset is pure
      cost on every smoke run across the workspaces.
    - Entering the **full** regime, a dataset left behind by an earlier capped
      run is likewise deleted. Existence alone cannot distinguish the two, so
      the regime is taken from the ``SMALLDAT`` header card that
      ``autonerves.fitsable`` stamps into every FITS the stack writes
      (``_small_datasets_stamp_on_disk``), falling back to inferring it from
      the data's shape (``_is_small_datasets_on_disk``) for datasets written
      before that stamp existed.

    That second check is what makes a local FAIL mean something. ``dataset/``
    is gitignored in the workspaces, so CI clones fresh and always simulates,
    while a local checkout keeps its dataset indefinitely — and since
    ``PYAUTO_SMALL_DATASETS=1`` is the default for most harness runs, a single
    earlier run would leave capped FITS that every later full-resolution run
    then loaded silently, producing deterministic, environment-only failures
    that could not be reproduced in CI (autolens_workspace_test#260).

    A point-source directory with no FITS data is the one case that returns True
    **without deleting anything**. Its ``point_dataset_*.json`` files carry the
    regime themselves (:func:`_is_small_datasets_point_json_on_disk`), and when
    they say "capped" in the full regime the simulator is asked to run again and
    overwrite its own outputs in place.

    Workspace scripts should not call this directly to auto-simulate their
    dataset; use :func:`simulate_if_needed`, which wraps this predicate and the
    simulator subprocess in one line::

        aa.util.dataset.simulate_if_needed(
            dataset_path, simulator="scripts/.../simulator.py"
        )

    Call this predicate directly only when the "simulate" step is something
    other than running a simulator script.

    Precedence
    ----------
    The stamp wins over the shape heuristic, and the three states are not
    interchangeable:

    - ``SMALLDAT = T`` -- delete, **unless the data contradicts the card**. The
      stamp is preferred over the shape heuristic but it is not unfalsifiable:
      it records that the env var was set at write time, which is not the same
      proposition as "this array was capped" (see
      :func:`_stamp_contradicted_by_shape`). Without that corroboration this
      predicate would delete a full-resolution dataset the pre-stamp heuristic
      explicitly refused to delete -- a strict weakening of the safety property
      PyAutoArray#471 established.
    - ``SMALLDAT = F`` -- **keep**, unconditionally, without consulting shape.
      This also retires a false positive in the heuristic: a dataset that is
      legitimately 16x16 at full resolution used to be deleted on every run.
    - **absent** -- unknown, so fall back to the shape heuristic. Absence must
      never be read as "full resolution": every dataset written before the
      stamp landed is absent, and treating those as full would resurrect the
      original bug.

    Interferometer datasets are covered by the stamp and were not covered
    before: their visibility count is fixed by the committed uv file while the
    real-space grid behind it is capped, so a capped run writes a ``data.fits``
    with *identical* ``NAXIS`` and different values. That fails silently -- no
    shape mismatch, no assertion -- which is why a shape heuristic could never
    reach it (PyAutoNerves#153).

    Known gap
    ---------
    The **capped** branch resolves three layouts (:func:`_capped_data_paths`):
    ``<dataset_path>/data.fits``, multi_dataset's ``{waveband}_data.fits``, and
    a datacube's ``channel_XXX/data.fits``. The **full-resolution** branch below
    still reads ``<dataset_path>/data.fits`` and no other FITS file.

    That asymmetry is deliberate, and is the safety property stated as code.
    Widening the capped branch can only move a dataset from *delete* to *keep*:
    a directory with no ``data.fits`` had no verdict, so it was deleted and
    re-simulated on every run, and a resolved, agreeing set of cards is the
    only thing that now spares it. Widening the full branch would move datasets
    the other way, into ``shutil.rmtree``, and growing the reach of a
    destructive predicate is its own change with its own review -- not a rider
    on the one that stops re-simulating data that is already correct.

    So under ``PYAUTO_SMALL_DATASETS=1`` the families below are covered; in the
    full-resolution regime they still get no verdict, which is *keep*:

    - interferometer **datacube** datasets, whose FITS sit in ``channel_XXX/``
      subdirectories;
    - **multi_dataset** datasets, which prefix the name (``{waveband}_data.fits``);
    - **sample** datasets, which nest under ``dataset_N/`` (covered by neither
      branch);
    - the FITS-less ``dataset/weak/simple``, which a FITS-header stamp cannot
      reach under any placement.

    All of those fail *safe*: no ``data.fits`` means no stamp, which means
    unknown, which means keep. Nothing is deleted that should not be.

    Of those, only the first three can actually harbour the stale-capped-dataset
    bug. ``dataset/weak/simple`` is regime-**invariant** -- nothing in its write
    path reads ``PYAUTO_SMALL_DATASETS``, so a capped run and a full run produce
    an identical ``dataset.json`` and there is nothing to detect. That fact will
    expire if its simulator switches to randomly drawn positions.

    The other FITS-less directory, ``dataset/point_source/multiple_sources``,
    *is* regime-dependent and is covered in the full-resolution regime by the
    marker in its ``point_dataset_*.json`` files, as described above. Its
    ``point_datasets.csv`` carries no marker and is never consulted: a CSV has
    nowhere to record a value for the whole file, and the simulator writes it
    from the same datasets in the same run, so re-simulating replaces both. A directory holding *only*
    point-source CSVs is therefore still existence-only. Under
    ``PYAUTO_SMALL_DATASETS=1`` the JSON marker is not used either, so these
    directories are regenerated on every capped run, as before.

    Widening the lookup is deliberately **not** done here. This predicate ends
    in ``shutil.rmtree``, and every trap recorded in autolens_workspace_test#260
    was about a widened match hitting a file it should not have -- a bare
    ``*.fits`` glob would delete every PSF-carrying dataset on every run. Growing
    the reach of a destructive predicate is its own change, with its own review,
    not a rider on the one that changes where its input comes from.

    Note that point-source datasets are **not** in this gap *in
    ``autolens_workspace``*: there they write a top-level ``data.fits`` alongside
    their JSON and are covered normally. The original issue text grouped them
    with weak lensing as "JSON with no FITS"; that is true of weak lensing only
    in that repo.

    It is **not** true everywhere, and the exception is not hypothetical.
    Whether a dataset family is reachable by the stamp is decided per repository
    by that repo's ``.gitignore``, never by the family name.
    ``autolens_workspace_test`` lists ``data.fits`` under "Generated artifacts —
    never check in", so its ``dataset/point_source/simple`` is three tracked JSON
    files and nothing else -- no stamp can exist there under any placement, and
    the capped branch deleted that committed, allowlist-protected directory on
    every smoke run (PyAutoArray#470, fixed workspace-side in
    autolens_workspace_test#264).

    So do not read this paragraph as "point-source is safe". Read it as "point
    source is safe wherever a top-level ``data.fits`` is actually written".
    ``PyAutoHands``' ``check_dataset_allowlist`` guard now fails a ``pre_build``
    run when a ``should_simulate`` call site that has not released
    ``PYAUTO_SMALL_DATASETS`` would delete git-tracked files, which is the
    check this docstring cannot itself enforce.
    """
    if os.environ.get("PYAUTO_SMALL_DATASETS") == "1":
        if Path(dataset_path).exists() and not _is_capped_at_the_current_cap(
            dataset_path
        ):
            shutil.rmtree(dataset_path)

        return not Path(dataset_path).exists()

    if Path(dataset_path).exists():
        stamp = _small_datasets_stamp_on_disk(dataset_path)

        if stamp is True and not _stamp_contradicted_by_shape(dataset_path):
            # Written by a capped run, on the writer's own authority -- and the
            # data does not contradict it.
            shutil.rmtree(dataset_path)
        elif stamp is None and _is_small_datasets_on_disk(dataset_path):
            # No stamp to trust, so fall back to inferring from shape.
            shutil.rmtree(dataset_path)
        elif _is_small_datasets_point_json_on_disk(dataset_path):
            # Stale point-source JSON. The simulator overwrites it in place, so
            # nothing is deleted here.
            return True
        # stamp is False -> known full resolution -> keep.
        # stamp is True but contradicted by the data -> keep. The stamp is
        # preferred over the shape heuristic, but it is not unfalsifiable.

    return not Path(dataset_path).exists()


def simulate_if_needed(dataset_path, simulator):
    """
    Run the ``simulator`` script if the dataset at ``dataset_path`` needs to be
    (re)simulated, as decided by :func:`should_simulate`.

    This is the one-line form of the workspace auto-simulation pattern::

        aa.util.dataset.simulate_if_needed(
            dataset_path, simulator="scripts/simulator/lens_x2.py"
        )

    The simulator is run in a **separate Python process** (``sys.executable``),
    not in-process via ``runpy``: a simulator configures JAX, matplotlib and
    module-level state that must not leak into the calling script. The run is
    ``check=True``, so a failing simulator raises
    ``subprocess.CalledProcessError`` rather than letting the caller load a
    missing dataset.

    Parameters
    ----------
    dataset_path
        The dataset directory (``str`` or ``Path``) passed to
        :func:`should_simulate` -- which may delete it, see that function.
    simulator
        Path (``str`` or ``Path``) to the simulator script, resolved relative to
        the current working directory exactly as the ``subprocess.run`` call it
        replaces was.

    Returns
    -------
    bool
        ``True`` if the simulator was run, ``False`` if the dataset was kept.
    """
    if not should_simulate(str(dataset_path)):
        return False

    import subprocess
    import sys

    subprocess.run([sys.executable, str(simulator)], check=True)

    return True


SMALL_DATASETS_N_CATALOGUE = 25


def cap_catalogue_size_for_small_datasets(n: int) -> int:
    """
    Cap a catalogue-style dataset size (e.g. the number of weak-lensing background
    galaxies) to the small-datasets limit when ``PYAUTO_SMALL_DATASETS=1`` is active.

    Catalogue datasets have no pixel grid, so the (15, 15) array cap above does not
    apply to them; the number of catalogue entries is their size lever. Returns ``n``
    unchanged when the env var is not set to ``"1"`` or ``n`` is already at-or-below
    the cap (25).

    Simulators should apply this to *generated* catalogue sizes only (e.g. a
    requested number of random positions) — never to a user-provided grid or
    catalogue, which must round-trip unmodified.
    """
    if os.environ.get("PYAUTO_SMALL_DATASETS") != "1":
        return n

    return min(n, SMALL_DATASETS_N_CATALOGUE)
