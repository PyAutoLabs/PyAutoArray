"""
The sky frame of a dataset (north-up phase 2b, PyAutoGalaxy#851).

A dataset loaded with ``orientation="north_up"`` or ``"wcs"`` is in frame ``"north_up"``; one loaded the default way
is ``"unknown"``. The frame is read from the data (``orientation.sky_frame_from``), stamped on the mask
``Imaging.apply_mask`` applies (so arrays built on the mask, such as adapt images, carry it), kept by ``Mask2D``
through dictionaries, pytrees, ``jax.jit``, pickles and ``resized_from``, and recorded per HDU with ``PYFRAME`` for
the aggregator (``Header.from_row_card``).
"""

import pickle

import numpy as np
import pytest
from astropy.io import fits

import autoarray as aa
from autoarray.structures.arrays import orientation as orientation_util

from test_autoarray.structures.arrays.test_orientation import (  # noqa: F401
    PIXEL_SCALE,
    _load_imaging,
    _north_up_header,
    _write,
    make_north_up_files,
)


def _library_mask(shape):
    return aa.Mask2D.circular(shape_native=shape, pixel_scales=PIXEL_SCALE, radius=0.3)


# --- dataset frame ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "orientation, sky_frame",
    [("native", "unknown"), ("north_up", "north_up"), ("wcs", "north_up")],
)
def test__dataset_sky_frame__from_orientation(north_up_files, orientation, sky_frame):
    path, _, _, _, _ = north_up_files

    dataset = _load_imaging(path, orientation=orientation)

    assert dataset.sky_frame == sky_frame


def test__library_built_dataset__is_unknown():
    assert aa.fixtures.make_masked_imaging_7x7().sky_frame == "unknown"


def test__interferometer__always_unknown():
    assert aa.fixtures.make_interferometer_7().sky_frame == "unknown"


# --- apply_mask ------------------------------------------------------------------------


def test__apply_mask__stamps_data_frame_on_a_copy_of_a_library_mask(north_up_files):
    path, _, _, _, _ = north_up_files

    dataset = _load_imaging(path, orientation="north_up")
    mask = _library_mask(dataset.shape_native)

    masked = dataset.apply_mask(mask=mask)

    assert masked.sky_frame == "north_up"
    assert masked.mask.sky_frame == "north_up"
    assert masked.mask.rows_native is True
    assert np.array_equal(np.asarray(masked.mask), np.asarray(mask))
    # Arrays built on the mask carry the frame (e.g. adapt images).
    assert orientation_util.sky_frame_from(aa.Array2D(values=masked.data.native, mask=masked.mask)) == "north_up"
    # The caller's mask is not modified.
    assert mask.sky_frame == "unknown"


def test__apply_mask__north_up_mask_on_north_up_data(north_up_files):
    path, _, _, _, _ = north_up_files

    dataset = _load_imaging(path, orientation="north_up")
    mask = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="north_up")

    masked = dataset.apply_mask(mask=mask)

    assert masked.mask is mask or masked.mask.sky_frame == "north_up"
    assert masked.sky_frame == "north_up"


def test__apply_mask__default_load_is_unchanged(north_up_files):
    path, _, _, _, _ = north_up_files

    dataset = _load_imaging(path)
    mask = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="native")

    masked = dataset.apply_mask(mask=mask)

    assert masked.mask is mask
    assert masked.sky_frame == "unknown"


def test__apply_mask__unresolved_external_mask_under_north_up_data_raises(north_up_files):
    path, _, _, _, _ = north_up_files

    dataset = _load_imaging(path, orientation="north_up")
    mask = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="native")
    assert mask.rows_native is False

    with pytest.raises(aa.exc.OrientationException, match="never resolved"):
        dataset.apply_mask(mask=mask)


@pytest.mark.parametrize("data_orientation", ["native", None])
def test__apply_mask__north_up_mask_on_data_of_unknown_frame_raises(north_up_files, data_orientation):
    path, _, _, _, _ = north_up_files

    if data_orientation is None:
        dataset = aa.fixtures.make_imaging_7x7()
        mask = aa.Mask2D(mask=np.full((7, 7), False), pixel_scales=1.0, sky_frame="north_up")
    else:
        dataset = _load_imaging(path, orientation=data_orientation)
        mask = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="north_up")

    with pytest.raises(aa.exc.OrientationException, match="'north_up'"):
        dataset.apply_mask(mask=mask)


# --- companions ------------------------------------------------------------------------


@pytest.mark.parametrize("pyrows", [True, False])
def test__array_apply_mask__north_up_mask_on_unresolved_load_raises(tmp_path, pyrows):
    """
    A north-up mask applied directly to an array loaded ``"native"`` (with or without ``PYROWS = 'NATIVE'``) must
    not label it north-up: refused, as ``Imaging.apply_mask`` refuses it. Built on such a mask, the array stays
    ``"unknown"``, and so does an ``Imaging`` of it.
    """
    header = fits.Header()
    if pyrows:
        header["PYROWS"] = "NATIVE"
    _write(tmp_path / "data.fits", 1.0 + np.arange(49.0).reshape(7, 7), header)
    array = aa.Array2D.from_fits(file_path=tmp_path / "data.fits", pixel_scales=1.0, orientation="native")
    assert orientation_util.sky_frame_from(array) == "unknown"

    with pytest.raises(aa.exc.OrientationException, match="north_up"):
        array.apply_mask(mask=_north_up_mask())

    on_mask = aa.Array2D(values=array.native.array, mask=_north_up_mask(), header=array.header)
    assert orientation_util.sky_frame_from(on_mask) == "unknown"
    assert aa.Imaging(data=on_mask, noise_map=on_mask).sky_frame == "unknown"

    # A mask of unknown frame applies as before.
    assert array.apply_mask(mask=_library_mask((7, 7))).header is array.header


def test__array_apply_mask__library_array_and_resolved_load_take_the_mask_frame(north_up_files):
    path, _, _, _, _ = north_up_files

    library = aa.Array2D.no_mask(values=np.ones((7, 7)), pixel_scales=1.0)
    assert orientation_util.sky_frame_from(library.apply_mask(mask=_north_up_mask())) == "north_up"

    data = _load_imaging(path, orientation="north_up").data
    mask = aa.Mask2D(
        mask=np.full(data.shape_native, False), pixel_scales=PIXEL_SCALE, sky_frame="north_up"
    )
    assert orientation_util.sky_frame_from(data.apply_mask(mask=mask)) == "north_up"


def test__imaging__mixed_known_companion_frames_raise():
    """
    Only one known frame exists today, so a second (a header records any string) shows the check compares known
    frames.
    """

    data = aa.Array2D.no_mask(values=np.ones((5, 5)), pixel_scales=1.0, header=aa.Header(sky_frame="north_up"))
    noise_map = aa.Array2D.no_mask(values=np.ones((5, 5)), pixel_scales=1.0, header=aa.Header(sky_frame="south_up"))

    with pytest.raises(aa.exc.OrientationException, match="mixes sky frames"):
        aa.Imaging(data=data, noise_map=noise_map)

    # An unknown companion mixes with any frame.
    library = aa.Array2D.no_mask(values=np.ones((5, 5)), pixel_scales=1.0)
    assert aa.Imaging(data=data, noise_map=library).sky_frame == "north_up"


def test__frame_survives_noise_scaling_trimming_and_the_small_datasets_cap(tmp_path, monkeypatch):
    shape = (20, 21)
    header = _north_up_header()
    header["CRPIX1"] = (shape[1] + 1) / 2.0
    header["CRPIX2"] = (shape[0] + 1) / 2.0
    _write(tmp_path / "data.fits", 1.0 + np.arange(np.prod(shape), dtype=float).reshape(shape), header)
    _write(tmp_path / "noise_map.fits", np.ones(shape), header)
    _write(tmp_path / "psf.fits", np.ones((3, 3)), fits.Header())

    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    dataset = _load_imaging(tmp_path, orientation="north_up")
    assert dataset.shape_native == (16, 16)
    assert dataset.sky_frame == "north_up"

    mask = _library_mask(dataset.shape_native)

    assert dataset.apply_noise_scaling(mask=mask).sky_frame == "north_up"

    masked = dataset.apply_mask(mask=mask)
    trimmed = masked.trimmed_after_convolution_from(kernel_shape=(3, 3))
    assert trimmed.sky_frame == "north_up"
    assert trimmed.mask.sky_frame == "north_up"


@pytest.mark.parametrize("small_datasets", [False, True])
def test__implicit_mask_of_north_up_load__carries_the_frame(tmp_path, monkeypatch, small_datasets):
    """
    Without an explicit ``apply_mask``, the implicit all-false mask of north-up imaging is in the data's frame
    (also after the small-datasets cap crops and rebuilds it), so arrays the library computes on it carry the
    frame. A default load's implicit mask stays ``"unknown"``.
    """
    shape = (20, 21)
    header = _north_up_header()
    header["CRPIX1"] = (shape[1] + 1) / 2.0
    header["CRPIX2"] = (shape[0] + 1) / 2.0
    _write(tmp_path / "data.fits", 1.0 + np.arange(np.prod(shape), dtype=float).reshape(shape), header)
    _write(tmp_path / "noise_map.fits", np.ones(shape), header)
    _write(tmp_path / "psf.fits", np.ones((3, 3)), fits.Header())

    if small_datasets:
        monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    dataset = _load_imaging(tmp_path, orientation="north_up")
    assert dataset.mask.sky_frame == "north_up"

    model = aa.Array2D(values=np.ones(dataset.mask.pixels_in_mask), mask=dataset.mask)
    assert orientation_util.sky_frame_from(model) == "north_up"

    assert _load_imaging(tmp_path).mask.sky_frame == "unknown"


# --- Mask2D carries the frame ----------------------------------------------------------


def _north_up_mask():
    circular = aa.Mask2D.circular(shape_native=(7, 7), pixel_scales=1.0, radius=2.0)
    return aa.Mask2D(mask=np.asarray(circular), pixel_scales=1.0, sky_frame="north_up")


def test__mask__from_fits_records_frame(north_up_files):
    path, _, _, _, _ = north_up_files

    assert aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="native").sky_frame == "unknown"

    for orientation in ("north_up", "wcs"):
        mask = aa.Mask2D.from_fits(
            file_path=path / "mask.fits",
            pixel_scales=PIXEL_SCALE,
            orientation=orientation,
            resized_mask_shape=(11, 11),
        )
        assert mask.sky_frame == "north_up"


def test__mask__known_frame_implies_native_rows_and_rejects_unknown_values():
    mask = aa.Mask2D(mask=np.full((2, 2), False), pixel_scales=1.0, rows_native=False, sky_frame="north_up")
    assert mask.rows_native is True

    with pytest.raises(aa.exc.MaskException):
        aa.Mask2D(mask=np.full((2, 2), False), pixel_scales=1.0, sky_frame="south_up")


def test__mask__frame_survives_dict_round_trip():
    from autonerves.dictable import from_dict, to_dict

    assert from_dict(to_dict(_north_up_mask())).sky_frame == "north_up"

    # A dictionary written before the argument existed loads as unknown.
    old_dict = to_dict(_north_up_mask())
    old_dict["arguments"].pop("sky_frame")
    assert from_dict(old_dict).sky_frame == "unknown"


def test__mask__unknown_frame_left_out_of_to_dict():
    """
    A default mask's dictionary is byte-identical to one written before frames existed: no ``sky_frame`` key. It
    still loads, as do dictionaries of arrays on such masks.
    """
    import json

    from autonerves.dictable import from_dict, to_dict

    mask = aa.Mask2D.circular(shape_native=(7, 7), pixel_scales=1.0, radius=2.0)
    mask_dict = to_dict(mask)

    assert "sky_frame" not in mask_dict["arguments"]
    assert from_dict(json.loads(json.dumps(mask_dict))).sky_frame == "unknown"

    array = aa.Array2D(values=np.ones(mask.pixels_in_mask), mask=mask)
    assert "sky_frame" not in json.dumps(to_dict(array))

    assert to_dict(_north_up_mask())["arguments"]["sky_frame"] == "north_up"


def test__mask__frame_survives_pytree_flatten_and_old_aux_data():
    mask = _north_up_mask()

    leaves, aux_data = aa.Mask2D.instance_flatten(mask)
    hash(aux_data)
    keys, rows_native, sky_frame = aux_data
    assert "_sky_frame" not in keys
    assert sky_frame == "north_up"

    assert aa.Mask2D.instance_unflatten(aux_data, leaves).sky_frame == "north_up"

    # An auxiliary tuple from before the frame existed.
    old = aa.Mask2D.instance_unflatten((keys, rows_native), leaves)
    assert old.sky_frame == "unknown"


def test__mask__frame_survives_jax_jit():
    """
    Through the registration production uses for ``Mask2D`` (the jitted imaging simulator): the frame rides as
    static auxiliary data, so a jitted simulator still returns a valid pytree and a mask's frame survives ``jit``.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    image = aa.Array2D.no_mask(values=np.ones((7, 7)), pixel_scales=1.0)
    psf = aa.Convolver.from_gaussian(shape_native=(3, 3), sigma=1.0, pixel_scales=1.0)
    simulator = aa.SimulatorImaging(
        exposure_time=100.0, psf=psf, add_poisson_noise_to_data=False, noise_seed=1
    )

    simulated = jax.jit(lambda: simulator.via_image_from(image=image, xp=jnp))()
    assert simulated.data.mask.sky_frame == "unknown"

    @jax.jit
    def identity(mask):
        return mask

    out = identity(_north_up_mask())

    assert out.sky_frame == "north_up"
    assert out.rows_native is True
    assert identity(aa.Mask2D(mask=np.asarray(_north_up_mask()), pixel_scales=1.0)).sky_frame == "unknown"


def test__mask__frame_survives_pickle_and_old_pickle_defaults():
    mask = pickle.loads(pickle.dumps(_north_up_mask()))
    assert mask.sky_frame == "north_up"

    # A mask pickled before the attribute existed reads the class default.
    old = _north_up_mask()
    del old.__dict__["_sky_frame"]
    assert pickle.loads(pickle.dumps(old)).sky_frame == "unknown"


def test__mask__resized_from_keeps_a_known_frame_and_resets_default_provenance(north_up_files):
    path, _, _, _, _ = north_up_files

    north_up = _north_up_mask().resized_from(new_shape=(9, 9))
    assert north_up.sky_frame == "north_up"

    assert north_up.rows_native is True

    # A default mask resizes exactly as before frames existed: row provenance reset to native.
    external = aa.Mask2D.from_fits(file_path=path / "mask.fits", pixel_scales=PIXEL_SCALE, orientation="native")
    assert external.rows_native is False
    resized = external.resized_from(new_shape=(5, 5))
    assert resized.rows_native is True
    assert resized.sky_frame == "unknown"


# --- PYFRAME ---------------------------------------------------------------------------


def _hdu_list(rows_native=True):
    header = fits.Header()
    if rows_native:
        header["PYROWS"] = "NATIVE"
    return fits.HDUList([fits.PrimaryHDU(np.ones((3, 3)), header=header)])


def test__pyframe__stamped_only_for_known_frames_and_read_back():
    hdu_list = orientation_util.stamp_sky_frames(_hdu_list(), ["north_up"])
    assert hdu_list[0].header["PYFRAME"] == "NORTH_UP"
    assert aa.Header.from_row_card(hdu_list[0].header, restore_sky_frame=True).sky_frame == "north_up"
    assert aa.Header.from_row_card(hdu_list[0].header, restore_sky_frame=True).rows_native is True

    hdu_list = orientation_util.stamp_sky_frames(_hdu_list(), ["unknown"])
    assert "PYFRAME" not in hdu_list[0].header
    assert aa.Header.from_row_card(hdu_list[0].header, restore_sky_frame=True).sky_frame == "unknown"


def test__pyframe__refused_without_native_rows_or_with_unknown_value():
    with pytest.raises(aa.exc.OrientationException):
        orientation_util.stamp_sky_frames(_hdu_list(rows_native=False), ["north_up"])

    header = _hdu_list(rows_native=False)[0].header
    header["PYFRAME"] = "NORTH_UP"
    with pytest.raises(aa.exc.OrientationException, match="PYROWS"):
        aa.Header.from_row_card(header, restore_sky_frame=True)

    header = _hdu_list()[0].header
    header["PYFRAME"] = "SOUTH_UP"
    with pytest.raises(aa.exc.OrientationException, match="SOUTH_UP"):
        aa.Header.from_row_card(header, restore_sky_frame=True)


def test__pyframe__undefined_or_empty_card_is_refused_not_absent():
    """
    A ``PYFRAME`` card that is present but undefined (or empty) is invalid, not absent, with or without ``PYROWS``.
    """
    for value in (None, ""):
        for rows_native in (True, False):
            header = _hdu_list(rows_native=rows_native)[0].header
            header["PYFRAME"] = value
            with pytest.raises(aa.exc.OrientationException):
                aa.Header.from_row_card(header, restore_sky_frame=True)


def test__pyframe__ignored_by_from_row_card_unless_restoring():
    """
    Restoring the frame is opt-in (the aggregator): every other ``from_row_card`` caller (e.g. PyAutoLens twins)
    ignores the card, valid or not, as before ``PYFRAME`` existed.
    """
    hdu_list = orientation_util.stamp_sky_frames(_hdu_list(), ["north_up"])
    assert aa.Header.from_row_card(hdu_list[0].header).sky_frame == "unknown"

    for value in ("SOUTH_UP", None):
        header = _hdu_list(rows_native=False)[0].header
        header["PYFRAME"] = value
        header_obj = aa.Header.from_row_card(header)
        assert header_obj.sky_frame == "unknown"
        assert header_obj.rows_native is False


def test__pyframe__not_read_by_general_loads(tmp_path):
    """
    Ruling R3: only the aggregator's rebuild honours the card; a general load takes its frame from ``orientation``.
    """
    hdu_list = orientation_util.stamp_sky_frames(_hdu_list(), ["north_up"])
    hdu_list.writeto(tmp_path / "stamped.fits")

    array = aa.Array2D.from_fits(file_path=tmp_path / "stamped.fits", pixel_scales=1.0)
    assert array.header.sky_frame == "unknown"
    assert orientation_util.sky_frame_from(array) == "unknown"
