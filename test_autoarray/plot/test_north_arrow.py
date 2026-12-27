"""
The north arrow drawn on plots of north-up data (PyAutoArray#751).

A plot of the data itself asks ``plot_array`` for a north arrow (``north_arrow=True``). It is drawn only when the
data's sky frame is ``"north_up"`` and the ``general.north_arrow`` config switch is on.
"""

import numpy as np
import pytest
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import autoarray as aa
from autoarray import fixtures
from autoarray.plot.array import plot_array
from autoarray.plot.utils import NORTH_ARROW_GID, draw_north_arrow
from autoarray.structures.arrays.orientation import sky_frame_from
from autoarray.dataset.plot import imaging_plots, interferometer_plots

from autonerves import conf


def _mask_7x7(sky_frame):
    return aa.Mask2D(
        mask=np.array(fixtures.make_mask_2d_7x7()),
        pixel_scales=(1.0, 1.0),
        sky_frame=sky_frame,
    )


def _imaging(sky_frame):
    mask = _mask_7x7(sky_frame)
    return aa.Imaging(
        data=aa.Array2D(values=np.array(fixtures.make_image_7x7().native), mask=mask),
        noise_map=aa.Array2D(values=np.array(fixtures.make_noise_map_7x7().native), mask=mask),
        psf=fixtures.make_psf_3x3(),
        over_sample_size_lp=1,
    )


def _interferometer(sky_frame):
    return aa.Interferometer(
        data=fixtures.make_visibilities_7(),
        noise_map=fixtures.make_visibilities_noise_map_7(),
        uv_wavelengths=fixtures.make_uv_wavelengths_7x2(),
        real_space_mask=_mask_7x7(sky_frame),
        transformer_class=aa.TransformerDFT,
    )


def _arrow_artists(ax):
    return [
        artist for artist in ax.get_children() if artist.get_gid() == NORTH_ARROW_GID
    ]


def _labels(ax):
    """The N and E labels (the arrows are annotations with empty text, so they are left out)."""
    return sorted(
        artist.get_text()
        for artist in ax.texts
        if artist.get_gid() == NORTH_ARROW_GID and artist.get_text()
    )


@pytest.fixture(name="captured")
def make_captured(monkeypatch):
    """Capture the figure each dataset subplot saves instead of writing it."""
    figures = []

    def _capture(fig, *args, **kwargs):
        figures.append(fig)

    monkeypatch.setattr(imaging_plots, "subplot_save", _capture)
    monkeypatch.setattr(interferometer_plots, "subplot_save", _capture)
    yield figures
    plt.close("all")


@pytest.fixture(name="north_arrow_off")
def make_north_arrow_off(tmp_path):
    """Push a config whose ``visualize/general.yaml`` turns the north arrow off."""
    (tmp_path / "visualize").mkdir()
    (tmp_path / "visualize" / "general.yaml").write_text(
        "general:\n  north_arrow: false\n"
    )
    configs = list(conf.instance.configs)
    conf.instance.push(new_path=str(tmp_path))
    yield
    conf.instance.configs = configs


def test__north_up_imaging_data_panels_draw_the_arrow(captured):
    dataset = _imaging("north_up")

    assert dataset.sky_frame == "north_up"

    imaging_plots.subplot_imaging_dataset(dataset)

    axes = captured[0].axes
    data, data_log10, noise_map = axes[0], axes[1], axes[2]

    assert data.get_title() == "Data"
    assert len(_arrow_artists(data)) == 4
    assert _labels(data) == ["E", "N"]
    assert len(_arrow_artists(data_log10)) == 4
    assert _arrow_artists(noise_map) == []


def test__north_up_imaging_intro_and_list_image_panels_draw_the_arrow(captured):
    dataset = _imaging("north_up")

    imaging_plots.subplot_imaging_dataset_intro(dataset)
    imaging_plots.subplot_imaging_dataset_list([dataset])

    intro_axes = captured[0].axes
    assert intro_axes[0].get_title() == "Image"
    assert _labels(intro_axes[0]) == ["E", "N"]
    assert all(_arrow_artists(ax) == [] for ax in intro_axes[1:])

    list_axes = captured[1].axes
    assert _labels(list_axes[0]) == ["E", "N"]
    assert all(_arrow_artists(ax) == [] for ax in list_axes[1:])


def test__interferometer_dirty_image_follows_the_dataset_sky_frame(captured):
    """
    The dirty image of a dataset whose mask is north-up has no arrow: ``Interferometer.sky_frame`` stays
    ``"unknown"`` until north-up phase 2c, and the arrow follows the dataset's frame, not the mask's.
    """
    dataset = _interferometer("north_up")

    assert sky_frame_from(dataset.dirty_image_natural) == "north_up"
    assert dataset.sky_frame == "unknown"

    interferometer_plots.subplot_interferometer_dataset(dataset)

    assert all(_arrow_artists(ax) == [] for ax in captured[0].axes)


def test__north_up_interferometer_dirty_image_draws_the_arrow(captured, monkeypatch):
    """Once an interferometer dataset is north-up (phase 2c), its dirty-image panels draw the arrow."""
    monkeypatch.setattr(
        aa.Interferometer, "sky_frame", property(lambda self: "north_up")
    )
    dataset = _interferometer("north_up")

    interferometer_plots.subplot_interferometer_dataset(dataset)
    interferometer_plots.subplot_interferometer_dirty_images(dataset)

    dataset_axes = captured[0].axes
    dirty_image = [ax for ax in dataset_axes if ax.get_title() == "Dirty Image"][0]
    assert _labels(dirty_image) == ["E", "N"]
    assert sum(len(_arrow_artists(ax)) for ax in dataset_axes) == 4

    dirty_axes = captured[1].axes
    dirty_image = [ax for ax in dirty_axes if ax.get_title() == "Dirty Image"][0]
    assert _labels(dirty_image) == ["E", "N"]
    assert sum(len(_arrow_artists(ax)) for ax in dirty_axes) == 4


def test__unknown_frame_draws_no_arrow(captured):
    imaging = _imaging("unknown")
    interferometer = _interferometer("unknown")

    assert imaging.sky_frame == "unknown"

    imaging_plots.subplot_imaging_dataset(imaging)
    imaging_plots.subplot_imaging_dataset_intro(imaging)
    interferometer_plots.subplot_interferometer_dataset(interferometer)

    for fig in captured:
        assert all(_arrow_artists(ax) == [] for ax in fig.axes)


def test__config_switch_off_draws_no_arrow(captured, north_arrow_off, monkeypatch):
    monkeypatch.setattr(
        aa.Interferometer, "sky_frame", property(lambda self: "north_up")
    )
    imaging_plots.subplot_imaging_dataset(_imaging("north_up"))
    interferometer_plots.subplot_interferometer_dataset(_interferometer("north_up"))

    for fig in captured:
        assert all(_arrow_artists(ax) == [] for ax in fig.axes)


def test__plot_array_draws_no_arrow_unless_asked():
    array = aa.Array2D(
        values=np.array(fixtures.make_image_7x7().native), mask=_mask_7x7("north_up")
    )

    fig, ax = plt.subplots()
    plot_array(array, ax=ax)
    assert _arrow_artists(ax) == []

    plot_array(array, ax=ax, north_arrow=True)
    assert _labels(ax) == ["E", "N"]
    plt.close(fig)


def test__plot_array_plain_ndarray_uses_the_given_sky_frame():
    values = np.ones((5, 5))
    extent = (-2.5, 2.5, -2.5, 2.5)

    fig, ax = plt.subplots()
    plot_array(values, ax=ax, extent=extent, north_arrow=True)
    assert _arrow_artists(ax) == []

    plot_array(values, ax=ax, extent=extent, north_arrow=True, sky_frame="north_up")
    assert _labels(ax) == ["E", "N"]
    plt.close(fig)


@pytest.mark.parametrize("origin_imshow, north_sign", [("upper", 1.0), ("lower", -1.0)])
def test__arrows_point_north_and_east_in_display(origin_imshow, north_sign):
    values = np.ones((5, 5))
    extent = (-2.5, 2.5, -2.5, 2.5)

    fig, ax = plt.subplots()
    plot_array(
        values,
        ax=ax,
        extent=extent,
        north_arrow=True,
        sky_frame="north_up",
        origin_imshow=origin_imshow,
    )

    annotations = [
        artist
        for artist in _arrow_artists(ax)
        if isinstance(artist, matplotlib.text.Annotation)
    ]
    north_arrow, east_arrow = annotations

    # N: the tip is north of the tail (+y under "upper", reflected to -y under "lower"), x unchanged.
    (tail_x, tail_y), (tip_x, tip_y) = north_arrow.xyann, north_arrow.xy
    assert np.sign(tip_y - tail_y) == north_sign
    assert tip_x == pytest.approx(tail_x)

    # E: east is -x in the north-up frame (+x is west), under either origin.
    (tail_x, tail_y), (tip_x, tip_y) = east_arrow.xyann, east_arrow.xy
    assert tip_x < tail_x
    assert tip_y == pytest.approx(tail_y)

    assert _labels(ax) == ["E", "N"]
    plt.close(fig)


@pytest.mark.parametrize(
    "kwargs, color, outline_color",
    [
        ({}, "w", "k"),
        ({"color": "k", "outline_color": "w"}, "k", "w"),
    ],
)
def test__draw_north_arrow__colours(kwargs, color, outline_color):
    """White with a black outline by default; both colours reach the two arrows and the two labels."""
    fig, ax = plt.subplots()
    draw_north_arrow(ax, (-2.5, 2.5, -2.5, 2.5), **kwargs)

    artists = _arrow_artists(ax)
    assert len(artists) == 4

    for artist in artists:
        drawn = getattr(artist, "arrow_patch", None) or artist
        drawn_color = drawn.get_color() if drawn is artist else drawn.get_edgecolor()
        assert matplotlib.colors.same_color(drawn_color, color)

        (effect,) = drawn.get_path_effects()
        assert effect._gc["foreground"] == outline_color
    plt.close(fig)
