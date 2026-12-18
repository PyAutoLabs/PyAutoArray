"""
The north arrow on the data panel of PyAutoArray's fit subplots (PyAutoArray#753).

The data panel of an imaging fit (``fit.data``) and the dirty-image panel of an interferometer fit ask for a north
arrow, drawn only when the dataset is north-up. Model, residual and chi-squared panels never get one.
"""

import numpy as np
import pytest
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import autoarray as aa
from autoarray import fixtures
import autoarray.plot  # noqa: F401 (initialises the plot package before its fit modules)
from autoarray.fit.plot import fit_imaging_plots, fit_interferometer_plots
from autoarray.plot.utils import NORTH_ARROW_GID


def _fit_imaging(sky_frame):
    """A mock fit of a 7x7 imaging dataset whose data is in ``sky_frame``, masked by a library-built mask."""
    frame_mask = aa.Mask2D(
        mask=np.array(fixtures.make_mask_2d_7x7()),
        pixel_scales=(1.0, 1.0),
        sky_frame=sky_frame,
    )
    dataset = aa.Imaging(
        data=aa.Array2D(
            values=np.array(fixtures.make_image_7x7().native), mask=frame_mask
        ),
        noise_map=aa.Array2D(
            values=np.array(fixtures.make_noise_map_7x7().native), mask=frame_mask
        ),
        psf=fixtures.make_psf_3x3(),
        over_sample_size_lp=1,
    ).apply_mask(mask=fixtures.make_mask_2d_7x7())

    return aa.m.MockFitImaging(
        dataset=dataset, use_mask_in_fit=False, model_data=5.0 * dataset.data
    )


def _arrow_axes(fig):
    """The titles of the panels of ``fig`` that carry a north arrow."""
    return [
        ax.get_title()
        for ax in fig.axes
        if any(artist.get_gid() == NORTH_ARROW_GID for artist in ax.get_children())
    ]


@pytest.fixture(name="captured")
def make_captured(monkeypatch):
    """Capture the figure each fit subplot saves instead of writing it."""
    figures = []

    def _capture(fig, *args, **kwargs):
        figures.append(fig)

    monkeypatch.setattr(fit_imaging_plots, "subplot_save", _capture)
    monkeypatch.setattr(fit_interferometer_plots, "subplot_save", _capture)
    yield figures
    plt.close("all")


def test__imaging_fit__north_up__arrow_on_data_panel_only(captured):
    fit = _fit_imaging("north_up")

    assert fit.dataset.sky_frame == "north_up"

    fit_imaging_plots.subplot_fit_imaging(fit)

    assert _arrow_axes(captured[0]) == ["Data"]


def test__imaging_fit__unknown_frame__no_arrow(captured):
    fit_imaging_plots.subplot_fit_imaging(_fit_imaging("unknown"))

    assert _arrow_axes(captured[0]) == []


def test__interferometer_fit__dirty_image_follows_the_dataset_sky_frame(
    captured, monkeypatch
):
    fit = fixtures.make_fit_interferometer_7()

    assert fit.dataset.sky_frame == "unknown"

    fit_interferometer_plots.subplot_fit_interferometer_dirty_images(fit)

    assert _arrow_axes(captured[0]) == []

    monkeypatch.setattr(
        aa.Interferometer, "sky_frame", property(lambda self: "north_up")
    )

    fit_interferometer_plots.subplot_fit_interferometer_dirty_images(fit)

    assert _arrow_axes(captured[1]) == ["Dirty Image"]
