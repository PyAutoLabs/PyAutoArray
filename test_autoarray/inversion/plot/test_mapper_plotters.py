import pytest

import autoarray as aa
import autoarray.plot as aplt
from pathlib import Path

directory = Path(__file__).resolve().parent


@pytest.fixture(name="plot_path")
def make_plot_path_setup():
    return Path(Path(__file__).resolve().parent) / "files" / "structures"


def test__plot_mapper(
    rectangular_mapper_7x7_3x3,
    delaunay_mapper_9_3x3,
    plot_path,
    plot_patch,
):
    aplt.plot_mapper(
        mapper=rectangular_mapper_7x7_3x3,
        output_path=plot_path,
        output_filename="mapper1",
        output_format="png",
    )

    assert str(Path(plot_path) / "mapper1.png") in plot_patch.paths


def test__plot_mapper__zoom_extent_scale__widens_extent_around_centre(
    rectangular_mapper_7x7_3x3,
    plot_path,
    plot_patch,
):
    aplt.plot_mapper(
        mapper=rectangular_mapper_7x7_3x3,
        zoom_extent_scale=2.5,
        output_path=plot_path,
        output_filename="mapper_mid_zoom",
        output_format="png",
    )

    assert str(Path(plot_path) / "mapper_mid_zoom.png") in plot_patch.paths


def test__subplot_image_and_mapper(
    imaging_7x7,
    rectangular_mapper_7x7_3x3,
    delaunay_mapper_9_3x3,
    plot_path,
    plot_patch,
):
    aplt.subplot_image_and_mapper(
        mapper=rectangular_mapper_7x7_3x3,
        image=imaging_7x7.data,
        output_path=plot_path,
        output_format="png",
    )
    assert str(Path(plot_path) / "image_and_mapper.png") in plot_patch.paths


def test__subplot_image_and_mapper__with_regions(
    imaging_7x7,
    rectangular_mapper_7x7_3x3,
    plot_path,
    plot_patch,
):
    mappings = rectangular_mapper_7x7_3x3.mappings_from(pix_indexes=[[0, 1], [8]])

    aplt.subplot_image_and_mapper(
        mapper=rectangular_mapper_7x7_3x3,
        image=imaging_7x7.data,
        regions=mappings,
        region_labels=["1", "2"],
        output_path=plot_path,
        output_filename="image_and_mapper_regions",
        output_format="png",
    )

    assert str(Path(plot_path) / "image_and_mapper_regions.png") in plot_patch.paths


def _axes_limits(ax):
    x_min, x_max = sorted(ax.get_xlim())
    y_min, y_max = sorted(ax.get_ylim())
    return x_min, x_max, y_min, y_max


def test__plot_mapper__no_solution_vector__zooms_to_the_regions(
    rectangular_mapper_7x7_3x3,
):
    """
    With no reconstruction there is no brightest region to zoom to, so a figure of one mesh cell
    used to show the whole mesh with the cell as a speck. It now zooms to the regions drawn.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    mapping = rectangular_mapper_7x7_3x3.mappings_from(pix_indexes=[[0]])[0]

    figure, ax = plt.subplots()

    try:
        aplt.plot_mapper(
            mapper=rectangular_mapper_7x7_3x3,
            regions=[mapping.source_contours],
            ax=ax,
        )

        x_min, x_max, y_min, y_max = _axes_limits(ax)

        cell = mapping.source_contours[0]
        cell_width = float(np.ptp(cell[:, 1]))

        # The panel is the cell padded by 1.5, not the 3x3 mesh.
        assert x_max - x_min == pytest.approx(1.5 * cell_width)
        assert y_max - y_min == pytest.approx(1.5 * cell_width)

        # The drawn cell (after any display reflection) lies inside the panel.
        drawn = ax.patches[0].get_xy()

        assert np.all((drawn[:, 0] >= x_min - 1e-9) & (drawn[:, 0] <= x_max + 1e-9))
        assert np.all((drawn[:, 1] >= y_min - 1e-9) & (drawn[:, 1] <= y_max + 1e-9))
    finally:
        plt.close(figure)


def test__plot_mapper__no_solution_vector_no_regions__shows_the_whole_mesh(
    rectangular_mapper_7x7_3x3,
):
    import matplotlib.pyplot as plt

    from autoarray.geometry import geometry_util

    figure, ax = plt.subplots()

    try:
        aplt.plot_mapper(mapper=rectangular_mapper_7x7_3x3, ax=ax)

        expected = geometry_util.extent_symmetric_from(
            extent=rectangular_mapper_7x7_3x3.source_plane_mesh_grid.geometry.extent
        )

        x_min, x_max, _, _ = _axes_limits(ax)

        assert x_max - x_min == pytest.approx(expected[1] - expected[0])
    finally:
        plt.close(figure)


def test__plot_mapper__failure_is_logged_as_a_warning(
    rectangular_mapper_7x7_3x3, monkeypatch, caplog
):
    import logging

    from autoarray.inversion.plot import mapper_plots

    def _raise(**kwargs):
        raise RuntimeError("source panel broke")

    monkeypatch.setattr(mapper_plots, "plot_inversion_reconstruction", _raise)

    with caplog.at_level(logging.WARNING, logger=mapper_plots.logger.name):
        aplt.plot_mapper(mapper=rectangular_mapper_7x7_3x3, output_path="unused")

    records = [
        record for record in caplog.records if "source panel broke" in record.getMessage()
    ]

    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert records[0].exc_info is not None


def test__regions_extent_from__empty_or_degenerate_regions_give_none():
    import numpy as np

    from autoarray.plot.inversion import _regions_extent_from

    assert _regions_extent_from(regions=[]) is None
    assert _regions_extent_from(regions=[None]) is None
    assert _regions_extent_from(regions=[[np.zeros((5, 2))]]) is None

    extent = _regions_extent_from(
        regions=[[np.array([[1.0, 0.0], [1.0, 2.0], [0.0, 2.0], [1.0, 0.0]])]]
    )

    # Bounding box y [0, 1], x [0, 2]: half-width 1 padded to 1.5, centred on (0.5, 1.0).
    assert extent == pytest.approx((-0.5, 2.5, -1.0, 2.0))
