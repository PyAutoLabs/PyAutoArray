"""
The marks which show the grid offset and rotation of a fit's ``dataset_model`` on its model image.

Their signs are tested against real fits in PyAutoGalaxy (``test_fit_dataset_model_plots.py``).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import autoarray as aa
from autoarray.plot.array import plot_array
from autoarray.plot.utils import GRID_TRANSFORM_GID, draw_grid_transform


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _axes(size=6.0):
    _, ax = plt.subplots()
    extent = (-size / 2.0, size / 2.0, -size / 2.0, size / 2.0)
    ax.set_xlim(*extent[:2])
    ax.set_ylim(*extent[2:])
    return ax, extent


def _marks(ax):
    """The labels, the vectors of the arrows and the lines which were drawn, in (x, y)."""
    marks = [a for a in ax.get_children() if a.get_gid() == GRID_TRANSFORM_GID]
    labels = []
    arrows, lines = [], []
    for mark in marks:
        if isinstance(mark, matplotlib.text.Annotation):
            arrows.append(np.array(mark.xy) - np.array(mark.xyann))
        elif isinstance(mark, matplotlib.text.Text):
            labels.append(mark.get_text().replace("\u2212", "-").replace("\u2033", '"'))
        else:
            lines.append(np.array(mark.get_xydata()))
    return labels, arrows, lines


def _angle(line):
    """Anticlockwise from the line which points up, in degrees."""
    x, y = line[-1] - line[0]
    return np.rad2deg(np.arctan2(-x, y))


@pytest.mark.parametrize(
    "dataset_model",
    [
        aa.DatasetModel(),
        aa.DatasetModel(background_sky_level=1.0),
        aa.DatasetModel(grid_offset=(-0.0, 0.0), grid_rotation_angle=360.0),
    ],
)
def test__no_offset_or_rotation__nothing_drawn(dataset_model):
    ax, extent = _axes()
    number = len(ax.get_children())

    draw_grid_transform(ax, extent, dataset_model)

    assert len(ax.get_children()) == number


def test__plot_array__file_only_changes_with_an_offset_or_rotation(tmp_path, monkeypatch):
    monkeypatch.setattr("autoarray.plot.array._FAST_PLOTS", False)
    monkeypatch.setattr("autoarray.plot.utils._FAST_PLOTS", False)
    array = aa.Array2D.no_mask(np.arange(100.0).reshape(10, 10), pixel_scales=0.5)

    def file_from(name, **kwargs):
        plot_array(
            array, output_path=str(tmp_path), output_filename=name, output_format="png", **kwargs
        )
        return (tmp_path / f"{name}.png").read_bytes()

    without = file_from("without")

    assert file_from("identity", dataset_model=aa.DatasetModel()) == without
    for dataset_model in (
        aa.DatasetModel(grid_offset=(0.02, -0.01)),
        aa.DatasetModel(grid_rotation_angle=0.3),
    ):
        assert file_from("marked", dataset_model=dataset_model) != without


@pytest.mark.parametrize("origin_imshow, sign_y", [("upper", 1.0), ("lower", -1.0)])
@pytest.mark.parametrize(
    "grid_offset, value, to_scale",
    [
        ((0.6, -0.4), '(+0.6", -0.4")', True),
        ((0.02, -0.01), '(+0.02", -0.01")', False),
        ((-3.0, 4.0), '(-3", +4")', False),
        ((0.0, 0.5), '(+0", +0.5")', True),
    ],
)
def test__offset__arrow_and_label(grid_offset, value, to_scale, origin_imshow, sign_y):
    ax, extent = _axes()
    draw_grid_transform(
        ax, extent, aa.DatasetModel(grid_offset=grid_offset), origin_imshow
    )
    (label,), (arrow,), lines = _marks(ax)

    assert lines == []
    assert value in label
    assert ("not to scale" in label) is not to_scale

    shift = np.array([grid_offset[1], sign_y * grid_offset[0]])
    if to_scale:
        assert arrow == pytest.approx(shift)
    else:
        assert np.hypot(*arrow) == pytest.approx(0.12 * 6.0)
        assert arrow / np.hypot(*arrow) == pytest.approx(shift / np.hypot(*shift))


@pytest.mark.parametrize(
    "grid_rotation_angle, origin_imshow, drawn, value, to_scale",
    [
        (40.0, "upper", -40.0, "40\u00b0 clockwise", True),
        (-40.0, "upper", 40.0, "40\u00b0 anticlockwise", True),
        (40.0, "lower", 40.0, "40\u00b0 anticlockwise", True),
        (0.3, "upper", -30.0, "0.3\u00b0 clockwise", False),
        (-0.3, "upper", 30.0, "0.3\u00b0 anticlockwise", False),
        (350.0, "upper", 30.0, "10\u00b0 anticlockwise", False),
    ],
)
def test__rotation__turned_line_and_label(
    grid_rotation_angle, origin_imshow, drawn, value, to_scale
):
    ax, extent = _axes()
    draw_grid_transform(
        ax,
        extent,
        aa.DatasetModel(grid_rotation_angle=grid_rotation_angle),
        origin_imshow,
    )
    (label,), (arrow,), (reference, turned, arc) = _marks(ax)

    assert f"\n{value}" in label
    assert ("not to scale" in label) is not to_scale

    assert _angle(reference) == pytest.approx(0.0)
    assert _angle(turned) == pytest.approx(drawn)

    # The head of the curved arrow goes to the turned line.
    vertex = reference[0]
    head = next(a for a in ax.texts if getattr(a, "arrow_patch", None) is not None).xy
    assert _angle(np.array([vertex, head])) == pytest.approx(drawn)
    assert np.sign(arrow[0]) == -np.sign(drawn)


def test__marks_stay_in_the_top_corners():
    ax, extent = _axes()
    draw_grid_transform(
        ax, extent, aa.DatasetModel(grid_offset=(1.0, 0.1), grid_rotation_angle=-170.0)
    )
    ax.figure.canvas.draw()

    labels, arrows, lines = _marks(ax)
    assert len(labels) == 2 and len(arrows) == 2

    for mark in ax.get_children():
        if mark.get_gid() == GRID_TRANSFORM_GID:
            box = mark.get_window_extent().transformed(ax.transAxes.inverted())
            assert box.x0 > 0.0 and box.x1 < 1.0 and box.y0 > 0.5 and box.y1 < 1.0
            assert box.x1 < 0.5 or box.x0 > 0.5


def _rotation(angle):
    """The matrix, in (y, x) order, which `grid_rotation_angle` applies."""
    cos, sin = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return np.array([[cos, sin], [-sin, cos]])


UP_DOWN, LEFT_RIGHT = np.diag([-1.0, 1.0]), np.diag([1.0, -1.0])


@pytest.mark.parametrize("grid_rotation_angle", [0.0, 25.0, -70.0])
@pytest.mark.parametrize("origin_imshow", ["upper", "lower"])
def test__rotation_in_linear_map__same_marks_as_grid_rotation_angle(
    grid_rotation_angle, origin_imshow
):
    """`DatasetModel.from_wcs` puts the roll of an exposure in the `grid_linear_map`."""

    def marks_from(**kwargs):
        ax, extent = _axes()
        dataset_model = aa.DatasetModel(grid_offset=(0.6, -0.4), **kwargs)
        draw_grid_transform(ax, extent, dataset_model, origin_imshow)
        return _marks(ax)

    labels, arrows, lines = marks_from(
        grid_rotation_angle=grid_rotation_angle, grid_linear_map=_rotation(40.0)
    )
    expected = marks_from(grid_rotation_angle=grid_rotation_angle + 40.0)

    assert len(labels) == 2
    assert labels == expected[0]
    assert np.array(arrows) == pytest.approx(np.array(expected[1]))
    for line, expected_line in zip(lines, expected[2], strict=True):
        assert line == pytest.approx(expected_line)


@pytest.mark.parametrize(
    "grid_linear_map, label",
    [
        # The inverse of the map, which moves the model, is a flip and then a turn.
        (UP_DOWN, "Model flipped\nup-down"),
        (LEFT_RIGHT, "Model flipped\nleft-right"),
        (UP_DOWN @ _rotation(30.0), "30\u00b0 clockwise\nafter up-down flip"),
        (LEFT_RIGHT @ _rotation(-30.0), "30\u00b0 anticlockwise\nafter left-right flip"),
        (-np.eye(2), "180\u00b0 anticlockwise"),
        (np.eye(2) / 1.05, "Model\nscaled by 1.05"),
        (np.diag([1.0 / 1.05, 1.0 / 0.97]), "Model\nstretched 0.97 to 1.05"),
        (
            UP_DOWN @ np.diag([1.0 / 1.05, 1.0 / 0.97]) @ _rotation(30.0),
            "30\u00b0 clockwise\nafter up-down flip\nstretched 0.97 to 1.05",
        ),
        (1.0002 * _rotation(30.0), "30\u00b0 clockwise"),
        (np.eye(2) * 0.998, "Model\nscaled by 1.002"),
        (_rotation(0.1), "0.1\u00b0 clockwise\nnot to scale"),
    ],
)
def test__linear_map__label_says_if_it_is_more_than_a_rotation(grid_linear_map, label):
    ax, extent = _axes()
    draw_grid_transform(ax, extent, aa.DatasetModel(grid_linear_map=grid_linear_map))
    (text,), _, lines = _marks(ax)

    assert text.replace("Model rotation\n", "") == label
    assert len(lines) == (3 if "clockwise" in label else 0)


@pytest.mark.parametrize(
    "grid_linear_map", [np.eye(2), _rotation(1.0e-12), _rotation(0.03), _rotation(-0.03)]
)
def test__linear_map_of_identity__nothing_drawn(grid_linear_map):
    ax, extent = _axes()
    draw_grid_transform(ax, extent, aa.DatasetModel(grid_linear_map=grid_linear_map))

    assert _marks(ax) == ([], [], [])


def test__small_rotation_with_linear_map__drawn_if_it_was_set():
    """The WCS of an exposure without a roll gives a turn too small to see, but a fitted angle is always shown."""
    ax, extent = _axes()
    dataset_model = aa.DatasetModel(
        grid_rotation_angle=0.03, grid_linear_map=_rotation(0.001)
    )
    draw_grid_transform(ax, extent, dataset_model)

    assert _marks(ax)[0] == ["Model rotation\n0.031\u00b0 clockwise\nnot to scale"]
