import autoarray.plot as aplt
from autoarray import exc
from autoarray.inversion.mappers.abstract import Mapper
from autoarray.inversion.plot import inversion_plots
from autoarray.inversion.plot.inversion_plots import save_reconstruction_csv

import csv
import numpy as np
import pytest
from pathlib import Path

directory = Path(__file__).resolve().parent


@pytest.fixture(name="plot_path")
def make_plot_path_setup():
    return Path(Path(__file__).resolve().parent) / "files" / "plots" / "inversion"


def test__individual_attributes_are_output_for_all_mappers(
    rectangular_inversion_7x7_3x3,
    grid_2d_irregular_7x7_list,
    plot_path,
    plot_patch,
):
    aplt.plot_array_2d(
        array=rectangular_inversion_7x7_3x3.mapped_reconstructed_operated_data,
        output_path=plot_path,
        output_filename="reconstructed_operated_data",
        output_format="png",
    )

    assert str(Path(plot_path) / "reconstructed_operated_data.png") in plot_patch.paths

    mapper = rectangular_inversion_7x7_3x3.cls_list_from(cls=Mapper)[0]
    pixel_values = rectangular_inversion_7x7_3x3.reconstruction_dict[mapper]

    aplt.plot_mapper(
        mapper=mapper,
        solution_vector=pixel_values,
        output_path=plot_path,
        output_filename="reconstruction",
        output_format="png",
    )

    assert str(Path(plot_path) / "reconstruction.png") in plot_patch.paths


def test__inversion_subplot_of_mapper__is_output_for_all_inversions(
    imaging_7x7,
    rectangular_inversion_7x7_3x3,
    plot_path,
    plot_patch,
):
    aplt.subplot_of_mapper(
        inversion=rectangular_inversion_7x7_3x3,
        mapper_index=0,
        output_path=plot_path,
        output_format="png",
    )
    assert str(Path(plot_path) / "inversion_0.png") in plot_patch.paths

    aplt.subplot_mappings(
        inversion=rectangular_inversion_7x7_3x3,
        pixelization_index=0,
        output_path=plot_path,
        output_format="png",
    )
    assert str(Path(plot_path) / "mappings_0.png") in plot_patch.paths


def test__inversion_subplot_of_mapper__singular_curvature_reg_matrix(
    rectangular_inversion_7x7_3x3,
    plot_path,
    plot_patch,
    monkeypatch,
):
    inversion = rectangular_inversion_7x7_3x3

    params = inversion.linear_obj_list[0].params

    monkeypatch.setattr(
        type(inversion),
        "reconstruction_covariance_matrix",
        property(lambda self: np.linalg.inv(np.zeros((params, params)))),
    )

    with pytest.raises(np.linalg.LinAlgError):
        inversion.reconstruction_noise_map_dict

    aplt.subplot_of_mapper(
        inversion=inversion,
        mapper_index=0,
        output_path=plot_path,
        output_format="png",
    )

    assert str(Path(plot_path) / "inversion_0.png") in plot_patch.paths


def test__inversion_subplots__data_subtracted_dict_raises_inversion_exception(
    rectangular_inversion_7x7_3x3,
    plot_path,
    plot_patch,
    monkeypatch,
):
    inversion = rectangular_inversion_7x7_3x3

    def _raise(self):
        raise exc.InversionException("built without data")

    monkeypatch.setattr(type(inversion), "data_subtracted_dict", property(_raise))

    with pytest.raises(exc.InversionException):
        inversion.data_subtracted_dict

    aplt.subplot_of_mapper(
        inversion=inversion,
        mapper_index=0,
        output_path=plot_path,
        output_format="png",
    )
    assert str(Path(plot_path) / "inversion_0.png") in plot_patch.paths

    aplt.subplot_mappings(
        inversion=inversion,
        pixelization_index=0,
        output_path=plot_path,
        output_format="png",
    )
    assert str(Path(plot_path) / "mappings_0.png") in plot_patch.paths


def test__save_reconstruction_csv__singular_curvature_reg_matrix(
    rectangular_inversion_7x7_3x3,
    tmp_path,
    monkeypatch,
    catch_log_warnings,
):
    inversion = rectangular_inversion_7x7_3x3

    params = inversion.linear_obj_list[0].params

    monkeypatch.setattr(
        type(inversion),
        "reconstruction_covariance_matrix",
        property(lambda self: np.linalg.inv(np.zeros((params, params)))),
    )

    with pytest.raises(np.linalg.LinAlgError):
        inversion.reconstruction_noise_map_dict

    records = catch_log_warnings(inversion_plots.logger)

    save_reconstruction_csv(inversion=inversion, output_path=tmp_path)

    # The user is told why the column is nan.

    assert len(records) == 1
    assert "LinAlgError" in records[0].getMessage()
    assert "source_plane_reconstruction_0.csv as nan" in records[0].getMessage()

    csv_path = tmp_path / "source_plane_reconstruction_0.csv"

    assert csv_path.exists()

    with open(csv_path, mode="r") as f:
        reader = csv.reader(f)
        header_list = next(reader)
        row_list = [row for row in reader]

    # The column schema is unchanged, because consumers index the CSV by column name.

    assert header_list == ["y", "x", "reconstruction", "noise_map"]

    mapper = inversion.cls_list_from(cls=Mapper)[0]

    assert len(row_list) == len(mapper.source_plane_mesh_grid)

    for row in row_list:
        assert np.isfinite(float(row[0]))
        assert np.isfinite(float(row[1]))
        assert np.isnan(float(row[3]))


def test__subplot_mappings__delaunay_inversion(
    delaunay_inversion_9_3x3,
    plot_path,
    plot_patch,
):
    aplt.subplot_mappings(
        inversion=delaunay_inversion_9_3x3,
        pixelization_index=0,
        min_pixels=1,
        output_path=plot_path,
        output_filename="mappings_delaunay",
        output_format="png",
    )

    assert str(Path(plot_path) / "mappings_delaunay_0.png") in plot_patch.paths


def test__subplot_mappings__pix_indexes_bypasses_the_clump_finding(
    rectangular_inversion_7x7_3x3,
    plot_path,
    plot_patch,
):
    aplt.subplot_mappings(
        inversion=rectangular_inversion_7x7_3x3,
        pixelization_index=0,
        pix_indexes=[[0, 1], [8]],
        output_path=plot_path,
        output_filename="mappings_pix_indexes",
        output_format="png",
    )

    assert str(Path(plot_path) / "mappings_pix_indexes_0.png") in plot_patch.paths


def _array_free_inversion():
    """
    A rectangular-mesh inversion of an array-free `Interferometer` (built by
    `from_stream`), which has no transformer and no visibility-space
    `mapped_reconstructed_operated_data_dict`.
    """
    import autoarray as aa
    from autoarray.inversion.mesh.mesh.rectangular_rtu_adapt_density import (
        overlay_grid_from,
    )

    mask = aa.Mask2D.circular(shape_native=(10, 10), pixel_scales=0.5, radius=2.0)

    rng = np.random.default_rng(seed=3)
    uv_wavelengths = rng.normal(size=(60, 2)) * 1.0e5
    data = rng.normal(size=60) + 1j * rng.normal(size=60)
    sigma = rng.uniform(0.5, 2.0, size=60)

    dataset = aa.Interferometer.from_stream(
        [(uv_wavelengths, data, sigma + 1j * sigma)], mask
    )

    grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=1)
    mesh = aa.mesh.RectangularUniform(shape=(4, 4))
    interpolator = mesh.interpolator_from(
        source_plane_data_grid=grid,
        source_plane_mesh_grid=aa.Grid2DIrregular(
            overlay_grid_from(shape_native=(4, 4), grid=grid)
        ),
        adapt_data=None,
    )
    mapper = aa.Mapper(
        interpolator=interpolator, regularization=aa.reg.Constant(coefficient=1.0)
    )

    return aa.Inversion(dataset=dataset, linear_obj_list=[mapper])


def _record_titles(monkeypatch):
    from autoarray.inversion.plot import inversion_plots

    titles = []
    plot_array = inversion_plots.plot_array

    def _plot_array(array, *args, title=None, **kwargs):
        titles.append(title)
        return plot_array(array, *args, title=title, **kwargs)

    monkeypatch.setattr(inversion_plots, "plot_array", _plot_array)

    return titles


def test__subplot_of_mapper__array_free_interferometer_inversion(
    plot_path, plot_patch, monkeypatch
):
    pytest.importorskip("nufftax")

    inversion = _array_free_inversion()

    with pytest.raises(exc.InversionException):
        inversion.mapped_reconstructed_operated_data_dict

    titles = _record_titles(monkeypatch)

    aplt.subplot_of_mapper(
        inversion=inversion,
        mapper_index=0,
        output_path=plot_path,
        output_format="png",
    )

    assert str(Path(plot_path) / "inversion_0.png") in plot_patch.paths

    # The reconstructed-image panels are drawn from `mapped_reconstructed_data_dict`.
    assert "Reconstructed Image" in titles
    assert "Reconstructed Image (log10)" in titles
    assert "Mesh Pixel Grid Overlaid" in titles


def test__subplot_mappings__array_free_interferometer_inversion(
    plot_path, plot_patch, monkeypatch
):
    pytest.importorskip("nufftax")

    inversion = _array_free_inversion()

    titles = _record_titles(monkeypatch)

    aplt.subplot_mappings(
        inversion=inversion,
        pixelization_index=0,
        pix_indexes=[[0, 1], [8]],
        output_path=plot_path,
        output_filename="mappings",
        output_format="png",
    )

    assert str(Path(plot_path) / "mappings_0.png") in plot_patch.paths
    assert "Reconstructed Image" in titles
