"""
The warning if a noise-map or PSF whose rows were never resolved is paired with north-up data.
"""

import warnings

import numpy as np
import pytest

import autoarray as aa

PIXEL_SCALE = 0.1
SHAPE = (6, 6)


def _psf_values(round_=False):
    y, x = np.mgrid[-1:2, -1:2]
    values = np.exp(-0.5 * (y**2 + x**2))

    return values if round_ else values * np.array([[1.0], [1.0], [2.0]])


def _noise_values(constant=False):
    return np.full(SHAPE, 2.0) if constant else 1.0 + np.arange(36.0).reshape(SHAPE)


def _load(tmp_path, name, values, orientation, cls=aa.Array2D):
    """
    Load an array from a file of another tool, which does not say what its rows are.
    """
    from astropy.io import fits

    path = tmp_path / f"{name}.fits"
    fits.PrimaryHDU(values).writeto(path, overwrite=True)

    return cls.from_fits(path, hdu=0, pixel_scales=PIXEL_SCALE, orientation=orientation)


def _dataset(tmp_path, data="north_up", noise="north_up", psf="north_up", **values):
    return aa.Imaging(
        data=_load(tmp_path, "data", np.ones(SHAPE), data),
        noise_map=_load(
            tmp_path, "noise", values.get("noise_v", _noise_values()), noise
        ),
        psf=_load(
            tmp_path, "psf", values.get("psf_v", _psf_values()), psf, aa.Convolver
        ),
    )


@pytest.mark.parametrize(
    "kwargs, name",
    [
        (dict(noise="native"), "its noise-map was loaded"),
        (dict(psf="native"), "its PSF was loaded"),
        (dict(noise="native", psf="native"), "its noise-map and PSF were loaded"),
    ],
)
def test__unresolved_companion_of_north_up_data__one_warning_at_the_line_of_the_user(
    tmp_path, kwargs, name
):
    with pytest.warns(UserWarning, match=name) as record:
        dataset = _dataset(tmp_path, **kwargs)

    assert len(record) == 1
    assert record[0].filename == __file__

    # The datasets made from it do not repeat the warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        masked = dataset.apply_mask(
            aa.Mask2D.circular(SHAPE, radius=0.25, pixel_scales=PIXEL_SCALE)
        )
        masked.apply_over_sampling(over_sample_size_lp=2)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(data="native", noise="native", psf="native"),
        # The same upside down.
        dict(noise="native", noise_v=_noise_values(constant=True)),
        dict(psf="native", psf_v=_psf_values(round_=True)),
    ],
)
def test__no_warning_if_it_cannot_be_upside_down(tmp_path, kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _dataset(tmp_path, **kwargs)


def test__no_warning_for_plain_arrays(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        aa.Imaging(
            data=_load(tmp_path, "data", np.ones(SHAPE), "north_up"),
            noise_map=aa.Array2D.no_mask(_noise_values(), pixel_scales=PIXEL_SCALE),
            psf=aa.Convolver(
                kernel=aa.Array2D.no_mask(_psf_values(), pixel_scales=PIXEL_SCALE)
            ),
        )
