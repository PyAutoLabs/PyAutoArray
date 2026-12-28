from contextlib import nullcontext
import importlib.util

from astropy import units
from astropy.modeling import functional_models
from astropy.coordinates import Angle
import numpy as np
import pytest

import autoarray as aa
from autoarray.operators.convolver import ConvolverState
from pathlib import Path

test_data_path = Path(Path(__file__).resolve().parent) / "files"


@pytest.mark.parametrize(
    "pixel_scales, expected_pixel_scales",
    [
        (1.0, (1.0, 1.0)),
        (2.0, (2.0, 2.0)),
    ],
)
def test__no_blur__identity_kernel_with_correct_pixel_scales(
    pixel_scales, expected_pixel_scales
):
    convolver = aa.Convolver.no_blur(pixel_scales=pixel_scales)

    assert (
        convolver.kernel.native
        == np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    ).all()
    assert convolver.kernel.pixel_scales == expected_pixel_scales


def test__from_gaussian__normalized__kernel_values_match_expected():

    convolver = aa.Convolver.from_gaussian(
        shape_native=(3, 3),
        pixel_scales=1.0,
        centre=(0.1, 0.1),
        axis_ratio=0.9,
        angle=45.0,
        sigma=1.0,
        normalize=True,
    )

    assert convolver.kernel.native == pytest.approx(
        np.array(
            [
                [0.06281, 0.13647, 0.0970],
                [0.11173, 0.21589, 0.136477],
                [0.065026, 0.11173, 0.06281],
            ]
        ),
        1.0e-3,
    )


def test__from_gaussian__small_datasets__kernel_keeps_full_requested_shape(monkeypatch):
    """
    The `PYAUTO_SMALL_DATASETS` fast-mode cap shrinks datasets (and the grids paired with
    them) to 16x16, but a convolution kernel's shape is intrinsic to the operator. If the
    cap reached the grid the Gaussian is evaluated on, its 256 values would be wrapped in an
    `Array2D` at the uncapped `shape_native` of 961, raising an `ArrayException`.
    """
    monkeypatch.setenv("PYAUTO_SMALL_DATASETS", "1")

    convolver = aa.Convolver.from_gaussian(
        shape_native=(31, 31),
        pixel_scales=0.1,
        sigma=0.1,
    )

    assert convolver.kernel.shape_native == (31, 31)

    image = aa.Array2D.ones(shape_native=(16, 16), pixel_scales=0.1)

    with pytest.warns(UserWarning, match="No blurring_image provided"):
        blurred_image = convolver.convolved_image_from(image=image, blurring_image=None)

    assert blurred_image.shape_native == (16, 16)


def test__normalize__ones_kernel__each_element_equals_one_ninth():

    kernel_data = aa.Array2D.ones(shape_native=(3, 3), pixel_scales=1.0)

    convolver = aa.Convolver(kernel=kernel_data, normalize=True)

    assert convolver.kernel.native == pytest.approx(np.ones((3, 3)) / 9.0, 1e-3)


def test__convolved_image_from__matches_scipy_convolve2d():

    mask = aa.Mask2D.circular(
        shape_native=(30, 30), pixel_scales=(1.0, 1.0), radius=4.0
    )

    import scipy.signal

    kernel = aa.Array2D.no_mask(
        values=np.arange(49).reshape(7, 7), pixel_scales=mask.pixel_scales
    )
    image = aa.Array2D.no_mask(
        values=np.arange(900).reshape(30, 30), pixel_scales=mask.pixel_scales
    )

    blurred_image_via_scipy = scipy.signal.convolve2d(
        image.native, kernel.native, mode="same"
    )

    blurred_image_via_scipy = aa.Array2D.no_mask(
        values=blurred_image_via_scipy, pixel_scales=mask.pixel_scales
    )
    blurred_masked_image_via_scipy = aa.Array2D(
        values=blurred_image_via_scipy.native, mask=mask
    )

    # Now reproduce this data using the convolved_image_from function

    convolver = aa.Convolver(kernel=kernel)

    masked_image = aa.Array2D(values=image.native, mask=mask)

    blurring_mask = mask.derive_mask.blurring_from(
        kernel_shape_native=kernel.shape_native
    )

    blurring_image = aa.Array2D(values=image.native, mask=blurring_mask)

    blurred_masked_im_1 = convolver.convolved_image_from(
        image=masked_image, blurring_image=blurring_image
    )

    assert blurred_masked_image_via_scipy == pytest.approx(
        blurred_masked_im_1.array, 1e-4
    )


def test__convolve_imaged_from__no_blurring__matches_scipy_convolve2d_with_blurring_mask_zeroed():
    # Setup a blurred data, using the PSF to perform the convolution in 2D, then masks it to make a 1d array.

    mask = aa.Mask2D.circular(
        shape_native=(30, 30), pixel_scales=(1.0, 1.0), radius=4.0
    )

    import scipy.signal

    kernel = aa.Array2D.no_mask(
        values=np.arange(49).reshape(7, 7), pixel_scales=mask.pixel_scales
    )
    image = aa.Array2D.no_mask(
        values=np.arange(900).reshape(30, 30), pixel_scales=mask.pixel_scales
    )

    blurring_mask = mask.derive_mask.blurring_from(
        kernel_shape_native=kernel.shape_native
    )

    blurred_image_via_scipy = scipy.signal.convolve2d(
        image.native * blurring_mask, kernel.native, mode="same"
    )
    blurred_image_via_scipy = aa.Array2D.no_mask(
        values=blurred_image_via_scipy, pixel_scales=mask.pixel_scales
    )
    blurred_masked_image_via_scipy = aa.Array2D(
        values=blurred_image_via_scipy.native, mask=mask
    )

    # Now reproduce this data using the frame convolver_image

    masked_image = aa.Array2D(values=image.native, mask=mask)

    convolver = aa.Convolver(kernel=kernel)

    with pytest.warns(UserWarning, match="No blurring_image provided"):
        blurred_masked_im_1 = convolver.convolved_image_from(
            image=masked_image, blurring_image=None
        )

    assert blurred_masked_image_via_scipy == pytest.approx(
        blurred_masked_im_1.array, 1e-4
    )


def test__convolved_mapping_matrix_from__single_source_pixel__blurred_values_match_expected():
    mask = aa.Mask2D(
        mask=np.array(
            [
                [True, True, True, True, True, True],
                [True, False, False, False, False, True],
                [True, False, False, False, False, True],
                [True, False, False, False, False, True],
                [True, False, False, False, False, True],
                [True, True, True, True, True, True],
            ]
        ),
        pixel_scales=1.0,
    )

    kernel = aa.Array2D.no_mask(
        values=[[0, 0.0, 0], [0.4, 0.2, 0.3], [0, 0.1, 0]],
        pixel_scales=mask.pixel_scales,
    )

    convolver = aa.Convolver(kernel=kernel)

    mapping = np.array(
        [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [
                0,
                1,
                0,
            ],  # The 0.3 should be 'chopped' from this pixel as it is on the right-most edge
            [0, 0, 0],
            [1, 0, 0],
            [0, 0, 1],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ]
    )

    blurred_mapping = convolver.convolved_mapping_matrix_from(mapping, mask)

    assert blurred_mapping == pytest.approx(
        np.array(
            [
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
                [0, 0.4, 0],
                [0, 0.2, 0],
                [0.4, 0, 0],
                [0.2, 0, 0.4],
                [0.3, 0, 0.2],
                [0, 0.1, 0.3],
                [0, 0, 0],
                [0.1, 0, 0],
                [0, 0, 0.1],
                [0, 0, 0],
            ]
        ),
        rel=1.0e-4,
    )


def test__convolved_mapping_matrix_from__multiple_source_pixels__blurred_values_match_expected():
    mask = aa.Mask2D(
        mask=np.array(
            [
                [True, True, True, True, True, True],
                [True, False, False, False, False, True],
                [True, False, False, False, False, True],
                [True, False, False, False, False, True],
                [True, False, False, False, False, True],
                [True, True, True, True, True, True],
            ]
        ),
        pixel_scales=1.0,
    )

    kernel = aa.Array2D.no_mask(
        values=[[0, 0.0, 0], [0.4, 0.2, 0.3], [0, 0.1, 0]],
        pixel_scales=mask.pixel_scales,
    )

    convolver = aa.Convolver(kernel=kernel)

    mapping = np.array(
        [
            [0, 1, 0],
            [0, 1, 0],
            [0, 1, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [
                0,
                1,
                0,
            ],  # The 0.3 should be 'chopped' from this pixel as it is on the right-most edge
            [1, 0, 0],
            [1, 0, 0],
            [0, 0, 1],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ]
    )

    blurred_mapping = convolver.convolved_mapping_matrix_from(mapping, mask)

    assert blurred_mapping == pytest.approx(
        np.array(
            [
                [0, 0.6, 0],
                [0, 0.9, 0],
                [0, 0.5, 0],
                [0, 0.3, 0],
                [0, 0.1, 0],
                [0, 0.1, 0],
                [0, 0.5, 0],
                [0, 0.2, 0],
                [0.6, 0, 0],
                [0.5, 0, 0.4],
                [0.3, 0, 0.2],
                [0, 0.1, 0.3],
                [0.1, 0, 0],
                [0.1, 0, 0],
                [0, 0, 0.1],
                [0, 0, 0],
            ]
        ),
        abs=1e-4,
    )


def test__convolve_imaged_from__via_fft__sizes_not_precomputed__compare_numerical_value():

    # -------------------------------
    # Case 1: direct image convolution
    # -------------------------------
    mask = aa.Mask2D.circular(
        shape_native=(20, 20), pixel_scales=(1.0, 1.0), radius=5.0
    )

    image = aa.Array2D.no_mask(values=np.arange(400).reshape(20, 20), pixel_scales=1.0)
    masked_image = aa.Array2D(values=image.native, mask=mask)

    kernel = aa.Array2D.no_mask(
        values=np.arange(49).reshape(7, 7), pixel_scales=mask.pixel_scales
    )

    convolver_fft = aa.Convolver(
        kernel=kernel,
        use_fft=True,
        normalize=True,
    )

    blurring_mask = mask.derive_mask.blurring_from(
        kernel_shape_native=convolver_fft.kernel.shape_native
    )
    blurring_image = aa.Array2D(values=image.native, mask=blurring_mask)

    blurred_fft = convolver_fft.convolved_image_from(
        image=masked_image, blurring_image=blurring_image
    )

    assert blurred_fft.native.array[13, 13] == pytest.approx(249.5, abs=1e-6)


def _ground_truth_centres(n, pixel_scale):
    return (np.arange(n) - (n - 1) / 2.0) * pixel_scale


def _ground_truth_gaussian(y, x, sigma, centre=(0.0, 0.0)):
    r2 = (y - centre[0]) ** 2 + (x - centre[1]) ** 2
    return (1.0 / (sigma * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * r2 / sigma**2)


def _ground_truth_scene(over_sample_size):
    """
    The brute-force reference scene of PyAutoMind/feature/autoarray/oversampling_ground_truth.py:
    11x11 image at ps=1", circular mask r=3.5" (37 pixels), Gaussian source (sigma=1.2",
    centre (0.3, -0.4)"), Gaussian PSF (sigma=0.8") with fixed physical kernel radius 2.0".
    """
    s = over_sample_size

    mask = aa.Mask2D.circular(shape_native=(11, 11), pixel_scales=1.0, radius=3.5)

    kernel_n = int(2 * round(2.0 * s) + 1)
    kc = _ground_truth_centres(kernel_n, 1.0 / s)
    kyy, kxx = np.meshgrid(-kc, kc, indexing="ij")
    kernel = aa.Array2D.no_mask(
        values=_ground_truth_gaussian(kyy, kxx, 0.8), pixel_scales=1.0 / s
    )

    convolver = aa.Convolver(kernel=kernel, normalize=True, convolve_over_sample_size=s)

    grid = aa.Grid2D.from_mask(mask=mask, over_sample_size=s)

    blurring_mask = mask.derive_mask.blurring_from(
        kernel_shape_native=convolver.kernel_shape_image_resolution,
        allow_padding=True,
    )
    blurring_grid = aa.Grid2D.from_mask(mask=blurring_mask, over_sample_size=s)

    def eval_source(grid_over_sampled):
        arr = np.array(grid_over_sampled)
        return _ground_truth_gaussian(arr[:, 0], arr[:, 1], 1.2, (0.3, -0.4))

    image = eval_source(grid.over_sampled)
    blurring_image = eval_source(blurring_grid.over_sampled)

    return mask, convolver, image, blurring_image


def test__convolve_over_sample_size__matches_brute_force_ground_truth():
    mask, convolver, image, blurring_image = _ground_truth_scene(over_sample_size=2)

    convolved = convolver.convolved_image_from(
        image=image, blurring_image=blurring_image, mask=mask
    )
    convolved = np.array(convolved)

    assert convolved.sum() == pytest.approx(2.796562184524787e00, abs=1.0e-12)
    assert convolved[0] == pytest.approx(3.726289901353439e-02, abs=1.0e-12)
    assert convolved[17] == pytest.approx(2.025075336159483e-01, abs=1.0e-12)
    assert convolved[36] == pytest.approx(1.090767109119494e-02, abs=1.0e-12)


def test__convolve_over_sample_size_one__scene_matches_ground_truth():
    # The same scene through the unchanged s=1 path reproduces the brute-force
    # reference, pinning the test scene itself against the ground-truth script.
    mask, convolver, image, blurring_image = _ground_truth_scene(over_sample_size=1)

    image = aa.Array2D(values=image, mask=mask)
    blurring_mask = mask.derive_mask.blurring_from(
        kernel_shape_native=(5, 5), allow_padding=True
    )
    blurring_image = aa.Array2D(values=blurring_image, mask=blurring_mask)

    convolved = convolver.convolved_image_via_real_space_np_from(
        image=image, blurring_image=blurring_image
    )
    convolved = np.array(convolved)

    assert convolved.sum() == pytest.approx(2.807349652595196e00, abs=1.0e-12)
    assert convolved[0] == pytest.approx(3.655472905370449e-02, abs=1.0e-12)
    assert convolved[17] == pytest.approx(2.069771979137382e-01, abs=1.0e-12)
    assert convolved[36] == pytest.approx(1.042470837248629e-02, abs=1.0e-12)


def test__convolve_over_sample_size__mapping_matrix__delta_kernel_bins_rows():
    # With a delta-function fine kernel, oversampled convolution reduces to
    # binning the sub-resolution mapping matrix rows by their mean, testing the
    # permutation and bin-down independently of convolution numerics.
    mask = aa.Mask2D.circular(shape_native=(7, 7), pixel_scales=1.0, radius=2.5)
    s = 2

    delta = np.zeros((3, 3))
    delta[1, 1] = 1.0
    kernel = aa.Array2D.no_mask(values=delta, pixel_scales=1.0 / s)

    convolver = aa.Convolver(kernel=kernel, convolve_over_sample_size=s)

    n_sub = mask.pixels_in_mask * s**2
    rng = np.random.default_rng(1)
    mapping_matrix = rng.random((n_sub, 3))

    convolved = convolver.convolved_mapping_matrix_from(
        mapping_matrix=mapping_matrix, mask=mask
    )

    binned = mapping_matrix.reshape(mask.pixels_in_mask, s**2, 3).mean(axis=1)

    assert convolved == pytest.approx(binned, abs=1.0e-14)


def test__convolve_over_sample_size__validation():
    kernel_native = aa.Array2D.no_mask(values=np.ones((3, 3)), pixel_scales=1.0)
    kernel_fine = aa.Array2D.no_mask(values=np.ones((5, 5)), pixel_scales=0.5)

    with pytest.raises(TypeError):
        aa.Convolver(kernel=kernel_native, convolve_over_sample_size=2.0)

    with pytest.raises(aa.exc.KernelException):
        aa.Convolver(kernel=kernel_native, convolve_over_sample_size=0)

    mask = aa.Mask2D.circular(shape_native=(7, 7), pixel_scales=1.0, radius=2.5)

    # Kernel at image resolution handed to an oversampled convolver.
    convolver = aa.Convolver(kernel=kernel_native, convolve_over_sample_size=2)
    with pytest.raises(aa.exc.KernelException):
        convolver.state_from(mask=mask)

    convolver = aa.Convolver(kernel=kernel_fine, convolve_over_sample_size=2)

    # Binned (image-resolution) input is a distinct, explicit error.
    with (
        pytest.warns(UserWarning, match="No blurring_image provided"),
        pytest.raises(aa.exc.KernelException),
    ):
        convolver.convolved_image_from(
            image=np.ones(mask.pixels_in_mask), blurring_image=None, mask=mask
        )

    # No precomputed state and no mask.
    with pytest.raises(aa.exc.KernelException):
        convolver.convolved_image_from(
            image=np.ones(mask.pixels_in_mask * 4), blurring_image=None
        )


def test__kernel_shape_image_resolution():
    kernel = aa.Array2D.no_mask(values=np.ones((5, 5)), pixel_scales=1.0)
    convolver = aa.Convolver(kernel=kernel)
    assert convolver.kernel_shape_image_resolution == (5, 5)

    kernel_fine = aa.Array2D.no_mask(values=np.ones((9, 9)), pixel_scales=0.5)
    convolver = aa.Convolver(kernel=kernel_fine, convolve_over_sample_size=2)
    assert convolver.kernel_shape_image_resolution == (5, 5)

    kernel_fine = aa.Array2D.no_mask(values=np.ones((15, 15)), pixel_scales=1.0 / 3.0)
    convolver = aa.Convolver(kernel=kernel_fine, convolve_over_sample_size=3)
    assert convolver.kernel_shape_image_resolution == (7, 7)


def test__convolve_over_sample_size__blurring_mask_padding__delta_kernel_identity():
    # A mask close to the image edge forces blurring_from to pad its output to a
    # larger frame; the fine-state geometry must embed the image mask in that same
    # frame. With a delta fine kernel, convolution then reduces to binning the
    # over-sampled input — any frame/permutation misalignment breaks the identity.
    import warnings

    mask = aa.Mask2D.circular(shape_native=(11, 11), pixel_scales=1.0, radius=5.0)
    s = 2

    delta = np.zeros((9, 9))
    delta[4, 4] = 1.0
    kernel = aa.Array2D.no_mask(values=delta, pixel_scales=1.0 / s)
    convolver = aa.Convolver(kernel=kernel, convolve_over_sample_size=s)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        state = convolver.state_from(mask=mask)
        messages = [str(x.message) for x in w if "Mask padded" in str(x.message)]

    assert messages
    assert not any("np.int64" in message for message in messages)

    assert state.image_mask.shape_native == (11, 11)

    rng = np.random.default_rng(2)
    values_sub = rng.random(mask.pixels_in_mask * s**2)

    convolver = aa.Convolver(kernel=kernel, state=state, convolve_over_sample_size=s)
    with pytest.warns(UserWarning, match="No blurring_image provided"):
        convolved = convolver.convolved_image_from(
            image=values_sub, blurring_image=None, mask=mask
        )

    binned = values_sub.reshape(mask.pixels_in_mask, s**2).mean(axis=1)

    assert np.array(convolved) == pytest.approx(binned, abs=1.0e-14)


def test__state_from__precomputed_state_reused_for_matching_mask():
    mask = aa.Mask2D.circular(shape_native=(15, 15), pixel_scales=1.0, radius=5.0)

    kernel = aa.Array2D.no_mask(
        values=np.random.default_rng(3).random((5, 3)), pixel_scales=1.0
    )

    state = ConvolverState(kernel=kernel, mask=mask)

    convolver = aa.Convolver(kernel=kernel, state=state)

    assert convolver.state_from(mask=mask) is state
    assert convolver.state_from(mask=mask) is state

    # An identical but distinct mask object also matches the cached state.
    mask_copy = aa.Mask2D.circular(shape_native=(15, 15), pixel_scales=1.0, radius=5.0)

    assert convolver.state_from(mask=mask_copy) is state

    # A different mask must not reuse the cached state.
    mask_other = aa.Mask2D.circular(shape_native=(15, 15), pixel_scales=1.0, radius=4.0)

    state_other = convolver.state_from(mask=mask_other)

    assert state_other is not state
    assert state_other.is_for_mask(mask=mask_other)

    # A mask of the same shape but different pixel scales is also a different mask.
    mask_scales = aa.Mask2D.circular(
        shape_native=(15, 15), pixel_scales=2.0, radius=10.0
    )

    assert convolver.state_from(mask=mask_scales) is not state


def test__precomputed_state__convolution_bit_identical_to_no_state():
    mask = aa.Mask2D.circular(shape_native=(15, 15), pixel_scales=1.0, radius=5.0)
    blurring_mask = mask.derive_mask.blurring_from(kernel_shape_native=(5, 3))

    rng = np.random.default_rng(4)

    kernel = aa.Array2D.no_mask(values=rng.random((5, 3)), pixel_scales=1.0)

    image = aa.Array2D(values=rng.random(mask.pixels_in_mask), mask=mask)
    blurring_image = aa.Array2D(
        values=rng.random(blurring_mask.pixels_in_mask), mask=blurring_mask
    )

    mapping_matrix = rng.random((mask.pixels_in_mask, 4))
    blurring_mapping_matrix = rng.random((blurring_mask.pixels_in_mask, 4))

    convolver_no_state = aa.Convolver(kernel=kernel)
    convolver_state = aa.Convolver(
        kernel=kernel, state=ConvolverState(kernel=kernel, mask=mask)
    )

    assert np.array_equal(
        np.array(
            convolver_state.convolved_image_via_real_space_np_from(
                image=image, blurring_image=blurring_image
            )
        ),
        np.array(
            convolver_no_state.convolved_image_via_real_space_np_from(
                image=image, blurring_image=blurring_image
            )
        ),
    )

    assert np.array_equal(
        convolver_state.convolved_mapping_matrix_via_real_space_np_from(
            mapping_matrix=mapping_matrix,
            mask=mask,
            blurring_mapping_matrix=blurring_mapping_matrix,
        ),
        convolver_no_state.convolved_mapping_matrix_via_real_space_np_from(
            mapping_matrix=mapping_matrix,
            mask=mask,
            blurring_mapping_matrix=blurring_mapping_matrix,
        ),
    )


def test__convolved_mapping_matrix_via_real_space_np__matches_image_convolution_per_column():
    # The blurring mapping matrix is ordered on `mask.derive_mask.blurring_from(...)`,
    # whereas the convolution scatters it via the FFT-frame `state.blurring_mask`. The
    # two orderings must agree, so this compares each column against both the image
    # convolution and a brute force convolution performed on the original mask frame.
    from scipy.signal import convolve as scipy_convolve

    mask = aa.Mask2D.circular(shape_native=(15, 15), pixel_scales=1.0, radius=5.0)
    blurring_mask = mask.derive_mask.blurring_from(kernel_shape_native=(5, 3))

    rng = np.random.default_rng(5)

    kernel = aa.Array2D.no_mask(values=rng.random((5, 3)), pixel_scales=1.0)
    convolver = aa.Convolver(kernel=kernel)

    mapping_matrix = rng.random((mask.pixels_in_mask, 3))
    blurring_mapping_matrix = rng.random((blurring_mask.pixels_in_mask, 3))

    convolved = convolver.convolved_mapping_matrix_via_real_space_np_from(
        mapping_matrix=mapping_matrix,
        mask=mask,
        blurring_mapping_matrix=blurring_mapping_matrix,
    )

    native = np.zeros(mask.shape_native + (3,))
    native[mask.slim_to_native_tuple] = mapping_matrix
    native[blurring_mask.slim_to_native_tuple] = blurring_mapping_matrix

    brute_force = scipy_convolve(native, kernel.native.array[..., None], mode="same")[
        mask.slim_to_native_tuple
    ]

    assert convolved == pytest.approx(brute_force, abs=1.0e-12)

    for index in range(3):
        image = aa.Array2D(values=mapping_matrix[:, index], mask=mask)
        blurring_image = aa.Array2D(
            values=blurring_mapping_matrix[:, index], mask=blurring_mask
        )

        convolved_image = convolver.convolved_image_via_real_space_np_from(
            image=image, blurring_image=blurring_image
        )

        assert convolved[:, index] == pytest.approx(
            np.array(convolved_image), abs=1.0e-12
        )


# ----------------------------------------------------------------------------
# Mixed precision is a JAX-only allocation choice (PyAutoArray#552).
#
# The native mapping-matrix cube is the big allocation the fp32 path exists
# for, and it only buys anything on a GPU. Downcasting it under `xp=np` as
# well removed the fp64 reference the workspace smoke scripts compare a
# mixed-precision JAX fit against.
# ----------------------------------------------------------------------------

# jax is an `[optional]` extra and is absent on the NumPy-only matrix env, so
# the JAX parity tests skip rather than fail there.
requires_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="requires jax (installed via the [optional] extras; absent on the NumPy-only matrix env)",
)


def _mixed_precision_convolver_inputs():
    """
    The single-source-pixel example of
    `test__convolved_mapping_matrix_from__single_source_pixel__...`: a 4x4
    unmasked region inside a 6x6 mask, an asymmetric 3x3 kernel, and three
    source pixels each reached by one image pixel.
    """
    mask = aa.Mask2D(
        mask=np.array(
            [
                [True, True, True, True, True, True],
                [True, False, False, False, False, True],
                [True, False, False, False, False, True],
                [True, False, False, False, False, True],
                [True, False, False, False, False, True],
                [True, True, True, True, True, True],
            ]
        ),
        pixel_scales=1.0,
    )

    kernel = aa.Array2D.no_mask(
        values=[[0, 0.0, 0], [0.4, 0.2, 0.3], [0, 0.1, 0]],
        pixel_scales=mask.pixel_scales,
    )

    mapping_matrix = np.zeros((16, 3))
    mapping_matrix[7, 1] = 1.0
    mapping_matrix[9, 0] = 1.0
    mapping_matrix[10, 2] = 1.0

    return mask, kernel, mapping_matrix


def test__mapping_matrix_native_from__mixed_precision__numpy_stays_float64():
    mask, kernel, mapping_matrix = _mixed_precision_convolver_inputs()

    convolver = aa.Convolver(kernel=kernel)

    for use_mixed_precision in (True, False):
        native = convolver.mapping_matrix_native_from(
            mapping_matrix=mapping_matrix,
            mask=mask,
            use_mixed_precision=use_mixed_precision,
        )

        assert native.dtype == np.float64


@requires_jax
def test__mapping_matrix_native_from__mixed_precision__jax_is_float32():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    mask, kernel, mapping_matrix = _mixed_precision_convolver_inputs()

    convolver = aa.Convolver(kernel=kernel)

    native_mixed = convolver.mapping_matrix_native_from(
        mapping_matrix=jnp.asarray(mapping_matrix),
        mask=mask,
        use_mixed_precision=True,
        xp=jnp,
    )
    native_fp64 = convolver.mapping_matrix_native_from(
        mapping_matrix=jnp.asarray(mapping_matrix),
        mask=mask,
        use_mixed_precision=False,
        xp=jnp,
    )

    assert native_mixed.dtype == jnp.float32
    assert native_fp64.dtype == jnp.float64

    assert np.asarray(native_mixed) == pytest.approx(
        np.asarray(native_fp64), abs=1.0e-6
    )


@requires_jax
def test__convolved_mapping_matrix_from__mixed_precision__jax_fft_matches_numpy_fp64():
    # The fp32 cube feeds a complex64 forward FFT, but the kernel multiply is
    # deliberately complex128, so the convolved matrix comes back fp64 and
    # within fp32 round-off of the fp64 NumPy reference.
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    mask, kernel, mapping_matrix = _mixed_precision_convolver_inputs()

    reference = aa.Convolver(kernel=kernel).convolved_mapping_matrix_from(
        mapping_matrix, mask
    )

    assert reference.dtype == np.float64

    convolver_fft = aa.Convolver(kernel=kernel, use_fft=True)

    blurred = convolver_fft.convolved_mapping_matrix_from(
        jnp.asarray(mapping_matrix),
        mask,
        use_mixed_precision=True,
        xp=jnp,
    )

    assert blurred.dtype == jnp.float64
    assert np.asarray(blurred) == pytest.approx(reference, abs=1.0e-5)


# ---------------------------------------------------------------------------------------
# The ConvolverState FFT frame is sized from the mask, not the native array: a small mask
# on a large stamp convolves exactly as the same mask on a tight stamp.
# ---------------------------------------------------------------------------------------


def _frame_pattern():
    # An irregular unmasked region (False), so slim-ordering errors cannot cancel.
    pattern = ~aa.Mask2D.circular(
        shape_native=(9, 9), pixel_scales=1.0, radius=3.6
    ).array
    pattern[4, 0] = False
    pattern[0, 3] = True
    return ~pattern


def _mask_on_stamp(pattern, shape, offset=None):
    stamp = np.full(shape, True)
    if offset is None:
        offset = (
            (shape[0] - pattern.shape[0]) // 2,
            (shape[1] - pattern.shape[1]) // 2,
        )
    stamp[
        offset[0] : offset[0] + pattern.shape[0],
        offset[1] : offset[1] + pattern.shape[1],
    ] = pattern
    return aa.Mask2D(mask=stamp, pixel_scales=1.0)


def _old_frame_state(monkeypatch, kernel, mask):
    """
    The state the native-array-sized frame gives (the behaviour before the frame was
    sized from the mask): a trimmed shape larger than any padded one makes the cap pick
    the padded shape.
    """
    from autoarray.mask import mask_2d_util

    with monkeypatch.context() as m:
        m.setattr(
            mask_2d_util,
            "trimmed_shape_for_kernel",
            lambda mask_2d, kernel_shape_native, buffer=1: (10**6, 10**6),
        )
        return ConvolverState(kernel=kernel, mask=mask)


_FRAME_KERNELS = [(5, 5), (7, 5), (3, 7)]
_FRAME_STAMPS = [(41, 41), (40, 40), (41, 38), (60, 23)]


@pytest.mark.parametrize("kernel_shape", _FRAME_KERNELS)
@pytest.mark.parametrize("stamp_shape", _FRAME_STAMPS)
def test__convolver_state__fft_frame_sized_from_mask__shrinks_never_grows(
    monkeypatch, kernel_shape, stamp_shape
):
    pattern = _frame_pattern()
    kernel = aa.Array2D.no_mask(
        values=np.random.default_rng(0).random(kernel_shape), pixel_scales=1.0
    )

    mask = _mask_on_stamp(pattern, stamp_shape)

    state = ConvolverState(kernel=kernel, mask=mask)
    old_state = _old_frame_state(monkeypatch, kernel, mask)

    assert all(n <= o for n, o in zip(state.fft_shape, old_state.fft_shape))
    # The 9x9 region plus a 7-pixel kernel needs well under a 38-pixel frame.
    assert all(n < s for n, s in zip(state.fft_shape, stamp_shape))

    # Every unmasked and blurring pixel is kept, in the same slim order.
    assert state.mask.pixels_in_mask == mask.pixels_in_mask
    assert state.blurring_mask.pixels_in_mask == old_state.blurring_mask.pixels_in_mask
    assert state.source_mask is mask
    assert state.is_for_mask(mask)

    def offsets(m):
        rows, cols = np.where(~np.array(m))
        return rows - rows[0], cols - cols[0]

    for new, old in [
        (state.mask, old_state.mask),
        (state.blurring_mask, old_state.blurring_mask),
    ]:
        assert np.array_equal(offsets(new)[0], offsets(old)[0])
        assert np.array_equal(offsets(new)[1], offsets(old)[1])


def test__convolver_state__mask_near_edge__frame_still_pads_as_before(monkeypatch):
    mask = aa.Mask2D.circular(shape_native=(11, 11), pixel_scales=1.0, radius=5.0)
    kernel = aa.Array2D.no_mask(
        values=np.random.default_rng(0).random((7, 7)), pixel_scales=1.0
    )

    state = ConvolverState(kernel=kernel, mask=mask)
    old_state = _old_frame_state(monkeypatch, kernel, mask)

    assert state.fft_shape == old_state.fft_shape


def test__convolver_state__crop_that_would_lose_pixels__falls_back_to_padded_frame(
    monkeypatch,
):
    from autoarray.mask import mask_2d_util

    # The region sits in a corner of the stamp, so a centred crop to a tiny frame would
    # cut it; the state must fall back to the padded frame rather than lose pixels.
    mask = _mask_on_stamp(_frame_pattern(), (41, 41), offset=(1, 2))
    kernel = aa.Array2D.no_mask(
        values=np.random.default_rng(0).random((5, 5)), pixel_scales=1.0
    )

    old_state = _old_frame_state(monkeypatch, kernel, mask)

    monkeypatch.setattr(
        mask_2d_util,
        "trimmed_shape_for_kernel",
        lambda mask_2d, kernel_shape_native, buffer=1: (1, 1),
    )
    state = ConvolverState(kernel=kernel, mask=mask)

    assert state.fft_shape == old_state.fft_shape
    assert state.mask.pixels_in_mask == mask.pixels_in_mask


def _frame_scene(stamp_shape, kernel_shape, n_columns=3):
    pattern = _frame_pattern()
    kernel = aa.Array2D.no_mask(
        values=np.random.default_rng(1).random(kernel_shape), pixel_scales=1.0
    )
    mask = _mask_on_stamp(pattern, stamp_shape)
    blurring_mask = mask.derive_mask.blurring_from(kernel_shape_native=kernel_shape)

    rng = np.random.default_rng(2)
    image = rng.random(mask.pixels_in_mask)
    blurring_image = rng.random(blurring_mask.pixels_in_mask)
    mapping_matrix = rng.random((mask.pixels_in_mask, n_columns))
    blurring_mapping_matrix = rng.random((blurring_mask.pixels_in_mask, n_columns))

    return (
        kernel,
        mask,
        blurring_mask,
        image,
        blurring_image,
        mapping_matrix,
        blurring_mapping_matrix,
    )


def _convolve_scene(scene, mode):
    (
        kernel,
        mask,
        blurring_mask,
        image,
        blurring_image,
        mapping_matrix,
        blurring_mapping_matrix,
    ) = scene

    xp = np if mode == "numpy" else pytest.importorskip("jax.numpy")
    convolver = aa.Convolver(kernel=kernel, use_fft=mode == "jax_fft")

    convolved_image = convolver.convolved_image_from(
        image=aa.Array2D(values=image, mask=mask),
        blurring_image=aa.Array2D(values=blurring_image, mask=blurring_mask),
        xp=xp,
    )
    convolved_mapping_matrix = convolver.convolved_mapping_matrix_from(
        mapping_matrix=mapping_matrix,
        mask=mask,
        blurring_mapping_matrix=blurring_mapping_matrix,
        blurring_mask=blurring_mask,
        xp=xp,
    )

    assert convolved_image.mask is mask

    return np.array(convolved_image.array), np.array(convolved_mapping_matrix)


@pytest.mark.parametrize("mode", ["numpy", "jax_fft", "jax_real_space"])
@pytest.mark.parametrize("kernel_shape", [(5, 5), (7, 5)])
@pytest.mark.parametrize(
    "large_stamp, tight_stamp",
    [((41, 41), (15, 15)), ((40, 40), (16, 16)), ((41, 38), (16, 15))],
)
def test__convolved_image_and_mapping_matrix__large_stamp_equals_tight_stamp(
    monkeypatch, mode, kernel_shape, large_stamp, tight_stamp
):
    large = _frame_scene(large_stamp, kernel_shape)
    tight = _frame_scene(tight_stamp, kernel_shape)

    # The two stamps share one unmasked region and blurring region, in one slim order.
    assert large[1].pixels_in_mask == tight[1].pixels_in_mask
    assert large[2].pixels_in_mask == tight[2].pixels_in_mask

    image_large, mapping_large = _convolve_scene(large, mode)
    image_tight, mapping_tight = _convolve_scene(tight, mode)

    assert image_large == pytest.approx(image_tight, abs=1.0e-10)
    assert mapping_large == pytest.approx(mapping_tight, abs=1.0e-10)

    # And both equal the native-array-sized frame used before.
    from autoarray.mask import mask_2d_util

    monkeypatch.setattr(
        mask_2d_util,
        "trimmed_shape_for_kernel",
        lambda mask_2d, kernel_shape_native, buffer=1: (10**6, 10**6),
    )
    image_old, mapping_old = _convolve_scene(large, mode)

    assert image_large == pytest.approx(image_old, abs=1.0e-10)
    assert mapping_large == pytest.approx(mapping_old, abs=1.0e-10)


@pytest.mark.parametrize("use_jax", [False, True])
@pytest.mark.parametrize(
    "large_stamp, tight_stamp", [((41, 41), (13, 13)), ((40, 38), (14, 13))]
)
def test__convolve_over_sample_size__large_stamp_equals_tight_stamp(
    monkeypatch, use_jax, large_stamp, tight_stamp
):
    s = 2
    xp = pytest.importorskip("jax.numpy") if use_jax else np
    fine_kernel = aa.Array2D.no_mask(
        values=np.random.default_rng(4).random((9, 7)), pixel_scales=1.0 / s
    )

    def convolve(stamp_shape):
        mask = _mask_on_stamp(_frame_pattern(), stamp_shape)
        convolver = aa.Convolver(kernel=fine_kernel, convolve_over_sample_size=s)
        blurring_mask = mask.derive_mask.blurring_from(
            kernel_shape_native=convolver.kernel_shape_image_resolution,
            allow_padding=True,
        )

        rng = np.random.default_rng(5)
        image = rng.random(mask.pixels_in_mask * s**2)
        blurring_image = rng.random(blurring_mask.pixels_in_mask * s**2)
        mapping_matrix = rng.random((mask.pixels_in_mask * s**2, 2))
        blurring_mapping_matrix = rng.random((blurring_mask.pixels_in_mask * s**2, 2))

        convolved_image = convolver.convolved_image_from(
            image=image, blurring_image=blurring_image, mask=mask, xp=xp
        )
        convolved_mapping_matrix = convolver.convolved_mapping_matrix_from(
            mapping_matrix=mapping_matrix,
            mask=mask,
            blurring_mapping_matrix=blurring_mapping_matrix,
            xp=xp,
        )
        state = convolver.state_from(mask=mask)

        return (
            np.array(convolved_image.array),
            np.array(convolved_mapping_matrix),
            state.fft_shape,
            blurring_mask.pixels_in_mask,
        )

    image_large, mapping_large, fft_large, n_blur_large = convolve(large_stamp)
    image_tight, mapping_tight, _, n_blur_tight = convolve(tight_stamp)

    assert n_blur_large == n_blur_tight
    assert all(n < 2 * l for n, l in zip(fft_large, large_stamp))

    assert image_large == pytest.approx(image_tight, abs=1.0e-10)
    assert mapping_large == pytest.approx(mapping_tight, abs=1.0e-10)

    from autoarray.mask import mask_2d_util

    monkeypatch.setattr(
        mask_2d_util,
        "trimmed_shape_for_kernel",
        lambda mask_2d, kernel_shape_native, buffer=1: (10**6, 10**6),
    )
    image_old, mapping_old, fft_old, _ = convolve(large_stamp)

    assert all(n <= o for n, o in zip(fft_large, fft_old))
    assert image_large == pytest.approx(image_old, abs=1.0e-10)
    assert mapping_large == pytest.approx(mapping_old, abs=1.0e-10)


# ---------------------------------------------------------------------------------------
# The FFT frame holds the unmasked region plus one kernel half-width on each side, and the
# JAX image convolution fills and reads it with one gather each. The FFT wraps flux around
# the edge of so small a frame, so these compare with a convolution that cannot wrap.
# ---------------------------------------------------------------------------------------


def _tight_frame_scene(kernel_shape, stamp_shape):
    rng = np.random.default_rng(7)
    kernel = aa.Array2D.no_mask(values=rng.random(kernel_shape), pixel_scales=1.0)
    mask = _mask_on_stamp(_frame_pattern(), stamp_shape)
    blurring_mask = mask.derive_mask.blurring_from(kernel_shape_native=kernel_shape)
    image = aa.Array2D(values=rng.random(mask.pixels_in_mask), mask=mask)
    blurring_image = aa.Array2D(
        values=rng.random(blurring_mask.pixels_in_mask), mask=blurring_mask
    )
    return kernel, mask, image, blurring_image


def _linear_convolution(kernel, mask, images):
    from scipy.signal import convolve2d

    native = sum(np.array(image.native.array) for image in images)
    full = convolve2d(native, np.array(kernel.native.array), mode="full")
    off_y, off_x = ((k - 1) // 2 for k in kernel.shape_native)
    rows, cols = np.where(~np.array(mask))
    return full[rows + off_y, cols + off_x]


@pytest.mark.parametrize("kernel_shape", [(5, 5), (3, 7), (4, 6)])
@pytest.mark.parametrize("stamp_shape", [(41, 41), (40, 38)])
@pytest.mark.parametrize("use_blurring_image", [True, False])
def test__convolved_image_from__jax_fft__tight_frame_matches_linear_convolution(
    kernel_shape, stamp_shape, use_blurring_image
):
    import scipy.fft

    from autoarray.mask.mask_2d_util import trimmed_shape_for_kernel

    jnp = pytest.importorskip("jax.numpy")

    kernel, mask, image, blurring_image = _tight_frame_scene(kernel_shape, stamp_shape)
    convolver = aa.Convolver(kernel=kernel, use_fft=True)

    assert convolver.state_from(mask=mask).fft_shape == tuple(
        scipy.fft.next_fast_len(int(n), real=True)
        for n in trimmed_shape_for_kernel(np.array(mask), kernel_shape, buffer=1)
    )

    warns = (
        nullcontext()
        if use_blurring_image
        else pytest.warns(UserWarning, match="No blurring_image provided")
    )
    with warns:
        convolved = convolver.convolved_image_from(
            image=image,
            blurring_image=blurring_image if use_blurring_image else None,
            xp=jnp,
        )

    images = [image, blurring_image] if use_blurring_image else [image]

    assert np.array(convolved.array) == pytest.approx(
        _linear_convolution(kernel, mask, images), rel=1.0e-10
    )


def test__convolved_image_from__jax_fft__gradient_is_the_transposed_convolution():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    kernel, mask, image, blurring_image = _tight_frame_scene((3, 5), (41, 41))
    convolver = aa.Convolver(kernel=kernel, use_fft=True)
    weights = np.random.default_rng(8).random(mask.pixels_in_mask)

    def weighted_sum(values, blurring_values):
        convolved = convolver.convolved_image_from(
            image=aa.Array2D(values=values, mask=mask),
            blurring_image=aa.Array2D(values=blurring_values, mask=blurring_image.mask),
            xp=jnp,
        )
        return jnp.sum(weights * convolved.array)

    gradients = jax.grad(weighted_sum, argnums=(0, 1))(
        jnp.array(image.array), jnp.array(blurring_image.array)
    )

    # The sum is linear in the images, so its gradient is the weights convolved with the
    # reversed kernel, read at the pixels of each image.
    reversed_kernel = aa.Array2D.no_mask(
        values=np.array(kernel.native.array)[::-1, ::-1], pixel_scales=1.0
    )
    weight_image = aa.Array2D(values=weights, mask=mask)

    for gradient, region in zip(gradients, (mask, blurring_image.mask)):
        assert np.array(gradient) == pytest.approx(
            _linear_convolution(reversed_kernel, region, [weight_image]), rel=1.0e-10
        )


def test__convolved_image_from__jax_fft__blurring_image_of_wrong_length_raises():
    jnp = pytest.importorskip("jax.numpy")

    kernel, mask, image, _ = _tight_frame_scene((5, 5), (41, 41))
    wrong = mask.derive_mask.blurring_from(kernel_shape_native=(3, 3))

    with pytest.raises(aa.exc.KernelException):
        aa.Convolver(kernel=kernel, use_fft=True).convolved_image_from(
            image=image,
            blurring_image=aa.Array2D(values=np.ones(wrong.pixels_in_mask), mask=wrong),
            xp=jnp,
        )
