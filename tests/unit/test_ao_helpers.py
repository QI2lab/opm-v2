"""Check AO image mathematics and plotting against known numerical results."""

import numpy as np
import pytest
from scipy.fft import idctn
from scipy.ndimage import gaussian_filter

from opm_v2.utils import sensorless_ao as ao


def test_spot_center_and_brightness_cropping():
    image = np.zeros((40, 60))
    image[8:12, 18:22] = 100
    assert ao.get_image_center(image, 50) == (19, 9)
    assert ao.get_image_center(image, 200) == (30, 20)
    metric, crop = ao.metric_brightness(
        image, crop_size=8, threshold=50, return_image=True
    )
    assert metric == 100 and crop.shape == (16, 16)
    assert ao.metric_brightness(np.stack((image, image * 2))) == 200
    assert ao.metric_brightness(image, percentile=99.5) == 100


@pytest.mark.parametrize("stack", [False, True])
@pytest.mark.parametrize(
    ("center", "rows", "columns"),
    [
        ((0, 1), slice(0, 3), slice(0, 2)),
        ((4, 3), slice(1, 5), slice(2, 6)),
        ((9, 5), slice(3, 6), slice(7, 10)),
    ],
)
def test_crop_clips_y_and_x_without_changing_leading_axes(stack, center, rows, columns):
    image = np.arange(60).reshape(6, 10)
    if stack:
        image = np.stack((image, image + 100))
    np.testing.assert_array_equal(
        ao.get_cropped_image(image, crop_size=2, center=center),
        image[..., rows, columns],
    )


def test_crop_uses_threshold_center_when_not_supplied():
    image = np.zeros((6, 10))
    image[2, 8] = 2000
    np.testing.assert_array_equal(
        ao.get_cropped_image(image, crop_size=2, center=None),
        image[0:4, 6:10],
    )


def test_quadratic_fit_recovers_known_coefficients():
    x = np.linspace(-2, 2, 9)
    expected = -2 * x**2 + 3 * x + 7
    np.testing.assert_allclose(ao.quadratic_fit(x, expected), [-2, 3, 7])


@pytest.mark.parametrize("shape", [(48, 192), (192, 48), (64, 64)])
@pytest.mark.parametrize("axis", [0, 1])
def test_dct_entropy_uses_physical_frequency_not_coefficient_index(shape, axis):
    """Equal spatial frequencies have equal support independent of ROI aspect ratio."""
    spectrum = np.zeros(shape)
    spectrum[0, 0] = 4000
    # A sinusoid at 1/16 cycles per pixel is inside the estimated OTF support;
    # one at 1/6 cycles per pixel is outside, on either camera axis.
    inside = [0, 0]
    outside = [0, 0]
    inside[axis] = shape[axis] // 8
    outside[axis] = shape[axis] // 3
    spectrum[tuple(inside)] = 1000
    spectrum[tuple(outside)] = 2000
    image = idctn(spectrum, norm="ortho")
    probabilities = np.array([0.8, 0.2])
    expected = np.log10(-np.sum(probabilities * np.log2(probabilities)))
    assert ao.metric_shannon_dct(image) == pytest.approx(expected, abs=5e-5)


@pytest.mark.parametrize("offset", [0, 100, 32768])
def test_uniform_dct_image_is_not_a_valid_focus_measurement(offset):
    """A dark or uniform image must not beat a valid low-entropy image."""
    image = np.full((48, 192), offset, dtype=np.uint16)
    assert np.isnan(ao.get_metric(image, "DCT"))
    assert np.isnan(ao.shannon(np.zeros((48, 192))))
    spectrum = np.zeros((48, 192))
    spectrum[0, 0] = 1000
    assert np.isnan(ao.shannon(spectrum))
    spectrum[0, 1] = 1
    assert ao.shannon(spectrum) < 0


def test_dct_focus_metric_increases_as_fixed_photon_spots_sharpen():
    specimen = np.zeros((48, 192))
    specimen[10, 12] = 15000
    specimen[26, 90] = 10000
    specimen[35, 150] = 12000
    images = [100 + gaussian_filter(specimen, sigma) for sigma in (4, 2, 1)]
    np.testing.assert_allclose([image.sum() for image in images], images[0].sum())
    metrics = [ao.metric_shannon_dct(image) for image in images]
    assert np.all(np.diff(metrics) > 0)
