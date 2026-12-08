"""Check AO image mathematics and plotting against known numerical results."""

import numpy as np
import pytest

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
