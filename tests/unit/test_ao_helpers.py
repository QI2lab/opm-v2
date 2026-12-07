"""Check AO image mathematics and plotting against known numerical results."""

import matplotlib.pyplot as plt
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


def test_radial_metric_scales_linearly_and_rejects_large_radius():
    y, x = np.indices((80, 100))
    image = 5 + 200 * np.exp(-((x - 43) ** 2 + (y - 31) ** 2) / 8)
    result = ao.metric_r_power_integral(image, integration_radius=10)
    assert result > 0
    assert ao.metric_r_power_integral(
        image * 3, integration_radius=10
    ) == pytest.approx(result * 3)
    with pytest.raises(ValueError, match="Radius too large"):
        ao.metric_r_power_integral(image, integration_radius=60)


def test_quadratic_evaluation_fit_and_euclidean_norm():
    assert ao.normL2(np.array([[3.0, 4.0]])) == 5
    x = np.linspace(-2, 2, 9)
    expected = -2 * x**2 + 3 * x + 7
    np.testing.assert_allclose(ao.quadratic(x, -2, 3, 7), expected)
    np.testing.assert_allclose(ao.quadratic_fit(x, expected), [-2, 3, 7])
    assert ao.quadratic(0, -2, 3, 7) == 7


def test_roi_normalization_uses_background_and_clips(capsys):
    image = np.array([[0.0, 2.0], [4.0, 6.0]])
    normalized = ao.normalize_roi(image, bg_percentile=50, debug_mode=True)
    np.testing.assert_allclose(normalized, [[0, 0], [1 / 3, 1]])
    assert "background, peak" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="2D"):
        ao.normalize_roi(image[None])


def test_constant_roi_cannot_be_normalized():
    with pytest.raises(ValueError, match="contrast"):
        ao.normalize_roi(np.ones((4, 4)))


def test_phase_plot_writes_output_and_releases_figure(tmp_path):
    before = plt.get_fignums()
    try:
        ao.plot_phase(
            {"phase": np.array([[-0.1, 0], [0.1, 0.2]]), "min": -0.1, "max": 0.2},
            save_dir_path=tmp_path,
        )
        assert (tmp_path / "phase.png").stat().st_size > 0
        assert plt.get_fignums() == before
    finally:
        for figure in set(plt.get_fignums()) - set(before):
            plt.close(figure)


@pytest.mark.parametrize("amplitude", [1000, 66000])
def test_localization_summary_calls_upstream_plotter_and_saves(tmp_path, amplitude):
    y, x = np.indices((64, 64))
    image = 100 + amplitude * np.exp(-((x - 32) ** 2 + (y - 32) ** 2) / 8)
    params = np.array([[amplitude, 32 * 0.115, 32 * 0.115, 0, 0.23, 0.23, 100]])
    before = plt.get_fignums()
    ao.plot_2d_localization_fit_summary(
        {"to_keep": np.array([True]), "fit_params": params},
        image,
        (y * 0.115, x * 0.115),
        save_dir_path=tmp_path,
    )
    assert (tmp_path / "ao_localization_results.png").stat().st_size > 0
    assert plt.get_fignums() == before
