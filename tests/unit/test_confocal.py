"""Slit geometry and retriggerable galvo and laser waveform tests."""

import pytest

from opm_v2.hardware.confocal import DEFAULT_CONFOCAL, plan_confocal


def plan(**settings):
    return plan_confocal(
        {
            "OPM": {"camera_mirror_orientation": "positive"},
            "acq_config": {
                "camera_roi": {"center_x": 1050, "center_y": 1151, "crop_x": 1900},
                "confocal_live": {**DEFAULT_CONFOCAL, **settings},
            },
        },
        100,
        0.115,
    )


def test_confocal_sweep_means_complete_sensor_roi():
    timing = plan()
    assert timing.roi == (100, 700, 1900, 900)
    assert timing.scan_rows == 868
    assert timing.sweep_ms == pytest.approx(300)
    assert timing.line_us == pytest.approx(300_000 / 900)
    assert timing.exposure_ms == pytest.approx((32 * timing.line_us + 3.029411) / 1000)
    assert timing.gate_ms == pytest.approx(868 * timing.line_us / 1000)
    assert timing.delay_ms == 0


def test_fixed_roi_keeps_the_same_projection_while_selecting_depth():
    fixed = {"roi_rows": 2148, "sweep_ms": 300 * 2148 / 868}
    wide = plan(width_rows=1280, **fixed)
    assert wide.roi == (100, 76, 1900, 2148)
    assert wide.projection_ms == 300
    assert wide.delay_ms == 0
    for offset in (-128, 0, 128):
        narrow = plan(width_rows=128, offset_rows=offset, **fixed)
        assert narrow.roi == wide.roi
        assert narrow.line_us == wide.line_us
        assert narrow.gate_ms == wide.gate_ms
        assert narrow.delay_ms == pytest.approx((576 + offset) * wide.line_us / 1000)


@pytest.mark.parametrize(
    "settings",
    [
        {"width_rows": 2},
        {"width_rows": 4.5},
        {"width_rows": 2000},
        {"sweep_ms": 1},
        {"sweep_ms": 900},
        {"sweep_ms": float("nan")},
        {"offset_rows": float("inf")},
        {"direction": "alternating"},
        {"offset_rows": 2000},
        {"roi_rows": 899},
        {"roi_rows": 901},
        {"roi_rows": 900, "offset_rows": -0.5},
    ],
)
def test_confocal_invalid_geometry(settings):
    with pytest.raises(ValueError):
        plan(**settings)
