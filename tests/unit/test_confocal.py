"""Slit geometry and retriggerable galvo and laser waveform tests."""

import pytest

from opm_v2.hardware.confocal import plan_confocal


def plan(*, projection_ms=300, **settings):
    acq = {
        "camera_roi": {"center_x": 1050, "center_y": 1151, "crop_x": 1900},
        "confocal_live": settings,
    }
    return plan_confocal({"acq_config": acq}, 100, 0.115, projection_ms)


def test_confocal_projection_timing():
    timing = plan()
    assert timing.roi == (100, 680, 1900, 940)
    assert timing.scan_rows == 868
    assert timing.line_us == pytest.approx(300_000 / 868)
    assert timing.exposure_ms == pytest.approx((32 * timing.line_us + 3.029411) / 1000)
    assert timing.gate_ms == pytest.approx(311.8)
    assert timing.delay_ms == pytest.approx(3 * timing.line_us / 1000)


def test_same_projection_while_selecting_depth():
    wide = plan(width_rows=1280)
    assert wide.roi == (100, 76, 1900, 2148)
    assert wide.gate_ms == 300
    assert wide.delay_ms == 0
    for offset in (-128, 0, 128):
        narrow = plan(width_rows=128, offset_rows=offset)
        assert narrow.line_us == wide.line_us
        assert narrow.projection_ms == wide.projection_ms
        assert narrow.delay_ms == pytest.approx(
            (3 + abs(offset) + offset) * wide.line_us / 1000
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"width_rows": 2},
        {"width_rows": 4.5},
        {"width_rows": 2000},
        {"projection_ms": 1},
        {"projection_ms": 900},
        {"projection_ms": float("nan")},
        {"offset_rows": float("inf")},
        {"offset_rows": 2000},
    ],
)
def test_confocal_invalid_geometry(settings):
    with pytest.raises(ValueError):
        plan(**settings)
