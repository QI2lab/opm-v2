"""Verify fail-safe O2/O3 autofocus camera and MCL-stage handling."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from pymmcore_plus.core import StageDevice

from opm_v2.engine.opm_custom_events import create_o2o3_autofocus_event
from opm_v2.utils.ao_cancel import AOCancelled
from opm_v2.utils.autofocus_remote_unit import (
    calculate_focus_metric,
    find_best_O3_focus_metric,
    manage_O3_focus,
)


def test_focus_metric_rejects_hot_pixels_without_changing_camera_data():
    image = np.full((15, 15), 60, dtype=np.uint16)
    image[7, 6:9] = 700
    image[6:9, 7] = 700
    image[2, 2] = 50000  # isolated hot pixel
    image[11:14, 11:14] = 65535  # saturated spot
    original = image.copy()
    image.setflags(write=False)
    assert calculate_focus_metric(image) == 700
    np.testing.assert_array_equal(image, original)


def _autofocus_core() -> MagicMock:
    mmc = MagicMock()
    mmc.getFocusDevice.return_value = "ZStage:M:37"
    mmc.isSequenceRunning.return_value = False
    stage = MagicMock()
    stage.position_um = 50.0
    stage.getPosition.side_effect = lambda: stage.position_um
    stage.setPosition.side_effect = lambda value: setattr(stage, "position_um", value)
    mmc.snap.side_effect = lambda: np.full(
        (8, 8), 2000 * np.exp(-(((stage.position_um - 50.3) / 0.4) ** 2))
    )
    mmc.getDeviceObject.return_value = stage
    return mmc


def test_autofocus_event_uses_standard_camera_fields() -> None:
    """Express camera setup through useq fields consumed by MDAEngine."""
    event = create_o2o3_autofocus_event(
        exposure_ms=10,
        camera_center=(100, 200),
        camera_crop=(40, 60),
        camera_id="OrcaFusionBT",
    )

    assert event.exposure == 10.0
    assert event.roi is not None
    assert event.roi.model_dump() == {
        "offset_x": 80,
        "offset_y": 170,
        "width": 40,
        "height": 60,
    }
    assert event.properties == [
        ("OrcaFusionBT", "Trigger", "NORMAL"),
        ("OrcaFusionBT", "TriggerPolarity", "POSITIVE"),
        ("OrcaFusionBT", "TRIGGER SOURCE", "INTERNAL"),
    ]


def test_autofocus_failure_never_reassigns_core_focus_and_cleans_up() -> None:
    """Keep experiment Z selected and return the explicitly addressed MCL stage."""
    mmc = _autofocus_core()
    mmc.snap.side_effect = [RuntimeError("first"), RuntimeError("second")]
    shutter = MagicMock()

    with pytest.raises(RuntimeError, match="after one recovery attempt"):
        find_best_O3_focus_metric(
            mmc,
            shutter,
            "MCL NanoDrive Z Stage",
            verbose=False,
        )

    mmc.setFocusDevice.assert_not_called()
    mmc.getDeviceObject.assert_called_once_with(
        "MCL NanoDrive Z Stage",
        StageDevice,
    )
    shutter.openShutter.assert_called_once_with()
    shutter.closeShutter.assert_called_once_with()
    assert mmc.snap.call_count == 2
    stage = mmc.getDeviceObject.return_value
    assert stage.setPosition.call_args_list[-1].args == (50.0,)
    assert stage.wait.call_count == len(stage.setPosition.call_args_list) + 1
    mmc.setPosition.assert_not_called()


@pytest.mark.parametrize("cancel", [False, True])
def test_alignment_autofocus_never_accesses_shutter(monkeypatch, cancel):
    """Focus using existing illumination, including cancellation cleanup."""
    from opm_v2.utils import autofocus_remote_unit as af

    mmc = _autofocus_core()
    stage = mmc.getDeviceObject.return_value
    shutter = MagicMock(side_effect=AssertionError("Must not access shutter"))
    monkeypatch.setattr(af.PicardShutter, "instance", shutter)
    kwargs = {
        "mmc": mmc,
        "control_shutter": False,
        "stop_requested": lambda: cancel and mmc.snap.call_count >= 2,
    }
    if cancel:
        with pytest.raises(AOCancelled):
            manage_O3_focus("O3", **kwargs)
        assert stage.position_um == 50.0
    else:
        assert manage_O3_focus("O3", **kwargs) == pytest.approx(50.3, abs=0.06)
    shutter.assert_not_called()
    mmc.setExposure.assert_not_called()
    mmc.setFocusDevice.assert_not_called()


def test_autofocus_recovers_one_failed_snap_without_changing_triggers():
    mmc = _autofocus_core()
    mmc.isSequenceRunning.return_value = True
    snap = mmc.snap.side_effect

    def transient_failure():
        if mmc.snap.call_count == 1:
            raise TimeoutError("camera snap timed out")
        return snap()

    mmc.snap.side_effect = transient_failure
    shutter = MagicMock()
    assert find_best_O3_focus_metric(mmc, shutter, "O3") == pytest.approx(
        50.3, abs=0.06
    )
    mmc.stopSequenceAcquisition.assert_called_once_with()
    mmc.clearCircularBuffer.assert_called_once_with()
    mmc.setProperty.assert_not_called()
    assert mmc.snap.call_count == 31  # 20 rough, 10 fine, one retry
    shutter.openShutter.assert_called_once_with()
    shutter.closeShutter.assert_called_once_with()
