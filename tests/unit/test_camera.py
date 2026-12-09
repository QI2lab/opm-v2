"""Exercise shared camera commands at the MMCore adapter boundary."""

from unittest.mock import MagicMock, call

import pytest
from pymmcore_plus import CMMCorePlus

from opm_v2.hardware.camera import (
    apply_camera_settings,
    camera_roi_from_center,
    prepare_internal_snap,
    snap_with_recovery,
)


def test_camera_roi_preserves_odd_crop_center():
    assert camera_roi_from_center((101, 103), (63, 31)) == [70, 88, 63, 31]


@pytest.mark.parametrize("update_roi", [False, True])
@pytest.mark.parametrize("update_exposure", [False, True])
def test_camera_settings_wait_between_adapter_commands(update_roi, update_exposure):
    mmc = MagicMock(spec=CMMCorePlus)
    roi = (10, 20, 128, 64)
    apply_camera_settings(
        mmc,
        "Camera",
        roi=roi if update_roi else None,
        exposure_ms=10.25 if update_exposure else None,
    )
    expected = []
    if update_roi:
        expected += [
            call.clearROI(),
            call.waitForDevice("Camera"),
            call.setROI(*roi),
            call.waitForDevice("Camera"),
        ]
    if update_exposure:
        expected += [
            call.setProperty("Camera", "Exposure", 10.25),
            call.waitForDevice("Camera"),
        ]
    assert mmc.mock_calls == expected


@pytest.mark.parametrize("exposure", [0, -1, float("nan"), float("inf")])
def test_invalid_camera_settings_do_not_change_roi(exposure):
    mmc = MagicMock(spec=CMMCorePlus)
    with pytest.raises(ValueError, match="Camera exposure must be greater than 0"):
        apply_camera_settings(
            mmc, "Camera", roi=(10, 20, 128, 64), exposure_ms=exposure
        )
    assert not mmc.mock_calls


def test_internal_snap_restores_only_supported_trigger_properties():
    mmc = MagicMock(spec=CMMCorePlus)
    mmc.getCameraDevice.return_value = "Camera"
    mmc.isSequenceRunning.return_value = True
    allowed = {"Trigger": ("NORMAL", "START"), "TriggerPolarity": ("NEGATIVE",)}
    mmc.hasProperty.side_effect = lambda _camera, prop: prop in allowed
    mmc.getAllowedPropertyValues.side_effect = lambda _camera, prop: allowed[prop]

    prepare_internal_snap(mmc)

    mmc.setProperty.assert_called_once_with("Camera", "Trigger", "NORMAL")
    mmc.waitForDevice.assert_called_once_with("Camera")
    calls = mmc.mock_calls
    assert calls.index(call.stopSequenceAcquisition()) < calls.index(
        call.setProperty("Camera", "Trigger", "NORMAL")
    )
    assert calls.index(call.waitForDevice("Camera")) < calls.index(
        call.clearCircularBuffer()
    )


def test_internal_snap_requires_active_camera():
    mmc = MagicMock(spec=CMMCorePlus)
    mmc.getCameraDevice.return_value = ""
    with pytest.raises(RuntimeError, match="No active camera"):
        prepare_internal_snap(mmc)
    mmc.stopSequenceAcquisition.assert_not_called()
    mmc.setProperty.assert_not_called()


@pytest.mark.parametrize("failure", [RuntimeError("camera"), TimeoutError("camera")])
def test_snap_without_recovery_propagates_original_error(failure):
    mmc = MagicMock(spec=CMMCorePlus)
    mmc.snap.side_effect = failure
    with pytest.raises(type(failure)) as error:
        snap_with_recovery(mmc, None, label="AO")
    assert error.value is failure
    mmc.snap.assert_called_once_with()
