"""Exercise the native GUI controls against the microscope's SDK boundaries."""

import json
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
import zarr
from pymmcore_gui import WidgetAction
from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtWidgets import QWidget
from pymmcore_gui.actions import ActionInfo, CoreAction, QCoreAction
from pymmcore_plus import FocusDirection
from pymmcore_widgets.control._rois.roi_model import RectangleROI
from tests._fixtures import (
    ao_settings,
    channel_widgets,
    load_demo_live_controls,
    run_saved_acquisition,
    wait_for_acquisition,
)
from tests._hardware_mocks import UsbError
from useq import MDASequence

from opm_v2._app import _install_camera_action_hooks
from opm_v2.hardware.confocal import CONFOCAL, KIND, SOURCE
from opm_v2.utils import script_io


@pytest.fixture
def live_microscope(demo_core, mock_app, mock_microscope, opm_config_factory):
    load_demo_live_controls(demo_core)
    demo_core.setExposure(60)
    controller, _ = mock_app(opm_config_factory(mode="projection"))
    devices = mock_microscope(controller)
    for index, power in ((1, 25), (2, 32), (3, 35)):
        demo_core.setProperty(*devices.laser_keys[index], power)
    return controller, devices


def _group_control(controller, name):
    table = controller.win.get_widget(WidgetAction.CONFIG_GROUPS).table_wdg
    (item,) = table.findItems(name, Qt.MatchFlag.MatchExactly)
    return table.cellWidget(item.row(), 1)


def _next_frame(devices, qtbot, change):
    count = len(devices.live_frames)
    change()
    qtbot.waitUntil(lambda: len(devices.live_frames) > count, timeout=5000)
    return devices.live_frames[-1]


def test_confocal_live_edits_copy_and_restore(live_microscope, qtbot):
    controller, devices = live_microscope
    core, daq = devices.core, devices.daq
    settings = controller.opm_settings_widget
    fields = settings.widgets["confocal_live"]
    mode = _group_control(controller, "OPM-live-mode")
    live = controller.win.get_action(CoreAction.TOGGLE_LIVE)
    previous = _next_frame(devices, qtbot, live.trigger)
    try:
        frame = _next_frame(
            devices, qtbot, lambda: mode.setValue("Confocal Projection")
        )
        assert core.getProperty(devices.camera, "SENSOR MODE") == "PROGRESSIVE"
        assert core.getProperty(devices.camera, KIND) == "PROGRAMABLE"
        assert core.getProperty(devices.camera, SOURCE) == "VSYNC"
        assert frame.slit_rows == 8 and not frame.reverse
        assert frame.roi[3] == 40
        assert daq.scan_type == "projection" and daq.exposure_ms == pytest.approx(16)
        assert controller._live_timing.sweep_ms == pytest.approx(20)
        assert controller._live_timing.line_us == pytest.approx(500)
        assert np.all(np.diff(frame.clock.galvos[:, 0]) > 0)
        assert "500.000" in settings.live_timing.text()
        reflected = _next_frame(
            devices, qtbot, lambda: fields["direction"].setCurrentText("Bottom to top")
        )
        assert reflected.reverse
        np.testing.assert_array_equal(reflected.clock.galvos, frame.clock.galvos)
        assert "Alignment check" in settings.live_timing.text()
        assert not settings.copy_live_button.isEnabled()
        _next_frame(
            devices, qtbot, lambda: fields["direction"].setCurrentText("Top to bottom")
        )
        fixed = _next_frame(devices, qtbot, lambda: fields["roi_rows"].setValue(48))
        delayed = _next_frame(devices, qtbot, lambda: fields["offset_rows"].setValue(2))
        np.testing.assert_array_equal(delayed.clock.galvos, fixed.clock.galvos)
        assert delayed.delay_rows == pytest.approx(fixed.delay_rows + 2, abs=0.01)
        settings.cmbx_ao_daq_mode.setCurrentText(CONFOCAL)
        settings.copy_live_button.click()
        assert not settings.spbx_ao_exposure.isEnabled()
        snapshot = settings.value()["acq_config"]
        assert snapshot["confocal_ao"] == snapshot["confocal_live"]
        settings.widgets["confocal_ao"]["width_rows"].setValue(4)
        assert fields["width_rows"].value() == 8
        assert controller._live_timing.width_rows == 8
        restored = _next_frame(devices, qtbot, lambda: mode.setValue("Projection"))
        assert (restored.roi, restored.exposure_ms) == (
            previous.roi,
            previous.exposure_ms,
        )
        assert core.getProperty(devices.camera, "SENSOR MODE") == "AREA"
        assert core.getProperty(devices.camera, KIND) == "EXPOSURE"
        assert core.getProperty(devices.camera, SOURCE) == "READOUT END"
        assert daq.scan_type == "projection" and controller._live_timing is None
    finally:
        if core.isSequenceRunning():
            live.trigger()


@pytest.mark.parametrize("schedule,count", [("once at start", 1), ("grid at start", 2)])
def test_confocal_live_yields_to_independent_ao_and_normal_saved_tiles(
    live_microscope, qtbot, workspace_tmp_path, schedule, count
):
    controller, devices = live_microscope
    settings = _prepare_mirror_acquisition(
        controller, workspace_tmp_path / "tile.ome.zarr"
    )
    settings.widgets["confocal_live"]["sweep_ms"].setValue(25)
    settings.widgets["confocal_live"]["width_rows"].setValue(12)
    _group_control(controller, "OPM-live-mode").setValue("Confocal Projection")
    live = controller.win.get_action(CoreAction.TOGGLE_LIVE)
    preview = _next_frame(devices, qtbot, live.trigger)
    assert preview.slit_rows == 12
    for key, value in ao_settings(schedule, "use starting correction").items():
        widget = settings.widgets["AO"][key]
        if isinstance(value, str):
            widget.setCurrentText(value)
        else:
            widget.setValue(value)
    settings.cmbx_ao_daq_mode.setCurrentText(CONFOCAL)
    settings.spbx_ao_mirror_range.setValue(16)
    fields = settings.widgets["confocal_ao"]
    fields["sweep_ms"].setValue(10)
    fields["offset_rows"].setValue(2)
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
    assert devices.core.mda.status.finish_reason.name == "COMPLETED"
    assert devices.measurements and all(
        frame.clocked
        and frame.slit_rows == 8
        and not frame.reverse
        and frame.delay_rows == pytest.approx(6, abs=0.01)
        for frame in devices.measurements
    )
    results = list(workspace_tmp_path.rglob("ao_results.zarr"))
    assert len(results) == count
    for path in results:
        saved = zarr.open_group(str(path), mode="r")
        timing = saved.attrs["confocal"]
        assert timing["sweep_ms"] == pytest.approx(10)
        assert timing["width_rows"] == 8
        assert timing["delay_ms"] == pytest.approx(
            6 * timing["line_us"] / 1000, abs=0.002
        )
        assert saved.attrs["channel_exposure_ms"] == pytest.approx(
            timing["exposure_ms"]
        )
        assert saved["all_images"].shape[-2:] == tuple(timing["roi"][:1:-1])
    assert devices.frames and all(frame.slit_rows is None for frame in devices.frames)
    restored = _next_frame(devices, qtbot, live.trigger)
    assert restored.slit_rows == 12 and not restored.reverse
    live.trigger()
    _group_control(controller, "OPM-live-mode").setValue("Projection")
    assert devices.core.getExposure() == 60


def _prepare_mirror_acquisition(controller, output, *, loops=1):
    settings = controller.opm_settings_widget
    settings.cmbx_opm_mode.setCurrentText("mirror")
    settings.spbx_mirror_image_range.setValue(4)
    settings.spbx_scan_step_size.setValue(2)
    for index, (_, power, exposure, enabled) in enumerate(channel_widgets(settings)):
        enabled.setChecked(index == 3)
        power.setValue(41 if index == 3 else 0)
        exposure.setValue(10 if index == 3 else 0)
    controller.mda_widget.setValue(
        MDASequence(
            stage_positions=[(0, 0, 0)],
            time_plan={"loops": loops, "interval": 1},
        )
    )
    controller.mda_widget.save_info.setValue(output)
    return settings


def test_live_config_groups_change_camera_and_daq(live_microscope, qtbot):
    controller, devices = live_microscope
    core = devices.core
    live = controller.win.get_action(CoreAction.TOGGLE_LIVE)
    try:
        frame = _next_frame(devices, qtbot, live.trigger)
        assert live.isChecked() and core.isSequenceRunning()
        assert frame.clocked and frame.exposure_ms == 60
        assert list(np.flatnonzero(frame.clock.rising)) == [1]
        initial_range = float(core.getProperty("ImageGalvoMirrorRange", "Position"))
        assert np.ptp(frame.clock.galvos[:, 0]) == pytest.approx(
            initial_range * devices.daq.image_mirror_calibration
        )

        exposure = _group_control(controller, "Camera-Exposure")
        frame = _next_frame(devices, qtbot, lambda: exposure.setValue(100))
        assert frame.exposure_ms == core.getExposure() == devices.daq.exposure_ms == 100
        assert len(frame.clock.galvos) == 1000
        assert live.isChecked()

        # Projection's minimum exposure must update both the physical camera
        # and the property editor, without recursively restarting the preview.
        frame = _next_frame(devices, qtbot, lambda: exposure.setValue(10))
        assert frame.exposure_ms == core.getExposure() == devices.daq.exposure_ms == 150
        assert exposure.value() == 150
        assert len(frame.clock.galvos) == 1500

        galvo = _group_control(controller, "ImageGalvoRange")
        new_range = 16 * core.getPixelSizeUm()
        frame = _next_frame(devices, qtbot, lambda: galvo.setValue(new_range))
        assert frame.roi[3] == 16
        assert np.ptp(frame.clock.galvos[:, 0]) == pytest.approx(
            new_range * devices.daq.image_mirror_calibration
        )

        channel = _group_control(controller, "Channel")
        frame = _next_frame(devices, qtbot, lambda: channel.setValue("488 + 637"))
        assert list(np.flatnonzero(frame.clock.rising)) == [1, 3]
        assert frame.powers[[1, 3]].tolist() == [25, 35]

        mode = _group_control(controller, "OPM-live-mode")
        frame = _next_frame(devices, qtbot, lambda: mode.setValue("Standard"))
        assert devices.daq.scan_type == "2d"
        assert frame.roi[3] == 32
        np.testing.assert_allclose(frame.clock.galvos, devices.galvo_neutral[None])

        crop = _group_control(controller, "Camera-CropY")
        frame = _next_frame(devices, qtbot, lambda: crop.setValue("16-px"))
        assert frame.roi[3] == 16

        settings = controller.opm_settings_widget
        before = frame.roi
        frame = _next_frame(
            devices,
            qtbot,
            lambda: settings.spbx_roi_center_x.setValue(
                settings.spbx_roi_center_x.value() + 8
            ),
        )
        assert frame.roi == (before[0] + 8, *before[1:])
        before = frame.roi
        frame = _next_frame(
            devices, qtbot, lambda: settings.spbx_roi_crop_x.setValue(48)
        )
        assert frame.roi == (before[0] + 8, before[1], 48, 16)
        starts = len(devices.live_starts)
        roi = frame.roi
        frame = _next_frame(
            devices, qtbot, lambda: settings.spbx_roi_crop_y.setValue(24)
        )
        assert frame.roi == roi and len(devices.live_starts) == starts

        blanking = controller.opm_settings_widget.cmbx_laser_blanking
        frame = _next_frame(devices, qtbot, lambda: blanking.setCurrentText("off"))
        assert list(np.flatnonzero(frame.clock.falling)) == [1, 3]
        frame = _next_frame(devices, qtbot, lambda: channel.setValue("Off"))
        assert not frame.clocked
        assert not frame.clock.rising.any() and not devices.drivers.daq.digital.any()
        assert live.isChecked()

        frame = _next_frame(devices, qtbot, lambda: channel.setValue("FITC"))
        assert frame.clock.falling[1]
        live.trigger()
        assert not core.isSequenceRunning() and not live.isChecked()
        assert not devices.daq.running() and not devices.daq.programmed()
        assert not devices.drivers.daq.digital.any()
        np.testing.assert_allclose(devices.drivers.daq.galvos, devices.galvo_neutral)
    finally:
        if core.isSequenceRunning():
            core.stopSequenceAcquisition()


def test_quantized_exposure_readback_does_not_reprogram_live(
    live_microscope, qtbot, monkeypatch
):
    """A camera's accepted exposure need not equal the requested decimal value."""
    controller, devices = live_microscope
    core = devices.core
    camera = core.getCameraDevice()
    get_exposure = core.getExposure
    get_property = core.getProperty
    set_property = core.setProperty
    exposure_writes = []

    def read_exposure(*args, **kwargs):
        return get_exposure(*args, **kwargs) + 0.001647058823536

    def read_property(device, prop):
        if device == camera and prop == "Exposure":
            return str(read_exposure())
        return get_property(device, prop)

    def write_property(device, prop, value):
        if device == camera and prop == "Exposure":
            exposure_writes.append(float(value))
        return set_property(device, prop, value)

    monkeypatch.setattr(core, "getExposure", read_exposure)
    monkeypatch.setattr(core, "getProperty", read_property)
    monkeypatch.setattr(core, "setProperty", write_property)
    live = controller.win.get_action(CoreAction.TOGGLE_LIVE)
    driver = devices.drivers.daq
    task_count = driver.task_attempts.count("TaskDO")
    try:
        frame = _next_frame(devices, qtbot, live.trigger)
        assert frame.clocked
        assert frame.exposure_ms == pytest.approx(60.001647058823536)
        assert devices.daq.exposure_ms == 60
        assert not exposure_writes
        assert driver.task_attempts.count("TaskDO") == task_count + 1

        starts = len(devices.live_starts)
        tasks = len(driver.tasks)
        frame = _next_frame(
            devices,
            qtbot,
            lambda: core.events.exposureChanged.emit(camera, read_exposure()),
        )
        assert frame.clocked
        assert len(devices.live_starts) == starts
        assert len(driver.tasks) == tasks
        assert not exposure_writes

        # A genuine exposure change still reconfigures the camera and waveform.
        frame = _next_frame(
            devices,
            qtbot,
            lambda: _group_control(controller, "Camera-Exposure").setValue(75),
        )
        assert frame.exposure_ms == pytest.approx(75.001647058823536)
        assert devices.daq.exposure_ms == 75
        assert len(devices.live_starts) == starts + 1
    finally:
        if core.isSequenceRunning():
            core.stopSequenceAcquisition()


@pytest.mark.parametrize(
    "preset,lines",
    [
        ("FITC", [1]),
        ("488 + 637", [1, 3]),
        ("561 + 637", [2, 3]),
        ("488 + 561", [1, 2]),
    ],
)
@pytest.mark.parametrize("from_live", [False, True])
def test_snap_action_clocks_a_real_preview_exposure(
    live_microscope, qtbot, preset, lines, from_live
):
    controller, devices = live_microscope
    controller.opm_settings_widget.cmbx_laser_blanking.setCurrentText("off")
    _group_control(controller, "Channel").setValue(preset)
    if from_live:
        _next_frame(
            devices, qtbot, controller.win.get_action(CoreAction.TOGGLE_LIVE).trigger
        )
    with qtbot.waitSignal(devices.core.events.imageSnapped, timeout=5000):
        controller.win.get_action(CoreAction.SNAP).trigger()
    frame = devices.measurements[-1]
    assert frame.clocked
    assert list(np.flatnonzero(frame.clock.rising)) == lines
    assert list(np.flatnonzero(frame.clock.falling)) == lines
    np.testing.assert_array_equal(frame.powers, [0, 25, 32, 35, 0])
    assert devices.core.getImage().max() > devices.optics.offset_adu
    assert not devices.core.isSequenceRunning()
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
    np.testing.assert_allclose(devices.drivers.daq.galvos, devices.galvo_neutral)


@pytest.mark.parametrize("action", [CoreAction.SNAP, CoreAction.TOGGLE_LIVE])
@pytest.mark.parametrize(
    "failure", [("TaskDO", "WriteDigitalLines"), ("TaskDO", "StartTask")]
)
def test_preview_daq_failure_does_not_start_camera(
    live_microscope, qtbot, caplog, action, failure
):
    controller, devices = live_microscope
    devices.drivers.daq.failure = failure
    controller.win.get_action(action).trigger()
    assert not devices.core.isSequenceRunning()
    assert not devices.live_starts and not devices.measurements
    assert not devices.daq.running() and not devices.daq.programmed()
    assert not devices.drivers.daq.digital.any()
    np.testing.assert_allclose(devices.drivers.daq.galvos, devices.galvo_neutral)
    assert "Could not" in caplog.text and "FAILED" in caplog.text
    devices.drivers.daq.failure = None
    if action == CoreAction.SNAP:
        controller.win.get_action(action).trigger()
        assert devices.measurements[-1].clocked
    else:
        frame = _next_frame(devices, qtbot, controller.win.get_action(action).trigger)
        assert frame.clocked
        controller.win.get_action(action).trigger()


@pytest.mark.parametrize("bootstrapping", [False, True])
def test_native_camera_actions_before_opm_bootstrap(
    demo_core, app_controller, offline_icons, qtbot, bootstrapping
):
    """Keep native actions functional and prevent early OPM hardware access."""
    parent = QWidget()
    qtbot.addWidget(parent)
    if bootstrapping:
        assert not app_controller.bootstrap_complete
        parent.opm_controller = app_controller
    _install_camera_action_hooks()
    snap = QCoreAction(demo_core, ActionInfo.for_key(CoreAction.SNAP), parent)
    live = QCoreAction(demo_core, ActionInfo.for_key(CoreAction.TOGGLE_LIVE), parent)
    snapped = []

    def record_snap(*_args):
        snapped.append(True)

    demo_core.events.imageSnapped.connect(record_snap)
    try:
        snap.trigger()
        assert len(snapped) == (0 if bootstrapping else 1)
        live.trigger()
        assert demo_core.isSequenceRunning() == (not bootstrapping)
        assert live.isChecked() == (not bootstrapping)
        if not bootstrapping:
            live.trigger()
        assert not demo_core.isSequenceRunning() and not live.isChecked()
    finally:
        demo_core.events.imageSnapped.disconnect(record_snap)
        if demo_core.isSequenceRunning():
            demo_core.stopSequenceAcquisition()


def test_alignment_shutter_button_controls_the_live_optical_path(
    live_microscope, qtbot, caplog
):
    controller, devices = live_microscope
    shutter = devices.drivers.shutter.device
    button = controller.opm_settings_widget.picard_shutter_button
    _group_control(controller, "OPM-live-mode").setValue("Standard")
    _group_control(controller, "Channel").setValue("Off")
    live = controller.win.get_action(CoreAction.TOGGLE_LIVE)
    try:
        frame = _next_frame(devices, qtbot, live.trigger)
        assert not frame.alignment_open and not frame.clocked
        assert devices.core.getImage().max() == devices.optics.offset_adu
        frame = _next_frame(
            devices, qtbot, lambda: qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        )
        assert button.isChecked() and shutter.State == "Open"
        assert frame.alignment_open and not frame.clocked
        assert devices.core.getImage().max() > devices.optics.offset_adu
        frame = _next_frame(
            devices, qtbot, lambda: qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        )
        assert not button.isChecked() and shutter.State == "Closed"
        assert not frame.alignment_open

        shutter.failure = UsbError("shutter rejected command")
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        assert not button.isChecked() and shutter.State == "Closed"
        assert "PICARD SHUTTER UPDATE FAILED" in caplog.text
        shutter.failure = None
        # An SDK state notification must update the button without another command.
        shutter.State = "Open"
        requests = len(shutter.requests)
        qtbot.waitUntil(button.isChecked)
        assert len(shutter.requests) == requests
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        assert shutter.State == "Closed"
    finally:
        shutter.failure = None
        if devices.core.isSequenceRunning():
            devices.core.stopSequenceAcquisition()


@pytest.mark.parametrize(
    "stop_early,focus_direction",
    [(False, FocusDirection.TowardSample), (True, FocusDirection.Unknown)],
)
def test_live_to_mda_and_back_preserves_device_ownership(
    live_microscope, qtbot, workspace_tmp_path, stop_early, focus_direction
):
    controller, devices = live_microscope
    core = devices.core
    core.setFocusDirection(core.getFocusDevice(), focus_direction)
    live = controller.win.get_action(CoreAction.TOGGLE_LIVE)
    snap = controller.win.get_action(CoreAction.SNAP)
    config_groups = controller.win.get_widget(WidgetAction.CONFIG_GROUPS)
    first = _next_frame(devices, qtbot, live.trigger)
    settings = _prepare_mirror_acquisition(
        controller, workspace_tmp_path / "handoff.ome.zarr", loops=2
    )
    live_starts = len(devices.live_starts)
    with wait_for_acquisition(controller, qtbot, timeout=20000):
        with qtbot.waitSignal(core.mda.events.sequenceStarted, timeout=5000):
            qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
        assert not live.isEnabled() and not snap.isEnabled()
        assert not config_groups.isEnabled() and not settings.group_ao_main.isEnabled()
        assert controller.mda_widget.control_btns.isHidden()
        if stop_early:
            qtbot.waitUntil(lambda: len(devices.frames) >= 2, timeout=5000)
            qtbot.mouseClick(settings.stop_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(
        lambda: not controller._acquisition_is_running() and live.isEnabled(),
        timeout=5000,
    )
    assert len(devices.live_starts) == live_starts
    assert controller.mda_widget.control_btns.isHidden()
    assert core.mda.status.finish_reason.name == (
        "CANCELED" if stop_early else "COMPLETED"
    )
    assert len(devices.frames) == (2 if stop_early else 4)
    for frame in devices.frames:
        assert frame.clocked and frame.exposure_ms == 10
        assert list(np.flatnonzero(frame.clock.rising)) == [3]
        assert frame.powers[3] == 41
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
    assert (
        snap.isEnabled()
        and config_groups.isEnabled()
        and settings.group_ao_main.isEnabled()
    )
    assert all(float(devices.properties[key]) == 0 for key in devices.laser_keys)
    core.setProperty(*devices.laser_keys[1], 25)
    frame = _next_frame(devices, qtbot, live.trigger)
    assert frame.clocked and frame.exposure_ms == first.exposure_ms
    assert frame.roi == first.roi and list(np.flatnonzero(frame.clock.rising)) == [1]
    live.trigger()


def test_manual_mirror_correction_is_visible_in_real_live_frames(
    live_microscope, qtbot
):
    controller, devices = live_microscope
    live = controller.win.get_action(CoreAction.TOGGLE_LIVE)
    before = _next_frame(devices, qtbot, live.trigger)
    starts = len(devices.live_starts)
    combo = controller.opm_settings_widget.cmbx_ao_starting_correction
    frame = _next_frame(devices, qtbot, lambda: combo.setCurrentText("factory flat"))
    np.testing.assert_allclose(frame.voltage, devices.mirror.factory_flat_voltage)
    assert not np.array_equal(before.voltage, frame.voltage)
    assert frame.clocked and len(devices.live_starts) == starts
    frame = _next_frame(devices, qtbot, lambda: combo.setCurrentText("system flat"))
    np.testing.assert_allclose(frame.voltage, devices.mirror.system_flat_voltage)
    assert live.isChecked() and devices.core.isSequenceRunning()
    live.trigger()


def test_rejected_live_mirror_correction_is_retained_during_acquisition(
    live_microscope, qtbot, workspace_tmp_path, caplog
):
    """A rejected GUI command must not change the next saved tile's correction."""
    controller, devices = live_microscope
    mirror = devices.mirror
    combo = controller.opm_settings_widget.cmbx_ao_starting_correction
    combo.setCurrentText("system flat")
    coefficients = np.full_like(mirror.current_coeffs, 0.5)
    assert mirror.set_modal_coefficients(coefficients)
    live = controller.win.get_action(CoreAction.TOGGLE_LIVE)
    before = _next_frame(devices, qtbot, live.trigger)
    assert not np.allclose(before.voltage, mirror.factory_flat_voltage, atol=0.001)
    move = mirror.wfc.move_to_absolute_positions
    move.side_effect = lambda _: None
    try:
        after = _next_frame(
            devices, qtbot, lambda: combo.setCurrentText("factory flat")
        )
        np.testing.assert_array_equal(after.voltage, before.voltage)
        assert "AO MIRROR UPDATE FAILED" in caplog.text
    finally:
        move.side_effect = devices.drivers.mirror.set_voltage

    settings = _prepare_mirror_acquisition(
        controller, workspace_tmp_path / "retained.ome.zarr"
    )
    settings.cmbx_ao_mode.setCurrentText("none")
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
    assert devices.core.mda.status.finish_reason.name == "COMPLETED"
    assert len(devices.frames) == 2
    for frame in devices.frames:
        np.testing.assert_array_equal(frame.voltage, before.voltage)
        np.testing.assert_array_equal(frame.coefficients, coefficients)
    assert not devices.daq.running()
    assert live.isEnabled()


def test_acquisition_applies_entire_roi_when_height_is_unchanged(
    mock_app, mock_microscope, opm_config_factory, workspace_tmp_path, qtbot
):
    controller, _ = mock_app(opm_config_factory(mode="mirror", camera_shape=(64, 32)))
    devices = mock_microscope(controller)
    settings = _prepare_mirror_acquisition(
        controller, workspace_tmp_path / "roi.ome.zarr"
    )
    devices.core.setROI(20, 40, 48, 32)
    configured = controller.config["acq_config"]["camera_roi"]
    expected = (
        int(configured["center_x"]) - 32,
        int(configured["center_y"]) - 16,
        64,
        32,
    )
    with wait_for_acquisition(controller, qtbot, timeout=20000):
        qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
    assert devices.core.mda.status.finish_reason.name == "COMPLETED"
    assert len(devices.frames) == 2
    assert all(frame.roi == expected for frame in devices.frames)


@pytest.mark.parametrize(
    "failure,message",
    [
        ("write", "Could not program DAQ waveforms"),
        ("start", "Could not start DAQ waveform playback"),
        ("mirror", "Could not apply the acquisition AO coefficients"),
        ("ao_write", "Could not program DAQ waveforms"),
        ("ao_start", "Could not start DAQ waveform playback"),
    ],
)
def test_saved_acquisition_hardware_failure_aborts_before_camera(
    live_microscope, qtbot, workspace_tmp_path, thread_errors, failure, message
):
    controller, devices = live_microscope
    settings = _prepare_mirror_acquisition(
        controller, workspace_tmp_path / "failure.ome.zarr", loops=2
    )
    if failure.startswith("ao_"):
        settings.cmbx_ao_mode.setCurrentText("optimize now")
        settings.cmbx_ao_daq_mode.setCurrentText("2d")
        settings.config["acq_config"]["AO"]["save_dir_path"] = str(workspace_tmp_path)
        controller.mda_widget.save_info.setChecked(False)
    if failure == "mirror":

        def fail_move(_voltage):
            raise RuntimeError("mock WaveKit command rejected")

        devices.mirror.wfc.move_to_absolute_positions.side_effect = fail_move
    else:
        devices.drivers.daq.failure = (
            "TaskDO",
            "WriteDigitalLines" if failure.endswith("write") else "StartTask",
        )
    with wait_for_acquisition(controller, qtbot, timeout=20000):
        qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
    assert not controller._acquisition_is_running()
    assert devices.core.mda.status.finish_reason.name == "ERRORED"
    assert len(thread_errors) == 1 and isinstance(thread_errors[0], RuntimeError)
    assert message in str(thread_errors[0])
    if failure != "mirror":
        assert isinstance(
            thread_errors[0].__cause__,
            devices.drivers.daq.DAQmxFunctions.InvalidTaskError,
        )
    assert (
        not devices.sequence_attempts
        and not devices.measurements
        and not devices.frames
    )
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
    assert settings.run_button.isEnabled()


@pytest.mark.parametrize("failure", ["dispatch", "no channel"])
def test_stage_explorer_preview_failure_releases_hardware(
    live_microscope, qtbot, monkeypatch, caplog, workspace_tmp_path, failure
):
    controller, devices = live_microscope
    controller.win.get_action(WidgetAction.STAGE_EXPLORER).trigger()
    explorer = controller.win.get_widget(WidgetAction.STAGE_EXPLORER)
    qtbot.waitUntil(lambda: explorer._scan_handler is not None)
    roi = RectangleROI((0, 0), (20, 20), fov_size=explorer.camera_fov_size_um())
    explorer.roi_manager.add_roi(roi)
    explorer.roi_manager.select_roi(roi)
    live = controller.win.get_action(CoreAction.TOGGLE_LIVE)
    _next_frame(devices, qtbot, live.trigger)

    def reject_dispatch(*args, **kwargs):
        assert devices.daq.running() and not live.isEnabled()
        raise ValueError("mock dispatcher rejected output")

    channel = _group_control(controller, "Channel")
    if failure == "dispatch":
        monkeypatch.setattr(devices.core, "run_mda", reject_dispatch)
        message = "mock dispatcher rejected output"
    else:
        channel.setValue("Off")
        message = "enables no OPM laser"
    explorer.toolBar().scan_action.trigger()
    assert message in caplog.text
    assert not explorer._our_mda_running
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
    assert live.isEnabled() and controller.opm_settings_widget.run_button.isEnabled()
    assert not controller._stage_explorer_scratch_dirs
    scratch = workspace_tmp_path / "stage_explorer_scratch"
    if failure == "dispatch":
        assert scratch.is_dir() and not list(scratch.iterdir())
    else:
        assert not scratch.exists()
    assert not devices.sequence_attempts
    channel.setValue("FITC")
    frame = _next_frame(devices, qtbot, live.trigger)
    assert frame.clocked
    live.trigger()


def test_stage_explorer_missing_channel_group_does_not_dispatch(
    live_microscope, qtbot, caplog
):
    controller, devices = live_microscope
    controller.win.get_action(WidgetAction.STAGE_EXPLORER).trigger()
    explorer = controller.win.get_widget(WidgetAction.STAGE_EXPLORER)
    qtbot.waitUntil(lambda: explorer._scan_handler is not None)
    roi = RectangleROI((0, 0), (20, 20), fov_size=explorer.camera_fov_size_um())
    explorer.roi_manager.add_roi(roi)
    explorer.roi_manager.select_roi(roi)
    devices.core.deleteConfigGroup("Channel")

    explorer.toolBar().scan_action.trigger()

    assert "No Micro-Manager channel config group" in caplog.text
    assert not devices.sequence_attempts and not devices.frames
    assert not devices.daq.running()
    assert not controller._stage_explorer_scratch_dirs
    assert controller._opm_mda_thread is None
    assert controller.opm_settings_widget.run_button.isEnabled()


@pytest.mark.parametrize("failure_phase", ["suspend", "dispatch"])
def test_saved_dispatch_failure_rolls_back_the_complete_handoff(
    live_microscope, qtbot, monkeypatch, caplog, workspace_tmp_path, failure_phase
):
    controller, devices = live_microscope
    output = workspace_tmp_path / "handoff.ome.zarr"
    settings = _prepare_mirror_acquisition(controller, output)
    live = controller.win.get_action(CoreAction.TOGGLE_LIVE)
    _next_frame(devices, qtbot, live.trigger)
    assert devices.daq.running()
    suspend = controller.suspend_live_preview_for_mda

    def reject_suspend():
        suspend()
        raise RuntimeError("mock handoff failure")

    def reject_dispatch(*_args, **_kwargs):
        assert not live.isEnabled()
        raise RuntimeError("mock handoff failure")

    with monkeypatch.context() as patch:
        if failure_phase == "suspend":
            patch.setattr(controller, "suspend_live_preview_for_mda", reject_suspend)
        else:
            patch.setattr(devices.core, "run_mda", reject_dispatch)
        qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)

    assert "mock handoff failure" in caplog.text
    assert controller.data_handler is None
    assert controller.opm_engine._tile_retry_prepare is None
    assert controller._opm_mda_thread is None and not controller._opm_acquisition_active
    assert not devices.core.isSequenceRunning()
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
    assert live.isEnabled() and settings.run_button.isEnabled()
    assert not settings.stop_button.isEnabled()
    (log_path,) = workspace_tmp_path.glob("*_handoff/handoff.log.jsonl")
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [record["event"] for record in records] == ["started", "errored"]
    assert records[0]["sequence_started"] is False
    assert records[-1]["phase"] == "dispatch"
    assert records[-1]["frames_saved"] == 0
    assert records[-1]["error"] == "mock handoff failure"
    assert _next_frame(devices, qtbot, live.trigger).clocked
    run_saved_acquisition(
        controller, qtbot, MDASequence(stage_positions=[(0, 0, 0)]), output
    )
    assert len(devices.frames) == 2


def test_saved_mirror_slots_are_isolated_from_later_acquisitions_and_preview(
    live_microscope, qtbot, workspace_tmp_path, monkeypatch
):
    controller, devices = live_microscope
    # Repeat the user's output selection within one timestamp bucket.
    frozen = datetime(2026, 1, 1, 12, 0, 0)
    monkeypatch.setattr(script_io, "datetime", SimpleNamespace(now=lambda: frozen))
    output = workspace_tmp_path / "first.ome.zarr"
    settings = _prepare_mirror_acquisition(controller, output)
    settings.cmbx_ao_mode.setCurrentText("none")
    devices.mirror.output_path = workspace_tmp_path / "manual_mirror_state"
    settings.cmbx_ao_starting_correction.setCurrentText("zeros")

    def acquire(positions, destination):
        correction = devices.mirror.current_coeffs.copy()
        voltage = devices.mirror.current_voltage.copy()
        run_saved_acquisition(
            controller, qtbot, MDASequence(stage_positions=positions), destination
        )
        root = controller.data_handler.path.parent
        paths = (
            root / "ao_position_mode_amplitude.json",
            root / "ao_position_voltage.json",
        )
        for path, expected in zip(paths, (correction, voltage), strict=True):
            np.testing.assert_allclose(
                json.loads(path.read_text()),
                np.tile(expected, (len(positions), 1)),
                atol=1e-7,
            )
        return paths

    first = acquire([(0, 0, 0), (0, 12, 0)], output)
    original = {path: path.read_bytes() for path in first}
    settings.cmbx_ao_starting_correction.setCurrentText("system flat")
    second = acquire([(0, 0, 0)], output)
    assert first[0].parent != second[0].parent
    original.update({path: path.read_bytes() for path in second})
    assert devices.mirror.n_positions == 1

    # A native Explorer preview has no acquisition-owned AO sidecar destination.
    save = devices.mirror.save_positions_array
    writes = []

    def record_save(*args, **kwargs):
        writes.append((args, kwargs))
        return save(*args, **kwargs)

    monkeypatch.setattr(devices.mirror, "save_positions_array", record_save)
    controller.win.get_action(WidgetAction.STAGE_EXPLORER).trigger()
    explorer = controller.win.get_widget(WidgetAction.STAGE_EXPLORER)
    qtbot.waitUntil(lambda: explorer._scan_handler is not None)
    roi = RectangleROI((0, 0), (20, 20), fov_size=explorer.camera_fov_size_um())
    explorer.roi_manager.add_roi(roi)
    explorer.roi_manager.select_roi(roi)
    with wait_for_acquisition(controller, qtbot):
        explorer.toolBar().scan_action.trigger()
    assert controller.mmc.mda.status.finish_reason.name == "COMPLETED"
    assert not writes
    assert {path: path.read_bytes() for path in original} == original
    assert not devices.mirror.output_path.exists()


def test_closing_live_gui_releases_core_connections_and_outputs(live_microscope, qtbot):
    controller, devices = live_microscope
    controller.opm_settings_widget.cmbx_laser_blanking.setCurrentText("off")
    frame = _next_frame(
        devices, qtbot, controller.win.get_action(CoreAction.TOGGLE_LIVE).trigger
    )
    assert frame.clock.falling[1]
    assert controller.win.close()
    qtbot.waitUntil(lambda: controller._shutdown_complete)
    assert not controller._core_signal_connections
    assert not devices.core.isSequenceRunning()
    assert devices.core.getRemainingImageCount() == 0
    assert not devices.drivers.daq.digital.any()
    np.testing.assert_allclose(devices.drivers.daq.galvos, devices.galvo_neutral)
    commands = list(devices.drivers.daq.commands)
    devices.core.setExposure(100)
    devices.core.setConfig("OPM-live-mode", "Standard")
    qtbot.wait(50)
    assert devices.drivers.daq.commands == commands
