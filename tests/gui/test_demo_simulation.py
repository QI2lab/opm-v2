"""Exercise the application's demo selection through the production acquisition."""

from itertools import count
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pymmcore_gui import CoreAction
from pymmcore_gui._qt.QtWidgets import QMessageBox
from pymmcore_widgets import GroupPresetTableWidget
from tests._fixtures import CANONICAL_CONFIG_PATH, run_saved_acquisition
from useq import GridFromEdges, MDASequence

from opm_v2._app import launch_opm_app
from opm_v2.engine.opm_custom_events import (
    ACTION_AO_OPTIMIZE,
    ACTION_ASI_SETUP_SCAN,
    ACTION_FLUIDICS,
    ACTION_O2O3_AUTOFOCUS,
)
from opm_v2.hardware import ElveFlow
from opm_v2.simulation.config import load_demo_live_controls
from opm_v2.utils import elveflow_control, sensorless_ao
from opm_v2.utils.laser_modes import COMBINED_CHANNELS


@pytest.mark.parametrize("physical_core", [False, True])
def test_demo_does_not_accept_physical_devices(
    app_controller, monkeypatch, physical_core
):
    if physical_core:
        core = MagicMock()
        core.getLoadedDevices.return_value = ("Core", "XY")
        core.getDeviceLibrary.return_value = "ASITiger"
        app_controller._provided_mmcore = core
    else:
        app_controller._mm_config = "OPM_mmgr.cfg"
    create_gui = MagicMock()
    monkeypatch.setattr("opm_v2._app.create_mmgui", create_gui)
    with pytest.raises(ValueError, match="Simulation requires"):
        app_controller.create_gui()
    create_gui.assert_not_called()


def test_demo_launch_loads_its_own_configuration(
    workspace_tmp_path, offline_icons, qtbot
):
    source = workspace_tmp_path / "demo_template.json"
    original = CANONICAL_CONFIG_PATH.read_bytes()
    source.write_bytes(original)
    with pytest.warns(RuntimeWarning, match="not MMQApplication"):
        window = launch_opm_app(
            config_path=source,
            mm_config="MMConfig_demo.cfg",
            exec_app=False,
            simulate_hardware=True,
        )
    qtbot.addWidget(window)
    controller = window.opm_controller
    try:
        qtbot.waitUntil(lambda: controller.bootstrap_complete, timeout=5000)
        assert (
            controller.config["Camera"]["camera_id"] == window.mmcore.getCameraDevice()
        )
        window.get_action(CoreAction.SNAP).trigger()
        assert np.ptp(window.mmcore.getImage()) > 0
        assert source.read_bytes() == original
    finally:
        window.close()
        window.mmcore.unloadAllDevices()


def test_demo_presets_are_complete_when_config_groups_are_open(
    demo_core, qtbot, offline_icons
):
    widget = GroupPresetTableWidget(mmcore=demo_core)
    qtbot.addWidget(widget)
    load_demo_live_controls(demo_core)

    presets = demo_core.getAvailableConfigs("Channel")
    assert set(COMBINED_CHANNELS) <= set(presets)
    expected = {(d, p) for d, p, _ in demo_core.getConfigData("Channel", "FITC")}
    for preset in presets:
        assert {
            (d, p) for d, p, _ in demo_core.getConfigData("Channel", preset)
        } == expected


def test_demo_acquires_a_specimen_with_focus_ao_and_fluidics(
    demo_core,
    opm_config_factory,
    workspace_tmp_path,
    offline_icons,
    qtbot,
    monkeypatch,
    camera_frame_recorder,
    read_tensorstore_array,
):
    config = opm_config_factory(
        mode="stage",
        camera_shape=(32, 16),
        active_channels=(1,),
        channel_powers=(25,),
        channel_exposures_ms=(10,),
        updates={
            "Camera": {"camera_id": "Instrument camera"},
            "acq_config": {
                "o2o3_mode": "once at start",
                "fluidics": "2",
                "AO": {
                    "ao_mode": "once at start",
                    "daq_mode": "2d",
                    "metric": "brightness",
                    "modes_to_optimize": "focusing only",
                    "active_channel_id": "488nm",
                    "active_channel_power": 25,
                    "exposure_ms": 10,
                    "num_iterations": 1,
                },
            },
        },
    )
    source = opm_config_factory.write(config, workspace_tmp_path / "demo_source.json")
    original = source.read_bytes()
    with pytest.warns(RuntimeWarning, match="not MMQApplication"):
        window = launch_opm_app(
            config_path=source,
            mm_config=False,
            mmcore=demo_core,
            exec_app=False,
            simulate_hardware=True,
        )
    qtbot.addWidget(window)
    controller = window.opm_controller
    qtbot.waitUntil(lambda: controller.bootstrap_complete, timeout=5000)
    try:
        simulation = controller._simulation
        assert simulation.sample is not None
        assert controller.config_path != source
        assert controller.config["Camera"]["camera_id"] == demo_core.getCameraDevice()
        assert controller.mda_widget.control_btns.isHidden()
        window.get_action(CoreAction.SNAP).trigger()
        assert np.ptp(demo_core.getImage()) > 0

        monkeypatch.setattr(
            sensorless_ao,
            "time",
            SimpleNamespace(time=sensorless_ao.time.time, sleep=lambda _: None),
        )
        monkeypatch.setattr(
            elveflow_control, "time", SimpleNamespace(sleep=lambda _: None)
        )
        monkeypatch.setattr(ElveFlow, "perf_counter", count(step=0.25).__next__)
        monkeypatch.setattr(
            QMessageBox, "information", lambda *_: QMessageBox.StandardButton.Yes
        )
        mirror = controller.opm_ao_mirror
        moves = MagicMock(wraps=mirror.wfc.move_to_absolute_positions)
        monkeypatch.setattr(mirror.wfc, "move_to_absolute_positions", moves)
        board_factory = controller.ob1_controller._board_factory
        boards = []

        def create_board(port):
            board = board_factory(port)
            boards.append(board)
            return board

        monkeypatch.setattr(controller.ob1_controller, "_board_factory", create_board)
        demo_core.setPosition(simulation.o3, 1.2)
        demo_core.waitForDevice(simulation.o3)
        events = run_saved_acquisition(
            controller,
            qtbot,
            MDASequence(grid_plan=GridFromEdges(top=4, bottom=0, left=0, right=0)),
            workspace_tmp_path / "demo.ome.zarr",
        )
        names = [getattr(event.action, "name", None) for event in events]
        assert {
            ACTION_AO_OPTIMIZE,
            ACTION_O2O3_AUTOFOCUS,
            ACTION_FLUIDICS,
            ACTION_ASI_SETUP_SCAN,
        } <= set(names)
        assert moves.call_count > 3
        assert abs(demo_core.getPosition(simulation.o3) - simulation.focus_um) < 0.2
        (board,) = boards
        assert board.closed and not board.pending_ack and not board.output.value
        assert board.input.reporting
        assert any(np.ptp(frame) > 0 for frame in camera_frame_recorder.frames)
        camera_frame_recorder.assert_matches_dataset(
            controller.data_handler.path, read_tensorstore_array
        )
        assert not controller.opm_nidaq.running()
        demo_core.setConfig("Channel", "488 + 637")
        demo_core.waitForConfig("Channel", "488 + 637")
        window.get_action(CoreAction.SNAP).trigger()
        assert np.ptp(demo_core.getImage()) > 0
        assert source.read_bytes() == original
    finally:
        window.close()
