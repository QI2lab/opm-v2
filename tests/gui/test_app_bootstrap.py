"""Test deferred OPM application bootstrap with Micro-Manager demo devices."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
from pymmcore_gui import CoreAction, WidgetAction
from pymmcore_gui._qt.QtCore import QEvent, QSignalBlocker, Qt, QTimer
from pymmcore_gui._qt.QtWidgets import QApplication
from pymmcore_plus.mda import MDAEngine
from pymmcore_widgets import GroupPresetTableWidget
from pymmcore_widgets.control._rois.roi_model import ROI, RectangleROI
from shapely.geometry import Point
from tests._fixtures import (
    export_stage_explorer_positions,
    hold_exposure,
    load_demo_live_controls,
    run_saved_acquisition,
    wait_for_acquisition,
)
from useq import GridFromEdges, GridFromPolygon, MDASequence, ZTopBottom

from opm_v2._app import (
    LIVE_DISPLAY_INTERVAL_MS,
    MAX_LIVE_FRAMES_PER_TICK,
    OPM_WIDGET_KEY,
    OPMAppController,
    _add_coverslip_focus_point,
    _BoundedLivePreviewTimer,
    _configure_live_preview,
    _connect_stage_explorer_to_mda,
    _coverslip_planes_by_roi,
    _fit_coverslip_calibration,
    _prepare_stage_explorer_blended_preview,
    _stage_explorer_accelerated_speeds,
    _stage_explorer_scratch_output,
    _start_coverslip_calibration,
    launch_opm_app,
)
from opm_v2.engine.opm_custom_events import (
    ACTION_AO_GRID,
    ACTION_DAQ,
    ACTION_STAGE_MOVE,
)
from opm_v2.engine.setup_events import OPMEventBuilder
from opm_v2.hardware.AOMirror import AOMirror
from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ
from opm_v2.hardware.PicardShutter import PicardShutter
from opm_v2.utils.coverslip import (
    COVERSLIP_METADATA_KEY,
    CoverslipPlane,
)


def test_camera_crop_virtual_device_declares_all_five_states() -> None:
    """Keep the 128-pixel preset inside a valid initialized state device."""
    config_lines = (
        (Path(__file__).resolve().parents[2] / "OPM_mmgr.cfg")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    position_lines = [
        line for line in config_lines if line.startswith("Label,ImageCameraCrop,")
    ]

    assert "Property,ImageCameraCrop,Number of positions,5" in config_lines
    assert len(position_lines) == 5
    assert position_lines[0] == "Label,ImageCameraCrop,0,128"


def test_native_z_widget_exposes_only_supported_absolute_bounds(
    mock_app, opm_config_factory, qtbot
):
    """Retain upstream absolute bounds without offering ignored Z controls."""
    controller, _ = mock_app(opm_config_factory(mode="stage"))
    widget = controller.mda_widget
    z_plan = widget.z_plan
    assert z_plan.mode() is z_plan.Mode.TOP_BOTTOM
    widget.setValue(
        MDASequence(
            grid_plan=GridFromEdges(top=4, bottom=0, left=0, right=0),
            z_plan=ZTopBottom(top=19, bottom=7, step=1),
        )
    )
    widget.tab_wdg.setCurrentWidget(z_plan)
    assert z_plan.top.isEnabled() and z_plan.bottom.isEnabled()
    assert z_plan._btn_range.isHidden() and z_plan._button_above_below.isHidden()
    assert (
        not z_plan._btn_range.isEnabled() and not z_plan._button_above_below.isEnabled()
    )
    assert all(
        not control.isEnabled()
        for control in (
            z_plan.step,
            z_plan.steps,
            z_plan._use_suggested_btn,
            *z_plan._direction_group.buttons(),
        )
    )
    controller.mmc.setZPosition(20)
    controller.mmc.waitForSystem()
    qtbot.mouseClick(z_plan.top_btn.mark, Qt.MouseButton.LeftButton)
    value = widget.value().z_plan
    assert isinstance(value, ZTopBottom)
    assert (value.bottom, value.top) == (7, 20)
    qtbot.mouseClick(z_plan.bottom_btn.visit, Qt.MouseButton.LeftButton)
    controller.mmc.waitForSystem()
    assert controller.mmc.getZPosition() == pytest.approx(7)


@pytest.mark.parametrize("positions_selected", [False, True])
def test_timelapse_planning_preserves_positions_tab_intent(
    workspace_tmp_path, positions_selected, mock_app, opm_config_factory, demo_core
) -> None:
    """Remove the current-position record synthesized for an unchecked tab."""
    controller, _ = mock_app(opm_config_factory(mode="timelapse"))
    demo_core.setXYPosition(12.345, 67.89)
    demo_core.setZPosition(4.567)
    demo_core.waitForSystem()
    current = (*demo_core.getXYPosition(), demo_core.getZPosition())
    target = (100.0, 200.0, 300.0)
    widget = controller.mda_widget
    widget.setValue(
        MDASequence(stage_positions=[target], time_plan={"interval": 0, "loops": 2})
    )
    widget.tab_wdg.setChecked(widget.stage_positions, positions_selected)
    events, handler = controller.create_opm_events(
        False, "timelapse", workspace_tmp_path / "timelapse.ome.zarr"
    )
    moves = [
        event
        for event in events
        if getattr(event.action, "name", None) == ACTION_STAGE_MOVE
    ]
    assert len(moves) == int(positions_selected)
    if moves:
        assert (moves[0].x_pos, moves[0].y_pos, moves[0].z_pos) == target
    expected = target if positions_selected else current
    images = [event for event in events if "c" in event.index]
    assert images
    assert handler._index_sizes["p"] == 1
    for event in images:
        stage = event.metadata["Stage"]["physical_stage_command_um"]
        assert tuple(stage[axis] for axis in "xyz") == pytest.approx(
            expected, abs=0.001
        )
    handler.close()


def test_run_captures_visible_mode_before_acquisition_dispatch(
    workspace_tmp_path, mock_app, mock_microscope, opm_config_factory, qtbot
) -> None:
    """Use the current controls rather than a stale controller mode snapshot."""
    controller, _ = mock_app(opm_config_factory(mode="projection", scan_range_um=4))
    devices = mock_microscope(controller)
    settings = controller.opm_settings_widget
    with QSignalBlocker(settings):
        settings.cmbx_opm_mode.setCurrentText("mirror")
    assert controller.config["acq_config"]["opm_mode"] == "projection"

    events = run_saved_acquisition(
        controller,
        qtbot,
        MDASequence(stage_positions=[(0, 0, 0)]),
        workspace_tmp_path / "mirror.ome.zarr",
    )

    assert controller.config["acq_config"]["opm_mode"] == "mirror"
    assert {
        event.action.data["DAQ"]["mode"]
        for event in events
        if getattr(event.action, "name", None) == ACTION_DAQ
    } == {"mirror"}
    assert len({state.clock.galvos[0, 0] for state in devices.frames}) > 1


def test_inactive_crop_edit_does_not_retile_stage_explorer(app_controller) -> None:
    """Keep a 128-pixel settings edit from rebuilding inactive ROI grids."""
    controller = app_controller
    controller.config["acq_config"]["camera_roi"]["crop_y"] = 256
    controller.refresh_stage_explorer_footprint = MagicMock()
    updated = deepcopy(controller.config)
    updated["acq_config"]["camera_roi"]["crop_y"] = 128

    controller.update_config_snapshot(updated)

    assert controller.config == updated
    controller.refresh_stage_explorer_footprint.assert_not_called()


def test_live_state_update_ignores_reentrant_camera_crop_callback(
    workspace_tmp_path, opm_config_factory
) -> None:
    """Do not recursively reconfigure Live while changing the camera ROI."""
    path = opm_config_factory.write(
        opm_config_factory(mode="projection"), workspace_tmp_path / "live.json"
    )
    controller = OPMAppController(path, exec_app=False)
    controller.debug = MagicMock()
    controller._update_live_state_once = MagicMock(
        side_effect=controller.update_live_state
    )
    controller.update_live_state()
    controller._update_live_state_once.assert_called_once_with()
    assert controller._updating_live_state is False


def test_registered_extension_composes_gui_engine_and_hardware_instances(
    demo_core, workspace_tmp_path, qtbot, offline_icons, opm_config_factory
) -> None:
    """Verify the registered extension composes its real application components.

    Parameters
    ----------
    demo_core : CMMCorePlus
        Shared Micro-Manager core loaded with demo devices.
    workspace_tmp_path : Path
        Workspace-local directory for the application configuration.
    qtbot : pytestqt.qtbot.QtBot
        Qt widget lifecycle helper.
    offline_icons : None
        Fixture replacing remote icons with local SVG files.
    opm_config_factory : OpmConfigFactory
        Factory for a simulated OPM configuration.
    """
    config = opm_config_factory(
        mode="stage",
        updates={"OPM": {"simulate_hardware": False}},
    )
    config_path = workspace_tmp_path / "opm_demo.json"
    opm_config_factory.write(config, config_path)

    with pytest.warns(RuntimeWarning, match="not MMQApplication"):
        window = launch_opm_app(
            config_path=config_path,
            mm_config=False,
            mmcore=demo_core,
            exec_app=False,
            simulate_hardware=True,
        )
    qtbot.addWidget(window)

    try:
        assert window.mmcore is demo_core
        with pytest.raises(KeyError):
            window.get_widget(OPM_WIDGET_KEY, create=False)

        app = QApplication.instance()
        app.processEvents()
        app.processEvents()
        app.processEvents()

        controller = window.opm_controller
        assert controller.bootstrap_complete
        assert window.get_widget(OPM_WIDGET_KEY, create=False) is (
            controller.opm_settings_widget
        )
        assert window.get_dock_widget(OPM_WIDGET_KEY).objectName() == (
            f"docked_{OPM_WIDGET_KEY}"
        )
        assert controller.opm_settings_widget is not None
        assert controller.mda_widget.control_btns.isHidden()
        assert controller.opm_ao_mirror is AOMirror.instance()
        assert controller.opm_nidaq is OPMNIDAQ.instance()
        assert isinstance(controller.opm_nidaq, OPMNIDAQ)
        assert controller.opm_picard_shutter is PicardShutter.instance()

        # The starting correction also applies to the mirror immediately.
        settings = controller.opm_settings_widget
        settings.cmbx_ao_starting_correction.setCurrentText("factory flat")
        assert controller.opm_ao_mirror._reference_state == "factory_flat"
        settings.cmbx_ao_sequential_correction.setCurrentText("previous AO result")
        assert controller.opm_ao_mirror._reference_state == "factory_flat"

        grid = controller.mda_widget.grid_plan
        controller.mda_widget.tab_wdg.setChecked(grid, True)
        grid.setMode("bounds")
        bounds = grid._core_xy_bounds
        demo_core.setXYPosition(10.0, 20.0)
        demo_core.waitForDevice(demo_core.getXYStageDevice())
        bounds.btn_top.click()
        bounds.btn_left.click()
        assert bounds.top.value() == pytest.approx(10.0, abs=0.02)
        assert bounds.left.value() == pytest.approx(20.0, abs=0.02)

        shutter_button = controller.opm_settings_widget.picard_shutter_button
        assert controller.opm_picard_shutter.state == "Closed"
        assert not shutter_button.isChecked()

        qtbot.mouseClick(shutter_button, Qt.MouseButton.LeftButton)

        assert controller.opm_picard_shutter.state == "Open"
        assert shutter_button.isChecked()
        assert "OPEN" in shutter_button.text()

        controller.opm_picard_shutter.closeShutter()
        qtbot.waitUntil(lambda: not shutter_button.isChecked())
        assert "CLOSED" in shutter_button.text()
    finally:
        window.close()


def test_core_cleanup_finishes_widget_deletion_before_disconnecting(
    qtbot, demo_core, request
):
    """Discard a queued preset refresh when the test's closed widget is deleted."""
    camera = demo_core.getCameraDevice()
    demo_core.defineConfig("Cleanup", "first", camera, "Exposure", "10")
    demo_core.defineConfig("Cleanup", "second", camera, "Exposure", "20")
    widget = GroupPresetTableWidget(mmcore=demo_core)
    # Retain the closed widget until Qt delivers its deferred deletion.
    keep_alive = [widget]
    widget.destroyed.connect(lambda: keep_alive.clear())

    def queue_refresh():
        widget.close()
        widget.deleteLater()
        QTimer.singleShot(0, widget._populate_table)

    request.addfinalizer(queue_refresh)


@pytest.mark.parametrize("replace_engine", [False, True])
def test_window_close_releases_application_owned_resources(
    demo_core,
    workspace_tmp_path,
    qtbot,
    offline_icons,
    opm_config_factory,
    replace_engine,
) -> None:
    """Close writers, scratch data, and external hardware before hiding the GUI."""
    expected_engine = demo_core.mda.engine
    config_path = opm_config_factory.write(
        opm_config_factory(
            mode="projection",
            updates={
                "OPM": {
                    "stage_explorer_scratch_dir": str(
                        workspace_tmp_path / "shutdown_scratch"
                    )
                }
            },
        ),
        workspace_tmp_path / "opm_shutdown.json",
    )
    with pytest.warns(RuntimeWarning, match="not MMQApplication"):
        window = launch_opm_app(
            config_path=config_path,
            mm_config=False,
            mmcore=demo_core,
            exec_app=False,
            simulate_hardware=True,
        )
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: window.opm_controller.bootstrap_complete, timeout=5000)
    controller = window.opm_controller
    if replace_engine:
        expected_engine = MDAEngine(demo_core)
        demo_core.register_mda_engine(expected_engine)
    scratch = _stage_explorer_scratch_output(controller)
    scratch_path = Path(scratch.root_path)
    scratch_temp = controller._stage_explorer_scratch_dirs[-1]

    shutter = controller.opm_picard_shutter
    mirror = controller.opm_ao_mirror
    with (
        patch.object(
            controller.opm_nidaq,
            "reset_outputs",
            wraps=controller.opm_nidaq.reset_outputs,
        ) as reset_daq,
        patch.object(shutter, "shutDown", wraps=shutter.shutDown) as close_shutter,
        patch.object(mirror, "disconnect", wraps=mirror.disconnect) as close_mirror,
        patch.object(
            scratch_temp,
            "cleanup",
            wraps=scratch_temp.cleanup,
        ) as cleanup_scratch,
    ):
        assert window.close()

    assert controller._shutdown_complete
    assert demo_core.mda.engine is expected_engine
    assert not controller._stage_explorer_scratch_dirs
    assert scratch_path.parent.name == "shutdown_scratch"
    cleanup_scratch.assert_called_once_with()
    reset_daq.assert_called_once_with()
    close_shutter.assert_called_once_with()
    close_mirror.assert_called_once_with()

    # A repeated fallback shutdown must not touch released hardware again.
    controller.shutdown()
    reset_daq.assert_called_once_with()
    close_shutter.assert_called_once_with()
    close_mirror.assert_called_once_with()


def test_window_close_waits_for_active_mda_thread(
    demo_core, workspace_tmp_path, qtbot, offline_icons, opm_config_factory
) -> None:
    """Keep the GUI open until a requested acquisition cancellation completes."""
    config_path = opm_config_factory.write(
        opm_config_factory(mode="projection"),
        workspace_tmp_path / "opm_shutdown_wait.json",
    )
    with pytest.warns(RuntimeWarning, match="not MMQApplication"):
        window = launch_opm_app(
            config_path=config_path,
            mm_config=False,
            mmcore=demo_core,
            exec_app=False,
            simulate_hardware=True,
        )
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: window.opm_controller.bootstrap_complete, timeout=5000)
    controller = window.opm_controller
    mda_thread = MagicMock()
    mda_thread.is_alive.return_value = True
    controller._opm_mda_thread = mda_thread

    with patch.object(
        controller.opm_engine,
        "request_safe_stop",
        wraps=controller.opm_engine.request_safe_stop,
    ) as request_stop:
        assert not window.close()

    assert not controller._shutdown_complete
    assert controller._shutdown_poll_timer.isActive()
    request_stop.assert_called_once_with()

    mda_thread.is_alive.return_value = False
    controller._continue_shutdown()
    QApplication.instance().processEvents()

    assert controller._shutdown_complete
    assert not controller._shutdown_poll_timer.isActive()
    assert not window.isVisible()


@pytest.mark.parametrize(
    "with_coverslip",
    (False, True),
    ids=("without-coverslip", "with-coverslip"),
)
@pytest.mark.parametrize("polygon", [False, True], ids=["rectangle", "polygon"])
@pytest.mark.parametrize(
    "live_mode,tiled",
    [
        (None, False),
        ("0-Standard", False),
        ("0-Standard", True),
        ("1-Projection", False),
        ("1-Projection", True),
    ],
    ids=[
        "demo",
        "standard-single",
        "standard-tiled",
        "projection-single",
        "projection-tiled",
    ],
)
def test_stage_explorer_export_activates_unambiguous_mda_positions(
    demo_core,
    workspace_tmp_path,
    qtbot,
    offline_icons,
    opm_config_factory,
    with_coverslip,
    polygon,
    live_mode,
    tiled,
) -> None:
    """Export a real Stage Explorer ROI with and without a fitted plane."""
    if live_mode is not None:
        load_demo_live_controls(demo_core, live_mode, projection_rows=32)
        demo_core.setConfig("Camera-CropY", "16-px")
    config_path = opm_config_factory.write(
        opm_config_factory(mode="projection"),
        workspace_tmp_path / "opm_explorer.json",
    )
    with pytest.warns(RuntimeWarning, match="not MMQApplication"):
        window = launch_opm_app(
            config_path=config_path,
            mm_config=False,
            mmcore=demo_core,
            exec_app=False,
            simulate_hardware=True,
        )
    qtbot.addWidget(window)

    try:
        qtbot.waitUntil(lambda: window.opm_controller.bootstrap_complete, timeout=5000)
        controller = window.opm_controller
        explorer = window.get_widget(WidgetAction.STAGE_EXPLORER)
        controller._configure_stage_explorer()
        pixel_size_um = demo_core.getPixelSizeUm()
        demo_core.setPixelSizeAffine(
            demo_core.getCurrentPixelSizeConfig(),
            (0.0, -pixel_size_um, 0.0, pixel_size_um, 0.0, 0.0),
        )
        explorer._on_pixel_size_affine_changed()
        assert list(explorer._affine_state.system_affine[:2, :2].flat) == pytest.approx(
            [
                0.0,
                -pixel_size_um,
                pixel_size_um,
                0.0,
            ]
        )
        assert explorer._fov_w_h() == pytest.approx(
            (
                demo_core.getImageHeight() * pixel_size_um,
                demo_core.getImageWidth() * pixel_size_um,
            )
        )
        assert explorer.roi_manager._fov_size == pytest.approx(explorer._fov_w_h())
        if live_mode is not None:
            assert demo_core.getImageHeight() == (
                16 if live_mode == "0-Standard" else 32
            )

        fov_width, fov_height = explorer._fov_w_h()
        width = 1.4 * fov_width if tiled else 10.0
        height = 1.4 * fov_height if tiled else 5.0
        roi = RectangleROI(
            (100.0, 200.0),
            (100.0 + width, 200.0 + height),
            text="sample",
            fov_size=explorer._fov_w_h(),
        )
        if polygon:
            roi = ROI(
                vertices=[
                    (100, 200),
                    (100 + width, 200),
                    (100 + width, 200 + 0.4 * height),
                    (100 + 0.4 * width, 200 + 0.4 * height),
                    (100 + 0.4 * width, 200 + height),
                    (100, 200 + height),
                ],
                text="sample",
                fov_size=explorer._fov_w_h(),
            )
        plane = CoverslipPlane(100.0, 200.0, 7.0, 0.01, -0.02)
        explorer.roi_manager.add_roi(roi)
        if with_coverslip:
            explorer.roi_manager.select_roi(roi)
            if "OPM-live-mode" not in set(demo_core.getAvailableConfigGroups()):
                demo_core.defineConfigGroup("OPM-live-mode")
                demo_core.defineConfig("OPM-live-mode", "Standard")
                demo_core.defineConfig("OPM-live-mode", "Projection")
            previous_preset = "Standard" if live_mode == "0-Standard" else "Projection"
            demo_core.setConfig("OPM-live-mode", previous_preset)
            calibration_points = (
                (101.0, 201.0, 6.99),
                (109.0, 201.0, 7.07),
                (101.0, 204.0, 6.93),
            )
            _start_coverslip_calibration(explorer)
            for x_um, y_um, z_um in calibration_points:
                demo_core.setXYPosition(x_um, y_um)
                demo_core.setZPosition(z_um)
                demo_core.waitForSystem()
                _add_coverslip_focus_point(explorer)
            _fit_coverslip_calibration(explorer)
            assert demo_core.getCurrentConfig("OPM-live-mode") == previous_preset
            plane = _coverslip_planes_by_roi(explorer)[roi]
            assert plane.slope_x == pytest.approx(0.01, abs=2e-5)
            assert plane.slope_y == pytest.approx(-0.02, abs=2e-5)

            calibration_button = next(
                explorer.toolBar().widgetForAction(action)
                for action in explorer.toolBar().actions()
                if action.text() == "Coverslip"
            )
            clear = next(
                action
                for action in calibration_button.menu().actions()
                if action.text() == "Clear selected ROI plane"
            )
            clear.trigger()
            assert roi not in _coverslip_planes_by_roi(explorer)
            assert explorer._opm_coverslip_points == []
            _coverslip_planes_by_roi(explorer)[roi] = plane

        mda_widget = controller.mda_widget
        mda_widget.tab_wdg.setChecked(mda_widget.grid_plan, True)

        export_stage_explorer_positions(explorer, qtbot)

        assert mda_widget.tab_wdg.isChecked(mda_widget.stage_positions)
        assert not mda_widget.tab_wdg.isChecked(mda_widget.grid_plan)
        positions_path = workspace_tmp_path / f"positions-{with_coverslip}.json"
        mda_widget.stage_positions.save(positions_path)
        mda_widget.stage_positions.setValue(())
        mda_widget.stage_positions.load(positions_path)
        exported = mda_widget.value().stage_positions
        assert len(exported) == 1
        assert exported[0].name.startswith("sample_")
        assert exported[0].sequence is not None
        region = exported[0].sequence.grid_plan
        assert region is not None
        assert (region.fov_width, region.fov_height) == pytest.approx(
            explorer._fov_w_h()
        )
        if polygon:
            assert isinstance(region, GridFromPolygon)
            assert region.vertices == [tuple(vertex) for vertex in roi.vertices]
        else:
            assert region.left == pytest.approx(100.0)
            assert region.right == pytest.approx(100.0 + width)
            assert region.top == pytest.approx(200.0)
            assert region.bottom == pytest.approx(200.0 + height)
        nested_metadata = dict(exported[0].sequence.metadata or {})
        if with_coverslip:
            assert (
                CoverslipPlane.from_metadata(nested_metadata[COVERSLIP_METADATA_KEY])
                == plane
            )
        else:
            assert COVERSLIP_METADATA_KEY not in nested_metadata

        # Send the exact MDAWidget value produced by the real export connection
        # through every requested OPM planner.  This guards the integration seam
        # separately from each mode's component-level coordinate assertions.
        exported_sequence = mda_widget.value()
        if polygon:
            settings = controller.opm_settings_widget
            settings.cmbx_ao_mode.setCurrentText("grid at start")
            settings.spbx_num_scan_positions.setValue(3)
            settings.spbx_num_tile_positions.setValue(2)
        for mode in ("projection", "mirror", "stage"):
            controller.config["acq_config"]["opm_mode"] = mode
            events, handler = OPMEventBuilder(
                controller.mmc, controller.config, exported_sequence
            ).build(
                workspace_tmp_path / f"{mode}-explorer.ome.zarr",
                mode=mode,
            )
            assert events
            assert handler is not None
            assert handler._index_sizes["p"] >= 1
            if polygon:
                (grid,) = [
                    e.action.data["AO"]
                    for e in events
                    if getattr(e.action, "name", None) == ACTION_AO_GRID
                    and not e.action.data["AO"]["apply_ao_map"]
                ]
                assert len(grid["ao_stage_positions"]) == 6
                assert all(
                    region.poly.contains(Point(p.get("lab_scan_um", p["x"]), p["y"]))
                    for p in grid["ao_stage_positions"]
                )
            if with_coverslip:
                image_events = [
                    event
                    for event in events
                    if "DAQ" in event.metadata and "Stage" in event.metadata
                ]
                assert image_events
                for event in image_events:
                    if mode == "stage" and event.index.get("z", 0) != 0:
                        # ASI advances physical X during the hardware sequence;
                        # the Z correction is applied at each software boundary.
                        continue
                    stage = event.metadata["Stage"]
                    assert stage["z_pos"] == pytest.approx(
                        plane.z_at(stage["x_pos"], stage["y_pos"]),
                        abs=0.01,
                    )
            handler.close()

        explorer._send_mode_group.actions()[1].setChecked(True)
        expected_xy = [(pos.x, pos.y) for pos in region] if tiled else [(105.0, 202.5)]
        assert (len(expected_xy) > 1) is tiled
        export_stage_explorer_positions(explorer, qtbot, "Cancel")
        assert mda_widget.value().stage_positions[0].sequence is not None
        export_stage_explorer_positions(explorer, qtbot, "Add")
        assert len(mda_widget.value().stage_positions) == 1 + len(expected_xy)
        with qtbot.waitSignal(explorer.sendToMDARequested) as exported_literals:
            export_stage_explorer_positions(explorer, qtbot)

        raw_positions, replacing = exported_literals.args
        assert replacing
        assert all(position.sequence is None for position in raw_positions)
        np.testing.assert_allclose(
            [(position.x, position.y) for position in raw_positions], expected_xy
        )
        if with_coverslip:
            assert [position.z for position in raw_positions] == pytest.approx(
                [plane.z_at(x, y) for x, y in expected_xy]
            )

        # The upstream PositionTable displays and stores coordinates to 0.01 um.
        literal_positions = mda_widget.value().stage_positions
        assert all(position.sequence is None for position in literal_positions)
        np.testing.assert_allclose(
            [(position.x, position.y) for position in literal_positions],
            np.round(expected_xy, 2),
        )
        np.testing.assert_allclose(
            [position.z for position in literal_positions],
            np.round([position.z for position in raw_positions], 2),
        )
    finally:
        window.close()


def test_stage_explorer_uses_mirror_footprint_only_while_acquiring(
    demo_core, workspace_tmp_path, qtbot, offline_icons, opm_config_factory
) -> None:
    """Keep preview cells camera-sized until a mirror acquisition starts."""
    config = opm_config_factory(
        mode="mirror",
        camera_shape=(64, 32),
        scan_range_um=4.0,
    )
    config_path = opm_config_factory.write(
        config,
        workspace_tmp_path / "opm_explorer_mirror_footprint.json",
    )
    with pytest.warns(RuntimeWarning, match="not MMQApplication"):
        window = launch_opm_app(
            config_path=config_path,
            mm_config=False,
            mmcore=demo_core,
            exec_app=False,
            simulate_hardware=True,
        )
    qtbot.addWidget(window)

    try:
        qtbot.waitUntil(lambda: window.opm_controller.bootstrap_complete, timeout=5000)
        controller = window.opm_controller
        explorer = window.get_widget(WidgetAction.STAGE_EXPLORER)
        controller._configure_stage_explorer()
        pixel_size_um = demo_core.getPixelSizeUm()
        demo_core.setPixelSizeAffine(
            demo_core.getCurrentPixelSizeConfig(),
            (0.0, -pixel_size_um, 0.0, pixel_size_um, 0.0, 0.0),
        )
        explorer._on_pixel_size_affine_changed()
        roi = RectangleROI(
            (0.0, 0.0),
            (20.0, 20.0),
            fov_size=explorer.roi_manager._fov_size,
        )
        explorer.roi_manager.add_roi(roi)

        # Projection changes the camera height after Explorer integration.
        # Both existing cells and the marker must follow the native ROI signal.
        for projection_height in (16, 32):
            demo_core.setROI(0, 0, 64, projection_height)
            expected_footprint = (
                projection_height * pixel_size_um,
                64 * pixel_size_um,
            )
            assert explorer.roi_manager._fov_size == pytest.approx(expected_footprint)
            assert roi.fov_size == pytest.approx(expected_footprint)
            marker = explorer._stage_pos_marker
            assert marker is not None
            marker_world_size = np.abs(
                explorer._affine_state.system_affine[:2, :2]
            ) @ np.asarray((marker._rect.width, marker._rect.height))
            assert marker_world_size == pytest.approx(expected_footprint)

        camera_footprint = explorer._fov_w_h()
        preview_overlap, _mode = explorer._toolbar.scan_menu.value()
        assert explorer.roi_manager._fov_size == pytest.approx(camera_footprint)
        assert roi.fov_size == pytest.approx(camera_footprint)
        assert explorer.roi_manager.scan_overlap == pytest.approx(preview_overlap)

        controller._opm_acquisition_active = True
        controller._opm_scan_footprint_active = False
        controller.data_handler = MagicMock()
        controller.data_handler.get_preview_state.return_value = (0, {})
        controller.sync_stage_explorer_acquisition_footprint()
        assert explorer.roi_manager._fov_size == pytest.approx(camera_footprint)
        assert roi.fov_size == pytest.approx(camera_footprint)

        controller.data_handler.get_preview_state.return_value = (1, {})
        controller.sync_stage_explorer_acquisition_footprint()
        mirror_footprint = (4.0, 64 * pixel_size_um)
        assert explorer.roi_manager._fov_size == pytest.approx(mirror_footprint)
        assert roi.fov_size == pytest.approx(mirror_footprint)
        assert explorer.roi_manager.scan_overlap == pytest.approx((15.0, 20.0))
        marker = explorer._stage_pos_marker
        assert marker is not None
        marker_local_size = np.asarray(
            (marker._rect.width, marker._rect.height), dtype=float
        )
        marker_world_size = (
            np.abs(explorer._affine_state.system_affine[:2, :2]) @ marker_local_size
        )
        assert marker_world_size == pytest.approx(mirror_footprint)

        controller._opm_acquisition_active = False
        controller._opm_scan_footprint_active = False
        controller.refresh_stage_explorer_footprint()
        assert explorer.roi_manager._fov_size == pytest.approx(camera_footprint)
        assert roi.fov_size == pytest.approx(camera_footprint)
        restored_marker_size = np.asarray(
            (marker._rect.width, marker._rect.height), dtype=float
        )
        restored_marker_world_size = (
            np.abs(explorer._affine_state.system_affine[:2, :2]) @ restored_marker_size
        )
        assert restored_marker_world_size == pytest.approx(camera_footprint)

        # Clearing the mirror override must also restore automatic ROI updates.
        demo_core.setROI(0, 0, 64, 16)
        restored_projection_footprint = (16 * pixel_size_um, 64 * pixel_size_um)
        assert explorer.roi_manager._fov_size == pytest.approx(
            restored_projection_footprint
        )
        assert roi.fov_size == pytest.approx(restored_projection_footprint)

        for mode in ("projection", "stage"):
            config["acq_config"]["opm_mode"] = mode
            controller._opm_acquisition_active = True
            controller._opm_scan_footprint_active = True
            controller.update_config_snapshot(config)
            assert explorer.roi_manager._fov_size == pytest.approx(explorer._fov_w_h())
            assert roi.fov_size == pytest.approx(explorer._fov_w_h())
        controller._opm_acquisition_active = False
        controller._opm_scan_footprint_active = False
    finally:
        window.close()


@pytest.mark.parametrize("polygon", [False, True], ids=["rectangle", "polygon"])
@pytest.mark.parametrize(
    "live_mode,tiled",
    [
        ("0-Standard", False),
        ("0-Standard", True),
        ("1-Projection", False),
        ("1-Projection", True),
    ],
    ids=["standard-single", "standard-tiled", "projection-single", "projection-tiled"],
)
@pytest.mark.parametrize(
    "preset,lines",
    [
        ("FITC", [1]),
        ("488 + 637", [1, 3]),
        ("561 + 637", [2, 3]),
        ("488 + 561", [1, 2]),
    ],
)
def test_stage_explorer_selected_roi_uses_current_mm_channel_preset(
    demo_core,
    workspace_tmp_path,
    qtbot,
    opm_config_factory,
    camera_frame_recorder,
    polygon,
    preset,
    lines,
    live_mode,
    tiled,
    mock_app,
    mock_microscope,
    monkeypatch,
) -> None:
    """Run an unsaved native preview with the current MM channel preset."""
    preview_config = opm_config_factory(
        mode="projection",
        active_channels=(0, 2),
        channel_powers=(13.0, 37.0),
        channel_exposures_ms=(5.0, 9.0),
        updates={
            "OPM": {
                "stage_explorer_scratch_dir": str(
                    workspace_tmp_path / "stage_explorer_scratch"
                )
            }
        },
    )
    load_demo_live_controls(demo_core, live_mode, projection_rows=32)
    demo_core.setConfig("Camera-CropY", "16-px")
    demo_core.setExposure(150)
    controller, _ = mock_app(preview_config, "opm_explorer_scan.json")
    window = controller.win
    devices = mock_microscope(controller)
    for channel, power in ((1, 25), (2, 32), (3, 35)):
        demo_core.setProperty(*devices.laser_keys[channel], power)
    started_events = []
    demo_core.mda.events.eventStarted.connect(started_events.append)

    try:
        table = window.get_widget(WidgetAction.CONFIG_GROUPS).table_wdg
        (item,) = table.findItems("Channel", Qt.MatchFlag.MatchExactly)
        table.cellWidget(item.row(), 1).setValue(preset)
        # Match OPM_mmgr.cfg: Channel is a normal Config Groups entry but is not
        # necessarily designated as MMCore's special channel group.
        demo_core.setChannelGroup("")
        window.get_action(WidgetAction.STAGE_EXPLORER).trigger()
        explorer = window.get_widget(WidgetAction.STAGE_EXPLORER)
        qtbot.waitUntil(lambda: explorer._scan_handler is not None)
        fov_width, fov_height = explorer._fov_w_h()
        assert demo_core.getImageHeight() == (16 if live_mode == "0-Standard" else 32)
        assert (fov_width, fov_height) == pytest.approx(explorer.camera_fov_size_um())
        width = 1.4 * fov_width if tiled else 10.0
        height = 1.4 * fov_height if tiled else 5.0
        roi = RectangleROI(
            (100.0, 200.0),
            (100.0 + width, 200.0 + height),
            text="direct_scan",
            fov_size=(fov_width, fov_height),
        )
        if polygon:
            roi = ROI(
                vertices=[
                    (100, 200),
                    (100 + width, 200),
                    (100 + width, 200 + 0.4 * height),
                    (100 + 0.4 * width, 200 + 0.4 * height),
                    (100 + 0.4 * width, 200 + height),
                    (100, 200 + height),
                ],
                text="direct_scan",
                fov_size=(fov_width, fov_height),
            )
        explorer.roi_manager.add_roi(roi)
        explorer.roi_manager.select_roi(roi)

        explorer.poll_stage_position = True
        poll_action = explorer.toolBar().poll_stage_action

        controller = window.opm_controller
        with (
            patch.object(
                controller,
                "prepare_stage_explorer_preview",
                wraps=controller.prepare_stage_explorer_preview,
            ) as prepare,
            wait_for_acquisition(controller, qtbot, timeout=10000),
            hold_exposure(devices, monkeypatch) as exposing,
        ):
            with qtbot.waitSignal(
                demo_core.mda.events.sequenceStarted, timeout=5000
            ) as started:
                explorer.toolBar().scan_action.trigger()
            # Observe Qt controls during a camera exposure, not after a
            # queued sequenceStarted signal for an already-finished scan.
            qtbot.waitUntil(exposing.is_set, timeout=5000)
            assert demo_core.mda.is_running()
            assert not explorer.poll_stage_position and not poll_action.isEnabled()

        prepare.assert_called_once_with()
        assert explorer.poll_stage_position and poll_action.isEnabled()
        assert camera_frame_recorder.frames
        assert all("g" in event.index for event in camera_frame_recorder.events)
        assert all(event.channel is None for event in camera_frame_recorder.events)
        assert all(event.exposure is None for event in camera_frame_recorder.events)
        qtbot.waitUntil(
            lambda: len(devices.frames) == len(camera_frame_recorder.events)
        )
        assert all(
            list(np.flatnonzero(frame.clock.rising)) == lines
            for frame in devices.frames
        )
        is_projection = live_mode == "1-Projection"
        expected_galvo_samples = 1500 if is_projection else 1
        assert all(frame.exposure_ms == 150 for frame in devices.frames)
        assert all(
            len(frame.clock.galvos) == expected_galvo_samples
            for frame in devices.frames
        )
        if not is_projection:
            for frame in devices.frames:
                np.testing.assert_allclose(
                    frame.clock.galvos, devices.galvo_neutral[None]
                )
        grid = started.args[0].stage_positions[0].sequence.grid_plan
        expected_xy = [(position.x, position.y) for position in grid]
        np.testing.assert_allclose(
            [frame.xyz_um[:2] for frame in devices.frames], expected_xy, atol=0.1
        )
        assert (len(devices.frames) > 1) is tiled
        for frame in devices.frames:
            np.testing.assert_array_equal(frame.powers, [0, 25, 32, 35, 0])
        actions = [getattr(event.action, "name", None) for event in started_events]
        assert ACTION_DAQ not in actions
        assert ACTION_STAGE_MOVE not in actions
        assert explorer.blending_enabled is True
        assert len(explorer._mosaic_renderer._mosaic._tiles) > 0
        assert (
            controller.config["acq_config"]["DAQ"]
            == preview_config["acq_config"]["DAQ"]
        )
        assert len(controller._stage_explorer_scratch_dirs) == 1
        scratch_path = Path(controller._stage_explorer_scratch_dirs[0].name)
        assert scratch_path.parent == workspace_tmp_path / "stage_explorer_scratch"
        assert (scratch_path / "manifest.json").is_file()
    finally:
        demo_core.mda.events.eventStarted.disconnect(started_events.append)
        window.close()


def test_stage_explorer_scratch_output_uses_unique_configured_child(
    workspace_tmp_path,
) -> None:
    """Never use the configured scratch parent itself as an overwrite target."""
    scratch_parent = workspace_tmp_path / "explorer_data"
    controller = SimpleNamespace(
        config={"OPM": {"stage_explorer_scratch_dir": str(scratch_parent)}},
        _stage_explorer_scratch_dirs=[],
    )

    first = _stage_explorer_scratch_output(controller)
    second = _stage_explorer_scratch_output(controller)

    try:
        first_path = Path(first.root_path)
        second_path = Path(second.root_path)
        assert first.format.name == "scratch"
        assert first.overwrite
        assert first_path.parent == scratch_parent
        assert second_path.parent == scratch_parent
        assert first_path != second_path
        assert first_path.is_dir()
        assert second_path.is_dir()
    finally:
        for scratch_dir in controller._stage_explorer_scratch_dirs:
            scratch_dir.cleanup()


def test_stage_explorer_preview_uses_four_times_y_speed_for_both_axes() -> None:
    """Use the Y point-move speed for both axes during an ROI preview."""
    mmc = MagicMock()
    mmc.getXYStageDevice.return_value = "XYStage"
    mmc.hasProperty.return_value = True
    mmc.hasPropertyLimits.return_value = False
    mmc.getAllowedPropertyValues.return_value = ()
    mmc.getProperty.side_effect = lambda _device, prop: {
        "MotorSpeedX-S(mm/s)": "0.05",
        "MotorSpeedY-S(mm/s)": "0.08",
    }[prop]
    accelerated = _stage_explorer_accelerated_speeds(mmc)

    assert accelerated == pytest.approx(
        {
            "move_speed_x_mm_s": 0.32,
            "move_speed_y_mm_s": 0.32,
        }
    )
    mmc.setProperty.assert_called_once_with("XYStage", "MotorSpeedX-S(mm/s)", 0.08)


def test_stage_explorer_preview_caps_speed_at_adapter_limit() -> None:
    """Publish hardware-valid accelerated speeds in preview metadata."""
    mmc = MagicMock()
    mmc.getXYStageDevice.return_value = "XYStage"
    mmc.hasProperty.return_value = True
    mmc.getProperty.side_effect = lambda _device, prop: {
        "MotorSpeedX-S(mm/s)": "1.2864",
        "MotorSpeedY-S(mm/s)": "1.2864",
    }[prop]
    mmc.hasPropertyLimits.return_value = True
    mmc.getPropertyLowerLimit.return_value = 0.001
    mmc.getPropertyUpperLimit.return_value = 1.2864
    mmc.getAllowedPropertyValues.return_value = ()

    accelerated = _stage_explorer_accelerated_speeds(mmc)

    assert accelerated == pytest.approx(
        {
            "move_speed_x_mm_s": 1.2864,
            "move_speed_y_mm_s": 1.2864,
        }
    )


def test_stage_explorer_speed_property_failure_does_not_disable_interaction() -> None:
    """Keep Explorer connections alive when ASI speed setup is unavailable."""
    controller = SimpleNamespace(
        warning=MagicMock(),
        mmc=MagicMock(),
        _stage_explorer_polling_was_enabled=None,
        _opm_acquisition_active=False,
        prepare_stage_explorer_preview=MagicMock(),
        opm_nidaq=SimpleNamespace(reset_outputs=MagicMock()),
    )
    controller.mmc.isSequenceRunning.return_value = False
    controller.mmc.mda.is_running.return_value = False
    stage_explorer = SimpleNamespace(
        window=MagicMock(return_value=SimpleNamespace(opm_controller=controller)),
        sendToMDARequested=MagicMock(),
        _send_to_mda_action=MagicMock(),
        _on_send_to_mda=MagicMock(),
        set_scan_handler=MagicMock(),
        set_snap_lifecycle=MagicMock(),
        set_roi_position_transform=MagicMock(),
        interactionError=MagicMock(),
        mda_frame_updates_enabled=True,
        blending_enabled=False,
    )
    mda_widget = MagicMock()

    with (
        patch(
            "opm_v2._app._equalize_stage_explorer_xy_speed",
            side_effect=RuntimeError("ASI property unavailable"),
        ),
        patch("opm_v2._app._install_stage_explorer_coverslip_controls"),
        patch("opm_v2._app._refresh_stage_explorer_display_footprint"),
    ):
        _connect_stage_explorer_to_mda(stage_explorer, mda_widget)

    controller.warning.assert_called_once()
    stage_explorer.sendToMDARequested.connect.assert_called_once()
    stage_explorer.set_scan_handler.assert_called_once()
    stage_explorer.set_snap_lifecycle.assert_called_once()
    assert stage_explorer.blending_enabled is True


@pytest.mark.parametrize(
    "live_mode,scan_type", [("0-Standard", "2d"), ("1-Projection", "projection")]
)
def test_stage_explorer_canvas_double_click_moves_and_snaps_demo_hardware(
    demo_core,
    workspace_tmp_path,
    qtbot,
    opm_config_factory,
    mock_app,
    mock_microscope,
    live_mode,
    scan_type,
) -> None:
    """Exercise the real canvas signal through async stage motion and snap."""
    load_demo_live_controls(demo_core, live_mode)
    demo_core.setExposure(150)
    controller, _ = mock_app(
        opm_config_factory(mode="projection"), "opm_double_click.json"
    )
    window = controller.win
    devices = mock_microscope(controller)
    demo_core.setProperty(*devices.laser_keys[1], 25)

    try:
        explorer = window.get_widget(WidgetAction.STAGE_EXPLORER)
        window.opm_controller._configure_stage_explorer()
        explorer.show()
        qtbot.waitExposed(explorer)
        controller = window.opm_controller
        assert explorer._opm_integration_configured
        assert not hasattr(explorer, "_opm_original_on_mouse_double_click")
        assert explorer._opm_controller is controller
        assert explorer.snap_on_double_click is True
        assert explorer.roi_manager.mode != "create-poly"
        assert not demo_core.isSequenceRunning()
        target_xy = (25.0, 15.0)
        canvas_xy = explorer._stage_viewer.world_to_canvas(target_xy)

        with (
            patch.object(
                controller,
                "prepare_stage_explorer_preview",
                wraps=controller.prepare_stage_explorer_preview,
            ) as prepare_preview,
            patch.object(
                controller.opm_nidaq,
                "start_waveform_playback",
                wraps=controller.opm_nidaq.start_waveform_playback,
            ) as start_preview,
            qtbot.waitSignal(demo_core.events.imageSnapped, timeout=5000),
        ):
            explorer._stage_viewer.canvas.events.mouse_double_click(
                pos=canvas_xy,
                button=1,
            )
            prepare_preview.assert_called_once_with()

        qtbot.waitUntil(
            lambda: len(explorer._mosaic_renderer._mosaic._tiles) == 1, timeout=2000
        )
        start_preview.assert_called_once_with()
        assert explorer.blending_enabled is True
        assert controller.opm_nidaq.scan_type == scan_type
        assert demo_core.getXYPosition() == pytest.approx(target_xy, abs=0.1)
        assert explorer._stage_controller.snap_on_finish is False
        assert not controller.opm_nidaq.running()
        assert not controller.opm_nidaq.programmed()
        assert devices.measurements
        snap = devices.measurements[-1]
        assert snap.clocked and list(np.flatnonzero(snap.clock.rising)) == [1]
        assert snap.powers[1] == 25
        assert snap.xyz_um[:2] == pytest.approx(target_xy, abs=0.1)
    finally:
        window.close()


@pytest.mark.parametrize("live_mode", ["0-Standard", "1-Projection"])
@pytest.mark.parametrize(
    "field,value,offset",
    [
        ("center_x", 144, (16, 0, 0, 0)),
        ("center_y", 144, (0, 16, 0, 0)),
        ("crop_x", 48, (8, 0, -16, 0)),
    ],
)
def test_live_preview_updates_roi_center_and_width_without_height_change(
    demo_core, opm_config_factory, live_mode, field, value, offset, app_controller
):
    """Read back the native camera ROI after a change at constant crop height."""

    load_demo_live_controls(demo_core, live_mode)

    controller = app_controller
    controller.config["acq_config"]["camera_roi"].update(
        center_x=128, center_y=128, crop_x=64, crop_y=32
    )
    controller.mmc = demo_core
    controller.opm_nidaq = OPMNIDAQ(simulate=True)
    controller.debug = MagicMock()
    controller.warning = MagicMock()
    controller._update_live_state_once()
    before = demo_core.getROI()

    controller.config["acq_config"]["camera_roi"][field] = value
    controller._update_live_state_once()

    expected = tuple(a + b for a, b in zip(before, offset, strict=True))
    assert tuple(demo_core.getROI()) == expected
    assert expected[-1] == before[-1]


def test_projection_settings_identify_stage_explorer_blending_session() -> None:
    """Keep one mosaic only while projection and camera settings are compatible."""
    mmc = MagicMock()
    mmc.getAvailableConfigGroups.return_value = ("Channel",)
    mmc.getChannelGroup.return_value = "Channel"
    mmc.getCurrentConfig.return_value = "FITC"
    mmc.getCameraDevice.return_value = "Camera"
    mmc.getROI.return_value = (0, 0, 1900, 128)
    mmc.getImageWidth.return_value = 1900
    mmc.getImageHeight.return_value = 128
    mmc.getPixelSizeUm.return_value = 0.115
    mmc.getPixelSizeAffine.return_value = (1, 0, 0, 0, 1, 0)
    daq = SimpleNamespace(
        scan_type="projection",
        channel_states=[False, True, False, False, False],
        exposure_ms=5.0,
        image_mirror_range_um=100.0,
    )
    controller = SimpleNamespace(
        mmc=mmc,
        opm_nidaq=daq,
        prepare_stage_explorer_preview=MagicMock(),
        _opm_scan_footprint_active=False,
        config={"acq_config": {"opm_mode": "projection"}},
    )
    explorer = SimpleNamespace(
        _opm_controller=controller,
        camera_fov_size_um=MagicMock(return_value=(218.5, 14.72)),
        begin_blending_session=MagicMock(),
    )

    _prepare_stage_explorer_blended_preview(explorer)
    first_key = explorer.begin_blending_session.call_args.args[0]
    daq.exposure_ms = 7.5
    _prepare_stage_explorer_blended_preview(explorer)
    second_key = explorer.begin_blending_session.call_args.args[0]

    assert first_key != second_key
    assert controller.prepare_stage_explorer_preview.call_count == 2


def test_user_live_request_programs_and_starts_preview_daq(
    demo_core, mock_app, mock_microscope, opm_config_factory
) -> None:
    """Exercise the production preview callback and its actual SDK outputs."""
    load_demo_live_controls(demo_core)
    demo_core.setExposure(150)
    controller, _ = mock_app(opm_config_factory(mode="projection"))
    devices = mock_microscope(controller)
    daq = devices.daq
    controller.setup_preview_mode_callback()

    assert daq.programmed()
    assert daq.running()
    assert daq.channel_states == [False, True, False, False, False]
    clock = devices.drivers.daq.expose(demo_core.getExposure())
    assert list(np.flatnonzero(clock.rising)) == [1]
    assert not clock.falling.any()


def test_live_preview_avoids_reentrant_qt_event_processing() -> None:
    """Let Qt return from each live-frame timer callback before repainting."""
    preview = SimpleNamespace(process_events_on_update=True)

    _configure_live_preview(SimpleNamespace(widget=lambda: preview))

    assert preview.process_events_on_update is False


def test_live_preview_tick_terminates_while_camera_keeps_refilling() -> None:
    """Never wait for a fast 128-row camera buffer to become empty."""
    core = MagicMock()
    core.getRemainingImageCount.return_value = 10_000
    core.popNextImage.side_effect = range(MAX_LIVE_FRAMES_PER_TICK)
    preview = SimpleNamespace(
        _mmc=core,
        _timer_id=17,
        append=MagicMock(),
    )
    event = SimpleNamespace(
        type=lambda: QEvent.Type.Timer,
        timerId=lambda: 17,
    )
    timer_filter = _BoundedLivePreviewTimer(preview)

    assert timer_filter.eventFilter(preview, event) is True
    assert core.popNextImage.call_count == MAX_LIVE_FRAMES_PER_TICK
    preview.append.assert_called_once_with(MAX_LIVE_FRAMES_PER_TICK - 1)


def test_live_sequence_suspends_and_restores_stage_explorer_polling(
    app_controller,
) -> None:
    """Avoid serial stage polling contention during continuous camera Live."""
    controller = app_controller
    controller.mmc = MagicMock()
    controller.mmc.mda.is_running.return_value = False
    controller._opm_acquisition_active = False
    controller.opm_nidaq = MagicMock()
    controller.opm_nidaq.running.return_value = True
    controller.warning = MagicMock()
    controller._set_stage_explorer_position_polling = MagicMock()

    controller._on_live_sequence_started()
    controller._on_live_sequence_stopped()

    assert controller._set_stage_explorer_position_polling.call_args_list == [
        call(False),
        call(True),
    ]
    controller.opm_nidaq.reset_outputs.assert_called_once_with()
    controller.mmc.clearCircularBuffer.assert_called_once_with()


def test_fast_live_exposure_is_coalesced_to_display_rate(app_controller) -> None:
    """Acquire at camera speed without repainting the GUI at 200 Hz."""
    controller = app_controller
    controller.mmc = MagicMock()
    controller.mmc.isSequenceRunning.return_value = True
    controller.mmc.mda.is_running.return_value = False
    controller.mmc.getExposure.return_value = 2.0
    controller._opm_acquisition_active = False
    preview = SimpleNamespace(
        _timer_id=17,
        killTimer=MagicMock(),
        startTimer=MagicMock(return_value=23),
    )
    controller.win = SimpleNamespace(
        _viewers_manager=SimpleNamespace(
            _current_image_preview=SimpleNamespace(widget=lambda: preview)
        )
    )

    controller._set_live_preview_refresh_interval()

    preview.killTimer.assert_called_once_with(17)
    preview.startTimer.assert_called_once_with(
        LIVE_DISPLAY_INTERVAL_MS,
        Qt.TimerType.PreciseTimer,
    )
    assert preview._timer_id == 23
    assert preview._opm_refresh_interval_ms == LIVE_DISPLAY_INTERVAL_MS


def test_real_live_preview_excludes_stage_explorer_updates(
    demo_core, workspace_tmp_path, qtbot, offline_icons, opm_config_factory
) -> None:
    """Keep an open Explorer idle while the native live viewer consumes frames."""
    config_path = opm_config_factory.write(
        opm_config_factory(mode="projection"),
        workspace_tmp_path / "opm_live_explorer.json",
    )
    with pytest.warns(RuntimeWarning, match="not MMQApplication"):
        window = launch_opm_app(
            config_path=config_path,
            mm_config=False,
            mmcore=demo_core,
            exec_app=False,
            simulate_hardware=True,
        )
    qtbot.addWidget(window)

    try:
        qtbot.waitUntil(lambda: window.opm_controller.bootstrap_complete, timeout=5000)
        explorer = window.get_widget(WidgetAction.STAGE_EXPLORER)
        window.opm_controller._configure_stage_explorer()
        polling_before_live = explorer.poll_stage_position
        assert not window.get_action(CoreAction.TOGGLE_LIVE).autoRepeat()
        demo_core.setExposure(2.0)

        for _ in range(3):
            demo_core.startContinuousSequenceAcquisition()
            qtbot.waitUntil(demo_core.isSequenceRunning, timeout=5000)

            assert explorer.poll_stage_position is False
            preview_dock = window._viewers_manager._current_image_preview
            assert preview_dock is not None
            preview = preview_dock.widget()
            assert preview.process_events_on_update is False
            assert isinstance(
                preview._opm_bounded_timer_filter,
                _BoundedLivePreviewTimer,
            )
            qtbot.waitUntil(
                lambda preview=preview: hasattr(preview, "_opm_refresh_interval_ms"),
                timeout=5000,
            )
            assert preview._opm_refresh_interval_ms == LIVE_DISPLAY_INTERVAL_MS
            qtbot.waitUntil(
                lambda preview=preview: preview._timer_id is not None, timeout=5000
            )

            demo_core.stopSequenceAcquisition()
            qtbot.waitUntil(lambda: not demo_core.isSequenceRunning(), timeout=5000)
            assert preview._timer_id is None
            assert demo_core.getRemainingImageCount() == 0
            assert explorer.poll_stage_position is polling_before_live
            assert not window.opm_controller.opm_nidaq.running()
            assert not window.opm_controller.opm_nidaq.programmed()
    finally:
        if demo_core.isSequenceRunning():
            demo_core.stopSequenceAcquisition()
        qtbot.waitUntil(lambda: not demo_core.isSequenceRunning(), timeout=5000)
        window.close()


def test_opm_preview_coalesces_frames_and_restores_native_follow_mode(
    app_controller,
) -> None:
    """Refresh NDV once per timer interval instead of once per camera frame."""
    controller = app_controller
    current_index = {"t": 0, "p": 0, "c": 0, "z": 0}
    data_changed = MagicMock()
    wrapper = SimpleNamespace(data_changed=SimpleNamespace(emit=data_changed))
    viewer = SimpleNamespace(
        data_wrapper=wrapper,
        display_model=SimpleNamespace(current_index=current_index),
    )
    manager = SimpleNamespace(_active_mda_viewer=viewer, _follow_acquisition=True)
    controller.win = SimpleNamespace(_viewers_manager=manager)
    controller.data_handler = MagicMock()
    controller.data_handler.get_preview_state.return_value = (
        12,
        {"t": 0, "p": 2, "c": 1, "z": 37},
    )
    controller._opm_acquisition_active = True
    controller._opm_scan_footprint_active = True
    controller._opm_preview_last_frame = -1
    controller.opm_engine = MagicMock()
    controller._set_stage_explorer_frame_updates = MagicMock()
    controller._set_stage_explorer_position_polling = MagicMock()
    controller.refresh_stage_explorer_footprint = MagicMock()

    controller._on_mda_sequence_started()
    assert not controller._opm_scan_footprint_active
    controller.sync_opm_mda_preview()
    controller.sync_opm_mda_preview()

    assert not manager._follow_acquisition
    controller._set_stage_explorer_frame_updates.assert_called_once_with(False)
    controller._set_stage_explorer_position_polling.assert_called_once_with(False)
    controller.refresh_stage_explorer_footprint.assert_called_once_with()
    assert current_index == {"t": 0, "p": 2, "c": 1, "z": 37}
    data_changed.assert_called_once_with()

    controller._on_mda_sequence_finished()

    assert manager._follow_acquisition
    assert not controller._opm_acquisition_active
    controller._set_stage_explorer_frame_updates.assert_called_with(True)
    controller._set_stage_explorer_position_polling.assert_called_with(True)
    assert controller.refresh_stage_explorer_footprint.call_count == 2
    assert data_changed.call_count == 2
    controller.opm_engine.clear_safe_stop.assert_called_once_with()
