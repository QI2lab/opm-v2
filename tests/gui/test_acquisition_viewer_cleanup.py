"""Prevent closed acquisition previews accumulating across OPM runs."""

from __future__ import annotations

import pytest
from pymmcore_gui._qt.QtCore import QAbstractEventDispatcher, Qt
from tests._fixtures import run_saved_acquisition, wait_for_worker_cleanup
from useq import GridFromEdges, MDASequence

from opm_v2._app import launch_opm_app


def test_window_close_releases_open_acquisition_viewer(
    mock_app, mock_microscope, opm_config_factory, workspace_tmp_path, qtbot
):
    """Release the acquisition viewer while its Qt objects are still alive."""
    controller, _ = mock_app(
        opm_config_factory(mode="stage", camera_shape=(32, 16), scan_range_um=4)
    )
    mock_microscope(controller)
    run_saved_acquisition(
        controller,
        qtbot,
        MDASequence(grid_plan=GridFromEdges(top=4, bottom=0, left=0, right=0)),
        workspace_tmp_path / "open_viewer.ome.zarr",
    )
    window = controller.win
    manager = window._viewers_manager
    viewer = manager._active_mda_viewer
    assert viewer.data_wrapper is not None

    assert window.close()

    assert controller._shutdown_complete
    assert not window._opm_acquisition_viewer_cleanup._viewers
    assert viewer.data_wrapper is None
    assert not viewer._futures
    assert len(manager) == 0
    assert manager._active_mda_viewer is None
    assert manager._view is None


@pytest.mark.parametrize("close_during_acquisition", [False, True])
def test_repeated_acquisitions_release_closed_viewers(
    demo_core,
    workspace_tmp_path,
    qtbot,
    offline_icons,
    opm_config_factory,
    close_during_acquisition,
):
    """Closing previews releases resources while acquisition writing continues."""
    config_path = opm_config_factory.write(
        opm_config_factory(mode="projection"),
        workspace_tmp_path / "viewer_cleanup.json",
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
    controller = window.opm_controller
    manager = window._viewers_manager
    dispatcher = QAbstractEventDispatcher.instance()
    try:
        qtbot.waitUntil(lambda: controller.bootstrap_complete, timeout=5000)
        sequence = MDASequence(
            time_plan={"loops": 5, "interval": 0.1},
            stage_positions=[
                {
                    "x": demo_core.getXPosition(),
                    "y": demo_core.getYPosition(),
                    "z": demo_core.getZPosition(),
                }
            ],
        )
        controller.mda_widget.setValue(sequence)
        baseline = len(window.dock_manager.dockWidgetsMap())
        for run in range(3):
            controller.mda_widget.save_info.setValue(
                workspace_tmp_path / f"acquisition_{run}.ome.zarr"
            )
            qtbot.mouseClick(
                controller.opm_settings_widget.run_button, Qt.MouseButton.LeftButton
            )
            qtbot.waitUntil(lambda: manager._active_mda_viewer is not None)
            handler = controller.data_handler
            qtbot.waitUntil(
                lambda handler=handler: handler.get_view() is not None, timeout=10000
            )
            if not close_during_acquisition:
                wait_for_worker_cleanup(controller, timeout=15)
            controller.sync_opm_mda_preview(force=True)
            viewer = manager._active_mda_viewer
            assert viewer.data_wrapper is not None
            dock = next(
                dock
                for dock in window.dock_manager.dockWidgetsMap().values()
                if getattr(dock, "_viewer", None) is viewer
            )
            if close_during_acquisition:
                assert demo_core.mda.is_running()
                assert not manager._follow_acquisition
            with qtbot.waitSignal(dock.destroyed):
                dock.closeDockWidget()
            assert viewer.data_wrapper is None
            assert len(manager) == 0
            assert manager._active_mda_viewer is None
            wait_for_worker_cleanup(controller, timeout=15)
            assert manager._follow_acquisition
            assert handler._is_finalized
            assert handler.get_preview_state()[0] == handler._frame_count

            demo_core.startContinuousSequenceAcquisition()
            qtbot.waitUntil(
                lambda: manager._current_image_preview is not None, timeout=5000
            )
            preview = manager._current_image_preview.widget()
            qtbot.waitUntil(lambda preview=preview: preview._timer_id is not None)
            assert len(dispatcher.registeredTimers(preview)) == 1
            demo_core.stopSequenceAcquisition()
            assert not dispatcher.registeredTimers(preview)
            # Live creates one reusable preview dock; closed MDA docks are removed.
            assert len(window.dock_manager.dockWidgetsMap()) == baseline + 1
    finally:
        if demo_core.isSequenceRunning():
            demo_core.stopSequenceAcquisition()
        window.close()
