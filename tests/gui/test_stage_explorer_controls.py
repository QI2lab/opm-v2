"""Exercise Stage Explorer actions, signals, rendering state, and close handling."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from pymmcore_gui._qt.QtCore import Qt, QTimer
from pymmcore_gui._qt.QtWidgets import QApplication, QMessageBox, QWidget
from pymmcore_widgets.control._rois.roi_model import RectangleROI
from useq import MDAEvent

from opm_v2._app import OPMAppController
from opm_v2.widgets._stage_explorer import StageExplorer


def test_toolbar_scanning_blending_and_close_use_real_qt_signals(
    demo_core, offline_icons, qtbot, monkeypatch
):
    explorer = StageExplorer(mmcore=demo_core)
    qtbot.addWidget(explorer)
    explorer.poll_stage_position = False
    try:
        assert explorer.mda_frame_updates_enabled
        roi = RectangleROI((0, 0), (3000, 3000), fov_size=explorer._fov_w_h())
        explorer.roi_manager.add_roi(roi)
        explorer.roi_manager.select_roi(roi)
        overlap = explorer._toolbar.scan_menu._overlap_spin
        overlap.lineEdit().selectAll()
        qtbot.keyClicks(overlap.lineEdit(), "35")
        qtbot.keyClick(overlap.lineEdit(), Qt.Key.Key_Return)
        assert explorer._stage_viewer._mosaic.overlap == (35, 35)
        explorer._toolbar.blend_action.trigger()
        assert explorer.blending_enabled
        event = MDAEvent(x_pos=0, y_pos=0)
        demo_core.mda.events.frameReady.emit(np.ones((16, 16)), event, {})
        assert explorer.mosaic_tile_count == 1
        assert explorer.mosaic_chunk_count > 0
        pixel_config = demo_core.getCurrentPixelSizeConfig()
        demo_core.setPixelSizeUm(pixel_config, 1.4)
        demo_core.events.pixelSizeChanged.emit(1.4)
        assert explorer.camera_fov_size_um() == pytest.approx(
            (demo_core.getImageWidth() * 1.4, demo_core.getImageHeight() * 1.4)
        )
        run = MagicMock()
        monkeypatch.setattr(demo_core, "run_mda", run)
        explorer.roi_manager.select_roi(roi)
        assert explorer.roi_manager.selected_rois() == [roi]
        explorer._toolbar.scan_action.trigger()
        run.assert_called_once()
        sequence = run.call_args.args[0]
        assert sequence.grid_plan.overlap == (35, 35)
        assert run.call_args.kwargs == {"output": "memory"}
    finally:
        explorer.close()
    assert not explorer.mda_frame_updates_enabled
    assert not explorer._stage_poller.isRunning()


@pytest.mark.parametrize(
    "answer", [QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.Cancel]
)
def test_fluidics_readiness_requires_the_selected_dialog_answer(qtbot, answer):
    controller = object.__new__(OPMAppController)
    controller.mda_widget = QWidget()
    qtbot.addWidget(controller.mda_widget)
    clicked = []
    timer = QTimer(controller.mda_widget)

    def choose_answer():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QMessageBox):
            clicked.append(dialog.windowTitle())
            qtbot.mouseClick(dialog.button(answer), Qt.MouseButton.LeftButton)
            timer.stop()

    timer.timeout.connect(choose_answer)
    timer.start(5)
    assert controller.confirm_fluidics_ready() is (
        answer is QMessageBox.StandardButton.Yes
    )
    assert clicked == ["!WARNING! ESI MUST BE RUNNING!"]
