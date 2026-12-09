"""Exercise Stage Explorer actions, signals, rendering state, and close handling."""

import numpy as np
import pytest
from pymmcore_gui import WidgetAction
from pymmcore_gui._qt.QtCore import Qt, QTimer
from pymmcore_gui._qt.QtWidgets import QApplication, QMessageBox, QWidget
from pymmcore_widgets.control._rois.roi_model import RectangleROI
from pymmcore_widgets.control._stage_explorer._stage_explorer import (
    StageExplorerToolbar,
)
from pymmcore_widgets.control._stage_explorer._stage_viewer import StageViewer
from tests._fixtures import load_demo_live_controls
from tests._specimen import FluorescentBeads, assert_landmarks

from opm_v2.widgets._stage_explorer import StageExplorer
from opm_v2.widgets._stage_viewer import MosaicRenderer


@pytest.mark.parametrize("blend", [False, True])
@pytest.mark.parametrize("convention", ["identity", "row", "column"])
def test_stage_viewer_preserves_affine_with_either_renderer(qtbot, blend, convention):
    viewer = StageViewer()
    qtbot.addWidget(viewer)
    try:
        renderer = MosaicRenderer(viewer) if blend else viewer
        image = np.arange(8, dtype=np.uint16).reshape(2, 4)
        matrix = np.eye(4)
        transform = None
        if convention != "identity":
            matrix[:2, :2] = ((0, -2), (3, 0))
            matrix[:2, 3] = (23, -35)
            transform = matrix.T if convention == "column" else matrix
        renderer.add_image(image, transform)
        (visual,) = viewer._get_images()
        np.testing.assert_allclose(visual.transform.matrix, matrix.T)
        np.testing.assert_array_equal(visual._data, image)
    finally:
        viewer.clear()
        viewer.canvas.close()


def test_toolbar_scanning_blending_and_close_use_real_qt_signals(
    demo_core, offline_icons, qtbot
):
    demo_core.setROI(0, 0, 16, 16)
    demo_core.setExposure(5)
    explorer = StageExplorer(mmcore=demo_core)
    qtbot.addWidget(explorer)
    explorer.poll_stage_position = False
    try:
        assert explorer.mda_frame_updates_enabled
        assert type(explorer._stage_viewer) is StageViewer
        assert type(explorer.toolBar()) is StageExplorerToolbar
        roi = RectangleROI((0, 0), (40, 40), fov_size=explorer._fov_w_h())
        explorer.roi_manager.add_roi(roi)
        explorer.roi_manager.select_roi(roi)
        overlap = explorer._toolbar.scan_menu._overlap_spin
        overlap.lineEdit().selectAll()
        qtbot.keyClicks(overlap.lineEdit(), "35")
        qtbot.keyClick(overlap.lineEdit(), Qt.Key.Key_Return)
        assert explorer._mosaic_renderer._mosaic.overlap == (35, 35)
        explorer._blend_action.trigger()
        assert explorer.blending_enabled
        demo_core.snapImage()
        qtbot.waitUntil(lambda: explorer.mosaic_tile_count == 1)
        assert explorer.mosaic_tile_count == 1
        assert explorer.mosaic_chunk_count > 0
        pixel_config = demo_core.getCurrentPixelSizeConfig()
        demo_core.setPixelSizeUm(pixel_config, 1.4)
        demo_core.events.pixelSizeChanged.emit(1.4)
        assert explorer.camera_fov_size_um() == pytest.approx(
            (demo_core.getImageWidth() * 1.4, demo_core.getImageHeight() * 1.4)
        )
        explorer.roi_manager.select_roi(roi)
        assert explorer.roi_manager.selected_rois() == [roi]
        with (
            qtbot.waitSignal(
                demo_core.mda.events.sequenceStarted, timeout=5000
            ) as started,
            qtbot.waitSignal(demo_core.mda.events.sequenceFinished, timeout=10000),
        ):
            explorer._toolbar.scan_action.trigger()
        assert started.args[0].grid_plan.overlap == (35, 35)
        assert demo_core.mda.status.finish_reason.name == "COMPLETED"
        assert explorer.mosaic_tile_count > 1
    finally:
        explorer.close()
    assert not explorer.mda_frame_updates_enabled
    assert not explorer._stage_poller.isRunning()


def test_native_explorer_and_mosaic_share_affine_and_clear_lifecycle(
    demo_core, offline_icons, qtbot
):
    """Preserve native calibration, contrast controls, and configuration refresh."""
    demo_core.setROI(0, 0, 8, 4)
    pixel_config = demo_core.getCurrentPixelSizeConfig()
    demo_core.setPixelSizeAffine(pixel_config, (0.0, -2.0, 3.0, 1.5, 0.0, -7.0))
    explorer = StageExplorer(mmcore=demo_core)
    qtbot.addWidget(explorer)
    explorer.poll_stage_position = False
    explorer.show()
    image = np.arange(32, dtype=np.uint16).reshape(4, 8)
    try:
        explorer.add_image(image, 21.0, 13.0)
        (native,) = explorer._stage_viewer._get_images()
        expected = native.transform.matrix.copy()
        assert explorer._contrast_slider.isVisible()

        explorer._blend_action.trigger()
        assert explorer.blending_enabled
        assert not list(explorer._stage_viewer._get_images())
        explorer.add_image(image, 21.0, 13.0)
        (blended,) = explorer._stage_viewer._get_images()
        np.testing.assert_allclose(blended.transform.matrix, expected)
        np.testing.assert_array_equal(blended._data, image)
        assert explorer.mosaic_tile_count == 1
        explorer._stage_viewer.set_clims((2, 27))
        assert tuple(blended.clim) == (2, 27)

        explorer._toolbar.clear_action.trigger()
        assert not list(explorer._stage_viewer._get_images())
        assert explorer.mosaic_tile_count == explorer.mosaic_chunk_count == 0
        assert not explorer._contrast_slider.isVisible()
        explorer.add_image(image, 21.0, 13.0)
        assert explorer.mosaic_tile_count == 1

        demo_core.events.systemConfigurationLoaded.emit()
        assert explorer.mosaic_tile_count == explorer.mosaic_chunk_count == 0
        assert not list(explorer._stage_viewer._get_images())
        explorer._blend_action.trigger()
        assert not explorer.blending_enabled
        explorer.add_image(image, 21.0, 13.0)
        (native_again,) = explorer._stage_viewer._get_images()
        np.testing.assert_allclose(native_again.transform.matrix, expected)
    finally:
        explorer.close()


def _rendered_mosaic(explorer, affine):
    """Read the real VisPy chunk pixels and place them by their world transforms."""
    visuals = explorer._mosaic_renderer._mosaic_visuals.values()
    chunks = []
    for visual in visuals:
        origin, column, row = visual.transform.map([(0, 0), (1, 0), (0, 1)])[:, :2]
        np.testing.assert_allclose(
            np.column_stack((column - origin, row - origin)), affine, atol=1e-9
        )
        chunks.append((origin, visual._data))
    anchor = chunks[0][0]
    offsets = np.array(
        [np.linalg.solve(affine, origin - anchor) for origin, _ in chunks]
    )
    np.testing.assert_allclose(offsets, np.rint(offsets), atol=1e-6)
    offsets = np.rint(offsets).astype(int)
    lower = offsets.min(axis=0)
    upper = np.max(
        [
            offset + np.array(data.shape[::-1])
            for offset, (_, data) in zip(offsets, chunks, strict=True)
        ],
        axis=0,
    )
    mosaic = np.full(tuple((upper - lower)[::-1]), np.nan)
    for offset, (_, data) in zip(offsets - lower, chunks, strict=True):
        col, row = offset
        mosaic[row : row + data.shape[0], col : col + data.shape[1]] = data
    rows, cols = np.indices(mosaic.shape)
    origin = anchor + affine @ lower
    world_x = origin[0] + affine[0, 0] * cols + affine[0, 1] * rows
    world_y = origin[1] + affine[1, 0] * cols + affine[1, 1] * rows
    return mosaic, (world_x, world_y)


def test_projection_mosaic_recovers_specimen_landmarks(
    demo_core,
    mock_app,
    mock_microscope,
    opm_config_factory,
    workspace_tmp_path,
    qtbot,
):
    """Scan overlapping tiles through the actual app and inspect the rendered mosaic."""
    xyz = np.array(
        [[3, 4, 0], [10, 7, 0], [15, 13, 0], [23, 20, 0], [29, 3, 0], [4, 23, 0]],
        dtype=float,
    )
    spectra = np.zeros((len(xyz), 5))
    spectra[:, 1] = 1200
    sample = FluorescentBeads(xyz, spectra)
    pixel = 0.5
    pixel_config = demo_core.getCurrentPixelSizeConfig()
    demo_core.setPixelSizeUm(pixel_config, pixel)
    # A projected coverslip point has camera row displacement x*cos(theta).
    # Calibrate a swapped, reflected XY camera-to-stage mapping independently.
    affine = np.array([[0.0, pixel / np.cos(np.deg2rad(30))], [-pixel, 0.0]])
    demo_core.setPixelSizeAffine(pixel_config, (*affine[0], 0, *affine[1], 0))
    demo_core.setZPosition(0)
    demo_core.waitForSystem()
    load_demo_live_controls(demo_core)
    demo_core.setExposure(50)
    config = opm_config_factory(
        mode="projection",
        camera_shape=(32, 32),
        updates={
            "OPM": {
                "camera_XYstage_orientation": "negative",
                "stage_explorer_scratch_dir": str(workspace_tmp_path / "scratch"),
            }
        },
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller, sample=sample)
    demo_core.setPosition(devices.o3, devices.focus_um)
    devices.mirror.set_mirror_voltage(devices.target_voltage)
    demo_core.setProperty(*devices.laser_keys[1], 25)
    demo_core.setConfig("Channel", "FITC")
    demo_core.waitForConfig("Channel", "FITC")
    demo_core.setChannelGroup("")
    controller.update_live_state()
    explorer = controller.win.get_widget(WidgetAction.STAGE_EXPLORER)
    controller._configure_stage_explorer()
    roi = RectangleROI((0, 0), (32, 26), fov_size=explorer._fov_w_h())
    explorer.roi_manager.add_roi(roi)
    explorer.roi_manager.select_roi(roi)
    explorer._toolbar.scan_menu._overlap_spin.setValue(40)
    assert explorer.blending_enabled
    with qtbot.waitSignal(demo_core.mda.events.sequenceFinished, timeout=30000):
        explorer._toolbar.scan_action.trigger()
    qtbot.waitUntil(lambda: not demo_core.mda.is_running(), timeout=5000)
    qtbot.waitUntil(
        lambda: (
            len(devices.frames) > 4
            and explorer.mosaic_tile_count == len(devices.frames)
        ),
        timeout=5000,
    )
    assert demo_core.mda.status.finish_reason.name == "COMPLETED"
    assert explorer.mosaic_tile_count > 4
    assert all(
        list(np.flatnonzero(frame.clock.rising)) == [1] for frame in devices.frames
    )
    mosaic, coordinates = _rendered_mosaic(explorer, affine)
    assert_landmarks(
        np.nan_to_num(mosaic - 100, nan=0), coordinates, xyz[:, :2], tolerance_um=0.8
    )
    # At least two actual exposures illuminate the center landmark. Merely
    # checking the number of tiles cannot establish overlapping sample support.
    assert (
        sum(
            abs(frame.xyz_um[0] - 15) < 7 and abs(frame.xyz_um[1] - 13) < 7
            for frame in devices.frames
        )
        >= 2
    )


@pytest.mark.parametrize(
    "answer", [QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.Cancel]
)
def test_fluidics_readiness_requires_the_selected_dialog_answer(
    qtbot, answer, app_controller
):
    controller = app_controller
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
