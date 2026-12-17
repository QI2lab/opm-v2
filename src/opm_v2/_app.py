"""Launch the OPM Micro-Manager GUI using an application controller."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import Any

    from pymmcore_gui._qt.QtAds import CDockWidget
    from pymmcore_gui._qt.QtGui import QAction
    from pymmcore_gui._qt.QtWidgets import QWidget
    from pymmcore_gui.widgets.image_preview._ndv_preview import NDVPreview
    from pymmcore_widgets import MDAWidget
    from pymmcore_widgets.control._rois.roi_model import ROI

    from opm_v2.handlers.iterative_data_handler import IterativeDataHandler
    from opm_v2.handlers.opm_data_handler import OpmDataHandler
    from opm_v2.hardware.confocal import ConfocalTiming
    from opm_v2.simulation.microscope import SimulatedMicroscope


import json
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from weakref import WeakKeyDictionary, WeakMethod

import numpy as np
import useq
from ndv.models import RingBuffer
from ome_writers import AcquisitionSettings
from pymmcore_gui import MicroManagerGUI, WidgetAction, create_mmgui
from pymmcore_gui._qt.QtAds import DockWidgetArea
from pymmcore_gui._qt.QtCore import QEvent, QObject, Qt, QTimer
from pymmcore_gui._qt.QtWidgets import (
    QApplication,
    QHeaderView,
    QTabBar,
)
from pymmcore_gui.actions import ActionInfo, CoreAction, QCoreAction, WidgetActionInfo
from pymmcore_gui.actions.core_actions import snap_image, toggle_live
from pymmcore_gui.widgets._toolbars import OCToolBar
from pymmcore_plus import CMMCorePlus
from pymmcore_plus.core import DeviceProperty
from pymmcore_plus.experimental.unicore import UniMMCore

from opm_v2._update_config_widget import OPMSettingsV2
from opm_v2._viewer_cleanup import install_acquisition_viewer_cleanup
from opm_v2.engine.debug_printing import debug, info, warning
from opm_v2.engine.iterative_events import build_iterative_events, segment_end
from opm_v2.engine.opm_custom_events import STAGE_MOVE_SPEED_METADATA_KEY
from opm_v2.engine.opm_engine import OPMEngineV2
from opm_v2.engine.setup_events import (
    OPMEventBuilder,
    setup_optimizenow,
)
from opm_v2.hardware.AOMirror import AOMirror
from opm_v2.hardware.camera import apply_camera_settings, camera_roi_from_center
from opm_v2.hardware.confocal import confocal_readout, plan_confocal
from opm_v2.hardware.core import OPMCore
from opm_v2.hardware.elveflow_app import (
    check_native_pump_config,
    configured_elveflow,
    load_elveflow,
)
from opm_v2.hardware.fluidics import FluidicsController, fluidics_settings
from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ
from opm_v2.hardware.PicardShutter import PicardShutter
from opm_v2.hardware.stage import XY_SPEED_PROPERTIES, constrain_stage_speed
from opm_v2.utils.coverslip import (
    COVERSLIP_METADATA_KEY,
    CoverslipPlane,
    fit_coverslip_plane,
)
from opm_v2.utils.fluidics_program import first_image_index
from opm_v2.utils.laser_modes import COMBINED_CHANNELS
from opm_v2.utils.script_io import create_run_directory
from opm_v2.widgets._calibration_controls import StageExplorerCalibrationControls
from opm_v2.widgets._fluidics_controller import FluidicsControllerWidget
from opm_v2.widgets._iterative_experiments import IterativeExperimentsWidget
from opm_v2.widgets._stage_explorer import StageExplorer

DEBUGGING = True
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "opm_config.json"
MIN_PROJECTION_EXPOSURE = 50  # ms
DEFAULT_PROJECTION_EXPOSURE = 150
OPM_WIDGET_KEY = "opm.settings"
ITERATIVE_WIDGET_KEY = "opm.iterative"
FLUIDICS_WIDGET_KEY = "opm.fluidics"
OPM_PREVIEW_INTERVAL_MS = 250
LIVE_DISPLAY_INTERVAL_MS = 33
MAX_LIVE_FRAMES_PER_TICK = 64


class _BoundedLivePreviewTimer(QObject):
    """Drain a finite camera-buffer snapshot on each live-preview tick."""

    def __init__(self, preview: NDVPreview) -> None:
        """Attach a bounded timer filter to the supplied live-preview widget."""
        parent = preview if isinstance(preview, QObject) else None
        super().__init__(parent)
        self._preview = preview

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Replace the upstream unbounded live-buffer drain loop.

        Parameters
        ----------
        watched : QObject
            Object receiving the event.
        event : QEvent
            Qt event, handled only for the preview timer.

        Returns
        -------
        bool
            Whether this filter consumed the timer event.
        """
        preview = self._preview
        if (
            watched is not preview
            or event.type() != QEvent.Type.Timer
            or event.timerId() != getattr(preview, "_timer_id", None)
        ):
            return False

        core = getattr(preview, "_mmc", None)
        if core is None:
            return True

        try:
            frame_count = min(
                max(0, int(core.getRemainingImageCount())),
                MAX_LIVE_FRAMES_PER_TICK,
            )
            latest = None
            for _ in range(frame_count):
                latest = core.popNextImage()
            if latest is not None:
                preview.append(latest)
        except Exception as exc:
            warning("LIVE PREVIEW WARNING", f"Camera buffer read failed: {exc}")
        return True


def _disconnect_system_configuration_callback(
    mmc: CMMCorePlus, callback: Callable[..., Any]
) -> None:
    """Disconnect an action callback even if Qt has deleted the core signaler."""
    try:
        mmc.events.systemConfigurationLoaded.disconnect(callback)
    except (RuntimeError, TypeError):
        # During QApplication teardown the C++ QCoreSignaler may be destroyed
        # before its QAction children.  There is then no live signal to disconnect.
        pass


def _initialize_camera_action_safely(action: QCoreAction) -> None:
    """Enable an upstream camera action with deletion-safe cleanup."""
    mmc = action.mmc

    def _on_load() -> None:
        """Enable the action only when a camera is configured."""
        action.setEnabled(bool(mmc.getCameraDevice()))

    mmc.events.systemConfigurationLoaded.connect(_on_load)
    action.destroyed.connect(
        lambda: _disconnect_system_configuration_callback(mmc, _on_load)
    )
    _on_load()


def _initialize_live_action_safely(action: QCoreAction) -> None:
    """Initialize the upstream Live action with deletion-safe cleanup."""
    mmc = action.mmc
    action.setAutoRepeat(False)

    _initialize_camera_action_safely(action)

    def _on_change() -> None:
        """Reflect the current camera sequence state in the Live action."""
        action.setChecked(mmc.isSequenceRunning())

    mmc.events.sequenceAcquisitionStarted.connect(_on_change)
    mmc.events.continuousSequenceAcquisitionStarted.connect(_on_change)
    mmc.events.sequenceAcquisitionStopped.connect(_on_change)


def _install_camera_action_hooks() -> None:
    """Install OPM preview preparation and deletion-safe camera action hooks."""
    ActionInfo.for_key(CoreAction.SNAP).on_created = _initialize_camera_action_safely
    ActionInfo.for_key(CoreAction.SNAP).on_triggered = _snap_with_opm_preview
    ActionInfo.for_key(
        CoreAction.TOGGLE_LIVE
    ).on_created = _initialize_live_action_safely
    ActionInfo.for_key(
        CoreAction.TOGGLE_LIVE
    ).on_triggered = _toggle_live_with_opm_preview


def _snap_with_opm_preview(action: QCoreAction, checked: bool) -> None:
    """Arm illumination for the native Snap action and release it afterwards."""
    controller = getattr(action.parent(), "opm_controller", None)
    if controller is None:
        snap_image(action, checked)
        return
    if not controller.bootstrap_complete or controller._acquisition_is_running():
        return
    if action.mmc.isSequenceRunning():
        action.mmc.stopSequenceAcquisition()
    try:
        controller.setup_preview_mode_callback()
        snap_image(action, checked)
    except Exception as exc:
        controller.warning("SNAP FAILED", str(exc))
    finally:
        controller.opm_nidaq.reset_outputs()


def _toggle_live_with_opm_preview(action: QCoreAction, checked: bool) -> None:
    """Prepare the DAQ before the native action starts the camera."""
    controller = getattr(action.parent(), "opm_controller", None)
    if controller is None:
        toggle_live(action, checked)
        return
    if not controller.bootstrap_complete or controller._acquisition_is_running():
        action.setChecked(False)
        return
    try:
        if not action.mmc.isSequenceRunning():
            controller.setup_preview_mode_callback()
        toggle_live(action, checked)
    except Exception as exc:
        controller.opm_nidaq.reset_outputs()
        action.setChecked(action.mmc.isSequenceRunning())
        controller.warning("LIVE START/STOP FAILED", str(exc))


def _stage_explorer_display_footprint_w_h(
    stage_explorer: StageExplorer,
) -> tuple[float, float]:
    """Return the footprint shown inside Stage Explorer ROI overlays.

    Preview, projection, and stage operation retain the affine-transformed camera
    footprint.  During an active mirror acquisition, physical stage X is replaced
    with the configured symmetric mirror sweep; physical stage Y still comes from
    the acquisition camera ROI.

    Parameters
    ----------
    stage_explorer : StageExplorer
        Explorer attached to the active OPM window.

    Returns
    -------
    tuple[float, float]
        Physical stage-world X and Y footprint in micrometers.
    """
    camera_footprint = stage_explorer.camera_fov_size_um()
    controller = _stage_explorer_controller(stage_explorer)
    if controller is None:
        return camera_footprint

    acq_config = controller.config["acq_config"]
    if (
        not controller._opm_scan_footprint_active
        or "mirror" not in str(acq_config["opm_mode"]).casefold()
    ):
        return camera_footprint

    scan_range_um = float(acq_config["DAQ"]["scan_range_um"])
    if scan_range_um <= 0:
        return camera_footprint

    camera_roi = acq_config["camera_roi"]
    crop_x = float(camera_roi["crop_x"])
    crop_y = float(camera_roi["crop_y"])
    _world_x, world_y = stage_explorer.pixel_rect_size_um(crop_x, crop_y)
    if world_y <= 0:
        return camera_footprint
    return scan_range_um, float(world_y)


def _refresh_stage_explorer_display_footprint(stage_explorer: StageExplorer) -> None:
    """Refresh ROI cells using the active OPM acquisition footprint."""
    overlap = stage_explorer.roi_manager.scan_overlap
    mode = stage_explorer.roi_manager.scan_mode
    controller = _stage_explorer_controller(stage_explorer)
    # Camera previews must follow ROI and pixel-affine changes through the
    # widget's native signals. A fixed camera-sized override freezes that FOV.
    display_footprint = None
    if controller is not None:
        acq_config = controller.config["acq_config"]
        if (
            controller._opm_scan_footprint_active
            and "mirror" in str(acq_config["opm_mode"]).casefold()
        ):
            display_footprint = _stage_explorer_display_footprint_w_h(stage_explorer)
            positions = acq_config["Positions"]
            tile_overlap = float(positions["tile_axis_overlap"])
            scan_overlap = float(positions.get("scan_axis_overlap", tile_overlap))
            # OPM configuration stores overlaps as fractions, while useq and
            # Stage Explorer express GridFromEdges overlap in percent.
            overlap = (100.0 * scan_overlap, 100.0 * tile_overlap)
    stage_explorer.set_display_fov_size_um(display_footprint)
    stage_explorer.roi_manager.set_scan_options(overlap, mode)
    stage_explorer.set_blending_overlap(overlap)


def _position_with_coverslip_plane(
    position: useq.AbsolutePosition, plane: CoverslipPlane | None
) -> useq.AbsolutePosition:
    """Copy the position with plane in nested sequence metadata, if supplied."""
    if plane is None:
        return position
    sequence = position.sequence or useq.MDASequence()
    metadata = dict(sequence.metadata)
    metadata[COVERSLIP_METADATA_KEY] = plane.to_metadata()
    return position.model_copy(
        update={"sequence": sequence.model_copy(update={"metadata": metadata})}
    )


def _position_on_coverslip_plane(
    position: useq.AbsolutePosition, plane: CoverslipPlane | None
) -> useq.AbsolutePosition:
    """Copy the position with Z evaluated on plane when both XY and plane exist."""
    if plane is None or position.x is None or position.y is None:
        return position
    return position.model_copy(update={"z": plane.z_at(position.x, position.y)})


def _stage_explorer_controller(
    stage_explorer: StageExplorer,
) -> OPMAppController | None:
    """Return the Explorer's or its window's OPM controller, if attached."""
    return getattr(stage_explorer, "_opm_controller", None) or getattr(
        stage_explorer.window(), "opm_controller", None
    )


def _coverslip_planes_by_roi(
    stage_explorer: StageExplorer,
) -> WeakKeyDictionary[object, CoverslipPlane]:
    """Return the Explorer's calibration map, weakly keyed by ROI objects."""
    planes = getattr(stage_explorer, "_opm_coverslip_planes_by_roi", None)
    if planes is None:
        planes = WeakKeyDictionary()
        stage_explorer._opm_coverslip_planes_by_roi = planes
    return planes


def _coverslip_plane_for_roi(
    stage_explorer: StageExplorer, roi: ROI
) -> CoverslipPlane | None:
    """Return the ROI's calibrated plane, or None before calibration."""
    return _coverslip_planes_by_roi(stage_explorer).get(roi)


def _update_coverslip_point_visual(stage_explorer: StageExplorer) -> None:
    """Show the active coverslip focus points on the Explorer canvas."""
    controls = getattr(stage_explorer, "_opm_calibration_controls", None)
    if controls is not None:
        controls.set_points(stage_explorer._opm_coverslip_points)


def _restore_coverslip_live_mode(stage_explorer: StageExplorer) -> None:
    """Restore the Micro-Manager live-mode preset used before calibration."""
    previous = stage_explorer._opm_coverslip_previous_live_preset
    stage_explorer._opm_coverslip_previous_live_preset = None
    if not previous:
        return
    controller = _stage_explorer_controller(stage_explorer)
    if controller is None:
        return
    mmc = controller.mmc
    presets = set(mmc.getAvailableConfigs("OPM-live-mode"))
    if previous in presets and mmc.getCurrentConfig("OPM-live-mode") != previous:
        mmc.setConfig("OPM-live-mode", previous)
        mmc.waitForConfig("OPM-live-mode", previous)


def _start_coverslip_calibration(stage_explorer: StageExplorer) -> None:
    """Begin point collection in the non-projection Standard live mode.

    Parameters
    ----------
    stage_explorer : StageExplorer
        Explorer attached to the active OPM window.
    """
    controller = _stage_explorer_controller(stage_explorer)
    if controller is None:
        return
    if controller.mmc.mda.is_running():
        controller.warning(
            "COVERSLIP PLANE", "Cannot calibrate during an active acquisition"
        )
        return
    if stage_explorer._opm_coverslip_target_roi is not None:
        controller.warning(
            "COVERSLIP PLANE",
            "Finish or clear the active coverslip calibration first",
        )
        return
    selected = stage_explorer.roi_manager.selected_rois()
    if len(selected) != 1:
        controller.warning(
            "COVERSLIP PLANE", "Select exactly one Stage Explorer ROI first"
        )
        return

    mmc = controller.mmc
    if "OPM-live-mode" not in set(mmc.getAvailableConfigGroups()):
        controller.warning(
            "COVERSLIP PLANE",
            "The Micro-Manager OPM-live-mode config group is unavailable",
        )
        return
    presets = set(mmc.getAvailableConfigs("OPM-live-mode"))
    if "Standard" not in presets:
        controller.warning(
            "COVERSLIP PLANE",
            "The OPM-live-mode config group has no Standard preset",
        )
        return

    previous = mmc.getCurrentConfig("OPM-live-mode")
    if previous != "Standard":
        mmc.setConfig("OPM-live-mode", "Standard")
        mmc.waitForConfig("OPM-live-mode", "Standard")

    stage_explorer._opm_coverslip_previous_live_preset = previous
    stage_explorer._opm_coverslip_target_roi = selected[0]
    stage_explorer._opm_coverslip_points = []
    _update_coverslip_point_visual(stage_explorer)
    controller.info(
        "COVERSLIP PLANE CALIBRATION",
        "OPM live mode: Standard",
        "Use Live view, focus the sample Z stage, then add at least three XYZ points",
    )


def _add_coverslip_focus_point(stage_explorer: StageExplorer) -> None:
    """Record the current physical sample-stage XYZ position."""
    controller = _stage_explorer_controller(stage_explorer)
    roi = stage_explorer._opm_coverslip_target_roi
    if controller is None or roi is None:
        if controller is not None:
            controller.warning("COVERSLIP PLANE", "Start a coverslip calibration first")
        return
    x_um, y_um = controller.mmc.getXYPosition()
    z_um = controller.mmc.getZPosition()
    point = (float(x_um), float(y_um), float(z_um))
    if not roi.contains(point[:2]):
        controller.warning(
            "COVERSLIP PLANE",
            f"Current XY position {point[:2]} is outside the selected ROI",
        )
        return
    stage_explorer._opm_coverslip_points.append(point)
    _update_coverslip_point_visual(stage_explorer)
    controller.info(
        "COVERSLIP FOCUS POINT",
        f"Point {len(stage_explorer._opm_coverslip_points)}: "
        f"X={point[0]:.2f}, Y={point[1]:.2f}, Z={point[2]:.2f} um",
    )


def _fit_coverslip_calibration(stage_explorer: StageExplorer) -> None:
    """Fit and attach the active focus points to the selected ROI."""
    controller = _stage_explorer_controller(stage_explorer)
    roi = stage_explorer._opm_coverslip_target_roi
    if controller is None or roi is None:
        if controller is not None:
            controller.warning("COVERSLIP PLANE", "Start a coverslip calibration first")
        return
    try:
        plane = fit_coverslip_plane(stage_explorer._opm_coverslip_points)
    except ValueError as exc:
        controller.warning("COVERSLIP PLANE", str(exc))
        return
    _coverslip_planes_by_roi(stage_explorer)[roi] = plane
    left, top, right, bottom = roi.bbox()
    corner_z = [
        plane.z_at(x_um, y_um) for x_um in (left, right) for y_um in (top, bottom)
    ]
    stage_explorer._opm_coverslip_target_roi = None
    _restore_coverslip_live_mode(stage_explorer)
    controller.info(
        "COVERSLIP PLANE APPLIED",
        f"Slope X/Y: {plane.slope_x:.6f} / {plane.slope_y:.6f}",
        f"Fit RMS: {plane.rms_error_um:.3f} um",
        f"ROI predicted Z range: {min(corner_z):.2f} to {max(corner_z):.2f} um",
    )


def _clear_coverslip_calibration(stage_explorer: StageExplorer) -> None:
    """Clear point collection and any plane attached to selected ROIs."""
    controller = _stage_explorer_controller(stage_explorer)
    targets = stage_explorer.roi_manager.selected_rois()
    if not targets and stage_explorer._opm_coverslip_target_roi is not None:
        targets = [stage_explorer._opm_coverslip_target_roi]
    planes_by_roi = _coverslip_planes_by_roi(stage_explorer)
    for roi in targets:
        planes_by_roi.pop(roi, None)
    stage_explorer._opm_coverslip_target_roi = None
    stage_explorer._opm_coverslip_points = []
    _update_coverslip_point_visual(stage_explorer)
    _restore_coverslip_live_mode(stage_explorer)
    if controller is not None:
        controller.info("COVERSLIP PLANE CLEARED")


def _install_stage_explorer_coverslip_controls(stage_explorer: StageExplorer) -> None:
    """Add coverslip-plane calibration actions to one Explorer toolbar."""
    _coverslip_planes_by_roi(stage_explorer)
    if hasattr(stage_explorer, "_opm_calibration_controls"):
        return
    stage_explorer._opm_coverslip_points = []
    stage_explorer._opm_coverslip_target_roi = None
    stage_explorer._opm_coverslip_previous_live_preset = None
    controls = StageExplorerCalibrationControls(stage_explorer)
    controls.startRequested.connect(
        lambda: _start_coverslip_calibration(stage_explorer)
    )
    controls.addPointRequested.connect(
        lambda: _add_coverslip_focus_point(stage_explorer)
    )
    controls.fitRequested.connect(lambda: _fit_coverslip_calibration(stage_explorer))
    controls.clearRequested.connect(
        lambda: _clear_coverslip_calibration(stage_explorer)
    )
    stage_explorer._opm_calibration_controls = controls


def _configure_live_preview(
    preview_dock: CDockWidget | None, *, controller: OPMAppController | None = None
) -> None:
    """Keep live-frame display non-reentrant and bounded per timer tick."""
    preview = preview_dock.widget() if preview_dock is not None else None
    if preview is not None and hasattr(preview, "process_events_on_update"):
        preview.process_events_on_update = False
    if (
        preview is not None
        and hasattr(preview, "installEventFilter")
        and not hasattr(preview, "_opm_bounded_timer_filter")
    ):
        timer_filter = _BoundedLivePreviewTimer(preview)
        preview.installEventFilter(timer_filter)
        preview._opm_bounded_timer_filter = timer_filter
        if controller is not None:
            append = preview.append

            def append_field(image: np.ndarray) -> None:
                """Show the projection field for both Live and Snap."""
                timing = controller._live_timing
                if timing and image.shape[0] == timing.roi[3]:
                    image = image[timing.image_rows]
                    # NDV tracks the raw camera shape separately from its display buffer.
                    if (
                        preview._buffer is None
                        or preview._buffer.shape[1:] != image.shape
                    ):
                        preview._core_dtype = preview._get_core_dtype_shape()
                        preview._buffer = RingBuffer(
                            1, dtype=(image.dtype, image.shape)
                        )
                        preview._apply_viewer_settings()
                append(image)

            preview.append = append_field


def _transform_stage_explorer_position(
    position: useq.AbsolutePosition, roi: ROI, *, stage_explorer: StageExplorer
) -> useq.AbsolutePosition:
    """Apply the Explorer's calibrated plane for roi to an exported position.

    Preserve the plane in nested grid metadata for ROI exports; evaluate Z
    directly for literal positions. Return the original position without a plane.
    """
    plane = _coverslip_plane_for_roi(stage_explorer, roi)
    if position.sequence and position.sequence.grid_plan:
        return _position_with_coverslip_plane(position, plane)
    return _position_on_coverslip_plane(position, plane)


def _equalize_stage_explorer_xy_speed(mmc: CMMCorePlus) -> float | None:
    """Set the Stage Explorer X point-move speed equal to the Y speed.

    Stage scanning temporarily gives X a scan-specific speed.  Interactive
    Explorer moves are ordinary XY point moves and should use the Y-axis move
    speed on both axes.

    Returns
    -------
    float or None
        Equalized point-move speed, or ``None`` when the ASI properties are not
        available.
    """
    xy_stage = mmc.getXYStageDevice()
    if not xy_stage:
        return None
    x_property = XY_SPEED_PROPERTIES["x"]
    y_property = XY_SPEED_PROPERTIES["y"]
    if not mmc.hasProperty(xy_stage, y_property):
        return None

    point_move_speed = float(mmc.getProperty(xy_stage, y_property))
    if mmc.hasProperty(xy_stage, x_property):
        mmc.setProperty(xy_stage, x_property, point_move_speed)
    return point_move_speed


def _stage_explorer_accelerated_speeds(mmc: CMMCorePlus) -> dict[str, float]:
    """Return four times the common XY speed for an Explorer preview.

    Returns
    -------
    dict[str, float]
        Equal per-axis accelerated speeds in millimeters per second.
    """
    xy_stage = mmc.getXYStageDevice()
    point_move_speed = _equalize_stage_explorer_xy_speed(mmc)
    if not xy_stage or point_move_speed is None:
        return {}

    accelerated: dict[str, float] = {}
    for axis, property_name in XY_SPEED_PROPERTIES.items():
        if mmc.hasProperty(xy_stage, property_name):
            accelerated[f"move_speed_{axis}_mm_s"] = constrain_stage_speed(
                DeviceProperty(xy_stage, property_name, mmc), 4.0 * point_move_speed
            )

    return accelerated


def _stage_explorer_channel_preset(mmc: CMMCorePlus) -> tuple[str, str]:
    """Return the active preview preset without changing MM config state.

    The OPM hardware configuration defines a normal config group named
    ``Channel`` but does not necessarily designate it as MMCore's special
    channel group.  Prefer the designation when present, then fall back to the
    explicitly defined ``Channel`` group used by the Config Groups widget.

    Parameters
    ----------
    mmc : CMMCorePlus
        Core providing the current channel configuration.

    Returns
    -------
    tuple[str, str]
        Config group name and the preset matching its current device state.

    Raises
    ------
    ValueError
        If no channel group exists or its current device state matches no preset.
    """
    available_groups = set(mmc.getAvailableConfigGroups())
    designated_group = mmc.getChannelGroup()
    if designated_group and designated_group in available_groups:
        channel_group = designated_group
    elif "Channel" in available_groups:
        channel_group = "Channel"
    else:
        raise ValueError(
            "No Micro-Manager channel config group is available for the preview"
        )

    channel_preset = mmc.getCurrentConfig(channel_group)
    if not channel_preset:
        raise ValueError(
            f"Select a preset in the Micro-Manager {channel_group!r} config group "
            "before scanning an ROI"
        )
    return channel_group, channel_preset


def _stage_explorer_blending_session_key(stage_explorer: StageExplorer) -> tuple:
    """Return settings that must remain compatible within one preview mosaic.

    Parameters
    ----------
    stage_explorer : StageExplorer
        Explorer attached to the active OPM window.

    Returns
    -------
    tuple
        Hashable projection, channel, camera, and calibration settings.

    Raises
    ------
    RuntimeError
        If the explorer is not connected to an OPM controller.
    """
    controller = _stage_explorer_controller(stage_explorer)
    if controller is None:
        raise RuntimeError("Stage Explorer has no OPM controller")

    mmc = controller.mmc
    channel_group, channel_preset = _stage_explorer_channel_preset(mmc)
    daq = controller.opm_nidaq
    return (
        "opm-stage-explorer",
        str(daq.scan_type),
        tuple(bool(state) for state in daq.channel_states),
        bool(getattr(daq, "simultaneous", False)),
        None if daq.exposure_ms is None else float(daq.exposure_ms),
        (
            None
            if daq.image_mirror_range_um is None
            else float(daq.image_mirror_range_um)
        ),
        channel_group,
        channel_preset,
        mmc.getCameraDevice(),
        tuple(mmc.getROI()),
        int(mmc.getImageWidth()),
        int(mmc.getImageHeight()),
        float(mmc.getPixelSizeUm()),
        tuple(float(value) for value in mmc.getPixelSizeAffine()),
        tuple(
            float(value)
            for value in _stage_explorer_display_footprint_w_h(stage_explorer)
        ),
    )


def _prepare_stage_explorer_blended_preview(stage_explorer: StageExplorer) -> None:
    """Arm the active preview and select a compatible blending session.

    Raises
    ------
    RuntimeError
        If the explorer is not connected to an OPM controller.
    """
    controller = _stage_explorer_controller(stage_explorer)
    if controller is None:
        raise RuntimeError("Stage Explorer has no OPM controller")
    controller.prepare_stage_explorer_preview()
    stage_explorer.begin_blending_session(
        _stage_explorer_blending_session_key(stage_explorer)
    )


def _stage_explorer_scratch_output(controller: OPMAppController) -> AcquisitionSettings:
    """Create an application-owned disk-backed Stage Explorer output.

    Each preview receives a unique child directory so enabling overwrite can
    never remove the configured parent or another scan.  Keeping the temporary
    directory object on the controller retains the data for the lifetime of the
    GUI and schedules best-effort cleanup when the process exits.

    Parameters
    ----------
    controller : OPMAppController
        Active application controller containing the OPM configuration.

    Returns
    -------
    AcquisitionSettings
        Scratch settings backed by the configured directory.

    Raises
    ------
    RuntimeError
        If the configured scratch parent cannot be created.
    """
    configured_parent = controller.config.get("OPM", {}).get(
        "stage_explorer_scratch_dir"
    )
    if not configured_parent:
        return AcquisitionSettings(format="scratch")

    scratch_parent = Path(configured_parent).expanduser()
    try:
        scratch_parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"Could not create Stage Explorer scratch directory: {scratch_parent}"
        ) from exc

    scratch_dir = TemporaryDirectory(
        prefix="opm_stage_explorer_",
        dir=scratch_parent,
        ignore_cleanup_errors=True,
    )
    controller._stage_explorer_scratch_dirs.append(scratch_dir)
    return AcquisitionSettings(
        root_path=scratch_dir.name,
        format="scratch",
        overwrite=True,
    )


def _scan_stage_explorer_roi(stage_explorer: StageExplorer) -> None:
    """Scan the selected ROI with the active Micro-Manager channel preset.

    Parameters
    ----------
    stage_explorer : StageExplorer
        Explorer attached to the active OPM window.
    """
    controller = _stage_explorer_controller(stage_explorer)
    if controller is None:
        return
    if controller._acquisition_is_running() or controller._opm_acquisition_active:
        return
    selected_rois = stage_explorer.roi_manager.selected_rois()
    if not selected_rois:
        return

    try:
        (position,) = stage_explorer.positions_from_rois(
            [selected_rois[0]], z_pos=controller.mmc.getZPosition()
        )
    except ValueError as exc:
        controller.warning("STAGE EXPLORER PREVIEW", str(exc))
        return

    try:
        channel_group, channel_preset = _stage_explorer_channel_preset(controller.mmc)

        accelerated = _stage_explorer_accelerated_speeds(controller.mmc)
        metadata = {STAGE_MOVE_SPEED_METADATA_KEY: accelerated}
        sequence = useq.MDASequence(
            metadata=metadata,
            stage_positions=(position,),
        )
        controller.info(
            "STAGE EXPLORER PREVIEW",
            f"Channel preset: {channel_group}/{channel_preset}",
            f"Accelerated stage speeds: {accelerated}",
            "Output: preview only (not saved)",
        )
    except (ValueError, RuntimeError) as exc:
        controller.warning("STAGE EXPLORER PREVIEW", str(exc))
        return

    scratch_count = len(controller._stage_explorer_scratch_dirs)
    try:
        with controller._mda_handoff(None, opm_acquisition=False):
            _prepare_stage_explorer_blended_preview(stage_explorer)
            stage_explorer.set_mda_capture_active(True)
            scratch_output = _stage_explorer_scratch_output(controller)
            controller.info(
                "STAGE EXPLORER STORAGE",
                f"Disk-backed scratch: {scratch_output.root_path}",
            )
            controller._opm_mda_thread = controller.mmc.run_mda(
                sequence, output=scratch_output
            )
    except Exception as exc:
        stage_explorer.set_mda_capture_active(False)
        if len(controller._stage_explorer_scratch_dirs) > scratch_count:
            controller._cleanup(
                "remove failed preview scratch data",
                controller._stage_explorer_scratch_dirs.pop().cleanup,
            )
        controller.warning("STAGE EXPLORER PREVIEW", str(exc))


def _connect_stage_explorer_to_mda(
    stage_explorer: StageExplorer | None = None, mda_widget: MDAWidget | None = None
) -> None:
    """Configure one GUI-owned Stage Explorer through its public widget API.

    Parameters
    ----------
    stage_explorer : StageExplorer or None
        Explorer to configure, if present.
    mda_widget : MDAWidget or None
        Acquisition widget receiving exported positions, if present.
    """
    if stage_explorer is None or mda_widget is None:
        return
    if getattr(stage_explorer, "_opm_integration_configured", False):
        return
    stage_explorer._opm_controller = getattr(
        stage_explorer.window(), "opm_controller", None
    )
    controller = stage_explorer._opm_controller
    if controller is None:
        return

    if controller.mmc.isSequenceRunning() or controller.mmc.mda.is_running():
        was_polling = bool(stage_explorer.poll_stage_position)
        if controller._stage_explorer_polling_was_enabled is None:
            controller._stage_explorer_polling_was_enabled = was_polling
        if was_polling:
            stage_explorer.poll_stage_position = False
    try:
        _equalize_stage_explorer_xy_speed(controller.mmc)
    except Exception as exc:
        controller.warning(
            "STAGE EXPLORER MOVE SPEED",
            f"Could not set X point-move speed equal to Y: {exc}",
            "Upstream double-click movement remains available.",
        )

    stage_explorer.set_scan_handler(_scan_stage_explorer_roi)
    stage_explorer.set_snap_lifecycle(
        prepare=lambda: _prepare_stage_explorer_blended_preview(stage_explorer),
        cleanup=controller.opm_nidaq.reset_outputs,
    )
    stage_explorer.set_roi_position_transform(
        partial(
            _transform_stage_explorer_position,
            stage_explorer=stage_explorer,
        )
    )
    stage_explorer.interactionError.connect(
        lambda exc: controller.warning("STAGE EXPLORER", str(exc))
    )
    stage_explorer.mda_frame_updates_enabled = not controller._opm_acquisition_active
    stage_explorer.blending_enabled = True
    _install_stage_explorer_coverslip_controls(stage_explorer)

    def _on_send_to_mda(positions: list, clear: bool) -> None:
        """Import exported positions, replacing the previous plan when requested."""
        if clear:
            mda_widget.stage_positions.setValue(positions)
        else:
            current = list(mda_widget.stage_positions.value() or [])
            mda_widget.stage_positions.setValue(current + positions)
        # Exported positions own the spatial plan.  Leaving the global Grid tab
        # active would make useq clear X/Y and would cause the OPM builders to ignore
        # the exported regions.
        mda_widget.tab_wdg.setChecked(mda_widget.grid_plan, False)
        mda_widget.tab_wdg.setChecked(mda_widget.stage_positions, True)

    stage_explorer.sendToMDARequested.connect(_on_send_to_mda)
    stage_explorer._opm_integration_configured = True
    _refresh_stage_explorer_display_footprint(stage_explorer)


def _create_opm_settings_widget(parent: MicroManagerGUI) -> OPMSettingsV2:
    """Create the registered OPM widget for a Micro-Manager window.

    Parameters
    ----------
    parent : MicroManagerGUI
        Window that owns the widget and its OPM controller.

    Returns
    -------
    OPMSettingsV2
        OPM settings widget managed by pymmcore-gui.
    """
    controller: OPMAppController = parent.opm_controller
    return OPMSettingsV2(controller.config_path, parent=parent)


def _ensure_opm_widget_registered() -> None:
    """Register the OPM settings widget with pymmcore-gui exactly once."""
    _install_camera_action_hooks()
    WidgetActionInfo.for_key(
        WidgetAction.STAGE_EXPLORER
    ).create_widget = _create_opm_stage_explorer
    for key, title, create in (
        (OPM_WIDGET_KEY, "OPM Settings", _create_opm_settings_widget),
        (ITERATIVE_WIDGET_KEY, "Iterative Experiments", _create_iterative_widget),
        (FLUIDICS_WIDGET_KEY, "Fluidics Controller", _create_fluidics_widget),
    ):
        try:
            WidgetActionInfo.for_key(key)
        except KeyError:
            WidgetActionInfo(
                key=key,
                text=title,
                create_widget=create,
                dock_area=DockWidgetArea.LeftDockWidgetArea,
            )


def _create_iterative_widget(parent: MicroManagerGUI) -> IterativeExperimentsWidget:
    """Build the iterative tab through the standard GUI widget registry."""
    return IterativeExperimentsWidget(parent.opm_controller.config, parent)


def _create_fluidics_widget(parent: MicroManagerGUI) -> FluidicsControllerWidget:
    """Build the manual controls without opening a serial connection."""
    return FluidicsControllerWidget(parent.opm_controller, parent)


def _create_opm_stage_explorer(parent: QWidget | None) -> StageExplorer:
    """Create OPM's explorer through the upstream widget registration API.

    Returns
    -------
    StageExplorer
        Instrument-specific explorer backed by unmodified upstream widgets.
    """
    window = parent if isinstance(parent, MicroManagerGUI) else parent.window()
    core = (
        window.mmcore if isinstance(window, MicroManagerGUI) else CMMCorePlus.instance()
    )
    return StageExplorer(parent=parent, mmcore=core)


def enhance_main_window(main_window: MicroManagerGUI) -> OPMSettingsV2:
    """Create and attach the OPM dock using pymmcore-gui widget APIs.

    Parameters
    ----------
    main_window : MicroManagerGUI
        Main window receiving the OPM settings dock.

    Returns
    -------
    OPMSettingsV2
        Attached OPM settings widget.
    """
    _ensure_opm_widget_registered()
    widget = main_window.get_widget(OPM_WIDGET_KEY)
    opm_dock = main_window.get_dock_widget(OPM_WIDGET_KEY)
    try:
        mda_dock = main_window.get_dock_widget(WidgetAction.MDA_WIDGET)
    except Exception:
        mda_dock = None
    else:
        if opm_dock.dockAreaWidget() is not mda_dock.dockAreaWidget():
            main_window.dock_manager.addDockWidgetTabToArea(
                opm_dock, mda_dock.dockAreaWidget()
            )
        mda_dock.raise_()
    for key in (ITERATIVE_WIDGET_KEY, FLUIDICS_WIDGET_KEY):
        main_window.get_widget(key)
        dock = main_window.get_dock_widget(key)
        if dock.dockAreaWidget() is not opm_dock.dockAreaWidget():
            main_window.dock_manager.addDockWidgetTabToArea(
                dock, opm_dock.dockAreaWidget()
            )
    return widget


class ConfigStore:
    """Provide a reloadable wrapper around an OPM JSON configuration."""

    def __init__(self, path: Path) -> None:
        """Create a config store and immediately load the JSON file.

        Parameters
        ----------
        path : Path
            Path to the JSON configuration file.
        """
        self.path = Path(path)
        self.data: dict = {}
        self.reload()

    def reload(self) -> dict:
        """Reload the JSON configuration in place.

        Returns
        -------
        dict
            Shared configuration dictionary updated from disk.
        """
        with open(self.path) as config_file:
            new_config = json.load(config_file)
        self.data.clear()
        self.data.update(new_config)
        return self.data

    def replace(self, config: dict) -> dict:
        """Replace the active configuration with an isolated GUI snapshot.

        Parameters
        ----------
        config : dict
            Configuration emitted by the OPM settings widget.

        Returns
        -------
        dict
            Shared controller dictionary updated in place.
        """
        self.data.clear()
        self.data.update(deepcopy(config))
        return self.data


class _WindowCloseFilter(QObject):
    """Run OPM teardown before Micro-Manager resets its hardware core."""

    def __init__(self, controller: OPMAppController, parent: MicroManagerGUI) -> None:
        """Parent the close filter to the window managed by the controller."""
        super().__init__(parent)
        self._controller = controller

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Defer a close event until any active acquisition stops safely.

        Parameters
        ----------
        watched : QObject
            Object receiving the event.
        event : QEvent
            Qt event to filter before window shutdown.

        Returns
        -------
        bool
            Whether this filter consumed the event.
        """
        if event.type() == QEvent.Type.Close:
            if not self._controller.request_shutdown():
                event.ignore()
                return True
        return super().eventFilter(watched, event)


class OPMAppController:
    """Manage MMGUI, OPM hardware, live-state updates, and MDA execution."""

    debug = staticmethod(partial(debug, enabled=DEBUGGING))
    info = staticmethod(info)
    warning = staticmethod(warning)

    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG_PATH,
        *,
        mmcore: CMMCorePlus | None = None,
        mm_config: Path | str | Literal[False] | None = None,
        exec_app: bool = True,
        simulate_hardware: bool | None = None,
    ) -> None:
        """Load configuration and prepare placeholders for app-owned objects.

        Heavy GUI and hardware objects are initialized later by ``run()`` so the
        controller can be constructed without immediately touching hardware.

        Parameters
        ----------
        config_path : Path
            Path to the OPM JSON configuration file.
        mmcore : CMMCorePlus or None
            Existing core instance to reuse, or ``None`` to use MMGUI's instance.
        mm_config : Path, str, False, or None
            Micro-Manager configuration passed to ``create_mmgui``. ``False``
            preserves the state of a supplied core.
        exec_app : bool
            Whether to enter the Qt application event loop.
        simulate_hardware : bool or None
            Override for external OPM hardware simulation.
        """
        self.config_store = ConfigStore(config_path)
        self.config = self.config_store.data
        self.config_path = self.config_store.path
        self._provided_mmcore = mmcore
        self._mm_config = mm_config
        self._exec_app = exec_app
        configured_simulation = bool(
            self.config.get("OPM", {}).get("simulate_hardware", False)
        )
        self.simulate_hardware = (
            configured_simulation
            if simulate_hardware is None
            else bool(simulate_hardware)
        )
        self.config.setdefault("OPM", {})["simulate_hardware"] = self.simulate_hardware
        self._demo_config_dir: TemporaryDirectory | None = None
        self._simulation: SimulatedMicroscope | None = None

        self.win = None
        self.mmc = None
        self.mda_widget = None
        self.opm_settings_widget = None
        self.iterative_widget = None
        self.fluidics_widget = None
        self.opm_ao_mirror = None
        self.opm_nidaq = None
        self.opm_picard_shutter = None
        self.opm_engine = None
        self._previous_mda_engine = None
        self.elveflow_device = None
        self._pump_fault_reason = ""
        self.data_handler = None
        self._picard_state_timer = None
        self._mda_preview_timer = None
        self._mda_state_timer = None
        self._opm_preview_last_frame = -1
        self._opm_preview_path: Path | None = None
        self._iterative_end: int | None = None
        self._iterative_output_path: Path | None = None
        self._stage_explorer_polling_was_enabled: bool | None = None
        self._stage_explorer_scratch_dirs: list[TemporaryDirectory] = []
        self._opm_mda_thread = None
        self._suspended_live_preview = None
        self._live_exposure_before_mda: float | None = None
        self._suspended_hardware_controls: dict[QAction | QWidget, bool] = {}
        self._core_signal_connections: list[tuple[Any, Callable[..., Any]]] = []
        self._opm_acquisition_active = False
        self._opm_scan_footprint_active = False
        self._updating_live_state = False
        self._live_readout = ExitStack()
        self._live_timing: ConfocalTiming | None = None
        self._live_plan: ConfocalTiming | None = None
        self._window_close_filter = None
        self._shutdown_poll_timer = None
        self._shutdown_in_progress = False
        self._shutdown_complete = False
        self.bootstrap_complete = False

    def run(self) -> MicroManagerGUI:
        """Create the GUI, schedule OPM bootstrap, and optionally start Qt.

        Returns
        -------
        MicroManagerGUI
            Configured Micro-Manager main window.
        """
        self.create_gui()
        QTimer.singleShot(0, partial(self._schedule_extension_step_two))
        if self._exec_app and (app := QApplication.instance()) is not None:
            app.exec()
            # Normal window closes are intercepted before the event loop exits.
            # Keep this as a fallback for a programmatic QApplication.quit().
            self.request_shutdown()
        return self.win

    def _schedule_extension_step_two(self) -> None:
        """Wait one more event-loop turn for pymmcore-gui layout restoration."""
        QTimer.singleShot(0, self.finish_bootstrap)

    def finish_bootstrap(self) -> None:
        """Attach OPM UI and hardware after pymmcore-gui restores its layout."""
        try:
            self.initialize_fluidics()
        except Exception:
            self.shutdown()
            raise
        self.initialize_hardware()
        if self.simulate_hardware:
            from opm_v2.simulation.config import demo_specimen
            from opm_v2.simulation.microscope import SimulatedMicroscope

            self._simulation = SimulatedMicroscope(
                self.mmc,
                self.config,
                self.opm_nidaq,
                self.opm_ao_mirror,
                self.opm_picard_shutter,
                sample=demo_specimen(self.mmc, self.config),
            )
            self._simulation.configure_live_powers()
        self.opm_settings_widget = enhance_main_window(self.win)
        self.iterative_widget = self.win.get_widget(ITERATIVE_WIDGET_KEY)
        self.fluidics_widget = self.win.get_widget(FLUIDICS_WIDGET_KEY)
        prepare_preview = WeakMethod(self.prepare_live_preview_after_mda)

        def post_teardown() -> None:
            """Refresh the preview without keeping the application alive."""
            callback = prepare_preview()
            if callback is not None:
                callback()

        self.opm_engine = OPMEngineV2(
            self.mmc,
            self.config_path,
            config=self.config,
            post_teardown=post_teardown,
        )
        self._previous_mda_engine = self.mmc.mda.engine
        self.mmc.register_mda_engine(self.opm_engine)
        self.connect_signals()
        self.bootstrap_complete = True

    def create_gui(self) -> None:
        """Create Micro-Manager GUI using its public bootstrap and widget APIs."""
        _ensure_opm_widget_registered()
        mm_config = self._mm_config
        if self.simulate_hardware:
            if self._provided_mmcore is not None:
                core = self._provided_mmcore
                if any(
                    core.getDeviceLibrary(device)
                    not in {"DemoCamera", "Utilities", "SequenceTester"}
                    for device in core.getLoadedDevices()
                    if device != "Core"
                ):
                    raise ValueError(
                        "Simulation requires a demo-only Micro-Manager core"
                    )
            if mm_config is None or (
                mm_config is False and self._provided_mmcore is None
            ):
                mm_config = (
                    False if self._provided_mmcore is not None else "MMConfig_demo.cfg"
                )
            if mm_config is not False and str(mm_config) != "MMConfig_demo.cfg":
                raise ValueError(
                    "Simulation requires the Micro-Manager demo configuration"
                )
        if mm_config is None:
            mm_config = (
                False
                if self._provided_mmcore is not None
                else Path(self.config["OPM"]["mm_config_path"])
            )
        core = self._provided_mmcore
        if core is None:
            core = OPMCore()
        if fluidics_settings(self.config)["enabled"]:
            if not isinstance(core, UniMMCore):
                raise TypeError("SDK fluidics requires a UniMMCore instance")
            pump_config = configured_elveflow(self.config)
            if isinstance(core, OPMCore):
                core.config_validator = partial(
                    check_native_pump_config,
                    config=pump_config,
                )
            elif mm_config is not False:
                check_native_pump_config(mm_config, pump_config)
        self.win = create_mmgui(
            mm_config=mm_config,
            mmcore=core,
            exec_app=False,
        )
        self.mmc = self.win.mmcore
        self.win.opm_controller = self
        if self.simulate_hardware:
            self._prepare_demo()
        self._window_close_filter = _WindowCloseFilter(self, self.win)
        self.win.installEventFilter(self._window_close_filter)

        self.mda_widget = self.win.get_widget(WidgetAction.MDA_WIDGET)
        # The native widget plans acquisitions; OPM owns Run and safe STOP.
        self.mda_widget.control_btns.hide()
        header = self.mda_widget.stage_positions._table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
            header.setMinimumSectionSize(75)
        self.disable_native_mda_channels()
        self.configure_absolute_mda_z_bounds()
        self.configure_transposed_mda_grid_bounds()

        if DEBUGGING:
            self.mmc.enableDebugLog(True)

        self.debug(
            "GUI CREATED",
            f"MM config: {mm_config}",
        )

    def _pump_stop_requested(self) -> bool:
        """Read cancellation flags without taking UniMMCore's device lock."""
        if self._shutdown_in_progress or self._shutdown_complete:
            return True
        if self.fluidics_widget is not None and self.fluidics_widget.cancel.is_set():
            return True
        if self.opm_engine is not None:
            return self.opm_engine._fluidics_stop_requested()
        return self.mmc is not None and self.mmc.mda.status.cancel_requested

    def _on_pump_fault(self, reason: str) -> None:
        """Abort MDA from the supervisor without issuing another device command."""
        self._pump_fault_reason = reason
        if self.opm_engine is not None:
            self.opm_engine.request_safe_stop()
        if self.mmc is not None and self.mmc.mda.is_running():
            self.mmc.mda.cancel()
        self.warning("FLUIDICS PUMP FAULT", reason)

    def initialize_fluidics(self, *, manual: bool = False) -> None:
        """Connect at startup when enabled or on explicit manual request."""
        if not manual and not fluidics_settings(self.config)["enabled"]:
            return
        self.elveflow_device = load_elveflow(
            self.mmc,
            self.config,
            stop_requested=self._pump_stop_requested,
            fault_callback=self._on_pump_fault,
            program_active=lambda: self._iterative_end is not None,
        )

    def _reload_fluidics(self) -> None:
        """Restore the app-owned pump after a native MM configuration reload."""
        if self._shutdown_complete or not fluidics_settings(self.config)["enabled"]:
            return
        if (
            self.elveflow_device is not None
            and self.elveflow_device.status_snapshot()["connection_state"]
            != "Disconnected"
            and fluidics_settings(self.config)["pump_device"]
            in self.mmc.getLoadedDevices()
        ):
            return
        try:
            self.initialize_fluidics()
        except Exception as error:
            self._on_pump_fault(f"Pump configuration reload failed: {error}")

    def _prepare_demo(self) -> None:
        """Configure demo devices and keep their settings separate from the instrument."""
        from opm_v2.simulation.config import (
            load_demo_live_controls,
            prepare_demo_config,
        )

        self._demo_config_dir = TemporaryDirectory(prefix="opm-demo-")
        directory = Path(self._demo_config_dir.name)
        self.config_store.replace(prepare_demo_config(self.mmc, self.config, directory))
        self.config_path = self.config_store.path = directory / "opm_config.json"
        self.config_path.write_text(json.dumps(self.config, indent=4))
        if "OPM-live-mode" not in self.mmc.getLoadedDevices():
            load_demo_live_controls(self.mmc, "0-Standard")

    def _acquisition_is_running(self) -> bool:
        """Return whether an MDA runner or its application-owned thread is active.

        Returns
        -------
        bool
            Whether acquisition work still prevents safe resource teardown.
        """
        runner_active = bool(self.mmc is not None and self.mmc.mda.is_running())
        thread_active = bool(
            self._opm_mda_thread is not None and self._opm_mda_thread.is_alive()
        )
        return runner_active or thread_active

    def _stop_app_timers(self) -> None:
        """Stop periodic GUI callbacks before owned resources are released."""
        for timer in (
            self._picard_state_timer,
            self._mda_preview_timer,
            self._mda_state_timer,
        ):
            if timer is not None:
                timer.stop()

    def request_shutdown(self) -> bool:
        """Request safe application shutdown.

        Returns
        -------
        bool
            ``True`` when the window may close now. ``False`` while an active
            acquisition is being canceled; the window will close automatically
            after its worker thread exits.
        """
        if self._shutdown_complete:
            return True

        self._stop_app_timers()
        if self._acquisition_is_running():
            if self.opm_engine is not None:
                self.opm_engine.request_safe_stop()
            if self.mmc is not None:
                self.mmc.mda.cancel()
            self.info(
                "OPM SHUTDOWN WAITING",
                "Canceling the active acquisition at a safe event boundary.",
                "The window will close automatically after hardware teardown.",
            )
            self._start_shutdown_polling()
            return False

        self.shutdown()
        return True

    def _start_shutdown_polling(self) -> None:
        """Poll without blocking the GUI until the acquisition thread exits."""
        if self._shutdown_poll_timer is None:
            self._shutdown_poll_timer = QTimer(self.win)
            self._shutdown_poll_timer.setInterval(100)
            self._shutdown_poll_timer.timeout.connect(self._continue_shutdown)
        if not self._shutdown_poll_timer.isActive():
            self._shutdown_poll_timer.start()

    def _continue_shutdown(self) -> None:
        """Finish a deferred shutdown once acquisition cleanup has returned."""
        if self._acquisition_is_running():
            return
        if self._shutdown_poll_timer is not None:
            self._shutdown_poll_timer.stop()
        self.shutdown()
        if self.win is not None:
            QTimer.singleShot(0, self.win.close)

    def _cleanup(self, label: str, callback: Callable[..., Any]) -> None:
        """Run one best-effort resource cleanup without skipping later ones."""
        try:
            callback()
        except Exception as exc:
            self.warning("OPM CLEANUP WARNING", f"{label}: {exc}")

    def shutdown(self) -> None:
        """Release every application-owned resource exactly once."""
        if self._shutdown_complete or self._shutdown_in_progress:
            return
        if self._acquisition_is_running():
            self.request_shutdown()
            return

        self._shutdown_in_progress = True
        self.info("OPM SHUTDOWN", "Releasing application resources.")
        try:
            self._stop_app_timers()
            if self._shutdown_poll_timer is not None:
                self._shutdown_poll_timer.stop()

            for signal, callback in self._core_signal_connections:
                self._cleanup(
                    "disconnect core signal", partial(signal.disconnect, callback)
                )
            self._core_signal_connections.clear()

            if (
                self._previous_mda_engine is not None
                and self.mmc.mda.engine is self.opm_engine
            ):
                # The native core cannot expose core -> engine -> controller ->
                # core references to Python's garbage collector.
                self._cleanup(
                    "restore previous MDA engine",
                    partial(self.mmc.register_mda_engine, self._previous_mda_engine),
                )
            self._previous_mda_engine = None

            if self.mmc is not None and self.mmc.isSequenceRunning():
                self._cleanup(
                    "stop live camera sequence",
                    self.mmc.stopSequenceAcquisition,
                )
                self._cleanup("clear camera buffer", self.mmc.clearCircularBuffer)
            viewer_cleanup = getattr(self.win, "_opm_acquisition_viewer_cleanup", None)
            if viewer_cleanup is not None:
                self._cleanup("release acquisition viewers", viewer_cleanup.dispose_all)
            if self.data_handler is not None:
                if self._opm_mda_thread is not None:
                    self._cleanup(
                        "finalize acquisition writer",
                        self.data_handler.finalize_pending,
                    )
                self._cleanup("close acquisition writer", self.data_handler.close)
                self.data_handler = None
            if self.opm_nidaq is not None:
                self._cleanup("reset NI-DAQ outputs", self.opm_nidaq.reset_outputs)
            self._cleanup("restore Live camera readout", self._release_live_readout)
            if self.fluidics_widget is not None:
                self._cleanup("close manual fluidics", self.fluidics_widget.shutdown)
            if self.elveflow_device is not None:
                self._cleanup("stop SDK fluidics", self.elveflow_device.shutdown)
                label = fluidics_settings(self.config)["pump_device"]
                if label in self.mmc.getLoadedDevices():
                    self._cleanup(
                        "unload SDK fluidics", partial(self.mmc.unloadDevice, label)
                    )
                self.elveflow_device = None
            if self.opm_picard_shutter is not None:
                self._cleanup(
                    "close Picard shutter",
                    self.opm_picard_shutter.shutDown,
                )
            if self.opm_ao_mirror is not None:
                self._cleanup("disconnect AO mirror", self.opm_ao_mirror.disconnect)
            if self._simulation is not None:
                self._cleanup("release simulated devices", self._simulation.close)
                self._simulation = None

            scratch_count = len(self._stage_explorer_scratch_dirs)
            if scratch_count:
                self.info(
                    "OPM SHUTDOWN",
                    f"Removing {scratch_count} Stage Explorer scratch dataset(s).",
                )
            while self._stage_explorer_scratch_dirs:
                scratch_dir = self._stage_explorer_scratch_dirs.pop()
                self._cleanup(
                    f"remove Stage Explorer scratch data {scratch_dir.name}",
                    scratch_dir.cleanup,
                )
            if self._demo_config_dir is not None:
                self._cleanup("remove demo settings", self._demo_config_dir.cleanup)
                self._demo_config_dir = None

            AOMirror.reset_instance()
            OPMNIDAQ.reset_instance()
            PicardShutter.reset_instance()
            self._opm_mda_thread = None
            self.info("OPM SHUTDOWN COMPLETE", "Application resources released.")
        finally:
            self._shutdown_in_progress = False
            self._shutdown_complete = True

    def disable_native_mda_channels(self) -> None:
        """Disable native MDA channels because OPM settings own channel setup."""
        tabs = self.mda_widget.tab_wdg
        channels = tabs.channels
        channel_index = tabs.indexOf(channels)
        explanation = "Configure acquisition channels in OPM Settings."

        tabs.setChecked(channels, False)
        channels.setEnabled(False)
        tabs.setTabText(channel_index, "Channels (use OPM Settings)")
        tabs.setTabToolTip(channel_index, explanation)
        tabs.setTabEnabled(channel_index, False)

        channel_checkbox = tabs.tabBar().tabButton(
            channel_index, QTabBar.ButtonPosition.LeftSide
        )
        if channel_checkbox is not None:
            channel_checkbox.setChecked(False)
            channel_checkbox.setEnabled(False)
            channel_checkbox.setToolTip(explanation)

    def configure_absolute_mda_z_bounds(self) -> None:
        """Expose only native absolute Z bounds; OPM owns the slab spacing."""
        z_plan = self.mda_widget.z_plan
        z_plan.setMode("top_bottom")
        z_plan.setGoUp(True)
        for button in (z_plan._btn_range, z_plan._button_above_below):
            button.hide()
            button.setEnabled(False)
        explanation = (
            "OPM determines slab spacing and order from the acquisition geometry."
        )
        for control in (
            z_plan.step,
            z_plan.steps,
            z_plan._use_suggested_btn,
            *z_plan._direction_group.buttons(),
        ):
            control.setEnabled(False)
            control.setToolTip(explanation)
        z_plan.setToolTip(
            "Absolute top/bottom bounds of a top-level grid. " + explanation
        )

    def configure_transposed_mda_grid_bounds(self) -> None:
        """Map camera-oriented grid controls onto the physical XY stage axes."""
        grid_widget = self.mda_widget.grid_plan
        bounds_control = getattr(grid_widget, "_core_xy_bounds", None)
        if bounds_control is None:
            self.warning(
                "MDA GRID AXIS MAPPING",
                "Could not find the native XY bounds control.",
            )
            return

        button_mapping = {
            "btn_top": (True, None),
            "btn_bottom": (False, None),
            "btn_left": (None, True),
            "btn_right": (None, False),
            "btn_top_left": (True, True),
            "btn_top_right": (True, False),
            "btn_bottom_left": (False, True),
            "btn_bottom_right": (False, False),
        }
        for button_name, (top, left) in button_mapping.items():
            button = getattr(bounds_control, button_name)
            try:
                button.clicked.disconnect()
            except (RuntimeError, TypeError):
                pass
            button.clicked.connect(
                partial(
                    self._mark_or_visit_transposed_grid_bound,
                    bounds_control,
                    top=top,
                    left=left,
                )
            )

        self.debug(
            "MDA GRID AXIS MAPPING",
            "Top/bottom records physical X (ASI fast axis).",
            "Left/right records physical Y (tile axis).",
        )

    def _mark_or_visit_transposed_grid_bound(
        self,
        bounds_control: Any,
        _checked: bool = False,
        *,
        top: bool | None = None,
        left: bool | None = None,
    ) -> None:
        """Mark or visit one camera-oriented bound using swapped stage axes.

        Parameters
        ----------
        bounds_control : widget
            Grid bounds editor with mark/visit mode and four coordinate controls.
        _checked : bool
            Unused clicked signal argument.
        top : bool or None
            True selects top (physical X), False bottom, None leaves X unchanged.
        left : bool or None
            True selects left (physical Y), False right, None leaves Y unchanged.
        """
        xy_stage = self.mmc.getXYStageDevice()
        current_x = float(self.mmc.getXPosition(xy_stage))
        current_y = float(self.mmc.getYPosition(xy_stage))

        if bounds_control.go_middle.isChecked():
            target_x = (
                current_x
                if top is None
                else float(
                    bounds_control.top.value() if top else bounds_control.bottom.value()
                )
            )
            target_y = (
                current_y
                if left is None
                else float(
                    bounds_control.left.value()
                    if left
                    else bounds_control.right.value()
                )
            )
            self.mmc.setXYPosition(xy_stage, target_x, target_y)
            self.mmc.waitForDevice(xy_stage)
            return

        if top is not None:
            (bounds_control.top if top else bounds_control.bottom).setValue(current_x)
        if left is not None:
            (bounds_control.left if left else bounds_control.right).setValue(current_y)

        self.debug(
            "MDA GRID BOUND UPDATED",
            f"top / bottom (physical X): "
            f"{bounds_control.top.value()} / {bounds_control.bottom.value()}",
            f"left / right (physical Y): "
            f"{bounds_control.left.value()} / {bounds_control.right.value()}",
        )

    def initialize_hardware(self) -> None:
        """Instantiate OPM hardware controllers and put them in startup states."""
        # ------------------------------------------------------------------------------#
        # AO mirror
        # ------------------------------------------------------------------------------#

        self.opm_ao_mirror = AOMirror.from_config(
            self.config["AOMirror"], simulate=self.simulate_hardware
        )
        self.debug(
            "AO MIRROR INITIALIZED",
            f"System flat: {self.config['AOMirror']['wfc_flat_path']}",
            "Startup state: system flat voltage applied",
        )

        # ------------------------------------------------------------------------------#
        # NIDAQ
        # ------------------------------------------------------------------------------#

        self.opm_nidaq = OPMNIDAQ(
            name=str(self.config["NIDAQ"]["name"]),
            scan_type=str(self.config["NIDAQ"]["scan_type"]),
            exposure_ms=float(self.config["Camera"]["exposure_ms"]),
            laser_blanking=bool(self.config["acq_config"]["DAQ"]["laser_blanking"]),
            image_mirror_calibration=float(
                self.config["NIDAQ"]["image_mirror_calibration"]
            ),
            projection_mirror_calibration=float(
                self.config["NIDAQ"]["projection_mirror_calibration"]
            ),
            image_mirror_neutral_v=float(
                self.config["NIDAQ"]["image_mirror_neutral_v"]
            ),
            projection_mirror_neutral_v=float(
                self.config["NIDAQ"]["projection_mirror_neutral_v"]
            ),
            image_mirror_step_um=float(self.config["NIDAQ"]["image_mirror_step_um"]),
            verbose=bool(self.config["NIDAQ"]["verbose"]),
            simulate=self.simulate_hardware,
        )
        self.opm_nidaq.reset()

        self.debug(
            "NIDAQ INITIALIZED",
            f"Name: {self.config['NIDAQ']['name']}",
        )

        # ------------------------------------------------------------------------------#
        # O2-O3 laser shutter
        # ------------------------------------------------------------------------------#

        self.opm_picard_shutter = PicardShutter(
            int(self.config["O2O3-autofocus"]["shutter_id"]),
            verbose=True,
            simulate=self.simulate_hardware,
        )
        self.opm_picard_shutter.closeShutter()

        self.debug(
            "O2-O3 SHUTTER INITIALIZED",
            f"Shutter id: {self.config['O2O3-autofocus']['shutter_id']}",
            "Startup state: closed",
        )

    def connect_signals(self) -> None:
        """Connect Micro-Manager and OPM widget signals to controller methods."""
        self.opm_settings_widget.settings_changed.connect(self.update_config_snapshot)
        self.opm_settings_widget.run_requested.connect(self.run_opm_acquisition)
        self.opm_settings_widget.stop_requested.connect(self.request_opm_stop)
        self.iterative_widget.label_requested.connect(self.run_initial_fluidics)
        self.iterative_widget.run_requested.connect(self.run_iterative_experiment)
        self.iterative_widget.stop_requested.connect(self.request_opm_stop)
        self.win.get_dock_widget(FLUIDICS_WIDGET_KEY).closed.connect(
            self.fluidics_widget.stop_flow
        )
        self.opm_settings_widget.picard_shutter_requested.connect(
            self.set_picard_shutter_open
        )
        self.sync_picard_shutter_button()
        self._picard_state_timer = QTimer(self.win)
        self._picard_state_timer.setInterval(100)
        self._picard_state_timer.timeout.connect(self.sync_picard_shutter_button)
        self._picard_state_timer.start()

        # The OPM writer owns its live data stream rather than registering as
        # pymmcore-plus's native sink.  Attach that stream to the MDA viewer as
        # soon as its first frame establishes the array shape.
        self._mda_preview_timer = QTimer(self.win)
        self._mda_preview_timer.setInterval(OPM_PREVIEW_INTERVAL_MS)
        self._mda_preview_timer.timeout.connect(self.sync_opm_mda_preview)
        self._mda_preview_timer.start()

        # Keep post-MDA live-state recovery responsive independently of the much
        # slower, intentionally throttled NDV data refresh.
        self._mda_state_timer = QTimer(self.win)
        self._mda_state_timer.setInterval(50)
        self._mda_state_timer.timeout.connect(self.sync_live_button_state)
        self._mda_state_timer.timeout.connect(self.restore_live_preview_after_mda)
        self._mda_state_timer.timeout.connect(
            self.sync_stage_explorer_acquisition_footprint
        )
        self._mda_state_timer.timeout.connect(self._poll_iterative_state)
        self._mda_state_timer.start()

        viewers_manager = getattr(self.win, "_viewers_manager", None)
        if viewers_manager is not None:
            install_acquisition_viewer_cleanup(self.win)
            configure_preview = partial(_configure_live_preview, controller=self)
            viewers_manager.previewViewerCreated.connect(configure_preview)
            configure_preview(viewers_manager._current_image_preview)

        stage_explorer_action = self.win.get_action(WidgetAction.STAGE_EXPLORER)
        stage_explorer_action.triggered.connect(
            self._schedule_stage_explorer_configuration
        )
        self._schedule_stage_explorer_configuration()

        # Track Core connections because the provided core can outlive this window.
        events = self.mmc.events
        mda_events = self.mmc.mda.events
        settings = self.opm_settings_widget
        settings.live_table = self.win.get_widget(WidgetAction.CONFIG_GROUPS).table_wdg
        settings.refresh_live_confocal()
        self._core_signal_connections = [
            (events.systemConfigurationLoaded, self._reload_fluidics),
            (events.systemConfigurationLoaded, settings.refresh_live_confocal),
            (events.configDefined, settings.refresh_live_confocal),
            (mda_events.sequenceFinished, self._on_mda_sequence_finished),
            (mda_events.sequenceStarted, self._on_mda_sequence_started),
            (mda_events.eventStarted, self.iterative_widget.on_event_started),
            (
                mda_events.sequenceFinished,
                self.opm_settings_widget.set_acquisition_idle,
            ),
            (events.configSet, self._on_live_controls_changed),
            (events.exposureChanged, self._on_live_controls_changed),
            (events.exposureChanged, self._schedule_live_preview_refresh_interval),
            (
                events.continuousSequenceAcquisitionStarting,
                self.setup_preview_mode_callback,
            ),
            (
                events.continuousSequenceAcquisitionStarted,
                self._on_live_sequence_started,
            ),
            (events.sequenceAcquisitionStopped, self._on_live_sequence_stopped),
        ]
        for device, prop in (
            (self.config["Camera"]["camera_id"], "Exposure"),
            ("ImageGalvoMirrorRange", "Position"),
            ("OPM-live-mode", "Label"),
            ("ImageCameraCrop", "Label"),
            ("Laser", "Label"),
        ):
            self._core_signal_connections.append(
                (
                    events.devicePropertyChanged(device, prop),
                    self._on_live_controls_changed,
                )
            )
        for signal, callback in self._core_signal_connections:
            signal.connect(callback)
        self.update_live_state()

        self.opm_settings_widget.cmbx_ao_starting_correction.currentIndexChanged.connect(
            self.update_ao_mirror_state
        )

        self.debug(
            "SIGNALS CONNECTED",
            "OPM settings -> in-memory acquisition snapshot",
            "OPM run button -> OPM acquisition",
            "OPM STOP button -> cooperative software-boundary stop",
            "Picard shutter button -> O2-O3 shutter state",
            "MMCore live settings -> camera and DAQ update",
            "AO starting correction -> update_ao_mirror_state",
            "continuousSequenceAcquisitionStarting -> setup_preview_mode_callback",
            "Live start/stop -> suspend/restore Stage Explorer polling",
        )

    def sync_opm_mda_preview(self, force: bool = False) -> None:
        """Attach and periodically refresh the OPM stream in the MDA viewer.

        Parameters
        ----------
        force : bool
            Refresh even when no additional frame has arrived. Used to leave the
            viewer synchronized with the completed acquisition.
        """
        if not self._opm_acquisition_active and not force:
            return
        handler = self.data_handler
        if handler is None:
            return

        viewers_manager = getattr(self.win, "_viewers_manager", None)
        viewer = getattr(viewers_manager, "_active_mda_viewer", None)
        if viewer is None:
            return

        if viewer.data_wrapper is None or self._opm_preview_path != handler.path:
            view = handler.get_view()
            if view is None:
                return

            viewer.data = view
            self._opm_preview_path = handler.path
            self.info(
                "OPM MDA PREVIEW READY",
                "Displaying the complete dimensional OPM acquisition",
                f"Refresh interval: {OPM_PREVIEW_INTERVAL_MS} ms",
            )

        wrapper = viewer.data_wrapper
        if wrapper is None:
            return

        frame_count, latest_index = handler.get_preview_state()
        if not force and frame_count <= self._opm_preview_last_frame:
            return

        try:
            current_index = viewer.display_model.current_index
            current_index.update(
                (axis, index)
                for axis, index in latest_index.items()
                if axis in current_index
            )
            wrapper.data_changed.emit()
        except Exception:
            # The user may close the viewer between the timer lookup and refresh.
            return
        self._opm_preview_last_frame = frame_count

    def _set_mda_follow_acquisition(self, enabled: bool) -> None:
        """Enable or disable pymmcore-gui's per-frame NDV refresh callback."""
        viewers_manager = getattr(self.win, "_viewers_manager", None)
        if viewers_manager is not None:
            viewers_manager._follow_acquisition = enabled

    def _existing_stage_explorer(self) -> StageExplorer | None:
        """Return the Explorer dock's widget without creating it."""
        try:
            return self.win.get_widget(WidgetAction.STAGE_EXPLORER, create=False)
        except (KeyError, RuntimeError):
            return None

    def _set_stage_explorer_frame_updates(self, enabled: bool) -> None:
        """Use the widget's idempotent MDA frame subscription property."""
        if (explorer := self._configure_stage_explorer()) is not None:
            explorer.mda_frame_updates_enabled = enabled

    def _set_stage_explorer_position_polling(self, enabled: bool) -> None:
        """Suspend Explorer's serial position queries during an OPM acquisition."""
        if enabled:
            previous = self._stage_explorer_polling_was_enabled
            if previous is None:
                return
            self._stage_explorer_polling_was_enabled = None
        elif self._stage_explorer_polling_was_enabled is not None:
            return

        if (explorer := self._existing_stage_explorer()) is None:
            return

        if enabled:
            if bool(explorer.poll_stage_position) != previous:
                explorer.poll_stage_position = previous
            return

        previous = bool(explorer.poll_stage_position)
        self._stage_explorer_polling_was_enabled = previous
        if previous:
            explorer.poll_stage_position = False

    def _set_acquisition_view_updates(self, enabled: bool) -> None:
        """Switch native viewer updates and stage polling together for OPM MDA."""
        self._set_mda_follow_acquisition(enabled)
        self._set_stage_explorer_frame_updates(enabled)
        self._set_stage_explorer_position_polling(enabled)
        if not enabled:
            self._opm_preview_last_frame = -1
            self._opm_scan_footprint_active = False

    def _on_live_sequence_started(self) -> None:
        """Stop Stage Explorer hardware polling while Live owns the camera loop."""
        if not self.mmc.mda.is_running():
            self._set_stage_explorer_position_polling(False)
            self._schedule_live_preview_refresh_interval()

    def _schedule_live_preview_refresh_interval(self, *_args: object) -> None:
        """Apply throttling after upstream preview slots finish starting timers."""
        QTimer.singleShot(0, self._set_live_preview_refresh_interval)

    def _set_live_preview_refresh_interval(self, *_args: object) -> None:
        """Coalesce fast camera frames into a responsive native Live display."""
        if (
            not self.mmc.isSequenceRunning()
            or self.mmc.mda.is_running()
            or self._opm_acquisition_active
        ):
            return
        viewers_manager = getattr(self.win, "_viewers_manager", None)
        preview_dock = getattr(viewers_manager, "_current_image_preview", None)
        preview = preview_dock.widget() if preview_dock is not None else None
        if preview is None or not hasattr(preview, "_timer_id"):
            return

        exposure_ms = max(1, round(float(self.mmc.getExposure())))
        interval_ms = max(LIVE_DISPLAY_INTERVAL_MS, exposure_ms)
        timer_id = preview._timer_id
        if timer_id is not None:
            preview.killTimer(timer_id)
        preview._timer_id = preview.startTimer(
            interval_ms,
            Qt.TimerType.PreciseTimer,
        )
        preview._opm_refresh_interval_ms = interval_ms

    def _on_live_sequence_stopped(self, _camera_label: str | None = None) -> None:
        """Release Live resources and restore Explorer polling."""
        if self._acquisition_is_running() or self._opm_acquisition_active:
            return
        if self.opm_nidaq is not None:
            try:
                self.opm_nidaq.reset_outputs()
            except Exception as exc:
                self.warning("LIVE STOP WARNING", f"DAQ cleanup failed: {exc}")
        try:
            self.mmc.clearCircularBuffer()
        except RuntimeError as exc:
            self.warning("LIVE STOP WARNING", f"Camera buffer cleanup failed: {exc}")
        self._set_stage_explorer_position_polling(True)

    def sync_live_button_state(self) -> None:
        """Clear a stale live-button highlight after an MDA camera sequence."""
        if self.mmc.mda.is_running() or self.mmc.isSequenceRunning():
            return

        live_action = self.win.get_action(CoreAction.TOGGLE_LIVE)
        if live_action.isChecked():
            live_action.setChecked(False)

    def suspend_live_preview_for_mda(self) -> None:
        """Prevent the live preview timer from consuming MDA camera frames."""
        if self.mmc.isSequenceRunning():
            self.mmc.stopSequenceAcquisition()
        self._release_live_readout()
        self._live_exposure_before_mda = self.mmc.getExposure()
        self._set_stage_explorer_position_polling(False)

        live_action = self.win.get_action(CoreAction.TOGGLE_LIVE)
        live_action.setChecked(False)
        controls = [live_action, self.win.get_action(CoreAction.SNAP)]
        if (explorer := self._existing_stage_explorer()) is not None:
            controls.append(explorer.toolBar().poll_stage_action)
        controls.extend(self.win.findChildren(OCToolBar))
        for key in (
            WidgetAction.CONFIG_GROUPS,
            WidgetAction.PROP_BROWSER,
            WidgetAction.STAGE_CONTROL,
            WidgetAction.CAMERA_ROI,
        ):
            controls.append(self.win.get_action(key))
            try:
                controls.append(self.win.get_widget(key, create=False))
            except KeyError:
                pass
        self._suspended_hardware_controls = {
            control: control.isEnabled() for control in controls
        }
        for control in controls:
            control.setEnabled(False)
        viewers_manager = getattr(self.win, "_viewers_manager", None)
        preview_dock = getattr(viewers_manager, "_current_image_preview", None)
        preview = preview_dock.widget() if preview_dock is not None else None
        if preview is None:
            return

        preview._on_streaming_stop()
        try:
            self.mmc.events.sequenceAcquisitionStarted.disconnect(
                preview._on_streaming_start
            )
        except (RuntimeError, TypeError):
            return
        self._suspended_live_preview = preview

    def restore_live_preview_after_mda(self, force: bool = False) -> None:
        """Reconnect a suspended live preview after the OPM MDA thread exits.

        Parameters
        ----------
        force : bool
            Restore controls immediately after a failed dispatch, without waiting
            for an acquisition thread to start.
        """
        if not force and (
            self._opm_mda_thread is None or self._opm_mda_thread.is_alive()
        ):
            return

        if (
            self._opm_mda_thread is not None
            and not self._opm_mda_thread.is_alive()
            and self.data_handler is not None
        ):
            # The upstream relay is joined by the worker, but its stop signal
            # can arrive before the final notification is enqueued.
            try:
                self.data_handler.finalize_pending()
            except Exception as exc:
                self.warning("ACQUISITION FINALIZATION FAILED", str(exc))
            # A short acquisition may finish before the writer's first frame.
            if self.data_handler.get_preview_state()[0] > self._opm_preview_last_frame:
                self.sync_opm_mda_preview(force=True)

        preview = self._suspended_live_preview
        if preview is not None:
            self._cleanup(
                "reconnect live preview",
                partial(
                    self.mmc.events.sequenceAcquisitionStarted.connect,
                    preview._on_streaming_start,
                ),
            )
        for control, enabled in self._suspended_hardware_controls.items():
            try:
                control.setEnabled(enabled)
            except RuntimeError:
                # A dock may have been destroyed during the acquisition.
                pass
        self._suspended_live_preview = None
        self._live_exposure_before_mda = None
        self._suspended_hardware_controls.clear()
        self._opm_mda_thread = None
        self._set_stage_explorer_position_polling(True)

    @contextmanager
    def _mda_handoff(
        self,
        handler: OpmDataHandler | IterativeDataHandler | None,
        *,
        opm_acquisition: bool,
    ) -> Iterator[None]:
        """Transfer hardware ownership to one MDA, rolling back a failed dispatch.

        Parameters
        ----------
        handler : OpmDataHandler or None
            Writer for a saved OPM acquisition; previews and immediate AO have
            no OPM image writer.
        opm_acquisition : bool
            Use OPM viewer updates and cooperative STOP rather than the native
            Stage Explorer preview lifecycle.

        Yields
        ------
        None
            Hardware and controls prepared for the caller to dispatch its MDA.
        """
        # A finished worker may still be awaiting the GUI timer's cleanup.
        # Finalize its writer before replacing it with the next acquisition's.
        self.restore_live_preview_after_mda()
        self.data_handler = handler
        self._opm_preview_path = None
        try:
            self.opm_engine.set_config(self.config)
            self.opm_engine.set_tile_retry_prepare(
                handler.prepare_tile_retry if handler is not None else None
            )
            if handler is not None:
                handler.set_finish_reason_getter(
                    lambda: self.mmc.mda.status.finish_reason
                )
            self.suspend_live_preview_for_mda()
            self.opm_engine.clear_safe_stop()
            if opm_acquisition:
                self._set_acquisition_view_updates(False)
                self._opm_acquisition_active = True
            self.opm_settings_widget.set_acquisition_running(True)
            self.opm_settings_widget.stop_button.setEnabled(opm_acquisition)
            yield
        except Exception as exc:
            self._rollback_mda_handoff(exc, opm_acquisition=opm_acquisition)
            raise

    def _rollback_mda_handoff(self, error: Exception, *, opm_acquisition: bool) -> None:
        """Release hardware, writer, and controls after a dispatch failure.

        Parameters
        ----------
        error : Exception
            Exception that prevented the acquisition from starting.
        opm_acquisition : bool
            Whether OPM-specific viewer updates were suspended for the dispatch.
        """
        if self.mmc.isSequenceRunning():
            self._cleanup(
                "stop failed dispatch camera", self.mmc.stopSequenceAcquisition
            )
        self._cleanup("reset failed dispatch DAQ", self.opm_nidaq.reset_outputs)
        self._cleanup("clear camera buffer", self.mmc.clearCircularBuffer)
        self._opm_acquisition_active = False
        self._opm_scan_footprint_active = False
        self.opm_engine.clear_safe_stop()
        self.opm_engine.set_tile_retry_prepare(None)
        self.opm_engine.set_iterative_output(None)
        if opm_acquisition:
            self._cleanup(
                "restore acquisition viewers",
                partial(self._set_acquisition_view_updates, True),
            )
            self._cleanup(
                "restore Explorer footprint", self.refresh_stage_explorer_footprint
            )
        if self.data_handler is not None:
            self._cleanup(
                "finalize failed dispatch writer",
                partial(self.data_handler.abort_dispatch, error),
            )
            self.data_handler = None
        self._cleanup(
            "restore live controls",
            partial(self.restore_live_preview_after_mda, force=True),
        )
        self._cleanup(
            "unlock OPM settings", self.opm_settings_widget.set_acquisition_idle
        )

    def set_picard_shutter_open(self, is_open: bool) -> None:
        """Apply a Picard shutter state requested by the settings widget.

        Parameters
        ----------
        is_open : bool
            Whether the user requested the shutter to be open.
        """
        if self.opm_picard_shutter is None:
            self.opm_settings_widget.set_picard_shutter_open(False)
            return

        try:
            if is_open:
                self.opm_picard_shutter.openShutter()
            else:
                self.opm_picard_shutter.closeShutter()
        except (RuntimeError, TimeoutError) as exc:
            self.warning("PICARD SHUTTER UPDATE FAILED", str(exc))
        finally:
            self.sync_picard_shutter_button()

        self.debug(
            "PICARD SHUTTER UPDATED",
            f"State: {self.opm_picard_shutter.state}",
        )

    def sync_picard_shutter_button(self) -> None:
        """Reflect the current Picard shutter state in the settings widget."""
        if self.opm_settings_widget is None or self.opm_picard_shutter is None:
            return
        state_name = str(self.opm_picard_shutter.state).rsplit(".", maxsplit=1)[-1]
        is_open = state_name.casefold() == "open"
        if self.opm_settings_widget.picard_shutter_button.isChecked() != is_open:
            self.opm_settings_widget.set_picard_shutter_open(is_open)

    def update_config_snapshot(self, config: dict) -> None:
        """Accept an immutable-at-dispatch snapshot from the OPM widget.

        Parameters
        ----------
        config : dict
            Complete OPM configuration represented by current GUI controls.
        """
        old_acq = self.config["acq_config"]
        new_acq = config["acq_config"]
        live_changed = (
            any(
                old_acq["camera_roi"][key] != new_acq["camera_roi"][key]
                for key in ("center_x", "center_y", "crop_x")
            )
            or old_acq["DAQ"]["laser_blanking"] != new_acq["DAQ"]["laser_blanking"]
            or old_acq.get("confocal_live") != new_acq.get("confocal_live")
        )
        self.config_store.replace(config)
        self.config["OPM"]["simulate_hardware"] = self.simulate_hardware
        if (
            self.opm_engine is not None
            and not self._acquisition_is_running()
            and not self._opm_acquisition_active
        ):
            self.opm_engine.set_config(self.config)
        if live_changed and self.mmc is not None:
            self._on_live_controls_changed()
        # An inactive Explorer always uses the physical camera FOV, so ordinary
        # settings edits cannot change its footprint.  Retiling every ROI on
        # each spin-box update is especially expensive for a 128-pixel crop.
        if self._opm_scan_footprint_active:
            self.refresh_stage_explorer_footprint()

    def refresh_stage_explorer_footprint(self) -> None:
        """Refresh an existing Explorer without creating its dock implicitly."""
        if (explorer := self._configure_stage_explorer()) is not None:
            _refresh_stage_explorer_display_footprint(explorer)

    def _schedule_stage_explorer_configuration(self, *_args: object) -> None:
        """Configure an Explorer after pymmcore-gui has created its dock."""
        QTimer.singleShot(0, self._configure_stage_explorer)

    def _configure_stage_explorer(self) -> StageExplorer | None:
        """Attach OPM behavior and return the existing Explorer, if present."""
        explorer = self._existing_stage_explorer()
        if explorer is not None:
            _connect_stage_explorer_to_mda(explorer, self.mda_widget)
        return explorer

    def _on_live_controls_changed(self, *_args: object) -> None:
        """Do not let GUI property signals reconfigure an active MDA camera."""
        if (
            not self._shutdown_in_progress
            and not self._shutdown_complete
            and not self._acquisition_is_running()
            and not self._opm_acquisition_active
        ):
            try:
                self.update_live_state()
            except (RuntimeError, ValueError) as exc:
                self.warning("LIVE CONFIGURATION FAILED", str(exc))

    def update_live_state(self) -> None:
        """Apply one non-reentrant live camera and DAQ configuration update."""
        if self._updating_live_state:
            self.debug(
                "LIVE STATE SKIPPED",
                "A camera/DAQ configuration update is already in progress.",
            )
            return
        self._updating_live_state = True
        try:
            self._update_live_state_once()
        finally:
            self._updating_live_state = False

    def _release_live_readout(self) -> None:
        """Restore AREA settings without recursively processing property changes."""
        updating = self._updating_live_state
        self._updating_live_state = True
        try:
            self._live_plan = self._live_timing = None
            self._live_readout.close()
        finally:
            self._updating_live_state = updating

    def _notify_live_timing(
        self, span: float, exposure_ms: float, timing: ConfocalTiming | str | None
    ) -> None:
        """Send camera readback to the optional GUI from either acquisition thread."""
        if self.opm_settings_widget is not None:
            self.opm_settings_widget.live_timing_changed.emit(
                span, self.mmc.getPixelSizeUm(), exposure_ms, timing
            )

    def _update_live_state_once(self) -> None:
        """Apply live camera, DAQ, and channel state after MM config changes.

        The callback may temporarily stop continuous sequence acquisition while
        the DAQ waveform and camera settings are updated, then restart preview.

        """
        daq_config = self.config["acq_config"]["DAQ"]
        camera_roi = self.config["acq_config"]["camera_roi"]

        if "OPM-live-mode" not in set(self.mmc.getLoadedDevices()):
            self.debug(
                "LIVE STATE SKIPPED",
                "The active Micro-Manager configuration has no OPM-live-mode device.",
            )
            return

        opm_mode = self.mmc.getProperty("OPM-live-mode", "Label")
        if opm_mode == "0-Standard":
            scan_type = "2d"
        elif opm_mode in ("1-Projection", "2-Confocal Projection"):
            scan_type = "projection"
        else:
            self.warning("UNKNOWN LIVE MODE", f"OPM-live-mode: {opm_mode}")
            return

        camera = str(self.config["Camera"]["camera_id"])
        image_mirror_range_um = np.round(
            float(self.mmc.getProperty("ImageGalvoMirrorRange", "Position")),
            0,
        )

        active_channel_id = self.mmc.getProperty("Laser", "Label")
        selected_channels = COMBINED_CHANNELS.get(
            active_channel_id, (active_channel_id,)
        )
        channel_states = [
            channel_id in selected_channels
            for channel_id in self.config["OPM"]["channel_ids"]
        ]

        # During progressive readout the camera reports the slit integration.
        # Keep the projection duration until the user edits the exposure.
        timing = self._live_timing
        camera_ms = float(self.mmc.getExposure())
        row_unchanged = (
            timing is not None and abs(camera_ms - timing.exposure_ms) <= 0.0001
        )
        exposure_ms = (
            self._live_plan.projection_ms
            if row_unchanged and self._live_plan is not None
            else round(camera_ms, 1)
        )
        if scan_type == "projection" and exposure_ms < MIN_PROJECTION_EXPOSURE:
            self.warning(
                "PROJECTION EXPOSURE TOO LOW",
                f"Requested exposure: {exposure_ms} ms",
                f"Defaulting to {DEFAULT_PROJECTION_EXPOSURE} ms",
            )
            exposure_ms = DEFAULT_PROJECTION_EXPOSURE

        restart_sequence = self.mmc.isSequenceRunning()
        try:
            plan = (
                plan_confocal(
                    self.config,
                    image_mirror_range_um,
                    self.mmc.getPixelSizeUm(),
                    exposure_ms,
                )
                if opm_mode == "2-Confocal Projection"
                else None
            )
            camera_changed = timing and (
                tuple(self.mmc.getROI()) != timing.roi or not row_unchanged
            )
            if plan != self._live_plan or camera_changed:
                if restart_sequence:
                    self.mmc.stopSequenceAcquisition()
                self._release_live_readout()
                if plan:
                    # The readout context restores this exposure on exit or MDA handoff.
                    if round(self.mmc.getExposure(), 1) != exposure_ms:
                        apply_camera_settings(self.mmc, camera, exposure_ms=exposure_ms)
                    self._live_timing = self._live_readout.enter_context(
                        confocal_readout(self.mmc, self.opm_nidaq, plan)
                    )
                    self._live_plan = plan
        except (RuntimeError, ValueError) as exc:
            if self.mmc.isSequenceRunning():
                self.mmc.stopSequenceAcquisition()
            self._release_live_readout()
            self._notify_live_timing(image_mirror_range_um, exposure_ms, str(exc))
            raise
        timing = self._live_timing
        self._notify_live_timing(image_mirror_range_um, exposure_ms, timing)

        # Set the acquisition parameters
        self.opm_nidaq.set_acquisition_params(
            scan_type=scan_type,
            channel_states=channel_states,
            image_mirror_range_um=timing.sweep_um if timing else image_mirror_range_um,
            exposure_ms=timing.gate_ms if timing else exposure_ms,
            laser_blanking=True if timing else daq_config["laser_blanking"],
            simultaneous=active_channel_id in COMBINED_CHANNELS,
        )

        if timing:
            roi = timing.roi
        else:
            crop_y = (
                int(image_mirror_range_um / self.mmc.getPixelSizeUm())
                if scan_type == "projection"
                else int(self.mmc.getProperty("ImageCameraCrop", "Label"))
            )
            roi = tuple(
                camera_roi_from_center(
                    (camera_roi["center_x"], camera_roi["center_y"]),
                    (camera_roi["crop_x"], crop_y),
                )
            )
        roi_changed = tuple(self.mmc.getROI()) != roi
        # Hamamatsu returns quantized exposure readbacks; compare at the same
        # precision used to configure the preview waveform.
        exposure_changed = (
            timing is None and round(self.mmc.getExposure(), 1) != exposure_ms
        )
        if (
            not roi_changed
            and not exposure_changed
            and self.opm_nidaq.running()
            and self.opm_nidaq.programmed()
        ):
            return
        if self.mmc.isSequenceRunning():
            self.mmc.stopSequenceAcquisition()
        elif self.opm_nidaq.running():
            self.opm_nidaq.reset_outputs()

        apply_camera_settings(
            self.mmc,
            camera,
            roi=roi if roi_changed else None,
            exposure_ms=exposure_ms if exposure_changed else None,
        )
        if roi_changed:
            self.debug("CAMERA ROI UPDATED", f"ROI: {roi}")

        if exposure_changed:
            self.debug("CAMERA EXPOSURE UPDATED", f"Exposure: {exposure_ms} ms")

        self.debug(
            "LIVE STATE APPLIED",
            f"Sequence was running: {restart_sequence}",
            f"Scan type: {scan_type}",
            f"Channel states: {channel_states}",
            f"Image mirror range: {image_mirror_range_um} um",
            f"Exposure: {exposure_ms} ms",
            f"Laser blanking: {daq_config['laser_blanking']}",
        )

        # Start live preview
        if restart_sequence:
            self.setup_preview_mode_callback()
            self.mmc.startContinuousSequenceAcquisition()
            self.debug("LIVE PREVIEW RESTARTED")

    def update_ao_mirror_state(self) -> None:
        """Apply the AO mirror state selected in the OPM settings widget."""
        ao_mirror_state = (
            self.opm_settings_widget.cmbx_ao_starting_correction.currentText()
        )
        try:
            success = self.opm_ao_mirror.apply_correction(ao_mirror_state)
        except Exception as exc:
            self.warning("AO MIRROR UPDATE FAILED", f"{ao_mirror_state}: {exc}")
            return
        if not success:
            self.warning(
                "AO MIRROR UPDATE FAILED",
                f"Could not apply and verify mirror state: {ao_mirror_state}",
            )
            return

        self.debug("AO MIRROR STATE UPDATED", f"Mirror state: {ao_mirror_state}")

    def setup_preview_mode_callback(self, *, require_channel: bool = False) -> None:
        """Program the OPM NIDAQ waveform before continuous preview starts.

        Parameters
        ----------
        require_channel : bool
            Raise RuntimeError rather than returning if no laser is enabled.
        """
        # A stopped sequence may leave frames in MMCore's circular buffer.  If
        # retained, the GUI preview drains that backlog synchronously on restart.
        self.mmc.clearCircularBuffer()
        self.update_live_state()
        if not any(self.opm_nidaq.channel_states):
            if require_channel:
                raise RuntimeError(
                    "The active Micro-Manager Channel preset enables no OPM laser"
                )
            return
        try:
            if not self.opm_nidaq.programmed():
                self.opm_nidaq.prepare_waveforms()
                self.debug(
                    "PREVIEW DAQ REPROGRAMMED",
                    f"Channel states: {self.opm_nidaq.channel_states}",
                )
            else:
                self.debug("PREVIEW DAQ ALREADY PREPARED")
            if not self.opm_nidaq.running():
                self.opm_nidaq.start_waveform_playback()
        except Exception:
            self.opm_nidaq.reset_outputs()
            raise

    def prepare_stage_explorer_preview(self) -> None:
        """Arm the current config-group waveform for an Explorer MDA.

        Raises
        ------
        RuntimeError
            If the active Micro-Manager channel preset produces no DAQ channel
            or if the waveform cannot be programmed or started.
        """
        self.setup_preview_mode_callback(require_channel=True)

    def prepare_live_preview_after_mda(self) -> None:
        """Prepare stopped live-preview DAQ tasks on the MDA worker thread."""
        if self._live_exposure_before_mda is not None:
            self.mmc.setExposure(self._live_exposure_before_mda)
        self.update_live_state()
        if not any(self.opm_nidaq.channel_states):
            return

        self.opm_nidaq.prepare_waveforms()
        self.debug(
            "LIVE PREVIEW DAQ PREPARED",
            "Waveform is stopped and ready for the next Live request.",
        )

    def run_initial_fluidics(self) -> None:
        """Label the sample before imaging geometry or AO has been configured."""
        self._run_iterative_segment(initial_labeling=True)

    def run_iterative_experiment(self) -> None:
        """Continue at the current CSV row until SETUP or program completion."""
        self._run_iterative_segment(initial_labeling=False)

    def _run_iterative_segment(self, *, initial_labeling: bool) -> None:
        """Compile a checkpoint segment and dispatch it through the existing MDA."""
        if self._acquisition_is_running() or self._opm_acquisition_active:
            return
        widget = self.iterative_widget
        if widget is None or not widget.program or widget.cursor >= len(widget.program):
            return
        if self.fluidics_widget.busy:
            widget.status_label.setText(
                "Finish manual commands and stop flow in Fluidics Controller first."
            )
            return
        start = widget.cursor
        if initial_labeling and start != 0:
            return
        end = segment_end(widget.program, start)
        if initial_labeling:
            end = min(end, first_image_index(widget.program))
        if end == start:
            widget.status_label.setText(
                "The next row is IMAGE; configure imaging and run the experiment."
            )
            return
        handler = None
        try:
            self.update_config_snapshot(self.opm_settings_widget.acquisition_snapshot())
            config = deepcopy(self.config)
            config["Fluidics"] = {
                **fluidics_settings(config),
                **widget.hardware_snapshot(),
            }
            validator = FluidicsController(
                self.mmc, fluidics_settings(config), stop_requested=lambda: False
            )
            # Validate all later rows before the first labeling reagent is used.
            validator.validate_program(widget.program)
            imaging = any(step.command == "IMAGE" for step in widget.program[start:end])
            sequence = None
            output = None
            if start == 0:
                self._iterative_output_path = None
            if imaging:
                acquisition = config["acq_config"]
                if (
                    "now" in acquisition["AO"]["ao_mode"]
                    or "now" in acquisition["o2o3_mode"]
                ):
                    raise ValueError(
                        "Choose an acquisition AO/autofocus policy before IMAGE; run Optimize now separately."
                    )
                requested = self.mda_widget.prepare_mda()
                if requested is False:
                    return
                if not requested or str(requested) == "memory":
                    raise ValueError(
                        "Set a saved OME-Zarr output path in the MDA widget before IMAGE"
                    )
                output = self._iterative_output_path
                if output is None:
                    output = self.timestamped_output_path(Path(requested))
                # SETUP keeps the native ROI controls intact. Read their retained
                # geometry alongside the newly captured power/exposure settings.
                sequence = self.mda_widget.value()
                positions = self.mda_widget.tab_wdg.isChecked(
                    self.mda_widget.stage_positions
                )
                grid = self.mda_widget.tab_wdg.isChecked(self.mda_widget.grid_plan)
                if (
                    "timelapse" in acquisition["opm_mode"]
                    and not positions
                    and not grid
                ):
                    sequence = sequence.replace(stage_positions=())
            events, handler = build_iterative_events(
                self.mmc,
                config,
                sequence,
                widget.program,
                start=start,
                end=end,
                output=output,
            )
            if output is not None:
                self._iterative_output_path = output
                (output.parent / "iterative_program.json").write_text(
                    json.dumps(
                        {
                            "format": "merfish3d-wfacq",
                            "time_units": "minutes",
                            "pump_units": "uL/min",
                            "pump_backend": self.elveflow_device.config.backend
                            if self.elveflow_device
                            else "unavailable",
                            "pump_session_log": self.elveflow_device.status_snapshot()[
                                "event_log_path"
                            ]
                            if self.elveflow_device
                            else "",
                            "program": [step.to_dict() for step in widget.program],
                            "fluidics": config["Fluidics"],
                            "last_segment_start": start,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            self.update_config_snapshot(config)
            self.fluidics_widget.release_valves()
            self._iterative_end = end
            self.fluidics_widget.refresh()
            widget.set_busy(True, own_run=True)
            widget.status_label.setText(
                f"Running program rows {start + 1}-{end} through MDA."
            )
            with self._mda_handoff(handler, opm_acquisition=True):
                self.opm_engine.set_iterative_output(handler)
                self._opm_mda_thread = self.mmc.run_mda(events, output=handler)
        except Exception as exc:
            if handler is not None:
                self._cleanup(
                    "finalize iterative dispatch", partial(handler.abort_dispatch, exc)
                )
            self._iterative_end = None
            widget.set_busy(False)
            widget.status_label.setText(f"Experiment could not start: {exc}")
            self.warning("ITERATIVE EXPERIMENT NOT STARTED", str(exc))

    def _poll_iterative_state(self) -> None:
        """Update Qt controls after the MDA worker and writer relay both exit."""
        self.fluidics_widget.refresh()
        widget = self.iterative_widget
        if widget is None:
            return
        if self.elveflow_device is not None:
            status = self.elveflow_device.status_snapshot()
            widget.pump_status_label.setText(
                f"Pump ({self.elveflow_device.config.backend}): {status['connection_state']} / {status['mode']}; "
                f"{status['flow_ul_min']:.2f} µL/min; "
                f"recoveries: {status['recovery_count']}"
                + (f" — {status['fault']}" if status["fault"] else "")
            )
        running = self._acquisition_is_running() or self._opm_acquisition_active
        if self._iterative_end is not None and not running:
            end = self._iterative_end
            self._iterative_end = None
            widget.finish_segment(end, str(self.mmc.mda.status.finish_reason))
        else:
            widget.set_busy(running, own_run=self._iterative_end is not None)

    def run_opm_acquisition(self) -> None:
        """Prepare the standard MDA plan and dispatch it through OPM controls."""
        if self._acquisition_is_running() or self._opm_acquisition_active:
            return
        output = self.mda_widget.prepare_mda()
        if output is False:
            return
        self.custom_execute_mda(output)

    def request_opm_stop(self) -> None:
        """Request an OPM stop at the next software-controlled command."""
        if not self._opm_acquisition_active or self.opm_engine is None:
            self.opm_settings_widget.set_acquisition_idle()
            return
        if not self.opm_engine.request_safe_stop():
            return

        self.opm_settings_widget.set_stop_pending()
        self.info(
            "OPM STOP REQUESTED",
            "AO will stop at its next frame or stage-move boundary and restore hardware.",
            "An active hardware-triggered imaging event will finish before stopping.",
        )

    def _on_mda_sequence_started(self, *_args: object) -> None:
        """Disable pymmcore-gui's per-frame NDV updates for an OPM sequence."""
        if not self._opm_acquisition_active:
            return
        # NDVViewersManager enables follow mode while constructing each new MDA
        # viewer.  This callback is connected after the manager, so turn it off
        # again before the first camera frame can enqueue a GUI refresh.
        self._set_acquisition_view_updates(False)
        self.refresh_stage_explorer_footprint()

    def sync_stage_explorer_acquisition_footprint(self) -> None:
        """Show the mirror scan footprint after setup has produced an image.

        O2-O3 autofocus and AO setup run before the camera acquisition and do
        not write frames to the OPM data handler.  Waiting for its first saved
        frame therefore keeps the projection preview footprint visible through
        both setup operations and switches the ROI only when imaging begins.
        """
        if (
            self._opm_scan_footprint_active
            or not self._opm_acquisition_active
            or self.data_handler is None
        ):
            return
        frame_count, _current_index = self.data_handler.get_preview_state()
        if frame_count <= 0:
            return
        self._opm_scan_footprint_active = True
        self.refresh_stage_explorer_footprint()

    def _on_mda_sequence_finished(self, *_args: object) -> None:
        """Clear cooperative-stop state after any OPM MDA completion."""
        if not self._opm_acquisition_active:
            return
        self.sync_opm_mda_preview(force=True)
        self._set_acquisition_view_updates(True)
        self._opm_acquisition_active = False
        self._opm_scan_footprint_active = False
        self.refresh_stage_explorer_footprint()
        if self.opm_engine is not None:
            self.opm_engine.clear_safe_stop()

    def custom_execute_mda(self, output: Path | str | None) -> None:
        """Build and run OPM events from the current in-memory GUI snapshot.

        Parameters
        ----------
        output : Path, str, or None
            Requested MDA output or ``"memory"`` for an in-memory acquisition.
        """
        if self._acquisition_is_running() or self._opm_acquisition_active:
            return
        # Read the visible controls, including pending numeric edits, at dispatch.
        self.update_config_snapshot(self.opm_settings_widget.acquisition_snapshot())
        opm_mode = self.config["acq_config"]["opm_mode"]
        ao_mode = self.config["acq_config"]["AO"]["ao_mode"]
        o2o3_mode = self.config["acq_config"]["o2o3_mode"]
        optimize_now = ("now" in ao_mode) or ("now" in o2o3_mode)

        if optimize_now:
            immediate_actions = []
            if "now" in o2o3_mode:
                immediate_actions.append("O2-O3")
            if "now" in ao_mode:
                immediate_actions.append("AO")
            self.info(
                "OPTIMIZE NOW OVERRIDES ACQUISITION",
                f"Only optimizing {' and '.join(immediate_actions)}",
                "No OPM images will be acquired",
            )

        if output == "memory":
            print("No output path supplied")
            output = None

        output = Path(output) if isinstance(output, str) else output
        self.info(
            "OPM ACQUISITION",
            f"Output: {output}",
            f"Optimize now: {optimize_now}",
        )
        if not optimize_now and not output:
            self.warning(
                "ACQUISITION NOT STARTED",
                "Must set acquisition path to execute acquisition",
            )
            return

        try:
            if output and not optimize_now:
                output = self.timestamped_output_path(output)
            self.debug(
                "OPM ACQUISITION SETTINGS",
                f"OPM mode: {opm_mode}",
                f"AO mode: {ao_mode}",
                f"O2O3 mode: {o2o3_mode}",
                f"Output path: {output}",
            )
            opm_events, handler = self.create_opm_events(optimize_now, opm_mode, output)
        except (ValueError, RuntimeError, OSError) as exc:
            self.warning("ACQUISITION NOT STARTED", str(exc))
            return

        if not opm_events:
            self.warning("ACQUISITION NOT STARTED", "OPM events are empty")
            return

        self.debug(
            "OPM EVENTS READY",
            f"Event count: {len(opm_events)}",
            f"Handler: {handler}",
            "Engine: OPMEngineV2",
        )
        try:
            with self._mda_handoff(handler, opm_acquisition=True):
                self._opm_mda_thread = self.mmc.run_mda(opm_events, output=handler)
        except Exception as exc:
            self.warning("ACQUISITION NOT STARTED", str(exc))

    def timestamped_output_path(self, output: Path) -> Path:
        """Create a timestamped OPM acquisition output path.

        Parameters
        ----------
        output : Path
            User-selected output path.

        Returns
        -------
        Path
            Output path inside a newly created timestamped directory.
        """
        output_name = output.name
        if output_name.endswith(".ome.zarr"):
            parent_stem = output_name.removesuffix(".ome.zarr")
        else:
            parent_stem = output.stem
        return create_run_directory(output.parent, parent_stem) / output.name

    def create_opm_events(
        self,
        optimize_now: bool,
        opm_mode: str,
        output: Path | None,
    ) -> tuple[list[useq.MDAEvent] | None, OpmDataHandler | None]:
        """Build custom OPM events for the selected acquisition mode.

        Parameters
        ----------
        optimize_now : bool
            Whether to build immediate optimization events.
        opm_mode : str
            Selected OPM acquisition mode.
        output : Path or None
            Acquisition output path.

        Returns
        -------
        tuple
            Event list and output handler, or ``(None, None)`` when no valid
            acquisition can be built.
        """
        if optimize_now:
            return setup_optimizenow(
                self.config, pixel_size_um=float(self.mmc.getPixelSizeUm())
            )

        if not output:
            return None, None

        positions_selected = self.mda_widget.tab_wdg.isChecked(
            self.mda_widget.stage_positions
        )
        grid_selected = self.mda_widget.tab_wdg.isChecked(self.mda_widget.grid_plan)
        sequence = self.mda_widget.value()
        if "timelapse" in opm_mode and not positions_selected and not grid_selected:
            # Core MDAWidget inserts the current XYZ as a synthetic position when
            # its Positions tab is disabled. Preserve the user's actual spatial
            # selection so the timelapse planner can use the current position
            # without issuing a redundant stage command.
            sequence = sequence.replace(stage_positions=())
        return OPMEventBuilder(self.mmc, self.config, sequence).build(
            output=output, mode=opm_mode
        )


def launch_opm_app(
    *,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    mm_config: Path | str | Literal[False] | None = None,
    mmcore: CMMCorePlus | None = None,
    exec_app: bool = True,
    simulate_hardware: bool | None = None,
) -> MicroManagerGUI:
    """Launch pymmcore-gui and attach OPM after layout restoration.

    Parameters
    ----------
    config_path : Path or str
        OPM JSON configuration path.
    mm_config : Path, str, False, or None
        Micro-Manager configuration passed to ``create_mmgui``.
    mmcore : CMMCorePlus or None
        Existing core instance to reuse.
    exec_app : bool
        Whether to enter the Qt event loop.
    simulate_hardware : bool or None
        Override for external hardware simulation.

    Returns
    -------
    MicroManagerGUI
        Configured Micro-Manager main window.
    """
    controller = OPMAppController(
        Path(config_path),
        mmcore=mmcore,
        mm_config=mm_config,
        exec_app=exec_app,
        simulate_hardware=simulate_hardware,
    )
    return controller.run()


def main(config_path: Path | str | None = None) -> int:
    """Run the Micro-Manager GUI with the OPM controller.

    Parameters
    ----------
    config_path : Path, str, or None
        OPM JSON configuration path.

    Returns
    -------
    int
        Process exit status.
    """
    launch_opm_app(config_path=config_path or DEFAULT_CONFIG_PATH)
    return 0


if __name__ == "__main__":
    main()
