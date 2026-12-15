"""Provide fixtures shared by GUI and integration tests."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

os.environ.setdefault("PYTEST_RUNNING", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tensorstore as ts
from qtpy.QtCore import QCoreApplication, QEvent
from useq import AbsolutePosition, CustomAction, GridFromEdges, MDAEvent, MDASequence

from opm_v2.hardware.AOMirror import AOMirror
from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ
from opm_v2.simulation.config import load_demo_live_controls as load_demo_live_controls
from opm_v2.utils.coverslip import COVERSLIP_METADATA_KEY, CoverslipPlane
from tests._hardware_mocks import DemoCore
from tests._simulated_opm import MockDeviceDrivers, SimulatedOPMDevices

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus

PROJECT_ROOT = Path(__file__).parents[1]
TEST_RUN_ID = uuid.uuid4().hex[:6]
CANONICAL_CONFIG_PATH = PROJECT_ROOT / "opm_config.json"
GUI_INTEGRATION_CONFIG_PATH = (
    PROJECT_ROOT / "tests" / "configurations" / "gui_integration.json"
)
GUI_INTEGRATION_CONFIGURATIONS = json.loads(GUI_INTEGRATION_CONFIG_PATH.read_text())


def _deep_update(target: dict[str, Any], updates: Mapping[str, Any]) -> None:
    """Recursively update a nested configuration dictionary.

    Parameters
    ----------
    target : dict[str, Any]
        Configuration dictionary modified in place.
    updates : Mapping[str, Any]
        Nested values to merge into the target.
    """
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = deepcopy(value)


def _channel_values(
    channel_count: int,
    active_channels: Sequence[int],
    active_values: Sequence[float],
) -> list[float]:
    """Expand values for active channels into a complete channel array.

    Parameters
    ----------
    channel_count : int
        Total number of configured OPM channels.
    active_channels : Sequence[int]
        Indices of channels receiving values.
    active_values : Sequence[float]
        Values corresponding to the active channel indices.

    Returns
    -------
    list[float]
        Full channel array with inactive entries set to zero.

    Raises
    ------
    ValueError
        If values and channel indices differ in length or an index is invalid.
    """
    if len(active_channels) != len(active_values):
        raise ValueError("Each active channel requires one configured value")
    values = [0.0] * channel_count
    for channel, value in zip(active_channels, active_values, strict=True):
        if not 0 <= channel < channel_count:
            raise ValueError(f"Channel index {channel} is outside 0:{channel_count}")
        values[channel] = float(value)
    return values


@dataclass(frozen=True)
class OpmConfigFactory:
    """Build independent OPM demo configurations from the canonical template.

    Parameters
    ----------
    template : dict[str, Any]
        Canonical OPM configuration copied for every scenario.
    camera_id : str
        Micro-Manager demo camera device name.
    camera_width : int
        Demo camera width in pixels.
    camera_height : int
        Demo camera height in pixels.
    """

    template: dict[str, Any]
    camera_id: str
    camera_width: int
    camera_height: int

    def __call__(
        self,
        *,
        mode: str,
        active_channels: Sequence[int] = (0, 1),
        channel_powers: Sequence[float] = (10.0, 20.0),
        channel_exposures_ms: Sequence[float] = (10.0, 10.0),
        camera_shape: tuple[int, int] = (64, 32),
        scan_range_um: float = 4.0,
        scan_axis_step_um: float = 2.0,
        updates: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a configured, isolated demo acquisition dictionary.

        Parameters
        ----------
        mode : str
            OPM acquisition mode.
        active_channels : Sequence[int]
            Canonical channel indices enabled for the scenario.
        channel_powers : Sequence[float]
            Power for each enabled channel.
        channel_exposures_ms : Sequence[float]
            Exposure in milliseconds for each enabled channel.
        camera_shape : tuple[int, int]
            Camera crop width and height in pixels.
        scan_range_um : float
            Image-mirror scan range in micrometers.
        scan_axis_step_um : float
            Scan-axis sampling step in micrometers.
        updates : Mapping[str, Any] or None
            Arbitrary nested overrides applied after reusable defaults.

        Returns
        -------
        dict[str, Any]
            Independent configuration bound to Micro-Manager demo hardware.
        """
        config = deepcopy(self.template)
        channel_count = len(config["OPM"]["channel_ids"])
        powers = _channel_values(channel_count, active_channels, channel_powers)
        exposures = _channel_values(
            channel_count, active_channels, channel_exposures_ms
        )
        states = [channel in active_channels for channel in range(channel_count)]
        crop_x, crop_y = camera_shape
        _deep_update(
            config,
            {
                "OPM": {
                    "simulate_hardware": True,
                    "circular_buffer_mb": 64,
                },
                "Camera": {"camera_id": self.camera_id},
                "Fluidics": {"enabled": True},
                "acq_config": {
                    "opm_mode": mode,
                    "o2o3_mode": "none",
                    "confocal_live": {"roi_rows": 0, "width_rows": 8, "sweep_ms": 20},
                    "confocal_ao": {"roi_rows": 0, "width_rows": 8, "sweep_ms": 20},
                    "camera_roi": {
                        "center_x": self.camera_width // 2,
                        "center_y": self.camera_height // 2,
                        "crop_x": crop_x,
                        "crop_y": crop_y,
                    },
                    "AO": {
                        "ao_mode": "none",
                        "starting_correction": "system flat",
                        "sequential_correction": "use starting correction",
                        "metric": "DCT",
                        "mode_delta": 0.15,
                        "mode_alpha": 0.5,
                        "num_iterations": 2,
                        "num_mode_samples": 3,
                        "num_scan_positions": 1,
                        "num_tile_positions": 1,
                        "image_mirror_range_um": 150.0,
                        "active_channel_id": "405nm",
                        "active_channel_power": 10.0,
                        "exposure_ms": 150.0,
                        "metric_precision": 6,
                        "metric_acceptance": "zero",
                        "num_averaged_frames": 1,
                    },
                    "DAQ": {
                        "laser_mode": "interleaved",
                        "channel_states": states,
                        "channel_powers": powers,
                        "channel_exposures_ms": exposures,
                        "scan_range_um": scan_range_um,
                        "scan_axis_step_um": scan_axis_step_um,
                        "laser_blanking": True,
                    },
                    "Positions": {
                        "coverslip_slope_x": 0.0,
                        "coverslip_slope_y": 0.0,
                        "coverslip_max_dz": 2.0,
                        "sample_depth_start_um": 0.0,
                        "sample_depth_end_um": 0.0,
                        "scan_axis_overlap_um": 0.0,
                        "tile_axis_overlap": 0.2,
                        "z_axis_overlap": 0.2,
                    },
                    "stage_scan": {
                        "max_stage_scan_range_um": 1000.0,
                        "excess_start_frames": 0,
                        "excess_end_frames": 0,
                    },
                },
            },
        )
        if updates:
            _deep_update(config, updates)
        return config

    @staticmethod
    def write(config: Mapping[str, Any], path: Path) -> Path:
        """Serialize a generated configuration and return its path.

        Parameters
        ----------
        config : Mapping[str, Any]
            Generated OPM configuration.
        path : Path
            Destination JSON path.

        Returns
        -------
        Path
            Destination path containing the serialized configuration.
        """
        path.write_text(json.dumps(config, indent=4))
        return path


@dataclass(frozen=True)
class SimulatedAcquisitionHardware:
    """Hold simulated hardware that participates in OPM acquisitions.

    Parameters
    ----------
    mirror : AOMirror
        Singleton-backed simulated adaptive-optics mirror.
    daq : OPMNIDAQ
        Singleton-backed simulated waveform controller.
    """

    mirror: AOMirror
    daq: OPMNIDAQ


@dataclass(frozen=True)
class SpatialPlanStrategy:
    """Describe one native-MDA or Stage Explorer spatial input strategy.

    Parameters
    ----------
    name : str
        Stable pytest identifier.
    kind : str
        One of ``literal``, ``grid``, or ``stage_explorer``.
    position_count : int
        Number of literal positions or exported Stage Explorer regions.
    with_coverslip : bool
        Whether exported regions carry fitted coverslip-plane metadata.
    """

    name: str
    kind: str
    position_count: int
    with_coverslip: bool = False

    def _stage_explorer_positions(
        self,
    ) -> tuple[list[AbsolutePosition], list[tuple[tuple[float, ...], CoverslipPlane]]]:
        """Build exported ROI positions and their expected physical planes.

        Returns
        -------
        tuple
            Absolute positions plus ``(bounds, plane)`` expectations.
        """
        positions: list[AbsolutePosition] = []
        expectations: list[tuple[tuple[float, ...], CoverslipPlane]] = []
        for index in range(self.position_count):
            x_min = 100.0 + 60.0 * index
            x_max = x_min + 20.0
            y_min = 200.0 + 40.0 * index
            y_max = y_min + 20.0
            z_anchor = 50.0 + 5.0 * index
            plane = CoverslipPlane(
                x_min,
                y_min,
                z_anchor,
                0.01,
                -0.02,
            )
            metadata = (
                {COVERSLIP_METADATA_KEY: plane.to_metadata()}
                if self.with_coverslip
                else {}
            )
            center_x = (x_min + x_max) / 2.0
            center_y = (y_min + y_max) / 2.0
            center_z = (
                plane.z_at(center_x, center_y) if self.with_coverslip else z_anchor
            )
            positions.append(
                AbsolutePosition(
                    z=center_z,
                    name=f"roi_{index}",
                    sequence=MDASequence(
                        metadata=metadata,
                        grid_plan=GridFromEdges(
                            left=x_min,
                            right=x_max,
                            top=y_min,
                            bottom=y_max,
                            fov_width=50.0,
                            fov_height=50.0,
                        ),
                    ),
                )
            )
            expectations.append(((x_min, x_max, y_min, y_max, z_anchor), plane))
        return positions, expectations

    def build(
        self,
        *,
        axis_order: str,
        include_time: bool,
    ) -> tuple[
        MDASequence,
        list[tuple[tuple[float, ...], CoverslipPlane]],
    ]:
        """Build an independent useq sequence for this strategy.

        Parameters
        ----------
        axis_order : str
            Axis order accepted by the selected OPM builder.
        include_time : bool
            Whether to include the time plan required by timelapse mode.

        Returns
        -------
        tuple
            Sequence and Stage Explorer region expectations.

        Raises
        ------
        ValueError
            If a statically defined fixture contains an unknown strategy kind.
        """
        sequence_kwargs: dict[str, Any] = {"axis_order": axis_order}
        expectations: list[tuple[tuple[float, ...], CoverslipPlane]] = []
        if include_time:
            sequence_kwargs["time_plan"] = {"interval": 0.1, "loops": 2}

        if self.kind == "literal":
            positions = [
                (10.0 + 20.0 * index, 20.0 + 10.0 * index, 30.0 + index)
                for index in range(self.position_count)
            ]
            sequence_kwargs["stage_positions"] = positions
        elif self.kind == "grid":
            sequence_kwargs["grid_plan"] = {
                "left": 100.0,
                "right": 120.0,
                "top": 220.0,
                "bottom": 200.0,
            }
        elif self.kind == "stage_explorer":
            positions, expectations = self._stage_explorer_positions()
            sequence_kwargs["stage_positions"] = positions
        else:  # pragma: no cover - fixture definitions are static
            raise ValueError(f"Unknown spatial strategy: {self.kind}")

        return MDASequence(**sequence_kwargs), expectations


SPATIAL_PLAN_STRATEGIES = (
    SpatialPlanStrategy("literal_single", "literal", 1),
    SpatialPlanStrategy("literal_multiple", "literal", 2),
    SpatialPlanStrategy("native_grid", "grid", 0),
    SpatialPlanStrategy(
        "stage_explorer_single_no_coverslip",
        "stage_explorer",
        1,
    ),
    SpatialPlanStrategy(
        "stage_explorer_single_coverslip",
        "stage_explorer",
        1,
        with_coverslip=True,
    ),
    SpatialPlanStrategy(
        "stage_explorer_multiple_no_coverslip",
        "stage_explorer",
        2,
    ),
    SpatialPlanStrategy(
        "stage_explorer_multiple_coverslip",
        "stage_explorer",
        2,
        with_coverslip=True,
    ),
)


@dataclass
class CameraFrameRecorder:
    """Record frames and useq events emitted by the Micro-Manager camera.

    Attributes
    ----------
    frames : list[np.ndarray]
        Independent copies of frames in camera delivery order.
    events : list[MDAEvent]
        Events paired with the delivered frames.
    metadata : list[dict[str, Any]]
        Camera-delivery metadata, including hardware-triggering evidence.
    """

    frames: list[np.ndarray] = field(default_factory=list)
    events: list[MDAEvent] = field(default_factory=list)
    metadata: list[dict[str, Any]] = field(default_factory=list)

    def frameReady(self, frame: np.ndarray, event: MDAEvent, _meta: Any) -> None:
        """Record one camera-delivered frame and its event.

        Parameters
        ----------
        frame : np.ndarray
            Image emitted by pymmcore-plus.
        event : MDAEvent
            useq event associated with the image.
        _meta : Any
            Frame metadata emitted with the image.
        """
        self.frames.append(np.asarray(frame).copy())
        self.events.append(event.model_copy(deep=True))
        self.metadata.append(deepcopy(dict(_meta)))

    def assert_matches_dataset(self, output: Path, read_array: Callable) -> None:
        """Check complete, unique image indices and pixels in every position store."""
        ome = output / "OME" / "zarr.json"
        paths = (
            [
                output / name
                for name in json.loads(ome.read_text())["attributes"]["ome"]["series"]
            ]
            if ome.exists()
            else [output]
        )
        assert len(self.frames) == len(self.events)
        assert {event.index["p"] for event in self.events} == set(range(len(paths)))
        for p, path in enumerate(paths):
            array = read_array(path / "0")
            attrs = json.loads((path / "zarr.json").read_text())["attributes"]
            axes = [
                axis["name"] for axis in attrs["ome"]["multiscales"][0]["axes"][:-2]
            ]
            frames = [
                (image, event)
                for image, event in zip(self.frames, self.events, strict=True)
                if event.index["p"] == p
            ]
            assert all(
                event.index[axis] == 0
                for _, event in frames
                for axis in set(event.index) - set(axes) - {"p"}
            )
            indices = [tuple(event.index[axis] for axis in axes) for _, event in frames]
            assert len(indices) == len(set(indices)) == int(np.prod(array.shape[:-2]))
            assert set(indices) == set(np.ndindex(array.shape[:-2]))
            stored = attrs["ome_writers"]["frame_metadata"]
            assert [item["event_index"] for item in stored] == [
                dict(event.index) for _, event in frames
            ]
            for (image, _), index in zip(frames, indices, strict=True):
                np.testing.assert_array_equal(array[index], image)


@contextmanager
def wait_for_acquisition(controller, qtbot, *, timeout=30000):
    """Observe the runner's terminal signal and wait for GUI worker cleanup."""
    with qtbot.waitSignal(controller.mmc.mda.events.sequenceFinished, timeout=timeout):
        yield
    wait_for_worker_cleanup(controller)


def wait_for_worker_cleanup(controller, *, timeout=5):
    """Pump Qt until the real acquisition worker's cleanup has completed."""
    from pymmcore_gui._qt.QtCore import QCoreApplication

    # Pump the GUI's cleanup timer without repeatedly nesting QEventLoops.
    # Short qtbot.waitUntil loops can stall in native Qt on Windows.
    deadline = monotonic() + timeout
    while controller._opm_mda_thread is not None:
        assert monotonic() < deadline, "GUI did not release the acquisition worker"
        QCoreApplication.processEvents()
        sleep(0.01)


@contextmanager
def hold_exposure(devices, monkeypatch, *, number=1):
    """Pause one real simulated exposure until the surrounding Qt assertions finish."""
    entering, release = Event(), Event()
    expose = devices.expose
    count = 0

    def capture(*args, **kwargs):
        """Block the selected exposure until the test releases it, then call the real simulated exposure."""
        nonlocal count
        count += 1
        if count == number:
            entering.set()
            assert release.wait(10), "GUI did not release the simulated exposure"
        return expose(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(devices, "expose", capture)
        try:
            yield entering
        finally:
            release.set()


def run_saved_acquisition(controller, qtbot, sequence, output: Path, *, timeout=30000):
    """Dispatch from the real Run button and wait for completed hardware and storage."""
    from pymmcore_gui._qt.QtCore import Qt

    from opm_v2.handlers.live_acquisition import acquisition_sidecar_paths

    core = controller.mmc
    settings = controller.opm_settings_widget
    controller.mda_widget.setValue(sequence)
    controller.mda_widget.save_info.setValue(output)
    started = []
    core.mda.events.eventStarted.connect(started.append)
    try:
        with wait_for_acquisition(controller, qtbot, timeout=timeout):
            qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
        assert core.mda.status.finish_reason.name == "COMPLETED"
        handler = controller.data_handler
        assert handler._is_finalized and handler._stream is None
        _, log_path = acquisition_sidecar_paths(handler.path)
        terminal = json.loads(log_path.read_text().splitlines()[-1])
        assert terminal["event"] == "completed"
        assert terminal["frames_saved"] == terminal["frames_expected"]
        assert terminal["frames_saved"] == handler.get_preview_state()[0]
        assert settings.run_button.isEnabled() and not settings.stop_button.isEnabled()
    finally:
        core.mda.events.eventStarted.disconnect(started.append)
    return started


def export_stage_explorer_positions(explorer, qtbot, choice="Replace"):
    """Use the native export action and its real Qt confirmation dialog."""
    from pymmcore_gui._qt.QtCore import Qt, QTimer
    from pymmcore_gui._qt.QtWidgets import QApplication, QMessageBox

    clicked = []
    timer = QTimer(explorer)

    def choose():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QMessageBox):
            timer.stop()
            for button in dialog.buttons():
                if button.text() == choice:
                    clicked.append(choice)
                    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
                    return
            dialog.reject()

    timer.timeout.connect(choose)
    timer.start(5)
    try:
        explorer._send_to_mda_action.trigger()
    finally:
        timer.stop()
    assert clicked == [choice]


def ao_settings(schedule, policy):
    """Use one short, real feedback loop for AO scheduling and geometry tests."""
    return {
        "ao_mode": schedule,
        "starting_correction": "system flat",
        "sequential_correction": policy,
        "metric": "brightness",
        "metric_acceptance": "optimal",
        "modes_to_optimize": "focusing only",
        "daq_mode": "2d",
        "exposure_ms": 10,
        "num_iterations": 1,
        "num_mode_samples": 3,
        "num_averaged_frames": 1,
        "mode_delta": 0.2,
        "num_scan_positions": 1,
        "num_tile_positions": 2,
    }


def execute_custom_event(engine, event):
    """Exercise the device setup, action, and cleanup of a component event."""
    engine.setup_event(event)
    try:
        assert not tuple(engine.exec_event(event))
    finally:
        engine.teardown_event(event)


def measure_ao_grid(controller, devices, plan, output, *, time_idx=0, z_idx=0):
    """Run a resolved AO grid and read the actual saved optical measurements."""
    from itertools import groupby

    from opm_v2.engine.opm_custom_events import create_ao_grid_event
    from opm_v2.utils.sensorless_ao import load_optimization_results

    event = create_ao_grid_event(
        controller.config, output, pixel_size_um=controller.mmc.getPixelSizeUm()
    )
    event.action.data["AO"].update(plan, time_idx=time_idx, z_idx=z_idx)
    first = len(devices.measurements)
    first_delay = len(devices.settling_delays)
    execute_custom_event(controller.opm_engine, event)
    measured = devices.measurements[first:]
    assert measured and all(m.clocked and not m.alignment_open for m in measured)
    assert devices.settling_delays[first_delay:]
    positions = [xyz for xyz, _ in groupby(measured, key=lambda state: state.xyz_um)]
    np.testing.assert_allclose(
        positions,
        [[point[axis] for axis in "xyz"] for point in plan["ao_stage_positions"]],
        atol=0.1,
    )
    paths = [output / f"grid_pos_{i}" for i in range(len(positions))]
    results = [load_optimization_results(path / "ao_results.zarr") for path in paths]
    voltages = np.stack(
        [np.loadtxt(path / "optimized_wfc_voltage.wcs") for path in paths]
    )
    assert all(result["all_images"].shape[0] > 1 for result in results)
    return results, voltages


@pytest.fixture
def workspace_tmp_path(request: pytest.FixtureRequest) -> Path:
    """Return a deterministic workspace-local path for acquisition artifacts.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Active test request used to derive a scenario-specific path.

    Returns
    -------
    Path
        Workspace-local artifact directory.
    """
    test_name = request.node.name.replace("[", "_").replace("]", "_")
    node_hash = hashlib.sha1(request.node.nodeid.encode()).hexdigest()[:8]
    # Leave room for nested AO journals and Zarr's atomic temporary filename.
    short_name = f"{test_name.removeprefix('test_')[:12]}_{node_hash}"
    path = Path.cwd() / ".pytest_tmp" / TEST_RUN_ID / short_name
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def offline_icons(workspace_tmp_path: Path) -> Iterator[None]:
    """Provide deterministic local SVGs for pymmcore-gui widget construction.

    Parameters
    ----------
    workspace_tmp_path : Path
        Test artifact directory in which icons are created.

    Yields
    ------
    None
        Control while icon lookups are patched to local files.
    """
    svg_dir = workspace_tmp_path / "icons"
    svg_dir.mkdir(exist_ok=True)
    counter = 0

    def mock_svg_path(*_key: str, color: str | None = None, **_kwargs) -> Path:
        """Create and return a deterministic local SVG path.

        Parameters
        ----------
        *_key : str
            Ignored icon lookup keys.
        color : str or None
            Optional SVG fill color.
        **_kwargs : Any
            Ignored icon lookup options.

        Returns
        -------
        Path
            Newly created local SVG path.
        """
        nonlocal counter
        svg_file = svg_dir / f"icon_{counter}.svg"
        counter += 1
        svg_file.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
            f'<rect width="24" height="24" fill="{color or "currentColor"}"/>'
            "</svg>"
        )
        return svg_file

    with patch("superqt.iconify.svg_path", mock_svg_path):
        yield


@pytest.fixture
def demo_core() -> Iterator[CMMCorePlus]:
    """Provide the shared core loaded with Micro-Manager's real demo devices.

    Yields
    ------
    CMMCorePlus
        Process-wide core instance loaded with Micro-Manager demo hardware.
    """
    core = DemoCore()
    core.loadSystemConfiguration()
    try:
        yield core
    finally:
        # Finish pytest-qt's pending widget deletions while their core signal
        # connections still exist, before clearing those connections below.
        if QCoreApplication.instance() is not None:
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        try:
            core.waitForSystem()
        except Exception:
            pass
        try:
            core.unloadAllDevices()
        finally:
            # Qt/Python listeners can keep the native core and its buffers alive
            # after the test's widgets close.
            for events in (core.events, core.mda.events):
                with suppress(TypeError):
                    events.disconnect()


@pytest.fixture
def camera_frame_recorder(demo_core: CMMCorePlus) -> Iterator[CameraFrameRecorder]:
    """Record all camera frames emitted during one acquisition test.

    Parameters
    ----------
    demo_core : CMMCorePlus
        Core whose MDA runner emits camera frames.

    Yields
    ------
    CameraFrameRecorder
        Recorder connected through the standard pymmcore-plus MDA signal.
    """
    recorder = CameraFrameRecorder()
    demo_core.mda.events.frameReady.connect(recorder.frameReady)
    try:
        yield recorder
    finally:
        demo_core.mda.events.frameReady.disconnect(recorder.frameReady)


@pytest.fixture
def opm_config_factory(
    demo_core: CMMCorePlus, workspace_tmp_path: Path
) -> OpmConfigFactory:
    """Provide a factory for isolated configurations bound to demo hardware.

    Parameters
    ----------
    demo_core : CMMCorePlus
        Core instance supplying demo camera properties.
    workspace_tmp_path : Path
        Test-local scratch and AO output directory.

    Returns
    -------
    OpmConfigFactory
        Scenario configuration factory.
    """
    template = json.loads(CANONICAL_CONFIG_PATH.read_text())
    template["OPM"]["stage_explorer_scratch_dir"] = str(
        workspace_tmp_path / "stage_explorer_scratch"
    )
    template["acq_config"]["AO"]["save_dir_path"] = str(
        workspace_tmp_path / "ao_results"
    )
    return OpmConfigFactory(
        template=template,
        camera_id=demo_core.getCameraDevice(),
        camera_width=demo_core.getImageWidth(),
        camera_height=demo_core.getImageHeight(),
    )


def channel_widgets(settings):
    """Return slider, power, exposure and checkbox for each physical laser."""
    return [
        (
            getattr(settings, f"sldr_{channel}_power"),
            getattr(settings, f"spbx_{channel}_power"),
            getattr(settings, f"spbx_{channel}_exp"),
            getattr(settings, f"chx_{channel}_state"),
        )
        for channel in ("405", "488", "561", "638", "705")
    ]


@pytest.fixture
def app_controller(opm_config_factory, workspace_tmp_path):
    """Construct a controller without opening its GUI or hardware."""
    from opm_v2._app import OPMAppController

    path = opm_config_factory.write(
        opm_config_factory(mode="projection"), workspace_tmp_path / "controller.json"
    )
    return OPMAppController(path, exec_app=False)


@pytest.fixture
def mock_device_drivers(monkeypatch):
    """Install the vendor SDK fakes for the current test."""
    return MockDeviceDrivers.install(monkeypatch)


@pytest.fixture
def mock_app(
    qtbot,
    demo_core,
    offline_icons,
    workspace_tmp_path,
    opm_config_factory,
    mock_device_drivers,
):
    """Launch the production GUI against demo adapters and fake vendor SDKs."""
    from opm_v2._app import launch_opm_app

    def launch(config, name="mock.json"):
        """Launch a production window from a temporary SDK-mocked configuration."""
        mock_device_drivers.configure(config, workspace_tmp_path)
        path = opm_config_factory.write(config, workspace_tmp_path / name)
        with pytest.warns(RuntimeWarning, match="not MMQApplication"):
            window = launch_opm_app(
                config_path=path,
                mm_config=False,
                mmcore=demo_core,
                exec_app=False,
                simulate_hardware=False,
            )

        def shutdown(window):
            """Wait for production shutdown before closing the Qt window."""
            controller = window.opm_controller
            controller.request_shutdown()
            qtbot.waitUntil(lambda: controller._shutdown_complete, timeout=30000)

        qtbot.addWidget(window, before_close_func=shutdown)
        qtbot.waitUntil(lambda: window.opm_controller.bootstrap_complete, timeout=5000)
        return window.opm_controller, path

    return launch


@pytest.fixture
def mock_instrument(
    request, demo_core, opm_config_factory, workspace_tmp_path, mock_device_drivers
):
    """Compose the same production hardware and engine without a Qt window."""
    from opm_v2._app import OPMAppController
    from opm_v2.engine.opm_engine import OPMEngineV2

    def initialize(config):
        mock_device_drivers.configure(config, workspace_tmp_path)
        path = opm_config_factory.write(config, workspace_tmp_path / "instrument.json")
        controller = OPMAppController(path, mmcore=demo_core, exec_app=False)
        controller.mmc = demo_core
        request.addfinalizer(controller.shutdown)
        controller.initialize_hardware()
        controller.opm_engine = OPMEngineV2(demo_core, path, config=controller.config)
        demo_core.mda.set_engine(controller.opm_engine)
        return controller

    return initialize


@pytest.fixture
def ao_app(mock_app, opm_config_factory):
    """Launch the projection-mode GUI with the fake WaveKit mirror."""
    return mock_app(opm_config_factory(mode="projection"), "mirror.json")


@pytest.fixture
def mock_microscope(request, monkeypatch, mock_device_drivers):
    """Attach optical and ASI feedback to a fully initialized mock app."""

    def attach(controller, sample=None):
        """Attach simulated device physics and register listener cleanup."""
        devices = SimulatedOPMDevices(
            controller, mock_device_drivers, monkeypatch, sample=sample
        )
        request.addfinalizer(devices.close)
        return devices

    return attach


@pytest.fixture(params=("projection", "mirror", "stage", "timelapse"))
def acquisition_mode(request: pytest.FixtureRequest) -> str:
    """Parameterize every top-level OPM imaging mode.

    Returns
    -------
    str
        Selected acquisition mode.
    """
    return str(request.param)


@pytest.fixture(
    params=SPATIAL_PLAN_STRATEGIES,
    ids=lambda strategy: strategy.name,
)
def spatial_plan_strategy(
    request: pytest.FixtureRequest,
) -> SpatialPlanStrategy:
    """Parameterize every supported native and Stage Explorer plan shape.

    Returns
    -------
    SpatialPlanStrategy
        Independent strategy definition used to build a useq sequence.
    """
    return request.param


@pytest.fixture(
    params=tuple(GUI_INTEGRATION_CONFIGURATIONS),
    ids=tuple(GUI_INTEGRATION_CONFIGURATIONS),
)
def gui_integration_scenario(request: pytest.FixtureRequest) -> dict[str, Any]:
    """Return one independent, named GUI-to-data acquisition scenario.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Parameterized request naming a scenario in the shared JSON document.

    Returns
    -------
    dict[str, Any]
        Scenario values plus the stable ``name`` used for artifacts.
    """
    scenario = deepcopy(GUI_INTEGRATION_CONFIGURATIONS[str(request.param)])
    scenario["name"] = str(request.param)
    return scenario


@pytest.fixture
def opm_config_from_scenario(
    opm_config_factory: OpmConfigFactory,
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """Build an OPM configuration from a reusable acquisition scenario.

    Parameters
    ----------
    opm_config_factory : OpmConfigFactory
        Canonical demo-configuration factory.

    Returns
    -------
    Callable[[Mapping[str, Any]], dict[str, Any]]
        Function converting one scenario mapping into an isolated configuration.
    """

    def _build(scenario: Mapping[str, Any]) -> dict[str, Any]:
        """Build one scenario configuration.

        Parameters
        ----------
        scenario : Mapping[str, Any]
            Acquisition mode and custom-widget selections.

        Returns
        -------
        dict[str, Any]
            Independent OPM configuration for the scenario.
        """
        return opm_config_factory(
            mode=str(scenario["mode"]),
            active_channels=scenario["active_channels"],
            channel_powers=scenario["channel_powers"],
            channel_exposures_ms=scenario["channel_exposures_ms"],
            camera_shape=tuple(scenario["camera_shape"]),
            scan_range_um=float(scenario["scan_range_um"]),
            scan_axis_step_um=float(scenario["scan_axis_step_um"]),
            updates={
                "acq_config": {
                    "o2o3_mode": scenario["o2o3_mode"],
                    "AO": {
                        "ao_mode": scenario["ao_mode"],
                        **scenario.get("ao_options", {}),
                    },
                    "DAQ": {
                        "laser_blanking": scenario["laser_blanking"],
                        "laser_mode": scenario.get("laser_mode", "interleaved"),
                    },
                    "stage_scan": {
                        "excess_start_frames": scenario.get("excess_start_frames", 0),
                        "excess_end_frames": scenario.get("excess_end_frames", 0),
                    },
                }
            },
        )

    return _build


@pytest.fixture
def sequence_for_scenario() -> Callable[[Mapping[str, Any]], MDASequence]:
    """Build standard useq plans consumed by OPM scenario tests.

    Returns
    -------
    Callable[[Mapping[str, Any]], MDASequence]
        Function producing the scenario's MDA sequence envelope.
    """

    def _build(scenario: Mapping[str, Any]) -> MDASequence:
        """Build one scenario sequence.

        Parameters
        ----------
        scenario : Mapping[str, Any]
            Acquisition scenario containing mode, axis, and optional time plans.

        Returns
        -------
        MDASequence
            Standard useq sequence consumed by the OPM event builder.
        """
        if scenario["mode"] == "stage":
            kwargs: dict[str, Any] = {
                "grid_plan": {
                    "top": 10.0,
                    "left": 0.0,
                    "bottom": 0.0,
                    "right": 0.0,
                },
                "axis_order": scenario["axis_order"],
            }
        else:
            kwargs = {
                "stage_positions": [(0.0, 0.0, 0.0)],
                "axis_order": scenario["axis_order"],
            }
        if scenario.get("time_loops"):
            kwargs["time_plan"] = {
                "interval": scenario.get("time_interval", 0),
                "loops": scenario["time_loops"],
            }
        return MDASequence(**kwargs)

    return _build


@pytest.fixture
def simulated_acquisition_hardware() -> SimulatedAcquisitionHardware:
    """Provide singleton-backed simulated AO mirror and DAQ controllers.

    Returns
    -------
    SimulatedAcquisitionHardware
        Simulated controllers used by event generation and acquisition.
    """
    hardware = SimulatedAcquisitionHardware(
        mirror=AOMirror(simulate=True),
        daq=OPMNIDAQ(simulate=True),
    )
    assert AOMirror.instance() is hardware.mirror
    assert OPMNIDAQ.instance() is hardware.daq
    return hardware


@pytest.fixture
def split_events() -> Callable[[Sequence[MDAEvent]], tuple[list[MDAEvent], list[str]]]:
    """Partition camera events from custom-action names.

    Returns
    -------
    Callable
        Function returning camera events and ordered custom-action names.
    """

    def _split(events: Sequence[MDAEvent]) -> tuple[list[MDAEvent], list[str]]:
        """Return camera events and ordered custom-action names.

        Parameters
        ----------
        events : Sequence[MDAEvent]
            Generated OPM acquisition events.

        Returns
        -------
        tuple[list[MDAEvent], list[str]]
            Camera events and custom-action names.
        """
        image_events = [
            event for event in events if not isinstance(event.action, CustomAction)
        ]
        custom_actions = [
            event.action.name
            for event in events
            if isinstance(event.action, CustomAction)
        ]
        return image_events, custom_actions

    return _split


@pytest.fixture
def assert_standard_image_fields() -> Callable[[Sequence[MDAEvent]], None]:
    """Provide reusable assertions for fields executed by upstream MDAEngine.

    Returns
    -------
    Callable[[Sequence[MDAEvent]], None]
        Assertion checking that stage commands remain on Stage-Move events and
        that camera events retain exposure and physical-position metadata.
    """

    def _assert(events: Sequence[MDAEvent]) -> None:
        """Check standard useq fields on camera events.

        Parameters
        ----------
        events : Sequence[MDAEvent]
            Camera events generated by an OPM mode builder.
        """
        for event in events:
            camera = event.metadata["Camera"]
            assert event.x_pos is None
            assert event.y_pos is None
            assert event.z_pos is None
            assert set(event.metadata["Stage"]) >= {"x_pos", "y_pos", "z_pos"}
            assert event.exposure == camera["exposure_ms"]

    return _assert


@pytest.fixture
def read_tensorstore_array() -> Callable[[Path], Any]:
    """Provide a reader for arrays written by the TensorStore OME backend.

    Returns
    -------
    Callable
        Function reading an array from a TensorStore dataset path.
    """

    def _read(path: Path) -> Any:
        """Read an array from a TensorStore dataset path.

        Parameters
        ----------
        path : Path
            TensorStore dataset path.

        Returns
        -------
        Any
            Materialized TensorStore array.
        """
        store = ts.open(
            {
                "driver": "zarr3",
                "kvstore": {"driver": "file", "path": str(path)},
            },
            open=True,
        ).result()
        return store.read().result()

    return _read
