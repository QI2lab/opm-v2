"""Simulate oblique imaging through native demo camera sequences and DAQ outputs."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
from pymmcore_plus import PropertyType

from opm_v2.hardware.camera import INTERNAL_TRIGGER_PROPERTIES, STAGE_TRIGGER_PROPERTIES
from opm_v2.hardware.confocal import (
    DELAY,
    EXPOSURE_OFFSET_US,
    KIND,
    LINE,
    PERIOD,
    POLARITY,
    SOURCE,
)
from opm_v2.hardware.stage import XY_SPEED_PROPERTIES
from opm_v2.simulation.daq import CameraExposure
from opm_v2.simulation.optics import ObliqueCamera
from opm_v2.utils.laser_modes import laser_power_properties

if TYPE_CHECKING:
    from collections.abc import Callable

    from pymmcore_plus import CMMCorePlus

    from opm_v2.hardware.AOMirror import AOMirror
    from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ
    from opm_v2.hardware.PicardShutter import PicardShutter
    from opm_v2.simulation.optics import FluorescentBeads


@dataclass(frozen=True)
class FrameState:
    """Device readbacks at an exposure, independent of the planned MDA event."""

    clock: CameraExposure
    clocked: bool
    xyz_um: tuple[float, float, float]
    focus_um: float
    exposure_ms: float
    roi: tuple[int, int, int, int]
    powers: np.ndarray
    coefficients: np.ndarray
    voltage: np.ndarray
    alignment_open: bool
    travel_um: float = 0.0
    slit_rows: int | None = None
    delay_rows: float = 0.0
    scan_rows: int = 0
    reverse: bool = False


@dataclass(frozen=True)
class ScanTrajectory:
    """Physical endpoint and speed readbacks of an armed ASI scan."""

    start_um: float
    stop_um: float
    speed_mm_s: float

    def exposure_at(self, index: int, exposure_ms: float) -> tuple[float, float]:
        """Return position and signed travel for a bounded exposure."""
        direction = np.sign(self.stop_um - self.start_um)
        distance = abs(self.stop_um - self.start_um)
        pitch = self.speed_mm_s * exposure_ms
        offset = min(index * pitch, distance)
        return self.start_um + direction * offset, direction * min(
            pitch, distance - offset
        )


class SimulatedMicroscope:
    """Extend native demo device I/O with OPM triggering and optical feedback.

    Native MMCore retains camera buffers, positions, timing, and MDA sequencing.
    The model replaces only device properties and pixel delivery, following the
    upstream simulated-sample patching pattern. No MDA event determines pixels.
    """

    focus_um = 0.4

    def __init__(
        self,
        core: CMMCorePlus,
        config: dict,
        daq: OPMNIDAQ,
        mirror: AOMirror,
        shutter: PicardShutter,
        *,
        sample: FluorescentBeads | None = None,
    ) -> None:
        """Attach simulated optics and trigger I/O to a native demo core."""
        self.core = core
        self.daq = daq
        self._daq_driver = daq._driver
        self._mirror_driver = mirror._driver
        self._shutter_driver = shutter._driver
        self._remaining = 0
        self._live_active = False
        self._sequence_index = 0
        self._scan: ScanTrajectory | None = None
        self._last_image: np.ndarray | None = None
        self.xy = core.getXYStageDevice()
        self.camera = core.getCameraDevice()
        self.o3 = config["O2O3-autofocus"]["O3_stage_name"]
        if self.o3 not in core.getLoadedDevices():
            core.loadDevice(self.o3, "DemoCamera", "DStage")
            core.initializeDevice(self.o3)
        self.laser_keys = laser_power_properties(config["Lasers"])
        roi = config["acq_config"]["camera_roi"]
        self.spot_center = np.array([roi["center_x"], roi["center_y"]], dtype=float)
        self.alignment_center = self.spot_center + np.array([3, -2])
        self.sample = sample
        opm = config["OPM"]
        self.optics = ObliqueCamera(
            pixel_size_um=core.getPixelSizeUm(),
            angle_deg=opm["angle_deg"],
            sensor_center=tuple(self.spot_center),
            reference_z_um=core.getZPosition(),
            depth_sign=1 if opm["camera_Zstage_orientation"] == "positive" else -1,
            lateral_sign=1 if opm["camera_XYstage_orientation"] == "positive" else -1,
            mirror_sign=1 if opm["camera_mirror_orientation"] == "positive" else -1,
        )
        self.galvo_neutral = np.array(
            [
                config["NIDAQ"]["image_mirror_neutral_v"],
                config["NIDAQ"]["projection_mirror_neutral_v"],
            ]
        )
        self.target_voltage = self._mirror_driver.system_flat.copy()
        self.target_voltage[:32] += 0.0008
        self.wavefront_target: Callable = lambda _xyz: self.target_voltage
        self.properties = {
            **dict.fromkeys(
                ((self.xy, prop) for prop in XY_SPEED_PROPERTIES.values()), "1.0"
            ),
            (self.xy, "ScanPattern"): "Raster",
            (self.xy, "ScanSlowAxis"): "Null (1D scan)",
            (self.xy, "ScanFastAxis"): "1st axis",
            (self.xy, "ScanSettlingTime(ms)"): "0",
            (self.xy, "ScanFastAxisStartPosition(mm)"): "0",
            (self.xy, "ScanFastAxisStopPosition(mm)"): "0",
            (self.xy, "ScanState"): "Idle",
            **{
                (self.camera, prop): value
                for prop, value in INTERNAL_TRIGGER_PROPERTIES
            },
            (self.camera, "CONVERSION FACTOR OFFSET"): str(self.optics.offset_adu),
            (self.camera, "CONVERSION FACTOR COEFF"): "1.0",
            (self.camera, "SENSOR MODE"): "AREA",
            (self.camera, "READOUT DIRECTION"): "FORWARD",
            (self.camera, LINE): "0.0049",
            (self.camera, f"{LINE} UNITS"): "MILLISECONDS",
            (self.camera, "OUTPUT TRIGGER PERIOD UNITS"): "SECONDS",
            (self.camera, "OUTPUT TRIGGER DELAY UNITS"): "SECONDS",
            (self.camera, KIND): "EXPOSURE",
            (self.camera, POLARITY): "POSITIVE",
            (self.camera, SOURCE): "READOUT END",
            (self.camera, DELAY): "0.0",
            (self.camera, PERIOD): "0.001",
            (config["PLC"]["name"], config["PLC"]["position"]): "0",
            (config["PLC"]["name"], config["PLC"]["cellconfig"]): "0",
            **dict.fromkeys(self.laser_keys, "0"),
        }
        self._allowed = {
            (self.camera, "SENSOR MODE"): ("AREA", "PROGRESSIVE"),
            (self.camera, "READOUT DIRECTION"): ("FORWARD", "BACKWARD"),
            (self.camera, KIND): ("EXPOSURE", "PROGRAMABLE", "LOW"),
            (self.camera, SOURCE): ("READOUT END", "VSYNC"),
            (self.camera, "Trigger"): ("NORMAL", "START"),
            (self.camera, "TriggerPolarity"): ("POSITIVE", "NEGATIVE"),
            (self.camera, "TRIGGER SOURCE"): ("INTERNAL", "EXTERNAL"),
            (self.xy, "ScanState"): ("Idle", "Running"),
        }
        virtual_devices = {config["Lasers"]["name"], config["PLC"]["name"]}
        methods = {
            "getProperty": self.get_property,
            "setProperty": self.set_property,
            "hasProperty": lambda d, p: (
                (d, p) in self.properties or self._native["hasProperty"](d, p)
            ),
            "waitForDevice": lambda d: (
                None if d in virtual_devices else self._native["waitForDevice"](d)
            ),
            "getPropertyType": lambda d, p: (
                (
                    PropertyType.Float
                    if p in XY_SPEED_PROPERTIES.values()
                    else PropertyType.String
                )
                if (d, p) in self.properties
                else self._native["getPropertyType"](d, p)
            ),
            "hasPropertyLimits": lambda d, p: (
                False
                if (d, p) in self.properties
                else self._native["hasPropertyLimits"](d, p)
            ),
            "isPropertyReadOnly": lambda d, p: (
                False
                if (d, p) in self.properties
                else self._native["isPropertyReadOnly"](d, p)
            ),
            "getAllowedPropertyValues": lambda d, p: (
                self._allowed.get((d, p), ())
                if (d, p) in self.properties
                else self._native["getAllowedPropertyValues"](d, p)
            ),
            "startSequenceAcquisition": self.start_sequence,
            "_do_start_continuous_sequence_acquisition": self.start_live,
            "stopSequenceAcquisition": self.stop_sequence,
            "popNextImageAndMD": self.pop_frame,
            "popNextImage": self.pop_live_image,
            "_do_snap_image": self.snap,
            "getImage": self.get_image,
        }
        self._native = {name: getattr(core, name) for name in methods}
        self._patches = ExitStack()
        for name, method in methods.items():
            self._patches.enter_context(patch.object(core, name, method))

    def close(self) -> None:
        """Restore the original native demo core methods."""
        self._patches.close()

    def configure_live_powers(self, power: float = 10.0) -> None:
        """Give demo Channel presets a separate preview power in percent."""

        def apply_preset(group: str, _preset: str) -> None:
            """Apply preview power only for idle Channel preset changes."""
            if group == "Channel" and not self.core.mda.is_running():
                for key in self.laser_keys:
                    self.set_property(*key, power)

        signal = self.core.events.configSet
        signal.connect(apply_preset)
        self._patches.callback(signal.disconnect, apply_preset)
        apply_preset("Channel", "")

    def get_property(self, device: str, prop: str) -> str:
        """Read a simulated adapter property or the native device."""
        key = (device, prop)
        if key in self.properties:
            return self.properties[key]
        return self._native["getProperty"](device, prop)

    def set_property(self, device: str, prop: str, value: Any) -> None:
        """Apply a simulated adapter setting and validate the ASI start pulse."""
        key = (device, prop)
        if key not in self.properties:
            self._native["setProperty"](device, prop, value)
            return
        if key in self._allowed:
            assert value in self._allowed[key], f"Invalid {device}.{prop}: {value}"
        if prop in XY_SPEED_PROPERTIES.values():
            value = round(float(value), 4)
            assert value > 0
        if key in self.laser_keys:
            assert 0 <= float(value) <= 100
        if key == (self.xy, "ScanState") and value == "Running":
            assert self._remaining > 0, "ASI started before a camera sequence was armed"
            assert self._daq_driver.running, "ASI started without running DAQ tasks"
            assert all(
                self.get_property(self.camera, prop) == value
                for prop, value in STAGE_TRIGGER_PROPERTIES
            )
            start = (
                float(self.get_property(self.xy, "ScanFastAxisStartPosition(mm)"))
                * 1000
            )
            stop = (
                float(self.get_property(self.xy, "ScanFastAxisStopPosition(mm)")) * 1000
            )
            assert abs(self.core.getXPosition() - start) <= 0.1
            self._scan = ScanTrajectory(
                start, stop, float(self.get_property(self.xy, XY_SPEED_PROPERTIES["x"]))
            )
        previous = self.properties[key]
        self.properties[key] = str(value)
        if key == (self.camera, "SENSOR MODE") and value == "AREA":
            self.properties[self.camera, "READOUT DIRECTION"] = "FORWARD"
        if previous != self.properties[key] and device in (self.xy, self.camera):
            self.core.events.propertyChanged.emit(device, prop, self.properties[key])

    def start_sequence(self, *args: Any) -> None:
        """Arm a native camera sequence after the simulated DAQ tasks."""
        assert self._daq_driver.running, (
            "Camera sequence started without running DAQ tasks"
        )
        self._remaining = int(args[-3])
        self._sequence_index = 0
        self._scan = None
        self._native["startSequenceAcquisition"](*args)

    def stop_sequence(self, *args: Any) -> None:
        """Stop the native camera and simulated exposure delivery."""
        self._remaining = 0
        self._live_active = False
        self._native["stopSequenceAcquisition"](*args)

    def start_live(self, interval_ms: float) -> None:
        """Start native live preview with internal camera triggering."""
        if any(self.daq.channel_states):
            assert self._daq_driver.running
        assert self.get_property(self.camera, "TRIGGER SOURCE") == "INTERNAL"
        self._native["_do_start_continuous_sequence_acquisition"](interval_ms)
        self._live_active = True

    def pop_live_image(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Deliver a native live buffer frame rendered from device state."""
        image = self._native["popNextImage"](*args, **kwargs)
        return self.expose() if self._live_active else image

    def _move_scan(self, x: float) -> None:
        """Advance the native demo stage to the exposure's physical position."""
        self.core.setXYPosition(x, self.core.getYPosition())
        self.core.waitForDevice(self.xy)

    def pop_frame(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, Any]:
        """Deliver a sequence frame using actual camera and ASI trigger settings."""
        _, metadata = self._native["popNextImageAndMD"](*args, **kwargs)
        assert self._remaining > 0
        stage_scan = self.get_property(self.camera, "TRIGGER SOURCE") == "EXTERNAL"
        travel = 0.0
        if stage_scan:
            assert self._scan is not None, "No ASI start pulse"
            x, travel = self._scan.exposure_at(
                self._sequence_index, self.core.getExposure()
            )
            self._move_scan(x)
        image = self.expose(travel)
        self._sequence_index += 1
        self._remaining -= 1
        if stage_scan and (
            not self._remaining or abs(x + travel - self._scan.stop_um) < 1e-9
        ):
            self._move_scan(self._scan.stop_um)
            self.properties[(self.xy, "ScanState")] = "Idle"
        return image, metadata

    def snap(self) -> None:
        """Capture an internally triggered optical exposure."""
        assert self.get_property(self.camera, "TRIGGER SOURCE") == "INTERNAL"
        self.expose()

    def get_image(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Return the last snapped optical frame or the native image."""
        if self._last_image is None:
            return self._native["getImage"](*args, **kwargs)
        return self._last_image.copy()

    def expose(self, travel_um: float = 0.0) -> np.ndarray:
        """Clock one exposure and render from independent device readbacks."""
        core = self.core
        driver = self._daq_driver
        exposure = float(core.getExposure())
        clocked = driver.running
        progressive = self.properties[self.camera, "SENSOR MODE"] == "PROGRESSIVE"
        slit_rows = None
        delay_rows = 0.0
        scan_rows = 0
        gate = exposure
        if progressive:
            assert self.properties[self.camera, KIND] == "PROGRAMABLE"
            assert self.properties[self.camera, SOURCE] == "VSYNC"
            gate = float(self.properties[self.camera, PERIOD])
            line_us = float(self.properties[self.camera, LINE])
            slit_rows = round((1000 * exposure - EXPOSURE_OFFSET_US) / line_us)
            delay_rows = 1000 * float(self.properties[self.camera, DELAY]) / line_us
            scan_rows = round(1000 * gate / line_us)
        clock = (
            driver.expose(gate)
            if clocked
            else CameraExposure(
                driver.digital.copy(),
                driver.digital.copy(),
                driver.galvos[None].copy(),
                driver.galvos.copy(),
            )
        )
        state = FrameState(
            clock=clock,
            clocked=clocked,
            xyz_um=(*core.getXYPosition(), core.getZPosition()),
            focus_um=float(core.getPosition(self.o3)),
            exposure_ms=exposure,
            roi=tuple(core.getROI()),
            powers=np.array([float(self.properties[key]) for key in self.laser_keys]),
            coefficients=self._mirror_driver.coefficients.copy(),
            voltage=self._mirror_driver.get_voltage(),
            alignment_open=self._shutter_driver.device.State == "Open",
            travel_um=travel_um,
            slit_rows=slit_rows,
            delay_rows=delay_rows,
            scan_rows=scan_rows,
            reverse=self.properties[self.camera, "READOUT DIRECTION"] == "BACKWARD",
        )
        self._last_image = self.render(state)
        return self._last_image.copy()

    def render(self, state: FrameState) -> np.ndarray:
        """Render the simulated specimen or alignment spot from device readbacks.

        Focus loss, mirror voltage error, illumination, galvo motion, and active
        ROI determine the pixels. The model is deterministic, not a calibrated
        optical transfer function, and does not read the planned MDA event.
        """
        focus_loss = (state.focus_um - self.focus_um) ** 2
        if state.alignment_open:
            center = self.alignment_center
            signal = 1400 * state.exposure_ms
            loss = focus_loss
        else:
            loss = focus_loss + float(
                np.sum(
                    ((state.voltage - self.wavefront_target(state.xyz_um)) / 0.01) ** 2
                )
            )
            if self.sample is not None:
                galvo_um = (state.clock.galvos - self.galvo_neutral) / np.array(
                    [
                        self.daq.image_mirror_calibration,
                        self.daq.projection_mirror_calibration,
                    ]
                )
                return self.optics.image(self.sample, state, galvo_um, loss)
            center = self.spot_center
            signal = (
                14000
                * state.exposure_ms
                * (state.powers @ state.clock.rising[:5])
                / 1500
            )
            image_offsets = (
                state.clock.galvos[:, 0] - self.galvo_neutral[0]
            ) / self.daq.image_mirror_calibration
            # The specimen signal changes along the physical scan direction.
            x = state.xyz_um[0] + image_offsets
            signal *= 1 + 0.1 * np.mean(np.sin(x / 10))
            if len(image_offsets) > 1:
                projection_offsets = (
                    state.clock.galvos[:, 1] / self.daq.projection_mirror_calibration
                )
                loss += float(np.mean((image_offsets + projection_offsets) ** 2))
        x, y, width, height = state.roi
        yy, xx = np.ogrid[y : y + height, x : x + width]
        sigma = 1.5 + loss
        image = self.optics.offset_adu + signal / (1 + loss) * np.exp(
            -((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (2 * sigma**2)
        )
        return np.clip(image, 0, 65535).astype(np.uint16)
