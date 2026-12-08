"""Trace real OPM commands through deterministic device and optical simulations."""

from dataclasses import dataclass
from importlib import import_module
from itertools import count
from types import SimpleNamespace

import numpy as np
from pymmcore_plus import PropertyType

from opm_v2.utils import elveflow_control, sensorless_ao
from tests._hardware_mocks import (
    CameraExposure,
    DAQDriver,
    FirmataBoard,
    PicardDriver,
    WaveKitDriver,
)
from tests._specimen import ObliqueCamera


@dataclass
class MockDeviceDrivers:
    """Install SDK fakes before constructing the production controllers."""

    daq: DAQDriver
    mirror: WaveKitDriver
    shutter: PicardDriver
    boards: list[FirmataBoard]

    @classmethod
    def install(cls, monkeypatch):
        """Replace vendor SDK I/O before constructing the production controllers."""
        drivers = cls(
            DAQDriver("MockDev"), WaveKitDriver(0.001, 0.002), PicardDriver(), []
        )
        for module, attribute, driver in (
            ("OPMNIDAQ", "daqmx", drivers.daq),
            ("AOMirror", "wkpy", drivers.mirror),
            ("PicardShutter", "PiUsbNet", drivers.shutter),
        ):
            monkeypatch.setattr(
                import_module(f"opm_v2.hardware.{module}"), attribute, driver
            )

        def connect_board(_port):
            """Create and retain a board for each mocked serial connection."""
            board = FirmataBoard()
            drivers.boards.append(board)
            return board

        ob1 = import_module("opm_v2.hardware.ElveFlow")
        monkeypatch.setattr(ob1.pyfirmata2, "Arduino", connect_board)
        monkeypatch.setattr(ob1, "perf_counter", count(step=0.25).__next__)
        return drivers

    def configure(self, config, directory):
        """Point a temporary config at fake SDKs while keeping physical controller paths enabled."""
        config["OPM"].update(
            simulate_hardware=False,
            fluidics_enabled=config["acq_config"]["fluidics"] != "none",
            circular_buffer_mb=64,
        )
        config["AOMirror"].update(
            wfc_config_path=str(directory / "mirror.dat"),
            haso_config_path=str(directory / "sensor.dat"),
            wfc_correction_path=str(directory / "interaction.aoc"),
            wfc_flat_path=str(directory / "flat.wcs"),
        )
        config["NIDAQ"]["name"] = self.daq.name
        config["OB1"]["port"] = "mock"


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


class SimulatedOPMDevices:
    """Native demo frame delivery with SDK-clocked illumination and stage motion."""

    focus_um = 0.4

    def __init__(self, controller, drivers, monkeypatch, sample=None):
        """Attach device readbacks and deterministic optics to a real GUI controller.

        Native demo adapters retain stage, camera, sequence, and MDA behavior.
        Only device I/O and delivered pixel values are replaced. An optional fixed
        specimen enables tests of spatial sampling and tile assembly.
        """
        self.core = core = controller.mmc
        self.drivers = drivers
        self.mirror = controller.opm_ao_mirror
        self.daq = controller.opm_nidaq
        assert not controller.opm_engine.simulate_hardware
        assert not self.mirror.simulate and not self.daq.simulate
        self.commands = []
        self.measurements = []
        self.frames = []
        self.live_frames = []
        self.live_starts = []
        self.sequence_starts = []
        self.sequence_attempts = []
        self.scan_starts = []
        self.scan_frame_commands = []
        self.settling_delays = []
        self._remaining = 0
        self._live_active = False
        self._sequence_index = 0
        self._last_image = None
        self._last_state = None
        self._image_states = {}
        config = controller.config
        self.xy = core.getXYStageDevice()
        self.camera = core.getCameraDevice()
        self.o3 = config["O2O3-autofocus"]["O3_stage_name"]
        core.loadDevice(self.o3, "DemoCamera", "DStage")
        core.initializeDevice(self.o3)
        self.laser_keys = [
            (config["Lasers"]["name"], name + " - PowerSetpoint (%)")
            for name in config["Lasers"]["laser_names"]
        ]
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
        self.target_voltage = drivers.mirror.system_flat.copy()
        self.target_voltage[:32] += 0.0008
        self.wavefront_target = lambda _xyz: self.target_voltage
        self.properties = {
            (self.xy, "MotorSpeedX-S(mm/s)"): "1.0",
            (self.xy, "MotorSpeedY-S(mm/s)"): "1.0",
            (self.xy, "ScanPattern"): "Raster",
            (self.xy, "ScanSlowAxis"): "Null (1D scan)",
            (self.xy, "ScanFastAxis"): "1st axis",
            (self.xy, "ScanSettlingTime(ms)"): "0",
            (self.xy, "ScanFastAxisStartPosition(mm)"): "0",
            (self.xy, "ScanFastAxisStopPosition(mm)"): "0",
            (self.xy, "ScanState"): "Idle",
            (self.camera, "Trigger"): "NORMAL",
            (self.camera, "TriggerPolarity"): "POSITIVE",
            (self.camera, "TRIGGER SOURCE"): "INTERNAL",
            (self.camera, "CONVERSION FACTOR OFFSET"): str(self.optics.offset_adu),
            (self.camera, "CONVERSION FACTOR COEFF"): "1.0",
            (config["PLC"]["name"], config["PLC"]["position"]): "0",
            (config["PLC"]["name"], config["PLC"]["cellconfig"]): "0",
            **dict.fromkeys(self.laser_keys, "0"),
        }
        allowed = {
            (self.camera, "Trigger"): ("NORMAL", "START"),
            (self.camera, "TriggerPolarity"): ("POSITIVE", "NEGATIVE"),
            (self.camera, "TRIGGER SOURCE"): ("INTERNAL", "EXTERNAL"),
            (self.xy, "ScanState"): ("Idle", "Running"),
        }
        virtual_devices = {config["Lasers"]["name"], config["PLC"]["name"]}
        native_get = core.getProperty
        native_set = core.setProperty
        native_has = core.hasProperty
        native_wait = core.waitForDevice
        native_type = core.getPropertyType
        native_readonly = core.isPropertyReadOnly
        native_allowed = core.getAllowedPropertyValues
        native_limits = core.hasPropertyLimits
        native_start = core.startSequenceAcquisition
        native_live_start = core._do_start_continuous_sequence_acquisition
        native_stop = core.stopSequenceAcquisition
        native_pop = core.popNextImageAndMD
        native_pop_image = core.popNextImage
        native_image = core.getImage

        def get_property(device, prop):
            """Read a virtual device property or delegate to the native demo adapter."""
            key = (device, prop)
            return (
                self.properties[key]
                if key in self.properties
                else native_get(device, prop)
            )

        def set_property(device, prop, value):
            """Apply device settings and enforce DAQ/camera/ASI arming order."""
            key = (device, prop)
            if key not in self.properties:
                return native_set(device, prop, value)
            if key in allowed:
                assert value in allowed[key], f"Invalid {device}.{prop}: {value}"
            if "MotorSpeed" in prop:
                value = round(float(value), 4)
                assert value > 0
            if key in self.laser_keys:
                assert 0 <= float(value) <= 100
            self.commands.append((device, prop, str(value)))
            if key == (self.xy, "ScanState") and value == "Running":
                assert self._remaining > 0, (
                    "ASI started before a camera sequence was armed"
                )
                assert self.daq.running(), "ASI started without running DAQ tasks"
                assert get_property(self.camera, "TRIGGER SOURCE") == "EXTERNAL"
                assert get_property(self.camera, "Trigger") == "START"
                assert get_property(self.camera, "TriggerPolarity") == "POSITIVE"
                start = (
                    float(get_property(self.xy, "ScanFastAxisStartPosition(mm)")) * 1000
                )
                stop = (
                    float(get_property(self.xy, "ScanFastAxisStopPosition(mm)")) * 1000
                )
                assert abs(core.getXPosition() - start) <= 0.1
                self.scan_starts.append(
                    {
                        "command_index": len(self.commands),
                        "start_um": start,
                        "stop_um": stop,
                        "speed_mm_s": float(
                            get_property(self.xy, "MotorSpeedX-S(mm/s)")
                        ),
                    }
                )
            self.properties[key] = str(value)

        def start_sequence(*args):
            """Arm the native sequence after the simulated DAQ starts."""
            self.sequence_attempts.append(args)
            assert self.daq.programmed() and self.daq.running()
            self._remaining = int(args[-3])
            self._sequence_index = 0
            self.sequence_starts.append((len(self.commands), args))
            return native_start(*args)

        def stop_sequence(*args):
            """Stop frame delivery and the native camera sequence."""
            self._remaining = 0
            self._live_active = False
            return native_stop(*args)

        def start_live(interval_ms):
            """Start native live preview with internal triggering and required DAQ playback."""
            if any(self.daq.channel_states):
                assert self.daq.programmed() and self.daq.running()
            assert get_property(self.camera, "TRIGGER SOURCE") == "INTERNAL"
            native_live_start(interval_ms)
            self._live_active = True
            self.live_starts.append((core.getExposure(), tuple(core.getROI())))

        def pop_live_image(*args, **kwargs):
            """Read the native live buffer and render a device-clocked preview frame."""
            image = native_pop_image(*args, **kwargs)
            if self._live_active:
                image = self.expose()
                self.live_frames.append(self._last_state)
            return image

        def pop_frame(*args, **kwargs):
            """Deliver a native sequence frame with pixels derived from actual device state.

            For an ASI scan, use a bounded ideal constant-speed trajectory. This
            deliberately omits acceleration, trigger jitter and deceleration;
            extra camera exposures after the scan remain at the stopped stage.
            """
            _, metadata = native_pop(*args, **kwargs)
            assert self._remaining > 0
            stage_scan = self.daq.scan_type == "stage"
            travel = 0.0
            stage_finished = False
            if stage_scan:
                if self._sequence_index == 0:
                    assert get_property(self.xy, "ScanState") == "Running", (
                        "No ASI start pulse"
                    )
                scan = self.scan_starts[-1]
                direction = np.sign(scan["stop_um"] - scan["start_um"])
                # The camera can keep exposing after ASI reaches its stop. Do
                # not invent constant-speed motion past the commanded interval.
                pitch = scan["speed_mm_s"] * core.getExposure()  # mm/s * ms = um
                distance = abs(scan["stop_um"] - scan["start_um"])
                offset = min(pitch * self._sequence_index, distance)
                travel = direction * min(pitch, distance - offset)
                x = scan["start_um"] + direction * offset
                stage_finished = distance - offset <= pitch
                core.setXYPosition(x, core.getYPosition())
                core.waitForDevice(self.xy)
                self.scan_frame_commands.append((x, travel))
            else:
                assert get_property(self.camera, "TRIGGER SOURCE") == "INTERNAL"
            image = self.expose(travel)
            self._image_states[id(image)] = self._last_state
            self._sequence_index += 1
            self._remaining -= 1
            if stage_scan and (stage_finished or self._remaining == 0):
                core.setXYPosition(scan["stop_um"], core.getYPosition())
                core.waitForDevice(self.xy)
                self.properties[(self.xy, "ScanState")] = "Idle"
            return image, metadata

        def snap():
            """Capture an internally triggered exposure and retain its measurement state."""
            assert get_property(self.camera, "TRIGGER SOURCE") == "INTERNAL"
            self.expose()
            self.measurements.append(self._last_state)

        def get_image(*args, **kwargs):
            """Return the latest optical frame or delegate before any exposure occurs."""
            if self._last_image is None:
                return native_image(*args, **kwargs)
            image = self._last_image.copy()
            self._image_states[id(image)] = self._last_state
            return image

        for name, method in {
            "getProperty": get_property,
            "setProperty": set_property,
            "hasProperty": lambda d, p: (d, p) in self.properties or native_has(d, p),
            "waitForDevice": lambda d: None if d in virtual_devices else native_wait(d),
            "getPropertyType": lambda d, p: (
                (PropertyType.Float if "Speed" in p else PropertyType.String)
                if (d, p) in self.properties
                else native_type(d, p)
            ),
            "hasPropertyLimits": lambda d, p: (
                False if (d, p) in self.properties else native_limits(d, p)
            ),
            "isPropertyReadOnly": lambda d, p: (
                False if (d, p) in self.properties else native_readonly(d, p)
            ),
            "getAllowedPropertyValues": lambda d, p: (
                allowed.get((d, p), ())
                if (d, p) in self.properties
                else native_allowed(d, p)
            ),
            "startSequenceAcquisition": start_sequence,
            "_do_start_continuous_sequence_acquisition": start_live,
            "stopSequenceAcquisition": stop_sequence,
            "popNextImageAndMD": pop_frame,
            "popNextImage": pop_live_image,
            "_do_snap_image": snap,
            "getImage": get_image,
        }.items():
            monkeypatch.setattr(core, name, method)

        monkeypatch.setattr(
            sensorless_ao,
            "time",
            SimpleNamespace(
                time=sensorless_ao.time.time, sleep=self.settling_delays.append
            ),
        )
        monkeypatch.setattr(
            elveflow_control, "time", SimpleNamespace(sleep=self.settling_delays.append)
        )
        core.mda.events.frameReady.connect(self.record_frame)

    def close(self):
        """Disconnect the MDA frame listener before fixture teardown."""
        self.core.mda.events.frameReady.disconnect(self.record_frame)

    def assert_galvo_handoff(self):
        """Verify the physical neutral reset and any stopped preview preparation."""
        driver = self.drivers.daq
        reset_command = max(
            i
            for i, command in enumerate(driver.commands)
            if command == ("ResetAO", "WriteAnalogF64")
        )
        playback_start = max(
            i
            for i, command in enumerate(driver.commands)
            if command == ("TaskAO", "StartTask")
        )
        assert reset_command > playback_start
        reset = next(task for task in reversed(driver.tasks) if task.name == "ResetAO")
        np.testing.assert_allclose(reset.writes[-1][1][0], self.galvo_neutral)
        # Preparing a stopped projection or mirror waveform deliberately writes
        # its first analog sample after the reset. No camera exposure occurs.
        expected = (
            self.daq.analog_waveform[0] if self.daq.programmed() else self.galvo_neutral
        )
        np.testing.assert_allclose(driver.galvos, expected)

    def record_frame(self, image, _event, _metadata):
        """Associate the delivered image with its exact exposure readback, even after queued Qt delivery."""
        # Qt can deliver queued frameReady signals after the next exposure.
        state = self._image_states.pop(id(image))
        assert state.clocked, "Acquisition frame captured without DAQ clock"
        self.frames.append(state)

    def expose(self, travel_um=0.0):
        """Clock one exposure and render from measured actuator, stage, and camera state.

        Parameters
        ----------
        travel_um : float
            Signed physical X travel during the exposure, in micrometers.

        Returns
        -------
        numpy.ndarray
            Independent camera image in the active ROI.
        """
        core = self.core
        driver = self.drivers.daq
        exposure = float(core.getExposure())
        clocked = self.daq.running()
        clock = (
            driver.expose(exposure)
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
            coefficients=self.mirror.current_coeffs.copy(),
            voltage=self.drivers.mirror.voltage.copy(),
            alignment_open=self.drivers.shutter.device.State == "Open",
            travel_um=travel_um,
        )
        self._last_state = state
        self._last_image = self.render(state)
        return self._last_image.copy()

    def render(self, state):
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
