"""Trace real OPM commands through deterministic device and optical simulations."""

from dataclasses import asdict, dataclass
from importlib import import_module
from itertools import count
from types import SimpleNamespace

import numpy as np

from opm_v2.simulation.microscope import FrameState as FrameState
from opm_v2.simulation.microscope import SimulatedMicroscope
from opm_v2.utils import elveflow_control, sensorless_ao
from tests._hardware_mocks import (
    DAQDriver,
    FirmataBoard,
    PicardDriver,
    WaveKitDriver,
)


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
        """Bind a temporary configuration to the simulated SDK instances."""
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


class SimulatedOPMDevices(SimulatedMicroscope):
    """Record independent exposure readbacks from the shared simulator."""

    def __init__(self, controller, drivers, monkeypatch, sample=None):
        self.drivers = drivers
        self.mirror = controller.opm_ao_mirror
        self._last_state = None
        self._last_scan_x = None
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
        self._image_states = {}
        super().__init__(
            controller.mmc,
            controller.config,
            controller.opm_nidaq,
            controller.opm_ao_mirror,
            controller.opm_picard_shutter,
            sample=sample,
        )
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
        self.core.mda.events.frameReady.connect(self.record_frame)

    def close(self):
        self.core.mda.events.frameReady.disconnect(self.record_frame)
        super().close()

    def set_property(self, device, prop, value):
        super().set_property(device, prop, value)
        key = (device, prop)
        if key in self.properties:
            self.commands.append((device, prop, self.properties[key]))
        if key == (self.xy, "ScanState") and value == "Running":
            self.scan_starts.append(
                {"command_index": len(self.commands), **asdict(self._scan)}
            )

    def start_sequence(self, *args):
        self.sequence_attempts.append(args)
        super().start_sequence(*args)
        self.sequence_starts.append((len(self.commands), args))

    def start_live(self, interval_ms):
        super().start_live(interval_ms)
        self.live_starts.append((self.core.getExposure(), tuple(self.core.getROI())))

    def pop_live_image(self, *args, **kwargs):
        image = super().pop_live_image(*args, **kwargs)
        if self._live_active:
            self.live_frames.append(self._last_state)
        return image

    def _move_scan(self, x):
        super()._move_scan(x)
        self._last_scan_x = x

    def render(self, state):
        self._last_state = state
        if self.get_property(self.camera, "TRIGGER SOURCE") == "EXTERNAL":
            self.scan_frame_commands.append((self._last_scan_x, state.travel_um))
        return super().render(state)

    def pop_frame(self, *args, **kwargs):
        image, metadata = super().pop_frame(*args, **kwargs)
        self._image_states[id(image)] = self._last_state
        return image, metadata

    def snap(self):
        super().snap()
        self.measurements.append(self._last_state)

    def get_image(self, *args, **kwargs):
        image = super().get_image(*args, **kwargs)
        if self._last_state is not None:
            self._image_states[id(image)] = self._last_state
        return image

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
