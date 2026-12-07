"""Device-boundary fakes for the serial pump, Picard SDK, and NI tasks."""

from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from pymmcore_plus import CMMCorePlus


def make_mock_engine(*, core=None, mirror=None, config=None, simulate_hardware=True):
    """Initialize the real engine with mocked device interfaces."""
    from opm_v2.engine.opm_engine import OPMEngineV2
    from opm_v2.hardware.AOMirror import AOMirror
    from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ

    if core is None:
        core = MagicMock()
    if mirror is None:
        mirror = MagicMock(
            current_coeffs=np.zeros(2), optimized_reference_state="system_flat"
        )
    with (
        patch.object(OPMNIDAQ, "instance", return_value=MagicMock()),
        patch.object(AOMirror, "instance", return_value=mirror),
    ):
        engine = OPMEngineV2(
            core,
            Path("unused.json"),
            config=config if config is not None else {},
            simulate_hardware=simulate_hardware,
        )
    # MDAEngine keeps a weak reference; the test owns the mocked core.
    engine._test_core = core
    return engine


class DemoCore(CMMCorePlus):
    """Run native demo adapters while rejecting instrument configurations."""

    def loadSystemConfiguration(self, fileName="MMConfig_demo.cfg"):
        assert Path(fileName).name == "MMConfig_demo.cfg", (
            "Instrument configuration is forbidden in tests"
        )
        return super().loadSystemConfiguration(fileName)

    def loadDevice(self, label, moduleName, deviceName):
        assert moduleName in {"DemoCamera", "Utilities", "SequenceTester"}, (
            "Physical adapters must be mocked in tests"
        )
        return super().loadDevice(label, moduleName, deviceName)


class PumpSerial:
    """Emulate the pump's single-byte address, ACK, and response protocol."""

    def __init__(self, **settings):
        self.settings = settings
        self.writes = []
        self.commands = []
        self.replies = deque()
        self.pending = deque()
        self.buffer = None
        self.speed = 0.0
        self.forward = True
        self.remote = False
        self.closed = False

    def write(self, data):
        assert isinstance(data, bytes) and len(data) == 1
        self.writes.append(data)
        if data[0] & 0x80:
            self.replies.append(data)
        elif data == b"\n":
            self.buffer = ""
            self.replies.append(b"\x06")
        elif self.buffer is not None:
            if data == b"\r":
                command, self.buffer = self.buffer, None
                self.commands.append(command)
                if command in {"SR", "SK"}:
                    self.remote = command == "SR"
                elif command in {"K>", "K<"}:
                    self.forward = command == "K>"
                elif command.startswith("R") and command[1:].isdigit():
                    self.speed = int(command[1:]) / 100
                else:
                    raise AssertionError(f"Unexpected pump command: {command}")
            else:
                self.buffer += data.decode("ascii")
            self.replies.append(b"\x06")
        elif data in {b"%", b"R"}:
            sign = " " if self.speed == 0 else "+" if self.forward else "-"
            message = (
                "MOCK PUMP"
                if data == b"%"
                else f"{sign}{self.speed:.2f}{'R' if self.remote else 'K'}"
            ).encode("ascii")
            self.pending = deque(bytes([byte]) for byte in message[:-1])
            self.pending.append(bytes([message[-1] | 0x80]))
            self.replies.append(self.pending.popleft())
        elif data == b"\x06" and self.pending:
            self.replies.append(self.pending.popleft())
        else:
            raise AssertionError(f"Unexpected pump byte: {data!r}")

    def read(self):
        return self.replies.popleft() if self.replies else b""

    def close(self):
        self.closed = True


class DeviceSignal:
    def __init__(self):
        self.callbacks = []

    def __iadd__(self, callback):
        self.callbacks.append(callback)
        return self

    def emit(self, sender, args):
        for callback in self.callbacks:
            callback(sender, args)


class PicardDevice:
    """Expose SDK properties and state callbacks without loading .NET or USB."""

    def __init__(self):
        self.StateChanged = DeviceSignal()
        self.IsConnected = True
        self._state = "Closed"
        self.acknowledge = True
        self.failure = None
        self.requests = []
        self.identifiers = []

    def Open(self, identifier):
        self.identifiers.append(identifier)

    @property
    def State(self):
        return self._state

    @State.setter
    def State(self, value):
        self.requests.append(value)
        if self.failure is not None:
            raise self.failure
        if self.acknowledge:
            self._state = value
            self.StateChanged.emit(self, SimpleNamespace(State=value))


class DAQTask:
    """Record NI configuration and waveform writes, with injected task failures."""

    def __init__(self, driver, name):
        self.driver = driver
        self.name = name
        self.running = False
        self.cleared = False
        self.writes = []
        for method in (
            "CreateAOVoltageChan",
            "CreateDOChan",
            "CreateDIChan",
            "CfgInputBuffer",
            "CfgChangeDetectionTiming",
            "CfgDigEdgeStartTrig",
            "ExportSignal",
            "CfgSampClkTiming",
            "SetStartTrigRetriggerable",
        ):
            setattr(self, method, MagicMock(name=f"{name}.{method}"))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.running = False

    def _record(self, method, args=()):
        self.driver.commands.append((self.name, method))
        if self.driver.failure == (self.name, method):
            raise self.driver.DAQmxFunctions.InvalidTaskError("injected task failure")
        if args:
            self.writes.append((method, np.asarray(args[4]).copy(), args[0]))
            if args[5] is not None:
                args[5]._obj.value = args[0]

    def WriteAnalogF64(self, *args):
        self._record("WriteAnalogF64", args)

    def WriteDigitalLines(self, *args):
        self._record("WriteDigitalLines", args)

    def StartTask(self):
        self._record("StartTask")
        assert not self.cleared
        self.running = True

    def StopTask(self):
        self._record("StopTask")
        self.running = False

    def ClearTask(self):
        self._record("ClearTask")
        self.cleared = True
        self.running = False


class DAQDriver:
    def __init__(self):
        self.tasks = []
        self.commands = []
        self.failure = None
        self.DAQmxFunctions = SimpleNamespace(
            InvalidTaskError=type("InvalidTaskError", (RuntimeError,), {})
        )
        self.DAQmxResetDevice = MagicMock()
        for name in (
            "Volts",
            "ChanForAllLines",
            "ContSamps",
            "Rising",
            "ChangeDetectionEvent",
            "StartTrigger",
            "GroupByChannel",
            "GroupByScanNumber",
            "FiniteSamps",
        ):
            setattr(self, "DAQmx_Val_" + name, name)

    def Task(self, name):
        task = DAQTask(self, name)
        self.tasks.append(task)
        return task


class WaveKitDriver(SimpleNamespace):
    """Provide closed-loop SDK results and record cumulative mirror movement."""

    def __init__(self):
        super().__init__()
        self.voltage = np.zeros(52)
        camera = MagicMock()
        camera.get_raw_image.return_value = np.ones((4, 4))
        wfc = MagicMock()
        wfc.nb_actuators = 52
        wfc.move_to_relative_positions.side_effect = self.move
        wfc.move_to_absolute_positions.side_effect = self.set_voltage
        wfc.get_current_positions.side_effect = lambda: self.voltage.copy()
        wfc.get_positions_from_file.return_value = np.full(52, 0.1)
        manager = MagicMock()
        manager.get_actuator_prefs.return_value = SimpleNamespace(
            min_value=-100, max_value=100
        )
        manager.compute_closed_loop_iteration.return_value = (np.full(52, 0.01), 0.2)
        engine = MagicMock()
        slopes = object()
        engine.compute_slopes.return_value = (None, slopes)
        data = MagicMock()
        data.get_hasoslopes.return_value = (slopes,)
        phase = MagicMock()
        phase.get_statistics.return_value = (0.1, 0.3, 0.2, -0.1)
        phase.get_data.return_value = (np.arange(16).reshape(4, 4),)
        self.Camera = MagicMock(return_value=camera)
        self.WavefrontCorrector = MagicMock(return_value=wfc)
        self.CorrDataManager = MagicMock(return_value=manager)
        self.HasoEngine = MagicMock(return_value=engine)
        self.HasoSlopes = MagicMock(return_value=slopes)
        self.HasoData = MagicMock(return_value=data)
        self.SlopesPostProcessorList = MagicMock()
        self.ComputePhaseSet = MagicMock()
        self.LoopSmoothing = MagicMock()
        self.Compute = SimpleNamespace(phase_zonal=MagicMock(return_value=phase))
        self.E_CAMERA_ACQUISITION_MODE = SimpleNamespace(NEW="new")
        self.E_CAMERA_SYNCHRONIZATION_MODE = SimpleNamespace(SYNCHRONOUS="synchronous")
        self.E_COMPUTEPHASESET = SimpleNamespace(ZONAL="zonal")
        self.WavefrontCorrectorSet = MagicMock()
        self.WavefrontCorrectorSet.return_value.get_flat_mirror_positions.return_value = np.full(
            52, 0.2
        )
        self.HasoConfig = SimpleNamespace(
            get_config=MagicMock(
                return_value=(
                    object(),
                    SimpleNamespace(nb_subapertures=(4, 4), ulens_step=(1, 1)),
                    None,
                )
            )
        )
        self.dimensions = MagicMock()
        self.Pupil = MagicMock()
        self.ComputePupil = SimpleNamespace(
            fit_zernike_pupil=MagicMock(return_value=((2, 2), 2))
        )
        self.E_PUPIL_DETECTION = SimpleNamespace(AUTOMATIC="automatic")
        self.E_PUPIL_COVERING = SimpleNamespace(CIRCUMSCRIBED="circumscribed")
        self.E_MODAL = SimpleNamespace(ZERNIKE="zernike")
        self.E_ZERNIKE_NORM = SimpleNamespace(RMS="rms")
        self.ZernikePupil_t = MagicMock()
        self.coefficients = np.zeros(32)
        modal = MagicMock()
        modal.set_data.side_effect = self.set_coefficients
        modal.set_coefs_values.side_effect = self.set_coefficients
        modal.get_coefs_values.side_effect = lambda: (self.coefficients.copy(),)
        self.ModalCoef = MagicMock(return_value=modal)
        manager.compute_delta_command_from_delta_slopes.side_effect = (
            self.modal_voltages
        )

    def set_coefficients(self, coef_array, index_array, **_):
        self.coefficients = np.asarray(coef_array, dtype=float).copy()

    def modal_voltages(self, **_):
        delta = np.zeros(52)
        delta[: len(self.coefficients)] = self.coefficients * 0.01
        return delta

    def set_voltage(self, voltage):
        self.voltage = np.asarray(voltage).copy()

    def move(self, delta):
        self.voltage += delta
