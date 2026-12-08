"""Device-boundary fakes for the serial pump, Picard SDK, and NI tasks."""

from collections import deque
from dataclasses import dataclass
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
        core.hasPropertyLimits.return_value = False
        core.getAllowedPropertyValues.return_value = ()
        core.isPropertyReadOnly.return_value = False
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
        """Load only the native Micro-Manager demo configuration."""
        assert Path(fileName).name == "MMConfig_demo.cfg", (
            "Instrument configuration is forbidden in tests"
        )
        return super().loadSystemConfiguration(fileName)

    def loadDevice(self, label, moduleName, deviceName):
        """Reject non-demo device adapters before delegating to MMCore."""
        assert moduleName in {"DemoCamera", "Utilities", "SequenceTester"}, (
            "Physical adapters must be mocked in tests"
        )
        return super().loadDevice(label, moduleName, deviceName)


class PumpSerial:
    """Emulate the pump's single-byte address, ACK, and response protocol."""

    def __init__(self, **settings):
        """Initialize the byte-level protocol and retained pump state."""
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
        """Validate one protocol byte and generate the corresponding reply."""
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
        """Read the next queued response byte, or empty bytes."""
        return self.replies.popleft() if self.replies else b""

    def close(self):
        """Record closure of the emulated serial transport."""
        self.closed = True


class DeviceSignal:
    """Synchronous callback collection implementing the Picard event interface."""

    def __init__(self):
        """Start with no connected callbacks."""
        self.callbacks = []

    def __iadd__(self, callback):
        """Connect a callback using the SDK event subscription syntax."""
        self.callbacks.append(callback)
        return self

    def emit(self, sender, args):
        """Notify every connected callback with SDK-shaped arguments."""
        for callback in self.callbacks:
            callback(sender, args)


class PicardDevice:
    """Expose SDK properties and state callbacks without loading .NET or USB."""

    def __init__(self):
        """Initialize a connected, closed shutter with configurable acknowledgement."""
        self.StateChanged = DeviceSignal()
        self.IsConnected = True
        self._state = "Closed"
        self.acknowledge = True
        self.failure = None
        self.requests = []
        self.identifiers = []

    def Open(self, identifier):
        """Record the requested USB device identifier."""
        self.identifiers.append(identifier)

    @property
    def State(self):
        """Return the shutter state acknowledged by the emulated SDK."""
        return self._state

    @State.setter
    def State(self, value):
        """Record the requested state and emit an acknowledgement unless disabled."""
        self.requests.append(value)
        if self.failure is not None:
            raise self.failure
        if self.acknowledge:
            self._state = value
            self.StateChanged.emit(self, SimpleNamespace(State=value))


class UsbError(RuntimeError):
    """Emulated Picard USB transport exception."""

    pass


class PicardDriver(SimpleNamespace):
    """Provide the shutter constructor, state enumeration, and USB exception type."""

    def __init__(self, device=None):
        """Expose a supplied shutter device or create a fresh one."""
        self.device = device if device is not None else PicardDevice()
        super().__init__(
            Shutter=lambda: self.device,
            ShutterState=SimpleNamespace(Open="Open", Closed="Closed"),
            UsbDeviceException=UsbError,
        )


class FirmataPin:
    """Track pin writes and input reporting for the fluidics handshake."""

    def __init__(self, board):
        """Associate the pin with its board and initialize its callback state."""
        self.board = board
        self.writes = []
        self.callback = None
        self.reporting = False

    def write(self, value):
        """Queue a board acknowledgement on a completed high-to-low pulse."""
        if self.writes and self.writes[-1] and not value:
            self.board.pending_ack = True
            self.board.pulses += 1
        self.writes.append(bool(value))

    def register_callback(self, callback):
        """Register the input acknowledgement callback."""
        self.callback = callback

    def enable_reporting(self):
        """Enable delivery of input events."""
        self.reporting = True


class FirmataBoard:
    """Acknowledge a complete output pulse on the enabled input pin."""

    def __init__(self):
        """Initialize input/output pins and handshake state."""
        self.output = FirmataPin(self)
        self.input = FirmataPin(self)
        self.pin_requests = []
        self.intervals_ms = []
        self.pending_ack = False
        self.pulses = 0
        self.closed = False

    def get_pin(self, location):
        """Record the requested pin descriptor and return its input or output."""
        self.pin_requests.append(location)
        return self.output if location.endswith(":o") else self.input

    def setSamplingInterval(self, interval):
        """Record the requested input sampling interval in milliseconds."""
        self.intervals_ms.append(interval)

    def iterate(self):
        """Deliver a pending acknowledgement only when input reporting is enabled."""
        assert self.pending_ack and self.input.reporting, (
            "OB1 is waiting without a pulse"
        )
        self.pending_ack = False
        self.input.callback(1)

    def exit(self):
        """Require a low output before recording closure."""
        assert not self.output.writes[-1]
        self.closed = True


@dataclass(frozen=True)
class CameraExposure:
    """Physical outputs during one camera exposure and on its falling edge."""

    rising: np.ndarray
    falling: np.ndarray
    galvos: np.ndarray
    galvos_after: np.ndarray


class DAQTask:
    """Record NI configuration and waveform writes, with injected task failures."""

    def __init__(self, driver, name):
        """Initialize SDK configuration call recorders and waveform storage."""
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
        """Return the task for SDK context-manager use."""
        return self

    def __exit__(self, *_):
        """Release the task when its SDK context exits."""
        self.running = False
        self.cleared = True

    def _record(self, method, args=()):
        """Record the SDK call, emulate its buffer write, and inject configured failures."""
        self.driver.commands.append((self.name, method))
        if self.cleared:
            raise self.driver.DAQmxFunctions.InvalidTaskError("cleared task")
        if self.driver.failure == (self.name, method):
            raise self.driver.DAQmxFunctions.InvalidTaskError("injected task failure")
        if args:
            self.writes.append((method, np.asarray(args[4]).copy(), args[0]))
            if args[5] is not None:
                args[5]._obj.value = args[0]
            if args[1]:
                if method == "WriteAnalogF64":
                    self.driver.galvos = self.writes[-1][1][0].copy()
                else:
                    self.driver.digital = self.writes[-1][1][0].copy()

    def WriteAnalogF64(self, *args):
        """Record an analog waveform and update autostarted outputs."""
        self._record("WriteAnalogF64", args)

    def WriteDigitalLines(self, *args):
        """Record a digital waveform and update autostarted outputs."""
        self._record("WriteDigitalLines", args)

    def StartTask(self):
        """Arm the task; reset the camera-edge counter for digital playback."""
        self._record("StartTask")
        self.running = True
        if self.name == "TaskDO":
            self.driver.camera_edges = 0

    def StopTask(self):
        """Stop the task without clearing its configuration."""
        self._record("StopTask")
        self.running = False

    def ClearTask(self):
        """Invalidate the task until it is recreated."""
        self._record("ClearTask")
        self.cleared = True
        self.running = False


class DAQDriver:
    """Consume the actual SDK buffers on camera edges, not acquisition metadata."""

    def __init__(self, name="Dev1"):
        """Initialize inactive tasks, zero outputs, and NI SDK constants."""
        self.name = name
        self.tasks = []
        self.commands = []
        self.failure = None
        self.hold_reset = False
        self.reset_in_progress = False
        self.task_attempts = []
        self.galvos = np.zeros(2)
        self.digital = np.zeros(8, dtype=np.uint8)
        self.camera_edges = 0
        self.DAQmxFunctions = SimpleNamespace(
            InvalidTaskError=type("InvalidTaskError", (RuntimeError,), {})
        )
        self.DAQmxResetDevice = MagicMock(side_effect=self._reset_device)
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

    def _reset_device(self, name):
        """Invalidate tasks, zero outputs, and emulate an optional reset hold."""
        assert name == self.name
        for task in self.tasks:
            task.cleared = True
            task.running = False
        self.galvos[:] = 0
        self.digital[:] = 0
        self.reset_in_progress = self.hold_reset
        self.hold_reset = False

    def Task(self, name):
        """Construct a fresh named task unless the simulated device is resetting."""
        self.task_attempts.append(name)
        if self.reset_in_progress:
            raise self.DAQmxFunctions.InvalidTaskError(
                "Device not available for routing (-89130)"
            )
        task = DAQTask(self, name)
        self.tasks.append(task)
        return task

    def active_task(self, name):
        """Find the newest uncleared task and require it to be running."""
        for task in reversed(self.tasks):
            if task.name == name and not task.cleared:
                assert task.running, f"{name} is not running"
                return task
        raise AssertionError(f"{name} has not been programmed")

    def expose(self, exposure_ms):
        """Clock one rising/falling edge pair and return the emitted signals."""
        di, do, ao = (self.active_task(f"Task{name}") for name in ("DI", "DO", "AO"))
        camera = di.CreateDIChan.call_args.args[0]
        assert camera == f"/{self.name}/PFI0"
        assert di.CfgChangeDetectionTiming.call_args.args[:2] == (camera, camera)
        assert di.CfgDigEdgeStartTrig.call_args.args == (camera, self.DAQmx_Val_Rising)
        routes = dict(call.args for call in di.ExportSignal.call_args_list)
        change = routes[self.DAQmx_Val_ChangeDetectionEvent]
        assert change == f"/{self.name}/PFI2"
        assert routes[self.DAQmx_Val_StartTrigger] == f"/{self.name}/PFI1"
        clock = do.CfgSampClkTiming.call_args.args
        assert clock[0] == change and clock[3] == self.DAQmx_Val_ContSamps
        assert do.CreateDOChan.call_args.args == (
            f"/{self.name}/port0/line0:7",
            "DO_LaserControl",
            self.DAQmx_Val_ChanForAllLines,
        )
        assert [entry.args[0] for entry in ao.CreateAOVoltageChan.call_args_list] == [
            f"/{self.name}/ao0",
            f"/{self.name}/ao1",
        ]
        digital = do.writes[-1][1]
        assert len(digital) == clock[-1] and len(digital) % 2 == 0
        index = self.camera_edges % len(digital)
        rising, falling = digital[index : index + 2]
        self.camera_edges += 2

        galvos = self.galvos[None]
        after = self.galvos
        if ao.CfgSampClkTiming.called:
            analog = ao.writes[-1][1]
            clock = ao.CfgSampClkTiming.call_args.args
            assert len(analog) == clock[-1]
            if clock[0] == change:
                assert len(analog) == len(digital)
                galvos, after = analog[index : index + 1], analog[index + 1]
            else:
                assert clock[0] == "" and clock[3] == self.DAQmx_Val_FiniteSamps
                assert ao.CfgDigEdgeStartTrig.call_args.args == (
                    camera,
                    self.DAQmx_Val_Rising,
                )
                ao.SetStartTrigRetriggerable.assert_called_with(True)
                assert abs((len(analog) - 1) - exposure_ms * clock[1] / 1000) <= 1
                galvos, after = analog[:-1], analog[-1]
        self.galvos = after.copy()
        self.digital = falling.copy()
        return CameraExposure(
            rising.copy(), falling.copy(), galvos.copy(), after.copy()
        )


class WaveKitDriver(SimpleNamespace):
    """Provide closed-loop SDK results and record cumulative mirror movement."""

    def __init__(self, system_flat=0.1, factory_flat=0.2):
        """Emulate the SDK with 52 actuators and separate system/factory flats."""
        super().__init__()
        self.voltage = np.zeros(52)
        self.system_flat = np.full(52, system_flat)
        camera = MagicMock()
        camera.get_raw_image.return_value = np.ones((4, 4))
        wfc = MagicMock()
        wfc.nb_actuators = 52
        wfc.move_to_relative_positions.side_effect = self.move
        wfc.move_to_absolute_positions.side_effect = self.set_voltage
        wfc.get_current_positions.side_effect = lambda: self.voltage.copy()
        wfc.get_positions_from_file.return_value = self.system_flat.copy()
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
            52, factory_flat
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
        """Copy the modal values supplied by the production controller."""
        self.coefficients = np.asarray(coef_array, dtype=float).copy()

    def modal_voltages(self, **_):
        """Map coefficients to actuator deltas using a deterministic linear surrogate."""
        delta = np.zeros(52)
        delta[: len(self.coefficients)] = self.coefficients * 0.01
        return delta

    def set_voltage(self, voltage):
        """Replace actuator readbacks with the absolute voltage command."""
        self.voltage = np.asarray(voltage).copy()

    def move(self, delta):
        """Add the relative voltage command to the retained actuator state."""
        self.voltage += delta
