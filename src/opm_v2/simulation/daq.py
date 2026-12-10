"""NI task and camera-clock simulation using the actual programmed buffers."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CameraExposure:
    """Digital and analog outputs during one camera exposure and its falling edge."""

    rising: np.ndarray
    falling: np.ndarray
    galvos: np.ndarray
    galvos_after: np.ndarray


class InvalidTaskError(RuntimeError):
    """Operation on an invalid DAQ task."""


class DAQTask:
    """Simulated NI task with retained configuration, waveform, and armed state."""

    def __init__(self, driver: DAQDriver, name: str) -> None:
        """Create an unarmed task with no configured channels or waveform."""
        self.driver = driver
        self.name = name
        self.running = False
        self.cleared = False
        self.analog_channels: list[tuple] = []
        self.digital_channel: tuple = ()
        self.input_channel: tuple = ()
        self.input_buffer: int | None = None
        self.change_detection: tuple = ()
        self.trigger: tuple = ()
        self.routes: dict[str, str] = {}
        self.clock: tuple = ()
        self.retriggerable = False
        self.waveform: np.ndarray | None = None

    def __enter__(self) -> DAQTask:
        """Enter the SDK task context."""
        return self

    def __exit__(self, *_args: Any) -> None:
        """Release the task at context exit."""
        if not self.cleared:
            self.ClearTask()

    def _check(self, method: str) -> None:
        """Reject operations on a released SDK task."""
        if self.cleared:
            raise InvalidTaskError(f"{method}: cleared task")

    def CreateAOVoltageChan(self, *args: Any) -> None:
        """Configure an output channel."""
        self.analog_channels.append(args)

    def CreateDOChan(self, *args: Any) -> None:
        """Configure the digital output port."""
        self.digital_channel = args

    def CreateDIChan(self, *args: Any) -> None:
        """Configure the camera trigger input."""
        self.input_channel = args

    def CfgInputBuffer(self, size: int) -> None:
        """Configure the input buffer size."""
        self.input_buffer = size

    def CfgChangeDetectionTiming(self, *args: Any) -> None:
        """Configure the camera edge detector."""
        self.change_detection = args

    def CfgDigEdgeStartTrig(self, *args: Any) -> None:
        """Configure the hardware start trigger."""
        self.trigger = args

    def ExportSignal(self, signal: str, route: str) -> None:
        """Connect an internal signal to a terminal."""
        self.routes[signal] = route

    def CfgSampClkTiming(self, *args: Any) -> None:
        """Configure the waveform sample clock."""
        self.clock = args

    def SetStartTrigRetriggerable(self, enabled: bool) -> None:
        """Enable repetition of a finite waveform on every trigger."""
        self.retriggerable = enabled

    def _write(self, method: str, args: tuple) -> None:
        """Buffer a waveform and apply static outputs when autostart is enabled."""
        self._check(method)
        count, auto_start, _, _, values, written, _ = args
        self.waveform = np.asarray(values).copy()
        if written is not None:
            written._obj.value = count
        if auto_start:
            if method == "WriteAnalogF64":
                self.driver.galvos = self.waveform[0].copy()
            else:
                self.driver.digital = self.waveform[0].copy()

    def WriteAnalogF64(self, *args: Any) -> None:
        """Load the analog waveform and apply autostarted static outputs."""
        self._write("WriteAnalogF64", args)

    def WriteDigitalLines(self, *args: Any) -> None:
        """Load the digital waveform and apply autostarted static outputs."""
        self._write("WriteDigitalLines", args)

    def StartTask(self) -> None:
        """Arm the task for hardware triggers."""
        self._check("StartTask")
        self.running = True
        if self.name == "TaskDO":
            self.driver.camera_edges = 0

    def StopTask(self) -> None:
        """Disarm the task without discarding its settings."""
        self._check("StopTask")
        self.running = False

    def ClearTask(self) -> None:
        """Release task resources."""
        self._check("ClearTask")
        self.cleared = True
        self.running = False
        self.driver._tasks.pop(self.name, None)


class DAQDriver:
    """Simulate NI tasks and consume their waveforms on camera edges."""

    task_type = DAQTask
    DAQmxFunctions = SimpleNamespace(InvalidTaskError=InvalidTaskError)
    DAQmx_Val_Volts = "Volts"
    DAQmx_Val_ChanForAllLines = "ChanForAllLines"
    DAQmx_Val_ContSamps = "ContSamps"
    DAQmx_Val_Rising = "Rising"
    DAQmx_Val_ChangeDetectionEvent = "ChangeDetectionEvent"
    DAQmx_Val_StartTrigger = "StartTrigger"
    DAQmx_Val_GroupByChannel = "GroupByChannel"
    DAQmx_Val_GroupByScanNumber = "GroupByScanNumber"
    DAQmx_Val_FiniteSamps = "FiniteSamps"

    def __init__(self, name: str = "Dev1") -> None:
        """Initialize a named device with idle analog and digital outputs."""
        self.name = name
        self._tasks: dict[str, DAQTask] = {}
        self.galvos = np.zeros(2)
        self.digital = np.zeros(8, dtype=np.uint8)
        self.camera_edges = 0

    def DAQmxResetDevice(self, name: str) -> None:
        """Invalidate every task and reset the physical outputs."""
        if name != self.name:
            raise InvalidTaskError(f"Unknown DAQ device: {name}")
        for task in self._tasks.values():
            task.running = False
            task.cleared = True
        self._tasks.clear()
        self.galvos[:] = 0
        self.digital[:] = 0

    def Task(self, name: str) -> DAQTask:
        """Create a new named task."""
        task = self.task_type(self, name)
        self._tasks[name] = task
        return task

    def active_task(self, name: str) -> DAQTask:
        """Return the armed task matching a physical signal path."""
        task = self._tasks.get(name)
        assert task is not None, f"{name} has not been programmed"
        assert task.running, f"{name} is not running"
        return task

    @property
    def running(self) -> bool:
        """Whether every camera-clocked task is armed."""
        return all(
            (task := self._tasks.get(f"Task{name}")) is not None and task.running
            for name in ("DI", "DO", "AO")
        )

    def expose(self, exposure_ms: float) -> CameraExposure:
        """Advance the programmed waveforms on one camera exposure."""
        di, do, ao = (self.active_task(f"Task{name}") for name in ("DI", "DO", "AO"))
        camera = di.input_channel[0]
        assert camera == f"/{self.name}/PFI0"
        assert di.input_buffer == 0
        assert di.change_detection[:2] == (camera, camera)
        assert di.trigger == (camera, self.DAQmx_Val_Rising)
        change = di.routes[self.DAQmx_Val_ChangeDetectionEvent]
        assert change == f"/{self.name}/PFI2"
        assert di.routes[self.DAQmx_Val_StartTrigger] == f"/{self.name}/PFI1"
        assert do.clock[0] == change and do.clock[3] == self.DAQmx_Val_ContSamps
        assert do.digital_channel == (
            f"/{self.name}/port0/line0:7",
            "DO_LaserControl",
            self.DAQmx_Val_ChanForAllLines,
        )
        assert [entry[0] for entry in ao.analog_channels] == [
            f"/{self.name}/ao0",
            f"/{self.name}/ao1",
        ]
        digital = do.waveform
        assert digital is not None and len(digital) == do.clock[-1]
        assert len(digital) % 2 == 0
        index = self.camera_edges % len(digital)
        rising, falling = digital[index : index + 2]
        self.camera_edges += 2

        galvos = self.galvos[None]
        after = self.galvos
        if ao.clock:
            analog = ao.waveform
            assert analog is not None and len(analog) == ao.clock[-1]
            if ao.clock[0] == change:
                assert len(analog) == len(digital)
                galvos, after = analog[index : index + 1], analog[index + 1]
            else:
                assert ao.clock[0] == "" and ao.clock[3] == self.DAQmx_Val_FiniteSamps
                assert ao.trigger == (camera, self.DAQmx_Val_Rising)
                assert ao.retriggerable
                assert abs(len(analog) - 1 - exposure_ms * ao.clock[1] / 1000) <= 1
                galvos, after = analog[:-1], analog[-1]
        self.galvos = after.copy()
        self.digital = falling.copy()
        return CameraExposure(
            rising.copy(), falling.copy(), galvos.copy(), after.copy()
        )
