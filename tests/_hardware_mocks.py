"""Device-boundary fakes for Picard, WaveKit, and NI SDKs."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from pymmcore_plus import CMMCorePlus

from opm_v2.simulation.daq import CameraExposure as CameraExposure
from opm_v2.simulation.daq import DAQDriver as SimulatedDAQDriver
from opm_v2.simulation.daq import DAQTask as SimulatedDAQTask
from opm_v2.simulation.peripherals import (
    PicardDevice as SimulatedPicardDevice,
)
from opm_v2.simulation.peripherals import (
    PicardDriver as SimulatedPicardDriver,
)
from opm_v2.simulation.peripherals import (
    UsbError as UsbError,
)
from opm_v2.simulation.wavekit import WaveKitDriver as SimulatedWaveKitDriver


def make_mock_engine(*, core=None, mirror=None, config=None):
    """Initialize the real engine with mocked device interfaces."""
    from opm_v2.engine.opm_engine import OPMEngineV2
    from opm_v2.hardware.AOMirror import AOMirror
    from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ

    if core is None:
        core = MagicMock()
        core.hasProperty.return_value = False
        core.getXYStageDevice.return_value = ""
        core.getDeviceTimeoutMs.return_value = 5000
        core.getTimeoutMs.return_value = 5000
        core.hasDeviceTimeout.return_value = False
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
            config=config
            if config is not None
            else {"OPM": {"circular_buffer_mb": 64}},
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


class PicardDevice(SimulatedPicardDevice):
    """Trace shutter requests and inject acknowledgement failures."""

    def __init__(self):
        super().__init__()
        self.IsConnected = True
        self.acknowledge = True
        self.failure = None
        self.requests = []
        self.identifiers = []

    def Open(self, identifier):
        self.identifiers.append(identifier)

    @SimulatedPicardDevice.State.setter
    def State(self, value):
        self.requests.append(value)
        if self.failure is not None:
            raise self.failure
        if self.acknowledge:
            SimulatedPicardDevice.State.fset(self, value)


class PicardDriver(SimulatedPicardDriver):
    def __init__(self, device=None):
        super().__init__(device if device is not None else PicardDevice())


class DAQTask(SimulatedDAQTask):
    """Spy on the real simulated SDK configuration and inject task faults."""

    def __init__(self, driver, name):
        super().__init__(driver, name)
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
            setattr(self, method, MagicMock(wraps=getattr(self, method)))

    def _check(self, method):
        self.driver.commands.append((self.name, method))
        super()._check(method)
        if self.driver.failure == (self.name, method):
            raise self.driver.DAQmxFunctions.InvalidTaskError("injected task failure")

    def _write(self, method, args):
        super()._write(method, args)
        self.writes.append((method, self.waveform.copy(), args[0]))


class DAQDriver(SimulatedDAQDriver):
    """Retain test-only task traces and injected SDK faults."""

    task_type = DAQTask

    def __init__(self, name="Dev1"):
        super().__init__(name)
        self.tasks = []
        self.commands = []
        self.failure = None
        self.hold_reset = False
        self.reset_in_progress = False
        self.task_attempts = []
        self.DAQmxResetDevice = MagicMock(side_effect=self._reset_device)

    def _reset_device(self, name):
        super().DAQmxResetDevice(name)
        self.reset_in_progress = self.hold_reset
        self.hold_reset = False

    def Task(self, name):
        self.task_attempts.append(name)
        if self.reset_in_progress:
            raise self.DAQmxFunctions.InvalidTaskError(
                "Device not available for routing (-89130)"
            )
        task = super().Task(name)
        self.tasks.append(task)
        return task


def _spy_component(component):
    """Retain actual SDK state and wrap its methods for test assertions."""
    for name, value in vars(component).items():
        if callable(value):
            setattr(component, name, MagicMock(wraps=value))
    return component


class WaveKitDriver(SimulatedWaveKitDriver):
    """Trace the shared simulated mirror SDK and allow device fault injection."""

    def __init__(self, system_flat=0.1, factory_flat=0.2, *, actuator_count=52):
        super().__init__(system_flat, factory_flat, actuator_count=actuator_count)
        for name in (
            "WavefrontCorrector",
            "CorrDataManager",
            "ModalCoef",
            "WavefrontCorrectorSet",
        ):
            setattr(
                self,
                name,
                MagicMock(return_value=_spy_component(getattr(self, name)())),
            )
        self.HasoSlopes = MagicMock(wraps=self.slopes)
