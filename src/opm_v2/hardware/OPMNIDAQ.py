#!/usr/bin/python
"""
qi2lab-OPM interface class to run NIDAQ with camera as master using PyDAQMx.

Authors:
Peter Brown
Franky Djutanta
Steven Sheppard
Douglas Shepherd

contact: douglas.shepherd@asu.edu

Change Log:
2025/02: Refactor
2025/02: Projection mode
2021/12: Initial version

"""

from __future__ import annotations

import ctypes as ct
import warnings
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

daqmx = None
_instance_daq = None
DAQ_SAMPLE_RATE_HZ = 10_000


def _load_daqmx() -> None:
    """Load the NI runtime only when constructing a physical controller.

    Raises
    ------
    RuntimeError
        If PyDAQmx or the NI runtime cannot be loaded.
    """
    global daqmx
    if daqmx is None:
        try:
            import PyDAQmx as daqmx
        except (ImportError, NotImplementedError) as exc:
            raise RuntimeError(
                "PyDAQmx could not load the NI-DAQmx runtime. Install NI-DAQmx or "
                "construct OPMNIDAQ with simulate=True."
            ) from exc
        warnings.filterwarnings(
            "ignore", category=daqmx.DAQmxFunctions.StoppedBeforeDoneWarning
        )


class OPMNIDAQ:
    """Control the OPM laser and galvo waveforms through NI-DAQmx.

    * ``2d`` holds both galvos at neutral while the camera clocks illumination.
    * ``mirror`` advances the image galvo after each complete camera channel cycle.
    * ``stage`` holds the galvos stationary; ASI supplies the camera start pulse.
    * ``projection`` sweeps both galvos during each camera exposure.

    The simulator retains waveform parameters and task lifecycle state without
    connecting to the NI runtime.
    """

    @classmethod
    def instance(cls) -> OPMNIDAQ:
        """Return the process-wide DAQ instance.

        Returns
        -------
        OPMNIDAQ
            Existing initialized instance.

        Raises
        ------
        RuntimeError
            If no DAQ has been initialized by the application.
        """
        global _instance_daq
        if _instance_daq is None:
            raise RuntimeError("OPMNIDAQ must be initialized before instance()")
        return _instance_daq

    @classmethod
    def reset_instance(cls) -> None:
        """Release the process singleton reference for controlled teardown."""
        global _instance_daq
        _instance_daq = None

    def __init__(
        self,
        name: str = "Dev1",
        scan_type: str = "2d",
        exposure_ms: float = 50.0,
        laser_blanking: bool = True,
        image_mirror_calibration: float = 0.0433,
        projection_mirror_calibration: float = 0.0052,
        image_mirror_neutral_v: float = 0.0,
        projection_mirror_neutral_v: float = 0.0,
        image_mirror_step_um: float = 0.4,
        verbose: bool = False,
        simulate: bool = False,
    ) -> None:
        """Initialize the OPM waveform controller.

        Parameters
        ----------
        name : str
            NI-DAQmx device name.
        scan_type : str
            One of "2d", "mirror", "projection", or "stage".
        exposure_ms : float
            Camera exposure in milliseconds.
        laser_blanking : bool
            Whether laser output follows the rolling-shutter open interval.
        image_mirror_calibration : float
            Image-mirror calibration in volts per micrometer.
        projection_mirror_calibration : float
            Projection-mirror calibration in volts per micrometer.
        image_mirror_neutral_v : float
            Image-mirror neutral voltage.
        projection_mirror_neutral_v : float
            Projection-mirror neutral voltage.
        image_mirror_step_um : float
            Image-mirror scan step in micrometers.
        verbose : bool
            Whether to print DAQ status messages.
        simulate : bool
            Whether to use the in-memory DAQ backend.

        Raises
        ------
        RuntimeError
            If NI-DAQmx is unavailable for a physical controller.
        """
        # Set the first instance of this class as the global singleton
        global _instance_daq
        if _instance_daq is not None:
            raise RuntimeError("OPMNIDAQ is already initialized; use instance()")
        if simulate:
            from opm_v2.simulation.daq import DAQDriver

            self._driver = DAQDriver(name)
        else:
            _load_daqmx()
            self._driver = daqmx
        _instance_daq = self

        self.scan_type = scan_type
        self.exposure_ms = exposure_ms
        self.laser_blanking = laser_blanking
        self.image_mirror_calibration = image_mirror_calibration
        self.projection_mirror_calibration = projection_mirror_calibration
        self.image_mirror_step_um = image_mirror_step_um
        self._image_mirror_range_um: float | None = None
        self.verbose = verbose

        # Define waveform generation parameters
        self._daq_sample_rate_hz = DAQ_SAMPLE_RATE_HZ
        self._do_ind = [0, 1, 2, 3, 4]
        self._channel_states = [False, False, False, False, False]
        self._active_channels_indices = None
        self.simultaneous = False
        self._num_do_channels = 8
        self._do_waveform = np.zeros((self._num_do_channels), dtype=np.uint8)
        self._ao_waveform = [np.zeros(1), np.zeros(1)]
        self._ao_neutral_positions = [
            image_mirror_neutral_v,
            projection_mirror_neutral_v,
        ]

        # Configure hardware pin addresses.
        self._dev_name = name
        device_prefix = f"/{self._dev_name}"
        # Program DO port0 using 8-bit waveforms
        self._address_channel_do = f"{device_prefix}/port0/line0:7"  # laser lines 0:4
        self._address_ao_mirrors = [
            f"{device_prefix}/ao0",  # image scanning galvo
            f"{device_prefix}/ao1",  # projection scanning galvo
        ]
        self._channel_di_trigger_from_camera = (
            f"{device_prefix}/PFI0"  # camera trig port 0
        )
        self._channel_di_start_trigger = f"{device_prefix}/PFI1"  # Empty PFI pin
        self._channel_di_change_trigger = f"{device_prefix}/PFI2"  # Empty PFI pin

        # task handles
        self._task_do = None
        self._task_ao = None
        self._task_di = None

        # daq running
        self._running = False
        self._programmed = False
        self._programmed_signature = None

    def set_mirror_neutral_position(
        self,
        *,
        image_mirror_v: float | None = None,
        projection_mirror_v: float | None = None,
    ) -> None:
        """Update one or both galvo neutral voltages.

        Parameters
        ----------
        image_mirror_v : float or None
            New image-mirror neutral voltage, or ``None`` to leave it unchanged.
        projection_mirror_v : float or None
            New projection-mirror neutral voltage, or ``None`` to leave it unchanged.
        """
        if image_mirror_v is not None:
            self._ao_neutral_positions[0] = float(image_mirror_v)
        if projection_mirror_v is not None:
            self._ao_neutral_positions[1] = float(projection_mirror_v)

    @property
    def analog_waveform(self) -> np.ndarray:
        """Copy of the analog samples, with image and projection galvo columns."""
        return np.asarray(self._ao_waveform).copy()

    @property
    def digital_waveform(self) -> np.ndarray:
        """Copy of the digital samples, with one column per output line."""
        return np.asarray(self._do_waveform).copy()

    @property
    def mirror_neutral_positions(self) -> tuple[float, float]:
        """Image and projection galvo neutral voltages, in that order."""
        return tuple(float(value) for value in self._ao_neutral_positions)

    @property
    def exposure_ms(self) -> float:
        """Camera exposure in milliseconds, stored internally in seconds."""
        return self._exposure_s * 1000.0

    @exposure_ms.setter
    def exposure_ms(self, value: float) -> None:
        """Set the camera exposure in milliseconds."""
        self._exposure_s = value / 1000.0

    @property
    def image_mirror_range_um(self) -> float | None:
        """Sweep length in micrometers, centered on neutral, or None if unset."""
        return self._image_mirror_range_um

    @image_mirror_range_um.setter
    def image_mirror_range_um(self, value: float) -> None:
        """Set the sweep length in micrometers and update both galvo ranges."""
        self._image_mirror_range_um = value
        self._image_axis_range_volts = value * self.image_mirror_calibration
        self._image_mirror_min_volt = (
            -self._image_axis_range_volts / 2.0 + self._ao_neutral_positions[0]
        )
        self._projection_scan_range_volts = value * self.projection_mirror_calibration

    @property
    def n_scan_steps(self) -> int:
        """Number of planes in the configured image-mirror sweep."""
        return self.mirror_scan_plane_count(
            self.image_mirror_range_um, self.image_mirror_step_um
        )

    def mirror_scan_plane_count(self, range_um: float, step_um: float) -> int:
        """Calculate the calibrated number of planes without configuring the DAQ.

        Parameters
        ----------
        range_um, step_um : float
            Mirror sweep and plane spacing in micrometers.

        Returns
        -------
        int
            Number of planes, rounded in calibrated voltage units.
        """
        calibration = self.image_mirror_calibration
        return max(1, int(np.rint(range_um * calibration / (step_um * calibration))))

    def mirror_scan_voltages(self, range_um: float, step_um: float) -> np.ndarray:
        """Calculate stationary galvo voltages without changing playback state.

        Parameters
        ----------
        range_um, step_um : float
            Mirror sweep and plane spacing in micrometers.

        Returns
        -------
        numpy.ndarray
            Plane voltages centered on the calibrated neutral position.
        """
        count = self.mirror_scan_plane_count(range_um, step_um)
        indices = np.arange(count, dtype=float) - (count - 1) / 2
        return self._ao_neutral_positions[0] + indices * (
            step_um * self.image_mirror_calibration
        )

    @property
    def channel_states(self) -> Sequence[bool]:
        """Enabled laser lines in physical DAQ channel order."""
        return self._channel_states

    @channel_states.setter
    def channel_states(self, value: Sequence[bool]) -> None:
        """Set enabled lines and resolve their physical output indices."""
        self._channel_states = value

        self._active_channels_indices = [
            ind
            for ind, st in zip(self._do_ind, self._channel_states, strict=False)
            if st
        ]

    def running(self) -> bool:
        """Whether waveform playback is active."""
        return self._running

    def programmed(self) -> bool:
        """Whether prepared tasks match the current waveform parameters."""
        return bool(
            self._programmed
            and self._programmed_signature == self._acquisition_signature()
        )

    def _acquisition_signature(self) -> tuple:
        """Return the waveform-affecting state used to validate prepared tasks.

        Returns
        -------
        tuple
            Immutable snapshot of all parameters that affect generated tasks.
        """
        image_mirror_range_um = self.image_mirror_range_um
        return (
            self.scan_type,
            tuple(bool(state) for state in self.channel_states),
            bool(self.simultaneous),
            float(self.exposure_ms),
            bool(self.laser_blanking),
            float(self.image_mirror_step_um),
            (None if image_mirror_range_um is None else float(image_mirror_range_um)),
            float(self.image_mirror_calibration),
            float(self.projection_mirror_calibration),
            self.mirror_neutral_positions,
        )

    # -----------------------------------------------------#
    # Helper function for setting daq values
    # -----------------------------------------------------#

    def set_acquisition_params(
        self,
        scan_type: str | None = None,
        channel_states: Sequence[bool] | None = None,
        image_mirror_step_um: float | None = None,
        image_mirror_range_um: float | None = None,
        laser_blanking: bool | None = None,
        exposure_ms: float | None = None,
        simultaneous: bool = False,
    ) -> None:
        """Update waveform settings, leaving omitted values unchanged.

        Parameters
        ----------
        scan_type : str or None
            One of "2d", "mirror", "projection", or "stage".
        channel_states : sequence of bool or None
            Enabled lines in 405/488/561/637/730 nm order.
        image_mirror_step_um : float or None
            Plane spacing along the coverslip in micrometers.
        image_mirror_range_um : float or None
            Sweep length in micrometers.
        laser_blanking : bool or None
            Gate laser outputs by the camera exposure signal when True.
        exposure_ms : float or None
            Camera exposure in milliseconds.
        simultaneous : bool
            Gate all enabled lasers together for one camera channel. Defaults to
            False so subsequent single-laser AO runs restore normal timing.
        """
        self.simultaneous = bool(simultaneous)
        if scan_type:
            self.scan_type = scan_type
        if channel_states:
            self.channel_states = channel_states
        if laser_blanking is not None:
            self.laser_blanking = laser_blanking
        if exposure_ms:
            self.exposure_ms = exposure_ms
        if image_mirror_step_um:
            self.image_mirror_step_um = image_mirror_step_um
        if image_mirror_range_um:
            self.image_mirror_range_um = image_mirror_range_um

    # -----------------------------------------------------#
    # Reset device methods
    # -----------------------------------------------------#

    def reset(self) -> None:
        """Reset the device."""
        self._driver.DAQmxResetDevice(self._dev_name)
        self.reset_ao_channels()
        self.reset_do_channels()

    def reset_outputs(self) -> None:
        """Turn off illumination before returning galvos to neutral positions."""
        try:
            self.reset_do_channels()
        finally:
            self.reset_ao_channels()

    def _create_ao_channels(self, task: Any, names: tuple[str, str]) -> None:
        """Create the named galvo channels on task in image/projection order."""
        for address, name, limit in zip(
            self._address_ao_mirrors, names, (6.0, 1.0), strict=True
        ):
            task.CreateAOVoltageChan(
                address, name, -limit, limit, self._driver.DAQmx_Val_Volts, None
            )

    def _write_static_galvos(
        self, task: Any, position: Sequence[float], names: tuple[str, str]
    ) -> None:
        """Write position (image, projection volts) to the task's named channels."""
        self._create_ao_channels(task, names)
        task.WriteAnalogF64(
            1,
            True,
            1,
            self._driver.DAQmx_Val_GroupByScanNumber,
            np.tile(np.asarray(position, dtype=float), (2, 1)),
            ct.byref(ct.c_int32()),
            None,
        )

    def reset_ao_channels(self) -> None:
        """Stop tasks and reset analog outputs to neutral mirror positions."""
        self.clear_tasks()

        try:
            with self._driver.Task("ResetAO") as _task:
                self._write_static_galvos(
                    _task, self._ao_neutral_positions, ("reset_ao0", "reset_ao1")
                )
                _task.StopTask()
                _task.ClearTask()
        except (self._driver.DAQmxFunctions.InvalidTaskError, AttributeError):
            pass

    def reset_do_channels(self) -> None:
        """Stop tasks, remove handlers, and reset digital outputs to zero."""
        self.clear_tasks()

        try:
            with self._driver.Task("ResetDO") as _task:
                _task.CreateDOChan(
                    self._address_channel_do,
                    "reset_do",
                    self._driver.DAQmx_Val_ChanForAllLines,
                )
                _task.WriteDigitalLines(
                    1,
                    True,
                    1.0,
                    self._driver.DAQmx_Val_GroupByChannel,
                    np.zeros((1, self._num_do_channels), dtype=np.uint8),
                    None,
                    None,
                )
                _task.StopTask()
                _task.ClearTask()
        except (self._driver.DAQmxFunctions.InvalidTaskError, AttributeError):
            pass

    # -----------------------------------------------------#
    # Methods for generating / starting / stopping waveform playback
    # -----------------------------------------------------#

    def generate_waveforms(self) -> None:
        """Generate camera-clocked laser signals and galvo voltages."""
        groups = (
            [self._active_channels_indices]
            if self.simultaneous
            else [[index] for index in self._active_channels_indices]
        )
        if not groups and self.scan_type == "2d":
            # External alignment illumination: one camera cycle with no imaging laser.
            groups = [[]]
        samples_per_plane = 2 * len(groups)
        n_planes = self.n_scan_steps if self.scan_type == "mirror" else 1
        self.samples_per_do_ch = samples_per_plane * n_planes
        digital = np.zeros(
            (self.samples_per_do_ch, self._num_do_channels), dtype=np.uint8
        )
        for index, lines in enumerate(groups):
            if self.laser_blanking:
                digital[2 * index :: samples_per_plane, lines] = 1
            else:
                digital[:, lines] = 1
        if self.laser_blanking:
            digital[-1] = 0

        if self.scan_type == "projection":
            # Sweep both galvos during each exposure, then return to the start.
            # Truncation can end a whole-sample ramp one tick before the gate falls.
            ramp_samples = round(self._exposure_s * self._daq_sample_rate_hz)
            self.proj_mirror_min_volt = self._projection_scan_range_volts / 2
            self.proj_mirror_max_volt = -self.proj_mirror_min_volt
            if self.verbose:
                print(self.proj_mirror_min_volt)
                print(self.proj_mirror_max_volt)
            sweep = np.column_stack(
                (
                    np.linspace(
                        self._image_mirror_min_volt,
                        self._image_mirror_min_volt + self._image_axis_range_volts,
                        ramp_samples,
                    ),
                    np.linspace(
                        self.proj_mirror_min_volt,
                        self.proj_mirror_max_volt,
                        ramp_samples,
                    ),
                )
            )
            analog = np.vstack((sweep, sweep[0]))
        elif self.scan_type == "mirror":
            # Each plane occupies one complete channel cycle. Advance on its
            # final falling edge and return to the first plane after the last.
            voltages = self.mirror_scan_voltages(
                self.image_mirror_range_um, self.image_mirror_step_um
            )
            analog = np.column_stack(
                (
                    np.roll(np.repeat(voltages, samples_per_plane), -1),
                    np.full(self.samples_per_do_ch, self._ao_neutral_positions[1]),
                )
            )
        elif self.scan_type in ("2d", "stage"):
            analog = np.asarray([self._ao_neutral_positions], dtype=float)
        else:
            raise ValueError(f"Unknown DAQ scan type: {self.scan_type}")

        self._do_waveform = digital
        self._ao_waveform = analog

    def program_daq_waveforms(self) -> None:
        """Program the camera-clocked waveforms or raise if task creation fails."""
        if any(
            np.asarray(waveform).ndim != 2
            for waveform in (self._do_waveform, self._ao_waveform)
        ):
            raise RuntimeError("Generate waveforms before programming the DAQ")
        try:
            # -------------------------------------------------#
            # Create DI trigger from camera task
            # This should only be done at startup or after a reset occurs
            if self._task_di is None:
                self._task_di = self._driver.Task("TaskDI")
                self._task_di.CreateDIChan(
                    self._channel_di_trigger_from_camera,
                    "DI_CameraTrigger",
                    self._driver.DAQmx_Val_ChanForAllLines,
                )

                # Configure change detection timing (from wave generator)
                self._task_di.CfgInputBuffer(
                    0
                )  # must be enforced for change-detection timing, i.e no buffer
                self._task_di.CfgChangeDetectionTiming(
                    self._channel_di_trigger_from_camera,
                    self._channel_di_trigger_from_camera,
                    self._driver.DAQmx_Val_ContSamps,
                    0,
                )

                # Set where the starting trigger
                self._task_di.CfgDigEdgeStartTrig(
                    self._channel_di_trigger_from_camera, self._driver.DAQmx_Val_Rising
                )

                # Export DI signal to unused PFI pins, for clock and start
                self._task_di.ExportSignal(
                    self._driver.DAQmx_Val_ChangeDetectionEvent,
                    self._channel_di_change_trigger,
                )
                self._task_di.ExportSignal(
                    self._driver.DAQmx_Val_StartTrigger, self._channel_di_start_trigger
                )

            # -------------------------------------------------#
            # Create DO laser control tasks
            if self._task_do is None:
                self._task_do = self._driver.Task("TaskDO")
                self._task_do.CreateDOChan(
                    self._address_channel_do,
                    "DO_LaserControl",
                    self._driver.DAQmx_Val_ChanForAllLines,
                )

                # Configure change timing from camera trigger task
                self._task_do.CfgSampClkTiming(
                    self._channel_di_change_trigger,
                    self._daq_sample_rate_hz,
                    self._driver.DAQmx_Val_Rising,
                    self._driver.DAQmx_Val_ContSamps,
                    self.samples_per_do_ch,
                )

            # Write the output waveform
            samples_per_ch_ct_digital = ct.c_int32()
            self._task_do.WriteDigitalLines(
                self.samples_per_do_ch,
                False,
                10.0,
                self._driver.DAQmx_Val_GroupByChannel,
                self._do_waveform.astype(np.uint8),
                ct.byref(samples_per_ch_ct_digital),
                None,
            )

            # -------------------------------------------------#
            # Create AO tasks, dependent on acquisition scan mode
            # first, set the scan and projection galvo to the initial point if it is not already
            with self._driver.Task("TaskInitAO") as _task:
                self._write_static_galvos(
                    _task, self._ao_waveform[0], ("initialize_ao0", "initialize_ao1")
                )
                _task.StartTask()
                _task.StopTask()
                _task.ClearTask()

            # Create and configure timing for AO tasks
            if self._task_ao is None:
                self._task_ao = self._driver.Task("TaskAO")
                self._create_ao_channels(
                    self._task_ao, ("AO_ImageScanning", "AO_ProjectionScanning")
                )

                if self.scan_type == "mirror":
                    # Configure timing to change on di change trigger, matches _do_waveform shape
                    self._task_ao.CfgSampClkTiming(
                        self._channel_di_change_trigger,
                        self._daq_sample_rate_hz,
                        self._driver.DAQmx_Val_Rising,
                        self._driver.DAQmx_Val_ContSamps,
                        self.samples_per_do_ch,
                    )
                elif self.scan_type == "projection":
                    # NOTE: 'projection' mode can be interweaved as the AO channels are
                    #       triggered by the change in DO lines!
                    # Configure to run on internal clock, ao_waveform has shape dictated
                    # by camera exposure
                    self._task_ao.CfgSampClkTiming(
                        "",
                        self._daq_sample_rate_hz,  # Define how fast the samples are output
                        self._driver.DAQmx_Val_Rising,
                        self._driver.DAQmx_Val_FiniteSamps,  # Output finite number of samples
                        self._ao_waveform.shape[0],  # Total samples
                    )

                    # Configure AO to start on the rising edge of DI signal
                    self._task_ao.CfgDigEdgeStartTrig(
                        self._channel_di_trigger_from_camera,
                        self._driver.DAQmx_Val_Rising,
                    )

                    # Make the task retriggerable, for every exposure
                    self._task_ao.SetStartTrigRetriggerable(True)

            if self.scan_type in ("mirror", "projection"):
                self._task_ao.WriteAnalogF64(
                    self._ao_waveform.shape[0],
                    False,
                    10.0,
                    self._driver.DAQmx_Val_GroupByScanNumber,
                    self._ao_waveform,
                    ct.byref(ct.c_int32()),
                    None,
                )
        except (self._driver.DAQmxFunctions.InvalidTaskError, AttributeError) as exc:
            self.clear_tasks()
            raise RuntimeError("Could not program DAQ waveforms") from exc
        else:
            self._programmed = True
            self._programmed_signature = self._acquisition_signature()

    def prepare_waveforms(self) -> None:
        """Replace existing tasks with waveforms for the current settings."""
        self.clear_tasks()
        self.generate_waveforms()
        self.program_daq_waveforms()

    def start_waveform_playback(self) -> None:
        """Start each configured DAQ task."""
        # if already running, stop playback
        if self._running:
            self.stop_waveform_playback()
        if not self.programmed():
            raise RuntimeError("DAQ waveforms must be programmed before start")
        try:
            for _task in (self._task_di, self._task_do, self._task_ao):
                _task.StartTask()
            # set running flag
            self._running = True
        except (self._driver.DAQmxFunctions.InvalidTaskError, AttributeError) as exc:
            self.clear_tasks()
            raise RuntimeError("Could not start DAQ waveform playback") from exc

    def stop_waveform_playback(self) -> None:
        """Stop any tasks that exist."""
        if self._running:
            for _task in [self._task_di, self._task_do, self._task_ao]:
                if _task:
                    try:
                        _task.StopTask()
                    except (
                        self._driver.DAQmxFunctions.InvalidTaskError,
                        AttributeError,
                    ):
                        self._programmed = False
                        self._programmed_signature = None
            self._running = False

    def clear_tasks(self) -> None:
        """Stop, Clear and remove task handlers."""
        # if already running, stop playback
        if self._running:
            self.stop_waveform_playback()
        for task_name in ("_task_di", "_task_do", "_task_ao"):
            task = getattr(self, task_name, None)
            if task is not None:
                with suppress(
                    self._driver.DAQmxFunctions.InvalidTaskError, AttributeError
                ):
                    task.ClearTask()
            setattr(self, task_name, None)
        self._running = False
        self._programmed = False
        self._programmed_signature = None

    def __del__(self) -> None:
        """Set DO to 0s, AO to neutral positions, clear tasks."""
        if hasattr(self, "_running"):
            self.reset()
