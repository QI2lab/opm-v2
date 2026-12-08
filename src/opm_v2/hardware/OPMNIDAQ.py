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
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

daqmx = None
_instance_daq = None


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
    """Class to control NIDAQ for the qi2lab-OPM.

    This class is specialized to run an OPM where the camera provides the external timing. The current config expects there to be
    an analog output for a image scanning galvo mirror, an analog output for a projection galvo mirror, multiple digital output to laser control,
    and appropriate wiring for TTL triggering from the camera into a digital input.

    There are multiple modes possible.

    The first three modes use the camera for all timing:

    scan_type = "2d"
        This mode snaps an image for each of the requested laser in sequential order, with both mirrors at the neutral position.
        The images are a single oblique plane each. The "EXPOSURE OUT" timing of the camera controls when the lasers are active, if laser blanking
        is "True".
    scan_type = "mirror"
        This mode snaps image for each of the requested lasers in sequential order at "N" image galvo mirror positions to form an oblique volume.
        The "EXPOSURE TIMING" of the camera controls when the lasers are active, if laser blanking is "True". The changing edge of the "EXPOSURE OUT"
        timing of the camera controls when the image galvo mirror advances to the next discrete position.
    scan_type = "stage"
        This mode is similar to "2d". The camera hardware captures and delivers
        the frames after receiving the configured stage-sync pulse. ASI controls
        only the stage/PLC hardware that produces that pulse.

    The last mode uses the camera "EXPOSURE OUT" to initiate waveform playback at a set speed.

    scan_type = "projection"
        This mode snaps an image where both the image and projection galvo mirrors sweep through a set of voltages during a SINGLE camera exposure.
        When the timing is correct for this mode, the resulting image is a Z sum projection of the swept volume, with a 1/cos(30 degrees) shrink factor
        applied.

    Parameters
    ----------
    scan_type: str, default = "2d"
        scan type
    exposure_ms: float, default = 50.0
        exposure time in milliseconds
    laser_blanking: bool, default = True
        synchronize laser output to the camera rolling shutter being fully open. For fast imaging, this likely needs to be `False`
    image_mirror_calibration: float, default = .043
        image mirror calibration in V/um
    projection_mirror_calibration: float, default = .0052
        projection mirror calibration in V/um
    image_mirror_step_um: float, default = 0.4
        image mirror step size in um. default value is Nyquist sampled for our OPM.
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
            Acquisition waveform mode.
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
        if not simulate:
            _load_daqmx()
        self.simulate = simulate
        _instance_daq = self

        self.scan_type = scan_type
        self.exposure_ms = exposure_ms
        self.laser_blanking = laser_blanking
        self.image_mirror_calibration = image_mirror_calibration
        self.projection_mirror_calibration = projection_mirror_calibration
        self.image_mirror_step_um = image_mirror_step_um
        self.verbose = verbose

        # Define waveform generation parameters
        self._daq_sample_rate_hz = 10000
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

    @property
    def scan_type(self) -> str:
        """Scan type.

        Returns
        -------
        scan_type : str
            scan type. One of "2d", "mirror", "projection", or "stage"
        """
        return getattr(self, "_scan_type", None)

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
        """Copy of the generated analog-output waveform.

        Returns
        -------
        numpy.ndarray
            Analog samples with image and projection mirror columns.
        """
        return np.asarray(self._ao_waveform).copy()

    @property
    def digital_waveform(self) -> np.ndarray:
        """Copy of the generated digital-output waveform.

        Returns
        -------
        numpy.ndarray
            Digital samples with one column per configured output line.
        """
        return np.asarray(self._do_waveform).copy()

    @property
    def mirror_neutral_positions(self) -> tuple[float, float]:
        """Image and projection galvo neutral voltages.

        Returns
        -------
        tuple[float, float]
            Image-mirror and projection-mirror neutral voltages.
        """
        return tuple(float(value) for value in self._ao_neutral_positions)

    @scan_type.setter
    def scan_type(self, value: str) -> None:
        """Set the scan type.

        Parameters
        ----------
        value : str
            scan type. One of "2d", "mirror", "projection", or "stage
        """
        self._scan_type = value

    @property
    def exposure_ms(self) -> float:
        """Exposure time in milliseconds.

        Returns
        -------
        exposure_ms: float
            exposure time in units of milliseconds.
        """
        return getattr(self, "_exposure_s", None) * 1000.0

    @exposure_ms.setter
    def exposure_ms(self, value: float) -> None:
        """Set the exposure time in milliseconds.

        Parameters
        ----------
        value : float
            exposure time in units of milliseconds.
        """
        self._exposure_s = value / 1000.0

    @property
    def laser_blanking(self) -> bool:
        """Laser blanking state.

        Returns
        -------
        laser_blanking: bool
            Laser blanking state: Active (True) or Inactive (False)
        """
        return getattr(self, "_laser_blanking", None)

    @laser_blanking.setter
    def laser_blanking(self, value: bool) -> None:
        """Set the exposure time in milliseconds.

        Parameters
        ----------
        value : bool
            Laser blanking state: Active (True) or Inactive (False)
        """
        self._laser_blanking = value

    @property
    def image_mirror_calibration(self) -> float:
        """Image mirror calibration (V/um).

        Returns
        -------
        image_mirror_calibration: float
            Image mirror calibration in V/um
        """
        return getattr(self, "_image_mirror_calibration", None)

    @image_mirror_calibration.setter
    def image_mirror_calibration(self, value: float) -> None:
        """Set the image mirror calibration (V/um).

        Parameters
        ----------
        value : float
            Image mirror calibration in V/um
        """
        self._image_mirror_calibration = value

    @property
    def projection_mirror_calibration(self) -> float:
        """Projection mirror calibration (V/um).

        Returns
        -------
        projection_mirror_calibration: float
            Projection mirror calibration in V/um
        """
        return getattr(self, "_projection_mirror_calibration", None)

    @projection_mirror_calibration.setter
    def projection_mirror_calibration(self, value: float) -> None:
        """Set the projection mirror calibration (V/um).

        Parameters
        ----------
        value : float
            Projection mirror calibration in V/um
        """
        self._projection_mirror_calibration = value

    @property
    def image_mirror_step_um(self) -> float:
        """Image mirror step size in microns.

        This is the lateral footprint along the coverslip.

        Returns
        -------
        image_mirror_step_um: float
            Image mirror step size in microns.
        """
        return getattr(self, "_image_mirror_step_um", None)

    @image_mirror_step_um.setter
    def image_mirror_step_um(self, value: float) -> None:
        """Set the image mirror step size in microns.

        Parameters
        ----------
        value : float
            Image mirror step size in microns.
        """
        self._image_mirror_step_um = value

        self._image_axis_step_volts = (
            self._image_mirror_step_um * self._image_mirror_calibration
        )

    @property
    def image_mirror_range_um(self) -> float:
        """Image mirror sweep in microns.

        This is the lateral footprint of sweep, symmetric around the zero point, along the coverslip.

        Returns
        -------
        image_mirror_range_um: float
            Image mirror sweep in microns.
        """
        return getattr(self, "_image_mirror_range_um", None)

    @image_mirror_range_um.setter
    def image_mirror_range_um(self, value: float) -> None:
        """Set the image mirror sweep in microns.

        Parameters
        ----------
        value : float
            Image mirror sweep in microns.
        """
        self._image_mirror_range_um = value

        # setup image galvo mirror
        self._image_mirror_min_volt = (
            -(self._image_mirror_range_um * self._image_mirror_calibration) / 2.0
            + self._ao_neutral_positions[0]
        )  # unit: volts
        self._image_axis_range_volts = (
            self._image_mirror_range_um * self._image_mirror_calibration
        )
        self._image_scan_steps = max(
            1,
            int(np.rint(self._image_axis_range_volts / self._image_axis_step_volts)),
        )  # galvo planes

        # setup projection galvo mirror
        self._projection_scan_range_volts = (
            self._image_mirror_range_um * self._projection_mirror_calibration
        )

    @property
    def n_scan_steps(self) -> int:
        """Image mirror scan steps.

        Returns
        -------
        n_scan_steps: int
            Number of scan steps for a mirror sweep.

        """
        return int(getattr(self, "_image_scan_steps", None))

    @property
    def channel_states(self) -> Sequence:
        """Active channel states.

        Returns
        -------
        channel_states: Sequence
            Boolean array of active laser lines
        """
        return getattr(self, "_channel_states", None)

    @channel_states.setter
    def channel_states(self, value: Sequence) -> None:
        """Set the active channel states.

        Parameters
        ----------
        value : Sequence
            Boolean array of active laser lines.
        """
        self._channel_states = value

        self._active_channels_indices = [
            ind
            for ind, st in zip(self._do_ind, self._channel_states, strict=False)
            if st
        ]

    def running(self) -> bool:
        """Report whether waveform playback is active.

        Returns
        -------
        bool
            ``True`` while waveform playback is active.
        """
        return self._running

    def programmed(self) -> bool:
        """Report whether the current acquisition parameters have DAQ tasks ready.

        Returns
        -------
        bool
            Whether stopped or running tasks match the current DAQ parameters.
        """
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
        """Configure the DAQ for an acquisition.

        Parameters
        ----------
        scan_type : str
            scan type. One of "2d", "mirror", "projection", or "stage"
        channel_states : Sequence[bool]
            channel states, in order of [405nm, 488nm, 561nm, 637nm, 730nm].
        image_mirror_step_um : float
            Image mirror step size in microns. This is the lateral footprint along the coverslip.
        image_mirror_range_um : float
            Image mirror sweep in microns.
        laser_blanking : bool
            Laser blanking state: Active (True) or Inactive (False)
        exposure_ms : float
            camera exposure time in milliseconds.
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
        if self.simulate:
            self.clear_tasks()
            self.reset_ao_channels()
            self.reset_do_channels()
            return

        daqmx.DAQmxResetDevice(self._dev_name)
        self.reset_ao_channels()
        self.reset_do_channels()

    def _create_ao_channels(self, task: daqmx.Task, names: tuple[str, str]) -> None:
        """Configure the image and projection galvo outputs in hardware order."""
        for address, name, limit in zip(
            self._address_ao_mirrors, names, (6.0, 1.0), strict=True
        ):
            task.CreateAOVoltageChan(
                address, name, -limit, limit, daqmx.DAQmx_Val_Volts, None
            )

    def reset_ao_channels(self) -> None:
        """Stop tasks and reset analog outputs to neutral mirror positions."""
        self.clear_tasks()

        if self.simulate:
            self._ao_waveform = np.asarray([self._ao_neutral_positions], dtype=float)
            return

        _ao_waveform = np.column_stack(
            (
                np.full(2, self._ao_neutral_positions[0]),
                np.full(2, self._ao_neutral_positions[1]),
            )
        )

        samples_per_ch_ct = ct.c_int32()
        try:
            with daqmx.Task("ResetAO") as _task:
                self._create_ao_channels(_task, ("reset_ao0", "reset_ao1"))
                _task.WriteAnalogF64(
                    1,
                    True,
                    1,
                    daqmx.DAQmx_Val_GroupByScanNumber,
                    _ao_waveform,
                    ct.byref(samples_per_ch_ct),
                    None,
                )
                _task.StopTask()
                _task.ClearTask()
        except (daqmx.DAQmxFunctions.InvalidTaskError, AttributeError):
            pass

    def reset_do_channels(self) -> None:
        """Stop tasks, remove handlers, and reset digital outputs to zero."""
        self.clear_tasks()

        if self.simulate:
            self._do_waveform = np.zeros((1, self._num_do_channels), dtype=np.uint8)
            return

        try:
            with daqmx.Task("ResetDO") as _task:
                _task.CreateDOChan(
                    self._address_channel_do,
                    "reset_do",
                    daqmx.DAQmx_Val_ChanForAllLines,
                )
                _task.WriteDigitalLines(
                    1,
                    True,
                    1.0,
                    daqmx.DAQmx_Val_GroupByChannel,
                    np.zeros((1, self._num_do_channels), dtype=np.uint8),
                    None,
                    None,
                )
                _task.StopTask()
                _task.ClearTask()
        except (daqmx.DAQmxFunctions.InvalidTaskError, AttributeError):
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
            if self._laser_blanking:
                digital[2 * index :: samples_per_plane, lines] = 1
            else:
                digital[:, lines] = 1
        if self._laser_blanking:
            digital[-1] = 0

        if self.scan_type == "projection":
            # Sweep both galvos during each exposure, then return to the start.
            ramp_samples = int(self._exposure_s * self._daq_sample_rate_hz)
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
            self.samples_per_ao_ch = len(analog)
        elif self.scan_type == "mirror":
            # Each plane occupies one complete channel cycle. Advance on its
            # final falling edge and return to the first plane after the last.
            plane_indices = np.arange(n_planes, dtype=float) - (n_planes - 1) / 2
            voltages = (
                self._ao_neutral_positions[0]
                + plane_indices * self._image_axis_step_volts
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
        """Create DAQ tasks for synchronizing camera output triggers to lasers and galvo mirrors."""
        if self.simulate:
            if any(
                np.asarray(waveform).ndim != 2
                for waveform in (self._do_waveform, self._ao_waveform)
            ):
                raise RuntimeError("Generate waveforms before programming the DAQ")
            self.clear_tasks()
            self._programmed = True
            self._programmed_signature = self._acquisition_signature()
            return

        try:
            # -------------------------------------------------#
            # Create DI trigger from camera task
            # This should only be done at startup or after a reset occurs
            if self._task_di is None:
                self._task_di = daqmx.Task("TaskDI")
                self._task_di.CreateDIChan(
                    self._channel_di_trigger_from_camera,
                    "DI_CameraTrigger",
                    daqmx.DAQmx_Val_ChanForAllLines,
                )

                # Configure change detection timing (from wave generator)
                self._task_di.CfgInputBuffer(
                    0
                )  # must be enforced for change-detection timing, i.e no buffer
                self._task_di.CfgChangeDetectionTiming(
                    self._channel_di_trigger_from_camera,
                    self._channel_di_trigger_from_camera,
                    daqmx.DAQmx_Val_ContSamps,
                    0,
                )

                # Set where the starting trigger
                self._task_di.CfgDigEdgeStartTrig(
                    self._channel_di_trigger_from_camera, daqmx.DAQmx_Val_Rising
                )

                # Export DI signal to unused PFI pins, for clock and start
                self._task_di.ExportSignal(
                    daqmx.DAQmx_Val_ChangeDetectionEvent,
                    self._channel_di_change_trigger,
                )
                self._task_di.ExportSignal(
                    daqmx.DAQmx_Val_StartTrigger, self._channel_di_start_trigger
                )

            # -------------------------------------------------#
            # Create DO laser control tasks
            if self._task_do is None:
                self._task_do = daqmx.Task("TaskDO")
                self._task_do.CreateDOChan(
                    self._address_channel_do,
                    "DO_LaserControl",
                    daqmx.DAQmx_Val_ChanForAllLines,
                )

                # Configure change timing from camera trigger task
                self._task_do.CfgSampClkTiming(
                    self._channel_di_change_trigger,
                    self._daq_sample_rate_hz,
                    daqmx.DAQmx_Val_Rising,
                    daqmx.DAQmx_Val_ContSamps,
                    self.samples_per_do_ch,
                )

            # Write the output waveform
            samples_per_ch_ct_digital = ct.c_int32()
            self._task_do.WriteDigitalLines(
                self.samples_per_do_ch,
                False,
                10.0,
                daqmx.DAQmx_Val_GroupByChannel,
                self._do_waveform.astype(np.uint8),
                ct.byref(samples_per_ch_ct_digital),
                None,
            )

            # -------------------------------------------------#
            # Create AO tasks, dependent on acquisition scan mode
            # first, set the scan and projection galvo to the initial point if it is not already
            samples_per_ch_ct = ct.c_int32()
            with daqmx.Task("TaskInitAO") as _task:
                # Create a 2d array that sets the initial AO voltage to the start of the scan.
                initial_ao_waveform = np.column_stack(
                    (
                        np.full(2, self._ao_waveform[0, 0]),
                        np.full(2, self._ao_waveform[0, 1]),
                    )
                )
                self._create_ao_channels(_task, ("initialize_ao0", "initialize_ao1"))
                _task.WriteAnalogF64(
                    1,
                    True,
                    1,
                    daqmx.DAQmx_Val_GroupByScanNumber,
                    initial_ao_waveform,
                    ct.byref(samples_per_ch_ct),
                    None,
                )
                _task.StartTask()
                _task.StopTask()
                _task.ClearTask()

            # Create and configure timing for AO tasks
            if self._task_ao is None:
                self._task_ao = daqmx.Task("TaskAO")
                self._create_ao_channels(
                    self._task_ao, ("AO_ImageScanning", "AO_ProjectionScanning")
                )

                if self.scan_type == "mirror":
                    # Configure timing to change on di change trigger, matches _do_waveform shape
                    self._task_ao.CfgSampClkTiming(
                        self._channel_di_change_trigger,
                        self._daq_sample_rate_hz,
                        daqmx.DAQmx_Val_Rising,
                        daqmx.DAQmx_Val_ContSamps,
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
                        daqmx.DAQmx_Val_Rising,
                        daqmx.DAQmx_Val_FiniteSamps,  # Output finite number of samples
                        self._ao_waveform.shape[0],  # Total samples
                    )

                    # Configure AO to start on the rising edge of DI signal
                    self._task_ao.CfgDigEdgeStartTrig(
                        self._channel_di_trigger_from_camera, daqmx.DAQmx_Val_Rising
                    )

                    # Make the task retriggerable, for every exposure
                    self._task_ao.SetStartTrigRetriggerable(True)

            if self.scan_type in ("mirror", "projection"):
                self._task_ao.WriteAnalogF64(
                    self._ao_waveform.shape[0],
                    False,
                    10.0,
                    daqmx.DAQmx_Val_GroupByScanNumber,
                    self._ao_waveform,
                    ct.byref(ct.c_int32()),
                    None,
                )
        except (daqmx.DAQmxFunctions.InvalidTaskError, AttributeError):
            self.clear_tasks()
        else:
            self._programmed = True
            self._programmed_signature = self._acquisition_signature()

    def start_waveform_playback(self) -> None:
        """Start each configured DAQ task."""
        # if already running, stop playback
        if self._running:
            self.stop_waveform_playback()
        if self.simulate:
            if not self.programmed():
                raise RuntimeError("DAQ waveforms must be programmed before start")
            self._running = True
            return
        try:
            for _task in [self._task_di, self._task_do, self._task_ao]:
                if _task:
                    _task.StartTask()
            # set running flag
            self._running = True
        except (daqmx.DAQmxFunctions.InvalidTaskError, AttributeError):
            self.clear_tasks()

    def stop_waveform_playback(self) -> None:
        """Stop any tasks that exist."""
        if self.simulate:
            self._running = False
            return
        if self._running:
            for _task in [self._task_di, self._task_do, self._task_ao]:
                if _task:
                    try:
                        _task.StopTask()
                    except (daqmx.DAQmxFunctions.InvalidTaskError, AttributeError):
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
            if task is not None and not self.simulate:
                with suppress(daqmx.DAQmxFunctions.InvalidTaskError, AttributeError):
                    task.ClearTask()
            setattr(self, task_name, None)
        self._running = False
        self._programmed = False
        self._programmed_signature = None

    def __del__(self) -> None:
        """Set DO to 0s, AO to neutral positions, clear tasks."""
        if hasattr(self, "simulate"):
            self.reset()
