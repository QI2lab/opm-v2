"""WaveKit-compatible linear modal-to-actuator simulation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


class WaveKitDriver(SimpleNamespace):
    """Emulate mirror SDK commands using an independent actuator readback.

    The command matrix is a deterministic linear surrogate, not a calibration
    of the physical mirror or wavefront sensor. Flat references are specified
    in volts per actuator.
    """

    def __init__(
        self,
        system_flat: float = 0.001,
        factory_flat: float = 0.002,
        *,
        actuator_count: int = 52,
    ) -> None:
        """Create independent actuator state and a linear modal command model."""
        super().__init__()
        if actuator_count < 1:
            raise ValueError("Actuator count must be positive")
        self.voltage = np.zeros(actuator_count)
        self.system_flat = np.full(actuator_count, system_flat)
        self.coefficients = np.zeros(32)
        self.connected = False
        self.temporization_ms = 0
        self._n_modes = 32
        self._matrix = np.eye(actuator_count, 32) * 0.01
        self._calibration_amplitude = 0.5
        self._wfc = SimpleNamespace(
            nb_actuators=actuator_count,
            connect=self.connect,
            disconnect=self.disconnect,
            set_temporization=self.set_temporization,
            move_to_absolute_positions=self.set_voltage,
            move_to_relative_positions=self.move,
            get_current_positions=self.get_voltage,
            get_positions_from_file=self.load_voltage,
            save_current_positions_to_file=self.save_voltage,
        )
        self._manager = SimpleNamespace(
            set_command_matrix_prefs=self.set_command_matrix_prefs,
            compute_command_matrix=self.compute_command_matrix,
            get_greatest_common_pupil=lambda: np.ones((4, 4), dtype=bool),
            compute_delta_command_from_delta_slopes=self.modal_voltages,
            set_calibration_prefs=self.set_calibration_prefs,
            get_specifications=lambda: SimpleNamespace(nb_actuators=actuator_count),
            get_actuator_prefs=self.get_actuator_prefs,
            get_calibration_commands=self.get_calibration_commands,
        )
        self._modal = SimpleNamespace(
            set_zernike_prefs=self.set_zernike_prefs,
            set_data=self.set_coefficients,
            set_coefs_values=self.set_coefficients,
            get_coefs_values=lambda: (self.coefficients.copy(),),
        )
        self.WavefrontCorrector = lambda **_: self._wfc
        self.WavefrontCorrectorSet = lambda **_: SimpleNamespace(
            get_flat_mirror_positions=lambda: np.full(actuator_count, factory_flat)
        )
        self.CorrDataManager = lambda **_: self._manager
        self.ModalCoef = lambda **_: self._modal
        self.HasoSlopes = self.slopes
        self.HasoConfig = SimpleNamespace(
            get_config=lambda **_: (
                None,
                SimpleNamespace(nb_subapertures=(4, 4), ulens_step=(1, 1)),
                None,
            )
        )
        self.dimensions = lambda *args: args
        self.Pupil = lambda **_: SimpleNamespace(set_data=self.set_pupil)
        self.ComputePupil = SimpleNamespace(fit_zernike_pupil=lambda *_: ((2, 2), 2))
        self.E_PUPIL_DETECTION = SimpleNamespace(AUTOMATIC="automatic")
        self.E_PUPIL_COVERING = SimpleNamespace(CIRCUMSCRIBED="circumscribed")
        self.E_MODAL = SimpleNamespace(ZERNIKE="zernike")
        self.E_ZERNIKE_NORM = SimpleNamespace(RMS="rms")
        self.E_ACTUATOR_CONDITIONS = SimpleNamespace(VALID="valid")
        self.ZernikePupil_t = lambda *args: args
        self.Phase = self.phase

    def connect(self, _initialize: bool) -> None:
        """Establish the simulated device connection."""
        self.connected = True

    def disconnect(self) -> None:
        """Release the simulated device connection."""
        self.connected = False

    def set_temporization(self, milliseconds: int) -> None:
        """Retain the configured mirror settling time."""
        self.temporization_ms = milliseconds

    def get_voltage(self) -> np.ndarray:
        """Read independent simulated actuator voltages."""
        if not self.connected:
            raise RuntimeError("Simulated mirror is disconnected")
        return self.voltage.copy()

    def set_voltage(self, voltage: np.ndarray) -> None:
        """Apply an absolute command to the simulated actuators."""
        if not self.connected:
            raise RuntimeError("Simulated mirror is disconnected")
        if np.shape(voltage) != self.voltage.shape:
            raise ValueError("Incorrect number of mirror actuator voltages")
        self.voltage = np.asarray(voltage).copy()

    def move(self, delta: np.ndarray) -> None:
        """Apply a relative actuator command."""
        self.set_voltage(self.get_voltage() + delta)

    def load_voltage(self, path: str) -> np.ndarray:
        """Read a simulated voltage file, or the calibrated surrogate flat."""
        file = Path(path)
        if file.is_file():
            with file.open("rb") as stream:
                marker = b"# Simulated AO mirror"
                if stream.read(len(marker)) == marker:
                    return np.loadtxt(file)
        return self.system_flat.copy()

    def save_voltage(self, path: str) -> None:
        """Persist a simulated voltage file (not a vendor WCS calibration)."""
        np.savetxt(path, self.get_voltage(), header="Simulated AO mirror")

    def set_command_matrix_prefs(self, n_modes: int, tilt_filtering: bool) -> None:
        """Set the modal dimension of the simulated command matrix."""
        self._n_modes = n_modes
        self.tilt_filtering = tilt_filtering

    def compute_command_matrix(self) -> None:
        """Construct the linear modal-to-actuator response."""
        self._matrix = np.eye(self.voltage.size, self._n_modes) * 0.01

    def set_calibration_prefs(self, amplitude: float) -> None:
        """Set the actuator displacement for push/pull calibration."""
        if not np.isfinite(amplitude) or amplitude <= 0:
            raise ValueError("Calibration amplitude must be finite and positive")
        self._calibration_amplitude = amplitude

    def get_actuator_prefs(self, index: int) -> SimpleNamespace:
        """Return the simulated actuator state and command limits."""
        if not 0 <= index < self.voltage.size:
            raise IndexError(index)
        return SimpleNamespace(
            validity=self.E_ACTUATOR_CONDITIONS.VALID, min_value=-1.0, max_value=1.0
        )

    def get_calibration_commands(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return opposite absolute commands for one actuator."""
        push = np.zeros_like(self.voltage)
        push[index] = self._calibration_amplitude
        return push, -push

    def set_pupil(self, pupil: np.ndarray) -> None:
        """Retain the sensor's pupil mask."""
        self.pupil = np.asarray(pupil).copy()

    def set_zernike_prefs(self, **kwargs: Any) -> None:
        """Initialize the requested modal coefficient vector."""
        self.coefficients = np.zeros(kwargs["nb_zernike_coefs_total"])

    def set_coefficients(
        self, coef_array: np.ndarray, index_array: np.ndarray, **_kwargs: Any
    ) -> None:
        """Update the simulated modal model at the supplied indices."""
        self.coefficients[np.asarray(index_array) - 1] = coef_array

    def slopes(self, *, modalcoef: Any, **_kwargs: Any) -> np.ndarray:
        """Return the modal slope surrogate derived from the SDK model."""
        return modalcoef.get_coefs_values()[0]

    def modal_voltages(self, *, delta_slopes: np.ndarray) -> np.ndarray:
        """Convert the modal slope surrogate into actuator commands."""
        return self._matrix @ delta_slopes

    def phase(self, *, modalcoef: Any, filter_: list[bool]) -> SimpleNamespace:
        """Return phase samples and statistics of the linear response model."""
        coefficients = modalcoef.get_coefs_values()[0].copy()
        for index, remove in enumerate(filter_[: len(coefficients)]):
            if remove:
                coefficients[index] = 0
        samples = self.modal_voltages(delta_slopes=coefficients)
        return SimpleNamespace(
            get_statistics=lambda: (
                float(np.std(samples)),
                float(np.ptp(samples)),
                float(samples.max()),
                float(samples.min()),
            ),
            get_data=lambda: (
                samples.reshape(4, 13) if samples.size == 52 else samples[None, :],
            ),
        )
