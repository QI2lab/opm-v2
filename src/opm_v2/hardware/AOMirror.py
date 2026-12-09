"""Control an Imagine Optic Mirao52E mirror with simulation support."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

wkpy = None

DEBUGGING = False

ZERNIKE_MODE_NAMES = (
    "Vert. Tilt",
    "Horz. Tilt",
    "Defocus",
    "Vert. Asm.",
    "Oblq. Asm.",
    "Vert. Coma",
    "Horz. Coma",
    "3rd Spherical",
    "Vert. Tre.",
    "Horz. Tre.",
    "Vert. 5th Asm.",
    "Oblq. 5th Asm.",
    "Vert. 5th Coma",
    "Horz. 5th Coma",
    "5th Spherical",
    "Vert. Tetra.",
    "Oblq. Tetra.",
    "Vert. 7th Tre.",
    "Horz. 7th Tre.",
    "Vert. 7th Asm.",
    "Oblq. 7th Asm.",
    "Vert. 7th Coma",
    "Horz. 7th Coma",
    "7th Spherical",
    "Vert. Penta.",
    "Horz. Penta.",
    "Vert. 9th Tetra.",
    "Oblq. 9th Tetra.",
    "Vert. 9th Tre.",
    "Horz. 9th Tre.",
    "Vert. 9th Asm.",
    "Oblq. 9th Asm.",
)

_instance_mirror = None


class AOMirror:
    """Control the Imagine Optic Mirao52E deformable mirror.

    The controller validates actuator-voltage limits, applies modal corrections
    relative to the selected flat reference, and verifies physical readbacks.
    The in-memory backend follows the same state interface without the SDK.
    """

    @classmethod
    def instance(cls) -> AOMirror:
        """Return the process-wide AO mirror instance.

        Returns
        -------
        AOMirror
            Existing initialized instance.

        Raises
        ------
        RuntimeError
            If no mirror has been initialized by the application.
        """
        global _instance_mirror
        if _instance_mirror is None:
            raise RuntimeError("AOMirror must be initialized before instance()")
        return _instance_mirror

    @classmethod
    def reset_instance(cls) -> None:
        """Release the process singleton reference for controlled teardown."""
        global _instance_mirror
        _instance_mirror = None

    def __init__(
        self,
        wfc_config_file_path: Path | None = None,
        haso_config_file_path: Path | None = None,
        interaction_matrix_file_path: Path | None = None,
        system_flat_file_path: Path | None = None,
        n_positions: int = 1,
        modes_to_ignore: list[int] | None = None,
        n_modes: int = 32,
        tilt_filtering: bool = False,
        mirror_settle_ms: float = 50.0,
        wait_after_move: bool = False,
        output_path: Path | None = None,
        simulate: bool = False,
    ) -> None:
        """Initialize an adaptive-optics mirror controller.

        Parameters
        ----------
        wfc_config_file_path : Path or None
            Wavefront-corrector configuration file.
        haso_config_file_path : Path or None
            HASO wavefront-sensor configuration file.
        interaction_matrix_file_path : Path or None
            Mirror interaction-matrix file.
        system_flat_file_path : Path or None
            Optional voltage file defining the system-flat state.
        n_positions : int
            Number of positions for stored mirror corrections.
        modes_to_ignore : list[int] or None
            Zernike mode indices excluded from correction.
        n_modes : int
            Number of controlled Zernike modes.
        tilt_filtering : bool
            Whether to filter tilt modes.
        mirror_settle_ms : float
            Mirror settling time in milliseconds.
        wait_after_move : bool
            Whether to wait after each mirror move.
        output_path : Path or None
            Directory for mirror-state output files.
        simulate : bool
            Whether to use the in-memory mirror backend.

        Raises
        ------
        RuntimeError
            If the WaveKit hardware interface cannot be initialized.
        ValueError
            If a configured mirror-state array has an invalid shape.
        """
        # Set the first instance of this class as the global singleton
        global _instance_mirror, wkpy
        if _instance_mirror is not None:
            raise RuntimeError("AOMirror is already initialized; use instance()")
        self.simulate = simulate
        self._haso_config_file_path = haso_config_file_path
        self._wfc_config_file_path = wfc_config_file_path
        self._system_flat_file_path = system_flat_file_path
        self.output_path = output_path
        self._ignored_modes = (
            list(modes_to_ignore) if modes_to_ignore is not None else []
        )
        self._n_positions = n_positions
        self._n_modes = int(n_modes)
        self._tilt_filtering = bool(tilt_filtering)
        self._mode_indices = np.arange(1, self._n_modes + 1, dtype=np.uint32)
        self._mirror_settle_ms = int(mirror_settle_ms)
        self._wait_after_move = bool(wait_after_move)
        self._wfc_connected = False
        self.optimized_reference_state = "system_flat"

        if self.simulate:
            self.n_actuators = 52
            self._reference_state = None
            self._ref_voltage = np.zeros(self.n_actuators, dtype=np.float32)
            self.system_flat_voltage = np.zeros(self.n_actuators, dtype=np.float32)
            self.factory_flat_voltage = np.zeros(self.n_actuators, dtype=np.float32)
            self.zeros_voltage = np.zeros(self.n_actuators, dtype=np.float32)
            self._current_coeffs = np.zeros(self._n_modes, dtype=np.float32)
            self._current_voltage = self.system_flat_voltage.copy()
            self._deltas = np.zeros(self.n_actuators, dtype=np.float32)
            self._optimized_modal_coefs = self._current_coeffs.copy()
            self._optimized_voltage = self._current_voltage.copy()
            self.positions_voltage_array = np.zeros(
                (self._n_positions, self.n_actuators), dtype=np.float32
            )
            self.positions_modal_array = np.zeros(
                (self._n_positions, self._n_modes), dtype=np.float32
            )
            self.mode_names = [f"Zernike {index + 1}" for index in range(self._n_modes)]
            self.apply_system_flat_voltage()
            self.update_optimized_array()
            _instance_mirror = self
            return

        if wkpy is None:
            try:
                import wavekit_py as wkpy
            except ImportError as exc:
                raise RuntimeError(
                    "wavekit_py is unavailable. Install the Imagine Optic SDK or "
                    "construct AOMirror with simulate=True."
                ) from exc
        if any(
            path is None
            for path in (
                wfc_config_file_path,
                haso_config_file_path,
                interaction_matrix_file_path,
            )
        ):
            raise ValueError("Physical AOMirror configuration paths are required")

        # ---------------------------------------------#
        # Start wfc and modal / corr_data_manager / modal_coef objects
        # ---------------------------------------------#

        self.wfc = wkpy.WavefrontCorrector(
            config_file_path=str(self._wfc_config_file_path)
        )
        self.wfc_set = wkpy.WavefrontCorrectorSet(wavefrontcorrector=self.wfc)
        self.wfc.connect(True)
        self._wfc_connected = True
        self.wfc.set_temporization(self._mirror_settle_ms)
        self.n_actuators = self.wfc.nb_actuators

        # Create corrdata manager object and compute command matrix
        self.corr_data_manager = wkpy.CorrDataManager(
            haso_config_file_path=str(haso_config_file_path),
            interaction_matrix_file_path=str(interaction_matrix_file_path),
        )
        self.corr_data_manager.set_command_matrix_prefs(
            self._n_modes, self._tilt_filtering
        )
        self.corr_data_manager.compute_command_matrix()

        # Create the Haso configuration object
        self.haso_config, self.haso_specs, _ = wkpy.HasoConfig.get_config(
            config_file_path=str(self._haso_config_file_path)
        )

        # Initiate pupil
        pupil_dimensions = wkpy.dimensions(
            self.haso_specs.nb_subapertures, self.haso_specs.ulens_step
        )
        self.pupil = wkpy.Pupil(dimensions=pupil_dimensions, value=False)
        pupil_buffer = self.corr_data_manager.get_greatest_common_pupil()
        self.pupil.set_data(pupil_buffer)
        center, radius = wkpy.ComputePupil.fit_zernike_pupil(
            self.pupil,
            wkpy.E_PUPIL_DETECTION.AUTOMATIC,
            wkpy.E_PUPIL_COVERING.CIRCUMSCRIBED,
            False,
        )

        # Create modal coeff object with Zernike
        self.modal_coeff = wkpy.ModalCoef(modal_type=wkpy.E_MODAL.ZERNIKE)
        self.modal_coeff.set_zernike_prefs(
            zernike_normalisation=wkpy.E_ZERNIKE_NORM.RMS,
            nb_zernike_coefs_total=self._n_modes,
            coefs_to_filter=self._ignored_modes,
            projection_pupil=wkpy.ZernikePupil_t(center, radius),
        )
        self.modal_coeff.set_data(
            coef_array=np.zeros(n_modes),
            index_array=self._mode_indices,
            pupil=self.pupil,
        )

        # ---------------------------------------------#
        # Set up wfc positions and mirror position tracking
        # - Reference state and voltage for applying modal coeffs from
        # - system flat, loaded from file
        # - factory flat, loaded from wfc set
        # - zeros, set by applying 0V to each actuator
        # - Track the optimized mirror coeffs and voltage, apply voltages!
        # - Track positions arrays for coeffs and voltage, apply voltages!
        # ---------------------------------------------#

        # init the reference state variables
        self._reference_state = None
        self._ref_voltage = np.zeros(self.n_actuators)

        # Get the system flat voltage from file
        if self._system_flat_file_path is not None:
            self.system_flat_voltage = np.array(
                self.wfc.get_positions_from_file(str(self._system_flat_file_path)),
                dtype=np.float32,
                copy=True,
            )
        else:
            self.system_flat_voltage = np.zeros(self.n_actuators)

        # Get the factory_flat position
        self.factory_flat_voltage = np.array(
            self.wfc_set.get_flat_mirror_positions(), dtype=np.float32, copy=True
        )
        # Get the zero-voltage position
        self.zeros_voltage = np.zeros(self.n_actuators)

        # Setup arrays for tracking applied mirror voltages and Zernike amplitudes
        self._current_coeffs = np.zeros(self._n_modes, dtype=np.float32)
        self._current_voltage = self.system_flat_voltage.copy()

        # Setup the arrays to hold optimized values.
        self._optimized_modal_coefs = self._current_coeffs.copy()
        self._optimized_voltage = self._current_voltage.copy()

        # Setup the 2d array of AOmirror positions that match to exp. stage positions
        self.positions_voltage_array = np.zeros((self._n_positions, self.n_actuators))
        self.positions_modal_array = np.zeros((self._n_positions, self._n_modes))

        # Start mirror at system flat voltage
        if not self.apply_system_flat_voltage():
            self.disconnect()
            raise RuntimeError("Failed to apply initial system-flat mirror correction")
        self.update_optimized_array()

        print(f"system_flat_voltage: {self.system_flat_voltage}")
        # Define mode names matching the mirror modes
        self.mode_names = list(ZERNIKE_MODE_NAMES[: self._n_modes])
        _instance_mirror = self

    @property
    def output_path(self) -> Path | None:
        """Configured output directory, or None when saving is disabled."""
        return self._output_path

    @output_path.setter
    def output_path(self, value: str | Path | None) -> None:
        """Set the mirror state directory, or disable file output with None."""
        self._output_path = None if value is None else Path(value)

    @property
    def n_positions(self) -> int:
        """Number of acquisition-position correction slots."""
        return self._n_positions

    @n_positions.setter
    def n_positions(self, value: int) -> None:
        """Resize and reset both per-position correction arrays.

        Parameters
        ----------
        value : int
            Number of acquisition positions. Zero allocates one position. The
            voltage array is reset to system flat and modal coefficients to zero.
        """
        if value == 0:
            value = 1
        self._n_positions = value
        self.positions_voltage_array = np.vstack(
            [self.system_flat_voltage] * self._n_positions
        )
        self.positions_modal_array = np.zeros((self._n_positions, self._n_modes))

    @property
    def current_voltage(self) -> NDArray:
        """Tracked actuator voltages, one per mirror actuator."""
        return self._current_voltage

    @current_voltage.setter
    def current_voltage(self, value: NDArray) -> None:
        """Update the tracked actuator-voltage array without commanding the mirror.

        Use :meth:`set_mirror_voltage` to apply and verify a physical correction.

        Parameters
        ----------
        value : numpy.ndarray
            Actuator voltages, one value per actuator.

        Raises
        ------
        ValueError
            If the array shape does not match the actuator count.
        """
        if value.shape != (self.n_actuators,):
            raise ValueError("Current voltage array shape mismatch!")

        self._current_voltage = value
        self._deltas = self._current_voltage - self.system_flat_voltage

    @property
    def current_coeffs(self) -> NDArray:
        """Tracked modal coefficients in the active reference basis."""
        return self._current_coeffs

    @current_coeffs.setter
    def current_coeffs(self, value: NDArray) -> None:
        """Update the tracked modal coefficients without commanding the mirror.

        Use :meth:`set_modal_coefficients` to apply a modal correction.

        Parameters
        ----------
        value : numpy.ndarray
            Coefficients in the active reference basis.

        Raises
        ------
        ValueError
            If the array shape does not match the configured mode count.
        """
        if value.shape != (self._n_modes,):
            raise ValueError("Current modal_coef array shape mismatch!")

        self._current_coeffs = value

    @property
    def optimized_voltage(self) -> NDArray:
        """Actuator voltages of the last accepted optimization."""
        return self._optimized_voltage

    @optimized_voltage.setter
    def optimized_voltage(self, value: NDArray) -> None:
        """Set the last optimized actuator voltages.

        Parameters
        ----------
        value : numpy.ndarray
            Optimized actuator-voltage array.

        Raises
        ------
        ValueError
            If the array shape does not match the actuator count.
        """
        if value.shape != (self.n_actuators,):
            raise ValueError("Current voltage array shape mismatch!")

        self._optimized_voltage = value

    @property
    def optimized_modal_coeffs(self) -> NDArray:
        """Modal coefficients of the last accepted optimization."""
        return self._optimized_modal_coefs

    @optimized_modal_coeffs.setter
    def optimized_modal_coeffs(self, value: NDArray) -> None:
        """Set the last optimized modal coefficients.

        Parameters
        ----------
        value : numpy.ndarray
            Optimized modal-coefficient array.

        Raises
        ------
        ValueError
            If the array shape does not match the configured mode count.
        """
        if value.shape != (self._n_modes,):
            raise ValueError("Current modal_coef array shape mismatch!")

        self._optimized_modal_coefs = value

    @property
    def current_zernikes(self) -> dict[str, str]:
        """Current coefficients formatted to four decimals by Zernike mode name."""
        return {
            name: f"{float(self._current_coeffs[i]):.4f}"
            for i, name in enumerate(self.mode_names)
        }

    @property
    def deltas(self) -> NDArray:
        """Differences between current and flat mirror positions.

        Returns
        -------
        numpy.ndarray
            Per-actuator voltage differences.
        """
        return self._deltas

    def disconnect(self) -> None:
        """Disconnect the physical mirror interface exactly once."""
        if self.simulate or not self._wfc_connected:
            return
        self.wfc.disconnect()
        self._wfc_connected = False

    def __del__(self) -> None:
        """Best-effort fallback when explicit application teardown was skipped."""
        try:
            self.disconnect()
        except Exception:
            pass

    def _validate_voltage(self, volts: NDArray) -> bool:
        """Check mirror positions against safe voltage limits.

        Parameters
        ----------
        volts : numpy.ndarray
            Actuator voltages to validate.

        Returns
        -------
        bool
            Whether the voltages are safe and correctly shaped.
        """
        if volts.shape != (self.n_actuators,):
            print(
                "------- AOmirror VOLTAGE ERROR -------\n"
                f"Voltage validation: Volts array must have shape = {self.n_actuators}"
            )
            return False
        elif not np.all(np.isfinite(volts)):
            print("Voltage validation: Actuator voltages must be finite.")
            return False
        elif np.any(np.abs(volts) >= 0.99):
            print(
                "------- AOmirror -------\n"
                "Voltage validation: Individual actuator voltage too high."
            )
            return False
        else:
            return True

    def _verify_current_voltage(self, volts: NDArray, tolerance: float = 0.001) -> bool:
        """Check whether current mirror state matches requested voltages.

        Parameters
        ----------
        volts : numpy.ndarray
            Requested actuator voltages.
        tolerance : float
            Absolute comparison tolerance.

        Returns
        -------
        bool
            Whether current and requested voltages match.
        """
        success = np.allclose(self.current_voltage, volts, atol=tolerance)
        if not success:
            print(
                "------- AOmirror: VOLTAGE ERROR -------",
                f"Requested mirror voltage: {volts}",
                f"Current voltage: {self.current_voltage}",
                f"Current ref state: {self._reference_state}",
                sep="\n",
            )
        return success

    # -------------------------------------------------#
    # Method for updating and saving mirror reference states,
    # used for applying modal coefficients
    # -------------------------------------------------#

    def set_reference_state(self, state: str) -> None:
        """Set the reference state for applying modal coefficients.

        Parameters
        ----------
        state : str
            One of ``system_flat``, ``factory_flat``, or ``zeros_voltage``.

        Raises
        ------
        ValueError
            If the requested reference state is unknown.
        """
        if state == "system_flat":
            voltage = self.system_flat_voltage
        elif state == "factory_flat":
            voltage = self.factory_flat_voltage
        elif state == "zeros_voltage":
            voltage = self.zeros_voltage
        else:
            raise ValueError(
                "Invalid reference state, must be 'system_flat', 'factory_flat', or 'zeros_voltage'!"
            )
        self._reference_state = state
        self._ref_voltage = voltage.copy()

    # -------------------------------------------------#
    # Methods for updating saved arrays
    # -------------------------------------------------#

    def _update_current_state(self) -> None:
        """Read tracked voltages from the WFC and coefficients from the modal model."""
        if self.simulate:
            return

        self.current_coeffs = np.array(
            self.modal_coeff.get_coefs_values()[0], dtype=np.float32, copy=True
        )
        self.current_voltage = np.array(
            self.wfc.get_current_positions(), dtype=np.float32, copy=True
        )
        if DEBUGGING:
            print(
                "------- AOmirror -------\n"
                "Updated current state arrays:\n"
                f"current_coefs: {self.current_coeffs}\n"
                f"current_voltages: {self.current_voltage}"
            )

    def update_positions_array(self, idx: int) -> None:
        """Update stage position arrays with the current voltage or modal coeffs.

        Parameters
        ----------
        idx : int
            stage positions array index
        """
        self._update_current_state()
        self.positions_modal_array[idx, :] = self.current_coeffs.copy()
        self.positions_voltage_array[idx, :] = self.current_voltage.copy()

        if DEBUGGING:
            print(
                "------- AOmirror -------\n"
                "Updated positions arrays:\n"
                f"modal_coefs: {self.positions_modal_array}\n"
                f"voltages: {self.positions_voltage_array}"
            )

    def update_optimized_array(self) -> None:
        """Update the last optimized voltage and modal arrays."""
        self._update_current_state()
        self.optimized_modal_coeffs = self.current_coeffs.copy()
        self.optimized_voltage = self.current_voltage.copy()
        self.optimized_reference_state = self._reference_state or "system_flat"

        if DEBUGGING:
            print(
                "------- AOmirror -------\n"
                "Updated optimized arrays:\n"
                f"modal_coefs: {self.optimized_modal_coeffs}\n"
                f"voltages: {self.optimized_voltage}"
            )

    # -------------------------------------------------#
    # Methods for applying saved mirror states
    # -------------------------------------------------#

    def apply_modal_correction(
        self,
        coefficients: ArrayLike,
        reference_state: str | None = None,
        *,
        expected_voltage: NDArray | None = None,
    ) -> bool:
        """Apply a correction, restoring the previous state if it is rejected.

        Parameters
        ----------
        coefficients : array_like
            Modal amplitudes to apply.
        reference_state : str or None
            New coefficient reference; None retains the active reference.
        expected_voltage : ndarray or None
            Saved actuator voltages to verify when restoring a known correction.

        Returns
        -------
        bool
            Whether the requested correction was applied and verified.

        Raises
        ------
        RuntimeError
            If the previous correction cannot be restored after a failed command.
        """
        previous_reference = self._reference_state, self._ref_voltage
        previous_coefficients = self.current_coeffs.copy()
        previous_voltage = self.current_voltage.copy()
        try:
            if reference_state is not None:
                self.set_reference_state(reference_state)
            if self.set_modal_coefficients(coefficients) and (
                expected_voltage is None
                or self._verify_current_voltage(expected_voltage)
            ):
                return True
        except Exception as exc:
            print(f"Exception occurred applying mirror correction: {exc}")

        self._reference_state, self._ref_voltage = previous_reference
        # During initialization no correction has been accepted yet.
        if self._reference_state is not None:
            try:
                self._restore_modal_model(previous_coefficients)
                if not self._verify_current_voltage(
                    previous_voltage
                ) and not self.set_mirror_voltage(previous_voltage):
                    raise RuntimeError("Previous actuator voltage was not restored")
            except Exception as exc:
                raise RuntimeError(
                    "Failed to restore previous mirror correction"
                ) from exc
        return False

    def _apply_flat_voltage(self, state: str, voltage: NDArray) -> bool:
        """Apply a zero-coefficient reference and verify its actuator readback."""
        return self.apply_modal_correction(
            np.zeros(self._n_modes), state, expected_voltage=voltage
        )

    def apply_factory_flat_voltage(self) -> bool:
        """Apply and verify factory-flat mirror voltages."""
        return self._apply_flat_voltage("factory_flat", self.factory_flat_voltage)

    def apply_zeros_voltage(self) -> bool:
        """Apply and verify zero volts on every actuator."""
        return self._apply_flat_voltage("zeros_voltage", self.zeros_voltage)

    def apply_correction(self, state: str) -> bool:
        """Apply a named GUI or optimization starting correction.

        Parameters
        ----------
        state : str
            System flat, last optimized, factory flat, or zeros.

        Returns
        -------
        bool
            Whether the correction was applied and verified.

        Raises
        ------
        ValueError
            If the named correction is unknown.
        RuntimeError
            If rollback of a rejected correction fails.
        """
        methods = {
            "system flat": self.apply_system_flat_voltage,
            "last optimized": self.apply_optimized_voltage,
            "factory flat": self.apply_factory_flat_voltage,
            "zeros": self.apply_zeros_voltage,
        }
        if state not in methods:
            raise ValueError(f"Invalid starting mirror state: {state}")
        return methods[state]()

    def apply_system_flat_voltage(self) -> bool:
        """Apply and verify system-flat mirror voltages."""
        return self._apply_flat_voltage("system_flat", self.system_flat_voltage)

    def apply_optimized_voltage(self, reference_state: str | None = None) -> bool:
        """Apply the last optimized modal coefficients.

        Parameters
        ----------
        reference_state : str or None
            Override the saved reference state; None uses its original reference.

        Returns
        -------
        bool
            Whether the requested state was applied and verified.

        Raises
        ------
        RuntimeError
            If rollback of a rejected correction fails.
        """
        return self.apply_modal_correction(
            self.optimized_modal_coeffs,
            reference_state or self.optimized_reference_state,
            expected_voltage=self.optimized_voltage,
        )

    def apply_positions_array(self, idx: int = 0) -> bool:
        """Set mirror positions from stored array.

        Used in nD acquisitions where each "position" has a unique correction.

        Parameters
        ----------
        idx : int, default = 0
            Position index to use.

        Returns
        -------
        bool
            Whether the stored position was applied and verified.

        Raises
        ------
        RuntimeError
            If rollback of a rejected correction fails.
        """
        try:
            coefficients = self.positions_modal_array[idx]
            voltage = self.positions_voltage_array[idx]
        except IndexError as e:
            print(f"Exception occurred in applying POSITION ARRAY idx={idx}:\n {e}")
            return False
        return self.apply_modal_correction(coefficients, expected_voltage=voltage)

    def apply_wfc_voltage_file(self, wfc_path: Path) -> bool:
        """Load actuator voltages from a WFC state file and clear the modal model.

        The active coefficient reference is not changed. This operation restores a
        voltage state, rather than deriving it from modal amplitudes.

        Parameters
        ----------
        wfc_path : Path
            WFC state file with a .wcs filename.

        Returns
        -------
        bool
            Whether the requested voltage state was applied.
        """
        if ".wcs" not in wfc_path.name:
            print("WFC file not provided")
            return False
        else:
            # Update the modal coeff model and get wfc voltage state
            self.modal_coeff.set_coefs_values(
                np.zeros(self._n_modes), index_array=self._mode_indices
            )
            wfc_voltage = np.array(
                self.wfc.get_positions_from_file(str(wfc_path)),
                dtype=np.float32,
                copy=True,
            )
            success = self.set_mirror_voltage(wfc_voltage)
            self._update_current_state()

            return success

    # -------------------------------------------------#
    # Methods for changing mirror positions
    # -------------------------------------------------#

    def _restore_modal_model(self, coefficients: NDArray) -> None:
        """Restore the retained modal model without commanding actuator motion."""
        if self.simulate:
            self.current_coeffs = coefficients
            return
        reported = np.asarray(self.modal_coeff.get_coefs_values()[0], dtype=np.float32)
        if not np.array_equal(reported, coefficients):
            self.modal_coeff.set_coefs_values(
                coef_array=coefficients, index_array=self._mode_indices
            )
        self._update_current_state()

    def set_mirror_voltage(self, positions: NDArray) -> bool:
        """Apply validated mirror voltages and verify the actuator readback.

        Parameters
        ----------
        positions : array_like
            One voltage per actuator, in hardware order.

        Returns
        -------
        bool
            Whether the voltage limits, device command, and readback checks passed.
        """
        positions = np.asarray(positions, dtype=np.float32)
        if self._validate_voltage(positions):
            self.last_requested_voltage = positions.copy()
            if self.simulate:
                self.current_voltage = positions.copy()
                return True
            try:
                # Apply mirror voltages
                self.wfc.move_to_absolute_positions(positions)
                if self._wait_after_move:
                    time.sleep(self._mirror_settle_ms * 10**-3)
                self._update_current_state()
                success = self._verify_current_voltage(positions)
            except Exception as e:
                success = False
                print(
                    "------- AOmirror ERROR -------",
                    f"\nException in setting mirror voltage:\n{e}",
                )
        else:
            success = False

        return success

    def set_modal_coefficients(self, amps: ArrayLike) -> bool:
        """Apply Zernike amplitudes relative to the active mirror reference.

        Parameters
        ----------
        amps : array_like
            One amplitude per configured mode, in WaveKit's mode order.

        Returns
        -------
        bool
            Whether the resulting actuator voltages were applied successfully.

        Raises
        ------
        ValueError
            If the coefficient array shape does not match the mode count.
        """
        # Validate amplitude array
        amps = np.asarray(amps, dtype=np.float32)
        if amps.shape != (self._n_modes,):
            raise ValueError("amps must be shape (n_modes,)")
        if not np.all(np.isfinite(amps)):
            print("Modal coefficient validation: Coefficients must be finite.")
            return False

        if self.simulate:
            deltas = np.zeros(self.n_actuators, dtype=np.float32)
            deltas[: self._n_modes] = amps * 0.01
            success = self.set_mirror_voltage(self._ref_voltage + deltas)
            if success:
                self.current_coeffs = amps.copy()
            return success

        # Snapshot before set_mirror_voltage reads the trial modal model.
        previous_coefficients = self.current_coeffs.copy()
        success = False
        try:
            self.modal_coeff.set_coefs_values(
                coef_array=amps, index_array=self._mode_indices
            )
            haso_slopes = wkpy.HasoSlopes(
                modalcoef=self.modal_coeff,
                config_file_path=str(self._haso_config_file_path),
            )
            deltas = self.corr_data_manager.compute_delta_command_from_delta_slopes(
                delta_slopes=haso_slopes
            )
            success = self.set_mirror_voltage(self._ref_voltage + np.asarray(deltas))
        finally:
            if success:
                self._update_current_state()
            else:
                self._restore_modal_model(previous_coefficients)
        return success

    # -------------------------------------------------#
    # Methods for saving/visualizing mirror positions
    # -------------------------------------------------#

    def get_current_phase(self) -> dict:
        """Calculate phase statistics from current modal coefficients.

        Returns
        -------
        dict
            RMS, peak-to-valley, extrema, and phase image.
        """
        phase_object = wkpy.Phase(modalcoeff=self.modal_coeff, filter=[])
        phase_stats = phase_object.get_statistics()
        phase = {
            "rms": phase_stats[0],
            "pv": phase_stats[1],
            "max": phase_stats[2],
            "min": phase_stats[3],
            "phase": phase_object.get_data()[0],
        }
        del phase_object

        return phase

    def save_current_state(
        self, prefix: str = "current", *, output_path: str | Path | None = None
    ) -> None:
        """Refresh mirror readback and write the current and last optimized states.

        Physical hardware also writes a WaveKit-compatible voltage file. Output
        failures, including a missing destination, are reported without raising.

        Parameters
        ----------
        prefix : str
            Filename prefix for the mirror-state files.
        output_path : str, Path or None
            Explicit destination; None uses the mirror's configured default.
        """
        self._update_current_state()
        directory = self.output_path if output_path is None else Path(output_path)

        try:
            if directory is None:
                raise ValueError("Cannot save current state, missing output path")
            directory.mkdir(parents=True, exist_ok=True)
            if not self.simulate:
                self.wfc.save_current_positions_to_file(
                    str(directory / f"{prefix}_wfc_voltage.wcs")
                )
            metadata = {
                "mode_names": self.mode_names,
                "optimized_state": {
                    "reference_state": self.optimized_reference_state,
                    "mode_amplitudes": self.optimized_modal_coeffs.tolist(),
                    "volt_amplitudes": self.optimized_voltage.tolist(),
                },
                "current_state": {
                    "mode_amplitudes": self.current_coeffs.tolist(),
                    "volt_amplitudes": self.current_voltage.tolist(),
                },
            }
            with open(directory / f"{prefix}_aoMirror_state.json", "w") as f:
                json.dump(metadata, f)
            with open(directory / f"{prefix}_aoMirror_zernike.json", "w") as f:
                json.dump(self.current_zernikes, f)

        except Exception as e:
            print(f"------- AOmirror -------\nFailed to save current state!\n{e}")

    def save_positions_array(
        self, prefix: str = "stage_position", *, output_path: str | Path | None = None
    ) -> None:
        """Save per-position voltages and modal coefficients as JSON.

        No files are written if neither an explicit nor a default path is set.

        Parameters
        ----------
        prefix : str
            Common filename prefix for both arrays.
        output_path : str, Path or None
            Explicit destination; None uses the mirror's configured default.
        """
        directory = self.output_path if output_path is None else Path(output_path)
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            with open(directory / f"{prefix}_voltage.json", "w") as f:
                json.dump(self.positions_voltage_array.tolist(), f)
            with open(directory / f"{prefix}_mode_amplitude.json", "w") as f:
                json.dump(self.positions_modal_array.tolist(), f)

    def load_positions_array(self, prefix: str = "stage_position") -> None:
        """Load both per-position arrays from the configured output directory.

        Parameters
        ----------
        prefix : str
            Filename prefix used by :meth:`save_positions_array`.
        """
        file_path = self._output_path / Path(f"{prefix}_voltage.json")
        with open(file_path) as f:
            voltage_list = json.load(f)
        self.positions_voltage_array = np.asarray(voltage_list)

        file_path = self._output_path / Path(f"{prefix}_mode_amplitude.json")
        with open(file_path) as f:
            mode_amplitudes = json.load(f)
        self.positions_modal_array = np.asarray(mode_amplitudes)


def DM_voltage_to_map(v: ArrayLike) -> np.ndarray:
    """Map the 52 actuator voltages to the physical Mirao52E aperture.

    Author: Nikita Vladimirov.

    Parameters
    ----------
    v : array_like
        Flat actuator-voltage array in hardware order.

    Returns
    -------
    numpy.ndarray
        Eight-by-eight map with unused corners set to NaN.
    """
    M = np.zeros((8, 8))
    M[:, :] = None
    M[2:6, 0] = v[:4]
    M[1:7, 1] = v[4:10]
    M[:, 2] = v[10:18]
    M[:, 3] = v[18:26]
    M[:, 4] = v[26:34]
    M[:, 5] = v[34:42]
    M[1:7, 6] = v[42:48]
    M[2:6, 7] = v[48:52]

    return M


def plotDM(
    cmd: NDArray,
    title: str = "",
    cmap: str = "jet",
    vmin: float = -0.25,
    vmax: float = 0.25,
    save_dir_path: Path | None = None,
    show_fig: bool = False,
) -> None:
    """Plot the physical actuator-voltage map.

    Parameters
    ----------
    cmd : NDArray
        Flat 52-element actuator-voltage array.
    title : str
        Label displayed above the voltage extrema.
    cmap : str
        Matplotlib colormap.
    vmin, vmax : float
        Color scale limits in volts.
    save_dir_path : Path or None
        Directory for mirror_positions.png; None skips saving.
    show_fig : bool
        Display interactively instead of closing the figure.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1)
    valmax = np.nanmax(cmd)
    valmin = np.nanmin(cmd)
    im = ax.imshow(
        DM_voltage_to_map(cmd), vmin=vmin, vmax=vmax, interpolation="nearest", cmap=cmap
    )
    ax.text(
        0,
        -1,
        title + "\n min=" + f"{valmin:1.2f}" + ", max=" + f"{valmax:1.2f}" + " V",
        fontsize=12,
    )

    plt.colorbar(im)

    if save_dir_path:
        fig.savefig(save_dir_path / Path("mirror_positions.png"))
    if show_fig:
        plt.show()
    else:
        plt.close(fig)
