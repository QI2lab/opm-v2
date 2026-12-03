"""Control an Imagine Optic Mirao52E mirror with simulation support."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

try:
    import wavekit_py as wkpy
except ImportError:
    wkpy = None

DEBUGGING = False

# TODO: Test effect of tilt filtering
# TODO: Test the effect of wait_after_move, adding a pause on top of temperization
# NOTE: Update modal_coef before setting the mirror voltage!
# NOTE: Only call update_current_state if the mirror changes!
# NOTE: Changing mirror state to factory_flat or zeros does not modify modal_coef!
# NOTE: Changing mirror state to factory_flat and zeros is not exposed!
# TODO: How find the modal_coef that transforms from system -> zeros or flat voltages.

_instance_mirror = None


class AOMirror:
    """Class to control Imagine Optic Mirao52E.

    This class implements a subset of the `wavekit_py` SDK. Mainly,
    it allows for direct setting of mirror voltage states and modal coefficients.
    There are safety factors built in to stop over-voltage for individual
    mirrors and the total voltage on the mirror.

    The only mirror voltage states are 'system_flat' which are loaded from a .wfc file,
    'factory_flat' which is the preloaded flat setting, and 'zero_voltage' which applies
    zero volts to each actuator. Modifying the mirror states is only allowed by applying
    Zernike modal coefficients, defined by an array of mode amplitudes.

    Parameters
    ----------
    wfc_config_file_path : Path
        wavefront corrector config file *.
    haso_config_file_path : Path
        HASO wavefront-sensor configuration path.
    interaction_matrix_file_path : Path
        Mirror interaction-matrix path.
    system_flat_file_path : Path, default=  None
        Optional voltage file defining the system-flat mirror state.
    n_positions: int, default = 1
        Number of stage positions for stored mirror corrections.
    modes_to_ignore : list[int], default = None
        Zernike mode indices excluded from correction.
    n_modes : int, default = 32
        Number of controlled Zernike modes.
    tilt_filtering: bool, default = False
        Whether to filter tilt modes.
    mirror_settle_ms: float = 50.0
        Mirror settling time in milliseconds.
    wait_after_move: bool = False
        Whether to apply a sleep period after move
    output_path: Path, default = None
        Directory for mirror-state outputs.
    simulate : bool, default = False
        Whether to use the in-memory backend.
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
        global _instance_mirror
        if _instance_mirror is not None:
            raise RuntimeError("AOMirror is already initialized; use instance()")
        _instance_mirror = self

        self.simulate = simulate
        self._haso_config_file_path = haso_config_file_path
        self._wfc_config_file_path = wfc_config_file_path
        self._interaction_matrix_file_path = interaction_matrix_file_path
        self._system_flat_file_path = system_flat_file_path
        self._output_path = output_path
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
            return

        if wkpy is None:
            raise RuntimeError(
                "wavekit_py is unavailable. Install the Imagine Optic SDK or "
                "construct AOMirror with simulate=True."
            )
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
        self.apply_system_flat_voltage()
        self.update_optimized_array()

        print(f"system_flat_voltage: {self.system_flat_voltage}")
        # Define mode names matching the mirror modes
        self.mode_names = [
            "Vert. Tilt",  # 0
            "Horz. Tilt",  # 1
            "Defocus",  # 2
            "Vert. Asm.",  # 3
            "Oblq. Asm.",  # 4
            "Vert. Coma",  # 5
            "Horz. Coma",  # 6
            "3rd Spherical",  # 7
            "Vert. Tre.",  # 8
            "Horz. Tre.",  # 9
            "Vert. 5th Asm.",  # 10
            "Oblq. 5th Asm.",  # 11
            "Vert. 5th Coma",  # 12
            "Horz. 5th Coma",  # 13
            "5th Spherical",  # 14
            "Vert. Tetra.",  # 15
            "Oblq. Tetra.",  # 16
            "Vert. 7th Tre.",  # 17
            "Horz. 7th Tre.",  # 18
            "Vert. 7th Asm.",  # 19
            "Oblq. 7th Asm.",  # 20
            "Vert. 7th Coma",  # 21
            "Horz. 7th Coma",  # 22
            "7th Spherical",  # 23
            "Vert. Penta.",  # 24
            "Horz. Penta.",  # 25
            "Vert. 9th Tetra.",  # 26
            "Oblq. 9th Tetra.",  # 27
            "Vert. 9th Tre.",  # 28
            "Horz. 9th Tre.",  # 29
            "Vert. 9th Asm.",  # 30
            "Oblq. 9th Asm.",  # 31
        ]

    @property
    def output_path(self) -> str | Path:
        """Output path.

        Returns
        -------
        output_path: str
            output path
        """
        return self._output_path

    @output_path.setter
    def output_path(self, value: str | Path) -> None:
        """Set the output path.

        Parameters
        ----------
        value : str or Path
            Output directory path.
        """
        self._output_path = Path(value)

    @property
    def n_positions(self) -> int:
        """Number of experimental "positions".

        Returns
        -------
        n_positions: int
            number of wavefronts to store, tied to experimental "positions".
        """
        return self._n_positions

    @n_positions.setter
    def n_positions(self, value: int) -> None:
        """Set the number of experimental "positions".

        Parameters
        ----------
        value : int
            Number of wavefronts to store for experimental positions.
        """
        if value == 0:
            value = 1
        self._n_positions = value
        self.positions_voltage_array = np.vstack(
            [self.system_flat_voltage] * self._n_positions
        )
        self.positions_modal_array = np.zeros((self._n_positions, len(self.mode_names)))

    @property
    def current_voltage(self) -> NDArray:
        """Current mirror actuator voltages.

        Returns
        -------
        numpy.ndarray
            Current actuator-voltage array.
        """
        return self._current_voltage

    @current_voltage.setter
    def current_voltage(self, value: NDArray) -> None:
        """Set current mirror actuator voltages.

        Parameters
        ----------
        value : numpy.ndarray
            Actuator-voltage array.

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
        """Current modal coefficients.

        Returns
        -------
        numpy.ndarray
            Current modal-coefficient array.
        """
        return self._current_coeffs

    @current_coeffs.setter
    def current_coeffs(self, value: NDArray) -> None:
        """Set current modal coefficients.

        Parameters
        ----------
        value : numpy.ndarray
            Modal-coefficient array.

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
        """Last optimized actuator voltages.

        Returns
        -------
        numpy.ndarray
            Last accepted actuator-voltage array.
        """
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
        """Last optimized modal coefficients.

        Returns
        -------
        numpy.ndarray
            Last accepted modal-coefficient array.
        """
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
    def current_zernikes(self) -> dict:
        """Current Zernike mode names and amplitudes.

        Returns
        -------
        dict[str, str]
            Formatted coefficient indexed by Zernike mode name.
        """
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

    def _verify_current_voltage(self, volts: NDArray, tolerance: int = 0.001) -> bool:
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
        if success:
            return success
        else:
            print(
                "------- AOmirror: VOLTAGE ERROR -------",
                f"Requested mirror voltage: {volts}",
                f"Current voltage: {self.current_voltage}",
                f"Current ref state: {self._reference_state}",
                sep="\n",
            )
            return False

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
            self._reference_state = "system_flat"
            self._ref_voltage = self.system_flat_voltage.copy()
        elif state == "factory_flat":
            self._reference_state = "factory_flat"
            self._ref_voltage = self.factory_flat_voltage.copy()
        elif state == "zeros_voltage":
            self._reference_state = "zeros_voltage"
            self._ref_voltage = self.zeros_voltage.copy()
        else:
            raise ValueError(
                "Invalid reference state, must be 'system_flat', 'factory_flat', or 'zeros_voltage'!"
            )

    # -------------------------------------------------#
    # Methods for updating saved arrays
    # -------------------------------------------------#

    def _update_current_state(self) -> None:
        """Update mirror state tracking arrays.

        Voltage values from WFC
        Modal coef amplitudes from the model_coef
        """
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

    def apply_factory_flat_voltage(self) -> bool:
        """Apply factory-flat mirror voltages.

        Returns
        -------
        bool
            Whether the requested state was applied and verified.
        """
        try:
            _old_voltage = self.current_voltage.copy()
            self.set_reference_state("factory_flat")
            self.set_modal_coefficients(np.zeros(self._n_modes))
            self._update_current_state()
            success = self._verify_current_voltage(self.factory_flat_voltage)
        except Exception as e:
            print(f"Exception occurred in setting FACTORY FLAT state:\n {e}")
            self.set_mirror_voltage(_old_voltage)
            success = False

        return success

    def apply_zeros_voltage(self) -> bool:
        """Apply zero volts to every mirror actuator.

        Returns
        -------
        bool
            Whether the requested state was applied and verified.
        """
        try:
            _old_voltage = self.current_voltage.copy()
            self.set_reference_state("zeros_voltage")
            self.set_modal_coefficients(np.zeros(self._n_modes))
            self._update_current_state()
            success = self._verify_current_voltage(self.zeros_voltage)
        except Exception as e:
            print(f"Exception occurred in setting ZEROS state:\n {e}")
            self.set_mirror_voltage(_old_voltage)
            success = False

        return success

    def apply_system_flat_voltage(self) -> bool:
        """Apply system-flat mirror voltages.

        Returns
        -------
        bool
            Whether the requested state was applied and verified.
        """
        try:
            _old_voltage = self.current_voltage.copy()
            self.set_reference_state("system_flat")
            self.set_modal_coefficients(np.zeros(self._n_modes))
            self._update_current_state()
            success = self._verify_current_voltage(self.system_flat_voltage)
        except Exception as e:
            print(f"Exception occurred in setting SYSTEM FLAT state:\n {e}")
            self.set_mirror_voltage(_old_voltage)
            success = False

        return success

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
        """
        try:
            _old_voltage = self.current_voltage.copy()
            self.set_reference_state(reference_state or self.optimized_reference_state)
            if not self.set_modal_coefficients(self.optimized_modal_coeffs):
                return False
            self._update_current_state()
            success = self._verify_current_voltage(self.optimized_voltage)
        except Exception as e:
            print(f"Exception occurred in setting SYSTEM FLAT state:\n {e}")
            self.set_mirror_voltage(_old_voltage)
            success = False
        return success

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
        """
        try:
            _old_voltage = self.current_voltage.copy()
            self.set_modal_coefficients(self.positions_modal_array[idx, :])
            self._update_current_state()
            success = self._verify_current_voltage(self.positions_voltage_array[idx])
        except Exception as e:
            print(f"Exception occurred in applying POSITION ARRAY idx={idx}:\n {e}")
            self.set_mirror_voltage(_old_voltage)

        return success

    def apply_wfc_voltage_file(self, wfc_path: Path) -> bool:
        """Apply actuator positions from a WFC state file.

        This method replaces the modal-coefficient reference state and should
        only be used to restore saved mirror states.

        Parameters
        ----------
        wfc_path : Path
            WFC state file to load.

        Returns
        -------
        bool
            Whether the requested state was applied.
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

    def set_mirror_voltage(self, positions: NDArray) -> bool:
        """Set mirror actuator voltages.

        Parameters
        ----------
        positions : NDArray
            1d array of actuators

        Returns
        -------
        success
            bool: whether mirror voltages where applied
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
        """Set mirror voltages from Zernike modal coefficients.

        Zernike modes are relative to system flat voltages!

        Parameters
        ----------
        amps : NDArray
            Flatten array of Zernike mode amplitudes

        Returns
        -------
        bool
            Whether the resulting actuator voltages were applied.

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

        # update modal_coef model
        self.modal_coeff.set_coefs_values(
            coef_array=amps, index_array=self._mode_indices
        )
        # Create a new haso_slope from the new modal_coefs
        haso_slopes = wkpy.HasoSlopes(
            modalcoef=self.modal_coeff,
            config_file_path=str(self._haso_config_file_path),
        )
        # Calculate the voltage delta to achieve the desired modalcoef
        deltas = self.corr_data_manager.compute_delta_command_from_delta_slopes(
            delta_slopes=haso_slopes
        )
        # New voltage relative reference voltage
        new_voltage = self._ref_voltage + np.asarray(deltas)
        success = self.set_mirror_voltage(new_voltage)

        if not success:
            # Revert to the modal_coef to the last saved state and update
            self.modal_coeff.set_coefs_values(
                coef_array=self.current_coeffs, index_array=self._mode_indices
            )
        # Update the current state
        self._update_current_state()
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

    def save_current_state(self, prefix: str = "current") -> None:
        """Save current mirror positions to disk.

        Parameters
        ----------
        prefix : str
            Filename prefix for saved mirror-state files.

        Raises
        ------
        ValueError
            If no output directory has been configured.
        """
        self._update_current_state()

        try:
            if self._output_path is None:
                raise ValueError("Cannot save current state, missing output path")
            else:
                self._output_path.mkdir(parents=True, exist_ok=True)
                # save wfc compatible file
                actuator_save_path = self._output_path / Path(
                    f"{prefix}_wfc_voltage.wcs"
                )
                if not self.simulate:
                    self.wfc.save_current_positions_to_file(str(actuator_save_path))

                # save current state and last optimized positions to disk
                metadata_path = self._output_path / Path(
                    f"{prefix}_aoMirror_state.json"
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
                with open(metadata_path, "w") as f:
                    json.dump(metadata, f)

                # Save dictionary of current coefficients where the key is the mode name
                modal_save_path = self._output_path / Path(
                    f"{prefix}_aoMirror_zernike.json"
                )
                mode_dict = self.current_zernikes

                with open(modal_save_path, "w") as f:
                    json.dump(mode_dict, f)

        except Exception as e:
            print(f"------- AOmirror -------\nFailed to save current state!\n{e}")

    def save_positions_array(self, prefix: str = "stage_position") -> None:
        """Save wfc positions array to disk.

        Parameters
        ----------
        prefix : str
            Filename prefix, by default "stage_position"
        """
        if self._output_path:
            self._output_path.mkdir(parents=True, exist_ok=True)
            positions_file_path = self._output_path / Path(f"{prefix}_voltage.json")
            positions_list = self.positions_voltage_array.tolist()
            with open(positions_file_path, "w") as f:
                json.dump(positions_list, f)

            positions_file_path = self._output_path / Path(
                f"{prefix}_mode_amplitude.json"
            )
            wfc_coeffs_list = self.positions_modal_array.tolist()
            with open(positions_file_path, "w") as f:
                json.dump(wfc_coeffs_list, f)

    def load_positions_array(self, prefix: str = "stage_position") -> None:
        """Load positions from json saved using 'save_positions_array'.

        Parameters
        ----------
        prefix : str, optional
            file name prefix, by default "stage_position"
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
    """Reshape mirror to a map.

    Reshape the 52-long vector v into 2D matrix representing the actual DM aperture.
    Corners of the matrix are set to None for plotting.

    Author: Nikita Vladimirov

    Parameters
    ----------
    v : numpy.ndarray
        Flat array containing 52 actuator voltages.

    Returns
    -------
    numpy.ndarray
        Eight-by-eight actuator map with unused corners set to NaN.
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
    """Plot the current mirror state.

    Parameters
    ----------
    cmd : NDArray
        (8,8) array of DM voltages
    title : str, default = ""
        Title of plot window
    cmap : str, default = "jet"
        Colormap to use.
    vmin : float, default = -0.25
        Colormap minimum value
    vmax : float, default = +0.25
        Colormap maximum value
    save_dir_path : Path, default = None
        Path to save DM plot
    show_fig : bool, default = False
        Show result of DM map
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
