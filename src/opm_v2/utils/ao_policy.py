"""Choose AO initial conditions within one acquisition."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Hashable

    from numpy.typing import NDArray

    from opm_v2.hardware.AOMirror import AOMirror


import numpy as np

USE_START = "use starting correction"
PREVIOUS_AO = "previous AO result"
PREVIOUS_Z = "corresponding position in previous Z layer"
SEQUENTIAL_CORRECTIONS = [USE_START, PREVIOUS_AO, PREVIOUS_Z]


def initial_correction(mirror: AOMirror, state: str) -> tuple[NDArray, str]:
    """Copy a named mirror correction and its coefficient reference.

    Parameters
    ----------
    mirror : AOMirror
        Mirror from which the named state is obtained.
    state : str
        Named starting correction selected by the GUI.

    Returns
    -------
    tuple[NDArray, str]
        Independent coefficient array and its reference-state name.
    """
    if state == "last optimized":
        return np.array(
            mirror.optimized_modal_coeffs, copy=True
        ), mirror.optimized_reference_state
    try:
        reference = {
            "system flat": "system_flat",
            "factory flat": "factory_flat",
            "zeros": "zeros_voltage",
        }[state]
    except KeyError as exc:
        raise ValueError(f"Invalid starting mirror state: {state}") from exc
    return np.zeros_like(mirror.current_coeffs), reference


class AOCorrectionHistory:
    """Own a fixed starting correction and completed results for one acquisition."""

    def __init__(
        self, mirror: AOMirror, config: dict, *, time_major: bool = True
    ) -> None:
        """Snapshot the starting correction for one acquisition.

        Parameters
        ----------
        mirror : AOMirror
            Mirror whose starting coefficients and reference are copied.
        config : dict
            AO settings containing the starting and sequential correction policies.
        time_major : bool
            Whether all depth layers of a timepoint are completed before advancing
            time. Plane-major acquisition retains histories for other timepoints.
        """
        self.settings = {
            "starting_correction": config["starting_correction"],
            "sequential_correction": config["sequential_correction"],
        }
        self._seed, self.reference_state = initial_correction(
            mirror, self.settings["starting_correction"]
        )
        self._latest: NDArray | None = None
        self._positions: dict[tuple[int, int, Hashable], NDArray] = {}
        self._time_major = time_major

    def initializer(
        self, *, time_idx: int = 0, z_idx: int = 0, position: Hashable = 0
    ) -> dict:
        """Select a copied seed and provenance for an optimization.

        Parameters
        ----------
        time_idx, z_idx : int
            Logical timepoint and sample-depth indices.
        position : Hashable
            Stable lateral tile or coarse-grid identity.

        Returns
        -------
        dict
            Keyword arguments accepted by ``run_ao_optimization``.

        Raises
        ------
        RuntimeError
            If the preceding layer has no matching completed correction.
        """
        policy = self.settings["sequential_correction"]
        coefficients = self._seed
        source = "acquisition starting correction"
        if policy == PREVIOUS_AO and self._latest is not None:
            coefficients = self._latest
            source = PREVIOUS_AO
        elif policy == PREVIOUS_Z and z_idx > 0:
            key = (time_idx, z_idx - 1, position)
            if key not in self._positions:
                raise RuntimeError(f"Missing previous-Z AO correction for {key}")
            coefficients = self._positions[key]
            source = PREVIOUS_Z
        return {
            "starting_mirror_coefficients": coefficients.copy(),
            "starting_reference_state": self.reference_state,
            "starting_coefficients_source": source,
            "initialization_metadata": {
                **self.settings,
                "source": source,
                "reference_state": self.reference_state,
                "time_idx": time_idx,
                "z_idx": z_idx,
                "logical_position": position,
            },
        }

    def complete(
        self,
        coefficients: NDArray,
        *,
        time_idx: int = 0,
        z_idx: int = 0,
        position: Hashable = 0,
    ) -> None:
        """Record only a successfully completed optimization.

        Parameters
        ----------
        coefficients : NDArray
            Successfully applied final modal coefficients in the starting reference.
        time_idx, z_idx : int
            Logical timepoint and depth layer of the completed optimization.
        position : Hashable
            Lateral identity used to match the next depth layer.

        Raises
        ------
        ValueError
            If completed coefficients are nonfinite or have the wrong shape.
        """
        coefficients = np.asarray(coefficients)
        if coefficients.shape != self._seed.shape or not np.all(
            np.isfinite(coefficients)
        ):
            raise ValueError("Invalid completed AO coefficients")
        self._latest = coefficients.copy()
        if self.settings["sequential_correction"] == PREVIOUS_Z:
            # Plane-first timelapses revisit time indices at the next layer.
            self._positions = {
                key: value
                for key, value in self._positions.items()
                if (not self._time_major or key[0] == time_idx) and key[1] >= z_idx - 1
            }
            self._positions[(time_idx, z_idx, position)] = coefficients.copy()
