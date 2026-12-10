"""Test adaptive-optics mirror behavior with its in-memory backend."""

import importlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from tests._hardware_mocks import WaveKitDriver

from opm_v2.hardware.AOMirror import AOMirror, DM_voltage_to_map, plotDM


@pytest.mark.parametrize("invalid_voltage", [np.nan, np.inf, -np.inf, 0.99, -0.99, 1.1])
def test_invalid_voltages_never_reach_mirror(invalid_voltage: float) -> None:
    """Reject invalid voltages before hardware access or simulated state changes."""
    mirror = AOMirror(simulate=True)
    before = mirror.current_voltage.copy()
    requested = before.copy()
    requested[0] = invalid_voltage
    mirror.wfc = MagicMock()

    assert mirror.set_mirror_voltage(requested) is False

    mirror.wfc.move_to_absolute_positions.assert_not_called()
    np.testing.assert_array_equal(mirror.current_voltage, before)


@pytest.mark.parametrize("invalid_coefficient", [np.nan, np.inf, -np.inf])
def test_nonfinite_modal_coefficients_do_not_change_mirror(
    invalid_coefficient: float,
) -> None:
    """Reject nonfinite coefficients before WaveKit conversion or state mutation."""
    mirror = AOMirror(simulate=True)
    before = mirror.current_coeffs.copy()
    requested = before.copy()
    requested[0] = invalid_coefficient
    mirror.modal_coeff = MagicMock()
    mirror.set_mirror_voltage = MagicMock()

    assert mirror.set_modal_coefficients(requested) is False

    mirror.modal_coeff.set_coefs_values.assert_not_called()
    mirror.set_mirror_voltage.assert_not_called()
    np.testing.assert_array_equal(mirror.current_coeffs, before)


def test_simulated_overvoltage_preserves_accepted_coefficients() -> None:
    """Keep both coefficient and voltage state intact when a command is rejected."""
    mirror = AOMirror(simulate=True)
    accepted = np.full(mirror.current_coeffs.shape, 0.1, dtype=np.float32)
    assert mirror.set_modal_coefficients(accepted)
    before_voltage = mirror.current_voltage.copy()
    requested = accepted.copy()
    requested[0] = 100.0

    assert mirror.set_modal_coefficients(requested) is False

    np.testing.assert_array_equal(mirror.current_coeffs, accepted)
    np.testing.assert_array_equal(mirror.current_voltage, before_voltage)


def test_last_optimized_restores_the_saved_accepted_correction() -> None:
    """Use one coefficient field for saving and restoring the optimized state."""
    mirror = AOMirror(simulate=True)
    accepted = np.full(mirror.current_coeffs.shape, 0.1, dtype=np.float32)
    assert mirror.set_modal_coefficients(accepted)
    mirror.update_optimized_array()
    accepted_voltage = mirror.current_voltage.copy()
    assert mirror.apply_system_flat_voltage()

    assert mirror.apply_optimized_voltage()

    np.testing.assert_array_equal(mirror.current_coeffs, accepted)
    np.testing.assert_array_equal(mirror.optimized_modal_coeffs, accepted)
    np.testing.assert_array_equal(mirror.current_voltage, accepted_voltage)


def test_simulated_mirror_saves_controller_state_without_vendor_sdk(tmp_path):
    mirror = AOMirror(simulate=True)
    mirror.output_path = tmp_path
    coefficients = np.full(mirror.current_coeffs.shape, 0.1, dtype=np.float32)
    assert mirror.set_modal_coefficients(coefficients)
    phase = mirror.get_current_phase()
    assert phase["rms"] > 0
    assert phase["pv"] == pytest.approx(np.ptp(phase["phase"]))
    mirror.update_optimized_array()

    mirror.save_current_state("optimized")

    saved = json.loads((tmp_path / "optimized_aoMirror_state.json").read_text())
    np.testing.assert_allclose(saved["current_state"]["mode_amplitudes"], coefficients)
    np.testing.assert_allclose(
        saved["current_state"]["volt_amplitudes"], mirror.current_voltage
    )
    assert saved["optimized_state"]["reference_state"] == "system_flat"
    assert (tmp_path / "optimized_aoMirror_zernike.json").is_file()
    saved_voltage = mirror.current_voltage.copy()
    assert mirror.apply_system_flat_voltage()
    assert mirror.apply_wfc_voltage_file(tmp_path / "optimized_wfc_voltage.wcs")
    np.testing.assert_array_equal(mirror.current_voltage, saved_voltage)


def test_explicit_save_destination_does_not_replace_default(tmp_path):
    mirror = AOMirror(simulate=True)
    mirror.output_path = tmp_path / "default"
    destination = tmp_path / "acquisition"
    mirror.save_current_state("optimized", output_path=destination)
    mirror.save_positions_array("ao_position", output_path=destination)
    assert mirror.output_path == tmp_path / "default"
    assert not mirror.output_path.exists()
    assert (destination / "optimized_aoMirror_state.json").is_file()
    assert (destination / "ao_position_mode_amplitude.json").is_file()
    assert (destination / "ao_position_voltage.json").is_file()


def test_simulated_ao_mirror_preserves_position_corrections() -> None:
    """Verify saved modal corrections round-trip through mirror positions."""
    mirror = AOMirror(simulate=True, n_modes=4, n_positions=2)
    correction = np.asarray([0.1, -0.2, 0.3, -0.4], dtype=np.float32)

    mirror.set_reference_state("system_flat")
    assert mirror.set_modal_coefficients(correction) is True
    mirror.update_positions_array(1)
    saved_voltage = mirror.current_voltage.copy()

    assert AOMirror.instance() is mirror
    np.testing.assert_allclose(mirror.current_coeffs, correction)
    assert np.any(saved_voltage != mirror.system_flat_voltage)

    mirror.apply_system_flat_voltage()
    assert np.all(mirror.current_coeffs == 0)
    assert mirror.apply_positions_array(1) is True
    np.testing.assert_allclose(mirror.current_coeffs, correction)
    np.testing.assert_allclose(mirror.current_voltage, saved_voltage)


def test_deformable_mirror_arrays_are_written_with_neutral_names(
    tmp_path: Path,
) -> None:
    """Persist both voltage and modal amplitudes for a non-optimized state."""
    mirror = AOMirror(simulate=True, n_modes=4, n_positions=2)
    mirror.output_path = tmp_path
    mirror.positions_modal_array[0] = np.asarray([0.1, -0.2, 0.3, -0.4])

    mirror.save_positions_array(prefix="ao_position")

    modal_path = tmp_path / "ao_position_mode_amplitude.json"
    voltage_path = tmp_path / "ao_position_voltage.json"
    assert modal_path.is_file()
    assert voltage_path.is_file()
    np.testing.assert_allclose(
        json.loads(modal_path.read_text(encoding="utf-8"))[0],
        [0.1, -0.2, 0.3, -0.4],
    )


def test_physical_ao_mirror_disconnect_is_idempotent(physical_mirror) -> None:
    """Release the WaveKit connection only once during layered teardown."""
    mirror, _, _ = physical_mirror

    mirror.disconnect()
    mirror.disconnect()

    mirror.wfc.disconnect.assert_called_once_with()
    assert not mirror._wfc_connected


@pytest.mark.parametrize("reference", ["factory_flat", "zeros_voltage", "system_flat"])
def test_optimized_correction_restores_its_original_reference(reference):
    """Last optimized retains the baseline used when its coefficients were found."""
    mirror = AOMirror(simulate=True)
    mirror.set_reference_state(reference)
    coefficients = np.zeros_like(mirror.current_coeffs)
    coefficients[7] = 0.15
    assert mirror.set_modal_coefficients(coefficients)
    mirror.update_optimized_array()
    assert mirror.apply_system_flat_voltage()
    assert mirror.apply_optimized_voltage()
    assert mirror._reference_state == reference
    np.testing.assert_allclose(mirror.current_coeffs, coefficients)


def test_position_count_and_saved_arrays_round_trip(tmp_path):
    mirror = AOMirror(simulate=True, n_modes=4)
    mirror.n_positions = 0
    assert mirror.n_positions == 1
    mirror.n_positions = 3
    assert mirror.positions_modal_array.shape == (3, 4)
    assert mirror.positions_voltage_array.shape == (3, mirror.n_actuators)
    mirror.set_modal_coefficients([0.1, 0.2, -0.1, -0.2])
    mirror.update_positions_array(2)
    np.testing.assert_allclose(
        mirror.deltas, mirror.current_voltage - mirror.system_flat_voltage
    )
    voltages = mirror.positions_voltage_array.copy()
    coefficients = mirror.positions_modal_array.copy()
    mirror.output_path = tmp_path
    mirror.save_positions_array()
    mirror.n_positions = 3
    mirror.load_positions_array()
    np.testing.assert_array_equal(mirror.positions_voltage_array, voltages)
    np.testing.assert_array_equal(mirror.positions_modal_array, coefficients)


@pytest.mark.parametrize("failure", ["missing coefficients", "wrong shape"])
def test_invalid_saved_position_data_does_not_replace_live_arrays(tmp_path, failure):
    mirror = AOMirror(simulate=True, n_modes=4)
    mirror.n_positions = 3
    assert mirror.set_modal_coefficients([0.1, 0.2, -0.1, -0.2])
    mirror.update_positions_array(2)
    before = mirror.positions_voltage_array.copy(), mirror.positions_modal_array.copy()
    mirror.output_path = tmp_path
    (tmp_path / "stage_position_voltage.json").write_text(
        json.dumps(np.full((2, mirror.n_actuators), 0.1).tolist())
    )
    if failure == "wrong shape":
        (tmp_path / "stage_position_mode_amplitude.json").write_text(
            json.dumps([[0, 0, 0, 0]])
        )
    error = FileNotFoundError if failure == "missing coefficients" else ValueError
    with pytest.raises(error):
        mirror.load_positions_array()
    np.testing.assert_array_equal(mirror.positions_voltage_array, before[0])
    np.testing.assert_array_equal(mirror.positions_modal_array, before[1])


def test_failed_position_restore_returns_false_and_keeps_voltage():
    mirror = AOMirror(simulate=True)
    before = mirror.current_voltage.copy()
    assert mirror.apply_positions_array(100) is False
    np.testing.assert_array_equal(mirror.current_voltage, before)


@pytest.fixture
def physical_mirror(monkeypatch, tmp_path):
    module = importlib.import_module("opm_v2.hardware.AOMirror")
    driver = WaveKitDriver()
    monkeypatch.setattr(module, "wkpy", driver)
    mirror = AOMirror(
        wfc_config_file_path=tmp_path / "mirror.dat",
        haso_config_file_path=tmp_path / "sensor.dat",
        interaction_matrix_file_path=tmp_path / "interaction.aoc",
        n_modes=4,
    )
    mirror.wfc.move_to_absolute_positions.reset_mock()
    driver.HasoSlopes.reset_mock()
    try:
        yield mirror, driver, module
    finally:
        mirror.disconnect()


@pytest.mark.parametrize("failure", ["SDK exception", "ignored command"])
def test_physical_modal_conversion_applies_and_verifies_device_readback(
    physical_mirror, failure
):
    mirror, state, module = physical_mirror
    assert mirror.set_modal_coefficients([0.1, -0.2, 0.3, -0.4])
    np.testing.assert_allclose(mirror.current_coeffs, state.coefficients)
    np.testing.assert_allclose(mirror.current_voltage, state.voltage)
    mirror.wfc.move_to_absolute_positions.assert_called_once()
    module.wkpy.HasoSlopes.assert_called_once_with(
        modalcoef=mirror.modal_coeff,
        config_file_path=str(mirror._haso_config_file_path),
    )
    before = state.coefficients.copy()
    voltage = state.voltage.copy()
    mirror.wfc.move_to_absolute_positions.side_effect = (
        OSError("USB disconnected") if failure == "SDK exception" else lambda _: None
    )
    assert mirror.set_modal_coefficients([0.5] * 4) is False
    np.testing.assert_array_equal(mirror.current_coeffs, before)
    np.testing.assert_array_equal(state.coefficients, before)
    np.testing.assert_array_equal(state.voltage, voltage)


def test_physical_mode_labels_and_position_arrays_match_configured_count(
    physical_mirror,
):
    mirror, _, module = physical_mirror
    mirror.n_positions = 3
    assert mirror.mode_names == list(module.ZERNIKE_MODE_NAMES[:4])
    assert mirror.positions_modal_array.shape == (3, 4)
    assert mirror.set_modal_coefficients([0.1, 0.2, 0.3, 0.4])
    mirror.update_positions_array(2)
    np.testing.assert_array_equal(
        mirror.positions_modal_array[2], mirror.current_coeffs
    )
    assert list(mirror.current_zernikes) == mirror.mode_names


def test_voltage_file_and_phase_use_vendor_results(physical_mirror, tmp_path):
    mirror, _state, module = physical_mirror
    saved_voltage = np.full(mirror.n_actuators, 0.05, dtype=np.float32)
    mirror.wfc.get_positions_from_file.return_value = saved_voltage
    assert mirror.apply_wfc_voltage_file(tmp_path / "state.txt") is False
    mirror.wfc.get_positions_from_file.assert_not_called()
    assert mirror.apply_wfc_voltage_file(tmp_path / "state.wcs")
    np.testing.assert_array_equal(mirror.current_voltage, saved_voltage)
    np.testing.assert_array_equal(mirror.current_coeffs, np.zeros(4))
    phase = MagicMock()
    phase.get_statistics.return_value = (0.1, 0.4, 0.3, -0.1)
    data = np.arange(9).reshape(3, 3)
    phase.get_data.return_value = (data, None)
    module.wkpy.Phase = MagicMock(return_value=phase)
    result = mirror.get_current_phase()
    assert {k: v for k, v in result.items() if k != "phase"} == {
        "rms": 0.1,
        "pv": 0.4,
        "max": 0.3,
        "min": -0.1,
    }
    np.testing.assert_array_equal(result["phase"], data)
    module.wkpy.Phase.assert_called_once_with(
        modalcoef=mirror.modal_coeff, filter_=[False] * 5
    )


@pytest.mark.parametrize("failure", ["file", "voltage", "partial move"])
def test_failed_voltage_file_preserves_the_previous_correction(
    physical_mirror, tmp_path, failure
):
    mirror, driver, _ = physical_mirror
    assert mirror.set_modal_coefficients([0.2] * 4)
    coefficients = driver.coefficients.copy()
    voltage = driver.voltage.copy()
    read_file = mirror.wfc.get_positions_from_file
    if failure == "file":
        read_file.side_effect = OSError("voltage file unreadable")
    elif failure == "voltage":
        read_file.return_value = np.full(mirror.n_actuators, 1.1)
    else:
        read_file.return_value = np.full(mirror.n_actuators, 0.05)
        move = mirror.wfc.move_to_absolute_positions

        def partial_move(requested):
            driver.set_voltage((voltage + requested) / 2)
            move.side_effect = driver.set_voltage

        move.side_effect = partial_move
    assert not mirror.apply_wfc_voltage_file(tmp_path / "state.wcs")
    np.testing.assert_array_equal(driver.voltage, voltage)
    np.testing.assert_array_equal(driver.coefficients, coefficients)
    np.testing.assert_array_equal(mirror.current_voltage, voltage)
    np.testing.assert_array_equal(mirror.current_coeffs, coefficients)


def test_actuator_map_and_plot_preserve_all_positions_and_close_figure(tmp_path):
    import matplotlib.pyplot as plt

    voltages = np.arange(52) / 100
    mapped = DM_voltage_to_map(voltages)
    assert mapped.shape == (8, 8) and np.isnan(mapped).sum() == 12
    np.testing.assert_array_equal(mapped.T[np.isfinite(mapped.T)], voltages)
    before = plt.get_fignums()
    try:
        plotDM(voltages, save_dir_path=tmp_path)
        assert (tmp_path / "mirror_positions.png").stat().st_size > 0
        assert plt.get_fignums() == before
    finally:
        for figure in set(plt.get_fignums()) - set(before):
            plt.close(figure)


@pytest.mark.parametrize("flat_file", [None, "flat.wcs"])
def test_physical_mirror_initialization_and_state_save_use_the_sdk(
    monkeypatch, tmp_path, flat_file
):
    module = importlib.import_module("opm_v2.hardware.AOMirror")
    driver = WaveKitDriver()
    monkeypatch.setattr(module, "wkpy", driver)
    mirror = AOMirror(
        wfc_config_file_path=tmp_path / "mirror.dat",
        haso_config_file_path=tmp_path / "sensor.dat",
        interaction_matrix_file_path=tmp_path / "interaction.aoc",
        system_flat_file_path=tmp_path / flat_file if flat_file else None,
        output_path=tmp_path,
        n_positions=2,
        wait_after_move=True,
        mirror_settle_ms=0,
    )
    assert AOMirror.instance() is mirror
    assert mirror._wfc_connected and mirror._driver is driver
    np.testing.assert_allclose(mirror.current_voltage, 0.1 if flat_file else 0)
    assert len(mirror.mode_names) == 32
    driver.CorrDataManager.return_value.compute_command_matrix.assert_called_once()
    assert mirror.set_modal_coefficients(np.full(32, 0.2))
    mirror.save_current_state("physical")
    driver.WavefrontCorrector.return_value.save_current_positions_to_file.assert_called_once_with(
        str(tmp_path / "physical_wfc_voltage.wcs")
    )
    state = json.loads((tmp_path / "physical_aoMirror_state.json").read_text())
    np.testing.assert_allclose(state["current_state"]["mode_amplitudes"], 0.2)
    mirror.disconnect()
    driver.WavefrontCorrector.return_value.disconnect.assert_called_once()


def test_mirror_sdk_failure_does_not_publish_an_incomplete_singleton(monkeypatch):
    module = importlib.import_module("opm_v2.hardware.AOMirror")
    monkeypatch.setattr(module, "wkpy", None)
    with pytest.raises(RuntimeError, match="wavekit_py is unavailable"):
        AOMirror(simulate=False)
    with pytest.raises(RuntimeError, match="initialized before instance"):
        AOMirror.instance()


def test_failed_initial_flat_disconnects_and_does_not_publish_the_mirror(
    monkeypatch, tmp_path
):
    module = importlib.import_module("opm_v2.hardware.AOMirror")
    driver = WaveKitDriver()
    driver.WavefrontCorrector.return_value.move_to_absolute_positions.side_effect = (
        OSError("USB disconnected")
    )
    monkeypatch.setattr(module, "wkpy", driver)
    with pytest.raises(RuntimeError, match="initial system-flat"):
        AOMirror(
            wfc_config_file_path=tmp_path / "mirror.dat",
            haso_config_file_path=tmp_path / "sensor.dat",
            interaction_matrix_file_path=tmp_path / "interaction.aoc",
        )
    with pytest.raises(RuntimeError, match="initialized before instance"):
        AOMirror.instance()
    driver.WavefrontCorrector.return_value.disconnect.assert_called_once()


@pytest.mark.parametrize("failure", ["matrix", "flat file"])
def test_failed_mirror_initialization_releases_the_sdk(monkeypatch, tmp_path, failure):
    module = importlib.import_module("opm_v2.hardware.AOMirror")
    driver = WaveKitDriver()
    monkeypatch.setattr(module, "wkpy", driver)
    failed_call = (
        driver.CorrDataManager.return_value.compute_command_matrix
        if failure == "matrix"
        else driver.WavefrontCorrector.return_value.get_positions_from_file
    )
    failed_call.side_effect = OSError("calibration unavailable")
    with pytest.raises(OSError, match="calibration unavailable"):
        AOMirror(
            wfc_config_file_path=tmp_path / "mirror.dat",
            haso_config_file_path=tmp_path / "sensor.dat",
            interaction_matrix_file_path=tmp_path / "interaction.aoc",
            system_flat_file_path=tmp_path / "flat.wcs",
        )
    assert not driver.connected
    with pytest.raises(RuntimeError, match="initialized before instance"):
        AOMirror.instance()
    driver.WavefrontCorrector.return_value.disconnect.assert_called_once()


def test_rejected_saved_coefficients_cannot_report_a_successful_restore():
    mirror = AOMirror(simulate=True, n_modes=4)
    before = mirror.current_voltage.copy()
    mirror.positions_modal_array[0] = [100] * 4
    assert mirror.apply_positions_array(0) is False
    np.testing.assert_array_equal(mirror.current_voltage, before)


@pytest.mark.parametrize(
    "method",
    ["apply_system_flat_voltage", "apply_factory_flat_voltage", "apply_zeros_voltage"],
)
def test_flat_restore_reports_a_rejected_device_command(physical_mirror, method):
    mirror, _, _ = physical_mirror
    mirror.wfc.move_to_absolute_positions.side_effect = OSError("USB disconnected")
    assert getattr(mirror, method)() is False


@pytest.mark.parametrize("correction", ["factory flat", "last optimized"])
@pytest.mark.parametrize(
    "failure", ["ignored command", "partial command", "conversion"]
)
def test_failed_reference_change_retains_reapplicable_correction(
    physical_mirror, correction, failure
):
    """A rejected correction must not reinterpret the previous modal amplitudes."""
    mirror, driver, _ = physical_mirror
    assert mirror.apply_factory_flat_voltage()
    assert mirror.set_modal_coefficients([0.4] * 4)
    mirror.update_optimized_array()
    assert mirror.apply_system_flat_voltage()
    assert mirror.set_modal_coefficients([0.2] * 4)
    accepted = driver.voltage.copy()
    coefficients = mirror.current_coeffs.copy()
    reference = mirror._reference_state
    reference_voltage = mirror._ref_voltage.copy()
    move = mirror.wfc.move_to_absolute_positions
    conversion = mirror.corr_data_manager.compute_delta_command_from_delta_slopes

    if failure == "conversion":
        conversion.side_effect = OSError("WaveKit conversion failed")
    else:

        def issue_once(voltage):
            move.side_effect = driver.set_voltage
            if failure == "partial command":
                driver.set_voltage((accepted + voltage) / 2)

        move.side_effect = issue_once

    assert mirror.apply_correction(correction) is False
    assert mirror._reference_state == reference
    np.testing.assert_array_equal(mirror._ref_voltage, reference_voltage)
    np.testing.assert_array_equal(mirror.current_coeffs, coefficients)
    np.testing.assert_array_equal(driver.coefficients, coefficients)
    np.testing.assert_array_equal(driver.voltage, accepted)

    conversion.side_effect = driver.modal_voltages
    move.side_effect = driver.set_voltage
    assert mirror.set_modal_coefficients(mirror.current_coeffs.copy())
    np.testing.assert_array_equal(driver.voltage, accepted)


@pytest.mark.parametrize("saved", ["optimized", "position"])
def test_inconsistent_saved_correction_restores_previous_state(physical_mirror, saved):
    """Do not retain a command that disagrees with its saved actuator voltages."""
    mirror, driver, _ = physical_mirror
    assert mirror.set_modal_coefficients([0.8] * 4)
    mirror.update_optimized_array()
    mirror.update_positions_array(0)
    if saved == "optimized":
        mirror.optimized_voltage[:] += 0.05
        apply = mirror.apply_optimized_voltage
    else:
        mirror.positions_voltage_array[0] += 0.05
        apply = mirror.apply_positions_array
    assert mirror.set_modal_coefficients([0.2] * 4)
    coefficients = mirror.current_coeffs.copy()
    voltage = driver.voltage.copy()

    assert apply() is False

    np.testing.assert_array_equal(mirror.current_coeffs, coefficients)
    np.testing.assert_array_equal(driver.coefficients, coefficients)
    np.testing.assert_array_equal(driver.voltage, voltage)


def test_unverified_rollback_is_reported(physical_mirror):
    """Do not claim the previous correction was restored when the mirror is stuck."""
    mirror, driver, _ = physical_mirror
    assert mirror.set_modal_coefficients([0.2] * 4)
    coefficients = mirror.current_coeffs.copy()
    voltage = driver.voltage.copy()
    move = mirror.wfc.move_to_absolute_positions

    def stuck_after_partial_move(requested):
        driver.set_voltage((voltage + requested) / 2)
        move.side_effect = lambda _: None

    move.side_effect = stuck_after_partial_move
    with pytest.raises(
        RuntimeError, match="Failed to restore previous mirror correction"
    ):
        mirror.apply_factory_flat_voltage()
    assert mirror._reference_state == "system_flat"
    np.testing.assert_array_equal(mirror.current_coeffs, coefficients)
    np.testing.assert_array_equal(mirror.current_voltage, driver.voltage)
    assert not np.array_equal(driver.voltage, voltage)
