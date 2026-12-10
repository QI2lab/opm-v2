"""Exercise calibration entry points through simulated WaveKit device I/O."""

import importlib
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
import tifffile
from scripts import push_pull
from tests._hardware_mocks import WaveKitDriver
from tests._wavefront_sensor import WavefrontSensorDriver

from opm_v2.hardware.AOMirror import AOMirror
from opm_v2.hardware.wfc_setup_scripts import (
    generate_interaction_matrix,
    keep_mirror_flat,
    wfs_closed_loop_correction,
)
from opm_v2.utils.script_io import save_json


@pytest.fixture
def calibration_config(workspace_tmp_path):
    paths = {
        "wfc_config_path": str(workspace_tmp_path / "mirror.dat"),
        "haso_config_path": str(workspace_tmp_path / "sensor.dat"),
        "wfc_correction_path": str(
            workspace_tmp_path / "measured_interaction_matrix.aoc"
        ),
        "wfc_flat_path": str(workspace_tmp_path / "flat.wcs"),
    }
    return save_json({"AOMirror": paths}, workspace_tmp_path / "mirror.json")


@pytest.mark.parametrize(
    "module_name",
    [
        "test_flat_pos",
        "wfc_setup_scripts.keep_mirror_flat",
        "wfc_setup_scripts.generate_interaction_matrix",
        "wfc_setup_scripts.wfs_closed_loop_correction",
    ],
)
def test_calibration_modules_import_without_the_vendor_sdk(module_name):
    module = importlib.import_module(f"opm_v2.hardware.{module_name}")
    assert callable(importlib.reload(module).main)


def test_factory_flat_diagnostic_uses_the_shared_modal_model(
    monkeypatch, calibration_config, capsys
):
    from opm_v2.hardware.test_flat_pos import main

    driver = WaveKitDriver()
    monkeypatch.setitem(sys.modules, "wavekit_py", driver)
    main(["--config", str(calibration_config)])
    np.testing.assert_allclose(driver.voltage, 0.2)
    np.testing.assert_allclose(driver.coefficients, 0.1)
    assert driver.tilt_filtering
    assert "Factory-flat readback: True" in capsys.readouterr().out
    assert not driver.connected
    driver.WavefrontCorrector.return_value.move_to_absolute_positions.assert_called_once()
    driver.CorrDataManager.return_value.compute_delta_command_from_delta_slopes.assert_called_once()


@pytest.mark.parametrize("interrupt", [False, True])
def test_hold_system_flat_while_connected(monkeypatch, calibration_config, interrupt):
    driver = WaveKitDriver()
    monkeypatch.setitem(sys.modules, "wavekit_py", driver)
    responses = iter(["continue", "exit"])

    def input_response(_):
        np.testing.assert_allclose(driver.get_voltage(), 0.1)
        if interrupt:
            raise KeyboardInterrupt
        return next(responses)

    monkeypatch.setattr("builtins.input", input_response)
    keep_mirror_flat.main(["--config", str(calibration_config)])
    assert not driver.connected
    driver.WavefrontCorrector.return_value.move_to_absolute_positions.assert_called_once()
    with pytest.raises(RuntimeError, match="initialized before instance"):
        AOMirror.instance()


@pytest.mark.parametrize("simulate_cli", [False, True], ids=["sdk", "demo"])
def test_push_pull_cli_moves_real_simulated_actuators(
    monkeypatch, capsys, simulate_cli
):
    driver = WavefrontSensorDriver(actuator_count=4)
    driver.invalid_actuators.add(1)
    if simulate_cli:
        monkeypatch.setattr(
            "opm_v2.simulation.wavekit.WaveKitDriver",
            MagicMock(return_value=driver),
        )
        args = ["--simulate-actuators", "4"]
    else:
        monkeypatch.setitem(sys.modules, "wavekit_py", driver)
        args = ["--wfs-config", "sensor.dat", "--wfc-config", "mirror.dat"]
    assert push_pull.main([*args, "--amplitude", "0.25", "--settle-seconds", "0"]) == 0
    assert "Calibrated 3 actuators" in capsys.readouterr().out
    expected = [np.zeros(4)]
    for actuator in (0, 2, 3):
        command = np.eye(4)[actuator] * 0.25
        expected.extend((command, -command))
    moves = driver.WavefrontCorrector.return_value.move_to_absolute_positions
    np.testing.assert_array_equal(
        [call.args[0] for call in moves.call_args_list], expected
    )
    np.testing.assert_array_equal(driver.voltage, expected[-1])
    assert not driver.connected


@pytest.mark.parametrize("amplitude,settle", [(0, 0), (float("nan"), 0), (0.5, -1)])
def test_invalid_calibration_parameters_do_not_connect(amplitude, settle):
    driver = WaveKitDriver()
    with pytest.raises(ValueError):
        push_pull.run_hardware_calibration(
            None, None, amplitude=amplitude, settle_seconds=settle, driver=driver
        )
    driver.WavefrontCorrector.assert_not_called()


def test_push_pull_requires_the_vendor_or_demo_backend():
    with pytest.raises(SystemExit, match="required for hardware use"):
        push_pull.main([])
    with pytest.raises(RuntimeError, match="wavekit_py is required"):
        push_pull.main(["--wfc-config", "mirror.dat", "--wfs-config", "sensor.dat"])


@pytest.mark.parametrize(
    "invalid", [None, 7], ids=["all-actuators", "invalid-actuator"]
)
def test_interaction_matrix_is_calculated_from_measured_raw_images(
    calibration_config, workspace_tmp_path, monkeypatch, invalid, ndv_viewers
):
    driver = WavefrontSensorDriver()
    if invalid is not None:
        driver.invalid_actuators.add(invalid)
    monkeypatch.setitem(sys.modules, "wavekit_py", driver)
    prefix = workspace_tmp_path / "measured"
    args = [str(prefix), "--config", str(calibration_config)]
    if invalid is None:
        args.append("--show")
    generate_interaction_matrix.main(args)
    matrix = np.load(prefix.with_name("measured_interaction_matrix.aoc"))
    data = tifffile.imread(prefix.with_name("measured_interaction_images.tiff"))
    expected = driver.influence.copy()
    valid = [i for i in range(driver.voltage.size) if i != invalid]
    if invalid is not None:
        expected[:, invalid] = 0
    np.testing.assert_allclose(matrix, expected, atol=1e-4)
    assert data.dtype == np.uint16
    assert data.shape == (2 * len(valid), 2, driver.influence.shape[0])
    if invalid is None:
        (viewer,) = ndv_viewers
        np.testing.assert_array_equal(viewer.data, data)
        assert viewer.display_model.channel_mode.value == "grayscale"
    slopes = (data[:, 1].astype(float) - data[:, 0]) / 20000
    assert np.allclose(slopes[::2], driver.aberration + 0.5 * expected[:, valid].T)
    assert np.allclose(slopes[1::2], driver.aberration - 0.5 * expected[:, valid].T)
    assert not driver.connected and not driver.camera.connected


@pytest.mark.parametrize("failure", ["sensor", "invalid-actuators"])
def test_failed_interaction_measurement_releases_both_devices(
    calibration_config, workspace_tmp_path, monkeypatch, failure
):
    driver = WavefrontSensorDriver()
    if failure == "sensor":
        driver.Camera.return_value.snap_raw_image.side_effect = OSError("sensor failed")
        error, message = OSError, "sensor failed"
    else:
        driver.invalid_actuators.update(range(driver.voltage.size))
        error, message = RuntimeError, "No valid mirror actuators"
    monkeypatch.setitem(sys.modules, "wavekit_py", driver)
    prefix = workspace_tmp_path / "failed"
    with pytest.raises(error, match=message):
        generate_interaction_matrix.main(
            [str(prefix), "--config", str(calibration_config)]
        )
    assert not driver.connected and not driver.camera.connected
    assert not prefix.with_name("failed_interaction_matrix.aoc").exists()


@pytest.mark.parametrize(
    "saved", [False, True], ids=["zero-reference", "saved-reference"]
)
@pytest.mark.parametrize("iterations", ["finite", "console", "interrupt"])
def test_closed_loop_keeps_initial_measured_state_without_improvement(
    calibration_config, workspace_tmp_path, monkeypatch, saved, iterations
):
    driver = WavefrontSensorDriver()
    monkeypatch.setitem(sys.modules, "wavekit_py", driver)
    output = workspace_tmp_path / "correction.wcs"
    start = np.full(driver.voltage.size, 0.125 if saved else 0.0)
    if saved:
        np.savetxt(output, start, header="Simulated AO mirror")
    args = [str(output), "--config", str(calibration_config)]
    if iterations == "finite":
        args.extend(["--iterations", "2"])
    elif iterations == "console":
        import msvcrt

        monkeypatch.setattr(msvcrt, "kbhit", MagicMock(side_effect=[False, True]))
    else:
        snap = driver.Camera.return_value.snap_raw_image
        original = driver.camera.snap_raw_image
        captures = 0

        def interrupt():
            nonlocal captures
            captures += 1
            if captures > 1:
                raise KeyboardInterrupt
            return original()

        snap.side_effect = interrupt
        args.extend(["--iterations", "2"])
    wfs_closed_loop_correction.main(args)
    np.testing.assert_allclose(np.loadtxt(output), start)
    np.testing.assert_allclose(driver.voltage, start)
    assert not driver.connected and not driver.camera.connected
    assert (
        driver.WavefrontCorrector.return_value.move_to_relative_positions.call_count
        == (0 if iterations == "interrupt" else 2)
    )


def test_measured_calibration_corrects_drift_and_restores_best_measured_wavefront(
    calibration_config, workspace_tmp_path, monkeypatch
):
    prefix = workspace_tmp_path / "measured"
    monkeypatch.setitem(sys.modules, "wavekit_py", WavefrontSensorDriver())
    generate_interaction_matrix.main([str(prefix), "--config", str(calibration_config)])
    driver = WavefrontSensorDriver()
    # Drift after the reference exposure is the actual optical disturbance
    # that the closed loop must measure and correct.
    drift = np.zeros_like(driver.aberration)
    drift[3:] = np.linspace(-0.25, 0.25, len(drift) - 3)
    captures = 0

    def snap():
        nonlocal captures
        captures += 1
        if captures == 2:
            driver.aberration += drift
        return driver.camera.snap_raw_image()

    driver.Camera.return_value.snap_raw_image.side_effect = snap
    monkeypatch.setitem(sys.modules, "wavekit_py", driver)
    output = workspace_tmp_path / "correction.wcs"
    wfs_closed_loop_correction.main(
        [str(output), "--config", str(calibration_config), "--iterations", "4"]
    )
    assert captures == 5
    assert np.linalg.norm(driver.voltage) > 0
    # The fourth measurement sees three corrections. The last unmeasured
    # actuator command must not be mistaken for the best measured state.
    residual = drift + driver.influence @ driver.voltage
    np.testing.assert_allclose(residual, drift * 0.2**3, atol=2e-4)
    np.testing.assert_allclose(np.loadtxt(output), driver.voltage)
    assert not driver.connected and not driver.camera.connected
