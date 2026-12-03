"""Exercise iteration resets through the real AO loop with bleaching camera I/O."""

from types import SimpleNamespace

import numpy as np
import zarr

from opm_v2.utils import sensorless_ao


def test_bleaching_iterations_remeasure_retained_correction_and_save_baselines(
    demo_core, simulated_acquisition_hardware, workspace_tmp_path, monkeypatch
):
    mirror = simulated_acquisition_hardware.mirror
    daq = simulated_acquisition_hardware.daq
    measurements = []
    modes = [7, 14, 23]
    # Three spherical modes, each with three probes and a measured candidate,
    # plus one baseline image per round. Light output falls between rounds.
    exposures_per_round = 1 + len(modes) * (3 + 1)

    def snap():
        assert daq.running()
        round_index = len(measurements) // exposures_per_round
        voltage = mirror.current_voltage.copy()
        amplitudes = (voltage - mirror.system_flat_voltage)[:32] / 0.01
        intensity = 1000 * (1 + amplitudes[modes].sum()) * 0.4**round_index
        measurements.append((voltage, intensity))
        return np.full((16, 16), intensity, dtype=np.float64)

    monkeypatch.setattr(demo_core, "snap", snap)
    monkeypatch.setattr(
        sensorless_ao, "CMMCorePlus", SimpleNamespace(instance=lambda: demo_core)
    )
    monkeypatch.setattr(
        sensorless_ao,
        "time",
        SimpleNamespace(time=sensorless_ao.time.time, sleep=lambda _: None),
    )

    assert sensorless_ao.run_ao_optimization(
        exposure_ms=5,
        channel_states=[True, False, False, False, False],
        metric_to_use="brightness",
        daq_mode="2d",
        num_iterations=3,
        num_mode_samples=3,
        modes_to_optimize="spherical only",
        starting_coef_delta=0.2,
        coef_delta_scale=0.5,
        starting_mirror_coefficients=np.zeros(32),
        mode_acceptance="optimal",
        num_averaged_frames=1,
        save_dir_path=workspace_tmp_path,
        verbose=False,
    )

    results_path = workspace_tmp_path / "ao_results.zarr"
    saved = zarr.open_group(str(results_path), mode="r")
    np.testing.assert_allclose(saved["iteration_start_metrics"][:], [1000, 640, 304])
    np.testing.assert_allclose(
        saved["optimal_metrics"][:].reshape(3, 3)[:, -1], [1600, 760, 328]
    )
    assert saved["update_status"][:].all()
    assert saved["iteration_start_images"].shape == (3, 16, 16)
    np.testing.assert_allclose(
        saved["iteration_start_images"][:, 0, 0], [1000, 640, 304]
    )
    assert saved["all_images"].shape == (1 + 3 * 3 * 4, 16, 16)
    assert len(measurements) == exposures_per_round * 3
    for iteration, expected_amplitude in enumerate((0, 0.2, 0.3)):
        voltages, _ = measurements[iteration * exposures_per_round]
        np.testing.assert_allclose(
            voltages[modes], expected_amplitude * 0.01, atol=1e-8
        )
    expected = np.zeros(32)
    expected[modes] = 0.35
    np.testing.assert_allclose(mirror.current_coeffs, expected, atol=1e-7)
    assert not daq.running()
    assert (workspace_tmp_path / "ao_metrics.png").is_file()
    loaded = sensorless_ao.load_optimization_results(results_path)
    np.testing.assert_array_equal(
        loaded["iteration_start_images"], saved["iteration_start_images"][:]
    )
    np.testing.assert_array_equal(
        loaded["iteration_start_metrics"], saved["iteration_start_metrics"][:]
    )
