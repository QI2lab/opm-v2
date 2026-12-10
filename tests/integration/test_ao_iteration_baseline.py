"""Measure fresh AO iteration baselines from a bleaching simulated specimen."""

import numpy as np
from tests._fixtures import ao_settings, execute_custom_event
from tests._specimen import grid_phantom

from opm_v2.engine.opm_custom_events import create_ao_optimize_event
from opm_v2.utils.ao_policy import USE_START
from opm_v2.utils.sensorless_ao import load_optimization_results


def test_bleaching_iterations_remeasure_retained_correction_and_save_baselines(
    mock_instrument,
    mock_microscope,
    opm_config_factory,
    workspace_tmp_path,
    monkeypatch,
):
    ao = ao_settings("optimize now", USE_START)
    ao.update(
        modes_to_optimize="spherical only",
        num_iterations=3,
        exposure_ms=5,
        active_channel_power=50,
    )
    controller = mock_instrument(
        opm_config_factory(
            mode="mirror", camera_shape=(16, 16), updates={"acq_config": {"AO": ao}}
        )
    )
    devices = mock_microscope(
        controller, grid_phantom([(0, 0, 0)], controller.mmc.getZPosition())
    )
    core, mirror = devices.core, devices.mirror
    core.setPosition(devices.o3, devices.focus_um)
    initial_voltage = devices.drivers.mirror.system_flat.copy()
    target = initial_voltage.copy()
    modes = [7, 14, 23]
    target[modes] += 0.005
    devices.target_voltage = target
    render = devices.render
    exposures = []
    dose = 0.0

    def bleaching_image(state):
        nonlocal dose
        image = render(state).astype(float)
        offset = devices.optics.offset_adu
        image = (offset + (image - offset) * np.exp(-0.008 * dose)).astype(np.uint16)
        dose += state.exposure_ms * float(state.powers @ state.clock.rising[:5]) / 100
        exposures.append((state, image))
        return image

    monkeypatch.setattr(devices, "render", bleaching_image)
    event = create_ao_optimize_event(
        controller.config, workspace_tmp_path, pixel_size_um=core.getPixelSizeUm()
    )
    execute_custom_event(controller.opm_engine, event)

    saved = load_optimization_results(workspace_tmp_path / "ao_results.zarr")
    baselines = saved["iteration_start_images"]
    baseline_metrics = saved["iteration_start_metrics"]
    retained = saved["optimal_coeffs"].reshape(3, 3, -1)
    scores = saved["optimal_metrics"].reshape(3, 3)
    updates = saved["update_status"].reshape(3, 3)
    np.testing.assert_array_equal(baseline_metrics, baselines.max(axis=(1, 2)))
    assert baselines.shape == (3, 16, 16)
    assert np.all(baseline_metrics[1:] < scores[:-1, -1])
    assert np.all(scores >= baseline_metrics[:, None])
    # At least one improvement would have been rejected against the preceding
    # iteration's stale best; the fresh baseline permits that correction.
    assert np.any(updates[1:] & (scores[1:] < scores[:-1, -1, None]))
    starts = np.vstack([np.zeros_like(retained[0, 0]), retained[:-1, -1]])
    previous_index = -1
    for expected, baseline in zip(starts, baselines, strict=True):
        index = next(
            i
            for i in range(previous_index + 1, len(exposures))
            if np.array_equal(exposures[i][1], baseline)
        )
        state, _ = exposures[index]
        np.testing.assert_allclose(state.coefficients, expected)
        previous_index = index
    assert all(state.clocked for state, _ in exposures)
    assert saved["all_images"].shape == (1 + 3 * 3 * 4, 16, 16)
    np.testing.assert_allclose(mirror.current_coeffs, retained[-1, -1])
    assert np.linalg.norm(mirror.current_voltage - target) < np.linalg.norm(
        initial_voltage - target
    )
    assert not devices.daq.running()
    assert (workspace_tmp_path / "ao_metrics.png").is_file()
