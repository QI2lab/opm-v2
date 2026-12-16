"""Integrate sensorless AO with real device commands and simulated optics."""

import json
from unittest.mock import DEFAULT, MagicMock

import numpy as np
import pytest
from tests._fixtures import ao_settings, measure_ao_grid
from tests._specimen import grid_phantom, set_grid_aberration

from opm_v2.engine.opm_custom_events import create_ao_grid_event
from opm_v2.hardware.camera import INTERNAL_TRIGGER_PROPERTIES
from opm_v2.hardware.confocal import (
    DELAY,
    KIND,
    LINE,
    PERIOD,
    SOURCE,
    confocal_readout,
    plan_confocal,
)
from opm_v2.utils import sensorless_ao
from opm_v2.utils.ao_policy import PREVIOUS_AO, PREVIOUS_Z, USE_START
from opm_v2.utils.position_tools import plan_ao_grid, tile_footprints_um


@pytest.fixture
def projection_microscope(mock_instrument, mock_microscope, opm_config_factory):
    """Arm the real projection waveform and a native demo camera."""
    controller = mock_instrument(
        opm_config_factory(mode="projection", camera_shape=(32, 16))
    )
    devices = mock_microscope(controller)
    core, daq = devices.core, devices.daq
    x, y = map(int, devices.spot_center)
    core.setROI(x - 16, y - 8, 32, 16)
    core.setExposure(10)
    core.setProperty(*devices.laser_keys[1], 25)
    daq.set_acquisition_params(
        scan_type="projection",
        channel_states=[False, True, False, False, False],
        image_mirror_range_um=8,
        exposure_ms=10,
    )
    daq.prepare_waveforms()
    daq.start_waveform_playback()
    yield devices
    devices.drivers.daq.failure = None


@pytest.mark.parametrize("bad_line", [False, True], ids=["quantized", "invalid-line"])
def test_confocal_readback_and_restore(
    projection_microscope, opm_config_factory, monkeypatch, bad_line
):
    devices = projection_microscope
    core, daq = devices.core, devices.daq
    config = opm_config_factory(mode="projection", camera_shape=(32, 16))
    plan = plan_confocal(config, 16, core.getPixelSizeUm(), 10, ao=True)
    original = core.getROI(), core.getExposure()
    write = core.setProperty

    def quantize(camera, prop, value):
        if prop == LINE and bad_line:
            value = float(value) + 1
        if prop == PERIOD:
            value = np.floor(float(value) * 1000) / 1000
        write(camera, prop, value)

    monkeypatch.setattr(core, "setProperty", quantize)
    readout = confocal_readout(core, daq, plan)
    if bad_line:
        with pytest.raises(RuntimeError, match="line interval"), readout:
            pytest.fail("Unverified camera timing was accepted")
    else:
        with readout as actual:
            assert actual.gate_ms == np.floor(plan.gate_ms * 1000) / 1000
            assert actual.exposure_ms == core.getExposure()
            assert core.getProperty(devices.camera, SOURCE) == "VSYNC"
            assert not daq.running()
    assert (core.getROI(), core.getExposure()) == original
    assert core.getProperty(devices.camera, "SENSOR MODE") == "AREA"
    assert core.getProperty(devices.camera, KIND) == "EXPOSURE"
    assert core.getProperty(devices.camera, SOURCE) == "READOUT END"
    assert float(core.getProperty(devices.camera, DELAY)) == 0
    assert not daq.running()


def _fail_snaps(monkeypatch, devices, *outcomes):
    """Inject adapter errors; DEFAULT performs the real optical exposure."""
    core = devices.core
    snap = MagicMock(wraps=core._do_snap_image, side_effect=outcomes)
    monkeypatch.setattr(core, "_do_snap_image", snap)
    return snap


def test_stop_interrupts_averaged_measurement(projection_microscope):
    devices = projection_microscope
    with pytest.raises(sensorless_ao.AOCancelled):
        sensorless_ao.acquire_metric_image(
            devices.core,
            "brightness",
            50,
            devices.daq,
            stop_requested=lambda: len(devices.measurements) >= 3,
        )
    assert len(devices.measurements) == 3
    assert all(state.clocked for state in devices.measurements)


def test_ao_snap_recovery_preserves_projection_waveform(
    projection_microscope, monkeypatch
):
    """Recover a failed camera snap without replacing projection with a 2D scan."""
    devices = projection_microscope
    core, daq, driver = devices.core, devices.daq, devices.drivers.daq
    core.setProperty(devices.camera, "Trigger", "START")
    core.setProperty(devices.camera, "TriggerPolarity", "NEGATIVE")
    core.setProperty(devices.camera, "TRIGGER SOURCE", "EXTERNAL")
    core.startSequenceAcquisition(1000, 10, True)
    assert core.isSequenceRunning()
    snap = _fail_snaps(
        monkeypatch, devices, RuntimeError("camera disconnected"), DEFAULT
    )
    tasks = list(driver.tasks)
    waveform = daq.analog_waveform.copy()
    first_command = len(devices.commands)

    image = sensorless_ao._snap_ao_image(core, daq)

    assert image.max() > 100 and snap.call_count == 2
    assert not core.isSequenceRunning()
    assert devices.commands[first_command:] == [
        (devices.camera, prop, value) for prop, value in INTERNAL_TRIGGER_PROPERTIES
    ]
    assert driver.tasks == tasks
    assert daq.running() and daq.programmed()
    (state,) = devices.measurements
    assert state.clocked
    np.testing.assert_array_equal(state.clock.galvos, waveform[:-1])
    assert daq.scan_type == "projection"


def test_ao_snap_recovery_rebuilds_invalid_projection_tasks(
    projection_microscope, monkeypatch
):
    devices = projection_microscope
    daq, driver = devices.daq, devices.drivers.daq
    snap = _fail_snaps(
        monkeypatch, devices, RuntimeError("camera disconnected"), DEFAULT
    )
    old_tasks = list(driver.tasks)
    waveform = daq.analog_waveform.copy()
    driver.failure = ("TaskDI", "StopTask")

    image = sensorless_ao._snap_ao_image(devices.core, daq)

    assert image.max() > 100 and snap.call_count == 2
    assert all(task.cleared for task in old_tasks)
    assert len(driver.tasks) > len(old_tasks)
    assert daq.running() and daq.programmed()
    (state,) = devices.measurements
    np.testing.assert_array_equal(state.clock.galvos, waveform[:-1])
    assert daq.scan_type == "projection"


def test_ao_snap_propagates_after_one_failed_recovery(
    projection_microscope, monkeypatch
):
    devices = projection_microscope
    driver = devices.drivers.daq
    snap = _fail_snaps(
        monkeypatch, devices, RuntimeError("first"), RuntimeError("second")
    )
    starts = driver.commands.count(("TaskDI", "StartTask"))
    with pytest.raises(RuntimeError, match="after one recovery attempt"):
        sensorless_ao._snap_ao_image(devices.core, devices.daq)
    assert snap.call_count == 2 and not devices.measurements
    assert driver.commands.count(("TaskDI", "StartTask")) == starts + 1


@pytest.mark.parametrize(
    "failure", [("TaskDO", "WriteDigitalLines"), ("TaskDO", "StartTask")]
)
def test_ao_snap_does_not_retry_after_failed_daq_rearm(
    projection_microscope, monkeypatch, failure
):
    devices = projection_microscope
    daq, driver = devices.daq, devices.drivers.daq
    snap = _fail_snaps(
        monkeypatch, devices, RuntimeError("camera disconnected"), DEFAULT
    )
    daq.clear_tasks()
    driver.failure = failure
    with pytest.raises(RuntimeError, match=r"Could not (program|start) DAQ") as error:
        sensorless_ao._snap_ao_image(devices.core, daq)
    assert isinstance(error.value.__cause__, driver.DAQmxFunctions.InvalidTaskError)
    assert snap.call_count == 1 and not devices.measurements
    assert not daq.running() and not daq.programmed()


def test_ao_grid_passes_gui_integer_counts(opm_config_factory):
    config = opm_config_factory(
        mode="projection",
        updates={
            "acq_config": {"AO": {"num_scan_positions": 2, "num_tile_positions": 3}}
        },
    )
    ao = create_ao_grid_event(
        config, pixel_size_um=config["OPM"]["pixel_size_um"]
    ).action.data["AO"]
    assert ao["num_scan_positions"] == 2 and type(ao["num_scan_positions"]) is int
    assert ao["num_tile_positions"] == 3 and type(ao["num_tile_positions"]) is int


@pytest.mark.parametrize(
    "z_slope_x,z_slope_y",
    [(0, 0), (0.1, 0.1), (0.3, -0.2)],
    ids=["flat", "positive-xy-tilt", "mixed-xy-tilt"],
)
@pytest.mark.parametrize(
    "position_indices",
    [list(range(9)), [12, 2, 8, 4, 10, 6, 0, 14, 16]],
    ids=["contiguous", "noncontiguous"],
)
def test_ao_grid_mapping_distributes_results_by_xy_region(
    mock_instrument,
    mock_microscope,
    workspace_tmp_path,
    opm_config_factory,
    z_slope_x,
    z_slope_y,
    position_indices,
):
    """Map genuine optical corrections onto only the intended global tile slots."""
    ao = ao_settings("grid at start", USE_START)
    ao.update(num_scan_positions=3, num_tile_positions=3, mode_delta=0.5)
    controller = mock_instrument(
        opm_config_factory(
            mode="projection", camera_shape=(32, 16), updates={"acq_config": {"AO": ao}}
        )
    )
    xyz = [
        (x, y, 45 + z_slope_x * x + z_slope_y * y)
        for y in (0.0, 1.0, 2.0)
        for x in (0.0, 1.0, 2.0)
    ]
    controller.mmc.setZPosition(45)
    controller.mmc.waitForSystem()
    devices = mock_microscope(
        controller, grid_phantom(xyz, controller.mmc.getZPosition())
    )
    set_grid_aberration(devices, xyz)
    positions = [
        dict(zip("xyz", (x, y, 45 + z_slope_x * x + z_slope_y * y), strict=True))
        for x in (0.0, 1.0, 2.0)
        for y in (0.0, 1.0, 2.0)
    ]
    mirror = devices.mirror
    mirror.n_positions = max(position_indices) + 2
    before_modal, before_voltage = (
        mirror.positions_modal_array.copy(),
        mirror.positions_voltage_array.copy(),
    )
    plan = plan_ao_grid(
        positions,
        position_indices=position_indices,
        num_tile_positions=3,
        num_scan_positions=3,
        grid_bounds_um={"x": [-0.5, 2.5], "y": [-0.5, 2.5]},
        tile_bounds_um=tile_footprints_um(
            positions, scan_displacements_um=0, camera_scan_extent_um=1, tile_width_um=1
        ),
        angle_deg=30,
        camera_zstage_orientation="positive",
    )
    output = workspace_tmp_path / "grid"
    results, voltages = measure_ao_grid(controller, devices, plan, output)
    coeffs = np.stack([result["optimal_coeffs"][-1] for result in results])
    assert len(coeffs) == 9 and np.ptp(coeffs[:, 2]) > 0.1
    for result in results:
        np.testing.assert_array_equal(
            result["starting_coeffs"], np.zeros_like(coeffs[0])
        )
        assert result["metadata"]["mode_acceptance"] == ao["metric_acceptance"]
    expected = np.asarray([0, 3, 6, 1, 4, 7, 2, 5, 8])
    before_modal[position_indices] = coeffs[expected]
    before_voltage[position_indices] = voltages[expected]
    np.testing.assert_allclose(mirror.positions_modal_array, before_modal)
    np.testing.assert_allclose(mirror.positions_voltage_array, before_voltage)
    geometry = json.loads((output / "ao_grid_geometry.json").read_text())
    assert geometry["position_indices"] == position_indices
    assert geometry["tile_ao_indices"] == expected.tolist()
    assert geometry["correction_scope"] == "entire_tile"
    assert geometry["ao_positions"][0]["physical_stage_command_um"] == {
        "x": 0.0,
        "y": 0.0,
        "z": 45.0,
    }
    for position in geometry["ao_positions"]:
        assert position["stage_readback_um"] == pytest.approx(
            position["physical_stage_command_um"], abs=0.1
        )


@pytest.mark.parametrize("policy", [USE_START, PREVIOUS_AO, PREVIOUS_Z])
def test_grid_uses_acquisition_correction_policy(
    mock_instrument,
    mock_microscope,
    workspace_tmp_path,
    opm_config_factory,
    policy,
):
    """Use measured coarse-grid results across layers and timepoints, including ties."""
    ao = ao_settings("grid at timepoints", policy)
    ao.update(
        starting_correction="last optimized",
        num_scan_positions=2,
        num_tile_positions=2,
        mode_delta=0.5,
    )
    controller = mock_instrument(
        opm_config_factory(
            mode="projection", camera_shape=(32, 16), updates={"acq_config": {"AO": ao}}
        )
    )
    # Twenty imaging tiles per depth; only four AO measurements. The central
    # X tile equally overlaps both cells and must use the first cell.
    positions = [
        {"x": x, "y": y, "z": 40.0}
        for x in (0.0, 10.0, 20.0, 30.0, 40.0)
        for y in (0.0, 10.0, 20.0, 30.0)
    ]
    n_tiles = len(positions)
    xyz = [(x, y, z) for z in (40.0, 50.0) for y in (5.0, 25.0) for x in (7.5, 32.5)]
    controller.mmc.setZPosition(40)
    controller.mmc.waitForSystem()
    devices = mock_microscope(
        controller, grid_phantom(xyz, controller.mmc.getZPosition())
    )
    set_grid_aberration(devices, xyz)
    mirror = devices.mirror
    mirror.n_positions = 2 * n_tiles
    seed = np.zeros_like(mirror.current_coeffs)
    seed[2] = -0.1
    assert mirror.set_modal_coefficients(seed)
    mirror.update_optimized_array()
    plans = [
        plan_ao_grid(
            [{**p, "z": z} for p in positions],
            position_indices=list(range(i * n_tiles, (i + 1) * n_tiles)),
            num_tile_positions=2,
            num_scan_positions=2,
            grid_bounds_um={"x": [-5.0, 45.0], "y": [-5.0, 35.0]},
            tile_bounds_um=tile_footprints_um(
                positions,
                scan_displacements_um=0,
                camera_scan_extent_um=10,
                tile_width_um=10,
            ),
            angle_deg=30,
            camera_zstage_orientation="positive",
        )
        for i, z in enumerate((40.0, 50.0))
    ]
    expected = np.asarray([0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 3, 3, 1, 1, 3, 3])
    latest = seed
    for t in range(2):
        previous_layer = None
        for z, plan in enumerate(plans):
            before_modal, before_voltage = (
                mirror.positions_modal_array.copy(),
                mirror.positions_voltage_array.copy(),
            )
            results, voltages = measure_ao_grid(
                controller,
                devices,
                plan,
                workspace_tmp_path / f"t{t}_z{z}",
                time_idx=t,
                z_idx=z,
            )
            coeffs = np.stack([result["optimal_coeffs"][-1] for result in results])
            assert len(results) == 4
            for i, result in enumerate(results):
                initial = (
                    latest
                    if policy == PREVIOUS_AO
                    else previous_layer[i]
                    if policy == PREVIOUS_Z and z
                    else seed
                )
                np.testing.assert_allclose(result["starting_coeffs"], initial)
                metadata = result["metadata"]["initialization"]
                assert metadata["sequential_correction"] == policy
                assert metadata["starting_correction"] == "last optimized"
                assert metadata["time_idx"] == t and metadata["z_idx"] == z
                latest = coeffs[i]
            indices = plan["position_indices"]
            before_modal[indices] = coeffs[expected]
            before_voltage[indices] = voltages[expected]
            np.testing.assert_allclose(mirror.positions_modal_array, before_modal)
            np.testing.assert_allclose(mirror.positions_voltage_array, before_voltage)
            previous_layer = coeffs
