"""Integrate sensorless-AO configuration, MMCore, and grid dispatch."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, call

import numpy as np
import pytest
from tests._hardware_mocks import make_mock_engine

from opm_v2.engine.opm_custom_events import (
    create_ao_grid_event,
    create_ao_optimize_event,
)
from opm_v2.hardware.AOMirror import AOMirror
from opm_v2.utils import sensorless_ao
from opm_v2.utils.position_tools import (
    ao_grid_cells,
    ao_grid_positions,
    plan_ao_grid,
    tile_footprints_um,
)

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus


def test_stop_during_ao_dispatch_cancels_without_completing_history(
    monkeypatch, opm_config_factory
):
    """Deliver the GUI stop event to AO and cancel MDA after clean AO exit."""
    config = opm_config_factory(mode="projection")
    core = MagicMock()
    engine = make_mock_engine(
        core=core,
        mirror=AOMirror(simulate=True),
        config=config,
        simulate_hardware=False,
    )
    history = MagicMock()
    history.initializer.return_value = {}
    monkeypatch.setattr(engine, "_ao_history", lambda _: history)

    def optimize(**kwargs):
        assert not kwargs["stop_requested"]()
        engine.request_safe_stop()
        assert kwargs["stop_requested"]()
        return False

    monkeypatch.setattr("opm_v2.engine.opm_engine.run_ao_optimization", optimize)
    assert (
        engine.exec_event(
            create_ao_optimize_event(
                config, pixel_size_um=config["OPM"]["pixel_size_um"]
            )
        )
        == ()
    )
    core.mda.cancel.assert_called_once()
    history.complete.assert_not_called()


def test_stop_interrupts_averaged_2d_measurement():
    """Check STOP between individual camera frames, not after the full average."""
    core = MagicMock()
    core.snap.return_value = np.ones((10, 10))
    with pytest.raises(sensorless_ao.AOCancelled):
        sensorless_ao.acquire_metric_image(
            core, "DCT", 50, stop_requested=lambda: core.snap.call_count >= 3
        )
    assert core.snap.call_count == 3


def _camera_with_transient_snap_failure(image: np.ndarray) -> MagicMock:
    mmc = MagicMock()
    mmc.getCameraDevice.return_value = "OrcaFusionBT"
    mmc.isSequenceRunning.return_value = True
    mmc.hasProperty.return_value = True
    mmc.getAllowedPropertyValues.side_effect = lambda _camera, prop: {
        "Trigger": ("NORMAL", "START"),
        "TriggerPolarity": ("POSITIVE", "NEGATIVE"),
        "TRIGGER SOURCE": ("INTERNAL", "EXTERNAL"),
    }[prop]
    mmc.snap.side_effect = [RuntimeError("Unknown error in the device"), image]
    return mmc


@pytest.fixture
def projection_daq(physical_daq):
    daq, driver = physical_daq
    daq.set_acquisition_params(
        scan_type="projection",
        channel_states=[False, True, False, False, False],
        image_mirror_range_um=20,
        exposure_ms=10,
    )
    daq.prepare_waveforms()
    daq.start_waveform_playback()
    return daq, driver


def test_ao_snap_recovery_preserves_projection_waveform(projection_daq) -> None:
    """Reset the camera and retry without replacing projection with a 2D scan."""
    expected = np.arange(12, dtype=np.uint16).reshape(3, 4)
    mmc = _camera_with_transient_snap_failure(expected)
    daq, driver = projection_daq
    tasks = list(driver.tasks)
    waveform = daq.analog_waveform.copy()

    image = sensorless_ao._snap_ao_image(mmc, daq)

    np.testing.assert_array_equal(image, expected)
    assert mmc.snap.call_count == 2
    mmc.stopSequenceAcquisition.assert_called_once_with()
    assert mmc.setProperty.call_args_list == [
        call("OrcaFusionBT", "Trigger", "NORMAL"),
        call("OrcaFusionBT", "TriggerPolarity", "POSITIVE"),
        call("OrcaFusionBT", "TRIGGER SOURCE", "INTERNAL"),
    ]
    assert driver.tasks == tasks
    assert daq.running() and daq.programmed()
    np.testing.assert_array_equal(driver.expose(10).galvos, waveform[:-1])
    assert daq.scan_type == "projection"


def test_ao_snap_recovery_rebuilds_invalid_projection_tasks(projection_daq) -> None:
    """Rebuild invalid tasks from the DAQ's retained projection parameters."""
    mmc = _camera_with_transient_snap_failure(np.ones((2, 2), dtype=np.uint16))
    daq, driver = projection_daq
    old_tasks = list(driver.tasks)
    waveform = daq.analog_waveform.copy()
    driver.failure = ("TaskDI", "StopTask")

    sensorless_ao._snap_ao_image(mmc, daq)

    assert all(task.cleared for task in old_tasks)
    assert len(driver.tasks) > len(old_tasks)
    assert daq.running() and daq.programmed()
    np.testing.assert_array_equal(driver.expose(10).galvos, waveform[:-1])
    assert daq.scan_type == "projection"


def test_ao_snap_propagates_after_one_failed_recovery(projection_daq) -> None:
    """Bound recovery to one retry when the camera remains unavailable."""
    mmc = _camera_with_transient_snap_failure(np.ones((2, 2), dtype=np.uint16))
    mmc.snap.side_effect = [RuntimeError("first"), RuntimeError("second")]
    daq, driver = projection_daq
    starts = driver.commands.count(("TaskDI", "StartTask"))

    with pytest.raises(RuntimeError, match="after one recovery attempt"):
        sensorless_ao._snap_ao_image(mmc, daq)

    assert mmc.snap.call_count == 2
    assert driver.commands.count(("TaskDI", "StartTask")) == starts + 1


@pytest.mark.parametrize(
    "failure", [("TaskDO", "WriteDigitalLines"), ("TaskDO", "StartTask")]
)
def test_ao_snap_does_not_retry_after_failed_daq_rearm(projection_daq, failure):
    mmc = _camera_with_transient_snap_failure(np.ones((2, 2), dtype=np.uint16))
    daq, driver = projection_daq
    daq.clear_tasks()
    driver.failure = failure

    with pytest.raises(RuntimeError, match=r"Could not (program|start) DAQ") as error:
        sensorless_ao._snap_ao_image(mmc, daq)

    assert isinstance(error.value.__cause__, driver.DAQmxFunctions.InvalidTaskError)
    assert mmc.snap.call_count == 1
    assert not daq.running() and not daq.programmed()


def test_ao_grid_passes_gui_integer_counts(
    opm_config_factory,
) -> None:
    """Preserve the integer counts produced by the GUI controls."""
    config = opm_config_factory(
        mode="projection",
        updates={
            "acq_config": {
                "AO": {
                    "num_scan_positions": 2,
                    "num_tile_positions": 3,
                }
            }
        },
    )

    ao_data = create_ao_grid_event(
        config, pixel_size_um=config["OPM"]["pixel_size_um"]
    ).action.data["AO"]

    assert ao_data["num_scan_positions"] == 2
    assert type(ao_data["num_scan_positions"]) is int
    assert ao_data["num_tile_positions"] == 3
    assert type(ao_data["num_tile_positions"]) is int


@pytest.mark.parametrize(
    ("z_slope_x", "z_slope_y"),
    (
        (0.0, 0.0),
        (0.1, 0.1),
        (0.3, -0.2),
    ),
    ids=("flat", "positive-xy-tilt", "mixed-xy-tilt"),
)
@pytest.mark.parametrize(
    "position_indices",
    [list(range(9)), [12, 2, 8, 4, 10, 6, 0, 14, 16]],
    ids=["contiguous", "noncontiguous"],
)
def test_ao_grid_mapping_distributes_results_by_xy_region(
    monkeypatch: pytest.MonkeyPatch,
    workspace_tmp_path,
    opm_config_factory,
    demo_core: CMMCorePlus,
    z_slope_x: float,
    z_slope_y: float,
    position_indices,
) -> None:
    """Execute AO optimization and distribute its results by lateral region."""
    config = opm_config_factory(
        mode="projection",
        updates={
            "acq_config": {
                "AO": {
                    "num_scan_positions": 3,
                    "num_tile_positions": 3,
                }
            }
        },
    )
    ao_dict = create_ao_grid_event(
        config, pixel_size_um=config["OPM"]["pixel_size_um"]
    ).action.data["AO"]["ao_dict"]
    stage_positions = [
        {
            "x": x,
            "y": y,
            "z": 45.0 + z_slope_x * x + z_slope_y * y,
        }
        for x in (0.0, 1.0, 2.0)
        for y in (0.0, 1.0, 2.0)
    ]
    n_positions = max(position_indices) + 2
    mirror = SimpleNamespace(
        positions_modal_array=np.full((n_positions, 2), -1.0),
        positions_voltage_array=np.full((n_positions, 3), -1.0),
        current_coeffs=np.zeros(2),
        current_voltage=np.zeros(3),
    )
    optimization_count = 0
    optimization_acceptance: list[str] = []
    optimization_start_states: list[str] = []
    optimization_start_coefficients: list[np.ndarray | None] = []

    def _record_optimization(**kwargs) -> bool:
        nonlocal optimization_count
        optimization_count += 1
        optimization_acceptance.append(kwargs["mode_acceptance"])
        optimization_start_states.append(kwargs["starting_mirror_state"])
        starting_coefficients = kwargs["starting_mirror_coefficients"]
        optimization_start_coefficients.append(
            None
            if starting_coefficients is None
            else np.asarray(starting_coefficients).copy()
        )
        mirror.current_coeffs = np.asarray(
            [optimization_count, -optimization_count],
            dtype=float,
        )
        mirror.current_voltage = np.asarray(
            [optimization_count, optimization_count + 0.1, optimization_count + 0.2],
            dtype=float,
        )
        return True

    monkeypatch.setattr(
        sensorless_ao,
        "run_ao_optimization",
        _record_optimization,
    )

    output = workspace_tmp_path / "ao" / "grid"
    grid_plan = plan_ao_grid(
        stage_positions,
        position_indices=position_indices,
        num_tile_positions=3,
        num_scan_positions=3,
        grid_bounds_um={"x": [-0.5, 2.5], "y": [-0.5, 2.5]},
        tile_bounds_um=tile_footprints_um(
            stage_positions,
            scan_displacements_um=0,
            camera_scan_extent_um=1,
            tile_width_um=1,
        ),
        angle_deg=30,
        camera_zstage_orientation="positive",
    )
    engine = make_mock_engine(core=demo_core, config=config, simulate_hardware=False)
    completed = sensorless_ao.run_ao_grid_mapping(
        mmc=demo_core,
        mirror=mirror,
        daq=MagicMock(),
        ao_dict=ao_dict,
        grid_plan=grid_plan,
        move_stage=engine._setup_stage_move,
        save_dir_path=output,
        verbose=False,
    )

    ao_positions = ao_grid_positions(
        stage_positions,
        ao_grid_cells({"x": [-0.5, 2.5], "y": [-0.5, 2.5]}, 3, 3),
    )
    expected_grid_indices = np.asarray([0, 3, 6, 1, 4, 7, 2, 5, 8])
    expected_first_coefficients = expected_grid_indices.astype(float) + 1.0
    assert completed
    assert optimization_count == len(ao_positions)
    assert optimization_acceptance == [
        config["acq_config"]["AO"]["metric_acceptance"]
    ] * len(ao_positions)
    assert optimization_start_states == [ao_dict["starting_correction"]] * len(
        ao_positions
    )
    np.testing.assert_allclose(
        np.stack(optimization_start_coefficients),
        np.zeros((len(ao_positions), 2)),
    )
    np.testing.assert_allclose(
        mirror.positions_modal_array[position_indices, 0],
        expected_first_coefficients,
    )
    np.testing.assert_allclose(
        mirror.positions_modal_array[position_indices, 1],
        -expected_first_coefficients,
    )
    np.testing.assert_allclose(
        mirror.positions_voltage_array[position_indices, 0],
        expected_first_coefficients,
    )
    np.testing.assert_allclose(
        mirror.positions_voltage_array[position_indices, 1],
        expected_first_coefficients + 0.1,
    )
    np.testing.assert_allclose(
        mirror.positions_voltage_array[position_indices, 2],
        expected_first_coefficients + 0.2,
    )
    untouched = sorted(set(range(n_positions)) - set(position_indices))
    np.testing.assert_array_equal(mirror.positions_modal_array[untouched], -1.0)
    np.testing.assert_array_equal(mirror.positions_voltage_array[untouched], -1.0)
    geometry = json.loads((output / "ao_grid_geometry.json").read_text())
    assert geometry["position_indices"] == position_indices
    assert geometry["tile_ao_indices"] == expected_grid_indices.tolist()
    assert geometry["correction_scope"] == "entire_tile"
    assert geometry["ao_positions"][0]["physical_stage_command_um"] == {
        "x": 0.0,
        "y": 0.0,
        "z": 45.0,
    }
    assert geometry["ao_positions"][0]["stage_readback_um"] is not None


def test_ao_grid_inherits_matching_coarse_grid_point_from_previous_z(
    monkeypatch: pytest.MonkeyPatch,
    workspace_tmp_path,
    opm_config_factory,
    demo_core: CMMCorePlus,
) -> None:
    """Initialize each later-Z AO point from the same coarse-grid XY point."""
    config = opm_config_factory(
        mode="projection",
        updates={
            "acq_config": {
                "AO": {
                    "starting_correction": "last optimized",
                    "num_scan_positions": 2,
                    "num_tile_positions": 2,
                }
            }
        },
    )
    ao_dict = create_ao_grid_event(
        config, pixel_size_um=config["OPM"]["pixel_size_um"]
    ).action.data["AO"]["ao_dict"]
    stage_positions = [
        {"x": x, "y": y, "z": 40.0}
        for x in (0.0, 10.0, 20.0, 30.0, 40.0)
        for y in (0.0, 10.0, 20.0, 30.0)
    ]
    acquisition_grid_size = len(stage_positions)
    mirror = SimpleNamespace(
        positions_modal_array=np.zeros((2 * acquisition_grid_size, 2)),
        positions_voltage_array=np.zeros((2 * acquisition_grid_size, 3)),
        current_coeffs=np.zeros(2),
        current_voltage=np.zeros(3),
        optimized_modal_coeffs=np.asarray([9.0, -9.0]),
        optimized_reference_state="system_flat",
    )
    starts: list[np.ndarray | None] = []
    optimization_count = 0

    def _record_optimization(**kwargs) -> bool:
        nonlocal optimization_count
        starting_coefficients = kwargs["starting_mirror_coefficients"]
        starts.append(
            None
            if starting_coefficients is None
            else np.asarray(starting_coefficients).copy()
        )
        optimization_count += 1
        mirror.current_coeffs = np.asarray(
            [optimization_count, -optimization_count], dtype=float
        )
        mirror.current_voltage = np.asarray(
            [optimization_count, optimization_count + 0.1, optimization_count + 0.2],
            dtype=float,
        )
        return True

    monkeypatch.setattr(sensorless_ao, "run_ao_optimization", _record_optimization)
    z0_dir = workspace_tmp_path / "z0"
    z1_dir = workspace_tmp_path / "z1"
    z0_dir.mkdir()
    z1_dir.mkdir()

    engine = make_mock_engine(core=demo_core, config=config, simulate_hardware=False)
    grid_settings = {
        "num_tile_positions": 2,
        "num_scan_positions": 2,
        "grid_bounds_um": {"x": [-5, 45], "y": [-5, 35]},
        "tile_bounds_um": tile_footprints_um(
            stage_positions,
            scan_displacements_um=0,
            camera_scan_extent_um=10,
            tile_width_um=10,
        ),
        "angle_deg": 30,
        "camera_zstage_orientation": "positive",
    }
    z0_plan = plan_ao_grid(
        stage_positions,
        position_indices=list(range(acquisition_grid_size)),
        **grid_settings,
    )
    z1_plan = plan_ao_grid(
        [{**position, "z": 50.0} for position in stage_positions],
        position_indices=list(range(acquisition_grid_size, 2 * acquisition_grid_size)),
        **grid_settings,
    )
    z0_result = sensorless_ao.run_ao_grid_mapping(
        mmc=demo_core,
        mirror=mirror,
        daq=MagicMock(),
        ao_dict=ao_dict,
        grid_plan=z0_plan,
        move_stage=engine._setup_stage_move,
        save_dir_path=z0_dir,
        verbose=False,
    )
    z1_result = sensorless_ao.run_ao_grid_mapping(
        mmc=demo_core,
        mirror=mirror,
        daq=MagicMock(),
        ao_dict=ao_dict,
        grid_plan=z1_plan,
        move_stage=engine._setup_stage_move,
        previous_grid_coefficients=z0_result.modal_coefficients,
        previous_grid_reference_state=z0_result.reference_state,
        save_dir_path=z1_dir,
        verbose=False,
    )

    coarse_grid_size = len(z0_result.modal_coefficients)
    assert coarse_grid_size == 4
    assert coarse_grid_size < acquisition_grid_size
    np.testing.assert_allclose(
        np.stack(starts[:coarse_grid_size]),
        np.tile(np.asarray([9.0, -9.0]), (coarse_grid_size, 1)),
    )
    np.testing.assert_allclose(
        np.stack(starts[coarse_grid_size:]),
        z0_result.modal_coefficients,
    )
    # X=20 straddles the two X cells equally; stable grid order selects the left.
    acquisition_to_ao = np.asarray(
        [
            0,
            0,
            2,
            2,
            0,
            0,
            2,
            2,
            0,
            0,
            2,
            2,
            1,
            1,
            3,
            3,
            1,
            1,
            3,
            3,
        ]
    )
    np.testing.assert_allclose(
        mirror.positions_modal_array[:acquisition_grid_size],
        z0_result.modal_coefficients[acquisition_to_ao],
    )
    np.testing.assert_allclose(
        mirror.positions_modal_array[acquisition_grid_size:],
        z1_result.modal_coefficients[acquisition_to_ao],
    )


@pytest.mark.parametrize(
    "policy",
    [
        "use starting correction",
        "previous AO result",
        "corresponding position in previous Z layer",
    ],
)
def test_grid_uses_acquisition_correction_policy(
    monkeypatch,
    workspace_tmp_path,
    opm_config_factory,
    demo_core,
    policy,
):
    """Use the same policy within a grid, across layers, and across timepoints."""
    from opm_v2.utils.ao_policy import PREVIOUS_AO, PREVIOUS_Z, AOCorrectionHistory

    config = opm_config_factory(
        mode="projection",
        updates={
            "acq_config": {
                "AO": {
                    "starting_correction": "system flat",
                    "sequential_correction": policy,
                }
            }
        },
    )
    ao_dict = create_ao_grid_event(
        config, pixel_size_um=config["OPM"]["pixel_size_um"]
    ).action.data["AO"]["ao_dict"]
    mirror = SimpleNamespace(
        current_coeffs=np.zeros(2),
        current_voltage=np.zeros(3),
        optimized_reference_state="system_flat",
        positions_modal_array=np.zeros((4, 2)),
        positions_voltage_array=np.zeros((4, 3)),
    )
    history = AOCorrectionHistory(mirror, ao_dict)
    starts = []

    def optimize(**kwargs):
        starts.append(kwargs["starting_mirror_coefficients"].copy())
        mirror.current_coeffs = np.full(2, len(starts), dtype=float)
        mirror.current_voltage = np.full(3, len(starts), dtype=float)
        return True

    monkeypatch.setattr(sensorless_ao, "run_ao_optimization", optimize)
    engine = make_mock_engine(core=demo_core, config=config, simulate_hardware=False)
    grid_plans = [
        plan_ao_grid(
            [{"x": x + z_idx, "y": 0, "z": z_idx * 10} for x in (0, 10)],
            position_indices=[z_idx * 2, z_idx * 2 + 1],
            num_scan_positions=2,
            num_tile_positions=1,
            grid_bounds_um={"x": [z_idx - 5, z_idx + 15], "y": [-5, 5]},
            tile_bounds_um=[
                [z_idx - 5, z_idx + 5, -5, 5],
                [z_idx + 5, z_idx + 15, -5, 5],
            ],
            angle_deg=30,
            camera_zstage_orientation="positive",
        )
        for z_idx in range(2)
    ]
    for time_idx in range(2):
        for z_idx, grid_plan in enumerate(grid_plans):
            output = workspace_tmp_path / f"t{time_idx}_z{z_idx}"
            output.mkdir()
            sensorless_ao.run_ao_grid_mapping(
                mmc=demo_core,
                mirror=mirror,
                daq=MagicMock(),
                ao_dict=ao_dict,
                grid_plan=grid_plan,
                move_stage=engine._setup_stage_move,
                save_dir_path=output,
                correction_history=history,
                time_idx=time_idx,
                z_idx=z_idx,
                verbose=False,
            )
    expected = (
        list(range(8))
        if policy == PREVIOUS_AO
        else [0, 0, 1, 2, 0, 0, 5, 6]
        if policy == PREVIOUS_Z
        else [0] * 8
    )
    np.testing.assert_array_equal(np.asarray(starts)[:, 0], expected)
