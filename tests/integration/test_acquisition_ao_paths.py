"""Measure and reapply AO corrections in the complete acquisition scheduler."""

import json
from pathlib import Path

import numpy as np
import pytest
import zarr
from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtWidgets import QMessageBox
from tests._fixtures import run_saved_acquisition, wait_for_acquisition
from useq import (
    CustomAction,
    GridFromEdges,
    MDASequence,
    MultiPhaseTimePlan,
    TIntervalLoops,
)

from opm_v2.engine.opm_custom_events import (
    ACTION_AO_GRID,
    ACTION_AO_MIRROR_UPDATE,
    ACTION_AO_OPTIMIZE,
    ACTION_FLUIDICS,
    ACTION_O2O3_AUTOFOCUS,
    ACTION_STAGE_MOVE,
)
from opm_v2.engine.setup_events import setup_timelapse


def _ao_settings(schedule, policy):
    return {
        "ao_mode": schedule,
        "starting_correction": "system flat",
        "sequential_correction": policy,
        "metric": "brightness",
        "metric_acceptance": "optimal",
        "modes_to_optimize": "focusing only",
        "daq_mode": "2d",
        "exposure_ms": 10,
        "num_iterations": 1,
        "num_mode_samples": 3,
        "num_averaged_frames": 1,
        "mode_delta": 0.2,
        "num_scan_positions": 1,
        "num_tile_positions": 2,
    }


def _install_spatial_aberration(devices):
    """Give the two lateral regions opposite defocus, with a depth dependence."""
    flat = devices.drivers.mirror.system_flat.copy()

    def optimal_voltage(xyz):
        voltage = flat.copy()
        voltage[2] += (0.2 if xyz[1] > 10 else -0.2) * 0.01 + 0.0001 * xyz[2]
        return voltage

    devices.wavefront_target = optimal_voltage
    return flat


def _assert_correction(state, coefficients, flat):
    np.testing.assert_allclose(state.coefficients, coefficients, atol=1e-7)
    voltage = flat.copy()
    voltage[: len(coefficients)] += coefficients * 0.01
    np.testing.assert_allclose(state.voltage, voltage, atol=1e-7)


@pytest.mark.parametrize("mode", ["projection", "mirror", "stage"])
@pytest.mark.parametrize(
    "schedule,depth",
    [
        ("once at start", False),
        ("at xyz position", False),
        ("at timepoints", False),
        ("grid at start", False),
        ("grid at timepoints", False),
        ("at xyz position", True),
        ("grid at start", True),
        ("grid at timepoints", True),
    ],
)
def test_ao_schedule_applies_the_saved_optical_correction(
    mode,
    schedule,
    depth,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
    monkeypatch,
):
    policy = (
        "corresponding position in previous Z layer" if depth else "previous AO result"
    )
    focus_schedule = (
        "none"
        if depth
        else "per xyz position"
        if schedule == "at xyz position"
        else "per timepoint"
        if "timepoints" in schedule
        else "once at start"
    )
    config = opm_config_factory(
        mode=mode,
        active_channels=(1,),
        channel_powers=(25,),
        channel_exposures_ms=(10,),
        camera_shape=(32, 16),
        scan_range_um=8 if mode == "projection" else 4,
        updates={
            "acq_config": {
                "AO": _ao_settings(schedule, policy),
                "o2o3_mode": focus_schedule,
                "Positions": {
                    "sample_depth_end_um": (6 if mode == "projection" else 12)
                    if depth
                    else 0
                },
            }
        },
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    grid = schedule.startswith("grid")
    stage_moves = []
    if grid:
        move = controller.opm_engine._setup_stage_move

        def record_move(event):
            readback = move(event)
            stage_moves.append((event.x_pos, event.y_pos, event.z_pos))
            return readback

        monkeypatch.setattr(controller.opm_engine, "_setup_stage_move", record_move)
    position_updates = []
    update_position = devices.mirror.update_positions_array

    def record_position(index):
        position_updates.append(index)
        update_position(index)

    monkeypatch.setattr(devices.mirror, "update_positions_array", record_position)
    flat = _install_spatial_aberration(devices)
    devices.core.setPosition(devices.o3, devices.focus_um if depth else 1.2)
    loops = 7 if mode == "projection" and "timepoints" in schedule else 2
    interval = 6 if mode == "projection" else 1
    due = list(range(0, loops, interval)) if "timepoints" in schedule else [0]
    sequence = MDASequence(
        **(
            {"grid_plan": GridFromEdges(top=4, bottom=0, left=0, right=20)}
            if mode == "stage"
            else {"stage_positions": [(0, 0, 0), (0, 20, 0)]}
        ),
        time_plan={"loops": loops, "interval": 0.01},
    )
    started = run_saved_acquisition(
        controller, qtbot, sequence, workspace_tmp_path / "ao.ome.zarr", timeout=60000
    )
    actions = [
        event.action for event in started if isinstance(event.action, CustomAction)
    ]
    per_position = schedule == "at xyz position"
    optimizations = [
        action.data["AO"]
        for action in actions
        if action.name == (ACTION_AO_GRID if grid else ACTION_AO_OPTIMIZE)
        and not action.data["AO"]["apply_ao_map" if grid else "apply_existing"]
    ]
    assert position_updates == (
        []
        if grid
        else [p["pos_idx"] for p in optimizations if p["pos_idx"] is not None]
    )
    layers = 2 if depth else 1
    positions = 2 * layers
    assert controller.data_handler.index_sizes["p"] == positions
    if grid:
        for action in actions:
            if action.name == ACTION_AO_GRID and action.data["AO"]["apply_ao_map"]:
                assert action.data["AO"]["ao_dict"] == optimizations[0]["ao_dict"]
                assert "ao_stage_positions" not in action.data["AO"]
        expected_moves = []
        for event in started:
            name = getattr(event.action, "name", None)
            if name == ACTION_STAGE_MOVE:
                expected_moves.append((event.x_pos, event.y_pos, event.z_pos))
            elif name == ACTION_AO_GRID and not event.action.data["AO"]["apply_ao_map"]:
                expected_moves.extend(
                    tuple(p[axis] for axis in "xyz")
                    for p in event.action.data["AO"]["ao_stage_positions"]
                )
        assert stage_moves == expected_moves
        assert [
            (payload["time_idx"], payload.get("z_idx", 0)) for payload in optimizations
        ] == [(t, z) for t in due for z in range(layers)]
    elif per_position:
        assert [payload["pos_idx"] for payload in optimizations] == list(
            range(positions)
        )
    else:
        assert [payload["time_idx"] for payload in optimizations] == due

    previous = None
    results = {}
    for payload in optimizations:
        output = Path(payload["output_path"])
        time_idx = payload["time_idx"]
        z_idx = payload.get("z_idx", 0)
        if grid:
            geometry = json.loads((output / "ao_grid_geometry.json").read_text())
            assert geometry["position_indices"] == [2 * z_idx, 2 * z_idx + 1]
            assert geometry["tile_ao_indices"] == [0, 1]
            assert geometry["tile_ao_indices"] == payload["tile_ao_indices"]
            assert (
                geometry["cell_bounds_um"]
                == np.round(payload["cell_bounds_um"], 3).tolist()
            )
            for recorded, target in zip(
                geometry["ao_positions"], payload["ao_stage_positions"], strict=True
            ):
                assert recorded["physical_stage_command_um"] == {
                    axis: target[axis] for axis in "xyz"
                }
                assert recorded["stage_readback_um"] == pytest.approx(
                    recorded["physical_stage_command_um"], abs=0.1
                )
            measurements = [
                (2 * z_idx + i, output / f"grid_pos_{i}" / "ao_results.zarr")
                for i in range(2)
            ]
        else:
            measurements = [(payload["pos_idx"], output / "ao_results.zarr")]
        for p, path in measurements:
            result = zarr.open_group(str(path), mode="r")
            history = result.attrs["initialization"]
            assert history["time_idx"] == time_idx and history["z_idx"] == z_idx
            coeffs = result["optimal_coeffs"][-1]
            assert np.all(np.isfinite(coeffs))
            if depth:
                seed = results[(time_idx, p - 2)] if z_idx else np.zeros_like(coeffs)
                source = policy if z_idx else "acquisition starting correction"
            else:
                seed = np.zeros_like(coeffs) if previous is None else previous
                source = (
                    "acquisition starting correction" if previous is None else policy
                )
            np.testing.assert_allclose(result["starting_coeffs"][:], seed, atol=1e-7)
            assert history["source"] == source
            assert np.all(np.isfinite(result["optimal_metrics"][:]))
            assert result["optimal_metrics"][-1] >= result["starting_metric"][()]
            results[(time_idx, p)] = coeffs
            previous = coeffs

    # Position slots belong to the complete acquisition, not to the last
    # optimization directory (which may be a single grid point or timepoint).
    root = controller.data_handler.path.parent
    stored_coeffs = np.asarray(
        json.loads((root / "ao_position_mode_amplitude.json").read_text())
    )
    stored_volts = np.asarray(
        json.loads((root / "ao_position_voltage.json").read_text())
    )
    assert stored_coeffs.shape == (positions, len(devices.mirror.current_coeffs))
    assert stored_volts.shape == (positions, len(flat))
    for p in range(positions if grid or per_position else 1):
        coefficients = results[(due[-1], p)]
        np.testing.assert_allclose(stored_coeffs[p], coefficients, atol=1e-7)
        voltage = flat.copy()
        voltage[: len(coefficients)] += coefficients * 0.01
        np.testing.assert_allclose(stored_volts[p], voltage, atol=1e-7)

    assert abs(results[(0, 0)][2]) > 0.05
    if grid or per_position:
        assert results[(0, 1)][2] - results[(0, 0)][2] > 0.05
    recorder = camera_frame_recorder
    recorder.assert_matches_dataset(
        controller.data_handler.path, read_tensorstore_array
    )
    assert len(devices.frames) == len(recorder.events)
    for state, event in zip(devices.frames, recorder.events, strict=True):
        t, p = event.index["t"], event.index["p"]
        if mode != "stage":
            command = event.metadata["Stage"]["physical_stage_command_um"]
            assert state.xyz_um == pytest.approx([command[a] for a in "xyz"], abs=0.1)
        correction_t = max(candidate for candidate in due if candidate <= t)
        correction_p = p if per_position or grid else 0
        _assert_correction(state, results[(correction_t, correction_p)], flat)
        assert state.clocked and not state.alignment_open
        assert list(np.flatnonzero(state.clock.rising)) == [1]
    imaging_frames = {id(state) for state in devices.frames}
    optical_frames = [
        state
        for state in devices.measurements
        if not state.alignment_open and id(state) not in imaging_frames
    ]
    assert optical_frames and all(state.clocked for state in optical_frames)
    assert all(
        list(np.flatnonzero(state.clock.rising)) == [0] for state in optical_frames
    )
    expected_focus_count = {
        "none": 0,
        "once at start": 1,
        "per xyz position": positions * loops,
        "per timepoint": loops,
    }[focus_schedule]
    assert (
        sum(action.name == ACTION_O2O3_AUTOFOCUS for action in actions)
        == expected_focus_count
    )
    assert devices.drivers.shutter.device.requests.count("Open") == expected_focus_count
    assert devices.core.getPosition(devices.o3) == pytest.approx(
        devices.focus_um, abs=0.1
    )
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
    assert devices.drivers.shutter.device.State == "Closed"


@pytest.mark.parametrize("schedule", ["grid at start", "grid at timepoints"])
def test_mirror_restores_single_tile_and_rearms_after_focus(
    schedule,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
):
    """Grid movement and per-position autofocus must not relocate or stop imaging."""
    ao = _ao_settings(schedule, "previous AO result")
    ao.update(num_scan_positions=2, num_tile_positions=2)
    controller, _ = mock_app(
        opm_config_factory(
            mode="mirror",
            camera_shape=(32, 16),
            scan_range_um=4,
            updates={"acq_config": {"AO": ao, "o2o3_mode": "per xyz position"}},
        )
    )
    devices = mock_microscope(controller)
    _install_spatial_aberration(devices)
    target = (20, 30, 5)
    interval = 0 if schedule == "grid at start" else 0.01
    started = run_saved_acquisition(
        controller,
        qtbot,
        MDASequence(
            stage_positions=[target], time_plan={"interval": interval, "loops": 2}
        ),
        workspace_tmp_path / "grid-tile.ome.zarr",
    )
    grids = [
        event.action.data["AO"]
        for event in started
        if getattr(event.action, "name", None) == ACTION_AO_GRID
        and not event.action.data["AO"]["apply_ao_map"]
    ]
    assert len(grids) == (1 if interval == 0 else 2)
    assert all(len(grid["ao_stage_positions"]) == 4 for grid in grids)
    for grid in grids:
        assert any(
            tuple(point[a] for a in "xyz") != target
            for point in grid["ao_stage_positions"]
        )
        assert len(list(Path(grid["output_path"]).rglob("ao_results.zarr"))) == 4
    assert devices.drivers.shutter.device.requests.count("Open") == 2
    assert len(devices.frames) == 2 * 2 * 2  # two colors, planes, and timepoints
    for frame in devices.frames:
        assert frame.xyz_um == pytest.approx(target, abs=0.1)
        assert frame.clocked and not frame.alignment_open
    camera_frame_recorder.assert_matches_dataset(
        controller.data_handler.path, read_tensorstore_array
    )


@pytest.mark.parametrize("mode", ["mirror", "timelapse"])
def test_mixed_native_time_plan_optimizes_only_at_timed_boundaries(
    mode,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
):
    """Exercise both continuous and timed phases through the actual MDA widget."""
    controller, _ = mock_app(
        opm_config_factory(
            mode=mode,
            active_channels=(1,),
            channel_powers=(25,),
            channel_exposures_ms=(10,),
            camera_shape=(32, 16),
            scan_range_um=4,
            updates={
                "acq_config": {
                    "AO": _ao_settings("at timepoints", "previous AO result"),
                    "o2o3_mode": "per timepoint",
                }
            },
        )
    )
    devices = mock_microscope(controller)
    flat = _install_spatial_aberration(devices)
    devices.core.setPosition(devices.o3, 1.2)
    plan = MultiPhaseTimePlan(
        phases=[
            TIntervalLoops(interval=0, loops=3),
            TIntervalLoops(interval=0.025, loops=3),
        ]
    )
    started = run_saved_acquisition(
        controller,
        qtbot,
        MDASequence(stage_positions=[(0, 20, 0)], time_plan=plan),
        workspace_tmp_path / "mixed-time.ome.zarr",
    )
    payloads = [
        event.action.data["AO"]
        for event in started
        if getattr(event.action, "name", None) == ACTION_AO_OPTIMIZE
        and not event.action.data["AO"]["apply_existing"]
    ]
    due = (0, 3, 4)
    planes = 2 if mode == "timelapse" else 1
    assert [(p["scan_idx"], p["time_idx"]) for p in payloads] == [
        (z, t) for z in range(planes) for t in due
    ]
    assert devices.drivers.shutter.device.requests.count("Open") == len(due) * planes
    results = {
        (p["scan_idx"], p["time_idx"]): zarr.open_group(
            str(Path(p["output_path"]) / "ao_results.zarr"), mode="r"
        )["optimal_coeffs"][-1]
        for p in payloads
    }
    assert len(devices.frames) == 10
    for frame, event in zip(devices.frames, camera_frame_recorder.events, strict=True):
        z = event.index["z"] if mode == "timelapse" else 0
        t = max(t for t in due if t <= event.index["t"])
        _assert_correction(frame, results[z, t], flat)
        assert frame.clocked and not frame.alignment_open
    attrs = json.loads((controller.data_handler.path / "zarr.json").read_text())[
        "attributes"
    ]
    assert attrs["opm_v2"]["configuration"]["planned_timepoint_starts_s"] == [
        0,
        None,
        None,
        0.025,
        0.05,
    ]
    time_axis = next(
        axis for axis in attrs["ome"]["multiscales"][0]["axes"] if axis["name"] == "t"
    )
    assert time_axis.get("unit") is None  # no fictitious uniform seconds per frame
    assert all(
        frame["delta_t"] >= 0 for frame in attrs["ome_writers"]["frame_metadata"]
    )
    camera_frame_recorder.assert_matches_dataset(
        controller.data_handler.path, read_tensorstore_array
    )


def test_mirror_fluidics_rounds_are_independent_optimization_boundaries(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
    monkeypatch,
):
    controller, _ = mock_app(
        opm_config_factory(
            mode="mirror",
            camera_shape=(32, 16),
            scan_range_um=4,
            updates={
                "acq_config": {
                    "AO": _ao_settings("grid at timepoints", "previous AO result"),
                    "o2o3_mode": "per timepoint",
                    "fluidics": "2",
                }
            },
        )
    )
    devices = mock_microscope(controller)
    _install_spatial_aberration(devices)
    monkeypatch.setattr(
        QMessageBox, "information", lambda *_: QMessageBox.StandardButton.Yes
    )
    started = run_saved_acquisition(
        controller,
        qtbot,
        MDASequence(stage_positions=[(0, 0, 0)], time_plan={"interval": 0, "loops": 5}),
        workspace_tmp_path / "fluidics-grid.ome.zarr",
    )
    actions = [
        event.action for event in started if isinstance(event.action, CustomAction)
    ]
    assert [
        a.data["AO"]["time_idx"]
        for a in actions
        if a.name == ACTION_AO_GRID and not a.data["AO"]["apply_ao_map"]
    ] == [0, 1]
    assert sum(a.name == ACTION_FLUIDICS for a in actions) == 1
    assert devices.drivers.shutter.device.requests.count("Open") == 2
    assert len(devices.drivers.boards) == 1 and devices.drivers.boards[0].pulses == 1
    assert len(devices.frames) == 8
    for frame in devices.frames:
        assert frame.xyz_um == pytest.approx((0, 0, 0), abs=0.1)
        assert frame.clocked and not frame.alignment_open
    camera_frame_recorder.assert_matches_dataset(
        controller.data_handler.path, read_tensorstore_array
    )


@pytest.mark.parametrize(
    "mode,schedule",
    [
        ("mirror", "optimize now"),
        ("mirror", "once at start"),
        ("stage", "grid at start"),
        ("projection", "grid at start"),
        ("timelapse", "at xyz position"),
    ],
)
def test_ao_uses_active_camera_calibration_and_fractional_exposure(
    mode,
    schedule,
    demo_core,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
):
    demo_core.setPixelSizeUm(demo_core.getCurrentPixelSizeConfig(), 0.5)
    ao = _ao_settings(schedule, "use starting correction")
    ao.update(daq_mode="projection", image_mirror_range_um=10, num_tile_positions=1)
    controller, _ = mock_app(
        opm_config_factory(
            mode=mode,
            camera_shape=(32, 16),
            scan_range_um=8 if mode == "projection" else 4,
            updates={"OPM": {"pixel_size_um": 0.25}, "acq_config": {"AO": ao}},
        )
    )
    devices = mock_microscope(controller)
    devices.core.setPosition(devices.o3, devices.focus_um)
    _install_spatial_aberration(devices)
    settings = controller.opm_settings_widget
    settings.spbx_ao_exposure.setValue(23.45)
    assert settings.value()["acq_config"]["AO"]["exposure_ms"] == 23.45
    if schedule == "optimize now":
        controller.mda_widget.save_info.setChecked(False)
        with wait_for_acquisition(controller, qtbot):
            qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
        assert devices.core.mda.status.finish_reason.name == "COMPLETED"
    else:
        spatial = (
            {"grid_plan": GridFromEdges(top=4, bottom=0, left=0, right=0)}
            if mode == "stage"
            else {"stage_positions": [(0, 0, 0)]}
        )
        run_saved_acquisition(
            controller,
            qtbot,
            MDASequence(**spatial, time_plan={"interval": 0, "loops": 1}),
            workspace_tmp_path / "ao-calibration.ome.zarr",
        )
    imaging = {id(state) for state in devices.frames}
    measurements = [state for state in devices.measurements if id(state) not in imaging]
    assert measurements
    assert all(
        state.roi[2:] == (32, 20) and state.exposure_ms == 23.45
        for state in measurements
    )
    results = list(workspace_tmp_path.rglob("ao_results.zarr"))
    assert results
    for result in results:
        assert (
            zarr.open_group(str(result), mode="r").attrs["channel_exposure_ms"] == 23.45
        )


@pytest.mark.parametrize(
    "interval,focus_schedule,expected",
    [
        (0, "once at start", 1),
        (0, "per xyz position", 4),
        (0, "per timepoint", 1),
        (0.025, "per timepoint", 8),
    ],
)
def test_timelapse_autofocus_without_ao(
    interval,
    focus_schedule,
    expected,
    mock_app,
    mock_microscope,
    opm_config_factory,
    workspace_tmp_path,
    qtbot,
    camera_frame_recorder,
    read_tensorstore_array,
):
    controller, _ = mock_app(
        opm_config_factory(
            mode="timelapse",
            scan_range_um=4,
            camera_shape=(32, 16),
            updates={"acq_config": {"o2o3_mode": focus_schedule}},
        )
    )
    devices = mock_microscope(controller)
    devices.core.setPosition(devices.o3, 1.2)
    started = run_saved_acquisition(
        controller,
        qtbot,
        MDASequence(
            stage_positions=[(0, 0, 0), (0, 20, 0)],
            time_plan={"loops": 2, "interval": interval},
        ),
        workspace_tmp_path / "focus.ome.zarr",
    )
    names = [getattr(event.action, "name", None) for event in started]
    assert names.count(ACTION_O2O3_AUTOFOCUS) == expected
    assert ACTION_AO_OPTIMIZE not in names and ACTION_AO_GRID not in names
    assert devices.drivers.shutter.device.requests.count("Open") == expected
    assert len(devices.frames) == 16
    for state in devices.frames:
        assert state.clocked and not state.alignment_open
        assert state.focus_um == pytest.approx(devices.focus_um, abs=0.1)
    camera_frame_recorder.assert_matches_dataset(
        controller.data_handler.path, read_tensorstore_array
    )
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()


@pytest.mark.parametrize("schedule", ["none", "once at start", "at xyz position"])
def test_long_timelapse_refreshes_the_current_correction_not_a_stale_seed(
    schedule,
    demo_core,
    opm_config_factory,
    simulated_acquisition_hardware,
    workspace_tmp_path,
):
    """Plan the six-hour boundary without waiting six hours on a camera."""
    config = opm_config_factory(
        mode="timelapse",
        active_channels=(1,),
        channel_powers=(25,),
        channel_exposures_ms=(10000,),
        scan_range_um=0,
        updates={"acq_config": {"AO": {"ao_mode": schedule}}},
    )
    loops = 2161
    events, handler = setup_timelapse(
        demo_core,
        config,
        MDASequence(
            stage_positions=[(0, 0, 0)], time_plan={"loops": loops, "interval": 0}
        ),
        workspace_tmp_path / "long.ome.zarr",
    )
    try:
        updates = [
            (i, event)
            for i, event in enumerate(events)
            if getattr(event.action, "name", None) == ACTION_AO_MIRROR_UPDATE
            or (
                getattr(event.action, "name", None) == ACTION_AO_OPTIMIZE
                and event.action.data["AO"]["apply_existing"]
            )
        ]
        assert len(updates) == (1 if schedule == "at xyz position" else 2)
        index, refresh = updates[-1]
        assert events[index + 1].index["t"] == loops // 2
        if schedule == "none":
            assert refresh.action.name == ACTION_AO_MIRROR_UPDATE
        else:
            assert refresh.action.name == ACTION_AO_OPTIMIZE
            assert refresh.action.data["AO"]["apply_existing"]
            assert refresh.action.data["AO"]["pos_idx"] == 0
    finally:
        handler.close()


@pytest.mark.parametrize("scan_range", [0, 4], ids=["static", "swept"])
@pytest.mark.parametrize(
    "schedule,interval,depth",
    [
        ("once at start", 0, False),
        ("at xyz position", 0, False),
        ("grid at start", 0, False),
        ("grid at timepoints", 0, False),
        ("at timepoints", 0, False),
        ("at timepoints", 0.025, False),
        ("at timepoints", 0.025, True),
    ],
)
def test_timelapse_uses_the_completed_ao_result(
    scan_range,
    schedule,
    interval,
    depth,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
):
    policy = (
        "corresponding position in previous Z layer" if depth else "previous AO result"
    )
    focus_schedule = "per timepoint" if schedule == "at timepoints" else "none"
    config = opm_config_factory(
        mode="timelapse",
        active_channels=(1,),
        channel_powers=(25,),
        channel_exposures_ms=(10,),
        camera_shape=(32, 16),
        scan_range_um=scan_range,
        updates={
            "acq_config": {
                "AO": _ao_settings(schedule, policy),
                "o2o3_mode": focus_schedule,
                "Positions": {"sample_depth_end_um": 12 if depth else 0},
            }
        },
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    flat = _install_spatial_aberration(devices)
    devices.core.setPosition(
        devices.o3, 1.2 if focus_schedule != "none" else devices.focus_um
    )
    sequence = MDASequence(
        stage_positions=[(0, 0, 0), (0, 20, 0)],
        time_plan={"loops": 2, "interval": interval},
    )
    started = run_saved_acquisition(
        controller, qtbot, sequence, workspace_tmp_path / "tl.ome.zarr", timeout=60000
    )
    planes = max(1, scan_range // 2)
    positions = 4 if depth else 2
    per_timepoint = schedule == "at timepoints" and interval > 0
    per_position = schedule not in {"once at start", "at timepoints"} or per_timepoint
    optimizations = [
        event.action.data["AO"]
        for event in started
        if getattr(event.action, "name", None) == ACTION_AO_OPTIMIZE
        and not event.action.data["AO"]["apply_existing"]
    ]
    assert [
        (payload["pos_idx"], payload["scan_idx"], payload["time_idx"])
        for payload in optimizations
    ] == (
        [
            (p, z, t)
            for p in range(positions)
            for z in range(planes)
            for t in range(2 if per_timepoint else 1)
        ]
        if per_position
        else [(0, 0, 0)]
    )
    results = {}
    previous = np.zeros_like(devices.mirror.current_coeffs)
    for payload in optimizations:
        result = zarr.open_group(
            str(Path(payload["output_path"]) / "ao_results.zarr"), mode="r"
        )
        p, z, t = payload["pos_idx"], payload["scan_idx"], payload["time_idx"]
        if depth:
            seed = results[(p - 2, z, t)] if p >= 2 else np.zeros_like(previous)
            assert result.attrs["initialization"]["source"] == (
                policy if p >= 2 else "acquisition starting correction"
            )
        else:
            seed = previous
        np.testing.assert_allclose(result["starting_coeffs"][:], seed, atol=1e-7)
        previous = result["optimal_coeffs"][-1]
        results[(p, z, t)] = previous
    assert abs(results[(0, 0, 0)][2]) > 0.05
    recorder = camera_frame_recorder
    recorder.assert_matches_dataset(
        controller.data_handler.path, read_tensorstore_array
    )
    assert len(devices.frames) == positions * 2 * planes
    for state, event in zip(devices.frames, recorder.events, strict=True):
        key = (
            (
                event.index["p"],
                event.index["z"],
                event.index["t"] if per_timepoint else 0,
            )
            if per_position
            else (0, 0, 0)
        )
        _assert_correction(state, results[key], flat)
    assert devices.mirror.n_positions == positions
    if per_position:
        for p in range(positions):
            np.testing.assert_allclose(
                devices.mirror.positions_modal_array[p],
                results[(p, planes - 1, 1 if per_timepoint else 0)],
                atol=1e-7,
            )
    expected_focus_count = (
        (positions * planes * 2 if per_timepoint else 1)
        if focus_schedule != "none"
        else 0
    )
    assert devices.drivers.shutter.device.requests.count("Open") == expected_focus_count
    assert devices.core.getPosition(devices.o3) == pytest.approx(
        devices.focus_um, abs=0.1
    )
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
