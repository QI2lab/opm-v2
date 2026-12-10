"""Exercise AO initialization through acquisition planning and engine dispatch."""

import numpy as np
import pytest
import zarr
from pymmcore_gui._qt.QtCore import Qt
from tests._fixtures import ao_settings, execute_custom_event, wait_for_acquisition
from tests._specimen import grid_phantom, set_grid_aberration
from useq import MDASequence

from opm_v2.engine.opm_custom_events import (
    create_ao_grid_event,
    create_ao_optimize_event,
    create_stage_event,
)
from opm_v2.engine.setup_events import annotate_ao_positions, stage_position_z_groups
from opm_v2.utils.ao_policy import PREVIOUS_AO, PREVIOUS_Z, USE_START
from opm_v2.utils.sensorless_ao import ao_optimization_kwargs, load_optimization_results


@pytest.mark.parametrize("daq_mode", ["2d", "projection"])
def test_ao_events_share_camera_and_illumination_settings(opm_config_factory, daq_mode):
    config = opm_config_factory(
        mode="mirror",
        camera_shape=(32, 16),
        updates={
            "OPM": {"pixel_size_um": 0.25},
            "acq_config": {
                "camera_roi": {"center_x": 80, "center_y": 100},
                "AO": {
                    "daq_mode": daq_mode,
                    "image_mirror_range_um": 10,
                    "exposure_ms": 23.45,
                    "active_channel_id": "637nm",
                    "active_channel_power": 37,
                },
            },
        },
    )
    optimization = create_ao_optimize_event(config, pixel_size_um=0.5).action.data
    grid = create_ao_grid_event(config, pixel_size_um=0.5).action.data
    assert (
        optimization["Camera"]
        == grid["Camera"]
        == {
            "exposure_ms": 23.45,
            "camera_crop": [64, 92, 32, 16] if daq_mode == "2d" else [64, 90, 32, 20],
        }
    )
    assert optimization["AO"] == grid["AO"]["ao_dict"]
    assert optimization["AO"]["channel_states"] == [False, False, False, True, False]
    assert optimization["AO"]["channel_powers"] == [0, 0, 0, 37, 0]
    assert (
        ao_optimization_kwargs(optimization["AO"])
        == ao_optimization_kwargs(grid["AO"]["ao_dict"])
        == {
            "exposure_ms": 23.45,
            "channel_states": [False, False, False, True, False],
            "metric_to_use": "DCT",
            "daq_mode": daq_mode,
            "image_mirror_range_um": 10.0,
            "num_iterations": 2,
            "num_mode_samples": 3,
            "starting_coef_delta": 0.15,
            "coef_delta_scale": 0.5,
            "metric_precision": 6,
            "modes_to_optimize": config["acq_config"]["AO"]["modes_to_optimize"],
            "starting_mirror_state": "system flat",
            "mode_acceptance": "zero",
            "num_averaged_frames": 1,
        }
    )


def test_alignment_refocus_event_reaches_engine(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
):
    """Refocus the configured O3 adapter at the requested cadence through Qt."""
    ao = ao_settings("optimize now", USE_START)
    ao.update(
        metric="gauss_2d",
        alignment_refocus_every_n_modes=3,
        active_channel_power=25,
        exposure_ms=20,
    )
    controller, _ = mock_app(
        opm_config_factory(
            mode="mirror",
            camera_shape=(32, 32),
            updates={
                "acq_config": {"AO": ao},
                "O2O3-autofocus": {"O3_stage_name": "Alignment O3"},
            },
        )
    )
    devices = mock_microscope(controller)
    core = devices.core
    core.setPosition(devices.o3, 1.2)
    core.waitForDevice(devices.o3)
    settings = controller.opm_settings_widget
    controller.mda_widget.save_info.setChecked(False)
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
    assert core.mda.status.finish_reason.name == "COMPLETED"
    assert devices.o3 == "Alignment O3"
    (path,) = workspace_tmp_path.rglob("ao_alignment_focus.zarr")
    journal = zarr.open_group(str(path), mode="r")
    assert list(journal.group_keys()) == ["after_000003"]
    record = dict(journal["after_000003"].attrs)
    assert record["after_modes"] == 3
    assert record["start_um"] == pytest.approx(1.2, abs=0.1)
    assert record["best_um"] == pytest.approx(devices.focus_um, abs=0.1)
    results = load_optimization_results(path.parent / "ao_results.zarr")
    np.testing.assert_allclose(
        record["modal_coefficients"], results["optimal_coeffs"][2]
    )
    assert results["metadata"]["alignment_refocus_every_n_modes"] == 3
    assert core.getPosition(devices.o3) == pytest.approx(devices.focus_um, abs=0.1)
    assert len({round(m.focus_um, 4) for m in devices.measurements}) > 3
    assert all(m.clocked and not m.alignment_open for m in devices.measurements)
    assert not devices.daq.running()


def test_logical_position_annotations_follow_depth_shift(opm_config_factory):
    """Stage X shifts with depth while logical tile identities remain stable."""
    config = opm_config_factory(mode="projection")
    positions = [
        {"x": x + 5 * z, "lab_scan_um": x, "y": 0, "z": z * 10}
        for z in range(2)
        for x in (0, 100)
    ]
    events = [
        create_ao_optimize_event(config, pixel_size_um=config["OPM"]["pixel_size_um"])
        for _ in positions
    ]
    for idx, event in enumerate(events):
        event.action.data["AO"]["pos_idx"] = idx
    groups = stage_position_z_groups(positions)
    assert groups == [[0, 1], [2, 3]]
    annotate_ao_positions(events, groups)
    assert [
        (e.action.data["AO"]["z_idx"], e.action.data["AO"]["logical_position_idx"])
        for e in events
    ] == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_engine_resets_chain_at_each_sequence_and_does_not_publish_failure(
    mock_instrument,
    mock_microscope,
    opm_config_factory,
    workspace_tmp_path,
    monkeypatch,
):
    """A real failed camera exposure cannot publish a new AO history entry."""
    ao = ao_settings("at xyz position", PREVIOUS_AO)
    controller = mock_instrument(
        opm_config_factory(
            mode="mirror", camera_shape=(32, 16), updates={"acq_config": {"AO": ao}}
        )
    )
    devices = mock_microscope(controller)
    core, engine = devices.core, controller.opm_engine
    sequence = MDASequence()
    seed = np.zeros_like(devices.mirror.current_coeffs)

    def optimize(output):
        event = create_ao_optimize_event(
            controller.config, output, pixel_size_um=core.getPixelSizeUm()
        )
        execute_custom_event(engine, event)
        return load_optimization_results(output / "ao_results.zarr")

    engine.setup_sequence(sequence)
    try:
        first = optimize(workspace_tmp_path / "first")
        second = optimize(workspace_tmp_path / "second")
        np.testing.assert_allclose(first["starting_coeffs"], seed)
        np.testing.assert_allclose(
            second["starting_coeffs"], first["optimal_coeffs"][-1]
        )
        retained = second["optimal_coeffs"][-1]
        assert np.any(retained != seed)

        def failed_snap():
            raise RuntimeError("camera failed")

        with monkeypatch.context() as patch:
            patch.setattr(core, "_do_snap_image", failed_snap)
            with pytest.raises(RuntimeError, match="after one recovery attempt"):
                optimize(workspace_tmp_path / "failed")
        assert not (workspace_tmp_path / "failed" / "ao_results.zarr").exists()
        np.testing.assert_allclose(
            engine._ao_corrections.initializer()["starting_mirror_coefficients"],
            retained,
        )
    finally:
        engine.teardown_sequence(sequence)
    engine.setup_sequence(sequence)
    try:
        restarted = optimize(workspace_tmp_path / "restarted")
    finally:
        engine.teardown_sequence(sequence)
    np.testing.assert_allclose(restarted["starting_coeffs"], seed)
    assert devices.measurements and all(state.clocked for state in devices.measurements)
    assert not devices.daq.running()


@pytest.mark.parametrize("policy", [USE_START, PREVIOUS_AO, PREVIOUS_Z])
def test_per_position_dispatch_uses_matching_history(
    mock_instrument,
    mock_microscope,
    opm_config_factory,
    workspace_tmp_path,
    policy,
):
    """Seed each actual per-position optimization from its correct history entry."""
    ao = ao_settings("at xyz position", policy)
    controller = mock_instrument(
        opm_config_factory(
            mode="projection", camera_shape=(32, 16), updates={"acq_config": {"AO": ao}}
        )
    )
    xyz = [(x, 0.0, z) for z in (0.0, 10.0) for x in (0.0, 20.0)]
    devices = mock_microscope(
        controller, grid_phantom(xyz, controller.mmc.getZPosition())
    )
    set_grid_aberration(devices, xyz)
    mirror, engine = devices.mirror, controller.opm_engine
    mirror.n_positions = len(xyz)
    seed = np.zeros_like(mirror.current_coeffs)
    latest = seed
    results = {}
    sequence = MDASequence()
    engine.setup_sequence(sequence)
    try:
        for t in range(2):
            for z in range(2):
                for p in range(2):
                    index = z * 2 + p
                    output = workspace_tmp_path / f"t{t}_z{z}_p{p}"
                    execute_custom_event(
                        engine,
                        create_stage_event(dict(zip("xyz", xyz[index], strict=True))),
                    )
                    event = create_ao_optimize_event(
                        controller.config,
                        output,
                        pixel_size_um=controller.mmc.getPixelSizeUm(),
                    )
                    event.action.data["AO"].update(
                        time_idx=t, z_idx=z, logical_position_idx=p, pos_idx=index
                    )
                    execute_custom_event(engine, event)
                    result = load_optimization_results(output / "ao_results.zarr")
                    expected = (
                        latest
                        if policy == PREVIOUS_AO
                        else results[t, z - 1, p]
                        if policy == PREVIOUS_Z and z
                        else seed
                    )
                    np.testing.assert_allclose(result["starting_coeffs"], expected)
                    latest = result["optimal_coeffs"][-1]
                    results[t, z, p] = latest
                    np.testing.assert_allclose(
                        mirror.positions_modal_array[index], latest
                    )
                    assert devices.measurements[-1].xyz_um == pytest.approx(
                        xyz[index], abs=0.1
                    )
    finally:
        engine.teardown_sequence(sequence)
    assert all(state.clocked for state in devices.measurements)
    assert not devices.daq.running()
