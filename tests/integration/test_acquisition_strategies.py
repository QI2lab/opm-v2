"""Parameterize every OPM mode across native and Stage Explorer plans."""

from __future__ import annotations

import numpy as np
import pytest
from pymmcore_gui._qt.QtCore import Qt
from tests._fixtures import run_saved_acquisition
from useq import CustomAction, GridFromEdges, MDASequence

from opm_v2.engine.opm_custom_events import ACTION_DAQ
from opm_v2.engine.setup_events import (
    setup_mirrorscan,
    setup_projection,
    setup_stagescan,
    setup_timelapse,
)

_BUILDERS = {
    "projection": setup_projection,
    "mirror": setup_mirrorscan,
    "stage": setup_stagescan,
    "timelapse": setup_timelapse,
}
_AXIS_ORDERS = {
    "projection": "pc",
    "mirror": "pzc",
    "stage": "pzc",
    "timelapse": "pztc",
}
_STAGE_SINGLE_REGION_STRATEGIES = {
    "stage_explorer_single_no_coverslip",
    "stage_explorer_single_coverslip",
}


def _unsupported_expectation(mode: str, strategy_name: str) -> str | None:
    """Return the expected refusal message for an invalid mode/plan pair."""
    if mode == "stage" and strategy_name.startswith("literal_"):
        return "requires ROI regions"
    if mode == "stage" and strategy_name.startswith("stage_explorer_multiple_"):
        return "supports exactly one"
    return None


def _matching_region(
    x_um: float,
    y_um: float,
    region_expectations,
):
    """Return the region containing a logical stage position.

    Returns
    -------
    tuple
        Region index, physical bounds, and fitted coverslip plane.

    Raises
    ------
    AssertionError
        If the generated position falls outside every exported region.
    """
    for region_index, (bounds, plane) in enumerate(region_expectations):
        x_min, x_max, y_min, y_max, _z_anchor = bounds
        if (
            x_min - 1e-6 <= x_um <= x_max + 1e-6
            and y_min - 1e-6 <= y_um <= y_max + 1e-6
        ):
            return region_index, bounds, plane
    raise AssertionError(f"Position ({x_um}, {y_um}) was outside every exported ROI")


def test_every_mode_spatial_plan_combination(
    acquisition_mode,
    spatial_plan_strategy,
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    mock_app,
    mock_microscope,
    qtbot,
    camera_frame_recorder,
    read_tensorstore_array,
    caplog,
) -> None:
    """Execute every valid spatial plan and reject incompatible GUI selections."""
    mode = acquisition_mode
    strategy = spatial_plan_strategy
    sequence, region_expectations = strategy.build(
        axis_order=_AXIS_ORDERS[mode],
        include_time=mode == "timelapse",
    )
    # Exercise the same native useq/Pydantic round trip used by the MDA widget's
    # JSON save/load controls before any OPM translation occurs.
    sequence = type(sequence).model_validate_json(sequence.model_dump_json())
    config = opm_config_factory(
        mode=mode,
        active_channels=(0,),
        channel_powers=(10.0,),
        channel_exposures_ms=(10.0,),
        camera_shape=(64, 32),
        scan_range_um=4.0,
        scan_axis_step_um=2.0,
        updates={"acq_config": {"stage_scan": {"max_stage_scan_range_um": 100.0}}},
    )
    output = workspace_tmp_path / "spatial.ome.zarr"
    unsupported_expectation = _unsupported_expectation(mode, strategy.name)
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)

    if unsupported_expectation is not None:
        controller.mda_widget.setValue(sequence)
        controller.mda_widget.save_info.setValue(output)
        qtbot.mouseClick(
            controller.opm_settings_widget.run_button, Qt.MouseButton.LeftButton
        )
        assert unsupported_expectation in caplog.text
        assert not controller._acquisition_is_running()
        assert controller.data_handler is None
        assert (
            not devices.frames
            and not devices.sequence_attempts
            and not devices.daq.running()
        )
        return

    run_saved_acquisition(controller, qtbot, sequence, output)
    handler = controller.data_handler
    recorder = camera_frame_recorder
    image_events = recorder.events
    recorder.assert_matches_dataset(handler.path, read_tensorstore_array)
    assert len(devices.frames) == len(image_events)
    for state, event in zip(devices.frames, image_events, strict=True):
        stage = event.metadata["Stage"]["physical_stage_command_um"]
        np.testing.assert_allclose(
            state.xyz_um, [stage[axis] for axis in "xyz"], atol=0.15
        )
        assert state.clocked and list(np.flatnonzero(state.clock.rising)) == [0]
    assert image_events
    assert handler._index_sizes["p"] >= 1
    assert sorted({event.index["p"] for event in image_events}) == list(
        range(handler._index_sizes["p"])
    )
    spatial_summary = handler._acquisition_metadata["resolved_spatial_plan"]
    assert (
        spatial_summary["resolved_stage_positions"]["count"]
        == handler._index_sizes["p"]
    )
    if strategy.kind == "stage_explorer":
        expected_source = (
            "stage_explorer_metadata" if strategy.with_coverslip else "flat_parent_z"
        )
        assert spatial_summary["coverslip_source"] == expected_source
        if strategy.with_coverslip:
            assert all(
                region["coverslip_plane"] is not None
                for region in spatial_summary["regions"]
            )
    if strategy.kind == "literal":
        assert handler._index_sizes["p"] == strategy.position_count
    elif strategy.kind == "stage_explorer":
        represented_regions: set[int] = set()
        first_event_by_position = {}
        for event in image_events:
            first_event_by_position.setdefault(event.index["p"], event)
        for event in first_event_by_position.values():
            stage = event.metadata["Stage"]
            region_index, bounds, plane = _matching_region(
                float(stage["x_pos"]), float(stage["y_pos"]), region_expectations
            )
            represented_regions.add(region_index)
            expected_z = (
                plane.z_at(stage["x_pos"], stage["y_pos"])
                if strategy.with_coverslip
                else bounds[4]
            )
            assert stage["z_pos"] == pytest.approx(expected_z, abs=0.01)
        assert represented_regions == set(range(strategy.position_count))
    if mode == "stage":
        assert (
            strategy.name == "native_grid"
            or strategy.name in _STAGE_SINGLE_REGION_STRATEGIES
        )
        assert len(devices.scan_starts) == handler._index_sizes["p"]
    else:
        assert not devices.scan_starts
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()


@pytest.mark.parametrize(
    "mode,scan_range_um",
    [
        ("projection", 7),
        ("mirror", 4),
        ("mirror", 0),
        ("stage", 4),
        ("timelapse", 4),
        ("timelapse", 0),
    ],
)
def test_imaging_metadata_matches_daq_plan(
    mode,
    scan_range_um,
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
):
    """Preserve physical channel indices and odd, off-center camera crops."""
    config = opm_config_factory(
        mode=mode,
        active_channels=(1, 4),
        channel_powers=(23, 41),
        channel_exposures_ms=(20, 20),
        camera_shape=(63, 31),
        scan_range_um=scan_range_um,
        updates={"acq_config": {"camera_roi": {"center_x": 101, "center_y": 103}}},
    )
    sequence = MDASequence(
        # A static sheet supports point acquisitions, not volume tiling.
        grid_plan=GridFromEdges(bottom=0, top=4, left=0, right=0)
        if scan_range_um
        else None,
        stage_positions=[] if scan_range_um else [(0, 0, 0), (0, 4, 0)],
        time_plan={"loops": 2, "interval": 0.25},
    )
    events, handler = _BUILDERS[mode](
        demo_core, config, sequence, workspace_tmp_path / "camera.ome.zarr"
    )
    height = (
        int(scan_range_um / round(demo_core.getPixelSizeUm(), 3))
        if mode == "projection"
        else 31
    )
    roi = [101 - 63 // 2, 103 - height // 2, 63, height]
    names = (config["OPM"]["channel_ids"][1], config["OPM"]["channel_ids"][4])
    daq = None
    image_count = 0
    previous_image = None
    try:
        for event in events:
            if isinstance(event.action, CustomAction):
                if event.action.name == ACTION_DAQ:
                    daq = event.action.data
                    assert daq["Camera"]["camera_crop"] == roi
                continue
            assert daq is not None
            image_count += 1
            camera = event.metadata["Camera"]
            assert [camera["camera_center_x"], camera["camera_center_y"]] == (
                roi[:2] if mode == "stage" else [101, 103]
            )
            assert [camera["camera_crop_x"], camera["camera_crop_y"]] == roi[2:]
            metadata = event.metadata["DAQ"]
            assert metadata["mode"] == daq["DAQ"]["mode"]
            assert metadata["channel_states"] == [False, True, False, False, True]
            assert metadata["laser_powers"] == [0, 23, 0, 0, 41]
            assert metadata["current_channel"] == names[event.index["c"]]
            assert metadata["interleaved"] is True
            assert (
                metadata["exposure_channels_ms"] == daq["Camera"]["exposure_channels"]
            )
            assert event.exposure == camera["exposure_ms"] == 20
            if event.index["c"] == 1:
                assert previous_image.index["c"] == 0
                assert {k: v for k, v in event.index.items() if k != "c"} == {
                    k: v for k, v in previous_image.index.items() if k != "c"
                }
                assert (
                    event.metadata["Stage"]["physical_stage_command_um"]
                    is not previous_image.metadata["Stage"]["physical_stage_command_um"]
                )
                assert (
                    metadata["channel_states"]
                    is not previous_image.metadata["DAQ"]["channel_states"]
                )
            previous_image = event
        assert image_count > 0
    finally:
        handler.close()


@pytest.mark.parametrize(
    "mode,error",
    [
        ("mirror", "At least one stage position"),
        ("timelapse", "produced no stage positions"),
    ],
)
def test_zero_sweep_cannot_tile_volume_grid(
    mode,
    error,
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
):
    config = opm_config_factory(mode=mode, scan_range_um=0)
    sequence = MDASequence(
        grid_plan=GridFromEdges(bottom=0, top=4, left=0, right=4),
        time_plan={"loops": 2, "interval": 0.25},
    )
    with pytest.raises(ValueError, match=error):
        _BUILDERS[mode](
            demo_core, config, sequence, workspace_tmp_path / "grid.ome.zarr"
        )
