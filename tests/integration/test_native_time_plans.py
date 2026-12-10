"""Keep useq's native time schedules through OPM event planning and execution."""

import json

import pytest
from tests._fixtures import run_saved_acquisition
from useq import (
    GridFromEdges,
    MDASequence,
    MultiPhaseTimePlan,
    TDurationLoops,
    TIntervalDuration,
    TIntervalLoops,
)

from opm_v2.engine.setup_events import OPMEventBuilder


@pytest.mark.parametrize("mode", ["projection", "mirror", "stage", "timelapse"])
@pytest.mark.parametrize(
    "plan,starts",
    [
        (TIntervalDuration(interval=2, duration=5), (0, 2, 4)),
        (TDurationLoops(duration=5, loops=3), (0, 2.5, 5)),
        (
            MultiPhaseTimePlan(
                phases=[
                    TIntervalLoops(interval=0, loops=3),
                    TIntervalLoops(interval=2, loops=3),
                ]
            ),
            (0, None, None, 2, 4),
        ),
        (
            MultiPhaseTimePlan(
                phases=[
                    TIntervalLoops(interval=1, loops=3),
                    TIntervalLoops(interval=2, loops=3),
                ]
            ),
            (0, 1, 2, 4, 6),
        ),
    ],
    ids=["interval-duration", "duration-loops", "mixed-phase", "variable-phase"],
)
def test_native_time_plan_preserves_absolute_boundaries(
    mode,
    plan,
    starts,
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
):
    config = opm_config_factory(mode=mode, scan_range_um=4, camera_shape=(32, 16))
    spatial = (
        {"grid_plan": GridFromEdges(top=4, bottom=0, left=0, right=0)}
        if mode == "stage"
        else {"stage_positions": [(0, 0, 0)]}
    )
    events, handler = OPMEventBuilder(
        demo_core, config, MDASequence(**spatial, time_plan=plan)
    ).build(workspace_tmp_path / "native-time.ome.zarr")
    try:
        assert handler._index_sizes["t"] == len(starts)
        assert handler._acquisition_metadata["planned_timepoint_starts_s"] == list(
            starts
        )
        assert handler._axis_scale("t") == (starts[1] if len(starts) == 3 else None)
        repeats = handler._index_sizes["z"] if mode == "timelapse" else 1
        boundaries = [event for event in events if event.min_start_time is not None]
        assert [event.min_start_time for event in boundaries] == [
            start for start in starts if start is not None
        ] * repeats
        assert sum(bool(event.reset_event_timer) for event in events) == (
            repeats if mode == "timelapse" else 0
        )
        # The timer is attached to the first setup or exposure for the
        # corresponding timepoint, not accidentally to the preceding stack.
        expected_indices = [
            index for index, start in enumerate(starts) if start is not None
        ] * repeats
        assert [
            next(event.index["t"] for event in events[i:] if "t" in event.index)
            for i, event in enumerate(events)
            if event.min_start_time is not None
        ] == expected_indices
    finally:
        handler.close()


def test_duration_plan_from_native_qt_widget_runs_to_completion(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
):
    controller, _ = mock_app(
        opm_config_factory(
            mode="mirror",
            scan_range_um=4,
            active_channels=(1,),
            channel_powers=(25,),
            channel_exposures_ms=(10,),
            camera_shape=(32, 16),
        )
    )
    devices = mock_microscope(controller)
    started = run_saved_acquisition(
        controller,
        qtbot,
        MDASequence(
            stage_positions=[(0, 0, 0)],
            time_plan=TIntervalDuration(interval=0.5, duration=1),
        ),
        workspace_tmp_path / "duration.ome.zarr",
    )
    assert controller.data_handler._index_sizes["t"] == 3
    assert len(devices.frames) == 6
    assert [
        event.min_start_time for event in started if event.min_start_time is not None
    ] == [0, 0.5, 1.0]
    attrs = json.loads((controller.data_handler.path / "zarr.json").read_text())[
        "attributes"
    ]
    assert attrs["opm_v2"]["configuration"]["planned_timepoint_starts_s"] == [
        0,
        0.5,
        1.0,
    ]
    multiscale = attrs["ome"]["multiscales"][0]
    t_idx = next(i for i, axis in enumerate(multiscale["axes"]) if axis["name"] == "t")
    assert multiscale["axes"][t_idx]["unit"] == "second"
    assert (
        multiscale["datasets"][0]["coordinateTransformations"][0]["scale"][t_idx] == 0.5
    )
    camera_frame_recorder.assert_matches_dataset(
        controller.data_handler.path, read_tensorstore_array
    )
