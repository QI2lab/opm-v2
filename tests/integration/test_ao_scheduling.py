"""Check AO measurement, correction reuse, and frame order in planned acquisitions."""

import pytest
from useq import CustomAction, GridFromEdges, MDASequence

from opm_v2.engine.opm_custom_events import (
    ACTION_AO_GRID,
    ACTION_AO_OPTIMIZE,
    ACTION_DAQ,
    ACTION_O2O3_AUTOFOCUS,
    ACTION_STAGE_MOVE,
)
from opm_v2.engine.setup_events import OPMEventBuilder


@pytest.mark.parametrize("ao_daq", ["projection", "confocal projection"])
@pytest.mark.parametrize("mode", ["projection", "mirror", "stage"])
@pytest.mark.parametrize(
    "ao_mode",
    [
        "once at start",
        "at timepoints",
        "at xyz position",
        "grid at start",
        "grid at timepoints",
    ],
)
def test_ao_schedule_and_camera_order(
    mode,
    ao_mode,
    ao_daq,
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
):
    config = opm_config_factory(
        mode=mode,
        active_channels=(1, 3),
        channel_powers=(23, 41),
        camera_shape=(32, 16),
        updates={
            "acq_config": {
                "AO": {
                    "ao_mode": ao_mode,
                    "daq_mode": ao_daq,
                    "image_mirror_range_um": 16,
                    "num_scan_positions": 2,
                    "num_tile_positions": 2,
                },
                "confocal_ao": {"width_rows": 8, "sweep_ms": 10},
                "stage_scan": {"max_stage_scan_range_um": 100},
            }
        },
    )
    sequence = MDASequence(
        grid_plan=GridFromEdges(left=10, right=70, bottom=20, top=28),
        time_plan={"interval": 0.25, "loops": 7},
        axis_order="tpcz",
    )
    events, handler = OPMEventBuilder(demo_core, config, sequence).build(
        workspace_tmp_path / "schedule.ome.zarr", mode=mode
    )
    n_positions = handler._index_sizes["p"]
    n_planes = handler._index_sizes.get("z", 1)
    assert n_positions > 1
    assert handler._index_sizes["c"] == 2
    assert handler._index_sizes["t"] == 7

    is_grid = "grid" in ao_mode
    action_name = ACTION_AO_GRID if is_grid else ACTION_AO_OPTIMIZE
    apply_key = "apply_ao_map" if is_grid else "apply_existing"
    timed_indices = [
        i for i, event in enumerate(events) if event.min_start_time is not None
    ]
    assert timed_indices[0] == 0
    assert [events[i].min_start_time for i in timed_indices] == [
        t * 0.25 for t in range(7)
    ]

    # Include every frame so an AO action inserted inside a tile is also detected.
    for t, (start, end) in enumerate(
        zip(timed_indices, [*timed_indices[1:], len(events)], strict=True)
    ):
        actual = []
        for event in events[start:end]:
            if isinstance(event.action, CustomAction):
                if event.action.name == action_name:
                    payload = event.action.data["AO"]
                    if payload[apply_key]:
                        actual.append(("apply", payload["pos_idx"]))
                    else:
                        settings = payload["ao_dict"] if is_grid else payload
                        assert settings["daq_mode"] == ao_daq
                        assert ("confocal" in settings) == (
                            ao_daq == "confocal projection"
                        )
                        actual.append(
                            ("optimize", payload["time_idx"], payload["pos_idx"])
                        )
                continue
            daq = event.metadata["DAQ"]
            assert daq["laser_powers"] == [0, 23, 0, 41, 0]
            assert daq["current_channel"] == ("488nm", "637nm")[event.index["c"]]
            assert event.exposure == 10
            actual.append(
                (
                    "image",
                    event.index["t"],
                    event.index["p"],
                    event.index.get("z", 0),
                    event.index["c"],
                )
            )

        expected = []
        if ao_mode.endswith("at start") and t == 0:
            expected.append(("optimize", 0, 0))
        if ao_mode.endswith("at timepoints") and (mode != "projection" or t % 6 == 0):
            expected.append(("optimize", t, 0))
        for p in range(n_positions):
            if ao_mode == "at xyz position" and t == 0:
                expected.append(("optimize", 0, p))
            if is_grid or ao_mode == "at xyz position" or mode != "projection":
                expected.append(
                    ("apply", p if is_grid or ao_mode == "at xyz position" else 0)
                )
            expected.extend(
                ("image", t, p, z, c) for z in range(n_planes) for c in range(2)
            )
        assert actual == expected
    handler.close()


@pytest.mark.parametrize("mode", ["projection", "mirror"])
@pytest.mark.parametrize("interval", [0.0, 0.25])
def test_initial_focus_ao_and_daq_follow_physical_scan_order(
    mode,
    interval,
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
):
    config = opm_config_factory(
        mode=mode,
        updates={
            "acq_config": {
                "o2o3_mode": "once at start",
                "AO": {"ao_mode": "once at start"},
            }
        },
    )
    positions = [(10, 20, 30), (15, 25, 30), (20, 30, 30)]
    sequence = MDASequence(
        stage_positions=positions, time_plan={"interval": interval, "loops": 2}
    )
    events, handler = OPMEventBuilder(demo_core, config, sequence).build(
        workspace_tmp_path / "initial.ome.zarr", mode=mode
    )
    first_image = next(i for i, event in enumerate(events) if event.index)
    initial = events[:first_image]
    actions = [event.action.name for event in initial]
    moves = [
        (event.x_pos, event.y_pos, event.z_pos)
        for event in initial
        if event.action.name == ACTION_STAGE_MOVE
    ]
    if mode == "projection":
        assert actions == [
            ACTION_O2O3_AUTOFOCUS,
            ACTION_STAGE_MOVE,
            ACTION_AO_OPTIMIZE,
            ACTION_STAGE_MOVE,
            ACTION_STAGE_MOVE,
            ACTION_DAQ,
        ]
        assert moves == [positions[1], positions[0], positions[0]]
    else:
        assert actions == [
            ACTION_STAGE_MOVE,
            ACTION_O2O3_AUTOFOCUS,
            ACTION_AO_OPTIMIZE,
            ACTION_AO_OPTIMIZE,
            ACTION_DAQ,
        ]
        assert moves == [positions[0]]
        assert initial[3].action.data["AO"]["apply_existing"]
    n_daq = sum(getattr(event.action, "name", None) == ACTION_DAQ for event in events)
    assert n_daq == len(positions) * (2 if mode == "projection" or interval else 1)
    handler.close()
