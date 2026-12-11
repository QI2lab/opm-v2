"""Check MDA compilation boundaries without executing hardware."""

from unittest.mock import MagicMock, patch

import pytest
from tests._fixtures import workspace_tmp_path as workspace_tmp_path
from useq import MDAEvent, MDASequence

from opm_v2.engine.iterative_events import (
    ACTION_FLUIDICS,
    ACTION_IMAGE_END,
    build_iterative_events,
    segment_end,
)
from opm_v2.handlers.iterative_data_handler import ITERATIVE_METADATA_KEY
from opm_v2.utils.fluidics_program import FluidicsStep


def test_setup_segment_requires_no_imaging_plan_or_output():
    program = (
        FluidicsStep(1, "B01", 0.5, 100),
        FluidicsStep(1, "SETUP"),
        FluidicsStep(1, "IMAGE"),
    )
    assert segment_end(program, 0) == 2
    events, handler = build_iterative_events(
        MagicMock(), {}, None, program, start=0, end=2, output=None
    )
    assert handler is None
    assert [event.action.name for event in events] == [ACTION_FLUIDICS] * 2
    assert [event.action.data["source"] for event in events] == ["B01", "SETUP"]
    assert events[0].action.data["time"] == 0.5
    with pytest.raises(ValueError, match="SETUP ends"):
        build_iterative_events(
            MagicMock(), {}, None, program, start=0, end=3, output=None
        )


def test_images_reuse_native_indices_and_reset_the_event_clock(workspace_tmp_path):
    program = (FluidicsStep(1, "IMAGE"), FluidicsStep(2, "RUN"))
    sequence = MDASequence(time_plan={"loops": 2, "interval": 1})
    native = [
        MDAEvent(index={"t": t, "c": 0, "p": 0}, min_start_time=t) for t in range(2)
    ]
    writers = [MagicMock(), MagicMock()]
    config = {"acq_config": {"opm_mode": "projection"}}
    with patch("opm_v2.engine.iterative_events.OPMEventBuilder") as builder:
        builder.return_value.build.side_effect = [
            (native, writer) for writer in writers
        ]
        events, handler = build_iterative_events(
            MagicMock(),
            config,
            sequence,
            program,
            start=0,
            end=2,
            output=workspace_tmp_path / "images.ome.zarr",
        )
    assert set(handler.handlers) == {1, 2}
    images = [event for event in events if event.action.type != "custom"]
    assert [event.index["t"] for event in images] == [0, 1, 0, 1]
    assert [event.metadata[ITERATIVE_METADATA_KEY]["round"] for event in images] == [
        1,
        1,
        2,
        2,
    ]
    assert [event.min_start_time for event in images] == [0, 1, 0, 1]
    assert sum(event.reset_event_timer for event in events) == 2
    assert (
        sum(
            event.action.name == ACTION_IMAGE_END
            for event in events
            if event.action.type == "custom"
        )
        == 2
    )
    assert all(call.args[2] is sequence for call in builder.call_args_list)
    assert "iterative_experiment" not in config
    assert not native[0].metadata


def test_duplicate_image_rounds_fail_before_the_first_reagent():
    program = (
        FluidicsStep(1, "B01", 1, 100),
        FluidicsStep(1, "IMAGE"),
        FluidicsStep(1, "RUN"),
    )
    with pytest.raises(ValueError, match="at most one IMAGE"):
        build_iterative_events(
            MagicMock(), {}, None, program, start=0, end=1, output=None
        )


def test_planning_failure_aborts_prepared_writers(workspace_tmp_path):
    program = (FluidicsStep(1, "IMAGE"), FluidicsStep(2, "IMAGE"))
    writer = MagicMock()
    error = ValueError("invalid geometry")
    with patch("opm_v2.engine.iterative_events.OPMEventBuilder") as builder:
        builder.return_value.build.side_effect = [([MDAEvent()], writer), error]
        with pytest.raises(ValueError, match="invalid geometry"):
            build_iterative_events(
                MagicMock(),
                {},
                MDASequence(),
                program,
                start=0,
                end=2,
                output=workspace_tmp_path / "images.ome.zarr",
            )
    writer.abort_dispatch.assert_called_once_with(error)
