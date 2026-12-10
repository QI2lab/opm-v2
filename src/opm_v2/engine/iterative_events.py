"""Compile fluidics and standard OPM imaging into one upstream MDA stream."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

from useq import CustomAction, MDAEvent

from opm_v2.engine.opm_custom_events import ACTION_FLUIDICS, ACTION_IMAGE_END
from opm_v2.engine.setup_events import OPMEventBuilder
from opm_v2.handlers.iterative_data_handler import (
    ITERATIVE_METADATA_KEY,
    IterativeDataHandler,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pymmcore_plus import CMMCorePlus
    from useq import MDASequence

    from opm_v2.utils.fluidics_program import FluidicsStep


def segment_end(program: tuple[FluidicsStep, ...], start: int) -> int:
    """Stop after SETUP so the MDA worker releases imaging controls."""
    return next(
        (
            index + 1
            for index in range(start, len(program))
            if program[index].command == "SETUP"
        ),
        len(program),
    )


def build_iterative_events(
    mmc: CMMCorePlus,
    config: dict,
    sequence: MDASequence | None,
    program: tuple[FluidicsStep, ...],
    *,
    start: int,
    end: int,
    output: Path | None,
) -> tuple[list[MDAEvent], IterativeDataHandler | None]:
    """Compile a checkpoint segment, reusing OPMEventBuilder for each IMAGE.

    The same frozen MDA plan is repeated for every IMAGE. Native time plans
    restart at each IMAGE; they are never repurposed as a fluidics-round axis.
    """
    if not 0 <= start < end <= len(program):
        raise ValueError("No fluidics steps remain in the selected segment")
    if end > segment_end(program, start):
        raise ValueError(
            "SETUP ends the MDA segment; resume with a new imaging snapshot"
        )
    image_rounds = [step.round for step in program if step.command == "IMAGE"]
    if len(image_rounds) != len(set(image_rounds)):
        raise ValueError("Use at most one IMAGE/RUN per round label")
    events: list[MDAEvent] = []
    handlers = {}
    try:
        for row_index in range(start, end):
            step = program[row_index]
            metadata = {
                ITERATIVE_METADATA_KEY: {
                    "round": step.round,
                    "program_row": row_index,
                    "pump_units": "uL/min",
                    "time_units": "minutes",
                }
            }
            events.append(
                MDAEvent(
                    action=CustomAction(name=ACTION_FLUIDICS, data=step.to_dict()),
                    metadata=deepcopy(metadata),
                    reset_event_timer=step.command == "IMAGE",
                )
            )
            if step.command != "IMAGE":
                continue
            if sequence is None or output is None:
                raise ValueError("IMAGE requires a saved OPM MDA imaging plan")
            round_config = deepcopy(config)
            round_config["iterative_experiment"] = {
                "round": step.round,
                "program": [item.to_dict() for item in program],
                "segment_start": start,
                "segment_end": end,
                "pump_units": "uL/min",
                "time_units": "minutes",
            }
            round_output = output.parent / f"round_{step.round:04}" / output.name
            round_output.parent.mkdir(parents=True, exist_ok=True)
            imaging_events, handler = OPMEventBuilder(
                mmc, round_config, sequence
            ).build(output=round_output)
            handlers[step.round] = handler
            for event in imaging_events:
                events.append(
                    event.model_copy(
                        update={"metadata": {**event.metadata, **deepcopy(metadata)}}
                    )
                )
            events.append(
                MDAEvent(
                    action=CustomAction(
                        name=ACTION_IMAGE_END, data={"round": step.round}
                    ),
                    metadata=deepcopy(metadata),
                )
            )
    except Exception as exc:
        for handler in handlers.values():
            handler.abort_dispatch(exc)
        raise
    return events, IterativeDataHandler(handlers) if handlers else None
