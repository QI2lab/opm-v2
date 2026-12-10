"""Validate fluidics programs before compiling them to MDA events."""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class FluidicsStep:
    """One merfish3d-wfacq CSV row; time is minutes and pump is mbar."""

    round: int
    source: str
    time: float = 0.0
    pump: int = 0

    def __post_init__(self) -> None:
        """Reject unsafe or ambiguous commands, including direct API inputs."""
        if (
            not math.isfinite(self.round)
            or self.round < 0
            or int(self.round) != self.round
        ):
            raise ValueError("round must be a nonnegative integer")
        if not self.source or self.source != self.source.strip().upper():
            raise ValueError("source must be a nonempty uppercase name")
        if not math.isfinite(self.time) or self.time < 0:
            raise ValueError("time must be finite and nonnegative (minutes)")
        if not math.isfinite(self.pump) or self.pump < 0:
            raise ValueError("pump must be finite and nonnegative (mbar)")
        if int(self.pump) != self.pump:
            raise ValueError("The Elveflow adapter requires integer mbar setpoints")
        if self.command == "FLOW" and self.time <= 0:
            raise ValueError("A reagent step requires positive time")
        if self.command != "FLOW" and self.pump != 0:
            raise ValueError(f"{self.command} requires pump=0")
        if self.command in {"IMAGE", "SETUP"} and self.time != 0:
            raise ValueError(f"{self.command} requires time=0")
        object.__setattr__(self, "round", int(self.round))
        object.__setattr__(self, "pump", int(self.pump))

    @property
    def command(self) -> str:
        """Resolve RUN as a compatibility alias for IMAGE."""
        if self.source == "RUN":
            return "IMAGE"
        return self.source if self.source in {"PAUSE", "IMAGE", "SETUP"} else "FLOW"

    @property
    def duration_s(self) -> float:
        """Convert the reference CSV's minutes to MDA execution seconds."""
        return self.time * 60

    def to_dict(self) -> dict:
        """Return JSON-compatible command data for a useq CustomAction."""
        return asdict(self)


def load_fluidics_program(path: Path | str) -> tuple[FluidicsStep, ...]:
    """Load round,source,time,pump rows, preserving file order and units.

    As in merfish3d-wfacq, delimiters and column/source capitalization are
    normalized. Malformed rows fail with a line number rather than being dropped.
    Additional columns (for example reagent notes) are preserved by the original
    CSV, but do not change execution.
    """
    steps = []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        sample = stream.read(8192)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(stream, dialect=dialect)
        columns = [name.strip().lower() for name in reader.fieldnames or ()]
        required = {"round", "source", "time", "pump"}
        if len(columns) != len(set(columns)) or not required.issubset(columns):
            raise ValueError("CSV requires unique round, source, time, pump columns")
        reader.fieldnames = columns
        for row in reader:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Wrong number of fields")
                if any(not row[key].strip() for key in required):
                    raise ValueError("Required fields cannot be blank")
                steps.append(
                    FluidicsStep(
                        round=float(row["round"]),
                        source=row["source"].strip().upper(),
                        time=float(row["time"]),
                        pump=float(row["pump"]),
                    )
                )
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
    if not steps:
        raise ValueError("The fluidics program is empty")
    return tuple(steps)


def first_image_index(program: tuple[FluidicsStep, ...]) -> int:
    """Return the setup checkpoint immediately before the first IMAGE."""
    return next(
        (index for index, step in enumerate(program) if step.command == "IMAGE"),
        len(program),
    )
