"""Route an iterative MDA stream to the existing per-round OPM writers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    import numpy as np
    from useq import MDAEvent, MDASequence

    from opm_v2.handlers.opm_data_handler import OpmDataHandler

ITERATIVE_METADATA_KEY = "opm_iterative"


class IterativeDataHandler:
    """Reuse OpmDataHandler's storage, manifests, retries, and live preview."""

    def __init__(self, handlers: dict[int, OpmDataHandler]) -> None:
        """Keep the prepared writers keyed by CSV round label."""
        self.handlers = handlers
        self._started: set[int] = set()
        self._finished: set[int] = set()
        self._preview_round = next(iter(handlers))
        self._summary: dict = {}
        self._is_finalized = False

    @property
    def path(self) -> Path:
        """Return the dataset currently shown in the MDA preview."""
        return self.handlers[self._preview_round].path

    def set_finish_reason_getter(self, getter: Callable[[], object]) -> None:
        """Give each unfinished writer the native runner's terminal reason."""
        for handler in self.handlers.values():
            handler.set_finish_reason_getter(getter)

    def sequenceStarted(self, _sequence: MDASequence, meta: dict) -> None:
        """Keep upstream summary metadata without opening future image rounds."""
        self._summary = dict(meta or {})

    def begin_round(self, round_id: int) -> None:
        """Start the selected writer at its IMAGE custom action."""
        self.handlers[round_id].sequenceStarted(None, self._summary)
        self._started.add(round_id)

    def frameReady(self, frame: np.ndarray, event: MDAEvent, meta: dict) -> None:
        """Route frames without changing their native time/channel/space indices."""
        round_id = int(event.metadata[ITERATIVE_METADATA_KEY]["round"])
        self.handlers[round_id].frameReady(frame, event, meta)
        self._preview_round = round_id

    def finish_round(self, round_id: int) -> None:
        """Drain the upstream writer relay before closing a completed round.

        The engine invokes this at an MDA action after the last camera event.
        This also surfaces asynchronous write failures on the MDA worker before
        the next reagent step can start.
        """
        handler = self.handlers[round_id]
        handler._wait_for_saved_frame_count(handler._frame_count)
        handler.set_finish_reason_getter(lambda: "completed")
        handler.sequenceFinished(None)
        self._finished.add(round_id)

    def prepare_tile_retry(
        self, events: Sequence[MDAEvent], attempt: int, received_frames: int | None
    ) -> None:
        """Delegate a failed tile to its own round's existing retry support."""
        round_id = int(events[0].metadata[ITERATIVE_METADATA_KEY]["round"])
        self.handlers[round_id].prepare_tile_retry(events, attempt, received_frames)

    def sequenceCanceled(self, _sequence: MDASequence | None) -> None:
        """Mark remaining rounds canceled while retaining completed datasets."""
        for round_id, handler in self.handlers.items():
            if round_id not in self._finished:
                handler.sequenceCanceled(None)

    def sequenceFinished(self, _sequence: MDASequence | None) -> None:
        """Finalize remaining writers using the actual native finish reason."""
        self.finalize_pending()

    def finalize_pending(self) -> None:
        """Provide the same post-worker fallback as a normal OPM acquisition."""
        for round_id, handler in self.handlers.items():
            if round_id not in self._finished:
                handler.finalize_pending()
        self._is_finalized = True

    def abort_dispatch(self, error: Exception) -> None:
        """Terminate every prepared manifest after an unsuccessful dispatch."""
        for handler in self.handlers.values():
            handler.abort_dispatch(error)

    def close(self) -> None:
        """Close every open stream, including after a partial experiment."""
        errors = []
        for handler in self.handlers.values():
            try:
                handler.close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("Could not close iterative image writers", errors)

    def get_view(self) -> Any | None:
        """Return the current round's native OME-Zarr live view."""
        return self.handlers[self._preview_round].get_view()

    def get_preview_state(self) -> tuple[int, dict[str, int]]:
        """Return experiment frame count and the current round's native index."""
        total = sum(
            handler.get_preview_state()[0] for handler in self.handlers.values()
        )
        return total, self.handlers[self._preview_round].get_preview_state()[1]
