"""Normalize scientific metadata for JSON and Zarr attributes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from typing import TYPE_CHECKING

import numpy as np
from pymmcore_plus.metadata import to_builtins

if TYPE_CHECKING:
    from typing import Any


def json_metadata(value: Any, *, stringify_unknown: bool = False) -> Any:
    """Extend MMCore's serializer with NumPy arrays and paths.

    AO records are strict; the acquisition writer can retain diagnostic values
    that have no JSON representation as strings.

    Parameters
    ----------
    value : Any
        Metadata to convert recursively to JSON-compatible values.
    stringify_unknown : bool
        Permit a string representation of otherwise unsupported objects.

    Returns
    -------
    Any
        JSON-compatible metadata.
    """
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, PathLike):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): json_metadata(item, stringify_unknown=stringify_unknown)
            for key, item in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            json_metadata(item, stringify_unknown=stringify_unknown) for item in value
        ]
    if type(value) in (str, int, float, bool, type(None)):
        return value
    if not isinstance(value, (bytes, bytearray)):
        try:
            converted = to_builtins(value)
        except (NotImplementedError, TypeError, ValueError):
            pass
        else:
            if converted is not value:
                return json_metadata(converted, stringify_unknown=stringify_unknown)
    if stringify_unknown:
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
