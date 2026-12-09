"""Shared output-directory and file I/O."""

from __future__ import annotations

import json
import os
from datetime import datetime
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np
import tensorstore as ts


def local_storage_path(path: Path) -> Path:
    """Use Windows extended-length paths for nested storage filenames."""
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def discover_ao_results(root: Path) -> list[Path]:
    """Find sorted AO result stores below a grid acquisition directory.

    Raises
    ------
    FileNotFoundError
        If the directory is missing or contains no ``ao_results.zarr`` stores.
    """
    if not root.exists():
        raise FileNotFoundError(root)
    paths = sorted(root.rglob("ao_results.zarr"))
    if not paths:
        raise FileNotFoundError(f"No ao_results.zarr stores found below {root}")
    return paths


def create_run_directory(parent: Path, name: str) -> Path:
    """Reserve a new timestamped directory without reusing an earlier run.

    Parameters
    ----------
    parent : Path
        User-selected output directory.
    name : str
        Acquisition or optimization name.

    Returns
    -------
    Path
        Newly created directory; same-second collisions receive a numeric suffix.
    """
    parent.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d_%H%M%S}_{name}"
    for index in count():
        directory = parent / (stem if index == 0 else f"{stem}_{index:02d}")
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory


def load_json(path: Path) -> Any:
    """Load a JSON document.

    Parameters
    ----------
    path : Path
        JSON document path.

    Returns
    -------
    Any
        Parsed JSON value.
    """
    return json.loads(path.read_text())


def save_json(value: Any, path: Path) -> Path:
    """Write a JSON document, creating its parent directory.

    Parameters
    ----------
    value : Any
        JSON-serializable value.
    path : Path
        Destination document path.

    Returns
    -------
    Path
        Written destination path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=4))
    return path


def load_tensorstore(path: Path) -> np.ndarray:
    """Materialize a Zarr v3 array through TensorStore.

    Parameters
    ----------
    path : Path
        Path to a Zarr v3 array node, such as ``dataset.zarr/0``.

    Returns
    -------
    numpy.ndarray
        Materialized array.
    """
    store = ts.open(
        {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": str(path)},
        },
        open=True,
    ).result()
    return np.asarray(store.read().result())
