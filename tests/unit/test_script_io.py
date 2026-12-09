"""Check local storage path handling."""

import os
from pathlib import Path

from opm_v2.utils.script_io import local_storage_path


def test_local_storage_path(tmp_path):
    """Normalize local Windows paths without changing their destination."""
    path = tmp_path / "nested" / ".." / "data.zarr"
    actual = local_storage_path(path)
    if os.name == "nt":
        assert actual == Path("\\\\?\\" + os.path.abspath(path))
        assert local_storage_path(actual) == actual
        assert local_storage_path(Path(r"\\server\share\data.zarr")) == Path(
            r"\\?\UNC\server\share\data.zarr"
        )
    else:
        assert actual == path
