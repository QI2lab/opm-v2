"""Scientific values and upstream models share one metadata conversion path."""

from enum import Enum
from types import MappingProxyType

import numpy as np
import pytest
from useq import MDAEvent

from opm_v2.utils.metadata_serialization import json_metadata


class Mode(Enum):
    MIRROR = "mirror"


def test_metadata_retains_native_scientific_values_and_upstream_models(tmp_path):
    values = np.array([[1, 2], [3, 4]])
    metadata = MappingProxyType(
        {
            "array": values,
            "flags": (np.bool_(True), np.float32(1.25)),
            "mode": Mode.MIRROR,
            "event": MDAEvent(index={"p": 2}, exposure=10),
            "path": tmp_path,
        }
    )
    converted = json_metadata(metadata)
    assert converted == {
        "array": [[1, 2], [3, 4]],
        "flags": [True, 1.25],
        "mode": "mirror",
        "event": {"index": {"p": 2}, "exposure": 10.0},
        "path": str(tmp_path),
    }
    converted["array"][0][0] = 99
    assert values[0, 0] == 1


@pytest.mark.parametrize("value", [object(), b"diagnostic"])
def test_only_acquisition_metadata_may_stringify_unknown_values(value):
    with pytest.raises(TypeError, match="not JSON serializable"):
        json_metadata({"value": value})
    assert json_metadata({"value": value}, stringify_unknown=True) == {
        "value": str(value)
    }
