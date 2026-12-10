"""Keep event generation separate from active microscope state."""

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from useq import MDASequence

from opm_v2.engine.opm_custom_events import (
    ACQUISITION_STATE_METADATA_KEY,
    ACTION_MIRROR_MOVE,
)
from opm_v2.engine.setup_events import OPMEventBuilder, setup_optimizenow
from opm_v2.hardware.AOMirror import AOMirror
from opm_v2.utils import script_io


@pytest.mark.parametrize("mode", ["mirror", "timelapse"])
@pytest.mark.parametrize("scan_range_um", [0.0, 4.0])
@pytest.mark.parametrize("valid_output", [True, False])
def test_scan_planning_preserves_running_daq_and_existing_ao_slots(
    mode,
    scan_range_um,
    valid_output,
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    physical_daq,
):
    daq, driver = physical_daq
    daq.set_mirror_neutral_position(image_mirror_v=0.25)
    daq.set_acquisition_params(
        scan_type="projection",
        channel_states=[False, True, False, False, False],
        image_mirror_range_um=12.0,
        image_mirror_step_um=0.6,
        exposure_ms=75,
    )
    daq.prepare_waveforms()
    daq.start_waveform_playback()
    signature = daq._acquisition_signature()
    analog, digital = daq.analog_waveform, daq.digital_waveform
    commands = list(driver.commands)
    mirror = AOMirror(simulate=True, n_positions=3)
    mirror.positions_modal_array[:] = 0.1
    mirror.positions_voltage_array[:] = 0.02
    old_coeffs = mirror.positions_modal_array.copy()
    old_voltage = mirror.positions_voltage_array.copy()
    mirror.output_path = workspace_tmp_path / "previous"

    config = opm_config_factory(
        mode=mode,
        scan_range_um=scan_range_um,
        scan_axis_step_um=0.8,
        updates={"acq_config": {"AO": {"ao_mode": "at xyz position"}}},
    )
    sequence = MDASequence(
        stage_positions=[(0, 0, 0), (10, 20, 0)],
        time_plan={"loops": 2, "interval": 0.25},
    )
    builder = OPMEventBuilder(demo_core, config, sequence)
    if valid_output:
        events, handler = builder.build(workspace_tmp_path / "planned.ome.zarr")
        assert events[0].metadata[ACQUISITION_STATE_METADATA_KEY] == {
            "output_directory": str(workspace_tmp_path),
            "position_count": 2,
        }
        assert handler._index_sizes["z"] == (5 if scan_range_um else 1)
        if mode == "timelapse" and scan_range_um:
            voltages = [
                event.action.data["DAQ"]["image_mirror_v"]
                for event in events
                if getattr(event.action, "name", None) == ACTION_MIRROR_MOVE
            ]
            expected = 0.25 + np.arange(-2, 3) * 0.8 * daq.image_mirror_calibration
            np.testing.assert_allclose(voltages, np.tile(expected, 2))
        handler.close()
    else:
        with pytest.raises(ValueError, match="modify save path"):
            builder.build(workspace_tmp_path / "invalid.tiff")

    assert daq.running() and daq.programmed()
    assert daq._acquisition_signature() == signature
    np.testing.assert_array_equal(daq.analog_waveform, analog)
    np.testing.assert_array_equal(daq.digital_waveform, digital)
    assert driver.commands == commands
    assert mirror.n_positions == 3
    np.testing.assert_array_equal(mirror.positions_modal_array, old_coeffs)
    np.testing.assert_array_equal(mirror.positions_voltage_array, old_voltage)
    assert mirror.output_path == workspace_tmp_path / "previous"


def test_optimize_now_reserves_its_own_result_directory(
    opm_config_factory, monkeypatch
):
    frozen = datetime(2026, 1, 1, 12, 0, 0)
    monkeypatch.setattr(script_io, "datetime", SimpleNamespace(now=lambda: frozen))
    config = opm_config_factory(
        mode="mirror", updates={"acq_config": {"AO": {"ao_mode": "optimize now"}}}
    )
    (first,), _ = setup_optimizenow(
        config, pixel_size_um=config["OPM"]["pixel_size_um"]
    )
    (second,), _ = setup_optimizenow(
        config, pixel_size_um=config["OPM"]["pixel_size_um"]
    )
    directories = [
        Path(event.action.data["AO"]["output_path"]) for event in (first, second)
    ]
    assert directories[0].is_dir() and directories[1].is_dir()
    assert directories[1].name == directories[0].name + "_01"
    for event, directory in zip((first, second), directories, strict=True):
        assert event.metadata[ACQUISITION_STATE_METADATA_KEY] == {
            "output_directory": str(directory),
            "position_count": 1,
        }
