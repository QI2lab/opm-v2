"""Run saved acquisitions through Qt, the camera clock, optics, and OME-Zarr."""

import json
from itertools import product

import numpy as np
import pytest
from tests._fixtures import channel_widgets, run_saved_acquisition
from tests._specimen import FluorescentBeads
from useq import GridFromEdges, MDASequence

from opm_v2.engine.opm_custom_events import ACTION_MIRROR_MOVE, ACTION_STAGE_MOVE
from opm_v2.handlers.live_acquisition import acquisition_sidecar_paths


@pytest.mark.parametrize(
    "mode,scan_range,planes,interval",
    [
        pytest.param("projection", 8, 1, 0, id="projection"),
        pytest.param("mirror", 4, 2, 0, id="mirror-swept"),
        pytest.param("mirror", 4, 2, 0.025, id="mirror-timed"),
        pytest.param("mirror", 0, 1, 0, id="mirror-static"),
        pytest.param("stage", 4, 5, 0, id="stage"),
        pytest.param("timelapse", 4, 2, 0, id="timelapse-swept"),
        pytest.param("timelapse", 0, 1, 0, id="timelapse-static"),
    ],
)
@pytest.mark.parametrize(
    "laser_mode,active",
    [
        pytest.param("interleaved", (4,), id="single"),
        pytest.param("interleaved", (0, 2, 4), id="nonadjacent"),
        pytest.param("interleaved", (0, 1, 2, 3, 4), id="five-colors"),
        ("simultaneous 488/637", (1, 3)),
        ("simultaneous 561/637", (2, 3)),
        ("simultaneous 488/561", (1, 2)),
    ],
)
@pytest.mark.parametrize("blanking", [True, False], ids=["blanked", "continuous"])
def test_acquisition_mode_and_illumination_paths(
    mode,
    scan_range,
    planes,
    interval,
    laser_mode,
    active,
    blanking,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
):
    """Test every scan/static path and combined preset with actual stored light."""
    config = opm_config_factory(
        mode=mode, camera_shape=(32, 16), scan_range_um=scan_range
    )
    controller, _ = mock_app(config)
    settings = controller.opm_settings_widget
    settings.cmbx_laser_mode.setCurrentText(laser_mode)
    settings.cmbx_laser_blanking.setCurrentText("on" if blanking else "off")
    simultaneous = laser_mode != "interleaved"
    powers = np.arange(15, 40, 5, dtype=float)
    for channel, (_, power, exposure, enabled) in enumerate(channel_widgets(settings)):
        power.setValue(powers[channel])
        exposure.setValue(10.0)
        if not simultaneous:
            enabled.setChecked(channel in active)
        assert enabled.isChecked() == (channel in active)

    # Each laser excites a different, fixed bead in the laboratory frame.
    y = np.arange(-8, 9, 4, dtype=float)
    sample = FluorescentBeads(
        np.column_stack([np.zeros(5), y, np.zeros(5)]), 1000 * np.eye(5)
    )
    devices = mock_microscope(controller, sample=sample)
    core = controller.mmc
    core.setPosition(devices.o3, devices.focus_um)
    devices.target_voltage[:] = devices.drivers.mirror.system_flat
    core.setXYPosition(0, 0)
    core.setZPosition(0)
    core.waitForSystem()

    spatial_plan = (
        {"grid_plan": GridFromEdges(top=10, bottom=0, left=0, right=0)}
        if mode == "stage"
        else {"stage_positions": [(0, 0, 0)]}
    )
    if mode == "timelapse" and not scan_range:
        spatial_plan = {}
    sequence = MDASequence(**spatial_plan, time_plan={"loops": 2, "interval": interval})
    actions = run_saved_acquisition(
        controller, qtbot, sequence, workspace_tmp_path / "images.ome.zarr"
    )

    recorder = camera_frame_recorder
    channels = [list(active)] if simultaneous else [[i] for i in active]
    n_channels = len(channels)
    indices = [
        (event.index["t"], event.index["p"], event.index.get("z", 0), event.index["c"])
        for event in recorder.events
    ]
    expected = (
        [
            (t, 0, z, c)
            for z, t, c in product(range(planes), range(2), range(n_channels))
        ]
        if mode == "timelapse"
        else [
            (t, 0, z, c)
            for t, z, c in product(range(2), range(planes), range(n_channels))
        ]
    )
    assert indices == expected
    recorder.assert_matches_dataset(
        controller.data_handler.path, read_tensorstore_array
    )
    assert len(devices.frames) == len(expected)
    if simultaneous:
        name = laser_mode.removeprefix("simultaneous ").replace("/", " + ")
        expected_powers = [powers[i] if i in active else 0 for i in range(5)]
        for event in recorder.events:
            daq = event.metadata["DAQ"]
            assert daq["current_channel"] == name
            assert daq["channel_states"] == [i in active for i in range(5)]
            assert daq["laser_powers"] == expected_powers
            assert daq["laser_mode"] == laser_mode and not daq["interleaved"]
        manifest_path, _ = acquisition_sidecar_paths(controller.data_handler.path)
        (channel,) = json.loads(manifest_path.read_text())["channels"]
        assert channel["name"] == name and channel["wavelength_nm"] is None
        assert channel["laser_powers"] == {
            config["OPM"]["channel_ids"][i]: powers[i] for i in active
        }
    for state, (_t, _, z, c) in zip(devices.frames, indices, strict=True):
        assert state.clocked and not state.alignment_open
        lines = channels[c] if blanking else list(active)
        assert list(np.flatnonzero(state.clock.rising)) == lines
        assert list(np.flatnonzero(state.clock.falling)) == (
            [] if blanking else list(active)
        )
        np.testing.assert_array_equal(
            state.powers, [powers[i] if i in active else 0 for i in range(5)]
        )
        assert state.exposure_ms == pytest.approx(10, abs=0.05)
        height = scan_range if mode == "projection" else 16
        center_x, center_y = devices.spot_center.astype(int)
        assert state.roi == (center_x - 16, center_y - height // 2, 32, height)

        if mode == "stage":
            # Continuous motion: channel exposures subdivide one physical step.
            np.testing.assert_allclose(
                state.xyz_um, [2 * z + 2 * c / n_channels, 0, 0], atol=0.15
            )
        else:
            np.testing.assert_allclose(state.xyz_um, [0, 0, 0], atol=0.01)
        if mode == "projection":
            sweep = state.clock.galvos
            np.testing.assert_allclose(
                sweep[[0, -1], 0],
                [
                    -4 * devices.daq.image_mirror_calibration,
                    4 * devices.daq.image_mirror_calibration,
                ],
            )
            np.testing.assert_allclose(
                sweep[[0, -1], 1],
                [
                    4 * devices.daq.projection_mirror_calibration,
                    -4 * devices.daq.projection_mirror_calibration,
                ],
            )
        else:
            voltage = devices.galvo_neutral.copy()
            if mode in {"mirror", "timelapse"}:
                voltage[0] += (
                    (z - (planes - 1) / 2) * 2 * devices.daq.image_mirror_calibration
                )
            np.testing.assert_allclose(state.clock.galvos, voltage[None])

    # Verify spectral identity from the acquired pixels, not just event labels.
    for c, lines in enumerate(channels):
        images = [
            image
            for image, event in zip(recorder.frames, recorder.events, strict=True)
            if event.index["c"] == c
        ]
        bead_peaks = np.max(np.stack(images), axis=(0, 1))[16 + y.astype(int)]
        assert list(np.flatnonzero(bead_peaks > 150)) == (
            lines if blanking else list(active)
        )
    if mode == "stage":
        assert len(devices.scan_starts) == 2
        assert len(devices.sequence_starts) == 2
        assert devices.properties[(devices.xy, "ScanState")] == "Idle"
        for scan in devices.scan_starts:
            assert scan["start_um"] == 0
            assert scan["stop_um"] == 10
            assert scan["speed_mm_s"] == pytest.approx(0.2 / n_channels, abs=0.0001)
    elif mode == "mirror" and planes > 1:
        assert len(devices.sequence_starts) == (2 if interval else 1)
        assert sum(args[-3] for _, args in devices.sequence_starts) == len(expected)
    if mode == "timelapse":
        assert (
            sum(
                getattr(event.action, "name", None) == ACTION_MIRROR_MOVE
                for event in actions
            )
            == planes
        )
        if not scan_range:
            assert not any(
                getattr(event.action, "name", None) == ACTION_STAGE_MOVE
                for event in actions
            )
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
    devices.assert_galvo_handoff()
    assert all(float(devices.properties[key]) == 0 for key in devices.laser_keys)
    assert devices.drivers.shutter.device.State == "Closed"
