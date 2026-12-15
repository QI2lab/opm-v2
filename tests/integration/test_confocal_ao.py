"""Exercise confocal acquisition through AO events and grid schedules."""

from dataclasses import replace

import numpy as np
import pytest
import zarr
from tests._fixtures import ao_settings, execute_custom_event, measure_ao_grid

from opm_v2.engine.opm_custom_events import (
    create_ao_grid_event,
    create_ao_optimize_event,
)
from opm_v2.hardware.confocal import (
    CONFOCAL,
    DELAY,
    KIND,
    LINE,
    PERIOD,
    SOURCE,
    confocal_readout,
    plan_confocal,
)
from opm_v2.utils.ao_policy import USE_START
from opm_v2.utils.position_tools import plan_ao_grid, tile_footprints_um


@pytest.fixture
def confocal_instrument(mock_instrument, mock_microscope, opm_config_factory):
    ao = ao_settings("optimize now", USE_START)
    ao.update(daq_mode=CONFOCAL, image_mirror_range_um=16)
    config = opm_config_factory(
        mode="mirror",
        camera_shape=(32, 16),
        updates={
            "acq_config": {
                "AO": ao,
                "confocal_ao": {"width_rows": 8, "sweep_ms": 10, "offset_rows": 2},
            }
        },
    )
    controller = mock_instrument(config)
    devices = mock_microscope(controller)
    devices.mirror.n_positions = 1
    devices.core.setExposure(40)
    return controller, devices


def test_confocal_ao_snap_and_grid_use_identical_timing(
    confocal_instrument, workspace_tmp_path
):
    controller, devices = confocal_instrument
    core = devices.core
    original = tuple(core.getROI())
    output = workspace_tmp_path / "ao"
    output.mkdir()
    pixel = core.getPixelSizeUm()
    event = create_ao_optimize_event(controller.config, output, pixel_size_um=pixel)
    grid = create_ao_grid_event(controller.config, output, pixel_size_um=pixel)
    assert event.action.data["AO"] == grid.action.data["AO"]["ao_dict"]
    assert event.action.data["Camera"] == grid.action.data["Camera"]
    execute_custom_event(controller.opm_engine, event)
    assert devices.measurements
    assert devices.daq.scan_type == "projection"
    assert all(
        m.clocked and not m.reverse and m.slit_rows == 8 for m in devices.measurements
    )
    assert all(m.delay_rows == pytest.approx(6, abs=0.01) for m in devices.measurements)
    saved = zarr.open_group(str(output / "ao_results.zarr"), mode="r")
    timing = saved.attrs["confocal"]
    assert timing["sweep_ms"] == pytest.approx(10)
    assert timing["width_rows"] == 8
    assert timing["delay_ms"] == pytest.approx(6 * timing["line_us"] / 1000, abs=0.002)
    assert saved.attrs["channel_exposure_ms"] == pytest.approx(timing["exposure_ms"])
    assert saved["all_images"].shape[-2:] == tuple(timing["roi"][:1:-1])
    assert tuple(core.getROI()) == original and core.getExposure() == 40
    assert core.getProperty(devices.camera, "SENSOR MODE") == "AREA"
    assert core.getProperty(devices.camera, KIND) == "EXPOSURE"
    assert float(core.getProperty(devices.camera, DELAY)) == 0
    assert not devices.daq.running()


def test_confocal_ao_rejects_mismatched_camera_direction(confocal_instrument):
    controller, devices = confocal_instrument
    controller.config["acq_config"]["confocal_ao"]["direction"] = "Bottom to top"
    with pytest.raises(ValueError, match="Top to bottom"):
        plan_confocal(controller.config, 16, devices.core.getPixelSizeUm(), ao=True)


def test_confocal_grid_restores_each_position(confocal_instrument, workspace_tmp_path):
    controller, devices = confocal_instrument
    controller.config["acq_config"]["AO"]["ao_mode"] = "grid at start"
    positions = [{"x": 0.0, "y": 0.0, "z": 0.0}]
    grid = plan_ao_grid(
        positions,
        position_indices=[0],
        num_tile_positions=2,
        num_scan_positions=1,
        grid_bounds_um={"x": [-1, 1], "y": [-1, 1]},
        tile_bounds_um=tile_footprints_um(
            positions, scan_displacements_um=0, camera_scan_extent_um=2, tile_width_um=2
        ),
        angle_deg=30,
        camera_zstage_orientation="positive",
    )
    results, _ = measure_ao_grid(controller, devices, grid, workspace_tmp_path / "grid")
    assert len(results) == 2
    assert all(result["metadata"]["confocal"]["width_rows"] == 8 for result in results)
    assert devices.core.getProperty(devices.camera, "SENSOR MODE") == "AREA"
    assert devices.core.getProperty(devices.camera, SOURCE) == "READOUT END"
    assert not devices.daq.running()


def test_failed_camera_programming_restores_trigger_and_roi(
    confocal_instrument, monkeypatch
):
    controller, devices = confocal_instrument
    core = devices.core
    plan = plan_confocal(controller.config, 16, core.getPixelSizeUm(), ao=True)
    original = tuple(core.getROI())
    write = core.setProperty

    def change_interval(camera, name, value):
        write(camera, name, float(value) + 1 if name == LINE else value)

    monkeypatch.setattr(core, "setProperty", change_interval)
    with (
        pytest.raises(RuntimeError, match="line interval"),
        confocal_readout(core, devices.daq, plan),
    ):
        pytest.fail("Unverified camera timing was accepted")
    assert tuple(core.getROI()) == original
    assert core.getExposure() == 40
    assert core.getProperty(devices.camera, "SENSOR MODE") == "AREA"
    assert core.getProperty(devices.camera, KIND) == "EXPOSURE"
    assert not devices.daq.running()


def test_camera_period_readback_controls_galvo_return(confocal_instrument, monkeypatch):
    controller, devices = confocal_instrument
    core = devices.core
    plan = plan_confocal(controller.config, 16, core.getPixelSizeUm(), ao=True)
    write = core.setProperty

    def quantize(camera, name, value):
        write(
            camera,
            name,
            np.floor(float(value) * 1000) / 1000 if name == PERIOD else value,
        )

    monkeypatch.setattr(core, "setProperty", quantize)
    with confocal_readout(core, devices.daq, plan) as actual:
        assert actual == replace(
            plan,
            gate_ms=np.floor(plan.gate_ms * 1000) / 1000,
            exposure_ms=core.getExposure(),
        )
        assert core.getProperty(devices.camera, SOURCE) == "VSYNC"
    assert core.getProperty(devices.camera, SOURCE) == "READOUT END"
