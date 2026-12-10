"""Integrate projection event planning with MMCore demo hardware."""

from __future__ import annotations

import pytest
from useq import AbsolutePosition, GridFromEdges, MDASequence

from opm_v2.engine.opm_custom_events import ACTION_ASI_SETUP_SCAN, ACTION_DAQ
from opm_v2.engine.setup_events import setup_projection
from opm_v2.utils.coverslip import COVERSLIP_METADATA_KEY, CoverslipPlane


@pytest.mark.parametrize(
    "laser_mode",
    [
        "interleaved",
        "simultaneous 488/637",
        "simultaneous 561/637",
        "simultaneous 488/561",
    ],
)
def test_projection_time_plan_keeps_both_mirror_sweeps(
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
    split_events,
    laser_mode,
):
    """A Time plan must retain projection DAQ setup at every timepoint."""
    import numpy as np

    from opm_v2.engine.opm_engine import OPMEngineV2
    from opm_v2.engine.setup_events import OPMEventBuilder

    config = opm_config_factory(
        mode="projection",
        active_channels=(1, 2, 3),
        channel_powers=[10, 10, 10],
        channel_exposures_ms=[200, 200, 200],
        scan_range_um=100,
        updates={"acq_config": {"DAQ": {"laser_mode": laser_mode}}},
    )
    sequence = MDASequence(
        stage_positions=[(0, 0, 0)], time_plan={"interval": 1, "loops": 3}
    )
    events, handler = OPMEventBuilder(demo_core, config, sequence).build(
        workspace_tmp_path / "projection-time.ome.zarr", mode="projection"
    )
    images, _ = split_events(events)
    assert handler.index_sizes["t"] == 3
    assert {e.index["t"] for e in images} == {0, 1, 2}
    assert all(e.metadata["DAQ"]["mode"] == "projection" for e in images)
    assert all(e.metadata["DAQ"]["image_mirror_range_um"] == 100 for e in images)
    with simulated_acquisition_hardware.microscope(demo_core, config):
        engine = OPMEngineV2(
            demo_core,
            workspace_tmp_path / "unused.json",
            config=config,
        )
        daq_events = [
            e for e in events if getattr(e.action, "name", None) == ACTION_DAQ
        ]
        assert len(daq_events) == 3
        for event in daq_events:
            assert event.action.data["DAQ"]["mode"] == "projection"
            engine.setup_event(event)
            assert engine.opmDAQ.scan_type == "projection"
            waveform = engine.opmDAQ.analog_waveform
            assert waveform.shape[0] > 2
            assert np.ptp(waveform[:, 0]) == pytest.approx(
                100 * engine.opmDAQ.image_mirror_calibration
            )
            assert np.ptp(waveform[:, 1]) == pytest.approx(
                100 * engine.opmDAQ.projection_mirror_calibration
            )


@pytest.mark.parametrize(
    ("active_channels", "positions"),
    [
        ((0,), [(0.0, 0.0, 0.0)]),
        ((0, 1), [(0.0, 0.0, 0.0), (10.0, 20.0, 2.0)]),
        ((0, 2, 4), [(0.0, 0.0, 0.0), (10.0, 20.0, 2.0)]),
    ],
)
def test_projection_events_support_channels_without_asi(
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
    split_events,
    assert_standard_image_fields,
    active_channels,
    positions,
) -> None:
    """Build projection events for reusable channel and position cases.

    Parameters
    ----------
    demo_core : CMMCorePlus
        Core loaded with Micro-Manager demo devices.
    workspace_tmp_path : Path
        Directory used to construct the output handler.
    opm_config_factory : OpmConfigFactory
        Reusable simulated configuration factory.
    simulated_acquisition_hardware : SimulatedAcquisitionHardware
        Initialized singleton hardware simulations.
    split_events : Callable
        Event classifier fixture.
    assert_standard_image_fields : Callable
        Reusable standard useq field assertion.
    active_channels : tuple[int, ...]
        Enabled canonical channel indices.
    positions : list[tuple[float, float, float]]
        Stage positions supplied by the standard MDA plan.
    """
    channel_count = len(active_channels)
    config = opm_config_factory(
        mode="projection",
        active_channels=active_channels,
        channel_powers=[10.0 * (index + 1) for index in range(channel_count)],
        channel_exposures_ms=[5.0] * channel_count,
        scan_range_um=32.0,
    )
    events, handler = setup_projection(
        demo_core,
        config,
        MDASequence(stage_positions=positions, axis_order="pc"),
        workspace_tmp_path / "projection.ome.zarr",
    )
    image_events, custom_actions = split_events(events)

    assert [dict(event.index) for event in image_events] == [
        {"t": 0, "p": position, "c": channel}
        for position in range(len(positions))
        for channel in range(channel_count)
    ]
    assert all(event.metadata["DAQ"]["mode"] == "projection" for event in image_events)
    assert_standard_image_fields(image_events)
    assert custom_actions.count(ACTION_DAQ) == len(positions)
    assert ACTION_ASI_SETUP_SCAN not in custom_actions
    assert handler.index_sizes == {"t": 1, "p": len(positions), "c": channel_count}


def test_projection_retiles_stage_explorer_region_in_physical_stage_axes(
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
    split_events,
) -> None:
    """Use ROI bounds rather than the Stage Explorer camera-grid coordinates."""
    config = opm_config_factory(
        mode="projection",
        active_channels=(0,),
        channel_powers=(10.0,),
        channel_exposures_ms=(5.0,),
        scan_range_um=4.0,
    )
    region = AbsolutePosition(
        z=7.0,
        name="projection_roi",
        sequence=MDASequence(
            grid_plan=GridFromEdges(
                left=100.0,
                right=108.0,
                top=200.0,
                bottom=204.0,
                fov_width=50.0,
                fov_height=50.0,
            )
        ),
    )

    events, handler = setup_projection(
        demo_core,
        config,
        MDASequence(stage_positions=[region], axis_order="pc"),
        workspace_tmp_path / "projection-explorer.ome.zarr",
    )
    image_events, custom_actions = split_events(events)

    assert [
        event.metadata["Stage"]["x_pos"] for event in image_events
    ] == pytest.approx([100.0, 102.67, 105.34])
    assert {event.metadata["Stage"]["y_pos"] for event in image_events} == {200.0}
    assert {event.metadata["Stage"]["z_pos"] for event in image_events} == {7.0}
    assert custom_actions.count(ACTION_DAQ) == 3
    assert handler.index_sizes == {"t": 1, "p": 3, "c": 1}


def test_projection_applies_exported_coverslip_plane(
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
    split_events,
) -> None:
    """Predict sample Z from every retiled physical projection coordinate."""
    config = opm_config_factory(
        mode="projection",
        active_channels=(0,),
        channel_powers=(10.0,),
        channel_exposures_ms=(5.0,),
        scan_range_um=4.0,
    )
    plane = CoverslipPlane(100.0, 200.0, 7.0, 0.1, 0.2)
    region = AbsolutePosition(
        z=7.0,
        sequence=MDASequence(
            metadata={COVERSLIP_METADATA_KEY: plane.to_metadata()},
            grid_plan=GridFromEdges(
                left=100.0,
                right=108.0,
                top=200.0,
                bottom=204.0,
                fov_width=50.0,
                fov_height=50.0,
            ),
        ),
    )

    events, _handler = setup_projection(
        demo_core,
        config,
        MDASequence(stage_positions=[region], axis_order="pc"),
        workspace_tmp_path / "projection-coverslip.ome.zarr",
    )
    image_events, _custom_actions = split_events(events)

    assert [
        event.metadata["Stage"]["z_pos"] for event in image_events
    ] == pytest.approx([7.0, 7.267, 7.534])


def test_projection_roi_uses_full_pixel_calibration(
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
    split_events,
):
    """Do not round the optical calibration before selecting the projection ROI."""
    pixel_size_um = 0.11549
    demo_core.setPixelSizeUm(demo_core.getCurrentPixelSizeConfig(), pixel_size_um)
    config = opm_config_factory(mode="projection", scan_range_um=11.52)
    events, handler = setup_projection(
        demo_core,
        config,
        MDASequence(stage_positions=[(0, 0, 0)]),
        workspace_tmp_path / "projection-calibration.ome.zarr",
    )
    image_events, _ = split_events(events)
    assert {event.metadata["Camera"]["camera_crop_y"] for event in image_events} == {99}
    handler.close()
