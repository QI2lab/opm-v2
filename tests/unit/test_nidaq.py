"""Test NI-DAQ waveform generation with its in-memory backend."""

from __future__ import annotations

import numpy as np
import pytest

from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ


def test_simulation_does_not_load_the_vendor_sdk(monkeypatch):
    """Exercise waveform playback while importing PyDAQmx is forbidden."""
    import sys

    monkeypatch.setitem(sys.modules, "PyDAQmx", None)
    daq = OPMNIDAQ(simulate=True)
    daq.set_acquisition_params(scan_type="2d", channel_states=[True] + [False] * 4)
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    daq.start_waveform_playback()
    assert daq.running()
    daq.stop_waveform_playback()


def test_missing_vendor_sdk_does_not_register_a_partial_controller(monkeypatch):
    import importlib
    import sys

    module = importlib.import_module("opm_v2.hardware.OPMNIDAQ")
    monkeypatch.setattr(module, "daqmx", None)
    monkeypatch.setitem(sys.modules, "PyDAQmx", None)
    with pytest.raises(RuntimeError, match="PyDAQmx could not load"):
        OPMNIDAQ()
    with pytest.raises(RuntimeError, match="initialized before instance"):
        OPMNIDAQ.instance()


def test_external_alignment_beam_uses_a_blank_stationary_camera_cycle():
    """Run camera timing without enabling an imaging laser or mirror sweep."""
    daq = OPMNIDAQ(simulate=True)
    daq.set_acquisition_params(
        scan_type="2d", channel_states=[False] * 5, laser_blanking=True
    )
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    daq.start_waveform_playback()
    assert daq.running()
    assert daq.digital_waveform.shape == (2, 8)
    assert not daq.digital_waveform.any()
    assert daq.analog_waveform.shape == (1, 2)
    daq.stop_waveform_playback()


def test_demo_playback_requires_generated_and_programmed_waveforms():
    daq = OPMNIDAQ(simulate=True)
    with pytest.raises(RuntimeError, match="Generate waveforms"):
        daq.program_daq_waveforms()
    with pytest.raises(RuntimeError, match="programmed before start"):
        daq.start_waveform_playback()
    daq.set_acquisition_params(scan_type="2d", channel_states=[True] + [False] * 4)
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    daq.start_waveform_playback()
    daq.reset()
    assert not daq.programmed() and not daq.running()
    assert not daq.digital_waveform.any()


def test_simulated_projection_waveform_runs_through_singleton() -> None:
    """Verify projection waveforms and playback through the shared DAQ instance."""
    with pytest.raises(RuntimeError, match="initialized before instance"):
        OPMNIDAQ.instance()

    daq = OPMNIDAQ(
        simulate=True,
        name="MockDev",
        exposure_ms=10.0,
        image_mirror_calibration=0.04,
        projection_mirror_calibration=0.005,
    )

    daq.set_acquisition_params(
        scan_type="projection",
        channel_states=[True, False, True, False, False],
        image_mirror_range_um=20.0,
        laser_blanking=True,
        exposure_ms=10.0,
    )
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    daq.start_waveform_playback()

    assert OPMNIDAQ.instance() is daq
    with pytest.raises(RuntimeError, match="already initialized"):
        OPMNIDAQ(simulate=True)
    assert daq.running() is True
    assert daq.scan_type == "projection"
    assert daq.channel_states == [True, False, True, False, False]
    assert daq.digital_waveform.shape == (4, 8)
    assert daq.analog_waveform.shape == (101, 2)
    np.testing.assert_allclose(daq.analog_waveform[0], [-0.4, 0.05])
    np.testing.assert_allclose(daq.analog_waveform[-2], [0.4, -0.05])
    np.testing.assert_allclose(daq.analog_waveform[-1], [-0.4, 0.05])

    daq.set_mirror_neutral_position(image_mirror_v=0.25, projection_mirror_v=-0.5)
    daq.reset_ao_channels()
    assert daq.mirror_neutral_positions == (0.25, -0.5)

    daq.stop_waveform_playback()
    assert daq.running() is False


def test_mirror_planes_use_requested_step_centered_on_neutral() -> None:
    """Center five 0.8-um planes within a 4-um footprint on neutral AO."""
    calibration_v_per_um = 0.04
    neutral_v = 0.25
    daq = OPMNIDAQ(
        simulate=True,
        image_mirror_calibration=calibration_v_per_um,
        image_mirror_neutral_v=neutral_v,
    )
    daq.set_acquisition_params(
        scan_type="mirror",
        channel_states=[True, False, False, False, False],
        image_mirror_range_um=4.0,
        image_mirror_step_um=0.8,
    )

    daq.generate_waveforms()

    plane_voltages = np.unique(daq.analog_waveform[:, 0])
    expected_offsets_um = np.array([-1.6, -0.8, 0.0, 0.8, 1.6])
    expected_voltages = neutral_v + expected_offsets_um * calibration_v_per_um
    assert daq.n_scan_steps == 5
    np.testing.assert_allclose(plane_voltages, expected_voltages)
    np.testing.assert_allclose(
        np.diff(plane_voltages),
        0.8 * calibration_v_per_um,
    )
    assert plane_voltages[2] == pytest.approx(neutral_v)


@pytest.mark.parametrize("simultaneous", [False, True])
@pytest.mark.parametrize("plane_count", [1, 4])
def test_mirror_advances_on_the_last_channel_falling_edge(simultaneous, plane_count):
    daq = OPMNIDAQ(simulate=True, image_mirror_calibration=0.04)
    daq.set_mirror_neutral_position(image_mirror_v=0.25, projection_mirror_v=-0.1)
    daq.set_acquisition_params(
        scan_type="mirror",
        channel_states=[False, True, False, True, False],
        image_mirror_range_um=plane_count,
        image_mirror_step_um=1,
        simultaneous=simultaneous,
    )
    daq.generate_waveforms()

    camera_channels = 1 if simultaneous else 2
    planes = daq.analog_waveform.reshape(plane_count, 2 * camera_channels, 2)
    expected_voltages = 0.25 + (np.arange(plane_count) - (plane_count - 1) / 2) * 0.04
    for index, waveform in enumerate(planes):
        np.testing.assert_allclose(waveform[:-1, 0], expected_voltages[index])
        assert waveform[-1, 0] == pytest.approx(
            expected_voltages[(index + 1) % plane_count]
        )
    np.testing.assert_allclose(planes[:, :, 1], -0.1)


@pytest.mark.parametrize("laser_blanking", (False, True))
def test_mirror_laser_blanking_controls_enabled_digital_lines(
    laser_blanking: bool,
) -> None:
    """Keep enabled lasers high only when mirror-scan blanking is disabled."""
    daq = OPMNIDAQ(simulate=True, laser_blanking=not laser_blanking)
    channel_states = [False, True, False, True, False]
    daq.set_acquisition_params(
        scan_type="mirror",
        channel_states=channel_states,
        image_mirror_range_um=4.0,
        image_mirror_step_um=0.8,
        laser_blanking=laser_blanking,
    )

    daq.generate_waveforms()

    waveform = daq.digital_waveform
    active_lines = np.flatnonzero(channel_states)
    inactive_lines = np.flatnonzero(np.logical_not(channel_states))
    assert daq.laser_blanking is laser_blanking
    assert np.all(waveform[:, inactive_lines] == 0)
    if laser_blanking:
        assert np.all(np.any(waveform[:, active_lines] == 1, axis=0))
        assert np.all(np.any(waveform[:, active_lines] == 0, axis=0))
    else:
        assert np.all(waveform[:, active_lines] == 1)


@pytest.mark.parametrize("scan_type", ["2d", "projection", "mirror", "stage"])
@pytest.mark.parametrize("blanking", [True, False])
def test_simultaneous_lasers_share_one_exposure_and_mirror_step(scan_type, blanking):
    """Use one frame per plane and gate both laser outputs on identical edges."""
    daq = OPMNIDAQ(simulate=True, exposure_ms=10.0)
    daq.set_acquisition_params(
        scan_type=scan_type,
        channel_states=[False, True, False, True, False],
        exposure_ms=10,
        image_mirror_range_um=4,
        image_mirror_step_um=1,
        laser_blanking=blanking,
        simultaneous=True,
    )
    daq.generate_waveforms()
    waveform = daq.digital_waveform
    n_planes = daq.n_scan_steps if scan_type == "mirror" else 1
    assert waveform.shape == (2 * n_planes, 8)
    np.testing.assert_array_equal(waveform[:, 1], waveform[:, 3])
    assert waveform[::2, 1].all()
    assert not waveform[:, [0, 2, 4, 5, 6, 7]].any()
    np.testing.assert_array_equal(waveform[1::2, 1], np.full(n_planes, not blanking))
    if scan_type == "mirror":
        np.testing.assert_allclose(
            np.diff(daq.analog_waveform[::2, 0]), daq.image_mirror_calibration
        )

    daq.program_daq_waveforms()
    # A subsequent ordinary acquisition (including AO) resets simultaneous mode.
    daq.set_acquisition_params(scan_type=scan_type)
    assert not daq.simultaneous
    assert not daq.programmed()
    daq.generate_waveforms()
    assert daq.digital_waveform.shape == (4 * n_planes, 8)
    if blanking:
        assert daq.digital_waveform[0, 1] == 1
        assert daq.digital_waveform[0, 3] == 0
        assert daq.digital_waveform[2, 3] == 1


def test_waveform_parameters_can_be_updated_between_acquisitions():
    """Changing DAQ values invalidates the old tasks and drives the next waveform."""
    daq = OPMNIDAQ(simulate=True)
    daq.set_acquisition_params(
        scan_type="mirror",
        channel_states=[False, True, False, False, False],
        image_mirror_range_um=4,
        image_mirror_step_um=1,
    )
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    assert daq.programmed()

    daq.image_mirror_calibration = 0.05
    daq.projection_mirror_calibration = 0.01
    daq.image_mirror_step_um = 2
    daq.laser_blanking = False
    daq.scan_type = "projection"
    daq.exposure_ms = 10
    daq.image_mirror_range_um = 4
    assert not daq.programmed()
    daq.clear_tasks()
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    assert daq.programmed()
    assert daq.analog_waveform.shape == (101, 2)
    np.testing.assert_allclose(daq.analog_waveform[0], [-0.1, 0.02])
    np.testing.assert_allclose(daq.analog_waveform[-2], [0.1, -0.02])
    np.testing.assert_allclose(daq.analog_waveform[-1], daq.analog_waveform[0])
    assert daq.digital_waveform[:, 1].all()

    daq.scan_type = "mirror"
    daq.generate_waveforms()
    assert daq.n_scan_steps == 2
    np.testing.assert_allclose(np.unique(daq.analog_waveform[:, 0]), [-0.05, 0.05])
