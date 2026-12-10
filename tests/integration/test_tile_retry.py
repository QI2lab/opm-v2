"""Exercise OPM tile recovery against simulated Micro-Manager hardware."""

from __future__ import annotations


def test_camera_snap_recovery_round_trip_on_simulated_hardware(
    demo_core,
    opm_config_factory,
    mock_app,
    mock_microscope,
) -> None:
    """Snap directly without routing a reset DAQ through GUI Live setup."""
    config = opm_config_factory(
        mode="stage",
        active_channels=(0,),
        channel_powers=(10.0,),
        channel_exposures_ms=(10.0,),
        camera_shape=(32, 16),
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    engine = controller.opm_engine
    daq, driver = devices.daq, devices.drivers.daq
    daq.set_acquisition_params(
        scan_type="stage",
        channel_states=[True, False, False, False, False],
        exposure_ms=10.0,
    )
    daq.generate_waveforms()
    driver.hold_reset = True
    daq.reset()
    attempts_before_snap = list(driver.task_attempts)
    continuous_start_events: list[bool] = []

    def _record_continuous_start() -> None:
        continuous_start_events.append(True)
        daq.program_daq_waveforms()

    demo_core.events.continuousSequenceAcquisitionStarting.connect(
        _record_continuous_start
    )

    assert not demo_core.isSequenceRunning()
    try:
        engine._snap_camera_for_retry()
    finally:
        demo_core.events.continuousSequenceAcquisitionStarting.disconnect(
            _record_continuous_start
        )

    assert not demo_core.isSequenceRunning()
    assert demo_core.getRemainingImageCount() == 0
    assert continuous_start_events == []
    assert driver.task_attempts == attempts_before_snap
    assert driver.reset_in_progress
    driver.reset_in_progress = False
    assert daq is engine.opmDAQ
