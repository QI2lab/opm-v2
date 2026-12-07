"""Integrate persisted GUI selections with the engine and TensorStore."""

from __future__ import annotations

import numpy as np
from pymmcore_gui._qt.QtCore import Qt
from tests._simulated_opm import SimulatedOPMDevices
from tests.gui.test_ao_correction_controls import ao_app as ao_app
from tests.gui.test_opm_gui import (
    run_custom_gui_selection_reaches_engine_and_tensorstore,
)

from opm_v2.utils.sensorless_ao import load_optimization_results


def test_optimize_now_button_runs_the_production_optimizer(
    ao_app, qtbot, monkeypatch, workspace_tmp_path
):
    controller, _ = ao_app
    devices = SimulatedOPMDevices(controller, monkeypatch)
    settings = controller.opm_settings_widget
    settings.cmbx_ao_mode.setCurrentText("optimize now")
    settings.cmbx_ao_daq_mode.setCurrentText("2d")
    settings.cmbx_ao_modes.setCurrentText("focusing only")
    settings.spbx_num_iterations.setValue(2)
    settings.config["acq_config"]["AO"]["save_dir_path"] = str(workspace_tmp_path)
    monkeypatch.setattr(controller.mda_widget, "prepare_mda", lambda: None)
    with qtbot.waitSignal(controller.mmc.mda.events.sequenceFinished, timeout=30000):
        qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not controller._acquisition_is_running(), timeout=5000)
    qtbot.waitUntil(lambda: not controller._opm_acquisition_active, timeout=5000)
    assert controller.mmc.mda.status.finish_reason.name == "COMPLETED"
    assert not controller.opm_engine.simulate_hardware
    assert len(devices.measurements) >= 10
    assert any(
        np.any(voltage != devices.measurements[0][1])
        for _, voltage, _ in devices.measurements[1:]
    )
    assert np.any(controller.opm_ao_mirror.optimized_modal_coeffs != 0)
    assert not devices.daq.running()
    assert settings.run_button.isEnabled() and not settings.stop_button.isEnabled()
    stores = list(workspace_tmp_path.rglob("ao_results.zarr"))
    assert len(stores) == 1
    results = load_optimization_results(stores[0])
    assert results["metadata"]["num_iterations"] == 2
    assert results["iteration_start_images"].shape[0] == 2


def test_custom_gui_selection_reaches_engine_and_tensorstore(
    gui_integration_scenario,
    demo_core,
    workspace_tmp_path,
    qtbot,
    offline_icons,
    opm_config_factory,
    read_tensorstore_array,
    camera_frame_recorder,
    opm_config_from_scenario,
    sequence_for_scenario,
    monkeypatch,
) -> None:
    """Run every configured OPM mode and option through persisted pixels."""
    run_custom_gui_selection_reaches_engine_and_tensorstore(
        gui_integration_scenario,
        demo_core,
        workspace_tmp_path,
        qtbot,
        offline_icons,
        opm_config_factory,
        read_tensorstore_array,
        camera_frame_recorder,
        opm_config_from_scenario,
        sequence_for_scenario,
        lambda controller: SimulatedOPMDevices(controller, monkeypatch),
    )
