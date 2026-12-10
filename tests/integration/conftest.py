"""Expose the shared fixtures needed by cross-component tests."""

import pytest
from tests import _fixtures

ao_app = _fixtures.ao_app
mock_app = _fixtures.mock_app
mock_instrument = _fixtures.mock_instrument
mock_device_drivers = _fixtures.mock_device_drivers
mock_microscope = _fixtures.mock_microscope
assert_standard_image_fields = _fixtures.assert_standard_image_fields
acquisition_mode = _fixtures.acquisition_mode
camera_frame_recorder = _fixtures.camera_frame_recorder
demo_core = _fixtures.demo_core
gui_integration_scenario = _fixtures.gui_integration_scenario
offline_icons = _fixtures.offline_icons
opm_config_factory = _fixtures.opm_config_factory
opm_config_from_scenario = _fixtures.opm_config_from_scenario
read_tensorstore_array = _fixtures.read_tensorstore_array
sequence_for_scenario = _fixtures.sequence_for_scenario
simulated_acquisition_hardware = _fixtures.simulated_acquisition_hardware
spatial_plan_strategy = _fixtures.spatial_plan_strategy
split_events = _fixtures.split_events
workspace_tmp_path = _fixtures.workspace_tmp_path


@pytest.fixture
def ndv_viewers(monkeypatch, qtbot):
    """Capture actual NDV viewers, with pytest-qt owning the event loop."""
    from ndv import util

    real_imshow = util.imshow
    viewers = []
    monkeypatch.setattr(util, "run_app", lambda: None)

    def show(*args, **kwargs):
        viewer = real_imshow(*args, **kwargs)
        qtbot.addWidget(viewer.widget())
        viewers.append(viewer)
        return viewer

    monkeypatch.setattr("ndv.imshow", show)
    yield viewers
    for viewer in viewers:
        viewer.close()
