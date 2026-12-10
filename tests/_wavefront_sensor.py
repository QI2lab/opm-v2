"""Independent, linear HASO sensor and interaction-matrix simulation."""

from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from tests._hardware_mocks import WaveKitDriver, _spy_component

_SENSOR_SCALE = 10000
_Statistics = namedtuple("_Statistics", "rms pv max min")


class _HasoCamera:
    """Measure spot displacement from a pair of pixel intensities per slope."""

    def __init__(self, mirror):
        self.mirror = mirror
        self.connected = False
        self.acquiring = False
        self.parameters = {}

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.acquiring = self.connected = False

    def start(self, *_):
        assert self.connected
        self.acquiring = True

    def stop(self):
        self.acquiring = False

    def set_parameter_value(self, name, value):
        self.parameters[name] = value

    def get_parameter_value(self, name):
        return self.parameters[name]

    def snap_raw_image(self):
        assert self.connected
        # Wavefront sampling depends on independent actuator readback, not on
        # the commands or coefficient arrays tracked by the controller.
        slopes = self.mirror.aberration + self.mirror.influence @ self.mirror.voltage
        intensities = 32768 + _SENSOR_SCALE * np.stack((-slopes, slopes))
        data = np.rint(intensities).clip(0, 65535).astype(np.uint16)
        return SimpleNamespace(get_data=data.copy)

    def get_raw_image(self):
        assert self.acquiring
        return self.snap_raw_image()


def _measure_slopes(image):
    """Decode the small-signal, two-pixel subaperture model."""
    return np.diff(image.get_data().astype(float), axis=0)[0] / (2 * _SENSOR_SCALE)


def _filter_slopes(slopes, *flags):
    """Use five independent low-order groups and one higher-order group."""
    filtered = slopes.copy()
    for index, remove in enumerate(flags[: min(5, len(slopes))]):
        if remove:
            filtered[index] = 0
    if len(flags) == 6 and flags[5]:
        filtered[5:] = 0
    return filtered


class _HasoData:
    """Hold raw slopes and the output of the ordered SDK processors."""

    def __init__(self, hasoslopes):
        self.set_hasoslopes(hasoslopes)

    def set_hasoslopes(self, slopes):
        self.raw = slopes.copy()
        self.processed = slopes.copy()

    def apply_slopes_post_processor_list(self, processors):
        self.processed = self.raw.copy()
        for process in processors.operations:
            self.processed = process(self.processed)

    def get_hasoslopes(self):
        return self.processed.copy(), self.raw.copy()


class WavefrontSensorDriver(WaveKitDriver):
    """Run WFS calibration and correction with measured linear optical feedback.

    Up to 32 independent slope groups receive coupled contributions from the
    actuators. The SDK command matrix is the inverse of the measured response;
    no correction or phase result is predetermined by the test.
    """

    def __init__(self, *, actuator_count=52):
        super().__init__(actuator_count=actuator_count)
        count = min(32, actuator_count)
        influence = np.zeros((count, actuator_count))
        indices = np.arange(actuator_count)
        influence[indices % count, indices] = 1.0
        self.influence = influence + np.roll(influence, 1, axis=0) * 0.125
        self.aberration = (np.arange(count) - count / 2) * 0.01
        self.interaction = self.influence.copy()
        self.invalid_actuators = set()
        self.camera = _HasoCamera(self)
        self.Camera = MagicMock(return_value=MagicMock(wraps=self.camera))
        self.HasoSlopes = MagicMock(side_effect=self._haso_slopes)
        self.HasoEngine = lambda **_: SimpleNamespace(
            compute_slopes=lambda image, _: (None, _measure_slopes(image))
        )
        self.HasoData = _HasoData
        self.SlopesPostProcessorList = MagicMock(side_effect=self._processor_list)
        self.SlopesPostProcessor = SimpleNamespace(
            apply_filter=_filter_slopes, apply_substractor=np.subtract
        )
        self.ComputePhaseSet = SimpleNamespace
        self.LoopSmoothing = SimpleNamespace
        self.Compute = SimpleNamespace(
            phase_zonal=lambda _, data: self._phase(data.get_hasoslopes()[0])
        )
        self.Phase = lambda *, hasoslopes, type_, filter_: self._phase(
            _filter_slopes(hasoslopes, *filter_)
        )
        self.E_CAMERA_ACQUISITION_MODE = SimpleNamespace(NEW="new")
        self.E_CAMERA_SYNCHRONIZATION_MODE = SimpleNamespace(SYNCHRONOUS="synchronous")
        self.E_COMPUTEPHASESET = SimpleNamespace(ZONAL="zonal")
        self.uint2D = lambda *args: args
        manager = self.CorrDataManager.return_value
        self.CorrDataManager.side_effect = self._load_manager
        manager.get_specifications.side_effect = self._specifications
        manager.compute_interaction_matrix = MagicMock(wraps=self._compute_interaction)
        manager.save_backup_file = MagicMock(wraps=self._save_matrix)
        manager.get_diagnostic_singular_vector = lambda: np.linalg.svd(
            self.interaction, compute_uv=False
        )
        manager.compute_closed_loop_iteration = MagicMock(wraps=self._closed_loop_delta)

    def get_actuator_prefs(self, index):
        prefs = super().get_actuator_prefs(index)
        if index in self.invalid_actuators:
            prefs.validity = "invalid"
        return prefs

    def _specifications(self):
        return SimpleNamespace(
            nb_actuators=self.voltage.size,
            dimensions=self.influence.shape,
            haso_serial_number="simulated",
        )

    def _load_manager(self, *, interaction_matrix_file_path=None, **_):
        if interaction_matrix_file_path is not None:
            path = Path(interaction_matrix_file_path)
            if path.is_file() and path.stat().st_size:
                self.interaction = np.load(path)
        return self.CorrDataManager.return_value

    def _haso_slopes(
        self,
        *,
        image=None,
        config_file_path=None,
        start_subpupil=None,
        hasoslopes=None,
        dimensions=None,
        serial_number=None,
    ):
        if image is not None:
            assert config_file_path is not None and start_subpupil is not None
            return _measure_slopes(image)
        if hasoslopes is not None:
            return hasoslopes.copy()
        assert dimensions is not None and serial_number is not None
        return np.zeros(self.influence.shape[0])

    def _compute_interaction(self, slopes):
        pairs = np.asarray(slopes).reshape(self.voltage.size, 2, -1)
        self.interaction = (
            (pairs[:, 0] - pairs[:, 1]) / (2 * self._calibration_amplitude)
        ).T

    def _save_matrix(self, path, _description):
        with open(path, "wb") as stream:
            np.save(stream, self.interaction)

    def compute_command_matrix(self):
        super().compute_command_matrix()
        self._inverse = np.linalg.pinv(self.interaction)

    def _closed_loop_delta(self, slopes, _tilt_check, _smoothing, gain):
        return -gain * (self._inverse @ slopes), gain

    def _processor_list(self):
        operations = []
        processors = _spy_component(
            SimpleNamespace(
                operations=operations,
                insert_filter=lambda index, *flags: operations.insert(
                    index, lambda slopes: _filter_slopes(slopes, *flags)
                ),
                delete_processor=operations.pop,
                insert_substractor=lambda index, reference, _: operations.insert(
                    index, lambda slopes: slopes - reference
                ),
            )
        )
        self.SlopesPostProcessorList.return_value = processors
        return processors

    def _phase(self, slopes):
        data = slopes.reshape(4, 8) if slopes.size == 32 else slopes[None, :]
        stats = _Statistics(
            float(np.std(slopes)),
            float(np.ptp(slopes)),
            float(slopes.max()),
            float(slopes.min()),
        )
        return SimpleNamespace(get_statistics=lambda: stats, get_data=lambda: (data,))
