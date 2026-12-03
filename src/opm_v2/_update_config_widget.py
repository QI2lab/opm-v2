"""
Qt widget for editing the OPM configuration.

2025/03/07 Sheppard: Initial setup
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any


import json
from copy import deepcopy

from pymmcore_gui._qt.QtCore import QSignalBlocker, Qt, Signal
from pymmcore_gui._qt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from opm_v2.utils.ao_o3_stack import METRIC_NAME as O3_STACK_METRIC
from opm_v2.utils.ao_policy import SEQUENTIAL_CORRECTIONS, correction_settings
from opm_v2.utils.laser_modes import (
    INTERLEAVED,
    SIMULTANEOUS_PRESETS,
    is_simultaneous,
    normalize_laser_mode,
    simultaneous_channel_indices,
)

MIN_AO_POSITIONS = 1
MAX_AO_POSITIONS = 20
MAX_AO_ITERATIONS = 10
MAX_STAGE_RANGE = 1000
MIN_READOUT_MS = 4.867647
MAX_READOUT_MS = 963.8


class OPMSettingsV2(QWidget):
    """Edit acquisition settings stored in the OPM JSON configuration."""

    settings_changed = Signal(dict)
    run_requested = Signal()
    stop_requested = Signal()
    picard_shutter_requested = Signal(bool)

    def __init__(self, config_path: Path, parent: QWidget | None = None) -> None:
        """Initialize settings controls from an OPM configuration file.

        Parameters
        ----------
        config_path : Path
            JSON configuration file updated by the widget.
        parent : QWidget or None
            Parent widget supplied by pymmcore-gui.
        """
        super().__init__(parent)

        self.config_path = config_path
        with open(self.config_path) as config_file:
            config = json.load(config_file)

        positions_config = config.setdefault("acq_config", {}).setdefault(
            "Positions", {}
        )
        positions_config.setdefault("sample_depth_start_um", 0.0)
        positions_config.setdefault("sample_depth_end_um", 0.0)
        positions_config.setdefault("z_axis_overlap", 0.15)

        ao_config = config["acq_config"]["AO"]
        ao_config.update(correction_settings(ao_config))
        # Retire the unvalidated experimental metric from previously saved configs.
        config["OPM"]["ao_metrics"] = [
            metric for metric in config["OPM"]["ao_metrics"] if metric != "energy_3d_o3"
        ]
        if ao_config.get("metric") == "energy_3d_o3":
            ao_config["metric"] = O3_STACK_METRIC
            ao_config["ao_mode"] = "none"
        if O3_STACK_METRIC not in config["OPM"]["ao_metrics"]:
            config["OPM"]["ao_metrics"].append(O3_STACK_METRIC)
        for key, default in {
            "alignment_refocus_every_n_modes": 0,
            "o3_stack_range_um": 4.0,
            "o3_stack_step_um": 0.5,
            "o3_tilt_deg": 30.0,
            "o3_pixel_size_um": 0.115,
        }.items():
            ao_config.setdefault(key, default)
        self.config = config
        self.widgets = {}
        self.create_ui()
        self.update_config()

    def create_spinbox(
        self,
        value: int = 0,
        min: int = 0,
        max: int = 100,
        width: int = 80,
        connect_to_fn: Callable[..., Any] | list[Callable[..., Any]] | None = None,
    ) -> QSpinBox:
        """Create a configured integer spin box.

        Parameters
        ----------
        value : int
            Initial value.
        min : int
            Minimum allowed value.
        max : int
            Maximum allowed value.
        width : int
            Fixed widget width in pixels.
        connect_to_fn : callable, list[callable], or None
            Callback or callbacks connected to value changes.

        Returns
        -------
        QSpinBox
            Configured integer spin box.
        """
        spbx = QSpinBox()
        spbx.setRange(min, max)
        spbx.setValue(value)
        spbx.setFixedWidth(width)
        spbx.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if isinstance(connect_to_fn, list):
            for fn in connect_to_fn:
                spbx.valueChanged.connect(fn)
        elif connect_to_fn:
            spbx.valueChanged.connect(connect_to_fn)

        return spbx

    def create_combobox(
        self,
        items: list,
        width: int = 80,
        current: str | None = None,
        connect_to_fn: Callable[..., Any] | list[Callable[..., Any]] | None = None,
    ) -> QComboBox:
        """Create a configured combo box.

        Parameters
        ----------
        items : list[str]
            Display values added to the combo box.
        width : int
            Fixed widget width in pixels.
        current : str or None
            Initial selected value, or ``None`` to select the first item.
        connect_to_fn : callable, list[callable], or None
            Callback or callbacks connected to selection changes.

        Returns
        -------
        QComboBox
            Configured combo box.
        """
        cmbx = QComboBox()
        cmbx.addItems(items)
        if current is not None:
            cmbx.setCurrentText(current)
        cmbx.setFixedWidth(width)
        if isinstance(connect_to_fn, list):
            for fn in connect_to_fn:
                cmbx.currentIndexChanged.connect(fn)
        elif connect_to_fn:
            cmbx.currentIndexChanged.connect(connect_to_fn)
        return cmbx

    def create_slider(
        self,
        value: int = 0,
        min: int = 0,
        max: int = 100,
        interval: int = 1,
        connect_to_fn: Callable[..., Any] | list[Callable[..., Any]] | None = None,
    ) -> QSlider:
        """Create a configured horizontal integer slider.

        Parameters
        ----------
        value : int
            Initial value.
        min : int
            Minimum allowed value.
        max : int
            Maximum allowed value.
        interval : int
            Tick interval.
        connect_to_fn : callable, list[callable], or None
            Callback or callbacks connected to value changes.

        Returns
        -------
        QSlider
            Configured horizontal slider.
        """
        sldr = QSlider(Qt.Orientation.Horizontal)
        sldr.setValue(int(value))
        sldr.setRange(min, max)
        sldr.setTickInterval(interval)
        if isinstance(connect_to_fn, list):
            for fn in connect_to_fn:
                sldr.valueChanged.connect(fn)
        elif connect_to_fn:
            sldr.valueChanged.connect(connect_to_fn)
        return sldr

    def create_dbspinbox(
        self,
        value: int = 0,
        min: int = 0,
        max: int = 100,
        precision: int = 0,
        interval: int = 1,
        width: int = 80,
        connect_to_fn: Callable[..., Any] | list[Callable[..., Any]] | None = None,
    ) -> QDoubleSpinBox:
        """Create a configured floating-point spin box.

        Parameters
        ----------
        value : float
            Initial value.
        min : float
            Minimum allowed value.
        max : float
            Maximum allowed value.
        precision : int
            Number of displayed decimal places.
        interval : float
            Step applied by the controls.
        width : int
            Fixed widget width in pixels.
        connect_to_fn : callable, list[callable], or None
            Callback or callbacks connected to value changes.

        Returns
        -------
        QDoubleSpinBox
            Configured floating-point spin box.
        """
        dbspbx = QDoubleSpinBox()
        dbspbx.setRange(min, max)
        dbspbx.setDecimals(precision)
        dbspbx.setSingleStep(interval)
        dbspbx.setValue(value)
        dbspbx.setFixedWidth(width)
        dbspbx.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if isinstance(connect_to_fn, list):
            for fn in connect_to_fn:
                dbspbx.valueChanged.connect(fn)
        elif connect_to_fn:
            dbspbx.valueChanged.connect(connect_to_fn)
        return dbspbx

    def create_ui(self) -> None:
        """Build and arrange all OPM acquisition settings controls."""
        # --------------------------------------------------------------------#
        # Create AO optimization settings
        # --------------------------------------------------------------------#

        self.cmbx_ao_active_channel = self.create_combobox(
            self.config["OPM"]["channel_ids"],
            current=self.config["acq_config"]["AO"]["active_channel_id"],
            connect_to_fn=self.update_config,
        )
        self.layout_ao_active_channel = QHBoxLayout()
        self.layout_ao_active_channel.addWidget(QLabel("Active Channel"))
        self.layout_ao_active_channel.addWidget(self.cmbx_ao_active_channel)

        self.spbx_active_channel_power = self.create_dbspinbox(
            value=self.config["acq_config"]["AO"]["active_channel_power"],
            connect_to_fn=self.update_config,
        )
        self.layout_active_channel_power = QHBoxLayout()
        self.layout_active_channel_power.addWidget(QLabel("Laser power (%):"))
        self.layout_active_channel_power.addWidget(self.spbx_active_channel_power)

        self.spbx_ao_exposure = self.create_dbspinbox(
            value=self.config["acq_config"]["AO"]["exposure_ms"],
            min=2,
            max=1000,
            connect_to_fn=self.update_config,
        )
        self.layout_ao_exposure = QHBoxLayout()
        self.layout_ao_exposure.addWidget(QLabel("Exposure (ms):"))
        self.layout_ao_exposure.addWidget(self.spbx_ao_exposure)

        self.spbx_ao_mirror_range = self.create_dbspinbox(
            value=int(self.config["acq_config"]["AO"]["image_mirror_range_um"]),
            min=5,
            max=250,
            connect_to_fn=self.update_config,
        )
        self.layout_ao_mirror_range = QHBoxLayout()
        self.layout_ao_mirror_range.addWidget(
            QLabel("Projection/Image mirror range (\u00b5):")
        )
        self.layout_ao_mirror_range.addWidget(self.spbx_ao_mirror_range)

        self.cmbx_ao_mode = self.create_combobox(
            items=self.config["OPM"]["ao_modes"],
            width=125,
            current=self.config["acq_config"]["AO"]["ao_mode"],
            connect_to_fn=self.update_config,
        )
        self.layout_ao_mode = QHBoxLayout()
        self.layout_ao_mode.addWidget(QLabel("AO mode:"))
        self.layout_ao_mode.addWidget(self.cmbx_ao_mode)

        self.cmbx_ao_mirror = self.create_combobox(
            items=self.config["OPM"]["ao_mirror_states"],
            width=125,
            current=self.config["acq_config"]["AO"]["starting_correction"],
            connect_to_fn=self.update_config,
        )

        self.cmbx_ao_starting_correction = self.cmbx_ao_mirror
        self.cmbx_ao_sequential_correction = self.create_combobox(
            items=SEQUENTIAL_CORRECTIONS,
            width=290,
            current=self.config["acq_config"]["AO"]["sequential_correction"],
            connect_to_fn=self.update_config,
        )
        self.cmbx_ao_mirror.setToolTip(
            "Changing this selection immediately applies the correction to the mirror. "
            "Also use it as the starting correction for acquisition AO."
        )
        self.cmbx_ao_sequential_correction.setToolTip(
            "Reuse the starting correction, chain completed AO results within this "
            "acquisition, or use the matching position from the preceding Z layer. "
            "Previous-Z history starts afresh at each timepoint."
        )
        self.layout_ao_sequential = QHBoxLayout()
        self.layout_ao_sequential.addWidget(QLabel("Sequential correction:"))
        self.layout_ao_sequential.addWidget(self.cmbx_ao_sequential_correction)

        self.cmbx_ao_metric = self.create_combobox(
            items=self.config["OPM"]["ao_metrics"],
            width=125,
            current=self.config["acq_config"]["AO"]["metric"],
            connect_to_fn=self.update_config,
        )

        self.layout_ao_metric = QHBoxLayout()
        self.layout_ao_metric.addWidget(QLabel("Metric:"))
        self.layout_ao_metric.addWidget(self.cmbx_ao_metric)
        self.cmbx_ao_metric.setToolTip(
            "gauss_3d_o3: 3D Gaussian plus fixed-core energy score. Uses a manually "
            "enabled alignment beam; imaging lasers are off and the existing "
            "alignment shutter stays closed."
        )
        self.group_o3_stack = QGroupBox("O3 stack (manual alignment beam)")
        o3_layout = QVBoxLayout()
        self.o3_stack_widgets = {}
        for key, label, maximum, precision in (
            ("o3_stack_range_um", "Full O3 range (µm):", 100.0, 2),
            ("o3_stack_step_um", "O3 step (µm):", 10.0, 3),
            ("o3_tilt_deg", "O2-O3 angle (degrees):", 89.0, 2),
            ("o3_pixel_size_um", "Remote pixel size (µm):", 10.0, 4),
        ):
            row = QHBoxLayout()
            control = self.create_dbspinbox(
                value=self.config["acq_config"]["AO"][key],
                min=0.001,
                max=maximum,
                precision=precision,
                interval=0.1,
                connect_to_fn=self.update_config,
            )
            row.addWidget(QLabel(label))
            row.addWidget(control)
            o3_layout.addLayout(row)
            self.o3_stack_widgets[key] = control
        note = QLabel(
            "Camera Y tilt; stationary mirrors. Averaged frames applies per plane. "
            "Range/step must be even (default: 9 planes). Enable the external beam manually."
        )
        note.setWordWrap(True)
        o3_layout.addWidget(note)
        self.group_o3_stack.setLayout(o3_layout)
        self.group_o3_stack.setVisible(
            self.cmbx_ao_metric.currentText() == O3_STACK_METRIC
        )
        self.cmbx_ao_metric.currentTextChanged.connect(
            lambda metric: self.group_o3_stack.setVisible(metric == O3_STACK_METRIC)
        )

        self.layout_ao_mirror = QHBoxLayout()
        self.layout_ao_mirror.addWidget(QLabel("Starting correction:"))
        self.layout_ao_mirror.addWidget(self.cmbx_ao_mirror)

        self.cmbx_ao_accept = self.create_combobox(
            items=self.config["OPM"]["ao_comparison_mode"],
            width=125,
            current=self.config["acq_config"]["AO"]["metric_acceptance"],
            connect_to_fn=self.update_config,
        )
        self.layout_ao_accept = QHBoxLayout()
        self.layout_ao_accept.addWidget(QLabel("AO Metric Accept:"))
        self.layout_ao_accept.addWidget(self.cmbx_ao_accept)

        self.cmbx_ao_modes = self.create_combobox(
            items=self.config["OPM"]["ao_modes_to_optimize"],
            width=125,
            current=self.config["acq_config"]["AO"]["modes_to_optimize"],
            connect_to_fn=self.update_config,
        )

        self.layout_ao_modes = QHBoxLayout()
        self.layout_ao_modes.addWidget(QLabel("Modes to Opt.:"))
        self.layout_ao_modes.addWidget(self.cmbx_ao_modes)

        self.cmbx_ao_daq_mode = self.create_combobox(
            items=self.config["OPM"]["daq_modes"],
            width=125,
            current=self.config["acq_config"]["AO"]["daq_mode"],
            connect_to_fn=self.update_config,
        )
        self.layout_ao_daq_mode = QHBoxLayout()
        self.layout_ao_daq_mode.addWidget(QLabel("DAQ mode:"))
        self.layout_ao_daq_mode.addWidget(self.cmbx_ao_daq_mode)

        self.spbx_num_iterations = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["num_iterations"],
            min=1,
            max=10,
            connect_to_fn=self.update_config,
        )
        self.layout_num_iterations = QHBoxLayout()
        self.layout_num_iterations.addWidget(QLabel("Number of iterations:"))
        self.layout_num_iterations.addWidget(self.spbx_num_iterations)

        self.spbx_num_mode_samples = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["num_mode_samples"],
            min=3,
            max=10,
            connect_to_fn=self.update_config,
        )
        self.layout_num_mode_samples = QHBoxLayout()
        self.layout_num_mode_samples.addWidget(QLabel("Number of Samples:"))
        self.layout_num_mode_samples.addWidget(self.spbx_num_mode_samples)

        self.spbx_mode_delta = self.create_dbspinbox(
            value=self.config["acq_config"]["AO"]["mode_delta"],
            max=1.0,
            interval=0.01,
            precision=2,
            connect_to_fn=self.update_config,
        )
        self.layout_mode_delta = QHBoxLayout()
        self.layout_mode_delta.addWidget(QLabel("Initial mode delta:"))
        self.layout_mode_delta.addWidget(self.spbx_mode_delta)

        self.spbx_mode_alpha = self.create_dbspinbox(
            value=self.config["acq_config"]["AO"]["mode_alpha"],
            max=1.0,
            precision=2,
            interval=0.1,
            connect_to_fn=self.update_config,
        )
        self.layout_mode_alpha = QHBoxLayout()
        self.layout_mode_alpha.addWidget(QLabel("Mode range alpha:"))
        self.layout_mode_alpha.addWidget(self.spbx_mode_alpha)

        self.spbx_metric_precision = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["metric_precision"],
            max=10,
            connect_to_fn=self.update_config,
        )
        self.layout_metric_prec = QHBoxLayout()
        self.layout_metric_prec.addWidget(QLabel("Metric precision:"))
        self.layout_metric_prec.addWidget(self.spbx_metric_precision)

        self.spbx_averaged_frames = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["num_averaged_frames"],
            min=1,
            max=100,
            connect_to_fn=self.update_config,
        )
        self.layout_averaged_frames = QHBoxLayout()
        self.layout_averaged_frames.addWidget(QLabel("Averaged frames:"))
        self.layout_averaged_frames.addWidget(self.spbx_averaged_frames)

        self.spbx_alignment_refocus = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["alignment_refocus_every_n_modes"],
            min=0,
            max=1000,
            connect_to_fn=self.update_config,
        )
        self.spbx_alignment_refocus.setSpecialValueText("Off")
        self.spbx_alignment_refocus.setToolTip(
            "Initial alignment only: optimize now, 2D, non-stack metric. "
            "Run O2-O3 autofocus after every N attempted modes, before the next mode. "
            "Uses current illumination and exposure; no shutter control."
        )
        self.layout_alignment_refocus = QHBoxLayout()
        self.layout_alignment_refocus.addWidget(
            QLabel("Alignment: refocus every N modes:")
        )
        self.layout_alignment_refocus.addWidget(self.spbx_alignment_refocus)

        self.spbx_num_scan_positions = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["num_scan_positions"],
            min=MIN_AO_POSITIONS,
            max=MAX_AO_POSITIONS,
            connect_to_fn=self.update_config,
        )
        self.spbx_num_tile_positions = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["num_tile_positions"],
            min=MIN_AO_POSITIONS,
            max=MAX_AO_POSITIONS,
            connect_to_fn=self.update_config,
        )
        self.layout_num_scan_positions = QHBoxLayout()
        self.layout_num_scan_positions.addWidget(QLabel("AO grid scan axis positions:"))
        self.layout_num_scan_positions.addWidget(self.spbx_num_scan_positions)
        self.layout_num_tile_positions = QHBoxLayout()
        self.layout_num_tile_positions.addWidget(QLabel("AO grid tile axis positions:"))
        self.layout_num_tile_positions.addWidget(self.spbx_num_tile_positions)

        self.cmbx_ao_camera_mode = self.create_combobox(
            ["on", "off"],
            current=self.config["acq_config"]["AO"]["lightsheet_mode"],
            connect_to_fn=self.update_config,
        )
        self.layout_camera_mode = QHBoxLayout()
        self.layout_camera_mode.addWidget(QLabel("LS camera mode:"))
        self.layout_camera_mode.addWidget(self.cmbx_ao_camera_mode)

        self.spbx_readout_time = self.create_dbspinbox(
            value=self.config["acq_config"]["AO"]["readout_ms"],
            min=MIN_READOUT_MS,
            max=MAX_READOUT_MS,
            precision=3,
            interval=1,
            connect_to_fn=self.update_config,
        )
        self.layout_readout_time = QHBoxLayout()
        self.layout_readout_time.addWidget(QLabel("LS camera readout time (ms):"))
        self.layout_readout_time.addWidget(self.spbx_readout_time)

        # --------------------------------------------------------------------#
        # Populate AO group
        # --------------------------------------------------------------------#

        self.group_ao_main = QGroupBox("AO optimization settings")
        self.layout_ao_main = QVBoxLayout()
        self.layout_ao_main.addLayout(self.layout_ao_mirror)
        self.layout_ao_main.addLayout(self.layout_ao_sequential)
        self.layout_ao_main.addLayout(self.layout_ao_mode)
        self.layout_ao_main.addLayout(self.layout_ao_metric)
        self.layout_ao_main.addWidget(self.group_o3_stack)
        self.layout_ao_main.addLayout(self.layout_ao_accept)
        self.layout_ao_main.addLayout(self.layout_ao_modes)
        self.layout_ao_main.addLayout(self.layout_ao_daq_mode)
        self.layout_ao_main.addLayout(self.layout_ao_active_channel)
        self.layout_ao_main.addLayout(self.layout_active_channel_power)
        self.layout_ao_main.addLayout(self.layout_ao_exposure)
        self.layout_ao_main.addLayout(self.layout_ao_mirror_range)
        self.layout_ao_main.addLayout(self.layout_num_iterations)
        self.layout_ao_main.addLayout(self.layout_num_mode_samples)
        self.layout_ao_main.addLayout(self.layout_mode_delta)
        self.layout_ao_main.addLayout(self.layout_mode_alpha)
        self.layout_ao_main.addLayout(self.layout_metric_prec)
        self.layout_ao_main.addLayout(self.layout_averaged_frames)
        self.layout_ao_main.addLayout(self.layout_alignment_refocus)
        self.layout_ao_main.addLayout(self.layout_num_scan_positions)
        self.layout_ao_main.addLayout(self.layout_num_tile_positions)
        self.layout_ao_main.addLayout(self.layout_camera_mode)
        self.layout_ao_main.addLayout(self.layout_readout_time)
        self.group_ao_main.setLayout(self.layout_ao_main)

        # --------------------------------------------------------------------#
        # Update widgets dict with new entries
        # --------------------------------------------------------------------#

        self.widgets.update(
            {
                "AO": {
                    **self.o3_stack_widgets,
                    "metric": self.cmbx_ao_metric,
                    "modes_to_optimize": self.cmbx_ao_modes,
                    "metric_acceptance": self.cmbx_ao_accept,
                    "mode_delta": self.spbx_mode_delta,
                    "mode_alpha": self.spbx_mode_alpha,
                    "num_iterations": self.spbx_num_iterations,
                    "num_mode_samples": self.spbx_num_mode_samples,
                    "num_scan_positions": self.spbx_num_scan_positions,
                    "num_tile_positions": self.spbx_num_tile_positions,
                    "image_mirror_range_um": self.spbx_ao_mirror_range,
                    "channel_id": self.cmbx_ao_active_channel,
                    "channel_power": self.spbx_active_channel_power,
                    "active_channel_id": self.cmbx_ao_active_channel,
                    "active_channel_power": self.spbx_active_channel_power,
                    "exposure_ms": self.spbx_ao_exposure,
                    "ao_mode": self.cmbx_ao_mode,
                    "metric_precision": self.spbx_metric_precision,
                    "mirror_state": self.cmbx_ao_mirror,
                    "starting_correction": self.cmbx_ao_starting_correction,
                    "sequential_correction": self.cmbx_ao_sequential_correction,
                    "lightsheet_mode": self.cmbx_ao_camera_mode,
                    "readout_ms": self.spbx_readout_time,
                    "num_averaged_frames": self.spbx_averaged_frames,
                    "alignment_refocus_every_n_modes": self.spbx_alignment_refocus,
                }
            }
        )

        # --------------------------------------------------------------------#
        # Create imaging mode + options widgets
        # --------------------------------------------------------------------#

        self.group_opm_main = QGroupBox("OPM imaging settings")
        self.layout_opm_main = QVBoxLayout()

        self.cmbx_opm_mode = self.create_combobox(
            items=self.config["OPM"]["imaging_modes"],
            width=125,
            current=self.config["acq_config"]["opm_mode"],
            connect_to_fn=self.update_config,
        )
        self.layout_opm_mode = QHBoxLayout()
        self.layout_opm_mode.addWidget(QLabel("OPM mode:"))
        self.layout_opm_mode.addWidget(self.cmbx_opm_mode)

        self.cmbx_laser_mode = self.create_combobox(
            items=[INTERLEAVED, *SIMULTANEOUS_PRESETS],
            width=210,
            current=normalize_laser_mode(
                self.config["acq_config"]["DAQ"].get("laser_mode", INTERLEAVED)
            ),
            connect_to_fn=self.update_config,
        )
        self.cmbx_laser_mode.setToolTip(
            "Interleaved requires identical exposure times for every enabled channel. "
            "Simultaneous acquires one combined channel using the selected pair and both laser powers. "
            "Set equal exposure times for the selected pair. Other lasers are excluded."
        )
        self.layout_laser_mode = QHBoxLayout()
        self.layout_laser_mode.addWidget(QLabel("Laser mode:"))
        self.layout_laser_mode.addWidget(self.cmbx_laser_mode)

        self.cmbx_o2o3_mode = self.create_combobox(
            items=self.config["OPM"]["autofocus_frequencies"],
            width=125,
            current=self.config["acq_config"]["o2o3_mode"],
            connect_to_fn=self.update_config,
        )
        self.layout_o2o3_mode = QHBoxLayout()
        self.layout_o2o3_mode.addWidget(QLabel("O2O3 Autofocus:"))
        self.layout_o2o3_mode.addWidget(self.cmbx_o2o3_mode)

        self.picard_shutter_button = QPushButton()
        self.picard_shutter_button.setCheckable(True)
        self.picard_shutter_button.setMinimumWidth(180)
        self.picard_shutter_button.setStyleSheet(
            """
            QPushButton {
                background-color: #4b5563;
                color: white;
                border: 1px solid #374151;
                border-radius: 4px;
                font-weight: 600;
                padding: 6px 10px;
            }
            QPushButton:hover {
                background-color: #6b7280;
            }
            QPushButton:checked {
                background-color: #f59e0b;
                color: #111827;
                border-color: #b45309;
            }
            QPushButton:checked:hover {
                background-color: #fbbf24;
            }
            """
        )
        self.picard_shutter_button.toggled.connect(self._update_picard_shutter_button)
        self.picard_shutter_button.clicked.connect(self.picard_shutter_requested.emit)
        self.set_picard_shutter_open(False)
        self.layout_picard_shutter = QHBoxLayout()
        self.layout_picard_shutter.addWidget(QLabel("O2O3 Picard shutter:"))
        self.layout_picard_shutter.addWidget(self.picard_shutter_button)

        self.cmbx_fluidics_mode = self.create_combobox(
            items=self.config["OPM"]["fluidics_modes"],
            width=125,
            current=self.config["acq_config"]["fluidics"],
            connect_to_fn=self.update_config,
        )
        self.layout_fluidics_mode = QHBoxLayout()
        self.layout_fluidics_mode.addWidget(QLabel("Fluidics rounds:"))
        self.layout_fluidics_mode.addWidget(self.cmbx_fluidics_mode)

        self.cmbx_laser_blanking = self.create_combobox(
            items=["on", "off"],
            current=(
                "on" if self.config["acq_config"]["DAQ"]["laser_blanking"] else "off"
            ),
            connect_to_fn=self.update_config,
        )
        self.layout_laser_blanking = QHBoxLayout()
        self.layout_laser_blanking.addWidget(QLabel("Laser blanking:"))
        self.layout_laser_blanking.addWidget(self.cmbx_laser_blanking)

        # --------------------------------------------------------------------#
        # Populate OPM mode settings group
        # --------------------------------------------------------------------#

        self.layout_opm_settings = QVBoxLayout()
        self.layout_opm_settings.addLayout(self.layout_opm_mode)
        self.layout_opm_settings.addLayout(self.layout_laser_mode)
        self.layout_opm_settings.addLayout(self.layout_o2o3_mode)
        self.layout_opm_settings.addLayout(self.layout_picard_shutter)
        self.layout_opm_settings.addLayout(self.layout_fluidics_mode)
        self.layout_opm_settings.addLayout(self.layout_laser_blanking)
        self.group_opm_settings = QGroupBox("OPM modes/settings")
        self.group_opm_settings.setLayout(self.layout_opm_settings)

        # --------------------------------------------------------------------#
        # Create channel widgets
        # --------------------------------------------------------------------#

        channel_powers = self.config["acq_config"]["DAQ"]["channel_powers"]
        channel_exposures = self.config["acq_config"]["DAQ"]["channel_exposures_ms"]
        channel_states = self.config["acq_config"]["DAQ"]["channel_states"]

        self.sldr_405_power = self.create_slider(
            value=channel_powers[0], connect_to_fn=self.update_405_spbx
        )
        self.spbx_405_power = self.create_dbspinbox(
            value=channel_powers[0],
            precision=2,
            connect_to_fn=[self.update_405_slider, self.update_405_state],
        )
        self.spbx_405_exp = self.create_dbspinbox(
            value=channel_exposures[0],
            max=1000,
            precision=2,
            connect_to_fn=self.update_405_state,
        )
        self.chx_405_state = QCheckBox()
        self.chx_405_state.setChecked(channel_states[0])
        self.chx_405_state.checkStateChanged.connect(self.update_405_state)

        self.layout_405 = QHBoxLayout()
        self.layout_405.addWidget(QLabel("405nm:"))
        self.layout_405.addWidget(self.sldr_405_power)
        self.layout_405.addWidget(self.spbx_405_power)
        self.layout_405.addWidget(QLabel("%"))
        self.layout_405.addWidget(self.spbx_405_exp)
        self.layout_405.addWidget(QLabel("ms"))
        self.layout_405.addWidget(self.chx_405_state)

        self.sldr_488_power = self.create_slider(
            value=channel_powers[1], connect_to_fn=self.update_488_spbx
        )
        self.spbx_488_power = self.create_dbspinbox(
            value=channel_powers[1],
            precision=2,
            connect_to_fn=[self.update_488_slider, self.update_488_state],
        )
        self.spbx_488_exp = self.create_dbspinbox(
            value=channel_exposures[1],
            precision=2,
            max=1000,
            connect_to_fn=self.update_488_state,
        )

        self.chx_488_state = QCheckBox()
        self.chx_488_state.setChecked(channel_states[1])
        self.chx_488_state.checkStateChanged.connect(self.update_488_state)

        self.layout_488 = QHBoxLayout()
        self.layout_488.addWidget(QLabel("488nm:"))
        self.layout_488.addWidget(self.sldr_488_power)
        self.layout_488.addWidget(self.spbx_488_power)
        self.layout_488.addWidget(QLabel("%"))
        self.layout_488.addWidget(self.spbx_488_exp)
        self.layout_488.addWidget(QLabel("ms"))
        self.layout_488.addWidget(self.chx_488_state)

        self.sldr_561_power = self.create_slider(
            value=channel_powers[2], connect_to_fn=self.update_561_spbx
        )
        self.spbx_561_power = self.create_dbspinbox(
            value=channel_powers[2],
            precision=2,
            connect_to_fn=[self.update_561_slider, self.update_561_state],
        )
        self.spbx_561_exp = self.create_dbspinbox(
            value=channel_exposures[2],
            precision=2,
            max=1000,
            connect_to_fn=self.update_561_state,
        )

        self.chx_561_state = QCheckBox()
        self.chx_561_state.setChecked(channel_states[2])
        self.chx_561_state.checkStateChanged.connect(self.update_561_state)

        self.layout_561 = QHBoxLayout()
        self.layout_561.addWidget(QLabel("561nm:"))
        self.layout_561.addWidget(self.sldr_561_power)
        self.layout_561.addWidget(self.spbx_561_power)
        self.layout_561.addWidget(QLabel("%"))
        self.layout_561.addWidget(self.spbx_561_exp)
        self.layout_561.addWidget(QLabel("ms"))
        self.layout_561.addWidget(self.chx_561_state)

        self.sldr_638_power = self.create_slider(
            value=channel_powers[3], connect_to_fn=self.update_638_spbx
        )
        self.spbx_638_power = self.create_dbspinbox(
            value=channel_powers[3],
            precision=2,
            connect_to_fn=[self.update_638_slider, self.update_638_state],
        )
        self.spbx_638_exp = self.create_dbspinbox(
            value=channel_exposures[3],
            precision=2,
            max=1000,
            connect_to_fn=self.update_638_state,
        )

        self.chx_638_state = QCheckBox()
        self.chx_638_state.setChecked(channel_states[3])
        self.chx_638_state.checkStateChanged.connect(self.update_638_state)

        self.layout_638 = QHBoxLayout()
        self.layout_638.addWidget(QLabel("637nm:"))
        self.layout_638.addWidget(self.sldr_638_power)
        self.layout_638.addWidget(self.spbx_638_power)
        self.layout_638.addWidget(QLabel("%"))
        self.layout_638.addWidget(self.spbx_638_exp)
        self.layout_638.addWidget(QLabel("ms"))
        self.layout_638.addWidget(self.chx_638_state)

        self.sldr_705_power = self.create_slider(
            value=channel_powers[4], connect_to_fn=self.update_705_spbx
        )
        self.spbx_705_power = self.create_dbspinbox(
            value=channel_powers[4],
            precision=2,
            connect_to_fn=[self.update_705_slider, self.update_705_state],
        )
        self.spbx_705_exp = self.create_dbspinbox(
            value=channel_exposures[4],
            precision=2,
            max=1000,
            connect_to_fn=self.update_705_state,
        )
        self.chx_705_state = QCheckBox()
        self.chx_705_state.setChecked(channel_states[4])
        self.chx_705_state.checkStateChanged.connect(self.update_705_state)

        self.layout_705 = QHBoxLayout()
        self.layout_705.addWidget(QLabel("730nm:"))
        self.layout_705.addWidget(self.sldr_705_power)
        self.layout_705.addWidget(self.spbx_705_power)
        self.layout_705.addWidget(QLabel("%"))
        self.layout_705.addWidget(self.spbx_705_exp)
        self.layout_705.addWidget(QLabel("ms"))
        self.layout_705.addWidget(self.chx_705_state)

        # --------------------------------------------------------------------#
        # Populate channels group
        # --------------------------------------------------------------------#

        self.layout_channels = QVBoxLayout()
        self.layout_channels.addLayout(self.layout_405)
        self.layout_channels.addLayout(self.layout_488)
        self.layout_channels.addLayout(self.layout_561)
        self.layout_channels.addLayout(self.layout_638)
        self.layout_channels.addLayout(self.layout_705)
        self.group_channels = QGroupBox("Channels")
        self.group_channels.setLayout(self.layout_channels)

        # --------------------------------------------------------------------#
        # Create acquisition position widgets
        # --------------------------------------------------------------------#

        self.spbx_mirror_image_range = self.create_dbspinbox(
            value=self.config["acq_config"]["DAQ"]["scan_range_um"],
            max=250,
            precision=2,
            interval=0.1,
            connect_to_fn=self.update_mirror_scan_range,
        )
        self.layout_mirror_image_range = QHBoxLayout()
        self.layout_mirror_image_range.addWidget(QLabel("Mirror scan range (\u00b5m):"))
        self.layout_mirror_image_range.addWidget(self.spbx_mirror_image_range)

        self.spbx_scan_step_size = self.create_dbspinbox(
            value=self.config["acq_config"]["DAQ"]["scan_axis_step_um"],
            min=0.05,
            max=2.0,
            interval=0.1,
            precision=2,
            connect_to_fn=self.update_config,
        )
        self.layout_scan_step_size = QHBoxLayout()
        self.layout_scan_step_size.addWidget(QLabel("Scan step size (\u00b5m):"))
        self.layout_scan_step_size.addWidget(self.spbx_scan_step_size)

        self.spbx_stage_image_range = self.create_dbspinbox(
            value=self.config["acq_config"]["stage_scan"]["max_stage_scan_range_um"],
            max=MAX_STAGE_RANGE,
            connect_to_fn=self.update_config,
        )
        self.layout_stage_image_range = QHBoxLayout()
        self.layout_stage_image_range.addWidget(QLabel("Stage scan range (\u00b5m):"))
        self.layout_stage_image_range.addWidget(self.spbx_stage_image_range)

        self.spbx_excess_start_frames = self.create_spinbox(
            value=self.config["acq_config"]["stage_scan"]["excess_start_frames"],
            min=0,
            max=1000,
            connect_to_fn=self.update_config,
        )
        self.spbx_excess_end_frames = self.create_spinbox(
            value=self.config["acq_config"]["stage_scan"]["excess_end_frames"],
            min=0,
            max=1000,
            connect_to_fn=self.update_config,
        )
        self.layout_stage_excess_frames = QHBoxLayout()
        self.layout_stage_excess_frames.addWidget(QLabel("Stage scan excess frame:"))
        self.layout_stage_excess_frames.addStretch()
        self.layout_stage_excess_frames.addWidget(QLabel("start:"))
        self.layout_stage_excess_frames.addWidget(self.spbx_excess_start_frames)
        self.layout_stage_excess_frames.addWidget(QLabel("end:"))
        self.layout_stage_excess_frames.addWidget(self.spbx_excess_end_frames)

        self.spbx_stage_slope_x = self.create_dbspinbox(
            value=self.config["acq_config"]["Positions"]["coverslip_slope_x"],
            min=-0.10,
            max=0.10,
            precision=4,
            interval=0.0001,
            connect_to_fn=self.update_config,
        )
        self.spbx_stage_slope_y = self.create_dbspinbox(
            value=self.config["acq_config"]["Positions"]["coverslip_slope_y"],
            min=-0.10,
            max=0.10,
            precision=4,
            interval=0.0001,
            connect_to_fn=self.update_config,
        )
        self.layout_stage_slope = QHBoxLayout()
        self.layout_stage_slope.addWidget(QLabel("Coverslip slope (rise/run):"))
        self.layout_stage_slope.addStretch()
        self.layout_stage_slope.addWidget(QLabel("x:"))
        self.layout_stage_slope.addWidget(self.spbx_stage_slope_x)
        self.layout_stage_slope.addWidget(QLabel("y:"))
        self.layout_stage_slope.addWidget(self.spbx_stage_slope_y)

        self.spbx_sample_depth_start = self.create_dbspinbox(
            value=self.config["acq_config"]["Positions"]["sample_depth_start_um"],
            min=-1000,
            max=1000,
            precision=2,
            interval=1.0,
            connect_to_fn=self.update_config,
        )
        self.spbx_sample_depth_end = self.create_dbspinbox(
            value=self.config["acq_config"]["Positions"]["sample_depth_end_um"],
            min=-1000,
            max=1000,
            precision=2,
            interval=1.0,
            connect_to_fn=self.update_config,
        )
        self.layout_sample_depth = QHBoxLayout()
        self.layout_sample_depth.addWidget(QLabel("Sample depth from coverslip (µm):"))
        self.layout_sample_depth.addStretch()
        self.layout_sample_depth.addWidget(QLabel("start:"))
        self.layout_sample_depth.addWidget(self.spbx_sample_depth_start)
        self.layout_sample_depth.addWidget(QLabel("end:"))
        self.layout_sample_depth.addWidget(self.spbx_sample_depth_end)

        self.spbx_z_axis_overlap = self.create_dbspinbox(
            value=100.0 * self.config["acq_config"]["Positions"]["z_axis_overlap"],
            min=0,
            max=95,
            precision=1,
            interval=1.0,
            connect_to_fn=self.update_config,
        )
        self.spbx_z_axis_overlap.setProperty("config_scale", 0.01)
        self.layout_z_axis_overlap = QHBoxLayout()
        self.layout_z_axis_overlap.addWidget(QLabel("Z slab overlap (%):"))
        self.layout_z_axis_overlap.addWidget(self.spbx_z_axis_overlap)

        self.spbx_proj_image_range = self.create_dbspinbox(
            value=self.config["acq_config"]["DAQ"]["scan_range_um"],
            max=250,
            connect_to_fn=self.update_projection_scan_range,
        )
        self.layout_proj_image_range = QHBoxLayout()
        self.layout_proj_image_range.addWidget(
            QLabel("Projection scan range (\u00b5m):")
        )
        self.layout_proj_image_range.addWidget(self.spbx_proj_image_range)

        # --------------------------------------------------------------------#
        # Populate scan settings group
        # --------------------------------------------------------------------#
        self.layout_scan_settings = QVBoxLayout()
        self.layout_scan_settings.addLayout(self.layout_scan_step_size)
        self.layout_scan_settings.addLayout(self.layout_mirror_image_range)
        self.layout_scan_settings.addLayout(self.layout_stage_image_range)
        self.layout_scan_settings.addLayout(self.layout_stage_excess_frames)
        self.layout_scan_settings.addLayout(self.layout_proj_image_range)
        self.layout_scan_settings.addLayout(self.layout_stage_slope)
        self.layout_scan_settings.addLayout(self.layout_sample_depth)
        self.layout_scan_settings.addLayout(self.layout_z_axis_overlap)
        self.group_scan_settings = QGroupBox("Scan Settings")
        self.group_scan_settings.setLayout(self.layout_scan_settings)

        # --------------------------------------------------------------------#
        # Create camera option entries
        # --------------------------------------------------------------------#

        self.spbx_roi_crop_x = self.create_dbspinbox(
            value=self.config["acq_config"]["camera_roi"]["crop_x"],
            max=2000,
            connect_to_fn=self.update_config,
        )
        self.spbx_roi_crop_y = self.create_dbspinbox(
            value=self.config["acq_config"]["camera_roi"]["crop_y"],
            max=2000,
            connect_to_fn=self.update_config,
        )
        self.spbx_roi_center_x = self.create_dbspinbox(
            value=self.config["acq_config"]["camera_roi"]["center_x"],
            max=2000,
            connect_to_fn=self.update_config,
        )
        self.spbx_roi_center_y = self.create_dbspinbox(
            value=self.config["acq_config"]["camera_roi"]["center_y"],
            max=2000,
            connect_to_fn=self.update_config,
        )

        self.layout_roi_x = QHBoxLayout()
        self.layout_roi_x.addWidget(QLabel("ROI center x:"))
        self.layout_roi_x.addWidget(self.spbx_roi_center_x)
        self.layout_roi_x.addStretch()
        self.layout_roi_x.addWidget(QLabel("ROI crop x:"))
        self.layout_roi_x.addWidget(self.spbx_roi_crop_x)
        self.layout_roi_y = QHBoxLayout()
        self.layout_roi_y.addWidget(QLabel("ROI center y:"))
        self.layout_roi_y.addWidget(self.spbx_roi_center_y)
        self.layout_roi_y.addStretch()
        self.layout_roi_y.addWidget(QLabel("ROI crop y:"))
        self.layout_roi_y.addWidget(self.spbx_roi_crop_y)
        self.layout_camera_roi = QVBoxLayout()
        self.layout_camera_roi.addLayout(self.layout_roi_x)
        self.layout_camera_roi.addLayout(self.layout_roi_y)
        self.group_camera_roi = QGroupBox("Camera ROI")
        self.group_camera_roi.setLayout(self.layout_camera_roi)

        # --------------------------------------------------------------------#
        # Update widgets dictionary with widgets
        # --------------------------------------------------------------------#

        self.widgets.update(
            {
                "DAQ": {
                    "laser_mode": self.cmbx_laser_mode,
                    "scan_range_um": self.spbx_mirror_image_range,
                    "scan_axis_step_um": self.spbx_scan_step_size,
                },
                "stage_scan": {
                    "max_stage_scan_range_um": self.spbx_stage_image_range,
                    "excess_start_frames": self.spbx_excess_start_frames,
                    "excess_end_frames": self.spbx_excess_end_frames,
                },
                "Positions": {
                    "coverslip_slope_x": self.spbx_stage_slope_x,
                    "coverslip_slope_y": self.spbx_stage_slope_y,
                    "sample_depth_start_um": self.spbx_sample_depth_start,
                    "sample_depth_end_um": self.spbx_sample_depth_end,
                    "z_axis_overlap": self.spbx_z_axis_overlap,
                },
                "camera_roi": {
                    "center_x": self.spbx_roi_center_x,
                    "center_y": self.spbx_roi_center_y,
                    "crop_x": self.spbx_roi_crop_x,
                    "crop_y": self.spbx_roi_crop_y,
                },
            }
        )

        # --------------------------------------------------------------------#
        # --------------------------------------------------------------------#
        # update main layout
        # --------------------------------------------------------------------#
        # --------------------------------------------------------------------#

        self.main_layout = QVBoxLayout()
        self.main_layout.addWidget(self.group_ao_main)
        self.main_layout.addWidget(self.group_opm_settings)
        self.main_layout.addWidget(self.group_scan_settings)
        self.main_layout.addWidget(self.group_channels)
        self.main_layout.addWidget(self.group_camera_roi)
        self.acquisition_buttons = QHBoxLayout()
        self.run_button = QPushButton("Run OPM Acquisition")
        self.run_button.clicked.connect(self.run_requested.emit)
        self.stop_button = QPushButton("STOP OPM Acquisition")
        self.stop_button.setEnabled(False)
        self.stop_button.setToolTip(
            "Safely stop at the next software-controlled OPM command."
        )
        self.stop_button.setStyleSheet(
            """
            QPushButton {
                background-color: #b71c1c;
                color: white;
                font-weight: bold;
                padding: 4px;
            }
            QPushButton:hover { background-color: #d32f2f; }
            QPushButton:disabled {
                background-color: #4b4b4b;
                color: #9e9e9e;
            }
            """
        )
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.acquisition_buttons.addWidget(self.run_button)
        self.acquisition_buttons.addWidget(self.stop_button)
        self.main_layout.addLayout(self.acquisition_buttons)
        self.setLayout(self.main_layout)
        self.layout()

    def set_acquisition_running(self, running: bool) -> None:
        """Lock acquisition settings and enable only the valid action.

        Parameters
        ----------
        running : bool
            Whether an OPM acquisition is active.
        """
        settings_enabled = not running
        for group in (
            self.group_ao_main,
            self.group_opm_settings,
            self.group_scan_settings,
            self.group_channels,
            self.group_camera_roi,
        ):
            group.setEnabled(settings_enabled)
        self.run_button.setEnabled(settings_enabled)
        self.stop_button.setEnabled(running)
        self.stop_button.setText("STOP OPM Acquisition")

    def set_acquisition_idle(self, *_args: object) -> None:
        """Reset acquisition buttons after an MDA sequence finishes."""
        self.set_acquisition_running(False)

    def set_stop_pending(self) -> None:
        """Show that STOP is waiting for a software-command boundary."""
        self.stop_button.setEnabled(False)
        self.stop_button.setText("STOP REQUESTED — waiting for safe point")

    def set_picard_shutter_open(self, is_open: bool) -> None:
        """Synchronize the Picard shutter button with the hardware state.

        Parameters
        ----------
        is_open : bool
            Whether the shutter is currently open.
        """
        with QSignalBlocker(self.picard_shutter_button):
            self.picard_shutter_button.setChecked(is_open)
        self._update_picard_shutter_button(is_open)

    def _update_picard_shutter_button(self, is_open: bool) -> None:
        """Update the Picard shutter button's state and action text.

        Parameters
        ----------
        is_open : bool
            Whether the shutter is currently open.
        """
        if is_open:
            self.picard_shutter_button.setText("OPEN — click to close")
            self.picard_shutter_button.setToolTip(
                "The Picard shutter is open. Click to close it."
            )
        else:
            self.picard_shutter_button.setText("CLOSED — click to open")
            self.picard_shutter_button.setToolTip(
                "The Picard shutter is closed. Click to open it."
            )

    # --------------------------------------------------------------------#
    # Methods to update sliders and spinboxes channel states
    # --------------------------------------------------------------------#
    def update_405_spbx(self) -> None:
        """Copy the 405 nm laser slider value to its spin box."""
        # Update the spinbox value when the slider value changes
        self.spbx_405_power.setValue(self.sldr_405_power.value())

    def update_405_slider(self) -> None:
        """Copy the 405 nm laser spin-box value to its slider."""
        self._sync_power_slider(self.spbx_405_power, self.sldr_405_power)

    def update_488_spbx(self) -> None:
        """Copy the 488 nm laser slider value to its spin box."""
        # Update the spinbox value when the slider value changes
        self.spbx_488_power.setValue(self.sldr_488_power.value())

    def update_488_slider(self) -> None:
        """Copy the 488 nm laser spin-box value to its slider."""
        self._sync_power_slider(self.spbx_488_power, self.sldr_488_power)

    def update_561_spbx(self) -> None:
        """Copy the 561 nm laser slider value to its spin box."""
        # Update the spinbox value when the slider value changes
        self.spbx_561_power.setValue(self.sldr_561_power.value())

    def update_561_slider(self) -> None:
        """Copy the 561 nm laser spin-box value to its slider."""
        self._sync_power_slider(self.spbx_561_power, self.sldr_561_power)

    def update_638_spbx(self) -> None:
        """Copy the 638 nm laser slider value to its spin box."""
        # Update the spinbox value when the slider value changes
        self.spbx_638_power.setValue(self.sldr_638_power.value())

    def update_638_slider(self) -> None:
        """Copy the 638 nm laser spin-box value to its slider."""
        self._sync_power_slider(self.spbx_638_power, self.sldr_638_power)

    def update_705_spbx(self) -> None:
        """Copy the 705 nm laser slider value to its spin box."""
        # Update the spinbox value when the slider value changes
        self.spbx_705_power.setValue(self.sldr_705_power.value())

    def update_705_slider(self) -> None:
        """Copy the 705 nm laser spin-box value to its slider."""
        self._sync_power_slider(self.spbx_705_power, self.sldr_705_power)

    @staticmethod
    def _sync_power_slider(spinbox: QDoubleSpinBox, slider: QSlider) -> None:
        """Move an integer slider without rounding the stored laser power."""
        blocker = QSignalBlocker(slider)
        slider.setValue(round(spinbox.value()))
        del blocker

    def update_mirror_scan_range(self, *_: object) -> None:
        """Copy the mirror range into projection settings and save changes."""
        blocker = QSignalBlocker(self.spbx_proj_image_range)
        self.spbx_proj_image_range.setValue(self.spbx_mirror_image_range.value())
        del blocker
        self.update_config()

    def update_projection_scan_range(self, *_: object) -> None:
        """Copy the projection range into mirror settings and save changes."""
        blocker = QSignalBlocker(self.spbx_mirror_image_range)
        self.spbx_mirror_image_range.setValue(self.spbx_proj_image_range.value())
        del blocker
        self.update_config()

    # --------------------------------------------------------------------#
    # Methods to update acquisition channel states
    # --------------------------------------------------------------------#

    def update_405_state(self) -> None:
        """Store the current 405 nm channel controls."""
        self._update_channel_state(
            0,
            self.chx_405_state,
            self.spbx_405_power,
            self.spbx_405_exp,
        )

    def update_488_state(self) -> None:
        """Store the current 488 nm channel controls."""
        self._update_channel_state(
            1,
            self.chx_488_state,
            self.spbx_488_power,
            self.spbx_488_exp,
        )

    def update_561_state(self) -> None:
        """Store the current 561 nm channel controls."""
        self._update_channel_state(
            2,
            self.chx_561_state,
            self.spbx_561_power,
            self.spbx_561_exp,
        )

    def update_638_state(self) -> None:
        """Store the current 638 nm channel controls."""
        self._update_channel_state(
            3,
            self.chx_638_state,
            self.spbx_638_power,
            self.spbx_638_exp,
        )

    def update_705_state(self) -> None:
        """Store the current 705 nm channel controls."""
        self._update_channel_state(
            4,
            self.chx_705_state,
            self.spbx_705_power,
            self.spbx_705_exp,
        )

    def _update_channel_state(
        self,
        channel_index: int,
        state_widget: QCheckBox,
        power_widget: QDoubleSpinBox,
        exposure_widget: QDoubleSpinBox,
    ) -> None:
        """Store one channel's enabled state, power, and exposure.

        Parameters
        ----------
        channel_index : int
            Channel index in the configuration arrays.
        state_widget : QCheckBox
            Widget containing the enabled state.
        power_widget : QDoubleSpinBox
            Widget containing the laser power.
        exposure_widget : QDoubleSpinBox
            Widget containing the camera exposure.
        """
        checked = state_widget.isChecked()
        power = power_widget.value()
        exposure_ms = exposure_widget.value()
        self.config["acq_config"]["DAQ"]["channel_states"][channel_index] = checked
        self.config["acq_config"]["DAQ"]["channel_powers"][channel_index] = power
        self.config["acq_config"]["DAQ"]["channel_exposures_ms"][channel_index] = (
            exposure_ms
        )

        self.update_config()

    # --------------------------------------------------------------------#
    # Methods to update configuration file and emit a signal when settings are updated.
    # --------------------------------------------------------------------#

    def update_config(self, *_: object) -> None:
        """Update the in-memory and on-disk configuration.

        Parameters
        ----------
        *_ : object
            Ignored Qt signal arguments.
        """
        config = self.config

        for key_id in self.widgets.keys():
            for key in self.widgets[key_id]:
                widget = self.widgets[key_id][key]

                if isinstance(widget, QSpinBox):
                    scale = widget.property("config_scale")
                    config["acq_config"][key_id][key] = (
                        widget.value()
                        if scale is None
                        else widget.value() * float(scale)
                    )
                elif isinstance(widget, QDoubleSpinBox):
                    scale = widget.property("config_scale") or 1.0
                    config["acq_config"][key_id][key] = widget.value() * scale
                elif isinstance(widget, QComboBox):
                    config["acq_config"][key_id][key] = widget.currentText()

        config["acq_config"]["opm_mode"] = self.cmbx_opm_mode.currentText()
        config["acq_config"]["o2o3_mode"] = self.cmbx_o2o3_mode.currentText()
        config["acq_config"]["fluidics"] = self.cmbx_fluidics_mode.currentText()
        config["acq_config"]["AO"]["daq_mode"] = self.cmbx_ao_daq_mode.currentText()
        self.spbx_alignment_refocus.setEnabled(
            self.cmbx_ao_mode.currentText() == "optimize now"
            and self.cmbx_ao_daq_mode.currentText() == "2d"
            and self.cmbx_ao_metric.currentText() != O3_STACK_METRIC
        )
        config["acq_config"]["AO"]["metric"] = self.cmbx_ao_metric.currentText()
        using_o3_stack = self.cmbx_ao_metric.currentText() == O3_STACK_METRIC
        for control in (
            self.cmbx_ao_daq_mode,
            self.cmbx_ao_active_channel,
            self.spbx_active_channel_power,
            self.spbx_ao_mirror_range,
            self.cmbx_ao_camera_mode,
            self.spbx_readout_time,
        ):
            control.setEnabled(not using_o3_stack)
        # config['acq_config']['AO']['mode_accept'] = self.cmbx_ao_accept.currentText()

        if self.cmbx_laser_blanking.currentText() == "on":
            laser_blanking = True
        else:
            laser_blanking = False

        if self.cmbx_fluidics_mode.currentText() != "none":
            laser_blanking = True

        config["acq_config"]["DAQ"]["laser_blanking"] = laser_blanking
        if "DAQ" in self.widgets:
            simultaneous = is_simultaneous(self.cmbx_laser_mode.currentText())
            channel_boxes = [
                self.chx_405_state,
                self.chx_488_state,
                self.chx_561_state,
                self.chx_638_state,
                self.chx_705_state,
            ]
            pair = (
                simultaneous_channel_indices(
                    config["OPM"]["channel_ids"], self.cmbx_laser_mode.currentText()
                )
                if simultaneous
                else ()
            )
            for index, checkbox in enumerate(channel_boxes):
                checkbox.setEnabled(not simultaneous)
                if simultaneous:
                    with QSignalBlocker(checkbox):
                        checkbox.setChecked(index in pair)
                    config["acq_config"]["DAQ"]["channel_states"][index] = index in pair

        ao_config = config["acq_config"]["AO"]
        ao_config.update(correction_settings(ao_config))
        self.config = config

        if self._write_config():
            self.settings_changed.emit(self.value())

    def acquisition_snapshot(self) -> dict:
        """Commit pending numeric edits before constructing acquisition events.

        Returns
        -------
        dict
            Current configuration after pending numeric edits have been committed.
        """
        for widget in self.findChildren(QDoubleSpinBox) + self.findChildren(QSpinBox):
            widget.interpretText()
        self.update_config()
        return self.value()

    def value(self) -> dict:
        """Return an isolated snapshot of the current GUI configuration.

        Returns
        -------
        dict
            Deep copy safe for use by an acquisition already in progress.
        """
        return deepcopy(self.config)

    def _write_config(self) -> bool:
        """Persist current settings to the widget's configuration file.

        Returns
        -------
        bool
            Whether the complete configuration was written successfully.
        """
        try:
            self.config_path.write_text(
                json.dumps(self.config, indent=4),
                encoding="utf-8",
            )
        except OSError as exc:
            print(
                "------- OPMSettings WARNING -------",
                f"Could not write config file: {self.config_path}",
                f"{type(exc).__name__}: {exc}",
                sep="\n",
            )
            return False
        return True
