"""Qt controls for OPM acquisition settings."""

from __future__ import annotations

import json
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING

from pymmcore_gui._qt.QtCore import QSignalBlocker, Qt, Signal
from pymmcore_gui._qt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from opm_v2.utils.ao_policy import SEQUENTIAL_CORRECTIONS
from opm_v2.utils.laser_modes import (
    INTERLEAVED,
    SIMULTANEOUS_PRESETS,
    is_simultaneous,
    simultaneous_channel_indices,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any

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
        connect_to_fn: Callable[..., Any] | None = None,
    ) -> QSpinBox:
        """Create an integer control with an optional change callback.

        Parameters
        ----------
        value : int
            Initial value.
        min, max : int
            Inclusive range.
        width : int
            Fixed width in pixels.
        connect_to_fn : callable or None
            Optional valueChanged callback.

        Returns
        -------
        QSpinBox
            Configured integer control.
        """
        spbx = QSpinBox()
        spbx.setRange(min, max)
        spbx.setValue(value)
        spbx.setFixedWidth(width)
        spbx.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if connect_to_fn:
            spbx.valueChanged.connect(connect_to_fn)

        return spbx

    def create_combobox(
        self,
        items: list,
        width: int = 80,
        current: str | None = None,
        connect_to_fn: Callable[..., Any] | None = None,
    ) -> QComboBox:
        """Create a selector with its saved value and change callback.

        Parameters
        ----------
        items : list[str]
            Available choices.
        width : int
            Fixed width in pixels.
        current : str or None
            Initially selected text, if specified.
        connect_to_fn : callable or None
            Optional currentIndexChanged callback.

        Returns
        -------
        QComboBox
            Configured selector.
        """
        cmbx = QComboBox()
        cmbx.addItems(items)
        if current is not None:
            cmbx.setCurrentText(current)
        cmbx.setFixedWidth(width)
        if connect_to_fn:
            cmbx.currentIndexChanged.connect(connect_to_fn)
        return cmbx

    def create_slider(
        self,
        value: float = 0,
        min: int = 0,
        max: int = 100,
        interval: int = 1,
        connect_to_fn: Callable[..., Any] | None = None,
    ) -> QSlider:
        """Create a horizontal slider, setting its range before its value.

        Parameters
        ----------
        value : float
            Initial value, truncated to an integer.
        min, max : int
            Inclusive range.
        interval : int
            Tick interval.
        connect_to_fn : callable or None
            Optional valueChanged callback.

        Returns
        -------
        QSlider
            Configured horizontal slider.
        """
        sldr = QSlider(Qt.Orientation.Horizontal)
        sldr.setRange(min, max)
        sldr.setValue(int(value))
        sldr.setTickInterval(interval)
        if connect_to_fn:
            sldr.valueChanged.connect(connect_to_fn)
        return sldr

    def create_dbspinbox(
        self,
        value: float = 0,
        min: float = 0,
        max: float = 100,
        precision: int = 0,
        interval: float = 1,
        width: int = 80,
        connect_to_fn: Callable[..., Any] | None = None,
    ) -> QDoubleSpinBox:
        """Create a decimal control with an optional change callback.

        Parameters
        ----------
        value : float
            Initial value.
        min, max : float
            Inclusive range.
        precision : int
            Number of decimal places.
        interval : float
            Single-step increment.
        width : int
            Fixed width in pixels.
        connect_to_fn : callable or None
            Optional valueChanged callback.

        Returns
        -------
        QDoubleSpinBox
            Configured decimal control.
        """
        dbspbx = QDoubleSpinBox()
        dbspbx.setRange(min, max)
        dbspbx.setDecimals(precision)
        dbspbx.setSingleStep(interval)
        dbspbx.setValue(value)
        dbspbx.setFixedWidth(width)
        dbspbx.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if connect_to_fn:
            dbspbx.valueChanged.connect(connect_to_fn)
        return dbspbx

    def _create_ao_settings(self) -> None:
        """Build AO correction, metric, and measurement controls."""
        self.cmbx_ao_active_channel = self.create_combobox(
            self.config["OPM"]["channel_ids"],
            current=self.config["acq_config"]["AO"]["active_channel_id"],
            connect_to_fn=self.update_config,
        )

        self.spbx_active_channel_power = self.create_dbspinbox(
            value=self.config["acq_config"]["AO"]["active_channel_power"],
            connect_to_fn=self.update_config,
        )

        self.spbx_ao_exposure = self.create_dbspinbox(
            value=self.config["acq_config"]["AO"]["exposure_ms"],
            min=2,
            max=1000,
            connect_to_fn=self.update_config,
        )

        self.spbx_ao_mirror_range = self.create_dbspinbox(
            value=int(self.config["acq_config"]["AO"]["image_mirror_range_um"]),
            min=5,
            max=250,
            connect_to_fn=self.update_config,
        )

        self.cmbx_ao_mode = self.create_combobox(
            items=self.config["OPM"]["ao_modes"],
            width=125,
            current=self.config["acq_config"]["AO"]["ao_mode"],
            connect_to_fn=self.update_config,
        )

        self.cmbx_ao_starting_correction = self.create_combobox(
            items=self.config["OPM"]["ao_mirror_states"],
            width=125,
            current=self.config["acq_config"]["AO"]["starting_correction"],
            connect_to_fn=self.update_config,
        )

        self.cmbx_ao_sequential_correction = self.create_combobox(
            items=SEQUENTIAL_CORRECTIONS,
            width=290,
            current=self.config["acq_config"]["AO"]["sequential_correction"],
            connect_to_fn=self.update_config,
        )
        self.cmbx_ao_starting_correction.setToolTip(
            "Changing this selection immediately applies the correction to the mirror. "
            "Also use it as the starting correction for acquisition AO."
        )
        self.cmbx_ao_sequential_correction.setToolTip(
            "Reuse the starting correction, chain completed AO results within this "
            "acquisition, or use the matching position from the preceding Z layer. "
            "Previous-Z history starts afresh at each timepoint."
        )

        self.cmbx_ao_metric = self.create_combobox(
            items=self.config["OPM"]["ao_metrics"],
            width=125,
            current=self.config["acq_config"]["AO"]["metric"],
            connect_to_fn=self.update_config,
        )

        self.cmbx_ao_accept = self.create_combobox(
            items=self.config["OPM"]["ao_comparison_mode"],
            width=125,
            current=self.config["acq_config"]["AO"]["metric_acceptance"],
            connect_to_fn=self.update_config,
        )

        self.cmbx_ao_modes = self.create_combobox(
            items=self.config["OPM"]["ao_modes_to_optimize"],
            width=125,
            current=self.config["acq_config"]["AO"]["modes_to_optimize"],
            connect_to_fn=self.update_config,
        )

        self.cmbx_ao_daq_mode = self.create_combobox(
            items=self.config["OPM"]["daq_modes"],
            width=125,
            current=self.config["acq_config"]["AO"]["daq_mode"],
            connect_to_fn=self.update_config,
        )

        self.spbx_num_iterations = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["num_iterations"],
            min=1,
            max=MAX_AO_ITERATIONS,
            connect_to_fn=self.update_config,
        )

        self.spbx_num_mode_samples = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["num_mode_samples"],
            min=3,
            max=10,
            connect_to_fn=self.update_config,
        )

        self.spbx_mode_delta = self.create_dbspinbox(
            value=self.config["acq_config"]["AO"]["mode_delta"],
            max=1.0,
            interval=0.01,
            precision=2,
            connect_to_fn=self.update_config,
        )

        self.spbx_mode_alpha = self.create_dbspinbox(
            value=self.config["acq_config"]["AO"]["mode_alpha"],
            max=1.0,
            precision=2,
            interval=0.1,
            connect_to_fn=self.update_config,
        )

        self.spbx_metric_precision = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["metric_precision"],
            max=10,
            connect_to_fn=self.update_config,
        )

        self.spbx_averaged_frames = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["num_averaged_frames"],
            min=1,
            max=100,
            connect_to_fn=self.update_config,
        )

        self.spbx_alignment_refocus = self.create_spinbox(
            value=self.config["acq_config"]["AO"]["alignment_refocus_every_n_modes"],
            min=0,
            max=1000,
            connect_to_fn=self.update_config,
        )
        self.spbx_alignment_refocus.setSpecialValueText("Off")
        self.spbx_alignment_refocus.setToolTip(
            "Initial alignment only: optimize now, 2D. "
            "Run O2-O3 autofocus after every N attempted modes, before the next mode. "
            "Uses current illumination and exposure; no shutter control."
        )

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

        self.cmbx_ao_camera_mode = self.create_combobox(
            ["on", "off"],
            current=self.config["acq_config"]["AO"]["lightsheet_mode"],
            connect_to_fn=self.update_config,
        )

        self.spbx_readout_time = self.create_dbspinbox(
            value=self.config["acq_config"]["AO"]["readout_ms"],
            min=MIN_READOUT_MS,
            max=MAX_READOUT_MS,
            precision=3,
            interval=1,
            connect_to_fn=self.update_config,
        )

        self.group_ao_main = QGroupBox("AO optimization settings")
        self.layout_ao_main = QFormLayout(self.group_ao_main)
        self.layout_ao_main.addRow(
            "Starting correction:", self.cmbx_ao_starting_correction
        )
        self.layout_ao_main.addRow(
            "Sequential correction:", self.cmbx_ao_sequential_correction
        )
        self.layout_ao_main.addRow("AO mode:", self.cmbx_ao_mode)
        self.layout_ao_main.addRow("Metric:", self.cmbx_ao_metric)
        self.layout_ao_main.addRow("AO Metric Accept:", self.cmbx_ao_accept)
        self.layout_ao_main.addRow("Modes to Opt.:", self.cmbx_ao_modes)
        self.layout_ao_main.addRow("DAQ mode:", self.cmbx_ao_daq_mode)
        self.layout_ao_main.addRow("Active Channel", self.cmbx_ao_active_channel)
        self.layout_ao_main.addRow("Laser power (%):", self.spbx_active_channel_power)
        self.layout_ao_main.addRow("Exposure (ms):", self.spbx_ao_exposure)
        self.layout_ao_main.addRow(
            "Projection/Image mirror range (µ):", self.spbx_ao_mirror_range
        )
        self.layout_ao_main.addRow("Number of iterations:", self.spbx_num_iterations)
        self.layout_ao_main.addRow("Number of Samples:", self.spbx_num_mode_samples)
        self.layout_ao_main.addRow("Initial mode delta:", self.spbx_mode_delta)
        self.layout_ao_main.addRow("Mode range alpha:", self.spbx_mode_alpha)
        self.layout_ao_main.addRow("Metric precision:", self.spbx_metric_precision)
        self.layout_ao_main.addRow("Averaged frames:", self.spbx_averaged_frames)
        self.layout_ao_main.addRow(
            "Alignment: refocus every N modes:", self.spbx_alignment_refocus
        )
        self.layout_ao_main.addRow(
            "AO grid scan axis positions:", self.spbx_num_scan_positions
        )
        self.layout_ao_main.addRow(
            "AO grid tile axis positions:", self.spbx_num_tile_positions
        )
        self.layout_ao_main.addRow("LS camera mode:", self.cmbx_ao_camera_mode)
        self.layout_ao_main.addRow(
            "LS camera readout time (ms):", self.spbx_readout_time
        )

        self.widgets.update(
            {
                "AO": {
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
                    "active_channel_id": self.cmbx_ao_active_channel,
                    "active_channel_power": self.spbx_active_channel_power,
                    "exposure_ms": self.spbx_ao_exposure,
                    "ao_mode": self.cmbx_ao_mode,
                    "daq_mode": self.cmbx_ao_daq_mode,
                    "metric_precision": self.spbx_metric_precision,
                    "starting_correction": self.cmbx_ao_starting_correction,
                    "sequential_correction": self.cmbx_ao_sequential_correction,
                    "lightsheet_mode": self.cmbx_ao_camera_mode,
                    "readout_ms": self.spbx_readout_time,
                    "num_averaged_frames": self.spbx_averaged_frames,
                    "alignment_refocus_every_n_modes": self.spbx_alignment_refocus,
                }
            }
        )

    def _create_mode_settings(self) -> None:
        """Build acquisition mode, autofocus, shutter, and fluidics controls."""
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
            current=self.config["acq_config"]["DAQ"]["laser_mode"],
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

        self.layout_opm_settings = QVBoxLayout()
        self.layout_opm_settings.addLayout(self.layout_opm_mode)
        self.layout_opm_settings.addLayout(self.layout_laser_mode)
        self.layout_opm_settings.addLayout(self.layout_o2o3_mode)
        self.layout_opm_settings.addLayout(self.layout_picard_shutter)
        self.layout_opm_settings.addLayout(self.layout_fluidics_mode)
        self.layout_opm_settings.addLayout(self.layout_laser_blanking)
        self.group_opm_settings = QGroupBox("OPM modes/settings")
        self.group_opm_settings.setLayout(self.layout_opm_settings)

    def _create_channel_settings(self) -> None:
        """Build each laser row with the shared control and persistence helpers."""
        daq = self.config["acq_config"]["DAQ"]
        self.layout_channels = QVBoxLayout()
        self._channel_checkboxes: list[QCheckBox] = []
        for index, (name, label) in enumerate(
            (
                ("405", "405nm"),
                ("488", "488nm"),
                ("561", "561nm"),
                ("638", "637nm"),
                ("705", "730nm"),
            )
        ):
            slider = self.create_slider(value=daq["channel_powers"][index])
            power = self.create_dbspinbox(
                value=daq["channel_powers"][index], precision=2
            )
            exposure = self.create_dbspinbox(
                value=daq["channel_exposures_ms"][index], precision=2, max=1000
            )
            state = QCheckBox()
            state.setChecked(daq["channel_states"][index])
            self._channel_checkboxes.append(state)
            slider.valueChanged.connect(power.setValue)
            power.valueChanged.connect(partial(self._sync_power_slider, power, slider))
            update = partial(self._update_channel_state, index, state, power, exposure)
            power.valueChanged.connect(update)
            exposure.valueChanged.connect(update)
            state.checkStateChanged.connect(update)

            row = QHBoxLayout()
            for widget in (
                QLabel(label + ":"),
                slider,
                power,
                QLabel("%"),
                exposure,
                QLabel("ms"),
                state,
            ):
                row.addWidget(widget)
            self.layout_channels.addLayout(row)
            # Keep the existing names used by the application and GUI tests.
            for attribute, widget in (
                (f"sldr_{name}_power", slider),
                (f"spbx_{name}_power", power),
                (f"spbx_{name}_exp", exposure),
                (f"chx_{name}_state", state),
                (f"layout_{name}", row),
            ):
                setattr(self, attribute, widget)
        self.group_channels = QGroupBox("Channels")
        self.group_channels.setLayout(self.layout_channels)

    def _create_scan_settings(self) -> None:
        """Build scan geometry and sample-depth controls."""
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

    def _create_camera_settings(self) -> None:
        """Build camera ROI controls."""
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

    def create_ui(self) -> None:
        """Assemble the settings groups and acquisition actions."""
        self._create_ao_settings()
        self._create_mode_settings()
        self._create_channel_settings()
        self._create_scan_settings()
        self._create_camera_settings()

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
        """Reset acquisition buttons after an MDA sequence finishes.

        Parameters
        ----------
        *_args : object
            Unused MDA signal arguments.
        """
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

    # Methods to update sliders and spinboxes channel states
    @staticmethod
    def _sync_power_slider(
        spinbox: QDoubleSpinBox, slider: QSlider, *_: object
    ) -> None:
        """Move an integer slider without rounding the stored laser power."""
        with QSignalBlocker(slider):
            slider.setValue(round(spinbox.value()))

    def update_mirror_scan_range(self, *_: object) -> None:
        """Copy the mirror range into projection settings and save changes.

        Parameters
        ----------
        *_ : object
            Unused Qt signal arguments.
        """
        with QSignalBlocker(self.spbx_proj_image_range):
            self.spbx_proj_image_range.setValue(self.spbx_mirror_image_range.value())
        self.update_config()

    def update_projection_scan_range(self, *_: object) -> None:
        """Copy the projection range into mirror settings and save changes.

        Parameters
        ----------
        *_ : object
            Unused Qt signal arguments.
        """
        with QSignalBlocker(self.spbx_mirror_image_range):
            self.spbx_mirror_image_range.setValue(self.spbx_proj_image_range.value())
        self.update_config()

    # Methods to update acquisition channel states

    def _update_channel_state(
        self,
        channel_index: int,
        state_widget: QCheckBox,
        power_widget: QDoubleSpinBox,
        exposure_widget: QDoubleSpinBox,
        *_: object,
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
        *_ : object
            Unused Qt signal arguments.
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

    # Methods to update configuration file and emit a signal when settings are updated.

    def update_config(self, *_: object) -> None:
        """Update the in-memory and on-disk configuration.

        Parameters
        ----------
        *_ : object
            Ignored Qt signal arguments.
        """
        config = self.config

        for section, controls in self.widgets.items():
            for key, widget in controls.items():
                if isinstance(widget, QComboBox):
                    value = widget.currentText()
                else:
                    value = widget.value()
                    scale = widget.property("config_scale")
                    if scale is not None:
                        value *= scale
                config["acq_config"][section][key] = value

        config["acq_config"]["opm_mode"] = self.cmbx_opm_mode.currentText()
        config["acq_config"]["o2o3_mode"] = self.cmbx_o2o3_mode.currentText()
        config["acq_config"]["fluidics"] = self.cmbx_fluidics_mode.currentText()
        self.spbx_alignment_refocus.setEnabled(
            self.cmbx_ao_mode.currentText() == "optimize now"
            and self.cmbx_ao_daq_mode.currentText() == "2d"
        )
        config["acq_config"]["DAQ"]["laser_blanking"] = (
            self.cmbx_laser_blanking.currentText() == "on"
            or self.cmbx_fluidics_mode.currentText() != "none"
        )
        laser_mode = self.cmbx_laser_mode.currentText()
        simultaneous = is_simultaneous(laser_mode)
        pair = (
            simultaneous_channel_indices(config["OPM"]["channel_ids"], laser_mode)
            if simultaneous
            else ()
        )
        for index, checkbox in enumerate(self._channel_checkboxes):
            checkbox.setEnabled(not simultaneous)
            if simultaneous:
                with QSignalBlocker(checkbox):
                    checkbox.setChecked(index in pair)
                config["acq_config"]["DAQ"]["channel_states"][index] = index in pair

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
