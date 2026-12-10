"""Iterative experiment controls alongside the upstream MDA planning tabs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pymmcore_gui._qt.QtCore import Signal
from pymmcore_gui._qt.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qtpy.QtCore import Slot

from opm_v2.engine.opm_custom_events import ACTION_FLUIDICS
from opm_v2.handlers.iterative_data_handler import ITERATIVE_METADATA_KEY
from opm_v2.hardware.fluidics import fluidics_settings
from opm_v2.utils.fluidics_program import first_image_index, load_fluidics_program

if TYPE_CHECKING:
    from useq import MDAEvent

    from opm_v2.utils.fluidics_program import FluidicsStep


class IterativeExperimentsWidget(QWidget):
    """Load a CSV, label the sample, and resume after imaging setup."""

    label_requested = Signal()
    run_requested = Signal()
    stop_requested = Signal()

    def __init__(self, config: dict, parent: QWidget | None = None) -> None:
        """Create controls without connecting to the pump or valve transport."""
        super().__init__(parent)
        self.program: tuple[FluidicsStep, ...] = ()
        self.cursor = 0
        self._busy = False
        self._interrupted = False
        self._settings = fluidics_settings(config)
        self.load_button = QPushButton("Load fluidics CSV…")
        self.load_button.clicked.connect(self._choose_program)
        self.path_label = QLabel("No program loaded")
        self.path_label.setWordWrap(True)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Round", "Source", "Time (min)", "Pressure (mbar)"]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.simulate_valves = QCheckBox("Simulate Hamilton MVP valves (two units)")
        self.simulate_valves.setChecked(self._settings["simulate_valves"])
        self.simulate_pump = QCheckBox("Simulate pump")
        self.simulate_pump.setChecked(self._settings["simulate_pump"])
        self.valve_port = QLineEdit(self._settings["valve_com_port"])
        self.valve_port.setPlaceholderText("Required when using real valves")
        self.pump_device = QLineEdit(self._settings["pump_device"])
        self.pressure_property = QLineEdit(self._settings["pressure_property"])
        self.hardware_form = QFormLayout()
        self.hardware_form.addRow("Micro-Manager pump", self.pump_device)
        self.hardware_form.addRow("Pressure property", self.pressure_property)
        self.hardware_form.addRow("MVP serial port", self.valve_port)
        self.hardware_form.addRow(self.simulate_valves)
        self.hardware_form.addRow(self.simulate_pump)
        self.label_button = QPushButton("Run first fluidics round")
        self.label_button.clicked.connect(self.label_requested.emit)
        self.run_button = QPushButton("Run iterative experiment")
        self.run_button.clicked.connect(self.run_requested.emit)
        self.stop_button = QPushButton("STOP")
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.reset_button = QPushButton("Reset program")
        self.reset_button.setToolTip(
            "Restart from row 1, including the initial labeling steps."
        )
        self.reset_button.clicked.connect(self.reset_program)
        self.status_label = QLabel(
            "Load a program. SETUP stops for ROI and AO configuration."
        )
        self.status_label.setWordWrap(True)
        instructions = QLabel(
            "CSV: round,source,time,pump. Time is minutes; pump is mbar. "
            "Sources: B01-B15, PAUSE, SETUP, IMAGE (or RUN).\n"
            "Label first, configure imaging in the standard MDA / OPM controls, "
            "then Continue. Each IMAGE repeats that imaging plan."
        )
        instructions.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(instructions)
        layout.addWidget(self.load_button)
        layout.addWidget(self.path_label)
        layout.addWidget(self.table)
        layout.addLayout(self.hardware_form)
        buttons = QHBoxLayout()
        for button in (
            self.label_button,
            self.run_button,
            self.stop_button,
            self.reset_button,
        ):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        layout.addWidget(self.status_label)
        self.set_busy(False)

    def _choose_program(self) -> None:
        """Open and validate a program immediately when the user selects it."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Load fluidics program", "", "Fluidics (*.csv *.tsv);;All files (*)"
        )
        if path:
            try:
                self.load_program(Path(path))
            except (ValueError, OSError) as exc:
                self.status_label.setText(f"Cannot load program: {exc}")

    def load_program(self, path: Path) -> None:
        """Load an immutable program snapshot; a failed load preserves the prior one."""
        if self._busy:
            raise RuntimeError("Cannot replace a program while MDA is running")
        program = load_fluidics_program(path)
        self.program = program
        self.path_label.setText(str(path))
        self.table.setRowCount(len(program))
        for row_index, step in enumerate(program):
            for column, value in enumerate(
                (step.round, step.source, step.time, step.pump)
            ):
                self.table.setItem(row_index, column, QTableWidgetItem(str(value)))
        self.reset_program()

    def hardware_snapshot(self) -> dict:
        """Return the session's independently selected pump and valve settings."""
        return {
            **self._settings,
            "pump_device": self.pump_device.text().strip(),
            "pressure_property": self.pressure_property.text().strip(),
            "valve_com_port": self.valve_port.text().strip(),
            "simulate_valves": self.simulate_valves.isChecked(),
            "simulate_pump": self.simulate_pump.isChecked(),
        }

    @Slot(object)
    def on_event_started(self, event: MDAEvent) -> None:
        """Display native MDA progress on the GUI thread."""
        context = event.metadata.get(ITERATIVE_METADATA_KEY)
        if (
            not self._busy
            or context is None
            or getattr(event.action, "name", "") != ACTION_FLUIDICS
        ):
            return
        row_index = int(context["program_row"])
        self.table.selectRow(row_index)
        step = self.program[row_index]
        self.status_label.setText(
            f"Round {step.round}, row {row_index + 1}/{len(self.program)}: {step.source} "
            f"({step.time:g} min, {step.pump} mbar)."
        )

    def reset_program(self) -> None:
        """Explicitly restart the program after completion or interruption."""
        if self._busy:
            return
        self.cursor = 0
        self._interrupted = False
        self.status_label.setText(
            "Program ready. Run labeling before configuring ROIs if needed."
        )
        self.set_busy(False)

    def set_busy(self, busy: bool, *, own_run: bool = False) -> None:
        """Lock dispatch and hardware controls while any MDA owns the devices."""
        self._busy = busy
        ready = bool(self.program) and not busy and not self._interrupted
        self.load_button.setEnabled(not busy)
        self.reset_button.setEnabled(bool(self.program) and not busy)
        self.label_button.setEnabled(
            ready and self.cursor == 0 and first_image_index(self.program) > 0
        )
        self.run_button.setEnabled(ready and self.cursor < len(self.program))
        self.run_button.setText(
            "Continue iterative experiment"
            if self.cursor
            else "Run iterative experiment"
        )
        self.stop_button.setEnabled(busy and own_run)
        for widget in (
            self.simulate_valves,
            self.simulate_pump,
            self.valve_port,
            self.pump_device,
            self.pressure_property,
        ):
            widget.setEnabled(not busy)

    def finish_segment(self, end: int, reason: str) -> None:
        """Advance only after successful MDA completion; interruptions require reset."""
        if reason == "completed":
            self.cursor = end
            text = (
                "Setup checkpoint reached. Existing ROIs and imaging geometry are retained. "
                "Review imaging setup or adjust laser powers/exposure times, then Continue."
                if end < len(self.program)
                else "Iterative program completed. Pump pressure is zero."
            )
        else:
            self._interrupted = True
            text = (
                f"Experiment {reason}. Inspect the sample and hardware before resetting "
                "or loading a revised program; partial fluidics steps are not resumed."
            )
        self.status_label.setText(text)
        self.set_busy(False)
