"""Manual valve and pump controls for the OPM dock."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Event
from typing import TYPE_CHECKING

from pymmcore_gui._qt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from opm_v2.hardware.elveflow_app import configured_elveflow
from opm_v2.hardware.fluidics import FluidicsController, fluidics_settings

if TYPE_CHECKING:
    from collections.abc import Callable
    from concurrent.futures import Future

    from opm_v2._app import OPMAppController


def _row(*widgets: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    for widget in widgets:
        row.addWidget(widget)
    return row


class FluidicsControllerWidget(QWidget):
    """Operate the MVPs and the app-owned pump without a CSV or MDA run."""

    def __init__(self, app: OPMAppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.app = app
        settings = fluidics_settings(app.config)
        pump = configured_elveflow(app.config)
        self.cancel = Event()
        self.control = FluidicsController(
            app.mmc, settings, stop_requested=self.cancel.is_set
        )
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fluidics")
        self._pending: Future[str | None] | None = None
        self._manual_flow = False

        layout = QVBoxLayout(self)
        self.valves = QGroupBox("Hamilton MVP")
        form = QFormLayout(self.valves)
        self.port = QLineEdit(settings["valve_com_port"])
        self.port.setPlaceholderText("Serial port (e.g. COM8)")
        self.simulate = QCheckBox("Simulate valves")
        self.simulate.setChecked(settings["simulate_valves"])
        self.simulate.setEnabled(not app.simulate_hardware)
        self.simulate.toggled.connect(self.port.setDisabled)
        self.port.setDisabled(self.simulate.isChecked())
        form.addRow("Connection", _row(self.port, self.simulate))
        self.source = QComboBox()
        routes = settings["source_routes"]
        for name in sorted(
            routes, key=lambda key: key.startswith("B") and key[1:].isdigit()
        ):
            ports = "   ·   ".join(
                f"V{i} → {p + 1}" for i, p in enumerate(routes[name], 1)
            )
            self.source.addItem(f"{name}    {ports}", name)
        self.move_button = QPushButton("Move valves")
        self.move_button.clicked.connect(self._move)
        form.addRow("Source", _row(self.source, self.move_button))
        self.position = QLabel("No source selected")
        form.addRow("Last move", self.position)
        layout.addWidget(self.valves)

        group = QGroupBox("Elveflow")
        form = QFormLayout(group)
        self.connection = QLabel()
        self.connection.setWordWrap(True)
        self.connect_button = QPushButton("Connect pump")
        self.connect_button.clicked.connect(
            lambda: self._submit(
                "Connecting pump…", partial(app.initialize_fluidics, manual=True)
            )
        )
        form.addRow(_row(self.connection, self.connect_button))
        self.measured = QLabel()
        self.measured.setStyleSheet("font-size: 15pt; font-weight: bold;")
        form.addRow("Measured flow", self.measured)
        self.gain_p = QDoubleSpinBox()
        self.gain_i = QDoubleSpinBox()
        for field, value in ((self.gain_p, pump.gain_p), (self.gain_i, pump.gain_i)):
            field.setDecimals(5)
            field.setRange(0, 1000)
            field.setSingleStep(0.001)
            field.setValue(value)
        self.apply_pi = QPushButton("Apply PI")
        self.apply_pi.clicked.connect(lambda: self._apply_pump())
        form.addRow(
            "P gain", _row(self.gain_p, QLabel("I gain"), self.gain_i, self.apply_pi)
        )
        self.target = QDoubleSpinBox()
        self.target.setRange(0, pump.flow_limit_ul_min)
        self.target.setSuffix(" µL/min")
        self.start = QPushButton("Start flow")
        self.start.clicked.connect(lambda: self._apply_pump(self.target.value()))
        self.stop = QPushButton("STOP flow")
        self.stop.setStyleSheet(
            "QPushButton:enabled {background: #b71c1c; color: white; font-weight: bold;}"
        )
        self.stop.clicked.connect(self.stop_flow)
        form.addRow("Target flow", _row(self.target, self.start, self.stop))
        layout.addWidget(group)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        layout.addStretch()
        self._backend = (
            "Simulator" if pump.backend == "Simulator" else f"SDK · {pump.port}"
        )
        self.refresh()

    def _submit(self, message: str, action: Callable[[], str | None]) -> None:
        self.message.setText(message)
        self._pending = self._worker.submit(action)
        self.refresh()

    def _move(self) -> None:
        settings = self.control.settings
        port, simulated = self.port.text().strip(), self.simulate.isChecked()
        if (port, simulated) != (
            settings["valve_com_port"],
            settings["simulate_valves"],
        ):
            self.release_valves()
            settings.update(valve_com_port=port, simulate_valves=simulated)
        self.position.setText("—")
        source, label = self.source.currentData(), self.source.currentText()
        valves_only = self.app.elveflow_device is None

        def move() -> str:
            self.control.select_source(source, valves_only=valves_only)
            return f"{label}  ({'simulated' if simulated else port})"

        self._submit("Moving valves…", move)

    def _apply_pump(self, target: float | None = None) -> None:
        pump = self.app.elveflow_device
        p, i = self.gain_p.value(), self.gain_i.value()
        if target is not None:
            self._manual_flow = True

        def apply() -> None:
            if pump.status_snapshot()["mode"] == "Off":
                self.control.set_pi(p, i)
            if target is not None and not self.cancel.is_set():
                self.control.set_flow(target)

        self._submit("Applying pump settings…", apply)

    def stop_flow(self) -> None:
        """Revoke a pending manual start, including during pump reconnection."""
        if not self._manual_flow or self.cancel.is_set():
            return
        self.cancel.set()
        self._submit("Stopping flow…", partial(self.control.set_flow, 0))

    def refresh(self) -> None:
        """Collect worker results and display the pump's cached sensor reading."""
        if self._pending is not None and self._pending.done():
            try:
                selection = self._pending.result()
                if selection:
                    self.position.setText(selection)
                self.message.clear()
            except Exception as error:
                self.message.setText(str(error))
            self._pending = None
            self.cancel.clear()
        pump = self.app.elveflow_device
        status = pump.status_snapshot() if pump is not None else {}
        state = status.get("connection_state", "Disconnected")
        ready = state == "Ready"
        off = status.get("output_state", "Off") == "Off"
        if off and state != "Recovering" and self._pending is None:
            self._manual_flow = False
        idle = self._pending is None and self.app._iterative_end is None
        detail = status.get("fault") or status.get("mode", "")
        if detail == "Flow":
            detail = f"Target {status['flow_target_ul_min']:g} µL/min"
        elif ready and off:
            detail = f"Stopped · P {pump.config.gain_p:g} · I {pump.config.gain_i:g}"
        if self.app._iterative_end is not None:
            detail = f"Iterative program · {detail}"
        self.connection.setText(
            " · ".join(filter(None, (self._backend, state, detail)))
        )
        self.measured.setText(
            f"{status['flow_ul_min']:.2f} µL/min" if ready else "— µL/min"
        )
        self.connect_button.setVisible(state == "Disconnected")
        self.connect_button.setEnabled(idle)
        self.valves.setEnabled(idle and off and (ready or pump is None))
        has_port = self.simulate.isChecked() or bool(self.port.text().strip())
        self.move_button.setEnabled(self.source.count() > 0 and has_port)
        for field in (self.gain_p, self.gain_i, self.apply_pi):
            field.setEnabled(idle and ready and off)
        self.target.setEnabled(idle and ready)
        self.start.setText("Start flow" if off else "Update flow")
        self.start.setEnabled(idle and ready and self.target.value() > 0)
        self.stop.setEnabled(self._manual_flow and not self.cancel.is_set())

    @property
    def busy(self) -> bool:
        """Return whether manual work must finish before an iterative run."""
        pump = self.app.elveflow_device
        return (
            self._manual_flow
            or self._pending is not None
            or (pump is not None and pump.status_snapshot()["output_state"] != "Off")
        )

    def release_valves(self) -> None:
        """Release the port before changing connections or starting a program."""
        self.control.release_valves()
        self.position.setText("No source selected")

    def shutdown(self) -> None:
        """Drain commands before the app stops and unloads its pump."""
        self.cancel.set()
        self._worker.shutdown(cancel_futures=True)
        self.control.release_valves()
