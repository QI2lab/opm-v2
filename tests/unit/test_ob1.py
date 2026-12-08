"""Exercise Arduino handshake callbacks with Firmata pins mocked."""

import importlib

import pytest
from tests._hardware_mocks import FirmataBoard

from opm_v2.hardware.ElveFlow import OB1Controller


def test_physical_ob1_pin_handshake_and_cleanup(monkeypatch, capsys):
    module = importlib.import_module("opm_v2.hardware.ElveFlow")
    board = FirmataBoard()
    monkeypatch.setattr(module.pyfirmata2, "Arduino", lambda _: board)
    ticks = iter([0.0, 0.0, 0.25, 0.5])
    monkeypatch.setattr(module, "perf_counter", lambda: next(ticks))
    controller = OB1Controller(port="mock", simulate=False)
    controller.init_board()
    assert board.intervals_ms == [1000]
    assert board.pin_requests == ["d:7:o", "d:8:i"]
    assert board.input.callback == controller._input_callback
    assert board.input.reporting
    controller.trigger_OB1(0.5)
    assert board.output.writes == [False, True, False]
    assert controller.trigger_count == 1 and controller.last_pulse_duration == 0.5
    assert board.pending_ack and board.pulses == 1
    controller.wait_for_OB1()
    assert not controller._from_OB1_pin_high and not board.pending_ack
    controller._input_callback(1, verbose=True)
    controller._input_callback(0)
    assert not controller._from_OB1_pin_high
    assert "received trigger" in capsys.readouterr().out
    controller.set_polling_rate(25)
    assert board.intervals_ms == [1000, 25]
    controller.close_board()
    assert not board.output.writes[-1] and board.closed
    assert controller.board is None and controller.to_OB1_pin is None


def test_simulated_ob1_wait_requires_a_trigger():
    controller = OB1Controller(simulate=True)
    controller.init_board()
    with pytest.raises(RuntimeError, match="not been triggered"):
        controller.wait_for_OB1()
    controller.trigger_OB1()
    controller.wait_for_OB1()
    controller.set_polling_rate(10)
    controller.close_board()
    assert controller.polling_rate_ms == 10 and controller.board is None
