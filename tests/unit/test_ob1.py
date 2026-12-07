"""Exercise Arduino handshake callbacks with Firmata pins mocked."""

import importlib
from unittest.mock import MagicMock, call

import pytest

from opm_v2.hardware.ElveFlow import OB1Controller


def test_physical_ob1_pin_handshake_and_cleanup(monkeypatch, capsys):
    module = importlib.import_module("opm_v2.hardware.ElveFlow")
    board, output, input_pin = MagicMock(), MagicMock(), MagicMock()
    board.get_pin.side_effect = [output, input_pin]
    monkeypatch.setattr(module.pyfirmata2, "Arduino", lambda _: board)
    ticks = iter([0.0, 0.0, 0.25, 0.5])
    monkeypatch.setattr(module, "perf_counter", lambda: next(ticks))
    controller = OB1Controller(port="mock", simulate=False)
    controller.init_board()
    board.setSamplingInterval.assert_called_once_with(1000)
    assert board.get_pin.call_args_list == [call("d:7:o"), call("d:8:i")]
    input_pin.register_callback.assert_called_once_with(controller._input_callback)
    input_pin.enable_reporting.assert_called_once()
    controller.trigger_OB1(0.5)
    assert output.write.call_args_list == [call(False), call(True), call(False)]
    assert controller.trigger_count == 1 and controller.last_pulse_duration == 0.5
    board.iterate.side_effect = lambda: controller._input_callback(1, verbose=True)
    controller.wait_for_OB1()
    assert not controller._from_OB1_pin_high
    controller._input_callback(0)
    assert not controller._from_OB1_pin_high
    assert "received trigger" in capsys.readouterr().out
    controller.set_polling_rate(25)
    board.setSamplingInterval.assert_called_with(25)
    controller.close_board()
    output.write.assert_called_with(False)
    board.exit.assert_called_once()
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
