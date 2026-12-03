import can
import pytest

import robonex_can
from blocked_model import block_model
from robonex_sdk_py.robstride.protocol import COMM_ENABLE, COMM_PARAMETER_READ, COMM_STOP, parse_arbitration_id


def frames(bus):
    seen = []
    while True:
        message = bus.recv(timeout=0.05)
        if message is None:
            return seen
        comm, _, motor_id = parse_arbitration_id(message.arbitration_id)
        seen.append((comm, motor_id))


def test_no_motor_model_is_blocked():
    assert robonex_can.BLOCKED_MOTOR_MODELS == {} and robonex_can.BLOCKED_MOTOR_IDS == {}
    assert robonex_can.blocked_motor_problem(range(1, 28)) is None


@pytest.mark.parametrize("motor_id", [17, 22])
def test_a_blocked_model_gets_only_stop_and_read_frames(motor_id, monkeypatch):
    block_model(monkeypatch)
    sender = can.Bus(channel=f"rs10p_guard_{motor_id}", interface="virtual")
    listener = can.Bus(channel=f"rs10p_guard_{motor_id}", interface="virtual")
    try:
        motor = robonex_can.Motor(sender, motor_id, robonex_can.SPECS["rs10p"])
        for call in (motor.enable, motor.write_run_mode_operation, lambda: motor.control(0.0, 0.0, 10.0, 1.0),
                     lambda: motor.write_parameter_f32(0x7005, 1.0), lambda: motor.set_active_report(True)):
            with pytest.raises(robonex_can.MotorBlockedError, match="RS10P"):
                call()
        motor.stop()
        motor.read_parameter(0x7019, timeout=0.01)
        seen = frames(listener)
    finally:
        sender.shutdown()
        listener.shutdown()
    assert seen == [(COMM_STOP, motor_id), (COMM_PARAMETER_READ, motor_id)]


def test_other_motors_are_not_affected(monkeypatch):
    block_model(monkeypatch)
    sender = can.Bus(channel="rs10p_guard_other", interface="virtual")
    listener = can.Bus(channel="rs10p_guard_other", interface="virtual")
    try:
        robonex_can.Motor(sender, 1, robonex_can.SPECS["rs02"]).enable()
        seen = frames(listener)
    finally:
        sender.shutdown()
        listener.shutdown()
    assert seen == [(COMM_ENABLE, 1)]


@pytest.mark.parametrize("motor_id", [17, 22])
def test_rs10p_is_enabled_like_any_other_motor(motor_id):
    sender = can.Bus(channel=f"rs10p_enable_{motor_id}", interface="virtual")
    listener = can.Bus(channel=f"rs10p_enable_{motor_id}", interface="virtual")
    try:
        robonex_can.Motor(sender, motor_id, robonex_can.SPECS["rs10p"]).enable()
        seen = frames(listener)
    finally:
        sender.shutdown()
        listener.shutdown()
    assert seen == [(COMM_ENABLE, motor_id)]
