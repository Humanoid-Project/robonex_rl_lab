import can
import pytest

import robonex_can
from robonex_sdk_py.robstride.protocol import COMM_ENABLE, COMM_PARAMETER_READ, COMM_STOP, parse_arbitration_id


def frames(bus):
    seen = []
    while True:
        message = bus.recv(timeout=0.05)
        if message is None:
            return seen
        comm, _, motor_id = parse_arbitration_id(message.arbitration_id)
        seen.append((comm, motor_id))


@pytest.mark.parametrize("motor_id", [17, 22])
def test_rs10p_gets_only_stop_and_read_frames(motor_id):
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


def test_other_motors_are_not_affected():
    sender = can.Bus(channel="rs10p_guard_other", interface="virtual")
    listener = can.Bus(channel="rs10p_guard_other", interface="virtual")
    try:
        robonex_can.Motor(sender, 1, robonex_can.SPECS["rs02"]).enable()
        seen = frames(listener)
    finally:
        sender.shutdown()
        listener.shutdown()
    assert seen == [(COMM_ENABLE, 1)]


def test_guard_follows_the_deploy_block_table(monkeypatch):
    monkeypatch.setattr(robonex_can, "BLOCKED_MOTOR_IDS", {})
    sender = can.Bus(channel="rs10p_guard_lifted", interface="virtual")
    try:
        robonex_can.Motor(sender, 17, robonex_can.SPECS["rs10p"]).enable()
    finally:
        sender.shutdown()
