import struct
import threading

import can

import safety
from robonex_sdk_py.robstride.motor import Motor
from robonex_sdk_py.robstride.protocol import COMM_PARAMETER_READ, HOST_ID, MECHANICAL_POSITION_INDEX, build_arbitration_id, parse_arbitration_id


def _responder(bus, stop, status):
    while not stop.is_set():
        message = bus.recv(timeout=0.02)
        if message is None:
            continue
        comm, _, motor_id = parse_arbitration_id(message.arbitration_id)
        if comm != COMM_PARAMETER_READ:
            continue
        index = int.from_bytes(bytes(message.data[0:2]), "little")
        payload = bytearray(8)
        struct.pack_into("<H", payload, 0, index)
        struct.pack_into("<f", payload, 4, 0.0)
        reply = build_arbitration_id(COMM_PARAMETER_READ, (status << 8) | motor_id, HOST_ID)
        bus.send(can.Message(arbitration_id=reply, data=bytes(payload), is_extended_id=True))


def _inspect(status, channel):
    deploy_bus = can.Bus(channel=channel, interface="virtual")
    robot_bus = can.Bus(channel=channel, interface="virtual")
    stop = threading.Event()
    thread = threading.Thread(target=_responder, args=(robot_bus, stop, status), daemon=True)
    thread.start()
    try:
        motor = Motor(deploy_bus, 1, "rs03")
        raw = motor.read_parameter(MECHANICAL_POSITION_INDEX, timeout=0.3)
        measured, failures = safety.inspect_zero_positions({1: motor}, 0.1, {1: (-1.0, 1.0)})
    finally:
        stop.set()
        thread.join(timeout=1.0)
        deploy_bus.shutdown()
        robot_bus.shutdown()
    return raw, measured, failures


def test_fail_status_mechpos_reply_blocks_the_preflight_instead_of_reading_zero(capsys):
    raw, measured, failures = _inspect(1, "read_fail_status_virtual")
    assert raw is None
    assert measured[1] is None
    assert any("ID 1 gave no mechPos" in failure for failure in failures)
    assert "BLOCK" in capsys.readouterr().out


def test_ok_status_mechpos_reply_reads_zero_and_passes():
    raw, measured, failures = _inspect(0, "read_ok_status_virtual")
    assert raw == 0.0 and measured[1] == 0.0
    assert not failures
