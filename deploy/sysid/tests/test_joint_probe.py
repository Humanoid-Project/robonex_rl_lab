import builtins
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import can
import pytest

_MAP_DIR = Path(tempfile.mkdtemp(prefix="busmap_"))
(_MAP_DIR / "bus_map.json").write_text(json.dumps({"right_arm": "can0"}))
os.environ["ROBONEX_BUS_MAP"] = str(_MAP_DIR / "bus_map.json")

from robonex_sdk_py.robot.buses import bus_map as _bus_map

_bus_map.cache_clear()

import robonex_can
from robonex_sdk_py.robstride.protocol import COMM_STOP, parse_arbitration_id

DEPLOY = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location("joint_probe", DEPLOY / "sysid" / "joint_probe.py")
joint_probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(joint_probe)


class _Tty:
    def isatty(self):
        return True


def _probe_args(tmp_path, monkeypatch, motor_id=1):
    monkeypatch.setattr(sys, "stdin", _Tty())
    return joint_probe.parse_args([
        "--motor-id", str(motor_id), "--profile", "step",
        "--output", str(tmp_path / "probe.csv"),
    ])


def _no_hardware(*_args, **_kwargs):
    raise AssertionError("CAN must not be opened")


def test_joint_probe_has_no_robot_model_flag_any_more(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", _Tty())
    with pytest.raises(SystemExit) as info:
        joint_probe.parse_args(["--motor-id", "1", "--profile", "step", "--robot-model", "ver2",
                                "--output", str(tmp_path / "probe.csv")])
    assert info.value.code == 2
    assert "unrecognized arguments: --robot-model" in capsys.readouterr().err
    assert _probe_args(tmp_path, monkeypatch).robot_model == "ver3"


def test_joint_probe_ctrl_c_at_confirmation(tmp_path, monkeypatch, capsys):
    args = _probe_args(tmp_path, monkeypatch)
    monkeypatch.setattr(joint_probe, "open_hardware", _no_hardware)

    def interrupt(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", interrupt)
    assert joint_probe.run(args) == 1
    assert "Stop requested." in capsys.readouterr().out


def test_joint_probe_idle_stop_respects_variant(tmp_path, monkeypatch, capsys):
    args = _probe_args(tmp_path, monkeypatch, motor_id=1)
    monkeypatch.setattr(joint_probe, "DEFAULT_INTERFACE", "virtual")
    monkeypatch.setattr(builtins, "input", lambda *_: "")

    def stop_before_enable(*_args, **_kwargs):
        raise RuntimeError("test stop before enable")

    monkeypatch.setattr(joint_probe, "enable_with_runtime_feedback", stop_before_enable)
    listener = can.Bus(channel="can0", interface="virtual")
    try:
        assert joint_probe.run(args) == 1
        stopped = set()
        while True:
            message = listener.recv(timeout=0.05)
            if message is None:
                break
            comm, _, motor_id = parse_arbitration_id(message.arbitration_id)
            if comm == COMM_STOP:
                stopped.add(motor_id)
    finally:
        listener.shutdown()
    assert stopped - {1} == {2, 3, 4, 5, 6, 21, 22, 23, 24, 25}
    out = capsys.readouterr().out
    assert "Stop frame first to the other ver3 motors on can0: 2–6, 21–25" in out
    assert "Stopped: test stop before enable" in out


@pytest.mark.parametrize("motor_id", [16, 26, 27])
def test_joint_probe_refuses_an_aux_motor_without_placeholder_consent(motor_id, tmp_path, monkeypatch, capsys):
    args = _probe_args(tmp_path, monkeypatch, motor_id=motor_id)
    monkeypatch.setattr(joint_probe, "open_hardware", _no_hardware)
    monkeypatch.setattr(joint_probe, "check_foreign_traffic", _no_hardware)
    monkeypatch.setattr(builtins, "input", _no_hardware)
    assert joint_probe.run(args) == 1
    out = capsys.readouterr().out
    assert f"motor IDs {motor_id} have placeholder limits" in out and "--allow-placeholder-limits" in out


def test_joint_probe_aux_motor_with_consent_reaches_the_confirmation(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", _Tty())
    args = joint_probe.parse_args([
        "--motor-id", "27", "--profile", "step",
        "--output", str(tmp_path / "probe.csv"), "--allow-placeholder-limits",
    ])
    monkeypatch.setattr(joint_probe, "open_hardware", _no_hardware)

    def cancel(*_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", cancel)
    joint_probe.run(args)
    out = capsys.readouterr().out
    assert "Placeholder : motor IDs 27 move inside placeholder limits (--allow-placeholder-limits)" in out


def test_leg_probe_needs_no_placeholder_consent(tmp_path, monkeypatch, capsys):
    args = _probe_args(tmp_path, monkeypatch, motor_id=1)

    def cancel(*_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", cancel)
    monkeypatch.setattr(joint_probe, "open_hardware", _no_hardware)
    joint_probe.run(args)
    assert "placeholder" not in capsys.readouterr().out.lower()


@pytest.mark.parametrize("motor_id", [17, 22])
def test_joint_probe_refuses_a_blocked_rs10p_motor_even_with_consent(motor_id, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", _Tty())
    args = joint_probe.parse_args([
        "--motor-id", str(motor_id), "--profile", "step",
        "--output", str(tmp_path / "probe.csv"), "--allow-placeholder-limits",
    ])
    monkeypatch.setattr(joint_probe, "open_hardware", _no_hardware)
    monkeypatch.setattr(joint_probe, "check_foreign_traffic", _no_hardware)
    monkeypatch.setattr(builtins, "input", _no_hardware)
    assert joint_probe.run(args) == 1
    assert f"{motor_id} {robonex_can.BLOCKED_MOTOR_IDS[motor_id]}" in capsys.readouterr().out
