import builtins
import importlib.util
import json
import math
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

DEPLOY = Path(__file__).resolve().parents[1]

import bench
import robonex_can
import safety
import mujoco_to_real
import real_to_mujoco
from robonex_sdk_py.robot.joints import MOTOR_LIMITS_BY_ID
from robonex_sdk_py.robstride.protocol import COMM_STOP, parse_arbitration_id

_spec = importlib.util.spec_from_file_location("joint_probe", DEPLOY / "scripts" / "sysid" / "joint_probe.py")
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


def test_bus_map_fixture():
    from robonex_sdk_py.robot.joints import MOTOR_BY_ID
    assert MOTOR_BY_ID[21].channel == "can0"
    assert MOTOR_BY_ID[26].channel == "can4"


@pytest.mark.parametrize("name", ["ver2", "ver2_edu", "edu", "ver2_pro"])
def test_bench_variant_refuses_ver2_names(name):
    with pytest.raises(ValueError, match="Ver.3 only"):
        bench.variant_name(name)
    with pytest.raises(ValueError, match="Ver.3 only"):
        safety.fixed_model_path(name)
    assert bench.variant_name("ver3") == "ver3"
    assert bench.resolve_variant()[0] == "ver3"
    assert bench.VARIANT_IDS == {"ver3": tuple(range(1, 13)) + tuple(range(16, 28))}


@pytest.mark.parametrize("module, argv", [
    (mujoco_to_real, ["--dry-run", "--robot", "ver2"]),
    (real_to_mujoco, ["--once", "--robot", "edu"]),
])
def test_bench_mains_have_no_robot_flag_any_more(module, argv, monkeypatch, capsys):
    monkeypatch.setattr(module, "open_hardware", _no_hardware)
    with pytest.raises(SystemExit) as info:
        module.main(argv)
    assert info.value.code == 2
    assert "unrecognized arguments: --robot" in capsys.readouterr().err


def test_joint_probe_has_no_robot_model_flag_any_more(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", _Tty())
    with pytest.raises(SystemExit) as info:
        joint_probe.parse_args(["--motor-id", "1", "--profile", "step", "--robot-model", "ver2",
                                "--output", str(tmp_path / "probe.csv")])
    assert info.value.code == 2
    assert "unrecognized arguments: --robot-model" in capsys.readouterr().err
    assert _probe_args(tmp_path, monkeypatch).robot_model == "ver3"


def test_a_leftover_identity_file_is_ignored(tmp_path, monkeypatch, capsys):
    identity = tmp_path / "robot_model"
    identity.write_text("ver2\n")
    monkeypatch.setenv("ROBONEX_ROBOT_MODEL_FILE", str(identity))
    assert not hasattr(bench, "attached_robot_model") and not hasattr(safety, "require_robot_model")
    assert mujoco_to_real.main(["--dry-run"]) in (0, None)
    out = capsys.readouterr().out
    assert "Robot       : ver3 (from robonex-sdk-python 3 (Ver.3 only))" in out
    assert "identity" not in out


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


def test_help_texts(capsys):
    for module in (mujoco_to_real, real_to_mujoco):
        with pytest.raises(SystemExit):
            module.parse_args(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "(head, arms)" not in out
    assert "without a MuJoCo actuator on ver3 is moved to zero and held there" in out
    assert "without a MuJoCo actuator on ver3 is read and printed only" in out
    assert "Sends only parameter reads (mechPos) and, except with --once, stop frames" in out


def test_placeholder_banner_wording(capsys):
    ids = [16, 17, 18, 19, 20]
    bench.print_banner("ver3", "test", ids, {mid: mid for mid in ids}, "model.xml", interface="virtual")
    out = capsys.readouterr().out
    placeholders = [mid for mid in ids if 16 <= mid <= 27]
    if placeholders:
        cad = [mid for mid in placeholders if mid in (17, 18, 19, 22, 23, 24, 27)]
        rest = [mid for mid in placeholders if mid not in cad]
        assert (f"PLACEHOLDER : limits of ID {bench.format_ids(placeholders)} are not measured "
                f"(CAD contact edges: {bench.format_ids(cad)}; placeholders: {bench.format_ids(rest)})") in out
    else:
        assert "PLACEHOLDER" not in out
    assert "unmeasured" not in out


def test_dry_run_legs_still_works(tmp_path, monkeypatch, capsys):
    assert mujoco_to_real.main(["--dry-run"]) in (0, None)
    out = capsys.readouterr().out
    assert "Would enable ID 1–12" in out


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
