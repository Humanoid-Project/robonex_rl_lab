import builtins
import functools
import importlib.util
import sys
from pathlib import Path

import pytest

import bench
from robonex_sdk_py.robot.joints import MOTOR_BY_ID

ROOT = Path(__file__).resolve().parents[2]


def _fake_sysfs(root, channels, counts=(100, 200)):
    for channel in channels:
        statistics = root / channel / "statistics"
        statistics.mkdir(parents=True)
        (statistics / "tx_packets").write_text(f"{counts[0]}\n")
        (statistics / "rx_packets").write_text(f"{counts[1]}\n")
    return root


def _bump(root, channel, name, by):
    path = root / channel / "statistics" / name
    path.write_text(f"{int(path.read_text()) + by}\n")


@pytest.fixture
def joint_probe():
    spec = importlib.util.spec_from_file_location("joint_probe_guards", ROOT / "sysid" / "joint_probe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Tty:
    def isatty(self):
        return True


def test_joint_probe_refuses_foreign_traffic_before_opening(joint_probe, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", _Tty())
    argv = ["--motor-id", "1", "--profile", "step", "--output", str(tmp_path / "p.csv")]
    assert joint_probe.parse_args(argv + ["--allow-foreign-readers"]).allow_foreign_readers is True
    args = joint_probe.parse_args(argv)
    assert args.allow_foreign_readers is False
    channel = MOTOR_BY_ID[1].channel
    root = _fake_sysfs(tmp_path / "net", [channel])
    monkeypatch.setattr(joint_probe, "check_foreign_traffic", functools.partial(
        bench.check_foreign_traffic, sys_net=root, sleep=lambda s: _bump(root, channel, "rx_packets", 4)))
    monkeypatch.setattr(joint_probe, "open_hardware", lambda *a, **k: pytest.fail("a bus was opened"))
    monkeypatch.setattr(builtins, "input", lambda *_: "")
    assert joint_probe.run(args) == 1
    out = capsys.readouterr().out
    assert "Stopped: CAN traffic before this program opened the bus" in out and f"{channel}: 0 tx/s, 8 rx/s" in out
