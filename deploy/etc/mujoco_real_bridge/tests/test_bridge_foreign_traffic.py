import functools

import pytest

import bench
import mujoco_to_real


class _NoViewer:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass

    def stop(self):
        pass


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


def test_mujoco_to_real_refuses_foreign_traffic_before_opening(tmp_path, monkeypatch, capsys):
    args = mujoco_to_real.parse_args([])
    assert args.allow_foreign_readers is False
    assert mujoco_to_real.parse_args(["--allow-foreign-readers"]).allow_foreign_readers is True
    channels = list(bench.bus_plan(args.motor_ids))
    root = _fake_sysfs(tmp_path / "net", channels)
    monkeypatch.setattr(mujoco_to_real, "parse_args", lambda argv=None: args)
    monkeypatch.setattr(mujoco_to_real, "check_foreign_traffic", functools.partial(
        bench.check_foreign_traffic, sys_net=root, sleep=lambda s: _bump(root, channels[0], "tx_packets", 3)))
    monkeypatch.setattr(mujoco_to_real, "open_checked", lambda *a, **k: pytest.fail("a bus was opened"))
    monkeypatch.setattr(mujoco_to_real, "LocalViewer", _NoViewer)
    assert mujoco_to_real.main([]) == 1
    out = capsys.readouterr().out
    assert "CAN traffic before this program opened the bus" in out and f"{channels[0]}: 6 tx/s" in out
