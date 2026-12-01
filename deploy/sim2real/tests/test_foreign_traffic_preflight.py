import functools
from pathlib import Path
from types import SimpleNamespace

import pytest

import bench
from robonex_can import motor_ids_by_name
from test_policy_to_real_timing import make_contract, modules

CONTRACT = make_contract()
LEG_IDS = [motor_ids_by_name("ver3")[name] for name in CONTRACT.joint_order]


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


def test_foreign_traffic_still_counters_pass(tmp_path):
    channels = list(bench.bus_plan(LEG_IDS))
    root = _fake_sysfs(tmp_path, channels)
    waits = []
    assert bench.check_foreign_traffic(LEG_IDS, "socketcan", sys_net=root, sleep=waits.append) == []
    assert waits == [0.5]


def test_foreign_traffic_moving_tx_is_refused_with_rates_and_hand_check(tmp_path):
    channels = list(bench.bus_plan(LEG_IDS))
    root = _fake_sysfs(tmp_path, channels)
    with pytest.raises(RuntimeError) as info:
        bench.check_foreign_traffic(LEG_IDS, "socketcan", sys_net=root,
                                    sleep=lambda s: _bump(root, channels[0], "tx_packets", 50))
    text = str(info.value)
    assert f"{channels[0]}: 100 tx/s, 0 rx/s" in text
    assert bench.FOREIGN_HAND_CHECK in text and "--allow-foreign-readers" in text
    assert all(f"{channel}:" not in text for channel in channels[1:])


def test_foreign_traffic_moving_rx_is_refused(tmp_path):
    channels = list(bench.bus_plan(LEG_IDS))
    root = _fake_sysfs(tmp_path, channels)
    with pytest.raises(RuntimeError) as info:
        bench.check_foreign_traffic(LEG_IDS, "socketcan", sys_net=root,
                                    sleep=lambda s: _bump(root, channels[-1], "rx_packets", 1))
    assert f"{channels[-1]}: 0 tx/s, 2 rx/s" in str(info.value)


def test_foreign_traffic_allowed_warns(tmp_path, capsys):
    channels = list(bench.bus_plan(LEG_IDS))
    root = _fake_sysfs(tmp_path, channels)
    lines = bench.check_foreign_traffic(LEG_IDS, "socketcan", allow=True, sys_net=root,
                                        sleep=lambda s: _bump(root, channels[0], "tx_packets", 5))
    assert len(lines) == 1
    out = capsys.readouterr().out
    assert out.startswith("Warning: CAN traffic before this program opened the bus")
    assert "Continuing because of --allow-foreign-readers" in out


def test_foreign_traffic_virtual_interface_is_skipped(tmp_path):
    waits = []
    assert bench.check_foreign_traffic(LEG_IDS, "virtual", sys_net=tmp_path / "none", sleep=waits.append) == []
    assert waits == []


def test_foreign_traffic_missing_interface_is_left_to_the_open(tmp_path):
    waits = []
    assert bench.check_foreign_traffic(LEG_IDS, "socketcan", sys_net=tmp_path, sleep=waits.append) == []
    assert waits == []


def test_foreign_traffic_unreadable_counters_refuse(tmp_path):
    channels = list(bench.bus_plan(LEG_IDS))
    root = _fake_sysfs(tmp_path, channels)
    (root / channels[0] / "statistics" / "tx_packets").write_text("garbage\n")
    with pytest.raises(RuntimeError) as info:
        bench.check_foreign_traffic(LEG_IDS, "socketcan", sys_net=root, sleep=lambda s: None)
    assert f"{channels[0]}: cannot read tx/rx packet counters" in str(info.value)


class Opened(Exception):
    pass


def run_deploy_to_open(module, monkeypatch, root, sleep, allow=False):
    opened = []

    def open_hardware(ids, interface, host_id):
        opened.append(list(ids))
        raise Opened()

    import robonex_can

    monkeypatch.setattr(robonex_can, "BLOCKED_MOTOR_IDS", {})
    monkeypatch.setattr(module, "verify_common_source", lambda contract: None)
    monkeypatch.setattr(module, "check_foreign_traffic",
                        functools.partial(bench.check_foreign_traffic, sys_net=root, sleep=sleep))
    monkeypatch.setattr(module, "open_hardware", open_hardware)
    monkeypatch.setattr(module, "brake_and_stop", lambda *args, **kwargs: {})
    monkeypatch.setattr(module, "shutdown_report_lines", lambda report: [])
    monkeypatch.setattr(module.ImuSource, "stop", lambda self: None)
    args = SimpleNamespace(vx=0.0, vy=0.0, wz=0.0, keyboard=False, duration=1.0, telemetry=None,
                           allow_foreign_readers=allow, allow_placeholder_limits=True)
    try:
        monkeypatch.setattr(module, "HARDWARE_ROBOT_MODEL", make_contract().robot_model, raising=False)
        module.run_deploy(Path("policy.onnx"), make_contract(), args)
    except Opened:
        return opened, None
    except RuntimeError as error:
        return opened, error
    return opened, None


def test_deploy_refuses_foreign_traffic_before_any_bus_opens(modules, monkeypatch, tmp_path, capsys):
    _, new = modules
    channels = list(bench.bus_plan(LEG_IDS))
    root = _fake_sysfs(tmp_path, channels)
    opened, error = run_deploy_to_open(new, monkeypatch, root, lambda s: _bump(root, channels[0], "tx_packets", 20))
    assert opened == []
    assert error is not None and "CAN traffic before this program opened the bus" in str(error)
    assert "CAN buses closed. No motor control command was sent." in capsys.readouterr().out


def test_deploy_still_counters_open_the_bus(modules, monkeypatch, tmp_path, capsys):
    _, new = modules
    root = _fake_sysfs(tmp_path, list(bench.bus_plan(LEG_IDS)))
    opened, error = run_deploy_to_open(new, monkeypatch, root, lambda s: None)
    assert error is None and opened and sorted(opened[0]) == sorted(LEG_IDS + list(range(16, 28)))


def test_deploy_allow_foreign_readers_warns_and_opens(modules, monkeypatch, tmp_path, capsys):
    _, new = modules
    channels = list(bench.bus_plan(LEG_IDS))
    root = _fake_sysfs(tmp_path, channels)
    opened, error = run_deploy_to_open(new, monkeypatch, root, lambda s: _bump(root, channels[0], "rx_packets", 7),
                                       allow=True)
    assert error is None and opened
    assert "Continuing because of --allow-foreign-readers" in capsys.readouterr().out


def test_deploy_allow_foreign_readers_flag(modules, tmp_path):
    _, new = modules
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"")
    assert new.parse_args(["--policy", str(policy)]).allow_foreign_readers is False
    assert new.parse_args(["--policy", str(policy), "--allow-foreign-readers"]).allow_foreign_readers is True
