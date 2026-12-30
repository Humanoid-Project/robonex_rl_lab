import csv

import pytest

from test_arms_policy_deploy import ARM_IDS, NECK_IDS, arms_contract, arms_module
from test_policy_to_real_recording import run_full_deploy
from test_policy_to_real_timing import modules

DRIVEN = list(range(1, 13)) + ARM_IDS


def test_head_motor_ids_are_the_neck_motors(arms_module):
    assert list(arms_module.HEAD_MOTOR_IDS) == NECK_IDS


def test_no_head_leaves_the_neck_out_of_the_whole_run(arms_module, monkeypatch, tmp_path, capsys):
    run = run_full_deploy(arms_module, monkeypatch, tmp_path, contract=arms_contract(), no_head=True)
    out = capsys.readouterr().out
    assert run.error is None
    assert sorted(run.opened[0]) == DRIVEN
    assert {frame[0] for frame in run.control_log} == set(DRIVEN)
    for phase in ("preflight", "enable", "approach", "policy_loop"):
        assert set(run.limits[phase]) == set(DRIVEN)
    assert f"no head     : motors {NECK_IDS}" in out and "held        :" not in out
    assert all(run.motors[motor_id].stopped for motor_id in DRIVEN)
    with open(run.path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and not any(name.startswith("neck_") for name in rows[0])


def test_no_head_sends_the_same_frames_to_the_driven_motors(arms_module, monkeypatch, tmp_path):
    logs = []
    for no_head in (False, True):
        folder = tmp_path / str(no_head)
        folder.mkdir()
        run = run_full_deploy(arms_module, monkeypatch, folder, contract=arms_contract(), no_head=no_head)
        assert run.error is None
        logs.append([frame for frame in run.control_log if frame[0] in DRIVEN and frame[3] > 0.0])
    assert len(logs[0]) > 1000 and logs[0] == logs[1]


def test_no_head_option_defaults_off_and_is_refused_with_read(modules, tmp_path):
    _, module = modules
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"")
    assert module.parse_args(["--policy", str(policy)]).no_head is False
    assert module.parse_args(["--policy", str(policy), "--no-head"]).no_head is True
    with pytest.raises(SystemExit):
        module.parse_args(["--policy", str(policy), "--no-head", "--read"])
