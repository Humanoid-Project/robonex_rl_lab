import pytest

import bench
import mujoco_to_real
import real_to_mujoco
from blocked_model import block_model


AUX_IDS = list(range(16, 28))


def test_real_to_mujoco_may_read_and_stop_the_rs10p_motors():
    _, problems = real_to_mujoco.validate_args(type("A", (), {"motor_ids": [1, 17, 22]})())
    assert not problems


@pytest.mark.parametrize("consent", [False, True])
def test_mujoco_to_real_refuses_a_blocked_motor_before_can(consent, tmp_path, monkeypatch, capsys):
    block_model(monkeypatch)
    args = mujoco_to_real.parse_args(["--motor-id", "1", "17"] + (["--allow-placeholder-limits"] if consent else []))
    monkeypatch.setattr(mujoco_to_real, "parse_args", lambda argv=None: args)

    def never(*_a, **_k):
        raise AssertionError("CAN must not be touched")

    monkeypatch.setattr(mujoco_to_real, "check_foreign_traffic", never)
    monkeypatch.setattr(mujoco_to_real, "open_checked", never)
    monkeypatch.setattr(mujoco_to_real, "LocalViewer", never)
    assert mujoco_to_real.main([]) == 1
    assert "17 left shoulder roll (RS10P)" in capsys.readouterr().out


def test_mujoco_to_real_dry_run_names_the_block_and_the_missing_consent(tmp_path, monkeypatch, capsys):
    block_model(monkeypatch)
    assert mujoco_to_real.main(["--motor-id", "1", "16", "17", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "A real run would stop before enabling" in out
    assert "17 left shoulder roll (RS10P)" in out and "pass --allow-placeholder-limits" in out


def test_mujoco_to_real_dry_run_does_not_block_rs10p(tmp_path, monkeypatch, capsys):
    assert mujoco_to_real.main(["--motor-id", "1", "16", "17", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "blocked" not in out and "pass --allow-placeholder-limits" in out


def test_ver3_bench_dry_run_on_the_ver3_fixed_scene(tmp_path, monkeypatch, capsys):
    assert bench.resolve_variant()[0] == "ver3"
    assert set(bench.VARIANT_IDS["ver3"]) == set(range(1, 13)) | set(AUX_IDS)
    assert bench.resolve_motor_ids(["left_elbow", "right_wrist_roll"], "ver3") == [19, 25]
    assert mujoco_to_real.main(["--motor-id", "legs", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Robot       : ver3" in out and "Leg limits  : ver3 profile" in out
    assert "scene_full.xml" in out or "scene_fixed.xml" in out
    assert "Would enable ID 1–12" in out
