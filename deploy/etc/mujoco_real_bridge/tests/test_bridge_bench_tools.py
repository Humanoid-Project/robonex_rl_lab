import json
import os
import tempfile
from pathlib import Path

import pytest

_MAP_DIR = Path(tempfile.mkdtemp(prefix="busmap_"))
(_MAP_DIR / "bus_map.json").write_text(json.dumps({"right_arm": "can0"}))
os.environ["ROBONEX_BUS_MAP"] = str(_MAP_DIR / "bus_map.json")

from robonex_sdk_py.robot.buses import bus_map as _bus_map

_bus_map.cache_clear()

import bench
import mujoco_to_real
import real_to_mujoco
import safety


def _no_hardware(*_args, **_kwargs):
    raise AssertionError("CAN must not be opened")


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


def test_a_leftover_identity_file_is_ignored(tmp_path, monkeypatch, capsys):
    identity = tmp_path / "robot_model"
    identity.write_text("ver2\n")
    monkeypatch.setenv("ROBONEX_ROBOT_MODEL_FILE", str(identity))
    assert not hasattr(bench, "attached_robot_model") and not hasattr(safety, "require_robot_model")
    assert mujoco_to_real.main(["--dry-run"]) in (0, None)
    out = capsys.readouterr().out
    assert "Robot       : ver3 (from robonex-sdk-python 3 (Ver.3 only))" in out
    assert "identity" not in out


def test_help_texts(capsys):
    for module in (mujoco_to_real, real_to_mujoco):
        with pytest.raises(SystemExit):
            module.parse_args(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "(head, arms)" not in out
    assert "without a MuJoCo actuator on ver3 is moved to zero and held there" in out
    assert "without a MuJoCo actuator on ver3 is read and printed only" in out
    assert "Sends only parameter reads (mechPos) and, except with --once, stop frames" in out


def test_dry_run_legs_still_works(tmp_path, monkeypatch, capsys):
    assert mujoco_to_real.main(["--dry-run"]) in (0, None)
    out = capsys.readouterr().out
    assert "Would enable ID 1–12" in out
