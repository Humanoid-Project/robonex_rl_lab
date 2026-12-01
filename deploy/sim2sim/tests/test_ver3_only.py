import importlib.util
import json
import sys
from pathlib import Path

import pytest

from test_policy_to_real_timing import make_contract

ROOT = Path(__file__).resolve().parents[2]


def test_isaac2mujoco_refuses_a_ver2_manifest_at_load(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("isaac2mujoco_ver3_only", ROOT / "sim2sim/isaac2mujoco.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = make_contract().to_dict()
    data["robot_model"] = "ver2_edu"
    (tmp_path / "policy_manifest.json").write_text(json.dumps(data))
    (tmp_path / "policy.onnx").write_bytes(b"")
    argv = ["isaac2mujoco.py", "--policy", str(tmp_path / "policy.onnx"), "--headless", "--duration", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as info:
        module.parse_args()
    assert info.value.code == 2
    assert "robot_model ver2_edu is not supported: deploy runs Ver.3 policies only" in capsys.readouterr().err
    assert set(module.FOOT_BODIES) == {"ver3"}
