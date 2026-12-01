from pathlib import Path
from types import SimpleNamespace

import can
import pytest

from test_policy_to_real_timing import make_contract, modules  # noqa: F401
from test_ver3_hold_and_block import make_ver3_contract

ROOT = Path(__file__).resolve().parents[2]
VER2_C280 = ROOT / "policies" / "2026-11-30_W195s43E_v24k_w181_jd12_lim240_jz2_c280_iter1999"
REFUSAL = "Ver.2 policies are not deployed with SDK 3"


def _no_hardware(ptr, monkeypatch, called):
    def refuse(*args, **kwargs):
        raise AssertionError("no CAN bus may be opened for a refused manifest")

    monkeypatch.setattr(can, "Bus", refuse)
    monkeypatch.setattr(ptr, "open_hardware", refuse)
    monkeypatch.setattr(ptr, "verify_common_source", refuse)
    monkeypatch.setattr(ptr, "run_read", lambda *a: called.append("read") or 0)
    monkeypatch.setattr(ptr, "run_deploy", lambda *a: called.append("deploy") or 0)


@pytest.mark.parametrize("read", [False, True])
def test_ver2_manifest_is_refused_before_any_can_open(modules, monkeypatch, tmp_path, capsys, read):
    _, ptr = modules
    called = []
    _no_hardware(ptr, monkeypatch, called)
    contract = make_contract()
    assert contract.robot_model == "ver2_edu"
    monkeypatch.setattr(ptr, "resolve_contract", lambda path: contract)
    args = SimpleNamespace(policy=tmp_path / "policy.onnx", read=read, gravity_bc=False)
    assert ptr.run(args) == 1
    out = capsys.readouterr().out
    assert called == []
    assert "Policy error: robot_model ver2_edu is not deployed on the robot" in out and REFUSAL in out


@pytest.mark.parametrize("read", [False, True])
def test_ver3_manifest_passes_the_gate(modules, monkeypatch, tmp_path, read):
    _, ptr = modules
    called = []
    _no_hardware(ptr, monkeypatch, called)
    contract = make_ver3_contract()
    assert ptr.hardware_model_refusal(contract) is None
    monkeypatch.setattr(ptr, "resolve_contract", lambda path: contract)
    assert ptr.run(SimpleNamespace(policy=tmp_path / "policy.onnx", read=read, gravity_bc=False)) == 0
    assert called == ["read" if read else "deploy"]


def test_real_ver2_c280_manifest_is_refused_through_main(modules, monkeypatch, capsys):
    _, ptr = modules
    policy = VER2_C280 / "policy.onnx"
    if not policy.is_file():
        pytest.skip(f"ver2 c280 policy not present: {policy}")
    called = []
    _no_hardware(ptr, monkeypatch, called)
    for name in ("SETTINGS", "ENABLE_KP", "ENABLE_KD"):
        monkeypatch.setattr(ptr, name, getattr(ptr, name))
    assert ptr.main(["--policy", str(policy)]) == 1
    assert ptr.main(["--policy", str(policy), "--read"]) == 1
    out = capsys.readouterr().out
    assert called == [] and out.count(REFUSAL) == 2


def test_zero_head_reaches_the_run_without_a_common_version_gate(modules, tmp_path, monkeypatch):
    _, ptr = modules
    reached = []
    monkeypatch.setattr(ptr, "run_logged", lambda args: reached.append(args.zero_head) or 0)
    for name in ("SETTINGS", "ENABLE_KP", "ENABLE_KD"):
        monkeypatch.setattr(ptr, name, getattr(ptr, name))
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"")
    assert not hasattr(ptr, "robonex_common") and not hasattr(ptr, "zero_head_refusal")
    assert ptr.main(["--policy", str(policy)]) == 0
    assert ptr.main(["--policy", str(policy), "--zero-head"]) == 0
    assert reached == [False, True]


@pytest.mark.parametrize("entry", ["run_deploy", "run_read"])
def test_run_functions_refuse_a_ver2_contract_themselves(entry, modules):
    _, ptr = modules
    contract = make_contract()
    assert contract.robot_model == "ver2_edu"
    with pytest.raises(RuntimeError, match="Ver.2 policies are not deployed with SDK 3"):
        getattr(ptr, entry)(Path("policy.onnx"), contract, SimpleNamespace(vx=0.0, vy=0.0, wz=0.0))
