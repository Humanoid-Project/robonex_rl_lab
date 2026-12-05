import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import can
import pytest

from robot_defs.contract import PolicyContract
from test_policy_to_real_timing import make_contract, modules  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
VER2_C280 = ROOT / "policies" / "2026-11-30_W195s43E_v24k_w181_jd12_lim240_jz2_c280_iter1999"
LOAD_REFUSAL = "robot_model ver2_edu is not supported: deploy runs Ver.3 policies only"
SCHEMA3_REFUSAL = "policy manifest schema 3 is no longer supported"
GATE_REFUSAL = "Ver.2 policies are not deployed with SDK 3"


def _no_hardware(ptr, monkeypatch, called):
    def refuse(*args, **kwargs):
        raise AssertionError("no CAN bus may be opened for a refused manifest")

    monkeypatch.setattr(can, "Bus", refuse)
    monkeypatch.setattr(ptr, "open_hardware", refuse)
    monkeypatch.setattr(ptr, "report_sdk", refuse)
    monkeypatch.setattr(ptr, "run_read", lambda *a: called.append("read") or 0)
    monkeypatch.setattr(ptr, "run_deploy", lambda *a, **k: called.append("deploy") or 0)


def ver2_manifest():
    data = make_contract().to_dict()
    data["robot_model"] = "ver2_edu"
    return data


def test_a_ver2_manifest_is_refused_at_load(tmp_path):
    with pytest.raises(ValueError, match=LOAD_REFUSAL):
        PolicyContract.from_dict(ver2_manifest())
    path = tmp_path / "policy_manifest.json"
    path.write_text(json.dumps(ver2_manifest()))
    with pytest.raises(ValueError, match=LOAD_REFUSAL):
        PolicyContract.load(path)


@pytest.mark.parametrize("read", [False, True])
def test_ver2_manifest_is_refused_before_any_can_open(modules, monkeypatch, tmp_path, capsys, read):
    _, ptr = modules
    called = []
    _no_hardware(ptr, monkeypatch, called)
    (tmp_path / "policy_manifest.json").write_text(json.dumps(ver2_manifest()))
    args = SimpleNamespace(policy=tmp_path / "policy.onnx", read=read, gravity_bc=False)
    assert ptr.run(args) == 1
    out = capsys.readouterr().out
    assert called == []
    assert f"Policy error: policy manifest {LOAD_REFUSAL}" in out


@pytest.mark.parametrize("read", [False, True])
def test_ver3_manifest_passes_the_gate(modules, monkeypatch, tmp_path, read):
    _, ptr = modules
    called = []
    _no_hardware(ptr, monkeypatch, called)
    contract = make_contract()
    assert contract.robot_model == "ver3"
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
    assert called == [] and out.count(SCHEMA3_REFUSAL) == 2


def test_main_reaches_the_run_without_a_version_gate(modules, tmp_path, monkeypatch, capsys):
    _, ptr = modules
    reached = []
    monkeypatch.setattr(ptr, "run_logged", lambda args, command_source=None: reached.append(args.policy) or 0)
    for name in ("SETTINGS", "ENABLE_KP", "ENABLE_KD"):
        monkeypatch.setattr(ptr, name, getattr(ptr, name))
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"")
    assert not hasattr(ptr, "zero_head_refusal")
    assert ptr.main(["--policy", str(policy)]) == 0
    assert len(reached) == 1
    with pytest.raises(SystemExit) as info:
        ptr.main(["--policy", str(policy), "--zero-head"])
    assert info.value.code == 2 and "unrecognized arguments: --zero-head" in capsys.readouterr().err
    assert len(reached) == 1


@pytest.mark.parametrize("entry", ["run_deploy", "run_read"])
def test_run_functions_refuse_a_non_ver3_contract_themselves(entry, modules):
    _, ptr = modules
    contract = replace(make_contract(), robot_model="ver2_edu")
    with pytest.raises(RuntimeError, match=GATE_REFUSAL):
        getattr(ptr, entry)(Path("policy.onnx"), contract, SimpleNamespace(vx=0.0, vy=0.0, wz=0.0))
