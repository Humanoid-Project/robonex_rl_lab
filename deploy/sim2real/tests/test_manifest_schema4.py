import json
import math
from dataclasses import fields

import pytest
import robonex_sdk_py

from manifest_v4 import fixture, restamp_schema4, spec
from robot_defs import contract as contract_module
from robot_defs.contract import OPTIONAL_FIELDS, PolicyContract
from test_policy_to_real_timing import POLICY_TO_REAL, load_module, make_contract


def installed(patch_delta=0):
    major, minor, patch = (int(part) for part in robonex_sdk_py.__version__.split(".")[:3])
    return f"{major}.{minor}.{patch + patch_delta}"


def test_fixture_loads_and_round_trips():
    data = fixture()
    contract = PolicyContract.from_dict(data)
    assert contract.schema_version == 4
    assert contract.to_dict() == data
    assert list(contract.to_dict()) == list(data)


def test_spec_matches_the_reader():
    schema = spec()
    names = {field.name for field in fields(PolicyContract)}
    assert set(schema["properties"]) == names
    assert set(schema["required"]) == names - set(OPTIONAL_FIELDS)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["schema_version"] == {"const": 4}
    assert set(fixture()) == set(schema["required"])


def test_make_contract_is_schema_4():
    assert make_contract().to_dict()["schema_version"] == 4


def test_schema_3_is_refused_with_the_re_export_hint():
    data = fixture()
    data["schema_version"] = 3
    with pytest.raises(ValueError, match="schema 3 is no longer supported.*Re-export the policy"):
        PolicyContract.from_dict(data)


@pytest.mark.parametrize("version", [0, 2, 5])
def test_other_schemas_are_refused(version):
    data = fixture()
    data["schema_version"] = version
    with pytest.raises(ValueError, match=f"unsupported policy manifest schema: {version}"):
        PolicyContract.from_dict(data)


@pytest.mark.parametrize("name", sorted(set(spec()["required"]) - {"schema_version"}))
def test_every_missing_required_field_is_refused(name):
    data = fixture()
    del data[name]
    with pytest.raises(ValueError, match=f"policy manifest is missing field: {name}"):
        PolicyContract.from_dict(data)


def test_unknown_field_is_refused():
    data = fixture()
    data["training_source"] = "x"
    with pytest.raises(ValueError, match="does not define: training_source"):
        PolicyContract.from_dict(data)


@pytest.mark.parametrize("version", ["2.8.0", "3.2.1", "3.4.0", "4.3.0"])
def test_sdk_minor_mismatch_is_refused(version):
    data = fixture()
    data["sdk_version"] = version
    with pytest.raises(ValueError, match=f"exported with robonex-sdk-python {version}.*re-export"):
        PolicyContract.from_dict(data)


@pytest.mark.parametrize("version", ["dev", "3", ""])
def test_malformed_sdk_version_is_refused(version):
    data = fixture()
    data["sdk_version"] = version
    with pytest.raises(ValueError, match="is not a MAJOR.MINOR.PATCH version"):
        PolicyContract.from_dict(data)


def test_sdk_patch_difference_passes_and_is_printed():
    data = fixture()
    data["sdk_version"] = installed(patch_delta=1)
    notes = PolicyContract.from_dict(data).sdk_notes()
    assert notes[0].startswith(f"SDK         : manifest robonex-sdk-python {installed(1)}")
    assert any("SDK patch differs" in line for line in notes)
    assert not any(line.startswith("Warning") for line in notes)


def test_same_sdk_version_prints_one_line():
    data = fixture()
    data["sdk_version"] = installed()
    notes = PolicyContract.from_dict(data).sdk_notes()
    assert len(notes) == 1 and data["sdk_commit"] in notes[0]


def test_unknown_sdk_commit_passes_with_a_warning():
    data = fixture()
    data["sdk_commit"] = "unknown"
    notes = PolicyContract.from_dict(data).sdk_notes()
    assert any(line.startswith("Warning: the manifest's sdk_commit is unknown") for line in notes)


def test_empty_sdk_commit_is_refused():
    data = fixture()
    data["sdk_commit"] = ""
    with pytest.raises(ValueError, match="sdk_commit must be"):
        PolicyContract.from_dict(data)


def test_motor_ids_mismatch_is_refused():
    data = fixture()
    data["motor_ids"][0], data["motor_ids"][1] = data["motor_ids"][1], data["motor_ids"][0]
    with pytest.raises(ValueError, match="motor_ids mismatch"):
        PolicyContract.from_dict(data)


@pytest.mark.parametrize("name", ["motor_ids", "kp", "kd"])
def test_per_joint_list_of_wrong_length_is_refused(name):
    data = fixture()
    data[name] = data[name][:-1]
    with pytest.raises(ValueError, match=f"{name} has 11 entries, joint_order has 12"):
        PolicyContract.from_dict(data)


@pytest.mark.parametrize("name,index,value", [("kp", 0, 101.0), ("kp", 6, 149.0), ("kd", 8, 2.5), ("kd", 0, 1.0)])
def test_gain_mismatch_is_refused(name, index, value):
    data = fixture()
    data[name][index] = value
    with pytest.raises(ValueError, match=f"gain mismatch for {data['joint_order'][index]}"):
        PolicyContract.from_dict(data)


def test_gain_within_tolerance_passes():
    data = fixture()
    data["kp"][0] += 5.0e-10
    PolicyContract.from_dict(data)


@pytest.mark.parametrize("name,index,value", [("kp", 0, -1.0), ("kd", 0, 5.5), ("kp", 8, 600.0), ("kd", 2, -0.1)])
def test_gain_out_of_the_motor_range_is_refused(name, index, value):
    data = fixture()
    data[name][index] = value
    with pytest.raises(ValueError, match=f"gain out of range for {data['joint_order'][index]}"):
        PolicyContract.from_dict(data)


@pytest.mark.parametrize("name", ["kp", "kd"])
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_gain_is_refused(name, value):
    data = fixture()
    data[name][3] = value
    with pytest.raises(ValueError, match="non-finite"):
        PolicyContract.from_dict(json.loads(json.dumps(data)))


def test_restamp_turns_a_schema_3_manifest_into_the_fixture_shape():
    old = {key: value for key, value in fixture().items() if key not in ("sdk_version", "sdk_commit", "motor_ids", "kp", "kd")}
    old.update(schema_version=3, training_source="x")
    restamped = restamp_schema4(old)
    assert set(restamped) == set(fixture())
    PolicyContract.from_dict(restamped)


def test_installed_sdk_commit_is_a_commit_or_unknown():
    commit = contract_module.installed_sdk_commit()
    assert commit == "unknown" or (len(commit) == 40 and int(commit, 16) >= 0)


def test_isaac2real_prints_the_sdk_lines(capsys):
    module = load_module("isaac2real_schema4", POLICY_TO_REAL)
    data = fixture()
    data["sdk_commit"] = "unknown"
    module.report_sdk(PolicyContract.from_dict(data))
    out = capsys.readouterr().out
    assert "SDK         : manifest robonex-sdk-python" in out and "Warning: the manifest's sdk_commit is unknown" in out
