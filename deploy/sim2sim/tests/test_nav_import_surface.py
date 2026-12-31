import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCHEMA5_POLICY = ROOT / "policies" / "2026-12-04_W214s44_v3hang_yawstd035_2k_schema5_iter1999"
LEG_JOINTS = {
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("hip_yaw", "hip_roll", "hip_pitch", "knee_pitch", "ankle_upper", "ankle_lower")
}


@pytest.fixture(scope="module")
def sim():
    spec = importlib.util.spec_from_file_location("isaac2mujoco_nav_surface", ROOT / "sim2sim/isaac2mujoco.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def params(function):
    return list(inspect.signature(function).parameters)


def test_isaac2mujoco_names_used_by_slam_nav(sim):
    assert params(sim.PolicyAdapter.__init__) == ["self", "model", "policy_path", "contract"]
    assert params(sim.PolicyAdapter.observation) == ["self", "data"]
    assert params(sim.reset_simulation) == ["model", "data", "adapter"]
    assert params(sim.apply_joint_friction) == ["model", "adapter", "levels"]
    assert sim.JOINT_FRICTION_MODELS == ("rs02", "rs03")
    assert params(sim.parse_scenario) == ["text"]
    assert params(sim.command_at) == ["schedule", "t"]
    assert params(sim.slew_targets) == ["limiters", "targets", "pipeline", "period"]
    assert params(sim.quaternion_to_rpy) == ["quaternion"]


def test_shared_modules_used_by_slam_nav():
    import mujoco_bridge
    import safety
    from robot_defs import contract, paths

    assert params(safety.AxisLimiter.step) == ["self", "target", "dt", "max_speed", "max_accel"]
    assert params(contract.load_contract) == ["path"]
    assert params(contract.mujoco_bundle_sha256) == ["description_root", "description_model"]
    assert params(contract.python_source_sha256) == ["repo_root", "relative_roots"]
    assert paths.DESCRIPTION_REPO_NAMES == ("robonex-description", "robonex_description")
    assert callable(paths.description_model) and callable(paths.git_commit) and callable(paths.resolve_repo)
    assert params(mujoco_bridge.description_relative) == ["root", "relative_path"]


def schema5_adapter(sim, folder):
    import mujoco
    from mujoco_bridge import description_relative
    from robot_defs.contract import load_contract
    from robot_defs.paths import DESCRIPTION_REPO_NAMES, resolve_repo

    manifest = SCHEMA5_POLICY / "policy_manifest.json"
    if not manifest.is_file():
        pytest.skip(f"schema-5 policy not present: {manifest}")
    try:
        root = resolve_repo(DESCRIPTION_REPO_NAMES, "ROBONEX_DESCRIPTION_ROOT", anchors=(ROOT,))
        scene = description_relative(root, "robots/ver3_description/mjcf/scene_full.xml")
    except FileNotFoundError as error:
        pytest.skip(f"robonex-description ver3 full scene not found: {error}")
    fields = json.loads(manifest.read_text())
    current = json.loads((ROOT / "sim2real/tests/data/policy_manifest_v5.json").read_text())
    for name in ("sdk_version", "sdk_commit"):
        fields[name] = current[name]
    for name in ("scales", "clips"):
        fields["action_terms"][0][name] = current["action_terms"][0][name]
    restamped = folder / "policy_manifest.json"
    restamped.write_text(json.dumps(fields))
    contract = load_contract(restamped)
    assert callable(contract.verify_policy) and callable(contract.sdk_notes)
    model = mujoco.MjModel.from_xml_path(str(root / scene))
    return model, sim.PolicyAdapter(model, SCHEMA5_POLICY / "policy.onnx", contract), contract


def test_schema5_adapter_attributes_used_by_slam_nav(sim, tmp_path):
    import mujoco

    model, adapter, contract = schema5_adapter(sim, tmp_path)
    size = len(contract.joint_order)
    assert size == 22 and adapter.joint_names == contract.joint_order
    assert len(adapter.qpos_addresses) == size and len(adapter.dof_addresses) == size
    assert len(adapter.actuator_ids) == size
    np.testing.assert_array_equal(adapter.default_positions, contract.joint_defaults)
    assert isinstance(adapter.base_body_id, int) and isinstance(adapter.root_qpos_address, int)
    assert adapter.velocity_command.shape == (3,) and adapter.velocity_command.dtype == np.float32
    assert adapter.policy_slice == slice(0, size)
    assert hasattr(adapter.pipeline, "apply")
    assert params(adapter.bridge.apply) == ["data", "override"]
    assert len(adapter.bridge.targets) >= size

    data = mujoco.MjData(model)
    sim.reset_simulation(model, data, adapter)
    calls = []

    def delayed(data_):
        calls.append(1)
        return type(adapter).observation(adapter, data_)

    adapter.observation = delayed
    observation, _, _ = adapter.apply(data, max_raw_action=None)
    assert calls == [1] and observation.shape == (contract.observation_size,)


def test_joint_friction_reaches_the_legs_only(sim, tmp_path):
    model, adapter, _ = schema5_adapter(sim, tmp_path)
    applied = sim.apply_joint_friction(model, adapter, {"rs02": 0.1, "rs03": 0.2})
    assert set(applied) == LEG_JOINTS
