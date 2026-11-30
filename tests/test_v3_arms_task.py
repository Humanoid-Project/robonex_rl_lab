import ast
import importlib.util
import json
import math
import os
import subprocess
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source/robonex_walking"
TASK = SOURCE / "robonex_walking/tasks/manager_based/robonex_walking"
INIT = TASK / "__init__.py"
ARMS_CFG = TASK / "robonex_walking_v3_arms_env_cfg.py"
REWARDS = TASK / "mdp/rewards.py"
ACTIONS = TASK / "mdp/actions.py"
SYMMETRY = TASK / "mdp/symmetry.py"
TRAIN = ROOT / "scripts/rsl_rl/train.py"
HELPER = Path(__file__).resolve().parent / "_arms_stub_run.py"
GOLDEN = Path(__file__).resolve().parent / "golden/v2_edu_cfg.json"
ISAACLAB = Path.home() / "IsaacLab/source/isaaclab"
DESC = Path(os.environ.get("ROBONEX_DESCRIPTION_ROOT", ROOT.parent / "robonex-description"))
CONSTANTS = DESC / "ver3/ver3_constants.json"
URDF = DESC / "ver3/isaac/full/closed_loop_mesh/robonex_ver3_full_closed_loop_mesh.urdf"
HAS_BUILD = ((ISAACLAB / "isaaclab/utils/dict.py").exists() and CONSTANTS.exists() and URDF.exists()
             and importlib.util.find_spec("robonex_common") is not None)

ARMS = [f"{side}_{role}_joint" for side in ("left", "right")
        for role in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")]
TWINS = ("action_rate", "action_smoothness", "target_clip_excess", "joint_pos_limits", "joint_vel", "joint_acc", "energy",
         "torque_overrun")
POLICY_TERMS = ["joint_pos_rel", "joint_vel_rel", "imu_ang_vel", "projected_gravity", "velocity_commands", "gait_phase",
                "actions", "arm_joint_pos_rel", "arm_joint_vel_rel"]
HISTORY = 5
MARGIN = 0.05
RATED = {"shoulder_pitch": 6.0, "shoulder_roll": 9.5, "shoulder_yaw": 3.6, "elbow": 3.6, "wrist_roll": 1.2}

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_v3_cfg_build import decode, diff  # noqa: E402

needs_build = pytest.mark.skipif(not HAS_BUILD, reason="Isaac Lab source, ver3 description or robonex_common missing")


def _load(path, names, namespace):
    nodes = [n for n in ast.parse(path.read_text()).body if getattr(n, "name", None) in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def run():
    if not HAS_BUILD:
        pytest.skip("cannot build the cfg on this machine")
    proc = subprocess.run([sys.executable, str(HELPER), str(SOURCE), str(ISAACLAB)],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout)


def _constants():
    return json.loads(CONSTANTS.read_text())


def _registrations():
    out = []
    for node in ast.walk(ast.parse(INIT.read_text())):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "gym.register":
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords}
            out.append((ast.literal_eval(kw["id"]), kw["kwargs"]))
    return out


def test_registrations_add_the_two_arms_tasks_after_the_existing_ones():
    regs = dict(_registrations())
    assert list(regs) == ["RoboNex-Walking-V2-Edu-v0", "RoboNex-Walking-V2-Edu-Lean25-v0",
                          "RoboNex-Walking-V2-Edu-PrivCritic-v0", "RoboNex-Walking-V3-v0", "RoboNex-Walking-V3-Legs-v0",
                          "RoboNex-Walking-V3-Rough-v0", "RoboNex-Walking-V3-Arms-v0", "RoboNex-Walking-V3-Arms-Rough-v0"]
    assert "robonex_walking_v3_arms_env_cfg:RoboNexWalkingV3ArmsEnvCfg" in regs["RoboNex-Walking-V3-Arms-v0"]
    assert "robonex_walking_v3_arms_env_cfg:RoboNexWalkingV3ArmsRoughEnvCfg" in regs["RoboNex-Walking-V3-Arms-Rough-v0"]
    for task in ("RoboNex-Walking-V3-Arms-v0", "RoboNex-Walking-V3-Arms-Rough-v0"):
        assert "rsl_rl_ppo_cfg:V3ArmsPPORunnerCfg" in regs[task]
    for task in ("RoboNex-Walking-V3-v0", "RoboNex-Walking-V3-Legs-v0", "RoboNex-Walking-V3-Rough-v0"):
        assert "rsl_rl_ppo_cfg:V3PPORunnerCfg" in regs[task]


def test_arms_cfg_only_subclasses_the_v3_flat_and_rough_tasks():
    tree = ast.parse(ARMS_CFG.read_text())
    classes = {n.name: [ast.unparse(b) for b in n.bases] for n in tree.body if isinstance(n, ast.ClassDef)}
    assert classes == {"RoboNexWalkingV3ArmsEnvCfg": ["RoboNexWalkingV3EnvCfg"],
                       "RoboNexWalkingV3ArmsRoughEnvCfg": ["RoboNexWalkingV3RoughEnvCfg"]}


@needs_build
def test_existing_dumps_are_unchanged_by_building_the_arms_tasks(run):
    for key in ("v2", "v3", "v3_legs", "v3_rough"):
        assert run["before"][key] == run["after"][key], key
    assert run["before"]["v2"] == json.loads(GOLDEN.read_text())


def _allowed(key):
    prefixes = ["actions.arm_pos.", "events.arm_target", "observations.policy.arm_joint_pos_rel.",
                "observations.policy.arm_joint_vel_rel.", "rewards.joint_deviation_arms.",
                "rewards.yaw_angular_momentum."]
    prefixes += [f"rewards.{name}_arms." for name in TWINS]
    return any(key.startswith(p) for p in prefixes)


@needs_build
def test_arms_tasks_differ_from_their_base_only_as_registered(run):
    flat = diff(decode(run["before"]["v3"]), decode(run["arms"]))
    rough = diff(decode(run["before"]["v3_rough"]), decode(run["arms_rough"]))
    assert flat and all(_allowed(k) for k in flat), sorted(k for k in flat if not _allowed(k))
    assert flat == rough
    assert flat["events.arm_target"] == ("<absent>", None)
    assert all(old == "<absent>" for k, (old, _) in flat.items() if not k.startswith("events.arm_target"))


@needs_build
def test_arm_twins_copy_the_leg_weights_and_kernels(run):
    rewards = decode(run["arms"])["rewards"]
    for name in TWINS:
        leg, arm = rewards[name], rewards[name + "_arms"]
        assert arm["weight"] == leg["weight"], name
        assert arm["func"] == leg["func"], name
        changed = {k for k in set(leg["params"]) | set(arm["params"]) if leg["params"].get(k) != arm["params"].get(k)}
        assert changed <= {"asset_cfg", "term_name", "rated_standstill", "rated_spinning"}, (name, changed)
        if "asset_cfg" in arm["params"]:
            assert arm["params"]["asset_cfg"]["joint_names"] == ARMS
            assert arm["params"]["asset_cfg"]["preserve_order"] is True
        else:
            assert arm["params"]["term_name"] == "arm_pos"
    rated = {f"{side}_{role}_joint": v for side in ("left", "right") for role, v in RATED.items()}
    assert rewards["torque_overrun_arms"]["params"]["rated_standstill"] == rated
    assert rewards["torque_overrun_arms"]["params"]["rated_spinning"] == rated
    assert rewards["joint_deviation_arms"]["weight"] == -0.1
    assert rewards["joint_deviation_arms"]["params"]["scale"] == 1.0
    assert rewards["yaw_angular_momentum"]["weight"] == 0.0


@needs_build
def test_action_vector_is_twelve_legs_then_ten_arms(run):
    assert run["active_terms"] == ["joint_pos", "arm_pos"]
    assert run["term_dims"] == [12, 10]
    assert run["total_action_dim"] == 22
    assert run["leg_names"] == list(_constants()["policy_joint_order"])
    arm = run["arm"]
    assert arm["names"] == ARMS and arm["joint_ids"] == ARMS
    assert arm["class"] == "Ver2JointPositionAction"
    assert arm["scale"] == [0.25] * 10
    assert arm["offset"] == [0.0] * 10
    limits = _constants()["provisional_limits"]
    for name, (low, high) in zip(ARMS, arm["clip"]):
        assert low == pytest.approx(limits[name][0] + MARGIN, abs=1e-6)
        assert high == pytest.approx(limits[name][1] - MARGIN, abs=1e-6)
    assert (arm["max_speed"], arm["max_accel"]) == (arm["leg_max_speed"], arm["leg_max_accel"]) == (6.0, 120.0)


@needs_build
def test_arm_targets_follow_scale_clip_and_the_leg_slew_limiter(run):
    clip = torch.tensor(run["arm"]["clip"])
    raw = torch.tensor([1.0, 100.0, -100.0]).unsqueeze(1).expand(3, 10)
    wanted = torch.clamp(raw * 0.25, clip[:, 0], clip[:, 1])
    targets = torch.tensor([s["arm_target"] for s in run["steps"]])
    dt, speed, accel = run["step_dt"], run["arm"]["max_speed"], run["arm"]["max_accel"]
    position = torch.cat([torch.zeros(1, 3, 10), targets])
    velocity = (position[1:] - position[:-1]) / dt
    assert velocity.abs().max().item() <= speed + 1e-4
    change = torch.cat([velocity[:1], velocity[1:] - velocity[:-1]])
    assert change.abs().max().item() <= accel * dt + 1e-3
    assert torch.allclose(targets[-1], wanted, atol=1e-6)
    assert targets[0].abs().max().item() == pytest.approx(accel * dt * dt, abs=1e-6)
    legs = torch.tensor([s["leg_target"] for s in run["steps"]])
    assert torch.equal(legs[:, 0], legs[:, 1]) and torch.equal(legs[:, 0], legs[:, 2])
    for step in run["steps"]:
        assert step["writes"] == sorted(run["leg_ids"] + run["arm_ids"])


@needs_build
@pytest.mark.parametrize("key", ["observations", "observations_rough"])
def test_policy_observation_order_and_sizes(run, key):
    terms = run[key]["policy"]["terms"]
    assert [t["name"] for t in terms] == POLICY_TERMS
    assert run[key]["policy"]["history"] == HISTORY
    by_name = {t["name"]: t for t in terms}
    for leg, arm in (("joint_pos_rel", "arm_joint_pos_rel"), ("joint_vel_rel", "arm_joint_vel_rel")):
        assert by_name[arm]["joint_names"] == ARMS and by_name[arm]["preserve_order"] is True
        for field in ("func", "noise", "delay"):
            assert by_name[arm][field] == by_name[leg][field], (arm, field)
    assert by_name["joint_pos_rel"]["delay"] == [1, 2]
    symmetry = _load_symmetry()
    widths = {"joint_pos_rel": 12, "joint_vel_rel": 12, "actions": run["total_action_dim"],
              "arm_joint_pos_rel": len(by_name["arm_joint_pos_rel"]["joint_names"]),
              "arm_joint_vel_rel": len(by_name["arm_joint_vel_rel"]["joint_names"])}
    widths.update({n: len(symmetry._VECTOR_SIGNS[n]) for n in POLICY_TERMS if n not in widths})
    frame = sum(widths[n] for n in POLICY_TERMS)
    assert frame == 77
    assert frame * HISTORY == 385
    assert [t["name"] for t in run[key]["critic"]["terms"]] == ["base_lin_vel"]
    assert frame * HISTORY + 3 * HISTORY == 400
    from robonex_common.runtime import OBSERVATION_TERM_SIZES

    legacy = dict(OBSERVATION_TERM_SIZES)
    assert [n for n, _ in OBSERVATION_TERM_SIZES] == ["joint_pos_rel", "joint_vel_rel", "imu_ang_vel", "projected_gravity",
                                                      "velocity_commands", "gait_phase", "last_action"]
    assert sum(legacy.values()) == 47
    assert {n: widths[n] for n in POLICY_TERMS[:6]} == {n: legacy[n] for n in POLICY_TERMS[:6]}


@needs_build
def test_runner_drives_the_hf_gyro_scales_over_both_terms(run):
    runner = run["runner"]
    assert runner["action_term"] == ["joint_pos", "arm_pos"]
    assert runner["same_algorithm_fields"] == {}
    assert runner["v3_has_action_term"] is False
    assert runner["experiment_name"] == "robonex_walking_v3"
    assert len(run["hf_scales"]) == 22 and run["hf_scales"][12:] == [0.25] * 10
    assert run["hf_single_term_error"] == "action vector has 22 values but term 'joint_pos' drives 12 joints"


def _load_symmetry():
    spec = importlib.util.spec_from_file_location("robonex_symmetry_arms", SYMMETRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._CACHE.clear()
    return module


def _load_contract():
    pkg = "robonex_v3_arms_test"
    if pkg not in sys.modules:
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(TASK)]
        sys.modules[pkg] = mod
    for name in ("robot_contract_v2", "robot_contract_v3"):
        spec = importlib.util.spec_from_file_location(f"{pkg}.{name}", TASK / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


class _Cfg:
    history_length = HISTORY

    def __init__(self, params=None):
        self.params = {} if params is None else params


def _arm_env(run, signs=None):
    legs = run["leg_names"]
    arm = run["arm"]
    joints = legs + arm["names"]
    leg_term = types.SimpleNamespace(_joint_names=list(legs), _offset=torch.zeros(12), _scale=torch.full((12,), 0.2),
                                     cfg=types.SimpleNamespace(mirror_signs=None))
    arm_term = types.SimpleNamespace(_joint_names=list(arm["names"]), _offset=torch.tensor(arm["offset"]),
                                     _scale=torch.tensor(arm["scale"]),
                                     cfg=types.SimpleNamespace(mirror_signs=dict(signs or arm["mirror_signs"])))
    terms = {"joint_pos": leg_term, "arm_pos": arm_term}
    widths = {"joint_pos_rel": 12, "joint_vel_rel": 12, "imu_ang_vel": 3, "projected_gravity": 3, "velocity_commands": 3,
              "gait_phase": 2, "actions": 22, "arm_joint_pos_rel": 10, "arm_joint_vel_rel": 10}
    leg_ids = list(range(12))
    arm_ids = list(range(12, 22))
    entity = {"joint_pos_rel": leg_ids, "joint_vel_rel": leg_ids, "arm_joint_pos_rel": arm_ids, "arm_joint_vel_rel": arm_ids}
    cfgs = [_Cfg({"asset_cfg": types.SimpleNamespace(name="robot", joint_ids=entity[n])}) if n in entity else _Cfg()
            for n in POLICY_TERMS]
    manager = types.SimpleNamespace(
        active_terms={"policy": list(POLICY_TERMS), "critic": ["base_lin_vel"]},
        group_obs_term_dim={"policy": [(widths[n] * HISTORY,) for n in POLICY_TERMS], "critic": [(3 * HISTORY,)]},
        group_obs_dim={"policy": (sum(widths.values()) * HISTORY,), "critic": (3 * HISTORY,)},
        _group_obs_term_cfgs={"policy": cfgs, "critic": [_Cfg()]},
    )
    env = types.SimpleNamespace(
        device="cpu",
        action_manager=types.SimpleNamespace(active_terms=["joint_pos", "arm_pos"], get_term=lambda name: terms[name]),
        observation_manager=manager,
        scene={"robot": types.SimpleNamespace(joint_names=joints)},
    )
    env.unwrapped = env
    return env, widths


class _Obs(dict):
    @property
    def batch_size(self):
        return [next(iter(self.values())).shape[0]]

    def repeat(self, n):
        return _Obs({k: v.repeat(n, 1) for k, v in self.items()})


def _urdf_axes():
    root = ET.parse(str(URDF)).getroot()
    axes = {}
    for joint in root.findall("joint"):
        axis = joint.find("axis")
        origin = joint.find("origin")
        assert origin is None or origin.get("rpy", "0 0 0").split() == ["0", "0", "0"]
        if axis is not None:
            axes[joint.get("name")] = [float(v) for v in axis.get("xyz").split()]
    return axes


@needs_build
def test_arm_mirror_signs_come_from_the_urdf_axes(run):
    contract = _load_contract()
    axes = _urdf_axes()
    independent = {}
    for name in ARMS:
        other = name.replace("left_", "right_") if name.startswith("left_") else name.replace("right_", "left_")
        a, b = axes[name], axes[other]
        independent[name] = round(-a[0] * b[0] + a[1] * b[1] - a[2] * b[2])
    assert run["arm"]["mirror_signs"] == independent == contract.urdf_mirror_signs(ARMS)
    assert set(contract.urdf_mirror_signs(contract.LEG_JOINTS).values()) == {-1.0}
    clip = dict(zip(run["arm"]["names"], run["arm"]["clip"]))
    for name in ARMS:
        other = name.replace("left_", "right_") if name.startswith("left_") else name.replace("right_", "left_")
        mirrored = sorted(independent[name] * v for v in clip[name])
        assert mirrored == pytest.approx(clip[other], abs=1e-9), name


@needs_build
def test_arm_actions_and_observations_mirror_and_mirroring_twice_is_identity(run):
    symmetry = _load_symmetry()
    env, widths = _arm_env(run)
    g = torch.Generator().manual_seed(0)
    actions = torch.randn(4, 22, generator=g)
    obs = _Obs(policy=torch.randn(4, sum(widths.values()) * HISTORY, generator=g), critic=torch.randn(4, 15, generator=g))
    _, once = symmetry.compute_symmetric_states(env, obs=None, actions=actions)
    mirrored = once[4:]
    _, twice = symmetry.compute_symmetric_states(env, obs=None, actions=mirrored)
    assert torch.equal(twice[4:], actions)
    signs = run["arm"]["mirror_signs"]
    names = run["arm"]["names"]
    for i, name in enumerate(names):
        j = names.index(name.replace("left_", "right_") if name.startswith("left_") else name.replace("right_", "left_"))
        assert mirrored[:, 12 + i].tolist() == (signs[name] * actions[:, 12 + j]).tolist()
    legacy = -actions[:, :12][:, symmetry._action_mirror(env)["terms"]["joint_pos"][0]]
    assert torch.equal(mirrored[:, :12], legacy)
    out, _ = symmetry.compute_symmetric_states(env, obs=obs, actions=None)
    back, _ = symmetry.compute_symmetric_states(env, obs=_Obs(policy=out["policy"][4:], critic=out["critic"][4:]))
    assert torch.allclose(back["policy"][4:], obs["policy"]) and torch.allclose(back["critic"][4:], obs["critic"])
    start = sum(widths[n] for n in POLICY_TERMS[:7]) * HISTORY
    block = obs["policy"][:, start:start + 10 * HISTORY].view(4, HISTORY, 10)
    got = out["policy"][4:, start:start + 10 * HISTORY].view(4, HISTORY, 10)
    perm = symmetry._action_mirror(env)["terms"]["arm_pos"][0]
    assert torch.equal(got, -block[:, :, perm])
    actions_start = sum(widths[n] for n in POLICY_TERMS[:6]) * HISTORY
    got_actions = out["policy"][4:, actions_start:actions_start + 22 * HISTORY].view(4, HISTORY, 22)
    src_actions = obs["policy"][:, actions_start:actions_start + 22 * HISTORY].view(4, HISTORY, 22)
    full_perm = symmetry._action_mirror(env)["perm"]
    assert torch.equal(got_actions, -src_actions[:, :, full_perm])


@needs_build
def test_symmetry_rejects_bad_arm_sign_tables(run):
    symmetry = _load_symmetry()
    signs = dict(run["arm"]["mirror_signs"])
    signs["left_shoulder_roll_joint"] = 1.0
    env, _ = _arm_env(run, signs)
    with pytest.raises(RuntimeError, match="must be the same"):
        symmetry.compute_symmetric_states(env, obs=None, actions=torch.zeros(1, 22))
    signs = dict(run["arm"]["mirror_signs"])
    del signs["right_elbow_joint"]
    env, _ = _arm_env(run, signs)
    with pytest.raises(RuntimeError, match="no entry"):
        symmetry.compute_symmetric_states(env, obs=None, actions=torch.zeros(1, 22))


def _rot(axis, angle):
    x, y, z = axis
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return torch.tensor([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                         [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                         [t * x * z - s * y, t * y * z + s * x, t * z * z + c]], dtype=torch.float64)


def _fk(chain, angles):
    rot = torch.eye(3, dtype=torch.float64)
    pos = torch.zeros(3, dtype=torch.float64)
    frames = []
    for joint in chain:
        pos = pos + rot @ joint["xyz"]
        rot = rot @ _rot(joint["axis"], angles.get(joint["name"], 0.0))
        frames.append((pos.clone(), rot.clone()))
    return frames


def _chain(tip):
    root = ET.parse(str(URDF)).getroot()
    by_child = {}
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        axis = joint.find("axis")
        by_child[joint.find("child").get("link")] = {
            "name": joint.get("name"), "parent": joint.find("parent").get("link"),
            "xyz": torch.tensor([float(v) for v in origin.get("xyz").split()], dtype=torch.float64),
            "axis": [float(v) for v in axis.get("xyz").split()] if axis is not None else [0.0, 0.0, 1.0],
        }
    chain = []
    link = tip
    while link in by_child:
        chain.append(by_child[link])
        link = by_child[link]["parent"]
    assert link == "base_link"
    return chain[::-1]


@needs_build
def test_a_mirrored_arm_pose_is_the_physical_mirror(run):
    signs = run["arm"]["mirror_signs"]
    left, right = _chain("left_wrist_roll_link"), _chain("right_wrist_roll_link")
    assert [j["name"] for j in left] == ARMS[:5]
    reflect = torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64))
    g = torch.Generator().manual_seed(1)
    limits = _constants()["provisional_limits"]
    for _ in range(20):
        q_left = {n: float(limits[n][0] + (limits[n][1] - limits[n][0]) * torch.rand(1, generator=g)) for n in ARMS[:5]}
        q_right = {n.replace("left_", "right_"): signs[n.replace("left_", "right_")] * v for n, v in q_left.items()}
        for (p_l, r_l), (p_r, r_r) in zip(_fk(left, q_left), _fk(right, q_right)):
            assert torch.allclose(p_r, reflect @ p_l, atol=1e-9)
            assert torch.allclose(r_r, reflect @ r_l @ reflect, atol=1e-9)
        wrong = dict(q_right)
        wrong["right_shoulder_roll_joint"] = -wrong["right_shoulder_roll_joint"]
        if abs(wrong["right_shoulder_roll_joint"]) > 1e-3:
            p_wrong = _fk(right, wrong)[-1][0]
            assert not torch.allclose(p_wrong, reflect @ _fk(left, q_left)[-1][0], atol=1e-4)


class _Entity:
    def __init__(self, name="robot", joint_ids=slice(None)):
        self.name = name
        self.joint_ids = joint_ids


def _rewards(names):
    ns = _load(ACTIONS, {"action_term_slice"}, {"torch": torch})
    ns.update({"torch": torch, "math": math, "SceneEntityCfg": _Entity, "Articulation": object, "ManagerBasedRLEnv": object,
               "ManagerTermBase": type("Base", (), {"__init__": lambda self, cfg, env: setattr(self, "cfg", cfg)})})
    return _load(REWARDS, {"_bounded_square", "_saturate", "_quat_apply"} | set(names), ns)


def _action_env(action, prev, raw=None):
    legs = types.SimpleNamespace(_scale=torch.full((1, 12), 0.2), _offset=torch.zeros(1, 12),
                                 _clip=torch.tensor([[-1.0, 1.0]] * 12).unsqueeze(0))
    arms = types.SimpleNamespace(_scale=torch.full((1, 10), 0.25), _offset=torch.zeros(1, 10),
                                 _clip=torch.tensor([[-0.5, 0.25]] * 10).unsqueeze(0))
    terms = {"joint_pos": legs, "arm_pos": arms}
    manager = types.SimpleNamespace(active_terms=["joint_pos", "arm_pos"], action_term_dim=[12, 10], action=action,
                                    prev_action=prev, get_term=lambda name: terms[name])
    env = types.SimpleNamespace(device="cpu", num_envs=action.shape[0], action_manager=manager, common_step_counter=0)
    if raw is not None:
        env.raw_policy_action = raw
    return env


def test_action_rate_splits_the_action_vector_by_term():
    rate = _rewards({"action_rate_l2_bounded"})["action_rate_l2_bounded"]
    prev = torch.zeros(2, 22)
    action = torch.zeros(2, 22)
    action[0, 12:] = 0.4
    action[1, :12] = 0.4
    env = _action_env(action, prev)
    arm = rate(env, term_name="arm_pos")
    leg = rate(env)
    expected = 1.0 - math.exp(-(10 * (0.25 * 0.4) ** 2) / 0.5)
    assert arm.tolist() == pytest.approx([expected, 0.0])
    assert leg.tolist() == pytest.approx([0.0, 1.0 - math.exp(-(12 * (0.2 * 0.4) ** 2) / 0.5)])


def test_action_smoothness_and_target_clip_use_their_own_block():
    ns = _rewards({"action_smoothness_l2", "target_clip_excess_l2"})
    action = torch.zeros(1, 22)
    action[0, 12:] = 2.0
    env = _action_env(action, torch.zeros(1, 22), raw=action.clone())
    arm = ns["action_smoothness_l2"](types.SimpleNamespace(params={"term_name": "arm_pos"}), env)
    leg = ns["action_smoothness_l2"](types.SimpleNamespace(params={}), env)
    assert arm._target(env).tolist() == [[0.5] * 10]
    assert leg._target(env).tolist() == [[0.0] * 12]
    clip = ns["target_clip_excess_l2"]
    assert clip(env, term_name="arm_pos").item() == pytest.approx(1.0 - math.exp(-(10 * 0.25 ** 2) / 0.01))
    assert clip(env).item() == 0.0


def test_arm_torque_overrun_uses_the_small_motor_ratings():
    overrun = _rewards({"torque_overrun_l2"})["torque_overrun_l2"]
    rated = {f"{side}_{role}_joint": v for side in ("left", "right") for role, v in RATED.items()}
    torque = torch.zeros(2, 10)
    torque[0, 0] = 12.0
    torque[1, 4] = 0.9
    data = types.SimpleNamespace(joint_pos=torch.zeros(2, 10), joint_vel=torch.zeros(2, 10), applied_torque=torque)
    env = types.SimpleNamespace(scene={"robot": types.SimpleNamespace(joint_names=list(rated), data=data)})
    value = overrun(env, rated, rated, asset_cfg=_Entity())
    assert value.tolist() == pytest.approx([((12.0 - 4.8) / 4.8) ** 2, 0.0])
    torque[1, 4] = 1.44
    assert overrun(env, rated, rated, asset_cfg=_Entity())[1].item() == pytest.approx(((1.44 - 0.96) / 0.96) ** 2)


def test_arm_deviation_kernel_starts_at_the_g1_slope():
    deviation = _rewards({"joint_deviation_l1_bounded"})["joint_deviation_l1_bounded"]
    pos = torch.zeros(1, 10)
    pos[0, :2] = 0.25
    data = types.SimpleNamespace(joint_pos=pos, default_joint_pos=torch.zeros(1, 10))
    env = types.SimpleNamespace(scene={"robot": types.SimpleNamespace(data=data)})
    value = deviation(env, asset_cfg=_Entity(), scale=1.0).item()
    assert value == pytest.approx(1.0 - math.exp(-0.5))
    pos[0, :2] = 1e-4
    assert deviation(env, asset_cfg=_Entity(), scale=1.0).item() == pytest.approx(2e-4, rel=1e-3)


def _momentum_env(com, vel, omega, quat, mass, inertia):
    data = types.SimpleNamespace(body_com_pos_w=com, body_com_lin_vel_w=vel, body_link_ang_vel_w=omega,
                                 body_link_quat_w=quat, default_mass=mass, default_inertia=inertia)
    return types.SimpleNamespace(scene={"robot": types.SimpleNamespace(data=data)})


def test_yaw_angular_momentum_on_known_bodies():
    momentum = _rewards({"yaw_angular_momentum_l2"})["yaw_angular_momentum_l2"]
    com = torch.tensor([[[0.0, 0.1, 1.0], [0.0, -0.1, 1.0], [0.0, 0.0, 1.0]]])
    vel = torch.tensor([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    omega = torch.zeros(1, 3, 3)
    quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 3])
    mass = torch.tensor([[2.0, 2.0, 0.0]])
    inertia = torch.zeros(1, 3, 9)
    lz = 2.0 * (-0.1 * 1.0) + 2.0 * (0.1 * -1.0)
    value = momentum(_momentum_env(com, vel, omega, quat, mass, inertia), asset_cfg=_Entity(), scale=0.04)
    assert value.item() == pytest.approx(1.0 - math.exp(-lz ** 2 / 0.04))
    mass = torch.tensor([[0.0, 0.0, 1.0]])
    inertia = torch.zeros(1, 3, 9)
    inertia[0, 2] = torch.diag(torch.tensor([1.0, 2.0, 3.0])).reshape(-1)
    omega[0, 2] = torch.tensor([0.0, 0.0, 0.1])
    quat[0, 2] = torch.tensor([math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0])
    value = momentum(_momentum_env(com, vel, omega, quat, mass, inertia), asset_cfg=_Entity(), scale=0.04)
    assert value.item() == pytest.approx(1.0 - math.exp(-(2.0 * 0.1) ** 2 / 0.04), rel=1e-5)
    vel[0, 2] = torch.tensor([5.0, 0.0, 0.0])
    same = momentum(_momentum_env(com, vel, omega, quat, mass, inertia), asset_cfg=_Entity(), scale=0.04)
    assert same.item() == pytest.approx(value.item(), rel=1e-6)


def test_train_diagnostics_cover_every_action_term():
    class BaseWrapper:
        def __init__(self, env, clip_actions=None):
            self.unwrapped = env
            self.device = "cpu"
            self.num_envs = 2
            self.num_actions = 22
            self.clip_actions = clip_actions

    ns = _load(TRAIN, {"DiagnosticVecEnvWrapper"}, {"torch": torch, "math": math, "RslRlVecEnvWrapper": BaseWrapper})
    legs = types.SimpleNamespace(_joint_names=[f"leg{i}" for i in range(12)], _scale=torch.full((2, 12), 0.2),
                                 _offset=torch.full((2, 12), 0.1), _clip=torch.tensor([[-1.0, 1.0]] * 12).repeat(2, 1, 1))
    arms = types.SimpleNamespace(_joint_names=ARMS, _scale=torch.full((2, 10), 0.25), _offset=torch.zeros(2, 10),
                                 _clip=torch.tensor([[-0.5, 0.25]] * 10).repeat(2, 1, 1))
    terms = {"joint_pos": legs, "arm_pos": arms}
    manager = types.SimpleNamespace(active_terms=["joint_pos", "arm_pos"], get_term=lambda name: terms[name])
    wrapper = ns["DiagnosticVecEnvWrapper"](types.SimpleNamespace(action_manager=manager), clip_actions=14.0)
    assert wrapper.diagnostic_joint_names == tuple(legs._joint_names + ARMS)
    assert wrapper.diagnostic_scales.tolist() == pytest.approx([0.2] * 12 + [0.25] * 10)
    assert wrapper.diagnostic_offsets.tolist() == pytest.approx([0.1] * 12 + [0.0] * 10)
    assert wrapper.diagnostic_target_clip.tolist() == [[-1.0, 1.0]] * 12 + [[-0.5, 0.25]] * 10
