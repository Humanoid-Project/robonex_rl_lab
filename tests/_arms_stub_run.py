import importlib
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _cfg_stub_build as stub  # noqa: E402

PKG = "robonex_walking.tasks.manager_based.robonex_walking"
NUM_ENVS = 3
DECIMATION = 8


class FakeArticulation:
    def __init__(self, torch, joint_names, default):
        self.joint_names = list(joint_names)
        self.num_joints = len(self.joint_names)
        pos = torch.tensor([[default.get(n, 0.0) for n in self.joint_names]] * NUM_ENVS)
        self.data = types.SimpleNamespace(default_joint_pos=pos, joint_pos_target=pos.clone())
        self.writes = []

    def find_joints(self, names, preserve_order=False):
        names = [names] if isinstance(names, str) else list(names)
        if preserve_order:
            ids = [self.joint_names.index(n) for n in names]
        else:
            ids = [i for i, n in enumerate(self.joint_names) if n in names]
        return ids, [self.joint_names[i] for i in ids]

    def set_joint_position_target(self, target, joint_ids=None, env_ids=None):
        ids = list(range(self.num_joints)) if joint_ids is None or isinstance(joint_ids, slice) else list(joint_ids)
        self.data.joint_pos_target[:, ids] = target
        self.writes.append(ids)


def _env(torch, cfg, v3):
    joints = list(v3.LEG_ARTICULATION_ORDER) + list(v3.ARM_JOINTS) + list(v3.NECK_JOINTS)
    robot = FakeArticulation(torch, joints, dict(cfg.scene.robot.init_state.joint_pos))
    return types.SimpleNamespace(
        scene={"robot": robot}, num_envs=NUM_ENVS, device="cpu", step_dt=cfg.sim.dt * cfg.decimation,
        cfg=types.SimpleNamespace(decimation=cfg.decimation), sim=types.SimpleNamespace(is_playing=lambda: True),
    )


def _actions(torch, cfg, v3, out):
    from isaaclab.managers import ActionManager

    env = _env(torch, cfg, v3)
    manager = ActionManager(cfg.actions, env)
    robot = env.scene["robot"]
    arm = manager.get_term("arm_pos")
    legs = manager.get_term("joint_pos")
    out["active_terms"] = list(manager.active_terms)
    out["term_dims"] = [int(d) for d in manager.action_term_dim]
    out["total_action_dim"] = int(manager.total_action_dim)
    out["leg_names"] = list(legs._joint_names)
    out["arm"] = {
        "names": list(arm._joint_names),
        "joint_ids": [robot.joint_names[i] for i in arm._joint_ids],
        "scale": arm._scale[0].tolist(),
        "offset": arm._offset[0].tolist(),
        "clip": arm._clip[0].tolist(),
        "max_speed": arm.cfg.max_speed,
        "max_accel": arm.cfg.max_accel,
        "leg_max_speed": legs.cfg.max_speed,
        "leg_max_accel": legs.cfg.max_accel,
        "class": type(arm).__name__,
        "mirror_signs": dict(arm.cfg.mirror_signs),
    }
    leg_ids = list(legs._joint_ids) if not isinstance(legs._joint_ids, slice) else list(range(robot.num_joints))
    arm_ids = list(arm._joint_ids)
    action = torch.zeros(NUM_ENVS, manager.total_action_dim)
    action[0, 12:] = 1.0
    action[1, 12:] = 100.0
    action[2, 12:] = -100.0
    action[:, :12] = 0.5
    steps = []
    for _ in range(40):
        manager.process_action(action)
        robot.writes.clear()
        for _ in range(DECIMATION):
            manager.apply_action()
        steps.append({
            "arm_target": robot.data.joint_pos_target[:, arm_ids].tolist(),
            "leg_target": robot.data.joint_pos_target[:, leg_ids].tolist(),
            "writes": sorted({i for ids in robot.writes for i in ids}),
        })
    out["steps"] = steps
    out["arm_ids"] = arm_ids
    out["leg_ids"] = leg_ids
    out["step_dt"] = env.step_dt

    from robonex_walking.algorithms.smooth_ppo import resolve_action_scales
    from robonex_walking.tasks.manager_based.robonex_walking.agents.rsl_rl_ppo_cfg import (
        V3ArmsPPORunnerCfg,
        V3PPORunnerCfg,
    )

    runner = V3ArmsPPORunnerCfg()
    out["runner"] = {
        "action_term": list(runner.algorithm.action_term),
        "class_name": runner.algorithm.class_name,
        "hf_gyro_coef": runner.algorithm.hf_gyro_coef,
        "hf_closed_loop": runner.algorithm.hf_closed_loop,
        "experiment_name": runner.experiment_name,
        "v3_has_action_term": hasattr(V3PPORunnerCfg().algorithm, "action_term"),
        "same_algorithm_fields": {
            k: v for k, v in V3PPORunnerCfg().algorithm.to_dict().items()
            if runner.algorithm.to_dict().get(k) != v
        },
    }
    out["hf_scales"] = resolve_action_scales(manager, tuple(runner.algorithm.action_term)).tolist()
    try:
        resolve_action_scales(manager, "joint_pos")
        out["hf_single_term_error"] = None
    except RuntimeError as exc:
        out["hf_single_term_error"] = str(exc)


def _observations(cfg):
    groups = {}
    for group in ("policy", "critic"):
        g = getattr(cfg.observations, group)
        terms = []
        for name, term in g.__dict__.items():
            if term is None or not hasattr(term, "func"):
                continue
            params = dict(term.params)
            asset_cfg = params.get("asset_cfg")
            terms.append({
                "name": name,
                "func": getattr(term.func, "__name__", str(term.func)),
                "joint_names": list(getattr(asset_cfg, "joint_names", None) or []) if asset_cfg is not None else None,
                "preserve_order": bool(getattr(asset_cfg, "preserve_order", False)) if asset_cfg is not None else None,
                "noise": repr(term.noise),
                "delay": [params.get("min_delay_steps"), params.get("max_delay_steps")],
            })
        groups[group] = {"terms": terms, "history": g.history_length}
    return groups


def main(source_root, isaaclab_root):
    sys.meta_path.insert(0, stub._Finder())
    sys.path[:0] = [source_root, isaaclab_root]
    import torch
    from isaaclab.utils import class_to_dict

    v2 = importlib.import_module(PKG + ".robonex_walking_v2_env_cfg")
    v3cfg = importlib.import_module(PKG + ".robonex_walking_v3_env_cfg")
    rough = importlib.import_module(PKG + ".robonex_walking_v3_rough_env_cfg")
    v3 = importlib.import_module(PKG + ".robot_contract_v3")

    def take():
        return {"v2": class_to_dict(v2.RoboNexWalkingV2EduEnvCfg()), "v3": class_to_dict(v3cfg.RoboNexWalkingV3EnvCfg()),
                "v3_legs": class_to_dict(v3cfg.RoboNexWalkingV3LegsEnvCfg()),
                "v3_rough": class_to_dict(rough.RoboNexWalkingV3RoughEnvCfg())}

    before = take()
    arms = importlib.import_module(PKG + ".robonex_walking_v3_arms_env_cfg")
    flat_cfg = arms.RoboNexWalkingV3ArmsEnvCfg()
    rough_cfg = arms.RoboNexWalkingV3ArmsRoughEnvCfg()
    out = {"before": before, "arms": class_to_dict(flat_cfg), "arms_rough": class_to_dict(rough_cfg)}
    out["after"] = take()
    out["observations"] = _observations(flat_cfg)
    out["observations_rough"] = _observations(rough_cfg)
    out["arm_limits"] = {k: list(v) for k, v in v3.ARM_LIMITS.items()}
    _actions(torch, flat_cfg, v3, out)
    json.dump(stub._encode(out), sys.stdout, sort_keys=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
