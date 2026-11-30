import copy
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PLAYER = ROOT / "scripts/sim_to_sim/play_v3_mujoco.py"

LEGS = ["left_hip_yaw_joint", "right_hip_yaw_joint", "left_hip_pitch_joint", "right_hip_pitch_joint",
        "left_hip_roll_joint", "right_hip_roll_joint", "left_knee_pitch_joint", "right_knee_pitch_joint",
        "left_ankle_lower_joint", "left_ankle_upper_joint", "right_ankle_lower_joint", "right_ankle_upper_joint"]
ARMS = ["%s_%s_joint" % (side, role) for side in ("left", "right")
        for role in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")]
OBS = "robonex_walking.tasks.manager_based.robonex_walking.mdp.observations:"
ISAAC_OBS = "isaaclab.envs.mdp.observations:"


def load_player():
    spec = importlib.util.spec_from_file_location("play_v3_mujoco_arms", PLAYER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["play_v3_mujoco_arms"] = module
    spec.loader.exec_module(module)
    return module


def joint_term(names, field, preserve):
    return {"func": OBS + "delayed_joint_state", "params": {
        "asset_cfg": {"name": "robot", "joint_names": tuple(names), "preserve_order": preserve},
        "field": field, "min_delay_steps": 1, "max_delay_steps": 2}}


def env_dict(arms=False):
    policy = {
        "concatenate_terms": True, "history_length": 5, "flatten_history_dim": True,
        "joint_pos_rel": joint_term(LEGS, "pos", False),
        "joint_vel_rel": joint_term(LEGS, "vel", False),
        "imu_ang_vel": {"func": OBS + "delayed_imu_ang_vel", "params": {}},
        "projected_gravity": {"func": OBS + "delayed_imu_projected_gravity", "params": {}},
        "velocity_commands": {"func": ISAAC_OBS + "generated_commands", "params": {}},
        "gait_phase": {"func": OBS + "gait_phase", "params": {"period": 0.8}},
        "actions": {"func": ISAAC_OBS + "last_action", "params": {}},
    }
    leg_action = {
        "joint_names": tuple(LEGS), "preserve_order": False, "use_default_offset": False,
        "offset": {n: 0.0 for n in LEGS}, "scale": {n: 0.25 for n in LEGS},
        "clip": {n: (-1.0, 1.0) for n in LEGS}, "slew_enabled": True, "max_speed": 6.0, "max_accel": 120.0,
        "actuation_delay_substeps": None, "foot_roll_limit": 0.0,
    }
    env = {
        "sim": {"dt": 0.0025}, "decimation": 8, "model_variant": "full",
        "observations": {"policy": policy},
        "scene": {"imu": {"min_delay_steps": 0, "max_delay_steps": 0, "offset": {"rot": (1.0, 0.0, 0.0, 0.0)},
                          "prim_path": "/World/envs/env_.*/Robot/base_link"},
                  "robot": {"actuators": {}},
                  "illegal_contacts": {"prim_path": "/World/envs/env_.*/Robot/.*wrist.*"}},
        "events": {},
        "actions": {"joint_pos": leg_action},
        "terminations": {"fall_down": {"params": {"minimum_height": 0.3}}},
        "commands": {"base_velocity": {"ranges": {"lin_vel_x": (-0.2, 0.5), "lin_vel_y": (-0.2, 0.2),
                                                  "ang_vel_z": (-0.5, 0.5)}}},
    }
    if arms:
        arm = copy.deepcopy(leg_action)
        arm.update({"joint_names": list(ARMS), "preserve_order": True, "offset": {n: 0.0 for n in ARMS},
                    "scale": {n: 0.25 for n in ARMS}, "clip": {n: (-0.5, 0.25) for n in ARMS},
                    "max_speed": 3.0, "max_accel": 60.0})
        env["actions"]["arm_pos"] = arm
        policy["arm_joint_pos_rel"] = joint_term(ARMS, "pos", True)
        policy["arm_joint_vel_rel"] = joint_term(ARMS, "vel", True)
    return env


class RunDir:
    def __init__(self, env):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        (self.path / "params").mkdir()
        (self.path / "params/env.yaml").write_text(yaml.dump(env, sort_keys=False))
        (self.path / "params/agent.yaml").write_text(yaml.dump({"clip_actions": 14.0, "policy": {}}))

    def __enter__(self):
        return self.path

    def __exit__(self, *exc):
        self.tmp.cleanup()


class RunContractArmsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.player = load_player()

    def contract(self, env):
        with RunDir(env) as run:
            return self.player.RunContract(run)

    def test_legs_contract_is_unchanged(self):
        c = self.contract(env_dict())
        self.assertIsNone(c.arm)
        self.assertEqual(c.action_size, 12)
        self.assertEqual(c.observation_size, 235)
        self.assertEqual(dict(c.terms)["actions"], 12)

    def test_arms_contract_sizes_and_pipeline(self):
        c = self.contract(env_dict(arms=True))
        self.assertEqual(c.action_size, 22)
        self.assertEqual(c.observation_size, 385)
        self.assertEqual([n for n, _ in c.terms][-3:], ["actions", "arm_joint_pos_rel", "arm_joint_vel_rel"])
        self.assertEqual(dict(c.terms)["actions"], 22)
        self.assertEqual(c.arm.joint_order, tuple(ARMS))
        self.assertTrue(np.all(c.arm.clip_low == -0.5) and np.all(c.arm.clip_high == 0.25))
        self.assertEqual((c.arm.slew_max_speed, c.arm.slew_max_accel), (3.0, 60.0))

    def test_arm_delay_must_match_the_legs(self):
        env = env_dict(arms=True)
        env["observations"]["policy"]["arm_joint_vel_rel"]["params"]["max_delay_steps"] = 3
        with self.assertRaisesRegex(RuntimeError, "differs from the leg delay"):
            self.contract(env)

    def test_arm_observation_order_must_match_the_action(self):
        env = env_dict(arms=True)
        env["observations"]["policy"]["arm_joint_pos_rel"]["params"]["asset_cfg"]["joint_names"] = tuple(reversed(ARMS))
        with self.assertRaisesRegex(RuntimeError, "arm_joint_pos_rel does not read"):
            self.contract(env)

    def test_missing_arm_observations_refuse(self):
        env = env_dict(arms=True)
        del env["observations"]["policy"]["arm_joint_vel_rel"]
        with self.assertRaisesRegex(RuntimeError, "differ from the supported layout"):
            self.contract(env)

    def test_unknown_extra_term_refuses(self):
        env = env_dict()
        env["actions"]["neck_pos"] = copy.deepcopy(env["actions"]["joint_pos"])
        with self.assertRaisesRegex(RuntimeError, "supports only arm_pos"):
            self.contract(env)


class FakePlant:
    def __init__(self):
        self.qpos_adr = np.arange(12)
        self.dof_adr = np.arange(12)
        self.arm_qpos_adr = np.arange(12, 22)
        self.arm_dof_adr = np.arange(12, 22)
        self.leg_actuators = np.arange(12)
        self.upper_actuators = np.arange(12, 24)
        self.arm_actuators = np.arange(12, 22)
        self.upper_hold = np.full(12, 0.5)

    def imu(self, data):
        return np.array([0.1, 0.2, 0.3]), np.array([0.0, 0.0, -1.0])


class ControllerArmsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.player = load_player()
        with RunDir(env_dict(arms=True)) as run:
            cls.contract = cls.player.RunContract(run)

    def test_arm_pipeline_scales_clips_and_slews(self):
        pipe = self.player.ArmPipeline(self.contract.arm, 14.0, self.contract.policy_dt, True)
        raw = np.array([100.0, -100.0, 0.4, 0, 0, 0, 0, 0, 0, 0])
        clipped, target = pipe.apply(raw)
        self.assertEqual(clipped[0], 14.0)
        self.assertAlmostEqual(target[0], 60.0 * 0.02 * 0.02)
        self.assertAlmostEqual(target[1], -60.0 * 0.02 * 0.02)
        self.assertEqual((pipe.runner_clipped, pipe.target_clipped), (2, 2))
        for _ in range(100):
            clipped, target = pipe.apply(raw)
        np.testing.assert_allclose(target[:3], [0.25, -0.5, 0.1])
        unslewed = self.player.ArmPipeline(self.contract.arm, 14.0, self.contract.policy_dt, False)
        np.testing.assert_allclose(unslewed.apply(raw)[1][:3], [0.25, -0.5, 0.1])

    def test_observation_layout_delay_and_controls(self):
        c = self.contract
        actor_inputs = []

        def actor(obs):
            actor_inputs.append(obs.copy())
            return np.concatenate((np.zeros(12), np.full(10, 0.4))).astype(np.float32)

        ctrl = self.player.Controller(c, actor, FakePlant(), True, 1, 0)
        self.assertEqual(ctrl.last_action.shape, (22,))
        data = types.SimpleNamespace(qpos=np.zeros(24), qvel=np.zeros(24), ctrl=np.zeros(24))
        ctrl.reset(data)
        for step in range(3):
            data.qpos[12:22] = np.arange(10) * 0.01 * (step + 1)
            data.qvel[12:22] = -np.arange(10) * 0.1 * (step + 1)
            ctrl.act(data)
        obs = actor_inputs[-1]
        self.assertEqual(obs.size, 385)
        arm_pos = obs[285:335].reshape(5, 10)
        arm_vel = obs[335:385].reshape(5, 10)
        np.testing.assert_allclose(arm_pos[-1], np.arange(10) * 0.01 * 2, rtol=1e-6)
        np.testing.assert_allclose(arm_vel[-1], -np.arange(10) * 0.1 * 2, rtol=1e-6)
        last = obs[175:285].reshape(5, 22)[-1]
        np.testing.assert_allclose(last[12:], 0.4, rtol=1e-6)
        np.testing.assert_allclose(last[:12], 0.0)
        self.assertEqual(ctrl.last_action.shape, (22,))
        self.assertTrue(np.all(data.ctrl[22:24] == 0.5))
        self.assertTrue(np.all(data.ctrl[12:22] > 0.0) and np.all(data.ctrl[12:22] <= 0.1 + 1e-12))


if __name__ == "__main__":
    unittest.main()
