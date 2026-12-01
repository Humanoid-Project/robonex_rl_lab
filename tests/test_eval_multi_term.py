import ast
import contextlib
import importlib.util
import io
import json
import math
import os
import pathlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts/rsl_rl"
EVAL = SCRIPTS / "eval_commands.py"
TRACE = SCRIPTS / "sim_joint_trace.py"
TRAIN = SCRIPTS / "train.py"
EFFECTS = SCRIPTS / "deploy_effects.py"
TERMS = SCRIPTS / "action_terms.py"

LEGS = ["left_hip_yaw_joint", "right_hip_yaw_joint", "left_hip_pitch_joint", "right_hip_pitch_joint",
        "left_hip_roll_joint", "right_hip_roll_joint", "left_knee_pitch_joint", "right_knee_pitch_joint",
        "left_ankle_lower_joint", "left_ankle_upper_joint", "right_ankle_lower_joint", "right_ankle_upper_joint"]
ARMS = ["%s_%s_joint" % (side, role) for side in ("left", "right")
        for role in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")]
NECK = ["neck_yaw_joint", "neck_pitch_joint"]
ARTICULATION = LEGS + ARMS + NECK
CONTRACT = "robonex_walking.tasks.manager_based.robonex_walking.robot_contract_v3"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def functions(path, names, ns):
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    missing = set(names) - {n.name for n in nodes}
    if missing:
        raise AssertionError("%s has no %s" % (path.name, sorted(missing)))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


class Term:
    def __init__(self, names, ids, scale, offset, clip, slew=None, delay=None, stage=False):
        self._joint_names = list(names)
        self._joint_ids = list(ids)
        self._scale = scale
        self._offset = offset
        self._clip = clip
        self.cfg = types.SimpleNamespace(actuation_delay_substeps=delay)
        if slew is not None:
            self.cfg.slew_enabled, self.cfg.max_speed, self.cfg.max_accel = slew
        if stage:
            self._slew_position = torch.zeros(2, len(names))
            self._slew_velocity = torch.zeros(2, len(names))
        self.resets = 0

    def reset(self, env_ids=None):
        self.resets += 1

    def process_actions(self, actions):
        self._processed_actions = actions.clone()


class Manager:
    def __init__(self, terms):
        self.terms = dict(terms)
        self.active_terms = list(self.terms)
        self.action_term_dim = [len(t._joint_names) for t in self.terms.values()]

    def get_term(self, name):
        return self.terms[name]


def leg_term(envs=2, slew=(True, 6.0, 120.0), stage=True):
    clip = torch.tensor([[[-1.0, 1.0]] * 12] * envs)
    return Term(LEGS, range(12), torch.full((envs, 12), 0.25), torch.zeros(envs, 12), clip, slew, (0, 8), stage)


def arm_term(envs=2, slew=(True, 6.0, 120.0), stage=True, delay=(0, 8)):
    clip = torch.tensor([[[-0.5, 0.25]] * 10] * envs)
    return Term(ARMS, range(12, 22), torch.full((envs, 10), 0.25), torch.zeros(envs, 10), clip, slew, delay, stage)


class ActionBlocksTest(unittest.TestCase):
    def setUp(self):
        self.terms = load_module("action_terms_multi", TERMS)

    def test_single_leg_term_keeps_the_whole_vector(self):
        blocks = self.terms.action_blocks(Manager({"joint_pos": leg_term()}))
        self.assertEqual([(n, b) for n, _, b in blocks], [("joint_pos", slice(None))])
        actions = torch.randn(3, 12)
        self.assertTrue(torch.equal(actions[:, blocks[0][2]], actions))

    def test_manager_without_active_terms_is_the_leg_term(self):
        manager = types.SimpleNamespace(get_term=lambda name: {"joint_pos": "legs"}[name])
        self.assertEqual(self.terms.action_blocks(manager), [("joint_pos", "legs", slice(None))])

    def test_two_terms_split_twelve_then_ten(self):
        blocks = self.terms.action_blocks(Manager({"joint_pos": leg_term(), "arm_pos": arm_term()}))
        self.assertEqual([(n, b) for n, _, b in blocks], [("joint_pos", slice(0, 12)), ("arm_pos", slice(12, 22))])

    def test_legs_must_come_first(self):
        with self.assertRaises(ValueError):
            self.terms.action_blocks(Manager({"arm_pos": arm_term(), "joint_pos": leg_term()}))

    def test_term_rows_accept_scalar_vector_and_per_env_values(self):
        for scale in (0.25, torch.full((10,), 0.25), torch.full((4, 10), 0.25)):
            term = arm_term()
            term._scale = scale
            rows = self.terms.term_rows(term, "cpu")
            self.assertEqual(tuple(rows[0].shape), (1, 10))
            self.assertTrue(torch.allclose(rows[0], torch.full((1, 10), 0.25)))
            self.assertEqual(rows[2][0, 0].item(), -0.5)
            self.assertEqual(rows[3][0, 0].item(), 0.25)

    def test_term_config_fields(self):
        config = self.terms.term_config(arm_term(), "cpu")
        self.assertEqual(config["joint_order"], ARMS)
        self.assertEqual(config["action_clip"][ARMS[0]], [-0.5, 0.25])
        self.assertEqual(config["slew"], {"enabled": True, "max_speed": 6.0, "max_accel": 120.0})
        self.assertEqual(config["actuation_delay_substeps"], [0, 8])
        json.dumps(config)


def saved_arm(config):
    return {
        "joint_names": list(config["joint_order"]),
        "scale": dict(config["action_scale"]),
        "offset": dict(config["action_offset"]),
        "clip": {k: list(v) for k, v in config["action_clip"].items()},
        "slew_enabled": config["slew"]["enabled"],
        "max_speed": config["slew"]["max_speed"],
        "max_accel": config["slew"]["max_accel"],
        "actuation_delay_substeps": config["actuation_delay_substeps"],
    }


class ExtraTermIssuesTest(unittest.TestCase):
    def setUp(self):
        self.terms = load_module("action_terms_issues", TERMS)
        self.live = {"arm_pos": self.terms.term_config(arm_term(), "cpu")}

    def test_leg_only_is_silent(self):
        self.assertEqual(self.terms.extra_action_term_issues({"joint_pos": {}}, None, strict=True), [])

    def test_matching_arm_term_passes_strict(self):
        saved = {"joint_pos": {}, "arm_pos": saved_arm(self.live["arm_pos"])}
        self.assertEqual(self.terms.extra_action_term_issues(saved, self.live, strict=True), [])

    def test_changes_are_reported(self):
        saved = saved_arm(self.live["arm_pos"])
        saved["scale"][ARMS[3]] = 0.5
        saved["clip"][ARMS[1]] = [-0.5, 0.3]
        saved["max_speed"] = 3.0
        saved["actuation_delay_substeps"] = None
        issues = self.terms.extra_action_term_issues({"arm_pos": saved}, self.live)
        self.assertEqual(len(issues), 4, issues)
        self.assertTrue(any("arm_pos.scale[left_elbow_joint]" in i for i in issues))
        self.assertTrue(any("arm_pos.clip[left_shoulder_roll_joint] high" in i for i in issues))

    def test_cli_slew_and_delay_pin_are_not_mismatches(self):
        saved = saved_arm(self.live["arm_pos"])
        saved["slew_enabled"] = False
        saved["actuation_delay_substeps"] = None
        issues = self.terms.extra_action_term_issues({"arm_pos": saved}, self.live)
        self.assertEqual(len(issues), 2, issues)
        self.assertEqual(self.terms.extra_action_term_issues({"arm_pos": saved}, self.live, cli_slew=True,
                                                             delay_pinned=True), [])

    def test_term_set_differences_are_reported(self):
        saved = {"arm_pos": saved_arm(self.live["arm_pos"])}
        self.assertEqual(self.terms.extra_action_term_issues(saved, None),
                         ["action term arm_pos trained, missing in the evaluated env"])
        self.assertEqual(self.terms.extra_action_term_issues({"joint_pos": {}}, self.live),
                         ["action term arm_pos evaluated, absent in the trained params"])


class ArmCellStatsTest(unittest.TestCase):
    def setUp(self):
        self.terms = load_module("action_terms_stats", TERMS)

    def stats(self, swing=None, envs=2):
        names = ["a", "b"]
        return self.terms.ArmCellStats(
            names, torch.tensor([[0.25, 0.25]]), torch.tensor([[0.0, 0.1]]), torch.tensor([[-0.5, -0.5]]),
            torch.tensor([[0.5, 0.5]]), 14.0, torch.zeros(envs, 2), {"a": 2.0, "b": None}, swing, envs)

    def test_deviation_torque_and_clip_on_known_values(self):
        stats = self.stats()
        stats.update(torch.tensor([[1.0, 4.0], [3.0, 0.0]]), torch.tensor([[0.1, -0.2], [-0.3, 0.0]]),
                     torch.tensor([[1.0, -0.5], [-3.0, 0.5]]))
        stats.update(torch.tensor([[0.0, 0.0], [100.0, 0.0]]), torch.tensor([[0.2, 0.0], [0.0, 0.0]]),
                     torch.tensor([[0.0, 0.0], [0.0, 0.0]]))
        out = stats.summary()
        self.assertEqual(out["samples_per_env"], 2)
        self.assertAlmostEqual(out["dev_mean_rad"]["a"], (0.2 + 0.1) / 2, places=6)
        self.assertAlmostEqual(out["dev_max_rad"]["a"], 0.3, places=6)
        self.assertAlmostEqual(out["dev_mean_rad"]["b"], 0.05, places=6)
        self.assertAlmostEqual(out["torque_mean_nm"]["a"], (2.0 + 0.0) / 2)
        self.assertAlmostEqual(out["torque_max_nm"]["a"], 3.0)
        self.assertAlmostEqual(out["torque_max_over_rated"]["a"], 1.5)
        self.assertAlmostEqual(out["torque_mean_over_rated"]["a"], 0.5)
        self.assertIsNone(out["torque_max_over_rated"]["b"])
        self.assertAlmostEqual(out["clip_frac"]["a"], (0.5 + 0.5) / 2)
        self.assertAlmostEqual(out["clip_frac"]["b"], (0.5 + 0.0) / 2)
        self.assertEqual(out["clip_frac_max_joint"], "a")
        self.assertEqual(out["swing_corr"], {})
        json.dumps(out)

    def test_swing_correlation_sign(self):
        stats = self.stats({"x__y": ("a", "y")})
        for k in range(200):
            phase = 2 * math.pi * k / 40
            left = torch.tensor([math.sin(phase), 0.3 * math.sin(phase + 1.0)])
            leg = torch.tensor([-0.5 * math.sin(phase), math.sin(phase + 1.0)])
            stats.update(torch.zeros(2, 2), torch.zeros(2, 2), torch.zeros(2, 2), {"x__y": (left, leg)})
        corr = stats.summary()["swing_corr"]["x__y"]
        self.assertEqual(corr["envs"], 2)
        self.assertAlmostEqual(corr["min"], -1.0, places=6)
        self.assertAlmostEqual(corr["max"], 1.0, places=6)
        self.assertAlmostEqual(corr["mean"], 0.0, places=6)
        self.assertEqual(corr["joints"], ["a", "y"])

    def test_still_arm_has_no_correlation(self):
        stats = self.stats({"x__y": ("a", "y")})
        for k in range(10):
            stats.update(torch.zeros(2, 2), torch.zeros(2, 2), torch.zeros(2, 2),
                         {"x__y": (torch.zeros(2), torch.full((2,), float(k)))})
        self.assertEqual(stats.summary()["swing_corr"]["x__y"]["mean"], None)
        self.assertEqual(stats.summary()["swing_corr"]["x__y"]["envs"], 0)

    def test_swing_columns_pair_each_shoulder_with_the_other_hip(self):
        self.assertEqual(self.terms.swing_columns(ARTICULATION), {
            "left_shoulder_pitch__right_hip_pitch": ("left_shoulder_pitch_joint", "right_hip_pitch_joint"),
            "right_shoulder_pitch__left_hip_pitch": ("right_shoulder_pitch_joint", "left_hip_pitch_joint"),
        })
        self.assertEqual(self.terms.swing_columns(LEGS), {})


class Robot:
    def __init__(self, envs=2):
        self.joint_names = list(ARTICULATION)
        self.num_joints = len(ARTICULATION)
        self.data = types.SimpleNamespace(
            joint_pos=torch.zeros(envs, self.num_joints), applied_torque=torch.zeros(envs, self.num_joints),
            default_joint_pos=torch.zeros(envs, self.num_joints))


class EvalArmSectionTest(unittest.TestCase):
    def setUp(self):
        terms = load_module("action_terms_eval", TERMS)
        ns = {"torch": torch, "ArmCellStats": terms.ArmCellStats, "swing_columns": terms.swing_columns,
              "term_rows": terms.term_rows}
        self.ns = functions(EVAL, {"arm_cell_setup", "new_arm_stats", "update_arm_stats", "print_arm_row"}, ns)
        fake = types.ModuleType(CONTRACT)
        fake.ARM_RATED_TORQUE = {name: 6.0 if "pitch" in name else 3.6 for name in ARMS}
        parts = CONTRACT.split(".")
        self.parents = {}
        for k in range(1, len(parts)):
            package = types.ModuleType(".".join(parts[:k]))
            package.__path__ = []
            self.parents[package.__name__] = package
        self.modules = {**self.parents, CONTRACT: fake}

    def test_cell_section_and_print(self):
        robot = Robot()
        with mock.patch.dict(sys.modules, self.modules):
            setup = self.ns["arm_cell_setup"]("arm_pos", arm_term(), slice(12, 22), robot, LEGS, "cpu")
        self.assertEqual(setup["ids"], list(range(12, 22)))
        self.assertEqual(setup["swing"], {"left_shoulder_pitch__right_hip_pitch": (12, 3),
                                          "right_shoulder_pitch__left_hip_pitch": (17, 2)})
        stats = self.ns["new_arm_stats"](setup, 14.0, 2, "cpu")
        actions = torch.zeros(2, 22)
        actions[:, :12] = 50.0
        for k in range(20):
            value = math.sin(2 * math.pi * k / 10)
            robot.data.joint_pos[:, 12] = 0.4 * value
            robot.data.joint_pos[:, 3] = -0.2 * value
            robot.data.joint_pos[:, 17] = -0.4 * value
            robot.data.joint_pos[:, 2] = 0.2 * value
            robot.data.applied_torque[:, 12] = 3.0
            actions[:, 12] = 4.0
            self.ns["update_arm_stats"](stats, setup, actions, robot)
        out = stats.summary()
        self.assertAlmostEqual(out["dev_max_rad"]["left_shoulder_pitch_joint"], 0.4 * math.sin(2 * math.pi * 3 / 10),
                               places=5)
        self.assertAlmostEqual(out["torque_max_over_rated"]["left_shoulder_pitch_joint"], 0.5)
        self.assertEqual(out["clip_frac"]["left_shoulder_pitch_joint"], 1.0)
        self.assertEqual(out["clip_frac"]["left_shoulder_roll_joint"], 0.0)
        for corr in out["swing_corr"].values():
            self.assertAlmostEqual(corr["mean"], -1.0, places=6)
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            self.ns["print_arm_row"]("fwd_max", out)
        self.assertIn("ARMS fwd_max", text.getvalue())
        self.assertIn("left_shoulder_pitch__right_hip_pitch -1.00", text.getvalue())

    def test_missing_contract_gives_no_rating(self):
        with mock.patch.dict(sys.modules, {**self.parents, CONTRACT: None}):
            setup = self.ns["arm_cell_setup"]("arm_pos", arm_term(), slice(12, 22), Robot(), LEGS, "cpu")
        self.assertEqual(set(setup["rated"].values()), {None})

    def test_main_feeds_only_the_leg_block_to_the_leg_metrics(self):
        main = next(n for n in ast.parse(EVAL.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "main")
        source = ast.unparse(main)
        self.assertIn("pre = torch.clamp(actions[:, leg_slice], -agent_cfg.clip_actions, agent_cfg.clip_actions)",
                      source)
        self.assertNotIn("torch.clamp(actions, -agent_cfg.clip_actions", source)
        self.assertIn("applied['extra_action_terms'] = {arm_name: term_config(arm_term, unwrapped.device)}", source)
        self.assertIn("row['arms'] = {'term': arm_setup['name'], **arm_stats.summary()}", source)


class EvalTrainingConfigTest(unittest.TestCase):
    NAMES = {"_scalar_param", "_diff_config", "_json_safe", "_differs", "_check_action_path", "check_training_config"}

    def setUp(self):
        terms = load_module("action_terms_cfg", TERMS)
        tree = ast.parse(EVAL.read_text())
        nodes = [n for n in tree.body if getattr(n, "name", None) in self.NAMES
                 or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in ("_MISSING", "_SKIP"))]
        ns = {"pathlib": pathlib, "extra_action_term_issues": terms.extra_action_term_issues}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "eval_commands", "exec"), ns)
        self.check = ns["check_training_config"]
        self.config = terms.term_config(arm_term(), "cpu")
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        (self.run / "params").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, arm):
        actions = {"joint_pos": {"scale": {"a": 0.25}, "offset": {"a": 0.0}}}
        if arm is not None:
            actions["arm_pos"] = arm
        (self.run / "params/env.yaml").write_text(yaml.safe_dump({"actions": actions}))

    def applied(self, extra):
        out = {"action_scale": {"a": 0.25}, "action_offset": {"a": 0.0}, "deploy_effects": {}}
        if extra is not None:
            out["extra_action_terms"] = {"arm_pos": extra}
        return out

    def test_leg_only_run_reports_nothing_new(self):
        self.write(None)
        self.assertEqual(self.check(self.run / "model.pt", self.applied(None)), [])

    def test_matching_arm_term_reports_nothing(self):
        self.write(saved_arm(self.config))
        self.assertEqual(self.check(self.run / "model.pt", self.applied(self.config)), [])

    def test_changed_arm_scale_is_a_mismatch(self):
        arm = saved_arm(self.config)
        arm["scale"][ARMS[0]] = 0.3
        self.write(arm)
        issues = self.check(self.run / "model.pt", self.applied(self.config))
        self.assertEqual(issues, ["arm_pos.scale[left_shoulder_pitch_joint] trained 0.300000000, evaluating 0.250000000"])

    def test_eval_passes_the_cli_slew_and_delay_pin(self):
        arm = saved_arm(self.config)
        arm["slew_enabled"] = False
        arm["actuation_delay_substeps"] = [1, 1]
        self.write(arm)
        applied = self.applied(self.config)
        self.assertEqual(len(self.check(self.run / "model.pt", applied)), 2)
        applied["deploy_effects"] = {"slew_limit": True, "actuation_delay": {"source": "pin", "substeps": [0, 8]}}
        self.assertEqual(self.check(self.run / "model.pt", applied), [])

    def test_arms_checkpoint_on_a_legs_env_is_a_mismatch(self):
        self.write(saved_arm(self.config))
        self.assertEqual(self.check(self.run / "model.pt", self.applied(None)),
                         ["action term arm_pos trained, missing in the evaluated env"])


class Unwrapped:
    def __init__(self, manager, envs=2):
        self.action_manager = manager
        self.step_dt = 0.02
        default = torch.zeros(envs, len(ARTICULATION))
        self.scene = {"robot": types.SimpleNamespace(data=types.SimpleNamespace(default_joint_pos=default))}


class DeployEffectsMultiTermTest(unittest.TestCase):
    def setUp(self):
        self.effects = load_module("deploy_effects_multi_term", EFFECTS)

    def test_slew_limiter_enables_every_disabled_stage(self):
        legs, arms = leg_term(slew=(False, 6.0, 120.0)), arm_term(slew=(False, 6.0, 120.0))
        state = self.effects.install_slew_limiter(Unwrapped(Manager({"joint_pos": legs, "arm_pos": arms})))
        self.assertEqual(sorted(state), ["arm_pos", "joint_pos"])
        self.assertTrue(legs.cfg.slew_enabled and arms.cfg.slew_enabled)
        self.assertEqual((legs.resets, arms.resets), (1, 1))

    def test_single_term_return_is_unchanged(self):
        legs = leg_term(slew=(False, 6.0, 120.0))
        state = self.effects.install_slew_limiter(Unwrapped(Manager({"joint_pos": legs})))
        self.assertEqual(sorted(state), ["position", "velocity"])

    def test_wraps_a_term_without_a_stage(self):
        legs, arms = leg_term(slew=(False, 6.0, 120.0)), arm_term(slew=None, stage=False)
        unwrapped = Unwrapped(Manager({"joint_pos": legs, "arm_pos": arms}))
        state = self.effects.install_slew_limiter(unwrapped)
        arms.process_actions(torch.ones(2, 10))
        self.assertTrue(torch.allclose(arms._processed_actions, torch.full((2, 10), 120.0 * 0.02 * 0.02)))
        self.assertTrue(torch.equal(state["arm_pos"]["position"], arms._processed_actions))

    def test_an_enabled_arm_stage_refuses_before_changing_anything(self):
        legs, arms = leg_term(slew=(False, 6.0, 120.0)), arm_term(slew=(True, 6.0, 120.0))
        with self.assertRaisesRegex(ValueError, "'arm_pos' already applies"):
            self.effects.install_slew_limiter(Unwrapped(Manager({"joint_pos": legs, "arm_pos": arms})))
        self.assertFalse(legs.cfg.slew_enabled)
        self.assertEqual(legs.resets, 0)

    def test_other_arm_limits_refuse(self):
        legs, arms = leg_term(slew=(False, 6.0, 120.0)), arm_term(slew=(False, 3.0, 120.0))
        with self.assertRaisesRegex(ValueError, "action term arm_pos's slew stage has different limits"):
            self.effects.install_slew_limiter(Unwrapped(Manager({"joint_pos": legs, "arm_pos": arms})))

    def cfg(self, legs, arms="absent"):
        actions = types.SimpleNamespace(joint_pos=types.SimpleNamespace(actuation_delay_substeps=legs))
        if arms != "absent":
            actions.arm_pos = types.SimpleNamespace(actuation_delay_substeps=arms)
        return types.SimpleNamespace(actions=actions, decimation=8, sim=types.SimpleNamespace(dt=0.0025))

    def test_actuation_delay_pin_covers_the_arm_term(self):
        cfg = self.cfg((0, 8), (0, 8))
        out = self.effects.apply_actuation_delay(cfg, (2, 2))
        self.assertEqual(cfg.actions.arm_pos.actuation_delay_substeps, (2, 2))
        self.assertEqual(out, {"source": "pin", "substeps": [2, 2], "physics_dt": 0.0025, "terms": {"arm_pos": [2, 2]}})
        out = self.effects.apply_actuation_delay(cfg, (0, 0))
        self.assertIsNone(cfg.actions.arm_pos.actuation_delay_substeps)
        self.assertEqual(out["terms"], {"arm_pos": None})

    def test_actuation_delay_leg_only_output_is_unchanged(self):
        self.assertEqual(self.effects.apply_actuation_delay(self.cfg([0, 8])),
                         {"source": "training", "substeps": [0, 8], "physics_dt": 0.0025})

    def test_action_term_set_problem(self):
        problem = self.effects.action_term_set_problem
        self.assertIsNone(problem({"joint_pos": {}}, ["joint_pos"]))
        self.assertIsNone(problem({"joint_pos": {}, "arm_pos": {}}, ["arm_pos", "joint_pos"]))
        self.assertIsNone(problem(None, ["joint_pos"]))
        self.assertIsNone(problem({"joint_pos": {}}, None))
        self.assertIn("trained ['arm_pos', 'joint_pos'], task builds ['joint_pos']",
                      problem({"joint_pos": {}, "arm_pos": {}}, ["joint_pos"]))

    def identity(self, saved_terms, live_terms):
        usd = "/x/robonex-description/ver3/isaac/full/closed_loop_mesh/robonex_ver3_full_closed_loop_mesh.usd"
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "params").mkdir()
            (run / "params/env.yaml").write_text(yaml.safe_dump({
                "scene": {"robot": {"spawn": {"usd_path": usd}}},
                "actions": {name: {"joint_names": names} for name, names in saved_terms.items()}}))
            actions = types.SimpleNamespace(**{name: types.SimpleNamespace(joint_names=tuple(names))
                                               for name, names in live_terms.items()})
            cfg = types.SimpleNamespace(
                scene=types.SimpleNamespace(robot=types.SimpleNamespace(spawn=types.SimpleNamespace(usd_path=usd))),
                actions=actions)
            with contextlib.redirect_stdout(io.StringIO()):
                return self.effects.check_robot_identity(cfg, cfg, str(run / "model_1.pt"))

    def test_identity_accepts_the_same_term_set(self):
        self.assertEqual(self.identity({"joint_pos": LEGS, "arm_pos": ARMS},
                                       {"joint_pos": LEGS, "arm_pos": ARMS})["robot_identity"], ["ver3", "full"])
        self.assertEqual(self.identity({"joint_pos": LEGS}, {"joint_pos": LEGS})["robot_identity"], ["ver3", "full"])

    def test_identity_refuses_a_legs_checkpoint_on_the_arms_task(self):
        with self.assertRaisesRegex(SystemExit, "action terms trained \\['joint_pos'\\], task builds"):
            self.identity({"joint_pos": LEGS}, {"joint_pos": LEGS, "arm_pos": ARMS})
        with self.assertRaisesRegex(SystemExit, "action terms trained \\['arm_pos', 'joint_pos'\\]"):
            self.identity({"joint_pos": LEGS, "arm_pos": ARMS}, {"joint_pos": LEGS})


class TraceMultiTermTest(unittest.TestCase):
    def setUp(self):
        terms = load_module("action_terms_trace", TERMS)
        ns = {"torch": torch, "os": os, "term_rows": terms.term_rows}
        self.ns = functions(TRACE, {"upper_trace_header", "upper_trace_joints", "extra_action_columns",
                                    "extra_action_values"}, ns)

    def test_leg_only_header_is_unchanged(self):
        header = self.ns["upper_trace_header"](["neck_yaw_joint", "left_elbow_joint"])
        self.assertEqual(header, ["t_s", "step", "neck_yaw.pos", "neck_yaw.vel", "neck_yaw.target", "neck_yaw.torque",
                                  "left_elbow.pos", "left_elbow.vel", "left_elbow.target", "left_elbow.torque"])

    def test_arm_joints_get_raw_action_and_clip_excess(self):
        upper = self.ns["upper_trace_joints"](ARTICULATION, LEGS, ARTICULATION)
        self.assertEqual(upper, ARMS + NECK)
        columns = self.ns["extra_action_columns"](upper, [("arm_pos", arm_term(), slice(12, 22))], "cpu")
        self.assertEqual(sorted(columns), sorted(ARMS))
        header = self.ns["upper_trace_header"](upper, columns)
        self.assertEqual(len(header), 2 + 4 * len(upper) + 2 * len(ARMS))
        self.assertEqual(header[2:8], ["left_shoulder_pitch.pos", "left_shoulder_pitch.vel", "left_shoulder_pitch.target",
                                       "left_shoulder_pitch.torque", "left_shoulder_pitch.raw_action",
                                       "left_shoulder_pitch.clip_excess"])
        self.assertEqual(header[-4:], ["neck_pitch.pos", "neck_pitch.vel", "neck_pitch.target", "neck_pitch.torque"])
        raw = torch.zeros(22)
        raw[12], raw[13], raw[14] = 2.0, -100.0, 0.4
        values = self.ns["extra_action_values"]
        self.assertEqual(values(columns[ARMS[0]], raw, 14.0), [2.0, 0.25])
        self.assertEqual(values(columns[ARMS[1]], raw, 14.0), [-100.0, -3.0])
        self.assertEqual(values(columns[ARMS[2]], raw, 14.0), [0.4, 0.0])

    def test_main_reads_the_leg_block_for_the_leg_columns(self):
        source = TRACE.read_text()
        self.assertIn("raw = raw_all[leg_slice]", source)
        self.assertIn("writer.writerow(upper_trace_header(upper_names, extra_columns))", source)


class TrainJointOrderMultiTermTest(unittest.TestCase):
    def setUp(self):
        self.ns = functions(TRAIN, {"joint_order_record"}, {})

    def record(self, terms):
        return self.ns["joint_order_record"]("RoboNex-Ver3-Locomotion-v1", "/x.usd", LEGS, ARTICULATION, ["base"], terms)

    def test_single_term_record_is_unchanged(self):
        record = self.record([("joint_pos", LEGS)])
        self.assertEqual(set(record), {"task", "usd_path", "action_joint_names", "articulation_joint_names", "body_names"})
        self.assertEqual(record, self.ns["joint_order_record"]("RoboNex-Ver3-Locomotion-v1", "/x.usd", LEGS,
                                                              ARTICULATION, ["base"]))

    def test_two_terms_record_the_full_action_order(self):
        record = self.record([("joint_pos", tuple(LEGS)), ("arm_pos", tuple(ARMS))])
        self.assertEqual(record["action_joint_names"], LEGS)
        self.assertEqual(record["policy_action_joint_names"], LEGS + ARMS)
        self.assertEqual(record["action_terms"], [{"name": "joint_pos", "joint_names": LEGS},
                                                  {"name": "arm_pos", "joint_names": ARMS}])
        json.dumps(record)

    def test_first_term_must_be_the_legs(self):
        with self.assertRaises(ValueError):
            self.record([("arm_pos", ARMS), ("joint_pos", LEGS)])

    def test_train_passes_every_term(self):
        source = TRAIN.read_text()
        self.assertIn("for name in env.unwrapped.action_manager.active_terms],", source)


if __name__ == "__main__":
    unittest.main()
