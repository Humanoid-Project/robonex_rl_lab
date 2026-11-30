import ast
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "source/robonex_walking/robonex_walking/tasks/manager_based/robonex_walking"
TERRAIN = TASK / "mdp/terrain.py"
REWARDS = TASK / "mdp/rewards.py"
OBSERVATIONS = TASK / "mdp/observations.py"
WALK_METRICS = TASK / "mdp/walk_metrics.py"
FLAT_CFG = TASK / "robonex_walking_v2_env_cfg.py"
ROUGH_CFG = TASK / "robonex_walking_v3_rough_env_cfg.py"
INIT = TASK / "__init__.py"
HELPER = Path(__file__).resolve().parent / "_cfg_stub_build_rough.py"
GOLDEN = Path(__file__).resolve().parent / "golden/v2_edu_cfg.json"
ISAACLAB = Path.home() / "IsaacLab/source/isaaclab"
DESC = Path(os.environ.get("ROBONEX_DESCRIPTION_ROOT", ROOT.parent / "robonex-description"))
HAS_BUILD = ((ISAACLAB / "isaaclab/utils/dict.py").exists() and (DESC / "ver3/ver3_constants.json").exists()
             and importlib.util.find_spec("robonex_common") is not None)

SOLE_CORNERS = [[-0.0591, -0.0588, -0.0654], [-0.0591, 0.0588, -0.0654],
                [0.1441, -0.0588, -0.0654], [0.1441, 0.0588, -0.0654]]
TARGET_HEIGHT = 0.93991
FALL_HEIGHT = 0.528
TAN15 = math.tan(math.radians(15.0))
N = 64
CHANGED_TERMS = ("flat_orientation_l2_bounded", "base_height_l2_bounded", "lin_vel_z_l2_bounded",
                 "feet_clearance_clock_l2")
SKIP_NODES = {"random_uniform_scaled_terrain", "HfRandomUniformScaledTerrainCfg"}


def quat_apply_inverse(quat, vec):
    xyz = quat[:, 1:]
    t = xyz.cross(vec, dim=-1) * 2
    return vec - quat[:, 0:1] * t + xyz.cross(t, dim=-1)


def _entity(name="robot", body_ids=None):
    return types.SimpleNamespace(name=name, body_ids=body_ids)


def _namespace():
    return {"torch": torch, "math": math, "ManagerBasedRLEnv": object, "Articulation": object,
            "SceneEntityCfg": lambda name, **k: _entity(name), "quat_apply_inverse": quat_apply_inverse,
            "RayCaster": types.SimpleNamespace(meshes={}), "raycast_mesh": None}


def _exec(path, names, ns):
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if getattr(n, "name", None) in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def _rewards():
    ns = _exec(OBSERVATIONS, {"gait_clock_phase"}, _namespace())
    return _exec(REWARDS, {"_bounded_square", "_saturate", "_quat_apply", *CHANGED_TERMS}, ns)


def _terrain():
    old = _rewards()
    ns = _namespace()
    for name in ("_bounded_square", "_saturate", "_quat_apply", "gait_clock_phase"):
        ns[name] = old[name]
    tree = ast.parse(TERRAIN.read_text())
    nodes = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom, ast.If))
             and getattr(n, "name", None) not in SKIP_NODES]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(TERRAIN), "exec"), ns)
    return ns


def _plane(slope_x=0.0, slope_y=0.0, calls=None, offset=0.0):
    def ground_z(env, xy):
        if calls is not None:
            calls.append(tuple(xy.shape))
        return slope_x * xy[..., 0] + slope_y * xy[..., 1] + offset
    return ground_z


def _step(edge_x, height):
    def ground_z(env, xy):
        return torch.where(xy[..., 0] > edge_x, torch.full_like(xy[..., 0], height), torch.zeros_like(xy[..., 0]))
    return ground_z


def _random_quat(n, gen, tilt=0.4):
    axis = torch.nn.functional.normalize(torch.randn(n, 3, generator=gen), dim=1)
    angle = (torch.rand(n, 1, generator=gen) * 2 - 1) * tilt
    yaw = (torch.rand(n, 1, generator=gen) * 2 - 1) * math.pi
    q_tilt = torch.cat([torch.cos(angle / 2), axis * torch.sin(angle / 2)], dim=1)
    q_yaw = torch.cat([torch.cos(yaw / 2), torch.zeros(n, 2), torch.sin(yaw / 2)], dim=1)
    w1, v1 = q_yaw[:, :1], q_yaw[:, 1:]
    w2, v2 = q_tilt[:, :1], q_tilt[:, 1:]
    return torch.cat([w1 * w2 - (v1 * v2).sum(1, keepdim=True), w1 * v2 + w2 * v1 + v1.cross(v2, dim=1)], dim=1)


def _pitch_yaw_quat(pitch, yaw=0.0, roll=0.0, n=1):
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    q = [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
         cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]
    return torch.tensor([q] * n)


class _Scene(dict):
    pass


class _Env:
    def __init__(self, n=N, seed=0):
        gen = torch.Generator().manual_seed(seed)
        self.num_envs = n
        self.device = "cpu"
        self.common_step_counter = 7
        self.step_dt = 0.02
        self.max_episode_length_s = 20.0
        self.episode_length_buf = torch.randint(0, 1000, (n,), generator=gen)
        self._gait_clock_offset = torch.rand(n, generator=gen)
        quat = _random_quat(n, gen)
        feet_quat = torch.stack([_random_quat(n, gen, 0.3), _random_quat(n, gen, 0.3)], dim=1)
        pos = torch.randn(n, 3, generator=gen)
        pos[:, 2] = 0.9 + 0.1 * torch.randn(n, generator=gen)
        feet = pos.unsqueeze(1) + 0.1 * torch.randn(n, 2, 3, generator=gen)
        feet[:, :, 2] = 0.05 + 0.05 * torch.rand(n, 2, generator=gen)
        self.data = types.SimpleNamespace(
            root_pos_w=pos, root_quat_w=quat, root_lin_vel_w=0.5 * torch.randn(n, 3, generator=gen),
            body_pos_w=feet, body_quat_w=feet_quat)
        self.refresh()
        self.scene = _Scene(robot=types.SimpleNamespace(data=self.data))
        self.scene.env_origins = torch.zeros(n, 3)
        self.command = 0.3 * torch.randn(n, 3, generator=gen)
        self.command_manager = types.SimpleNamespace(get_command=lambda name: self.command)

    def refresh(self):
        q = self.data.root_quat_w
        self.data.root_lin_vel_b = quat_apply_inverse(q, self.data.root_lin_vel_w)
        self.data.projected_gravity_b = quat_apply_inverse(q, torch.tensor([[0.0, 0.0, -1.0]]).expand(q.shape[0], 3))
        if hasattr(self, "_terrain_base_ground"):
            del self._terrain_base_ground


def _clearance_params():
    return {"target_height": 0.053, "asset_cfg": _entity(body_ids=[0, 1]), "period": 0.8, "offset": [0.0, 0.5],
            "sole_corners": SOLE_CORNERS, "stance_fraction": 0.625, "command_name": "base_velocity"}


def test_new_terms_keep_the_parameter_names_and_defaults_of_the_flat_terms():
    old, new = _rewards(), _terrain()
    for name in CHANGED_TERMS:
        assert list(inspect.signature(new[name]).parameters) == list(inspect.signature(old[name]).parameters)
        defaults = {k: p.default for k, p in inspect.signature(old[name]).parameters.items() if k != "asset_cfg"}
        assert defaults == {k: p.default for k, p in inspect.signature(new[name]).parameters.items() if k != "asset_cfg"}
    assert list(inspect.signature(new["root_height_below_minimum"]).parameters) == ["env", "minimum_height", "asset_cfg"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_flat_ground_gives_the_flat_values(seed):
    old, new = _rewards(), _terrain()
    new["ground_z"] = _plane()
    env = _Env(seed=seed)
    for name, kwargs in (("flat_orientation_l2_bounded", {}), ("lin_vel_z_l2_bounded", {}),
                         ("base_height_l2_bounded", {"target_height": TARGET_HEIGHT}),
                         ("feet_clearance_clock_l2", _clearance_params())):
        torch.testing.assert_close(new[name](env, **kwargs), old[name](env, **kwargs), msg=name)
        assert old[name](env, **kwargs).abs().sum() > 0
    for height in (0.5, 0.9):
        env.data.root_pos_w[:, 2] = height + 0.1 * torch.randn(N)
        env.refresh()
        torch.testing.assert_close(new["root_height_below_minimum"](env, FALL_HEIGHT),
                                   env.data.root_pos_w[:, 2] < FALL_HEIGHT)


def test_clearance_follows_the_randomized_gait_clock():
    old, new = _rewards(), _terrain()
    new["ground_z"] = _plane()
    env = _Env()
    base = new["feet_clearance_clock_l2"](env, **_clearance_params())
    env._gait_clock_offset = (env._gait_clock_offset + 0.3) % 1.0
    shifted = new["feet_clearance_clock_l2"](env, **_clearance_params())
    torch.testing.assert_close(shifted, old["feet_clearance_clock_l2"](env, **_clearance_params()))
    assert not torch.allclose(base, shifted)


def test_a_raised_flat_tile_is_measured_from_its_own_surface():
    old, new = _rewards(), _terrain()
    env = _Env()
    env.scene.env_origins[:, 2] = 0.3
    env.data.root_pos_w[:, 2] += 0.3
    env.data.body_pos_w[:, :, 2] += 0.3
    env.refresh()
    new["ground_z"] = _plane(offset=0.3)
    params = _clearance_params()
    torch.testing.assert_close(new["feet_clearance_clock_l2"](env, **params), old["feet_clearance_clock_l2"](env, **params))
    env.scene.env_origins[:, 2] = 0.0
    torch.testing.assert_close(new["base_height_l2_bounded"](env, TARGET_HEIGHT),
                               old["base_height_l2_bounded"](_shifted(env, -0.3), TARGET_HEIGHT))


def _shifted(env, dz):
    clone = _Env(n=env.num_envs)
    clone.data.root_pos_w = env.data.root_pos_w.clone()
    clone.data.root_pos_w[:, 2] += dz
    return clone


def test_the_base_stencil_is_cast_once_per_step():
    new = _terrain()
    calls = []
    new["ground_z"] = _plane(TAN15, 0.0, calls)
    env = _Env()
    new["base_height_l2_bounded"](env, TARGET_HEIGHT)
    new["lin_vel_z_l2_bounded"](env)
    new["flat_orientation_l2_bounded"](env)
    new["root_height_below_minimum"](env, FALL_HEIGHT)
    assert calls == [(N, 5, 2)]
    env.common_step_counter += 1
    new["base_height_l2_bounded"](env, TARGET_HEIGHT)
    assert len(calls) == 2


def test_stencil_ground_and_gradient_on_a_plane():
    new = _terrain()
    new["ground_z"] = _plane(TAN15, -0.1)
    env = _Env()
    ground, grad = new["_base_ground"](env, env.scene["robot"])
    torch.testing.assert_close(ground, TAN15 * env.data.root_pos_w[:, 0] - 0.1 * env.data.root_pos_w[:, 1])
    torch.testing.assert_close(grad, torch.tensor([[TAN15, -0.1]]).expand(N, 2))


def test_the_base_ground_on_a_step_is_the_stencil_mean():
    new = _terrain()
    new["ground_z"] = _step(0.1, 0.05)
    env = _Env(n=3)
    env.data.root_pos_w[:, :2] = torch.tensor([[0.0, 0.0], [0.2, 0.0], [-0.1, 0.0]])
    ground, grad = new["_base_ground"](env, env.scene["robot"])
    torch.testing.assert_close(ground, torch.tensor([0.01, 0.04, 0.0]))
    torch.testing.assert_close(grad[:, 0], torch.tensor([0.05, 0.05, 0.0]) / 0.3)


def test_standing_on_a_15_degree_plane_at_nominal_height():
    new = _terrain()
    new["ground_z"] = _plane(TAN15)
    env = _Env()
    env.data.root_quat_w = _pitch_yaw_quat(0.0, n=N)
    env.data.root_lin_vel_w.zero_()
    env.data.root_pos_w[:, 0] = torch.linspace(-4.0, 4.0, N)
    env.data.root_pos_w[:, 2] = TAN15 * env.data.root_pos_w[:, 0] + TARGET_HEIGHT
    env.refresh()
    torch.testing.assert_close(new["base_height_l2_bounded"](env, TARGET_HEIGHT), torch.zeros(N))
    assert not new["root_height_below_minimum"](env, FALL_HEIGHT).any()
    env.data.root_pos_w[:, 2] = TAN15 * env.data.root_pos_w[:, 0] + 0.4
    env.refresh()
    assert new["root_height_below_minimum"](env, FALL_HEIGHT).all()


def test_climbing_along_the_slope_is_not_vertical_velocity():
    old, new = _rewards(), _terrain()
    new["ground_z"] = _plane(TAN15)
    env = _Env()
    env.data.root_quat_w = _pitch_yaw_quat(0.0, n=N)
    env.data.root_lin_vel_w[:] = torch.tensor([0.5, 0.0, 0.5 * TAN15])
    env.refresh()
    torch.testing.assert_close(new["lin_vel_z_l2_bounded"](env), torch.zeros(N))
    assert (old["lin_vel_z_l2_bounded"](env) > 0.3).all()
    env.data.root_lin_vel_w[:] = torch.tensor([0.5, 0.0, 0.5 * TAN15 + 0.2])
    env.refresh()
    assert (new["lin_vel_z_l2_bounded"](env) > 0.5).all()


def _orientation(new, pitch_deg, yaw=0.0, roll_deg=0.0):
    env = _Env(n=1)
    env.data.root_quat_w = _pitch_yaw_quat(math.radians(pitch_deg), yaw, math.radians(roll_deg))
    env.refresh()
    return float(new["flat_orientation_l2_bounded"](env)[0])


def test_pitch_band_frees_the_uphill_forward_lean_only():
    flat, new = _terrain(), _terrain()
    flat["ground_z"] = _plane()
    new["ground_z"] = _plane(TAN15)
    assert _orientation(new, 10.0) == pytest.approx(0.0, abs=1e-6)
    assert _orientation(new, 15.0) == pytest.approx(0.0, abs=1e-6)
    excess = math.sin(math.radians(20.0)) - math.sin(math.radians(15.0))
    assert _orientation(new, 20.0) == pytest.approx(1.0 - math.exp(-excess**2 / 0.04), abs=1e-5)
    assert _orientation(new, -10.0) == pytest.approx(_orientation(flat, -10.0), abs=1e-6)
    assert _orientation(new, -10.0) > 0.5
    assert _orientation(new, 10.0, yaw=math.pi) == pytest.approx(_orientation(flat, 10.0), abs=1e-6)
    assert _orientation(new, -10.0, yaw=math.pi) == pytest.approx(0.0, abs=1e-6)
    assert _orientation(new, 10.0, roll_deg=8.0) > 0.3
    assert _orientation(new, 0.0, yaw=math.pi / 2) == pytest.approx(0.0, abs=1e-6)


def test_clearance_uses_the_corner_over_the_highest_ground():
    old, new = _rewards(), _terrain()
    new["ground_z"] = _plane(TAN15)
    env = _Env()
    env.data.body_quat_w = _pitch_yaw_quat(0.0, n=2 * N).view(N, 2, 4)
    env.data.body_pos_w[:, 1, 0] = env.data.body_pos_w[:, 0, 0]
    env.data.body_pos_w[:, :, 2] = TAN15 * env.data.body_pos_w[:, :, 0] + 0.03 + 0.08 * torch.rand(N, 2)
    params = _clearance_params()
    env.scene.env_origins[:, 2] = TAN15 * (env.data.body_pos_w[:, 0, 0] + 0.1441)
    expected = old["feet_clearance_clock_l2"](env, **params)
    torch.testing.assert_close(new["feet_clearance_clock_l2"](env, **params), expected)
    env.scene.env_origins[:, 2] = TAN15 * env.data.body_pos_w[:, 0, 0]
    assert not torch.allclose(old["feet_clearance_clock_l2"](env, **params), expected)


def test_clearance_over_a_step_edge_reads_the_upper_tread():
    new = _terrain()
    new["ground_z"] = _step(0.1, 0.05)
    env = _Env(n=1)
    quat = _pitch_yaw_quat(0.0, n=2).view(1, 2, 4)
    pos = torch.tensor([[[0.0, 0.0, 0.0654 + 0.08], [-1.0, 0.0, 0.0654 + 0.08]]])
    clearance = new["sole_clearance"](env, pos, quat, SOLE_CORNERS)
    torch.testing.assert_close(clearance, torch.tensor([[0.03, 0.08]]))


def test_ground_z_casts_down_and_falls_back_to_the_origin_on_a_miss():
    new = _terrain()
    seen = {}

    def raycast(starts, directions, mesh):
        seen["starts"], seen["directions"], seen["mesh"] = starts, directions, mesh
        hits = starts.clone()
        hits[:, 2] = 0.2 * starts[:, 0]
        hits[starts[:, 1] > 1.0] = float("inf")
        return hits, None, None, None

    new["raycast_mesh"] = raycast
    new["RayCaster"].meshes["/World/ground"] = "mesh"
    env = _Env(n=3)
    env.scene["ground_probe"] = types.SimpleNamespace(cfg=types.SimpleNamespace(mesh_prim_paths=["/World/ground"]))
    env.scene.env_origins = torch.tensor([[0.0, 0.0, 0.1], [0.0, 0.0, 0.2], [0.0, 0.0, 0.3]])
    xy = torch.tensor([[[1.0, 0.0], [2.0, 0.0]], [[3.0, 2.0], [4.0, 0.0]], [[5.0, 0.0], [6.0, 5.0]]])
    z = new["ground_z"](env, xy)
    torch.testing.assert_close(z, torch.tensor([[0.2, 0.4], [0.2, 0.8], [1.0, 0.3]]))
    assert seen["mesh"] == "mesh"
    assert (seen["starts"][:, 2] == new["RAY_START_Z"]).all()
    torch.testing.assert_close(seen["directions"], torch.tensor([[0.0, 0.0, -1.0]]).expand(6, 3))
    z4 = new["ground_z"](env, torch.zeros(3, 2, 4, 2))
    assert z4.shape == (3, 2, 4)


def test_ground_probe_detection():
    new = _terrain()
    env = _Env(n=1)
    env.scene.sensors = {"contact_forces": object()}
    assert not new["has_ground_probe"](env)
    env.scene.sensors["ground_probe"] = object()
    assert new["has_ground_probe"](env)
    assert not new["has_ground_probe"](types.SimpleNamespace())


@pytest.mark.parametrize("difficulty, expected", [(0.0, (0.0, 0.0)), (1.0, (-0.03, 0.03)), (0.5, (-0.015, 0.015)),
                                                  (0.0995, (-0.002, 0.002))])
def test_noise_range_scales_with_difficulty(difficulty, expected):
    new = _terrain()
    low, high = new["scaled_noise_range"](difficulty, (0.0, 0.03), 0.001)
    assert (low, high) == pytest.approx(expected, abs=1e-12)


PROPORTIONS = {"flat": 0.15, "rough": 0.25, "slope_up": 0.15, "slope_down": 0.15, "stairs_up": 0.15,
               "stairs_down": 0.15}


def _generator(cols=20, rows=10):
    subs = {name: types.SimpleNamespace(proportion=p) for name, p in PROPORTIONS.items()}
    return types.SimpleNamespace(num_cols=cols, num_rows=rows, sub_terrains=subs)


def _isaac_columns(generator):
    import numpy as np
    proportions = np.array([s.proportion for s in generator.sub_terrains.values()])
    proportions /= proportions.sum()
    names = list(generator.sub_terrains)
    return [names[np.min(np.where(i / generator.num_cols + 0.001 < np.cumsum(proportions))[0])]
            for i in range(generator.num_cols)]


def test_column_split_matches_the_isaac_generator_rule():
    new = _terrain()
    for cols in (10, 20, 40):
        assert new["column_sub_terrains"](_generator(cols)) == _isaac_columns(_generator(cols))
    names = new["column_sub_terrains"](_generator())
    assert [names.count(k) for k in PROPORTIONS] == [3, 5, 3, 3, 3, 3]


class _Terrain:
    def __init__(self, n, rows=10, cols=20):
        self.cfg = types.SimpleNamespace(terrain_generator=_generator(cols, rows))
        self.terrain_types = torch.div(torch.arange(n) * cols, n, rounding_mode="floor").long()
        self.terrain_levels = torch.full((n,), 3)
        self.max_terrain_level = rows
        self.updates = []

    def update_env_origins(self, env_ids, move_up, move_down):
        self.updates.append((env_ids.clone(), move_up.clone(), move_down.clone()))
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        self.terrain_levels[env_ids] = torch.clip(self.terrain_levels[env_ids], 0, 9)


def _curriculum_env(distance, command_x):
    n = len(distance)
    env = _Env(n=n)
    env.data.root_pos_w[:, :2] = 0.0
    env.data.root_pos_w[:, 0] = torch.tensor(distance)
    env.command = torch.zeros(n, 3)
    env.command[:, 0] = torch.tensor(command_x)
    env.scene.terrain = _Terrain(n)
    return env


def test_curriculum_promotes_demotes_and_leaves_standing_envs():
    new = _terrain()
    distance = [3.5, 1.0, 0.0, 3.5, 2.9, 0.1, 6.0, 0.2, 3.1, 0.0]
    command = [0.0, 0.5, 0.0, 0.5, 0.1, 0.1, 0.5, 0.0, 0.3, 0.2]
    env = _curriculum_env(distance, command)
    out = new["terrain_levels_walk"](env, torch.arange(10))
    _, up, down = env.scene.terrain.updates[0]
    assert up.tolist() == [True, False, False, True, False, False, True, False, True, False]
    assert down.tolist() == [False, True, False, False, False, True, False, False, False, True]
    levels = env.scene.terrain.terrain_levels.float()
    assert levels.tolist() == [4, 2, 3, 4, 3, 2, 4, 3, 4, 2]
    assert set(out) == {"mean", *PROPORTIONS}
    assert float(out["mean"]) == pytest.approx(levels.mean().item())


def test_curriculum_reports_the_level_per_sub_terrain():
    new = _terrain()
    n = 20
    env = _curriculum_env([0.0] * n, [0.0] * n)
    env.scene.terrain.terrain_levels[:] = torch.arange(n) % 10
    out = new["terrain_levels_walk"](env, torch.arange(n), promote_distance=2.0)
    assert not env.scene.terrain.updates[0][1].any() and not env.scene.terrain.updates[0][2].any()
    levels = (torch.arange(n) % 10).float()
    assert float(out["flat"]) == pytest.approx(levels[0:3].mean().item())
    assert float(out["rough"]) == pytest.approx(levels[3:8].mean().item())
    assert float(out["stairs_down"]) == pytest.approx(levels[17:20].mean().item())


def test_curriculum_promote_distance_and_demote_fraction():
    new = _terrain()
    env = _curriculum_env([2.5, 2.5, 4.0], [0.5, 0.5, 0.5])
    new["terrain_levels_walk"](env, torch.arange(3), promote_distance=2.0)
    assert env.scene.terrain.updates[0][1].tolist() == [True, True, True]
    env = _curriculum_env([2.0, 4.5, 1.0], [0.5, 0.5, 0.0])
    new["terrain_levels_walk"](env, torch.arange(3), promote_distance=5.0, demote_fraction=0.25)
    assert env.scene.terrain.updates[0][2].tolist() == [True, False, False]


def _load_walk_metrics():
    source = WALK_METRICS.read_text()
    source = source.replace("from isaaclab.assets import Articulation", "Articulation = object")
    source = source.replace("from isaaclab.sensors import ContactSensor", "ContactSensor = object")
    module = types.ModuleType("walk_metrics_rough_test")
    exec(compile(source, str(WALK_METRICS), "exec"), module.__dict__)
    return module.WalkMetrics


class _MetricsScene:
    def __init__(self, robot, sensors, origins):
        self.robot, self.sensors, self.env_origins = robot, sensors, origins

    def __getitem__(self, key):
        return self.robot


class _MetricsEnv:
    def __init__(self, foot_z, contact, origin_z=0.0, foot_x=(0.0, 0.0), sensors=None):
        n = 1
        self.num_envs = n
        self.device = "cpu"
        self.common_step_counter = 0
        robot = types.SimpleNamespace(
            data=types.SimpleNamespace(
                body_pos_w=torch.tensor([[[foot_x[0], 0.1, foot_z[0]], [foot_x[1], -0.1, foot_z[1]]]]),
                body_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 2]),
                body_lin_vel_w=torch.zeros(1, 2, 3)),
            find_bodies=lambda names, preserve_order=True: ([0, 1], list(names)))
        force = torch.tensor([[[[0.0, 0.0, 100.0 * c] for c in contact]]])
        sensor = types.SimpleNamespace(data=types.SimpleNamespace(net_forces_w_history=force),
                                       find_bodies=lambda names, preserve_order=True: ([0, 1], list(names)))
        self.sensors = {"contact_forces": sensor, **(sensors or {})}
        self.scene = _MetricsScene(robot, self.sensors, torch.tensor([[0.0, 0.0, origin_z]]))
        self.action_manager = types.SimpleNamespace(
            get_term=lambda name: types.SimpleNamespace(_joint_names=["a"]))


def _swing(metrics_cls, env, ground_z=None):
    metrics = metrics_cls(env, 0.0, 0.02, sole_corners=SOLE_CORNERS, ground_z=ground_z)
    metrics.update(env)
    env.common_step_counter += 1
    return metrics.swing_peak.clone(), metrics.swing_peak_sole.clone()


def test_walk_metrics_measure_swing_from_the_terrain_when_given_a_ground():
    metrics_cls = _load_walk_metrics()
    flat_peak, flat_sole = _swing(metrics_cls, _MetricsEnv((0.5, 0.55), (False, False), origin_z=0.4))
    torch.testing.assert_close(flat_peak, torch.tensor([[0.1, 0.15]]))
    torch.testing.assert_close(flat_sole, torch.tensor([[0.1 - 0.0654, 0.15 - 0.0654]]))
    plane_peak, plane_sole = _swing(metrics_cls, _MetricsEnv((0.5, 0.55), (False, False), origin_z=0.0),
                                    ground_z=_plane(offset=0.4))
    torch.testing.assert_close(plane_peak, flat_peak)
    torch.testing.assert_close(plane_sole, flat_sole)
    step_peak, step_sole = _swing(metrics_cls, _MetricsEnv((0.2, 0.2), (False, False), foot_x=(0.0, -1.0)),
                                  ground_z=_step(0.1, 0.05))
    torch.testing.assert_close(step_peak, torch.tensor([[0.2, 0.2]]))
    torch.testing.assert_close(step_sole, torch.tensor([[0.2 - 0.0654 - 0.05, 0.2 - 0.0654]]))


def test_walk_metrics_pick_the_terrain_ground_only_with_a_probe():
    metrics_cls = _load_walk_metrics()
    env = _MetricsEnv((0.5, 0.2), (False, False))
    assert metrics_cls(env, 0.0, 0.02).ground_z is None
    sentinel = object()
    assert metrics_cls(env, 0.0, 0.02, ground_z=sentinel).ground_z is sentinel
    text = WALK_METRICS.read_text()
    assert "from .terrain import ground_z" in text


def _module(path):
    return ast.parse(path.read_text())


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def _assigned(cls):
    return {t.id for n in cls.body if isinstance(n, (ast.Assign, ast.AnnAssign))
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}


def test_rough_cfg_only_subclasses_the_flat_and_v3_cfgs():
    tree = _module(ROUGH_CFG)
    imported = {a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom)
                and n.module in ("robonex_walking_v2_env_cfg", "robonex_walking_v3_env_cfg") for a in n.names}
    assert imported == {"CurriculumCfg", "RewardsCfg", "RoboNexWalkingSceneCfg", "TerminationsCfg",
                        "RoboNexWalkingV3EnvCfg"}
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        for target in targets:
            root = target
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            assert not (isinstance(root, ast.Name) and root.id in imported), ast.unparse(target)
            if isinstance(target, (ast.Attribute, ast.Subscript)):
                assert isinstance(root, ast.Name) and root.id == "self", ast.unparse(target)
    rewards = _class(tree, "RoughRewardsCfg")
    assert _assigned(rewards) == {"flat_orientation", "base_height", "lin_vel_z", "feet_clearance"}
    assert _assigned(rewards) <= _assigned(_class(_module(FLAT_CFG), "RewardsCfg"))
    for node in ast.walk(rewards):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "replace":
            assert [k.arg for k in node.keywords] == ["func"]
    assert _assigned(_class(tree, "RoughTerminationsCfg")) == {"fall_down"}
    assert _assigned(_class(tree, "RoughCurriculumCfg")) == {"terrain_levels"}
    assert _assigned(_class(tree, "RoboNexWalkingRoughSceneCfg")) == {"ground", "terrain", "ground_probe"}


def _registrations():
    out = []
    for node in ast.walk(_module(INIT)):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "gym.register":
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords}
            out.append((ast.literal_eval(kw["id"]), kw["kwargs"]))
    return out


def test_registrations_keep_the_existing_tasks_and_add_the_rough_task():
    regs = dict(_registrations())
    assert list(regs)[:6] == ["RoboNex-Walking-V2-Edu-v0", "RoboNex-Walking-V2-Edu-Lean25-v0",
                          "RoboNex-Walking-V2-Edu-PrivCritic-v0", "RoboNex-Walking-V3-v0", "RoboNex-Walking-V3-Legs-v0",
                          "RoboNex-Walking-V3-Rough-v0"]
    assert "robonex_walking_v3_env_cfg:RoboNexWalkingV3EnvCfg" in regs["RoboNex-Walking-V3-v0"]
    assert "robonex_walking_v3_env_cfg:RoboNexWalkingV3LegsEnvCfg" in regs["RoboNex-Walking-V3-Legs-v0"]
    rough = regs["RoboNex-Walking-V3-Rough-v0"]
    assert "robonex_walking_v3_rough_env_cfg:RoboNexWalkingV3RoughEnvCfg" in rough
    assert rough.split("rsl_rl_cfg_entry_point")[1] == regs["RoboNex-Walking-V3-v0"].split("rsl_rl_cfg_entry_point")[1]


def _decode(obj):
    if isinstance(obj, dict):
        return {k: _decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        if obj and obj[0] == "__tuple__":
            return tuple(_decode(v) for v in obj[1:])
        return [_decode(v) for v in obj]
    return obj


def _flat(obj, prefix="", out=None):
    out = {} if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flat(v, f"{prefix}.{k}" if prefix else k, out)
    else:
        out[prefix] = obj
    return out


def _diff(a, b):
    fa, fb = _flat(a), _flat(b)
    return {k: (fa.get(k, "<absent>"), fb.get(k, "<absent>")) for k in set(fa) | set(fb)
            if fa.get(k, "<absent>") != fb.get(k, "<absent>")}


@pytest.fixture(scope="module")
def dumps():
    if not HAS_BUILD:
        pytest.skip("Isaac Lab source, robonex-description ver3 or robonex_common missing")
    proc = subprocess.run([sys.executable, str(HELPER), str(ROOT / "source/robonex_walking"), str(ISAACLAB)],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout)


def test_building_the_rough_cfg_leaves_the_flat_dumps_alone(dumps):
    golden = json.loads(GOLDEN.read_text())
    assert dumps["v2_before"] == golden
    assert dumps["v2_after"] == dumps["v2_before"]
    assert dumps["v3_after"] == dumps["v3_before"]
    assert dumps["v3_legs_after"] == dumps["v3_legs_before"]


def test_rough_differs_from_v3_full_only_in_the_terrain_terms(dumps):
    v3, rough = _decode(dumps["v3_before"]), _decode(dumps["rough"])
    got = _diff(v3, rough)
    prefix = "robonex_walking.tasks.manager_based.robonex_walking.mdp."
    expected_funcs = {
        "rewards.flat_orientation.func": "terrain:flat_orientation_l2_bounded",
        "rewards.base_height.func": "terrain:base_height_l2_bounded",
        "rewards.lin_vel_z.func": "terrain:lin_vel_z_l2_bounded",
        "rewards.feet_clearance.func": "terrain:feet_clearance_clock_l2",
        "terminations.fall_down.func": "terrain:root_height_below_minimum",
        "curriculum.terrain_levels.func": "terrain:terrain_levels_walk",
    }
    for key, func in expected_funcs.items():
        assert got.pop(key)[1] == prefix + func
    assert got.pop("curriculum.terrain_levels.params.promote_distance") == ("<absent>", 3.0)
    assert got.pop("curriculum.terrain_levels.params.demote_fraction") == ("<absent>", 0.5)
    assert got.pop("sim.physx.gpu_max_rigid_patch_count") == (5 * 2**15, 10 * 2**15)
    rest = sorted(k for k in got if k != "scene.ground"
                  and not k.startswith(("scene.ground.", "scene.terrain.", "scene.ground_probe.")))
    assert rest == []
    assert got["scene.ground"] == ("<absent>", None)
    assert rough["scene"]["ground"] is None
    assert all(new == "<absent>" for k, (_, new) in got.items() if k.startswith("scene.ground."))
    assert all(old == "<absent>" for k, (old, _) in got.items() if k.startswith(("scene.terrain.", "scene.ground_probe.")))


def test_rough_terrain_cfg_values(dumps):
    rough = _decode(dumps["rough"])
    v3 = _decode(dumps["v3_before"])
    terrain = rough["scene"]["terrain"]
    material = terrain["physics_material"]
    flat_material = v3["scene"]["ground"]["spawn"]["physics_material"]
    for key in ("static_friction", "dynamic_friction", "restitution", "friction_combine_mode",
                "restitution_combine_mode"):
        assert material[key] == flat_material[key], key
    assert rough["events"]["randomize_friction"] == v3["events"]["randomize_friction"]
    assert terrain["terrain_type"] == "generator" and terrain["prim_path"] == "/World/ground"
    assert terrain["max_init_terrain_level"] == 2
    gen = terrain["terrain_generator"]
    assert gen["size"] == (8.0, 8.0) and gen["num_rows"] == 10 and gen["num_cols"] == 20
    assert gen["curriculum"] is True and gen["difficulty_range"] == (0.0, 1.0)
    subs = gen["sub_terrains"]
    assert {k: v["proportion"] for k, v in subs.items()} == PROPORTIONS
    assert subs["rough"]["amplitude_range"] == (0.0, 0.03)
    assert subs["rough"]["function"].endswith("mdp.terrain:random_uniform_scaled_terrain")
    for name in ("slope_up", "slope_down"):
        assert subs[name]["slope_range"] == (0.0, 0.27)
    assert subs["slope_up"]["inverted"] is True and subs["slope_down"]["inverted"] is False
    for name in ("stairs_up", "stairs_down"):
        assert subs[name]["step_height_range"] == (0.0, 0.03)
        assert subs[name]["step_width"] >= 0.3
    assert subs["stairs_up"]["function"].endswith(":inverted_pyramid_stairs_terrain")
    assert subs["stairs_down"]["function"].endswith(":pyramid_stairs_terrain")
    probe = rough["scene"]["ground_probe"]
    assert probe["mesh_prim_paths"] == ["/World/ground"] and probe["prim_path"] == "{ENV_REGEX_NS}/Robot/base_link"
    assert rough["observations"] == v3["observations"]
    assert rough["actions"] == v3["actions"]


GEN_SCRIPT = r"""
import importlib, json, sys
import numpy as np
sys.path.insert(0, sys.argv[1] + "/tests")
import _cfg_stub_build as stub
sys.meta_path.insert(0, stub._Finder())
sys.path[:0] = [sys.argv[1] + "/source/robonex_walking", sys.argv[2]]
pkg = "robonex_walking.tasks.manager_based.robonex_walking"
rough = importlib.import_module(pkg + ".robonex_walking_v3_rough_env_cfg")
terrain_mdp = importlib.import_module(pkg + ".mdp.terrain")
from isaaclab.terrains import TerrainGenerator
import trimesh
cfg = rough.RoboNexWalkingV3RoughEnvCfg().scene.terrain.terrain_generator
np.random.seed(0)
gen = TerrainGenerator(cfg, device="cpu")
cols = terrain_mdp.column_sub_terrains(cfg)
ray = trimesh.ray.ray_triangle.RayMeshIntersector(gen.terrain_mesh)
def height(xy):
    o = np.c_[xy, np.full(len(xy), 50.0)]
    loc, idx, _ = ray.intersects_location(o, np.tile([0, 0, -1.0], (len(xy), 1)), multiple_hits=False)
    z = np.full(len(xy), np.nan); z[idx] = loc[:, 2]; return z
s = np.linspace(-3.95, 3.95, 159)
gx, gy = np.meshgrid(np.linspace(-3.5, 3.5, 36), np.linspace(-3.5, 3.5, 36))
out = {"columns": cols, "metric": {}}
for kind in dict.fromkeys(cols):
    col = cols.index(kind)
    for row in range(cfg.num_rows):
        ox, oy, oz = gen.terrain_origins[row, col]
        if kind == "rough":
            z = height(np.c_[ox + gx.ravel(), oy + gy.ravel()])
            val = float(np.nanmax(np.abs(z)))
        else:
            z = height(np.c_[ox + s, np.full_like(s, oy)])
            if kind.startswith("slope"):
                val = float(np.nanmax(np.abs(np.diff(z) / np.diff(s))))
            elif kind.startswith("stairs"):
                val = float(np.nanmax(np.abs(np.diff(z))))
            else:
                val = float(np.nanmax(np.abs(z)))
        out["metric"].setdefault(kind, []).append([val, float(oz)])
json.dump(out, sys.stdout)
"""


def test_generated_terrain_has_the_planned_split_and_maxima():
    if not HAS_BUILD or importlib.util.find_spec("trimesh") is None:
        pytest.skip("Isaac Lab source, robonex-description ver3, robonex_common or trimesh missing")
    proc = subprocess.run([sys.executable, "-c", GEN_SCRIPT, str(ROOT), str(ISAACLAB)],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert [out["columns"].count(k) for k in PROPORTIONS] == [3, 5, 3, 3, 3, 3]
    metric = out["metric"]
    assert all(v == 0.0 for v, _ in metric["flat"])
    for kind, top, tol in (("rough", 0.03, 0.0005), ("slope_up", 0.27, 0.011), ("slope_down", 0.27, 0.011),
                           ("stairs_up", 0.03, 0.0005), ("stairs_down", 0.03, 0.0005)):
        values = [v for v, _ in metric[kind]]
        assert max(values) <= top + tol, (kind, values)
        assert values[-1] >= 0.8 * top, (kind, values)
        assert values[0] <= 0.15 * top, (kind, values)
        for row, value in enumerate(values):
            assert value <= top * (row + 1) / 10 + tol, (kind, row, values)
    assert all(oz < 0 for _, oz in metric["slope_up"][1:]) and all(oz > 0 for _, oz in metric["slope_down"][1:])
    assert all(oz < 0 for _, oz in metric["stairs_up"]) and all(oz > 0 for _, oz in metric["stairs_down"])
